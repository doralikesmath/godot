#[compute]

#version 460

#VERSION_DEFINES

// Realism fork: ray-traced dynamic diffuse GI (DDGI probe volume, Majercik et al. 2019 / 2021).
//   MODE_TRACE              one thread per (ray, probe): closest hit through the RT scene (masked
//                           geometry runs its alpha program), hit shading = albedo * (sun with an RT
//                           shadow ray + previous-frame probe irradiance at the hit); misses read the sky.
//                           Writes radiance + hit distance (negative * 0.2 for backfaces) to the ray image.
//   MODE_BLEND_IRRADIANCE   one workgroup per probe: cosine-weighted blend into the octahedral irradiance
//                           tile (hysteresis), then the 1-texel octahedral border.
//   MODE_BLEND_DISTANCE     same for mean / mean^2 hit distance (pow(cos, 50) weights), for Chebyshev tests.
//   MODE_RELOCATE           one thread per probe: moves probes out of walls / away from surfaces (fixed rays)
//                           and classifies them (inactive inside geometry or with no geometry around).
// The first `fixed rays` of every probe use a fixed spherical-Fibonacci pattern (relocation and
// classification); the rest are rotated randomly every frame and feed the blending.

#ifdef MODE_TRACE
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : enable
#endif

#if defined(MODE_TRACE) || defined(MODE_RELOCATE)
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#elif defined(MODE_BLEND_IRRADIANCE)
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
#else
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;
#endif

#include "../oct_inc.glsl"
#include "../realism_ddgi_data_inc.glsl"

#define M_PI 3.14159265359
#define MAX_RAYS 256
#define OPAQUE_INSTANCE_ID 0x7FFFFFu
#define NO_NORMALS 0xFFFFFFFFu
#define RECORD_FLAG_TWO_SIDED 1u

layout(set = 0, binding = 0, std140) uniform DDGIParamsBlock {
	DDGIParamsData data;
}
ddgi_block;
#define ddgi ddgi_block.data

// (not "ray_data": an address space in Metal Shading Language)
layout(rgba16f, set = 0, binding = 1) uniform restrict image2D ddgi_ray_image; // x: ray, y: probe slot
layout(rgba32f, set = 0, binding = 2) uniform restrict image2D probe_data; // xyz: offset, w: 1 = active

// The probes updated this frame (dispatch slot -> probe index), built on the CPU: all probes, or the ones near
// the camera plus a round-robin share of the rest (later: the ones around moving objects, for the hybrid mode).
layout(set = 0, binding = 3, std430) restrict readonly buffer ProbeList {
	uint data[];
}
probe_list;

layout(push_constant, std430) uniform Params {
	uint probe_phase; // (unused: see probe_list)
	uint probe_div;
	uint probe_slots;
	uint frame;
	uint ray_offset; // fixed rays are traced only on relocation frames (offset = fixed rays otherwise)
	uint local_count; // ddgi_local_lights: lights in local_lights (0 = off)
	uint local_mode; // bits 0-3: 1 unshadowed, 2 shadow rays; bits 4-7: shadow rays per hit
	uint pad0;
}
params;

int slot_probe(uint p_slot) {
	return int(probe_list.data[p_slot]);
}

vec3 spherical_fibonacci(float p_i, float p_n) {
	const float PHI = 1.61803398875;
	float phi = 2.0 * M_PI * fract(p_i * (PHI - 1.0));
	float cos_t = 1.0 - (2.0 * p_i + 1.0) / p_n;
	float sin_t = sqrt(clamp(1.0 - cos_t * cos_t, 0.0, 1.0));
	return vec3(cos(phi) * sin_t, sin(phi) * sin_t, cos_t);
}

vec3 ddgi_ray_dir(uint p_ray) {
	uint fixed_rays = ddgi.misc.y;
	if (p_ray < fixed_rays) {
		return spherical_fibonacci(float(p_ray), float(fixed_rays));
	}
	uint blended = uint(ddgi.atlas.w) - fixed_rays;
	return normalize(mat3(ddgi.ray_rotation) * spherical_fibonacci(float(p_ray - fixed_rays), float(blended)));
}

#ifdef MODE_TRACE

#define MAX_DIRECTIONAL_LIGHTS 8
#define MAX_MASK_TEXTURES 64
#define ALPHA_PROGRAM_TEXTURE 1u
#define ALPHA_PROGRAM_PERFORATED 2u
#define ALPHA_PROGRAM_TRANSMIT 3u // rt_transmittance: never blocks, passes p0.rgb (p0.a = IOR for the Fresnel falloff)

struct DirectionalLightData {
	vec3 direction;
	float energy;
	vec3 color;
	float size;
	float specular;
	uint mask;
	float softshadow_angle;
	float soft_shadow_scale;
	bool blend_splits;
	float shadow_opacity;
	float fade_from;
	float fade_to;
	uvec2 pad;
	uint bake_mode;
	float volumetric_fog_energy;
	vec4 shadow_bias;
	vec4 shadow_normal_bias;
	vec4 shadow_transmittance_bias;
	vec4 shadow_z_range;
	vec4 shadow_range_begin;
	vec4 shadow_split_offsets;
	mat4 shadow_matrix1;
	mat4 shadow_matrix2;
	mat4 shadow_matrix3;
	mat4 shadow_matrix4;
	vec2 uv_scale1;
	vec2 uv_scale2;
	vec2 uv_scale3;
	vec2 uv_scale4;
};

// One record per TLAS instance (indexed by the instance index, not the custom index).
struct GIRecord {
	vec3 albedo; // linear diffuse albedo estimate
	uint tri_offset; // first triangle normal in tri_normals, NO_NORMALS while the read-back is pending
	vec3 nx; // rows of the world normal matrix (inverse transpose of the instance basis)
	uint flags;
	vec3 ny;
	uint emission_rg; // ddgi_emissive: emitted radiance, packHalf2x16 (r, g) and (b, 0)
	vec3 nz;
	uint emission_b;
};

struct MaskedRecord {
	uint idx_offset;
	uint uv_offset;
	uint program;
	uint tex_index;
	vec4 p0;
	vec4 p1;
};

layout(set = 1, binding = 0) uniform accelerationStructureEXT tlas;

layout(set = 1, binding = 1, std430) restrict readonly buffer GIRecords {
	GIRecord data[];
}
gi_records;

layout(set = 1, binding = 2, std430) restrict readonly buffer TriNormals {
	uint data[]; // octahedral snorm16x2, mesh space
}
tri_normals;

layout(set = 1, binding = 3, std430) restrict readonly buffer MaskIndices {
	uint data[];
}
mask_idx;

layout(set = 1, binding = 4, std430) restrict readonly buffer MaskUVs {
	vec2 data[];
}
mask_uv;

layout(set = 1, binding = 5, std430) restrict readonly buffer MaskRecords {
	MaskedRecord data[];
}
mask_rec;

layout(set = 1, binding = 6) uniform texture2D mask_textures[MAX_MASK_TEXTURES];
layout(set = 1, binding = 7) uniform sampler mask_sampler;

layout(set = 1, binding = 8) uniform texture2D ddgi_irradiance_atlas;
layout(set = 1, binding = 9) uniform texture2D ddgi_distance_atlas;
layout(set = 1, binding = 10) uniform sampler ddgi_linear_sampler; // linear, mipmaps, clamp

#ifdef USE_RADIANCE_OCTMAP_ARRAY
layout(set = 1, binding = 11) uniform texture2DArray radiance_octmap;
#else
layout(set = 1, binding = 11) uniform texture2D radiance_octmap;
#endif

layout(set = 1, binding = 12, std140) uniform DirectionalLights {
	DirectionalLightData data[MAX_DIRECTIONAL_LIGHTS];
}
directional_lights;

// ddgi_local_lights: every omni / spot / area light of the scenario, world space (RealismGI::LocalLight).
struct GILocalLight {
	vec3 position;
	float inv_range;
	vec3 color; // linear colour x energy x indirect energy (area: x area unless normalised)
	float attenuation;
	vec3 direction; // emission axis
	float cos_spot; // spot cone cosine (-2: not a spot)
	vec3 area_a;
	float spot_exp;
	vec3 area_b;
	uint flags; // bits 0-1: 0 omni, 1 spot, 2 area; bit 2: casts shadows
	float size;
	float shadow_opacity;
	uvec2 ies; // ies_profiles: IES record, world space (realism_ies_inc.glsl); 0 = none
};

layout(set = 1, binding = 13, std430) restrict readonly buffer LocalLights {
	GILocalLight data[];
}
local_lights;

// ies_profiles: the IES profile atlas (white placeholder when no light has a profile).
layout(set = 1, binding = 14) uniform texture2D ies_atlas;
#define REALISM_IES_ATLAS ies_atlas
#define REALISM_IES_SAMPLER ddgi_linear_sampler
#include "../realism_ies_inc.glsl"

#define DDGI_SAMPLER ddgi_linear_sampler
#define DDGI_PROBE_DATA(m_texel) imageLoad(probe_data, m_texel)

bool masked_hit_blocks(uint rec_i, uint prim, vec2 bary, bool front) {
	MaskedRecord r = mask_rec.data[rec_i];
	uint base = r.idx_offset + prim * 3u;
	vec2 uv = mask_uv.data[r.uv_offset + mask_idx.data[base]] * (1.0 - bary.x - bary.y) +
			mask_uv.data[r.uv_offset + mask_idx.data[base + 1u]] * bary.x +
			mask_uv.data[r.uv_offset + mask_idx.data[base + 2u]] * bary.y;
	if (r.program == ALPHA_PROGRAM_PERFORATED) {
		vec2 g = uv / r.p0.x + (front ? vec2(0.0) : vec2(0.5));
		vec2 f = fract(g) - 0.5;
		float d = r.p0.z > 0.5 ? max(abs(f.x), abs(f.y)) : length(f);
		return d >= r.p0.y / r.p0.x;
	}
	uv = uv * r.p0.yz + vec2(r.p0.w, r.p1.x);
	vec4 t = textureLod(sampler2D(mask_textures[nonuniformEXT(r.tex_index)], mask_sampler), uv, 0.0);
	float a = (r.p1.z > 0.5 ? t.r : t.a) * r.p1.y;
	return a >= r.p0.x;
}

// rt_transmittance: the light a transmissive candidate (TLAS mask 0x02) lets through along p_dir. With an IOR (p0.a > 1)
// and the hit triangle's normal known (GI record), the declared normal-incidence transmittance falls with the Fresnel
// reflectance (Schlick) at the ray's angle.
vec3 transmit_factor(uint p_rec_i, uint p_inst, uint p_prim, vec3 p_dir) {
	MaskedRecord r = mask_rec.data[p_rec_i];
	vec3 t = r.p0.rgb;
	if (r.p0.a > 1.0) {
		GIRecord g = gi_records.data[p_inst];
		if (g.tri_offset != NO_NORMALS) {
			vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[g.tri_offset + p_prim]));
			vec3 n = normalize(vec3(dot(g.nx, no), dot(g.ny, no), dot(g.nz, no)));
			float f0 = (r.p0.a - 1.0) / (r.p0.a + 1.0);
			f0 *= f0;
			float c = clamp(abs(dot(n, p_dir)), 0.0, 1.0);
			float f = f0 + (1.0 - f0) * pow(1.0 - c, 5.0);
			t *= (1.0 - f) / (1.0 - f0);
		}
	}
	return t;
}

vec3 sky_radiance(vec3 p_dir) {
	if (ddgi.sky.w < 0.5) {
		return ddgi.ambient.rgb; // No sky: the environment's constant ambient.
	}
	vec3 d = normalize(mat3(ddgi.sky_xform) * p_dir);
	vec2 uv = vec3_to_oct_with_border(d, vec2(ddgi.sky.x, 1.0 - 2.0 * ddgi.sky.x));
#ifdef USE_RADIANCE_OCTMAP_ARRAY
	vec3 c = textureLod(sampler2DArray(radiance_octmap, ddgi_linear_sampler), vec3(uv, ddgi.sky.z), 0.0).rgb;
#else
	vec3 c = textureLod(sampler2D(radiance_octmap, ddgi_linear_sampler), uv, ddgi.sky.z).rgb;
#endif
	return c * ddgi.sky.y;
}

vec3 sun_visibility(vec3 p_origin, vec3 p_dir) {
	rayQueryEXT rq;
	vec3 tr = vec3(1.0); // rt_transmittance: the light transmissive surfaces on the way let through
	// Cull mask 0x03: solid and transmissive surfaces; emissive-only ones (0x04, ddgi_emissive) cast no shadow.
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x03, p_origin, 0.0005, p_dir, 2000.0);
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
			if (rec_i != OPAQUE_INSTANCE_ID && mask_rec.data[rec_i].program == ALPHA_PROGRAM_TRANSMIT) {
				tr *= transmit_factor(rec_i, uint(rayQueryGetIntersectionInstanceIdEXT(rq, false)), uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), p_dir);
			} else if (rec_i == OPAQUE_INSTANCE_ID ||
					masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) {
				rayQueryConfirmIntersectionEXT(rq);
			}
		}
	}
	return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT ? vec3(0.0) : tr;
}

// Lambert irradiance factor of local light p_i at p_pos / p_n, unshadowed (the clustered renderer's falloffs: omni
// window x distance^-attenuation, spot cone rim; area lights as a point at their centre with the emitter's cosine,
// the distance kept above half the rectangle's size). (Clamping omni / spot distances to light_size, a sphere light,
// cost the test room night 0.140 -> 0.166 and left the house unchanged: not done.)
vec3 local_light_unshadowed(uint p_i, vec3 p_pos, vec3 p_n) {
	GILocalLight l = local_lights.data[p_i];
	vec3 rel = l.position - p_pos;
	float d = length(rel);
	if (d * l.inv_range >= 1.0 || d < 1e-4) {
		return vec3(0.0);
	}
	vec3 L = rel / d;
	float ndl = dot(p_n, L);
	if (ndl <= 0.0) {
		return vec3(0.0);
	}
	uint type = l.flags & 3u;
	float emit = 1.0;
	float dd = d;
	if (type == 2u) {
		emit = dot(-L, l.direction);
		if (emit <= 0.0) {
			return vec3(0.0);
		}
		dd = max(d, 0.5 * sqrt(length(l.area_a) * length(l.area_b)));
	}
	float nd = d * l.inv_range;
	nd *= nd;
	nd *= nd;
	nd = max(1.0 - nd, 0.0);
	float atten = nd * nd * pow(max(dd, 0.0001), -l.attenuation) * emit;
	if (type == 1u) {
		float scos = max(dot(-L, l.direction), l.cos_spot);
		float rim = max(0.0001, (1.0 - scos) / (1.0 - l.cos_spot));
		atten *= 1.0 - pow(rim, l.spot_exp);
	}
	if (l.ies.y != 0u) {
		atten *= realism_ies_factor(l.ies, -L); // ies_profiles
	}
	return l.color * (atten * ndl / M_PI);
}

float local_rand(inout uint p_state) {
	p_state = p_state * 747796405u + 2891336453u;
	uint w = ((p_state >> ((p_state >> 28u) + 4u)) ^ p_state) * 277803737u;
	return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
}

// A point on local light p_i for a shadow ray from p_pos: jittered over the light's sphere of radius light_size
// (omni / spot) or over its rectangle (area).
vec3 local_light_point(uint p_i, vec3 p_pos, inout uint p_rng) {
	GILocalLight l = local_lights.data[p_i];
	float u1 = local_rand(p_rng);
	float u2 = local_rand(p_rng);
	if ((l.flags & 3u) == 2u) {
		return l.position + l.area_a * (u1 - 0.5) + l.area_b * (u2 - 0.5);
	}
	if (l.size <= 0.0) {
		return l.position;
	}
	vec3 L = normalize(l.position - p_pos);
	vec3 t = normalize(abs(L.y) < 0.99 ? cross(L, vec3(0.0, 1.0, 0.0)) : cross(L, vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(L, t);
	float r = sqrt(u1) * l.size;
	float phi = 2.0 * M_PI * u2;
	return l.position + (t * cos(phi) + b * sin(phi)) * r;
}

// rt_local_cull: true when the candidate triangle faces the ray's origin (Godot's winding, from the geometric normals
// the GI records keep): a shadow map drawn from the light back-face culls exactly those. Two-sided materials and
// triangles whose normals aren't read back yet never cull.
bool local_faces_origin(uint p_inst, uint p_prim, vec3 p_dir) {
	GIRecord rec = gi_records.data[p_inst];
	if (rec.tri_offset == NO_NORMALS || (rec.flags & RECORD_FLAG_TWO_SIDED) != 0u) {
		return false;
	}
	vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[rec.tri_offset + p_prim]));
	return dot(vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no)), p_dir) < 0.0;
}

float local_visibility(vec3 p_origin, vec3 p_target) {
	vec3 d = p_target - p_origin;
	float len = length(d);
	float tmax = len - max(ddgi.local.x, 0.01); // rt_local_near
	if (tmax <= 0.001) {
		return 1.0;
	}
	bool cull = ddgi.local.y > 0.5; // rt_local_cull: every candidate goes through the loop (no opaque fast path)
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT | (cull ? gl_RayFlagsNoOpaqueEXT : 0u), 0x01, p_origin, 0.0005, d / len, tmax);
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
			if ((rec_i == OPAQUE_INSTANCE_ID ||
						masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) &&
					!(cull && local_faces_origin(uint(rayQueryGetIntersectionInstanceIdEXT(rq, false)), uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), d))) {
				rayQueryConfirmIntersectionEXT(rq);
			}
		}
	}
	return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT ? 0.0 : 1.0;
}

// Local lights at a probe-ray hit (before the albedo). Mode 1: every light unshadowed. Mode 2: unshadowed lights
// summed; among the shadowed ones, N lights are picked with probability proportional to their unshadowed
// contribution w_i (reservoir sampling) and each traces one shadow ray: estimate = sum(w) x mean(visibility x
// c_j / w_j), unbiased, one ray per pick.
vec3 local_lights_radiance(vec3 p_hit, vec3 p_n, uint p_seed) {
	uint mode = params.local_mode & 15u;
	vec3 sum = vec3(0.0);
	vec3 origin = p_hit + p_n * ddgi.trace.z;
	uint picks = mode == 2u ? clamp((params.local_mode >> 4u) & 15u, 1u, 8u) : 0u;
	uint rng = p_seed;
	for (uint k = 0u; k < max(picks, 1u); k++) {
		float wsum = 0.0;
		uint chosen = 0xFFFFFFFFu;
		vec3 chosen_c = vec3(0.0);
		float chosen_w = 0.0;
		for (uint i = 0u; i < params.local_count; i++) {
			vec3 c = local_light_unshadowed(i, p_hit, p_n);
			float w = dot(abs(c), vec3(0.2126, 0.7152, 0.0722));
			if (w <= 0.0) {
				continue;
			}
			bool shadowed = picks > 0u && (local_lights.data[i].flags & 4u) != 0u && local_lights.data[i].shadow_opacity > 0.001;
			if (!shadowed) {
				if (k == 0u) {
					sum += c;
				}
				continue;
			}
			wsum += w;
			if (local_rand(rng) * wsum <= w) {
				chosen = i;
				chosen_c = c;
				chosen_w = w;
			}
		}
		if (chosen != 0xFFFFFFFFu) {
			float vis = local_visibility(origin, local_light_point(chosen, p_hit, rng));
			vis = mix(1.0, vis, local_lights.data[chosen].shadow_opacity);
			sum += chosen_c * (vis * wsum / (chosen_w * float(picks)));
		}
	}
	return sum;
}
#endif // MODE_TRACE

// Probe indexing helpers for every mode; the volume sampling too in MODE_TRACE (DDGI_SAMPLER defined).
// Included once: Godot's shader builder drops repeated includes of a file within a stage.
#include "../realism_ddgi_inc.glsl"

#if defined(MODE_BLEND_IRRADIANCE) || defined(MODE_BLEND_DISTANCE)
#ifdef MODE_BLEND_IRRADIANCE
#define TILE_INTERIOR 6
layout(rgba16f, set = 1, binding = 0) uniform restrict image2D atlas_image;
#else
#define TILE_INTERIOR 14
layout(rgba16f, set = 1, binding = 0) uniform restrict image2D atlas_image; // rgba: Metal has no read-write RG16Float
#endif
shared vec4 s_rays[MAX_RAYS];
shared vec3 s_dirs[MAX_RAYS];
shared vec4 s_result[TILE_INTERIOR * TILE_INTERIOR];

// Interior texel (0..N-1) that a padded tile texel (0..N+1) copies: the octahedral border mirrors the
// adjacent edge, corners take the diagonally opposite interior corner.
ivec2 border_source(ivec2 p_t, int p_n) {
	bool bx = p_t.x == 0 || p_t.x == p_n + 1;
	bool by = p_t.y == 0 || p_t.y == p_n + 1;
	ivec2 i = p_t - 1;
	if (bx && by) {
		return ivec2(p_t.x == 0 ? p_n - 1 : 0, p_t.y == 0 ? p_n - 1 : 0);
	}
	if (by) {
		return ivec2(p_n - 1 - i.x, p_t.y == 0 ? 0 : p_n - 1);
	}
	if (bx) {
		return ivec2(p_t.x == 0 ? 0 : p_n - 1, p_n - 1 - i.y);
	}
	return i;
}
#endif

void main() {
#ifdef MODE_TRACE
	uint ray_i = gl_GlobalInvocationID.x + params.ray_offset; // (not "ray": a type in Metal's raytracing namespace)
	uint slot = gl_GlobalInvocationID.y;
	uint rays = uint(ddgi.atlas.w);
	if (ray_i >= rays || slot >= params.probe_slots) {
		return;
	}
	int probe = slot_probe(slot);
	if (probe >= ddgi.grid_counts.w) {
		return;
	}
	ivec2 out_texel = ivec2(ray_i, slot);
	vec4 pdata = imageLoad(probe_data, ddgi_probe_texel(probe));
	if (pdata.w < 0.5 && ray_i >= ddgi.misc.y) {
		imageStore(ddgi_ray_image, out_texel, vec4(0.0, 0.0, 0.0, 1e4)); // Inactive: fixed rays only.
		return;
	}
	vec3 origin = ddgi_probe_grid_position(ddgi_probe_coords(probe)) + pdata.xyz;
	vec3 dir = ddgi_ray_dir(ray_i);

	rayQueryEXT rq;
	// rt_transmittance: transmissive surfaces (mask 0x02) never stop the ray; up to 4 of them are recorded (distance,
	// transmittance; candidates arrive in no particular order) and those before the closest hit dim its radiance.
	float tr_t[4];
	vec3 tr_f[4];
	uint tr_n = 0u;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, origin, 0.0, dir, ddgi.trace.w);
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
			if (rec_i != OPAQUE_INSTANCE_ID && mask_rec.data[rec_i].program == ALPHA_PROGRAM_TRANSMIT) {
				if (tr_n < 4u) {
					tr_t[tr_n] = rayQueryGetIntersectionTEXT(rq, false);
					tr_f[tr_n] = transmit_factor(rec_i, uint(rayQueryGetIntersectionInstanceIdEXT(rq, false)), uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), dir);
					tr_n++;
				}
			} else if (rec_i == OPAQUE_INSTANCE_ID ||
					masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) {
				rayQueryConfirmIntersectionEXT(rq);
			}
		}
	}
	bool ray_hit = rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
	vec3 ray_tr = vec3(1.0);
	{
		float t_end = ray_hit ? rayQueryGetIntersectionTEXT(rq, true) : 1e30;
		for (uint k = 0u; k < tr_n; k++) {
			if (tr_t[k] < t_end) {
				ray_tr *= tr_f[k];
			}
		}
	}
	if (!ray_hit) {
		imageStore(ddgi_ray_image, out_texel, vec4(sky_radiance(dir) * ray_tr, 1e4));
		return;
	}
	float t = rayQueryGetIntersectionTEXT(rq, true);
	uint inst = uint(rayQueryGetIntersectionInstanceIdEXT(rq, true));
	uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
	GIRecord rec = gi_records.data[inst];
	vec3 n = -dir;
	if (rec.tri_offset != NO_NORMALS) {
		vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[rec.tri_offset + prim]));
		n = normalize(vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no)));
	}
	if (dot(n, dir) > 0.0) {
		if ((rec.flags & RECORD_FLAG_TWO_SIDED) != 0u) {
			n = -n;
		} else {
			imageStore(ddgi_ray_image, out_texel, vec4(0.0, 0.0, 0.0, -t * 0.2)); // Backface: the probe may be inside geometry.
			return;
		}
	}
	vec3 hit = origin + dir * t;
	vec3 radiance = vec3(0.0);
	for (uint i = 0u; i < min(ddgi.misc.x, uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
		vec3 L = normalize(mat3(ddgi.cam_to_world) * directional_lights.data[i].direction);
		float ndl = dot(n, L);
		if (ndl <= 0.0) {
			continue;
		}
		vec3 vis = vec3(1.0);
		if ((ddgi.misc.w & DDGI_FLAG_SHADOWS) != 0u && directional_lights.data[i].shadow_opacity > 0.001) {
			vis = mix(vec3(1.0), sun_visibility(hit + n * ddgi.trace.z, L), directional_lights.data[i].shadow_opacity);
		}
		// Lambert: buffer energy is pi * E (non-physical units), outgoing = albedo * E * NdotL.
		radiance += directional_lights.data[i].color * directional_lights.data[i].energy * (ndl * vis / M_PI);
	}
	if (params.local_count > 0u) {
		radiance += local_lights_radiance(hit, n, (ray_i * 9781u + uint(probe) * 6271u) ^ (params.frame * 26699u));
	}
	radiance *= ddgi.local.w; // ddgi_unexposed: the light buffers carry the camera exposure, the volume doesn't.
	if (ddgi.misc.z > 0u) {
		radiance += ddgi_sample_irradiance(hit, n, -dir).rgb * ddgi.trace.y; // Multi-bounce (last frame's volume).
	}
	radiance *= rec.albedo;
	if (ddgi.extra.y > 0.0 && (rec.emission_rg | rec.emission_b) != 0u) {
		radiance += vec3(unpackHalf2x16(rec.emission_rg), unpackHalf2x16(rec.emission_b).x) * ddgi.extra.y; // ddgi_emissive
	}
	radiance *= ray_tr;
	imageStore(ddgi_ray_image, out_texel, vec4(radiance, t));
#endif // MODE_TRACE

#if defined(MODE_BLEND_IRRADIANCE) || defined(MODE_BLEND_DISTANCE)
	uint slot = gl_WorkGroupID.x;
	int probe = slot_probe(slot);
	if (slot >= params.probe_slots || probe >= ddgi.grid_counts.w) {
		return; // Uniform for the whole workgroup.
	}
	ivec2 ptexel = ddgi_probe_texel(probe);
	if (imageLoad(probe_data, ptexel).w < 0.5) {
		return; // Inactive: keep the old data (uniform).
	}
	uint rays = uint(ddgi.atlas.w);
	uint fixed_rays = ddgi.misc.y;
	uint tid = gl_LocalInvocationIndex;
	uint group_size = gl_WorkGroupSize.x * gl_WorkGroupSize.y;
	for (uint r = tid; r < rays; r += group_size) {
		s_rays[r] = imageLoad(ddgi_ray_image, ivec2(r, slot));
		s_dirs[r] = ddgi_ray_dir(r);
	}
	barrier();

	const int N = TILE_INTERIOR;
	ivec2 lt = ivec2(gl_LocalInvocationID.xy);
	ivec2 tile = ptexel * (N + 2);
	bool first = ddgi.misc.z == 0u; // The first frame after a reset updates every probe with no history.
	bool texel_adapt = ddgi.extra.w < 0.5; // ddgi_adapt_frames: per-texel fast adaptation off
	if (all(greaterThanEqual(lt, ivec2(1))) && all(lessThanEqual(lt, ivec2(N)))) {
		vec2 oct = (vec2(lt - 1) + 0.5) / float(N) * 2.0 - 1.0;
		vec3 tdir = oct_to_vec3(oct);
		vec4 prev = imageLoad(atlas_image, tile + lt);
		float h = first ? 0.0 : (ddgi.extra.z > 0.0 ? min(ddgi.trace.x, ddgi.extra.z) : ddgi.trace.x); // extra.z: event adaptation
#ifdef MODE_BLEND_IRRADIANCE
		vec3 sum = vec3(0.0);
		float wsum = 0.0;
		for (uint r = fixed_rays; r < rays; r++) {
			vec4 rd = s_rays[r];
			if (rd.w < 0.0) {
				continue; // Backface hits carry no light.
			}
			float w = max(0.0, dot(tdir, s_dirs[r]));
			sum += rd.rgb * w;
			wsum += w;
		}
		vec3 res = wsum > 1e-4 ? sum / wsum : prev.rgb;
		float noise = prev.a; // ddgi_change_noise: running mean of the texel's per-frame |change| (max component)
		if (!first) {
			vec3 delta = res - prev.rgb;
			float dmax = max(abs(delta.x), max(abs(delta.y), abs(delta.z)));
			// Large change: adapt faster. ddgi_change_rel > 0 (local.z): relative to the texel's brightness, so ray noise
			// in a bright probe doesn't keep switching its history off (the absolute ddgi_change_threshold depends on
			// the scene's light units); otherwise the absolute threshold. ddgi_change_noise = k > 0 (extra.x): the change
			// must also exceed k times the texel's running noise level.
			float change_thr = ddgi.local.z > 0.0 ? ddgi.local.z * max(max(max(prev.r, max(prev.g, prev.b)), max(res.r, max(res.g, res.b))), 1e-4) : ddgi.relocate.z;
			if (texel_adapt && dmax > change_thr && (ddgi.extra.x <= 0.0 || dmax > ddgi.extra.x * noise)) {
				h = max(0.0, h - 0.75);
			}
			if (length(delta) > ddgi.relocate.w) {
				res = prev.rgb + delta * 0.25; // Clamp single-frame spikes.
			}
			noise = mix(dmax, noise, 0.95);
		} else {
			noise = 0.0;
		}
		s_result[(lt.y - 1) * N + (lt.x - 1)] = vec4(mix(res, prev.rgb, h), noise);
#else
		vec2 sum = vec2(0.0);
		float wsum = 0.0;
		for (uint r = fixed_rays; r < rays; r++) {
			float c = dot(tdir, s_dirs[r]);
			if (c < 0.6) {
				continue; // pow(0.6, 50) < 1e-11
			}
			float w = pow(c, 50.0);
			float d = min(abs(s_rays[r].w), ddgi.bias.z);
			sum += vec2(d, d * d) * w;
			wsum += w;
		}
		vec2 res = wsum > 1e-6 ? sum / wsum : prev.rg;
		s_result[(lt.y - 1) * N + (lt.x - 1)] = vec4(mix(res, prev.rg, h), 0.0, 0.0);
#endif
	}
	barrier();
	ivec2 src = border_source(lt, N);
	imageStore(atlas_image, tile + lt, s_result[src.y * N + src.x]);
#endif // BLEND

#ifdef MODE_RELOCATE
	uint slot = gl_GlobalInvocationID.x;
	if (slot >= params.probe_slots) {
		return;
	}
	int probe = slot_probe(slot);
	if (probe >= ddgi.grid_counts.w) {
		return;
	}
	uint fixed_rays = ddgi.misc.y;
	if (fixed_rays == 0u) {
		return;
	}
	ivec2 ptexel = ddgi_probe_texel(probe);
	vec4 pdata = imageLoad(probe_data, ptexel);
	vec3 offset = pdata.xyz;
	vec3 spacing = ddgi.grid_spacing.xyz;
	float min_front = ddgi.relocate.x;

	int closest_back = -1;
	float closest_back_d = 1e27;
	int closest_front = -1;
	float closest_front_d = 1e27;
	int farthest_front = -1;
	float farthest_front_d = 0.0;
	uint backfaces = 0u;
	uint escapes = 0u; // Rays that reach the sky (misses store 1e4).
	bool near_geometry = false;
	for (uint r = 0u; r < fixed_rays; r++) {
		float d = imageLoad(ddgi_ray_image, ivec2(r, slot)).w;
		if (d > 5e3) {
			escapes++;
		}
		if (d < 0.0) {
			backfaces++;
			d *= -5.0;
			if (d < closest_back_d) {
				closest_back_d = d;
				closest_back = int(r);
			}
			continue;
		}
		if (d < closest_front_d) {
			closest_front_d = d;
			closest_front = int(r);
		}
		if (d > farthest_front_d) {
			farthest_front_d = d;
			farthest_front = int(r);
		}
		if (d <= length(spacing)) {
			near_geometry = true; // A surface within one cell diagonal can shade from this probe.
		}
	}
	float back_frac = float(backfaces) / float(fixed_rays);

	if ((ddgi.misc.w & DDGI_FLAG_RELOCATE) != 0u) {
		vec3 full = vec3(1e27);
		if (closest_back >= 0 && back_frac > ddgi.relocate.y) {
			// Inside geometry: move out through the closest backface.
			full = offset + ddgi_ray_dir(uint(closest_back)) * (closest_back_d + min_front * 0.5);
		} else if (closest_front >= 0 && closest_front_d < min_front) {
			// Too close to a surface: move away from it, if the farthest surface lies the other way.
			vec3 close_dir = ddgi_ray_dir(uint(closest_front));
			if (farthest_front >= 0) {
				vec3 far_dir = ddgi_ray_dir(uint(farthest_front));
				if (dot(close_dir, far_dir) <= 0.0) {
					full = offset + far_dir * min(farthest_front_d, 1.0);
				}
			}
		} else if (closest_front_d > min_front && dot(offset, offset) > 1e-10) {
			// Far enough from everything: drift back toward the grid point.
			float back = min(closest_front_d - min_front, length(offset));
			full = offset - normalize(offset) * back;
		}
		vec3 nrm = full / (spacing * 0.45);
		if (dot(nrm, nrm) < 1.0) {
			offset = full;
		}
	}
	float state = 1.0;
	if ((ddgi.misc.w & DDGI_FLAG_CLASSIFY) != 0u) {
		if (back_frac > ddgi.relocate.y || !near_geometry) {
			state = 0.0;
		}
	}
	// ddgi_behind_outdoor: active probes that see the sky through more than that fraction of their fixed rays are
	// "outdoor" (state 2); the behind-plane fade then applies to them only.
	float outdoor_frac = float((ddgi.misc.w >> 8u) & 0xFFu) / 255.0;
	if (state > 0.5 && outdoor_frac > 0.0 && float(escapes) > outdoor_frac * float(fixed_rays)) {
		state = 2.0;
	}
	imageStore(probe_data, ptexel, vec4(offset, state));
#endif // MODE_RELOCATE
}
