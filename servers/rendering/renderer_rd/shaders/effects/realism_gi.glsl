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
//   MODE_WC_SCAN            world radiance cache (wc_*, realism_wc_inc.glsl), one thread per slot: evicts cells no
//                           consumer touched for wc_a.w frames, lists the cells to relight this frame (the ones on
//                           screen first, then a round-robin share of the others and every new cell).
//   MODE_WC_ARGS            one thread: the indirect dispatch size of MODE_WC_UPDATE.
//   MODE_WC_UPDATE          one thread per listed cell: relights it at its anchor (directional lights with an RT shadow
//                           ray, local lights, emission; indirect light from wc_b.x cosine rays that read the cells they
//                           hit for cells on screen, else from the volume) and blends it into the cell's L_o / E_ind.
//   MODE_WC_FILTER          one thread per listed cell on screen (wc_filter): E_ind / pi averaged over the cell's
//                           neighbours in its plane (same normal bin and LOD, anchors on the cell's plane), weighted by
//                           distance and sample count, with a range test against the cells' own noise (wc_filter_sigma):
//                           cell-space denoising of the cells' cosine-ray noise (the day "clouds" on sunlit-room walls).
// The first `fixed rays` of every probe use a fixed spherical-Fibonacci pattern (relocation and
// classification); the rest are rotated randomly every frame and feed the blending.

#if defined(MODE_TRACE) || defined(MODE_WC_UPDATE)
#define GI_RT // ray queries and hit shading
#endif
#if defined(MODE_TRACE) || defined(MODE_WC_SCAN) || defined(MODE_WC_ARGS) || defined(MODE_WC_UPDATE) || defined(MODE_WC_FILTER)
#define GI_WC // the world cache's buffers
#endif

#ifdef GI_RT
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : enable
#endif

#if defined(MODE_TRACE) || defined(MODE_RELOCATE) || defined(MODE_WC_SCAN) || defined(MODE_WC_UPDATE) || defined(MODE_WC_FILTER)
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#elif defined(MODE_WC_ARGS)
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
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
#define RECORD_FLAG_VIEW_EMISSION 2u // realism_gi_emission_view_only: reflections see the emission, diffuse GI doesn't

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

#ifdef GI_WC
#define WC_SET 2
#define WC_BINDING_KEYS 0
#define WC_BINDING_CELLS 1
#include "../realism_wc_inc.glsl"

// MODE_WC_*: the cells to relight this frame (visible ones from 0, the others from wc_d.x) and the counters:
// [0] visible listed, [1] others listed, [2] / [3] their clamped counts, [4..6] MODE_WC_UPDATE's indirect dispatch,
// [7] live cells; [8] last frame's live cells (kept: the per-frame reset clears [0..7]).
layout(set = 2, binding = 2, std430) restrict buffer WCList {
	uint data[];
}
wc_list;

layout(set = 2, binding = 3, std430) restrict buffer WCCount {
	uint data[];
}
wc_count;
#endif

#ifdef GI_RT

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

// ddgi_lightmap_hits: per TLAS instance, its lightmap (RealismGI::LMRecord); per lightmapped triangle, its vertices' UV2.
#define LM_NONE 0xFFFFFFFFu
#define MAX_LIGHTMAP_TEXTURES 8
struct LMRecord {
	uint tri_offset; // first triangle in lm_tris (LM_NONE: no lightmap)
	uint tex; // bits 0-7: texture, 8-30: slice, 31: spherical harmonics (4 layers per slice)
	float inv_baked; // 1 / the lightmap's baked exposure normalization
	uint pad;
	vec4 uv_scale; // xy: offset, zw: scale into the atlas
};

layout(set = 1, binding = 15, std430) restrict readonly buffer LMRecords {
	LMRecord data[];
}
lm_records;

layout(set = 1, binding = 16, std430) restrict readonly buffer LMTris {
	uint data[]; // 3 per triangle: the vertices' UV2, unorm16x2
}
lm_tris;

layout(set = 1, binding = 17) uniform texture2DArray lm_textures[MAX_LIGHTMAP_TEXTURES];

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
vec3 local_light_unshadowed_at(GILocalLight l, vec3 p_pos, vec3 p_n);

// ddgi_area_segments = 1: an area light is summed as up to 8 points along its long side (each with its share of the
// light and the distance floor of its own piece) instead of one point at its centre. One point puts a long strip's
// light at its middle: a hotspot there and too little near its ends (ue-parity emis_area2).
vec3 local_light_unshadowed(uint p_i, vec3 p_pos, vec3 p_n) {
	GILocalLight l = local_lights.data[p_i];
	if ((ddgi.misc.w & DDGI_FLAG_AREA_SEGMENTS) == 0u || (l.flags & 3u) != 2u) {
		return local_light_unshadowed_at(l, p_pos, p_n);
	}
	float la = length(l.area_a);
	float lb = length(l.area_b);
	vec3 axis = la >= lb ? l.area_a : l.area_b;
	float ratio = max(la, lb) / max(min(la, lb), 1e-4);
	uint n = uint(clamp(ceil(ratio), 1.0, 8.0));
	if (n <= 1u) {
		return local_light_unshadowed_at(l, p_pos, p_n);
	}
	vec3 centre = l.position;
	l.color /= float(n);
	if (la >= lb) {
		l.area_a /= float(n);
	} else {
		l.area_b /= float(n);
	}
	vec3 sum = vec3(0.0);
	for (uint k = 0u; k < n; k++) {
		l.position = centre + axis * ((float(k) + 0.5) / float(n) - 0.5);
		sum += local_light_unshadowed_at(l, p_pos, p_n);
	}
	return sum;
}

vec3 local_light_unshadowed_at(GILocalLight l, vec3 p_pos, vec3 p_n) {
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
// p_skip_static: a lightmapped surface (ddgi_lightmap_hits): lights baked into the lightmap (flags bit 3) are left out.
vec3 local_lights_radiance(vec3 p_hit, vec3 p_n, uint p_seed, bool p_skip_static) {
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
			if (p_skip_static && (local_lights.data[i].flags & 8u) != 0u) {
				continue;
			}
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
#endif // GI_RT

// Probe indexing helpers for every mode; the volume sampling too in MODE_TRACE (DDGI_SAMPLER defined).
// Included once: Godot's shader builder drops repeated includes of a file within a stage.
#include "../realism_ddgi_inc.glsl"

#ifdef GI_RT
// Closest hit of a probe-style ray: cull mask 0xFF (emissive-only surfaces are seen), masked surfaces run their alpha
// programs, transmissive ones (rt_transmittance, mask 0x02) never stop it; up to 4 of those are recorded (distance,
// transmittance; candidates arrive in no particular order) and the ones before the hit dim it (r_tr). false: a miss
// (r_tr: the transmittance along the whole ray).
bool gi_closest_hit(vec3 p_origin, vec3 p_dir, float p_tmin, float p_tmax, out float r_t, out uint r_inst, out uint r_prim, out vec2 r_bary, out vec3 r_tr) {
	rayQueryEXT rq;
	float tr_t[4];
	vec3 tr_f[4];
	uint tr_n = 0u;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0xFF, p_origin, p_tmin, p_dir, p_tmax);
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
			if (rec_i != OPAQUE_INSTANCE_ID && mask_rec.data[rec_i].program == ALPHA_PROGRAM_TRANSMIT) {
				if (tr_n < 4u) {
					tr_t[tr_n] = rayQueryGetIntersectionTEXT(rq, false);
					tr_f[tr_n] = transmit_factor(rec_i, uint(rayQueryGetIntersectionInstanceIdEXT(rq, false)), uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), p_dir);
					tr_n++;
				}
			} else if (rec_i == OPAQUE_INSTANCE_ID ||
					masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) {
				rayQueryConfirmIntersectionEXT(rq);
			}
		}
	}
	bool hit = rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
	r_t = 1e30;
	r_inst = 0u;
	r_prim = 0u;
	r_bary = vec2(0.0);
	if (hit) {
		r_t = rayQueryGetIntersectionTEXT(rq, true);
		r_inst = uint(rayQueryGetIntersectionInstanceIdEXT(rq, true));
		r_prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
		r_bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
	}
	r_tr = vec3(1.0);
	for (uint k = 0u; k < tr_n; k++) {
		if (tr_t[k] < r_t) {
			r_tr *= tr_f[k];
		}
	}
	return hit;
}

// The hit triangle's geometric normal (world), facing the ray for two-sided records; r_backface: a one-sided surface
// seen from behind (the ray started inside geometry).
vec3 gi_hit_normal(GIRecord p_rec, uint p_prim, vec3 p_dir, out bool r_backface) {
	vec3 n = -p_dir;
	if (p_rec.tri_offset != NO_NORMALS) {
		vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[p_rec.tri_offset + p_prim]));
		n = normalize(vec3(dot(p_rec.nx, no), dot(p_rec.ny, no), dot(p_rec.nz, no)));
	}
	r_backface = false;
	if (dot(n, p_dir) > 0.0) {
		if ((p_rec.flags & RECORD_FLAG_TWO_SIDED) != 0u) {
			n = -n;
		} else {
			r_backface = true;
		}
	}
	return n;
}

// Direct light reaching a surface point (before its albedo), in the volume's units: directional lights with an RT
// shadow ray, plus the local lights (ddgi_local_lights).
// p_skip_static: a lightmapped surface (ddgi_lightmap_hits): lights baked into the lightmap (BAKE_STATIC) are left out.
vec3 gi_direct_light(vec3 p_hit, vec3 p_n, uint p_seed, bool p_skip_static) {
	vec3 radiance = vec3(0.0);
	for (uint i = 0u; i < min(ddgi.misc.x, uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
		if (p_skip_static && directional_lights.data[i].bake_mode == 1u) {
			continue; // RSE::LIGHT_BAKE_STATIC
		}
		vec3 L = normalize(mat3(ddgi.cam_to_world) * directional_lights.data[i].direction);
		float ndl = dot(p_n, L);
		if (ndl <= 0.0) {
			continue;
		}
		vec3 vis = vec3(1.0);
		if ((ddgi.misc.w & DDGI_FLAG_SHADOWS) != 0u && directional_lights.data[i].shadow_opacity > 0.001) {
			vis = mix(vec3(1.0), sun_visibility(p_hit + p_n * ddgi.trace.z, L), directional_lights.data[i].shadow_opacity);
		}
		// Lambert: buffer energy is pi * E (non-physical units), outgoing = albedo * E * NdotL.
		radiance += directional_lights.data[i].color * directional_lights.data[i].energy * (ndl * vis / M_PI);
	}
	if (params.local_count > 0u) {
		radiance += local_lights_radiance(p_hit, p_n, p_seed, p_skip_static);
	}
	return radiance * ddgi.local.w; // ddgi_unexposed: the light buffers carry the camera exposure, the volume doesn't.
}

vec3 gi_emission(GIRecord p_rec) {
	if (ddgi.extra.y > 0.0 && (p_rec.emission_rg | p_rec.emission_b) != 0u && (p_rec.flags & RECORD_FLAG_VIEW_EMISSION) == 0u) {
		return vec3(unpackHalf2x16(p_rec.emission_rg), unpackHalf2x16(p_rec.emission_b).x) * ddgi.extra.y; // ddgi_emissive
	}
	return vec3(0.0);
}

// ddgi_lightmap_hits: whether record p_rec_i has a lightmap (and the switch is on).
bool gi_lightmapped(uint p_rec_i) {
	return (ddgi.misc.w & DDGI_FLAG_LIGHTMAP_HITS) != 0u && lm_records.data[p_rec_i].tri_offset != LM_NONE;
}

// The lightmap's light at a hit (triangle p_prim, barycentrics p_bary) as the scene shader samples it (UV2 x scale +
// offset, its slice; directional lightmaps: the L0 band), in the volume's units: what the camera sees as that surface's
// indirect light.
vec3 gi_lightmap(uint p_rec_i, uint p_prim, vec2 p_bary) {
	LMRecord r = lm_records.data[p_rec_i];
	uint b = (r.tri_offset + p_prim) * 3u;
	vec2 uv = unpackUnorm2x16(lm_tris.data[b]) * (1.0 - p_bary.x - p_bary.y) + unpackUnorm2x16(lm_tris.data[b + 1u]) * p_bary.x + unpackUnorm2x16(lm_tris.data[b + 2u]) * p_bary.y;
	float slice = float((r.tex >> 8u) & 0x7FFFFFu) * ((r.tex & 0x80000000u) != 0u ? 4.0 : 1.0);
	vec3 uvw = vec3(uv * r.uv_scale.zw + r.uv_scale.xy, slice);
	vec3 e = textureLod(sampler2DArray(lm_textures[nonuniformEXT(r.tex & 0xFFu)], ddgi_linear_sampler), uvw, 0.0).rgb;
	// The scene shader shows lightmap x exposure / baked exposure with camera attributes (wc_f.z = 1), else x 1.
	return e * (mix(1.0, r.inv_baked, ddgi.wc_f.z) * ddgi.wc_f.y);
}

// Light leaving a hit, as the probe rays have always shaded it: albedo x (direct + last frame's volume irradiance x the
// bounce gain, i.e. multi-bounce) + emission, in the volume's units. ddgi_lightmap_hits: a lightmapped hit takes its
// lightmap instead of the volume (and no light baked into it).
vec3 gi_shade_hit(vec3 p_hit, vec3 p_n, vec3 p_to_viewer, GIRecord p_rec, uint p_rec_i, uint p_prim, vec2 p_bary, uint p_seed) {
	bool lm = gi_lightmapped(p_rec_i);
	vec3 radiance = gi_direct_light(p_hit, p_n, p_seed, lm);
	if (lm) {
		radiance += gi_lightmap(p_rec_i, p_prim, p_bary);
	} else if (ddgi.misc.z > 0u) {
		radiance += ddgi_sample_irradiance(p_hit, p_n, p_to_viewer).rgb * ddgi.trace.y; // Multi-bounce (last frame's volume).
	}
	return radiance * p_rec.albedo + gi_emission(p_rec);
}

// A ray hit's outgoing light from its world-cache cell (cell.lo). With wc_hit_volume, a cell whose indirect term comes
// from the volume (albedo x E_ind at its anchor, sampled facing the surface) has it swapped for the volume sampled at the
// hit facing the ray's origin, as inline shading does: the cache then only replaces the shadow rays and light loops.
// Cells that trace their own cosine rays (E_ind count negative) keep their L_o: multi-bounce through the cache.
// ddgi_lightmap_hits: a lightmapped hit swaps the cell's E_ind for its own lightmap sample.
vec3 gi_cell_hit_radiance(int p_slot, vec3 p_hit, vec3 p_n, vec3 p_to_origin, GIRecord p_rec, uint p_rec_i, uint p_prim, vec2 p_bary) {
	vec3 l = wc_cells.data[p_slot].lo.rgb;
	vec4 e = wc_cells.data[p_slot].eind;
	if (e.a > 0.0 && gi_lightmapped(p_rec_i)) {
		return max(l - p_rec.albedo * e.rgb, vec3(0.0)) + p_rec.albedo * gi_lightmap(p_rec_i, p_prim, p_bary);
	}
	if ((ddgi.wc_a.x & WC_FLAG_HIT_VOLUME) != 0u && e.a > 0.0) {
		vec3 vol = ddgi.misc.z > 0u ? ddgi_sample_irradiance(p_hit, p_n, p_to_origin).rgb * ddgi.trace.y : vec3(0.0);
		l = max(l - p_rec.albedo * e.rgb, vec3(0.0)) + p_rec.albedo * vol;
	}
	return l;
}
#endif // GI_RT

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

	float t;
	uint inst;
	uint prim;
	vec2 bary;
	vec3 ray_tr;
	if (!gi_closest_hit(origin, dir, 0.0, ddgi.trace.w, t, inst, prim, bary, ray_tr)) {
		imageStore(ddgi_ray_image, out_texel, vec4(sky_radiance(dir) * ray_tr, 1e4));
		return;
	}
	GIRecord rec = gi_records.data[inst];
	bool backface;
	vec3 n = gi_hit_normal(rec, prim, dir, backface);
	if (backface) {
		if (((ddgi.misc.w >> 16u) & 3u) != 2u || ray_i < ddgi.misc.y) {
			imageStore(ddgi_ray_image, out_texel, vec4(0.0, 0.0, 0.0, -t * 0.2)); // Backface: the probe may be inside geometry.
			return;
		}
		n = -n; // gi_backface 2: shade the back as two-sided (Cycles); fixed rays above still report it for relocation.
	}
	vec3 hit = origin + dir * t;
	if ((ddgi.wc_a.x & WC_FLAG_PROBE_HITS) != 0u) {
		// wc_probe_hits: the hit's cell holds its outgoing light (relit incrementally by MODE_WC_UPDATE): no shadow rays,
		// light loop or volume sample per hit. A cell without samples yet is shaded inline below (and inserted, so the
		// next update lights it).
		bool fresh;
		int sl = wc_find_or_insert(wc_point_key(hit, n, WC_HIT_LOD_BIAS), fresh);
		if (sl >= 0) {
			wc_touch(sl, hit, n, inst, ray_i * 0x9e3779b9u + uint(probe) * 0x85ebca6bu);
			if (wc_cells.data[sl].lo.a >= 0.5) {
				imageStore(ddgi_ray_image, out_texel, vec4(gi_cell_hit_radiance(sl, hit, n, -dir, rec, inst, prim, bary) * ray_tr, t));
				return;
			}
		}
	}
	vec3 radiance = gi_shade_hit(hit, n, -dir, rec, inst, prim, bary, (ray_i * 9781u + uint(probe) * 6271u) ^ (params.frame * 26699u));
	imageStore(ddgi_ray_image, out_texel, vec4(radiance * ray_tr, t));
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

#ifdef MODE_WC_SCAN
	uint slot = gl_GlobalInvocationID.x;
	if (slot >= ddgi.wc_a.y) {
		return;
	}
	if (wc_keys.data[slot] == 0u) {
		return;
	}
	uint wframe = ddgi.wc_a.z;
	uvec4 meta = wc_cells.data[slot].meta;
	if (wframe - meta.y > ddgi.wc_a.w) {
		// No consumer for wc_a.w frames: evict (the slot reads as a new, empty cell when it is claimed again).
		wc_cells.data[slot].lo = vec4(0.0);
		wc_cells.data[slot].eind = vec4(0.0);
		wc_cells.data[slot].filt = vec4(0.0);
		wc_cells.data[slot].meta = uvec4(0u, wframe, wframe - 0x40000000u, 0u);
		wc_cells.data[slot].anchor.w = uintBitsToFloat(WC_NO_RECORD);
		wc_keys.data[slot] = 0u;
		return;
	}
	atomicAdd(wc_count.data[7], 1u); // live cells (stats)
	wc_cells.data[slot].meta.w = 0u; // this frame's anchor candidates
	bool on_screen = (ddgi.wc_a.x & WC_FLAG_SCREEN) != 0u && wframe - meta.z <= ddgi.wc_b.y;
	if (on_screen) {
		// wc_visible_div: cells on screen relit every N frames (round-robin), new ones at once.
		if (abs(wc_cells.data[slot].eind.a) < 0.5 || ((slot + wframe) % max(ddgi.wc_d.w >> 24u, 1u)) == 0u) {
			uint i = atomicAdd(wc_count.data[0], 1u);
			if (i < ddgi.wc_d.x) {
				wc_list.data[i] = slot;
			}
		}
	} else if (wc_cells.data[slot].lo.a < 0.5 || ((slot + wframe) % max(ddgi.wc_b.z, (wc_count.data[8] + ddgi.wc_d.y - 1u) / ddgi.wc_d.y)) == 0u) {
		// Round-robin: every wc_b.z frames, or slower when the live cells outnumber the per-frame budget (last frame's
		// count), so every cell gets its turn instead of the slots the atomic counter reaches first.
		uint i = atomicAdd(wc_count.data[1], 1u);
		if (i < ddgi.wc_d.y) {
			wc_list.data[ddgi.wc_d.x + i] = slot;
		}
	}
#endif // MODE_WC_SCAN

#ifdef MODE_WC_ARGS
	uint nv = min(wc_count.data[0], ddgi.wc_d.x);
	uint no = min(wc_count.data[1], ddgi.wc_d.y);
	wc_count.data[2] = nv;
	wc_count.data[3] = no;
	wc_count.data[8] = wc_count.data[7];
	wc_count.data[4] = max((nv + no + 63u) / 64u, 1u);
	wc_count.data[5] = 1u;
	wc_count.data[6] = 1u;
#endif // MODE_WC_ARGS

#ifdef MODE_WC_UPDATE
	uint li = gl_GlobalInvocationID.x;
	uint nv = wc_count.data[2];
	uint no = wc_count.data[3];
	if (li >= nv + no) {
		return;
	}
	bool on_screen = li < nv;
	uint slot = on_screen ? wc_list.data[li] : wc_list.data[ddgi.wc_d.x + (li - nv)];
	WCCell c = wc_cells.data[slot];
	vec3 p = c.anchor.xyz;
	vec3 n = oct_to_vec3(unpackSnorm2x16(c.meta.x));
	uint rec_i = floatBitsToUint(c.anchor.w);
	uint seed = (slot * 9781u) ^ (ddgi.wc_a.z * 26699u);
	// Cells on screen are read only for their E_ind when every ray consumer uses coarser cells (wc_hit_lod_bias and
	// wc_refl_lod_bias > 0): no record, direct light or L_o for them (at night the light loop over every lamp).
	bool need_lo = !on_screen || (ddgi.wc_d.w & 0xFFu) == 0u || ((ddgi.wc_d.w >> 8u) & 0xFFu) == 0u;
	if (need_lo && rec_i >= ddgi.wc_b.w) {
		// Anchored by the screen (no instance there; or a stale record): the surface just behind the point.
		float t;
		uint inst;
		uint prim;
		vec2 bary;
		vec3 tr;
		if (gi_closest_hit(p + n * 0.02, -n, 0.0, 0.06, t, inst, prim, bary, tr)) {
			rec_i = inst;
			wc_cells.data[slot].anchor.w = uintBitsToFloat(rec_i);
		}
	}
	// Indirect irradiance / pi at the anchor: cosine rays whose hits read the cells they hit (multi-bounce through the
	// cache; a cell without samples is shaded inline and inserted): wc_b.x per update for cells on screen, wc_d.w bits
	// 16-23 for the others (0: the others take the volume).
	vec3 e = vec3(0.0);
	uint nrays = on_screen ? ddgi.wc_b.x : ((ddgi.wc_d.w >> 16u) & 0xFFu);
	uint source = nrays > 0u ? 1u : 0u;
	if (source == 1u) {
		vec3 tx = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
		vec3 ty = cross(n, tx);
		uint rng = seed;
		vec2 rot = vec2(local_rand(rng), local_rand(rng)); // Cranley-Patterson rotation per cell and frame
		vec3 o = p + n * ddgi.trace.z;
		if (on_screen && ddgi.wc_f.w > 0.0) {
			// wc_view_bias: toward the camera, the segment a screen anchor was seen through (free space).
			vec3 to_cam = ddgi.cam_to_world[3].xyz - p;
			float dc = length(to_cam);
			if (dc > 1e-3 && dot(to_cam, n) > 0.0) {
				o += to_cam * (min(ddgi.wc_f.w * max(dc / ddgi.wc_c.y, 1.0), 0.5 * dc) / dc);
			}
		}
		uint nskip = 0u;
		for (uint r = 0u; r < nrays; r++) {
			vec2 u = fract(vec2((float(r) + 0.5) / float(nrays), float(r) * 0.61803398875) + rot);
			float cr = sqrt(u.x);
			float cphi = 2.0 * M_PI * u.y;
			vec3 d = normalize(tx * (cr * cos(cphi)) + ty * (cr * sin(cphi)) + n * sqrt(max(0.0, 1.0 - u.x)));
			float t;
			uint inst;
			uint prim;
			vec2 bary;
			vec3 tr;
			vec3 l;
			if (!gi_closest_hit(o, d, 0.0, ddgi.trace.w, t, inst, prim, bary, tr)) {
				l = sky_radiance(d);
			} else {
				GIRecord hr = gi_records.data[inst];
				bool back;
				vec3 hn = gi_hit_normal(hr, prim, d, back);
				if (back) {
					uint bfm = (ddgi.misc.w >> 16u) & 3u; // gi_backface
					if (bfm == 1u) {
						nskip++; // Left out of the mean (as the probe blend does).
						continue;
					}
					if (bfm != 2u) {
						continue; // Inside geometry: no light.
					}
					hn = -hn; // gi_backface 2: two-sided, as Cycles shades it.
				}
				vec3 hp = o + d * t;
				bool fresh;
				int sl = wc_find_or_insert(wc_point_key(hp, hn, WC_HIT_LOD_BIAS), fresh);
				if (sl >= 0) {
					wc_touch(sl, hp, hn, inst, seed + r * 0x27d4eb2fu);
				}
				if (sl >= 0 && wc_cells.data[sl].lo.a >= 0.5) {
					l = gi_cell_hit_radiance(sl, hp, hn, -d, hr, inst, prim, bary);
				} else {
					l = gi_shade_hit(hp, hn, -d, hr, inst, prim, bary, seed + r * 7919u);
				}
			}
			l *= tr;
			// Firefly clamp (wc_ray_clamp, the volume's units): a cosine ray that finds the sky's sun disc or a small,
			// very bright surface is a rare, huge sample; with a few rays per update it left cells speckled for many frames
			// (an outdoor wall in the house's exterior views). Like the probes' spike clamp, it trades a little energy
			// from such sources for stable cells.
			float lum = dot(l, vec3(0.2126, 0.7152, 0.0722));
			if (ddgi.wc_e.x > 0.0 && lum > ddgi.wc_e.x) {
				l *= ddgi.wc_e.x / lum;
			}
			e += l;
		}
		e /= float(max(nrays - nskip, 1u));
	} else if (ddgi.misc.z > 0u) {
		e = ddgi_sample_irradiance(p, n, n).rgb * ddgi.trace.y;
	}
	// Blend: running mean up to 1 / wc_c.z samples, faster during a lighting event (ddgi_adapt_frames). A cell that
	// switches its indirect source (on / off screen) keeps at most 8 samples of history, so the new source takes over
	// within a few updates without a jump.
	float ne = abs(c.eind.a);
	if ((source == 1u) != (c.eind.a < 0.0)) {
		ne = min(ne, 8.0);
	}
	float ae = max(1.0 / (ne + 1.0), ddgi.wc_c.z);
	if (ddgi.wc_c.w > 0.0) {
		ae = max(ae, ddgi.wc_c.w);
	}
	vec3 eind = ne > 0.0 ? mix(c.eind.rgb, e, ae) : e;
	wc_cells.data[slot].eind = vec4(eind, (source == 1u ? -1.0 : 1.0) * min(ne + 1.0, 65504.0));
	if (source == 1u) {
		// The variance of one cosine ray's luminance (running, like E_ind): n x (this update's mean - the cell's mean)^2;
		// a new estimate starts from a relative variance of 1. MODE_WC_FILTER's range test reads it.
		const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
		float y = dot(e, lw);
		float m1 = dot(c.eind.rgb, lw);
		float s2 = (ne > 0.0 && c.eind.a < 0.0) ? mix(c.filt.a, float(nrays) * (y - m1) * (y - m1), ae) : float(nrays) * y * y;
		wc_cells.data[slot].filt.a = s2;
	}
	if (need_lo && rec_i < ddgi.wc_b.w) {
		GIRecord rec = gi_records.data[rec_i];
		vec3 lo = (gi_direct_light(p, n, seed ^ 0x9e3779b9u, gi_lightmapped(rec_i)) + eind) * rec.albedo + gi_emission(rec);
		float nl = c.lo.a;
		float al = max(1.0 / (nl + 1.0), ddgi.wc_c.z);
		if (ddgi.wc_c.w > 0.0) {
			al = max(al, ddgi.wc_c.w);
		}
		wc_cells.data[slot].lo = vec4(nl > 0.0 ? mix(c.lo.rgb, lo, al) : lo, min(nl + 1.0, 65504.0));
	}
#endif // MODE_WC_UPDATE

#ifdef MODE_WC_FILTER
	uint li = gl_GlobalInvocationID.x;
	if (li >= wc_count.data[2]) {
		return;
	}
	uint slot = wc_list.data[li];
	WCCell c = wc_cells.data[slot];
	vec3 p = c.anchor.xyz;
	vec3 n = oct_to_vec3(unpackSnorm2x16(c.meta.x));
	uint axis = wc_axis(n);
	// The cell's LOD: the anchor's, or one off it (the screen pass's LOD dither, a camera move across a boundary).
	uint lod0;
	wc_cell_size(p, 0u, lod0);
	uint lod = 0xFFu;
	float s = 0.0;
	ivec3 own = ivec3(0);
	for (int k = 0; k < 3; k++) {
		int lk = int(lod0) + (k == 0 ? 0 : (k == 1 ? 1 : -1));
		if (lk < 0 || lk > 15) {
			continue;
		}
		float sk = ddgi.wc_c.x * exp2(float(lk));
		ivec3 ck = ivec3(floor((p + n * (0.5 * sk)) / sk));
		uvec2 key = wc_key(ck, axis, uint(lk), 0u);
		if (wc_keys.data[slot] == key.x && slot >= key.y && slot < key.y + WC_BUCKET) {
			lod = uint(lk);
			s = sk;
			own = ck;
			break;
		}
	}
	if (lod == 0xFFu) {
		wc_cells.data[slot].filt.rgb = c.eind.rgb; // The anchor maps to another cell now: unfiltered.
		return;
	}
	const vec3 lw = vec3(0.2126, 0.7152, 0.0722);
	uint a = axis >> 1u;
	uint t1 = a == 0u ? 1u : 0u;
	uint t2 = a == 2u ? 1u : 2u;
	int r = int(ddgi.wc_e.z);
	float sig2 = 2.0 * pow(0.75 * float(r), 2.0);
	float k2 = 2.0 * ddgi.wc_e.w * ddgi.wc_e.w;
	float nmax = 2.0 / ddgi.wc_c.z - 1.0; // a running mean's effective samples at its minimum blend weight
	float rays = float(max(ddgi.wc_b.x, 1u));
	float l0 = dot(c.eind.rgb, lw);
	float v0 = c.filt.a / (rays * max(min(abs(c.eind.a), nmax), 1.0)); // the variance of the cell's mean
	vec3 sum = vec3(0.0);
	float wsum = 0.0;
	for (int dy = -r; dy <= r; dy++) {
		for (int dx = -r; dx <= r; dx++) {
			bool self = dx == 0 && dy == 0;
			ivec3 cc = own;
			cc[t1] += dx;
			cc[t2] += dy;
			int sl = self ? int(slot) : wc_find(wc_key(cc, axis, lod, 0u));
			if (sl < 0) {
				continue;
			}
			vec4 e = wc_cells.data[sl].eind;
			float nq = min(abs(e.a), nmax);
			if (nq < 1.0) {
				continue;
			}
			float w = exp(-float(dx * dx + dy * dy) / sig2) * nq;
			if (!self) {
				// The same surface: the neighbour's anchor on this cell's plane (within ~a third of a cell per cell of
				// offset: normal maps tilt the anchors' normals) and a similar normal.
				vec3 aq = wc_cells.data[sl].anchor.xyz;
				vec3 nq3 = oct_to_vec3(unpackSnorm2x16(wc_cells.data[sl].meta.x));
				if (abs(dot(n, aq - p)) > 0.35 * s * (1.0 + float(max(abs(dx), abs(dy)))) || dot(n, nq3) < 0.8) {
					continue;
				}
				if (k2 > 0.0) {
					// Range test: a difference larger than the two cells' noise is a real edge (a contact shadow, a
					// corner's falloff) and keeps its weight low.
					float lq = dot(e.rgb, lw);
					float vq = wc_cells.data[sl].filt.a / (rays * nq);
					float d = l0 - lq;
					w *= exp(-d * d / (k2 * (v0 + vq) + 1e-4 * (l0 + lq) * (l0 + lq) + 1e-20));
				}
			}
			sum += e.rgb * w;
			wsum += w;
		}
	}
	wc_cells.data[slot].filt.rgb = wsum > 0.0 ? sum / wsum : c.eind.rgb;
#endif // MODE_WC_FILTER
}
