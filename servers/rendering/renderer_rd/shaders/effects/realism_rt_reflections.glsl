#[compute]

#version 460

#VERSION_DEFINES

// Realism fork: ray-traced reflections with hit lighting (rt_reflections; Lumen-reflections style).
//   MODE_TRACE     one GGX (VNDF) sample per traced pixel (full or half resolution, jittered 2x2), closest hit
//                  through the RT scene (masked alpha programs), hit lighting = albedo * (sun with an RT shadow
//                  ray + the DDGI volume at the hit, or the sky's irradiance without rt_gi); misses read the sky
//                  at a roughness lod. Pixels rougher than max_roughness (and sky) are skipped.
//   MODE_TEMPORAL  depth-aware upsample of the trace, reprojection with the surface motion, 3x3 clamp, blend.
//   MODE_DENOISE   edge-aware a-trous step whose footprint follows roughness (mirrors stay sharp).
// Output rgb = pre-integrated specular radiance (what a reflection probe returns), a = blend weight.
// GATHER (ddgi_gather, plan #18 first version): the same three passes as a diffuse final gather. One cosine ray per
// traced pixel, `max_roughness` = the gather distance (m). A hit is lit like a reflection hit (albedo * (sun with an
// RT shadow ray + the DDGI volume at the hit)); a miss reads the DDGI volume at the ray's end, facing along the ray
// (the far field: the world cache). Output rgb = irradiance / pi (Godot's ambient_light units), a = 1.
// WC_SCREEN (wc_screen, with GATHER): the world radiance cache's screen pass instead of rays: each traced pixel reads
// the indirect irradiance of the cache cells around it (bilinear in its plane; realism_wc_inc.glsl), claims its own
// cell and marks it on screen (MODE_WC_UPDATE then traces that cell's cosine rays), and mixes in the DDGI volume where
// the cells haven't converged. The GATHER temporal / denoise passes follow.
// Reflection and gather hits read the cache's outgoing radiance instead of their hit lighting with wc_refl_hits.

#ifdef MODE_TRACE
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : enable
#endif

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#include "../oct_inc.glsl"
#include "../realism_ddgi_data_inc.glsl"

#define M_PI 3.14159265359

layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_normal_roughness;

layout(set = 0, binding = 2, std140) uniform Frame {
	mat4 inv_projection;
	mat4 cam_to_world;
	mat4 prev_world_to_clip;
	mat4 sky_xform; // world direction -> radiance map direction
	vec4 sky; // x: border size, y: IBL exposure, z: max lod, w: 1 = radiance valid
	vec4 misc; // x: directional light count, y: normal bias, z: max distance, w: 1 = DDGI valid
	vec4 ambient; // rgb: miss radiance when there is no sky
	// x: rt_refl_clip_k (history range of rough pixels: 0 = the neighbourhood's min / max, > 0 = mean +- k sigma
	// (variance clipping), < 0 = unclamped); y: rt_refl_clip_roughness (the roughness from which x applies);
	// z: rt_refl_hit_radius (0 = off: the denoise radius follows roughness only; > 0 = it also grows with the hit
	// distance, x this gain); w: tan(vertical fov / 2) / (render height / 2), the angle of one pixel.
	vec4 refl_ext;
}
frame;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	ivec2 trace_size;
	uint frame_index;
	uint trace_div;
	float max_roughness;
	float temporal_alpha;
	int step_size;
	float denoise_scale;
	uint pad0; // DENOISE: 1 = the last step (writes the blend weight)
	uint rough_skip; // rt_refl_rough_skip: temporal / denoise skip pixels too rough to be composited
}
params;

#define RT_REFL_FIREFLY 0x1000u // rough_skip bit 12 (reflections only): rt_refl_firefly
#define RT_REFL_HASH_NOISE 0x2000u // rough_skip bit 13 (reflections only): rt_refl_hash_noise
#define RT_REFL_EMISSIVE 0x4000u // rough_skip bit 14 (reflections only): rt_refl_emissive (hits add their glow x 1)
#define RT_REFL_VIEW 0x8000u // rough_skip bit 15: the reflection trace (not the RT gather); view-only emitters count
#define RT_REFL_DEBUG 0x30000u // rough_skip bits 16-17 (reflection trace): rt_refl_debug 1 / 2, false-colour hit facts (one-off)
#define RT_REFL_FLAGS (RT_REFL_FIREFLY | RT_REFL_HASH_NOISE | RT_REFL_EMISSIVE | RT_REFL_VIEW | RT_REFL_DEBUG)
// realism_gi_emission_view_only emitters (record flag 2; the realism addon's emissive_area_lights) share their highlight
// with their area light by roughness: reflection hits show it below REALISM_EMITTER_SPEC_LO, the light's LTC lobe above
// REALISM_EMITTER_SPEC_HI (scene_forward_lights_inc.glsl, same constants), crossfaded between.
#define REALISM_EMITTER_SPEC_LO 0.08
#define REALISM_EMITTER_SPEC_HI 0.2

ivec2 trace_jitter() {
	if (params.trace_div <= 1u) {
		return ivec2(0);
	}
	uint k = params.frame_index & 3u;
	return ivec2(k & 1u, k >> 1u);
}

vec3 view_from_depth(vec2 uv, float depth) {
	vec4 p = frame.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return p.xyz / p.w;
}

vec4 normal_roughness_at(ivec2 p) {
	vec4 nr = texelFetch(source_normal_roughness, p, 0);
	float r = nr.w;
	if (r > 0.5) {
		r = 1.0 - r; // dynamic objects store 1 - roughness
	}
	r /= (127.0 / 255.0);
	return vec4(normalize(nr.xyz * 2.0 - 1.0), clamp(r, 0.0, 1.0));
}

float blend_weight(float roughness) {
	return 1.0 - smoothstep(params.max_roughness * 0.75, params.max_roughness, roughness);
}

float ign(vec2 p) {
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

#ifdef MODE_TRACE
#define MAX_DIRECTIONAL_LIGHTS 8
#define MAX_MASK_TEXTURES 64
#define ALPHA_PROGRAM_TEXTURE 1u
#define ALPHA_PROGRAM_PERFORATED 2u
#define OPAQUE_INSTANCE_ID 0x7FFFFFu
#define NO_NORMALS 0xFFFFFFFFu
#define RECORD_FLAG_TWO_SIDED 1u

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

struct GIRecord {
	vec3 albedo;
	uint tri_offset;
	vec3 nx;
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
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D out_radiance;

layout(set = 1, binding = 2, std430) restrict readonly buffer GIRecords {
	GIRecord data[];
}
gi_records;

layout(set = 1, binding = 3, std430) restrict readonly buffer TriNormals {
	uint data[];
}
tri_normals;

layout(set = 1, binding = 4, std430) restrict readonly buffer MaskIndices {
	uint data[];
}
mask_idx;

layout(set = 1, binding = 5, std430) restrict readonly buffer MaskUVs {
	vec2 data[];
}
mask_uv;

layout(set = 1, binding = 6, std430) restrict readonly buffer MaskRecords {
	MaskedRecord data[];
}
mask_rec;

layout(set = 1, binding = 7) uniform texture2D mask_textures[MAX_MASK_TEXTURES];
layout(set = 1, binding = 8) uniform sampler mask_sampler;

layout(set = 1, binding = 9) uniform texture2D ddgi_irradiance_atlas;
layout(set = 1, binding = 10) uniform texture2D ddgi_distance_atlas;
layout(set = 1, binding = 11) uniform texture2D ddgi_probe_data;
layout(set = 1, binding = 12) uniform sampler linear_sampler; // linear, mipmaps, clamp

#ifdef USE_RADIANCE_OCTMAP_ARRAY
layout(set = 1, binding = 13) uniform texture2DArray radiance_octmap;
#else
layout(set = 1, binding = 13) uniform texture2D radiance_octmap;
#endif

layout(set = 1, binding = 14, std140) uniform DirectionalLights {
	DirectionalLightData data[MAX_DIRECTIONAL_LIGHTS];
}
directional_lights;

layout(set = 1, binding = 15, std140) uniform DDGIParamsBlock {
	DDGIParamsData data;
}
ddgi_block;
#define ddgi ddgi_block.data
#define DDGI_SAMPLER linear_sampler
#define DDGI_PROBE_DATA(m_texel) texelFetch(sampler2D(ddgi_probe_data, linear_sampler), m_texel, 0)

// World radiance cache (wc_*).
#define WC_SET 2
#define WC_BINDING_KEYS 0
#define WC_BINDING_CELLS 1
#include "../realism_wc_inc.glsl"
#ifndef GATHER
layout(r16f, set = 1, binding = 16) uniform restrict writeonly image2D out_hit_dist; // ray length (m); 0 = not traced
#endif
#endif // MODE_TRACE

#ifdef MODE_TEMPORAL
layout(set = 1, binding = 0) uniform sampler2D current_noisy;
layout(set = 1, binding = 1) uniform sampler2D history_prev;
layout(rgba16f, set = 1, binding = 2) uniform restrict writeonly image2D history_out;
#endif

#ifdef MODE_DENOISE
layout(set = 1, binding = 0) uniform sampler2D denoise_in;
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D denoise_out;
#ifndef GATHER
layout(set = 1, binding = 2) uniform sampler2D hit_dist_in; // the trace's ray lengths (trace resolution)
#endif
#endif

#ifdef MODE_TRACE
#include "../realism_ddgi_inc.glsl"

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

vec3 sky_radiance(vec3 p_dir, float p_lod) {
	if (frame.sky.w < 0.5) {
		return frame.ambient.rgb;
	}
	vec3 d = normalize(mat3(frame.sky_xform) * p_dir);
	vec2 uv = vec3_to_oct_with_border(d, vec2(frame.sky.x, 1.0 - 2.0 * frame.sky.x));
#ifdef USE_RADIANCE_OCTMAP_ARRAY
	vec3 c = textureLod(sampler2DArray(radiance_octmap, linear_sampler), vec3(uv, floor(p_lod + 0.5)), 0.0).rgb;
#else
	vec3 c = textureLod(sampler2D(radiance_octmap, linear_sampler), uv, p_lod).rgb;
#endif
	return c * frame.sky.y;
}

// Traversal with the masked surfaces' alpha programs (a macro: ray queries stay out of function parameters).
#define TRACE_QUERY(m_rq)                                                                                                                                                                                            \
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(m_rq); rq_guard++) {                                                                                                                                                                               \
		if (rayQueryGetIntersectionTypeEXT(m_rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {                                                                                                            \
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(m_rq, false);                                                                                                                                 \
			if (rec_i == OPAQUE_INSTANCE_ID || masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(m_rq, false)), rayQueryGetIntersectionBarycentricsEXT(m_rq, false), rayQueryGetIntersectionFrontFaceEXT(m_rq, false))) { \
				rayQueryConfirmIntersectionEXT(m_rq);                                                                                                                                                                \
			}                                                                                                                                                                                                    \
		}                                                                                                                                                                                                        \
	}

// GGX visible-normal sample (Heitz 2018) in tangent space (z = normal).
vec3 sample_ggx_vndf(vec3 v, float alpha, vec2 u) {
	vec3 vh = normalize(vec3(alpha * v.x, alpha * v.y, v.z));
	float lensq = vh.x * vh.x + vh.y * vh.y;
	vec3 t1 = lensq > 0.0 ? vec3(-vh.y, vh.x, 0.0) * inversesqrt(lensq) : vec3(1.0, 0.0, 0.0);
	vec3 t2 = cross(vh, t1);
	float r = sqrt(u.x);
	float phi = 2.0 * M_PI * u.y;
	float p1 = r * cos(phi);
	float p2 = r * sin(phi);
	float s = 0.5 * (1.0 + vh.z);
	p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
	vec3 nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
	return normalize(vec3(alpha * nh.x, alpha * nh.y, max(0.0, nh.z)));
}
#endif // MODE_TRACE

void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
#ifdef MODE_TRACE
	ivec2 tp = p;
	if (any(greaterThanEqual(tp, params.trace_size))) {
		return;
	}
	p = min(tp * int(params.trace_div) + trace_jitter(), params.size - 1);
#endif
	if (any(greaterThanEqual(p, params.size))) {
		return;
	}
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	bool sky = depth <= 0.0;

#ifdef MODE_TRACE
	vec4 nr = normal_roughness_at(p);
#ifdef GATHER
	if (sky) {
#else
	if (sky || nr.w > params.max_roughness) {
#endif
		imageStore(out_radiance, tp, vec4(0.0, 0.0, 0.0, -1.0)); // Sky / too rough: not traced.
#ifndef GATHER
		imageStore(out_hit_dist, tp, vec4(0.0));
#endif
		return;
	}
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec3 n = normalize(mat3(frame.cam_to_world) * nr.xyz);
	vec3 v = normalize(frame.cam_to_world[3].xyz - world_pos);
#ifdef WC_SCREEN
	{
		vec3 vol = frame.misc.w > 0.5 ? ddgi_sample_irradiance(world_pos, n, v).rgb : vec3(0.0);
		// wc_screen_distance: beyond the range the volume alone (no cells claimed), faded over its last 20 %.
		float range_w = 1.0 - smoothstep(0.8 * ddgi.wc_e.y, ddgi.wc_e.y, lin_depth);
		if (range_w <= 0.0) {
			imageStore(out_radiance, tp, vec4(vol * DDGI_VIEW_SCALE(ddgi), lin_depth));
			return;
		}
		int own;
		uvec2 own_key;
		// wc_lod_dither: each pixel picks its cells' LOD with a random offset of up to +-wc_f.x / 2 octaves, so no hard seam
		// marks a LOD boundary (cells straddling it are touched from both sides; the temporal pass averages the pick).
		float lod_jitter = ddgi.wc_f.x > 0.0 ? ddgi.wc_f.x * (wc_rand01(uint(p.x) * 0x9e3779b9u + uint(p.y) * 0x85ebca6bu + 0x2545f491u) - 0.5) : 0.0;
		vec4 e = wc_bilinear(world_pos, n, (ddgi.wc_a.x & WC_FLAG_FILTER) != 0u ? 2u : 1u, float(ddgi.wc_d.z), 0u, lod_jitter, own, own_key);
		bool fresh = false;
		if (own < 0) {
			own = wc_find_or_insert(own_key, fresh);
		}
		if (own >= 0) {
			// On screen: its update traces cosine rays; the anchor is a uniform pick among this frame's pixels of the cell
			// (a new cell's record is found by the update).
			wc_cells.data[own].meta.z = ddgi.wc_a.z;
			if (fresh) {
				wc_cells.data[own].anchor.w = uintBitsToFloat(WC_NO_RECORD);
			}
			wc_touch(own, world_pos, n, WC_NO_RECORD, uint(p.x) * 0x9e3779b9u + uint(p.y) * 0x85ebca6bu);
		}
		// Converged cells covering at least half of the bilinear footprint replace the volume.
		vec3 cache = e.a > 1e-4 ? e.rgb / e.a : vol;
		vec3 res = mix(vol, cache, clamp(e.a * 2.0, 0.0, 1.0) * range_w) * DDGI_VIEW_SCALE(ddgi);
		imageStore(out_radiance, tp, vec4(res, lin_depth));
		return;
	}
#endif
	// Tangent frame around n.
	vec3 tx = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
	vec3 ty = cross(n, tx);
	float alpha = max(nr.w * nr.w, 0.001);
	float g = float(params.frame_index);
	vec2 u = vec2(fract(ign(vec2(p) + 5.588238 * g)), fract(ign(vec2(p.yx) + 3.17 * g) + 0.61803398875 * g));
#ifndef GATHER
	if ((params.rough_skip & RT_REFL_HASH_NOISE) != 0u) {
		// rt_refl_hash_noise: the two IGN dimensions are correlated (both diagonal gradients of the pixel position), so
		// a 1-sample GGX lobe draws directions in diagonal bands: streaks on rough floors that the temporal clamp keeps.
		// A PCG hash per pixel and frame gives independent dimensions.
		uint hs = uint(p.x) * 1973u + uint(p.y) * 9277u + uint(params.frame_index) * 26699u;
		hs = hs * 747796405u + 2891336453u;
		uint h1 = ((hs >> ((hs >> 28u) + 4u)) ^ hs) * 277803737u;
		h1 = (h1 >> 22u) ^ h1;
		uint h2 = h1 * 747796405u + 2891336453u;
		h2 = ((h2 >> ((h2 >> 28u) + 4u)) ^ h2) * 277803737u;
		h2 = (h2 >> 22u) ^ h2;
		u = vec2(float(h1 >> 8u), float(h2 >> 8u)) * (1.0 / 16777216.0);
	}
#endif
	vec3 vt = vec3(dot(v, tx), dot(v, ty), dot(v, n));
#ifdef GATHER
	// Cosine-weighted direction: the mean of the samples' radiance is irradiance / pi.
	float cr = sqrt(u.x);
	float cphi = 2.0 * M_PI * u.y;
	vec3 dir = normalize(tx * (cr * cos(cphi)) + ty * (cr * sin(cphi)) + n * sqrt(max(0.0, 1.0 - u.x)));
	float tmax = params.max_roughness;
#else
	vec3 h = sample_ggx_vndf(vt, alpha, u);
	h = normalize(tx * h.x + ty * h.y + n * h.z);
	vec3 dir = reflect(-v, h);
	if (dot(dir, n) <= 0.0) {
		dir = reflect(-v, n);
	}
	float tmax = frame.misc.z;
#endif
	vec3 origin = world_pos + n * (frame.misc.y * (1.0 + 0.02 * lin_depth));

	rayQueryEXT rq;
#ifdef GATHER
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0x01, origin, 0.0005, dir, tmax);
#else
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0x05, origin, 0.0005, dir, tmax); // MASK_SOLID | MASK_EMISSIVE: emitters show in mirrors (their shadow rays keep 0x01)
#endif
	TRACE_QUERY(rq);
	vec3 radiance;
	float hit_len = tmax; // a miss: the far field (sky) counts as the ray's full length
	if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
#ifdef GATHER
		// Far field from the world cache: the volume's irradiance at the ray's end, facing along the ray, is the
		// (cosine-blurred) radiance arriving from beyond it.
		radiance = frame.misc.w > 0.5 ? ddgi_sample_irradiance(origin + dir * tmax, dir, -dir).rgb * DDGI_VIEW_SCALE(ddgi) : sky_radiance(dir, frame.sky.z);
#else
		radiance = sky_radiance(dir, nr.w * frame.sky.z);
#endif
	} else {
		float t = rayQueryGetIntersectionTEXT(rq, true);
		hit_len = t;
		uint inst = uint(rayQueryGetIntersectionInstanceIdEXT(rq, true));
		GIRecord rec = gi_records.data[inst];
		uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
		vec3 hn = -dir;
		if (rec.tri_offset != NO_NORMALS) {
			vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[rec.tri_offset + prim]));
			hn = normalize(vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no)));
		}
		if (dot(hn, dir) > 0.0) {
			hn = -hn; // Seen from behind (two-sided, or a backface): shade the facing side.
		}
		vec3 hit = origin + dir * t;
		bool cached = false;
		if ((ddgi.wc_a.x & WC_FLAG_REFL_HITS) != 0u && distance(hit, frame.cam_to_world[3].xyz) < ddgi.wc_e.y) {
			// wc_refl_hits: the cache's outgoing radiance around the hit (bilinear in its plane; it includes the hit's local
			// lights and emission) instead of a sun shadow ray + a volume sample, for hits within wc_screen_distance of the
			// camera (farther cells are coarse, and a cell fresh after a camera jump, lit from a few anchors, could show a
			// sunlit facade where it is shadowed: a bright patch reflected in a glossy wall of the house's exterior views)
			// and from cells with wc_screen_min_samples samples. The hit's own cell is claimed and kept.
			int own;
			uvec2 own_key;
			vec4 l = wc_bilinear(hit, hn, 0u, float(ddgi.wc_d.z), WC_REFL_LOD_BIAS, 0.0, own, own_key);
			bool fresh = false;
			if (own < 0) {
				own = wc_find_or_insert(own_key, fresh);
			}
			if (own >= 0) {
				wc_touch(own, hit, hn, inst, uint(p.x) * 0x9e3779b9u + uint(p.y) * 0x85ebca6bu + 0x1234567u);
			}
			if (l.a > 1e-3) {
				radiance = l.rgb / l.a / max(ddgi.local.w, 1e-20); // The volume's units -> this view's exposure.
				cached = true;
			}
		}
		vec3 light = vec3(0.0);
		for (uint i = 0u; !cached && i < min(uint(frame.misc.x), uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
			vec3 L = normalize(mat3(frame.cam_to_world) * directional_lights.data[i].direction);
			float ndl = dot(hn, L);
			if (ndl <= 0.0) {
				continue;
			}
			float vis = 1.0;
			if (directional_lights.data[i].shadow_opacity > 0.001) {
				rayQueryEXT sq;
				rayQueryInitializeEXT(sq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x01, hit + hn * 0.01, 0.0005, L, 2000.0);
				TRACE_QUERY(sq);
				vis = rayQueryGetIntersectionTypeEXT(sq, true) != gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 - directional_lights.data[i].shadow_opacity : 1.0;
			}
			light += directional_lights.data[i].color * directional_lights.data[i].energy * (ndl * vis / M_PI);
		}
		if (cached) {
		} else if (frame.misc.w > 0.5) {
			light += ddgi_sample_irradiance(hit, hn, -dir).rgb * DDGI_VIEW_SCALE(ddgi);
		} else {
			light += sky_radiance(hn, frame.sky.z); // No volume: the sky's (blurred) light from above the hit.
		}
		// ddgi_emissive: the hit's own glow (the world cache's radiance already has it). rt_refl_emissive: reflections add it at
		// gain 1 (x exposure, pad0's bits) whatever ddgi_emissive is, cached hits too when the cache has none, so emitters
		// whose light reaches the GI as area lights (addon emissive_area_lights) still show in mirrors (ue-parity emis_area2)
		const bool refl_emit = (params.rough_skip & RT_REFL_EMISSIVE) != 0u;
		if (!cached) {
			radiance = rec.albedo * light;
		}
		// View-only emitters: diffuse GI (and so the world cache) leaves them out; the reflection trace adds them, cached hits
		// too, scaled by the share of the highlight the reflection carries at this pixel's roughness.
		const bool view_only = (rec.flags & 2u) != 0u;
		const bool add = view_only ? (params.rough_skip & RT_REFL_VIEW) != 0u : (cached ? (refl_emit && ddgi.extra.y <= 0.0) : (refl_emit || ddgi.extra.y > 0.0));
		if (add && (rec.emission_rg | rec.emission_b) != 0u) {
			const float gain = view_only ? uintBitsToFloat(params.pad0) * (1.0 - smoothstep(REALISM_EMITTER_SPEC_LO, REALISM_EMITTER_SPEC_HI, nr.w)) : (refl_emit ? uintBitsToFloat(params.pad0) : ddgi.extra.y / max(ddgi.local.w, 1e-20));
			radiance += vec3(unpackHalf2x16(rec.emission_rg), unpackHalf2x16(rec.emission_b).x) * gain;
		}
		const uint dbg = (params.rough_skip & RT_REFL_DEBUG) >> 16u;
		if (dbg == 1u) { // R: record flag 2 (view-only), G: emission in the record, B: glow added
			radiance = vec3(view_only ? 1.0 : 0.0, (rec.emission_rg | rec.emission_b) != 0u ? 1.0 : 0.0, add ? 1.0 : 0.0);
		} else if (dbg == 2u) { // R: nr.w x 4 (0.08 -> 0.32), G: gain > 0 (gain x 0.5 clamped), B: a cached (world cache) hit
			const float g2 = view_only ? uintBitsToFloat(params.pad0) * (1.0 - smoothstep(REALISM_EMITTER_SPEC_LO, REALISM_EMITTER_SPEC_HI, nr.w)) : 0.0;
			radiance = vec3(nr.w * 4.0, clamp(g2 * 0.5, 0.0, 1.0), cached ? 1.0 : 0.0);
		}
	}
	imageStore(out_radiance, tp, vec4(radiance, lin_depth));
#ifndef GATHER
	imageStore(out_hit_dist, tp, vec4(hit_len));
#endif
#endif // MODE_TRACE

#ifdef MODE_TEMPORAL
	if (sky) {
		imageStore(history_out, p, vec4(0.0));
		return;
	}
	vec4 nr = normal_roughness_at(p);
#ifndef GATHER
	if ((params.rough_skip & 1u) != 0u && blend_weight(nr.w) <= 0.0) {
		imageStore(history_out, p, vec4(0.0)); // rt_refl_rough_skip: too rough to be traced or composited
		return;
	}
#endif
	// Current: depth-aware weights over the nearest traced texels.
	vec3 cur = vec3(0.0);
	vec3 mn = vec3(1e9);
	vec3 mx = vec3(-1e9);
	vec3 m1 = vec3(0.0);
	vec3 m2 = vec3(0.0);
	float mcount = 0.0;
	{
		vec2 f = vec2(p - trace_jitter()) / float(params.trace_div);
		ivec2 b = ivec2(floor(f));
		vec2 w = f - vec2(b);
		float wsum = 0.0;
#ifdef GATHER
		// rt_gather_upsample (the gather's rough_skip slot, bits 0-3; q3-engine11, made cheap by q3-engine12):
		// geometry-aware upsampling. The stock loop below weights the traced texels by their depth difference alone:
		// across a convex corner (a column's edge) the depth is continuous but the other face's light isn't (a dark,
		// wobbly fringe). With it on, the four bilinear texels are weighted by their distance from this pixel's tangent
		// plane, their positions rebuilt from the linear depth the trace stored with them (no depth fetches; the loop's
		// own fetches are reused, so the texture unit, which bounds this pass, does no extra work on flat surfaces), and
		// their normals (cos^8) are read only for texels off the plane by more than rt_gather_planar_tol (bits 4-11, x
		// the weight scale): edges and curved surfaces. A pixel whose four texels have no support takes the ring texel
		// nearest in depth instead of nothing (a dark line along silhouettes).
		bool geo = (params.rough_skip & 15u) != 0u;
		float planar_tol = float((params.rough_skip >> 4u) & 0xFFu) * 0.01;
		vec4 sv[4];
		float best_w = 0.0;
		vec3 best = vec3(0.0);
#endif
		for (int y = -1; y <= 2; y++) {
			for (int x = -1; x <= 2; x++) {
				ivec2 t = clamp(b + ivec2(x, y), ivec2(0), params.trace_size - 1);
				vec4 s = texelFetch(current_noisy, t, 0);
#ifdef GATHER
				if (x >= 0 && y >= 0 && x <= 1 && y <= 1) {
					sv[y * 2 + x] = s; // The four bilinear texels, for the geometric weights below.
				}
#endif
				if (s.a <= 0.0) {
					continue;
				}
				float dz = abs(s.a - lin_depth);
				float dw = exp(-dz / (0.02 * lin_depth + 0.01));
#ifdef GATHER
				if (dw > best_w) {
					best_w = dw; // The fallback: the texel of the 4x4 ring nearest in depth.
					best = s.rgb;
				}
#endif
				bool inner4 = x >= 0 && y >= 0 && x <= 1 && y <= 1;
#ifdef GATHER
				if (dw > 0.1 && !(geo && inner4)) { // (geo: the four bilinear texels join the clamp range below, by their geometric weight)
#else
				if (dw > 0.1) {
					m1 += s.rgb; // rt_refl_clip_k > 0: moments for variance clipping
					m2 += s.rgb * s.rgb;
					mcount += 1.0;
#endif
					mn = min(mn, s.rgb);
					mx = max(mx, s.rgb);
				}
				if (!inner4) {
					continue; // The 4x4 ring only feeds the clamp range.
				}
				float wb = (x == 0 ? 1.0 - w.x : w.x) * (y == 0 ? 1.0 - w.y : w.y);
				float ww = (wb + 1e-3) * dw;
#ifndef GATHER
				if ((params.rough_skip & RT_REFL_FIREFLY) != 0u) {
					// rt_refl_firefly: luminance-weighted (1 / (1 + Y)) average of the traced samples, as in Karis's
					// TAA. A sample that hit a small bright emitter (an LED strip seen in a glossy metal) counts at
					// most as much as a sample of luminance ~1 instead of spreading as a sparkle; a uniform patch
					// (all samples alike) averages to its own value, so bright reflections keep their level.
					ww /= 1.0 + dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
				}
#endif
				cur += s.rgb * ww;
				wsum += ww;
			}
		}
		cur = wsum > 1e-4 ? cur / wsum : vec3(0.0);
#ifdef GATHER
		if (geo) {
			vec3 pn = nr.xyz;
			float geo_scale = 0.01 * lin_depth + 0.005;
			// A texel's view position from its stored linear depth: perspective, x / z and y / z are linear in the pixel
			// (one extra unprojection gives their step); orthographic, x and y are, and z is the depth.
			bool persp = frame.inv_projection[2][3] != 0.0;
			vec3 d1 = view_from_depth(uv + 1.0 / vec2(params.size), depth);
			vec2 base_xy = persp ? view_pos.xy / lin_depth : view_pos.xy;
			vec2 step_xy = (persp ? d1.xy / -d1.z : d1.xy) - base_xy;
			ivec2 jit = trace_jitter();
			vec4 pdv = vec4(-1.0);
			bool off = false;
			for (int i = 0; i < 4; i++) {
				if (sv[i].a > 0.0) {
					ivec2 t = clamp(b + ivec2(i & 1, i >> 1), ivec2(0), params.trace_size - 1);
					vec2 dq = vec2(min(t * int(params.trace_div) + jit, params.size - 1) - p);
					vec2 qxy = base_xy + dq * step_xy;
					vec3 qpos = persp ? vec3(qxy, -1.0) * sv[i].a : vec3(qxy, -sv[i].a);
					pdv[i] = abs(dot(pn, qpos - view_pos));
					off = off || pdv[i] > planar_tol * geo_scale;
				}
			}
			vec4 gw4 = mix(vec4(0.0), exp(-pdv / geo_scale), greaterThanEqual(pdv, vec4(0.0)));
			if (off) {
				for (int i = 0; i < 4; i++) {
					if (pdv[i] > planar_tol * geo_scale) {
						ivec2 t = clamp(b + ivec2(i & 1, i >> 1), ivec2(0), params.trace_size - 1);
						float c = max(dot(pn, normal_roughness_at(min(t * int(params.trace_div) + jit, params.size - 1)).xyz), 0.0);
						c *= c;
						c *= c;
						gw4[i] *= c * c;
					}
				}
			}
			for (int i = 0; i < 4; i++) {
				if (gw4[i] > 0.1) {
					// The history clamp range takes the bilinear texels of this pixel's surface only: with depth weights the
					// other face of a corner widened it and the fringe survived in the history.
					mn = min(mn, sv[i].rgb);
					mx = max(mx, sv[i].rgb);
				}
			}
			vec4 ww4 = (vec4((1.0 - w.x) * (1.0 - w.y), w.x * (1.0 - w.y), (1.0 - w.x) * w.y, w.x * w.y) + 1e-3) * gw4;
			float gsum = ww4.x + ww4.y + ww4.z + ww4.w;
			if (gsum >= 0.05) {
				cur = (sv[0].rgb * ww4.x + sv[1].rgb * ww4.y + sv[2].rgb * ww4.z + sv[3].rgb * ww4.w) / gsum;
			} else if (best_w > 0.0) {
				cur = best; // No support among the four nearest texels.
			}
		}
#endif
		if (mn.x > mx.x) {
			mn = cur;
			mx = cur;
		}
	}
	vec3 result = cur;
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec4 pc = frame.prev_world_to_clip * vec4(world_pos, 1.0);
	if (pc.w > 0.0) {
		vec2 puv = (pc.xy / pc.w) * 0.5 + 0.5;
		if (all(greaterThanEqual(puv, vec2(0.0))) && all(lessThanEqual(puv, vec2(1.0)))) {
			vec4 hist = textureLod(history_prev, puv, 0.0);
			float prev_lin = pc.w; // view-space distance of this point in the previous frame
			if (hist.a > 0.0 && abs(hist.a - prev_lin) < 0.05 * prev_lin + 0.02) {
				// Mirrors move with the view: shorter history; rough lobes accumulate longer.
#ifdef GATHER
				float a = params.temporal_alpha;
#else
				float a = mix(0.5, params.temporal_alpha, clamp(nr.w / 0.3, 0.0, 1.0));
#endif
				vec3 h = clamp(hist.rgb, mn, mx);
#ifndef GATHER
				// rt_refl_clip_k (default 0 = off): rough lobes traced at 1 spp hit a small bright source (a window)
				// in few texels; the 4x4 min / max then drops it wherever none of them hit this frame, which cuts the
				// glow's tails to a hard core (hl_windows floor). k > 0: the range is the neighbourhood's mean +- k sigma;
				// k < 0: no clamp (ghosting risk, for A/B), both from rt_refl_clip_roughness up.
				if (frame.refl_ext.x != 0.0 && nr.w >= frame.refl_ext.y) {
					if (frame.refl_ext.x < 0.0) {
						h = hist.rgb;
					} else if (mcount > 0.0) {
						vec3 mu = m1 / mcount;
						vec3 sd = sqrt(max(m2 / mcount - mu * mu, vec3(0.0)));
						h = clamp(hist.rgb, mu - frame.refl_ext.x * sd, mu + frame.refl_ext.x * sd);
					}
				}
#endif
				result = mix(h, cur, a);
			}
		}
	}
	imageStore(history_out, p, vec4(result, lin_depth));
#endif // MODE_TEMPORAL

#ifdef MODE_DENOISE
	vec4 c = texelFetch(denoise_in, p, 0);
	vec4 nr = normal_roughness_at(p);
#ifdef GATHER
	float wgt = sky ? 0.0 : 1.0;
#else
	float wgt = sky ? 0.0 : blend_weight(nr.w);
#endif
	// Alpha: linear depth between steps (edge weights), the blend weight after the last step (pad0 = 1).
	float out_a = params.pad0 == 1u ? wgt : (sky ? 0.0 : lin_depth);
	// Footprint ~ roughness: rougher lobes blur more (in pixels at step 1); mirrors are left sharp.
	float radius_px = nr.w * 8.0 * params.denoise_scale;
#ifndef GATHER
	if (frame.refl_ext.z > 0.0 && !sky) {
		// rt_refl_hit_radius (default 0 = off): the lobe blurs the reflected image by ~ alpha x the hit distance, which
		// seen from the camera through the surface subtends alpha x hit / (hit + depth); in pixels that can be far wider
		// than the roughness-only radius for distant hits (a window across the room).
		float hd = texelFetch(hit_dist_in, min(p / int(params.trace_div), params.trace_size - 1), 0).r;
		float ang = nr.w * nr.w * hd / (hd + lin_depth);
		radius_px = max(radius_px, min(frame.refl_ext.z * ang / max(frame.refl_ext.w, 1e-6), 64.0));
	}
#endif
#ifdef GATHER
	if (sky || params.denoise_scale <= 0.0) {
#else
	if (sky || params.denoise_scale <= 0.0 || nr.w < 0.05 || float(params.step_size) > radius_px * 1.5 || ((params.rough_skip & ~RT_REFL_FLAGS) != 0u && wgt <= 0.0)) {
#endif
		imageStore(denoise_out, p, vec4(c.rgb, out_a));
		return;
	}
	vec3 acc = c.rgb;
	float wsum = 1.0;
	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			if (x == 0 && y == 0) {
				continue;
			}
			ivec2 q = clamp(p + ivec2(x, y) * params.step_size, ivec2(0), params.size - 1);
			vec4 s = texelFetch(denoise_in, q, 0);
			if (s.a <= 0.0) {
				continue;
			}
			vec4 nq = normal_roughness_at(q);
			float wz = exp(-abs(s.a - lin_depth) / (0.02 * lin_depth + 0.01));
#ifdef GATHER
			float wn = pow(max(dot(nr.xyz, nq.xyz), 0.0), 16.0);
			float wr = 1.0;
#else
			float wn = pow(max(dot(nr.xyz, nq.xyz), 0.0), 32.0);
			float wr = exp(-abs(nq.w - nr.w) * 10.0);
#endif
			float ws = (x == 0 || y == 0) ? 0.5 : 0.25;
			float w = ws * wz * wn * wr;
			acc += s.rgb * w;
			wsum += w;
		}
	}
	// Keep the depth in alpha for the next step; the last step writes the weight (see the C++ side).
	imageStore(denoise_out, p, vec4(acc / wsum, out_a));
#endif // MODE_DENOISE
}
