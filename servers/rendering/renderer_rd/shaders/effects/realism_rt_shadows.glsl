#[compute]

#version 460

#VERSION_DEFINES

// Realism fork: ray-traced sun shadows (UE-style shadow mask).
//   MODE_TRACE     one or more shadow rays per pixel toward a point sampled on the sun disc
//                  (interleaved-gradient / golden-ratio noise, rotated per frame) -> noisy visibility,
//                  plus a penumbra estimate: blocker distance * sun angular diameter, in pixels
//   MODE_TEMPORAL  reprojects last frame's history with the previous camera, rejects disocclusions
//                  (stored linear depth), clamps to the current 3x3 neighbourhood, blends; keeps the
//                  penumbra estimate and the history length; with trace_div 2 it first upsamples the
//                  half-resolution trace (bilinear x depth weights over the 4 nearest traced pixels)
//                  With rt_trace_scale < 1 (trace_div 2) it traces one pixel per 2x2 block, rotated over the
//                  block every frame, into the top-left trace_size region of the noisy image.
//   MODE_DENOISE   edge-aware a-trous step (depth + normal weights) whose spatial extent follows the
//                  penumbra (Gaussian with sigma = penumbra px): sharp contact shadows and thin light
//                  streaks stay sharp, wide penumbras are smoothed; run with step 1, 2, 4
//   MODE_TRACE_LOCAL  many-light shadows (rt_local_stochastic, MegaLights-style; Heitz et al. 2018 ratio estimator):
//                  per traced pixel, rt_local_spp shadowed local lights are picked with probability proportional to
//                  their unshadowed Lambert contribution w_i (reservoir sampling over the scene's light list) and each
//                  gets one shadow ray toward a jittered point on the light. The mean visibility of the picks is an
//                  unbiased estimate of R = sum(w_i V_i) / sum(w_i), the shadowed / unshadowed ratio of the pixel's
//                  local lighting; the same temporal + a-trous passes denoise it, and the Forward+ shader multiplies
//                  every shadowed local light by R instead of sampling its shadow map. Cost: one ALU loop over the
//                  lights and rt_local_spp rays per traced pixel, whatever the number of shadowed lights.
//                  v2 (rt_local_light_cull, MegaLights-style light lists): per 16 px screen tile, a bitmask of the
//                  shadowed lights kept for that tile (MODE_LIGHT_MASK). A light is dropped from a tile when a pick
//                  found it blocked there and none found it visible over the last CULL_RING frames, and added again
//                  as soon as a pick finds it visible. The Forward+ opaque pass skips the dropped lights (the cost
//                  of its light loop then follows the lights that reach the tile, not every light in range). The
//                  picks mix two strategies (one-sample MIS, balance heuristic): in proportion to w_i over the kept
//                  lights, and with probability rt_local_explore over all lights (finds lights that became visible).
//                  The estimate stays R_all = sum(w_i V_i) / sum_all(w_i), independent of the tile's light set, so the
//                  denoiser can cross tile borders; the last denoise pass multiplies it by k = sum_all(w) /
//                  sum_kept(w) (computed by the trace, upsampled within the tile), so the forward's kept lights x R
//                  carry the light of every visible light, the dropped ones included while they are rediscovered.
//   MODE_LIGHT_MASK  once per frame before the trace: per tile, kept = (kept & ~(blocked & ~visible)) | visible over
//                  the ring of recent discoveries (all lights after a reset), and the Forward+ mask of the frame's
//                  omni / spot / area light buffers (header: tiles_x, words per type; then 3 x CULL_WORDS per tile).
// Texel layout of every intermediate (rgba16f): r visibility, g linear depth (0 = sky),
// b penumbra width in pixels (0 = no blocker seen), a history length in frames (the local trace's output: k).

#define CULL_TILE 16 // px of the internal resolution
#define CULL_WORDS 8 // 256 lights per mask (lights beyond are never dropped)
#define CULL_LIGHTS 256u
#define CULL_RING 8 // frames of discoveries

#if defined(MODE_TRACE) || defined(MODE_TRACE_LOCAL)
#define TRACE_ANY
#extension GL_EXT_ray_query : require
#extension GL_EXT_nonuniform_qualifier : enable
#endif

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#define MAX_DIRECTIONAL_LIGHTS 8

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

layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_normal_roughness;

layout(set = 0, binding = 2, std140) uniform Frame {
	mat4 inv_projection; // clip -> view (corrected projection, as used for rendering)
	mat4 cam_to_world;
	mat4 prev_world_to_clip; // previous frame's corrected projection * view
}
frame;

// The renderer's own directional light buffer: the sun is picked with the same rule as the
// Forward+ shader (first directional light with shadows), so trace and shading always agree.
layout(set = 0, binding = 3, std140) uniform DirectionalLights {
	DirectionalLightData data[MAX_DIRECTIONAL_LIGHTS];
}
directional_lights;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	uint frame_index;
	uint spp;

	float normal_bias;
	float temporal_alpha;
	int step_size;
	uint directional_light_count;

	float fallback_tan_half; // used when the light's angular size is 0
	float denoise_scale; // sigma = penumbra px * denoise_scale; 0 = no penumbra weighting
	int probe_x; // Debug: the pixel whose first shadow ray reports its blocker (-1 = off).
	int probe_y;

	ivec2 trace_size; // trace resolution: ceil(size / trace_div)
	int trace_div; // 1 = full-resolution trace; 2 = one traced pixel per 2x2 block (rt_trace_scale <= 0.75)
	int denoise_radius; // bits 0-7: a-trous kernel radius, 2 = 5x5 B3 spline (default), 1 = 3x3 (rt_denoise_taps 9);
	// bit 8: skip uniform pixels (rt_denoise_skip): converged, fully lit or fully shadowed with the 4 cross
	// neighbours at this step the same, so the weighted mean would be (almost) the centre value.

	uint local_count; // MODE_TRACE_LOCAL: lights in the list
	float local_near; // rt_local_near: shadow rays stop this far short of the light (a shadow map's near plane)
	float local_pen_floor_px; // rt_local_denoise_px: minimum filter width where a blocker was seen
	uint local_flags; // bit 0: light cull on (v2 tile masks); bit 1: reset the masks; bit 2: MODE_DENOISE multiplies by k

	ivec2 tiles; // CULL_TILE px tiles of the internal resolution
	uint ring; // this frame's discovery slot (0 .. CULL_RING - 1)
	float explore; // rt_local_explore: share of picks over all lights (the rest over the tile's kept lights)
}
params;

// Light cull buffer (MODE_TRACE_LOCAL, MODE_LIGHT_MASK): kept[tiles][CULL_WORDS], then the discovery ring
// visible[CULL_RING][tiles][CULL_WORDS] and blocked[CULL_RING][tiles][CULL_WORDS] (bit = local light index).
uint cull_kept_at(uint p_tile, uint p_w) {
	return p_tile * uint(CULL_WORDS) + p_w;
}
uint cull_vis_at(uint p_slot, uint p_tile, uint p_w) {
	return (uint(params.tiles.x * params.tiles.y) * (1u + p_slot) + p_tile) * uint(CULL_WORDS) + p_w;
}
uint cull_blk_at(uint p_slot, uint p_tile, uint p_w) {
	return (uint(params.tiles.x * params.tiles.y) * (1u + uint(CULL_RING) + p_slot) + p_tile) * uint(CULL_WORDS) + p_w;
}

#if defined(MODE_TRACE_LOCAL) || defined(MODE_LIGHT_MASK)
// The renderer's local lights, world space (RealismRT::set_local_lights; the same record as the GI volume's
// GILocalLight in realism_gi.glsl): colour = linear colour x energy in the clustered renderer's units.
struct LocalLight {
	vec3 position;
	float inv_range;
	vec3 color;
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

// A shadowed light the tile masks may drop (partly opaque shadows never leave a light fully dark).
bool local_light_cullable(LocalLight p_l) {
	return (p_l.flags & 4u) != 0u && p_l.shadow_opacity >= 0.999;
}
#endif

#ifdef TRACE_ANY
layout(set = 1, binding = 0) uniform accelerationStructureEXT tlas;
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D out_visibility;

// Masked (alpha-tested / perforated) surfaces: non-opaque BLAS geometry whose instance custom index
// selects a record; every candidate hit runs the record's alpha program on the interpolated UV.
#define OPAQUE_INSTANCE_ID 0x7FFFFFu
#define MAX_MASK_TEXTURES 64
#define ALPHA_PROGRAM_TEXTURE 1u
#define ALPHA_PROGRAM_PERFORATED 2u
#define ALPHA_PROGRAM_TRANSMIT 3u // rt_transmittance: never blocks, passes p0.rgb

struct MaskedRecord {
	uint idx_offset;
	uint uv_offset;
	uint program;
	uint tex_index;
	vec4 p0; // texture: threshold, uv scale xy, uv offset x | perforated: pitch, radius, square
	vec4 p1; // texture: uv offset y, alpha multiplier, 1 = red channel
};

layout(set = 1, binding = 2, std430) restrict readonly buffer MaskIndices {
	uint data[];
}
mask_idx;

layout(set = 1, binding = 3, std430) restrict readonly buffer MaskUVs {
	vec2 data[];
}
mask_uv;

layout(set = 1, binding = 4, std430) restrict readonly buffer MaskRecords {
	MaskedRecord data[];
}
mask_rec;

layout(set = 1, binding = 5) uniform texture2D mask_textures[MAX_MASK_TEXTURES];
layout(set = 1, binding = 6) uniform sampler mask_sampler;

layout(set = 1, binding = 7, std430) restrict writeonly buffer Probe {
	uint instance; // TLAS instance index of the blocker, 0xFFFFFFFF = lit
	uint primitive;
	float t;
	uint valid;
}
probe;

#ifdef MODE_TRACE_LOCAL
layout(set = 1, binding = 8, std430) restrict readonly buffer LocalLights {
	LocalLight data[];
}
local_lights;

layout(set = 1, binding = 9, std430) restrict buffer LightCull {
	uint data[];
}
cull_buf;

// ies_profiles: the IES profile atlas (white placeholder when no light has a profile).
layout(set = 1, binding = 10) uniform texture2D ies_atlas;
#define REALISM_IES_ATLAS ies_atlas
#define REALISM_IES_SAMPLER mask_sampler
#include "../realism_ies_inc.glsl"
#endif

bool masked_hit_blocks(uint rec_i, uint prim, vec2 bary, bool front) {
	MaskedRecord r = mask_rec.data[rec_i];
	uint base = r.idx_offset + prim * 3u;
	vec2 uv = mask_uv.data[r.uv_offset + mask_idx.data[base]] * (1.0 - bary.x - bary.y) +
			mask_uv.data[r.uv_offset + mask_idx.data[base + 1u]] * bary.x +
			mask_uv.data[r.uv_offset + mask_idx.data[base + 2u]] * bary.y;
	if (r.program == ALPHA_PROGRAM_PERFORATED) {
		// Same holes as perforated.gdshader (back faces shift the grid by half a pitch).
		vec2 g = uv / r.p0.x + (front ? vec2(0.0) : vec2(0.5));
		vec2 f = fract(g) - 0.5;
		float d = r.p0.z > 0.5 ? max(abs(f.x), abs(f.y)) : length(f);
		return d >= r.p0.y / r.p0.x;
	}
	uv = uv * r.p0.yz + vec2(r.p0.w, r.p1.x);
	vec4 t = textureLod(sampler2D(mask_textures[nonuniformEXT(r.tex_index)], mask_sampler), uv, 0.0);
	float a = (r.p1.z > 0.5 ? t.r : t.a) * r.p1.y;
	if (r.p0.x < 0.0) {
		// rt_blend_as_mask 2 (a blended surface traced as masked, stochastic): blocks with probability alpha, from a hash of
		// the hit and the invocation (a per-ray number; soft edges give partial shadow, as Cycles' stochastic alpha).
		uint h = floatBitsToUint(bary.x) * 0x9e3779b9u ^ floatBitsToUint(bary.y) * 0x85ebca6bu ^ prim * 0xc2b2ae35u ^ (gl_GlobalInvocationID.x * 0x27d4eb2du + gl_GlobalInvocationID.y * 0x165667b1u + gl_GlobalInvocationID.z * 0x2545f491u);
		h ^= h >> 16u;
		h *= 0x7feb352du;
		h ^= h >> 15u;
		h *= 0x846ca68bu;
		h ^= h >> 16u;
		return a > float(h >> 8u) * (1.0 / 16777216.0);
	}
	return a >= r.p0.x;
}
#endif

#ifdef MODE_TEMPORAL
layout(set = 1, binding = 0) uniform sampler2D current_noisy;
layout(set = 1, binding = 1) uniform sampler2D history_prev;
layout(rgba16f, set = 1, binding = 2) uniform restrict writeonly image2D history_out;
#endif

#ifdef MODE_DENOISE
layout(set = 1, binding = 0) uniform sampler2D denoise_in;
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D denoise_out;
layout(set = 1, binding = 2) uniform sampler2D trace_in; // this frame's trace (local: a = k), for local_flags bit 2
#endif

#ifdef MODE_LIGHT_MASK
layout(set = 1, binding = 0, std430) restrict buffer LightCull {
	uint data[];
}
cull_buf;

layout(set = 1, binding = 1, std430) restrict buffer ForwardMask {
	uint data[];
}
fwd_mask;

layout(set = 1, binding = 2, std430) restrict readonly buffer LocalLights {
	LocalLight data[];
}
local_lights;

// Per local light: (forward light type << 16) | index in the frame's omni / spot / area buffer; 0xFFFFFFFF = not in it.
layout(set = 1, binding = 3, std430) restrict readonly buffer LightMap {
	uint data[];
}
light_map;
#endif

vec3 view_from_depth(vec2 uv, float depth) {
	vec4 p = frame.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return p.xyz / p.w;
}

vec3 decode_normal_view(ivec2 p) {
	return normalize(texelFetch(source_normal_roughness, p, 0).xyz * 2.0 - 1.0);
}

// World size of one pixel at linear depth z (inv_projection[1][1] = tan(fov_y / 2)).
float pixel_footprint(float z) {
	return 2.0 * abs(frame.inv_projection[1][1]) * z / float(params.size.y);
}

// Which pixel of its 2x2 block a trace thread covers this frame (all 4 over 4 frames).
ivec2 trace_jitter() {
	if (params.trace_div <= 1) {
		return ivec2(0);
	}
	const ivec2 j[4] = ivec2[](ivec2(0, 0), ivec2(1, 1), ivec2(1, 0), ivec2(0, 1));
	return j[params.frame_index & 3u];
}

#ifdef MODE_TEMPORAL
// This frame's noisy visibility at full-resolution pixel p. With a reduced-resolution trace: bilinear weights over
// the 4 nearest traced pixels, times a depth-similarity weight (no shadow bleeding across depth edges); if none
// matches, the closest in depth.
vec4 current_at(ivec2 p, float z) {
	if (params.trace_div <= 1) {
		return texelFetch(current_noisy, p, 0);
	}
	vec2 f = vec2(p - trace_jitter()) / float(params.trace_div);
	ivec2 b = ivec2(floor(f));
	vec2 w = f - vec2(b);
	vec4 acc = vec4(0.0);
	float wsum = 0.0;
	vec4 best = vec4(1.0, z, 0.0, 1.0); // nothing traced nearby: lit, no penumbra
	float best_dz = 1e30;
	for (int y = 0; y <= 1; y++) {
		for (int x = 0; x <= 1; x++) {
			vec4 s = texelFetch(current_noisy, clamp(b + ivec2(x, y), ivec2(0), params.trace_size - 1), 0);
			if (s.g <= 0.0) {
				continue; // sky sample
			}
			float dz = abs(s.g - z);
			float wb = (x == 0 ? 1.0 - w.x : w.x) * (y == 0 ? 1.0 - w.y : w.y);
			float ww = (wb + 1e-3) * exp(-dz / (0.02 * z + 0.01));
			acc += s * ww;
			wsum += ww;
			if (dz < best_dz) {
				best_dz = dz;
				best = s;
			}
		}
	}
	return wsum > 1e-4 ? acc / wsum : best;
}
#endif

float ign(vec2 p) { // Interleaved gradient noise (Jimenez 2014): a blue-ish per-pixel pattern.
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

#ifdef MODE_TRACE_LOCAL
// Unshadowed Lambert irradiance factor of light p_i at p_pos / p_n (the clustered renderer's falloffs; as
// local_light_unshadowed in realism_gi.glsl).
vec3 local_light_unshadowed(uint p_i, vec3 p_pos, vec3 p_n) {
	LocalLight l = local_lights.data[p_i];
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
	return l.color * (atten * ndl);
}

float local_rand(inout uint p_state) {
	p_state = p_state * 747796405u + 2891336453u;
	uint w = ((p_state >> ((p_state >> 28u) + 4u)) ^ p_state) * 277803737u;
	return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
}

// A point on light p_i for a shadow ray from p_pos: jittered over its sphere of radius light_size (omni / spot) or
// over its rectangle (area). r_radius: the emitter's half size seen from p_pos (penumbra estimate).
vec3 local_light_point(uint p_i, vec3 p_pos, inout uint p_rng, out float r_radius) {
	LocalLight l = local_lights.data[p_i];
	float u1 = local_rand(p_rng);
	float u2 = local_rand(p_rng);
	if ((l.flags & 3u) == 2u) {
		r_radius = 0.5 * max(length(l.area_a), length(l.area_b));
		return l.position + l.area_a * (u1 - 0.5) + l.area_b * (u2 - 0.5);
	}
	r_radius = max(l.size, 0.0);
	if (l.size <= 0.0) {
		return l.position;
	}
	vec3 L = normalize(l.position - p_pos);
	vec3 t = normalize(abs(L.y) < 0.99 ? cross(L, vec3(0.0, 1.0, 0.0)) : cross(L, vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(L, t);
	float r = sqrt(u1) * l.size;
	float phi = 6.28318530718 * u2;
	return l.position + (t * cos(phi) + b * sin(phi)) * r;
}

// 1 = the segment toward p_target is free (stopping rt_local_near short of it); r_t: the blocker's distance.
float local_visibility(vec3 p_origin, vec3 p_target, out float r_t) {
	vec3 d = p_target - p_origin;
	float len = length(d);
	float tmax = len - max(params.local_near, 0.01);
	r_t = 0.0;
	if (tmax <= 0.001) {
		return 1.0;
	}
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x01, p_origin, 0.0005, d / len, tmax);
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
			if (rec_i == OPAQUE_INSTANCE_ID ||
					masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) {
				rayQueryConfirmIntersectionEXT(rq);
			}
		}
	}
	if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
		r_t = rayQueryGetIntersectionTEXT(rq, true);
		return 0.0;
	}
	return 1.0;
}
#endif

#ifdef MODE_TRACE_LOCAL
shared uint s_kept[CULL_WORDS];
shared uint s_vis[CULL_WORDS];
shared uint s_blk[CULL_WORDS];

// Light i is in this tile's kept set (lights past CULL_LIGHTS are never dropped).
bool kept_bit(uint p_i) {
	return p_i >= CULL_LIGHTS || ((s_kept[p_i >> 5u] >> (p_i & 31u)) & 1u) != 0u;
}

// One traced pixel: r = the noisy estimate of R_all = sum(w_i V_i) / sum_all(w_i), g = linear depth, b = penumbra px,
// a = k = sum_all(w) / sum_kept(w) (1 without culling).
vec4 trace_local(ivec2 p_tp, bool p_cull) {
	ivec2 p = min(p_tp * params.trace_div + trace_jitter(), params.size - 1); // full-resolution pixel it traces
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	bool sky = depth <= 0.0;
	float vis = 1.0;
	float pen_px = 0.0;
	float kfac = 1.0;
	if (!sky && params.local_count > 0u) {
		vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		vec3 n = normalize(mat3(frame.cam_to_world) * decode_normal_view(p));
		vec3 origin = world_pos + n * (params.normal_bias * (1.0 + 0.02 * lin_depth));
		// spp picks in proportion to the shadowed lights' unshadowed weights, in one pass: a streaming reservoir per pick
		// driven by a single uniform that is rescaled at every candidate (keep: u < w/S -> u /= w/S, else
		// u = (u - w/S) / (1 - w/S)). The pick is then a monotone function of u (an inverse CDF in reverse order), so
		// stratified blue-noise u (interleaved gradient noise rotated per frame) makes neighbouring pixels pick different
		// lights in proportion, which the a-trous passes average far better than independent picks. Two reservoirs per
		// pick: over the tile's kept lights (a) and over all lights (b, exploration).
		const uint MAX_PICKS = 4u;
		const uint NONE = 0xFFFFFFFFu;
		uint spp = clamp(params.spp, 1u, MAX_PICKS);
		float fi = float(params.frame_index);
		float u0 = ign(vec2(p) + 5.588238 * fi);
		float u1 = ign(vec2(p) + 5.588238 * fi + vec2(41.0, 17.0));
		float uc = ign(vec2(p.yx) + 3.17 * fi + vec2(13.0, 71.0));
		float ua[MAX_PICKS];
		float ub[MAX_PICKS];
		uint pa[MAX_PICKS];
		uint pb[MAX_PICKS];
		for (uint j = 0u; j < MAX_PICKS; j++) {
			ua[j] = fract(u0 + float(j) / float(spp));
			ub[j] = fract(u1 + float(j) / float(spp));
			pa[j] = NONE;
			pb[j] = NONE;
		}
		float w_all = 0.0;
		float w_kept = 0.0;
		for (uint i = 0u; i < params.local_count; i++) {
			uint fl = local_lights.data[i].flags;
			float op = local_lights.data[i].shadow_opacity;
			if ((fl & 4u) == 0u || op <= 0.001) {
				continue;
			}
			float w = dot(local_light_unshadowed(i, world_pos, n), vec3(0.2126, 0.7152, 0.0722));
			if (w <= 0.0) {
				continue;
			}
			w_all += w;
			if (p_cull) {
				float qb = w / w_all;
				for (uint j = 0u; j < spp; j++) {
					if (ub[j] < qb) {
						pb[j] = i;
						ub[j] = ub[j] / qb;
					} else {
						ub[j] = (ub[j] - qb) / max(1.0 - qb, 1e-7);
					}
				}
			}
			if (!p_cull || op < 0.999 || kept_bit(i)) {
				w_kept += w;
				float qa = w / w_kept;
				for (uint j = 0u; j < spp; j++) {
					if (ua[j] < qa) {
						pa[j] = i;
						ua[j] = ua[j] / qa;
					} else {
						ua[j] = (ua[j] - qa) / max(1.0 - qa, 1e-7);
					}
				}
			}
		}
		if (w_all > 0.0) {
			float k = w_kept > 0.0 ? min(w_all / w_kept, 1000.0) : 1.0;
			// Exploration share: none when no light with weight here is dropped, all picks when every one is.
			float alpha = w_kept <= 0.0 ? 1.0 : (k <= 1.0001 ? 0.0 : clamp(params.explore, 0.0, 1.0));
			uint rng = (uint(p.x) * 73856093u) ^ (uint(p.y) * 19349663u) ^ (params.frame_index * 83492791u);
			float vsum = 0.0;
			float pen_sum = 0.0;
			uint blocked = 0u;
			uint picks = 0u;
			for (uint j = 0u; j < spp; j++) {
				bool use_b = fract(uc + float(j) / float(spp)) < alpha;
				uint i = use_b ? pb[j] : pa[j];
				if (i == NONE) {
					continue;
				}
				float radius;
				vec3 target_pt = local_light_point(i, world_pos, rng, radius);
				float t;
				float v = local_visibility(origin, target_pt, t);
				float op = local_lights.data[i].shadow_opacity;
				bool kept_i = !p_cull || op < 0.999 || kept_bit(i);
				// One-sample MIS (balance heuristic) over the two strategies: the estimate of R_all is
				// f_i / (W_all q_i) with q_i = (1 - alpha) [kept] w_i / W_kept + alpha w_i / W_all.
				float q = kept_i ? (1.0 - alpha) * k + alpha : alpha;
				vsum += mix(1.0, v, op) / max(q, 1e-4);
				if (p_cull && i < CULL_LIGHTS && op >= 0.999) {
					if (v > 0.5) {
						atomicOr(s_vis[i >> 5u], 1u << (i & 31u));
					} else {
						atomicOr(s_blk[i >> 5u], 1u << (i & 31u));
					}
				}
				if (v < 0.5) {
					// Penumbra on the receiver ~ blocker distance x emitter size / (blocker -> emitter distance).
					float D = distance(origin, target_pt);
					pen_sum += t * 2.0 * radius / max(D - t, 0.01);
					blocked++;
				}
				picks++;
			}
			if (picks > 0u) {
				vis = vsum / float(picks);
			}
			if (blocked > 0u) {
				// Stochastic light selection is noisy even under hard shadows: at least local_pen_floor_px of filtering.
				pen_px = max((pen_sum / float(blocked)) / pixel_footprint(lin_depth), params.local_pen_floor_px);
			}
			kfac = k;
		}
	}
	return vec4(vis, sky ? 0.0 : lin_depth, pen_px, kfac);
}
#endif

#ifdef MODE_DENOISE
// k = sum_all(w) / sum_kept(w) of the local trace at full-resolution pixel p: bilinear x depth weights over the nearest
// traced pixels of the same tile (the kept set, hence k, changes at tile borders).
float trace_k_at(ivec2 p_p, float p_z) {
	if (params.trace_div <= 1) {
		return texelFetch(trace_in, p_p, 0).a;
	}
	ivec2 tile = p_p / CULL_TILE;
	vec2 f = vec2(p_p - trace_jitter()) / float(params.trace_div);
	ivec2 b = ivec2(floor(f));
	vec2 w = f - vec2(b);
	float acc = 0.0;
	float wsum = 0.0;
	for (int y = 0; y <= 1; y++) {
		for (int x = 0; x <= 1; x++) {
			ivec2 q = clamp(b + ivec2(x, y), ivec2(0), params.trace_size - 1);
			if (any(notEqual((q * params.trace_div) / CULL_TILE, tile))) {
				continue;
			}
			vec4 s = texelFetch(trace_in, q, 0);
			if (s.g <= 0.0) {
				continue;
			}
			float wb = (x == 0 ? 1.0 - w.x : w.x) * (y == 0 ? 1.0 - w.y : w.y);
			float ww = (wb + 1e-3) * exp(-abs(s.g - p_z) / (0.02 * p_z + 0.01));
			acc += s.a * ww;
			wsum += ww;
		}
	}
	if (wsum > 1e-4) {
		return acc / wsum;
	}
	return texelFetch(trace_in, clamp(p_p / params.trace_div, ivec2(0), params.trace_size - 1), 0).a;
}
#endif

void main() {
#ifdef MODE_TRACE_LOCAL
	{
		// The workgroup's 8x8 traced pixels lie in one CULL_TILE tile (trace_div 1 or 2).
		const bool cull = (params.local_flags & 1u) != 0u;
		ivec2 t2 = clamp(ivec2(gl_WorkGroupID.xy) * (8 * params.trace_div) / CULL_TILE, ivec2(0), max(params.tiles - 1, ivec2(0)));
		uint tile = uint(t2.y * params.tiles.x + t2.x);
		uint li = gl_LocalInvocationIndex;
		if (li < uint(CULL_WORDS)) {
			s_kept[li] = cull ? cull_buf.data[cull_kept_at(tile, li)] : 0xFFFFFFFFu;
			s_vis[li] = 0u;
			s_blk[li] = 0u;
		}
		memoryBarrierShared();
		barrier();
		ivec2 tp = ivec2(gl_GlobalInvocationID.xy);
		if (all(lessThan(tp, params.trace_size))) {
			imageStore(out_visibility, tp, trace_local(tp, cull));
		}
		memoryBarrierShared();
		barrier();
		if (cull && li < uint(CULL_WORDS)) {
			if (s_vis[li] != 0u) {
				atomicOr(cull_buf.data[cull_vis_at(params.ring, tile, li)], s_vis[li]);
			}
			if (s_blk[li] != 0u) {
				atomicOr(cull_buf.data[cull_blk_at(params.ring, tile, li)], s_blk[li]);
			}
		}
		return;
	}
#endif
#ifdef MODE_LIGHT_MASK
	{
		ivec2 t2 = ivec2(gl_GlobalInvocationID.xy);
		if (any(greaterThanEqual(t2, params.tiles))) {
			return;
		}
		uint tile = uint(t2.y * params.tiles.x + t2.x);
		bool reset = (params.local_flags & 2u) != 0u;
		if (tile == 0u) {
			fwd_mask.data[0] = uint(params.tiles.x); // header: tiles per row (0 = no culling), words per light type
			fwd_mask.data[1] = uint(CULL_WORDS);
			fwd_mask.data[2] = 1u;
			fwd_mask.data[3] = 0u;
		}
		for (uint w = 0u; w < uint(CULL_WORDS); w++) {
			uint va = 0u;
			uint ba = 0u;
			for (uint h = 0u; h < uint(CULL_RING); h++) {
				if (reset || h == params.ring) {
					cull_buf.data[cull_vis_at(h, tile, w)] = 0u; // the slot this frame's trace fills
					cull_buf.data[cull_blk_at(h, tile, w)] = 0u;
					continue;
				}
				va |= cull_buf.data[cull_vis_at(h, tile, w)];
				ba |= cull_buf.data[cull_blk_at(h, tile, w)];
			}
			// Dropped: seen blocked and never visible over the ring; added: seen visible; otherwise unchanged.
			cull_buf.data[cull_kept_at(tile, w)] = reset ? 0xFFFFFFFFu : ((cull_buf.data[cull_kept_at(tile, w)] & ~ba) | va);
		}
		uint base = 4u + tile * 3u * uint(CULL_WORDS);
		for (uint w = 0u; w < 3u * uint(CULL_WORDS); w++) {
			fwd_mask.data[base + w] = 0xFFFFFFFFu;
		}
		uint n = min(params.local_count, CULL_LIGHTS);
		for (uint i = 0u; i < n; i++) {
			if (!local_light_cullable(local_lights.data[i]) || ((cull_buf.data[cull_kept_at(tile, i >> 5u)] >> (i & 31u)) & 1u) != 0u) {
				continue;
			}
			uint m = light_map.data[i];
			uint type = m >> 16u;
			uint idx = m & 0xFFFFu;
			if (m == 0xFFFFFFFFu || type > 2u || idx >= CULL_LIGHTS) {
				continue;
			}
			uint a = base + type * uint(CULL_WORDS) + (idx >> 5u);
			fwd_mask.data[a] &= ~(1u << (idx & 31u));
		}
		return;
	}
#endif
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
#ifdef TRACE_ANY
	ivec2 tp = p; // trace texel
	if (any(greaterThanEqual(tp, params.trace_size))) {
		return;
	}
	p = min(tp * params.trace_div + trace_jitter(), params.size - 1); // full-resolution pixel it traces
#endif
	if (any(greaterThanEqual(p, params.size))) {
		return;
	}
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	bool sky = depth <= 0.0; // reverse-Z: far plane = 0

#ifdef MODE_TRACE
	int sun = -1;
	for (uint i = 0u; i < min(params.directional_light_count, uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
		if (directional_lights.data[i].shadow_opacity > 0.001) {
			sun = int(i);
			break;
		}
	}
	float vis = 1.0;
	float pen_px = 0.0;
	if (!sky && sun >= 0) {
		vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		vec3 n = normalize(mat3(frame.cam_to_world) * decode_normal_view(p));
		// direction points toward the light, in view space (Forward+ lights in view space).
		vec3 L = normalize(mat3(frame.cam_to_world) * directional_lights.data[sun].direction);
		// size = 1 - cos(angular diameter): recover the half angle.
		float size_c = directional_lights.data[sun].size;
		float tan_half_light = size_c > 0.0 ? tan(0.5 * acos(clamp(1.0 - size_c, -1.0, 1.0))) : params.fallback_tan_half;
		// Orthonormal basis around L for sampling the sun disc.
		vec3 t = normalize(abs(L.y) < 0.99 ? cross(L, vec3(0.0, 1.0, 0.0)) : cross(L, vec3(1.0, 0.0, 0.0)));
		vec3 b = cross(L, t);
		float tan_half = tan_half_light;
		// Offset along the normal (scaled with distance) and slightly toward the sun: avoids self-hits.
		vec3 origin = world_pos + n * (params.normal_bias * (1.0 + 0.02 * lin_depth)) + L * 0.002;
		uint hits = 0u;
		float hit_t = 0.0;
		float vis_sum = 0.0; // rt_transmittance: unblocked samples count the light transmissive surfaces let through
		uint spp = max(params.spp, 1u);
		// rt_shadow_backface_skip (local_flags bit 8, sun trace only): facing away from the sun = no direct sun, no ray.
		const bool back_skip = (params.local_flags & 0x100u) != 0u && dot(n, L) <= 0.0;
		for (uint s = 0u; s < (back_skip ? 0u : spp); s++) {
			float g = float(params.frame_index * spp + s);
			float u1 = fract(ign(vec2(p) + 5.588238 * g) + 0.0);
			float u2 = fract(ign(vec2(p.yx) + 3.17 * g) + 0.61803398875 * g);
			// Uniform point on the unit disc (polar), scaled to the sun's angular radius.
			float r = sqrt(u1);
			float phi = 6.28318530718 * u2;
			vec3 dir = normalize(L + (t * (r * cos(phi)) + b * (r * sin(phi))) * tan_half);
			rayQueryEXT rq;
			float tr = 1.0;
			rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x03, origin, 0.0005, dir, 2000.0);
			for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
				// Only masked and transmissive geometry is non-opaque: alpha programs, or the transmittance (luminance;
				// no normal here, so the declared normal-incidence value).
				if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
					uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
					if (rec_i != OPAQUE_INSTANCE_ID && mask_rec.data[rec_i].program == ALPHA_PROGRAM_TRANSMIT) {
						tr *= dot(mask_rec.data[rec_i].p0.rgb, vec3(0.2126, 0.7152, 0.0722));
					} else if (rec_i == OPAQUE_INSTANCE_ID ||
							masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) {
						rayQueryConfirmIntersectionEXT(rq);
					}
				}
			}
			bool blocked = rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT;
			if (blocked) {
				hits++;
				hit_t += rayQueryGetIntersectionTEXT(rq, true);
			} else {
				vis_sum += tr;
			}
			if (s == 0u && p.x == params.probe_x && p.y == params.probe_y) {
				probe.instance = blocked ? uint(rayQueryGetIntersectionInstanceIdEXT(rq, true)) : 0xFFFFFFFFu;
				probe.primitive = blocked ? uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true)) : 0u;
				probe.t = blocked ? rayQueryGetIntersectionTEXT(rq, true) : -1.0;
				probe.valid = 1u;
			}
		}
		vis = vis_sum / float(spp);
		if (hits > 0u) {
			// Penumbra width on the receiver ~ blocker distance * angular diameter (first hit found, so
			// an over-estimate when several blockers overlap), in pixels at this depth.
			float d = hit_t / float(hits);
			pen_px = max(d * 2.0 * tan_half / pixel_footprint(lin_depth), 1e-3);
		}
	}
	imageStore(out_visibility, tp, vec4(vis, sky ? 0.0 : lin_depth, pen_px, 1.0));
#endif

#ifdef MODE_TEMPORAL
	vec4 cur = current_at(p, lin_depth);
	float result = cur.r;
	float pen = cur.b;
	float hist_len = 1.0;
	if (!sky) {
		// 3x3 neighbourhood range of the current noisy visibility (clamps stale history).
		float mn = cur.r;
		float mx = cur.r;
		if (params.trace_div <= 1) {
			for (int y = -1; y <= 1; y++) {
				for (int x = -1; x <= 1; x++) {
					float v = texelFetch(current_noisy, clamp(p + ivec2(x, y), ivec2(0), params.size - 1), 0).r;
					mn = min(mn, v);
					mx = max(mx, v);
				}
			}
		} else {
			// Reduced-resolution trace: the 3x3 traced texels around this pixel, at a similar depth.
			ivec2 b = ivec2(floor(vec2(p - trace_jitter()) / float(params.trace_div) + 0.5));
			for (int y = -1; y <= 1; y++) {
				for (int x = -1; x <= 1; x++) {
					vec4 sv = texelFetch(current_noisy, clamp(b + ivec2(x, y), ivec2(0), params.trace_size - 1), 0);
					if (sv.g > 0.0 && abs(sv.g - lin_depth) < 0.05 * lin_depth + 0.05) {
						mn = min(mn, sv.r);
						mx = max(mx, sv.r);
					}
				}
			}
		}
		vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		vec4 prev_clip = frame.prev_world_to_clip * vec4(world_pos, 1.0);
		vec3 prev_ndc = prev_clip.xyz / prev_clip.w;
		vec2 prev_uv = prev_ndc.xy * 0.5 + 0.5;
		if (all(greaterThanEqual(prev_uv, vec2(0.0))) && all(lessThanEqual(prev_uv, vec2(1.0)))) {
			// rt_shadow_nojit (local_flags bit 9): with this frame's jitter in the previous matrix a still surface lands on
			// its own texel, read as is (no bilinear resampling); off, the bilinear fetch as before.
			const vec2 hq = prev_uv * vec2(params.size) - 0.5;
			const ivec2 hn = clamp(ivec2(round(hq)), ivec2(0), params.size - 1);
			vec4 hist = (params.local_flags & 0x200u) != 0u && length(hq - vec2(hn)) < 0.01 ? texelFetch(history_prev, hn, 0) : textureLod(history_prev, prev_uv, 0.0);
			float expected = prev_clip.w; // linear depth in the previous view (perspective w = -z_view)
			if (hist.g > 0.0 && abs(hist.g - expected) < 0.05 * expected + 0.02) {
				float h = clamp(hist.r, mn - 0.05, mx + 0.05);
				result = mix(h, cur.r, max(params.temporal_alpha, 1.0 / (hist.a + 1.0)));
				hist_len = min(hist.a + 1.0, 64.0);
				// Penumbra estimate: follow frames that saw a blocker, fade slowly when none does.
				pen = cur.b > 0.0 ? (hist.b > 0.0 ? mix(hist.b, cur.b, 0.25) : cur.b) : hist.b * 0.97;
			}
		}
	}
	imageStore(history_out, p, vec4(result, sky ? 0.0 : lin_depth, pen, hist_len));
#endif

#ifdef MODE_DENOISE
	vec4 c = texelFetch(denoise_in, p, 0);
	float out_v = c.r;
	bool uniform_skip = false;
	if (!sky && (params.denoise_radius & 0x100) != 0 && c.a >= 4.0 && (c.r >= 0.999 || c.r <= 0.001)) {
		// Most of the frame is fully lit or in umbra: 4 fetches decide it instead of 25 (+25 normal fetches).
		uniform_skip = true;
		const ivec2 o[4] = ivec2[](ivec2(1, 0), ivec2(-1, 0), ivec2(0, 1), ivec2(0, -1));
		for (int i = 0; i < 4; i++) {
			vec4 s = texelFetch(denoise_in, clamp(p + o[i] * params.step_size, ivec2(0), params.size - 1), 0);
			if (s.g > 0.0 && abs(s.r - c.r) > 0.001) {
				uniform_skip = false;
				break;
			}
		}
	}
	if (!sky && !uniform_skip) {
		vec3 n0 = decode_normal_view(p);
		// Young history (disocclusion) has 1-spp noise everywhere: allow a wider footprint until it settles.
		float sigma_min = c.a < 4.0 ? 3.0 / c.a : 0.5;
		float wsum = 0.0;
		float vsum = 0.0;
		const float k5[3] = float[](0.375, 0.25, 0.0625); // B3 spline (5x5)
		const float k3[2] = float[](0.5, 0.25); // linear B-spline (3x3), for the mobile budget
		int r = (params.denoise_radius & 0xFF) <= 1 ? 1 : 2;
		for (int y = -r; y <= r; y++) {
			for (int x = -r; x <= r; x++) {
				ivec2 q = clamp(p + ivec2(x, y) * params.step_size, ivec2(0), params.size - 1);
				vec4 s = texelFetch(denoise_in, q, 0);
				if (s.g <= 0.0) {
					continue; // sky
				}
				float wd = exp(-abs(s.g - c.g) / (0.02 * c.g + 0.01));
				float wn = pow(max(dot(n0, decode_normal_view(q)), 0.0), 32.0);
				float sigma = clamp(max(c.b, s.b) * params.denoise_scale, sigma_min, 24.0);
				float dist2 = float(x * x + y * y) * float(params.step_size * params.step_size);
				// denoise_scale 0 = geometric weights only (the 4b8775d filter), for A/B runs.
				float wp = (params.denoise_scale <= 0.0 || (x == 0 && y == 0)) ? 1.0 : exp(-dist2 / (2.0 * sigma * sigma));
				float w = (r == 1 ? k3[abs(x)] * k3[abs(y)] : k5[abs(x)] * k5[abs(y)]) * wd * wn * wp;
				wsum += w;
				vsum += w * s.r;
			}
		}
		out_v = wsum > 1e-5 ? vsum / wsum : c.r;
	}
	if ((params.local_flags & 4u) != 0u && !sky) {
		out_v *= trace_k_at(p, c.g); // rt_local_stochastic v2: R_all -> the kept lights' ratio
	}
	imageStore(denoise_out, p, vec4(out_v, c.g, c.b, c.a));
#endif
}
