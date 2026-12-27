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
#ifdef GATHER
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#endif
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
	// M0 gather (gx_mode > 0): x: local lights in the buffer for shaded hits (0 = none; ddgi_local_lights' count, or 0 with
	// gx_hit_local = 0), y: their mode (realism_gi.glsl local_mode bits), z, w: unused.
	uvec4 gx_ext;
	vec4 prev_cam; // xyz: the previous frame's camera position (rt_spec_parallax)
	vec4 jit_delta; // xy: rt_spec_dn_nojit 2, the uv offset from this frame's jitter to the previous frame's; w: rt_hist_exposure r
}
frame;
// rt_hist_exposure: the histories are in the previous frame's exposure; r = E_now / E_prev rescales them on read (1 when
// off, or 0 = a UBO that never set it). Colours x r, luminance variances x r^2.
#define HIST_R (frame.jit_delta.w > 0.0 ? frame.jit_delta.w : 1.0)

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
// rt_spec_denoise (rough_skip bit 24, reflections only): the specular denoiser for rt_spec_rt (history length per pixel,
// reprojection by hit distance for glossy surfaces, luminance moments, variance-guided a-trous and history clamp). The
// history then holds (rgb, variance of its mean; -1 = sky) and the moments texture (M1, M2, history length, linear depth).
// Its settings in frame.gx_ext (unused by the reflections' temporal / denoise passes): z bits 0-7 the longest history
// (rough), 8-15 the shortest (near-mirror), 16-23 the luminance edge sigma x 4, 24-25 rt_spec_dn_debug (1 = history
// length / longest as grey, 2 = red: change test fired, green: clamp moved the history; set rt_refl_denoise_scale 0 to
// see them unfiltered), 26-31 the change test's threshold x 4; w the history clamp's k (float bits, < 0 = no clamp).
#define RT_SPEC_DN 0x1000000u
#define RT_REFL_FLAGS (RT_REFL_FIREFLY | RT_REFL_HASH_NOISE | RT_REFL_EMISSIVE | RT_REFL_VIEW | RT_REFL_DEBUG | RT_SPEC_DN)
// M0 gx arms (gather only, rough_skip bits 18-23; bits 0-11 stay the gather's upsample / planar tolerance, 12-17 the trace's
// reflection bits, read by the shared hit include): gx_mode > 0 (GX_ON); gx_ray_length > 0 (GX_LONG: a miss reads the sky
// unless the ray's end is inside the DDGI volume); gx_hits H0-H3 (2 bits); gx_count (ray counters at set 1 binding 16);
// gx_clamp_p = 0 (GX_NOCLAMP: the temporal pass keeps its history unclamped).
#define GX_ON 0x40000u
#define GX_LONG 0x80000u
#define GX_HITS_SHIFT 20u
#define GX_HITS_MASK 0x300000u
#define GX_COUNT 0x400000u
#define GX_NOCLAMP 0x800000u
// realism_gi_emission_view_only emitters (record flag 2; the realism addon's emissive_area_lights) share their highlight
// with their area light by roughness: reflection hits show it below REALISM_EMITTER_SPEC_LO, the light's LTC lobe above
// REALISM_EMITTER_SPEC_HI (scene_forward_lights_inc.glsl, same constants), crossfaded between.
#define REALISM_EMITTER_SPEC_LO 0.08
#define REALISM_EMITTER_SPEC_HI 0.2

ivec2 trace_jitter() {
	if (params.trace_div <= 1u) {
		return ivec2(0);
	}
	if (params.trace_div >= 4u) {
		// gx_rays_level 1 (quarter resolution): the 16 sub-pixels of a 4x4 block in a Bayer order (each 4 frames cover
		// the block's four quadrants).
		const uint bayer[16] = uint[](0u, 10u, 2u, 8u, 5u, 15u, 7u, 13u, 1u, 11u, 3u, 9u, 4u, 14u, 6u, 12u);
		uint k = bayer[params.frame_index & 15u];
		return ivec2(k & 3u, k >> 2u);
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
#else
// gx shaded hits: the local lights of the GI volume (ddgi_local_lights; realism_local_lights_inc.glsl) and the IES atlas.
#include "../realism_local_light_data_inc.glsl"
layout(set = 1, binding = 17, std430) restrict readonly buffer LocalLights {
	GILocalLight data[];
}
local_lights;
layout(set = 1, binding = 18) uniform texture2D ies_atlas;
#define REALISM_IES_ATLAS ies_atlas
#define REALISM_IES_SAMPLER linear_sampler
#include "../realism_ies_inc.glsl"

// gx_count: ray counters (cleared before the trace, read back asynchronously): 0 primary rays, 1 shadow rays at hits,
// 2 hits read from the world cache, 3 misses.
layout(set = 1, binding = 16, std430) restrict buffer GXCounts {
	uint data[];
}
gx_counts;

// One atomic per subgroup and counter (only with GX_COUNT; every active invocation of the subgroup must call it).
void gx_count(uint p_slot, uint p_n) {
	uint s = subgroupAdd(p_n);
	if (subgroupElect() && s > 0u) {
		atomicAdd(gx_counts.data[p_slot], s);
	}
}

#ifdef REF_PT
// rt_ref_mode: the reference path tracer's running mean (32-bit float, full internal resolution).
layout(rgba32f, set = 1, binding = 19) uniform restrict image2D ref_accum;
// Hit materials (realism_gi.h HMRecord / hm_tris): base colour, roughness, metallic and smooth normals at every hit.
struct HMRecord {
	uint tri_offset; // 0xFFFFFFFF: no material (the GI record's mean albedo, rough, dielectric); 0xFFFFFFFE: factors only
	uint albedo_tex;
	uint rough_tex;
	uint metal_tex;
	vec4 albedo;
	vec4 uv; // scale xy, offset zw
	vec4 rough_ch;
	vec4 metal_ch;
	float roughness;
	float metallic;
	float specular;
	uint flags;
	vec3 emission; // x the emission texture's texel (emission_tex set); else the GI record's emission
	uint emission_tex;
	uint light_base; // rt_ref_emitters: this record's first triangle in em_tris (+ primitive id); 0xFFFFFFFF = none
	uint em_pad0;
	uint em_pad1;
	uint em_pad2;
};
layout(set = 1, binding = 20, std430) restrict readonly buffer HMRecords {
	HMRecord data[];
}
hm_records;
layout(set = 1, binding = 21, std430) restrict readonly buffer HMTris {
	uint data[];
}
hm_tris;
#define MAX_HIT_TEXTURES 256
#define HM_TRI_UINTS 10u
layout(set = 1, binding = 22) uniform texture2D hm_textures[MAX_HIT_TEXTURES];
// rt_diff_rt's reservoirs (traced final gather, step 2: reuse in the ReSTIR GI style). Per trace texel: a = (the sample
// point x_s, or a miss's direction; W), b = (its outgoing radiance Lo toward the receiver, output units; M), c = (the
// sample's geometric normal; kind: 0 none, 1 hit, 2 miss), d = (the receiver x_r; its linear depth, <= 0 = none), e = (the
// receiver's mapped normal). Set 3: this pass's input 0-4, output 5-9, the previous frame's reservoirs 10-14, the pixel's
// own emitter light 15 (the em_px texture: v2's history path) and the gate's moments 16. Other dispatches bind dummies.
layout(rgba32f, set = 3, binding = 0) uniform restrict image2D fg_in_a;
layout(rgba16f, set = 3, binding = 1) uniform restrict image2D fg_in_b;
layout(rgba16f, set = 3, binding = 2) uniform restrict image2D fg_in_c;
layout(rgba32f, set = 3, binding = 3) uniform restrict image2D fg_in_d;
layout(rgba16f, set = 3, binding = 4) uniform restrict image2D fg_in_e;
layout(rgba32f, set = 3, binding = 5) uniform restrict image2D fg_out_a;
layout(rgba16f, set = 3, binding = 6) uniform restrict image2D fg_out_b;
layout(rgba16f, set = 3, binding = 7) uniform restrict image2D fg_out_c;
layout(rgba32f, set = 3, binding = 8) uniform restrict image2D fg_out_d;
layout(rgba16f, set = 3, binding = 9) uniform restrict image2D fg_out_e;
layout(rgba32f, set = 3, binding = 10) uniform restrict image2D fg_prev_a;
layout(rgba16f, set = 3, binding = 11) uniform restrict image2D fg_prev_b;
layout(rgba16f, set = 3, binding = 12) uniform restrict image2D fg_prev_c;
layout(rgba32f, set = 3, binding = 13) uniform restrict image2D fg_prev_d;
layout(rgba16f, set = 3, binding = 14) uniform restrict image2D fg_prev_e;
layout(rgba16f, set = 3, binding = 15) uniform restrict image2D fg_em;
layout(rgba32f, set = 3, binding = 16) uniform restrict image2D fg_mom;
#define FG_RES 0x10000000u // rough_skip (rt diffuse): the reservoir pipeline (the trace writes reservoirs, passes follow)
#define FG_LD_NOISY 0x20000000u // rough_skip (resolve): the pixel's emitter light goes into the gather slot too
#endif // REF_PT (reopened below)
#if defined(REF_PT) || defined(WC_SCREEN)
// rt_ref_emitters (REF_PT) / em_pixel (WC_SCREEN): the emitter table (realism_em_inc.glsl). Included at one place for
// both: the shader builder expands each include file once per shader.
#define EM_TRIS_BINDING 23
#ifdef REF_PT
#define EM_LIGHT_BASE(m_inst) hm_records.data[m_inst].light_base
#else
#define EM_LIGHT_BASE(m_inst) (gi_records.data[m_inst].flags >> 8u)
#endif
// lg_mode: the light grid, one half of a defensive mixture with power sampling (REF_PT: every path vertex; WC_SCREEN:
// em_pixel's candidates at the first surface). Its refresh is a dispatch of the same pass with trace_div bit 11.
#define LG_ON
#define LG_REFRESH
#define LG_CLUSTERS_BINDING 27
#define LG_TRI_BINDING 28
#define LG_GRID_BINDING 29
#define LG_CAMERA (frame.cam_to_world[3].xyz)
#include "../realism_lg_inc.glsl"
#include "../realism_em_inc.glsl"
#endif
#ifdef REF_PT
// rt_ref_sky_ris / rt_spec_sky_ris: the sky's importance table, rebuilt every frame by a one-group dispatch of this pass
// (spp 0): SKY_W x SKY_H equal solid-angle cells (azimuth x height y, world space), each the luminance of ref_sky (2x2
// samples) plus a floor of 2 % of the mean; data[0] = the total, data[1..SKY_H] the rows' cumulative distribution,
// SKY_CCDF + row * SKY_W the columns' within each row, SKY_VAL the cells.
#define SKY_W 64u
#define SKY_H 32u
#define SKY_CCDF 33u
#define SKY_VAL (33u + SKY_W * SKY_H)
layout(set = 1, binding = 24, std430) restrict buffer SkyTable {
	float data[];
}
sky_tab;
shared float sky_row_sum[SKY_H];
// rt_spec_ratio (dn2q): the scene shader's DFG LUT (scene_forward_clustered_inc.glsl prefiltered_dfg).
layout(set = 1, binding = 25) uniform sampler2D realism_dfg;
// dn2r (rt_spec_ratio 3): sqrt(F0) RGB565 from the depth pre-pass (prev_cam.w bit 3), 0 = nothing drawn.
layout(set = 1, binding = 26) uniform usampler2D realism_f0;
#endif
#if defined(SP_TRACE) || defined(SP_INTEGRATE) || defined(SP_RESOLVE)
#define SP_ANY
// M0 arm S (gx_mode 2, screen probes): per probe SP_STRIDE vec4: 0 = world position + linear depth, 1 = normal + valid
// (1 / 0), 2..10 = the L2 SH of the probe's incoming radiance (rgb).
#define SP_STRIDE 11
layout(set = 1, binding = 19, std430) restrict buffer SPProbes {
	vec4 data[];
}
sp_probes;
layout(set = 1, binding = 20) uniform texture2D sp_atlas_in; // SP_INTEGRATE: the trace's radiance atlas (a = hit distance, < 0 = empty)
#endif
#endif
#endif // MODE_TRACE

#ifdef MODE_TEMPORAL
layout(set = 1, binding = 0) uniform sampler2D current_noisy;
layout(set = 1, binding = 1) uniform sampler2D history_prev;
layout(rgba16f, set = 1, binding = 2) uniform restrict writeonly image2D history_out;
// rt_gather_nojit (frame.ambient.w bit 32; the gather's passes only): the previous matrix carries this frame's jitter, so a
// still surface reprojects onto its own texel. hist_sharp reads history h at q (full resolution): the own texel when q lands
// on it (no resampling at all); otherwise a 4x4 Catmull-Rom over the texels whose stored linear depth (dt's alpha) lies
// within tol of prev_lin, all four channels clamped to the inner 2x2's range (no ringing). False when an inner texel fails
// the depth test (an edge): the caller keeps its bilinear path.
#if defined(GATHER) && !defined(EM_PX)
// rt_diff_fasthist (rough_skip bit 25, the gather's temporal pass): a fast history (alpha 1 / N, N in bits 12-15; rgb, a =
// linear depth) beside the slow one; the slow history is clamped to the range of the reprojected fast history's 3 x 3
// neighbourhood (and this pixel's new fast value), widened by k sigma of it (k in bits 16-17: 0, 0.5, 1, 2), instead of
// the 4 x 4 ring of this frame's trace texels: their min / max at one sample is biased low for a skewed signal (rare bright
// gather hits), the fast history's much less (NRD's fast history clamping; A-SVGF's temporal gradient idea).
layout(set = 1, binding = 3) uniform sampler2D fast_prev;
layout(rgba16f, set = 1, binding = 4) uniform restrict writeonly image2D fast_out;
#define GATHER_FAST 0x2000000u
#endif
#define GATHER_NOJIT ((uint(frame.ambient.w) & 32u) != 0u)
#define GATHER_NOJIT_LEN ((uint(frame.ambient.w) & 128u) != 0u) // rt_gather_nojit 2: em_px's own-texel share by history length
bool hist_sharp(sampler2D h, sampler2D dt, vec2 q, float prev_lin, float tol, out vec4 r, out bool own, out ivec2 nc) {
	const vec2 t = q * vec2(params.size) - 0.5;
	nc = clamp(ivec2(round(t)), ivec2(0), params.size - 1);
	own = length(t - vec2(nc)) < 0.01;
	r = vec4(0.0);
	if (own) {
		const float d = texelFetch(dt, nc, 0).a;
		r = texelFetch(h, nc, 0);
		return d > 0.0 && abs(d - prev_lin) < tol;
	}
	const ivec2 b = ivec2(floor(t)) - 1;
	const vec2 f = t - floor(t);
	const vec2 wx[4] = vec2[](f * (-0.5 + f * (1.0 - 0.5 * f)), 1.0 + f * f * (-2.5 + 1.5 * f), f * (0.5 + f * (2.0 - 1.5 * f)), f * f * (-0.5 + 0.5 * f));
	vec4 acc = vec4(0.0), lo = vec4(1e30), hi = vec4(-1e30);
	float ws = 0.0;
	for (int j = 0; j < 4; j++) {
		for (int i = 0; i < 4; i++) {
			const ivec2 c = clamp(b + ivec2(i, j), ivec2(0), params.size - 1);
			const float d = texelFetch(dt, c, 0).a;
			const bool ok = d > 0.0 && abs(d - prev_lin) < tol;
			const bool inner = i >= 1 && i <= 2 && j >= 1 && j <= 2;
			if (!ok) {
				if (inner) {
					return false;
				}
				continue;
			}
			const vec4 v = texelFetch(h, c, 0);
			const float w = wx[i].x * wx[j].y;
			acc += v * w;
			ws += w;
			if (inner) {
				lo = min(lo, v);
				hi = max(hi, v);
			}
		}
	}
	if (ws <= 1e-4) {
		return false;
	}
	r = clamp(acc / ws, lo, hi);
	return true;
}
#ifdef EM_PX
// em_px_filter (em_pixel v2 step 3): the pixel term's own history. current_noisy = the screen pass's em_px (trace
// resolution, a = linear depth, 0 = not written); history rgb = mean, a = short running mean of luminance (change test);
// moments (rgba32f) = (M1, M2, history length, linear depth).
layout(set = 1, binding = 3) uniform sampler2D em_mom_prev;
layout(rgba32f, set = 1, binding = 4) uniform restrict writeonly image2D em_mom_out;
layout(rgba32f, set = 1, binding = 5) uniform restrict image2D em_acc_h; // em_px_acc (debug): sums of the history's output
// EM_PX passes: params.pad0 bit 0 = em_px_acc sums on (denoise: its last step), bit 1 = em_px_dn_lum 0 (no luminance term)
#endif
#ifndef GATHER
layout(set = 1, binding = 3) uniform sampler2D moments_prev; // rt_spec_denoise: (M1, M2, history length, linear depth)
layout(rgba32f, set = 1, binding = 4) uniform restrict writeonly image2D moments_out;
layout(set = 1, binding = 5) uniform sampler2D hit_dist_t; // the trace's ray lengths (trace resolution)
layout(set = 1, binding = 6) uniform sampler2D short_prev; // rt_spec_denoise: x = the short running mean of luminance (change test)
layout(rgba16f, set = 1, binding = 7) uniform restrict writeonly image2D short_out;

// rt_spec_dn_nojit: the history at q through a 4x4 Catmull-Rom filter, rgb clamped to the 2x2 footprint's range (no ringing,
// no negatives); alpha (the variance) bilinear.
vec4 hist_cr(vec2 q) {
	vec2 sz = vec2(params.size);
	vec2 t = q * sz - 0.5;
	vec2 f = fract(t);
	ivec2 b = ivec2(floor(t)) - 1;
	vec2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
	vec2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
	vec2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
	vec2 w3 = f * f * (-0.5 + 0.5 * f);
	vec2 wx[4] = vec2[](w0, w1, w2, w3);
	vec3 acc = vec3(0.0);
	float ws = 0.0;
	vec3 lo = vec3(1e30), hi = vec3(-1e30);
	for (int j = 0; j < 4; j++) {
		for (int i = 0; i < 4; i++) {
			vec4 h = texelFetch(history_prev, clamp(b + ivec2(i, j), ivec2(0), params.size - 1), 0);
			if (h.a < 0.0) {
				continue;
			}
			float w = wx[i].x * wx[j].y;
			acc += h.rgb * w;
			ws += w;
			if (i >= 1 && i <= 2 && j >= 1 && j <= 2) {
				lo = min(lo, h.rgb);
				hi = max(hi, h.rgb);
			}
		}
	}
	vec4 bl = textureLod(history_prev, q, 0.0);
	const float hr = HIST_R;
	bl = vec4(bl.rgb * hr, bl.a >= 0.0 ? bl.a * hr * hr : bl.a);
	if (ws <= 1e-4 || lo.x > hi.x) {
		return bl;
	}
	return vec4(clamp(acc / ws, lo, hi) * hr, bl.a);
}
#endif
#endif

#ifdef MODE_DENOISE
layout(set = 1, binding = 0) uniform sampler2D denoise_in;
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D denoise_out;
#ifdef EM_PX
layout(set = 1, binding = 2) uniform sampler2D em_mom_in; // em_px_filter: the temporal pass's moments (variance, length)
layout(rgba32f, set = 1, binding = 3) uniform restrict image2D em_acc_f; // em_px_acc (debug): sums of the filter's output
#endif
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

bool ddgi_in_bounds(vec3 p_pos) {
	vec3 grid_max = ddgi.grid_origin.xyz + vec3(ddgi.grid_counts.xyz - 1) * ddgi.grid_spacing.xyz;
	return all(greaterThanEqual(p_pos, ddgi.grid_origin.xyz)) && all(lessThanEqual(p_pos, grid_max));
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
// rt_ref_masked_opaque (prev_cam.w bit 0, test only): masked geometry blocks like opaque.
#define TRACE_QUERY(m_rq)                                                                                                                                                                                            \
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(m_rq); rq_guard++) {                                                                                                                                                                               \
		if (rayQueryGetIntersectionTypeEXT(m_rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {                                                                                                            \
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(m_rq, false);                                                                                                                                 \
			if (rec_i == OPAQUE_INSTANCE_ID || (uint(frame.prev_cam.w) & 1u) != 0u || masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(m_rq, false)), rayQueryGetIntersectionBarycentricsEXT(m_rq, false), rayQueryGetIntersectionFrontFaceEXT(m_rq, false))) { \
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

#ifdef GATHER
uint gx_local_shadow_rays = 0u; // shadow rays of local lights at this invocation's hit (gx_count)
#define REALISM_LOCAL_MODE frame.gx_ext.y
#define REALISM_LOCAL_COUNT frame.gx_ext.x
#define REALISM_LOCAL_SHADOW_COUNTER gx_local_shadow_rays
#include "../realism_local_lights_inc.glsl"
#endif

#ifdef REF_PT
// em_tex: a hit's emission is its triangle's mean (the emitter table) instead of the material's texture mean.
#define REALISM_HIT_EMISSION(m_rec, m_prim) (vec3(unpackHalf2x16(m_rec.emission_rg), unpackHalf2x16(m_rec.emission_b).x) * em_tex_scale(m_rec, m_prim))
#endif
#include "realism_hit_inc.glsl"


#ifdef REF_PT
// ---- rt_ref_mode: reference path tracer (design ue-parity research/2026-12-24-specular-emitter-design.md, rev 3) ----
// One dispatch per signal and frame at full internal resolution: the diffuse signal (the gather slot: irradiance / pi,
// replacing the ambient) starts each path with a cosine direction around the pixel normal, the specular signal (the
// reflection slot, blend weight 1 at every roughness) with a GGX VNDF sample of the pixel's lobe. The forward pass
// applies the first surface's own (textured) BRDF and its analytic direct light as usual. Along the path every hit is
// shaded by realism_shade_hit without any cache or volume (sun with a shadow ray, the local lights, the hit's emission),
// the path continues with a cosine bounce weighted by the hit's albedo, Russian roulette after `bounces` bounces, at
// most `max bounces`; misses read the sky with the sun's disc masked out (the sun is sampled at every hit). Emitters
// are found by the path's rays (BRDF sampling only, unbiased, no MIS in this version). Fixed counts and guarded loops:
// spp <= 4, bounces <= 16 per sample.
// push constants: frame_index = frames since the accumulation reset (running mean), step_size = spp | bounces << 8 |
// max bounces << 16 | specular << 24, max_roughness = ray length (m).
uint ref_hash(uint x) {
	x ^= x >> 16u;
	x *= 0x7feb352du;
	x ^= x >> 15u;
	x *= 0x846ca68bu;
	x ^= x >> 16u;
	return x;
}

float ref_rand(inout uint s) {
	s = ref_hash(s + 0x9e3779b9u);
	return float(s >> 8u) * (1.0 / 16777216.0);
}

vec3 ref_cosine(vec3 n, inout uint s) {
	vec3 tx = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
	vec3 ty = cross(n, tx);
	float u1 = ref_rand(s);
	float u2 = ref_rand(s);
	float r = sqrt(u1);
	float phi = 2.0 * M_PI * u2;
	return normalize(tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

// The sky in direction p_dir without the discs of the directional lights (they are sampled at every hit).
vec3 ref_sky(vec3 p_dir) {
	for (uint i = 0u; i < min(uint(frame.misc.x), uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
		vec3 L = normalize(mat3(frame.cam_to_world) * directional_lights.data[i].direction);
		float half_angle = max(directional_lights.data[i].size, 0.53) * 0.5 * (M_PI / 180.0) * 1.5; // the drawn disc, with a margin
		if (dot(p_dir, L) > cos(half_angle)) {
			return vec3(0.0);
		}
	}
	return sky_radiance(p_dir, 0.0);
}

struct RefMat {
	vec3 base;
	float rough;
	float metal;
	float specular;
	vec3 n; // shading normal (world, not yet flipped to the ray's side)
	vec3 emission; // the hit's emission (before the exposure gain)
};

vec4 ref_tex(uint p_slot, vec2 p_uv, float p_width, float p_dens) {
	// The texture's mip from the ray cone's footprint (p_width, m) times the UV density (UV units per metre).
	vec2 sz = vec2(textureSize(sampler2D(hm_textures[nonuniformEXT(p_slot)], mask_sampler), 0));
	float lod = log2(max(p_width * p_dens * max(sz.x, sz.y), 1.0));
	return textureLod(sampler2D(hm_textures[nonuniformEXT(p_slot)], mask_sampler), p_uv, lod);
}

RefMat ref_material(uint inst, uint prim, vec2 bary, float p_width, GIRecord rec, vec3 p_geo_n) {
	RefMat m;
	m.base = rec.albedo;
	m.rough = 1.0;
	m.metal = 0.0;
	m.specular = 0.5;
	m.n = p_geo_n;
	m.emission = vec3(unpackHalf2x16(rec.emission_rg), unpackHalf2x16(rec.emission_b).x);
	HMRecord h = hm_records.data[inst];
	if (h.tri_offset == 0xFFFFFFFFu) {
		return m;
	}
	m.base = h.albedo.rgb;
	m.rough = h.roughness;
	m.metal = h.metallic;
	m.specular = h.specular;
	if (h.tri_offset == 0xFFFFFFFEu) {
		return m;
	}
	uint base = (h.tri_offset + prim) * HM_TRI_UINTS;
	vec3 w = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
	vec2 uv = vec2(uintBitsToFloat(hm_tris.data[base + 0u]), uintBitsToFloat(hm_tris.data[base + 1u])) * w.x +
			vec2(uintBitsToFloat(hm_tris.data[base + 2u]), uintBitsToFloat(hm_tris.data[base + 3u])) * w.y +
			vec2(uintBitsToFloat(hm_tris.data[base + 4u]), uintBitsToFloat(hm_tris.data[base + 5u])) * w.z;
	vec3 no = oct_to_vec3(unpackSnorm2x16(hm_tris.data[base + 6u])) * w.x + oct_to_vec3(unpackSnorm2x16(hm_tris.data[base + 7u])) * w.y +
			oct_to_vec3(unpackSnorm2x16(hm_tris.data[base + 8u])) * w.z;
	vec3 nw = vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no));
	if (dot(nw, nw) > 1e-12) {
		m.n = normalize(nw);
	}
	float dens = uintBitsToFloat(hm_tris.data[base + 9u]) * length(rec.nx);
	uv = uv * h.uv.xy + h.uv.zw;
	if (h.albedo_tex != 0xFFFFFFFFu) {
		m.base *= ref_tex(h.albedo_tex, uv, p_width, dens).rgb;
	}
	if (h.rough_tex != 0xFFFFFFFFu) {
		m.rough *= dot(ref_tex(h.rough_tex, uv, p_width, dens), h.rough_ch);
	}
	if (h.metal_tex != 0xFFFFFFFFu) {
		m.metal *= dot(ref_tex(h.metal_tex, uv, p_width, dens), h.metal_ch);
	}
	if (h.emission_tex != 0xFFFFFFFFu && (params.rough_skip & 0x8000000u) == 0u) { // rt_ref_emission_texel 0: the record's mean
		// The full-resolution texel, as Cycles reads it: the mips of an sRGB texture are averaged in sRGB, so a coarse mip of a
		// mostly dark emission map with small bright bulbs holds far less energy than its texels (the path's average over
		// many samples is the right mean).
		m.emission = h.emission * textureLod(sampler2D(hm_textures[nonuniformEXT(h.emission_tex)], mask_sampler), uv, 0.0).rgb;
	}
	m.base = clamp(m.base, vec3(0.0), vec3(1.0));
	m.rough = clamp(m.rough, 0.0, 1.0);
	m.metal = clamp(m.metal, 0.0, 1.0);
	return m;
}

vec3 ref_fresnel(vec3 f0, float c) {
	float k = pow(1.0 - clamp(c, 0.0, 1.0), 5.0);
	return f0 + (vec3(1.0) - f0) * k;
}

float ref_g1(float ndx, float a2) {
	return 2.0 * ndx / (ndx + sqrt(a2 + (1.0 - a2) * ndx * ndx));
}

// GGX specular BRDF x cos (Smith height-correlated approximation by the separable form), for a light direction l.
vec3 ref_ggx(vec3 n, vec3 v, vec3 l, float alpha, vec3 f0) {
	vec3 h = normalize(v + l);
	float ndl = max(dot(n, l), 0.0), ndv = max(dot(n, v), 1e-4), ndh = max(dot(n, h), 0.0);
	float a2 = alpha * alpha;
	float d = ndh * ndh * (a2 - 1.0) + 1.0;
	float D = a2 / (M_PI * d * d);
	float G = ref_g1(ndl, a2) * ref_g1(ndv, a2);
	return ref_fresnel(f0, dot(v, h)) * (D * G / (4.0 * ndv)); // x ndl / ndl: the 1 / (4 ndl ndv) and the cosine cancel
}

// The solid-angle pdf of a VNDF-sampled reflection l (Heitz 2018): G1(v) D(h) / (4 n.v).
float ref_vndf_pdf(vec3 n, vec3 v, vec3 l, float alpha) {
	float nv = max(dot(n, v), 1e-4);
	vec3 h = normalize(v + l);
	float nh = max(dot(n, h), 0.0);
	float a2 = alpha * alpha;
	float d = nh * nh * (a2 - 1.0) + 1.0;
	return ref_g1(nv, a2) * (a2 / (M_PI * d * d)) / (4.0 * nv);
}

// A hit's emission as ref_material reads it (the full-resolution texel; rt_ref_emission_texel 0: the record's mean).
vec3 ref_emission(uint inst, uint prim, vec2 bary) {
	GIRecord rec = gi_records.data[inst];
	vec3 e = vec3(unpackHalf2x16(rec.emission_rg), unpackHalf2x16(rec.emission_b).x);
	HMRecord h = hm_records.data[inst];
	if (h.tri_offset >= 0xFFFFFFFEu || h.emission_tex == 0xFFFFFFFFu || (params.rough_skip & 0x8000000u) != 0u) {
		return e;
	}
	uint base = (h.tri_offset + prim) * HM_TRI_UINTS;
	vec3 w = vec3(1.0 - bary.x - bary.y, bary.x, bary.y);
	vec2 uv = vec2(uintBitsToFloat(hm_tris.data[base + 0u]), uintBitsToFloat(hm_tris.data[base + 1u])) * w.x +
			vec2(uintBitsToFloat(hm_tris.data[base + 2u]), uintBitsToFloat(hm_tris.data[base + 3u])) * w.y +
			vec2(uintBitsToFloat(hm_tris.data[base + 4u]), uintBitsToFloat(hm_tris.data[base + 5u])) * w.z;
	uv = uv * h.uv.xy + h.uv.zw;
	return h.emission * textureLod(sampler2D(hm_textures[nonuniformEXT(h.emission_tex)], mask_sampler), uv, 0.0).rgb;
}


#endif // REF_PT (reopened below)
#if defined(REF_PT) || defined(WC_SCREEN)
#ifdef REF_PT
#define EM_RAND(m_s) ref_rand(m_s)
#else
uint em_px_pcg(inout uint s) {
	s = s * 747796405u + 2891336453u;
	uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
	return (w >> 22u) ^ w;
}
#define EM_RAND(m_s) (float(em_px_pcg(m_s) >> 8u) * (1.0 / 16777216.0))
#endif
#include "../realism_em_sample_inc.glsl" // once for both variants (see the emitter table above)
#endif
#ifdef REF_PT
// One light sample on the emissive triangles through em_cand (the power table, or with lg_mode the light grid's mixture,
// so its pdf is the one em_pdf gives the MIS partner): direction, distance, the point's emission (before the exposure
// gain) and the solid-angle pdf. Emitters shine from both sides, as hits see them.
bool em_sample(vec3 x, inout uint seed, out vec3 l, out float dist, out vec3 le, out float pdf_sa, out uvec2 s_inst, out vec3 s_pos) {
	dist = 0.0;
	le = vec3(0.0);
	float lmean;
	uint prim;
	vec2 b;
	if (!em_cand(x, seed, l, pdf_sa, lmean, s_inst, s_pos, prim, b)) {
		return false;
	}
	dist = distance(s_pos, x);
	le = ref_emission(s_inst.x, prim, b); // s_inst: the record and the table index (never a coincident copy)
	return dot(le, le) > 0.0;
}
#endif
#ifdef WC_SCREEN
// em_pixel: per-pixel direct light from the emitter table at the screen pass (design ue-parity research/
// 2026-12-25-pixel-emitter-design.md): em_nee_m light candidates by resampled importance sampling (target lum(Le) x
// cos / pi, light samples only) and one visibility ray; the cells then hold the rest (MODE_WC_UPDATE leaves the
// emitters' direct share out of E_ind), so nothing is counted twice.
// em_px_acc (debug): running sums at the trace resolution: a = (raw pixel term rgb, frames), b = (the screen pass's
// result rgb, share of valid candidates within 1 m of the pixel).
layout(rgba32f, set = 1, binding = 24) uniform restrict image2D em_px_acc_a;
layout(rgba32f, set = 1, binding = 25) uniform restrict image2D em_px_acc_b;
// em_px_after_ao (WC_FLAG_EM_PX_SEP): the pixel term x coverage x view scale at the trace resolution, its own signal; the
// scene shader adds it x albedo after AO and SSIL (which would otherwise darken light whose visibility is traced).
layout(rgba16f, set = 1, binding = 30) uniform restrict writeonly image2D em_px_out;
layout(rgba32f, set = 1, binding = 31) uniform restrict image2D em_px_acc_c; // em_px_acc: (lum, lum^2) of the raw pixel term
float em_px_near = 0.0; // share of this call's valid candidates within 1 m (em_px_acc)

// The emitters' direct irradiance / pi at x (normal n), in the GI volume's units (as the cells' E_ind).
vec3 em_px_direct(vec3 x, vec3 n, float bias, uint seed) {
	const uint m = (ddgi.wc_a.x >> WC_EM_M_SHIFT) & 63u;
	if (m == 0u || ddgi.extra.y <= 0.0 || em_count() == 0u) {
		return vec3(0.0);
	}
	vec3 o = x + n * bias;
	if ((ddgi.wc_a.x & WC_FLAG_LG) != 0u) {
		lg_bind(x, n, false); // lg_mode: the pixel's light-grid cell (em_cand's mixture)
	}
	float wsum = 0.0;
	float nnear = 0.0;
	float nvalid = 0.0;
	vec3 kc = vec3(0.0);
	uvec2 ksi = uvec2(0xFFFFFFFFu);
	vec3 ksp = vec3(0.0);
	for (uint k = 0u; k < m; k++) {
		vec3 cl;
		float pl;
		float lm;
		uvec2 si;
		vec3 sp;
		uint spr;
		vec2 sb;
		if (!em_cand(o, seed, cl, pl, lm, si, sp, spr, sb)) {
			continue;
		}
		nvalid += 1.0;
		nnear += distance(sp, x) < 1.0 ? 1.0 : 0.0;
		float pc = dot(n, cl) / M_PI;
		if (pc <= 0.0) {
			continue;
		}
		GIRecord r = gi_records.data[si.x];
		if ((r.flags & 2u) != 0u) { // RECORD_FLAG_VIEW_EMISSION: diffuse GI doesn't see it
			continue;
		}
		vec3 le = vec3(unpackHalf2x16(r.emission_rg), unpackHalf2x16(r.emission_b).x) * ddgi.extra.y;
		le *= em_tex_scale(r, spr);
		float ll = dot(le, vec3(0.2126, 0.7152, 0.0722));
		float w = ll > 0.0 ? em_ris_w(ll * pc, float(m), pl, 0.0, 0.0) : 0.0;
		if (w <= 0.0) {
			continue;
		}
		wsum += w;
		if (EM_RAND(seed) * wsum < w) {
			kc = le / ll;
			ksi = si;
			ksp = sp;
		}
	}
	em_px_near = nvalid > 0.0 ? nnear / nvalid : 0.0;
	if (wsum <= 0.0) {
		return vec3(0.0);
	}
	vec3 d = ksp - o;
	float dist = length(d);
	if (dist < 1e-5) {
		return vec3(0.0);
	}
	rayQueryEXT q;
	rayQueryInitializeEXT(q, tlas, gl_RayFlagsNoneEXT, 0x05, o, 0.0005, d / dist, dist * 1.002 + 0.005);
	TRACE_QUERY(q);
	if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
		return vec3(0.0);
	}
	if (!em_hit_is(uint(rayQueryGetIntersectionInstanceIdEXT(q, true)), uint(rayQueryGetIntersectionPrimitiveIndexEXT(q, true)), ksi)) {
		return vec3(0.0);
	}
	return kc * wsum;
}
#endif
#ifdef REF_PT

// The first surface's signal weight for a light direction l (rgb) and its BSDF pdf (a): cosine / pi for the diffuse
// signal; the VNDF pdf for the specular one, x F G2 / G1 with rt_ref_exact. 0 below the shading or geometric plane.
vec4 ref_v0_weight(bool p_spec, bool p_exact, vec3 n, vec3 ng, vec3 v, float alpha0, vec3 f0p, vec3 l) {
	float nl = dot(l, n);
	if (nl <= 0.0 || dot(l, ng) <= 0.0) {
		return vec4(0.0);
	}
	if (!p_spec) {
		return vec4(vec3(nl / M_PI), nl / M_PI);
	}
	float pb = ref_vndf_pdf(n, v, l, alpha0);
	vec3 f = vec3(pb);
	if (p_exact) {
		vec3 hh = normalize(v + l);
		float nv = max(dot(v, n), 1e-4);
		float a2 = alpha0 * alpha0;
		float lv = 0.5 * (sqrt(1.0 + a2 * (1.0 - nv * nv) / (nv * nv)) - 1.0);
		float ll = 0.5 * (sqrt(1.0 + a2 * (1.0 - nl * nl) / (nl * nl)) - 1.0);
		f *= ref_fresnel(f0p, dot(v, hh)) * ((1.0 + lv) / (1.0 + lv + ll));
	}
	return vec4(f, pb);
}

// A light sample is visible when the first surface the path's own rays would find along l (solid and emissive instances,
// closest hit) is the sampled emitter triangle: the same visibility the BSDF rays have (a shadow ray
// against solid surfaces alone let samples inside a closed lamp count, and blocked others the BSDF rays reach).
bool em_visible(vec3 o, vec3 s_pos, uvec2 s_inst) {
	if (((params.trace_div >> 8u) & 3u) == 3u && ((uint(params.step_size) >> 27u) & 1u) == 0u) {
		return true; // rt_ref_em_debug 3: light samples alone without visibility
	}
	// From the offset origin o to the sampled point (the expected distance from o itself, not from the shading point).
	vec3 d = s_pos - o;
	float dist = length(d);
	if (dist < 1e-5) {
		return false;
	}
	vec3 l = d / dist;
	rayQueryEXT q;
	rayQueryInitializeEXT(q, tlas, gl_RayFlagsNoneEXT, 0x05, o, 0.0005, l, dist * 1.002 + 0.005);
	TRACE_QUERY(q);
	if (rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
		return false;
	}
	uint hinst = uint(rayQueryGetIntersectionInstanceIdEXT(q, true));
	if (hinst != s_inst.x) {
		return false;
	}
	// rt_ref_em_tol > 0 (mm; trace_div bits 16-31 in 0.1 mm; diagnostic): the instance and the distance within that
	// tolerance + 0.05 % of the distance. Default 0: identity, scale-free: the hit triangle is the sampled one or a
	// coincident back-face copy of it (EmTri.dup), whatever the scene's size.
	const float tol = ((uint(params.step_size) >> 27u) & 1u) != 0u ? 0.0 : float((params.trace_div >> 16u) & 0xFFFFu) * 1e-4;
	if (tol > 0.0) {
		return abs(rayQueryGetIntersectionTEXT(q, true) - dist) <= dist * 0.0005 + tol;
	}
	return em_hit_is(hinst, uint(rayQueryGetIntersectionPrimitiveIndexEXT(q, true)), s_inst);
}

vec3 sky_cell_dir(float row, float col) {
	float y = -1.0 + row * 2.0 / float(SKY_H);
	float ph = col * 2.0 * M_PI / float(SKY_W);
	float s = sqrt(max(1.0 - y * y, 0.0));
	return vec3(s * cos(ph), y, s * sin(ph));
}

void sky_build() {
	const uint t = gl_LocalInvocationIndex;
	const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
	if (t < SKY_H) {
		float s = 0.0;
		for (uint c = 0u; c < SKY_W; c++) {
			float v = 0.0;
			for (uint j = 0u; j < 4u; j++) {
				v += dot(ref_sky(sky_cell_dir(float(t) + 0.25 + 0.5 * float(j >> 1u), float(c) + 0.25 + 0.5 * float(j & 1u))), LW);
			}
			v *= 0.25;
			sky_tab.data[SKY_VAL + t * SKY_W + c] = v;
			s += v;
		}
		sky_row_sum[t] = s;
	}
	barrier();
	float tot = 0.0;
	for (uint r = 0u; r < SKY_H; r++) {
		tot += sky_row_sum[r];
	}
	const float fl = 0.02 * tot / float(SKY_W * SKY_H) + 1e-12;
	if (t < SKY_H) {
		float run = 0.0;
		for (uint c = 0u; c < SKY_W; c++) {
			float v = sky_tab.data[SKY_VAL + t * SKY_W + c] + fl;
			sky_tab.data[SKY_VAL + t * SKY_W + c] = v;
			run += v;
			sky_tab.data[SKY_CCDF + t * SKY_W + c] = run;
		}
		for (uint c = 0u; c < SKY_W; c++) {
			sky_tab.data[SKY_CCDF + t * SKY_W + c] /= run;
		}
	}
	memoryBarrierBuffer();
	barrier();
	if (t == 0u) {
		float run = 0.0;
		for (uint r = 0u; r < SKY_H; r++) {
			run += sky_row_sum[r] + fl * float(SKY_W);
			sky_tab.data[1u + r] = run;
		}
		for (uint r = 0u; r < SKY_H; r++) {
			sky_tab.data[1u + r] /= run;
		}
		sky_tab.data[0] = run;
	}
}

// A sky direction drawn from the table (solid-angle pdf).
bool sky_sample(inout uint seed, out vec3 d, out float pdf) {
	d = vec3(0.0, 1.0, 0.0);
	pdf = 0.0;
	float tot = sky_tab.data[0];
	if (tot <= 0.0) {
		return false;
	}
	float u = ref_rand(seed);
	uint lo = 0u, hi = SKY_H - 1u;
	while (lo < hi) {
		uint m = (lo + hi) >> 1u;
		if (sky_tab.data[1u + m] > u) {
			hi = m;
		} else {
			lo = m + 1u;
		}
	}
	uint r = lo;
	u = ref_rand(seed);
	lo = 0u;
	hi = SKY_W - 1u;
	while (lo < hi) {
		uint m = (lo + hi) >> 1u;
		if (sky_tab.data[SKY_CCDF + r * SKY_W + m] > u) {
			hi = m;
		} else {
			lo = m + 1u;
		}
	}
	uint c = lo;
	d = sky_cell_dir(float(r) + ref_rand(seed), float(c) + ref_rand(seed));
	pdf = sky_tab.data[SKY_VAL + r * SKY_W + c] / tot * float(SKY_W * SKY_H) / (4.0 * M_PI);
	return true;
}

float sky_pdf(vec3 d) {
	float tot = sky_tab.data[0];
	if (tot <= 0.0) {
		return 0.0;
	}
	uint r = min(uint(max(d.y + 1.0, 0.0) * 0.5 * float(SKY_H)), SKY_H - 1u);
	float ph = atan(d.z, d.x);
	ph = ph < 0.0 ? ph + 2.0 * M_PI : ph;
	uint c = min(uint(ph / (2.0 * M_PI) * float(SKY_W)), SKY_W - 1u);
	return sky_tab.data[SKY_VAL + r * SKY_W + c] / tot * float(SKY_W * SKY_H) / (4.0 * M_PI);
}

// A sky sample is visible when the path's own ray along d (solid and emissive instances) finds nothing within tmax.
bool sky_visible(vec3 o, vec3 d, float tmax) {
	rayQueryEXT q;
	rayQueryInitializeEXT(q, tlas, gl_RayFlagsNoneEXT, 0x05, o, 0.0005, d, tmax);
	TRACE_QUERY(q);
	return rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}

bool fg_jrej = true; // fg_pass: the Jacobian's ratio rejection (rt_diff_jrej)
struct FgRes {
	vec3 xs;
	float W;
	vec3 lo;
	float M;
	vec3 ns;
	uint kind;
	vec3 xr;
	float lin;
	vec3 nr;
};
FgRes fg_unpack(vec4 a, vec4 b, vec4 c, vec4 d, vec4 e) {
	FgRes r;
	r.xs = a.xyz;
	r.W = a.w;
	r.lo = b.rgb;
	r.M = b.a;
	r.ns = c.xyz;
	r.kind = uint(c.w + 0.5);
	r.xr = d.xyz;
	r.lin = d.w;
	r.nr = e.xyz;
	return r;
}
FgRes fg_load_in(ivec2 q) {
	return fg_unpack(imageLoad(fg_in_a, q), imageLoad(fg_in_b, q), imageLoad(fg_in_c, q), imageLoad(fg_in_d, q), imageLoad(fg_in_e, q));
}
FgRes fg_load_prev(ivec2 q) {
	return fg_unpack(imageLoad(fg_prev_a, q), imageLoad(fg_prev_b, q), imageLoad(fg_prev_c, q), imageLoad(fg_prev_d, q), imageLoad(fg_prev_e, q));
}
void fg_store(ivec2 q, FgRes r) {
	imageStore(fg_out_a, q, vec4(r.xs, r.W));
	imageStore(fg_out_b, q, vec4(r.lo, r.M));
	imageStore(fg_out_c, q, vec4(r.ns, float(r.kind)));
	imageStore(fg_out_d, q, vec4(r.xr, r.lin));
	imageStore(fg_out_e, q, vec4(r.nr, 0.0));
}
vec3 fg_dir(FgRes y, vec3 xr) {
	return y.kind == 1u ? normalize(y.xs - xr) : y.xs;
}
// The target function at a receiver: luminance of Lo x cos / pi (the gather slot's integrand, albedo out). own: the
// receiver's own sample keeps a floor on the cosine (so with no reuse the resolve returns the raw estimate exactly).
float fg_phat(FgRes y, vec3 xr, vec3 nr, bool own) {
	if (y.kind == 0u) {
		return 0.0;
	}
	float c = dot(nr, fg_dir(y, xr));
	if (!own && c <= 0.0) {
		return 0.0;
	}
	return dot(max(y.lo, vec3(0.0)), vec3(0.2126, 0.7152, 0.0722)) * max(c, 1e-4) / M_PI;
}
// W from receiver xq's solid-angle measure to xc's: x (cos at x_s toward xc / cos toward xq) x (|xq - x_s|^2 / |xc - x_s|^2);
// 1 for a miss (a direction). 0 = reject (grazing, or a ratio beyond 10).
float fg_jacobian(FgRes y, vec3 xq, vec3 xc) {
	if (y.kind != 1u) {
		return 1.0;
	}
	vec3 dq = xq - y.xs, dc = xc - y.xs;
	float lq = max(dot(dq, dq), 1e-8), lc = max(dot(dc, dc), 1e-8);
	float cq = abs(dot(y.ns, dq)) * inversesqrt(lq), cc = abs(dot(y.ns, dc)) * inversesqrt(lc);
	if (cq < 1e-3) {
		return 0.0;
	}
	float j = (cc / cq) * (lq / lc);
	return (fg_jrej && (j > 10.0 || j < 0.1)) ? 0.0 : j;
}
// The target at receiver xi (normal ni) for the sample y, as a domain test for Z: > 0 when that receiver could have kept y
// (cosine > 0, the Jacobian from y's receiver yx to xi accepted; visibility apart).
bool fg_could(FgRes y, vec3 yx, vec3 xi, vec3 ni) {
	if (y.kind == 0u || dot(ni, fg_dir(y, xi)) <= 0.0) {
		return false;
	}
	return fg_jacobian(y, yx, xi) > 0.0;
}
bool fg_visible(FgRes y, vec3 xr, vec3 nr, float lin) {
	vec3 o = xr + nr * (0.01 + 0.002 * lin);
	vec3 d;
	float tm;
	if (y.kind == 1u) {
		vec3 dv = y.xs - o;
		float l = length(dv);
		d = dv / max(l, 1e-6);
		tm = max(l * 0.98 - 0.01, 0.0);
		if (tm <= 0.0005) {
			return true;
		}
	} else {
		d = y.xs;
		tm = params.max_roughness;
	}
	rayQueryEXT q;
	rayQueryInitializeEXT(q, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x01, o, 0.0005, d, tm);
	TRACE_QUERY(q);
	return rayQueryGetIntersectionTypeEXT(q, true) == gl_RayQueryCommittedIntersectionNoneEXT;
}
// rt_diff_rt's reuse passes (spp 0, rt bit, FG_RES, pass in temporal_alpha's bits 8-9): 1 temporal (this frame's sample with
// the previous frame's reservoir at the reprojected texel; M capped), 2 spatial (k neighbours in a disk, depth / normal
// tests, the Jacobian, a visibility ray each), 3 resolve (the estimate into the gather slot; the gate's running means).
// Biased combination (1 / M, no MIS weights); its bias is measured against arm A2 by the gate. denoise_scale = cap +
// 256 x k + 2048 x radius (trace texels); last_step's bits = the normal test (cos).
void fg_pass(uint pass) {
	const ivec2 tp = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(tp, params.trace_size))) {
		return;
	}
	const uint enc = uint(max(params.denoise_scale, 0.0) + 0.5);
	const float cap = float(max(enc & 255u, 1u));
	const uint kn = (enc >> 8u) & 7u;
	const float radius = float(max((enc >> 11u) & 63u, 1u));
	// rt_diff_unbiased (bits 17-18; test, default 0): 1 = the unbiased combination (Bitterli et al. 2020, Alg. 6; ReSTIR
	// GI, Ouyang et al. 2021, sec. 4): W = wsum / (Z p_c(y)) with Z the M of only those candidates whose domain could have
	// produced the kept sample y (target > 0 there: cosine, the reconnection Jacobian's test and, spatial, a visibility ray
	// from that receiver to y); 2 = as 1 without the visibility rays for Z (cheaper, biased where occluded). 0 = 1 / M.
	const uint ub = (enc >> 17u) & 3u;
	// rt_diff_jrej 0 (bit 19; test): no Jacobian ratio rejection (only the grazing guard).
	const bool jrej = ((enc >> 19u) & 1u) == 0u;
	// rt_diff_sp_mmax (bits 20-23; test, 0 = off): the spatial pass only where the temporal history is short (this texel's
	// M below the value: just uncovered areas, after a cut); elsewhere the reservoir passes through.
	const float sp_mmax = float((enc >> 20u) & 15u);
	const float ndot = uintBitsToFloat(params.pad0); // last_step on the C++ side
	uint seed = ref_hash(uint(tp.x) * 1973u + uint(tp.y) * 9277u + params.frame_index * 26699u + pass * 0x9e3779b9u);
	fg_jrej = jrej;
	FgRes c = fg_load_in(tp);
	if (pass == 3u) {
		vec3 li = vec3(0.0);
		if (c.lin > 0.0 && c.kind != 0u && c.W > 0.0) {
			float cs = max(dot(c.nr, fg_dir(c, c.xr)), 1e-4);
			li = max(c.lo, vec3(0.0)) * (cs / M_PI) * c.W;
		}
		if (any(isnan(li)) || any(isinf(li))) {
			li = vec3(0.0);
		}
		vec3 ld = imageLoad(fg_em, tp).rgb;
		vec3 o = li + ((params.rough_skip & FG_LD_NOISY) != 0u ? ld : vec3(0.0));
		imageStore(out_radiance, tp, c.lin > 0.0 ? vec4(o, c.lin) : vec4(0.0, 0.0, 0.0, -1.0));
		if ((params.rough_skip & 0x1000000u) != 0u && c.lin > 0.0) {
			// fg_acc (debug): running means of the whole term (reused + the pixel's emitter light, before any filter) and the
			// moments of its luminance (x, x^2) and of the reused part's (x, x^2), for the per-frame noise.
			vec3 tot = li + ld;
			vec4 old = imageLoad(ref_accum, tp);
			float n1 = old.a + 1.0;
			imageStore(ref_accum, tp, vec4(old.rgb + (tot - old.rgb) / n1, n1));
			float lt = dot(tot, vec3(0.2126, 0.7152, 0.0722)), lr = dot(li, vec3(0.2126, 0.7152, 0.0722));
			vec4 om = imageLoad(fg_mom, tp);
			imageStore(fg_mom, tp, om + (vec4(lt, lt * lt, lr, lr * lr) - om) / n1);
		}
		return;
	}
	if (c.lin <= 0.0 || (pass == 2u && sp_mmax > 0.0 && c.M >= sp_mmax)) {
		fg_store(tp, c);
		return;
	}
	float pc_c = fg_phat(c, c.xr, c.nr, true);
	float wsum = pc_c * c.W * c.M;
	FgRes y = c;
	float py = pc_c;
	float M = c.M;
	vec3 yx = c.xr; // the kept sample's own receiver (its W is in that receiver's measure)
	float Z = c.M; // ub: the canonical domain (this receiver) can always keep its own sample or one it accepted
	if (pass == 1u) {
		vec4 cl = frame.prev_world_to_clip * vec4(c.xr, 1.0);
		if (cl.w > 0.0) {
			vec2 uv = (cl.xy / cl.w) * 0.5 + 0.5;
			ivec2 q = ivec2(floor(uv * vec2(params.trace_size)));
			if (all(greaterThanEqual(q, ivec2(0))) && all(lessThan(q, params.trace_size))) {
				FgRes r = fg_load_prev(q);
				if (r.lin > 0.0 && r.kind != 0u && distance(r.xr, c.xr) < 0.02 * c.lin + 0.01 && dot(r.nr, c.nr) > ndot) {
					float mp = min(r.M, cap);
					float j = fg_jacobian(r, r.xr, c.xr);
					float p2 = fg_phat(r, c.xr, c.nr, false);
					float w = p2 * r.W * mp * j;
					wsum += w;
					M += mp;
					bool took = false;
					if (w > 0.0 && ref_rand(seed) * wsum < w) {
						y = r;
						py = p2;
						yx = r.xr;
						took = true;
					}
					if (ub != 0u && (took || fg_could(y, yx, r.xr, r.nr))) {
						Z += mp; // the previous receiver's domain holds y (its own sample, or the current one seen from there)
					}
				}
			}
		}
	} else {
		vec3 qx[7], qn[7];
		float ql[7], qm[7];
		int qs = -1; // the candidate y came from (-1: this receiver's own)
		uint nq = 0u;
		for (uint k = 0u; k < kn; k++) {
			float a = 2.0 * M_PI * ref_rand(seed), rr = radius * sqrt(ref_rand(seed));
			ivec2 q = clamp(tp + ivec2(round(vec2(cos(a), sin(a)) * rr)), ivec2(0), params.trace_size - 1);
			if (q == tp) {
				continue;
			}
			FgRes r = fg_load_in(q);
			if (r.lin <= 0.0 || r.kind == 0u || abs(r.lin - c.lin) > 0.05 * c.lin || dot(r.nr, c.nr) < ndot) {
				continue;
			}
			M += r.M;
			qx[nq] = r.xr;
			qn[nq] = r.nr;
			ql[nq] = r.lin;
			qm[nq] = r.M;
			float j = fg_jacobian(r, r.xr, c.xr);
			float p2 = j > 0.0 ? fg_phat(r, c.xr, c.nr, false) : 0.0;
			if (p2 > 0.0 && !fg_visible(r, c.xr, c.nr, c.lin)) {
				p2 = 0.0;
			}
			float w = p2 * r.W * r.M * j;
			wsum += w;
			if (w > 0.0 && ref_rand(seed) * wsum < w) {
				y = r;
				py = p2;
				yx = r.xr;
				qs = int(nq);
			}
			nq++;
		}
		if (ub != 0u) {
			// Z: the candidates' M whose receiver could have kept y. The one y came from holds it by construction.
			for (uint i = 0u; i < nq; i++) {
				if (int(i) == qs) {
					Z += qm[i];
				} else if (fg_could(y, yx, qx[i], qn[i]) && (ub == 2u || fg_visible(y, qx[i], qn[i], ql[i]))) {
					Z += qm[i];
				}
			}
		}
	}
	const float md = ub != 0u ? Z : M; // the combination's normaliser (M stays the candidates' total for later reuse)
	// The kept sample, seen from this receiver.
	FgRes o = y;
	o.xr = c.xr;
	o.lin = c.lin;
	o.nr = c.nr;
	o.M = M;
	o.W = py > 0.0 && md > 0.0 ? wsum / (md * py) : 0.0;
	fg_store(tp, o);
}

void ref_main() {
	if ((uint(params.step_size) & 0xFFu) == 0u) {
		const uint fgp = (floatBitsToUint(params.temporal_alpha) >> 8u) & 3u;
		if (((uint(params.step_size) >> 27u) & 1u) != 0u && (params.rough_skip & FG_RES) != 0u && fgp != 0u) {
			fg_pass(fgp); // rt_diff_rt's reuse passes
			return;
		}
		if ((params.trace_div & (1u << 11u)) != 0u) {
			lg_refresh(); // spp 0 + trace_div bit 11: the light grid's queued cells
		} else {
			sky_build(); // spp 0: the sky table (one 8 x 8 group)
		}
		return;
	}
	// rt_spec_rt (step_size bit 27): the real-time specular signal from this same estimator (one sample per traced pixel
	// and frame at the reflection trace's resolution, no running mean): out_radiance = radiance + linear depth at the
	// trace texel, ref_accum.r = the first ray's length, for the reflections' own temporal and denoise passes.
	const bool rt = ((uint(params.step_size) >> 27u) & 1u) != 0u;
	const ivec2 tp = ivec2(gl_GlobalInvocationID.xy);
	ivec2 p = tp;
	if (rt) {
		if (any(greaterThanEqual(tp, params.trace_size))) {
			return;
		}
		p = min(tp * int(params.trace_div) + trace_jitter(), params.size - 1);
	} else if (any(greaterThanEqual(p, params.size))) {
		return;
	}
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	if (depth <= 0.0) {
		// Sky this frame. The running mean keeps its samples (alpha = this pixel's own count): with TAA / MetalFX jitter a
		// silhouette pixel is sky on some frames, and restarting it there left dotted black outlines along frames and
		// chairs against windows and strips at the image border (rt_ref_pixel_count 0: the earlier restart).
		if (rt || params.frame_index == 0u || (params.rough_skip & 0x10000000u) != 0u) {
			imageStore(ref_accum, tp, vec4(0.0));
		}
		imageStore(out_radiance, tp, rt ? vec4(0.0, 0.0, 0.0, -1.0) : vec4(0.0));
		if (rt && (params.rough_skip & FG_RES) != 0u && ((uint(params.step_size) >> 24u) & 1u) == 0u) {
			FgRes e;
			e.xs = vec3(0.0);
			e.W = 0.0;
			e.lo = vec3(0.0);
			e.M = 0.0;
			e.ns = vec3(0.0);
			e.kind = 0u;
			e.xr = vec3(0.0);
			e.lin = -1.0;
			e.nr = vec3(0.0);
			fg_store(tp, e);
			imageStore(fg_em, tp, vec4(0.0));
		}
		return;
	}
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec4 nr = normal_roughness_at(p);
	vec3 n = normalize(mat3(frame.cam_to_world) * nr.xyz);
	vec3 v = normalize(frame.cam_to_world[3].xyz - world_pos);
	if (rt && frame.jit_delta.z > 0.0 && nr.w > frame.jit_delta.z) {
		// rt_spec_max_rough (test): rougher pixels are not traced.
		imageStore(out_radiance, tp, vec4(0.0, 0.0, 0.0, lin_depth));
		imageStore(ref_accum, tp, vec4(0.0));
		return;
	}
	// The surface's geometric normal from the depth buffer (the neighbours on the nearer side in x and y): ray origins
	// are offset along it and first directions kept above its plane (the shading normal can be normal-mapped).
	vec3 ng = n;
	{
		// Per axis the in-bounds neighbour nearer in depth; an axis whose nearer neighbour is still off this surface (a
		// silhouette, a bar one or two pixels wide) or the image border on both sides gives no plane: the shading normal
		// stands in (rt_ref_ng_strict 0 = the earlier form, clamped neighbours and no checks).
		const bool strict = (params.rough_skip & 0x2000000u) == 0u;
		ivec2 sz = params.size - 1;
		vec3 c0 = view_pos;
		vec3 dxy[2];
		bool ok = true;
		for (int a = 0; a < 2; a++) {
			ivec2 o = a == 0 ? ivec2(1, 0) : ivec2(0, 1);
			ivec2 q0 = p + o, q1 = p - o;
			bool in0 = all(greaterThanEqual(q0, ivec2(0))) && all(lessThanEqual(q0, sz));
			bool in1 = all(greaterThanEqual(q1, ivec2(0))) && all(lessThanEqual(q1, sz));
			if (!strict) {
				q0 = clamp(q0, ivec2(0), sz);
				q1 = clamp(q1, ivec2(0), sz);
				in0 = true;
				in1 = true;
			}
			vec3 v0 = in0 ? view_from_depth((vec2(q0) + 0.5) / vec2(params.size), texelFetch(source_depth, q0, 0).r) : c0;
			vec3 v1 = in1 ? view_from_depth((vec2(q1) + 0.5) / vec2(params.size), texelFetch(source_depth, q1, 0).r) : c0;
			float d0 = in0 ? abs(v0.z - c0.z) : 1e30, d1 = in1 ? abs(v1.z - c0.z) : 1e30;
			dxy[a] = d0 < d1 ? v0 - c0 : c0 - v1;
			if (strict && min(d0, d1) > 0.02 * lin_depth + 0.01) {
				ok = false;
			}
		}
		vec3 gv = cross(dxy[1], dxy[0]);
		if (ok && dot(gv, gv) > 1e-20) {
			gv = normalize(mat3(frame.cam_to_world) * gv);
			gv = dot(gv, v) < 0.0 ? -gv : gv;
			if (!strict || dot(gv, n) > 0.2) {
				ng = gv;
			}
		}
	}
	const uint spp = clamp(uint(params.step_size) & 0xFFu, 1u, 4u);
	const uint bounces = clamp((uint(params.step_size) >> 8u) & 0xFFu, 1u, 16u);
	const uint max_b = clamp((uint(params.step_size) >> 16u) & 0xFFu, bounces, 16u);
	const bool spec = ((uint(params.step_size) >> 24u) & 1u) != 0u;
	// rt_ref_far 1 (ablation): the path ends at its first hit, which takes the DDGI volume's irradiance for everything
	// beyond (the real-time hit shading's far bounce) instead of further bounces.
	const bool far_ddgi = ((uint(params.step_size) >> 30u) & 1u) != 0u && frame.misc.w > 0.5;
	// rt_ref_exact 1: the first hit's specular as one VNDF draw weighted by F x G2 / G1 with the surface's own F0 (from
	// a camera ray into the TLAS: its hit material), written with alpha 2 so the scene shader applies no split-sum
	// factor; pixels whose camera ray finds another surface keep the split-sum form. rt_ref_cycles_side 1: samples
	// below the geometric plane carry nothing (Cycles' bsdf_*_sample return no sample there) instead of being
	// redrawn / mirrored. rt_ref_furnace 1: every first ray sees radiance 1 (white furnace; no tracing).
	const bool exact_on = ((uint(params.step_size) >> 28u) & 1u) != 0u;
	const bool cyc_side = ((uint(params.step_size) >> 29u) & 1u) != 0u;
	const bool furnace = ((uint(params.step_size) >> 31u) & 1u) != 0u;
	bool exact = false;
	vec3 f0p = vec3(0.04);
	float metal0 = 0.0; // rt_spec_ratio: the f90 rule needs it
	// rt_ref_view_probe 1 (rough_skip bit 24, specular signal): a diagnostic, see below; written with alpha 2 (no BRDF).
	const bool view_probe = spec && (params.rough_skip & 0x1000000u) != 0u;
	if (view_probe) {
		exact = true;
	}
	if (spec && exact_on && (uint(frame.prev_cam.w) & 8u) != 0u) {
		uvec2 q2 = texelFetch(realism_f0, p, 0).rg;
		uint q = q2.x | (q2.y << 8u);
		if (q != 0u) {
			vec3 f0s = vec3(float(q >> 11u) / 31.0, float((q >> 5u) & 63u) / 63.0, float(q & 31u) / 31.0);
			f0p = f0s * f0s;
			metal0 = 0.0;
			exact = true;
		}
	}
	if (spec && exact_on && !exact) {
		vec3 cam = frame.cam_to_world[3].xyz;
		float dist = length(world_pos - cam);
		vec3 cd0 = (world_pos - cam) / max(dist, 1e-6);
		rayQueryEXT pq;
		rayQueryInitializeEXT(pq, tlas, gl_RayFlagsNoneEXT, 0x05, cam, 0.0, cd0, dist * 1.05 + 0.05);
		TRACE_QUERY(pq);
		if (rayQueryGetIntersectionTypeEXT(pq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
			float pt = rayQueryGetIntersectionTEXT(pq, true);
			if (abs(pt - dist) < 0.01 * dist + 0.01) {
				uint pinst = uint(rayQueryGetIntersectionInstanceIdEXT(pq, true));
				uint pprim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(pq, true));
				GIRecord prec = gi_records.data[pinst];
				RefMat pm = ref_material(pinst, pprim, rayQueryGetIntersectionBarycentricsEXT(pq, true), dist * 0.002, prec, n);
				f0p = mix(vec3(0.16 * pm.specular * pm.specular), pm.base, pm.metal);
				metal0 = pm.metal;
				exact = true;
			}
		}
	}
	const float tmax = params.max_roughness;
	const float gain = uintBitsToFloat(params.pad0); // emission x the camera's exposure
	vec3 sum = vec3(0.0);
	float first_t = 0.0; // rt_spec_rt: the first rays' mean length (a miss counts as tmax)
	// rt_diff_rt reservoirs: the first vertex's own emitter light (light samples + the MIS-weighted emission of the first hit:
	// the pixel term), the first ray's direction and its hit (point, geometric normal facing the receiver) or miss.
	vec3 fg_ld = vec3(0.0), fg_dir0 = n, fg_xs = vec3(0.0), fg_ns = vec3(0.0);
	uint fg_kind = 0u;
	// rt_ref_hit_emission 0 (rough_skip bit 30): diagnostic, the hits' emission left out (local lights and sun kept).
	const float hit_emit = (params.rough_skip & 0x40000000u) != 0u ? 0.0 : 1.0;
	// rt_ref_emitters 1 (rough_skip bit 31): EM_K light samples on the emissive triangles at every path vertex, MIS with
	// the BSDF rays (power heuristic); the last vertex (no further ray) takes its light samples at full weight.
	const bool emit_on = (params.rough_skip & 0x80000000u) != 0u && hit_emit > 0.0 && em_count() > 0u;
	// rt_ref_em_debug (REF only, trace_div bits 8-9): 1 = light samples alone (BSDF hits on listed emitters count 0, light
	// samples weight 1), 2 = BSDF hits alone at weight 1 (no light samples; must equal emitters off), 3 = 1 without shadow rays.
	const uint em_dbg = rt ? 0u : (params.trace_div >> 8u) & 3u;
	// rt_ref_first_hit (REF only, trace_div bits 12-13; bounce experiment): at the first bounce's hit the path stops and
	// returns 1 = the cache's L_o there, 2 = the hit's own direct light (emitters, sun, local lights) + albedo x the
	// cache's E_ind there (the cells must hold only the rest: em_pixel on), 3 = as 2 (run with finer wc_cell_size).
	// Cells: the screen's LOD (bias 0), claimed and touched at the hit (live as the screen's), the volume where they
	// cover less (cw as the screen pass). rt_ref_first_tmax (temporal_alpha, REF only): first-bounce hits farther than
	// this add their emission only (the bounce from nearer hits alone; 0 = off).
	// rt_diff_rt (the diffuse signal in rt mode: the traced final gather) always takes form 2 at its first hit.
	const uint fh_mode = rt ? (spec ? 0u : 2u) : (params.trace_div >> 12u) & 3u;
	const float fh_tmax = rt ? 0.0 : params.temporal_alpha;
	// Resampled light sampling (denoise_scale, unused by this pass, = M + 64 x vertices): M > 0: M candidates by emitted
	// power, resampled by their unshadowed contribution, one visibility ray. At the first surface the BSDF ray's hit is
	// one more candidate (MIS-weighted resampling, balance heuristic over the M + 1 candidates); at a vertex whose BSDF
	// ray is not traced (rt_spec_rt's hit, the reference's last vertex) the M light candidates alone. Reference path
	// vertices with a further ray keep the K = 4 MIS samples. vertices (rt_spec_rt): 1 = first surface, 2 = hit, 0/3 = both.
	const uint ris_enc = uint(max(params.denoise_scale, 0.0) + 0.5);
	const uint ris_m = emit_on ? min(ris_enc & 63u, 32u) : 0u;
	const uint ris_where = (ris_enc >> 6u) & 3u;
	// Sky candidates (bits 8-13: rt_ref_sky_ris / rt_spec_sky_ris = M_S): the first surface's reservoir also takes M_S
	// directions from the sky table, the BSDF ray's miss as their MIS partner; one visibility ray for the winner.
	const uint ris_s = min((ris_enc >> 8u) & 63u, 32u);
	const bool ris_v0 = (ris_m > 0u || ris_s > 0u) && (ris_where == 0u || ris_where == 3u || ris_where == 1u);
	// rt_ref_sky_debug (REF trace_div bit 10): the first surface's sky candidates' visible share instead of the picture
	// (r: plain, g: weighted by their unshadowed contribution / pdf), also counted in gx_counts (0 candidates, 1 visible,
	// 2 resampled picks, 3 visible picks; the log's REF_SKY lines).
	const bool sky_dbg = !rt && ((params.trace_div >> 10u) & 1u) != 0u;
	const bool ris_v1 = ris_m > 0u && (ris_where == 0u || ris_where == 3u || ris_where == 2u);
	const bool em_v0 = emit_on && (!rt || ris_m == 0u || ris_v0);
	const bool em_v1 = emit_on && (!rt || ris_m == 0u || ris_v1);
	// rt_spec_src_off (rt_spec_rt only; the bits of temporal_alpha, which this pass does not otherwise read): sources left
	// out, to find which one a signal's outliers come from: 1 sky at a miss, 2 emission at the hit, 4 emitter light samples,
	// 8 the sun at the hit, 16 local lights at the hit, 32 the DDGI volume beyond the hit.
	const uint src_off = rt ? floatBitsToUint(params.temporal_alpha) & 63u : 0u;
	const float s_sky = (src_off & 1u) != 0u ? 0.0 : 1.0;
	const float s_hem = (src_off & 2u) != 0u ? 0.0 : 1.0;
	const float s_ems = (src_off & 4u) != 0u ? 0.0 : 1.0;
	const float s_sun = (src_off & 8u) != 0u ? 0.0 : 1.0;
	const float s_loc = (src_off & 16u) != 0u ? 0.0 : 1.0;
	const float s_far = (src_off & 32u) != 0u ? 0.0 : 1.0;
	// rt_diff_em_cap (diffuse rt only, test; temporal_alpha bits 16-31 = cap x 64, 0 = off): each emitter light sample at
	// the gather's hit limited to this luminance (exposed units); the energy it removes shows as the fg_acc mean's drop.
	const float em_cap = rt ? float(floatBitsToUint(params.temporal_alpha) >> 16u) / 64.0 : 0.0;
	for (uint s = 0u; s < spp; s++) {
		uint seed = ref_hash(uint(p.x) * 1973u + uint(p.y) * 9277u + (params.frame_index * 4u + s) * 26699u + (spec ? 0x51ed27u : 0u));
		if ((ddgi.wc_a.x & WC_FLAG_LG) != 0u) {
			lg_bind(world_pos, ng, false); // the first surface's light-grid cell (em_cand / em_pdf below)
		}
		vec3 dir;
		vec3 w0 = vec3(1.0); // the first direction's weight (rt_ref_exact: F x G2 / G1; 0: no sample)
		float spread; // the ray cone's spread (radians) for the texture LOD
		if (spec) {
			vec3 tx = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
			vec3 ty = cross(n, tx);
			vec3 vt = vec3(dot(v, tx), dot(v, ty), dot(v, n));
			float alpha = max(nr.w * nr.w, 0.001);
			// VNDF samples that leave below the surface are redrawn (at most 8 draws): the prefiltered radiance the
			// split-sum BRDF multiplies is the mean over the lobe's directions above the horizon. (Replacing them by the
			// mirror direction put sharp mirror images on rough floors seen at grazing angles.)
			dir = reflect(-v, n);
			if (exact) {
				// One draw: below the horizon (shading or geometric) the sample is 0 (G2 = 0); else F x G2 / G1.
				vec2 u = vec2(ref_rand(seed), ref_rand(seed));
				vec3 h = sample_ggx_vndf(vt, alpha, u);
				h = normalize(tx * h.x + ty * h.y + n * h.z);
				dir = reflect(-v, h);
				float nl = dot(dir, n), nv = max(dot(v, n), 1e-4);
				if (nl <= 0.0 || dot(dir, ng) <= 0.0) {
					w0 = vec3(0.0);
				} else {
					float a2 = alpha * alpha;
					float lv = 0.5 * (sqrt(1.0 + a2 * (1.0 - nv * nv) / (nv * nv)) - 1.0);
					float ll = 0.5 * (sqrt(1.0 + a2 * (1.0 - nl * nl) / (nl * nl)) - 1.0);
					w0 = ref_fresnel(f0p, dot(v, h)) * ((1.0 + lv) / (1.0 + lv + ll));
				}
			} else {
				for (uint k = 0u; k < 8u; k++) {
					vec2 u = vec2(ref_rand(seed), ref_rand(seed));
					vec3 h = sample_ggx_vndf(vt, alpha, u);
					h = normalize(tx * h.x + ty * h.y + n * h.z);
					vec3 d = reflect(-v, h);
					if (dot(d, n) > 0.0 && dot(d, ng) > 0.0) {
						dir = d;
						break;
					}
				}
			}
			spread = max(alpha, 0.002);
		} else {
			dir = ref_cosine(n, seed);
			if (dot(dir, ng) <= 0.0) {
				if (cyc_side) {
					w0 = vec3(0.0);
				} else {
					dir = dir - 2.0 * dot(dir, ng) * ng; // mirrored above the geometric plane
				}
			}
			spread = 0.5;
		}
		if (view_probe) {
			dir = -v;
			w0 = vec3(1.0);
			spread = 0.0; // the camera ray's own footprint only (texture mips as the scene shader picks them)
		}
		// rt_ref_emitters: light samples from the first surface (its signal's weight: cosine / pi for the diffuse signal, the
		// VNDF pdf for the specular one, x F G2 / G1 with rt_ref_exact), before the BSDF sample's own early exits.
		vec3 nee0 = vec3(0.0);
		float pdf_prev = 0.0; // the BSDF pdf of the ray just traced (MIS); 0 = its emitter hits count fully
		// The first surface's reservoir (resampled form): the kept candidate and the running sum of resampling weights.
		const bool r0_on = ris_v0 && !view_probe && !furnace && em_dbg != 2u;
		const float alpha_v0 = max(nr.w * nr.w, 0.001);
		float r0_wsum = 0.0, r0_phat = 0.0;
		vec3 r0_pos = vec3(0.0), r0_f = vec3(0.0), r0_le = vec3(0.0);
		uvec2 r0_si = uvec2(0xFFFFFFFFu);
		uint r0_prim = 0u;
		vec2 r0_bary = vec2(0.0);
		uint r0_kind = 0u; // 0 emitter light sample, 1 the BSDF ray's emitter hit, 2 sky sample, 3 the BSDF ray's miss
		if (sky_dbg && ris_s > 0u && !view_probe && !furnace) {
			vec3 od = world_pos + ng * (frame.misc.y * (1.0 + 0.02 * lin_depth));
			float hv = 0.0, hc = 0.0, wv = 0.0, wc = 0.0;
			for (uint k = 0u; k < 8u; k++) {
				vec3 sd;
				float ps;
				if (!sky_sample(seed, sd, ps)) {
					continue;
				}
				vec4 fw = ref_v0_weight(spec, exact, n, ng, v, alpha_v0, f0p, sd);
				float ph = dot(fw.rgb, vec3(0.2126, 0.7152, 0.0722)) * dot(ref_sky(sd), vec3(0.2126, 0.7152, 0.0722)) / max(ps, 1e-12);
				if (ph <= 0.0) {
					continue;
				}
				float vis = sky_visible(od, sd, tmax) ? 1.0 : 0.0;
				atomicAdd(gx_counts.data[0], 1u);
				atomicAdd(gx_counts.data[1], uint(vis));
				hv += vis;
				hc += 1.0;
				wv += vis * ph;
				wc += ph;
			}
			if (wc > 0.0) {
				atomicAdd(gx_counts.data[2], 1u); // the contribution-weighted share as a resampled pick: visible with probability wv / wc
				atomicAdd(gx_counts.data[3], ref_rand(seed) * wc < wv ? 1u : 0u);
			}
			sum += vec3(hc > 0.0 ? hv / hc : 0.0, wc > 0.0 ? wv / wc : 0.0, 0.0);
			continue;
		}
		if (r0_on) {
			for (uint k = 0u; k < ris_m; k++) {
				vec3 l, sp;
				float pl, lm;
				uvec2 si;
				uint pr;
				vec2 bc;
				if (!em_cand(world_pos, seed, l, pl, lm, si, sp, pr, bc)) {
					continue;
				}
				vec4 fw = ref_v0_weight(spec, exact, n, ng, v, alpha_v0, f0p, l);
				float ph = dot(fw.rgb, vec3(0.2126, 0.7152, 0.0722)) * lm;
				float w = em_ris_w(ph, float(ris_m), pl, 1.0, fw.a);
				if (w <= 0.0) {
					continue;
				}
				r0_wsum += w;
				if (ref_rand(seed) * r0_wsum < w) {
					r0_pos = sp;
					r0_si = si;
					r0_prim = pr;
					r0_bary = bc;
					r0_f = fw.rgb;
					r0_phat = ph;
					r0_kind = 0u;
				}
			}
			for (uint k = 0u; k < ris_s; k++) {
				vec3 sd;
				float ps;
				if (!sky_sample(seed, sd, ps)) {
					continue;
				}
				vec4 fw = ref_v0_weight(spec, exact, n, ng, v, alpha_v0, f0p, sd);
				vec3 sk = ref_sky(sd);
				float ph = dot(fw.rgb, vec3(0.2126, 0.7152, 0.0722)) * dot(sk, vec3(0.2126, 0.7152, 0.0722));
				float w = ph / (float(ris_s) * ps + fw.a);
				if (w <= 0.0) {
					continue;
				}
				r0_wsum += w;
				if (ref_rand(seed) * r0_wsum < w) {
					r0_pos = sd;
					r0_f = fw.rgb;
					r0_phat = ph;
					r0_le = sk;
					r0_kind = 2u;
				}
			}
			pdf_prev = spec ? ref_vndf_pdf(n, v, dir, alpha_v0) : max(dot(n, dir), 0.0) / M_PI;
		}
		if (em_v0 && !(r0_on && ris_m > 0u) && !view_probe && !furnace && em_dbg != 2u) {
			const float alpha0 = max(nr.w * nr.w, 0.001);
			vec3 o0 = world_pos + ng * (frame.misc.y * (1.0 + 0.02 * lin_depth));
			for (uint k = 0u; k < EM_K; k++) {
				vec3 l, le;
				float dist, pl;
				uvec2 si;
				vec3 sp;
				if (!em_sample(world_pos, seed, l, dist, le, pl, si, sp) || dot(l, ng) <= 0.0 || dot(l, n) <= 0.0) {
					continue;
				}
				float pb;
				vec3 f;
				if (spec) {
					pb = ref_vndf_pdf(n, v, l, alpha0);
					f = vec3(pb);
					if (exact) {
						vec3 hh = normalize(v + l);
						float nl = dot(l, n), nv = max(dot(v, n), 1e-4);
						float a2 = alpha0 * alpha0;
						float lv = 0.5 * (sqrt(1.0 + a2 * (1.0 - nv * nv) / (nv * nv)) - 1.0);
						float ll = 0.5 * (sqrt(1.0 + a2 * (1.0 - nl * nl) / (nl * nl)) - 1.0);
						f *= ref_fresnel(f0p, dot(v, hh)) * ((1.0 + lv) / (1.0 + lv + ll));
					}
				} else {
					pb = dot(l, n) / M_PI;
					f = vec3(pb);
				}
				if (pb <= 0.0 || !em_visible(o0, sp, si)) {
					continue;
				}
				nee0 += f * le * ((em_dbg >= 1u ? 1.0 : em_mis(float(EM_K) * pl, pb)) / pl);
			}
			nee0 *= gain / float(EM_K);
			pdf_prev = spec ? ref_vndf_pdf(n, v, dir, alpha0) : max(dot(n, dir), 0.0) / M_PI;
		}
		vec3 o_v0 = world_pos + ng * (frame.misc.y * (1.0 + 0.02 * lin_depth));
		if (furnace || all(equal(w0, vec3(0.0)))) {
			// No BSDF candidate (its sample carries nothing): the reservoir as it is.
			vec3 r0c = vec3(0.0);
			if (r0_on && r0_wsum > 0.0 && r0_phat > 0.0) {
				if (r0_kind == 2u) {
					r0c = sky_visible(o_v0, r0_pos, tmax) ? r0_f * r0_le * (r0_wsum / r0_phat * s_sky) : vec3(0.0);
				} else if (r0_kind == 0u && em_visible(o_v0, r0_pos, r0_si)) {
					r0c = r0_f * ref_emission(r0_si.x, r0_prim, r0_bary) * (r0_wsum / r0_phat * gain * s_ems);
				}
			}
			sum += furnace ? w0 : nee0 * s_ems + r0c;
			fg_ld = furnace ? vec3(0.0) : nee0 * s_ems + r0c;
			continue;
		}
		vec3 origin = world_pos + ng * (frame.misc.y * (1.0 + 0.02 * lin_depth));
		if (view_probe) {
			// rt_ref_view_probe: the path starts at the camera along this pixel's view ray, so the first hit is the
			// surface (or the pane, or what lies behind it) the tracer sees where the camera looks, shaded as any hit.
			origin = frame.cam_to_world[3].xyz;
		}
		vec3 T = w0;
		// rt_ref_no_caustics 1 (rough_skip bit 29): Cycles with caustics_reflective off (svm/closure.h: a ray from a
		// diffuse bounce sees no glossy / metal / specular-dielectric lobe, and the diffuse keeps its full base colour).
		const bool no_caustics = (params.rough_skip & 0x20000000u) != 0u;
		bool from_diffuse = !spec; // this ray left a diffuse bounce
		vec3 L = nee0 * s_ems;
		fg_ld = L;
		fg_dir0 = dir;
		vec3 x_prev = world_pos; // the previous vertex itself (light pdfs of BSDF hits are measured from it)
		float width = lin_depth * 0.002; // the camera pixel's footprint at the first surface
		for (uint b = 0u; b < max_b; b++) {
			rayQueryEXT rq;
			rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0x05, origin, 0.0005, dir, tmax); // solid + emissive
			TRACE_QUERY(rq);
			if (rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT) {
				if (b == 0u && r0_on && ris_s > 0u) {
					// The first surface's resampled form: the BSDF ray's miss is the sky candidates' MIS partner, counted
					// through the reservoir.
					vec4 fw = ref_v0_weight(spec, exact, n, ng, v, alpha_v0, f0p, dir);
					vec3 sk = ref_sky(dir);
					float ph = dot(fw.rgb, vec3(0.2126, 0.7152, 0.0722)) * dot(sk, vec3(0.2126, 0.7152, 0.0722));
					float w = ph / (float(ris_s) * sky_pdf(dir) + pdf_prev);
					if (w > 0.0) {
						r0_wsum += w;
						if (ref_rand(seed) * r0_wsum < w) {
							r0_kind = 3u;
							r0_f = fw.rgb;
							r0_phat = ph;
							r0_le = sk;
						}
					}
				} else {
					L += T * ref_sky(dir) * s_sky;
				}
				if (b == 0u) {
					fg_kind = 2u;
					fg_xs = dir;
				}
				first_t += b == 0u ? tmax : 0.0;
				break;
			}
			float t = rayQueryGetIntersectionTEXT(rq, true);
			first_t += b == 0u ? t : 0.0;
			uint inst = uint(rayQueryGetIntersectionInstanceIdEXT(rq, true));
			uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
			vec2 bary = rayQueryGetIntersectionBarycentricsEXT(rq, true);
			GIRecord rec = gi_records.data[inst];
			vec3 hit = origin + dir * t;
			vec3 vv = -dir;
			vec3 gn = vv;
			if (rec.tri_offset != NO_NORMALS) {
				vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[rec.tri_offset + prim]));
				gn = normalize(vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no)));
			}
			width += spread * t;
			RefMat m = ref_material(inst, prim, bary, width, rec, gn);
			vec3 ns = m.n;
			if (dot(gn, vv) < 0.0) { // the side the ray arrives on (one-sided meshes are seen from both sides, as in Cycles)
				gn = -gn;
				ns = -ns;
			}
			if (dot(ns, vv) <= 0.0) {
				ns = gn;
			}
			const vec3 f0 = mix(vec3(0.16 * m.specular * m.specular), m.base, m.metal);
			const float alpha = max(m.rough * m.rough, 0.002);
			// Layered as Cycles' Principled BSDF: the diffuse base gets the light the specular layer does not reflect,
			// (1 - its directional albedo E(n.v, roughness, F0); Karis' analytic fit of the split-sum terms). Without it
			// every hit returned diffuse + specular > albedo and the excess grew with the bounce count (hall: 0.91 / 1.02 /
			// 1.11 / 1.19 of Cycles at 1 / 2 / 4 / 8 bounces, 2026-12-25). rt_ref_layered 0: the earlier sum.
			vec3 cd = m.base * (1.0 - m.metal);
			const bool lobe_off = no_caustics && from_diffuse;
			if ((params.rough_skip & 0x4000000u) == 0u && !lobe_off) {
				const vec4 c0 = vec4(-1.0, -0.0275, -0.572, 0.022);
				const vec4 c1 = vec4(1.0, 0.0425, 1.04, -0.04);
				vec4 rr = m.rough * c0 + c1;
				float nvh = clamp(dot(ns, vv), 1e-4, 1.0);
				float a004 = min(rr.x * rr.x, exp2(-9.28 * nvh)) * rr.x + rr.y;
				vec2 ab = vec2(-1.04, 1.04) * a004 + rr.zw;
				cd *= clamp(vec3(1.0) - (f0 * ab.x + ab.y), vec3(0.0), vec3(1.0));
			}
			// The hit's own emission (rt_ref_emitters: MIS-weighted against the light samples taken at the previous vertex).
			float wem = 1.0;
			if (b == 0u && r0_on && ris_m > 0u) {
				// The first surface's resampled form: a hit on a listed emitter is the BSDF candidate; its emission is
				// counted through the reservoir (weight 0 here).
				float pl = em_pdf(inst, prim, x_prev, hit);
				if (pl > 0.0) {
					wem = 0.0;
					vec4 fw = ref_v0_weight(spec, exact, n, ng, v, alpha_v0, f0p, dir);
					float lm = em_tris.data[em_index(EM_LIGHT_BASE(inst), prim)].sel.z * em_tris.data[0].p0.x;
					float ph = dot(fw.rgb, vec3(0.2126, 0.7152, 0.0722)) * lm;
					float w = em_ris_w(ph, float(ris_m), pl, 1.0, pdf_prev);
					if (w > 0.0) {
						r0_wsum += w;
						if (ref_rand(seed) * r0_wsum < w) {
							r0_kind = 1u;
							r0_f = fw.rgb;
							r0_phat = ph;
							r0_le = m.emission;
						}
					}
				}
			} else if (emit_on && pdf_prev > 0.0) {
				float pl = em_pdf(inst, prim, x_prev, hit);
				wem = pl > 0.0 ? (em_dbg == 1u || em_dbg == 3u ? 0.0 : (em_dbg == 2u ? 1.0 : em_mis(pdf_prev, float(EM_K) * pl))) : 1.0;
			}
			L += T * m.emission * (gain * hit_emit * wem * s_hem);
			if (b == 0u) {
				fg_ld = L; // the first hit's emission belongs to the pixel's emitter light (MIS partner of nee0)
				fg_kind = 1u;
				fg_xs = hit;
				fg_ns = gn;
			}
			if (b == 0u && fh_tmax > 0.0 && t > fh_tmax) {
				break; // rt_ref_first_tmax: this hit's bounce is not counted
			}
			vec3 fh_cell = vec3(0.0); // rt_ref_first_hit: the cache at the hit (x the view scale), read below
			if (b == 0u && fh_mode != 0u) {
				int own;
				uvec2 own_key;
				vec4 e = wc_bilinear(hit, ns, fh_mode == 1u ? 0u : ((ddgi.wc_a.x & WC_FLAG_FILTER) != 0u ? 2u : 1u), float(ddgi.wc_d.z), 0u, 0.0, own, own_key);
				bool fresh = false;
				if (own < 0) {
					own = wc_find_or_insert(own_key, fresh);
				}
				if (own >= 0) {
					wc_cells.data[own].meta.z = ddgi.wc_a.z;
					if (fresh) {
						wc_cells.data[own].anchor.w = uintBitsToFloat(WC_NO_RECORD);
					}
					wc_touch(own, hit, ns, WC_NO_RECORD, seed ^ 0x51ed270bu);
				}
				const float cw = clamp(e.a * 2.0, 0.0, 1.0);
				const vec3 vol = frame.misc.w > 0.5 ? ddgi_sample_irradiance(hit, ns, vv).rgb : vec3(0.0);
				const vec3 cache = e.a > 1e-4 ? e.rgb / e.a : vec3(0.0);
				if (fh_mode == 1u) {
					// L_o (reflected only with em_hit; the emission was added above) where the cells cover, the volume's
					// indirect light where they don't.
					L += T * mix(cd * vol, cache, cw) * DDGI_VIEW_SCALE(ddgi);
					break;
				}
				fh_cell = mix(vol, cache, cw);
			}
			// The continuation's lobe choice (also the light samples' MIS pdf): GGX (VNDF) with probability ~ the Fresnel
			// share, else cosine-weighted diffuse.
			vec3 fv = ref_fresnel(f0, dot(ns, vv));
			float ls = dot(fv, vec3(0.2126, 0.7152, 0.0722));
			float ld = dot(cd, vec3(0.2126, 0.7152, 0.0722));
			float ps = clamp(ls / max(ls + ld, 1e-4), 0.05, 0.95);
			if (ld <= 1e-4) {
				ps = 1.0;
			}
			if (lobe_off) {
				ps = 0.0;
			}
			const bool cont = !far_ddgi && !(b == 0u && fh_mode >= 2u) && b + 1u < max_b && !(lobe_off && ld <= 1e-4);
			if (em_v1 && em_dbg != 2u && ris_m > 0u && !cont) {
				// A vertex whose BSDF ray is not traced: M light candidates, one kept, one visibility ray.
				float wsum = 0.0, phk = 0.0;
				vec3 fk = vec3(0.0), pk = vec3(0.0);
				uvec2 sik = uvec2(0xFFFFFFFFu);
				uint prk = 0u;
				vec2 bck = vec2(0.0);
				for (uint k = 0u; k < ris_m; k++) {
					vec3 l, sp;
					float pl, lm;
					uvec2 si;
					uint pr;
					vec2 bc;
					if (!em_cand(hit, seed, l, pl, lm, si, sp, pr, bc)) {
						continue;
					}
					float ndl = dot(ns, l);
					if (ndl <= 0.0 || dot(gn, l) <= 0.0) {
						continue;
					}
					vec3 f = cd * (ndl / M_PI) + (lobe_off ? vec3(0.0) : ref_ggx(ns, vv, l, alpha, f0) * ndl);
					float ph = dot(f, vec3(0.2126, 0.7152, 0.0722)) * lm;
					float w = em_ris_w(ph, float(ris_m), pl, 0.0, 0.0);
					if (w <= 0.0) {
						continue;
					}
					wsum += w;
					if (ref_rand(seed) * wsum < w) {
						fk = f;
						phk = ph;
						pk = sp;
						sik = si;
						prk = pr;
						bck = bc;
					}
				}
				if (wsum > 0.0 && phk > 0.0 && em_visible(hit + gn * 0.01, pk, sik)) {
					L += T * fk * ref_emission(sik.x, prk, bck) * (wsum / phk * gain * s_ems);
				}
			} else if (em_v1 && em_dbg != 2u) {
				vec3 ne = vec3(0.0);
				vec3 lo0 = hit + gn * 0.01;
				for (uint k = 0u; k < EM_K; k++) {
					vec3 l, le;
					float dist, pl;
					uvec2 si;
					vec3 sp;
					if (!em_sample(hit, seed, l, dist, le, pl, si, sp)) {
						continue;
					}
					float ndl = dot(ns, l);
					if (ndl <= 0.0 || dot(gn, l) <= 0.0 || !em_visible(lo0, sp, si)) {
						continue;
					}
					vec3 f = cd * (ndl / M_PI) + (lobe_off ? vec3(0.0) : ref_ggx(ns, vv, l, alpha, f0) * ndl);
					float pb = ps * ref_vndf_pdf(ns, vv, l, alpha) + (1.0 - ps) * ndl / M_PI;
					vec3 t = f * le * ((cont && em_dbg == 0u ? em_mis(float(EM_K) * pl, pb) : 1.0) / pl);
					if (em_cap > 0.0) {
						float ty = dot(t, vec3(0.2126, 0.7152, 0.0722)) * (gain / float(EM_K));
						t *= ty > em_cap ? em_cap / ty : 1.0;
					}
					ne += t;
				}
				L += T * ne * (gain / float(EM_K) * s_ems);
			}
			// Next-event estimation: directional lights with a shadow ray, full BRDF (diffuse + GGX).
			vec3 lo = hit + gn * 0.01;
			for (uint i = 0u; i < min(uint(frame.misc.x), uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
				vec3 Ld = normalize(mat3(frame.cam_to_world) * directional_lights.data[i].direction);
				float ndl = dot(ns, Ld);
				if (ndl <= 0.0 || dot(gn, Ld) <= 0.0) {
					continue;
				}
				float vis = 1.0;
				if (directional_lights.data[i].shadow_opacity > 0.001) {
					rayQueryEXT sq;
					rayQueryInitializeEXT(sq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x01, lo, 0.0005, Ld, 2000.0);
					TRACE_QUERY(sq);
					vis = rayQueryGetIntersectionTypeEXT(sq, true) != gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 - directional_lights.data[i].shadow_opacity : 1.0;
				}
				vec3 f = cd * (ndl / M_PI) + (lobe_off ? vec3(0.0) : ref_ggx(ns, vv, Ld, alpha, f0) * ndl);
				L += T * directional_lights.data[i].color * directional_lights.data[i].energy * f * (vis * s_sun);
			}
			// Local lights (the engine's list with its shadow rays): diffuse lobe.
			if (frame.gx_ext.x > 0u) {
				gx_local_shadow_rays = 0u;
				L += T * cd * local_lights_radiance(hit, ns, ref_hash(seed ^ 0x68bc21ebu), false) * s_loc;
			}
			if (far_ddgi) {
				L += T * cd * ddgi_sample_irradiance(hit, ns, vv).rgb * (DDGI_VIEW_SCALE(ddgi) * s_far);
				break;
			}
			if (b == 0u && fh_mode >= 2u) {
				L += T * cd * fh_cell * (DDGI_VIEW_SCALE(ddgi) * s_far); // rt_ref_first_hit 2 / 3: the hit's direct light (above) + E_ind
				break;
			}
			// Continue (the lobe choice above).
			if (lobe_off && ld <= 1e-4) {
				break; // nothing left to scatter
			}
			from_diffuse = false;
			vec3 nd;
			if (ref_rand(seed) < ps) {
				vec3 tx = normalize(abs(ns.y) < 0.99 ? cross(ns, vec3(0.0, 1.0, 0.0)) : cross(ns, vec3(1.0, 0.0, 0.0)));
				vec3 ty = cross(ns, tx);
				vec3 vt = vec3(dot(vv, tx), dot(vv, ty), dot(vv, ns));
				vec3 h = sample_ggx_vndf(vt, alpha, vec2(ref_rand(seed), ref_rand(seed)));
				h = normalize(tx * h.x + ty * h.y + ns * h.z);
				nd = reflect(dir, h);
				float ndl = dot(ns, nd);
				if (ndl <= 0.0 || dot(gn, nd) <= 0.0) {
					break; // below the surface: the masking term (G2 / G1 = 0), the path ends
				}
				T *= ref_fresnel(f0, dot(vv, h)) * ref_g1(ndl, alpha * alpha) / ps;
				spread = max(spread, alpha);
			} else {
				nd = ref_cosine(ns, seed);
				if (dot(gn, nd) <= 0.0) {
					if (cyc_side) {
						break; // Cycles: no sample below the geometric plane
					}
					nd = nd - 2.0 * dot(nd, gn) * gn; // a shading-normal sample below the geometric plane, mirrored above it
				}
				T *= cd / (1.0 - ps);
				from_diffuse = true;
				spread = 0.5;
			}
			if (b + 1u >= bounces) {
				float q = clamp(max(T.r, max(T.g, T.b)), 0.05, 0.95);
				if (ref_rand(seed) > q) {
					break;
				}
				T /= q;
			}
			if (emit_on) {
				float ndn = max(dot(ns, nd), 0.0);
				pdf_prev = ps * ref_vndf_pdf(ns, vv, nd, alpha) + (1.0 - ps) * ndn / M_PI;
			}
			origin = lo;
			x_prev = hit;
			dir = nd;
		}
		// The first surface's reservoir: the kept candidate's contribution (a light candidate takes its visibility ray).
		if (r0_on && r0_wsum > 0.0 && r0_phat > 0.0) {
			vec3 r0c = vec3(0.0);
			if (r0_kind == 1u) {
				r0c = r0_f * r0_le * (r0_wsum / r0_phat * gain * s_ems);
			} else if (r0_kind == 3u) {
				r0c = r0_f * r0_le * (r0_wsum / r0_phat * s_sky);
			} else if (r0_kind == 2u) {
				if (sky_visible(o_v0, r0_pos, tmax)) {
					r0c = r0_f * r0_le * (r0_wsum / r0_phat * s_sky);
				}
			} else if (em_visible(o_v0, r0_pos, r0_si)) {
				r0c = r0_f * ref_emission(r0_si.x, r0_prim, r0_bary) * (r0_wsum / r0_phat * gain * s_ems);
			}
			L += r0c;
			// rt_diff_rt with rt_ref_em_ris > 0 (sky candidates 0): the reservoir's emitter light (a light sample or the
			// BSDF ray's emitter hit) is the pixel's direct lamp light, not the reused indirect part.
			if (rt && !spec && (params.rough_skip & FG_RES) != 0u && (r0_kind == 0u || r0_kind == 1u)) {
				fg_ld += r0c;
			}
		}
		sum += L;
	}
	vec3 smp = sum / float(spp);
	if (any(isnan(smp)) || any(isinf(smp))) {
		smp = vec3(0.0);
	}
	if (rt) {
		if (exact && spec) {
			// rt_spec_ratio (dn2q; exact is only set in rt mode by it): the samples carry F x G2 / G1; divide by the split-sum
			// factor the scene shader multiplies back (same LUT, roughness, n.v, f0, f90), so the denoised signal stays
			// demodulated and the composite's mean is exact.
			float nv_d = clamp(dot(n, v), 0.0001, 1.0);
			vec2 env = textureLod(realism_dfg, vec2(nv_d, 1.0 - nr.w), 0.0).rg;
			float f90 = clamp(50.0 * f0p.g, metal0, 1.0);
			smp /= max((f90 - f0p) * env.x + f0p * env.y, vec3(1e-3));
		}
		if (spec && ((uint(params.step_size) >> 28u) & 1u) != 0u && (uint(frame.prev_cam.w) & 4u) != 0u) {
			smp = vec3(exact ? 1.0 : 0.0, 1.0, 0.0); // rt_spec_ratio 2 (test): R / G = share of pixels with the exact weights
		}
		if (!spec && (params.rough_skip & FG_RES) != 0u) {
			// rt_diff_rt reservoirs: this frame's sample (M 1, W = 1 / its pdf: pi / cos), the pixel's emitter light apart.
			FgRes r;
			r.lo = max(smp - fg_ld, vec3(0.0));
			r.kind = dot(r.lo, vec3(1.0)) > 0.0 ? fg_kind : 0u;
			r.xs = fg_xs;
			r.ns = fg_ns;
			r.M = 1.0;
			r.W = r.kind != 0u ? M_PI / max(dot(n, fg_dir0), 1e-4) : 0.0;
			if (r.kind == 1u) {
				fg_dir0 = normalize(fg_xs - world_pos); // as the passes measure it (the same direction up to rounding)
				r.W = M_PI / max(dot(n, fg_dir0), 1e-4);
			}
			r.xr = world_pos;
			r.lin = lin_depth;
			r.nr = n;
			fg_store(tp, r);
			imageStore(fg_em, tp, vec4(fg_ld, lin_depth));
			return;
		}
		imageStore(out_radiance, tp, vec4(smp, lin_depth));
		if (!spec && (params.rough_skip & 0x1000000u) != 0u) {
			// rt_diff_rt fg_acc (debug): the raw term's running mean (rgb) and count (a) in the estimator's float slot.
			vec4 o = imageLoad(ref_accum, tp);
			float c = o.a + 1.0;
			imageStore(ref_accum, tp, vec4(o.rgb + (smp - o.rgb) / c, c));
		} else {
			imageStore(ref_accum, tp, vec4(first_t / float(spp), 0.0, 0.0, 0.0));
		}
		return;
	}
	const uint dbg = (uint(params.step_size) >> 25u) & 3u; // rt_ref_debug: 1 = constant 0.5, 2 = 0 / 1 on alternate frames (the mean must read 0.5)
	if (dbg == 1u) {
		smp = vec3(0.5);
	} else if (dbg == 2u) {
		smp = vec3(float(params.frame_index & 1u));
	} else if (dbg == 3u) {
		smp = vec3(float(params.frame_index) * 1e-3); // the frame count / 1000 (no mean: written directly below)
	}
	vec3 mean = smp;
	float cnt = 1.0;
	if (params.frame_index > 0u && dbg != 3u) {
		vec4 old = imageLoad(ref_accum, p);
		// Per-pixel sample count (frames this pixel was not sky); rt_ref_pixel_count 0: the frame count, as before.
		float n_old = (params.rough_skip & 0x10000000u) != 0u ? float(params.frame_index) : old.a;
		mean = old.rgb + (smp - old.rgb) / (n_old + 1.0);
		cnt = n_old + 1.0;
	}
	imageStore(ref_accum, p, vec4(mean, cnt));
	imageStore(out_radiance, p, vec4(mean, exact ? 2.0 : 1.0)); // alpha 2: the BRDF is in it (rt_ref_exact)
}
#endif // REF_PT

#ifdef SP_ANY
// ---- M0 arm S: screen probes (gx_mode 2; design 2026-12-24-m0-gather-design.md sections 2.2 and 3) ----
// One probe per 16x16 pixel tile, placed on the nearest of a jittered 4x4 sub-grid of the tile's pixels. R x R rays per
// probe (R = step_size: 8 at gx_rays_level 0, 4 at 1), one thread each; an 8x8 group holds (8 / R)^2 probes. The dispatch
// covers the radiance atlas: probe (i, j) owns atlas texels [i R, i R + R) x [j R, j R + R).
// Directions: stratified over an equal-area (Shirley-Chiu concentric) hemisphere around the probe normal, jittered per ray
// and frame, the tangent frame rotated per probe and frame. Equal area (not cosine-warped, revision 2.4) keeps the SH
// projection's pdf constant (no 1 / cos weights at grazing directions).
// push constants: size = internal size, trace_size = the resolve's texture (div 2), step_size = R, pad0 = probe grid
// width | height << 16, max_roughness = ray length, rough_skip = the gx bits.
#define SP_TILE 16

shared float sp_cand_depth[64];
shared vec4 sp_rad[64]; // SP_INTEGRATE: radiance (rgb), weight (a: 1 = a traced ray, 0 = empty)
shared vec3 sp_dir[64];

uint sp_hash(uint x) {
	x ^= x >> 16u;
	x *= 0x7feb352du;
	x ^= x >> 15u;
	x *= 0x846ca68bu;
	x ^= x >> 16u;
	return x;
}

float sp_rand(uint p_seed) {
	return float(sp_hash(p_seed) >> 8u) * (1.0 / 16777216.0);
}

ivec2 sp_grid() {
	return ivec2(int(params.pad0 & 0xFFFFu), int(params.pad0 >> 16u));
}

void sp_tangent(vec3 n, uint p_probe, out vec3 tx, out vec3 ty) {
	vec3 a = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(n, a);
	float rot = 2.0 * M_PI * sp_rand(p_probe * 0x9e3779b9u + params.frame_index * 0x632be5abu + 0x51u);
	float c = cos(rot);
	float s = sin(rot);
	tx = a * c + b * s;
	ty = cross(n, tx);
}

// The ray of cell p_cell (0..R-1)^2 of probe p_probe, in the probe's tangent space (z = normal).
vec3 sp_dir_tangent(uint p_probe, ivec2 p_cell, int p_r) {
	uint seed = p_probe * 0x85ebca6bu + uint(p_cell.x + p_cell.y * p_r) * 0xc2b2ae35u + params.frame_index * 0x27d4eb2du;
	vec2 u = (vec2(p_cell) + vec2(sp_rand(seed), sp_rand(seed ^ 0x68e31da4u))) / float(p_r);
	// Concentric disk (Shirley-Chiu), then equal-area hemisphere: z = 1 - r^2.
	vec2 a = u * 2.0 - 1.0;
	float r;
	float phi;
	if (a.x == 0.0 && a.y == 0.0) {
		r = 0.0;
		phi = 0.0;
	} else if (abs(a.x) > abs(a.y)) {
		r = a.x;
		phi = (M_PI / 4.0) * (a.y / a.x);
	} else {
		r = a.y;
		phi = (M_PI / 2.0) - (M_PI / 4.0) * (a.x / a.y);
	}
	float r2 = r * r;
	float s = abs(r) * sqrt(max(0.0, 2.0 - r2));
	float sg = r < 0.0 ? -1.0 : 1.0;
	return vec3(sg * s * cos(phi), sg * s * sin(phi), 1.0 - r2);
}

void sp_sh9(vec3 d, out float y[9]) {
	y[0] = 0.282095;
	y[1] = 0.488603 * d.y;
	y[2] = 0.488603 * d.z;
	y[3] = 0.488603 * d.x;
	y[4] = 1.092548 * d.x * d.y;
	y[5] = 1.092548 * d.y * d.z;
	y[6] = 0.315392 * (3.0 * d.z * d.z - 1.0);
	y[7] = 1.092548 * d.x * d.z;
	y[8] = 0.546274 * (d.x * d.x - d.y * d.y);
}

// Irradiance / pi at normal n from probe p_probe's SH (Ramamoorthi-Hanrahan cosine lobe: pi, 2 pi / 3, pi / 4).
vec3 sp_eval(uint p_probe, vec3 n) {
	float y[9];
	sp_sh9(n, y);
	const float band[9] = float[](1.0, 2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 0.25, 0.25, 0.25, 0.25, 0.25);
	vec3 e = vec3(0.0);
	uint base = p_probe * SP_STRIDE + 2u;
	for (int i = 0; i < 9; i++) {
		e += sp_probes.data[base + uint(i)].rgb * (band[i] * y[i]);
	}
	return max(e, vec3(0.0));
}

void sp_main() {
	const int R = max(params.step_size, 1);
	const ivec2 grid = sp_grid();
	const ivec2 gid = ivec2(gl_GlobalInvocationID.xy);
#ifdef SP_RESOLVE
	// Per trace texel (half resolution, jittered as arm P): the 4 nearest probes, bilinear in tile space x plane weight x
	// normal weight, each evaluated at the pixel's own normal; no support: the probe nearest in depth, then the DDGI volume.
	if (any(greaterThanEqual(gid, params.trace_size))) {
		return;
	}
	ivec2 p = min(gid * int(params.trace_div) + trace_jitter(), params.size - 1);
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	if (depth <= 0.0) {
		imageStore(out_radiance, gid, vec4(0.0, 0.0, 0.0, -1.0));
		return;
	}
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec3 n = normalize(mat3(frame.cam_to_world) * normal_roughness_at(p).xyz);
	vec2 f = (vec2(p) + 0.5) / float(SP_TILE) - 0.5;
	ivec2 b = ivec2(floor(f));
	vec2 w = f - vec2(b);
	vec3 acc = vec3(0.0);
	float wsum = 0.0;
	float best_dz = 1e9;
	int best = -1;
	float plane_tol = 0.03 * lin_depth + 0.02;
	for (int k = 0; k < 4; k++) {
		ivec2 o = ivec2(k & 1, k >> 1);
		ivec2 q = clamp(b + o, ivec2(0), grid - 1);
		uint pi = uint(q.x + q.y * grid.x);
		vec4 rec0 = sp_probes.data[pi * SP_STRIDE];
		vec4 rec1 = sp_probes.data[pi * SP_STRIDE + 1u];
		if (rec1.w < 0.5) {
			continue;
		}
		float dz = abs(rec0.w - lin_depth) / max(lin_depth, 1e-3);
		if (dz < best_dz) {
			best_dz = dz;
			best = int(pi);
		}
		float wb = (o.x == 0 ? 1.0 - w.x : w.x) * (o.y == 0 ? 1.0 - w.y : w.y) + 1e-3;
		float wp = exp(-abs(dot(n, rec0.xyz - world_pos)) / plane_tol);
		float wn = pow(max(dot(n, rec1.xyz), 0.0), 4.0);
		float ww = wb * wp * wn;
		if (ww <= 1e-4) {
			continue;
		}
		acc += sp_eval(pi, n) * ww;
		wsum += ww;
	}
	vec3 res;
	if (wsum > 1e-3) {
		res = acc / wsum;
	} else if (best >= 0 && best_dz < 0.1) {
		res = sp_eval(uint(best), n);
	} else {
		vec3 v = normalize(frame.cam_to_world[3].xyz - world_pos);
		res = frame.misc.w > 0.5 ? ddgi_sample_irradiance(world_pos, n, v).rgb * DDGI_VIEW_SCALE(ddgi) : vec3(0.0);
	}
	imageStore(out_radiance, gid, vec4(res, lin_depth));
#else
	// SP_TRACE / SP_INTEGRATE: one thread per atlas texel.
	const ivec2 probe = gid / R;
	const ivec2 cell = gid - probe * R;
	const int l = cell.x + cell.y * R;
	const ivec2 lslot = ivec2(gl_LocalInvocationID.xy) / R;
	const int slot = lslot.x + lslot.y * (8 / R); // this probe's place in the group (shared arrays: 64 / (R R) probes)
	const int sbase = slot * R * R;
	const bool in_grid = all(lessThan(probe, grid));
	const uint pi = uint(probe.x + probe.y * grid.x);
#ifdef SP_TRACE
	// Placement: the first 16 threads of each probe read the jittered 4x4 sub-grid of its tile.
	const uint pj = sp_hash(pi * 0x9e3779b9u + params.frame_index * 0x2545f491u);
	const ivec2 jit = ivec2(int(pj & 3u), int((pj >> 2u) & 3u));
	if (l < 16) {
		ivec2 cp = probe * SP_TILE + ivec2(l & 3, l >> 2) * 4 + jit;
		float d = 0.0;
		if (in_grid && all(lessThan(cp, params.size))) {
			d = texelFetch(source_depth, cp, 0).r;
		}
		sp_cand_depth[slot * 16 + l] = d;
	}
	barrier();
	if (!in_grid) {
		return;
	}
	float best_d = 0.0;
	int best_l = -1;
	for (int i = 0; i < 16; i++) {
		float d = sp_cand_depth[slot * 16 + i];
		if (d > best_d) { // reverse-Z: the largest depth is the nearest; 0 = sky or outside the screen
			best_d = d;
			best_l = i;
		}
	}
	if (best_l < 0) {
		imageStore(out_radiance, gid, vec4(0.0, 0.0, 0.0, -1.0));
		if (l == 0) {
			sp_probes.data[pi * SP_STRIDE + 1u] = vec4(0.0);
		}
		return;
	}
	ivec2 pp = probe * SP_TILE + ivec2(best_l & 3, best_l >> 2) * 4 + jit;
	vec2 uv = (vec2(pp) + 0.5) / vec2(params.size);
	vec3 view_pos = view_from_depth(uv, best_d);
	float lin_depth = -view_pos.z;
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec4 nr = normal_roughness_at(pp);
	vec3 n = normalize(mat3(frame.cam_to_world) * nr.xyz);
	if (l == 0) {
		sp_probes.data[pi * SP_STRIDE] = vec4(world_pos, lin_depth);
		sp_probes.data[pi * SP_STRIDE + 1u] = vec4(n, 1.0);
	}
	vec3 tx;
	vec3 ty;
	sp_tangent(n, pi, tx, ty);
	vec3 dt = sp_dir_tangent(pi, cell, R);
	vec3 dir = normalize(tx * dt.x + ty * dt.y + n * dt.z);
	float tmax = params.max_roughness;
	vec3 origin = world_pos + n * (frame.misc.y * (1.0 + 0.02 * lin_depth));
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsNoneEXT, 0x01, origin, 0.0005, dir, tmax);
	TRACE_QUERY(rq);
	vec3 radiance;
	float hit_len = tmax;
	bool hit_cached = false;
	uint shadow_rays = 0u;
	const bool missed = rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
	if (missed) {
		const vec3 ray_end = origin + dir * tmax;
		if ((params.rough_skip & GX_LONG) != 0u) {
			radiance = frame.misc.w > 0.5 && ddgi_in_bounds(ray_end) ? ddgi_sample_irradiance(ray_end, dir, -dir).rgb * DDGI_VIEW_SCALE(ddgi) : sky_radiance(dir, frame.sky.z);
		} else {
			radiance = frame.misc.w > 0.5 ? ddgi_sample_irradiance(ray_end, dir, -dir).rgb * DDGI_VIEW_SCALE(ddgi) : sky_radiance(dir, frame.sky.z);
		}
	} else {
		float t = rayQueryGetIntersectionTEXT(rq, true);
		hit_len = t;
		uint inst = uint(rayQueryGetIntersectionInstanceIdEXT(rq, true));
		uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
		// The atlas texel seeds the hit's random choices (distinct per ray; the probe pixel is shared by R x R rays).
		radiance = realism_shade_hit(origin, dir, t, inst, prim, gid, nr.w, hit_cached, shadow_rays);
	}
	if ((params.rough_skip & GX_COUNT) != 0u) {
		gx_count(0u, 1u);
		gx_count(1u, shadow_rays);
		gx_count(2u, hit_cached ? 1u : 0u);
		gx_count(3u, missed ? 1u : 0u);
	}
	imageStore(out_radiance, gid, vec4(radiance, hit_len));
#else // SP_INTEGRATE
	// The probe's rays projected to L2 SH: c_i = (2 pi / N) sum L_k Y_i(w_k) (uniform hemisphere pdf 1 / (2 pi)).
	vec4 rec1 = in_grid ? sp_probes.data[pi * SP_STRIDE + 1u] : vec4(0.0);
	vec4 s = in_grid ? texelFetch(sampler2D(sp_atlas_in, linear_sampler), gid, 0) : vec4(0.0, 0.0, 0.0, -1.0);
	vec3 d = vec3(0.0, 0.0, 1.0);
	if (rec1.w > 0.5) {
		vec3 tx;
		vec3 ty;
		sp_tangent(rec1.xyz, pi, tx, ty);
		vec3 dt = sp_dir_tangent(pi, cell, R);
		d = normalize(tx * dt.x + ty * dt.y + rec1.xyz * dt.z);
	}
	sp_rad[sbase + l] = vec4(s.rgb, (rec1.w > 0.5 && s.a >= 0.0) ? 1.0 : 0.0);
	sp_dir[sbase + l] = d;
	barrier();
	if (!in_grid || l >= 9 || rec1.w < 0.5) {
		return;
	}
	vec3 c = vec3(0.0);
	float wsum = 0.0;
	for (int k = 0; k < R * R; k++) {
		vec4 r = sp_rad[sbase + k];
		float y[9];
		sp_sh9(sp_dir[sbase + k], y);
		c += r.rgb * (r.a * y[l]);
		wsum += r.a;
	}
	c *= wsum > 0.0 ? 2.0 * M_PI / wsum : 0.0;
	sp_probes.data[pi * SP_STRIDE + 2u + uint(l)] = vec4(c, 0.0);
#endif
#endif
}
#endif // SP_ANY
#endif // MODE_TRACE

void main() {
#ifdef REF_PT
	ref_main();
	return;
#endif
#ifdef SP_ANY
	sp_main();
	return;
#endif
#ifdef WC_SCREEN
	if ((params.trace_div & (1u << 11u)) != 0u) {
		lg_refresh(); // lg_mode: the light grid's queued cells (a dispatch of this pass before the screen pass)
		return;
	}
#endif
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
		const bool em_sep = (ddgi.wc_a.x & WC_FLAG_EM_PX_SEP) != 0u;
		if ((ddgi.wc_a.x & WC_FLAG_RES_OFF) != 0u) {
			vol = vec3(0.0); // wc_screen_res_off (test): no cache / volume light from this pass
		}
		if (range_w <= 0.0) {
			imageStore(out_radiance, tp, vec4(vol * DDGI_VIEW_SCALE(ddgi), lin_depth));
			if (em_sep) {
				imageStore(em_px_out, tp, vec4(0.0));
			}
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
		float cw = clamp(e.a * 2.0, 0.0, 1.0) * range_w;
		vec3 res = (ddgi.wc_a.x & WC_FLAG_RES_OFF) != 0u ? vec3(0.0) : mix(vol, cache, cw);
		vec3 em_raw = vec3(0.0);
		if ((ddgi.wc_a.x & WC_FLAG_EM_PIXEL) != 0u && cw > 0.0) {
			// em_pixel: the cells hold the rest; the emitters' direct part per pixel where they are used (the volume
			// beyond keeps its own, which contains it).
			em_raw = em_px_direct(world_pos, n, max(0.01, 0.002 * lin_depth), uint(p.x) * 0x9e3779b9u ^ uint(p.y) * 0x85ebca6bu ^ (ddgi.wc_a.z * 0xc2b2ae35u));
			if ((ddgi.wc_a.x & WC_FLAG_EM_PX_MUTE) != 0u) {
				em_raw = vec3(0.0); // test: computed (the light grid keeps learning), not used
			}
			if (!em_sep) {
				res += cw * em_raw;
			}
		}
		if (em_sep) {
			imageStore(em_px_out, tp, vec4(cw * em_raw * DDGI_VIEW_SCALE(ddgi), lin_depth)); // a: the filter's depth test
		}
		res *= DDGI_VIEW_SCALE(ddgi);
		if ((ddgi.wc_a.x & WC_FLAG_EM_PX_ACC) != 0u && all(lessThan(tp, imageSize(em_px_acc_a)))) {
			imageStore(em_px_acc_a, tp, imageLoad(em_px_acc_a, tp) + vec4(em_raw * DDGI_VIEW_SCALE(ddgi), 1.0));
			imageStore(em_px_acc_b, tp, imageLoad(em_px_acc_b, tp) + vec4(res, em_px_near));
			const float el = dot(em_raw * DDGI_VIEW_SCALE(ddgi), vec3(0.2126, 0.7152, 0.0722));
			imageStore(em_px_acc_c, tp, imageLoad(em_px_acc_c, tp) + vec4(el, el * el, cw * el, 1.0)); // z: what em_px_out carries (x cw)
		}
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
#ifdef GATHER
	// gx arms: the PCG hash too. With long rays the IGN pair's correlation shows as diagonal streaks of sunlit-patch hits
	// across walls and floors that the temporal and a-trous passes keep (m0b1 smoke test, hall, 2026-12-24).
	if ((params.rough_skip & GX_ON) != 0u) {
#else
	if ((params.rough_skip & RT_REFL_HASH_NOISE) != 0u) {
#endif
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
	bool hit_cached = false;
	uint shadow_rays = 0u;
	const bool missed = rayQueryGetIntersectionTypeEXT(rq, true) == gl_RayQueryCommittedIntersectionNoneEXT;
	if (missed) {
#ifdef GATHER
		// Far field from the world cache: the volume's irradiance at the ray's end, facing along the ray, is the
		// (cosine-blurred) radiance arriving from beyond it. gx_ray_length > 0 (GX_LONG): a long ray that leaves the
		// volume reads the sky in its direction instead, as reflections do.
		const vec3 ray_end = origin + dir * tmax;
		if ((params.rough_skip & GX_LONG) != 0u) {
			radiance = frame.misc.w > 0.5 && ddgi_in_bounds(ray_end) ? ddgi_sample_irradiance(ray_end, dir, -dir).rgb * DDGI_VIEW_SCALE(ddgi) : sky_radiance(dir, frame.sky.z);
		} else {
			radiance = frame.misc.w > 0.5 ? ddgi_sample_irradiance(ray_end, dir, -dir).rgb * DDGI_VIEW_SCALE(ddgi) : sky_radiance(dir, frame.sky.z);
		}
#else
		radiance = sky_radiance(dir, nr.w * frame.sky.z);
#endif
	} else {
		float t = rayQueryGetIntersectionTEXT(rq, true);
		hit_len = t;
		uint inst = uint(rayQueryGetIntersectionInstanceIdEXT(rq, true));
		uint prim = uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, true));
		radiance = realism_shade_hit(origin, dir, t, inst, prim, p, nr.w, hit_cached, shadow_rays);
	}
#ifdef GATHER
	if ((params.rough_skip & GX_COUNT) != 0u) {
		gx_count(0u, 1u);
		gx_count(1u, shadow_rays);
		gx_count(2u, hit_cached ? 1u : 0u);
		gx_count(3u, missed ? 1u : 0u);
	}
#endif
	imageStore(out_radiance, tp, vec4(radiance, lin_depth));
#ifndef GATHER
	imageStore(out_hit_dist, tp, vec4(hit_len));
#endif
#endif // MODE_TRACE

#ifdef MODE_TEMPORAL
#ifdef EM_PX
	{
		// em_px_filter: the pixel term's history. Surface reprojection (the term is diffuse), the history kept where its
		// stored depth matches; no neighbourhood min / max clamp (it would trim the lamp light again, as TAA did); a lasting
		// change is found by a short running mean (alpha 1/4, each sample limited to the long mean + 2 sigma inside the test)
		// against the long mean, and restarts the history at 4 frames. Length cap em_px_hist_cap (params.step_size).
		// Trace resolution below full: the trace texels around this pixel (at their jittered positions), weighted
		// bilinearly and by depth (no lamp light across depth edges).
		const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
		if (sky) {
			imageStore(history_out, p, vec4(0.0));
			imageStore(em_mom_out, p, vec4(0.0));
			return;
		}
		vec3 cur = vec3(0.0);
		{
			const int td = int(params.trace_div);
			const vec2 tq = (vec2(p - trace_jitter()) + 0.5) / float(td) - 0.5; // this pixel in trace texels
			const ivec2 t0 = ivec2(floor(tq));
			const vec2 f = tq - vec2(t0);
			float ws = 0.0;
			for (int j = 0; j <= 1; j++) {
				for (int i = 0; i <= 1; i++) {
					const ivec2 tc = clamp(t0 + ivec2(i, j), ivec2(0), params.trace_size - 1);
					const vec4 s = texelFetch(current_noisy, tc, 0);
					if (s.a <= 0.0) {
						continue;
					}
					float w = (i == 1 ? f.x : 1.0 - f.x) * (j == 1 ? f.y : 1.0 - f.y) + 1e-4;
					w *= exp(-abs(s.a - lin_depth) / (0.01 * lin_depth + 0.005));
					cur += s.rgb * w;
					ws += w;
				}
			}
			cur = ws > 1e-6 ? cur / ws : vec3(0.0);
		}
		const float lc = dot(cur, LW);
		const vec3 wp = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		const vec4 pcs = frame.prev_world_to_clip * vec4(wp, 1.0);
		const vec2 q = pcs.w > 0.0 ? (pcs.xy / pcs.w) * 0.5 + 0.5 : vec2(-1.0);
		const float hr = HIST_R;
		bool valid = false;
		vec4 hist = vec4(0.0), mom = vec4(0.0);
		if (pcs.w > 0.0 && all(greaterThanEqual(q, vec2(0.0))) && all(lessThanEqual(q, vec2(1.0)))) {
			// rt_gather_nojit: own-texel share wl (1; with rt_gather_nojit 2 it grows with the history's length, a quarter of
			// the cap -> the cap, so a young history (just uncovered, restarted) keeps the jittered bilinear sharing at qb =
			// the jittered reprojection, and a long one reads its own texel / the sharp fetch).
			float wl = 0.0;
			vec2 qb = q;
			if (GATHER_NOJIT) {
				wl = 1.0;
				if (GATHER_NOJIT_LEN) {
					const float capn = max(float(params.step_size), 1.0);
					const ivec2 n0 = clamp(ivec2(round(q * vec2(params.size) - 0.5)), ivec2(0), params.size - 1);
					wl = smoothstep(0.25 * capn, capn, texelFetch(em_mom_prev, n0, 0).z);
				}
				qb = q + (1.0 - wl) * frame.jit_delta.xy;
			}
			// Bilinear over the four history texels whose stored depth matches this point's previous depth.
			const vec2 hq = qb * vec2(params.size) - 0.5;
			const ivec2 h0 = ivec2(floor(hq));
			const vec2 hf = hq - vec2(h0);
			float ws = 0.0;
			for (int j = 0; j <= 1; j++) {
				for (int i = 0; i <= 1; i++) {
					const ivec2 hc = clamp(h0 + ivec2(i, j), ivec2(0), params.size - 1);
					const vec4 mq = texelFetch(em_mom_prev, hc, 0);
					if (mq.z <= 0.0 || abs(mq.w - pcs.w) > 0.03 * pcs.w + 0.01) {
						continue;
					}
					const float w = (i == 1 ? hf.x : 1.0 - hf.x) * (j == 1 ? hf.y : 1.0 - hf.y) + 1e-4;
					hist += texelFetch(history_prev, hc, 0) * w;
					mom += mq * w;
					ws += w;
				}
			}
			if (GATHER_NOJIT && wl > 0.0) { // rt_gather_nojit: own texel (history and moments) / sharp fetch, blended by wl
				vec4 hs;
				bool own;
				ivec2 nc;
				if (hist_sharp(history_prev, em_mom_prev, q, pcs.w, 0.03 * pcs.w + 0.01, hs, own, nc) && texelFetch(em_mom_prev, nc, 0).z > 0.0) {
					const vec4 mo = own ? texelFetch(em_mom_prev, nc, 0) : vec4(0.0);
					if (ws > 1e-3) {
						hist = mix(hist / ws, hs, wl);
						mom = own ? mix(mom / ws, mo, wl) : mom / ws;
						ws = 1.0;
					} else if (own && wl >= 1.0) {
						hist = hs;
						mom = mo;
						ws = 1.0;
					}
				}
			}
			if (ws > 1e-3) {
				hist /= ws;
				mom /= ws;
				hist.rgb *= hr;
				hist.a *= hr;
				mom.x *= hr;
				mom.y *= hr * hr;
				valid = true;
			}
		}
		const float cap = max(float(params.step_size), 1.0);
		float n = valid ? min(floor(mom.z + 0.5) + 1.0, cap) : 1.0;
		float m1 = mom.x, m2 = mom.y;
		float s_new = lc;
		if (valid) {
			const float sig_t = sqrt(max(m2 - m1 * m1, 0.0));
			// The limit keeps single outliers out of the test; its floor (half the mean, 1e-4) lets a rise from a
			// low-variance or black history through at once.
			s_new = mix(hist.a, min(lc, m1 + max(2.0 * sig_t, 0.5 * m1) + 1e-4), 0.25);
			const float thr = params.denoise_scale; // em_px_change (sigmas of the short mean, sigma / sqrt(7))
			if (thr > 0.0 && mom.z >= 8.0 && abs(s_new - m1) > thr * sig_t * 0.378 + 0.02 * m1 + 1e-5) {
				n = min(n, 4.0);
				s_new = lc;
			}
		}
		const float a = 1.0 / n;
		const vec3 col = valid ? mix(hist.rgb, cur, a) : cur;
		m1 = valid ? mix(m1, lc, a) : lc;
		m2 = valid ? mix(m2, lc * lc, a) : lc * lc;
		imageStore(history_out, p, vec4(col, s_new));
		imageStore(em_mom_out, p, vec4(m1, m2, n, lin_depth));
		if ((params.pad0 & 1u) != 0u && all(lessThan(p, imageSize(em_acc_h)))) {
			imageStore(em_acc_h, p, imageLoad(em_acc_h, p) + vec4(col, 1.0));
		}
		return;
	}
#endif
#ifndef GATHER
	if ((params.rough_skip & RT_SPEC_DN) != 0u) {
		// rt_spec_denoise: the temporal half of the specular denoiser (after SVGF, Schied et al. 2017, and ReBLUR's
		// hit-distance reprojection, Zhdan 2021, written from the papers).
		if (sky) {
			imageStore(history_out, p, vec4(0.0, 0.0, 0.0, -1.0));
			imageStore(moments_out, p, vec4(0.0));
			imageStore(short_out, p, vec4(0.0));
			return;
		}
		const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
		vec4 nr = normal_roughness_at(p);
		float rough = nr.w;
		ivec2 tc = clamp((p - trace_jitter()) / int(params.trace_div), ivec2(0), params.trace_size - 1);
		vec3 cur = texelFetch(current_noisy, tc, 0).rgb;
		if ((uint(frame.prev_cam.w) & 2u) != 0u) {
			// rt_spec_rough_view (test): (roughness, 1, 0) for the float capture's R / G.
			imageStore(history_out, p, vec4(rough, 1.0, 0.0, 0.0));
			imageStore(moments_out, p, vec4(0.0));
			imageStore(short_out, p, vec4(0.0));
			return;
		}
		if (((frame.gx_ext.z >> 24u) & 3u) == 3u) {
			// rt_spec_dn_debug 3 (diagnostic): the reference's accumulation (per texel, fp32 mean in moments.rgb, count in .a).
			vec4 ms = textureLod(moments_prev, uv, 0.0);
			ms.rgb *= HIST_R;
			float nn = max(ms.a, 0.0) + 1.0;
			vec3 mean = ms.rgb + (cur - ms.rgb) / nn;
			imageStore(history_out, p, vec4(mean, 0.0));
			imageStore(moments_out, p, vec4(mean, nn));
			imageStore(short_out, p, vec4(0.0));
			return;
		}
		// The current samples' spatial moments (3x3 trace texels at this depth): the variance while the history is short.
		vec3 s1 = vec3(0.0), s2 = vec3(0.0);
		float sc = 0.0;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				vec4 s = texelFetch(current_noisy, clamp(tc + ivec2(x, y), ivec2(0), params.trace_size - 1), 0);
				if (s.a > 0.0 && abs(s.a - lin_depth) < 0.02 * lin_depth + 0.01) {
					s1 += s.rgb;
					s2 += s.rgb * s.rgb;
					sc += 1.0;
				}
			}
		}
		vec3 mu = sc > 0.0 ? s1 / sc : cur;
		const bool lowvar = (uint(frame.ambient.w) & 2u) != 0u; // rt_spec_dn_lowvar
		float ws1 = 0.0, ws2 = 0.0, wsc = 0.0;
		if (lowvar) {
			for (int y = -2; y <= 2; y++) {
				for (int x = -2; x <= 2; x++) {
					vec4 s = texelFetch(current_noisy, clamp(tc + ivec2(x, y) * 2, ivec2(0), params.trace_size - 1), 0);
					if (s.a > 0.0 && abs(s.a - lin_depth) < 0.02 * lin_depth + 0.01) {
						float l = dot(s.rgb, vec3(0.2126, 0.7152, 0.0722));
						ws1 += l;
						ws2 += l * l;
						wsc += 1.0;
					}
				}
			}
		}
		vec3 sd = sc > 0.0 ? sqrt(max(s2 / sc - mu * mu, vec3(0.0))) : vec3(0.0);
		float lc = dot(cur, LW);
		// Reprojection: the surface's own motion (rough lobes), or the reflected image's (glossy: the point the reflection
		// shows appears hit_t behind the surface along the view ray, a planar-mirror approximation).
		vec3 wp = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		vec3 vdir = normalize(wp - frame.cam_to_world[3].xyz);
		float hit_t = texelFetch(hit_dist_t, tc, 0).r;
		float f_rough = smoothstep(0.15, 0.45, rough); // 0 = glossy (hit distance), 1 = rough (surface motion)
		vec4 pcs = frame.prev_world_to_clip * vec4(wp, 1.0);
		vec4 pcv = frame.prev_world_to_clip * vec4(wp + vdir * max(hit_t, 0.0), 1.0);
		vec2 puv_s = pcs.w > 0.0 ? (pcs.xy / pcs.w) * 0.5 + 0.5 : vec2(-1.0);
		vec2 puv_v = pcv.w > 0.0 ? (pcv.xy / pcv.w) * 0.5 + 0.5 : vec2(-1.0);
		float prev_lin = pcs.w; // the surface's distance in the previous frame
		vec4 hist = vec4(0.0), mom = vec4(0.0);
		float s_prev = 0.0;
		bool valid = false;
		vec2 puv = uv;
		vec4 hk[2], mk[2];
		float sk[2];
		bool vk[2];
		const float w_lobe = 1.0 - smoothstep(0.1, 0.6, rough); // narrow lobe 1 .. wide 0 (as the history blend)
		const bool lobe_mode = (uint(frame.ambient.w) & 8u) != 0u; // rt_spec_dn_nojit 2
		for (int k = 0; k < 2; k++) { // 0 surface, 1 virtual point
			vec2 q = k == 1 ? puv_v : puv_s;
			if ((uint(frame.ambient.w) & 1u) != 0u && length((q - uv) * vec2(params.size)) < 0.5) {
				q = uv; // rt_spec_dn_exact: same texel, no bilinear resampling of the history
			}
			const bool nojit = (uint(frame.ambient.w) & 4u) != 0u; // rt_spec_dn_nojit
			if (nojit && length((q - uv) * vec2(params.size)) < 0.01) {
				q = uv; // no motion: this texel's own history
			}
			// rt_spec_dn_nojit 3 (bit 64): the own-texel share also grows with the history's length (8 -> 32 frames), so a
			// short history (just uncovered, changed) keeps the jittered bilinear sharing and a long one reads its own texel.
			float wf = w_lobe;
			if ((uint(frame.ambient.w) & 64u) != 0u && all(greaterThanEqual(q, vec2(0.0))) && all(lessThanEqual(q, vec2(1.0)))) {
				wf = max(w_lobe, smoothstep(8.0, 32.0, textureLod(moments_prev, q, 0.0).z));
			}
			if (nojit && lobe_mode) {
				q += (1.0 - wf) * frame.jit_delta.xy; // wide lobes: the jittered reprojection's bilinear sharing
			}
			vk[k] = false;
			hk[k] = vec4(0.0);
			mk[k] = vec4(0.0);
			sk[k] = 0.0;
			if (pcs.w <= 0.0 || any(lessThan(q, vec2(0.0))) || any(greaterThan(q, vec2(1.0)))) {
				continue;
			}
			vec4 mq = textureLod(moments_prev, q, 0.0);
			// The history's surface must be this one: its stored depth near this point's previous depth (looser for the
			// virtual position, whose texel lies elsewhere on the surface).
			if (mq.z > 0.0 && mq.w > 0.0 && abs(mq.w - prev_lin) < (k == 1 ? 0.1 : 0.05) * prev_lin + 0.02) {
				const float hr = HIST_R;
				if (nojit && q != uv) {
					vec4 hb = textureLod(history_prev, q, 0.0);
					hb = vec4(hb.rgb * hr, hb.a >= 0.0 ? hb.a * hr * hr : hb.a);
					hk[k] = lobe_mode ? mix(hb, hist_cr(q), wf) : hist_cr(q);
				} else {
					hk[k] = textureLod(history_prev, q, 0.0);
					hk[k] = vec4(hk[k].rgb * hr, hk[k].a >= 0.0 ? hk[k].a * hr * hr : hk[k].a);
				}
				sk[k] = textureLod(short_prev, q, 0.0).x * hr;
				mk[k] = vec4(mq.x * hr, mq.y * hr * hr, mq.zw);
				vk[k] = hk[k].a >= 0.0;
			}
		}
		// Blend by lobe width (narrow lobes follow the reflected image, wide ones the surface); disagreeing histories are not
		// mixed (the favoured one is kept).
		float w_v = 1.0 - smoothstep(0.1, 0.6, rough);
		if (vk[0] && vk[1]) {
			float l0 = dot(hk[0].rgb, LW), l1 = dot(hk[1].rgb, LW);
			float sg = sqrt(max(mix(mk[0].y - mk[0].x * mk[0].x, mk[1].y - mk[1].x * mk[1].x, w_v), 0.0));
			if (abs(l0 - l1) > 2.0 * sg + 0.1 * max(l0, l1)) {
				w_v = w_v >= 0.5 ? 1.0 : 0.0;
			}
		} else {
			w_v = vk[1] ? 1.0 : 0.0;
		}
		if (frame.refl_ext.y < 0.0) { // rt_spec_dn_blend 0: the earlier choice (virtual first below roughness 0.5, else surface)
			w_v = (vk[1] && (f_rough < 0.5 || !vk[0])) ? 1.0 : 0.0;
		}
		valid = vk[0] || vk[1];
		if (valid) {
			hist = mix(hk[0], hk[1], w_v);
			mom = mix(mk[0], mk[1], w_v);
			s_prev = mix(sk[0], sk[1], w_v);
			puv = mix(puv_s, puv_v, w_v);
		}
		// Area change test (rt_spec_dn_area): the previous frame's short and long means over 5x5 texels (stride 2) around
		// the surface's reprojected point, against the sigma of that average.
		bool area_fired = false;
		if (valid && (frame.gx_ext.z >> 26u) != 0u && pcs.w > 0.0 && uintBitsToFloat(frame.gx_ext.w) < -1.5) {
			vec2 px = 1.0 / vec2(params.size);
			float sa = 0.0, la = 0.0, va = 0.0, ca = 0.0;
			for (int y = -2; y <= 2; y++) {
				for (int x = -2; x <= 2; x++) {
					vec2 q = puv_s + vec2(x, y) * 2.0 * px;
					vec4 mq = textureLod(moments_prev, q, 0.0);
					if (mq.z >= 8.0 && abs(mq.w - prev_lin) < 0.05 * prev_lin + 0.02) {
						const float hr = HIST_R;
						sa += textureLod(short_prev, q, 0.0).x * hr;
						la += mq.x * hr;
						va += max(mq.y - mq.x * mq.x, 0.0) * hr * hr;
						ca += 1.0;
					}
				}
			}
			if (ca >= 9.0) {
				float thr_a = float((frame.gx_ext.z >> 26u) & 0x3Fu) * 0.25;
				float sig_a = sqrt(va / ca) / sqrt(ca) * 0.378;
				area_fired = abs(sa - la) / ca > thr_a * sig_a + 0.02 * la / ca + 1e-5;
			}
		}
		// History length: up to a cap that grows with roughness and shrinks with motion (glossy reflections move with the
		// view, so their history goes stale faster); reset on disocclusion.
		float hmax = float(frame.gx_ext.z & 0xFFu);
		float hmin = float((frame.gx_ext.z >> 8u) & 0xFFu);
		float clip_k = uintBitsToFloat(frame.gx_ext.w);
		float mpx = length((puv - uv) * vec2(params.size));
		float rf = smoothstep(0.05, 0.4, rough);
		float cap = max(1.0, mix(hmin, hmax, rf) / (1.0 + mpx * mix(0.5, 0.02, rf)));
		// rt_spec_parallax (frame.refl_ext.y with rt_spec_denoise; 0 = off): no longer than k x the lobe's angular width /
		// the view direction's change at this point per frame (the glare of a directional lobe moves with the camera).
		if (frame.refl_ext.y > 0.0 && valid) {
			{
				vec3 cprev = frame.prev_cam.xyz;
				vec3 v_now = normalize(frame.cam_to_world[3].xyz - wp);
				vec3 v_prev = normalize(cprev - wp);
				float dth = distance(cprev, frame.cam_to_world[3].xyz) < 1e-4 ? 0.0 : length(cross(v_now, v_prev));
				float lobe = max(rough * rough, 0.01) * mix(0.3, 1.0, clamp(dot(normalize(mat3(frame.cam_to_world) * nr.xyz), v_now), 0.0, 1.0));
				cap = min(cap, max(1.0, frame.refl_ext.y * lobe / max(dth, 1e-6)));
			}
		}
		float n = valid ? min(mom.z + 1.0, cap) : 1.0;
		if (area_fired) {
			n = 1.0; // a wide lighting change: restart (the history fix fills the first frames spatially)
		}
		vec3 h = hist.rgb;
		float m1 = mom.x, m2 = mom.y;
		bool fired = false, clamped = false;
		float s_new = lc;
		if (valid) {
			float var_t = max(m2 - m1 * m1, 0.0);
			float sig_t = sqrt(var_t);
			// Change test (real lighting changes, which the long history's own sigma cannot see): a short running mean
			// (alpha 1/4) of the samples, each first limited to the long mean + 2 sigma (inside the test only; the signal
			// keeps every sample), against the long mean. A lone bright sample moves it by at most sigma / 2, a lasting
			// change past the threshold (rt_spec_dn_change sigmas of the short mean, sigma / sqrt(7)) within a few frames;
			// then the history restarts at 4 frames. Needs a settled history (n >= 8) to judge.
			float thr = float((frame.gx_ext.z >> 26u) & 0x3Fu) * 0.25;
			s_new = mix(s_prev, min(lc, m1 + 2.0 * sig_t), 0.25);
			if (thr > 0.0 && mom.z >= 8.0 && abs(s_new - m1) > thr * sig_t * 0.378 + 1e-4 * m1) {
				fired = true;
				n = min(n, 4.0);
				s_new = lc;
			}
			// rt_spec_clip_k >= 0 (default -1 = off): the old history clamp, mean +- k sigma (it adds energy where
			// clamp events follow bright samples: dn1's band along the back wall).
			if (clip_k >= 0.0) {
				vec3 sig = mom.z >= 4.0 ? max(sd, vec3(sig_t)) : sd;
				vec3 hc = clamp(h, mu - clip_k * sig, mu + clip_k * sig);
				if (any(notEqual(hc, h))) {
					clamped = true;
					n = min(n, 8.0);
					h = hc;
				}
			}
		}
		float a = 1.0 / n;
		// History fix: under 4 frames, the current sample is mixed toward its 3x3 neighbourhood mean (n / 4 own weight):
		// a disoccluded pixel otherwise shows one raw sample (dots along edges).
		vec3 cur_f = n < 4.0 ? mix(mu, cur, n * 0.25) : cur;
		vec3 col = valid ? mix(h, cur_f, a) : cur_f;
		m1 = valid ? mix(m1, lc, a) : lc;
		m2 = valid ? mix(m2, lc * lc, a) : lc * lc;
		float ls = dot(sd, LW);
		float var = n >= 4.0 ? max(m2 - m1 * m1, 0.0) : ls * ls;
		if (lowvar && wsc > 1.0) {
			// rt_spec_dn_lowvar: count-weighted pool of the temporal (n samples) and wide spatial (wsc samples) variances.
			float var_t = (valid && n >= 2.0) ? max(m2 - m1 * m1, 0.0) : 0.0;
			float mws = ws1 / wsc;
			float var_s = max(ws2 / wsc - mws * mws, 0.0) * wsc / (wsc - 1.0);
			float nt = (valid && n >= 2.0) ? n : 0.0;
			var = (nt * var_t + wsc * var_s) / (nt + wsc);
		}
		uint dbg = (frame.gx_ext.z >> 24u) & 3u;
		if (dbg == 1u) {
			col = vec3(n / max(hmax, 1.0));
		} else if (dbg == 2u) {
			col = vec3(fired ? 1.0 : 0.0, area_fired ? 1.0 : (clamped ? 0.5 : 0.0), valid ? 0.0 : 1.0); // green: area test (0.5: clamp); blue: no history
		}
		imageStore(history_out, p, vec4(col, dbg != 0u ? 0.0 : min(var / n, 60000.0))); // the variance of the history's mean
		imageStore(moments_out, p, vec4(m1, m2, n, lin_depth));
		imageStore(short_out, p, vec4(s_new, 0.0, 0.0, 0.0));
		return;
	}
#endif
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
#if defined(GATHER) && !defined(EM_PX)
	const bool fast_on = (params.rough_skip & GATHER_FAST) != 0u;
	vec3 hf = cur, f_lo = cur, f_hi = cur;
	if (fast_on && pc.w > 0.0) {
		const vec2 fuv = (pc.xy / pc.w) * 0.5 + 0.5;
		if (all(greaterThanEqual(fuv, vec2(0.0))) && all(lessThanEqual(fuv, vec2(1.0)))) {
			const float fpl = pc.w, ftol = 0.05 * pc.w + 0.02;
			const float fa = 1.0 / float(max((params.rough_skip >> 12u) & 15u, 1u));
			const uint fki = (params.rough_skip >> 16u) & 3u;
			const float fk = fki == 0u ? 0.0 : (fki == 1u ? 0.5 : (fki == 2u ? 1.0 : 2.0));
			const ivec2 c0 = clamp(ivec2(floor(fuv * vec2(params.size))), ivec2(0), params.size - 1);
			vec3 s1 = vec3(0.0), s2 = vec3(0.0), lo = vec3(1e30), hi = vec3(-1e30);
			float fn = 0.0;
			for (int j = -1; j <= 1; j++) {
				for (int i = -1; i <= 1; i++) {
					const vec4 f = texelFetch(fast_prev, clamp(c0 + ivec2(i, j), ivec2(0), params.size - 1), 0);
					if (f.a > 0.0 && abs(f.a - fpl) < ftol) {
						s1 += f.rgb;
						s2 += f.rgb * f.rgb;
						lo = min(lo, f.rgb);
						hi = max(hi, f.rgb);
						fn += 1.0;
					}
				}
			}
			const vec4 fo = texelFetch(fast_prev, c0, 0);
			if (fo.a > 0.0 && abs(fo.a - fpl) < ftol) {
				hf = mix(fo.rgb, cur, fa);
			}
			if (fn > 0.0) {
				const vec3 mu = s1 / fn;
				const vec3 sd = sqrt(max(s2 / fn - mu * mu, vec3(0.0)));
				f_lo = max(min(lo, hf) - fk * sd, vec3(0.0));
				f_hi = max(hi, hf) + fk * sd;
			} else {
				f_lo = hf;
				f_hi = hf;
			}
		}
	}
	if (fast_on) {
		imageStore(fast_out, p, vec4(hf, lin_depth));
	}
#endif
	if (pc.w > 0.0) {
		vec2 puv = (pc.xy / pc.w) * 0.5 + 0.5;
		if (all(greaterThanEqual(puv, vec2(0.0))) && all(lessThanEqual(puv, vec2(1.0)))) {
			vec4 hist = textureLod(history_prev, puv, 0.0);
			float prev_lin = pc.w; // view-space distance of this point in the previous frame
#ifdef GATHER
			if (GATHER_NOJIT) { // rt_gather_nojit: own texel / sharp fetch instead of the bilinear resample
				vec4 hs;
				bool own;
				ivec2 nc;
				if (hist_sharp(history_prev, history_prev, puv, prev_lin, 0.05 * prev_lin + 0.02, hs, own, nc)) {
					hist = hs;
				}
			}
#endif
			hist.rgb *= HIST_R; // alpha: the linear depth
			if (hist.a > 0.0 && abs(hist.a - prev_lin) < 0.05 * prev_lin + 0.02) {
				// Mirrors move with the view: shorter history; rough lobes accumulate longer.
#ifdef GATHER
				float a = params.temporal_alpha;
#else
				float a = mix(0.5, params.temporal_alpha, clamp(nr.w / 0.3, 0.0, 1.0));
#endif
				vec3 h = clamp(hist.rgb, mn, mx);
#ifdef GATHER
				if ((params.rough_skip & GX_NOCLAMP) != 0u) {
					h = hist.rgb; // gx_clamp_p = 0
				}
#ifndef EM_PX
				else if (fast_on) {
					h = clamp(hist.rgb, f_lo, f_hi); // rt_diff_fasthist: the fast history's range
				}
#endif
#else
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
#ifdef EM_PX
	{
		// em_px_filter 2: one small edge-stopping step (3x3 taps at step_size) on the pixel term's history: the tangent
		// plane (depth), the normal and the luminance, whose tolerance follows the history's variance of the mean (more
		// blur while the history is short, little once it is long).
		const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
		const vec4 c = texelFetch(denoise_in, p, 0);
		if (sky) {
			imageStore(denoise_out, p, vec4(0.0));
			return;
		}
		const vec4 mc = texelFetch(em_mom_in, p, 0);
		const vec3 nc = normal_roughness_at(p).xyz;
		const float lcen = dot(c.rgb, LW);
		const float var_m = max(mc.y - mc.x * mc.x, 0.0) / max(mc.z, 1.0); // variance of the history's mean
		const float sig_l = 4.0 * sqrt(var_m) + 0.02 * lcen + 1e-5;
		vec3 acc = c.rgb;
		float ws = 1.0;
		const int st = max(params.step_size, 1);
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				if (x == 0 && y == 0) {
					continue;
				}
				const ivec2 q = p + ivec2(x, y) * st;
				if (any(lessThan(q, ivec2(0))) || any(greaterThanEqual(q, params.size))) {
					continue;
				}
				const float dq = texelFetch(source_depth, q, 0).r;
				if (dq <= 0.0) {
					continue;
				}
				const vec2 uq = (vec2(q) + 0.5) / vec2(params.size);
				const float lq = -view_from_depth(uq, dq).z;
				const float wz = exp(-abs(lq - lin_depth) / (0.01 * lin_depth * float(st) + 0.005));
				const float wn = pow(max(dot(nc, normal_roughness_at(q).xyz), 0.0), 32.0);
				const vec4 cq = texelFetch(denoise_in, q, 0);
				// em_px_dn_lum 0: no luminance term (a linear filter: no darkening of a skewed noisy signal)
				const float wl = (params.pad0 & 2u) != 0u ? 1.0 : exp(-abs(dot(cq.rgb, LW) - lcen) / sig_l);
				const float w = wz * wn * wl * ((x == 0 || y == 0) ? 0.5 : 0.25);
				acc += cq.rgb * w;
				ws += w;
			}
		}
		imageStore(denoise_out, p, vec4(acc / ws, c.a));
		if ((params.pad0 & 1u) != 0u && all(lessThan(p, imageSize(em_acc_f)))) { // em_px_acc, last step: the output's sum
			imageStore(em_acc_f, p, imageLoad(em_acc_f, p) + vec4(acc / ws, 1.0));
		}
		return;
	}
#endif
#ifndef GATHER
	if ((params.rough_skip & RT_SPEC_DN) != 0u) {
		// rt_spec_denoise: one a-trous step (3x3 taps at step_size), stopped by the tangent plane, normal, roughness and
		// luminance, the luminance's tolerance from the variance of the history's mean (blurred 3x3); alpha carries the
		// filtered variance between steps, the blend weight after the last.
		const vec3 LW = vec3(0.2126, 0.7152, 0.0722);
		bool last = params.pad0 == 1u;
		vec4 c = texelFetch(denoise_in, p, 0);
		if (sky || c.a < 0.0) {
			imageStore(denoise_out, p, vec4(0.0, 0.0, 0.0, last ? 0.0 : -1.0));
			return;
		}
		vec4 nr = normal_roughness_at(p);
		float wgt = blend_weight(nr.w);
		float radius_px = nr.w * 16.0 * params.denoise_scale;
		if (frame.refl_ext.z > 0.0) {
			// rt_refl_hit_radius > 0: no wider than the lobe's footprint (alpha x hit / (hit + depth) in pixels, x the gain):
			// a glossy surface reflecting something near keeps the reflection's detail.
			float hd = texelFetch(hit_dist_in, min(p / int(params.trace_div), params.trace_size - 1), 0).r;
			float fp = nr.w * nr.w * hd / (hd + lin_depth) / max(frame.refl_ext.w, 1e-6);
			radius_px = min(radius_px, max(1.0, frame.refl_ext.z * fp));
		}
		if ((uint(frame.ambient.w) & 16u) != 0u && frame.refl_ext.z > 0.0) {
			// rt_spec_dn_fpwide: the radius is k x the lobe's footprint at the hit distance (pixels), wider or narrower.
			float hd = texelFetch(hit_dist_in, min(p / int(params.trace_div), params.trace_size - 1), 0).r;
			float fp = nr.w * nr.w * hd / (hd + lin_depth) / max(frame.refl_ext.w, 1e-6);
			radius_px = clamp(frame.refl_ext.z * fp, 1.0, 64.0);
		}
		if ((uint(frame.prev_cam.w) & 2u) != 0u) {
			imageStore(denoise_out, p, vec4(c.rgb, last ? 2.0 : 0.0)); // rt_spec_rough_view: alpha 2, no split-sum factor
			return;
		}
		if (params.denoise_scale <= 0.0 || nr.w < 0.05 || float(params.step_size) > radius_px * 1.5) {
			imageStore(denoise_out, p, vec4(c.rgb, last ? wgt : c.a));
			return;
		}
		float vb = 0.0, vbw = 0.0;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				float va = texelFetch(denoise_in, clamp(p + ivec2(x, y), ivec2(0), params.size - 1), 0).a;
				if (va >= 0.0) {
					float k = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
					vb += va * k;
					vbw += k;
				}
			}
		}
		float sigma_l = float((frame.gx_ext.z >> 16u) & 0xFFu) * 0.25;
		float tol_l = sigma_l * sqrt(max(vb / max(vbw, 1.0), 0.0)) + 1e-4;
		float lp = dot(c.rgb, LW);
		if ((uint(frame.ambient.w) & 2u) != 0u) {
			// rt_spec_dn_lowvar: the edge-stop's centre luminance is 3x3-prefiltered (same surface taps only).
			float lsum = 0.0, lw = 0.0;
			for (int y = -1; y <= 1; y++) {
				for (int x = -1; x <= 1; x++) {
					ivec2 q = clamp(p + ivec2(x, y), ivec2(0), params.size - 1);
					vec4 s = texelFetch(denoise_in, q, 0);
					if (s.a >= 0.0 && texelFetch(source_depth, q, 0).r > 0.0) {
						float k = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
						lsum += dot(s.rgb, LW) * k;
						lw += k;
					}
				}
			}
			lp = lsum / max(lw, 1e-6);
		}
		vec3 wp = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		float plane_tol = 0.01 * lin_depth + 0.005;
		vec3 acc = c.rgb;
		float wsum = 1.0;
		float vacc = c.a;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				if (x == 0 && y == 0) {
					continue;
				}
				ivec2 q = clamp(p + ivec2(x, y) * params.step_size, ivec2(0), params.size - 1);
				vec4 s = texelFetch(denoise_in, q, 0);
				float dq = texelFetch(source_depth, q, 0).r;
				if (s.a < 0.0 || dq <= 0.0) {
					continue;
				}
				vec3 wq = (frame.cam_to_world * vec4(view_from_depth((vec2(q) + 0.5) / vec2(params.size), dq), 1.0)).xyz;
				vec4 nq = normal_roughness_at(q);
				float wz = exp(-abs(dot(nr.xyz, wq - wp)) / plane_tol);
				float wn = pow(max(dot(nr.xyz, nq.xyz), 0.0), 64.0);
				float wr = exp(-abs(nq.w - nr.w) * 20.0);
				float wl = exp(-abs(dot(s.rgb, LW) - lp) / tol_l);
				float ws = (x == 0 || y == 0) ? 0.5 : 0.25;
				float w = ws * wz * wn * wr * wl;
				acc += s.rgb * w;
				vacc += s.a * w * w;
				wsum += w;
			}
		}
		imageStore(denoise_out, p, vec4(acc / wsum, last ? wgt : vacc / (wsum * wsum)));
		return;
	}
#endif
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
