/**************************************************************************/
/*  realism_gi.h                                                          */
/**************************************************************************/
/*  Realism POC fork: ray-traced dynamic diffuse GI (DDGI probe volume)   */
/*  for Forward+ on ray queries.                                          */
/**************************************************************************/

#pragma once

#include "realism_rt.h"
#include "servers/rendering/renderer_rd/shaders/effects/realism_gi.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/realism_rt_ao.glsl.gen.h"
#include "servers/rendering/renderer_rd/shaders/effects/realism_rt_reflections.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"

#define RB_SCOPE_REALISM_RTR SNAME("realism_rtr")
#define RB_SCOPE_REALISM_RTG SNAME("realism_rtg")
#define RB_SCOPE_REALISM_RTAO SNAME("realism_rtao")

namespace RendererRD {

// A DDGI irradiance volume (Majercik et al. 2019/2021) traced through RealismRT's TLAS. Probes on a
// regular grid shoot rays every frame; hits are shaded with an albedo estimate, the sun (RT shadow
// ray), the sky and last frame's volume (multi-bounce). The Forward+ scene shader samples the volume
// as ambient light for every instance without a lightmap (feature rt_gi).
class RealismGI {
public:
	struct ParamsUBO { // std140; mirrors DDGIParamsData (realism_ddgi_data_inc.glsl).
		float grid_origin[4];
		float grid_spacing[4];
		int32_t grid_counts[4];
		int32_t atlas[4];
		float atlas_inv_size[4];
		float bias[4];
		float ray_rotation[16];
		float cam_to_world[16];
		float sky_xform[16];
		float sky[4];
		float trace[4];
		float relocate[4];
		uint32_t misc[4];
		float ambient[4];
		float local[4];
		float extra[4]; // x: ddgi_change_noise, y: emission scale of GI hits (ddgi_emissive; 0 = off), zw: reserved
		uint32_t wc_a[4]; // world cache: flags, slots, frame, eviction age
		uint32_t wc_b[4]; // rays per visible cell, visible frames, round-robin divisor, GI record count
		float wc_c[4]; // cell size, LOD distance, min blend weight, event blend weight
		uint32_t wc_d[4]; // max visible updates, max other updates, screen min samples, LOD biases / rays / divisor
		float wc_e[4]; // x: luminance clamp of cell ray samples (volume units), y: screen range, z: filter radius, w: filter sigma
		float wc_f[4]; // x: the screen pass's LOD dither (octaves), yzw: reserved
	};

	// ddgi_local_lights: one omni / spot / area light for the probe-ray hit shading. std430, 96 bytes; mirrors
	// GILocalLight in realism_gi.glsl. World space, the clustered renderer's energy units.
	struct LocalLight {
		float position[3];
		float inv_range;
		float color[3]; // linear colour x energy x indirect energy (area lights: x area unless normalised)
		float attenuation;
		float direction[3]; // emission axis (-Z)
		float cos_spot; // spot cone cosine; -2 for omni / area
		float area_a[3]; // area: the width vector (m)
		float spot_exp; // 1 / spot attenuation
		float area_b[3]; // area: the height vector (m)
		uint32_t flags; // bits 0-1: type (0 omni, 1 spot, 2 area); bit 2: casts shadows
		float size; // omni / spot: light_size (radius of the shadow-ray target)
		float shadow_opacity;
		uint32_t ies[2]; // ies_profiles: IES record in world space (Realism::ies_encode_record); 0 = none
	};
	static_assert(sizeof(LocalLight) == 96);

	struct FrameInputs {
		RID radiance_texture; // Sky radiance octmap (2D, or 2D array with texture-array reflections).
		RID dfg_lut; // The scene shader's DFG LUT (rt_spec_ratio).
		RID f0_tex; // dn2r: the depth pre-pass's VoxelGI target (RG8UI); sqrt(F0) RGB565 when f0_active.
		bool f0_active = false;
		float radiance_border_size = 0.0;
		bool radiance_valid = false;
		Basis sky_orientation;
		float ibl_exposure = 1.0; // As the scene shader's IBL_exposure_normalization.
		float exposure = 1.0; // The camera's exposure normalization (light energies in the light buffers carry it).
		bool lightmap_exposure_normalized = false; // Camera attributes present: lightmaps are shown x exposure / baked exposure.
		uint32_t directional_light_count = 0;
		Transform3D cam_transform; // The directional light buffer is in this camera's view space.
		Color ambient_color; // Linear ambient colour x energy: the miss radiance when there is no sky.
		const LocalLight *local_lights = nullptr; // ddgi_local_lights: every local light of the scenario
		uint32_t local_light_count = 0;
		uint64_t light_hash = 0; // ddgi_adapt_frames: the directional lights (direction, colour x energy), quantised
	};

	struct Stats {
		uint32_t probes = 0;
		uint32_t probes_updated = 0;
		uint32_t probes_near = 0; // Updated this frame for being within ddgi_near_radius of the camera.
		uint32_t rays = 0;
		uint32_t records = 0;
		uint32_t records_view_emission = 0; // records with RECORD_FLAG_VIEW_EMISSION (realism_gi_emission_view_only)
		uint32_t materials_refreshed = 0; // material infos re-read after their parameters changed (total)
		uint32_t triangles = 0;
		uint32_t geometries = 0;
		uint32_t readbacks = 0; // Surfaces read back this frame (triangle normals).
		uint32_t hm_textures_over = 0; // rt_ref_mode: textures past MAX_HIT_TEXTURES (their factor alone)
		uint32_t hm_records = 0; // rt_ref_mode: records with a hit material
		uint32_t em_tris = 0; // rt_ref_mode: emissive triangles in the light-sampling table
		uint32_t em_records = 0;
		uint32_t lightmapped = 0; // ddgi_lightmap_hits: TLAS instances whose hits read their lightmap
		uint32_t pending = 0; // TLAS instances still waiting for their normals.
		uint32_t materials = 0;
		uint32_t materials_unknown = 0; // No recognised albedo source (0.5 grey).
		bool adapting = false; // ddgi_adapt_frames: blending with the event hysteresis this frame
		uint32_t textures = 0;
		float normal_agree = -1.0; // Geometric vs vertex normals, first surfaces (winding check).
		uint64_t update_usec = 0;
	};

private:
	enum Mode {
		MODE_TRACE,
		MODE_BLEND_IRRADIANCE,
		MODE_BLEND_DISTANCE,
		MODE_RELOCATE,
		MODE_WC_SCAN, // world radiance cache (wc_*): eviction + the cells to relight
		MODE_WC_ARGS,
		MODE_WC_UPDATE,
		MODE_WC_FILTER, // wc_filter: cell-space denoising of the cells on screen
		MODE_MAX
	};

	struct PushConstant {
		uint32_t probe_phase;
		uint32_t probe_div;
		uint32_t probe_slots;
		uint32_t frame;
		uint32_t ray_offset;
		uint32_t local_count; // ddgi_local_lights: lights in the local light buffer (0 = off)
		uint32_t local_mode; // bits 0-3: 1 unshadowed, 2 shadow rays (light picked by its unshadowed contribution); bits 4-7: rays per hit
		uint32_t pad;
	};


	struct GIRecord { // std430, 64 bytes; mirrors realism_gi.glsl.
		float albedo[3] = { 0.5f, 0.5f, 0.5f };
		uint32_t tri_offset = 0xFFFFFFFF;
		float nx[3] = { 1, 0, 0 };
		uint32_t flags = 0;
		float ny[3] = { 0, 1, 0 };
		uint32_t emission_rg = 0; // ddgi_emissive: the surface's emitted radiance (packHalf2x16 r, g; then b, 0)
		float nz[3] = { 0, 0, 1 };
		uint32_t emission_b = 0;
	};
	// ddgi_lightmap_hits: one per TLAS instance (std430, 32 bytes; mirrors LMRecord in realism_gi.glsl).
	struct LMRecord {
		uint32_t tri_offset = 0xFFFFFFFF; // first triangle's UV2 triplet in lm_tris; 0xFFFFFFFF = no lightmap
		uint32_t tex = 0; // bits 0-7: lightmap texture index, 8-30: slice, 31: spherical harmonics (4 layers per slice)
		float inv_baked = 1.0f; // 1 / the lightmap's baked exposure normalization
		uint32_t pad = 0;
		float uv_scale[4] = { 0, 0, 1, 1 }; // xy: offset, zw: scale of UV2 into the atlas (as the scene shader)
	};
	static constexpr uint32_t MAX_LIGHTMAP_TEXTURES = 8;
	// rt_ref_mode hit materials: one per TLAS instance (std430, 96 bytes; mirrors HMRecord in realism_rt_reflections.glsl
	// REF_PT): the surface's base colour, roughness and metallic as the scene shader reads them (StandardMaterial3D /
	// ORMMaterial3D parameters and textures), so reference paths shade every hit with the full material.
	struct HMRecord {
		uint32_t tri_offset = 0xFFFFFFFF; // first triangle in hm_tris (HM_TRI_UINTS each); 0xFFFFFFFF = none (the GI record's albedo)
		uint32_t albedo_tex = 0xFFFFFFFF; // hm texture slots (sRGB view for the albedo); 0xFFFFFFFF = none
		uint32_t rough_tex = 0xFFFFFFFF;
		uint32_t metal_tex = 0xFFFFFFFF;
		float albedo[4] = { 1, 1, 1, 1 }; // linear base colour factor
		float uv[4] = { 1, 1, 0, 0 }; // uv1_scale xy, uv1_offset xy
		float rough_ch[4] = { 1, 0, 0, 0 }; // the texture channel dot vectors (ORM: g / b)
		float metal_ch[4] = { 1, 0, 0, 0 };
		float roughness = 1.0f;
		float metallic = 0.0f;
		float specular = 0.5f;
		uint32_t flags = 0; // 1: roughness from the texture's channel x factor, 2: metallic likewise
		float emission[3] = { 0, 0, 0 }; // linear emission colour x energy; x texture_emission per texel when emission_tex is set
		uint32_t emission_tex = 0xFFFFFFFF; // hm texture slot (sRGB view) of texture_emission; 0xFFFFFFFF = none (the GI record's emission)
		uint32_t light_base = 0xFFFFFFFF; // rt_ref_emitters: this record's first triangle in em_tris (+ primitive id); none
		uint32_t em_pad[3] = { 0, 0, 0 };
	};
	// rt_ref_emitters: one emissive triangle (world space) for light sampling; em_tris[0].inst = the count, triangles from 1.
	struct EmTri {
		float p0[3] = { 0, 0, 0 };
		uint32_t inst = 0; // the record (TLAS custom index)
		float e1[3] = { 0, 0, 0 };
		uint32_t prim = 0;
		float e2[3] = { 0, 0, 0 };
		uint32_t dup = 0xFFFFFFFF; // a coincident copy of this earlier triangle (0-based): never selected, its pdf is the original's
		float q = 1.0f; // alias table: keep probability
		uint32_t alias = 0; // alias table: the other triangle (0-based)
		float pdf_a = 0; // selection probability / area (per square metre)
		float area = 0;
	};
	struct EmGrid {
		int w = 0;
		int h = 0;
		LocalVector<float> lum; // linear luminance, box-filtered
		float mean = 0;
	};
	static constexpr uint32_t MAX_HIT_TEXTURES = 256;
	static constexpr uint32_t HM_TRI_UINTS = 10; // 3 UVs (6 floats), 3 object-space vertex normals (oct snorm16x2), UV density (texels per metre at 1x1)
	struct HMGeometry {
		uint32_t offset = 0xFFFFFFFF;
		bool valid = false;
	};
	struct LMGeometry {
		uint32_t offset = 0xFFFFFFFF; // first triangle in lm_tris (3 uints each: the vertices' UV2, unorm16x2)
		bool valid = false;
	};
	static constexpr uint32_t RECORD_FLAG_TWO_SIDED = 1;
	// realism_gi_emission_view_only (material param, true): the emitter's light reaches the scene another way (the
	// realism addon's emissive_area_lights rectangles), so diffuse GI (probe / cache rays, RT gather) leaves its emission
	// out, while RT reflections and the glass ray still see it.
	static constexpr uint32_t RECORD_FLAG_VIEW_EMISSION = 2;
	static constexpr uint32_t NO_NORMALS = 0xFFFFFFFF;
	static constexpr int IRRADIANCE_INTERIOR = 6;
	static constexpr int DISTANCE_INTERIOR = 14;
	static constexpr int MAX_RAYS = 256;

	struct GeometryNormals {
		uint32_t offset = NO_NORMALS;
		uint32_t count = 0;
	};
	struct MaterialInfo {
		Color albedo;
		Color emission = Color(0, 0, 0); // ddgi_emissive: emitted radiance (linear, before exposure; black = none)
		bool two_sided = false;
		bool view_emission = false; // realism_gi_emission_view_only: the emission is seen by reflections only (not diffuse GI)
		bool known = false;
		uint64_t version = 0; // MaterialStorage::material_get_params_version when read
		bool same_as(const MaterialInfo &p_o) const {
			return albedo == p_o.albedo && emission == p_o.emission && two_sided == p_o.two_sided && view_emission == p_o.view_emission && known == p_o.known;
		}
	};

	RealismGiShaderRD shader;
	RID shader_version;
	RID pipelines[MODE_MAX];
	bool initialized = false;
	bool supported = false;
	bool octmap_array = false;

	RID params_ubo;
	RID records_buffer;
	uint32_t records_capacity = 0;
	// ddgi_lightmap_hits: per-record lightmap data, the lightmapped geometries' per-triangle UV2 and the lightmap textures.
	LocalVector<LMRecord> lm_records;
	LocalVector<uint32_t> lm_tris;
	HashMap<uint64_t, LMGeometry> lm_geometry;
	LocalVector<RID> lm_textures; // light-storage lightmap RIDs, in texture-index order
	RID lm_records_buffer;
	uint32_t lm_records_capacity = 0;
	RID lm_tris_buffer;
	uint32_t lm_tris_capacity = 0;
	bool lm_tris_dirty = false;
	uint64_t lm_hash = 0; // the instances' lightmaps (and the switch) at the last records build
	bool _build_lm_geometry(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, LMGeometry &r_geometry);
	// rt_ref_mode hit materials (HMRecord): per-record material, per-triangle UVs / normals of the geometries, textures.
	LocalVector<HMRecord> hm_records;
	LocalVector<uint32_t> hm_tris;
	HashMap<uint64_t, HMGeometry> hm_geometry;
	LocalVector<RID> hm_textures; // RenderingServer texture RIDs in slot order
	LocalVector<bool> hm_textures_srgb;
	RID hm_records_buffer;
	uint32_t hm_records_capacity = 0;
	RID hm_tris_buffer;
	uint32_t hm_tris_capacity = 0;
	bool hm_tris_dirty = false;
	uint32_t em_hist_flags[2] = { 0, 0 }; // the em_* switches the reflection / gather histories were made under
	float hist_exposure_prev[2] = { 0.0f, 0.0f }; // rt_hist_exposure: last frame's exposure per pass (0 = none yet)
	bool hm_on_built = false; // the records were built with hit materials (rt_ref_mode)
	uint64_t hm_serial = 0; // bumped on every records build with hit materials (the reference restarts its mean)
	bool _build_hm_geometry(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, HMGeometry &r_geometry);
	uint32_t _hm_texture_slot(RID p_texture, bool p_srgb);
	void _hm_material(RID p_material, HMRecord &r_rec);
	LocalVector<EmTri> em_tris; // 0-based here; uploaded after a header element
	RID em_buffer;
	RID em_px_acc[5]; // em_px_acc (debug): float sums of the raw pixel term (a), the screen result (b), source luminance and its square (c), em_px_filter 2 output (f), its history pass output (h)
	Size2i em_px_acc_size;
	float em_px_acc_value = 0.0f;
	uint32_t em_px_acc_frames = 0;
	void _em_px_acc_prepare(const Size2i &p_size);
	float fg_acc_value = 0.0f; // rt_diff_rt fg_acc (debug): the value its running mean was started for
	RID fg_dummy32, fg_dummy16; // rt_diff_rt: 1 x 1 storage images for the reservoir set (set 3) of other reference dispatches
	uint32_t fg_acc_frames = 0;
	uint32_t fg_rt_frames = 0; // rt_diff_rt: frames its trace ran (stat rtg_diff_rt_frames, for the gates)
	uint32_t em_px_filter_frames = 0; // em_px filter passes that ran (stat em_px_filter_frames)
	// lg_mode (realism_lg_inc.glsl): emitter clusters (<= 64 consecutive triangles of one record), the triangles' cluster
	// and cumulative probability inside it, and the grid (allocated while lg_mode is on, released when off).
	RID lg_clusters_buffer;
	RID lg_tri_buffer;
	RID lg_grid_buffer;
	RID em_px_tex; // em_px_after_ao: the pixel term's own texture this frame (null while off)
	uint32_t lg_clusters_capacity = 0;
	uint32_t lg_tri_capacity = 0;
	uint32_t lg_cluster_count = 0;
	uint32_t lg_slots = 0;
	uint32_t lg_frame = 0;
	bool lg_clear = true;
	void _lg_build_clusters(const LocalVector<float> &p_weight);
	bool _lg_prepare();
	static void _lg_counts_cb(const PackedByteArray &p_data);
	RID sky_buffer; // rt_ref_sky_ris / rt_spec_sky_ris: the sky's importance table (realism_rt_reflections.glsl SkyTable)
	uint32_t em_capacity = 0;
	HashMap<RID, EmGrid> em_grids;
	const EmGrid *_emission_grid(RID p_texture);
	uint32_t _build_emitters(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, uint32_t p_record, const HMRecord &p_hr, const Color &p_emission, RID p_emission_tex);
	void _upload_emitters();
	RID normals_buffer;
	uint32_t normals_capacity = 0;
	RID irradiance_atlas;
	RID distance_atlas;
	RID probe_data;
	RID ray_data;
	RID probe_list_buffer; // uint per updated probe (capacity: total probes)
	RID local_lights_buffer; // LocalLight per scenario light (ddgi_local_lights)
	uint32_t local_lights_capacity = 0;
	// World radiance cache (wc_*; realism_wc_inc.glsl): a hash grid of surface cells shared by the probe trace, the RT
	// reflections and the screen pass. Stand-in buffers of one bucket while it is off (the shaders always bind them).
	RID wc_keys; // uint per slot: 0 = empty, else the cell's fingerprint
	static constexpr uint32_t WC_CELL_BYTES = 80; // WCCell (realism_wc_inc.glsl)
	RID wc_cells; // WC_CELL_BYTES per slot
	RID wc_list; // the cells to relight this frame (visible ones first)
	RID wc_count; // counters + MODE_WC_UPDATE's indirect dispatch (8 uints)
	uint32_t wc_capacity = 0; // slots
	uint32_t wc_list_capacity = 0;
	uint32_t wc_list_visible = 0; // list entries reserved for cells on screen
	uint32_t wc_frame = 1000; // the cache's frame counter (cells' last-touched stamps)
	bool wc_active = false; // the real buffers are bound (wc_enable)
	RID wc_screen_pipeline; // the reflection shader's WC_SCREEN trace (wc_screen)
	void _wc_buffers(uint32_t p_capacity, uint32_t p_visible, uint32_t p_other);
	LocalVector<uint32_t> probe_list;

	// Grid.
	Vector3 grid_origin;
	Vector3 grid_spacing;
	Vector3i grid_counts;
	int probes_per_row = 64;
	int rays = 128;
	int fixed_rays = 32;
	uint32_t total_probes = 0;
	uint64_t grid_hash = 0;
	AABB scene_bounds;
	uint64_t bounds_tlas_hash = 0;
	uint64_t frames_since_reset = 0;
	uint64_t frame = 0;
	uint64_t lighting_hash = 0; // ddgi_adapt_frames: lights, sky and RT scene topology of the last frame
	uint32_t adapt_left = 0; // ddgi_adapt_frames: frames of fast adaptation left after a lighting / scene change
	bool ready = false;

	HashMap<uint64_t, GeometryNormals> geometry_normals;
	LocalVector<uint32_t> tri_normals;
	bool normals_dirty = false;
	int normal_checks = 0;
	uint64_t normal_agree_count = 0;
	uint64_t normal_check_count = 0;
	HashMap<RID, MaterialInfo> material_info;
	uint64_t material_params_seen = 0; // MaterialStorage::get_material_params_version at the last check
	bool _refresh_changed_materials(); // re-reads the cached infos of materials changed since; true if one differs
	HashMap<RID, Color> texture_mean;
	LocalVector<GIRecord> records;
	uint64_t records_hash = 0;
	bool records_pending = true;
	Stats stats;

	// RT reflections (rt_reflections): screen-space traced rays with hit lighting from the GI records,
	// the sun (RT shadow ray) and the DDGI volume when rt_gi runs.
	enum ReflMode {
		REFL_TRACE,
		REFL_TEMPORAL,
		REFL_DENOISE,
		REFL_MAX
	};
	struct ReflPushConstant {
		int32_t size[2];
		int32_t trace_size[2];
		uint32_t frame_index;
		uint32_t trace_div;
		float max_roughness;
		float temporal_alpha;
		int32_t step_size;
		float denoise_scale;
		uint32_t last_step;
		uint32_t rough_skip; // rt_refl_rough_skip
	};
	struct ReflFrameUBO {
		float inv_projection[16];
		float cam_to_world[16];
		float prev_world_to_clip[16];
		float sky_xform[16];
		float sky[4];
		float misc[4];
		float ambient[4];
		float refl_ext[4]; // rt_refl_clip_k, rt_refl_clip_roughness, rt_refl_hit_radius, pixel angle (realism_rt_reflections.glsl)
		uint32_t gx_ext[4]; // M0 gather: local light count and mode for shaded hits (gx_hit_local), unused, unused
		float prev_cam[4]; // the previous frame's camera position (rt_spec_parallax)
		float jit_delta[4]; // xy: rt_spec_dn_nojit 2, uv offset from this frame's jitter to the previous one's; w: rt_hist_exposure r
	};
	RealismRtReflectionsShaderRD refl_shader;
	RID refl_version;
	RID refl_pipelines[REFL_MAX];
	RID refl_frame_ubo;
	bool refl_initialized = false;
	bool refl_supported = false;
	uint64_t refl_frame = 0;
	// Final gather (ddgi_gather): the reflection shader's GATHER variants (shader modes REFL_MAX + mode).
	RID gather_pipelines[REFL_MAX];
	RID gather_frame_ubo;
	bool gather_supported = false;
	uint64_t gather_frame = 0;
	// M0 gx arms (gx_mode > 0): ray counters of the gather trace (gx_count; 4 uints, set 1 binding 16 of the gather trace,
	// read back asynchronously, published as gx_* stats 2-3 frames late).
	RID gx_count_buffer;
	// M0 arm S (gx_mode 2, screen probes): the reflection shader's SP_TRACE / SP_INTEGRATE / SP_RESOLVE variants (shader
	// modes 2 * REFL_MAX + 1..3) and the probe buffer (11 vec4 per probe: position, normal, L2 SH; realism_rt_reflections.glsl).
	enum SPPass {
		SP_PASS_TRACE,
		SP_PASS_INTEGRATE,
		SP_PASS_RESOLVE,
		SP_PASS_MAX
	};
	RID sp_pipelines[SP_PASS_MAX];
	// rt_ref_mode (reference path tracer): the reflection shader's REF_PT variant (shader mode 2 * REFL_MAX + 4); per signal
	// (0 = diffuse / the gather slot, 1 = specular / the reflection slot) the accumulation's camera, params serial and
	// frame count.
	RID ref_pipeline;
	RID em_temporal_pipeline; // em_px_filter (em_pixel v2 step 3): the pixel term's history (EM_PX MODE_TEMPORAL)
	RID em_denoise_pipeline; // its small edge-stopping steps (EM_PX MODE_DENOISE)
	uint64_t em_px_frame = 0;
	// rt_ref_mode state per render-buffer set and signal (the main view's mean must not restart when a reflection probe
	// or another viewport renders with its own camera in between).
	struct RefState {
		Transform3D cam;
		Projection proj;
		uint64_t serial = ~0ull;
		uint64_t tlas_hash = 0;
		uint32_t count = 0;
		uint64_t hm_serial = 0;
		uint64_t light_key = 0; // lights, sky, exposure and material parameters at the last restart
	};
	HashMap<uint64_t, RefState> ref_states;
	uint32_t ref_resets[4] = { 0, 0, 0, 0 };
	RID sp_probe_buffer;
	uint32_t sp_probe_capacity = 0;
	uint32_t gx_local_count = 0; // ddgi_local_lights' lights in local_lights_buffer this frame, and their mode bits
	uint32_t gx_local_mode = 0;
	static void _gx_counts_cb(const PackedByteArray &p_data, double p_lights, double p_gi_rays);
	static void _sky_counts_cb(const PackedByteArray &p_data);
	static void _gx_wc_counts_cb(const PackedByteArray &p_data, double p_lights);
	uint32_t gpu_error_epoch_seen = 0; // Realism::gpu_error_epoch when the volume was last (re)created.

	// Short-range RT AO (rt_ao).
	struct AOPushConstant {
		int32_t size[2];
		int32_t trace_size[2];
		uint32_t frame_index;
		uint32_t spp;
		float radius;
		float temporal_alpha;
		int32_t step_size;
		float normal_bias;
		float power;
		uint32_t last_step;
		uint32_t trace_div; // 2 = half-resolution trace (rt_ao_trace_scale <= 0.75).
		uint32_t pad[3];
	};
	static_assert(sizeof(AOPushConstant) == 64);
	struct AOFrameUBO {
		float inv_projection[16];
		float cam_to_world[16];
		float prev_world_to_clip[16];
	};
	RealismRtAoShaderRD ao_shader;
	RID ao_version;
	RID ao_pipelines[REFL_MAX]; // trace, temporal, denoise (same order as the reflection modes)
	RID ao_frame_ubo;
	bool ao_initialized = false;
	bool ao_supported = false;
	uint64_t ao_frame = 0;

	Color _texture_mean(RID p_texture);
	MaterialInfo _material_info(RID p_material);
	bool _build_normals(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, GeometryNormals &r_geometry);
	void _update_records(RealismRT *p_rt);
	AABB _scene_bounds(RealismRT *p_rt) const;
	void _update_grid(RealismRT *p_rt);
	void _free_volume();

public:
	void set_radiance_octmap_array(bool p_array) { // Before the first is_supported().
		if (!initialized) {
			octmap_array = p_array;
		}
	}
	bool is_supported();
	// Traces and blends the probes for this frame (once per frame). Returns true when the volume holds data.
	bool update(RealismRT *p_rt, const FrameInputs &p_inputs);
	bool is_ready() const { return ready; }

	bool ao_supported_check();
	// Short-range ray-traced AO (r = AO) at internal resolution, or RID().
	RID render_ao(RealismRT *p_rt, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const Transform3D &p_cam_transform, const Projection &p_projection, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform);

	bool reflections_supported();
	// Traces, accumulates and denoises reflections for this frame; returns the RGBA16F result (rgb radiance,
	// a = blend weight) at internal resolution, or RID().
	RID render_reflections(RealismRT *p_rt, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const FrameInputs &p_inputs, const Projection &p_projection, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform, bool p_gather = false);
	// Final gather (ddgi_gather, plan #18): short cosine rays with hit lighting, the DDGI volume as the far field;
	// returns RGBA16F (rgb = irradiance / pi, a = weight) at internal resolution, or RID(). Needs a ready volume.
	RID render_gather(RealismRT *p_rt, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const FrameInputs &p_inputs, const Projection &p_projection, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform) {
		return ready && reflections_supported() && gather_supported ? render_reflections(p_rt, p_rb, p_depth, p_normal_roughness, p_inputs, p_projection, p_prev_projection, p_prev_cam_transform, true) : RID();
	}

	RID get_irradiance_atlas() const { return irradiance_atlas; }
	RID get_distance_atlas() const { return distance_atlas; }
	RID get_probe_data() const { return probe_data; }
	RID get_params_ubo() const { return params_ubo; }
	RID get_records_buffer() const { return records_buffer; } // per TLAS instance (valid once a GI or reflection pass ran)
	RID get_normals_buffer() const { return normals_buffer; }
	// wc_screen: the world cache's screen pass replaces the gather's rays (render_gather then reads the cache).
	bool wc_screen_active() const { return wc_active && wc_screen_pipeline.is_valid(); }
	RID get_em_px_texture() const { return em_px_tex; } // em_px_after_ao (render_forward_clustered: scene binding 53)
	// M0: gx_mode (0 off; 1 arm P, the per-pixel gather; 2 arm S, reserved until build 1b and treated as off). With it on
	// the gather runs (whatever ddgi_gather is) and the world cache's screen pass doesn't.
	int gx_mode() const;
	bool has_records() const { return !records.is_empty(); }
	const Stats &get_stats() const { return stats; }

	RealismGI() {}
	~RealismGI();
};

} // namespace RendererRD
