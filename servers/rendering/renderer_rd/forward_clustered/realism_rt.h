/**************************************************************************/
/*  realism_rt.h                                                          */
/**************************************************************************/
/*  Realism POC fork: ray-traced shadows for Forward+ (Metal ray queries). */
/**************************************************************************/

#pragma once

#include "servers/rendering/renderer_rd/shaders/effects/realism_rt_shadows.glsl.gen.h"
#include "servers/rendering/renderer_rd/storage_rd/render_scene_buffers_rd.h"
#include "servers/rendering/renderer_scene_render.h"
#include "servers/rendering/rendering_device.h"

#define RB_SCOPE_REALISM_RT SNAME("realism_rt")

namespace RendererRD {

// The ray-traced scene (one BLAS per mesh surface, one TLAS of every shadow caster) and the sun
// shadow-mask passes. Created lazily the first time rt_shadows is on and the device supports ray
// queries; it never touches the stock path otherwise.
class RealismRT {
public:
	struct Stats {
		uint32_t instances = 0; // Scenario instances handed over.
		uint32_t tlas_instances = 0; // Surfaces in the TLAS.
		uint32_t blas_count = 0; // Cached BLASes.
		uint32_t blas_built = 0; // Built this frame.
		uint32_t blas_deferred = 0; // Cache misses left for a later frame (rt_blas_builds_per_frame).
		uint32_t blas_decoded = 0; // Built this frame from CPU-decoded float positions (format fallback).
		uint64_t scratch_released_bytes = 0; // Cumulative (not reset per frame): BLAS scratch freed (rt_release_blas_scratch).
		uint32_t skipped_surfaces = 0; // Blended / non-triangle / unsupported surfaces.
		uint32_t masked_surfaces = 0; // Alpha-tested / discard surfaces traced with an alpha program.
		uint32_t masked_unknown = 0; // Discard surfaces with no recognised alpha program (traced opaque).
		uint32_t transmissive_surfaces = 0; // rt_transmittance: blended surfaces with a declared transmittance.
		uint32_t emissive_surfaces = 0; // ddgi_emissive: emitters in the TLAS for GI rays only (no shadow; mask 0x04).
		uint32_t masked_triangles = 0; // Triangles in the masked UV/index buffers.
		bool tlas_rebuilt = false;
		bool tlas_refit = false; // Q3 #15: this frame's TLAS update was an in-place refit (rt_tlas_refit).
		uint32_t lod_instances = 0; // Q3 #15: TLAS instances using a LOD BLAS this frame (rt_blas_lod).
		uint64_t blas_triangles = 0; // Triangles over all cached BLASes.
		uint64_t scene_update_usec = 0; // CPU time of the scene update (BLAS + TLAS recording).
		uint64_t frames = 0;
	};

	// What each TLAS instance is (same order as the TLAS), for features that shade hits (RT GI).
	struct TLASSource {
		uint32_t instance = 0; // Index into get_instances().
		uint32_t surface = 0;
		uint64_t geometry_key = 0; // Vertex/index buffer hash (shared by the opaque and masked BLAS).
		RID material; // Resolved: override > per-instance surface material > mesh surface material.
		void *surface_ptr = nullptr;
		uint32_t lod = 0; // Q3 #15: 0 = full detail; k = the BLAS uses Godot LOD k's index buffer (rt_blas_lod).
	};

private:
	enum Mode {
		MODE_TRACE,
		MODE_TEMPORAL,
		MODE_DENOISE,
		MODE_TRACE_LOCAL, // rt_local_stochastic: many-light shadow ratio
		MODE_LIGHT_MASK, // rt_local_light_cull: per-tile kept lights + the Forward+ light mask
		MODE_MAX
	};

	struct PushConstant {
		int32_t size[2];
		uint32_t frame_index;
		uint32_t spp;

		float normal_bias;
		float temporal_alpha;
		int32_t step_size;
		uint32_t directional_light_count;

		float fallback_tan_half;
		float denoise_scale;
		int32_t probe[2];

		int32_t trace_size[2]; // ceil(size / trace_div)
		int32_t trace_div; // 1 = full-resolution trace, 2 = one traced pixel per 2x2 block (rt_trace_scale)
		int32_t denoise_radius; // bits 0-7: 2 = 5x5 a-trous kernel (default), 1 = 3x3 (rt_denoise_taps 9); bit 8: rt_denoise_skip

		uint32_t local_count; // MODE_TRACE_LOCAL: lights in local_lights_buffer
		float local_near; // rt_local_near
		float local_pen_floor_px; // rt_local_denoise_px
		uint32_t local_flags; // bit 0: light cull; bit 1: reset the tile masks; bit 2: MODE_DENOISE multiplies by k

		int32_t tiles[2]; // CULL_TILE px tiles of the internal resolution
		uint32_t ring; // discovery slot of this frame
		float explore; // rt_local_explore
	};
	// rt_local_light_cull (many-light shadows v2): mirrors realism_rt_shadows.glsl.
	static constexpr int CULL_TILE = 16;
	static constexpr uint32_t CULL_WORDS = 8;
	static constexpr uint32_t CULL_RING = 8;

	struct FrameUBO {
		float inv_projection[16];
		float cam_to_world[16];
		float prev_world_to_clip[16];
	};

	// Alpha-tested ("masked") surfaces: the trace runs an alpha program on every candidate hit, from UVs
	// kept in storage buffers (read back once per surface). Programs:
	enum AlphaProgram {
		ALPHA_PROGRAM_TEXTURE = 1, // texture alpha (or red) * multiplier >= threshold (StandardMaterial3D, foliage)
		ALPHA_PROGRAM_PERFORATED = 2, // round/square holes on a UV grid (the app's perforated.gdshader)
		ALPHA_PROGRAM_TRANSMIT = 3, // rt_transmittance: never blocks; passes p0.rgb of the light (p0.a = IOR for Fresnel, 0 = none)
	};
	enum SurfaceClass {
		SURFACE_OPAQUE,
		SURFACE_MASKED,
		SURFACE_SKIP, // Blended (glass, sheers): lets the sun through.
		SURFACE_TRANSMISSIVE, // rt_transmittance: a blended surface declaring realism_transmittance (TLAS mask 0x02).
		SURFACE_EMISSIVE, // ddgi_emissive: an emissive surface that casts no shadow (or is blended): GI probe rays only (0x04).
	};
	struct MaskedRecord { // std430, 48 bytes; mirrors the shader.
		uint32_t idx_offset = 0;
		uint32_t uv_offset = 0;
		uint32_t program = 0;
		uint32_t tex_index = 0;
		float p0[4] = {};
		float p1[4] = {};
	};
	struct MaskedGeometry {
		uint32_t idx_offset = 0;
		uint32_t uv_offset = 0;
		bool valid = false;
	};
	static constexpr uint32_t MAX_MASK_TEXTURES = 64;
	static constexpr uint32_t OPAQUE_INSTANCE_ID = 0x7FFFFF;
	// TLAS instance masks: every opaque / masked surface has MASK_SOLID; transmissive ones (rt_transmittance) only
	// MASK_TRANSMIT, so queries that don't handle transmittance (cull mask MASK_SOLID) never see them.
	static constexpr uint32_t MASK_SOLID = 0x01;
	static constexpr uint32_t MASK_TRANSMIT = 0x02;
	static constexpr uint32_t MASK_EMISSIVE = 0x04; // ddgi_emissive: seen by the GI probe rays (cull mask 0xFF) only
public:
	// ddgi_emissive: whether a material may emit light (an explicit realism_gi_emission, or an emission colour /
	// energy above zero in the parameters RealismGI reads); RealismGI computes the radiance.
	static bool material_may_emit(RID p_material);
private:

	struct BLASEntry {
		RID blas;
		RID float_vertices; // Decoded float3 positions when the device can't build from the compressed format.
		bool decoded = false; // Built from float_vertices: positions are already in mesh space.
		uint32_t lod = 0; // Q3 #15: Godot LOD whose index buffer the BLAS was built from (0 = full detail).
		uint32_t triangles = 0;
		uint64_t last_used_frame = 0;
	};

	RealismRtShadowsShaderRD shader;
	RID shader_version;
	RID pipelines[MODE_MAX];
	RID frame_ubo;
	bool initialized = false;
	bool supported = false;

	HashMap<uint64_t, BLASEntry> blas_cache; // Key: hash of the surface's vertex/index buffer RIDs.
	RID tlas;
	uint32_t tlas_capacity = 0;
	// rt_tlas_ring = N >= 2: N TLAS objects used in turn, each rebuild going into the next one, so a frame never
	// writes the TLAS that an earlier, still-running frame reads (refit is off in this mode).
	struct TLASSlot {
		RID tlas;
		uint32_t capacity = 0;
	};
	LocalVector<TLASSlot> tlas_ring;
	uint32_t gpu_error_epoch_seen = 0; // Realism::gpu_error_epoch at the last full rebuild.
	uint32_t gpu_error_resets = 0;
	uint32_t tlas_ring_index = 0;
	uint64_t tlas_hash = 0;
	bool tlas_valid = false;
	// Q3 #15, rt_tlas_refit: refit in place while only transforms change (same BLASes and ids), with a full rebuild at
	// least every rt_tlas_refit_max refits (BVH quality degrades as things move).
	uint64_t tlas_topology_hash = 0;
	uint32_t tlas_refit_streak = 0;
	bool tlas_allow_update = false;
	LocalVector<RD::AccelerationStructureInstance> tlas_instances;
	RID probe_buffer; // Debug blocker probe (rt_probe_x / rt_probe_y).
	RID ies_atlas; // ies_profiles: the renderer's IES profile atlas (update_ies_atlas), for the local-light trace
	RID local_lights_buffer; // rt_local_stochastic: LocalLight records (set_local_lights)
	uint32_t local_lights_capacity = 0;
	uint32_t local_light_count = 0;
	// rt_local_light_cull: per-tile kept-light masks + discovery ring (GPU only), the Forward+ light mask, and each local
	// light's slot in the frame's omni / spot / area buffers.
	RID light_cull_buffer;
	RID forward_mask_buffer;
	RID light_map_buffer;
	uint32_t light_map_capacity = 0;
	Size2i cull_tiles;
	uint32_t cull_ring = 0;
	bool cull_reset = true;
	bool cull_active = false; // The forward mask was written this frame.
	uint64_t cull_lights_hash = 0;
	bool cull_have_map = false;
	uint64_t mask_last_frame[2] = { UINT64_MAX, UINT64_MAX }; // Sun / local: frame_counter of the last mask (a gap = stale history).
	Transform3D cull_prev_cam;
	RID _shadow_mask(bool p_local, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, uint32_t p_directional_light_count, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform);

	HashMap<uint64_t, MaskedGeometry> masked_geometry; // Key: surface vertex/index buffer hash.
	HashMap<uint64_t, uint32_t> masked_record_index; // Key: geometry key ^ material.
	LocalVector<uint32_t> masked_idx;
	LocalVector<float> masked_uv; // Pairs.
	LocalVector<MaskedRecord> masked_records;
	LocalVector<RID> masked_textures; // RenderingServer texture RIDs, resolved to RD textures every frame.
	HashMap<RID, uint32_t> masked_texture_index;
	RID masked_idx_buffer;
	RID masked_uv_buffer;
	RID masked_record_buffer;
	bool masked_dirty = true;

	LocalVector<RendererSceneRender::RealismRTInstance> instances;
	LocalVector<TLASSource> tlas_sources_storage;
	uint64_t frame_counter = 0;
	uint64_t last_update_frame = UINT64_MAX; // Renderer frame of the last update_scene().
	Stats stats;

	SurfaceClass _classify_material(RID p_material, MaskedRecord &r_record, RID &r_texture) const;
	RID _get_surface_blas(void *p_surface, uint64_t p_format, bool p_opaque, Transform3D &r_decode_xform, uint64_t &r_key, uint32_t &r_lod);
	bool blas_cache_changed = false; // A BLAS was created, dropped or found freed this frame: rebuild the TLAS (hang guard).
	bool _get_masked_geometry(uint64_t p_key, RID p_mesh, int p_surface, MaskedGeometry &r_geometry);
	void _upload_masked();
	void _update_scene();
	void _ensure_buffers(const Ref<RenderSceneBuffersRD> &p_rb, bool p_local = false);

public:
	bool is_supported(); // Lazy init: device ray-query support + shader compiled.
	void set_instances(const LocalVector<RendererSceneRender::RealismRTInstance> &p_instances);

	// Brings the BLASes, the TLAS and the masked-surface buffers up to date, once per renderer frame
	// (every RT feature calls it; later calls in the same frame return the cached result).
	bool update_scene();
	RID get_tlas() const { return tlas_valid ? tlas : RID(); }
	uint64_t get_tlas_hash() const { return tlas_hash; }
	uint64_t get_tlas_topology_hash() const { return tlas_topology_hash; } // without the instance transforms
	const LocalVector<TLASSource> &get_tlas_sources() const { return tlas_sources_storage; }
	const LocalVector<RendererSceneRender::RealismRTInstance> &get_instances() const { return instances; }
	// Masked-surface alpha programs, for other ray-query passes (set layout as in realism_rt_shadows.glsl).
	RID get_masked_index_buffer() const { return masked_idx_buffer; }
	RID get_masked_uv_buffer() const { return masked_uv_buffer; }
	RID get_masked_record_buffer() const { return masked_record_buffer; }
	Vector<RID> get_masked_textures_rd() const; // MAX_MASK_TEXTURES RD textures (white for unused slots).
	// ies_profiles: (re)builds an IES profile atlas from Realism's table when it changed (r_serial: the table version it
	// holds); returns it, or a white texture when there is no profile. The renderer owns r_atlas.
	static RID update_ies_atlas(RID &r_atlas, uint32_t &r_serial);
	void set_ies_atlas(RID p_atlas) { ies_atlas = p_atlas; }
	RID get_ies_atlas() const { return ies_atlas; }
	static constexpr uint32_t get_max_mask_textures() { return MAX_MASK_TEXTURES; }

	// One-time CPU read-back of a surface's positions (decoded to mesh space) and triangle indices.
	// p_lod: read the indices of Godot LOD p_lod (TLASSource::lod), so primitive IDs of a LOD BLAS match (0 = full detail).
	static bool read_surface_geometry(void *p_surface, LocalVector<Vector3> &r_positions, LocalVector<uint32_t> &r_indices, uint32_t p_lod = 0);

	// Traces, accumulates and denoises the sun visibility for this frame; returns the R16G16 mask
	// (r = visibility) at internal resolution, or RID() when unavailable.
	RID render_sun_shadows(const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, uint32_t p_directional_light_count, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform);

	// rt_local_stochastic (many-light shadows): the scene's local lights for MODE_TRACE_LOCAL, p_count records of
	// p_stride bytes (RealismGI::LocalLight, 96 bytes), uploaded each frame.
	// p_forward_map (optional, p_count entries): each light's (type << 16) | index in the frame's Forward+ omni (0) /
	// spot (1) / area (2) buffer, 0xFFFFFFFF if it isn't in them; needed for rt_local_light_cull.
	// p_identity: a hash of which lights are in the list, in which order (a change resets the tile masks).
	void set_local_lights(const void *p_data, uint32_t p_count, uint32_t p_stride, const uint32_t *p_forward_map = nullptr, uint64_t p_identity = 0);
	// rt_local_light_cull: the Forward+ per-tile light mask written by this frame's render_local_shadows (set 1 binding
	// 49 of the scene shader), or RID() when no mask was written.
	RID get_forward_light_mask() const { return cull_active ? forward_mask_buffer : RID(); }
	// Traces, accumulates and denoises the shadowed / unshadowed ratio of the local lighting (r) at internal
	// resolution; RID() when unavailable or no light was set. Call after render_sun_shadows (it builds the TLAS).
	RID render_local_shadows(const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform);

	const Stats &get_stats() const { return stats; }

	RealismRT() {}
	~RealismRT();
};

} // namespace RendererRD
