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
		uint32_t skipped_surfaces = 0; // Blended / non-triangle / unsupported surfaces.
		uint32_t masked_surfaces = 0; // Alpha-tested / discard surfaces traced with an alpha program.
		uint32_t masked_unknown = 0; // Discard surfaces with no recognised alpha program (traced opaque).
		uint32_t masked_triangles = 0; // Triangles in the masked UV/index buffers.
		bool tlas_rebuilt = false;
		uint64_t scene_update_usec = 0; // CPU time of the scene update (BLAS + TLAS recording).
		uint64_t frames = 0;
	};

private:
	enum Mode {
		MODE_TRACE,
		MODE_TEMPORAL,
		MODE_DENOISE,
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
	};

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
	};
	enum SurfaceClass {
		SURFACE_OPAQUE,
		SURFACE_MASKED,
		SURFACE_SKIP, // Blended (glass, sheers): lets the sun through.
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

	struct BLASEntry {
		RID blas;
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
	uint64_t tlas_hash = 0;
	bool tlas_valid = false;
	LocalVector<RD::AccelerationStructureInstance> tlas_instances;
	LocalVector<uint64_t> tlas_instance_source; // (instance index << 16) | surface, per TLAS instance.
	RID probe_buffer; // Debug blocker probe (rt_probe_x / rt_probe_y).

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
	uint64_t frame_counter = 0;
	Stats stats;

	SurfaceClass _classify_material(RID p_material, MaskedRecord &r_record, RID &r_texture) const;
	RID _get_surface_blas(void *p_surface, uint64_t p_format, bool p_opaque, Transform3D &r_decode_xform, uint64_t &r_key);
	bool _get_masked_geometry(uint64_t p_key, RID p_mesh, int p_surface, MaskedGeometry &r_geometry);
	void _upload_masked();
	void _update_scene();
	void _ensure_buffers(const Ref<RenderSceneBuffersRD> &p_rb);

public:
	bool is_supported(); // Lazy init: device ray-query support + shader compiled.
	void set_instances(const LocalVector<RendererSceneRender::RealismRTInstance> &p_instances);

	// Traces, accumulates and denoises the sun visibility for this frame; returns the R16G16 mask
	// (r = visibility) at internal resolution, or RID() when unavailable.
	RID render_sun_shadows(const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, uint32_t p_directional_light_count, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform);

	const Stats &get_stats() const { return stats; }

	RealismRT() {}
	~RealismRT();
};

} // namespace RendererRD
