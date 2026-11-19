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
		uint32_t skipped_surfaces = 0; // Non-opaque / non-triangle / unsupported surfaces.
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
		float pad[2];
	};

	struct FrameUBO {
		float inv_projection[16];
		float cam_to_world[16];
		float prev_world_to_clip[16];
	};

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

	LocalVector<RendererSceneRender::RealismRTInstance> instances;
	uint64_t frame_counter = 0;
	Stats stats;

	bool _surface_is_opaque(RID p_material) const;
	RID _get_surface_blas(void *p_surface, uint64_t p_format, Transform3D &r_decode_xform);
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
