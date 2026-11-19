/**************************************************************************/
/*  realism_rt.cpp                                                        */
/**************************************************************************/
/*  Realism POC fork: ray-traced shadows for Forward+ (Metal ray queries). */
/**************************************************************************/

#include "realism_rt.h"

#include "core/os/os.h"
#include "scene_shader_forward_clustered.h"
#include "servers/rendering/realism.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"

using namespace RendererRD;

static _FORCE_INLINE_ uint64_t _fnv64(uint64_t p_h, const void *p_data, size_t p_len) {
	const uint8_t *b = (const uint8_t *)p_data;
	for (size_t i = 0; i < p_len; i++) {
		p_h ^= b[i];
		p_h *= 1099511628211ull;
	}
	return p_h;
}

bool RealismRT::is_supported() {
	if (initialized) {
		return supported;
	}
	initialized = true;
	RD *rd = RD::get_singleton();
	supported = rd->has_feature(RD::SUPPORTS_RAY_QUERY);
	if (!supported) {
		print_line("Realism RT: this rendering device has no ray-query support; rt_shadows stays off.");
		return false;
	}
	Vector<String> modes;
	modes.push_back("\n#define MODE_TRACE\n");
	modes.push_back("\n#define MODE_TEMPORAL\n");
	modes.push_back("\n#define MODE_DENOISE\n");
	shader.initialize(modes);
	shader_version = shader.version_create();
	for (int i = 0; i < MODE_MAX; i++) {
		RID s = shader.version_get_shader(shader_version, i);
		if (s.is_null()) {
			ERR_PRINT("Realism RT: shader mode " + itos(i) + " failed to compile; rt_shadows stays off.");
			supported = false;
			return false;
		}
		pipelines[i] = rd->compute_pipeline_create(s);
	}
	frame_ubo = rd->uniform_buffer_create(sizeof(FrameUBO));
	print_line("Realism RT: ray-traced shadows ready (ray query).");
	return true;
}

RealismRT::~RealismRT() {
	RD *rd = RD::get_singleton();
	for (KeyValue<uint64_t, BLASEntry> &E : blas_cache) {
		if (E.value.blas.is_valid() && rd->acceleration_structure_is_valid(E.value.blas)) {
			rd->free_rid(E.value.blas); // Not when RD already freed it with its mesh buffers.
		}
	}
	blas_cache.clear();
	if (tlas.is_valid() && rd->acceleration_structure_is_valid(tlas)) {
		rd->free_rid(tlas);
	}
	if (frame_ubo.is_valid()) {
		rd->free_rid(frame_ubo);
	}
	if (initialized && shader_version.is_valid()) {
		shader.version_free(shader_version);
	}
}

void RealismRT::set_instances(const LocalVector<RendererSceneRender::RealismRTInstance> &p_instances) {
	instances = p_instances;
}

bool RealismRT::_surface_is_opaque(RID p_material) const {
	if (p_material.is_null()) {
		return true; // Default material.
	}
	MaterialStorage::MaterialData *md = MaterialStorage::get_singleton()->material_get_data(p_material, MaterialStorage::SHADER_TYPE_3D);
	if (md == nullptr) {
		return true;
	}
	using RendererSceneRenderImplementation::SceneShaderForwardClustered;
	SceneShaderForwardClustered::MaterialData *fmd = static_cast<SceneShaderForwardClustered::MaterialData *>(md);
	if (fmd->shader_data == nullptr) {
		return true;
	}
	// Glass and other blended surfaces let the sun through; alpha-scissor foliage is skipped too
	// (no any-hit alpha test yet).
	return !fmd->shader_data->uses_alpha_pass() && !fmd->shader_data->uses_alpha_clip;
}

RID RealismRT::_get_surface_blas(void *p_surface, uint64_t p_format, Transform3D &r_decode_xform) {
	MeshStorage *ms = MeshStorage::get_singleton();
	if (ms->mesh_surface_get_primitive(p_surface) != RSE::PRIMITIVE_TRIANGLES || (p_format & RSE::ARRAY_FLAG_USE_2D_VERTICES)) {
		return RID();
	}
	RID vb, ib;
	uint32_t vcount = 0, icount = 0;
	ms->mesh_surface_get_rt_geometry(p_surface, vb, vcount, ib, icount);
	if (vb.is_null() || vcount < 3) {
		return RID();
	}
	const bool compressed = (p_format & RSE::ARRAY_FLAG_COMPRESS_ATTRIBUTES);
	if (compressed) {
		// Compressed positions are unorm16 within the surface AABB: fold the decode into the instance.
		AABB aabb = ms->mesh_surface_get_aabb(p_surface);
		Vector3 size = aabb.size;
		for (int a = 0; a < 3; a++) {
			size[a] = MAX(size[a], 1e-6); // Keep the instance transform invertible for flat surfaces.
		}
		r_decode_xform = Transform3D(Basis::from_scale(size), aabb.position);
	} else {
		r_decode_xform = Transform3D();
	}

	uint64_t key = _fnv64(14695981039346656037ull, &vb, sizeof(RID));
	key = _fnv64(key, &ib, sizeof(RID));
	BLASEntry *e = blas_cache.getptr(key);
	if (e) {
		if (e->blas.is_null() || RD::get_singleton()->acceleration_structure_is_valid(e->blas)) {
			e->last_used_frame = frame_counter;
			return e->blas; // (A null entry remembers a failed build.)
		}
		blas_cache.erase(key); // Freed by RD together with its mesh buffers (RIDs can be reused): rebuild.
	}

	RD::AccelerationStructureGeometry g;
	g.flags = RD::ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT;
	g.vertex_buffer = vb;
	g.vertex_offset = 0;
	g.vertex_stride = compressed ? 8 : 12;
	g.vertex_count = vcount;
	g.vertex_format = compressed ? RD::DATA_FORMAT_R16G16B16A16_UNORM : RD::DATA_FORMAT_R32G32B32_SFLOAT;
	if (ib.is_valid() && icount >= 3) {
		g.index_buffer = ib;
		g.index_count = icount;
	} else if (vcount % 3 != 0) {
		return RID();
	}
	RD *rd = RD::get_singleton();
	RID blas = rd->blas_create(Span<RD::AccelerationStructureGeometry>(&g, 1), RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
	if (blas.is_null()) {
		blas_cache.insert(key, BLASEntry()); // Remember the failure; don't retry every frame.
		return RID();
	}
	rd->blas_build(blas);
	BLASEntry ne;
	ne.blas = blas;
	ne.last_used_frame = frame_counter;
	blas_cache.insert(key, ne);
	stats.blas_built++;
	return blas;
}

void RealismRT::_update_scene() {
	uint64_t t0 = OS::get_singleton()->get_ticks_usec();
	MeshStorage *ms = MeshStorage::get_singleton();
	stats.instances = instances.size();
	stats.blas_built = 0;
	stats.skipped_surfaces = 0;
	stats.tlas_rebuilt = false;
	tlas_instances.clear();

	uint64_t h = 14695981039346656037ull;
	for (uint32_t k = 0; k < instances.size(); k++) {
		const RendererSceneRender::RealismRTInstance &ri = instances[k];
		int sc = ms->mesh_get_surface_count(ri.mesh);
		for (int s = 0; s < sc; s++) {
			void *surface = ms->mesh_get_surface(ri.mesh, uint32_t(s));
			if (surface == nullptr) {
				continue;
			}
			RID mat = ri.material_override;
			if (mat.is_null() && s < ri.materials.size()) {
				mat = ri.materials[s];
			}
			if (mat.is_null()) {
				mat = ms->mesh_surface_get_material(ri.mesh, s);
			}
			if (!_surface_is_opaque(mat)) {
				stats.skipped_surfaces++;
				continue;
			}
			Transform3D decode;
			RID blas = _get_surface_blas(surface, ms->mesh_surface_get_format(surface), decode);
			if (blas.is_null()) {
				stats.skipped_surfaces++;
				continue;
			}
			RD::AccelerationStructureInstance ai;
			ai.transform = ri.transform * decode;
			ai.id = k;
			ai.mask = 0xFF;
			ai.blas = blas;
			tlas_instances.push_back(ai);
			h = _fnv64(h, &blas, sizeof(RID));
			h = _fnv64(h, &ai.transform, sizeof(Transform3D));
		}
	}
	stats.tlas_instances = tlas_instances.size();

	RD *rd = RD::get_singleton();
	if (h != tlas_hash || !tlas_valid) {
		if (tlas.is_null() || !rd->acceleration_structure_is_valid(tlas) || tlas_instances.size() > tlas_capacity) {
			if (tlas.is_valid() && rd->acceleration_structure_is_valid(tlas)) {
				rd->free_rid(tlas);
			}
			tlas_capacity = MAX(Math::next_power_of_2(uint32_t(tlas_instances.size())), 64u);
			tlas = rd->tlas_create(tlas_capacity, RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
		}
		tlas_valid = false;
		if (tlas.is_valid() && tlas_instances.size() > 0) {
			tlas_valid = rd->tlas_build(tlas, Span<RD::AccelerationStructureInstance>(tlas_instances.ptr(), tlas_instances.size())) == OK;
		}
		tlas_hash = h;
		stats.tlas_rebuilt = true;
	}

	// Drop BLASes of meshes that disappeared (not used for ~10 s at 60 fps).
	if ((frame_counter % 120) == 0) {
		LocalVector<uint64_t> stale;
		for (const KeyValue<uint64_t, BLASEntry> &E : blas_cache) {
			if (E.value.last_used_frame + 600 < frame_counter) {
				stale.push_back(E.key);
			}
		}
		for (uint64_t key : stale) {
			if (blas_cache[key].blas.is_valid() && rd->acceleration_structure_is_valid(blas_cache[key].blas)) {
				rd->free_rid(blas_cache[key].blas);
			}
			blas_cache.erase(key);
		}
	}
	stats.blas_count = blas_cache.size();
	stats.scene_update_usec = OS::get_singleton()->get_ticks_usec() - t0;
	if (Realism *realism = Realism::get_singleton()) {
		realism->set_stat("rt_instances", stats.instances);
		realism->set_stat("rt_tlas_instances", stats.tlas_instances);
		realism->set_stat("rt_blas_count", stats.blas_count);
		realism->set_stat("rt_blas_built", stats.blas_built);
		realism->set_stat("rt_skipped_surfaces", stats.skipped_surfaces);
		realism->set_stat("rt_tlas_rebuilt", stats.tlas_rebuilt ? 1.0 : 0.0);
		realism->set_stat("rt_scene_update_cpu_ms", stats.scene_update_usec / 1000.0);
		realism->set_stat("rt_frames", double(stats.frames));
	}
}

void RealismRT::_ensure_buffers(const Ref<RenderSceneBuffersRD> &p_rb) {
	if (p_rb->has_texture(RB_SCOPE_REALISM_RT, SNAME("noisy"))) {
		return;
	}
	const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	const Size2i size = p_rb->get_internal_size();
	const char *names[] = { "noisy", "history_a", "history_b", "denoise_a", "denoise_b" };
	for (const char *n : names) {
		RID t = p_rb->create_texture(RB_SCOPE_REALISM_RT, StringName(n), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
		RD::get_singleton()->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1); // depth 0 = invalid history, length 0
	}
}

RID RealismRT::render_sun_shadows(const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, uint32_t p_directional_light_count, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform) {
	if (!is_supported() || p_rb.is_null() || p_depth.is_null() || p_normal_roughness.is_null()) {
		return RID();
	}
	frame_counter++;
	stats.frames = frame_counter;
	_update_scene();
	if (!tlas_valid) {
		return RID();
	}
	_ensure_buffers(p_rb);

	RD *rd = RD::get_singleton();
	MaterialStorage *mat_storage = MaterialStorage::get_singleton();
	const Realism *realism = Realism::get_singleton();
	const Size2i size = p_rb->get_internal_size();
	if (Realism *rs = Realism::get_singleton()) {
		rs->set_stat("rt_width", size.x);
		rs->set_stat("rt_height", size.y);
	}

	FrameUBO ubo;
	MaterialStorage::store_camera(p_projection.inverse(), ubo.inv_projection);
	MaterialStorage::store_transform(p_cam_transform, ubo.cam_to_world);
	MaterialStorage::store_camera(p_prev_projection * Projection(p_prev_cam_transform.affine_inverse()), ubo.prev_world_to_clip);
	rd->buffer_update(frame_ubo, 0, sizeof(FrameUBO), &ubo);

	PushConstant pc = {};
	pc.size[0] = size.x;
	pc.size[1] = size.y;
	pc.frame_index = uint32_t(frame_counter & 0xFFFF);
	pc.spp = uint32_t(CLAMP(realism ? realism->get_param("rt_spp", 1.0f) : 1.0f, 1.0f, 64.0f));
	pc.normal_bias = realism ? realism->get_param("rt_normal_bias", 0.02f) : 0.02f;
	pc.temporal_alpha = CLAMP(realism ? realism->get_param("rt_temporal_alpha", 0.15f) : 0.15f, 0.01f, 1.0f);
	pc.directional_light_count = p_directional_light_count;
	pc.fallback_tan_half = Math::tan(Math::deg_to_rad(realism ? realism->get_param("rt_sun_angle_deg", 0.6f) : 0.6f) * 0.5f);
	pc.denoise_scale = CLAMP(realism ? realism->get_param("rt_denoise_scale", 1.0f) : 1.0f, 0.0f, 16.0f);

	RID nearest = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();

	RID noisy = p_rb->get_texture(RB_SCOPE_REALISM_RT, SNAME("noisy"));
	RID hist_prev = p_rb->get_texture(RB_SCOPE_REALISM_RT, (frame_counter & 1) ? SNAME("history_a") : SNAME("history_b"));
	RID hist_cur = p_rb->get_texture(RB_SCOPE_REALISM_RT, (frame_counter & 1) ? SNAME("history_b") : SNAME("history_a"));
	RID den_a = p_rb->get_texture(RB_SCOPE_REALISM_RT, SNAME("denoise_a"));
	RID den_b = p_rb->get_texture(RB_SCOPE_REALISM_RT, SNAME("denoise_b"));

	auto set0 = [&](Mode p_mode) -> RID {
		RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
		RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
		RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
		RD::Uniform u_lights(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 3, LightStorage::get_singleton()->get_directional_light_buffer());
		return cache->get_cache(shader.version_get_shader(shader_version, p_mode), 0, u_depth, u_nr, u_frame, u_lights);
	};

	RD::ComputeListID cl = rd->compute_list_begin();

	// 1. Trace.
	{
		RID sh = shader.version_get_shader(shader_version, MODE_TRACE);
		RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas);
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, noisy);
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_TRACE]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_TRACE), 0);
		rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_tlas, u_out), 1);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
		rd->compute_list_add_barrier(cl);
	}
	// 2. Temporal accumulation.
	{
		RID sh = shader.version_get_shader(shader_version, MODE_TEMPORAL);
		RD::Uniform u_cur(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, noisy }));
		RD::Uniform u_prev(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ linear, hist_prev }));
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 2, hist_cur);
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_TEMPORAL]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_TEMPORAL), 0);
		rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_cur, u_prev, u_out), 1);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
		rd->compute_list_add_barrier(cl);
	}
	// 3. Edge-aware a-trous denoise: steps 1, 2, 4 (hist_cur -> den_a -> den_b -> den_a).
	{
		RID sh = shader.version_get_shader(shader_version, MODE_DENOISE);
		const int steps[3] = { 1, 2, 4 };
		RID src[3] = { hist_cur, den_a, den_b };
		RID dst[3] = { den_a, den_b, den_a };
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_DENOISE]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_DENOISE), 0);
		for (int i = 0; i < 3; i++) {
			RD::Uniform u_in(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, src[i] }));
			RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, dst[i]);
			pc.step_size = steps[i];
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_in, u_out), 1);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
			rd->compute_list_add_barrier(cl);
		}
	}
	rd->compute_list_end();
	return den_a;
}
