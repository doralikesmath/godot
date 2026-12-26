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
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/rendering_server.h"
#include "servers/rendering/rendering_server_globals.h"
#include "servers/rendering/storage/utilities.h"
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
	modes.push_back("\n#define MODE_TRACE_LOCAL\n");
	modes.push_back("\n#define MODE_LIGHT_MASK\n");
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
	probe_buffer = rd->storage_buffer_create(16);
	print_line("Realism RT: ray-traced shadows ready (ray query).");
	return true;
}

RID RealismRT::update_ies_atlas(RID &r_atlas, uint32_t &r_serial) {
	Realism *r = Realism::get_singleton();
	const uint32_t serial = r ? r->get_ies_serial() : 0;
	if (r && serial != r_serial) {
		r_serial = serial;
		RD *rd = RD::get_singleton();
		if (r_atlas.is_valid()) {
			rd->free_rid(r_atlas);
			r_atlas = RID();
		}
		Vector<float> table;
		const int count = r->get_ies_table(table);
		if (count > 0 && table.size() == count * Realism::IES_V_SAMPLES * Realism::IES_H_SAMPLES) {
			RD::TextureFormat tf;
			tf.texture_type = RD::TEXTURE_TYPE_2D;
			tf.format = RD::DATA_FORMAT_R16_SFLOAT;
			tf.width = Realism::IES_V_SAMPLES;
			tf.height = Realism::IES_H_SAMPLES * count;
			tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_CAN_UPDATE_BIT;
			Vector<uint8_t> data;
			data.resize(table.size() * sizeof(uint16_t));
			uint16_t *w = reinterpret_cast<uint16_t *>(data.ptrw());
			for (int i = 0; i < table.size(); i++) {
				w[i] = Math::make_half_float(table[i]);
			}
			r_atlas = rd->texture_create(tf, RD::TextureView(), { data });
		}
		r->set_stat("ies_profiles", double(count));
	}
	return r_atlas.is_valid() ? r_atlas : TextureStorage::get_singleton()->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE);
}

RealismRT::~RealismRT() {
	RD *rd = RD::get_singleton();
	for (KeyValue<uint64_t, BLASEntry> &E : blas_cache) {
		if (E.value.blas.is_valid() && rd->acceleration_structure_is_valid(E.value.blas)) {
			rd->free_rid(E.value.blas); // Not when RD already freed it with its mesh buffers.
		}
		if (E.value.float_vertices.is_valid()) {
			rd->free_rid(E.value.float_vertices);
		}
	}
	blas_cache.clear();
	if (tlas_ring.is_empty() && tlas.is_valid() && rd->acceleration_structure_is_valid(tlas)) {
		rd->free_rid(tlas);
	}
	for (TLASSlot &slot : tlas_ring) {
		if (slot.tlas.is_valid() && rd->acceleration_structure_is_valid(slot.tlas)) {
			rd->free_rid(slot.tlas);
		}
	}
	tlas_ring.clear();
	if (frame_ubo.is_valid()) {
		rd->free_rid(frame_ubo);
	}
	if (probe_buffer.is_valid()) {
		rd->free_rid(probe_buffer);
	}
	for (RID b : { masked_idx_buffer, masked_uv_buffer, masked_record_buffer, local_lights_buffer, light_cull_buffer, forward_mask_buffer, light_map_buffer }) {
		if (b.is_valid()) {
			rd->free_rid(b);
		}
	}
	if (initialized && shader_version.is_valid()) {
		shader.version_free(shader_version);
	}
}

void RealismRT::set_instances(const LocalVector<RendererSceneRender::RealismRTInstance> &p_instances) {
	instances = p_instances;
}

bool RealismRT::material_may_emit(RID p_material) {
	if (p_material.is_null()) {
		return false;
	}
	MaterialStorage *mst = MaterialStorage::get_singleton();
	MaterialStorage::MaterialData *md = mst->material_get_data(p_material, MaterialStorage::SHADER_TYPE_3D);
	using RendererSceneRenderImplementation::SceneShaderForwardClustered;
	const SceneShaderForwardClustered::ShaderData *sd = md ? static_cast<SceneShaderForwardClustered::MaterialData *>(md)->shader_data : nullptr;
	if (sd == nullptr) {
		return false;
	}
	auto param = [&](const char *p_name) -> Variant {
		Variant v = mst->material_get_param(p_material, StringName(p_name));
		return v.get_type() == Variant::NIL && sd->uniforms.has(StringName(p_name)) ? sd->get_default_parameter(StringName(p_name)) : v;
	};
	auto positive = [&](const char *p_name) -> int { // 1 = > 0, 0 = zero, -1 = not a colour / number
		Variant v = param(p_name);
		switch (v.get_type()) {
			case Variant::COLOR: {
				const Color c = v;
				return (c.r > 0.0f || c.g > 0.0f || c.b > 0.0f) ? 1 : 0;
			}
			case Variant::VECTOR3: {
				const Vector3 c = v;
				return (c.x > 0.0f || c.y > 0.0f || c.z > 0.0f) ? 1 : 0;
			}
			case Variant::FLOAT:
			case Variant::INT:
				return float(v) > 0.0f ? 1 : 0;
			default:
				return -1;
		}
	};
	const int explicit_e = positive("realism_gi_emission");
	if (explicit_e >= 0) {
		return explicit_e == 1 && positive("realism_gi_emission_energy") != 0;
	}
	for (const char *n : { "emission", "emission_color", "emissive", "emissive_color" }) {
		if (!sd->uniforms.has(StringName(n))) {
			continue; // a stale value (emission switched off: the shader no longer declares it)
		}
		const int c = positive(n);
		if (c < 0) {
			continue;
		}
		const bool tex = strcmp(n, "emission") == 0 && param("texture_emission").get_type() == Variant::RID && RID(param("texture_emission")).is_valid();
		if (c == 0 && !tex) {
			return false;
		}
		for (const char *en : { "emission_energy", "emission_strength", "emission_multiplier", "emissive_strength" }) {
			if (!sd->uniforms.has(StringName(en))) {
				continue;
			}
			const int k = positive(en);
			if (k >= 0) {
				return k == 1;
			}
		}
		return true;
	}
	return false;
}

RealismRT::SurfaceClass RealismRT::_classify_material(RID p_material, MaskedRecord &r_record, RID &r_texture) const {
	if (p_material.is_null()) {
		return SURFACE_OPAQUE; // Default material.
	}
	MaterialStorage *mst = MaterialStorage::get_singleton();
	MaterialStorage::MaterialData *md = mst->material_get_data(p_material, MaterialStorage::SHADER_TYPE_3D);
	if (md == nullptr) {
		return SURFACE_OPAQUE;
	}
	using RendererSceneRenderImplementation::SceneShaderForwardClustered;
	SceneShaderForwardClustered::MaterialData *fmd = static_cast<SceneShaderForwardClustered::MaterialData *>(md);
	if (fmd->shader_data == nullptr) {
		return SURFACE_OPAQUE;
	}
	const SceneShaderForwardClustered::ShaderData *sd = fmd->shader_data;
	if (sd->uses_alpha_pass()) {
		// rt_transmittance: a blended surface whose material declares realism_transmittance (Color or Vector3, linear,
		// the light it passes at normal incidence; negative = not declared) and optionally realism_transmittance_ior
		// (> 1: the transmittance falls with the Fresnel reflectance at grazing angles where the hit's normal is known)
		// is traced as a transmissive surface: it never blocks, it scales the light passing it.
		if (Realism::get_singleton()->get_param("rt_transmittance", 0.0f) > 0.5f) {
			Variant tv = mst->material_get_param(p_material, StringName("realism_transmittance"));
			if (tv.get_type() == Variant::NIL && sd->uniforms.has(StringName("realism_transmittance"))) {
				tv = sd->get_default_parameter(StringName("realism_transmittance"));
			}
			Vector3 t(-1, -1, -1);
			if (tv.get_type() == Variant::COLOR) {
				const Color c = tv;
				t = Vector3(c.r, c.g, c.b);
			} else if (tv.get_type() == Variant::VECTOR3) {
				t = tv;
			}
			if (t.x >= 0.0f && t.y >= 0.0f && t.z >= 0.0f) {
				Variant iv = mst->material_get_param(p_material, StringName("realism_transmittance_ior"));
				if (iv.get_type() == Variant::NIL && sd->uniforms.has(StringName("realism_transmittance_ior"))) {
					iv = sd->get_default_parameter(StringName("realism_transmittance_ior"));
				}
				r_record.program = ALPHA_PROGRAM_TRANSMIT;
				r_record.p0[0] = MIN(t.x, 1.0f);
				r_record.p0[1] = MIN(t.y, 1.0f);
				r_record.p0[2] = MIN(t.z, 1.0f);
				r_record.p0[3] = (iv.get_type() == Variant::FLOAT || iv.get_type() == Variant::INT) ? MAX(float(iv), 0.0f) : 0.0f;
				return SURFACE_TRANSMISSIVE;
			}
		}
		if (Realism::get_singleton()->get_param("ddgi_emissive", 0.0f) > 0.0f && material_may_emit(p_material)) {
			return SURFACE_EMISSIVE; // A glowing translucent shade: GI rays see its light, the sun passes it.
		}
		// rt_blend_as_mask (default 0): foliage and cut-outs exported as glTF BLEND arrive as alpha with a depth pre-pass
		// (gltf_document.cpp maps BLEND to TRANSPARENCY_ALPHA_DEPTH_PRE_PASS) and were skipped like glass, so a tree cast
		// no ray-traced shadow and was missing from GI, cache and reflection rays. 1: such a surface (depth pre-pass, an
		// albedo texture, no realism_transmittance declared) is traced as masked with the texture alpha x albedo alpha
		// >= 0.5 (alpha_scissor_threshold if set); 2: blocks with probability alpha (per ray). Glass without an albedo
		// texture, and textured panes whose albedo alpha is below the threshold (mode 1), still let the light through.
		const int blend_mask = int(Realism::get_singleton()->get_param("rt_blend_as_mask", 0.0f));
		if (blend_mask > 0 && sd->uses_depth_prepass_alpha && !sd->uniforms.has(StringName("realism_transmittance"))) {
			Variant tex_v = mst->material_get_param(p_material, StringName("texture_albedo"));
			if (tex_v.get_type() == Variant::RID && RID(tex_v).is_valid()) {
				auto bparam = [&](const char *p_name) -> Variant {
					Variant v = mst->material_get_param(p_material, StringName(p_name));
					return v.get_type() == Variant::NIL && sd->uniforms.has(StringName(p_name)) ? sd->get_default_parameter(StringName(p_name)) : v;
				};
				r_record.program = ALPHA_PROGRAM_TEXTURE;
				Variant th = bparam("alpha_scissor_threshold");
				r_record.p0[0] = blend_mask >= 2 ? -1.0f : (th.get_type() == Variant::FLOAT ? CLAMP(float(th), 0.01f, 1.0f) : 0.5f);
				Variant sc = bparam("uv1_scale");
				Variant of = bparam("uv1_offset");
				const Vector3 scale = sc.get_type() == Variant::VECTOR3 ? Vector3(sc) : Vector3(1, 1, 1);
				const Vector3 offset = of.get_type() == Variant::VECTOR3 ? Vector3(of) : Vector3();
				r_record.p0[1] = scale.x;
				r_record.p0[2] = scale.y;
				r_record.p0[3] = offset.x;
				r_record.p1[0] = offset.y;
				Variant alb = bparam("albedo");
				r_record.p1[1] = alb.get_type() == Variant::COLOR ? Color(alb).a : 1.0f;
				r_record.p1[2] = 0.0f;
				r_texture = RID(tex_v);
				return SURFACE_MASKED;
			}
		}
		return SURFACE_SKIP; // Glass and other blended surfaces let the sun through.
	}
	if (!sd->uses_alpha_clip && !sd->uses_discard) {
		return SURFACE_OPAQUE;
	}
	// Alpha-tested or discarding: recognise the alpha program from the material's parameters.
	auto param = [&](const char *p_name) -> Variant {
		Variant v = mst->material_get_param(p_material, StringName(p_name));
		return v.get_type() == Variant::NIL && sd->uniforms.has(StringName(p_name)) ? sd->get_default_parameter(StringName(p_name)) : v;
	};
	// 1. The documented contract (any shader): realism_alpha_program = 1 (texture) with realism_alpha_texture,
	//    realism_alpha_channel (0 = alpha, 1 = red), realism_alpha_threshold (0.5), realism_alpha_uv_scale /
	//    realism_alpha_uv_offset (Vector2); or = 2 (holes on a UV grid) with realism_holes_pitch, realism_holes_radius,
	//    realism_holes_square.
	Variant prog = param("realism_alpha_program");
	if (prog.get_type() == Variant::INT || prog.get_type() == Variant::FLOAT) {
		const int pr = int(prog);
		if (pr == 2) {
			r_record.program = ALPHA_PROGRAM_PERFORATED;
			r_record.p0[0] = MAX(float(param("realism_holes_pitch")), 1e-4f);
			r_record.p0[1] = float(param("realism_holes_radius"));
			r_record.p0[2] = bool(param("realism_holes_square")) ? 1.0f : 0.0f;
			return SURFACE_MASKED;
		}
		Variant at = param("realism_alpha_texture");
		if (pr == 1 && at.get_type() == Variant::RID && RID(at).is_valid()) {
			r_record.program = ALPHA_PROGRAM_TEXTURE;
			Variant th = param("realism_alpha_threshold");
			r_record.p0[0] = (th.get_type() == Variant::FLOAT || th.get_type() == Variant::INT) ? float(th) : 0.5f;
			Variant us = param("realism_alpha_uv_scale");
			Variant uo = param("realism_alpha_uv_offset");
			const Vector2 scale = us.get_type() == Variant::VECTOR2 ? Vector2(us) : Vector2(1, 1);
			const Vector2 offset = uo.get_type() == Variant::VECTOR2 ? Vector2(uo) : Vector2();
			r_record.p0[1] = scale.x;
			r_record.p0[2] = scale.y;
			r_record.p0[3] = offset.x;
			r_record.p1[0] = offset.y;
			r_record.p1[1] = 1.0f;
			r_record.p1[2] = int(param("realism_alpha_channel")) == 1 ? 1.0f : 0.0f;
			r_texture = at;
			return SURFACE_MASKED;
		}
	}
	// 2. Deprecated name detection (kept until apps declare the contract): pitch/radius/square holes; opacity_tex /
	//    albedo_tex alpha; StandardMaterial3D's texture_albedo + alpha_scissor_threshold (not deprecated).
	Variant pitch = param("pitch");
	Variant radius = param("radius");
	if (pitch.get_type() == Variant::FLOAT && radius.get_type() == Variant::FLOAT) {
		r_record.program = ALPHA_PROGRAM_PERFORATED;
		r_record.p0[0] = MAX(float(pitch), 1e-4f);
		r_record.p0[1] = float(radius);
		r_record.p0[2] = bool(param("square")) ? 1.0f : 0.0f;
		return SURFACE_MASKED;
	}
	RID tex;
	bool red = false;
	Variant v_opacity = param("opacity_tex");
	Variant v_albedo = param("albedo_tex");
	Variant v_std = param("texture_albedo");
	if (v_opacity.get_type() == Variant::RID && bool(param("has_opacity"))) {
		tex = v_opacity;
		red = true;
	} else if (v_albedo.get_type() == Variant::RID) {
		tex = v_albedo; // foliage.gdshader: ALPHA = albedo_tex.a, scissor 0.5
	} else if (v_std.get_type() == Variant::RID) {
		tex = v_std; // StandardMaterial3D
	}
	if (tex.is_null()) {
		return SURFACE_OPAQUE; // Unknown discard logic: trace it opaque (counted in masked_unknown).
	}
	r_record.program = ALPHA_PROGRAM_TEXTURE;
	Variant th = param("alpha_scissor_threshold");
	r_record.p0[0] = th.get_type() == Variant::FLOAT ? float(th) : 0.5f;
	Variant sc = param("uv1_scale");
	Variant of = param("uv1_offset");
	Vector3 scale = sc.get_type() == Variant::VECTOR3 ? Vector3(sc) : Vector3(1, 1, 1);
	Vector3 offset = of.get_type() == Variant::VECTOR3 ? Vector3(of) : Vector3();
	r_record.p0[1] = scale.x;
	r_record.p0[2] = scale.y;
	r_record.p0[3] = offset.x;
	r_record.p1[0] = offset.y;
	Variant alb = param("albedo");
	r_record.p1[1] = alb.get_type() == Variant::COLOR ? Color(alb).a : 1.0f;
	r_record.p1[2] = red ? 1.0f : 0.0f;
	r_texture = tex;
	return SURFACE_MASKED;
}

bool RealismRT::_get_masked_geometry(uint64_t p_key, RID p_mesh, int p_surface, MaskedGeometry &r_geometry) {
	MaskedGeometry *g = masked_geometry.getptr(p_key);
	if (g) {
		r_geometry = *g;
		return g->valid;
	}
	// One synchronous read-back per surface: decode UVs and indices on the CPU.
	MaskedGeometry ng;
	const MeshStorage *cms = MeshStorage::get_singleton();
	RenderingServerTypes::SurfaceData sd = cms->mesh_get_surface(p_mesh, p_surface);
	Array arrays = RenderingServer::get_singleton()->mesh_create_arrays_from_surface_data(sd);
	if (arrays.size() == RSE::ARRAY_MAX) {
		PackedVector2Array uv = arrays[RSE::ARRAY_TEX_UV];
		PackedInt32Array idx = arrays[RSE::ARRAY_INDEX];
		PackedVector3Array pos = arrays[RSE::ARRAY_VERTEX];
		if (!uv.is_empty() && uv.size() == pos.size()) {
			ng.idx_offset = masked_idx.size();
			ng.uv_offset = masked_uv.size() / 2;
			if (idx.is_empty()) {
				for (int i = 0; i < pos.size(); i++) {
					masked_idx.push_back(uint32_t(i));
				}
			} else {
				for (int i = 0; i < idx.size(); i++) {
					masked_idx.push_back(uint32_t(idx[i]));
				}
			}
			for (int i = 0; i < uv.size(); i++) {
				masked_uv.push_back(uv[i].x);
				masked_uv.push_back(uv[i].y);
			}
			ng.valid = true;
			masked_dirty = true;
			stats.masked_triangles = masked_idx.size() / 3;
		}
	}
	masked_geometry.insert(p_key, ng);
	r_geometry = ng;
	return ng.valid;
}

void RealismRT::_upload_masked() {
	if (!masked_dirty && masked_idx_buffer.is_valid()) {
		return;
	}
	RD *rd = RD::get_singleton();
	for (RID *b : { &masked_idx_buffer, &masked_uv_buffer, &masked_record_buffer }) {
		if (b->is_valid()) {
			rd->free_rid(*b);
			*b = RID();
		}
	}
	// Never empty: the trace always binds them.
	Vector<uint8_t> idx, uv, rec;
	idx.resize(MAX(masked_idx.size(), 3u) * 4);
	memset(idx.ptrw(), 0, idx.size());
	if (masked_idx.size()) {
		memcpy(idx.ptrw(), masked_idx.ptr(), masked_idx.size() * 4);
	}
	uv.resize(MAX(masked_uv.size(), 2u) * 4);
	memset(uv.ptrw(), 0, uv.size());
	if (masked_uv.size()) {
		memcpy(uv.ptrw(), masked_uv.ptr(), masked_uv.size() * 4);
	}
	rec.resize(MAX(masked_records.size(), 1u) * sizeof(MaskedRecord));
	memset(rec.ptrw(), 0, rec.size());
	if (masked_records.size()) {
		memcpy(rec.ptrw(), masked_records.ptr(), masked_records.size() * sizeof(MaskedRecord));
	}
	masked_idx_buffer = rd->storage_buffer_create(idx.size(), idx);
	masked_uv_buffer = rd->storage_buffer_create(uv.size(), uv);
	masked_record_buffer = rd->storage_buffer_create(rec.size(), rec);
	masked_dirty = false;
}

RID RealismRT::_get_surface_blas(void *p_surface, uint64_t p_format, bool p_opaque, Transform3D &r_decode_xform, uint64_t &r_key, uint32_t &r_lod) {
	r_lod = 0;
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
	// Q3 #15, rt_blas_lod 1: opaque surfaces with at least rt_blas_lod_min_tris triangles use the first Godot LOD with at
	// most rt_blas_lod_ratio of their triangles (fewer BLAS bytes and nodes). Masked surfaces keep full detail (their UV
	// buffers are indexed by the full index buffer's primitive IDs).
	if (p_opaque && ib.is_valid() && icount >= 3) {
		const Realism *rs = Realism::get_singleton();
		if (rs && rs->get_param("rt_blas_lod", 0.0f) > 0.5f && icount / 3 >= uint32_t(rs->get_param("rt_blas_lod_min_tris", 2000.0f))) {
			const uint32_t target = uint32_t(float(icount) * CLAMP(rs->get_param("rt_blas_lod_ratio", 0.25f), 0.01f, 1.0f));
			for (uint32_t k = 1; k <= ms->mesh_surface_get_rt_lod_count(p_surface); k++) {
				RID lib;
				uint32_t lcount = 0;
				if (ms->mesh_surface_get_rt_lod(p_surface, k, lib, lcount) && lcount <= target) {
					ib = lib;
					icount = lcount;
					r_lod = k;
					break;
				}
			}
		}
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
	r_key = key; // Geometry key (shared by the opaque and masked BLAS of a surface).
	if (!p_opaque) {
		key = _fnv64(key, "masked", 6);
	}
	BLASEntry *e = blas_cache.getptr(key);
	if (e) {
		if (e->blas.is_null() || RD::get_singleton()->acceleration_structure_is_valid(e->blas)) {
			e->last_used_frame = frame_counter;
			if (e->decoded) {
				r_decode_xform = Transform3D(); // Built from decoded float positions.
			}
			return e->blas; // (A null entry remembers a failed build.)
		}
		if (e->float_vertices.is_valid()) {
			RD::get_singleton()->free_rid(e->float_vertices);
		}
		blas_cache.erase(key); // Freed by RD together with its mesh buffers (RIDs can be reused): rebuild.
		blas_cache_changed = true;
	}
	// rt_blas_builds_per_frame = N > 0: at most N new BLASes per frame. A scene's first RT frame otherwise builds every
	// surface's BLAS in one command buffer, together with the frame and the GI volume's first full update: the longest
	// GPU submission of a session (boot, layout or style swaps). The rest wait (not cached) and join the TLAS later.
	if (const Realism *rsb = Realism::get_singleton()) {
		const int budget = int(rsb->get_param("rt_blas_builds_per_frame", 128.0f));
		if (budget > 0 && stats.blas_built >= uint32_t(budget)) {
			stats.blas_deferred++;
			return RID();
		}
	}

	RD::AccelerationStructureGeometry g;
	if (p_opaque) {
		g.flags = RD::ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT; // Masked geometry reports candidate hits.
	}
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
	BLASEntry ne;
	ne.last_used_frame = frame_counter;
	ne.lod = r_lod;
	ne.triangles = (ib.is_valid() && icount >= 3) ? icount / 3 : vcount / 3;
	blas_cache_changed = true;
	RID blas = rd->blas_create(Span<RD::AccelerationStructureGeometry>(&g, 1), RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
	if (blas.is_null() && compressed) {
		// The device can't build from unorm16 positions (an optional AS vertex format on Vulkan):
		// decode them once on the CPU and build from float3 (the index buffer stays the mesh's).
		LocalVector<Vector3> pos;
		LocalVector<uint32_t> idx;
		if (read_surface_geometry(p_surface, pos, idx)) {
			Vector<uint8_t> data;
			data.resize(pos.size() * sizeof(Vector3));
			for (uint32_t i = 0; i < pos.size(); i++) {
				float *f = (float *)(data.ptrw() + i * 12);
				f[0] = pos[i].x;
				f[1] = pos[i].y;
				f[2] = pos[i].z;
			}
			ne.float_vertices = rd->vertex_buffer_create(data.size(), data, RD::BUFFER_CREATION_DEVICE_ADDRESS_BIT | RD::BUFFER_CREATION_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT);
			if (ne.float_vertices.is_valid()) {
				g.vertex_buffer = ne.float_vertices;
				g.vertex_stride = 12;
				g.vertex_format = RD::DATA_FORMAT_R32G32B32_SFLOAT;
				blas = rd->blas_create(Span<RD::AccelerationStructureGeometry>(&g, 1), RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
			}
			if (blas.is_valid()) {
				ne.decoded = true;
				r_decode_xform = Transform3D();
				stats.blas_decoded++;
			} else if (ne.float_vertices.is_valid()) {
				rd->free_rid(ne.float_vertices);
				ne.float_vertices = RID();
			}
		}
	}
	if (blas.is_null()) {
		blas_cache.insert(key, ne); // Remember the failure (null BLAS); don't retry every frame.
		return RID();
	}
	rd->blas_build(blas);
	// Q3 #15: a mesh BLAS is built once (rebuilt only when RD frees the mesh buffers), so the scratch buffer RD keeps
	// for rebuilds is dead weight; rt_release_blas_scratch 1 frees it after the build (mobile presets).
	if (Realism *rs = Realism::get_singleton(); rs && rs->get_param("rt_release_blas_scratch", 0.0f) > 0.5f) {
		stats.scratch_released_bytes += rd->acceleration_structure_release_scratch(blas);
	}
	ne.blas = blas;
	blas_cache.insert(key, ne);
	stats.blas_built++;
	return blas;
}

bool RealismRT::read_surface_geometry(void *p_surface, LocalVector<Vector3> &r_positions, LocalVector<uint32_t> &r_indices, uint32_t p_lod) {
	MeshStorage *ms = MeshStorage::get_singleton();
	const uint64_t format = ms->mesh_surface_get_format(p_surface);
	RID vb, ib;
	uint32_t vcount = 0, icount = 0;
	ms->mesh_surface_get_rt_geometry(p_surface, vb, vcount, ib, icount);
	if (p_lod > 0) {
		RID lib;
		uint32_t lcount = 0;
		if (!ms->mesh_surface_get_rt_lod(p_surface, p_lod, lib, lcount)) {
			return false;
		}
		ib = lib;
		icount = lcount;
	}
	if (vb.is_null() || vcount < 3) {
		return false;
	}
	const bool compressed = (format & RSE::ARRAY_FLAG_COMPRESS_ATTRIBUTES);
	const uint32_t stride = compressed ? 8 : 12;
	RD *rd = RD::get_singleton();
	// Positions are the first stream of the vertex buffer (normals/tangents follow).
	Vector<uint8_t> vd = rd->buffer_get_data(vb, 0, vcount * stride);
	if (vd.size() < int64_t(vcount) * stride) {
		return false;
	}
	r_positions.resize(vcount);
	if (compressed) {
		const AABB aabb = ms->mesh_surface_get_aabb(p_surface);
		const uint16_t *src = (const uint16_t *)vd.ptr();
		for (uint32_t i = 0; i < vcount; i++) {
			r_positions[i] = aabb.position + aabb.size * Vector3(src[i * 4 + 0], src[i * 4 + 1], src[i * 4 + 2]) / 65535.0;
		}
	} else {
		memcpy((void *)r_positions.ptr(), vd.ptr(), vcount * 12);
	}
	r_indices.clear();
	if (ib.is_valid() && icount >= 3) {
		const bool index_16 = vcount <= 65536; // MeshStorage's rule.
		Vector<uint8_t> id = rd->buffer_get_data(ib, 0, icount * (index_16 ? 2 : 4));
		if (id.size() < int64_t(icount) * (index_16 ? 2 : 4)) {
			return false;
		}
		r_indices.resize(icount - icount % 3);
		for (uint32_t i = 0; i < r_indices.size(); i++) {
			r_indices[i] = index_16 ? uint32_t(((const uint16_t *)id.ptr())[i]) : ((const uint32_t *)id.ptr())[i];
		}
	} else {
		if (vcount % 3 != 0) {
			return false;
		}
		r_indices.resize(vcount);
		for (uint32_t i = 0; i < vcount; i++) {
			r_indices[i] = i;
		}
	}
	return true;
}

Vector<RID> RealismRT::get_masked_textures_rd() const {
	TextureStorage *ts = TextureStorage::get_singleton();
	RID white = ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE);
	Vector<RID> mtex;
	for (uint32_t i = 0; i < MAX_MASK_TEXTURES; i++) {
		RID t = i < masked_textures.size() ? ts->texture_get_rd_texture(masked_textures[i]) : RID();
		mtex.push_back(t.is_valid() ? t : white);
	}
	return mtex;
}

bool RealismRT::update_scene() {
	if (!is_supported()) {
		return false;
	}
	const uint64_t rframe = RSG::rasterizer ? RSG::rasterizer->get_frame_number() : frame_counter + 1;
	if (rframe == last_update_frame) {
		return tlas_valid;
	}
	last_update_frame = rframe;
	frame_counter++;
	stats.frames = frame_counter;
	_update_scene();
	_upload_masked();
	return tlas_valid;
}

void RealismRT::_update_scene() {
	uint64_t t0 = OS::get_singleton()->get_ticks_usec();
	MeshStorage *ms = MeshStorage::get_singleton();
	stats.instances = instances.size();
	stats.blas_built = 0;
	// After a GPU error, the builds of a discarded command buffer never ran, yet their BLASes are cached as valid: a
	// later ray query would traverse uninitialised memory (the next watchdog hang). Rebuild everything.
	const uint32_t err_epoch = Realism::gpu_error_epoch.load();
	if (err_epoch != gpu_error_epoch_seen) {
		gpu_error_epoch_seen = err_epoch;
		RD *rde = RD::get_singleton();
		for (KeyValue<uint64_t, BLASEntry> &E : blas_cache) {
			if (E.value.blas.is_valid() && rde->acceleration_structure_is_valid(E.value.blas)) {
				rde->free_rid(E.value.blas);
			}
			if (E.value.float_vertices.is_valid()) {
				rde->free_rid(E.value.float_vertices);
			}
		}
		blas_cache.clear();
		blas_cache_changed = true;
		tlas_valid = false;
		gpu_error_resets++;
		print_line(vformat("Realism RT: GPU error reported (epoch %d): rebuilding every acceleration structure.", err_epoch));
	}
	stats.blas_deferred = 0;
	stats.skipped_surfaces = 0;
	stats.masked_surfaces = 0;
	stats.masked_unknown = 0;
	stats.transmissive_surfaces = 0;
	stats.emissive_surfaces = 0;
	const bool emissive_gi = Realism::get_singleton()->get_param("ddgi_emissive", 0.0f) > 0.0f;
	// Non-shadow-casting emitters the reflection / glass rays must see (they cull with MASK_SOLID | MASK_EMISSIVE): all of
	// them with rt_refl_emissive, view-only ones (realism_gi_emission_view_only) always, whatever ddgi_emissive says.
	const bool refl_emissive = Realism::get_singleton()->get_param("rt_refl_emissive", 0.0f) > 0.5f;
	auto view_only = [&](RID p_mat) -> bool {
		if (p_mat.is_null()) {
			return false;
		}
		const Variant vo = MaterialStorage::get_singleton()->material_get_param(p_mat, StringName("realism_gi_emission_view_only"));
		return (vo.get_type() == Variant::BOOL && bool(vo)) || ((vo.get_type() == Variant::INT || vo.get_type() == Variant::FLOAT) && float(vo) > 0.5f);
	};
	stats.tlas_rebuilt = false;
	stats.lod_instances = 0;
	stats.blas_decoded = 0;
	tlas_instances.clear();
	tlas_sources_storage.clear();

	uint64_t h = 14695981039346656037ull;
	uint64_t topology = 14695981039346656037ull; // Same, without the transforms (Q3 #15 refit).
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
			MaskedRecord rec;
			RID mask_tex;
			SurfaceClass cls = _classify_material(mat, rec, mask_tex);
			if (!ri.cast_shadows && cls != SURFACE_TRANSMISSIVE && cls != SURFACE_SKIP && (emissive_gi || refl_emissive || view_only(mat)) && material_may_emit(mat)) {
				cls = SURFACE_EMISSIVE; // ddgi_emissive: a non-shadow-casting emitter (an LED strip, a bulb) for GI rays only
			}
			if (cls == SURFACE_SKIP || (!ri.cast_shadows && cls != SURFACE_TRANSMISSIVE && cls != SURFACE_EMISSIVE)) {
				stats.skipped_surfaces += ri.cast_shadows ? 1 : 0;
				continue; // (Instances without shadows are only here for their transmissive / emissive surfaces.)
			}
			if (cls == SURFACE_EMISSIVE) {
				stats.emissive_surfaces++;
			}
			uint32_t id = OPAQUE_INSTANCE_ID;
			Transform3D decode;
			uint64_t gkey = 0;
			uint32_t lod = 0;
			RID blas;
			if (cls == SURFACE_TRANSMISSIVE) {
				// Never blocks: a non-opaque BLAS whose candidates the transmittance-aware queries scale by.
				blas = _get_surface_blas(surface, ms->mesh_surface_get_format(surface), false, decode, gkey, lod);
				if (blas.is_null()) {
					continue;
				}
				uint64_t rkey = _fnv64(_fnv64(gkey, &mat, sizeof(RID)), rec.p0, sizeof(rec.p0));
				uint32_t *ri_idx = masked_record_index.getptr(rkey);
				if (ri_idx) {
					id = *ri_idx;
				} else {
					id = masked_records.size();
					masked_records.push_back(rec);
					masked_record_index.insert(rkey, id);
					masked_dirty = true;
				}
				stats.transmissive_surfaces++;
			} else if (cls == SURFACE_MASKED) {
				blas = _get_surface_blas(surface, ms->mesh_surface_get_format(surface), false, decode, gkey, lod);
				MaskedGeometry mg;
				if (blas.is_valid() && _get_masked_geometry(gkey, ri.mesh, s, mg)) {
					uint64_t rkey = _fnv64(gkey, &mat, sizeof(RID));
					uint32_t *ri_idx = masked_record_index.getptr(rkey);
					if (ri_idx) {
						id = *ri_idx;
					} else {
						rec.idx_offset = mg.idx_offset;
						rec.uv_offset = mg.uv_offset;
						if (mask_tex.is_valid()) {
							uint32_t *ti = masked_texture_index.getptr(mask_tex);
							if (ti) {
								rec.tex_index = *ti;
							} else if (masked_textures.size() < MAX_MASK_TEXTURES) {
								rec.tex_index = masked_textures.size();
								masked_texture_index.insert(mask_tex, rec.tex_index);
								masked_textures.push_back(mask_tex);
							} else {
								rec.tex_index = 0; // Out of slots: the first texture stands in (logged in stats).
								stats.masked_unknown++;
							}
						}
						id = masked_records.size();
						masked_records.push_back(rec);
						masked_record_index.insert(rkey, id);
						masked_dirty = true;
					}
					stats.masked_surfaces++;
				} else {
					blas = RID(); // No UVs: fall back to the opaque BLAS below.
				}
			} else if (cls == SURFACE_OPAQUE && mat.is_valid()) {
				MaterialStorage::MaterialData *md = MaterialStorage::get_singleton()->material_get_data(mat, MaterialStorage::SHADER_TYPE_3D);
				using RendererSceneRenderImplementation::SceneShaderForwardClustered;
				if (md && static_cast<SceneShaderForwardClustered::MaterialData *>(md)->shader_data &&
						static_cast<SceneShaderForwardClustered::MaterialData *>(md)->shader_data->uses_discard) {
					stats.masked_unknown++;
				}
			}
			if (blas.is_null()) {
				id = OPAQUE_INSTANCE_ID;
				blas = _get_surface_blas(surface, ms->mesh_surface_get_format(surface), true, decode, gkey, lod);
			}
			if (blas.is_null()) {
				stats.skipped_surfaces++;
				continue;
			}
			RD::AccelerationStructureInstance ai;
			ai.transform = ri.transform * decode;
			ai.id = id;
			ai.mask = cls == SURFACE_TRANSMISSIVE ? MASK_TRANSMIT : (cls == SURFACE_EMISSIVE ? MASK_EMISSIVE : MASK_SOLID);
			ai.blas = blas;
			tlas_instances.push_back(ai);
			TLASSource src;
			src.instance = k;
			src.surface = uint32_t(s);
			src.geometry_key = gkey;
			src.material = mat;
			src.surface_ptr = surface;
			src.lod = lod;
			tlas_sources_storage.push_back(src);
			if (lod > 0) {
				stats.lod_instances++;
			}
			h = _fnv64(h, &blas, sizeof(RID));
			h = _fnv64(h, &id, sizeof(uint32_t));
			h = _fnv64(h, &ai.transform, sizeof(Transform3D));
			topology = _fnv64(topology, &blas, sizeof(RID));
			topology = _fnv64(topology, &id, sizeof(uint32_t));
		}
	}
	stats.tlas_instances = tlas_instances.size();

	RD *rd = RD::get_singleton();
	stats.tlas_refit = false;
	// Hang guard: never reuse a TLAS after RD invalidated it (a BLAS it references was rebuilt or freed), nor on a frame
	// where the BLAS cache changed; a stale TLAS would point the GPU at freed acceleration structures.
	const bool force_rebuild_cache = blas_cache_changed || (tlas.is_valid() && rd->acceleration_structure_is_valid(tlas) && rd->acceleration_structure_is_invalidated(tlas));
	const Realism *rs_ring = Realism::get_singleton();
	// rt_tlas_stress = 1 (diagnostics): a full TLAS rebuild every frame, the worst case for a frame that writes the
	// TLAS while the previous frame's passes still read it.
	const bool force_rebuild = force_rebuild_cache || (rs_ring && rs_ring->get_param("rt_tlas_stress", 0.0f) > 0.5f);
	blas_cache_changed = false;
	const uint32_t ring = uint32_t(CLAMP(int(rs_ring ? rs_ring->get_param("rt_tlas_ring", 4.0f) : 0.0f), 0, 8));
	if (ring >= 2 && (h != tlas_hash || !tlas_valid || force_rebuild)) {
		// Ring mode: build into the next slot; the previous TLAS objects stay intact for frames still in flight.
		if (tlas_ring.is_empty()) {
			if (tlas.is_valid() && rd->acceleration_structure_is_valid(tlas)) {
				rd->free_rid(tlas); // The single TLAS of the default mode.
			}
			tlas = RID();
		}
		if (tlas_ring.size() != ring) {
			for (uint32_t i = ring; i < tlas_ring.size(); i++) {
				if (tlas_ring[i].tlas.is_valid() && rd->acceleration_structure_is_valid(tlas_ring[i].tlas)) {
					rd->free_rid(tlas_ring[i].tlas);
				}
			}
			tlas_ring.resize(ring);
			tlas_ring_index = tlas_ring_index % ring;
		}
		tlas_ring_index = (tlas_ring_index + 1) % ring;
		TLASSlot &slot = tlas_ring[tlas_ring_index];
		if (slot.tlas.is_null() || !rd->acceleration_structure_is_valid(slot.tlas) || tlas_instances.size() > slot.capacity) {
			if (slot.tlas.is_valid() && rd->acceleration_structure_is_valid(slot.tlas)) {
				rd->free_rid(slot.tlas);
			}
			slot.capacity = MAX(Math::next_power_of_2(uint32_t(tlas_instances.size())), 64u);
			slot.tlas = rd->tlas_create(slot.capacity, RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
		}
		tlas = slot.tlas;
		tlas_capacity = slot.capacity;
		tlas_allow_update = false;
		tlas_valid = false;
		if (tlas.is_valid() && tlas_instances.size() > 0) {
			tlas_valid = rd->tlas_build(tlas, Span<RD::AccelerationStructureInstance>(tlas_instances.ptr(), tlas_instances.size()), false) == OK;
		}
		tlas_refit_streak = 0;
		tlas_topology_hash = topology;
		tlas_hash = h;
		stats.tlas_rebuilt = true;
		stats.tlas_refit = false;
	} else if (h != tlas_hash || !tlas_valid || force_rebuild) {
		if (!tlas_ring.is_empty()) { // Back from ring mode: keep using the ring's current TLAS object as the single one.
			for (uint32_t i = 0; i < tlas_ring.size(); i++) {
				if (i != tlas_ring_index && tlas_ring[i].tlas.is_valid() && rd->acceleration_structure_is_valid(tlas_ring[i].tlas)) {
					rd->free_rid(tlas_ring[i].tlas);
				}
			}
			tlas_ring.clear();
		}
		const Realism *rs = Realism::get_singleton();
		const bool want_refit = rs && rs->get_param("rt_tlas_refit", 0.0f) > 0.5f;
		if (tlas.is_null() || !rd->acceleration_structure_is_valid(tlas) || tlas_instances.size() > tlas_capacity || want_refit != tlas_allow_update) {
			if (tlas.is_valid() && rd->acceleration_structure_is_valid(tlas)) {
				rd->free_rid(tlas);
			}
			tlas_capacity = MAX(Math::next_power_of_2(uint32_t(tlas_instances.size())), 64u);
			BitField<RD::AccelerationStructureFlagBits> flags = RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT;
			if (want_refit) {
				flags.set_flag(RD::ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT);
			}
			tlas = rd->tlas_create(tlas_capacity, flags);
			tlas_allow_update = want_refit;
			tlas_valid = false;
		}
		// Refit when only transforms changed since a valid build (same BLASes, ids and count); RD falls back to a full
		// build when it can't refit (e.g. a BLAS was rebuilt).
		const uint32_t refit_max = uint32_t(MAX(rs ? rs->get_param("rt_tlas_refit_max", 120.0f) : 120.0f, 0.0f));
		const bool refit = want_refit && tlas_valid && !force_rebuild && topology == tlas_topology_hash && tlas_refit_streak < refit_max;
		tlas_valid = false;
		if (tlas.is_valid() && tlas_instances.size() > 0) {
			tlas_valid = rd->tlas_build(tlas, Span<RD::AccelerationStructureInstance>(tlas_instances.ptr(), tlas_instances.size()), refit) == OK;
		}
		tlas_refit_streak = refit ? tlas_refit_streak + 1 : 0;
		tlas_topology_hash = topology;
		tlas_hash = h;
		stats.tlas_rebuilt = !refit;
		stats.tlas_refit = refit;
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
			if (blas_cache[key].float_vertices.is_valid()) {
				rd->free_rid(blas_cache[key].float_vertices);
			}
			blas_cache.erase(key);
			blas_cache_changed = true;
		}
	}
	stats.blas_count = blas_cache.size();
	stats.blas_triangles = 0;
	for (const KeyValue<uint64_t, BLASEntry> &E : blas_cache) {
		stats.blas_triangles += E.value.blas.is_valid() ? E.value.triangles : 0;
	}
	stats.scene_update_usec = OS::get_singleton()->get_ticks_usec() - t0;
	if (Realism *realism = Realism::get_singleton()) {
		realism->set_stat("rt_instances", stats.instances);
		realism->set_stat("rt_tlas_instances", stats.tlas_instances);
		realism->set_stat("rt_blas_count", stats.blas_count);
		realism->set_stat("rt_blas_built", stats.blas_built);
		realism->set_stat("rt_blas_deferred", stats.blas_deferred);
		realism->set_stat("rt_gpu_error_resets", gpu_error_resets);
		realism->set_stat("rt_blas_decoded", stats.blas_decoded);
		realism->set_stat("rt_blas_triangles", double(stats.blas_triangles));
		realism->set_stat("rt_lod_instances", stats.lod_instances);
		realism->set_stat("rt_scratch_released_mb", double(stats.scratch_released_bytes) / 1048576.0);
		realism->set_stat("rt_skipped_surfaces", stats.skipped_surfaces);
		realism->set_stat("rt_masked_surfaces", stats.masked_surfaces);
		realism->set_stat("rt_masked_unknown", stats.masked_unknown);
		realism->set_stat("rt_transmissive_surfaces", stats.transmissive_surfaces);
		realism->set_stat("rt_emissive_surfaces", stats.emissive_surfaces);
		realism->set_stat("rt_masked_triangles", stats.masked_triangles);
		realism->set_stat("rt_masked_textures", masked_textures.size());
		realism->set_stat("rt_tlas_rebuilt", stats.tlas_rebuilt ? 1.0 : 0.0);
		realism->set_stat("rt_tlas_refit", stats.tlas_refit ? 1.0 : 0.0);
		realism->set_stat("rt_scene_update_cpu_ms", stats.scene_update_usec / 1000.0);
		realism->set_stat("rt_frames", double(stats.frames));
	}
}

void RealismRT::_ensure_buffers(const Ref<RenderSceneBuffersRD> &p_rb, bool p_local) {
	// The sun mask's textures, or the local-light ratio's ("l_" prefix, rt_local_stochastic), created on first use.
	const String prefix = p_local ? "l_" : "";
	if (p_rb->has_texture(RB_SCOPE_REALISM_RT, StringName(prefix + "noisy"))) {
		return;
	}
	const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
	const Size2i size = p_rb->get_internal_size();
	const char *names[] = { "noisy", "history_a", "history_b", "denoise_a", "denoise_b" };
	for (const char *n : names) {
		RID t = p_rb->create_texture(RB_SCOPE_REALISM_RT, StringName(prefix + n), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
		RD::get_singleton()->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1); // depth 0 = invalid history, length 0
	}
}

void RealismRT::set_local_lights(const void *p_data, uint32_t p_count, uint32_t p_stride, const uint32_t *p_forward_map, uint64_t p_identity) {
	RD *rd = RD::get_singleton();
	local_light_count = p_count;
	if (p_count == 0 || p_data == nullptr) {
		local_light_count = 0;
		return;
	}
	if (local_lights_buffer.is_null() || p_count > local_lights_capacity) {
		if (local_lights_buffer.is_valid()) {
			rd->free_rid(local_lights_buffer);
		}
		local_lights_capacity = MAX(Math::next_power_of_2(p_count), 16u);
		local_lights_buffer = rd->storage_buffer_create(local_lights_capacity * p_stride);
	}
	rd->buffer_update(local_lights_buffer, 0, p_count * p_stride, p_data);
	// rt_local_light_cull: the tile masks index this list, so another list (lights added, removed, shown, hidden)
	// starts them over.
	const uint64_t ident = _fnv64(p_identity ^ 0x9e3779b97f4a7c15ull, &p_count, sizeof(p_count));
	if (ident != cull_lights_hash) {
		cull_lights_hash = ident;
		cull_reset = true;
	}
	cull_have_map = p_forward_map != nullptr;
	if (cull_have_map) {
		if (light_map_buffer.is_null() || p_count > light_map_capacity) {
			if (light_map_buffer.is_valid()) {
				rd->free_rid(light_map_buffer);
			}
			light_map_capacity = MAX(Math::next_power_of_2(p_count), 16u);
			light_map_buffer = rd->storage_buffer_create(light_map_capacity * sizeof(uint32_t));
		}
		rd->buffer_update(light_map_buffer, 0, p_count * sizeof(uint32_t), p_forward_map);
	}
}

RID RealismRT::render_sun_shadows(const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, uint32_t p_directional_light_count, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform) {
	return _shadow_mask(false, p_rb, p_depth, p_normal_roughness, p_directional_light_count, p_projection, p_cam_transform, p_prev_projection, p_prev_cam_transform);
}

RID RealismRT::render_local_shadows(const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform) {
	if (local_light_count == 0 || local_lights_buffer.is_null()) {
		return RID();
	}
	return _shadow_mask(true, p_rb, p_depth, p_normal_roughness, 0, p_projection, p_cam_transform, p_prev_projection, p_prev_cam_transform);
}

RID RealismRT::_shadow_mask(bool p_local, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, uint32_t p_directional_light_count, const Projection &p_projection, const Transform3D &p_cam_transform, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform) {
	if (!is_supported() || p_rb.is_null() || p_depth.is_null() || p_normal_roughness.is_null()) {
		return RID();
	}
	if (!update_scene()) {
		return RID();
	}
	_ensure_buffers(p_rb, p_local);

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
	{
		// rt_shadow_nojit 1 (default 0): the previous matrix with this frame's jitter, so a still surface reads its own
		// history texel (sun and local shadows) instead of a bilinear resample every frame under the TAA / MetalFX jitter.
		Projection pp = p_prev_projection;
		if (realism && realism->get_param("rt_shadow_nojit", 0.0f) > 0.5f) {
			pp.columns[2][0] = p_projection.columns[2][0];
			pp.columns[2][1] = p_projection.columns[2][1];
		}
		MaterialStorage::store_camera(pp * Projection(p_prev_cam_transform.affine_inverse()), ubo.prev_world_to_clip);
	}
	rd->buffer_update(frame_ubo, 0, sizeof(FrameUBO), &ubo);

	PushConstant pc = {};
	pc.size[0] = size.x;
	pc.size[1] = size.y;
	pc.frame_index = uint32_t(frame_counter & 0xFFFF);
	pc.spp = uint32_t(CLAMP(realism ? realism->get_param("rt_spp", 1.0f) : 1.0f, 1.0f, 64.0f));
	pc.normal_bias = realism ? realism->get_param("rt_normal_bias", 0.003f) : 0.003f; // 3 mm: best mean sunlit IoU over 17 regions (sweep 0.003-0.02 m)
	pc.temporal_alpha = CLAMP(realism ? realism->get_param("rt_temporal_alpha", 0.15f) : 0.15f, 0.01f, 1.0f);
	if (p_local) {
		// rt_local_spp lights picked (one ray each) per traced pixel and frame; the ratio converges over the history.
		pc.spp = uint32_t(CLAMP(realism ? realism->get_param("rt_local_spp", 1.0f) : 1.0f, 1.0f, 4.0f));
		pc.temporal_alpha = CLAMP(realism ? realism->get_param("rt_local_temporal_alpha", 0.05f) : 0.05f, 0.01f, 1.0f);
		pc.local_count = local_light_count;
		pc.local_near = realism ? realism->get_param("rt_local_near", 0.0f) : 0.0f;
		pc.local_pen_floor_px = realism ? realism->get_param("rt_local_denoise_px", 6.0f) : 6.0f;
		pc.normal_bias = realism ? realism->get_param("rt_local_normal_bias", 0.01f) : 0.01f;
	}
	// rt_local_light_cull (v2; engine default off, on in realtime_high): per 16 px tile, the shadowed lights that the picks found blocked there (and
	// never visible over the last CULL_RING frames) are dropped from the tile, and the Forward+ opaque pass skips them.
	bool cull = false;
	if (p_local) {
		RD *rdl = RD::get_singleton();
		cull = cull_have_map && light_map_buffer.is_valid() && (realism ? realism->get_param("rt_local_light_cull", 0.0f) : 0.0f) > 0.5f;
		const Size2i tiles((size.x + CULL_TILE - 1) / CULL_TILE, (size.y + CULL_TILE - 1) / CULL_TILE);
		if (light_cull_buffer.is_null() || tiles != cull_tiles) {
			for (RID *b : { &light_cull_buffer, &forward_mask_buffer }) {
				if (b->is_valid()) {
					rdl->free_rid(*b);
				}
			}
			const uint32_t nt = uint32_t(tiles.x * tiles.y);
			light_cull_buffer = rdl->storage_buffer_create(nt * CULL_WORDS * (1 + 2 * CULL_RING) * sizeof(uint32_t));
			forward_mask_buffer = rdl->storage_buffer_create((4 + nt * 3 * CULL_WORDS) * sizeof(uint32_t));
			cull_tiles = tiles;
			cull_reset = true;
		}
		// Screen-space masks: a camera cut (rt_local_cull_reset_m metres or rt_local_cull_reset_deg degrees in a frame)
		// starts them over.
		const float cut_m = realism ? realism->get_param("rt_local_cull_reset_m", 0.5f) : 0.5f;
		const float cut_deg = realism ? realism->get_param("rt_local_cull_reset_deg", 15.0f) : 15.0f;
		const Vector3 f0 = -cull_prev_cam.basis.get_column(2).normalized();
		const Vector3 f1 = -p_cam_transform.basis.get_column(2).normalized();
		if (cull_prev_cam.origin.distance_to(p_cam_transform.origin) > cut_m || f0.dot(f1) < Math::cos(Math::deg_to_rad(cut_deg))) {
			cull_reset = true;
		}
		cull_prev_cam = p_cam_transform;
		if (!cull) {
			cull_reset = true;
		}
		pc.local_flags = (cull ? 1u : 0u) | (cull_reset ? 2u : 0u);
		pc.tiles[0] = tiles.x;
		pc.tiles[1] = tiles.y;
		pc.ring = cull_ring;
		pc.explore = CLAMP(realism ? realism->get_param("rt_local_explore", 0.15f) : 0.15f, 0.0f, 1.0f);
	}
	pc.directional_light_count = p_directional_light_count;
	pc.fallback_tan_half = Math::tan(Math::deg_to_rad(realism ? realism->get_param("rt_sun_angle_deg", 0.6f) : 0.6f) * 0.5f);
	pc.denoise_scale = CLAMP(realism ? realism->get_param("rt_denoise_scale", 1.0f) : 1.0f, 0.0f, 16.0f);
	pc.probe[0] = realism ? int32_t(realism->get_param("rt_probe_x", -1.0f)) : -1;
	pc.probe[1] = realism ? int32_t(realism->get_param("rt_probe_y", -1.0f)) : -1;
	// Mobile budget: rt_trace_scale <= 0.75 traces one pixel per 2x2 block (rotated every frame) and the temporal
	// pass upsamples it with depth weights; 1.0 (default) is the full-resolution trace.
	pc.trace_div = (realism ? realism->get_param("rt_trace_scale", 1.0f) : 1.0f) <= 0.75f ? 2 : 1;
	// rt_local_trace_scale (engine-ue 2026-12-24): the many-light trace's own scale; -1 (default) = rt_trace_scale, as
	// before. A sharp sun at rt_trace_scale 1 then needn't also pay for a full-resolution local trace (+0.6 ms on G1).
	if (p_local && realism && realism->get_param("rt_local_trace_scale", -1.0f) > 0.0f) {
		pc.trace_div = realism->get_param("rt_local_trace_scale", -1.0f) <= 0.75f ? 2 : 1;
	}
	// rt_shadow_backface_skip = 1 (sun, default 0): pixels whose normal faces away from the sun get visibility 0
	// without a ray (Godot's lighting gives them no direct sun anyway; not for back-lit transmittance) (bit 8).
	if (!p_local && realism && realism->get_param("rt_shadow_backface_skip", 0.0f) > 0.5f) {
		pc.local_flags |= 0x100u;
	}
	// rt_shadow_nojit (default 0, bit 9): the temporal pass reads the own history texel when the surface has not moved.
	if (realism && realism->get_param("rt_shadow_nojit", 0.0f) > 0.5f) {
		pc.local_flags |= 0x200u;
	}
	// Mobile budget for the filter (the 3 a-trous passes cost more than the trace at 720p on the M5: 2.85 vs 1.80 ms):
	// rt_denoise_taps 25 (5x5, default) or 9 (3x3); rt_denoise_passes 1-3 (steps 1, 2, 4; default 3).
	pc.denoise_radius = (realism ? realism->get_param("rt_denoise_taps", 25.0f) : 25.0f) <= 9.0f ? 1 : 2;
	if (p_local) {
		// rt_local_denoise_taps: 9 (3x3 B-spline, default; three passes still reach +-7 px) or 25 (5x5).
		pc.denoise_radius = (realism ? realism->get_param("rt_local_denoise_taps", 9.0f) : 9.0f) <= 9.0f ? 1 : 2;
	}
	// rt_denoise_skip 1: converged fully lit / umbra pixels whose 4 cross neighbours agree keep their value (bit 8).
	if (realism && realism->get_param("rt_denoise_skip", 0.0f) > 0.5f) {
		pc.denoise_radius |= 0x100;
	}
	// The local-light ratio (many lights, 1 pick per traced pixel) needs the widest filter: rt_local_denoise_passes (3).
	const int denoise_passes = p_local ? CLAMP(int(realism ? realism->get_param("rt_local_denoise_passes", 3.0f) : 3.0f), 1, 3) : CLAMP(int(realism ? realism->get_param("rt_denoise_passes", 3.0f) : 3.0f), 1, 3);
	// rt_shadow_raw = 1 (sun, default 0; engine-ue 2026-12-24): the mask is the trace itself, no temporal or denoise
	// pass, for a temporal upscaler that accumulates the jittered rays (S1: rt_temporal_alpha 1, MetalFX temporal).
	// Only at full trace resolution (trace_div 1); otherwise ignored.
	const bool shadow_raw = !p_local && pc.trace_div == 1 && realism && realism->get_param("rt_shadow_raw", 0.0f) > 0.5f;
	pc.trace_size[0] = (size.x + pc.trace_div - 1) / pc.trace_div;
	pc.trace_size[1] = (size.y + pc.trace_div - 1) / pc.trace_div;
	if (Realism *rs = Realism::get_singleton()) {
		rs->set_stat("rt_trace_width", pc.trace_size[0]);
		rs->set_stat("rt_trace_height", pc.trace_size[1]);
	}

	RID nearest = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();

	const String px = p_local ? "l_" : "";
	RID noisy = p_rb->get_texture(RB_SCOPE_REALISM_RT, StringName(px + "noisy"));
	RID hist_prev = p_rb->get_texture(RB_SCOPE_REALISM_RT, StringName(px + ((frame_counter & 1) ? "history_a" : "history_b")));
	RID hist_cur = p_rb->get_texture(RB_SCOPE_REALISM_RT, StringName(px + ((frame_counter & 1) ? "history_b" : "history_a")));
	{
		// A mask skipped for a frame or more (e.g. the sun's at night) restarts from an empty history.
		uint64_t &last = mask_last_frame[p_local ? 1 : 0];
		if (last != UINT64_MAX && frame_counter > last + 1) {
			rd->texture_clear(hist_prev, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
		last = frame_counter;
	}
	RID den_a = p_rb->get_texture(RB_SCOPE_REALISM_RT, StringName(px + "denoise_a"));
	RID den_b = p_rb->get_texture(RB_SCOPE_REALISM_RT, StringName(px + "denoise_b"));
	const Mode trace_mode = p_local ? MODE_TRACE_LOCAL : MODE_TRACE;

	auto set0 = [&](Mode p_mode) -> RID {
		RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
		RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
		RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
		RD::Uniform u_lights(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 3, LightStorage::get_singleton()->get_directional_light_buffer());
		return cache->get_cache(shader.version_get_shader(shader_version, p_mode), 0, u_depth, u_nr, u_frame, u_lights);
	};

	// Sub-pass timestamps (the frame profile's "Realism RT Shadows" marker, set by the caller, also covers the scene
	// update and TLAS build above): trace, temporal, denoise. Separate compute lists, since RD can't capture a
	// timestamp inside one; the render graph keeps the barriers between them.
	RENDER_TIMESTAMP(p_local ? "Realism RT Local Trace" : "Realism RT Shadows Trace");
	RD::ComputeListID cl = rd->compute_list_begin();

	// 0. rt_local_light_cull: this frame's kept lights per tile and the Forward+ light mask.
	cull_active = false;
	if (p_local && cull) {
		RID sh = shader.version_get_shader(shader_version, MODE_LIGHT_MASK);
		RD::Uniform u_cull(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, light_cull_buffer);
		RD::Uniform u_fwd(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, forward_mask_buffer);
		RD::Uniform u_lights(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, local_lights_buffer);
		RD::Uniform u_map(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, light_map_buffer);
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_LIGHT_MASK]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_LIGHT_MASK), 0);
		rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_cull, u_fwd, u_lights, u_map), 1);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		rd->compute_list_dispatch_threads(cl, pc.tiles[0], pc.tiles[1], 1);
		rd->compute_list_add_barrier(cl);
		cull_active = true;
	}

	// 1. Trace.
	{
		RID sh = shader.version_get_shader(shader_version, trace_mode);
		RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas);
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, noisy);
		RD::Uniform u_midx(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, masked_idx_buffer);
		RD::Uniform u_muv(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, masked_uv_buffer);
		RD::Uniform u_mrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, masked_record_buffer);
		RD::Uniform u_mtex(RD::UNIFORM_TYPE_TEXTURE, 5, get_masked_textures_rd());
		RD::Uniform u_msamp(RD::UNIFORM_TYPE_SAMPLER, 6, mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED));
		rd->compute_list_bind_compute_pipeline(cl, pipelines[trace_mode]);
		rd->compute_list_bind_uniform_set(cl, set0(trace_mode), 0);
		RD::Uniform u_probe(RD::UNIFORM_TYPE_STORAGE_BUFFER, 7, probe_buffer);
		if (p_local) {
			RD::Uniform u_lights(RD::UNIFORM_TYPE_STORAGE_BUFFER, 8, local_lights_buffer);
			RD::Uniform u_cull(RD::UNIFORM_TYPE_STORAGE_BUFFER, 9, light_cull_buffer);
			RD::Uniform u_ies(RD::UNIFORM_TYPE_TEXTURE, 10, ies_atlas.is_valid() ? ies_atlas : TextureStorage::get_singleton()->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE));
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_tlas, u_out, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_probe, u_lights, u_cull, u_ies), 1);
		} else {
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_tlas, u_out, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_probe), 1);
		}
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		rd->compute_list_dispatch_threads(cl, pc.trace_size[0], pc.trace_size[1], 1);
		rd->compute_list_add_barrier(cl);
	}
	rd->compute_list_end();
	if (shadow_raw) {
		RENDER_TIMESTAMP("Realism RT Shadows Raw");
		return noisy;
	}
	RENDER_TIMESTAMP(p_local ? "Realism RT Local Temporal" : "Realism RT Shadows Temporal");
	cl = rd->compute_list_begin();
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
	rd->compute_list_end();
	RENDER_TIMESTAMP(p_local ? "Realism RT Local Denoise" : "Realism RT Shadows Denoise");
	cl = rd->compute_list_begin();
	// 3. Edge-aware a-trous denoise: steps 1, 2, 4 (hist_cur -> den_a -> den_b -> den_a), the first
	// rt_denoise_passes of them; the result is the last pass's output.
	RID denoised = hist_cur;
	{
		RID sh = shader.version_get_shader(shader_version, MODE_DENOISE);
		const int steps[3] = { 1, 2, 4 };
		RID src[3] = { hist_cur, den_a, den_b };
		RID dst[3] = { den_a, den_b, den_a };
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_DENOISE]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_DENOISE), 0);
		const uint32_t base_flags = pc.local_flags & ~4u;
		for (int i = 0; i < denoise_passes; i++) {
			RD::Uniform u_in(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, src[i] }));
			RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, dst[i]);
			RD::Uniform u_trace(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ nearest, noisy }));
			pc.step_size = steps[i];
			// The local ratio's last pass: R_all x k (the kept lights' ratio, rt_local_light_cull).
			pc.local_flags = base_flags | ((p_local && cull && i == denoise_passes - 1) ? 4u : 0u);
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_in, u_out, u_trace), 1);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
			rd->compute_list_add_barrier(cl);
			denoised = dst[i];
		}
	}
	rd->compute_list_end();
	if (p_local && cull) {
		cull_ring = (cull_ring + 1) % CULL_RING;
		cull_reset = false;
	}

	// Debug blocker probe: read back the probed pixel's first shadow ray (stalls; only when asked).
	if (!p_local && pc.probe[0] >= 0 && pc.probe[1] >= 0) {
		Vector<uint8_t> d = rd->buffer_get_data(probe_buffer);
		if (d.size() >= 16) {
			const uint32_t *u = (const uint32_t *)d.ptr();
			Realism *rs = Realism::get_singleton();
			if (rs && u[3] == 1u) {
				uint32_t inst = u[0];
				rs->set_stat("rt_probe_t", inst == 0xFFFFFFFFu ? -1.0 : double(((const float *)u)[2]));
				rs->set_stat("rt_probe_primitive", double(u[1]));
				if (inst != 0xFFFFFFFFu && inst < tlas_sources_storage.size()) {
					uint32_t k = tlas_sources_storage[inst].instance;
					uint32_t surf = tlas_sources_storage[inst].surface;
					uint64_t irid = k < instances.size() ? instances[k].instance.get_id() : 0;
					uint64_t mrid = k < instances.size() ? instances[k].mesh.get_id() : 0;
					// RID ids are 64-bit: published as two 32-bit halves (doubles hold them exactly).
					rs->set_stat("rt_probe_instance_rid_hi", double(irid >> 32));
					rs->set_stat("rt_probe_instance_rid_lo", double(irid & 0xFFFFFFFFu));
					rs->set_stat("rt_probe_mesh_rid_hi", double(mrid >> 32));
					rs->set_stat("rt_probe_mesh_rid_lo", double(mrid & 0xFFFFFFFFu));
					rs->set_stat("rt_probe_surface", double(surf));
					rs->set_stat("rt_probe_masked", tlas_instances[inst].id != OPAQUE_INSTANCE_ID ? 1.0 : 0.0);
				} else {
					rs->set_stat("rt_probe_instance_rid_hi", -1.0);
					rs->set_stat("rt_probe_instance_rid_lo", -1.0);
				}
			}
		}
	}
	return denoised;
}
