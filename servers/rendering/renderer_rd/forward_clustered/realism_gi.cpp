/**************************************************************************/
/*  realism_gi.cpp                                                        */
/**************************************************************************/
/*  Realism POC fork: ray-traced dynamic diffuse GI (DDGI probe volume)   */
/*  for Forward+ on ray queries.                                          */
/**************************************************************************/

#include "realism_gi.h"

#include "core/io/file_access.h"
#include "core/object/callable_mp.h"
#include "core/io/image.h"
#include "core/math/random_pcg.h"
#include "core/os/os.h"
#include "scene_shader_forward_clustered.h"
#include "servers/rendering/realism.h"
#include "servers/rendering/renderer_rd/storage_rd/light_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/material_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/mesh_storage.h"
#include "servers/rendering/renderer_rd/storage_rd/texture_storage.h"
#include "servers/rendering/renderer_rd/uniform_set_cache_rd.h"
#include "servers/rendering/rendering_server.h"
#include "servers/rendering/rendering_server_globals.h"
#include "servers/rendering/shader_language.h"
#include "servers/rendering/storage/utilities.h"

using namespace RendererRD;

static float _p(const char *p_name, float p_default) {
	const Realism *rs = Realism::get_singleton();
	return rs ? rs->get_param(StringName(p_name), p_default) : p_default;
}

// The emitter switches for the GI passes (realism_ddgi_data_inc.glsl WC_FLAG_EM_* / TR_OFF; all off by default):
// em_hit 1: world-cache cells store reflected light only, every ray hit adds the emission of the triangle it hit;
// em_tex 1: a hit's emission is its triangle's mean in the emitter table, not the material's whole-texture mean;
// em_nee 1-3: cell updates sample the emitter table (1: light samples + cosine rays, MIS in the resampling; 2: rays
// only; 3: light samples only), em_nee_m light candidates per update (default 4); em_nee forces em_hit;
// gi_tr_off 1 (diagnostic): transmissive surfaces pass the GI rays undimmed.
static uint32_t _em_flags() {
	// em_pixel 1 (default 0): per-pixel direct emitter light at the screen pass (WC_FLAG_EM_PIXEL, bit 18); it needs the
	// cells' emitter split, so it forces em_nee 1 when em_nee is 0.
	const bool px = _p("em_pixel", 0.0f) > 0.5f;
	uint32_t nee = uint32_t(CLAMP(int(_p("em_nee", 0.0f)), 0, 3));
	if (px && nee == 0) {
		nee = 1;
	}
	const uint32_t m = uint32_t(CLAMP(int(_p("em_nee_m", 4.0f)), 0, 63));
	return ((_p("em_hit", 0.0f) > 0.5f || nee > 0) ? 64u : 0u) | (_p("em_tex", 0.0f) > 0.5f ? 128u : 0u) | (_p("gi_tr_off", 0.0f) > 0.5f ? 256u : 0u) | (nee << 9) | (nee > 0 ? (m << 11) : 0u) | (px ? (1u << 18) : 0u);
}

// em_px_acc (debug, default 0): float running sums of the raw per-pixel emitter term (realism_rt_reflections.glsl
// em_px_acc_a / _b) at the trace resolution, restarted when the value of em_px_acc changes (give each config its own
// value); with REALISM_EMPX_DUMP=<prefix> all three are written every 300 frames to <prefix><value>_a.exr / _b.exr / _c.exr
// (c: the raw pixel term's luminance and its square, for its frame-to-frame variance).
void RealismGI::_em_px_acc_prepare(const Size2i &p_size) {
	RD *rd = RD::get_singleton();
	const float v = _p("em_px_acc", 0.0f);
	const Size2i want = v > 0.5f ? p_size : Size2i(1, 1);
	if (em_px_acc[0].is_null() || em_px_acc_size != want || v != em_px_acc_value) {
		for (RID &t : em_px_acc) {
			if (t.is_valid()) {
				rd->free_rid(t);
			}
			RD::TextureFormat tf;
			tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT;
			tf.width = want.x;
			tf.height = want.y;
			tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
			t = rd->texture_create(tf, RD::TextureView());
			rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
		em_px_acc_size = want;
		em_px_acc_value = v;
		em_px_acc_frames = 0;
	}
	if (v <= 0.5f) {
		return;
	}
	em_px_acc_frames++;
	const String dump = OS::get_singleton()->get_environment("REALISM_EMPX_DUMP");
	if (!dump.is_empty() && (em_px_acc_frames % 300u) == 0u) {
		static const char *sfx[5] = { "_a.exr", "_b.exr", "_c.exr", "_f.exr", "_h.exr" };
		for (int i = 0; i < 5; i++) {
			const String path = dump + itos(int64_t(v)) + sfx[i];
			Vector<uint8_t> d = rd->texture_get_data(em_px_acc[i], 0);
			if (d.size() != want.x * want.y * 16) {
				ERR_PRINT(vformat("Realism EMPX_ACC: readback of %s returned %d bytes, expected %d; not written.", path, d.size(), want.x * want.y * 16));
				continue;
			}
			Ref<Image> im = Image::create_from_data(want.x, want.y, false, Image::FORMAT_RGBAF, d);
			const Error err = im->save_exr(path, false);
			if (err != OK) {
				ERR_PRINT(vformat("Realism EMPX_ACC: save_exr(%s) failed (error %d).", path, int(err)));
				continue;
			}
			print_line(vformat("Realism EMPX_ACC dump %s after %d frames (%dx%d)", path.get_file(), em_px_acc_frames, want.x, want.y));
		}
	}
}

static uint32_t _encode_oct(Vector3 p_n) {
	// Octahedral snorm16x2, the inverse of oct_to_vec3() in oct_inc.glsl.
	float l1 = Math::abs(p_n.x) + Math::abs(p_n.y) + Math::abs(p_n.z);
	if (l1 < 1e-20f) {
		p_n = Vector3(0, 1, 0);
		l1 = 1.0f;
	}
	p_n /= l1;
	Vector2 o(p_n.x, p_n.y);
	if (p_n.z < 0.0f) {
		o = Vector2((1.0f - Math::abs(p_n.y)) * (p_n.x >= 0.0f ? 1.0f : -1.0f), (1.0f - Math::abs(p_n.x)) * (p_n.y >= 0.0f ? 1.0f : -1.0f));
	}
	int x = CLAMP(int(Math::round(o.x * 32767.0f)), -32767, 32767);
	int y = CLAMP(int(Math::round(o.y * 32767.0f)), -32767, 32767);
	return uint32_t(uint16_t(int16_t(x))) | (uint32_t(uint16_t(int16_t(y))) << 16);
}

static void _store_basis(const Basis &p_basis, float *r_mat4) {
	MaterialStorage::store_transform(Transform3D(p_basis, Vector3()), r_mat4);
}

bool RealismGI::is_supported() {
	if (initialized) {
		return supported;
	}
	initialized = true;
	RD *rd = RD::get_singleton();
	supported = rd->has_feature(RD::SUPPORTS_RAY_QUERY);
	if (!supported) {
		print_line("Realism GI: this rendering device has no ray-query support; rt_gi stays off.");
		return false;
	}
	Vector<String> modes;
	modes.push_back("\n#define MODE_TRACE\n");
	modes.push_back("\n#define MODE_BLEND_IRRADIANCE\n");
	modes.push_back("\n#define MODE_BLEND_DISTANCE\n");
	modes.push_back("\n#define MODE_RELOCATE\n");
	modes.push_back("\n#define MODE_WC_SCAN\n");
	modes.push_back("\n#define MODE_WC_ARGS\n");
	modes.push_back("\n#define MODE_WC_UPDATE\n");
	modes.push_back("\n#define MODE_WC_FILTER\n");
	shader.initialize(modes, octmap_array ? "\n#define USE_RADIANCE_OCTMAP_ARRAY\n" : "");
	shader_version = shader.version_create();
	for (int i = 0; i < MODE_MAX; i++) {
		RID s = shader.version_get_shader(shader_version, i);
		if (s.is_null()) {
			ERR_PRINT("Realism GI: shader mode " + itos(i) + " failed to compile; rt_gi stays off.");
			supported = false;
			return false;
		}
		pipelines[i] = rd->compute_pipeline_create(s);
	}
	params_ubo = rd->uniform_buffer_create(sizeof(ParamsUBO));
	Vector<uint8_t> zero;
	zero.resize(sizeof(GIRecord));
	memset(zero.ptrw(), 0, zero.size());
	normals_buffer = rd->storage_buffer_create(zero.size(), zero);
	normals_capacity = zero.size() / 4;
	records_buffer = rd->storage_buffer_create(zero.size(), zero);
	records_capacity = 1;
	{ // ddgi_lightmap_hits stand-ins: one "no lightmap" record, one triangle.
		LMRecord none;
		Vector<uint8_t> lr;
		lr.resize(sizeof(LMRecord));
		memcpy(lr.ptrw(), &none, sizeof(LMRecord));
		lm_records_buffer = rd->storage_buffer_create(lr.size(), lr);
		lm_records_capacity = 1;
		Vector<uint8_t> lt;
		lt.resize(16);
		memset(lt.ptrw(), 0, lt.size());
		lm_tris_buffer = rd->storage_buffer_create(lt.size(), lt);
		lm_tris_capacity = 4;
		HMRecord hnone; // rt_ref_mode hit-material stand-ins
		Vector<uint8_t> hr;
		hr.resize(sizeof(HMRecord));
		memcpy(hr.ptrw(), &hnone, sizeof(HMRecord));
		hm_records_buffer = rd->storage_buffer_create(hr.size(), hr);
		hm_records_capacity = 1;
		Vector<uint8_t> ht;
		ht.resize(HM_TRI_UINTS * 4);
		memset(ht.ptrw(), 0, ht.size());
		hm_tris_buffer = rd->storage_buffer_create(ht.size(), ht);
		hm_tris_capacity = HM_TRI_UINTS;
		Vector<uint8_t> eb; // rt_ref_emitters: the header element alone (count 0)
		eb.resize(sizeof(EmTri));
		memset(eb.ptrw(), 0, eb.size());
		em_buffer = rd->storage_buffer_create(eb.size(), eb);
		em_capacity = 1;
		Vector<uint8_t> sb; // the sky table (33 + 2 x 64 x 32 floats), zero = no sky until the first build
		sb.resize((33 + 2 * 64 * 32) * sizeof(float));
		memset(sb.ptrw(), 0, sb.size());
		sky_buffer = rd->storage_buffer_create(sb.size(), sb);
		// lg_mode stand-ins: no clusters, a grid without slots (lg_bind returns at once).
		Vector<uint8_t> lc;
		lc.resize(3 * 4 * sizeof(float));
		memset(lc.ptrw(), 0, lc.size());
		lg_clusters_buffer = rd->storage_buffer_create(lc.size(), lc);
		lg_clusters_capacity = 1;
		Vector<uint8_t> lgt0;
		lgt0.resize(2 * sizeof(uint32_t));
		memset(lgt0.ptrw(), 0, lgt0.size());
		lg_tri_buffer = rd->storage_buffer_create(lgt0.size(), lgt0);
		lg_tri_capacity = 1;
		Vector<uint8_t> lgd;
		lgd.resize(16 * sizeof(uint32_t));
		memset(lgd.ptrw(), 0, lgd.size());
		lg_grid_buffer = rd->storage_buffer_create(lgd.size(), lgd);
		lg_slots = 0;
	}
	_wc_buffers(8, 1, 1); // World cache stand-ins (one bucket) until wc_enable.
	print_line("Realism GI: DDGI probe volume ready (ray query).");
	return true;
}

RealismGI::~RealismGI() {
	RD *rd = RD::get_singleton();
	_free_volume();
	for (RID b : { params_ubo, records_buffer, normals_buffer, local_lights_buffer, wc_keys, wc_cells, wc_list, wc_count, lm_records_buffer, lm_tris_buffer, hm_records_buffer, hm_tris_buffer, em_buffer, sky_buffer, em_px_acc[0], em_px_acc[1], em_px_acc[2], em_px_acc[3], em_px_acc[4], fg_dummy32, fg_dummy16, lg_clusters_buffer, lg_tri_buffer, lg_grid_buffer }) {
		if (b.is_valid()) {
			rd->free_rid(b);
		}
	}
	if (initialized && shader_version.is_valid()) {
		shader.version_free(shader_version);
	}
	if (refl_frame_ubo.is_valid()) {
		rd->free_rid(refl_frame_ubo);
	}
	if (gx_count_buffer.is_valid()) {
		rd->free_rid(gx_count_buffer);
	}
	if (sp_probe_buffer.is_valid()) {
		rd->free_rid(sp_probe_buffer);
	}
	if (refl_initialized && refl_version.is_valid()) {
		refl_shader.version_free(refl_version);
	}
	if (ao_frame_ubo.is_valid()) {
		rd->free_rid(ao_frame_ubo);
	}
	if (ao_initialized && ao_version.is_valid()) {
		ao_shader.version_free(ao_version);
	}
}

void RealismGI::_free_volume() {
	RD *rd = RD::get_singleton();
	for (RID *t : { &irradiance_atlas, &distance_atlas, &probe_data, &ray_data, &probe_list_buffer }) {
		if (t->is_valid()) {
			rd->free_rid(*t);
			*t = RID();
		}
	}
	ready = false;
}

// World radiance cache buffers: p_capacity slots (a multiple of the bucket size, 8), a relight list of p_visible + p_other
// entries. Cleared on (re)allocation: every slot empty.
void RealismGI::_wc_buffers(uint32_t p_capacity, uint32_t p_visible, uint32_t p_other) {
	p_capacity = MAX((p_capacity + 7u) & ~7u, 8u);
	const uint32_t list = MAX(p_visible + p_other, 1u);
	if (wc_keys.is_valid() && p_capacity == wc_capacity && list == wc_list_capacity && p_visible == wc_list_visible) {
		return;
	}
	RD *rd = RD::get_singleton();
	for (RID *b : { &wc_keys, &wc_cells, &wc_list, &wc_count }) {
		if (b->is_valid()) {
			rd->free_rid(*b);
			*b = RID();
		}
	}
	wc_keys = rd->storage_buffer_create(p_capacity * 4u);
	rd->buffer_clear(wc_keys, 0, p_capacity * 4u);
	wc_cells = rd->storage_buffer_create(p_capacity * WC_CELL_BYTES);
	rd->buffer_clear(wc_cells, 0, p_capacity * WC_CELL_BYTES);
	wc_list = rd->storage_buffer_create(list * 4u);
	Vector<uint8_t> zero;
	zero.resize(64);
	memset(zero.ptrw(), 0, zero.size());
	wc_count = rd->storage_buffer_create(64, zero, RD::STORAGE_BUFFER_USAGE_DISPATCH_INDIRECT);
	wc_capacity = p_capacity;
	wc_list_capacity = list;
	wc_list_visible = p_visible;
	if (p_capacity > 8u) {
		print_line(vformat("Realism GI: world radiance cache %d slots (%.1f MB), relight list %d + %d.", p_capacity, double(p_capacity) * (WC_CELL_BYTES + 4.0) / 1048576.0, p_visible, p_other));
	}
}

AABB RealismGI::_scene_bounds(RealismRT *p_rt) const {
	// The volume's box when the app doesn't set one (ddgi_bounds_set != 1): the union of the RT
	// instances' world AABBs, leaving out anything larger than ddgi_auto_max_extent on a side
	// (ground planes, terrain, sky geometry). Recomputed whenever the TLAS changes: no baked data.
	const float max_extent = _p("ddgi_auto_max_extent", 30.0f);
	MeshStorage *ms = MeshStorage::get_singleton();
	AABB box;
	bool first = true;
	for (const RendererSceneRender::RealismRTInstance &ri : p_rt->get_instances()) {
		AABB a = ri.transform.xform(ms->mesh_get_aabb(ri.mesh, RID()));
		if (a.size.x > max_extent || a.size.y > max_extent || a.size.z > max_extent) {
			continue;
		}
		box = first ? a : box.merge(a);
		first = false;
	}
	return first ? AABB(Vector3(-1, -1, -1), Vector3(2, 2, 2)) : box.grow(0.25f);
}

void RealismGI::_update_grid(RealismRT *p_rt) {
	Vector3 mn, mx;
	if (_p("ddgi_bounds_set", 0.0f) > 0.5f) { // Set by the app (e.g. the building's own AABB).
		mn = Vector3(_p("ddgi_min_x", 0.0f), _p("ddgi_min_y", 0.0f), _p("ddgi_min_z", 0.0f));
		mx = Vector3(_p("ddgi_max_x", 1.0f), _p("ddgi_max_y", 1.0f), _p("ddgi_max_z", 1.0f));
	} else {
		if (p_rt->get_tlas_hash() != bounds_tlas_hash) {
			bounds_tlas_hash = p_rt->get_tlas_hash();
			scene_bounds = _scene_bounds(p_rt);
		}
		mn = scene_bounds.position;
		mx = scene_bounds.get_end();
		// Snap the auto-fit box outward to the spacing: an object moving near the edge (a TLAS change) only moves
		// the volume when it crosses a whole cell, not every frame.
		const float snap = MAX(_p("ddgi_spacing", 0.75f), 0.1f);
		for (int a = 0; a < 3; a++) {
			mn[a] = Math::floor(mn[a] / snap) * snap;
			mx[a] = Math::ceil(mx[a] / snap) * snap;
		}
	}
	float sp = MAX(_p("ddgi_spacing", 0.75f), 0.1f);
	// ddgi_probe_budget = N > 0: the finest spacing between ddgi_spacing_min (0.5 m) and ddgi_spacing (now a maximum),
	// in 5 cm steps, whose grid has at most N probes. A small scene (a room) gets a dense grid for the probe count a
	// large one (a house) already pays at ddgi_spacing: coarse probes, half a cell away from thin walls, leak light
	// through them and see the room from the wrong vantage point (the CC0 test room renders at 1.5x Cycles with 1 m
	// probes and 0.2 m walls, 1.2x with 0.5 m).
	const float probe_budget = _p("ddgi_probe_budget", 0.0f);
	if (probe_budget > 0.0f && _p("ddgi_spacing_y", -1.0f) < 0.0f) {
		const float sp_min = CLAMP(_p("ddgi_spacing_min", 0.5f), 0.1f, sp);
		for (int k = 0; sp_min + 0.05f * k < sp - 1e-4f; k++) {
			const float s = sp_min + 0.05f * k;
			int64_t n = 1;
			for (int a = 0; a < 3; a++) {
				n *= CLAMP(int64_t(Math::ceil(MAX(mx[a] - mn[a], 0.0f) / s)) + 1, int64_t(2), int64_t(256));
			}
			if (n <= int64_t(probe_budget)) {
				sp = s;
				break;
			}
		}
	}
	Vector3 spacing(sp, MAX(_p("ddgi_spacing_y", sp), 0.1f), sp);
	Vector3i counts;
	for (int pass = 0; pass < 8; pass++) {
		for (int a = 0; a < 3; a++) {
			counts[a] = CLAMP(int(Math::ceil(MAX(mx[a] - mn[a], 0.0f) / spacing[a])) + 1, 2, 256);
		}
		const int64_t n = int64_t(counts.x) * counts.y * counts.z;
		if (n <= int64_t(_p("ddgi_max_probes", 16384.0f))) {
			break;
		}
		spacing *= float(Math::pow(double(n) / double(_p("ddgi_max_probes", 16384.0f)), 1.0 / 3.0)) * 1.01f; // Too many probes: coarser grid.
	}
	int r = CLAMP(int(_p("ddgi_rays", 128.0f)), 32, MAX_RAYS);
	int fr = CLAMP(int(_p("ddgi_fixed_rays", 32.0f)), 0, r - 16);

	uint64_t h = 14695981039346656037ull;
	auto mix = [&](const void *p_data, size_t p_len) {
		for (size_t i = 0; i < p_len; i++) {
			h = (h ^ ((const uint8_t *)p_data)[i]) * 1099511628211ull;
		}
	};
	mix(&mn, sizeof(mn));
	mix(&spacing, sizeof(spacing));
	mix(&counts, sizeof(counts));
	mix(&r, sizeof(r));
	mix(&fr, sizeof(fr));
	const uint32_t em_bits = _em_flags();
	mix(&em_bits, sizeof(em_bits));
	const uint32_t err_epoch = Realism::gpu_error_epoch.load();
	if (err_epoch != gpu_error_epoch_seen) { // A failed command buffer may have left the atlases half written.
		gpu_error_epoch_seen = err_epoch;
		grid_hash = 0;
	}
	if (h == grid_hash && (irradiance_atlas.is_valid() || total_probes == 0)) {
		return;
	}
	grid_hash = h;
	_free_volume();
	grid_origin = mn;
	grid_spacing = spacing;
	grid_counts = counts;
	rays = r;
	fixed_rays = fr;
	total_probes = uint32_t(counts.x) * uint32_t(counts.y) * uint32_t(counts.z);
	if (total_probes > 16384) { // The ray image has one row per probe.
		ERR_PRINT(vformat("Realism GI: %d probes is over the 16384 limit; raise ddgi_spacing or shrink the bounds.", total_probes));
		total_probes = 0;
		return;
	}
	probes_per_row = 64;
	const int rows = int((total_probes + probes_per_row - 1) / probes_per_row);

	RD *rd = RD::get_singleton();
	auto make = [&](RD::DataFormat p_format, int p_w, int p_h, const Color &p_clear) -> RID {
		RD::TextureFormat tf;
		tf.texture_type = RD::TEXTURE_TYPE_2D;
		tf.format = p_format;
		tf.width = p_w;
		tf.height = p_h;
		tf.usage_bits = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
		RID t = rd->texture_create(tf, RD::TextureView());
		rd->texture_clear(t, p_clear, 0, 1, 0, 1);
		return t;
	};
	irradiance_atlas = make(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, probes_per_row * (IRRADIANCE_INTERIOR + 2), rows * (IRRADIANCE_INTERIOR + 2), Color(0, 0, 0, 0));
	distance_atlas = make(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, // rg = mean, mean^2 (RGBA: read-write on Metal)
			probes_per_row * (DISTANCE_INTERIOR + 2), rows * (DISTANCE_INTERIOR + 2), Color(0, 0, 0, 0));
	probe_data = make(RD::DATA_FORMAT_R32G32B32A32_SFLOAT, probes_per_row, rows, Color(0, 0, 0, 1)); // Active, no offset.
	ray_data = make(RD::DATA_FORMAT_R16G16B16A16_SFLOAT, rays, int(total_probes), Color(0, 0, 0, 0));
	probe_list_buffer = rd->storage_buffer_create(total_probes * sizeof(uint32_t));
	frames_since_reset = 0;
	print_line(vformat("Realism GI: probe grid %dx%dx%d = %d probes, spacing %.2f m, %d rays (%d fixed), box %s - %s (%s).", counts.x, counts.y, counts.z, total_probes, spacing.x, rays, fixed_rays, mn, mn + Vector3(counts.x - 1, counts.y - 1, counts.z - 1) * spacing, _p("ddgi_bounds_set", 0.0f) > 0.5f ? "app" : "scene"));
}

Color RealismGI::_texture_mean(RID p_texture) {
	if (const Color *c = texture_mean.getptr(p_texture)) {
		return *c;
	}
	Color mean(0.5, 0.5, 0.5);
	TextureStorage *ts = TextureStorage::get_singleton();
	if (p_texture.is_valid() && ts->owns_texture(p_texture)) {
		Ref<Image> img = ts->texture_2d_get(p_texture);
		if (img.is_valid() && !img->is_empty()) {
			Ref<Image> m;
			if (img->has_mipmaps()) {
				int mip = 0;
				for (int i = 0; i <= img->get_mipmap_count(); i++) {
					int64_t ofs, size;
					int w, h;
					img->get_mipmap_offset_size_and_dimensions(i, ofs, size, w, h);
					mip = i;
					if (MAX(w, h) <= 64) {
						break;
					}
				}
				int64_t ofs, size;
				int w, h;
				img->get_mipmap_offset_size_and_dimensions(mip, ofs, size, w, h);
				m = Image::create_from_data(w, h, false, img->get_format(), img->get_data().slice(ofs, ofs + size));
			} else {
				m = Image::create_from_data(img->get_width(), img->get_height(), false, img->get_format(), img->get_data());
			}
			if (m.is_valid() && m->is_compressed()) {
				m->decompress();
			}
			if (m.is_valid() && !m->is_compressed() && !m->is_empty()) {
				if (MAX(m->get_width(), m->get_height()) > 64) {
					m->resize(MIN(m->get_width(), 64), MIN(m->get_height(), 64), Image::INTERPOLATE_BILINEAR);
				}
				Color sum(0, 0, 0, 0);
				const int w = m->get_width();
				const int h = m->get_height();
				for (int y = 0; y < h; y++) {
					for (int x = 0; x < w; x++) {
						Color c = m->get_pixel(x, y).srgb_to_linear(); // Albedo textures are sRGB-encoded.
						sum.r += c.r;
						sum.g += c.g;
						sum.b += c.b;
					}
				}
				const float n = float(MAX(w * h, 1));
				mean = Color(sum.r / n, sum.g / n, sum.b / n);
			}
		}
	}
	texture_mean.insert(p_texture, mean);
	stats.textures = texture_mean.size();
	return mean;
}

RealismGI::MaterialInfo RealismGI::_material_info(RID p_material) {
	// Diffuse albedo seen by GI / reflection rays, from the material's parameters (no knowledge of particular
	// shaders). In order:
	//  1. an explicit `realism_gi_albedo` param (Color or vec3, linear unless the uniform is source_color), which
	//     any material or app can set (RenderingServer.material_set_param) for shaders the rules below can't read;
	//  2. StandardMaterial3D / ORMMaterial3D: albedo x mean(texture_albedo) x (1 - metallic);
	//  3. any other shader: the first colour among albedo / albedo_color / base_color / color / tint (white if none)
	//     x the mean of the first texture among texture_albedo / albedo_texture / albedo_tex / base_color_texture /
	//     main_texture (white if none) x albedo_multiplier / albedo_mul (1);
	//  4. otherwise grey 0.5 (counted in gi_materials_unknown).
	if (const MaterialInfo *mi = material_info.getptr(p_material)) {
		return *mi;
	}
	MaterialInfo info;
	info.albedo = Color(0.8, 0.8, 0.8); // Godot's default material.
	info.known = p_material.is_null();
	MaterialStorage *mst = MaterialStorage::get_singleton();
	using RendererSceneRenderImplementation::SceneShaderForwardClustered;
	const SceneShaderForwardClustered::ShaderData *sd = nullptr;
	if (p_material.is_valid()) {
		MaterialStorage::MaterialData *md = mst->material_get_data(p_material, MaterialStorage::SHADER_TYPE_3D);
		if (md) {
			sd = static_cast<SceneShaderForwardClustered::MaterialData *>(md)->shader_data;
		}
	}
	if (sd) {
		info.two_sided = sd->cull_mode == RSE::CULL_MODE_DISABLED;
		auto has = [&](const char *p_name) { return sd->uniforms.has(StringName(p_name)); };
		auto param = [&](const char *p_name) -> Variant {
			Variant v = mst->material_get_param(p_material, StringName(p_name));
			return v.get_type() == Variant::NIL && sd->uniforms.has(StringName(p_name)) ? sd->get_default_parameter(StringName(p_name)) : v;
		};
		auto color = [&](const char *p_name, bool &r_found) -> Color {
			Variant v = param(p_name);
			Color c(1, 1, 1);
			r_found = true;
			switch (v.get_type()) {
				case Variant::COLOR:
					c = v;
					break;
				case Variant::VECTOR3: {
					Vector3 x = v;
					c = Color(x.x, x.y, x.z);
				} break;
				case Variant::VECTOR4: {
					Vector4 x = v;
					c = Color(x.x, x.y, x.z);
				} break;
				default:
					r_found = false;
					return c;
			}
			const ShaderLanguage::ShaderNode::Uniform *u = sd->uniforms.getptr(StringName(p_name));
			if (u && u->hint == ShaderLanguage::ShaderNode::Uniform::HINT_SOURCE_COLOR) {
				c = c.srgb_to_linear();
			}
			return c;
		};
		auto tex_mean = [&](const char *p_name, bool &r_found) -> Color {
			Variant v = param(p_name);
			r_found = false;
			if (v.get_type() == Variant::RID) {
				const RID t = v;
				if (t.is_valid()) {
					r_found = true;
					return _texture_mean(t);
				}
			}
			return Color(1, 1, 1);
		};
		auto num = [&](const char *p_name, float p_default) -> float {
			Variant v = param(p_name);
			return (v.get_type() == Variant::FLOAT || v.get_type() == Variant::INT) ? float(v) : p_default;
		};
		bool found = false;
		Color explicit_albedo = color("realism_gi_albedo", found);
		if (found) {
			info.albedo = explicit_albedo;
			info.known = true;
		} else if (has("albedo") && has("texture_albedo") && has("metallic")) { // StandardMaterial3D / ORMMaterial3D
			bool f1, f2;
			Color a = color("albedo", f1);
			Color t = tex_mean("texture_albedo", f2);
			const float metal = CLAMP(num("metallic", 0.0f), 0.0f, 1.0f);
			info.albedo = Color(a.r * t.r * (1.0f - metal), a.g * t.g * (1.0f - metal), a.b * t.b * (1.0f - metal));
			info.known = true;
		} else {
			static const char *colour_names[] = { "albedo", "albedo_color", "base_color", "color", "tint" };
			static const char *texture_names[] = { "texture_albedo", "albedo_texture", "albedo_tex", "base_color_texture", "main_texture" };
			Color c(1, 1, 1);
			Color t(1, 1, 1);
			bool any = false;
			for (const char *n : colour_names) {
				bool f = false;
				Color x = color(n, f);
				if (f) {
					c = x;
					any = true;
					break;
				}
			}
			for (const char *n : texture_names) {
				bool f = false;
				Color x = tex_mean(n, f);
				if (f) {
					t = x;
					any = true;
					break;
				}
			}
			const float k = has("albedo_multiplier") ? num("albedo_multiplier", 1.0f) : num("albedo_mul", 1.0f);
			info.albedo = Color(c.r * t.r * k, c.g * t.g * k, c.b * t.b * k);
			info.known = any;
			if (!any) {
				info.albedo = Color(0.5, 0.5, 0.5);
			}
		}
	}
	info.albedo = Color(CLAMP(info.albedo.r, 0.02f, 0.95f), CLAMP(info.albedo.g, 0.02f, 0.95f), CLAMP(info.albedo.b, 0.02f, 0.95f));
	// ddgi_emissive: the radiance the surface emits (what GI rays add at a hit, on top of the reflected light), in the
	// units of the shader's EMISSION (before the camera exposure). In order:
	//  1. an explicit `realism_gi_emission` param (Color or vec3; linear unless source_color) x `realism_gi_emission_energy` (1);
	//  2. StandardMaterial3D / ORMMaterial3D with emission enabled: (emission [x or +] mean(texture_emission)) x
	//     emission_energy (the generated shader's uniforms; a texture with a black emission colour counts as "add");
	//  3. other shaders: the first colour among emission / emission_color / emissive / emissive_color x the first
	//     number among emission_energy / emission_strength / emission_multiplier / emissive_strength (1).
	if (sd) {
		MaterialStorage *mst2 = MaterialStorage::get_singleton();
		auto param = [&](const char *p_name) -> Variant {
			Variant v = mst2->material_get_param(p_material, StringName(p_name));
			return v.get_type() == Variant::NIL && sd->uniforms.has(StringName(p_name)) ? sd->get_default_parameter(StringName(p_name)) : v;
		};
		auto colour = [&](const char *p_name, bool &r_found) -> Color {
			Variant v = param(p_name);
			Color c(0, 0, 0);
			r_found = true;
			if (v.get_type() == Variant::COLOR) {
				c = v;
			} else if (v.get_type() == Variant::VECTOR3) {
				Vector3 x = v;
				c = Color(x.x, x.y, x.z);
			} else if (v.get_type() == Variant::VECTOR4) {
				Vector4 x = v;
				c = Color(x.x, x.y, x.z);
			} else {
				r_found = false;
				return c;
			}
			const ShaderLanguage::ShaderNode::Uniform *u = sd->uniforms.getptr(StringName(p_name));
			if (u && u->hint == ShaderLanguage::ShaderNode::Uniform::HINT_SOURCE_COLOR) {
				c = c.srgb_to_linear();
			}
			return c;
		};
		auto number = [&](const char *p_name, float p_default, bool &r_found) -> float {
			Variant v = param(p_name);
			r_found = v.get_type() == Variant::FLOAT || v.get_type() == Variant::INT;
			return r_found ? float(v) : p_default;
		};
		bool f = false, fe = false;
		Color e = colour("realism_gi_emission", f);
		if (f) {
			const float k = number("realism_gi_emission_energy", 1.0f, fe);
			info.emission = Color(e.r * k, e.g * k, e.b * k);
		} else if (sd->uniforms.has(StringName("emission")) && sd->uniforms.has(StringName("emission_energy")) && sd->uniforms.has(StringName("texture_emission"))) {
			e = colour("emission", f);
			const float k = number("emission_energy", 1.0f, fe);
			Variant tv = param("texture_emission");
			if (tv.get_type() == Variant::RID && RID(tv).is_valid()) {
				const Color t = _texture_mean(RID(tv));
				const bool add = e.r + e.g + e.b < 1e-4f;
				e = add ? t : Color(e.r * t.r, e.g * t.g, e.b * t.b);
			}
			info.emission = Color(e.r * k, e.g * k, e.b * k);
		} else {
			static const char *colour_names[] = { "emission", "emission_color", "emissive", "emissive_color" };
			static const char *energy_names[] = { "emission_energy", "emission_strength", "emission_multiplier", "emissive_strength" };
			for (const char *n : colour_names) {
				if (!sd->uniforms.has(StringName(n))) {
					continue; // a stale value (emission switched off: the shader no longer declares it)
				}
				e = colour(n, f);
				if (f) {
					float k = 1.0f;
					for (const char *en : energy_names) {
						if (!sd->uniforms.has(StringName(en))) {
							continue;
						}
						k = number(en, 1.0f, fe);
						if (fe) {
							break;
						}
					}
					info.emission = Color(e.r * k, e.g * k, e.b * k);
					break;
				}
			}
		}
		info.emission = Color(MAX(info.emission.r, 0.0f), MAX(info.emission.g, 0.0f), MAX(info.emission.b, 0.0f));
		const Variant vo = param("realism_gi_emission_view_only");
		info.view_emission = (vo.get_type() == Variant::BOOL && bool(vo)) || ((vo.get_type() == Variant::INT || vo.get_type() == Variant::FLOAT) && float(vo) > 0.5f);
	}
	info.version = p_material.is_valid() ? mst->material_get_params_version(p_material) : 0;
	material_info.insert(p_material, info);
	stats.materials = material_info.size();
	if (!info.known) {
		stats.materials_unknown++;
	}
	return info;
}

bool RealismGI::_build_normals(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, GeometryNormals &r_geometry) {
	LocalVector<Vector3> pos;
	LocalVector<uint32_t> idx;
	r_geometry = GeometryNormals();
	if (!RealismRT::read_surface_geometry(p_src.surface_ptr, pos, idx, p_src.lod)) { // Same index buffer as the BLAS (Q3 #15 LOD).
		return false;
	}
	const uint32_t tris = idx.size() / 3;
	r_geometry.offset = tri_normals.size();
	r_geometry.count = tris;
	LocalVector<Vector3> geo;
	geo.resize(tris);
	for (uint32_t t = 0; t < tris; t++) {
		const uint32_t i0 = idx[t * 3 + 0], i1 = idx[t * 3 + 1], i2 = idx[t * 3 + 2];
		Vector3 n(0, 1, 0);
		if (i0 < pos.size() && i1 < pos.size() && i2 < pos.size()) {
			// Godot's front faces wind clockwise: the outward normal is (c - a) x (b - a).
			Vector3 c = (pos[i2] - pos[i0]).cross(pos[i1] - pos[i0]);
			const float l = c.length();
			if (l > 1e-20f) {
				n = c / l;
			}
		}
		geo[t] = n;
		tri_normals.push_back(_encode_oct(n));
	}
	normals_dirty = true;

	// Winding check on the first surfaces: geometric normals against the authored vertex normals.
	if (normal_checks < 24 && p_inst.mesh.is_valid()) {
		normal_checks++;
		const MeshStorage *cms = MeshStorage::get_singleton();
		RenderingServerTypes::SurfaceData sd = cms->mesh_get_surface(p_inst.mesh, int(p_src.surface));
		Array arrays = RenderingServer::get_singleton()->mesh_create_arrays_from_surface_data(sd);
		if (arrays.size() == RSE::ARRAY_MAX && arrays[RSE::ARRAY_NORMAL].get_type() == Variant::PACKED_VECTOR3_ARRAY) {
			PackedVector3Array vn = arrays[RSE::ARRAY_NORMAL];
			if (uint32_t(vn.size()) == pos.size()) {
				for (uint32_t t = 0; t < MIN(tris, 4000u); t++) {
					const uint32_t i0 = idx[t * 3 + 0], i1 = idx[t * 3 + 1], i2 = idx[t * 3 + 2];
					if (i0 >= pos.size() || i1 >= pos.size() || i2 >= pos.size()) {
						continue;
					}
					Vector3 avg = vn[i0] + vn[i1] + vn[i2];
					if (avg.length_squared() < 1e-8f) {
						continue;
					}
					normal_check_count++;
					if (geo[t].dot(avg) > 0.0f) {
						normal_agree_count++;
					}
				}
				stats.normal_agree = normal_check_count ? float(double(normal_agree_count) / double(normal_check_count)) : -1.0f;
			}
		}
	}
	return true;
}

// ddgi_lightmap_hits: the lightmapped geometry's UV2 per triangle (in the BLAS's triangle order: the same index buffer and
// LOD as read_surface_geometry), 3 x unorm16x2 per triangle. One synchronous read-back per geometry.
bool RealismGI::_build_lm_geometry(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, LMGeometry &r_geometry) {
	r_geometry = LMGeometry();
	LocalVector<Vector3> pos;
	LocalVector<uint32_t> idx;
	if (!p_inst.mesh.is_valid() || !RealismRT::read_surface_geometry(p_src.surface_ptr, pos, idx, p_src.lod)) {
		return false;
	}
	const MeshStorage *cms = MeshStorage::get_singleton();
	RenderingServerTypes::SurfaceData sd = cms->mesh_get_surface(p_inst.mesh, int(p_src.surface));
	Array arrays = RenderingServer::get_singleton()->mesh_create_arrays_from_surface_data(sd);
	if (arrays.size() != RSE::ARRAY_MAX || arrays[RSE::ARRAY_TEX_UV2].get_type() != Variant::PACKED_VECTOR2_ARRAY) {
		return false;
	}
	PackedVector2Array uv2 = arrays[RSE::ARRAY_TEX_UV2];
	if (uint32_t(uv2.size()) != pos.size()) {
		return false;
	}
	auto pack = [](const Vector2 &p_uv) -> uint32_t {
		const uint32_t u = uint32_t(Math::round(CLAMP(p_uv.x, 0.0f, 1.0f) * 65535.0f));
		const uint32_t v = uint32_t(Math::round(CLAMP(p_uv.y, 0.0f, 1.0f) * 65535.0f));
		return u | (v << 16);
	};
	const uint32_t tris = idx.size() / 3;
	r_geometry.offset = lm_tris.size() / 3;
	for (uint32_t t = 0; t < tris; t++) {
		for (uint32_t k = 0; k < 3; k++) {
			const uint32_t i = idx[t * 3 + k];
			lm_tris.push_back(i < uint32_t(uv2.size()) ? pack(uv2[i]) : 0u);
		}
	}
	r_geometry.valid = true;
	lm_tris_dirty = true;
	return true;
}

bool RealismGI::_build_hm_geometry(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, HMGeometry &r_geometry) {
	// rt_ref_mode: per triangle (in the BLAS's index order, so primitive ids match) its vertices' UV1, their object-space
	// normals and the UV density sqrt(uv area / object area) for the texture LOD.
	r_geometry = HMGeometry();
	LocalVector<Vector3> pos;
	LocalVector<uint32_t> idx;
	if (!p_inst.mesh.is_valid() || !RealismRT::read_surface_geometry(p_src.surface_ptr, pos, idx, p_src.lod)) {
		return false;
	}
	const MeshStorage *cms = MeshStorage::get_singleton();
	RenderingServerTypes::SurfaceData sd = cms->mesh_get_surface(p_inst.mesh, int(p_src.surface));
	Array arrays = RenderingServer::get_singleton()->mesh_create_arrays_from_surface_data(sd);
	if (arrays.size() != RSE::ARRAY_MAX || arrays[RSE::ARRAY_TEX_UV].get_type() != Variant::PACKED_VECTOR2_ARRAY) {
		return false;
	}
	PackedVector2Array uv = arrays[RSE::ARRAY_TEX_UV];
	PackedVector3Array vn;
	if (arrays[RSE::ARRAY_NORMAL].get_type() == Variant::PACKED_VECTOR3_ARRAY) {
		vn = arrays[RSE::ARRAY_NORMAL];
	}
	if (uint32_t(uv.size()) != pos.size() || pos.size() == 0) {
		return false;
	}
	const bool has_n = uint32_t(vn.size()) == pos.size();
	auto oct = [](Vector3 n) -> uint32_t {
		n = n.length_squared() > 1e-12f ? n.normalized() : Vector3(0, 0, 1);
		const float l1 = Math::abs(n.x) + Math::abs(n.y) + Math::abs(n.z);
		Vector2 o(n.x / l1, n.y / l1);
		if (n.z < 0.0f) {
			o = Vector2((1.0f - Math::abs(o.y)) * (o.x >= 0.0f ? 1.0f : -1.0f), (1.0f - Math::abs(o.x)) * (o.y >= 0.0f ? 1.0f : -1.0f));
		}
		const int32_t x = int32_t(Math::round(CLAMP(o.x, -1.0f, 1.0f) * 32767.0f));
		const int32_t y = int32_t(Math::round(CLAMP(o.y, -1.0f, 1.0f) * 32767.0f));
		return (uint32_t(x) & 0xFFFFu) | ((uint32_t(y) & 0xFFFFu) << 16);
	};
	auto bits = [](float f) -> uint32_t {
		uint32_t u;
		memcpy(&u, &f, 4);
		return u;
	};
	const uint32_t tris = idx.size() / 3;
	r_geometry.offset = hm_tris.size() / HM_TRI_UINTS;
	for (uint32_t t = 0; t < tris; t++) {
		uint32_t i3[3];
		for (uint32_t k = 0; k < 3; k++) {
			i3[k] = MIN(idx[t * 3 + k], pos.size() - 1);
		}
		for (uint32_t k = 0; k < 3; k++) {
			const Vector2 u = uv[i3[k]];
			hm_tris.push_back(bits(u.x));
			hm_tris.push_back(bits(u.y));
		}
		const Vector3 e1 = pos[i3[1]] - pos[i3[0]], e2 = pos[i3[2]] - pos[i3[0]];
		const Vector3 fn = e1.cross(e2);
		for (uint32_t k = 0; k < 3; k++) {
			hm_tris.push_back(oct(has_n ? vn[i3[k]] : fn));
		}
		const Vector2 f1 = uv[i3[1]] - uv[i3[0]], f2 = uv[i3[2]] - uv[i3[0]];
		const float a_uv = Math::abs(f1.x * f2.y - f1.y * f2.x);
		const float a_obj = fn.length();
		hm_tris.push_back(bits(a_obj > 1e-14f ? Math::sqrt(a_uv / a_obj) : 0.0f));
	}
	r_geometry.valid = true;
	hm_tris_dirty = true;
	return true;
}

const RealismGI::EmGrid *RealismGI::_emission_grid(RID p_texture) {
	// rt_ref_emitters: the emission texture's linear luminance on a grid of at most 128 x 128 cells, box-filtered in linear
	// from the largest mip of at most 512 texels (the selection weights only: any shape is unbiased as long as no emitting
	// triangle gets weight 0, which the floor in _build_emitters ensures).
	if (const EmGrid *g = em_grids.getptr(p_texture)) {
		return g;
	}
	EmGrid g;
	TextureStorage *ts = TextureStorage::get_singleton();
	if (p_texture.is_valid() && ts->owns_texture(p_texture)) {
		Ref<Image> img = ts->texture_2d_get(p_texture);
		if (img.is_valid() && !img->is_empty()) {
			int mip = 0;
			if (img->has_mipmaps()) {
				for (int i = 0; i <= img->get_mipmap_count(); i++) {
					int64_t ofs, size;
					int w, h;
					img->get_mipmap_offset_size_and_dimensions(i, ofs, size, w, h);
					mip = i;
					if (MAX(w, h) <= 512) {
						break;
					}
				}
			}
			int64_t ofs, size;
			int w, h;
			img->get_mipmap_offset_size_and_dimensions(mip, ofs, size, w, h);
			Ref<Image> m = Image::create_from_data(w, h, false, img->get_format(), img->get_data().slice(ofs, ofs + size));
			if (m.is_valid() && m->is_compressed()) {
				m->decompress();
			}
			if (m.is_valid() && !m->is_compressed() && !m->is_empty()) {
				const int mw = m->get_width(), mh = m->get_height();
				g.w = MIN(mw, 128);
				g.h = MIN(mh, 128);
				g.lum.resize(g.w * g.h);
				LocalVector<uint32_t> cnt;
				cnt.resize(g.w * g.h);
				for (uint32_t i = 0; i < g.lum.size(); i++) {
					g.lum[i] = 0.0f;
					cnt[i] = 0;
				}
				for (int y = 0; y < mh; y++) {
					for (int x = 0; x < mw; x++) {
						const Color c = m->get_pixel(x, y).srgb_to_linear();
						const int k = (y * g.h / mh) * g.w + (x * g.w / mw);
						g.lum[k] += 0.2126f * c.r + 0.7152f * c.g + 0.0722f * c.b;
						cnt[k]++;
					}
				}
				double s = 0.0;
				for (uint32_t i = 0; i < g.lum.size(); i++) {
					g.lum[i] /= float(MAX(cnt[i], 1u));
					s += g.lum[i];
				}
				g.mean = float(s / double(MAX(g.lum.size(), 1u)));
			}
		}
	}
	em_grids.insert(p_texture, g);
	return em_grids.getptr(p_texture);
}

uint32_t RealismGI::_build_emitters(const RealismRT::TLASSource &p_src, const RendererSceneRender::RealismRTInstance &p_inst, uint32_t p_record, const HMRecord &p_hr, const Color &p_emission, RID p_emission_tex) {
	// rt_ref_emitters: the record's triangles (BLAS index order, so primitive ids match) in world space, each weighted by
	// area x luminance(emission) x the emission texture's mean over the triangle (16 fixed barycentric points on the
	// grid, floored at 2 % of the texture's mean). Returns the record's first index in em_tris (0-based), or none.
	const float le = 0.2126f * p_emission.r + 0.7152f * p_emission.g + 0.0722f * p_emission.b;
	if (le <= 0.0f || !p_inst.mesh.is_valid()) {
		return 0xFFFFFFFF;
	}
	LocalVector<Vector3> pos;
	LocalVector<uint32_t> idx;
	if (!RealismRT::read_surface_geometry(p_src.surface_ptr, pos, idx, p_src.lod) || pos.size() == 0) {
		return 0xFFFFFFFF;
	}
	const uint32_t tris = idx.size() / 3;
	if (tris == 0 || em_tris.size() + tris > (1u << 22)) {
		return 0xFFFFFFFF;
	}
	const EmGrid *g = p_emission_tex.is_valid() ? _emission_grid(p_emission_tex) : nullptr;
	if (g && g->lum.is_empty()) {
		g = nullptr;
	}
	PackedVector2Array uv;
	if (g) {
		const MeshStorage *cms = MeshStorage::get_singleton();
		RenderingServerTypes::SurfaceData sd = cms->mesh_get_surface(p_inst.mesh, int(p_src.surface));
		Array arrays = RenderingServer::get_singleton()->mesh_create_arrays_from_surface_data(sd);
		if (arrays.size() == RSE::ARRAY_MAX && arrays[RSE::ARRAY_TEX_UV].get_type() == Variant::PACKED_VECTOR2_ARRAY) {
			uv = arrays[RSE::ARRAY_TEX_UV];
		}
		if (uint32_t(uv.size()) != pos.size()) {
			g = nullptr;
		}
	}
	static const float B[16][2] = { { 0, 0 }, { 1, 0 }, { 0, 1 }, { 1.0f / 3, 1.0f / 3 }, { 0.5f, 0 }, { 0.5f, 0.5f }, { 0, 0.5f },
		{ 0.1f, 0.1f }, { 0.8f, 0.1f }, { 0.1f, 0.8f }, { 0.25f, 0.25f }, { 0.5f, 0.25f }, { 0.25f, 0.5f }, { 0.6f, 0.2f }, { 0.2f, 0.6f }, { 0.2f, 0.2f } };
	const Transform3D &xf = p_inst.transform;
	const uint32_t first = em_tris.size();
	HashMap<String, uint32_t> seen; // coincident triangles (back-face copies): one is sampled, the copies share its pdf
	for (uint32_t t = 0; t < tris; t++) {
		uint32_t i3[3];
		for (uint32_t k = 0; k < 3; k++) {
			i3[k] = MIN(idx[t * 3 + k], pos.size() - 1);
		}
		const Vector3 a = xf.xform(pos[i3[0]]), b = xf.xform(pos[i3[1]]), cc = xf.xform(pos[i3[2]]);
		const Vector3 e1 = b - a, e2 = cc - a;
		const float area = 0.5f * e1.cross(e2).length();
		float f = 1.0f;
		if (g) {
			float s = 0.0f;
			for (int k = 0; k < 16; k++) {
				const float w1 = B[k][0], w2 = B[k][1], w0 = 1.0f - w1 - w2;
				Vector2 u = uv[i3[0]] * w0 + uv[i3[1]] * w1 + uv[i3[2]] * w2;
				u = Vector2(u.x * p_hr.uv[0] + p_hr.uv[2], u.y * p_hr.uv[1] + p_hr.uv[3]);
				u = Vector2(u.x - Math::floor(u.x), u.y - Math::floor(u.y));
				const int x = CLAMP(int(u.x * g->w), 0, g->w - 1), y = CLAMP(int(u.y * g->h), 0, g->h - 1);
				s += g->lum[y * g->w + x];
			}
			f = MAX(s / 16.0f, 0.02f * g->mean + 1e-6f);
		}
		EmTri e;
		e.p0[0] = a.x;
		e.p0[1] = a.y;
		e.p0[2] = a.z;
		e.e1[0] = e1.x;
		e.e1[1] = e1.y;
		e.e1[2] = e1.z;
		e.e2[0] = e2.x;
		e.e2[1] = e2.y;
		e.e2[2] = e2.z;
		e.inst = p_record;
		e.prim = t;
		e.area = area;
		e.pdf_a = area * le * f; // the weight until _upload_emitters normalises it
		{
			Vector3 v3[3] = { a, b, cc };
			String k3[3];
			for (int k = 0; k < 3; k++) {
				k3[k] = itos(int64_t(Math::round(v3[k].x * 1e4))) + "," + itos(int64_t(Math::round(v3[k].y * 1e4))) + "," + itos(int64_t(Math::round(v3[k].z * 1e4)));
			}
			if (k3[1] < k3[0]) {
				SWAP(k3[0], k3[1]);
			}
			if (k3[2] < k3[1]) {
				SWAP(k3[1], k3[2]);
			}
			if (k3[1] < k3[0]) {
				SWAP(k3[0], k3[1]);
			}
			const String key = k3[0] + "|" + k3[1] + "|" + k3[2];
			if (const uint32_t *d = seen.getptr(key)) {
				e.dup = *d;
				e.pdf_a = 0.0f;
			} else {
				seen.insert(key, em_tris.size());
			}
		}
		em_tris.push_back(e);
	}
	return first;
}

void RealismGI::_upload_emitters() {
	// The alias table (Vose) over the weights, then pdf_a = weight / total / area; one header element in front.
	const uint32_t n = em_tris.size();
	double total = 0.0;
	for (uint32_t i = 0; i < n; i++) {
		total += em_tris[i].pdf_a;
	}
	stats.em_tris = total > 0.0 ? n : 0;
	LocalVector<EmTri> buf;
	buf.resize(1 + (total > 0.0 ? n : 0));
	buf[0] = EmTri();
	buf[0].inst = stats.em_tris;
	buf[0].p0[0] = float(total); // the total weight: a triangle's mean emission luminance = pdf_a x total
	LocalVector<float> lg_w; // lg_mode: the selection probabilities before the alias table (a coincident copy: 0)
	lg_w.resize(n);
	for (uint32_t i = 0; i < n; i++) {
		lg_w[i] = total > 0.0 && em_tris[i].dup == 0xFFFFFFFF ? float(double(em_tris[i].pdf_a) / total) : 0.0f;
	}
	if (total > 0.0) {
		LocalVector<double> pr;
		pr.resize(n);
		LocalVector<uint32_t> small, large;
		for (uint32_t i = 0; i < n; i++) {
			pr[i] = em_tris[i].pdf_a * double(n) / total;
			(pr[i] < 1.0 ? small : large).push_back(i);
		}
		for (uint32_t i = 0; i < n; i++) {
			const float w = em_tris[i].pdf_a;
			em_tris[i].pdf_a = em_tris[i].area > 0.0f ? float(double(w) / total / double(em_tris[i].area)) : 0.0f;
			em_tris[i].q = 1.0f;
			em_tris[i].alias = i;
		}
		while (!small.is_empty() && !large.is_empty()) {
			const uint32_t s = small[small.size() - 1];
			small.resize(small.size() - 1);
			const uint32_t l = large[large.size() - 1];
			em_tris[s].q = float(pr[s]);
			em_tris[s].alias = l;
			pr[l] = (pr[l] + pr[s]) - 1.0;
			if (pr[l] < 1.0) {
				large.resize(large.size() - 1);
				small.push_back(l);
			}
		}
		for (uint32_t i = 0; i < n; i++) {
			if (em_tris[i].dup != 0xFFFFFFFF && em_tris[i].dup < n) {
				em_tris[i].pdf_a = em_tris[em_tris[i].dup].pdf_a; // a coincident copy: the hit's pdf is the original's (never selected itself)
			}
			buf[1 + i] = em_tris[i];
		}
	}
	RD *rd = RD::get_singleton();
	if (buf.size() > em_capacity) {
		rd->free_rid(em_buffer);
		em_capacity = Math::next_power_of_2(buf.size());
		em_buffer = rd->storage_buffer_create(em_capacity * sizeof(EmTri));
	}
	rd->buffer_update(em_buffer, 0, buf.size() * sizeof(EmTri), buf.ptr());
	_lg_build_clusters(lg_w);
}

void RealismGI::_lg_build_clusters(const LocalVector<float> &p_weight) {
	// Clusters of at most 64 consecutive table triangles of one record: box, selection probability; per triangle its
	// cluster (a coincident copy: its original's) and the cumulative probability inside its own cluster (copies add 0).
	const uint32_t n = stats.em_tris > 0 ? em_tris.size() : 0;
	LocalVector<float> cl; // 12 floats per cluster, [0] = header
	cl.resize(12);
	for (float &f : cl) {
		f = 0.0f;
	}
	LocalVector<uint32_t> tri;
	tri.resize(2 * (n + 1));
	for (uint32_t &u : tri) {
		u = 0;
	}
	LocalVector<uint32_t> cluster_of;
	cluster_of.resize(n);
	uint32_t i = 0;
	uint32_t nc = 0;
	while (i < n) {
		uint32_t j = i;
		double w = 0.0;
		Vector3 bmin(1e30f, 1e30f, 1e30f), bmax(-1e30f, -1e30f, -1e30f);
		while (j < n && j - i < 64 && em_tris[j].inst == em_tris[i].inst) {
			const EmTri &t = em_tris[j];
			const Vector3 a(t.p0[0], t.p0[1], t.p0[2]);
			const Vector3 e1(t.e1[0], t.e1[1], t.e1[2]);
			const Vector3 e2(t.e2[0], t.e2[1], t.e2[2]);
			for (const Vector3 &v : { a, a + e1, a + e2 }) {
				bmin = bmin.min(v);
				bmax = bmax.max(v);
			}
			w += p_weight[j];
			j++;
		}
		nc++;
		uint32_t last = j - 1; // from the last triangle with weight on, the cumulative value is exactly 1 (zero-weight copies
		while (last > i && p_weight[last] <= 0.0f) { // after it keep zero width, so they are never picked)
			last--;
		}
		double acc = 0.0;
		for (uint32_t k = i; k < j; k++) {
			acc += p_weight[k];
			cluster_of[k] = nc;
			tri[2 * (k + 1)] = em_tris[k].dup != 0xFFFFFFFF && em_tris[k].dup < k ? cluster_of[em_tris[k].dup] : nc;
			const float c = (k >= last) ? 1.0f : (w > 0.0 ? float(acc / w) : float(k - i + 1) / float(j - i));
			memcpy(&tri[2 * (k + 1) + 1], &c, 4);
		}
		const uint32_t first = i + 1, count = j - i;
		float rec[12] = { bmin.x, bmin.y, bmin.z, 0.0f, bmax.x, bmax.y, bmax.z, 0.0f, float(w), 0.0f, 0.0f, 0.0f };
		memcpy(&rec[3], &first, 4);
		memcpy(&rec[7], &count, 4);
		for (int k = 0; k < 12; k++) {
			cl.push_back(rec[k]);
		}
		i = j;
	}
	memcpy(&cl[0], &nc, 4);
	lg_cluster_count = nc;
	RD *rd = RD::get_singleton();
	const uint32_t ncl = cl.size() / 12;
	if (ncl > lg_clusters_capacity) {
		rd->free_rid(lg_clusters_buffer);
		lg_clusters_capacity = Math::next_power_of_2(ncl);
		lg_clusters_buffer = rd->storage_buffer_create(lg_clusters_capacity * 12 * sizeof(float));
	}
	rd->buffer_update(lg_clusters_buffer, 0, cl.size() * sizeof(float), cl.ptr());
	const uint32_t nt = n + 1;
	if (nt > lg_tri_capacity) {
		rd->free_rid(lg_tri_buffer);
		lg_tri_capacity = Math::next_power_of_2(nt);
		lg_tri_buffer = rd->storage_buffer_create(lg_tri_capacity * 2 * sizeof(uint32_t));
	}
	rd->buffer_update(lg_tri_buffer, 0, tri.size() * sizeof(uint32_t), tri.ptr());
	lg_clear = true; // the lists name clusters of the old table
}

bool RealismGI::_lg_prepare() {
	// lg_mode: the grid (65,536 slots, two refresh queues of 65,536) while on, released when off; cleared when the
	// emitter table changes. Writes the frame number the shader's queues use. True when the grid is live.
	RD *rd = RD::get_singleton();
	const bool on = _p("lg_mode", 0.0f) > 0.5f && lg_cluster_count > 0;
	const uint32_t slots = on ? 65536u : 0u;
	if (slots != lg_slots) {
		rd->free_rid(lg_grid_buffer);
		const uint32_t words = slots > 0 ? 16u + 2u * slots + slots * (8u + 2u * 32u) : 16u;
		lg_grid_buffer = rd->storage_buffer_create(words * sizeof(uint32_t));
		lg_slots = slots;
		lg_clear = true;
	}
	if (lg_clear) {
		rd->buffer_clear(lg_grid_buffer, 0, (slots > 0 ? 16u + 2u * slots + slots * (8u + 2u * 32u) : 16u) * sizeof(uint32_t));
		const uint32_t hdr[4] = { slots, 0u, 0u, slots };
		rd->buffer_update(lg_grid_buffer, 0, sizeof(hdr), hdr);
		lg_clear = false;
	}
	if (!on) {
		return false;
	}
	lg_frame++;
	rd->buffer_update(lg_grid_buffer, 7 * sizeof(uint32_t), sizeof(uint32_t), &lg_frame);
	const float alpha = CLAMP(_p("lg_alpha", 0.5f), 0.0f, 0.95f); // the cell strategy's share of the mixture
	rd->buffer_update(lg_grid_buffer, 10 * sizeof(uint32_t), sizeof(float), &alpha);
	// header 13: eviction age in grid frames (two per rendered frame with both signals; 0 = never), 15: extra cell levels
	// past the first surface
	const uint32_t age = uint32_t(MAX(0.0f, _p("lg_evict_age", 240.0f)));
	rd->buffer_update(lg_grid_buffer, 13 * sizeof(uint32_t), sizeof(uint32_t), &age);
	const uint32_t deep = uint32_t(CLAMP(_p("lg_deep_levels", 2.0f), 0.0f, 8.0f));
	rd->buffer_update(lg_grid_buffer, 15 * sizeof(uint32_t), sizeof(uint32_t), &deep);
	return true;
}

void RealismGI::_lg_counts_cb(const PackedByteArray &p_data) {
	Realism *rs = Realism::get_singleton();
	if (rs == nullptr || p_data.size() < 32) {
		return;
	}
	const uint32_t *c = (const uint32_t *)p_data.ptr();
	rs->set_stat("lg_slots", c[0]);
	rs->set_stat("lg_absent", c[2]);
	rs->set_stat("lg_inserted", c[4]);
	if (p_data.size() >= 40) { // lookups and lookups that found a list, counted on one frame in 32 (cumulative)
		rs->set_stat("lg_lookups", c[8]);
		rs->set_stat("lg_found", c[9]);
	}
	if (p_data.size() >= 52) { // light picks and picks from a list (same frames, cumulative)
		rs->set_stat("lg_picks_list", c[11]);
		rs->set_stat("lg_picks", c[12]);
	}
	if (p_data.size() >= 60) {
		rs->set_stat("lg_evicted", c[14]);
	}
}

uint32_t RealismGI::_hm_texture_slot(RID p_texture, bool p_srgb) {
	if (p_texture.is_null()) {
		return 0xFFFFFFFF;
	}
	for (uint32_t i = 0; i < hm_textures.size(); i++) {
		if (hm_textures[i] == p_texture && hm_textures_srgb[i] == p_srgb) {
			return i;
		}
	}
	if (hm_textures.size() >= MAX_HIT_TEXTURES) {
		stats.hm_textures_over++;
		return 0xFFFFFFFF; // Out of slots: the factor alone (counted in ref_hm_textures_over).
	}
	hm_textures.push_back(p_texture);
	hm_textures_srgb.push_back(p_srgb);
	return hm_textures.size() - 1;
}

void RealismGI::_hm_material(RID p_material, HMRecord &r_rec) {
	// StandardMaterial3D / ORMMaterial3D (and any shader with the same uniform names): albedo x texture_albedo,
	// roughness x dot(texture_roughness, roughness_texture_channel) (ORM: texture_orm.g), metallic likewise (ORM: .b),
	// specular, uv1_scale / uv1_offset. Other shaders keep the record's mean albedo (tri_offset stays "none").
	MaterialStorage *mst = MaterialStorage::get_singleton();
	using RendererSceneRenderImplementation::SceneShaderForwardClustered;
	MaterialStorage::MaterialData *md = p_material.is_valid() ? mst->material_get_data(p_material, MaterialStorage::SHADER_TYPE_3D) : nullptr;
	const SceneShaderForwardClustered::ShaderData *sd = md ? static_cast<SceneShaderForwardClustered::MaterialData *>(md)->shader_data : nullptr;
	if (!sd || !sd->uniforms.has(StringName("albedo"))) {
		r_rec.tri_offset = 0xFFFFFFFF;
		return;
	}
	auto param = [&](const char *p_name) -> Variant {
		Variant v = mst->material_get_param(p_material, StringName(p_name));
		return v.get_type() == Variant::NIL && sd->uniforms.has(StringName(p_name)) ? sd->get_default_parameter(StringName(p_name)) : v;
	};
	auto tex = [&](const char *p_name) -> RID {
		Variant v = param(p_name);
		return v.get_type() == Variant::RID ? RID(v) : RID();
	};
	auto num = [&](const char *p_name, float p_def) -> float {
		Variant v = param(p_name);
		return (v.get_type() == Variant::FLOAT || v.get_type() == Variant::INT) ? float(v) : p_def;
	};
	Variant a = param("albedo");
	if (a.get_type() == Variant::COLOR) {
		const Color c = Color(a).srgb_to_linear();
		r_rec.albedo[0] = c.r;
		r_rec.albedo[1] = c.g;
		r_rec.albedo[2] = c.b;
		r_rec.albedo[3] = Color(a).a;
	}
	r_rec.albedo_tex = _hm_texture_slot(tex("texture_albedo"), true);
	r_rec.roughness = num("roughness", 1.0f);
	r_rec.metallic = num("metallic", 0.0f);
	r_rec.specular = num("specular", 0.5f);
	auto chan = [&](const char *p_name, float *r_ch) {
		Variant v = param(p_name);
		if (v.get_type() == Variant::PLANE) {
			const Plane p = v;
			r_ch[0] = p.normal.x;
			r_ch[1] = p.normal.y;
			r_ch[2] = p.normal.z;
			r_ch[3] = p.d;
		} else if (v.get_type() == Variant::VECTOR4) {
			const Vector4 p = v;
			r_ch[0] = p.x;
			r_ch[1] = p.y;
			r_ch[2] = p.z;
			r_ch[3] = p.w;
		} else if (v.get_type() == Variant::COLOR) {
			const Color p = v;
			r_ch[0] = p.r;
			r_ch[1] = p.g;
			r_ch[2] = p.b;
			r_ch[3] = p.a;
		}
	};
	const RID orm = tex("texture_orm");
	if (orm.is_valid()) {
		r_rec.rough_tex = r_rec.metal_tex = _hm_texture_slot(orm, false);
		const float g[4] = { 0, 1, 0, 0 }, b[4] = { 0, 0, 1, 0 };
		memcpy(r_rec.rough_ch, g, sizeof(g));
		memcpy(r_rec.metal_ch, b, sizeof(b));
	} else {
		r_rec.rough_tex = _hm_texture_slot(tex("texture_roughness"), false);
		r_rec.metal_tex = _hm_texture_slot(tex("texture_metallic"), false);
		chan("roughness_texture_channel", r_rec.rough_ch);
		chan("metallic_texture_channel", r_rec.metal_ch);
	}
	Variant us = param("uv1_scale"), uo = param("uv1_offset");
	if (us.get_type() == Variant::VECTOR3) {
		r_rec.uv[0] = Vector3(us).x;
		r_rec.uv[1] = Vector3(us).y;
	}
	if (uo.get_type() == Variant::VECTOR3) {
		r_rec.uv[2] = Vector3(uo).x;
		r_rec.uv[3] = Vector3(uo).y;
	}
	// Emission with a texture: the colour x energy here, the texel at the hit (the GI record keeps the texture's mean,
	// which lit a lamp's whole surface, its dark metal bracket included, as bright as its shade: bi_floor / bi_dining
	// sconces, 2026-12-25). As _material_info: a black colour adds the texture, otherwise it multiplies it.
	const RID et = tex("texture_emission");
	Variant ev = param("emission");
	if (et.is_valid() && ev.get_type() == Variant::COLOR && sd->uniforms.has(StringName("emission_energy"))) {
		Color e = Color(ev).srgb_to_linear();
		if (e.r + e.g + e.b < 1e-4f) {
			e = Color(1, 1, 1);
		}
		const float k = num("emission_energy", 1.0f);
		r_rec.emission[0] = MAX(e.r * k, 0.0f);
		r_rec.emission[1] = MAX(e.g * k, 0.0f);
		r_rec.emission[2] = MAX(e.b * k, 0.0f);
		r_rec.emission_tex = _hm_texture_slot(et, true);
	}
}

bool RealismGI::_refresh_changed_materials() {
	// A material whose parameters changed after its first use (an app or addon setting realism_gi_emission_view_only, a
	// re-tinted material, an emission switched on) is re-read here; the records are rebuilt only when what the GI reads
	// from it changed, so materials animated every frame for other reasons cost a re-read, not a rebuild.
	const MaterialStorage *mst = MaterialStorage::get_singleton();
	const uint64_t v = mst->get_material_params_version();
	if (v == material_params_seen) {
		return false;
	}
	material_params_seen = v;
	LocalVector<RID> changed;
	for (const KeyValue<RID, MaterialInfo> &kv : material_info) {
		if (kv.key.is_valid() && mst->material_get_params_version(kv.key) != kv.value.version) {
			changed.push_back(kv.key);
		}
	}
	bool differs = false;
	for (const RID &m : changed) {
		const MaterialInfo old = material_info[m];
		material_info.erase(m);
		if (!old.known && stats.materials_unknown > 0) {
			stats.materials_unknown--; // _material_info counts it again if it is still unknown
		}
		const MaterialInfo now = _material_info(m);
		stats.materials_refreshed++;
		differs = differs || !now.same_as(old);
	}
	return differs;
}

void RealismGI::_update_records(RealismRT *p_rt) {
	const uint64_t h = p_rt->get_tlas_hash();
	stats.readbacks = 0;
	// Material parameters can change after their first use (an app re-tinting a material): re-read them every
	// ddgi_material_refresh_frames frames (0 = never). Texture means stay cached per texture.
	const uint64_t refresh = uint64_t(MAX(int(_p("ddgi_material_refresh_frames", 0.0f)), 0));
	if (refresh > 0 && frame > 0 && (frame % refresh) == 0) {
		material_info.clear();
		stats.materials_unknown = 0;
		records_pending = true;
	}
	if (_p("ddgi_param_refresh", 1.0f) > 0.5f && _refresh_changed_materials()) { // 0: the old cache (red proof of material_refresh_test)
		records_pending = true;
	}
	const LocalVector<RealismRT::TLASSource> &sources = p_rt->get_tlas_sources();
	const LocalVector<RendererSceneRender::RealismRTInstance> &insts = p_rt->get_instances();
	// ddgi_lightmap_hits: rebuild when it is switched or the instances' lightmaps change (a LightmapGI shown / hidden).
	const bool lm_on = _p("ddgi_lightmap_hits", 0.0f) > 0.5f;
	uint64_t lmh = lm_on ? 1469598103934665603ull : 0;
	if (lm_on) {
		for (const RendererSceneRender::RealismRTInstance &ri : insts) {
			lmh = (lmh ^ ri.lightmap.get_id()) * 1099511628211ull;
			lmh = (lmh ^ uint64_t(uint32_t(ri.lightmap_slice))) * 1099511628211ull;
		}
	}
	if (lmh != lm_hash) {
		lm_hash = lmh;
		records_pending = true;
	}
	// Reference paths (and rt_spec_rt) read the full material at every hit; em_tex / em_nee read the emitter table.
	const bool hm_on = _p("rt_ref_mode", 0.0f) > 0.5f || _p("rt_spec_rt", 0.0f) > 0.5f || _p("em_tex", 0.0f) > 0.5f || _p("em_nee", 0.0f) > 0.5f || _p("em_pixel", 0.0f) > 0.5f;
	if (hm_on != hm_on_built) {
		records_pending = true;
	}
	if (h == records_hash && !records_pending && !records.is_empty()) {
		return;
	}
	const uint32_t budget = uint32_t(MAX(_p("ddgi_readbacks_per_frame", 256.0f), 1.0f));
	records.resize(sources.size());
	lm_records.resize(sources.size());
	lm_textures.clear();
	hm_records.resize(hm_on ? sources.size() : 0);
	hm_textures.clear();
	hm_textures_srgb.clear();
	stats.hm_textures_over = 0;
	stats.hm_records = 0;
	em_tris.clear();
	stats.em_records = 0;
	const LightStorage *lst = LightStorage::get_singleton();
	stats.lightmapped = 0;
	records_pending = false;
	stats.pending = 0;
	stats.records_view_emission = 0;
	for (uint32_t i = 0; i < sources.size(); i++) {
		const RealismRT::TLASSource &src = sources[i];
		GIRecord r;
		const MaterialInfo mi = _material_info(src.material);
		r.albedo[0] = mi.albedo.r;
		r.albedo[1] = mi.albedo.g;
		r.albedo[2] = mi.albedo.b;
		r.flags = (mi.two_sided ? RECORD_FLAG_TWO_SIDED : 0) | (mi.view_emission ? RECORD_FLAG_VIEW_EMISSION : 0);
		stats.records_view_emission += mi.view_emission ? 1 : 0;
		r.emission_rg = uint32_t(Math::make_half_float(MIN(mi.emission.r, 65000.0f))) | (uint32_t(Math::make_half_float(MIN(mi.emission.g, 65000.0f))) << 16);
		r.emission_b = uint32_t(Math::make_half_float(MIN(mi.emission.b, 65000.0f)));
		GeometryNormals *g = geometry_normals.getptr(src.geometry_key);
		if (g == nullptr && src.instance < insts.size()) {
			if (stats.readbacks < budget) {
				stats.readbacks++;
				GeometryNormals ng;
				_build_normals(src, insts[src.instance], ng);
				geometry_normals.insert(src.geometry_key, ng); // Failures are remembered (no normals: hits face the ray).
				g = geometry_normals.getptr(src.geometry_key);
			} else {
				records_pending = true;
				stats.pending++;
			}
		}
		r.tri_offset = g ? g->offset : NO_NORMALS;
		if (src.instance < insts.size()) {
			const Basis &b = insts[src.instance].transform.basis;
			const Basis nb = Math::abs(b.determinant()) > 1e-12f ? b.inverse().transposed() : Basis();
			for (int a = 0; a < 3; a++) {
				r.nx[a] = nb.rows[0][a];
				r.ny[a] = nb.rows[1][a];
				r.nz[a] = nb.rows[2][a];
			}
		}
		records[i] = r;
		// ddgi_lightmap_hits: the instance's lightmap, as the scene shader samples it (UV2 x scale + offset, slice).
		LMRecord lr;
		if (lm_on && src.instance < insts.size() && insts[src.instance].lightmap.is_valid() && insts[src.instance].lightmap_slice >= 0) {
			const RendererSceneRender::RealismRTInstance &ri = insts[src.instance];
			int64_t ti = lm_textures.find(ri.lightmap);
			if (ti < 0 && lm_textures.size() < MAX_LIGHTMAP_TEXTURES) {
				lm_textures.push_back(ri.lightmap);
				ti = lm_textures.size() - 1;
			}
			LMGeometry *lg = ti >= 0 ? lm_geometry.getptr(src.geometry_key) : nullptr;
			if (ti >= 0 && lg == nullptr) {
				if (stats.readbacks < budget) {
					stats.readbacks++;
					LMGeometry ng;
					_build_lm_geometry(src, ri, ng);
					lm_geometry.insert(src.geometry_key, ng);
					lg = lm_geometry.getptr(src.geometry_key);
				} else {
					records_pending = true;
					stats.pending++;
				}
			}
			if (lg && lg->valid) {
				const bool sh = lst->lightmap_uses_spherical_harmonics(ri.lightmap);
				lr.tri_offset = lg->offset;
				lr.tex = uint32_t(ti) | (uint32_t(ri.lightmap_slice) << 8) | (sh ? 0x80000000u : 0u);
				lr.inv_baked = 1.0f / MAX(lst->lightmap_get_baked_exposure_normalization(ri.lightmap), 1e-6f);
				lr.uv_scale[0] = ri.lightmap_uv_scale.position.x;
				lr.uv_scale[1] = ri.lightmap_uv_scale.position.y;
				lr.uv_scale[2] = ri.lightmap_uv_scale.size.x;
				lr.uv_scale[3] = ri.lightmap_uv_scale.size.y;
				stats.lightmapped++;
			}
		}
		lm_records[i] = lr;
		if (hm_on) {
			HMRecord hr;
			_hm_material(src.material, hr);
			if (hr.albedo_tex != 0xFFFFFFFF || hr.rough_tex != 0xFFFFFFFF || hr.metal_tex != 0xFFFFFFFF || src.material.is_valid()) {
				HMGeometry *hg = nullptr;
				if (src.instance < insts.size()) {
					const uint64_t hk = src.geometry_key * 31u + src.lod;
					hg = hm_geometry.getptr(hk);
					if (hg == nullptr) {
						if (stats.readbacks < budget) {
							stats.readbacks++;
							HMGeometry ng;
							_build_hm_geometry(src, insts[src.instance], ng);
							hm_geometry.insert(hk, ng);
							hg = hm_geometry.getptr(hk);
						} else {
							records_pending = true;
							stats.pending++;
						}
					}
				}
				// Without UVs the record keeps its factors (no textures) and its flat triangle normals.
				hr.tri_offset = hg && hg->valid ? hg->offset : 0xFFFFFFFE;
				if (hr.tri_offset == 0xFFFFFFFE) {
					hr.albedo_tex = hr.rough_tex = hr.metal_tex = 0xFFFFFFFF;
				}
				stats.hm_records++;
			}
			// rt_ref_emitters: the record's emissive triangles (texel emission: the material's colour x energy and its
			// texture; else the GI record's emission, which holds the texture's mean).
			if (src.instance < insts.size()) {
				const bool tx = hr.emission_tex != 0xFFFFFFFF && hr.tri_offset < 0xFFFFFFFE;
				const Color ec = tx ? Color(hr.emission[0], hr.emission[1], hr.emission[2]) : mi.emission;
				const uint32_t lb = _build_emitters(src, insts[src.instance], i, hr, ec, tx ? hm_textures[hr.emission_tex] : RID());
				if (lb != 0xFFFFFFFF) {
					hr.light_base = 1 + lb; // the uploaded index (after the header element)
					if (hr.light_base < (1u << 24)) {
						records[i].flags |= hr.light_base << 8; // em_tex / em_nee: the GI passes find the table through the record
					}
					stats.em_records++;
				}
			}
			hm_records[i] = hr;
		}
	}
	if (hm_on) {
		_upload_emitters();
	}
	hm_on_built = hm_on;
	if (hm_on) {
		hm_serial++;
	}
	records_hash = h;
	stats.records = records.size();
	stats.geometries = geometry_normals.size();
	stats.triangles = tri_normals.size();

	RD *rd = RD::get_singleton();
	if (!records.is_empty()) {
		if (records.size() > records_capacity) {
			rd->free_rid(records_buffer);
			records_capacity = Math::next_power_of_2(records.size());
			records_buffer = rd->storage_buffer_create(records_capacity * sizeof(GIRecord));
		}
		rd->buffer_update(records_buffer, 0, records.size() * sizeof(GIRecord), records.ptr());
		if (lm_records.size() > lm_records_capacity) {
			rd->free_rid(lm_records_buffer);
			lm_records_capacity = Math::next_power_of_2(lm_records.size());
			lm_records_buffer = rd->storage_buffer_create(lm_records_capacity * sizeof(LMRecord));
		}
		rd->buffer_update(lm_records_buffer, 0, lm_records.size() * sizeof(LMRecord), lm_records.ptr());
	}
	if (!hm_records.is_empty()) {
		if (hm_records.size() > hm_records_capacity) {
			rd->free_rid(hm_records_buffer);
			hm_records_capacity = Math::next_power_of_2(hm_records.size());
			hm_records_buffer = rd->storage_buffer_create(hm_records_capacity * sizeof(HMRecord));
		}
		rd->buffer_update(hm_records_buffer, 0, hm_records.size() * sizeof(HMRecord), hm_records.ptr());
	}
	if (hm_tris_dirty && !hm_tris.is_empty()) {
		if (hm_tris.size() > hm_tris_capacity) {
			rd->free_rid(hm_tris_buffer);
			hm_tris_capacity = Math::next_power_of_2(hm_tris.size());
			hm_tris_buffer = rd->storage_buffer_create(hm_tris_capacity * 4);
		}
		rd->buffer_update(hm_tris_buffer, 0, hm_tris.size() * 4, hm_tris.ptr());
		hm_tris_dirty = false;
	}
	if (lm_tris_dirty && !lm_tris.is_empty()) {
		if (lm_tris.size() > lm_tris_capacity) {
			rd->free_rid(lm_tris_buffer);
			lm_tris_capacity = Math::next_power_of_2(lm_tris.size());
			lm_tris_buffer = rd->storage_buffer_create(lm_tris_capacity * 4);
		}
		rd->buffer_update(lm_tris_buffer, 0, lm_tris.size() * 4, lm_tris.ptr());
		lm_tris_dirty = false;
	}
	if (normals_dirty && !tri_normals.is_empty()) {
		if (tri_normals.size() > normals_capacity) {
			rd->free_rid(normals_buffer);
			normals_capacity = Math::next_power_of_2(tri_normals.size());
			normals_buffer = rd->storage_buffer_create(normals_capacity * 4);
		}
		rd->buffer_update(normals_buffer, 0, tri_normals.size() * 4, tri_normals.ptr());
		normals_dirty = false;
	}
}

bool RealismGI::update(RealismRT *p_rt, const FrameInputs &p_in) {
	if (!is_supported() || p_rt == nullptr) {
		return false;
	}
	const uint64_t t0 = OS::get_singleton()->get_ticks_usec();
	if (!p_rt->update_scene()) {
		return ready; // No TLAS this frame: keep sampling the last volume.
	}
	RID tlas = p_rt->get_tlas();
	_update_grid(p_rt);
	_update_records(p_rt);
	if (tlas.is_null() || records.is_empty() || total_probes == 0) {
		return ready;
	}

	RD *rd = RD::get_singleton();
	MaterialStorage *mat_storage = MaterialStorage::get_singleton();
	TextureStorage *ts = TextureStorage::get_singleton();
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();

	// Probes updated this frame: every probe for the first frames after a reset; then the ones within
	// ddgi_near_radius of the camera every frame, and a 1/ddgi_update_div round-robin share of the rest.
	const uint32_t div = uint32_t(CLAMP(int(_p("ddgi_update_div", 1.0f)), 1, 16));
	const uint32_t phase = uint32_t(frame % div);
	const float near_r = _p("ddgi_near_radius", 4.0f);
	const Vector3 cam = p_in.cam_transform.origin;
	probe_list.clear();
	{
		const bool all = div == 1 || frames_since_reset < 4;
		uint32_t near_count = 0;
		for (uint32_t i = 0; i < total_probes; i++) {
			if (all || (i % div) == phase) {
				probe_list.push_back(i);
				continue;
			}
			const uint32_t x = i % uint32_t(grid_counts.x);
			const uint32_t y = (i / uint32_t(grid_counts.x)) % uint32_t(grid_counts.y);
			const uint32_t z = i / uint32_t(grid_counts.x * grid_counts.y);
			const Vector3 pos = grid_origin + Vector3(x, y, z) * grid_spacing;
			if (pos.distance_squared_to(cam) < near_r * near_r) {
				probe_list.push_back(i);
				near_count++;
			}
		}
		stats.probes_near = near_count;
	}
	const uint32_t slots = probe_list.size();
	if (slots > 0) {
		rd->buffer_update(probe_list_buffer, 0, slots * sizeof(uint32_t), probe_list.ptr());
	}

	// Rotation of the blended rays (uniform random quaternion, Shoemake): a fresh one every frame, or with
	// ddgi_rotation_cycle = N > 0, N fixed rotations in turn (the irradiance then converges to a fixed estimate
	// instead of a random walk: steadier frame to frame, the same mean).
	static RandomPCG rng(0x5eed);
	float u1, u2, u3;
	const int cycle = int(_p("ddgi_rotation_cycle", 0.0f));
	if (cycle > 0) {
		RandomPCG crng(0x9e3779b97f4a7c15ull + uint64_t(frame % uint64_t(cycle)) * 0x2545f4914f6cdd1dull);
		u1 = crng.randf();
		u2 = crng.randf();
		u3 = crng.randf();
	} else {
		u1 = rng.randf();
		u2 = rng.randf();
		u3 = rng.randf();
	}
	const Quaternion q(Math::sqrt(1.0f - u1) * Math::sin(Math::TAU * u2), Math::sqrt(1.0f - u1) * Math::cos(Math::TAU * u2), Math::sqrt(u1) * Math::sin(Math::TAU * u3), Math::sqrt(u1) * Math::cos(Math::TAU * u3));

	const int rows = int((total_probes + probes_per_row - 1) / probes_per_row);
	const float min_spacing = MIN(grid_spacing.x, MIN(grid_spacing.y, grid_spacing.z));
	ParamsUBO u = {};
	for (int a = 0; a < 3; a++) {
		u.grid_origin[a] = grid_origin[a];
		u.grid_spacing[a] = grid_spacing[a];
		u.grid_counts[a] = grid_counts[a];
	}
	u.grid_spacing[3] = min_spacing;
	// ddgi_behind_weight: weight factor of probes behind the shaded surface's plane (1 = RTXGI's wrap weighting only).
	u.grid_origin[3] = CLAMP(_p("ddgi_behind_weight", 1.0f), 0.0f, 1.0f);
	u.grid_counts[3] = int32_t(total_probes);
	u.atlas[0] = probes_per_row;
	u.atlas[1] = IRRADIANCE_INTERIOR;
	u.atlas[2] = DISTANCE_INTERIOR;
	u.atlas[3] = rays;
	u.atlas_inv_size[0] = 1.0f / float(probes_per_row * (IRRADIANCE_INTERIOR + 2));
	u.atlas_inv_size[1] = 1.0f / float(rows * (IRRADIANCE_INTERIOR + 2));
	u.atlas_inv_size[2] = 1.0f / float(probes_per_row * (DISTANCE_INTERIOR + 2));
	u.atlas_inv_size[3] = 1.0f / float(rows * (DISTANCE_INTERIOR + 2));
	// Sampling biases (m). ddgi_normal_bias_rel / ddgi_view_bias_rel > 0 scale them with the probe spacing instead, so a
	// coarser grid (realtime_high: 1 m) keeps the same leak protection at thin walls and corners as the tuned 0.75 m.
	const float nb_rel = _p("ddgi_normal_bias_rel", 0.0f);
	const float vb_rel = _p("ddgi_view_bias_rel", 0.0f);
	u.bias[0] = nb_rel > 0.0f ? nb_rel * min_spacing : _p("ddgi_normal_bias", 0.04f);
	u.bias[1] = vb_rel > 0.0f ? vb_rel * min_spacing : _p("ddgi_view_bias", 0.12f);
	u.bias[2] = grid_spacing.length() * 1.5f;
	u.bias[3] = _p("ddgi_gain", 1.0f);
	_store_basis(Basis(q), u.ray_rotation);
	MaterialStorage::store_transform(p_in.cam_transform, u.cam_to_world);
	_store_basis(p_in.sky_orientation.inverse(), u.sky_xform);
	u.sky[0] = p_in.radiance_border_size;
	u.sky[1] = p_in.ibl_exposure * _p("ddgi_sky_gain", 1.0f);
	u.sky[2] = _p("ddgi_sky_lod", 0.0f);
	u.sky[3] = p_in.radiance_valid ? 1.0f : 0.0f;
	u.trace[0] = CLAMP(_p("ddgi_hysteresis", 0.97f), 0.0f, 0.999f);
	u.trace[1] = _p("ddgi_bounce_gain", 1.0f);
	u.trace[2] = _p("ddgi_shadow_bias", 0.02f);
	u.trace[3] = _p("ddgi_max_distance", 100.0f);
	u.relocate[0] = _p("ddgi_min_frontface", 0.2f * min_spacing);
	u.relocate[1] = _p("ddgi_backface_threshold", 0.25f);
	u.relocate[2] = _p("ddgi_change_threshold", 0.25f);
	u.relocate[3] = _p("ddgi_brightness_threshold", 4.0f);
	u.misc[0] = p_in.directional_light_count;
	u.misc[1] = uint32_t(fixed_rays);
	u.misc[2] = uint32_t(MIN(frames_since_reset, uint64_t(0x7FFFFFFF)));
	u.ambient[0] = p_in.ambient_color.r;
	u.ambient[1] = p_in.ambient_color.g;
	u.ambient[2] = p_in.ambient_color.b;
	// ddgi_specular: the scene shader occludes the sky's specular by the volume (see scene_forward_clustered.glsl).
	u.ambient[3] = CLAMP(_p("ddgi_specular", 0.0f), 0.0f, 1.0f);
	// Local-light shadow rays (the volume's ddgi_local_lights = 2 and the scene shader's rt_local_shadows): rt_local_near
	// stops them that far short of the light (a shadow map's near plane: the lamp's own bulb / socket), rt_local_cull = 1
	// ignores surfaces facing the receiver, i.e. what a shadow map drawn from the light back-face culls (the inside of
	// a shade or a recessed can, seen from its own lamp). Two-sided materials always block.
	u.local[0] = MAX(_p("rt_local_near", 0.0f), 0.0f);
	u.local[1] = _p("rt_local_cull", 0.0f) > 0.5f ? 1.0f : 0.0f;
	// ddgi_change_rel > 0: the blend's fast adaptation triggers on a change larger than this fraction of the texel's
	// brightness (unit-independent) instead of the absolute ddgi_change_threshold.
	u.local[2] = MAX(_p("ddgi_change_rel", 0.0f), 0.0f);
	// ddgi_change_noise = k > 0: the fast adaptation also needs the change to exceed k times the texel's running noise
	// level (a running mean of its per-frame |change|, kept in the irradiance atlas' alpha), so ray noise from small,
	// bright sources (a sun patch) no longer switches the history off at random texels (slow blotches on flat walls).
	u.extra[0] = MAX(_p("ddgi_change_noise", 0.0f), 0.0f);
	// ddgi_emissive = g > 0: GI rays add the hit surface's emission (MaterialInfo::emission) x g. Emissive surfaces then
	// light the room through the volume (cove LED strips, glowing shades, screens); non-shadow-casting emissive surfaces
	// enter the TLAS for the probe rays only (RealismRT, instance mask 0x04). In the volume's units: unexposed, or
	// exposed (x the camera exposure, as the light buffers) without ddgi_unexposed.
	u.extra[1] = MAX(_p("ddgi_emissive", 0.0f), 0.0f) * (_p("ddgi_unexposed", 0.0f) > 0.5f ? 1.0f : p_in.exposure);
	// ddgi_adapt_frames = N > 0: the blend's fast adaptation follows scene events instead of per-texel changes. The
	// per-texel trigger (a single frame's estimate differing from the history by more than ddgi_change_threshold) fires
	// on ray noise too, mostly upward when a few rays find a small bright source, so it kept the volume noisy (slow
	// blotches on flat walls) and biased. Instead, when the lighting changes (directional lights, local lights, sky,
	// quantised so a drift below ~1 % / 0.25 degrees doesn't count) or the RT scene's topology changes (objects added /
	// removed, not moved), the next N frames blend with hysteresis ddgi_adapt_hysteresis (0.5); otherwise the plain
	// ddgi_hysteresis, never the per-texel trigger. extra.z: this frame's event hysteresis (0 = none), extra.w: 1 =
	// per-texel trigger off.
	{
		const int adapt_frames = int(_p("ddgi_adapt_frames", 0.0f));
		u.extra[2] = 0.0f;
		u.extra[3] = 0.0f;
		if (adapt_frames > 0) {
			uint64_t lh = 14695981039346656037ull;
			auto mixq = [&](float p_v, float p_q) {
				const int64_t q = int64_t(Math::round(p_v / p_q));
				for (int b = 0; b < 8; b++) {
					lh = (lh ^ ((uint64_t(q) >> (8 * b)) & 0xFF)) * 1099511628211ull;
				}
			};
			auto mix64 = [&](uint64_t p_v) {
				for (int b = 0; b < 8; b++) {
					lh = (lh ^ ((p_v >> (8 * b)) & 0xFF)) * 1099511628211ull;
				}
			};
			mix64(p_in.light_hash);
			mix64(p_rt->get_tlas_topology_hash());
			mix64(p_in.radiance_texture.get_id());
			mixq(p_in.radiance_valid ? 1.0f : 0.0f, 1.0f);
			// Light energies in the GI records carry the camera exposure (unexposed volume: divided out here), so an
			// exposure change alone is not a lighting change. Log scale: 1/64 stop steps.
			const float inv_exp = 1.0f / MAX(p_in.exposure, 1e-12f);
			mixq(Math::log2(MAX(p_in.ibl_exposure * inv_exp, 1e-12f)), 1.0f / 64.0f);
			for (int a = 0; a < 3; a++) {
				mixq(p_in.sky_orientation.rows[a].x, 1.0f / 256.0f);
				mixq(p_in.sky_orientation.rows[a].y, 1.0f / 256.0f);
				mixq(p_in.sky_orientation.rows[a].z, 1.0f / 256.0f);
			}
			for (uint32_t i = 0; i < p_in.local_light_count; i++) {
				const LocalLight &l = p_in.local_lights[i];
				for (int a = 0; a < 3; a++) {
					mixq(l.position[a], 0.005f);
					mixq(l.direction[a], 1.0f / 256.0f);
					mixq(Math::log2(MAX(Math::abs(l.color[a]) * inv_exp, 1e-12f)), 1.0f / 64.0f);
				}
				mixq(float(l.flags), 1.0f);
				mixq(l.cos_spot, 1.0f / 256.0f);
				mixq(l.inv_range, 1e-3f);
				mixq(float(l.ies[1] & 0xFFu), 1.0f);
			}
			if (lh != lighting_hash) {
				if (lighting_hash != 0) {
					adapt_left = uint32_t(adapt_frames);
				}
				lighting_hash = lh;
			}
			u.extra[3] = 1.0f;
			if (adapt_left > 0) {
				u.extra[2] = CLAMP(_p("ddgi_adapt_hysteresis", 0.5f), 0.001f, 0.999f);
				adapt_left--;
			}
			stats.adapting = adapt_left > 0 || u.extra[2] > 0.0f;
		}
	}
	u.misc[3] = (_p("ddgi_relocate", 1.0f) > 0.5f ? 1u : 0u) | (_p("ddgi_classify", 1.0f) > 0.5f ? 2u : 0u) | (_p("ddgi_shadows", 1.0f) > 0.5f ? 4u : 0u);
	// ddgi_behind_outdoor = f > 0: the behind-plane fade (ddgi_behind_weight) only applies to "outdoor" probes, whose
	// fixed rays escape to the sky more than fraction f (above a roof slab, outside a wall); bits 8-15 of misc.w.
	u.misc[3] |= uint32_t(CLAMP(_p("ddgi_behind_outdoor", 0.0f), 0.0f, 1.0f) * 255.0f + 0.5f) << 8;
	// gi_backface (bits 16-17; ue-parity A1, default 0): what a GI ray that hits a one-sided surface from behind carries.
	// 0: nothing (probe rays are left out of the blend; a world-cache cell's cosine ray counts as black). 1: the
	// world-cache cell leaves such rays out and averages its front hits (as the probe blend does). 2: the hit shades as
	// two-sided (flipped normal), as Cycles does for every mesh; probe fixed rays still report the backface (relocation).
	u.misc[3] |= uint32_t(CLAMP(int(_p("gi_backface", 0.0f) + 0.5f), 0, 2)) << 16;
	// ddgi_min_visibility: probe samples whose summed (trilinear-weighted) Chebyshev visibility is below it fade to black
	// instead of renormalising occluded probes to full weight (0 = off). Bits 24-31.
	u.misc[3] |= uint32_t(CLAMP(_p("ddgi_min_visibility", 0.0f), 0.0f, 1.0f) * 255.0f + 0.5f) << 24;
	// ddgi_unexposed = 1: the volume holds radiance without the camera exposure. The light buffers (sun, local lights)
	// and the sky's IBL scale carry the camera's exposure normalization, so a volume accumulated over frames in those
	// units was stale by the exposure ratio for many frames whenever the exposure changed (the hysteresis and the
	// multi-bounce feedback converge slowly), and reflection-probe captures, whose lights carry no exposure, read it
	// exposure-times too bright. The trace scales its light inputs by 1 / exposure (local.w); readers scale a sample
	// by their own pass's exposure (scene shader: emissive_exposure_normalization; main-view compute passes:
	// DDGI_VIEW_SCALE). The absolute thresholds of the blend scale with it, so a steady image is unchanged.
	if (_p("ddgi_specular_fill", 0.0f) > 0.5f) {
		u.misc[3] |= 16u; // DDGI_FLAG_SPEC_FILL (scene shader, ddgi_specular)
	}
	if (_p("ddgi_area_segments", 0.0f) > 0.5f) {
		u.misc[3] |= 64u; // DDGI_FLAG_AREA_SEGMENTS (realism_gi.glsl local_light_unshadowed)
	}
	// rt_ref_mode = 1: the scene shader takes the reference's gather everywhere (no fade to the original ambient outside
	// the volume's grid: the reference needs no volume). rt_ref_term (bits 18-20, scene shader): draw one lighting term
	// only, to compare with Cycles' light passes: 1 direct (sun and local lights, diffuse + specular), 2 diffuse indirect
	// (the ambient / gather), 3 specular indirect (reflections), 4 emission, 5 everything but emission.
	if (_p("rt_ref_mode", 0.0f) > 0.5f && _p("rt_ref_diffuse", 1.0f) > 0.5f) {
		u.misc[3] |= 128u; // DDGI_FLAG_REF
	}
	u.misc[3] |= uint32_t(CLAMP(int(_p("rt_ref_term", 0.0f) + 0.5f), 0, 7)) << 18;
	u.local[3] = 1.0f;
	if (_p("ddgi_unexposed", 0.0f) > 0.5f) {
		const float inv = 1.0f / MAX(p_in.exposure, 1e-6f);
		u.local[3] = inv;
		u.sky[1] *= inv;
		u.relocate[2] *= inv;
		u.relocate[3] *= inv;
		u.misc[3] |= 8u; // DDGI_FLAG_UNEXPOSED
	}
	// World radiance cache (wc_enable; realism_wc_inc.glsl): surface cells hashed by position (cell wc_cell_size x 2^LOD,
	// LOD = log2 of the distance to the camera over wc_lod_distance), normal axis and LOD. MODE_WC_UPDATE relights the
	// listed cells at their anchors every frame (cells on screen, with wc_screen: wc_rays cosine rays each; the others
	// round-robin every wc_update_div frames, wc_rays_other rays); consumers: the probe rays (wc_probe_hits, 0 by default:
	// it costs FLIP on both scenes), RT reflection / gather hits (wc_refl_hits), the screen's near-field pass (wc_screen).
	const bool wc_on = _p("wc_enable", 0.0f) > 0.5f;
	if (wc_on) {
		const uint32_t vis_max = uint32_t(CLAMP(int(_p("wc_max_visible", 16384.0f)), 64, 1 << 20));
		const uint32_t other_max = uint32_t(CLAMP(int(_p("wc_max_other", 32768.0f)), 64, 1 << 20));
		_wc_buffers(uint32_t(CLAMP(int(_p("wc_capacity", 262144.0f)), 1024, 1 << 24)), vis_max, other_max);
		if (frames_since_reset == 0 || !wc_active) { // A new volume (scene, params, GPU error) or a fresh cache: start empty.
			rd->buffer_clear(wc_keys, 0, wc_capacity * 4u);
			rd->buffer_clear(wc_cells, 0, wc_capacity * WC_CELL_BYTES);
		}
	} else if (wc_active) {
		_wc_buffers(8, 1, 1); // Off: free the table (stand-ins of one bucket stay bound).
	}
	wc_active = wc_on;
	const bool wc_screen_on = wc_on && _p("wc_screen", 0.0f) > 0.5f && gx_mode() == 0; // gx_mode > 0: the gather replaces the screen pass
	// wc_filter: cell-space denoising of the cells on screen (MODE_WC_FILTER) over a (2 r + 1)^2 neighbourhood in each cell's
	// plane; the screen pass reads the filtered E_ind (0 = off).
	const int wc_filter = wc_screen_on ? CLAMP(int(_p("wc_filter", 0.0f)), 0, 3) : 0;
	u.wc_a[0] = wc_on ? (1u | (_p("wc_probe_hits", 0.0f) > 0.5f ? 2u : 0u) | (_p("wc_refl_hits", 0.0f) > 0.5f ? 4u : 0u) | (wc_screen_on ? 8u : 0u) | (_p("wc_hit_volume", 1.0f) > 0.5f ? 16u : 0u) | (wc_filter > 0 ? 32u : 0u)) : 0u;
	u.wc_a[0] |= _em_flags(); // em_hit / em_tex / em_nee / gi_tr_off (read with the cache off too: hits, the reference)
	u.wc_a[0] |= _p("em_px_acc", 0.0f) > 0.5f ? (1u << 19) : 0u; // WC_FLAG_EM_PX_ACC (debug)
	u.wc_a[0] |= (_p("lg_mode", 0.0f) > 0.5f && lg_cluster_count > 0) ? (1u << 20) : 0u; // WC_FLAG_LG (realism_lg_inc.glsl)
	u.wc_a[0] |= _p("wc_screen_res_off", 0.0f) > 0.5f ? (1u << 23) : 0u; // WC_FLAG_RES_OFF (test: the real-time arm without its bounce)
	u.wc_a[0] |= _p("em_px_mute", 0.0f) > 0.5f ? (1u << 22) : 0u; // WC_FLAG_EM_PX_MUTE (test: the pixel term's step response)
	u.wc_a[0] |= _p("em_px_after_ao", 0.0f) > 0.5f ? (1u << 21) : 0u; // WC_FLAG_EM_PX_SEP: the pixel term as its own signal, after AO / SSIL
	u.wc_a[0] |= _p("wc_vis_rr", 1.0f) < 0.5f ? (1u << 17) : 0u; // WC_FLAG_VIS_RR_OFF (A/B: the pre-fix on-screen admission)
	u.wc_a[1] = wc_capacity;
	u.wc_a[2] = wc_frame;
	u.wc_a[3] = uint32_t(CLAMP(int(_p("wc_evict_frames", 300.0f)), 2, 100000));
	u.wc_b[0] = uint32_t(CLAMP(int(_p("wc_rays", 8.0f)), 0, 64));
	u.wc_b[1] = uint32_t(CLAMP(int(_p("wc_visible_frames", 30.0f)), 1, 100000));
	u.wc_b[2] = uint32_t(CLAMP(int(_p("wc_update_div", 4.0f)), 1, 64));
	u.wc_b[3] = records.size();
	u.wc_c[0] = MAX(_p("wc_cell_size", 0.05f), 0.005f);
	u.wc_c[1] = MAX(_p("wc_lod_distance", 2.0f), 0.1f);
	u.wc_c[2] = 1.0f / MAX(_p("wc_max_samples", 64.0f), 1.0f);
	u.wc_c[3] = u.extra[2] > 0.0f ? 1.0f - u.extra[2] : 0.0f; // a lighting event (ddgi_adapt_frames): the volume's event weight
	u.wc_d[0] = wc_list_visible;
	u.wc_d[1] = wc_list_capacity - wc_list_visible;
	u.wc_d[2] = uint32_t(CLAMP(int(_p("wc_screen_min_samples", 4.0f)), 1, 65000));
	// Ray hits integrate many samples (a probe's 64 rays, a cell's cosine rays): coarser cells than the screen's
	// (wc_hit_lod_bias LODs: 4x the cell size by default), so they share fewer, better-sampled cells; reflections 1.
	u.wc_d[3] = uint32_t(CLAMP(int(_p("wc_hit_lod_bias", 2.0f)), 0, 15)) | (uint32_t(CLAMP(int(_p("wc_refl_lod_bias", 1.0f)), 0, 15)) << 8);
	// wc_rays_other: cosine rays per update of the cells off screen (multi-bounce through the cache itself; 0 (default) = their
	// indirect light from the probe volume).
	u.wc_d[3] |= uint32_t(CLAMP(int(_p("wc_rays_other", 0.0f)), 0, 64)) << 16;
	u.wc_d[3] |= uint32_t(CLAMP(int(_p("wc_visible_div", 1.0f)), 1, 16)) << 24; // cells on screen: relit every N frames
	// wc_ray_clamp: luminance cap of a cell's cosine-ray samples (fireflies: the sky's sun disc, small bright surfaces), in
	// the unexposed volume's units (scaled like ddgi_brightness_threshold); 0 = none.
	u.wc_e[0] = MAX(_p("wc_ray_clamp", 0.0f), 0.0f) * u.local[3];
	// wc_screen_distance: the range of the cache's screen consumers from the camera (m): beyond it (faded over its last
	// 20 %) pixels keep the probe volume and reflection hits their own lighting. Far cells are coarse (LOD) and, fresh after
	// a camera jump, lit from a few anchors: the house's exterior views showed a speckled bright patch on a glossy outdoor
	// wall in 1-2 of 4 captures.
	u.wc_e[1] = MAX(_p("wc_screen_distance", 10.0f), 0.1f);
	u.wc_e[2] = float(wc_filter);
	// wc_filter_sigma: the filter's range test, in standard deviations of the two cells' noise (each cell tracks the variance
	// of its cosine rays): larger differences are real edges (contact shadows, a corner's falloff); 0 = no range test.
	u.wc_e[3] = MAX(_p("wc_filter_sigma", 3.0f), 0.0f);
	// wc_lod_dither: the screen pass picks each pixel's cell LOD with a random offset of +-wc_lod_dither / 2 octaves (per
	// pixel and frame), so a LOD boundary (cells twice as large beyond it) is not a hard seam on a wall; 0 = none.
	u.wc_f[0] = CLAMP(_p("wc_lod_dither", 0.0f), 0.0f, 1.0f);
	// ddgi_lightmap_hits: probe, cache and cell-ray hits on a lightmapped surface take its lightmap as their indirect light
	// (instead of the volume) and skip the lights baked into it (BAKE_STATIC): the volume and the cache then see the baked
	// bounce light a lightmapped room shows on screen. wc_f.y: a lightmap sample (x 1 / its baked exposure) in the
	// volume's units, as the scene shader scales both (lightmap x exposure / baked; volume x ddgi_gain [x exposure]).
	u.wc_f[1] = p_in.exposure * u.local[3] / MAX(u.bias[3], 1e-6f);
	// wc_f.z: 1 = lightmaps follow the camera exposure (camera attributes present: the scene shader shows a lightmap x
	// exposure / its baked exposure), 0 = no camera attributes: the scene shader shows it as stored (x 1, whatever its
	// baked exposure), and so must the hits (gi_lightmap).
	u.wc_f[2] = p_in.lightmap_exposure_normalized ? 1.0f : 0.0f;
	// wc_view_bias (m; 0 = off, q3-engine13): the cosine rays of a cell on screen start this far from its anchor toward
	// the camera (scaled with the distance / wc_lod_distance, like the cells), on top of the normal offset. A screen
	// anchor is visible from the camera, so that segment is free space; an anchor on a concave crease (a wall's top
	// pixel, exactly on the ceiling's plane) otherwise starts rays on the adjacent surface and hits it at t ~ 0 from
	// behind (two-sided) or slips into the slab: the gallery's two bright ceiling spots.
	u.wc_f[3] = MAX(_p("wc_view_bias", 0.0f), 0.0f);
	if (_p("ddgi_lightmap_hits", 0.0f) > 0.5f && stats.lightmapped > 0) {
		u.misc[3] |= 32u; // DDGI_FLAG_LIGHTMAP_HITS
	}
	rd->buffer_update(params_ubo, 0, sizeof(ParamsUBO), &u);

	// ddgi_local_lights (plan: local lights in the GI volume): 1 = every local light unshadowed (range falloff only),
	// 2 = shadow rays: per hit, ddgi_local_rays lights picked in proportion to their unshadowed contribution get one
	// RT shadow ray each (an unbiased estimate of the shadowed sum). Lights without shadows are always unshadowed.
	const int local_mode = int(_p("ddgi_local_lights", 0.0f));
	const uint32_t local_count = local_mode > 0 ? p_in.local_light_count : 0u;
	if (local_lights_buffer.is_null() || local_count > local_lights_capacity) {
		if (local_lights_buffer.is_valid()) {
			rd->free_rid(local_lights_buffer);
		}
		local_lights_capacity = MAX(Math::next_power_of_2(local_count), 16u);
		local_lights_buffer = rd->storage_buffer_create(local_lights_capacity * sizeof(LocalLight));
	}
	if (local_count > 0) {
		rd->buffer_update(local_lights_buffer, 0, local_count * sizeof(LocalLight), p_in.local_lights);
	}

	PushConstant pc = {};
	pc.local_count = local_count;
	pc.local_mode = uint32_t(CLAMP(local_mode, 0, 2)) | (uint32_t(CLAMP(int(_p("ddgi_local_rays", 1.0f)), 1, 8)) << 4);
	gx_local_count = local_count; // M0: the gather's shaded hits read the same lights (gx_hit_local)
	gx_local_mode = pc.local_mode;
	pc.probe_phase = phase;
	pc.probe_div = div;
	pc.probe_slots = slots;
	pc.frame = uint32_t(frame & 0xFFFFFFFF);
	// Fixed rays feed only relocation/classification: trace them (and relocate) every ddgi_relocate_every
	// frames, and on every frame of the first 30 after a reset (probes settle out of walls quickly).
	const uint64_t relocate_every = uint64_t(MAX(int(_p("ddgi_relocate_every", 4.0f)), 1));
	const bool relocate_frame = fixed_rays == 0 || frames_since_reset < 30 || (frame % relocate_every) == 0;
	pc.ray_offset = relocate_frame ? 0u : uint32_t(fixed_rays);
	const uint32_t traced_rays = uint32_t(rays) - pc.ray_offset;
	// Mean/mean^2 distances only change with geometry: blend them every ddgi_distance_every round-robin cycles
	// (cycles, not frames, so every probe phase gets its turn).
	const uint64_t distance_every = uint64_t(MAX(int(_p("ddgi_distance_every", 2.0f)), 1));
	const bool distance_frame = frames_since_reset < 4 || ((frame / div) % distance_every) == 0;

	auto set0 = [&](Mode p_mode) -> RID {
		RD::Uniform u_params(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 0, params_ubo);
		RD::Uniform u_rays(RD::UNIFORM_TYPE_IMAGE, 1, ray_data);
		RD::Uniform u_probes(RD::UNIFORM_TYPE_IMAGE, 2, probe_data);
		RD::Uniform u_list(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, probe_list_buffer);
		return cache->get_cache(shader.version_get_shader(shader_version, p_mode), 0, u_params, u_rays, u_probes, u_list);
	};
	RID linear_mip = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID mask_sampler = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED);
	RID radiance = p_in.radiance_valid && p_in.radiance_texture.is_valid() ? p_in.radiance_texture : ts->texture_rd_get_default(octmap_array ? TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_BLACK : TextureStorage::DEFAULT_RD_TEXTURE_BLACK);

	auto set_wc = [&](Mode p_mode) -> RID {
		RD::Uniform u_keys(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, wc_keys);
		RD::Uniform u_cells(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, wc_cells);
		RD::Uniform u_wlist(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, wc_list);
		RD::Uniform u_wcount(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, wc_count);
		return cache->get_cache(shader.version_get_shader(shader_version, p_mode), 2, u_keys, u_cells, u_wlist, u_wcount);
	};
	auto set_trace = [&](Mode p_mode) -> RID {
		RID sh = shader.version_get_shader(shader_version, p_mode);
		RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas);
		RD::Uniform u_rec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, records_buffer);
		RD::Uniform u_nrm(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, normals_buffer);
		RD::Uniform u_midx(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, p_rt->get_masked_index_buffer());
		RD::Uniform u_muv(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_rt->get_masked_uv_buffer());
		RD::Uniform u_mrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, p_rt->get_masked_record_buffer());
		RD::Uniform u_mtex(RD::UNIFORM_TYPE_TEXTURE, 6, p_rt->get_masked_textures_rd());
		RD::Uniform u_msamp(RD::UNIFORM_TYPE_SAMPLER, 7, mask_sampler);
		RD::Uniform u_irr(RD::UNIFORM_TYPE_TEXTURE, 8, irradiance_atlas);
		RD::Uniform u_dist(RD::UNIFORM_TYPE_TEXTURE, 9, distance_atlas);
		RD::Uniform u_lin(RD::UNIFORM_TYPE_SAMPLER, 10, linear_mip);
		RD::Uniform u_rad(RD::UNIFORM_TYPE_TEXTURE, 11, radiance);
		RD::Uniform u_lights(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 12, LightStorage::get_singleton()->get_directional_light_buffer());
		RD::Uniform u_local(RD::UNIFORM_TYPE_STORAGE_BUFFER, 13, local_lights_buffer);
		const RID ies = p_rt->get_ies_atlas();
		RD::Uniform u_ies(RD::UNIFORM_TYPE_TEXTURE, 14, ies.is_valid() ? ies : ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE));
		// ddgi_lightmap_hits: per-record lightmap data, per-triangle UV2, the lightmap textures (2D arrays).
		RD::Uniform u_lmrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 15, lm_records_buffer);
		RD::Uniform u_lmtri(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, lm_tris_buffer);
		Vector<RID> lmtex;
		const RID black_array = ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_BLACK);
		for (uint32_t i = 0; i < MAX_LIGHTMAP_TEXTURES; i++) {
			RID t = i < lm_textures.size() ? LightStorage::get_singleton()->lightmap_get_texture(lm_textures[i]) : RID();
			RID rt = t.is_valid() ? ts->texture_get_rd_texture(t) : RID();
			lmtex.push_back(rt.is_valid() ? rt : black_array);
		}
		RD::Uniform u_lmtex(RD::UNIFORM_TYPE_TEXTURE, 17, lmtex);
		RD::Uniform u_em(RD::UNIFORM_TYPE_STORAGE_BUFFER, 18, em_buffer); // em_tex / em_nee
		return cache->get_cache(sh, 1, u_tlas, u_rec, u_nrm, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_irr, u_dist, u_lin, u_rad, u_lights, u_local, u_ies, u_lmrec, u_lmtri, u_lmtex, u_em);
	};

	if (wc_on) {
		// 0. World radiance cache: evict / list (one thread per slot), size the update, relight the listed cells.
		RENDER_TIMESTAMP("Realism RT WC Update");
		const uint32_t zeros[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
		rd->buffer_update(wc_count, 0, sizeof(zeros), zeros);
		RD::ComputeListID cl = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_WC_SCAN]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_WC_SCAN), 0);
		rd->compute_list_bind_uniform_set(cl, set_wc(MODE_WC_SCAN), 2);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		rd->compute_list_dispatch_threads(cl, wc_capacity, 1, 1);
		rd->compute_list_add_barrier(cl);
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_WC_ARGS]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_WC_ARGS), 0);
		rd->compute_list_bind_uniform_set(cl, set_wc(MODE_WC_ARGS), 2);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		rd->compute_list_dispatch(cl, 1, 1, 1);
		rd->compute_list_add_barrier(cl);
		rd->compute_list_end();
		cl = rd->compute_list_begin();
		rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_WC_UPDATE]);
		rd->compute_list_bind_uniform_set(cl, set0(MODE_WC_UPDATE), 0);
		rd->compute_list_bind_uniform_set(cl, set_trace(MODE_WC_UPDATE), 1);
		rd->compute_list_bind_uniform_set(cl, set_wc(MODE_WC_UPDATE), 2);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
		// A direct dispatch over the whole list (threads past this frame's count return at once): the indirect dispatch
		// (wc_count[4..6]) never ran on Metal in wip1-3 (no cell was ever relit).
		rd->compute_list_dispatch_threads(cl, wc_list_capacity, 1, 1);
		if (wc_filter > 0) {
			// wc_filter: the cells on screen, denoised over their neighbours (after every update of this frame).
			rd->compute_list_add_barrier(cl);
			rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_WC_FILTER]);
			rd->compute_list_bind_uniform_set(cl, set0(MODE_WC_FILTER), 0);
			rd->compute_list_bind_uniform_set(cl, set_wc(MODE_WC_FILTER), 2);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch_threads(cl, wc_list_visible, 1, 1);
		}
		rd->compute_list_end();
	}
	wc_frame++;

	if (slots > 0) {
		// 1. Trace. (Each pass in its own compute list after a profile marker: per-pass GPU times.)
		RENDER_TIMESTAMP("Realism RT GI Trace");
		RD::ComputeListID cl = rd->compute_list_begin();
		{
			rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_TRACE]);
			rd->compute_list_bind_uniform_set(cl, set0(MODE_TRACE), 0);
			rd->compute_list_bind_uniform_set(cl, set_trace(MODE_TRACE), 1);
			rd->compute_list_bind_uniform_set(cl, set_wc(MODE_TRACE), 2);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch_threads(cl, traced_rays, slots, 1);
		}
		rd->compute_list_end();
		// 2. Irradiance and distance blending (one workgroup per probe).
		RENDER_TIMESTAMP("Realism RT GI Blend");
		cl = rd->compute_list_begin();
		{
			RID sh = shader.version_get_shader(shader_version, MODE_BLEND_IRRADIANCE);
			RD::Uniform u_atlas(RD::UNIFORM_TYPE_IMAGE, 0, irradiance_atlas);
			rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_BLEND_IRRADIANCE]);
			rd->compute_list_bind_uniform_set(cl, set0(MODE_BLEND_IRRADIANCE), 0);
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_atlas), 1);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch(cl, slots, 1, 1);
		}
		if (distance_frame) {
			RID sh = shader.version_get_shader(shader_version, MODE_BLEND_DISTANCE);
			RD::Uniform u_atlas(RD::UNIFORM_TYPE_IMAGE, 0, distance_atlas);
			rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_BLEND_DISTANCE]);
			rd->compute_list_bind_uniform_set(cl, set0(MODE_BLEND_DISTANCE), 0);
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_atlas), 1);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch(cl, slots, 1, 1);
		}
		rd->compute_list_end();
		// 3. Relocation and classification (for the next frame's trace), on relocation frames.
		RENDER_TIMESTAMP("Realism RT GI Relocate");
		cl = rd->compute_list_begin();
		if (relocate_frame) {
			rd->compute_list_bind_compute_pipeline(cl, pipelines[MODE_RELOCATE]);
			rd->compute_list_bind_uniform_set(cl, set0(MODE_RELOCATE), 0);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(PushConstant));
			rd->compute_list_dispatch_threads(cl, slots, 1, 1);
		}
		rd->compute_list_end();
	}

	frame++;
	frames_since_reset++;
	ready = frames_since_reset >= 1; // The first frame after a reset updates every probe.

	stats.probes = total_probes;
	stats.probes_updated = slots;
	stats.rays = slots * traced_rays;
	stats.update_usec = OS::get_singleton()->get_ticks_usec() - t0;
	if (Realism *rs = Realism::get_singleton()) {
		rs->set_stat("gi_probes", stats.probes);
		rs->set_stat("gi_em_flags", double(_em_flags())); // em_hit 64, em_tex 128, gi_tr_off 256, em_nee << 9, em_nee_m << 11
		rs->set_stat("gi_em_tris", stats.em_tris); // the emitter table as built (every path, not only the reference)
		rs->set_stat("gi_em_records", stats.em_records);
		rs->set_stat("gi_grid_x", grid_counts.x);
		rs->set_stat("gi_grid_y", grid_counts.y);
		rs->set_stat("gi_grid_z", grid_counts.z);
		rs->set_stat("gi_spacing", grid_spacing.x);
		rs->set_stat("gi_source", _p("ddgi_bounds_set", 0.0f) > 0.5f ? 1.0 : 0.0); // 1 = app-set box, 0 = scene auto-fit
		rs->set_stat("gi_min_x", grid_origin.x);
		rs->set_stat("gi_min_y", grid_origin.y);
		rs->set_stat("gi_min_z", grid_origin.z);
		rs->set_stat("gi_probes_updated", stats.probes_updated);
		rs->set_stat("gi_probes_near", stats.probes_near);
		rs->set_stat("gi_rays", stats.rays);
		rs->set_stat("gi_records", stats.records);
		rs->set_stat("gi_records_view_emission", stats.records_view_emission);
		rs->set_stat("gi_materials_refreshed", stats.materials_refreshed);
		rs->set_stat("gi_lightmapped", stats.lightmapped); // ddgi_lightmap_hits: instances whose hits read their lightmap
		rs->set_stat("gi_geometries", stats.geometries);
		rs->set_stat("gi_triangles", stats.triangles);
		rs->set_stat("gi_readbacks", stats.readbacks);
		rs->set_stat("gi_pending", stats.pending);
		rs->set_stat("gi_materials", stats.materials);
		rs->set_stat("gi_materials_unknown", stats.materials_unknown);
		rs->set_stat("gi_adapting", stats.adapting ? 1.0 : 0.0);
		rs->set_stat("gi_textures", stats.textures);
		rs->set_stat("gi_normal_agree", stats.normal_agree);
		rs->set_stat("gi_update_cpu_ms", stats.update_usec / 1000.0);
		rs->set_stat("gi_frames", double(frames_since_reset));
		// Optional probe-state read-back (stalls): inactive and relocated probe counts.
		const int every = int(_p("ddgi_stats_every", 0.0f));
		if (every > 0 && (frame % uint64_t(every)) == 0) {
			Vector<uint8_t> d = rd->texture_get_data(probe_data, 0);
			const float *f = (const float *)d.ptr();
			uint32_t inactive = 0, moved = 0;
			for (uint32_t i = 0; i < total_probes && (i + 1) * 16 <= uint32_t(d.size()); i++) {
				const float *p = f + i * 4;
				inactive += p[3] < 0.5f ? 1 : 0;
				moved += (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]) > 1e-4f ? 1 : 0;
			}
			rs->set_stat("gi_inactive", inactive);
			rs->set_stat("gi_relocated", moved);
			if (wc_active) { // World cache occupancy (the counters of this frame's scan).
				Vector<uint8_t> c = rd->buffer_get_data(wc_count);
				if (c.size() >= 32) {
					const uint32_t *w = (const uint32_t *)c.ptr();
					rs->set_stat("wc_live", w[7]);
					rs->set_stat("wc_listed_visible", w[0]);
					rs->set_stat("wc_listed_other", w[1]);
					rs->set_stat("wc_slots", wc_capacity);
					if (c.size() >= 40) { // On-screen cells (last frame) against the relight budget: cells over it take turns.
						rs->set_stat("wc_onscreen", w[9]);
						rs->set_stat("wc_vis_budget", wc_list_visible);
						rs->set_stat("wc_vis_over", w[0] > wc_list_visible ? 1.0 : 0.0);
						if (w[0] > wc_list_visible) {
							print_line(vformat("Realism WC WARNING: %d on-screen relight candidates over the budget of %d (wc_max_visible); %d cells on screen.", w[0], wc_list_visible, w[9]));
						}
					}
					print_line(vformat("Realism WC: %d live cells of %d slots, relit %d on screen + %d others (frame %d).", w[7], wc_capacity, MIN(w[0], wc_list_visible), MIN(w[1], wc_list_capacity - wc_list_visible), wc_frame));
				}
				// REALISM_WC_DUMP=<path prefix>: the whole table (header, keys, cells) for offline analysis.
				const String dump = OS::get_singleton()->get_environment("REALISM_WC_DUMP");
				if (!dump.is_empty()) {
					Ref<FileAccess> f = FileAccess::open(dump + itos(int64_t(wc_frame)) + ".bin", FileAccess::WRITE);
					if (f.is_valid()) {
						f->store_32(0x32435757); // "WWC2" (80-byte cells since q3-engine10; "WWC1": 64)
						f->store_32(wc_capacity);
						f->store_32(wc_frame);
						const Vector3 cam = p_in.cam_transform.origin;
						f->store_float(cam.x);
						f->store_float(cam.y);
						f->store_float(cam.z);
						f->store_float(_p("wc_cell_size", 0.05f));
						f->store_float(_p("wc_lod_distance", 2.0f));
						Vector<uint8_t> k = rd->buffer_get_data(wc_keys);
						Vector<uint8_t> cells = rd->buffer_get_data(wc_cells);
						f->store_buffer(k.ptr(), k.size());
						f->store_buffer(cells.ptr(), cells.size());
					}
				}
			}
		}
	}
	return ready;
}

/* RT reflections */

bool RealismGI::reflections_supported() {
	if (refl_initialized) {
		return refl_supported;
	}
	refl_initialized = true;
	if (!is_supported()) {
		return false;
	}
	RD *rd = RD::get_singleton();
	Vector<String> modes;
	modes.push_back("\n#define MODE_TRACE\n");
	modes.push_back("\n#define MODE_TEMPORAL\n");
	modes.push_back("\n#define MODE_DENOISE\n");
	modes.push_back("\n#define MODE_TRACE\n#define GATHER\n");
	modes.push_back("\n#define MODE_TEMPORAL\n#define GATHER\n");
	modes.push_back("\n#define MODE_DENOISE\n#define GATHER\n");
	modes.push_back("\n#define MODE_TRACE\n#define GATHER\n#define WC_SCREEN\n"); // 6: the world cache's screen pass
	modes.push_back("\n#define MODE_TRACE\n#define GATHER\n#define SP_TRACE\n"); // 7-9: M0 arm S (gx_mode 2)
	modes.push_back("\n#define MODE_TRACE\n#define GATHER\n#define SP_INTEGRATE\n");
	modes.push_back("\n#define MODE_TRACE\n#define GATHER\n#define SP_RESOLVE\n");
	modes.push_back("\n#define MODE_TRACE\n#define GATHER\n#define REF_PT\n"); // 10: rt_ref_mode
	modes.push_back("\n#define MODE_TEMPORAL\n#define GATHER\n#define EM_PX\n"); // 11-12: em_px_filter (em_pixel v2 step 3)
	modes.push_back("\n#define MODE_DENOISE\n#define GATHER\n#define EM_PX\n");
	refl_shader.initialize(modes, octmap_array ? "\n#define USE_RADIANCE_OCTMAP_ARRAY\n" : "");
	refl_version = refl_shader.version_create();
	for (int i = 0; i < REFL_MAX; i++) {
		RID s = refl_shader.version_get_shader(refl_version, i);
		if (s.is_null()) {
			ERR_PRINT("Realism RT reflections: shader mode " + itos(i) + " failed to compile; rt_reflections stays off.");
			return false;
		}
		refl_pipelines[i] = rd->compute_pipeline_create(s);
	}
	refl_frame_ubo = rd->uniform_buffer_create(sizeof(ReflFrameUBO));
	gather_supported = true;
	for (int i = 0; i < REFL_MAX; i++) {
		RID s = refl_shader.version_get_shader(refl_version, REFL_MAX + i);
		if (s.is_null()) {
			ERR_PRINT("Realism RT gather: shader mode " + itos(i) + " failed to compile; ddgi_gather stays off.");
			gather_supported = false;
			break;
		}
		gather_pipelines[i] = rd->compute_pipeline_create(s);
	}
	gather_frame_ubo = rd->uniform_buffer_create(sizeof(ReflFrameUBO));
	{
		const uint8_t zero[16] = {};
		gx_count_buffer = rd->storage_buffer_create(16, Span<uint8_t>(zero, 16));
	}
	{
		RID s = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX);
		if (s.is_null()) {
			ERR_PRINT("Realism world cache: the screen pass failed to compile; wc_screen stays off.");
		} else {
			wc_screen_pipeline = rd->compute_pipeline_create(s);
		}
	}
	for (int i = 0; i < SP_PASS_MAX; i++) {
		RID s = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX + 1 + i);
		if (s.is_null()) {
			ERR_PRINT("Realism M0 arm S: screen-probe pass " + itos(i) + " failed to compile; gx_mode 2 runs as 0.");
			sp_pipelines[0] = RID();
			break;
		}
		sp_pipelines[i] = rd->compute_pipeline_create(s);
	}
	{
		RID s = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX + 1 + SP_PASS_MAX);
		if (s.is_null()) {
			ERR_PRINT("Realism rt_ref_mode: the reference path tracer failed to compile; rt_ref_mode stays off.");
		} else {
			ref_pipeline = rd->compute_pipeline_create(s);
		}
	}
	{
		RID st = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX + 2 + SP_PASS_MAX);
		RID sd = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX + 3 + SP_PASS_MAX);
		if (st.is_null() || sd.is_null()) {
			ERR_PRINT("Realism em_px_filter: the pixel term's filter failed to compile; em_px_filter stays off.");
		} else {
			em_temporal_pipeline = rd->compute_pipeline_create(st);
			em_denoise_pipeline = rd->compute_pipeline_create(sd);
		}
	}
	refl_supported = true;
	print_line("Realism RT reflections: ready (ray query, hit lighting).");
	return true;
}

int RealismGI::gx_mode() const {
	const int m = CLAMP(int(_p("gx_mode", 0.0f)), 0, 2);
	if (m == 2 && refl_initialized && sp_pipelines[0].is_null()) {
		return 0; // arm S failed to compile (printed once at init)
	}
	return m;
}

// gx_count read-backs (render thread, a few frames late). Counters: 0 primary rays, 1 shadow rays at hits (sun and local
// lights), 2 hits read from the world cache, 3 misses. gx_total_rays_norefl = primary + shadow + the cache's relight shadow
// rays (gx_cache_rays, from the world cache's counters) + the GI probe rays, WITHOUT the RT reflection rays (named so in
// the stat so no table can drop the qualifier; reflections are the same in every arm).
static double gx_last_cache_rays = 0.0;

void RealismGI::_gx_counts_cb(const PackedByteArray &p_data, double p_lights, double p_gi_rays) {
	Realism *rs = Realism::get_singleton();
	if (rs == nullptr || p_data.size() < 16) {
		return;
	}
	const uint32_t *c = (const uint32_t *)p_data.ptr();
	rs->set_stat("gx_rays", c[0]);
	rs->set_stat("gx_shadow_rays", c[1]);
	rs->set_stat("gx_cached_hits", c[2]);
	rs->set_stat("gx_misses", c[3]);
	rs->set_stat("gx_total_rays_norefl", double(c[0]) + double(c[1]) + gx_last_cache_rays + p_gi_rays);
}

void RealismGI::_sky_counts_cb(const PackedByteArray &p_data) {
	static uint32_t calls = 0;
	if (p_data.size() < 16 || (calls++ % 60u) != 0u) {
		return;
	}
	const uint32_t *c = (const uint32_t *)p_data.ptr();
	print_line(vformat("REF_SKY candidates %d visible %d (%.4f) picks %d visible %d (%.4f)", c[0], c[1], c[0] > 0 ? double(c[1]) / double(c[0]) : 0.0, c[2], c[3], c[2] > 0 ? double(c[3]) / double(c[2]) : 0.0));
}

void RealismGI::_gx_wc_counts_cb(const PackedByteArray &p_data, double p_lights) {
	Realism *rs = Realism::get_singleton();
	if (rs == nullptr || p_data.size() < 32) {
		return;
	}
	const uint32_t *w = (const uint32_t *)p_data.ptr();
	// Relit "other" cells x directional lights (an upper bound: lights facing away or without shadows trace none; the
	// count includes cells claimed by reflection hits).
	gx_last_cache_rays = double(w[1]) * p_lights;
	rs->set_stat("gx_cache_rays", gx_last_cache_rays);
	rs->set_stat("wc_live", w[7]);
	rs->set_stat("wc_listed_visible", w[0]);
	rs->set_stat("wc_listed_other", w[1]);
}

RID RealismGI::render_reflections(RealismRT *p_rt, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const FrameInputs &p_in, const Projection &p_projection, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform, bool p_gather) {
	if (p_gather) {
		em_px_tex = RID(); // em_px_after_ao: cleared before any early return or the reference path, so the scene never binds a stale texture
	}
	if (!reflections_supported() || p_rt == nullptr || p_rb.is_null() || p_depth.is_null() || p_normal_roughness.is_null()) {
		return RID();
	}
	if (!p_rt->update_scene()) {
		return RID();
	}
	RID tlas = p_rt->get_tlas();
	_update_records(p_rt); // Hit albedo / normals (shared with rt_gi; built here when rt_gi is off).
	if (tlas.is_null() || records.is_empty()) {
		return RID();
	}
	RD *rd = RD::get_singleton();
	MaterialStorage *mat_storage = MaterialStorage::get_singleton();
	TextureStorage *ts = TextureStorage::get_singleton();
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();

	const Size2i size = p_rb->get_internal_size();
	// The gather (p_gather) runs the same passes with the shader's GATHER variants, its own buffers, UBO and frame
	// counter (both may run in one frame).
	const StringName scope = p_gather ? RB_SCOPE_REALISM_RTG : RB_SCOPE_REALISM_RTR;
	const int mode_base = p_gather ? int(REFL_MAX) : 0;
	RID *pipelines = p_gather ? gather_pipelines : refl_pipelines;
	RID frame_ubo = p_gather ? gather_frame_ubo : refl_frame_ubo;
	const float scale = CLAMP(_p(p_gather ? "rt_gather_trace_scale" : "rt_refl_trace_scale", p_gather ? 0.5f : 1.0f), 0.25f, 1.0f);
	// M0 gx arm P (gx_mode 1): half resolution (gx_rays_level 0) or quarter (1), whatever rt_gather_trace_scale is.
	const int gx = p_gather ? gx_mode() : 0;
	// The reference estimator's dispatch (realism_rt_reflections.glsl REF_PT): rt_ref_mode's running mean at full
	// resolution, or rt_spec_rt's per-frame specular samples at the trace resolution (p_out = the noisy texture, p_accum =
	// the first ray lengths).
	// rt_diff_rt (step 2): the reservoir set (set 3, 17 images: in a-e, out a-e, previous a-e, em_px, moments) for each
	// dispatch, and the reuse passes that follow the trace in the same compute list.
	if (fg_dummy32.is_null()) {
		RD::TextureFormat tf;
		tf.width = 1;
		tf.height = 1;
		tf.usage_bits = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		tf.format = RD::DATA_FORMAT_R32G32B32A32_SFLOAT;
		fg_dummy32 = rd->texture_create(tf, RD::TextureView());
		tf.format = RD::DATA_FORMAT_R16G16B16A16_SFLOAT;
		fg_dummy16 = rd->texture_create(tf, RD::TextureView());
	}
	struct FgSet {
		RID img[17];
	};
	FgSet fg_dummy_set;
	for (int i = 0; i < 17; i++) {
		const int k = i < 15 ? i % 5 : (i == 15 ? 1 : 0); // formats: a 32, b 16, c 16, d 32, e 16; em_px 16; moments 32
		fg_dummy_set.img[i] = (k == 1 || k == 2 || k == 4) ? fg_dummy16 : fg_dummy32;
	}
	struct FgPass {
		ReflPushConstant pc;
		FgSet set;
	};
	auto fg_bind = [&](RD::ComputeListID p_cl, RID p_sh, const FgSet &p_set) {
		LocalVector<RD::Uniform> us;
		for (int i = 0; i < 17; i++) {
			us.push_back(RD::Uniform(RD::UNIFORM_TYPE_IMAGE, i, p_set.img[i]));
		}
		RID us_rid = cache->get_cache_vec(p_sh, 3, us);
		rd->compute_list_bind_uniform_set(p_cl, us_rid, 3);
	};
	auto ref_dispatch = [&](RID p_out, RID p_accum, const ReflPushConstant &p_pc, const Size2i &p_threads, const FgSet *p_set = nullptr, const LocalVector<FgPass> *p_fg = nullptr) {
		RID mask_sampler = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED);
		RID nearest = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
		RID linear_mip = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
		RID black = ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
		RID radiance = p_in.radiance_valid && p_in.radiance_texture.is_valid() ? p_in.radiance_texture : ts->texture_rd_get_default(octmap_array ? TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_BLACK : TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
		RID out = p_out;
		RID accum = p_accum;
		const bool lg_live = _lg_prepare();
		RD::ComputeListID rcl = rd->compute_list_begin();
		RID sh = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX + 1 + SP_PASS_MAX);
		RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas);
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, out);
		RD::Uniform u_rec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, records_buffer);
		RD::Uniform u_nrm(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, normals_buffer);
		RD::Uniform u_midx(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_rt->get_masked_index_buffer());
		RD::Uniform u_muv(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, p_rt->get_masked_uv_buffer());
		RD::Uniform u_mrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, p_rt->get_masked_record_buffer());
		RD::Uniform u_mtex(RD::UNIFORM_TYPE_TEXTURE, 7, p_rt->get_masked_textures_rd());
		RD::Uniform u_msamp(RD::UNIFORM_TYPE_SAMPLER, 8, mask_sampler);
		RD::Uniform u_irr(RD::UNIFORM_TYPE_TEXTURE, 9, ready && irradiance_atlas.is_valid() ? irradiance_atlas : black);
		RD::Uniform u_dist(RD::UNIFORM_TYPE_TEXTURE, 10, ready && distance_atlas.is_valid() ? distance_atlas : black);
		RD::Uniform u_pd(RD::UNIFORM_TYPE_TEXTURE, 11, ready && probe_data.is_valid() ? probe_data : black);
		RD::Uniform u_lin(RD::UNIFORM_TYPE_SAMPLER, 12, linear_mip);
		RD::Uniform u_rad(RD::UNIFORM_TYPE_TEXTURE, 13, radiance);
		RD::Uniform u_lights(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 14, LightStorage::get_singleton()->get_directional_light_buffer());
		RD::Uniform u_ddgi(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 15, params_ubo);
		RD::Uniform u_gxc(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, gx_count_buffer);
		RD::Uniform u_local(RD::UNIFORM_TYPE_STORAGE_BUFFER, 17, local_lights_buffer.is_valid() ? local_lights_buffer : records_buffer);
		const RID ies = p_rt->get_ies_atlas();
		RD::Uniform u_ies(RD::UNIFORM_TYPE_TEXTURE, 18, ies.is_valid() ? ies : ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE));
		RD::Uniform u_acc(RD::UNIFORM_TYPE_IMAGE, 19, accum);
		RD::Uniform u_hmrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 20, hm_records_buffer);
		RD::Uniform u_hmtri(RD::UNIFORM_TYPE_STORAGE_BUFFER, 21, hm_tris_buffer);
		Vector<RID> hm_tex_rd;
		{
			RID white = ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE);
			for (uint32_t i = 0; i < MAX_HIT_TEXTURES; i++) {
				RID t = i < hm_textures.size() ? ts->texture_get_rd_texture(hm_textures[i], hm_textures_srgb[i]) : RID();
				hm_tex_rd.push_back(t.is_valid() ? t : white);
			}
		}
		RD::Uniform u_hmtex(RD::UNIFORM_TYPE_TEXTURE, 22, hm_tex_rd);
		RD::Uniform u_em(RD::UNIFORM_TYPE_STORAGE_BUFFER, 23, em_buffer);
		RD::Uniform u_sky(RD::UNIFORM_TYPE_STORAGE_BUFFER, 24, sky_buffer);
		// dn2r: the pre-pass F0 target (unsigned, nearest); the white default only stands in when no target was passed.
		RD::Uniform u_f0(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 26, Vector<RID>({ mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED), p_in.f0_tex.is_valid() ? p_in.f0_tex : ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE) }));
		RD::Uniform u_dfg(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 25, Vector<RID>({ mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED), p_in.dfg_lut.is_valid() ? p_in.dfg_lut : ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE) }));
		RD::Uniform u_wkeys(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, wc_keys);
		RD::Uniform u_wcells(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, wc_cells);
		rd->compute_list_bind_compute_pipeline(rcl, ref_pipeline);
		{
			RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
			RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
			RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
			rd->compute_list_bind_uniform_set(rcl, cache->get_cache(sh, 0, u_depth, u_nr, u_frame), 0);
		}
		RD::Uniform u_lgc(RD::UNIFORM_TYPE_STORAGE_BUFFER, 27, lg_clusters_buffer);
		RD::Uniform u_lgt(RD::UNIFORM_TYPE_STORAGE_BUFFER, 28, lg_tri_buffer);
		RD::Uniform u_lgg(RD::UNIFORM_TYPE_STORAGE_BUFFER, 29, lg_grid_buffer);
		rd->compute_list_bind_uniform_set(rcl, cache->get_cache(sh, 1, u_tlas, u_out, u_rec, u_nrm, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_irr, u_dist, u_pd, u_lin, u_rad, u_lights, u_ddgi, u_gxc, u_local, u_ies, u_acc, u_hmrec, u_hmtri, u_hmtex, u_em, u_sky, u_dfg, u_f0, u_lgc, u_lgt, u_lgg), 1);
		rd->compute_list_bind_uniform_set(rcl, cache->get_cache(sh, 2, u_wkeys, u_wcells), 2);
		fg_bind(rcl, sh, p_set ? *p_set : fg_dummy_set);
		if (lg_live) {
			// The light grid's refresh (spp 0 + trace_div bit 11): last frame's queued cells get their lists.
			ReflPushConstant lpc = p_pc;
			lpc.step_size = int32_t(uint32_t(p_pc.step_size) & ~0xFFu);
			lpc.trace_div = p_pc.trace_div | (1u << 11);
			rd->compute_list_set_push_constant(rcl, &lpc, sizeof(ReflPushConstant));
			rd->compute_list_dispatch_threads(rcl, 256, MAX(1u, lg_slots / 256u), 1);
			rd->compute_list_add_barrier(rcl);
		}
		const bool sky_counting = (p_pc.trace_div & (1u << 10)) != 0u && (uint32_t(p_pc.step_size) & (1u << 27)) == 0u;
		// rt_sky_build_only 1 (cost test): the table is rebuilt every frame without sky candidates using it.
		if (((uint32_t(p_pc.denoise_scale + 0.5f) >> 8) & 63u) > 0u || _p("rt_sky_build_only", 0.0f) > 0.5f) {
			// Sky candidates: rebuild the sky table first (spp 0, one 8 x 8 group), then the trace reads it.
			ReflPushConstant bpc = p_pc;
			bpc.step_size = int32_t(uint32_t(p_pc.step_size) & ~0xFFu);
			rd->compute_list_set_push_constant(rcl, &bpc, sizeof(ReflPushConstant));
			rd->compute_list_dispatch_threads(rcl, 8, 8, 1);
			rd->compute_list_add_barrier(rcl);
		}
		rd->compute_list_set_push_constant(rcl, &p_pc, sizeof(ReflPushConstant));
		rd->compute_list_dispatch_threads(rcl, p_threads.x, p_threads.y, 1);
		if (p_fg) {
			for (const FgPass &fp : *p_fg) {
				rd->compute_list_add_barrier(rcl);
				fg_bind(rcl, sh, fp.set);
				rd->compute_list_set_push_constant(rcl, &fp.pc, sizeof(ReflPushConstant));
				rd->compute_list_dispatch_threads(rcl, p_threads.x, p_threads.y, 1);
			}
		}
		rd->compute_list_end();
		if (lg_live && _p("ddgi_stats_every", 0.0f) > 0.0f && lg_frame % 30u == 0u) {
			rd->buffer_get_data_async(lg_grid_buffer, callable_mp_static(&RealismGI::_lg_counts_cb), 0, 64);
		}
		if (sky_counting) { // rt_ref_sky_debug: the sky candidates' visibility counts (cleared after each read)
			rd->buffer_get_data_async(gx_count_buffer, callable_mp_static(&RealismGI::_sky_counts_cb), 0, 16);
			rd->buffer_clear(gx_count_buffer, 0, 16);
		}
	};
	// rt_ref_mode 1: the reference path tracer (both signals; realism_rt_reflections.glsl REF_PT). Its own branch: full
	// internal resolution, a 32-bit running mean restarted on any camera, parameter or RT scene change, no temporal or
	// denoise pass.
	// rt_ref_diffuse / rt_ref_specular = 0: that signal takes its real-time path instead (the ablation's arms).
	if (int(_p("rt_ref_mode", 0.0f)) > 0 && ref_pipeline.is_valid() && _p(p_gather ? "rt_ref_diffuse" : "rt_ref_specular", 1.0f) > 0.5f) {
		const int sig = p_gather ? 0 : 1;
		if (ref_states.size() > 64) {
			ref_states.clear(); // render buffers freed since (keys are their addresses)
		}
		RefState &st = ref_states[uint64_t(uintptr_t(p_rb.ptr())) * 2u + uint64_t(sig)];
		if (!p_rb->has_texture(scope, SNAME("ref_accum")) || p_rb->get_texture_format(scope, SNAME("ref_accum")).width != uint32_t(size.x) || p_rb->get_texture_format(scope, SNAME("ref_accum")).height != uint32_t(size.y)) {
			p_rb->clear_context(scope);
			const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT; // copy-from: ref_dump
			RID a = p_rb->create_texture(scope, SNAME("ref_accum"), RD::DATA_FORMAT_R32G32B32A32_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
			rd->texture_clear(a, Color(0, 0, 0, 0), 0, 1, 0, 1);
			RID o = p_rb->create_texture(scope, SNAME("ref_out"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
			rd->texture_clear(o, Color(0, 0, 0, 0), 0, 1, 0, 1);
			st.count = 0;
		}
		const uint64_t serial = Realism::get_singleton() ? Realism::get_singleton()->get_params_serial() : 0;
		const uint64_t th = p_rt->get_tlas_hash();
		// The projection changes every frame by the TAA / MetalFX jitter (column 2, x and y): those two are compared loosely.
		bool proj_same = true;
		for (int c = 0; c < 4 && proj_same; c++) {
			for (int r = 0; r < 4; r++) {
				const float tol = (c == 2 && r < 2) ? 0.02f : 1e-5f;
				if (Math::abs(p_projection.columns[c][r] - st.proj.columns[c][r]) > tol) {
					proj_same = false;
					break;
				}
			}
		}
		// What the paths see besides the camera and the scene's geometry: the directional lights, the local lights, the sky,
		// the exposure (the light buffers carry it) and material parameters. Any change restarts the mean.
		uint64_t lk = 14695981039346656037ull;
		auto mix = [&](const void *p_data, size_t p_len) {
			const uint8_t *b = static_cast<const uint8_t *>(p_data);
			for (size_t i = 0; i < p_len; i++) {
				lk = (lk ^ b[i]) * 1099511628211ull;
			}
		};
		mix(&p_in.light_hash, sizeof(p_in.light_hash));
		mix(&p_in.exposure, sizeof(float));
		mix(&p_in.ibl_exposure, sizeof(float));
		mix(&p_in.ambient_color, sizeof(Color));
		mix(&p_in.directional_light_count, sizeof(uint32_t));
		const uint64_t rad = p_in.radiance_valid ? p_in.radiance_texture.get_id() : 0;
		mix(&rad, sizeof(rad));
		mix(&p_in.local_light_count, sizeof(uint32_t));
		if (p_in.local_lights && p_in.local_light_count) {
			mix(p_in.local_lights, sizeof(LocalLight) * p_in.local_light_count);
		}
		const uint64_t mpv = MaterialStorage::get_singleton()->get_material_params_version();
		mix(&mpv, sizeof(mpv));
		const bool r_cam = !(p_in.cam_transform == st.cam), r_par = serial != st.serial || lk != st.light_key, r_tlas = th != st.tlas_hash || hm_serial != st.hm_serial;
		if (r_cam || !proj_same || r_par || r_tlas) {
			ref_resets[0] += r_cam ? 1 : 0; // which change restarted the mean (stats ref_resets_*)
			ref_resets[1] += proj_same ? 0 : 1;
			ref_resets[2] += r_par ? 1 : 0;
			ref_resets[3] += r_tlas ? 1 : 0;
			st.count = 0;
			st.cam = p_in.cam_transform;
			st.proj = p_projection;
			st.serial = serial;
			st.tlas_hash = th;
			st.hm_serial = hm_serial;
			st.light_key = lk;
		}
		ReflFrameUBO ubo = {};
		MaterialStorage::store_camera(p_projection.inverse(), ubo.inv_projection);
		MaterialStorage::store_transform(p_in.cam_transform, ubo.cam_to_world);
		{ Projection pp = p_prev_projection; if ((!p_gather && _p("rt_spec_rt", 0.0f) > 0.5f && _p("rt_spec_denoise", 0.0f) > 0.5f && _p("rt_spec_dn_nojit", 2.0f) > 0.5f) || (p_gather && _p("rt_gather_nojit", 0.0f) > 0.5f)) { pp.columns[2][0] = p_projection.columns[2][0]; pp.columns[2][1] = p_projection.columns[2][1]; } MaterialStorage::store_camera(pp * Projection(p_prev_cam_transform.affine_inverse()), ubo.prev_world_to_clip); } // rt_spec_dn_nojit: the previous matrix with this frame's jitter (motion without the jitter difference)
	ubo.prev_cam[0] = p_prev_cam_transform.origin.x;
	ubo.prev_cam[1] = p_prev_cam_transform.origin.y;
	ubo.prev_cam[2] = p_prev_cam_transform.origin.z;
	ubo.prev_cam[3] = (_p("rt_ref_masked_opaque", 0.0f) > 0.5f ? 1.0f : 0.0f) + (_p("rt_spec_rough_view", 0.0f) > 0.5f ? 2.0f : 0.0f) + ((_p("rt_spec_ratio", 0.0f) > 1.5f && _p("rt_spec_ratio", 0.0f) < 2.5f) || _p("rt_spec_ratio", 0.0f) > 3.5f ? 4.0f : 0.0f) + (p_in.f0_active ? 8.0f : 0.0f); // test switches
	ubo.jit_delta[2] = MAX(_p("rt_spec_max_rough", 0.0f), 0.0f); // test: rt_spec traces roughness <= this (0 = all)
	ubo.jit_delta[0] = -0.5f * (p_prev_projection.columns[2][0] - p_projection.columns[2][0]);
	ubo.jit_delta[1] = -0.5f * (p_prev_projection.columns[2][1] - p_projection.columns[2][1]);
		_store_basis(p_in.sky_orientation.inverse(), ubo.sky_xform);
		ubo.sky[0] = p_in.radiance_border_size;
		ubo.sky[1] = p_in.ibl_exposure * _p("rt_refl_sky_gain", 1.0f);
		ubo.sky[2] = _p("rt_refl_sky_max_lod", 6.0f);
		ubo.sky[3] = p_in.radiance_valid ? 1.0f : 0.0f;
		ubo.misc[0] = float(p_in.directional_light_count);
		ubo.misc[1] = _p("rt_gather_normal_bias", 0.01f);
		ubo.misc[2] = _p("rt_refl_max_distance", 100.0f);
		ubo.misc[3] = ready ? 1.0f : 0.0f;
		ubo.ambient[0] = p_in.ambient_color.r;
		ubo.ambient[1] = p_in.ambient_color.g;
		ubo.ambient[2] = p_in.ambient_color.b;
		ubo.ambient[3] = (p_gather && _p("rt_gather_nojit", 0.0f) > 0.5f) ? 32.0f : 0.0f; // rt_gather_nojit (the reservoirs' temporal pass)
		if (_p("gx_hit_local", 1.0f) > 0.5f) {
			ubo.gx_ext[0] = gx_local_count;
			ubo.gx_ext[1] = gx_local_mode;
		}
		rd->buffer_update(frame_ubo, 0, sizeof(ReflFrameUBO), &ubo);
		ReflPushConstant pc = {};
		pc.size[0] = size.x;
		pc.size[1] = size.y;
		pc.trace_size[0] = size.x;
		pc.trace_size[1] = size.y;
		pc.frame_index = st.count;
		pc.trace_div = 1u | (uint32_t(CLAMP(int(_p("rt_ref_em_debug", 0.0f)), 0, 3)) << 8) | // bits 8-9: rt_ref_em_debug (REF reads no other bit)
				(uint32_t(CLAMP(int(Math::round(_p("rt_ref_em_tol", 0.0f) * 10.0f)), 0, 65535)) << 16); // bits 16-31: rt_ref_em_tol (0.1 mm)
		// rt_ref_em_ris M (0: K = 4 MIS samples at the first surface) + 256 x rt_ref_sky_ris (sky candidates, 0 = none).
		pc.denoise_scale = float(CLAMP(int(_p("rt_ref_em_ris", 0.0f)), 0, 32) + 256 * CLAMP(int(_p("rt_ref_sky_ris", 0.0f)), 0, 32));
		pc.trace_div |= _p("rt_ref_sky_debug", 0.0f) > 0.5f ? (1u << 10) : 0u; // bit 10: the sky candidates' visible share
		pc.trace_div |= uint32_t(CLAMP(int(_p("rt_ref_first_hit", 0.0f)), 0, 3)) << 12; // bits 12-13: rt_ref_first_hit (bounce experiment)
		pc.temporal_alpha = MAX(_p("rt_ref_first_tmax", 0.0f), 0.0f); // REF only (rt mode keeps its own use)
		pc.max_roughness = MAX(_p("rt_ref_ray_length", 500.0f), 1.0f);
		const uint32_t spp = uint32_t(CLAMP(int(_p("rt_ref_spp", 1.0f)), 1, 4));
		const uint32_t bounces = uint32_t(CLAMP(int(_p("rt_ref_bounces", 4.0f)), 1, 16));
		const uint32_t max_b = uint32_t(CLAMP(int(_p("rt_ref_max_bounces", 8.0f)), int(bounces), 16));
		pc.step_size = int32_t(spp | (bounces << 8) | (max_b << 16) | (uint32_t(sig) << 24) | (uint32_t(CLAMP(int(_p("rt_ref_debug", 0.0f)), 0, 3)) << 25) | (_p("rt_ref_far", 0.0f) > 0.5f ? (1u << 30) : 0u) |
				(_p("rt_ref_exact", 0.0f) > 0.5f ? (1u << 28) : 0u) | (_p("rt_ref_cycles_side", 0.0f) > 0.5f ? (1u << 29) : 0u) |
				(_p("rt_ref_furnace", 0.0f) > 0.5f ? (1u << 31) : 0u));
		pc.rough_skip = 0x40000u; // GX_ON with hits H0: shaded hits with the local lights
		// rt_ref_view_probe 1 (specular signal; diagnostic): paths start at the camera along the view ray, written without
		// the BRDF (what the tracer sees where the camera looks: lamp shades, panes). rt_ref_ng_strict 0: the first
		// surface's geometric normal from clamped depth neighbours without the silhouette / border checks (98b5133's form).
		pc.rough_skip |= (!p_gather && _p("rt_ref_view_probe", 0.0f) > 0.5f) ? 0x1000000u : 0u;
		pc.rough_skip |= _p("rt_ref_ng_strict", 1.0f) > 0.5f ? 0u : 0x2000000u;
		pc.rough_skip |= _p("rt_ref_layered", 1.0f) > 0.5f ? 0u : 0x4000000u; // 0: hits' diffuse + specular unlayered
		pc.rough_skip |= _p("rt_ref_emission_texel", 1.0f) > 0.5f ? 0u : 0x8000000u; // 0: hits take the emission texture's mean
		pc.rough_skip |= _p("rt_ref_pixel_count", 1.0f) > 0.5f ? 0u : 0x10000000u; // 0: the mean restarts on sky frames
		pc.rough_skip |= _p("rt_ref_no_caustics", 0.0f) > 0.5f ? 0x20000000u : 0u; // 1: as Cycles with caustics_reflective off
		pc.rough_skip |= _p("rt_ref_hit_emission", 1.0f) > 0.5f ? 0u : 0x40000000u; // 0: diagnostic, no emission at hits
		pc.rough_skip |= _p("rt_ref_emitters", 0.0f) > 0.5f ? 0x80000000u : 0u; // 1: light samples on emissive triangles (K = 4, MIS)
		const float ref_gain = p_in.exposure; // the hits' emission x the camera's exposure (pad0 = last_step's bits)
		memcpy(&pc.last_step, &ref_gain, sizeof(float));
		RENDER_TIMESTAMP(p_gather ? "Realism RT Reference Diffuse" : "Realism RT Reference Specular");
		RID out = p_rb->get_texture(scope, SNAME("ref_out"));
		ref_dispatch(out, p_rb->get_texture(scope, SNAME("ref_accum")), pc, size);
		st.count = MIN(st.count + 1, 0x7FFFFFFFu);
		if (p_gather && _p("ref_dump", 0.0f) > 0.5f && (st.count % 300u) == 0u) {
			// ref_dump (debug): the diffuse running mean (rgb, count) to <REALISM_EMPX_DUMP>ref<value>.exr every 300 frames
			// (rt_diff_rt's gate: compared with fg_acc's dump).
			const String dump = OS::get_singleton()->get_environment("REALISM_EMPX_DUMP");
			if (!dump.is_empty()) {
				const String path = dump + "ref" + itos(int64_t(_p("ref_dump", 0.0f))) + ".exr";
				Vector<uint8_t> d = rd->texture_get_data(p_rb->get_texture(scope, SNAME("ref_accum")), 0);
				if (d.size() == size.x * size.y * 16) {
					Ref<Image> im = Image::create_from_data(size.x, size.y, false, Image::FORMAT_RGBAF, d);
					if (im->save_exr(path, false) == OK) {
						print_line(vformat("Realism REF dump %s after %d frames (%dx%d)", path.get_file(), st.count, size.x, size.y));
					}
				}
			}
		}
		if (Realism *rs = Realism::get_singleton()) {
			rs->set_stat(p_gather ? "ref_frames_diffuse" : "ref_frames_specular", st.count);
			rs->set_stat("ref_resets_cam", ref_resets[0]);
			rs->set_stat("ref_resets_proj", ref_resets[1]);
			rs->set_stat("ref_resets_params", ref_resets[2]);
			rs->set_stat("ref_resets_tlas", ref_resets[3]);
			rs->set_stat("ref_hm_records", stats.hm_records);
			rs->set_stat("ref_hm_textures", hm_textures.size());
			rs->set_stat("ref_hm_textures_over", stats.hm_textures_over);
			rs->set_stat("ref_em_tris", stats.em_tris);
			rs->set_stat("ref_em_records", stats.em_records);
			rs->set_stat("ref_hm_tris_mb", double(hm_tris.size()) * 4.0 / 1048576.0);
		}
		return out;
	}
	// Arm S (gx_mode 2): its resolve writes the half-resolution texture whatever the level; gx_rays_level sets the rays per
	// probe instead (8 x 8 at 0, 4 x 4 at 1). One probe per 16 x 16 tile.
	// rt_refl_trace_scale <= 0.375 with rt_spec_rt (test, 2026-12-25; the presets use 0.5): one specular ray per 4 x 4 pixels
	// (trace_jitter's Bayer order over 16 frames); the temporal pass and the resolve read the trace texture as at div 2.
	const bool spec_quarter = !p_gather && ref_pipeline.is_valid() && _p("rt_spec_rt", 0.0f) > 0.5f && scale <= 0.375f;
	const uint32_t div = gx == 1 ? (_p("gx_rays_level", 0.0f) > 0.5f ? 4u : 2u) : (gx == 2 ? 2u : (spec_quarter ? 4u : (scale <= 0.75f ? 2u : 1u)));
	const Size2i tsize((size.x + int(div) - 1) / int(div), (size.y + int(div) - 1) / int(div));
	// rt_spec_rt 1 (default 0): the real-time specular signal traced by the reference estimator (design rev 3): a GGX VNDF
	// ray at every roughness (blend weight 1 at all roughnesses), the hit shaded with its full material (textures,
	// roughness, metal), the sun with a shadow ray, the local lights and the hit's emission, the DDGI volume for the light
	// beyond the hit; then the reflections' own temporal and denoise passes. The gather keeps its own path.
	const bool spec_rt = !p_gather && ref_pipeline.is_valid() && _p("rt_spec_rt", 0.0f) > 0.5f;
	// rt_diff_rt 1 (default 0; traced final gather, step 1: the raw term): the real-time diffuse signal traced by the
	// reference estimator, one cosine ray per trace texel and frame around the pixel's mapped normal; at the hit the
	// first-hit form 2 (the hit's direct light by sampling: emitters with MIS and the light grid, sun, local lights; plus
	// albedo x the cache's E_ind there, the cells holding the rest with em_pixel on; the volume where cells are thin); the
	// sky on a miss. The pixel's own emitter light is the estimator's first-vertex light sampling (MIS with hits on
	// emitters), so no separate pixel term on this path. Replaces the screen pass; the gather's temporal / denoise passes
	// follow. Its mean is rt_ref_mode diffuse with rt_ref_first_hit 2 (arm A2).
	const bool diff_rt = p_gather && gx == 0 && ref_pipeline.is_valid() && _p("rt_diff_rt", 0.0f) > 0.5f;
	const int sp_r = _p("gx_rays_level", 0.0f) > 0.5f ? 4 : 8;
	const Size2i sp_grid((size.x + 15) / 16, (size.y + 15) / 16);
	const Size2i sp_atlas_size(sp_grid.x * sp_r, sp_grid.y * sp_r);
	const bool sp_atlas_stale = gx == 2 && (!p_rb->has_texture(scope, SNAME("sp_atlas")) || p_rb->get_texture_format(scope, SNAME("sp_atlas")).width != uint32_t(sp_atlas_size.x) || p_rb->get_texture_format(scope, SNAME("sp_atlas")).height != uint32_t(sp_atlas_size.y));
	const uint32_t em_now = _em_flags(); // an em_* change restarts the histories (the light they hold changed)
	const bool em_changed = em_hist_flags[p_gather ? 1 : 0] != em_now;
	em_hist_flags[p_gather ? 1 : 0] = em_now;
	if (em_changed || sp_atlas_stale || !p_rb->has_texture(scope, SNAME("noisy")) || p_rb->get_texture_format(scope, SNAME("noisy")).width != uint32_t(tsize.x) || (spec_rt && !p_rb->has_texture(scope, SNAME("hitd32"))) || (!p_gather && !p_rb->has_texture(scope, SNAME("short_a")))) {
		p_rb->clear_context(scope);
		const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		RID n = p_rb->create_texture(scope, SNAME("noisy"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
		rd->texture_clear(n, Color(0, 0, 0, 0), 0, 1, 0, 1);
		if (!p_gather) { // rt_refl_hit_radius: the trace's ray lengths
			RID hd = p_rb->create_texture(scope, SNAME("hitd"), RD::DATA_FORMAT_R16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
			rd->texture_clear(hd, Color(0, 0, 0, 0), 0, 1, 0, 1);
			if (spec_rt) { // the reference estimator's ray lengths (its rgba32f image slot)
				RID hd32 = p_rb->create_texture(scope, SNAME("hitd32"), RD::DATA_FORMAT_R32G32B32A32_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
				rd->texture_clear(hd32, Color(0, 0, 0, 0), 0, 1, 0, 1);
			}
		}
		if (gx == 2) {
			RID a = p_rb->create_texture(scope, SNAME("sp_atlas"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, sp_atlas_size, 1, 1, true);
			rd->texture_clear(a, Color(0, 0, 0, -1), 0, 1, 0, 1);
		}
		for (const char *name : { "history_a", "history_b", "denoise_a", "denoise_b" }) {
			RID t = p_rb->create_texture(scope, StringName(name), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
			rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
		if (p_gather) { // rt_diff_fasthist: the gather's fast history (rgb, linear depth), ping-pong with the history
			for (const char *name : { "fast_a", "fast_b" }) {
				RID t = p_rb->create_texture(scope, StringName(name), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
				rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
			}
		}
		if (!p_gather) { // rt_spec_denoise: (M1, M2, history length, linear depth)
			for (const char *name : { "moments_a", "moments_b" }) {
				RID t = p_rb->create_texture(scope, StringName(name), RD::DATA_FORMAT_R32G32B32A32_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
				rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
			}
			for (const char *name : { "short_a", "short_b" }) { // the change test's short running mean
				RID t = p_rb->create_texture(scope, StringName(name), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
				rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
			}
		}
	}
	if (diff_rt) {
		// rt_diff_rt: the estimator's rgba32f slot. fg_acc > 0 (debug): a running mean of the raw term (rgb, count) there,
		// restarted when fg_acc's value changes, written to <REALISM_EMPX_DUMP>fg<value>.exr every 300 frames.
		const float fv = _p("fg_acc", 0.0f);
		if (!p_rb->has_texture(scope, SNAME("fgacc")) || p_rb->get_texture_format(scope, SNAME("fgacc")).width != uint32_t(tsize.x) || p_rb->get_texture_format(scope, SNAME("fgacc")).height != uint32_t(tsize.y) || fv != fg_acc_value) {
			if (!p_rb->has_texture(scope, SNAME("fgacc")) || p_rb->get_texture_format(scope, SNAME("fgacc")).width != uint32_t(tsize.x) || p_rb->get_texture_format(scope, SNAME("fgacc")).height != uint32_t(tsize.y)) {
				const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT;
				p_rb->create_texture(scope, SNAME("fgacc"), RD::DATA_FORMAT_R32G32B32A32_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
			}
			rd->texture_clear(p_rb->get_texture(scope, SNAME("fgacc")), Color(0, 0, 0, 0), 0, 1, 0, 1);
			fg_acc_value = fv;
			fg_acc_frames = 0;
		}
	}
	uint64_t &pass_frame = p_gather ? gather_frame : refl_frame;
	pass_frame++;

	ReflFrameUBO ubo = {};
	MaterialStorage::store_camera(p_projection.inverse(), ubo.inv_projection);
	MaterialStorage::store_transform(p_in.cam_transform, ubo.cam_to_world);
	{ Projection pp = p_prev_projection; if ((!p_gather && _p("rt_spec_rt", 0.0f) > 0.5f && _p("rt_spec_denoise", 0.0f) > 0.5f && _p("rt_spec_dn_nojit", 2.0f) > 0.5f) || (p_gather && _p("rt_gather_nojit", 0.0f) > 0.5f)) { pp.columns[2][0] = p_projection.columns[2][0]; pp.columns[2][1] = p_projection.columns[2][1]; } MaterialStorage::store_camera(pp * Projection(p_prev_cam_transform.affine_inverse()), ubo.prev_world_to_clip); } // rt_spec_dn_nojit: the previous matrix with this frame's jitter (motion without the jitter difference)
	ubo.prev_cam[0] = p_prev_cam_transform.origin.x;
	ubo.prev_cam[1] = p_prev_cam_transform.origin.y;
	ubo.prev_cam[2] = p_prev_cam_transform.origin.z;
	ubo.prev_cam[3] = (_p("rt_ref_masked_opaque", 0.0f) > 0.5f ? 1.0f : 0.0f) + (_p("rt_spec_rough_view", 0.0f) > 0.5f ? 2.0f : 0.0f) + ((_p("rt_spec_ratio", 0.0f) > 1.5f && _p("rt_spec_ratio", 0.0f) < 2.5f) || _p("rt_spec_ratio", 0.0f) > 3.5f ? 4.0f : 0.0f) + (p_in.f0_active ? 8.0f : 0.0f); // test switches
	ubo.jit_delta[2] = MAX(_p("rt_spec_max_rough", 0.0f), 0.0f); // test: rt_spec traces roughness <= this (0 = all)
	ubo.jit_delta[0] = -0.5f * (p_prev_projection.columns[2][0] - p_projection.columns[2][0]);
	ubo.jit_delta[1] = -0.5f * (p_prev_projection.columns[2][1] - p_projection.columns[2][1]);
	{
		// rt_hist_exposure 1 (default 0): the histories hold last frame's exposure; r = E_now / E_prev (clamped, 1 without a
		// finite, positive previous value) rescales them on read, so an exposure step does not drag through the history.
		float &ep = hist_exposure_prev[p_gather ? 1 : 0];
		const float en = p_in.exposure;
		float hr = 1.0f;
		if (_p("rt_hist_exposure", 0.0f) > 0.5f && ep > 0.0f && Math::is_finite(ep) && en > 0.0f && Math::is_finite(en)) {
			hr = CLAMP(en / ep, 1.0f / 65504.0f, 65504.0f);
		}
		ep = (en > 0.0f && Math::is_finite(en)) ? en : 0.0f;
		ubo.jit_delta[3] = hr;
		Realism *rsx = Realism::get_singleton();
		if (rsx) {
			rsx->set_stat(p_gather ? "gx_hist_exp_r" : "rt_hist_exp_r", double(hr));
		}
	}
	_store_basis(p_in.sky_orientation.inverse(), ubo.sky_xform);
	ubo.sky[0] = p_in.radiance_border_size;
	ubo.sky[1] = p_in.ibl_exposure * _p("rt_refl_sky_gain", 1.0f);
	ubo.sky[2] = _p("rt_refl_sky_max_lod", 6.0f);
	ubo.sky[3] = p_in.radiance_valid ? 1.0f : 0.0f;
	ubo.misc[0] = float(p_in.directional_light_count);
	ubo.misc[1] = _p("rt_refl_normal_bias", 0.01f);
	ubo.misc[2] = _p("rt_refl_max_distance", 100.0f);
	ubo.misc[3] = ready ? 1.0f : 0.0f; // DDGI volume for hit lighting.
	ubo.ambient[0] = p_in.ambient_color.r;
	ubo.ambient[1] = p_in.ambient_color.g;
	// rt_gather_nojit 1 (default 0): the gather's histories (its temporal pass, em_px_filter, the rt_diff_temporal
	// reservoirs) reproject with this frame's jitter in the previous matrix (above) and read the own texel when the surface
	// has not moved, else one sharp fetch (Catmull-Rom with the depth test, bilinear at edges): no bilinear resampling of
	// the history every frame under a still, jittered camera. Shader bit 32 of ambient.w.
	ubo.ambient[3] = (p_gather && _p("rt_gather_nojit", 0.0f) > 0.5f) ? (_p("rt_gather_nojit", 0.0f) > 1.5f ? 160.0f : 32.0f) : 0.0f; // 2: + bit 128 (em_px by history length)
	ubo.ambient[2] = p_in.ambient_color.b;
	if (p_gather) {
		ubo.misc[1] = _p("rt_gather_normal_bias", 0.01f);
		if ((gx_mode() > 0 || _p("rt_ref_mode", 0.0f) > 0.5f || diff_rt) && _p("gx_hit_local", 1.0f) > 0.5f) {
			// M0: shaded gather hits take the local lights as the world cache's relight does (ddgi_local_lights; none
			// when it is 0, as for the cache).
			ubo.gx_ext[0] = gx_local_count;
			ubo.gx_ext[1] = gx_local_mode;
		}
	} else {
		// rt_refl_clip_k (0 = min / max clamp, > 0 = variance clipping mean +- k sigma, < 0 = unclamped) from
		// rt_refl_clip_roughness (0.3) up; rt_refl_hit_radius (0 = off) widens the denoise radius with the hit distance.
		ubo.refl_ext[0] = CLAMP(_p("rt_refl_clip_k", 0.0f), -1.0f, 8.0f);
		ubo.refl_ext[1] = _p("rt_refl_clip_roughness", 0.3f);
		ubo.refl_ext[2] = CLAMP(_p("rt_refl_hit_radius", 0.0f), 0.0f, 8.0f);
		const float tan_half = p_projection.columns[1][1] != 0.0f ? 1.0f / Math::abs(p_projection.columns[1][1]) : 1.0f;
		ubo.refl_ext[3] = tan_half / MAX(0.5f * float(size.y), 1.0f);
		if (spec_rt && _p("gx_hit_local", 1.0f) > 0.5f) {
			ubo.gx_ext[0] = gx_local_count; // rt_spec_rt: shaded hits take the local lights (as the reference's do)
			ubo.gx_ext[1] = gx_local_mode;
		}
		// rt_spec_denoise's settings: rt_spec_hist_max (64, rough lobes) / rt_spec_hist_min (8, near-mirror) history
		// lengths, rt_spec_dn_sigma (4) the a-trous luminance tolerance in standard deviations of the history's mean,
		// rt_spec_dn_debug (0; 1 history length, 2 change test / clamp / disocclusion masks), rt_spec_dn_change (3; 0 = off)
		// the change test's threshold in standard deviations of the short mean, rt_spec_clip_k (-1 = off) the old clamp.
		ubo.gx_ext[2] = uint32_t(CLAMP(int(_p("rt_spec_hist_max", 64.0f)), 1, 255)) | (uint32_t(CLAMP(int(_p("rt_spec_hist_min", 8.0f)), 1, 255)) << 8) |
				(uint32_t(CLAMP(int(Math::round(_p("rt_spec_dn_sigma", 4.0f) * 4.0f)), 1, 255)) << 16) |
				(uint32_t(CLAMP(int(_p("rt_spec_dn_debug", 0.0f)), 0, 3)) << 24) |
				(uint32_t(CLAMP(int(Math::round(_p("rt_spec_dn_change", 3.0f) * 4.0f)), 0, 63)) << 26);
		// rt_spec_dn_area 1 (default 0: unproven, it misses whole-floor lamp switches in the lag test): the area change
		// test, signalled by a clip_k of -2 (the clamp stays off); with
		// rt_spec_clip_k >= 0 the old clamp runs and the area test does not.
		const float clip_k = _p("rt_spec_clip_k", -1.0f) >= 0.0f ? MIN(_p("rt_spec_clip_k", -1.0f), 16.0f) : (_p("rt_spec_dn_area", 0.0f) > 0.5f ? -2.0f : -1.0f);
		if (spec_rt && _p("rt_spec_denoise", 0.0f) > 0.5f) {
			// rt_spec_parallax k (0 = off); rt_spec_dn_blend 0 (default; 1 = blended virtual / surface history with the parallax cap: less floor ghost in the dolly, twice the step-to-step noise, unproven) = the earlier history choice, signalled by -1 (parallax
			// off too). rt_refl_clip_roughness is the old path's.
			ubo.refl_ext[1] = _p("rt_spec_dn_blend", 0.0f) > 0.5f ? MAX(_p("rt_spec_parallax", 0.5f), 0.0f) : -1.0f;
			ubo.ambient[3] = (_p("rt_spec_dn_exact", 0.0f) > 0.5f ? 1.0f : 0.0f) + (_p("rt_spec_dn_lowvar", 0.0f) > 0.5f ? 2.0f : 0.0f) + (_p("rt_spec_dn_nojit", 2.0f) > 0.5f ? 4.0f : 0.0f) + (_p("rt_spec_dn_nojit", 2.0f) > 1.5f ? 8.0f : 0.0f) + (_p("rt_spec_dn_fpwide", 0.0f) > 0.5f ? 16.0f : 0.0f) + (_p("rt_spec_dn_nojit", 2.0f) > 2.5f ? 64.0f : 0.0f); // 3: 2 + the own-texel share by history length (bit 64)
			// bits: rt_spec_dn_exact 1 (0, unproven), rt_spec_dn_lowvar 2 (0, unproven: SVGF short-history variance), rt_spec_dn_nojit
			// 4 + 8 (default 2: motion without the jitter difference; narrow lobes read their own texel, wide lobes keep the
			// bilinear sharing by the history blend's lobe weight; 1 = unjittered everywhere, grainy rough floors), rt_spec_dn_fpwide
			// 16 (0, rejected: a-trous radius from the lobe footprint).
		}
		memcpy(&ubo.gx_ext[3], &clip_k, sizeof(float));
	}
	rd->buffer_update(frame_ubo, 0, sizeof(ReflFrameUBO), &ubo);

	ReflPushConstant pc = {};
	pc.size[0] = size.x;
	pc.size[1] = size.y;
	pc.trace_size[0] = tsize.x;
	pc.trace_size[1] = tsize.y;
	pc.frame_index = uint32_t(pass_frame & 0xFFFF);
	pc.trace_div = div;
	pc.max_roughness = CLAMP(_p("rt_refl_max_roughness", 0.5f), 0.05f, 1.0f);
	if (spec_rt) {
		pc.max_roughness = 2.0f; // every roughness traced and composited (blend weight 1 up to roughness 1)
		if (_p("rt_spec_max_rough", 0.0f) > 0.0f) {
			pc.max_roughness = CLAMP(_p("rt_spec_max_rough", 0.0f), 0.05f, 1.0f); // test: the composite fades out above it
		}
	}
	pc.temporal_alpha = CLAMP(_p("rt_refl_temporal_alpha", 0.12f), 0.01f, 1.0f);
	pc.denoise_scale = CLAMP(_p("rt_refl_denoise_scale", 1.0f), 0.0f, 8.0f);
	// rt_refl_rough_skip = 1: the temporal and denoise passes write zero for pixels too rough to be traced or composited
	// (roughness above rt_refl_max_roughness: walls, ceilings) instead of filtering their empty history; the composite
	// gives them weight 0 either way.
	pc.rough_skip = (!p_gather && _p("rt_refl_rough_skip", 0.0f) > 0.5f) ? 1u : 0u;
	// rt_refl_firefly = 1: the temporal pass averages the traced samples with 1 / (1 + luminance) weights (bit 12), so a
	// rare hit on a small bright emitter doesn't sparkle on glossy metal; 0 (default) = plain weights.
	if (!p_gather && _p("rt_refl_firefly", 0.0f) > 0.5f) {
		pc.rough_skip |= 0x1000u;
	}
	// rt_refl_hash_noise = 1: the trace draws its GGX sample from a PCG hash instead of two correlated IGN dimensions
	// (bit 13; diagonal streaks on rough floors at rt_refl_max_roughness 0.8, ue-parity rrs08 sheets).
	if (!p_gather && _p("rt_refl_hash_noise", 0.0f) > 0.5f) {
		pc.rough_skip |= 0x2000u;
	}
	// rt_refl_emissive = 1: reflection hits add their emission at gain 1 even with ddgi_emissive = 0 (bit 14).
	// Bit 15 marks the reflection trace (not the RT gather): hits on view-only emitters (realism_gi_emission_view_only)
	// add their emission there. Both read the gain (emission x the camera's exposure, as ddgi_emissive = 1 gives with
	// local.w) from last_step's bits; the denoise steps set last_step again.
	if (!p_gather) {
		pc.rough_skip |= 0x8000u;
		if (_p("rt_refl_emissive", 0.0f) > 0.5f) {
			pc.rough_skip |= 0x4000u;
		}
		pc.rough_skip |= uint32_t(CLAMP(int(_p("rt_refl_debug", 0.0f)), 0, 3)) << 16; // one-off false colour (trace)
		// rt_spec_denoise 1 (default 0; rt_spec_rt only): the specular denoiser (bit 24, see the shader's RT_SPEC_DN).
		if (spec_rt && _p("rt_spec_denoise", 0.0f) > 0.5f) {
			pc.rough_skip |= 0x1000000u;
		}
		const float g = p_in.exposure;
		memcpy(&pc.last_step, &g, sizeof(float));
	}
	if (p_gather) {
		// rt_gather_upsample = 1: the gather's temporal pass upsamples the half-resolution trace (or the world cache's
		// screen pass) with tangent-plane distance weights (positions from the trace's stored depth), plus normal weights
		// for texels off the plane by more than rt_gather_planar_tol x the weight scale (bits 4-11, x 100), and falls back
		// to the ring texel nearest in depth (no dark line along depth / normal edges); 0 = depth weights only. Carried in
		// the rough_skip slot.
		pc.rough_skip = (_p("rt_gather_upsample", 0.0f) > 0.5f ? 1u : 0u) | (uint32_t(CLAMP(int(_p("rt_gather_planar_tol", 0.2f) * 100.0f + 0.5f), 0, 255)) << 4);
	}
	if (p_gather) {
		// Gather distance: rt_gather_distance m, or by default rt_gather_cells x the probe spacing (beyond that the
		// volume is the cache). Carried in max_roughness.
		const float min_spacing = MIN(grid_spacing.x, MIN(grid_spacing.y, grid_spacing.z));
		const float dist = _p("rt_gather_distance", 0.0f);
		pc.max_roughness = dist > 0.0f ? dist : MAX(_p("rt_gather_cells", 1.0f), 0.1f) * min_spacing;
		pc.temporal_alpha = CLAMP(_p("rt_gather_temporal_alpha", 0.1f), 0.01f, 1.0f);
		pc.denoise_scale = CLAMP(_p("rt_gather_denoise", 1.0f), 0.0f, 8.0f);
		if (diff_rt && _p("rt_diff_clamp", 1.0f) < 0.5f) {
			pc.rough_skip |= 0x800000u; // rt_diff_clamp 0 (test): the gather's history unclamped (GX_NOCLAMP), as gx_clamp_p 0
		} else if (diff_rt && _p("rt_diff_fasthist", 0.0f) > 0.5f) {
			// rt_diff_fasthist 1 (test): the slow history clamped to the fast history's neighbourhood (rt_diff_fast_n frames,
			// 4; widened by rt_diff_fast_k sigma: 0 / 0.5 / 1 / 2, default 1) instead of this frame's trace texels.
			const float fk = _p("rt_diff_fast_k", 1.0f);
			const uint32_t ki = fk < 0.25f ? 0u : (fk < 0.75f ? 1u : (fk < 1.5f ? 2u : 3u));
			pc.rough_skip |= 0x2000000u | (uint32_t(CLAMP(int(_p("rt_diff_fast_n", 4.0f)), 1, 15)) << 12) | (ki << 16);
		}
		if (gx == 0 && wc_screen_active() && _p("wc_screen", 0.0f) > 0.5f) {
			// The cache's screen pass is smooth (cells blended bilinearly, no ray noise): a faster history.
			pc.temporal_alpha = CLAMP(_p("wc_screen_temporal_alpha", 0.25f), 0.01f, 1.0f);
		}
		if (gx > 0) {
			// M0 arm P: gx_ray_length m (32 by default; 0 = the short arm, rt_gather_cells x the spacing as above), its own
			// temporal alpha and clamp (gx_clamp_p: 0 off, 1 = the existing 4x4 trace-texel ring; build 1 has no 5x5),
			// gx_hits H0-H3, the ray counters (gx_count). rough_skip bits 18-23 (realism_rt_reflections.glsl GX_*).
			const float len = _p("gx_ray_length", 32.0f);
			if (len > 0.0f) {
				pc.max_roughness = MAX(len, 0.1f);
			}
			// Down to 0.002 for converged ceiling runs (static camera; RGBA16F history steps stay above its rounding at >= 0.002).
			pc.temporal_alpha = CLAMP(_p(gx == 2 ? "gx_temporal_alpha_s" : "gx_temporal_alpha_p", 0.1f), 0.002f, 1.0f);
			pc.rough_skip |= 0x40000u;
			if (len > 0.0f) {
				pc.rough_skip |= 0x80000u;
			}
			pc.rough_skip |= uint32_t(CLAMP(int(_p("gx_hits", 0.0f)), 0, 3)) << 20;
			if (_p("gx_count", 1.0f) > 0.5f) {
				pc.rough_skip |= 0x400000u;
			}
			if (int(_p(gx == 2 ? "gx_clamp_s" : "gx_clamp_p", 1.0f)) <= 0) {
				pc.rough_skip |= 0x800000u;
			}
		}
	}

	RID nearest = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear_mip = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID mask_sampler = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR_WITH_MIPMAPS, RSE::CANVAS_ITEM_TEXTURE_REPEAT_ENABLED);
	RID black = ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_BLACK);
	RID radiance = p_in.radiance_valid && p_in.radiance_texture.is_valid() ? p_in.radiance_texture : ts->texture_rd_get_default(octmap_array ? TextureStorage::DEFAULT_RD_TEXTURE_2D_ARRAY_BLACK : TextureStorage::DEFAULT_RD_TEXTURE_BLACK);

	RID noisy = p_rb->get_texture(scope, SNAME("noisy"));
	RID hist_prev = p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("history_a") : SNAME("history_b"));
	RID hist_cur = p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("history_b") : SNAME("history_a"));
	RID den_a = p_rb->get_texture(scope, SNAME("denoise_a"));
	RID den_b = p_rb->get_texture(scope, SNAME("denoise_b"));

	auto set0 = [&](ReflMode p_mode) -> RID {
		RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
		RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
		RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
		return cache->get_cache(refl_shader.version_get_shader(refl_version, mode_base + p_mode), 0, u_depth, u_nr, u_frame);
	};

	// wc_screen: the gather's trace becomes the world cache's screen pass (no rays: per-pixel cache lookups).
	const bool wc_screen = p_gather && gx == 0 && !diff_rt && wc_screen_active() && _p("wc_screen", 0.0f) > 0.5f;
	const bool gx_counting = gx > 0 && (pc.rough_skip & 0x400000u) != 0u;
	if (gx_counting) {
		rd->buffer_clear(gx_count_buffer, 0, 16);
	}
	if (gx == 2) {
		// Arm S: placement + probe rays into the atlas (timed alone: build 1b's stop test), SH per probe, per-pixel resolve
		// into the trace texture the temporal pass reads.
		const uint32_t nprobes = uint32_t(sp_grid.x * sp_grid.y);
		if (sp_probe_buffer.is_null() || sp_probe_capacity < nprobes) {
			if (sp_probe_buffer.is_valid()) {
				rd->free_rid(sp_probe_buffer);
			}
			sp_probe_capacity = nprobes;
			Vector<uint8_t> zero;
			zero.resize(nprobes * 11 * 16);
			memset(zero.ptrw(), 0, zero.size());
			sp_probe_buffer = rd->storage_buffer_create(zero.size(), Span<uint8_t>(zero.ptr(), zero.size()));
		}
		RID atlas = p_rb->get_texture(scope, SNAME("sp_atlas"));
		ReflPushConstant spc = pc;
		spc.step_size = sp_r;
		spc.last_step = uint32_t(sp_grid.x) | (uint32_t(sp_grid.y) << 16);
		const char *names[SP_PASS_MAX] = { "Realism RT Gather Trace", "Realism RT Gather Probe SH", "Realism RT Gather Resolve" };
		for (int i = 0; i < SP_PASS_MAX; i++) {
			RENDER_TIMESTAMP(names[i]);
			RD::ComputeListID scl = rd->compute_list_begin();
			RID sh = refl_shader.version_get_shader(refl_version, 2 * REFL_MAX + 1 + i);
			RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas);
			RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, i == SP_PASS_TRACE ? atlas : noisy);
			RD::Uniform u_rec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, records_buffer);
			RD::Uniform u_nrm(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, normals_buffer);
			RD::Uniform u_midx(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_rt->get_masked_index_buffer());
			RD::Uniform u_muv(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, p_rt->get_masked_uv_buffer());
			RD::Uniform u_mrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, p_rt->get_masked_record_buffer());
			RD::Uniform u_mtex(RD::UNIFORM_TYPE_TEXTURE, 7, p_rt->get_masked_textures_rd());
			RD::Uniform u_msamp(RD::UNIFORM_TYPE_SAMPLER, 8, mask_sampler);
			RD::Uniform u_irr(RD::UNIFORM_TYPE_TEXTURE, 9, ready && irradiance_atlas.is_valid() ? irradiance_atlas : black);
			RD::Uniform u_dist(RD::UNIFORM_TYPE_TEXTURE, 10, ready && distance_atlas.is_valid() ? distance_atlas : black);
			RD::Uniform u_pd(RD::UNIFORM_TYPE_TEXTURE, 11, ready && probe_data.is_valid() ? probe_data : black);
			RD::Uniform u_lin(RD::UNIFORM_TYPE_SAMPLER, 12, linear_mip);
			RD::Uniform u_rad(RD::UNIFORM_TYPE_TEXTURE, 13, radiance);
			RD::Uniform u_lights(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 14, LightStorage::get_singleton()->get_directional_light_buffer());
			RD::Uniform u_ddgi(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 15, params_ubo);
			RD::Uniform u_gxc(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, gx_count_buffer);
			RD::Uniform u_local(RD::UNIFORM_TYPE_STORAGE_BUFFER, 17, local_lights_buffer.is_valid() ? local_lights_buffer : records_buffer);
			const RID ies = p_rt->get_ies_atlas();
			RD::Uniform u_ies(RD::UNIFORM_TYPE_TEXTURE, 18, ies.is_valid() ? ies : ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE));
			RD::Uniform u_spb(RD::UNIFORM_TYPE_STORAGE_BUFFER, 19, sp_probe_buffer);
			RD::Uniform u_spa(RD::UNIFORM_TYPE_TEXTURE, 20, i == SP_PASS_INTEGRATE ? atlas : black);
			RD::Uniform u_wkeys(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, wc_keys);
			RD::Uniform u_wcells(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, wc_cells);
			rd->compute_list_bind_compute_pipeline(scl, sp_pipelines[i]);
			{
				RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
				RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
				RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
				rd->compute_list_bind_uniform_set(scl, cache->get_cache(sh, 0, u_depth, u_nr, u_frame), 0);
			}
			rd->compute_list_bind_uniform_set(scl, cache->get_cache(sh, 1, u_tlas, u_out, u_rec, u_nrm, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_irr, u_dist, u_pd, u_lin, u_rad, u_lights, u_ddgi, u_gxc, u_local, u_ies, u_spb, u_spa), 1);
			rd->compute_list_bind_uniform_set(scl, cache->get_cache(sh, 2, u_wkeys, u_wcells), 2);
			rd->compute_list_set_push_constant(scl, &spc, sizeof(ReflPushConstant));
			if (i == SP_PASS_RESOLVE) {
				rd->compute_list_dispatch_threads(scl, tsize.x, tsize.y, 1);
			} else {
				rd->compute_list_dispatch_threads(scl, sp_atlas_size.x, sp_atlas_size.y, 1);
			}
			rd->compute_list_end();
		}
	} else if (wc_screen) {
		RENDER_TIMESTAMP("Realism RT WC Screen");
	} else if (p_gather) {
		RENDER_TIMESTAMP("Realism RT Gather Trace");
	} else {
		RENDER_TIMESTAMP(spec_rt ? "Realism RT Specular Trace" : "Realism RT Reflections Trace");
	}
	if (spec_rt) {
		// One sample per trace texel: spp 1, one bounce, the DDGI volume beyond the hit (rt_ref_far's path), the redrawn VNDF
		// form (prefiltered radiance; the scene shader applies the split-sum factor as for every reflection).
		ReflPushConstant spc = pc;
		spc.max_roughness = MAX(_p("rt_spec_ray_length", _p("rt_refl_max_distance", 100.0f)), 1.0f);
		// rt_spec_ratio (dn2q, test, default 0): bit 28 (rt_ref_exact's) in rt mode = exact VNDF weights, demodulated by D.
		spc.step_size = int32_t(uint32_t(CLAMP(int(_p("rt_spec_spp", 1.0f)), 1, 4)) | (1u << 8) | (1u << 16) | (1u << 24) | (1u << 27) |
				(_p("rt_spec_ratio", 0.0f) > 0.5f && p_in.dfg_lut.is_valid() ? (1u << 28) : 0u) | (_p("rt_spec_far", 1.0f) > 0.5f ? (1u << 30) : 0u) |
				(_p("rt_ref_cycles_side", 0.0f) > 0.5f ? (1u << 29) : 0u));
		spc.rough_skip = 0x40000u; // GX_ON with hits H0: shaded hits with the local lights
		spc.rough_skip |= _p("rt_ref_ng_strict", 1.0f) > 0.5f ? 0u : 0x2000000u;
		spc.rough_skip |= _p("rt_ref_layered", 1.0f) > 0.5f ? 0u : 0x4000000u;
		spc.rough_skip |= _p("rt_ref_emission_texel", 1.0f) > 0.5f ? 0u : 0x8000000u;
		spc.rough_skip |= _p("rt_ref_emitters", 0.0f) > 0.5f ? 0x80000000u : 0u;
		// rt_spec_em_ris M (0: K = 4 MIS samples) + 64 x rt_spec_em_vertices (1 first surface, 2 hit, 3 both).
		spc.denoise_scale = float(CLAMP(int(_p("rt_spec_em_ris", 0.0f)), 0, 32) + 64 * CLAMP(int(_p("rt_spec_em_vertices", 3.0f)), 0, 3) + 256 * CLAMP(int(_p("rt_spec_sky_ris", 0.0f)), 0, 32));
		// rt_spec_src_off (0): sources left out of the traced signal (bits: 1 sky, 2 hit emission, 4 emitter samples, 8 sun,
		// 16 local lights, 32 DDGI beyond the hit), in temporal_alpha's bits (the reference pass does not read it).
		const uint32_t src_off = uint32_t(CLAMP(int(_p("rt_spec_src_off", 0.0f)), 0, 63));
		memcpy(&spc.temporal_alpha, &src_off, sizeof(uint32_t));
		const float g = p_in.exposure;
		memcpy(&spc.last_step, &g, sizeof(float));
		ref_dispatch(noisy, p_rb->get_texture(scope, SNAME("hitd32")), spc, tsize);
	}
	if (diff_rt) {
		RENDER_TIMESTAMP("Realism RT Diffuse Trace");
		fg_rt_frames++;
		ReflPushConstant dpc = pc;
		dpc.max_roughness = MAX(_p("rt_ref_ray_length", 500.0f), 1.0f);
		// spp 1, one bounce (the first-hit form ends the path at the hit), diffuse (bit 24 clear), rt mode (bit 27).
		dpc.step_size = int32_t(1u | (1u << 8) | (1u << 16) | (1u << 27) | (_p("rt_ref_cycles_side", 0.0f) > 0.5f ? (1u << 29) : 0u));
		dpc.rough_skip = 0x40000u; // GX_ON with hits H0: shaded hits with the local lights
		dpc.rough_skip |= _p("rt_ref_ng_strict", 1.0f) > 0.5f ? 0u : 0x2000000u;
		dpc.rough_skip |= _p("rt_ref_layered", 1.0f) > 0.5f ? 0u : 0x4000000u;
		dpc.rough_skip |= _p("rt_ref_emission_texel", 1.0f) > 0.5f ? 0u : 0x8000000u;
		dpc.rough_skip |= _p("rt_ref_emitters", 0.0f) > 0.5f ? 0x80000000u : 0u;
		dpc.rough_skip |= _p("fg_acc", 0.0f) > 0.5f ? 0x1000000u : 0u; // diffuse rt: the running mean (fg_acc, debug)
		dpc.denoise_scale = float(CLAMP(int(_p("rt_ref_em_ris", 0.0f)), 0, 32) + 256 * CLAMP(int(_p("rt_ref_sky_ris", 0.0f)), 0, 32));
		// rt_diff_src_off (0, debug): sources left out of the traced diffuse signal, as rt_spec_src_off (1 sky, 2 hit
		// emission, 4 emitter samples, 8 sun at the hit, 16 local lights at the hit, 32 the cache / volume at the hit).
		// rt_diff_em_cap (0 = off; test): the emitter light samples at the hit limited to this luminance (bits 16-31, x 64).
		const uint32_t src_off = uint32_t(CLAMP(int(_p("rt_diff_src_off", 0.0f)), 0, 63)) | (uint32_t(CLAMP(int(_p("rt_diff_em_cap", 0.0f) * 64.0f + 0.5f), 0, 65535)) << 16);
		memcpy(&dpc.temporal_alpha, &src_off, sizeof(uint32_t));
		const float g = p_in.exposure;
		memcpy(&dpc.last_step, &g, sizeof(float));
		RID acc = p_rb->get_texture(scope, SNAME("fgacc"));
		// Step 2: the reservoir pipeline. The trace writes this frame's sample (set T) and the pixel's emitter light (em_px);
		// rt_diff_temporal 1 merges it with the previous frame's reservoir (H, ping-pong, M cap rt_diff_tcap, 20);
		// rt_diff_spatial k (0-7) adds k neighbours within rt_diff_radius trace texels (16), normal test rt_diff_ndot (0.8);
		// the resolve writes the gather slot. With both off the resolve returns the raw estimate (step 1's term).
		const StringName fs = SNAME("realism_fg");
		const char *set_names[4] = { "T", "H0", "H1", "S" };
		const RD::DataFormat fmts[5] = { RD::DATA_FORMAT_R32G32B32A32_SFLOAT, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, RD::DATA_FORMAT_R16G16B16A16_SFLOAT, RD::DATA_FORMAT_R32G32B32A32_SFLOAT, RD::DATA_FORMAT_R16G16B16A16_SFLOAT };
		if (!p_rb->has_texture(fs, SNAME("fg_T_0")) || p_rb->get_texture_format(fs, SNAME("fg_T_0")).width != uint32_t(tsize.x) || p_rb->get_texture_format(fs, SNAME("fg_T_0")).height != uint32_t(tsize.y)) {
			p_rb->clear_context(fs);
			const uint32_t usage = RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT | RD::TEXTURE_USAGE_CAN_COPY_FROM_BIT | RD::TEXTURE_USAGE_SAMPLING_BIT;
			for (int si = 0; si < 4; si++) {
				for (int k = 0; k < 5; k++) {
					RID t = p_rb->create_texture(fs, StringName(vformat("fg_%s_%d", set_names[si], k)), fmts[k], usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
					rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
				}
			}
			RID mo = p_rb->create_texture(fs, SNAME("fg_mom"), RD::DATA_FORMAT_R32G32B32A32_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
			rd->texture_clear(mo, Color(0, 0, 0, 0), 0, 1, 0, 1);
			fg_acc_value = -1.0f; // restart the gate's means with the textures
		}
		if (fg_acc_frames == 0u) {
			rd->texture_clear(p_rb->get_texture(fs, SNAME("fg_mom")), Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
		if (!p_rb->has_texture(scope, SNAME("em_px")) || p_rb->get_texture_format(scope, SNAME("em_px")).width != uint32_t(tsize.x) || p_rb->get_texture_format(scope, SNAME("em_px")).height != uint32_t(tsize.y)) {
			const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
			RID t = p_rb->create_texture(scope, SNAME("em_px"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
			rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
		auto set_of = [&](int si, FgSet &r, int base) {
			for (int k = 0; k < 5; k++) {
				r.img[base + k] = p_rb->get_texture(fs, StringName(vformat("fg_%s_%d", set_names[si], k)));
			}
		};
		const RID em_tex = p_rb->get_texture(scope, SNAME("em_px"));
		const RID mom_tex = p_rb->get_texture(fs, SNAME("fg_mom"));
		auto base_set = [&]() {
			FgSet r = fg_dummy_set;
			r.img[15] = em_tex;
			r.img[16] = mom_tex;
			return r;
		};
		const int hc = (pass_frame & 1) ? 1 : 2, hp = (pass_frame & 1) ? 2 : 1; // this frame's history set, the previous one's
		const bool f_t = _p("rt_diff_temporal", 0.0f) > 0.5f;
		const int f_k = CLAMP(int(_p("rt_diff_spatial", 0.0f)), 0, 7);
		dpc.rough_skip |= 0x10000000u; // FG_RES
		dpc.rough_skip &= ~0x1000000u; // the gate's means are taken by the resolve
		FgSet s_trace = base_set();
		set_of(0, s_trace, 5); // the trace writes T
		LocalVector<FgPass> passes;
		ReflPushConstant ppc = dpc;
		ppc.step_size = int32_t(uint32_t(dpc.step_size) & ~0xFFu); // spp 0: a pass
		// rt_diff_unbiased (0; test): 1 = the unbiased combination (1 / Z: only candidates whose receiver could have kept the
		// sample count, visibility rays included: k more rays per pixel in the spatial pass), 2 = 1 / Z without those rays.
		// rt_diff_jrej 0 (test): no Jacobian ratio rejection. rt_diff_sp_mmax n (0 = off, 1-15; test): the spatial pass only
		// where the temporal reservoir's M is below n (short history).
		const int f_ub = CLAMP(int(_p("rt_diff_unbiased", 0.0f)), 0, 2);
		const int f_nojr = _p("rt_diff_jrej", 1.0f) < 0.5f ? 1 : 0;
		ppc.denoise_scale = float(CLAMP(int(_p("rt_diff_tcap", 20.0f)), 1, 255) + 256 * f_k + 2048 * CLAMP(int(_p("rt_diff_radius", 16.0f)), 1, 63) + 131072 * f_ub + 524288 * f_nojr + 1048576 * CLAMP(int(_p("rt_diff_sp_mmax", 0.0f)), 0, 15));
		const float ndot = _p("rt_diff_ndot", 0.8f);
		memcpy(&ppc.last_step, &ndot, sizeof(float));
		int fin = 0; // the set the resolve reads
		if (f_t) {
			FgPass fp;
			fp.pc = ppc;
			const uint32_t sel = 1u << 8;
			memcpy(&fp.pc.temporal_alpha, &sel, sizeof(uint32_t));
			fp.set = base_set();
			set_of(0, fp.set, 0);
			set_of(hc, fp.set, 5);
			set_of(hp, fp.set, 10);
			passes.push_back(fp);
			fin = hc;
		}
		if (f_k > 0) {
			FgPass fp;
			fp.pc = ppc;
			const uint32_t sel = 2u << 8;
			memcpy(&fp.pc.temporal_alpha, &sel, sizeof(uint32_t));
			fp.set = base_set();
			set_of(fin, fp.set, 0);
			set_of(3, fp.set, 5);
			passes.push_back(fp);
			fin = 3;
		}
		{
			FgPass fp;
			fp.pc = ppc;
			const uint32_t sel = 3u << 8;
			memcpy(&fp.pc.temporal_alpha, &sel, sizeof(uint32_t));
			fp.pc.rough_skip |= _p("fg_acc", 0.0f) > 0.5f ? 0x1000000u : 0u;
			fp.pc.rough_skip |= _p("em_px_after_ao", 0.0f) > 0.5f ? 0u : 0x20000000u; // FG_LD_NOISY
			fp.set = base_set();
			set_of(fin, fp.set, 0);
			passes.push_back(fp);
		}
		ref_dispatch(noisy, acc, dpc, tsize, &s_trace, &passes);
		if (_p("fg_acc", 0.0f) > 0.5f) {
			fg_acc_frames++;
			const String dump = OS::get_singleton()->get_environment("REALISM_EMPX_DUMP");
			if (!dump.is_empty() && (fg_acc_frames % 300u) == 0u) {
				const String path = dump + "fg" + itos(int64_t(_p("fg_acc", 0.0f))) + ".exr";
				Vector<uint8_t> d = rd->texture_get_data(acc, 0);
				if (d.size() == tsize.x * tsize.y * 16) {
					Ref<Image> im = Image::create_from_data(tsize.x, tsize.y, false, Image::FORMAT_RGBAF, d);
					if (im->save_exr(path, false) == OK) {
						print_line(vformat("Realism FG_ACC dump %s after %d frames (%dx%d)", path.get_file(), fg_acc_frames, tsize.x, tsize.y));
					}
				}
				Vector<uint8_t> dm = rd->texture_get_data(p_rb->get_texture(SNAME("realism_fg"), SNAME("fg_mom")), 0);
				if (dm.size() == tsize.x * tsize.y * 16) {
					Ref<Image> im = Image::create_from_data(tsize.x, tsize.y, false, Image::FORMAT_RGBAF, dm);
					im->save_exr(dump + "fgm" + itos(int64_t(_p("fg_acc", 0.0f))) + ".exr", false);
				}
			}
		}
	}
	if (p_gather) {
		em_px_tex = RID(); // set again below while the screen pass runs with em_px_after_ao
		if (diff_rt && _p("em_px_after_ao", 0.0f) > 0.5f) {
			em_px_tex = p_rb->get_texture(scope, SNAME("em_px")); // rt_diff_rt: the pixel's emitter light, v2's history path
			// The em_px filter passes bind em_px_acc (1 x 1 while off); the screen pass is what allocates it, and it does not
			// run on this path, so a launch that starts with rt_diff_rt on had none: every filter dispatch was dropped and the
			// pixel's lamp light never reached the picture.
			_em_px_acc_prepare(tsize);
		}
	}
	bool lg_live_s = false;
	if (wc_screen) {
		_em_px_acc_prepare(tsize); // em_px_acc (debug): allocation, clears and the readback happen outside any compute list
		// em_px_after_ao: the pixel term's own texture (trace resolution; always bound to the screen pass, used by the scene
		// shader only while the flag is on).
		if (!p_rb->has_texture(scope, SNAME("em_px")) || p_rb->get_texture_format(scope, SNAME("em_px")).width != uint32_t(tsize.x) || p_rb->get_texture_format(scope, SNAME("em_px")).height != uint32_t(tsize.y)) {
			const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
			RID t = p_rb->create_texture(scope, SNAME("em_px"), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, tsize, 1, 1, true);
			rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
		}
		if (_p("em_px_after_ao", 0.0f) > 0.5f) {
			em_px_tex = p_rb->get_texture(scope, SNAME("em_px"));
		}
		lg_live_s = _lg_prepare(); // lg_mode: the grid for em_pixel's candidates (refreshed below, before the screen pass)
	}
	RD::ComputeListID cl = (gx == 2 || spec_rt || diff_rt) ? RD::ComputeListID() : rd->compute_list_begin();
	if (gx != 2 && !spec_rt && !diff_rt) {
		const int trace_mode = wc_screen ? 2 * int(REFL_MAX) : mode_base + REFL_TRACE;
		RID sh = refl_shader.version_get_shader(refl_version, trace_mode);
		RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, tlas);
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, noisy);
		RD::Uniform u_rec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 2, records_buffer);
		RD::Uniform u_nrm(RD::UNIFORM_TYPE_STORAGE_BUFFER, 3, normals_buffer);
		RD::Uniform u_midx(RD::UNIFORM_TYPE_STORAGE_BUFFER, 4, p_rt->get_masked_index_buffer());
		RD::Uniform u_muv(RD::UNIFORM_TYPE_STORAGE_BUFFER, 5, p_rt->get_masked_uv_buffer());
		RD::Uniform u_mrec(RD::UNIFORM_TYPE_STORAGE_BUFFER, 6, p_rt->get_masked_record_buffer());
		RD::Uniform u_mtex(RD::UNIFORM_TYPE_TEXTURE, 7, p_rt->get_masked_textures_rd());
		RD::Uniform u_msamp(RD::UNIFORM_TYPE_SAMPLER, 8, mask_sampler);
		RD::Uniform u_irr(RD::UNIFORM_TYPE_TEXTURE, 9, ready && irradiance_atlas.is_valid() ? irradiance_atlas : black);
		RD::Uniform u_dist(RD::UNIFORM_TYPE_TEXTURE, 10, ready && distance_atlas.is_valid() ? distance_atlas : black);
		RD::Uniform u_pd(RD::UNIFORM_TYPE_TEXTURE, 11, ready && probe_data.is_valid() ? probe_data : black);
		RD::Uniform u_lin(RD::UNIFORM_TYPE_SAMPLER, 12, linear_mip);
		RD::Uniform u_rad(RD::UNIFORM_TYPE_TEXTURE, 13, radiance);
		RD::Uniform u_lights(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 14, LightStorage::get_singleton()->get_directional_light_buffer());
		RD::Uniform u_ddgi(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 15, params_ubo);
		RD::Uniform u_wkeys(RD::UNIFORM_TYPE_STORAGE_BUFFER, 0, wc_keys);
		RD::Uniform u_wcells(RD::UNIFORM_TYPE_STORAGE_BUFFER, 1, wc_cells);
		rd->compute_list_bind_compute_pipeline(cl, wc_screen ? wc_screen_pipeline : pipelines[REFL_TRACE]);
		{
			RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
			RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
			RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 0, u_depth, u_nr, u_frame), 0);
		}
		if (p_gather) {
			RD::Uniform u_gxc(RD::UNIFORM_TYPE_STORAGE_BUFFER, 16, gx_count_buffer); // gx_count (bound whether or not it counts)
			RD::Uniform u_local(RD::UNIFORM_TYPE_STORAGE_BUFFER, 17, local_lights_buffer.is_valid() ? local_lights_buffer : records_buffer); // gx shaded hits
			const RID ies = p_rt->get_ies_atlas();
			RD::Uniform u_ies(RD::UNIFORM_TYPE_TEXTURE, 18, ies.is_valid() ? ies : ts->texture_rd_get_default(TextureStorage::DEFAULT_RD_TEXTURE_WHITE));
			if (wc_screen) { // + the emitter table (em_pixel) and the em_px_acc sums (debug)
				RD::Uniform u_em(RD::UNIFORM_TYPE_STORAGE_BUFFER, 23, em_buffer);
				RD::Uniform u_acca(RD::UNIFORM_TYPE_IMAGE, 24, em_px_acc[0]);
				RD::Uniform u_accb(RD::UNIFORM_TYPE_IMAGE, 25, em_px_acc[1]);
				RD::Uniform u_lgc(RD::UNIFORM_TYPE_STORAGE_BUFFER, 27, lg_clusters_buffer);
				RD::Uniform u_lgt(RD::UNIFORM_TYPE_STORAGE_BUFFER, 28, lg_tri_buffer);
				RD::Uniform u_lgg(RD::UNIFORM_TYPE_STORAGE_BUFFER, 29, lg_grid_buffer);
				RD::Uniform u_empx(RD::UNIFORM_TYPE_IMAGE, 30, p_rb->get_texture(scope, SNAME("em_px")));
				RD::Uniform u_accc(RD::UNIFORM_TYPE_IMAGE, 31, em_px_acc[2]);
				rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_tlas, u_out, u_rec, u_nrm, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_irr, u_dist, u_pd, u_lin, u_rad, u_lights, u_ddgi, u_gxc, u_local, u_ies, u_em, u_acca, u_accb, u_lgc, u_lgt, u_lgg, u_empx, u_accc), 1);
			} else {
				rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_tlas, u_out, u_rec, u_nrm, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_irr, u_dist, u_pd, u_lin, u_rad, u_lights, u_ddgi, u_gxc, u_local, u_ies), 1);
			}
		} else {
			RD::Uniform u_hd(RD::UNIFORM_TYPE_IMAGE, 16, p_rb->get_texture(scope, SNAME("hitd")));
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_tlas, u_out, u_rec, u_nrm, u_midx, u_muv, u_mrec, u_mtex, u_msamp, u_irr, u_dist, u_pd, u_lin, u_rad, u_lights, u_ddgi, u_hd), 1);
		}
		rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 2, u_wkeys, u_wcells), 2);
		if (lg_live_s) {
			// lg_mode: the light grid's refresh (trace_div bit 11: last frame's queued cells get their lists), then the pass.
			ReflPushConstant lpc = pc;
			lpc.trace_div = pc.trace_div | (1u << 11);
			rd->compute_list_set_push_constant(cl, &lpc, sizeof(ReflPushConstant));
			rd->compute_list_dispatch_threads(cl, 256, MAX(1u, lg_slots / 256u), 1);
			rd->compute_list_add_barrier(cl);
		}
		rd->compute_list_set_push_constant(cl, &pc, sizeof(ReflPushConstant));
		rd->compute_list_dispatch_threads(cl, tsize.x, tsize.y, 1);
		rd->compute_list_end();
		if (lg_live_s && _p("ddgi_stats_every", 0.0f) > 0.0f && lg_frame % 30u == 0u) {
			rd->buffer_get_data_async(lg_grid_buffer, callable_mp_static(&RealismGI::_lg_counts_cb), 0, 64);
		}
	}
	if (gx_counting) {
		rd->buffer_get_data_async(gx_count_buffer, callable_mp_static(&RealismGI::_gx_counts_cb).bind(double(p_in.directional_light_count), double(stats.rays)), 0, 16);
		if (wc_active) {
			rd->buffer_get_data_async(wc_count, callable_mp_static(&RealismGI::_gx_wc_counts_cb).bind(double(p_in.directional_light_count)), 0, 32);
		}
	}

	if (p_gather) {
		RENDER_TIMESTAMP("Realism RT Gather Temporal");
	} else {
		RENDER_TIMESTAMP("Realism RT Reflections Temporal");
	}
	cl = rd->compute_list_begin();
	{
		RID sh = refl_shader.version_get_shader(refl_version, mode_base + REFL_TEMPORAL);
		RD::Uniform u_cur(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, noisy }));
		RD::Uniform u_prev(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ linear, hist_prev }));
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 2, hist_cur);
		rd->compute_list_bind_compute_pipeline(cl, pipelines[REFL_TEMPORAL]);
		rd->compute_list_bind_uniform_set(cl, set0(REFL_TEMPORAL), 0);
		if (p_gather) {
			RD::Uniform u_fprev(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>({ nearest, p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("fast_a") : SNAME("fast_b")) }));
			RD::Uniform u_fout(RD::UNIFORM_TYPE_IMAGE, 4, p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("fast_b") : SNAME("fast_a")));
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_cur, u_prev, u_out, u_fprev, u_fout), 1);
		} else {
			// rt_spec_denoise's moments (ping-pong with the history) and the trace's ray lengths.
			RD::Uniform u_mprev(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>({ linear, p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("moments_a") : SNAME("moments_b")) }));
			RD::Uniform u_mout(RD::UNIFORM_TYPE_IMAGE, 4, p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("moments_b") : SNAME("moments_a")));
			RD::Uniform u_hdt(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 5, Vector<RID>({ nearest, p_rb->get_texture(scope, spec_rt ? SNAME("hitd32") : SNAME("hitd")) }));
			RD::Uniform u_sprev(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 6, Vector<RID>({ linear, p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("short_a") : SNAME("short_b")) }));
			RD::Uniform u_sout(RD::UNIFORM_TYPE_IMAGE, 7, p_rb->get_texture(scope, (pass_frame & 1) ? SNAME("short_b") : SNAME("short_a")));
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_cur, u_prev, u_out, u_mprev, u_mout, u_hdt, u_sprev, u_sout), 1);
		}
		rd->compute_list_set_push_constant(cl, &pc, sizeof(ReflPushConstant));
		rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
	}
	rd->compute_list_end();

	if (p_gather) {
		RENDER_TIMESTAMP("Realism RT Gather Denoise");
	} else {
		RENDER_TIMESTAMP("Realism RT Reflections Denoise");
	}
	cl = rd->compute_list_begin();
	RID result = den_b;
	{
		RID sh = refl_shader.version_get_shader(refl_version, mode_base + REFL_DENOISE);
		// Reflections: 2 steps (1, 2). The gather: 3 (1, 2, 4), ending in den_a; the cache's screen pass wc_screen_denoise
		// (1; 1-3).
		// rt_refl_denoise_steps (reflections, 2 default; 3-4 add steps 4 and 8): wider footprints for rough lobes (each
		// pixel still stops at a step above 1.5 x its roughness radius, so glossy and mirror pixels keep their 1-2 steps).
		// rt_spec_denoise: rt_spec_dn_steps (5: steps 1-16).
		const bool spec_dn = (pc.rough_skip & 0x1000000u) != 0u;
		const int nsteps = p_gather ? (wc_screen ? CLAMP(int(_p("wc_screen_denoise", 1.0f)), 1, 3) : 3) : (spec_dn ? CLAMP(int(_p("rt_spec_dn_steps", 5.0f)), 1, 5) : CLAMP(int(_p("rt_refl_denoise_steps", 2.0f)), 1, 4));
		const int steps[5] = { 1, 2, 4, 8, 16 };
		RID src[5] = { hist_cur, den_a, den_b, den_a, den_b };
		RID dst[5] = { den_a, den_b, den_a, den_b, den_a };
		result = dst[nsteps - 1];
		rd->compute_list_bind_compute_pipeline(cl, pipelines[REFL_DENOISE]);
		rd->compute_list_bind_uniform_set(cl, set0(REFL_DENOISE), 0);
		for (int i = 0; i < nsteps; i++) {
			RD::Uniform u_in(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, src[i] }));
			RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, dst[i]);
			pc.step_size = steps[i];
			pc.last_step = i == nsteps - 1 ? 1u : 0u;
			if (p_gather) {
				rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_in, u_out), 1);
			} else {
				RD::Uniform u_hd(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ nearest, p_rb->get_texture(scope, spec_rt ? SNAME("hitd32") : SNAME("hitd")) }));
				rd->compute_list_bind_uniform_set(cl, cache->get_cache(sh, 1, u_in, u_out, u_hd), 1);
			}
			rd->compute_list_set_push_constant(cl, &pc, sizeof(ReflPushConstant));
			rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
			rd->compute_list_add_barrier(cl);
		}
	}
	rd->compute_list_end();
	// em_px_filter (em_pixel v2 step 3, with em_px_after_ao; 0 = the raw term, 1 = its own history, 2 = history + two small
	// edge-stopping steps): the pixel term's own history at the internal resolution (the depth-aware upsample from the
	// trace resolution happens in the temporal pass), no neighbourhood clamp, change test, cap em_px_hist_cap.
	const int em_filter = CLAMP(int(_p("em_px_filter", 0.0f)), 0, 2);
	if ((wc_screen || diff_rt) && em_px_tex.is_valid() && em_filter > 0 && em_temporal_pipeline.is_valid()) {
		const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		const StringName es = SNAME("realism_em_px"); // its own scope: cleared and rebuilt on a size change
		if (!p_rb->has_texture(es, SNAME("em_hist_a")) || p_rb->get_texture_format(es, SNAME("em_hist_a")).width != uint32_t(size.x) || p_rb->get_texture_format(es, SNAME("em_hist_a")).height != uint32_t(size.y)) {
			p_rb->clear_context(es);
			for (const char *name : { "em_hist_a", "em_hist_b", "em_den_a", "em_den_b" }) {
				RID t = p_rb->create_texture(es, StringName(name), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
				rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
			}
			for (const char *name : { "em_mom_a", "em_mom_b" }) {
				RID t = p_rb->create_texture(es, StringName(name), RD::DATA_FORMAT_R32G32B32A32_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, size, 1, 1, true);
				rd->texture_clear(t, Color(0, 0, 0, 0), 0, 1, 0, 1);
			}
		}
		em_px_frame++;
		em_px_filter_frames++;
		const bool odd = (em_px_frame & 1) != 0;
		RID h_prev = p_rb->get_texture(es, odd ? SNAME("em_hist_a") : SNAME("em_hist_b"));
		RID h_cur = p_rb->get_texture(es, odd ? SNAME("em_hist_b") : SNAME("em_hist_a"));
		RID m_prev = p_rb->get_texture(es, odd ? SNAME("em_mom_a") : SNAME("em_mom_b"));
		RID m_cur = p_rb->get_texture(es, odd ? SNAME("em_mom_b") : SNAME("em_mom_a"));
		RID d_a = p_rb->get_texture(es, SNAME("em_den_a"));
		RID d_b = p_rb->get_texture(es, SNAME("em_den_b"));
		auto em_set0 = [&](int p_index) -> RID {
			RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
			RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
			RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, frame_ubo);
			return cache->get_cache(refl_shader.version_get_shader(refl_version, p_index), 0, u_depth, u_nr, u_frame);
		};
		ReflPushConstant epc = pc;
		epc.step_size = CLAMP(int(_p("em_px_hist_cap", 12.0f)), 1, 255);
		epc.denoise_scale = MAX(_p("em_px_change", 3.0f), 0.0f);
		const bool em_acc_on = _p("em_px_acc", 0.0f) > 0.5f;
		const uint32_t em_lum_off = _p("em_px_dn_lum", 1.0f) > 0.5f ? 0u : 2u; // em_px_dn_lum 0: the small passes without the luminance term
		epc.last_step = em_acc_on ? 1u : 0u; // EM_PX flags (pad0): bit 0 accumulate, bit 1 no luminance term
		RENDER_TIMESTAMP("Realism em_pixel Filter");
		RD::ComputeListID ecl = rd->compute_list_begin();
		{
			const int idx = 2 * REFL_MAX + 2 + SP_PASS_MAX;
			RID sh = refl_shader.version_get_shader(refl_version, idx);
			RD::Uniform u_cur(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, em_px_tex }));
			RD::Uniform u_hp(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, h_prev }));
			RD::Uniform u_ho(RD::UNIFORM_TYPE_IMAGE, 2, h_cur);
			RD::Uniform u_mp(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 3, Vector<RID>({ nearest, m_prev }));
			RD::Uniform u_mo(RD::UNIFORM_TYPE_IMAGE, 4, m_cur);
			RD::Uniform u_ah(RD::UNIFORM_TYPE_IMAGE, 5, em_px_acc[4]); // em_px_acc (debug): the history's sums (1 x 1 while off)
			rd->compute_list_bind_compute_pipeline(ecl, em_temporal_pipeline);
			rd->compute_list_bind_uniform_set(ecl, em_set0(idx), 0);
			rd->compute_list_bind_uniform_set(ecl, cache->get_cache(sh, 1, u_cur, u_hp, u_ho, u_mp, u_mo, u_ah), 1);
			rd->compute_list_set_push_constant(ecl, &epc, sizeof(ReflPushConstant));
			rd->compute_list_dispatch_threads(ecl, size.x, size.y, 1);
			rd->compute_list_add_barrier(ecl);
		}
		RID em_out = h_cur;
		if (em_filter == 2) {
			const int idx = 2 * REFL_MAX + 3 + SP_PASS_MAX;
			RID sh = refl_shader.version_get_shader(refl_version, idx);
			rd->compute_list_bind_compute_pipeline(ecl, em_denoise_pipeline);
			rd->compute_list_bind_uniform_set(ecl, em_set0(idx), 0);
			const RID src[2] = { h_cur, d_a };
			const RID dst[2] = { d_a, d_b };
			for (int i = 0; i < 2; i++) {
				RD::Uniform u_in(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, src[i] }));
				RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, dst[i]);
				RD::Uniform u_mi(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 2, Vector<RID>({ nearest, m_cur }));
				RD::Uniform u_af(RD::UNIFORM_TYPE_IMAGE, 3, em_px_acc[3]); // em_px_acc (debug): the output's sums (1 x 1 while off)
				rd->compute_list_bind_uniform_set(ecl, cache->get_cache(sh, 1, u_in, u_out, u_mi, u_af), 1);
				epc.step_size = 1 << i;
				epc.last_step = ((i == 1 && em_acc_on) ? 1u : 0u) | em_lum_off;
				rd->compute_list_set_push_constant(ecl, &epc, sizeof(ReflPushConstant));
				rd->compute_list_dispatch_threads(ecl, size.x, size.y, 1);
				rd->compute_list_add_barrier(ecl);
			}
			em_out = d_b;
		}
		rd->compute_list_end();
		em_px_tex = em_out; // the scene shader's binding 53 (internal resolution)
	}
	if (Realism *rs = Realism::get_singleton()) {
		rs->set_stat(p_gather ? "rtg_width" : "rtr_width", tsize.x);
		rs->set_stat(p_gather ? "rtg_height" : "rtr_height", tsize.y);
		rs->set_stat(p_gather ? "rtg_frames" : "rtr_frames", double(pass_frame));
		if (p_gather) { // the gates' proof that the traced gather and the pixel term's filter really ran
			rs->set_stat("rtg_diff_rt_frames", double(fg_rt_frames));
			rs->set_stat("em_px_filter_frames", double(em_px_filter_frames));
			const int every = int(_p("ddgi_stats_every", 0.0f)); // also in app runs, which print no capture STATS line
			if (every > 0 && (pass_frame % uint64_t(every)) == 0u) {
				print_line(vformat("REALISM GATHER rtg_frames=%d rtg_diff_rt_frames=%d em_px_filter_frames=%d", int64_t(pass_frame), int64_t(fg_rt_frames), int64_t(em_px_filter_frames)));
			}
		}
	}
	return result;
}

/* Short-range RT AO */

bool RealismGI::ao_supported_check() {
	if (ao_initialized) {
		return ao_supported;
	}
	ao_initialized = true;
	RD *rd = RD::get_singleton();
	if (!rd->has_feature(RD::SUPPORTS_RAY_QUERY)) {
		return false;
	}
	Vector<String> modes;
	modes.push_back("\n#define MODE_TRACE\n");
	modes.push_back("\n#define MODE_TEMPORAL\n");
	modes.push_back("\n#define MODE_DENOISE\n");
	ao_shader.initialize(modes);
	ao_version = ao_shader.version_create();
	for (int i = 0; i < REFL_MAX; i++) {
		RID s = ao_shader.version_get_shader(ao_version, i);
		if (s.is_null()) {
			ERR_PRINT("Realism RT AO: shader mode " + itos(i) + " failed to compile; rt_ao stays off.");
			return false;
		}
		ao_pipelines[i] = rd->compute_pipeline_create(s);
	}
	ao_frame_ubo = rd->uniform_buffer_create(sizeof(AOFrameUBO));
	ao_supported = true;
	print_line("Realism RT AO: ready (ray query).");
	return true;
}

RID RealismGI::render_ao(RealismRT *p_rt, const Ref<RenderSceneBuffersRD> &p_rb, RID p_depth, RID p_normal_roughness, const Transform3D &p_cam_transform, const Projection &p_projection, const Projection &p_prev_projection, const Transform3D &p_prev_cam_transform) {
	if (!ao_supported_check() || p_rt == nullptr || p_rb.is_null() || p_depth.is_null() || p_normal_roughness.is_null()) {
		return RID();
	}
	if (!p_rt->update_scene() || p_rt->get_tlas().is_null()) {
		return RID();
	}
	RD *rd = RD::get_singleton();
	MaterialStorage *mat_storage = MaterialStorage::get_singleton();
	UniformSetCacheRD *cache = UniformSetCacheRD::get_singleton();
	const Size2i size = p_rb->get_internal_size();
	// rt_ao_trace_scale <= 0.75: trace one pixel per 2x2 block per frame (rotating), upsampled in the temporal pass.
	const float trace_scale = CLAMP(_p("rt_ao_trace_scale", 1.0f), 0.25f, 1.0f);
	const uint32_t div = trace_scale <= 0.75f ? 2u : 1u;
	const Size2i tsize((size.x + int(div) - 1) / int(div), (size.y + int(div) - 1) / int(div));
	if (!p_rb->has_texture(RB_SCOPE_REALISM_RTAO, SNAME("noisy")) || p_rb->get_texture_format(RB_SCOPE_REALISM_RTAO, SNAME("noisy")).width != uint32_t(tsize.x)) {
		p_rb->clear_context(RB_SCOPE_REALISM_RTAO);
		const uint32_t usage = RD::TEXTURE_USAGE_SAMPLING_BIT | RD::TEXTURE_USAGE_STORAGE_BIT | RD::TEXTURE_USAGE_CAN_COPY_TO_BIT;
		for (const char *name : { "noisy", "history_a", "history_b", "denoise_a", "denoise_b" }) {
			const bool trace_tex = String(name) == "noisy";
			RID t = p_rb->create_texture(RB_SCOPE_REALISM_RTAO, StringName(name), RD::DATA_FORMAT_R16G16B16A16_SFLOAT, usage, RD::TEXTURE_SAMPLES_1, trace_tex ? tsize : size, 1, 1, true);
			rd->texture_clear(t, Color(1, 0, 0, 1), 0, 1, 0, 1);
		}
	}
	ao_frame++;
	AOFrameUBO ubo = {};
	MaterialStorage::store_camera(p_projection.inverse(), ubo.inv_projection);
	MaterialStorage::store_transform(p_cam_transform, ubo.cam_to_world);
	{
		// rt_ao_nojit 1 (default 0): the previous matrix with this frame's jitter, so a still surface reads its own history
		// texel instead of a bilinear resample every frame under the TAA / MetalFX jitter.
		Projection pp = p_prev_projection;
		if (_p("rt_ao_nojit", 0.0f) > 0.5f) {
			pp.columns[2][0] = p_projection.columns[2][0];
			pp.columns[2][1] = p_projection.columns[2][1];
		}
		MaterialStorage::store_camera(pp * Projection(p_prev_cam_transform.affine_inverse()), ubo.prev_world_to_clip);
	}
	rd->buffer_update(ao_frame_ubo, 0, sizeof(AOFrameUBO), &ubo);

	AOPushConstant pc = {};
	pc.size[0] = size.x;
	pc.size[1] = size.y;
	pc.trace_size[0] = tsize.x;
	pc.trace_size[1] = tsize.y;
	pc.trace_div = div;
	pc.frame_index = uint32_t(ao_frame & 0xFFFF);
	pc.spp = uint32_t(CLAMP(int(_p("rt_ao_spp", 1.0f)), 1, 16));
	pc.radius = MAX(_p("rt_ao_radius", 0.6f), 0.01f);
	pc.temporal_alpha = CLAMP(_p("rt_ao_temporal_alpha", 0.1f), 0.01f, 1.0f);
	pc.normal_bias = _p("rt_ao_normal_bias", 0.005f);
	pc.power = MAX(_p("rt_ao_power", 1.0f), 0.1f);
	pc.pad[0] = _p("rt_ao_nojit", 0.0f) > 0.5f ? 1u : 0u; // rt_ao_nojit (shader pad0 bit 0): own history texel when still

	RID nearest = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_NEAREST, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID linear = mat_storage->sampler_rd_get_default(RSE::CANVAS_ITEM_TEXTURE_FILTER_LINEAR, RSE::CANVAS_ITEM_TEXTURE_REPEAT_DISABLED);
	RID noisy = p_rb->get_texture(RB_SCOPE_REALISM_RTAO, SNAME("noisy"));
	RID hist_prev = p_rb->get_texture(RB_SCOPE_REALISM_RTAO, (ao_frame & 1) ? SNAME("history_a") : SNAME("history_b"));
	RID hist_cur = p_rb->get_texture(RB_SCOPE_REALISM_RTAO, (ao_frame & 1) ? SNAME("history_b") : SNAME("history_a"));
	RID den_a = p_rb->get_texture(RB_SCOPE_REALISM_RTAO, SNAME("denoise_a"));
	RID den_b = p_rb->get_texture(RB_SCOPE_REALISM_RTAO, SNAME("denoise_b"));
	auto set0 = [&](int p_mode) -> RID {
		RD::Uniform u_depth(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, p_depth }));
		RD::Uniform u_nr(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ nearest, p_normal_roughness }));
		RD::Uniform u_frame(RD::UNIFORM_TYPE_UNIFORM_BUFFER, 2, ao_frame_ubo);
		return cache->get_cache(ao_shader.version_get_shader(ao_version, p_mode), 0, u_depth, u_nr, u_frame);
	};

	RENDER_TIMESTAMP("Realism RT AO Trace");
	RD::ComputeListID cl = rd->compute_list_begin();
	{
		RD::Uniform u_tlas(RD::UNIFORM_TYPE_ACCELERATION_STRUCTURE, 0, p_rt->get_tlas());
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, noisy);
		rd->compute_list_bind_compute_pipeline(cl, ao_pipelines[REFL_TRACE]);
		rd->compute_list_bind_uniform_set(cl, set0(REFL_TRACE), 0);
		rd->compute_list_bind_uniform_set(cl, cache->get_cache(ao_shader.version_get_shader(ao_version, REFL_TRACE), 1, u_tlas, u_out), 1);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(AOPushConstant));
		rd->compute_list_dispatch_threads(cl, tsize.x, tsize.y, 1);
		rd->compute_list_add_barrier(cl);
	}
	{
		RD::Uniform u_cur(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, noisy }));
		RD::Uniform u_prev(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 1, Vector<RID>({ linear, hist_prev }));
		RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 2, hist_cur);
		rd->compute_list_bind_compute_pipeline(cl, ao_pipelines[REFL_TEMPORAL]);
		rd->compute_list_bind_uniform_set(cl, set0(REFL_TEMPORAL), 0);
		rd->compute_list_bind_uniform_set(cl, cache->get_cache(ao_shader.version_get_shader(ao_version, REFL_TEMPORAL), 1, u_cur, u_prev, u_out), 1);
		rd->compute_list_set_push_constant(cl, &pc, sizeof(AOPushConstant));
		rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
		rd->compute_list_add_barrier(cl);
	}
	{
		const int steps[2] = { 1, 2 };
		RID src[2] = { hist_cur, den_a };
		RID dst[2] = { den_a, den_b };
		rd->compute_list_bind_compute_pipeline(cl, ao_pipelines[REFL_DENOISE]);
		rd->compute_list_bind_uniform_set(cl, set0(REFL_DENOISE), 0);
		for (int i = 0; i < 2; i++) {
			RD::Uniform u_in(RD::UNIFORM_TYPE_SAMPLER_WITH_TEXTURE, 0, Vector<RID>({ nearest, src[i] }));
			RD::Uniform u_out(RD::UNIFORM_TYPE_IMAGE, 1, dst[i]);
			pc.step_size = steps[i];
			pc.last_step = i == 1 ? 1u : 0u;
			rd->compute_list_bind_uniform_set(cl, cache->get_cache(ao_shader.version_get_shader(ao_version, REFL_DENOISE), 1, u_in, u_out), 1);
			rd->compute_list_set_push_constant(cl, &pc, sizeof(AOPushConstant));
			rd->compute_list_dispatch_threads(cl, size.x, size.y, 1);
			rd->compute_list_add_barrier(cl);
		}
	}
	rd->compute_list_end();
	if (Realism *rs = Realism::get_singleton()) {
		rs->set_stat("rtao_width", tsize.x);
		rs->set_stat("rtao_height", tsize.y);
	}
	return den_b;
}
