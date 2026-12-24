/**************************************************************************/
/*  realism.cpp                                                           */
/**************************************************************************/
/*  Realism POC fork: runtime switches for the patched rendering features. */
/**************************************************************************/

#include "realism.h"

#include "core/config/project_settings.h"
#include "core/io/file_access.h"
#include "core/os/os.h"
#include "servers/rendering/rendering_server.h"

Realism *Realism::singleton = nullptr;

static const char *_feature_names[] = { "proof_pass", "rt_shadows", "rt_reflections", "rt_gi", "rt_ao" };
static constexpr uint32_t FEATURE_NAME_COUNT = sizeof(_feature_names) / sizeof(_feature_names[0]);

uint32_t Realism::_parse_features(const String &p_value) {
	// "proof_pass,rt_shadows" or a numeric bitmask ("5", "0x5").
	String v = p_value.strip_edges();
	if (v.is_empty()) {
		return 0;
	}
	if (v.is_valid_int()) {
		return uint32_t(v.to_int());
	}
	if (v.begins_with("0x") && v.substr(2).is_valid_hex_number(false)) {
		return uint32_t(v.substr(2).hex_to_int());
	}
	uint32_t mask = 0;
	for (const String &name : v.split(",", false)) {
		const String n = name.strip_edges();
		for (uint32_t i = 0; i < FEATURE_NAME_COUNT; i++) {
			if (n == _feature_names[i]) {
				mask |= 1u << i;
			}
		}
	}
	return mask;
}

// Realism fork (Q3 stage 2): fixed switch sets for the mobile real-time budget, applied before explicit
// features/params. mobile_ultra = the S24 Ultra (Adreno 750, Vulkan ray queries): RT sun shadows traced at half
// resolution + RT GI with coarse probes updated a quarter per frame (stage 1's starting values). mobile_off = every
// ray-traced feature off (the MatePad, or an A/B baseline on the S24).
struct RealismPreset {
	const char *name;
	const char *features; // replaces the feature set
	const char *params;
};
static const RealismPreset _presets[] = {
	{ "mobile_ultra", "rt_shadows,rt_gi",
			"rt_trace_scale=0.5,rt_spp=1,rt_temporal_alpha=0.1,rt_denoise_scale=1,"
			"ddgi_spacing=1.0,ddgi_rays=64,ddgi_fixed_rays=16,ddgi_update_div=4,ddgi_hysteresis=0.98,ddgi_shadows=1,"
			"ddgi_readbacks_per_frame=64,ddgi_max_probes=4096,rt_release_blas_scratch=1,rt_tlas_refit=1,"
			"rt_denoise_skip=1,rt_denoise_taps=9,rt_denoise_passes=2,rt_blas_lod=1" },
	{ "mobile_off", "", "" },
	// Desktop real time (Q3 stage 1, plan #2): RT sun shadows traced at half resolution, RT GI on a real-time
	// budget, temporal upscaling at 0.67 render scale (upscaler / upscale_scale: applied by the app's
	// scripts/realism_gi.gd, the viewport is the app's). FSR1 + TAA (upscaler=4): the most stable in the turn test
	// (stage 0: 2F hall slats worst step 0.087 vs TAA 0.14-0.16) and the cheapest, Godot's own GPU code. Not
	// FSR2 (2.5x TAA's slat shimmer), not MetalFX temporal (an intermittent GPU hang on the M5; stage 2).
	{ "realtime_high", "rt_shadows,rt_gi,rt_reflections",
			"rt_trace_scale=0.5,upscaler=4,upscale_scale=0.6,"
			// GI 96 rays, half the probes per frame + the ones within 4 m of the camera, 1 m spacing: ~2 ms at 1080p on
			// the M5 (stage 2 matrix) with FLIP vs Cycles S2 0.445 / S4 0.527 (vs 0.472 / 0.538 at 128 rays, all probes, 0.75 m).
			"ddgi_rays=96,ddgi_fixed_rays=32,ddgi_update_div=3,ddgi_spacing=1.0,ddgi_near_radius=4,ddgi_relocate_every=4,"
			"rt_release_blas_scratch=1,rt_tlas_refit=1,rt_denoise_skip=1,rt_blas_lod=1,"
			// q3-engine4, the 16.7 ms budget at 1080p (architect views, frame_budget sweeps on c4ef076): a third of the far
			// probes per frame (ddgi_update_div 2 -> 3 above, the ones within 4 m still every frame), two shadow-denoise
			// passes instead of three and FSR1 at 0.6 instead of 0.67 (upscale_scale above): living_sun 18.1 -> 14.3 ms,
			// bed02_window 19.8 -> 15.8 ms; interleaved FLIP vs Cycles test room 0.362 -> 0.352, S2 0.4142 -> 0.4130,
			// architect 0.3529 -> 0.3480.
			"rt_denoise_passes=2,"
			// Local lights light the GI volume with one RT shadow ray per probe-ray hit: night FLIP test room 0.436 -> 0.140,
			// house 0.362 -> 0.323 (luminance 0.35 / 0.66 -> 0.92 / 0.96 x Cycles); by day +0.1-0.4 ms.
			"ddgi_local_lights=2,"
			// ddgi_specular (q3-engine3/4): the sky's specular is occluded by the GI volume indoors. Interleaved FLIP vs
			// Cycles: test room 0.537 -> 0.349, S2 0.4153 -> 0.4118, architect 0.3497 -> 0.3505 (neutral); cost within
			// noise at 1080p (architect 22.15 / 23.62 -> 21.6-21.8 / 23.3-23.5 ms); 20-launch gate clean (gate_spec).
			// Re-measured with params reset per capture config (q3-engine4): test room 0.552 -> 0.340, S2 0.4177 -> 0.4144,
			// architect 0.3500 -> 0.3508.
			"ddgi_specular=1,"
			// Many-light shadows (q3-engine5): shadowed lamps share one denoised RT ratio instead of a shadow map each.
			// v1.2 (235e9f1), interleaved FLIP vs Cycles: house night (105 shadowed lamps) 0.3252 -> 0.2984, test room night
			// 0.1391 -> 0.1383, day identical; 1080p night living_sun 28.16 -> 19.32 ms, kitchen 22.91 -> 15.89, bed01
			// 19.51 -> 15.91 (day unchanged). Gate: 20/20 clean launches of the night variant (godot_586f943_gate).
			"rt_local_stochastic=1,"
			// Many-light shadows v2 (q3-engine6): per-tile light lists from the RT picks (lights found blocked over a 16 px
			// tile are skipped by the forward pass) and MIS picks over the kept lights. Interleaved FLIP vs Cycles: house
			// night 0.2984 -> 0.2966, test room night 0.1382 -> 0.1378, day unchanged, wall blotches mostly gone; 1080p
			// night living_sun 19.4 -> 16.2 ms, kitchen 16.0 -> 12.9, bed01 14.6 -> 13.4 (day +0.08 ms). Gate: 20/20
			// clean launches of the night variant (godot_77f51b7_gate).
			"rt_local_light_cull=1,"
			// Temporal stability (q3-engine6, plan #16): the turn test's pops are at the RT-shadows-only level (19 day / 17
			// night, all from the front glass), but a still camera shows FSR1 at 0.6 doubling the frame-to-frame noise of
			// native TAA (mean |dY| 0.0020 vs 0.0010 by day). Softer RCAS (FSR sharpness 1.2 instead of Godot's 0.2):
			// -25 / -29 % noise (day / night), FLIP architect 0.3146 -> 0.3141, test room 0.3531 -> 0.3539, house night
			// 0.2983 -> 0.2974; no cost. Applied by the addon's apply_viewport.
			"upscale_sharpness=1.2,"
			// q3-engine7 (the CC0 test room rendered at 1.5x the Cycles luminance): ddgi_unexposed, the GI volume without the
			// camera exposure (it was stale by the exposure ratio after every exposure change; by capture position: test
			// room 0.3662 -> 0.3528, S2 0.4293 -> 0.4156, night 0.2981 -> 0.2983, architect 0.3144 -> 0.3169); a probe
			// budget (small scenes get finer probes: the test room 0.5 m, the house keeps 1 m) and glass transmittance in
			// the RT sun / GI for materials that declare it (the house's glass doesn't): test room 0.3437 -> 0.1860,
			// luminance 1.55 -> 1.00x Cycles; house unchanged, no cost there. With those, the DDGI light in volumetric
			// fog wins on both scenes against one-bounce fog references: test room 0.2550 -> 0.1630, house 0.5551 ->
			// 0.4632 (rt_fog_gi; only with volumetric fog on). fog_ray_length integrates the froxel fog along the view
			// ray (stock Godot used the planar depth step: thinner fog toward the frame's edges): test room fog 0.1636 ->
			// 0.1564, house fog 0.4646 -> 0.4529.
			"ddgi_unexposed=1,ddgi_probe_budget=4000,ddgi_spacing_min=0.5,rt_transmittance=1,rt_fog_gi=1,fog_ray_length=1,"
			// q3-engine8: IES profiles on (no effect on lights without one; the CC0 test room's IES night 0.835 -> 0.205
			// against Cycles IES references).
			"ies_profiles=1,"
			// q3-engine8: ray-traced reflections at half resolution (SSR off through the addon), glass rays only on
			// premultiplied-alpha materials, the temporal / denoise passes skip pixels too rough to be traced. Measured in
			// q3-engine8's handoff (e8_refl3): FLIP and 1080p cost per scene.
			"rt_refl_trace_scale=0.5,rt_glass_premul_only=1,rt_refl_rough_skip=1,"
			// q3-engine8: the GI volume's fast adaptation only after lighting / scene changes (no per-texel trigger on ray
			// noise: test room 0.188 -> 0.162, house night 0.310 -> 0.305).
			"ddgi_adapt_frames=30,"
			// q3-engine8: local exposure (Unreal-style local tone mapping; a look feature, so the kit's physical captures turn
			// it off). Shipped look vs Cycles AgX (position-matched): test room 0.2324-0.2395 -> 0.2160 (the window views),
			// architect 0.3731-0.3764 -> 0.3682-0.3688; against Cycles' Standard view it moves the test room away (0.188 ->
			// 0.200) and the too-dark house closer (0.3085 -> 0.3035).
			"local_exposure=1,"
			// q3-engine9/10: the world radiance cache (wc_*, plan #18 redesign): cells on screen (10 cm near the camera)
			// trace their own cosine rays and replace the probe volume's per-pixel ambient (the screen pass; the opaque pass
			// skips its volume sample), RT reflection hits read the cache's outgoing light (lamps included at night).
			// q3-engine10: a cell-space filter in each cell's plane (wc_filter, the day "clouds" on sunlit walls) and a
			// dithered LOD pick on screen (wc_lod_dither, no seam at LOD boundaries). FLIP, wall mottling and 1080p cost per
			// scene in REALISM.md ("World radiance cache").
			"wc_enable=1,wc_screen=1,wc_refl_hits=1,wc_cell_size=0.1,wc_hit_volume=0,wc_filter=2,wc_filter_sigma=3,wc_lod_dither=0.5,"
			// q3-engine10: GI probe and world-cache hits on lightmapped surfaces read the lightmap (ddgi_lightmap_hits): in a
			// lightmapped layout the unbaked furniture gets the bake's bounce light (REALISM.md "Lightmaps at GI hits").
			"ddgi_lightmap_hits=1,"
			// q3-engine13: reflection-probe captures ray-trace the sun's visibility (probe_rt_sun: unshadowed sun in captures
			// made glossy furniture in sunless rooms 6-16x Cycles' reflection) and the world cache's cells on screen start their
			// rays toward the camera (wc_view_bias: crease anchors leaked bright samples); REALISM.md "Probe captures", "World
			// radiance cache". (q3-engine12's probe_exposure_fix is the stock behaviour again, no param; rt_gather_upsample
			// stays out: +0.09-0.13 ms at 1080p night.)
			"probe_rt_sun=1,wc_view_bias=0.02,"
			// ue-parity B1 (2026-12-22): emissive surfaces light the scene through the GI (ddgi_emissive). On the non-house
			// scenes (ue-parity results/2026-12-22-T13.1-slice1.md) the mean FLIP goes 0.1970 -> 0.1558 (the materials room
			// 0.5585 -> 0.2710; no other scene moves beyond noise), cost within 0.07 ms per scene, hang gate 20/20. A project
			// whose emitters are authored too bright opts out with rendering/realism/params="ddgi_emissive=0".
			"ddgi_emissive=1" },
	// (engine_fixes, the clearcoat reflection-vector fix, is not in a preset: interleaved A/B on the architect, b28,
	// ext_front 0.213 -> 0.220, bed02 / kitchen / living within 0.001.)
};

static void _apply_params(Realism *p_realism, const String &p_list) {
	for (const String &kv : p_list.split(",", false)) {
		if (kv.contains("=")) {
			p_realism->set_param(StringName(kv.get_slicec('=', 0).strip_edges()), kv.get_slicec('=', 1).to_float());
		}
	}
}

// "--name=value" from the engine's command line or the user arguments after "--"; the last one wins.
static bool _cmdline_value(OS *p_os, const String &p_name, String &r_value) {
	bool found = false;
	const String prefix = "--" + p_name + "=";
	for (const List<String> &list : { p_os->get_cmdline_args(), p_os->get_cmdline_user_args() }) {
		for (const String &arg : list) {
			if (arg.begins_with(prefix)) {
				r_value = arg.substr(prefix.length());
				found = true;
			}
		}
	}
	return found;
}

void Realism::register_project_settings() {
	GLOBAL_DEF("rendering/realism/proof_pass", false);
	GLOBAL_DEF("rendering/realism/rt_shadows", false);
	GLOBAL_DEF("rendering/realism/rt_reflections", false);
	GLOBAL_DEF("rendering/realism/rt_gi", false);
	GLOBAL_DEF("rendering/realism/rt_ao", false);
	GLOBAL_DEF(PropertyInfo(Variant::INT, "rendering/realism/debug_view", PROPERTY_HINT_ENUM, "None,Proof Grayscale,False Color Luminance"), 0);
	GLOBAL_DEF("rendering/realism/preset", ""); // A preset name (realtime_high, mobile_ultra, mobile_off); env/args override it.
	// The project's own params ("name=value,..."), applied over whichever preset is active (the project's or REALISM_PRESET /
	// --realism-preset), under REALISM_PARAMS / --realism-params: a project keeps a preset but opts one setting out.
	GLOBAL_DEF("rendering/realism/params", "");
}

void Realism::load_settings() {
	uint32_t mask = 0;
	ProjectSettings *ps = ProjectSettings::get_singleton();
	const String ps_params = ps ? String(GLOBAL_GET("rendering/realism/params")).strip_edges() : String();
	if (ps) {
		for (uint32_t i = 0; i < FEATURE_NAME_COUNT; i++) {
			if (bool(GLOBAL_GET(String("rendering/realism/") + _feature_names[i]))) {
				mask |= 1u << i;
			}
		}
		debug_view.store(int32_t(GLOBAL_GET("rendering/realism/debug_view")), std::memory_order_relaxed);
		const String ps_preset = GLOBAL_GET("rendering/realism/preset");
		for (const RealismPreset &p : _presets) {
			if (!ps_preset.is_empty() && ps_preset.strip_edges() == p.name) {
				mask = _parse_features(p.features); // The project's preset; REALISM_PRESET / --realism-preset replace it below.
				_apply_params(this, p.params);
				print_line("Realism: project preset " + ps_preset);
			}
		}
		if (!ps_params.is_empty()) {
			_apply_params(this, ps_params);
		}
	}
	OS *os = OS::get_singleton();
	if (os) {
		// Environment (REALISM_*) first, then the same switches from the command line (--realism-*), which is the
		// only route on Android: the export preset's Command Line > Extra Args. In each, a preset applies first and
		// explicit features/params override it.
		String v;
		String preset = os->has_environment("REALISM_PRESET") ? os->get_environment("REALISM_PRESET") : String();
		if (_cmdline_value(os, "realism-preset", v)) {
			preset = v;
		}
		if (preset.strip_edges() == "none") {
			// Opt out of the project's preset (e.g. rendering/realism/preset.macos): no features, and none of its params
			// (its upscaler too), so a run is the plain fork = stock behaviour unless switches follow.
			mask = 0;
			MutexLock lock(params_mutex);
			params.clear();
			params_serial++;
		} else if (!preset.is_empty()) {
			bool known = false;
			for (const RealismPreset &p : _presets) {
				if (preset.strip_edges() == p.name) {
					mask = _parse_features(p.features);
					_apply_params(this, p.params);
					known = true;
				}
			}
			if (!known) {
				WARN_PRINT("Realism: unknown preset \"" + preset + "\" (realtime_high, mobile_ultra, mobile_off, none).");
			}
			if (!ps_params.is_empty()) {
				_apply_params(this, ps_params); // The project's own params stay over the env / command-line preset.
			}
		}
		if (os->has_environment("REALISM_FEATURES")) {
			mask = _parse_features(os->get_environment("REALISM_FEATURES"));
		}
		if (_cmdline_value(os, "realism-features", v)) {
			mask = _parse_features(v);
		}
		if (os->has_environment("REALISM_DEBUG_VIEW")) {
			set_debug_view(DebugView(os->get_environment("REALISM_DEBUG_VIEW").to_int()));
		}
		if (_cmdline_value(os, "realism-debug-view", v)) {
			set_debug_view(DebugView(v.to_int()));
		}
		if (os->has_environment("REALISM_PARAMS")) {
			_apply_params(this, os->get_environment("REALISM_PARAMS"));
		}
		if (_cmdline_value(os, "realism-params", v)) {
			_apply_params(this, v);
		}
		if (!preset.is_empty()) {
			print_line("Realism: preset " + preset);
		}
	}
	features.store(mask, std::memory_order_relaxed);
	if (mask != 0 || get_debug_view() != DEBUG_VIEW_NONE) {
		print_line("Realism: " + get_status());
	}
}

void Realism::set_feature_enabled(Feature p_feature, bool p_enabled) {
	ERR_FAIL_INDEX(int(p_feature), int(FEATURE_MAX));
	const uint32_t bit = 1u << uint32_t(p_feature);
	if (p_enabled) {
		features.fetch_or(bit, std::memory_order_relaxed);
	} else {
		features.fetch_and(~bit, std::memory_order_relaxed);
	}
}

void Realism::set_debug_view(DebugView p_view) {
	ERR_FAIL_INDEX(int(p_view), int(DEBUG_VIEW_MAX));
	debug_view.store(int32_t(p_view), std::memory_order_relaxed);
}

void Realism::set_param(const StringName &p_name, float p_value) {
	MutexLock lock(params_mutex);
	const float *old = params.getptr(p_name);
	if (old == nullptr || *old != p_value) {
		params_serial++;
	}
	params[p_name] = p_value;
}

void Realism::clear_param(const StringName &p_name) {
	MutexLock lock(params_mutex);
	if (params.erase(p_name)) {
		params_serial++;
	}
}

float Realism::get_param(const StringName &p_name, float p_default) const {
	MutexLock lock(params_mutex);
	const float *v = params.getptr(p_name);
	return v ? *v : p_default;
}

void Realism::set_stat(const StringName &p_name, double p_value) {
	MutexLock lock(stats_mutex);
	stats_values[p_name] = p_value;
}

Dictionary Realism::get_stats() const {
	MutexLock lock(stats_mutex);
	Dictionary d;
	for (const KeyValue<StringName, double> &E : stats_values) {
		d[E.key] = E.value;
	}
	return d;
}

void Realism::set_frame_profiling(bool p_enable) {
	RenderingServer::get_singleton()->set_frame_profiling_enabled(p_enable);
}

Array Realism::get_frame_profile() const {
	Array a;
	for (const RenderingServerTypes::FrameProfileArea &area : RenderingServer::get_singleton()->get_frame_profile()) {
		Dictionary d;
		d["name"] = area.name;
		d["gpu_msec"] = area.gpu_msec;
		d["cpu_msec"] = area.cpu_msec;
		a.push_back(d);
	}
	return a;
}

String Realism::get_status() const {
	String s = "features=";
	const uint32_t mask = get_feature_mask();
	bool any = false;
	for (uint32_t i = 0; i < FEATURE_NAME_COUNT; i++) {
		if (mask & (1u << i)) {
			s += String(any ? "," : "") + _feature_names[i];
			any = true;
		}
	}
	if (!any) {
		s += "none";
	}
	s += " debug_view=" + itos(get_debug_view());
	return s;
}


// ---------------------------------------------------------------------------------------------------------------
// IES light profiles (ies_profiles). IESNA LM-63 (1986 / 1991 / 1995 / 2002): header lines up to "TILT=", then
// numbers: #lamps, lumens per lamp, candela multiplier, #vertical angles, #horizontal angles, photometric type,
// units, width, length, height, ballast factor, (future use / ballast-lamp factor), input watts, the vertical angles,
// the horizontal angles, then #horizontal x #vertical candela values (one vertical set per horizontal angle). Type C
// photometry (the common one): vertical 0 = nadir; horizontal sets 0 (symmetric), 0..90 (quadrants), 0..180
// (bilateral) or 0..360. Types A / B are read as C (rare for interior luminaires).

// Candela at (h, v) degrees from the file's grid, with the symmetries above; 0 outside the vertical range.
static float _ies_lookup(const Vector<float> &p_v, const Vector<float> &p_h, const Vector<float> &p_cd, float p_hd, float p_vd) {
	const int nv = p_v.size();
	const int nh = p_h.size();
	if (p_vd < p_v[0] - 1e-4f || p_vd > p_v[nv - 1] + 1e-4f) {
		return 0.0f;
	}
	float h = p_hd;
	if (nh > 1) {
		const float last = p_h[nh - 1];
		if (Math::abs(last - 90.0f) < 1e-3f) {
			h = Math::fmod(h, 180.0f);
			if (h > 90.0f) {
				h = 180.0f - h;
			}
		} else if (Math::abs(last - 180.0f) < 1e-3f) {
			if (h > 180.0f) {
				h = 360.0f - h;
			}
		}
	}
	auto locate = [](const Vector<float> &p_a, float p_x, int &r_i, float &r_t, bool p_wrap360) {
		const int n = p_a.size();
		if (n == 1) {
			r_i = 0;
			r_t = 0.0f;
			return;
		}
		if (p_x <= p_a[0]) {
			r_i = 0;
			r_t = 0.0f;
			return;
		}
		if (p_x >= p_a[n - 1]) {
			if (p_wrap360 && p_a[n - 1] < 360.0f - 1e-3f && Math::abs(p_a[0]) < 1e-3f) {
				r_i = n - 1; // between the last angle and 360 (= the first)
				r_t = (p_x - p_a[n - 1]) / (360.0f - p_a[n - 1]);
				return;
			}
			r_i = n - 2;
			r_t = 1.0f;
			return;
		}
		int i = 0;
		while (i < n - 2 && p_a[i + 1] < p_x) {
			i++;
		}
		r_i = i;
		r_t = (p_x - p_a[i]) / MAX(p_a[i + 1] - p_a[i], 1e-6f);
	};
	int vi, hi;
	float vt, ht;
	locate(p_v, p_vd, vi, vt, false);
	locate(p_h, h, hi, ht, true);
	auto cd = [&](int p_hi, int p_vi) -> float {
		return p_cd[(p_hi % nh) * nv + CLAMP(p_vi, 0, nv - 1)];
	};
	const int vi1 = MIN(vi + 1, nv - 1);
	const int hi1 = nh == 1 ? 0 : (hi + 1) % nh;
	const float a = Math::lerp(cd(hi, vi), cd(hi, vi1), vt);
	const float b = Math::lerp(cd(hi1, vi), cd(hi1, vi1), vt);
	return MAX(0.0f, Math::lerp(a, b, ht));
}

int Realism::_ies_add_grid(const Vector<float> &p_v_deg, const Vector<float> &p_h_deg, const Vector<float> &p_candela, const String &p_name) {
	ERR_FAIL_COND_V(p_v_deg.is_empty() || p_h_deg.is_empty() || p_candela.size() != p_v_deg.size() * p_h_deg.size(), -1);
	Vector<float> grid;
	grid.resize(IES_V_SAMPLES * IES_H_SAMPLES);
	float peak = 0.0f;
	for (int j = 0; j < IES_H_SAMPLES; j++) {
		const float hd = 360.0f * float(j) / float(IES_H_SAMPLES - 1);
		for (int i = 0; i < IES_V_SAMPLES; i++) {
			const float vd = 180.0f * float(i) / float(IES_V_SAMPLES - 1);
			const float c = _ies_lookup(p_v_deg, p_h_deg, p_candela, hd, vd);
			grid.write[j * IES_V_SAMPLES + i] = c;
			peak = MAX(peak, c);
		}
	}
	ERR_FAIL_COND_V_MSG(peak <= 0.0f, -1, "Realism IES: the profile has no positive candela value.");
	// Flux of the normalised profile over the sphere / 4 pi: the share of an isotropic emitter at the peak intensity.
	double flux = 0.0;
	const double dv = Math::PI / double(IES_V_SAMPLES - 1);
	const double dh = Math::TAU / double(IES_H_SAMPLES - 1);
	for (int j = 0; j < IES_H_SAMPLES - 1; j++) {
		for (int i = 0; i < IES_V_SAMPLES; i++) {
			const double v = dv * i;
			const double wv = (i == 0 || i == IES_V_SAMPLES - 1) ? 0.5 : 1.0;
			flux += double(grid[j * IES_V_SAMPLES + i] / peak) * Math::sin(v) * dv * wv * dh;
		}
	}
	for (float &g : grid) {
		g /= peak;
	}
	MutexLock lock(ies_mutex);
	ERR_FAIL_COND_V_MSG(ies_info.size() >= IES_MAX_PROFILES, -1, "Realism IES: too many profiles.");
	const int id = ies_info.size();
	const int base = ies_table.size();
	ies_table.resize(base + grid.size());
	memcpy(ies_table.ptrw() + base, grid.ptr(), grid.size() * sizeof(float));
	Dictionary info;
	info["name"] = p_name;
	info["peak_candela"] = peak;
	info["flux_fraction"] = flux / (4.0 * Math::PI);
	info["vertical_angles"] = p_v_deg.size();
	info["horizontal_angles"] = p_h_deg.size();
	info["vertical_range"] = Vector2(p_v_deg[0], p_v_deg[p_v_deg.size() - 1]);
	info["horizontal_range"] = Vector2(p_h_deg[0], p_h_deg[p_h_deg.size() - 1]);
	ies_info.push_back(info);
	ies_serial.fetch_add(1, std::memory_order_acq_rel);
	return id;
}

int Realism::ies_profile_add(const String &p_ies_text, const String &p_name) {
	const Vector<String> lines = p_ies_text.replace("\r", "\n").split("\n");
	int li = 0;
	bool tilt = false;
	String tilt_mode;
	for (; li < lines.size(); li++) {
		const String l = lines[li].strip_edges();
		if (l.begins_with("TILT")) {
			tilt = true;
			tilt_mode = l.get_slice("=", 1).strip_edges();
			li++;
			break;
		}
	}
	ERR_FAIL_COND_V_MSG(!tilt, -1, "Realism IES: no TILT= line (not an LM-63 file?).");
	Vector<float> nums;
	for (; li < lines.size(); li++) {
		for (const String &t : lines[li].replace(",", " ").replace("\t", " ").split(" ", false)) {
			if (t.is_valid_float()) {
				nums.push_back(t.to_float());
			}
		}
	}
	int k = 0;
	if (tilt_mode == "INCLUDE") {
		ERR_FAIL_COND_V(nums.size() < 2, -1);
		k = 1; // lamp-to-luminaire geometry
		const int nt = int(nums[k++]);
		k += 2 * nt; // tilt angles and multipliers (ignored: the lamp is assumed in its rated position)
	}
	ERR_FAIL_COND_V_MSG(nums.size() < k + 13, -1, "Realism IES: header numbers missing.");
	const float lumens = nums[k + 0] * nums[k + 1]; // #lamps x lumens per lamp (negative: absolute photometry)
	const float multiplier = nums[k + 2];
	const int nv = int(nums[k + 3]);
	const int nh = int(nums[k + 4]);
	const int ptype = int(nums[k + 5]);
	k += 13;
	ERR_FAIL_COND_V_MSG(nv < 1 || nh < 1 || nums.size() < k + nv + nh + nv * nh, -1, "Realism IES: angle or candela values missing.");
	Vector<float> v, h, cd;
	for (int i = 0; i < nv; i++) {
		v.push_back(nums[k++]);
	}
	for (int i = 0; i < nh; i++) {
		h.push_back(nums[k++]);
	}
	for (int i = 0; i < nv * nh; i++) {
		cd.push_back(nums[k++] * multiplier);
	}
	if (ptype != 1) {
		WARN_PRINT(vformat("Realism IES: photometric type %d read as type C.", ptype));
	}
	const int id = _ies_add_grid(v, h, cd, p_name);
	if (id >= 0) {
		MutexLock lock(ies_mutex);
		ies_info.write[id]["lumens"] = lumens;
		ies_info.write[id]["photometric_type"] = ptype;
	}
	return id;
}

int Realism::ies_profile_add_file(const String &p_path) {
	Error err = OK;
	const String text = FileAccess::get_file_as_string(p_path, &err);
	ERR_FAIL_COND_V_MSG(err != OK, -1, "Realism IES: can't read " + p_path);
	return ies_profile_add(text, p_path.get_file());
}

int Realism::ies_profile_get_count() const {
	MutexLock lock(ies_mutex);
	return ies_info.size();
}

Dictionary Realism::ies_profile_get_info(int p_profile) const {
	MutexLock lock(ies_mutex);
	ERR_FAIL_INDEX_V(p_profile, ies_info.size(), Dictionary());
	return ies_info[p_profile].duplicate();
}

void Realism::light_set_ies_profile(RID p_light, int p_profile) {
	MutexLock lock(ies_mutex);
	if (p_profile < 0) {
		light_ies.erase(p_light);
	} else {
		ERR_FAIL_INDEX(p_profile, ies_info.size());
		light_ies[p_light] = p_profile;
	}
}

int Realism::light_get_ies_profile(RID p_light) const {
	MutexLock lock(ies_mutex);
	const int *p = light_ies.getptr(p_light);
	return p ? *p : -1;
}

static Vector2 _ies_oct(Vector3 p_n) {
	p_n /= MAX(Math::abs(p_n.x) + Math::abs(p_n.y) + Math::abs(p_n.z), 1e-12f);
	if (p_n.z >= 0.0f) {
		return Vector2(p_n.x, p_n.y);
	}
	return Vector2((1.0f - Math::abs(p_n.y)) * (p_n.x >= 0.0f ? 1.0f : -1.0f), (1.0f - Math::abs(p_n.x)) * (p_n.y >= 0.0f ? 1.0f : -1.0f));
}

void Realism::ies_encode_record(const Vector3 &p_z, const Vector3 &p_y, int p_profile, uint32_t r_rec[2]) {
	if (p_profile < 0 || p_profile >= IES_MAX_PROFILES) {
		r_rec[0] = 0;
		r_rec[1] = 0;
		return;
	}
	const Vector2 z = _ies_oct(p_z.normalized());
	const Vector2 y = _ies_oct(p_y.normalized());
	auto snorm16 = [](float p_v) -> uint32_t {
		return uint32_t(int32_t(Math::round(CLAMP(p_v, -1.0f, 1.0f) * 32767.0f))) & 0xFFFFu;
	};
	auto unorm12 = [](float p_v) -> uint32_t {
		return uint32_t(Math::round(CLAMP(p_v * 0.5f + 0.5f, 0.0f, 1.0f) * 4095.0f));
	};
	r_rec[0] = snorm16(z.x) | (snorm16(z.y) << 16);
	r_rec[1] = uint32_t(p_profile + 1) | (unorm12(y.x) << 8) | (unorm12(y.y) << 20);
}

int Realism::get_ies_table(Vector<float> &r_table) const {
	MutexLock lock(ies_mutex);
	r_table = ies_table;
	return ies_info.size();
}

void Realism::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_feature_enabled", "feature", "enabled"), &Realism::set_feature_enabled);
	ClassDB::bind_method(D_METHOD("is_feature_enabled", "feature"), &Realism::is_feature_enabled);
	ClassDB::bind_method(D_METHOD("get_feature_mask"), &Realism::get_feature_mask);
	ClassDB::bind_method(D_METHOD("set_feature_mask", "mask"), &Realism::set_feature_mask);
	ClassDB::bind_method(D_METHOD("set_debug_view", "view"), &Realism::set_debug_view);
	ClassDB::bind_method(D_METHOD("get_debug_view"), &Realism::get_debug_view);
	ClassDB::bind_method(D_METHOD("set_param", "name", "value"), &Realism::set_param);
	ClassDB::bind_method(D_METHOD("get_param", "name", "default"), &Realism::get_param, DEFVAL(0.0f));
	ClassDB::bind_method(D_METHOD("clear_param", "name"), &Realism::clear_param);
	ClassDB::bind_method(D_METHOD("get_status"), &Realism::get_status);
	ClassDB::bind_method(D_METHOD("get_stats"), &Realism::get_stats);
	ClassDB::bind_method(D_METHOD("set_frame_profiling", "enable"), &Realism::set_frame_profiling);
	ClassDB::bind_method(D_METHOD("get_frame_profile"), &Realism::get_frame_profile);
	ClassDB::bind_method(D_METHOD("ies_profile_add", "ies_text", "name"), &Realism::ies_profile_add, DEFVAL(String()));
	ClassDB::bind_method(D_METHOD("ies_profile_add_file", "path"), &Realism::ies_profile_add_file);
	ClassDB::bind_method(D_METHOD("ies_profile_get_count"), &Realism::ies_profile_get_count);
	ClassDB::bind_method(D_METHOD("ies_profile_get_info", "profile"), &Realism::ies_profile_get_info);
	ClassDB::bind_method(D_METHOD("light_set_ies_profile", "light", "profile"), &Realism::light_set_ies_profile);
	ClassDB::bind_method(D_METHOD("light_get_ies_profile", "light"), &Realism::light_get_ies_profile);

	BIND_ENUM_CONSTANT(FEATURE_PROOF_PASS);
	BIND_ENUM_CONSTANT(FEATURE_RT_SHADOWS);
	BIND_ENUM_CONSTANT(FEATURE_RT_REFLECTIONS);
	BIND_ENUM_CONSTANT(FEATURE_RT_GI);
	BIND_ENUM_CONSTANT(FEATURE_RT_AO);
	BIND_ENUM_CONSTANT(FEATURE_MAX);

	BIND_ENUM_CONSTANT(DEBUG_VIEW_NONE);
	BIND_ENUM_CONSTANT(DEBUG_VIEW_PROOF_GRAYSCALE);
	BIND_ENUM_CONSTANT(DEBUG_VIEW_FALSE_COLOR_LUMINANCE);
	BIND_ENUM_CONSTANT(DEBUG_VIEW_MAX);
}

Realism::Realism() {
	singleton = this;
}

Realism::~Realism() {
	if (singleton == this) {
		singleton = nullptr;
	}
}
