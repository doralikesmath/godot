/**************************************************************************/
/*  realism.cpp                                                           */
/**************************************************************************/
/*  Realism POC fork: runtime switches for the patched rendering features. */
/**************************************************************************/

#include "realism.h"

#include "core/config/project_settings.h"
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
	{ "realtime_high", "rt_shadows,rt_gi",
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
			"ddgi_unexposed=1,ddgi_probe_budget=4000,ddgi_spacing_min=0.5,rt_transmittance=1,rt_fog_gi=1,fog_ray_length=1" },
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
}

void Realism::load_settings() {
	uint32_t mask = 0;
	ProjectSettings *ps = ProjectSettings::get_singleton();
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
	params[p_name] = p_value;
}

void Realism::clear_param(const StringName &p_name) {
	MutexLock lock(params_mutex);
	params.erase(p_name);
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
