/**************************************************************************/
/*  realism.h                                                             */
/**************************************************************************/
/*  Realism POC fork: runtime switches for the patched rendering features. */
/**************************************************************************/

#pragma once

#include "core/object/class_db.h"
#include "core/object/object.h"
#include "core/os/mutex.h"
#include "core/templates/hash_map.h"
#include "core/templates/rid.h"
#include "core/variant/dictionary.h"

#include <atomic>

// One place that every realism patch reads its switches from, so each feature can be A/B'd
// against stock by flipping a flag:
//  - project settings  rendering/realism/*  (read once at startup),
//  - environment       REALISM_FEATURES=<comma list or bitmask>, REALISM_DEBUG_VIEW=<int>,
//                      REALISM_PARAMS="name=value,..."  (override the settings; for test scripts),
//  - script API        the `Realism` engine singleton (runtime changes from the app).
// The renderer reads the atomics on the render thread; writes come from the main thread.
class Realism : public Object {
	GDCLASS(Realism, Object);

	static Realism *singleton;

public:
	// GPU error epoch: bumped by a rendering driver whenever a command buffer completes with an error (a watchdog
	// hang, or a buffer discarded during GPU recovery). Its work may be lost, so the RT scene rebuilds every
	// acceleration structure and the GI volume when it changes (RealismRT::update_scene).
	static inline std::atomic<uint32_t> gpu_error_epoch{ 0 };

private:

public:
	enum Feature {
		FEATURE_PROOF_PASS = 0, // Scaffold round trip: grayscale in the tonemap pass.
		FEATURE_RT_SHADOWS = 1, // Reserved: ray-traced shadows (Metal ray query).
		FEATURE_RT_REFLECTIONS = 2, // Reserved: ray-traced reflections.
		FEATURE_RT_GI = 3, // Reserved: ray-traced dynamic GI.
		FEATURE_RT_AO = 4, // Short-range ray-traced ambient occlusion (contact).
		FEATURE_MAX = 32,
	};

	enum DebugView {
		DEBUG_VIEW_NONE = 0,
		DEBUG_VIEW_PROOF_GRAYSCALE = 1, // Tonemapped luminance only (proves the hook is live).
		DEBUG_VIEW_FALSE_COLOR_LUMINANCE = 2, // Exposure heat map of the tonemapped image.
		DEBUG_VIEW_MAX,
	};

private:
	std::atomic<uint32_t> features{ 0 };
	std::atomic<int32_t> debug_view{ DEBUG_VIEW_NONE };
	mutable Mutex params_mutex;
	HashMap<StringName, float> params;
	std::atomic<uint64_t> params_serial{ 0 }; // bumped by every set_param that changes a value and every clear_param
	mutable Mutex stats_mutex;
	HashMap<StringName, double> stats_values; // Written by the renderer each frame (e.g. RT scene stats).

	static uint32_t _parse_features(const String &p_value);

	// IES light profiles (ies_profiles): LM-63 photometric files, resampled to a fixed angular grid and normalised to
	// their peak; lights reference a profile by their RenderingServer light RID (Light3D.get_base()).
	mutable Mutex ies_mutex;
	Vector<float> ies_table; // per profile IES_H_SAMPLES rows (horizontal angle) x IES_V_SAMPLES columns (vertical)
	Vector<Dictionary> ies_info;
	HashMap<RID, int> light_ies;
	std::atomic<uint32_t> ies_serial{ 1 }; // the table changed (the renderer re-uploads its atlas)
	int _ies_add_grid(const Vector<float> &p_v_deg, const Vector<float> &p_h_deg, const Vector<float> &p_candela, const String &p_name);

protected:
	static void _bind_methods();

public:
	static Realism *get_singleton() { return singleton; }

	static void register_project_settings();
	void load_settings(); // Project settings, then environment overrides.

	void set_feature_enabled(Feature p_feature, bool p_enabled);
	bool is_feature_enabled(Feature p_feature) const { return (features.load(std::memory_order_relaxed) >> uint32_t(p_feature)) & 1u; }
	uint32_t get_feature_mask() const { return features.load(std::memory_order_relaxed); }
	void set_feature_mask(uint32_t p_mask) { features.store(p_mask, std::memory_order_relaxed); }

	void set_debug_view(DebugView p_view);
	DebugView get_debug_view() const { return DebugView(debug_view.load(std::memory_order_relaxed)); }

	void set_param(const StringName &p_name, float p_value);
	void clear_param(const StringName &p_name); // Back to the default (tools that undo a set_param).
	uint64_t get_params_serial() const { return params_serial.load(); } // rt_ref_mode: restart the accumulation on any change
	float get_param(const StringName &p_name, float p_default = 0.0f) const;

	String get_status() const; // One line, for logs.

	// IES light profiles (Realism param ies_profiles = 1 turns them on; default 0 = ignored). The grid: vertical angle
	// 0..180 degrees (0 = nadir = the light's local -Z, Blender / Cycles convention v = acos(-z)) x horizontal angle
	// 0..360 degrees inclusive (h = atan2(x, y) + 180 in the light's local frame), intensity / peak intensity.
	static constexpr int IES_V_SAMPLES = 128;
	static constexpr int IES_H_SAMPLES = 32;
	static constexpr int IES_MAX_PROFILES = 255;
	int ies_profile_add(const String &p_ies_text, const String &p_name = String()); // -1 on a parse error
	int ies_profile_add_file(const String &p_path); // reads the file (res://, user:// or absolute)
	int ies_profile_get_count() const;
	Dictionary ies_profile_get_info(int p_profile) const; // peak_candela, lumens, flux_fraction, angles, name
	void light_set_ies_profile(RID p_light, int p_profile); // -1 removes it
	int light_get_ies_profile(RID p_light) const;
	uint32_t get_ies_serial() const { return ies_serial.load(std::memory_order_acquire); }
	int get_ies_table(Vector<float> &r_table) const; // returns the profile count
	// A light's IES record (two uints, decoded by shaders/realism_ies_inc.glsl): the light's local +Z and +Y axes in the
	// shader's space (octahedral snorm16x2; 12-bit x2) and profile + 1 in the low 8 bits of the second word.
	static void ies_encode_record(const Vector3 &p_z, const Vector3 &p_y, int p_profile, uint32_t r_rec[2]);

	// Measurements: renderer-published stats, and the GPU/CPU frame profile (RENDER_TIMESTAMP areas).
	void set_stat(const StringName &p_name, double p_value);
	Dictionary get_stats() const;
	void set_frame_profiling(bool p_enable);
	Array get_frame_profile() const;

	Realism();
	~Realism();
};

VARIANT_ENUM_CAST(Realism::Feature);
VARIANT_ENUM_CAST(Realism::DebugView);
