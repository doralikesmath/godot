// Realism fork: lighting of a ray hit, shared by the RT reflection trace, the RT gather and (M0) its gx arms
// (realism_rt_reflections.glsl MODE_TRACE). Moved out of that shader's trace unchanged for the legacy paths; M0's
// gx_hits modes (gather only, push-constant bits GX_*) are added around it:
//   H0 shaded   albedo x (sun with an RT shadow ray + the DDGI volume at the hit) + emission; no cache
//   H1 cached   the world cache's outgoing radiance around the hit at wc_refl_lod_bias (as wc_refl_hits), H0 per hit
//               when the cell has too few samples or lies beyond wc_screen_distance
//   H2          as H1 with the hit LOD bias 0 (the screen pass's cell size)
//   H3          as H2, but H0 when the ray is shorter than the hit's cell edge (SHaRC's rule)
// gx shaded hits add the local lights (ddgi_local_lights, gx_hit_local; realism_local_lights_inc.glsl, included by the
// trace under GATHER); the legacy paths don't.
// The including shader declares, before including this file: params (rough_skip; pad0 = the emission gain's bits),
// frame, ddgi, gi_records, tri_normals, directional_lights, tlas, TRACE_QUERY, sky_radiance, ddgi_sample_irradiance,
// the wc_* functions, the RT_REFL_* bits and REALISM_EMITTER_SPEC_LO / HI, MAX_DIRECTIONAL_LIGHTS, NO_NORMALS and,
// under GATHER, the GX_* bits.

// p_origin / p_dir / p_t: the ray and its closest hit; p_inst / p_prim: the hit's instance and primitive; p_pix: the
// traced pixel (the cache anchor's random seed); p_rough: the pixel's roughness (view-only emitters' share).
// r_cached: the hit read the cache; r_shadow_rays: shadow rays traced here.
#ifndef REALISM_HIT_EMISSION
#define REALISM_HIT_EMISSION(m_rec, m_prim) vec3(unpackHalf2x16(m_rec.emission_rg), unpackHalf2x16(m_rec.emission_b).x)
#endif
vec3 realism_shade_hit(vec3 p_origin, vec3 p_dir, float p_t, uint p_inst, uint p_prim, ivec2 p_pix, float p_rough, out bool r_cached, out uint r_shadow_rays) {
	vec3 radiance = vec3(0.0);
	r_shadow_rays = 0u;
	GIRecord rec = gi_records.data[p_inst];
	vec3 hn = -p_dir;
	if (rec.tri_offset != NO_NORMALS) {
		vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[rec.tri_offset + p_prim]));
		hn = normalize(vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no)));
	}
	if (dot(hn, p_dir) > 0.0) {
		hn = -hn; // Seen from behind (two-sided, or a backface): shade the facing side.
	}
	vec3 hit = p_origin + p_dir * p_t;
	bool cached = false;
#ifdef GATHER
	const bool gx = (params.rough_skip & GX_ON) != 0u;
	const uint gx_hits = (params.rough_skip & GX_HITS_MASK) >> GX_HITS_SHIFT;
#else
	const bool gx = false;
	const uint gx_hits = 0u;
#endif
	// Legacy (gx off): wc_refl_hits decides. gx: H1-H3 read the cache whenever it exists; H0 never.
	bool try_cache = gx ? (gx_hits != 0u && (ddgi.wc_a.x & WC_FLAG_ON) != 0u) : (ddgi.wc_a.x & WC_FLAG_REFL_HITS) != 0u;
	const uint hit_bias = (gx && gx_hits >= 2u) ? 0u : WC_REFL_LOD_BIAS;
	if (try_cache && gx && gx_hits == 3u) {
		uint near_lod;
		try_cache = p_t >= wc_cell_size(hit, 0u, near_lod); // H3: a ray shorter than its hit's cell is shaded.
	}
	if (try_cache && distance(hit, frame.cam_to_world[3].xyz) < ddgi.wc_e.y) {
		// wc_refl_hits: the cache's outgoing radiance around the hit (bilinear in its plane; it includes the hit's local
		// lights and emission) instead of a sun shadow ray + a volume sample, for hits within wc_screen_distance of the
		// camera (farther cells are coarse, and a cell fresh after a camera jump, lit from a few anchors, could show a
		// sunlit facade where it is shadowed: a bright patch reflected in a glossy wall of the house's exterior views)
		// and from cells with wc_screen_min_samples samples. The hit's own cell is claimed and kept.
		int own;
		uvec2 own_key;
		vec4 l = wc_bilinear(hit, hn, 0u, float(ddgi.wc_d.z), hit_bias, 0.0, own, own_key);
		bool fresh = false;
		if (own < 0) {
			own = wc_find_or_insert(own_key, fresh);
		}
		if (own >= 0) {
			wc_touch(own, hit, hn, p_inst, uint(p_pix.x) * 0x9e3779b9u + uint(p_pix.y) * 0x85ebca6bu + 0x1234567u);
		}
		if (l.a > 1e-3) {
			radiance = l.rgb / l.a / max(ddgi.local.w, 1e-20); // The volume's units -> this view's exposure.
			cached = true;
		}
	}
	vec3 light = vec3(0.0);
	for (uint i = 0u; !cached && i < min(uint(frame.misc.x), uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
		vec3 L = normalize(mat3(frame.cam_to_world) * directional_lights.data[i].direction);
		float ndl = dot(hn, L);
		if (ndl <= 0.0) {
			continue;
		}
		float vis = 1.0;
		if (directional_lights.data[i].shadow_opacity > 0.001) {
			rayQueryEXT sq;
			rayQueryInitializeEXT(sq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0x01, hit + hn * 0.01, 0.0005, L, 2000.0);
			TRACE_QUERY(sq);
			vis = rayQueryGetIntersectionTypeEXT(sq, true) != gl_RayQueryCommittedIntersectionNoneEXT ? 1.0 - directional_lights.data[i].shadow_opacity : 1.0;
			r_shadow_rays++;
		}
		light += directional_lights.data[i].color * directional_lights.data[i].energy * (ndl * vis / M_PI);
	}
#ifdef GATHER
	if (gx && !cached && frame.gx_ext.x > 0u) {
		// gx shaded hits (H0, and H1-H3's fallbacks) also take the local lights' direct light, as the cache's relight does
		// (realism_gi.glsl gi_hit_light: the same loop, lights and shadow-ray picks), so H0 and H1 see the same lights.
		gx_local_shadow_rays = 0u;
		light += local_lights_radiance(hit, hn, uint(p_pix.x) * 0x9e3779b9u + uint(p_pix.y) * 0x85ebca6bu + params.frame_index * 0x27d4eb2du, false);
		r_shadow_rays += gx_local_shadow_rays;
	}
#endif
	if (cached) {
#ifdef REF_PT
	} else if (true) {
		// rt_ref_mode (reference path tracer): no volume or sky ambient at the hit; the path's next bounce carries it.
#endif
	} else if (frame.misc.w > 0.5) {
		light += ddgi_sample_irradiance(hit, hn, -p_dir).rgb * DDGI_VIEW_SCALE(ddgi);
	} else {
		light += sky_radiance(hn, frame.sky.z); // No volume: the sky's (blurred) light from above the hit.
	}
	// ddgi_emissive: the hit's own glow (the world cache's radiance already has it). rt_refl_emissive: reflections add it at
	// gain 1 (x exposure, pad0's bits) whatever ddgi_emissive is, cached hits too when the cache has none, so emitters
	// whose light reaches the GI as area lights (addon emissive_area_lights) still show in mirrors (ue-parity emis_area2)
	const bool refl_emit = (params.rough_skip & RT_REFL_EMISSIVE) != 0u;
	if (!cached) {
		radiance = rec.albedo * light;
	}
	// View-only emitters: diffuse GI (and so the world cache) leaves them out; the reflection trace adds them, cached hits
	// too, scaled by the share of the highlight the reflection carries at this pixel's roughness.
	const bool view_only = (rec.flags & 2u) != 0u;
#ifdef REF_PT
	// rt_ref_mode: every emitter (view-only ones too) adds its emission x the camera's exposure (pad0's bits), whatever
	// ddgi_emissive / rt_refl_emissive are: in Cycles every emissive surface lights the scene.
	const bool add = true;
	if ((rec.emission_rg | rec.emission_b) != 0u) {
		const float gain = uintBitsToFloat(params.pad0);
#else
	// em_hit: the cells hold reflected light only, so a cached hit adds its emission as a shaded one does.
	const bool cache_glows = cached && (ddgi.wc_a.x & WC_FLAG_EM_HIT) == 0u;
	const bool add = view_only ? (params.rough_skip & RT_REFL_VIEW) != 0u : (cache_glows ? (refl_emit && ddgi.extra.y <= 0.0) : (refl_emit || ddgi.extra.y > 0.0));
	if (add && (rec.emission_rg | rec.emission_b) != 0u) {
		const float gain = view_only ? uintBitsToFloat(params.pad0) * (1.0 - smoothstep(REALISM_EMITTER_SPEC_LO, REALISM_EMITTER_SPEC_HI, p_rough)) : (refl_emit ? uintBitsToFloat(params.pad0) : ddgi.extra.y / max(ddgi.local.w, 1e-20));
#endif
		radiance += REALISM_HIT_EMISSION(rec, p_prim) * gain;
	}
	const uint dbg = (params.rough_skip & RT_REFL_DEBUG) >> 16u;
	if (dbg == 1u) { // R: record flag 2 (view-only), G: emission in the record, B: glow added
		radiance = vec3(view_only ? 1.0 : 0.0, (rec.emission_rg | rec.emission_b) != 0u ? 1.0 : 0.0, add ? 1.0 : 0.0);
	} else if (dbg == 2u) { // R: nr.w x 4 (0.08 -> 0.32), G: gain > 0 (gain x 0.5 clamped), B: a cached (world cache) hit
		const float g2 = view_only ? uintBitsToFloat(params.pad0) * (1.0 - smoothstep(REALISM_EMITTER_SPEC_LO, REALISM_EMITTER_SPEC_HI, p_rough)) : 0.0;
		radiance = vec3(p_rough * 4.0, clamp(g2 * 0.5, 0.0, 1.0), cached ? 1.0 : 0.0);
	}
	r_cached = cached;
	return radiance;
}
