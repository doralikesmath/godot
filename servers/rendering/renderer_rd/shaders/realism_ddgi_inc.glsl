// Realism fork: DDGI irradiance-volume sampling (Majercik et al. 2019, "Dynamic Diffuse Global
// Illumination with Ray-Traced Irradiance Fields"; RTXGI's probe weighting). Shared by the RT GI trace
// (multi-bounce) and the Forward+ scene shader.
//
// The including shader declares, before this file (the sampling part only when DDGI_SAMPLER is defined):
//   DDGIParamsData `ddgi` (macro or variable), texture2D ddgi_irradiance_atlas, texture2D ddgi_distance_atlas,
//   the probe data (DDGI_PROBE_DATA(texel) -> vec4: xyz relocation offset, w state, 1 = active),
//   DDGI_SAMPLER (a linear clamp sampler), and oct_inc.glsl (vec3_to_oct, oct_to_vec3).
//
// Units: an irradiance texel is the cosine-weighted mean incoming radiance (E / pi), i.e. exactly what
// Godot's ambient_light holds (ambient_light * albedo = diffuse outgoing radiance).

ivec3 ddgi_probe_coords(int p_index) {
	int nx = ddgi.grid_counts.x;
	int ny = ddgi.grid_counts.y;
	return ivec3(p_index % nx, (p_index / nx) % ny, p_index / (nx * ny));
}

int ddgi_probe_index(ivec3 p_coords) {
	return p_coords.x + ddgi.grid_counts.x * (p_coords.y + ddgi.grid_counts.y * p_coords.z);
}

ivec2 ddgi_probe_texel(int p_index) {
	return ivec2(p_index % ddgi.atlas.x, p_index / ddgi.atlas.x);
}

vec3 ddgi_probe_grid_position(ivec3 p_coords) {
	return ddgi.grid_origin.xyz + vec3(p_coords) * ddgi.grid_spacing.xyz;
}

// Atlas UV of direction p_dir in probe p_index's tile (interior texels + 1 texel octahedral border).
vec2 ddgi_atlas_uv(int p_index, vec3 p_dir, int p_interior, vec2 p_inv_size) {
	vec2 tile = vec2(ddgi_probe_texel(p_index) * (p_interior + 2));
	return (tile + 1.0 + vec3_to_oct(p_dir) * float(p_interior)) * p_inv_size;
}

#ifdef DDGI_SAMPLER
// Returns rgb = irradiance (E / pi), a = coverage (1 inside the volume, fading to 0 one cell outside).
vec4 ddgi_sample_irradiance(vec3 p_world_pos, vec3 p_normal, vec3 p_to_viewer) {
	vec3 spacing = ddgi.grid_spacing.xyz;
	vec3 biased = p_world_pos + p_normal * ddgi.bias.x + p_to_viewer * ddgi.bias.y;

	vec3 grid_max = ddgi.grid_origin.xyz + vec3(ddgi.grid_counts.xyz - 1) * spacing;
	vec3 outside = max(max(ddgi.grid_origin.xyz - p_world_pos, p_world_pos - grid_max), vec3(0.0)) / spacing;
	float coverage = 1.0 - clamp(max(outside.x, max(outside.y, outside.z)), 0.0, 1.0);
	if (coverage <= 0.0) {
		return vec4(0.0);
	}

	ivec3 base = clamp(ivec3(floor((biased - ddgi.grid_origin.xyz) / spacing)), ivec3(0), ddgi.grid_counts.xyz - 1);
	vec3 alpha = clamp((biased - ddgi_probe_grid_position(base)) / spacing, vec3(0.0), vec3(1.0));

	vec3 sum = vec3(0.0);
	float wsum = 0.0;
	float vsum = 0.0; // trilinear-weighted Chebyshev visibility of the active probes (ddgi_min_visibility)
	for (int i = 0; i < 8; i++) {
		ivec3 offs = ivec3(i, i >> 1, i >> 2) & ivec3(1);
		ivec3 coords = clamp(base + offs, ivec3(0), ddgi.grid_counts.xyz - 1);
		int index = ddgi_probe_index(coords);
		vec4 pdata = DDGI_PROBE_DATA(ddgi_probe_texel(index));
		if (pdata.w < 0.5) {
			continue; // Inactive (inside geometry).
		}
		vec3 probe_pos = ddgi_probe_grid_position(coords) + pdata.xyz;

		vec3 tri = max(vec3(0.001), mix(1.0 - alpha, alpha, vec3(offs)));
		float w_tri = tri.x * tri.y * tri.z;

		// Smooth backface test: probes behind the surface fade out (wrap shading).
		vec3 to_probe = normalize(probe_pos - p_world_pos);
		float wrap = (dot(to_probe, p_normal) + 1.0) * 0.5;
		float w = wrap * wrap + 0.2;
		// Probes behind the surface's own plane (ddgi_behind_weight < 1, in grid_origin.w): the wrap term above still
		// gives them 20 % weight, and at a wall-ceiling corner that is a probe on the far side of the slab, lit by
		// the sun on the roof or outside wall: the light leak. Fade them to the factor over a quarter cell behind the
		// plane. The weights are renormalised, so a point whose probes are all behind keeps their mean.
		// With ddgi_behind_outdoor (bits 8-15 of misc.w), only outdoor probes (state 2: they see the sky) are faded.
		float plane_d = dot(probe_pos - p_world_pos, p_normal);
		if (((ddgi.misc.w >> 8u) & 0xFFu) == 0u || pdata.w > 1.5) {
			w *= mix(1.0, ddgi.grid_origin.w, clamp(-plane_d / (0.25 * ddgi.grid_spacing.w), 0.0, 1.0));
		}

		// Chebyshev visibility from the probe's mean / mean^2 depth toward the biased point.
		vec3 probe_to_point = biased - probe_pos;
		float dist = length(probe_to_point);
		vec3 dir = probe_to_point / max(dist, 1e-5);
		vec2 m = textureLod(sampler2D(ddgi_distance_atlas, DDGI_SAMPLER), ddgi_atlas_uv(index, dir, ddgi.atlas.z, ddgi.atlas_inv_size.zw), 0.0).rg;
		float cheb = 1.0;
		if (dist > m.x) {
			float variance = abs(m.x * m.x - m.y);
			float d = dist - m.x;
			cheb = variance / (variance + d * d);
			cheb = max(cheb * cheb * cheb, 0.0);
		}
		vsum += w_tri * cheb;
		w *= max(0.05, cheb);
		w = max(0.000001, w);
		const float crush = 0.2;
		if (w < crush) {
			w *= w * w / (crush * crush);
		}
		w *= w_tri;

		vec3 irr = textureLod(sampler2D(ddgi_irradiance_atlas, DDGI_SAMPLER), ddgi_atlas_uv(index, p_normal, ddgi.atlas.y, ddgi.atlas_inv_size.xy), 0.0).rgb;
		sum += irr * w;
		wsum += w;
	}
	if (wsum <= 0.0) {
		return vec4(0.0);
	}
	// ddgi_min_visibility (bits 24-31 of misc.w, 0 = off): the weights are renormalised, so a point that no probe sees
	// (a gap behind a bath or a cupboard, every nearby probe inside the object or beyond a thin wall) takes the mean of
	// occluded probes at full strength: the outdoor ones leak sky light into the gap, and world-cache rays carry it onto
	// the wall beside it. Below the threshold of summed visibility the result fades to black, as an occluded gap is.
	uint min_vis = (ddgi.misc.w >> 24u) & 0xFFu;
	float fade = min_vis == 0u ? 1.0 : clamp(vsum / (float(min_vis) / 255.0), 0.0, 1.0);
	return vec4(sum / wsum * fade, coverage);
}
#endif // DDGI_SAMPLER
