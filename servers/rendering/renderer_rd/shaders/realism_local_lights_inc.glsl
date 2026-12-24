// Realism fork: local-light shading at an RT hit (ddgi_local_lights), moved from realism_gi.glsl unchanged; shared with the
// RT gather's shaded hits (realism_rt_reflections.glsl, M0 gx H0).
// The including shader declares first: realism_local_light_data_inc.glsl's GILocalLight and a buffer `local_lights` of
// them, `ddgi` (DDGIParamsData), tlas, gi_records, tri_normals, masked_hit_blocks, OPAQUE_INSTANCE_ID, NO_NORMALS,
// RECORD_FLAG_TWO_SIDED, M_PI, oct_to_vec3, realism_ies_factor (realism_ies_inc.glsl), and the macros
// REALISM_LOCAL_MODE (bits 0-3: 1 unshadowed, 2 shadow rays; bits 4-7: shadow rays per hit) and REALISM_LOCAL_COUNT (lights in
// the buffer). Optional: REALISM_LOCAL_SHADOW_COUNTER, a uint variable incremented per shadow ray.

// Lambert irradiance factor of local light p_i at p_pos / p_n, unshadowed (the clustered renderer's falloffs: omni
// window x distance^-attenuation, spot cone rim; area lights as a point at their centre with the emitter's cosine,
// the distance kept above half the rectangle's size). (Clamping omni / spot distances to light_size, a sphere light,
// cost the test room night 0.140 -> 0.166 and left the house unchanged: not done.)
vec3 local_light_unshadowed_at(GILocalLight l, vec3 p_pos, vec3 p_n);

// ddgi_area_segments = 1: an area light is summed as up to 8 points along its long side (each with its share of the
// light and the distance floor of its own piece) instead of one point at its centre. One point puts a long strip's
// light at its middle: a hotspot there and too little near its ends (ue-parity emis_area2).
vec3 local_light_unshadowed(uint p_i, vec3 p_pos, vec3 p_n) {
	GILocalLight l = local_lights.data[p_i];
	if ((ddgi.misc.w & DDGI_FLAG_AREA_SEGMENTS) == 0u || (l.flags & 3u) != 2u) {
		return local_light_unshadowed_at(l, p_pos, p_n);
	}
	float la = length(l.area_a);
	float lb = length(l.area_b);
	vec3 axis = la >= lb ? l.area_a : l.area_b;
	float ratio = max(la, lb) / max(min(la, lb), 1e-4);
	uint n = uint(clamp(ceil(ratio), 1.0, 8.0));
	if (n <= 1u) {
		return local_light_unshadowed_at(l, p_pos, p_n);
	}
	vec3 centre = l.position;
	l.color /= float(n);
	if (la >= lb) {
		l.area_a /= float(n);
	} else {
		l.area_b /= float(n);
	}
	vec3 sum = vec3(0.0);
	for (uint k = 0u; k < n; k++) {
		l.position = centre + axis * ((float(k) + 0.5) / float(n) - 0.5);
		sum += local_light_unshadowed_at(l, p_pos, p_n);
	}
	return sum;
}

vec3 local_light_unshadowed_at(GILocalLight l, vec3 p_pos, vec3 p_n) {
	vec3 rel = l.position - p_pos;
	float d = length(rel);
	if (d * l.inv_range >= 1.0 || d < 1e-4) {
		return vec3(0.0);
	}
	vec3 L = rel / d;
	float ndl = dot(p_n, L);
	if (ndl <= 0.0) {
		return vec3(0.0);
	}
	uint type = l.flags & 3u;
	float emit = 1.0;
	float dd = d;
	if (type == 2u) {
		emit = dot(-L, l.direction);
		if (emit <= 0.0) {
			return vec3(0.0);
		}
		dd = max(d, 0.5 * sqrt(length(l.area_a) * length(l.area_b)));
	}
	float nd = d * l.inv_range;
	nd *= nd;
	nd *= nd;
	nd = max(1.0 - nd, 0.0);
	float atten = nd * nd * pow(max(dd, 0.0001), -l.attenuation) * emit;
	if (type == 1u) {
		float scos = max(dot(-L, l.direction), l.cos_spot);
		float rim = max(0.0001, (1.0 - scos) / (1.0 - l.cos_spot));
		atten *= 1.0 - pow(rim, l.spot_exp);
	}
	if (l.ies.y != 0u) {
		atten *= realism_ies_factor(l.ies, -L); // ies_profiles
	}
	return l.color * (atten * ndl / M_PI);
}

float local_rand(inout uint p_state) {
	p_state = p_state * 747796405u + 2891336453u;
	uint w = ((p_state >> ((p_state >> 28u) + 4u)) ^ p_state) * 277803737u;
	return float((w >> 22u) ^ w) * (1.0 / 4294967296.0);
}

// A point on local light p_i for a shadow ray from p_pos: jittered over the light's sphere of radius light_size
// (omni / spot) or over its rectangle (area).
vec3 local_light_point(uint p_i, vec3 p_pos, inout uint p_rng) {
	GILocalLight l = local_lights.data[p_i];
	float u1 = local_rand(p_rng);
	float u2 = local_rand(p_rng);
	if ((l.flags & 3u) == 2u) {
		return l.position + l.area_a * (u1 - 0.5) + l.area_b * (u2 - 0.5);
	}
	if (l.size <= 0.0) {
		return l.position;
	}
	vec3 L = normalize(l.position - p_pos);
	vec3 t = normalize(abs(L.y) < 0.99 ? cross(L, vec3(0.0, 1.0, 0.0)) : cross(L, vec3(1.0, 0.0, 0.0)));
	vec3 b = cross(L, t);
	float r = sqrt(u1) * l.size;
	float phi = 2.0 * M_PI * u2;
	return l.position + (t * cos(phi) + b * sin(phi)) * r;
}

// rt_local_cull: true when the candidate triangle faces the ray's origin (Godot's winding, from the geometric normals
// the GI records keep): a shadow map drawn from the light back-face culls exactly those. Two-sided materials and
// triangles whose normals aren't read back yet never cull.
bool local_faces_origin(uint p_inst, uint p_prim, vec3 p_dir) {
	GIRecord rec = gi_records.data[p_inst];
	if (rec.tri_offset == NO_NORMALS || (rec.flags & RECORD_FLAG_TWO_SIDED) != 0u) {
		return false;
	}
	vec3 no = oct_to_vec3(unpackSnorm2x16(tri_normals.data[rec.tri_offset + p_prim]));
	return dot(vec3(dot(rec.nx, no), dot(rec.ny, no), dot(rec.nz, no)), p_dir) < 0.0;
}

float local_visibility(vec3 p_origin, vec3 p_target) {
	vec3 d = p_target - p_origin;
	float len = length(d);
	float tmax = len - max(ddgi.local.x, 0.01); // rt_local_near
	if (tmax <= 0.001) {
		return 1.0;
	}
	bool cull = ddgi.local.y > 0.5; // rt_local_cull: every candidate goes through the loop (no opaque fast path)
	rayQueryEXT rq;
	rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT | (cull ? gl_RayFlagsNoOpaqueEXT : 0u), 0x01, p_origin, 0.0005, d / len, tmax);
	for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		if (rayQueryGetIntersectionTypeEXT(rq, false) == gl_RayQueryCandidateIntersectionTriangleEXT) {
			uint rec_i = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, false);
			if ((rec_i == OPAQUE_INSTANCE_ID ||
						masked_hit_blocks(rec_i, uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), rayQueryGetIntersectionBarycentricsEXT(rq, false), rayQueryGetIntersectionFrontFaceEXT(rq, false))) &&
					!(cull && local_faces_origin(uint(rayQueryGetIntersectionInstanceIdEXT(rq, false)), uint(rayQueryGetIntersectionPrimitiveIndexEXT(rq, false)), d))) {
				rayQueryConfirmIntersectionEXT(rq);
			}
		}
	}
	return rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT ? 0.0 : 1.0;
}

// Local lights at a probe-ray hit (before the albedo). Mode 1: every light unshadowed. Mode 2: unshadowed lights
// summed; among the shadowed ones, N lights are picked with probability proportional to their unshadowed
// contribution w_i (reservoir sampling) and each traces one shadow ray: estimate = sum(w) x mean(visibility x
// c_j / w_j), unbiased, one ray per pick.
// p_skip_static: a lightmapped surface (ddgi_lightmap_hits): lights baked into the lightmap (flags bit 3) are left out.
vec3 local_lights_radiance(vec3 p_hit, vec3 p_n, uint p_seed, bool p_skip_static) {
	uint mode = REALISM_LOCAL_MODE & 15u;
	vec3 sum = vec3(0.0);
	vec3 origin = p_hit + p_n * ddgi.trace.z;
	uint picks = mode == 2u ? clamp((REALISM_LOCAL_MODE >> 4u) & 15u, 1u, 8u) : 0u;
	uint rng = p_seed;
	for (uint k = 0u; k < max(picks, 1u); k++) {
		float wsum = 0.0;
		uint chosen = 0xFFFFFFFFu;
		vec3 chosen_c = vec3(0.0);
		float chosen_w = 0.0;
		for (uint i = 0u; i < REALISM_LOCAL_COUNT; i++) {
			if (p_skip_static && (local_lights.data[i].flags & 8u) != 0u) {
				continue;
			}
			vec3 c = local_light_unshadowed(i, p_hit, p_n);
			float w = dot(abs(c), vec3(0.2126, 0.7152, 0.0722));
			if (w <= 0.0) {
				continue;
			}
			bool shadowed = picks > 0u && (local_lights.data[i].flags & 4u) != 0u && local_lights.data[i].shadow_opacity > 0.001;
			if (!shadowed) {
				if (k == 0u) {
					sum += c;
				}
				continue;
			}
			wsum += w;
			if (local_rand(rng) * wsum <= w) {
				chosen = i;
				chosen_c = c;
				chosen_w = w;
			}
		}
		if (chosen != 0xFFFFFFFFu) {
			float vis = local_visibility(origin, local_light_point(chosen, p_hit, rng));
#ifdef REALISM_LOCAL_SHADOW_COUNTER
			REALISM_LOCAL_SHADOW_COUNTER++;
#endif
			vis = mix(1.0, vis, local_lights.data[chosen].shadow_opacity);
			sum += chosen_c * (vis * wsum / (chosen_w * float(picks)));
		}
	}
	return sum;
}
