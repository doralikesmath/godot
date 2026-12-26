// Realism fork: candidate light samples on the emitter table (realism_em_inc.glsl), shared by the RT reflections and the
// GI passes. The including shader defines EM_RAND(seed) (a uniform float in [0, 1) from an inout uint state) first.

// One candidate for resampled importance sampling (alias table, a uniform point on the triangle; emitters shine from
// both sides): direction, solid-angle pdf, the triangle's mean emission luminance (sel.z x the table's total weight,
// header p0.x), the record and table index, the point, primitive and barycentrics. The texel is read for the kept
// candidate only (by the caller).
bool em_cand(vec3 x, inout uint seed, out vec3 l, out float pdf_sa, out float lmean, out uvec2 s_inst, out vec3 s_pos, out uint s_prim, out vec2 s_bary) {
	l = vec3(0.0, 0.0, 1.0);
	pdf_sa = 0.0;
	lmean = 0.0;
	s_inst = uvec2(0xFFFFFFFFu);
	s_pos = x;
	s_prim = 0u;
	s_bary = vec2(0.0);
	uint cnt = em_count();
	if (cnt == 0u) {
		return false;
	}
	uint i = 0u;
	EmTri t;
#ifdef LG_ON
	// lg_mode: with probability lg_cur_alpha the bound cell's list (cluster by its CDF, triangle by power inside it).
	uint li = 0u;
	if (lg_cur_alpha > 0.0 && EM_RAND(seed) < lg_cur_alpha) {
		const float u0 = EM_RAND(seed);
		li = lg_pick(u0, EM_RAND(seed));
	}
	if (lg_grid.data[0] > 0u && (lg_grid.data[7] & 31u) == 0u) { // light picks (header 12) and those from a list (11), one frame in 32
		atomicAdd(lg_grid.data[12], 1u);
		atomicAdd(lg_grid.data[11], li != 0u ? 1u : 0u);
	}
	if (li != 0u) {
		i = li - 1u;
		t = em_tris.data[li];
	} else
#endif
	{
		i = min(uint(EM_RAND(seed) * float(cnt)), cnt - 1u);
		t = em_tris.data[1u + i];
		if (EM_RAND(seed) >= t.sel.x) {
			i = min(floatBitsToUint(t.sel.y), cnt - 1u);
			t = em_tris.data[1u + i];
		}
	}
	float r1 = sqrt(EM_RAND(seed));
	float r2 = EM_RAND(seed);
	s_bary = vec2(r1 * (1.0 - r2), r1 * r2);
	s_pos = t.p0.xyz + t.e1.xyz * s_bary.x + t.e2.xyz * s_bary.y;
	vec3 d = s_pos - x;
	float d2 = dot(d, d);
	vec3 nl = cross(t.e1.xyz, t.e2.xyz);
	float nlen = length(nl);
	if (d2 < 1e-8 || nlen < 1e-12 || t.sel.z <= 0.0) {
		return false;
	}
	l = d * inversesqrt(d2);
	float cl = abs(dot(nl / nlen, l));
	if (cl < 1e-4) {
		return false;
	}
#ifdef LG_ON
	pdf_sa = lg_mix_area_pdf(1u + i, t.sel.z) * d2 / cl;
#else
	pdf_sa = t.sel.z * d2 / cl;
#endif
	lmean = t.sel.z * em_tris.data[0].p0.x;
	s_inst = uvec2(floatBitsToUint(t.p0.w), 1u + i);
	s_prim = floatBitsToUint(t.e1.w);
	return true;
}
