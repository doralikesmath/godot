// Realism fork: the emitter table (realism_gi.h EmTri; RealismGI::_build_emitters / _upload_emitters), shared by the RT
// reflections' reference / rt_spec passes (realism_rt_reflections.glsl, REF_PT) and the GI passes (realism_gi.glsl,
// GI_RT: em_tex, em_nee). data[0].p0.w = the count (uint bits), p0.x = the total weight; triangles 1..count.
// p0.w = record, e1.w = primitive, e2.w = a coincident earlier copy (0-based; 0xFFFFFFFF = none),
// sel = (alias keep probability, alias index (bits, 0-based), selection probability / area, area).
// The including shader defines, before including this file: EM_TRIS_BINDING (set 1), EM_LIGHT_BASE(inst) (the
// record's first triangle in the table + 1, i.e. its index after the header; 0xFFFFFFFF = none) and declares ddgi
// (DDGIParamsData) and the GIRecord struct.
struct EmTri {
	vec4 p0;
	vec4 e1;
	vec4 e2;
	vec4 sel;
};
layout(set = 1, binding = EM_TRIS_BINDING, std430) restrict readonly buffer EmTris {
	EmTri data[];
}
em_tris;

#define EM_K 4u

uint em_count() {
	return floatBitsToUint(em_tris.data[0].p0.w);
}

// The table index (1..count) of triangle p_prim of a record whose first index is p_lb (EM_LIGHT_BASE); 0 = not listed
// (no base, an empty table, or out of range: a table being rebuilt or full).
uint em_index(uint p_lb, uint p_prim) {
	uint cnt = em_count();
	if (p_lb == 0xFFFFFFFFu || p_lb == 0u || cnt == 0u || p_lb + p_prim > cnt) {
		return 0u;
	}
	return p_lb + p_prim;
}

// em_tex: a hit's emission scale, the triangle's own mean luminance (16 texture points, RealismGI::_build_emitters) over
// the record's (the material colour x energy x the whole texture's mean). 1 when em_tex is off or the triangle is not in
// the table. The record carries its first table index in flags bits 8-31 (0 = none).
float em_tex_scale(GIRecord p_rec, uint p_prim) {
	if ((ddgi.wc_a.x & WC_FLAG_EM_TEX) == 0u) {
		return 1.0;
	}
	uint i = em_index(p_rec.flags >> 8u, p_prim);
	float lr = dot(vec3(unpackHalf2x16(p_rec.emission_rg), unpackHalf2x16(p_rec.emission_b).x), vec3(0.2126, 0.7152, 0.0722));
	if (i == 0u || lr <= 0.0) {
		return 1.0;
	}
	return em_tris.data[i].sel.z * em_tris.data[0].p0.x / lr;
}

// Whether a ray's closest hit (instance p_inst, primitive p_prim) is the sampled triangle s_inst.y (a table index, never
// a coincident copy) or a coincident copy of it.
bool em_hit_is(uint p_inst, uint p_prim, uvec2 s_inst) {
	if (p_inst != s_inst.x) {
		return false;
	}
	uint hi = em_index(EM_LIGHT_BASE(p_inst), p_prim);
	if (hi == 0u) {
		return false;
	}
	uint dup = floatBitsToUint(em_tris.data[hi].e2.w);
	return (dup == 0xFFFFFFFFu ? hi : 1u + dup) == s_inst.y;
}

// The light-sampling pdf (solid angle) of a ray from x_prev that hit (inst, prim) at hitp; 0 when not in the table.
float em_pdf(uint inst, uint prim, vec3 x_prev, vec3 hitp) { // x_prev: the previous vertex itself (not the offset ray origin)
	vec3 dd = hitp - x_prev;
	float t = length(dd);
	vec3 dir = dd / max(t, 1e-8);
	uint i = em_index(EM_LIGHT_BASE(inst), prim);
	if (i == 0u) {
		return 0.0;
	}
	EmTri e = em_tris.data[i];
	vec3 nl = cross(e.e1.xyz, e.e2.xyz);
	float nlen = length(nl);
	float cl = nlen > 1e-12 ? abs(dot(nl / nlen, dir)) : 0.0;
#ifdef LG_ON
	return cl > 1e-4 ? lg_mix_area_pdf(i, e.sel.z) * t * t / cl : 0.0; // lg_mode: the light grid's mixture (realism_lg_inc.glsl)
#else
	return cl > 1e-4 ? e.sel.z * t * t / cl : 0.0;
#endif
}

float em_mis(float a, float b) { // power heuristic, a = this strategy's pdf (x its sample count), b = the other's
	float a2 = a * a;
	return a2 / max(a2 + b * b, 1e-30);
}

// Resampled importance sampling with MIS inside the resampling weights (Talbot 2005; Bitterli et al. 2020): a candidate
// from either strategy gets p_hat / (m_light x pdf_light + n_bsdf x pdf_bsdf), both pdfs in solid angle at its direction,
// so for any direction the two strategies' weights sum to one. The kept sample's contribution is f x Le / p_hat x the
// sum of the weights.
float em_ris_w(float p_hat, float p_m_light, float p_pdf_light, float p_n_bsdf, float p_pdf_bsdf) {
	float d = p_m_light * p_pdf_light + p_n_bsdf * p_pdf_bsdf;
	return d > 0.0 ? p_hat / d : 0.0;
}
