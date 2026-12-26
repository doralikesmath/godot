// Realism fork: the light grid (lg_mode, default 0): per world cell a list of up to LG_K emitter clusters with a stored
// CDF, used as one half of a defensive mixture with the emitter table's power sampling (realism_em_sample_inc.glsl):
//   p(y) = alpha p_cell(y) + (1 - alpha) p_pow(y), alpha = lg_alpha (default .5) where the cell has a list, else 0,
// so every emitter keeps a non-zero pdf and the estimate stays unbiased whatever the list holds. A cell is found by a
// hash of its quantised position (size max(LG_S0, LG_DK x camera distance), powers of 2 above LG_S0; offset half a cell
// along the normal) and the normal's dominant axis and sign. A lookup that finds no slot inserts the cell and queues it;
// its list is written by the refresh dispatch (lg_refresh) between frames, so within one dispatch every lookup of a cell
// sees the same list (sampling and the MIS partner agree). A cell that finds neither its key nor a free slot within
// LG_PROBE steps counts as absent (alpha 0).
//
// The including shader defines LG_CLUSTERS_BINDING, LG_TRI_BINDING, LG_GRID_BINDING (set 1) and LG_CAMERA (the camera
// position, vec3) before including this file, before realism_em_inc.glsl (whose em_pdf uses the mixture).
//
// lg_clusters: [0].a = (count bits, 0, 0, 0); cluster c (1-based): a = (aabb min, first table index (1-based, bits)),
// b = (aabb max, triangle count (bits)), c = (selection probability of the cluster, 0, 0, 0).
// lg_tri[i] (table index i, 1-based; [0] unused): (cluster (1-based), cumulative probability within the cluster, float bits).
// lg_grid: header LG_HDR uints (0: slots, 1: unused, 2: absent lookups, 3: queue capacity C, 4: inserted ever, 8 / 9:
// lookups / lookups that found a list (one frame in 32), 10: lg_alpha (float bits, written with the frame), 11 / 12: light
// picks from a list / all light picks (one frame in 32), 13: eviction age in frames (0 = never), 14: evicted ever,
// 15: extra levels for vertices past the first surface (coarser cells there), 5 / 6:
// queue lengths of the two halves, 7: the frame number F written by the CPU before the frame's dispatches), then two
// refresh queues of C uints (the trace of frame F appends to half F & 1; the refresh of frame F reads half (F - 1) & 1
// and zeroes half F & 1's length, which no other thread touches in that dispatch), then the slots, LG_SLOT uints each:
//   0 key (0 = empty), 1 entry count (written by the refresh only), 2 last frame used, 3 level | axis << 8 | sign << 10,
//   4-6 cell centre (float bits), 7 normal axis sign as float bits (unused), 8.. LG_K x (cluster, cdf float bits).

#define LG_K 32u
#define LG_SLOT (8u + 2u * LG_K)
#define LG_HDR 16u
#define LG_PROBE 16u
#define LG_S0 0.25
#define LG_DK 0.02

struct LgCluster {
	vec4 a;
	vec4 b;
	vec4 c;
};
layout(set = 1, binding = LG_CLUSTERS_BINDING, std430) restrict readonly buffer LgClusters {
	LgCluster data[];
}
lg_clusters;
layout(set = 1, binding = LG_TRI_BINDING, std430) restrict readonly buffer LgTri {
	uvec2 data[];
}
lg_tri;
layout(set = 1, binding = LG_GRID_BINDING, std430) coherent buffer LgGrid {
	uint data[];
}
lg_grid;

// The vertex's list for this dispatch: the slot (0xFFFFFFFF = none) and the mixture weight of the cell strategy.
uint lg_cur_slot = 0xFFFFFFFFu;
float lg_cur_alpha = 0.0;

uint lg_hash(uvec4 v) {
	uint h = 2166136261u;
	for (int i = 0; i < 4; i++) {
		h = (h ^ v[i]) * 16777619u;
		h ^= h >> 15u;
		h *= 0x2c1b3c6du;
		h ^= h >> 12u;
	}
	return h;
}

uint lg_slot_base(uint p_slot) {
	return LG_HDR + 2u * lg_grid.data[3] + p_slot * LG_SLOT;
}

// Binds the cell of vertex x (normal n) for the following em_cand / em_pdf calls; inserts and queues it when new.
void lg_bind(vec3 x, vec3 n, bool p_deep) { // p_deep: a vertex past the first surface (header 15 extra levels)
	const uint p_frame = lg_grid.data[7];
	lg_cur_slot = 0xFFFFFFFFu;
	lg_cur_alpha = 0.0;
	const uint slots = lg_grid.data[0];
	if (slots == 0u || floatBitsToUint(lg_clusters.data[0].a.x) == 0u) {
		return;
	}
	const float s_want = max(LG_S0, LG_DK * distance(x, LG_CAMERA));
	const uint level = min(uint(ceil(log2(s_want / LG_S0) - 1e-4)) + (p_deep ? min(lg_grid.data[15], 8u) : 0u), 15u);
	const float s = LG_S0 * exp2(float(level));
	const vec3 an = abs(n);
	const uint axis = an.x >= an.y && an.x >= an.z ? 0u : (an.y >= an.z ? 1u : 2u);
	const uint sgn = n[axis] >= 0.0 ? 1u : 0u;
	const ivec3 q = ivec3(floor((x + n * (0.5 * s)) / s));
	const uint meta = level | (axis << 8u) | (sgn << 10u);
	const uvec4 kv = uvec4(uint(q.x), uint(q.y), uint(q.z), meta);
	uint key = lg_hash(kv ^ uvec4(0x9e3779b9u, 0x7f4a7c15u, 0x94d049bbu, 0x6a09e667u));
	key = key == 0u ? 1u : key;
	const uint h0 = lg_hash(kv) % slots;
	const bool counting = (p_frame & 31u) == 0u; // the hit rate (lg_lookups / lg_found), sampled on one frame in 32
	for (uint i = 0u; i < LG_PROBE; i++) {
		const uint sl = (h0 + i) % slots;
		const uint b = lg_slot_base(sl);
		uint k = lg_grid.data[b];
		if (k == 0u) {
			k = atomicCompSwap(lg_grid.data[b], 0u, key);
			if (k == 0u) { // inserted: describe the cell, queue its refresh (its list stays empty this frame)
				lg_grid.data[b + 3u] = meta;
				vec3 c = (vec3(q) + 0.5) * s;
				lg_grid.data[b + 4u] = floatBitsToUint(c.x);
				lg_grid.data[b + 5u] = floatBitsToUint(c.y);
				lg_grid.data[b + 6u] = floatBitsToUint(c.z);
				lg_grid.data[b + 2u] = p_frame;
				atomicAdd(lg_grid.data[4], 1u);
				if (counting) {
					atomicAdd(lg_grid.data[8], 1u);
				}
				const uint half_ = lg_grid.data[7] & 1u;
				const uint qi = atomicAdd(lg_grid.data[5u + half_], 1u);
				if (qi < lg_grid.data[3]) {
					lg_grid.data[LG_HDR + half_ * lg_grid.data[3] + qi] = sl;
				}
				return;
			}
		}
		if (k == key) {
			lg_grid.data[b + 2u] = p_frame;
			if (lg_grid.data[b + 1u] > 0u) {
				lg_cur_slot = sl;
				lg_cur_alpha = uintBitsToFloat(lg_grid.data[10]); // lg_alpha (header 10)
			}
			if (counting) {
				atomicAdd(lg_grid.data[8], 1u);
				atomicAdd(lg_grid.data[9], lg_cur_slot != 0xFFFFFFFFu ? 1u : 0u);
			}
			return;
		}
	}
	atomicAdd(lg_grid.data[2], 1u);
	if (counting) {
		atomicAdd(lg_grid.data[8], 1u);
	}
}

// The cell strategy's probability of cluster p_c (1-based) in the bound list; 0 when not listed.
float lg_pc(uint p_c) {
	if (lg_cur_slot == 0xFFFFFFFFu) {
		return 0.0;
	}
	const uint b = lg_slot_base(lg_cur_slot) + 8u;
	const uint cnt = min(lg_grid.data[b - 7u], LG_K);
	float prev = 0.0;
	for (uint k = 0u; k < cnt; k++) {
		const float cdf = uintBitsToFloat(lg_grid.data[b + 2u * k + 1u]);
		if (lg_grid.data[b + 2u * k] == p_c) {
			return cdf - prev;
		}
		prev = cdf;
	}
	return 0.0;
}

// The mixture's area density of table triangle i (1-based; a coincident copy carries its original's values) given the
// power strategy's density p_pow (sel.z).
float lg_mix_area_pdf(uint i, float p_pow) {
	if (lg_cur_alpha <= 0.0) {
		return p_pow;
	}
	const uvec2 t = lg_tri.data[i];
	const float wc = lg_clusters.data[t.x].c.x;
	const float pcell = wc > 0.0 ? lg_pc(t.x) * p_pow / wc : 0.0;
	return lg_cur_alpha * pcell + (1.0 - lg_cur_alpha) * p_pow;
}

// The cell strategy's pick: a table index (1-based, never a copy), or 0 when the bound cell has no list.
uint lg_pick(float u0, float u1) {
	if (lg_cur_slot == 0xFFFFFFFFu) {
		return 0u;
	}
	const uint b = lg_slot_base(lg_cur_slot) + 8u;
	const uint cnt = min(lg_grid.data[b - 7u], LG_K);
	uint k = 0u;
	while (k + 1u < cnt && uintBitsToFloat(lg_grid.data[b + 2u * k + 1u]) <= u0) {
		k++;
	}
	const uint c = lg_grid.data[b + 2u * k];
	const LgCluster cl = lg_clusters.data[c];
	uint lo = floatBitsToUint(cl.a.w);
	uint hi = lo + floatBitsToUint(cl.b.w) - 1u;
	while (lo < hi) { // the first triangle whose cumulative probability exceeds u1
		const uint mid = (lo + hi) >> 1u;
		if (uintBitsToFloat(lg_tri.data[mid].y) <= u1) {
			lo = mid + 1u;
		} else {
			hi = mid;
		}
	}
	return lo;
}

#ifdef LG_REFRESH
// One queued cell per thread: the LG_K clusters of largest bound power x G (unshadowed, from the cell centre and its
// axis normal to the cluster's box), written with their CDF.
void lg_refresh() {
	const uint qi = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * 256u;
	const uint fr = lg_grid.data[7];
	const uint cap = lg_grid.data[3];
	if (qi == 0u) {
		lg_grid.data[5u + (fr & 1u)] = 0u; // this frame's queue (appended by this frame's trace, after this dispatch)
	}
	// Eviction (one thread per slot, no lookups run in this dispatch): a cell unused for more than lg_evict_age frames
	// frees its slot. Probe chains are not repaired: a key further along may be inserted again ahead of its old slot,
	// which then ages out in turn (two slots of one key are harmless; lookups use the first).
	const uint age = lg_grid.data[13];
	if (age > 0u && qi < lg_grid.data[0]) {
		const uint eb = lg_slot_base(qi);
		if (lg_grid.data[eb] != 0u && fr - lg_grid.data[eb + 2u] > age) {
			lg_grid.data[eb + 1u] = 0u; // the count first, so a new cell in this slot never sees the old list
			lg_grid.data[eb] = 0u;
			atomicAdd(lg_grid.data[14], 1u);
		}
	}
	const uint rh = (fr + 1u) & 1u; // last frame's half
	if (qi >= min(lg_grid.data[5u + rh], cap)) {
		return;
	}
	const uint sl = lg_grid.data[LG_HDR + rh * cap + qi];
	const uint b = lg_slot_base(sl);
	const uint meta = lg_grid.data[b + 3u];
	const float s = LG_S0 * exp2(float(meta & 0xFFu));
	const uint axis = (meta >> 8u) & 3u;
	vec3 n = vec3(0.0);
	n[axis] = ((meta >> 10u) & 1u) != 0u ? 1.0 : -1.0;
	const vec3 c = vec3(uintBitsToFloat(lg_grid.data[b + 4u]), uintBitsToFloat(lg_grid.data[b + 5u]), uintBitsToFloat(lg_grid.data[b + 6u]));
	const vec3 x = c - n * (0.5 * s); // the face the cell's vertices lie near
	float w[LG_K];
	uint id[LG_K];
	uint cnt = 0u;
	const uint nc = floatBitsToUint(lg_clusters.data[0].a.x);
	for (uint ci = 1u; ci <= nc; ci++) {
		const LgCluster cl = lg_clusters.data[ci];
		const vec3 bmin = cl.a.xyz, bmax = cl.b.xyz;
		// receiver side: some corner of the box (grown by half a cell) in front of the plane through x
		bool front = false;
		for (uint k = 0u; k < 8u; k++) {
			vec3 p = vec3((k & 1u) != 0u ? bmax.x : bmin.x, (k & 2u) != 0u ? bmax.y : bmin.y, (k & 4u) != 0u ? bmax.z : bmin.z);
			front = front || dot(p - x, n) > -0.5 * s;
		}
		if (!front) {
			continue;
		}
		const vec3 dv = max(max(bmin - x, x - bmax), vec3(0.0));
		const float d2 = max(dot(dv, dv), 0.25 * s * s);
		const float wi = cl.c.x / d2;
		if (wi <= 0.0) {
			continue;
		}
		if (cnt < LG_K) {
			w[cnt] = wi;
			id[cnt] = ci;
			cnt++;
		} else {
			uint mk = 0u;
			for (uint k = 1u; k < LG_K; k++) {
				mk = w[k] < w[mk] ? k : mk;
			}
			if (wi > w[mk]) {
				w[mk] = wi;
				id[mk] = ci;
			}
		}
	}
	float tot = 0.0;
	for (uint k = 0u; k < cnt; k++) {
		tot += w[k];
	}
	float acc = 0.0;
	for (uint k = 0u; k < cnt; k++) {
		acc += w[k];
		lg_grid.data[b + 8u + 2u * k] = id[k];
		lg_grid.data[b + 9u + 2u * k] = floatBitsToUint(k + 1u == cnt ? 1.0 : acc / tot);
	}
	lg_grid.data[b + 1u] = tot > 0.0 ? cnt : 0u;
}
#endif
