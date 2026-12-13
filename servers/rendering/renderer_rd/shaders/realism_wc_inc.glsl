// Realism fork: world radiance cache (wc_*; the Lumen World Cache / SHaRC idea). A GPU hash grid of small cells on
// surfaces, shared by the GI probe trace, the RT reflections and the screen's near-field pass:
//   key      the cell of a surface point offset half a cell along its normal (a surface never sits on a cell boundary),
//            cell size wc_c.x x 2^LOD with LOD = floor(log2(distance to the camera / wc_c.y)), plus the normal's dominant
//            axis and sign (6 bins: the two faces of a wall are different cells, so the cache can't leak through it);
//            a 32-bit fingerprint (never 0) is stored, the bucket of WC_BUCKET slots comes from a second hash;
//   lookup   scans the bucket (no early stop, so evicting a slot never breaks another key's chain);
//   insert   claims the bucket's first empty slot with a compare-and-swap (a lost race returns the winner's slot when it
//            holds the same key);
//   payload  WCCell: a recent surface point of the cell (its anchor, refreshed by the consumers: the cell's light is
//            box-filtered over its area), outgoing radiance L_o and indirect irradiance E_ind / pi, in the GI volume's
//            units, each with a sample count; the update pass (realism_gi.glsl MODE_WC_*) relights cells incrementally.
// The including shader defines `ddgi` (DDGIParamsData, realism_ddgi_data_inc.glsl) and WC_SET / WC_BINDING_KEYS / WC_BINDING_CELLS (the two
// buffers' set and bindings) and includes oct_inc.glsl first. (Included once per stage: Godot's shader builder drops
// repeated includes.)

#define WC_BUCKET 8u
#define WC_NO_RECORD 0xFFFFFFFFu
#define WC_HIT_LOD_BIAS (ddgi.wc_d.w & 0xFFu) // probe and cell ray hits
#define WC_REFL_LOD_BIAS ((ddgi.wc_d.w >> 8u) & 0xFFu) // reflection / gather hits

struct WCCell {
	vec4 anchor; // xyz: a recent surface point in the cell (world), w: its GI record (uintBitsToFloat; WC_NO_RECORD = unknown)
	uvec4 meta; // x: the point's normal (octahedral snorm16x2), y: last frame a consumer touched the cell, z: last frame it was on screen, w: this frame's anchor candidates (reservoir counter, reset by MODE_WC_SCAN)
	vec4 lo; // rgb: outgoing radiance (the GI volume's units), a: samples blended
	vec4 eind; // rgb: indirect irradiance / pi (the volume's units), a: samples blended (negative: from the cell's own cosine rays, positive: from the volume)
	vec4 filt; // rgb: E_ind / pi filtered over the cell's neighbours in its plane (wc_filter, MODE_WC_FILTER), a: the variance of one cosine ray's luminance (running, from the cell's updates)
};

layout(set = WC_SET, binding = WC_BINDING_KEYS, std430) restrict buffer WCKeys {
	uint data[]; // 0 = empty, else the cell's fingerprint
}
wc_keys;

layout(set = WC_SET, binding = WC_BINDING_CELLS, std430) restrict buffer WCCells {
	WCCell data[];
}
wc_cells;

// Jarzynski & Olano 2020, "Hash Functions for GPU Rendering": pcg4d.
uvec4 wc_pcg4d(uvec4 v) {
	v = v * 1664525u + 1013904223u;
	v.x += v.y * v.w;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	v.w += v.y * v.z;
	v ^= v >> 16u;
	v.x += v.y * v.w;
	v.y += v.z * v.x;
	v.z += v.x * v.y;
	v.w += v.y * v.z;
	return v;
}

// Cell size (m) at p_pos, p_bias LODs coarser than the screen's; r_lod: its LOD. (Ray hits that integrate many samples,
// probe and cell rays, use coarser cells than the screen: wc_hit_lod_bias.)
// p_jitter: an offset of the LOD (octaves) before rounding down (the screen pass's dither across LOD boundaries).
float wc_cell_size_j(vec3 p_pos, uint p_bias, float p_jitter, out uint r_lod) {
	float d = distance(p_pos, ddgi.cam_to_world[3].xyz);
	float l = floor(log2(max(d, ddgi.wc_c.y) / ddgi.wc_c.y) + p_jitter) + float(p_bias);
	r_lod = uint(clamp(l, 0.0, 15.0));
	return ddgi.wc_c.x * exp2(float(r_lod));
}

float wc_cell_size(vec3 p_pos, uint p_bias, out uint r_lod) {
	return wc_cell_size_j(p_pos, p_bias, 0.0, r_lod);
}

// 0..5: the normal's dominant axis x 2 + (1 if negative).
uint wc_axis(vec3 p_n) {
	vec3 a = abs(p_n);
	uint ax = a.x >= a.y ? (a.x >= a.z ? 0u : 2u) : (a.y >= a.z ? 1u : 2u);
	return ax * 2u + (p_n[ax] < 0.0 ? 1u : 0u);
}

// x: fingerprint (never 0), y: the bucket's first slot. p_kind: the consumer's LOD bias (0 screen, else ray hits): the
// consumers' cells never share a key (with a moving camera a screen cell at LOD k and a ray-hit cell at LOD k could
// otherwise land on the same world cell).
uvec2 wc_key(ivec3 p_cell, uint p_axis, uint p_lod, uint p_kind) {
	uvec4 h = wc_pcg4d(uvec4(uvec3(p_cell), p_axis | (p_lod << 3u) | (p_kind << 7u)));
	uint buckets = max(ddgi.wc_a.y / WC_BUCKET, 1u);
	return uvec2(max(h.x, 1u), (h.y % buckets) * WC_BUCKET);
}

// The key of the cell holding surface point p_pos with normal p_n (p_bias: see wc_cell_size).
uvec2 wc_point_key(vec3 p_pos, vec3 p_n, uint p_bias) {
	uint lod;
	float s = wc_cell_size(p_pos, p_bias, lod);
	return wc_key(ivec3(floor((p_pos + p_n * (0.5 * s)) / s)), wc_axis(p_n), lod, p_bias);
}

int wc_find(uvec2 p_key) {
	for (uint i = 0u; i < WC_BUCKET; i++) {
		if (wc_keys.data[p_key.y + i] == p_key.x) {
			return int(p_key.y + i);
		}
	}
	return -1;
}

// Bilinear over the 4 cells nearest to p_pos in the plane of its normal's dominant axis (cells missing or with fewer
// than p_min_samples samples get no weight). rgb: weighted sum of L_o (p_field 0), E_ind / pi (1) or the filtered E_ind / pi
// (2, wc_filter), a: weight sum. r_own: the slot of the cell holding p_pos (-1: none), r_own_key: its key.
// p_jitter: see wc_cell_size_j.
vec4 wc_bilinear(vec3 p_pos, vec3 p_n, uint p_field, float p_min_samples, uint p_bias, float p_jitter, out int r_own, out uvec2 r_own_key) {
	uint lod;
	float s = wc_cell_size_j(p_pos, p_bias, p_jitter, lod);
	uint axis = wc_axis(p_n);
	uint a = axis >> 1u;
	vec3 c = (p_pos + p_n * (0.5 * s)) / s;
	ivec3 own = ivec3(floor(c));
	r_own_key = wc_key(own, axis, lod, p_bias);
	r_own = wc_find(r_own_key);
	uint t1 = a == 0u ? 1u : 0u;
	uint t2 = a == 2u ? 1u : 2u;
	vec2 f = vec2(c[t1], c[t2]) - 0.5;
	ivec2 b = ivec2(floor(f));
	vec2 w = f - vec2(b);
	vec4 sum = vec4(0.0);
	for (int i = 0; i < 4; i++) {
		ivec2 o = ivec2(i & 1, i >> 1);
		ivec3 cc = own;
		cc[t1] = b.x + o.x;
		cc[t2] = b.y + o.y;
		int sl = all(equal(cc, own)) ? r_own : wc_find(wc_key(cc, axis, lod, p_bias));
		if (sl < 0) {
			continue;
		}
		vec4 v = p_field != 0u ? wc_cells.data[sl].eind : wc_cells.data[sl].lo;
		if (abs(v.a) < p_min_samples) {
			continue;
		}
		if (p_field == 2u) {
			v.rgb = wc_cells.data[sl].filt.rgb;
		}
		float wt = (o.x == 1 ? w.x : 1.0 - w.x) * (o.y == 1 ? w.y : 1.0 - w.y);
		sum += vec4(v.rgb * wt, wt);
	}
	return sum;
}

// The slot of the cell (found, or claimed now: r_new), -1 when its bucket is full.
int wc_find_or_insert(uvec2 p_key, out bool r_new) {
	r_new = false;
	int f = wc_find(p_key);
	if (f >= 0) {
		return f;
	}
	for (uint i = 0u; i < WC_BUCKET; i++) {
		uint prev = atomicCompSwap(wc_keys.data[p_key.y + i], 0u, p_key.x);
		if (prev == 0u) {
			r_new = true;
			return int(p_key.y + i);
		}
		if (prev == p_key.x) {
			return int(p_key.y + i);
		}
	}
	return -1;
}

uint wc_pack_normal(vec3 p_n) {
	return packSnorm2x16(vec3_to_oct(p_n) * 2.0 - 1.0);
}

float wc_rand01(uint p_seed) {
	return float(wc_pcg4d(uvec4(p_seed, ddgi.wc_a.z, 0x68bc21ebu, 0x02e5be93u)).x >> 8u) * (1.0 / 16777216.0);
}

// A consumer used the cell this frame, at surface point p_pos / p_n: the point competes for the cell's anchor by reservoir
// sampling (the k-th candidate of the frame replaces it with probability 1 / k), so the anchor the next update relights
// is a uniform pick among the frame's points whatever the threads' order (a last-writer anchor followed the dispatch
// order: the same probes' hits every frame, a biased point of the cell). p_record: the point's GI record
// (WC_NO_RECORD: keep the cell's; a new cell's must then be set to WC_NO_RECORD by the caller).
void wc_touch(int p_slot, vec3 p_pos, vec3 p_n, uint p_record, uint p_seed) {
	wc_cells.data[p_slot].meta.y = ddgi.wc_a.z;
	uint k = atomicAdd(wc_cells.data[p_slot].meta.w, 1u);
	if (wc_rand01(p_seed) * float(k + 1u) < 1.0) {
		if (p_record == WC_NO_RECORD) {
			wc_cells.data[p_slot].anchor.xyz = p_pos;
		} else {
			wc_cells.data[p_slot].anchor = vec4(p_pos, uintBitsToFloat(p_record));
		}
		wc_cells.data[p_slot].meta.x = wc_pack_normal(p_n);
	}
}
