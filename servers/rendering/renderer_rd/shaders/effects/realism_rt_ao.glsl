#[compute]

#version 460

#VERSION_DEFINES

// Realism fork: short-range ray-traced ambient occlusion (rt_ao): contact darkening where furniture meets the
// floor and walls, which probes 1 m apart can't resolve (Unreal pairs Lumen with short-range traces).
//   MODE_TRACE     cosine-distributed rays of length `radius` from the depth/normal buffers through the RT scene
//                  (opaque traversal); occlusion falls off with hit distance.
//   MODE_TEMPORAL  reprojection with the surface motion, 3x3 clamp, blend.
//   MODE_DENOISE   edge-aware a-trous step (depth + normal); the last step applies `power`.
// Texel layout: r = AO (1 = open), g = linear depth (0 = sky).
// Half-resolution trace (rt_ao_trace_scale <= 0.75, trace_div 2): one pixel of each 2x2 block is traced per frame
// (rotating over 4 frames); MODE_TEMPORAL upsamples it depth-aware before the history blend.

#ifdef MODE_TRACE
#extension GL_EXT_ray_query : require
#endif

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_normal_roughness;

layout(set = 0, binding = 2, std140) uniform Frame {
	mat4 inv_projection;
	mat4 cam_to_world;
	mat4 prev_world_to_clip;
}
frame;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	ivec2 trace_size;
	uint frame_index;
	uint spp;
	float radius;
	float temporal_alpha;
	int step_size;
	float normal_bias;
	float power;
	uint last_step;
	uint trace_div;
	uint pad0;
	uint pad1;
	uint pad2;
}
params;

#ifdef MODE_TRACE
layout(set = 1, binding = 0) uniform accelerationStructureEXT tlas;
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D out_ao;
#endif

#ifdef MODE_TEMPORAL
layout(set = 1, binding = 0) uniform sampler2D current_noisy;
layout(set = 1, binding = 1) uniform sampler2D history_prev;
layout(rgba16f, set = 1, binding = 2) uniform restrict writeonly image2D history_out;
#endif

#ifdef MODE_DENOISE
layout(set = 1, binding = 0) uniform sampler2D denoise_in;
layout(rgba16f, set = 1, binding = 1) uniform restrict writeonly image2D denoise_out;
#endif

vec3 view_from_depth(vec2 uv, float depth) {
	vec4 p = frame.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return p.xyz / p.w;
}

vec3 normal_view_at(ivec2 p) {
	return normalize(texelFetch(source_normal_roughness, p, 0).xyz * 2.0 - 1.0);
}

ivec2 trace_jitter() {
	if (params.trace_div <= 1u) {
		return ivec2(0);
	}
	uint k = params.frame_index & 3u;
	return ivec2(k & 1u, k >> 1u);
}

float ign(vec2 p) {
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
#ifdef MODE_TRACE
	ivec2 tp = p;
	if (any(greaterThanEqual(tp, params.trace_size))) {
		return;
	}
	p = min(tp * int(params.trace_div) + trace_jitter(), params.size - 1);
#endif
	if (any(greaterThanEqual(p, params.size))) {
		return;
	}
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	bool sky = depth <= 0.0;

#ifdef MODE_TRACE
	if (sky) {
		imageStore(out_ao, tp, vec4(1.0, 0.0, 0.0, 1.0));
		return;
	}
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec3 n = normalize(mat3(frame.cam_to_world) * normal_view_at(p));
	vec3 tx = normalize(abs(n.y) < 0.99 ? cross(n, vec3(0.0, 1.0, 0.0)) : cross(n, vec3(1.0, 0.0, 0.0)));
	vec3 ty = cross(n, tx);
	vec3 origin = world_pos + n * (params.normal_bias * (1.0 + 0.02 * lin_depth));
	float occlusion = 0.0;
	uint spp = max(params.spp, 1u);
	for (uint s = 0u; s < spp; s++) {
		float g = float(params.frame_index * spp + s);
		float u1 = fract(ign(vec2(p) + 5.588238 * g));
		float u2 = fract(ign(vec2(p.yx) + 3.17 * g) + 0.61803398875 * g);
		float r = sqrt(u1);
		float phi = 6.28318530718 * u2;
		vec3 dir = normalize(tx * (r * cos(phi)) + ty * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
		rayQueryEXT rq;
		rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsSkipClosestHitShaderEXT | gl_RayFlagsOpaqueEXT, 0x01, origin, 0.001, dir, params.radius);
		for (uint rq_guard = 0u; rq_guard < 256u && rayQueryProceedEXT(rq); rq_guard++) {
		}
		if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
			float t = rayQueryGetIntersectionTEXT(rq, true) / params.radius;
			occlusion += 1.0 - t * t; // near hits occlude fully, far ones fade out
		}
	}
	imageStore(out_ao, tp, vec4(1.0 - occlusion / float(spp), lin_depth, 0.0, 1.0));
#endif

#ifdef MODE_TEMPORAL
	if (sky) {
		imageStore(history_out, p, vec4(1.0, 0.0, 0.0, 1.0));
		return;
	}
	float cur;
	float mn;
	float mx;
	if (params.trace_div <= 1u) {
		cur = texelFetch(current_noisy, p, 0).r;
		mn = cur;
		mx = cur;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				vec4 s = texelFetch(current_noisy, clamp(p + ivec2(x, y), ivec2(0), params.size - 1), 0);
				if (s.g > 0.0 && abs(s.g - lin_depth) < 0.05 * lin_depth + 0.02) {
					mn = min(mn, s.r);
					mx = max(mx, s.r);
				}
			}
		}
	} else {
		// Half-resolution trace: depth-aware bilinear over the 2x2 nearest traced texels; the 4x4 ring feeds the clamp.
		vec2 f = vec2(p - trace_jitter()) / float(params.trace_div);
		ivec2 b = ivec2(floor(f));
		vec2 w = f - vec2(b);
		float acc = 0.0;
		float wsum = 0.0;
		mn = 1e9;
		mx = -1e9;
		for (int y = -1; y <= 2; y++) {
			for (int x = -1; x <= 2; x++) {
				vec4 s = texelFetch(current_noisy, clamp(b + ivec2(x, y), ivec2(0), params.trace_size - 1), 0);
				if (s.g <= 0.0) {
					continue;
				}
				float dw = exp(-abs(s.g - lin_depth) / (0.02 * lin_depth + 0.01));
				if (dw > 0.1) {
					mn = min(mn, s.r);
					mx = max(mx, s.r);
				}
				if (x < 0 || y < 0 || x > 1 || y > 1) {
					continue;
				}
				float wb = (x == 0 ? 1.0 - w.x : w.x) * (y == 0 ? 1.0 - w.y : w.y);
				float ww = (wb + 1e-3) * dw;
				acc += s.r * ww;
				wsum += ww;
			}
		}
		cur = wsum > 1e-4 ? acc / wsum : 1.0;
		if (mn > mx) {
			mn = cur;
			mx = cur;
		}
	}
	float result = cur;
	vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
	vec4 pc = frame.prev_world_to_clip * vec4(world_pos, 1.0);
	if (pc.w > 0.0) {
		vec2 puv = (pc.xy / pc.w) * 0.5 + 0.5;
		if (all(greaterThanEqual(puv, vec2(0.0))) && all(lessThanEqual(puv, vec2(1.0)))) {
			// rt_ao_nojit (pad0 bit 0): with this frame's jitter in the previous matrix a still surface lands on its own
			// texel, read as is (no bilinear resampling); off, the bilinear fetch as before.
			const vec2 hq = puv * vec2(params.size) - 0.5;
			const ivec2 hn = clamp(ivec2(round(hq)), ivec2(0), params.size - 1);
			vec4 hist = (params.pad0 & 1u) != 0u && length(hq - vec2(hn)) < 0.01 ? texelFetch(history_prev, hn, 0) : textureLod(history_prev, puv, 0.0);
			if (hist.g > 0.0 && abs(hist.g - pc.w) < 0.05 * pc.w + 0.02) {
				result = mix(clamp(hist.r, mn, mx), cur, params.temporal_alpha);
			}
		}
	}
	imageStore(history_out, p, vec4(result, lin_depth, 0.0, 1.0));
#endif

#ifdef MODE_DENOISE
	vec4 c = texelFetch(denoise_in, p, 0);
	if (sky) {
		imageStore(denoise_out, p, vec4(1.0, 0.0, 0.0, 1.0));
		return;
	}
	vec3 n = normal_view_at(p);
	float acc = c.r;
	float wsum = 1.0;
	for (int y = -1; y <= 1; y++) {
		for (int x = -1; x <= 1; x++) {
			if (x == 0 && y == 0) {
				continue;
			}
			ivec2 q = clamp(p + ivec2(x, y) * params.step_size, ivec2(0), params.size - 1);
			vec4 s = texelFetch(denoise_in, q, 0);
			if (s.g <= 0.0) {
				continue;
			}
			float wz = exp(-abs(s.g - lin_depth) / (0.02 * lin_depth + 0.01));
			float wn = pow(max(dot(n, normal_view_at(q)), 0.0), 16.0);
			float w = ((x == 0 || y == 0) ? 0.5 : 0.25) * wz * wn;
			acc += s.r * w;
			wsum += w;
		}
	}
	float ao = acc / wsum;
	if (params.last_step == 1u) {
		ao = pow(clamp(ao, 0.0, 1.0), params.power);
	}
	imageStore(denoise_out, p, vec4(ao, lin_depth, 0.0, 1.0));
#endif
}
