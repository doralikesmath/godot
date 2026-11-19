#[compute]

#version 460

#VERSION_DEFINES

// Realism fork: ray-traced sun shadows (UE-style shadow mask).
//   MODE_TRACE     one or more shadow rays per pixel toward a point sampled on the sun disc
//                  (interleaved-gradient / golden-ratio noise, rotated per frame) -> noisy visibility
//   MODE_TEMPORAL  reprojects last frame's history with the previous camera, rejects disocclusions
//                  (stored linear depth), clamps to the current 3x3 neighbourhood, blends
//   MODE_DENOISE   edge-aware a-trous step (depth + normal weights); run with step 1, 2, 4

#ifdef MODE_TRACE
#extension GL_EXT_ray_query : require
#endif

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

#define MAX_DIRECTIONAL_LIGHTS 8

struct DirectionalLightData {
	vec3 direction;
	float energy;
	vec3 color;
	float size;
	float specular;
	uint mask;
	float softshadow_angle;
	float soft_shadow_scale;
	bool blend_splits;
	float shadow_opacity;
	float fade_from;
	float fade_to;
	uvec2 pad;
	uint bake_mode;
	float volumetric_fog_energy;
	vec4 shadow_bias;
	vec4 shadow_normal_bias;
	vec4 shadow_transmittance_bias;
	vec4 shadow_z_range;
	vec4 shadow_range_begin;
	vec4 shadow_split_offsets;
	mat4 shadow_matrix1;
	mat4 shadow_matrix2;
	mat4 shadow_matrix3;
	mat4 shadow_matrix4;
	vec2 uv_scale1;
	vec2 uv_scale2;
	vec2 uv_scale3;
	vec2 uv_scale4;
};

layout(set = 0, binding = 0) uniform sampler2D source_depth;
layout(set = 0, binding = 1) uniform sampler2D source_normal_roughness;

layout(set = 0, binding = 2, std140) uniform Frame {
	mat4 inv_projection; // clip -> view (corrected projection, as used for rendering)
	mat4 cam_to_world;
	mat4 prev_world_to_clip; // previous frame's corrected projection * view
}
frame;

// The renderer's own directional light buffer: the sun is picked with the same rule as the
// Forward+ shader (first directional light with shadows), so trace and shading always agree.
layout(set = 0, binding = 3, std140) uniform DirectionalLights {
	DirectionalLightData data[MAX_DIRECTIONAL_LIGHTS];
}
directional_lights;

layout(push_constant, std430) uniform Params {
	ivec2 size;
	uint frame_index;
	uint spp;

	float normal_bias;
	float temporal_alpha;
	int step_size;
	uint directional_light_count;

	float fallback_tan_half; // used when the light's angular size is 0
	float pad0;
	float pad1;
	float pad2;
}
params;

#ifdef MODE_TRACE
layout(set = 1, binding = 0) uniform accelerationStructureEXT tlas;
layout(rg16f, set = 1, binding = 1) uniform restrict writeonly image2D out_visibility; // r: visibility, g: linear depth
#endif

#ifdef MODE_TEMPORAL
layout(set = 1, binding = 0) uniform sampler2D current_noisy; // r: visibility, g: linear depth
layout(set = 1, binding = 1) uniform sampler2D history_prev; // r: visibility, g: linear depth
layout(rg16f, set = 1, binding = 2) uniform restrict writeonly image2D history_out;
#endif

#ifdef MODE_DENOISE
layout(set = 1, binding = 0) uniform sampler2D denoise_in; // r: visibility, g: linear depth
layout(rg16f, set = 1, binding = 1) uniform restrict writeonly image2D denoise_out;
#endif

vec3 view_from_depth(vec2 uv, float depth) {
	vec4 p = frame.inv_projection * vec4(uv * 2.0 - 1.0, depth, 1.0);
	return p.xyz / p.w;
}

vec3 decode_normal_view(ivec2 p) {
	return normalize(texelFetch(source_normal_roughness, p, 0).xyz * 2.0 - 1.0);
}

float ign(vec2 p) { // Interleaved gradient noise (Jimenez 2014): a blue-ish per-pixel pattern.
	return fract(52.9829189 * fract(dot(p, vec2(0.06711056, 0.00583715))));
}

void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(p, params.size))) {
		return;
	}
	vec2 uv = (vec2(p) + 0.5) / vec2(params.size);
	float depth = texelFetch(source_depth, p, 0).r;
	vec3 view_pos = view_from_depth(uv, depth);
	float lin_depth = -view_pos.z;
	bool sky = depth <= 0.0; // reverse-Z: far plane = 0

#ifdef MODE_TRACE
	int sun = -1;
	for (uint i = 0u; i < min(params.directional_light_count, uint(MAX_DIRECTIONAL_LIGHTS)); i++) {
		if (directional_lights.data[i].shadow_opacity > 0.001) {
			sun = int(i);
			break;
		}
	}
	float vis = 1.0;
	if (!sky && sun >= 0) {
		vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		vec3 n = normalize(mat3(frame.cam_to_world) * decode_normal_view(p));
		// direction points toward the light, in view space (Forward+ lights in view space).
		vec3 L = normalize(mat3(frame.cam_to_world) * directional_lights.data[sun].direction);
		// size = 1 - cos(angular diameter): recover the half angle.
		float size_c = directional_lights.data[sun].size;
		float tan_half_light = size_c > 0.0 ? tan(0.5 * acos(clamp(1.0 - size_c, -1.0, 1.0))) : params.fallback_tan_half;
		// Orthonormal basis around L for sampling the sun disc.
		vec3 t = normalize(abs(L.y) < 0.99 ? cross(L, vec3(0.0, 1.0, 0.0)) : cross(L, vec3(1.0, 0.0, 0.0)));
		vec3 b = cross(L, t);
		float tan_half = tan_half_light;
		// Offset along the normal (scaled with distance) and slightly toward the sun: avoids self-hits.
		vec3 origin = world_pos + n * (params.normal_bias * (1.0 + 0.02 * lin_depth)) + L * 0.002;
		uint hits = 0u;
		uint spp = max(params.spp, 1u);
		for (uint s = 0u; s < spp; s++) {
			float g = float(params.frame_index * spp + s);
			float u1 = fract(ign(vec2(p) + 5.588238 * g) + 0.0);
			float u2 = fract(ign(vec2(p.yx) + 3.17 * g) + 0.61803398875 * g);
			// Uniform point on the unit disc (polar), scaled to the sun's angular radius.
			float r = sqrt(u1);
			float phi = 6.28318530718 * u2;
			vec3 dir = normalize(L + (t * (r * cos(phi)) + b * (r * sin(phi))) * tan_half);
			rayQueryEXT rq;
			rayQueryInitializeEXT(rq, tlas, gl_RayFlagsTerminateOnFirstHitEXT | gl_RayFlagsOpaqueEXT | gl_RayFlagsSkipClosestHitShaderEXT, 0xFF, origin, 0.0005, dir, 2000.0);
			while (rayQueryProceedEXT(rq)) {
			}
			if (rayQueryGetIntersectionTypeEXT(rq, true) != gl_RayQueryCommittedIntersectionNoneEXT) {
				hits++;
			}
		}
		vis = 1.0 - float(hits) / float(spp);
	}
	imageStore(out_visibility, p, vec4(vis, sky ? 0.0 : lin_depth, 0.0, 0.0));
#endif

#ifdef MODE_TEMPORAL
	vec2 cur = texelFetch(current_noisy, p, 0).rg;
	float result = cur.r;
	if (!sky) {
		// 3x3 neighbourhood range of the current noisy visibility (clamps stale history).
		float mn = cur.r;
		float mx = cur.r;
		for (int y = -1; y <= 1; y++) {
			for (int x = -1; x <= 1; x++) {
				float v = texelFetch(current_noisy, clamp(p + ivec2(x, y), ivec2(0), params.size - 1), 0).r;
				mn = min(mn, v);
				mx = max(mx, v);
			}
		}
		vec3 world_pos = (frame.cam_to_world * vec4(view_pos, 1.0)).xyz;
		vec4 prev_clip = frame.prev_world_to_clip * vec4(world_pos, 1.0);
		vec3 prev_ndc = prev_clip.xyz / prev_clip.w;
		vec2 prev_uv = prev_ndc.xy * 0.5 + 0.5;
		if (all(greaterThanEqual(prev_uv, vec2(0.0))) && all(lessThanEqual(prev_uv, vec2(1.0)))) {
			vec2 hist = textureLod(history_prev, prev_uv, 0.0).rg;
			float expected = prev_clip.w; // linear depth in the previous view (perspective w = -z_view)
			if (hist.g > 0.0 && abs(hist.g - expected) < 0.05 * expected + 0.02) {
				float h = clamp(hist.r, mn - 0.05, mx + 0.05);
				result = mix(h, cur.r, params.temporal_alpha);
			}
		}
	}
	imageStore(history_out, p, vec4(result, sky ? 0.0 : lin_depth, 0.0, 0.0));
#endif

#ifdef MODE_DENOISE
	vec2 c = texelFetch(denoise_in, p, 0).rg;
	float out_v = c.r;
	if (!sky) {
		vec3 n0 = decode_normal_view(p);
		float wsum = 0.0;
		float vsum = 0.0;
		const float k[3] = float[](0.375, 0.25, 0.0625); // B3 spline
		for (int y = -2; y <= 2; y++) {
			for (int x = -2; x <= 2; x++) {
				ivec2 q = clamp(p + ivec2(x, y) * params.step_size, ivec2(0), params.size - 1);
				vec2 s = texelFetch(denoise_in, q, 0).rg;
				if (s.g <= 0.0) {
					continue; // sky
				}
				float wd = exp(-abs(s.g - c.g) / (0.02 * c.g + 0.01));
				float wn = pow(max(dot(n0, decode_normal_view(q)), 0.0), 32.0);
				float w = k[abs(x)] * k[abs(y)] * wd * wn;
				wsum += w;
				vsum += w * s.r;
			}
		}
		out_v = wsum > 1e-5 ? vsum / wsum : c.r;
	}
	imageStore(denoise_out, p, vec4(out_v, c.g, 0.0, 0.0));
#endif
}
