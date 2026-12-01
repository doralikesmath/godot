#[compute]

#version 450

#VERSION_DEFINES

// Realism fork (local_exposure): a low-resolution, blurred log2-luminance image of the HDR frame (before exposure) for
// the tonemap pass's local exposure (Unreal-style: dark regions brighter, bright regions darker, by contrast scales
// around middle grey; edge-aware upsampling in the tonemap pass). Modes: DOWNSAMPLE (mean log2 luminance of each
// block of the source, 4x4 bilinear taps), BLUR (separable Gaussian along params.dir).

layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2D source_image;
layout(r16f, set = 1, binding = 0) uniform restrict writeonly image2D dest_image;

layout(push_constant, std430) uniform Params {
	ivec2 dest_size;
	ivec2 dir; // BLUR: (1, 0) or (0, 1)
	float sigma; // BLUR: Gaussian sigma in texels
	float luminance_multiplier; // DOWNSAMPLE: the render buffer's luminance multiplier
	float pad0;
	float pad1;
}
params;

void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	if (any(greaterThanEqual(p, params.dest_size))) {
		return;
	}
#ifdef MODE_DOWNSAMPLE
	float s = 0.0;
	for (int y = 0; y < 4; y++) {
		for (int x = 0; x < 4; x++) {
			vec2 uv = (vec2(p) + (vec2(x, y) + 0.5) * 0.25) / vec2(params.dest_size);
			vec3 c = textureLod(source_image, uv, 0.0).rgb * params.luminance_multiplier;
			s += log2(max(dot(c, vec3(0.2126, 0.7152, 0.0722)), 1e-8));
		}
	}
	imageStore(dest_image, p, vec4(s * (1.0 / 16.0)));
#else
	int r = int(ceil(params.sigma * 2.5));
	float s = 0.0;
	float w = 0.0;
	for (int i = -r; i <= r; i++) {
		ivec2 q = clamp(p + params.dir * i, ivec2(0), params.dest_size - 1);
		float k = exp(-0.5 * float(i * i) / max(params.sigma * params.sigma, 1e-4));
		s += texelFetch(source_image, q, 0).r * k;
		w += k;
	}
	imageStore(dest_image, p, vec4(s / w));
#endif
}
