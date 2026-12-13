// Realism fork (ies_profiles): IES light profiles for omni / spot lights. A light carries an IES record of two uints
// (Realism::ies_encode_record):
//   x: the light's local +Z axis, octahedral snorm16x2 (the profile's nadir is the light's forward, -Z);
//   y: bits 0-7 = profile + 1 (0 = none), bits 8-19 / 20-31 = the light's local +Y axis, octahedral 12-bit unorm.
// Both axes are in the space of the direction passed in (view space in the scene shader, world space in the RT
// passes). The atlas (one channel) holds per profile REALISM_IES_H rows (horizontal angle 0..360 degrees, inclusive)
// x REALISM_IES_V columns (vertical angle 0..180 degrees) of intensity / peak intensity, in the Blender / Cycles
// convention: in the light's local frame, v = acos(-z), h = atan2(x, y) + pi.
// The including shader defines REALISM_IES_ATLAS (a texture2D) and REALISM_IES_SAMPLER (a linear sampler).

#define REALISM_IES_V 128
#define REALISM_IES_H 32

vec3 realism_ies_oct_decode(vec2 p_e) {
	vec3 v = vec3(p_e, 1.0 - abs(p_e.x) - abs(p_e.y));
	float t = max(-v.z, 0.0);
	v.x += v.x >= 0.0 ? -t : t;
	v.y += v.y >= 0.0 ? -t : t;
	return normalize(v);
}

// The profile's factor (0..1) for light leaving along p_dir (unit, from the light toward the lit point). 1 without a
// profile.
float realism_ies_factor(uvec2 p_rec, vec3 p_dir) {
	uint prof = p_rec.y & 0xFFu;
	if (prof == 0u) {
		return 1.0;
	}
	vec3 z = realism_ies_oct_decode(unpackSnorm2x16(p_rec.x));
	vec2 ye = vec2(float((p_rec.y >> 8u) & 0xFFFu), float(p_rec.y >> 20u)) * (2.0 / 4095.0) - 1.0;
	vec3 y = realism_ies_oct_decode(ye);
	y = normalize(y - z * dot(y, z));
	vec3 x = cross(y, z);
	const float ies_pi = 3.14159265359;
	float lx = dot(p_dir, x);
	float ly = dot(p_dir, y);
	float v = acos(clamp(-dot(p_dir, z), -1.0, 1.0));
	float h = (abs(lx) + abs(ly) > 1e-7) ? atan(lx, ly) + ies_pi : ies_pi;
	float rows = float(textureSize(sampler2D(REALISM_IES_ATLAS, REALISM_IES_SAMPLER), 0).y);
	vec2 uv = vec2((v * (1.0 / ies_pi) * float(REALISM_IES_V - 1) + 0.5) / float(REALISM_IES_V),
			(float(prof - 1u) * float(REALISM_IES_H) + h * (0.5 / ies_pi) * float(REALISM_IES_H - 1) + 0.5) / rows);
	return max(textureLod(sampler2D(REALISM_IES_ATLAS, REALISM_IES_SAMPLER), uv, 0.0).r, 0.0);
}
