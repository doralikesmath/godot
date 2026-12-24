// Realism fork: a local light of the RT GI passes (RealismGI::LocalLight; ddgi_local_lights). Shared by realism_gi.glsl
// and the RT gather's shaded hits (realism_rt_reflections.glsl, M0 gx H0).
struct GILocalLight {
	vec3 position;
	float inv_range;
	vec3 color; // linear colour x energy x indirect energy (area: x area unless normalised)
	float attenuation;
	vec3 direction; // emission axis
	float cos_spot; // spot cone cosine (-2: not a spot)
	vec3 area_a;
	float spot_exp;
	vec3 area_b;
	uint flags; // bits 0-1: 0 omni, 1 spot, 2 area; bit 2: casts shadows
	float size;
	float shadow_opacity;
	uvec2 ies; // ies_profiles: IES record, world space (realism_ies_inc.glsl); 0 = none
};
