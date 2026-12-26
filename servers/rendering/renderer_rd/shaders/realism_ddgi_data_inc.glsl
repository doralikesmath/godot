// Realism fork: DDGI probe-volume parameters (std140), shared by the RT GI compute passes
// (effects/realism_gi.glsl) and the Forward+ scene shader. Mirrors RealismGI::ParamsUBO.

struct DDGIParamsData {
	vec4 grid_origin; // xyz: world position of probe (0,0,0), w: weight factor of probes behind the shaded plane (ddgi_behind_weight)
	vec4 grid_spacing; // xyz: probe spacing (m), w: min spacing
	ivec4 grid_counts; // xyz: probes per axis, w: total probes
	ivec4 atlas; // x: probes per atlas row, y: irradiance interior texels, z: distance interior texels, w: rays per probe
	vec4 atlas_inv_size; // xy: 1 / irradiance atlas size, zw: 1 / distance atlas size
	vec4 bias; // x: normal bias (m), y: view bias (m), z: max distance stored (m), w: ambient gain (scene shader)

	mat4 ray_rotation; // random rotation of the blended rays (per frame)
	mat4 cam_to_world; // the directional light buffer is in view space
	mat4 sky_xform; // world direction -> radiance map direction (inverse sky orientation)
	vec4 sky; // x: radiance border size, y: IBL exposure * sky gain, z: sky lod / layer, w: 1 = radiance map valid
	vec4 trace; // x: hysteresis, y: bounce gain, z: shadow-ray normal bias, w: max trace distance
	vec4 relocate; // x: min front-face distance, y: backface fraction threshold, z: change threshold, w: brightness clamp
	uvec4 misc; // x: directional light count, y: fixed rays, z: frames since reset, w: flags
	vec4 ambient; // rgb: miss radiance when there is no sky (the environment's ambient colour x energy); w: ddgi_specular (scene shader)
	vec4 local; // local-light shadow rays (DDGI hits and rt_local_shadows): x: rt_local_near (m), y: 1 = rt_local_cull; z: ddgi_change_rel (0 = absolute change threshold); w: light-input scale of the trace (1 / the camera exposure with ddgi_unexposed, else 1)
	vec4 extra; // x: ddgi_change_noise (the blend's fast adaptation needs a change above x times the texel's running noise; 0 = off), y: emission scale of GI hits (ddgi_emissive: emission x this, 0 = off), zw: reserved
	// World radiance cache (wc_*, realism_wc_inc.glsl):
	uvec4 wc_a; // x: flags (WC_FLAG_*), y: slots (a multiple of the bucket size), z: cache frame, w: eviction age (frames)
	uvec4 wc_b; // x: cosine rays per visible cell update, y: frames a cell counts as on screen, z: round-robin divisor of the other cells, w: GI record count
	vec4 wc_c; // x: cell size at LOD 0 (m), y: LOD distance (m), z: minimum blend weight (1 / max samples), w: blend weight during a lighting event (0 = none)
	uvec4 wc_d; // x: max visible-cell updates per frame, y: max other-cell updates per frame, z: min samples for the screen, w: LOD bias of ray hits (bits 0-7: probe / cell rays, 8-15: reflection / gather rays), bits 16-23: cosine rays per update of cells off screen (0: their indirect light from the volume), bits 24-31: round-robin divisor of the cells on screen
	vec4 wc_e; // x: luminance clamp of a cell's cosine-ray samples (the volume's units; 0 = none), y: the screen pass's range (m; the volume beyond, faded over the last 20 %), z: wc_filter radius (cells), w: wc_filter_sigma (the range test in noise standard deviations; 0 = none)
	vec4 wc_f; // x: the screen pass's LOD dither (octaves, wc_lod_dither; 0 = none), y: a lightmap sample's scale into the volume's units (ddgi_lightmap_hits), z: 1 = lightmaps x 1 / baked exposure (camera attributes present), w: reserved
};

#define WC_FLAG_ON 1u // the cache exists and is updated
#define WC_FLAG_PROBE_HITS 2u // wc_probe_hits: GI probe-ray hits read the cells' outgoing radiance
#define WC_FLAG_REFL_HITS 4u // wc_refl_hits: RT reflection hits read it
#define WC_FLAG_SCREEN 8u // wc_screen: the screen's near-field pass (cells on screen trace their own cosine rays)
#define WC_FLAG_HIT_VOLUME 16u // wc_hit_volume: probe / cell ray hits take the cell's direct light and emission only and
// sample the volume's multi-bounce at the hit itself (facing the ray's origin), as inline hit shading does
#define WC_FLAG_FILTER 32u // wc_filter: the screen reads E_ind filtered over each cell's neighbours in its plane (MODE_WC_FILTER)
#define WC_FLAG_EM_HIT 64u // em_hit: cells store reflected light only; every hit adds the emission of the triangle it hit
#define WC_FLAG_EM_TEX 128u // em_tex: a hit's emission is its triangle's own mean (the table), not the record's texture mean
#define WC_FLAG_TR_OFF 256u // gi_tr_off (diagnostic): GI rays pass transmissive surfaces undimmed
#define WC_EM_NEE_SHIFT 9u // em_nee (bits 9-10): 0 off, 1 light samples + cosine rays (MIS in the resampling), 2 rays only, 3 lights only
#define WC_EM_M_SHIFT 11u // em_nee_m (bits 11-16): light candidates per cell update
#define WC_FLAG_EM_PX_ACC (1u << 19) // em_px_acc (debug): the screen pass sums the raw pixel term in float (em_px_acc_a / _b)
#define WC_FLAG_LG (1u << 20) // lg_mode: the light grid in the reference / screen-pass emitter sampling (realism_lg_inc.glsl)
#define WC_FLAG_EM_PX_SEP (1u << 21) // em_px_after_ao: the pixel term goes to its own texture, added by the scene shader after AO / SSIL
#define WC_FLAG_EM_PX_MUTE (1u << 22) // em_px_mute (test): the pixel term is 0 (a step for the response test of its history)
#define WC_FLAG_RES_OFF (1u << 23) // wc_screen_res_off (test): the screen pass returns no cache / volume light (the pixel term stays)
#define WC_FLAG_EM_PIXEL (1u << 18) // em_pixel: per-pixel direct emitter light at the screen pass; the cells keep E_ind without it
#define WC_FLAG_VIS_RR_OFF (1u << 17) // wc_vis_rr 0 (A/B only): cells on screen over the wc_max_visible budget no longer take turns

#define DDGI_FLAG_RELOCATE 1u
#define DDGI_FLAG_CLASSIFY 2u
#define DDGI_FLAG_SHADOWS 4u
#define DDGI_FLAG_UNEXPOSED 8u // ddgi_unexposed: the volume holds radiance without the camera exposure
#define DDGI_FLAG_LIGHTMAP_HITS 32u // ddgi_lightmap_hits: GI hits on lightmapped surfaces read the lightmap (realism_gi.glsl)
#define DDGI_FLAG_SPEC_FILL 16u // ddgi_specular_fill: the occluded sky's fill without counting the volume's light twice
#define DDGI_FLAG_AREA_SEGMENTS 64u // ddgi_area_segments: GI local lights sum a long area light as points along it (realism_gi.glsl)
#define DDGI_FLAG_REF 128u // rt_ref_mode: the scene shader takes the reference gather everywhere (no grid-coverage fade)
#define DDGI_TERM(d) (((d).misc.w >> 18u) & 7u) // rt_ref_term: one lighting term only (scene shader), 0 = all

// A volume sample's scale in a compute pass of the main view (lit with the main camera's exposure): the ambient gain,
// times the camera exposure when the volume is stored unexposed (local.w = 1 / exposure; 1 otherwise).
#define DDGI_VIEW_SCALE(d) ((d).bias.w / max((d).local.w, 1e-20))
