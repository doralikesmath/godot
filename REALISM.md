# Godot "realism" fork (research POC)

This is a patched Godot 4.7.2 for the townhouse walkthrough. The goal is a picture that holds up next to an Unreal Engine 5 render and is measured against Blender Cycles path-traced references. It's a research proof of concept, not a product: practicality is not a constraint.

- **Base:** tag `4.7.2-stable` (commit `ed1daf0bf`), the same commit as the stock editor `/Applications/Godot.app` (4.7.2.stable.official).
- **Branch:** `realism`, in a git worktree linked to a pristine clone of the `4.7.2-stable` tag. The pristine clone stays on the tag and is used for the stock-performance study.
- **Log:** every step, metric and change is in the parent project's `docs/realism-poc/` (journal, metrics and changes, written with `scripts/poclog.py`). The feature plan is `docs/realism-roadmap.md`.

## Build

The toolchain is described in `docs/realism-poc/README.md`.
- SCons 4.11.1 lives in `~/.venvs/godot-build`.
- Xcode command-line tools.
- For Android: NDK 29.0.14206865 at `~/Library/Android/sdk`, with `JAVA_HOME` set to Android Studio's JBR.

The gitignored build dependencies (`thirdparty/accesskit`, `thirdparty/swappy-frame-pacing`, `bin/build_deps` for ANGLE/AccessKit) are copied from `engine/`. If they're missing, re-run `misc/scripts/install_{accesskit,angle,swappy_android}.py` with the venv's python.

```sh
scripts/build_engine.sh editor                  # macOS editor, Metal: bin/godot.macos.editor.arm64.realism
scripts/build_engine.sh macos-template release  # + bin/macos_realism.zip
scripts/build_engine.sh android-template release # arm64 + Swappy; gradle makes bin/android_*.apk
```

Notes on the build flags:
- **Metal only (`vulkan=no`):** there's no Vulkan SDK/MoltenVK, and the app uses Metal on macOS anyway.
- **`optimize=speed debug_symbols=yes`:** release-speed code that can still be profiled with Instruments.
- **`extra_suffix=realism`:** the binaries never collide with stock names.
- **SCons cache:** object files are shared through `~/.cache/godot-scons`.
- **Priority:** builds run at `nice 10` with `-j8`, so the app agents keep CPU.

The stock editor and the installed export templates are never replaced.

**Running the app with the fork:** use the same Godot lock as the stock editor (`<scratchpad>/locks/godot.sh` wraps only the stock binary), with the fork binary in place of the stock one:
```sh
/usr/bin/lockf -k <scratchpad>/locks/godot.lock \
  engine-realism/bin/godot.macos.editor.arm64.realism --path godot -- <app flags>
```

**Exporting with the fork's templates (without touching the installed ones):**
- **macOS:** set the preset's custom template (`custom_template/release`) to `engine-realism/bin/macos_realism.zip` in a separate, opt-in preset.
- **Android:** a separate opt-in preset (for example "Android Realism") whose `custom_template/debug|release` points to `engine-realism/bin/android_debug.apk` / `android_release.apk`. With gradle builds, install `android_source.zip` into a copy of the project instead.

## Patches

| Commit | Area | Status | What, and why |
|---|---|---|---|
| `2a71416` | REALISM.md | done | This guide. |
| `ca86e72` | Scaffold | done | `Realism` singleton (`servers/rendering/realism.{h,cpp}`, registered in `servers/register_server_types.cpp`): feature bits, debug view and float params, so any patched feature can be A/B'd against stock by flipping a flag. The Forward+ tonemap pass gets the debug view in its 16 spare push-constant bytes (112→128 bytes) with view 1 = grayscale (round-trip proof) and view 2 = false-color luminance. |
| `aeb9d19` | Metal ray queries | done | `drivers/metal/*`: BLAS (triangle `MTLPrimitiveAccelerationStructureDescriptor`) and TLAS (`MTLInstanceAccelerationStructureDescriptor` with indirect 72-byte instances that reference each BLAS by `MTLResourceID`). Builds run in their own `MTLAccelerationStructureCommandEncoder`; TLAS builds `useResources` the live BLASes. All acceleration structures sit in one residency set on the main queue. Acceleration-structure uniforms work in argument buffers (`gpuResourceID`) and direct binding. `SUPPORTS_RAY_QUERY` = `supportsRaytracing` + macOS 15 + argument buffers. Ray-tracing pipelines (SBTs) stay unsupported on Metal. |
| `86f0e9f` | RD + SPIRV-Cross | done | `RD::_tlas_build` accepts an empty hit-SBT range for ray-query-only TLAS instances. Vendored `thirdparty/spirv-cross/spirv_msl.cpp` gives `SPIRType::AccelerationStructure` a buffer-type argument slot in the argument-buffer padding lookup, so ray-query shaders translate to MSL. |
| `9cea4f8` | REALISM.md | done | Patch table, switches, verification, ray-query usage. |
| `92bd312` | Metal AS formats + RD | done | BLAS vertex formats beyond float3: `R16G16B16A16_UNORM`→`UShort4Normalized`, `R8G8B8A8_UNORM/SNORM`→`UChar4/Char4Normalized`. Godot stores compressed mesh positions as unorm16 inside the surface AABB, and 671 of the house's surfaces failed without this. `RD::acceleration_structure_is_valid(RID)`, because RD frees a BLAS together with its mesh buffers. |
| `6392079` | Measurement | done | `Realism.set_stat/get_stats` (renderer counters) and `set_frame_profiling(on)/get_frame_profile()` (RS frame profile: `{name, gpu_msec, cpu_msec}`, times from the frame start). |
| `4b8775d` | RT sun shadows | done | Feature `rt_shadows`, Forward+ only (see **RT shadows** below). |
| `f0e95ae` | Metal GPU timestamps | done | The stock Metal driver zero-fills every timestamp, so all GPU times read 0 on macOS. Apple GPUs sample counters only at encoder (stage) boundaries, so a timestamp is a 4-byte blit fill in its own encoder, after a barrier on all prior queue stages; its end-of-encoder sample goes into an `MTLCounterSampleBuffer`. Results are in ns. `REALISM_NO_GPU_TIMESTAMPS=1` restores the zeros. RealismRT stats gain `rt_width/rt_height`. |
| `06e4916` | REALISM.md | done | Patches up to f0e95ae, RT shadows design. |
| `a1a7956` | RT shadows | done | Penumbra-aware denoise: the trace also returns blocker distance × sun angle as a penumbra width in pixels, and the à-trous taps get a Gaussian weight with sigma = that width (`rt_denoise_scale`; 0 = the old geometric-only filter). On thin sun streaks the penumbra goes from 3.70 px to 1.42 px (Cycles: 2.02). |
| `3a2d6ff` | Metal GPU timestamps | done | Each timestamp first drains prior work with an MTLEvent signal and wait; without it, under automatic hazard tracking a section read ~0 ms. This costs a GPU drain per timestamp, but only while profiling or measuring. |
| `eedb738` | RT shadows | done | Masked surfaces (alpha-tested or discarding) become non-opaque BLAS geometry, and each candidate hit runs an alpha program on the interpolated UV. Program 1 is texture alpha (StandardMaterial3D, the app's foliage shader); program 2 is the perforated-sheet holes. UVs and indices are read back once per surface. In the house: 176 masked surfaces, 328k triangles, 13 textures, 0 unrecognised. |
| `e9da7c1` | RT shadows | done | `rt_normal_bias` defaults to 3 mm (was 2 cm); the 2 cm offset blacked out sun streaks on the slat wall and sheer. Adds a debug blocker probe: `rt_probe_x/y` params → `rt_probe_*` stats, mapped to a node by `godot/tools/rt_probe.gd`. |

**Switches** (each defaults to off, which is stock behaviour):
- **Project settings:** `rendering/realism/{proof_pass,rt_shadows,rt_reflections,rt_gi}` (bool), `rendering/realism/debug_view` (0 none, 1 proof grayscale, 2 false-color luminance).
- **Environment** (overrides the settings, for test scripts): `REALISM_FEATURES=proof_pass,rt_shadows` (or a bitmask), `REALISM_DEBUG_VIEW=2`, `REALISM_PARAMS="name=value,..."`.
- **Script:** `Engine.get_singleton("Realism")`, with `set_feature_enabled(feature, on)`, `set_debug_view(view)`, `set_param(name, value)`, `get_status()`.

**Verification** (numbers in `docs/realism-poc/metrics.csv`):
- **Unpatched fork vs stock:** 0 re-imported files; shot pixel diffs inside the stock run-to-run noise (pixels >8 levels off ≤0.18%); identical walk tests (architect 8/13, S2 12/12, S4 11/11).
- **Ray queries:** `godot/tools/rt_query_test.gd`. On the M5 it builds 251 BLAS (416,570 triangles) + TLAS; one ray per pixel agrees with physics raycasts through the same triangles to within 1 cm on 99.92% of pixels (median 0.0007 mm).
- **Scaffold round trip:** proof-pass and debug-view shots (see the journal).

**RT shadows** (`rt_shadows`, commit `4b8775d`), modelled on UE's ray-traced shadow mask:
- **Scene.** When the flag is on, `RendererSceneCull` hands every visible shadow-casting mesh instance in the scenario to the renderer (`realism_set_rt_instances`), including off-screen ones. It skips the reflection-probe passes.
- **BLAS and TLAS.** `RealismRT` (`renderer_rd/forward_clustered/realism_rt.{h,cpp}`) builds one BLAS per opaque triangle surface directly on the mesh's GPU position stream. Compressed positions are unorm16 in the surface AABB, and their decode is folded into the instance transform. BLASes are cached by vertex/index buffer and rebuilt when RD has freed them. The TLAS (capacity a power of two, ≥64) is rebuilt when the instance hash changes, i.e. when anything moves or the set changes. Stale BLASes are dropped after 600 frames. Alpha-pass and alpha-scissor surfaces are skipped, so foliage casts no RT shadow yet.
- **Mask passes.** Three compute passes in `effects/realism_rt_shadows.glsl` run after the pre-opaque work and need the depth/normal-roughness prepass, which the flag forces on.
  1. Trace: rays toward a point on the sun disc, with half-angle `acos(1-size)/2` from the light's angular distance (fallback `rt_sun_angle_deg`), IGN + golden-ratio sampling, `rt_spp` rays per pixel and `rt_normal_bias`.
  2. Temporal accumulation: reprojection with the previous camera, depth rejection, 3×3 clamp, `rt_temporal_alpha`.
  3. Edge-aware à-trous: steps 1, 2 and 4 (depth + normal weights).
- **Opaque pass.** The opaque pass reads the mask (set 1 binding 37, scene flag bit 8) as the shadow of the first directional light with `shadow_opacity > 0`, in place of its shadow map. Other lights keep their shadow maps.
- **Limits.** Single view only (no XR) and Forward+ only. Mobile and Compatibility are untouched.
- **Area lights.** Not yet: AreaLight3D (LTC) visibility is the next step.
- **Masked surfaces** (`eedb738`): alpha-tested and discard materials trace through holes and leaves. Blended ones (glass, sheers, curtains) let the sun through, while the opaque pass still shades them with the shadow map. A discard shader with no recognised program is traced opaque and counted in `rt_masked_unknown`.
- **Params** (`Realism.set_param` or `REALISM_PARAMS`): `rt_spp` (1), `rt_normal_bias` (0.003 m), `rt_temporal_alpha` (0.15), `rt_sun_angle_deg` (0.6), `rt_denoise_scale` (1; 0 = geometric filter), `rt_probe_x`/`rt_probe_y` (-1; debug).
- **Stats** (`Realism.get_stats()`): `rt_instances`, `rt_tlas_instances`, `rt_blas_count`, `rt_blas_built`, `rt_skipped_surfaces`, `rt_masked_surfaces`, `rt_masked_unknown`, `rt_masked_triangles`, `rt_masked_textures`, `rt_tlas_rebuilt`, `rt_scene_update_cpu_ms`, `rt_frames`, `rt_width`, `rt_height`, `rt_probe_*`.
- **Measured** on an M5 at `e9da7c1`, living_sun, uncapped, exclusive GPU. Scored against direct-sun Cycles (no neighbours).
  - **GPU cost:** the RT section takes 3.5 ms at 1280×720 with 1 spp, 5.4 ms with 4 spp, and 10.1 ms at 1920×1080. The directional shadow map (3.7 ms) is still rendered, for the transparent pass.
  - **Moving furniture** (40 meshes, TLAS rebuilt every frame) adds 0.47 ms GPU. Scene-update CPU goes from 0.51 ms to 0.68 ms.
  - **Accuracy:** over 17 regions of 4 views, sunlit IoU is 0.702 with RT vs 0.682 with the shadow map; FLIP 0.222 vs 0.218; mean penumbra error 3.17 px vs 3.19 px.
  - **Biggest wins:** the kitchen floor patch (IoU 0.36 → 0.76) and the living-room sheer (0.78 → 0.86).
  - **Loss:** the dining patch (0.71 → 0.56). The probe traces it to 1 mm self-hits on the coplanar floor/plinth, and to a door leaf that the shadow map leaves out.
  - **Full-frame FLIP** is the same within ±0.007.
  - **Walk tests** with RT on: architect 20/20, S2 20/20, S4 19/19.
- **Caster set differs from the shadow map.** Godot's shadow map only takes casters on the camera's visible layers and the light's `shadow_caster_mask`; RT takes every caster in the scenario. The app hides other floors through the camera cull mask, so RT shades with geometry (soffits, door leaves) that the shadow map skips. This is still open: match Godot (a layer filter) or stay physical (all casters, as in Cycles).
- **GPU cost.** The profile markers `Realism RT Shadows` → `Realism RT Shadows End` bracket it; `godot/tools/rt_perf.gd` measures it in the app.

**RT GI** (`rt_gi`, Q3 stage 1): a DDGI probe volume (Majercik et al. 2019/2021; RTXGI weighting), Lumen-like dynamic diffuse GI on the RT scene.
- **Shared scene.** `RealismRT::update_scene()` builds BLASes, the TLAS and the masked-surface buffers once per renderer frame, for any RT feature. The scene cull hands instances over when `rt_shadows` or `rt_gi` is on. `get_tlas_sources()` says what each TLAS instance is (instance, surface, geometry key, resolved material).
- **BLAS format fallback.** When `blas_create` refuses the compressed unorm16 positions (an optional AS vertex format on Vulkan, for the S24), the surface is read back once, decoded to float3 and built from its own vertex buffer (`rt_blas_decoded`). Failures are cached and not retried every frame.
- **Volume.** `RealismGI` (`renderer_rd/forward_clustered/realism_gi.{h,cpp}`, `effects/realism_gi.glsl`) holds:
  - a probe grid over the house (`ddgi_min_*`/`ddgi_max_*`, `ddgi_spacing`);
  - an octahedral irradiance atlas (6×6 texels + border, RGBA16F) and a distance atlas (14×14 + border, mean and mean², RGBA16F, because Metal has no read-write RG16F);
  - per-probe data (relocation offset, active state, RGBA32F);
  - a ray image.
- **Passes**, before the opaque pass, once per frame:
  1. Trace: one thread per (ray, probe), a closest hit through the TLAS, with masked surfaces running their alpha programs. A hit is shaded as albedo × (directional lights with an RT shadow ray + the last frame's volume at the hit, for multi-bounce). A miss reads the sky radiance map × the IBL exposure normalization. Backfaces store −0.2·t.
  2. Irradiance blend: cosine weights, hysteresis 0.97, faster adaptation on big changes, spike clamp.
  3. Distance blend: pow(cos, 50) weights.
  4. Relocation and classification, from the first `ddgi_fixed_rays` (a fixed spherical-Fibonacci set): a probe is moved out of walls (offset ≤ 0.45 cell) and marked inactive when it's inside geometry or has nothing within one cell.
- **Hit data.** A per-TLAS-instance record buffer holds an albedo estimate, a two-sided flag, the normal matrix and an offset into a triangle-normal buffer. The triangle normals are geometric normals (Godot winds front faces clockwise), computed once per surface on the CPU from a read-back, at most `ddgi_readbacks_per_frame` surfaces per frame, and stored as octahedral snorm16.
- **Albedo** comes from material parameters:
  - the app's `house.gdshader` (by mode: texture mean × tint with its HSV/contrast, limewash base, tile colours, linen);
  - `foliage.gdshader` (texture × `albedo_mul`) and `perforated.gdshader`;
  - StandardMaterial3D (albedo × texture mean × (1 − metallic)).
  
  Texture means are taken in linear from a ≤64 px mip. Other shaders count as `gi_materials_unknown` (grey 0.5).
- **Shading.** In the Forward+ scene shader, set 1 bindings 38–41 (the atlases, probe data and parameter UBO) and scene flag bit 9 replace `ambient_light` before the AO multiply, for every instance without a baked lightmap; lightmap-capture (SH probe) instances count as unbaked. Sampling: 8 probes, trilinear × wrap backface weight × Chebyshev visibility, crushed below 0.2, normal and view bias. Coverage fades to the original ambient one cell outside the grid. Reflection-probe captures sample the volume without updating it.
- **Not yet:**
  - emissive surfaces and omni/spot/area lights at hits (sun and sky only);
  - lightmaps read at hits (the baked plan's walls are lit by sun + bounce in the trace);
  - specular from the volume;
  - blended (glass) surfaces, which are not in the TLAS.
- **Two modes (design; hybrid not built yet).**
  - **(a) Full dynamic, the default:** every probe is updated (round-robin with `ddgi_update_div`). Hits are shaded with the sun, the sky and multi-bounce from the volume.
  - **(b) Hybrid, for a frozen layout baked static-only** (movable furniture excluded, sun kept real time: the app's `sun_realtime: true`). Each piece fits the current passes without a rewrite:
    1. **Hits on baked surfaces.** A hit on a lightmapped surface reads its lightmap, the baked sky and bounce light, so the lightmap serves as a radiance cache and multi-bounce isn't needed. The real-time sun with an RT shadow ray is added as now. Needs:
       - lightmap RID, slice and UV scale/offset in `RealismRTInstance` (the scene cull already has them per instance), and from there in the GI record;
       - a per-surface UV2 read-back next to the triangle normals;
       - the lightmap texture arrays bound to the trace (`LightStorage::lightmap_get_texture`).
       
       Records without a lightmap keep the multi-bounce path.
    2. **Probe update list.** The trace, blend and relocate passes map a dispatch slot to a probe through `slot_probe()`. That becomes an index buffer built on the CPU:
       - mode a: all probes, round-robin;
       - mode b: only the probes within one cell of a non-lightmapped (dynamic) instance's AABB, plus a slow refresh of the rest.
       
       Frozen probes stay valid for sampling.
    3. **Moving objects darkening the bake.** Lightmapped receivers keep their lightmap ambient (the DDGI override skips them), multiplied by an RT AO / contact-shadow term. That's a screen-space ray-query pass, short rays against the TLAS of dynamic instances only (TLAS instance mask bit), bound like the RT shadow mask and applied where lightmapped ambient is finalized. This is the same pass as contact shadows (R19).
  - **Import pipeline needs for hybrid:**
    - a static-only bake (furniture flagged as movable and left out);
    - sky + bounce only in the maps, with the sun real time;
    - lightmap UV2 kept on the runtime meshes, which is already the case.
    
    No new data format: the existing LightmapGIData arrays are sampled as they are.
- **Params:** `ddgi_min_x/y/z` (−1.5, −0.3, −0.4), `ddgi_max_x/y/z` (19.8, 10.8, 5.7), `ddgi_spacing` (0.75), `ddgi_spacing_y`, `ddgi_rays` (128), `ddgi_fixed_rays` (32), `ddgi_hysteresis` (0.97), `ddgi_update_div` (1: every probe every frame), `ddgi_sky_gain` (1), `ddgi_sky_lod` (0), `ddgi_bounce_gain` (1), `ddgi_gain` (1), `ddgi_normal_bias` (0.04), `ddgi_view_bias` (0.12), `ddgi_shadow_bias` (0.02), `ddgi_max_distance` (100), `ddgi_min_frontface` (0.2 × spacing), `ddgi_backface_threshold` (0.25), `ddgi_change_threshold` (0.25), `ddgi_brightness_threshold` (4), `ddgi_relocate`/`ddgi_classify`/`ddgi_shadows` (1), `ddgi_readbacks_per_frame` (256), `ddgi_stats_every` (0; N = read back probe states every N frames).
- **Stats:** `gi_probes`, `gi_grid_x/y/z`, `gi_probes_updated`, `gi_rays`, `gi_records`, `gi_geometries`, `gi_triangles`, `gi_readbacks`, `gi_pending`, `gi_materials`, `gi_materials_unknown`, `gi_textures`, `gi_normal_agree` (geometric vs authored vertex normals on the first surfaces: the winding check), `gi_update_cpu_ms`, `gi_frames`, `gi_inactive`/`gi_relocated` (with `ddgi_stats_every`), `rt_blas_decoded`.
- **GPU cost:** profile markers `Realism RT GI` → `Realism RT GI End`; `godot/tools/rt_perf.gd --feature=rt_gi`. Capture configs: `rt_gi`, `rt_gi_ssil`, `rt_gi+fills` in `godot/tools/realism_capture.gd`.

**RT shadows without the shadow map** (Q3 stage 1, plan #1):
- **Skip.** With `rt_shadows` on and exactly one shadowed directional light, its shadow-map passes are skipped. Stat `rt_shadow_map_skipped`; `rt_shadow_map=1` keeps the map for A/B. Every pass then gets the sun's visibility by ray tracing:
  - the opaque pass reads the RT mask;
  - non-opaque passes (glass, sheers) trace one ray query toward a jittered point on the sun disc, in the fragment shader (scene flag bit 10). TAA resolves the noise. Masked geometry is traced as opaque there.
  
  The opaque pass also stops sampling the shadow map for that light (it used to compute it, then overwrite it with the mask).
- **Fragment ray queries** come from the `REALISM_RAY_QUERY` general define of the Forward+ scene shader. It's set at init on ray-query devices when `rt_shadows` is on at startup, or with `REALISM_PARAMS scene_ray_query=1`.
  - The define gates the extension and set 1 binding 42 (the TLAS, or a one-triangle dummy). No other variant or device carries ray-query types.
  - GL_EXT_ray_query needs GLSL 4.60, so ShaderRD raises those fragment stages from 450 to 460.
  - **SPIRV-Cross (MSL) fixes:** an argument-buffer slot holding a TLAS that a stage doesn't use (the vertex stage) looped forever in the padding pass, then padded as a pointer to an acceleration structure, which Metal rejects. It now pads with a `uint*`.
- **Not handled:** volumetric fog loses sun shadows when the map is skipped. Fog is off in the app; plan #19.
- **Debug:** `REALISM_DUMP_MSL_DIR=<dir>` writes the MSL of every shader that fails to compile on Metal.

**RT reflections** (`rt_reflections`, plan #14, first version):
- **Trace.** `RealismGI::render_reflections` (`effects/realism_rt_reflections.glsl`) traces one GGX VNDF sample per pixel. It runs at full resolution, or half (`rt_refl_trace_scale` ≤ 0.75 → 2×2 jitter). Only pixels up to `rt_refl_max_roughness` (0.5) are traced.
- **Hit lighting** uses the GI records:
  - albedo × (directional lights with an RT shadow ray + the DDGI volume at the hit);
  - the sky's blurred light instead, without `rt_gi`.
  
  Misses read the sky at a roughness lod.
- **Filtering.** A temporal pass (depth-aware upsample, reprojection, 4×4 clamp; mirrors keep a shorter history), then 2 roughness-scaled à-trous steps.
- **Composite.** The opaque pass mixes the result into the indirect specular after SSR, by its weight (set 1 binding 43, scene flag bit 11). The capture token `rt_refl` also turns SSR off.
- **Params:** `rt_refl_trace_scale` (1), `rt_refl_max_roughness` (0.5), `rt_refl_temporal_alpha` (0.12), `rt_refl_denoise_scale` (1), `rt_refl_normal_bias` (0.01), `rt_refl_max_distance` (100), `rt_refl_sky_gain`, `rt_refl_sky_max_lod` (6).
- **Stats:** `rtr_width`/`rtr_height`/`rtr_frames`.
- **Markers:** `Realism RT Reflections Trace/Temporal/Denoise`.

**GI cost controls:**
- The fixed (relocation) rays are traced, and relocation runs, only every `ddgi_relocate_every` frames (4), plus every frame for the first 30 after a reset.
- The distance blend skips rays below cos 0.6.
- The GI section is split into `Realism RT GI Trace/Blend/Relocate` markers.

**Short-range RT AO** (`rt_ao`, feature 4, plan #10):
- **Trace.** `RealismGI::render_ao` (`effects/realism_rt_ao.glsl`) casts cosine rays of `rt_ao_radius` (0.6 m) from the depth and normal buffers. Traversal is opaque, and occlusion falls off as (1 − (t/r)²).
- **Filtering.** Temporal reprojection with a 3×3 clamp, then 2 edge-aware à-trous steps.
- **Composite.** It is min()'d into the scene shader's `ao` after SSAO (set 1 binding 44, scene flag bit 12). That also darkens lightmapped ambient, which is the hybrid mode's moving-object occlusion hook. The capture token `rt_ao` turns SSAO off.
- **Params:** `rt_ao_radius`, `rt_ao_spp` (1), `rt_ao_temporal_alpha` (0.1), `rt_ao_normal_bias`, `rt_ao_power`.

**Presets:**
- `realtime_high`:
  - `rt_shadows`, `rt_gi`, `rt_trace_scale=0.5`;
  - **upscaler:** `upscaler=4`, FSR1 with TAA kept on, at `upscale_scale=0.67`, applied to the viewport by the app's `scripts/realism_gi.gd`. The other codes are 1 = MetalFX temporal, 2 = FSR2, 3 = MetalFX spatial. Committed in `997a11f`, together with stage 2's denoise budget. The evidence:
    - **Turn test** (2F hall slats): TAA + FSR1 0.67 has a worst step of 0.087, against 0.14–0.16 for TAA alone (stage 0). FSR2 at 0.67/0.85 shimmers 2.5× more than TAA (median change 0.012 vs 0.005).
    - **Cost:** FSR1 0.67 is the cheapest mode, 10.9 ms vs 14.1 ms for TAA (stage 0, 9-view mean).
    - **MetalFX temporal** is opt-in only. On the M5, one launch hung the GPU with fence timeouts and aborted after ~14 min on an "ANE inference operation failed" (stage 2). That may be collateral from an RT boot hang with the same timing, which both RT hang guards now target.
    - **FLIP vs Cycles** is the same in every mode (±0.003).
    - **Hang gate:** 60 launches, FSR1 and MetalFX spatial alternating; in progress.
  - **GI:** 96 rays, update_div 2 with near radius 4 m, 1.0 m spacing. That's ~2 ms at 1080p; FLIP is S2 0.445, S4 0.527;
  - BLAS scratch release.
- The `rendering/realism/preset` project setting selects a preset. REALISM_PRESET or `--realism-preset` replace it, and explicit features or params override it.
- **The app's macOS default** (`godot/project.godot`: `rendering/realism/preset.macos="realtime_high"`, since 2026-11-20 ~16:35) makes every fork run on macOS use `realtime_high`. Stock Godot and Android ignore it.
  - **Opt out:** `REALISM_PRESET=none` (or `--realism-preset=none`, `ccf59da`) clears the preset's features and every param, its upscaler included. Any other env preset replaces only the feature mask, and the project preset's params stay.
  - **Gates passed:** 72 uncontended launches with 0 hangs and 0 fence timeouts (stage 1: 52/52 on `0a3b5b0`; stage 2: 20/20 on `8a8d09e`). The 8 contended launches during Cycles renders recovered. The motion gate (turn test, TAA + FSR1) passed too.

**Writing a ray-query shader:** GLSL with `#extension GL_EXT_ray_query : require`, `uniform accelerationStructureEXT tlas` bound as `RenderingDevice.UNIFORM_TYPE_ACCELERATION_STRUCTURE`, and opaque geometry (`ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT`). Leave instance `hit_sbt_range` empty. `rayQueryGetIntersectionInstanceCustomIndexEXT` returns the instance `id`.
