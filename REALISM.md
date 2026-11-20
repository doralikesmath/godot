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
| `0fdcdde` | Metal diagnostics | done | Command buffers that end in an error are reported on stderr (at most 16 per run); `GODOT_MTL_CB_ERRORS=1` adds each encoder's execution state and debug groups. Before this, a GPU fault showed only as endless fence timeouts. |
| `f5a8d26` | RT masked surfaces | done | Documented alpha contract (`realism_alpha_program` 1 texture / 2 holes, with `realism_alpha_*` / `realism_holes_*` parameters), so any project's discard shaders trace correctly. The old name detection is kept as a deprecated fallback. |
| `b7c58dd` | RT GI / reflections / AO | done | Reusable defaults: hit albedo from a generic parameter contract (`realism_gi_albedo` first), `ddgi_material_refresh_frames`, an auto-fit volume snapped to the spacing (stat `gi_source`), the ambient colour on misses without a sky, `ddgi_rotation_cycle`. Glass RT reflections (scene flag bit 13, bindings 45/46, `rt_glass_reflections`). DDGI in the transparent pass. Half-resolution RT AO (`rt_ao_trace_scale`). |
| `e4f0b11` | Metal ray queries | done | **The RT boot-hang fix.** Uniform sets with a TLAS binding no longer list every live BLAS in their resource-usage list. Those were raw pointers in a set that outlives BLASes, so each bind passed freed acceleration structures to `useResources` (NSZombie: `-[AGXG17GFamilyRayTracingAccelerationStructure retain]: message sent to deallocated instance`, after a `Caused GPU Hang Error` command buffer). BLASes stay resident through the AS residency set and are ordered by the TLAS build. |
| `00ccca0` | Stock fixes | done (off) | `engine_fixes`: the clearcoat reflection vector is now set without sky reflections (a code-confirmed stock bug). No measured gain (interleaved A/B), so it was taken out of `realtime_high` again. |
| `9833b5e` | Preset | done | `ddgi_specular=1` joins `realtime_high` (20-launch gate `gate_spec` clean; cost within noise). `Realism.clear_param` (tools undo a `set_param`). |
| `da03a16` | Fog fix | done | Volumetric fog's process uniform sets are rebuilt when the shadow textures change: the keep-the-map fallback (`rt_fog_shadows` = 0) bound a black stand-in forever (unshadowed fog). Also a stock bug. |
| `c4ef076` | Performance | done | Per-pass ray-query specialisation (`scene_rq_spec`): the opaque pass no longer carries the fragment ray-query code. Architect 1080p: 20.8 → 18.3 ms, 23.1 → 19.3 ms. `scene_ray_query=-1` (A/B). |
| `39818c6` | RT GI | done (off) | `ddgi_local_lights`: omni / spot / area lights light the GI volume (RT shadow ray per hit with 2). `rt_local_near` / `rt_local_cull` for local shadow rays. Night FLIP: test room 0.436 → 0.140, house 0.362 → 0.323. |
| `3086e43` | Fog | done (off) | `rt_fog_occlusion`: froxels the camera can't see get no sun (wall-straddling bleed). |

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
- **Alpha contract for masked materials** (any shader; read from the material's parameters or the shader's defaults):
  - `realism_alpha_program` = 1, texture alpha: `realism_alpha_texture` (the texture), `realism_alpha_channel` (0 = alpha, 1 = red), `realism_alpha_threshold` (0.5), `realism_alpha_uv_scale` / `realism_alpha_uv_offset` (Vector2, applied to UV);
  - `realism_alpha_program` = 2, round or square holes on a UV grid: `realism_holes_pitch`, `realism_holes_radius`, `realism_holes_square`.
  
  Without the contract, the old name detection still runs (deprecated): `pitch`/`radius`/`square` holes, `opacity_tex` + `has_opacity`, `albedo_tex` alpha, and StandardMaterial3D's `texture_albedo` with `alpha_scissor_threshold` (the last one is not deprecated).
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
- **Albedo** (what GI and reflection rays see at a hit) comes from material parameters, with no knowledge of particular shaders. In order:
  1. an explicit `realism_gi_albedo` parameter (Color or vec3; linear, unless the uniform is `source_color`). Any shader can declare it, or an app can set it with `RenderingServer.material_set_param`, for materials the rules below can't read;
  2. StandardMaterial3D / ORMMaterial3D: albedo × texture mean × (1 − metallic);
  3. any other shader: the first colour among `albedo`, `albedo_color`, `base_color`, `color`, `tint` (white if none) × the mean of the first texture among `texture_albedo`, `albedo_texture`, `albedo_tex`, `base_color_texture`, `main_texture` (white if none) × `albedo_multiplier` / `albedo_mul` (1);
  4. otherwise grey 0.5, counted in `gi_materials_unknown`.
  
  Texture means are taken in linear from a ≤64 px mip. Albedos are cached per material; `ddgi_material_refresh_frames` = N re-reads them every N frames (0 = never; texture means stay cached), for apps that change material colours at run time.
- **Volume box.** With `ddgi_bounds_set` = 1 the app sets it (`ddgi_min_x/y/z`, `ddgi_max_x/y/z`, for example a building's own AABB). Otherwise it auto-fits: the union of the RT instances' world AABBs, leaving out anything larger than `ddgi_auto_max_extent` (30 m) on a side (ground planes, terrain), grown by 0.25 m and snapped outward to `ddgi_spacing`. It is recomputed when the TLAS changes; thanks to the snap, an object moving near the edge only moves the volume when it crosses a whole cell. Setting `ddgi_bounds_set` back to 0 returns to auto-fit. Stat `gi_source`: 1 = app box, 0 = auto-fit.
- **Misses without a sky.** When the environment has no sky radiance map, rays that miss (GI and reflections) return the environment's ambient colour × energy, not black.
- **Indoor specular** (`ddgi_specular`, 0–1, default 0; **1 in `realtime_high` since `9833b5e`**). With `rt_gi` on, SDFGI is off and Godot's specular falls back to the open sky, which washes rooms out unless the project disables sky reflections. With `ddgi_specular` = 1, the sky's specular (for instances without a lightmap) is occluded by the volume. Visibility = volume irradiance / blurred sky radiance in the reflection direction: 1 outdoors, which keeps the sharp sky. The occluded part is filled with the volume's irradiance in that direction (the room, blurred). Reflection probes, SSR and RT reflections still apply on top. Cost: one extra volume sample and one sky texel per pixel.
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
- **Params:** `ddgi_bounds_set` (0 = auto-fit), `ddgi_min_x/y/z` (0), `ddgi_max_x/y/z` (1), `ddgi_auto_max_extent` (30 m), `ddgi_max_probes` (16384), `ddgi_spacing` (0.75), `ddgi_spacing_y`, `ddgi_rays` (128), `ddgi_fixed_rays` (32), `ddgi_hysteresis` (0.97), `ddgi_update_div` (1: every probe every frame), `ddgi_sky_gain` (1), `ddgi_sky_lod` (0), `ddgi_bounce_gain` (1), `ddgi_gain` (1), `ddgi_normal_bias` (0.04), `ddgi_view_bias` (0.12), `ddgi_shadow_bias` (0.02), `ddgi_max_distance` (100), `ddgi_min_frontface` (0.2 × spacing), `ddgi_backface_threshold` (0.25), `ddgi_change_threshold` (0.25), `ddgi_brightness_threshold` (4), `ddgi_relocate`/`ddgi_classify`/`ddgi_shadows` (1), `ddgi_readbacks_per_frame` (256), `ddgi_stats_every` (0; N = read back probe states every N frames), `ddgi_near_radius` (4 m: probes this close to the camera update every frame), `ddgi_relocate_every` (4), `ddgi_material_refresh_frames` (0), `ddgi_rotation_cycle` (0 = a fresh random ray rotation every frame; N = N fixed rotations in turn. Measured with no effect on the turn-test pops, 44–48 vs 42–46: kept as an option, not in a preset).
- **Stats:** `gi_source`, `gi_probes`, `gi_grid_x/y/z`, `gi_probes_updated`, `gi_rays`, `gi_records`, `gi_geometries`, `gi_triangles`, `gi_readbacks`, `gi_pending`, `gi_materials`, `gi_materials_unknown`, `gi_textures`, `gi_normal_agree` (geometric vs authored vertex normals on the first surfaces: the winding check), `gi_update_cpu_ms`, `gi_frames`, `gi_inactive`/`gi_relocated` (with `ddgi_stats_every`), `rt_blas_decoded`.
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
- **Glass and other transparent surfaces** (plan #14, scene flag bit 13): the screen-space trace only sees opaque pixels, so blended surfaces trace their own mirror ray in the fragment shader (ray query, opaque traversal). That happens when the scene shader has ray queries, the GI records exist (built by `rt_gi` or `rt_reflections`), and either `rt_reflections` is on or `rt_glass_reflections` = 1. The second lets glass reflect the scene without the full-screen RT reflection pass. A hit is lit as albedo × (sun with a shadow ray + DDGI irradiance, or the ambient colour without `rt_gi`); a miss reads the sky. It replaces the indirect specular up to roughness 0.3, fading out by 0.5. Hit data: set 1 bindings 45 (GI records) and 46 (triangle normals). On the house this makes the S2 planter visible through the bedroom glass: FLIP S2 0.487 → 0.449, architect 0.327 → 0.318; the living-room turn test goes from 33 to 44 pops (glass reflections moving with the view).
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
- **Half resolution** (plan #10): `rt_ao_trace_scale` ≤ 0.75 traces one pixel of each 2×2 block per frame (rotating over 4 frames). The temporal pass upsamples it depth-aware (bilinear over the nearest traced texels, 4×4 clamp range) before the history blend. Stats `rtao_width`/`rtao_height`.
- **Params:** `rt_ao_trace_scale` (1), `rt_ao_radius` (0.6 m), `rt_ao_spp` (1), `rt_ao_temporal_alpha` (0.1), `rt_ao_normal_bias` (0.005), `rt_ao_power` (1).

**Stock shader fixes** (`engine_fixes` = 1, default off, in no preset; scene flag bit 14). These fix bugs in stock 4.7.2 shader code that a stock project would hit too:
- **Clearcoat reflection vector.** The Forward+ scene shader set `cc_ref_vec` only inside the sky-reflection branch. With `reflected_light_source` disabled (or no sky), reflection probes sampled the clearcoat lobe along a zero vector, which gave a bright, wrong reflection on every clearcoat surface. An interleaved A/B (b28, architect, each config twice between repeated bases) shows no gain: ext_front 0.213 → 0.220 (worse), bed02_window, kitchen_gloss and living_sun within 0.001. So it stays off and isn't in any preset. An earlier "0.220 → 0.196" was a capture-order artifact: a terrazzo column darkens later in every capture run, whatever the config.
- **Glow at zero intensity:** not a bug. In additive, screen and softlight modes, glow at intensity 0 leaves the frame unchanged (stock and fork, |mean| ≤ 0.6 levels, capture noise). MIX mode uses `glow_mix` as its intensity, so intensity 0 doesn't turn it off; set `glow_mix` = 0 or disable glow. No engine change.

**RT final gather** (`ddgi_gather` = 1, plan #18 first version; needs `rt_gi` and the normal-roughness prepass, which `rt_shadows` forces on). A Lumen-style screen-space final gather on top of the DDGI world cache:
- **Trace.** The RT reflection shader's `GATHER` variants: one cosine-distributed ray per traced pixel, at half resolution by default (`rt_gather_trace_scale` 0.5: one pixel of each 2×2 block, rotating over 4 frames). Rays are `rt_gather_cells` × the probe spacing long (1; or `rt_gather_distance` m). A hit is lit like a reflection hit: albedo × (directional lights with an RT shadow ray + the DDGI volume at the hit). A miss reads the DDGI volume at the ray's end, facing along the ray: the world cache is the far field.
- **Filtering.** Depth-aware upsample + reprojection + 4×4 clamp (`rt_gather_temporal_alpha` 0.1), then 3 à-trous steps (1, 2, 4 px; depth and normal weights; `rt_gather_denoise` 0 = off).
- **Composite.** Replaces the DDGI ambient of opaque pixels (set 1 binding 47, scene flag bit 15); transparent passes keep the per-pixel DDGI sample.
- **Params:** `ddgi_gather` (0), `rt_gather_trace_scale` (0.5), `rt_gather_cells` (1), `rt_gather_distance` (0 = cells), `rt_gather_temporal_alpha` (0.1), `rt_gather_denoise` (1), `rt_gather_normal_bias` (0.01 m). Stats `rtg_width`/`rtg_height`/`rtg_frames`. Markers `Realism RT Gather Trace/Temporal/Denoise`.
- **Measured:** see "Wave 3 measurements" below.

**RT shadows for local lights** (`rt_local_shadows` = 1, plan #20 first version; q3-engine4: with `ddgi_local_lights` = 2 a net FLIP gain on both scenes at night, test room 0.166 → 0.139, house 0.323 → 0.295, but still off in presets for its cost with many shadowed lamps, see below). Omni, spot and area lights with shadows enabled get one fragment ray query toward a jittered point on the light instead of their shadow map, in the opaque and transparent passes (scene flag bit 16; `realism_rt_local_visibility` in the scene shader). The point is jittered over a disc of radius `light_size` (omni / spot) or over the area light's rectangle; TAA resolves the noise. Traversal is opaque, so fixtures that shouldn't block their own lamp (bulbs, shades) need `cast_shadow` off, as with shadow maps. Needs the ray-query scene shader (`rt_shadows` at startup, or `scene_ray_query=1`). The lights' shadow maps are no longer redrawn while they are traced (see "Local shadow-map skip"). A light still needs an atlas slot to be shadowed at all (the positional atlas holds 88 by default).

**Local lights in the GI volume** (`ddgi_local_lights`, `39818c6`; addon `RealismSettings.local_lights_in_gi`). Lumen lights its surface cache with every light; the DDGI hits used to see only the sun and the sky, so at night the volume was dark (CC0 test room 0.35×, house 0.66× the Cycles luminance).
- **Lights:** `RendererSceneCull` hands every visible omni / spot / area light of the scenario to the renderer (on- and off-screen, like the RT instances; `realism_set_gi_lights`). `RenderForwardClustered` converts them with the clustered renderer's energy rules (`_update_light_buffers`: physical units, exposure normalisation) times the light's indirect energy; bake mode "disabled" keeps a light out of GI, as for SDFGI / VoxelGI / lightmaps. One 96-byte record per light, world space, in a storage buffer (set 1 binding 13).
- **Hit shading** (`realism_gi.glsl`, `local_lights_radiance`): Lambert with the cluster's falloffs (window × distance^-attenuation, spot cone rim); omni / spot lights are spheres of radius `light_size` (no 1/d² blow-up inside a shade); area lights are a point at their centre with the emitter's cosine, the distance kept above half the rectangle.
- **Modes:** 1 = every light unshadowed (range falloff only; light goes through walls and floors); 2 = shadow rays: per hit, `ddgi_local_rays` (default 1) lights are picked in proportion to their unshadowed contribution and each gets one RT shadow ray toward a jittered point on it; the estimate (sum of contributions × visibility / pick probability) is unbiased, and the probes' hysteresis averages the noise. Lights without shadows stay unshadowed.
- **Measured** (e4b3, kit night variants, FLIP vs Cycles, interleaved; luminance ratio vs Cycles in brackets): CC0 test room night 0.436 (0.35) → mode 1 0.161 (0.88) → mode 2 0.140 (0.92); house night (architect, 105 lamps, `--night-physical`) 0.362 (0.66) → mode 1 0.507 (1.58: leaks) → mode 2 0.323 (0.95). Cost by day (architect, 1080p): GI trace +0.1 ms.
- **Near the fixture:** `rt_local_near` (m) stops local shadow rays that far short of the light (a shadow map's near plane); `rt_local_cull` = 1 ignores triangles facing the receiver (what a shadow map drawn from the light back-face culls; Godot winding from the GI records' normals; two-sided materials always block). Both live in `DDGIParamsData.local` and apply to the GI shadow rays and to `rt_local_shadows` (which therefore needs `rt_gi` running for them). On the house, `rt_local_cull` lets light through single-sided geometry (GI night 0.390 vs 0.323).

**Per-pass ray-query specialisation** (`scene_rq_spec`, default 1, `c4ef076`). With `REALISM_RAY_QUERY` every scene-shader pass carried the fragment ray-query code (sun visibility of transparent receivers, `rt_local_shadows`, glass reflections), although the opaque pass reads the RT sun mask. On the M5 those registers alone made the opaque pass 1.7× slower. Three specialisation bits (`packed_1` bits 6–8: `realism_rq_sun`, `realism_rq_local`, `realism_rq_glass`) say which ray queries a pass runs, and its specialised pipelines drop the others (the ubershader keeps them all while a pipeline compiles). Opaque pass: sun only on a frame without the RT mask, local only with `rt_local_shadows`; transparent pass: the features on that frame. `scene_rq_spec` = 0 restores the old behaviour; `scene_ray_query` = -1 at startup builds the scene shader without ray queries (the sun's map is drawn again; A/B only).
- **Measured** (architect, 1080p output, `realtime_high`, `frame_budget --sweep`, 3 rotated runs per config in one session): living_sun 20.81 → 18.26 ms (opaque 9.49 → 5.79), bed02_window 23.08 → 19.33 ms (opaque 8.43 → 4.93, transparent 4.96 → 4.30). With one bit for all three (e4b3) the transparent pass stayed at 5.3 ms on bed02. Without any ray query (scene_ray_query=-1) the opaque pass is 5.4 / 4.9 ms but the sun map costs 5.1–5.7 ms.

**DDGI leak guards** (wall–ceiling corner leaks, plan "Finishing the queue" 1.9):
- `ddgi_behind_weight` (default 1 = off): probes behind the shaded surface's own plane are faded to this weight over a quarter cell. RTXGI's wrap term still gives them 20 %, and at a corner that's a probe above the roof slab or outside the wall, lit by the sun.
- `ddgi_normal_bias_rel` / `ddgi_view_bias_rel` (0 = use the absolute `ddgi_normal_bias` 0.04 / `ddgi_view_bias` 0.12 m): the sampling biases as fractions of the smallest probe spacing.

- `ddgi_behind_outdoor` (0 = off; `dbc235f`+`ceacbf6`): the behind-plane fade only for "outdoor" probes. The relocation pass counts the fixed rays that escape to the sky; an active probe whose escape fraction exceeds this value gets state 2, and `ddgi_behind_weight` then fades only those probes (above a roof slab, outside a wall). Indoor probes keep RTXGI's wrap weighting. Addon: `RealismSettings.probe_leak_guard_outdoor`.

**RT sun shadows in volumetric fog** (`rt_fog_shadows`, plan #19, `dbc235f`). With the sun's shadow map skipped (`rt_shadows`), Godot's volumetric fog used to sample a directional shadow atlas that was never drawn, so it lost its sun shafts. Now:
- **Trace.** The fog's density pass (one thread per froxel) traces one ray per froxel and frame toward a jittered point on the sun disc (the same disc as the scene shader), for the first shadowed directional light. The froxel position (Godot's Halton jitter) and the disc point change every frame, and the fog's own temporal reprojection averages them: soft shafts at the froxel grid's resolution (`rendering/environment/volumetric_fog/volume_size`, `volume_depth`). Opaque traversal (masked surfaces block as opaque).
- **Binding.** The fog process shader gets the `REALISM_RAY_QUERY` general define under the same condition as the scene shader (ray-query device, `rt_shadows` on at startup or `scene_ray_query=1`); set 2 holds the TLAS (or the dummy TLAS) in the density variants. Compute stages with that define are compiled as GLSL 4.60 (ShaderRD) and dumped by `REALISM_DUMP_SHADER_DIR`; the density variants pass `spirv-val` for Vulkan 1.2 / SPIR-V 1.4 and the fork's re-spirv (3 ray-query ops each).
- **Params:** `rt_fog_shadows` 1 (default: trace when the sun's map is skipped) / 2 (trace even when the map is drawn, A/B) / 0 (keep drawing the sun's shadow map while volumetric fog is on); `rt_fog_max_distance` (2000 m). Stat `rt_fog_shadows_traced`. Addon: `RealismSettings.fog_rt_shadows`.
- **Local lights in fog** still sample the positional shadow atlas, so the local shadow-map skip below is off while volumetric fog is on.
- **Kit:** the `fog` config option fills a box with the same fog in Godot (a `FogVolume`) and Cycles (Volume Scatter); the test room's `fog` variant scores it.
- **Measured** (q3-engine3, ceacbf6, CC0 test room, fog box 0.05/m, g 0.5, tr_window + tr_room, interleaved): `rt_fog_shadows` 1 = 0.520 / 0.513; 0 (map kept) = 0.788 / 0.786 / 0.797; the previous build 66bdec8 (map skipped, nothing traced: the room fills with sunlit fog) 0.793; stock 4.7.2 0.591. Images: docs/realism-poc/artifacts/2026-11-21/e3-visuals/tr_window__fog_rt_shadows_sheet.jpg.
- **Keep-map fallback fixed** (`da03a16`): `rt_fog_shadows` = 0 scored like unshadowed fog because the fog's process uniform sets were built once, while the directional shadow atlas didn't exist yet (the RT sun skipped it), and kept the black stand-in texture: depth 0, every froxel lit. They are now rebuilt when a shadow texture changes (a stock bug too, for a shadowed light added after the fog starts).
- **Wall bleed:** `rt_fog_occlusion` = 1 (`3086e43`, default 0) traces one more ray per froxel, from the froxel sample toward the camera; if it's blocked, the sample is inside or behind geometry and gets no sun, so the sunlit outside half of a wall-side froxel no longer bleeds into the room through the volume's trilinear filtering.
- **Measured (q3-engine4, e4b6, interleaved ×2):** CC0 test room fog: map kept (fixed) 0.346 (was 0.73–0.79), RT 0.342, RT + `rt_fog_occlusion` 0.328; house (new kit variant `fog_architect`: a fog box in the living room, Cycles reference of living_sun) 0.453 / 0.454 / 0.456, stock 0.516. Cost at 1080p: occlusion ±0.1 ms (within noise); the map fallback +0.3–0.5 ms over RT. `rt_fog_occlusion` stays off (a gain on the test room only). The house fog renders at 0.44× the Cycles luminance: the fog gets no sky or bounce light (open item 3).
- **Open:** (3) the fog gets no sky or bounce light (Cycles lights it through the window): inject the DDGI volume as the fog's ambient term. Blender 5 exits with code 70 when a second view renders with the fog box in one session: render fog references one view per run.

**Local shadow-map skip** (`rt_local_shadows`, `dbc235f`). While the renderer traces positional shadows (`rt_local_shadows` = 1, ray-query scene shader, a TLAS, no volumetric fog, not a reflection-probe pass), `RendererSceneCull` keeps each shadowed omni / spot / area light's atlas slot (its shadow data needs one) but doesn't redraw its shadow map. Dirty lights stay dirty and a reallocated slot is marked dirty, so the maps are drawn again as soon as tracing stops. `rt_local_shadow_maps` = 1 keeps drawing them (A/B). Stat `rt_local_shadow_maps_skipped`. Godot caches positional shadow maps of static scenes, so the saving shows when lights or casters move.

**Boot robustness** (the transparent-pass watchdog hang, q3-engine2, 2026-11-21):
- `rt_blas_builds_per_frame` (128; 0 = no limit): at most N new BLASes per frame. A scene's first RT frame used to build every surface's BLAS in one command buffer, together with the frame and the GI volume's first full update; the rest wait (not cached) and join the TLAS in later frames. Stat `rt_blas_deferred`. Boot profile (b34, S2, 720p): the frame where the house appears had one 168 ms section after the transparent pass (the BLAS burst lands there); every other boot frame stays under 50 ms.
- `rt_tlas_ring` defaults to 4 (below).
- **Evidence so far:** the hang is intermittent (~1 in 20 launches) and lands in the first frames after boot, with "Render 3D Transparent Pass" executing. A Cycles render running alongside doesn't raise it (10 stock + 10 fork launches under Cycles: 0 errors on both). It follows other GPU jobs ending (a kit capture, a killed process, a killed Cycles render): every hang today was the first Godot launch after one. `rt_tlas_stress=1` + ring 0 vs 4: vsync on 1/8 vs 0/8, vsync off at 1080p 0/10 vs 1/10 (that one in the first frame, before BOOT ready). So the cross-frame TLAS race is not the (only) cause; the ring stays on as a correctness guard. The 100-launch gate on 441b24a (budget + ring) decides the macOS default.

**Wave 3 measurements** (q3-engine2, M5, 1280×720, `realtime_high`, kit captures with interleaved configs and repeated bases; FLIP vs Cycles, lower is better):
- **Leak guards** (b34 = 4c940e5; test room with `ddgi_specular=1`): bases at positions 1/4/8 score 0.337/0.356/0.377 (the base itself drifts worse during a run). `ddgi_normal_bias_rel/view_bias_rel` 0.1/0.3 + `ddgi_behind_weight` 0.05 at positions 5/9: 0.336/0.329 (ceiling region 0.29–0.32 → 0.23–0.25, corner region 0.37 → 0.32–0.33; the bright wall–ceiling streaks are gone: docs/realism-poc/artifacts/2026-11-21/e2-visuals/tr_room__corner_leak__sheet.jpg). `behind_weight` 0.01: 0.319. **House S2** (bed02 + dining; bases 0.4134 / 0.4134 after the first-position 0.4306): every guard variant is slightly worse, +0.003 to +0.009. Architect: the capture hung (see Boot robustness). **Not in a preset**: a clear gain on the test room, a small loss on S2. Use them for scenes whose probes sit near thin slabs or the outside (rooms modelled as thin boxes, probe grid aligned with walls).
- **`ddgi_specular`**: test room 0.537 → 0.349 (separate launches; stage 1, b31); house S2 (interleaved, b31, preset none + rt_gi + rt_shadows): bed02 0.442/0.445 vs 0.442/0.441, dining 0.498/0.503 vs 0.502/0.499: neutral (the house already turns sky reflections off indoors). The architect A/B hung twice. Not in `realtime_high` yet; the addon exposes it (`RealismSettings.indoor_specular_occlusion`).
- **`rt_glass_reflections`** (#14): turn test (living, architect) 27 / 31 pops without, 41 / 40 with; worst step 0.177–0.179 vs 0.174–0.183 (the arch-door step is not fixed). FLIP gains as in stage 1 (bed02 −0.025, S2 dining −0.024). Not in `realtime_high`: more pops, worst step unchanged.
- **Gather (`ddgi_gather`, #18)** (66bdec8, interleaved, the first-position config excluded): test room 0.3416 → 0.3190 (corners 0.272 vs 0.330; expfit 0.259 → 0.243), S2 0.4147 → 0.4180 (bed02 −0.014, dining +0.020; expfit 0.402 → 0.388), architect 0.3515 → 0.3565 (living_sun +0.017). With the energy difference removed it helps all three scenes, but the house already renders at 0.5–0.7× the Cycles luminance and the gather darkens it a little more. `rt_gather_cells` 2 is worse everywhere; 0.5 on the test room 0.311 (one run). Cost at 1080p output: +3.9 ms frame (gather passes 3.0 ms; architect living_sun 21.5 → 25.4 ms). **Not in `realtime_high`.**
- **`rt_local_shadows` (#20)**: test room at night (2 lamps; kit `keep_lamps` now reaches the capture tool, the earlier night A/B had the lamps off): 0.4691 → 0.4639 (tr_window −0.016), cost within noise (12.9 vs 12.8 ms). House at night (architect, `--night-physical`, 105 shadowed lamps, 3 views): 0.3640 → 0.4253, bed01 0.303 → 0.459: rays toward lamps inside shades or recessed cans hit the fixture (opaque traversal), which blacks out the ceiling above the wardrobe, and the night scene is already 0.55–0.79× the Cycles luminance because lamps don't light the GI volume. **Not in `realtime_high`.** Next: ignore occluders within a fixture distance of the light (a shadow-map-like near plane) and add local lights to the DDGI hit lighting.
- **Leak guards, second round** (ceacbf6, interleaved ×2): guard A (bias_rel 0.1/0.3 + behind_weight 0.05) / guard B (A + `ddgi_behind_outdoor` 0.25): test room (base with `ddgi_specular`) 0.3257 → 0.3275 / 0.3152; S2 0.4153 → 0.4185 / 0.4185; architect 0.3497 → 0.3507 / 0.3502. Restricting the fade to outdoor probes keeps a test-room gain but S2 stays +0.003. **Not in `realtime_high`.**
- **`ddgi_specular`**: S2 0.4153 → 0.4118, architect 0.3497 → 0.3505 (neutral), test room 0.537 → 0.349: a net gain on both scenes, **proposed for `realtime_high`** (one line in `realism.cpp`: `ddgi_specular=1`). A build with it (scratchpad/e3/bins/godot_ceacbf6_spec) is in its 20-launch gate (scratchpad/e3/gate_spec.out); the preset change is committed only after a clean gate.

- **Caveat (q3-engine4):** until 2026-11-21 the kit's capture tool never undid `p:` tokens, so a param set by one config stuck into every later config of the same run. Interleaved house A/Bs that combined several `p:` tokens (q3-engine3's leak guards and the house `ddgi_specular` rows above) compared mixed configs. Fixed in `addons/realism/tools/capture.gd`; re-measured `ddgi_specular`: test room 0.552 → 0.340, S2 0.4177 → 0.4144, architect 0.3500 → 0.3508 (interleaved ×2, order 1 dropped). The test-room `ddgi_specular` gain and single-token A/Bs stand.

**TLAS ring** (`rt_tlas_ring` = N ≥ 2; default 4 since 0564bd8): every TLAS rebuild goes into the next of N TLAS objects, so a frame never rebuilds the TLAS that a frame still in flight is tracing (the suspected cause of the transparent-pass watchdog hangs: the transparent pass is the last TLAS reader of a frame, the next frame's in-place rebuild comes first in its command buffer). Refit is off in ring mode; every change is a full rebuild. `rt_tlas_stress` = 1 (diagnostics) forces a full rebuild every frame.

**Presets:**
- `realtime_high`:
  - `rt_shadows`, `rt_gi`, `rt_trace_scale=0.5`;
  - **upscaler:** `upscaler=4`, FSR1 with TAA kept on, at `upscale_scale=0.6` (0.67 until q3-engine4), applied to the viewport by the app's `scripts/realism_gi.gd`. The other codes are 1 = MetalFX temporal, 2 = FSR2, 3 = MetalFX spatial. Committed in `997a11f`, together with stage 2's denoise budget. The evidence:
    - **Turn test** (2F hall slats): TAA + FSR1 0.67 has a worst step of 0.087, against 0.14–0.16 for TAA alone (stage 0). FSR2 at 0.67/0.85 shimmers 2.5× more than TAA (median change 0.012 vs 0.005).
    - **Cost:** FSR1 0.67 is the cheapest mode, 10.9 ms vs 14.1 ms for TAA (stage 0, 9-view mean).
    - **MetalFX temporal** is opt-in only. On the M5, one launch hung the GPU with fence timeouts and aborted after ~14 min on an "ANE inference operation failed" (stage 2). That may be collateral from an RT boot hang with the same timing, which both RT hang guards now target.
    - **FLIP vs Cycles** is the same in every mode (±0.003).
    - **Hang gate:** 60 launches, FSR1 and MetalFX spatial alternating; in progress.
  - **GI:** 96 rays, update_div 3 (2 until q3-engine4) with near radius 4 m, 1.0 m spacing. That's ~2 ms at 1080p; FLIP is S2 0.445, S4 0.527;
  - BLAS scratch release.
  - `ddgi_specular=1` (since `9833b5e`).
  - **The 16.7 ms budget (q3-engine4):** `ddgi_update_div=3` (a third of the far probes per frame; those within 4 m still every frame), `rt_denoise_passes=2`, `upscale_scale=0.6` (FSR1 + TAA), and `ddgi_local_lights=2` (lamps light the GI volume). Gate `gate_e4b7`: 20/20 clean. Interleaved FLIP vs Cycles for the budget part: test room 0.362 → 0.352, S2 0.4142 → 0.4130, architect 0.3529 → 0.3480; turn test in `scratchpad/e4/q11.out`. Frame at 1080p output (sweep on c4ef076 with these params, 3 rotated runs): living_sun 18.1 → 14.3 ms, bed02_window 19.8 → 15.8 ms. Not changed: SSR and reflection probes (off would save 0–1.5 ms but costs FLIP: architect +0.005 / S2 +0.017). Left on the table (house-only): the 28 unshadowed day lamps (11 omni, 17 spot, 5–6 m range) cost 2–2.8 ms; transparent receivers' sun ray query 1.1–2.0 ms.
  - **Measured cost at 1080p output on the architect views (q3-engine3, 66bdec8, kit budget):** 21.5 ms (living_sun) and 23.6 ms (bed02_window): opaque 8.6–9.7 ms, transparent 2.1–4.8 ms, RT 3.5–3.9 ms. The preset is over the 16.7 ms budget on these views before any wave-3 feature.
  - **q3-engine4 (`c4ef076`, per-pass ray-query specialisation):** 18.26 ms (living_sun) and 19.33 ms (bed02_window); `noprof` (no per-pass timestamps) is within 0.3 ms of the profiled total. What is left (frame_budget sweeps, e4b6): day lamps (omni / spot, unshadowed, 5–6 m range; the app's style) 2.6–2.8 ms across opaque and transparent; transparent receivers' sun ray query 1.1–2.0 ms; reflection probes 0–1.5; SSR 0.1–1.1; `ddgi_update_div=3` −0.4 to −1.5; `rt_denoise_passes=2` −0.15 to −1.0; ddgi_local_lights=2 +0–0.4.
- The `rendering/realism/preset` project setting selects a preset. REALISM_PRESET or `--realism-preset` replace it, and explicit features or params override it.
- **The app's macOS default** (`godot/project.godot`: `rendering/realism/preset.macos="realtime_high"`, 2026-11-20 ~16:35 to 20:25) made every fork run on macOS use `realtime_high`. Stock Godot and Android ignore it. **It has been reverted:** two uncontended boot hangs (an 8a8d09e capture at 19:54 and a b22 frame budget at 20:05, all locks held) showed "BOOT ready" followed by endless "timeout waiting for fence", with no recovery. The GPU queue completed nothing, and the CPU waited on frame and transfer fences. The default returns only after a clean 100-launch gate under all three locks.
  - **Re-enabled 2026-11-21** after a clean 100-launch gate on 66bdec8 (TLAS ring, BLAS build budget, GPU-error AS rebuild; scratchpad/e2/gate_b37.out). Avoid heavy concurrent GPU jobs (e.g. Cycles) next to a fork session.
  - **Opt in:** `REALISM_PRESET=realtime_high` or `--realism-preset=realtime_high`.
  - **Opt out of a project preset:** `REALISM_PRESET=none` (or `--realism-preset=none`, `ccf59da`) clears the preset's features and every param, its upscaler included. Any other env preset replaces only the feature mask, and the project preset's params stay.
  - **Earlier gates:** 72 uncontended launches with 0 hangs (stage 1: 52/52 on `0a3b5b0`; stage 2: 20/20 on `8a8d09e`). So the hang is rare, about 2 in ~100 RT launches.
  - **Cause found and fixed (`e4f0b11`):** cached uniform sets kept raw pointers to BLASes that were later freed, and every bind passed them to `useResources`. Proof on b25 with `NSZombieEnabled=YES`: a GPU hang error on a command buffer right after boot, then a message sent to a deallocated `AGXG17GFamilyRayTracingAccelerationStructure` inside AGX `useResourcesCommon`. The default comes back after the 100-launch gate on the fixed build.
  - **Second mechanism, the watchdog:** under heavy outside GPU load (a Cycles render, or memory pressure from NSZombie runs), a frame's last big pass, "Render 3D Transparent Pass", can run past the Metal watchdog ("Caused GPU Hang Error"). After two such errors macOS ignores every submission from the process ("Ignored (for causing prior/excessive GPU errors)"), and that is the endless hang. On a quiet machine it didn't reproduce in 40 launches (30 plain boots, 10 NSZombie style swaps). **Avoid running heavy GPU jobs, such as Cycles renders, next to a fork session.** Every `rayQueryProceed` loop is capped at 256 steps as a guard.
  - **Diagnosis:** Metal command buffers that end in an error are now reported on stderr ("Metal: command buffer error …", at most 16 per run). With `GODOT_MTL_CB_ERRORS=1` the report also gives each encoder's execution state and its debug groups (RD labels), which names the faulting pass. The driver previously said nothing; a faulted queue showed up only as fence timeouts. `GODOT_MTL_CB_ERRORS=1` also turns on the RenderingDevice labels and writes them into every Metal encoder's label, so a report reads e.g. `encoder 47 affected '… > Render 3D Transparent Pass (L32) (Draw)'`.
  - **Experiment switches** (diagnostics only): `GODOT_MTL_DECLARE_BLAS=1` declares the live BLASes again whenever a uniform set with a TLAS is bound; the list is fresh at bind time, so it is never stale. Realism params `rt_alpha_rq=0` and `ddgi_transparent=0` switch off the transparent pass's sun ray query and its DDGI sampling.

**Writing a ray-query shader:** GLSL with `#extension GL_EXT_ray_query : require`, `uniform accelerationStructureEXT tlas` bound as `RenderingDevice.UNIFORM_TYPE_ACCELERATION_STRUCTURE`, and opaque geometry (`ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT`). Leave instance `hit_sbt_range` empty. `rayQueryGetIntersectionInstanceCustomIndexEXT` returns the instance `id`.
