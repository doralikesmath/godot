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
- **Params** (`Realism.set_param` or `REALISM_PARAMS`): `rt_spp` (1), `rt_normal_bias` (0.02 m), `rt_temporal_alpha` (0.15), `rt_sun_angle_deg` (0.6).
- **Stats** (`Realism.get_stats()`): `rt_instances`, `rt_tlas_instances`, `rt_blas_count`, `rt_blas_built`, `rt_skipped_surfaces`, `rt_tlas_rebuilt`, `rt_scene_update_cpu_ms`, `rt_frames`, `rt_width`, `rt_height`.
- **GPU cost.** The profile markers `Realism RT Shadows` → `Realism RT Shadows End` bracket it; `godot/tools/rt_perf.gd` measures it in the app.

**Writing a ray-query shader:** GLSL with `#extension GL_EXT_ray_query : require`, `uniform accelerationStructureEXT tlas` bound as `RenderingDevice.UNIFORM_TYPE_ACCELERATION_STRUCTURE`, and opaque geometry (`ACCELERATION_STRUCTURE_GEOMETRY_OPAQUE_BIT`). Leave instance `hit_sbt_range` empty. `rayQueryGetIntersectionInstanceCustomIndexEXT` returns the instance `id`.
