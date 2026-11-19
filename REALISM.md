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

| Area | Status | What / why |
|---|---|---|
| Scaffold: `Realism` singleton + `rendering/realism/*` settings + debug views | planned | Feature switches for A/B against stock (flip a flag), and buffer debug views reachable from the app |
| Metal hardware ray queries (BLAS/TLAS, acceleration-structure uniforms, `SUPPORTS_RAY_QUERY`) | planned | The base for ray-traced shadows, reflections and GI on Apple GPUs (the UE5 analogue is the hardware RT behind Lumen) |

The equivalence of the unpatched fork build with stock, and each patch's verification, are recorded in `docs/realism-poc/`.
