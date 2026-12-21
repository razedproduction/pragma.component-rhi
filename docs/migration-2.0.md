# Migration to pragma_rhi 2.0: consumer rework ledger

Consumers (renderer, ui, engine, editor, profiler, audio, physics, platform, runtime)
stay pinned to `pragma_rhi 1.2.0` until their own migration milestone. Compatibility with
the 1.x facade may break on the way to 2.0 (owner decision of 2026-12-21: RHI first,
consumers wait), but **every break and every new requirement is written here in the same
commit as the change**: the RHI change and its decision, the affected consumers, the exact
rework, and how to verify it. The coordinator rejects a break without an entry.

Each entry: **ID**, **Change** (RHI change, DECISIONS and CHANGELOG references), **Affects**,
**Rework**, **Verify**, **Status** (`open` until the consumer migrates).

## Known items carried from the V5 plan

| ID | Affects | Rework | Verify | Status |
|---|---|---|---|---|
| L-01 renderer shaders | renderer | Replace WGSL with Slang, SPIR-V only; drop the 511-line WGSL preprocessor and port about 37 entry points. Native admits only reviewed modules until V5b (L-10). | renderer pipelines built on the native provider; `views_pick` | open |
| L-02 backend requests | renderer, ui, engine examples | Replace `VULKAN\|DX12` backend requests and WARP CI jobs with Vulkan-only; DX12 is removed at V6. | examples run on Vulkan; CI without WARP | open |
| L-03 pass timing | renderer M8 | Per-pass timestamps through `PassTimes` (#47, #48). | renderer M8 timing tests | open |
| L-04 timing source | profiler P3 | Read GPU timing through `PassTimes`. | profiler P3 | open |
| L-05 audio | audio A6/A7 | Devices and `CommandGraph` surfaces; compute through the native translator when V5 lands. | audio A6/A7 | open |
| L-06 physics | physics M9 | Tick N to N+1 coupling harness on the compute API. | M9 harness | open |
| L-07 platform and runtime | platform, runtime | Window contract of #49; surfaces. | platform and runtime presentation tests | open |
| L-08 pins | engine, editor | Move the 1.x pins to 2.0 after the consumer migrations. | workspace build with one resolved RHI | open |

## V5a entries (native resources, bindings, compute translator)

### L-09 Native `create_shader_module` accepts reviewed modules only

- **Change.** On the native provider `create_shader_module` takes `ShaderSource::SpirV`
  words that equal a reviewed registry binary byte for byte (`TrustedModule`) and returns the
  new `RhiError::UntrustedShader` for anything else, including WGSL. Null and wgpu are
  unchanged. DECISIONS #53, #54.
- **Affects.** Every consumer that selects the native provider with WGSL or its own SPIR-V
  (renderer, ui, engine examples). Today they run wgpu or Null, so nothing breaks until they
  request `Provider::Native`.
- **Rework.** Keep wgpu for WGSL until L-01 and V5b. Compute consumers use the registry
  modules (`TrustedModule::named`, `words()`, `interface()`) or wait for V5b.
- **Verify.** `native_admits_only_registered_modules` in `tests/compute.rs` (hardware).
- **Status.** open.

### L-10 General shader admission is V5b

- **Change.** The registry is a reviewed table (`integer`, `reduce`, `scanblock`, `scanadd`,
  `particle`); there is no general Slang admission.
- **Affects.** Renderer and any consumer with its own kernels.
- **Rework.** Add a kernel to the registry through a review (source, args, reflection, SPIR-V
  review in `docs/architecture.md`) in this repository, or wait for V5b.
- **Verify.** `tools/package_slang.py` reproduces every registry binary.
- **Status.** open.

### L-11 Native provider scope: buffers and compute only

- **Change.** Native now creates buffers (with `STORAGE`, `UNIFORM`, `INDIRECT` usage), bind
  group layouts, bind groups, pipeline layouts and compute pipelines, runs buffer copies,
  clears and compute passes. Textures, views, samplers, render pipelines and render commands
  still return `NativeUnsupported`. Native bind group layouts accept buffer bindings only;
  empty layouts are rejected. There are no push constants (the facade has none). Native
  compute pipelines are created synchronously when the job is prepared, so
  `compile_compute_pipeline` does not run off thread on native.
- **Affects.** Consumers that mix textures with compute on native: renderer, ui.
- **Rework.** Keep graphics on wgpu until V5c/V6; use uniform buffers instead of push
  constants for compute parameters; use dynamic uniform offsets for per-dispatch values.
- **Verify.** `tests/compute.rs`; `tests/headless.rs` still expects `NativeUnsupported` for
  samplers.
- **Status.** open.

### L-12 `ComputePass::dispatch_workgroups_indirect` (additive)

- **Change.** New method on every provider. Needs `BufferUsages::INDIRECT`, an offset that is
  a multiple of 4, and 12 bytes inside the buffer. GPU-produced counts are **not clamped**:
  producers must stay within `Limits::max_compute_workgroups_per_dimension`.
- **Affects.** Physics and any GPU-driven producer.
- **Rework.** None required; new code must bound counts itself.
- **Verify.** `null_rejects_binding_mismatches`, `native_rejects_binding_mismatches`,
  `native_matches_the_cpu_oracle` (indirect variants).
- **Status.** open.

### L-13 New `RhiError::UntrustedShader` (additive, `#[non_exhaustive]`)

- **Change.** A new error variant.
- **Affects.** Consumers that match `RhiError` exhaustively with a wildcard-free `match`.
- **Rework.** Add a catch-all arm or handle the variant.
- **Verify.** Workspace build of the consumer against 2.0.
- **Status.** open.

### L-14 Null does not execute shaders

- **Change.** Null validates and accepts the same compute programs as native but runs no
  kernel; transfers are byte exact. Results from compute are available only on native and
  wgpu.
- **Affects.** Physics M9 and any test that expects computed values on Null.
- **Rework.** Compare computed values on native (or wgpu) against the CPU oracle; use Null
  for API and ordering tests only.
- **Verify.** `null_runs_the_same_program` vs `native_matches_the_cpu_oracle`.
- **Status.** open.

### L-15 Native resource lifetimes and limits

- **Change.** Native set layouts, pipeline layouts and pipelines are deduplicated and live as
  long as the device (at most 256 of each); bind groups hold a private descriptor pool each
  (at most 4096 live). Exceeding a limit is an error, not a fallback. A global memory barrier
  precedes every data-moving command (no per-range tracking).
- **Affects.** Consumers that create many distinct pipelines or groups per frame.
- **Rework.** Reuse groups across frames; bind per-dispatch values through dynamic offsets.
- **Verify.** `native_destroy_while_pending`.
- **Status.** open.
