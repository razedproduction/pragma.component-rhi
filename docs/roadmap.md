# pragma.component-rhi roadmap

The principle, as in pragma.core and pragma.component-ecs: **a vertical slice before breadth**.
A small headless example should run through device → resources → pipeline → commands recorded on
the frame graph → readback as early as possible, and every later milestone is verified on it.

Legend: ✅ done · 🚧 in progress · 📋 planned

| Milestone | Version | Essence | Status |
|---|---|---|---|
| M0 | 0.0.1 | Repository foundation | ✅ |
| M1 | 0.1.0 | Instance, devices and resources; the null backend | ✅ |
| M2 | 0.2.0 | Shaders, bind groups, pipelines | ✅ |
| M3 | 0.3.0 | Command recording on the pragma.core frame graph, vertical slice | ✅ |
| M4 | 0.4.0 | Surfaces, frames in flight, uploads, deferred destruction | ✅ |
| M5 | 0.5.0 | Hardening: golden images, fuzz, benches, semver | ✅ |
| M6 | 1.0.0 | Stable API, publication | ✅ |

---

## M0 — Foundation ✅

- [x] Workspace, edition 2024, pinned toolchain, MSRV 1.88, strict lints (no panics)
- [x] `deny.toml`, `layers.toml`, `tools/audit_workspace.py`
- [x] CI: Windows + Linux, fmt, clippy, test, doc, MSRV, deny, audit
- [x] `pragma_rhi` skeleton with `RhiError`, depending on `pragma_core` 1.x
- [x] Docs: README, architecture, roadmap, DECISIONS, CONTRIBUTING, CHANGELOG
- [x] **Decision:** wgpu as the backend, hidden behind own types (DECISIONS #8)

## M1 — Instance, devices, resources (0.1.0) ✅

- [x] Add `wgpu`; audit its tree on both targets (`cargo deny`, `tools/audit_workspace.py`); every
      accepted exception recorded in `DECISIONS.md` (#11: none was needed)
- [x] **Decision:** handle model — generational ids, explicit destruction (DECISIONS #9)
- [x] **Decision:** backend seam — an enum over {wgpu, null} (DECISIONS #10)
- [x] `Instance` → `Adapter` enumeration (with info and limits) → `Device`, headless; the wgpu
      queue stays inside the device until submission (M3)
- [x] Null backend: same validation and handle rules as wgpu, no GPU, deterministic, with a
      device-memory budget for out-of-memory tests
- [x] `Buffer`, `Texture`, `TextureView`, `Sampler` with typed descriptors; descriptors validated
      against the device's limits before reaching the backend → `RhiError`
- [x] Device loss and out-of-memory reported as `RhiError`, never a panic or an abort
      (`Device::simulate_device_loss` for recovery tests)
- [x] Property tests: handles against a naive `HashMap` oracle (create / destroy / stale use)

## M2 — Shaders and pipelines (0.2.0) ✅

- [x] Shader modules from WGSL and SPIR-V, parsed and validated by `naga` in `pragma_rhi` on every
      backend → `RhiError::Shader` with the source location; handed to wgpu as naga IR. SPIR-V is
      translated and validated like WGSL rather than passed through raw, which would need
      `unsafe` (DECISIONS #13)
- [x] Bind group layouts, bind groups, pipeline layouts, validated against WebGPU's rules and the
      device's limits; dependents pin what they reference (DECISIONS #14)
- [x] Render and compute pipelines; the shader interface (bindings, vertex inputs, color
      targets, inter-stage locations, workgroup size) checked against the descriptor →
      `RhiError::ShaderInterface`; a per-device pipeline cache keyed by the descriptor
- [x] Pipeline compilation off the frame thread on the pragma.core executor's blocking pool
      (`compile_*` → `poll_*` / `wait_*`)

## M3 — Commands and the vertical slice (0.3.0) ✅

- [x] **Decision:** recording is plain data, validated as a whole at submission (DECISIONS #15)
- [x] **Decision:** the null backend keeps resource contents and executes transfers
      (DECISIONS #16)
- [x] Command encoders, render and compute passes, copies; recorded in parallel as frame-graph
      tasks (`CommandGraph`), submitted in the graph's topological order
- [x] Resource access declared per recording task, so conflicting recordings without an order
      fail at build time (pragma.core `GraphError::AmbiguousOrder`)
- [x] Submission-time validation: handles, usages, alignments and ranges, attachments, pipeline
      and bind group compatibility, dynamic offsets, draw ranges against vertex and index
      buffers, late `min_binding_size` checks, usage scopes → `RhiError::InvalidCommand`
- [x] Queue writes; buffer and texture readback (`read_buffer`, `read_texture`)
- [x] Example `rhi_sim`: offscreen render + compute, readback, an image hash identical on 1 and N
      workers and on the null and software backends where they overlap (copies, clears)

## M4 — Frames (0.4.0) ✅

- [x] **Decision:** fences, frames in flight and deferred destruction (DECISIONS #17)
- [x] **Decision:** surfaces behind `raw-window-handle`, swapchain textures as table textures
      (DECISIONS #18)
- [x] **Decision:** a bounded staging belt, async uploads and async readback (DECISIONS #19)
- [x] Surfaces from `raw-window-handle` (the crate opens no windows), swapchain configure / acquire
      / present, resize and out-of-date handling; a null surface for headless tests; checked
      locally against real windows on Vulkan, D3D12 and WARP
- [x] Frames in flight: fences (`SubmissionIndex`, `poll` / `wait`), per-frame resources
      (`PerFrame`), a bounded frame latency (`begin_frame` / `end_frame`); the null backend's
      `latency` keeps submissions in flight for tests
- [x] Upload ring (staging belt) with a memory bound and recycling, async uploads through
      pragma.core's blocking pool, asynchronous buffer and texture readback
- [x] Deferred destruction: buffers and textures freed only after the submissions that may use
      them retired
- [x] Example `rhi_sim` runs on frames, the belt and async readback with unchanged hashes

## M5 — Hardening (0.5.0) ✅

- [x] **Decision:** golden images as exact hashes per software adapter (DECISIONS #20)
- [x] Golden-image suite on software adapters (WARP, lavapipe) in CI: example `rhi_golden`, seven
      scenes (raster rules, blending, depth and culling, MSAA resolve, sampling with indexed and
      instanced draws, viewport and scissor, sRGB, compute), `--bless`, `--dump`
- [x] Fuzzing of descriptor validation, handle operations and transfers against oracles shared
      with proptest (`fuzz/`, `tests/common`, DECISIONS #21)
- [x] Benchmarks (`criterion`): resource churn, command recording, submission (DECISIONS #23);
      bench gate in PRs (DECISIONS #24)
- [x] Device-loss recovery tests on the null backend (DECISIONS #22)
- [x] `cargo-semver-checks` in CI against the PR base; version 0.5.0 (DECISIONS #25)

## M6 — 1.0 (1.0.0) ✅

- [x] **Decisions:** the API review — no renames, `#[non_exhaustive]` on growing enums and output
      structs, plain descriptors (DECISIONS #27), `pub use pragma_core` (#28), embedding
      documentation in the crate docs (#29), 1.0.0 directly with only `pragma_rhi` published (#30)
- [x] API review, rustdoc with examples on every public type and the main methods, "Semver
      guarantees" and "Integrating into an engine" sections in the crate docs with a compiled
      renderer skeleton (resize, device-loss recovery)
- [x] crates.io metadata: version 1.0.0, `publish` enabled, the crate's own README and LICENSE,
      `documentation`; `cargo package -p pragma_rhi` verified
- [ ] Release: the tag `v1.0.0` and `cargo publish -p pragma_rhi` (the owner)

### 1.2.0 publication (2026-12-20)

- Published [pragma_rhi 1.2.0](https://crates.io/crates/pragma_rhi/1.2.0)
  from `ef35181` with owner approval after a locked dry run. The release
  supports BC1–7 and ASTC 4×4 LDR through explicit device feature requests.
- Downloaded the package through Cargo. Its SHA-256 matched the registry index,
  `d1c51c668f7082c3419f03ce102a778902160fe4f9ae21df544780100b597542`.
  All 22 Rust files under `src` matched the reviewed checkout. No Git tag
  or push accompanied publication.

### Renderer M2 upstream review — local 1.2.0 candidate (2026-12-20)

- Range `a8954d3..91372e2` on `codex/rhi-renderer-m2`. Decision #33 adds
  `DeviceFeatures`, adapter queries and opt-in requests, enabled feature queries,
  `UnsupportedFeatures`, BC1–7 and ASTC 4×4 LDR. Existing device descriptors and
  requests keep their behavior. No dependencies or unsafe code added.
- Creation checks feature flags, dimensions and usage. Copies and null storage
  account for physical blocks at each mip. The device test exercises BC1, BC7
  sRGB and ASTC 4×4 UNORM on null and whichever local adapters expose them,
  including two layers and sub-block mips. Hardware coverage is conditional.
- Windows fmt, strict Clippy, workspace all-feature tests and docs, null rhi_sim,
  Rust 1.88 all targets and doctests, workspace audit (warnings), deny and
  semver-checks against a8954d3 passed (202 checks). Local WARP matched 6/7.
  Both a8954d3 and 91372e2 returned `3bd4194f04d5e1fe` for textured vs CI
  `c444e5d6d946a6f1`. No baseline edits.
- Linux, lavapipe, fuzz and the PR benchmark gate remain unverified. Review
  the ASTC block subset and physical copy convention before release. No tag,
  push or publication. Renderer adoption needs an owner-approved release.

### 1.1.0 publication (2026-12-19)

- Published [pragma_rhi 1.1.0](https://crates.io/crates/pragma_rhi/1.1.0)
  from `fe5510f` with owner approval after a locked dry run.
- Downloaded the package through Cargo and verified its SHA-256 against the
  registry index, `8b7107f61f1bed9b72cfc78c81e9757ec2779f0f4e7b1bc6498d93065c40504a`.
  Compared all 48 files with the candidate below. Only the commit identifier
  in `.cargo_vcs_info.json` changed. No Git tag or push accompanied publication.

### Local 1.1.0 release candidate (2026-12-19)

- Branch `codex/rhi-renderer-m1`, range `e88c387..63fd409`. Decision #32.
  Version and workspace pin updated, including both lockfiles. The first
  package check exposed yanked serde, serde_core and serde_derive 1.0.229.
  Both lockfiles now resolve 1.0.230. No additional public API changes.
- `cargo package --locked -p pragma_rhi` verified 48 packaged files from
  `63fd409`. SHA-256 of the local archive:
  `068dbe72488f6d25557d6601064de0db2acead7e7df483139d7b8c46ea891463`.
- Windows checks passed fmt, workspace Clippy, 108 tests and 156 doctests,
  rustdoc, Rust 1.88 all targets and doctests, deny and audit. Null rhi_sim
  matched on 1 and 8 workers. Semver against tag v1.0.0 passed all 202
  applicable checks, with 58 skipped. No new GPU or Linux baseline run.
- Renderer launcher `dead725` selected local 1.1.0 and ran fixed_shape_clear
  against both checkout and unpacked package. One passed, zero ignored per
  run. Zero process allocations or reallocations on 1 and 4 workers over
  16 warm null clears. No renderer minimum change. Publication and tagging
  remain with the owner.

### Post-1.0 review — reusable recording for renderer M1 (2026-12-19)

- Branch `codex/rhi-renderer-m1`, range `1f0ef4e..a812ed3`. Additive API in
  decision #31. No release, tag, or change to the published version.
- `CommandGraph::record_into` drains previous buffers into topologically
  ordered task slots. A task clears old commands, resets the error flag,
  refreshes a changed label and reuses the first render pass storage.
  Failed recordings leave the output empty. `Device::submit_ref` accepts a
  borrowed slice and shares the original submission validation and upload
  recovery logic. No GPU handle is kept alive by recording storage.
- The validation path keeps one attachment, operation and batch inline.
  The null backend retains one row of clear texels. Larger workloads can
  still allocate. The recording benchmark includes the reusable eight-task
  variant. No throughput claim.
- Tests exercise repeated submissions, changing task labels, empty output on
  failure and recovery. Renderer `4d3ebef` with this checkout measured zero
  allocations and reallocations over 16 warm null clears with either 1 or 4
  workers, counting all threads. The published 1.0.0 path allocated 208 times
  over the same 16 frames. Reproduce in the renderer with
  `python tools/check_m1_alloc.py ../pragma.component-rhi`.
- Windows checks passed fmt, Clippy on all targets and features, tests,
  rustdoc, Rust 1.88 all targets and doctests, deny, workspace audit and
  semver-checks against 1f0ef4e (229 checks passed). Null rhi_sim matched
  on 1 and 8 workers. The new benchmark ran in test mode. No timed bench
  gate, Linux, lavapipe or fuzz runs locally.
- WARP rhi_golden exited with a mismatch for textured only. Local hash
  3bd4194f04d5e1fe versus CI c444e5d6d946a6f1. An archived build of
  1f0ef4e produced exactly the same seven scene hashes as a812ed3 on
  this host. Kept the CI baseline unchanged (#26).
- Open: choose the minor release for this API, then let the renderer raise
  its minimum version. Broader allocation guarantees need independent
  measurements of upload, draw, compute and driver paths.

---

## Out of scope

Windowing and input, the renderer itself (materials, meshes, scenes, lighting, a high-level
render graph), asset loading and texture/mesh formats, shader authoring beyond WGSL / SPIR-V
input, ECS integration, editor, the game loop (DECISIONS #1). Own native backends on `ash` /
`windows` are out of scope before 1.0 (DECISIONS #8). These belong to engines built on top.
