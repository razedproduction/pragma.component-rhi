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
| M7 | 1.1.0 | Optional features, compressed formats, stencil/blend state, indirect commands, timestamps | ✅ |
| M8 | 1.2.0 | Compute and readback for simulation: completion per submission, readback ring, overridable constants, subgroups, render bundles, queue hint | 📋 |
| M9 | 1.3.0 | Sharing a device between components; compute-only devices for async compute; fault injection in the null backend | 📋 |
| — | 1.x | Later additions, each when its consumer needs it (ray queries, multi-draw-indirect, binding arrays, pipeline cache) | 📋 |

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

---

## Additions requested by the components (DECISIONS #31)

The components built on `pragma_rhi` record what they need from it in their own design
documents. This is the consolidated list: each row says who asked, where, and which release
answers it. Every item is additive (DECISIONS #27), so each release is a 1.x minor release.

| Addition | Requested by | Release | Decision |
|---|---|---|---|
| Optional device features (`Features`, `request_device_with_features`) | renderer §13 (M2) | 1.1.0 ✅ | #32 |
| BC and ASTC compressed texture formats | renderer §13 (M2) | 1.1.0 ✅ | #32 |
| `set_stencil_reference`, `set_blend_constant` | renderer §13 (M5) | 1.1.0 ✅ | #33 |
| `draw_indirect`, `draw_indexed_indirect`, `dispatch_workgroups_indirect` | renderer #28 (M6), audio A3, physics §3.4 | 1.1.0 ✅ | #34 |
| Timestamp queries: per pass, inside encoders and passes, non-blocking readback | renderer §13 (M8), audio A2, physics §3.4 | 1.1.0 ✅ | #35 |
| Completion per submission (`is_complete(SubmissionIndex)`), readback polling that never blocks | audio A5 | 1.2.0 | — |
| A bounded readback ring with a latency bound and timeouts | physics §3.4, fault-tolerance §3.6 | 1.2.0 | — |
| Pipeline-overridable constants (WGSL `override`) for quality tiers | physics §3.4 | 1.2.0 | — |
| Subgroup operations as an optional feature | audio A4, physics §3.4 | 1.2.0 | — |
| Render bundles | renderer #51 (M8) | 1.2.0 | — |
| Integer atomics on storage buffers (core WGSL; tests that the front end accepts them) | physics §3.4 | 1.2.0 | — |
| Large storage buffers and sub-allocation of one buffer by several users | physics §3.4 | 1.2.0 | — |
| Several compute-only devices per adapter, each with its own loss reporting (already possible; documented and tested) | audio A6 | 1.3.0 | — |
| Recording into another component's frame on a shared device; buffers shared with the renderer without readback | audio A7, physics §3.2 and §3.4 | 1.3.0 | — |
| Fault injection in the null backend (out of memory, readback timeout, pipeline failure; device loss exists) | physics fault-tolerance §3.6 | 1.3.0 | — |
| The null backend validates the new commands without running them | audio A8 | with each release ✅ | #37 |
| Acceleration structures and ray queries | audio A1, renderer §13 | after wgpu stabilizes them | #38 |
| Multi-draw-indirect (count), texture binding arrays | renderer §13 (after its 1.0) | later 1.x | — |
| Persistent pipeline cache across runs | renderer §13 (if first-run compilation shows) | later 1.x | — |
| Parallel wgpu encoding of a submission | renderer §13 (if its benchmarks show it) | later 1.x, no API change | — |
| Async compute: a queue hint on compute passes (no effect until wgpu has several queues) | physics §3.4, renderer §13 | 1.2.0 | #36 |
| Async compute: overlap through a compute-only device, measured on the benchmarks | physics §3.4 | 1.3.0 | #36 |
| A real second (async compute) queue | physics §3.4, renderer §13 | when wgpu exposes several queues | #36 |
| Executing compute shaders on the null backend | physics §3.4 | not taken | #37 |
| Variable-rate shading, mesh shaders | renderer §13 | when wgpu exposes them | — |

Sources: pragma.component-renderer `docs/architecture.md` §13 and DECISIONS #18, #28, #51;
pragma.component-audio `docs/gpu.md` §8 and DECISIONS #59; pragma.component-physics
`docs/solvers.md` §3.4 and `docs/fault-tolerance.md` §3.6.

## M7 — Features, state, indirect commands, timestamps (1.1.0) ✅

- [x] **Decisions:** the consolidated plan (DECISIONS #31), optional features and compressed
      formats (#32), stencil reference and blend constant (#33), indirect commands (#34),
      timestamp queries (#35); no second queue (#36), no shader execution on the null backend
      (#37), ray tracing after wgpu stabilizes it (#38)
- [x] `Features`, `Adapter::features`, `Adapter::request_device_with_features`,
      `Device::features`, `RhiError::MissingFeatures`; the null adapter reports every feature
- [x] BC1–BC7 and ASTC (LDR) formats: block-wise validation, copies, uploads, readback and null
      memory; `TextureFormat::block_dimensions`, `is_compressed`, `required_features`
- [x] `RenderPass::set_stencil_reference`, `set_blend_constant`
- [x] `draw_indirect`, `draw_indexed_indirect`, `dispatch_workgroups_indirect` with validation
      and usage scopes
- [x] `QuerySet`, pass timestamp writes, `write_timestamp` in encoders and passes,
      `resolve_query_set`, `BufferUsages::QUERY_RESOLVE`, `Device::timestamp_period`
- [x] Tests on the null backend and on lavapipe (`tests/features.rs`, `tests/indirect.rs`,
      `tests/queries.rs`); version 1.1.0

## M8 — Compute and readback for simulation (1.2.0)

For pragma.component-physics M9 (GPU foundation) and pragma.component-audio M9 (GPU
acceleration), and the renderer's M8 (render bundles).

- [ ] `Device::is_complete(SubmissionIndex)` and completion reported per submission without
      blocking (audio A5)
- [ ] A readback ring: a fixed number of slots per stream, one-tick-late results, and a
      timeout (in polls) after which a slot reports a typed error instead of waiting
      (physics §3.4, fault-tolerance §3.6)
- [ ] Pipeline-overridable constants on compute and render pipelines, part of the cache key
- [ ] `Features::SUBGROUP` and naga's subgroup operations in the shader front end
- [ ] Render bundles: recorded and validated once, executed in a pass each frame
- [ ] Tests that integer atomics (`atomicAdd`, `atomicMin`/`atomicMax`, compare-exchange) pass
      the front end and give the same results on WARP and lavapipe; buffer sub-allocation
      guidance (bindings with offsets, `max_storage_buffer_binding_size`)
- [ ] `QueueHint` (`Main` by default, `AsyncCompute`) set on a compute pass by a new method and
      kept in the resolved pass; documented as having no effect while wgpu has one queue; tests
      that it changes neither validation nor results (DECISIONS #36)

## M9 — Shared devices and fault injection (1.3.0)

- [ ] **Decision:** how a component records into another component's frame on the same device
      (audio A7, physics "no own device") and how buffers are shared with the renderer without
      readback
- [ ] Several compute-only devices per adapter, each with its own loss reporting, documented and
      tested (audio A6)
- [ ] Async compute through a compute-only device (DECISIONS #36): a benchmark that runs a
      physics-sized compute load on its own device beside a render load and measures the overlap
      with timestamps on Vulkan and D3D12; the result goes into #36 and decides whether the docs
      recommend it
- [ ] Null-backend fault injection: out of memory at the n-th allocation, readback timeouts,
      pipeline compilation failures (physics fault-tolerance §3.6)

---

## Out of scope

Windowing and input, the renderer itself (materials, meshes, scenes, lighting, a high-level
render graph), asset loading and texture/mesh formats, shader authoring beyond WGSL / SPIR-V
input, ECS integration, editor, the game loop (DECISIONS #1). Own native backends on `ash` /
`windows` are out of scope before 1.0 (DECISIONS #8). These belong to engines built on top.
