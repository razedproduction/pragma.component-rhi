# Changelog

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), versioning is [SemVer](https://semver.org/).

## [Unreleased]

This becomes 2.0.0. [From 1.2 to 2.0](docs/migration-2.0.md) is the guide and lists every break.

### Added (GPU time of a submission)

- `PassTimes::gpu`: the GPU time of a whole submission, with uploads, copies outside of passes and what lies
  between passes; a submission without passes has one, too. `Unsupported` where the device has no
  timestamps. It comes with the report, 2 to 3 frames late (DECISIONS #121).
- `PassTimes::ends_frame`: the last submission of its frame, so that a program knows when to add up.
- `Device::simulate_gpu_time` sets the time that later submissions report, to test on Null or anywhere what
  a program does on a slow GPU.
- `PassTime` has a `Default`, `Unsupported`.
- Leaf: `Device::time_stream`; `MAX_TIMESTAMP_QUERIES` is 514 and was 512.

### Added (faults found in review)

- `Device::set_wait_limit` and `wait_limit`, 60 seconds by default, and `RhiError::GpuHung`: a GPU that
  hangs without a reset ends the wait and the device, not the program (DECISIONS #117, ledger L-44).
- `has_begun` and `cancel` on `PendingRenderPipeline`, `PendingComputePipeline` and
  `PendingShaderModule` (DECISIONS #116).
- `Device::trim_uploads` returns the staging memory that nothing uses (DECISIONS #120).
- `Device::simulate_failure` with `SimulatedFailure`: the next compilation, allocation or wait fails, to
  test what a program does about it, on every backend (DECISIONS #116, #117).
- `RhiError::UploadsDiscarded`; `MAX_SUBMISSION_COMMANDS` and `MAX_SUBMISSION_OFFSETS`
  (DECISIONS #112).
- Leaf: `Error::Hung`, `Device::set_wait_limit`, `wait_limit`.

### Changed (faults found in review)

- A submission holds at most 262,144 commands and as many dynamic offsets on Null, too, and more is
  `LimitExceeded` (DECISIONS #112, ledger L-44).
- `present` and `discard_frame` submit pending uploads first if one of them goes into a frame
  (DECISIONS #113, ledger L-44).
- Empty vertex and index ranges draw nothing on every backend. A direct indexed draw whose vertex range
  holds no whole vertex is `InvalidCommand` (DECISIONS #119, ledger L-44).
- A filtering sampler for a depth texture is `ShaderInterface` with both bindings, on Null, too; native
  said `Backend` (ledger L-44).
- Shaders: the rules `vector-size` (new), `control-flow-nesting`, `type-nesting` and `variable-size` count
  what naga really makes of a module (DECISIONS #114, #115, ledger L-44).
- Polling a pending pipeline on another device is `ForeignHandle` and leaves it to its own (DECISIONS #116,
  ledger L-44).
- No sampler or texture view left is `LimitExceeded` with `live_samplers` or `live_texture_views`; it was
  `OutOfMemory` with 0 bytes.

### Changed (speed, faults found in review)

- Validation of a pass grows with the number of its resources and not with their square: 20,000
  buffers took 125 ms and take 0.5 ms, on Null. Its storage is used again (DECISIONS #118).
- Equal compilations share one and do not hold a thread of the executor each (DECISIONS #116).

### Fixed (faults found in review)

- An upload into a surface frame that ended without a submission made every later submission, read and
  destruction fail; on Null it took unrelated uploads with it (DECISIONS #113).
- More than 262,144 uploads without a submission, or one that found no memory, stopped the
  device for good (DECISIONS #112).
- A `configure_surface` that failed on another device took the acquired frame from its owner, and a
  frame of a surface that was dropped or taken over stayed in the owner's tables for ever (DECISIONS #113).
- A small shader could ask for gigabytes while it was read, or overflow the stack by deep nesting
  (DECISIONS #114).
- Native: an array that is a value and is indexed at run time got past the limit for variables, and one
  workgroup array copied whole made the others of its module refused (DECISIONS #115).
- Native: an equal pipeline was "still being compiled" for a moment after its compilation (DECISIONS #116).
- Leaf: `Device::submit` waits for the writes of earlier shaders, not of transfers alone; a loss found by
  `read_timestamps` is noted; `enable_timestamps` keeps the old pools if there is no memory for new ones.

### Added (gaps found by the renderer)

- `Adapter::memory` and `Device::memory_budget`: the size of the device's memory, and what this
  process may still take of it, from `VK_EXT_memory_budget` or an estimate that says it is one
  (DECISIONS #88).
- `Device::compile_shader_module`, `poll_shader_module`, `wait_shader_module` and
  `PendingShaderModule`: a module is checked on the executor's blocking pool (DECISIONS #90).
- `TextureFormat`: `R8Snorm`, `R8Uint`, `R8Sint`, `Rg8Snorm`, `Rg8Uint`, `Rg8Sint`, `R16Uint`,
  `R16Sint`, `Rg16Uint`, `Rg16Sint`, `Rg16Float`, `R32Sint`, `Rg32Uint`, `Rg32Sint` (DECISIONS #91).
- `Device::format_capabilities`: usages, filtering, blending and sample counts of a format on this
  device (DECISIONS #91).
- `DeviceFeatures::DEPTH_CLAMP` with `RenderPipelineOptions`, `create_render_pipeline_with` and
  `compile_render_pipeline_with` (DECISIONS #93).
- `RenderPassDepthStencilAttachment::read_only`: a pass tests against a depth texture that its
  shaders read (DECISIONS #94).
- `Adapter::without_features` hides features, to test what a program does without them.
- `Adapter::with_memory_limit`; `MemoryBudget::host_limit` and `host_allocated`; the field `limit` of
  `RhiError::OutOfMemory`, which tells this crate's limit from a refusal of the driver (DECISIONS #100).
- `DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL`: whether a shader may read every texel of a read-only
  depth attachment (DECISIONS #102).
- `CommandEncoder::begin_copy_pass` with `CopyPass`, and `PassKind::Copy`: the time of copies and
  clears, beside the passes in `PassTimes` (DECISIONS #109).
- Shaders: single samples of 2D multisampled textures, color and depth; `SV_DepthLessEqual` and
  `SV_DepthGreaterEqual`; `UnpackHalf2x16` and `PackHalf2x16`; the number of layers or cubes from
  `GetDimensions` (DECISIONS #95 to #98).
- Shaders may read a depth texture that they also compare with: `Load`, sampling and gathering beside a
  comparison sampler, on one binding of the type `Depth`. It was `Shader` with "Invalid access into
  expression". What naga cannot say of such a texture is refused by the rule `depth-texture`
  (DECISIONS #110).
- Leaf: the parts behind these, among them `AdapterMemory`, `MemoryBudget`, `FormatSupport`,
  `Adapter::depth_clamp`, `with_memory_limit`, `read_only_depth_is_unwritten`, `without_store_none`,
  `Error::MemoryLimit`, `DepthAttachmentSpec::read_only` and `ViewKind::D2Multisampled`.

### Changed (speed)

- Native: a loop over an integer that provably ends runs without the counter that ends endless loops
  (DECISIONS #105).
- Native, on a device with `robustBufferAccess2`: no clamp of indices into a `StructuredBuffer`. A
  read outside gives zero or a value of the bound range; it gave the last element (DECISIONS #106).
- Native: passes and framebuffers are found with a cheaper hash.
- Leaf: `BufferGuard`, `Guards`, `AdmittedModule::with_guards`, `Adapter::buffer_guard`,
  `Adapter::guards` and `Device::guards`.

### Changed (gaps found by the renderer)

- The memory a device may take follows the card, with an account for each heap; it was 512 MiB for
  everything. `max_buffer_size` on native is what the driver allows; it was at most 256 MiB. A
  creation that finds no memory frees what the GPU is done with and tries again (DECISIONS #100,
  ledger L-43).
- Null refuses a shader with the rule `loop-exit`, and every provider a uniform buffer range that is
  no multiple of 4 bytes with `InvalidDescriptor` (DECISIONS #101, ledger L-43).
- `copy_texture_to_texture` copies a part of a depth texture to one of its format; it was
  `InvalidCommand` (DECISIONS #92, ledger L-42).
- A depth attachment without depth and stencil operations is read only; it was `InvalidCommand`
  (DECISIONS #94, ledger L-42).
- Native: a layout with a multisampled texture works; it was `NativeUnsupported` (DECISIONS #95,
  ledger L-42).

### Fixed (gaps found by the renderer)

- `Texture2D::Load` with a constant offset reads the texel at the offset; the offset was ignored without
  a word. `Texture2DArray::Load` works in a module that names no `int2` (DECISIONS #111).
- Native: `a != b` of floats is true if one is a NaN, and so is `!(a > b)` and its kind where the compiler
  wrote it as one comparison; both were false (DECISIONS #107).
- Native: a machine without a Vulkan driver gets an error that says so, no longer `Vulkan error -3`
  (DECISIONS #103).
- Native: threads that make or drop instances, devices and surfaces take turns in the Vulkan loader,
  of which one version crashed when they did not. That this was the cause is likely, not proven
  (DECISIONS #89).

### Added (arrays of cube maps)

- Shaders may sample an array of cube maps, `TextureCubeArray` in Slang, on every provider: with any
  kind of level, gathered or compared, and with the query of its size (DECISIONS #87).
- `DeviceFeatures::CUBE_ARRAY_TEXTURES`, the Vulkan feature behind it.
- Leaf: `Adapter::cube_arrays`.

### Changed (arrays of cube maps)

- A view of dimension `CubeArray`, and on Null a shader with such a texture, needs
  `DeviceFeatures::CUBE_ARRAY_TEXTURES` and is `UnsupportedFeatures` without it. No admitted shader
  could read such a view on native before (ledger L-41).

### Removed (V6 Vulkan only, breaking)

- The wgpu provider and with it Direct3D 12: the feature `wgpu`, `Provider::Wgpu`, `Backend::Dx12`
  and `Backends::DX12`. The value 2 of `Backends` stays reserved (DECISIONS #83, #84, ledger L-37
  and L-38).
- WGSL input: `ShaderSource::Wgsl`, `SourceLocation`, the `location` of `RhiError::Shader`, and
  `RhiError::UntrustedShader`. Shaders are SPIR-V (DECISIONS #85, ledger L-39).

### Changed (V6 Vulkan only, breaking)

- `native` is the default feature. `default-features = false` is Null alone.
- `Instance::new` opens every backend of its mask, native Vulkan included: GPUs first, the null
  adapter last. `try_adapters` returns the reason when Vulkan was asked for and there is no adapter,
  for `new` as for `try_new`.
- `ShaderSource::default()` is a module of no words, which is refused; it was an empty WGSL module.

### Added (V6 Vulkan only)

- `ProviderError` is `Clone`, `PartialEq` and `Eq`.
- `tools/native_tests.py` runs every suite of the native provider, on lavapipe or a GPU.

### Fixed (V6 Vulkan only)

- Leaf: compiling Slang on Windows no longer fails with "missing import" when `TEMP` has an 8.3
  name such as `RUNNER~1`.

### Changed (S11 renderer findings, breaking toward 2.0)

- Native: `compile_render_pipeline` and `compile_compute_pipeline` compile on the executor's
  blocking pool; they compiled on the calling thread (DECISIONS #77, ledger L-34).
- Native texel loads are checked by the device where it has `robustImageAccess`, else clamped, as on
  wgpu; every load had two branches. A load outside the image reads zero or, without the feature, a
  texel of the image; it was always zero (DECISIONS #79, ledger L-35).
- Native: too many live memory allocations are `LimitExceeded` with `live_memory_allocations`, was
  `OutOfMemory` (DECISIONS #81, ledger L-36).
- Small readbacks use their staging buffers again, on every provider: reading a few texels in every
  frame allocates no device memory (DECISIONS #81).
- Leaf: `ImageLoadGuard`, `AdmittedModule::with_guard`, `Adapter::image_load_guard`,
  `Device::image_load_guard`.
- Leaf: `begin_render_pipeline`, `begin_compute_pipeline` and `PipelineJob` compile on any thread;
  `finish_pipeline`, `settle_pipelines`, `pipeline_builds`.

### Added (S11 renderer findings)

- `Surface::simulate_window_loss` on Null: `configure_surface` is `Lost` from then on.
- Native: `Device::memory_report`, and the CPU times `record` and `queue` of `PassTimes`.
- Leaf: `Device::memory_use`, `Device::submit_times`, `SubmitTimes`.

### Fixed (S11 renderer findings)

- A pipeline that arrives after its shader module was destroyed no longer stays in the pipeline
  cache for good, on every provider (DECISIONS #78).
- Native pass times no longer include the end of the pass before (DECISIONS #80).

### Added (S10 lifetimes)

- `SurfaceCapabilities::current_size`: the size to configure a surface with after
  `SurfaceError::Outdated`. `None` where nobody dictates one (Wayland) and on the wgpu provider,
  which cannot tell; `Some((0, 0))` for a minimized window on Windows (DECISIONS #75).
- The native provider accepts bind group layouts and bind groups without entries, as wgpu and Null
  do.
- Leaf: `Device::release_set_layout`, `release_pipeline_layout` and `release_pipeline`;
  `MAX_OBJECTS` and `MAX_GROUPS`.

### Changed (S10 lifetimes, breaking toward 2.0)

- Native bind group layouts, pipeline layouts and pipelines are freed after their last use. The
  limit counts live ones, 8192 of each kind; it was 256 ever created. Live bind groups: 16384, was
  4096. A full table is `RhiError::LimitExceeded`, was `OutOfMemory` (DECISIONS #72 to #74, ledger
  L-15).
- Native bind groups of one layout share descriptor pools of 4 to 128 sets; each group had a pool of
  its own, about 68 KB of host memory on an NVIDIA driver (DECISIONS #76).
- `configure_surface` returns `SurfaceError::Lost`, not `Unsupported`, when the surface's window
  was destroyed, on native and wgpu, and drops the configuration (DECISIONS #75, ledger L-33).

### Added (native surfaces)

- Surfaces work on the native provider: `Instance::create_surface`, `surface_capabilities`,
  `configure_surface`, `acquire_frame`, `present` and `discard_frame`, with the frame loop of the
  crate docs unchanged, on Win32, Xlib, Xcb and Wayland. Where the result differs from wgpu is
  listed in `docs/architecture.md`, "Surfaces of the native provider" (DECISIONS #69, #70).
- `cargo run --example rhi_window`: a window with a moving square on either provider.
- Leaf: `Loader::instance`, `Instance`, `SurfaceConfig`, `SurfaceSupport`, `AlphaKind`.

### Changed (native surfaces, breaking toward 2.0)

- `create_surface` on a native instance returned `SurfaceError::Unsupported` and now succeeds.
- Leaf: the closed clear profile is gone, with `try_presentation_adapters`, `open_presenting`,
  `present_clear`, `frame_probe`, `surface_extent`, `release_surface`, `Adapter::create_surface`,
  `PresentConfig`, `Presented`, `SurfaceInfo` and `SurfaceFormat`. A `Surface` is made by
  `Instance` and borrowed exclusively by the calls that use it (ledger L-33).

### Changed (native buffer memory, breaking toward 2.0)

- On the native provider, buffers without `MAP_READ` or `MAP_WRITE` live in device-local memory;
  writes, zero initialisation and readback go through bounded staging copies, or directly where
  the host can map all of the device's memory. `write_buffer` no longer waits for submissions
  that use the buffer. Contents and order do not change (DECISIONS #67, #68, ledger L-32).
- Native draws bind only the descriptor sets that changed, and check bindings again only after
  something was bound. Ids are looked up without SipHash.

### Added (native buffer memory)

- Leaf: `BufferUse::mapped`, `BufferMemory`, `Device::buffer_memory`.
- `tools/object_cost.py` and `tests/object_cost.rs` compare native with wgpu on scenes of 1000
  and 10000 objects, and two checkouts with each other.

### Changed (native limits, breaking toward 2.0)

- `Adapter::limits` on the native provider reports what the device and the Vulkan leaf accept,
  not `Limits::default()`. A device below the defaults refuses `DeviceDescriptor::default()` with
  `RhiError::LimitExceeded`; ask for `adapter.limits()` or less (DECISIONS #66, ledger L-31).
- On native, workgroup memory over the device, and fragment outputs with storage buffers over the
  device, are `LimitExceeded` instead of `Backend`.

### Added (native limits)

- Leaf: `Adapter::limits`, `DeviceLimits`, `Error::Limit`. A descriptor set layout takes up to
  1000 bindings, was 32.

### Fixed (V5 shader admission)

- `create_shader_module` no longer panics on malformed SPIR-V on the null and wgpu providers:
  the module's size and structure are checked before naga reads it, and a panic inside naga is
  returned as an error. New `RhiError::ShaderRejected { rule, message }` names the rule
  (DECISIONS #64).

### Changed (golden images)

- A line of `rhi_golden`'s `golden.txt` may list several accepted hashes. `srgb` on lavapipe has
  two, one for each image the hosted runners produce (DECISIONS #65).

### Added (V5 shader admission)

- The native provider creates pipelines from application SPIR-V: the module is screened,
  validated by naga, guarded and written anew, and Vulkan never receives the caller's words.
  Leaf: `AdmittedModule`, `StageModule`, `Rejection`. Subset, rules and limits:
  `docs/architecture.md`, "Shader admission" (DECISIONS #64).
- Fuzz target `shaders`, and a seeded mutation sample in CI that checks every module written
  for an admitted mutant with `spirv-val`.

### Changed (V5 shader admission, breaking toward 2.0)

- Size and structure limits on SPIR-V modules, and the rule `recursion`, on every provider;
  `SV_InstanceID` and `SV_VertexID` are refused by the rule `draw-parameters` on wgpu
  (ledger L-29).
- `RhiError::UntrustedShader` now means WGSL on the native provider only (ledger L-13).

### Added (V5c)

- Ignored CPU against native compute cost study (`tests/compute_cost.rs`,
  `tools/compute_cost.py`) and a tick N to N+1 coupling harness with replayed readiness,
  late results, CPU fallback, retry, device loss and ring backpressure (`tests/coupling.rs`).

### Fixed (V5c)

- Native buffers the host reads (`MAP_READ` or `COPY_SRC`, without `MAP_WRITE`) prefer
  cached host memory: a 16 MiB readback on a GTX 650 went from 166 ms to 8 ms, and uploads
  into `COPY_SRC` buffers from 3.6 ms to 5 ms (DECISIONS #63). Leaf: `BufferUse::host_read`.

### Added (V5b part B)

- Native render passes, graphics pipelines from registry modules, `render_job` and direct,
  indexed and indirect draws; render pass and framebuffer caches of 256 entries each
  (DECISIONS #59, #60; reviewed kernels `colorUniformVS`, `particleVS`, `particlePS` and
  `drawclamp`).
- On every provider: `RenderPass::set_stencil_reference`, `set_blend_constant`,
  `draw_indirect` and `draw_indexed_indirect`, at most 256 indirect draws per submission
  (DECISIONS #61).
- Native pass timestamps: adapters advertise `DeviceFeatures::PASS_TIMESTAMPS` (DECISIONS #62).
- `rhi_golden --compare-vulkan` also compares every scene drawn through the native facade.

### Changed (V5b part B, breaking toward 2.0)

- Registry binaries are reflected from the registry in builds with `native`; the wgpu provider
  refuses those naga cannot read the same way, and `colorVS` is refused for its push constants
  (ledger L-25).
- What native rendering refuses, and how instance and vertex indices differ between WGSL and
  Slang: ledger L-26 and L-27.
- An indexed strip draw needs the pipeline's `strip_index_format` on every provider, the
  null one included (ledger L-28).

### Fixed (V5b part B)

- Native pipelines whose colour target list ends in `None`, or holds only `None`, match
  their render pass.
- The private argument buffer of indirect draws cannot be released.
- The leaf refuses with typed errors primitive restart on lists, alpha to coverage with one
  sample, more colour attachments than the device allows and attachments larger than its
  framebuffers or viewports.
- A device without `fullDrawIndexUint32` refuses indexed draws from 32-bit index buffers,
  whose values it could not bound.

### Changed (breaking toward 2.0; see docs/migration-2.0.md)

- Native provider: `create_shader_module` accepts only reviewed registry
  modules (`RhiError::UntrustedShader` otherwise, WGSL included). The native
  device now creates buffers, bind group layouts, bind groups, pipeline layouts
  and compute pipelines and runs compute passes, copies and clears; textures,
  samplers and render commands stay `NativeUnsupported` (DECISIONS.md #53, #54).

### Added (V5a)

- Native textures, views, samplers and texture copies with per-subresource layout tracking,
  texture and sampler bindings, BC and ASTC features, and the reviewed `texsample` and
  `texstore` kernels (V5b part A, DECISIONS #57; breaks in docs/migration-2.0.md L-20 to L-22).
- Texture views need a binding or attachment usage, and an unfilterable texture cannot be paired
  with a filtering sampler (DECISIONS #58, L-23 and L-24). Native copies no longer pass an
  unused row or image stride to Vulkan.
- Native compute translator in `pragma_rhi_vk` (`transfer/dispatch.rs`, one new
  unsafe file, 7 sites) and a trusted-module registry with reviewed `reduce`,
  `scanblock`, `scanadd` and `particle` kernels beside `integer`
  (`TrustedModule`, `Interface`, `Slot`, `Access`; facade re-exports under
  `native`). `ComputePass::dispatch_workgroups_indirect`,
  `RhiError::UntrustedShader`. Compute-only facade test against a CPU oracle at
  2^8 to 2^20 words. `docs/migration-2.0.md` is the consumer rework ledger.
- Indirect dispatch is bounded on the device: counts above 65535 dispatch nothing
  (reviewed `clampargs` kernel, private scratch, at most 256 indirect dispatches
  per submission, same rule on every provider). Layouts are checked against the
  device's descriptor limits (`Error::Layout`). The leaf records command streams
  in device-owned, reused storage (`record`, `submit_recorded`). The registry
  test reads the reviewed reflection and SPIR-V per binding (DECISIONS.md #55).
  The count of indirect dispatches per submission is taken while validating
  each command buffer (no second walk), and `release_group` leaves the private
  indirect scratch group alone, as `release` does the scratch buffer.

### Fixed

- Report `ProviderError::Unavailable(Provider::Native)` instead of an opaque
  initialization error when the Vulkan loader finds no compatible driver.

- Restore Linux copy recording speed: encoder commands that own nothing are
  written straight into the command list instead of through the stack
  (`encode_copies/1000` was 2.4 to 2.7 times slower than 1.1.0 in CI).

- Restore Null copy submission speed lost in 1.1.0: render passes sit
  beside the validated operations instead of inside each one
  (`submit_copies/1000` 384 to 284 µs), without a heap call per pass.

### Added

- Present on native Vulkan windows in the leaf crate: `Surface` keeps the
  engine's window (raw-window-handle 0.6) alive, `Adapter::surface_support`
  reports unsupported queue-family combinations, and a device owns one
  swapchain with acquire timeouts, discard, resize, minimize, outdated and
  lost surfaces, replacement and takeover after device loss. Frames of an
  earlier acquire, swapchain or device are stale. The profile clears an
  image to a color; the facade surface stays wgpu and Null until V5.
  Win32 is verified on hardware, Xlib, Xcb and Wayland only compile.

- Reuse Vulkan pipeline data across launches with `DriverCache` and
  `Adapter::with_driver_cache`. Every native device owns a pipeline cache;
  `persist_driver_cache` writes complete driver output per adapter behind a
  checked envelope with atomic replacement, size limits and eviction.
  Damaged, truncated or incompatible entries are deleted and reported
  without touching shader entries; `DriverCache::clear` resets only driver
  entries. Persistence failures leave the in-memory cache working.

- Opt in to per-pass timing with `Device::enable_pass_timing`. Reports from
  `Device::poll_pass_times` carry the submission, open frame, each pass's
  buffer and position, CPU phases and `PassTime::Measured`, `Unsupported` or
  `Missed`. wgpu measures with `DeviceFeatures::PASS_TIMESTAMPS`; Null and
  native report `Unsupported`, never a zero. Storage is fixed when enabled.
  A failed readback or rejected submission reports `Missed` and frees its
  slot; `PassTimingDescriptor` is non-exhaustive with `new`.
  `Device::memory_report` returns wgpu's allocator totals. The native golden
  profile also times the render pass alone, and `tools/golden_cost.py` runs
  matched cost comparisons with per-provider process memory.

- Add a native Vulkan 1.2 headless profile for the seven golden scenes.
  Compare Slang and WGSL readbacks with `rhi_golden --compare-vulkan`.
  Reuse pipelines and recorded passes, with optional GPU timestamps and
  fenced collection. The default provider and golden hashes are unchanged.

- Add a native headless scan and stable compaction profile for up to 256
  words with optional subgroup counting and timestamps. Poll or cancel
  individual submissions in a bounded two-slot ring. Prepare selected
  variants before simulation through the Slang cache. Submission returns
  Unprepared for missing profiles. Null validates without the compiler.

- Prepare a checked Slang integer kernel from the packaged compiler or
  persistent cache with the native feature. Validate bindings on Null and
  verify dependent compute dispatches and padded texture copies on Vulkan.
  Request probe-only BC1 and ASTC 4x4 separately. A failed queue wait
  closes the device epoch and preserves pending resources.

- Select a provider with `Instance::try_new`, inspect `Instance::provider` and
  diagnose enumeration with `Instance::try_adapters`. Keep wgpu by default,
  allow Null alone and enumerate Vulkan 1.2 timeline devices with native.
- Transfer buffers on independent headless native devices with queue writes,
  staged uploads, copy, clear, readback and timeline retirement. Unsupported
  native operations return `RhiError::NativeUnsupported` at backend dispatch.
- Add a strict non-coherent Vulkan memory probe. Reject incompatible memory
  types and report device loss if flushing a live buffer write fails.

- Specify planned headless GPU compute, shared buffers and asynchronous
  readback for Physis and other components.

- Document the Vulkan-only 2.0 design, Slang startup caches and migration gates.
  The 1.x runtime and public API are unchanged.

## [1.2.0] - 2026-12-20

### Added

- Opt in to BC and ASTC 4×4 LDR textures with `Adapter::request_device_with_features`.
  Query support with `Adapter::features` and enabled flags with `Device::features`.
  Texture copies specify physical texel extents and pitches in block rows.
  Existing device requests enable no optional features.

## [1.1.0] - 2026-12-19

### Added

- `CommandGraph::record_into` reuses recording storage in submission order.
  `Device::submit_ref` validates and submits borrowed buffers without consuming them.
  The null backend reuses scratch storage for attachment clears.

## [1.0.0] - 2026-11-10

The first crates.io release (M6, DECISIONS #30): the API of 0.5.0, reviewed and documented
(0.1.0–0.5.0 were never released separately).

### Added

- `pub use pragma_core`: the `pragma_core` the crate is built with (DECISIONS #28).
- Crate documentation (DECISIONS #27, #29): the semver guarantees and an "Integrating into an
  engine" section with a compiled renderer skeleton (frame loop, resize, device-loss recovery);
  rustdoc examples on every public type, the free constants and the main methods of `Instance`,
  `Adapter`, `Device` and `CommandEncoder` — 155 doctests, all on the null backend.
- crates.io metadata: `documentation`, publishing enabled.

### Changed

- **Breaking:** `#[non_exhaustive]` on the enums that will gain variants and were still
  exhaustive — `BufferBindingType`, `SamplerBindingType`, `TextureSampleType`,
  `StorageTextureAccess`, `TextureViewDimension`, `TextureAspect`, `AddressMode`, `BlendFactor`,
  `PrimitiveTopology`, `LoadOp` — and on `Limits`, which outside the crate is now built from
  `Limits::default()` or `Adapter::limits()` and changed field by field (DECISIONS #27). Matches
  on these enums need a wildcard arm. Nothing was renamed or removed (`cargo semver-checks`
  against 0.5.0 reports only these attributes).
- The version is 1.0.0.

## [0.5.0] - 2026-11-10

### Added

- Golden-image suite (M5, DECISIONS #20): example `rhi_golden` renders seven scenes on the
  software adapters — WARP on Windows, lavapipe on Linux — and compares each readback's hash with
  `examples/rhi_golden/golden.txt` (hashes per adapter); `--adapter`, `--bless`, `--dump DIR`
  (PPM images and the blessed file). Run in CI on both platforms.
- Fuzzing (DECISIONS #21): a `fuzz/` workspace (cargo-fuzz) with the targets `handles`,
  `descriptors` and `transfers`; their oracles in `tests/common` also run as property tests
  (`tests/oracle.rs`). 60 s per target in PRs, 10 min nightly.
- Device-loss recovery tests (DECISIONS #22): every entry point after a loss with work in flight,
  recovery on a new device with identical results, a surface moving to the new device, blocking
  pool work across the loss.
- Benchmarks (DECISIONS #23): `resources`, `recording` and `submission` on the null backend
  (`cargo bench -p pragma_rhi`), a bench gate in PRs (`tools/bench_gate.py`, DECISIONS #24) and a
  nightly benchmark run.
- CI: `cargo semver-checks` against the PR base (DECISIONS #25); MSRV runs the tests, benches and
  doctests on 1.88; a `changes` job skips the heavy jobs on docs-only PRs.

### Changed

- The version is 0.5.0.
- `pragma_rhi` sets `#![recursion_limit = "256"]`: newer compilers warn (and will fail) proving
  wgpu-core's pipeline types `Send` at the default depth.
- The library target is no longer a bench target (`[lib] bench = false`), so
  `cargo bench -p pragma_rhi -- <criterion flags>` works.

## [0.4.0] - 2026-11-10

### Added

- Surfaces (M4, DECISIONS #18): `Instance::create_surface` from any window with
  `raw-window-handle` 0.6 window and display handles (the crate opens no windows) and
  `Instance::create_null_surface` for headless tests; `Adapter::surface_capabilities` /
  `Device::surface_capabilities`; `Device::configure_surface` validates a
  `SurfaceConfiguration` (format, usages, size, `PresentMode`, `CompositeAlphaMode`, frame
  latency) and resolves the `Auto` modes; `Device::acquire_frame` returns a `SurfaceFrame` whose
  texture and view are ordinary handles; `Device::present`, `Device::discard_frame`. New
  `RhiError::Surface(SurfaceError)` with `Outdated`, `Lost`, `Timeout`, `Occluded` and the
  protocol errors. The null surface simulates resizes and loss and keeps the presented texels.
- Frames in flight (DECISIONS #17): `Device::submit` returns a `SubmissionIndex`;
  `Device::poll`, `wait`, `wait_idle`, `is_complete`, `last_submission`;
  `Device::begin_frame` / `end_frame` bound the frames in flight
  (`DeviceDescriptor::frames_in_flight`, default 2, `MAX_FRAMES_IN_FLIGHT` = 8) and return a
  `FrameInfo`; `PerFrame<T>` for per-frame resources. New `RhiError::Frame`.
  `NullConfig::latency` keeps null submissions in flight for tests.
- Deferred destruction: `destroy_buffer` / `destroy_texture` free memory only after every
  submission made before them has retired; `Device::deferred_destructions`.
- Uploads (DECISIONS #19): a bounded staging belt (`DeviceDescriptor::upload`, `UploadConfig`)
  behind `Device::upload_buffer` and `Device::upload_texture` (any row stride, repacked);
  `Device::flush_uploads`, `Device::upload_stats` (`UploadStats`); `Device::upload_async` with
  `poll_upload` / `wait_upload` produces the bytes on a pragma.core executor's blocking pool
  (`UploadTarget`, `PendingUpload`).
- Asynchronous readback: `Device::read_buffer_async`, `read_texture_async`, `poll_readback`,
  `wait_readback` (`PendingReadback`); a dropped readback's staging is freed on the next poll.
- Tests: fences, frame pacing, deferred destruction, belt bounds and recycling, async uploads and
  readback on the null backend; uploads and readbacks byte-identical between the null backend and
  every GPU adapter present (checked on Vulkan, D3D12 and WARP); the surface protocol on null
  surfaces. Window surfaces were checked locally on real windows (Vulkan, D3D12, WARP).

### Changed

- `Device::submit` returns `Result<SubmissionIndex, RhiError>` instead of `Result<(), RhiError>`.
- `DeviceDescriptor` has `frames_in_flight` and `upload`; it no longer derives `Default` but
  implements it (`frames_in_flight: 2`). `NullConfig` has `latency`.
- `read_buffer` and `read_texture` submit pending uploads first; `read_texture` uses the
  asynchronous path and waits.
- `RhiError::Task` covers every blocking-pool task (pipeline compilations and async uploads).
- Example `rhi_sim` paces its frames, uploads through the belt and reads back asynchronously;
  its hashes are unchanged.

## [0.3.0] - 2026-11-09

### Added

- Command recording and submission (M3): `CommandEncoder` with `copy_buffer_to_buffer`,
  `clear_buffer`, `copy_buffer_to_texture`, `copy_texture_to_buffer`, `copy_texture_to_texture`,
  render passes (`RenderPass`: pipelines, bind groups with dynamic offsets, vertex and index
  buffers, viewport, scissor, `draw`, `draw_indexed`; color attachments with resolve targets, a
  depth/stencil attachment, load and store operations) and compute passes (`ComputePass`:
  `dispatch_workgroups`). Recording needs no device and cannot fail (DECISIONS #15).
- `Device::submit` validates every command of every command buffer before the backend sees any
  of it: handles, usages, alignments and ranges, attachments, pipeline/attachment and bind group
  layout compatibility, dynamic offsets, vertex and index ranges of draws, late
  `min_binding_size` checks, WebGPU usage scopes. A broken rule rejects the whole submission
  with the new `RhiError::InvalidCommand` (command buffer label, command, reason).
- `CommandGraph`: recording tasks on a pragma.core frame graph, with resource access declared by
  type, so conflicting recordings without an order fail at build time
  (`RhiError::Graph(GraphError::AmbiguousOrder)`); the command buffers come back in the graph's
  topological order on any number of workers. New `RhiError::Graph`.
- Queue writes (`Device::write_buffer`) and blocking readback (`Device::read_buffer`,
  `Device::read_texture`).
- The null backend keeps buffer and texture contents and executes writes, copies, clears,
  attachment clears, resolves and discards like a GPU; draws and dispatches change nothing
  (DECISIONS #16).
- `Limits::max_compute_workgroups_per_dimension` (WebGPU default 65535).
- Example `rhi_sim`: the vertical slice on every adapter, with hashes identical on 1 and N
  workers and transfer hashes identical across backends, the null one included; run in CI on
  the null backend.
- Tests: copy, pass, draw and dispatch rules; atomic rejection; stale handles at submission;
  transfers byte-identical between the null backend and every GPU adapter present (checked on
  Vulkan, D3D12 and WARP); draws and dispatches on GPUs; recording order on 1, 2 and 4 workers.

## [0.2.0] - 2026-11-09

### Added

- Shaders, bind groups and pipelines (M2): `ShaderModule` from WGSL or SPIR-V, parsed and
  validated by naga on every backend, with entry-point reflection (`shader_module_info`);
  WGSL errors carry line and column (`RhiError::Shader`, DECISIONS #13).
- `BindGroupLayout`, `BindGroup`, `PipelineLayout`, `RenderPipeline`, `ComputePipeline` handles
  with typed descriptors validated against WebGPU's rules and 22 new `Limits` fields
  (bind groups, bindings per stage, buffer binding sizes and alignments, vertex input, color
  targets, compute workgroups). Bind groups, pipeline layouts and pipelines pin what they
  reference (`RhiError::ResourceInUse`, DECISIONS #14).
- The shader interface of a pipeline is checked against its layout, vertex buffers, color
  targets and the limits (`RhiError::ShaderInterface`).
- A per-device pipeline cache keyed by the validated descriptor (`pipeline_cache_stats`,
  `clear_pipeline_cache`).
- Asynchronous compilation on a pragma.core `Executor`'s blocking pool:
  `compile_render_pipeline` / `compile_compute_pipeline` → `Pending*Pipeline`, installed with
  `poll_*` or `wait_*` (`RhiError::Task` for a failed task). `pragma_core`'s `async` feature
  is enabled.
- `RhiError::LimitBelowMinimum` for an offset alignment requested below the adapter's.
- Tests: the whole M2 chain on the null backend, cache hits and purges, async compilation, and
  the same scene on every GPU adapter present.

### Changed

- wgpu takes shaders as naga IR (`naga-ir` feature instead of `wgsl`); `naga` 30 is a direct
  dependency.

## [0.1.0] - 2026-11-09

### Added

- Instance, devices and resources (M1): `Instance` enumerates `Adapter`s (Vulkan and D3D12
  through wgpu 30, and a headless null backend with a device-memory budget); an `Adapter`
  creates a `Device` with requested `Limits`.
- `Buffer`, `Texture`, `TextureView`, `Sampler` as `Copy` generational handles with explicit
  destruction (DECISIONS #9); typed descriptors validated against the device's limits;
  `*_info` queries.
- `RhiError` variants `StaleHandle`, `ForeignHandle`, `InvalidDescriptor`, `LimitExceeded`,
  `ResourceInUse`, `Backend`. Device loss and out-of-memory are errors on every backend;
  `Device::simulate_device_loss` for recovery tests.
- Decisions #9–#12 (handles, the enum backend seam, the wgpu tree, descriptor style).
- Tests: descriptor rules, a property test of handles against a `HashMap` oracle, null-device
  behavior, and a smoke test on every GPU adapter present.

## [0.0.1] - 2026-11-09

### Added

- Repository foundation (M0): the `pragma_rhi` crate skeleton with `RhiError`, workspace lints,
  pinned toolchain, `deny.toml`, `layers.toml` with `tools/audit_workspace.py`, CI (Windows +
  Linux: fmt, clippy, test, doc, MSRV, cargo-deny, audit), documentation and the decision log
  (wgpu as the backend behind the crate's own types, DECISIONS #8).
