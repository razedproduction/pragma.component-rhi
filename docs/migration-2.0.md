# Migration to pragma_rhi 2.0: consumer rework ledger

pragma_rhi 2.0 has two providers, native Vulkan and Null. This file has a short guide first, then
what is still open for each consumer, then the ledger: **every break and every new requirement
between 1.2.0 and 2.0**, written in the same commit as the change. The coordinator rejects a break
without an entry.

## From 1.2 to 2.0

**Windows and Linux.** The machine needs a Vulkan 1.2 driver with timeline semaphores: any current
driver of AMD, Intel or NVIDIA, and Mesa on Linux. Nothing has to be installed to build. Direct3D 12
is gone, so a Windows machine without a Vulkan driver has no GPU for this crate; the program still
starts and is told why.

1. **Cargo.** `pragma_rhi = "2.0"` has the Vulkan provider. A line with
   `default-features = false, features = ["native"]` keeps working; with `default-features = false`
   alone there is only Null. Remove the feature `wgpu` (L-37).
2. **Instance.** `Instance::new` with `Backends::VULKAN` and then `try_adapters()`, or
   `Instance::try_new(&desc, Provider::Native)`. Replace `VULKAN | DX12` with `VULKAN`; drop
   `Backends::DX12`, `Backend::Dx12` and `Provider::Wgpu` (L-38). Show the error of `try_adapters`
   to the user: it tells a missing Vulkan library from a driver without the needed features. Call it
   before `create_surface`, which without a GPU is only `Unsupported`.
3. **Shaders.** SPIR-V, compiled when the application is built, for example by Slang. There is no
   WGSL input (L-39). What a module may contain is in L-10 and
   [Shader admission](architecture.md#shader-admission); L-27 matters for every vertex shader that
   reads an index.
4. **Limits.** `Adapter::limits` are the device's. Ask for what the program needs and read
   `Device::limits` (L-31).
5. **Window.** After `Outdated`, configure with `SurfaceCapabilities::current_size`; skip the frame
   on `Occluded` and `Timeout`; a surface whose window is gone is `Lost` (L-33).
   On Windows a minimized window reports a size of zero; do not configure with it. On Linux, Xlib,
   Xcb and Wayland work; on Wayland `current_size` is `None` and the window library knows the size.
6. **Pipelines.** `compile_*_pipeline` returns before the driver is done (L-34).
7. **Errors.** Match `RhiError::LimitExceeded` and `ShaderRejected`, and keep a catch-all arm
   (L-13, L-15, L-36, L-39).
8. **CI.** WARP has no Vulkan. lavapipe runs the native provider on Linux, and on Windows with the
   settings of this repository's `.github/workflows/ci.yml` (DECISIONS #86).

## Still open, by consumer

| Consumer | State | What remains |
|---|---|---|
| engine (`530187f`), ui (`5af9723`) | on the native provider on `main`, without wgpu in the lock file | L-08: move the pin from `9deafd4` to 2.0, together with the renderer. No code of theirs uses a removed name. |
| editor (`09c9f8d`) | draws through ui; no RHI in its lock file | Only its pins of ui and engine, after theirs moved. |
| renderer (`a8bd2b7`) | native by default, with wgpu as a reference behind a feature | L-40 |
| audio (`f8c8140`) | `pragma_rhi = "1.0.0"` from crates.io, used only as a re-export behind the optional feature `gpu` | `pragma_rhi = "2.0"`, with `default-features = false, features = ["native"]` or the default; then L-05. Its kernels are to be SPIR-V (L-39). Until then audio with `gpu` and the renderer in one program build two versions of the RHI, and wgpu with the older one. |
| physics (`cfab90a`) | no dependency on the RHI yet | L-06 and L-12 when M9 starts, on 2.0 from the beginning; computed values need native, not Null (L-14). |
| profiler (`7f493cb`) | no dependency on the RHI yet | L-04: pass times reach it through the renderer's reports. |
| platform, runtime | no dependency on the RHI | L-07: the size rule of L-33 in their presentation tests. |

## The ledger

Each entry: **ID**, **Change** (RHI change, DECISIONS and CHANGELOG references), **Affects**,
**Rework**, **Verify**, **Status**: `open` until the consumer migrates; `done` with what was read
in the consumer's `main` on 2026-12-25; `superseded` when a later entry replaces it. "On `main`"
means renderer `a8bd2b7`, ui `5af9723` and engine `530187f`, whose CI draws through the native
provider on lavapipe. The editor (`09c9f8d`) has no RHI in its lock file: it hands draw data to ui.

## Known items carried from the V5 plan

| ID | Affects | Rework | Verify | Status |
|---|---|---|---|---|
| L-01 renderer shaders | renderer | Replace WGSL with Slang, SPIR-V only; drop the 511-line WGSL preprocessor and port about 37 entry points. Native admits general SPIR-V within a subset (L-10, L-29). | renderer pipelines built on the native provider; `views_pick` | done: 38 Slang files and no WGSL on `main` |
| L-02 backend requests | renderer, ui, engine examples | Replace `VULKAN\|DX12` backend requests and WARP CI jobs with Vulkan-only; DX12 is removed at V6. | examples run on Vulkan; CI without WARP | done for ui, editor and engine; open for the renderer (L-40) |
| L-03 pass timing | renderer M8 | Per-pass timestamps through `PassTimes` (#47, #48), and `PassTimes::gpu` for whole submissions, to choose the work of the next frame by (#121). | renderer M8 timing tests | open |
| L-04 timing source | profiler P3 | Read GPU timing through `PassTimes`. | profiler P3 | open |
| L-05 audio | audio A6/A7 | Devices and `CommandGraph` surfaces; compute through the native translator when V5 lands. | audio A6/A7 | open |
| L-06 physics | physics M9 | Tick N to N+1 coupling harness on the compute API. | M9 harness | open |
| L-07 platform and runtime | platform, runtime | Window contract of #18; surfaces work on native (#69, L-33). Check the size rule of L-33. | platform and runtime presentation tests | open |
| L-08 pins | engine, ui, renderer | Move the 1.x pins to 2.0 after the consumer migrations. | workspace build with one resolved RHI | open |

## V5a entries (native resources, bindings, compute translator)

### L-09 Native `create_shader_module` accepts reviewed modules only

- **Superseded by #64.** Native now also admits other SPIR-V inside the subset (L-10); what
  remains of this entry is that native takes no WGSL.
- **Change.** On the native provider `create_shader_module` takes `ShaderSource::SpirV`
  words that equal a reviewed registry binary byte for byte (`TrustedModule`) and returns the
  new `RhiError::UntrustedShader` for anything else, including WGSL. Null and wgpu are
  unchanged. DECISIONS #53, #54.
- **Affects.** Every consumer that selects the native provider with WGSL or its own SPIR-V
  (renderer, ui, engine examples). Today they run wgpu or Null, so nothing breaks until they
  request `Provider::Native`.
- **Rework.** Keep wgpu for WGSL until L-01. Compile Slang to SPIR-V for native. The registry
  modules (`TrustedModule::named`, `words()`, `interface()`) stay and are used unchanged.
- **Verify.** `native_names_the_rule` in `tests/admission.rs`.
- **Status.** superseded by L-10 and L-39.

### L-10 General shader admission

- **Change.** Native admits application SPIR-V within a subset and refuses the rest with
  `RhiError::ShaderRejected { rule, message }`. The driver gets SPIR-V this library writes, with
  bounds checks, not the caller's words. DECISIONS #64; subset and rules in
  `docs/architecture.md`, "Shader admission".
- **Affects.** Renderer and any consumer with its own kernels.
- **Rework.** No registry review is needed any more. Compile with
  `-target spirv -profile spirv_1_5 -fvk-use-entrypoint-name`; several entry points may share a
  module. Then:
  - use uniform buffers for push constants, and Slang defines for specialization constants;
  - in a loop, write the rest of the body in an `if` where the source has `continue`
    (`loop-exit`); on wgpu such a loop does not end and is not refused;
  - declare storage textures with an explicit format (`[[vk::image_format]]`), and write-only
    ones as `WTexture2D` with `.Store()`: `RWTexture2D` is read-write to the layout;
  - declare matrices in buffers `column_major` for what the renderer uploads today, and a
    non-square one so that its stride fits (`row_major float2x3`);
  - use separate textures, or separate entry points, to compare and to read depth;
  - port `instance_index` to `SV_VulkanInstanceID` and `vertex_index` to `SV_VulkanVertexID`
    (L-27), which wgpu reads too;
  - write buffers and storage textures from compute only.
- **Verify.** `tests/admission.rs`: `native_names_the_rule`, `native_draws_renderer_shaders`,
  `native_matches_wgpu`; the consumer's own shaders created on the native provider.
- **Status.** done: the renderer creates every shader it ships on the native provider in CI; open
  for physics and audio, which have no kernels yet.

### L-11 Native provider scope: buffers and compute only

- **Change.** Native now creates buffers (with `STORAGE`, `UNIFORM`, `INDIRECT` usage), bind
  group layouts, bind groups, pipeline layouts and compute pipelines, runs buffer copies,
  clears and compute passes. Textures, views, samplers, render pipelines and render commands
  still return `NativeUnsupported`. Native bind group layouts accept buffer bindings only; empty
  layouts are accepted since S10 (`tests/empty_groups.rs`). There are no push constants (the facade
  has none). `compile_compute_pipeline` runs off thread on native since S11 (L-34).
- **Affects.** Consumers that mix textures with compute on native: renderer, ui.
- **Rework.** Keep graphics on wgpu until V5c/V6; use uniform buffers instead of push
  constants for compute parameters; use dynamic uniform offsets for per-dispatch values.
- **Verify.** `tests/compute.rs`; `tests/headless.rs` still expects `NativeUnsupported` for
  samplers.
- **Status.** superseded by L-20, L-26 and L-34; the scope is the whole facade now.

### L-12 `ComputePass::dispatch_workgroups_indirect`: bounded on the device (safety)

- **Change.** New method on every provider (additive). Needs `BufferUsages::INDIRECT`, an
  offset that is a multiple of 4 and 12 bytes inside the buffer; the buffer must not be bound
  writable in the same dispatch (usage conflict, `InvalidCommand`). **Semantics, identical
  for every provider:** a triple with any count above
  `Limits::max_compute_workgroups_per_dimension` (65535) dispatches nothing, as (0, 0, 0);
  it is never an error and never undefined behaviour. At most 256 indirect dispatches per
  submission (`InvalidCommand` above, checked on Null as well). Native enforces the bound
  on the device with a reviewed kernel (`clampargs`, DECISIONS #55): the counts are copied
  into private scratch, clamped there and only the copy is dispatched. wgpu relies on its own
  indirect validation (not measured). Null runs no dispatch.
- **Affects.** Physics and any GPU-driven producer of dispatch arguments.
- **Rework.** None for correct producers. Producers that relied on a count above the limit
  doing work must split the dispatch; none can exist, the limit already applied to direct
  dispatch.
- **Verify.** `native_clamps_indirect_counts` (host and kernel produced 0xFFFFFFFF and limit
  + 1 in each dimension), `native_indirect_slots` (256 and 257), `*_rejects_an_indirect_buffer_bound_writable`
  on Null and native, all under synchronization validation.
- **Status.** open.

### L-13 New `RhiError::UntrustedShader` (additive, `#[non_exhaustive]`)

- **Change.** A new error variant. Since #64 it means WGSL given to the native provider and
  nothing else; a SPIR-V module is refused with `RhiError::ShaderRejected`, also new, whose
  `rule` is a stable short name and whose `message` is not.
- **Affects.** Consumers that match `RhiError` exhaustively with a wildcard-free `match`.
- **Rework.** Add a catch-all arm or handle the variants. Match on `rule`, never on `message`.
- **Verify.** Workspace build of the consumer against 2.0.
- **Status.** superseded by L-39 for `UntrustedShader`; `ShaderRejected` stays. No consumer matches
  either.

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

- **Change.** Native set layouts, pipeline layouts and pipelines are deduplicated. Since S10
  (DECISIONS #72 to #74, #76) they are freed once their handles, everything made from them and the
  submissions that use them are gone; before, they lived as long as the device, 256 of each at
  most. At most 8192 distinct ones of each kind are alive, and 16384 bind groups (was 4096).
  Groups of one layout share descriptor pools, so many groups of few layouts cost less memory than
  one group of each of many layouts. Exceeding a limit is `RhiError::LimitExceeded` (was
  `OutOfMemory`), not a fallback; it goes away when objects are destroyed. In the leaf an id
  without a handle is refused, and a stream that names a released pipeline cannot be submitted;
  `release_set_layout`, `release_pipeline_layout` and `release_pipeline` give handles back, one
  for each create. Layouts are checked against the device's
  descriptor limits before Vulkan sees them (`Error::Layout`: sets, per-stage and per-layout
  uniform and storage buffers, dynamic counts), so a layout valid on wgpu can be refused on a
  device with smaller limits. Since L-31 the facade refuses it first, with the limit's name. A
  global memory barrier precedes every data-moving command (no
  per-range tracking). The stream is bounded (262144 commands, 262144 dynamic offsets per
  submission).
- **Affects.** Consumers that create many distinct pipelines or groups per frame, or layouts
  near the device limits.
- **Rework.** Reuse groups and layouts across frames; bind per-dispatch values through
  dynamic offsets. Destroy layouts and pipelines that are no longer needed, after hot reload
  too: that now has an effect. Match `LimitExceeded` where a full table was expected as
  `OutOfMemory`. Leaf users call the release functions once for each create.
- **Verify.** `tests/lifetimes.rs`, `native_destroy_while_pending`, `layouts_follow_the_device_limits`, the layout
  limit unit tests.
- **Status.** done: the renderer handles `LimitExceeded`; it destroys what it replaces.

### L-16 Native compute calls no longer return `NativeUnsupported`

- **Change.** On native, `create_buffer` with storage, uniform or indirect usage,
  `create_shader_module`, bind group and pipeline layouts, bind groups, compute pipelines and
  compute passes executed as `NativeUnsupported` before; they now work, and invalid use is an
  `InvalidCommand` or `InvalidDescriptor` from the facade checks (for example a dispatch
  without a pipeline). `tests/headless.rs` changed its expectation accordingly.
- **Affects.** Consumers or tests that used `NativeUnsupported` as a capability probe.
- **Rework.** Probe by creating the object; `NativeUnsupported` remains only for textures,
  views, samplers, render pipelines and render commands.
- **Verify.** `native_transfer` in `tests/headless.rs`.
- **Status.** done: no consumer probes with `NativeUnsupported`.

### L-17 Public API growth of `pragma_rhi_vk` (leaf)

- **Change.** New public items: `TrustedModule`, `Interface`, `Slot`, `Access`, `Command`
  (no lifetime; group offsets are a range of a table), `BufferUse`, `BufferKind`, `Stages`,
  `LayoutBinding`, `GroupEntry`, `ComputeLimits`, `Error::{Interface, Layout}`,
  `MAX_COMMANDS`, `MAX_OFFSETS`, `MAX_INDIRECT`, `INDIRECT_LIMIT`, and on `Device`
  `allocate_buffer`, `create_set_layout`, `create_pipeline_layout`,
  `create_compute_pipeline`, `create_bind_group`, `release_group`, `submit_commands`,
  `record`, `record_group`, `record_reset`, `submit_recorded`, `compute_limits`. The enum
  and structs are `#[non_exhaustive]`.
- **Affects.** Direct users of the unpublished leaf (none among the consumers; the facade is
  the supported surface).
- **Rework.** None for facade users. Direct users call the translator with ids of this
  device; ids of another device or a released object are rejected.
- **Verify.** `crates/pragma_rhi_vk/tests/dispatch.rs`.
- **Status.** done: no consumer uses the leaf.

### L-18 Native devices enable `robustBufferAccess` where offered

- **Change.** The native device requests `robustBufferAccess` when the adapter reports it.
  Out-of-range buffer accesses by shaders then return zero or are dropped instead of being
  undefined. It may cost shader performance (not measured here), and does not cover indirect
  dispatch arguments (see L-12).
- **Affects.** Any consumer measuring native compute performance; behaviour of out-of-range
  access in registry kernels (none occur: every access is guarded).
- **Rework.** Re-measure when the crossover item of V5 runs.
- **Verify.** Hardware tests on GTX 650 and lavapipe pass with the feature on.
- **Status.** open.

### L-19 Buffer destruction waits while a bind group references it

- **Change.** On native, destroying a buffer that a live bind group references fails with
  `ResourceInUse` at the facade (as on every provider); the memory is freed after the last
  submission that used the buffer or any group over it (`deferred_destructions`).
- **Affects.** Consumers that destroy buffers before their groups.
- **Rework.** Destroy groups first, then buffers.
- **Verify.** `native_destroy_while_pending`, `*_rejects_binding_mismatches`.
- **Status.** done: renderer and engine run with destruction on `main`.

## V5b part A entries (native textures)

### L-20 Native creates textures, views and samplers

- **Change.** On the native provider `create_texture`, `create_texture_view`,
  `create_sampler`, texture and sampler bind group layouts and groups, and the three
  texture copies work instead of returning `NativeUnsupported` (DECISIONS #57). Native
  adapters report `TEXTURE_COMPRESSION_BC` and `_ASTC` when the device has them, and they
  must be requested as on the other providers. A format, size or usage the device does not
  support is `RhiError::Backend` at creation, where Null succeeds. Views and samplers share
  the device with limits of 16384 views and 4000 samplers; textures count toward the
  512 MiB budget and the allocation count shared with buffers. Render commands and passes
  still return `NativeUnsupported`.
- **Affects.** Code that relied on the error to pick a fallback; renderer, ui.
- **Rework.** Query `Adapter::features` and handle `RhiError::Backend` from texture
  creation; do not use a failed `create_sampler` as a "no graphics" probe.
- **Verify.** `crates/pragma_rhi/tests/textures.rs`.
- **Status.** done: on `main`.

### L-21 Native rejects two cases the reference accepts

- **Change.** (a) A texture-to-texture copy between compressed mips whose real sizes
  differ inside the last block (for example mip 2 of an 8 by 8 BC1 texture into its mip 1)
  is `RhiError::Backend` on native; Vulkan cannot express it without reading past a mip.
  (b) `multisampled` texture bindings are `NativeUnsupported`.
- **Affects.** Consumers that copy the smallest mips of compressed textures between
  textures, or sample multisampled textures.
- **Rework.** Copy such mips through a buffer; resolve before sampling.
- **Verify.** `native_leaf_rejection_keeps_tracked_state`.
- **Status.** done: no consumer copies such mips or samples multisampled textures. (b) is gone
  since L-42.

### L-22 Leaf binding and group types carry textures and samplers

- **Change.** In the unpublished `pragma_rhi_vk`, `LayoutBinding::kind` is now
  `BindingKind` (was `BufferKind`), `GroupEntry` holds `resource: GroupResource` (was
  `buffer`, `offset`, `size`), `Command` gains the texture copies, `ComputeLimits` gains the
  image and sampler limits, `Access` gains `Sampled`, `Sampler` and `StorageImage`, and
  `Error` gains `Texture`. `LayoutBinding::new` and `GroupEntry::new` are unchanged.
- **Affects.** Direct users of the leaf (none among the consumers).
- **Rework.** Match on the new enums; build entries with the constructors.
- **Verify.** `crates/pragma_rhi_vk/tests/dispatch.rs`.
- **Status.** done: no consumer uses the leaf.

### L-23 A view needs a usage that can use it

- **Change.** `create_texture_view` is `RhiError::InvalidDescriptor` on every provider when
  the texture has neither `TEXTURE_BINDING`, `STORAGE_BINDING` nor `RENDER_ATTACHMENT`
  (DECISIONS #58). WebGPU allows such a view although nothing can use it.
- **Affects.** Code that creates a default view of every texture, copy-only ones included.
- **Rework.** Create views only of textures that are bound or rendered to.
- **Verify.** `*_view_usage`.
- **Status.** done: on `main`.

### L-24 Unfilterable textures and filtering samplers cannot be paired

- **Change.** Pipeline creation is `RhiError::ShaderInterface` on every provider when the
  shader samples a texture declared non-filterable float (or `Sint`, `Uint`) with a sampler
  declared `Filtering`; Null accepted this, the reference provider already refused it
  (DECISIONS #58). Native also refuses to bind a view as filterable float when the device
  cannot filter its format. In the leaf, `BindingKind::Sampler` gains `filtering`.
- **Affects.** Layouts that use a `Filtering` sampler for depth or 32-bit float textures.
- **Rework.** Declare the sampler `NonFiltering` and create it with nearest filters.
- **Verify.** `*_filtering`, `hazards_and_filtering_are_checked`.
- **Status.** done: on `main`.

## V5b part B entries (native rendering)

### L-25 Registry binaries are described by the registry, not by naga

- **Change.** In a build with the `native` feature, a SPIR-V binary of the trusted registry is
  reflected from the registry on every provider (DECISIONS.md #59). wgpu returns
  `RhiError::Shader` from `create_shader_module` for a registry binary naga rejects
  (`quadVS`) or reads differently (`gradient`, whose storage texture naga takes as
  read-write; the registry says write-only). `colorVS` is refused by every provider because
  it reads push constants. A build without `native` still reflects through naga, so its null
  provider rejects the binaries naga cannot read.
- **Affects.** wgpu users of the `gradient` binary; code that creates `colorVS` through the
  facade.
- **Rework.** Declare `gradient`'s storage texture write-only and use it on the native
  provider; replace `colorVS` with `colorUniformVS` and pass the matrix and scale in a
  uniform buffer at set 0, binding 0.
- **Verify.** `registry_and_naga_reflection_agree`, `trusted_stages_reflect_from_the_registry`.
- **Status.** done: no consumer uses a registry binary. The part about wgpu is moot since L-37.

### L-26 What native rendering requires

- **Change.** The native provider compiles render pipelines and runs render passes
  (DECISIONS.md #60, #61). It takes registry and admitted stages (L-10)
  and returns an error for: point
  topology; an attachment also sampled in its own pass, a read-only depth attachment
  included; an empty vertex or index range; and more distinct attachment sets in one
  submission than the 256 the caches hold. A device without robust buffer access creates no
  render pipelines, and one without `fullDrawIndexUint32` refuses indexed draws from 32-bit
  index buffers. Indirect draws with a first instance other than 0 draw nothing on every
  provider, and a submission holds at most 256 indirect draws.
- **Affects.** renderer, ui: every render pipeline and pass once they move to native.
- **Rework.** Port the stages to Slang (L-10); use
  triangle or line topologies; sample depth from a copy or a previous pass's target;
  start indirect draws at instance 0 and pass any base through a buffer; use 16-bit indices
  where the device lacks `fullDrawIndexUint32`.
- **Verify.** `crates/pragma_rhi/tests/render.rs`, `crates/pragma_rhi_vk/tests/render.rs`,
  `a_device_without_full_indices_refuses_32_bit_indexed_draws`.
- **Status.** done: on `main`; the pictures of the renderer were equal to those through wgpu.

### L-27 Instance and vertex indices differ between WGSL and Slang

- **Change.** On Vulkan, WGSL's `instance_index` is `InstanceIndex`, which includes
  `first_instance`, and `vertex_index` is `VertexIndex`, which includes `first_vertex` or the
  base vertex. Slang's `SV_InstanceID` compiles to `InstanceIndex - BaseInstance` and
  `SV_VertexID` to `VertexIndex - BaseVertex` (checked in slangc's SPIR-V); both also declare
  the `DrawParameters` capability. `SV_VulkanInstanceID` and `SV_VulkanVertexID` are the raw
  values.
- **Affects.** renderer: every ported vertex stage that reads either index.
- **Rework.** Port `instance_index` to `SV_VulkanInstanceID` and `vertex_index` to
  `SV_VulkanVertexID`. Use `SV_InstanceID` or `SV_VertexID` only where the value must start
  at zero whatever the draw's base. `quadVS` uses `SV_InstanceID`, so its offsets start at
  zero for any `first_instance`.
- **Verify.** No test compares this yet: the statement rests on the SPIR-V that slangc
  emits. A port has to draw with a non-zero `first_instance` and `first_vertex` and compare
  with the wgpu reference.
- **Status.** done: the renderer reads `SV_Vulkan*ID` alone, and its test
  `shader_indices_include_the_first_vertex_and_instance` draws with bases other than zero.

### L-28 Indexed strip draws need the pipeline's `strip_index_format`

- **Change.** A `draw_indexed` or `draw_indexed_indirect` of a strip pipeline whose
  `strip_index_format` is `None`, or differs from the bound index format, is
  `RhiError::InvalidCommand` on every provider, as WebGPU requires. The null provider
  accepted the `None` case before; wgpu and native refused it at submission with
  `RhiError::Backend`.
- **Affects.** Code that draws indexed strips and leaves the format unset, in tests that run
  on the null provider first of all.
- **Rework.** Set `PrimitiveState::strip_index_format` to the format of the index buffer.
- **Verify.** `null_requires_the_strip_index_format`, `native_strip_formats` and
  `wgpu_strip_formats` in `crates/pragma_rhi/tests/render.rs`.
- **Status.** done: no consumer draws strips.

## V5 shader admission entries

### L-29 Limits and error kinds of SPIR-V modules on every provider

- **Change.** Before naga reads a SPIR-V module, null and wgpu too refuse one over 1 MiB, with an
  id bound over 65,536, control flow nested over 128 or types over 32 deep, over 4,096 functions
  or 64 entry points, or an array over 2^24 elements. Such a module was accepted if naga read it.
  The error is `RhiError::ShaderRejected`. A recursive function was `RhiError::Shader` and is now
  `ShaderRejected` with the rule `recursion`. A module that panicked naga is `translator-panic`.
  On wgpu a stage that reads `SV_InstanceID` or `SV_VertexID` is `ShaderRejected` with the rule
  `draw-parameters`; it was `RhiError::Shader`. DECISIONS #64.
- **Affects.** Generated or merged SPIR-V modules of unusual size; code that matches
  `RhiError::Shader` for a bad SPIR-V module.
- **Rework.** Split a large module by entry point. Handle both error kinds.
- **Verify.** The tests of `crates/pragma_rhi/src/screen.rs`;
  `null_refuses_structure_and_keeps_the_rest` and `null_refuses_cut_modules` in
  `tests/admission.rs`.
- **Status.** done: on `main`.

### L-30 Leaf pipelines take `StageModule`

- **Change.** In `pragma_rhi_vk`, `RenderPipelineSpec::vertex` and `fragment` are `StageModule`
  instead of `TrustedModule`, so the struct is no longer `Copy` and `new` is no longer `const`.
  `create_compute_pipeline` and `RenderPipelineSpec::new` take `impl Into<StageModule>`, which a
  `TrustedModule` is. The non-exhaustive `Access` gained variants with fields, so it no longer
  casts to an integer. DECISIONS #64. The facade's API only grows (semver-checks passes).
- **Affects.** Direct users of the leaf; none among the consumers listed above.
- **Rework.** Write `module.into()` where a field is set directly; clone the spec where it was
  copied.
- **Verify.** Workspace build of the user against 2.0.
- **Status.** done: no consumer uses the leaf.

### L-31 Native adapters report the device's limits

- **Change.** `Adapter::limits` on native is what the device and the leaf accept, no longer
  `Limits::default()` (DECISIONS #66). `DeviceDescriptor::default()` asks for the defaults, so a
  native device below them refuses it with `RhiError::LimitExceeded`. The Vulkan 1.2 minimums are
  below them in: 1D and 2D textures (4096 against 8192), 3D textures (256 against 2048), storage
  buffers per stage (4 against 8), uniform binding size (16 KiB against 64 KiB), color attachments
  (4 against 8), invocations (128 against 256) and workgroup sizes x and y (128 against 256).
  Native limits can also be below those of wgpu on the same device: buffers of 256 MiB (until L-43), 2048 bytes
  of vertex stride. On native, a fragment output at a location at or above `max_color_attachments`
  is `LimitExceeded`, also without a color target; workgroup memory over the device, and fragment
  outputs with storage buffers over the device, are `LimitExceeded` instead of `Backend`. In the
  leaf: `Adapter::limits`, `DeviceLimits`, `Error::Limit`; a set takes 1000 bindings, was 32.
- **Affects.** Every consumer that requests `Provider::Native`. One that passes
  `Limits::default()` and must run on small devices; one that assumes the default limits after
  asking for `adapter.limits()`, above all alignments, which are now the device's.
- **Rework.** Ask for what the program needs, at most `*adapter.limits()`, and read
  `Device::limits` instead of constants. Handle `LimitExceeded` from `request_device`.
- **Verify.** `tests/limits.rs` on the target device (`--features native -- --ignored`).
- **Status.** done: the renderer reads `Device::limits`, and its CI draws the same pictures with the
  least limits.

### L-32 Native buffers move to memory of the device

- **Change.** On native, a buffer without `MAP_READ` or `MAP_WRITE` lives in device-local memory
  where the device has it (DECISIONS #67, #68). Contents and order are those of before. What a
  program can notice: `write_buffer` to a buffer in use no longer waits for the GPU; a
  `read_buffer` from memory the host cannot map waits for all earlier submissions, not only for
  the last that used the buffer; the leaf holds up to 36 MiB of host memory for staging, next to
  the 512 MiB budget (which follows the card since L-43); `write_buffer` can be `OutOfMemory` when no staging block can be made, and
  if it is longer than 4 MiB it may then have written a prefix. In the leaf: `BufferUse::mapped`
  is new, and a buffer allocated without it is written and read by staged copies; `Device::write`
  and `Device::read` keep their signatures; `BufferMemory` and `Device::buffer_memory` are new.
- **Affects.** Consumers that request `Provider::Native`; direct users of the leaf that relied on
  `allocate_buffer` returning memory of the host. No signature changes.
- **Rework.** None for contents. Read back large results with `read_buffer_async`; keep
  `write_buffer` for small data and stream through `upload_buffer`.
- **Verify.** `cargo test -p pragma_rhi_vk --lib staging -- --ignored --nocapture` on the target
  device prints where each kind of buffer lives.
- **Status.** done: on `main`.

### L-33 Surfaces on the native provider

- **Change.** `create_surface` on a native instance succeeds and the frame loop runs unchanged
  (DECISIONS #69, #70); it returned `Unsupported`. No facade signature changes. What a program
  can notice against wgpu is listed in `docs/architecture.md`, "Surfaces of the native
  provider". The first row matters most: a configuration whose size is not the window's gives
  `Outdated` from every `acquire_frame` until the two agree, where wgpu showed a scaled picture.
  Since S10 (DECISIONS #75) `SurfaceCapabilities::current_size` has the size to configure with,
  and `configure_surface` for a destroyed window is `Lost`, on native and wgpu, where it was
  `Unsupported`; it also ends the configuration.
- **Affects.** Engine (`clear` example), renderer and platform once they request
  `Provider::Native`. Direct users of the leaf's presentation profile, which is replaced.
- **Rework.** Facade: after `Outdated`, configure with `current_size`, or with the size in physical
  pixels the window library reports where it is `None` (Wayland, wgpu); skip the configuration while
  a side is zero, and skip the frame on `Occluded` and `Timeout`. Treat `Lost` from
  `configure_surface` as a window that is gone: make a new surface from a living window. Code that
  took `Unsupported` for that case has to match `Lost`. Leaf:

  | Removed | Instead |
  |---|---|
  | `Loader::try_presentation_adapters` | `Loader::instance()?.adapters()?`; `try_adapters` for headless use alone |
  | `Adapter::create_surface(Arc<W>)` | `Instance::create_surface(window)`, by value; pass the `Arc` to share it |
  | `Adapter::open_presenting(&surface)` | `Adapter::open()`, `open_with_tiles` or `open_with_features`; every device presents where it can |
  | `PresentConfig`, `SurfaceInfo`, `SurfaceFormat` | `SurfaceConfig`, `SurfaceSupport`, `TexelFormat` |
  | `Device::acquire_frame(timeout)`, `discard_frame(frame)` | the same with `&mut Surface`; `Frame` has a texture and a view of the device |
  | `Device::present_clear(frame, color)` | `dispatch` a stream with a pass that clears `frame.view`, then `present_frame(&mut surface)` |
  | `Device::frame_probe` | copy `frame.texture` to a buffer |
  | `Device::release_surface`, `Surface::in_use` | `Surface::unconfigure`, or configure it on the new device; `Surface::has_swapchain` |
  | `Device::surface_extent` | `SurfaceSupport::extent` |
  | `SurfaceFault::{ZeroExtent, Format, ImageCount}` | `Occluded`; `Configuration`; none, the image count is chosen within the surface's bounds |
- **Verify.** `cargo test -p pragma_rhi --all-features --test window -- --ignored --nocapture
  --test-threads=1` in a desktop session.
- **Status.** done for renderer and engine (`Outdated`, `Lost`, `Occluded`, `Timeout`,
  `current_size`); open for platform and runtime (L-07).

### L-34 Native pipelines compile on the executor

- **Change.** On native, `compile_render_pipeline` and `compile_compute_pipeline` validate on the
  calling thread and compile on the executor's blocking pool, as on wgpu; they compiled before they
  returned (DECISIONS #77). So a pending native pipeline is not ready at once, driver errors come
  from `poll_*` and `wait_*` and not from `compile_*`, and so does `RhiError::Task` when the pool
  is full. Compilations of one device run side by side. On every
  provider a pipeline that arrives after its shader module was destroyed is no longer cached
  (#78). Leaf: `begin_compute_pipeline`, `begin_render_pipeline`, `finish_pipeline`,
  `settle_pipelines`, `pipeline_builds` and `PipelineJob` are new.
- **Affects.** Consumers that request `Provider::Native` and took the result of the first poll for
  granted; those that worked around the hitch or the growing cache.
- **Rework.** Poll once a frame and draw with the old pipeline meanwhile. Remove calls of
  `clear_pipeline_cache` that only served hot reload.
- **Verify.** `cargo test -p pragma_rhi --no-default-features --features native --lib background --
  --ignored`; `late_pipelines_are_not_cached` in `tests/lifetimes.rs`.
- **Status.** done: the renderer polls its pipelines each frame.

### L-35 Texel loads outside an image

- **Change.** On native, a texel load outside its image read zero in every component on every
  device. Now it is what the device's own check returns, zero with an alpha of 0 or 1 where the
  format has none; without that check it is a texel of the image (DECISIONS #79). wgpu always did
  the same. Pass times start when the work before the pass has ended (#80). Leaf:
  `ImageLoadGuard`, `AdmittedModule::with_guard`, `Adapter::image_load_guard` and
  `Device::image_load_guard` are new; `AdmittedModule::new` writes `Clamp`, was zero.
- **Affects.** Shaders on `Provider::Native` that load outside an image and count on zero. Those
  who compare native pass times with older ones.
- **Rework.** Compare coordinates with the image's size in the shader where the value outside
  matters. A constant mip level of zero costs nothing; prefer it to one from a buffer.
- **Verify.** `cargo test -p pragma_rhi --all-features --lib guards -- --ignored --nocapture`.
- **Status.** done: on `main`.

### L-36 Too many allocations, memory and CPU times on native

- **Change.** On native a buffer, texture or readback beyond the device's count of memory
  allocations is `LimitExceeded` with `live_memory_allocations`, was `OutOfMemory`; in the leaf
  `Error::Limit`, was `Error::Memory` (DECISIONS #81). `Device::memory_report` is `Some` there,
  and `SubmitCpuTime::record` and `queue` are `Some`. On every provider the staging buffers of
  small readbacks stay allocated, at most 4 MiB. New: `Surface::simulate_window_loss` on Null.
- **Affects.** Code that matches `OutOfMemory` to ask again later, such as the renderer's picking;
  tests that expect `None` from native, or that Null's `allocated_bytes` returns to its old value
  after a readback.
- **Rework.** Match `LimitExceeded` too. Compare live handles, or `allocated_bytes` after the first
  readback.
- **Verify.** `cargo test -p pragma_rhi --all-features --lib upload -- --include-ignored`.
- **Status.** done: the renderer handles `LimitExceeded` when picking.

## V6 entries (Vulkan only)

### L-37 The feature `wgpu` is gone, `native` is the default

- **Change.** The wgpu provider and Direct3D 12 are removed (DECISIONS #83). Features: `native`, on
  by default. `default-features = false` is Null alone. A default build has no dependency on wgpu,
  pollster, Direct3D or a WGSL front end; the dependencies of a build for Windows and Linux are
  `ash` and naga's SPIR-V parts. The Vulkan library is opened at run time.
- **Affects.** Every manifest that names the feature `wgpu`, also behind a feature of its own: Cargo
  refuses to resolve it, whether or not the feature is on. Programs on Windows machines without a
  Vulkan driver.
- **Rework.** Remove the feature. Drop `default-features = false` or keep it with
  `features = ["native"]`, both build the same.
- **Verify.** `cargo tree -e normal` has no `wgpu`; a check like `[graph]` in `layers.toml`
  keeps it so.
- **Status.** done for ui, editor and engine; open for renderer (L-40) and audio.

### L-38 Opening an instance, and what is left of `Backends`

- **Change.** DECISIONS #84.

  | 1.2 | 2.0 |
  |---|---|
  | `Instance::new` listed adapters of wgpu, or of Null alone in a build with only `native` | every backend of the mask: GPUs first, the null adapter last |
  | the reason for a missing GPU was in `try_adapters()` only for `try_new` | also for `new`: `try_adapters()` returns it when Vulkan was asked for and has no adapter, also next to a null adapter |
  | `Instance::try_new(desc, Provider::Native)` | the same: this provider or an error at once. Such an instance has no null adapter and no null surface |
  | `Provider::Wgpu`, `Backends::DX12`, `Backend::Dx12` | removed |
  | bits of `Backends`: 1, 2, 4 | `VULKAN` is 1 and `NULL` is 4 as before; 2 is reserved |
  | `ProviderError` | also `Clone`, `PartialEq` and `Eq` |

  `Provider::Native` and `Backend::Null` have other discriminants, which matters only to code that
  casts them to integers.
- **Affects.** Programs that call `Instance::new` with a build that has `native`: they now get the
  GPU, and Null comes last where it was the only one. Settings that store the bits of `Backends`.
- **Rework.** Replace `VULKAN | DX12` with `VULKAN`. Read stored bits with
  `Backends::from_bits_truncate`; a setting of Direct3D 12 alone becomes empty, for which the
  program should choose `VULKAN` and say so. A headless program that must not touch a GPU opens
  `InstanceDescriptor::null()`. Do not cast the enums.
- **Verify.** `tests/providers.rs`: `new_opens_every_backend_of_the_mask`,
  `try_new_opens_exactly_one_provider`, `backend_bits_are_stable`.
- **Status.** done for ui, editor and engine; open for the renderer's examples (L-40).

### L-39 Shaders are SPIR-V

- **Change.** `ShaderSource::Wgsl` is gone, and with it `SourceLocation`, the field `location` of
  `RhiError::Shader` and `RhiError::UntrustedShader` (DECISIONS #85). `ShaderSource::default()` is a
  module of no words, which is refused with the rule `header`; it was an empty WGSL module, which
  was valid. A module without an entry point is refused; as WGSL it was accepted.
- **Affects.** Programs with WGSL. Code that names the removed items.
- **Rework.** Compile to SPIR-V when the application is built (L-10). Errors of the source come from
  that compiler; `RhiError::Shader { message }` is about a module naga cannot read.
- **Verify.** Workspace build of the consumer against 2.0; its shaders created on native.
- **Status.** done for renderer, ui, editor and engine: no WGSL and none of these names on `main`.
  Open for audio's future kernels.

### L-40 The renderer's own change

- **Change.** The renderer stays on `9deafd4` until this is done. Its library needs no change:
  against this branch, `pragma_renderer` compiles once the feature lines are gone.
- **Affects.** renderer, then ui, engine and editor, which pin the same revision (L-08).
- **Rework.**
  1. `Cargo.toml`: the new `rev`, `version = "=2.0.0"`. Remove the feature `wgpu` from
     `pragma_renderer_core`, `pragma_renderer` and `samples/gallery`, and its row from the table in
     the docs of `pragma_renderer`. While one of the three lines stands, nothing resolves.
  2. `crates/pragma_renderer/examples/support/adapter.rs`: remove `--provider wgpu`,
     `Backends::DX12` and the name `warp`. The six examples and `samples/gallery` that use
     this module then compile.
  3. `crates/pragma_renderer_core/tests/support/gpu.rs`: remove `"wgpu"` from
     `PRAGMA_RENDERER_PROVIDER`.
  4. Comments that explain by wgpu, in `lib.rs` and in the examples `views_pick`, `frame_budget`,
     `custom_shader`, `pass_images`, `ui_path` and `shared_device`.
  5. `layers.toml` or `deny.toml`: forbid `wgpu*`, as ui, engine and this repository do.
  6. CI, and what replaces each comparison:

  | Job or step | Checks today | Replacement |
  |---|---|---|
  | `native`, "compare with wgpu", `pass_images` and `compare_passes.py` | every pass image, native against wgpu, on one driver | Needed. Commit the images of the last run in which both agree, or their hashes for the Mesa of the runner, as `tests/expected` here. The comparisons with `--prepass`, `--no-prepass` and `--minimum-limits` stay as they are: they compare native with itself. |
  | the same step, `ui_path` and `views_pick` | the `frame` lines (hashes, picks) are equal | Needed. Commit the `frame` lines of `--lockstep`. The hashes hold for one version of Mesa; the picks hold everywhere. |
  | `gpu-media` on lavapipe | shader tests, `ui_path`, `views_pick`, `custom_shader`, videos through wgpu | None for the tests: `native` runs the same programs. The videos: make them from the native run. |
  | `gpu-media` on WARP | the same through Direct3D 12, and the E4 diagnostics through FXC | None: neither exists any more. `native` runs `--quick-diagnostics`. Windows: lavapipe as in this repository (DECISIONS #86), or the GTX 650 by hand. |
  | `media` | joins the artifacts of both adapters | Falls away with one adapter. |
  | `without-wgpu` | no wgpu in the default graph | The check of point 5; `cargo test --workspace` there covers the default features and stays. |
- **Verify.** Its CI. The trial against this branch is in the V6 review record of `docs/roadmap.md`.
- **Status.** open.

## Entries after V6

### L-41 Arrays of cube maps are an optional feature

- **Change.** Shaders may sample a `TextureCubeArray` (DECISIONS #87). The device must be created
  with `DeviceFeatures::CUBE_ARRAY_TEXTURES`. Without it such a shader, and a view of dimension
  `CubeArray`, are `RhiError::UnsupportedFeatures` on native and on Null. Until now such a view was
  created without asking on Null and where the adapter had the feature; no shader could read it on
  native.
- **Affects.** Code that creates views of dimension `CubeArray`. The consumers were not searched for them.
  The renderer's reflection probes will.
- **Rework.** `adapter.features() & DeviceFeatures::CUBE_ARRAY_TEXTURES` in
  `request_device_with_features`; where it is missing, choose another way to draw. The number of
  cubes comes from `GetDimensions` since #98.
- **Verify.** `cargo test -p pragma_rhi --test cube_arrays -- --include-ignored`.
- **Status.** open for renderer.

### L-42 What the renderer had to go around

- **Change.** Nothing stops compiling. Three errors became successes (DECISIONS #92, #94, #95): a
  copy of a part of a depth texture, a depth attachment without operations, and on native a binding
  of a multisampled texture. The rest is new and is used by asking for it.
- **Affects.** The renderer's ways around the RHI in its `docs/roadmap.md`. Code that took one of the
  three errors for a probe; none is known.
- **Rework.** For each item, when the renderer wants it:

  | Item | Instead of the way around |
  |---|---|
  | memory | `device.memory_budget()?.available()` before the large textures of a level, and `measured` to know whether other programs are counted. The limit of the device is part of the answer (L-43) |
  | shader modules | `compile_shader_module(&desc, &executor)`, then `poll_shader_module` once in a frame; pipelines after that |
  | instances | nothing. A lock of the renderer's own around them can go |
  | motion vectors | `TextureFormat::Rg16Float` |
  | what a card can do | `device.format_capabilities(format)?` once after the device is made |
  | shadow atlas | `copy_texture_to_texture` between two textures of one depth format, with `COPY_SRC` and `COPY_DST` |
  | casters before the near plane | request `adapter.features() & DeviceFeatures::DEPTH_CLAMP`; `create_render_pipeline_with(&desc, &RenderPipelineOptions::default().with_depth_clamp(true))` |
  | the copy of the scene's depth | `RenderPassDepthStencilAttachment::read_only(view)`, pipelines with `depth_write_enabled: false`, and a group with the same texture. Without `DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL` in `adapter.features()` only the read of a fragment's own texel is guaranteed: keep the copy for ambient occlusion and blurs there |
  | resolve of depth | `Texture2DMS` with `BindingType::Texture { multisampled: true, .. }`, sample type `Depth` or `Float { filterable: false }`, by how the shader declares it |
  | depth from a shader | `SV_DepthLessEqual`, `SV_DepthGreaterEqual` as they are |
  | halves | `unpackHalf2x16ToFloat(word)` for `f16tof32`, `packHalf2x16(float2)` for `f32tof16`. Where a test job sets `GALLIUM_OVERRIDE_CPU_CAPS=sse4.1` for lavapipe, set `LP_NATIVE_VECTOR_WIDTH=128` instead (DECISIONS #99) |
  | layers | `GetDimensions` as it is; the uniform that carried the number can go |
- **Verify.** `cargo test -p pragma_rhi --test depth --test reads --test capabilities -- --include-ignored`.
- **Status.** open for renderer.

### L-43 The memory limit follows the card, and Null refuses two things more

- **Change.** Nothing stops compiling. A native device takes up to seven eighths of the card's memory
  (all but 512 MiB of a large one), no longer 512 MiB, and buffers that the host maps have a limit of
  their own (DECISIONS #100). `max_buffer_size` and `max_storage_buffer_binding_size` in
  `Adapter::limits` can be gigabytes. `MemoryBudget::allocated` counts the device's heap alone.
  `OutOfMemory` carries `limit`, and a creation polls before it returns it. Null refuses shaders that
  leave a loop from inside a `switch` (Slang's `continue`), as native did, and uniform buffer ranges
  that are no multiple of 4 bytes are `InvalidDescriptor` on both (DECISIONS #101).
- **Affects.** A program that relied on failing at 512 MiB, or that creates a buffer of
  `max_buffer_size`. Tests on Null with such a shader or range.
- **Rework.**

  | For | Do |
  |---|---|
  | a level that wants large textures | `device.memory_budget()?.available()`, as before; it is no longer cut at 512 MiB |
  | replacing a large texture by another one | `destroy_texture`, `device.wait(last_use)`, `create_texture` |
  | an error on creation | `OutOfMemory { limit: Some(_), .. }`: free something. `limit: None`: take the lower level |
  | a tool beside a game | `adapter.with_memory_limit(bytes)` before `request_device` |
  | no GPU | show the text of the `ProviderError` from `try_adapters` |
- **Verify.** `cargo test -p pragma_rhi --test capabilities -- --include-ignored`.
- **Status.** open for renderer.

### L-44 What the review of the 2.0 line found

- **Change.** No signature changes, and code that compiles goes on compiling: `RhiError` was
  `#[non_exhaustive]` before its new variants. What behaves in another way:
  a wait for the GPU ends after 60 s with `GpuHung` and a lost device (DECISIONS #117); a submission
  with more than 262,144 commands or dynamic offsets is `LimitExceeded` on Null as well, and uploads
  that cannot run are `UploadsDiscarded` once instead of an error for ever (#112); `present` and
  `discard_frame` may make a submission of their own, for uploads into the frame (#113); a pending
  pipeline polled on another device is `ForeignHandle` and stays (#116); an indexed draw with a
  vertex range that holds no whole vertex, and a filtering sampler for a depth texture, are refused by the
  facade (#119); shaders are refused by `vector-size` for vectors of other than 2 to 4 components, by
  `control-flow-nesting` for branches without a merge instruction that nest over 128 deep, and by
  `variable-size` for an array over 65,536 bytes that is copied to a value and indexed at run time
  (#114, #115).
- **Affects.** A program that treats `DeviceLost` alone as the reason to make a new device; one that
  counts submissions around `present`; tests on Null with the refused cases. A program that skips empty
  meshes by itself may stop doing so.
- **Rework.**

  | For | Do |
  |---|---|
  | recovery from a lost device | ask `device.is_lost()` after an error, or match `GpuHung { .. }` beside `DeviceLost` |
  | a GPU debugger that stops the GPU | `device.set_wait_limit(None)` |
  | `UploadsDiscarded` | upload again what it counts; the device works on |
  | a pipeline that is no longer wanted | `pending.cancel()`; `has_begun()` tells whether the thread would be saved |
  | the end of loading | `flush_uploads`, `wait`, `trim_uploads` |
  | `let a = buffer[0].big; a[i]` in a shader | `buffer[0].big[i]` |
- **Verify.** `cargo test -p pragma_rhi --test uploads --test device_loss --test render -- --include-ignored`,
  and the shaders of the consumer through `create_shader_module` on Null.
- **Status.** open for renderer.
