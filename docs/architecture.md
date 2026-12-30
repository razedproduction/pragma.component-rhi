# Pragma RHI architecture

**Version 2.0** · [Milestones](roadmap.md#native-vulkan-roadmap) ·
[From 1.2 to 2.0](migration-2.0.md)

The sections up to "Presentation and recovery" describe the native Vulkan provider and what it
owes its consumers. The numbered sections after them describe the crate as a whole. What was
measured against the wgpu provider of 1.x is in
[docs/evidence/v6-wgpu.md](evidence/v6-wgpu.md).

## System boundary

```text
pragma.engine               startup, shared device, recovery, FrameInput
    ├── renderer            graphics passes and rendering kernels
    ├── Physis              optional physics kernels and CPU equivalents
    └── other components    optional compute workloads
              ↓ shared public API
pragma_rhi                  validation, device tables, CommandGraph
    ├── Null                deterministic validation and byte operations
    └── pragma_rhi_vk       ash → Vulkan loader → device

pragma_core                 caller-owned pools, frame graph and blocking jobs
```

Vulkan is the sole hardware API on Windows and Linux. Null remains available
for explicit headless use. A graphical startup must report why it cannot use
Vulkan. It must never count a Null adapter as successful GPU initialization.

The feature `native`, on by default, compiles the Vulkan provider in; Null is always there
(decision #83). `Instance::new` opens every backend of `InstanceDescriptor::backends` and lists
the native adapters first and the null adapter last; `try_adapters` returns the loader's or the
driver's reason when Vulkan was asked for and has no adapter. `Instance::try_new` opens exactly
one provider (decision #84). `Backends` keeps Vulkan at bit 0 and Null at bit 2; bit 1 was
Direct3D 12 and stays reserved. A successful loader probe does not imply a device.
V1 enumerates Vulkan 1.2 adapters with timeline support and opens independent
headless devices. V1 covers buffer operations. The native leaf
checks IDs independently of the facade. Each queue rotates three command
pools and waits only for the chosen slot or an accessed buffer on reuse.
Each buffer has a dedicated allocation. Mappings use whole-allocation cache
maintenance. See "Memory of native buffers" for where a buffer lives and how
queue writes reach it.
Submission places a global transfer dependency before each command and a
host dependency at the end. Only a successful submit commits the slot, last
uses and upload belt. See decisions #36–37 for budgets and tradeoffs.

## Consumer contracts

Snapshot of primary checkouts. Recheck actual integration pins, features and
consumer milestones at each gate. Treat requested additions as upstream work.
Record a decision, validation, negative tests and consumer evidence before a
dependent feature ships. Do not equate every future request with a 2.0 release
blocker. Coordinate version changes where downstream plans still assume RHI
1.x, WGSL or WARP. Avoid introducing GPU dependencies into CPU-only crates.

| Consumer and evidence | RHI contract and verification |
|---|---|
| Audio M9 A1–A8 (`pragma.component-audio/docs/gpu.md`) at 6e04c76 | V0/V1 allow several surface-free devices per adapter, each with a single owner, distinct handles and loss reporting (A6). Also allow tasks in a borrowed CommandGraph (A7). Test foreign handles and injected per-device loss. Physical adapter failure can affect every device. |
| Audio compute (RHI 1.0.0 locked, optional GPU crate currently a scaffold) | V2a covers in-pass timestamps, indirect dispatch, optional subgroups, submission-specific nonblocking polling and Null validation (A2–A5, A8). Test delayed readback and CPU continuity outside the audio callback. Track BLAS/TLAS build, refit and compute ray queries separately as optional A1 before hardware ray workloads. Require a supported GPU for ray tests and preserve CPU fallback. |
| Renderer §13 (`pragma.component-renderer/docs/architecture.md`) at 2f32c5d | Preserve reusable recording and optional BC1–7 and ASTC 4×4 LDR (1.2). V3 tests dynamic stencil reference and blend constant for M5, indirect and indexed indirect draws for M6, with V2a indirect dispatch. Validate bounds and resource lifetimes. M8 needs reusable validated render bundles and per-pass timestamps. Track counted multi-draw and texture binding arrays separately as later optional features. |
| Profiler P3 (`pragma.plugins-profiler/docs/roadmap.md`) at ffbd6f9 | V2a/V3 resolve queries asynchronously with frame and pass identity. Test delayed delivery through renderer FrameReport. Distinguish unsupported timings from valid zero time and Null synthetic zero. No direct profiler access to Vulkan. |
| Physis M9 (`pragma.component-physics/docs/solvers.md`) at 48fbd2e1 | V2a and V5 cover §3.4, component CPU references, bounded next-tick polling and Strict replay. Physis uses the host device. Its queue policy does not constrain audio. |
| Math (`pragma.component-math/docs/architecture.md`) at c026e84 | V2/V3 use existing Mat4 and Vec4 GPU writers as layout fixtures. Verify matrix order, +Y up NDC, depth 0..1, top-left textures and winding with asymmetric geometry. Apply backend coordinate conversion once. |
| Platform (`pragma.component-platform/docs/architecture.md`) at 6ce3194 and runtime (`pragma.component-runtime/docs/architecture.md`) at 1b720d1 | V0 preserve raw-window-handle 0.6. V4/V5 test handle lifetime, resize, loss, reconfiguration, frame pacing and shutdown with engine clear. Keep window ownership outside RHI. |
| UI (`pragma.component-ui/docs/architecture.md`) at fd6eca4, editor 722b506 and engine 4b19c93 | V5/V6 migrate DX12 selection in ui_gallery_gpu and editor_mock_gpu as well as engine and renderer. Exercise atlas and mesh restoration, scissor, blending and picking after recreation. UI and engine currently lock RHI 1.0.0. Verify actual renderer bridge pins before integration. |
| Animation (`pragma.component-animation/docs/architecture.md`) at 68abb16 and assets (`pragma.component-assets/docs/architecture.md`) at b178cd5 | V3/V5 test skinning matrices, mip uploads, compressed texture rows and replacement through the renderer. Animation supplies poses and assets supply data. Neither owns GPU execution. |

Use the existing pragma_core re-export and caller-owned pools. No concrete
direct RHI requirement was found in the initial AI, ECS, input, character or
vehicle scan. Keep speculative workloads outside release gates. Verify actual
consumer graphs with optional features enabled and disabled.

## Native boundary and device profile

`pragma_rhi_vk` is a lower layer than `pragma_rhi`. It owns the loader,
instance, device, memory, queues and presentation. Translate descriptors and
errors at the boundary. Never expose raw Vulkan objects through the RHI.
The lower crate has a safe API of its own. Its opaque objects must enforce
device identity, live dependencies, valid ranges and legal state transitions
even when callers bypass the front end. Share checked types through a lower
leaf if necessary. Neither lower layer may depend on the facade.

The approved unsafe budget covers native Vulkan implementation only. Retain
`#![forbid(unsafe_code)]` in the facade and Null. Decisions #34–36 amend
#6 and #8. Audit each file against the PR base in `layers.toml`. Require local `// SAFETY:` arguments for ownership, synchronization,
pointer validity and lifetimes. Unwind partial construction in reverse
dependency order. Keep the loader alive through the final native call.

Target Vulkan 1.2 with timeline semaphores, core barriers, render passes and
framebuffers. This accommodates the development GTX 650 without requiring
dynamic rendering. Verify features, formats and limits on each adapter.
Enable only negotiated capabilities, including independent BC and ASTC
requests. Headless creation needs no surface. For presentation, initially
require one graphics, compute and transfer capable queue family that can
also present to the selected surface. Diagnose unsupported combinations.

## Submission and resource lifetime

Preserve the [handle and pinning rules](#3-resources), device limits and
single-owner device. Check memory requirements, alignment, memory type,
allocation counts and budgets before allocation. Initialize unread regions
before exposing them. Bound staging, descriptor and command pools. Flush host
writes and invalidate completed reads over correctly aligned non-coherent
ranges. Reuse storage only after its last CPU and GPU users finish.

1. Record handle-based commands on the caller's core pool. Consume buffers in
   graph order regardless of worker count. Recording does not pin resources.
2. Resolve and validate the entire batch, including dynamic offsets and
   pending uploads. Reserve retirement records before native submission.
   Preserve queue-write, staged-copy and command order.
3. On one serialized queue, derive barriers from prior and requested access,
   stage and image layout per affected range or subresource. Track tentative
   state across passes and command buffers. Graph order alone cannot resolve
   Vulkan memory hazards.
4. Commit new state and a monotonically increasing timeline value for each
   accepted `SubmissionIndex`. Never wrap. A rejected batch leaves pending
   uploads available and publishes no completion. Device loss ends the epoch.
5. Poll or wait for completion. Retire frame slots, uploads, async readbacks
   and native dependencies together. A destroyed handle becomes stale
   immediately. Keep views, descriptors, pipelines, memory and command pools
   alive through their last submission. Do not rely on wgpu reference counts.

Keep the existing frames-in-flight bound and Null latency model. Apply
backpressure at pool limits. Avoid device-wide idle waits in normal frames.
Null executes transfers and clears. Shader execution requires a Vulkan test.

## Component compute

Compute must work without a renderer, window, swapchain or graphics pipeline.
Each device has one owner responsible for submissions. The host can lend its
recording graph or delegate an independent device to an audio worker. A component supplies its own Slang
kernels, resource requirements, variants and CPU implementation. It records
passes using public RHI handles and declared graph accesses. The host resolves
capabilities and budgets before enabling a workload. No component needs an
ash dependency, private queue or worker thread. CPU-only builds can omit RHI.

The 1.2 API already has compute pipelines, direct workgroup dispatch and
asynchronous readback. The table describes the component target. V2a verifies the bounded subset below.

| Requirement | Contract |
|---|---|
| Large storage arenas | Check alignment, range limits and arithmetic. Use bounded suballocations. Permit physical reuse only after the previous range's last access is ordered and complete for reuse. |
| GPU-generated counts | Add indirect dispatch with validated usage, offset, alignment and argument span. Bound generated counts to device limits before execution, including overflow and empty workloads. |
| Kernel capabilities | Query integer storage atomics, subgroup operations and timestamp support. Supply a portable scan path without subgroups. Include specialization values in pipeline identity and predeclare quality variants. |
| Shared GPU outputs | Order storage writes before subsequent compute, vertex, indirect or sampled reads. Pin the same device resources through the final consumer. Render-only outputs stay on the GPU. |
| Scheduling | Start with one queue. Optional overlap needs measured benefit, per-queue completion tracking, semaphore dependencies and ownership transfers across exclusive queue families. Preserve graph order for conflicting accesses. |
| Profiling | Read timestamp results asynchronously where supported. Report unavailable measurements explicitly. Include upload, synchronization and readback costs in CPU/GPU comparisons. |

Use a bounded, reusable readback ring for small CPU results. Tag requests by
device epoch, workload and source tick. Poll without waiting. Ring exhaustion
returns backpressure. A dropped or timed-out result cannot release a slot
still in GPU use. Discard stale generations and late duplicates. Keep timing
policy in the consumer and record externally observed readiness and failures
through FrameInput for replay.

### V2a checked scan profile

With the native feature, query Device::scan_capabilities first. During
loading call Device::prepare_scan once per required subgroup setting with
the executor, trusted compiler installation, user cache and a Request.
Only the subgroup and timestamps fields affect preparation. The operation
waits for the core blocking worker and installs resources on the owner
thread. Finish or cancel outstanding work and allow retirement before
changing the prepared set. Keep preparation outside simulation and audio
callbacks. Null performs validation without disk access or an SDK.

Each of two slots owns one private 3116-byte host-visible allocation with
storage, transfer and indirect usage. Each requested shader variant retains
its own descriptor, command pool, fence and two specialized pipelines in
each slot. At most eight pipelines exist. Timed preparation adds one query
pair per slot for that variant and covers untimed submissions too. A later
upgrade adds only the query pools. Both profiles share the slot allocation
under one pending ticket. Partial failure keeps completed profiles for retry.
The device admits a request only when both slots support it.

The standalone consumer in crates/pragma_rhi/tests/scan.rs provides a CPU
oracle. Null returns Validated. Native submit_scan returns Unprepared for
a missing profile, Busy for saturation or Queued with a device-bound ticket.
The consumer can use a prepared portable path or continue on CPU. Neither
submit nor poll loads artifacts or builds pipelines. Device::scan_pipeline_builds
counts creation attempts in this epoch. The passes share one buffer on one
queue. Graphics consumers and cross-queue transfers remain open.

A ticket uses a process-wide non-wrapping serial checked against the owning
device's pending slots. Poll once per tick with poll_scan. A pending fence
returns None immediately. After completion, read optional timestamps without
WAIT, mask the counter delta to valid bits and return the input workload,
tick and pass. One interval covers both dispatches and the argument copy.
Zero is a valid duration. Consume once or explicitly call cancel_scan on
timeout. Losing a ticket without cancellation leaves its slot occupied until
teardown. A canceled slot stays pinned until submission or preparation observes
its fence. Loss closes the epoch and teardown follows decision #42.
The consumer owns deadline, CPU continuity and FrameInput reporting.

### Physis integration

The target consumer is Physis M9 (physics decisions #24 and #25, solvers
§3.4). Physis owns sort, scan, compaction, fixed-order reductions, grids and
signed distance fields. Upload body proxies once per step. A dense wind field
or particle grid can feed rendering directly and return only compact forces.

Dispatch at tick N and poll at N+1. This is a consumption target, never a
GPU deadline guarantee. Retain the last valid field if late. On a configured
timeout, device loss, allocation or pipeline failure, switch the affected
solver to its reduced-resolution CPU path at the next tick. Retry after
backoff using fresh resources. Required graphics failures still fail startup.

Keep authoritative rigid bodies and Strict gameplay on tier A CPU results.
Only SameMachine and Local worlds may apply tier B GPU forces. Test tier B
repeatability on the same GPU, driver and build using fixed-order reductions
and bounded fixed-point accumulation. Tier C outputs never contribute forces.
Null validates commands and simulates faults. Run component CPU references
alongside Null for headless goldens. Only actual Vulkan runs verify kernels.

## Slang startup and cache ownership

Each enabled component owns its Slang sources and structural variants. The game ships their
manifest, transitive imports and a pinned platform build of `slangc` with
runtime files and notices. Packaging verifies the import graph against the
compiler. Resolve the tool and imports from the installation. Players need
neither network access nor a shader SDK.

After device selection the engine requests variants for the enabled feature
profile and quality settings. Safe RHI tooling checks the shader cache before
starting any process. Deduplicate misses on the core blocking pool. Bound
concurrency, output, diagnostics and execution time. Cancel and reap children
on failure or exit. Keep window events and a loading indicator independent
of gameplay pipelines. Install results in stable order on the owner thread.
External completion affecting simulation enters through `FrameInput`.

| Cache | Identity and contents | Lifetime and invalidation |
|---|---|---|
| Shader artifacts | SPIR-V and reflection keyed by source and import contents, compiler build, target, flags, defines, stage, entry point, schema and code generation features | Per user on disk. Recompile only missing or rejected variants. Driver changes alone preserve valid artifacts. |
| RHI pipeline objects | Complete pipeline descriptor and device-local module and layout serials | In memory on one device. Evict on dependency destruction and rebuild on device replacement. |
| Vulkan pipeline data | Opaque driver output with schema, header version, vendor, device, driver version and pipeline cache UUID | Per user when provenance is established. Reset independently on incompatibility. Recreate actual pipelines every launch. |

Bound entry sizes and total disk use. Validate lengths before allocation.
Publish complete entries by atomic replacement and tolerate concurrent games,
interrupted writes and read-only directories. Keep valid in-memory results on
write failure. Synchronize driver cache access and extraction. If provenance
of opaque bytes cannot be demonstrated, start with an empty in-memory driver
cache and leave persistent driver caching open.

### V2a scan bounds review

Decisions #43–44 admit two reviewed instruction streams. Packaging and
runtime use the same scan0.args and scan1.args with Slang 2026.24.2.
Each miss compiles only the selected definition and verifies a dependency
closure of scan.slang alone. The key binds the source, arguments, stage,
compiler version, target platform and schema. A change to one definition
invalidates only its entry. On both cache hits and misses the private
constructor compares the full binary with the matching reference and
the normalized reflection with scan.json. It owns the validated words.
The driver never reads untrusted files directly. The public API accepts
no raw bytecode. Both declare Shader, GLCompute main, local size (32,1,1),
uint32 specialization ID 0 and a single stride-four storage array at set 0
binding 0. Only scan1 requires GroupNonUniform and GroupNonUniformArithmetic.
Require compute-stage BASIC and ARITHMETIC for its reduction and election.

- The descriptor covers words 0 through 775. The host checks n <= 256,
  initializes all words and dispatches max(1, ceil(n/32)) groups directly.
  Even padded invocations have X <= 255. Read-only input spans 8..264
  (exclusive end). Phase zero writes each exclusive prefix once at 264+i.
  Each invocation sums preceding odd flags in input order. This quadratic
  reference algorithm is bounded and intentionally small.
- Word 0 holds n. Atomic add counts odd words at 1, per lane or per subgroup.
  Atomic unsigned min, max and compare-exchange at 2..5 track first and
  last retained index and presence. Lane X=0 alone writes the three words at
  5..8. X groups are ceil(min(n,256)/32), including zero. Y and Z are one.
- Make shader writes visible to transfer and compute. Copy bytes 20..32
  to the disjoint four-byte aligned tail 3104..3116. Order transfer before
  indirect and compute. Phase one dispatches indirectly. Each odd word
  has a distinct prefix below n and writes at 520+min(prefix,255), at
  most word 775. The final barrier publishes shader writes to host reads.
  No host-provided indirect counts, offsets or pipeline constants are accepted.

### Shader acceptance

Fresh and cached modules pass the same checked constructor before Vulkan
use. Check structure, allowed instructions, entry point, required features,
bounds guarantees and access rules. Verify reflection against emitted code
and host layouts, including descriptors, array counts, offsets, matrix
order, strides, stage I/O and workgroup size. Share interface checks with
Null. Recheck device-specific requirements inside the native boundary.

**V2 decision #39.** The runtime recognizes one finite language containing
exactly the reviewed instruction stream in `pragma_rhi_vk/shaders/integer.spv`.
The private constructor compares the entire binary and corresponding
`integer.json` (allow CRLF). Changing a capability, decoration, code word,
binding or reflection field rejects the pair. Both providers receive only
the opaque proof. Vulkan always reads the immutable reviewed words, so a
later disk change cannot substitute another program. Changes to the trusted
pair require another disassembly and bounds review. The CI validator is an
independent Vulkan 1.2 structural check. This closed profile admits no general Slang, user SPIR-V, matrix, array of
descriptors, image access from shaders or graphics entry point; application
shaders take the path of "Shader admission" below.

The SPIR-V 1.5 module declares Shader, Logical GLSL450 and GLCompute main
with local size (8,1,1). Its sole built-in is GlobalInvocationId. Both
OpAccessChain instructions select member zero at offset zero of the single
set 0 binding 0 storage block, then the X invocation index in a stride-four
uint32 array. The sole load and store use that same element. Eight groups
in X and one each in Y and Z cover indices 0 through 63 once each. The
last byte is 255 within the 256-byte descriptor. Multiplication by three
and addition of seven wrap in uint32 and cannot influence addresses. There
are no pointers derived from data, loops or inter-invocation dependencies.
This proof depends on fixed dispatch, layout and the leaf's limit checks.
No optional robust access behavior is needed.

The standalone `Device::integer_tile` probe uses an exclusive temporary
buffer, a single-level, single-layer view and a private two-submit sequence.
A storage dependency separates the dispatches. A transfer dependency orders
the image upload, which initializes every block before the second submission
changes that subresource from transfer destination to transfer source.
A rejected submission publishes no state. An inconclusive queue wait
returns `NativeQueueWait` and closes the epoch. The device holds all probe
resources until teardown confirms completion or Vulkan device loss.
If both the device and sole queue drains fail without confirming loss,
the raw objects, instance and loader remain live until process exit.
The buffer starts zeroed, so two 64-byte
rows at pitch 128 leave zero padding. Both submissions wait on the owning
queue before releasing resources. Use this during loading only. No general
native resource or command graph support for images or pipelines is implied.

With the native feature, query `Adapter::features` and pass only the desired
`DeviceFeatures::TILE_BC1` and/or `TILE_ASTC_4X4` to
`request_device_with_features`. The default enables neither. Both Null and
Native require these specific flags, independently of general texture
features. Native does not advertise general BC or ASTC support. The lower
API uses `Adapter::tile_features` and `open_with_tiles` for the same contract.

Run `python tools/package_slang.py` from the workspace root to stage the
compiler and notices under `target/slang`. The packaging compile checks the
generated manifest and reviewed pair. The runtime embeds the sources and
manifest, uses a caller-supplied trusted compiler root and separate per-user
cache, and starts no process on a hit. It serializes misses on a core blocking
worker, polls output sizes every 10 ms and reaps timed-out children after
30 seconds. Each compiler output is at most 16 KiB. A cache entry can hold
two such outputs, their four-byte split point and the exact trusted key. Temporary files can grow
between polls. The single entry contains its full input key and both outputs.
Atomic replacement is best effort. A concurrent process may duplicate cold
work. No engine loading or driver cache policy is implemented here.

Run the standalone harness with
`cargo test -p pragma_rhi --no-default-features --features native --test slang -- --ignored --nocapture`.
Select the Vulkan ICD with the loader environment when comparing devices.

Discard invalid cache entries and compile once. On fresh failure return a
typed error with variant, stage, entry point and source diagnostics. Route
optional workloads to their declared CPU fallback. Begin
gameplay only after required pipelines are ready. Prepare a new quality
profile in a loading transition and keep the previous one on failure.

## V3 headless graphics

Run from the repository root after staging Slang with
`python tools/package_slang.py`:

```text
cargo run -p pragma_rhi --example rhi_golden -- --compare-closed target/slang
```

The example matches Vulkan adapters by name and PCI IDs. Select a single
ICD when these are ambiguous. The comparison uses the full bytes the facade
drew, two independent preparations of the closed profile and resident replay.
It does not bless hashes; the golden images are compared apart from it.

The leaf exposes a closed profile (decision #45). Five Slang stages use
the same binary and reflection admission as #39. The trusted startup
caller loads them before preparing a scene. Each prepared scene owns a
headless logical device, pipeline, command pool, immutable recorded batch,
fence, optional timestamp queries and a bounded arena. This deliberately isolates
the probe from other device work. The general RHI command translator,
renderer bundles and shared device integration are still pending.

- The 64 KiB arena holds tight RGBA8 output at 0, optional 4096 storage
  words at 16384, vertices at 32768, indices at 33792, a single private
  indirect command at 34048 and padded texels at 34560. A scene fixes the
  stride and exact length. Quad indices address vertices 0 through 3.
  The compute grid is 8 by 8 groups of 8 by 8 threads, one store per pixel
  and word. Bindings 3 and 4 are the storage image and word buffer.
- Color input is XY or XYZ and normalized RGBA8. The 80-byte push block
  in `transform.bin` comes from pragma_math c026e84. Concatenate the
  `write_le_bytes` outputs of
  `Mat4::from_cols_array([0.,2.,0.,0., -4.,0.,0.,0., 0.,0.,1.,0., 0.,0.,0.,1.])`
  and `Vec4::new(0.25,0.5,1.,1.)`. Column-major multiplication of
  (y, −x, z, 1) and component scaling reconstruct the input. Transposing
  the matrix changes the asymmetric geometry. A negative viewport height
  performs the only Y conversion. Depth stays in 0..1. Depth uses a
  stencil clear and dynamic equality reference 7. Alpha blending uses
  dynamic constant alpha 1. Four-sample resolve uses a subpass attachment.
- Quad input is XY and UV. Binding 0 is an 8 by 8 top-left image with
  12-texel row pitch. Bindings 1 and 2 are nearest and linear samplers.
  Instance ID requires negotiated shaderDrawParameters. The fragment
  shader samples both before selection. No untrusted descriptor indices.
- One slot stays occupied through collection. Poll checks fence status
  before reading queries or host bytes. Results preserve frame and pass IDs
  and distinguish unavailable timestamps from zero. `gpu_ns` spans the
  whole batch including the copy. Graphics scenes also write a pair around
  the render pass alone (`pass_ns`), at its beginning
  and its end (#47). A failed wait poisons replay. Drop uses #42, including
  retention of the graphics owner if both final drains are inconclusive.

## V5a trusted modules and the native compute translator

**Decision #53.** The registry (`pragma_rhi_vk/src/registry.rs`) is a fixed table of
reviewed Slang 2026.24.2 binaries, each with reflection and a host interface (workgroup
size and, per binding, set, binding, access and minimum range). `TrustedModule::find`
compares whole words, so a changed word, a truncation or an extension is not a module, and
Vulkan always reads the embedded words. The table generalises the single-binary token of
#39 and #44; other SPIR-V goes
through shader admission (#64).

Review of the four added kernels (SPIR-V disassembly and `spirv-val --target-env vulkan1.2`;
reproduced byte for byte by `tools/package_slang.py`):

- `reduce` (256 threads): reads `input[i]` only when `i < params.n && i < length(input)` (`GetDimensions`
  for the runtime array), sums in workgroup memory behind barriers, writes `partials[group]`
  from lane 0 only when `group < length(partials)`.
- `scanblock` (256): inclusive Hillis-Steele scan in workgroup memory; loads and stores are
  guarded by `i < params.n && i < length`; the block total (`shared[255]`, dead lanes hold 0) goes to
  `sums[group]` from lane 255 only when `group < length(sums)`.
- `scanadd` (256): adds `sums[group - 1]` (read only for `group >= 1`, `group - 1 < length`)
  to each guarded element.
- `particle` (64): returns at once when `i >= params.n` or `i >= length(particles)`; other
  accesses touch `particles[i]` only. Integer fixed-point arithmetic is wrapping, so results
  are deterministic and equal to the CPU oracle in the test.

`clampargs` (64 threads) is the translator's own kernel: it treats the scratch buffer as
triples and replaces every triple with a count above 65535 in any dimension by (0, 0, 0);
thread `i` touches only words `3i..3i+2` and only when `i < length / 3`.

Every storage access is therefore bounded by `i < n` and by the bound range, independent of
the dispatch size, and `robustBufferAccess` is enabled where available as a second layer.

The translator (`transfer/dispatch.rs`) validates the whole command stream against the
device's objects before recording: ids and owners, layout equality per set, dynamic offsets
(count, alignment, range), the module's minimum range per binding, workgroup limits, indirect
usage and bounds. It then records one command buffer with a global memory dependency before
each data-moving command and a host barrier at the end, and submits on the timeline.
Layouts and pipelines are structural: an equal description gives the same object. Bind groups
of one layout share descriptor pools (below). Known tradeoffs: no per-range barriers,
indirect counts are copied into private scratch and clamped on the device before the
indirect dispatch (counts above 65535 dispatch nothing, DECISIONS #55), no push constants.

### Compilation on other threads

Decision #77, `transfer/jobs.rs`. `begin_*_pipeline` validates, takes a place in the table and
returns an id and a `PipelineJob`; whoever runs the job enters the driver. The device's owner learns
of ended jobs in `settle_pipelines`, which `poll`, `begin_*` and `finish_pipeline` call, and nobody
else touches the tables.

| While a job is outstanding | What happens |
|---|---|
| pipeline and layout are released | both stay until the job is dropped |
| the job is dropped before it ran | nothing is compiled, unless an equal request has a job too |
| the device is lost | jobs that have not entered the driver end with `Lost` |
| the device is dropped | it waits for jobs inside the driver, not for queued ones; those end with `Lost` |
| the table is full | the job's pipeline counts; the next create is `LimitExceeded` |

### Lifetimes of layouts, pipelines and bind groups

Decisions #72 to #74 and #76, `transfer/lifetime.rs` and `transfer/pools.rs`. An object lives while any of these holds:

| Object | Handle | Users | GPU |
|---|---|---|---|
| Set layout | one for each create | pipeline layouts, bind groups | through its users |
| Pipeline layout | one for each create | pipelines | through its pipelines |
| Pipeline | one for each create; private kernels of the leaf | outstanding jobs (#77) | last accepted submission that names it |
| Bind group | one for each create | none | last accepted submission that names it |

Pipelines and groups that wait for the GPU sit in one heap ordered by submission, which `poll`
drains together with buffers and images. Freeing one frees the layouts it was the last user of.
A recorded stream that was not submitted holds nothing: submitting it after a release is an error.
In the facade a pipeline's handle, the cache and compilations in flight share one count, and the
last to go releases the leaf's handle (#73).

Limits count live, distinct objects: 8192 of each kind (`MAX_OBJECTS`) and 16384 groups
(`MAX_GROUPS`). A create at the limit first frees what completed, waits for what only waits for the
GPU, and in the facade drops pipelines only the cache keeps; then it is `LimitExceeded` with
`live_bind_group_layouts`, `live_pipeline_layouts`, `live_compute_pipelines`,
`live_render_pipelines` or `live_bind_groups`. Creating, finding an equal object, binding and
releasing do not depend on how many are alive. What does: destroying a shader module or pipeline
layout walks the facade's pipeline cache, as before, and so does a create at the limit.

A group's descriptor set comes from a block, one Vulkan pool for sets of that group's layout alone
(#76). A layout's first block has room for 4 sets, and each further one doubles what the layout has,
up to 128 in a block. A set is allocated when a group first needs it. Where the heap above frees a
group, the set goes back to its block, and the next group of the layout writes it again; nothing
else decides about reuse, so a set in use is never written. A block that no group uses is kept as a
spare, at most 32 in a device, and the longest unused goes first. A block with one group left stays,
so memory follows a peak down only as blocks empty. Blocks are destroyed before their layout.

## Shader admission

**Decision #64.** On the native provider a registry binary keeps its words. Any other SPIR-V
module is read, checked and written anew, and Vulkan gets only what `pragma_rhi_vk` wrote:

1. `pragma_rhi/src/screen.rs` bounds the size and the structure of the words on every provider,
   and on native names what is outside the subset.
2. naga parses and validates.
3. `pragma_rhi_vk/src/admit` trusts none of that. It checks the subset on naga's module
   (`rewrite::subset`), validates, inserts guards (`rewrite::rewrite`), validates again, reflects
   the host interface (`interface`), writes one SPIR-V 1.4 module per entry point and checks the
   words (`finish`).

**Subset.** Vertex, fragment and compute stages; 32-bit integers and floats, bool, vectors,
matrices; structured control flow; uniform and storage buffers, workgroup, private and local
memory; 32-bit atomics on buffers and workgroup memory; sampled 2D, 2D array, 3D, cube and cube
array textures, single samples of 2D multisampled textures, depth textures, filtering and
comparison samplers; a depth written with or without a bound; write-only or read-write storage
textures in `rgba8unorm`, `rgba16float`, `r32float`, `rgba32float` or `r32uint`; capabilities
Matrix, Shader, SampledCubeArray, ImageQuery, DerivativeControl and DrawParameters.

**Arrays of cube maps** (#87) need `DeviceFeatures::CUBE_ARRAY_TEXTURES`, which
`Adapter::features` offers where Vulkan has `imageCubeArray`. On a device created without it
`create_shader_module` refuses a module that has such a texture, whether or not an entry point uses
it, and `create_texture_view` a view of dimension `CubeArray`, both with `UnsupportedFeatures` and
the same on Null. The index chooses a cube of the view; one outside is clamped by Vulkan. It should
be a whole number: SPIR-V rounds the layer, and naga cuts off its fraction, as for 2D arrays.

**Samples, depth, halves, layers** (#95 to #98). `Texture2DMS.Load` works for color and depth,
arrays of them and `SV_SampleIndex` do not. `SV_DepthLessEqual` and `SV_DepthGreaterEqual` are a
promise that the driver may use for a test before the shader runs; a shader that breaks it gets a
wrong depth test and no error. `unpackHalf2x16ToFloat` and `packHalf2x16` stand in for `f16tof32`
and `f32tof16`, which need 16-bit types. lavapipe on a processor without F16C
crashes on the former (#99). `GetDimensions` gives the layers of a 2D array and the
cubes of an array of cubes, of the view and not of the texture.

**What becomes defined.** An index out of range is clamped to the last element,
but for read-only storage buffers (below); a texel outside
an image is not written, and reads what the table below says; a shift count is taken modulo 32; `x / 0` is `x` and
`x % 0` is 0; `MIN / -1` is `MIN` and `MIN % -1` is 0; a float out of range becomes the largest
or smallest integer a float holds exactly, and a NaN becomes 0; a comparison with a NaN is
false, and `!=` and a negated comparison are true (#107); workgroup memory starts as zero.

**Loops** (#105). A loop that never ends is undefined, so each one that may not gets a counter that
leaves it after 2^64 turns. It costs time in every turn. `for (uint i = a; i < b; ++i)`
needs none, if the loop writes neither `i` nor `b`, and `b` is no element of a storage buffer read in the condition.
With `i <= b` the bound must be a constant, or `min(b, constant)`. A `while` over floats and a condition
`i < n && other` are counted: write the second test as an `if (!other) break;` in the body. `cargo run -p
pragma_rhi_vk --example shader_census -- FILES` counts the loops of each entry point, and those with a counter.

**A float becomes an integer.** The conversion is undefined for a NaN and for what the integer lacks, so a test and a clamp
stand before each one. Both are cheap once and not in a filter over the whole screen: in the renderer's scenes the clamps were 1.6 to 2.1 of 60 ms on
the GTX 650. So convert outside of loops, keep a size in a uniform buffer as an integer rather than a float, and read a number packed
into a texture without going through an integer where that is possible. To leave the guards out where a proof allows it was tried and
does not pay (#108).

**Reads outside a read-only storage buffer** (#106). Where the adapter has `robustBufferAccess2`, the
device checks an index into a runtime-sized array (`StructuredBuffer`), and the read gives zero or a
value of the bound range. Elsewhere the shader clamps it to the last element. A range of the same buffer that
the group does not name is never read. `Adapter::buffer_guard` of the leaf tells which one it is.

**Texel loads outside an image** (#79). The admission writes one of three guards;
`Adapter::image_load_guard` of the leaf tells which one fits the adapter.

| | `Device` | `Clamp` | `Zero` |
|---|---|---|---|
| used | where the adapter has `robustImageAccess` | everywhere else | only to compare |
| x, y, z outside | zero | clamped to the last one; a negative one counts as large | zero |
| array layer outside | zero | the last layer | zero |
| mip level the view lacks | zero | the last level | zero |
| alpha the format lacks | 0 or 1 | 1 | 0 |
| sample the texture lacks | zero | the last sample | zero |
| storage write outside | discarded by Vulkan | the same | the same |
| in the shader | nothing; for a level or a sample that is not constant zero one query, a comparison and two selects | two queries and three clamps | the same queries, comparisons and branches |

A program must not rely on more than "zero or a texel of this image".
`cargo test --release -p pragma_rhi --all-features --lib guards::cost -- --ignored --nocapture`
prints what each costs.

**Limits on every provider.**

| Rule | Limit |
|---|---|
| `module-size` | 262,144 words (1 MiB) |
| `header`, `instruction-length` | a little-endian SPIR-V header; instructions that fill the module |
| `id-bound` | 65,536 |
| `control-flow-nesting` | 128 blocks, each inside the one before, counted as naga nests them: every branch of a condition or a `switch` and every loop is one, with or without a merge instruction |
| `vector-size` | 2 to 4 components |
| `type-nesting` | 32 |
| `functions` | 4,096 |
| `entry-points` | 64 |
| `array-size` | 2^24 elements |
| `recursion` | no function calls itself, directly or not |
| `translator-panic` | naga panicked on the module |

A module that nests more than 8 blocks is read and admitted on a thread of its own with a stack of
8 MiB: a debug build of naga takes 40 KB for each level, which 128 levels would not find on the
stack of a caller. The leaf measures a module it is given in the same way, for blocks and types.

**Rules of the native provider.**

| Rule | Refuses |
|---|---|
| `linkage`, `push-constants`, `specialization-constant`, `unreachable`, `image-atomic` | the construct of that name in the source; the last is an atomic on a texel |
| `scalar-width` | any width but 32 bits |
| `subgroup` | subgroup operations and barriers |
| `descriptor-array`, `formatless-storage-image`, `multisampled-texture`, `texture-dimension`, `storage-texture-format`, `binding` | resources outside the subset; `multisampled-texture` covers arrays of them; `texture-dimension` covers 1D textures, arrays of 3D textures and storage arrays of cubes. The capabilities of 1D textures and of storage arrays of cubes are met first, by the rule `capability` |
| `pointer`, `pointer-argument` | variable and physical pointers; a pointer into a variable passed to a function |
| `capability`, `extension`, `instruction`, `builtin`, `address-space`, `type`, `stage`, `stage-io` | anything not listed in the subset |
| `loop-exit` | a loop left from inside a `switch` (below) |
| `loop-scope`, `loop-end` | the end of a loop's body reads a value that a `continue` skipped, or discards |
| `type-layout`, `constant-expression` | array elements or members that overlap; a constant computed or made of a named constant vector |
| `workgroup-layout` | one structure, nested array, or array that is copied whole used in a buffer and in workgroup memory |
| `graphics-storage`, `graphics-workgroup` | writable buffers, storage textures or workgroup memory in a vertex or fragment stage |
| `depth-mode` (Null, too) | early fragment tests, an unchanged depth, or a bound on a depth that is not written |
| `image-query` | the number of layers of a storage or multisampled texture |
| `depth-texture` (Null, too) | of a texture that is read and compared with: a biased level or one that may lie between two, a gathered component other than the first, a comparison outside level 0 (below) |
| `texel-offset` | a constant offset outside -8..=7, except of `Load`; an offset of `Load` that is no signed integer beside a signed coordinate (Null, too) |
| `varying-location` | a value between stages at a location beyond what every device has |
| `variable-size` | a local or private variable over 65,536 bytes, or 1 MiB in all. An array or a matrix that is a value and is indexed at run time counts as well, because naga writes it to a variable: index the buffer instead of a copy of its array |
| `expanded-size` | over 2^18 operations in a function with everything it calls |
| `no-entry-point`, `entry-point-name`, `validation`, `translation` | a module without a usable entry point, or one naga refuses |

**`loop-exit`.** Slang compiles a loop that contains `continue` into a `switch` of one case
around the body, and leaves the loop from inside it. naga's front end reads the branch as the end
of the `switch`: the loop never ends. Every
provider refuses it (#101). Writing the rest of the body in an `if`
avoids it.

**Reading a texture and comparing with it (#110).** One depth texture, one binding and one view serve
both in one shader, as they do in Vulkan: `Load`, `Sample`, `SampleLevel`, `SampleGrad` and `Gather`
beside `SampleCmp`, `SampleCmpLevelZero` and `GatherCmp`, in 2D, arrays and cubes. The layout says
`TextureSampleType::Depth` for the texture, `Comparison` for the one sampler and another type for the
other; one sampler cannot be both. A read gives `(d, 0, 0, 1)`. naga has a type of its own for depth
textures, which its reader applies too late, so the facade declares such a texture as one before naga
reads the module, for every provider. That type takes whole levels only. A level is accepted if it is
a constant without a fraction, an integer made a float, or the result of `floor`, `ceil`, `round` or
`trunc`; anything else is refused by the rule `depth-texture`. A module is one here: if one of its entry
points reads the texture and another compares, both see a depth texture.

A texture that a shader only compares with is left alone, and naga compares in level 0 whatever level
`SampleCmpLevel` or `SampleCmpGrad` names. This is open (`docs/roadmap.md`).

**Offsets of `Load` (#111).** naga's reader drops them. The facade adds them to the coordinate first, so
a texel outside is treated as any other.

**Fall-through.** naga's writer sends a case that falls through to the wrong case when an empty
case comes before it. The rewrite repairs that.

**What naga cannot read, on native and on Null.** The
number of layers of a storage texture from `GetDimensions` (`Index 2 is out of bounds`), or of any
array into signed integers; a
matrix whose stride does not fit its columns, which is what Slang's default layout gives a
`float2x3` in a buffer (declare it `row_major`, or use rows).

**Panics.** Both crates call naga under `catch_unwind`. Nothing half-built survives. The panic
hook runs first, so the default hook prints to stderr. `panic = "abort"` still ends the process.

**Tests.** One case per rule (`every_rule_has_a_case`), the results of undefined operations on a
driver (`tests/admission.rs`), renderer shaders against a committed frame, a fuzz target, and
`backend/mutants.rs`, which checks with `spirv-val` every module written for an admitted mutant.
A hash of one module pins naga's output.

## Limits of a native adapter

**Decision #66.** `Adapter::limits` on native is `pragma_rhi_vk::DeviceLimits`: the Vulkan
limits within the leaf's fixed bounds. "Set total" is a `maxDescriptorSet*` limit, which counts a
whole pipeline layout.

| `Limits` | Native value |
|---|---|
| `max_texture_dimension_1d`, `_3d`, `max_texture_array_layers` | the device's |
| `max_texture_dimension_2d` | smallest of 2D image, cube image, framebuffer and viewport sides, and half the viewport bounds |
| `max_buffer_size` | `maxMemoryAllocationSize` less 64 KiB. It says what the driver makes in one piece, not that there is room (see "What memory is left") |
| `max_bind_groups` | device, at most 8 |
| `max_bind_groups_plus_vertex_buffers` | 24, the leaf's 8 and 16; Vulkan has no such limit |
| `max_bindings_per_bind_group` | `maxPerSetDescriptors`, at most 1000 |
| `max_dynamic_*_per_pipeline_layout` | smaller of the dynamic and the plain set total, at most 8000 |
| `max_*_per_shader_stage` | smaller of the stage limit and a third of the set total, at most 8000; uniform and storage buffers, sampled and storage images then share `maxPerStageResources` less the color attachments |
| `max_*_buffer_binding_size` | the device's range in whole words, at most `max_buffer_size` |
| `min_*_buffer_offset_alignment` | the device's, at least 4 |
| `max_vertex_buffers`, `max_vertex_attributes` | device, at most 16 and 32 |
| `max_vertex_buffer_array_stride` | smallest of the stride, `maxVertexInputAttributeOffset` + 1 and 2048 |
| `max_color_attachments` | smallest of color attachments, fragment outputs and combined fragment outputs, at most 8 |
| `max_compute_workgroup_size_*` | smallest of the side, the invocations and 16384 (naga's bound) |
| `max_compute_invocations_per_workgroup` | the device's, at most the product of the three sides |
| `max_compute_workgroups_per_dimension` | smallest of the three counts, at most 65535, above which an indirect dispatch is dropped |

Where a program that comes from the wgpu provider of 1.x (wgpu-hal 30.0.1) sees other limits on
the same device:

- wgpu divides set totals by two stages, native by three, because the leaf adds the vertex,
  fragment and compute stages. wgpu also bounds the per-stage sums by `maxPerSetDescriptors`.
- wgpu lowers the resources of a stage for `maxFragmentCombinedOutputResources` and ignores that
  limit on vendors known to misreport it. Native bounds only the color attachments by it, and
  refuses a pipeline over it with `LimitExceeded`.
- wgpu reports alignments of at least 32; native reports the device's.
- wgpu lowers the dynamic counts to the per-stage counts; native does not.
- wgpu allows larger buffers, and does not bound a 2D side by the viewport, workgroup counts by
  65535 or sides by 16384.
- wgpu reports at least 1000 bindings in a group; native never more than `maxPerSetDescriptors`.

No field of `Limits` covers the limit on the memory of a device (`MemoryBudget`), its object
counts, workgroup memory, or fragment outputs together with storage buffers. The first two are
`OutOfMemory` when reached, the last two `LimitExceeded` when a pipeline is created.

## Memory of native buffers

**Decisions #67, #68.** `transfer/staging.rs` chooses the memory and holds the staged copies.

| Buffer | Memory | Host write | Host read |
|---|---|---|---|
| `MAP_READ` | host, cached if possible | mapping, waits for the last use | mapping, waits for the last use |
| `MAP_WRITE`, belt chunks | host | mapping, waits for the last use | mapping, waits for the last use |
| any other, largest device heap visible to the host | device, shared | mapping if idle, else staged | mapping if cached, else by a copy |
| any other, discrete GPU | device | staged | by a copy |
| any other, no device memory left | host | mapping, waits for the last use | mapping, waits for the last use |
| private clamp and zero buffers | as "any other" | never written by the host | never |

The host-visible window (BAR) of a discrete GPU is never used.

- **Order.** A staged write is a copy that the next submission records before everything else,
  after the writes that came before it. So it comes after all earlier submissions, and before
  belt uploads, which are commands of that submission. A mapping is written only if no earlier
  submission uses the buffer and no staged copy waits for it, which gives the same order.
- **Zeros.** A buffer in memory the host cannot map is filled with zeros by the same means,
  before its first copy.
- **Rejected submissions** keep the waiting copies. Copies into a destroyed buffer are skipped.
- **Bounds.** Eight upload blocks and one readback block of 4 MiB, 65,536 waiting copies. A block
  serves one submission and is reused when that has retired. When all are in use, a write waits
  for the oldest; when all of them wait for a submission that has not come, it sends them itself.
- **The lane.** Such a send, and a read by copy, use a command buffer of the leaf's own on the
  same queue with its own timeline semaphore, waited for at once. `last_submission` does not see it.
- **Synchronization.** One global dependency before the copies (all commands to transfer), one
  after them (transfer to all commands and the host), and one between copies that may overlap.
  One queue, so there are no ownership transfers.

lavapipe has one memory type, which is shared. Building with `RUSTFLAGS="--cfg pragma_staging"`
makes the leaf treat every device as one without shared memory, so tests reach the staged path.

## V5b native textures and layout tracking

**Decision #57.** `transfer/texture.rs` holds textures, views, samplers and the tracked
layout of every subresource (mip and layer; a 3D mip is one). The translator records into
the V5a stream:

- A stream works on a tentative copy of the layouts; it becomes the committed one only when
  `vkQueueSubmit` accepted the stream. Validation failures, recording errors and refused
  submissions leave the committed layouts.
- `UNDEFINED` means never written. Such a subresource is zeroed before its first use unless a
  copy overwrites all of it: clears for color and depth, tiles of a private zero buffer for
  block-compressed formats.
- Copies use `TRANSFER_SRC_OPTIMAL` and `TRANSFER_DST_OPTIMAL`; a dispatch moves the views of
  its bound groups to `SHADER_READ_ONLY_OPTIMAL` (sampled) or `GENERAL` (storage). A sampled depth
  texture that can be an attachment uses `DEPTH_STENCIL_READ_ONLY_OPTIMAL` instead (#94), because a
  descriptor names its layout when the group is made. One subresource cannot be both in one
  dispatch.
- Depth textures are copied to textures of their format, any part, both aspects at once (#92).
- Barriers use the stream's stages (compute, transfer, indirect) on both sides, so they chain
  with the global memory dependency before every data-moving command. Render stages join in
  part B.
- Released textures, views and samplers are invalid at once and destroyed after the last
  submission that used them.
- A view needs a binding or attachment usage. A filtering sampler reaches only bindings that
  admit filtering, never paired with an unfilterable texture, and only formats the device
  says it filters (#58).
- A buffer stride that nothing follows is passed as tightly packed.

Review of the two added kernels (disassembly and `spirv-val`, reproduced by
`tools/package_slang.py`): `texsample` returns unless `id.xy` is inside the view's mip 0 and
writes `texels[y * width + x]` only below the buffer's length; `texstore` returns unless
`id.xy` is inside the image, reads `texels[i]` only below the buffer's length and writes that
one texel. `texsample` binds a 2D view.

## V5b graphics stages

**Decision #59.** The registry also admits `colorPS`, `quadVS`, `quadPS`, `gradient`,
`colorUniformVS`, `particleVS`, `particlePS` and the kernel `drawclamp`, and `colorVS` for the
closed profile. Each entry's interface (stage, bindings, sampling pairs, vertex and fragment
locations, push constant bytes) is checked against its SPIR-V and Slang reflection by a test,
and is what pipeline creation trusts; naga is not consulted for a registered module on native.
No storage buffer of a vertex stage is writable, and no graphics stage writes storage.

Review of the new stages (SPIR-V disassembly and `spirv-val --target-env vulkan1.2`):

- `colorUniformVS`: `colorVS` with the same 80-byte block at set 0, binding 0, as a uniform.
- `particleVS`: reads `particles[v / 3]` only when it is below the buffer's length
  (`GetDimensions`); `SV_VulkanVertexID` is the raw `VertexIndex`, so no capability beyond
  `Shader` is declared.
- `particlePS`: passes the vertex colour through.
- `drawclamp` (64 threads): thread `i` touches words `16i..16i+11` only, when `i < length/16`.

The facade (#60, #61) compiles render pipelines from registry stages and records passes into the
same stream as compute and copies. `RenderPass` has stencil reference, blend constant and both
indirect draws on every provider. `colorVS` reads push constants, which the facade does not
offer, so it is refused; `colorUniformVS` reads the same block from a uniform. `rhi_golden
--compare-closed` draws every scene through the facade and requires the closed profile's bytes.
`quadVS` subtracts the draw's base from the instance index; the difference from WGSL's `instance_index` is
ledger L-27.

**Depth attachments that are only read** (#94). `RenderPassDepthStencilAttachment::read_only`: the
pass tests, its shaders read the same texture, and its pipelines write neither depth nor stencil.
The render pass keeps the attachment in the read-only layout and stores with
`VK_ATTACHMENT_STORE_OP_NONE` where the driver has `VK_EXT_load_store_op_none` or the `KHR` form.
Elsewhere it stores the values it loaded, and `DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL` is
missing from `Adapter::features` (#102). Vulkan counts that as a write after the last fragment
test, so a shader that reads its own pixel is safe and one that reads other texels has no guarantee;
synchronization validation may report `SYNC-HAZARD-WRITE-AFTER-READ` there for both; layer 1.3.275
does and layer 1.4.370 does not.

**Depth clamp** (#93) is an option beside the pipeline's descriptor and needs
`DeviceFeatures::DEPTH_CLAMP`. A clamped fragment gets the near or far end of the viewport's range.

## Pass timing and memory reports

Decisions #47, #62 and #121 give opt-in timing. `DeviceFeatures::PASS_TIMESTAMPS`
requests timestamp queries; Null accepts it, and native adapters advertise it
when their queue writes timestamps. `Device::enable_pass_timing` allocates a fixed ring of report
slots. Each later submission that finds a free slot records the
open frame, every render, compute and copy pass by command buffer and position,
and CPU phases: validation and translation, backend execution, backend
recording and the queue call alone. The native provider writes a pair of timestamps around each of
the first `max_passes` passes of the caller's buffers (never uploads) into a ring of query pools
and reads it without waiting once the submission completed. Its `record` time is the translation of
the commands and the recording of the command buffer, without the checks between them or waiting
for a free command buffer. A rejected submission returns the slot to idle and the ring goes
on. The backend counts the passes it timed; when that differs from the
facade's pass list every time in the report is `Missed`.
`Device::poll_pass_times` delivers the oldest finished report without
blocking and swaps storage with the caller's report, so steady-state delivery
does not allocate.
A full ring counts skipped submissions instead of growing; the count goes to
the next report that gets a slot. Pass times are `Measured` (zero is valid),
`Unsupported` (Null, adapters without timestamps or devices without
the feature) or `Missed`: a failed readback, a count mismatch, an unwritten
pair or an interval that is reversed or longer than half the 36-bit range that Vulkan
guarantees where a queue has timestamps at all. Intervals are taken modulo 2^36, so bits above the
valid ones do not matter. Null never synthesizes a zero. The clock is read only
while timing is on.

**A copy pass** (#109) gives copies a time: `CommandEncoder::begin_copy_pass` returns a `CopyPass`
with the five copies and clears of the encoder, and the report lists it as `PassKind::Copy` where it
was recorded. It counts against `max_passes` as any pass does. It is a measure and not a barrier or a
rule: Vulkan knows no such pass, and the copies are the same without one. In a command buffer it is
one entry ahead of its copies with their number, so none can stay open; native
records two timestamps for it where it is timed and nothing where it is not. Copies outside one are in
no report. Passes, too, are timed from outside (`vkCmdWriteTimestamp` ahead of the render pass and
after it), so a queue that times the ones times the others, and `TimestampSupport` answers for both.

**The time of a submission** (#121) is `PassTimes::gpu`: one more pair, ahead of everything the submission
does and after it, so uploads of the belt, staged writes, copies outside of passes and the barriers
between passes are in it, and a submission without passes has a time. Both queries are written when all
work before them is done, and the first one after the wait for the image of a surface, so neither an earlier
submission nor the display is in it: the times of a frame's submissions add up. It is `Unsupported` and
`Missed` as the time of a pass is. `PassTimes::ends_frame` marks the last submission of a frame that had
ended when the report was taken; a skipped submission has no report, so a program also closes a frame when
one of a later frame arrives. Reports come 2 to 3 frames late with 2 frames in flight, so whoever chooses
the work of a frame by them needs a reserve and small steps upwards. `Device::simulate_gpu_time` sets the
time for tests, on every backend, where the device has the feature. In no report are the copy of a blocking
`read_buffer`, staged writes that a full staging block sends ahead, and the fill of a frame that nobody drew.

**What a time contains.** Both timestamps of any pass are written when all work before them is done
(#80). Between the two are the work, the barrier before each copy, dispatch and render pass, the
changes of layout of the textures they use, and the zeroing of what is read or written in part and was
never written. A copy from a depth texture that was just drawn thus contains the end of that texture's
compression, where the hardware has one. The change of layout after the copy is made by the next pass
that uses the texture and counts there, or nowhere if that is not timed.

`Device::memory_report` returns the bytes and number of the device's allocations, one for each
buffer and texture. It is `None` on Null, which keeps `allocated_bytes`. What the driver allocates
for itself is in neither.

### What memory is left

Decision #88. `Adapter::memory` gives the size of the device's own heaps, which never changes.
`Device::memory_budget` gives the rest at this moment, for the heap where textures go:

| Field | With `VK_EXT_memory_budget` (`measured`) | Without |
|---|---|---|
| `heap` | the size of the heap | the same |
| `budget` | what the driver says this process may hold now | four fifths of the heap |
| `used` | what this process holds, other devices and libraries included | what this device allocated |
| `limit`, `allocated` | what this crate lets one device take of the heap, and what it took | the same |
| `host_limit`, `host_allocated` | the same two for the memory of the machine | the same |

`available()` is the smaller of the two rests. On Windows the system divides the card among the
programs: the budget falls when another one, in front or full screen, takes memory, and rises
again. It is no reservation. An allocation above it may succeed and then be moved to the memory of
the host, which shows as frames that stall and not as an error; so ask before a large texture and
leave a margin. A value from the estimate knows nothing of other programs: on a small card a
program should then start with its lower setting.

**The limit of a device** (#100) follows the card. `transfer/memory.rs` keeps an account for each heap:

| Heap | Limit | GTX 650 |
|---|---|---|
| of the device | its size less an eighth, at most less 512 MiB | 861 of 984 MiB |
| of the device, where the GPU has no memory of its own | three quarters of it, for everything | |
| of the machine: buffers with `MAP_READ` or `MAP_WRITE`, uploads, readbacks | half of it | 4.5 of 9 GiB |

`Adapter::with_memory_limit` lowers the first. On Null both are `NullConfig::memory_budget`, or the
lower limit. Staging blocks, at most 36 MiB of host memory, come on top. An allocation may be as
large as the driver allows.

`RhiError::OutOfMemory` has `limit: Some(bytes)` if this limit refused, and `None` if the driver or
the system did. The first is the same on every run and is cured by freeing or by a higher limit;
the second depends on the other programs.

**When memory comes back.** What is destroyed counts until every submission made before has
finished. `poll`, `wait` and `begin_frame` free it. A creation that finds no room polls by itself and
tries once more, so a texture and its successor are both held only while a submission in flight may
use the first. To replace a large texture where both do not fit: `destroy_texture`, then
`device.wait(submission)` for the last submission that used it (`last_submission` or `wait_idle` if
that is not known), then create. That waits for at most the frames in flight.

## What a format can do

Decision #91. `Device::format_capabilities` cuts what this crate allows of a format by what the
driver answers for a 2D texture: usages, filtering, blending, sample counts. A device created
without the feature behind a format gets the empty answer. On Null it is the rules alone.
`tests/capabilities.rs` prints the table and checks it against what the device then does.

## Making instances and devices

Decision #89. Vulkan lets threads make instances and devices at once, and one version of its loader
crashed when two did. The leaf therefore holds one lock of the process while it is inside the
loader: opening the library, making and dropping instances and devices, listing adapters, making a
surface. No path of a frame takes it. It does not reach other libraries that use Vulkan on their
own, and that the loader was the cause is likely and not proven.

A machine without the Vulkan library, a driver or a device that fits gets `ProviderError::Loader`,
`Unsupported` or `Unavailable`, each with a sentence that can be shown to a person (#103).

## Presentation and recovery

Keep window creation in the engine. Validate surface capabilities and
suspend acquisition at zero extent. A successful acquire creates a temporary
texture and default view. Present or discard invalidates both. Account for
acquire synchronization even on discard. Track presentation completion
separately from queue retirement before reusing present semaphores or
destroying old swapchains. Handle timeout, resize, outdated and lost surfaces
without treating every surface error as device loss.

### Surfaces of the native provider

Decisions #69 and #70. The facade's `Surface` works the same on native and Null. An
`Instance` has one Vulkan instance for its adapters and surfaces, with the surface extensions the
loader offers (Win32, Xlib, Xcb, Wayland), and a device has `VK_KHR_swapchain` where it exists.
Headless use needs none of them. The one queue family of a device serves graphics, compute and
present; a surface it cannot present to reports no capabilities.

An acquired image is a texture of the device's table with a default view. Barriers, staged writes
and validation treat it like any other, with four additions: its content is undefined after an
acquire and therefore zero until something writes it; a stream that touches it leaves it in
`PRESENT_SRC_KHR`; `destroy_texture` refuses it; present and discard make its handles stale.

| Object | Reused or destroyed when |
|---|---|
| Acquire semaphore, ring of images + 1 | the submission that waited for it completed on the timeline |
| Two render-finished semaphores of an image, in turn | the next submission of the frame, or the present, waited for the other |
| Fill of a frame no submission used | its last use completed on the swapchain's own timeline |
| Image of a discarded frame | the next acquire returns it |
| Old swapchain | the queue is idle; a drain that proves nothing parks it, two at most for a surface |

What a program that comes from the wgpu provider of 1.x sees changed:

| Case | Native | wgpu, until 1.2 |
|---|---|---|
| Configured size is not the window's | configuring succeeds; `acquire_frame` is `Outdated` until they agree | a swapchain of the size asked for, which Vulkan does not allow |
| Window without area (minimized on Win32) | `Outdated`, then after a configuration `Occluded` from `acquire_frame`; frames come back with the window by themselves | as the driver answers |
| Content of an acquired image | zero | zero the first time, then what the image last held |
| Discarded frame | the next acquire returns its image | the image is lost to the swapchain until the next configuration |
| `current_size` in the capabilities | the window's size; `(0, 0)` without area; `None` on Wayland | always `None`: use the size the window library reports |
| `Lost` from `acquire_frame` | ends the configuration, as on Null: configure again, or replace the surface | the configuration stays |
| Window destroyed | `configure_surface` is `Lost` and ends the configuration, if an adapter was asked about the surface or it was configured before; else what the driver says, often `Unsupported` | the same |
| Dropping a surface, or configuring it on another device, with a frame acquired | allowed; using the frame afterwards is an error | wgpu 30 panics on the drop |
| Reconfiguring | waits for the queue | waits for the device |
| Formats | those of `TextureFormat` in the sRGB colour space, sRGB ones first | the same set and more |

A window that is resized is found by the driver, at once on Win32 and within a few frames on X11.
Wayland surfaces have no size of their own and take the swapchain's.
`VK_EXT_swapchain_maintenance1` would add per-present fences and a release operation; it is not
required and not used.

### V4 driver pipeline cache

Decision #50. Every native device owns one `VkPipelineCache` that serves all
its compute and graphics pipeline creations, whether or not anything is
persisted; per-device RHI pipeline objects and their invalidation are
unchanged. `Adapter::with_driver_cache(&DriverCache)` makes the device start
from, and `persist_driver_cache` write, an entry per adapter identity. The
provenance argument is in `transfer/cache.rs`: only bytes this component
wrote from the same adapter, atomically and whole, pass a 64 byte envelope
(magic, schema, header version, vendor, device, driver and API version,
`pipelineCacheUUID`, length, FNV-1a 64 checksum) and the payload's own header
check before the driver sees them. The checksum covers damage, not a hostile
writer of the directory, which already controls the trusted driver search
path (#35). Writers use a unique temporary name, `sync_all` and rename over
the entry, then evict the oldest entries beyond the total limit; stale
temporary files from interrupted writes are removed. Rejections delete only
the driver entry, are reported through `take_issues`, and never touch shader
entries. Drivers that return only a header (lavapipe) persist nothing.

After device loss, terminate pending waits and reject late results for the
lost device. Release native dependencies safely, rebuild from engine-owned
descriptions and reconfigure the surface. Old handles are foreign on the
new device. Recheck the device profile and shader compatibility before reuse.

---

# The crate

## 1. Place in the stack

```
engine / game            frame loop, renderer, windowing, input, assets
pragma_ecs (optional)    world, components, systems
pragma_rhi               devices, resources, pipelines, commands     <- this repository
  └─ backend             pragma_rhi_vk (Vulkan) | null (headless)
pragma_core (1.x)        thread pool, frame graph, async tasks
```

The RHI owns no threads (DECISIONS #2). The engine creates the `pragma_core::ThreadPool`; the RHI
records command buffers as tasks of a pragma.core `FrameGraph` on that pool and submits them in a
fixed order. It does not depend on pragma_ecs and pragma_ecs does not depend on it: an engine
connects the two.

## 2. Backends

Native Vulkan is the only hardware backend (DECISIONS #83), in the crate `pragma_rhi_vk`. The API
of a device has its own descriptors, handles and errors and no type of the leaf.
The **null backend** implements the same validation and handle rules without a GPU; tests and CI
use it for everything that is not pixels. Pixels are checked on lavapipe.

The seam is an internal enum over the two backends (DECISIONS #10): no dynamic dispatch, and a
forgotten backend is a compile error. The front end validates; a backend creates objects and runs
submissions. The leaf checks what `unsafe` rests on again by itself (#35).

## 3. Resources

Handles are **generational ids** (DECISIONS #9): device id + slot index + generation, `Copy`,
12 bytes, cheap to store in ECS components. Each device keeps one table per resource kind.
Destruction is explicit (`Device::destroy_*`); afterwards every copy of the handle returns
`RhiError::StaleHandle`, and a handle used on another device returns `RhiError::ForeignHandle`.
A slot whose generation would wrap is retired. A texture with live views cannot be destroyed.

Descriptors are validated against the **device's** limits (requested at creation, at most the
adapter's) before they reach the backend, so a wrong size or format is a typed error, not a
backend panic, and a program tested with the default limits behaves the same on a stronger GPU.
A native device may offer less than the defaults ("Limits of a native adapter").
Table growth uses `try_reserve` → `RhiError::OutOfMemory`; the table slot is reserved before the
backend object is created, so a failure never has to roll a backend object back.

Resources that reference others pin them (DECISIONS #14): a bind group pins its layout and the
buffers, samplers and views it binds; a pipeline layout pins its bind group layouts; a pipeline
pins its pipeline layout. Destroying a pinned resource is `RhiError::ResourceInUse`.

Destruction is **deferred** (DECISIONS #17): the handle goes stale at once, but a buffer's or
texture's memory is freed only when every submission made before the destroy has retired (the
null backend's memory accounting shows it). Views, samplers, layouts, bind groups and pipelines of the native provider are
freed after their last use ("Lifetimes of layouts, pipelines and bind groups").

## 3a. Shaders and pipelines

Shaders are SPIR-V (DECISIONS #85), parsed and validated by naga inside `pragma_rhi`, before any
backend (DECISIONS #13), so the null backend rejects a module by the same rules; what native
refuses beyond them is in "Shader admission".
The reflection of each entry point — the resources it uses, its `@location` inputs and outputs,
its workgroup size — is kept with the module. A build with the `native` feature takes the
reflection of a registry binary from the registry instead, on both backends (#59): naga cannot
read every Slang binary and reads another interface for some (`gradient`). A build without
`native` has no registry and refuses a module naga cannot read.

Pipeline creation validates in two parts: the
descriptor's own rules against the device's limits, and the **shader interface** against the
pipeline layout, vertex buffers and color targets (`RhiError::ShaderInterface`). Only then does
a backend compile.

A compiled pipeline is cached per device under a key of everything it depends on (DECISIONS
#14); layouts and modules are named in keys by serials never reused on the device, and an entry
is dropped with its module or layout. `compile_*_pipeline` validates on the calling thread and
runs only the backend compilation on the pragma.core executor's blocking pool, on every provider
(#77); `poll_*` installs the result on the device at a point the frame thread chooses, so the
device has a single owner and no locks. `has_begun` tells whether a thread of the pool works on it,
and `cancel` takes one back that waits. Equal requests share one compilation: while one thread is in
the driver, the tasks of the others end at once and hold no thread, and an equal `create_*_pipeline`
compiles on the thread of the caller, or waits there for one that has begun (#116).
`compile_shader_module` does the same for a module (#90),
all of whose checks run on the pool. A pipeline whose module was destroyed meanwhile works but
is not cached (#78).

## 4. Command recording on the frame graph and submission

Each recording task declares which resources it reads and writes, like an ECS system declares
component access: by type, the engine's types that hold the handles. Tasks become frame-graph
tasks with those accesses, so pragma.core rejects two tasks that write the same resource without
an explicit order at build time. Command buffers are recorded in parallel and returned in the
graph's topological order, which keeps submission deterministic on any number of workers
(`CommandGraph`).

Recording does not touch the device (DECISIONS #15): a `CommandEncoder` appends plain commands
naming resources by handle, so it needs no lock and no `&Device` and cannot fail. `Device::submit`
then validates every command of every buffer against the live tables — handles, usages,
alignments and ranges, attachments, pipeline and bind group compatibility, dynamic offsets, draw
ranges, usage conflicts within a pass or dispatch — resolves handles to backend objects, and only
then hands the whole submission to the backend. A broken rule rejects all of it with
`RhiError::InvalidCommand`, naming the command buffer's label (the task) and the command. The
native provider records the validated commands into a Vulkan command buffer on the frame thread;
the benchmarks do not measure that, because they run on the null backend (§6).

The null backend keeps the bytes of buffers and textures (DECISIONS #16) and executes queue
writes, copies, buffer clears, attachment clears, resolves and discards with the results a GPU
produces; draws and dispatches are validated and change nothing. Readback is blocking
(`read_buffer`, `read_texture`) or asynchronous (`read_*_async` → `poll_readback`).

## 4a. Frames, surfaces and uploads

Every submission gets a `SubmissionIndex` (1, 2, …). The device learns what the GPU finished
only when it polls — `poll`, `wait`, `begin_frame`, a blocking read — from
the timeline semaphore of its queue; the null backend executes at once but reports completion
`NullConfig::latency` submissions later, so frame pacing is testable without a GPU. A frame is
the work between `begin_frame` and `end_frame`; its fence is the last submission in it.
`begin_frame` blocks until at most `frames_in_flight - 1` (default 2, at most 8) earlier frames
are still in flight, then retires what finished; the frame's `slot` selects its `PerFrame`
resources, whose previous user has retired by then (DECISIONS #17).

A `Surface` is made by the instance from anything with `raw-window-handle`'s window and display
handles; the crate opens no windows (DECISIONS #18). The device validates a configuration
against the surface's capabilities and its limits and resolves the
`Auto` modes. An acquired frame is an ordinary `Texture` (with a default view) in the device's
table, so commands, validation and copies treat it like any texture; `present` or `discard_frame`
makes both handles stale. An outdated or lost swapchain is a `SurfaceError` from
`acquire_frame`; the engine reconfigures and retries. The null surface plays a window of a given
size, reports `Outdated` after `set_null_size`, and keeps the last presented texels.

Uploads go through a **staging belt** (DECISIONS #19): `COPY_SRC` chunks, bounded by `UploadConfig::capacity`. An upload is validated, copied into a chunk at once
and recorded as a copy that runs first in the next submission; a chunk is
written again once its submission retired. A full belt reuses retired chunks,
drops idle ones, then waits for the oldest chunk in flight (`UploadStats::stalls`).
It keeps its chunks for the next burst until the program calls `Device::trim_uploads` (#120).
A submission holds at most `MAX_SUBMISSION_COMMANDS` commands on every backend, and the belt submits
its copies long before. After a submission that the program's commands broke, the copies wait for the
next one; copies that fail alone are gone and reported as `UploadsDiscarded` (#112). Ending a surface
frame submits the uploads into it first.
`upload_async` runs the producer of the bytes (decoding, file I/O) on pragma.core's blocking pool
and uploads when polled, so the device keeps a single owner.

## 5. Failure model

GPU work fails in ways a CPU library does not: device loss (driver reset, removal), out of video
memory, an out-of-date surface. All of them are `RhiError` variants returned from the call that
observed them (`RhiError::Surface(SurfaceError::Outdated)` for the surface); none is a panic or an
abort. After device loss every handle of that device returns
`RhiError::DeviceLost` until the engine creates a new device.

A GPU can also hang without a reset. No wait for it is without end: after `Device::set_wait_limit`
(60 s by default) the waiting call returns `RhiError::GpuHung` and the device is lost. What the GPU
may still use is then not destroyed but left behind until the process ends (DECISIONS #117).

Recovery is a new device from the same adapter: handles of the lost device are `ForeignHandle`
there, resources are rebuilt from the engine's own descriptions, a surface is taken over by
`configure_surface` on the new device, and work running on pragma.core's blocking pool for the
lost device finishes with `DeviceLost` (DECISIONS #22, `tests/device_loss.rs`).

## 6. Verification and performance

- **Oracles** (`tests/common`, DECISIONS #21): handles with deferred destruction and fences,
  descriptor validation, buffer transfers, each against a naive model; run by proptest
  (`tests/oracle.rs`) and by cargo-fuzz (`fuzz/`) with the same byte decoders.
- **Golden images** (DECISIONS #20): `rhi_golden` hashes seven scenes on lavapipe
  against `examples/rhi_golden/golden.txt`. A scene may have several accepted
  hashes where the runners' CPUs give different images (DECISIONS #65).
- **The native provider** (DECISIONS #83, #86): `tools/native_tests.py` runs its suites on lavapipe,
  on Linux under the validation layer with synchronization validation, on Windows without it.
  Pictures and limits that wgpu and native agreed on are committed in `tests/expected` and in the
  tests; the golden scenes are drawn a second time by the closed profile of the leaf.
- **Benchmarks** (DECISIONS #23) on the null backend, 1000 operations each, medians on the
  development machine (8 logical cores, Windows, release with thin LTO):

| measurement | median | per operation |
|---|---|---|
| `resources/hashmap_churn` (reference) | 54.6 µs | 55 ns |
| `resources/buffer_churn` (create + destroy) | 108 µs | 108 ns |
| `resources/texture_view_churn` (texture + view, create + destroy) | 296 µs | 296 ns |
| `resources/bind_group_churn` (create + destroy) | 388 µs | 388 ns |
| `recording/encode_draws` | 7.6 µs | 8 ns |
| `recording/encode_copies` | 23.3 µs | 23 ns |
| `recording/graph_8_tasks` (8 tasks × 125 draws, 4 workers) | 24.8 µs | 25 ns |
| `submission/submit_draws` (validate + null execution) | 59.8 µs | 60 ns |
| `submission/submit_copies` | 276 µs | 276 ns |
| `submission/frame_draws` (`begin_frame` … `end_frame`) | 52.2 µs | 52 ns |

Recording is a push of plain data; most of a frame's CPU cost is submission-time validation,
about 60 ns per draw. A copy costs more on the null backend because it really moves bytes
(allocating a temporary for each copy); on native that part is the driver's. The bench gate
(DECISIONS #24) compares a PR with its base on the same runner against the `HashMap` reference
of each bench target.

## 7. Reliability rules

The same as pragma.core: no `unwrap`/`expect`/`panic!`/unchecked indexing in library code (lints),
typed `#[non_exhaustive]` errors, pure-Rust dependencies, `unsafe` only in the leaf
`pragma_rhi_vk`, file by file (DECISIONS #35), layers checked by `tools/audit_workspace.py`.
