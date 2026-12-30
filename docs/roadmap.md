# pragma.component-rhi roadmap

**Released** — [1.2.0](#120-publication-2026-12-20) on the wgpu line.
**Prepared, not published** — 2.0.0, native Vulkan and Null alone: the
[architecture](architecture.md) and the [guide from 1.2](migration-2.0.md). [Earlier milestones and reviews](#release-history)
remain below. Each gate records its reviews and open coverage under its
heading. Still open across gates: a non-coherent host memory type (V1),
positive ASTC execution (V2) and runs on a Linux GPU. What is open in all is in one table:
[Open in the RHI](#open-in-the-rhi--2026-12-28).

## Native Vulkan roadmap

| Gate | Deliverable | Evidence required to advance |
|---|---|---|
| V0 | Safe backend boundary | Provider matrix and audit |
| V1 | Headless transfer | Exact readback and retirement |
| V2 | Slang and compute | Checked module and integer output |
| V2a | Shared component compute | Headless kernels, bounded transfers and CPU comparison |
| V3 | Graphics | Seven scenes and comparative timings |
| V4 | Presentation and recovery | Window, loss and cache tests |
| V5 | Renderer and engine | Offline cold and warm starts |
| V6 | Vulkan-only 2.0 | Consumer migration and release evidence |
| V7 | Ray queries, optional, after 2.0 | CPU comparison and a run on a card with ray tracing cores |

Use one working session per milestone. Record the base and head, public API
impact, actual provider, device, driver, features, checks, measurements,
gaps and unresolved decisions under the corresponding gate. Keep consumer
changes in their owning repositories. Recheck resolved versions before each
integration run.

CI checks the native provider on lavapipe on Linux and Windows (DECISIONS #86). For each implementation gate run applicable fmt, clippy, tests,
rustdoc, MSRV, dependency, layer, unsafe and semver checks. Exercise native
work with Vulkan validation and synchronization checks on a configured
runner. Record absent coverage explicitly. A smoke run without layers cannot
close a validation gate.

## Consumer verification matrix

See the [consumer contracts](architecture.md#consumer-contracts) for source
revisions and scope. Recheck pins and optional features before integration.
Future requirements apply at the indicated gates. Optional extensions need
their own decision and evidence before a consumer depends on them.

| Consumer | Gate | Evidence to collect |
|---|---|---|
| Audio M9 A6–A7 | V0/V1 | Separate headless devices on one adapter, foreign handle rejection, local loss reports and shared graph recording. Repeat on native in V1. |
| Audio M9 A2–A5, A8 | V2a | In-pass timestamps, indirect dispatch, optional subgroups, per-submission polling, delayed readback and Null validation. Preserve CPU audio outside the GPU pump. Test optional A1 BLAS/TLAS build, refit and ray queries separately on supported hardware. |
| Renderer §13 | V0/V2a/V3 | Retain recording reuse and BC/ASTC. Check M5 stencil reference and blend constant, M6 indirect dispatch and both draw forms, bounds and lifetimes. M8 needs validated bundles and timestamps. Counted multi-draw and binding arrays remain optional. |
| Profiler P3 | V2a/V3 | Delayed FrameReport queries with frame/pass identity. Distinguish unsupported, measured zero and Null zero. |
| Physis M9 | V2a/V5 | Shared host device, CPU comparison, bounded next-tick polling and Strict replay. |
| Math | V2/V3 | Mat4 and Vec4 fixtures, asymmetric geometry, winding, +Y up, depth 0..1 and top-left textures after one conversion. |
| Platform and runtime | V0/V4/V5 | Preserve raw-window-handle 0.6. Test external window lifetime, resize, loss, reconfiguration, pacing and shutdown during engine clear. |
| UI, editor and engine | V5/V6 | Recheck renderer pins, migrate DX12 selection including ui_gallery_gpu and editor_mock_gpu. Restore atlases and meshes and verify scissor, blending and picking. |
| Animation and assets | V3/V5 | Renderer tests for pose matrices, mip uploads, compressed rows and resource replacement. Keep data producers CPU-only. |

## V0 — Contracts and safety

- [x] Amend [decisions](../DECISIONS.md) for backend scope, dependencies,
      packaging, layers and the approved native unsafe budget. Keep the
      facade and Null safe. Audit exact file counts against the PR base.
- [x] Introduce the lower native crate and additive fallible selection path.
      Preserve 1.x defaults and descriptor literals. Test missing loader,
      unsupported provider and explicit selection without silent fallback.
- [x] Build Null alone, each provider with Null, and both together. Verify
      all-feature selection and absence of wgpu in the native-only tree.
      Test safe lower-crate misuse and run Miri on applicable host logic.

### Local implementation review — 2026-12-20

- Code range `6843a07..f4a2b13` on `codex/rhi-v0`. The follow-up review
  commit adds this record and the consumer matrix above. No release or pin
  change. Decisions #34–35 cover packaging and the safety exception.
- Added `Provider`, `ProviderError`, `Instance::try_new`, `provider` and
  `try_adapters`. No descriptor fields changed. The default 1.x factory
  still selects Wgpu when built, including with both features. Without wgpu,
  legacy calls enumerate enabled Null only. Native requires explicit selection.
- Windows x86_64, Rust 1.99.0. Ran facade unit and integration tests and
  all-target Clippy with defaults disabled for each feature set (empty,
  native, wgpu, both). Legacy provider logs were Null, Null, Wgpu, Wgpu.
  Both native builds loaded the installed runtime and reported Native,
  followed by typed unavailable enumeration and no fallback. Simulated
  missing loader, query failure, unsupported version and disabled masks.
  Native normal tree contained ash 0.38.0 and neither wgpu nor pollster.
  Null alone omitted all three.
- Reference adapter tests exercised Vulkan and DX12 on GeForce GTX 650
  (Windows driver 30.0.14.7514). No native device or queue exists in V0.
  Miri passed both leaf host tests, including failed initialization,
  foreign owner rejection and owner retention until the pending reference
  drops. A compile-fail example checks dispatch table privacy. Miri does
  not exercise dynamic loading. Audit against the base passed with the two
  inherited purity exceptions. A synthetic baseline with one site and the
  same decision correctly failed. Two sites in `crates/pragma_rhi_vk/src/lib.rs`
  only, zero facade, editor, inherited or test allocator sites.
- Audio A6 tested two headless Null devices on one adapter with distinct
  handles and independent loss. No global device or window required. A7
  graph tests use the `pragma_core` 1.0.0 re-export, caller-owned pools,
  ordered tasks and reusable recording. Existing BC/ASTC tests passed.
  Retained raw-window-handle 0.6.2 and external window ownership.
- Workspace all-feature tests passed (278 including doctests). Rustdoc
  passed with warnings denied. Null rhi_sim produced identical hashes on
  one and eight workers. Wgpu DX12 WARP exited 1 for textured only,
  local `3bd4194f04d5e1fe` versus CI `c444e5d6d946a6f1`. Rebuilt archived
  `6843a07` with its lock on the same host. All seven scene hashes matched
  the V0 run exactly. Kept the CI baseline unchanged.
- Passed fmt, workspace Clippy with warnings denied, cargo deny, Rust 1.88
  all-target and doc tests with targeted reruns, and semver against 6843a07
  (229 checks passed, 31 skipped). Bench smoke used Null. No frame-path
  optimization or timing claim.
- V1 must repeat ownership and loss tests on real native devices, including
  pending GPU work, validation layers and synchronization checks. Physical
  failure may affect siblings. No consumer integration, Linux/lavapipe,
  cloud CI or native validation run locally. Recheck consumer pins and
  optional feature trees at integration. No open V0 API question.

### Design review — 2026-12-20

- Scope: `c9720cd..HEAD` on `codex/rhi-vulkan-design`. Documentation only.
  No API, dependency, unsafe allowance, CI or release change in this range.
- Compared existing architecture, roadmap, decisions, layers, CI, instance
  selection and renderer shader composition with the proposed design.
  Verified Markdown links, retained history, milestone coverage and whitespace.
- No native runtime checks or performance results yet. Open reviews cover
  shader validation (V2), persistent driver data (V4) and legacy input API
  compatibility (V6). DX12 removal is settled.

## V1 — Headless transfer

- [x] Negotiate Vulkan 1.2 and one queue. Through the public API, upload
      a known pattern, copy and compare every byte with independent Null
      and wgpu Vulkan runs. Include unwritten ranges, allocation limits
      and partial initialization failures.
- [ ] Repeat on non-coherent host-visible memory.
- [x] Implement transactional submission and timeline retirement. Reject a
      late invalid command without partial writes or lost uploads. Exercise
      stale and foreign handles, bounded pool reuse, delayed destruction,
      failed submission and loss. Report unsupported operations explicitly.
- [x] Verify deterministic command order with one and multiple workers.
      Identify the actual native provider.
- [x] Capture clean Vulkan validation and synchronization validation output.

### Local implementation review — 2026-12-21

- Implementation and test range `464f9ee..f3be7a0` on `codex/rhi-v1`.
  The following documentation commit records this review. No release,
  dependency or consumer pin change. Decisions #36–37 cover the leaf and
  its limits. The facade adds `RhiError::NativeUnsupported`. Descriptor
  literals and the default provider remain unchanged. The unpublished leaf
  replaces its uninhabited enumeration result with adapters and adds safe
  device and transfer APIs. No shader, graphics or presentation support.
- Windows x86_64, GeForce GTX 650 (10de:0fc6), Vulkan 1.2.175, NVIDIA
  475.14 (0x76c38000). Native enabled timeline semaphores on one queue.
  Normal native-only tree contained ash 0.38.0 and pragma_core 1.0.0,
  with no wgpu or pollster. Ran the README headless test separately with
  native and wgpu, each with Null. All three returned the exact 64-byte
  oracle through async and blocking readback, including 8 leading and
  24 trailing zero bytes around 32 staged bytes overriding a queue write.
- Audio A6 exercised two simultaneous devices on the same adapter, foreign
  handles and simulated loss with pending work. The sibling still wrote and
  read correctly. Physical adapter loss was not induced. A7 recorded three
  tasks into a shared graph with caller-owned pools, 12 iterations each
  on one and eight workers. Commands and results matched. No audio code ran.
- A late foreign handle and a native unsupported pass preserved pending
  uploads and left earlier commands unapplied. Checked stale handles and
  deferred destruction. Ran `cargo test -p pragma_rhi_vk --lib -- --include-ignored`
  on hardware. Injected failures after pool creation, after memory binding
  and immediately before queue submission. Retried the same index, checked
  prior bytes, partial host overwrite, 32 submissions on three slots,
  last-use retention, budget recovery and terminal loss. These are injected
  failures, without a real driver OOM or reset.
- Both available host-visible types were coherent. Whole-allocation
  invalidate and flush ran on hardware. Host tests check the range and
  overflow rules. Non-coherent hardware behavior is still unverified.
  The system loader could not find the Khronos layer. The follow-up below
  used a separate local loader. The Linux lavapipe CI job requests validation
  and uploads a native-validation log artifact.
- Native Criterion smoke with `PRAGMA_RHI_BENCH_NATIVE=1`, test profile,
  64 KiB copy plus timeline wait, 10 samples under concurrent build load,
  114.58–120.94 µs interval (116.64 µs estimate). No release performance
  claim. The conservative barriers and direct-write waits remain tradeoffs.
- Null rhi_sim hashes matched across one and eight workers. WARP matched
  six scenes. The local textured hash `3bd4194f04d5e1fe` differed from CI
  `c444e5d6d946a6f1` exactly as recorded for V0. No baseline change.
- Rust 1.99.0 fmt, all-target all-feature Clippy with warnings denied,
  workspace all-feature tests (283 passed, three hardware tests run
  separately), rustdoc with warnings denied and the four facade feature
  combinations passed. Rust 1.88 passed all-target and doc tests with
  targeted reruns for the leaf, all-provider headless tests and submission
  bench. Semver against 464f9ee passed 229 checks, 31 skipped.
- Cargo deny and the workspace audit against 464f9ee passed with existing
  purity exceptions. A synthetic 25-site baseline with the same decision
  failed as expected. All 26 new sites are in the leaf transfer module,
  plus the two existing loader sites. No facade, Null, editor or test
  allocator sites. Nightly Miri passed three host tests. FFI was exercised
  separately on hardware. Linux, cloud CI, fuzz and the comparative bench
  gate were not run locally. No open API decision for V1.

### V1 memory and validation follow-up — 2026-12-21

- Range `2bdd5bd..1f1c68c` on `codex/rhi-v1`, followed by this record.
  Decision #38 adds leaf errors `MemoryType` and `Flush`. The facade
  reports an unsuccessful live write flush as `DeviceLost`. No new facade
  API, dependency, system installation or change to the 26+2 FFI budget.
- The allocator checks the driver mask, memory properties and heap capacity.
  The probe uses the production allocator with a stricter filter and logs
  the exact indices passed to successful allocations. Require two reports
  and a verified GPU copy, unaligned two-byte CPU overwrite and GPU copy
  back on the same adapter. See README for the strict invocation.
- GTX 650 returned `memoryTypeBits=0x00000681` for the test buffer.
  The probe explicitly reported SKIP. With
  `PRAGMA_RHI_REQUIRE_NON_COHERENT=1` it exited 101 with `MemoryType`.
  No compatible non-coherent hardware was exercised. A host model with
  separate CPU and GPU bytes uses the production synchronization sequence
  to test initialization, invalidate before partial overwrite, preservation
  of neighbors, flush after write, read without flush and failed invalidate.
  Injected a flush failure during a real mapped write and confirmed the
  device refused subsequent allocation.
- Rebuilt both test executables with `cargo test --no-run` on 1f1c68c.
  Ran beside the coordinator-provided MSYS2 UCRT64 loader and Khronos
  validation layer 1.4.370.0 in ignored `target/vvl`. Set VK_LAYER_PATH
  and VK_LAYER_SETTINGS_PATH to that directory, VK_INSTANCE_LAYERS to
  VK_LAYER_KHRONOS_validation and VK_LAYER_VALIDATE_SYNC to 1. Used
  info/warn/error logging and `--include-ignored --nocapture`.
  `leaf-v1-final.log` reported seven tests passing including the explicit
  coverage skip. `headless-v1-final.log` reported two passing (Null and
  Native without wgpu). Both logs show CURRENT-VALIDATION-ENABLED,
  Core Checks and Synchronization on GTX 650. No validation warnings,
  errors, VUIDs or synchronization hazards. Logs and DLLs remain local.
- Passed fmt, all-feature workspace tests, all-target all-feature Clippy
  with warnings denied, native-only public transfers, Rust 1.88 leaf
  tests, leaf rustdoc with warnings denied, five host tests under Miri
  and the workspace audit against 2bdd5bd. Hardware verification on a
  non-coherent memory type remains the only open V1 acceptance item.

## V2 — Slang, shader caching and compute

- [x] Use a standalone harness to compile packaged Slang on demand. Pin
      compiler distributions, check redistribution and runtime dependencies,
      and verify per-variant import closures. Run `spirv-val` in CI.
      *Done, closed in the audit of 2026-12-28: what was missing was a hosted
      result. `tools/package_slang.py` and the suites `slang` and `scan` run on
      hosted Ubuntu and Windows, `spirv-val` in a job of its own (run
      52369858072).*
- [x] Close the [shader acceptance review](architecture.md#shader-acceptance)
      before exposing native modules. Test malformed modules, mismatched
      reflection, unsupported capabilities and binding errors on Null and
      Vulkan. Verify the safe API cannot bypass checks.
- [x] Run integer compute on the GTX 650 and lavapipe against CPU results.
      Cover descriptors, image transitions, storage hazards, views, padded
      rows, BC and ASTC negotiation and unsupported texture formats.

### Local implementation review — 2026-12-21

- Code range `9805e0a..39d7cba` on `codex/rhi-v2`. This follow-up records
  results. No release, consumer edits, dependency or 1.x default changes.
  The native feature adds `slang::prepare`, its startup error, an opaque
  integer kernel, three tile formats and `Device::integer_tile`. The lower
  crate checks the same ABI without exposing raw Vulkan or SPIR-V input.
- Decisions #39–40 and the [bounds proof](architecture.md#shader-acceptance)
  cover the single admitted Slang program. Inspected disassembly against
  reflection and host descriptors. Tested mutation of every SPIR-V byte
  including the capability, mismatched reflection, bad lengths and cache
  key, private construction, and incorrect binding on both Null and Native.
  Null reports no computed bytes. Any new program requires a new review.
- Verified checksums for both x86-64 distributions of Slang 2026.24.2.
  Staged the Windows package with licenses and notices, verified compiler
  dependencies against the manifest and ran with only System32 on PATH.
  Local SPIRV-Tools 1.4.370.0 accepted the generated binary for Vulkan 1.2.
  Cold, warm, truncated and recovered calls were 1/0/1/0. A separate
  process loaded the entry with a missing compiler. Also tested a missing
  tool on a miss and successful use after failed cache publication.
  Single Windows debug sample on GTX 650, excluding pipeline creation,
  was 353 ms cold and 0.28 ms warm. No performance threshold claimed.
- Native Vulkan, Windows x86-64, GTX 650 driver 30.0.14.7514 and Mesa
  lavapipe 26.3.2 (llvmpipe LLVM 23.1.7 via VK_DRIVER_FILES). Both
  matched all 512 bytes for RGBA8 and BC1 after two dependent dispatches,
  including zero padding in both readback rows. Both rejected ASTC 4x4.
  Successful ASTC copies remain untested. Used the V1 local loader and
  validation settings. Both logs reported core and synchronization checks
  without warnings, errors, VUIDs or hazards. Repeated native V1 transfers
  and leaf tests. The GTX 650 again skipped non-coherent memory, leaving
  that V1 hardware item open.
- Five new FFI blocks only in `crates/pragma_rhi_vk/src/transfer/compute.rs`.
  Unchanged 26 in transfer.rs and two in lib.rs. Zero facade, Null,
  editor and test allocator sites. Base audit passed with the two inherited
  purity allowances. Miri passed seven host tests and skipped hardware.
- Passed fmt, workspace all-feature Clippy with warnings denied, all-feature
  tests (289 including doctests), rustdoc with warnings denied and deny.
  Rust 1.88 passed all-target tests and doctests, followed by final all-target
  checking and a leaf test rerun after manifest and test refinements.
- Facade tests passed for Null alone, native, wgpu and both providers.
  Native normal dependencies excluded wgpu and pollster. Null rhi_sim
  matched on one and eight workers. Semver against 9805e0a passed 229
  checks with 31 skips. No reference golden baseline changed or rerun.
- Linux packaging, CI spirv-val and the CI lavapipe job are configured
  but have no cloud result. The first checkbox stays open. Linux archive
  layout and checksum were inspected locally. No Linux runtime was run.
  No general shader compiler API, frame-path performance claim, persistent
  driver data or consumer integration. Audio and Physis retain CPU fallback
  policy and renderer retains the 1.x path. The probe blocks the queue and
  creates transient resources, so keep it outside callbacks and frame loops.

### Coordinator review follow-up — 2026-12-21

- Corrections `c8852fc..1eed272` on `codex/rhi-v2`, full code range
  `9805e0a..1eed272`. Decisions #41–42 supersede the original assumptions
  about automatic compression and unconditional queue retirement.
- Native now reports only supported probe formats. Request TILE_BC1 and
  TILE_ASTC_4X4 independently. General compression bits do not enable the
  probe. Null accepted each and both, and rejected use without the proper
  bit. Both hardware runs below advertised only TILE_BC1, rejected ASTC
  and combined requests, rejected general compression requests, and
  required explicit BC1 opt-in. The lower default open rejected both.
- An inconclusive queue wait returns NativeQueueWait with the Vulkan code.
  Injected host allocation errors after the first and second submissions.
  Verified a closed epoch, retained handles and dead buffer, failed polling
  and failed subsequent allocation. Injected a device drain failure on the
  second teardown and completed the fallback queue drain. Miri covered
  the retirement predicate, including device loss and unknown errors.
  A double drain failure retains the native allocation graph until process
  exit. This exceptional leak path was reviewed but not forced on a live GPU.
- Repeated Windows native runs with synchronization validation on NVIDIA
  GTX 650 (30.0.14.7514) and lavapipe (Mesa 26.3.2, LLVM 23.1.7).
  Both passed exact RGBA8 and BC1 CPU comparisons, restart without slangc,
  native headless transfer and the 11 leaf tests including fault injection.
  The non-coherent hardware probe explicitly skipped on both. V1 hardware
  coverage and positive Vulkan ASTC coverage remain open.
- CI checks each of the leaf, headless and shader logs for active sync
  validation. All six local logs passed. A real layer run with sync disabled
  and a loader-only fixture failed the check as intended. Verified the older
  validation 1.3.275 enable-list syntax against source and a fixture.
  Compared the SPIRV-Headers revision to the pinned SPIRV-Tools DEPS,
  extracted both archives, configured CMake with an explicit include root,
  built spirv-val on Windows and validated the packaged Vulkan 1.2 output.
  Linux CI remains unexecuted locally. No publication or consumer changes.
- Passed fmt, all-feature workspace Clippy with warnings denied, 290 tests
  including doctests, eight host Miri tests and the base audit against
  c8852fc. No unsafe count change. The two purity allowances are inherited.
  Rust 1.88 all-target checking, strict rustdoc, Null-only and default
  checks and facade semver against 9805e0a passed.

## V2a — Component compute foundation

Prerequisite for Physis M9. See [component compute](architecture.md#component-compute).
Use a standalone consumer before integrating any solver.

- [x] Run a headless Slang scan and compaction pipeline with direct and
      indirect dispatch. Compare exact outputs with a CPU oracle for empty,
      partial-group and multi-group inputs. Test invalid argument ranges,
      excessive counts, storage limits and suballocation reuse hazards.
- [x] Exercise integer add, min, max and compare-exchange on storage buffers,
      specialization variants, subgroup and portable paths, and asynchronous
      timestamps where available. Report missing capabilities and fallback.
- [x] Test a bounded readback ring with delayed completion, saturation,
      timeout, cancellation, device loss and stale epochs. Prove that the
      simulation poll never waits or reuses in-flight storage.
- [x] Verify single-queue correctness first.
- [ ] After V3, evaluate optional asynchronous
      compute on suitable hardware. Gate overlap on correct resource
      transfers, completion accounting and measured benefit under graphics load.

### Local implementation review — 2026-12-21

- Code and test range `907aa7a..c3bd583` on `codex/rhi-v2a`.
  The review commit records results. No dependency, default feature,
  consumer repository or release changes. The native feature adds scan
  request, submission, ticket and output types, capability discovery and
  Device submit, poll and cancel methods. Null validates without timing
  or shader output. See [bounds review](architecture.md#v2a-scan-bounds-review).
- Slang 2026.24.2 packaged on Windows. Recompiled both variants, compared
  exact instruction streams, single-file dependencies and reflection.
  Inspected SPIR-V disassembly including the four storage atomics and
  specialization constant. Both passed the locally built CI spirv-val
  for Vulkan 1.2. No external bytecode accepted.
- Windows x86-64, Native, one queue. NVIDIA GeForce GTX 650 driver
  30.0.14.7514 and Mesa lavapipe 26.3.2 (LLVM 23.1.7). Both reported
  subgroup arithmetic and timestamp support. The V1 local layer setup
  confirmed synchronization validation separately for leaf, V2 integer
  and V2a scan runs on each device. No warnings, VUIDs or hazards.
- Public standalone scan test matched every prefix, compacted value,
  unused word and atomic result on both variants. Covered 0, 1, 7,
  29, 32, 97 and 256 words, including full retention and full rejection.
  Four ticks continued on CPU under saturation. A late timestamp retained
  its workload, tick and pass. Tested duplicate consumption, foreign device
  tickets, cancellation, reuse and simulated loss. Leaf tests injected
  submit failure, poll failure and delayed readiness across a timeout,
  checked unchanged allocation accounting, invalid ranges, overflows,
  missing features, counter wrap and valid zero. Poll uses one fence
  status query and no wait. Consumers must cancel abandoned tickets.
- Decision #43 adds five unsafe blocks only in
  `crates/pragma_rhi_vk/src/transfer/scan.rs`. Existing loader 2,
  transfer 26 and compute 5 unchanged. Zero facade, Null, test allocator
  and temporary editor sites. All-feature audit against 907aa7a passed
  with inherited alloca and generator allowances. Miri passed nine host
  tests. Four hardware tests ran separately with validation.
- Illustrative warm debug samples with validation and concurrent builds,
  256 alternating values, portable variant. CPU oracle / GPU timestamps /
  submit through readback in microseconds were 17.1 / 36.608 / 900.1 on
  GTX 650 and 14.8 / 224.9 / 720.1 on lavapipe. Total includes upload,
  queueing, synchronization, polling and mapping. No acceleration claim.
- Passed fmt, all-target all-feature Clippy and rustdoc with warnings
  denied, cargo deny, Rust 1.88 all-target tests and doctests, followed
  by the final scan test on 1.88. Null rhi_sim hashes matched on one
  and eight workers. All-feature workspace tests passed 294 including
  doctests. Facade tests passed for Null alone, native, wgpu and both.
  Native normal tree excluded wgpu and pollster. Semver against 907aa7a
  passed 229 checks with 31 skips. No new dependency or baseline changes.
- Open coverage includes Linux CI and packaging, positive ASTC and
  non-coherent hardware (both adapters skipped). No golden changes.
  The fixed 256-word reference scan uses private storage shared between
  phases. General kernel admission, graphics buffer sharing, renderer
  FrameReport delivery, Physis and Audio integration and replay remain
  separate work. Whether overlap helps under graphics load stays open
  until after V3. No solver performance or real-time guarantee.

### Coordinator review follow-up — 2026-12-21

- Corrections `4af65d8..5985908` on `codex/rhi-v2a`, full code range
  `907aa7a..5985908`. Decision #44 supersedes the embedded execution
  and first-submit construction described by the original implementation.
  Call Device::prepare_scan before simulation. Callers matching Submission
  must handle the new Unprepared case separately from Busy. Null requires
  no compiler, cache or pipeline. No new dependency or release.
- The V2 loader now accepts a closed variant specification internally.
  The public leaf returns opaque checked scan words. Reproduced both
  binaries with the pinned Windows package and shared argument files,
  verified reflection, import closure and local Vulkan 1.2 spirv-val.
  Tested cross-variant substitution, changed instructions and bad reflection.
- Windows x86-64, Native, GTX 650 and lavapipe with the drivers above.
  The portable cold miss started slangc once and created no subgroup entry.
  Requesting subgroups started it once more. A truncated portable entry
  failed without the compiler. Subgroup loading still succeeded without it.
  Repair took one launch. A fresh process loaded both with the compiler
  path missing and zero starts. CI now checks the restart and build counts.
- Removed the cache before dispatch. Four pipeline creation attempts
  prepared portable scan and compaction in both slots. Adding timestamps
  kept the count at four. Adding subgroup support brought it to eight.
  It stayed at eight through eight two-slot rounds alternating both flags,
  reverse completion consumption, saturation and the full oracle suite.
  Device allocation and first-pipeline failure injection verified retry.
  Repeated cancellation, delayed completion, poll failure and loss tests.
- All six leaf, integer and scan logs showed active synchronization
  validation without warnings, VUIDs or hazards. The leaf reported 14
  passes per driver including the explicit non-coherent coverage skip.
  Portable 256-word debug samples under validation (CPU / GPU / total,
  microseconds) were 14.4 / 44.544 / 523.7 and 17.2 / 247.9 / 745.1
  respectively. These samples do not establish an offload threshold.
- Passed fmt, strict workspace Clippy and rustdoc, deny, 10 host tests
  under Miri and the all-feature audit against 4af65d8 and 907aa7a.
  All-feature tests passed 295 including doctests. Rust 1.88 passed
  all-target checking and the scan Null test. Semver against 907aa7a
  passed 229 checks with 31 skips. No unsafe count
  change (38 across four files, five in scan.rs). The two inherited
  purity allowances remain. Linux CI, successful ASTC transfers and
  non-coherent memory remain open. No graphics overlap testing before V3.

### Compute design review — 2026-12-20

- Range `2052039..HEAD` on `codex/rhi-vulkan-design`. Documentation only.
  Compared existing direct dispatch and async readback with Physis at
  `48fbd2e1`, M9, solvers §3.4 and fault-tolerance §3.6.
- The physics plan still names WGSL and Null compute execution. Before M9,
  reconcile those assumptions in the physics repository with Slang and
  component-owned CPU reference execution alongside Null. Do not count
  validation-only dispatch as kernel coverage.
- No implementation, GPU speedup or solver parity verified. Separate queue
  availability and the workload size at which offload pays remain open.

## V3 — Graphics parity

- [x] Use traditional render passes and framebuffers. Port the seven golden
      scenes to Slang alongside the WGSL references. Exercise matrix layout,
      winding, depth, blending, MSAA, sampling, coordinate conventions and sRGB.
- [x] Compare both Vulkan providers on the same lavapipe runner. Repeat on
      fresh resources. Investigate every difference before changing hashes.
      Use reviewed CI artifacts per decision #26. Keep WARP results separate.
- [x] Compare CPU submission, GPU time where available, allocations and peak
      memory on matched hardware and workloads. Retain the Null benchmark
      gate and report driver costs separately.

### V3 local review — 2026-12-21

- Implementation `8616060..413150a` on `codex/rhi-v3`. Added the closed
  `pragma_rhi_vk` graphics profile, checked Slang startup, resident passes,
  frame/pass collection and a comparison mode for the golden example.
  No facade API, default provider, dependency, WGSL or golden hash change.
  See [architecture](architecture.md#v3-headless-graphics) and #45–46.
- Compared wgpu Vulkan and native Vulkan 1.2 on Windows x86-64, GTX 650
  (30.0.14.7514) and Mesa lavapipe 26.3.2 (LLVM 23.1.7). All seven
  outputs matched byte for byte per adapter on fresh resources and
  resident replay. Includes compute image and hash words. Verified active
  synchronization validation for both runs, occupied-slot rejection,
  delayed collection with IDs (42, 3), duplicate collection rejection and
  drop with work pending. All 15 leaf tests passed on each ICD with layers.
  Neither exposed an eligible non-coherent host type.
- Rechecked renderer 2f32c5d §13 and math c026e84. Used Mat4 and Vec4
  writers for the 80-byte transform. Checked depth, culling, viewport,
  dynamic stencil reference, blend constant, MSAA, sampling, sRGB and
  both forms of indirect draw. An initial validation error identified
  DrawParameters in quadVS. Query and enable it for that scene only.
  V2a still owns indirect dispatch. Draw arguments are private constants.
- The separate stored-hash runs differ for lavapipe sRGB
  (`3c2498a5a8aa4d61` vs `5d9a5b26c062f17f`) and WARP textured
  (`3bd4194f04d5e1fe` vs `c444e5d6d946a6f1`). Built the unchanged
  8616060 archive and reproduced both exact differences with wgpu alone.
  Each other software hash matched. This isolates both differences from
  V3. Pixel attribution against the original CI images remains open.
  No reviewed replacement artifact was available (#26).
- Packaged Slang 2026.24.2 reproduced all five pairs. Each passed
  spirv-val for Vulkan 1.2. A 16619-byte colorVS cache entry exposed a
  previous whole-entry limit. Bound each compiler output separately and
  the envelope by their combined maximum plus header and trusted key.
  Five launches cold, zero warm and zero after restart with no compiler.
  A truncated colorVS entry failed offline. Restoring slangc repaired
  just that entry with one launch.
- Eight new ash blocks and five test allocator occurrences. Audit against
  8616060 passed with 51 total. No editor shortcuts. Host Miri passed
  11 leaf tests, excluding four Vulkan tests. The isolated meter passed
  Linux-target Miri and a Windows Miri standalone run. Windows Miri
  test harness teardown reported a Stacked Borrows violation in
  std/sys/alloc/windows.rs:189, reproduced with System alone and a
  trivial test. No Vulkan execution under Miri.
- Matched cost run on 7c5106e with the release profile. Ran
  `golden_cost` three times per ICD: Triangles, Blend and sRGB at
  64x64, 31 timed rounds after one warm-up and the median of each.
  The table gives the middle of the three run medians in µs. Every
  round compared full bytes.

  | Adapter | Scene | wgpu submit | native submit | native GPU |
  |---|---|---|---|---|
  | GTX 650 | Triangles | 72.2 | 22.4 | 12.0 |
  | GTX 650 | Blend | 73.0 | 22.3 | 12.0 |
  | GTX 650 | sRGB | 72.7 | 22.6 | 12.0 |
  | lavapipe | Triangles | 54.5 | 3.2 | 263.7 |
  | lavapipe | Blend | 63.9 | 3.2 | 297.1 |
  | lavapipe | sRGB | 62.0 | 3.2 | 339.9 |

  The windows differ. wgpu `submit_ref` includes facade validation,
  translation and wgpu recording. Native times only `vkQueueSubmit` of
  the resident batch, so that column is the driver submission cost.
  This is not a provider speed ratio. Native GPU covers the draw and
  image copy. The facade has no timestamps, so wgpu GPU time is absent.
  Rust heap per frame, including readback: wgpu 126 allocations and a
  33171-byte peak, native one allocation and 16384 bytes, on both ICDs.
  Each native scene holds 81920 bytes of Vulkan memory. The facade
  reports no wgpu device memory. Process driver heaps are unmeasured.
  Null `submission` smoke: 1000 draws 55.0 µs, 1000 copies 359.0 µs,
  frame 53.4 µs, HashMap reference 54.6 µs. No library code changed.
- Gaps include Linux GPU and hosted CI runs, renderer FrameReport delivery,
  arbitrary draw streams, validated bundles and cross-component asset and
  pose tests. The cost item stays open for wgpu GPU time, wgpu device
  memory, process driver heaps and an equal-work submission window. No presentation, recovery or shared-device integration here.

### V3 cost closure — 2026-12-21

- Implementation `b6b8362..ca78f1f` on `codex/rhi-v3`: 8b0caf7 times the
  native golden render pass alone, 01495bc adds facade pass timing and
  memory reports, ca78f1f reworks the harness. Decision #47.
- API (additive, semver-checks against 1f0ef4e: 202 pass, no update
  required): `DeviceFeatures::PASS_TIMESTAMPS`, `Device::timestamp_support`,
  `enable_pass_timing`, `poll_pass_times` and `memory_report`, with
  `PassTimingDescriptor`, `PassTimes`, `PassTiming`, `PassKind`,
  `PassTime`, `SubmitCpuTime`, `TimestampSupport`, `MemoryReport`,
  `MAX_TIMED_PASSES` and `MAX_TIMING_SLOTS`. Reports carry submission,
  open frame, buffer and pass position, kind, CPU phases and
  `Measured`, `Unsupported` or `Missed`. Null and native report
  `Unsupported`, never a zero. Leaf `Output` gains `pass_ns`.
- Equal windows. wgpu `queue` is `wgpu::Queue::submit` alone, compared
  with native `vkQueueSubmit` of the resident batch. wgpu `submit` adds
  validation and translation (`validate`), recording (`record`), error
  scopes and bookkeeping. Native records once at prepare, so it has no
  per-frame recording cost. GPU pass time on both uses pass-boundary
  timestamps at TOP_OF_PIPE and BOTTOM_OF_PIPE; native `GPU all` also
  covers transitions and the image copy. `tools/golden_cost.py` ran three
  matched runs per ICD plus one process per provider. Middle of the run
  medians in µs, every round compared full bytes, and single-provider
  hashes matched the matched runs.

  | Adapter | Scene | wgpu submit | validate | record | queue | native queue | wgpu GPU pass | native GPU pass | native GPU all |
  |---|---|---|---|---|---|---|---|---|---|
  | GTX 650 | Triangles | 96.8 | 2.7 | 41.1 | 48.7 | 22.2 | 3.3 | 6.7 | 16.8 |
  | GTX 650 | Blend | 104.1 | 3.0 | 43.4 | 50.8 | 23.5 | 3.4 | 4.7 | 14.5 |
  | GTX 650 | sRGB | 96.8 | 2.7 | 40.5 | 49.2 | 22.0 | 3.5 | 4.7 | 14.6 |
  | lavapipe | Triangles | 74.7 | 4.4 | 45.0 | 20.1 | 3.1 | 220.9 | 217.7 | 312.9 |
  | lavapipe | Blend | 73.4 | 4.3 | 43.6 | 19.8 | 3.2 | 228.8 | 234.7 | 328.6 |
  | lavapipe | sRGB | 75.7 | 4.7 | 45.3 | 20.0 | 3.1 | 260.5 | 258.9 | 349.4 |

  GTX 650 native GPU times are bimodal between runs (pass 4.0–7.0,
  all 13.2–21.2), likely clock states; lavapipe pass times agree within
  3%. Timing on costs wgpu 23–30 µs per submit on GTX 650 and 12–20 µs on
  lavapipe and 32 Rust allocations: with `PRAGMA_COST_TIMING=off` three
  runs gave 72.3/73.8/73.4 and 54.5/61.8/56.1 µs and 126 allocations,
  matching the previous record. Rust heap per round with timing: wgpu 158
  allocations and a 33171-byte peak, native one and 16384, on both ICDs.
- Memory. wgpu allocator after each scene: GTX 650 1.59–1.72 MB live in
  402653184 reserved bytes, lavapipe 1.59–1.62 MB in 67108864. The first
  scene adds 1064960 bytes including one-time staging, later scenes
  65792 (GTX 650) and about 16500 (lavapipe). Each native scene holds 81920
  bytes in its private device. Process memory, Windows working set and
  commit via PowerShell, one provider per process:

  | ICD | Process | peak WS | peak private | end WS | end private |
  |---|---|---|---|---|---|
  | GTX 650 | wgpu | 188.6 MiB | 437.2 MiB | 182.4 MiB | 398.4 MiB |
  | GTX 650 | native | 59.2 MiB | 53.8 MiB | 53.6 MiB | 47.4 MiB |
  | lavapipe | wgpu | 65.8 MiB | 113.7 MiB | 46.8 MiB | 13.4 MiB |
  | lavapipe | native | 63.8 MiB | 71.4 MiB | 48.8 MiB | 16.6 MiB |

  Each process starts at 6.4 MiB working set and 1.3 MiB private. The
  NVIDIA wgpu commit includes host-visible allocator blocks. Combined
  runs peaked at 206.8 and 459.5 MiB (GTX 650), 90.3 and 154.2 MiB
  (lavapipe).
- Checks: fmt; clippy all targets and features `-D warnings`, also
  no-default, native and default feature sets; workspace tests; provider
  matrix (none, native, wgpu, both) and no wgpu in the native tree;
  `rhi_sim --null`; rustdoc; MSRV 1.88 tests and doctests; audit against
  the main layers with 51 unsafe occurrences, unchanged; cargo-deny
  advisories, bans, licenses and sources; host Miri 11 leaf tests.
  cargo-audit is not installed; cargo-deny covered advisories. Ignored
  timing tests passed on GTX 650 and lavapipe through wgpu, and on native.
  The leaf suite passed 15 of 15 per ICD with synchronization validation
  active and no messages (`check_validation.py`).
- Null bench gate against b6b8362: three rounds flagged
  `recording/encode_draws/1000` at 1.22 (7.38 to 9.04 µs). The recording
  code is unchanged. Five rounds passed every measurement with it at
  1.09; submit_draws 1.02, frame_draws 1.01, submit_copies 0.94.
- Gaps: Linux GPU and hosted CI runs, so procfs process memory is
  untested on hardware. Linux reports no peak private bytes. Driver
  heaps are per process, not per allocation. No D3D12 timing run. The
  renderer FrameReport and profiler P3 integration remain consumer work.

### V3 cost review fixes — 2026-12-21

- Range `42ee1e0..HEAD` on `codex/rhi-v3`, decision #48 (amends #47).
  42ee1e0 hardens the timing ring and pass identity, bc73c54 makes leaf
  `graphics::Output` `#[non_exhaustive]`, 71e38cc fixes a meter flake
  and adopts `PassTimingDescriptor::new`, cc40c1e records the decision.
  42ee1e0 alone does not build the `golden_cost` test: it still used a
  struct literal for the now non-exhaustive descriptor until 71e38cc.
- Fixes. The readback is mapped only after the queue accepted the
  submission. A rejected submission or failed readback resets the
  backend slot, reports `Missed` and the ring continues. The backend
  counts the passes it timed from the first caller buffer; a mismatch
  with the facade's list makes every time `Missed`. Unwritten (0, 0)
  pairs and intervals beyond half of 2^36 ticks are `Missed`; intervals
  are taken modulo 2^36, the minimum valid bits wgpu requires for
  `TIMESTAMP_QUERY`. Resolve and copy go into the last command buffer.
  Skipped submissions count toward the next slotted report. The disabled
  path reserves `len` again. `Missed` documents all its causes. Lint
  exceptions are `expect` with reasons.
- API: `PassTimingDescriptor` is `#[non_exhaustive]` with `new` and
  `Default` before any release; semver-checks against origin/main still
  pass 202 checks, no update required. `pragma_rhi_vk` is an unpublished
  leaf of the workspace; `Output` is now `#[non_exhaustive]` so later
  fields stay additive.
- Tests. Ignored crate tests inject a failed readback with the buffer
  mapped and with it idle, and a failed execute, then reuse the only slot
  three times with measured results and re-enable timing. They passed on
  GTX 650 and lavapipe with the existing wgpu and native timing tests.
  The cost meter test and the process memory test are one test: the
  latter released memory inside the meter's window on another thread.
- Checks: fmt; clippy all targets with all features and each of none,
  native, wgpu and both; workspace tests and the provider matrix, no wgpu
  in the native tree; `rhi_sim --null`; rustdoc; MSRV 1.88 tests and
  doctests; audit against the main layers (51 unsafe occurrences,
  unchanged); cargo-deny; host Miri 11 leaf tests. The leaf suite was not
  rerun under validation layers: the leaf change is one attribute with no
  generated code or Vulkan call change.
- Null bench gate, three rounds against b6b8362: every measurement ok;
  `recording/encode_draws/1000` read 1.22 (7.40 to 9.05 µs) inside its
  1.627 limit. The encode path (`commands.rs`, benches) is unchanged since
  b6b8362. Alternating runs of the bench binaries built at b6b8362,
  01495bc and HEAD, four rounds each: b6b8362 9.12–9.22 µs, 01495bc
  7.45/9.07/13.73/13.84, HEAD 7.40/7.41/7.42/9.17. The same binary moves
  between modes from process to process, and the base itself sat at the
  higher mode, so the ratio is layout noise, not a code change.
- Cost rerun, `tools/golden_cost.py` three matched runs per ICD plus one
  process per provider, bytes equal and single-provider hashes matching.
  Middle medians in µs:

  | Adapter | Scene | wgpu submit | validate | record | queue | native queue | wgpu GPU pass | native GPU pass | native GPU all |
  |---|---|---|---|---|---|---|---|---|---|
  | GTX 650 | Triangles | 83.0 | 2.6 | 33.5 | 43.1 | 21.7 | 3.3 | 6.7 | 20.7 |
  | GTX 650 | Blend | 85.6 | 2.7 | 34.1 | 43.2 | 21.9 | 3.4 | 7.0 | 21.1 |
  | GTX 650 | sRGB | 85.1 | 2.6 | 34.7 | 43.8 | 21.5 | 3.4 | 4.2 | 13.2 |
  | lavapipe | Triangles | 63.0 | 4.3 | 37.0 | 16.2 | 3.1 | 222.9 | 219.5 | 304.8 |
  | lavapipe | Blend | 62.6 | 4.3 | 37.2 | 16.4 | 3.1 | 240.5 | 239.9 | 331.7 |
  | lavapipe | sRGB | 63.7 | 4.4 | 37.2 | 16.8 | 3.1 | 262.5 | 261.3 | 353.4 |

  With `PRAGMA_COST_TIMING=off`, three wgpu runs: GTX 650 70.0–71.2 µs,
  lavapipe 40.7–48.3 µs, 126 allocations. Timing now costs about 14 µs
  per submit on GTX 650 (was 23–30) and 18 allocations per round (144,
  was 158). They are inside wgpu: timestamp writes in each pass, the
  resolve and copy commands in wgpu-core's command list, and the boxed
  `map_async` callback with its pending-map entry. The facade keeps no
  per-submission storage once its slots exist. Memory is unchanged:
  allocator 1.59–1.72 MB in 402653184 reserved bytes (GTX 650) and
  1.59–1.62 MB in 67108864 (lavapipe). Process peaks, wgpu and native
  alone: GTX 650 188.4 and 58.7 MiB working set, 437.0 and 53.7 MiB
  private; lavapipe 65.7 and 63.2, 112.9 and 71.4.
- Gaps: as in the closure record. Not rerun: leaf validation, see above.

### V3 submit_copies regression — 2026-12-21

- Report: the V4 bench gate against origin/main (1f0ef4e) flagged
  `submission/submit_copies/1000` at 1.31 (291 to 383 µs). V3 records
  compared with b6b8362, which already carried the shift.
- Bisect: Null submission bench binaries for each of the 16 revisions
  touching `pragma_rhi` sources between origin/main and 20924c4, three
  alternating rounds. 1f0ef4e read 274–284 µs; a812ed3 and every later
  revision 354–370 µs. Applying only the submit.rs and backend/mod.rs
  part of a812ed3 to 1f0ef4e reproduced it (357–368); the commands.rs and
  graph.rs part did not (278–284).
- Cause: a812ed3 stored one color attachment inline in
  `RenderPassOp::colors`, so `Op` held a 216-byte render pass and every
  validated copy moved that size. Moving `ops` or `batches` back to `Vec`
  alone did not help (365–371).
- First fix 9560d16 put `colors` back in a `Vec`; it was reverted
  (cc251c6) because it added one heap call per render pass per frame,
  which #31 removed. Warm Null frames, heap calls per frame: a812ed3 0
  (clear pass) and 13 (1000 draws); 9560d16 1 and 14.
- Fix (decision #52, amends #31): `Op::RenderPass` holds an index into
  the batch's `SmallVec<[RenderPassOp; 1]>`. `Op` shrank from at least
  216 to 96 bytes and a const assertion keeps it at or under 128. Warm
  frames are back to 0 and 13 heap calls, now asserted in the cost meter
  test. Gate against b6b8362, three rounds: submit_copies 0.740 (384.0 to
  284.2 µs), every other measurement ok, submit_draws 1.001 and
  frame_draws 1.016.
- Checks: fmt; clippy all targets with all features and with none,
  native and wgpu; workspace tests. A worktree under target/ carried the
  commits; the main checkout's branch was not switched.

### V3 hosted CI fixes — 2026-12-22

- Range `603ded6..f8ffcad` on `codex/rhi-v3`, answering CI run
  50830696033. No public API change.
- Missing driver (c402c09): vkCreateInstance returns
  ERROR_INCOMPATIBLE_DRIVER when the loader has no driver. It is now
  `Unavailable`; other codes stay driver errors. Reproduced on Windows with
  VK_DRIVER_FILES and VK_ICD_FILENAMES naming a manifest whose library does
  not exist. With a missing or empty manifest the local 1.2.170 loader
  returns ERROR_INITIALIZATION_FAILED instead. That stays an
  initialization error, since real driver failures use the same code.
- MSRV (e7b4c92): 1.88 calls a constant used only in a const assertion
  dead. Earlier 1.88 checks ran without `-D warnings`.
- Linux lint (a42008a): unchecked multiplication in the procfs branch.
  Cross-linting the workspace from Windows needs stub `cc` and `ar`
  programs, because criterion's `alloca` build script compiles C.
- Copy recording (f8ffcad, decision #56): the hosted Linux gate read
  `encode_copies/1000` at 2.38 and 2.66 against 1f0ef4e. `Command` layout,
  allocation calls, the bench body and the out-of-line method are the
  same; only the loop inlined into the bench differed. V3 built every
  command on the stack and copied it. The two loop bodies run in isolation
  on Windows took 5.23 and 9.60 µs. The fixed loop matches 1f0ef4e. The
  V3 change that tipped the optimizer was not isolated.
  Windows gate against 1f0ef4e, three rounds: `encode_copies` 0.712
  (15.84 to 11.28 µs), `submit_copies` 0.982, every measurement ok.
- Checks with the CI flags: fmt; clippy for Windows and
  x86_64-unknown-linux-gnu; workspace tests and the provider matrix without
  a driver; both MSRV commands; docs; `rhi_sim --null`; unsafe audit
  against 1f0ef4e; leaf Miri for the Linux target.
- Gaps: no Linux binary ran here. The hosted job must still confirm the
  gate ratio and run its native lavapipe, Slang, SPIR-V and golden steps
  for the first time. The leaf was not rerun on GPU hardware.
- Follow-up: CI run 50902454634 confirmed the Linux gate and ran the native
  lavapipe step. Every test and image comparison passed; only
  `check_validation.py` failed, on the layer's own warning that
  VK_LAYER_ENABLES is deprecated and cannot be mixed with the settings
  file. The variable is gone and `validate_sync` in the settings file
  enables the check. The script is unchanged and still demands evidence of
  active synchronization validation. The wgpu headless and golden steps
  after it have yet to run.

## V4 — Presentation, device loss and driver cache

- [ ] Exercise Win32 and supported Linux surfaces, queue compatibility,
      minimized windows, resize, timeout, discard, outdated and lost surfaces.
      Verify safe semaphore reuse and old swapchain retirement.
      *Open: Win32 runs on the GTX 650, Xlib, Xcb and Wayland on lavapipe (S9).
      No run produced an acquire timeout or met a queue family that cannot
      present.*
- [x] Lose a device during compilation, pending uploads, readbacks and an
      acquired frame. Reject old handles and late results after recreation.
      Verify resource rebuild and surface takeover. *Loss is injected with
      `Device::lose` and `simulate_device_loss`, not a real driver reset.*
- [x] Review provenance and synchronization of persistent driver data.
      Demonstrate safe reuse, rejection and independent reset. An in-memory
      fallback alone leaves persistence unverified. *Reuse is demonstrated on
      GTX 650 only; lavapipe returns no cache data. Provenance rests on the
      trust model in decision #50; the residual risk is owner-accepted on
      2026-12-21 (no keyed MAC).*

### V4 local review — 2026-12-21

- Range `20924c4..HEAD` on `codex/rhi-v4` (from `codex/rhi-v3`, PR
  razedproduction/pragma.component-rhi#1 not merged). Decisions #49
  (presentation), #50 (driver cache), #51 (test-only Win32 window).
- Scope. The facade's native device still returns `NativeUnsupported` for
  textures and pipelines, so presentation is a closed leaf profile (clear
  and present, like V3 graphics). The facade `Surface` stays wgpu and Null
  until V5. No facade API change; `pragma_rhi_vk` is an unpublished leaf.
  New leaf API: `Loader::try_presentation_adapters`, `Surface`,
  `Adapter::{create_surface, surface_support, open_presenting,
  with_driver_cache}`, `Device::{epoch, surface_extent, configure_surface,
  acquire_frame, present_clear, discard_frame, frame_probe, release_surface,
  has_swapchain, parked_swapchains, persist_driver_cache,
  driver_cache_report, driver_cache_bytes}`, `DriverCache` and its types,
  `Error::{Surface, Cache}` (the enum was already non-exhaustive). New leaf
  dependency: `raw-window-handle` 0.6.2 from the workspace.
- Presentation. One family must serve graphics and present, otherwise
  `SurfaceFault::QueueFamily`. Completion without present fences follows the
  table in `docs/architecture.md`. The first run under synchronization
  validation found three real defects, fixed before the commit: a discarded
  frame signaled its render-finished semaphore without a present, two
  consecutive probe copies lacked a transfer barrier, and a
  present-after-write hazard followed the discard path. Discard is now an
  empty submission that only consumes the acquire semaphore and leaves the
  image alone; the hazard did not recur.
- Driver cache. Every device owns a `VkPipelineCache` (also without
  persistence) used by the compute, scan and graphics pipeline creations.
  Entries are `pipeline-cache-<vendor>-<device>-<uuid>.bin` with a 64 byte
  envelope and an FNV-1a 64 checksum; limits default to 16 MiB per entry and
  64 MiB total. Persisting happens only from a live device whose cache grew
  since creation. The checksum covers damage, not a hostile writer; the
  directory must be per user (decision #50, open question below).
- Unsafe. Audit against the V3 layers: 51 to 80 occurrences. New:
  `present.rs` 18 (#49), `cache.rs` 3 (#50), `tests/presentation.rs` 8
  (#51). `transfer.rs` stays at 26, `lib.rs` at 2; no site was added to the
  V3 files. Each block has a local `// SAFETY:` comment.
- Hardware evidence (Windows 10). Real top-level Win32 windows through
  `crates/pragma_rhi_vk/tests/presentation.rs`: 6 tests on GTX 650 and 6 on
  lavapipe (software, GDI presentation), clear colors read back through the
  probe texel for 48 frames over 3 images (semaphore reuse), resize with
  recreation and old chain retirement, minimize (extent 0x0, `ZeroExtent`,
  recovery after restore), a destroyed window (GTX 650 reported `Outdated`
  on present; lavapipe reports nothing), replacement by a surface of a new
  window on the same instance, discard returning the same image, stale and
  foreign frames, foreign instance surfaces, headless adapters refusing
  surfaces. `tests/recovery.rs`: loss with a pending copy, readback, scan
  in flight and an unprepared kernel, old buffer ids and scan tickets
  rejected by the new device, and a lost device never persisting data.
  Facade test `native_loss_and_rebuild` (ignored, native) rebuilds buffers
  after `simulate_device_loss`. `tests/driver_cache.rs` on GTX 650: cold
  prepare of the four scan pipelines 6.9-7.1 ms with a 36 byte cache, 11015
  bytes persisted, warm prepare 1.3-2.0 ms with all 11015 bytes accepted by
  the driver and identical scan results; one flipped byte, truncation and a
  foreign file were rejected with `Integrity`, `Length` and `Schema`, the
  entry deleted and shader entries intact; `clear` removed only the driver
  entry; four concurrent writer threads left one complete entry
  and no temporary file; a vanished directory returned `Error::Cache` with
  the in-memory cache still serving. Lavapipe returns only the 32 byte
  header, so persistence is a no-op there and the rejection and limit tests
  skip their driver part (host tests cover the envelope).
- Validation. A local script (`target/v4-vv.sh`, not committed) ran (Khronos 1.4.370.0 in `target/vvl`,
  synchronization validation) of all four leaf test executables with
  `--include-ignored` on both ICDs: 21, 3, 3 and 6 tests per ICD passed and
  `tools/check_validation.py` found validation active and no errors.
- Checks: fmt; clippy all targets with `--all-features` and each of none,
  native, wgpu and both for the facade, `-D warnings`; Linux target
  `cargo check` and clippy of the leaf; workspace tests all features; rustdoc;
  MSRV 1.88 tests (139 passed) and doctests; cargo-deny advisories, bans,
  licenses and sources; cargo-semver-checks against origin/main 202 passed,
  no update required; host Miri on the leaf lib 16 passed (the two file
  system store tests are `cfg_attr(miri, ignore)` as isolation forbids
  files); base audit (80 unsafe occurrences against 51 in the V3 layers,
  every increase has a new decision for its file).
- Null bench gate, three rounds. Against `codex/rhi-v3` (20924c4), where the
  facade source is identical: every measurement ok, largest ratio 1.014,
  runner noise 0.5%. Against `origin/main` (1f0ef4e) the same facade source
  reads `submission/submit_copies/1000` at 1.31 (291 to 383 µs) and flags a
  regression; V4 changes no facade source, so that is inherited from the V1
  to V3 branch history (the V3 record measured 0.94 against its own base),
  not from V4. The V3 owner should confirm before merging PR #1.
- Review round 1 fixes (coordinator review of `20924c4..c275223`), as new
  commits. Presentation: `release_surface` and `Device::drop` first consume
  an acquired frame's acquire semaphore (`settle_frame`, an empty
  submission) before the drain and destroy, so no signal is pending; if that
  fails other than by loss the chain is leaked rather than freed.
  `State::destroy` folds the tracker serial, so an old `Frame` is
  `StaleFrame` after release and configure on one epoch. Chains that cannot
  be retired are parked (at most 2, typed `SurfaceFault::Parked` when full),
  retried before every configure and acquire. Surface ownership is one
  atomic claim; a failed creation retires the old swapchain (Vulkan retires
  it regardless) and leaves the device `NotConfigured`. Driver min/max
  extents use non-panicking bounds, and an image minimum above the supported
  count is `SurfaceFault::ImageCount`. `Timeout` maps only at the acquire
  call site. Submissions use stack arrays. Window thread affinity is
  documented on `Surface` and in #49. Cache: `Error::Cache` and
  `CacheError::Io` carry typed `CacheError` and `io::ErrorKind`; transient
  read errors give `CacheLoad::Unreadable` and never delete; the entry is
  opened once and checked on the handle (symlinks and reparse points are
  refused); the payload is not copied; `persist_driver_cache` queries the
  driver size first and applies the entry limit before fetching; eviction
  no longer formats per entry; `DriverCache::open` refuses a symlink or
  reparse point directory (`CacheError::NotDirectory`). New tests: acquire
  then release and acquire then drop followed by takeover (hardware, under
  validation), old frame stale after release and configure, `pick_images`
  error, acquire-only timeout mapping. Unsafe counts are unchanged (80).
  Rerun: fmt, clippy `-D warnings` (workspace all features, Linux leaf),
  workspace tests, rustdoc, Miri on the leaf lib (17 passed, 6 ignored), the
  audit, and the leaf test executables with `--include-ignored` under
  synchronization validation on GTX 650 and lavapipe (clean).
- Residual provenance risk (#50). The envelope checksum is keyless FNV-1a: it
  detects damage, not a forger. A principal that can write the cache
  directory can feed arbitrary bytes to the driver. Mitigation is the
  caller's duty to place the directory in an owner-only location (ACL or
  mode 0700), which `DriverCache::open` cannot enforce and only verifies to
  be a plain directory. Owner decision 2026-12-21: no keyed MAC or signing;
  the keyless FNV-1a integrity check stays and this residual risk is
  accepted by the owner.
- Gaps and caveats. Linux surfaces are unverified at run time. Device loss
  is injected, not a real TDR. No hardware produced an acquire timeout
  (GTX 650 under DWM and lavapipe never starve the swapchain, also with a
  minimized window); the `NOT_READY` and `TIMEOUT` mapping has a unit test.
  Lavapipe does not report a destroyed window as lost. Pixels are verified
  through the probe texel, not a screen capture. `VK_EXT_swapchain_maintenance1`
  is not used. Tests need an interactive desktop session. No new failure
  injection inside pipeline creation was added beyond the existing scan hooks.
- Open questions for the coordinator. (1) Answered 2026-12-21: the
  provenance model of decision #50 is accepted without signing. (2) The facade surface API for
  native devices belongs to V5 once native textures exist. (3) The presenting
  adapter list is a separate instance from `try_adapters`; surfaces are
  foreign across them by design.

## V5 — Consumer integration

- [x] Run compute and rendering on shared buffers without host readback.
      Test compute-only startup without the renderer. Compare CPU and GPU
      end-to-end costs at several workload sizes, including transfers and
      frame impact. Record the crossover or retain CPU execution.
- [x] Exercise a Physis-style tick N to N+1 coupling harness with replayed
      readiness, late results, CPU fallback and retry. Verify Strict state
      is unaffected by GPU timing across worker counts. Record actual solver
      acceptance in Physis M9 when available.

- [ ] Port renderer `ShaderLibrary` imports, `ShaderDef` switches, source
      locations and embedded mip shaders. Test cycles, missing imports and
      variant selection. Keep view-wide values in uniforms.
- [ ] Integrate loading progress, cancellation and deterministic installation
      through public APIs. Verify one resolved RHI version across consumers.
      Replace mixed backend requests. Run `views_pick`, `ui_path` and engine
      `clear`. On Windows verify a useful failure without compatible Vulkan.
- [ ] Run the following matrix offline on Windows and Linux without an SDK.
      Record compiler calls, cold and warm duration, validation and pipeline
      creation time, peak memory and disk usage.

| Scenario | Expected observation |
|---|---|
| Empty cache then unchanged restart | Each required variant compiles once, then zero compiler launches |
| Shared import, defines or quality change | Only affected missing variants compile |
| Compiler or target changes | No stale reuse |
| Driver changes with identical shader inputs | Driver cache resets, valid SPIR-V survives |
| Truncated entry, interrupted write or concurrent launches | Independent recovery, no partial artifact accepted |
| Read-only cache | Valid results usable in memory |
| Missing compiler on a miss, timeout or bad output | Bounded failure with diagnostics, retry succeeds after repair |
| Steady gameplay | No compiler launches or blocking compilation |

### V5a local review: native resources, bindings and compute translator — 2026-12-22

- Range `43561df..HEAD` on `codex/rhi-v5a` (from `codex/rhi-v4`, PRs #1 and #2
  not merged). Commits `7197a7c` (leaf registry and translator, DECISIONS
  #53) and `fc4392b` (facade, DECISIONS #54, `docs/migration-2.0.md`), plus
  this record. Not pushed; no PR.
- Scope. Only the first V5 checkbox is touched, and only in part: compute-only
  startup without renderer, surface, texture or graphics object is verified;
  shared compute and render buffers, the CPU and GPU crossover, the Physis
  harness, renderer shader porting and the cache matrix are later V5 sessions
  and stay unchecked.
- API added. Leaf: `TrustedModule`, `Interface`, `Slot`, `Access`, `Command`,
  `BufferUse`, `BufferKind`, `Stages`, `LayoutBinding`, `GroupEntry`,
  `Error::Interface`, and on `Device` `allocate_buffer`, `create_set_layout`,
  `create_pipeline_layout`, `create_compute_pipeline`, `create_bind_group`,
  `release_group`, `submit_commands`. Facade: `ComputePass::dispatch_workgroups_indirect`,
  `RhiError::UntrustedShader`, native re-exports `TrustedModule`,
  `TrustedAccess`, `TrustedInterface`.
- API impact and breaks (all in `docs/migration-2.0.md`, L-09 to L-15). Native
  `create_shader_module` accepts only registry modules (WGSL rejected);
  native supports buffers and compute only; no push constants; pipelines are
  built synchronously on native; counts of 256 layouts and pipelines and 4096
  groups; Null runs no kernel. cargo-semver-checks finds no source break
  (229 passed, default and `native` features): the new error variant is
  `#[non_exhaustive]` and the new method is additive, so the break is
  behavioural and the 2.0 version bump is the coordinator's decision.
- Unsafe. `transfer/dispatch.rs` is new with 7 sites (#53); `transfer.rs` stays
  at 26 and `lib.rs` at 2 (flags and usage fields are safe code). The audit
  against the V4 `layers.toml` reports 87 occurrences in 10 files (80 before).
  `pragma_rhi` keeps `#![forbid(unsafe_code)]`. Each block has a `// SAFETY:`
  comment. Host Miri on the leaf lib: 19 passed, 6 ignored (hardware).
- Kernels. `reduce`, `scanblock`, `scanadd` and `particle` are reviewed
  sources reproduced byte for byte by `tools/package_slang.py` (Slang
  2026.24.2) and validated by `spirv-val --target-env vulkan1.2` (CI list
  extended). Bounds argument per kernel in `docs/architecture.md`.
- Hardware evidence (Windows 10). `tests/compute.rs`: native equals the CPU
  oracle for reduce, multi-level scan and three particle steps (direct and
  indirect) at 2^8 to 2^20 words plus 257, 1000, 65537 and 300001 words, on
  GTX 650 and on lavapipe; destroy of groups and buffers while 64 dispatches
  are pending retires cleanly and the handles are stale at once; unregistered
  words and WGSL are refused on native. Binding mismatches (usage, missing
  binding, layout vs module interface, read-only vs writable, dynamic offset
  count, alignment and range, workgroup count, indirect usage, alignment and
  bounds, destroyed group, a group pinning its buffers and layout) are rejected
  with the same errors on Null and native. `tests/dispatch.rs` (leaf): the
  particle kernel step, dedupe of layouts and pipelines, rejected streams that
  consume no submission index, release while pending, foreign device ids.
- Validation. `target/v5a-vv.sh` (not committed; adapted from the V4 script)
  ran leaf lib, `dispatch`, `driver_cache`, `recovery`, `presentation` and
  facade `compute` and `headless` with `--include-ignored` under
  synchronization validation on GTX 650 and lavapipe: all exit 0 and
  `tools/check_validation.py` reports validation active and no errors. The
  first run found an outdated `headless` assertion (an empty native compute
  pass is now valid); it now uses a pipeline-less dispatch instead.
- Checks: fmt; clippy `-D warnings` all targets for the facade with none,
  native, wgpu and all features and for the leaf, Linux target clippy of the
  leaf; workspace tests (all features) and the four feature combinations of
  the CI job (117, 122, 119 and 125 passed; no wgpu in the native tree);
  rustdoc `-D warnings`; MSRV 1.88 tests and doctests; cargo-deny (advisories,
  bans, licenses, sources ok; one unmatched-license warning, already present);
  audit; Miri; semver-checks against `43561df`.
- Null bench gate, three rounds against `43561df`: every measurement ok.
  `recording/encode_copies/1000` read 1.135 with a limit of 1.596 (the
  rounds disagreed widely; it runs no compute path); the rest are within
  0.986 to 1.032; runner noise 0.3%. `size_of::<Op>()` still satisfies
  `MAX_OP_BYTES` (the test passes).
- Gaps. Null does not execute shaders by design: "native = Null = CPU
  oracle" means native equals the CPU oracle, while Null accepts and rejects
  exactly like native and moves data byte for byte (accepted by the
  coordinator). No push constants. Barriers are one global memory dependency
  per data-moving command, not per range, and each bind group owns a
  descriptor pool (both accepted as recorded gaps). Native pipelines are
  created synchronously. Linux is compile-checked only (recorded gap). Native
  layouts and pipelines are permanent per device (L-15). The out-of-range
  indirect count rule on wgpu relies on wgpu's own validation and was not
  measured. No cost measurement of native dispatch yet (the V5 crossover item).
- Review round 1 fixes (coordinator review of `43561df..ff29116`), commit
  `b54f329` (DECISIONS #55). A: indirect dispatch is sound. The translator
  copies the three words into a private scratch slot, the reviewed kernel
  `clampargs` zeroes any triple with a count above 65535, and only the slot
  is dispatched (barrier after the copy and after the kernel); at most 256
  indirect dispatches per submission on every provider; the SAFETY comment
  and the facade docs state the semantics; ledger L-12 is a safety entry.
  Tests under synchronization validation: 0xFFFFFFFF and 65536 in each
  dimension from the host and from a kernel (`reduce` writing the arguments),
  65535 and (1, 1, 1) still run, a skipped and a valid dispatch in one
  submission in both orders, 256 and 257 per submission. B: `ComputeLimits`
  checks every set and pipeline layout against the device (sets, per-stage
  and per-layout buffers, dynamic counts); typed `Error::Layout`; unit tests at
  each limit and limit + 1, a hardware test with the device's own limits. C:
  the registry test parses the reflection and the SPIR-V structurally per
  binding (set, binding, access, minimum range, workgroup size, entry point)
  and compares both with the table for all six modules. D: the command stream
  and its offsets live in device-owned storage reused across submissions
  (`Command` has no lifetime), no SmallVec spill. E: size casts are checked.
  F: object limits are stated as permanent in L-15. G: typed errors instead of
  `Error::Invalid`. H: ledger L-16 to L-19 (NativeUnsupported no longer
  returned, leaf API growth, robustBufferAccess, delayed buffer destruction).
  Also confirmed: `Error::from(vk::Result)` maps `ERROR_DEVICE_LOST` to
  `Lost`, which `run` turns into a lost device, and `queue_submit` failures
  take the same path as the transfer submission (#42); a command buffer left
  recording by a failure between begin and end is reset with its pool at the
  next use of the slot. An INDIRECT buffer bound writable in the dispatch that
  reads it is rejected by the facade usage scope on Null and native (tests).
  Unsafe counts are unchanged (7 in dispatch.rs, total 87); the clamp
  recording sits in the existing block.
- Round 1 checks: fmt; clippy `-D warnings` for the facade with none, native,
  wgpu and all features, for the leaf and the leaf on the Linux target;
  rustdoc `-D warnings`; workspace tests (all features) and the four feature
  combinations (117, 123, 119 and 126 passed); MSRV 1.88 tests (151 passed)
  and doctests; cargo-deny ok; audit (87, decisions #53 and #55 for
  dispatch.rs); semver-checks against `43561df` with `native`: no update
  required (229 passed); Miri on the leaf lib: 23 passed, 6 ignored
  (hardware). Native tests with `--include-ignored` under synchronization
  validation on GTX 650 and lavapipe (leaf lib, `dispatch` 4, `driver_cache`,
  `recovery`, `presentation`, facade `compute` 10 and `headless`): all exit 0,
  `check_validation.py` clean. `tools/package_slang.py` reproduces `clampargs`.
  Null bench gate against `43561df`, three rounds: every measurement ok;
  `submit_copies/1000` reads 1.044 (280.6 to 292.9 µs, the per-submission
  count of indirect dispatches walks the ops once), runner noise 4.7%.
- Open questions for the coordinator. (1) Per-group pool batching and
  per-range barriers before V5b.
- Recorded gap (coordinator decision): the behaviour of over-limit indirect
  counts on the wgpu reference provider is documented as "dispatches
  nothing" but is not measured or tested; wgpu relies on its own indirect
  validation. No work is planned now.
- Round 2 (coordinator review of `96880cc`). `codex/rhi-v4` (with the V3
  hosted CI fixes, DECISIONS #56) is merged into this branch (`f35824c`),
  the decision log stays in numeric order (#53 to #56). The indirect dispatch
  count is now taken while each command buffer is validated
  (`Batch::indirect`, limit 256 and the error unchanged, still refused before
  anything is submitted, same on every provider). `release_group` ignores the
  private clamp group's id as `release` ignores the scratch buffer; test
  `the_indirect_scratch_survives_release_attempts` releases every foreign id
  and still runs an indirect dispatch (it fails with the guard removed).
- Round 2 checks, with the exact CI flags: fmt; clippy `-D warnings` for the
  whole workspace, all targets and features, on Windows and with
  `--target x86_64-unknown-linux-gnu` (stub `cc` and `ar` outside the
  repository for criterion's `alloca`); MSRV 1.88 with
  `RUSTFLAGS="-D warnings"`, all targets (152 passed) and doctests; rustdoc
  `-D warnings`; cargo-deny ok; audit against `codex/rhi-v4`'s `layers.toml`
  (87, passed); workspace tests with `--include-ignored` on the GTX 650, one
  thread (374 passed, 0 failed); the four facade feature combinations (117,
  123, 119, 126 passed); the native executables under synchronization
  validation on GTX 650 and lavapipe (all exit 0, validation clean); Miri on
  the leaf lib (24 passed, 6 ignored). Null bench gate, three rounds, base
  `f35824c` (before the fold) against head: `submission/submit_copies/1000`
  288.06 to 287.19 µs (0.997), all measurements ok, runner noise 0.2%
  (`encode_draws` reads 0.614 against that base's 12.00 µs outlier; against
  `43561df` it was 1.010 in round 1). Round 1 measured `submit_copies` at
  280.6 µs against `43561df` and 292.9 µs with the separate walk, so the fold
  removes the 4% round 1 reported.

### V5b part A local review: native textures and layout tracking — 2026-12-22

- Range `1ffd269..HEAD` on `codex/rhi-v5b` (from `codex/rhi-v5a`): `6832d3c` (leaf, DECISIONS
  #57), `b972eb8` (facade, ledger L-20, L-21) and this record. Not pushed; no PR.
- Scope. Textures, views, samplers, texture and sampler bindings and the three texture copies
  on native, with per-subresource layout tracking. No V5 checkbox is completed: render passes,
  graphics pipelines, `render_job`, timestamps and shared compute and render buffers are
  part B.
- API impact. Facade: no signature change (semver-checks against `codex/rhi-v5a`: 229 pass);
  behaviour breaks L-20 and L-21. Leaf: one intended major break reported by semver-checks
  (`GroupEntry` fields replaced by `resource`), with the other leaf changes in L-22.
- Unsafe. New `transfer/texture.rs` with 14 occurrences (#57); `dispatch.rs` stays at 7;
  total 101 in 11 files. The audit against V5a's `layers.toml` passes.
- Checks (Windows 10, exact CI flags): fmt; clippy `-D warnings` for the workspace, and for
  the facade with none, native, wgpu and both; Linux-target clippy of the workspace; the four
  facade feature sets (117, 130, 119, 133 passed); workspace tests (343 passed); rustdoc
  `-D warnings`; MSRV 1.88 all targets (161) and doctests; cargo-deny; Miri on the leaf lib
  (26 passed, 7 ignored); `package_slang.py`; `rhi_sim --null`.
- Hardware. Workspace with `--include-ignored --test-threads=1` on the GTX 650: 393 passed.
  Leaf lib, `dispatch`, `driver_cache`, `recovery`, `presentation` and facade `compute`,
  `headless`, `textures`, `slang`, `scan` under synchronization validation on GTX 650 and
  lavapipe (LLVM 23.1.7): all pass, `check_validation.py` clean. `rhi_golden
  --compare-vulkan` on lavapipe: seven scenes, diff 0 (closed profile; not yet through the
  facade).
- Changed assertions. Native `create_sampler` is no longer `NativeUnsupported`
  (`compute.rs`, `headless.rs` now assert it for a render pass); native adapters report
  compression families (`slang.rs` now asserts that a tile implies its family).
- Bench gate against `codex/rhi-v5a`, three rounds: all nine measurements ok (0.972 to
  1.010 head/base), runner noise 0.3%. These are Null benches; native texture cost was not
  measured.
- Gaps. ASTC never ran natively: neither adapter offers it, so only Null covers the two
  ASTC formats. `rhi_golden --adapter warp` differs on `textured` here, with the same hash on
  the V5a base (DECISIONS #26). Hosted CI, including the new `textures` step, has not run;
  Linux is compile-checked only. Multisampled textures can be created but not yet rendered or
  bound.
- Review round 1 (coordinator review of `1ffd269..ec955a0`), commit `d441701` (DECISIONS
  #58, ledger L-23, L-24). A: a view needs a binding or attachment usage (all providers and
  the leaf). B: filtering is carried through the leaf sampler binding, unfilterable texture
  and filtering sampler pairs are refused at pipeline creation, and the device is asked
  whether it filters a format. C: an unused buffer stride is passed as tightly packed; the
  local validation layer did not report the old behaviour, so a unit test on the region
  holds it. D: `check_hazards` is tested on the leaf (fails with the call removed); the
  facade already refuses the same dispatch. E: comment rewrapped. The textures test now
  says per native adapter whether BC and ASTC ran.
- Round 1 checks: the list above with 117, 133, 119, 136 (feature sets), 346 (workspace),
  164 and 182 (MSRV), 400 with `--include-ignored` on the GTX 650; validation clean on both
  adapters; Miri on the leaf lib 26 passed, 8 ignored, with a private sysroot; audit 102
  (15 in texture.rs). Bench gate against `codex/rhi-v5a`, three rounds: all ok (0.737 to
  1.008; the low `encode_draws` value is a slow base reading of 9.82 µs against 7.42 µs in
  the earlier run), runner noise 0.4%. ASTC still has no native run.

### V5b part B local review: native rendering — 2026-12-22

- Range `e2ceba8..HEAD` on `codex/rhi-v5b-render`. Not pushed; no PR.
- Scope. Leaf: render pass and framebuffer caches, graphics pipelines from registry stages,
  render commands with direct, indexed and indirect draws, pass timestamps. Facade: registry
  reflection, four new pass commands, native `render_job`, passes and timestamps. No Surface.
  No V5 roadmap checkbox is ticked here; that is the coordinator's.
- API impact. Facade, additive: `RenderPass::set_stencil_reference`, `set_blend_constant`,
  `draw_indirect`, `draw_indexed_indirect`; native adapters advertise `PASS_TIMESTAMPS`.
  Behaviour breaks: ledger L-25, L-26, L-27. Leaf: the render types, `record_pass`,
  `create_render_pipeline`, the render and `Timestamp` variants of the non-exhaustive
  `Command`, the timestamp methods, `BufferUse::vertex` and `index`. semver-checks against
  `codex/rhi-v5b` passes for both crates.
- Decisions #59 to #62. Unsafe: `transfer/render.rs` 22 (#60) and `transfer/timestamps.rs` 7
  (#62) are new, `dispatch.rs` goes from 7 to 9; total 133 in 13 files. The audit against
  the `layers.toml` of `e2ceba8` passes.
- Checks (Windows 10): fmt; clippy `-D warnings` for the workspace, the Linux target and the
  facade with none, native and wgpu; facade tests with none, native, wgpu and both (117, 136,
  119, 139 passed); workspace tests (352 passed) and with `--include-ignored
  --test-threads=1` on the GTX 650 (423 passed); rustdoc `-D warnings`; MSRV 1.88 all
  targets (167) and doctests (185); cargo-deny; Miri on the leaf lib (26 passed, 11 Vulkan
  tests ignored); `package_slang.py`; `rhi_sim --null`. The compute-then-draw facade test
  was added after that run; it was then run with clippy, the Linux target, MSRV and
  validation.
- Hardware. Leaf lib, `dispatch`, `driver_cache`, `recovery`, `presentation`, `render` and
  facade `timing`, `compute`, `headless`, `textures`, `slang`, `scan`, `render` under
  synchronization validation on GTX 650 and lavapipe (LLVM 23.1.7): all pass,
  `check_validation.py` clean.
- Parity. `rhi_golden --compare-vulkan` on GTX 650 and lavapipe: each of the seven scenes
  drawn through the native facade equals the closed profile byte for byte, also under
  synchronization validation.
- Bench gate against `e2ceba8`, three rounds, run alone. First run: `encode_draws` 1.239
  (9.05 against 7.34 µs), every other measurement ok. Five alternating runs of that bench
  read 7.47 to 7.87 µs on head and 7.39 to 7.46 µs on base, and the whole gate rerun passed
  with all nine ok (`encode_draws` 1.010), runner noise 0.1%. The cause of the slow reading
  was not found; this bench also read 9.82 µs once on the part A base. Native rendering cost
  was not benchmarked.
- Gaps. `rhi_golden --adapter warp` differs on `textured` (`3bd4194f04d5e1fe`), with the
  same hash at `e2ceba8` (#26). Hosted CI, including the new `render` and `timing` steps,
  has not run; Linux is compile-checked only. No registry graphics stage uses a storage
  texture, so attachment against storage use in one pass cannot be expressed; only the
  sampled case is tested. That test is due with the first registry graphics stage that uses a
  storage texture. Indirect draws were not measured on DX12, other adapters or wgpu
  with indirect validation off. Native reports no record and queue CPU times. `6f168f5`
  changed reflection without its ledger entry; `c8f3837` adds it.
- Review fixes after `ed5ca85`: colour target lists ending in or holding only `None` built an
  invalid pipeline (VUID-VkGraphicsPipelineCreateInfo-renderPass-07609, which the native
  tests passed through); `Device::release` could release the draw clamp's argument buffer;
  the leaf accepted states and attachment counts and sizes the device refuses; the null
  provider accepted an indexed strip draw without `strip_index_format` (ledger L-28). The
  native adapter still reported `Limits::default()` then, so on a device with fewer than eight
  colour attachments the facade accepted what the leaf refused. Closed by #66 (S2c review).

### V5c local review: compute cost study and tick coupling harness — 2026-12-22

- Range `b0447ad..HEAD` on `codex/rhi-v5c`. Not pushed; no PR.
- Scope. `tests/compute_cost.rs` with `tools/compute_cost.py`, `tests/coupling.rs`, a
  compute-only startup test, and one library fix the measurements required (#63): buffers
  the host reads now prefer cached memory. No V5 checkbox is ticked here; both criteria are
  considered met for this gate, with the limits below. That decision is the coordinator's.
  Coordinator review of `4d63e1c`: both accepted and ticked, CPU execution retained for work
  that is read back.
- API impact. Leaf: `BufferUse::host_read`, an additive field of a non-exhaustive struct.
  Facade: none. No new unsafe site and no new dependency.
- Compute output drawn from a shared buffer without host readback is
  `compute_then_draw` in `tests/render.rs`; compute-only startup without renderer objects is
  `native_compute_only_startup` in `tests/compute.rs`.

#### Cost study

GTX 650 and lavapipe (a software driver, not GPU evidence), release, every run its own
process, five runs; a cell is the middle of the per-run medians of 15 samples, in
milliseconds. Kernels: `reduce`, `scanblock`/`scanadd` and `particle` once (light) and 64
times (heavier, 64 dispatches with barriers). CPU: the same integer work on `pragma_core`
jobs, one and eight threads, results checked equal. Sizes 2^8 to 2^22 words, none dropped.
Both drivers support pass timestamps. lavapipe was not retaken after #63: it has one memory
type, so its choice did not change.

| Kernel | Words | CPU 1 thread | CPU 8 threads | GTX upload | GTX submit | GTX wait | GTX readback | GTX total | GTX GPU | lavapipe total |
|---|---|---|---|---|---|---|---|---|---|---|
| reduce | 2^8 | 0.0001 | 0.0008 | 0.0005 | 0.0333 | 0.0646 | 0.0010 | 0.0997 | 0.0178 | 0.235 |
| reduce | 2^10 | 0.0001 | 0.0009 | 0.0009 | 0.0364 | 0.0729 | 0.0010 | 0.112 | 0.0266 | 0.309 |
| reduce | 2^12 | 0.0004 | 0.0012 | 0.0029 | 0.0375 | 0.0759 | 0.0010 | 0.118 | 0.0294 | 0.337 |
| reduce | 2^14 | 0.0015 | 0.0048 | 0.0107 | 0.0364 | 0.0853 | 0.0010 | 0.134 | 0.0385 | 0.496 |
| reduce | 2^16 | 0.0059 | 0.0163 | 0.0420 | 0.0381 | 0.124 | 0.0010 | 0.206 | 0.0772 | 1.136 |
| reduce | 2^18 | 0.0234 | 0.0326 | 0.179 | 0.0650 | 0.602 | 0.0021 | 0.854 | 0.235 | 3.892 |
| reduce | 2^20 | 0.330 | 0.0699 | 0.930 | 0.0692 | 1.220 | 0.0022 | 2.222 | 0.864 | 15.170 |
| reduce | 2^22 | 2.169 | 0.853 | 4.431 | 0.141 | 3.720 | 0.0040 | 8.295 | 3.350 | 59.240 |
| scan | 2^8 | 0.0003 | 0.0017 | 0.0005 | 0.0333 | 0.0653 | 0.0017 | 0.101 | 0.0185 | 0.249 |
| scan | 2^10 | 0.0011 | 0.0026 | 0.0009 | 0.0401 | 0.0845 | 0.0023 | 0.128 | 0.0365 | 0.523 |
| scan | 2^12 | 0.0046 | 0.0065 | 0.0029 | 0.0395 | 0.0885 | 0.0042 | 0.136 | 0.0411 | 0.592 |
| scan | 2^14 | 0.0179 | 0.0142 | 0.0118 | 0.0511 | 0.165 | 0.0144 | 0.385 | 0.0611 | 0.892 |
| scan | 2^16 | 0.0741 | 0.0422 | 0.0422 | 0.0567 | 0.528 | 0.0497 | 0.683 | 0.140 | 2.200 |
| scan | 2^18 | 0.297 | 0.105 | 0.192 | 0.0838 | 0.874 | 0.423 | 1.579 | 0.508 | 7.839 |
| scan | 2^20 | 1.751 | 0.360 | 1.108 | 0.157 | 2.257 | 1.939 | 5.459 | 1.890 | 29.640 |
| scan | 2^22 | 8.466 | 6.107 | 4.519 | 0.165 | 7.835 | 7.601 | 20.160 | 7.458 | 115.400 |
| particle1 | 2^8 | 0.0002 | 0.0008 | 0.0005 | 0.0333 | 0.0639 | 0.0017 | 0.101 | 0.0164 | 0.210 |
| particle1 | 2^10 | 0.0008 | 0.0014 | 0.0009 | 0.0330 | 0.0642 | 0.0023 | 0.101 | 0.0167 | 0.217 |
| particle1 | 2^12 | 0.0030 | 0.0036 | 0.0029 | 0.0330 | 0.0667 | 0.0044 | 0.107 | 0.0196 | 0.221 |
| particle1 | 2^14 | 0.0112 | 0.0108 | 0.0106 | 0.0334 | 0.0778 | 0.0137 | 0.138 | 0.0294 | 0.244 |
| particle1 | 2^16 | 0.0447 | 0.0371 | 0.0414 | 0.0358 | 0.115 | 0.0486 | 0.242 | 0.0682 | 0.341 |
| particle1 | 2^18 | 0.179 | 0.119 | 0.193 | 0.0659 | 0.283 | 0.490 | 1.042 | 0.221 | 1.050 |
| particle1 | 2^20 | 0.768 | 0.485 | 1.214 | 0.132 | 1.259 | 2.030 | 4.674 | 0.916 | 3.936 |
| particle1 | 2^22 | 4.112 | 1.143 | 4.981 | 0.147 | 4.072 | 8.008 | 17.340 | 3.710 | 16.860 |
| particle64 | 2^8 | 0.0059 | 0.0067 | 0.0005 | 0.172 | 0.444 | 0.0022 | 0.623 | 0.391 | 1.588 |
| particle64 | 2^10 | 0.0234 | 0.0253 | 0.0010 | 0.169 | 0.446 | 0.0028 | 0.624 | 0.392 | 2.207 |
| particle64 | 2^12 | 0.0942 | 0.0988 | 0.0031 | 0.182 | 0.575 | 0.0059 | 0.770 | 0.514 | 3.285 |
| particle64 | 2^14 | 0.373 | 0.101 | 0.0108 | 0.183 | 1.068 | 0.0161 | 1.283 | 1.010 | 3.127 |
| particle64 | 2^16 | 1.504 | 0.206 | 0.0424 | 0.195 | 3.493 | 0.0517 | 3.783 | 3.412 | 5.564 |
| particle64 | 2^18 | 6.013 | 0.803 | 0.232 | 0.248 | 13.710 | 0.476 | 14.780 | 13.450 | 14.320 |
| particle64 | 2^20 | 24.390 | 3.220 | 1.104 | 0.270 | 51.100 | 1.982 | 54.390 | 50.680 | 48.100 |
| particle64 | 2^22 | 98.190 | 13.900 | 4.470 | 0.282 | 201.400 | 7.707 | 214.000 | 201.100 | 184.600 |

Before #63, on the GTX 650 at 2^22 words: readback 165.5 ms (`scan`, `particle1`,
`particle64`), upload 3.6 ms, end to end 177.5, 175.4 and 361.4 ms. After it: readback 7.6
to 8.0 ms, upload 4.5 to 5.0 ms.

- **With readback, CPU execution is retained.** No GPU row beats the better CPU column.
  The closest is `scan` at 2^22: 20.2 ms against 6.1 ms (3.3 times); submit and wait alone
  are 1.3 times the CPU.
- What dominates a GPU round trip: up to about 2^14 words the fixed cost of submit and wait
  (about 0.1 ms, of which the kernel is under 0.07 ms); at 2^22 words `reduce` is upload
  (4.4) and dispatch (3.7), `scan` is transfer (4.5 up and 7.6 back against 7.8 of wait),
  `particle1` is transfer (13 of 17 ms), and `particle64` is dispatch (201 of 214 ms).

Frame cost of a 0.67 ms draw alone, with the compute done on the GPU and the result left
there (the rendering case, no readback), or done on the CPU and uploaded:

| Kernel | Words | GTX draw | GTX + GPU compute | GTX + CPU compute | lavapipe draw | lavapipe + GPU | lavapipe + CPU |
|---|---|---|---|---|---|---|---|
| particle1 | 2^8 | 0.673 | 0.699 | 0.684 | 9.047 | 9.135 | 9.086 |
| particle1 | 2^16 | 0.673 | 0.785 | 1.161 | 9.069 | 9.182 | 9.238 |
| particle1 | 2^18 | 0.676 | 0.897 | 1.421 | 9.012 | 9.263 | 10.670 |
| particle1 | 2^20 | 0.674 | 1.491 | 2.652 | 8.973 | 9.767 | 15.420 |
| particle1 | 2^22 | 0.674 | 3.773 | 11.820 | 9.011 | 12.260 | 34.510 |
| particle64 | 2^8 | 0.672 | 1.226 | 0.678 | 8.999 | 10.400 | 9.143 |
| particle64 | 2^16 | 0.672 | 4.015 | 1.002 | 9.086 | 14.290 | 9.395 |
| particle64 | 2^18 | 0.673 | 13.470 | 1.866 | 8.952 | 22.340 | 11.350 |
| particle64 | 2^20 | 0.671 | 49.980 | 5.646 | 8.980 | 53.650 | 18.270 |
| particle64 | 2^22 | 0.671 | 194.100 | 23.710 | 9.006 | 183.100 | 46.020 |

- **With the result resident, the light `particle1` crosses over at about 2^16 to 2^18
  words.** The CPU is cheaper up to 2^14; at 2^18 and above the GPU is. At 2^16 the whole
  frames differ (0.79 against 1.16 ms) but the parts are close: the added GPU time is
  0.11 ms and the CPU's run and write are 0.11 ms.
- `particle64` is cheaper on the CPU at every size.
- The CPU frame's host parts (`run`, `pack`, `write`) are in the harness output. `pack` is a
  safe byte copy a consumer with a plain cast would not make (5.1 ms at 2^22). For
  `particle1` from 2^16 the CPU frame costs 0.3 to 0.45 ms more than the draw plus those
  parts; that residual is not explained.

Limits of the conclusion. These are trivial reviewed kernels, not solver work, and
`particle64` pays 63 barriers the CPU loop does not. The frame waits for its submission, so
nothing overlaps. The GTX 650 is old and has no device-local host-visible type, so every
native buffer is in system memory and the GPU reads it across the bus: a device-local path
with staging would move these numbers and is not part of this gate. Spread is wide in places
(end to end up to 118% of the median, `scan` at 2^14). Nothing here supports a crossover for
other hardware or kernels.

#### Coupling harness

Tick N submits, later ticks poll without blocking; what became ready or failed is recorded
in a `TickInput` and `World::apply` takes no device. Null with injected latency and the
native provider (`native_coupling`, ignored), workers 1, 2 and 8.

| Case | Test |
|---|---|
| Late result keeps the last valid one | `null_late_result_keeps_the_last_valid_one` |
| Timeout, CPU path on the next tick | `null_timeout_runs_the_cpu_path_next_tick` |
| Retry with backoff on fresh resources | `null_retry_backs_off_on_fresh_resources` |
| Device loss and rebuild | `null_device_loss_rebuilds` |
| Full ring skips without blocking | `null_full_ring_skips_without_blocking` |
| Strict identical across workers and GPU timing, and replayed from the log | `null_strict_ignores_gpu_timing` |
| Same-adapter repeatability, checked apart from Strict | `null_results_repeat` |
| All of the above natively, and a free-running run without waits | `native_coupling` |

Each rule was broken once on purpose and a test failed: a GPU result fed into Strict, Strict
depending on the worker count, a late result replacing a newer one, the CPU path in the same
tick, no backoff, reused resources, a ring of one, an incomplete record, unrepeatable
results, a wrong oracle and no rebuild. Null runs no kernel, so its "results" are the job's
input; kernel values are checked natively only. This is not solver acceptance:
**Physis M9 solver acceptance: not available.** No consumer was migrated (renderer, physics,
engine, ui, audio). Hosted CI runs the Null cases of `coupling` with the workspace tests
and `native_coupling` on lavapipe under synchronization validation; it does not run
`compute_cost`.

#### Mismatches traced to the test machine's memory

The cost harness saw GTX 650 readbacks differ from the CPU oracle four times, before and
after #63. Each compared the whole readback after upload, dispatch and copy.

| Run | Work | Difference | Reading again |
|---|---|---|---|
| before #63, 1st | `particle1` 2^22 | not kept by the harness then | not checked |
| before #63, stress | `particle64` 2^22 | 1 word, index 2851905, got `0x0688844e` want `0x068884ce` | right |
| after #63, solo 24 of 25 | `reduce` 2^22 | the sum, got `0x0c411be0` want `0x0c411c60` | same wrong value |
| after #63, stress | `scan` 2^20 | 1 word, index 816193, got `0x4af5572f` want `0x4af557af` | right |

Attempts: before #63, 100 isolated `particle1` 2^22
iterations, 0 wrong; 25 full GPU sequences, 0; one full sequence under synchronization
validation, 0; two concurrent processes of 20 sequences, 1 failure in 40. After #63, 25
single sequences, 1 failure; two concurrent processes of 20, 1 failure in 40.

Both differences with a position sit at byte offset `0x104` of a 4 KiB page with bit 7
cleared, and the reduction is short by exactly `0x80`. A check with no GPU and none of this
library (two processes copying 1536 MiB of host memory and comparing, 420 s) then reported
7 differing words, all with bit 7 cleared at page offset `0x104`. **The test machine's host
memory is faulty**, and that reproduces the signature of the mismatches; all native buffers
live in that memory. The System log also holds two fatal WHEA-Logger events (26 November and
12 December). This does not prove that no library defect exists. The harness keeps failing
on any difference and now also prints the broken level of a reduction and whether a repeat
of the job is right; no run retries or skips a mismatch. The measurements on this machine
are timings and are not expected to change, but a test pass or a golden hash made on it is
weaker evidence until the memory is repaired.

#### Checks

- Windows 10: fmt; clippy `-D warnings` for the workspace, the Linux target (stub C
  compiler and archiver for `alloca`) and the facade with none, native and wgpu; workspace
  tests with all features (361 passed, 82 ignored) and facade tests with none, native and
  wgpu (289, 311, 291 passed); rustdoc `-D warnings`; MSRV 1.88 all targets (176 passed)
  and doctests (185); cargo-deny; audit against the `layers.toml` of `b0447ad`.
- GTX 650 and lavapipe under synchronization validation: leaf lib, `dispatch`,
  `driver_cache`, `recovery`, `presentation`, `render` and facade `timing`, `compute`,
  `headless`, `textures`, `slang`, `scan`, `render`, `coupling`, `compute_cost`, ignored
  tests included: all pass, no mismatch.
- Null bench gate against `062dca4`, three rounds, run alone: all nine ok, runner noise
  5.3%. `encode_draws` reads 0.617 because the base took the slow reading (12.07 against
  7.44 µs) already noted for this bench in V5b part B.
- Gaps. Hosted CI had not run when this was written; Linux is
  compile-checked only. `rhi_golden`, `rhi_sim` and Miri were not rerun. All results come
  from the machine with the faulty memory described above.

### V5 shader admission review — 2026-12-22

- Range `a00f27a..HEAD` on `codex/rhi-v5-shaders`, pushed, no PR. Finished in a cloud container
  from the unverified snapshot `c1b4696`, which built and passed the workspace tests as it was.
  No V5 checkbox is ticked here; that is the coordinator's.
- Scope. The native provider takes application SPIR-V: it is screened, validated by naga,
  guarded, validated again and written anew (DECISIONS #64). Subset, rules and limits:
  `docs/architecture.md`, "Shader admission". Ledger: L-09, L-10, L-13 updated, L-29 and L-30
  new.
- API impact. Facade, additive: `RhiError::ShaderRejected`; semver-checks passes against
  `a00f27a`. Leaf: `AdmittedModule`, `StageModule`, `Rejection`; two breaks (L-30). Unsafe
  budget and unsafe sites unchanged.

#### Accepted and refused

- Accepted: vertex, fragment and compute stages in the subset; the renderer's `forward`,
  `outline` and `mask` shaders; depth textures read as floats; comparison samplers on 2D and 2D
  array depth textures; cube textures; 2D array textures, sampled and loaded; 3D textures by
  rule, without a test on a driver.
- Refused by one typed rule each: what the brief lists. Added because naga or its writer needs
  it: `loop-exit`, `loop-scope`, `loop-end`, `type-layout`, `constant-expression`,
  `workgroup-layout`, `graphics-workgroup`.
- Blocked textures, and by which layer. Comparing and reading one depth texture in one entry
  point: naga's front end, every provider. `Texture2DArray.Load` with a constant coordinate in a
  module without an `int2` type: a panic in naga's front end, returned as `translator-panic`,
  every provider. Arrays of cubes and 1D textures: the leaf's subset, because their capabilities
  (SampledCubeArray, Sampled1D) are not in the approved list. Earlier commits of this branch
  accepted both; that was removed.

#### What the review found in naga 30.0.1

| Defect | Seen on | Handling on native |
|---|---|---|
| A loop left from inside a `switch` is read as leaving the `switch`: it never ends. Slang writes this for a `continue`. | native and wgpu, a test that hung on lavapipe | refused, `loop-exit` |
| A case that falls through after an empty case branches to the wrong case | mutant; writer code | repaired in the IR rewrite |
| Types in function and private memory carry a layout, forbidden above SPIR-V 1.4 | mutants, then every shader with a local array or structure shared with a buffer | SPIR-V 1.4 is written |
| Layouts in workgroup memory | mutants | removed from the words; `workgroup-layout` if a buffer shares the type |
| Empty barriers, nested constant vectors | mutants | repaired |
| Overlapping array elements, values skipped by `continue`, a discard at a loop's end | mutants | refused |

wgpu uses the same front end and writer, so the first two remain on the reference provider.

#### Changes beyond the letter of the approved design

- The words pass drops member offsets and matrix strides of workgroup types, not only
  `ArrayStride`: the same Vulkan rule forbids them.
- `OpUnreachable` is refused in the source. One that naga writes itself stays when no branch
  leads to its block; naga writes it after every selection whose arms all return.
- `loop-exit` refuses ordinary Slang loops with `continue`. See the open questions.

#### Checks

In a container: Ubuntu 24.04, Rust 1.99.0, lavapipe (Mesa 25.2.8, LLVM 20.1.2), validation layer
1.3.275, `spirv-val` v2026.5 built from the commit CI pins. lavapipe is a software driver, not
GPU evidence.

- fmt with the fuzz workspace; clippy `-D warnings`, workspace, all targets and features: clean.
- Workspace tests, all features: 387 passed, 88 ignored. Facade with none, native, wgpu and both:
  131, 156, 133, 159 passed. No failure.
- rustdoc `-D warnings`; MSRV 1.88 all targets (199 passed) and doctests (188); cargo-deny;
  audit against the `layers.toml` of `a00f27a`; `package_slang.py`, with every test shader
  reproduced byte for byte; `rhi_sim --null`: pass.
- Miri on the leaf's lib: 38 passed, 15 ignored (Vulkan tests and other code Miri cannot run), in 697 s
  with other work on the machine.
- Native steps of `ci.yml` on lavapipe under synchronization validation: every test passes and
  `check_validation.py` is clean for 12 of 13 logs. The `textures` log has four
  `SYNC-HAZARD-WRITE-AFTER-WRITE` reports in `native_compressed`. `a00f27a` gives the same four
  here, and passed hosted CI, which has layer 1.4.341. The cause was not looked into.
- Operations with undefined results run on lavapipe against an oracle: NaN, infinities and
  floats out of range to integers, shifts of 32 and more, division by zero and `MIN / -1`, indices
  out of range in every kind of memory, texels outside an image: as documented.
- `forward`, `outline` and `mask` drawn natively and on wgpu: 0 channels differ.
- `rhi_golden --compare-vulkan`: pass. `rhi_golden --adapter lavapipe`: `textured` and `srgb`
  differ from the goldens, which belong to the Mesa of the CI runner; `a00f27a` gives the same
  hashes here.
- Mutation sample: 17 seed modules, 1 to 3 changes each. Final code, random seeds 1000 to 8000 by
  thousands, 2,000,000 mutants each: 16,000,000 mutants, 1,948,933 admitted, 210,425 distinct modules
  written, summed over runs, **0 invalid**. The rest was refused, about 1% of all by a contained
  panic in naga. Earlier runs found the defects above. CI runs 100,000 with seed 1.
- Fuzz target `shaders`: 72,877 runs in 241 s on the final code, no crash.

#### Acceptance on the GTX 650 — 2026-12-23

Windows 10, NVIDIA GeForce GTX 650, on `658f68c`; the measurements add `tests/admission_cost.rs`.

- Both crates, all features, hardware tests included: 482 passed, 0 failed, none ignored. The
  mutation sample was left out; CI and the container run it.
- 15 native test binaries under synchronization validation: every test passes and
  `check_validation.py` is clean, `native_compressed` included.
- `forward`, `outline` and `mask` drawn natively and on wgpu: 0 channels differ.
- `particle` with every guard against the registry's binary, GPU time of 64 dispatches, median of
  21 interleaved samples, equal results:

| Particles | Registry, ms | Guarded, ms | Ratio |
|---|---|---|---|
| 1,024 | 0.501 | 0.511 | 1.020 |
| 16,384 | 3.066 | 3.054 | 0.996 |
| 262,144 | 48.697 | 48.674 | 1.000 |

  One kernel on one GPU: the guards cost nothing measurable there. It has few buffer accesses per
  operation, so this does not bound the cost for every shader.
- `create_shader_module`, release build, median of 21: `particle` 0.24 ms, `reduce` 0.32 ms,
  `scanblock` 0.33 ms, `mask` 0.43 ms, `outline` 0.74 ms, `memory` 0.79 ms, `forward` 1.08 ms.
- The machine had memory errors before; its repair is not confirmed by a long memory test.
- The run under validation left out the tests on wgpu. Hosted CI has them and found one defect of
  the reference provider: naga puts an `ArrayStride` on workgroup arrays, which layer 1.4.341
  refuses (VUID-StandaloneSpirv-None-10684). The native leaf removes it. CI runs
  `wgpu_keeps_what_memory_holds` without the layer; everything else stays under it.

#### Gaps

- The Null bench gate was not run here; the pull request's CI runs it.
- Hosted CI had not run on this branch when this was written. The mutation step adds a release build of the facade's
  tests; this took five minutes here on four cores, and the job's limit is 30 minutes.
- The shift mask is proven by the words written only: lavapipe masks counts itself, so removing
  the guard fails no driver test. Removing the NaN, division, index, buffer or image guard does.
  Removing loop bounding or workgroup zeroing was not tried.
- `spirv-val` proves validity, not meaning. The fall-through and `loop-exit` defects gave valid
  modules; there may be others of that kind in naga that no test here has met.
- A wait for a submission passes `u64::MAX` to `vkWaitSemaphores` (`transfer.rs`), unchanged as
  agreed: with an endless shader on a driver that does not reset, it does not return.
- Undefined values from derivatives, GLSL.std.450 domain errors and data races stay, as
  documented.

#### Open questions

1. `continue` is common, and `loop-exit` refuses it in most Slang loops. Is a rewrite of the
   source by consumers acceptable, or should naga be fixed upstream, or the shape be rewritten
   before naga reads it? The last changes the approved design, so it was not done.
2. Should wgpu and null refuse `loop-exit` too? A shader that hangs is accepted there today.
3. Should arrays of cubes be added to the capability list? The renderer may want them for point
   light shadows.

### S2c native limits review — 2026-12-23

- Range `f23a195..HEAD` on `codex/rhi-s2c-limits`, pushed, no PR. No checkbox is ticked here; that
  is the coordinator's.
- Scope. A native adapter reports what the device and the leaf accept instead of
  `Limits::default()` (DECISIONS #66). Mapping and differences to wgpu: `docs/architecture.md`,
  "Limits of a native adapter". Ledger: L-31 new, L-15 updated. This closes the gap recorded in
  the V5b part B review.
- API impact. Facade: no signature changes; the values of `Adapter::limits` on native change, and
  three errors are now `LimitExceeded` (L-31). Leaf, additive: `Adapter::limits`, `DeviceLimits`,
  `Error::Limit`. semver-checks passes for both crates against `f23a195`; it does not see the
  change of behaviour, which is breaking on devices below the defaults. Unsafe sites, unsafe
  budget and dependencies unchanged. `1b13598` changed behaviour without its ledger entry; the
  commit after it adds the entry.

#### Values and tests

lavapipe (Mesa 25.2.8). "Both sides" means the exact value works down to the driver and one more is
the facade's typed error.

| Limit | lavapipe | Tested |
|---|---|---|
| 1D, 2D, 3D size, array layers | 16384, 16384, 4096, 2048 | both sides, as thin textures |
| buffer size | 268435456 | both sides |
| uniform, storage binding size | 65536, 134217728 | both sides |
| uniform, storage offset alignment | 16, 16 | the value works, smaller is refused |
| bind groups, bindings per group | 8, 1000 | both sides |
| groups plus vertex buffers | 24 | the value; one more on a device created with one less |
| dynamic uniform, storage buffers | 8000, 8000 | the value; on a device created with one less it is refused |
| resources per stage (five limits) | 8000 each | as the dynamic buffers: no layout holds 8001 |
| vertex buffers, attributes, stride | 16, 32, 2048 | both sides, the stride by a word |
| color attachments | 8 | both sides |
| invocations; sides x, y, z | 1024; 1024 each | both sides |
| workgroups per dimension | 65535 | both sides |

The conversion is a pure function, tested with invented devices: the Vulkan 1.2 minimums, a
desktop GPU, and `u32::MAX` everywhere. For each of them the fullest layout the facade accepts
passes the leaf's layout check. A request above the adapter is tested for every limit by name.

#### Checks

In a container: Ubuntu 24.04, Rust 1.99.0, lavapipe, validation layer 1.3.275, `spirv-val` built
from the commit CI pins. lavapipe is a software driver, not GPU evidence.

- fmt; clippy `-D warnings`, workspace, all targets and features; rustdoc `-D warnings`;
  cargo-deny; audit with the unchanged `layers.toml` of `main`; `rhi_sim --null`: pass.
- Workspace tests, all features: 396 passed, 104 ignored. Facade with none, native, wgpu and both:
  131, 156, 133, 159 passed. MSRV 1.88: all targets 207, doctests 189 passed. No failure.
- Native steps of `ci.yml` under synchronization validation, with the new `limits` step: every
  test passes. `check_validation.py` is clean for 13 of 14 logs. `textures` has the
  `SYNC-HAZARD-WRITE-AFTER-WRITE` reports the shader admission review describes; `f23a195` gives
  the same number here.
- `spirv-val` on the registry modules, the admission tests and the mutation sample with seed 1:
  pass. `rhi_golden --compare-vulkan`: pass. `rhi_golden --adapter lavapipe`: `textured` differs
  from its golden, with the same hash at `f23a195` (Mesa version, #65).

#### Acceptance on the GTX 650 — 2026-12-23

Windows 10, NVIDIA GeForce GTX 650, on `1305a15`.

- Both crates, all features, hardware tests included: 508 passed, 0 failed, none ignored; the
  mutation sample was left out. 16 test binaries under synchronization validation: every test
  passes and `check_validation.py` is clean.
- The card has every default limit. Color attachments 8, 2D side 16384, 3D 2048, uniform buffers
  per stage 15, dynamic uniform and storage buffers 15 and 16, uniform binding 65536 bytes,
  uniform and storage alignment 256 and 16, invocations 1536.
- `1305a15` makes the checks of a set's bindings linear. Host time of a submission of 1000
  dispatches, release build, median of 21 (`tests/admission_cost.rs`):

| Bindings in the group | Before, ms | After, ms |
|---|---|---|
| 2 | 1.38 | 1.35 |
| 32 | 3.37 | 2.94 |
| 1000 | 553.9 | 52.6 |

- The guarded `particle` measurement of the shader admission review, repeated once here, gave
  ratios of 0.995, 0.903 and 1.121. One run varies by about 10%; the earlier 1.000 at the largest
  size is not that precise.

#### Gaps

- On lavapipe almost every limit is the leaf's bound or far above the defaults,
  so the device's own smaller values are covered by the invented devices only.
- Not tried at full size: square and cube textures of the largest side, which do not fit the
  leaf's memory budget; workgroup sides at naga's 16384.
- Memory budget and object counts have no field in `Limits` and stay `OutOfMemory`. The facade
  itself does not count objects.
- Workgroup size and count errors stay `ShaderInterface` and `InvalidCommand`, as on every
  provider; the text names the limit.
- The indirect dispatch clamp is fixed at 65535, not at a lower limit the device was created with.
- Older differences left alone: the leaf refuses a uniform range that is not a multiple of 4, and
  an empty bind group layout is `NativeUnsupported`.
- A draw or dispatch still checks every binding of its groups, about 50 ns each; nothing is
  remembered between draws that use the same groups.
- Hosted CI and the Null bench gate had not run on this branch when this was written.

#### Open questions

1. `DeviceDescriptor::default()` fails on a device at the Vulkan 1.2 minimums, by 1D, 2D and 3D
   texture size, storage buffers per stage, uniform binding size, color attachments, invocations
   and workgroup sizes x and y. The GTX 650 has every default; no other GPU was tried. Should 2.0 offer a lower set of defaults for weak devices?
2. Should `Limits` gain workgroup memory and combined fragment outputs, so that a program can read
   them before it creates a pipeline?
3. Drivers are known to misreport `maxFragmentCombinedOutputResources`, and wgpu ignores it for
   some vendors. Native trusts it. If a real device reports a small value, is an exception wanted?

### S2d device-local buffers review — 2026-12-23

- Range `e294d60..HEAD` on `codex/rhi-s2d-device-local`, pushed, no PR. No checkbox is ticked
  here; that is the coordinator's.
- Scope. An object benchmark of native against wgpu (`tests/object_cost.rs`,
  `tools/object_cost.py`), two contained fixes of host time per draw that it pointed at, and
  device-local memory for native buffers the host does not map (DECISIONS #67, #68; ledger L-32;
  `docs/architecture.md`, "Memory of native buffers").
- API impact. Facade: no signature changes. Leaf, additive: `BufferUse::mapped`, `BufferMemory`,
  `Device::buffer_memory`. semver-checks passes for both crates against `e294d60`; it does not see
  the change of behaviour in L-32. New unsafe file `transfer/staging.rs` with 9 sites; every other
  count is unchanged. No new dependency.
- The old path stays reachable by commit, not by a switch: `9d69ef7` has the benchmark on the
  old code, `445921d` adds the host fixes on the old memory path. `--base CHECKOUT` alternates two
  checkouts with the same harness.

#### Measurements

lavapipe (Mesa 25.2.8, 4 cores): a software driver with one memory type. This is no GPU evidence
and cannot show a gain from device memory. Medians in ms, 10000 objects, one alternating run of
2 processes of 2 rounds; before is `9d69ef7`, after is `dd8f4aa`. `submit` is the host time of
`Device::submit`, `frame` the time from recording until the wait returns.

| Variant | Provider | submit before | submit after | frame before | frame after | GPU pass before | GPU pass after |
|---|---|---|---|---|---|---|---|
| `change`, a group per draw | native | 21.8 | 12.4 | 365 | 365 | 320 | 327 |
| | wgpu | 8.34 | 8.38 | 355 | 356 | 318 | 319 |
| `sorted`, shared groups | native | 15.7 | 2.28 | 273 | 230 | 257 | 228 |
| | wgpu | 1.55 | 1.95 | 246 | 234 | 243 | 230 |
| `update`, all object data each frame | native | 15.8 | 2.36 | 267 | 230 | 250 | 227 |
| | wgpu | 2.00 | 2.51 | 246 | 228 | 242 | 223 |
| `instanced`, one draw | native | 0.085 | 0.087 | 157 | 158 | 157 | 157 |
| | wgpu | 0.151 | 0.145 | 158 | 152 | 157 | 151 |

- Native over wgpu, host submit: `change` 2.62 to 1.48, `sorted` 10.1 to 1.21, `update` 7.89 to
  0.94, `instanced` 0.56 to 0.60. The wgpu rows show the noise between the two builds: up to 25%
  in submit and 7% in frame time.
- All of the gain comes from the two host fixes. The memory change alone, against `445921d`, 4
  alternating pairs of processes at 10000 objects: submit ratios 0.93 to 1.02, frame ratios 0.94 to
  0.98, all with 1 inside the spread. A first run of 2 pairs had `update` at 1.11 in frame time;
  this one has it at 0.984 [0.911, 1.12]. With staging forced (`--cfg pragma_staging`), submit is 12.1, 2.03 and
  2.15 ms and `write_buffer` of 10000 objects 0.087 ms: the staged path costs no more host time.
- Pictures: no unequal pixel between native and wgpu in any run, at 1000 and 10000 objects.
- `tests/compute_cost.rs` against `445921d`: unchanged within the spread. Two sizes looked slower
  in a first run (`reduce` 2^18, `scan` 2^16); six more alternating pairs gave GPU medians of 6.35
  and 6.36 ms, and 3.68 and 3.81 ms with a range of 2.4 to 4.6.
- Live device memory: wgpu 15.7 MiB in 64 MiB reserved; native reports none.

#### Where host time of a native draw still goes (not started)

- Each `Group` command marks and looks up its resources, and a draw after it checks every binding
  again; with a group per draw this is most of what is left over wgpu.
- A dispatch still binds all its sets and has a global barrier of its own, as measured in S2c.
- The stream is walked four times: validation, sampled views, recording, last uses.
- Every buffer is its own Vulkan allocation. Blocks shared by buffers would save memory and maps.

#### Checks

In a container: Ubuntu 24.04, Rust 1.99.0, lavapipe, validation layer 1.3.275.

- fmt with the fuzz workspace; clippy `-D warnings`, workspace, all targets and features; rustdoc
  `-D warnings`; cargo-deny; audit against the budget of `main`; `package_slang.py`;
  `rhi_sim --null`: pass.
- Workspace tests, all features: 399 passed, 114 ignored. Facade with none, native, wgpu and both:
  132, 157, 134, 160 passed. MSRV 1.88: all targets 210, doctests 189 passed. No failure.
- Native steps of `ci.yml` under synchronization validation, as they are and with every unmapped
  buffer staged: every test passes. `check_validation.py` is clean for all logs but `textures`,
  which has the `SYNC-HAZARD-WRITE-AFTER-WRITE` in `native_compressed` known from `main`, the same
  four in both forms.
- Fuzz target `transfers`, now with belt uploads and asynchronous readback: 3 minutes, 529,288
  runs, no finding. It runs on Null; the same decoder runs 48 fixed inputs on native.
- Miri: the leaf's `transfer` tests without `the_leaf_takes_every_layout_within_the_limits` pass.
  The whole library did not finish: that test ran for over 15 minutes and was stopped.
- `rhi_golden --adapter lavapipe`: `textured` differs, with the same hash before the memory change
  (Mesa version, #65). `rhi_golden --compare-vulkan`: pass.
- Null bench gate against `e294d60`: 3 rounds, all nine within the
  threshold, ratios 0.951 to 1.005.

#### Acceptance on the GTX 650 — 2026-12-23

Windows 10, NVIDIA GeForce GTX 650, on `448ea05`.

- Both crates, all features, hardware tests included: 520 passed, 0 failed, none ignored; the
  mutation sample was left out. 18 test binaries under synchronization validation: every test
  passes and `check_validation.py` is clean.
- Every kind of buffer the host does not map lands in `Device` memory, mapped ones in `Host`.
- `tools/object_cost.py`, 3 alternating runs of 3 rounds against each base. No unequal pixel.
  Medians in ms; first is `9d69ef7`, wgpu is from the same runs as the last column:

| Objects | Variant | frame first | frame now | frame wgpu | submit first | submit now | submit wgpu | GPU first | GPU now | GPU wgpu |
|---|---|---|---|---|---|---|---|---|---|---|
| 1000 | `change` | 6.27 | 3.47 | 3.54 | 3.16 | 1.86 | 1.88 | 2.88 | 1.19 | 1.16 |
| 1000 | `sorted` | 3.87 | 1.49 | 1.54 | 1.79 | 0.245 | 0.349 | 1.73 | 0.813 | 0.815 |
| 1000 | `update` | 3.86 | 1.52 | 1.59 | 1.79 | 0.245 | 0.349 | 1.73 | 0.818 | 0.817 |
| 1000 | `instanced` | 0.811 | 0.798 | 0.849 | 0.076 | 0.071 | 0.117 | 0.678 | 0.657 | 0.645 |
| 10000 | `change` | 59.5 | 32.4 | 33.8 | 32.7 | 20.3 | 21.0 | 27.1 | 10.4 | 10.3 |
| 10000 | `sorted` | 29.3 | 9.57 | 10.7 | 17.4 | 1.80 | 2.95 | 11.3 | 7.11 | 7.37 |
| 10000 | `update` | 29.5 | 9.86 | 10.9 | 17.4 | 1.79 | 2.83 | 11.3 | 7.12 | 7.37 |
| 10000 | `instanced` | 6.22 | 5.92 | 5.99 | 0.081 | 0.079 | 0.123 | 6.08 | 5.77 | 5.78 |

- The memory change alone, against `445921d`: GPU pass 0.45 to 0.51 of the old time for `change`
  and for all of 1000 objects but `instanced`, 0.78 for `sorted` and `update` at 10000, 0.95 to
  0.97 for `instanced`. Host submit is unchanged within the spread.
- `tools/compute_cost.py`, 3 runs of each commit one after the other, not alternating, ms:

| Work, words | GPU old | GPU new | readback old | readback new | total old | total new |
|---|---|---|---|---|---|---|
| `reduce` 2^8 | 0.018 | 0.017 | 0.001 | 0.076 | 0.099 | 0.181 |
| `reduce` 2^22 | 3.33 | 2.76 | 0.004 | 0.100 | 8.41 | 9.95 |
| `scan` 2^22 | 7.28 | 4.44 | 7.91 | 10.6 | 20.5 | 23.0 |
| `particle1` 2^22 | 3.03 | 0.569 | 7.59 | 9.46 | 15.6 | 18.1 |
| `particle64` 2^22 | 197 | 35.9 | 7.57 | 10.3 | 210 | 54.3 |

- The price is the blocking `read_buffer`: about 0.08 ms more for a small one, and 25 to 35%
  more for 16 MiB. Work that reads everything back at once and computes little is slower overall.
  A frame that keeps its data on the GPU gains: `particle1` 2^22 with a draw 4.16 to 1.25 ms.
  The compute tables of V5c above describe the old memory path.

#### Gaps

- The fallback on a full card was tested with an injected failure only, and one discrete GPU was
  tried.
- Non-coherent staging memory was not exercised; it uses the one mapping function of #36.
- `spirv-val` was not rebuilt from the pinned commit; the packaged version accepts the new shaders.
- Hosted CI had not run on this branch when this was written.
- A failed `write_buffer` longer than 4 MiB may have written a prefix.

#### Open questions

1. The fallback to host memory is silent in the facade. Should `memory_report` cover native, so a
   program can see it?
2. Staging blocks stay allocated until the device is dropped, 36 MiB at most. Is trimming wanted?
3. Do the GTX 650 numbers justify shared blocks or a transfer queue next? Not for speed: with
   10000 group changes the host spends 20 ms of a 32 ms frame in submit, so the cost per group
   command comes first.

### S9 facade surfaces on native review — 2026-12-23

- Range `9b2cf3f..HEAD` on `codex/rhi-s9-surface`, pushed, no PR. The base is
  `codex/rhi-s2d-device-local`, because `main` did not contain it. No checkbox is ticked here;
  that is the coordinator's.
- Scope. The facade's `Surface` presents through native Vulkan with the frame loop of the crate
  docs (DECISIONS #69, #70; ledger L-33; `docs/architecture.md`, "Surfaces of the native
  provider"). Window tests for Win32, Xlib, Xcb and Wayland on both GPU providers, and the
  `rhi_window` example (#71). The closed clear profile of #49 is replaced.
- API impact. Facade: no signature changes; semver-checks passes against the base.
  `create_surface` on a native instance succeeds where it was `Unsupported`. Leaf: breaking,
  semver-checks reports 8 failed lints, all in the presentation profile; L-33 names the
  replacement of each item. No new dependency, also none for tests.
- Unsafe: `present.rs` 18 to 22, `transfer.rs` 26 to 28, the test helper `tests/common/window.rs`
  49, `tests/presentation.rs` (8) is gone. The facade library keeps `forbid(unsafe_code)`.

#### Measurements

lavapipe (Mesa 25.2.8, 4 cores), a 96x64 window, one cleared pass a frame, 4 seconds for each row,
the first 100 frames left out, release build. Median / 95th percentile in µs of host time.
`acquire` is `acquire_frame`, with its wait for a free image; `submit` one `Device::submit`;
`present` is `Device::present`, in which lavapipe also copies the image to the window; `frame` from
one acquire to the next. No GPU evidence. `tests/window.rs`, `measure_acquire_and_present`.

| Window, mode | Provider | acquire | submit | present | frame |
|---|---|---|---|---|---|
| Xlib, `Immediate` | native | 1.0 / 1.9 | 14.9 / 20.1 | 126 / 160 | 178 / 227 |
| | wgpu | 4.0 / 6.1 | 22.0 / 31.4 | 185 / 220 | 268 / 311 |
| Xcb, `Immediate` | native | 1.1 / 1.9 | 15.0 / 21.1 | 128 / 162 | 179 / 227 |
| | wgpu | 3.8 / 6.1 | 20.7 / 30.5 | 178 / 212 | 255 / 297 |
| Xcb, `Mailbox` | native | 1.1 / 1.8 | 15.4 / 21.0 | 124 / 158 | 167 / 216 |
| | wgpu | 3.9 / 5.9 | 20.9 / 29.0 | 177 / 211 | 254 / 296 |
| Wayland, `Mailbox` | native | 1.2 / 2.4 | 14.6 / 19.7 | 130 / 161 | 176 / 211 |
| | wgpu | 4.2 / 6.8 | 20.6 / 30.5 | 182 / 219 | 239 / 286 |

- `Fifo` on the virtual X server does not wait for a display and equals `Mailbox`. Under Weston
  both providers present 40 frames a second.
- A counting allocator saw no allocation in `acquire_frame`, `submit_ref` and `present` after 297
  frames, with and without a submission in the frame. That was a temporary test, not committed.
- Ordinary frames: `tools/object_cost.py --base`, 2 alternating runs of 2 rounds. Native submit
  against the base is 0.99 to 1.11 by variant, 1.03 in the middle, native frame time 0.91 to 1.06.
  The wgpu rows, whose code did not change, have 0.95 to 1.08 and 0.96 to 1.02.

#### Checks

In a container: Ubuntu 24.04, Rust 1.99.0, lavapipe, validation layer 1.3.275, Xvfb, Weston 13
headless.

- fmt with the fuzz workspace; clippy `-D warnings`, workspace, all targets and features; rustdoc
  `-D warnings`; cargo-deny; audit against the budget of the base; `rhi_sim --null`: pass.
- Workspace tests, all features: 400 passed, 132 ignored. Facade with none, native, wgpu and both,
  doctests included: 297, 324, 299, 327 passed. MSRV 1.88, workspace, all features: pass.
- `tests/window.rs`, 15 programs: pass on Xlib, Xcb and Wayland, on native and on wgpu where the
  program applies to it. Native is clean under synchronization validation, shutdown included, also
  with every unmapped buffer staged. Pixels of acquired images equal those of an offscreen target
  and of wgpu, byte for byte.
- Leaf library tests with an instance without surface extensions and with an injected
  inconclusive drain: 72 passed. The tracker's host tests pass under Miri.
- Native steps of `ci.yml`, as they are and staged: every test passes, and `check_validation.py`
  is clean for all logs but `textures`, with the four reports in `native_compressed` known from
  `main`.
- Windows: libraries, tests and examples of both crates pass `cargo check` for
  `x86_64-pc-windows-gnu`. For the msvc target a C build script of a dev-dependency needs
  `lib.exe`.
- `rhi_golden --adapter lavapipe`: `textured` differs as before (Mesa version, #65).
  `--compare-vulkan`: pass.
- Null bench gate against `9b2cf3f`: 3 rounds, all 9 within the threshold, ratios
  0.955 to 0.994.

#### Found on the way

- A surface can end on another thread while its device draws into the frame. The first version
  recorded a destroyed image then. Two programs cover it now.
- wgpu 30 panics when a surface is dropped with a frame acquired: `Surface` drops the wgpu surface
  before the frame. Swapping two fields of the facade would probably avoid it (not tried). wgpu also breaks valid usage
  when a surface moves to another device (`VUID-vkDestroySemaphore-semaphore-parent`,
  `VUID-VkSwapchainCreateInfoKHR-commonparent`). Neither is touched: native does not need it. CI
  therefore validates the window tests on native alone.

#### Acceptance on the GTX 650 — 2026-12-23

Windows 10, NVIDIA GeForce GTX 650, on `276ff94`. This closes the first gap below.

- Both crates, all features, hardware and window tests included: 531 passed, 0 failed, none
  ignored; the mutation sample and the measurement were left out of that run. 18 test binaries
  under synchronization validation, `window` on native alone: every test passes and
  `check_validation.py` is clean.
- fmt, clippy `-D warnings` (workspace, all targets and features) and the audit pass.
- `measure_acquire_and_present`, one run, release build, nothing else running. Median / 95th
  percentile in µs, as in the table above:

| Win32, mode | Provider | acquire | submit | present | frame |
|---|---|---|---|---|---|
| `Immediate` | native | 1.6 / 2.1 | 50.9 / 60.5 | 154 / 196 | 209 / 255 |
| | wgpu | 23.5 / 30.0 | 82.1 / 106 | 220 / 307 | 340 / 445 |
| `Mailbox` | native | 1.6 / 2.3 | 50.7 / 66.9 | 159 / 212 | 214 / 271 |
| | wgpu | 23.6 / 34.1 | 82.1 / 113 | 233 / 320 | 354 / 482 |
| `Fifo` | native | 3.4 / 3.7 | 69.3 / 81.3 | 16584 / 16642 | 16662 / 16718 |
| | wgpu | 30.1 / 36.6 | 106 / 117 | 16506 / 16552 | 16663 / 16711 |

- With `Fifo` this driver waits for the display inside `present`, on both providers.
- `rhi_window` on native, looked at on the screen: the square is drawn before the window is
  minimized and after it is restored. While minimized, the loop skipped 181 frames and nothing
  failed. The first acquire right after minimizing can still return a frame, which the window
  test discards.

#### Gaps

- The author's run had no Windows and no GPU; the acceptance above covers both.
- Wayland is not in CI. A resize on Wayland only changes the swapchain.
- `Timeout`, a full card at swapchain creation and a lost device in acquire or present were not
  provoked; their mapping has a host test. Device loss is the simulated one.
- A device without `VK_KHR_swapchain` and a family that cannot present were not at hand.
- Vulkan 1.2 has no signal for the end of a present; an idle queue stands for it, as in #49.
- Hosted CI had not run on this branch when this was written. The fuzz targets were not run: they
  drive Null, whose code did not change.

#### What loading progress and cancellation would need from the RHI

Nothing was built for it. Progress: most of it is there. `upload_buffer`, `upload_texture` and
`upload_async` are asynchronous, a `SubmissionIndex` tells when their copies are done, and
`compile_render_pipeline` and `compile_compute_pipeline` can be polled and counted. A loader would want one number: bytes accepted by
the staging belt and bytes whose submission retired, readable without a wait, and on native the
same for the staging of #68, which today has no counters. Pipelines have no progress inside one
compilation. Cancellation: giving up an upload or a pipeline that has not started would have to take it
out of the queue, and tell that apart from work the driver already has,
which cannot be stopped, only ignored and freed when it retires. A loading screen that keeps
presenting needs no more than this review's surface, as long as uploads are spread over frames; a
budget of upload bytes for each frame would be the one new control.

#### Open questions

1. A configured size that is not the window's gives `Outdated` for ever, where wgpu scales. Should
   `SurfaceCapabilities` report the window's size, so an engine can follow it? That would be an
   added field.
2. After its window is destroyed, a surface has no capabilities, and configuring it is
   `Unsupported`, on native as on wgpu. Would `Lost` serve engines better on both?
3. Should the two wgpu findings above be fixed before V6, or are they left to the end of wgpu?

### S10 native lifetimes review — 2026-12-23

- Range `81a57d1..HEAD` on `codex/rhi-s10-lifetimes`, pushed, no PR. No checkbox is ticked here;
  that is the coordinator's, and GTX 650 acceptance is open.
- Scope. What blocked porting the renderer: native layouts and pipelines are freed after their
  last use (DECISIONS #72, #73), 16384 live bind groups (#74), empty bind groups on native, the
  window's size in `SurfaceCapabilities` and `Lost` for a destroyed window (#75). It closes open
  questions 1 and 2 of S9.
- API impact. Facade: one new field, `SurfaceCapabilities::current_size`, in a struct that is
  `#[non_exhaustive]`; no signature changes. What programs can notice is in the ledger, L-15 and
  L-33. Leaf: additions only (`release_set_layout`, `release_pipeline_layout`, `release_pipeline`,
  `MAX_OBJECTS`, `MAX_GROUPS`). semver-checks passes for both crates; the changes of behaviour are
  ones it cannot see. No new dependency.
- Unsafe: no count changed. One `match` destroys every kind of object in place of the block that
  destroyed groups. The facade keeps `forbid(unsafe_code)`.
- Not as asked: `current_size` is always `None` on wgpu. wgpu 30 does not pass the size on, and
  asking its hal needs `unsafe`, which the facade forbids. Such a program takes the size of its
  window library, which Wayland needs anyway.

#### Measurements

lavapipe (Mesa 25.2.8), 4 cores, release build, host time. No GPU evidence. The first two tables
are `crates/pragma_rhi_vk/tests/lifetime_cost.rs`, one run each with the limits raised for the
trial; "before" is `81a57d1` with the same test. Repeated runs of the group rows differed by up to
1.6 times.

Groups with a storage and a uniform buffer:

| Live groups | Memory each | Create | Bind in a stream | Release, before / after | Idle `poll`, before / after |
|---|---|---|---|---|---|
| 4096 | 5.3 KiB | 4.6 us | 43 ns | 6.1 us / 34 ns | 5.4 us / 96 ns |
| 8192 | 5.3 KiB | 5.8 us | 33 ns | 10.9 us / 31 ns | 10.9 us / 97 ns |
| 16384 | 5.3 KiB | 5.1 us | 35 ns | 29.7 us / 30 ns | 29.1 us / 89 ns |
| 32768 | 5.3 KiB | 5.4 us | 37 ns | 111 us / 76 ns | 101 us / 84 ns |

- Freeing a released group costs 3 to 6 us, mostly the driver's pool. A full table of 16384 is
  about 84 MiB of host memory here.
- 65536 groups end lavapipe with a segmentation fault: 59994 memory mappings were seen shortly
  before, and Linux allows a process 65530. Hence 16384 and not more.

Render pipelines of two small shaders:

| Live pipelines | Memory each | Create | Find an equal one, before / after |
|---|---|---|---|
| 256 | 209 KB | 0.46 ms | 2.6 us / 0.6 us |
| 1024 | 206 KB | 0.53 ms | 7.3 us / 1.1 us |
| 4096 | 203 KB | 0.48 ms | 109 us / 1.7 us |
| 8192 | 204 KB | 0.70 ms | 200 us / 2.0 us |

- The memory is nearly all the driver's, so 4096 variants are about 0.8 GB on lavapipe. A GPU driver
  will differ in both directions.

Draws and submissions, `tools/object_cost.py --base`, 3 alternating runs of 2 rounds, this branch
over `81a57d1`, median [lowest, highest]:

| Objects | Variant | Native submit | Native frame | wgpu submit |
|---|---|---|---|---|
| 1000 | change | 1.01 [0.98, 1.09] | 1.10 [1.00, 1.21] | 0.90 [0.67, 0.93] |
| 1000 | sorted | 1.00 [0.93, 1.00] | 1.10 [0.95, 1.24] | 0.96 [0.86, 1.40] |
| 1000 | update | 0.88 [0.80, 1.18] | 1.00 [0.86, 1.35] | 1.16 [1.07, 1.21] |
| 1000 | instanced | 1.08 [0.95, 1.11] | 1.04 [0.88, 1.06] | 0.97 [0.96, 1.08] |
| 10000 | change | 1.01 [0.94, 1.12] | 0.96 [0.95, 1.12] | 0.90 [0.72, 0.98] |
| 10000 | sorted | 0.93 [0.87, 1.11] | 1.03 [0.95, 1.15] | 0.87 [0.77, 1.02] |
| 10000 | update | 1.04 [0.87, 1.04] | 1.14 [0.95, 1.19] | 1.07 [1.01, 1.08] |
| 10000 | instanced | 0.89 [0.88, 0.99] | 1.04 [0.96, 1.14] | 1.01 [1.00, 1.08] |

- The wgpu path of a submission did not change, so its column is the noise of this machine: 0.87 to
  1.16. Native submission stays inside it. A change below about 10 % cannot be seen here. Frame time
  is mostly the software rasteriser.
- Null bench gate against `81a57d1`: 3 rounds, all 9 within the threshold, ratios 0.990 to 1.059.

#### Checks

In a container: Ubuntu 24.04, Rust 1.99.0, lavapipe, validation layer 1.3.275, Xvfb, Weston
headless.

- fmt, also of the fuzz workspace, which builds; clippy `-D warnings`, workspace, all targets and
  features; rustdoc `-D warnings`; cargo-deny; audit against the budget of the base;
  `rhi_sim --null`; `package_slang.py`: pass.
- Workspace tests, all features: 405 passed, 149 ignored. Libraries and tests of the facade with none, native, wgpu
  and both: 135, 160, 137, 163 passed. The native tree has no wgpu. MSRV 1.88, workspace, all
  targets, features and doctests: pass.
- `tests/lifetimes.rs`, the same programs on Null, wgpu and native: 8292 distinct compute pipelines
  on native, each with its own layout and set layout, and as many render pipelines (600 on the
  others); objects destroyed while the GPU uses them, with the result checked; recordings whose
  pipeline is gone; dropped compilations. Native alone: every table filled, a typed error, one
  destruction, and creation works again. The leaf's own tests add layouts that outlive their
  handles, equal objects with several handles, a lost device and full bind groups.
- `tests/empty_groups.rs`: an empty group between two used ones, in a compute and in a render
  pipeline, the same values on wgpu and native.
- `tests/window.rs`, 16 programs: pass on Xlib, Xcb and Wayland, on native and wgpu where the program
  applies to it. Native also under synchronization validation, clean.
- Native steps of `ci.yml` with synchronization validation, as they are and staged: every test
  passes. `check_validation.py`, run for each of the 27 logs by itself, is clean for all but
  `textures` and its staged run, which have the four reports in `native_compressed` known from
  `main`; six runs each of the staged suite on the base and here gave the same four.
- Miri on the leaf's library tests: every host test passes but one that was stopped after
  about 40 minutes, `the_leaf_takes_every_layout_within_the_limits`. Neither it nor the file it tests
  changed here.
- Mutation test of the admission (100000 modules, seed 1, with spirv-val of Ubuntu's package, not
  the pinned build of CI): pass. `rhi_golden --compare-vulkan`: pass. `--adapter lavapipe`:
  `textured` differs, with the same hash as on the base (Mesa version, #65).
- Windows: libraries, tests and examples of both crates pass `cargo check` for
  `x86_64-pc-windows-gnu`.

#### GTX 650 run — 2026-12-23

Windows 10, NVIDIA GeForce GTX 650, on `588b537`, before shared descriptor pools. This run asked for
them; the acceptance below is on the code that has them.

- Both crates, all features, hardware and window tests included: 553 passed, 0 failed, none
  ignored; the mutation sample and the window measurement were left out of that run. 21 test
  binaries under synchronization validation, `window` on native alone: every test passes and
  `check_validation.py` is clean. That covers `lifetimes`, `empty_groups`, the leaf's lifetime
  tests at the full limits, `(0, 0)` for a minimized window and `Lost` for a destroyed one.
- fmt, clippy `-D warnings` (workspace, all targets and features) and the audit pass.
- `tools/object_cost.py --base` against `81a57d1`, 3 alternating runs of 2 rounds: native submit
  0.97 to 1.02 of the base and frame 0.98 to 1.01 (medians over the 8 rows), the same spread as
  the unchanged wgpu path. Pictures are equal.
- `lifetime_cost`, one run, private memory of the process sampled from outside:

| Live | Groups: memory, create, bind | Render pipelines: memory, create, find an equal one |
|---|---|---|
| 1024 | 118 MB, 29 us, 98 ns | 50 MB, 16 us, 0.9 us |
| 4096 | 328 MB, 23 us, 103 ns | 59 MB, 15 us, 1.0 us |
| 8192 | 606 MB, 25 us, 109 ns | 72 MB, 15 us, 1.0 us |
| 16384 | 1164 MB, 33 us, 116 ns | |

- Pipelines cost about 3 KB each here. They differ only in depth bias, so the driver may share
  their code: this is no bound for pipelines of different shaders.
- **Descriptor pools.** A bind group costs about 68 KB of host memory on this driver, 13 times the
  lavapipe number that #74 rests on. The one-set pool is the cause. A probe with bare Vulkan made
  16384 sets of a storage and a uniform buffer, with a different number of sets in each pool:

| Sets per pool | Memory added | Create, per set |
|---|---|---|
| 1 | 1110 MB | 27.5 us |
| 16 | 83 MB | 1.4 us |
| 64 | 30 MB | 1.0 us |
| 256 | 17 MB | 0.9 us |

  `FREE_DESCRIPTOR_SET` changes neither number at 64 and 256.

#### Shared descriptor pools — after the GTX 650 run

The change the run asked for (DECISIONS #76): groups of one layout share pools of 4 to 128 sets. The
numbers and checks above are from before it. Everything here is lavapipe again; memory on the
NVIDIA driver is not measured with this code.

`lifetime_cost`, lowest and highest of 2 alternating runs with own pools (`ff5b73b`) and shared ones,
both with the new test. KB are 1000 bytes; the "5.3 KiB" in the first table above are KB too, so
a full table was 86 MB.

| | Memory each, own / shared | Create, own / shared | Free after release, own / shared |
|---|---|---|---|
| 1024 groups of one layout | 5.2 / 5.1 KB | 9.3 to 9.4 / 7.5 to 7.9 us | 3.4 to 6.8 / 0.4 to 0.6 us |
| 8192 groups of one layout | 5.3 / 5.2 KB | 6.8 to 7.1 / 5.2 to 6.8 us | 3.9 to 6.1 / 0.4 to 0.6 us |
| 16384 groups of one layout | 5.3 / 5.2 KB | 7.3 to 7.9 / 7.4 to 7.6 us | 2.7 to 5.5 / 0.1 to 0.4 us |
| 8192 layouts with one group each | 5.4 / 5.7 KB | 8.1 / 7.8 to 7.9 us | not measured alone |

- Binding, release and an idle poll are as before: 32 to 54 ns, 26 to 44 ns and 81 to 106 ns.
  Replacing a layout's only group took 5.7 to 9.3 us with own pools and 1.9 to 6.2 us now. A set
  layout itself takes 0.7 KB. The test reports no memory on Windows: asking needs `unsafe`.
- lavapipe keeps its memory by set, so sharing saves almost nothing here. A first version that
  allocated all sets of a block at once took 20 KB for the only group of a layout, hence sets
  are allocated when needed.
- The limit of 65530 memory mappings still holds on lavapipe: it maps memory for every set, not for
  every pool (about 31500 mappings of one kind near 32000 groups, 60845 in all shortly before the
  crash). With `MAX_GROUPS` raised to 65536 it crashes as before; 32768 works.
- `tools/object_cost.py --base` against `81a57d1`, 3 alternating runs of 2 rounds: medians of native
  submit 0.79 to 1.03 of the base and of native frame 0.86 to 1.08; of the unchanged wgpu path 0.79
  to 1.01 and 0.95 to 1.16. No cost above the noise.
- Tests of the leaf, all but the lost device seen failing on the old code or on a first version: a set is used again
  after its submission completed was polled and not before; 1000 groups in 13 pools; 500 layouts with
  one group each, and 32 spare pools once those are released; no pool made at the edge of a block;
  the table of 16384 filled, emptied to at most 32 pools and filled again; failed creates that
  cost no set and leave a bounded number of pools; a lost device that gives nothing back. The
  bookkeeping has host tests, one with 4000 random steps.
- Unsafe: 1 in the new `transfer/pools.rs`, still 9 in `transfer/dispatch.rs`.
- Checks run again on `f71d264`, all as in the list above: workspace tests 409 passed, 156 ignored;
  provider matrix 135, 160, 137, 163; MSRV and doctests; semver-checks of both crates; the native
  steps as they are and staged under synchronization validation, clean but for the same four reports
  of `native_compressed`; `window` on Xlib and Xcb; the wgpu steps; mutation test and parity;
  `rhi_golden --adapter lavapipe` differs in `textured` with the same hash as the base. Miri
  without the tests of admission, the registry and the layouts within the limits: pass. Bench gate
  9 of 9, 0.901 to 1.043. Wayland was not run again; no surface code changed.

#### Acceptance on the GTX 650 — 2026-12-23

Windows 10, on `2b35f5f`. S10 is accepted; this covers all of "Still needed on real hardware".

- 564 tests passed, 0 failed, none ignored, with the same two left out as above. The 21 test binaries
  under synchronization validation pass and `check_validation.py` is clean. fmt, clippy
  `-D warnings` and the audit pass.
- `lifetime_cost`, one run, private memory of the whole process, about 11 MB of it before the first
  object:

| Live | Groups of one layout: memory, create, free | before, own pools | Layouts with one group each: memory, create a group |
|---|---|---|---|
| 1024 | 51 MB, 2.7 us, 0.23 us | 118 MB, 29 us, 1.5 us | 105 MB, 30 us |
| 4096 | 57 MB, 1.5 us, 0.18 us | 328 MB, 23 us, 1.8 us | 327 MB, 29 us |
| 8192 | 64 MB, 1.7 us, 0.23 us | 606 MB, 25 us, 1.6 us | 622 MB, 28 us |
| 16384 | 78 MB, 1.9 us, 0.17 us | 1164 MB, 33 us, 1.6 us | |

- Many layouts with one group each still cost a pool each. The renderer has few layouts and many
  groups, so this is left as it is.
- `tools/object_cost.py --base` against `81a57d1`, 3 alternating runs of 2 rounds, medians over the 8
  rows: native submit 0.94 to 1.04 of the base, frame 0.995 to 1.05; the unchanged wgpu path 0.96 to
  1.00 and 0.98 to 1.00. The two frame ratios above 1.01 are at 1000 objects, with a spread up to 1.31 and
  no rise in submit or GPU time; the run before had 1.01 there.
- Presentation is as in S9: median frame 215 us in `Immediate` and 220 us in `Mailbox`, wgpu 350 and
  345 us.

#### Found on the way

- lavapipe on X11 reports a destroyed window as a surface it does not support, which Vulkan gives
  no way to ask about further. A surface therefore remembers which adapters could present to it.
- The example of a frame loop in the crate docs configured a resized surface with its old size
  again. On native that would have been `Outdated` for ever; it now takes `current_size`.

#### Gaps

- No GPU and no Windows. The minimized window's `(0, 0)` is asserted by a test only Win32 runs; it
  was compiled, not run.
- A surface that no adapter was asked about before its window went is still `Unsupported` where the
  driver says so.
- Destroying a shader module or pipeline layout walks the facade's pipeline cache, as before. With
  thousands of pipelines, a hot reload that destroys many modules pays that for each. Not measured.
- Memory of pipelines with real, different shaders is not known: the 8192 of the measurement on the
  GTX 650 differ only in depth bias. To be measured in the renderer port; until then pipelines have
  no budget of memory.
- After a peak of groups a pool stays until its last group is gone. Survivors that are spread over
  many pools keep all of them; how the renderer's groups behave is not measured.
- Vulkan errors other than "surface lost" for a destroyed window on other drivers are not known.
- Hosted CI has not run on this branch. The fuzz targets were built, not run.

#### Still needed on real hardware

1. `lifetimes` and `empty_groups` with `--include-ignored`, and the leaf's `lifetime` tests, with
   and without synchronization validation: 8192 live pipelines and 16384 descriptor pools on the
   NVIDIA driver, its memory included.
2. `lifetime_cost` in release: memory and time of a group and a pipeline there.
3. `window` on Win32: the size after a resize, `(0, 0)` while minimized, and `Lost` for a destroyed
   window on native and on wgpu.
4. `tools/object_cost.py --base` against `81a57d1`: a cost below the noise of this container.
5. After #76: `lifetime_cost` again, both `groups` and `layouts_with_one_group`, with the memory
   sampled from outside, and the leaf's `lifetime` and `pools` tests with and without
   synchronization validation. The probe suggests about 20 to 30 MB for 16384 groups of one layout.
   8192 layouts with one group each still need 8192 pools, so about 0.6 GB: decide whether that case
   matters.

#### Open questions

Answered by the coordinator after the GTX 650 run: 1, `None` is fine until V6; 2, 16384 are enough for
now; 3, no budget for now, see Gaps.

1. Is `None` on wgpu acceptable until V6, given that only `unsafe` code could ask?
2. Is 16384 bind groups enough for the renderer? More needs descriptor pools shared by several
   groups.
3. Should pipelines have a budget of memory besides their number? 8192 can be more than the GTX 650
   has room for, and the driver's `OutOfMemory` is the only guard.

### S11 renderer findings review — 2026-12-23

- Range `6398c77..HEAD` on `codex/rhi-s11-renderer-findings`, pushed, no PR. No checkbox is ticked
  here; that is the coordinator's, and GTX 650 acceptance is open.
- Scope: the six findings of the renderer's stage S8b (`docs/rhi-findings-s8b.md` there). Each was
  checked against the code first and is as described.

| Finding | Result |
|---|---|
| Pipelines compile on the calling thread | Fixed for render and compute pipelines (DECISIONS #77) |
| A pipeline that arrives after its module stays cached | Fixed on every provider (#78) |
| Cost of the guard on texel loads | The device's own check where there is one, else a clamp (#79); timestamps corrected (#80). GPU times are not measured yet |
| Pending readbacks | Small ones use their staging buffers again; the limit has a name (#81) |
| Null cannot lose its window | `Surface::simulate_window_loss` |
| No memory report and CPU times on native | Both reported |

- API impact. Facade: one new method, `Surface::simulate_window_loss`; no signature changes. What
  programs can notice is in the ledger, L-34 to L-36. Leaf: additions only. semver-checks passes for
  both crates; the changes of behaviour are ones it cannot see. No new dependency.
- Unsafe: `transfer/render.rs` 21, was 22; no other count changed. The facade keeps
  `forbid(unsafe_code)`.

#### Texel loads

What each guard promises is the table in `docs/architecture.md`, "Shader admission". In short: only
`robustImageAccess` is needed, which checks coordinates and layers; a mip level is checked by the
shader unless it is zero for certain, because Vulkan leaves a missing level undefined without
`robustImageAccess2`; writes outside an image are discarded by Vulkan itself; multisampled textures
are refused on native.

- All 258 texel loads of the renderer's compiled shaders become a bare fetch with `Device`: 252 in
  `pragma.mips`, 3 in `pragma.object_id_view`, 2 in `pragma.outline`, 1 in `pragma.output`.
- `guards::cost` on lavapipe, 256 by 256 pixels, 361 loads a pixel, median of 37 or more rounds.
  No GPU evidence:

| Variant | Loads, level zero | Loads, level from a buffer | 361 buffer reads |
|---|---|---|---|
| `Zero`, as before | 47.5 ms | 45.1 ms | 12.8 ms |
| `Clamp` | 35.5 ms | 33.1 ms | 12.8 ms |
| `Device` | 35.4 ms | 33.1 ms | 12.6 ms |
| wgpu | 33.7 ms | 32.5 ms | 12.0 ms |

- **The unexplained 0.5 ms** between `Clamp` and wgpu on the GTX 650. wgpu makes the same choice as
  `Device` now, so that difference should go if the driver has the extension. Not proved here.
- **Small passes** (0.021 against 0.007 ms). The first timestamp was taken at the top of the pipe,
  so it could be written while the pass before still ran; wgpu takes it at the bottom. Now native
  does too. This is the likely cause, not a proved one: lavapipe shows no difference, and the new
  leaf test passed before the change as well.
- What else differs from wgpu and was left alone: indices into buffers are always clamped, where
  wgpu trusts `robustBufferAccess2`; one global barrier with all stages comes before every command
  that moves data; image layouts change one barrier at a time; and these barriers are inside the
  measured pass, where wgpu has them outside. The scenes `buffer-reads`, `no-loads` and
  `small-after-long` of the benchmark show whether any of that matters.

#### Checks

In a container: Ubuntu 24.04, 4 cores, Rust 1.99.0, lavapipe (LLVM 20.1.2), validation layer, Xvfb.

- Each fix has a test that failed before it, with two exceptions: the timestamps, above, and the
  mip level. lavapipe itself reads zero at a missing level, so the rewrite of the level is proved by the
  instructions it writes and by the text of the specification, not by a wrong result on a driver.
- **Item 1 without timing.** `the_calling_thread_never_enters_the_driver_to_compile` holds the
  executor's pool and counts the driver's compilations: none until the pool is let go, 9 before
  the fix. 11 leaf tests cover release while a job waits, cancellation, equal and different jobs at
  once, the limit, loss during a job, a job that outlives its device, a device dropped among its
  jobs, and a new try after a failure. The argument for the concurrency is in #77; no loom, as there
  are no atomics of our own.
- Loads outside 2D, 2D array, cube, 3D and depth images, and writes, with every guard, against wgpu:
  `loads_outside_an_image_keep_the_promise_of_every_guard`. The validation layer found invalid
  SPIR-V there: naga's clamp mixes signs for unsigned coordinates. The admission corrects it.
- Mutation test of the admission, 100000 mutants with each of the three guards, seed 1, with the
  `spirv-val` of CI: 0 invalid. The fuzz targets build; `shaders` ran 61 s, 2056 runs, no
  finding.
- fmt, clippy `-D warnings`, rustdoc `-D warnings`, cargo-deny, audit, `rhi_sim --null`,
  `package_slang.py`: pass. Workspace tests with doctests: 419 passed, 175 ignored. Facade with none,
  native, wgpu and both: 138, 163, 140, 166 passed. The native tree has no wgpu. MSRV 1.88 with
  doctests: pass.
- Native steps of `ci.yml` under synchronization validation, as they are and staged: every test
  passes. `check_validation.py` is clean for all logs but `textures` and its staged run, which have
  the four reports in `native_compressed` known from `main` (S10).
- Surfaces on Xlib and Xcb, both providers: 16 passed. Wayland was not run.
- Miri on the leaf's host tests: 42 passed; the tests of admission, the registry and one of the
  limits were left out, as in S10.
- `rhi_golden --compare-vulkan`: no difference. `--adapter lavapipe`: `textured` differs, known from
  S10 (Mesa version, #65).
- Null bench gate against `6398c77`: 3 rounds, 9 of 9 within the threshold, ratios 0.937 to 1.186.
  The highest is `graph_8_tasks`, whose code did not change and whose own limit was 1.479.
- Windows: the libraries of both crates pass `cargo check` for `x86_64-pc-windows-gnu`. Tests and
  examples were not checked: a dependency of the benches needs a C compiler for Windows.
- **Renderer** at `72a13f1`, built against this branch with a cargo `[patch]`, on lavapipe:
  `pass_images` gives 86 pictures and the picks, equal on native and wgpu; `churn` 3 passed;
  `picking` and `scene` pass. `frame_budget` on native, this branch against `6398c77`, alternating:

| | `6398c77` | This branch |
|---|---|---|
| Prewarm of 96 pipelines, on the calling thread | 238 to 252 ms | 5.8 to 7.6 ms |
| The same, all pipelines ready after | 239 to 253 ms | 70 to 78 ms |
| Submit, median of a run, 6 runs | 3.30 to 4.59 ms | 3.16 to 3.90 ms |
| GPU passes, median of a run, 6 runs | 64.0 to 73.6 ms | 64.1 to 80.6 ms |

  Submit and GPU time do not differ beyond the noise. wgpu takes 2.4 to 2.5 ms for the same submit,
  so native is slower there with 2000 draws, before this stage as after it.

#### Gaps

- No GPU. Whether the GTX 650's driver has `robustImageAccess` is not known: the first line of the
  benchmark says so as `own=`. If it says `Clamp`, the loads cost what `Restrict` cost before, 8.61
  ms in `views_pick`.
- A load outside an image differs between devices, zero or a texel of the image, as on wgpu.
- Reading and rewriting SPIR-V stays in `create_shader_module`, on its caller, as on wgpu.
- A readback over 64 KiB still makes and frees a buffer. Each native resource still has an
  allocation of its own, so about 4095 live ones are the most.
- Native submits the 2000 draws of `frame_budget` in about 1.4 times the CPU time of wgpu on
  lavapipe. Not part of this stage, not looked into.
- Hosted CI has not run on this branch.

#### Still needed on real hardware

The first shows the guards, the buffer reads and the small pass, in about half a minute; the line
`own=` is the guard the driver gets.

```bash
cargo test --release -p pragma_rhi --all-features --lib guards::cost -- --ignored --nocapture --test-threads=1
```

The promises of every guard, compilation in the background and readbacks:

```bash
cargo test -p pragma_rhi --all-features --lib -- --ignored --nocapture --test-threads=1 --skip mutants
```

The leaf, with its jobs and timestamps:

```bash
cargo test -p pragma_rhi_vk -- --include-ignored --nocapture --test-threads=1
```

The facade's suites, once as they are and once under synchronization validation:

```bash
cargo test -p pragma_rhi --all-features --tests -- --include-ignored --nocapture --test-threads=1 --skip measure --skip mutants
```

Then the renderer with a `[patch]` to this branch: `views_pick --budget` on both providers (9.51 ms
before, 8.09 on wgpu) and `frame_budget`, whose prewarm took 200 ms on the calling thread.

#### Open questions

1. If the driver of the GTX 650 has no `robustImageAccess`, is the clamp enough, or should a shader
   that checks its coordinates itself be able to say so?
2. If `buffer-reads` is slower on native than on wgpu, should indices into buffers be left to
   `robustBufferAccess2` too? It needs another extension and a decision of its own.
3. Should the barriers of a pass be recorded before its first timestamp, as on wgpu? Their time
   would then belong to no pass.

### S11 acceptance on the GTX 650 — 2026-12-24

Windows 10, on `34f7117`; only a comment in the code and this record follow. S11 is accepted.

- Under synchronization validation 22 test binaries: 323 passed, no report. Without it the leaf's and
  the facade's suites pass too; four tests had failed there first, because the checkout lacked
  `target/slang`, and pass with it. `rhi_golden --compare-vulkan`: no difference. fmt, clippy and
  rustdoc pass.
- The driver has `robustImageAccess`: `own=Device`.
- `guards::cost`, 1024 by 1024 pixels, 361 loads a pixel, medians in ms:

| Scene | `Zero`, as before | `Clamp` | `Device` | wgpu |
|---|---:|---:|---:|---:|
| Loads, level zero | 62.2 | 29.3 | 29.3 | 29.9 |
| Loads, level from a buffer | 75.9 | 69.8 | 48.5 | 31.7 |
| 361 buffer reads | 50.1 | 50.1 | 50.1 | 50.5 |
| One load | 0.368 | 0.269 | 0.207 | 0.201 |

- The renderer (`main` plus its S8b) built with a `[patch]` to this branch: `pass_images` and picks equal
  to wgpu, 180 frame hashes of `views_pick` equal to those before, `churn` passes. Medians in ms:

| | Before | This branch | wgpu |
|---|---:|---:|---:|
| `views_pick`, GPU passes | 9.51 | 8.41 | 8.09 |
| `views_pick`, frame to frame | 9.64 | 8.54 | 8.34 |
| 96 pipelines, on the calling thread | 13.5 | 9.5 | 5.5 |
| 96 pipelines, all ready after | 14.4 | 10.6 | 27 |

- **Not explained by #80:** small passes still take about 0.007 ms more than through wgpu, 0.021
  against 0.007 ms for the smallest. The barriers inside the measured pass are the likely cause.
  The three outline passes take 3% more.
- **Left on the calling thread:** 9.5 ms for 96 pipelines. That the driver is not entered there is
  tested; where the time goes was not measured.

Answers to the questions above: 1. does not arise here, and the clamp is the accepted fallback. 2. No:
buffer reads cost the same on both providers. 3. Yes, as a later change with its own decision: it
makes pass times comparable. A level from a buffer costs half as much again as on wgpu; no shader of
the renderer does that, so it stays.

## V6 — Vulkan-only release

- [x] Decide legacy WGSL and SPIR-V input compatibility. Publish a migration
      guide for Windows and Linux. Remove DX12 API names, preserve remaining
      flag values and reserve the former bit. Reject DX12-only settings with
      guidance and migrate mixed Vulkan/DX12 settings to Vulkan.
      *DECISIONS #83 to #85, [the guide](migration-2.0.md#from-12-to-20), ledger
      L-37 to L-39.*
- [x] Establish Windows native Vulkan golden and presentation CI before
      removing WARP. Keep Linux lavapipe. Archive comparison evidence and
      retire wgpu, migration-only fixtures and unused dependencies.
      *DECISIONS #86; the job `lavapipe (windows-latest)` runs the suite `window`
      and the golden images, green in run 52369858072.*
- [ ] Check consumer graphs, documentation, examples and CI for residual
      wgpu and DX12 assumptions. Review intentional semver breaks. Verify
      package order, clean consumer builds and release artifacts. Record
      publication and tag evidence separately.

### V6 Vulkan-only release review — 2026-12-25

- Range `f282827..HEAD` on `codex/rhi-v6-vulkan-only`. The GTX 650 accepted it, see below. Publication
  is open, and so are the three checkboxes.
- DECISIONS #83 (native Vulkan alone, features, graph), #84 (opening an instance, the reserved bit),
  #85 (SPIR-V alone), #86 (CI on lavapipe on both systems). Superseded rows name them.
- One commit has the removal and the API change together: the provider, its types and its shader
  input are in the same files, and no state between them builds.

#### API impact

`cargo semver-checks` against `f282827`: a major version is needed, six checks fail as intended,
and nothing else. Removed: feature `wgpu`, `Provider::Wgpu`, `Backends::DX12`, `Backend::Dx12`,
`ShaderSource::Wgsl`, `SourceLocation`, `RhiError::Shader::location`, `RhiError::UntrustedShader`.
Changed: the default feature is `native`, `Instance::new` lists GPUs, `ShaderSource::default()` is
refused. Ledger L-37 to L-39. The leaf's API is unchanged, and so is its code but for three comments.
Unsafe budgets are unchanged; the five of `tests/golden_cost.rs` moved to `tests/frame_allocations.rs`.
The lock file has 158 packages, was 206.

#### What replaces each check that used wgpu

*Kept result*: committed, from the run at `f282827` in which wgpu and native agreed
([evidence](evidence/v6-wgpu.md)).

| Check at `f282827` | What it proved | Now |
|---|---|---|
| `rhi_golden` through wgpu on WARP and lavapipe | seven scenes, by hash | The same scenes and hashes through the native facade, on lavapipe on Linux and Windows. Nothing for WARP |
| `rhi_golden --compare-vulkan` | wgpu, the facade and the closed profile draw the same bytes | `--compare-closed`: the facade against the closed profile, a second implementation; suite `closed` |
| `admission`: `native_matches_wgpu` | a frame of renderer shaders, ids, outline | Kept result `renderer-frame.bin` in `native_draws_renderer_shaders`, next to the values it computes; ids exact and one step per channel on a software driver |
| `admission`: `wgpu_keeps_what_memory_holds`, `wgpu_reads_every_texture_kind` | the same tests on wgpu | Nothing: tested wgpu. `native_*` of both stay |
| `object_cost`, pictures | four ways to draw 200 objects, native against wgpu | Kept results `objects.bin` and `objects-instanced.bin`, within two steps on any adapter, and the variants against each other |
| `object_cost`, `compute_cost`, `guards::cost`, times next to wgpu | relative cost | Times of native; `tools/object_cost.py --base CHECKOUT` compares two commits. The last numbers against wgpu are in the S8 to S11 records |
| `golden_cost`, `tools/golden_cost.py` | frame cost of native and wgpu; no allocation in a warm frame on Null | `frame_allocations.rs`: `a_warm_frame_allocates_nothing`. The cost comparison and the test of its meter: nothing |
| `empty_groups`: `wgpu_takes_empty_groups` | groups without entries | Null as the oracle: `null_*` and `native_*` run one program |
| `render`: 12 tests on wgpu | passes, blend, stencil, indirect draws, strips, targets | The same functions on native, with colours computed in the test; what is refused is compared with Null |
| `providers`: `legacy_and_explicit_selection` | which provider opens | `new_opens_every_backend_of_the_mask`, `try_new_opens_exactly_one_provider`, `backend_bits_are_stable` |
| `window`: `pixels_are_those_of_an_offscreen_target_and_of_wgpu` | presented pixels | `pixels_are_the_computed_ones_and_those_of_an_offscreen_target` |
| `window`: the other tests on wgpu | the surface protocol | Nothing: tested wgpu. Native on each kind of window and Null (`the_protocol_is_that_of_the_null_backend`) stay |
| `limits`: `native_reads_the_device_as_wgpu_does` | limits read from Vulkan | Kept result: twelve values in `native_reads_the_device_as_expected`; objects made at and above each limit, as before |
| `headless`: `reference_transfer` | a transfer through wgpu | Nothing: tested wgpu. Null and native run the same program |
| `lifetimes`, `upload`: the tests on wgpu | wgpu frees objects, readbacks reuse their staging | Nothing: tested wgpu. Null and native stay |
| `timing`: `wgpu_measures_passes_and_reports_memory` | pass times | Nothing: tested wgpu. `native_measures_passes` stays |
| `timing`: two tests of failed mappings | a failed execution or readback frees the slot | wgpu's mapping is gone. The execution has a new test, `native_refused_execution_frees_the_slot`. A failed readback: nothing. Native reads its queries without a mapping, and a failure there was not tested before either |
| `guards`: loads outside an image, the row of wgpu | the promise of every guard | Analytic, as before: zero or a texel of the image, for each guard on native |
| `convert.rs`: `flags_map_bit_for_bit` | flags of wgpu | Nothing: tested wgpu |
| `shader.rs`, `pipeline.rs`: places in WGSL source | line and column of an error | Nothing: no source any more. `an_invalid_module_is_an_error`, `a_refused_module_leaves_nothing` |
| WGSL in the shaders of tests and doctests | convenience | The tests translate it with naga, a dev dependency; doctests and examples use committed Slang binaries, which `package_slang.py` rebuilds byte for byte |
| Fuzz targets, benches, `mutants`, `rhi_sim --null` | Null and the admission | Unchanged: never used wgpu |
| CI: WARP on Windows, "Reference headless transfers", the feature sets with wgpu | as above | The job `lavapipe` on both systems; the job `Null alone`; `[graph]` over both lock files |

#### Checks

In a container: Ubuntu 24.04, 4 cores, Rust 1.99.0, lavapipe 25.2.8 (LLVM 20.1.2), validation layer,
Xvfb. Hosted: the last run named below.

- The last run with wgpu at `f282827`: every native and wgpu suite passes; no difference in a picture.
- `tools/native_tests.py` under synchronization validation, with and without `--staged`: every suite
  passes. Locally `textures` has the reports of `native_compressed` known from S10, 8 lines with the
  same words before and after; the hosted Ubuntu has none.
- fmt, clippy `-D warnings` with all features and with none, rustdoc, audit, cargo-deny,
  `rhi_sim` on Null and lavapipe (the hashes of `f282827`), `package_slang.py`: pass. Workspace tests
  with doctests: 419 passed. Null alone: 306 passed.
- MSRV 1.88 with doctests, Miri on the leaf, four fuzz targets for 60 s, `spirv-val` of 100,000
  mutants with seed 1: pass on hosted runners. The nightly fuzz run lacked the target `shaders` and has it now.
- Null bench gate against `f282827`, 3 rounds: 9 of 9 within the threshold. The container's CPU
  changes between two speeds 1.7 apart, in the reference bench too, so single results mean little:
  one more run of `submission` with 2 rounds called `frame_draws` a regression at 1.68. Nine short runs of each commit in
  turn settle it: the fastest are 19.7 against 20.0 µs before for `frame_draws` and 19.9 against
  20.0 for `submit_draws`, and the slowest are 32 to 37 for both. The gate of the PR decides.
- **Packages.** `cargo package --workspace` builds both; the order is `pragma_rhi_vk`, then
  `pragma_rhi`, which `cargo publish --workspace --dry-run` follows. 108 files and 243 KiB, 141 files
  and 372 KiB. A small program built from the unpacked packages with the default features, with
  `default-features = false, features = ["native"]` and with none moves bytes on every adapter; without
  a driver it runs on Null and `try_adapters` says why. Published 1.x has no `pragma_rhi_vk`: the name
  is free on crates.io and its first version would be 2.0.0.
- **Renderer** at `a8bd2b7` in a scratch copy with this branch as its RHI. As it is, Cargo refuses it:
  `pragma_renderer_core` names the feature `wgpu`. With the three feature lines removed,
  `cargo check -p pragma_renderer` with the default features passes without a change of code. Its
  examples and tests needed four lines in `examples/support/adapter.rs` and `tests/support/gpu.rs`
  (L-40). Then: workspace tests 292 passed; `render_sim`, `ui_path`, `views_pick`, `custom_shader` and
  `shared_device` pass on Null; on lavapipe under synchronization validation the core's 39 tests, the
  six test files of the facade, `ui_path`, `views_pick`, its diagnostics, `pass_images`,
  `custom_shader` and `shared_device` pass without a report. Without the layer, the 20 tests of
  `samples`, the gallery and `frame_budget` (200 batches) run to the end on lavapipe. The gallery's
  pictures were not compared with those of the renderer's own pin.

#### Windows on a hosted runner

It works, and is a job. lavapipe 25.2.8 and the loader come from two pinned archives. All suites pass
there, a Win32 window and the golden images included, but for two window tests that wait for
something llvmpipe does not report. Ten runs in a row passed. Without `GALLIUM_OVERRIDE_CPU_CAPS=sse4.1` the driver
crashed in 61 of 80 runs of the golden scenes and through wgpu in none, so it was traced: the
driver returns memory aligned to 16 bytes and stores to it with an instruction that needs 32. The
native provider asks for nothing unusual, a depth image at offset zero of an allocation of its own.
Details and what was rejected: DECISIONS #86. There is no validation layer in that job.

#### Time of the workflow

| | `f282827` | This branch |
|---|---|---|
| Push, all jobs | 8.6 min | 5.0, 7.4 and 7.3 min; Miri is the longest, 279, 434 and 432 s for the same code |
| Longest wait for a GPU answer on Linux | 334 s (485 s in a PR), in one job with everything else | 145 to 171 s |
| Windows | 152 s with WARP | 193 to 230 s for the host checks, 239 to 281 s for lavapipe, side by side |
| Pull request | 12.5 min, set by the bench gate on Windows (456 to 615 s) | not measured, there is no PR. The gate is unchanged and still sets it; its base builds wgpu for the last time in this PR |

Hosted runs: 51670815561 (red, the crash above was found there), 51672492734 and 51675819795 (green,
the last at `7dcf3e6`); before: 51621522619 and, for a PR, 51614906911. After `7dcf3e6` came the
fix of the short `TEMP`, with a run of its own (below), and documents; the temporary trigger went. `tmp-windows.yml` and the commits that ran it
are in the history alone; they can be squashed.

#### Found on the way

- **Slang and a short `TEMP`.** On Windows the check of a compilation's imports (`slang.rs` of the
  leaf) failed with "missing import" when `TEMP` has an 8.3 name, such as
  `C:\Users\RUNNER~1\AppData\Local\Temp`: it looked for the long path in a list that has the short
  one. The hosted runners have such a `TEMP`, and a user's machine can. It affected
  `prepare_scan` and the Slang tile, not SPIR-V modules. Fixed in `9bd3772`: the compiler gets the
  resolved directory, and the check is as strict as before. A test compiles with a good, a missing
  and a foreign import, and on Windows once more with an 8.3 name in `TEMP`. The hosted run
  51677641718 has it, not skipped, and passes all 22 suites with the runner's own `TEMP`, which CI
  no longer replaces.
- Native never names a Vulkan object
  (`VK_EXT_debug_utils`), which wgpu did. The docs of `label` say so now.

#### Gaps

- No GPU. Windows windows that change size or disappear are checked by hand alone.
- Wayland was not run, as in S9 to S11.
- The committed pictures come from lavapipe. A GPU's frame of `native_draws_renderer_shaders` is
  checked by the values the test computes; the bytes that differ are only printed.
- A failed read of the timestamps on native has no test.
- An error in the facade that the closed profile shares would no longer be seen by a third party. The
  two share no code of the command stream, but the driver and the reviewed Slang binaries.
- The bench gate and semver-checks run in pull requests alone, so hosted runners have not run them here.

#### Open questions

1. **Who owns `pragma_rhi_vk` on crates.io?** The name is free. Proposal: publish it first, from the
   account that owns `pragma_rhi`, on the day of 2.0.0 and not before.
2. **When is 2.0.0 published?** Proposal: after the renderer's change (L-40) and the GTX 650, so that
   renderer, ui and engine can go from a revision to `2.0` at once; then audio.
3. **The short `TEMP`.** Closed: fixed in `9bd3772`, see "Found on the way".
4. **Labels.** Proposal: after 2.0.0, name objects through `VK_EXT_debug_utils` where the instance
   offers it. It adds `unsafe` and needs a decision; the API stays.
5. **Which checks are required?** `main` has no required checks in GitHub's settings. Proposal:
   require `lavapipe (ubuntu-latest)`, `ubuntu-latest`, `windows-latest`, `Null alone`, the audit and
   cargo-deny; make `lavapipe (windows-latest)` required after two quiet weeks.

#### Accepted on the GTX 650 — 2026-12-25

Windows 10, driver 475.14, at `5b311a0`, by the coordinator, who also read the change.

- `native_tests.py --no-validation --driver "" --jobs 1`: 22 of 22 suites pass in 253 s, the two
  window tests that lavapipe cannot serve included. The frame of the renderer's shaders has the
  committed ids; 1,045 bytes of colour differ, by one step at most, and
  so do the four ways to draw 200 objects. The facade and the closed profile draw the golden scenes with no differing byte.
- The seven suites below under synchronization validation: pass, without a report.
- The import test of the short `TEMP` passes; the one with an 8.3 name was skipped, because the
  volume of `TEMP` has none. The hosted run covers it.
- Without a driver `rhi_window` ends with an error and does not crash. The loader of this driver
  reads `VK_ICD_FILENAMES`, not `VK_DRIVER_FILES`. The text is `Vulkan error -3`, which does not
  tell a user that there is no driver. A clearer text is left for a later change.
- Open: a window resized, minimized and restored by hand, and the checks that run in a pull
  request alone.

#### The commands of that run

Windows 10, GTX 650, driver 475.14, in PowerShell, in a desktop session. The first three commands
fetch and build. The rest should take well under 15 minutes; the times are not measured on that
machine.

```powershell
git fetch origin codex/rhi-v6-vulkan-only; git switch codex/rhi-v6-vulkan-only; git pull --ff-only
```

```powershell
python tools/package_slang.py
```

```powershell
python tools/native_tests.py --no-validation --driver "" --only headless
```

Every suite, the window tests that lavapipe cannot serve included. Windows open and close; leave the
mouse and keyboard alone. The logs are in `target\native`.

```powershell
python tools/native_tests.py --no-validation --driver "" --jobs 1
```

What to read in the logs: the frame against the committed one, the limits, and the guard of texel loads.

```powershell
Select-String -Path target\native\*.log -Pattern "expected frame on", "expected variant=", "^read:", "own="
```

Once more under synchronization validation, if the Vulkan SDK's layer is installed:

```powershell
python tools/native_tests.py --driver "" --jobs 1 --only headless,compute,textures,render,admission,window,lifetimes
```

A window for ten seconds, to resize, minimize and restore by hand:

```powershell
cargo run -p pragma_rhi --example rhi_window -- 10
```

The error of a machine without a driver. It must name the cause and exit, not crash:

```powershell
$env:VK_DRIVER_FILES = "C:\none.json"; cargo run -p pragma_rhi --example rhi_window -- 1; Remove-Item Env:VK_DRIVER_FILES
```

### Arrays of cube maps review — 2026-12-28

- Range `99f00d2..HEAD` on `codex/rhi-cube-arrays`, pushed, no PR. The owner approved the capability
  on 2026-12-28; the V5 record above says why it was refused until then.
- Scope. Shaders may sample a `TextureCubeArray` (DECISIONS #87), for the renderer's reflection
  probes. Ledger: L-41 new.

#### API impact

- Facade, additive: `DeviceFeatures::CUBE_ARRAY_TEXTURES`, value 32. Leaf, additive:
  `Adapter::cube_arrays`. `cargo semver-checks` against `99f00d2` passes for both crates.
- One change of behaviour that semver-checks cannot see: a view of dimension `CubeArray`, and on Null
  a shader with such a texture, needs the feature to be requested and is `UnsupportedFeatures`
  without it (L-41). Before, the view was created without asking, but on native no shader could read it.
- Unsafe budgets and sites are unchanged. No new dependency.

#### Accepted and refused

| | |
|---|---|
| Accepted, values compared on a driver | explicit level, between two levels, implicit level, gradient, gather, comparison with a depth texture (level zero in compute, implicit level in a fragment), size of a side and number of levels |
| Accepted, checked as SPIR-V only | a level bias; any of it in a vertex stage follows the same rules and has no test |
| Refused | storage arrays of cubes, multisampled ones, arrays of 3D textures, 1D textures |
| Refused by naga, on native and on Null | the number of cubes from `GetDimensions`. naga's front end reads the size of every array as two numbers, 2D arrays included. Nothing works around it: the program passes the number |

#### Tests

- `tests/cube_arrays.rs`, one program for Null and native, suite `cube-arrays` of
  `tools/native_tests.py`. Three cubes, each side of each cube at each of three levels in a colour of
  its own; read by direction, cube and level in a compute and in a fragment stage, through the whole
  array and through a view that starts at the second cube; a quarter of a texel from four edges of a
  side and on them, where two sides mix 3 to 1 and 1 to 1; a cube outside the view. 18 depths against
  a reference just below and just above each.
- The test is sensitive: with the implicit level replaced by zero, or the cube by a constant, in the
  rewrite, it fails.
- Without the feature: both providers refuse every such module and the view, with the name of the
  feature, and go on working. In the leaf an adapter that is told it has no `imageCubeArray` refuses
  the pipeline and the view before the driver.
- Leaf: each refusal on a module built by hand. Three of the new shaders are seeds of the mutants.
- `refused/cube_array` is now `refused/storage_cube_array`.

#### Checks

In a container: Ubuntu 24.04, 4 cores, Rust 1.99.0, lavapipe (Mesa 25.2.8), validation layer
1.3.275, Xvfb. Hosted: run 52219401964 at `1c81a95`, green, which has all code of this branch; after
it came documents and the removal of the temporary trigger.

- fmt with the fuzz workspace, clippy `-D warnings` on all targets and features, audit against the
  `layers.toml` of `99f00d2`, `package_slang.py` with every test shader reproduced: pass. Workspace
  tests with doctests: 425 passed.
- `tools/native_tests.py` under synchronization validation: 22 of 23 suites pass here, and 7 of 8 with
  `--staged`. `textures` has the reports known from S10 (`SYNC-HAZARD-WRITE-AFTER-WRITE` in a copy);
  the same suite at `99f00d2` gives the same ones in this container. The hosted Ubuntu runs all 23
  and all 8 without a report. `cube-arrays` has none anywhere.
- Hosted only: lavapipe on Windows (23 suites, no layer), MSRV 1.88 with doctests, Miri, cargo-deny,
  Null alone, four fuzz targets for 60 s, `spirv-val` over 100,000 mutants: 0 invalid.
- Bench gate against `99f00d2`, three rounds here: no regression in nine measurements; head to base
  0.98 to 1.01 when normalized.

#### Gaps

- No device without `imageCubeArray` was at hand: its absence is simulated, by not asking for the
  feature in the facade and by a changed adapter in the leaf.
- Gradients, gather and the sizes are read in compute alone, and the comparison with a texture of one
  level.
- The corner of a cube, where three sides meet, anisotropic filtering and compressed formats are not
  tested with arrays of cubes.
- A cube index with a fraction is cut off, not rounded, as for 2D arrays: naga makes an integer of it.
- The bench gate and semver-checks run on hosted runners in pull requests alone.

#### Acceptance on the GTX 650 — 2026-12-28

`f083810` on Windows 10, NVIDIA GeForce GTX 650, driver 475.14, after a review of the code by the
coordinator. The commit after it only removes the temporary trigger.

- All 23 suites of `tools/native_tests.py` pass without the layer.
- `leaf`, `textures`, `render`, `admission` and `cube-arrays` pass under synchronization validation,
  without a report.
- `cube-arrays` ran its nine tests on the card: it filters across the edges of a cube and takes the
  level from the derivatives as the tests expect, which lavapipe alone had shown before.

#### Commands for the GTX 650

Windows 10, PowerShell. The first two fetch and prepare.

```powershell
git fetch origin codex/rhi-cube-arrays; git switch codex/rhi-cube-arrays; git pull --ff-only
```

```powershell
python tools/package_slang.py
```

The new suite and the ones next to it:

```powershell
python tools/native_tests.py --no-validation --driver "" --jobs 1 --only cube-arrays,admission,textures,render,leaf
```

The same under synchronization validation, if the Vulkan SDK's layer is installed:

```powershell
python tools/native_tests.py --driver "" --jobs 1 --only cube-arrays,admission,textures,render
```

What to read: the name of the card, and that the nine tests ran.

```powershell
Select-String -Path target\native\cube-arrays.log -Pattern "Native:", "^test ", "row "
```

Every suite, with windows that open and close:

```powershell
python tools/native_tests.py --no-validation --driver "" --jobs 1
```

### Gaps found by the renderer: plan — 2026-12-28

Branch `codex/rhi-renderer-gaps` from `4a9f477`. Each gap was looked up in the code first; all twelve
are there. The plan is additive throughout: every public name below is new, and what changes in
behaviour turns an error into a success. Where a new field in a plain descriptor would have been the
obvious form (item 7), it is a separate argument instead, because a program that writes all fields of
the struct would stop compiling.

| # | Where the gap is | Public API | Native |
|---|---|---|---|
| 1 | only `Device::memory_report`, what this device allocated itself | `Adapter::memory() -> AdapterMemory`, `Device::memory_budget() -> Result<MemoryBudget, _>` with `available()` | `VK_EXT_memory_budget` for the heap textures are in; without it an estimate that says so |
| 2 | `create_shader_module` screens, parses, rewrites and writes on the caller | `Device::{compile,poll,wait}_shader_module`, `PendingShaderModule` | nothing: admission needs no device |
| 3 | nothing orders the loader's calls of two instances | none | one lock of the process around the calls in which the loader changes or walks its lists of drivers |
| 4 | twelve colour formats; of the one and two channel ones of WebGPU's core table fourteen are missing | 14 `TextureFormat` variants, `Rg16Float` among them | the same in `TexelFormat` |
| 5 | the facade's rules are fixed, and the device is asked only when a texture is made | `Device::format_capabilities(format) -> FormatCapabilities` | format features and image format properties |
| 6 | `submit.rs` and `check_region` refuse every depth format | `copy_texture_to_texture` takes depth formats, any region | both aspects in one region |
| 7 | the rasterizer state has no clamp | `DeviceFeatures::DEPTH_CLAMP`, `RenderPipelineOptions`, `create_render_pipeline_with`, `compile_render_pipeline_with` | `depthClamp` |
| 8 | `depth_ops` is required, and an attachment excludes every other use | `depth_ops: None` and `stencil_ops: None` read only | layout `DEPTH_STENCIL_READ_ONLY_OPTIMAL` |
| 9 | bindings: refused by the native conversion; shaders: rule `multisampled-texture` in the admission | none new: `BindingType::Texture { multisampled: true }` starts to work | view kind and samples checked at the binding; the index of the sample guarded like a coordinate |
| 10 | naga reads and writes `DepthLess` and `DepthGreater`, but its validator wants the capability `EARLY_DEPTH_TEST`, which both our validators leave out | none | the capability; refused where the shader writes no depth |
| 11 | naga reads and writes `UnpackHalf2x16`, but its validator wants `SHADER_FLOAT16_IN_FLOAT32`; `f16tof32` of Slang is another matter, it makes 16-bit types | none | the capability |
| 12 | naga's reader takes the three numbers of an array's size for two; its own representation has the number of layers | none | the read of the third number becomes the query for the layers, before validation |

So 10 to 12 are not limits of naga that only naga can close. What stays outside: the 16-bit types
behind `f16tof32` (a program calls `unpackHalf2x16ToFloat`), and the size of an array of *storage*
textures, for which naga's writer makes invalid SPIR-V.

To let a test do without something: `Adapter::without_features(features)`, on every backend, hides
features that the adapter has. `NullConfig` stays as it is.

Order: 1, 2, 3, then 4 to 12, one commit or more each; the audit of this file's open boxes last.

### Gaps found by the renderer: review — 2026-12-28

- Range `4a9f477..HEAD` on `codex/rhi-renderer-gaps`, pushed, no PR. Plan above.
- All twelve gaps are closed; none was declined. Decisions #88 to #99, ledger L-42.

#### API impact

- Additive in both crates; `cargo semver-checks` against `4a9f477` and against `99f00d2` (`main`)
  passes. The new names are in the CHANGELOG.
- Three errors became successes, which semver-checks cannot see: L-42.
- Different from the plan: `Device::format_capabilities` returns a `Result`, because the driver can
  fail and a device can be lost.
- Unsafe: one new site, `transfer/memory.rs` (#88); one of `render.rs` is gone (#91). No new
  dependency. Vulkan extensions used where the driver has them: `VK_EXT_memory_budget`,
  `VK_EXT_load_store_op_none` or its `KHR` form.

#### What was built, how it is tested, and what lavapipe cannot prove

| # | Closed by | Tests | Not proven here |
|---|---|---|---|
| 1 | `Adapter::memory`, `Device::memory_budget` | `capabilities`; host tests of the choice of the heap and of the estimate | that the numbers move with other programs on Windows, and that the old driver has the extension. lavapipe has one heap, the memory of the machine |
| 2 | `compile_shader_module`, `poll_`, `wait_` | `pipeline`, `device_loss`, `background`: valid and refused modules, loss, a foreign device, a dropped request | that no frame of the renderer waits for it |
| 3 | a lock of the process around the loader (#89) | `steps_that_enter_the_loader_wait_for_each_other`, `instances_of_several_threads` (leaf) | **that this was the cause.** The crash was not provoked, with the lock or without it. Loader 1.3.275 here, 1.4.328 on hosted Windows, 1.4.341 where it crashed |
| 4 | 14 formats | `capabilities`: each is created, written, read, drawn and cleared | nothing special |
| 5 | `Device::format_capabilities` | `capabilities`: the answer against what the device then does, usage by usage | a format that a GPU supports in part; lavapipe has nearly everything |
| 6 | depth in `copy_texture_to_texture` | `depth`: a part, another layer, another mip, both aspects read back through a shader; refusals | compressed depth of a GPU. `Depth24PlusStencil8` is `D32S8` here |
| 7 | `DeviceFeatures::DEPTH_CLAMP`, `RenderPipelineOptions` | `depth`: before the near and behind the far plane, a viewport with a depth range of its own, without the feature on both providers | the old driver |
| 8 | `RenderPassDepthStencilAttachment::read_only` | `depth`: test and read of the same texels, depth and stencil, twice in a row, then a pass that writes; refusals | drivers without the extension, see Gaps; any gain on a tiled GPU |
| 9 | `Texture2DMS` in shaders | `reads`: four samples with a color and a depth each, a sample and a texel that do not exist, a resolve in a fragment stage; the leaf's three guards | `robustImageAccess` of a GPU with samples. The test accepts zero or a real sample |
| 10 | `SV_DepthLessEqual`, `SV_DepthGreaterEqual` | `reads`: the written depth decides against the one of the triangle, and is stored; `depth-mode` refusals | any gain in speed |
| 11 | `UnpackHalf2x16`, `PackHalf2x16` | `reads`: 262 words against the definition of a half | halves below the smallest normal one on a GPU; the test accepts zero for them |
| 12 | `GetDimensions` with layers and cubes | `reads`, `cube-arrays`: the view's layers and not the texture's, at two levels | nothing special |

Null runs every one of these programs and gives the same errors. It executes no shader, so only the
native device compares pictures and numbers. `Adapter::without_features` takes features away on
either provider.

#### Where items 9 to 12 came from

None is a limit that only naga can lift. 9 was a rule of our own admission. 10 and 11 were
capabilities of naga's validator that our two validators left out. 12 is a defect of naga's reader,
and its own representation has what is needed: the facade writes the right query in, before the
module is validated. A module that uses it cannot have been valid before, so no other one changes.
naga is neither patched nor forked.

#### Found on the way

- **`UnpackHalf2x16` crashes lavapipe on a processor without F16C**, and the setting of our Windows
  job hid F16C. The job now uses `LP_NATIVE_VECTOR_WIDTH=128` (#99). **A consumer whose CI copied
  `GALLIUM_OVERRIDE_CPU_CAPS=sse4.1` from here changes it before its shaders unpack halves.**
  A crash of that kind ends the process: exit code 3221225477 on Windows, `SIGSEGV` on Linux.

#### Checks

- In the author's container (Linux, no GPU): fmt; clippy without warnings for the workspace with all
  targets and features, and for Null alone; tests of the workspace (456) and doctests (203); Null
  alone; Rust 1.88 with all targets and doctests; rustdoc without warnings; `cargo semver-checks`;
  the audit against the `layers.toml` of `4a9f477`; `package_slang.py`, which builds every shader anew.
- `native_tests.py --jobs 1` on lavapipe (Mesa 25.2.8) under synchronization validation, and once more
  with `--staged`: all suites silent except `textures`, where the older layer of this container,
  1.3.275, reports `WRITE_AFTER_WRITE` for `vkCmdCopyBufferToImage`. It does so at `4a9f477`, too, and
  the layer 1.4.341 of the hosted job does not.
- Suite `depth` with `VK_EXT_load_store_op_none` hidden: right pictures, and the reports under Gaps.
- Golden images: no difference, and `golden.txt` is unchanged.
- Shader mutants: 400,000 with five new seeds, no invalid module from an accepted one.
- Bench gate against `4a9f477`, three rounds: every measurement in its limit; 0.99 to 1.03 where
  three rounds were run. On hosted runners it runs in a pull request alone.
- Hosted CI: green on the last code, `855915d` (run 52376722023); what follows it changes documents
  and removes the trigger for this branch. Before that, `lavapipe (windows-latest)` failed for `f81119d` and `ae5a25a`, see
  "Found on the way". With the new setting `rhi_golden` ran 80 times there, and none failed.
- Time of hosted jobs, before (`1c81a95`) and with this work: `lavapipe` on Linux 244 and 154 to 253 s,
  on Windows 240 and 215 to 323 s, the last with the eighty runs in it. The longest is Miri: 337 s
  before, then 381, 506 and 547 s. The work adds 15% to it, about 45 s: eight tests more, and five
  cases of multisampled textures. The rest is the runner: in the last two runs the tests that this
  work did not touch took 1.3 to 1.5 times as long as before. The five cases are a test of their
  own now, so that Miri runs them beside the others.

#### Gaps

- No GPU in this review. Everything on the GTX 650 is left to the commands below.
- **A read-only depth attachment without `VK_EXT_load_store_op_none`.** Vulkan counts the store at the
  end of the pass as a write. A fragment that reads the texel of its own pixel is safe by the
  specification; a read of other texels has no guarantee, though the values stored are the ones that
  were there. The validation layer reports both as `SYNC-HAZARD-WRITE-AFTER-READ`, for
  `vkCmdEndRenderPass` and `VK_ATTACHMENT_STORE_OP_STORE`. With the extension hidden, the pictures
  here stay right and this is the only report. Driver 475.14 is old enough that it may lack it.
  *(Answered in the next review: the driver lacks it, and what is reported depends on the layer.)*
- The budget is asked for one heap, the largest of the device. A card with several is not described
  in full.
- The limit of 512 MiB for a device stays: a shadow map of 256 MB is half of it (table below, 7).
  *(Replaced by #100.)*
- The lock around the loader does not reach another library that uses Vulkan in the same process,
  such as a window library.
- `SV_SampleIndex`, arrays of multisampled textures, `f16tof32` and the layers of a storage texture
  stay refused.
- The bench gate and semver-checks run on hosted runners in pull requests alone.

#### Open questions

1. **A read of other texels on a driver without the extension** (item 8): is the guarantee for the own
   texel enough? The careful way taken: it works, and the limit is documented. The other way is an
   optional feature that such a device does not offer, which would take soft particles from it, too.
   *(Answered: keep it, and let a program ask: #102.)*
2. **512 MiB for a device.** Should the limit follow the heap now that a program can ask? Not changed,
   because it was not among the twelve. *(Answered: yes, #100.)*
3. **The crash of the loader.** If it is seen again with this version, the lock was not the cure.
   A dump of all threads would then tell more than another guess.

#### Commands for the GTX 650

Windows 10, PowerShell, in a desktop session. Not run on Windows by the author. The first two fetch
and prepare.

```powershell
git fetch origin codex/rhi-renderer-gaps; git switch codex/rhi-renderer-gaps; git pull --ff-only
```

```powershell
python tools/package_slang.py
```

The memory, the budget and the table of formats. Run it twice, the second time with a game or a video
in full screen: `budget` should fall.

```powershell
cargo test -p pragma_rhi --test capabilities -- --ignored --nocapture --test-threads=1
```

The new suites and the ones next to them:

```powershell
python tools/native_tests.py --no-validation --driver "" --jobs 1 --only capabilities,depth,reads,cube-arrays,background,admission,textures,render,leaf
```

Whether the driver has the two extensions, if the Vulkan SDK is installed:

```powershell
vulkaninfo | Select-String "VK_EXT_memory_budget", "load_store_op_none", "robustImageAccess ", "depthClamp "
```

The same suites under synchronization validation, if the SDK's layer is installed. Without
`load_store_op_none` the suite `depth` is expected to fail with the report named under Gaps, and with
no other; the rest must be silent.

```powershell
python tools/native_tests.py --driver "" --jobs 1 --only capabilities,reads,cube-arrays,admission,textures,render,depth
```

```powershell
Select-String -Path target\native\depth.log -Pattern "SYNC-HAZARD", "VUID", "^test "
```

Threads that make and drop instances at once, fifty times. Every run must end with `ok`.

```powershell
1..50 | ForEach-Object { cargo test -q -p pragma_rhi_vk --lib -- --ignored instances_of_several_threads; if ($LASTEXITCODE) { "failed in run $_"; break } }
```

Every suite, with windows that open and close:

```powershell
python tools/native_tests.py --no-validation --driver "" --jobs 1
```

### Memory that follows the card: plan and review — 2026-12-28

- Range `aefacfb..HEAD` on `codex/rhi-renderer-gaps`, pushed, no PR. Asked for after the acceptance on
  the GTX 650: rows 7 (first half), 17, 21 and the part of 13 that is Null's, and a question about
  read-only depth. Decisions #100 to #103, ledger L-43.
- Plan, as built: an account for each heap in the leaf; `Adapter::with_memory_limit` beside
  `without_features`, because a field of `DeviceDescriptor` would break programs; a field in
  `OutOfMemory`, whose fields may grow; a feature for the question about depth, so that a program can
  also require it and a test can take it away.

#### API impact

Additive: `Adapter::with_memory_limit`, `MemoryBudget::{host_limit, host_allocated}`,
`OutOfMemory { limit }`, `DeviceFeatures::READ_ONLY_DEPTH_ANY_TEXEL`; in the leaf
`Error::MemoryLimit`, `Adapter::{with_memory_limit, read_only_depth_is_unwritten,
without_store_none}`. What behaves differently is in L-43. No new unsafe, no new dependency.

#### What was built, how it is tested, and what lavapipe cannot prove

| Item | Tests | Not proven here |
|---|---|---|
| limit by heap | leaf: heaps of the GTX 650, of a card with 8 GiB and a window, of a GPU without memory of its own, and broken tables; accounts apart; `a_limit_is_met_before_the_driver_and_frees_what_is_released` | lavapipe has one heap, so host and device memory were apart in the leaf's tests of the tables only. `a_program_sets_a_lower_limit_native` checks it on a card |
| lower limit, error with the limit | `capabilities`: `a_program_sets_a_lower_limit_*`, Null and native | a refusal of a real driver (`limit: None`) |
| memory of destroyed resources | the same test: under a limit that holds one of two textures, the next one follows as soon as the last use is over, on Null with two submissions in flight and on native; the model of `handles` | nothing special |
| buffers above 256 MiB | `capabilities`: one of 320 MiB, written and read at its end and bound | a driver that allows less, or refuses |
| no driver | the texts; the code -3 | the old loader without a driver: remove the driver's entry, or `VK_DRIVER_FILES` at a missing file |
| Null refuses `loop-exit` and odd ranges | `admission`, unit tests of `binding` | nothing special |
| `READ_ONLY_DEPTH_ANY_TEXEL` | `depth`: `missing_features_*`; suite `depth-stored` runs the pictures as on a driver without the operation | a driver that really lacks it |

What a frame pays: nothing. The accounts are two additions where a resource is made or freed; the
second try and its poll happen only after a failure. At first it did cost 20 ns for each buffer,
which the bench gate let pass as noise: the calls were no longer inlined. That is repaired, and the
error of a stale handle is no longer built where it is not returned.

#### Checks

- fmt, clippy, tests of the workspace (463) with all features, Null alone, doctests, rustdoc, Rust
  1.88, the audit against the `layers.toml` of `aefacfb`, `cargo semver-checks` for both crates against
  `aefacfb`, `4a9f477` and `99f00d2`.
- `native_tests.py` on lavapipe under synchronization validation: silent but for `textures`, as before,
  and `depth-stored`, both with the layer 1.3.275 of this container alone (see Gaps). `--staged` was run
  before the last two commits of code, with the same result.
- Bench gate against `aefacfb`, three rounds: all within the limits, `head/base` 0.83 to 1.05; a
  buffer made and freed 37.6 against 40.6 ns, a texture with its view 112 against 126 ns.
- Hosted CI: green on the last code, `5b3207e` (run 52388553095); what follows it changes this
  document and removes the trigger for this branch. The longest job is still Miri, 316 s.

#### Gaps

- **Read-only depth, what the layers say.** With the operation `NONE` missing, layer 1.3.275 reports
  `SYNC-HAZARD-WRITE-AFTER-READ` for `vkCmdEndRenderPass` and `VK_ATTACHMENT_STORE_OP_STORE` (lavapipe
  with the extension hidden, this container). Layer 1.4.341 is silent for the same suite,
  `depth-stored`, on the hosted runner, and so is 1.4.370 on the GTX 650, whose driver 475.14 lacks the
  extension. So the layers differ, not the devices. The runner stays strict. A silent layer is
  no guarantee; the specification gives one for the fragment's own texel only.
- **The layer 1.3.275 crashes with threads.** `instances_of_several_threads` died three times here
  with `SIGSEGV` under the validation layer, twice of them in 247 runs of a loop. The dump shows the layer's own code
  below `vkDestroyDescriptorPool`, on a device that one thread alone uses, while two other threads
  destroyed or used devices of theirs. Without the layer 44 runs passed. It is not the crash of
  #89, which was in the loader, and nothing was changed for it.
- The limit does not see other programs or other devices of this process: two devices may take seven
  eighths each. `memory_budget` counts both.
- The reserve is a choice and not a measurement. If the GTX 650 stalls below the limit, the budget
  was lower, which `available()` had said.
- `limit: Some` is about buffers and textures. Pipelines, command memory, swapchains and staging
  have no account.

#### Shared blocks for small resources: what to measure first

Not ordered, not built. Each resource has an allocation of its own, and it pays to change that if one
of these is true on the GTX 650:

1. the renderer comes near 4096 allocations: `device.memory_report()`, field `allocations`, in its
   largest scene at `Ultra`;
2. rounding wastes a part of the card that matters: the lines `small:` below, bytes allocated against
   bytes asked for, times the number of resources of that size in the renderer;
3. making one costs enough to be seen while a level loads or streams: the time in the same lines, times
   the resources made in a frame.

```powershell
cargo test --release -p pragma_rhi --test capabilities -- --ignored --nocapture the_cost_of_small_resources
```

A proposal for the threshold: more than 2000 allocations, more than 5% of the card lost, or more than
1 ms in a frame. On lavapipe a resource takes 0.02 to 0.07 ms and no rounding worth a word.

#### Commands for the GTX 650

```powershell
git fetch origin codex/rhi-renderer-gaps; git switch codex/rhi-renderer-gaps; git pull --ff-only
```

The limit (861 MiB expected, 4.5 GiB for the host), a buffer of 320 MiB if there is room, and the lower
limit. The second run with other programs open.

```powershell
cargo test -p pragma_rhi --test capabilities -- --ignored --nocapture --test-threads=1
```

```powershell
python tools/native_tests.py --no-validation --driver "" --jobs 1
```

```powershell
python tools/native_tests.py --driver "" --jobs 1 --only capabilities,depth,depth-stored,reads,limits,render,textures
```

The text without a driver. The variable must not be set in an elevated shell, where the loader ignores it.

```powershell
$env:VK_DRIVER_FILES="C:\missing.json"; $env:VK_ICD_FILENAMES="C:\missing.json"; cargo test -p pragma_rhi --test providers -- --nocapture native_never_falls_back; Remove-Item Env:VK_DRIVER_FILES, Env:VK_ICD_FILENAMES
```

#### Accepted on the GTX 650, 2026-12-29

Windows 10, driver 475.14 (Vulkan 1.2.175), validation layer 1.4.370. This covers the twelve gaps and
the memory limit.

- `aefacfb`: all 26 suites; seven of them (`capabilities`, `depth`, `reads`, `cube-arrays`,
  `admission`, `textures`, `render`) under synchronization validation without a report; fifty runs of
  `instances_of_several_threads`, all `ok`. The crash of the loader was not provoked here either.
- `5b3207e`: all 27 suites, and all 27 again under synchronization validation without a report,
  `depth-stored` included. At `2f124fb` one test of the leaf had failed on the card: it looked for a
  mapped buffer on the account of the device. The test was wrong and is repaired.
- Memory: heap 984 MiB, limit 861 MiB, host limit 4600 MiB, budget 836 MiB as the driver measures it,
  835 MiB available; 16 MiB more are seen as 16 MiB; a buffer of 320 MiB works; a question costs 4.5 us.
- Without a driver (`VK_DRIVER_FILES` and `VK_ICD_FILENAMES` at a missing file): "the Native provider
  found no GPU to use: no Vulkan driver is installed, or no device has Vulkan 1.2, ...".
- The driver has `VK_EXT_memory_budget` and `depthClamp`, and lacks `load_store_op_none`.

| Small resource (release) | Allocated | Asked for | Made in |
|---|---|---|---|
| buffer of 256 B | 256 B | 256 B | 0.156 ms |
| buffer of 64 KiB | 64 KiB | 64 KiB | 0.150 ms |
| texture 4x4 | 512 B | 64 B | 0.013 ms |
| texture 256x256 | 256 KiB | 256 KiB | 0.034 ms |

Rounding loses nothing worth a word. Seven new buffers in a frame cost 1 ms, so a consumer keeps its
buffers; whether the renderer makes that many while it streams, and its number of allocations at
`Ultra`, is measured when it uses this version. Shared blocks wait for that.

Not tried on the card: the budget with a game in full screen beside it, a refusal of the driver itself
(`limit: None`), and whether frames stall between `available()` and the limit.

### Speed: review — 2026-12-29

- Range `f9954b7..HEAD` on `claude/inspiring-mccarthy-k9z8i0`, pushed, no PR. The owner's order: as fast as possible with equal
  pictures and equal safety. Decisions #104 to #107, #108 as a rejected one, and #89 amended. Search, times and what was dropped are in
  [speed.md](speed.md).

#### API impact

Additive, in the leaf alone: `BufferGuard`, `Guards`, `AdmittedModule::with_guards`, `Adapter::{buffer_guard, guards}`,
`Device::guards`. `cargo semver-checks` against `f9954b7` finds no break. No new unsafe, no new dependency.
What behaves differently: a read outside a read-only buffer gives zero or a value of the bound range (#106), and comparisons with a NaN are
right (#107).

#### What was built, how it is tested, and what lavapipe cannot prove

| Item | Tests | Not proven here |
|---|---|---|
| #105 loops that provably end are not counted | for each condition of the proof a loop that breaks it; each condition taken out fails a test | nothing: measured on the GTX 650 |
| #106 the device checks indices into read-only buffers | `no_guard_reads_another_range_of_a_buffer`, a refusal where the device does not check | nothing: ran and measured on the GTX 650 |
| #107 comparisons with a NaN | `native_compares_with_a_nan`, all twelve, exchanged by an optimizer or not | what each driver does with a NaN it makes itself |
| hash of passes | the suites that draw | |

#### Checks

- fmt, clippy, 469 tests of the workspace with `spirv-val` on every module they admit, Null alone, doctests, rustdoc,
  Rust 1.88, the audit against the `layers.toml` of `f9954b7`, 20,000 mutants of shaders: none panics uncaught, none is invalid.
- All 1,775 entry points of the renderer, its examples and tests are valid for `spirv-val`.
- `native_tests.py` on lavapipe under synchronization validation, also `--staged`: silent but for `textures` and `depth-stored`, as before, with the
  layer 1.3.275 of this container.
- Pictures of `relief`, `court`, `lamps`, `statues`, `moonlight` are equal byte for byte to those from before #107.
- Bench gate against `f9954b7`, three rounds: all within the limits.
- Hosted CI: green on the last code, `4032fad` (run 52461883097); what follows it changes this document and removes the trigger for this branch.
  The longest job is still Miri, 567 s. It does not grow: it runs the same 68 tests as on `f9954b7`, and the hosted runners differ by a factor
  of two (307 s there, 539 s for the same tests the hour before). Three new tests of safe code run in every other job but not in it.

#### Gaps

- The clamps before floats become integers still cost 1.6 to 2.1 ms with all effects. A proof does not reach them (#108): it is for the renderer's shaders.
- `instances_of_several_threads` crashed here 3 times in about 500 runs, **with the validation layer 1.3.275 alone**: the dump of
  one shows the layer's own table of devices, read in `vkCreateBuffer` while other threads destroy theirs. Without the layer 40 runs passed. The runner may
  use that layer, so the suite `leaf` can fail there once in a while for that reason. The test stays as it is (#89).
- Slang's own words draw a wrong picture on the GTX 650, ours do not. Not explained, and nobody ships them.
- `late-wait` has no time: it needs a window. It was dropped with the other switches; the finding stays in `speed.md`.

#### Open questions

- For the owner: `Rg11b10Ufloat` and `Rgb10a2Unorm`, which change pictures (`speed.md`, "Formats").
- For the renderer: integers for the viewport in its uniform buffer, and no integers made from texels in the filters.

#### Commands for the GTX 650

```powershell
git fetch origin claude/inspiring-mccarthy-k9z8i0; git switch claude/inspiring-mccarthy-k9z8i0; git pull --ff-only
```

```powershell
python tools/native_tests.py --driver "" --jobs 1
```

```powershell
cargo test -p pragma_rhi_vk --lib -- --ignored --nocapture no_guard_reads
```

### Times of copies: review — 2026-12-29

Asked for by the renderer, which begins to copy parts of depth textures in each frame.

- [x] `CommandEncoder::begin_copy_pass`, `CopyPass`, `PassKind::Copy` (#109). Additive.
- [x] Null and native run the same checks in `tests/timing.rs`: kinds and positions among render and
  compute passes in two command buffers after an upload; room for 8, 7, 2 and 1 of 8 passes; equal
  results and errors with and without a copy pass, with and without `end`; loss of the device with a report
  outstanding, then a new device.
- [x] Native, with synchronization validation silent: every timed pass is `Measured`, copies that move
  something are not zero, and nothing is measured without the feature.
- [x] `native_copy_passes_add_two_commands_when_timed`: at the 262,144 commands that a submission
  holds, three copy passes add none without timing, and four, no less and no more, where two of them
  are timed.
- [x] `frame_allocations`: a copy pass allocates nothing in a warm frame, timed or not.

**Gaps.** lavapipe runs on the processor: its times prove that the queries are written and read, not
what a copy or a change of layout costs on a card. Whether the driver of the GTX 650 writes the second
timestamp only after the copy is what the last command below shows by its numbers.

**What the renderer does.** Copies go through `encoder.begin_copy_pass()` instead of the encoder. The
pass shows up in `PassTimes::passes` and moves the positions of the passes after it by one, and
`max_passes` has to have room for it. Code that matches `PassKind` already has an arm for others.

**Acceptance on the GTX 650**, in PowerShell:

```powershell
$env:VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation"
cargo test -p pragma_rhi --all-features --test timing -- --include-ignored --test-threads=1
Remove-Item Env:VK_INSTANCE_LAYERS
cargo test --release -p pragma_rhi --all-features --test timing -- --ignored --nocapture native_measures_copy_passes
```

The second prints the times of render, copy (a quarter of a 256² depth texture, 1 MiB from buffer to
buffer and a clear of 1 MiB), compute (empty) and copy (empty), for each number of passes with room.
The copy should stand out from the empty ones.

### Reading a depth and comparing with it: review — 2026-12-29

Asked for by the renderer (its `docs/speed.md`, round 5): softer shadows of the sun search the map for
casters with `Load` and compare with it in the same shader. On top of `94504ab`.

- [x] Such shaders are translated, on Null and native (#110). One texture, one binding of the type
  `Depth`, one view. Nothing of the public API changed.
- [x] What naga's type for depth cannot say is refused by the rule `depth-texture`, on Null, too.
- [x] Found on the way and put right (#111): `Load` with a constant offset ignored the offset;
  `Texture2DArray.Load` failed in a module without `int2`.
- [x] `tests/reads.rs`, shaders of Slang in `tests/shaders/shadows.slang`, on both providers: a picture of
  a shadow with a search over 3 by 3 texels, a comparison, a sample and a texture of colors of the same
  SPIR-V type, each pixel against a calculation; every way to read, in all four levels; arrays and cubes
  with all four components; offsets; four refusals.
- [x] `screen.rs`: the words before and after, exactly. `backend/mutants.rs` has three seeds more.
- [x] `tests/admission.rs` expected both refusals of naga; it now checks what the two shaders read.
- [x] 481 tests of the workspace; the native suites under validation, except `textures` and `depth-stored`,
  which fail with the validation layer 1.3.275 of the machine used, as before; 100,000 mutants, none
  invalid; the bench gate. Pictures of the renderer's scenes `parade`, `relief`, `moonlight` and `rooms`
  are equal to those of an older build; `groups` took too long there, and `faces` and `impostors` were
  not compared.

**Gaps.** lavapipe says nothing about the speed of such a shader or about a Kepler card. A level computed
in a way that may give a fraction is refused, also where it never does: write `floor(level)`. A texture
handed to a function as an argument stays with naga's own reading; Slang writes no such SPIR-V.

**What the renderer does.** Nothing but use it: the map is bound as before, with a second sampler that is
no comparison sampler if it samples or gathers. `Load` needs none.

**Acceptance on the GTX 650**, in PowerShell:

```powershell
$env:VK_INSTANCE_LAYERS = "VK_LAYER_KHRONOS_validation"
cargo test -p pragma_rhi --all-features --test reads -- --include-ignored --test-threads=1
Remove-Item Env:VK_INSTANCE_LAYERS
```

### Faults found by four reviewers: review — 2026-12-30

Range `0cde227..ff18f5a` on `claude/fixes-after-review`. Four reviewers read the RHI at `0cde227`; the owner
approved the list. For each fault a test failed first, on Null or on lavapipe, and then passed. None
of the twenty was refuted.

- [x] 1, 5, 17: frames of surfaces and the uploads into them (#113). 2: uploads without a submission (#112).
- [x] 3, 4: vectors and nesting of shaders before naga sees them (#114), tested on a stack of 1 MiB.
- [x] 6, 8, 14: background compilations are found, seen, taken back, shared and made to fail (#116).
- [x] 7: every wait for the GPU has an end (#117). The tests block the queue of lavapipe for real, with a
  semaphore that nobody signals, and tear the device down.
- [x] 9: usage scopes with an index (#118). 11: `trim_uploads` (#120).
- [x] 10, 19: spilled values, workgroup arrays one by one (#115).
- [x] 12: empty ranges (#119). 13: a filtering sampler for a depth texture names both bindings.
- [x] 15: `Device::submit` of the leaf waits for shaders. Validation of whole submissions reported
  `WRITE_AFTER_READ` before, and nothing since. 16: loss while reading timestamps, and pools that
  are replaced only by pools that exist. 20: `live_samplers` and `live_texture_views`.
- [x] E: the GPU time of a submission and several submissions in a frame, a proposal alone (#121).

**API.** Additive; `cargo semver-checks` against `0cde227` finds no break. What behaves in another way is
ledger L-44. Unsafe: 190 sites, 189 before: one less in the library, two more in the tests of a stuck queue
(`layers.toml`, #117).

**Checks.** On Linux with lavapipe (Mesa, LLVM 20.1.2): fmt; Clippy for the workspace with all features and
for Null alone; 512 tests of the workspace and doctests; Null alone; Rust 1.88 with all targets and doctests;
rustdoc without warnings; `cargo deny`; the audit of layers and unsafe; semver; Miri, 70 of 70; four fuzz
targets for 60 s each; `spirv-val` for the shipped shaders and for 100,000 mutants; the golden images; the
native suites under synchronization validation, 32 of 34 silent, and with `--staged`, 7 of 8. The others are
`textures` and `depth-stored`, whose reports come from the layer and are the same at `0cde227` (Gaps).

**Bench against `0cde227`**, on Null, three rounds, nothing slower beyond noise: 1,000 draws 1.01, a frame of
them 1.04, copies 0.97, recording 1.00 to 1.04, resources 0.99 to 1.05. No new heap calls in a warm frame:
1,000 draws take 12, were 13. The gate found one mistake of this work, a reservation that cost 1,000 draws
3 µs; it is gone (#118).

| Pass with | 8 | 100 | 2,000 | 20,000 |
|---|---|---|---|---|
| buffers, before | 1.9 µs | 6.4 µs | 1,029 µs | 124,900 µs |
| buffers, now | 1.7 µs | 3.7 µs | 38 µs | 505 µs |
| textures, before | 3.5 µs | 10.0 µs | 973 µs | 127,400 µs |
| textures, now | 1.8 µs | 7.0 µs | 71 µs | 1,102 µs |

#### Gaps

- No GPU in this review. A real hang was not tried: the queue was blocked, the hardware was not.
- What a driver does with a device that is left behind, and whether the process then ends cleanly, is
  known for lavapipe alone.
- A driver that does not return from a submission, a presentation or the compiler still holds the program:
  Vulkan has no limit for these.
- The validation layer 1.3.275 of the machine used reports `textures` and `depth-stored`, as at `0cde227`.
- `upload-flood` runs without the validation layer, which walks every staged range at each of 262,144
  barriers.
- On native a device holds at most 16,384 texture views and as many bind groups. A scene with more
  textures than that needs arrays; the limit is named now, not raised (row 25 below).
- `cargo audit` reports three advisories for `serde_json` 1.0.154. It comes with criterion, for the benches
  alone; `cargo deny`, which CI runs, leaves such packages out.

#### Commands for the GTX 650, Windows

```powershell
git fetch origin claude/fixes-after-review; git switch claude/fixes-after-review; git pull --ff-only
```

All suites, first without and then with validation. A window opens for some.

```powershell
python tools/native_tests.py --driver "" --jobs 1 --no-validation
```

```powershell
python tools/native_tests.py --driver "" --jobs 1 --only upload-limits,leaf-jobs,leaf-waits,leaf-timestamps,leaf-dispatch,pipeline,hang,render,limits,depth
```

What to look at:

1. `leaf-waits` and `hang` end in seconds, and the process ends by itself after a device was left behind.
   Then `--only lifetimes` passes in a new process: the driver has recovered.
2. `limits`: `live_samplers` comes at 4,000 or at what the card says.
3. `render`: empty vertex and index ranges, also at the end of a buffer.
4. A laptop or a machine with two cards, if there is one: `configure_surface` on the card that cannot present
   fails, and the first one goes on with its frame.
5. The renderer's own scenes: every shader is still accepted, and nothing meets the limit of 60 seconds.

### GPU time of a submission: review — 2026-12-31

Range `ac33a27..d4419c5` on `claude/gpu-time`: part a of #121, which the owner approved. Parts b and c
stay proposals. The renderer will choose the one-off work of a frame by it, so that a slow card never gets a
frame that lasts too long.

- [x] `PassTimes::gpu`: two more queries for each timed submission in the pools that exist, ahead of the
  uploads and after everything. Passes, copies alone, uploads alone and an empty submission have a time;
  without timestamps it is `Unsupported`. Nothing waits for it.
- [x] The leaf's staged writes are in it. They were recorded ahead of the reset of the pools, which moved.
- [x] The wait for the image of a surface is not in it: a dependency puts the first query after it.
- [x] `PassTimes::ends_frame`: with this report the frame is complete. `frame` was there.
- [x] `Device::simulate_gpu_time` for tests, on every backend, by the rules of a measured time.

**API.** Additive: the three above, `Default` for `PassTime`, and `Device::time_stream` in the leaf. Nothing to change in the
renderer, and nothing to call. Unsafe: 190 sites as before.

**Checks.** On Linux with lavapipe: fmt; Clippy with all features and for Null alone; all tests of the workspace
and doctests; Null alone; Rust 1.88 with all targets and doctests; rustdoc without warnings; `cargo deny`; the
audit of layers and unsafe; semver against `ac33a27`; Miri, 70 of 70; four fuzz targets for 60 s each; 100,000
mutants with `spirv-val`; the golden images. Native suites under synchronization validation: 32 of 34 silent,
and with `--staged` 8 of 9, `timing` now among them. The others are `textures` and `depth-stored`, as in the review before
this one. `cargo audit` reports the same three advisories for `serde_json`, which the benches alone use.

**Bench against `ac33a27`.** On Null, three rounds, all between 0.94 and 1.02 and within noise: with timing off 1,000
draws 1.01 and a frame of them 0.99; with timing on, which `frame_timed` measures from now on, a frame of 1,000 draws
1.01 and one without draws 1.02 (1.79 and 1.82 µs). Heap calls of a warm frame are the same: 0 for a clear pass, 12 for
1,000 draws.

On lavapipe, the CPU time of `submit`, median of 200, best of 7: with timing off 10 µs for one copy and 300 µs for
1,000, before and after. With timing on one copy takes about 1 µs more than before. 1,000 copies outside of a pass
take 365 and took 300 µs; in a timed pass they took 357 before, too. That is not the work of two queries:
lavapipe allocates each recorded command, and any timestamp changes the order of its blocks. With a large cache of the
allocator (`glibc.malloc.tcache_count=60000`) it is 208 beside 199 µs.

#### Gaps

- No GPU in this review. That a real card leaves the wait for the display out of the time is by the rules of
  Vulkan, and lavapipe with Xvfb has no display that makes a program wait.
- A blocking `read_buffer`, staged writes that a full block sends ahead, and the fill of a frame that nobody
  drew are in no report (#121).
- An interval over 2^35 ticks, 34 s at 1 ns, is `Missed`, as for passes.

#### Commands for the GTX 650, Windows

```powershell
git fetch origin claude/gpu-time; git switch claude/gpu-time; git pull --ff-only
```

```powershell
python tools/native_tests.py --driver "" --jobs 1 --only timing,leaf-timestamps,window
```

What to look at:

1. `timing.log`: `submission` is at least the sum of its passes, and `uploaded` far above `nothing`.
2. `window.log`: `30 frames in ..., the slowest took the GPU ...`. The frames wait for the display, 16 ms each at 60 Hz;
   the slowest must stay far below that. If it does not, the wait is in the time, and the renderer
   would take a fast card for a slow one.

### Open in the RHI — 2026-12-28

Every open box, gap and open question of this file was read again at `f81119d`. Four boxes were
done and are marked above with their evidence: Slang on demand (V2), input and guide (V6), Windows
CI (V6), the release of 1.0.0 (M6). The boxes that stay open are the first six rows. What the
records call open and is not in this table was answered or overtaken by a later one; the
list is below. Rows 15, 17 and 21 are closed since (#117, #103, #101), and rows 7 and 13 in part. Rows 24 and 25 are new.

| # | Open | Whose | Proposal |
|---|---|---|---|
| 1 | Memory that the host sees but not coherently (V1, S2d). No device at hand has it; the code has a host model and a test that skips | RHI | Leave it open and run `PRAGMA_RHI_REQUIRE_NON_COHERENT=1` on the first device that has it, likely an ARM one. No release waits for it |
| 2 | Compute on a second queue (V2a) | RHI | Not before a consumer measures that compute and graphics wait for each other. It needs transfers between queue families, so a decision |
| 3 | Surfaces (V4): no run met an acquire timeout, a family that cannot present, or a device without a swapchain | RHI | Close the box with its note: the mapping has host tests, and the windows ran on Win32, Xlib, Xcb and Wayland |
| 4 | Shader library, imports, variants (V5) | renderer | Move the box to the renderer, which did it on Slang packages |
| 5 | Loading progress and cancellation (V5, S9) | engine first | The RHI's part is a count of bytes that uploads have accepted and finished, readable without a wait. Add it when a loading screen asks |
| 6 | The matrix of cold and warm starts (V5); consumers, order of packages, clean builds, evidence of publication (V6) | renderer and engine; owner | The matrix belongs where the shader cache is. The rest is the day of 2.0.0: `pragma_rhi_vk` first, then `pragma_rhi`, from the owner's account |
| 7 | One allocation for each buffer and texture, 4096 or so on Windows (S11). The limit of 512 MiB is gone: it follows the card (#100) | RHI | Shared blocks for small resources wait for numbers from the GTX 650: which, and the command, are under "Memory that follows the card" |
| 8 | CPU time of native submission with many draws, 1.4 times that of wgpu on lavapipe (S11); 50 ns for each binding check (S2c) | RHI | Measure on the GTX 650 with the renderer's `frame_budget` before anything is changed |
| 9 | Defaults of `Limits` that a device at Vulkan's minimum does not have (S2c) | owner | Leave them. `Adapter::limits` tells what there is. A lower set when such a device is met |
| 10 | No field of `Limits` for workgroup memory and combined fragment outputs (S2c); a driver that misreports the latter | RHI | Add the two fields when a consumer reaches one; no exception for a driver without a report of it |
| 11 | Staging blocks stay until the device is dropped, 36 MiB at most (S2d) | RHI | Leave it; host memory, bounded |
| 12 | Pipelines have no budget of memory; hot reload of many modules walks the pipeline cache (S10) | RHI | Ask the renderer for numbers: it has 398 pipelines now, far below 8192 |
| 13 | `continue` inside a loop is refused, as `loop-exit` (V5). Null refuses it now, too (#101) | RHI, naga | Report it to naga. Our own reader of the shape would be a second front end; the renderer writes such loops with an `if` |
| 14 | Done (#110, #111): a depth texture is read and compared with in one shader; `Texture2DArray.Load` without `int2` works | naga | Report both to naga, and the lost offset of a load |
| 15 | Done (#117): a wait for a GPU that hangs ends after `Device::set_wait_limit`, 60 s by default, with `GpuHung` and a lost device | RHI | Vulkan has no limit for a driver that does not return from a submission, a presentation or the compiler |
| 24 | More than three submissions in flight (#121, b). The GPU time of a submission, a, is done | owner | With the first program that submits several times in a frame and measures a wait |
| 25 | 16,384 texture views and as many bind groups on a native device. The limit is named | RHI | The owner keeps it for now. To be looked at again with enormous worlds: how many a scene of the renderer really holds, then arrays of textures or larger pools |
| 16 | Names of objects for debuggers (V6) | RHI | `VK_EXT_debug_utils` after 2.0.0; adds unsafe |
| 18 | ASTC and a Linux GPU never ran; one GPU was tried in all | owner | Any newer card or laptop for one evening before 2.0.0 is widely used |
| 19 | Required checks of `main`; 1.1.0 and 1.2.0 without tags; date of 2.0.0 (V6) | owner | As proposed in V6 |
| 20 | Hazards inside one submission are ordered by one barrier for all memory (V5a) | RHI | Correct as it is. Ranges only with a measurement that shows waiting |
| 22 | The barriers of a pass count as its time (S11, question 3, answered with yes) | RHI | Record them before the first timestamp, with the decision that answer asked for |
| 23 | naga compares in level 0 whatever level `SampleCmpLevel` or `SampleCmpGrad` names, without a word (found with #110; refused there, but not for a texture that is only compared with) | RHI | Refuse a level that is not 0, by name. It takes back shaders that are accepted today, so it is a decision; the renderer uses level 0 |

Answered since they were written: arrays of cubes (#87) and the number of cubes (#98); a pool for each
group (#76); layouts and groups without entries (S10); the surface API of the facade and size of a window (S9, S10); `memory_report` on native
(#81); the silent fallback to host memory, which `memory_budget` now makes visible beforehand; shader
modules on the caller's thread (#90); compilation of pipelines (#77); pass timing and barriers (S11); the GTX 650's
guard for texel loads (S11 acceptance); all runs that "had not run yet" on hosted CI or the GTX 650;
everything about wgpu, WARP and WGSL, which are gone (V6).

## V7 — Ray queries (after 2.0.0, optional)

Asked for by the owner on 2026-12-30: rays for sound (audio M9, its A1), for reflections in the renderer and for techniques of
developers. It comes before the GPU part of audio, or earlier if the renderer needs it first.

- [ ] Decision: `VK_KHR_acceleration_structure` and `VK_KHR_ray_query` in the native leaf, its unsafe budget, and how SPIR-V with
      ray queries is admitted
- [ ] An optional feature of the adapter. A device without it says so with a typed error; nothing else changes or costs more
- [ ] Bottom level from triangles and boxes, top level with instances, build, refit, compaction; memory in `memory_budget`
- [ ] Ray queries in compute and fragment shaders from Slang. No ray tracing pipelines until a consumer needs them
- [ ] Null checks the commands and lifetimes and traces nothing
- [ ] Tests: hits against a CPU reference, moved and removed instances, too little memory, a lost device in the middle of a build
- [ ] A run on a card with ray tracing cores. The GTX 650 has none; the first card planned is an RTX 3050 laptop. lavapipe is
      used for tests if its version offers the extensions

**A second queue for compute** stays as row 2 of the table above says: with a measurement of the first consumer. Physis measures it with
its first GPU solver (its DECISIONS #71).

## Scope

RHI owns backend-neutral validation, native execution and reusable shader
tooling. Components own kernels, variants and fallback policy.
The renderer owns materials, scenes and high-level render
graphs. The engine owns startup, window events, input and the game loop.
Asset loading, ECS integration and editor implementation stay outside RHI.
There is no native DX12 milestone.

---

## Release history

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
- [x] Release: the tag `v1.0.0` and `cargo publish -p pragma_rhi` (the owner). *The tag is on
      GitHub and 1.0.0, 1.1.0 and 1.2.0 are on crates.io; 1.1.0 and 1.2.0 have no tag.*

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
