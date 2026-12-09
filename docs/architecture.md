# Architecture

Status: §2, §3, §3a, §4, §4a, §4b, §5 and §6 are implemented (M1–M5 and M7; the API is stable from 1.0.0, M6); the rest is the intended design. Sections marked
*open* are decided in the milestone named there and recorded in `DECISIONS.md`.

## 1. Place in the stack

```
engine / game            frame loop, renderer, windowing, input, assets
pragma_ecs (optional)    world, components, systems
pragma_rhi               devices, resources, pipelines, commands     <- this repository
  └─ backend             wgpu (Vulkan, D3D12) | null (headless)
pragma_core (1.x)        thread pool, frame graph, async tasks
```

The RHI owns no threads (DECISIONS #2). The engine creates the `pragma_core::ThreadPool`; the RHI
records command buffers as tasks of a pragma.core `FrameGraph` on that pool and submits them in a
fixed order. It does not depend on pragma_ecs and pragma_ecs does not depend on it: an engine
connects the two.

## 2. Backends

`wgpu` is the only hardware backend (DECISIONS #8) and is an implementation detail: the public API
has its own descriptors, handles and errors, so a wgpu major release does not break `pragma_rhi`.
The **null backend** implements the same validation and handle rules without a GPU; tests and CI
use it for everything that is not pixels. Pixels are checked on software adapters (WARP, lavapipe).

The seam is an internal enum over the two backends (DECISIONS #10): no dynamic dispatch, and a
forgotten backend is a compile error. The front end validates; a backend only creates objects.
wgpu reports failures through error scopes, which every creation opens (DECISIONS #11).

## 3. Resources

Handles are **generational ids** (DECISIONS #9): device id + slot index + generation, `Copy`,
12 bytes, cheap to store in ECS components. Each device keeps one table per resource kind.
Destruction is explicit (`Device::destroy_*`); afterwards every copy of the handle returns
`RhiError::StaleHandle`, and a handle used on another device returns `RhiError::ForeignHandle`.
A slot whose generation would wrap is retired. A texture with live views cannot be destroyed.

Descriptors are validated against the **device's** limits (requested at creation, at most the
adapter's) before they reach the backend, so a wrong size or format is a typed error, not a
backend panic, and a program tested with the default limits behaves the same on a stronger GPU.
Table growth uses `try_reserve` → `RhiError::OutOfMemory`; the table slot is reserved before the
backend object is created, so a failure never has to roll a backend object back.

Resources that reference others pin them (DECISIONS #14): a bind group pins its layout and the
buffers, samplers and views it binds; a pipeline layout pins its bind group layouts; a pipeline
pins its pipeline layout. Destroying a pinned resource is `RhiError::ResourceInUse`.

Destruction is **deferred** (DECISIONS #17): the handle goes stale at once, but a buffer's or
texture's memory is freed only when every submission made before the destroy has retired (the
null backend's memory accounting shows it). Views, samplers, bind groups and pipelines are
reference-counted by wgpu and need no graveyard.

## 3a. Shaders and pipelines

Shaders are parsed and validated by naga inside `pragma_rhi`, before any backend (DECISIONS
#13), so the null backend rejects exactly what wgpu would and errors point at a line and column.
The reflection of each entry point — the resources it uses, its `@location` inputs and outputs,
its workgroup size — is kept with the module. Pipeline creation validates in two parts: the
descriptor's own rules against the device's limits, and the **shader interface** against the
pipeline layout, vertex buffers and color targets (`RhiError::ShaderInterface`). Only then does
a backend compile.

A compiled pipeline is cached per device under a key of everything it depends on (DECISIONS
#14); layouts and modules are named in keys by serials never reused on the device, and an entry
is dropped with its module or layout. `compile_*_pipeline` validates on the calling thread and
runs only the backend compilation on the pragma.core executor's blocking pool; `poll_*` installs
the result on the device at a point the frame thread chooses, so the device has a single owner
and no locks.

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
`RhiError::InvalidCommand`, naming the command buffer's label (the task) and the command. wgpu
encodes the validated commands on the frame thread; that translation is cheap next to recording
and is not part of the benchmarks, which run on the null backend (§6).

The null backend keeps the bytes of buffers and textures (DECISIONS #16) and executes queue
writes, copies, buffer clears, attachment clears, resolves and discards with the results a GPU
produces; draws and dispatches are validated and change nothing. Readback is blocking
(`read_buffer`, `read_texture`) or asynchronous (`read_*_async` → `poll_readback`).

## 4a. Frames, surfaces and uploads

Every submission gets a `SubmissionIndex` (1, 2, …). The device learns what the GPU finished
only when it polls — `poll`, `wait`, `begin_frame`, a blocking read — through wgpu's
`on_submitted_work_done` callbacks; the null backend executes at once but reports completion
`NullConfig::latency` submissions later, so frame pacing is testable without a GPU. A frame is
the work between `begin_frame` and `end_frame`; its fence is the last submission in it.
`begin_frame` blocks until at most `frames_in_flight - 1` (default 2, at most 8) earlier frames
are still in flight, then retires what finished; the frame's `slot` selects its `PerFrame`
resources, whose previous user has retired by then (DECISIONS #17).

A `Surface` is made by the instance from anything with `raw-window-handle`'s window and display
handles; the crate opens no windows (DECISIONS #18). The device validates a configuration
against the surface's capabilities and its limits — wgpu panics on a bad one — and resolves the
`Auto` modes. An acquired frame is an ordinary `Texture` (with a default view) in the device's
table, so commands, validation and copies treat it like any texture; `present` or `discard_frame`
makes both handles stale. An outdated or lost swapchain is a `SurfaceError` from
`acquire_frame`; the engine reconfigures and retries. The null surface plays a window of a given
size, reports `Outdated` after `set_null_size`, and keeps the last presented texels.

Uploads go through a **staging belt** (DECISIONS #19): `MAP_WRITE | COPY_SRC` chunks, mapped on
the CPU, bounded by `UploadConfig::capacity`. An upload is validated, copied into a chunk at once
and recorded as a copy that runs first in the next submission; chunks are unmapped when
submitted and mapped again once their submission retires. A full belt reuses retired chunks,
drops idle ones, then waits for the oldest chunk in flight (`UploadStats::stalls`).
`upload_async` runs the producer of the bytes (decoding, file I/O) on pragma.core's blocking pool
and uploads when polled, so the device keeps a single owner.

## 4b. Optional features, compressed formats, indirect commands and queries (1.1.0)

A device enables optional features at creation (`Adapter::request_device_with_features`) and
validates against exactly those, whatever the adapter has (DECISIONS #32), as it does with
limits. Compressed textures (BC, ASTC) are grids of blocks: descriptors, copies, uploads and
readback work in whole blocks up to a level's block-rounded size, buffer rows are rows of
blocks, and the null backend stores rows of blocks. Indirect draws and dispatches read their
arguments on the GPU, so submission validates the argument buffer (usage, alignment, bounds,
usage scope) and the state a draw needs, but not the counts (DECISIONS #34). Timestamp query sets
are a resource kind of their own; passes write timestamps at their beginning and end, encoders
and passes inside them with their features, and `resolve_query_set` turns them into `u64` ticks
in a buffer (DECISIONS #35). The null backend validates all of it, runs no shaders and resolves
timestamps to zero.

What the components built on `pragma_rhi` still need, and in which release, is listed in
`docs/roadmap.md` ("Additions requested by the components", DECISIONS #31).

## 5. Failure model

GPU work fails in ways a CPU library does not: device loss (driver reset, removal), out of video
memory, an out-of-date surface. All of them are `RhiError` variants returned from the call that
observed them (`RhiError::Surface(SurfaceError::Outdated)` for the surface); none is a panic or an
abort. After device loss every handle of that device returns
`RhiError::DeviceLost` until the engine creates a new device.

Recovery is a new device from the same adapter: handles of the lost device are `ForeignHandle`
there, resources are rebuilt from the engine's own descriptions, a surface is taken over by
`configure_surface` on the new device, and work running on pragma.core's blocking pool for the
lost device finishes with `DeviceLost` (DECISIONS #22, `tests/device_loss.rs`).

## 6. Verification and performance

- **Oracles** (`tests/common`, DECISIONS #21): handles with deferred destruction and fences,
  descriptor validation, buffer transfers, each against a naive model; run by proptest
  (`tests/oracle.rs`) and by cargo-fuzz (`fuzz/`) with the same byte decoders.
- **Golden images** (DECISIONS #20): `rhi_golden` hashes seven scenes per software adapter
  (WARP, lavapipe) against `examples/rhi_golden/golden.txt`.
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
(allocating a temporary for each copy); on wgpu that part is the driver's. The bench gate
(DECISIONS #24) compares a PR with its base on the same runner against the `HashMap` reference
of each bench target.

## 6. Reliability rules

The same as pragma.core: no `unwrap`/`expect`/`panic!`/unchecked indexing in library code (lints),
typed `#[non_exhaustive]` errors, pure-Rust dependencies, no `unsafe` (it stays inside wgpu,
DECISIONS #6), layers checked by `tools/audit_workspace.py`.
