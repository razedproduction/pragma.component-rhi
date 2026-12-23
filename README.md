# pragma.component-rhi

[![CI](https://github.com/razedproduction/pragma.component-rhi/actions/workflows/ci.yml/badge.svg)](https://github.com/razedproduction/pragma.component-rhi/actions/workflows/ci.yml)
![MSRV](https://img.shields.io/badge/MSRV-1.88-orange)
![License](https://img.shields.io/badge/license-MIT-blue)

**pragma.component-rhi** is a pure-Rust Render Hardware Interface for game engines and frameworks
built on [pragma.core](https://github.com/razedproduction/pragma.core).

It sits *on top of* the core: it owns no threads of its own. Command buffers are recorded as tasks
of the pragma.core frame graph on its work-stealing pool, so two recordings that write the same
GPU resource without an order are caught when the graph is built, not as corrupted frames at run
time. The hardware backend is [wgpu](https://wgpu.rs) (Vulkan, D3D12), kept behind the crate's own
types; a null backend runs everything except pixels without a GPU.

## The pragma ecosystem

pragma.component-rhi is a component of the **pragma** ecosystem and works with
[pragma.core](https://github.com/razedproduction/pragma.core) (`pragma_core` 1.x), the center of
the ecosystem. Every pragma component is built on top of the core and owns no threads of its own:
components run their work as tasks of the core's pool and frame graph, so one engine has one
scheduler, and conflicting access between components is caught when the graph is built.

| Component | Crate | What it is |
|---|---|---|
| [pragma.core](https://github.com/razedproduction/pragma.core) | [`pragma_core`](https://crates.io/crates/pragma_core) | Threads, jobs, the frame graph, async tasks |
| [pragma.component-ecs](https://github.com/razedproduction/pragma.component-ecs) | [`pragma_ecs`](https://crates.io/crates/pragma_ecs) | Entity Component System: systems run as frame-graph tasks |
| **pragma.component-rhi** (this repository) | [`pragma_rhi`](https://crates.io/crates/pragma_rhi) | Render Hardware Interface (Vulkan, D3D12 via wgpu): command buffers recorded as frame-graph tasks |

## Status

**[1.2.0 on crates.io](https://crates.io/crates/pragma_rhi/1.2.0)**

Query `Adapter::features` and opt in to BC1–7 or ASTC 4×4 LDR textures with
`Adapter::request_device_with_features`. The default request still enables
no optional features.

**[1.1.0 on crates.io](https://crates.io/crates/pragma_rhi/1.1.0)**

The new `CommandGraph::record_into` and
`Device::submit_ref` APIs let callers reuse command buffers across frames.

**1.0.0 — first stable release** ([crates.io](https://crates.io/crates/pragma_rhi),
[docs.rs](https://docs.rs/pragma_rhi)). Adapters of Vulkan, D3D12 and the null backend; devices;
buffers, textures, views and samplers; shader modules validated by naga on every backend; bind
groups, pipeline layouts, render and compute pipelines with a pipeline cache and compilation on
pragma.core's async pool; command encoders with render and compute passes and copies, recorded in
parallel as frame-graph tasks and validated as a whole at submission. Frames: surfaces from any
`raw-window-handle` window (the crate opens none) with configure / acquire / present and resize
handling; submission fences and a bounded number of frames in flight; deferred destruction; a
bounded staging belt for uploads, uploads produced on pragma.core's blocking pool, and
asynchronous readback. The null backend executes copies, clears and resolves byte for byte like a
GPU and has a headless surface. `cargo run --example rhi_sim` runs the whole slice on every
adapter. Hardening (M5): a golden-image suite on WARP and lavapipe, fuzzing against oracles,
device-loss recovery tests, benchmarks with a bench gate and semver checks. M6: the API review
(`#[non_exhaustive]` where the API will grow), rustdoc examples on every public type and an
"Integrating into an engine" section in the crate docs. See the [roadmap](docs/roadmap.md) and
the [architecture](docs/architecture.md).

## Provider selection during migration

`pragma_rhi` defaults to the `wgpu` feature. Disable defaults for Null alone.
The optional `native` feature adds the project's own Vulkan 1.2 provider: buffers, textures,
compute, render passes and surfaces, from SPIR-V.
Select `Instance::try_new(&descriptor, Provider::Native)`, enumerate with
`try_adapters()` and request a device. Native requires timeline semaphores.
A program that presents through wgpu presents through native with the same code; what differs is
in [the architecture](docs/architecture.md#surfaces-of-the-native-provider). To see it:
`cargo run -p pragma_rhi --all-features --example rhi_window -- native 10`.
It also has the checked Slang integer tile and a bounded headless
[scan and compaction profile](docs/architecture.md#v2a-checked-scan-profile).
Stage the verified Slang distribution with `python tools/package_slang.py`
before running the standalone scan oracle on a Vulkan host with
`cargo test -p pragma_rhi --no-default-features --features native --test scan -- --include-ignored --nocapture`.
Call `Device::prepare_scan` during loading for each selected variant. Cache
hits and Null need no compiler. The hardware test exercises cold compilation,
a restart without the compiler and recovery from a damaged cache entry.

Run the public transfer test on a Vulkan host with
`cargo test -p pragma_rhi --no-default-features --features native --test headless -- --include-ignored --nocapture`.
Repeat with `--features wgpu` for the reference run.

To test non-coherent memory specifically, run
`cargo test -p pragma_rhi_vk --lib non_coherent_hardware -- --ignored --nocapture`.
Set `PRAGMA_RHI_REQUIRE_NON_COHERENT=1` for that process to require at least
one successful hardware round trip. Without the variable the probe prints
`SKIP` for incompatible adapters and can exit successfully without coverage.
Only `VERIFIED` after two allocation reports with `HOST_COHERENT=false` counts.
The reports include adapter, driver, actual type index, heap, flags and atom
size. This test-only selection never changes application allocation policy.
With both features, `Instance::new` keeps using wgpu for hardware.

## Building

```bash
cargo test --workspace --all-features
```

The toolchain is pinned in `rust-toolchain.toml` (1.99.0); the minimum supported Rust version is
1.88, the same as pragma.core. See [CONTRIBUTING.md](CONTRIBUTING.md) for the full check list.

## Reliability

The same rules as pragma.core, checked in CI on every PR:

- **Pure Rust.** No C/C++ compiled into the dependency tree (`cargo deny`, `tools/audit_workspace.py`).
- **No panics in the library.** `unwrap`/`expect`/`panic!`/unchecked indexing are denied by lints;
  failures, device loss included, are typed `#[non_exhaustive]` errors.
- **Safe facade and Null.** Only the native leaf has a tracked FFI budget ([DECISIONS #35–36, #40 and #43](DECISIONS.md)).
- **Layered.** Crates depend only on lower layers (`layers.toml`).
- **Verified.** Golden images on WARP and lavapipe, fuzzing and property tests against naive
  oracles, device-loss recovery tests, a bench gate and `cargo semver-checks` on every PR.

## Platforms

Windows (Vulkan, D3D12) and Linux (Vulkan), x86_64, tested in CI on the null backend and software
adapters.

## Documentation

- [Architecture](docs/architecture.md)
- [Roadmap](docs/roadmap.md)
- [Decision log](DECISIONS.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

## License

[MIT](LICENSE) © 2026 razed
