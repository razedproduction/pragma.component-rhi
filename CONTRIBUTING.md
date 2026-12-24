# Contributing

## Before a PR

```bash
cargo fmt --all
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --all-features
python tools/audit_workspace.py .
cargo deny check
# With a Vulkan driver (`--driver ""` for a GPU instead of lavapipe):
python tools/package_slang.py
python tools/native_tests.py
```

The golden hashes are those of the CI runners (DECISIONS #26): another version of Mesa may differ
on a scene (`textured`). A change that moves rendered pixels on purpose takes the new lines from
the `native-*` CI artifacts rather than blessing locally. The pictures in `tests/expected` were
agreed on by wgpu and the native provider (DECISIONS #83); `PRAGMA_BLESS=1` rewrites them, which
needs a reason in the commit.

Fuzz targets (Linux, nightly): `cargo +nightly fuzz run handles` (also `descriptors`,
`transfers`, `shaders`); a crash reproduces as a `tests/oracle.rs` input through the same decoder.

## Module contract

A new crate or module is considered done when it has:

1. **A place in a layer**: an entry in `layers.toml`, dependencies only on lower layers.
2. **A typed error**: a `#[non_exhaustive]` enum via `thiserror`, no `unwrap`/`expect`/`panic!`/indexing.
   Device loss and out-of-memory are errors of the call that observed them.
3. **Tests**: unit tests and property tests for invariants (handle reuse, stale handles, descriptor
   validation against a naive oracle), runnable on the null backend without a GPU.
4. **Documentation**: `//!` in `lib.rs` and an example on every public type; `missing_docs` is clean.
5. **A benchmark** (`criterion`), if the module is on a hot path (command recording, resource
   creation and destruction, submission).

## The backends

Native Vulkan and Null are the only ones (DECISIONS #83); `layers.toml` forbids `wgpu*` in both lock
files. No type of `pragma_rhi_vk` that belongs to a device appears in a public signature of the
facade. Every feature lands in the null backend with the same validation rules, so it can be tested
without a GPU, and its native tests run on lavapipe. A break of the API is an entry in
[docs/migration-2.0.md](docs/migration-2.0.md).

## `unsafe`

Forbidden in the facade including Null. Only `pragma_rhi_vk` has a native budget (DECISIONS #35).
Each increase requires a new decision relative to the PR base. The crate goes into
`unsafe_allowed` in `layers.toml`, every file gets a budget in `[unsafe_budget]`, every block a
`// SAFETY:` comment.

## Dependencies

- Pure Rust only (`deny.toml`). Before adding one, run `cargo tree -e build -i cc` and the audit.
- The version goes only into `[workspace.dependencies]`; in the crate, `{ workspace = true }`.
- Depend on the `pragma_core` facade, not on individual `pragma_*` crates of pragma.core.
- A new dependency or an exception to the rules means a row in `DECISIONS.md`.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/): `feat(device): ...`, `fix(buffer): ...`,
`docs: ...`, `ci: ...`, `refactor(pipeline): ...`. A breaking change is `feat(pipeline)!: ...` plus
an entry in `CHANGELOG.md`.
