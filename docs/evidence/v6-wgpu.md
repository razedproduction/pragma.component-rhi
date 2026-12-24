# The last comparison with wgpu

Taken on 2026-12-24 at `f282827`, the last commit of `main` with the wgpu provider, before it was
removed (DECISIONS #83). Ubuntu 24.04 in a container, 4 cores, Rust 1.99.0, lavapipe of Mesa 25.2.8
(LLVM 20.1.2), Khronos validation layer with synchronization validation, Xvfb.

Both providers drew on the same driver. The logs are in [`v6-wgpu/`](v6-wgpu), without the
compiler's lines and the layer's start messages.

| What | Result | Log |
|---|---|---|
| The seven golden scenes: wgpu, the facade on native and the closed profile | every byte equal | `wgpu-golden.txt`, `parity.txt` |
| A frame of the renderer's shaders with picking and outlines, native against wgpu | 0 channels differ | `admission.txt` |
| 200 objects drawn in four ways, native against wgpu | 353,951 (instanced 344,702) covered pixels, 0 unequal | `object-cost.txt` |
| Pixels of a window, both providers on Xlib and Xcb, against an offscreen target | 4 pictures equal | `wgpu-window.txt` |
| The limits of the device, read by both | as `docs/architecture.md`, "Limits of a native adapter", says | `limits.txt` |
| Tests of wgpu alone: transfers, rendering, timing, admission, providers, windows | all pass | `wgpu-*.txt` |

`wgpu-golden.txt` shows one hash as different, `textured`: the committed one was that of the hosted
runners. The picture is the same through wgpu, the facade and the closed profile, and the same bytes
as lavapipe 25.2.8 (LLVM 21.1.7) draws on hosted Windows runners. It is accepted since as a second
picture (DECISIONS #65, #86).

What was kept of it to test against: `crates/pragma_rhi/tests/expected/renderer-frame.bin`,
`objects.bin` and `objects-instanced.bin`, `examples/rhi_golden/golden.txt`, and the table of
expected limits in `tests/limits.rs`. On real hardware the last comparison with wgpu is the
[acceptance of S11](../roadmap.md#s11-acceptance-on-the-gtx-650--2026-12-24) on a GTX 650.
