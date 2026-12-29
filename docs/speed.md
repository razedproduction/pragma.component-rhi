# Speed: review, experiments and results

Begun 2026-12-29 at `f9954b7`, on the owner's order: as fast as possible with equal pictures and equal safety.
Times count only from the GTX 650 (Kepler, driver 475.14, Vulkan 1.2.175); lavapipe is used to see that
pictures are equal and validation is silent, and to count instructions.

## Run it

The renderer lies next to this repository. Its `Cargo.lock` is put back after the build.

```powershell
python tools/speed.py --renderer ../pragma.component-renderer --scene relief
```

This builds the renderer's `frame_budget` against this checkout with `--cfg pragma_speed` and runs the scene
without a switch, with each one, and all of it again backwards. More `--scene NAME`, other switches by name,
two at once as `a+b`. A single run by hand, after that build:

```powershell
$env:PRAGMA_SPEED="typed-barriers"; ./target/speed-renderer/release/examples/frame_budget.exe --adapter any --scene lamps --size 1920x1080
```

| Switch | What it does | Shows best in | Safe as a repair? |
|---|---|---|---|
| `raw-shaders` | the driver gets the SPIR-V of Slang and not ours | `relief`, `lamps`, `statues` | no: it is the most that all shader rows below can bring |
| `no-buffer-clamp` | no `OpArrayLength` and `UMin` for an index into a storage buffer | `statues` (vertices), `lamps` (lights) | yes, where `robustBufferAccess` is on, and native requires it |
| `no-loop-bound` | no counter of 64 bits in each loop | `lamps` | only for loops that provably end |
| `no-index-clamp` | no clamp for an index into an array or vector of fixed size | `lamps` | only outside function and workgroup memory |
| `no-load-guard` | no clamp of texel loads by us | scaled views (`-- --scale 0.5`) | where the device has `robustImageAccess` it is off already |
| `no-nan-test`, `no-shift-mask`, `no-division-test`, `no-depth-clamp` | one rule each | `lamps` | only where the operand is known |
| `merged-barriers` | one barrier for each command, with its layout changes, in place of one before it, one for each image and one after | `relief -- --scale 0.5`, many passes | yes, the same dependencies |
| `typed-barriers` | the same, and a pass after a pass waits only for the images it uses, in the stages that use them | the same | yes, but the stage that samples has to come from the shader; the switch takes it to be the fragment stage |
| `dedicated-targets` | `VkMemoryDedicatedAllocateInfo` for every attachment | all, with `--samples 4` most | yes |

Pictures: equal byte for byte for each switch in `lamps` on lavapipe. Synchronization validation: the suites of
`tools/native_tests.py` say the same with the three switches that change commands or memory as without them.

## Findings

In the order of what they are expected to bring. "Sure" is about the cost being there, not about its size.

1. **Barriers** (`transfer/dispatch.rs`, `run_stream`; `transfer/texture.rs`, `Recorder`). GPU. Sure.
   Before every copy, dispatch and pass stands a dependency of all stages on all stages with all accesses,
   then each image that changes its layout gets a call of its own with the same masks, and a pass gets a third
   one after them. A full-screen pass that reads two textures records five. The vertex work of a pass can never
   overlap with the fragments of the one before it.
2. **Buffer indices are checked twice** (`admit.rs`, `options`). GPU. Sure. `pragma.lit`, `vs`: 19 pairs of
   `OpArrayLength` and `UMin` in 241 instructions; `fs_lights` 12 in 762, some of them in the loop over the
   lights. The device has `robustBufferAccess` on as well, without which the leaf admits no module.
3. **Attachments have no dedicated allocation** (`transfer/texture.rs`, `create_texture`). GPU. The driver is
   not asked for `prefersDedicatedAllocation` and not told that the memory is for one image. NVIDIA advises it for targets.
   Whether driver 475.14 compresses less without it is what the switch asks.
4. **Every loop counts to 2^64** (`admit.rs`). GPU. Sure for loops the driver does not unroll: one in
   `fs_lights`, one in `rescale`. Two compares, a branch and a subtraction in each round.
