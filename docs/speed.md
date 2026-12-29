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

Many passes, which the barriers need:

```powershell
python tools/speed.py --renderer ../pragma.component-renderer --scene relief merged-barriers typed-barriers dedicated-targets no-load-guard -- --scale 0.5
```

| Switch | What it does | Shows best in | Safe as a repair? |
|---|---|---|---|
| `raw-shaders` | the driver gets the SPIR-V of Slang and not ours | `relief`, `lamps`, `statues` | no: the most that the shader rows can bring together |
| `no-buffer-clamp` | no `OpArrayLength` and `UMin` for an index into a storage buffer | `statues` (vertices), `lamps` (lights) | yes: `robustBufferAccess` covers it, and native admits no module without it |
| `no-robust-access` | the device's own check off, ours stays | the same | no: index values and vertex fetches have no other guard. It says which of the two checks costs |
| `no-loop-bound` | no counter of 64 bits in any loop | `lamps`, scaled views | only for loops that provably end |
| `every-loop-counted` | as it was before #105: also loops that provably end are counted | the same | the comparison for the repair |
| `no-nan-test` | no test for NaN before a float becomes an integer | `lamps`, scaled views | only where the operand cannot be NaN |
| `no-load-guard` | no clamp of texel loads by us | scaled views | where the device has `robustImageAccess` there is none already |
| `no-index-clamp`, `no-shift-mask`, `no-division-test`, `no-depth-clamp` | one rule each; not run without their name | none of these shaders, see 2 | |
| `merged-barriers` | one barrier for each command, with its layout changes, in place of one before it, one for each image and one after | scaled views | yes, the same dependencies |
| `typed-barriers` | the same, and a pass after a pass waits only for the images it uses, in the stages that use them | scaled views | yes, once the sampling stage comes from the shader; the switch takes it to be the fragment stage |
| `dedicated-targets` | `VkMemoryDedicatedAllocateInfo` for every attachment | all, `-- --samples 4` most | yes |
| `late-wait` | what a stream does before it touches the window's image is submitted without waiting for it | a window; offscreen it does nothing | yes |

`late-wait` has no time yet: `frame_budget` has no window, and the renderer's `window` example prints none for this.

On lavapipe each picture that was compared is equal byte for byte: `lamps` with the first twelve switches,
`relief` at half scale with `late-wait`, the barriers, `dedicated-targets`, `raw-shaders` and `no-load-guard`, `statues`
with `no-buffer-clamp`, `no-loop-bound`, `no-nan-test` and `raw-shaders`. `tools/native_tests.py` under
synchronization validation gives the same result with `merged-barriers`, `typed-barriers`, `dedicated-targets` and
`late-wait,typed-barriers` as without: `textures` and `depth-stored` fail either way with the layer 1.3.275 of
this container.

## Findings

Read at `f9954b7`; the renderer at `51cedd1`. In the order of what they are expected to bring on the GTX 650; the
times decide. "Sure" is about the cost being there, not about its size.

1. **Barriers.** GPU, sure. `run_stream` in `transfer/dispatch.rs`, `Recorder` in `transfer/texture.rs`.
   Before every copy, dispatch and pass stands a dependency of all stages on all stages with all accesses;
   each image that changes its layout then gets a call of its own with the same masks; a pass gets one more after
   them. A pass that reads two textures and draws into a third can record five. The vertices of a pass never
   overlap with the fragments of the one before it. Transitions that change nothing are left out already.
   *Remedy:* `merged-barriers` first, then `typed-barriers`. *Risk:* low; a missed hazard, which synchronization
   validation finds.
2. **Buffer indices are checked twice, loops are counted, floats are tested for NaN.** GPU, sure.
   `options` in `admit.rs`, `without_nan` in `admit/rewrite.rs`. Instructions of the entry point after
   `spirv-opt -O`, on a device with `robustImageAccess`:

   | | `lit` vs | `lit` fs | `lit` fs_lights | `lit_maps` vs | `lit_maps` fs_lights | `upscale` fs | `rescale` fs_color |
   |---|---:|---:|---:|---:|---:|---:|---:|
   | as it is | 116 | 261 | 532 | 216 | 810 | 596 | 97 |
   | `no-buffer-clamp` | 105 | 258 | 514 | 205 | 781 | 596 | 97 |
   | `no-loop-bound` | 116 | 261 | 517 | 216 | 795 | 596 | 80 |
   | `no-nan-test` | 116 | 261 | 524 | 216 | 802 | 588 | 89 |
   | all eight `no-*` of ours | 105 | 258 | 491 | 205 | 758 | 588 | 72 |

   The other four rules change none of them. Without `robustImageAccess` the clamp of texel loads adds 17 to
   `upscale` and 6 to `rescale`. naga adds no array with an index from outside, the mistake that cost the
   upscaler 31 ms (the renderer's #137), and `NonWritable`, `Flat` and `Invariant` arrive.
   *Remedy:* `buffer: Unchecked`, since `robustBufferAccess` keeps every access inside the memory of the buffer.
   It may then read another range of the same buffer, not another resource: that is the part to decide on.
   For loops: leave the counter out where a counter of the loop itself steps by a constant to a bound that
   does not change. *Risk:* the proof has to be ours and tested with mutants.
3. **Attachments have no dedicated allocation.** GPU, not sure. `create_texture`, `transfer/texture.rs`. Each has
   an allocation of its own, but the driver is neither asked whether it prefers a dedicated one nor told that it is.
   NVIDIA recommends it for targets; whether driver 475.14 compresses less without it only the card can say. *Remedy:* ask
   and tell. *Risk:* none known.
4. **The whole frame waits for the window's image.** GPU, sure that it can; how often it does is open.
   `ACQUIRED` in `transfer/present.rs`: the semaphore holds back `COLOR_ATTACHMENT_OUTPUT`, and the first barrier of
   the stream makes every later stage wait for that one. Shadows and scene wait for an image that only the last
   pass writes. It matters where a frame takes longer than the display's period, or without vsync with few images.
   *Remedy:* `late-wait`. *Risk:* low; one more command buffer for each slot.
5. **The hash of passes.** CPU, sure, small. `State::passes` and `State::frames` in `transfer/render.rs` use SipHash
   over long keys, several times for each pass: 24% of the instructions of `submit_recorded` in `batches`. All of the
   recording took 0.07 ms in a frame there (lavapipe, 3 passes, 40 draws). *Remedy:* a cheap hash of the key made
   once in `plan_pass`, or the last key kept. *Risk:* none.
6. **Four walks over the commands of a pass**, with a lookup by id for each binding in each. CPU, sure, small for
   this renderer, which draws 2,000 objects in 40 calls. This is where the 1.4 times of row 8 of the roadmap must
   go. *Remedy:* one walk that leaves resolved handles behind. *Risk:* a rewrite of checked code, so only if
   the times of `batches --batches N` on the card ask for it.
7. **Depth with stencil is `D32_SFLOAT_S8_UINT`**, 64 bits a texel on many GPUs, where `D24_UNORM_S8_UINT` has 32. GPU,
   only for consumers with a stencil: the renderer has none. `Depth24PlusStencil8` allows both. The depth values
   change, so it is the owner's decision.

### Looked at and found in order

- Passes: clears are load operations, resolves happen in the pass, layouts are the optimal ones and `GENERAL`
  is for storage images alone, there is no `MUTABLE_FORMAT`, and what is not stored is `DONT_CARE`. What to load and store
  is the renderer's choice.
- `TRANSFER_SRC` and `TRANSFER_DST` are set on every image, since each may have to be zeroed. No reason is known why that
  would cost on this card.
- Buffers: what shaders read lies in memory of the device, writes go there by copies. Only buffers asked to
  be mapped lie in memory of the host.
- Bind groups: a set that did not change is not bound again in a pass. A dispatch binds all of its sets again.
- Presentation: one image more than the frames that may wait, three by default; one submission for each stream.

### Formats: for the owner

`Rg11b10Ufloat` and `Rgb10a2Unorm` are not in the table. Adding them takes a row in `TexelFormat` and in
`TextureFormat`, what each may be used for in `allowed`, a texel for Null and the format tests: small, additive, no
unsafe. Every Vulkan device can sample and filter `B10G11R11_UFLOAT_PACK32`; drawing into it has to be asked for.
As scene color it halves 8 bytes a pixel, but has no alpha and 6, 6 and 5 bits of mantissa against 10: **pictures change**.

### For the renderer

Materials, lights and clusters are read from storage buffers for each pixel. Kepler reads those as plain memory
and uniform buffers through a cache made for constants. Whether what fits into 64 KiB is faster there is an
experiment of the renderer; the RHI has what it takes.
