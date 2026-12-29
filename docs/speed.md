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
| `raw-split` | the driver gets the SPIR-V of Slang and not ours, one entry point in each module | `relief`, `lamps`, `statues` | no: the most that the shader rows can bring together, and a wrong picture on the GTX 650, see "Pictures" |
| `no-convert-clamp`, `n-clamp`, `s-clamp`, `plain-switch`, `matrix-rows`, `one-function`, `phis` | our words, one difference closer to Slang's | passes over the whole screen | see "Form" |
| `buffers-clamped` | as it was before #106: every index into a buffer is clamped, `robustBufferAccess2` is off | `statues`, `relief` | the comparison for the repair |
| `robust-access-1` | the bare indices of #106 with `robustBufferAccess` alone | the same | no: see #106. Says what the weaker feature would bring, if the card has only that |
| `no-buffer-clamp` | no `OpArrayLength` and `UMin` for an index into a storage buffer | `statues` (vertices), `lamps` (lights) | no: undefined for arrays of fixed length, see #106 |
| `no-robust-access` | the device's own check off, ours stays | the same | no: index values and vertex fetches have no other guard. It says which of the two checks costs |
| `no-loop-bound` | no counter of 64 bits in any loop | `lamps`, scaled views | only for loops that provably end |
| `every-loop-counted` | as it was before #105: also loops that provably end are counted | the same | the comparison for the repair |
| `no-nan-test` | no test for NaN before a float becomes an integer | `lamps`, scaled views | only where the operand cannot be NaN |
| `every-conversion-guarded` | as it was before #108: a clamp and a test for NaN before every float that becomes an integer | the same | the comparison for the repair |
| `proofs-without-nclamp` | #108 without the proofs that need an `NClamp` for an `FClamp` of the shader | `relief`, opaque | says what those bring |
| `no-load-guard` | no clamp of texel loads by us | scaled views | where the device has `robustImageAccess` there is none already |
| `no-index-clamp`, `no-shift-mask`, `no-division-test`, `no-depth-clamp` | one rule each; not run without their name | none of these shaders, see 2 | |
| `merged-barriers` | one barrier for each command, with its layout changes, in place of one before it, one for each image and one after | scaled views | yes, the same dependencies |
| `typed-barriers` | the same, and a pass after a pass waits only for the images it uses, in the stages that use them | scaled views | yes, once the sampling stage comes from the shader; the switch takes it to be the fragment stage |
| `dedicated-targets` | `VkMemoryDedicatedAllocateInfo` for every attachment | all, `-- --samples 4` most | yes |
| `clears-forget` | an attachment that is cleared changes its layout from "undefined" | all | yes |
| `stay-mapped` | staging memory stays mapped after a write | CPU, many writes: `court` | yes |
| `late-wait` | what a stream does before it touches the window's image is submitted without waiting for it | a window; offscreen it does nothing | yes |

`late-wait` has no time yet: `frame_budget` has no window, and the renderer's `window` example prints none for this.

On lavapipe each picture that was compared is equal byte for byte: `lamps` with twelve switches,
`relief` at half scale with `late-wait`, the barriers, `dedicated-targets`, `raw-shaders` and `no-load-guard`, `statues`
with `no-buffer-clamp`, `no-loop-bound`, `no-nan-test` and `raw-shaders`. `tools/native_tests.py` under
synchronization validation gives the same result with `merged-barriers`, `typed-barriers`, `dedicated-targets` and
`late-wait,typed-barriers` as without: `textures` and `depth-stored` fail either way with the layer 1.3.275 of
this container.

## Times on the GTX 650

By the coordinator session, driver 475.14, 1920x1080, change of the GPU passes, runs within 0.01 ms.

| Switch | relief 20.62 ms | lamps 4.98 ms | statues 18.16 ms |
|---|---:|---:|---:|
| `raw-shaders` | -15.2% | -13.8% | -13.6% |
| `no-loop-bound` | -8.5% | -5.4% | -8.0% |
| `no-buffer-clamp` | -7.0% | -6.6% | -5.4% |
| `no-nan-test` | -0.7% | -1.3% | -1.3% |
| `merged-barriers` / `typed-barriers` | -0.1% / -0.1% | -0.3% / -0.5% | -0.1% / -0.2% |
| `no-robust-access`, `no-load-guard`, `dedicated-targets`, `late-wait` | 0 | 0 | 0 |

With 27 to 29 passes (`--quality high`: shadows, sky, bloom, local exposure), and sprites:

| Switch | relief 72.0 ms | court 67.9 ms | lamps400 14.49 ms | sprites10k 1.86 ms |
|---|---:|---:|---:|---:|
| `raw-shaders` | -21.7% | -13.6% | -13.9% | +3.2% |
| `merged-barriers` | -0.1% | -0.2% | | |
| `typed-barriers` | -0.2% | -0.3% | -0.1% | -1.0% |
| `dedicated-targets` | 0 | 0 | 0 | 0 |

So shaders are the whole gain. `dedicated-targets` and `late-wait` get no repair now. (`late-wait` offscreen does
nothing by design: its zero says nothing about a window.)

`typed-barriers` gets no repair either: 0 to 0.3% with 27 to 29 passes is below what the work is worth. The case that
would change that is a tile based GPU, where a wait for all stages keeps the vertex work of one pass from overlapping the
fragments of the one before. None is among the supported cards; measure again when one is.

## Repairs

On the GTX 650, driver 475.14, at `7d3879c`; all pictures equal byte for byte. The card has `robustBufferAccess2`.
The 27 suites of `tools/native_tests.py` passed on it at that commit under synchronization validation: 311 tests, no message.

| Scene | before (`every-loop-counted+buffers-clamped`) | now | of it loops back | buffers back | what `raw-split` was below now |
|---|---:|---:|---:|---:|---:|
| relief | 20.75 ms | 17.67 ms | +9.4% | +6.8% | 1.1% |
| lamps | 5.10 ms | 4.42 ms | +6.4% | +6.6% | 2.7% |
| statues | 18.67 ms | 16.03 ms | +8.9% | +4.3% | 2.1% |
| relief, all effects | 72.52 ms | 60.50 ms | | | 7.0% |
| court, all effects | 68.71 ms | 61.00 ms | | | 3.8% |

**Loops, #105.** 25 of 1,120 loops in the renderer's entry points keep a counter, none of them in `lit`, `lit_maps`,
`ambient_occlusion`, `temporal`, `develop` or `upscale`:

| Loops | Entry points | Why |
|---|---|---|
| `mask2d.slang:173`, `209`, `228`, `318` | `fs_hits`, `fs_soft`, `fs_mask` | floats; `n < 64 && aside < most` |
| `sky_tables.slang:84`, `115`, `158` | `make_through`, `make_around`, `make_sky` | `i <= steps`, where `steps` might be the last integer |
| `sdf_geometry/shape.slang:109` | all of `sdf.shape` | `step < 96u && t < end` |

`&&` in a condition becomes a variable that two branches write, which the proof does not follow. In the
renderer `if (!(t < end)) break;` as the first line of the body, and `i < steps + 1u`, would free the integer ones.

**Buffer indices, #106.** 61 of 39,916 lengths stay, in `environment_maps`, `morph`, `mips` and test shaders: writable buffers. Of the
effects only arrays of fixed length in constant buffers keep a clamp, a minimum with a constant: up to 30 in an entry
point of `lit_maps`, none in `ambient_occlusion`, `temporal` and `develop`, whose integer clamps are the renderer's own.

**NaN test: left.** What it guards are floats from interpolation, textures and divisions. To prove one no NaN takes
an analysis of ranges through all of these, for about 1%.

**Conversions, #108.** To be measured:

```powershell
python tools/speed.py --renderer ../pragma.component-renderer --scene relief --scene court --scene lamps every-conversion-guarded proofs-without-nclamp no-convert-clamp -- --quality high --passes
```

Of the 3,122 conversions in 1,775 entry points of the renderer, its examples and tests:

| | both guards | only the clamp | only the test | none |
|---|---:|---:|---:|---:|
| before | 3,122 | 0 | 0 | 0 |
| now | 1,804 | 683 | 14 | 621 |
| without a new `NClamp` | 2,392 | 102 | 14 | 614 |

588 `FClamp`, `FMin` and `FMax` of the shaders became the kind that is defined for a NaN; 581 conversions lose their test for that, and 7 more both.

| Entry points | Keep both | Of | Why |
|---|---:|---:|---|
| `ambient_occlusion` `fs_blur` | 12 | 13 | 6 sizes and corners from the uniform buffer, `int2(view.viewport.zw)`; 6 `round(texel * 255.0)` |
| `fs_spread` | 8 | 9 | the same, 7 and 1 |
| `fs_horizons` | 11 | 14 | the same, 8 and 1; 2 with `normalize` |
| `depth`, all kinds | 0 | 8 | |
| `output` | 1 | 1 | the place less a corner from the uniform buffer |

So the proof frees the depth prepass and cannot reach blur and spread: what they convert comes from a buffer and a texture, whose
values the shader does not know. The renderer can free them: integers for the viewport in the uniform buffer, and `saturate(texel)`
before the 255, which is one clamp in place of clamp and test.

**What the guards that are left cost.** `--quality high`, 1920x1080, at `57e4701`, in ms:

| | now | `raw-split` | all seven `no-*` of ours |
|---|---:|---:|---:|
| relief | 60.65 | -4.3 | -0.6 |
| of it ambient occlusion | 6.98 | -0.89 | -0.34 |
| its blur | 1.40 | -0.56 | -0.21 |
| its spread | 2.05 | -0.54 | -0.06 |
| opaque | 41.6 | -2.0 | +0.05 |
| depth prepass | 0.97 | -0.13 | -0.05 |
| court | 60.94 | -2.3 | -1.05 |

1 to 1.7% together, so they stay. `opaque` is no goal: Slang's words draw one material there, see "Pictures".

## Form

`ambient_occlusion` and its two filters read no material, and Slang's words are still 2 ms faster in them, most of it not from the
guards. Its words and ours, as the driver gets them, counted without optimizing:

| | `fs_horizons` | `fs_blur` | `fs_spread` | `depth` vs | Switch that takes it to Slang's form |
|---|---:|---:|---:|---:|---|
| instructions, Slang / ours | 1040 / 1222 | 385 / 542 | 346 / 502 | 75 / 94 | |
| `FClamp` before a float becomes an integer | 14 | 13 | 9 | 0 | `no-convert-clamp`; with `n-clamp` one `NClamp` does it and the NaN test |
| variables where Slang has `OpPhi` | 35 | 21 | 30 | 0 | `phis` |
| whole matrices loaded and transposed, for one row or number | 13 | 2 | 2 | 0 | `matrix-rows` |
| a function called by the entry point, with private variables for inputs and outputs | 1 | 1 | 1 | 1 | `one-function` |
| `SMax` and `SMin` for one `SClamp` | 7 | 6 | 6 | 0 | `s-clamp` |
| integer division through a function that tests the divisor | 0 | 6 | 2 | 0 | `no-division-test` |
| a constant cast in front of a `switch` | 1 | 1 | 1 | 0 | `plain-switch` |

The same in both: loops and what they say about unrolling (nothing), texel fetches, `struct` copies (none), loads of a whole vector
for one component. With all of these on, what is left over in ours is dead code, the shift masks, the NaN test and a few names of operations.
On the GTX 650 at `b574b94`, `--quality high`, 1920x1080, difference in ms, every picture equal:

| Switch | relief 60.6 | court 60.9 | ambient occlusion | its blur | its spread | depth prepass | opaque |
|---|---:|---:|---:|---:|---:|---:|---:|
| `raw-split`, to compare | | | -0.89 | -0.56 | -0.54 | -0.13 | |
| `no-convert-clamp` | -2.1 | -1.7 | -0.67 | -0.57 | -0.54 | -0.13 | -0.16 |
| `n-clamp` | -0.3 | -0.6 | -0.34 | -0.21 | -0.06 | -0.05 | +0.40 |
| `matrix-rows` | -0.1 | 0 | -0.09 | | | | |
| `phis`, also with `one-function` | +0.15 to +0.2 | +0.2 | | | | | |
| `s-clamp`, `plain-switch`, `one-function`, `no-division-test` | 0 | 0 | | | | | |
| all without `no-convert-clamp` | -0.5 | -0.45 | | | | | |

So the clamp before a float becomes an integer is the whole difference in blur, spread and prepass. The rest is dropped.

## Pictures

Slang's words draw another picture on the GTX 650 in every 3D scene, and it is **theirs that is wrong**: all objects have one material, grey and of
one roughness, and the lamps are not white. So the index of the material, a flat integer input, or what is read with it, arrives as zero.
Seen and narrowed down, not explained:

- `raw-vertex` drew our picture and `raw-fragment` the wrong one, byte for byte: it is the fragment stage. One entry point in each module changes nothing.
- Our words with rows of matrices as Slang has them, with `NMin`, `NMax` and `Round`: our picture, times within 0.1%. Slang's with
  SPIR-V 1.4, `FMin`, `FMax` or `RoundEven`: the wrong one.
- On lavapipe all are equal. The driver or Slang's words: not decided, since nobody ships them. It may be the fault of flat integers that `Entry` in
  `admit.rs` tells of, in another form.

A comparison of the instructions of all 1,018 entry points of the renderer after `spirv-opt -O` found one place where ours meant something else:
`!=` of a NaN, repaired by #107. Inputs, outputs, `Flat`, `Invariant` and matrix layouts agree.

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

### Second search: what is not a shader

Counted with a Vulkan layer between the RHI and lavapipe, at `b574b94`, in the last 60 frames of a scene. Buffers were kept as
on a card with memory of its own (`--cfg pragma_staging`).

| In each frame | relief, high | court, high | statues | lamps | batches | sprites10k |
|---|---:|---:|---:|---:|---:|---:|
| passes | 9 | 10 | 4 | 4 | 3 | 3 |
| barrier calls / images in them | 43 / 22 | 47 / 24 | 13 / 2 | 13 / 2 | 11 / 2 | 11 / 2 |
| copies into buffers / KiB | 6 / 1 | 32 / 83 | 16 / 77 | 9 / 36 | 3 / 0.5 | 1 / 0.1 |
| `vkMapMemory` | 6 | 32 | 16 | 9 | 3 | 1 |
| pipelines / sets bound | 9 / 26 | 12 / 26 | 6 / 12 | 6 / 12 | 4 / 8 | 2 / 6 |
| attachments loaded / cleared | 6 / 7 | 11 / 4 | 4 / 1 | 4 / 1 | 4 / 0 | 2 / 1 |

Found:

1. **Hash of passes**, 5 above: repaired. The keys of passes and framebuffers use the hash of the ids. `submit` in `batches` took
   0.115 ms before and 0.104 ms after, the middle of three runs each (lavapipe).
2. **The layout an attachment is cleared from.** The barrier names the old layout, so the driver has to keep contents that the
   clear replaces: 10 images a frame in `court`. Switch `clears-forget`. No loss is known on this card; not measured there.
3. **Each write maps the memory, invalidates, flushes and unmaps it**: four calls for each of the 32 writes in `court`. Switch
   `stay-mapped`. On lavapipe the difference is lost in the noise; the driver of the card may differ. It shows in `CPU render()`, not in the GPU passes.
4. **Two barriers a pass more than needed**: known, 0.1 to 0.3% on the card.
5. **No `LoadOp` says "I overwrite everything".** A pass over the whole screen loads what it replaces. It costs GPUs that draw in tiles, not
   this one. A consumer can say `Clear`. An addition to the API, so only if someone needs it.

In order:

- **Nothing is created in a frame**: no allocation, buffer, image, framebuffer, descriptor set or update of one. `vkWaitSemaphores` comes only from the program.
- **Memory**: all buffers of the renderer lie in memory of the device, since it maps none itself. The second choice, memory of the host, is
  taken only if the driver has none left. 16 to 64 allocations in all.
- **Passes that could be one**: none begins with the framebuffer of the one before it.
- **No clear or fill outside of a pass** in a frame; new images are zeroed once, if they are read before they are written.
- **Each draw**: a set is bound only if it changed; the state a pass starts with costs four calls. `batches` draws 40 times with 4 pipelines and 8 sets.
- **Pipelines**: through a cache, no flag against optimizing, blending only where asked for. Depth bias is always on, with zeros.
- **Images**: optimal tiling, one queue family, no mutable format, cube flag only for cubes.
- **Queue**: one submission a frame, three command pools.

### Formats: for the owner

`Rg11b10Ufloat` and `Rgb10a2Unorm` are not in the table. Adding them takes a row in `TexelFormat` and in
`TextureFormat`, what each may be used for in `allowed`, a texel for Null and the format tests: small, additive, no
unsafe. Every Vulkan device can sample and filter `B10G11R11_UFLOAT_PACK32`; drawing into it has to be asked for.
As scene color it halves 8 bytes a pixel, but has no alpha and 6, 6 and 5 bits of mantissa against 10: **pictures change**.

### For the renderer

Materials, lights and clusters are read from storage buffers for each pixel. Kepler reads those as plain memory
and uniform buffers through a cache made for constants. Whether what fits into 64 KiB is faster there is an
experiment of the renderer; the RHI has what it takes.
