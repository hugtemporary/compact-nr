# V2 round, track `midwin`: levels of 64 to 512 channels in FP16

Date: 2026-12-23. Machine: RTX 5060 Laptop (8 GB, driver 621.47), shared with the other tracks of the round, so
only interleaved comparisons are quoted as results. Model: `native/out/model_dwconv.fp16` (DWConv model).
Sandbox: `swarm/v2/midwin/`. Nothing outside it was edited.

## Result

| What | Before | After | Method |
|---|---|---|---|
| Frame, SM75-only DLL, 1920x1080 (`NR_ALLOW_NEWER_SM=1`) | 37.58 ms | **27.57 ms** (paired -9.88 +-0.08) | `tools/bench/ab.py`, 14 rounds, `base_sm75.dll` against `mid16_sm75.dll` |
| Same, an hour earlier (cooler), build `v5` (same kernels, other 64-channel shape) | 36.05 ms | 26.44 ms (paired -9.60 +-0.09) | same, 14 rounds |
| Frame, SM75-only DLL, 1280x720 | 18.57 ms | 13.34 ms | same, 10 rounds |
| Frame, SM75-only DLL, 2560x1440 | 63.59 ms | 47.06 ms | same, 8 rounds |
| Frame, four-image DLL, `NR_FP16=1` (the `sm_120` image: `m16n8k16`), 1080p | 37.22 ms | **25.37 ms** (paired -11.94 +-0.03) | same, 10 rounds, `native/out/compact_nr.dll` against `mid16_multi.dll` |
| Frame, four-image DLL, default V1 path (FP8), 1080p | 7.903 ms | 7.914, 7.887 ms | same, 16 rounds, each DLL twice; output bit-identical |
| The stage alone (`NR_NODES=1`, SM75-only DLL, 1080p) | 16.39 ms in 56 nodes | **6.97 ms in 16 nodes** (6.64 in the cooler session) | corrected node timer of `nodes.cuh` |
| The stage alone, `sm_120` image with `NR_FP16=1` | 16.4 ms | 5.09 ms | `NR_NODES=1` |

The stage before, by kernel family (56 nodes, 16.39 ms): feed-forward (`ffn_reg`, `fused_ffn`) 9.33, window QKV and
attention (`fused_window_head`) 4.09, projection and scatter 0.88, convolution and projection 1.55, cuBLAS down and
up linears 0.33, pooling 0.15, merges 0.06.

The stage after (16 nodes; SM75-only DLL, 1080p, final build, warm session):

| Level | `window_pair16`, encoder | `dw16`, encoder | `window_pair16`, decoder | `dw16` + up linear, decoder |
|---|---|---|---|---|
| 64 | 0.800 (pool + down inside) | 0.164 | 0.853 (merge inside) | 0.216 |
| 128 | 0.743 | 0.066 | 0.811 | 0.089 |
| 256 | 0.736 | 0.059 | 0.831 | 0.081 |
| 512 | 0.682 | 0.055 | 0.695 | 0.093 |

Whole frame: 300 graph nodes before, 260 after (the rest are the 32-channel level and the global blocks, which
belong to the other tracks and are unchanged here).

## What was built

One new file, `native/mid16.cuh`, and edits to `native/engine.cu`. Two kernels per level and direction instead of
seven to nine launches (pooling, cuBLAS down linear, `ffn_reg`, `fused_window_head`, `fused_project_scatter`,
`ffn_reg`, `dw_project_reg`, cuBLAS up linear, merge):

- **`window_pair16<C, WARPS, R, RQ, RF, HC, IN, LOC, TAIL>`**, one CTA per window (the design of `window_e4.cuh`
  and `pair.cuh`): gather, feed-forward, QKV, attention, projection of the window block, then the feed-forward and
  the value projection of the DWConv block behind it, then the scatter of the state and of the value field.
  `IN` selects the gather: 0 the level's own state; 1 the 2x2 average of the finer level followed by the down
  linear; 3 the decoder merge (skip * gain + bilinear upsample of the up linear's output, the arithmetic of
  `up_merge_quad<false>`); 5 as 1 with the block's expand folded onto the pooled operand (below).
- **`dw16<C, R, U, UP>`** (the design of `mid.cuh`'s `dw_g`): depthwise 3x3 with a sliding window of three 8-byte
  loads per pixel and lane, FP16 taps and FP16 accumulation, output projection, residual; with `UP` the up linear
  of the finer level is applied to the block's output in the same kernel, into `up_scratch_`.

Every product is `mma16` of `fused.cuh`: two `mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` on the `sm_75`
image, one `m16n8k16` on the others, same words, one memory layout (R2, R5). FP16 operands, weights, state and
accumulation (R3). No cuBLAS, no `ldmatrix`, no `cp.async`, no FP8 in these kernels.

### Layouts

- **A-FM activation tile.** A tile of 16M tokens by 16S channels is stored as
  `[row tile][k step of 16][lane][4 words]`: word 0 = (token g, channels 2j, 2j+1), word 1 = (token g + 8, same),
  words 2 and 3 the same at channel + 8 (g = lane / 4, j = lane % 4). One 16-byte load per lane is that lane's A
  fragment of a step and the warp's 32 loads are 512 contiguous bytes; the four accumulator tiles of a unit of 32
  output columns are two 16-byte stores. In FP16 an `m16n8` accumulator pair already is half of the next A
  fragment, so there is no permutation of the K axis anywhere and no `ldmatrix` (which `sm_75` has, but which is
  not needed), and no row stride to tune against bank conflicts.
- **Unit-order weights** (`repack_units16`): `[N][K]` FP16 as
  `[unit of 32 rows][k step][column tile pair][lane][tile 0: b0 b1, tile 1: b0 b1]`. One 16-byte load per lane
  holds its B words of two column tiles of one step; a warp reads the weights front to back, 512 contiguous bytes
  per instruction; with R row tiles per job a weight fragment feeds R tiles (4R `mma16`).
- **Keys** per head `[key tile of 8 tokens][lane][step 0: b0 b1, step 1: b0 b1]` (one load, two `mma16`);
  **values** transposed per head `[column tile of 8 channels][token step pair][lane][step: b0 b1]`; the bias table
  is `repack_bias` of `window_e4.cuh` (bias * slope + offset, lane order).
- **Where the two tiles of a window live (`LOC`).** X (state) and T (scratch) are 128 * C bytes each in FP16: 8,
  16, 32 and 64 KB at 64 to 512 channels, so a 256 or 512-channel window does not fit a Turing SM (64 KB) next to
  its keys and values. `LOC` 0: both in shared memory; 1: T in a window-private slot of a global scratch buffer
  (`pair16_scratch_`); 2: both there. Same code and same 16-byte loads either way. 64 channels runs `LOC` 0, 128
  to 512 `LOC` 2 (measured below: `LOC` 2 costs nothing at 128 and is faster than shared memory at 256 on this
  card). Scratch at 1080p: 558 * 32 KB = 17.9 MB (the largest level that uses it).
- **The fold of the encoder block's expand (`IN` 5, switch bit 8).** The window block that follows a down linear
  computes expand(down(p)) on the pooled operand p of C / 2 channels. `expand * down` is computed once at start-up
  (host, double accumulation, stored FP16, `[4C or 512][C / 2]`), and the expand reads p instead of the state: half
  the k steps of the block's largest layer, 12 % of the kernel's MMAs at 64 to 256 channels, 4 % at 512. The down
  linear itself still runs (the state is needed for the residual and for QKV). p is kept in the key and value
  tiles, which are free until the attention. Measured: encoder kernels 0.823 / 0.782 / 0.810 / 0.685 ms to
  0.742 / 0.688 / 0.704 / 0.653 ms (64 / 128 / 256 / 512), 0.31 ms of the frame.

### Registers and shared memory, `sm_75` image (`-Xptxas -v`, final build), and CTAs per SM on Turing

A Turing SM: 64 KB (65 536 bytes) of shared memory, 65 536 registers. Registers are granted per thread rounded up to
a multiple of 8.

| Kernel (default shape) | Threads | Registers | Shared memory | CTAs per SM on Turing (bound) | Warps per SM | On the RTX 5060 (100 KB) |
|---|---|---|---|---|---|---|
| `window_pair16<64>` 8 warps, R 1, RQ 1, RF 1, HC 2, LOC 0 | 256 | 70 to 72 | 32 768 dynamic | 2 (shared memory, exactly 65 536; registers would allow 3) | 16 | 3 |
| `window_pair16<128>` 4 warps, R 2, RQ 1, RF 1, HC 1, LOC 2 | 128 | 76 to 86 | 8 192 | 5 (registers) | 20 | 5 |
| `window_pair16<256>` 4 warps, R 4, RQ 2, RF 2, HC 2, LOC 2 | 128 | 104 to 106; 146 with `IN` 5 | 16 384 | 4 (both); 3 with `IN` 5 (registers) | 16; 12 | same |
| `window_pair16<512>` 8 warps, R 4, RQ 2, RF 1, HC 4, LOC 2 | 256 | 108 | 32 768 | 2 (both) | 16 | 2 |
| `dw16<64>` R 2, U 4 | 256 | 66 to 70 | 32 768 static | 2 (shared memory) | 16 | 3 |
| `dw16<128>` R 2, U 1 | 128 | 72 | 16 384 | 4 (shared memory) | 16 | 6 |
| `dw16<256>` R 2, U 1 | 256 | 68 | 32 768 | 2 (shared memory) | 16 | 3 |
| `dw16<512>` R 1, U 1 | 256 | 68 | 32 768 | 2 (shared memory) | 16 | 3 |

No kernel has a stack frame. On the `sm_80` image the same kernels need 64 to 132 registers and the same shared
memory. Nothing here needs more than a Turing SM has; no `cudaFuncSetAttribute` opt-in is used by the default
shapes (all are at or under 48 KB).

Occupancy matters for these kernels (measured with `NR_MID16_PAD`, which pads the dynamic shared memory): at 64
channels one CTA of four warps per SM costs 1.46 ms against 0.89 ms with three. That is why the 64-channel shape
was chosen under Turing's limit rather than the 5060's: with the SM held to the two CTAs a Turing SM takes, the
eight-warp shape runs 0.810 / 0.889 ms (encoder / decoder) against 0.925 / 1.019 ms for the best four-warp shape;
unconstrained the two are equal (0.750 / 0.814 against 0.748 / 0.811). **None of this is a Turing timing**: it
is the 5060's SM with Turing's CTA count.

## Quality against the PyTorch reference

- `native/compare.py`, 1280x720, four frames (reset, motion, motion, reset), SM75-only DLL: mean 0.035 to 0.038,
  p99 1, **max 1 code** on every frame (the base DLL: 0.034 to 0.037, max 1). Four-image DLL with `NR_FP16=1`:
  mean 0.033 to 0.037, max 1.
- Against the FP16 path of before on the same frames: max 1 code, MSE 3.7e-7 to 4.0e-7.
- `tools/replay/replay.py`, paths `torch,fp16,old@NR_MID16=0`, both in-game sequences, 60 frames each, with
  history (`replay_final/*/report.md`):

| Sequence | new FP16 against torch, frames 1 to 59 | old FP16 against torch | frames 10 to 59, new / old | new against old | max difference, frames 10+ |
|---|---|---|---|---|---|
| `seq-003135` | 6.78e-7 | 6.74e-7 | 4.83e-7 / 4.80e-7 | 2.86e-7 (2.84e-7 on frames 1 to 5, 2.79e-7 on the last 10) | 1 code |
| `seq-004102` | 1.136e-6 | 1.124e-6 | 4.70e-7 / 4.63e-7 | 2.86e-7 (2.87e-7 on frames 1 to 5, 3.13e-7 on the last 10) | 1 code |

  The first frames are higher on both paths alike (2.8e-6 and 8.2e-6 over frames 1 to 5): the engine paths start
  from their own frame 0, as the tool's note says. No drift over a sequence.
- V1 untouched: default path of the four-image DLL bit-identical to `native/out/compact_nr.dll` on the four 720p
  frames; `NR_FP16=1 NR_MID16=0` bit-identical to its `NR_FP16=1`; SM75-only `NR_MID16=0` bit-identical to
  `native/out/compact_nr_sm75.dll`.

## Switches added

| Variable | Effect |
|---|---|
| `NR_MID16` (bit mask, default 31; read at engine creation, FP16 path only) | 1: `window_pair16` and `dw16` instead of the kernels of `fused.cuh` (the other bits need it). 2: pooling + down linear as the window kernel's gather (levels 64 to 512; otherwise `pool2_f16` + cuBLAS as before). 4: the up linear in the `dw16` of the level below (512 to 256 ... 64 to 32; otherwise cuBLAS). 8 (with 2): expand * down. 16: the decoder merge as the window kernel's gather (otherwise `up_merge_quad`). **`NR_MID16=0`: the FP16 path of before, bit for bit** (checked). Masks 1, 3, 7, 19, 23, 31 were each run at 720p: max 1 code from the base |
| `NR_MID16_PAD=n` (diagnostic) | n more bytes of dynamic shared memory per window CTA, to lower the occupancy |
| `NR_MID16_STOP=n` (diagnostic) | `window_pair16` returns after phase n (1 gather and down, 2 feed-forward, 3 attention, 4 projection, 5 feed-forward of the DWConv block, 6 value): phase times by difference. The output is garbage |
| `NR_MID16_FOLD=mask` (diagnostic) | levels whose expand * down is built (bit l) |
| Build: `-DNR_P16_<C>=wrqfhl`, `-DNR_D16_<C>=ru` | launch shapes; `-DNR_M16_ABL=1/2/4`, `-DNR_M16_AHEAD=1`, `-DNR_M16_NORM32=1`: ablations and the dropped variants. The sandbox `compile.cmd` passes `%NR_EXTRA%` to nvcc for this (not needed by the merge) |

The mid16 path is taken when the FP16 path runs (SM75 and SM80 images, `NR_FP16=1`) on the DWConv model, without
`NR_GENERIC` / `NR_DW_GENERIC`. `NR_REG_MAX`, `NR_Q_STATE`, `NR_Q_VALUE` and `NR_STATS` act on the old kernels
only: set `NR_MID16=0` with them.

## What the measurements say (RTX 5060, SM75 image through `NR_ALLOW_NEWER_SM=1`, 1080p)

1. **First port, before any tuning** (R 2 at 64 and 128 in shared memory, 256 and 512 in the global scratch): frame
   36.0 to 27.1 ms (paired -8.98), pair kernels 0.89 / 0.81 / 0.86 / 0.71 ms.
2. **Ablations of that build** (encoder kernels, ms):

   | | 64 | 128 | 256 | 512 |
   |---|---|---|---|---|
   | as built | 0.89 | 0.81 | 0.86 | 0.71 |
   | every unit reads the weights of unit 0 (L1 hits) | 0.62 | 0.60 | 0.85 | 0.65 |
   | constant weights, MMAs kept | 0.39 | 0.38 | 0.76 | 0.59 |
   | no MMA (integer ops), weights read | 0.48 | 0.42 | 0.60 | 0.47 |
   | neither | 0.27 | 0.20 | 0.34 | 0.23 |

   At 64 and 128 channels the weight loads are the larger half and the MMAs the other; at 256 and 512 (tiles in
   global memory) the A-operand loads take the place of the weights. With constant weights the 64-channel kernel
   runs 12.2 M `m16n8k8` in 0.39 ms, 31 M per ms: an `m16n8k8` costs about half an `m16n8k16` on this card.
3. **The `sm_120` image (one `m16n8k16` per step)** runs the same kernels in 0.54 / 0.54 / 0.52 / 0.44 ms: the
   number of MMA instructions counts, and the SM80+ images gain more from this work than the SM75 image
   (frame -11.9 ms against -9.9 ms).
4. **Phase times** (`NR_MID16_STOP`, encoder 64 / 128 / 256 / 512, ms, before the expand fold): gather and down
   0.088 / 0.031 / 0.031 / 0.040; feed-forward 0.23 / 0.26 / 0.29 / 0.20; QKV and attention 0.20 / 0.28 / 0.22 /
   0.22; projection about 0.02; feed-forward of the DWConv block 0.27 / 0.23 / 0.28 / 0.18; value 0.03 to 0.05;
   scatter 0.01 to 0.02. Plain units (projection, value) reach 6 to 10 M `mma16` per ms, the attention phase 4 to
   7 M.
5. **Occupancy**: see the table above. **Job balance** matters more than weight bytes per MMA: QKV with one row
   tile per job (12 jobs for 4 warps) beat two row tiles (6 jobs, uneven) by 0.06 ms at 64 channels, while R 4
   instead of R 2 for every unit of the 128-channel kernel changed nothing (0.80 / 0.83 against 0.81 / 0.78).
6. **`dw16` is bound by memory traffic**, not by its MMAs (removing them changes nothing): 62 MB per launch at 64
   channels.

## Tried and dropped (all at 1080p, SM75-only DLL, `NR_NODES=1`, encoder / decoder kernel in ms)

- **Weights and A fragments read one step ahead** (`NR_M16_AHEAD=1`, the "rows read ahead" of §N11): 64: 0.898 /
  0.894 against 0.893 / 0.855; 256: 0.93 / 0.92 against 0.86 / 0.84 (30 more registers, one CTA less per SM).
- **Tiles in the global scratch at 64 channels** (`LOC` 2): 0.96 / 0.92 against 0.82 / 0.83; T only (`LOC` 1):
  0.94 / 0.87 against 0.79 / 0.81.
- **Tiles in shared memory at 256 channels** (`LOC` 0, 80 KB, does not fit Turing anyway): 0.97 / 0.95 against
  0.86 / 0.84.
- **Two warps per window with R 4 at 64 channels**: 0.95 / 0.99. **Eight warps at 128**: 0.88 / 0.91 against
  0.78 / 0.81.
- **R 4, RQ 4, RF 4, HC 2 at 128** (255 registers): 0.80 / 0.83, no gain. RF 2 at 512: 0.74 / 0.73 against
  0.71 / 0.67. RF 1 at 256: 0.91 / 0.90 against 0.84 / 0.82. HC 2 at 64 with four warps: 0.87 / 0.90 against
  0.82 / 0.83. HC 4 at 256: 0.85 / 0.84, no gain.
- **Squares of the Q and K normalisation in FP16** instead of FP32 (kept: it is what the reference kernel does;
  no measurable time).
- **`dw16` shapes**: 64 channels R 4 U 1 0.209 / 0.273, R 2 U 2 0.173 / 0.215, R 2 U 4 0.160 / 0.198 (kept);
  128 channels R 2 U 2 and R 4 U 1 no better than R 2 U 1; 256 channels R 1 U 1 and R 1 U 2 no better than R 2 U 1.

## A bug found on the way, and a hazard for the merge

`expand * down` first came out wrong in most runs (4 to 8 codes of mean error, different from run to run, and
"fixed" or "broken" for many runs in a row). Cause: a plain `cudaMemcpy` from pageable host memory returns before
the data is on the device, and the legacy default stream does not order with the engine's non-blocking stream, so
`repack_units16` read zeros. Fixed with `cudaMemcpyAsync` on the engine's stream followed by a synchronize
(8 of 8 runs correct with the driver's JIT cache disabled, where 5 of 6 were wrong before). **The same pattern
exists in the engine as it is**: `prepare_layers` uploads `padded` with `cudaMemcpy` and launches `packed32` on
the stream right after (head and lift tables of the V1 path). I did not touch it (V1 must not change) and did not
see it fail; the integrator may want the same two-line fix there.

## What to do next (estimates, not measurements)

1. **Row tiles that lie outside the field are still computed**: 18 % of the tokens at 512 channels at 1080p, 6 %
   at 256 (shifted windows), 3 % at 128, 1.6 % at 64. With the kernels close to MMA-bound on the SM75 image this
   is about 0.2 ms; it needs per-window lists of row tiles and R 2 at 512.
2. **`dw16` with `UP`**: the decoder's state after the block is read by nobody but the up linear, so
   up(state * gain + project(conv)) can be two C to C / 2 products (`up * gain` and `up * project`): a third fewer
   MMAs and no state write. Hundredths.
3. **The level-0 pooling**: the 64-channel encoder kernel spends 0.09 ms reading 35 MB of the 32-channel state to
   pool it. If the `n32` track's last encoder kernel writes the 2x2 average (as `onepass32_e4` MODE 2 does on V1),
   a gather that reads it is four lines in the `IN` 1 / 5 branch.
4. **Values written with one shuffle and a word store** instead of 16 two-byte stores with 8-way bank conflicts
   per row tile, and a slot order with 2-way conflicts. A few percent of the attention phase at 64 and 128.
5. **Shapes per image**: the shape constants are shared by all images. The `sm_80` image (100 KB per SM) could
   run the 5060's best shapes; the host would choose the instantiation by the device's architecture.
6. On a real Turing card: everything. In particular whether the tiles in global memory (128 to 512 channels) hold
   up with Turing's smaller L1, and the 64-channel shape.

## Files

New: `native/mid16.cuh` (668 lines). Changed: `native/engine.cu` only. `swarm/v2/midwin/patch_engine.py` applies
the edits to the pristine file (`engine.cu.orig`, a copy of `native/engine.cu` at `7f4f6c7`) and
`swarm/v2/midwin/engine.diff` is the unified diff (277 lines; the file is not UTF-8, the script works on bytes).
The sandbox's `compile.cmd` has `%NR_EXTRA%` added to the nvcc lines (tuning only).

Regions of `engine.cu` touched (anchors in the pristine file):

| Where | What |
|---|---|
| includes | `#include "mid16.cuh"` after `pair.cuh` |
| `struct Layer` | `uexpand`, `ugrouped`, `umid`, `ucontract`, `uqkv`, `uproject`, `uvalue` (FP16 unit order); `wbias` is reused |
| `initialize`, after `if (!mid_ \|\| !window_mode_) pair_ = 0;` | `NR_MID16`, forced to 0 on the FP8 path and with the generic routes; after `NR_PAIR_PAD`: `NR_MID16_PAD`, `NR_MID16_STOP` |
| `layer()`, after `out.attention_gain` | `repack16` lambda; unit-order copies of expand, grouped, mid, contract, project; after `out.taps = taps;` the value; after `out.bias = ...` the QKV and the bias table. Only when `mid16_ & 1`, not global, 64 channels and more |
| `prepare_resample()`, before `if (!fp8_) return;` | `udown_[l]`, `uup_[l]` (levels 0 to 3) and `expand_down_[l]` (levels 1 to 4, host product) |
| `allocate()`, before `zeros_` | `pair16_scratch_` |
| before `merge_up` | new: `pair16_slot`, `can_pair16`, `launch_pair16`, `launch_dw16`, `pair16_level` |
| `pipeline()`, encoder loop | `down16_pending`; `else if (can_pair16(enc_[l])) pair16_level(...)` after the `can_pair` line; after `pooled_pair = false;` the level's pooling + down is skipped when the next level's window kernel does it |
| `pipeline()`, decoder loop | `pair_merge` also true for the FP16 kernels; `else if (can_pair16(dec_[l])) { up_done = ...; pair16_level(...); }` before the per-block loop |
| members, after `pair_pad_` | `mid16_`, `pair16_pad_`, `pair16_stop_`, `udown_`, `uup_`, `expand_down_`, `pair16_scratch_` |

**Merge hazards.**
- Interfaces with the neighbours are today's: `states_[0]` (32 channels, natural order, FP16) is read by the
  64-channel encoder kernel and `up_scratch_` (FP16 `[pixels][32]`) is written by `dw16<64>` for the level-0
  merge; `states_[4]` in and out of the 1024 level and `up_scratch_` from its up linear are untouched (cuBLAS or
  the `global` track's). If the `n32` track changes the order or format of `states_[0]`, or the `global` track
  the format of `up_scratch_` at 512 channels, the gathers of `IN` 1 / 5 at 64 and `IN` 3 at 512 are the places.
- `dw_a_` is the value field between `window_pair16` and `dw16` (as on V1); `pool_` is no longer written at
  levels 0 to 3 on this path.
- The pipeline edits sit in the same lines as the V1 `can_pair` logic; they are `else if` branches and do not
  change it (V1 output bit-identical, time unchanged).
- Build time on the shared machine: SM75-only DLL 42 to 47 s (the unmodified engine through the same script:
  37 s); four-image DLL 5 min 20 s and 8 min 16 s in two builds (NATIVE §N11 gives 4 min 5 s for the engine as
  it is; not rebuilt here). The DLL files are smaller than before although they hold more kernels (5.1 MB against
  8.9 MB, 31.6 against 35.3 MB): the embedded PTX is stored compressed in these builds; an unmodified engine built
  by the same script is 8.9 MB.

## Left in the sandbox

- `native/out/mid16_sm75.dll`: final SM75-only DLL. `native/out/mid16_multi.dll`: four-image DLL of the same
  sources (all four images compile; default FP8 path and `NR_FP16=1` run and were checked as above).
  `native/out/base_sm75.dll`: copy of `native/out/compact_nr_sm75.dll`, the base of every comparison.
- `logs/`: node tables (`nodes_*.txt`: base, each experiment, final), build logs with `-Xptxas -v`, replay logs,
  the repeat runs of the upload bug (`rep*.txt`). `replay_final/`: the two replay reports and pictures.
- Scripts: `build.sh`, `build4.sh`, `run.sh`, `ab.sh`, `try.sh`, `ref.sh`, `rep.sh`, `cmp.py`, `regs.py`.

Reproduce (Git Bash, repository root):

    sh swarm/v2/midwin/build.sh mid16_sm75.dll -Xptxas -v                      # SM75-only, log in the sandbox
    sh swarm/v2/midwin/ab.sh 14 base_sm75 mid16_sm75                           # interleaved frame time, 1080p
    NR_NODES=1 sh swarm/v2/midwin/run.sh mid16_sm75.dll                        # node table
    sh swarm/v2/midwin/run.sh mid16_sm75.dll 1280 720 4 "--dump out/x.npz" && sh swarm/v2/midwin/ref.sh x.npz
    .venv/Scripts/python.exe tools/replay/replay.py native/out/seq/seq-003135 <out> \
        --paths "torch,fp16,old@NR_MID16=0" --engine-env NR_ALLOW_NEWER_SM=1 --dll swarm/v2/midwin/native/out/mid16_sm75.dll

Not measured: anything on a Turing or an RTX 30 card. The ledger (`docs/measurements/README.md`) was not edited
(outside the sandbox): the rows to append are the "Result" table above.
