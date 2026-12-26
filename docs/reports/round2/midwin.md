# Round two, stage "midwin": the 64 to 512 channel levels

Date 2026-12-22. Sandbox `swarm/r2/midwin/`; nothing outside it was written.

All measurements: RTX 5060 Laptop GPU (SM 12.0, driver 621.47), DWConv model `native/out/model_dwconv.fp16` (with
its `.gcal`), V1 FP8 default path, 1920x1080 (padded 1920x1152) unless stated, `smoke.py` under `tools/gpu.sh`.
"Frame" is the GPU median of the CUDA graph over 24 frames (reset, 22 motion frames, reset). Three other agents
were building on the same CPU; the GPU was locked for each run.

## Result

| | Base (`out/compact_nr_base.dll`) | This copy (`out/compact_nr.dll`, four images) |
|---|---|---|
| Frame, 1080p, five interleaved rounds | 10.675, 10.646, 10.670, 10.659, 10.652 (median **10.659 ms**) | 9.951, 9.964, 9.972, 9.976, 9.963 (median **9.964 ms**) |
| Graph nodes in this stage | 37 | 18 |
| Sum of this stage's nodes, hot (`NR_NODES=1`) | 3.67 and 3.75 ms (two runs) | 2.90 and 2.98 ms (two runs; 2.82 to 2.92 in four runs of earlier builds: this measure moves by 0.1 ms between runs, the frame median by 0.03) |
| 1280x720, one run of 6 frames | 5.782 ms | 5.440 ms |
| 2560x1440, one run of 6 frames | 18.066 ms | 16.561 ms |
| 1000x600, one run of 6 frames | 4.235 ms | 4.035 ms |
| 64x64, one run of 6 frames | 2.049 ms | 2.041 ms |

Gain at 1080p: **0.70 ms** per frame (spread between repeats 0.03 ms).

**The output is bit-identical to the base DLL**: the six real frames at 1080p, and every frame of the smoke
sequence (reset, four motion frames, reset) at 1920x1080, 1280x720, 2560x1440, 1000x600 and 64x64. All changes
are reorganisations of the same arithmetic. At 322x194 base and new differ on the first five frames, and so do
two runs of the base DLL: this is the run-to-run non-determinism at small sizes that round one already reported
(three runs each: base run 2 = new runs 1 and 2, base run 3 = new run 3, bit for bit).

## What changed

Per level of 64 to 512 channels the frame ran, in the base: `pool_down_e4`, `window_cta_e4`, `ffn_g`, `dw_g`
going down, and `up_linear_e4`, `up_merge_quad`, `window_cta_e4`, `ffn_g`, `dw_g` going up: nine kernels. It now
runs four: two going down, two going up.

    down:  window_pair_e4 [pool 2x2 + down linear -> window block -> feed-forward + value]   dw_g [conv + project]
    up:    window_pair_e4 [merge of the up linear  -> window block -> feed-forward + value]  dw_g [conv + project + up linear]

1. **`window_pair_e4`** (new file `native/pair.cuh`). `window_cta_e4` with stages before and after, on the tile
   the CTA already holds:
   - tail: the feed-forward, residual and value projection of the DWConv block that follows (was `ffn_g`). The
     state and the value field are scattered together. Weights of those layers are repacked into the window
     kernel's unit order (`Layer::wexpand` ... `wvalue`).
   - head, encoder (`IN` = 1, 2): the window's 64 tokens are the 2x2 average of the finer level followed by the
     down linear (two E4M3 terms, as `pool_down_e4`), computed in the CTA. `IN` = 2 is the 32 to 64 channel step
     (FP16 source, two-term operand).
   - head, decoder (`IN` = 3): the gather computes `skip * gain + bilinear(up linear)` itself, the arithmetic of
     `up_merge_quad<true>` in the same order.
   - `RQ`, the row tiles per QKV job, is a separate shape parameter (tested, the default equals R).
2. **`dw_g`** (`native/mid.cuh`):
   - `UP = 1`: the up linear of the next finer level (C to C/2, two terms, fragment-major weights through
     `batchr`) is applied to the block's output and staged in the convolution tile.
   - The tap loop is a sliding window: a lane walks a run of consecutive pixels and keeps the converted values of
     the two columns it has read, so a pixel costs 3 loads and 6 conversions instead of 9 and 18. Taps outside
     the field enter the sum as zeros, which is exact. The loop is unrolled.
   - Shapes: 64 channels R = 2, U = 2 (was 1, 2); 128 channels R = 2 (was 1): runs of 8 pixels instead of 4.
3. **`pool_down_e4`, `up_linear_e4`** (`native/resample.cuh`): optional fragment-major weights (`batch4f`),
   used for the two launches that remain, into and out of the 1024-channel level.
4. `native/window_e4.cuh`: bench-only ablation macro `NR_WIN_ABL` in `unit_mma` (no effect unless defined).

### `engine.cu` (Latin-1 and CRLF preserved; 126 changed lines, no line moved)

- `#include "pair.cuh"`; `Layer::wvalue`; members `pair_`, `wdown_`, `wdown2_`, `fup_`, `fdown_last_`.
- `initialize`: `NR_PAIR`. `layer()`: unit-order repack of the DWConv block's feed-forward and value weights.
  `prepare_resample()`: unit-order down weights (both terms), fragment-major up weights and last down weights.
- `launch_dw` takes an optional up linear; `launch_down` / `launch_up`: the fragment-major form at the last level.
- New `launch_pair`, `can_pair`, `pair_level`.
- `pipeline()`: `down_pending` / `up_done` / `pair_merge`; the old launches stay in the `else` branches.

| `NR_PAIR` bit (default 31) | Effect |
|---|---|
| 1 | DWConv block's feed-forward and value in the window kernel |
| 2 | pooling + down linear in the next level's window kernel (needs 1) |
| 4 | up linear in the DWConv kernel of the level below (needs 1) |
| 8 | fragment-major weights in the down and up linears of the 1024-channel level |
| 16 | decoder merge as the gather of the window kernel (needs 1) |

`NR_PAIR=0` runs the base launches (with the new tap loop): bit-identical to the base DLL, 10.56 ms.
Blocks with two-term weights (`NR_FP8_TERMS=2`, `3`) and `NR_WINDOW=0`, `NR_MID=0`, `NR_WINDOW_SKIP` fall back
to the old kernels by themselves. Checked that these run at 1080p (8 frames each, single runs):
`NR_FP8_TERMS=0` 9.78 ms, `=2` 12.40, `=3` 19.16, `NR_FP16=1` 35.52, `NR_WINDOW=0` 15.27, `NR_MID=0` 13.00,
`NR_RS_TERMS=0` 10.09, `NR_RS_OLD=31` 12.99, `NR_FP8_MIN=64` 19.46, `NR_RS_OLD=4`, `8`, `16` 10.09 to 10.23.

## Measurements behind each step

Frame medians at 1080p, new and old interleaved, at least three rounds unless marked.

| Step | Before | After |
|---|---|---|
| Tail + pooled head + up linear in `dw_g` (first build), 1 round | 10.663 | 10.225 |
| ... each alone, same DLL, single runs of 8 frames: none / tail / + down / + up | 10.60 | 10.44 / 10.31 / 10.21 |
| Fragment-major weights at the 1024 boundary (nodes: `pool_down_e4<512>` 0.069 to 0.030 ms, `up_linear_e4<1024>` 0.067 to 0.030 ms) | 10.30 (1 run) | 10.23 |
| Decoder merge in the gather, 3 rounds | 10.229, 10.179, 10.233 | 10.080, 10.131, 10.135 |
| Sliding-window taps, 3 rounds | 10.097, 10.086, 10.070 | 10.022, 10.021, 10.014 |
| `dw_g` shapes 64: R2 U2, 128: R2, 2 rounds | 10.022, 10.023 | 10.007, 10.012 |
| Tap loop unrolled, 6 rounds | 10.018, 9.995, 10.033, 10.009, 10.038, 10.011 | 9.924, 9.944, 9.974, 9.946, 9.945, 9.954 |

Nodes of this stage, hot, ms (`NR_NODES=1`; one run each, `work/nodes_base.txt` and `work/nodes_final.txt`; the
measure has 0.02 to 0.05 ms of noise per node, so only the sums and the frame medians are used as evidence):

| Level | Base: pool+down, window, ffn, dw / up, merge, window, ffn, dw | Now: pair, dw / pair, dw+up |
|---|---|---|
| 64 | 0.119, 0.177, 0.115, 0.116 / 0.049, 0.027, 0.178, 0.122, 0.103 | 0.360, 0.097 / 0.294, 0.106 |
| 128 | 0.051, 0.170, 0.130, 0.074 / 0.064, 0.014, 0.169, 0.126, 0.083 | 0.271, 0.072 / 0.250, 0.088 |
| 256 | 0.064, 0.170, 0.135, 0.066 / 0.062, 0.008, 0.177, 0.134, 0.066 | 0.272, 0.056 / 0.266, 0.078 |
| 512 | 0.065, 0.159, 0.104, 0.053 / 0.066, 0.005, 0.158, 0.103, 0.053 | 0.239, 0.035 / 0.274, 0.065 |
| 1024 boundary | 0.068 (down), 0.067 (up) | 0.029, 0.047 |

`NR_PROFILE=8` of the final DLL (11.20 ms with a synchronize per stage): pair kernels 0.38, 0.30, 0.29, 0.30
going down and 0.35, 0.31, 0.32, 0.28 going up; `dw_g` 0.11, 0.08, 0.06, 0.05 and 0.15, 0.10, 0.09, 0.07; the
two boundary linears 0.04 each.

### What bounds the pair kernel

Ablation builds (`-DNR_WIN_ABL`), decoder pair kernels, hot node times in ms:

| C | Full | MMAs replaced by adds | Weights constant (no B loads) | Both |
|---|---|---|---|---|
| 64 | 0.279 | 0.198 | 0.236 | 0.120 |
| 128 | 0.246 | 0.166 | 0.196 | 0.100 |
| 256 | 0.245 | 0.141 | 0.189 | 0.070 |
| 512 | 0.220 | 0.152 | 0.190 | 0.082 |

Three costs of similar size that overlap: the MMAs, the weight loads, and everything else (gather, scatter,
`ldmatrix`, SiLU and conversion epilogues, attention bookkeeping). None of them alone is the bound, which is why
the attempts below that attack one of them did not pay.

## Quality

Reference: `native/out/examples_swarm/reference_fp16/`. Six real frames (pairs 1950, 24900, 47250, 70650, 93600,
116850, `curr.jpg`, no history), 1080p, `tools/run_frame.py`, 8-bit outputs.

| | MSE (0 to 1) per frame | Mean abs. difference | Mean signed |
|---|---|---|---|
| Base | 3.48e-4, 2.75e-4, 3.33e-4, 2.47e-4, 2.14e-4, 1.93e-4 | 2.87 to 3.71 codes | -1.27 to -3.47 |
| This copy | the same six numbers | the same | the same |
| This copy against base | 0 on all six (maximum difference 0 codes) | 0 | 0 |

Looked at with the Read tool (`examples/`): frame 93600, FP16 reference left and new right at half size (no seam
at the split); the darkest 256x256 block of that frame, FP16 left and new right, amplified 8 times (the blocks
visible there are the JPEG source's and are the same on both sides; the new side is slightly darker and redder,
which is the known FP8 shift of the base); the difference against FP16 times 8 for frame 1950 (follows the image
content, no grid). Squared error against FP16 by pixel phase modulo 8 is flat (22.5 to 22.9 on frame 1950, 13.9
to 14.0 on frame 93600).

## Tried and dropped (all measured here, 1080p)

| Attempt | Result |
|---|---|
| Not writing the state in `dw_g<UP>` (nothing reads it afterwards) | Frame 10.231 against 10.20 with the write (3 rounds); later, for 64, 128 and 512 only: 10.010 against 10.016 (4 rounds). No gain; the write stays |
| Row tiles that lie wholly outside the field skipped in the pair kernel (18 % of the tokens at 512 channels; keys and values zeroed instead) | 10.080 against 10.087 (4 rounds); node of the 512-channel decoder kernel 0.2255 against 0.2238 ms. No gain. Kept as `work/pair_v5_tileskip.cuh`, not in the tree |
| Pair kernel shapes (warps, R, RQ, HC), node times of the decoder kernels | 64: 4/2/2/1 (kept) 0.279; HC = 2 0.283; RQ = 1 0.287; R = 1 0.330. 128: 4/2/2/2 (kept) 0.246; HC = 4 0.306; R = 4 0.258; 8 warps 0.300. 256: 4/4/4/2 (kept) 0.245; R = 2 0.237 (frame: no difference, 10.217 against 10.225); 8 warps 0.274; HC = 4 0.298. 512: 8/4/4/4 (kept) 0.220; RQ = 2 0.220; RQ = 1 0.235; R = 2 0.222 |
| Weights read once per window at 64 and 128 channels (R = 4), to halve the weight stream | Frame 10.16 (64: 2 warps, 128: R = 4, RQ = 2), 10.30, 10.35 (64: 4 warps with two idle) against 10.085. Worse |
| L1 carve-out for the 64-channel pair kernel (`cudaFuncAttributePreferredSharedMemoryCarveout` 40, 50, 60, 75 %) | 10.32 to 10.34 against 10.35 in the same build: nothing. 25 %: 11.41 |
| `dw_g<512>` with 16 warps per unit | 10.220 to 10.244 against 10.204 to 10.217 with 8 |
| Up linear in `dw_g` split across two warps per column batch | no difference (10.204 to 10.217 against 10.199 to 10.240) |
| `dw_g` shapes 64: R4 U1 with 128: R4; 64: R2 U1 with 128: R2 U2 | 10.09 to 10.10 and 10.03 to 10.06 against 10.022 |
| Tap loads made unconditional (address clamped, value selected) | 9.95 to 10.14 alone, 9.97 to 10.00 with the unrolled loop, against 9.92 to 9.97 for the unrolled loop alone |

Not built: a `dw_g` on 2D tiles that computes the value projection itself with a halo (removes the value field).
It only saves traffic, and removing a whole state write per decoder level was measured to gain nothing.

## What remains in this stage

About 2.9 ms hot in 18 nodes: the eight pair kernels 2.1 to 2.2 ms, the eight `dw_g` 0.60 ms, the two boundary
linears 0.06 to 0.08 ms.

1. **Pair kernels.** No single bound (table above). What is left is instruction count per CTA: per unit and row
   tile, 8 to 32 MMAs stand against about 60 FP16 instructions of epilogue (scale, SiLU, conversion) and the
   `ldmatrix` reloads of the A fragments for every unit. Candidates, none measured: A fragments of a job held in
   registers across its units at 64 and 128 channels; V computed transposed (4 word stores instead of 16 byte
   stores per row tile). A few percent each by round one's estimate.
2. **512 channels**: 40 windows on 26 SMs at one CTA per SM. Skipping the padding did not help, because every
   CTA still streams the block's 2.9 MB of weights; a real gain needs the weights shared between windows, which
   does not fit 100 KB of shared memory per SM.
3. **`dw_g` at 64 and 128 channels** (0.39 ms): seven waves of CTAs whose time is the latency of their tap loads.
   Unrolling the run (loads issued ahead) was worth 0.07 ms; staging the value rows of a unit in shared memory
   as FP16 with contiguous loads (one conversion per value instead of six per pixel) fits at 64 and 128 channels
   and was not tried.
4. The two linears at the 1024-channel boundary are 0.03 ms each for 139 K MMAs; they could become stages of the
   global agent's first and last kernels.

## For the integrator

- New file: `native/pair.cuh` (needs `window_e4.cuh`, `mid.cuh` and `resample.cuh` before it; `engine.cu`
  includes it after `mid.cuh`).
- Changed: `native/mid.cuh` (`dw_g` gets a template parameter `UP` and two trailing arguments `QW up, Half* low`;
  its tap loop; `MidShape::dw_r`, `dw_u` through `NR_DWS_<C>`), `native/resample.cuh` (trailing template
  parameter `FM` on `pool_down_e4` and `up_linear_e4`, default 0, and a forward declaration of `batch4f`),
  `native/window_e4.cuh` (`NR_WIN_ABL` only), `native/engine.cu` (list above).
- `window_pair_e4` duplicates the attention section of `window_cta_e4`, which is still the kernel of
  `NR_PAIR=0`, `NR_WINDOW_BENCH` and of levels that cannot be paired.
- The 32-channel side is untouched but two buffers changed producer: `states_[1]` (64 channels) is no longer
  written by `pool_down_e4<32>` but by the 64-channel pair kernel, which reads `states_[0]` (FP16, 32 channels)
  itself; `up_scratch_` for the 32-channel decoder merge is written by `dw_g<64, UP>`. If the 32-channel agent
  changed what `states_[0]` holds after `encoder.0.1` or what it expects in `up_scratch_`, `launch_pair` (head 1)
  and `launch_dw` (up) are the places.
- The global agent's side: `pool_down_e4<512, ..., FM>` still writes FP16 into `states_[5]` and
  `up_linear_e4<1024, IN16, ..., FM>` still reads FP16 from it; only their weight layout changed.
- The four-image build passes (`build.ps1`); `out/compact_nr.dll` is that build with the default path as
  described. The SM89 image compiles and was not run. The older images and `NR_FP16=1` are unchanged apart from
  compiling the new kernels to empty bodies.

## Files

- `swarm/r2/midwin/native/pair.cuh` (new), `mid.cuh`, `resample.cuh`, `window_e4.cuh`, `engine.cu` (edited)
- `swarm/r2/midwin/native/out/compact_nr.dll` (four images)
- `swarm/r2/midwin/work/`: `rep.py` (byte-preserving patches), `build.sh`, `shape.sh`, `t.sh`, `ab.sh`,
  `nodes.sh`, `quality.sh`, `mse.py`; node logs `nodes_*.txt` (`nodes_base.txt`, `nodes_final.txt`,
  `nodes_final_run1.txt`, ablations
  `nodes_abl1..4.txt`, shape sweeps `nodes_s_*.txt`); `pair_v5_tileskip.cuh`
- `swarm/r2/midwin/quality/base`, `quality/final`: outputs of the six frames
- `swarm/r2/midwin/examples/`: the images looked at
