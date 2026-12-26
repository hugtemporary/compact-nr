# Swarm stage "window": window-attention blocks of 64 to 512 channels

Date 2026-12-22. Machine A of the ledger: RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 100 KB shared memory per SM,
32 MB L2), driver 621.47. Model: DWConv (`native/out/model_dwconv.fp16`). Path: V1 FP8 default, multi-architecture
DLL running its SM120 image. Everything below was measured here, under `tools/gpu.sh`.

## Result

| Measure (1920x1080) | Base DLL | This copy |
|---|---|---|
| Whole frame, CUDA graph, GPU median of 24 frames, back to back three times | 31.52, 31.48, 31.81 ms | 25.76, 25.80, 25.68 ms |
| The eight window blocks (feed-forward + attention), in the graph, by difference with `NR_WINDOW_SKIP=1` (24.24 ms) | 7.2 ms | 1.5 ms |
| The eight window blocks alone, 200 runs each back to back (`NR_WINDOW_BENCH=200`) | 6.90 ms | 1.37 ms |
| Same, `NR_PROFILE=1` (synchronize per stage) | 6.05 attention + 1.96 feed-forward = 8.01 ms | 1.55 ms |
| 1280x720, whole frame, 24 frames, twice | 15.99, 15.94 ms | 12.75, 12.74 ms |

Per block, alone (`NR_WINDOW_BENCH=200`, ms): 64 channels 1.29 -> 0.19, 128 channels 0.83 -> 0.16, 256 channels
0.66 -> 0.17, 512 channels 0.65 -> 0.155.

Quality, six real frames at 1080p (`pair_000000001950/pair_*/curr.jpg`, frames 1950, 24900, 47250, 70650, 93600,
116850, no history), 8-bit outputs, reference = base DLL with `NR_FP16=1`:

| | MSE (0 to 1) against FP16 | Mean abs difference | Mean signed |
|---|---|---|---|
| Base FP8 | 3.01e-4, 2.56e-4, 2.42e-4, 2.81e-4, 1.96e-4, 1.70e-4 | 2.57 to 3.64 codes | -1.20 to -3.24 |
| This copy | 3.17e-4, 2.58e-4, 2.50e-4, 2.92e-4, 1.95e-4, 1.73e-4 | 2.61 to 3.74 codes | -1.25 to -3.23 |

This copy against base FP8: MSE 0.9e-5 to 1.5e-5, mean abs 0.52 to 0.67 codes, max 9 to 16 codes. Split images
looked at (`quality/final/*_ref_left_new_right.png`, `*_seam_crop_2x.png`, `*_diff_x8.png`, frames 1950 and 93600):
no tile seam, no banding, nothing on the 8-pixel window grid. The squared error by pixel phase modulo 8 and
modulo 32 is flat and the same shape as the base FP8's (20.3 to 21.0 against 19.2 to 20.0 on frame 1950).

All four images (sm_75, sm_80, sm_89, sm_120) build with `build.ps1`; `out/compact_nr.dll` is that build. The
new kernel only exists on the SM89 and SM120 images (`NR_HAS_E4`); the SM75 and SM80 images and the FP16 path are
unchanged. The SM89 image compiles but cannot be run here.

## What changed

One new file, `native/window_e4.cuh`, and local additions to `native/engine.cu`. Nothing else is touched.

`window_cta_e4<C, WARPS, R, HC>`: one kernel per window block, one CTA per shifted window. It replaces
`ffn_e4` + `window_head_e4` (one CTA per window and head, FP16 `tile_attention32`) + `project_scatter_e4`.

- Every product is `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` with FP16 accumulation: feed-forward,
  QKV, Q.K, P.V, projection. Q is normalised and scaled by the temperature, K is normalised and scaled by 16 (the
  accumulator is scaled back in the same fma that adds the bias), P is scaled by 64 before the E4M3 conversion
  (a uniform weight 1/64 is the smallest normal E4M3 number; the P.V accumulator stays under 64 * 448).
- The state is gathered once and scattered once per block (16 bytes per thread, 512 contiguous bytes per warp
  wherever the pixels are neighbours). No intermediate goes to global memory.
- Weights are read once per window. A unit is 32 output columns; one warp computes it for R row tiles from a
  single pass over its weights. Units are dealt to the CTA's warps; activations cross layers through two shared
  E4M3 tiles (ldmatrix in, fragment words out). The grouped expansion (128 or 256 wide) stays in registers.
- Weights are repacked at load (`repack_units`) in the order a warp consumes them: one 16-byte load per lane is
  its B words of two k steps, 512 contiguous bytes per warp.
- Shared tiles have a row stride of 16 mod 128 bytes (C + 16, 32 * HC + 16, 80).
- Everything in shared memory is in fragment order (the order `to_fragment` produces), so a residual is one
  ldmatrix and four word stores; keys, values and the bias table (`repack_bias`, with the weight function's slope
  and offset folded in) are one 8 or 16-byte load per lane.
- Shapes (warps per window, row tiles per job, heads per chunk), tuned by measurement: 64 channels 4/2/1,
  128 channels 4/2/2, 256 channels 4/4/2, 512 channels 8/4/4. Shared memory per CTA: 16, 29, 45 and 87 KB (the
  512-channel kernel uses `cudaFuncAttributeMaxDynamicSharedMemorySize`).

`engine.cu`: include; `Layer` gets `wexpand, wgrouped, wmid, wcontract, wqkv, wproject, wbias`; `repack()`;
the repack calls at the end of `layer()` for window layers; `launch_window_cta`; the branch in `transform()`;
`bench_windows` and its call in `warm()`; three members. Switches:

| Variable | Effect |
|---|---|
| `NR_WINDOW=0` | The three kernels of NATIVE N9, as in the base |
| `NR_WINDOW_SKIP=1` or `=c` | Diagnostic: the window blocks (all, or those of c channels) do nothing |
| `NR_WINDOW_BENCH=n` | Diagnostic: each window block alone n times, mean time per block on stderr |

Blocks whose weights have two E4M3 terms (`NR_FP8_TERMS=2` for the 64-channel level, `=3` everywhere) keep the
three base kernels: the new kernel is one-term only. Default settings give one term at 64 to 512 channels.
Checked that these still run: `NR_FP8_TERMS=0` 24.3 ms, `=2` 29.1 ms, `=3` 41.5 ms, `NR_FP8_MIN=64` 28.1 ms,
`NR_FP16=1` 39.3 ms, `NR_WINDOW=0` 31.4 ms (8 frames each, 1080p). Other sizes, base -> this copy, 8 frames:
64x64 and 320x192 5.45 -> 3.97 ms, 1000x600 11.75 -> 9.07 ms, 2560x1440 52.65 -> 43.59 ms.

Tools left in `swarm/window/`: `dev.sh` + `compile_dev.cmd` (SM120-only build in 75 s, to
`out/compact_nr_dev.dll`; the four-image build is `build.ps1`), `t.sh` (one timing under the lock), `shape.sh`
(tuning build with `-DNR_WS_<C>=<warps*100 + rows*10 + heads>` and benchmark), `quality.sh`, `mse.py`, `split.py`,
`devq.py` (device attributes). `quality/` holds the reference, base FP8 and final outputs.

## How it got there (each step measured, 1080p, eight window blocks)

Times are the eight blocks alone (`NR_WINDOW_BENCH=200`) unless marked "graph" (difference of frame medians).

| Step | Eight blocks |
|---|---|
| Base: `ffn_e4`, `window_head_e4` with FP16 `tile_attention32`, `project_scatter_e4` | 6.89 ms (graph 7.2) |
| 1. One kernel per window, E4M3 Q.K and P.V, each warp owns 16 tokens and chains in registers (`window_block_e4`, since removed) | 4.10 ms (graph 4.6) |
| 2. Weights once per window: units over R row tiles, activations through shared tiles | 2.83 ms |
| 3. Weights repacked for 16-byte lane loads | 2.31 ms |
| 4. Shared tile strides 16 mod 128 | 1.70 ms |
| 5. Shapes re-tuned | 1.50 ms |
| 6. Fragment order in shared memory, 16-byte gather and scatter, keys, values and bias in lane order | 1.37 ms (graph 1.5) |

Findings behind the steps:

- **Step 1 is bit-identical to steps 2 to 5** on the six frames (same arithmetic, different schedule). Step 6
  changes the k order inside the MMA and the rounding of the bias: 1e-5 MSE between the two, no change against
  FP16.
- **The weight stream from L2 bounded step 1.** With every weight read aliased to one L1 line the eight blocks
  took 1.3 ms instead of 4.6 (graph). Each 16-token warp streamed the block's whole weight set (0.6 MB at 256
  channels, 1.8 MB at 512). Every level moved 80 to 95 MB of weights per block: weights grow as C squared and
  tokens shrink as 1 / C squared, which is why all four levels cost about the same.
- **Two 4-byte loads per column tile and step, each touching 8 rows, cost more than the MMAs.** After step 2 the
  kernel took the same time with every MMA replaced by an add and the weights in L1 (1.80 against 1.79 ms).
- **Bank conflicts.** A tile with a row stride that is a multiple of 128 bytes puts the 16 rows of an ldmatrix on
  the same banks. Padding the stride by 16 bytes took 2.31 to 1.70 ms. Removing the ldmatrix loads altogether had
  been worth 32 % of the feed-forward phase before the padding and 9 % of the block after it.
- After step 5, replacing every MMA by an add saves 0.37 ms of 1.50: the tensor cores are now the largest single
  cost (10.4 M `m16n8k32` MMAs for the eight blocks). Gather, scatter and launch are 0.28 ms; at 64 and 128
  channels that is the state's read and write at the card's bandwidth.
- More warps per window is not faster: 8 warps at 256 channels 0.220 ms against 0.173 ms with 4 (two CTAs per
  SM either way); 2 warps at 64 channels 0.27 against 0.23.

## Tried and dropped

- `window_block_e4` (step 1): superseded, removed to keep the build short (it added 20 kernel instances).
- 16 warps per window at 512 channels: "too many resources requested for launch" (more than 128 registers per
  thread), with R = 4 and with R = 2.
- R = 2 at 512 channels (weights read twice per window): 0.417 ms against 0.339 before step 3, 0.153 against 0.153
  after step 6. The weight stream no longer matters there.
- Larger attention chunks at 256 and 512 channels (HC = 8): no gain (0.342 against 0.345, 0.335 against 0.339), and
  after the padding HC = 8 no longer fits 100 KB at 512 channels.
- Not tried: hoisting the A fragments of a group job into registers at 64 and 128 channels (the ldmatrix loads are
  9 % of the block); computing V transposed directly (weights as A, the state tile as B) to replace 16 byte
  stores per row tile by 4 word stores.

## For the integrator and the other stages

1. **The same three defects are in `ffn_e4`, `dw_project_e4` and `project_to_tile` (`fp8.cuh`)**, which the
   DWConv blocks of 64 to 512 channels still use: weights re-read from L2 by every 16-token warp, two row-major
   4-byte loads per column tile and step, and shared tiles with a stride of C bytes (a multiple of 128 from 128
   channels up). `NR_PROFILE` gives those kernels 3.99 ms here. `unit_mma`, `repack_units`, `store_fragment` and
   `residual_store` in `window_e4.cuh` can be reused as they are for a pointwise CTA of 64 rows.
2. **The window block is followed by a DWConv block at every level** (phases 0 and 2 are window, 1 and 3 DWConv).
   Its feed-forward and value projection are pointwise and could run in the window kernel on the tile it already
   holds, before the scatter: one kernel and one state pass less per level and block. Not done: it crosses into
   the DWConv stage.
3. **The base engine is not deterministic from run to run at 320x192** with the smoke sequence (reset, motion,
   reset): outputs of the base DLL differ between identical runs by up to 64 codes on the first frames (2 of 7
   repeats with FP8, 6 of 7 with `NR_FP16=1`); the last, reset, frame is always identical. Same behaviour with
   this copy. At 1080p on the real frames (single reset frame) every repeat was bit-identical. Not investigated.
4. Merge surface: `window_e4.cuh` is new; the `engine.cu` additions are the ones listed above and do not move
   existing code. `window_e4.cuh` needs `QW`, `mma32`, `load_fragment8`, `to_fragment`, `finish`, `both`, `scaled`
   from `fp8.cuh` and `window_pixel`, `Windows` from `attention.cuh`, unchanged.

## What remains in this stage

About 1.4 ms for eight blocks. Of that roughly 0.37 ms is the MMAs themselves, 0.28 ms gather, scatter and launch,
and the rest loads, stores and epilogues.

- Fusing the following DWConv block's feed-forward and value projection into this kernel (item 2 above) removes a
  gather or scatter per block and a kernel launch: the largest remaining item, shared with the DWConv stage.
- A-fragment hoisting at 64 and 128 channels and the transposed V unit: a few percent each.
- 512 channels runs 40 windows on 26 SMs at one CTA per SM (87 KB), so two waves; a kernel under 50 KB per CTA
  would need the state tile and the scratch tile not to be live together.
- Windows on the field edge of the shifted phases are computed in full, padding tokens included (40 windows for
  2160 tokens at 512 channels, 18 % padding).
- Two-term weights are not supported by the new kernel (only reachable through `NR_FP8_TERMS=2` or `3`).
