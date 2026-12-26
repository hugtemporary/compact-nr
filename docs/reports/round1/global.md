# Swarm report: global blocks (1024 channels)

Stage owner: agent `global`. Sandbox: `swarm/global/`. Date: 2026-12-22.
All numbers: RTX 5060 Laptop GPU (Blackwell, SM 12.0, 26 SMs, 32 MB L2), driver 621.47, DWConv model
(`native/out/model_dwconv.fp16`), 1920x1080 (padded 1920x1152, 540 global tokens), V1 FP8 path, SM120 image of the
four-image DLL, `smoke.py --frames 24`, GPU median, every run through `tools/gpu.sh`.

## Result

| | Base DLL | This copy |
|---|---|---|
| Whole frame, CUDA graph (three back-to-back pairs) | 32.01, 31.55, 31.43 ms | 28.64, 28.94, 28.79 ms |
| Same, earlier series | 31.58, 31.55, 31.52 ms | 28.64, 28.66, 28.76 ms |
| Frame with the global blocks left out (`NR_GLOBAL_SKIP=1`) | — | 26.76, 26.87, 26.69 ms |
| **Global stage inside the graph** (frame minus skip, medians) | **4.79 ms** | **2.03 ms** |
| `NR_PROFILE=1`, global ffn + attention (one pass, synchronize per stage) | 2.04 + 3.73 ms (2.48 + 5.67 on another run) | 1.32 + 0.98 ms |
| 2560x1440, 4 frames | 53.3 ms | 46.9 ms |
| 1280x720, 4 frames | — | 14.9 ms |

The 9.3 ms of NATIVE §N9 for this stage is the per-stage-synchronize figure; inside the graph the cuBLAS route
cost 4.8 ms. It now costs 2.0 ms: **2.8 ms off the frame**.

## What changed

The eight 1024-channel blocks no longer use cuBLAS on the FP8 path (SM89+ images). Per block, five kernels instead
of about 28 launches (three cuBLAS GEMMs, two batched GEMMs times five query chunks, and the elementwise kernels):

1. `global_gemm_e4<…, GLOBAL_EXPAND>` 1024 -> 4096, SiLU, E4M3 hidden
2. `global_gemm_e4<…, GLOBAL_CONTRACT>` 4096 -> 1024, residual into the FP16 state, E4M3 image of the state
3. `global_gemm_e4<…, GLOBAL_QKV>` 1024 -> 3072, with the per-head normalization of Q and K and the
   temperature in the epilogue; writes Q, K, V as E4M3
4. `global_attention_e4` Q.K, weights, P.V for one head, 32 queries per warp
5. `global_gemm_e4<…, GLOBAL_PROJECT>` 1024 -> 1024, residual

All MMAs are `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`, FP16 accumulation, inline PTX (`mma32` of
`fp8.cuh`). No cuBLAS, no generic code.

### `global_gemm_e4` (new file `native/global.cuh`)

- Tiled GEMM. A CTA of 8 warps (2 x 4) covers 64 rows by 128 columns; each warp holds 2 x 4 accumulator tiles
  (32 rows by 32 columns) in registers.
- B operand staging: 64 bytes of k of the CTA's 64 A rows and 128 weight rows are copied to shared memory with
  `cp.async` (16-byte, coalesced), in two buffers, so the next chunk arrives while the MMAs run on the current
  one; one barrier per chunk. Operands reach the MMA through `ldmatrix.x4`: one for an A fragment, one for two
  B fragments. Shared-memory rows are skewed by 16 bytes so the eight rows of an `ldmatrix` fall in different
  banks. 30.7 KB per CTA, three CTAs per SM.
- Row tiles past the last token are skipped per warp; rows past it are never written.
- Epilogues are fused. Every E4M3 activation is written with its columns in the fragment order of `fp8.cuh`
  (0 1 8 9 | 2 3 10 11 | …), so two neighbouring accumulator tiles go out as one 32-bit store; the K axis of the
  four weight tensors is permuted to match at quantization. Q and K share that order (a dot product does not
  care); V is written transposed (it is the B operand of P.V) with its tokens in fragment order.
- The residual state stays FP16 in global memory (it is 1 MB; no precision is given up on the residual stream);
  an E4M3 image is kept beside it as the A operand of `expand` and `qkv`. `states_[5]` is FP16 on entry and on
  exit, so the `down`/`up` linears of the resampling stage see no change of interface.

### `global_attention_e4`

- E4M3 Q, K, V; one CTA per head and 128 queries, 4 warps, each warp 2 query tiles.
- A step is 32 keys: four Q.K MMAs (K = 32 is exactly one `m16n8k32`) give the scores of 16 queries by 32 keys;
  `attention_exp_half` on two halves at once, mask for the padding keys, times 4 (the smallest weight, 2^-8,
  becomes a normal E4M3 value), `cvt` to E4M3 in registers: the four accumulator tiles are the A fragment of the
  four P.V MMAs. No shared memory, no score matrix in memory.
- V is stored divided by 16 and the result multiplied back. Without it the FP16 accumulator of P.V overflowed at
  1440p (920 tokens; "attended" saturated at 448 and smoke.py failed). Measured, fixed, 1440p and 4K run.

### Weight quantization: a finding that goes beyond this stage

One E4M3 term per weight, rounded to nearest, is **not** free at 1024 channels, contrary to what §N9 found for
64 to 512: it darkens the image by 2 codes. Measured on the FP16 path with only the global weights rounded
(`NR_Q_GLOBAL`, six real frames, against base `NR_FP16=1`):

| Weights rounded to E4M3 | MSE | Mean signed difference (codes) |
|---|---|---|
| all four tensors, nearest | 7.8e-5 to 1.4e-4 | -1.96 |
| expand / contract / qkv / project alone, nearest | 0.5e-5 to 3.1e-5 each | -0.23 / -0.42 / -0.97 / -0.30 |
| all four, error diffused along each row | 3.1e-5 to 5.7e-5 | -1.17 |

The loss is a fixed offset, not noise: the output error of a row is sum(e_k x_k), whose expectation
sum(e_k mean_k) is a constant per output channel when the layer's inputs have non-zero means (SiLU outputs do).
Two zero-cost remedies, both implemented at quantization time only:

- `pack_diffuse_e4m3` (default without a calibration file): the rounding error is carried along each row.
- `pack_calibrated_e4m3` (used when a calibration file is present): each weight takes the neighbouring E4M3
  value that minimizes (carried offset)^2 + e^2 variance_k, with the per-channel mean and variance of each
  layer's input measured on calibration frames. `tools/calibrate.py` wrote
  `swarm/global/native/out/model_dwconv.fp16.gcal` (459 KB) from 18 frames of `pair_000000001950/` that are not
  among the six test frames.

**The same mechanism very likely explains the "one to three codes darker" of the 32 to 512 channel blocks
(§N9).** Calibrated rounding there could remove the darkening and might make one term per weight acceptable in
`first` / `encoder.0` / `decoder.0` (`NR_FP8_TERMS=0` is worth 2 ms per §N9). Not tried: outside this stage.

## Quality

Six real frames at 1080p (`pair_000000001950/*/curr.jpg`, every 25th pair starting at the first, no history),
8-bit outputs, MSE on a 0 to 1 scale. Reference: base DLL with `NR_FP16=1`.

| Setting | MSE against the FP16 reference | Mean signed | MSE against base FP8 | Mean signed vs base FP8 |
|---|---|---|---|---|
| Base DLL, FP8 default | 1.76e-4 to 7.11e-4 | -0.72 | — | — |
| This copy, nearest rounding (first version) | 4.03e-4 to 1.15e-3 | -2.82 | 1.20e-4 to 1.83e-4 | -2.11 |
| This copy, default without calibration file (diffusion) | 3.00e-4 to 9.47e-4 | -1.98 | 5.10e-5 to 8.64e-5 | -1.26 |
| **This copy with the calibration file** | **2.21e-4 to 8.27e-4** | -1.13 | 2.09e-5 to 5.32e-5 | -0.41 |
| This copy, `NR_FP16=1` | 0 (bit-identical to the reference) | 0 | | |
| This copy, `NR_GLOBAL_OLD=1` | bit-identical to base FP8 | | 0 | 0 |

Per frame with the calibration file: 8.27e-4, 3.01e-4, 5.63e-4, 2.21e-4, 4.31e-4, 4.06e-4 (base FP8 on the same
frames: 7.11e-4, 3.50e-4, 4.62e-4, 1.76e-4, 3.19e-4, 3.42e-4). All under the 1e-3 bound. Note that the base is
already at 7.1e-4 on the first frame, well above the 1.7e-4 to 3.0e-4 quoted in §N9 for other frames.

- E4M3 attention costs nothing measurable: with FP16 Q, K, V and FP16 MMA the first version gave
  1.17e-4 to 1.79e-4 against base FP8, with E4M3 1.20e-4 to 1.83e-4.
- Activation magnitudes at 1024 channels (`NR_STATS=1`, real frame): state rms 0.9 to 2.2, max 17; hidden rms
  0.6 to 1.3, max 40; v rms 1.1 to 2.9; nothing near 448, about 1 % below 2^-6. No activation scale is needed.
- Looked at: `quality/pair_000000000900_curr_ref_left_new_right.png` and `…092850…` (FP16 reference left, this
  copy right), the seam crops, and the differences amplified 8 and 16 times. No tile seams, no banding, no edge
  errors; the difference against base FP8 is unstructured noise plus a smooth tint of about one code.

## Where the time goes now (standalone bench, `probe/bench.cu`, 540 tokens, 100 repetitions)

| Kernel | Per block | MMAs | Note |
|---|---|---|---|
| expand | 0.068 ms | 557 k | |
| contract | 0.073 ms | 557 k | |
| qkv | 0.058 ms | 418 k | |
| attention | 0.026 ms | 148 k | was 0.060 ms in FP16 with twice the MMAs |
| project | 0.025 ms | 139 k | |
| block | 0.25 ms | 1.82 M | x 8 = 2.0 ms, matches the in-graph 2.03 ms |

Reference points measured here:

- Peak MMA rate of this card (`probe/rate.cu`, registers only): 16 M/ms for `m16n8k32` E4M3 and the same for
  `m16n8k16` FP16, reached from about 8 warps per SM (4 warps: 13.3 M/ms). So E4M3 is twice the multiply-adds per
  unit of time, and a block's GEMMs cannot go below 0.104 ms (0.84 ms for the eight blocks).
- The GEMMs run at 7.5 M MMA/ms, 47 % of peak. cuBLAS FP16 did 7.2 M `k16` MMA/ms on the same layers.
- Breakdown of the four GEMMs of a block by removing parts (taken before the 32-bit epilogue stores, when
  they summed to 0.24 ms): staging 0.07 ms, epilogues 0.03 ms, launches 0.03 ms (7 us each), MMA + ldmatrix
  0.12 to 0.15 ms, which is the peak MMA rate.

## Tried and dropped (all measured, same bench)

| Variant | Result |
|---|---|
| Synchronous staging, 128 bytes of k per chunk, one buffer (first version) | Same speed as cp.async with 64-byte chunks (2.36 vs 2.38 ms for eight blocks). Kept cp.async: one barrier per chunk |
| 256 bytes of k per chunk (52 KB, one CTA per SM) | 2x slower (6.2 vs 3.3 ms): with one CTA per SM nothing overlaps the staging |
| Tile shapes 2x2x(4,4), 1x4x(4,4), 2x4x(4,4), 2x2x(4,8), 1x2x(8,4), 4x2x(2,8), 3x4x(3,4), 4x4x(3,4) | 2x4x(2,4) is the best overall. Small N (contract, project) wants more, smaller CTAs; large tiles lose to uneven SM load (540 tokens are 34 row tiles) |
| "Dense" form (`probe/global_dense_variant.cuh`): a warp holds all 17 row tiles of half the field in registers, weights read straight from global memory (each byte once per frame), only A staged | expand 0.059 vs 0.073 ms, qkv 0.054 vs 0.056, contract worse (0.075 to 0.12 vs 0.078). About 0.1 ms on the frame at best, and the launch fails ("too many resources") when threads x registers pass the SM's 64 K registers, which depends on the token count. Not adopted |
| A fragment taken from registers instead of ldmatrix (probe) | 3 to 5 % : ldmatrix is not the limit |
| FP16 Q, K, V with `m16n8k16` in the attention kernel | 0.060 ms per block against 0.026 ms in E4M3, same quality |
| Two E4M3 terms per weight | Not built and not measured: it doubles the MMAs and the weight staging of these layers. Calibrated rounding recovers most of the loss at no run-time cost |

## Files touched

- `native/global.cuh` — **new**. All kernels above, the quantization kernels, a diagnostic round trip.
- `native/engine.cu` — `swarm/global/engine.diff` is the diff against `swarm/base/native/engine.cu` (299 lines of
  diff, almost all additions):
  - `#include "global.cuh"`
  - `initialize`: `NR_GLOBAL_OLD`, `NR_GLOBAL_SKIP`, calibration file
  - `load`: `NR_Q_GLOBAL` / `NR_Q_DIFFUSE` diagnostics
  - new `quantize_global`; `layer()`: E4M3 weights of the global blocks
  - `allocate`: six small buffers
  - new `global_report`, `global_collect`, `write_calibration`, `GlobalTile`, `global_linear`, `transform_global`
  - `transform`: three lines of dispatch at the top
  - `pipeline`: one `global_state_e4` launch before the global blocks, `NR_GLOBAL_SKIP`
  - `enqueue`: `write_calibration()` after the `NR_STATS` pipeline
  - members at the end of the class
- No other file of `native/` is changed.
- Outside `native/`: `tools/` (dev build, bench build, quality scripts, `calibrate.py`, the patch scripts that
  produced the `engine.cu` edits: the file is Latin-1 and the edit tools refuse it), `probe/` (bench, rate probe,
  the dense variant), `quality/` (outputs and comparison images), `native/out/model_dwconv.fp16.gcal`.

Environment variables added:

| Variable | Effect |
|---|---|
| `NR_GLOBAL_OLD=1` | Global blocks on cuBLAS FP16 as before (bit-identical to the base DLL) |
| `NR_GLOBAL_SKIP=1` | Diagnostic: global blocks left out, to time the stage inside the graph |
| `NR_GLOBAL_CALIB=path` | Calibration file; default `<weights>.gcal` when it exists |
| `NR_GLOBAL_CALIB_OUT=path` with `NR_STATS=1` | Collects the statistics and writes the file |
| `NR_GLOBAL_NEAREST=1` | Round-to-nearest weights, for comparison |
| `NR_Q_GLOBAL=mask`, `NR_Q_DIFFUSE=1` | FP16-path diagnostic: E4M3 round trip of the global weights (1 expand, 2 contract, 4 qkv, 8 project) |
| `NR_STATS=1` | Now also prints the global blocks' activation magnitudes on the FP8 path |

## For the integrator

- **The calibration file must sit next to the weights** to get the better quality row:
  copy `swarm/global/native/out/model_dwconv.fp16.gcal` to `native/out/model_dwconv.fp16.gcal` (I did not write
  into `native/`). Without it the engine falls back to error diffusion, which still passes the bound
  (9.47e-4 worst frame). Speed is the same either way. The file is derived data, like the weights: not for git.
- `states_[levels]` stays FP16 in and out. If the resampling agent publishes the 1024-channel level as E4M3,
  `global_state_e4` (FP16 natural order -> E4M3 fragment order) is the one place to adapt.
- `GlobalTile` in `engine.cu` holds the tile shape; it needs no shared-memory opt-in (30.7 KB).
- Build: the four images compile (`build.ps1`, 3 minutes under load). `build.ps1 -Sm75Only` compiles and runs
  (`out/compact_nr_sm75.dll`, 44.2 ms at 1080p with `NR_ALLOW_NEWER_SM=1`, 8 frames).
- **The older images (sm_75, sm_80) and the `NR_FP16=1` path are unchanged: their global blocks are still on
  cuBLAS FP16.** Only the FP8 path (SM89+) uses the new kernels. I did not write FP16 MMA versions.

## What remains in this stage (2.0 ms)

1. Staging (about 0.55 ms of the 2.0). The dense form shows the direction (weights read once, straight from
   global memory) but needs a launch shape that respects the register file at every token count. Expected
   0.1 to 0.3 ms.
2. Launch overhead: 40 launches, about 0.28 ms when timed alone. Fusing qkv + attention + project per block is
   possible only with a grid-wide barrier; not attempted.
3. MMA count is the floor: 0.84 ms for the GEMMs at peak rate plus 0.07 ms for attention. Realistically the
   stage can reach about 1.5 ms, not less, without changing the model (the 4096-wide hidden layer is 60 % of it).
4. FP16 MMA kernels for the SM75/SM80 images (V2): the attention kernel is the big win there (in the base profile the
   "global attention" stage, QKV + batched attention GEMMs + projection, is 3.7 of the 5.8 ms). An FP16 version of the
   same register-chained attention ran at 0.060 ms per block here.
5. Calibrated rounding for the 32 to 512 channel blocks (see the finding above): a quality gain that could be
   traded for one-term weights everywhere, about 2 ms.
