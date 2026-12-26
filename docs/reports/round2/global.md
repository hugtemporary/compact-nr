# Swarm round 2 report: global blocks (1024 channels) and the linears around them

Stage owner: agent `global`, round 2. Sandbox: `swarm/r2/global/`. Date: 2026-12-22.
All numbers: RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 32 MB L2), driver 621.47, DWConv model
(`native/out/model_dwconv.fp16` with its `.gcal`), V1 FP8 path, `smoke.py`, GPU median, every run through
`tools/gpu.sh`. "Base" is `native/out/compact_nr_base.dll` (the snapshot of this round). Frame numbers are the
four-image DLL `native/out/compact_nr.dll` unless a line says "dev" (SM120-only build of the same sources).

## Result

| 1920x1080, 24 frames, CUDA graph, five interleaved pairs | Base | This copy |
|---|---|---|
| Frame | 10.676, 10.654, 11.341, 10.684, 10.672 ms | 10.023, 10.025, 10.255, 10.000, 9.994 ms |
| Median | **10.676 ms** | **10.023 ms** |

The third pair was disturbed in both DLLs. **0.65 ms off the frame.** Where it comes from, same DLL, switches,
three rounds each:

| Setting | Frame | Step |
|---|---|---|
| `NR_GLOBAL_FM=0` (round-one kernels; output bit-identical to base) | 10.662, 10.666, 10.657 ms | |
| new block kernels only (`NR_GLOBAL_FOLD=0 NR_RS_DENSE=0`) | 10.258, 10.227, 10.247 ms | -0.42 ms |
| + down linear into and up linear out of the 1024 level (`NR_RS_DENSE=0`) | 10.134, 10.128, 10.141 ms | -0.11 ms |
| + down and up linears of levels 1 to 3 (default) | 9.996, 10.007, 10.014 ms | -0.13 ms |

The eight blocks inside the graph (frame minus `NR_GLOBAL_SKIP=1`, three rounds): base 10.67 - 8.673 = **2.00 ms**,
this copy 10.01 - 8.451 = **1.56 ms** (skip runs: base 8.683, 8.663, 8.673; new 8.446, 8.451, 8.457).

Other sizes, interleaved:

| Size | Base | This copy |
|---|---|---|
| 1280x720, 24 frames, three pairs | 5.732, 5.723, 5.728 ms | 5.246, 5.249, 5.248 ms |
| 2560x1440, 12 frames, three pairs | 17.745, 17.941, 17.716 ms | 16.616, 16.565, 16.577 ms |
| 3840x2160, 6 frames, two pairs | 39.03, 38.67 ms | 36.40, 36.40 ms |
| 320x192, 8 frames, one pair | 2.061 ms | 2.040 ms |
| 1080p, `NR_FP16=1`, 8 frames, two pairs (path not touched) | 35.50, 35.56 ms | 35.56, 35.55 ms |

Per launch, `NR_NODES=1` at 1080p (ms; full tables in `quality/nodes_base.txt`, `quality/nodes_final.txt`):

| Node | Base | This copy |
|---|---|---|
| expand 1024 -> 4096 | 0.0757 | 0.0586 |
| contract 4096 -> 1024 | 0.0810 | 0.0659 |
| qkv 1024 -> 3072 | 0.0660 | 0.0511 |
| attention | 0.0208 | 0.0178 |
| project | 0.0225 | 0.0160 |
| one block | 0.266 | 0.209 |
| pool + down 512 -> 1024 (+ state conversion) | 0.061 to 0.069 (+ 0.002) | 0.004 + 0.016 |
| up 1024 -> 512 | 0.067 | 0.016 |
| pool + down 256 -> 512 / 128 -> 256 / 64 -> 128 | 0.065 / 0.053 to 0.066 / 0.033 to 0.058 | 0.006 + 0.016 / 0.010 + 0.017 / 0.014 + 0.030 |
| up 512 -> 256 / 256 -> 128 / 128 -> 64 | 0.066 / 0.062 / 0.064 | 0.003 + 0.018 / 0.004 + 0.014 / 0.008 + 0.014 |

## What changed

New file `native/global_fm.cuh`. All MMAs are `mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` through
`mma32` of `fp8.cuh`, FP16 accumulation, inline PTX; no cuBLAS, no generic code. SM89+ images only; the kernels
compile to empty bodies elsewhere and are not launched there. The round-one kernels (`global.cuh`) stay in the
tree behind `NR_GLOBAL_FM=0`.

### Every operand of the stage is stored in MMA fragment order

Round one staged A and B in shared memory, 64 bytes of k at a time (`cp.async`, `ldmatrix`, a barrier per
chunk), and copied every weight byte nine times at 540 tokens. Now nothing is staged:

- **Weights, B-FM**: the fragment-major layout of `mid.cuh`. Per block of 32 output columns and k step:
  `[pair][lane][16 bytes]`. A warp reads 512 contiguous bytes per instruction, two B fragments per lane.
  Built at load time from the same quantized bytes (`global_weights_fm`): the values, the calibrated rounding
  and the `.gcal` file are unchanged.
- **Activations, A-FM**: `[k step][row tile][lane][16 bytes]` = the four registers of the A fragment, exactly
  what `to_fragment` makes of four neighbouring accumulator tiles. Every epilogue stores one `uint4` per lane
  and row tile, and the next kernel loads it back as its A operand: no `ldmatrix`, no barrier.
- **FP16 residual state, S-FM**: `[block of 32 columns][row tile][lane][8 words]`, its E4M3 image beside it in
  A-FM. The state stays FP16, as in round one.
- **Q, K, V**: A-FM and B-FM of a head; V is B-FM over the tokens (lanes `g` and `g ^ 1` exchange two bytes with
  one shuffle so that V goes out as 4-byte words instead of single bytes spread over 32 rows).

### `global_dense_e4<MT, P, MODE, TERMS, NB>`

One kernel for expand, contract, qkv, project, and the down and up linears. A CTA is NB blocks of 32 columns by
MT row tiles; a warp applies each weight load to its MT row tiles (one 512-byte read per 2 MT MMAs) and loads
both operands one step ahead of the MMAs that use them. P > 1: P warps split the K axis and add their FP16
partial accumulators through shared memory once at the end. Shapes used (measured, see below):

| Layer | MT | P | NB | Grid at 540 tokens |
|---|---|---|---|---|
| expand, qkv | 5 | 1 | 1 | 128 x 7, 96 x 7 CTAs of one warp |
| contract, project | 6 | 2 | 2 | 16 x 6 CTAs of two warps, 12 KB of shared memory |
| down (two-term weights) | 5 | 1 | 1 | |
| up out of 1024 (two-term) | 5 | 2 | 1 | |

### `global_attention_fm`

Same algorithm as round one on the new layouts (four `uint4` loads per 32 keys instead of sixteen 4-byte loads).
The times 4 of the weight is folded into the bit trick (`(bits - 0x3b80) << 4` per half, exact), and the sum of
the weights comes from a fifth MMA against a row of ones instead of eight FP16 additions and two shuffles; the
normalization then divides by the sum of the very E4M3 weights that P.V used.

### Down and up linears on the same kernel

Not in the block stage proper, but the same GEMM shape (139 k MMAs each) and they ran three to four times slower
than the dense kernel does them:

- **Into and out of the 1024 level** (`NR_GLOBAL_FOLD`, default on): `global_pool_fm` (2x2 average, the
  arithmetic of `pool_down_e4`, written as A-FM) and `global_dense_e4<..., GLOBAL_DOWN, 2>`, whose epilogue
  writes S-FM and the A-FM image directly; `global_dense_e4<..., GLOBAL_UP, 2>` reads the image and writes
  `up_scratch_`. `states_[5]` is no longer written on this path and the two conversion kernels
  (`global_enter_fm`, `global_leave_fm`) are not launched.
- **Levels 1 to 3** (`NR_RS_DENSE`, bit mask, default 238): `global_pool_fm` or `global_gather_fm` puts the
  operand in A-FM, then the dense kernel with the two-term weights in B-FM; outputs in the formats the
  neighbours expect (E4M3 `[rows][2C]`, FP16 `[rows][C]`).

## Quality

Six real frames at 1080p (`pair_000000001950/pair_{1950,24900,47250,70650,93600,116850}/curr.jpg`, no history),
MSE on a 0 to 1 scale against `native/out/examples_swarm/reference_fp16/`. Outputs in `quality/base/`,
`quality/final/`.

| Frame | Base | This copy (`compact_nr.dll`) | Signed mean, base / new (codes) |
|---|---|---|---|
| 1950 | 3.48e-4 | 3.46e-4 | -1.87 / -1.85 |
| 24900 | 2.75e-4 | 2.75e-4 | -2.91 / -2.91 |
| 47250 | 3.33e-4 | 3.33e-4 | -1.28 / -1.28 |
| 70650 | 2.47e-4 | 2.50e-4 | -1.27 / -1.25 |
| 93600 | 2.14e-4 | 2.11e-4 | -3.47 / -3.44 |
| 116850 | 1.93e-4 | 1.92e-4 | -2.03 / -2.02 |

This copy against base: 8.2e-6 to 1.2e-5, mean absolute difference about 0.5 code. It comes from the order of
the FP16 additions where the K axis is split, and from the attention sum. `NR_GLOBAL_FM=0`: 0 on all six frames.
Two runs of this copy: identical.

Looked at (`quality/view/`): reference left / new right for frames 1950 and 93600 (no seam at the join, no
banding), the darkest crop of frames 1950 and 93600 at three times the brightness (the new side is slightly
darker and noisier than FP16, which is the known difference of the FP8 base, not of this change), and new minus
base amplified 16 times for frames 1950 and 47250: unstructured noise, no tile pattern, no edges; one HUD icon
of saturated colour stands out by about 10 codes.

## What the measurements say about this card

Standalone probes, registers only unless stated (`probe/occ.cu`, `probe/loads.cu`), 557 k MMAs per launch:

| Finding | Numbers |
|---|---|
| Peak `m16n8k32` rate | 14.7 to 14.9 M MMA/ms |
| An SM saturates with four warps; a warp alone gives a quarter | 1 warp per SM 3.9, 2: 7.7, 4: 14.8, 8: 14.6 M/ms |
| CTAs are not moved between SMs | 104 one-warp CTAs 14.3, 128: 9.2, 208: 14.8, 224: 10.7, 896: 14.1 M/ms |
| Loads that hit L1 are nearly free | 7 loads of 16 B per lane per 20 MMAs, 8 warps per SM: 13.9 M/ms; `ldmatrix`: 14.7 |
| Loads that miss L1 and hit L2 are not | per 20 MMAs, 8 warps per SM: 2 loads 14.7, 3: 12.7, 5: 9.6, 7: 5.7, 10: 4.9 M/ms |
| Loads from DRAM | 7 streams per 20 MMAs: 1.9 M/ms, which is about 330 GB/s |
| MMA speed does not depend on the values | expand 0.050 to 0.055 ms with normal, zero, subnormal and mixed operands |

Standalone bench of the kernels (`probe/bench.cu`, 540 tokens, eight weight sets in rotation so the weights
come from DRAM as in a frame, best of five passes of 64 launches; two passes of the list agree within 1 %, two
runs of the program within 6 to 10 %):

| Kernel | Round one | This copy |
|---|---|---|
| expand | 0.0709 | 0.0523 |
| contract | 0.0773 | 0.0602 to 0.0613 |
| qkv | 0.0566 | 0.0419 |
| attention | 0.0249 | 0.0227 (before the instruction trim) |
| project | 0.0247 | 0.0186 to 0.0207 |

At 920 tokens the block goes from 0.434 to 0.346 ms and at 2040 tokens from 0.975 to about 0.76 ms; MT = 5 and
(6, 2, 2) are the best or within 5 % of the best shape from 240 to 2040 tokens.

The fixed part of a dense launch inside the graph (build with the MMA loop removed, `NR_NODES=1`): expand
0.0028, contract 0.0038, qkv 0.0035, project 0.0028 ms. So the loops run at 9 to 10 M MMA/ms inside the graph
against 12.5 to 13 in the bench. I did not find why (not the values, not DRAM against L2).

## Why the round-one "dense" probe gained little

It put all 17 row tiles of half the field in one warp. Measured here with the new layouts:

- MT = 17 is the worst shape, not the best: expand 0.060 to 0.131 ms against 0.052 to 0.054 at MT = 5; contract
  0.26 to 0.50 ms in the first form. Few, long warps: 64 to 256 warps for 26 SMs, each bound by its own latency,
  and grids of 32 or 64 CTAs that do not balance over 26 SMs.
- More resident warps is better, monotonically: limiting them through reserved shared memory took expand from
  0.0536 (no limit) to 0.0583, 0.0638, 0.0713, 0.0981 ms (4, 8, 12, 24 KB per one-warp CTA).
- Its weight loads were still row-major 4-byte loads.

## Tried and dropped

| Variant | Result |
|---|---|
| A-FM as `[row tile][k step]` (row-major tiles) | The MT streams of a warp are 16 KB apart and alias: expand MT = 7 0.115 ms against 0.081 step-major; contract MT = 7 0.210 against 0.097 |
| A loaded in the step instead of one step ahead | 0.0547 against 0.0544 ms: the same. Kept ahead: it removed the collapse of contract at MT = 17 (0.26 to 0.09 ms) |
| Work queue (atomic counter), grid a multiple of the SM count | expand: 26 CTAs x 4 warps 0.152, x 8 0.090, x 12 0.060, x 16 0.065, 104 x 4 0.064 ms against 0.054 static. Contract with P = 4: 0.075 to 0.079 |
| Software prefetch of the weights 2, 4, 8 steps ahead (one 4-byte load per lane, 32 B apart) | 26 x 8: 0.090, 0.101, 0.096 against 0.095 ms without: nothing |
| CTA units run in step so that the A operand is fetched into L1 once, contract cut into four K ranges with partial sums and a sum kernel | expand 0.058 to 0.062 ms; contract 0.080 to 0.099 ms with the sum kernel (its fixed part alone 0.021). No gain: lock-step warps do not share L1 fills |
| Two blocks of columns per warp (NB = 2) for expand and qkv | bench: expand 0.0559 against 0.0535, qkv 0.049 against 0.042. In the engine, eight launches: expand 0.490 to 0.510 against 0.479 ms, qkv 0.475 to 0.489 against 0.419. It pays only where the A operand cannot stay in L1: contract 0.0745 to 0.0615, project 0.0227 to 0.0186 |
| MT = 4, 6, 7 for expand and qkv, in the engine | eight expands 0.502, 0.512, 0.496 against 0.486 ms; eight qkv 0.441, 0.462, 0.476 against 0.423 |
| expand with P = 2, NB = 2 | eight launches 0.475 against 0.481 ms; frame 10.032, 10.028, 10.029 against 10.019, 10.034, 10.012: no gain |
| Contract shapes | (6,2,2) 0.060; (5,2,2) 0.070; (7,2,2) 0.070; (8,2,2) 0.079; (4,2,2) 0.069; (6,1,2) 0.067; (6,2,3) 0.074; (6,2,4) 0.138; (6,4,1) 0.074; (12,2,1) 0.070 to 0.072 ms. MT = 6 is a narrow optimum that I cannot explain |
| Attention shapes 4x2, 1x4, 2x2, 1x2, 1x3 (warps x query tiles) | 0.0226 to 0.0231 ms: all the same |
| Attention: fewer FP16 instructions (sum through an MMA, folded scale) | eight launches 0.152 to 0.141 ms. Kept, but the frame does not show it: 10.017, 10.023, 10.028 before, 10.025, 10.012, 10.020 after |
| Dense up linear at level 0 (64 -> 32, 8.8 MB gathered first) | frame 10.055, 10.027, 10.038 against 10.052, 10.047, 10.065 ms: inside the spread. Off by default (`NR_RS_DENSE` bit 4) |
| State kept in E4M3 across the eight blocks | Not built. It would only shorten the epilogues of contract and project, and the whole fixed part of those launches is 0.003 to 0.004 ms |
| qkv + attention + project in one kernel | Not built. The fixed part of a launch is about 0.003 ms inside the graph, so three launches fewer is at most 0.05 ms on the frame, and it needs persistent CTAs with a grid-wide barrier, the shape that measured slower above |

## Files touched

- `native/global_fm.cuh`: **new**.
- `native/engine.cu`: 140 lines added, 9 replaced. `engine.diff` is the diff against `swarm/r2/base/native/engine.cu`;
  `tools/patch_engine.py` regenerates the file from the base copy (it keeps Latin-1 and CRLF). Places:
  - `#include "global_fm.cuh"`
  - `initialize`: `NR_GLOBAL_FM`, `NR_GLOBAL_FOLD`, `NR_RS_DENSE`; `NR_STATS=1` turns the new kernels off
  - `quantize_global`: quantizes into a 4 MB scratch buffer, `global_order` stores B-FM; new `global_order2`
  - `prepare_resample`: B-FM copies of the two-term down and up weights of levels 1 to 4
  - `allocate`: `global_state_fm_`, `global_pooled_`
  - new `GlobalShape`, `global_dense`, `global_folded`, `global_down`, `dense_down`, `dense_up`, `global_up`,
    `transform_global_fm`
  - `transform`: dispatch; `pipeline`: the two `launch_down` / `launch_up` call sites and the conversion kernels
    around the blocks
  - members after `global_e4_`
- No other file of `native/` is changed.
- Outside `native/`: `tools/` (`patch_engine.py`, `bench_build.cmd`, `cu_build.cmd`, `quality.sh`, `mse.py`,
  `view.py`, `t.sh`), `probe/` (`bench.cu`, `configs.h`, `occ.cu`, `loads.cu`), `quality/`.

| Variable | Effect |
|---|---|
| `NR_GLOBAL_FM=0` | Global blocks on the kernels of round one; also turns the two below off. Bit-identical to base |
| `NR_GLOBAL_FOLD=0` | Down into and up out of the 1024 level on `pool_down_e4` and `up_linear_e4` |
| `NR_RS_DENSE=mask` | Bit l: dense down linear of level l (1 to 3). Bit 4 + l: dense up linear of level l (0 to 3). Default 238 |

## For the integrator

- The dense linears replace `pool_down_e4` at levels 1 to 4 and `up_linear_e4` at levels 1 to 4 on the default
  path. An agent that changed those kernels or the two call sites in `pipeline` conflicts here; `NR_RS_DENSE=0`
  and `NR_GLOBAL_FOLD=0` give their path back. Level 0 (`pool_down_e4<32>`, 0.12 to 0.15 ms, FP16 two-term
  operand) is untouched.
- They need two-term weights at the level (`NR_RS_TERMS` above it, the default) and fall back otherwise.
- `states_[5]` is not written on the default path. Anything new that reads it must go through `global_leave_fm`.
- Statistics and calibration (`NR_STATS=1`, `NR_GLOBAL_CALIB_OUT`) run the round-one kernels: their readers
  decode the layouts of `global.cuh`.
- Memory: the B-FM weights replace the `[N][K]` ones (no growth, plus one 4 MB scratch buffer), B-FM copies of
  eight two-term matrices (2.8 MB in all), `global_state_fm_` 1.1 MB, `global_pooled_` 4.4 MB at 1080p.
- No shape depends on the SM count: the grids are many small CTAs.
- `sm_89` compiles and has not been run, as before. The older images and `NR_FP16=1` are unchanged.
- Four-image build: `build.ps1` passes, 3 min 35 s; `native/out/compact_nr.dll` is the measured DLL.

## What remains in this stage (1.56 ms inside the graph, floor about 1.0 ms at 14.7 M MMA/ms)

1. **The gap between bench and graph.** The same kernels run 12.5 to 13 M MMA/ms in the bench and 9 to 10 in
   the graph. Closing it is worth about 0.3 ms and I have no measured cause.
2. **Contract** (0.066 ms per launch, 0.038 at the peak rate). Its A operand is 2.2 MB and never stays in L1.
   A hybrid that stages only A in shared memory would bring its misses under half a line per MMA, but its
   units are too coarse for 26 SMs (32 blocks of columns by 34 row tiles); splitting K across CTAs needs
   partial sums in global memory, which cost more than they saved when tried.
3. **Level 0 down linear** (0.12 to 0.15 ms) reads 35 MB of FP16 state; only folding its pooling into the block
   that writes that state removes it. Not this stage.
4. FP16 MMA kernels for the `sm_75` and `sm_80` images (V2): not started; their global blocks are on cuBLAS.
