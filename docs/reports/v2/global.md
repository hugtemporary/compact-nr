# Round "v2", track `global`: the global blocks (1024 channels) on FP16 MMA kernels, no cuBLAS

Sandbox: `swarm/v2/global/`. Date: 2026-12-23. Machine A: RTX 5060 Laptop GPU (Blackwell, SM 12.0, 26 SMs),
driver 621.47, DWConv model (`native/out/model_dwconv.fp16`), other agents building and measuring at the same time.
Every run through `tools/gpu.sh`; every frame time is interleaved in one process (`tools/bench/ab.py`, blocks of
6 frames, "paired" = median of the per-cycle differences with its robust standard error).

## Read this first

**The kernels work and match the PyTorch reference, the FP16 path no longer launches cuBLAS, but on this card the
SM75-only DLL does not get faster: -0.07 ms at 1080p, +0.35 ms at 720p, -0.22 ms at 1440p.** The same kernels
in the `m16n8k16` encoding (the `sm_80` image; here `NR_FP16=1` on the four-image DLL) take **1.81 ms off the
frame at 1080p** (38.88 to 37.04 ms), 0.45 ms at 720p and 4.1 ms at 1440p.

Why the two images differ, measured:

- This card issues `m16n8k8` at the same instruction rate as `m16n8k16`: expand is 2.23 M `k8` MMAs in 0.172 ms
  (13.0 M/ms) in the SM75 image and 1.11 M `k16` MMAs in 0.091 to 0.104 ms (10.7 to 12.2 M/ms) in the `k16` image.
  The `k8` pair that R2/R5 prescribe for Turing costs two instruction slots here for the work of one.
- cuBLAS inside the SM75-only DLL is not bound by R5: on this card it runs Blackwell kernels
  (`nvjet_sm120_hhh_mma_*`, `cutlass_80_tensorop_h16816gemm`), all `k16`. Its three large GEMMs of a block take
  0.085, 0.084 and 0.065 ms, which is the card's peak `k16` rate. No kernel built from `m16n8k8` can match that
  here: the SM75 image loses on the GEMMs exactly what it gains on the attention and on the fused epilogues.
- On a Turing card there is no `k16` for cuBLAS either. **Neither number describes Turing** (AGENTS §4b: cannot
  be measured here). The `k16` comparison is the one where both sides use the same instruction, so it is the
  better guide to the ratio; it is not a measurement of an RTX 20 or 30.

An estimate, not a measurement: the cuBLAS GEMMs of the base frame are 3.62 ms over 122 launches, all `k16`
(`NR_NODES=1`). At two instructions per step they would be about 7.2 ms, and the global stage of the base about
8.1 ms against the 4.6 ms of the new kernels in the SM75 image.

For the integrator: **judge this track with `NR_FP16=1` on the four-image DLL, not with the SM75-only DLL on
this card**, and decide whether `NR_G16` stays on by default in the `sm_75` image before anybody has a Turing
card to measure (`NR_G16=0` is today's path, bit for bit). I left it on: it is what R1 asks for (no cuBLAS), it
is 5 launches per block instead of 28, and the reasoning above says cuBLAS loses its advantage on Turing.

## What was built

New file `native/global16.cuh` (458 lines). Every MMA goes through `mma16` of `fused.cuh`: two
`mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` in the `sm_75` image, one
`mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16` from `sm_80` up, same four A words and two B words, so one
memory layout for both. FP16 operands, weights, state and accumulation (R3). No `ldmatrix`, no `cp.async`, no
shared-memory staging, no conversion instruction: plain 16-byte loads per lane (R5).

### Layouts (the design of `global_fm.cuh`, in FP16)

- **Weights, B-FM16**: per block of 32 output columns and k step of 16: `[lane][column tile 0..3][b0 b1]`, 32
  bytes per lane, 1024 contiguous bytes per warp and step. Built at load time by `global16_weights`. The global
  blocks' tensors are **reordered in place** (through an 8.4 MB scratch buffer): no second copy of the 200 MB.
- **Activations and the residual state, A-FM16**: `[k step of 16][row tile of 16 tokens][lane][16 bytes]` = the
  four registers of the A fragment. In FP16 the accumulators of two neighbouring column tiles **are** that
  fragment: no `to_fragment`, no permutation of the K axis. So the state has one form only (V1 keeps an FP16
  state and an E4M3 image): an epilogue stores one `uint4` per lane and 16 columns, the next kernel loads it back
  as its A operand.
- **Q**: `[head][row tile][lane][2 x 16 bytes]`, the A fragments of the head's two k steps. **K**: the B
  fragments of the row tile's two key tiles, straight from the accumulator. **V**: the B fragments of the four
  channel tiles over the 16 keys of the row tile, of **v / 16** (the P.V overflow guard of NATIVE §N10; a power
  of two, nothing lost); lanes `g` and `g ^ 1` exchange halves with one shuffle per word so that V goes out as two
  `uint4` per lane.
- Rows past the last token inside the last row tile are zero in every tensor and stay zero.

### Kernels

| Kernel | What it does |
|---|---|
| `global_dense_h<MT, P, MODE, NB, JOBS>` | One dense layer over all tokens: a warp owns MT row tiles by NB blocks of 32 columns, applies each 1024-byte weight read to all its row tiles (4 MT NB `mma16` per two `uint4` of weights), loads both operands one step ahead. P = 2: two warps split the K axis and add their FP16 partial sums through shared memory. `JOBS`: launch through the job table of `Engine::global_jobs` (equal work per SM). Epilogues: `G16_EXPAND` SiLU and store; `G16_CONTRACT`, `G16_PROJECT` residual with gain into the state; `G16_QKV` normalization, temperature, Q/K/V in their layouts; `G16_DOWN` writes the state; `G16_NATURAL` writes `[tokens][N]` in natural order |
| `global_attention_h<WARPS, MT>` | One head: per step of 16 keys four `mma16` for Q.K, the weight function on the accumulators in registers, those four words as the A fragment of four `mma16` for P.V; the weights' sum kept in FP16 per lane and reduced once; result in A-FM16 (the operand of `project`) |
| `global16_pool`, `global16_gather`, `global16_leave` | 2x2 average (the arithmetic of `pool2_f16`) or copy between natural order and A-FM16; one thread per (row pair, k step), 16-byte loads, 64 contiguous bytes stored |

A block is five launches (expand, contract, QKV, attention, project) instead of about 28; the frame is 120 graph
nodes instead of 300.

Shapes (measured, see "Tried"): expand and QKV (MT 5, P 1, NB 1), plain grid 128 x 7 and 96 x 7 one-warp CTAs
at 540 tokens; contract and project (6, 2, 2) through a job table (104 CTAs of two warps on 26 SMs); attention
2 warps x 3 query tiles (6 x 32 CTAs); down and up linears (5, 1, 1).

### The linears around the blocks

- **Into and out of the 1024-channel level** (`NR_G16_FOLD`, default on): `global16_pool` + `G16_DOWN` writes the
  blocks' state; `G16_NATURAL` reads it and writes `up_scratch_`. `states_[5]` is not written on this path.
- **Levels 0 to 3** (`NR_G16_DENSE`, bit mask, default 0xff): `global16_pool` or `global16_gather` puts the
  operand in A-FM16, then the dense kernel, result in natural order. This is the neighbour's stage (track
  `midwin` may fold these linears into its kernels): it is behind the switch, and it is what makes the default
  FP16 path free of cuBLAS. It is not a speed gain (table below).
- **cuBLAS is created on first use** (`ensure_blas`): with the defaults neither the FP16 nor the FP8 path runs a
  GEMM of it, so its handle and workspace are never made. Engine memory at 1080p, SM75-only DLL
  (`tools/vram.py`, `cuMemGetInfo` around `nr_create`): 968 MiB before, **940 MiB** now, 968 MiB with `NR_G16=0`,
  1014 MiB with `NR_BLAS_EAGER=1`. The DLL still imports `cublas64_13.dll` (the fallback switches need it).

## Time

### Frame, interleaved

| Image | Size | Before | After | Paired difference |
|---|---|---|---|---|
| **SM75-only DLL** (`base75.dll` against `compact_nr_sm75.dll`, `NR_ALLOW_NEWER_SM=1`) | 1920x1080 | 39.05 ms | 38.96 ms | **-0.066 ± 0.034 ms** (29 cycles); same DLL with `NR_G16=0`: -0.022 ± 0.037 |
| same | 1280x720 | 19.09 ms | 19.43 ms | **+0.353 ± 0.020 ms** (59 cycles): slower |
| same | 2560x1440 | 60.92 ms | 60.73 ms | -0.220 ± 0.030 ms (29 cycles) |
| **Four-image DLL, `NR_FP16=1`** (SM120 image, `m16n8k16`; `native/out/compact_nr.dll` against this copy) | 1920x1080 | 38.88 ms | 37.04 ms | **-1.811 ± 0.067 ms** (19 cycles); this copy with `NR_G16=0`: +0.033 ± 0.091 |
| same (this copy, `NR_G16=0` against default) | 1280x720 | 18.47 ms | 18.03 ms | -0.451 ± 0.015 ms (59 cycles) |
| same | 2560x1440 | 63.35 ms | 59.35 ms | -4.108 ± 0.092 ms (19 cycles) |
| `sm_80` image alone (development build `-arch=sm_80`, run from its PTX, `NR_FP16=1`; `NR_G16=0` against default) | 1920x1080 | 36.39 ms | 34.60 ms | -1.808 ± 0.104 ms (19 cycles); 720p -0.404 ± 0.025 |
| **Four-image DLL, default FP8 path (V1)** against `native/out/compact_nr.dll` | 1920x1080 | 9.04 ms | 9.09 ms | +0.031 ± 0.040 ms (29 cycles): no difference; output bit-identical |

Earlier runs of the SM75 image at 1080p, same sign and size: -0.072 ± 0.067, -0.159 ± 0.134 (a build was
running), and one of 1440p that resolved nothing (+0.28 ± 0.78). The machine was shared: the absolute numbers
move by 1 to 2 ms between runs (the orchestrator read 42.8 ms for the base; here 37.8 to 40.1 ms).

### The stage inside the frame (frame minus `NR_GLOBAL_SKIP=1`, 1080p)

| Image | Before (cuBLAS) | After |
|---|---|---|
| SM75-only DLL | 4.67 ± 0.06 ms (5.18 ± 0.62 in a disturbed run) | 4.63 ± 0.05 ms |
| Four-image DLL, `NR_FP16=1` | 5.01 ± 0.06 ms | 3.19 ± 0.06 ms |

`NR_PROFILE=4` (a synchronize per stage, sums higher than the graph), SM75-only DLL: attention 4.02 to 2.06 ms,
feed-forward 2.20 to 2.94 ms, together 6.22 to 5.00 ms. The orchestrator's 13.6 ms for this stage was a profile
reading of a slower moment; in the graph the stage was 4.7 ms before this work.

### Per node (`NR_NODES=1`, each node alone, median of 5; 1080p, 540 tokens)

| Node, per block | cuBLAS path (either image: its kernels are the same) | New, SM75 image (`k8` pairs) | New, `k16` image |
|---|---|---|---|
| expand 1024 -> 4096 (+ SiLU) | 0.090 to 0.100 + 0.021 | 0.172 | 0.104 |
| contract 4096 -> 1024 (+ residual) | 0.084 + 0.007 | 0.179 | 0.102 |
| QKV 1024 -> 3072 (+ normalization) | 0.067 + 0.015 | 0.139 | 0.078 |
| attention (10 GEMMs, 5 weight kernels, 5 merges) | 0.245 | 0.060 (median; total of eight 0.425) | 0.026 |
| project 1024 -> 1024 (+ residual) | 0.035 + 0.007 | 0.048 | 0.028 |
| **eight blocks** | **4.53 ms (224 nodes)** / 4.66 ms | **4.69 ms (40 nodes)** | **2.76 ms (40 nodes)** |
| down and up linears, all levels, with their pooling or conversion | 0.357 + 0.150 = 0.51 ms / 0.49 ms | 0.52 ms | 0.48 ms |

(cuBLAS per-node values are those of the first block in `logs/base_profile.txt`; the block totals are sums over all nodes.) Per level, `k16`
image, old against new: down 0: 0.201 / 0.152; down 1: 0.043 / 0.041; down 2: 0.037 / 0.034; down 3: 0.023 /
0.025; into 1024: 0.019 / 0.023; out of 1024: 0.015 / 0.012 to 0.023; up 3: 0.018 / 0.026; up 2: 0.018 / 0.029;
up 1: 0.052 / 0.040; up 0: 0.052 / 0.072. The conversion pass is what the dense kernel pays for its layout.

Floor: a block is 3.64 M `mma16` (expand and contract 1.114 M each, QKV 0.835 M, project 0.279 M, attention
0.296 M), 7.28 M instructions in the SM75 image. At the 14.8 M MMA/ms peak of this card (NATIVE §N11) that is
0.25 ms per block in `k16` (now 0.345) and 0.49 ms in `k8` pairs (now 0.586).

## Registers and shared memory, `sm_75` image (`-Xptxas -v`, `logs/ptxas75_final.txt`, `tools/regs.py`)

| Kernel | Registers per thread | Shared memory | Threads per CTA | CTAs per SM on Turing (65 536 registers, 64 KB, at most 16 CTAs) |
|---|---|---|---|---|
| `global_dense_h<5,1,*,1>` (expand, QKV, down, up) | 108 to 110 (granted 112) | 0 | 32 | 18 by registers, **16** by the CTA limit: 16 warps |
| `global_dense_h<6,2,*,2>` (contract, project), plain grid / job table | 188 / 191 (granted 192) | 12 288 B dynamic | 64 | **5** (61 440 B of shared memory, 61 440 registers): 10 warps |
| `global_attention_h<2,3>` | 96 | 0 | 64 | **10**: 20 warps |
| `global16_pool` / `global16_gather`, `global16_leave` / `global16_weights` | 62 / 38 / 14 | 0 | 256 | not bound by registers |

No kernel needs more than a Turing SM has, and none uses the shared-memory opt-in. The job table is cut for
the SM count and register file the card reports (`Engine::global_jobs`), not for 26 SMs. Not checked: what five
two-warp CTAs per SM give on Turing against Blackwell's "an SM saturates with four warps".

## Quality (FP16 against the PyTorch reference)

- `native/compare.py`, smoke sequence of four frames with history, final DLLs: **max 1 code** at 1280x720,
  1920x1080 and 2560x1440 (SM75-only DLL), and at 64x64 and 320x192 (the build before the last, same kernels);
  mean 0.034 to 0.048 code, the base's 0.034 to 0.037 at 720p. `sm_80` image (development build) and the SM120
  image with `NR_FP16=1`: max 1 code at 720p (and at the five sizes for the build before the last). 1440p (920
  tokens) is the case the v / 16 guard is for: max 1 code.
- `tools/replay/replay.py`, `seq-004102` and `seq-003135`, frames 0 to 29 with history, SM75-only DLL, paths
  `torch,fp16,cublas@NR_G16=0` (stacks compared in `logs/replay_mse_vs_torch.txt`):

| Sequence | New kernels against PyTorch, frames 5 to 29 | cuBLAS path against PyTorch | New against cuBLAS path |
|---|---|---|---|
| `seq-004102` | mean 4.64e-7, max 9.7e-7, last ten 4.27e-7; largest difference 3 codes | mean 4.49e-7, max 9.7e-7, last ten 4.11e-7; 3 codes | 2.71e-7, flat (2.83e-7 first third, 2.71e-7 last) |
| `seq-003135` | mean 4.94e-7, max 5.1e-7, last ten 5.03e-7; 1 code | mean 4.82e-7, max 5.0e-7, last ten 4.89e-7; 1 code | 2.85e-7, flat |

  Frames 1 to 4 read up to 2.7e-5 and 9.7e-6 on both paths alike: the replay starts the engine from its own
  still (documented in `replay.py`). No drift over the sequence.
- `NR_G16=0`: bit-identical to the base DLL (SM75-only at 720p, four frames; four-image DLL with `NR_FP16=1`
  against `native/out/compact_nr.dll`). Two runs of the new path: identical.
- FP8 default path of the four-image DLL against `native/out/compact_nr.dll` (with its `.qcal` and `.gcal`):
  bit-identical at 720p and 1080p.
- Attention model (`model.fp16`), 720p, SM75-only DLL, new against cuBLAS path: max 2 codes, mean 0.028 (no
  PyTorch reference for that model here).
- The other switches run and stay within 1 code of the base at 720p: `NR_G16_FOLD=0 NR_G16_DENSE=0`,
  `NR_G16_ORDER=0 NR_G16_JOBS=0`, `NR_BLAS_EAGER=1` (identical to the default).

## Switches added (all read at engine creation)

| Variable | Effect |
|---|---|
| `NR_G16=0` | Global blocks, and the linears below, on cuBLAS as before: today's FP16 path bit for bit. Also off with `NR_GENERIC=1` and `NR_STATS=1`. Never on with the FP8 path |
| `NR_G16_FOLD=0` | Down into and up out of the 1024-channel level on `pool2_f16` + cuBLAS, with `global16_gather` / `global16_leave` around the blocks |
| `NR_G16_DENSE=mask` | Bit l: pooling + down linear of level l (0 to 3) on the dense kernel; bit 4 + l: up linear of level l. Default 255; 0 gives them back to `pool2_f16` + cuBLAS |
| `NR_G16_JOBS=0` | Contract and project as plain grids instead of job tables |
| `NR_G16_ORDER=0` | Plain grids in column-major order (the row groups of a block of columns start together). To be tried on a card with a small L2; slower here |
| `NR_G16_SAMEW=1` | Diagnostic, output invalid: every block runs the first block's weights |
| `NR_BLAS_EAGER=1` | cuBLAS handle and workspace created at start, as before |
| Probe builds only (`-DNR_G16_PROBE`): `NR_G16_EXPAND`, `NR_G16_CONTRACT`, `NR_G16_QKV`, `NR_G16_PROJECT` = `"MT,P,NB,JOBS;..."`, `NR_G16_ATT` = `"WARPS,MT;..."` | One launch shape per block, so that one `NR_NODES=1` run times eight shapes (`tools/sweep.py`) |

Existing switches are untouched; `NR_GLOBAL_SKIP=1` still leaves the blocks out.

## Tried and dropped, and what the measurements say

| Variant | Result |
|---|---|
| Shapes of expand, `k16` image, node times in three sweeps (each value one block, noise about ±10 %) | (5,1,1) 0.091, 0.097, 0.093, 0.095, 0.118, 0.095, 0.097; (3,1,1) 0.103; (4,1,1) 0.111; (6,1,1) 0.096, 0.108; (8,1,1) 0.115; (5,1,2) 0.100; (5,2,1) 0.136; (5,2,2) 0.078, 0.092, 0.091, 0.091, 0.094; (6,2,2) 0.093. (5,2,2) is level with (5,1,1); kept the one-warp form |
| Shapes of contract | (6,2,2) job table 0.111, 0.105, 0.099, 0.099, 0.102, 0.111, 0.116, 0.102; plain grid 0.103, 0.093, 0.110, 0.103, 0.117, 0.104, 0.111, 0.104; (5,2,2) 0.125; (4,2,2) 0.127; (8,2,2) 0.140; (6,1,2) 0.123; (6,2,1) 0.149; (5,1,1) 0.146; (3,2,2) 0.148; (2,2,2) 0.162. V1's shape again; table and grid not separable here |
| Shapes of QKV | (5,1,1) 0.078, 0.066, 0.076, 0.077, 0.080, 0.078; (6,1,1) 0.072, 0.075, 0.074, 0.075, 0.068, 0.077; (3,1,1) 0.083; (4,1,1) 0.085; (8,1,1) 0.083; (5,1,2) 0.075, 0.084; (5,2,2) 0.073, 0.085, 0.074: flat |
| Shapes of project | (6,2,2) job table 0.027, 0.027, 0.036, 0.027, 0.037, 0.034; plain 0.029, 0.028, 0.017, 0.029; (6,1,2) 0.029, 0.030, 0.044, 0.032; others 0.033 to 0.042 |
| Attention, warps x query tiles | 1x2: 0.029, 0.029; 1x1: 0.038; 1x3: 0.026, 0.025, 0.039; 1x4: 0.027; 2x2: 0.028; 2x3: 0.022, 0.024, 0.026, 0.029; 4x2: 0.020, 0.020, 0.032, 0.032, 0.031, 0.032; 4x3: 0.027; 4x4: 0.045; 8x2: 0.034; 8x1: 0.031; 2x4: 0.035. Took 2x3 |
| SM75: the four first `m16n8k8` of a block of columns before the four second ones, so that no MMA waits for the one on the same accumulator | eight expands 1.328 against 1.305 ms: the same. The SM's MMA unit is the bound, not the chain |
| Column-major launch order (`NR_G16_ORDER=0`), `k16` image | frame +0.210 ± 0.101 ms against row-major. Row-major kept. The reason to try it stands unmeasured: an RTX 20 or 30 has 3 to 6 MB of L2 against 8.4 MB of weights in expand, and a card that cannot hold all 896 CTAs at once reads the matrix from DRAM once per wave |
| Every block on the first block's weights (`NR_G16_SAMEW=1`), `k16` image | frame -0.018 ± 0.086 ms: reading 200 MB of weights from DRAM per frame is not what separates the node times (2.76 ms) from the stage in the frame (3.19 ms) on this card |
| Conversion kernels with one thread per lane and 4-byte loads | level-1 pooling 0.036 to 0.039 ms against 0.012 for `pool2_f16`. Wide loads alone: 0.039. Threads numbered row-major (neighbours read one input row): 0.024. The step-major numbering swept the whole field once per k step |
| Dense down and up linears of levels 0 to 3 as a speed measure | `k16` image: frame -1.808 ± 0.104 with them, -1.740 ± 0.076 without; SM75 image: -0.072 ± 0.067 / -0.197 ± 0.075 in one run, -0.159 ± 0.134 / -0.157 ± 0.166 in another. No gain, no loss resolved. On by default because it empties the path of cuBLAS |
| Hybrid for the SM75 image: the three large GEMMs on cuBLAS, attention and project on the new kernels | Not built. It would win about 1.6 ms on this card only because cuBLAS runs Blackwell `k16` kernels inside the SM75-only DLL; it breaks R1 and tunes for the development machine |
| A second copy of the global weights in B-FM16 | 200 MB more device memory; replaced by the in-place reorder |

## What to do next

1. **Measure on a real RTX 20 and RTX 30**: `NR_G16=0` against the default, then `NR_G16_ORDER=0`,
   `NR_G16_DENSE=0`, `NR_G16_JOBS=0`. Until then the default of the `sm_75` image rests on reasoning.
2. Up linears without the conversion pass (the dense kernel reading the natural-order state with 4-byte loads),
   or `midwin`'s folds: the dense form costs 0.01 to 0.02 ms more than cuBLAS at levels 0, 2 and 3.
3. The 0.4 ms between the nodes' sum and the stage in the frame (`k16`); not the weights' DRAM traffic. V1 has
   an unexplained gap of the same kind (`docs/reports/round2/global.md`, "What remains").
4. Delay-load or drop the cuBLAS import: with the defaults nothing calls it, yet 507 MB of `cublas64_13.dll` and
   `cublasLt64_13.dll` must sit next to the DLL.
5. The floor is MMA-bound: 0.25 ms per block in `k16` on this card against 0.345 now.

## Files changed, for the integrator

- `native/global16.cuh`: **new**.
- `native/engine.cu`: 16 edits; `engine.diff` is the unified diff against `native/engine.cu` of the repository
  (identical to `base/engine.cu`, checked at the end of the session), `tools/patch_engine.py` regenerates the
  file from the base and is the exact list (it keeps Latin-1 and CRLF). Regions, in file order:
  1. includes: `#include "global16.cuh"` after `global_fm.cuh`.
  2. `struct Layer`: `hexpand`, `hcontract`, `hqkv`, `hproject`.
  3. `initialize`: the four cuBLAS creation lines replaced by the `NR_BLAS_EAGER` test; after the `NR_STATS` line,
     the block that reads `NR_G16`, `NR_G16_FOLD`, `NR_G16_DENSE`, `NR_G16_JOBS`, `NR_G16_ORDER`, `NR_G16_SAMEW`
     (and the probe shapes under `NR_G16_PROBE`).
  4. `layer()`: before `out.temperature = ...`, the in-place reorder of the four global tensors when `g16_`.
  5. `prepare_resample`: before `if (!fp8_) return;`, B-FM16 copies of the down and up weights asked for.
  6. `allocate`: before `zeros_`, the buffers `g16_state_`, `g16_hidden_`, `g16_attended_`, `g16_qkv_`,
     `g16_pooled_`.
  7. New `ensure_blas()` in front of `gemm()`, and its call as the first line of `gemm()`.
  8. In front of `transform()`: `g16_order`, `G16Shape`, `g16_dense`, `g16_probe` (probe builds),
     `transform_global16`, `g16_down`, `g16_up`.
  9. `transform()`: dispatch to `transform_global16` after the `global_e4_` branch.
  10. `pipeline()`: `if (!pooled && g16_down(l, w, h)) { ... continue; }` in front of the FP16 pooling;
      `global16_gather` before and `global16_leave` after the loop over `global_` when the boundary is not
      folded; `if (!g16_up(l, w * h)) linear(below, up_[l], ...)`.
  11. Members after `global_qkv_`.
- `native/compile.cmd`, `native/build.ps1` (`build.diff`): development options only, `-Arch sm_80` (one image)
  and `-Defines "..."` (extra compiler options, used for `-Xptxas -v` and `-DNR_G16_PROBE`). Not needed by the
  engine; both are the author's untracked files.
- Nothing else in `native/` differs from the repository. Outside `native/`: `tools/` (`patch_engine.py`,
  `build.sh`, `check.sh`, `dump.sh`, `same.py`, `ab.sh`, `nodes.sh`, `node_table.py`, `sweep.py`, `regs.py`,
  `vram.py`, `replay_mse.py`), `logs/` (every run quoted here), `quality/` (replay reports and pictures).
- DLLs in `native/out/`: `compact_nr_sm75.dll` (final, SM75-only), `compact_nr.dll` (final, four images),
  `base75.dll` (SM75-only build of the unchanged sources), `dev80.dll` (`-arch=sm_80`, run with `NR_FP16=1`).

Merge hazards:

- **`midwin` and the same call sites.** `g16_down` and `g16_up` take the down and up linears of every level on
  the FP16 path. A fold of those linears into a window or DWConv kernel must come before them in `pipeline()`,
  or clear its levels' bits in `NR_G16_DENSE`.
- **The global blocks' FP16 tensors are in B-FM16 order when `g16_` is on** (`layer.expand`, `contract`, `qkv`,
  `project` of `global_[*]`): anything new that reads them on the FP16 path reads reordered data. The cuBLAS
  route is not reachable then. `NR_Q_GLOBAL` runs before the reorder and still works.
- **`states_[5]` is not written** on the default FP16 path, and `pool_` is not written at a level whose down
  linear is dense.
- **cuBLAS is created lazily for every path**, V1 included (no output change, FP8 timing +0.03 ± 0.04 ms). A
  new GEMM whose first call would fall inside the graph capture would create it there: the warm-up pass runs
  the pipeline uncaptured first, so today it cannot.
- Job tables are cached by (groups, tiles, NB, MT), shared with V1's; an engine runs one of the two paths.
- The four-image build passes (`logs/build4.txt`); the `sm_89` image compiles and was not run, as before.

Ledger rows for `docs/measurements/README.md` (not written by this track: `docs/` is the integrator's):

| Date | Engine and path | Model | Machine | Resolution | Median | Notes |
|---|---|---|---|---|---|---|
| 2026-12-23 | native, round v2 track `global` (`swarm/v2/global`): global blocks and all down/up linears on FP16 MMA kernels (`global16.cuh`), no cuBLAS launch; SM75-only DLL against the SM75-only build of the unchanged sources, `ab.py` | DWConv | SM75 on A | 1920×1080 | 38.96 ms (base 39.05) | -0.066 ± 0.034 ms, 29 cycles; 720p 19.43 against 19.09 (+0.353 ± 0.020); 1440p 60.73 against 60.92 (-0.220 ± 0.030). The card issues `m16n8k8` at the `m16n8k16` rate and cuBLAS runs `k16` kernels in the base: not a Turing number |
| 2026-12-23 | same sources, four-image DLL, `NR_FP16=1` (SM120 image, `m16n8k16`) against `native/out/compact_nr.dll` with `NR_FP16=1` | DWConv | A, native | 1920×1080 | 37.04 ms (base 38.88) | -1.811 ± 0.067 ms, 19 cycles; 720p 18.03 against 18.47 (-0.451 ± 0.015); 1440p 59.35 against 63.35 (-4.108 ± 0.092); stage in the frame 5.01 to 3.19 ms; eight blocks by nodes 4.66 to 2.76 ms |
| 2026-12-23 | same DLL, default FP8 path against `native/out/compact_nr.dll` | DWConv, `.qcal` and `.gcal` present | A, native | 1920×1080 | 9.09 ms (base 9.04) | +0.031 ± 0.040 ms, 29 cycles, shared machine; output bit-identical at 720p and 1080p |
| 2026-12-23 | quality of the new FP16 kernels: `compare.py` at 720p, 1080p, 1440p; `replay.py` on `seq-004102`, `seq-003135`, frames 0 to 29 | DWConv | SM75 on A; PyTorch FP16 | 1920×1080 and others | n/a | max 1 code; against PyTorch 4.3e-7 to 5.0e-7 (cuBLAS path 4.1e-7 to 4.9e-7), no drift; `NR_G16=0` bit-identical to the base |
