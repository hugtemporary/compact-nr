# Round 5, track scout: probes of instructions and features the engine does not use

## State

Done: all six probes of the brief, one verdict each. Nothing is running and nothing is left in the engine's sources (`engine.cu` and `mid16.cuh` equal to the base's); so there is no `final.dll`.
Next command for whoever wants more: none; the open questions are the user's (last column below).

Machine A (RTX 5060 Laptop GPU, 26 SMs, SM 12.0, driver 621.47, CUDA 13.5), night of 2026-12-26, card under its power cap for most of the time.
Nothing here enters the engine. Bounds are computed at the card's quiet peak of 14.8 M MMA/ms and are marked "bound"; everything else is measured.

## Verdicts

| Probe | Result | Bound or measurement on the frame | What the user would decide |
|---|---|---|---|
| 1 INT8 `m16n8k32` for V2 (sm_80 up) | twice FP16's multiply-adds a clock; 0.55 of the time in one kernel structure; error of the whole network 6.8e-5 with scales per input channel, better than E4M3's 1.2e-4 in the same emulation | bound: -4.7 ms on A, of it -3.5 the MMA peak; about -1.8 ms of MMA time on an RTX 3080 or RTX 2080 Ti by NVIDIA's peaks | an exception to R3 (s32 sums, INT8 operands); a round of kernels |
| 2 `cp.async` in the FP16 window kernels | bit-identical and slower | **+1.4 to +1.5 ms** (`.ca`), +2.3 ms (`.cg`), measured on the frame | nothing: dead |
| 2 `ldmatrix` | nothing to replace: every operand is already stored as fragments | at most 2.5 % of the 32-channel kernels, by removing all table loads | nothing: dead |
| 3 FP6, FP4, block-scaled | the card runs them (image sm_120a). FP6 is half as fast as E4M3; block-scaled FP4 `m16n8k64` twice as fast | bound: -0.45 ms (global blocks), -1.7 ms (every weight layer); RTX 50 only | whether the author's QAT should try FP4 in the global blocks |
| 4 `mma.sp` 2:4 | twice the multiply-adds a clock, f16 and e4m3, FP16 sums | bound: V1 -0.45 / -1.7 ms, V2 k16 -0.9 / -3.4 ms | whether the author can train 2:4 sparse weights |
| 5 L2 access windows | supported (20 MB, 128 MB); 0.05 ms in a synthetic frame | **+0.002 to +0.024 ms** on V1, no gain on FP16, measured on the frame | nothing: dead |
| 6 programmatic dependent launch | works in a captured graph; 0.1 to 0.5 us a link on even kernels, -18 us on an uneven one | bound -0.03 ms, RTX 50 only | nothing: dead |

## 1. The rate of every MMA kind (`tools/probes/mma_rate.cu`)

Operands in registers, read from memory so that the compiler cannot know them; 8 independent accumulators a warp, A kept over 8 MMAs; 4, 8 and 16
warps an SM; SM clocks (`clock64`), which the power cap does not change. Every kind was first checked with A = B = 1 (all correct). Two or three runs, equal to 0.03
clocks. The rate does not depend on the number of warps from 4 up, so it is the unit's and not a dependency's.

| Clocks per MMA on one SM | Kinds (accumulator) |
|---|---|
| **4.0** | f16 `m16n8k8` and `m16n8k16` (f16); e4m3 `m16n8k32` (f16); s8 `m8n8k16`, `m16n8k16`, `m16n8k32` (s32); mixed e4m3 x e2m1 and e2m1 x e4m3 `m16n8k32` (f16); **`mxf8f6f4` e4m3 `m16n8k32` (f32)**; **`mxf4` and `mxf4nvf4` e2m1 `m16n8k64` (f32)**; 2:4 sparse f16 `m16n8k32` (f16), e4m3 `m16n8k64` (f16), s8 `m16n8k64` (s32), `mxf4nvf4` `m16n8k128` (f32) |
| **8.0** | f16 `m16n8k16` (f32); e4m3 `m16n8k32` (f32); **e3m2 x e3m2 (f16, f32, block-scaled); e2m1 x e2m1 `m16n8k32` (f16)** |
| 85 to 130 | s4 `m16n8k64` (s32): emulated, no use |

- One MMA in 4 clocks an SM whatever it multiplies: 510 multiply-adds a clock in FP16, 1020 in E4M3 and INT8, 2040 in block-scaled FP4 or 2:4 sparse
  E4M3, 4080 in both. The wall rate was 10 to 13.8 M/ms under the cap; at 2.28 GHz it is the 14.8 M/ms of NATIVE §N7.
- `m16n8k8` f16 costs exactly an `m16n8k16` here: §N7 is right, and the "31 M per ms" of `docs/reports/v2/midwin.md` (constant weights) is not a rate of the unit.
- **FP32 accumulation is free in one kind only**: `.kind::mxf8f6f4.block_scale` on E4M3 (4 clocks, f32 sums, a scale of 2^n per row of A and column of B).
  It would do away with the overflow of P.V (V stored divided by 16) and the scale after the sum. R3 asks for FP16 accumulation, twice the accumulator registers: not proposed.
- FP6 has no rate at all to offer, FP4 only in the block-scaled `m16n8k64`.

Which machines: f16 `m16n8k16`, s8 `m16n8k16` and `m16n8k32` and `mma.sp` need sm_80; e4m3 sm_89; e3m2, e2m1, `.kind` and `.block_scale` sm_120a, "supported on
sm_120f" except `mxf4` and `mxf4nvf4` (sm_120a, sm_121a); sparse e4m3 with f16 sums sm_120 (PTX ISA 9.5, 9.7.16.5.14, 9.7.16.6.3, Target ISA notes). This card runs an
sm_120a image. nvcc 13.5 needs `-gencode arch=compute_120a,code=sm_120a`; `-arch=sm_120a` alone writes `.target sm_120` and ptxas refuses the kinds.

### The MMAs of a frame (counted from the layers, 1152x1920 working extent, depthwise convolutions left out)

| Stage | GMAC | V1, M MMA | V1 at peak | V2 `m16n8k16`, M MMA | V2 at peak |
|---|---|---|---|---|---|
| 32, full resolution | 46.7 | 11.8 | 0.79 ms | 22.8 | 1.54 ms |
| 32, half | 22.7 | 5.5 | 0.37 | 11.1 | 0.75 |
| 64 / 128 / 256 / 512 | 24.9 / 21.5 / 19.8 / 13.9 | 6.1 / 5.3 / 4.8 / 3.4 | 0.41 / 0.35 / 0.33 / 0.23 | 12.2 / 10.5 / 9.7 / 6.8 | 0.82 / 0.71 / 0.65 / 0.46 |
| 1024 | 59.1 | 14.4 | 0.98 | 28.9 | 1.95 |
| down, up | 2.8 | 1.4 (two terms) | 0.09 | 1.4 | 0.09 |
| **sum** | **211.5** | **52.7** | **3.56 ms of 6.1** | **103.2** | **6.98 ms of 11.3** |

(Of the node sums of the setup run, `base.dll`.) The bounds below are halves of these numbers.

## 2. INT8 on the V2 path (`dense_int8.cu`, `int8_error.py`)

**Rate, one product.** The global expand (540 tokens x 1024 -> 4096, SiLU, 2.26 GMAC, the largest product of the network) in one kernel structure (weights and state in fragment order,
one step read ahead); only the operand format changes. INT8: per-tensor s8 activations, per-column s8 weights, s32 sums, epilogue round(silu(sum x scale) x scale). The output of
each kernel was compared with the exact product. Interleaved, 200 rounds of 8, three runs, medians:

| Format | ms | Error against the exact product (random operands) |
|---|---|---|
| f16 `m16n8k16` | 0.122, 0.125, 0.125 | 1.4e-3 |
| f16 `m16n8k8` | 0.180, 0.182, 0.183 | 2.1e-3 |
| **s8 `m16n8k32`** | **0.067, 0.070, 0.070** | 8.1e-2 |
| e4m3 `m16n8k32` | 0.063, 0.065, 0.065 | 4.9e-2 |

INT8 takes 0.55 of FP16's time and 1.07 of E4M3's (s32 accumulators are twice the registers, the epilogue is float). Caution: this FP16 kernel is not the engine's best (its `global_dense_h`
does the same product in 0.093 ms tonight, close to the MMA bound), so 0.55 is this structure's ratio; the engine's own pair is 0.093 (FP16) to 0.042 (E4M3).

**The bound on the frame.** On A: V1 is what the V2 path would be with half the MMAs and half the bytes. V1's node sum is 6.09 ms, V2's 11.27: at 1.07 of V1, **at most
-4.7 ms on A, if every kernel gets an INT8 twin**; of it -3.5 ms is the MMA peak. For the cards V2 is for, only NVIDIA's peaks: RTX 3080 119 TFLOPS FP16 against 238 TOPS INT8 (GA102
whitepaper), RTX 2080 Ti 113.8 against 227.7 (Turing whitepaper); 211.5 GMAC then take 3.55 -> 1.78 ms and 3.7 -> 1.86 ms. **So about 1.8 ms from the tensor cores, plus what halving the bytes gives:
not measured, no such card here.** `m8n8k16`, the only INT8 shape of sm_75, multiplies as much per instruction as f16 `m16n8k8` and costs the same on A: A cannot show Turing's factor of two.

**The error**, emulated in PyTorch (FP16 sums, state and depthwise convolutions; weights s8 with a scale per output channel; activations s8 with a clip calibrated on 16 windows, per tensor
"pt" or per input channel "pc", which costs nothing at run time; attention weights u8):

Twelve windows of 960x576 of twelve 1080p frames that were not calibrated on, against the same network in floating point; the V1 row is E4M3 rounded to nearest in the same emulation (the
shipped V1 has calibrated weights and is better than this row):

| Stage in INT8, the rest in FP | pt: MSE mean / max | pc: MSE mean / max | pc: mean difference, shift (codes) |
|---|---|---|---|
| 1024 | 3.1e-6 / 4.9e-6 | 7.2e-6 / 1.4e-5 | 0.41, -0.24 |
| 512 | 1.8e-6 / 3.2e-6 | 1.4e-6 / 2.2e-6 | 0.09, -0.03 |
| 256 | 1.9e-6 / 3.5e-6 | 2.1e-6 / 3.4e-6 | 0.12, -0.04 |
| 128 | 2.6e-6 / 4.9e-6 | 2.5e-6 / 4.0e-6 | 0.16, -0.03 |
| 64 | 1.2e-5 / 2.0e-5 | 6.7e-6 / 1.2e-5 | 0.39, +0.05 |
| 32, half resolution | 1.2e-4 / 2.3e-4 | 7.8e-5 / 1.4e-4 | 1.58, +0.43 |
| 32, full resolution | 8.2e-5 / 1.8e-4 | 2.4e-5 / 5.7e-5 | 0.75, -0.09 |
| down, up | 6.5e-5 / 1.2e-4 | 1.1e-5 / 1.8e-5 | 0.55, -0.13 |
| **all of them** | 2.5e-4 / 4.1e-4 | **6.8e-5 / 1.0e-4** | 1.52, -0.20 |
| V1, E4M3 | 1.2e-4 / 1.8e-4 | | 2.07, -0.69 |

**With a scale per input channel INT8 loses less than E4M3 does**, with nothing but scales calibrated. The levels of 64 to 1024 channels cost 1e-6 to 7e-6 each and hold most of the time that
could be saved; the 32-channel stages carry the error. Single frames, no history, windows (the global attention sees a quarter of the tokens).

## 3. FP6, FP4, block scaling, on V1

Rates above. Only `mxf4` / `mxf4nvf4` `m16n8k64` gains (x2), with **both** operands in FP4 (e2m1: 0, 0.5, 1, 1.5, 2, 3, 4, 6) and one power-of-two scale per 32 (or 16) values, in sm_120a, sm_121a: RTX 50 only,
not RTX 40. FP32 sums (twice the accumulator registers). Weights in FP4 with E4M3 activations gain nothing but memory traffic (4 clocks, 8-bit containers).
Bound: the global blocks' weight layers alone -0.45 ms (13.3 M of their 14.4 M MMAs), every weight layer -1.7 ms, of 6.1. Risk: 4-bit activations; it needs QAT made for
it, a block scale computed in every epilogue, a fifth image. For the QAT step of `docs/TODO.md`: **train for E4M3; FP4 is worth asking the author about for the global blocks only.** FP6: never.

## 4. 2:4 sparse weights (`mma.sp::ordered_metadata`)

Twice the multiply-adds in the same 4 clocks for f16, e4m3 and s8, with FP16 sums for e4m3 (sm_120; sm_89 has f32 sums only) and for f16 from sm_80. The only probe that offers a
factor of two to V2 on an RTX 30 **inside R3** (FP16 operands and sums; the GA102 whitepaper has 238 against 119 TFLOPS too), and to V1 without a new number format.
Bound: V1 -1.7 ms (all weight layers) or -0.45 ms (global blocks); V2 `m16n8k16` -3.4 ms (all) or -0.9 ms (global). Not on Turing, not on RTX 40 at this rate (not measured).
Cost: half of the weights zero in every group of four, so pruning and retraining by the model's author; and the sparse operand is A, while the engine's kernels hold the weights in B: every kernel and
weight layout turned round, the outputs then come out by 16 channels x 8 tokens. Rate only: no kernel was written and the network was not pruned.

## 5. L2 access policy windows (`l2_window.cu`, and a trial in the engine that is not kept)

The card has them: L2 32 MB, `persistingL2CacheMaxSize` 20 MB, `accessPolicyMaxWindowSize` 128 MB (CUDA Programming Guide 4.15.7), and the set-aside limit stands at 6 MB before anybody sets it.
In a synthetic frame (16.6 MB of skips written, 100 MB of weights read by 32 kernels, skips read back) the weights as **streaming** lines take the read-back from 0.057 to 0.020 ms and the
weights' kernels from 0.831 to 0.819: 0.05 ms, so it was tried where it counts. Trial build of the engine in this worktree (attribute set on the captured nodes of the 34 `global_dense_*` kernels,
97 MB in FP8, 194 MB in FP16; `engine.cu` restored afterwards, `cmp` equal to the base's), `ab.py`, paired to the same DLL without the windows:

| Path | Weights streaming | Weights persisting |
|---|---|---|
| V1, back to back (3 runs of 120 rounds) | +0.018, +0.002, +0.024 (+-0.008) | +0.011, +0.014, +0.011 |
| V1, 120 frames a second | +0.018, +0.013, +0.009 (+-0.002) | +0.004, +0.003, +0.002 |
| FP16 `m16n8k16`, back to back (3 runs of 80; **the tool refused all three for heat**) | +0.146, +0.108, +0.172 | +0.044, +0.080, +0.062 |

**No gain, a small loss.** The skips are read by kernels that DRAM does not bound (`docs/reports/round4/edges.md` says the same of the 32-channel ones). Dead. The FP16 rows only support "no gain": the size of
the loss was taken on a throttled card and the unswitched engine was always the first of the three.

## 6. Programmatic dependent launch (`launch_gaps.cu`)

Overlaps kernels from compute capability 9.0 (CUDA Programming Guide 4.5) and a captured graph carries it (4.5.3; it ran, same results as the plain chain). A chain of 40 kernels of 4 warps a
block, 208 or 832 blocks, 7 to 150 us each, medians of 60, two runs; saved per link:

| | next kernel starts with `cudaGridDependencySynchronize()` | its constants read before it | no wait at all (wrong data; the lower bound) |
|---|---|---|---|
| even blocks | 0.1 to 0.4 us | 0.2 to 0.5 us | 1.0 to 1.9 us |
| every eighth block twice as long, 832 blocks | 0.3, 1.3 us | 1.1, 2.0 us | 17, 18 us |
| the same, 208 blocks (8 an SM) | **-18.5 us** | **-18.1 us** | 5.8 us |

What costs time between two kernels is the drain, and the synchronize waits for the end of the drain like a plain edge. The early launch can also cost a lot: the waiting blocks fill
whatever SMs are free first, so the next kernel runs unevenly spread. Bound: 0.5 us x 60 links = **0.03 ms** on V1, on RTX 50 only (sm_89 is below 9.0; V2 has none). Overlap inside the drain needs a
spin on a flag in memory, which the round's rules forbid without a proof; the bands of `flow.cuh` already take part of that gain with plain edges. Track `meas` finds nothing left between
nodes and frame at 120 frames a second. Dead.

## 7. `cp.async` and `ldmatrix` in the FP16 kernels (sm_80 and up)

The dearest single kernel (`onepass32_h`, `first`, 1.17 ms) was already answered: without any read of the source after the first step the six 32-channel kernels gain 0.06 ms (k8), the four half-resolution ones
0.055 ms (k16; `docs/reports/merge/t8.md`), and without any table load 2.5 % (`docs/reports/v2/n32.md`). The widest global product takes 0.093 ms against 0.075 for its MMAs at the quiet peak and 0.086 at 2.0 GHz, tonight's clock. The largest sum with room is `window_pair16`, eight launches:

- **Upper bound** (`-DNR_M16_ABL=4`: every unit reads the first unit's weights, so they hit the L1; wrong picture; `nodes.py 3`, k16): the eight kernels 4.08 -> 3.22 ms, the node sum 11.11 -> 10.15 ms. So the weight reads cost up to 0.86 ms there.
- **`cp.async`** (trial in this worktree, taken out again): the weights of step s + 2 copied into a ring of two steps per warp in shared memory (16 KB a CTA), one `commit_group` a step, `wait_group 1` before the MMAs (PTX ISA 9.7.10.28.3).
  Ten frames of `same.sh` bit-identical to the base at 1080p. `ab.py --fps 0,60 60`, paired to the base:
  `.ca` **+1.355, +1.339, +1.378 ms** back to back and +1.496, +1.479, +1.487 at 60 a second; `.cg` (one run) +2.287 and +2.316; plain loads one step ahead (`-DNR_M16_AHEAD=1`, one run) +0.303 and +0.340.
- Reading: what the weights cost is traffic, not waiting, so asking earlier does not help, and the ring takes shared memory from other CTAs and adds a store and a load per operand. `.cg` skips the L1 and loses another 0.9 ms: neighbouring warps
  live on each other's weight lines. How much of the loss is occupancy and how much the extra copies was not separated. What would lower the traffic is fewer bytes per weight (section 2).
- `ldmatrix` gathers eight rows of a matrix that lies in natural order in shared memory (9.7.16.5.15). Here state, weights and activations are stored in the order of the fragments and one 16-byte load a lane does the same.

Nothing here says what an RTX 30 does, whose SM has 128 KB of shared memory and L1.

## What was not measured

No per-node times of the `cp.async` trial (its job was withdrawn from the queue; the frame had decided). An RTX 30, an RTX 40 or a Turing card: every rate is SM 12.0's. No INT8 kernel of a window or a 32-channel stage. No FP4 or sparse kernel, no pruned or QAT weights. `mxf8f6f4` in a kernel.

## Edits outside the track's files

None that stay. New: `tools/probes/` (five files), this report. Trials built in this worktree and taken out: `engine.cu` (a block before `flow_replay()` for the L2 windows), `mid16.cuh` (`unit16_cpa`).
One hold of the card by `int8_error.py` lasted 7.5 minutes (02:21 to 02:28, card memory full, driver paging); stopped, reported in `NOTES.md`; the script now caps its memory and its holds.

## Ledger rows

| Date | What | Setting | Machine | Size | Method | Result |
|---|---|---|---|---|---|---|
| 2026-12-26 | MMA rate by kind, operands in registers | sm_120a image, 4 to 16 warps an SM | A | n/a | `tools/probes/mma_rate.cu`, SM clocks, 2 to 3 runs | 4.0 clocks an SM: f16 k8 and k16, s8 k32, e4m3 k32, `mxf8f6f4` e4m3 (f32 sums), `mxf4` k64, 2:4 sparse f16 k32, e4m3 k64; 8.0: any f32 sum without block scaling, e3m2 x e3m2, e2m1 x e2m1 k32 |
| 2026-12-26 | Global expand, one structure, three formats | 540 x 1024 -> 4096 | A | n/a | `dense_int8.cu`, 3 runs, medians | f16 k16 0.122 to 0.125, f16 k8 0.180 to 0.183, s8 0.067 to 0.070, e4m3 0.063 to 0.065 ms |
| 2026-12-26 | INT8 operands in the whole network, emulated | scales per input channel, 16 calibration windows | A | 960x576 windows of 12 frames | `int8_error.py` | MSE 6.8e-5 (max 1.0e-4); per tensor 2.5e-4; E4M3 round to nearest 1.2e-4 |
| 2026-12-26 | FP16 window kernels, weights in the L1 (wrong picture) | `-DNR_M16_ABL=4`, `NR_FP16=1` | A | 1920x1080 | `nodes.py 3` | eight kernels 4.08 -> 3.22 ms |
| 2026-12-26 | The same kernels, weights by `cp.async` | trial, `NR_FP16=1` | A | 1920x1080 | `ab.py --fps 0,60 60`, 3 runs (`.cg`: 1) | `.ca` +1.34 to +1.38, `.cg` +2.29 ms back to back; bit-identical (`.ca`) |
| 2026-12-26 | L2 windows on the global weights | trial, V1 | A | 1920x1080 | `ab.py --fps 0,120 120`, 3 runs | streaming +0.018, +0.002, +0.024; persisting +0.011, +0.014, +0.011 ms |
| 2026-12-26 | Programmatic dependent launch | chain of 40 kernels in a graph | A | n/a | `launch_gaps.cu`, 2 runs | 0.1 to 0.5 us a link; an uneven kernel -18 us |

## Text proposed for `docs/`

- NATIVE §N7, "What bounds the kernels": "One MMA in four SM clocks whatever the format (`tools/probes/mma_rate.cu`): f16 `m16n8k8` and `m16n8k16`, s8 and e4m3 `m16n8k32`, 2:4 sparse and block-scaled FP4 `m16n8k64`. FP32 sums halve the rate, except in the
  block-scaled E4M3 kind; FP6 is half as fast as E4M3." And under the L2 or the launches: "L2 access windows and programmatic dependent launch gain nothing (round 5, scout)."
- QUANTIZATION §Q6: the INT8 numbers above and the bound; the decision stays the user's.
- TODO, INT8 on the V2 path: "bound -4.7 ms on A, about -1.8 ms of MMA time on an RTX 3080 (computed); needs an exception to R3".

## Reproduce

    nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/probes/mma_rate.cu      (the others: -arch=sm_120)
    .venv/Scripts/python.exe tools/probes/int8_error.py native/out/model_dwconv.fp16 <pairs-dir> 16

