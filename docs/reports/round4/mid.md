# Round 4 report: the levels of 64 to 512 channels (track `mid`)

2026-12-23. Sandbox `swarm/r4/mid/`. Base: `native/out/compact_nr.dll`. RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 32 MB
L2), driver 621.47, DWConv model with `.qcal` and `.gcal`, V1 FP8, 1920x1080 unless stated, every GPU command under the
lock. The card and the compiler were shared by seven tracks, so differences count, not absolute times. Two agents wrote this track: the
first was stopped by the account's usage limit at 20:28, the second finished it.

## Result

**0.30 to 0.50 ms less per frame at 1080p (count on 0.3), output bit-identical, full gate PASS.** Two changes: the 256- and
512-channel levels run as one launch per direction (`level_e4`, about two thirds of the gain), the DWConv blocks of 64 and 128 channels
one warp per block of pixels (`dw_b`). **On top of `flow`'s bands the same changes still give 0.14 ms** (section 5).

| Base against new, 1920x1080, `tools/bench/ab.py`, interleaved | Paired difference | Median, base / new |
|---|---|---|
| `final.dll`, two engines, 60 rounds, three runs (22:00 to 22:16) | **-0.506 +-0.064, -0.402 +-0.033, -0.321 +-0.033 ms** (29 cycles each) | 8.308 / 7.757, 7.965 / 7.609, 7.792 / 7.496 ms |
| the same kernels in an earlier build (`l3.dll@NR_STRIP=0`), three engines, 60 rounds, two runs | -0.302 +-0.046, -0.301 +-0.049 ms (19 cycles) | 8.557 / 8.206, 8.189 / 7.851 ms |
| of it the levels alone (`NR_DWB=0`), same run as the second | -0.204 +-0.058 ms | 8.189 / 7.999 ms |
| first build with the levels alone (`l2.dll`), 40 rounds, one run | -0.346 +-0.029 ms (12 cycles) | 8.264 / 8.029 ms |

| Nodes, each alone (`nodes.py`, three runs, minimum), ms | Base | New |
|---|---|---|
| 256 channels, encoder / decoder | 0.2736 + 0.0450 / 0.2541 + 0.0656 | 0.2763 / 0.2853 |
| 512 channels, encoder / decoder | 0.2380 + 0.0344 / 0.2243 + 0.0497 | 0.1967 / 0.2035 |
| DWConv 64, encoder / decoder | 0.0675 / 0.0824 | 0.0488 / 0.0585 |
| DWConv 128, encoder / decoder | 0.0567 / 0.0764 | 0.0311 / 0.0407 |
| **sum of all nodes, minimum / median** (67 and 63 nodes) | **6.905 / 7.040** | **6.630 / 6.754** |

The machine was shared by the other tracks throughout. A game of the user ran on the card from 21:12:54 to 22:00:05: no timing in this report falls in it.

## 1. What was slow, and the kernel that removes it

The base runs a level as `window_pair_e4` (one CTA per window of 64 tokens) and `dw_g`. At 1080p there are 40 windows at 512
channels and 135 to 144 at 256, on 26 SMs that hold one or two such CTAs: 40 windows are two waves, and in the bench the
first 26 windows alone take half the time of all 40 (0.117 of 0.238 ms).

`level_e4` (`native/level.cuh`) runs the window block, the DWConv block behind it and the linears folded around them as **one
launch of one CTA per SM**. A CTA owns a run of row tiles (4x4 pixels), equal to within one between the SMs. Only two
things cross from one CTA to another, through global memory: the keys and values of a window, and the value field of the
convolution. The CTAs meet twice, on a counter in global memory (section 3). Operands are staged in shared memory in fragment order
and weights are requested two k steps ahead of their products.

The products and their order are those of the base, so the output is the same bit for bit.

| Stand-alone bench, random operands of the real size, both directions (encoder / decoder) | Base: pair + `dw_g` | One launch | Difference |
|---|---|---|---|
| 512 channels, shape `8, 6, 6, 2, 2, 3` | 0.2734 / 0.2779 ms | 0.1976 / 0.2043 ms | -0.076 / -0.074 ms |
| 256 channels, shape `16, 11, 3, 1, 2, 2` | 0.3190 / 0.3241 ms | 0.2834 / 0.2826 ms | -0.036 / -0.042 ms |
| 128 channels, best of six shapes (`16, 24, 3, 1, 2, 2`) | 0.3268 / 0.3613 ms | 0.3459 / 0.3379 ms | **+0.019** / -0.023 ms |

At 128 channels the base has 540 windows for 26 SMs and no tail worth the name: the level kernel is slower in one direction and
the other five shapes are worse. Dropped there; not tried at 64.

**DWConv blocks of 64 and 128 channels: `dw_b`** (`native/dwb.cuh`). `dw_g` works on runs of 32 consecutive pixels: every value word is
loaded once for each of the three rows that use it, and a CTA waits for the L2 several times in a row. Here one warp owns a compact
block (8x8 pixels at 64 channels, 8x4 at 128) through convolution, projection, residual and up linear; the 6x6 words around a row
tile are requested together. One warp per CTA, 16 CTAs per SM. Same bits.

| Stand-alone bench, encoder / decoder, four rounds each | `dw_g` | `dw_b` |
|---|---|---|
| 64 channels | 0.068 to 0.070 / 0.077 to 0.111 ms | 0.043 to 0.047 / 0.063 to 0.073 ms |
| 128 channels | 0.058 to 0.063 / 0.081 to 0.083 ms | 0.031 to 0.041 / 0.041 to 0.042 ms |

## 2. What changed, by file and function

| File | Change |
|---|---|
| `native/level.cuh` (new) | `level_e4` and its helpers, `LevelShape` (launch shapes), `level_sync`, `level_leave` |
| `native/dwb.cuh` (new) | `dw_b`: `dw_g` for 64 and 128 channels with one warp per block of 8 x 8 or 8 x 4 pixels |
| `native/engine.cu` | below |

`pair.cuh`, `mid.cuh` and `window_e4.cuh` are untouched. `engine.cu` is made by `work/edit_engine.py [<base> <output>]`, byte-preserving, from
any `engine.cu` that still has its anchors (it applies to `flow`'s without a change):

- includes, after `pair.cuh`;
- `Layer`: member `wdwproject`; `layer`: fills it;
- `initialize`: `NR_LEVEL`, `NR_DWB`; `prepare_resample`: the up linears in unit order (`wup_`, `wup2_`); `allocate`: calls `prepare_levels()`;
- new, after `can_pair`: `LevelPlan`, `prepare_levels`, `level_fits`, `can_level`, `launch_level`;
- `pair_level`: one branch in front of `launch_pair`; `launch_dw`: one branch in front of `dw_g`;
- `~Engine`: logs how often the clock had to end a wait (section 3); six members at the end.

Outside the files of this track only `engine.cu` is edited, by the functions above.

Memory at 1080p: 17 MiB more on the card (keys and values of the windows 14.4 MB, the state between two stages at 256 channels 2.2 MB, second
copies of the DWConv projections and up linears in another order 1.0 MB). Computed from the allocations, not measured.

### Switches

| Switch | Meaning |
|---|---|
| `NR_LEVEL` (bit mask, default 12) | 4: 256 channels, 8: 512 channels as one launch. +16: only the encoder, +32: only the decoder. 0: the kernels of before |
| `NR_DWB` (bit mask, default 3) | 1: 64 channels, 2: 128 channels on `dw_b`. 0: `dw_g` |

`NR_LEVEL=0` and `NR_DWB=0` together launch exactly what the base launches.

## 3. The counters: why every wait ends, and the watchdog

`level_sync` is a barrier across the grid: thread 0 of a CTA adds one to a counter and reads it until it holds the number of CTAs.
A launch passes two of them.

**In normal running every wait ends because every CTA arrives.**
- The kernel is launched with `cudaLaunchCooperativeKernel`. The CUDA Programming Guide (section 4.4, Cooperative Groups,
  docs.nvidia.com/cuda/cuda-programming-guide) requires this launch for a synchronisation of the whole grid and leaves co-residency
  to the number of blocks, with one block per SM as its example: that is this grid (`prepare_levels`, `PER_SM` = 1). A grid that does not
  fit is refused (`cuda.h`, `cuLaunchCooperativeKernel`; seen in the bench: "too many blocks in cooperative launch"). In a captured graph the node
  keeps the attribute (`CU_LAUNCH_ATTRIBUTE_COOPERATIVE`).
- A CTA passes each `level_sync` once, whatever its share of the row tiles (even none): the calls are outside every loop and every
  condition that depends on the data. Between them it runs loops with bounds fixed at launch, and waits for nothing else.
- So all CTAs reach counter 0, then all reach counter 1.

**If that should ever not hold, the clock ends the wait.** The loop stops after 2^27 cycles of `clock64()` (about 50 ms at 2.5
GHz). This needs nothing from another CTA. Two waits a launch and four launches a frame bound the worst frame at about 0.45 s,
under the 2 s after which Windows resets a driver. The released CTAs finish, CTAs that were not resident then start, and all end.

**The counters are zero again after the launch, released or not, as long as every CTA of the grid runs in the end.** `level_leave` adds to
a last counter without waiting; the CTA that brings it to the full number clears all of them. By then every CTA is past the other two
counters, so nothing can read or add to them any more. A CTA that never runs at all means a failed launch, after which the CUDA context is unusable anyway. The next kernel of the chain starts after this one has ended.

Limits, for whoever changes the graph:
- **Two level launches must never run at the same time**: they share the counters and the `hold` buffer, and two cooperative grids that
  each hold half of the card would wait for each other until the clock releases them. In the chain, and in `flow`'s graph where
  an unknown kernel waits for everything in front of it, they cannot.
- After a release the picture of that frame is wrong (keys or values of the frame before). A fifth counter counts the released waits and
  the engine writes a WARNING with the number into its log when it is destroyed; nothing reports it during the run.

**The release was forced and works** (`bench.cu -DWATCHDOG`, 512 channels, both directions): a grid of 26 CTAs told to wait for 27. The launch
ended after 109.5 and 109.8 ms, two waits of 2^27 cycles; the counters read 26 26 0 26 (the third is not used), 52 waits counted; after clearing them
the next launch gave the right output, 0 bytes different. In normal launches the counters read 0 0 0 0 afterwards.

## 4. Quality

**Full gate on `final.dll`: PASS, 154 of 154 frames bit-identical to the base's FP8** on all seven sets (mean MSE ratio 1.00 on each),
second run identical, FP16 path identical (`work/gate_full.txt`). With `NR_LEVEL=0 NR_DWB=0`: quick gate PASS, 54 of 54 identical (`work/gate_off.txt`).
The four-image and the SM75-only builds compile; at 1280x720, five frames of `smoke.py`, their outputs equal the base's DLLs byte for byte (the SM75 DLL
run on this card with `NR_ALLOW_NEWER_SM=1`).

## 5. With `flow`'s bands

Measured on `flow`'s sources with this track's edits added: `merge/native/` (made by `edit_engine.py` from `flow`'s `engine.cu`; `flow.cuh` changed by
`merge/flow_cuh.diff`, plus one line in `flow_replay`'s signature list). Quick gate on it: PASS, 54 of 54 frames bit-identical
(`work/gate_flow2.txt`). `merge/native/out/both.dll` is built from these sources. The timings below were made with the build before it,
`both_measured.dll`, which still held the dropped `strip` kernels, switched off (`NR_STRIP=0`); the kernels that ran are the same.

| 1920x1080, `both_measured.dll`, paired against `flow` alone (`NR_LEVEL=0,NR_DWB=0`) | Paired difference | Median, `flow` / with this track |
|---|---|---|
| levels and `dw_b` (`NR_LEVEL=12,NR_DWB=3`), 60, 60 and 90 rounds | **-0.166 +-0.090, -0.119 +-0.052, -0.147 +-0.028 ms** | 7.820 / 7.627, 7.335 / 7.192, 7.414 / 7.265 ms |
| levels alone (`NR_LEVEL=12,NR_DWB=0`), 60 rounds, two runs | -0.121 +-0.056, -0.037 +-0.029 ms | 7.820 / 7.670, 7.335 / 7.348 ms |
| `dw_b` alone (`NR_DWB=3`), 60 rounds, one run | -0.035 +-0.051 ms | 7.269 / 7.291 ms |
| 512 channels and `dw_b` (`NR_LEVEL=8,NR_DWB=3`), same run | +0.001 +-0.039 ms | 7.269 / 7.340 ms |

So about half of this track's gain survives the bands, and it needs both levels and `dw_b`. Both on is the setting to merge.

**What `flow.cuh` must know:**

| Kernel, name in the graph | Launch | What to do |
|---|---|---|
| `level_e4<C, LevelShape<C>, MANY, IN, UP, 2, 7>` (256 and 512 channels, both directions) | (CTAs = min(SMs, row tiles), 1, 1), cooperative, one argument (`LevelJob`) | **Leave it whole: an unknown kernel waits for everything in front of it and everything behind waits for it, which is what it needs.** But copy its launch attributes to the new node: `cuGraphKernelNodeGetParams` does not carry the cooperative attribute, and without it nothing guarantees that the CTAs are all resident. One line in `build` (`cuGraphKernelNodeCopyAttributes(node, k.source)`) and a member `source` |
| `dw_b<C, R, UP, LIMIT>` (64 and 128 channels) | (blocks(w, 8) x blocks(h, 2R), 1, 1) CTAs of 32 threads; arguments `state, value, width, height, taps, project, gain, up, up_second, low, start` | Kind `DEPTHWISE`: `C` first template argument, up linear when the third is not 0, `low` is argument 9 and `start` 10 (8 and 9 in `dw_g`). A band is whole rows of blocks of 2R pixel rows, `start` = first row of blocks x blocks per row. `need` and `first_needed` as for `dw_g` |
| `window_pair_e4`, 64 and 128 channels | unchanged | as today |

- **Why a level cannot be cut into bands**: a window's keys come from up to four row tiles of its row of windows, and those can sit in different CTAs
  of the launch, so stage B of a band would need stage A of the whole row of windows; and each band would have to keep one CTA per SM and its own
  counters. Two level kernels at once are ruled out in any case (section 3).
- **The two do overlap in what they save.** Bands hide the tail of `window_pair_e4` and `dw_g` at 256 and 512 channels by starting the
  next kernel's bands on the idle SMs; the level kernels remove the same tails by giving every SM the same work, and with them the
  neighbours of a level cannot start early. The table above is the test of whether they add up.
- The log line "kernels in up to 6 bands" falls from 24 to 16 with the levels on: the eight kernels at 256 and 512 channels are now four
  launches that stay whole. With `dw_b` on and not registered it would fall further, and 64 and 128 channels would lose their bands.

## 6. Tried and dropped

| What | Numbers |
|---|---|
| Level kernel at 128 channels, six shapes | table in section 1; the others +0.017 to +0.137 ms (encoder), -0.002 to +0.037 (decoder) |
| Weights of the level kernels through a texture (`NR_LEVEL_TEX=1`), after `half`'s finding that a missing global load holds back later shared loads | 512 channels, four shapes: -0.070 to -0.078 / -0.080 to -0.087 ms against the base, the plain loads -0.076 / -0.074. 256 channels, six shapes: the engine's shape -0.039 / -0.034, plain loads -0.036 / -0.042. It would also need all weights of the level in one allocation. Off |
| Activation of a unit between the products of the next (`SPREAD`) | 512: 0.2107 against 0.2131 and 0.2155 against 0.2177 ms, within the noise. 256: 0.297 against 0.280 and 0.324 against 0.290 ms, slower |
| Straight-line job without per-row-tile branches (`NR_LEVEL_EXACT`) | isolated feed-forward 19.4 against 19.8 cycles per MMA at 256; nothing in the kernel. Off |
| Warps of a sub-core started 600 and 1200 cycles apart, so that epilogues meet the other's products | no gain at 256 (0.292 to 0.300 ms at any stagger) |
| Window kernels without barriers: `strip_pair_e4` (64 channels, one warp a window, state in registers), `half_pair_e4` (128, two warps) | bench, best shape, against `window_pair_e4`: -0.015 / -0.007 ms at 64, -0.004 / -0.010 at 128, same bits. **Frame: the encoder's two on or off, 90 rounds: -0.002 +-0.036 ms.** Out of the engine; code in `bench/strip.cuh` |
| 8 warps with larger jobs at 256 | 0.2792 to 0.3076 ms; 16 warps with small jobs are as good or better |

**What bounds these kernels** (ablations, wrong output on purpose): at 512, no weight traffic 0.188 of 0.198 ms, no epilogues 0.188, no MMAs
0.167. At 256: no weight traffic 0.268 of 0.284, no epilogues 0.264, no MMAs 0.232. No single one of them is the limit; the MMA unit
is busy 60 to 75 % of the time. The L2 gives one CTA of 8 warps 16 bytes a clock and SM (about 1000 GB/s for the card), and two CTAs per
SM 32: half of what the kernels could use, and nothing found changes it with one CTA.

## 7. How to build and reproduce

    python swarm/r4/mid/work/edit_engine.py
    sh swarm/r4/tools/build.sh mid final.dll                              # development build
    sh swarm/r4/mid/work/ab.sh 60 <name> native/out/compact_nr.dll swarm/r4/mid/native/out/final.dll   # frame
    FULL=1 sh swarm/r4/tools/build.sh mid final_full.dll                  # four images; SM75=1: the SM75-only DLL
    sh swarm/r4/mid/bench/multi.sh v512 -DBC=512 -DVAR=512                # stand-alone bench, shapes in bench/variants.h
    sh swarm/r4/mid/bench/multi.sh wd -DBC=512 -DWATCHDOG                 # the forced release of section 3
    sh tools/gpu.sh sh swarm/r4/mid/bench/run.sh 60 36 v512               # 120 72 at 256, 240 144 at 128, 480 288 at 64

`bench/l2.cu`, `l2b.cu` probe the L2, `mma.cu`, `alu.cu`, `ov.cu` the MMA unit and what fits beside it, `ffn.cu` the feed-forward alone.

`nodes.py` needs `cublas64_13.dll` and `cublasLt64_13.dll` beside the DLL: they are hard links to those in `native/out/` (no disk space). DLLs left in
`native/out/`: `final.dll` (development build, to merge), `final_full.dll`, `final_sm75.dll`. Raw output: `work/*.txt`, `bench/out/*.txt`.

## 8. What remains (estimates)

- 256 channels: the MMAs at 16 cycles each fill 61 % of the kernel's 0.284 ms. The two rounds a CTA needs there spill
  the state through global memory; more row tiles in shared memory do not fit. 0.02 to 0.04 ms if a shape with one round were found.
- The feed-forward runs at 19 to 21 cycles per MMA and sub-core where the unit alone takes 16 to 17: its FP16 epilogues (2 cycles an
  instruction, 4 a conversion) compete with the products. 0.02 to 0.03 ms over the four kernels, if an epilogue could be hidden completely.
- The 128-channel decoder gains 0.023 ms with the level kernel in the bench; as `NR_LEVEL=14` it can be tried on the frame once `level_fits`
  allows 128 channels. Not built.

## 9. Not verified

Any other card (the `sm_89` image compiles and has not run); the clock release inside the engine (it was forced in the bench only); the
picture in game; the frame on a quiet machine; the combination with `global`, `half`, `edges`, `prune` and `quant`; resolutions other
than those of the gate; the level kernels when the graph is launched on two streams at once (the engine never does).

## 10. Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | native, V1 FP8, `compact_nr.dll` (base of round 4) | DWConv, `.qcal` | A, native | 1920x1080 | 8.308, 7.965, 7.792 ms | `ab.py` 60 rounds, three runs, two engines interleaved, machine shared with other tracks | swarm/r4/mid |
| 2026-12-23 | native, V1 FP8, levels of 256 and 512 channels as one launch, DWConv 64 and 128 on `dw_b` (`NR_LEVEL=12`, `NR_DWB=3`) | DWConv, `.qcal` | A, native | 1920x1080 | 7.757, 7.609, 7.496 ms | same runs; paired -0.506, -0.402, -0.321 ms; bit-identical, full gate PASS | swarm/r4/mid |
| 2026-12-23 | the same kernels, earlier build | DWConv, `.qcal` | A, native | 1920x1080 | 8.206, 7.851 ms (base 8.557, 8.189) | three engines, 60 rounds; paired -0.302, -0.301 ms; levels alone -0.204 ms | swarm/r4/mid |
| 2026-12-23 | `flow`'s banded graph, without / with the kernels of `mid` | DWConv, `.qcal` | A, native | 1920x1080 | 7.820 / 7.627, 7.335 / 7.192, 7.414 / 7.265 ms | `swarm/r4/mid/merge/`; paired -0.166, -0.119, -0.147 ms; quick gate bit-identical | swarm/r4/mid |
| 2026-12-23 | sum of nodes, base / new | DWConv, `.qcal` | A, native | 1920x1080 | 6.905 / 6.630 ms (minimum), 7.040 / 6.754 (median) | `nodes.py`, three runs, 67 and 63 nodes | swarm/r4/mid |
| 2026-12-23 | four-image build, base / new | DWConv, `.qcal` | A, native | 1280x720 | 4.328 / 4.094 ms | `smoke.py`, 5 frames, one run each, not interleaved; output identical | swarm/r4/mid |
