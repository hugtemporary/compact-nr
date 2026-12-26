# swarm/r4/half: encoder.0.*, decoder.0.* (32 channels at half resolution), round four

2026-12-23. RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 8 GB, driver 621.47), DWConv model
(`native/out/model_dwconv.fp16` with its `.qcal` and `.gcal`), V1 FP8 path, 1920x1080 (padded 1920x1152) unless
stated. Every number was measured in this session through `tools/gpu.sh`. Base is `native/out/compact_nr.dll`. The
machine was shared with six tracks and their compilers: the same base read 8.0 to 8.7 ms on the frame and its two pairs
0.47 to 0.65 ms in the bench, so only interleaved ("paired") differences count.

## Result

**The four launches are two, the frame is 0.34 to 0.58 ms faster at 1080p, and the output is the base's bit for bit.**

| Frame (`tools/bench/ab.py`, blocks of 6 frames alternating in one process) | Paired difference, new - base (ms) |
|---|---|
| 1920x1080, `final.dll`, four runs (90 rounds) | **-0.577, -0.582, -0.387, -0.551** (medians 7.66, 7.68, 8.18, 8.27 against 8.28, 8.28, 8.59, 8.69) |
| 1920x1080, build before the last edit (`duo6.dll`: source reads without the guard, same output), three runs (60 rounds) | -0.339, -0.339, -0.486 (7.76, 7.77, 7.68 against 8.07, 8.15, 8.21) |
| 1280x720, `final.dll`, one run; `duo6.dll`, two runs | -0.150; -0.202, -0.178 |
| 2560x1440, `final.dll`, one run; `duo6.dll`, two runs | -0.628; -0.931, -0.879 |
| 1920x1080, `final.dll` with `NR_DUO=0` | +0.001 |

Count on 0.34 ms: that is the smallest of the seven runs and what the kernels alone explain. The rest came and went with
the load of the machine.

| Graph node (`swarm/r4/tools/nodes.py`, three alternating runs, minimum / median, ms) | Base | New (`duo6.dll`) |
|---|---|---|
| `encoder.0.0` | 0.234 / 0.245 | } 0.360 / 0.385 |
| `encoder.0.1` + pool | 0.269 / 0.476 | |
| `decoder.0.0` + merge | 0.310 / 0.321 | } 0.314 / 0.340 |
| `decoder.0.1` | 0.259 / 0.281 | |
| the four blocks, minima | 1.072 | **0.674** |
| all nodes, minima (67 / 65) | 7.052 | 6.607 |

The base's nodes were disturbed in that series; against the quiet readings of `RULES.md` (0.24 + 0.27 + 0.25 + 0.22 =
0.98) the gain is 0.31 ms. In the stand-alone bench the pairs take 0.374 and 0.356 ms against 0.531 and 0.513 (minima of 100
launches; paired -0.157 and -0.166). Four-image and SM75-only builds pass (`FULL=1` 28 min, `SM75=1` 96 s on the loaded
machine); the four-image DLL is bit-identical to the base on the smoke sequence, the SM75-only DLL to
`native/out/compact_nr_sm75.dll`. `sm_89` compiles `duo32_e4` to 167 registers, `sm_120` to 156 (encoder) and 168 (decoder).

## What changed

Two launches instead of four. `duo32_e4` (new header `native/duo32.cuh`) runs both blocks of a pair in one kernel; the
state between them stays in registers. Same products added in the same order as `onepass32_e4`, so the output is the
same bit for bit. In the order of what each step bought in the stand-alone bench (pair of launches of the base = 100 %):

| Step | Pair time |
|---|---|
| Both blocks in one kernel, 3x3 convolution by partial sums, one launch wave of equal parts, tables loaded in one go | 83 to 86 % |
| Source row through the texture unit instead of a global load | 81 to 83 % |
| Conversions chained (`e4quad`), addresses kept in registers, two steps per loop pass (no copies between rows) | 76 to 79 % |
| A lane owns two adjacent pixels | 73 to 75 % |
| Unequal shares for the CTAs of one SM | 73 to 74 % |
| Exchanged rows laid out without bank conflicts | 69 to 71 % |

- **One kernel for two blocks.** A block's step lags: block A's value on row y, A's output (B's input) on row y - 1, B's
  output on row y - 2. Strips overlap by 2 pixels a side (60 of 64 written: 16 strips are exactly 960 pixels), a CTA
  recomputes 4 rows where it starts.
- **Convolution by partial sums.** A value row goes at once into the three output rows it reaches; two unfinished sums
  wait in registers. One value row per block in shared memory instead of a ring of three, 2 shared reads of values a
  step instead of 18. The `edges` track found the same thing independently.
- **All weights in shared memory**, 16 bytes a load for two MMAs: 156 to 168 registers, three CTAs of four warps an SM.
- **Texture reads.** A plain global load that misses holds back every later shared load of its warp until its data is
  back, about 600 clocks (`bench/order2.cu`); `tex1Dfetch` and `cp.async` do not. Reads outside the field are not
  issued (the current CUDA documents do not say what an out-of-range fetch of a linear texture returns).
- **Rows g and g + 8 of a lane are the adjacent pixels 2g and 2g + 1.** Half of the convolution's neighbours, the pooling
  pair and the merge's interpolation are then in the lane's own registers.
- **Shares.** Three CTAs of one SM with equal work ended at 273, 324 and 367 us, always in launch order (the schedulers
  prefer the oldest). With shares 1.31 : 1 : 0.69 they end at 354, 355 and 350 us (`bench/tpt.cu`).

### Files

| File | Change |
|---|---|
| `native/duo32.cuh` (new, mine) | `duo32_e4<WARPS, T, KIND, FRAGMENT>`: KIND 1 encoder pair with the pooled output, 2 decoder pair with the merge, 0 plain (bench only). Helpers `duo_load`, `duo_mma`, `duo_ffn`, `duo_conv`, `duo_publish`, `duo_keep`, `e4quad` |
| `native/mid.cuh` (`mid`'s) | `dw_g`: template parameter `FM = false`; with it the folded up linear's result is stored in fragment order (one line) |
| `native/engine.cu` | below |

`engine.cu`, by function (byte-preserving script `work/e2.py`, run on a clean copy: `python work/e2.py <native folder>`):

- includes: `duo32.cuh` after `onepass32.cuh`;
- `EngineResources`: `texture()`, `textures`, destroyed before the memory;
- `initialize`: `NR_DUO`;
- `launch_dw`: at 64 channels, `dw_g<..., true>` for the folded up linear when the pairs run;
- new `duo32()` after `onepass32()`;
- `pipeline`: `duo_level0_` (when the pairs may run), one branch in the encoder loop, one in the decoder loop;
- members `duo_`, `duo_level0_`.

**Switch.** `NR_DUO=0` is the base's path, bit for bit. Default on. The pairs also stand aside by themselves when a
condition is missing: one-term tables (`.qcal` present), `NR_ONEPASS_ORDER`, `_POOL`, `_MERGE`, `NR_PAIR` bits 1, 2, 4 and
32, `NR_RS_OLD` bits 4 and 8.

**Conflicts to expect at the merge.** `mid`: `dw_g`'s signature and its up-linear tail, `launch_dw`. The state between
encoder and decoder at level 0 and the merge's low field are now in fragment order: a kernel of another track that reads
`states_[0]` behind the encoder, or writes `up_scratch_` for level 0, must follow (`fragment_channel32`). `edges`:
`first`'s pooled output and `last`'s low input stay as they were. `flow`: two graph nodes fewer (65).

## Quality

**Bit-identical to the base.** Full gate (`tools/quality/gate.py`, `native/out/fin_n.dll`, the same file as `final.dll`;
output in `exp/gate_full.txt`): VERDICT PASS; FP8 output equal to the base's on all 154 frames (largest difference 0),
FP16 path equal on all 154, repeat run equal. Mean MSE against FP16, new / base: seq-004102 1.49e-4 / 1.49e-4,
seq-003135 7.60e-5 / 7.60e-5, six 1.59e-4 / 1.59e-4, synth 1.25e-4 / 1.25e-4, six-720 1.45e-4 / 1.45e-4, six-1440
1.65e-4 / 1.65e-4, six-1366 1.45e-4 / 1.45e-4: ratio 1.000 on every set.

`exp/switches.py` (smoke sequence, new against base with the same switches), all bit-identical:
default, `NR_DUO=0`, `NR_QCAL=0`, `NR_PAIR=31`, `NR_PAIR=59`, `NR_ONEPASS_ORDER=0` at 1280x720; default,
`NR_ONEPASS_ROWS=0`, `NR_ONEPASS_SKIP8=0`, `NR_FP16=1` at 1920x1080; default at 1366x768, 256x144 and 2560x1440. That run
was made on `fin_f.dll`, which differs from the final DLL by the order of the pooled field only (next section; not kept); the final DLL was checked at 1280x720 and by the gate.

## The leads of the brief, settled

- **Does DRAM bound these kernels?** Not the kernels as they were: with source and destination rows folded into 64 rows
  that stay in the L2, the four take 0.201 / 0.240 / 0.244 / 0.185 ms instead of 0.223 / 0.255 / 0.256 / 0.209 (5 to 12 %,
  `bench/probe.cu`). But it is the next wall: the state traffic of one block alone, no arithmetic, takes 0.215 ms
  (330 GB/s), so a faster single block gains nothing (`half32_e4`, 8 fat warps, weights in registers: 0.212 against
  0.223). Both had to be lowered together, which is what form (a) does.
- **(a) streaming fusion**: built, see above.
- **(b) band-interleaved launches over a ring in the L2**: not built; its bound is above (a). It keeps the L2 traffic of the
  state between the blocks and all four sets of launches: the best single-block kernel with everything in the L2 was
  0.205 to 0.209 ms, 0.41 to 0.42 a pair, when the first fused version took 0.39 to 0.40.
- **(c) a cheaper format between the blocks**: without object, that state is no longer in memory.
- **Pooled write in accumulator order**: the shared tile and the 133 registers are gone with the fused kernel. What
  is left of the lead, four 4-byte stores against one of 16 bytes, is 0.005 to 0.013 ms in the bench. Built with the matching
  gather in `window_pair_e4` (`IN = 5`, script `work/e3.py`, `fin_f.dll`): bit-identical, and on the frame -0.588, -0.538,
  -0.396 ms against -0.577, -0.582, -0.387 without it, same runs; the window kernel's node read 0.393 against 0.312 ms
  (minima). No gain; left out, so `pair.cuh` is unchanged.

## What bounds these kernels (microbenchmarks, `bench/units.cu`, `bench/lat.cu`)

Per sub-core and warp instruction, at 2.4 GHz: QMMA 16 clocks (latency 29 to 35), FP16x2 arithmetic 2 (latency 5), F2FP to
E4M3 about 4 alone and nearly free beside MMAs, integer 1.2, FP32 fma 1. Shared memory gives 128 bytes a clock for the
whole SM: a 16-byte load by a warp is 16 clocks of a sub-core's share. MMAs do not overlap freely with the rest: 40 QMMA
take 0.264 us, the other instructions of a step 0.238, together 0.380. Before the last step of the table the encoder
kernel ran 687 000 clocks for 366 row-steps a sub-core, 1880 a step of two blocks, against about 1820 for that mix
with no dependency at all. So what
is left is the instruction count, not scheduling or memory.

An ablation can lie: replacing the weight loads by constants made the kernel 41 % faster, because ptxas then merged
identical MMAs (68 left of 160). I first read it as "bound by shared loads".

## Tried and dropped (bench, paired difference to the base pair, encoder / decoder; compare within a row)

| Attempt | Result |
|---|---|
| Two rows a step (`duo_v8*.cuh`, `duo_x8*.cuh`): each weight load serves four MMAs, shared loads 132 to 70 per two rows; 24 to 216 bytes of spills, four barriers | -0.166 / -0.147 against -0.167 / -0.166; shares 52 and 64 no better |
| T = 2, 32 pixels a warp, eight warps (`x4:*:4:2:52`) | -0.156 / -0.126 against -0.154 / -0.158 |
| SiLU in three operations, `d + \|d\| (1 - z^2)`, z = sat(1 - \|d\| s / 4) (`duo_v7.cuh`): not bit-identical | -0.140 / -0.136 against -0.141 / -0.136, repeated: no gain |
| Taps and gains as kernel parameters (`duo_v6.cuh`) | -0.108 / -0.079 against -0.141 / -0.136: spills |
| Value rows exchanged by pairs of column tiles, no moves (`duo_v5.cuh`) | -0.084 / -0.091 against -0.141 / -0.136 |
| Shares 34, 46 instead of 40 | within 0.008 |
| One block, weights in registers, 8 warps of 32 pixels (`half32.cuh`) | 0.212 against 0.223 ms alone: the DRAM wall |
| 104 parts of 4-warp CTAs instead of 78 | +0.02 to +0.03 ms |

## How to build and reproduce

    python swarm/r4/half/work/e2.py <clean copy of native>          # with duo32.cuh beside it
    sh swarm/r4/tools/build.sh half final.dll -Xptxas -v              # duo32_e4: at most 168 registers, or a CTA is lost
    # frame; every switch against the base; nodes
    CUDA_PATH=... sh tools/gpu.sh python tools/bench/ab.py 60 native/out/compact_nr.dll swarm/r4/half/native/out/final.dll
    sh tools/gpu.sh python swarm/r4/half/exp/switches.py native/out/compact_nr.dll swarm/r4/half/native/out/final.dll 1280 720 6 - NR_DUO=0
    python swarm/r4/tools/nodes.py 3 1920 1080 native/out/compact_nr.dll swarm/r4/half/native/out/final.dll
    # the pairs alone, bit identity and time, several versions side by side (10 to 60 s to build): version:kind:warps:T:jobs
    sh swarm/r4/half/bench/run.sh 60 cur:1:4:1:78 cur:2:4:1:78

`cur` is `native/duo32.cuh`; `bench/README.txt` says what each file there is.

## What remains (estimates, not measurements)

- `first` and `last` with the same means (chained conversions, adjacent pixels, texture reads, one wave with unequal
  shares): not tried here, the `edges` track owns them.
- Strip waste at other sizes: 60 written pixels a strip fit 960 exactly, but 672 (720p) needs 12 strips for 11.2 and
  1280 (1440p) 22 for 21.3: 3 to 7 % of the pairs there.
- SiLU in three operations and residuals folded into the next scale: fewer instructions, other rounding; the first gave nothing.

## Not verified

- **The size of the frame gain depends on the state of the machine**: 0.34 to 0.58 ms over seven runs, more than the
  0.32 ms the two pairs lose in the bench. The cause of the difference is not known. No run was made on a quiet machine.
- The `sm_89` image (RTX 40) is compiled, not run. There the number of parts follows the SM count and the CTAs that
  fit; the shares (`SKEW`) were tuned for three CTAs an SM on this card only.
- 168 registers is the compiler's choice under `__launch_bounds__`; another toolkit may spill.
- In game, and with frame generation: not run. No picture was looked at: the output is the base's.

## Ledger rows (ready to paste)

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | native, V1 FP8, + `half` track of round four: encoder.0.* and decoder.0.* as two launches of `duo32_e4` (`NR_DUO`, on); development build, SM120 image (`swarm/r4/half/native/out/final.dll`) | DWConv, `.qcal` and `.gcal` present | A, native, shared with six tracks | 1920x1080 | 7.66 to 8.27 ms | interleaved with the base (`native/out/compact_nr.dll`) in one process, blocks of 6 frames, 90 rounds, four runs: 7.662, 7.677, 8.177, 8.274 against 8.278, 8.279, 8.588, 8.687, paired -0.577, -0.582, -0.387, -0.551; build before the last edit, 60 rounds, three runs: paired -0.339, -0.339, -0.486. `NR_DUO=0`: +0.001. Quality gate full mode PASS, FP8 output bit-identical to the base on 154 frames | [docs/reports/round4/half.md](../../docs/reports/round4/half.md) |
| 2026-12-23 | native, V1 FP8, `half` track of round four, against the base | DWConv, `.qcal` and `.gcal` present | A, native, shared | 1280x720 | 4.23 ms | 4.231 against 4.404 (paired -0.150, 60 rounds); build before the last edit: paired -0.202, -0.178 | [docs/reports/round4/half.md](../../docs/reports/round4/half.md) |
| 2026-12-23 | native, V1 FP8, `half` track of round four, against the base | DWConv, `.qcal` and `.gcal` present | A, native, shared | 2560x1440 | 14.19 ms | 14.186 against 14.767 (paired -0.628, 40 rounds, noisy: quartiles -1.01 to -0.34); build before the last edit: 12.864 and 12.989, paired -0.931, -0.879 | [docs/reports/round4/half.md](../../docs/reports/round4/half.md) |
| 2026-12-23 | native, V1 FP8, `half` track of round four, graph nodes (`NR_NODES=1`, three alternating runs, minimum) | DWConv | A, native, shared | 1920x1080 | n/a (per node) | encoder pair 0.360 against 0.234 + 0.269, decoder pair 0.314 against 0.310 + 0.259 (the base disturbed; quiet 0.25 + 0.22); all nodes 6.607 (65) against 7.052 (67) | [docs/reports/round4/half.md](../../docs/reports/round4/half.md) |
| 2026-12-23 | one-pass half-resolution kernels launched alone (`swarm/r4/half/bench`): what bounds them | DWConv shapes | A | 1920x1080 | n/a (per kernel) | state traffic of one block without arithmetic 0.215 ms (330 GB/s); the four base kernels with source and destination kept in the L2: 0.201, 0.240, 0.244, 0.185 against 0.223, 0.255, 0.256, 0.209. A global load that misses delays the warp's later shared loads by about 600 clocks, a texture fetch or `cp.async` does not. QMMA 16 clocks a sub-core, FP16x2 2, 16-byte shared load 16 (its share of 128 bytes a clock an SM) | [docs/reports/round4/half.md](../../docs/reports/round4/half.md) |
