# swarm/mid: DWConv blocks of 64 to 512 channels, and what the CUDA graph executes

Agent "mid", 2026-12-22. Everything below was measured here, on the RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 32 MB L2,
100 KB shared memory per SM, driver 621.47), DWConv model `native/out/model_dwconv.fp16`, 1920x1080 (padded
1920x1152), V1 FP8 path with default settings, SM120 image, unless a line says otherwise.

## Result

| What | Before (base DLL) | After (this copy) | Method |
|---|---|---|---|
| Whole frame, CUDA graph | 31.98, 31.48, 31.64 ms | 28.74, 28.36, 28.02 ms | `smoke.py --frames 24`, GPU median, three alternating pairs base/new |
| Same DLL, `NR_MID=0` (old kernels) | | 31.93 ms | one run right after the pairs |
| DWConv blocks 64 to 512 (8 blocks) | 4.05 ms | 1.82 ms | `NR_PROFILE=1` (synchronize per stage), base and new back to back |
| Feed-forward of the window blocks 64 to 512 (8 blocks) | 1.97 ms | 0.85 ms | same two profiles |
| The 24 kernels concerned, hot, as graph nodes | 4.90 ms | 2.29 ms | `NR_NODES=1` (see below) |

Median of the pairs: 31.64 ms to 28.36 ms, 3.3 ms less per frame. The output is **bit-identical** to the base FP8
path (see Quality), so nothing changes visually.

The stage did not reach 4x. It went 2.2x (profile) and is now bound by the tensor cores in its largest phase
(see "Where the time is now").

## What changed and why

### 1. The finding: weight loads, not MMAs, were 80 % of `ffn_e4`

Ablation of `ffn_e4` (with value projection) in the microbenchmark (`bench/`, random data, 40 launches back to back):

| C | full | no MMA | no SiLU | no E4M3 conversions | constant B (no weight loads) | none of them |
|---|---|---|---|---|---|---|
| 64 | 0.232 ms | 0.230 | 0.230 | 0.231 | **0.053** | 0.039 |
| 128 | 0.306 | 0.312 | 0.303 | 0.304 | **0.056** | 0.051 |
| 256 | 0.317 | 0.326 | 0.319 | 0.314 | **0.045** | 0.041 |

With weights stored `[N][K]`, a B load of `batch4` reads 4 bytes from each of 8 weight rows, K bytes apart: one
instruction touches 8 cache lines to fetch 128 bytes, twice per MMA. Probe on the same card: the MMA
`m16n8k32 e4m3` runs at 15.7 to 16.1 G MMA/s with operands in registers and at the same rate with B loads from a
small contiguous buffer. So the loads are free when they are contiguous, and the scatter was the whole cost.

### 2. Fragment-major weights (`pack_e4m3_fm`, `batch4f` in `native/mid.cuh`)

Same bytes, same scale, same K permutation, same second term; reordered inside each block of 32 weight rows (one
`batch4`) so a warp reads them front to back: 16 bytes per lane, 512 contiguous bytes per load instruction, one
load per two MMAs. `batch4f` has the signature of `batch4` (`row` must be a multiple of 32, offsets whole blocks,
which every caller already satisfies). The engine keeps the `[N][K]` copies for the kernels of other agents.

`ffn_e4` and `dw_project_e4` with only that change (`bench/fm_only.cuh`), per kernel, hot:

| C | ffn+value base | FM | dw_project base | FM |
|---|---|---|---|---|
| 64 | 0.234 ms | 0.117 | 0.107 | 0.117 |
| 128 | 0.306 | 0.125 | 0.107 | 0.104 |
| 256 | 0.315 | 0.158 | 0.117 | 0.082 |
| 512 | 0.203 | 0.117 | 0.185 | 0.117 |

### 3. Group kernels (`ffn_g`, `dw_g` in `native/mid.cuh`): a weight fragment feeds R row tiles

A unit of 16*R consecutive pixels is shared by G warps, one per channel group of the feed-forward (G = C/32, 8 at
512 channels). Each warp applies every B fragment it loads to the R row tiles of the unit (`batchr`): R times fewer
weight bytes per MMA, and no two warps of a unit read the same weights. The group's chain expand, SiLU, mid stays
in registers (R sets); the mid result crosses to the other warps as A fragments in shared memory, as `to_fragment`
produced them, so the K permutation of the contract weights still applies. Contract, residual and value
projection: each warp takes its share of the column batches. In `dw_g` a lane keeps the same four channels for the
whole kernel, so its 18 tap words are loaded once instead of once per pixel (27 loads per word become 9).

Shapes (`MidShape` in `mid.cuh`), per kernel, hot, final build of the bench:

| C | ffn: R, units per CTA | ffn+value | ffn only | dw: R, units per CTA | dw_project | block | base block |
|---|---|---|---|---|---|---|---|
| 64 | 2, 2 | 0.109 ms | 0.101 | 1, 2 | 0.100 | 0.209 | 0.341 |
| 128 | 2, 1 | 0.117 | 0.087 | 1, 1 | 0.073 | 0.190 | 0.412 |
| 256 | 4, 1 | 0.123 | 0.095 | 4, 1 | 0.056 | 0.179 | 0.432 |
| 512 | 2, 1 | 0.093 | 0.066 | 2, 1 | 0.043 | 0.137 | 0.388 |

In the frame the gain at 512 channels is larger than these hot numbers: with weights cold the base kernels took
0.31 (ffn+value) and 0.36 ms (dw_project) there against 0.20 and 0.18 hot (first table of "Graph nodes").

`NR_MID=0` selects the kernels of `fp8.cuh` again in the same DLL. The older images (SM75, SM80) are untouched:
the new kernels have empty bodies there, as `fp8.cuh` does, and the FP16 path does not reach them.

### One pass (ffn + value + conv + project in one kernel): not done, with the numbers

At these levels the value field is 1 to 9 MB and sits in the 32 MB L2; the kernels are bound by compute and weight
fetch, not by that traffic. One pass needs the value of a halo. A CTA owns pixels that are consecutive in a row,
so a one-pixel halo around 16-pixel-wide tiles costs at least 1.4x the feed-forward and value work (16 px for 14
useful, and N+2 rows for N). What it would save: one launch (an empty kernel on these grids takes 0.006 to
0.010 ms), one read of the state into shared memory (0.010 ms, phase 1 of `ffn_g` below) and the value write.
From those measured parts: about 0.03 ms saved against about 0.04 ms added per block (0.4 x the 0.11 ms of
ffn+value). It was not written, so this is an estimate, not a measurement of the kernel.

### Weights staged in shared memory with `ldmatrix` (N8 item 5): not done, with the numbers

The probe shows a B load from shared memory and one from L1 cost the same (15.5 against 15.6 G MMA/s), and a
front-to-back walk of a 4 MB weight region from global memory costs 3 % (13.75 against 14.13 G MMA/s). The FM
layout gets the contiguous read without the copy. A copy per CTA would add traffic for no gain.

## Where the time is now

`ffn_g` and `dw_g` cut after each phase (`-DNR_MID_STOP=n` in the bench), cumulative ms, hot:

| C | ffn: rows in | + expand, SiLU, mid | + contract, residual | + value (full) | dw: rows in + taps | + project, residual (full) |
|---|---|---|---|---|---|---|
| 64 | 0.012 | 0.074 | 0.088 | 0.110 | 0.068 | 0.093 |
| 128 | 0.010 | 0.077 | 0.101 | 0.115 | 0.036 | 0.072 |
| 256 | 0.010 | 0.076 | 0.101 | 0.123 | 0.027 | 0.056 |
| 512 | 0.009 | 0.043 | 0.068 | 0.094 | 0.017 | 0.043 |

- The expand phase is 0.62 to 0.83 M MMAs per kernel (0.28 M at 512) and takes 0.062 to 0.067 ms (0.034 at 512).
  At the measured peak of 16 G MMA/s that work needs 0.039 to 0.052 ms (0.017 at 512): this phase is within 1.2
  to 2x of the tensor-core limit. A whole block of these levels is 0.7 to 1.2 M MMAs, so the floor of the stage
  is about 0.07 ms per block; it is at 0.14 to 0.21.
- Weight loads still cost 0.04 to 0.055 ms per feed-forward kernel (`-DNR_MID_ABL=2`: 0.109 to 0.064 at 64,
  0.115 to 0.074 at 128, 0.123 to 0.068 at 256, 0.094 to 0.047 at 512), but removing the MMAs instead changes
  little (0.101, 0.113, 0.103, 0.088): the two limits overlap.
- The contract, value and projection phases (C x C weights, 0.14 M MMAs each) take 0.014 to 0.035 ms each against
  a floor of 0.009.
- The nine taps cost about 0.8 ns per warp iteration at every level; 64 channels has the most iterations (0.056 ms).

## Measurements, in full

All on the machine described at the top; whole-frame numbers are `smoke.py --width 1920 --height 1080 --frames 24`
through `tools/gpu.sh`, GPU median of the 24 frames.

| Run | ms |
|---|---|
| base DLL (`out/compact_nr_base.dll`), FP8 default | 31.98, 31.48, 31.64 (alternating with the next row) |
| this copy (`out/compact_nr.dll`, four images, `build.ps1`) | 28.74, 28.36, 28.02 |
| this copy, `NR_MID=0` | 31.93 |
| earlier pairs, SM120-only development build of the same kernels | base 31.92, 32.24; new 29.18, 28.77 |
| `NR_FP8_TERMS=3` (two terms everywhere), 4 frames | base 41.80, new 32.70 |
| 1280x720, 4 frames | base 15.88, new 13.46 |
| 1000x600, 4 frames | base 11.56, new 9.24 |

`NR_PROFILE=1`, base then new, back to back (ms, sum over the blocks of the level):

| Stage | base | new |
|---|---|---|
| dwconv c=64 ffn+value / conv+project | 0.55 / 0.27 | 0.27 / 0.23 |
| dwconv c=128 | 0.66 / 0.26 | 0.30 / 0.20 |
| dwconv c=256 | 0.66 / 0.33 | 0.30 / 0.15 |
| dwconv c=512 | 0.64 / 0.68 | 0.25 / 0.12 |
| window c=64, 128, 256, 512 feed-forward | 0.41, 0.54, 0.51, 0.51 | 0.22, 0.22, 0.24, 0.17 |
| total with a synchronize per stage | 35.03 | 33.11 |

Probes (`bench.exe probe`, `bench.exe span`), G MMA/s of `m16n8k32 e4m3`:

| Probe | Rate |
|---|---|
| operands in registers, 3328 warps (128 per SM) | 15.7 to 16.1 |
| same, 208 warps (8 per SM) / 52 warps (2 per SM) | 9.7 to 12.6 / 3.7 to 5.0 |
| B from global memory, 4 KB buffer, two 4-byte loads per MMA | 15.6 |
| B from shared memory | 15.5 |
| B as 16-byte loads feeding 2, 4, 8 MMAs | 15.8, 15.7, 15.8 |
| B walking 4 KB / 256 KB / 4 MB front to back, no shared memory in the CTA | 14.13 / 13.75 / 13.75 |
| same with 4 KB of shared memory per CTA (more CTAs per SM, less L1) | 14.09 / 7.57 / 8.94 |

## Quality

Six real frames (`pair_000000001950/pair_{900,1950,3000,3750,4800,5550}/curr.jpg`, 1080p, no history,
`tools/run_frame.py`), 8-bit outputs, against the base DLL with `NR_FP16=1`:

| Frame | base FP8 vs FP16: MSE (0 to 1) | this copy vs FP16 | this copy vs base FP8 |
|---|---|---|---|
| 900 | 7.11e-4 | 7.11e-4 | 0, identical |
| 1950 | 3.01e-4 | 3.01e-4 | 0, identical |
| 3000 | 3.79e-4 | 3.79e-4 | 0, identical |
| 3750 | 3.29e-4 | 3.29e-4 | 0, identical |
| 4800 | 4.00e-4 | 4.00e-4 | 0, identical |
| 5550 | 8.57e-4 | 8.57e-4 | 0, identical |

All under 1e-3. Two of the six frames are above the 1.7e-4 to 3.0e-4 quoted in NATIVE N9 for the base path; that
is the base path on these frames, not this change.

Also identical to the base DLL, all four frames of `smoke.py --dump` (reset, motion, reset): 320x192 (exercises
units with 4 and 16 valid rows), 1000x600, 1280x720, and `NR_FP8_TERMS=3` at 320x192 and 1920x1080 (the two-term
kernels).

Looked at `quality/new/pair_000000001950_curr_split.png` (input left, output right) and at a full-resolution crop
of `quality/pair_000000005550_curr_fp16_top_new_bottom.png` (FP16 reference on top, this copy below): no tile
seams, no banding, no edge errors; the two halves of the second image are not distinguishable by eye.

Seen while testing, not caused by this work: with `NR_FP16=1` at 320x192 the base DLL and this copy differed once
(max 58 codes, 7 % of values) and were identical on two repeats; each DLL against itself was identical. The FP16
path does not run any code changed here. It looks like an uninitialised read in the FP16 path at that size.

## Graph nodes

`NR_NODES=1` (new, `native/nodes.cuh`) lists every node of the captured graph on stderr with its time: each node is
rebuilt as a chain of 20 copies and of 4 copies in its own graph, launched between two events; the difference over
16 is the node's time, free of host submission gaps. These are **hot** times (the node's weights stay in cache
across the copies).

What the graph executes:

- **377 nodes, all kernels.** No memset, no copy, no empty node. It is a simple chain.
- **The graph has no overhead of its own.** The node times sum to 34.1 ms for the base build (graph median 33.1
  in that process) and to 30.7 ms for this copy (graph 28.0): the nodes account for the whole frame. The
  sums run 3 to 9 % over the graph median; the cause was not found (the five `ffn_e4<32,4,2>` nodes alone gave
  5.5, 3.8 and 5.4 ms in three such runs). The 42 ms of `NR_PROFILE` is the cost of the
  synchronizes. Replaying the 377 nodes one by one on the stream, with no host wait, took 41.7 ms: the host
  cannot submit as fast as the GPU runs the small kernels, so the graph is needed.
- **A kernel costs about 0.006 to 0.010 ms before it does anything** (empty kernel on grids of 68 to 2160 CTAs).
  377 nodes is therefore 2 to 4 ms of floor. Where the nodes are:

| Part | Nodes | Hot ms (this copy) | Remark |
|---|---|---|---|
| Lift loop: `features` + `small_linear`, 34 chunks of 65536 rows | 68 | 2.73 | one kernel pair per chunk because `input_` holds one chunk; a single fused kernel removes 66 nodes |
| Global blocks: 8 blocks of 28 nodes (cuBLAS GEMMs and small kernels) | 224 | 4.7 | 25 of the 28 nodes of a block take under 0.03 ms each |
| 32-channel DWConv blocks | 12 | 11.23 | |
| Window attention 64 to 512 (`window_head_e4`, `project_scatter_e4`) | 16 | 4.81 | still on `batch4` with `[N][K]` weights |
| Feed-forward and DWConv 64 to 512 (this work) | 24 | 2.29 | was 4.90 |
| Resampling: pooling, down/up GEMMs, conversions, merges | 30 | 4.21 | `up_merge_bilinear` at full resolution alone is 1.9 to 2.7 ms: 276480 CTAs, one thread per element |
| warp, head, compose | 3 | 0.68 | |

- **Launch geometry.** The card has 26 SMs, 1536 threads and 100 KB of shared memory per SM, 48 KB static per
  CTA. The MMA rate needs 16 or more warps per SM to come near its peak (probe table). The base `ffn_e4` kept
  two tiles per warp: 32 KB per CTA at 256 and 512 channels, so 3 CTAs per SM, 12 warps at 256 and 6 at 512.
  `window_head_e4<512>` runs 40x16 CTAs and `project_scatter_e4<512>` 80 CTAs of 64 threads (6 warps per SM).
- **Hot against in the frame.** The first table measured (same nodes replayed in order on the stream, weights
  cold as in a frame, `nodes_base.txt`) shows the base kernels of 512 channels at 0.25 to 0.45 ms where the hot
  chain gives 0.15 to 0.24: `ffn_e4<512>` 0.307 against 0.200, `dw_project_e4<512>` 0.356 against 0.183,
  `project_scatter_e4<512>` 0.450 against 0.243. The levels of 64 to 256 channels show no such gap.

Full tables: [nodes_final.md](nodes_final.md) (this copy) and [nodes_base.md](nodes_base.md) (base code), with
the per-kernel totals at the top of each; raw logs `nodes_final.txt`, `nodes_base_chain.txt`, and
`nodes_base.txt` (in-order replay of the base code). The table of this copy is repeated at the end of this file.

## Tried and dropped

| Attempt | Result |
|---|---|
| FM weights alone on the per-warp kernels (`bench/fm_only.cuh`) | 0.117 to 0.158 ms per ffn+value; kept as a step, superseded by the group kernels (0.093 to 0.123) |
| One tile per warp instead of two in the per-warp kernel (less shared memory, more CTAs per SM) | 64: 0.120 to 0.117; 128: 0.140 to 0.123; **256: 0.124 to 0.160, worse**; 512: no change |
| Per-warp kernels with 2 to 24 warps per CTA, all reading the weights in step | no gain: 64 channels 0.119 to 0.132, 128 0.130 to 0.156, 256 0.153 to 0.158, 512 0.117 |
| Group kernels, other shapes | 64: R=1 0.125 to 0.133, R=3 0.122, R=4 0.113 to 0.157, R=8 0.124 (dw 0.18 to 0.20); 128: R=3 0.115 (same), R=4 0.131, two units per CTA 0.138 to 0.150; 256: R=2 0.164, R=3 0.134; 512: R=1 0.106. 256 with two units per CTA and 512 with R=2, two units do not fit (registers, shared memory) |
| `cudaFuncAttributePreferredSharedMemoryCarveout` on the group kernels | 64 channels ffn 0.109 to 0.100 at 30 to 50 %, but `dw_g` 0.12 to 0.13 and worse below; nothing at 128 to 512. Not adopted |
| 8-byte instead of 16-byte B loads | same MMA rate in the probe (15.7 against 15.8) |
| One pass with a halo; weights staged in shared memory | not written, numbers above |

## What remains in this stage

About 2.3 ms of the frame is left in these 24 kernels (hot); the tensor-core floor for their 14 M MMAs is 0.9 ms.

1. Contract, value and projection phases: about 0.37 ms per frame above their floor (estimate from the phase
   table). A weight fragment could
   feed the row tiles of two units (half a column batch per warp); it needs 64 KB of shared memory at 256
   channels, so it only fits at 64 and 128. Expected 0.1 to 0.2 ms per frame.
2. Taps: a sliding window over x (3 loads and 6 conversions per pixel instead of 9 and 18) would take about a
   third off the tap loop: about 0.06 ms per frame.
3. An FP16 value field would remove the 18 conversions per word of the tap loop and the conversions of the value
   projection, for twice the value traffic. It changes the numerics (towards FP16), so it was left out.
4. The expand phase cannot go below the MMA rate: 16 G MMA/s is what this card does.

## For the integrator

- **The FM layout applies to every `batch4` caller**, not only to this stage: `window_head_e4`,
  `project_scatter_e4`, the 32-channel `ffn_e4` / `dw_project_e4`, and the new kernels of the other agents that
  still call `batch4` (`window/native/window_e4.cuh` and `resample/native/resample.cuh` do, as read on
  2026-12-22). Recipe: quantize with `quantize(..., fm = true)` and call `batch4f` in place of `batch4`; same
  arguments. For this stage it took the feed-forward from 0.23 to 0.32 ms down to 0.12 to 0.16 ms before any
  other change. Not measured on the other kernels.
- The window agent's fused window kernel contains its own copy of the feed-forward on `batch4`. If it replaces
  `launch_ffn` + `launch_window` for the window blocks, the feed-forward of `ffn_g` (0.066 to 0.101 ms against
  0.14 to 0.25 for `ffn_e4`) is lost unless that copy moves to FM weights or the window blocks keep `ffn_g`.
- `nodes.cuh` calls the driver API (`cuGraph*`, `cuLaunchKernel`): it needs `<cuda.h>` and `-lcuda`. The default
  line of `compile.cmd` (with `vodka_bridge.cpp`) already links it; the line without the bridge does not.
- `NR_NODES=1` leaves garbage in the state buffers; the first frame afterwards must be a reset frame.

## Files

| File | Change |
|---|---|
| `native/mid.cuh` | new: `pack_e4m3_fm`, `batch4f`, `batchr`, `unit_in`, `unit_out`, `residual_tiles`, `ffn_g`, `dw_g`, `MidShape` |
| `native/nodes.cuh` | new: `dump_graph_nodes` (`NR_NODES=1`, `NR_NODES_REPEAT`) |
| `native/engine.cu` | includes (`<cuda.h>`, `mid.cuh`, `nodes.cuh`); `Layer`: six FM weight fields; `quantize(..., bool fm = false)`; `layer()`: FM copies for the 64 to 512 channel blocks; `launch_ffn` and `launch_dw`: the group kernels first when `C >= 64`; `NR_MID` and `mid_`; the `NR_NODES` call after the capture. 49 lines added, 2 changed, nothing moved |
| `bench/` | microbenchmark, not part of the DLL: `bench.cu`, `probes.cuh`, `variants.cuh`, `fm_only.cuh`, `build.cmd` (`bench.exe [base|fm|grp|shape|lock|carve|abl|dwabl|probe|span|device] [C]`) |
| `devbuild.cmd`, `t.sh`, `q.sh`, `qcmp.py`, `same.sh`, `nodes_table.py` | SM120-only development build, timing, quality and equality scripts |
| `quality/` | outputs of the six frames: `ref` (base, FP16), `base` (base, FP8), `new` (this copy), and two split images |

No other file of the copy was touched. `native/out/compact_nr.dll` is the four-image build of this state
(`build.ps1`, all four images compile), and the new kernels are the default path.

## Every node of the graph, this copy (hot times)

| node | ms | cumulative | grid | threads | dynamic shared | kernel |
|---|---|---|---|---|---|---|
| 0 | 0.0801 | 0.080 | 8100x1x1 | 256 | 0 | `warp` |
| 1 | 0.0592 | 0.139 | 256x1x1 | 256 | 0 | `features` |
| 2 | 0.0219 | 0.161 | 1024x4x1 | 128 | 0 | `small_linear` |
| 3 | 0.0502 | 0.211 | 256x1x1 | 256 | 0 | `features` |
| 4 | 0.0216 | 0.233 | 1024x4x1 | 128 | 0 | `small_linear` |
| 5 | 0.0593 | 0.292 | 256x1x1 | 256 | 0 | `features` |
| 6 | 0.0219 | 0.314 | 1024x4x1 | 128 | 0 | `small_linear` |
| 7 | 0.0596 | 0.374 | 256x1x1 | 256 | 0 | `features` |
| 8 | 0.0215 | 0.395 | 1024x4x1 | 128 | 0 | `small_linear` |
| 9 | 0.0595 | 0.455 | 256x1x1 | 256 | 0 | `features` |
| 10 | 0.0218 | 0.477 | 1024x4x1 | 128 | 0 | `small_linear` |
| 11 | 0.0593 | 0.536 | 256x1x1 | 256 | 0 | `features` |
| 12 | 0.0226 | 0.558 | 1024x4x1 | 128 | 0 | `small_linear` |
| 13 | 0.0595 | 0.618 | 256x1x1 | 256 | 0 | `features` |
| 14 | 0.0226 | 0.641 | 1024x4x1 | 128 | 0 | `small_linear` |
| 15 | 0.0594 | 0.700 | 256x1x1 | 256 | 0 | `features` |
| 16 | 0.0217 | 0.722 | 1024x4x1 | 128 | 0 | `small_linear` |
| 17 | 0.0593 | 0.781 | 256x1x1 | 256 | 0 | `features` |
| 18 | 0.0217 | 0.803 | 1024x4x1 | 128 | 0 | `small_linear` |
| 19 | 0.0592 | 0.862 | 256x1x1 | 256 | 0 | `features` |
| 20 | 0.0215 | 0.883 | 1024x4x1 | 128 | 0 | `small_linear` |
| 21 | 0.0591 | 0.943 | 256x1x1 | 256 | 0 | `features` |
| 22 | 0.0224 | 0.965 | 1024x4x1 | 128 | 0 | `small_linear` |
| 23 | 0.0593 | 1.024 | 256x1x1 | 256 | 0 | `features` |
| 24 | 0.0221 | 1.046 | 1024x4x1 | 128 | 0 | `small_linear` |
| 25 | 0.0595 | 1.106 | 256x1x1 | 256 | 0 | `features` |
| 26 | 0.0215 | 1.127 | 1024x4x1 | 128 | 0 | `small_linear` |
| 27 | 0.0594 | 1.187 | 256x1x1 | 256 | 0 | `features` |
| 28 | 0.0216 | 1.208 | 1024x4x1 | 128 | 0 | `small_linear` |
| 29 | 0.0595 | 1.268 | 256x1x1 | 256 | 0 | `features` |
| 30 | 0.0216 | 1.289 | 1024x4x1 | 128 | 0 | `small_linear` |
| 31 | 0.0595 | 1.349 | 256x1x1 | 256 | 0 | `features` |
| 32 | 0.0218 | 1.371 | 1024x4x1 | 128 | 0 | `small_linear` |
| 33 | 0.0594 | 1.430 | 256x1x1 | 256 | 0 | `features` |
| 34 | 0.0215 | 1.452 | 1024x4x1 | 128 | 0 | `small_linear` |
| 35 | 0.0593 | 1.511 | 256x1x1 | 256 | 0 | `features` |
| 36 | 0.0217 | 1.533 | 1024x4x1 | 128 | 0 | `small_linear` |
| 37 | 0.0595 | 1.592 | 256x1x1 | 256 | 0 | `features` |
| 38 | 0.0216 | 1.614 | 1024x4x1 | 128 | 0 | `small_linear` |
| 39 | 0.0592 | 1.673 | 256x1x1 | 256 | 0 | `features` |
| 40 | 0.0220 | 1.695 | 1024x4x1 | 128 | 0 | `small_linear` |
| 41 | 0.0593 | 1.754 | 256x1x1 | 256 | 0 | `features` |
| 42 | 0.0218 | 1.776 | 1024x4x1 | 128 | 0 | `small_linear` |
| 43 | 0.0594 | 1.835 | 256x1x1 | 256 | 0 | `features` |
| 44 | 0.0219 | 1.857 | 1024x4x1 | 128 | 0 | `small_linear` |
| 45 | 0.0595 | 1.917 | 256x1x1 | 256 | 0 | `features` |
| 46 | 0.0214 | 1.938 | 1024x4x1 | 128 | 0 | `small_linear` |
| 47 | 0.0591 | 1.997 | 256x1x1 | 256 | 0 | `features` |
| 48 | 0.0224 | 2.020 | 1024x4x1 | 128 | 0 | `small_linear` |
| 49 | 0.0597 | 2.079 | 256x1x1 | 256 | 0 | `features` |
| 50 | 0.0218 | 2.101 | 1024x4x1 | 128 | 0 | `small_linear` |
| 51 | 0.0592 | 2.160 | 256x1x1 | 256 | 0 | `features` |
| 52 | 0.0216 | 2.182 | 1024x4x1 | 128 | 0 | `small_linear` |
| 53 | 0.0599 | 2.242 | 256x1x1 | 256 | 0 | `features` |
| 54 | 0.0215 | 2.263 | 1024x4x1 | 128 | 0 | `small_linear` |
| 55 | 0.0590 | 2.322 | 256x1x1 | 256 | 0 | `features` |
| 56 | 0.0218 | 2.344 | 1024x4x1 | 128 | 0 | `small_linear` |
| 57 | 0.0592 | 2.403 | 256x1x1 | 256 | 0 | `features` |
| 58 | 0.0219 | 2.425 | 1024x4x1 | 128 | 0 | `small_linear` |
| 59 | 0.0592 | 2.484 | 256x1x1 | 256 | 0 | `features` |
| 60 | 0.0218 | 2.506 | 1024x4x1 | 128 | 0 | `small_linear` |
| 61 | 0.0596 | 2.566 | 256x1x1 | 256 | 0 | `features` |
| 62 | 0.0218 | 2.588 | 1024x4x1 | 128 | 0 | `small_linear` |
| 63 | 0.0593 | 2.647 | 256x1x1 | 256 | 0 | `features` |
| 64 | 0.0216 | 2.669 | 1024x4x1 | 128 | 0 | `small_linear` |
| 65 | 0.0592 | 2.728 | 256x1x1 | 256 | 0 | `features` |
| 66 | 0.0233 | 2.751 | 1024x4x1 | 128 | 0 | `small_linear` |
| 67 | 0.0462 | 2.797 | 192x1x1 | 256 | 0 | `features` |
| 68 | 0.0167 | 2.814 | 768x4x1 | 128 | 0 | `small_linear` |
| 69 | 2.5923 | 5.406 | 34560x1x1 | 128 | 0 | `ffn_e4<32,4,2>` |
| 70 | 1.3409 | 6.747 | 34560x1x1 | 128 | 0 | `dw_project_e4<32,4,2>` |
| 71 | 0.8795 | 7.627 | 69120x1x1 | 256 | 0 | `pooling` |
| 72 | 0.9769 | 8.604 | 8640x1x1 | 128 | 0 | `ffn_e4<32,4,2>` |
| 73 | 0.4756 | 9.079 | 8640x1x1 | 128 | 0 | `dw_project_e4<32,4,2>` |
| 74 | 0.7459 | 9.825 | 8640x1x1 | 128 | 0 | `ffn_e4<32,4,2>` |
| 75 | 0.3025 | 10.128 | 8640x1x1 | 128 | 0 | `dw_project_e4<32,4,2>` |
| 76 | 0.1505 | 10.278 | 17280x1x1 | 256 | 0 | `pooling` |
| 77 | 0.1289 | 10.407 | 8x68x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_96x256x64_2_48x64x64` |
| 78 | 0.0254 | 10.432 | 8640x1x1 | 256 | 0 | `to_e4m3` |
| 79 | 0.0998 | 10.532 | 2160x1x1 | 128 | 0 | `ffn_g<64,2,2,1>` |
| 80 | 0.8332 | 11.365 | 2160x2x1 | 128 | 0 | `window_head_e4<64,1>` |
| 81 | 0.0659 | 11.431 | 2160x1x1 | 128 | 0 | `project_scatter_e4<64,4,1>` |
| 82 | 0.1217 | 11.553 | 2160x1x1 | 128 | 0 | `ffn_g<64,2,2,1>` |
| 83 | 0.1000 | 11.653 | 4320x1x1 | 128 | 0 | `dw_g<64,1,2,1>` |
| 84 | 0.0262 | 11.679 | 4320x1x1 | 256 | 0 | `pooling_e4` |
| 85 | 0.0370 | 11.716 | 270x1x1 | 128 | 81920 | `cuBLAS cutlass tensorop` |
| 86 | 0.0129 | 11.729 | 4320x1x1 | 256 | 0 | `to_e4m3` |
| 87 | 0.1014 | 11.830 | 1080x1x1 | 128 | 0 | `ffn_g<128,2,1,1>` |
| 88 | 0.5113 | 12.342 | 540x4x1 | 128 | 0 | `window_head_e4<128,1>` |
| 89 | 0.0811 | 12.423 | 540x1x1 | 128 | 0 | `project_scatter_e4<128,4,1>` |
| 90 | 0.1234 | 12.546 | 1080x1x1 | 128 | 0 | `ffn_g<128,2,1,1>` |
| 91 | 0.0711 | 12.617 | 2160x1x1 | 128 | 0 | `dw_g<128,1,1,1>` |
| 92 | 0.0113 | 12.629 | 2160x1x1 | 256 | 0 | `pooling_e4` |
| 93 | 0.0296 | 12.658 | 624x1x1 | 256 | 95232 | `cuBLAS nvjet_sm120_hhh_mma_256x112x64_2_64x56x64` |
| 94 | 0.0059 | 12.664 | 2160x1x1 | 256 | 0 | `to_e4m3` |
| 95 | 0.1047 | 12.769 | 135x1x1 | 256 | 0 | `ffn_g<256,4,1,1>` |
| 96 | 0.3134 | 13.082 | 135x8x1 | 128 | 0 | `window_head_e4<256,1>` |
| 97 | 0.0912 | 13.173 | 135x1x1 | 128 | 0 | `project_scatter_e4<256,4,1>` |
| 98 | 0.1342 | 13.308 | 135x1x1 | 256 | 0 | `ffn_g<256,4,1,1>` |
| 99 | 0.0659 | 13.374 | 135x1x1 | 256 | 0 | `dw_g<256,4,1,1>` |
| 100 | 0.0063 | 13.380 | 1080x1x1 | 256 | 0 | `pooling_e4` |
| 101 | 0.0186 | 13.398 | 68x1x1 | 128 | 81920 | `cuBLAS cutlass tensorop` |
| 102 | 0.0035 | 13.402 | 1080x1x1 | 256 | 0 | `to_e4m3` |
| 103 | 0.0752 | 13.477 | 68x1x1 | 256 | 0 | `ffn_g<512,2,1,1>` |
| 104 | 0.2511 | 13.728 | 40x16x1 | 128 | 0 | `window_head_e4<512,1>` |
| 105 | 0.2419 | 13.970 | 80x1x1 | 64 | 0 | `project_scatter_e4<512,2,1>` |
| 106 | 0.1043 | 14.074 | 68x1x1 | 256 | 0 | `ffn_g<512,2,1,1>` |
| 107 | 0.0417 | 14.116 | 68x1x1 | 256 | 0 | `dw_g<512,2,1,1>` |
| 108 | 0.0036 | 14.120 | 540x1x1 | 256 | 0 | `pooling_e4` |
| 109 | 0.0152 | 14.135 | 40x1x1 | 256 | 87040 | `cuBLAS nvjet_sm120_hhh_mma_208x128x64_2_208x16x64` |
| 110 | 0.0988 | 14.234 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 111 | 0.0208 | 14.255 | 8640x1x1 | 256 | 0 | `silu` |
| 112 | 0.0960 | 14.351 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 113 | 0.0067 | 14.357 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 114 | 0.0801 | 14.437 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 115 | 0.0145 | 14.452 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 116 | 0.0183 | 14.470 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 117 | 0.0221 | 14.492 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 118 | 0.0121 | 14.504 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 119 | 0.0028 | 14.507 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 120 | 0.0185 | 14.526 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 121 | 0.0221 | 14.548 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 122 | 0.0121 | 14.560 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 123 | 0.0027 | 14.563 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 124 | 0.0183 | 14.581 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 125 | 0.0220 | 14.603 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 126 | 0.0120 | 14.615 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 127 | 0.0027 | 14.618 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 128 | 0.0186 | 14.636 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 129 | 0.0220 | 14.658 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 130 | 0.0120 | 14.670 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 131 | 0.0028 | 14.673 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 132 | 0.0058 | 14.679 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 133 | 0.0060 | 14.685 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 134 | 0.0053 | 14.690 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 135 | 0.0012 | 14.691 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 136 | 0.0244 | 14.716 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 137 | 0.0068 | 14.723 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 138 | 0.0984 | 14.821 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 139 | 0.0208 | 14.842 | 8640x1x1 | 256 | 0 | `silu` |
| 140 | 0.0963 | 14.938 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 141 | 0.0068 | 14.945 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 142 | 0.0790 | 15.024 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 143 | 0.0157 | 15.040 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 144 | 0.0196 | 15.059 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 145 | 0.0222 | 15.081 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 146 | 0.0121 | 15.093 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 147 | 0.0028 | 15.096 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 148 | 0.0183 | 15.115 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 149 | 0.0222 | 15.137 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 150 | 0.0119 | 15.149 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 151 | 0.0028 | 15.151 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 152 | 0.0181 | 15.170 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 153 | 0.0219 | 15.191 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 154 | 0.0123 | 15.204 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 155 | 0.0027 | 15.206 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 156 | 0.0184 | 15.225 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 157 | 0.0223 | 15.247 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 158 | 0.0120 | 15.259 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 159 | 0.0028 | 15.262 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 160 | 0.0058 | 15.268 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 161 | 0.0060 | 15.274 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 162 | 0.0053 | 15.279 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 163 | 0.0012 | 15.280 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 164 | 0.0242 | 15.304 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 165 | 0.0068 | 15.311 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 166 | 0.0935 | 15.405 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 167 | 0.0208 | 15.426 | 8640x1x1 | 256 | 0 | `silu` |
| 168 | 0.0971 | 15.523 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 169 | 0.0069 | 15.530 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 170 | 0.0801 | 15.610 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 171 | 0.0144 | 15.624 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 172 | 0.0184 | 15.642 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 173 | 0.0221 | 15.665 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 174 | 0.0120 | 15.677 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 175 | 0.0027 | 15.679 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 176 | 0.0179 | 15.697 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 177 | 0.0222 | 15.719 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 178 | 0.0120 | 15.731 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 179 | 0.0029 | 15.734 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 180 | 0.0178 | 15.752 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 181 | 0.0222 | 15.774 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 182 | 0.0118 | 15.786 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 183 | 0.0028 | 15.789 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 184 | 0.0177 | 15.807 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 185 | 0.0221 | 15.829 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 186 | 0.0120 | 15.841 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 187 | 0.0027 | 15.843 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 188 | 0.0056 | 15.849 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 189 | 0.0060 | 15.855 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 190 | 0.0052 | 15.860 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 191 | 0.0012 | 15.861 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 192 | 0.0243 | 15.886 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 193 | 0.0068 | 15.892 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 194 | 0.0999 | 15.992 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 195 | 0.0209 | 16.013 | 8640x1x1 | 256 | 0 | `silu` |
| 196 | 0.0967 | 16.110 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 197 | 0.0067 | 16.117 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 198 | 0.0804 | 16.197 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 199 | 0.0146 | 16.212 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 200 | 0.0184 | 16.230 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 201 | 0.0219 | 16.252 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 202 | 0.0120 | 16.264 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 203 | 0.0028 | 16.267 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 204 | 0.0184 | 16.285 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 205 | 0.0220 | 16.307 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 206 | 0.0119 | 16.319 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 207 | 0.0027 | 16.322 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 208 | 0.0180 | 16.340 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 209 | 0.0221 | 16.362 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 210 | 0.0120 | 16.374 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 211 | 0.0027 | 16.377 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 212 | 0.0181 | 16.395 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 213 | 0.0221 | 16.417 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 214 | 0.0120 | 16.429 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 215 | 0.0027 | 16.431 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 216 | 0.0058 | 16.437 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 217 | 0.0060 | 16.443 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 218 | 0.0053 | 16.449 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 219 | 0.0012 | 16.450 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 220 | 0.0244 | 16.474 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 221 | 0.0067 | 16.481 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 222 | 0.0982 | 16.579 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 223 | 0.0208 | 16.600 | 8640x1x1 | 256 | 0 | `silu` |
| 224 | 0.0963 | 16.696 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 225 | 0.0067 | 16.703 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 226 | 0.0813 | 16.784 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 227 | 0.0145 | 16.799 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 228 | 0.0184 | 16.817 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 229 | 0.0221 | 16.839 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 230 | 0.0120 | 16.851 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 231 | 0.0029 | 16.854 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 232 | 0.0180 | 16.872 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 233 | 0.0220 | 16.894 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 234 | 0.0123 | 16.906 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 235 | 0.0028 | 16.909 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 236 | 0.0184 | 16.928 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 237 | 0.0221 | 16.950 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 238 | 0.0120 | 16.962 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 239 | 0.0028 | 16.964 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 240 | 0.0182 | 16.983 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 241 | 0.0220 | 17.005 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 242 | 0.0120 | 17.017 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 243 | 0.0028 | 17.019 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 244 | 0.0057 | 17.025 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 245 | 0.0060 | 17.031 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 246 | 0.0054 | 17.037 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 247 | 0.0013 | 17.038 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 248 | 0.0242 | 17.062 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 249 | 0.0068 | 17.069 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 250 | 0.0977 | 17.167 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 251 | 0.0206 | 17.187 | 8640x1x1 | 256 | 0 | `silu` |
| 252 | 0.0965 | 17.284 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 253 | 0.0072 | 17.291 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 254 | 0.0775 | 17.368 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 255 | 0.0158 | 17.384 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 256 | 0.0189 | 17.403 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 257 | 0.0223 | 17.425 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 258 | 0.0120 | 17.437 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 259 | 0.0028 | 17.440 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 260 | 0.0184 | 17.459 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 261 | 0.0220 | 17.481 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 262 | 0.0121 | 17.493 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 263 | 0.0029 | 17.496 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 264 | 0.0181 | 17.514 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 265 | 0.0220 | 17.536 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 266 | 0.0122 | 17.548 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 267 | 0.0029 | 17.551 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 268 | 0.0187 | 17.569 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 269 | 0.0222 | 17.592 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 270 | 0.0120 | 17.604 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 271 | 0.0028 | 17.606 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 272 | 0.0059 | 17.612 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 273 | 0.0059 | 17.618 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 274 | 0.0052 | 17.623 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 275 | 0.0011 | 17.625 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 276 | 0.0246 | 17.649 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 277 | 0.0068 | 17.656 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 278 | 0.0987 | 17.755 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 279 | 0.0209 | 17.776 | 8640x1x1 | 256 | 0 | `silu` |
| 280 | 0.0962 | 17.872 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 281 | 0.0066 | 17.878 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 282 | 0.0800 | 17.958 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 283 | 0.0162 | 17.975 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 284 | 0.0191 | 17.994 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 285 | 0.0221 | 18.016 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 286 | 0.0124 | 18.028 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 287 | 0.0027 | 18.031 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 288 | 0.0183 | 18.049 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 289 | 0.0222 | 18.071 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 290 | 0.0120 | 18.083 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 291 | 0.0028 | 18.086 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 292 | 0.0180 | 18.104 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 293 | 0.0222 | 18.126 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 294 | 0.0119 | 18.138 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 295 | 0.0027 | 18.141 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 296 | 0.0183 | 18.159 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 297 | 0.0214 | 18.181 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 298 | 0.0123 | 18.193 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 299 | 0.0029 | 18.196 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 300 | 0.0060 | 18.202 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 301 | 0.0063 | 18.208 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 302 | 0.0054 | 18.214 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 303 | 0.0013 | 18.215 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 304 | 0.0248 | 18.240 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 305 | 0.0069 | 18.247 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 306 | 0.0986 | 18.345 | 24x4x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 307 | 0.0208 | 18.366 | 8640x1x1 | 256 | 0 | `silu` |
| 308 | 0.0965 | 18.462 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 309 | 0.0069 | 18.469 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 310 | 0.0801 | 18.549 | 3x16x1 | 256 | 99328 | `cuBLAS nvjet_sm120_hhh_mma_192x192x64_2_96x48x64` |
| 311 | 0.0146 | 18.564 | 2160x1x1 | 256 | 0 | `normalize_global_qkv` |
| 312 | 0.0185 | 18.583 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 313 | 0.0222 | 18.605 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 314 | 0.0120 | 18.617 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 315 | 0.0028 | 18.620 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 316 | 0.0183 | 18.638 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 317 | 0.0220 | 18.660 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 318 | 0.0120 | 18.672 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 319 | 0.0028 | 18.675 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 320 | 0.0185 | 18.693 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 321 | 0.0221 | 18.715 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 322 | 0.0121 | 18.727 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 323 | 0.0028 | 18.730 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 324 | 0.0183 | 18.748 | 32x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 325 | 0.0219 | 18.770 | 4096x1x1 | 128 | 0 | `global_attention_weights` |
| 326 | 0.0124 | 18.783 | 4x1x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 327 | 0.0027 | 18.785 | 512x1x1 | 256 | 0 | `merge_global_heads` |
| 328 | 0.0058 | 18.791 | 8x3x32 | 128 | 5120 | `cuBLAS cutlass wmma` |
| 329 | 0.0060 | 18.797 | 896x1x1 | 128 | 0 | `global_attention_weights` |
| 330 | 0.0053 | 18.803 | 1x1x32 | 128 | 18944 | `cuBLAS cutlass wmma` |
| 331 | 0.0012 | 18.804 | 112x1x1 | 256 | 0 | `merge_global_heads` |
| 332 | 0.0246 | 18.828 | 48x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_256x96x64_2_64x48x64` |
| 333 | 0.0067 | 18.835 | 2160x1x1 | 256 | 0 | `add_scaled` |
| 334 | 0.0133 | 18.848 | 32x1x1 | 256 | 87040 | `cuBLAS nvjet_sm120_hhh_mma_128x96x64_3_64x24x64` |
| 335 | 0.0168 | 18.865 | 2160x1x1 | 256 | 0 | `up_merge_e4` |
| 336 | 0.0760 | 18.941 | 68x1x1 | 256 | 0 | `ffn_g<512,2,1,1>` |
| 337 | 0.2513 | 19.192 | 40x16x1 | 128 | 0 | `window_head_e4<512,1>` |
| 338 | 0.2426 | 19.435 | 80x1x1 | 64 | 0 | `project_scatter_e4<512,2,1>` |
| 339 | 0.1033 | 19.538 | 68x1x1 | 256 | 0 | `ffn_g<512,2,1,1>` |
| 340 | 0.0526 | 19.591 | 68x1x1 | 256 | 0 | `dw_g<512,2,1,1>` |
| 341 | 0.0010 | 19.592 | 1080x1x1 | 256 | 0 | `from_e4m3` |
| 342 | 0.0180 | 19.610 | 96x1x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_160x192x64_2_80x48x64` |
| 343 | 0.0460 | 19.656 | 4320x1x1 | 256 | 0 | `up_merge_e4` |
| 344 | 0.1046 | 19.761 | 135x1x1 | 256 | 0 | `ffn_g<256,4,1,1>` |
| 345 | 0.3324 | 20.093 | 144x8x1 | 128 | 0 | `window_head_e4<256,1>` |
| 346 | 0.0921 | 20.185 | 144x1x1 | 128 | 0 | `project_scatter_e4<256,4,1>` |
| 347 | 0.1347 | 20.320 | 135x1x1 | 256 | 0 | `ffn_g<256,4,1,1>` |
| 348 | 0.0656 | 20.385 | 135x1x1 | 256 | 0 | `dw_g<256,4,1,1>` |
| 349 | 0.0068 | 20.392 | 2160x1x1 | 256 | 0 | `from_e4m3` |
| 350 | 0.0174 | 20.410 | 68x1x1 | 128 | 81920 | `cuBLAS cutlass tensorop` |
| 351 | 0.0767 | 20.486 | 8640x1x1 | 256 | 0 | `up_merge_e4` |
| 352 | 0.0954 | 20.582 | 1080x1x1 | 128 | 0 | `ffn_g<128,2,1,1>` |
| 353 | 0.5122 | 21.094 | 558x4x1 | 128 | 0 | `window_head_e4<128,1>` |
| 354 | 0.0760 | 21.170 | 558x1x1 | 128 | 0 | `project_scatter_e4<128,4,1>` |
| 355 | 0.1258 | 21.296 | 1080x1x1 | 128 | 0 | `ffn_g<128,2,1,1>` |
| 356 | 0.0711 | 21.367 | 2160x1x1 | 128 | 0 | `dw_g<128,1,1,1>` |
| 357 | 0.0128 | 21.380 | 4320x1x1 | 256 | 0 | `from_e4m3` |
| 358 | 0.0628 | 21.442 | 1440x1x1 | 256 | 78848 | `cuBLAS nvjet_sm120_hhh_mma_112x192x64_2_112x24x64` |
| 359 | 0.1392 | 21.582 | 17280x1x1 | 256 | 0 | `up_merge_e4` |
| 360 | 0.0958 | 21.677 | 2160x1x1 | 128 | 0 | `ffn_g<64,2,2,1>` |
| 361 | 0.8514 | 22.529 | 2196x2x1 | 128 | 0 | `window_head_e4<64,1>` |
| 362 | 0.0665 | 22.595 | 2196x1x1 | 128 | 0 | `project_scatter_e4<64,4,1>` |
| 363 | 0.1223 | 22.718 | 2160x1x1 | 128 | 0 | `ffn_g<64,2,2,1>` |
| 364 | 0.1030 | 22.821 | 4320x1x1 | 128 | 0 | `dw_g<64,1,2,1>` |
| 365 | 0.0300 | 22.851 | 8640x1x1 | 256 | 0 | `from_e4m3` |
| 366 | 0.0834 | 22.934 | 8x68x1 | 256 | 91136 | `cuBLAS nvjet_sm120_hhh_mma_96x256x64_2_48x64x64` |
| 367 | 0.4427 | 23.377 | 69120x1x1 | 256 | 0 | `up_merge_bilinear` |
| 368 | 0.5020 | 23.879 | 8640x1x1 | 128 | 0 | `ffn_e4<32,4,2>` |
| 369 | 0.3061 | 24.185 | 8640x1x1 | 128 | 0 | `dw_project_e4<32,4,2>` |
| 370 | 0.5588 | 24.744 | 8640x1x1 | 128 | 0 | `ffn_e4<32,4,2>` |
| 371 | 0.2910 | 25.035 | 8640x1x1 | 128 | 0 | `dw_project_e4<32,4,2>` |
| 372 | 1.8883 | 26.923 | 276480x1x1 | 256 | 0 | `up_merge_bilinear` |
| 373 | 1.7919 | 28.715 | 34560x1x1 | 128 | 0 | `ffn_e4<32,4,1>` |
| 374 | 1.3509 | 30.066 | 34560x1x1 | 128 | 0 | `dw_project_e4<32,4,1>` |
| 375 | 0.4303 | 30.496 | 34560x1x1 | 128 | 0 | `small_linear` |
| 376 | 0.1727 | 30.669 | 8100x1x1 | 256 | 0 | `compose` |
