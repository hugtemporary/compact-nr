# Round 5, track `proxy`: a stand-in for a Turing SM on machine A, a ranking on it, and the tester's kits

2026-12-26. Machine A (RTX 5060 Laptop GPU, 26 SMs), driver 621.47, `m16n8k8` (`sm_75`) code compiled by that card's driver, 1216x704.
**Nothing here is a measurement of a Turing card.** The ranking orders what the tester runs first, no more.

## State

Finished 2026-12-26, 14:10. For the integrator: make the kit again from the merged engine (section "The kits"). Nothing of this track is in the engine.

**A correction.** Until 13:32 the stand-in had a rounding error: it held `window_pair16` at 64 and 512 channels and `dw16` at one CTA fewer than a Turing SM
(and some of nr-dropin's kernels). All numbers below are from after the fix, three runs, except where a line says otherwise. The machine was busier in those runs (other tracks built): the
base moved between 7.7 and 8.7 ms, so differences below about 0.1 ms are not settled. The first places are the same before the fix, after it and without any limit.

## Result

1. **`NR_PTX=12` (nr-dropin's 512 and 256-channel kernels, in the bands since `hmid`) is what the tester should run first**: -0.86 to -0.90 ms paced of about
   8.1 on the stand-in. It is another rounding of the FP16 network, so not a default by itself.
2. Of the bit-identical switches `NR_V2_ROWS` is first: `=12` -0.16 to -0.37 ms, `=8` -0.20 to -0.34. It acts on the same levels as `NR_PTX=12`, instead of it. At 1080p on machine A it costs time (NATIVE §N18).
3. The narrow network (another picture, the user's decision) takes -1.01 to -1.06 ms.
4. **The global stage in bands of token rows was not built**: a timing model of it (two to four bands) does not gain.
5. `NR_PTX=12` and `NR_V2_ROWS` gain nearly the same **without** the CTA limit: they come from the number of blocks per SM at this size, not from the 64 KB of an SM.
6. **The stand-in does not reproduce the tester's comparison** (below). It orders the kit's runs and decides nothing.
7. The kit: the runs in this order, a table per part of the network and per kernel, the result file written after every run.

## The stand-in (`tools/turing/`)

`standin.cpp` is a DLL that `sitecustomize.py` loads into the process of `ab.py`, `nodes.py` or `smoke.py`; it hooks the driver's graph creation, so it works
on any engine DLL, with no build and no switch of the engine. Per kernel it computes the CTAs a Turing SM holds (65 536 registers with the
counts of `ptxas` for `sm_75`, 64 KB, 32 warps, 16 CTAs) and raises the kernel's request for shared memory: first to the same share of this SM as it would
take of 64 KB, then until the count is Turing's. The engine gets the Turing answer to `cudaOccupancy...`, so it picks its placements and band heights
for it. `NR_V2_PAD` and `NR_MID16_PAD` (the brief) do this for two families with one number each; `dw16`, the features and nr-dropin's kernels had none.

The size: 1216x704 on 26 SMs has the padded pixels per SM of 1920x1152 on 68 within 1.5 %: 15 windows of 512 channels on 26 SMs (40 on 68), 60 of 256 (135).

Not modelled: the MMA rate, the L2, clock and memory bandwidth per SM; a kernel that this card's driver compiles to more registers holds fewer CTAs than
on Turing (nr-dropin's `ffn_row_c128_*` 1 for 2, `ffn_row_c64_*` 2 for 3, `ffn_c32_up`, `gemm_lr`, `dwconv3x3` 3 for 4, our `global_dense_h` (6,2) 4 for 5,
`window_pair16` 128 5 for 6): bits 16, 32 and 128 are judged too harshly here. In the last runs every other kernel got exactly Turing's count (`NR_TURING_LOG`).

**Against the one thing known.** On machine T, small padding, nr-dropin's own DLL took 9.24 ms and the first kit's engine 9.95: -7 %. nr-dropin's whole path
inside our engine (`NR_PTX=255,NR_V2_FLOW=0`) against that same kit DLL:

| Where | nr-dropin's path against the first kit's DLL |
|---|---|
| machine A, 1080p (nr-dropin's own DLL, 2026-12-24) | +17 % |
| machine A, 1216x704, no limit | +0.50 to +0.51 ms paced, +5 to +6 % |
| the stand-in, 1216x704 | +0.43 to +0.60 ms paced, +5 to +7 % |
| machine T, 1080p | -7 % |

So the size moves the comparison by 11 points of the 24, the CTA limit by none, and the sign is not reached: **about 12 points, close to 1 ms of this frame, are not
modelled, and a kernel of nr-dropin's that loses less than that here may win on Turing.** The comparison mixes sources (its own DLL there, its kernels in our engine here). The
other reading, small padding (-3 % on T), cannot be repeated at this size: 1216x704 is padded the same both ways.

## The ranking

Paired to the same engine without the switch, `ab.py --fps 0,120 30` (the second table paced only), three separate runs, ms. Engine: joined from `h32` b9c010a and
`hmid` e1f2731; `NR_V2_TWO` and `NR_G16_CUT=0:2:0:2`: the integrator's fourth join (`j4_sm75.dll`).

| Setting | Back to back | At 120 a second | Picture |
|---|---|---|---|
| `NR_NARROW` (`h32`) | -1.001 -0.986 -1.236 | -1.010 -1.052 -1.063 | another network |
| `NR_PTX=12` | -0.775 -0.863 -0.829 | -0.860 -0.861 -0.903 | other rounding |
| `NR_PTX=4` | -0.497 -0.451 -0.571 | -0.551 -0.477 -0.525 | other rounding |
| `NR_PTX=8` | -0.247 -0.173 -0.321 | -0.297 -0.187 -0.266 | other rounding |
| `NR_V2_ROWS=12` | -0.231 -0.284 -0.219 | -0.161 -0.252 -0.367 | same bytes |
| `NR_V2_WIDE=2` | -0.051 +0.041 -0.111 | -0.061 +0.013 +0.025 | same |
| `NR_V2_FLOW=0` | +0.545 +0.543 +0.658 | +0.456 +0.479 +0.608 | same |
| `NR_PTX=255` | +0.763 +0.891 +0.850 | +0.847 +0.801 +0.796 | other rounding |

| Setting, at 120 a second | | Setting | |
|---|---|---|---|
| `NR_V2_ROWS=8` | -0.342 -0.197 -0.244 | `NR_V2_FLOW_ROWS=48` | -0.068 -0.038 -0.095 |
| `NR_V2_WIDE=3` | +0.089 -0.016 0.000 | `NR_V2_TWO=6` (`hmid`) | +0.110 -0.031 +0.226 |
| `NR_G16_CUT=0:2:0:2` | -0.058 -0.101 +0.063 | `NR_G16_ATT=1:1` | +0.064 +0.078 +0.002 |
| `NR_V2_FLOW=10` | +0.091 +0.092 +0.113 | `NR_G16_CUT=0:4:0:4` | +0.134 +0.160 +0.103 |
| `NR_V2_FLOW=3` | +0.212 +0.185 +0.112 | `NR_V2_WIDE=1` | +0.195 +0.200 +0.187 |
| `NR_PTX=1` | +0.193 +0.316 +0.112 | `NR_PTX=2` | +0.444 +0.218 +0.210 |
| `NR_PTX=64` | +0.339 +0.183 +0.295 | `NR_PTX=32` | +0.369 +0.326 +0.359 |
| `NR_PTX=128` | +0.552 +0.566 +0.569 | `NR_PTX=16` | +0.661 +0.620 +0.641 |

Measured before the fix only, on a quieter machine: the narrow network behind `NR_PTX=12` -1.010 -1.006 -1.016 (the two add up); `NR_V2_FLOW_ROWS=120` +0.21 to +0.24;
`NR_G16_ATT=1:2` and `NR_G16_ORDER=0` +0.01 to +0.03. Behind `NR_PTX=12`, after the fix, one run: `NR_PTX=44` +0.444, `NR_V2_FLOW=10` +0.069.

The same without the CTA limit (`NR_TURING=0`, `base_sm75.dll`, `join2`, `h32` n8), three runs, quieter machine:

| Setting | Back to back | At 120 a second |
|---|---|---|
| `NR_PTX=12` (base 7.39 to 7.45 ms) | -0.650 -0.689 -0.708 | -0.758 -0.711 -0.713 |
| `NR_V2_ROWS=12` | -0.060 -0.201 -0.215 | -0.260 -0.216 -0.226 |
| `NR_V2_WIDE=2` | +0.012 -0.005 +0.008 | 0.000 +0.003 +0.015 |
| `NR_V2_WIDE=1` | +0.150 +0.127 +0.147 | +0.107 +0.107 +0.105 |
| `NR_V2_FLOW=0` | +0.631 +0.635 +0.628 | +0.595 +0.621 +0.612 |
| `NR_PTX=255` | +1.120 +1.160 +1.116 | +1.241 +1.192 +1.213 |

**Every kernel alone** (`NR_NODES=1`, one run, ms; the sums are not the frame, whose bands overlap):

| Part | ours, no limit | ours | `NR_PTX=12` | `NR_PTX=255` | narrow |
|---|---|---|---|---|---|
| in, 32 channels | 1.202 | 1.172 | 1.117 | 1.205 | 0.522 |
| 64 | 0.370 | 0.380 | 0.361 | 0.417 | 0.427 |
| 128 | 0.367 | 0.379 | 0.359 | 0.509 | 0.379 |
| 256 and 512 | 0.864 | 0.811 | 0.611 | 0.636 | 0.870 |
| global | 1.994 | 2.022 | 1.990 | 2.229 | 2.017 |
| 256 and 512, up | 0.905 | 0.975 | 0.667 | 0.690 | 0.919 |
| 128, up | 0.388 | 0.376 | 0.370 | 0.489 | 0.416 |
| 64, up | 0.420 | 0.424 | 0.441 | 0.422 | 0.462 |
| 32, out | 1.125 | 1.185 | 1.239 | 1.208 | 0.812 |
| sum | 7.634 | 7.723 | 7.156 | 7.805 | 6.823 |

nr-dropin's kernels win at 256 and 512 channels only (0.5 ms), which is `NR_PTX=12`. My note of 04:48 named its 64-channel level in the bands as a lead: that came from the rounding error and is withdrawn.

## The global stage in bands: not built

The stage twice side by side costs 0.37 to 0.42 ms less a copy than alone (`NR_NODES=3`, 2.37 ms; the limit does not touch these kernels, nor did the rounding error): the most a perfect overlap could
give. A model of the real thing (`NR_TURING_GBANDS`, `standin.cpp`: its 42 kernels as bands of token rows, each band its share of the CTAs, a barrier only in front of each
attention, which reads every row) takes, in ms, medians of three runs:

| | chain | 2 bands | 3 bands | 4 bands |
|---|---|---|---|---|
| stand-in, 1216x704 | 2.367 to 2.381 | 2.713 to 2.796 | 2.795 to 2.861 | 2.434 to 2.495 |
| no limit, 1216x704 | 2.358 to 2.381 | 2.716 to 2.769 | 2.814 to 2.833 | 2.446 to 2.454 |
| stand-in, 1920x1080 | 4.857 to 4.866 | 4.878 to 4.911 | 4.933 to 4.939 | 4.828 to 4.865 |

Its kernels are one wave of CTAs each, all of which end together, so a band has nothing to run beside. The model is kind to the caches (every band reads the first rows' data).

## The kits

- `tools/bench/card.py`: the RTX 20 list in the order above, with `ptx12` and the kernel tables (`nodes`, `nodes12`, `nodes255`) among the first eight runs; new runs `p12wide2`,
  `p12flow10`, `p12rows48`, `wide1`, `wide2`, `wide3`, `two6`; `narrow`, `p12narrow`, `nodesnarrow` only by name and only with a `.narrow` file beside the weights (every other
  run sets `NR_NARROW=0`). `tiles12` has the automatic count at 256 channels now, as ranked; the old form is `tiles12b`. **A table of every kernel**, part by part with the runs side by
  side, then kernel by kernel. The result file is written after every run: last time the tester ran two settings only. The default runs again behind the eighth run and at the end.
- `tools/card_test.py --quick` on an RTX 20: also `ptx12` and its table.
- `tools/make_kit.sh`: `KIT_ENGINE=<dll>` takes a built SM75-only DLL. `tools/kit_readme.txt`: third kit.
- Trial kit: `swarm/r5/proxy/native/out/kit_rtx20.zip`, engine = `h32` b9c010a and `hmid` e1f2731 joined with `git merge-file` in a scratch folder (no conflict).
  Checked: its whole list ran on machine A with 20 frames a run, no failure, no folder or user name in the file (functional only: the card was shared and
  the first runs loaded, so its times do not count); `verify16`, 1080p: no conflict in any plan for `NR_PTX` 0, 4, 8, 12, 60, 12 with `NR_V2_WIDE=2`, 12 with `NR_V2_FLOW=10`, and `NR_V2_ROWS=12`.
  The default is bit-identical to `base_sm75.dll` and `NR_PTX=12` in bands to itself as a chain (`same.sh`, 1080p). It is older than `NR_V2_TWO`: `two6` runs the default there. Not checked: the joined engine against PyTorch, the tuner of the kit.
- **Not sent, and not to be sent as it is**: the integrator makes the kit again from the merged engine: `CUDA_PATH=... sh tools/make_kit.sh`, and, after `ngx\build.ps1 -OneFile -Weights`,
  `sh tools/make_kit.sh --cards`. The second kit was not made here (it needs the released one-file DLL). No `.narrow` file is in the kit (it is made from the weights): the user's decision.

## Reproduce

    sh tools/turing/build.sh; python tools/turing/regs.py native/out/exp/regs.txt <each sm75 dll> native/build/ptx/stats.json
    AB_W=1216 AB_H=704 sh tools/turing/run.sh .venv/Scripts/python.exe tools/bench/ab.py --fps 0,120 30 a.dll "a.dll@NR_PTX=12"     (ab.py of track meas)
    sh tools/turing/batch.sh <list> <out>          several line-ups in one hold; NR_TURING=0 in front: without the limit

`NR_TURING_LOG=<file>` lists every kernel with its CTAs here, asked for and got. Raw outputs: `swarm/r5/proxy/native/out/exp/` (untracked).

## What remains

- The tester's card: everything. If `ptx12` holds there: whether `NR_PTX` may go into a plan or be the default for Turing (not the default's picture: the user decides).
- Edits outside my files: none in the engine. `tools/tune_*.py` are `tune-core`'s and untouched here; the kit takes them from the tree it is made in.

## Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-26 | stand-in for a Turing SM (`tools/turing/`), scratch engine joined from `r5/h32` b9c010a and `r5/hmid` e1f2731, `NR_PTX=12` against the same engine without it | DWConv | SM75 on A, CTAs held to Turing's | 1216×704 | base 7.7 to 8.7 ms, busy machine | `ab.py --fps 0,120 30`, three runs: paired -0.860 -0.861 -0.903 paced, -0.775 -0.863 -0.829 back to back; without the CTA limit, against `base_sm75.dll` (7.39 to 7.45), -0.758 -0.711 -0.713 paced. Says nothing about a Turing card; full ranking in the report | [report](../reports/round5/proxy.md) |
| 2026-12-26 | same stand-in and engine, `NR_V2_ROWS=12` | DWConv | as above | 1216×704 | as above | paired -0.161 -0.252 -0.367 paced, -0.231 -0.284 -0.219 back to back | same |
| 2026-12-26 | same stand-in, nr-dropin's whole path (`NR_PTX=255,NR_V2_FLOW=0`) against the first kit's DLL | DWConv | as above | 1216×704 | 8.65 to 9.13 ms (kit 1) | paired +0.601 +0.487 +0.430 paced; without the limit +0.504 +0.513 +0.514. Machine T: about -7 %: the stand-in does not reproduce it | same |
| 2026-12-26 | same stand-in, the global stage as a chain against a timing model of bands of token rows | DWConv | as above | 1216×704, 1920×1080 | 2.37 ms; 4.86 ms | 2, 3, 4 bands: 2.71 to 2.80, 2.80 to 2.86, 2.43 to 2.50 ms; 4.88 to 4.91, 4.93 to 4.94, 4.83 to 4.87 ms. Not built | same |

## Text for `docs/`

NATIVE §N13, limits: "`tools/turing/` holds every kernel of an SM75-only DLL to a Turing SM's CTAs on a newer card. At 1216x704 on 26 SMs (the blocks per SM of 1080p on 68) it
ranks `NR_PTX=12` first (-0.9 ms of 8) and `NR_V2_ROWS` first among the bit-identical switches (-0.2 to -0.3), the same without the limit. It does not reproduce the tester's -7 % for
nr-dropin's path against the first kit (+5 to +7 % there), so it orders the kit's runs and decides nothing." NATIVE §N16: the kit's per-kernel table, the order, the file written after every run.
DECISIONS §O22: "third kit, first question `ptx12`".
