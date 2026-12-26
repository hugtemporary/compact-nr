# Round 4: the narrow network (`prune`) on the merged engine

2026-12-24. Sandbox `swarm/r4/narrow/`. Base: `native/out/compact_nr.dll` (the merge of round 4 as installed; **not** the base of `prune/REPORT.md`, which is the engine before the
round). RTX 5060 Laptop GPU (SM 12.0, 26 SMs), driver 621.47, DWConv model with `.qcal` and `.gcal`, narrow weights `swarm/r4/prune/final.narrow`, V1 FP8, 1920x1080 unless stated,
every GPU command under the lock and only while no game ran.

## Result

**0.70 ms less per frame at 1080p on top of the merged engine: 6.15 to 5.45 ms.**

| `tools/bench/ab.py`, `compact_nr.dll` and the narrow network in turn, two engines, three runs each | `compact_nr.dll`, median, ms | narrow, with `final.narrow`, median, ms | Paired difference, ms |
|---|---|---|---|
| 1920x1080, 60 rounds, **four-image build**, last session (02:52) | 6.155, 6.154, 6.160 | 5.446, 5.456, 5.455 | **-0.704, -0.694, -0.697** |
| 1280x720, 60 rounds, four-image build (02:53) | 3.367, 3.376, 3.381 | 3.065, 3.071, 3.070 | **-0.300, -0.301, -0.311** |
| 2560x1440, 30 rounds, four-image build (02:54) | 10.795, 12.729, 10.766 | 9.530, 11.202, 9.595 | **-1.258, -1.716, -1.191** (second run disturbed) |
| 1920x1080, 60 rounds, development build (02:33) | 6.119, 6.156, 6.139 | 5.437, 5.474, 5.463 | **-0.681, -0.674, -0.694** |
| 1280x720, 60 rounds, development build (02:34) | 3.364, 3.360, 3.371 | 3.051, 3.056, 3.066 | **-0.310, -0.305, -0.308** |
| 2560x1440, 30 rounds, development build (02:35) | 10.637, 10.728, 10.832 | 9.473, 9.561, 9.632 | **-1.175, -1.174, -1.074** |

Nothing else ran during the first three rows; a compiler at idle priority ran beside the last three.

**The output is that of track `prune`, bit for bit** (its `final.dll` with the same file: 154 of 154 frames of the gate's seven sets, with history). So its quality findings hold as they
are: the network is changed, the full gate says WORSE on the synthetic set only, PASS on the six sets of real pictures. Without a narrow file, or with `NR_NARROW=0`, the engine is
`compact_nr.dll`, bit for bit.

## 1. The frame after each step

`tools/bench/ab.py`, 1080p, paired difference to `compact_nr.dll`, three interleaved runs. All rows are from one session (02:52 to 02:53, nothing else running); the readings of a step in other
sessions differ by up to 0.1 ms or more (step 1: -0.508, -0.465, -0.498 at 01:16), so compare only within it.

| State | Median, ms | Paired, ms | Output |
|---|---|---|---|
| `compact_nr.dll` | 6.07 to 6.16 | | |
| 1. port, in bands (`n1.dll`) | 5.750, 5.717, 5.716 | -0.332, -0.363, -0.345 | `prune`'s, 154 of 154 |
| 2. + decoder pair fused (`n2.dll`) | 5.613, 5.596, 5.603 | -0.475, -0.484, -0.458 | the same |
| 3. + `last16_e4` (`narrow_full.dll`) | 5.446, 5.456, 5.455 | -0.704, -0.694, -0.697 | the same |

| Step | What | Verdict |
|---|---|---|
| 1 | `prune`'s kernels on the merged engine, `narrow16_e4` and the narrow forms of `onepass32_e4` run in bands | kept |
| 2 | the decoder pair fused again: `duo32_e4` KIND 3 reads the 16-channel skip and writes the 16-channel state | kept: 0.13 to 0.14 ms faster than the unfused blocks in bands (one session, `logs/n2o.txt`) |
| 3 | `last` + head + compose in one kernel in the style of `edges`: `last16_e4` | kept: 0.13 ms (`logs/n3b.txt`: +0.132, +0.130 ms without it) |
| 3b | the same row loop for `first`, encoder.0.0, encoder.0.1 (features and states through the texture unit, scatter convolution) | **built, identical, no gain: dropped** (source: `next3_march16.cuh`, wired by `work/s3.py`). Against `narrow16_e4`: `first` +0.009, +0.019; encoder.0.0 +0.010, -0.010; encoder.0.1 -0.005, +0.014 ms. These kernels wait for memory, not for their loads |
| - | rows per CTA 36 to 144, 3 to 8 bands | flat within 0.03 ms (96 and fewer rows) or slower; defaults kept: 6 bands; 36 rows for `narrow16_e4`, 72 with pooling and for `last16_e4` |

### Nodes, each alone (`nodes.py`, three runs, minimum / median, ms; `logs/nodes.txt`)

| | `compact_nr.dll` | narrow |
|---|---|---|
| features | 0.194 / 0.200 | 0.197 / 0.199 |
| `first` | 0.669 / 0.670 | **0.346 / 0.349** |
| encoder.0.0 and 0.1 | 0.335 / 0.335 (one launch) | **0.083 + 0.105 / 0.085 + 0.105** |
| window pair 64 with the down linear | 0.283 / 0.290 | 0.280 / 0.284 |
| decoder.0.0 and 0.1 (one launch) | 0.299 / 0.306 | 0.313 / 0.313 |
| `last` + compose (one launch) | 0.637 / 0.637 | **0.416 / 0.419** |
| **sum** (62 and 63 nodes) | **5.705 / 5.860** | **5.094 / 5.163** |

## 2. What changed, against `native/`

| File | Change |
|---|---|
| `narrow16.cuh` (new, from `prune`) | last argument `start`, the first row |
| `last16.cuh` (new) | `last16_e4<WARPS, HT>` (64 and 96 hidden units; `final.narrow` has 96), `Taps16`, `Line16` |
| `duo32.cuh` | KIND 3, `DuoNarrow`, `DuoShared`; `duo_conv` split into `duo_sums` and the projection; `duo_ffn` hands out the codes of its result. KIND 1 and 2: same registers as before (156, 168), same output |
| `onepass32.cuh`, `pair.cuh` (from `prune`, three-way merge) | `NARROW`, `HT`, MODE 4; input form 5 |
| `flow.cuh` | kinds for `narrow16_e4` and `last16_e4`; `onepass32_e4` with seven template arguments; a kernel can name its rows per CTA (`tall`); input form 5; the rule for 16-channel skips below |
| `engine.cu` | `prune`'s parts; the narrow file's up linear also replaces the copy in unit order that `dw_b` reads; the skip matrix with its rows in fragment order for `duo32_e4`; launch of `last16_e4` |

- **Left out of `prune`:** `hidden_units` / `NR_PRUNE` (32-channel blocks with fewer hidden units, dropped there; nine kernel instantiations) and `last` with 128 hidden units.
- **`merge.diff`** is the difference to `native/`. `build.ps1` is the sandbox's: do not copy it.
- **To ship:** the file as `model_dwconv.fp16.narrow` beside the weights switches it on for everybody; under another name it needs `NR_NARROW=<file>`.

**A race found by the switch matrix, fixed.** With the early blocks alone (`NR_NARROW_LATE=0`, or a file without the late tensors) decoder.0.1 writes 32-channel rows into the buffer
where the 16-channel skip of decoder.0.0 lies; band by band it ran ahead of its readers (up to 147 codes). `flow.cuh` now makes it wait for the whole block in front. The default path was
never concerned: there both rows have the same length.

## 3. Checks

| Check | Result |
|---|---|
| Frames against `prune/native/out/final.dll`, both with `final.narrow` (`work/same.py`, the gate's seven sets) | 154 of 154 identical |
| Frames against `compact_nr.dll` without a file: full gate (`logs/gate_off.txt`) | **PASS**, 154 of 154 identical, FP16 path identical |
| Full gate with the file (`logs/gate_narrow.txt`), MSE narrow / base | seq-004102 6.93e-5 / 1.49e-4, seq-003135 5.02e-5 / 7.60e-5, six 6.71e-5 / 1.59e-4, six-720 6.21e-5 / 1.45e-4, six-1440 5.63e-5 / 1.65e-4, six-1366 6.22e-5 / 1.45e-4: **PASS**; synth 1.54e-4 / 1.25e-4: **WORSE**. To the last digit `prune`'s table. Second run identical, FP16 path identical |
| Switches (`logs/switches.txt`) | 39 of 39 identical to the reference with the same network: each switch of the merge, `NR_NARROW_LATE=0`, seven sizes from 256x144 to 2560x1440 with the default path and with everything new off |
| `nr_set_params` and intensity changed every frame, against `prune`'s DLL (`logs/params_narrow.txt`) | identical in all nine frames |
| Race check, 66 plans at 1920x1080, 1280x720, 2560x1440 | no conflict: default (63 kernels, 18 in bands, 148 launches at 1080p) and `NR_NARROW_LATE=0` |
| `narrow_sm75.dll` against `compact_nr_sm75.dll` (720p) | identical, with and without the file (it never reads it) |
| `narrow_full.dll` | with the file `prune`'s frames, without it `compact_nr.dll`'s (54 of 54 each, `logs/full.txt`); FP16 path identical, new and old (`NR_V2=0`), with or without the file |
| Direct3D 12 test host, `narrow_full.dll`, queue mode, 20 frames (`logs/d3d_narrow.txt`) | PASS, 20 of 20 the same through our NGX DLL and through `nr_d3d12_*`; on the card 5.77 and 6.40 ms (means of 20 frames, not interleaved with anything) |
| Registers | `last16_e4` 120, `duo32_e4` 163 (KIND 3), 168, 156, `narrow16_e4` 71 to 127, narrow `onepass32_e4` 127 and 128, window pair with input form 5: 80. No spills in the new kernels |
| 4000 frames in one engine | median 5.458 ms on the event timer, mean 5.830 ms (5.293 to 16.065) by the engine's log, no warning, no release of `level_e4`'s watchdog (`logs/soak.log`) |

The race checker (`probe/verify.cpp`, access model extended to `narrow16_e4`, `last16_e4`, KIND 3, the 16-channel forms of `onepass32_e4` and input form 5) sees mistakes in the new
entries: with the reach of the narrow kernels shortened on purpose it reported 30 conflicts, between those kernels.

## 4. Switches

| Switch | Meaning |
|---|---|
| `NR_NARROW=<file>` / `0` | the narrow network with that file / never. Unset: `<weights>.narrow` if it exists |
| `NR_NARROW_LATE=0` | only `first`, encoder.0.0 and encoder.0.1 in 16 channels |
| `NR_NARROW_BAND=<rows>` | rows per CTA of the narrow kernels |
| `NR_EDGE` bit 4 | off: `narrow16_e4` MODE 5 and `compose4` instead of `last16_e4` |
| `NR_DUO=0` | the decoder pair as two launches |

All of them leave the picture as it is, except `NR_NARROW` and `NR_NARROW_LATE`, which change the network.

## 5. What remains (estimates)

- encoder.0.0 and encoder.0.1 as one launch (as `half` did in 32 channels): the state between them would stay in registers. They take 0.19 ms as nodes and overlap in bands, so perhaps
  0.03 to 0.06 ms. Not tried.
- `last` with 64 hidden units: `prune` measured 0.1 to 0.2 ms with its kernel; `last16_e4<4, 8>` is compiled (116 registers), but no fitted file was gated.

## 6. Not verified

In game; any other card; a picture by eye (the frames are `prune`'s: `swarm/r4/prune/pictures/`); presets F and H, which `prune` found further from FP16 than the base; 4K; the odd engine
instances of `integ/REPORT.md` section 5.

## 7. Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-24 | **narrow network on the merged engine** (`first`, encoder.0.*, `last` in 16 channels, decoder pair between 16-channel states), V1 FP8, four-image build | DWConv, `.qcal`, `.gcal`, `final.narrow` | A, native | 1920x1080 | **5.446, 5.456, 5.455 ms** (`compact_nr.dll` 6.155, 6.154, 6.160) | `ab.py` 60 rounds, three runs, two engines interleaved, nothing else running; paired -0.704, -0.694, -0.697 ms. **Changes the network**: the frames of `prune` bit for bit; full gate PASS on six sets, WORSE on synth | swarm/r4/narrow |
| 2026-12-24 | the same | the same | A, native | 1280x720 | 3.065, 3.071, 3.070 ms (3.367, 3.376, 3.381) | paired -0.300, -0.301, -0.311 ms | swarm/r4/narrow |
| 2026-12-24 | the same | the same | A, native | 2560x1440 | 9.530, 11.202, 9.595 ms (10.795, 12.729, 10.766) | 30 rounds; paired -1.258, -1.716, -1.191 ms; second run disturbed | swarm/r4/narrow |
| 2026-12-24 | steps of it: narrow kernels in bands, decoder pair unfused / fused | the same | A, native | 1920x1080 | 5.750, 5.717, 5.716 / 5.613, 5.596, 5.603 ms (6.085, 6.076, 6.065) | 45 rounds, three engines; paired -0.332, -0.363, -0.345 / -0.475, -0.484, -0.458 ms | swarm/r4/narrow |
| 2026-12-24 | sum of the graph's nodes, `compact_nr.dll` / narrow | the same | A, native | 1920x1080 | 5.705 / 5.094 ms (minimum), 5.860 / 5.163 (median) | `nodes.py`, three runs, 62 and 63 nodes | swarm/r4/narrow |
| 2026-12-24 | 4000 frames in one engine, narrow | the same | A, native | 1920x1080 | 5.458 ms | `smoke.py`; engine's log: mean 5.830, min 5.293, max 16.065 ms | swarm/r4/narrow |
