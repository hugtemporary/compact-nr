# Round 5: the narrow network (16-channel ends) in today's engine (track `narrow`)

## State

Done; nothing pending but the user's judgement of the picture. `native/out/final.dll` = `n4.dll` (development image), built from the sources of 14c990e.
`native/out/n4_full.dll`: four images. The files to use: `native/out/narrow_r5_96.narrow` (candidate for the user), `narrow_r5_64.narrow` (64 units).

## Result

**0.70 to 0.73 ms less a frame at 1080p on V1, off unless a `.narrow` file is there.** RTX 5060 Laptop GPU, driver 621.47, merged weights (D49), V1 FP8,
`ab.py --fps 0,120 40` of `r5/meas`, `base.dll` against `n4.dll` with round 4's `final.narrow`, three runs a size, timing class. Paired, ms:

| Size | paced, 120 a second | back to back (power cap active) |
|---|---|---|
| 1920x1080 (paced medians 6.08 to 6.09 against 5.37 to 5.38) | -0.718, -0.697, -0.725 | -0.741, -0.757, -0.771 |
| 1280x720 | -0.323, -0.326, -0.325 | -0.312, -0.325, -0.322 |
| 2560x1440 | -1.317, -1.268, -1.249 | -1.539, -1.391, -1.381 |

Track `verify` repeated 1080p with `n3.dll`: -0.73, -0.71, -0.71 paced; 0.00 without the file. `narrow_r5_96` differs from `final.narrow` only in the head's weights,
so it costs the same by construction; it was not timed on its own.

**The full gate says WORSE, on every file tried.** It changes the network; whether it ships is the user's decision (D46, O20).

| Full gate against `base.dll`, MSE narrow / base; signed, codes | round 4's `final.narrow` | **`narrow_r5_96`** | `narrow_r5_64` |
|---|---|---|---|
| seq-004102 (history) | 6.01e-5 / 1.12e-4; -0.56: WORSE | 5.69e-5; +0.01: PASS | 6.02e-5; +0.13: WORSE |
| seq-003135 (history) | 8.19e-5 / 9.53e-5; -0.76: PASS | 7.30e-5; -0.16: WORSE | 7.53e-5; -0.05: WORSE |
| six | 7.23e-5 / 1.39e-4; -0.16: WORSE | 7.35e-5; +0.34: PASS | 7.28e-5; +0.37: PASS |
| six-720 | 6.28e-5 / 1.26e-4: PASS | 6.47e-5: PASS | 6.48e-5: PASS |
| six-1440 | 5.84e-5 / 1.41e-4: WORSE | 6.03e-5: PASS | 5.96e-5: PASS |
| six-1366 | 6.74e-5 / 1.25e-4: PASS | 6.87e-5: PASS | 6.93e-5: PASS |
| synth | 1.80e-4 / 1.33e-4: WORSE | 1.71e-4: WORSE | 1.78e-4: WORSE |
| Rules broken | 10 | **4**: 003135 bright bin +0.54 codes (base -0.07); synth mean x1.28, worst frame 6.4e-4 / 3.3e-4, bright bin -1.37 (-0.39) | 5 |

On the six sets of real pictures the mean error is 0.43 to 0.77 of the base's (`narrow_r5_96`). Synthetic pictures are the weak spot, as in round 4.
Three files were gated; the constant below was measured on calibration pictures, but naming `narrow_r5_96` the candidate used the gate's result.

**Example frames**: `native/out/examples_narrow/`, 13 frames, each as `_1_base`, `_2_narrow` (`narrow_r5_96`) and `_3_difference_x16` (grey = equal). Mean absolute
difference 1.4 to 3.4 codes, largest 42. The narrow picture is lighter by 0.2 to 3.3 codes, mostly in dark scenes (`six_f04`, `six_f00`), where the base is too dark against FP16. I
looked at two of them, scaled down: no artefact seen.

### Nodes, each alone (`nodes.py 3`, `narrow_r5_96`, minimum / median, ms, 04:07)

| | `base.dll` | narrow |
|---|---|---|
| features | 0.1841 / 0.1865 | 0.1905 / 0.2004 |
| `first` | 0.7373 / 0.7697 | 0.3608 / 0.3806 |
| encoder.0.0 + 0.1 + pooling | 0.3684 / 0.3922 | 0.1553 / 0.1574 |
| decoder.0.0 + 0.1 | 0.3198 / 0.3339 | 0.3191 / 0.3524 |
| `last` + compose | 0.6721 / 0.8071 | 0.4668 / 0.5053 |
| **sum of the 62 nodes** | 6.028 / 6.338 | **5.152 / 5.318** |

## What changed

| File | Change |
|---|---|
| `narrow_file.cuh` (new) | the `.narrow` reader for both paths: `nrnarrow::File` |
| `narrow_host.cuh` (new) | inside the engine's class: `load_narrow`, `narrow_fault`, `prepare_narrow`, the weights that follow `nr_set_params`, `launch_narrow`, `launch_narrow_pair` |
| `narrow16.cuh`, `last16.cuh` (new) | round 4's kernels, unchanged but for two references in comments |
| `enc16.cuh` (new) | `enc16_e4<4, 6>`: encoder.0.0, encoder.0.1 and the pooling in one launch. 164 registers, 4928 bytes of shared memory, 3 CTAs per SM, no spill |
| `tools/narrow/fp16_tensors.py` (new) | adds `fp16.*` and `model.down.0` to a file; no GPU |
| `tools/narrow/head_bias.py` (new) | measures and moves the head's constant |

**Edits outside my own files**, all additive:
- `duo32.cuh` (v1): KIND 3, `DuoNarrow`, `DuoShared`, `duo_sums` split out of `duo_conv`, `duo_ffn` returns its codes, one more argument of `duo32_e4`.
- `onepass32.cuh` (v1): `Merge32::narrow`, template arguments `HT`, `NARROW`, MODE 4. `pair.cuh` (v1): input form 5.
- `flow.cuh`: signatures of `narrow16_e4`, `last16_e4`, `enc16_e4`; `skip16`, `out16`, `tall`; `duo32_e4` has 14 arguments; input form 5; the rule that keeps 32-channel rows from running over a 16-channel skip.
- `engine.cu`, blocks marked `r5/narrow`: includes, `initialize`, `apply_params`, `onepass32`, `duo32`, `pair_level`, the pipeline's level 0 and end, `flow_replay`, members; and an empty `prepare_narrow16()` in a block `r5/h32`.

### The file rule, tested case by case (`native/out/beside.py`, 720p)

| Case | Result |
|---|---|
| no file; or a file beside the weights with `NR_NARROW=0` | the normal network |
| `<weights>.narrow` beside the weights, or `NR_NARROW=<file>` | narrow, same frame |
| file beside the weights cut short, or made for another model (`dropin_qat_v5`) | normal network, a WARNING in the log |
| `NR_NARROW` names a missing or broken file | creation refused with the reason |
| model inside the DLL (resources added to `n4.dll`), no file beside it | the normal network |
| the same with a file beside it | narrow |

The model check compares `down.0.weight` with the file's copy: refused above 2e-5 of its energy (tonight's checkpoints 1e-7 to 3e-7, `dropin_qat_v5` 1.3e-4). A file without the copy
(round 4's) is not checked. The real one-file build (`ngx\build.ps1 -OneFile`) was not made.

### Switches (for NATIVE §N19)

`NR_NARROW=<file>` / `0`; `NR_NARROW_LATE=0`: only the early blocks in 16 channels; `NR_NARROW_PAIR=0`: the narrow encoder as two launches; `NR_NARROW_BAND=<rows>`: rows per CTA.
`NR_NARROW` and `NR_NARROW_LATE` change the picture, the other two do not.

## Leftovers of the brief

- **encoder.0.0 and 0.1 fused: kept.** Stand-alone, 60 rounds, median: 0.159 ms against 0.101 + 0.118. In the frame, `NR_NARROW_PAIR=0` against the default: -0.034, -0.039 ms paced, -0.037,
  -0.026 back to back (two runs); `verify` read -0.076, -0.064, -0.069 paced and -0.024, -0.034, -0.031. Inside the estimate of 0.03 to 0.06, or a little above.
- **`last` with 64 units: works, not proposed.** Against 96 units, three runs: -0.040, -0.112, -0.052 ms paced; -0.076, -0.104, -0.051 back to back. Less than the 0.1 to 0.2 expected, five rules broken
  instead of four, a second real set WORSE. The file is there if the user prefers it.
- **The head's constant.** Since round 4 the weights in use became the merged ones, and the gate's reference with them; `final.narrow` now breaks ten rules instead of four. On 24 calibration pairs with
  history it was 0.45 to 0.56 codes too dark. `head_bias.py` moves only the head's constant by that: afterwards +0.01 on the same pairs, MSE 1.29e-4 to 1.23e-4 (base 2.27e-4). With no move it writes round 4's file byte for byte.
  What a constant cannot repair stays: bright areas -1.3, dark areas +1.0 codes on those pairs. That needs a new fit on the merged weights (crops of round 4 are of the exact weights).

## Checks

| Check | Result |
|---|---|
| Without a file, full gate, `n4.dll` against `base.dll` | PASS, every frame identical, FP16 identical, second run identical |
| Without a file, `contract.py` frames | identical: `n4_full.dll` against `base_full.dll`, V1 at three sizes, FP16 at two; `n3_sm75.dll` against `base_sm75.dll` at two sizes |
| With round 4's file, FP16 path (`m16n8k16`) and SM75 build at this commit | identical to without: they do not use it until `h32`'s part is merged |
| **Against round 4's narrow engine, on the exact weights** (`native/out/model_exact`) | identical at 1080p, 720p, 1440p, and with `NR_NARROW_LATE=0` at 1080p |
| The same on today's merged weights | **not possible**: there round 4's engine gives the frames of the normal network, with the file named. Why was not looked into |
| Bands and fused kernels against none | identical at 1080p, 720p, 1440p, 1366x768, 640x360, 256x144, 1080x1920 |
| Encoder in one kernel or two | identical at 1080p, 720p |
| `NR_RESOLUTION=half` | without a file the base's bytes; with it, bands or not identical. That picture was not judged |
| `final.dll`, repeated by `verify` | gate PASS without the file; with `narrow_r5_96` WORSE on the same two sets, same numbers |
| Race check | `verify` (b75ae43, narrow kernels in the plan): no conflict with the file at three sizes, without at 1080p, for 2358bfc |
| `n4_full.dll` with the file | the frames of the development build at three sizes |

My own first race check was void: the checker did not list the new kernels and planned them whole. `verify`'s run is the one that counts.

## Tried and dropped

| Attempt | Result |
|---|---|
| `enc16_e4` on a plain grid, bands of 36 to 144 rows | median 0.179 to 0.200 ms, against 0.159 to 0.171 with the rows dealt as one list (shares skewed by 0, 20, 40; 20 kept) |
| its weights in shared memory (126 registers, 4 CTAs per SM) | 0.167 ms, against 0.159 |
| three warps a CTA | 0.180 to 0.191 ms. Two warps: 0.193 to 0.206 and wrong pictures (72 threads must read the taps; now a compile error) |
| Features folded into the narrow `first` | not built: `edges` measured the fold 0.12 to 0.16 ms slower in round 4, for the 32-channel `first`. For the narrow one this is a guess, not a measurement |

## Not verified

In game; a careful look at the frames; presets of `nr_set_params` other than `contract.py`'s live changes (round 4 found F and H further from FP16 than the base); any other card; `narrow_r5_96` timed
on its own; the real one-file DLL; the V1 path beside `h32`'s changes. The timings carry the night's power cap (62 to 77 W).

## Reproduce

```
sh swarm/r5/tools/build.sh narrow n4.dll -Xptxas -v
.venv/Scripts/python.exe swarm/r5/meas/tools/bench/ab.py --fps 0,120 40 swarm/r5/base/native/out/base.dll swarm/r5/narrow/native/out/n4.dll@NR_NARROW=<absolute path of the file>
.venv/Scripts/python.exe swarm/r5/meas/tools/quality/gate.py swarm/r5/narrow/native/out/n4.dll --base swarm/r5/base/native/out/base.dll --env NR_NARROW=<file>
```
The files: `head_bias.py inputs`, `measure`, `apply`, then `fp16_tensors.py`; each script's head has the call. They need round 4's fits in `swarm/r4/prune/work/` (`v96.narrow.pt`, `st_v96.pt`, `e16_48_16.pt`, `l_v96.pt`), which are
not in git: do not delete them. Logs: `native/out/{time1,time2,g_*,chk3,chk4,chk5,chk6,beside,bias,bias2}.txt`.

## What remains (estimates)

- A fit of the narrow ends on the merged weights, or on the checkpoint the user picks: the quality lead. Needs about 30 minutes of card for the crops (round 4's time).
- `v1`'s earlier end of the first band (`NR_FLOW_END`): worth trying with the narrow network, whose first kernels are shorter. Not measured.

## Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-26 | **narrow network in round 5's engine**, V1 FP8, development build | merged weights, `final.narrow` | A, native | 1920x1080 | 5.376, 5.376, 5.369 ms paced (base 6.090, 6.079, 6.089) | `ab.py --fps 0,120 40`, three runs; paired -0.718, -0.697, -0.725 ms paced. **Changes the network, off by default** | docs/reports/round5/narrow.md |
| 2026-12-26 | sum of the 62 nodes, `base.dll` / narrow | merged weights, `narrow_r5_96` | A, native | 1920x1080 | 6.028 / 5.152 ms (minimum), 6.338 / 5.318 (median) | `nodes.py 3` | the same |
| 2026-12-26 | the frame, as in the first row | merged weights, `final.narrow` | A, native | 1280x720 | n/a (paired) | -0.323, -0.326, -0.325 ms paced; -0.312, -0.325, -0.322 back to back | the same |
| 2026-12-26 | the same | the same | A, native | 2560x1440 | n/a (paired) | -1.317, -1.268, -1.249 ms paced; -1.539, -1.391, -1.381 back to back | the same |
| 2026-12-26 | narrow encoder in one kernel against two (`NR_NARROW_PAIR`) | the same | A, native | 1920x1080 | n/a (paired) | -0.034, -0.039 ms paced, two runs; same bits | the same |
| 2026-12-26 | `last` with 64 units against 96 | merged weights, `u64e.narrow` | A, native | 1920x1080 | n/a (paired) | -0.040, -0.112, -0.052 ms paced | the same |
| 2026-12-26 | full gate, `narrow_r5_96` against `base.dll` | merged weights | A, native | gate sets | n/a (quality) | WORSE on seq-003135 (bright bin) and synth, PASS on five; MSE x0.51, x0.77, x0.53, 720 x0.51, 1440 x0.43, 1366 x0.55, synth x1.28 | the same |

## Text for the documents

- `docs/TODO.md`: the item "port the narrow network" becomes "the user judges `examples_narrow/`; if kept, refit on the final checkpoint, then ship the file".
- DECISIONS §O20: the port exists, off without a file; measured gain and gate as above.
- NATIVE §N19: the four switches. ARCHITECTURE §A8: the five new headers and `tools/narrow/`.
