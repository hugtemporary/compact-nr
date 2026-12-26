# Round 4 report: the network's full-resolution ends in 16 channels (track `prune`)

2026-12-23. Sandbox `swarm/r4/prune/`. Base: `native/out/compact_nr.dll`. RTX 5060 Laptop GPU (SM 12.0, 26 SMs), driver 621.47,
DWConv model with `.qcal` and `.gcal`, V1 FP8, 1920x1080 unless stated, every GPU command under the lock. The card and the
processor were shared with six other tracks: only interleaved ("paired") differences count.

## Result

**`first`, encoder.0.0, encoder.0.1 and `last` run in a state of 16 channels instead of 32, with refitted weights: 1.15 to 1.36 ms less
per frame at 1080p (8.0 to 6.7 ms). The network is no longer the author's there, so the output changes. The full gate says WORSE, on the synthetic
pictures only: both in-game sequences and all four photo sets PASS with 0.34 to 0.66 of the base's error. The user decides whether
it ships** (`pictures/`, eight sheets: input, FP16, FP8 base, FP8 narrow, and a 3x crop of each).

| Frame at 1080p, `tools/bench/ab.py`, 60 rounds, interleaved | Paired difference to the base |
|---|---|
| **`final.dll` with `final.narrow`, three runs** | **-1.355, -1.153, -1.268 ms** (medians 6.76, 6.66, 6.65 against 8.08, 7.91, 7.98) |
| an earlier build with the same kernels and sizes, other weights (`p5.dll`, `c1.narrow`), three runs | -1.251, -1.247, -1.238 ms |
| the early three blocks alone (`NR_NARROW_LATE=0` does the same), two runs | -0.906, -0.870 ms |
| `last` with 64 hidden units instead of 96, one run | -1.428 ms (96 units in that run: -1.238) |

| Graph node (`swarm/r4/tools/nodes.py`, three alternating runs, minimum / median, ms) | Base | `final.dll` with `final.narrow` |
|---|---|---|
| `first` | 0.878 / 0.889 | **0.348 / 0.352** |
| encoder.0.0; encoder.0.1 + pool | 0.225 / 0.225; 0.256 / 0.259 | **0.079 / 0.087; 0.104 / 0.105** |
| encoder.1 pair with the down linear | 0.301 / 0.313 | 0.279 / 0.280 |
| decoder.0.0 + merge; decoder.0.1 | 0.244 / 0.245; 0.212 / 0.215 | 0.245 / 0.247; 0.198 / 0.199 |
| `last` | 0.757 / 0.765 | **0.416 / 0.435** |
| all 67 nodes | 6.894 / 7.013 | **5.670 / 5.787** |

| Full gate, `final.dll` with `final.narrow` | MSE narrow / base | Ratio | Signed, codes: narrow / base | Verdict |
|---|---|---|---|---|
| seq-004102 (60 frames, history) | 6.93e-5 / 1.49e-4 | 0.47 | -0.17 / +0.12 | PASS |
| seq-003135 (60 frames, history) | 5.02e-5 / 7.60e-5 | 0.66 | +0.08 / +0.06 | PASS |
| six | 6.71e-5 / 1.59e-4 | 0.42 | -0.11 / -1.15 | PASS |
| six-720, six-1440, six-1366 | 6.21e-5, 5.63e-5, 6.22e-5 | 0.43, 0.34, 0.43 | -0.09, -0.11, -0.12 / -1.23, -1.12, -1.13 | PASS |
| **synth** (ten altered or synthetic pictures) | 1.54e-4 / 1.25e-4 | **1.24** | -0.71 / -0.52 | **WORSE**: mean, worst frame (5.97e-4 / 3.35e-4), signed (0.04 code too much), lift in luma 128-255 (-1.44 / -0.11 codes) |

FP16 path identical to the base's in every set, two FP8 runs identical. Without the file the DLL is the base bit for bit:
quick gate, 54 of 54 frames, FP8 and FP16.

## 1. Why there is something to cut

- **Hidden units.** Backward elimination with a least-squares refit, on second moments collected with history, other controls and
  altered pictures (`moments.py`, `curve.py`, 48 samples). Loss of removing units, in units of the FP8 operand noise the block
  already has: `first` 96 of 128 units 0.14, 64 units 0.60, 48 units 1.1; `last` 96 units 1.7, 64 units 6.5. The decoder and the
  64 to 256 channel blocks are worse (1.7 to 9.5 at three quarters of their units): **no block outside the early three gives
  units away for free.**
- **The state itself.** The three early states have an effective rank of 12 to 16 of 32: projections of rank 16 of `first`,
  encoder.0.0 and encoder.0.1 lose 0.02 or less of that noise (`last` 0.23). Deeper, only encoder.1.0 has that slack (0.01 at half its
  rank); the others lose 1.2 to 4.7 there.
- So the three early blocks were refitted in a 16-channel state **in a basis of its own**: 48 hidden units instead of 128, 16 value
  channels instead of 32, the lift folded into `first`. 14 MMAs per 16 pixels instead of 40 (44 for `first`). The same for
  `last`, behind a decoder whose two half-resolution blocks stay in 32 channels and only write 16.

## 2. What changed

| File | Edit |
|---|---|
| `narrow16.cuh` (new) | `narrow16_e4<WARPS, HT, MODE>`: a block in 16 channels; 0 plain, 2 with the pooled output, 3 `first` (reads the feature field), 5 `last` with merge and head. Mode 4 (decoder.0.0 in 16 channels) compiles in the bench, not launched |
| `onepass32.cuh` | `onepass32_e4` gets `HT` (tiles of hidden units), `NARROW` (its skip is a 16-channel state) and `MODE` 4 (writes 16 channels); `Merge32::narrow`. Defaults give the base's kernel |
| `pair.cuh` | `window_pair_e4` input form 5: the down linear on the 16-channel state |
| `engine.cu` | `prepare_narrow` (reads the file), `narrow_first_words`, `narrow_last_words`, `narrow_constants`, `narrow_words`, `narrow_upload`, `narrow_tensor`, `launch_narrow`; `apply_params` (run-time parameters inside the narrow weights); `load_calibrated` and the one-pass packing (`hidden_units`, switch `NR_PRUNE`); `onepass32` and `pair_level` pick the new instantiations; the launch sequence at level 0, `first` and `last`; members |

Base files `onepass32.cuh` belongs to `edges`, `pair.cuh` to `mid`, the rest of `engine.cu` to nobody.

**Switches.** `NR_NARROW=<file>` runs the narrow blocks with that file. Without it `<weights>.narrow` is used if it exists, else the base's
path; `NR_NARROW=0`: the base's path. `NR_NARROW_LATE=0`: only the early blocks. `NR_NARROW_BAND=<rows>`: rows per CTA.
V1 only (SM 89 and newer); `NR_FP16=1` and the SM75 DLL never read the file.

**The weights file.** 33 kB: E4M3 codes in the kernels' order, scales, taps, gains, the readers' matrices (`last`'s and decoder.0.0's
skips, the down linear, the up linear of level 0). It depends on the checkpoint and on the shipped `.qcal`.

## 3. How the weights are made

`crops.py` (early) and `crops2.py` (late) collect 108 samples of the 69 calibration pairs: history, stills, altered pictures, other
controls, two crops of 512x320 each. `early.py` and `late.py` fit stage by stage by least squares on the student's own rounded operands;
hidden units by backward elimination, the 16-channel basis by reduced-rank regression in the metric of the state's readers. `narrow.py`
and `late_round.py` round to E4M3 (GPTQ against the operands' moments). No gate sequence and no gate picture is in the fit.

Three corrections were added to the first fit, all from the calibration pictures alone:

1. **Up linear (new this evening).** The FP8 middle of the network hands the decoder a state that is off by a part a linear map can
   predict. A 32 x 32 map fitted against the FP16 model, folded into the up linear's weights (no cost at run time), takes 22 % off that
   error and a third off its mean per picture, on folders the map has not seen (`upfit.py`: 0.370 to 0.287; 0.356 to 0.235).
2. **`last` is fitted to the model's own function on the narrow network's inputs**, not to the FP16 states: fitting to the states
   makes it repair errors it cannot see (`b1` against `b2` and `c1` below).
3. **The head's constant** (`epilogue.py`, no GPU): the head is solved once more on the finished, rounded network; its target is moved by
   the mean error of the calibration samples with history, one constant per colour (-0.60, -0.39, -0.33 codes). Letting the head also
   follow what a linear map predicts of the error (the "blend" of earlier fits) bought no error in cross-validation (6.1e-5 to
   6.2e-5 with any share) and pulled bright areas down on pictures whose bright areas the network lifts a lot.

`final.narrow` is the fit `v96` with step 3 applied (`v96e` below).

## 4. Quality

Full gate of every candidate of the evening (`work/g_*.txt`); "rules" are the gate's reasons for WORSE.

| Candidate | What it is | seq-004102, seq-003135: MSE ratio, signed | synth: ratio | Rules broken |
|---|---|---|---|---|
| `f64` | 64 units, blend 75 % | 0.47 -0.33, 0.56 -0.09 | 1.02 | 3: 004102 signed and bright (-1.00 / -0.21), synth bright (-1.12) |
| `d100` | 96 units, half the samples, blend 100 % | 0.52 -0.28, 0.64 -0.03 | 1.13 | 5: the same three, synth mean and worst |
| `v96` (1) | up linear corrected, blend 100 % | 0.49 +0.11, 0.74 +0.31 | 1.41 | 7: 004102 bright (-0.57), 003135 signed and mid, four on synth |
| `w96` (2) | the same, shrunk (ridge 0.1), altered pictures x3, blend 50 % | 0.50 +0.15, 0.64 +0.45 | 0.98 | 4: 004102 bright (-0.84), 003135 signed and mid, synth bright (-0.88) |
| `x96` (3) | shrunk, altered x2, constant instead of blend | 0.45 -0.34, 0.54 -0.03 | 0.94 | 5: 004102 signed, dark and bright (-0.82), synth signed and bright (-1.22) |
| **`v96e` (4)** | `v96`, constant instead of blend | 0.47 -0.17, 0.66 +0.08 | 1.24 | **4, all on synth** |

The brief allowed four more candidates; they are used up and none passes in full. `v96e` is delivered because it is the only one that
passes every set of real pictures. It was picked among these by the gate's own result, so its margins on seq-004102 (dark bin -1.09
codes where 1.12 is allowed, bright bin -0.45 where 0.51 is allowed) are not a guarantee for other footage.

**What is behind the luma-dependent bias.** Not the late blocks and not the output's clamp (`clip.py`: it moves a bin by 0.1 code at
most). The per-picture shift comes from upstream: on the calibration samples the model's own late blocks, run on the narrow network's
inputs, already have a spread of 0.65 code per picture and 1.4 codes in the bright bin (`why.py`, fit `f64`), and no weighting, penalty on the mean
error per luma bin, or blend in the head reduces it across folders (`headfit.py`: spread 1.24 to 1.28 with any of them).

**The base has more of it, not less.** Twelve pairs with history that no fit has seen (`unseen.py`, emulator; the six test pairs are also
the gate's "six"):

| | MSE | Mean per picture: average, rms (codes) | rms per luma bin 0-32 / 32-64 / 64-128 / 128-255 |
|---|---|---|---|
| shipped FP8 | 1.35e-4 | -1.06, 1.19 | 1.95 / 0.97 / 0.69 / 2.25 |
| `v96e` | 6.41e-5 | +0.25, 0.55 | 0.63 / 0.62 / 0.67 / 0.65 |

The gate compares with the base on each set, and the base happens to be nearly unbiased on seq-004102 (+0.12) and in the bright bin of
synth (-0.11). That explains the rule; it does not lift it.

**What a full PASS would need.** A smaller error in the FP8 middle (levels 1 to 4 and the global blocks), which is what is left: with exact
early blocks the FP8 network still has an MSE of 3.9e-5 on history pairs, against 5.6e-5 with the narrow early blocks. Or, for
the synthetic pictures alone, more pictures of that kind in the fit: shrinking the up correction and weighting altered pictures took synth
from 1.41 to 0.94 of the base, but moved the bias on seq-004102 out of its limit. Neither was pursued (no new lead).

## 5. Run-time parameters

`params_check.py`: `final.dll` with `nr_set_params`, three unseen pairs, second frame (with history), FP8 against FP16 at the same setting.

| setting | base FP8: MSE, signed | narrow: MSE, signed | ratio (each scene) | effect of the setting, mean codes: FP16, base, narrow |
|---|---|---|---|---|
| A shipped | 1.27e-04, -1.49 | 7.07e-05, +0.50 | 0.56 (0.32 0.66 0.87) | 0.00, 0.00, 0.00 |
| C tone 0.5 | 8.25e-05, -1.32 | 8.02e-05, -0.10 | 0.97 (0.41 1.42 1.23) | 2.01, 2.11, 2.38 |
| D less grain | 8.80e-05, -1.11 | 4.81e-05, +0.67 | 0.55 (0.39 0.49 0.94) | 1.47, 1.73, 1.66 |
| E balanced | 9.69e-05, -0.80 | 8.55e-05, +0.60 | 0.88 (1.33 0.81 0.75) | 5.90, 4.74, 5.24 |
| F soft | 6.76e-05, -0.52 | 1.22e-04, +0.60 | 1.80 (2.76 1.85 1.04) | 6.81, 5.43, 5.75 |
| H faithful | 3.60e-05, -0.32 | 1.14e-04, +0.25 | 3.17 (1.60 4.36 1.59) | 7.53, 6.09, 6.76 |
| tone 0 | 5.63e-05, -1.09 | 9.23e-05, -0.29 | 1.64 (0.90 2.28 1.82) | 4.05, 3.80, 4.48 |
| tone 2 | 2.57e-04, -0.93 | 4.82e-04, +1.06 | 1.88 (0.54 1.96 3.05) | 2.77, 3.45, 4.10 |
| style 0 | 1.13e-04, -1.66 | 5.93e-05, +0.47 | 0.53 (0.23 0.81 0.65) | 1.42, 1.63, 1.60 |
| style 1 | 1.30e-04, -1.70 | 6.08e-05, +0.33 | 0.47 (0.28 0.57 0.71) | 0.92, 1.31, 1.20 |
| style 6 | 1.06e-04, -0.77 | 1.11e-04, -0.09 | 1.05 (0.73 1.08 1.18) | 2.14, 2.69, 2.70 |
| structure 0 | 6.54e-05, -0.71 | 5.33e-05, +1.16 | 0.82 (0.44 1.04 1.09) | 2.45, 2.26, 2.51 |
| structure 2 | 9.12e-05, -1.87 | 5.52e-05, -1.06 | 0.61 (0.46 0.68 0.60) | 3.82, 3.55, 3.50 |
| mask off | 1.37e-04, -1.78 | 1.12e-04, -0.64 | 0.82 (0.36 1.07 1.07) | 1.95, 1.92, 2.41 |
| main 0.7 | 6.62e-05, -0.76 | 8.32e-05, +0.43 | 1.26 (1.22 1.22 1.45) | 4.62, 3.61, 4.09 |
| full_skip 1.3 | 1.41e-04, -0.82 | 1.51e-04, +0.63 | 1.07 (1.38 0.96 1.28) | 3.87, 2.90, 2.93 |
| extremes | 1.33e-02, -18.62 | 1.09e-02, -11.30 | 0.82 (1.13 0.61 0.91) | 27.38, 21.93, 22.91 |

Every parameter acts, by about as much as in FP16. In ten of the 17 settings the narrow network is closer to FP16 than the
base, in two it is level (style 6, full_skip 1.3: within 7 %); it is **further away with a low tone or a low main gain** (F, H, tone 0, main 0.7: 1.3 to 3.2 times the base's error) **and with
tone 2** (1.9 times, 4.8e-4). In absolute terms F and H are at 1.1e-4 to 1.2e-4, about where the base is at the shipped setting
(1.27e-4). The likely cause is the fit: it saw 18 samples with other controls and none with other merge gains, and with `main_gain` and
`full_skip` inside its weights a change rescales the operand its hidden units were fitted for. If the user picks preset F or H, refit at
that setting before shipping.

## 6. Tried and dropped

| Attempt | Result |
|---|---|
| Fewer hidden units in the six 32-channel one-pass blocks, same state (speed only, zeroed tails; `NR_QCAL`) | frame -0.15 to -0.21 ms with 96 of 128, -0.34 to -0.53 with 64, -0.44 to -0.74 with 32. The 16-channel state gives more for less error. The code stays (`hidden_units`; `NR_PRUNE=0`: off) |
| State of 8 channels | error x2.1 to x8.9 of the base |
| 16 or 80 hidden units in the early blocks | 16: x0.43 / 0.53 / 0.96 (history / still / synth) against x0.40 / 0.40 / 0.74 with 48; 80: no better than 48 |
| One E4M3 term for the state in the early expand | x0.46 / 0.49 / 1.03 |
| The two half-resolution decoder blocks in 16 channels too (`b1`, `b2`) | x0.54 to x0.62 on history, x1.20 to x1.24 on synth, x2.7 to x6.6 at tone 0. They stay in 32 channels |
| Launch shapes of `narrow16_e4` (bands of 36 to 144 rows, 2, 4 or 8 warps) | encoder.0.0 in the bench: 36 to 96 rows and 2 or 4 warps within 8 %, 144 rows +28 %, 8 warps +16 % |
| Penalty on the mean error of each (picture, luma bin), bright pixels weighted up, in the head's fit | no change of the spread across folders, up to 50 % more error |
| `last` with 64 hidden units | about 0.1 to 0.2 ms more (c1 against c2); with the same corrections the error on the calibration samples is x1.00 to x1.04 of 96 units' (`work/u64.narrow`, before the head's constant). Not gated in that form; the kernel is in the DLL |

## 7. For the merge

- **It overlaps with `edges` and `half`, so the gains do not add.** The narrow blocks replace `first`, `last`, encoder.0.0 and encoder.0.1:
  the fused encoder pair of `half` and the `first` and `last` of `edges` are then not launched. What stays of theirs: features, compose,
  and the fused decoder pair, which would have to read the 16-channel skip and write the 16-channel state (what `onepass32_e4` with
  `NARROW` and with `MODE` 4 does here) before it can be used. Until then the choice is one or the other for the decoder pair. **The gain
  on top of the merged tracks is not measured.** Estimate, not a
  measurement: the early three take 0.53 ms here (nodes) against 0.75 (`edges`, bench on a loaded card) + 0.36 (`half`, node); `last` and compose take
  0.61 here (nodes) against 0.75 in one kernel (`edges`, bench).
- **`flow`** does not know these kernels. `narrow16_e4` has no parameter for a first row yet: `band` starts at row 0 of the grid. It reads one
  row above and below in its source (modes 0, 5), writes [y0, y0 + band) (modes 0, 5) or that and half as many pooled rows (2, 3). The
  new instantiations of `onepass32_e4` reach as far as the base's; `window_pair_e4` input form 5 reads the same rows as form 4.
- **Registers**: at most 128 (`narrow16_e4` 71 to 127), smem 6.6 to 24 kB.
- **Files to ship**: `final.narrow` (33 kB) as `model_dwconv.fp16.narrow` next to the weights switches it on for everybody; to ship it as an
  option instead, keep another name and set `NR_NARROW`.
- `sm_75` and `sm_80` do not compile the kernels (`NR_HAS_E4`). The SM75-only DLL builds and gives the bits of
  `native/out/compact_nr_sm75.dll` (54 frames, `identical.py`). The four-image build passes too
  (816 s on the loaded machine) and gives the bits of `compact_nr.dll` when no file is named (54 frames). Neither was timed

## 8. Reproduce

```
sh swarm/r4/tools/build.sh prune final.dll                                              # engine
cd swarm/r4/prune; P=../../../.venv/Scripts/python.exe
$P crops.py work/crops.pt; $P early.py work/crops.pt work/e16_48_16.pt W=16 H=48 N=16; $P narrow.py work/crops.pt work/e16_48_16.pt work/a.narrow
$P crops2.py work/crops2.pt work/a.narrow.pt                                             # 30 min on the shared card
$P all.py v96 W=16 HL=96 NL=16 WL=16 target=self wide=1 blend=100 upfix=1
$P epilogue.py work/v96.narrow.pt work/st_v96.pt final.narrow 0
sh swarm/r4/prune/g.sh swarm/r4/prune/native/out/final.dll swarm/r4/prune/final.narrow     # full gate, from the root
sh swarm/r4/prune/time.sh t_final 60 swarm/r4/prune/final.narrow                                               # three timing runs
$P params_check.py native/out/final.dll final.narrow; $P pictures.py native/out/final.dll final.narrow
```

Sources: `native/` as built (`final.dll` = `p6.dll`, sha 669ef6025a68). `edit*.py` are the byte-preserving edits that made `engine.cu`. Kept for a
refit, to delete once decided: `work/crops.pt`, `work/crops2.pt`, `work/eval.pt` (2.6 GB in all).

## 9. Ledger rows

| 2026-12-23 | **narrow ends (round 4, `prune`)**: `first`, encoder.0.*, `last` in 16 channels, refitted (`NR_NARROW`); `ab.py`, three runs of 60 rounds, interleaved with `compact_nr.dll`, development build | DWConv, `.qcal`, `.gcal`, `final.narrow` | A, native | 1920x1080 | 6.76, 6.66, 6.65 ms (base 8.08, 7.91, 7.98) | paired -1.355, -1.153, -1.268 ms; an earlier build with the same kernels -1.251, -1.247, -1.238; early blocks alone -0.906, -0.870. Shared machine. **Changes the network; not shipped** | `swarm/r4/prune/REPORT.md` |
| 2026-12-23 | the same, full gate against `compact_nr.dll` | the same | A, native | gate sets | n/a (quality) | **WORSE on synth only** (MSE x1.24, bright -1.44 / -0.11 codes); seq-004102 x0.47, seq-003135 x0.66, six x0.42, 720 x0.43, 1440 x0.34, 1366 x0.43: PASS. Off: bit-identical | the same |
| 2026-12-23 | the same, `nr_set_params`, three unseen pairs, 17 settings, FP8 against FP16 | the same | A, native | 1920x1080 | n/a (quality) | ratio to the base's error 0.47 to 1.07 around the shipped setting; 1.80 (F), 3.17 (H), 1.88 (tone 2) | the same |
