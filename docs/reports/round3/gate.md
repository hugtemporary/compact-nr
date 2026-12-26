# Round 3, track `gate`: a quality gate on in-game sequences with history

Date: 2026-12-22. Machine A (RTX 5060 Laptop GPU, 8 GB, driver 621.47). Base: `native/out/compact_nr.dll` as it
stands (sha256 `4a361a3d61ef…`), weights `native/out/model_dwconv.fp16` with its `.qcal` and `.gcal`. No engine
source touched; nothing in `native/` (except the cache folder the brief names, `native/out/quality_cache/`),
`docs/` or `tools/replay/` changed.

## 1. Result

- **`tools/quality/gate.py <candidate.dll> [--quick]`** runs the candidate's FP8 path over the two in-game
  sequences with history (`seq-004102`, `seq-003135`, 60 frames each), the six real frames of the earlier rounds,
  and in full mode the ten synthetic images of round two and the six frames at 1280×720, 2560×1440 and 1366×768.
  It compares with cached references of the base (its FP16 output and its own FP8 output), checks that the
  candidate's FP16 output is bit-identical to the base's, and in full mode that two FP8 runs are bit-identical.
  Verdict `PASS` / `WORSE` / `FAIL` with the rule printed, exit code 0 / 1 / 2. Usage for the tracks:
  [`docs/quality-gate.md`](../GATE.md).
- **GPU time: 15 to 25 s quick, 45 to 55 s full**, under one hold of the shared lock per run (the spread is the
  machine's load); wall time about 50 s and 2 minutes when the lock is free (today it was often busy for 5 to 15
  minutes: the gate waits and says so). The first run with a new base adds about 30 s of GPU (references, 0.77 GB
  on disk; the whole cache is 1.1 GB now).
- **In use**: the `n32`, `midwin` and `intensity` tracks ran it on their candidates during the afternoon (their
  reports are in `native/out/quality_cache/runs/` and their `work/` folders).
- **Two runs of the same DLL are bit-identical**, frame for frame, in FP8 and in FP16, across processes and engines
  (the noise is seeded 1, 2, 3, … per engine). The base against itself is exactly 0 difference; the thresholds are
  set from how much the numbers move when the rounding or only the noise draw changes (§4).
- **The verdicts come out right** (full mode; mean MSE against the base's FP16 output, candidate over base):

  | Candidate | seq-004102 | seq-003135 | six | synth | 720p / 1440p / 1366×768 | Verdict |
  |---|---|---|---|---|---|---|
  | base against itself | 1.47e-4 (every frame identical) | 7.57e-5 | 1.60e-4 | 1.27e-4 | 1.46e-4 / 1.65e-4 / 1.39e-4 | **PASS** |
  | base, `NR_ONEPASS_SKIP8=0` (FP16 skip: more precise) | ×0.978 | ×0.984 | ×0.976 | ×0.968 | ×0.974 / ×0.979 / ×0.974 | **PASS** |
  | base, `NR_GLOBAL_FM=0` (other global kernels, same weights) | ×1.006 | ×1.007 | ×1.012 | ×1.003 | ×1.005 / ×1.005 / ×1.019 | **PASS** |
  | base, `NR_QCAL=0` | ×3.50 | ×2.33 | ×1.65 | ×1.66 | ×1.67 / ×1.69 / ×1.76 | **WORSE** |
  | base, `NR_QCAL=0` and no `.gcal` (quick) | ×5.23 | ×3.62 | ×2.10 | – | – | **WORSE** |
  | `compact_nr_before_round2.dll` | ×3.73 | ×2.76 | ×1.68 | ×1.91 | ×1.75 / ×1.75 / ×1.76 | **WORSE** |
  | base, `NR_GLOBAL_SKIP=1` (global blocks left out; quick) | ×39.6 | ×102 | ×20.0 | – | – | **FAIL** |
  | base, `NR_WINDOW_SKIP=1` (window blocks left out; quick) | ×313 | ×1459 | ×558 | – | – | **FAIL** |

  The FP16 check is bit-identical on every frame for all of them except the two skip switches (they act on the
  FP16 path too). `NR_PAIR=0` is bit-identical to the base (FP8 and FP16), as NATIVE §N11 says.
- **Intensity**: with the `intensity` track's DLL (its build of 18:11), `--intensity 1` is bit-identical to the
  base in FP8 and FP16; at 0.5 and 0 the FP16 output equals clamp(in + F × (base FP16 at 1 − in)) to 0.25 and 0.00
  code on average (none beyond the rounding bound); PASS.
- **Measured blind spots** (§5): a 16×16 block 20 codes off in every frame, or a 64×64 tile 16 codes off in one
  frame, passes; seams of 6 codes, larger blocks, speckle, darkening by a third of a code, dead pixels and error
  growing with history are caught.

## 2. The tool

```
tools/quality/gate.py           the gate (one file, 1170 lines; uses tools/replay/seqio.py and native/smoke.py
                                read-only)
docs/quality-gate.md                how the tracks use it
swarm/r3/gate/baseline.sh       the first baseline runs (first version of the tool; logs base_full, noqcal_*, r1_*)
swarm/r3/gate/batch2.sh, batch3.sh   references rebuilt, switches, broken states, intensity, spread (final version;
                                batch2 was stopped after its first two runs and continued as batch3)
swarm/r3/gate/spread.py         the noise-draw spread of §4 from reference folders built with --seed-offset
swarm/r3/gate/sensitivity.py    what the rule catches: artefacts painted into the base's output (§5), CPU only
swarm/r3/gate/rejudge.py        applies a version of the rule to stored reports
swarm/r3/gate/logs/             every run's printed output (the detail JSONs are in native/out/quality_cache/runs/)
```

Reproduce: `sh swarm/r3/gate/batch3.sh A` and `sh swarm/r3/gate/batch3.sh B` (two streams; spread runs write to
`swarm/r3/gate/cache-spread/`, 1.8 GB, deleted after `spread.py` was run on it), then
`python swarm/r3/gate/spread.py native/out/quality_cache/ref-<key> swarm/r3/gate/cache-spread/ref-<key1> ...` and
`python swarm/r3/gate/sensitivity.py [ref folder] [set]`.

How it works:

- **One process per DLL configuration** (the DLL reads its switches when it is loaded; inherited `NR_*` variables
  are dropped, `NR_ALLOW_NEWER_SM=1` is set, `--env` adds the candidate's). The DLL is loaded from a private copy.
  A worker prints `READY`, waits for `GO`, runs every set on the card, prints `GPU-DONE`, waits for `GO-CPU`, then
  computes its metrics (6 threads) and writes a JSON. The parent takes `tools/gpu.lock` (the `gpu.sh` directory
  lock, stolen after 15 minutes as `gpu.sh` does) when the first worker is ready, starts the workers' GPU steps back
  to back, releases the lock after the last `GPU-DONE` and only then lets the metrics run (computed during the next
  worker's GPU step, they had stretched a quick run's hold from 17 to 50 s on the loaded machine). A worker that
  dies releases nothing it holds; the parent does. A worker refuses a spec from another version of the file.
- **Sequences** are replayed as `tools/replay/replay.py` does with no options: the recorded `motion_scale` bits,
  `NR_MOTION` when a frame has vectors, `NR_RESET` on frame 0 (the engine has no entry for the game's history, so
  frame 0 is a still and the first five frames settle) and after a skipped present. **Single frames**: `six` uses one
  fresh engine per frame (seed 1, `NR_RESET`, Lanczos resize: exactly `tools/run_frame.py`, so the base reproduces
  the ledger's "8.7e-5 to 2.3e-4 on the six real frames": 8.71e-5 to 2.34e-4 here); the other single-frame sets
  use one engine with a reset on every frame (seeds 1, 2, …).
- **References** (`native/out/quality_cache/ref-<key>/`, key = SHA-256 of base DLL, weights, `.qcal`, `.gcal`,
  protocol): the base's FP16 output stored as its difference to the input, the base's FP8 output as its
  difference to FP16, one zlib stream per frame (0.77 GB for all sets; raw stacks would be 1.9 GB), the base's
  per-frame metrics and per-frame 64×64 tile maps. Built once, by whichever gate run needs them first (a second
  gate waits for it). The resized single-frame inputs are shared (`inputs-p1/`, 0.25 GB). A reference folder unused
  for 30 minutes is removed when the cache passes 2 GB; run reports older than the 60 newest are removed.
- **Quick mode** is a prefix (frames 0 to 23 of each sequence): the references are full runs, so the base's numbers
  on the same 24 frames are exact, not re-run.

Per frame (`frame_metrics`): MSE, mean signed and mean absolute difference and max against FP16; 64×64 tile MSE map;
lift (mean out − in) in total and per bin of input luma (0-32, 32-64, 64-128, 128-255); fine grain of input and
output (2×2 mixed difference of luma, `replay.py`'s measure); output flicker and input flicker (mean |x(t) −
x(t−1)|); error flicker (mean |e(t) − e(t−1)|, e = output − FP16); MSE and max against the base's FP8 output;
SHA-1 of the output; alpha preserved. Per set (`summarize`): means, worst frame, drift (mean MSE of the last 10
frames over the first 10), worst tile of the mean tile map, identical-frame counts.

## 3. Baseline numbers (full mode, protocol 2, the base's own FP8 against its FP16)

| Set | Frames | MSE mean / worst (frame) | Signed, codes | Drift | Error flicker | Grain FP8 / FP16 | Worst tile (mean) | Max px |
|---|---|---|---|---|---|---|---|---|
| seq-004102 | 60 | 1.47e-4 / 2.99e-4 (56) | +0.13 | 1.81 | 1.76 | 1.358 / 1.277 | 1.6e-3 | 49 |
| seq-003135 | 60 | 7.57e-5 / 8.43e-5 (35) | +0.05 | 1.00 | 1.52 | 1.194 / 1.134 | 4.0e-4 | 27 |
| six | 6 | 1.60e-4 / 2.34e-4 | −1.13 | – | – | 3.833 / 2.566 | 7.4e-4 | 36 |
| synth | 10 | 1.27e-4 / 3.57e-4 | −0.45 | – | – | 2.061 / 1.595 | 4.2e-4 | 40 |
| six-720 | 6 | 1.46e-4 / 2.04e-4 | −1.14 | – | – | 2.868 / 2.009 | 4.8e-4 | 33 |
| six-1440 | 6 | 1.65e-4 / 3.19e-4 | −1.10 | – | – | 5.092 / 3.232 | 9.9e-4 | 40 |
| six-1366 | 6 | 1.39e-4 / 1.91e-4 | −1.09 | – | – | 2.933 / 2.038 | 4.8e-4 | 32 |

Lift per input-luma bin 0-32 / 32-64 / 64-128 / 128-255, codes (FP16 → base FP8):

| Set | Share of pixels per bin | FP16 | Base FP8 |
|---|---|---|---|
| seq-004102 | 7 / 28 / 47 / 18 % | +1.8 / +5.9 / +7.1 / +6.4 | +1.0 / +6.1 / +7.4 / +6.3 |
| seq-003135 | 6 / 19 / 48 / 27 % | +4.3 / +8.7 / +7.3 / +0.2 | +3.6 / +8.2 / +7.4 / +0.7 |
| six | 67 / 16 / 11 / 7 % | +9.3 / +10.3 / +10.2 / +0.5 | +7.7 / +9.6 / +10.3 / +1.9 |
| synth | 34 / 7 / 24 / 35 % | +10.9 / +12.0 / +11.1 / +6.6 | +9.9 / +11.9 / +10.5 / +6.7 |

- The drift of 1.81 on seq-004102 is the content: the FP8-to-FP16 distance rises from 1.4e-4 to 2.7e-4 over frames
  40 to 59 with the picture (the replay of the same sequence in the ledger: 8.0e-5 to 3.0e-4, "highest on the last
  frames"; FP16 = PyTorch there). It is the base's number; the rule compares a candidate's drift with it.
- The sequences are mid-tone pictures (7 % of the pixels below luma 32), the six frames are dark ones (67 %):
  together they cover the luma range; the darkening of FP8 (−0.7 to −1.7 codes below luma 32) shows on the six.
- The output flicker on the sequences (16.3 codes FP8, 15.8 FP16) is the input's (15.6 and 16.6 codes from frame to
  frame: the title stalls while the capture writes): it says nothing about shimmer. The error flicker does.

## 4. Determinism, spread and the thresholds

**Bit-identical runs.** Three engines created one after the other in one process, and a second process, gave the
same SHA-1 per frame (a scratch script, 1080p, FP8 and FP16, three frames each); every full run of the base against
itself reads all 154 frames identical to the cached base FP8 output, identical FP16, and the repeat run identical
(logs `v2_base_full`, `final_base_full`). The noise seed is 1, 2, 3, … per engine, so the same inputs give the same
output. **There is no run-to-run spread to
set thresholds from**; what matters is how much the numbers move when a change computes the same thing with
another rounding, which is what a track's candidate does. Measured two ways:

1. **Switches of the base that compute the same network with another rounding** (full mode; the candidate's mean
   MSE against FP16 over the base's, then its worst frame over the base's; distance to the base's FP8 output;
   largest local gain over the base at the same place, 64×64 tile / row or column):

   | Switch | seq-004102 | seq-003135 | six | synth | six-720 | six-1440 | six-1366 | vs base FP8 | Tile / line gain |
   |---|---|---|---|---|---|---|---|---|---|
   | `NR_GLOBAL_FM=0` (staged global kernels, same weights) | ×1.006, ×0.96 | ×1.007, ×1.04 | ×1.012, ×1.01 | ×1.003, ×0.99 | ×1.005, ×0.99 | ×1.005, ×1.00 | ×1.019, ×1.02 | MSE 1.1e-5 to 2.0e-5, max 15 codes | 4.5e-5 / 2.6e-5 |
   | `NR_ONEPASS_SKIP8=0` (FP16 skip instead of E4M3) | ×0.978, ×0.96 | ×0.984, ×1.075 | ×0.976, ×0.98 | ×0.968, ×0.95 | ×0.974, ×0.99 | ×0.979, ×0.99 | ×0.974, ×0.99 | 6.4e-6 to 1.7e-5, max 17 | 2.4e-5 / 7.3e-6 |
   | `NR_ONEPASS_ORDER=0` | same numbers as `NR_ONEPASS_SKIP8=0`, to the last digit (it appears to turn the E4M3 skip off too; not looked into) | | | | | | | | |
   | `NR_PAIR=0` (folds off) | bit-identical to the base | | | | | | | 0 | 0 |

   A rounding that is better on average (`SKIP8=0`) still makes one worst frame 7.5 % worse; the per-set means
   move by 0.3 to 2.5 %, the local gains stay below 5e-5.

2. **Only the noise draw changes** (references rebuilt with the engine's seed advanced by 1 and by 2, `--seed-offset`,
   base FP8 against base FP16 of the same draw; largest change over the two draws against offset 0;
   `logs/spread_0_1_2.txt`):

   | Set | Mean MSE | Worst frame | Worst tile | Signed | Error flicker | Drift | Bins | Tile / line gain |
   |---|---|---|---|---|---|---|---|---|
   | seq-004102 (60) | 0.6 % | 5.3 % | 0.7 % | 0.019 | 0.2 % | 0.8 % | ≤ 0.06 | 5.1e-5 / 3.0e-5 |
   | seq-003135 (60) | 0.9 % | 6.4 % | 4.1 % | 0.005 | 0.1 % | 1.4 % | ≤ 0.02 | 3.1e-5 / 1.6e-5 |
   | quick prefixes (24) | 1.1 % | 7.7 % | 7.1 % | 0.020 | 0.6 % | 3.2 % | ≤ 0.16 | 4.2e-5 / – |
   | six | 2.5 % | 3.5 % | 7.2 % | 0.023 | – | – | ≤ 0.12 | 9.4e-5 / 3.0e-5 |
   | synth | 2.3 % | 5.0 % | 5.2 % | 0.001 | – | – | ≤ 0.10 | 6.6e-5 / 2.8e-5 |
   | six-720 | 4.0 % | 10.5 % | 12.8 % | 0.060 | – | – | ≤ 0.61 | 1.3e-4 / 5.4e-5 |
   | six-1440 | 0.5 % | 2.9 % | 22.9 % | 0.038 | – | – | ≤ 0.09 | 2.3e-4 / 3.3e-5 |
   | six-1366 | 10.8 % | 13.1 % | 5.3 % | 0.041 | – | – | ≤ 0.28 | 1.7e-4 / 9.4e-5 |

   This is a larger disturbance than a change of rounding (a new noise image enters every frame, where a candidate
   is compared with the base on the same noise), so it bounds what an equivalent candidate can move: the gate's
   comparison is paired, and the switches above move the numbers about half as much.

**The thresholds** (in `tools/quality/gate.py`, `WORSE_RULES`; sequences, single-frame sets in brackets), each
against the largest movement measured above without a quality change:

| Rule | Tolerance | Largest movement, sequences (singles) | Margin |
|---|---|---|---|
| mean MSE | ×1.03 (×1.06) | 1.1 % noise draw, 0.7 % / −2.2 % switches (10.8 % noise on six-1366, 2.5 % switches) | 3 to 4 (1 to 2.5) |
| worst frame | ×1.15 (×1.20) | 7.7 % (13.1 %) | 2 (1.5) |
| mean signed | +0.15 code | 0.020 (0.060) | 7 (2.5) |
| lift per luma bin | +0.3 (+0.6) code, bins with ≥ 1 % (10 %) of the pixels | 0.16 (0.26; up to 0.61 on the 7 % bright bin of the dark frames, hence the 10 %) | 2 (2.3) |
| grain ratio | 1 % (2 %) of FP16's | 0.2 % (0.9 %) | 5 (2) |
| error flicker | ×1.05 | 0.6 % | 8 |
| worst tile | ×1.25 (×1.5) | 7.1 % (22.9 %) | 3.5 (2) |
| drift | +0.15 | 0.035 | 4 |
| local gain, 64×64 tile | 5e-4 (1e-3) | 5.1e-5 (2.3e-4) | 10 (4) |
| local gain, row or column | 1e-4 (2.5e-4) | 3.0e-5 (9.4e-5) | 3 (2.5) |

Every one of them catches the known-worse states by a wide margin: `NR_QCAL=0` and the DLL of before round 2 are
×1.65 to ×3.7 on the mean, with tile gains of 2.9e-4 to 5.6e-3 and line gains of 1.7e-4 to 3.8e-3.

The single-frame sets are noisy because they hold 6 to 10 frames: six-1366 moved by 10.8 % on its mean with nothing
but the noise draw. They are kept per set (a resolution-specific defect shows on one of them), with the wider
tolerances; a borderline WORSE on one single-frame set alone deserves a look at its numbers, not a reflex.

Candidates of the other tracks seen by the gate on this day (their DLLs, their switches; quick mode), for scale:
`n32` `s2.dll` ×1.03 / ×1.02 / ×1.02 (seq-004102 / seq-003135 / six), 1.7e-5 to 2.2e-5 from the base's FP8;
`midwin` with one-term down and up linears (its own `.qcal`) ×1.01 / ×1.075 / ×1.02, WORSE on seq-003135 (a real
cost of 7.5 % on the canal, 2.5 times what any equivalent change moved).

**Broken states** (quick mode): `NR_GLOBAL_SKIP=1` (global blocks left out, a diagnostic switch whose output is
invalid) FAIL by frame MSE (worst 5.3e-3 / 8.3e-3 / 4.0e-3 against the 2e-3 bound; means 4.6e-3 / 7.7e-3 /
3.2e-3) and mean signed (frames down to −16.6 codes), and by the FP16 check (the switch acts there too); its worst
tile (4.0e-2) and worst pixel (113 codes) stay under their bounds. `NR_WINDOW_SKIP=1` FAIL on everything: MSE
3.7e-2 to 1.1e-1, pixels off by 255. The global-skip output is below QUANTIZATION §Q5's "MSE around 0.01".

## 5. What the gate does not cover

**Measured: what the rule catches** (`swarm/r3/gate/sensitivity.py`, CPU only: artefacts painted into the base's
own FP8 output of seq-004102, 60 frames, judged as a candidate; `logs/sensitivity_seq-004102.txt`):

| Artefact | Mean MSE | Local gain tile / line | Verdict, by which rule |
|---|---|---|---|
| none | ×1.000 | 0 / 0 | PASS |
| 16×16 block +20 codes, same place, every frame | ×1.005 | 2.9e-4 / 9.7e-5 | **PASS (missed)** |
| 16×16 block +40 codes, same place, every frame | ×1.021 | 1.2e-3 / 3.8e-4 | WORSE (tile, line) |
| 64×64 tile of noise in one frame | ×1.025 | 1.9e-3 / 1.3e-4 | FAIL (tile 1.1e-1, pixel 197) |
| 64×64 tile +16 codes in one frame | ×1.001 | 4e-5 / 3e-6 | **PASS (missed)** |
| whole picture −0.3 code | ×1.023 | 4e-5 / 3e-5 | WORSE (lift 128-255, error flicker) |
| whole picture −1 code | ×1.077 | 1.4e-4 / 1.0e-4 | WORSE (MSE, signed, lift) |
| one row in 72 +6 codes (a band seam) | ×1.056 | 2e-5 / 7.7e-4 | WORSE (MSE, line) |
| one column in 128 +6 codes (a tile seam) | ×1.031 | 2e-5 / 8.6e-4 | WORSE (line; the mean MSE alone passed it) |
| speckle, 10 % of pixels ±3 codes, new every frame | ×1.094 | 1.5e-5 / 1.5e-5 | WORSE (MSE, grain, error flicker) |
| speckle, 2 % of pixels ±6 codes | ×1.075 | 1.2e-5 / 1.3e-5 | WORSE (MSE, grain, error flicker) |
| 10 black pixels per frame | ×1.005 | 8e-6 / 2e-5 | FAIL (a pixel off by 244) |
| 2×2 blur of the output | ×4.24 | 2.7e-3 / 4.3e-2 | FAIL (pixel 150), WORSE on everything |
| error growing over the sequence (noise 0 → 4 codes) | ×1.55 | 8e-5 / 8e-5 | FAIL (drift 3.18 against 1.81) |

So: a defect in **one frame** that is not extreme (a tile 16 codes off) and a **small persistent block** (16×16,
20 codes) pass. The row/column and tile comparisons with the base at the same place were added to the rule after
the first version of this table, in which the column seam and the 40-code block also passed. On the six frames
(`logs/sensitivity_six.txt`, single-frame tolerances) the same artefacts give the same verdicts (the one-frame
artefacts do not apply), except that the −0.3-code darkening is caught by the mean MSE and signed rules there.

**Not in the gate at all:**

- **Other content.** Two captures from one title, both daylight water scenes (swimming near the house, the canal
  with reflections): mid-tones, 7 % of the pixels below luma 32. No night, indoor, foliage in motion, fast camera,
  fire or particles, HUD. The six frames (dark: 67 % below luma 32), the ten synthetic images and the three other
  resolutions are single frames without history, and the six come from the source the `.qcal` was calibrated on
  (held-out frames, same game capture); only the two sequences are outside the calibration source.
- **Other resolutions with history.** Sequences only at 1920×1080. Single frames at 1280×720, 2560×1440 and
  1366×768 (the engine's other padding step). Not 3840×2160, not 16:10 (1920×1200, the user's window), not sizes
  below the engine's 320-pixel padding floor.
- **History beyond what the captures have.** 60 frames; the engine paths start from a still (the game's frame 0
  already had history); no reset or skipped present in the middle; no wrong, zero or missing vectors (that is
  `tools/replay/replay.py --motion ...`); no frame generation; no host path (D3D12 interop, the adapter's copies).
- **Large noise seeds.** The gate's seeds are 1, 2, 3, …; in game they are in the thousands (`given` 1115 and 2168 in
  the captures). A change of the noise generator is still caught (the FP16 check fails, the FP8 output moves), but a
  defect that only shows at large seeds is not.
- **Other GPU images.** Only the SM120 image of the four-image DLL runs on this card: its FP8 path and its FP16 path.
  The `sm_75`, `sm_80` and `sm_89` images of a candidate are not exercised (the SM75-only DLL can be run with
  `NR_ALLOW_NEWER_SM=1`, but its FP16 output is not the SM120 image's, see §6).
- **The FP16 path's own quality.** The FP16 check only says "unchanged"; FP16 against PyTorch is
  `tools/replay/replay.py`'s job (5e-7 on both captures today).
- **The eye.** QUANTIZATION §Q5 asks for example frames: the gate saves a crop of the worst place of each set (input,
  FP16, base FP8, candidate) beside its JSON, but nobody looks at them unless asked.
- **Speed.** Not measured; `tools/bench/ab.py` remains the tool.

## 6. Limits and what is unverified

- **The tolerances rest on two switches and two noise draws.** `NR_PAIR=0` gave identical output and
  `NR_ONEPASS_ORDER=0` gave exactly the numbers of `NR_ONEPASS_SKIP8=0` (it seems to turn the E4M3 skip off as well;
  not looked into), so only two independent "same network, other rounding" points exist. A track whose change is
  equivalent but disturbs more (another accumulation order everywhere, say) may land near ×1.03 on a sequence; the
  `n32` track's `s2.dll` read ×1.03 / ×1.02 / ×1.02 in quick mode. If that happens repeatedly, the mean-MSE
  tolerance should be revisited with more such points before reading WORSE as a quality loss.
- **The worst-frame rule is the weakest statistic** (one frame): margins 2 and 1.5 over what the noise draw alone
  did. It cannot cause a FAIL, only a WORSE.
- **Intensity ≠ 1 is not judged relatively** (no base exists there); it is checked for its meaning (the six frames,
  no history) and for breakage only. The `intensity` track's DLL was the only one run with the flag; a DLL without
  the field was not run with it (by the engine's code, `nr_enqueue` rejects unknown flags, which the gate reports as
  FAIL, "the candidate did not run"; not exercised).
- **The SM75-only DLL** (`compact_nr_sm75.dll`, `NR_ALLOW_NEWER_SM=1`) runs FP16 MMA shapes of its own: its output
  is 2.8e-7 to 3.4e-7 from the SM120 FP16 output, so the FP16 check says FAIL by construction. The gate is for
  candidates of the SM120 image; it says nothing about the `sm_75`, `sm_80`, `sm_89` images.
- **The DLL of before the first round** (`compact_nr_before_swarm.dll`) FAILs on the FP16 check (its FP16 path
  differs from today's by up to a code, as the ledger says); its FP8 output is ×3.4 / ×3.6 / ×1.5 from the base.
- **The engine paths start every sequence from a still** while the game's frame 0 already had history; the first
  five frames settle. Both the base and the candidate run that way, so the comparison holds; the numbers of the first
  frames are not the game's.
- **Concurrent use**: a gate that finds `tools/quality/gate.py` replaced under it by an incompatible version stops
  with a message (the incompatible versions of today were installed while no gate process ran). Two gates that need
  the same new references: one builds, the other waits. A reference folder is removed only when unused for 30
  minutes. The tracks `n32`, `midwin` and `intensity` used the gate while it was being refined; their early reports
  carry the first rule (re-judged with the final one in `rejudge.py`: no verdict of theirs changed except the
  intensity runs at F ≠ 1, now PASS instead of WORSE).
- **Machine load**: the GPU steps took 15 to 50 s of lock time depending on what else ran; the lock waits were 0 to
  15 minutes. GPU times above are wall times inside the lock, not kernel times.
- Not run: a candidate with a deliberate local defect built into the engine (the sensitivity test paints artefacts
  into stored outputs instead); 3840×2160; a sequence with a reset or a skipped present in the middle.

## 7. Ledger rows, ready to paste

For `docs/measurements/README.md` (quality rows: the "Median" column holds no timing).

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | native, V1 FP8 (default, `.qcal` + `.gcal`), base `compact_nr.dll` (sha256 `4a361a3d…`), **quality gate** `tools/quality/gate.py` full mode: with history over the two in-game captures, single frames otherwise | DWConv | A, native | 1920×1080 (sequences, six frames, ten synthetic images), 1280×720, 2560×1440, 1366×768 (six frames each) | n/a (quality) | MSE against the base's FP16 output, mean / worst frame: seq-004102 1.47e-4 / 2.99e-4 (60 frames, drift last/first 10 frames 1.81: content), seq-003135 7.57e-5 / 8.43e-5, six 1.60e-4 / 2.34e-4, synth 1.27e-4 / 3.57e-4, 720p 1.46e-4, 1440p 1.65e-4, 1366×768 1.39e-4; mean signed +0.13, +0.05, −1.13, −0.45, −1.14, −1.10, −1.09 codes; error flicker 1.76 and 1.52 codes; fine-grain ratio FP8 / FP16 1.358 / 1.277 and 1.194 / 1.134. Two runs bit-identical, frame for frame | [docs/reports/round3/gate.md](../../docs/reports/round3/gate.md) |
| 2026-12-22 | same gate, base with `NR_QCAL=0` | DWConv | A, native | as above | n/a (quality) | Mean MSE over the base's: ×3.50 (5.15e-4, worst 6.88e-4) seq-004102, ×2.33 seq-003135, ×1.65 six, ×1.66 synth, ×1.67 720p, ×1.69 1440p, ×1.76 1366×768; mean signed −2.18 on the six (base −1.13); largest local gain over the base 4.5e-3 (64×64 tile), 3.1e-3 (row); verdict WORSE. FP16 output bit-identical. With `NR_QCAL=0` and no `.gcal` (quick): ×5.23, ×3.62, ×2.10, −6.1 codes in the darkest bin of seq-004102 | same |
| 2026-12-22 | same gate, `compact_nr_before_round2.dll` | DWConv | A, native | as above | n/a (quality) | ×3.73 (5.49e-4, worst 7.42e-4), ×2.76, ×1.68, ×1.91, ×1.75, ×1.75, ×1.76; local gain 5.6e-3 / 3.8e-3; verdict WORSE. FP16 output bit-identical to the current base's. `compact_nr_before_swarm.dll` (quick): ×3.4, ×3.6, ×1.5, FP16 output not identical (FAIL by that rule) | same |
| 2026-12-22 | same gate, base with `NR_GLOBAL_FM=0` (staged global kernels, same weights) / `NR_ONEPASS_SKIP8=0` (FP16 skip) | DWConv | A, native | as above | n/a (quality) | Mean MSE over the base's per set ×1.003 to ×1.019 / ×0.968 to ×0.984; worst frame ×0.96 to ×1.04 / ×0.95 to ×1.075; 1.1e-5 to 2.0e-5 / 6.4e-6 to 1.7e-5 from the base's FP8 output; largest local gain 4.5e-5 and 2.6e-5 / 2.4e-5 and 7.3e-6; PASS. `NR_PAIR=0` bit-identical to the base; `NR_ONEPASS_ORDER=0` gives the numbers of `NR_ONEPASS_SKIP8=0` exactly | same |
| 2026-12-22 | same gate, base FP8 against base FP16 with the engine's noise seed advanced by 1 and by 2 (`--seed-offset`), largest change against seed offset 0 | DWConv | A, native | as above | n/a (quality) | Sequences (60 frames): mean MSE 0.6 % and 0.9 %, worst frame 5.3 % and 6.4 %, signed ≤ 0.02 code, error flicker ≤ 0.2 %, local gain ≤ 5.1e-5 (tile) and 3.0e-5 (row/column); 24-frame prefixes: mean 1.1 %, worst 7.7 %; single-frame sets (6 to 10 frames): mean 0.5 % to 10.8 % (1366×768), worst frame up to 13.1 %, worst tile up to 22.9 %, local gain up to 2.3e-4 / 9.4e-5 | same |
| 2026-12-22 | same gate, diagnostic switches `NR_GLOBAL_SKIP=1` / `NR_WINDOW_SKIP=1` (blocks left out, output invalid), quick mode | DWConv | A, native | 1920×1080 | n/a (quality) | MSE 3.2e-3 to 7.7e-3 / 3.7e-2 to 1.1e-1 against FP16, mean −11 to −15 / −19 to −47 codes; FAIL. Global blocks left out is below the "MSE around 0.01" of QUANTIZATION §Q5 | same |
| 2026-12-22 | same gate, `intensity` track's DLL (`swarm/r3/intensity/native/out/compact_nr.dll`, build of 18:11) with `NR_INTENSITY` and `NrFrame.intensity`, quick mode | DWConv | A, native | 1920×1080 | n/a (quality) | Intensity 1.0 (and without the flag): bit-identical to the base, FP8 and FP16. FP16 at 0.5 / 0 against clamp(in + F × (base FP16 at 1 − in)) on the six frames: 0.25 / 0.00 code mean absolute, no pixel beyond F/2 + 1.5 codes. FP8 against its own FP16 at 0.5: MSE 2.0e-5 to 4.2e-5 (×0.23 to ×0.26 of the base at 1.0) | same |
| 2026-12-22 | the gate's rule on artefacts painted into the base's FP8 output (`swarm/r3/gate/sensitivity.py`, CPU), seq-004102, 60 frames | – | CPU | 1920×1080 | n/a | Caught: seams of 6 codes on one row in 72 or one column in 128 (row/column gain 7.7e-4, 8.6e-4), a 16×16 block 40 codes off in every frame (tile gain 1.2e-3), −0.3 code over the picture, speckle on 2 % of pixels ±6 codes, 10 black pixels a frame, error growing over the sequence, a 64×64 tile of noise in one frame. Missed: a 16×16 block 20 codes off in every frame (gain 2.9e-4 / 9.7e-5), a 64×64 tile 16 codes off in one frame | same |

## 8. Proposed text for QUANTIZATION §Q5

Identifiers are never renumbered (CONVENTIONS): §Q5 keeps its place, its first bullet is marked replaced, and the
test goes into a new §Q8. Ready to paste:

> ## Q5. Acceptance criteria
>
> - ~~Output MSE against the FP16 model around **0.01** is acceptable.~~ Replaced by §Q8 (2026-12-22): 0.01 is
>   loose enough to pass the network with its global blocks left out (`NR_GLOBAL_SKIP=1`: MSE 4.6e-3 on the
>   in-game sequence, 16 codes darker), and thirteen times the worst frame of any state accepted so far (7.4e-4).
> - Always produce example frames (FP16 output next to quantized output) and give them to the user, so the result
>   can be checked by eye. A number alone is not a sign-off.
> - Check several frames, not one, to confirm nothing is broken: no NaNs, no blocks, no colour shift.
>
> ## Q8. The acceptance test: `tools/quality/gate.py` (2026-12-22)
>
> A change of the V1 path is measured with `python tools/quality/gate.py <dll>` against the current base DLL
> (`docs/quality-gate.md` for usage). It runs the FP8 path with history over two sequences captured in game (60 frames
> each, the title's vectors), six held-out real frames, ten synthetic images and three other resolutions, and
> compares with the base's FP16 output (= PyTorch to MSE 5e-7) and with the base's own FP8 output.
>
> - **PASS** (no worse than the base, beyond what a different rounding or noise draw moves by itself; tolerances for
>   the sequences, for the single-frame sets in brackets): on every set, mean MSE against FP16 within 3 % (6 %) of
>   the base's and the worst frame within 15 % (20 %); mean signed difference within 0.15 code of the base's and
>   each luma bin's lift within 0.3 (0.6) code; fine grain within 1 % (2 %); error flicker within 5 %; drift over the
>   sequence within 0.15; worst 64×64 tile within 25 % (50 %); no tile above the base's at the same place by more
>   than 5e-4 (1e-3) and no row or column by more than 1e-4 (2.5e-4) (blocks, seams); FP16 output bit-identical to
>   the base's; two runs bit-identical.
> - **WORSE**: one of these is exceeded. Not a refusal: a change that is faster and WORSE is reported with both
>   numbers (speed and quality) and decided by the user.
> - **FAIL** (never accepted): the DLL does not run; the FP16 output changed; or on a frame an MSE above 2e-3, a mean
>   signed difference beyond 5 codes, a pixel off by more than 128 codes, a 64×64 tile above 5e-2, or an error that
>   grows over a sequence (drift above 2 and 0.5 above the base's). These are 1.4 to 2.8 times beyond the worst frame
>   of any state accepted so far (the base, `NR_QCAL=0`, the DLL of before round two: frame MSE 7.4e-4, tile 1.8e-2,
>   mean signed −3.6 codes, a pixel off by 55).
> - Level of the base on 2026-12-22 (`compact_nr.dll`, `.qcal` + `.gcal`): MSE against FP16 7.6e-5 to 1.65e-4 per set,
>   worst frame 3.6e-4, mean signed −1.14 to +0.13 codes.
> - The bullets of §Q5 on example frames still apply: the gate saves a crop of the worst place of each set, and a
>   change of rounding is not signed off without the user looking at frames.
> - What the test does not cover (other content, other resolutions with history, frame generation, other GPU
>   images): `docs/reports/round3/gate.md` §5.
