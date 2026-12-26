# Quality gate for round 3 (`tools/quality/gate.py`)

Since 2026-12-25 the default weights, `native/out/model_dwconv.fp16`, are the merged weights the product ships
(DECISIONS §D51): the FP16 reference is the FP16 path on those weights, and numbers of before that day had the exact
model as their reference.

One command that says whether a candidate DLL is as good as the base: its FP8 path over the two in-game sequences
**with history** and over the six real frames of the earlier rounds (plus, in full mode, ten synthetic images and
three other resolutions), against cached references of the base (`native/out/compact_nr.dll`): the base's FP16
output (= PyTorch to MSE 5e-7) and the base's own FP8 output. Owner: the `gate` track
(`docs/reports/round3/gate.md` has the measurements behind the rule).

## Command

From the repository root (Git Bash or PowerShell), **not** under `sh tools/gpu.sh`: the gate takes
`tools/gpu.lock` itself, once per run (the GPU steps of the candidate's FP8 run, FP16 check and repeat run go back
to back under one hold), and computes its metrics after releasing it. Wrapped in `gpu.sh` it would wait for its own
caller's lock.

```sh
.venv/Scripts/python.exe tools/quality/gate.py <candidate>.dll --quick   # while iterating
.venv/Scripts/python.exe tools/quality/gate.py <candidate>.dll           # before reporting
# options
--env NR_ONEPASS_SKIP8=0,NR_QCAL=path   # engine switches for the candidate (inherited NR_* variables are dropped)
--base other.dll --weights other.fp16    # another base (references are cached per base, weights, .qcal, .gcal)
--candidate-weights other.fp16           # the candidate runs other weights (a checkpoint trained for FP8); it is still
                                         #   judged against the base's FP16 output; the FP16 check is left out
--intensity 0.5                          # NR_INTENSITY flag + NrFrame.intensity (see below)
--sets seq-004102,six                    # a subset (quick: seq-004102, seq-003135, six; full adds synth, six-720,
                                         #   six-1440, six-1366)
--json file.json                         # detail file (default native/out/quality_cache/runs/<time>-<key>-<dll>.json)
```

The DLL is loaded from a private copy, so you can rebuild yours while the gate runs. If `tools/quality/gate.py` is
replaced while your gate runs, the gate stops with "replaced while this gate was running: run it again".

## What it runs and how long it takes

| Mode | Sets | GPU (one hold of the lock) | Wall time, lock free |
|---|---|---|---|
| `--quick` | first 24 frames of each sequence (consecutive, history on), the six frames; FP16 check | 15 to 25 s | about 50 s |
| full | 60 frames of each sequence, six frames, ten synthetic images, the six at 1280×720, 2560×1440, 1366×768; FP16 check; a second FP8 run | 45 to 55 s | about 2 min |
| first run with a new base | the references of every set, once (base FP16 and FP8; two more holds of the lock) | +30 s | +2 min |

The lock is shared by seven tracks; today a run often waited 5 to 15 minutes for it (it says so every 30 s).

- **seq-004102** (swimming near the house, DLSS balanced, clear water) and **seq-003135** (canal with building
  reflections, DLSS quality, the user's own settings): 1920×1080, the title's vectors. Frame 0 is a still (reset),
  every later frame warps the previous output, as `tools/replay/replay.py` does.
- **six**: `pair_000000001950/pair_<n>/curr.jpg` of the earlier rounds, Lanczos to 1920×1080, one fresh engine per
  frame (seed 1, no history): exactly `tools/run_frame.py` + `cmp.py`; the base reads 8.71e-5 to 2.34e-4, the
  ledger's "8.7e-5 to 2.3e-4".
- **synth**: the ten images of `native/out/quality_sets/ood/` (negative, gamma, noise, colour bars, blocks, …).
  **six-720 / six-1440 / six-1366**: the six frames at other sizes (1366×768: a width that is not a multiple of 8
  and the engine's other padding step).
- **FP16 check**: the candidate with `NR_FP16=1` must give bit-identical output to the base's FP16 path.
  Round v2 changed the FP16 path by design (NATIVE §N13): against a base older than that round (for instance
  `native/out/compact_nr_before_v2.dll`) this check fails on every frame unless the candidate runs with
  `--env NR_V2=0`, which restores the FP16 path of before bit for bit. The FP8 columns are judged the same either way.
- **Repeat** (full mode): a second FP8 run must be bit-identical to the first. Runs of the same DLL are
  bit-identical (the noise is seeded 1, 2, 3, … per engine), so the base against itself is exactly 0.

## Reading the output

```
  set          n  MSE mean c / b      worst c / b (frame)       signed c/b    drift c/b   errflick c/b  grain c/b/16      tile c/b           vs base FP8           verdict
  seq-004102  60  1.47e-04 / 1.47e-04  2.99e-04 / 2.99e-04 (56)  +0.13/+0.13   1.81/1.81   1.76/1.76     1.358/1.358/1.277 1.6e-03/1.6e-03    0.0e+00 max 0 =60     PASS
```

`c` candidate FP8, `b` base FP8, `16` base FP16, all on the same frames.

- **MSE** against the base's FP16 output, 0..1 scale (mean, worst frame).
- **signed**: mean of (FP8 − FP16) in 8-bit codes; negative = darker (the known darkening).
- **drift**: mean MSE of the last 10 frames over the first 10 (sequences). The base itself reads 1.81 on
  seq-004102: the last frames are harder content, not accumulation.
- **errflick**: mean |e(t) − e(t−1)|, e = FP8 − FP16, codes: how much the FP8 error changes from frame to frame
  (shimmer). The plain output flicker is in the JSON (`flick`); on these captures it is the input's (11 to 23 codes
  a frame).
- **grain**: fine-grain ratio output/input (2×2 mixed difference of luma, as `replay.py`); FP8 has more than FP16.
- **tile**: worst 64×64 tile, mean MSE over the frames. Crops of the worst place of each set (input | FP16 | base
  FP8 | candidate) are saved beside the JSON.
- **vs base FP8**: MSE and max difference to the base's FP8 output, `=N` frames bit-identical to it.
- Then the lift (mean out − in, codes) per bin of input luma 0-32 / 32-64 / 64-128 / 128-255 for FP16, base,
  candidate; the **largest local increase over the base** (the 64×64 tile and the row or column whose MSE rose most
  over the base's at the same place: a block or a seam); the FP16 check; the repeat check; the reasons.

Last line: `VERDICT PASS|WORSE|FAIL rule: ...`. Exit code 0 PASS, 1 WORSE, 2 FAIL, 3 the gate itself failed.

## The rule

Against the base on the same frames (paired: same inputs, same noise). Numbers for the sequences; single-frame sets
(6 to 10 frames, noisier) in brackets. Why these numbers: REPORT §4.

- **FAIL** (broken): the candidate does not run, changes alpha, changes the FP16 path; or on any frame MSE > 2e-3,
  |mean signed| > 5 codes, a pixel off by > 128 codes, a 64×64 tile with MSE > 5e-2; or drift > 2.0 (and > base +
  0.5). That is 1.4 to 2.8 times beyond the worst frame of any state accepted so far (base, `NR_QCAL=0`, the DLL of
  before round 2: frame MSE 7.4e-4, tile 1.8e-2, mean signed −3.6 codes, a pixel off by 55).
- **WORSE**: mean MSE > base × 1.03 (1.06); worst frame > base × 1.15 (1.20); |signed| > base + 0.15 code; a luma
  bin holding ≥ 1 % (10 %) of the pixels with |lift − FP16| > base + 0.3 (0.6) code; |grain / FP16's − 1| > base +
  0.01 (0.02); error flicker > base × 1.05; worst tile > base × 1.25 (1.5); drift > base + 0.15; a 64×64 tile's
  MSE above the base's at the same place by 5e-4 (1e-3); a row's or column's by 1e-4 (2.5e-4).
- **PASS** otherwise; "better than base" is printed when the mean MSE is below base × 0.97 (0.94).

What moves the numbers without a quality change: another rounding of the same network moved the per-set means by
0.3 to 2.5 % and one worst frame by 7.5 % (`NR_GLOBAL_FM=0`, `NR_ONEPASS_SKIP8=0`); a different noise draw moved
the sequences' means by up to 1.1 % and a single-frame set's by up to 10.8 %. **A borderline WORSE on one
single-frame set alone deserves a look at its numbers before a conclusion.** WORSE does not forbid merging: it says
the change costs quality; report both numbers (RULES.md).

## Baseline (RTX 5060 Laptop, 2026-12-22)

Mean MSE against the base's FP16 output; for the others, candidate over base.

| Candidate | seq-004102 (60) | seq-003135 (60) | six | synth | 720p / 1440p / 1366×768 | Verdict |
|---|---|---|---|---|---|---|
| base against itself | 1.47e-4 (worst 2.99e-4) | 7.57e-5 (8.43e-5) | 1.60e-4 (2.34e-4) | 1.27e-4 (3.57e-4) | 1.46e-4 / 1.65e-4 / 1.39e-4 | PASS, all identical |
| `NR_ONEPASS_SKIP8=0` (FP16 skip) | ×0.978 | ×0.984 | ×0.976 | ×0.968 | ×0.974 / ×0.979 / ×0.974 | PASS |
| `NR_GLOBAL_FM=0` (other global kernels) | ×1.006 | ×1.007 | ×1.012 | ×1.003 | ×1.005 / ×1.005 / ×1.019 | PASS |
| `NR_PAIR=0` | bit-identical | | | | | PASS |
| `NR_QCAL=0` | ×3.50 | ×2.33 | ×1.65 | ×1.66 | ×1.67 / ×1.69 / ×1.76 | WORSE |
| `compact_nr_before_round2.dll` | ×3.73 | ×2.76 | ×1.68 | ×1.91 | ×1.75 / ×1.75 / ×1.76 | WORSE |
| `NR_GLOBAL_SKIP=1` (blocks left out; quick) | ×39.6 | ×102 | ×20.0 | – | – | FAIL |
| `NR_RESOLUTION=half` (2026-12-24, `--no-fp16-check`; `docs/reports/merge/t5.md`) | ×1.99 | ×3.83 | ×2.11 | ×9.0 (a frame at 4.6e-3) | ×2.57 / ×1.73 / ×2.52 | FAIL (synthetic set); an option, not a candidate for the default |
| `NR_WINDOW_SKIP=1` (blocks left out; quick) | ×313 | ×1459 | ×558 | – | – | FAIL |

Quick mode, base: 1.17e-4 and 7.61e-5 on the 24-frame prefixes, six as above.

## Intensity (`--intensity F`)

Sets `NR_INTENSITY` (4) and `NrFrame.intensity = F` on every frame of the candidate (RULES.md). A DLL without the
field rejects the flag: the gate then says FAIL (the candidate did not run).

- **F = 1**: the normal comparison; the candidate must equal the base (the `intensity` track's DLL of 18:11: every
  frame bit-identical, FP8 and FP16).
- **F ≠ 1**: no base exists at that intensity. The reference is the candidate's own FP16 path at F; a semantic check
  on the six frames (no history) requires the FP16 output at F to equal clamp(in + F × (base FP16 at 1 − in))
  within rounding (measured: 0.25 code on average at 0.5, 0.00 at 0, nothing beyond the bound); the FAIL rules
  apply; the relative numbers are printed against the base scaled (MSE × F², signed × F) but **not judged** (part
  of the error, the output's 8-bit rounding, does not scale with F). So at F ≠ 1 the verdict is PASS or FAIL.

## Not covered

Other games and scenes than these two daylight water captures; other resolutions with history; history longer than
60 frames, resets, wrong vectors; frame generation and the host path; large noise seeds (in game they are in the
thousands); the `sm_75`, `sm_80`, `sm_89` images (only the SM120 image runs here; the SM75-only DLL fails the FP16
check by construction); the speed. Measured blind spots: a 16×16 block 20 codes off in every frame, or a 64×64 tile
16 codes off in one frame, passes. Details: `docs/reports/round3/gate.md` §5.

## Uploads (2026-12-24)

`cuMemcpyHtoD` right before `nr_enqueue` may still be on its way when the engine's stream starts reading. At 640×360, 58 of 6000 frames of the same
DLL came out wrong that way, none with `cuCtxSynchronize` after the copy (`docs/reports/round4/edges.md`). `gate.py`, `replay.py` and
`native/smoke.py` now wait. Before that date a rare frame that differs may be the test's fault: it could fail a good DLL, hardly pass a bad
one. A whole process that differs slightly in every frame is another matter (NATIVE §N15, "Open").

## The FP16 path and bit identity (2026-12-24)

The FP16 check asks for the bytes of the base's FP16 output. Since the merge swarm (NATIVE §N17) the default FP16 path runs
in bands of rows with a 16-byte feature pixel and still gives those bytes. A switch that reorders sums (`NR_PTX`, nr-dropin's
kernels) gives a picture within one code of the default and fails this check by design: judge it with
`tools/replay/replay.py` against PyTorch (max 1 code, MSE 5e-7 with history) and `tools/replay/stack_diff.py`. The
SM75-only DLL cannot be gated on this machine's FP8 path: compare it with `sh tools/quality/same.sh <a.dll> <b.dll> <WxH> ...`
(ten contract frames a size, bit for bit).

## A path that is right without being the base's bytes

`tools/quality/close.py` runs the ten contract frames a size of `contract.py` through one DLL and compares two such runs by
distance (largest difference in codes, MSE): for `NR_PTX`, whose sums run in another order. Run it under `sh tools/gpu.sh`. The
acceptance itself stays the distance to PyTorch with history (`tools/replay/replay.py`).
