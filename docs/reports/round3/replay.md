# Replay with history: PyTorch FP16, engine FP16, engine FP8 (round 3, INTEGRATION §I12, DECISIONS §O17)

Date: 2026-12-22. Machine A (RTX 5060 Laptop GPU, 8 GB, driver 621.47), `native/out/compact_nr.dll` as it stands
(not rebuilt, no engine source touched), weights `native/out/model_dwconv.fp16` with its `.qcal` and `.gcal`,
reference `weights/e2e_distill_0007000.pt` through `tools/reference/model_compact_te.py` loaded as
`native/compare.py` does. No in-game sequence existed when this was run: every number below is from generated
sequences (one real game picture repeated, slid, or disturbed) and one calibration pair.

## 1. Conclusion

- **History feedback does not reproduce the washed-out picture.** The lift is there on frame 0, without history,
  and stays where it is: over 60 frames of a static picture the frame-mean lift moves by less than 0.4 code in
  every path (PyTorch FP16, engine FP16, engine FP8, FP8 without `.qcal`, FP8 without `.qcal` and `.gcal`). It is
  the model's own response and it is the same in the PyTorch reference: +4 to +10 codes below luma 64, +5 to +15
  between 64 and 128, -2 to +2 above 128 (tables in §4). Nothing accumulates.
- **History feedback does not reproduce the speckle offline.** The fine-grain measure (2×2 mixed difference of
  luma) of the output is 1.2 to 1.6 times the input's from frame 0 on and does not grow, in any path, with correct
  motion, zero motion, flipped motion, half or double motion, sub-pixel motion, or an input whose 6-pixel blocks
  change every frame while the vectors say nothing moved. Wrong vectors do not look like speckle here: the network
  rejects history that disagrees (mean blend weight 0.008 to 0.11, measured in the reference).
- **The engine's history path is right**: engine FP16 against the PyTorch reference with history is MSE 3.2e-7 to
  5.5e-7 on every frame of every sequence (whole-pixel pan, sub-pixel pan of 0.5 and 1.5/0.5 pixel a frame, zero
  motion, real vectors of a calibration pair), the same as without history. No drift between them over 60 frames.
- **FP8 differs from FP16 in three measurable ways, none of which is a growing speckle:**
  1. FP8 answers the per-frame noise twice as strongly: on a static picture the output changes by 1.0 to 1.3
     codes (mean absolute) from one frame to the next in FP8 against 0.5 in FP16, with or without history, with
     or without `.qcal`. In game this is a shimmer of the fine grain, not a pattern.
  2. With history the FP8-to-FP16 distance grows by a factor 1.0 to 1.5 over the first five frames and then
     stays (static canal picture: 1.94e-4 on frame 0, 2.88e-4 settled; water region 3.2e-4 to 6.0e-4). It does
     not keep growing. This is the size of the "calibrated without history" effect (audit S1) on these inputs.
  3. The `.qcal` weights give more fine grain than FP8 without them (grain ratio 1.31 to 1.69 against 1.14 to
     1.57; FP16: 1.21 to 1.43), on frame 0 already, so it is not a history effect. They also lower the MSE
     against FP16 (as NATIVE §N11 says).
- **What remains is the game's inputs.** Nothing here used what the game really hands over: its vectors on water,
  its real frame-to-frame changes, frame generation, the split. The replay tool takes the capture format as is;
  the first captured sequence decides (§6).

## 2. The tool

```
tools/replay/seqio.py      reader and writer of the sequence format, with a sanity check of the files
tools/replay/make_seq.py   generator: static | pan | blocks | pair
tools/replay/replay.py     replays a sequence through the paths, writes report.md, report.json, PNGs
tools/replay/summary.py    one compact table per replay folder (frame 0, frame 1, mean of the last 10)
swarm/r3/replay/run_all.sh the experiments of this report, in order
```

```sh
P=.venv/Scripts/python.exe
# a captured sequence (history is seeded from frame 0's dumped output on the torch path; see below)
$P tools/replay/replay.py <folder>/seq-123456 native/out/replay/<name> --paths torch,fp16,fp8,fp8noqcal
# the experiments of INTEGRATION I12 on the same sequence
$P tools/replay/replay.py <seq> <out> --motion off        # NR_MOTION not set: no history at all (see §5)
$P tools/replay/replay.py <seq> <out> --motion zero       # history on, vectors zero
$P tools/replay/replay.py <seq> <out> --motion flip
$P tools/replay/replay.py <seq> <out> --mv-scale 0.5
$P tools/replay/replay.py <seq> <out> --reset-every 1
$P tools/replay/replay.py <seq> <out> --mv-sampling nearest
$P tools/replay/replay.py <seq> <out> --crop 480,300,960,540 --region 100,200,256,256 --frames 0:30
$P tools/replay/summary.py native/out/replay/<name>
```

- Paths: `torch`, `fp16` (`NR_FP16=1`), `fp8`, `fp8noqcal` (`NR_QCAL=0`), `fp8nocal` (`NR_QCAL=0` and
  `NR_GLOBAL_CALIB` naming a file that does not exist, which is how the `.gcal` is switched off: there is no
  dedicated switch), or `name@A=1;B=2` for any other switches. One process per path. `NR_ALLOW_NEWER_SM=1` is set.
- Each path takes `tools/gpu.lock`. Time at 960×1080: torch about 2.5 s a frame (two forwards, the second reports
  the blend weight; `--no-torch-stats` skips it); an engine path takes a few seconds for 60 frames plus its start.
- Per frame: `lift` = mean(out − in) over RGB in codes, whole picture, region, and per bin of input luma (0-32,
  32-64, 64-128, 128-255); `grain` = mean |Y(x,y) − Y(x+1,y) − Y(x,y+1) + Y(x+1,y+1)|, zero on any gradient and
  large on per-pixel speckle, whole picture and region; `flick` = mean |out(t) − out(t−1)|; `mse` between paths
  in units of 1.0; if the sequence has `out.rgba`, the same against `game`. The region is `--region`, or the
  192×192 window where the last frame gained the most grain.
- Pictures: `fNNNN_<path>.png` for the saved frames, `region_fNNNN.png` (all paths side by side in the region),
  `region_over_time_<path>.png`, `montage_fNNNN.jpg` (full frames side by side, first and last saved frame).
- Captured sequences (docs/reports/round3/seqdump.md): `motion_scale_x/y` are used as recorded (bits when present),
  `motion_sign` is not applied again, extra keys are ignored, a skipped present resets history. Frame 0 normally
  has `reset:false`: the torch path then takes frame 0's dumped `out.rgba` as the history of frame 1
  (`--seed-history`). **Limits:** that picture is 8-bit where the engine's history was FP16, and the engine has
  no entry to be handed a history picture, so the engine paths start from their own frame 0 run as a still:
  compare from frame 1 on and expect the engine paths to need a few frames (the static runs settle in about
  five). The game's noise seed is its count of frames given (`--seed given`, torch only); the engine paths here
  always count from 1, so against `game` only the statistics compare, not the pixels.
- `seqio.Sequence.check()` runs before every replay and prints warnings: file sizes against the meta (row padding),
  missing files, nonfinite vectors, offsets larger than half the picture, a zero scale, and shear (rows of the
  field matching the row above better when shifted sideways: a wrong row pitch). Tested on a made-up capture with
  a skipped present and a sheared field: both reported.

What the torch path reproduces around the network, from the engine source (`native/kernels.cuh:53-65`,
`native/resample.cuh:55-71, 88-129, 295-318`, `native/engine.cu:321-352`): the colour as `half(src / 255)`; history
used only when the frame has vectors, a previous frame ran and reset is not set; vectors read bilinearly at
`(x + 0.5) * mv_width / width - 0.5`, clamped, times the scale; source position `x + mv.x * width`; valid when
within half a pixel of the picture; five-tap Catmull-Rom with bilinear middle taps, taps clamped, normalised; an
invalid pixel takes the current colour and blend weight 0; the history kept is the blended output in FP16 (not
the 8-bit picture); noise seed 1, 2, 3, … per enqueue.

## 3. Sequences

All from `tools/replay/make_seq.py`, written under `native/out/replay/seq/` (1.4 GB, not for git).

| Name | Source | Size | Frames | Motion |
|---|---|---|---|---|
| `static-swim`, `static-stand`, `static-yard` | title's half (columns 0..959, rows 60..1139) of `user_report/split-canal-swimming.png`, `-standing.png`, `split-yard.png` | 960×1080 | 60 | zero |
| `pan-swim-2px` | same swimming half | 768×1024 | 40 | 2 px a frame, exact vectors |
| `pan-swim-7x3` | same | 640×960 | 40 | 7, 3 px a frame |
| `pan-swim-sub` | same, rendered at 2× and box-filtered | 384×512 | 40 | 1.5, 0.5 px a frame (sub-pixel, exact) |
| `pan-downtown-sub` | `examples_ingame/downtown-a-off-title-picture.png`, 2× box | 896×512 | 40 | 0.5, 0.5 px a frame |
| `blocks-swim` | swimming half plus 6-pixel blocks of ±24 codes, new every frame | 960×1080 | 40 | zero (vectors say nothing moved) |
| `pair1950` | `pair_000000001950/pair_000000001950` prev, curr, `motion.npy`, Lanczos to 1080p | 1920×1080 | 2 | the file's vectors, field at 960×540 |

Wrong motion is a replay option on the same sequences (`--motion zero|flip|off`, `--mv-scale`).

## 4. Results

Full per-frame tables: `native/out/replay/<name>/report.md`; all summaries: `native/out/replay/summary.md`.
"settled" = mean of the last 10 frames. Lift and flick in 8-bit codes, MSE in units of 1.0.

### 4.1 Static picture, zero motion, history on (60 frames)

Frame-mean lift, and lift per bin of input luma (0-32 / 32-64 / 64-128 / 128-255):

| Sequence | Path | Frame 0 | Frame 1 | Settled | Bins, frame 0 | Bins, settled |
|---|---|---|---|---|---|---|
| swim | torch = fp16 | 5.72 | 5.65 | 5.57 | 7.8 / 8.4 / 5.3 / -1.4 | 8.0 / 8.3 / 5.0 / -2.1 |
| swim | fp8 | 6.11 | 5.80 | 5.86 | 7.1 / 8.4 / 6.5 / 0.5 | 6.7 / 8.2 / 6.5 / 0.3 |
| swim | fp8noqcal | 5.15 | 5.28 | 5.28 | 6.3 / 7.2 / 5.6 / -0.5 | 6.0 / 7.6 / 6.3 / -0.8 |
| swim | fp8nocal | 4.08 | 4.12 | 4.25 | 5.0 / 5.8 / 4.5 / -0.6 | 4.6 / 6.1 / 5.2 / -0.2 |
| stand | torch = fp16 | 6.66 | 6.95 | 7.11 | 4.4 / 9.6 / 13.4 / 2.2 | 4.2 / 10.5 / 15.1 / 2.5 |
| stand | fp8 | 5.75 | 6.02 | 6.24 | 3.0 / 7.7 / 12.5 / 3.7 | 2.1 / 8.1 / 16.0 / 5.2 |
| stand | fp8noqcal | 5.32 | 5.61 | 5.75 | 2.6 / 6.5 / 11.8 / 4.8 | 1.8 / 6.4 / 14.6 / 6.9 |
| stand | fp8nocal | 4.59 | 5.06 | 5.30 | 1.2 / 5.6 / 11.7 / 5.2 | 0.2 / 5.2 / 15.8 / 8.9 |
| yard | torch = fp16 | 4.97 | 5.19 | 5.36 | 3.5 / 8.6 / 12.7 / -0.5 | 4.0 / 9.8 / 14.1 / -0.9 |
| yard | fp8 | 4.30 | 4.89 | 5.19 | 2.0 / 6.6 / 10.6 / 0.6 | 2.0 / 7.5 / 13.0 / 1.0 |
| yard | fp8noqcal | 4.87 | 5.12 | 5.20 | 1.1 / 5.8 / 10.2 / 2.8 | 1.4 / 6.6 / 11.7 / 2.3 |

- History moves the settled lift by at most +0.45 code of frame mean (stand) and by +1 to +3.5 codes in the
  64-128 bin (stand, yard; FP16 and FP8 alike, FP8 slightly more: 12.5 to 16.0 against 13.4 to 15.1). That is the
  model's steady state, present in the PyTorch reference; it is reached within about five frames and then flat
  to ±0.05 code. It is not the difference between "5 to 7 codes" and the screenshots.
- FP8 is not brighter than FP16 on the frame mean (it is 0.2 to 0.9 code darker on stand and yard, 0.3 brighter on
  swim); it moves the lift from the shadows toward the highlights (above luma 128: +1.9 to +2.7 codes against FP16
  with the calibration files, +1.9 to +6.4 without them).

Grain (output / input), flicker, and distance between paths:

| Sequence | Path | Grain ratio f0 | settled | Region f0 | settled | Flick settled | MSE vs FP16 f0 | settled | Region f0 | settled |
|---|---|---|---|---|---|---|---|---|---|---|
| swim | fp16 | 1.311 | 1.308 | 1.234 | 1.222 | 0.51 | (torch) 3.6e-7 | 4.1e-7 | | |
| swim | fp8 | 1.382 | 1.354 | 1.291 | 1.251 | 1.01 | 8.9e-5 | 1.23e-4 | 1.8e-4 | 2.9e-4 |
| swim | fp8noqcal | 1.262 | 1.235 | 1.150 | 1.119 | 0.91 | 1.35e-4 | 1.72e-4 | 1.35e-4 | 1.68e-4 |
| swim | fp8nocal | 1.256 | 1.232 | 1.150 | 1.118 | 0.90 | 1.85e-4 | 2.20e-4 | 1.64e-4 | 1.51e-4 |
| stand | fp16 | 1.407 | 1.428 | 1.555 | 1.554 | 0.49 | (torch) 4.2e-7 | 4.1e-7 | | |
| stand | fp8 | 1.566 | 1.570 | 1.660 | 1.621 | 1.15 | 1.94e-4 | 2.88e-4 | 3.2e-4 | 6.0e-4 |
| stand | fp8noqcal | 1.368 | 1.370 | 1.442 | 1.399 | 0.98 | 3.05e-4 | 5.39e-4 | 3.3e-4 | 5.4e-4 |
| stand | fp8nocal | 1.373 | 1.366 | 1.438 | 1.382 | 0.95 | 3.94e-4 | 7.29e-4 | 5.3e-4 | 8.8e-4 |
| yard | fp16 | 1.216 | 1.241 | 1.397 | 1.432 | 0.48 | (torch) 4.9e-7 | 5.4e-7 | | |
| yard | fp8 | 1.308 | 1.314 | 1.453 | 1.466 | 1.28 | 2.74e-4 | 2.63e-4 | 4.6e-5 | 5.4e-5 |
| yard | fp8noqcal | 1.163 | 1.144 | 1.343 | 1.329 | 1.05 | 4.41e-4 | 4.32e-4 | 7.4e-5 | 1.05e-4 |

Regions: swim (300,600,256,256) and stand (250,860,256,100) are water; yard is chosen by the tool.

- Grain does not grow with history in any path (it falls slightly after frame 0 in FP8).
- The FP8-to-FP16 distance with history is higher than on frame 0 on swim and stand (×1.4 to ×1.9; in the water
  region up to 6.0e-4) and unchanged on yard. Without history on the same picture (`static-swim-off`, 20 frames)
  it stays at 9.4e-5: so the rise is the history regime. Removing `.qcal` does not remove the rise (stand:
  3.05e-4 to 5.39e-4 without it): **the rise is not caused by the `.qcal` file having been computed without
  history; it is there with plain rounding too**, and the calibrated files give the smallest distance in every
  row but the swim water region.
- Flicker on a static picture without history (`static-swim-off`): FP16 0.55, FP8 1.14, FP8 without `.qcal` 1.03.
  With history: 0.51, 1.01, 0.91. History halves nothing: the blend weight is 0.04 to 0.09 on these pictures.

### 4.2 Motion (40 frames), correct and wrong vectors

Settled values, swimming picture. `flick` here contains the motion of the picture itself (input flick in the last
column), so read the grain and the lift.

| Sequence, vectors | Path | Lift | Region lift | Grain ratio | Region | MSE vs FP16 (FP16: vs torch) | Input flick |
|---|---|---|---|---|---|---|---|
| pan 2 px, correct | fp16 | 5.37 | 2.75 | 1.284 | 1.201 | 4.1e-7 | 4.66 |
| | fp8 | 5.67 | 4.36 | 1.385 | 1.299 | 1.02e-4 | |
| | fp8noqcal | 5.18 | 3.70 | 1.260 | 1.165 | 1.96e-4 | |
| pan 2 px, no history (`off`) | fp16 | 5.53 | 3.65 | 1.291 | 1.217 | | |
| | fp8 | 5.63 | 4.80 | 1.428 | 1.348 | 8.6e-5 | |
| pan 2 px, zero | fp16 | 5.13 | 2.99 | 1.244 | 1.152 | 4.2e-7 | |
| | fp8 | 5.19 | 3.57 | 1.355 | 1.259 | 9.1e-5 | |
| pan 2 px, flipped | fp16 | 5.40 | 3.86 | 1.252 | 1.158 | | |
| | fp8 | 5.26 | 3.64 | 1.374 | 1.275 | 8.1e-5 | |
| pan 2 px, ×0.5 | fp16 / fp8 | 5.15 / 5.36 | 2.66 / 3.77 | 1.229 / 1.330 | 1.144 / 1.231 | – / 9.3e-5 | |
| pan 2 px, ×2 | fp16 / fp8 | 5.25 / 5.29 | 3.25 / 4.01 | 1.246 / 1.350 | 1.158 / 1.255 | – / 8.9e-5 | |
| pan 7,3 px, correct | fp16 / fp8 | 5.14 / 5.42 | 1.07 / 3.37 | 1.287 / 1.365 | 1.185 / 1.276 | – / 1.16e-4 | 13.40 |
| pan 7,3 px, zero | fp16 / fp8 | 5.32 / 5.13 | 2.47 / 2.87 | 1.259 / 1.387 | 1.149 / 1.282 | – / 7.7e-5 | |
| pan 7,3 px, flipped | fp16 / fp8 | 5.46 / 5.26 | 2.40 / 2.42 | 1.249 / 1.378 | 1.136 / 1.276 | – / 6.9e-5 | |
| sub-pixel 1.5,0.5, correct | fp16 | 7.05 | 6.14 | 1.187 | 1.140 | 4.4e-7 | 6.41 |
| | fp8 | 6.51 | 6.10 | 1.305 | 1.228 | 1.63e-4 (9.4e-5 on frame 0) | |
| | fp8noqcal | 5.89 | 7.95 | 1.223 | 1.152 | 2.28e-4 (1.84e-4 on frame 0) | |
| sub-pixel 1.5,0.5, zero | fp16 / fp8 | 6.61 / 5.69 | 6.24 / 5.06 | 1.169 / 1.311 | 1.114 / 1.239 | – / 1.55e-4 | |
| sub-pixel 1.5,0.5, flipped | fp16 / fp8 | 6.78 / 5.66 | 6.98 / 5.00 | 1.183 / 1.331 | 1.133 / 1.266 | – / 1.40e-4 | |
| downtown sub-pixel 0.5,0.5, correct | fp16 | 7.96 | 2.78 | 1.213 | 1.305 | 5.3e-7 | 5.34 |
| | fp8 | 7.45 | 2.95 | 1.211 | 1.287 | 1.90e-4 (2.51e-4 on frame 0) | |
| blocks new every frame, zero vectors | fp16 | 7.59 | 7.82 | 1.178 | 1.155 | 3.7e-7 | 16.06 |
| | fp8 | 6.70 | 6.89 | 1.178 | 1.150 | 4.8e-5 (3.0e-5 on frame 0) | |
| | fp8noqcal | 6.46 | 6.12 | 1.083 | 1.054 | 2.50e-4 | |
| blocks, no history (`off`) | fp16 / fp8 | 7.80 / 7.07 | 8.97 / 8.41 | 1.230 / 1.238 | 1.191 / 1.203 | – / 3.3e-5 | |

- **Wrong vectors change the grain by less than 4 %** and the frame-mean lift by less than 0.5 code. Flipped,
  zero, half and double vectors all give slightly *less* grain than correct ones in FP16 (history that disagrees is
  rejected and the picture comes out a little smoother). The speckle of the screenshot is not what bad motion
  looks like in this replay.
- **Sub-pixel motion is handled as whole-pixel motion is**: engine FP16 against PyTorch 4.4e-7 and 5.3e-7 settled,
  no growth over 40 frames (the Catmull-Rom feedback does not ring: grain ratio 1.24 on frame 0, 1.19 settled).
- FP8 with history and sub-pixel motion: distance to FP16 9.4e-5 on frame 0, 1.63e-4 settled (swim, ×1.7);
  downtown goes the other way (2.51e-4 to 1.90e-4). No growth after the first frames.
- Blocks that change every frame: the reference's mean blend weight falls to 0.008; grain ratio is lower with
  history than without (1.18 against 1.23). A blend that dithers old and new block patterns (audit S2) does not
  appear with this stand-in.
- Mean blend weight in the reference (history valid): static 0.043 / 0.068 / 0.091 (swim, stand, yard), pan 2 px
  0.045, sub-pixel 0.076 and 0.110, zero vectors on a pan 0.025, blocks 0.008, calibration pair 0.028. The blend
  cap is 0.767; the network uses little of it. History acts mostly as input channels 7-9.

### 4.3 Calibration pair, real vectors, 1920×1080 (two frames)

- `motion.npy` (DECISIONS §O8): read as pixels of the 3840×2160 file, current-to-previous, scale (1/3840, 1/2160):
  warping `prev` onto `curr` with the engine's warp lowers the mean absolute difference from 12.73 to 6.66 codes
  (pair 1950); the opposite sign raises it to 18.28. Pair 4800 (median offset 1.7 px at 1080p): 10.77 without
  warp, 10.79 with, 14.28 with the opposite sign. So: pixels, current-to-previous, same sign as the engine's.
- Frame 1 with history against frame 0 without: lift 9.31 against 9.12 (FP16), 7.59 against 7.45 (FP8). FP8 against
  FP16: 2.27e-4 on frame 0, 2.81e-4 on frame 1 with history, 2.15e-4 on frame 1 without history.
- Grain ratio at 1080p on this pair: FP16 1.37 / 1.39, FP8 1.68 / 1.70, FP8 without `.qcal` 1.57 / 1.59 (frame 0 /
  frame 1). The FP8 excess over FP16 is larger here than on the game pictures and is there without history. Not
  looked at by eye beyond the region montage (`pair1950-bilinear/region_f0001.png`, foliage: no speckle seen).
- Bilinear against nearest reading of the vector field (audit S4), field at 960×540 for a 1080p picture, frame 1:

  | Path | MSE between the two readings | Mean abs | p99 | Max | Pixels differing by more than 4 codes |
  |---|---|---|---|---|---|
  | torch | 1.41e-6 | 0.046 | 1 | 87 | 0.022 % |
  | fp16 | 1.46e-6 | 0.049 | 1 | 87 | 0.021 % |
  | fp8 | 1.98e-5 | 0.79 | 3 | 80 | 0.27 % |

  A few hundred pixels at motion edges change (up to 87 codes); nothing elsewhere. The FP8 row is mostly FP8's
  sensitivity to any input change (item 1 of §1), not more edge pixels. The warp error of `prev` onto `curr` is
  6.66 (bilinear) against 6.62 (nearest). The torch path mirrors the engine (bilinear) by default so that the two
  compare; `--mv-sampling nearest` gives every path the reference's reading.

## 5. Engine against reference in the history path

No arithmetic difference was found (FP16 engine = PyTorch to 5e-7 with history in every case run). Differences of
behaviour or of intended use, each a fact of the code, with what was measured:

1. **Without `NR_MOTION` the engine uses no history at all** (`engine.cu:344`: `use_history = motion &&
   history_valid_ && !reset`). So `LARP_COMPACT_NR_MOTION=0` in game is not "history without motion vectors": it
   is every frame as a still, the same as a reset every frame. The reference model can take a history without
   vectors (unwarped). To test "history on, vectors ignored" the caller must pass a zero field (the replay's
   `--motion zero`). Measured: `off` and `zero` differ little here (pan 2 px: lift 5.53 against 5.13, grain 1.291
   against 1.244 in FP16).
2. **Vectors are read bilinearly** where the Vulkan reference fetches the nearest texel
   (`kernels.cuh:53-65` against `nr_common.glsl:72-81`): table in §4.3; 0.02 % of the pixels, at motion edges.
3. **The PyTorch reference defines no warp.** `model_compact_te.py` takes `warped_frame` and `history_valid` as
   given; what warp the training used is not in this repository. The replay's torch path applies the engine's warp,
   so "engine = reference" above means the port of the network and of the blend, not that the warp is the one the
   model was trained with.
4. **Noise is new every frame** (seed 1, 2, 3, …), as in `compare.py`. On a static picture this alone moves the
   output by 0.5 code a frame in FP16 and 1.0 to 1.3 in FP8. If the title is paused or slow, the fine grain boils.
5. The history kept is the FP16 blended output, not the 8-bit picture shown (`resample.cuh:316`); an invalid pixel
   takes the current colour with weight 0. Same as `compare.py`. No finding.

## 6. Not run, not reproduced, open

- **The speckle was not reproduced.** No offline input here produced it in any path. The in-game picture has
  things these sequences do not: real vectors on water (wrong or zero for reflections) together with a picture
  that changes under them in a structured way, disocclusion, frame generation, the split mode, a title that may
  stall. The blocks sequence is a crude stand-in for the first of these and only for one block size and amplitude.
- **No in-game sequence was replayed** (none existed). When one exists: `replay.py <seq> <out> --paths
  torch,fp16,fp8,fp8noqcal`, then `--motion zero`, `--motion flip`, `--reset-every 1`. The decisive reading: is
  `grain game` (the dumped output) far above `grain fp8` of the replay on the same frames (then the replay does not
  reproduce the game and the cause is outside the engine: host, frame generation, what is shown), or equal to it
  (then the cause is in what the network is given, and `torch` on the same frames says whether it is the model).
- The engine paths cannot be started from the game's history (no entry for it); only the torch path is seeded.
- The right half of `split-canal-swimming.png` against its left half: grain 3.57 against 2.51 over the whole half
  (ratio 1.42), 3.22 against 2.60 on the water rows (1.24); mean level 93.7 against 66.8. These are different
  parts of the scene, so the ratio is only indicative; it is in the range the replay gives (1.2 to 1.6), which
  fits "the network sharpens the title's blocky reflections" as well as anything else. Crop:
  `native/out/replay/screens/user-swim-left-vs-right-water.png` (left: title, right: network, 2× nearest).
- The 2× flicker of FP8 was measured as a mean; where it sits in the picture (flat dark areas or edges) and which
  stage causes it (one-term noise in `features16`, the E4M3 skip, the head) was not looked for. Cheap next step:
  `--paths fp8@NR_ONEPASS_SKIP8=0,fp8@NR_ONEPASS=0,...` on `static-swim --frames 0:10`.
- Only one calibration pair was run through the network; the sign check used two.
- FP8 timing was not measured (not the subject); nothing here changes the ledger's timings.
- The torch path was not timed at 1920×1080 with history (2.5 s a frame at 960×1080 with statistics); use `--crop`
  or `--no-torch-stats` on long captured sequences.

## 7. Pictures to look at

Under `native/out/replay/`:

- `static-swim/region_over_time_fp8.png`, `_fp16.png`, `_torch.png`, `_in.png`: the water region on frames 0, 1, 2,
  5, 10, 20, 59. `static-swim/region_f0059.png`: all five paths side by side. `static-swim/montage_f0059.jpg`.
- `static-stand/montage_f0059.jpg` and `static-stand/f0059_fp8.png` against `f0000_in.png`: the lift (shadows and
  midtones up, flatter picture) as the user describes it, on frame 0 as on frame 59, in the reference too.
- `pan2-flip/region_f0039.png`, `pan7-zero/region_f0039.png`: what wrong vectors look like (no speckle).
- `blocks/region_f0039.png`: blocks changing under still vectors.
- `pansub/region_over_time_fp16.png`: 40 frames of sub-pixel feedback.
- `screens/user-swim-left-vs-right-water.png`: the user's screenshot, title's water against network's water.

## 8. Ledger rows, ready to paste (`docs/measurements/README.md`)

These are quality measurements; the "Median" column holds no timing.

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | native, FP16 path (`NR_FP16=1`), with history, against the PyTorch FP16 reference with the engine's warp (`tools/replay/replay.py`) | DWConv | A, native | 960×1080, 768×1024, 384×512, 896×512, 1920×1080 | n/a (quality) | MSE 3.2e-7 to 5.5e-7 on every frame: 60 static frames ×3 pictures, 40-frame pans of 2 px, of 1.5/0.5 px and of 0.5/0.5 px (sub-pixel), zero vectors, changing blocks, one calibration pair with its vectors; no drift | [docs/reports/round3/replay.md](../../docs/reports/round3/replay.md) |
| 2026-12-22 | native, FP16 and FP8 (default, `.qcal` + `.gcal`), 60 frames of one static game picture with history, zero vectors | DWConv | A, native | 960×1080 (title's half of the three `user_report` screenshots) | n/a (quality) | Lift (mean out − in, codes) frame 0 → settled: FP16 5.72 → 5.57, 6.66 → 7.11, 4.97 → 5.36; FP8 6.11 → 5.86, 5.75 → 6.24, 4.30 → 5.19. Grain ratio out/in (2×2 mixed difference of luma): FP16 1.31, 1.41 → 1.43, 1.22 → 1.24; FP8 1.38 → 1.35, 1.57, 1.31. No accumulation: flat to ±0.05 code after 5 frames. PyTorch reference = FP16 | same |
| 2026-12-22 | native, FP16 lift per bin of input luma, static with history, settled | DWConv | A, native | 960×1080 | n/a (quality) | 0-32 / 32-64 / 64-128 / 128-255: swim 8.0 / 8.3 / 5.0 / −2.1; stand 4.2 / 10.5 / 15.1 / 2.5; yard 4.0 / 9.8 / 14.1 / −0.9 (frame 0 without history: 7.8 / 8.4 / 5.3 / −1.4; 4.4 / 9.6 / 13.4 / 2.2; 3.5 / 8.6 / 12.7 / −0.5). Same in the PyTorch reference | same |
| 2026-12-22 | native, FP8 against FP16, with history, settled against frame 0 | DWConv | A, native | 960×1080 | n/a (quality) | MSE 8.9e-5 → 1.23e-4 (swim), 1.94e-4 → 2.88e-4 (stand; water region 3.2e-4 → 6.0e-4), 2.74e-4 → 2.63e-4 (yard); without history it stays at 9.4e-5 (swim, 20 frames). With `NR_QCAL=0`: 1.35e-4 → 1.72e-4, 3.05e-4 → 5.39e-4, 4.41e-4 → 4.32e-4. With `NR_QCAL=0` and no `.gcal`: 1.85e-4 → 2.20e-4, 3.94e-4 → 7.29e-4 | same |
| 2026-12-22 | native, frame-to-frame change of the output on a static picture (new noise seed each frame) | DWConv | A, native | 960×1080 | n/a (quality) | Mean absolute change, codes, with history: FP16 0.51 / 0.49 / 0.48; FP8 1.01 / 1.15 / 1.28; FP8 `NR_QCAL=0` 0.91 / 0.98 / 1.05 (swim / stand / yard). Without history (swim): FP16 0.55, FP8 1.14 | same |
| 2026-12-22 | native, FP16 and FP8, 40-frame pan with correct, zero, flipped, ×0.5 and ×2 vectors | DWConv | A, native | 768×1024 (2 px a frame), 640×960 (7,3 px), 384×512 (1.5,0.5 px) | n/a (quality) | Settled grain ratio, 2 px pan: FP16 1.284 correct, 1.244 zero, 1.252 flipped, 1.229 half, 1.246 double, 1.291 no history; FP8 1.385, 1.355, 1.374, 1.330, 1.350, 1.428. Lift within 0.5 code of the correct-vector run in every case. Wrong vectors do not produce speckle | same |
| 2026-12-22 | PyTorch FP16 reference, mean history blend weight (`sigmoid(logit) × 0.767` where valid) | DWConv (`e2e_distill_0007000.pt`) | A, PyTorch 2.14.1 CUDA | 960×1080 and the pan sizes | n/a (quality) | Static 0.043 / 0.068 / 0.091; pan 2 px 0.045; sub-pixel pans 0.076 and 0.110; zero vectors on a 2 px pan 0.025; blocks changing every frame 0.008; calibration pair 0.028 | same |
| 2026-12-22 | native, bilinear (engine) against nearest (Vulkan reference) reading of the vector field, frame 1 of a calibration pair | DWConv | A, native | 1920×1080, field 960×540 | n/a (quality) | Output MSE between the two readings: FP16 1.46e-6 (0.021 % of pixels differ by more than 4 codes, max 87), FP8 1.98e-5 (0.27 %), PyTorch 1.41e-6 | same |
| 2026-12-22 | `pair_000000001950` motion convention (§O8), engine's warp of `prev` onto `curr` | – | CPU | 1920×1080 | n/a | Mean abs difference: no warp 12.73, vectors as pixels of the 4K file current-to-previous 6.66, opposite sign 18.28 (pair 1950); 10.77 / 10.79 / 14.28 (pair 4800) | same |
