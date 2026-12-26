# Audit of the history and input path (round 3, DECISIONS §O17, INTEGRATION §I12)

Date: 2026-12-22. Read-only audit: no source or doc changed, no GPU run, no game start, no build.
Scope: engine (`native/`), Direct3D 12 adapter (`native/vodka_bridge.cpp`), host
(`third_party/larp-more-better`, branch `compact-nr-direct`, `crates/larp-gpu/src/compactnr.rs`), against
`tools/reference/model_compact_te.py`, `native/compare.py`, `Context.txt` and the Vulkan implementation the author
names as the warp reference (`third_party/open-dlss/demo/shaders/`, `docs/frame.md`).

"Certain" below means the code says it (quoted or cited). "Inferred" means it follows from the code but was not
observed. Nothing here was confirmed by running the engine.

## 1. Summary

- **The history path of the engine matches the reference on every point checked** (what is kept, warp, validity,
  blend, noise, controls, reset). No arithmetic or convention error was found in the engine, the adapter or the
  host. The list is in section 5.
- **One real discrepancy with the author's instructions was found, and it is specific to FP8 with history:** both
  calibration files the FP8 path depends on (`.qcal`, `.gcal`) were computed on inputs **without history**, where
  the history channels 7–9 are an exact copy of the colour channels 4–6. The author asked for the opposite
  (history in 90 to 95 % of the calibration passes). The network's response to "history differs from the current
  frame", including the blend logit, is therefore unconstrained in FP8, and no quality number so far can see it
  (all are single frames, and none looks at the logit). This is the first suspect for the speckle.
- **The brightening is, for the most part, in the model's own single-frame response**, and the "two to five times
  larger in game" comparison is not like for like: the offline 5 to 7 codes are frame means, the screenshots were
  read in dark areas. Binned by input luminance, the offline FP16 output without history already lifts shadows and
  midtones by 8 to 12 codes on average (up to 19 for one frame's bin) and lowers highlights (section 4). Whether
  history adds to it is open and cheap to test offline (experiment E1).
- **A reference run with history cannot be made from what the host dumps today**: `LARP_COMPACT_NR_DUMP` writes the
  picture taken and given back, not the motion vectors, not the warped history, and not consecutive frames.

## 2. The history path as implemented

### 2.1 Engine

Per frame (`Engine::enqueue`, `native/engine.cu:321-352`):

- `FrameData` gets `++seed_` and `use_history = motion && history_valid_ && !(flags & NR_RESET)`
  (`engine.cu:344`); `history_valid_ = true` after every frame (`engine.cu:351`). So history is used only when
  the caller gives motion vectors, the previous call ran, and reset is not set. The frame data is written to a
  device slot by `set_frame` and read by the kernels at run time, so the captured CUDA graph sees the new seed and
  flags each frame (`engine.cu:346-350`, `kernels.cuh:104`).
- **Input and warp**, one kernel: `features16` (FP8 default, `features16.cuh:35`) or `lift_fused` (FP16,
  `resample.cuh:149`), both through `pixel_features` (`resample.cuh:88-129`):
  - colour = `src[c] / 255` as FP16, bytes 0, 1, 2 of the RGBA8 input (`resample.cuh:93-96`);
  - motion: bilinear sample of the motion field at the pixel centre, `mx = (x + 0.5) * motion_width / width - 0.5`,
    times `scale_x`, `scale_y` (`kernels.cuh:53-65`); the result is a UV offset;
  - previous position `ox = x + mv.x * width`, `oy = y + mv.y * height` (`resample.cuh:100`): current to previous,
    pixel centres at integers, y down;
  - valid when `-0.5 <= ox <= width - 0.5` and the same in y (`resample.cuh:101`): on-screen test only, no depth
    or disocclusion test;
  - history sample: five-tap Catmull-Rom with bilinear middle taps, taps clamped to the picture, result divided
    by the weight sum, **not clamped to [0, 1]** (`resample.cuh:55-71`, `kernels.cuh:69-78`);
  - where not valid (or no history): `past = colour` (`resample.cuh:96`);
  - the warped colour and the validity flag are stored in `warped_` as four FP16 per pixel
    (`resample.cuh:106-110`);
  - noise: three Gaussians by Box-Muller from `mix(seed) + 4 * padded_index` (`resample.cuh:111-118`), new
    every frame;
  - features: noise (3), 1, `(colour - 0.5) / 8`, `(past - 0.5) / 8`, six controls (`resample.cuh:115-126`).
    Padded pixels mirror the source position, including for the warp (`resample.cuh:91-92`).
  - FP8 only: the nine varying features are converted to E4M3, noise with one term, colour and history with two
    terms (`features16.cuh:41-54`); the constant 1 and the controls are folded into a bias column
    (`features16.cuh:15-32`).
- **Compose**, `compose_pixel` (`resample.cuh:295-318`), used by `compose4`, `head_compose` and the optional
  in-kernel compose of `onepass32.cuh:471-475`:
  - `weight = clamp01(cap / (1 + exp(-logit)))` only where the warped field's validity flag is set, else 0
    (`resample.cuh:301-305`); `cap` is `blend_scale` read from the weight file (`engine.cu:400-408`), 0.767 in
    `native/out/model_dwconv.fp16` (read from the file header on the CPU for this audit);
  - `rgb = clamp01(src / 255 + head * inverse_divisor)`, then `rgb = clamp01(rgb + weight * (old - rgb))`
    (`resample.cuh:310-311`), `old` being the same warped value that was fed to the network;
  - **the new history is that blended value in FP16, before 8-bit rounding** (`resample.cuh:312, 316-317`); the
    8-bit output is `round(rgb * 255)` (`resample.cuh:313`); alpha is copied from the input.
- `blend_multiplier` does not exist in the engine (it is 1). Controls and divisor come from the weight file
  header (`engine.cu:374-378`), written by `native/export.py:25-33` from the checkpoint's metadata: in the
  deployed file `controls = (2/128, 1, 1, 1, 1, 0)` (style 2, tone 1, structure 1, auto mask) and divisor 2.0.
  There is no run-time control for intensity, controls or blend in `NrFrame` (`nr.h:21-34`).
- **FP8 against FP16**: the same `pixel_features` and `compose_pixel` code. The differences are the E4M3
  conversion of the features and everything between lift and head (weights from `.qcal`, global blocks from
  `.gcal`).
- The old route (`NR_RS_OLD=1`: `warp`, `features`, `compose` in `kernels.cuh:106-173`) does the same with three
  FP16 per pixel and a validity plane.

### 2.2 Adapter (`native/vodka_bridge.cpp`)

- `nr_d3d12_record_input` (`:294-319`): copies the RGBA8 proxy and, if a motion texture of format
  `R16G16_FLOAT` or `R32G32_FLOAT` is given, its top-left `motion_width x motion_height` region into shared
  buffers. No motion texture: `NR_MOTION` is not set, so the frame runs without history.
- `nr_d3d12_enqueue` (`:321-369`): waits for the input fence on the engine's stream, unpacks RG16F to two floats
  (`:349-360`), passes `reset` and the two scales unchanged, signals the output fence behind the frame.
- No colour conversion anywhere: bytes in, bytes out.

### 2.3 Host (`compactnr.rs`)

- `dispatched` (`:397-453`): at the title's upscaler dispatch, copies the title's motion vector texture into
  the next texture of a ring of four (`vector_copy`, `:348-392`) inside the title's own list, and files
  `Inputs { render, used, scale, reset }` under the title list's key (at most eight pending).
- `submitted` (`:457-472`): when the title submits that list, its inputs become `SUBMITTED` (one slot); a reset
  of inputs that no present took is carried over (`:467`).
- `present` (`:1040-1231`), called from `Host::present` before frame generation and the window's copy
  (`host.rs:23866`): takes `SUBMITTED`; without it the present is shown as it is and `engine.history = false`
  (`:1014-1017`, `:1066-1068`). Otherwise: copy of the picture into `proxy`, `record_input`, `enqueue` with
  `reset = !engine.history || inputs.reset` (`:1141`) and
  `motion_scale = scale * sign / render size` (`:1144-1146`), wait, `record_output`, copy of the result into the
  title's picture (right half only with the split, `:1171-1172, 1196`), `engine.history = true`.
- Accepted picture formats: DXGI 27 to 29 (`R8G8B8A8` typeless, UNORM, UNORM_SRGB), copied bit for bit
  (`:1071-1078`).
- `LARP_COMPACT_NR_MOTION=0`: the vector pointer is null (`:1095`), so the engine never uses history. `flip`:
  the scale's sign is inverted (`:141, 1144`).
- From the deployed copy's `logs/play.log.err` (the user's session of 06:16): `render=1120x624
  upscale=1920x1080 vectors_scale=[1.0, 1.0] vectors_at_output=false vectors_jittered=false`, vectors
  `1120x624` format 34; `given` rises by 600 per report while `shown_as_they_were` stays constant during play, so
  **every present in play was given to the network** and history was not being reset by skipped presents.

## 3. Findings, ranked

Confidence has two parts: that the code does what is described, and that it explains the symptom.

### 3.1 The speckle on water reflections

| # | Finding | Where | Symptom it would give | Confidence | Cheapest confirming experiment |
|---|---|---|---|---|---|
| S1 | **FP8 was calibrated without history.** The GPTQ Hessians come from `emu.forward`, whose features are `both = cat(padded, padded)`: history channels identical to the colour in every sample, one fixed noise seed. The `.gcal` statistics come from frames enqueued with `flags = 1` (reset, no motion). The author's instruction is history in most passes and 5 to 10 % single frames. Lift and head are not in the `.qcal` set, but every block behind them is. Directions of the activations that carry "history minus current" had no variance in the Hessians, so GPTQ was free to put rounding error there; the blend logit (head channel 3) was never an output of any quality check | `tools/qcal/emu.py:395-405, 411`; `tools/qcal/collect.py:18`; `tools/qcal/gptq.py:23-32, 96`; `tools/calibrate_global.py:33`; `Context.txt` (calibration paragraph); QUANTIZATION §Q | FP8 only, and only with history: noise where history and current differ (misaligned reflections, and everywhere the previous output is lifted against the input), a noisy per-pixel blend weight that dithers between the new picture and the warped old one, possibly a level drift. Invisible in every single-frame test | Code: certain. Cause of the speckle: medium (inferred) | E1 offline (below). In game: `NR_FP16=1` with motion on at the canal; then FP8 with `NR_QCAL=0` (and `NR_GLOBAL_CALIB` naming a missing file). Speckle gone in FP16 but present in FP8: this finding |
| S2 | **History on surfaces whose vectors do not describe them.** Validity is the on-screen test only; a reflection, a translucent surface or a disocclusion keeps `valid = 1` and its history sample is another part of the picture. The per-pixel logit is the only rejection. The title's reflections are coarse blocks that change every frame (visible on the title's half of `split-canal-swimming.png`), so the blend mixes, pixel by pixel, a new block pattern with a displaced old one. This is the reference's behaviour too (`open-dlss/docs/frame.md` "What the flag does not cover") | `resample.cuh:98-105, 301-305` | Fine dithered pattern exactly where the input is unstable and the vectors are wrong: water. None in a single frame | Code: certain, and equal to the reference. Cause: medium. It is then the model, not the port | In game `LARP_COMPACT_NR_MOTION=0` (`run.ps1 -NoMotion`) at the canal: speckle gone means history is involved. If it stays with `NR_FP16=1` and motion on: this finding and not S1 |
| S3 | **Frame generation over a picture whose fine grain is new every frame.** The seed changes each frame (as in the reference), so the generated detail is not coherent in time unless the blend carries it; DLSS Frame Generation 2x then interpolates between two unrelated grain patterns | `engine.cu:344`; `host.rs:23866-23895` | Shimmering, half-contrast grain on every second shown frame; a screenshot may be a generated frame | Code: certain. Cause: low to medium | Same place with frame generation off |
| S4 | **Motion vectors are sampled bilinearly** from the 1120×624 field; the Vulkan reference fetches the nearest texel (`nr_common.glsl:72-81`) | `kernels.cuh:53-65` | In-between vectors in a one to two pixel band at depth edges: thin halos there. Not a pattern inside a water surface | Code: certain. Cause of the speckle: low | Offline: nearest fetch against bilinear on a frame pair of `pair_000000001950/` with its `motion.npy` |
| S5 | **The sign of the vectors was never confirmed in motion.** By derivation it is right: the host hands the same texture and scale to DLSS as `MV.Scale` (`dlss.rs:3799-3800, 4005-4006`), DLSS takes render pixels from a pixel to where it was, the host divides by the render size (`compactnr.rs:1144-1146`), the engine adds the UV offset (`resample.cuh:100`). The only test so far compared stills, where both signs look alike | `compactnr.rs:1136-1146` | Wrong sign: history displaced by twice the motion on everything that moves, nothing wrong at rest | Derivation: high. Empirical: none | `LARP_COMPACT_NR_MOTION=flip` against the default while the camera pans, not in a still; or the offline check of `open-dlss/docs/frame.md` (reproject frame N-1 with frame N's vectors, compare errors for both signs) on dumped data once vectors can be dumped |
| S6 | **One slot between submit and present.** If the title submitted the next frame's dispatch list before presenting the current frame, `SUBMITTED` would be overwritten and the present would get the next frame's vectors. The ring of four keeps the texture contents right; only the pairing is at risk. The title's call order makes this unlikely, and the log shows one dispatch per present | `compactnr.rs:306-309, 457-472, 1043` | Vectors one frame early: slight misalignment in accelerating motion | Code: certain that there is one slot. That it happens: low (inferred) | Log a counter of `SUBMITTED` overwrites in `submitted` |

### 3.2 The brightening, washed-out picture, lifted shadows

| # | Finding | Where | Symptom | Confidence | Cheapest confirming experiment |
|---|---|---|---|---|---|
| B1 | **The model itself lifts shadows and midtones and lowers highlights, without history and in FP16.** Measured for this audit on existing files (section 4): +8 to +12 codes in the bins below 128, -3 above, on the twelve offline FP16 outputs. The step across the seam of the split screenshots has the same sign and shape per bin. The "5 to 7 codes" quoted against the screenshots is a frame mean | The checkpoint; `resample.cuh:310` (divisor 2, twice the residual of NVIDIA's model by the author's own description); controls style 2 | Brighter, flatter picture, shadows lifted, everywhere, with or without history | High that it is most of the effect | The PyTorch reference on the dumped in-game input (the other track of this round). In game: `LARP_COMPACT_NR_MOTION=0` gives the same seam step |
| B2 | **What the level does over many frames with history is unknown in both precisions.** The blend is a convex mix, so it cannot push the level beyond what the network outputs; but the network's own answer when channels 7–9 hold an already lifted picture was never run, and in FP8 that regime is uncalibrated (S1) | `resample.cuh:122-123, 310-311` | A lift that grows over the first frames after a reset and settles higher than the single-frame one; stronger in FP8 if S1 holds | Open | E1 |
| B3 | **No post-style operator and no intensity control.** NVIDIA's pipeline, as reproduced by OpenDLSS, applies a style operator after the blend when style is not 0 (for style 2: saturation -15 %) and divides the head by 4. The PyTorch reference does neither, and the engine follows the reference. Intensity is fixed in the weight file; `NrFrame` has no field for it although MODEL §M4 calls it tunable | `open-dlss/demo/shaders/nr_composite.comp:295-314, 362, 373-380`; `model_compact_te.py:327`; `nr.h:21-34` | By design: twice the residual of the original model. Not a brightening by itself | Code: certain. A cause: low | Re-export the weight file with divisor 4 and look (the header field is `divisor`, `export.py:33, 46`) |
| B4 | **Feedback through the host**: the network's output is written into the title's own picture (`compactnr.rs:1196`). If the title read that texture again for its next frame, the lift would compound. Nothing in the code shows it does | `compactnr.rs:1193-1196` | A lift that grows with time, on the network's half only in split mode | Low (inferred, no evidence) | `LARP_COMPACT_NR_DUMP` with the split on: a seam at the middle of a dumped `-input.bmp` proves it; no seam rules it out |
| B5 | **Gamma mismatch**: not found. The host copies the codes of formats 27 to 29 unchanged, the adapter and the engine use them as display codes, as the reference does with `jpg / 255`; the swap chain is `R8G8B8A8_UNORM` for these formats (`host.rs:21058-21060`) | `compactnr.rs:1071-1078`; `vodka_bridge.cpp:302, 315` | — | Ruled out from the code, unless the title writes linear values into an 8-bit target, which the correct look of the title's half contradicts | — |
| B6 | **Repeated 8-bit rounding in the feedback**: not present. The history is the FP16 blended value (`resample.cuh:312-317`); only the output is rounded | | — | Ruled out | — |

### 3.3 Experiments, cheapest first

- **E1, offline, no game** (the one that separates most): a still frame through the engine for 30 frames with
  history and zero motion (as `NR_PROFILE` does: a 1×1 zero motion field, `engine.cu:1856-1864`; or `smoke.py`
  with a real picture, `flags = NR_MOTION` after the first), then the same with a constant fractional motion.
  Record per frame the mean level by luminance bin and the high-frequency energy, for FP8, `NR_FP16=1`, and FP8
  with `NR_QCAL=0`. Outcomes: FP8 drifts or grows grain and FP16 does not: S1. Both settle at a higher lift than
  frame 1: B2 is the model. Nothing changes: the cause is in the game's inputs (S2, S3).
- **E2, in game**: `-NoMotion` at the canal. Speckle and extra lift gone: history. Unchanged: not the history
  path at all (then the offline triage, which saw no speckle in a single frame, has to be redone on a dumped
  input instead of a screenshot crop).
- **E3, in game**: `NR_FP16=1` with motion on. Separates S1 from S2.
- **E4, in game**: FP8 with `NR_QCAL=0`.
- **E5**: frame generation off (S3). **E6**: dump with the split on (B4). **E7**: `flip` while panning (S5).
- A reference run with history needs data the host does not write today: the motion vectors of the dumped frame
  and the frame before it, or an engine-side dump of `warped_` and the head's logit.

## 4. Measurements made for this audit

CPU only, on files already on disk. **Not entered in the ledger** (this audit was to write only this report):
whoever merges the round should add them or redo them.

- Offline lift by input luminance bin, output minus input (mean of R, G, B), twelve frames,
  `native/out/examples_round2/{reference_fp16,new}/*_curr_output.png` against
  `pair_000000001950/<pair>/curr.jpg` resized to 1920×1080 with bicubic (the tool that made the outputs may have
  resized differently, so a fraction of a code of error), no history:

  | Output set | Frame mean | Input 0–32 | 32–64 | 64–128 | 128–255 |
  |---|---|---|---|---|---|
  | `reference_fp16` | +9.0 (4.5 to 12.0) | +9.2 (4.8 to 13.1) | +11.1 (7.9 to 19.0) | +10.9 (3.9 to 15.7) | -3.2 (-17.9 to 5.7) |
  | `new` (FP8, round 2) | +8.1 (3.7 to 11.0) | +7.6 (4.0 to 10.9) | +10.4 (7.2 to 17.9) | +11.7 (6.7 to 15.8) | -1.6 (-14.1 to 5.6) |

- Step across the seam of the split pictures: five columns each side of the middle, per row, median over the rows
  whose left side falls in the bin (R, G, B). Scene content is in it; the user's screenshots are scaled
  (1920×1200 window), so this is rough:

  | Picture | 0–32 | 32–64 | 64–128 | 128–255 |
  |---|---|---|---|---|
  | `user_report/split-canal-swimming.png` | +7.8 +7.6 +7.4 | +5.6 +5.9 +3.8 | +4.4 +3.8 +3.2 | (16 rows) |
  | `user_report/split-canal-standing.png` | +5.0 +2.8 +0.8 | +18.6 +15.0 +9.4 | +17.0 +18.0 +20.4 | +8.4 +6.2 +10.0 |
  | `user_report/split-yard.png` | +2.3 +1.6 +1.1 | +10.8 +9.4 +7.0 | +22.4 +26.8 +28.1 | -0.8 -2.6 +4.6 |
  | `island-road-split-…png` | — | +22.6 +29.4 +39.5 | +9.5 +17.0 +21.1 | -3.1 -2.6 +3.4 |
  | `downtown-a-split-…png` | — | +9.0 +3.6 +1.2 | +14.6 +16.6 +22.0 | -8.6 -11.5 -7.0 |
  | `downtown-b-split-…png` | — | +5.2 +3.6 +7.2 | +5.8 +4.8 +9.4 | -5.2 -3.8 +8.8 |

  Reading: same sign and shape as offline (dark and mid up, bright down). Some midtone bins in game are about
  twice the offline bin means, within the offline per-frame range on the swimming picture and above it on three
  others. That leaves room for a history contribution (B2) but does not show one.

## 5. Checked and found consistent with the reference

| Point | Engine or host | Reference |
|---|---|---|
| What is kept as previous | Blended, clamped output in FP16, not rounded to 8 bits (`resample.cuh:312-317`) | `compare.py:120` (`previous = result.half()`); `nr_composite.comp:370-371` |
| Colour encoding of the history | Same display code space as the input, no conversion | `frame.md` "Lanes 7-9 are the same transform applied to the reprojected previous output" |
| Warp direction and units | `previous = current + motion`, UV times picture size, y down (`resample.cuh:100`; `nr.h:36-37`) | `nr_common.glsl:77-81` |
| Motion field smaller than the picture | Sampled at the pixel centre scaled to the field (`kernels.cuh:54-55`) | `nr_common.glsl:72-75` (nearest; see S4) |
| Half-texel convention | Pixel centres at integers in the warp, at +0.5 in the motion lookup; taps clamped to the picture | `nr_common.glsl:93-104`, the same filter in +0.5 coordinates |
| Filter | Five-tap Catmull-Rom, bilinear middle taps, normalised, unclamped (`resample.cuh:55-71`) | `nr_common.glsl:92-117`, identical weights |
| Validity | Previous position on screen; else the current colour stands in and the weight is 0 (`resample.cuh:96-105, 301-305`) | `velocity_unpack.comp:415-416`; `nr_preprocess.comp:174-179`; `compare.py:110-112` |
| No disocclusion test | Left to the logit | `frame.md` says the same of the reference |
| First frame, reset | No history lanes (current colour), no blend (`engine.cu:344`) | `model_compact_te.py:296, 331-334`; `nr_pass.cpp:335` |
| Blend weight | `clamp(sigmoid(logit) * blend_scale, 0, 1)`, multiplier 1 (`resample.cuh:303-304`) | `model_compact_te.py:333`; `nr_composite.comp:365-366` |
| Blend | `lerp(neural, warped previous, weight)`, clamped, with the same warped value that fed the network | `model_compact_te.py:334` |
| `blend_scale` | From the checkpoint, 0.767, checked in (0, 1] (`engine.cu:400-408`) | `model_compact_te.py:266`; MODEL.md gives 0.7671 |
| Neural | `clamp(input + head / divisor)`, divisor 2 from the file (`resample.cuh:310`) | `model_compact_te.py:327` |
| Noise | Standard normal by Box-Muller, three per padded pixel, new seed each frame, good hash (`kernels.cuh:34-44`, `resample.cuh:111-118`) | `model_compact_te.py:301` (`randn_like` per call); `nr_pass.cpp:336` (seed is the frame count); `compare.py:69-86` reproduces the engine's generator |
| Controls | `(style/128, tone, 1, skin, structure, 0)` with style 2 from the checkpoint (`export.py:30-32`) | `model_compact_te.py:210-219, 302-303` |
| Feature layout | noise, 1, `(colour - 0.5) / 8`, `(history - 0.5) / 8`, controls | `model_compact_te.py:303` |
| Padding | Mirror of the source position for colour, history and warp | `model_compact_te.py:30-33, 298-300` |
| FP8 against FP16 on this path | Same warp and compose code; history lanes get two E4M3 terms like the colour (`features16.cuh:41-54`) | — |
| Earlier validation | The FP16 route was compared with PyTorch on four frames with reset, motion, reset (NATIVE §N2: mean 0.03 to 0.04, maximum 1 code). That test is a synthetic gradient with a whole-pixel motion and the separate kernels of the time; the fused FP8 route and a fractional motion were never compared | |
| Channel order | R, G, B = bytes 0, 1, 2 of `R8G8B8A8`; BGRA formats are refused by the host (`compactnr.rs:1076`); the dump swaps for BMP only (`:646`) | |
| Motion scale | `vectors_scale / render size`, 1.0 / (1120, 624) in the user's session; a scale of 0 means 1 as in the DLSS path (`compactnr.rs:1144-1146`) | |
| Jitter | `vectors_jittered = false` in the log; the picture is the upscaled one, not jittered | |
| Motion texture region | `used = render` (or the upscale size when the vectors are at output size), capped to the texture (`compactnr.rs:440, 1094`) | |
| Ring of four | Each dispatch copies into its own texture inside the title's list; the present names the texture its inputs name and holds it until the lists ran (`compactnr.rs:436, 1098`) | |
| Reset | The title's flag, a dispatch no present took, any present not given, a new engine (`compactnr.rs:467, 1016, 1141`) | |
| Presents not given during play | None in the user's session (log counters) | |
| Split mode | The network always takes the whole title picture; only the copy back is cut (`compactnr.rs:1110, 1171-1172`). The engine's history is the full picture in both modes | |
| Adapter | Bit-exact copies, RG16F unpacked to floats, the frame ordered on one stream behind the input fence (`vodka_bridge.cpp:329-367`) | |
