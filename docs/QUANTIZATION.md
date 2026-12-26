# Quantization and calibration

## Q1. Why

The checkpoint was trained in FP16. V1 runs in FP8 E4M3, so the weights and activations must be quantized after
training. V2 runs in FP16 and needs scales only, for its INT8 products (§Q6).

## Q2. Method for V1

Two things were asked for at different points; both stand:

1. **Calibration** of every layer, end to end, on the dataset of §Q3. This includes the FP8 depthwise
   convolutions. Accumulation is FP16.
2. **QAT** set up for the exact instruction V1 executes (KERNELS §K2), so that the trained weights fit the
   kernel's number format and memory layout from the start.

Do not over-engineer this to match the FP16 model numerically. The goal is the right format at full speed with an
output that looks the same (§Q5).

The residual stream follows the original engine. It is believed to be FP8 there. If FP8 residuals prove unstable,
use FP16 residuals (§O6).

For reference, the PyTorch model does inference-time FP8 through NVIDIA Transformer Engine:
`Float8CurrentScaling(E4M3)` for `fp8` and `MXFP8BlockScaling` for `mxfp8`, with rows padded to a multiple of 32.

## Q3. Dataset

`pair_000000001950/`: 150 folders, each with:

| File | Content |
|---|---|
| `prev.jpg` | previous frame |
| `curr.jpg` | current frame |
| `motion.npy` | motion vectors, `float16`, shape `(H, W, 2)` |

Measured on `pair_000000000900`: the frames are **3840×2160** and the motion array is `(2160, 3840, 2)` with values
between about −32 and +46, which looks like pixel units. The brief said the frames were 1440p; they are not, at
least in that pair. The unit, sign convention and channel order of the motion vectors are unverified: §O8.

The author considers 150 pairs enough. Ask for more only with evidence that they are not.

## Q4. Calibration procedure

For each pair:

1. Run the model on `prev.jpg` alone, with no history. The result is the "enhanced previous" frame.
2. Warp the enhanced previous frame to the current frame with `motion.npy`, the way the Vulkan implementation
   does: a five-tap Catmull-Rom filter (four axis taps plus the centre, using the bilinear-weight trick), clamped
   to the valid rectangle. If the motion array is not the size of the frame, scale it to match, as that
   implementation does. See OpenDLSS `docs/frame.md`.
3. Run the model on `curr.jpg` with the warped frame as history. **This pass is the one used for calibration.**

Coverage:

- 5 to 10 % of samples are single frame in, single frame out, with no temporal history.
- Calibrate at 1280×720, 1920×1080 and 2560×1440, resizing the source frames and rescaling the motion vectors
  accordingly.

## Q5. Acceptance criteria

- Output MSE against the FP16 model around **0.01** is acceptable. Small errors overall, and small errors in the
  absolute maximum, are expected and allowed. **As a test this bullet is replaced by §Q8**: the engine with its
  global blocks left out scores 3.2e-3 to 7.7e-3 and would pass it.
- Always produce example frames (FP16 output next to quantized output) and give them to the user, so the result
  can be checked by eye. A number alone is not a sign-off.
- Check several frames, not one, to confirm nothing is broken: no NaNs, no blocks, no colour shift.

## Q6. INT8 for V2

The RTX 30 runs INT8 products (KERNELS §K9) in every stage where that is measurably faster than FP16 and passes the gate: all but the 64-channel
level (0.03 ms on machine A, most of the error, FAIL on colour bars). FP16 stays the way back, stage by stage (`NR_INT8`).

- **Only scales are calibrated**: `python tools/qcal/int8cal.py <weights> <pairs>` writes `<weights>.i8cal` (40 s): a step per input channel, the
  largest value on 32 frames times a room of 1.2 to 3. The room is what matters: with the clip at the peak the error on a game outside the
  calibration was nine times larger. The weights are rounded at load from the shipped ones, a scale per row.
- Against FP16 at 1080p: MSE 1.7e-5 to 2.4e-5 on real frames, where FP8 has 0.95e-4 to 1.4e-4; 0.4 codes lighter on the sequences, about 1 in
  bright areas. The gate's verdict is WORSE, because it compares shifts with the FP8 path's:
  `gate.py <dll> --no-fp16-check --env NR_FP16=1,NR_INT8=111`.

## Q7. What is in place without QAT (2026-12-22)

Post-training only, on the distilled checkpoint as it is (NATIVE §N9 to §N11, DECISIONS §D17 to §D19):

- Weights: one E4M3 term per block weight at a power-of-two scale per tensor, rounded by GPTQ against the second
  moments of each layer's input on 64 calibration frames (`tools/qcal/`, file `<weights>.qcal`). Two terms remain
  in the lift, the head and the down and up linears.
- Activations: every operand of an MMA is rounded to E4M3 on its way in; the state is E4M3 from 64 channels up
  and FP16 at 32 channels and 1024 channels; the full-resolution skip is E4M3.
- Result on real frames at 1080p: MSE 6.9e-5 to 4.0e-4 against FP16 on twelve frames that were not calibrated
  on, mean shift −0.1 to −2.0 codes. The procedure of §Q4 (history pass, three resolutions) was not followed:
  calibration is single-frame at 1080p.
- What QAT would still buy: the remaining mean shift (the network's response to operand rounding noise), and
  one-term lift, head, down and up linears.

## Q8. The quality gate (2026-12-22)

`tools/quality/gate.py <candidate.dll> [--quick] [--env A=1,B=2] [--intensity F]` (usage: `docs/quality-gate.md`;
measurements behind the rule: `docs/reports/round3/gate.md`). It runs the candidate's FP8 path over the two in-game
sequences with history (`native/out/seq/seq-004102`, `seq-003135`) and the six real frames, and in full mode ten
synthetic images and the six frames at three other sizes; it compares with cached references of a base DLL (its
FP16 output and its own FP8 output, `native/out/quality_cache/`), and checks that the candidate's FP16 path is
bit-identical to the base's. It takes `tools/gpu.lock` itself: do not wrap it in `gpu.sh`. 15 to 25 s of card
time in quick mode, 45 to 55 s in full mode.

- **PASS / WORSE / FAIL**, exit code 0 / 1 / 2. WORSE: mean MSE against FP16 above the base ×1.03 (×1.06 for the
  single-frame sets), worst frame above ×1.15 (×1.20), signed error +0.15 code, plus rules on lift per luma bin,
  grain, error flicker, worst tile, drift, and a tile or a row whose error rose above the base's at the same
  place. FAIL: a crash, a changed FP16 path, or on any frame MSE above 2e-3, mean signed error beyond 5 codes, a
  pixel off by more than 128 codes, a tile above 5e-2, or error growing with history.
- The thresholds come from what an equivalent computation moves (another rounding: ×0.97 to ×1.02 per set;
  another noise draw: 1.1 % on the sequences, up to 10.8 % on a six-frame set). Two runs of one DLL are
  bit-identical.
- Known states: the base without `.qcal` ×2.3 to ×3.5 (WORSE), the DLL of before round two ×2.8 to ×3.7 (WORSE),
  global blocks left out ×20 to ×100 (FAIL).
- **What it does not see**: other content than two daylight water captures of one game; history beyond 60
  frames, resets, wrong vectors; frame generation and the host's path; other cards' images; a 16×16 block 20
  codes off passes. The example frames for the user's eye (§Q5, second bullet) stay required.

## Q9. Weights trained for FP8 (2026-12-24)

§Q2 planned QAT by the model's author; nr-dropin has such a checkpoint, `qat_v5_step100` ("a short training with
simulated FP8 rounding", REFERENCES §R6), and this engine runs it (`tools/dropin_pack.py`, NATIVE §N16). Quick gate, all
against the FP16 output of the original model: MSE 2.15e-4 / 1.61e-4 / 9.68e-5 on seq-004102 / seq-003135 / the six frames,
against 1.19e-4 / 7.66e-5 / 1.59e-4 for the calibrated rounding of §Q7; brighter than FP16 by 1.45 and 1.91 codes on the
sequences (calibrated: 0.34 and 0.11), no darkening on the six (−0.11 against −1.15); fine grain 1.30 / 1.17 / 2.99 times the
input's (FP16 1.29 / 1.14 / 2.57, calibrated 1.38 / 1.23 / 3.77); error flicker 1.62 and 1.37 codes (1.79 and 1.56). Plain
nearest rounding of the original with the same single term: 8.4e-4 / 7.8e-4 / 6.3e-4. The same weights on the FP16 path are
further from the original than on the FP8 path (2.9e-4 / 4.3e-4 / 1.5e-4): they are made for FP8 only.

They were trained for nr-dropin's rounding points, not this engine's, and were not measured in nr-dropin's engine on our
sequences. DECISIONS §D29: the calibrated rounding stays the default; these weights are a supported second file.

They also run two stages on nr-dropin's own FP8 kernels (`NR_PTX8`, NATIVE §N18) with the gate's PASS; the original model
does not (those kernels have no weight scale: FAIL in the global blocks, WORSE at 512 channels).
