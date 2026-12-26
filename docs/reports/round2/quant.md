# Swarm round 2 report: quantization (calibrated E4M3 rounding, then speed)

Stage owner: agent `quant`. Sandbox: `swarm/r2/quant/`. Date: 2026-12-22.
All numbers: RTX 5060 Laptop GPU (SM 12.0), driver 621.47, DWConv model (`model_dwconv.fp16`), 1920x1080, V1 FP8
path, four-image DLL (`native/out/compact_nr.dll`) unless stated, every GPU run through the lock.
Timing: `smoke.py --frames 24`, GPU median, base and new interleaved. Quality: one fresh engine per frame, no
history (`tools/runset.py`, same protocol as `tools/run_frame.py`), 8-bit output against the FP16 reference
(`compact_nr_before_swarm.dll` with `NR_FP16=1`; the six test references are the files of
`native/out/examples_swarm/reference_fp16/`, reproduced bit for bit here before making the others).

## Result

| | Base DLL of this round | This copy, default path |
|---|---|---|
| Whole frame, 1080p graph, five interleaved pairs | 10.692, 10.693, 10.673, 10.677, 10.679 ms (median 10.68) | 10.317, 10.287, 10.296, 10.287, 10.296 ms (median **10.30**) |
| 1280x720, 12 frames, one pair | 5.743 ms | 5.510 ms |
| 2560x1440, 8 frames, one pair | 17.835 ms | 17.252 ms |
| Six test frames: MSE / mean abs / mean signed / signed where the reference is below 32 | 2.68e-4 / 3.37 / -2.14 / -2.84 | **1.74e-4 / 2.46 / -1.17 / -1.49** |
| Six more held-out frames | 3.17e-4 / 3.36 / -2.01 / -1.57 | **1.82e-4 / 2.39 / -0.67 / -1.15** |
| Six calibration frames | 4.54e-4 / 4.01 / -0.59 / -2.12 | **2.88e-4 / 3.12 / -0.27 / -1.02** |
| Ten synthetic or altered images (nothing like them in the calibration) | 2.38e-4 / 2.94 / -1.15 / -1.73 | **1.50e-4 / 2.19 / -0.46 / -0.94** |

- **0.38 ms off the frame** (10.68 to 10.30 ms) with **35 % less MSE** and **about half of the darkening gone**,
  at zero run-time cost: every second E4M3 term that the engine could switch off is off (the 32-channel blocks
  and the down and up linears), and every weight tensor of the blocks is rounded with calibration.
- The darkening is **not** removed entirely: -1.17 codes remain on the test frames (-2.14 before). What is left
  does not come from the weights. It is the network's answer to the rounding *noise* of its operands (below), and
  no rounding of weights takes it away. A least-squares refit of the weights does bring the mean to zero on game
  footage (-0.23 on the test frames) but pays for it on synthetic patterns; it is delivered as an optional file,
  not as the default (section "Refit").
- Without the calibration file the DLL is bit-identical to the base DLL (checked on the six test frames), and so is
  `NR_QCAL=0`. `NR_FP16=1` is bit-identical to the base DLL's FP16 path (the file is not read there).

## What changed

### 1. Calibrated rounding for every block tensor (GPTQ), `tools/gptq.py`

Round one fixed the 1024-channel weights with a diagonal rule (mean and variance per input channel). This is the
full version of the same idea, for all 240 weight matrices of the 30 blocks and the 10 down and up linears: the
weights of a row are rounded one after the other, and the rounding error of each is compensated on the weights not
yet rounded, through the second moments E[x x^T] of the layer's input (GPTQ; Cholesky form, damping 1 % of the
mean diagonal). E[x x^T] is not centred, so the fixed offset sum(e_k mean_k) of round one is part of what is
minimized, together with everything correlated.

- Statistics: `tools/collect.py` runs 64 calibration frames (1080p, `curr.jpg` of every second pair, minus the
  test and held-out sets: `tools/frames.py`) through a PyTorch emulation of the V1 path (`tools/emu.py`) and
  accumulates E[x x^T] of the *rounded* operand of every linear layer, in float64.
- Proxy loss (sum over layers of the output error on the calibration inputs): 419 with round to nearest, 11.8 with
  GPTQ. Per layer the gain is 2 to 280 times (`q/gptq_allrs.log`).
- The engine does not learn a new format. `tools/gptq.py` writes FP16 tensors that lie exactly on the E4M3 grid at
  the engine's own power-of-two scale, and the engine uses them as the *source* of its existing packing kernels
  (`pack_e4m3`, `pack_e4m3_fm`, `repack_units`, `pack_table32`, `quantize_host`): rounding to nearest of a value
  on the grid gives that value, whatever the layout. Weight layouts can change without touching the file.

### 2. The engine reads `<weights>.qcal` (`native/engine.cu`, weight packing only)

- `load_calibrated`: reads `NR_QCAL=<path>`, or `<weights>.qcal` when it exists (`NR_QCAL=0`: off). Header
  `CNRQCAL`, version, tensor count, then the term counts the file was made for (`NR_FP8_TERMS`,
  `NR_ONEPASS_TERMS`, `NR_RS_TERMS`; negative: leave the default); then records as in the model file (name, count,
  FP16 data). A tensor whose name or size does not match the model is an error. The environment variables still
  override the header.
- `calibrated(name, fallback)` and `calibrated_grouped(...)` give the source of every E4M3 packing in `layer()`,
  `prepare_layers()` (head and lift tables of the one-pass kernels) and `prepare_resample()`. For the global
  blocks a calibrated tensor goes through `quantize(..., permute = true, 1)` (the layout of
  `NR_GLOBAL_NEAREST`), otherwise `quantize_global` and the `.gcal` file as before.
- `release_calibrated`: the tensors are only read while the weights are packed; their device memory (223 MB) is
  freed before the first frame.
- No kernel body is touched. The FP16 path, the older images and the engine without the file are unchanged.
- `engine.diff` is the diff against `swarm/r2/base/native/engine.cu` (183 lines, 124 added lines);
  `tools/patch_engine.py` is the byte-preserving script that produced it from the base file (Latin-1, CRLF kept:
  1730 CRLF line ends, no bare LF).

### 3. Second terms dropped (the speed)

With calibrated weights one E4M3 term is enough everywhere the engine has a switch:

| Setting (six test frames, engine) | MSE | Mean signed | 1080p |
|---|---|---|---|
| Base: two terms in `first`, `encoder.0`, `decoder.0` (contract, value, project) and in the down and up linears | 2.68e-4 | -2.14 | 10.68 ms |
| Base DLL with `NR_FP8_TERMS=0 NR_ONEPASS_TERMS=111` (one term, round to nearest) | 6.16e-4 | -2.34 | not timed |
| GPTQ on the tensors that have one term today, term counts unchanged (`--set one`) | 1.69e-4 | -1.20 | not timed (the base's kernels) |
| GPTQ on every block tensor, one term in all blocks (`--set all`) | 1.67e-4 | -1.12 | 10.47, 10.48, 10.47, 10.56, 10.47, 10.50 ms (and 10.67 once) |
| ... and round-to-nearest one-term down and up linears (`NR_RS_TERMS=0`) | 1.92e-4 | -1.31 | 10.28, 10.35, 10.30 ms |
| **GPTQ also on the down and up linears, one term there too (`--set all+rs`, the default file)** | **1.74e-4** | **-1.17** | **10.30 ms** |

- Blocks: 0.2 ms, as round one measured for `NR_FP8_TERMS=0`; with GPTQ it costs nothing (1.67e-4 against 1.69e-4).
- Down and up linears: another 0.17 ms for 0.07e-4 of MSE. Round one found that these need two terms (1.27e-3
  with one); with GPTQ they do not.
- Still two terms, because the term count is in the kernel body and not mine to change: the lift in `first`
  (12 MMAs per 16 pixels), the head in `last` (4), and the two-term *operand* of the level-0 down linear
  (`pool_down_e4<32, 2, ...>`, 0.117 ms for the node).

## Quality per frame (engine, 8-bit codes; MSE on a 0 to 1 scale)

"signed, ref < 32": mean signed difference over the samples whose reference value is below 32 codes (the
near-black areas). `base`: `compact_nr_base.dll`. `new`: this copy with its default file.
Held-out: `test` (the six frames of the task) and `heldout` (six more), never used for calibration. `calibrate`:
six of the 64 calibration frames. `synthetic`: `ood_*` and `unseen_*` under `q/ood/` (the smoke test pattern, a
negative, gamma 0.4, a quarter of the brightness with swapped channels, uniform noise, colour bars with a
checkerboard, 8x8 random blocks, 2.5 times the contrast, posterized to 8 levels).

### test

| Frame | base: MSE | abs | signed | signed, ref < 32 | new: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|
| 01950 | 3.48e-04 | 3.70 | -1.87 | -3.68 | 2.54e-04 | 3.22 | -1.73 | -2.44 |
| 24900 | 2.75e-04 | 3.46 | -2.91 | -2.65 | 9.12e-05 | 1.82 | -0.85 | -1.16 |
| 47250 | 3.33e-04 | 3.71 | -1.28 | -3.01 | 2.86e-04 | 2.99 | -0.46 | -1.26 |
| 70650 | 2.47e-04 | 3.02 | -1.27 | -1.92 | 2.13e-04 | 2.64 | -0.93 | -0.95 |
| 93600 | 2.14e-04 | 3.49 | -3.47 | -3.55 | 1.06e-04 | 2.19 | -2.06 | -1.98 |
| pair_000000116850 | 1.93e-04 | 2.87 | -2.03 | -2.25 | 9.11e-05 | 1.91 | -1.01 | -1.16 |
| mean | **2.68e-04** | **3.37** | **-2.14** | **-2.84** | **1.74e-04** | **2.46** | **-1.17** | **-1.49** |

### heldout

| Frame | base: MSE | abs | signed | signed, ref < 32 | new: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|
| 10200 | 5.22e-04 | 4.61 | -2.62 | -1.27 | 1.81e-04 | 2.59 | -0.85 | -1.57 |
| 32850 | 3.45e-04 | 3.56 | -2.55 | -1.81 | 1.42e-04 | 2.27 | -0.96 | -0.91 |
| 55500 | 1.84e-04 | 2.39 | -1.06 | -0.53 | 1.29e-04 | 2.10 | -0.79 | -0.52 |
| 79200 | 2.44e-04 | 3.08 | -2.34 | -1.42 | 8.43e-05 | 1.86 | -0.69 | -1.09 |
| pair_000000102000 | 1.68e-04 | 2.62 | -2.17 | -2.14 | 6.17e-05 | 1.47 | -0.65 | -0.71 |
| pair_000000124800 | 4.40e-04 | 3.93 | -1.30 | -2.27 | 4.92e-04 | 4.06 | -0.10 | -2.08 |
| mean | **3.17e-04** | **3.36** | **-2.01** | **-1.57** | **1.82e-04** | **2.39** | **-0.67** | **-1.15** |

### calibrate

| Frame | base: MSE | abs | signed | signed, ref < 32 | new: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|
| 03750 | 5.06e-04 | 4.40 | -0.42 | -3.14 | 3.25e-04 | 3.65 | -0.30 | -1.82 |
| 23850 | 2.94e-04 | 3.12 | +0.10 | -0.91 | 2.73e-04 | 2.99 | +0.62 | +0.01 |
| 49050 | 9.43e-04 | 6.12 | +1.20 | -1.23 | 5.40e-04 | 4.47 | +0.23 | -0.94 |
| 69600 | 2.24e-04 | 2.78 | -0.80 | -1.40 | 1.25e-04 | 2.01 | -0.35 | +0.46 |
| 95400 | 3.94e-04 | 3.82 | -1.94 | -3.29 | 2.37e-04 | 2.78 | -1.09 | -2.13 |
| pair_000000115800 | 3.61e-04 | 3.81 | -1.68 | -2.73 | 2.30e-04 | 2.79 | -0.70 | -1.72 |
| mean | **4.54e-04** | **4.01** | **-0.59** | **-2.12** | **2.88e-04** | **3.12** | **-0.27** | **-1.02** |

### synthetic

| Frame | base: MSE | abs | signed | signed, ref < 32 | new: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|
| ood_dark | 1.58e-04 | 2.68 | -2.19 | -2.44 | 6.19e-05 | 1.54 | -0.65 | -0.74 |
| ood_gamma04 | 2.33e-04 | 2.86 | +0.46 | -0.83 | 2.07e-04 | 2.65 | -0.26 | -1.46 |
| ood_negative | 2.44e-04 | 2.92 | -2.15 | -3.40 | 2.84e-04 | 3.03 | +0.42 | -4.80 |
| ood_noise | 4.66e-05 | 1.32 | -0.13 | -0.38 | 3.79e-05 | 1.17 | +0.34 | +0.69 |
| ood_scene | 3.94e-04 | 3.75 | -0.00 | -3.73 | 2.00e-04 | 2.67 | -1.13 | -1.73 |
| ood_swapped | 2.49e-04 | 3.25 | -2.66 | -2.82 | 1.47e-04 | 2.44 | -1.81 | -1.75 |
| unseen_bars | 5.07e-04 | 4.48 | -1.09 | -0.90 | 3.01e-04 | 3.30 | -0.47 | +0.25 |
| unseen_blocks | 2.13e-04 | 2.92 | -0.41 | +1.57 | 6.26e-05 | 1.54 | +0.28 | +1.48 |
| unseen_contrast | 2.05e-04 | 2.87 | -1.47 | -2.18 | 1.33e-04 | 1.92 | -0.77 | -0.41 |
| unseen_poster | 1.26e-04 | 2.31 | -1.82 | -2.23 | 6.91e-05 | 1.59 | -0.59 | -0.95 |
| mean | **2.38e-04** | **2.94** | **-1.15** | **-1.73** | **1.50e-04** | **2.19** | **-0.46** | **-0.94** |

- 26 of 28 images have a lower MSE than the base; the two that do not are `ood_negative` (2.44e-4 to 2.84e-4) and
  pair 124800 (4.40e-4 to 4.92e-4). The worst frame goes from 9.43e-4 (pair 49050, base) to 5.40e-4.
- Looked at (`q/views_allrs/`): reference-left / new-right splits of pairs 1950, 47250, 93600 and the darkest
  384x384 crop of each with the signed differences amplified 16 times. No tile seams, no banding, no edge errors;
  the difference against the base is a smooth lift of the dark areas plus unstructured noise.

## Where the darkening comes from (and why half of it is still there)

`tools/emu.py` is a PyTorch model of the V1 path: every operand the engine rounds is rounded (inputs of all linear
layers, the E4M3 state of 64 to 512 channels, value field, Q, K, V, attention weights). It is not bit exact but
it tracks the engine: FP16 mode against the engine's FP16 output 0.02 codes mean absolute; with the GPTQ weights,
emulated 2.30e-4 / -1.86 against the engine's 2.31e-4 / -1.93 on pair 1950 and 8.78e-5 / -1.71 against
8.66e-5 / -1.73 on pair 93600. (With round-to-nearest global weights it is 1.4 to 1.8 codes darker than the base
engine, which is what round one measured for nearest against calibrated global rounding.)

Each cause alone, everything else FP16 (emulated, mean of pairs 1950 and 93600, global weights round to nearest):

| Rounded | MSE | Mean signed |
|---|---|---|
| Everything | 4.59e-4 | -4.26 |
| Weights only | 2.89e-4 | -3.00 |
| ... 32-channel blocks (the one-term tensors) | 4.5e-5 | -0.70 |
| ... 64 to 512 | 4.1e-5 | -0.39 |
| ... global blocks, round to nearest | 9.3e-5 | -2.07 |
| Activations only | 1.59e-4 | -1.73 |
| ... operand of the 32-channel blocks (the FP16 state rounded on its way into expand and value) | 8.7e-5 | -0.87 |
| ... E4M3 state of 64 to 512 | 1.9e-5 | -0.60 |
| ... hidden / value / convolution result at 32 channels | 0.5e-5 / 0.7e-5 / 1.3e-5 | -0.19 / -0.16 / -0.28 |
| ... every other activation, each | below 0.5e-5 | 0 to -0.10 |

- Every single cause darkens. The weight part is round one's mechanism and GPTQ removes it: with GPTQ the emulated
  total is 1.59e-4 / -1.79, the activation-only figure.
- The activation part is not an offset of the rounding itself (the mean rounding error of every operand is below
  1 % of its rms). It is noise of 2.6 % rms on every operand, and the network answers noise with a darker image.
- **No activation scale would help.** Magnitudes on the FP16 path (`tools/actstats.py`): state rms 0.4 to 4.6,
  maximum 74; 0.2 to 6 % of the values below 2^-6 (up to 17 % for SiLU outputs, which are zero for inputs below
  -4, and 14 % for attention operands), nothing near 448, and the relative rounding error is 0.019 to 0.029 everywhere: the three-bit mantissa.
- **No bias correction can be folded**: the model has no bias in any layer, and no constant feature after the lift.

## Refit (optional file `native/out/model_dwconv.fp16.refit.qcal`, not the default)

`tools/refit.py`: the layers that write the state stream are refitted by least squares, in network order, one
layer per pass: W = argmin |y - (W a + r)|^2 with a, r the layer's input and residual branch on the rounded path
(all earlier refits applied) and y the FP16 path's output; then GPTQ again with the same second moments. Layers:
contract and project of the six 32-channel blocks, `up.0`, the head.

| Engine, mean per set: MSE / signed | Test | Held-out | Calibration | Synthetic | Worst image |
|---|---|---|---|---|---|
| Base | 2.68e-4 / -2.14 | 3.17e-4 / -2.01 | 4.54e-4 / -0.59 | 2.38e-4 / -1.15 | 9.43e-4 |
| **Default file (GPTQ only)** | 1.74e-4 / -1.17 | 1.82e-4 / -0.67 | 2.88e-4 / -0.27 | **1.50e-4** / -0.46 | **5.40e-4** |
| Refit, 6 full frames, ridge 0.01 (first version) | **9.20e-5** / -0.26 | **1.34e-4** / -0.19 | 9.19e-5 / -0.03 | 6.22e-4 / -0.53 | 4.29e-3 (colour bars: over the bound) |
| Refit, 16 augmented crops, ridge 1 (**the optional file**) | 1.56e-4 / -0.23 | 1.88e-4 / +0.02 | 2.59e-4 / +0.49 | 2.10e-4 / -0.23 | 9.06e-4 (colour bars) |
| Head only, 24 augmented crops, ridge 0.01 | 1.56e-4 / -0.55 | 1.95e-4 / -0.13 | 2.91e-4 / +0.18 | 1.93e-4 / -0.39 | 6.51e-4 (colour bars) |

Per frame:

### test

| Frame | refit: MSE | abs | signed | signed, ref < 32 | head: MSE | abs | signed | signed, ref < 32 | first-refit: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 01950 | 1.70e-04 | 2.56 | -0.76 | -1.22 | 2.14e-04 | 2.81 | -1.02 | -1.52 | 9.81e-05 | 1.81 | -0.61 | -0.80 |
| 24900 | 8.81e-05 | 1.70 | +0.06 | +0.49 | 7.91e-05 | 1.59 | -0.28 | -0.40 | 7.31e-05 | 1.52 | -0.56 | -0.07 |
| 47250 | 2.97e-04 | 2.89 | +0.25 | +0.08 | 2.83e-04 | 2.97 | +0.09 | -0.43 | 1.53e-04 | 2.09 | +0.19 | +0.51 |
| 70650 | 2.38e-04 | 2.87 | -0.13 | +0.19 | 2.05e-04 | 2.58 | -0.54 | -0.19 | 1.46e-04 | 2.01 | -1.26 | -0.34 |
| 93600 | 6.08e-05 | 1.50 | -0.76 | -0.64 | 7.27e-05 | 1.67 | -1.24 | -1.13 | 2.54e-05 | 0.91 | +0.24 | +0.04 |
| pair_000000116850 | 8.27e-05 | 1.77 | -0.02 | +0.02 | 8.23e-05 | 1.70 | -0.29 | -0.25 | 5.63e-05 | 1.37 | +0.47 | +0.39 |
| mean | **1.56e-04** | **2.22** | **-0.23** | **-0.18** | **1.56e-04** | **2.22** | **-0.55** | **-0.66** | **9.20e-05** | **1.62** | **-0.26** | **-0.04** |

### heldout

| Frame | refit: MSE | abs | signed | signed, ref < 32 | head: MSE | abs | signed | signed, ref < 32 | first-refit: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10200 | 2.23e-04 | 2.86 | +0.27 | +0.16 | 2.13e-04 | 2.77 | -0.13 | -0.63 | 1.07e-04 | 2.00 | -0.18 | +0.29 |
| 32850 | 1.40e-04 | 2.24 | -0.51 | +0.57 | 1.75e-04 | 2.48 | -0.37 | +0.40 | 9.97e-05 | 1.94 | -0.83 | +0.04 |
| 55500 | 1.39e-04 | 2.12 | +0.04 | +0.77 | 1.37e-04 | 2.17 | -0.35 | +0.38 | 1.32e-04 | 2.02 | -1.19 | -0.41 |
| 79200 | 7.20e-05 | 1.73 | +0.32 | +0.79 | 8.15e-05 | 1.84 | +0.05 | -0.07 | 1.15e-04 | 2.27 | +1.87 | +1.11 |
| pair_000000102000 | 6.90e-05 | 1.55 | +0.14 | +0.34 | 7.10e-05 | 1.54 | -0.12 | -0.08 | 5.74e-05 | 1.31 | +0.07 | +0.09 |
| pair_000000124800 | 4.86e-04 | 3.60 | -0.15 | -0.41 | 4.93e-04 | 3.98 | +0.16 | -1.26 | 2.94e-04 | 3.11 | -0.86 | -1.63 |
| mean | **1.88e-04** | **2.35** | **+0.02** | **+0.37** | **1.95e-04** | **2.46** | **-0.13** | **-0.21** | **1.34e-04** | **2.11** | **-0.19** | **-0.09** |

### calibrate

| Frame | refit: MSE | abs | signed | signed, ref < 32 | head: MSE | abs | signed | signed, ref < 32 | first-refit: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 03750 | 3.46e-04 | 3.71 | +0.88 | -0.17 | 3.21e-04 | 3.62 | +0.24 | -0.43 | 9.25e-05 | 1.82 | -0.11 | +0.42 |
| 23850 | 2.38e-04 | 2.82 | +0.93 | +1.04 | 2.83e-04 | 3.06 | +0.98 | +0.78 | 1.40e-04 | 1.98 | -0.12 | +0.29 |
| 49050 | 4.50e-04 | 3.95 | +0.91 | +1.08 | 5.53e-04 | 4.47 | +0.49 | +0.64 | 1.23e-04 | 2.10 | -0.07 | +0.50 |
| 69600 | 1.61e-04 | 2.45 | -0.01 | +1.68 | 1.41e-04 | 2.27 | -0.14 | +1.41 | 7.22e-05 | 1.43 | -0.14 | +0.26 |
| 95400 | 1.89e-04 | 2.40 | -0.12 | -0.95 | 2.40e-04 | 2.70 | -0.36 | -1.30 | 3.75e-05 | 1.09 | +0.01 | -0.01 |
| pair_000000115800 | 1.71e-04 | 2.43 | +0.34 | +0.15 | 2.10e-04 | 2.56 | -0.12 | -0.86 | 8.57e-05 | 1.55 | +0.23 | -0.00 |
| mean | **2.59e-04** | **2.96** | **+0.49** | **+0.47** | **2.91e-04** | **3.11** | **+0.18** | **+0.04** | **9.19e-05** | **1.66** | **-0.03** | **+0.24** |

### synthetic

| Frame | refit: MSE | abs | signed | signed, ref < 32 | head: MSE | abs | signed | signed, ref < 32 | first-refit: MSE | abs | signed | signed, ref < 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ood_dark | 7.40e-05 | 1.71 | +0.17 | +0.15 | 6.99e-05 | 1.65 | +0.04 | -0.02 | 4.51e-05 | 1.28 | +0.67 | +0.48 |
| ood_gamma04 | 2.10e-04 | 2.73 | +1.15 | -0.86 | 2.09e-04 | 2.64 | -0.08 | -0.90 | 1.19e-04 | 1.98 | -0.18 | -0.05 |
| ood_negative | 1.89e-04 | 2.64 | -1.89 | +0.56 | 2.78e-04 | 3.02 | -0.66 | -5.82 | 1.39e-04 | 2.00 | -0.35 | -1.64 |
| ood_noise | 4.99e-05 | 1.40 | -0.50 | +0.16 | 6.71e-05 | 1.59 | -0.04 | +0.70 | 3.15e-04 | 3.71 | -1.29 | -3.70 |
| ood_scene | 1.41e-04 | 2.31 | -0.30 | +1.24 | 1.60e-04 | 2.56 | -1.22 | +0.35 | 5.61e-04 | 4.86 | +1.52 | +0.48 |
| ood_swapped | 1.26e-04 | 2.21 | -0.50 | -0.58 | 1.25e-04 | 2.22 | -0.98 | -0.93 | 6.63e-05 | 1.57 | +0.45 | +0.53 |
| unseen_bars | 9.06e-04 | 6.26 | -1.02 | +1.62 | 6.51e-04 | 5.20 | -0.19 | +1.29 | 4.29e-03 | 9.30 | -4.27 | -3.71 |
| unseen_blocks | 1.70e-04 | 2.53 | +0.12 | +2.65 | 1.43e-04 | 2.42 | -0.34 | +1.65 | 4.40e-04 | 4.24 | -0.68 | +1.67 |
| unseen_contrast | 1.52e-04 | 2.24 | +0.12 | +0.80 | 1.55e-04 | 2.20 | -0.10 | +0.43 | 1.88e-04 | 2.01 | -1.28 | -0.27 |
| unseen_poster | 7.96e-05 | 1.66 | +0.39 | +1.06 | 7.51e-05 | 1.64 | -0.30 | -0.33 | 5.36e-05 | 1.34 | +0.10 | +0.45 |
| mean | **2.10e-04** | **2.57** | **-0.23** | **+0.68** | **1.93e-04** | **2.51** | **-0.39** | **-0.36** | **6.22e-04** | **3.23** | **-0.53** | **-0.58** |

- On game footage the refit does what was asked: mean signed within +-1 code on every one of the 18 real
  frames with the optional file, and the first version cut the MSE by 2.4 to 2.9 on frames it never saw.
- It does not generalize to pictures unlike the calibration set. The correction is a linear function of the
  layer's features fitted where the footage lives; on colour bars and random blocks it extrapolates. Tried against
  that, all measured: augmenting the calibration crops (photometric changes, added noise, synthetic gradients and
  rectangles, noise blends), ridge from 0.01 to 10 times the mean diagonal, project layers only, the head only.
  Every variant moves along one trade-off: what it gains in mean on footage it loses on bars and blocks
  (head only, emulated, ridge 0.01 / 1 / 10: pair 1950 signed -0.87 / -1.17 / -1.40 from -1.60, colour bars MSE
  7.2e-4 / 4.9e-4 / 4.1e-4 from 3.9e-4).
- Hence the default: GPTQ alone is better than the base on every set, synthetic included. The refit file is for
  a user who prefers a neutral mean on game footage and accepts 9.1e-4 on a test card:
  `NR_QCAL=<path>/model_dwconv.fp16.refit.qcal`, same speed.

## What-if for the 32-channel track (emulated, GPTQ weights, pairs 1950 / 93600 / 116850)

| Stored as one-term E4M3 | MSE | Mean signed |
|---|---|---|
| As now (FP16 state at 32 channels) | 2.38e-4 / 9.99e-5 / 9.00e-5 | -1.57 / -1.95 / -0.92 |
| The full-resolution skip from `first` to `last` | 2.42e-4 / 1.10e-4 / 9.27e-5 | -1.60 / -2.10 / -0.98 |
| The output of every 32-channel block (skip included) | 2.50e-4 / 1.26e-4 / 1.04e-4 | -1.71 / -2.21 / -1.06 |

Both are affordable: at most +1.0e-5 and -0.15 codes for the skip, +2.6e-5 and -0.26 codes for all six block
outputs. (The operand is already rounded on its way into expand and value; storing it rounded adds the residual
path.) These are emulation figures, to be confirmed by whoever builds the kernel.

## How the files are produced

Python: `.venv/Scripts/python.exe` (PyTorch with CUDA). The tools take the GPU lock themselves, one frame or one
tensor at a time (`emu.gpu_lock`, the directory `tools/gpu.lock` of `tools/gpu.sh`), from `swarm/r2/quant/`:

    python tools/collect.py <model_dwconv.fp16> <pair_000000001950> q/hess64.pt 64          # 13 min, 1.36 GB
    python tools/gptq.py <model_dwconv.fp16> q/hess64.pt native/out/model_dwconv.fp16.qcal --set all+rs   # 4 min
    # optional refit, from the table gptq.py saves next to its output (<out>.pt; here q/allrs.qcal.pt):
    python tools/refit.py <model_dwconv.fp16> q/allrs.qcal.pt native/out/model_dwconv.fp16.refit.qcal \
        --base-terms 0,111 --terms 0,111,0 --crops 16 --augment --ridge 1 \
        --layers first.ffn.contract.weight first.attn.project.weight encoder.0.0.ffn.contract.weight encoder.0.0.attn.project.weight encoder.0.1.ffn.contract.weight encoder.0.1.attn.project.weight up.0.weight decoder.0.0.ffn.contract.weight decoder.0.0.attn.project.weight decoder.0.1.ffn.contract.weight decoder.0.1.attn.project.weight last.ffn.contract.weight last.attn.project.weight head.weight \
        --one-term first.ffn.contract.weight first.attn.project.weight encoder.0.0.ffn.contract.weight encoder.0.0.attn.project.weight encoder.0.1.ffn.contract.weight encoder.0.1.attn.project.weight up.0.weight decoder.0.0.ffn.contract.weight decoder.0.0.attn.project.weight decoder.0.1.ffn.contract.weight decoder.0.1.attn.project.weight last.ffn.contract.weight last.attn.project.weight

Both files are 223 MB (every tensor in FP16) and belong to this exact model file. They are derived data, like the
weights: not for git.

## Files

- `native/engine.cu`: the only source file of `native/` that differs from the base (see above, `engine.diff`).
- `native/out/model_dwconv.fp16.qcal`: **the calibration file of the default path** (GPTQ, `--set all+rs`; header:
  `NR_FP8_TERMS=0`, `NR_ONEPASS_TERMS=111`, `NR_RS_TERMS=0`).
- `native/out/model_dwconv.fp16.refit.qcal`: the optional refit (same header).
- `native/out/model_dwconv.fp16`: a copy of the shared weights (with `.gcal`), so that the default path runs from
  this folder: `--weights swarm/r2/quant/native/out/model_dwconv.fp16`.
- `native/out/compact_nr.dll`: four images, built with `build.ps1` after the last edit (the build took 4 min 45 s with the other tracks compiling).
- `tools/`: `emu.py` (emulation), `frames.py` (frame sets), `collect.py`, `gptq.py`, `refit.py`,
  `patch_engine.py`; measurement: `runset.py`, `table.py`, `report_table.py`, `views.py`, `emu_check.py`,
  `ablate.py`, `actstats.py`, `whatif.py`.
- `q/`: scratch. `hess64.pt`, `allrs.qcal.pt`, `r1.qcal.pt`, logs, the outputs of every run quoted here
  (`ref/`, `base_all/`, `final/`, `r1_all/`, `head_all/`, `seq_all/`), `views_allrs/`, `ood/`.

## For the integrator

- Apply `engine.diff` (or run `tools/patch_engine.py` on the merged file if its anchors still match: it asserts
  each one) and **copy `native/out/model_dwconv.fp16.qcal` next to the weights**. Without the file nothing
  changes, speed included.
- The file sets the term counts, so the 0.38 ms only come with the file. If the calibration is ever dropped, the
  engine falls back to two terms by itself.
- Other tracks: the file feeds FP16 sources into whatever packing a track uses, so new weight layouts need no
  change here, *provided the new packing takes its source through `calibrated(name, tensor)`*. A packing that
  rounds differently from "nearest at the tensor's power-of-two scale" would undo the calibration. The global
  blocks use `quantize(..., permute = true, 1)` for calibrated tensors: if the global track changed
  `quantize_global`'s layout, route the calibrated tensor into the new layout the same way.
- If a track changes which operands are rounded (E4M3 skip, E4M3 32-channel state), the file stays valid: GPTQ
  depends on the input statistics, which such a change barely moves. Re-running `collect.py` and `gptq.py` after
  the merge is 17 minutes and would follow the new path only if `emu.py` is told about it (`Context.extra`).
- A note on the lock: two of my early emulation runs held or re-took the GPU lock for 7 and 13 minutes
  (an ablation in one piece; a collection loop that re-acquired faster than `gpu.sh` polls). Nobody's timing was
  disturbed, but the other tracks waited. The tools now release the lock per frame and pause after each release.

## Tried and dropped

| What | Result |
|---|---|
| Activation scales folded into the weights (value field, per level, per channel) | Nothing to gain: the operands sit in the normal E4M3 range, the error is the 3-bit mantissa (table above). Not built |
| Per-channel bias correction | Not possible weight-side: the network has no bias and no constant feature |
| One term everywhere, round to nearest | 6.16e-4 / -2.34 (test frames, engine) |
| One-term down and up linears, round to nearest, GPTQ blocks | 1.92e-4 against 1.74e-4 with GPTQ there too |
| Least-squares refit as the default | Fragile on synthetic patterns (section "Refit"): 4.29e-3 on colour bars in its first form |
| Augmentation, ridge 0.01 to 10, project-only, head-only refits | One trade-off curve; none is free |

## What remains

1. **The other half of the darkening** (-1.2 codes on the test frames, -0.7 on the other held-out frames). It is
   the network's response to operand rounding noise. What can remove it: QAT (DECISIONS D10); or a per-channel
   bias add in the epilogue of the block kernels, which would make a true bias correction possible (kernel
   owners; the constant would come from `emu.py` in minutes); or the refit file for users who want it.
2. **Second terms inside kernel bodies**: the lift (12 MMAs per 16 pixels in `first`, could be 4 with a one-term
   operand and GPTQ weights; the colours need care, they sit in the E4M3 subnormal range), the head (4 MMAs),
   the two-term operand of the level-0 down linear. Estimated from MMA counts, not measured: under 0.1 ms.
3. **E4M3 skip and 32-channel state**: affordable per the what-if table; the gain is the 32-channel track's.
4. The calibration file as E4M3 bytes instead of FP16 (111 MB instead of 223 MB) if its size matters.
5. Calibration on other content. All 150 pairs come from one game; the synthetic set is the only evidence about
   other pictures, and it is why the default is the conservative file.
