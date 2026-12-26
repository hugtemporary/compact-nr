# Round 4 report: lower FP8 error, then cheaper arithmetic (track `quant`)

2026-12-23. Sandbox `swarm/r4/quant/`. Base: `native/out/compact_nr.dll`. RTX 5060 Laptop GPU (SM 12.0, 26 SMs), driver 621.47,
DWConv model with `.qcal` and `.gcal`, V1 FP8, 1920x1080 unless stated, every GPU command under the lock. The machine was
shared with six other tracks, so only interleaved ("paired") differences count. A game ran on the card from 21:12:54 to 22:00:27; no
timing below was taken then.

## Result

**What passes the full gate is small: 0.05 ms bit-identical, 0.13 ms with 32-bit history fields. The large part does not pass.** A
retrained calibration file with narrower feed-forwards takes 0.72 to 1.0 ms off the frame and cuts the error against FP16 to a third
on real pictures, but it brightens one in-game sequence by 0.6 code and is wrong on saturated synthetic colours. It stays off.

| `tools/bench/ab.py`, 1080p, paired difference to the base, ms | Three runs | Full gate |
|---|---|---|
| **`final.dll`, defaults** (`NR_ONEPASS_SPEC`), 90 rounds | -0.039, -0.119, -0.047 (medians 8.075, 8.037, 8.081 against 8.083, 8.143, 8.104) | **PASS, 154 of 154 frames identical** |
| `final.dll` with `NR_IO32=1`, same runs | -0.135, -0.223, -0.134 | **PASS**, mean MSE x0.98 to x1.02 per set |
| `final.dll` with `NR_QCAL=cal/t8.qcal`, 90 rounds | -0.719, -0.768, -0.771 (7.02, 7.03, 7.06 against 7.78, 7.75, 7.78) | **WORSE** on 3 of 7 sets |
| the same kernels with `cal/t7.qcal`, 60 rounds | -0.993, -1.000, -0.960 | quick gate WORSE |

Count on 0.05, 0.13 and 0.72 ms. The two sets of runs of the tuned kernels disagree by 0.25 ms and I do not know why; the
kernels and sizes are the same.

**The gain of the defaults is not visible in the node times.** `swarm/r4/tools/nodes.py`, three alternating runs, minimum, ms:

| Node | Base | defaults | `NR_IO32=1` | `t8.qcal` |
|---|---|---|---|---|
| features | 0.188 | 0.198 | 0.170 | 0.161 |
| `first` | 0.917 | 0.945 | 0.940 | **0.708** |
| encoder.0.0, encoder.0.1 | 0.242, 0.266 | 0.233, 0.297 | 0.235, 0.316 | **0.147, 0.178** |
| decoder.0.0, decoder.0.1 | 0.246, 0.215 | 0.252, 0.214 | 0.249, 0.217 | **0.190, 0.146** |
| `last` | 0.894 | 0.952 | 0.959 | **0.765** |
| compose | 0.188 | 0.188 | 0.114 | 0.119 |
| all 67 | 7.213 | 7.350 | 7.260 | 6.403 |

A first build of the specialised kernels read -0.062 +-0.005 ms on the frame in the afternoon. Take the 0.05 ms as an upper estimate.

## Full gate of the tuned file (`t8.qcal`), 154 frames

| Set | MSE, tuned / base | Signed, codes | Verdict and reason |
|---|---|---|---|
| seq-004102 (60, history) | x0.358 | +0.07 / +0.12 | WORSE: luma 128-255 -0.84 against -0.21 code |
| seq-003135 (60, history) | x0.699 | **+0.64 / +0.06** | WORSE: signed; luma 0-32 +1.08 against -0.63, luma 64-128 +0.71 against +0.11 |
| six real frames | x0.278 | -0.04 / -1.15 | PASS |
| synth (10) | **x1.540** | +0.46 / -0.52 | WORSE: worst frame 1.08e-3 against 3.35e-4 (colour bars: pure red comes out more saturated than FP16) |
| six at 720p, 1440p, 1366x768 | x0.317, x0.259, x0.288 | -0.15, -0.09, -0.08 / -1.23, -1.12, -1.13 | PASS |

FP16 path identical to the base's on all 154 frames, second run identical to the first, in all three full gates.

The base darkens pictures by about 1 code and the canal sequence happens to cancel that (+0.06). The tuning removes the darkening
(six frames: -1.15 to -0.04), and the canal's own brightening is then left over. A constant
offset fitted to the sequences would hide the signed shift; I did not add one, because it would be read off the gate's own frames.
Neither the sequences nor the six frames were used in training; I did look at quick gates of snapshots between runs.

| Quick gate, MSE tuned / base, signed on seq-003135 (base +0.11) | seq-004102 | seq-003135 | six | signed |
|---|---|---|---|---|
| `t7`, step 903, 1500, 2000 (end) | x0.544, x0.492, x0.432 | x0.919, x0.920, x0.808 | x0.308, x0.319, x0.301 | +0.50, +0.88, +0.83 |
| `t8` (from `t7`, more weight on brightness), step 750, 1500 (end) | x0.425, x0.393 | x0.774, x0.720 | x0.279, x0.278 | +0.67, +0.70 |

## What changed, by file

`quant.patch` is the difference to `native/`. Byte-preserving scripts `tools/p1_*.py` to `p9_*.py`, `p11_base.py` made it.

| Switch | Default | What |
|---|---|---|
| `NR_ONEPASS_SPEC` | 1 | `onepass32_e4` gets template parameters `SPEC` (order, merge, head terms, fold) and `HT` (hidden tiles) and a cap of 128 registers, so four CTAs fit an SM. 0: the run-time kernels |
| `NR_IO32` | 0 | 1: history and warped history at 10 bits a channel, 4 bytes a pixel (`compact_io.cuh`: `features16_io32`, `compose_io32`). 3: the head as E4M3 too; quick gate WORSE |
| `NR_LIFT_FOLD` | 0 | `first` applies expand * lift to the two-term features instead of rounding its lifted state |
| `NR_HALF8` | 0 | mask: half-resolution states as E4M3 bytes (1 `first` to encoder.0.0, 2, 4 skip, 8, 16 decoder.0.1 to `last`) |
| `NR_HEAD_ONE` | 0 | one E4M3 term for the state in the head |
| calibration file | | zero columns at the end of a contract make the block run with 32, 64 or 96 hidden units; `=name` a tensor read as FP16, `+head.state`, `+head.conv`, and `+formats`, which sets the four switches above for the file |

- `onepass32.cuh`: `spec32`, `cap32`, the kernel. New file `compact_io.cuh`.
- `engine.cu` (shared file): `initialize` (switches), `enqueue` (4-byte alignment check with `NR_IO32`), `write_lift_fold` and
  `apply_params`, the reader of the calibration file, `prepare_layers` (`hidden32`, head matrices, fold), `onepass32()` (the
  `spec` switch), `pipeline` (orders, features and compose launches), members.
- No other file is touched. `joined/` (three files) and `native/out/h10.dll` hold the same work on top of `half`, see below.

Builds: `sh swarm/r4/tools/build.sh quant final.dll`; four-image and SM75-only pass (`final_full.dll` 12 of 12 frames identical to the
base, `final_sm75.dll` 4 of 4 to `compact_nr_sm75.dll`; the `sm_89` image compiles, never run).

## What the integrator must know

- **If `edges` and `half` ship, the defaults here buy nothing**: their kernels replace the ones that are specialised. `NR_IO32` then needs a
  port into `feat32.cuh` and into the compose of `last32_e4`; not built, not measured.
- **`flow`**: its recogniser expects five template arguments of `onepass32_e4`; there are seven now. It passes the first row in `order >> 8`: with
  `SPEC` the kernel takes its order from the template, so the row must be read from the run-time argument `launch_order`, and the engine's
  `spec` switch must mask it off. `features16_io32` and `compose_io32` have no `start` argument. Sizes: history and warped 4 bytes a
  pixel instead of 8 with `NR_IO32`; `states_[0]` and its spare 32 instead of 64 with `NR_HALF8`.
- **With `half`** (`tools/p10_duo.py` adds the narrow formats to `duo32_e4`): `h10.dll` with `t7.qcal` against `half`'s `final.dll` -0.543, -0.677,
  -0.617 ms; quick gate x0.420, x0.755, x0.300, same verdict and reasons (the state inside a pair stays FP16, so the picture differs
  from `final.dll`'s). In that build `half`'s own kernels without tuned file read -0.009 ms to the base, once, on a loaded machine.
- **If `prune` ships** it replaces `first`, encoder.0.* and `last`. What still applies: `NR_IO32` where features and compose stay
  separate kernels, the specialised and narrower decoder.0.* kernels, the `+formats` reader, and `tools/train.py` as a method (its model
  of the network would need the 16-channel blocks). `NR_LIFT_FOLD`, `NR_HEAD_ONE` and the narrow `first` and encoder do not.

## Tried and dropped

| Attempt | Result |
|---|---|
| `NR_HALF8=31` on the shipped weights | about -0.2 ms; quick gate WORSE, seq-003135 x1.082, signed +0.36 |
| plus `NR_HEAD_ONE=1` | about -0.05 ms more; WORSE, x1.114 |
| plus `NR_LIFT_FOLD=1` | -0.24 to -0.30 ms in all; MSE x0.80, x0.93, x1.01, but signed +0.42 on seq-003135: WORSE |
| `NR_HALF8=1`, fold, `NR_IO32=1` | MSE better on all three sets, signed +0.45: WORSE |
| `NR_LIFT_FOLD=1` alone, or with `NR_IO32=1` | MSE x0.75, x0.88, x0.93; WORSE by two narrow rules (one 64x64 tile 6.8e-4 against 4.5e-4; six frames -1.32 against -1.15 code) |
| register cap 96 for the narrow kernels (five CTAs an SM) | nodes slower than with 128 (`first` 0.742 against 0.692) |
| `t3`: tuning at full width on the calibration game only | single frames x0.33, sequences x1.46 and x2.47: it had learned the game. Led to the broader training set |
| `t5`: 577,000 weights in 93 tensors | validation error doubled at step 1000, stopped |

Two faults of mine or my predecessor's in the tools, both fixed: `net.py` rounded an FP16 tensor when it read a tuned file back (the engine
read it right; it only spoiled the start of a run, which was restarted), and the gradient scale made `t8` skip 249 of its first 750 steps.

**Unexplained:** one frame of one quick gate (20:35, build `h9`, no switch) differed from the base by at most 9 codes. It did not come back in
54 frames of that build, 54 of the final one with noise written to the memory first, or the full gate. The path it ran on is `NR_ONEPASS_SPEC=0`:
checked again on `final.dll` with that switch, 54 frames of the quick gate and 72 of `tools/stress.py`, all identical to the base.

## Reproduce

`train.py t7.qcal --hidden 222333 --steps 2000 --batch 2 --sites skip_full,h1,h2,h4,h8,h16,head_one,fold --groups 32,io,rs0 --rs-one 3855 --low 1.0`,
then `train.py t8.qcal --init cal/t7.qcal --steps 1500 --lr 0.01 --low 3 --mean 4 --plain 0.3 --ema 0.995 --seed 2` with the same `--sites`, `--groups`
and `--rs-one` (stopped at step 962 and resumed with `--resume --scale 1500 --seed 3`). Data: the calibration pairs, altered copies, the
operating system's stock photographs, synthetic pictures. Both need `cal/rs_gptq.pt`. `t8.qcal` (220 MB) replaces the `.qcal`.
Gates: `tools/q.sh`; repetition: `tools/stress.py`; reasons: `tools/why.py`.

## What remains (estimates, not measured)

1. The brightness of the tuned network on unseen game content. More varied in-game captures for training are what is missing: only two
   sequences exist and the gate needs both. With that, 0.7 ms at a third of today's error is within reach.
2. Whether the user prefers the tuned file as it is: lower error on real pictures, wrong saturated colours. Gate crops:
   `native/out/quality_cache/runs/20261223-230639-r4-quant-final/`.
3. `NR_IO32` inside the kernels of `edges`: at most the 0.10 ms it saves here (0.087 to 0.104 over the defaults in the three runs).

## Ledger rows (ready to paste)

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | native, V1 FP8, `quant` track of round four: one-pass kernels specialised (`NR_ONEPASS_SPEC`), and with `NR_IO32=1`; development build, SM120 image | DWConv, `.qcal` and `.gcal` | A, native, shared | 1920x1080 | 8.04 to 8.08 ms; 8.01 to 8.06 | `ab.py`, 90 rounds, three runs, base 8.08 to 8.14: paired -0.039, -0.119, -0.047; -0.135, -0.223, -0.134. Full gate PASS, bit-identical; PASS, MSE x0.98 to x1.02. Node sums do not show the first gain | [docs/reports/round4/quant.md](../../docs/reports/round4/quant.md) |
| 2026-12-23 | the same with a retrained calibration file (64 or 96 hidden units, E4M3 half-resolution states; `t8.qcal`) | DWConv, tuned `.qcal` | A, native, shared | 1920x1080 | 7.02 to 7.06 ms | base 7.75 to 7.78: paired -0.719, -0.768, -0.771 (`t7.qcal`, same kernels: -0.993, -1.000, -0.960). Full gate **WORSE**: sequences x0.358 and x0.699 with +0.64 code on seq-003135, six frames x0.278, synthetic x1.540 | [docs/reports/round4/quant.md](../../docs/reports/round4/quant.md) |
