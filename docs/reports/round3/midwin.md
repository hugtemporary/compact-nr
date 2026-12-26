# Round three, track `midwin`: the 64 to 512 channel levels

Date 2026-12-22. Sandbox `swarm/r3/midwin/`; nothing outside it was written by me (the gate keeps its own
reference cache under `native/out/quality_cache/`). Base: `native/out/compact_nr.dll` as it stood at the start
of the round (copied to `native/out/base.dll` here).

All measurements: RTX 5060 Laptop GPU (SM 12.0, driver 621.47), DWConv model `native/out/model_dwconv.fp16` with
its `.qcal` and `.gcal`, V1 FP8 default path, 1920x1080 (padded 1920x1152) unless stated, every GPU command under
`tools/gpu.sh`. Seven tracks shared the machine: the card was free under the lock, the processor was not (two to
six compilers ran all the time), and the laptop's clocks moved with that load. **The base's frame median read
between 7.83 and 8.99 ms in this session, and medians of DLLs interleaved in one run differ by 0.1 ms in either
direction**, so the evidence here is (a) hot
node times (`NR_NODES=1`, `NR_NODES_REPEAT=9`), each DLL three times, alternating, the minimum per node, and (b)
frame times interleaved in one process with the difference taken per cycle of blocks (`work/ab.py`, "paired").

## Result

**The stage is 0.02 to 0.04 ms faster at 1080p with a bit-identical picture (0.01 to 0.07 ms in six interleaved
runs), and another 0.04 to 0.06 ms with an optional calibration file that passes the quality gate. Nothing
larger was found, and the measurements say why (Findings).** The base's frame median was 8.12 to 8.37 ms in
these runs (a loaded laptop); the differences below are interleaved.

| | Base | New, default | New + `q/rs0f0e.qcal` (one-term down 1 to 3 and up 0 to 3) |
|---|---|---|---|
| Output | | **bit-identical to the base** (smoke sequences at five sizes, the gate's 54 frames) | changes: MSE against FP16 below |
| Frame at 1080p, difference to the base per cycle, four-image DLL, runs of 29 cycles (median +- robust standard error) | 0 (a second copy of the base in the cycle: +0.005 +- 0.018) | -0.034 +- 0.018, -0.012 +- 0.006, -0.067 +- 0.026, -0.068 +- 0.017 ms | -0.091 +- 0.033, -0.055 +- 0.010, -0.126 +- 0.054 ms |
| The same, SM120-only build of the same sources, two runs of 24 cycles | 0 | -0.016 +- 0.007, -0.023 +- 0.015 ms | (`q/rs0f0f.qcal`, all eight linears) -0.051 +- 0.015, -0.071 +- 0.015 ms |
| Frame medians of those runs | 8.374, 8.122, 8.201, 8.221 | 8.326, 8.120, 8.124, 8.170 | 8.319, 8.070, 8.082 |
| Sum of this stage's 16 nodes, hot, minimum (median) of three alternating runs | 2.737 (2.771) ms | 2.666 (2.694) ms | 2.606 (2.650) ms with all eight linears; 2.583 against 2.656 (medians 2.687, 2.686) in the run that timed the seven |
| Graph nodes in this stage | 16 | 16 | 16 |
| 1280x720, one run of 39 cycles | 4.368 ms | 4.385 ms (+0.004 +- 0.018 paired) | 4.369 ms (+0.008 +- 0.019) |
| 2560x1440, one run of 29 cycles | 13.536 ms | 13.556 ms (+0.024 +- 0.027 paired) | 13.524 ms (-0.003 +- 0.035) |
| Quality gate, quick mode | | PASS, 54 of 54 frames identical to the base | PASS (MSE x1.00, x1.03, x1.03 on the three sets); with the eighth linear (down, level 0) WORSE (x1.075 on one sequence) |

Honest reading of the table:

- **At 1080p the default path gains 0.01 to 0.07 ms** (six paired differences, all negative: -0.016, -0.023,
  -0.034, -0.012, -0.067, -0.068; mean -0.037). It is one change, the pooled input of the 64-channel encoder
  kernel (`NR_PAIR` bit 32). The same DLL with `NR_PAIR=31` runs the base's kernels and read -0.008, -0.022,
  -0.016, -0.005, -0.042, +0.017 ms against the base in the same six runs (mean -0.013, each within 1.3 of its
  standard errors of 0), and a second copy of the base DLL in the cycle read +0.005 +- 0.018: the statistic has no
  position bias, and its run-to-run spread is about 0.02 ms. Switch on against switch off in the same run:
  -0.008, -0.001, -0.018, -0.007, -0.025, -0.085 ms. By nodes: 0.04 to 0.07 ms gained in my kernel, 0 to 0.04 ms
  lost in `encoder.0.1` (Measurements). **Call it 0.02 to 0.04 ms.**
- **At 720p and 1440p nothing is resolved** (+-0.02 to 0.035 ms).
- **The one-term linears are worth 0.04 to 0.06 ms at 1080p** and cost 0 to 4e-6 of MSE against FP16 (seven
  linears; 1e-6 to 6e-6 with all eight).
- The target of 8 ms is not secured by this stage: its floor at the card's MMA rate is 1.35 ms for 2.09 ms of
  pair kernels, and the routes to it are structural (Findings, "What remains").

## What changed

1. **The 2x2 average of level 0 is written by the block that makes the state** (`NR_PAIR` bit 32, on by default).
   The 64-channel encoder kernel pooled the 32-channel state itself: 35 MB read from memory for 2160 windows. Now
   the last 32-channel block of the encoder (`encoder.0.1`) runs `onepass32_e4` MODE 2, which exists for `first`,
   and writes the average (FP16, natural order, 8.8 MB, into `pool_`); `window_pair_e4<64, ..., IN = 4>` reads
   that. The arithmetic is the same (`((a + b) + (c + d)) / 4`, then times `state_scale`, against the sum of the
   four products with `state_scale / 4`: equal in FP16), the output is bit-identical.
2. **One-term down and up linears inside the folded kernels** (not on by default: it needs a calibration file
   and costs quality, see "Quality"). `window_pair_e4` has a template parameter `DT` (E4M3 terms of the down
   linear, 2 or 1) and `dw_g`'s `UP` is now the number of terms of the folded up linear (0, 1, 2). The engine
   takes the choice per linear from a mask, `NR_RS_ONE` (bit l: down linear of level l; bit 8 + l: up linear of
   level l), which a calibration file carries in the fourth term field of its header (it was `reserved`, 0 in
   every existing file). A linear that runs one term takes its GPTQ tensor from the file, as before. The linears
   at the 1024 boundary are left alone: the `global` track's fold needs them with two terms and keeps running.
   Two files are here: `q/rs0f0e.qcal` (mask 0x0F0E: every down and up linear of levels 0 to 3 except the down
   linear of level 0; passes the gate) and `q/rs0f0f.qcal` (all eight; the gate says WORSE).
   `NR_RS_TERMS=0` no longer turns the folds off.
3. **`pair_ffn` has its own row count for the chained phase** (`RF`, `PairShape<C>::frows`, `-DNR_PF_<C>`): a
   tuning parameter, default equal to the shape of the base. It exists because of a finding (below): at 256
   channels the kernel needs 255 registers and spills, and is still the fastest shape.
4. `NR_PAIR_PAD=<bytes>` (diagnostic): extra dynamic shared memory per window CTA, to lower the occupancy.

### By file and function

- `native/pair.cuh` (owned): `window_pair_e4` (template parameters `DT = 2`, `RF = R` appended; `IN == 4`; the
  down linear's second term under `if constexpr (DT == 2)`), `pair_ffn` (template parameter `RF`, used by the
  chained phase below 512 channels and by the grouped phase at 512), `PairShape<C>::frows`, `NR_PF_64`, `_128`,
  `_256`, `_512`.
- `native/mid.cuh` (owned): `dw_g` (`batchr<R, S, UP>` for the folded up linear; comment).
- `native/window_e4.cuh` (owned): unchanged.
- `native/engine.cu` (not owned; 77 changed lines, Latin-1 and CRLF kept; `work/engine.diff`):
  - `initialize`: reads `NR_PAIR_PAD` and `NR_RS_ONE` (after `NR_RS_TERMS`, so the variable overrides the file).
  - `load_calibrated`: `if (header.reserved > 0) rs_one_ = header.reserved;`.
  - `prepare_resample`: the calibrated tensor is the source where `!two_down(l)` / `!two_up(l)`.
  - `launch_dw`: parameter `up_terms`; `dw_g<C, R, U, 1, 1>` or `<..., 1, 2>` for the folded up linear.
  - `launch_down`, `launch_up`, `dense_down`, `dense_up`, `global_folded`: `two_down(l)` / `two_up(l)` instead
    of `rs_terms_ > l`. New members `two_down`, `two_up`.
  - `launch_pair`: `head == 4` (input in `pool_`), the `DT` and `RF` template arguments, `pair_pad_`.
  - `pair_level`: passes the up linear's term count; label.
  - `pipeline()`, encoder loop: `will_fold`, `pool_for_pair`, `pooled_pair`; the last block of level 0 is
    launched with `pool_` as its pooled output when the next level's window kernel will read it; the folds no
    longer depend on `rs_terms_`.
  - Members: `pair_ = 63`, `pair_pad_`, `rs_one_`.
- New tool `work/mkqcal.py`: writes a calibration file from an existing one plus the down and up tensors of a
  GPTQ table (no GPU work).

### Boundaries with the other tracks

- **`n32`**: its files are untouched, but the default path now launches `encoder.0.1` as
  `onepass32_e4<4, 1, 1, 1, 2>` (MODE 2, `order` 2, `pooled = pool_`) instead of MODE 0. The state behind
  `encoder.0.1` keeps its layout (FP16, natural order) and is still what the merge of `decoder.0.0` reads; the
  64-channel pair kernel no longer reads it. `up_scratch_` for the merge of `decoder.0.0` is written by
  `dw_g<64, UP>` as before. If the `n32` track changed MODE 2 or the cost of its natural-order pooled write, the
  integrator should measure `NR_PAIR=31` against `63` again: the gain is the difference of two numbers, one in
  each track's kernel (below).
- **`global`**: nothing changed at the 1024 boundary. `global_folded()` now asks `two_down(4) && two_up(4)`,
  which is `rs_terms_ >= 5` unless the mask names level 4.
- `nr.h` is untouched (the `intensity` field is not in this copy).

## Measurements

### Nodes of this stage, hot, ms

`NR_NODES=1 NR_NODES_REPEAT=9`, three runs per configuration, alternating, one GPU lock per round; minimum of the
three (the median in brackets where it differs by more than 0.005). Runs: `work/nab/t6` (base, new, new with
`q/rs0f0f.qcal`), `work/nab/t7` (new, new with the mask 0x0F0E, new with `NR_PAIR=31`). "New" is `f1.dll`, the
SM120-only build of the sources of `compact_nr.dll`.

| Node | Kernel | Base | New, default | New, all eight one-term linears | Other session: new / seven linears (0x0F0E) / `NR_PAIR=31` |
|---|---|---|---|---|---|
| 4 | pair 64, encoder: [down from level 0] window + ffn + value | 0.3709 (0.3769) | **0.3031** (0.3103) | 0.2897 (0.2990) | 0.3113 / 0.3085 / 0.3506 |
| 5 | `dw_g` 64 | 0.0955 | 0.0854 | 0.0814 | 0.0864 / 0.0760 / 0.0809 |
| 6 | pair 128, encoder | 0.2611 | 0.2575 | 0.2495 | 0.2516 / 0.2381 / 0.2558 |
| 7 | `dw_g` 128 | 0.0705 | 0.0698 | 0.0702 | 0.0696 / 0.0620 / 0.0694 |
| 8 | pair 256, encoder | 0.2701 | 0.2699 | 0.2606 | 0.2688 / 0.2612 / 0.2691 |
| 9 | `dw_g` 256 | 0.0473 | 0.0569 | 0.0567 | 0.0569 / 0.0545 / 0.0563 |
| 10 | pair 512, encoder | 0.2345 | 0.2370 | 0.2366 | 0.2331 / 0.2370 / 0.2375 |
| 11 | `dw_g` 512 | 0.0368 (0.0473) | 0.0367 (0.0471) | 0.0355 (0.0474) | 0.0475 / 0.0465 / 0.0470 |
| 55 | pair 512, decoder: [merge] window + ffn + value | 0.2231 | 0.2225 | 0.2229 | 0.2216 / 0.2156 / 0.2228 |
| 56 | `dw_g` 512 + up linear | 0.0625 | 0.0629 | 0.0607 | 0.0625 / 0.0538 / 0.0619 |
| 57 | pair 256, decoder | 0.2530 | 0.2528 | 0.2533 | 0.2522 / 0.2532 / 0.2527 |
| 58 | `dw_g` 256 + up linear | 0.0780 | 0.0782 | **0.0697** | 0.0777 / 0.0696 / 0.0775 |
| 59 | pair 128, decoder | 0.2426 (0.2507) | 0.2501 | 0.2508 | 0.2510 / 0.2436 / 0.2505 |
| 60 | `dw_g` 128 + up linear | 0.0885 | 0.0879 | **0.0806** | 0.0881 / 0.0706 / 0.0837 |
| 61 | pair 64, decoder | 0.2990 | 0.2954 | 0.2932 | 0.2857 / 0.2996 / 0.2870 |
| 62 | `dw_g` 64 + up linear | 0.1032 | 0.1000 | 0.0942 | 0.0916 / 0.0934 / 0.0890 |
| | **Sum of the 16** | **2.737** (2.771) | **2.666** (2.694) | **2.606** (2.650) | 2.656 (2.686) / 2.583 (2.687) / 2.692 (2.742) |
| 3 | `encoder.0.1` (`onepass32_e4`, the `n32` track's; MODE 2 in "new") | 0.2722 | 0.2681 | 0.2655 | 0.2873 / 0.2642 / 0.2501 (MODE 0) |

Notes on the table:

- Node 4 is where the default path changed: -0.068 ms here, -0.039 ms in the other session (0.3506 with
  `NR_PAIR=31` against 0.3113), -0.046 ms in a third (`work/nab/t1`: 0.3346 and 0.3255 against 0.2886).
- Node 3 is what it costs in the other track's kernel: nothing here (0.2722 to 0.2681), +0.014 to +0.037 ms in
  the other session (0.2501 against 0.2642 and 0.2873), +0.023 ms in the third (0.2374 and 0.2343 against
  0.2594). Net by nodes: 0 to 0.07 ms; at the frame, 0.001 to 0.025 ms (Result).
- **`dw_g<256>` (node 9) reads 0.047 or 0.057 ms and `dw_g<512>` (node 11) 0.037 or 0.047 ms depending on the
  process, with the same kernel and the same launch**: the base read 0.0473 in the three runs of this table and
  0.0567 in the three runs of `work/nab/t1`; the 512-channel node flips between runs of one configuration. Not
  caused by this work, not explained. It is 0.01 ms per node and makes single node readings of these two
  kernels worthless.
- The one-term linears show where they should: the three `dw_g` with a folded up linear of levels 1 to 3
  (0.006 to 0.017 ms each by the two sessions), the encoder pair kernels of 128 and 256 channels (0.008 to
  0.013 ms), node 4 for the down linear of level 0 (0.013 ms); nothing at 512 channels, where the kernel's time
  is two waves of windows whatever a window costs.

### Frame times, interleaved (`work/ab.py`)

One process, a private copy of the DLL per configuration, blocks of six frames per DLL in turn (the first two of
a block dropped), 1080p. "Paired" is the median over the cycles of (block median of the DLL minus block median of
the first DLL in the same cycle), with 1.4826 x MAD / sqrt(n) x 1.25 as its error.

| Run | Base median | New | New, `NR_PAIR=31` | New, one-term file |
|---|---|---|---|---|
| `ab2_1080` 1 (four-image DLL, 29 cycles) | 8.374 | 8.326, paired -0.034 +- 0.018 | 8.329, -0.016 +- 0.031 | `rs0f0e` 8.319, -0.091 +- 0.033 |
| `ab2_1080` 2 | 8.122 | 8.120, -0.012 +- 0.006 | 8.113, -0.005 +- 0.012 | 8.070, -0.055 +- 0.010 |
| `ab2_1080` 3 | 8.201 | 8.124, -0.067 +- 0.026 | 8.145, -0.042 +- 0.035 | 8.082, -0.126 +- 0.054 |
| `ab_f1` 2 (SM120-only build, 24 cycles) | n/a | -0.016 +- 0.007 | -0.008 +- 0.011 | `rs0f0f` -0.051 +- 0.015 |
| `ab_f1` 3 | n/a | -0.023 +- 0.015 | -0.022 +- 0.017 | `rs0f0f` -0.071 +- 0.015 |
| `ab2_720` (1280x720, 39 cycles) | 4.368 | 4.385, +0.004 +- 0.018 | | `rs0f0e` 4.369, +0.008 +- 0.019 |
| `ab2_1440` (2560x1440, 29 cycles) | 13.536 | 13.556, +0.024 +- 0.027 | | `rs0f0e` 13.524, -0.003 +- 0.035 |
| `ab3_control` (four-image DLL, 29 cycles; **the base DLL twice in the cycle**) | 8.221; second copy 8.212, paired +0.005 +- 0.018 | 8.170, -0.068 +- 0.017 | 8.218, +0.017 +- 0.039 | |

Earlier runs of the same kind without the paired statistic (`ab_final_*.txt`, `ab_f1.txt` run 1) gave medians
that moved by 0.1 ms between configurations in both directions (for example 720p: 4.693, 4.745, 4.715; 1080p:
8.899, 8.806, 8.741 and 8.628, 8.613, 8.511): they are the reason for the paired statistic, not evidence.

Single `smoke.py` runs of six frames taken for the bit-identity check (`final_checks.txt`), base and new: 8.170
and 7.909 ms at 1080p, 4.333 and 4.325 at 720p, 13.242 and 13.283 at 1440p, 3.265 and 3.276 at 1000x600, 2.005 and
2.001 at 64x64; FP16 path at 720p 17.746 and 17.736; SM75-only DLL at 1080p 36.045 and 37.793 (one run each).

### Checks

- **Bit identity of the default path** against the base: smoke sequence (reset, four motion frames, reset) at
  1920x1080, 1280x720, 2560x1440, 1000x600, 64x64: maximum difference 0 on every frame; the gate: 24 + 24 + 6
  frames identical. With `NR_PAIR=31` (1080p): identical. The 2D-tile `dw_g` builds were identical too.
- **FP16 path** (`NR_FP16=1`, 720p, and the gate's FP16 check on 54 frames): identical to the base's.
- **SM75-only DLL** (`build.ps1 -Sm75Only`, `NR_ALLOW_NEWER_SM=1`, 1080p): identical to
  `native/out/compact_nr_sm75.dll`. The four-image build passes.
- **Switches** (`work/switches.txt`, 720p, four frames each, the run completes and gives a picture): default
  4.317 ms; `NR_PAIR=0` 4.514; `31` 4.305; `29` 4.339; `27` 4.319; `15` 4.307; `NR_RS_TERMS=0` 4.303 (the folds
  stay on now); `NR_RS_ONE=3855` and `257` without a file (round to nearest) 4.298, 4.297; `NR_FP8_TERMS=2`
  5.450; `NR_WINDOW=0` 7.073; `NR_MID=0` 6.381; `NR_GLOBAL_FOLD=0` 4.317; `NR_QCAL=0` 4.404; the one-term file
  4.276, with `NR_PAIR=0` 4.494; `NR_ONEPASS_POOL=0` 4.872; `NR_RS_OLD=4` 4.580; `NR_FP16=1` 18.376.
- The calibration file with the mask in its header gives the same output as the larger file with
  `NR_RS_ONE=3854` (smoke sequence, 1080p: maximum difference 0).

## Quality

Gate of round three (`tools/quality/gate.py --quick`, `docs/quality-gate.md`): 24 consecutive frames of each of the
two in-game sequences **with history**, and the six real frames (one frame, no history, as the ledger's rows).
MSE of the FP8 output against the base's FP16 output, mean and worst frame; signed difference in codes.

| Configuration | seq-004102 | seq-003135 | six frames | Against the base's FP8 output | Verdict |
|---|---|---|---|---|---|
| Base | 1.17e-4 / 1.67e-4, +0.34 | 7.61e-5 / 8.33e-5, +0.12 | 1.60e-4 / 2.34e-4 (lowest 8.7e-5), -1.13 | | |
| New, default | the same | the same | the same | **0 on all 54 frames** | PASS |
| New, one-term down 1 to 3 and up 0 to 3 (mask 0x0F0E, **`q/rs0f0e.qcal`**) | 1.17e-4 / 1.67e-4, +0.32 | 7.86e-5 / 8.86e-5, +0.12 | 1.64e-4 / 2.37e-4, -1.21 | 1.3e-5 to 1.7e-5, at most 17 codes | PASS |
| One-term, levels 1 to 3 (0x0E0E) | 1.20e-4 / 1.75e-4, +0.33 | 7.89e-5 / 8.74e-5, +0.11 | 1.62e-4 / 2.35e-4, -1.16 | 1.3e-5 to 1.7e-5, at most 20 | PASS |
| One-term, levels 2 and 3 (0x0C0C) | 1.21e-4 / 1.71e-4, +0.36 | 7.87e-5 / 9.03e-5, +0.12 | 1.60e-4 / 2.29e-4, -1.15 | 1.3e-5 to 1.6e-5, at most 18 | PASS |
| One-term, all but the up linear of level 0 (0x0E0F) | 1.19e-4 / 1.67e-4, +0.38 | 8.20e-5 / 9.20e-5, +0.18 | 1.61e-4 / 2.35e-4, -1.12 | 1.5e-5 to 1.7e-5, at most 21 | WORSE |
| One-term, all eight (0x0F0F, `q/rs0f0f.qcal`) | 1.18e-4 / 1.60e-4, +0.36 | 8.18e-5 / 9.31e-5, +0.18 | 1.63e-4 / 2.36e-4, -1.16 | 1.5e-5 to 1.7e-5, at most 21 | WORSE (seq-003135 x1.075) |

- Grain ratio (output over input), base / candidate / FP16: 1.380 / 1.380 to 1.384 / 1.292; 1.225 / 1.225 to
  1.228 / 1.144; 3.833 / 3.776 to 3.827 / 2.566. Drift and error flicker within 2 % of the base in every row. FP16
  path identical in every row (54 of 54).
- The `quant` track's estimate for all ten linears was 7e-6 on the six frames (1.74e-4 against 1.67e-4, round
  two's engine); here the eight of levels 0 to 3 cost 3e-6 on the six frames and 1e-6 to 6e-6 on the sequences.
- **The seven-linear file is at the gate's limit, not clear of it** (x1.03 on one sequence and x1.025 on the six frames,
  against a threshold of x1.03 for WORSE; the gate printed PASS). With the picture not yet accepted in game (INTEGRATION I12), I did
  not make it the default: 0.04 to 0.06 ms against 2e-6 to 4e-6 of MSE is the user's and the integrator's call.
- No frame was looked at by eye for the one-term files: the differences to the base's FP8 output are 1.5e-5 of
  MSE, a tenth of the FP8-to-FP16 distance, and the gate's crops of the worst tile are beside
  `work/gate_one_3854.json`.

## Findings

- **Every pair kernel streams the whole weight set of its two blocks once per window, and that is nearly the
  same number of bytes at every level**, because the layers grow with the square of the channels and the windows
  shrink by four: 86 KB x 2160 windows, 295 KB x 540, 1.11 MB x 135, 3.15 MB x 40, that is 186, 159, 150 and
  126 MB per encoder kernel (from the layer shapes), plus 20 to 40 MB of state. That is why the four levels cost
  the same 0.22 to 0.30 ms although their instruction counts differ by a factor of eight, and why round two's
  ablation found three overlapping costs. The MMAs of the eight kernels are 20.0 M (from the layer shapes: 1472,
  4864, 17 920 and 50 176 per encoder window), 1.35 ms at the card's 14.8 M per ms; they take 2.09 ms: 65 % of
  the peak rate.
- **Reusing a weight fragment for more row tiles is worth more than registers.** `window_pair_e4<256>` with four
  row tiles per job of the chained phase compiles to 255 registers and spills (40 to 128 bytes of stack per
  thread); with two row tiles there (141 to 143 registers, no spill) it is 0.026 ms **slower** per kernel
  (0.296 against 0.270 and 0.284 against 0.253 to 0.256). The spilling shape stays.
- **The opposite at 64 and 128 channels**: four row tiles per job for the units that are not chained (contract,
  QKV excepted, projection, value, down linear) with two for the chain changes nothing or loses (64 channels
  0.402 against 0.370 and 0.296 against 0.297; 128 channels 0.260 against 0.255 and 0.253 against 0.252). My
  reading, not tested: there the two jobs of a unit run on neighbouring warps at the same time and the second
  read of a fragment is served from L1; and at 64 channels the kernel is bound by its instruction count (about
  12 000 warp instructions per window for 1344 to 1472 MMAs, a third of them the SiLU of the 256-wide middle:
  counted in the source, not measured), not by its weights.
- **Occupancy matters in the pair kernels**, measured with `NR_PAIR_PAD` (CTA counts assume 100 KB of shared
  memory per SM): 64 channels, 6 CTAs per SM to 5: +3 %
  (0.297 to 0.307, 0.370 to 0.382); to 3: +11 to +17 % (0.412, 0.347). 128 channels, 3 CTAs per SM to 2: +12 to
  +21 % (0.255 to 0.308, 0.252 to 0.285). Registers per thread (`--resource-usage`): 80 to 90 at 64 channels (6
  CTAs of 128 threads fit: shared memory, 15.9 KB each, is the limit), 104 to 109 at 128 (3 CTAs by shared
  memory, 28.7 KB), 255 at 256 (2 CTAs by shared memory, 45 KB), 150 to 163 at 512 (one CTA, 87 KB).
- **`dw_g`: the convolution is half of the kernel at 64 channels and a fifth elsewhere** (`-DNR_MID_STOP=1`, the
  kernel returns after the convolution): 64 channels 0.052 and 0.056 of 0.095 and 0.109 ms; 128 channels 0.022
  of 0.069 and 0.089; 256 channels 0.014 of 0.057 and 0.078; 512 channels 0.008 of 0.035 and 0.063. The folded
  up linear with two terms is 0.01 to 0.03 ms of each decoder `dw_g` (compare the two columns of each level).
- **The convolution at 64 channels is not bound by the bytes it reads**: a 2D-tile version that loads a value
  word 2.5 or 1.9 times per pixel instead of 3.75 times is not faster (below). What bounds it instead was not
  established; the candidate is the number of resident warps (63 to 72 registers: 28 to 32 warps per SM of 48
  possible) times the latency of a CTA, as round two concluded.
- **The 512-channel kernels run 40 windows on 26 SMs at one CTA per SM**: a full wave and a wave of 14, so 23 %
  of the SM time is idle, and no grain finer than a window exists inside the kernel (the attention needs the
  window's 64 tokens in one CTA's shared memory). 80 half-jobs would need four waves of 26, which is the same
  makespan. Round two's "skipping the padded row tiles gains nothing" follows from this.
- **Reading the 35 MB state of level 0 costs the 64-channel encoder kernel 0.04 to 0.07 ms** (three sessions:
  0.335 against 0.289, 0.371 against 0.303, 0.351 against 0.311 with the pooled field as input), and writing the
  pooled field costs `encoder.0.1` 0 to 0.04 ms (0.237 against 0.259, 0.272 against 0.268, 0.250 against 0.264
  to 0.287): its natural-order pooled write goes through a shared tile and two warp barriers. A pooled write in
  the kernel's own accumulator order (as `first` does when the state is in fragment order) would not have that
  cost; that is a change in `onepass32.cuh` (the `n32` track's file) plus a different permutation in the gather
  of `window_pair_e4<64, IN = 4>`. Not done.
- **Which one-term linear costs quality**: the down linear of level 0 (32 to 64 channels, two-term operand). With
  it the sequence `seq-003135` goes from 7.61e-5 to 8.18e-5 to 8.20e-5 (two masks); without it 7.86e-5 to
  7.89e-5 (three masks). It is also the largest single gain (0.015 ms: 138 K MMAs).
- **Frame medians cannot resolve 0.05 ms on this machine while other tracks compile.** The same DLL read 7.83 to
  8.99 ms within the session; three DLLs interleaved in blocks of six frames differ by +-0.1 ms in their medians
  from run to run. The difference per cycle of blocks (one block of each DLL back to back), median over 24 to 30
  cycles, has a robust standard error of 0.006 to 0.03 ms; hot node times, minimum of three alternating runs,
  repeat to 0.003 ms on most nodes. Both are in `work/` (`ab.py`, `nab.sh`).

## Tried and dropped (all measured here, 1080p, hot node times, minimum of the runs given)

| Attempt | Result |
|---|---|
| Two row tiles per job in the chained feed-forward phase at 256 channels (no spill, 141 to 143 registers) | 0.2961, 0.2839 ms (encoder, decoder kernel) against 0.2705, 0.2433 to 0.2563 with four (two sessions: 0.2847, 0.2840 against 0.2699, 0.2528). Slower by 0.026 ms a kernel. Kept as the shape parameter `RF`, default as the base |
| Four row tiles per job outside the chain, two inside, at 64 and 128 channels (`-DNR_PS_64=4421 -DNR_PF_64=2 -DNR_PS_128=4422 -DNR_PF_128=2`) | 64: 0.4022, 0.2963 against 0.3704, 0.2972. 128: 0.2598, 0.2533 against 0.2546, 0.2517. No gain |
| One head per attention chunk at 128 channels (24.1 KB of shared memory instead of 28.7 KB: four CTAs per SM) | one run: 0.2539, 0.2504 against 0.2576, 0.2517 (1 %, inside the noise of one run); not repeated: the card was not available |
| Four row tiles per job of the grouped phase at 512 channels (`-DNR_PF_512=4`; 255 registers, spills) | one run: 0.2355, 0.2188 against 0.2383, 0.2238 (1 to 2 %); not repeated |
| `dw_g` on 2D tiles at 64 and 128 channels: the CTA's units stacked vertically (2 or 4 rows by 32 pixels), a lane walks 8 columns and keeps three columns of U + 2 values, so a value word is loaded 2.5 (U = 2) or 1.9 (U = 4) times per pixel instead of 3.75; output bit-identical | 64 channels: 0.0917, 0.0908 (U = 2) and 0.1116, 0.1226 (U = 4) against 0.0886, 0.0882. 128 channels: 0.0804, 0.0763 and 0.0853, 0.1229 against 0.0699, 0.0774. Not faster; with U = 4 the CTA has 256 threads at 86 registers and two fit per SM. Not in the tree: `work/mid_tall.cuh`, `work/engine_tall.cu` |
| One-term down linear of level 0 as well (mask 0x0F0F) | 0.015 ms more (node 0.2886 to 0.2732), and the gate says WORSE (`seq-003135` x1.075). Left out of the recommended file; `q/rs0f0f.qcal` is that file |

Not built, with the reason:

- **SiLU on the raw accumulator** in `pair_ffn` (the `n32` track's fold: six instructions instead of seven). At 64
  channels the SiLU chain is about 4100 of 12 000 warp instructions per window, so the fold removes 5 % of the
  instructions of the two 64-channel kernels and less elsewhere: under 0.01 ms in all. It needs the expand
  weights of 16 layers quantized with a scale of at most 16 (the constants underflow FP16 otherwise) and
  therefore a new GPTQ run of those tensors.
- **A fragments held in registers across the units of a job** at 64 and 128 channels: 12 `ldmatrix` of about 700
  instructions per job, under 2 %.
- **A transposed value unit** (word stores instead of byte stores): 128 of about 12 000 warp instructions per
  window at 64 channels, 1 %.
- **Two windows per CTA** (to halve the weight stream where it bounds, 256 channels): 80 KB of shared memory,
  one CTA per SM, the chain still at four row tiles with spills; half of the MMAs would get twice the reuse.
  By the 256-channel measurement above that is at most 5 % of two kernels (0.026 ms) for a rewrite of the
  kernel's indexing. Impossible at 512 channels (shared memory).
- **Seven CTAs per SM at 64 channels**: needs shared tiles without their bank padding (14.3 KB) and at most 73
  registers (80 to 90 today). One step of occupancy is 3 % there (0.01 ms a kernel).
- **Decoder kernels stopped at the rows the picture needs** (as the 32-channel decoder kernels do): at 64
  channels 280 of 288 rows are needed, at 128 channels all of them: 0.008 ms.
- **Fewer registers in `dw_g<64>`** to fill the SM (48 warps instead of 28 to 32): not tried; the unrolled tap
  loop that issues its loads ahead is what holds the registers, and that unrolling was worth 0.07 ms in round two.

## What remains in this stage, and why I stop here

About 2.67 ms hot in 16 nodes (2.61 with the one-term file): the eight pair kernels 2.09 ms, the eight `dw_g`
0.58 ms. What the measurements of this round say about each lead of NATIVE N11:

1. **Pair kernels, instruction count per CTA / A fragments in registers / transposed value unit**: each is 1 to
   2 % of the 64-channel kernels and nothing elsewhere (counts above). Not worth the risk; not built.
2. **One-term down and up linears in the folded kernels**: done. 0.04 to 0.05 ms for all eight, 0.03 ms for the
   seven that pass the gate.
3. **`dw_g` at 64 and 128 channels, value rows staged**: the premise (the value loads bound the kernel) is
   wrong: reading the field half as often did not help. Not the floor in a proven sense, but the two shapes
   built here are slower.
4. **Occupancy and CTA shape**: the pair kernels are at the occupancy their shared tiles allow at every level;
   one more CTA per SM is worth 3 % at 64 channels and was inside the noise at 128.

What would move this stage by more than 0.1 ms is not a tuning step: the weight stream (125 to 190 MB per kernel)
and the window as the smallest unit of work are properties of "one CTA per window". A dense formulation of the
token-wise layers at 256 and 512 channels (operands in fragment order in global memory, many small CTAs, 10 to
12 MMAs per 512 weight bytes, as `global_dense_e4` does at 1024 channels) would remove both, at the price of the
state traffic that round two removed by pairing; the global kernels reach 9 to 10 M MMA per ms inside the graph,
these reach 7.7 to 9.5 M. I did not start it: the expected gain (10 to 20 % of four kernels, 0.1 to 0.2 ms) is an
estimate from another stage, and it is a rewrite of half of `pair.cuh`.

## How to build and reproduce

    # development build (SM120 image only) and the four-image and SM75-only builds, from swarm/r3/midwin
    sh work/build.sh dev.dll [-DNR_PS_128=4221 ...]
    cd native && CUDA_PATH="C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA\\v13.5" \
        powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1          # out/compact_nr.dll
    powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1 -Sm75Only -Out compact_nr_sm75.dll

    # the calibration file with one-term down (levels 1 to 3) and up (levels 0 to 3) linears: 220 MB, no GPU work
    ../../../.venv/Scripts/python.exe work/mkqcal.py ../../../native/out/model_dwconv.fp16.qcal \
        ../../r2/quant/q/allrs.qcal.pt q/rs0f0e.qcal 0x0F0E

    # hot node times, each spec three times, alternating (dll[@VAR=value,...], names from native/out)
    sh work/nab.sh <tag> 3 base compact_nr "compact_nr@NR_QCAL=C:/.../swarm/r3/midwin/q/rs0f0e.qcal"
    # frame times interleaved in one process, with the paired difference per cycle
    sh work/ab.sh 100 base compact_nr "compact_nr@NR_PAIR=31"
    # bit identity of smoke sequences, switches, FP16 path, SM75-only DLL
    sh work/final_checks.sh; sh work/switches.sh compact_nr.dll
    # quality gate (takes the lock itself; from the repository root)
    .venv/Scripts/python.exe tools/quality/gate.py swarm/r3/midwin/native/out/compact_nr.dll --quick
    .venv/Scripts/python.exe tools/quality/gate.py swarm/r3/midwin/native/out/compact_nr.dll --quick \
        --env NR_QCAL=swarm/r3/midwin/q/rs0f0e.qcal

## For the integrator

- Take `pair.cuh` and `mid.cuh` whole (the only edits in owned files: `work/pair.diff`, `work/mid.diff`).
  `engine.cu`: `work/engine.diff` is the reference (by function above). The patches `work/p1_engine.txt` and
  `p2_engine.txt` (`rep.py` format of round two) cover only the first two steps.
- `window_pair_e4` and `dw_g` changed signature at the template level only: `window_pair_e4<C, W, R, RQ, HC, IN,
  TAIL, DT = 2, RF = R>` and `dw_g<C, R, U, TERMS, UP>` with **`UP` = 1 now meaning one term** (it meant "the
  two-term up linear" in the base; the base's call is `UP = 2` now).
- **`NR_PAIR` default is 63.** Bit 32 makes `pipeline()` launch `encoder.0.1` with `pool_` as pooled output
  (`onepass32(states_[0], alt0_, w, h, block, nullptr, pool_, nullptr, {}, 0, order)`, the call that existed
  for `NR_RS_OLD=4`). If the `n32` track's merged `onepass32()` differs, that line is the place; with
  `NR_PAIR=31` nothing of this is used. Measure 31 against 63 after the merge: the gain is 0.04 to 0.07 ms in my kernel
  minus 0 to 0.04 ms in theirs today.
- **The calibration file is a choice for the integrator and the user**, not a default: the engine with
  `native/out/model_dwconv.fp16.qcal` as it is gives the base's picture bit for bit. `q/rs0f0e.qcal` (220 MB)
  is that file plus seven GPTQ tensors and the mask 0x0F0E; installed as `<weights>.qcal` (or `NR_QCAL`) it
  gives 0.03 to 0.04 ms and the quality numbers below. Any future file made by `tools/qcal/gptq.py` keeps
  working (its fourth field is 0); a file for this engine is made by `work/mkqcal.py` from it, or `gptq.py`
  could write the mask itself (`write(..., reserved)`; `--set all+rs` should then mean "down.1 to 3, up.0 to
  3" and keep `rs_terms` at -1).
- `NR_RS_TERMS=n` keeps its meaning (two terms in the first n levels) and still switches the 1024 boundary to
  one term below 5, which turns the `global` fold off as before; the pair folds now stay on for any value.
- The `intensity` track's field in `nr.h` and the head's scale are not in this copy; no conflict expected (no
  edit near `head`).

## Limits and what is unverified

- Timings were taken while six other tracks compiled and, for part of the evening, while the `host` track ran the
  game between my runs. The differences reported are interleaved or alternating; the absolute frame times are
  those of a loaded laptop (8.0 to 8.9 ms for the base) and should not be compared with the ledger's 7.95 ms.
- The gain of the default path (0.012 to 0.068 ms paired in six runs; by nodes 0.04 to 0.07 ms gained and 0 to
  0.04 ms given back in the other track's kernel) is at the edge of what the frame measurement resolves.
- The gate was run in `--quick` mode only (24 frames of each sequence with history, the six frames); the full
  mode (60 frames, synthetic images, 720p and 1440p, repeat) was not run: the card was shared with the game.
- The one-term files reuse the `quant` track's GPTQ tensors of the down and up linears
  (`swarm/r2/quant/q/allrs.qcal.pt`), made from second moments collected on the base engine of round two. They
  were not recomputed for today's engine (as for the block tensors at the merge of round two).
- One head per chunk at 128 channels and four grouped row tiles at 512 channels were measured once each.
- `sm_89` (RTX 40) compiles and was not run. The 256-channel pair kernel needs 255 registers per thread there
  too. The SM75-only DLL and the FP16 path are bit-identical to the base's (smoke sequence, 1080p and 720p) and
  were otherwise not exercised.
- Sizes checked for bit identity: 1920x1080, 1280x720, 2560x1440, 1000x600, 64x64 (smoke sequence of six
  frames with motion), and the gate's 54 frames. 4K was not run.

## Ledger rows (ready to paste)

Machine A as in the ledger; processor loaded by six other tracks during every row.

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | native, V1 FP8, round-three track `midwin` (`swarm/r3/midwin/native/out/compact_nr.dll`, four images): level-0 average written by `encoder.0.1` and read by the 64-channel window kernel (`NR_PAIR` bit 32) | DWConv, `.qcal` and `.gcal` present | A, native | 1920×1080 | 8.12 to 8.33 ms (base 8.12 to 8.37 in the same runs) | interleaved in one process, four runs of 29 cycles of 6-frame blocks: difference to the base per cycle -0.034 ± 0.018, -0.012 ± 0.006, -0.067 ± 0.026, -0.068 ± 0.017 ms; same DLL with `NR_PAIR=31` -0.016, -0.005, -0.042, +0.017; a second copy of the base +0.005 ± 0.018; output bit-identical to the base (five sizes, gate 54/54); stage nodes hot 2.737 → 2.666 ms (minimum of three alternating runs) | [docs/reports/round3/midwin.md](../../docs/reports/round3/midwin.md) |
| 2026-12-22 | the same DLL with `swarm/r3/midwin/q/rs0f0e.qcal`: one E4M3 term in the down linears of levels 1 to 3 and the up linears of levels 0 to 3, GPTQ tensors of round two | DWConv | A, native | 1920×1080 | 8.07 to 8.32 ms | same three runs: -0.091 ± 0.033, -0.055 ± 0.010, -0.126 ± 0.054 ms against the base; gate quick PASS: MSE against FP16 1.17e-4 (base 1.17e-4), 7.86e-5 (7.61e-5), six frames 1.64e-4 (1.60e-4); with the down linear of level 0 as well (`rs0f0f.qcal`) 1.18e-4, 8.18e-5, 1.63e-4: WORSE | [docs/reports/round3/midwin.md](../../docs/reports/round3/midwin.md) |
| 2026-12-22 | the same DLL, default and with `rs0f0e.qcal` | DWConv | A, native | 1280×720 | 4.385 and 4.369 ms (base 4.368) | one run of 39 cycles: +0.004 ± 0.018 and +0.008 ± 0.019 ms against the base: no difference resolved | [docs/reports/round3/midwin.md](../../docs/reports/round3/midwin.md) |
| 2026-12-22 | the same DLL, default and with `rs0f0e.qcal` | DWConv | A, native | 2560×1440 | 13.556 and 13.524 ms (base 13.536) | one run of 29 cycles: +0.024 ± 0.027 and -0.003 ± 0.035 ms: no difference resolved | [docs/reports/round3/midwin.md](../../docs/reports/round3/midwin.md) |
| 2026-12-22 | diagnostic, `window_pair_e4`: occupancy lowered with `NR_PAIR_PAD` | DWConv | A, native | 1920×1080 | n/a (node times) | 64 channels 6 → 5 CTAs per SM +3 % (0.297 → 0.307 ms), → 3 +11 to +17 %; 128 channels 3 → 2 +12 to +21 % (0.255 → 0.308). 256 channels, chained phase with two row tiles instead of four: +0.026 ms a kernel although it removes the spills (255 → 143 registers) | [docs/reports/round3/midwin.md](../../docs/reports/round3/midwin.md) |
| 2026-12-22 | diagnostic, `dw_g` stopped after the convolution (`-DNR_MID_STOP=1`) | DWConv | A, native | 1920×1080 | n/a (node times) | convolution share: 64 channels 0.052 of 0.095 ms, 128 channels 0.022 of 0.069, 256 channels 0.014 of 0.057, 512 channels 0.008 of 0.035. A 2D-tile convolution that loads the value field 2.5 or 1.9 times per pixel instead of 3.75 times: 0.092 and 0.112 ms against 0.089 at 64 channels: not faster | [docs/reports/round3/midwin.md](../../docs/reports/round3/midwin.md) |

## Proposed doc text (NATIVE, next section)

For the section of NATIVE.md that describes round three (the `midwin` paragraph and the lists):

**What the track did.** `midwin`: 64 to 512 channels | `pair.cuh`, `mid.cuh`, `engine.cu` | The last 32-channel
block of the encoder writes the 2x2 average of its output (`onepass32_e4` MODE 2) and the 64-channel window
kernel reads that instead of pooling the 35 MB state itself (`NR_PAIR` bit 32; output bit-identical). The folded
down and up linears exist with one E4M3 term (`window_pair_e4<..., DT>`, `dw_g<..., UP>`), chosen per linear by a
mask that a calibration file carries (`NR_RS_ONE`: bit l the down linear of level l, bit 8 + l the up linear);
`swarm/r3/midwin/q/rs0f0e.qcal` runs seven of the eight linears of levels 0 to 3 with one term and passes the
gate. | 0.02 to 0.04 ms, and 0.04 to 0.06 ms more with the file.

**Findings.**
- Every pair kernel streams the weights of its two blocks once per window: 125 to 190 MB per kernel at every
  level, which is why the four levels cost the same. Their 20.0 M MMAs take 2.09 ms, 65 % of the card's rate.
- A weight fragment that feeds four row tiles is worth more than registers: the 256-channel pair kernel needs
  255 registers and spills, and is 0.026 ms faster than the shape without spills.
- Occupancy: one CTA per SM less costs 3 % at 64 channels and 12 to 21 % at 128 channels.
- The 512-channel kernels are two waves of windows (26 + 14 on 26 SMs); nothing inside a window shortens them.
- `dw_g` at 64 channels is half convolution, and the convolution is not bound by the bytes it reads.
- The down linear of level 0 is the one-term linear that costs quality (7.6e-5 to 8.2e-5 on `seq-003135`).
- On a loaded machine only per-cycle differences of interleaved blocks and hot node minima resolve 0.05 ms.

**Switches added.** `NR_PAIR` bit 32 (default mask 63): the level-0 average is written by `encoder.0.1` and read
by the 64-channel window kernel. `NR_RS_ONE` (bit mask, default 0, or the fourth term field of the calibration
file's header): down (bit l) and up (bit 8 + l) linears that run one E4M3 term; 0x0F0E is the file
`rs0f0e.qcal`. `NR_PAIR_PAD=<bytes>`: diagnostic, extra shared memory per window CTA. Build-time shapes:
`-DNR_PF_<C>` (row tiles per job of the chained feed-forward phase). `NR_RS_TERMS=0` no longer turns the pair
folds off.

**Tried and dropped.** `midwin`: two row tiles in the chained phase at 256 channels; four row tiles outside the
chain at 64 and 128; `dw_g` on 2D tiles (value field read half as often, not faster); one head per chunk at 128
channels and four grouped row tiles at 512 (1 to 2 %, measured once); the one-term down linear of level 0
(quality).

**Next (estimates).** The pair kernels' remaining 0.7 ms over the MMA floor is the weight stream and the window
granularity of "one CTA per window"; a dense formulation of the token-wise layers at 256 and 512 channels (as
`global_dense_e4`) is the route, 0.1 to 0.2 ms by the global stage's rate, a rewrite. A pooled write in
accumulator order in `onepass32_e4` would keep the 0.04 to 0.07 ms that the 64-channel kernel gains and that
`encoder.0.1` partly gives back.

## Files

- `swarm/r3/midwin/native/pair.cuh`, `mid.cuh`, `engine.cu` (edited); `native/out/compact_nr.dll` (four images),
  `compact_nr_sm75.dll`, `base.dll` (the round's base), `f1.dll` (SM120-only build of the same sources), and the
  experiment builds `v1`, `v2`, `v3`, `s1`, `s2`, `t2`, `t4`, `stop1`.
- `swarm/r3/midwin/q/rs0f0e.qcal`: the calibration file of `native/out` plus seven GPTQ tensors, mask 0x0F0E
  (one-term down linears of levels 1 to 3 and up linears of levels 0 to 3). `q/rs0f0f.qcal`: all eight.
- `swarm/r3/midwin/work/`: `rep.py` and the patches `p1_*` to `p5_*`; `build.sh`, `nab.sh`, `nab.py`, `ab.sh`,
  `ab.py`, `dump.sh`, `cmp.py`, `final_checks.sh`, `switches.sh`, `quality.sh`, `mkqcal.py`; node logs
  `nab/t1` to `t7` with their summaries `nab_t*.txt`; `ab_*.txt`, `ab2_*.txt`, `ab3_control.txt`;
  `final_checks.txt`, `switches.txt`, `dump_d1.txt`, `dump_d2.txt` (the dumps themselves were deleted);
  `gate_*.txt` and `.json`; `engine.diff`, `pair.diff`, `mid.diff`; `mid_tall.cuh` and `engine_tall.cu` (the 2D-tile
  `dw_g`, not in the tree); `build_*.log` (register counts per kernel: `--resource-usage`).
