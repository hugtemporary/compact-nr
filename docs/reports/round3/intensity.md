# Round 3, track `intensity`: run-time output intensity in the engine

Date: 2026-12-22. Machine A (RTX 5060 Laptop GPU, 8 GB, driver 621.47), shared with six other tracks (every GPU
command under `tools/gpu.sh`). Base: `native/out/compact_nr.dll` and `native/out/compact_nr_sm75.dll` as they
stand. Weights `native/out/model_dwconv.fp16` with its `.qcal` and `.gcal`. Reference: `weights/e2e_distill_0007000.pt`
through `tools/reference/model_compact_te.py`, loaded as `native/compare.py` does, with `rgb_divisor = 2 / F`
(F = intensity; `inf` at 0).

Deliverables: `swarm/r3/intensity/native/` (sources and `out/compact_nr.dll`, `out/compact_nr_sm75.dll`),
`swarm/r3/intensity/intensity.patch` (every edit, applies with `patch -p1 --binary` from the repository root),
`swarm/r3/intensity/tools/` (patched copies of `run_frame.py` and `replay/replay.py`), `native/out/examples_intensity/`
(pictures for the user), scripts and logs in `swarm/r3/intensity/work/`.

## 1. Result

- **The interface of RULES.md is implemented as fixed**: `NR_INTENSITY = 4`, `float intensity` after
  `motion_scale_y` (the struct stays 64 bytes), `neural = clamp(frame + head_rgb × F / 2, 0, 1)` with F clamped to
  [0, 2], 1.0 without the flag. It is honoured **per frame** on every path that runs: V1 FP8 (default), FP16
  (`NR_FP16=1`), `NR_ONEPASS=0`, `NR_ONEPASS_HEAD=0`, `NR_ONEPASS_COMPOSE=1`, `NR_RS_OLD=1`, the SM75-only DLL, the
  SM80 image. Changing F rebuilds nothing (no graph, weights or engine object), costs no host call and no GPU work.
- **Bit-identical to the base without the flag and with the flag at 1.0**: the four-image DLL on nine paths (V1
  default, `NR_FP16=1`, `NR_ONEPASS=0`, `NR_ONEPASS_HEAD=0`, `NR_RS_OLD=1`, `NR_ONEPASS_COMPOSE=1`,
  `NR_FP16=1 NR_RS_OLD=1`, `NR_QCAL=0`, the §N9 path), the SM75-only DLL on two (`NR_ALLOW_NEWER_SM=1`, with and
  without `NR_RS_OLD=1`), the SM80 image with `NR_FP16=1` (against the base's FP16 path); 1280×720, five frames
  (reset, three with motion and history, reset). The quality gate in full mode without the flag: **PASS, every
  frame of every set bit-identical to the base** (FP8 and FP16, both sequences, six frames at four sizes, the ten
  synthetic images, the repeat run).
- **Matches the PyTorch reference at every intensity** (FP16 path, 1280×720, history on): max **1 code** at F = 0,
  0.5, 1, 1.5 and 2, mean 0.00 to 0.06 code; the SM75 and SM80 images give the same. On the two in-game sequences
  with history (30 frames): FP16 against PyTorch MSE 6.5e-8 to 7.0e-7 at F = 0, 0.5 and 2.
- **At 0.0 the output equals the input** wherever history does not blend: bit for bit on every still (smoke frames
  0 and 4, the frame whose history matches its input, all six real frames per the gate's semantic check below).
  With history, the reference and the engine still blend in the warped history at F = 0 (lift −0.02 code on both
  captures): 0 means "no residual", not "network off".
- **FP8 against FP16 scales as F²**: MSE on the in-game sequences 8.0e-6 / 6.7e-6 at 0.25, 2.6e-5 / 2.0e-5 at
  0.5, 1.12e-4 / 7.6e-5 at 1.0, 6.7e-4 / 3.6e-4 at 2.0 (seq-004102 / seq-003135, mean of 30 frames). Above 1.0
  the FP8 error grows a little faster than F² (gate at 2.0: 1.15 to 1.5 times the F²-scaled base).
- **No measurable cost**: 1080p interleaved, five runs, base 8.11 to 8.34 ms (laptop drift); new − base −0.021 to
  +0.033 ms over ten pairs (flag off, flag at 0, 0.25, 0.5, 1.0, 2.0), mean +0.006 ms. The same binary at two
  intensities differs by as much in one run (0.054 ms): that is the noise floor. Per graph node: compose 0.190 →
  0.193 ms, `last` 0.928 → 0.924 ms.
- **No hitch**: changing F on every 4th frame or on every frame, the frame after a change takes 8.000 / 8.097 ms
  (median) against 8.046 / 7.964 ms steady; `nr_enqueue` costs the host 0.02 to 0.04 ms either way.
- **What the brightening becomes** (FP8, frames 10 to 29 with history, mean out − in in codes):

  | F | seq-004102 mean | 0-32 | 32-64 | 64-128 | 128-255 | seq-003135 mean | 0-32 | 32-64 | 64-128 | 128-255 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 0.25 | +1.50 | +0.44 | +1.58 | +1.74 | +1.18 | +1.27 | +0.66 | +1.79 | +1.78 | +0.09 |
  | 0.5 (NVIDIA) | +3.08 | +0.77 | +3.15 | +3.60 | +2.88 | +2.63 | +1.30 | +3.62 | +3.63 | +0.35 |
  | 0.75 | +4.73 | +0.94 | +4.71 | +5.59 | +4.91 | +4.09 | +2.06 | +5.51 | +5.59 | +0.72 |
  | 1.0 (today) | +6.45 | +0.99 | +6.27 | +7.70 | +7.34 | +5.63 | +2.74 | +7.44 | +7.67 | +1.11 |

  The lift is close to linear in F. Example pictures for the user to choose the default from:
  `native/out/examples_intensity/` (§6).

## 2. How it works

- **ABI.** `nr.h` as RULES.md fixes it. With the flag, F is clamped to [0, 2]; a NaN or an infinity is refused
  like an invalid motion field (`nr_enqueue` returns 1, `nr_error()` = `invalid intensity`, the frame is not run
  and the seed does not advance). Unknown flag bits are still refused. `vodka_bridge.cpp` builds its `NrFrame`
  with `{}`, so it keeps working unchanged (field 0, flag off, F = 1).
- **The factor is a field of the frame slot.** `enqueue` already writes a `FrameData` into a device slot with
  `set_frame<<<1,1>>>` before it launches the CUDA graph (addresses, pitches, motion, seed, history flag).
  `FrameData` gets `__half residual_scale = half(F × half(1 / divisor))`, written by the same `set_frame`. Nothing
  in the graph, the weights or the engine object changes; there is no host API call and no extra copy. The value
  travels in stream order with its frame, so frames already queued keep their own intensity.
- **The compose reads it through a pointer.** `Conditioning` (a by-value argument of the compose kernels) gets
  `const __half* residual_scale = &frame_slot->residual_scale`, set once in `Engine::allocate`.
  `compose_pixel` (`resample.cuh`) and `compose` (`kernels.cuh`) multiply the residual by `*control.residual_scale`
  where they multiplied by the constant `control.inverse_divisor`. Every compose of the engine is one of these two
  functions: `compose4` (V1 default), `head_compose<true|false>` (V1 with `NR_ONEPASS_HEAD=0` or `NR_ONEPASS=0`,
  the FP16 path, the SM75 and SM80 images), the compose inside `last` (`NR_ONEPASS_COMPOSE=1`, through
  `Compose32.control`) and `compose` (`NR_RS_OLD & 1`). A pointer rather than a by-value field because the
  one-pass `last` kernel loads its `FrameData` at kernel start: a field read there would hold a register through
  the whole kernel (§5).
- **Only the RGB residual is scaled.** The blend logit (`head[3]`), the blend weight, the history blend and both
  clamps are untouched.
- **History follows the reference.** The reference blends `neural` (already scaled) with the warped history and
  returns it, and that return is the next frame's history (`tools/replay/replay.py`: `history = result`). The
  engine stores the same thing: `history_` is the blended output at the frame's intensity, and the network's
  history input (channels 7 to 9) is that picture. After a slider move the residual changes on the next frame;
  the history part follows at the blend weight (mean 0.02 to 0.04 per frame on seq-004102,
  `native/out/replay/game-004102/report.md`).
- **Precision.** For both weight files the divisor in the header is 2.0, so the factor is `half(F × 0.5)`. At 1.0
  that is exactly the constant used before (0.5): bit-identical output. 0.25, 0.5, 0.75, 1.5 and 2.0 are exact in
  FP16; any other F is rounded to 11 bits (relative error ≤ 2^-11 of the residual, below 0.01 code). The
  reference divides in FP32; the engine multiplies in FP16 as it did before.
- **F is relative to the weight file's divisor** (`head × F / divisor`); every existing file has divisor 2.0, so
  this is RULES.md's `head × F / 2`.

## 3. Edits, by file and function

All edits are in `swarm/r3/intensity/intensity.patch` (also the patched Python tools). Line numbers are in
`swarm/r3/intensity/native/`. Untouched: `onepass32.cuh`, `features16.cuh`, every other kernel header,
`vodka_bridge.*`, `build.ps1`, `compile.cmd`.

| File | Where | Edit |
|---|---|---|
| `nr.h` (owned) | enum, `NrFrame`, comment | `NR_INTENSITY = 4`; `float intensity;` after `motion_scale_y`; four comment lines on the semantics |
| `kernels.cuh` | `struct FrameData` (l. 11) | `__half residual_scale;` appended after `use_history` (size stays 64 bytes) |
| `kernels.cuh` | `struct Conditioning` (l. 21-23) | `const __half* residual_scale;` appended after `inverse_divisor` (14 → 24 bytes as a kernel argument) |
| `kernels.cuh` | `compose` (l. 171) | `control.inverse_divisor` → `*control.residual_scale` |
| `resample.cuh` | `compose_pixel` (l. 310) | `control.inverse_divisor` → `*control.residual_scale` |
| `engine.cu` | `Engine::enqueue` (l. 326) | flag mask `~(NR_RESET \| NR_MOTION \| NR_INTENSITY)` |
| `engine.cu` | `Engine::enqueue` (l. 337-344) | compute `residual_scale` (default `conditioning_.inverse_divisor`; with the flag: refuse non-finite, clamp to [0, 2], `__float2half(F × __half2float(conditioning_.inverse_divisor))`) before the `FrameData` is built |
| `engine.cu` | `Engine::enqueue` (l. 352) | `residual_scale` as the last `FrameData` initializer |
| `engine.cu` | `Engine::allocate` (l. 980) | `conditioning_.residual_scale = &frame_->residual_scale;` right after `frame_` is allocated |
| `engine.cu` | `Engine::warm` (l. 1850) | the warm-up `FrameData` gets `conditioning_.inverse_divisor` as its last initializer (warm-up, profile and capture run at 1.0) |
| `smoke.py` (bindings) | `Frame`, `run`, `main` | `("intensity", c_float)` appended to `_fields_`; `NR_RESET, NR_MOTION, NR_INTENSITY`; `--intensity F` sets the flag and the field |
| `compare.py` | `main` | `--intensity F`: the reference runs with `rgb_divisor = 2 / F` (`inf` at 0) |
| `tools/run_frame.py` | `main` | `--intensity F[,F...]`: one fresh engine per value (noise seed 1 for each), outputs `<stem>_output_i<F>.png` when several; without the option, as before |
| `tools/replay/replay.py` | `run_engine`, `run_torch`, `report`, `main` | `--intensity F`: engine paths set the flag and the field, the torch path `rgb_divisor = 2 / F`; printed in the report's options line |

**For the integrator (n32 is changing the same kernels):** nothing of this touches `onepass32.cuh` or
`features16.cuh`, and at 19:12 no other track had changed `kernels.cuh` or `resample.cuh`. The `host` track's copy
has the same `NrFrame` (field and flag at the same place, other comments) and the same one-line flag mask in
`Engine::enqueue` (accepted, not applied): take this track's `nr.h` and `enqueue`, which apply it. If the
compose moves (for example into `last`), the rule is: wherever `head_rgb` is multiplied by
`control.inverse_divisor`, multiply by `*control.residual_scale` instead, and keep `Compose32.control` /
`conditioning_` as the source of the pointer. `conditioning_.residual_scale` must be set before the first
`pipeline()` (it is, in `allocate`). The copies of `tools/` in this folder also point at this track's DLL and add
`native/out` as a DLL directory; the patch carries only the `--intensity` changes.

## 4. Build and reproduce

```sh
# from the repository root, Git Bash; CUDA_PATH = the 13.5 toolkit
powershell -NoProfile -ExecutionPolicy Bypass -File swarm/r3/intensity/native/build.ps1                                  # four images, 890 s on the shared machine
powershell -NoProfile -ExecutionPolicy Bypass -File swarm/r3/intensity/native/build.ps1 -Sm75Only -Out compact_nr_sm75.dll  # 74 s
cmd //c swarm\\r3\\intensity\\work\\dev80.cmd sm80ptx.dll      # SM80 image as PTX only (JIT on this card), 34 s
W=swarm/r3/intensity/work
# bit-identity: one lock, several configurations, each a private DLL copy with its switches -> work/dumps/<name>.npz
sh tools/gpu.sh python $W/batch.py fin_fp16_base=native/out/compact_nr.dll@NR_FP16=1 fin_fp16_new=swarm/r3/intensity/native/out/compact_nr.dll@NR_FP16=1 "fin_fp16_new1=swarm/r3/intensity/native/out/compact_nr.dll@NR_FP16=1#1.0"
python $W/same.py $W/dumps/fin_fp16_base.npz $W/dumps/fin_fp16_new.npz $W/dumps/fin_fp16_new1.npz
# reference and FP8/FP16 at five intensities (720p smoke sequence)
sh $W/refcmp.sh swarm/r3/intensity/native/out/compact_nr.dll fin "0 0.5 1 1.5 2"
# in-game sequences with history, all intensities under one lock per sequence, then the reports
sh $W/sweep.sh seq-004102 "0 0.25 0.5 0.75 1 1.5 2" "0 0.5 2"; sh $W/sweep.sh seq-003135
# speed: interleaved, three engines per process (six engines at 1080p oversubscribe the 8 GB card)
sh tools/gpu.sh sh $W/timing2_inner.sh          # five A/B runs
sh tools/gpu.sh python $W/hitch.py swarm/r3/intensity/native/out/compact_nr.dll 200
# gate
.venv/Scripts/python.exe tools/quality/gate.py swarm/r3/intensity/native/out/compact_nr.dll
.venv/Scripts/python.exe tools/quality/gate.py swarm/r3/intensity/native/out/compact_nr.dll --quick --intensity 0.5
# example pictures from the sweep (FP8 frame 29)
CROP=560,280,960,540 python $W/examples.py native/out/examples_intensity "0.25=$W/replay/seq-004102_i0.25:29" ...
```

Logs: `work/ident_final.log`, `work/refcmp_fin.log` (four-image DLL; `refcmp_dev.log`, the SM120-only build of the
same sources, gave the same numbers to the last digit), `work/sm75.log`, `work/sm80.log`, `work/sweep.log`, `work/timing2.log`, `work/gate.log` (+ `gate_*.json`),
`work/replay/<seq>_i<F>/report.md`.

## 5. Quality and speed numbers

### Bit-identity (1280×720, smoke sequence: reset, three frames with motion and history, reset)

| DLL | Paths | Flag off | Flag at 1.0 |
|---|---|---|---|
| four-image | V1 default, `NR_FP16=1`, `NR_ONEPASS=0`, `NR_ONEPASS_HEAD=0`, `NR_RS_OLD=1`, `NR_ONEPASS_COMPOSE=1`, `NR_FP16=1 NR_RS_OLD=1`, `NR_QCAL=0`, §N9 path | identical, 9/9 | identical, 9/9 |
| SM75-only (`NR_ALLOW_NEWER_SM=1`) | default, `NR_RS_OLD=1` | identical | identical |
| SM80 image (PTX only, JIT; `NR_FP16=1`) | FP16, against the base four-image FP16 path | identical | identical |
| four-image, gate full (no flag) | both sequences 60 frames, six at 720p/1080p/1366×768/1440p, synthetic | identical to base FP8 on every frame; FP16 check identical; repeat identical: PASS | — |

### Against the PyTorch reference (FP16 path, same smoke sequence, `compare.py --intensity F`)

| F | four-image, FP16 path: mean / max (codes) | SM75-only | SM80 image |
|---|---|---|---|
| 0 | 0.000 on frames 1, 2, 5; 0.012 to 0.013 on 3, 4 / 1 | same | same |
| 0.5 | 0.024 to 0.030 / 1 | 0.025 to 0.031 / 1 | 0.024 to 0.030 / 1 |
| 1.0 | 0.032 to 0.036 / 1 | — | — |
| 1.5 | 0.042 to 0.043 / 1 | — | — |
| 2.0 | 0.051 to 0.053 / 1 | 0.053 to 0.057 / 1 | 0.051 to 0.053 / 1 |

### FP8 against FP16 at each intensity

| F | smoke 720p MSE (5 frames) | seq-004102 MSE mean (max), 30 frames | seq-003135 | six frames (gate quick), mean (worst) |
|---|---|---|---|---|
| 0 | 0 on stills; 8.3e-6 on the two frames whose history disagrees with the input (blend weights differ) | 4.7e-7 (8.7e-7) | 4.5e-7 (5.6e-7) | 0: FP8 = FP16 = input, bit for bit |
| 0.25 | — | 8.0e-6 (1.16e-5) | 6.7e-6 (7.1e-6) | — |
| 0.5 | 3.2e-5 to 4.6e-5 | 2.56e-5 (4.17e-5) | 1.96e-5 (2.16e-5) | 4.19e-5 (6.05e-5) |
| 0.75 | — | 5.80e-5 (8.70e-5) | 4.23e-5 (4.77e-5) | — |
| 1.0 | 1.2e-4 to 1.7e-4 | 1.12e-4 (1.67e-4) | 7.62e-5 (8.33e-5) | 1.60e-4 (2.34e-4) |
| 1.5 | 2.7e-4 to 4.1e-4 | 3.12e-4 (4.16e-4) | 1.83e-4 (2.13e-4) | — |
| 2.0 | 4.8e-4 to 8.6e-4 | 6.65e-4 (8.51e-4) | 3.58e-4 (4.10e-4) | 6.32e-4 (9.29e-4) |

In-game, each path starts from its own still (`--seed-history own`), frames 0 to 29. FP16 against PyTorch on the
same runs: seq-004102 6.5e-8 (F = 0), 3.1e-7 (0.5), 6.3e-7 (2); seq-003135 9.0e-8, 3.8e-7, 7.0e-7. Full tables
(lift per frame, grain, flicker): `work/replay/<seq>_i<F>/report.md`.

### Quality gate (`tools/quality/gate.py`, `docs/quality-gate.md`)

| Run | Verdict | Why |
|---|---|---|
| full, no flag | **PASS** | bit-identical to the base on every set (see above) |
| quick, F = 0.5 | WORSE | one criterion: error flicker on seq-003135 0.844 codes against the base's 1.55 scaled by F (0.775, tolerance ×1.05). Error flicker does not scale with F (part of the FP8 error is in the blend weight, which F does not touch): in absolute terms it falls from 1.55 to 0.84. MSE 0.22 to 0.26 of the base (F² = 0.25), signed halved; semantic check OK (FP16 at 0.5 = in + 0.5 × (FP16 at 1 − in) within 0.25 code on average, no pixel beyond 1.8) |
| quick, F = 2.0 | WORSE | the FP8 error grows faster than F²: MSE 1.15 to 1.5 times the F²-scaled base, worst 64×64 tile 2.7e-3 to 5.6e-3, highlights (128-255) +1.9 to +2.7 codes over FP16 (base +0.03 to +0.86), grain ratio on the six frames 6.7 (FP16 4.1). Semantic check OK (0.50 code, no pixel beyond 2.5). A property of FP8 at high intensity, not of this change |
| quick, F = 0 | WORSE | only because the base is scaled by F = 0: error flicker 0.05 / 0.06 code against 0, worst tile 3.8e-6 against 0, drift 0.93 against 0.66 (seq-004102). The six frames: FP8 = FP16 = input bit for bit (MSE 0, semantic check mean 0.00 exactly); sequences MSE 4.1e-7 / 4.6e-7 (the history blend), lift 0.0 except −0.1 to −0.2 code in 128-255 |

The gate's own note says its scaling of the base for F ≠ 1 is approximate; "WORSE" at 0.5 and at 0 comes from
that (worth a note to the `gate` track: error flicker and drift do not scale with F, and at F = 0 every scaled
base number is zero).

### Speed (1920×1080, V1 default, `work/ab.py`: three engines per process, interleaved blocks of six frames, 240 timed frames per DLL per run; all in one hold of the lock)

| Run | Base | New, flag off | New, flag on |
|---|---|---|---|
| 1 | 8.340 | 8.373 (+0.033) | F 0.5: 8.320 (−0.021) |
| 2 | 8.322 | — | F 1.0: 8.347 (+0.025); F 0: 8.314 (−0.008) |
| 3 | 8.206 | 8.213 (+0.007) | F 2.0: 8.202 (−0.004) |
| 4 | 8.141 | 8.146 (+0.005) | F 0.25: 8.139 (−0.002) |
| 5 | 8.107 | 8.119 (+0.012) | F 1.0: 8.121 (+0.014) |

Medians in ms. Ten differences, −0.021 to +0.033, mean +0.006 ms. The flag and the value change nothing in the
code that runs, so the spread between "flag off" and "flag at 0.5" in run 1 (0.054 ms) is the noise floor.

Per graph node (`NR_NODES=1`, median of 9, 1080p): compose4 0.190 → 0.193 ms, `last` (one-pass + head) 0.928 →
0.924 ms, features 0.197 → 0.202 ms, sum of 67 nodes 7.734 → 7.755 ms. `smoke.py` 1080p median 7.959 (base) and
7.904 ms (new), back to back.

Hitch (`work/hitch.py`, one engine, 1080p, history on, 200 frames per phase in this order):

| Phase | Frames | GPU median (max) | `nr_enqueue` host median (max) |
|---|---|---|---|
| steady, F = 1.0 with the flag | 200 | 8.046 (10.20) ms | 0.038 (0.13) ms |
| F changes every 4th frame | 50 after a change | 8.000 (8.52) ms | 0.030 (0.21) ms |
| | 150 others | 8.005 (9.33) ms | 0.033 (0.17) ms |
| F changes every frame | 200 | 8.097 (8.80) ms | 0.029 (0.15) ms |
| steady again | 200 | 7.964 (9.26) ms | 0.018 (0.22) ms |

### Code generation (`cuobjdump -res-usage` / `-sass`, sm_120, SM120-only build of the same sources against the base)

Registers, stack and shared memory are the base's for every kernel except `onepass32_e4<4,1,1,1,1>` (the
default `last`): 130 → 128 registers. 196 of 209 functions have identical SASS. The others: `compose4`,
`compose`, `head_compose<true|false>`, `set_frame` (the new field), the three `last` (MODE 1) instances (the
compose branch, which runs only with `NR_ONEPASS_COMPOSE=1`, now loads the factor, and ptxas schedules the
kernel differently; in the default instance the same 44 MMAs and the same instructions in another order), and `features16`, `features`, `features_fused`, `lift_fused<true|false>`,
which differ only in constant-bank offsets (the larger `Conditioning` moves the arguments after it).

## 6. Example pictures for the user (`native/out/examples_intensity/`)

Frame 29 of each in-game sequence (with history from frame 0), V1 FP8 path, this DLL:

- `seq-004102_f0029_grid_half.jpg`, `seq-003135_f0029_grid_half.jpg`: the whole frame at half size, six tiles:
  input (network off), 0.25, 0.5 (the original NVIDIA strength), 0.75, 1.0 (today's picture), 1.5.
- `*_grid_crop.jpg`: the same six as 960×540 crops at full resolution (swimmer and water).
- `*_f0029_input.png`, `*_f0029_i0.25.png` … `*_i1.5.png`: full 1080p frames, to flip between in an image viewer
  (the brightness difference is easier to judge flipping than side by side).

The user picks the default; the engine's default without the flag stays 1.0 (RULES.md). From the table in §1:
0.5 halves the lift (+2.6 to +3.1 codes on the frame, +3.6 in the midtones), 0.75 gives +4.1 to +4.7.

## 7. Tried and dropped

- **The factor as a `FrameData` field read from the by-value frame** (first build). `compose_pixel` already gets
  the frame by value, so `frame.residual_scale` was the smallest edit. But the one-pass `last` kernel copies its
  `FrameData` at kernel start (for its optional compose stage), so the field held a register through the whole
  kernel even when that stage is off: 130 → 132 registers in the default `last`, 165 → 170 in the instance with
  two-term value and project weights (`onepass32_e4<4,1,1,2,1>`: `NR_FP8_TERMS` ≥ 2 with `NR_ONEPASS_TERMS` 112
  or 122), which at 170 (allocated as 176) fits two CTAs per SM instead of three. Replaced by the pointer before any timing; not timed.
- **Considered, not built: patching the compose node's kernel argument in the instantiated graph**
  (`cudaGraphExecKernelNodeSetParams` when F changes). It leaves every kernel untouched, but needs the node and
  argument index of each compose variant (four kernels plus `last` with `Compose32`), a host API call per change,
  a separate path for `NR_STATS` (uncaptured), and it breaks silently if a compose kernel's arguments are
  reordered. The frame slot does the same with no host work and stays in stream order by construction.
- **Timing with six engines in one process** (the first A/B attempt): six 1080p engines oversubscribe the 8 GB
  card and every engine slows down (21 ms, and 44 ms for the sixth): `work/timing_6engines_invalid.log`,
  discarded. An earlier five-engine run of the SM120-only build (9.06 to 9.18 ms for all) is discarded for the
  same reason. Three engines per process: 8.1 to 8.3 ms, the usual figure.

## 8. Limits and what is not verified

- Not run on an RTX 20, 30 or 40 card. The SM75 image ran through `NR_ALLOW_NEWER_SM=1` (JIT), the SM80 image
  as a PTX-only build JIT-compiled for this card with `NR_FP16=1`; the `sm_80` and `sm_89` SASS of the four-image
  DLL were not executed (as before this round).
- Not run in game: the `host` track wires `nr_d3d12_set_intensity` and `LARP_COMPACT_NR_INTENSITY`. The adapter
  only has to set `NR_INTENSITY` and `intensity` on every `NrFrame`; the engine keeps no state for it.
- The transition after a slider move was timed (no hitch) but not looked at in pictures: the residual follows on
  the next frame, the history part over a few frames at the blend weight.
- Above 1.0, the FP8 error grows faster than F² and the highlights gain 1.9 to 2.7 codes more than in FP16 at
  2.0. At or below 1.0 the FP8 error shrinks with F².
- The lift numbers come from two captures of one game, frames 10 to 29 of 30. On the six calibration stills the
  lift is larger (FP8, midtones +10.3 at 1.0, +5.2 at 0.5, gate).
- How `DLSSNR.Intensity` (0 to 1 in LarpMoreBetter) maps to F is still DECISIONS §O5 (host side).

## 9. Ledger rows (ready to paste)

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | native, round 3 `intensity` track: run-time output intensity (`NR_INTENSITY`, `NrFrame.intensity`, factor in the frame slot), four-image DLL, V1 FP8 default, interleaved with the base (`ab.py`, three engines per process, five runs, 240 frames per DLL per run; flag off and at 0, 0.25, 0.5, 1.0, 2.0) | DWConv, `.qcal` and `.gcal` present | A, native | 1920×1080 | base 8.11 to 8.34 ms; new − base −0.021 to +0.033 ms (ten pairs, mean +0.006) | no measurable cost; nodes: compose4 0.190 / 0.193 ms, `last` 0.928 / 0.924 ms; output bit-identical to the base without the flag and at 1.0 on nine paths, the SM75-only DLL and the SM80 image | [docs/reports/round3/intensity.md](../../docs/reports/round3/intensity.md) |
| 2026-12-22 | same DLL, intensity changed between frames (`hitch.py`, one engine, history on, 200 frames per phase) | DWConv | A, native | 1920×1080 | 8.000 ms after a change (every 4th frame), 8.097 ms (every frame) | steady 8.046 / 7.964 ms before / after; `nr_enqueue` host time 0.018 to 0.038 ms median in every phase: no hitch | [docs/reports/round3/intensity.md](../../docs/reports/round3/intensity.md) |
| 2026-12-22 | native FP16 path (`NR_FP16=1`) at intensity F against the PyTorch reference with `rgb_divisor = 2 / F` (`compare.py --intensity`), smoke sequence of five frames with history; also the SM75-only DLL and the SM80 image (PTX) | DWConv | A, native; PyTorch FP16 | 1280×720 | n/a (quality) | max 1 code at F = 0, 0.5, 1, 1.5, 2; mean 0.00 to 0.013 / 0.024 to 0.031 / 0.032 to 0.036 / 0.042 to 0.043 / 0.051 to 0.057; at F = 0 every still equals its input bit for bit | [docs/reports/round3/intensity.md](../../docs/reports/round3/intensity.md) |
| 2026-12-22 | replay of `seq-004102` and `seq-003135` with history (this track's `replay.py --intensity F`, frames 0 to 29, each path from its own still): FP8 and FP16 at F = 0 to 2, PyTorch at 0, 0.5, 2 | DWConv, `.qcal` and `.gcal` present | A, native; PyTorch FP16 | 1920×1080 | n/a (quality) | FP16 vs PyTorch 6.5e-8 to 7.0e-7. FP8 vs FP16 MSE (004102 / 003135): 0.25 8.0e-6 / 6.7e-6, 0.5 2.6e-5 / 2.0e-5, 0.75 5.8e-5 / 4.2e-5, 1.0 1.12e-4 / 7.6e-5, 1.5 3.1e-4 / 1.8e-4, 2.0 6.7e-4 / 3.6e-4. FP8 lift, frames 10-29, F = 0.25 / 0.5 / 0.75 / 1.0: +1.50 / +3.08 / +4.73 / +6.45 (004102), +1.27 / +2.63 / +4.09 / +5.63 (003135); midtones 64-128 +1.7 / +3.6 / +5.6 / +7.7 | [docs/reports/round3/intensity.md](../../docs/reports/round3/intensity.md) |
| 2026-12-22 | quality gate (`tools/quality/gate.py`) on the `intensity` DLL: full without the flag; `--quick --intensity` 0.5, 2.0, 0 | DWConv, `.qcal` and `.gcal` present | A, native | 1920×1080 (and the gate's other sizes) | n/a (quality) | full: PASS, identical to the base on every frame. 0.5: WORSE on error flicker only (0.84 vs 0.78 scaled; the gate's scaling is approximate); 2.0: WORSE (FP8 error 1.15 to 1.5 times the F²-scaled base); 0: WORSE only through the base scaled to zero; on the six frames FP8 = FP16 = input bit for bit | [docs/reports/round3/intensity.md](../../docs/reports/round3/intensity.md) |

## 10. Proposed doc text

**MODEL §M4, appended:**

> At run time (2026-12-22, round 3): `NrFrame.intensity` with the flag `NR_INTENSITY` (nr.h) sets F per frame,
> clamped to [0, 2]; without the flag F = 1. The engine multiplies the head's RGB residual by F / divisor in the
> compose (the divisor from the weight file, 2.0 for every file there is); the blend logit, the blend and the
> clamps are unchanged. The stored history is the blended output at the frame's F, as in the reference, so at
> F = 0 the history still blends in: 0 means no residual, not network off. Measured lift of the frame mean on two
> in-game captures with history: +1.3 to +1.5 codes at 0.25, +2.6 to +3.1 at 0.5, +4.1 to +4.7 at 0.75, +5.6 to
> +6.5 at 1.0 (`docs/reports/round3/intensity.md`).

**NATIVE, round-3 section (or §N11 "Switches added"):**

> | `NrFrame.intensity` with `NR_INTENSITY` | Output intensity F (MODEL §M4), per frame. The factor F × half(1/divisor) is a field of the frame slot written by `set_frame` with the rest of the frame; the compose kernels read it through `Conditioning.residual_scale` (a pointer into the slot), so a change rebuilds nothing and costs nothing (1080p: −0.021 to +0.033 ms against the base, interleaved; no hitch). F = 1 and no flag are bit-identical to before on every path |

**INTEGRATION (the core ABI):**

> `nr.h` (round 3): `NR_INTENSITY = 4` and `float intensity` after `motion_scale_y` (offset 60; `NrFrame` stays 64
> bytes, `size` unchanged, so callers that zero the struct keep working). The flag says whether the field is
> valid; a non-finite value is refused (`nr_enqueue` returns 1). The adapter passes its sticky value on every
> frame (`nr_d3d12_set_intensity`, `host` track).

**DECISIONS, new entry:**

> D2x (2026-12-22). Output intensity is a per-frame field of `NrFrame`, applied to the head's RGB residual in the
> compose; the history stored is the blended output at that frame's intensity (the reference's behaviour), so a
> slider move reaches the residual at once and the history over a few frames. The default stays 1.0 until the
> user chooses from `native/out/examples_intensity/`. §O5 (mapping of `DLSSNR.Intensity`) stays open.
