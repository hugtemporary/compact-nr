# Round v2, integration: the three FP16 tracks in one engine

2026-12-23. Scratch folder: `swarm/v2/integ/` (a copy of `native/`; not kept in git). Machine: RTX 5060 Laptop GPU
(26 SMs, driver 621.47), DWConv model (`native/out/model_dwconv.fp16`). Every GPU run under `tools/gpu.sh`, every
frame time interleaved in one process (`tools/bench/ab.py`). The SM75-only DLL runs here through
`NR_ALLOW_NEWER_SM=1`. **No number here describes a Turing or an RTX 30 card.**

The tracks: [`n32`](n32.md) (32 channels, `onepass32_f16.cuh`), [`midwin`](midwin.md) (64 to 512 channels,
`mid16.cuh`), [`global`](global.md) (1024 channels, `global16.cuh`). All three started from the same `engine.cu`
(checked by hash).

## Result

| | Before | After | Paired |
|---|---|---|---|
| SM75-only DLL, 1920×1080, three runs | 37.55, 37.62, 37.67 ms | **18.00, 18.08, 18.04 ms** | −19.46 ± 0.42, −19.51 ± 0.03, −19.58 ± 0.02 |
| SM75-only DLL, 1280×720 | 18.56 ms | 9.36 ms | −9.18 ± 0.04 |
| SM75-only DLL, 2560×1440 | 63.55 ms | 31.02 ms | −32.54 ± 0.09 |
| Four-image DLL, `NR_FP16=1`, 1920×1080 | 37.26 ms | **12.61 ms** | −24.62 ± 0.06 |
| Four-image DLL, `NR_FP16=1`, 1280×720 | 18.58 ms | 6.48 ms | −12.08 ± 0.02 |
| Four-image DLL, `NR_FP16=1`, 2560×1440 | 62.65 ms | 21.16 ms | −41.55 ± 0.02 |
| Four-image DLL, default V1 (FP8), 1920×1080, three runs | 7.920, 7.931, 7.953 ms | 7.913, 7.956, 7.963 ms | −0.004 ± 0.023, +0.009 ± 0.030, −0.017 ± 0.021 |

Graph nodes per frame on the FP16 path: 300 → 67. Node sum (`NR_NODES=1`): 36.04 → 16.69 ms (SM75 image), 11.97 ms
(SM120 image with `NR_FP16=1`). The profile by stage, the register table and the quality numbers are in
`docs/measurements/2026-12-23.md`.

## The merge, step by step

Largest gain first; each step built as an SM75-only DLL and timed against the one before it at 1080p.

| Step | Frame | Paired against the step before | Check against PyTorch, 720p |
|---|---|---|---|
| base (`compact_nr_sm75_before_v2.dll`) | 37.57 ms | | max 1 code |
| 1. `n32` | 27.17 ms | −10.42 ± 0.03 (4 cycles) | (the track's: max 1) |
| 2. `midwin`, with the join below | 18.13 ms (28.05 → 18.13 in that run) | −9.94 ± 0.04 (5 cycles) | max 1 code, mean 0.036 to 0.038 |
| 3. `global` | 18.05 ms (18.10 → 18.05) | −0.13 ± 0.05 (9 cycles); same DLL with `NR_G16=0`: −0.01 ± 0.06 | max 1 code, mean 0.035 to 0.038 |
| 3. at 1280×720 | 9.61 ms (9.29 before) | **+0.29 ± 0.06**; with `NR_G16=0`: −0.07 ± 0.10 | |

`engine.cu` (Latin-1, CRLF) was merged with `git merge-file` against the common base, one track at a time: two
conflicts with `midwin` (`layer()` after `out.taps`; the `pair_merge` / `merged` lines of the decoder loop) and two
with `global` (`prepare_resample`, `allocate`), all four of the kind "keep both".

### The 32 / 64 boundary

The two tracks disagreed on `states_[0]`: `n32` leaves it in fragment order behind `encoder.0.1` and writes that
block's 2×2 average to `pool_` in natural order (for the cuBLAS down linear it knew); `midwin`'s 64-channel encoder
kernel read `states_[0]` in natural order and pooled it itself. Merged as they were, the 64-channel level would
have read permuted channels.

Joined on the pooled field (what `midwin`'s report lists as its next step 3, and what V1 does since §N12):
`Pair16Head` has a new field `pooled`; when set, the `IN` 1 / 5 gather of `window_pair16` loads one 16-byte chunk
per token from `pool_` instead of four from the finer state. `pipeline()` passes it when the last 32-channel block
wrote the pooled field (`pooled16`), and throws if the state is in fragment order and nobody pooled it. Registers of
the kernel: unchanged (72). The 64-channel encoder kernel reads 0.784 ms in the merged profile (0.800 in the
track's). With `NR_ONEPASS_POOL=0` or `NR_V2_ONEPASS=0` the state is natural and the kernel pools as the track
built it (both run: max 1 code).

The other interfaces needed nothing: `dw16<64>` writes `up_scratch_` in natural order for `decoder.0.0`; `dw_a_`
is free when the 64-channel kernels use it as the value field; `features_` and `alt0_` alias `dw_b_`, which neither
other track uses on this path.

### Down and up linears of levels 0 to 3, taken by two tracks

`midwin` folds them (gather of the window kernel; inside `dw16`); `global` runs them on its dense kernel behind a
conversion pass. In the merged `pipeline()` the folds come first (`down16_pending` continues the loop before
`g16_down`; `up_done` skips `g16_up`), so the dense form runs only where a fold is switched off (`NR_MID16` without
bits 2 or 4). Not timed against each other in the merged engine: the `global` track had measured its form as no
gain over cuBLAS at those levels (−1.81 against −1.74 ms with and without), and the folds remove the launches
altogether. The boundary into and out of the 1024-channel level is the `global` track's (0.08 ms in the profile).

### `NR_G16` in the `sm_75` image

The one place where a track does not pay on this machine. Kept on, as a decision recorded in DECISIONS §D25:

- SM75-only DLL here: −0.13 ± 0.05 ms at 1080p, +0.29 ± 0.06 ms at 720p (the track: −0.07, +0.35, −0.22 at 1440p).
- The same kernels with one `m16n8k16` per step (`NR_FP16=1` on the four-image DLL, merged engine): `NR_G16=0` is
  +1.95 ± 0.06 ms slower at 1080p and +0.55 ± 0.01 ms at 720p.
- The reason for the difference is measured (the track's report): cuBLAS inside the SM75-only DLL runs Blackwell
  `m16n8k16` kernels on this card, and the card issues an `m16n8k8` at the cost of an `m16n8k16`. A Turing card
  has no `k16` for cuBLAS either. So the 720p loss is an artefact of running Turing code on Blackwell, and the
  like-for-like comparison says the kernels win; but that is reasoning, not a Turing measurement.
- It is also what R1 asks for (nothing on cuBLAS) and it takes 184 launches out of the frame.

### One switch for the whole round

`NR_V2=0` (new, `Engine::v2_off`): `NR_V2_ONEPASS=0`, `NR_MID16=0` and `NR_G16=0` at once. Bit-identical to the
DLLs of before: SM75-only DLL at 720p (four frames), four-image DLL with `NR_FP16=1` on the gate's 154 frames.

## Checks on the final builds

- **All four images compile** (`sm_75`, `sm_80`, `sm_89`, `sm_120`; 490 s with `-Xptxas -v` on this machine). The
  `sm_89` image was not run (no such card), the `sm_80` image was not run in this pass (the `global` track ran a
  one-image `sm_80` build from PTX with `NR_FP16=1`).
- **V1**: `tools/quality/gate.py`, full, base `native/out/compact_nr_before_v2.dll`: FP8 output identical on all
  154 frames (seq-004102 60, seq-003135 60, six 6, synth 10, six-720 6, six-1440 6, six-1366 6), second run
  identical. Verdict FAIL by the FP16 check alone (FP16 differs on 154 of 154, by design); with `--env NR_V2=0`:
  PASS, FP16 identical on 154 of 154. Time: the three runs above.
- **V2 by default against PyTorch**: `compare.py` max 1 code at 720p, 1080p, 1440p (SM75-only) and at 720p, 1440p
  (`NR_FP16=1`). Replay with history, 60 frames, frames 5 to 59: 4.96e-7 and 4.99e-7 (SM75-only; the old path
  4.80e-7 and 4.78e-7), 4.79e-7 and 4.81e-7 (`NR_FP16=1`; old 4.63e-7, 4.54e-7); max 1 code from frame 10; no
  drift.
- **1440p** (920 tokens, the P·V overflow case): max 1 code on both DLLs.
- **Intensity**: max 1 code against PyTorch at 0.5 and 2.0 (SM75-only) and 0.5 (`NR_FP16=1`).
- **Switch combinations** (SM75-only, 720p, against the default and the base; all max 1 code): each stage switch
  alone, `NR_V2_ONEPASS=0 NR_MID16=0`, `NR_MID16` = 1, 3, 23, `NR_MID16=0 NR_G16_DENSE=0`, `NR_G16_FOLD=0`,
  `NR_ONEPASS_POOL`, `_MERGE`, `_LIFT`, `_HEAD` = 0; `NR_ONEPASS_ORDER=0` bit-identical to the default.
- **Attention model** (`model.fp16`, SM75-only, 720p): `NR_V2=0` bit-identical to the base; default max 2 codes,
  mean 0.028 from it (only the global kernels run on that model).
- **The installed tree**: `native/` rebuilt as an SM75-only DLL gives the same output as the DLL tested here;
  `tools/engine_patch.py check` passes after `make` (the patch now carries 11 files).
- **Memory**: 968 → 980 MiB (SM75-only), 966 → 980 MiB (`NR_FP16=1`), V1 default 1328 → 1254 MiB.

## What changed outside the three tracks' files

- `native/mid16.cuh`: `Pair16Head::pooled` and the branch in the `IN` 1 / 5 gather.
- `native/engine.cu`: `launch_pair16` / `pair16_level` take `pooled`; `pooled16` in the encoder loop; `v2_off()` at
  the three switch sites.
- `native/compile.cmd`: the `n32` track's version (`%NR_EXTRA%`, `NR_ONE_ARCH`). `build.ps1` unchanged (the
  `global` track's `-Arch` / `-Defines` options were not taken: `NR_EXTRA` and `NR_ONE_ARCH` in the environment do
  the same).
- `native/nodes.cuh`: `NR_NODES_ONLY` (the `n32` track's).
- `tools/quality/gate.py`: one line. It appended an `intensity` field to `smoke.Frame`, which already has it: the
  frame was 72 bytes and every engine refused it ("invalid native NR frame"), so the gate could not run at all in
  the tree as it was.

## Left out, or left as it was

- A fragment-order boundary between 512 and 1024 channels: 0.08 ms in total in those three nodes.
- The `cudaMemcpy` pattern `midwin` found in `prepare_layers` on the V1 path: not touched (V1 bit-identical was a
  constraint, and it was not seen failing). The same two-line fix applies.
- Launch shapes per image (`sm_80` has 100 KB per SM; the shapes are those chosen under Turing's limits).
- No Turing or RTX 30 run; no in-game run (not asked; the game was not started).

## Next

See NATIVE §N13 "Next". In one line each: a real RTX 20 / 30 first; `window_pair16` (5.9 of 16.7 ms: row tiles
outside the field about 0.2 ms); three CTAs per Turing SM at 32 channels (0.1 to 0.15 ms); the 1.3 ms between
the nodes' sum and the frame; INT8 for V2 as the only way to fewer products on Turing (the user's decision).
