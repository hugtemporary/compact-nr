# Track hmid: the FP16 path at 64 to 512 channels

## State

Done, 2026-12-26 (stopped by the usage limit 04:55 to 12:15). Everything is committed; `native/out/final.dll` (development), `final_sm75.dll` and
`final_full.dll` (four images) are builds of the committed sources. Nothing is running.

## Result

Machine A, 1080p, `ab.py --fps 0,120` (SM75 on A: 0,60), paired to the base of the round, ms, one number a run, each +-0.004 to 0.02:

| | paced | back to back | |
|---|---|---|---|
| **Default, `m16n8k16`** (two windows per CTA) | -0.071 -0.065 -0.058 -0.069 | -0.053 -0.084 -0.104 -0.086 | bit-identical, **on** |
| Default, SM75 on A (kernels as before) | -0.031 +0.013 +0.014 | -0.037 +0.003 +0.008 | bit-identical, no change |
| **`NR_PTX=12`, `m16n8k16`** (with the row above) | -0.350 -0.347 -0.349 | -0.322 -0.335 -0.310 | **off**, another rounding |
| **`NR_PTX=12`, SM75 on A** | -0.563 -0.532 -0.519 | -0.556 -0.519 -0.515 | **off**, another rounding |

`NR_PTX=12` puts the 512 and 256-channel levels on nr-dropin's kernels. Until now they were launched whole, outside the bands of
`flow.cuh`, and lost in the frame what they won by the nodes. Step by step (paced): in the bands -0.18 to -0.22 (`m16n8k16`) and
-0.30 (SM75 on A); the folded expand, `m16n8k8` only, 0.08 to 0.10 more; bands that end at a whole CTA about 0.15 more on SM75 on A
and nothing clear on `m16n8k16` (-0.17 and -0.21 after it). It is as close to PyTorch as the default (below), so whether it becomes the default
of the FP16 path is a decision for the user. Tracks `verify` (e1f2731: -0.52 three times on SM75 on A, -0.13 to -0.26 on `m16n8k16`)
and `proxy` (stand-in for a Turing SM, 1216x704: -0.70, -0.76 paced; not a Turing measurement) found the same independently. **Nothing
here was measured on an RTX 20 or 30**; `NR_PTX=12` is the first thing to time on the tester's card.

## What changed

- `native/flow.cuh` (V2's side): kind `TOKENS` with `read_tokens`, `size_tokens`; a case in `related`, `need`, `first_needed`,
  `separate`, `cut`, `ctas`, `wanted`, `launch_of`; `Kernel::grain`/`span()` (bands of these kernels are counted in tokens and end at
  a whole CTA); `Options::token_bands`; `Record` has `gx`, `gy`. A kernel of another kind takes the same path as before.
- `native/mid16.cuh`: `window_pair16`'s body is `pair16_block`, with `NW` windows per CTA; `window_pair16` (NW 1, its registers on `sm_75` as before)
  and `window_duo16a`, `window_duo16b` (NW 2, at 128 and 256 channels, held to 80 and 128 registers); `pair_ffn16` has the row
  tiles as an argument; `Pair16Two`. `flow.cuh`: `windows_at`, `per_cta`, `slots_across` (an odd row of windows takes whole CTAs of the scratch).
- `native/ptx.cuh`: five kernels in `embedded[]` (two replace the depthwise ones), `Modules::launch_rows`.
- `vendor/nr-dropin/tools/ptx_gen/`: options `rows` (depthwise 3x3, decoder merge: first and last output row) and `fold` (`ffn_expmid`
  with a K of its own); the 34 existing texts of the changed scripts are byte for byte the same; `vendor/nr-dropin/README.md` says so.
- `tools/verify16/verify16.cpp`: the access model of every one of these kernels, from the generators' index arithmetic.
- **Edits in a shared file, `native/engine.cu`** (in `native/patches/engine.patch`, marked `r5/hmid`): `ptx_setup` (kernel names,
  `NR_PTX_FOLD`), `ptx_folds`, `ptx_prepare_fold` (called behind `prepare_resample`), `prepare_resample` (keeps the natural-order
  matrix), `ptx_block` (two arguments), the encoder loop of `pipeline` (pooled field kept), three launches through `launch_rows`,
  `flow16_replay` (`NR_PTX_FLOW`, two signatures), `launch_pair16` (the shape as a type), the size of `pair16_scratch_`, `NR_V2_TWO` behind `ptx_setup`.
- `tools/verify16/bands.h`, `flow.h`: the names of the new kernels.

Switches: `NR_PTX_FLOW` (bands of these kernels; 0, the default: as the others; 1: whole), `NR_PTX_FOLD` (the encoder's expand on the
pooled field through expand * down; default 1 with the `m16n8k8` kernels, 0 with the `m16n8k16` ones). Both only with `NR_PTX` 4 or 8.
`NR_V2_TWO` (window kernels with two windows per CTA, 2: 128 channels, 4: 256; default 6 with `m16n8k16`, 0 with `m16n8k8`; the same picture).

What the race checker found, and the pictures had not: the 2x2 average in front of the 512-channel level went to the first rows of
`pool_` while lower bands of the 64-channel level still read there. **A band does not wait for bands far below it either**, so two
levels must never share a buffer, even when the later one uses only its first rows.

## Quality

- Default against the base, `contract.py` frames: bit-identical, V1 1080p, `m16n8k16` 1080p, 720p, 1440p, 1366x768, SM75-only DLL 1080p (also with
  `NR_V2_TWO=6`) and 720p.
- `NR_PTX=12` in bands against launched whole: bit-identical, `m16n8k16` 720p, 1080p, 1440p, SM75-only DLL 720p, 1080p.
- `verify16`: no conflict in any plan, masks 0, 4, 8, 12 at 1080p, 12 at 720p and 1440p (both builds) and 2160p (`m16n8k16`).
- PyTorch, exact weights (`model_exact/`), 16 frames with history, MSE mean, largest difference 1 code everywhere:

| | default | `NR_PTX=12`, `NR_PTX_FOLD=0` | with the fold |
|---|---|---|---|
| `seq-004102`, `m16n8k16` | 4.29e-7 | 4.24e-7 | 4.24e-7 |
| `seq-003135`, SM75-only DLL on A | 4.95e-7 | 4.94e-7 | 4.92e-7 |

  With the merged weights of DECISIONS §D49 both are 1.7e-5 from PyTorch: that file is not the exact model.

- On the delivered DLLs: `final_full.dll` against `base_full.dll` bit-identical on V1 and `m16n8k16` (1080p, 720p) and with `NR_PTX=12` (1080p; same bytes as
  `NR_PTX=12` of the base); `final.dll` (V1) and `final_sm75.dll` 1080p too. `verify16`: 66 kernels, 23 in bands, 171 launches by default; with
  `NR_PTX=12` 110, 66, 429 (`m16n8k16`) and 111, 67, 433 (`m16n8k8`); no conflict.
- Not run: `gate.py` (the bytes are the base's); `tools/vendor_nr_dropin.py check` (the archive is not on this disk under the name it asks for: five changed
  files is what `git diff` says); the kit's tools.

## Tried and dropped

- **Lead 1: the window kernels skip the row tiles outside the field** (25 of 160 at 512 channels, 30 of 540 at 256). A row tile outside
  stays +0 through the whole block (operands +0 on accumulators of +0, silu(+0) = +0, a finite factor in the normalisation); only its keys
  and values must be there, as zeros. Written as three bodies (4, 2 or 1 row tiles) in one kernel; bit-identical on both builds. The frame
  got **slower**: `m16n8k16` +0.063 +-0.016 back to back, +0.061 +-0.008 paced; SM75 on A +0.038 and +0.063 +-0.009 (one run each; not repeated).
  Nodes, `m16n8k16`, base / three bodies / three bodies held to 128 registers: 512 encoder 0.413 / 0.438 / 0.433, decoder 0.419 / 0.444 /
  0.434; 256 encoder 0.511 / 0.510 / 0.576, decoder 0.607 / 0.613 / 0.664 ms. The full windows decide when a launch ends (as V1 found), and three bodies
  need 160 registers at 512 channels on `sm_75` (108 before), a CTA less per Turing SM.
- Band counts for these kernels: 2 is worse; 3 to 8 are within the noise of 6, except 3 on SM75 on A (0.12 worse with the token cut).
- `NR_PTX_FOLD` with the `m16n8k16` kernels: nothing (three runs, -0.04 to +0.04).
- **Two windows per CTA, the shapes that lost** (scout's lead: weights always in the L1 would take the eight window kernels from 4.08 to 3.22 ms).
  Nodes, ms, encoder and decoder, shape = warps, row tiles a job (R, RQ, RF), heads a chunk, windows:

| Channels | shape | `m16n8k16` | SM75 on A |
|---|---|---|---|
| 128 | one window, 4 warps (as before) | 0.522, 0.566 | 0.733, 0.757 |
| | **8 warps, two windows: kept for `m16n8k16`** | **0.494, 0.521** | 0.756, 0.778 |
| | 4 warps, two windows | 0.593, 0.642 | 0.788, 0.853 |
| | 4 warps, R 4 RQ 2 RF 2, two windows | 0.560, 0.589 | 0.749, 0.774 |
| | 8 warps, four windows | 0.563, 0.587 | 0.832, 0.861 |
| 256 | one window, 4 warps (as before) | 0.507, 0.602 | 0.718, 0.782 |
| | **8 warps, two windows: kept for `m16n8k16`** | **0.504, 0.516** | 0.714, 0.766 |
| | 4 warps, two windows | 0.593, 0.695 | 0.723, 0.830 |
| 64 | one window, 8 warps (as before) | 0.514, 0.516 | 0.733, 0.811 |
| | 16 warps, two windows, 1 or 2 heads | 0.602, 0.674 / 0.567, 0.634 | 0.943, 1.048 / 0.921, 0.987 |
| | 8 warps, R 2 RF 2, two windows | 0.630, 0.731 | 0.979, 1.123 |
| | T in global memory, 1 head: one window / two / two with R 2 | 0.585, 0.582 / 0.577, 0.605 / 0.564, 0.593 | not run |

  (The global-memory row: one run, its reference in that run 0.530, 0.510. 16 warps with T in global memory did not start: "invalid argument" at the
  capture, cause not looked for.)
  The nodes gave -0.16 ms for the two kept shapes and the frame -0.07: in the bands the kernels already overlap. The kept shapes were benched
  without the register bound.
- `__launch_bounds__` with a value that depends on a template argument crashes cicc 13.5 (access violation) in some `sm_75` compiles of this
  engine: hence two kernels with literal bounds.

## What remains

- The user's decision: `NR_PTX=12` as the default of the FP16 path. Then `NR_V2_TWO` matters at 128 channels only.
- Bits 16 and 32 (128 and 64 channels) stay whole: their kernels are slower by the nodes (`docs/reports/merge/p16.md`).
- Not measured: any RTX 20, 30; frame times at other sizes than 1080p; the card's memory with `NR_PTX=12`; `replay` of the token cut and of the
  two-window kernels (not needed: the bytes are those of builds that were replayed, or the base's).

## Reproduce

`sh swarm/r5/tools/build.sh hmid final.dll`, `SM75=1 ... final75.dll`; `ab.py --fps 0,120 50 base.dll@NR_FP16=1 final.dll@NR_FP16=1,NR_PTX=12`;
`sh tools/verify16/build.sh`, then `NR_FP16=1 NR_PTX=12 verify16.exe final.dll 1920 1080`; `replay.py` with `--weights .../model_exact/model_dwconv.fp16`.
The kill experiments (scratch, not tracked): the overlap probe `NR_NODES=3`, and a host program that builds the banded graph from the captured
chain and times it against the default's, 10 s to build: it gave the frame's gain before any kernel was changed.

## Ledger rows

| Date | What | Setting | GPU | Size | Method | Result |
|---|---|---|---|---|---|---|
| 2026-12-26 | FP16 default, two windows per CTA at 128 and 256 channels | `NR_FP16=1`, against the round's base | A | 1920x1080 | `ab.py --fps 0,120 100`, 4 runs | paced -0.071, -0.065, -0.058, -0.069; back to back -0.053, -0.084, -0.104, -0.086 ms; bit-identical |
| 2026-12-26 | nr-dropin's 512 and 256 levels in the bands | `NR_FP16=1`, `NR_PTX=12`, the same build | A | 1920x1080 | `ab.py --fps 0,120 60`, 3 runs | paced -0.350, -0.347, -0.349; back to back -0.322, -0.335, -0.310 ms |
| 2026-12-26 | The same, SM75-only DLL | `NR_PTX=12`, SM75 on A | A | 1920x1080 | `ab.py --fps 0,60 60`, 3 runs | paced -0.563, -0.532, -0.519; back to back -0.556, -0.519, -0.515 ms |
| 2026-12-26 | `NR_PTX=12` against PyTorch, exact weights | 16 frames with history | A | 1920x1080 | `replay.py`, `stack_diff.py` | max 1 code; MSE 4.24e-7 (`m16n8k16`, seq-004102; default 4.29e-7), 4.92e-7 (SM75 on A, seq-003135; default 4.95e-7) |
| 2026-12-26 | Window kernels without the row tiles outside the field (dropped) | trial | A | 1920x1080 | `ab.py`, 1 run a path | paced +0.061 (`m16n8k16`), +0.063 ms (SM75 on A); bit-identical |

Conditions: driver 621.47, power limit 75 to 85 W with the power cap active in most `m16n8k16` runs, core 2.1 to 2.4 GHz, 81 to 87 °C.

## Text for `docs/`

- NATIVE §N18, "Why every bit loses on this card" and "Not done": since round 5 the kernels of bits 4 and 8 run in the bands; `NR_PTX=12` gains 0.35 ms (`m16n8k16`) and
  0.52 to 0.56 ms (SM75 on A) on the default of round 4. The table's rows for 8 and 60 are those of before.
- NATIVE §N19: `NR_PTX_FLOW`, `NR_PTX_FOLD`, `NR_V2_TWO` as under "What changed".
- NATIVE §N13, table: two rows, `window_duo16a` 128 (80 registers, 16 KB, 3 CTAs of 8 warps) and `window_duo16b` 256 (128, 32 KB, 2 CTAs of 8 warps), used with
  `m16n8k16` only. Rules: "a buffer that two levels use needs a region for each, even when the later one uses only its first rows".
- DECISIONS §O27: answered for machine A; the default is the user's.
