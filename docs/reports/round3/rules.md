# Round 3 (2026-12-22): rules common to every track

Read `AGENTS.md` (project rules R1 to R9 are binding), then the documents your brief names. Everything written to
disk is in English.

## Tracks of this round

| Key | Subject | Owns |
|---|---|---|
| `n32` | one-pass 32-channel kernels, features, compose | `onepass32.cuh`, `features16.cuh` |
| `midwin` | pair kernels, `dw_g`, one-term down and up linears | `pair.cuh`, `mid.cuh`, `window_e4.cuh` |
| `global` | global blocks | `global.cuh`, `global_fm.cuh` |
| `intensity` | run-time output intensity in the engine | the head's scale, `nr.h` (the field below) |
| `host` | the 1.3 ms around the network in game; intensity through the adapter and the host | `vodka_bridge.*`, `third_party/larp-more-better` |
| `ngx` | the drop-in NGX route | `ngx/` (new) |
| `gate` | quality gate on in-game sequences | `tools/quality/` (new) |

An integrator joins the tracks afterwards. Make its work easy: keep changes inside the files you own where you
can, and list every edit outside them (`engine.cu` above all) in your report, by function.

## Where you work

- **`native/` is the source of truth and is read-only for you**, `native/out/` included. The base of this round is
  `native/out/compact_nr.dll` as it stands (7.95 to 8.16 ms at 1080p on this machine, depending on the session).
- Engine tracks: copy the sources of `native/` (not `out/`, not the zip files) to `swarm/r3/<key>/native/`, build
  there into `swarm/r3/<key>/native/out/`. `swarm/r2/n32/devbuild.cmd` is a development build of the SM120 image
  alone (four times faster); `native/build.ps1` is the four-image build, which must pass before you report.
  Weights are read in place: `native/out/model_dwconv.fp16`, with `.qcal` and `.gcal` beside it (220 MB, do not
  copy). A track that regenerates a calibration file writes it in its own folder and names it with `NR_QCAL`.
- Scratch, logs, experiments: `swarm/r3/<key>/`. The disk has about 40 GB free: do not keep raw stacks.
- Do not edit `AGENTS.md`, `docs/`, the ledger (`docs/measurements/README.md`), `native/`, or another track's
  folder. Put ready-to-paste ledger rows (full conditions, the ledger's format) and proposed doc text in your
  report. Do not `git commit` anywhere.
- Never touch a LarpMoreBetter install other than the test copy
  `<test copy>`, and only the `host` track touches that one.
  Only the `host` track starts the game.

## The card is shared

One RTX 5060 Laptop GPU, 8 GB, for seven tracks. **Every command that uses the GPU runs through
`sh tools/gpu.sh <command...>`** (an exclusive lock; a lock older than 15 minutes is stolen, so keep one command
under 10 minutes, and never hold the lock while you think). Timings taken outside the lock are worthless. Do your
reading, design and compiling outside it.

## Measuring (R7, R9)

- Read `docs/measurements/README.md` first: reference points and "How to reproduce".
- A speed claim is base against new, alternating, several runs: `tools/bench/ab.py` loads a private copy
  of each DLL per setting (an environment switch set after a DLL is loaded is not seen by it). Per-stage times:
  `NR_NODES=1`. This laptop drifts by 4 % between sessions: only interleaved comparisons count.
- Quality: at least the six real frames against the FP16 path as in the earlier rounds
  (`swarm/r2/integ/work/cmp.py`, NATIVE §N11); when `docs/quality-gate.md` exists, also run the gate it describes on
  your DLL (in-game sequences with history) and report its numbers. A speed gain that costs quality is stated as
  such, with both numbers.
- Report honestly: what was measured, what was not, what failed. "Tried and dropped" with numbers is a result.

## Interface fixed for this round: intensity

`nr.h`: `enum { NR_RESET = 1, NR_MOTION = 2, NR_INTENSITY = 4 };` and one field appended to `NrFrame` after
`motion_scale_y`: `float intensity;`. The struct's size does not change (it was padded to 64 bytes), so the flag
says whether the field is valid: with `NR_INTENSITY` set, `neural = clamp(frame + head_rgb * intensity / 2, 0, 1)`
with `intensity` clamped to 0.0 to 2.0 (MODEL §M4: 1.0 is today's picture, 0.5 the original NVIDIA strength, 0.0
no residual); without the flag, 1.0. The adapter gets `nr_d3d12_set_intensity(bridge, float)` (sticky until
changed; never called means 1.0). The host reads `LARP_COMPACT_NR_INTENSITY`.

## Report

`swarm/r3/<key>/REPORT.md`: result first (numbers, base against new), what changed by file and function, edits
outside the files you own, how to build and reproduce, quality numbers, tried and dropped, limits and what is
unverified, ledger rows, doc text. Your final message: the same in short.
