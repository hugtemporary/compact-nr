# Merge swarm 2: the integrator's report (2026-12-25)

Rules: `rules2.md`; notes between tracks: `notes2.md`; the tracks' reports: `pack.md`, `p8.md`, `p16.md`, `p32.md`,
`f16.md`. Branch `m2/integ`, made from `merge-nr-dropin` at `06782a3`.

## State

**Done** (2026-12-25, 17:20). The five tracks are joined, checked and timed; kit and docs made. Whoever continues starts from
`handoff.md` §6. Outputs of every check: `swarm/merge2/integ/native/out/log/` (untracked).

## Result

**nr-dropin's FP16 path now runs end to end inside this engine** (`NR_PTX=255`, both its `m16n8k16` and its `m16n8k8` form), within
1 code of PyTorch, and two stages of its FP8 path do (`NR_PTX8`). **On machine A none of it is faster than this engine's
kernels in the frame, so everything is off, and the default engine is the one of before, bit for bit and as fast.** What
decides is a Turing card: the kit times all of it there.

Still this engine's own in `NR_PTX=255`: the feature kernel (writing nr-dropin's pixel), `compose4` (nr-dropin's are GLSL), two
small poolings and the linear out of the global stage (0.03 ms by the nodes), the graph and the history.

### Frame, 1920x1080, machine A (paired to the engine of before; three runs of `ab.py 120`, 39 cycles each)

| Path | Engine of before | Joined engine, no switch | Paired |
|---|---|---|---|
| V1, FP8 | 6.05 to 6.08 ms | 6.060, 6.084, 6.074 ms | +0.001, +0.014, +0.001 ms: **unchanged** |
| FP16 `m16n8k16` | 10.96 to 11.06 ms | 10.997, 11.038, 10.999 ms | +0.006, +0.014, −0.004 ms: **unchanged** |
| FP16 `m16n8k8` (SM75 on A) | 15.81 to 15.86 ms | 15.850, 15.862, 15.850 ms | +0.000, +0.013, +0.011 ms: **unchanged** |

| `NR_PTX` | On nr-dropin's kernels | `m16n8k16`, paired (ms) | SM75-only DLL on A, paired (ms) |
|---|---|---|---|
| 8 | 256 channels | +0.381, +0.369, +0.355 | +0.261, +0.281, +0.286 |
| 16 | 128 | +0.397, +0.401, +0.398 | +1.017, +1.049, +1.050 |
| 32 | 64 | +0.333, +0.336, +0.321 | +0.490, +0.529, +0.506 |
| 60 | 512 to 64 | +0.562, +0.569, +0.583 | +1.184, +1.192, +1.161 |
| 63 | 512 to 64 and the global blocks | +0.747, +0.757, +0.784 | +2.466, +2.507, +2.487 |
| 64 | 32 channels, half resolution | +0.810, +0.798, +0.790 | +0.933, +0.957, +0.966 |
| 128 | `first`, `last` | +0.956, +0.942, +0.950 | +1.469, +1.478, +1.469 |
| 96 | 64 channels and the half-resolution blocks | +0.882, +0.896, +0.881 | +1.270, +1.258, +1.261 |
| 192 | every 32-channel block | +1.517, +1.496, +1.527 | +2.087, +2.114, +2.099 |
| 252 | all but the global blocks | +1.973, +1.984, +1.972 | +3.193, +3.219, +2.592 |
| 255 | **every block** | +2.188, +2.178, +2.167 | +4.461, +4.514, +4.522 |
| 60, `NR_V2_FLOW=0` on both sides | the kernels alone | −0.151, −0.149, −0.144 | +0.455, +0.434, +0.423 |
| 255, `NR_V2_FLOW=0` on both sides | | +1.171, +1.170, +1.170 | +3.276, +2.696, +2.685 |

Three runs each against the engine of before (10.96 to 11.06 ms and 15.81 to 15.86 ms in these runs); each ±0.01 to 0.02. `NR_PTX=255` takes
13.15 to 13.18 ms (`m16n8k16`) and 20.31 to 20.36 ms (`m16n8k8`); nr-dropin's own DLL took 13.6 and 20.4 ms on this card on 2026-12-24, so the
port costs nothing against the original. In the `sm_75` image the runs of 252 and 255 fall into two groups 0.6 ms apart (one
engine creation or another; cause not looked for).

`NR_PTX8` on V1: 1 +0.269, +0.270, +0.278 ms; 2 +0.089, +0.074, +0.085; 3 +0.354, +0.361, +0.369. `f16`'s switches, `m16n8k16`: `NR_V2_ROWS=12` +0.205, +0.189, +0.200 ms, `NR_V2_ROWS=8` +0.137, +0.129, +0.139, `NR_G16_CUT=0:4:0:4` +0.018, +0.014, +0.004, `NR_G16_ATT=1:1` +0.074, +0.092, +0.062; SM75-only: `NR_V2_ROWS=12` +0.109, +0.144, +0.142 ms, `NR_V2_ROWS=8` +0.149, +0.196, +0.233, `NR_G16_CUT=0:4:0:4` +0.013, +0.019, +0.043, `NR_G16_ATT=1:1` −0.002, +0.020, +0.029.
Nodes alone (`nodes.py 3`, sums of medians): `m16n8k16` 11.01 ms by default and 12.35 with `NR_PTX=255`; SM75-only 16.28 and 18.45.
These times replace the tracks' own, which were taken with the card shared and the lock contended; no sign changed.

### Picture

| Check (builds of `e8647a2`) | Result |
|---|---|
| Full gate, development build against `compact_nr.dll` | PASS, 154 of 154 frames identical, FP16 path identical, second run identical |
| Quick gate, four-image build | PASS, 54 of 54 identical, FP16 path identical |
| `same.sh`, SM75-only build against `compact_nr_sm75.dll` | bit-identical at 1920x1080, 1280x720, 1366x768, 2560x1440; `NR_PADDING=small` on the development build too |
| `f16`'s switches (four settings, both FP16 builds, 1080p and 720p) | bit-identical, 16 of 16 |
| FP16 bits against PyTorch, 24 frames with history, twelve settings (8, 16, 32, 60, 63, 64, 96, 128, 192, 252, 255 and off), two sequences, both FP16 builds | max 1 code everywhere; MSE 3.94e-7 to 5.00e-7 (off: 4.16e-7 to 4.98e-7; 255: 4.00e-7 to 4.79e-7) |
| `NR_PTX` 63, 192, 255 against the default at 1280x720, 1366x768, 2560x1440, both builds (`close.py`) | max 1 code |
| `NR_PTX8` 1, 2 (quick), 3 (full) with `dropin_qat_v5.fp16` | PASS; 3 with the original model: FAIL, as `p8` reports |
| Attention variants with 4, 8, 12, 16 warps through a plan (`tune_engine.py --compare`) | the default's bytes, FP16 and FP8 kernel |
| `verify16`, both builds: default and `NR_V2_ROWS=12` at four sizes, small padding, `NR_G16_CUT`; `NR_PTX` 4, 8, 12, 16, 24, 28, 32, 60, 63, 64, 128, 192 | no conflict in any plan (252 and 255 run as a chain: nothing to check) |
| `chain_test.py` | ALL AS EXPECTED (once not, see below) |
| `selftest.py` | OK, both hashes as recorded on 2026-12-24 |
| Log | V1 62 kernels, FP16 66 kernels with 23 in bands, as NATIVE §N15 and §N17 say |
| `ngx/run_tests.sh` | `two` (two-file DLL) 5 of 6, `final` (one file, four images) 38 of 39, `one75` (one file, SM75 only) 13 of 14 PASS; the three others are the `list_debug_layer` runs, whose list-mode debug messages are the known ones (INTEGRATION §I14, §I19), pictures identical. Both one-file DLLs: 82 exports, imports `d3d12.dll` and `KERNEL32.dll` only |

## What the join found

1. **A race in the bands** with `NR_PTX=8` (seen: 1 to 9 conflicts a plan) and, by the same arithmetic, 16 and 24 (`1ac8dd3`). `flow::separate` kept room for the first decoder merge's up field
   only; behind an up linear on nr-dropin's kernel a larger field is read from the start of the buffer, and the next `dw16`
   wrote its own up field into it. `p16`'s pictures were right all the same (24 frames within 1 code): only `verify16` showed it,
   which no track had run on these bits. The default path was never touched by it.
2. `verify16` crashed with `NR_PTX=128` (it took the geometry from the first kernel, unregistered there): same commit.
3. A brace lost between `p8`'s and `p32`'s blocks (`8104eb2`).
4. `tools/quality/same.sh` and the other tools that start `.venv/Scripts/python.exe` do not run from a worktree (no `.venv`
   there): run the main tree's copy on the worktree's DLL by path.
5. `chain_test.py`'s `oom-half` failed once at 15:06 with this engine **and twice with the engine of before** in the same
   minutes, and passed an hour later: it depends on what else holds card memory, not on the build.

## The join

`git merge --no-ff --no-commit m2/<key>`, one track at a time (`pack`, `p8`, `p16`, `p32`, then `f16`). `engine.patch` conflicts every
time and was never merged as text: the author's files were joined with `git merge-file` against 06782a3's, then
`engine_patch.py make` and `check`. `f16`'s agent had been cut off by the usage limit: its diff was read before the join (scratch
sizes against slots, the bands' arithmetic, bounds of the job table); nothing had to be changed.

The integrator's own changes:

| Commit | What |
|---|---|
| `5867305` | the GPU lock as a queue: `tools/gpu.sh`, `tools/gpu_lock.py`, used by the gate, the replay and `tools/qcal`; from a worktree it is the main tree's lock. Proved with a holder and five waiters arriving 0.4 s apart (shell looking twice a second, Python 4 and 100 times): served in order of arrival; a dead waiter and a dead holder are passed |
| `1ac8dd3` | the race, and `verify16` for the new bits |
| `0154b2a` | the attention launch's grid from the variant's block size, so that a plan can choose other warp counts |
| `e8647a2` | `f16`'s switches in `plan.cuh`'s list, in the tuner and in `card.py`; `plan_build` is `2026-12-25b` |
| `1596f24`, `00e6858`, and the kit's README | `card.py`'s runs for all of it |

## Defaults, and why

| Switch | Default | Why |
|---|---|---|
| `NR_PTX` bits 8 to 128 | off | another rounding (§D23, §D33), and slower in the frame here (§D38) |
| `NR_PTX8` | off | only for FP8-trained weights (§D39); slower here |
| `NR_G16_*`, `NR_V2_ROWS*` | off | the default's bytes, no gain on 26 SMs (§D40) |

## The tester's kit

`sh tools/make_kit.sh <pack>` wrote `native/out/kit_rtx20.zip` (7.6 MB) from the last code commit: the SM75-only DLL with every
launchable variant of the RTX 20 pack embedded, `card.py` (37 runs by default, or the short list the README gives), the
tuners, `selftest.py`, the README, the notices. Unpacked in an empty folder and run on
machine A as its README says: `card.py` (nine runs), `selftest.py`, `tune_card.py` (no engine switch wins, four kernel choices of
the pack) and `card.py --runs default,tuned,ptx7,ptx7tuned` (15.90, 15.90, 17.11, 16.31 ms). `selftest.py` found no DLL in the kit when started as the README says (it
looked for `compact_nr.dll`); fixed. It is the user's to send.

## Not done, not verified

Nothing on a Turing card, an RTX 30 or 40; nothing in a host or a game; `NR_PTX=255` with `NR_RESOLUTION=half` or `NR_FALLBACK`;
card memory of `NR_PTX=255`; PTX kernels in the bands (§O27); tuner families for the row and `m16n8k8` 32-channel kernels; the
`sm_75`, `sm_80`, `sm_89` images of the four-image DLL (compiled, not run).

## For the user to decide

Nothing new blocks the merge. Open as before: sending the kit (§O22), §O20, §O23 to §O26. §O27 (PTX kernels in the bands) waits for the
tester's numbers.

## Reproduce

```sh
R=<repository root>; D=<dll>
.venv/Scripts/python.exe tools/quality/gate.py $D
sh tools/quality/same.sh native/out/compact_nr_sm75.dll <sm75 dll> 1920x1080 1280x720
.venv/Scripts/python.exe tools/replay/replay.py native/out/seq/seq-004102 <out> --dll $D --keep --seed-history own --frames 0:24 \
    --paths "torch,fp16,p255@NR_FP16=1;NR_PTX=255"          # then tools/replay/stack_diff.py <out> torch:fp16 torch:p255
sh tools/verify16/build.sh; sh tools/gpu.sh env NR_LOG=0 NR_FP16=1 NR_PTX=60 NR_V2_FLOW=0 tools/verify16/verify16.exe $D 1920 1080
sh tools/gpu.sh .venv/Scripts/python.exe tools/bench/ab.py 120 native/out/compact_nr.dll@NR_FP16=1 $D@NR_FP16=1 $D@NR_FP16=1,NR_PTX=255
```
