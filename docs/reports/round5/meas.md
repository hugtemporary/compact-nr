# Round 5 report: measurement and the GPU queue (track `meas`)

## State

All six points of the brief are answered. Commits on `r5/meas`: 08e3222 (lock, tools), 33ab150 (line endings), then the
measured memory of the checks, then the time limit of `gpu.sh` with this report. No engine change: there is no `final.dll` of this track.

## Result

Machine A (RTX 5060 Laptop, driver 621.47), 1920x1080, `ab.py`, 2026-12-26 01:57 to 02:15, base engine.

**1. Back to back, a frame's time follows the power limit; paced, it does not.** GPU time of a frame, medians:

| Engine | Back to back, runs | Paced, runs |
|---|---|---|
| V1 bands (`base.dll`) | 6.834, 7.076, 7.176 | 120/s: 6.025, 6.065, 6.060; 60/s (one run): 6.048 |
| V1 chain (`NR_FLOW=0`) | 7.287, 7.455, 7.556 | 120/s: 6.395, 6.423, 6.410; 60/s (one run): 6.409 |
| FP16 k16 (`NR_FP16=1`) | 11.351 (limit 78 W), 13.122 (limit 64 W) | 60/s: 10.816, 10.802 |
| FP16 k8, SM75 on A | 16.062, 18.092 | 60/s: 15.684, 15.665 |

Paired differences:

| Pair | Back to back | Paced |
|---|---|---|
| chain minus bands | +0.404, +0.413, +0.377 (+-0.025 to 0.031) | 120/s: +0.368, +0.360, +0.338 (+-0.007 to 0.013) |
| k8 minus k16 | +4.791 +-0.066, +4.864 +-0.173 | 60/s: +4.871 +-0.011, +4.873 +-0.012 |

(d) **No ranking changed with the mode**; only these two pairs were tried, both with large differences. Two engines that
differ little in time and much in energy could still change places. Runs of one comparison spread by up to 0.03 ms, more
than the +- printed for one run.

(f) **What the saturated card costs**: V1 0.81, 1.01, 1.12 ms; FP16 k16 0.54 ms at a limit of 78 W, 2.32 at 64 W. That is
more than the guess of 0.2 to 0.6. The difference is all of "back to back against paced", not the cap alone: the cap is
active in 92 to 96 % of the samples back to back, and in 0, 53 and 60 % at 120 a second. V1's core clock was 1777 to 1822
MHz back to back and 1950 to 1972 at 120 a second; if time followed the clock alone that would be about 0.5 ms (estimate). The rest is not
attributed.

(e) **The stall of NATIVE N7.** Paced frames of the chain form two peaks, near 6.20 and 6.38 ms, about a quarter in the
lower one. Frames of the bands form one peak at 6.00 to 6.10 with a tail above it and nothing 0.17 below. Reading: the
chain pays the stall in most frames, the bands do not. This is inferred from the distribution; the bands were not tested
directly. **The unattributed 0.35 ms**: the paced banded frame (6.03 to 6.07) is not above the sum of its nodes (6.090 min,
6.195 median, setup run back to back), so between nodes and frame nothing is left to find on an unsaturated card. What
remains is the work of the kernels and its energy. The two were not timed in one run.

`NR_NODES=2`, three runs, chain: sum 6.3 to 6.6 ms; `last` 0.682, 0.874, 0.876 (the stall comes and goes there).

## The tools

- **Lock** (`tools/gpu_lock.py`, `tools/gpu.sh`): classes "timing" and "check"; the rules are in the header of `gpu_lock.py`.
  Same lock directory and queue as before, so unchanged clients work beside it. New: `tools/gpu.checks/` in the main tree
  (members of a group, `holds.txt` with one line a hold; ignored by git on this branch only).
- **Nested take**: a no-op, also under an unchanged `gpu.sh` (found by the callers' command lines). The research pass's
  "`nodes.py` under `gpu.sh` never returns" is the self-deadlock: the old client under the old script hung until its
  time limit in the sandbox.
- **`ab.py`** takes the lock itself after DLL load and file reads; `--fps`, `--compile`, card state, exit 3 when throttled for
  another reason than the power cap (that path has never been triggered). **`nodes.py`**: a hold of 5 s for one V1 run.
- (a) **A hard link does not replace the DLL copy**: Windows returned the same module handle for two links and the original.
  A copy takes 14 ms and is made before the lock. Creating two engines costs 1.4 to 2.2 s of a hold of 5.4 (V1, 40 rounds) to 9.4 s (FP16).
- **Time limit** (asked for by the main session at 02:30): `gpu.sh` ends its command and everything below it after `NR_GPU_LIMIT`
  seconds (480), then releases the lock; exit 124 and a line on stderr. It covers what runs under `gpu.sh`, not the Python tools
  that take the lock themselves. Sandbox: process trees up to four deep, both classes, nothing left; never triggered on the real card.
- **The state sampler costs nothing measurable**: one engine at 120 frames a second, three runs each in one hold: 6.068, 6.076,
  6.082 ms with a sample every 30 s, 6.078, 6.079, 6.078 with one every 20 ms.
- **Memory**: an engine 1150 to 1162 MB (V1), 990 to 1011 (FP16); full gate at most 1635 MB, `contract.py` 1283.

### Tests of the lock

Sandbox repository with the main tree's scripts and the new ones mixed: runs of 24, 26, 26 and 26 dummy jobs. The first
found 3 violations (Git's `sh.exe` launcher was taken for a calling `gpu.sh`), the three after the fix none, nor did four more of 26 with the time limit. Also: exit codes pass,
a timing under a check is refused, a killed check is dropped after 113 s. On the real card: `ab.py`, `nodes.py`, the full
gate (PASS), `contract.py`. **Not run**: `replay.py`, `qcal/emu.py`, `weights.py` with the new class; a killed timing holder
(15 minutes, as before); two real checks side by side on the card.

## Queue

15 to 21 waiting between 02:05 and 02:18, 3 to 8 minutes a turn; the hand-over costs 0.4 s. **The check class brings nothing while a
timing always waits**, since no check joins then. That rule was confirmed by the main session (02:30) and stays.

**Second incident**: 02:41:48 to 02:47 idle. `gpu.sh` was edited in place while shells waited in it; a shell reads its script as
it runs, and a waiter that got the lock went back into the wait loop. Reproduced in the sandbox, the script repaired so that
the three affected waiters continued, the lock removed by the main session. The script's body is now inside `main`, read whole
before it runs, and is replaced by rename only; both were tested with a waiter in it.

**First incident**: 01:49:57 to 01:55:17 the card was held idle by a scratch script of this track. Its command did not start (a
relative path with forward slashes, FileNotFoundError) and a sampling thread kept it alive inside `gpu.sh`. It was not a
nested take. The processes were stopped by id and the wrapper released the lock.

## Tried and dropped

Event records added to the engine's graph to find the stall: they cost 0.2 to 0.4 ms themselves here, and records on leaves
all fire near the end of the graph, so they give no time line. The probe and its engine switch were removed.

## Reproduce

    .venv/Scripts/python.exe swarm/r5/meas/tools/bench/ab.py --fps 0,120 40 <base.dll> <base.dll>@NR_FLOW=0
    .venv/Scripts/python.exe swarm/r5/meas/tools/bench/ab.py --fps 0,60 30 <base.dll>@NR_FP16=1 <base_sm75.dll>@NR_ALLOW_NEWER_SM=1

## For the integrator

Ledger rows: the two tables under Result, with their conditions line. Text for CONVENTIONS C4: "Time engines with
`ab.py --fps 0,120`: a paced frame repeats within about 0.05 ms from run to run where a back-to-back one moves by up to 2 ms
with the laptop's power limit. Say which of the two a number is." NATIVE N7: the stall is paid by the chain; the bands show no sign of it.
