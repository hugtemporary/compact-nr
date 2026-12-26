# Round 5 (night of 2026-12-26): rules common to every track

**Goal**: milliseconds on the frame at 1920x1080, on V1 (FP8 E4M3) and V2 (FP16), and a better autotuner. The user is
asleep: nobody asks anything, nobody waits for an answer. Where a decision is the user's: the conservative option (off by
default, on the branch), written down, go on.

`AGENTS.md` R1 to R9 bind every agent. Everything on disk is in English. Read before starting: `AGENTS.md`; this file;
your brief `swarm/r5/<key>.BRIEF.md` and what it names; `swarm/r5/NOTES.md`; `docs/NATIVE.md` §N7, §N13, §N15, §N17 to §N20
as your track needs; `docs/CONVENTIONS.md` §C3 to §C8; `docs/measurements/README.md` (how the ledger works).
Give the long reports to a reading subagent and keep its conclusions. `docs/reports/merge/rules.md` and `rules2.md` are
the form this file follows; where they differ, this file holds.

## Paths and folders

- Repository root (main tree): the folder that holds `swarm/`. It is **read-only for you**, as are other tracks'
  worktrees, `swarm/r4/`, `native/out/` of the main tree and above all `native/out/weights_cmp/` (the user's results).
- Your folder: `swarm/r5/<key>/`, a git worktree on branch `r5/<key>` made from main at `bb4809c`. The author's files are
  put in and patched. Its `native/out/` holds the weights and the cuBLAS DLLs as **hard links**, and `seq`,
  `quality_sets`, `quality_cache` as **junctions**; `.venv` is a junction too. **Never delete, truncate or rewrite any of
  those: they are the main tree's own files.** Never a recursive delete of your worktree or its `native/out`.
- Bases (engine of main's HEAD): `swarm/r5/base/native/out/base.dll` (development, `sm_120` image), `base_sm75.dll`
  (SM75-only), `base_full.dll` (four images). Read-only.
- `engine.cu` is Latin-1 with CRLF and large: search it, never read it whole. **Edit byte-preserving** (a short Python
  script that reads and writes bytes), then check with `git diff`/`diff` that only your lines changed (`engine.cu` is
  not tracked: diff it against `swarm/r5/base/native/engine.cu`).
- Shared files (`engine.cu`, `flow.cuh`): contiguous blocks marked `// r5/<key>`, nothing reordered or reformatted,
  every edit outside your own files listed in your report by file and function. The ledger, `AGENTS.md` and every doc but
  your report are the integrator's: hand over rows and text.

## Builds

- `sh swarm/r5/tools/build.sh <key> <name>.dll [-DX=1 -Xptxas -v]` from the main root: development build, about 6 min.
  `SM75=1` in front: SM75-only (1 to 3.5 min). `FULL=1`: four images (9 to 20 min or more), once, before you report.
  **3 compile slots** for everyone, taken by the script; never go around them. One build at a time per track (same
  worktree). No edit of sources while your build runs.
- A stand-alone program around one kernel builds in 10 s: copy `swarm/r5/tools/probe.cmd` (`probe.cmd <source.cu>
  <out.exe>`), run it through `sh swarm/r5/tools/slot.sh`. Work there; build an engine only for a lead that survived.
- A killed build leaves `swarm/r5/tools/slot<n>`: release only your own.
- Start long builds in the background and work meanwhile. Independent parts that need neither the card nor the same
  worktree run side by side. A check or bench you write should finish in about a minute unless a reliable answer needs
  longer.

## The card

- **It is shared with two other jobs tonight**: the AMD track (Vulkan checks and timings, branch `amd`, all night) and
  another session's calibration (short). Both take the main tree's `tools/gpu.lock`. Never stop a job that is not yours,
  never touch their files.
- Every command that touches the card runs under the lock: `sh tools/gpu.sh <command>`. **`nodes.py`, `gate.py`,
  `same.sh`, `replay.py`, `tools/qcal/*`, `ngx/run_tests.sh` take the lock themselves: wrapping them in `gpu.sh` deadlocks
  them and blocks everyone for 15 minutes.** `ab.py` does not: wrap it. Track `meas` changes these tools tonight; it
  announces in `NOTES.md` what to use instead (two classes: "timing", exclusive; "check", shared by two), by path under
  `swarm/r5/meas/tools/`. Until then: this paragraph.
- One hold under a minute when possible, never above 8 minutes. Never hold it while thinking. Long jobs in the
  background, never in a foreground command that can time out while it holds the lock.
- Never kill a job that may hold the lock. A job of yours that hangs with it: stop it by id, then remove the lock only if
  its creation time is that job's.
- Look before timing: `nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used --format=csv,noheader`. Idle
  memory in use tonight is about 2.9 GB of 8 (desktop): **two engines at most in one `ab.py` run when memory is above
  3 GB in use**, three otherwise. Load above 10 % outside the lock: wait. Shader compiles of the AMD track and our own
  builds heat the shared cooler: a run whose paired noise is visibly larger than usual is repeated, not argued with.
- A new DLL's first run compiles in the driver for about a minute: do that run first, on its own, then time.
- `CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'` must be set.
- Frame: `sh tools/gpu.sh .venv/Scripts/python.exe tools/bench/ab.py 40 <a.dll> <b.dll>[@NR_X=1]` (read the "paired" lines;
  `AB_W`, `AB_H` for another size). Nodes: `.venv/Scripts/python.exe tools/bench/nodes.py 3 1920 1080 <a.dll> <b.dll>`.
- FP16 here: `NR_FP16=1` on a development or four-image DLL (`m16n8k16`); the SM75-only DLL with `NR_ALLOW_NEWER_SM=1`
  (`m16n8k8`). Say "SM75 on A".

## What counts

- A speed claim is base against new on the **whole frame**, interleaved, **three runs**, paired lines, node times beside
  it, on a quiet card, in the timing class. A gain in a bench that does not show in the frame is not a gain (R7).
- **Bit-identical to the base: on by default. Anything else: off behind an `NR_*` switch whose off state is the base's
  bytes (proven)**, with the gate's numbers (V1) or the distance to PyTorch (V2: max 1 code, MSE 5e-7).
- R1: adapt the PTX-level kernels; no rewrite as high-level CUDA C or library calls. V2: R2, R3, R5, and no kernel loses
  a CTA per Turing SM against the table of §N13. INT8, `cp.async`, `ldmatrix` on V2 need an exception the user has not
  given: measured in probes only.
- Largest lead first; the cheapest experiment that can kill it before building it; nothing below 0.01 ms. When your list
  is done, the next lead you can defend, until nothing above 0.02 ms is left.
- Nothing that spins on memory without a proof that it ends and a watchdog.
- Nothing measured on machine A proves anything about a Turing card or an RTX 30. Tried and dropped, with numbers, is a
  result. Say what was not measured. Never report a check as passed that was not run.
- Hardware and CUDA questions: the official documentation (PTX ISA, CUDA guides), cited. Nothing about the user, the
  machine or the project in a web query.

## Git

- Commit on `r5/<key>` at the end of every finished step: `git add` paths by name (never `-A`, `.`, `-f`); `git status
  --short` and `git diff --cached --stat` before. After a change to one of the author's files (`engine.cu`, `nr.h`,
  `compile.cmd`, `build.ps1`, `smoke.py`, ...): `python tools/engine_patch.py make <root>/native/sm75_mixed_int8_phase2.zip`,
  then `check` with the same argument, so that `native/patches/engine.patch` carries it. Subject: what changed; body: why, the
  measurement, the paragraph. Last line of the message: `Co-Authored-By: Claude Opus 5.6 <noreply@anthropic.com>`. Do not set
  a git identity.
- Never push, fetch, pull, merge, rebase, reset, stash, clean, amend, switch branches, use `--no-verify`, or commit on
  another branch. No weights, binaries, author's files, machine paths or people's names in git (R8).

## Agents, waiting, context

- You may start subagents for reading (long reports, `engine.cu`), documentation, and a review of your own diff before a
  commit. They do not build, touch the card or commit: say so in their brief. The other tracks are not yours to start.
- **Do not end your turn while a build, a bench or a queue is pending: your turn's end is your final report.** Wait with a
  foreground loop on the job's log (up to 9 minutes a call), repeated, that holds nothing.
- Keep tool outputs short.
- Disk: 131 GB free at the start; at most 4 GB per track; stop at 30 GB free. Delete your own old DLLs and logs. No `du`,
  no recursive walk of `native/out`, `third_party/`, `swarm/`.
- No game, no install, no driver, power or system setting, nothing sent to anyone, no memory directory, no program that
  loads NVIDIA's NGX core. Stop only processes you started, by id.

## Report, notes, time

- `docs/reports/round5/<key>.md` in your worktree, committed, from the first hour. First section **State**: where you are,
  the next command. The usage limit can stop everyone at once: whoever resumes reads that file and `git log`. Then: result
  first; what changed by file and function; edits outside your files; reproduce; quality; tried and dropped with numbers;
  what remains (estimates labelled); ledger rows ready to paste; text proposed for `docs/`.
- `swarm/r5/<key>/native/out/final.dll` is the last development build that passed its checks.
- `swarm/r5/NOTES.md`: append only (`cat >>`), date, time, key, addressee. Read it at the start, before touching something
  shared, after each step (track `verify` writes its findings there: fix them before your next step), before you report.
- **13:45 local time on 2026-12-26 (was 07:00; the usage limit stopped everyone from 04:55 to 12:15): start no new lead.** Finish or switch off what is open, full checks, `final.dll`, the report. The
  integrator starts then.
- Your last message is read by the main session: the result in a few lines, commits, what is not done, the report's path.

## Bases and tool times (main session, 01:27 to 01:33, machine A, driver 621.47, 1920x1080)

**The machine is slower tonight than when the documents' numbers were taken: compare paired lines of one run, never a number of tonight with
one of the documents.** `native/out/compact_nr.dll`, 6.06 ms on 2026-12-25, gives 7.55 ms now in the same run as our base (paired -0.009 +- 0.023).
Cause as read: the enforced power limit is 62 to 67 W for most of the time (it goes up to 85), because the laptop shares its budget between CPU and
GPU and other jobs compile (the AMD track's shader compiler, our builds). `sw_power_cap` active, no thermal or hardware slowdown, core 1.75 to 2.0 GHz,
memory clock at moments 9001 instead of 12001 MHz, 73 to 78 °C under load. A change that saves work may look larger or smaller under the cap: say the
clock and the power limit beside a claim.

| Path | Frame, three runs of `ab.py 40` | Sum of nodes, min / median |
|---|---|---|
| V1, `base_full.dll` | 7.234, 6.909, 7.094 ms (`base.dll` paired -0.094, -0.049, -0.030 +- 0.045) | 6.090 / 6.195 (`base.dll`) |
| V2 `m16n8k16`, `base_full.dll@NR_FP16=1` | 11.796, 13.079, 13.351 ms | 11.267 / 11.950 (`base.dll`) |
| V2 `m16n8k8`, `base_sm75.dll`, SM75 on A | 16.899, 18.233, 18.447 ms (paired +5.00, +5.00, +4.81 to k16) | 16.540 / 17.206 |

Per node: `swarm/r5/logs/setup_nodes.txt`. The three bases: full gate PASS, every frame identical to `native/out/compact_nr.dll`, FP16 identical, repeat
identical; `base_sm75.dll` = `compact_nr_sm75.dll` and `base_full.dll` = `base.dll` by `same.sh`. The noise of a paired line at 40 rounds is +-0.045 (V1) and
+-0.10 to 0.27 (FP16); at 200 rounds +-0.023: **a claim below 0.05 ms needs 200 rounds or more, three times.**

Holds, quiet card: `ab.py 40` with two engines 3.4 to 4.3 s (V1), 5.4 to 6.5 s (FP16); `ab.py 4` 1.4 s once the driver has compiled; **first run of a new
SM75-only DLL 39 s** (driver compile); quick gate 13 s of card, 22 s in all; full gate 37 s of card, 72 s in all; `nodes.py 3` with three DLLs 118 s in nine holds;
`same.sh` 9 s a pair of runs and size when nobody waits.

## Tools since 02:57 (track meas is done; these replace the tools named above)

- Under `swarm/r5/meas/tools/`, by path: `gpu.sh` (timing) and `gpu.sh --check` (gate, replay, same, first runs); `bench/ab.py` and `bench/nodes.py` (take the lock themselves);
  `quality/gate.py`, `quality/contract.py`, `replay/replay.py`. A nested take does not hang there. The main tree's old `gate.py`/`nodes.py` still deadlock when wrapped.
- **Frame claims: `ab.py --fps 0,120 40 <a> <b>`, three separate runs, both modes stated.** Paced numbers repeat within about 0.05 ms; back to back they follow the laptop's power
  limit. Base paced: V1 6.03 to 6.07 ms, FP16 k16 10.80 ms.
- At most two tickets a track (one for tune-core, tune-var, scout). A script that holds the card has its own `timeout 90` inside the hold, starts no thread that outlives a failure, and
  computes nothing on the CPU meanwhile. Nobody edits `gpu.sh`/`gpu_lock.py`.
