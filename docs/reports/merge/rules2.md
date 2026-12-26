# Merge swarm 2 (2026-12-25): rules common to every track

The merge with nr-dropin (DECISIONS §D28) is not finished: step 4 (nr-dropin's paths as plans of this engine) is not
started, step 5 (the faster family per stage and per card) has two stages, and the first swarm left things open (NATIVE
§N17 "Not done", `docs/reports/merge/handoff.md` §4). This swarm does that: five tracks at once, then an integrator.
The user's words for this session, translated: "continue the merge, not finished, a few steps left. Make each agent
commit at the end of each step or thing done, and propose to push; push with my agreement."

**The rules of the first swarm hold as written: read `docs/reports/merge/rules.md` in full** ("Tools", "What counts",
the GPU lock, the compile slots, disk, byte-preserving edits, look things up, honest report). This file only says what
is different. `AGENTS.md` R1 to R9 bind you. Everything written to disk is in English.

Read before starting, in this order: `AGENTS.md`; `docs/reports/merge/rules.md`; `docs/reports/merge/handoff.md`;
`docs/NATIVE.md` §N17 (the engine as joined, and "Rules for whoever changes the engine now"), §N13 and §N15 as your
track needs; `docs/DECISIONS.md` §D28 to §D37; `docs/measurements/README.md` and `docs/measurements/2026-12-24.md`;
the first swarm's report your brief names; then `swarm/merge2/<key>.BRIEF.md` (your brief).

## Tracks

| Key | Subject | Owns |
|---|---|---|
| `p16` | nr-dropin's FP16 path, levels of 256, 128 and 64 channels, in the engine (step 4: `ptx_v2_k8`, `ptx_v2`) | `NR_PTX` bits 8, 16, 32; its block of `ptx.cuh`'s table; its call sites in `engine.cu` |
| `p32` | nr-dropin's FP16 path at 32 channels (the half- and full-resolution blocks) (step 4) | `NR_PTX` bits 64, 128; its block of `ptx.cuh`'s table; its call sites in `engine.cu` |
| `p8` | nr-dropin's FP8 path (`ptx_v1`) in the V1 path, stage by stage (steps 4, 5) | a new switch `NR_PTX8` (mask); its block of `ptx.cuh`'s table; its call sites in `engine.cu` |
| `f16` | this engine's own FP16 kernels that are still a chain: the window kernels of 64 to 512 channels and the global stage (D32, step 4 of track `T8`) | `mid16.cuh`, `global16.cuh`, `onepass32_f16.cuh`, the FP16 entries of `flow.cuh`, `tools/verify16/` |
| `pack` | what the first swarm left open around the engine: the NGX boundary reads `nr_path()`, `-OneFile -Sm75Only`, the tuner's missing families, the plan's build check, the tester's kit | `ngx/`, `native/plan.cuh`, `tools/tune_*.py`, `tools/ptx/tune_ptx.py`, `candidates.py`, `tools/make_kit.sh`, `tools/bench/card.py` |

An integrator joins the branches afterwards (`m2/integ`), then the main session proposes the push to the user.

**Where tracks meet**

- `engine.cu`, `ptx.cuh` (the `embedded[]` table, the `PTX_*` slots, `ptx_setup`) are shared by `p16`, `p32`, `p8`.
  Each adds its entries in one contiguous block marked `// m2/<key>` and its launches at the call sites behind its own
  bits; nobody reorders or reformats what is there. A helper another track could use: say so in `NOTES.md` at once.
- `f16` changes this engine's kernels; `p16` and `p32` run nr-dropin's in the same stages. They do not edit the same
  files: `p16`/`p32` leave `mid16.cuh`, `global16.cuh`, `onepass32_f16.cuh` and `flow.cuh` alone (a PTX kernel is
  `OTHER` to `flow.cuh`: launched whole), `f16` leaves `ptx.cuh` alone.
- `pack` owns `plan.cuh` and the tools of the tuner. A track that needs a new plan switch or a candidate family writes
  it to `NOTES.md`; `pack` or the integrator adds it.
- The ledger (`docs/measurements/`), `AGENTS.md` and every doc but your own report are the integrator's: you hand over
  rows and proposed text in your report. `AGENTS.md` stays a short entry point: nobody appends status to it.

## Where you work: a git worktree, and you commit

- **Your folder is `swarm/merge2/<key>/`: a git worktree of this repository on the branch `m2/<key>`**, made from
  `merge-nr-dropin` at `06782a3`. It is a full checkout: `native/` (the model author's files are already put in by
  `tools/engine_patch.py apply`; they are untracked), `tools/`, `ngx/`, `vendor/`, `docs/`. Its `native/out/` has the
  weights as hard links (`model_dwconv.fp16` with `.qcal` and `.gcal`, `dropin_qat_v5.fp16` with `.qcal`) and `seq` as
  a junction to the captured sequences: **never delete, truncate or rewrite those** (a hard link is the same file as
  the main tree's; replace nothing in place there).
- Edit the tracked files in your worktree, in place. The main tree (the repository root outside `swarm/`) and the other
  tracks' worktrees are **read-only for you**; run the main tree's tools on your DLL by path as `rules.md` shows, or
  your worktree's copy of a tool when you changed it (run it from your worktree's root).
- **Build**: `sh swarm/merge2/tools/build.sh <key> <name>.dll [options]` from the repository root, same options and
  slots as `rules.md` (`SM75=1`, `FULL=1`); it writes `swarm/merge2/<key>/native/out/<name>.dll`. Checked on
  2026-12-25 with an SM75-only build of `integ`. The stand-alone probe: copy `swarm/merge/t1/probe/build.cmd`.
- The bases to compare with, in the main tree: `native/out/compact_nr.dll` (four images) and
  `native/out/compact_nr_sm75.dll`. They are the engine of commit `5b7f2bc`, which is your worktree's source.
- **Commit at the end of every finished step** (user's rule, CONVENTIONS §C3). A step is finished when it builds and
  its checks pass (off is the base bit for bit; on has the right picture and a measurement). Then, in your worktree:
  after a change to one of the author's files (`engine.cu`, `compile.cmd`, `build.ps1`, `nr.h`, …) run
  `python tools/engine_patch.py make <repository root>/native/sm75_mixed_int8_phase2.zip` then `check` with the same
  argument, so that `native/patches/engine.patch` carries it; `git add` the paths you changed, by name (never
  `git add -A` or `.`); `git status --short` and `git diff --cached --stat` to see that nothing else is in; one logical
  change per commit; subject says what changed, body says why, the measurement, and the paragraph it implements; the
  message ends with the line `Co-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>`. The identity is the
  repository's (do not set `user.name` or `user.email`). Also commit your report when it changes materially.
- **Never**: `git push`, `git fetch`/`pull`, a checkout of another branch, `merge`, `rebase`, `reset --hard`, `stash`,
  `clean`, `worktree` commands, a commit on any branch but `m2/<key>`, `--no-verify`, an amend of a commit already
  reported. Nothing that is ignored by `.gitignore` gets forced in (`git add -f`): no weights, binaries, PTX output, no
  file of the model author, no game file, no machine path or person's name in a tracked file (R8, CONVENTIONS §C2).
- Disk: 18 GB free at the start for everyone; at most 1.5 GB per track; check before writing more than 500 MB; stop at
  8 GB free. Delete your own old DLLs and logs. No `du`, no recursive walk of `native/out`, `third_party/`, `swarm/`.
- No game started, no host package touched, nothing sent to anyone, no driver or system setting, nothing installed, no
  memory directory. Stop only processes you started, by id. Start no agents of your own except `web-fetch` for
  documentation. Do not run a program that loads NVIDIA's NGX core.

## Report and state

- **`docs/reports/merge/<key>.md` in your worktree** (new file, tracked, committed): the form of `rules.md` "Report and
  state" (result first; what changed by file and function; how to reproduce; quality; tried and dropped with numbers;
  what remains; ledger rows ready to paste; text proposed for `docs/`). Write it early and keep it current, with a
  first section "State" that says at every moment where you are and the next command: the usage limit can stop every
  agent at once, and whoever resumes reads only that file and `git log m2/<key>`.
- `swarm/merge2/<key>/native/out/final.dll` is always the development build of your last commit that passed its checks.
- Notes between tracks: append to `swarm/merge2/NOTES.md` (date, time, key). Read it when you start, before touching
  something shared, and before you report.
- Nothing measured on machine A proves anything about a Turing card; say "SM75 on A". The acceptance of an FP16 stage
  on nr-dropin's kernels is the distance to PyTorch (max 1 code, MSE 5e-7 with history, `tools/replay/replay.py`); such
  a stage is off by default (DECISIONS §D33). Off must be the base's bytes (full gate, `tools/quality/same.sh`).
- Your last message is read by the main session, not by the user: the result in a few lines, the commits
  (`git log --oneline 06782a3..m2/<key>`), what is not done, the path of the report.
