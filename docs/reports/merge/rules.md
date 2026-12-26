# Merge swarm (2026-12-24): rules common to every track

The merge with nr-dropin (DECISIONS §D28 to §D32) goes on as five tracks at once, then an integrator. What the user
wants, in their words, translated: one project that has the kernels made here and those of the other build, all in our
architecture, CUDA, not Vulkan; nr-dropin's autotuner on top; in the end one DLL to drop into builds easily; the FP16
path improved with what was done for FP8, because a tester's RTX 2080 Ti has to reach about 8 ms with our build.

`AGENTS.md` R1 to R9 bind you. Everything written to disk is in English. Read before starting, in this order:
`AGENTS.md`; `docs/reports/merge/handoff.md` (the whole of it: your track's notes are in §4, what cost time in §5);
`docs/DECISIONS.md` §D28 to §D32; `docs/measurements/README.md` (how the ledger works) and
`docs/measurements/2026-12-24.md` (both engines on this card, per level); `docs/NATIVE.md` §N13 (the FP16 path), §N15
(round 4: bands, switches, rules for whoever changes a kernel), §N16 (the merge's first engine changes); then your
`swarm/merge/<key>/BRIEF.md` and what it names. Do not repeat an attempt a report lists as dropped unless you can say what
is different this time.

## Tracks

| Key | Subject (step of §D28) | Owns | Folder |
|---|---|---|---|
| `t1` | loader: nr-dropin's PTX modules in the engine (2, rest of 3) | a new `native/ptx.cuh`; the embedding in `tools/ptx/build.py`, `compile.cmd`, `build.ps1`; weight copies in read order | `swarm/merge/t1/` |
| `t3` | tuner: the autotuner (6) | a tuner beside `tools/ptx/check.py`; the plan file the engine reads | `swarm/merge/t3/` |
| `t4` | dropin: one `nvngx_dlssnr.dll` (8) | `ngx/`, the build scripts' link step | `swarm/merge/t4/` |
| `t5` | options: half resolution, fallback chain, self-test (7) | new kernels around the network, engine creation's choice of path | `swarm/merge/t5/` |
| `t8` | fp16: the FP8 path's techniques on the FP16 path (§D32) | `onepass32_f16.cuh`, `mid16.cuh`, `global16.cuh`, the FP16 path's feature and compose kernels, their entries in `flow.cuh` | `swarm/merge/t8/` |

An integrator joins the tracks afterwards. Make its work possible: keep changes inside your files where you can, put
each change behind a switch (`NR_*`; its off state is the base's path, bit for bit, and you prove it), list every edit
outside your files by file and function.

**Who does what where tracks meet** (decided before the start; if it does not hold, write to `NOTES.md` and go on with
what does not depend on the answer):

- `t5` and `t8` both need the feature and compose kernels. **`t8` owns the FP16 path's** (`features_h`, `compose4`, the
  lift of `onepass32_h`). `t5` does not edit an existing feature or compose kernel in place: half resolution comes as
  kernels of its own in a new header, around the unchanged network, on the V1 path first.
- `t1`'s first stage is the global blocks' products on the FP16 path. `t1` adds its launches at the call sites in
  `engine.cu`, behind its switch, and does not edit `global16.cuh`; `t8` leaves the global stage's launches alone until
  its first two steps are done.
- `t1` owns the embedding step of `tools/ptx/build.py`. `t3` builds beside it (imports it, copies what it must change)
  and says in `NOTES.md` what it needs from `ptx.cuh` (choosing a variant and a launch geometry by name).
- "Never crash the host": `t5` does it inside the engine (creation falls down the chain of paths, a frame that fails ends
  in a plain copy of the input); `t4` does it at the DLL's boundary (the exports).
- `t1`, `t3` and `t5` all touch engine creation in `engine.cu`: small edits, each behind its switch, listed by function.

## Where you work

- `native/`, `native/out/`, `tools/`, `ngx/`, `vendor/`, `docs/`, `AGENTS.md`, `swarm/merge/base/` and other tracks'
  folders are **read-only for you**. Your copy of the engine is `swarm/merge/<key>/native/` (already made, with an `out/`);
  `swarm/merge/base/` is the same sources untouched (`native/`, `ngx/`, `tools/ptx/`): `diff` against it to show what you
  changed. A tool of `tools/` that you must change: copy it into `swarm/merge/<key>/tools/` and change the copy.
- `.gitattributes` says `* -text`. `engine.cu` is Latin-1 with CRLF; other files have their own line ends. **Edit with
  byte-preserving replacements** (a short Python script that reads and writes bytes), never through a tool that rewrites
  encoding or line ends, and check with `diff` against the base that only the lines you meant changed.
- Weights are read in place: `native/out/model_dwconv.fp16` with `.qcal` and `.gcal`; nr-dropin's as
  `native/out/dropin_qat_v5.fp16`. Captured sequences: `native/out/seq/`. The generated PTX of nr-dropin's 139 kernels:
  `native/build/ptx/` (with `stats.json`). nr-dropin's package unpacked: `third_party/nr-dropin/nr-dropin-DEV/`; its
  profiles of this card: `third_party/nr-dropin/measure/`.
- **Disk: 25 GB free at the start, for everyone.** At most 2 GB per track. Check the free space before writing more than
  500 MB (`Get-PSDrive C`) and stop at 8 GB free. Delete your own intermediates (old DLLs, logs). Never run `du`, a
  recursive `grep` or anything that walks `native/out`, `third_party/` or a shader cache: it takes minutes and disturbs
  every timing meanwhile.
- **Nothing leaves your folder**: no `git` command that writes (no commit, stash, checkout, add, push), no game started,
  no driver or system setting changed, nothing installed, nothing sent to anyone (the tester's kit is the user's to send).
  Stop only processes you started, by id. Do not delete or overwrite anything you did not create. Do not write to any
  memory directory. `docs/`, `AGENTS.md` and the ledger are the integrator's to update: you hand over rows and text.
- Nothing about the user, the machine's paths or this project goes into a web query or an outside service.
- Work alone: start no agents of your own, except `web-fetch` to read documentation.
- Do not run a program of ours that loads NVIDIA's NGX core (`core_probe` of `docs/reports/round3/ngx.md`): it made
  NVIDIA's updater run on this machine.

## Tools

All commands from the repository root.

- **Development build**, SM120 image only, **6 min** (365 s measured this morning with nothing else building; more when
  others build), so think before each one and try a kernel in a stand-alone program first:
  `sh swarm/merge/tools/build.sh <key> <name>.dll [-DX=1 -Xptxas -v]` writes `swarm/merge/<key>/native/out/<name>.dll`.
  It waits for one of 3 compile slots (never go around them: 1.5 GB of RAM each). One build at a time per track.
  `SM75=1` in front: the SM75-only DLL (the Turing image, `m16n8k8`; 1 to 3.5 min). `FULL=1` in front: the four-image
  DLL (9 to 20 min or more): once, before you report. Do not edit sources while your build runs.
- **A stand-alone program around one kernel builds in 10 s**: `swarm/merge/t1/probe/build.cmd <source.cu> <out.exe>`
  (one `sm_120` image, the driver API linked; copy it). Make one early if you iterate on a kernel; it is a compile too,
  so run it through `sh swarm/merge/tools/slot.sh`.
- **GPU: every command that touches the card runs under the lock**: `sh tools/gpu.sh <command...>` (the repository's
  `tools/gpu.sh`, no copy of it). `tools/quality/gate.py`, `tools/replay/replay.py`, `tools/bench/nodes.py`,
  `tools/qcal/*` and `ngx/run_tests.sh` take it themselves: do not wrap those. Never hold it while thinking; one hold is
  under a minute whenever possible, never above 8 minutes. A search that needs the card for longer takes the lock per
  batch and can be stopped through a stop file between holds.
- **Killing a job that holds the lock leaves `tools/gpu.lock` behind and blocks every track** (three times in round 4).
  Do not kill a job that may hold it. Run long jobs in the background, never in a foreground command that can time out
  while it holds the lock. If you must kill one of yours, check the lock's creation time and remove the lock only if it
  was that job's. A killed build leaves `swarm/merge/tools/slot<n>` behind: release only a slot of your own.
- **Frame time**: `CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5' sh tools/gpu.sh
  .venv/Scripts/python.exe tools/bench/ab.py 40 native/out/compact_nr.dll swarm/merge/<key>/native/out/<name>.dll[@NR_X=1]`
  (interleaved; read the "paired" lines; three engines at most in one run on this 8 GB card; `AB_W`, `AB_H` for another
  size). **Node times**: `.venv/Scripts/python.exe tools/bench/nodes.py 3 1920 1080 <dll>[@NR_X=1] <dll>`.
- **The FP16 path on this card**: `NR_FP16=1` on a development or four-image DLL runs the `m16n8k16` kernels; the
  SM75-only DLL with `NR_ALLOW_NEWER_SM=1` runs the `m16n8k8` kernels. Neither describes a Turing card: say "SM75 on A"
  as the ledger does. The bases: `native/out/compact_nr.dll` and `native/out/compact_nr_sm75.dll`.
- **Quality**: `.venv/Scripts/python.exe tools/quality/gate.py <dll> --quick` while iterating, without `--quick` before
  reporting (`docs/quality-gate.md`; `--env NR_X=1` for switches). The FP16 output's distance to PyTorch:
  `tools/replay/replay.py` (INTEGRATION §I13). The gate's FP16 check asks for bit-identity with the base.
- Before a timing, look at the card: `nvidia-smi --query-gpu=temperature.gpu,utilization.gpu,memory.used
  --format=csv,noheader`. Above 10 % load or far more memory in use than 1 GB, something else runs on it (the user may
  use the machine): wait, and if it stays, write the time into `NOTES.md` and keep to work that needs no timing. A new
  DLL's first run waits about a minute for the driver's compile, and an idle laptop card starts at a low clock: warm up
  before timing. The machine drifts by 0.7 ms on V1 within a day: only the paired lines of one `ab.py` run compare.
- Speed of your own work: keep a foreground command under two minutes; run builds in the background and read or write
  code meanwhile. Never run two timings at once, never time outside the lock, never drop a check to save time.
- **Look things up.** For anything about the hardware or CUDA (PTX instruction semantics and which architecture has
  them, cache operators, graph and stream behaviour, module loading, launch order guarantees, occupancy limits, linker
  options), consult the official documentation (CUDA C++ Programming Guide, PTX ISA, CUDA Driver and Runtime API, CUDA
  Binary Utilities, the toolkit's headers under `CUDA_PATH`) instead of relying on memory. Cite what you used in the
  report. Then measure.

## What counts

- A speed claim is base against new, interleaved, on the **whole frame**, three runs, with the node times beside it. A
  gain in a stand-alone program that does not show in the frame is not a gain (R7).
- **Off is the base, bit for bit**: with your switches off (or absent), the full gate against `native/out/compact_nr.dll`
  says PASS with every frame identical, and the SM75-only build gives the picture of `compact_nr_sm75.dll`. An option that
  changes the picture is off by default and comes with the gate's numbers per set (DECISIONS §D23).
- The FP16 path's acceptance is its distance to PyTorch (max 1 code, MSE 5e-7 with history) or bit-identity with the base:
  say which of the two a change meets. V2 uses only what Turing has (R5); the prescribed matrix instructions only (R2);
  FP16 accumulation (R3); kernels are PTX-level work, adapted, not replaced by library calls (R1).
- Take the largest lead first; settle it with the cheapest experiment that can kill it before building it. Do not
  polish below 0.01 ms.
- No hang risk: anything that spins on memory needs a proof that it terminates and a watchdog that releases it.
- Honest report: what was measured, what was not, what failed. "Tried and dropped, with numbers" is a result. Nothing
  measured on machine A proves anything about a Turing card.

## Report and state

- `swarm/merge/<key>/REPORT.md`: result first (base against new, frame and nodes, or what now works); what changed by
  file and function; edits outside your files; how to build and reproduce; quality; tried and dropped with numbers; what
  remains, with estimates labelled as such; ledger rows ready to paste (format of `docs/measurements/README.md`, full
  conditions); text proposed for `docs/` where a decision or a rule changes.
- **Write `REPORT.md` early and keep it current**: the account's usage limit can stop every agent at once (it did in
  round 4). At every moment the file says where you are and what to do next, and `swarm/merge/<key>/native/out/final.dll`
  (development build of your sources as they stand, last state that passed its checks) is valid. Keep the outputs you read
  short.
- Notes between tracks and to the main session: append to `swarm/merge/NOTES.md` (date, time, your key). Read it when you
  start, when you are about to touch something another track owns, and before you report.
- Your last message is read by the main session, not by the user: the result in a few lines, what is not done, and the
  path of the report.
