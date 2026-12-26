# Round 4 (2026-12-23): rules common to every track

Goal, in the user's words: reduce the milliseconds per frame of the FP8 path (V1) as far as possible, **without
losing quality**; this is a first pass. `AGENTS.md` R1 to R9 bind you. Everything written to disk is in English.
Read before starting: `docs/NATIVE.md` §N10 to §N12 (what was done and what was tried and dropped), the round-3
report of your stage in `docs/reports/round3/`, `docs/quality-gate.md`. Do not repeat an attempt listed there as
dropped unless you can say what is different this time.

## Where the time is (measured 2026-12-23 16:35, quiet machine, RTX 5060 Laptop, 1080p, `native/out/compact_nr.dll`)

- Frame: 7.95, 7.88, 7.87 ms (`smoke.py`, 40 frames, three runs); 7.886 ms (`tools/bench/ab.py`, 40 rounds).
- Sum of the 67 nodes, each alone (`NR_NODES=1`): 7.08 and 7.29 ms (two runs). By group, ms:
  features 0.20 | `first` 0.90 | encoder.0.0 0.24, encoder.0.1 0.27 | pair 64/128/256/512 0.29/0.26/0.27/0.25 with
  dw_g 0.07/0.06/0.05/0.03 | global stage 43 nodes 1.41 (expand 0.37, contract 0.41, qkv 0.32, attention 0.14,
  project 0.13) | decoder pair 512/256/128/64 0.23/0.27/0.26/0.31 with dw_g 0.05/0.07/0.08/0.08 | decoder.0.0 0.25,
  decoder.0.1 0.22 | `last` 0.78 | compose 0.19.
- **Frame minus sum of nodes: 0.52 ms at 960x540, 0.73 at 720p, 0.54 to 0.79 at 1080p.** It does not grow with the
  picture: mostly a fixed cost per frame. 0.17 ms of it is the known stall (§N12); the rest is unexplained.
- Cost per pixel at 960x540 / 720p / 1080p / 1440p (ns per 1000 px): features 69/70/93/93, compose 42/43/93/98 (both
  bound by DRAM once their fields leave the 32 MB L2); `first` 492/479/475/454 (not bound by DRAM); the
  half-resolution blocks 161/138/124/120 (this probe does not settle it: small pictures also lose on tiling).
- DRAM: 384 GB/s in theory (24 Gbps x 128 bit), so 35 MB are 0.09 ms. The card's MMA peak is about 14.8 M per ms.

## Tracks

| Key | Subject | Owns |
|---|---|---|
| `flow` | the 0.5 to 0.8 ms between the sum of the nodes and the frame | `warm`, graph capture and launch, `nodes.cuh`, `gdiag.cuh` |
| `global` | the global stage as one chained launch | `global_fm.cuh`, `global.cuh` |
| `edges` | features, `first`, `last`, compose | `onepass32.cuh`, `features16.cuh`, compose in `resample.cuh` |
| `half` | encoder.0.0, encoder.0.1, decoder.0.0, decoder.0.1 | a new header of its own (start from a copy of the kernel in `onepass32.cuh`) |
| `mid` | 64 to 512 channels | `pair.cuh`, `mid.cuh`, `window_e4.cuh` |
| `prune` | structural redundancy of the network, at no quality cost | `swarm/r4/prune/` tools |
| `quant` | lower FP8 error, then spend it on cheaper arithmetic | calibration tools (copies), weight packing in `engine.cu` |

An integrator joins the tracks afterwards: keep changes inside your files where you can, put each change behind a
switch (`NR_*`, off = the base's path, bit for bit), list every edit outside your files by function.

## Where you work

- `native/`, `native/out/`, `tools/`, `docs/`, `AGENTS.md` and other tracks' folders are **read-only for you**. Your
  copy of the engine is `swarm/r4/<key>/native/` (already made). `engine.cu` is Latin-1 with CRLF: edit it with
  byte-preserving replacements (a short Python script), never through a tool that rewrites its encoding.
- Weights are read in place: `native/out/model_dwconv.fp16` with `.qcal` and `.gcal`. A new calibration file goes in
  your folder and is named with `NR_QCAL`.
- **Disk** (limits raised 2026-12-23 17:00, the user freed space): at most 2 GB per track (5 GB for `prune` and
  `quant`). Check the free space before writing more than 1 GB and stop at 6 GB free. Delete your own intermediates.
- No `git commit`, no push, no game started, no driver or system setting changed. Stop only processes you started,
  by id. Do not delete or overwrite anything you did not create.
- Nothing about the user, the machine's paths or this project goes into a web query or an outside service.

## Tools

- Development build, SM120 image only, about 110 s (more when others build):
  `sh swarm/r4/tools/build.sh <key> <name>.dll [-DX=1 -Xptxas -v]`. It waits for one of 3 compile slots (never go
  around them: 1.5 GB of RAM each). One build at a time per track. `FULL=1` / `SM75=1` in front: the four-image and
  SM75-only builds, once, before you report. **A stand-alone bench of one kernel builds in 10 s** (round 3 did so for
  `n32`): make one early if you iterate on a kernel; it takes a slot too.
- GPU: **every command that touches the card runs under the lock**: `sh tools/gpu.sh <command...>`. `gate.py`,
  `replay.py`, `tools/qcal/*` and `swarm/r4/tools/nodes.py` take it themselves: do not wrap those. Never hold it
  while thinking; one hold is under a minute whenever possible, never above 8 minutes.
- **Killing a job that holds the lock leaves `tools/gpu.lock` behind and blocks all seven tracks** (it happened at 17:10
  on 2026-12-23: a stopped training run). Stop long jobs through a stop file checked between holds. If you must kill
  one, check the lock's creation time and remove the lock only if it was that job's.
- Frame: `CUDA_PATH='C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5' sh tools/gpu.sh python
  tools/bench/ab.py 60 native/out/compact_nr.dll swarm/r4/<key>/native/out/<name>.dll[@NR_X=1]` (5 to 10 s; read the
  "paired" lines; repeat three times for a claim). Nodes: `python swarm/r4/tools/nodes.py 3 1920 1080 <dll> <dll>`.
- Quality: `.venv/Scripts/python.exe tools/quality/gate.py <dll> --quick` while iterating, without `--quick` before
  reporting.
- Speed of your own work: keep a foreground command under two minutes; run builds in the background and read or
  write code meanwhile; run independent CPU work in parallel when the machine allows it. Never run two timings at
  once, never time outside the lock, never drop a check to save time. Do not run `du` or `grep -r` on
  `third_party/` or `native/out/` as a whole.
- **Look things up.** For anything about the hardware or CUDA (instruction semantics, cache policies, graph and stream
  behaviour, launch order guarantees, occupancy limits), consult the official documentation (CUDA C++ Programming
  Guide, PTX ISA, CUDA Runtime/Driver API, CUDA Binary Utilities) with web search or the `web-fetch` agent, and the
  toolkit's headers, instead of relying on memory. Cite what you used in the report. Then measure.

## What counts

- A speed claim is base against new, interleaved, on the **whole frame**, three runs, with the node times beside it. A
  gain in a stand-alone bench that does not show in the frame is not a gain.
- Quality: "without losing quality" means the full gate says PASS, and bit-identical is best. If the output changes,
  give the gate's numbers per set. A change that costs quality may be reported as an option, off by default (D23).
- First pass: take the largest lead first; settle it with the cheapest experiment that can kill it (an ablation or an
  upper bound) before building it. Report when each lead of your brief is settled by a measurement; do not
  polish below 0.01 ms.
- No hang risk: anything that spins on memory needs a proof that it terminates and a watchdog that releases it.
- Honest report: what was measured, what was not, what failed. "Tried and dropped, with numbers" is a result.

## Report

`swarm/r4/<key>/REPORT.md`: result first (base against new, frame and nodes); what changed by file and function; edits
outside your files; how to build and reproduce; quality; tried and dropped with numbers; what remains, with
estimates labelled as such; ledger rows ready to paste (format of `docs/measurements/README.md`, full conditions).
The DLL to merge is left at `swarm/r4/<key>/native/out/final.dll` (development build), sources in place.

## Closing the round (added 2026-12-23 20:35, after the usage limit stopped five tracks)

- Successors continue from `swarm/r4/<key>/HANDOVER.md` (made from the predecessor's transcript). `swarm/r4/NOTES.md` has the notes
  between tracks and the state at the stop. `flow` is finished; `half` is finishing.
- **Finish what is open; open no new lead.** The account's usage limit can stop the round again: write `REPORT.md` early and
  update it, leave `native/out/final.dll` valid at every moment, keep outputs you read short.
- Three times today a killed job left `tools/gpu.lock` behind and stopped every track. Do not kill a job that may hold it; long jobs
  run in the background, never in a foreground command that can time out while it holds the lock.
- Compile slots: a killed build leaves `swarm/r4/tools/slot<n>` behind. Release only a slot of your own.
