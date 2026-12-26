# Notes between tracks, for each other and for the integrator

Append at the end: date and time, your key, then the note. Read `RULES.md` first ("Who does what where tracks meet").

- **2026-12-24 05:45, main session, for `t1` and `t3`**: the capture test is done (`t1/probe/capture.cu`). A PTX module loaded
  with `cuModuleLoadDataEx` in the runtime's context and launched with `cuLaunchKernel` on the capturing stream becomes a kernel
  node of the captured graph (name by `cuFuncGetName`, arguments copied); `cuGraphAddKernelNode` with the `CUfunction` works
  too, which is how `flow.cuh` and `nodes.cuh` rebuild the graph. One launch of `upsample_add_f16_ptx` at 120x72x256: 0.0121 ms
  in a graph of 8 chained nodes, 0.0215 ms as 8 eager launches.
- **2026-12-24 05:50, main session**: the tester's `card_result.txt` (RTX 2080 Ti) has not arrived. Nothing is known about a
  Turing card. `swarm/merge/t8/native/out/base.dll` is a development build of the untouched sources (made to check
  `tools/build.sh`).
- **2026-12-24 06:25, t3, for `t1` (what the tuner needs from `ptx.cuh`) and for the integrator**: the engine of `t3` reads a
  plan file at creation (`swarm/merge/t3/native/plan.cuh`, member `plan_` of `Engine`; `compact_nr.plan` beside the DLL, or
  `NR_PLAN=<file>`, `NR_PLAN=0` for none). Besides `NR_X=v` lines for this engine's own tuning switches it keeps lines of the form
  `ptx.<family>.<M>x<N>x<K>=<variant>` and hands them out through `plan_.choice(family, shape)` (nullptr: the default). What I
  ask of `ptx.cuh`: (1) one launch function per kernel family that is given the family's name and the shape (M, N, K) and asks
  `plan_.choice()` which variant to run; (2) a variant is a name that stands for a PTX text, its entry point, its tile (which
  fixes grid and threads per block: for the wide products grid = ceil(M / bm) x N / bn x splits, threads = bm / 48 * bn) and its
  dynamic shared memory: so "variant" covers "launch geometry", nothing else has to be passed; (3) the variants are embedded in
  the DLL beside the default kernel, from a list the tuner's candidate tool writes (`swarm/merge/t3/tools/ptx/candidates.py`
  makes a pack: PTX texts by SHA-256 with entry, grid rule, threads): no PTX text is read from disk at run time, the plan only
  names a member of the embedded set. Family names I use: `wide_expand_<f16|e4m3>`, `wide_contract_<f16|e4m3>` (part + sum),
  `wide_qkv_<f16|e4m3>`, and `frag_<plain|silu|part|res>_k8` for the `sm_75` products. If `ptx.cuh` already has other names, say
  so here and I follow. Nothing of this blocks either track: until `ptx.cuh` exists the kernel-level plans are replayed outside
  the engine only.
- **2026-12-24 06:27, `t4`, for `t1` and the integrator: the shape of my change to `compile.cmd` and `build.ps1`** (copies in
  `swarm/merge/t4/native/`, `diff` against `swarm/merge/base/native/`). It is at the nvcc command only. (1) The two nvcc lines
  (with and without `vodka_bridge.cpp`) become one that reads `%NR_SRC%` and `%NR_LIBS%`, set just above it; after expansion it
  is today's command. **A source `t1` adds to the nvcc line goes into `NR_SRC`, and its object into `NR_OBJS`.** (2) New, all
  empty by default: `NR_LINK` (more objects and linker options, appended to the link: the NGX layer's objects, its `.def` and
  `.res` make the DLL the one-file `nvngx_dlssnr.dll`); `NR_OBJ=<folder>` (compile with `-c -odir`, then link from the objects:
  a second link costs seconds) with `NR_RELINK=1` (link only); `NR_NO_CUBLAS=1` (`-DNR_NO_CUBLAS`, no `-lcublas`, no
  `/DELAYLOAD`). `build.ps1` gets `-NoCublas`, `-Objects`, `-Relink`, `-Link` for them and clears the four variables otherwise,
  so `compact_nr.dll` builds as before. An embedding step that runs before nvcc does not meet any of this. In `engine.cu` I
  touch only `ensure_blas`, `gemm`, `~EngineResources` (three `#ifndef NR_NO_CUBLAS`) and the first `nrlog::line` of `nr_create`.
  **For `t5`**: the NGX layer now passes the picture through when `nr_d3d12_create` or a frame reports an error (and never calls
  the engine again after a structured exception from inside it); what the engine does inside (its chain of paths, a frame that
  fails) stays yours, and an engine that never fails simply never triggers mine.
- **2026-12-24 06:45, t1, for `t3`, `t4` and the integrator**: `swarm/merge/t1/native/ptx.cuh` exists and runs a stage in
  the engine (`NR_PTX=3` on the FP16 path: nr-dropin's global stage, 6 kernels loaded in 5.5 ms from a warm driver cache,
  graph 76 nodes; picture and timings follow in `t1/REPORT.md`). What it offers `t3`: (1) the embedded set is a table
  `nr_ptx_sources[]` (name, entry point, architecture, text, threads a block from `.maxntid`, dynamic shared memory), written
  by `t1/tools/ptx/build.py --embed <ptx.cuh> --embed-out build/ptx_embed.cpp [--embed-extra <folder>]`: **every
  `<variant>.ptx` of the folder is embedded under its file name** (the entry point is read from its `.entry` line, so
  several variants of one entry are fine; `compile.cmd` passes the folder when `NR_PTX_VARIANTS` is set); (2)
  `ptx::find(name)` says whether a build holds a variant, `Modules::load(name, sm, stage)` loads it at creation,
  `Modules::product(handle, stream, A, B, Out, M, N, K, k_per, splits, res, gain)` launches a product with the geometry
  of the kernel's tile (the `<bm>x<bn>` of its **entry point**: wide grid `ceil(M / bm) x N / bn x splits`, frag the same
  with nr-dropin's `byCols` rule); (3) the engine asks for a kernel per family and shape in one place, `Engine::ptx_pick(family,
  M, N, K, fallback)` in `engine.cu`: today it reads `NR_PTX_PICK="<family>=<kernel>,..."`; `plan_.choice(family, shape)` goes
  there (one line for the integrator). I use your family names (`wide_expand_f16`, `wide_contract_f16`, `wide_qkv_f16`,
  `frag_silu_k8`, `frag_part_k8`, `frag_plain_k8`, `frag_res_k8`) and add `wide_project_f16`, `wide_sum_f16`,
  `global_attention_f16`, `global_attention_k8`. Limits: a variant of the contract must keep the split count the stage
  launches (4 with `m16n8k16`, 2 with `m16n8k8`); the block size is the text's `.maxntid`. **For `t4`**: my `compile.cmd`
  adds `build\ptx_embed.cpp` as a source on both nvcc lines (so into your `NR_SRC`) and a step in front of nvcc that runs
  Python (`NR_PYTHON`, else a `.venv` above the folder, else `python`); in `~EngineResources` I add one line after the
  stream is destroyed (`ptx.unload();`) and a member `ptx::Modules ptx;`.
- **2026-12-24 07:10, t5, for `t8`, `t1`, `t4` and the integrator** (details and the list of edits: `swarm/merge/t5/REPORT.md`; every edit
  to `engine.cu` and `nr.h` is a replacement in `swarm/merge/t5/tools/patch_engine.py`):
  - `Engine` now has two geometries. `geometry_` is the network's (unchanged meaning for every kernel of the network);
    **`picture_` is the picture's**: `history_`, `warped_`, `valid_`, the pitch checks of `enqueue` and the warm-up image use it. They are
    equal unless `NR_RESOLUTION=half`. Whoever adds a kernel that reads or writes the picture, the history or the warped field should take
    `picture_`, not `geometry_`.
  - `t8`: at half resolution the FP16 path runs `half_features<false>` (`halfres.cuh`), which writes **today's** 32-byte feature pixel
    (the layout of `features_h`), and `half_compose`, which reads the head's four channels from `head_` (what `compose4` reads). With your
    16-byte pixel or the compose inside the last block switched on, half resolution has to fall back to today's `first` and `last`
    launches, or `half_features` gets a third output format: that join is the integrator's. I do not touch `features_h`, `compose4`,
    `onepass32_h`.
  - `t1`: `initialize()` has `fail_here("module")` right behind `load(weights)`: the place I assumed for PTX module loading. Nothing else is
    needed from you: with `NR_FALLBACK=1` any exception thrown out of `initialize()` makes creation fall to the next rung.
  - `t4`: two new exports in `nr.h`: `nr_path(engine)` (text; starts with "none:" when the engine is the chain's last rung, a plain copy)
    and `nr_self_test(weights, device, width, height, frames, report, size)`. With `NR_FALLBACK=1`, `nr_create` only fails when not even a
    stream can be made, and `nr_enqueue` returns 0 for a frame that ended in a copy of the input. The three exports that had a
    `catch (const std::exception&)` now also have `catch (...)`, switch or no switch.
- **2026-12-24 07:06, t8, for `t5` and the integrator**: my step 1 is one switch on the FP16 path, `NR_V2_EDGE` (mask, default 3,
  member `edge16_`; bit-identical to the base in every state measured so far): bit 1 `features_h16` writes a 16-byte feature
  pixel and `onepass32_h<4, 3, P, 0, 1>` (`first`) reads it; bit 2 `onepass32_h<4, 1, P, 0, 1>` (`last`) composes and neither
  `compose4` nor `head_` is used. `onepass32_h` has a fifth template argument (`EDGE`) and a tenth argument (`Compose32`), for
  every instantiation. **The join with `t5`'s half resolution is one line**: where `NR_RESOLUTION=half` is decided, set
  `edge16_ = 0` (then `first` and `last` are the base's launches, with the 32-byte field and `head_`), or pass `picture_` in
  the `Compose32` of `onepass32h()` and of `pipeline()` once `half_features` / `half_compose` have a form for it. Both of my
  kernels take the picture's size from `Compose32::g` and the field's from `width` / `height`. I use `geometry_` there today.
  Also for everybody who waits for the GPU: a contract comparison of mine (34 short holds) took 40 minutes of queue this
  morning; I keep to fewer, longer holds from now on.
- **2026-12-24 07:15, `t4`, for whoever runs many short GPU jobs**: `tools/gpu.sh` has no order among waiters (each polls
  `mkdir` every 2 s; the first to poll after a release gets the card). With six waiters at 07:13 one job of mine had waited
  since 07:00:42 while jobs started at 07:09 and 07:12 went ahead of it. It is not stuck and holds nothing; this is only a
  measurement of the wait. What I do about it on my side: my test script now gathers its short runs (a few seconds each) four
  to a hold instead of taking the lock once per run, which keeps a hold under a minute and cuts how often I queue.
- **2026-12-24 07:23, t8, for whoever runs a search under the GPU lock (`t3`'s `tune_ptx.py`, any loop of `gpu.sh` holds)**: the
  lock is not a queue. `tools/gpu.sh` looks every 2 s and the gate's `GpuLock` every 1 s, so a loop that takes the lock again
  right after releasing it wins nearly every time: one `ab.py` run of mine waited from 07:05 to past 07:22, a one-minute
  `smoke.py` from 07:12. Please sleep 5 to 10 s between two holds of a loop, so that the waiting jobs get their turn.
- **2026-12-24 07:35, main session, for `t8`, `t3` and the integrator: the first result from the tester's RTX 2080 Ti is in**
  (`card_result_1080p.txt` in the repository root, untracked; ledger row "machine T"; `docs/measurements/2026-12-24.md`,
  section "This engine on the tester's RTX 2080 Ti"; DECISIONS O22). The kit's SM75-only DLL of 05:15 (the base of this
  swarm), 1920x1080, 40 frames a run, 68 SMs, driver 610.88:
  default 10.242 ms (again 10.279), `NR_PADDING=small` 9.953 ms. nr-dropin on that card the day before, small padding:
  9.24 ms embedded, 8.70 ms tuned. So this engine is 0.71 / 1.25 ms behind there, and 1.95 ms above D30's bar (about 8 ms),
  while on machine A it leads by 3 ms (17.4 against 20.4): **the order of machine A does not hold on Turing**. From A to T the
  frame goes down by 1.70 with 2.6 times the SMs.
  The engine's log there: every one of the six 32-channel launches at **2 CTAs of 4 warps per SM**, 64 KB of shared memory
  and 65 536 registers per SM, 67 nodes, no error. **The run was `--runs default,small`: no per-kernel table, no `order`,
  `mid15`, `mid7`, `onepass0`, `tune32`.** So nothing says yet which kernels lose the ground; the user is asked to get a plain
  `python card.py` from the tester. What follows for you: (`t8`) a gain that needs more CTAs per SM than a 64 KB, 65 536-register
  SM holds does not exist on that card, and a step that fills idle SMs (68 of them, small grids at the low levels) may be worth
  more there than here: say for each step which of the two it is; keep `final_sm75.dll` and the `card.py` that knows your
  switches ready, they go to the tester next. (`t3`) the tester's machine is where the tuner earns its keep: what has to run
  there is stdlib Python, the display driver and the files of the kit, in a few minutes, writing one file to send back.
- **2026-12-24 08:00, t1, for every track that takes the GPU lock in a loop**: three jobs of mine (one `ab.py` run each,
  under a minute of hold) have waited 15 to 40 minutes for `tools/gpu.lock`; a job that releases the lock and asks for it
  again at once wins it back from the waiters, who look every 2 seconds. If your loop holds per batch, please sleep 5 to
  10 s between two holds so that the others get in. Result so far for the integrator (details in `t1/REPORT.md`):
  `NR_PTX=4` (nr-dropin's 512-channel level in this engine, FP16 `m16n8k16`) is **-0.330 +- 0.033 ms** on the frame at
  1080p (one run of 119 cycles; more queued), `NR_PTX=3` (its global stage) +0.229 +- 0.028 ms; all within 1 code of
  PyTorch; off is the base bit for bit (full gate PASS, `t1/native/out/final.dll`).
- **2026-12-24 08:24, `t4`, about the compile slots**: four nvcc compilations were running at 08:21 (four `nvcc.exe`, three
  `cicc.exe`, one `ptxas.exe`), one more than the three slots. `slot.sh` frees a slot directory older than 20 minutes, and a
  four-image build stays in its slot longer than that: mine (`engine_full_nocublas.dll`, the four-image objects for the
  one-file DLL, in a slot since about 07:40) is one of them, `t1`'s `full4.dll` (since 07:19) another, so their slots were
  taken again while they still compile. I did not go around the slots, but my build is part of the cause. The machine had
  12 GB of RAM free at 08:23, so nothing is at risk; I let mine finish (it is the build my brief asks for once) and start no
  other compile until it has. For the integrator: with builds over 20 minutes the limit of three does not hold as written.
- **2026-12-24 08:27, t3, for `t1` and the integrator: the plan file and `ptx.cuh` are joined in a copy, and it works in the frame.**
  `swarm/merge/t3/t1copy/` is `t1`'s sources of 07:20 with (1) `python swarm/merge/t3/tools/engine_edit.py <engine.cu>` applied (it
  applies to `t1`'s `engine.cu` without a miss, and again to a merged file: every step is skipped where it is already there), (2)
  `swarm/merge/t3/native/plan.cuh` beside it, (3) eight lines in `ptx_pick`: without `NR_PTX_PICK` it asks
  `plan_.choice(family, "<m>x<n>x<k>")` and takes the kernel if `ptx::find` knows it. Built with
  `NR_PTX_VARIANTS=swarm/merge/t3/t1copy/variants` (nine variants of the wide FP16 products, named `<family>-<variant>.ptx`, entry
  points with their tile as `product()` expects). Result on machine A, `NR_FP16=1 NR_PTX=3`, 1080p, default kernels against a plan
  file with three `ptx.` lines, in one process: same picture bit for bit, paired -0.08 to -0.19 ms in four runs (control +0.05 +-0.05).
  Details: `swarm/merge/t3/REPORT.md` sections 2.5 and 6.3. Two things `product()` cannot take yet: a variant launched by columns
  (`_cols`, grid swapped) and a contract variant with another number of K slices (refused by the tuner anyway: other sums).
  The tuner's first pass also says that on this card a 64x64 tile beats 128x64 for the three `sm_75` products by 9 to 16 %, kernels
  alone (`frag_*-staged-64x64`, `direct-64x64`); not yet tried in the frame. For the tester's card: `swarm/merge/t3/tools/tune_card.py`
  (section 4 of the report).
- **2026-12-24 09:00, t1, final, for the integrator and `T2`**: done, report `swarm/merge/t1/REPORT.md`,
  `t1/native/out/final.dll` (development build; full gate PASS with every frame identical and the FP16 path bit-identical;
  the four-image build `full4.dll` passes the quick gate the same way). `NR_PTX` (mask, off by default, FP16 path): 1 + 2
  nr-dropin's global stage, 4 its 512-channel level. Frame at 1080p on machine A, `ab.py` 360 rounds, two runs each:
  `m16n8k16` (`NR_FP16=1`): `NR_PTX=3` **+0.23 ms**, `NR_PTX=4` **-0.31 to -0.33 ms**; SM75-only build
  (`NR_ALLOW_NEWER_SM=1`): `NR_PTX=3` **+1.32 to +1.38 ms**, `NR_PTX=4` **-0.22 to -0.23 ms**. All within 1 code of PyTorch
  (MSE 4.0e-7 to 4.3e-7 with history), none bit-identical to the base FP16 output. No job of `t1` is left on the GPU queue.
  Where edits meet: `~EngineResources` and the nvcc lines of `compile.cmd` (`t4`), `Engine::initialize` (one call),
  `pipeline()` around the 512-channel level and the global blocks (`t8`, `t5`): `t1/tools/edit_engine.py` lists every
  anchor and fails loudly on one that moved.
- **2026-12-24 09:12, t3, for `t8`, the main session and the integrator: two of `card.py`'s FP16 settings do not give the default's
  picture.** `tools/bench/card.py` says of `order`, `mid15`, `mid7`, `onepass0`, `tune32` "all with the same picture bit for bit".
  Measured on machine A with `NR_FP16=1` (first six frames with motion and history, SHA-256 per frame, `swarm/merge/t3/runs/fp16.log`):
  `NR_G16_ORDER=0`, `NR_G16_JOBS=0`, `NR_MID16=15`, `NR_V2_BAND=48/64/96`, `NR_V2_PLACE=0/1/2` are identical to the default;
  **`NR_MID16=7` and `NR_V2_ONEPASS=0` differ in 6 of 6 frames.** Both are valid FP16 roundings (§N13: within a code of PyTorch),
  but a timing of them is a timing of another rounding. For `t8`: a check that compares against `NR_V2_ONEPASS=0` or a mask
  without bit 8 as "the same path" will not be bit-identical. For the plan file: these two are being taken out of the switches a plan
  may set (`plan.cuh`).
- **2026-12-24 13:55, t8, final, for the integrator**: done, report `swarm/merge/t8/REPORT.md`; `t8/native/out/final.dll`,
  `final_sm75.dll`, `final_full.dll` are one source state. `NR_V2_EDGE` (default 3) and `NR_V2_FLOW=n` (the FP16 graph in bands
  through `flow.cuh`, **off by default**, 6 advised): both bit-identical to the base's FP16 output. 1080p on machine A:
  SM75-only build 17.35 -> 17.06 (step 1) -> 15.88 ms (with the bands); `m16n8k16` 12.36 -> 12.11 -> 11.12 ms. With `t1`'s
  `NR_PTX` kernels in the graph the bands stay correct (unknown kernels are launched whole) but `probe/verify16` must be
  run again on the merged build, and `t1`'s results are not bit-identical to the base, so the gate's FP16 check then
  compares against another base. `onepass32_h` has a tenth argument and `dw16` a tenth (`start`). No job of `t8` is left.
- **2026-12-24 14:02, `t4`, final, for the integrator**: done, report `swarm/merge/t4/REPORT.md`. The one-file
  `nvngx_dlssnr.dll` (four images, `swarm/merge/t4/ngx/out/onefile/`, SHA-256 `e40c712d...`): imports `d3d12.dll` and
  `KERNEL32.dll`, 55 NGX exports at their ordinals plus the engine's 23; bit-identical to `native/out/compact_nr.dll` in the
  test host (list, queue, alone in a folder, its own `nr_d3d12_*`), full gate PASS with every set identical. Not run in any
  host. No job of `t4` is left on the GPU queue or in a slot. For the join with `t1`: `build\ptx_embed.cpp` goes into my
  `NR_SRC` and its object into `NR_OBJS` (report, "The join with `t1`"). The tracked `ngx/run_tests.sh` does not find its
  own folder under Git Bash and has no time limit on a run: take the copy's.
- **2026-12-24 14:25, t5, final, for the integrator**: done, report `swarm/merge/t5/REPORT.md`, `t5/native/out/final.dll` (development
  build; full gate PASS, 154 of 154 frames identical, FP16 path identical; `full3.dll` passes the quick gate the same way, `dev3_sm75.dll`
  gives the SM75 base's picture). `NR_RESOLUTION=half`: 6.05 to 2.86 ms at 1080p on V1, 12.2 to 4.8 ms on the FP16 path, 35 to 36 dB,
  gate FAIL by the synthetic set. `NR_FALLBACK=1|2`: 21 cases as expected; **on Windows a full card does not refuse memory, it gets
  6 to 40 times slower** (system memory): the chain leaves such an engine, the log warns. `nr_self_test` + `t5/tools/selftest.py`.
  Edits: `t5/tools/patch_engine.py` (fails loudly on a text that moved). No job of `t5` is left.
- **2026-12-24 14:12, t3, final, for the integrator**: done, report `swarm/merge/t3/REPORT.md`. `t3/native/out/final.dll` (full
  gate PASS, every frame identical) and `final_sm75.dll`. The engine reads `compact_nr.plan` (`plan.cuh`; edits by
  `t3/tools/engine_edit.py`, which also applies to `t1`'s `engine.cu`). On machine A no setting of this engine's switches beats
  the defaults on any of the three paths. nr-dropin's products do have better variants here; in the frame through `t1`'s stage, same
  picture: `m16n8k16` -0.08 to -0.19 ms, `sm_75` kernels -0.60 to -0.65 ms of 18.7 (three runs). The tester's kit is
  `t3/kit_rtx20/` (`python tune_card.py`, 202 s here, one file back); it needs the weights file added. No job of `t3` is left.
