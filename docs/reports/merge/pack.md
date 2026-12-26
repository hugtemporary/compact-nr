# Track `pack` (merge swarm 2, 2026-12-25): what the first swarm left open around the engine

Brief: `swarm/merge2/pack.BRIEF.md`; rules: `swarm/merge2/RULES.md`. Worktree `swarm/merge2/pack/`, branch `m2/pack`,
made from `merge-nr-dropin` at `06782a3`. Machine A (RTX 5060 Laptop, driver 621.47) for everything below.

## State

Updated at every step. Whoever resumes reads this section and `git log --oneline 06782a3..m2/pack`.

| Piece | State |
|---|---|
| 1. The NGX boundary reads `nr_path()` | **done, committed** (`5621df7`) |
| 2. `ngx\build.ps1 -OneFile -Sm75Only` | **done, committed** (`6fb1ab1`) |
| 3. The plan's build check; `NR_FLOW_DOWN`, `NR_FLOW_UP` run once | **done, committed** (`78947bb`) |
| 4. The tuner's missing families | **done, committed** (`64e7d63`); all seven families searched on machine A (section 4) |
| 5. The kit's tooling as a table | **done, committed** (`13b6256`) |

Nothing of this track is running. `native/out/final.dll` (development build) and `native/out/final_sm75.dll` are
builds of the sources of `78947bb` (nothing in `native/` changed since): full gate PASS with every frame identical,
`same.sh` bit-identical (section 3). `ngx/out/onefile/nvngx_dlssnr.dll` is the one-file development build of
`5621df7`'s layer (its engine objects are older than piece 3: no `nr_plan_build` export in that file; the tests of
sections 1 and 2 are the layer's), `ngx/out/onefile_sm75/nvngx_dlssnr.dll` the SM75-only one of the final sources,
`ngx/out/nvngx_dlssnr.dll` the two-file DLL.

For whoever takes this over: what is left is in "What remains"; nothing is half done. Left in `native/out/` and safe to
delete: `dev3.dll` with its `.lib`, `.exp` and log (a development build of before the last change to `plan.cuh`), the
logs and `gate_*.txt`, `same_*.txt`, `plan_compare.txt` (the outputs quoted in this report).

**Always pass `--wrap "sh tools/gpu.sh"` to the tuners (also to `--replay`), and run `ngx/run_tests.sh` only in its
fixed form: both of my slips outside the lock came from a tool that reaches the card by itself (NOTES.md, 10:22 and
11:33).**

## 1. The NGX boundary reads `nr_path()`

**Result.** The NGX layer now knows which rung of the engine's chain runs and says so, in its log and in three
parameters a host can read. Defaults are unchanged: `NR_FALLBACK` is off, the pass-through answers are those of
INTEGRATION §I19; with every switch absent the pictures are the engine's, bit for bit (test results below).

**What a host reads** (written into the parameter map it hands to `CreateFeature` and to every `EvaluateFeature`,
behind the call; `NR_NGX_REPORT=0`: nothing is written):

| Parameter (int) | Meaning |
|---|---|
| `CompactNR.Running` | 1: frames go through the network. 0: Output is the Color it was given |
| `CompactNR.Path` | what the network runs on: 1 FP8, 2 FP16, 0 nothing, -1 an engine that does not say (an engine DLL of before this change, in the two-file arrangement) |
| `CompactNR.HalfResolution` | 1: the network runs at half resolution (`NR_RESOLUTION=half`, or a rung of `NR_FALLBACK=2`) |

`Running` is 0 and `Path` is 0 in all four cases where no network runs: the engine or its weights are missing or its
creation failed (the layer's pass-through feature); a frame failed in the layer (the network stays off until the
feature is released); an exception came out of the engine; **the engine's own chain ended in a copy of the input**
(`NR_FALLBACK`, last rung, at creation or after three failed frames in a row). `DLSSNR.Available` is what it was (it is
answered before any feature exists).

**What changes when the engine answers with a copy** (only reachable with `NR_FALLBACK` on): the layer stops handing
frames to the engine and passes them through itself, as it does for its own failures. The picture is the same in queue
mode. In list mode it is the picture of the same frame instead of a copy that arrives one frame late, which is what
the engine's copy gave through this layer before. `NR_NGX_PASSTHROUGH=0` does not turn this into an error: the chain
was asked for, and a copy is its answer.

**Log** (`compact_nr_ngx.log`): `engine path: V1, FP8 E4M3 (m16n8k32)` behind creation, again whenever the text
changes, and `the engine runs no network (its chain ended in a copy): reported as not running; pictures are passed
through here from the next frame on`. The engine line gains `path entry present|absent`.

**How.** `nr_d3d12_path(void* bridge)` is a new export of the adapter (`native/vodka_bridge.cpp`, `.h`; bit 32 of
`nr_d3d12_features()`): `nr_path()` of the adapter's engine. The layer binds it like the other optional entries
(`EngineApi::engine_path`, by name in the two-file build, directly in the one-file build) and calls it behind the
engine's creation and behind every `nr_d3d12_enqueue`, on the thread that enqueued (the engine changes its path only
inside `nr_enqueue`). The cost per frame is one call that builds a short text and one comparison.

| File | Change |
|---|---|
| `native/vodka_bridge.h`, `.cpp` | `nr_d3d12_path`; `nr_d3d12_features()` gains bit 32 |
| `ngx/src/common.h`, `common.cpp` | `EngineApi::engine_path`, bound both ways; the engine's log line says whether it is there |
| `ngx/src/feature.h`, `feature.cpp` | `Feature::read_path()` (called in `make_engine` and `run_network_calls`), `Feature::report()`, members `rung`, `half`, `copying`; `evaluate_frame` passes through when `copying` |
| `ngx/src/exports.cpp` | `report()` behind `Feature::create` and behind `evaluate` |
| `ngx/src/ngx_abi.h` | the three parameter names |
| `ngx/test/test_host.cpp` | reads the three parameters behind creation and every evaluation; `--expect-path a[,b]`, `--expect-half`, `--expect-path-old`, `--expect-unsaid` |
| `ngx/run_tests.sh` | group `path` (16 runs; part of `one`, `final`, `all`); **the script now takes the main working tree's `tools/gpu.sh`, reference engine and sequences when it runs from a git worktree** (see "Found on the way") |

The one-file DLL now has 81 exports (the 55 NGX names, then the engine's 26), `compact_nr.dll` one more than before.

**Tests** (machine A, development build of the one-file DLL, `seq-004102`, 12 frames; `sh ngx/run_tests.sh 12 "" ""
path`; each run compares the pictures with the reference engine driven directly in the same process, which reads the
same switches and so takes the same path and fails at the same places):

| Run | Switches | Said behind creation | Said behind the last evaluation | Pictures |
|---|---|---|---|---|
| `path_best`, `path_best_list` | none | Running 1, Path 1 | the same | 12 of 12 identical to the engine (queue and list mode) |
| `path_fp16` | `NR_FP16=1` | Path 2 | Path 2 | 12 of 12 identical |
| `path_half` | `NR_RESOLUTION=half` | Path 1, HalfResolution 1 | the same | 12 of 12 identical |
| `path_no_report` | `NR_NGX_REPORT=0` | nothing written | nothing written | 12 of 12 identical |
| `path_chain` | `NR_FALLBACK=1` | Path 1 | Path 1 | 12 of 12 identical |
| `path_chain_fp16` | `NR_FALLBACK=1 NR_FAIL_AT=load:1` | Path 2 | Path 2 | 12 of 12 identical |
| `path_chain_half` | `NR_FALLBACK=2 NR_FAIL_AT=memory:1` | Path 1, HalfResolution 1 | the same | 12 of 12 identical |
| `path_chain_none_queue`, `_list` | `NR_FALLBACK=1 NR_FAIL_AT=load` | Running 0, Path 0 | the same | every Output is its Color (13 of 13 in list mode: the same frame, not one late) |
| `path_frame_queue` | `NR_FALLBACK=1 NR_FAIL_AT=frame:3` | Path 1 | Path 1 (one failed frame is a copy; the path stays) | 12 of 12 identical |
| `path_frames_queue` | `NR_FALLBACK=1 NR_FAIL_AT=frames:4` | Path 1 | Running 0, Path 0, first said behind evaluation 5 (the third failed frame) | 3 of 3 identical, then 9 of 9 Outputs are their Color |
| `path_frames_list` | the same, list mode | Path 1 | Running 0, Path 0, first said behind evaluation 6 | 3 of 3 identical; evaluations 4 and 5 show the engine's copy one frame late (not asserted), from 6 on Output is its Color |
| `path_fault_queue` | `NR_NGX_FAULT=frame-error@5` | Path 1 | Running 0, Path 0, behind evaluation 4 | 4 of 4 identical, then 8 of 8 passed through |
| `path_missing` | no weights | Running 0, Path 0 | the same | every Output is its Color |
| `path_two` | two-file DLL on `native/out/compact_nr.dll` (no `nr_d3d12_path`) | Running 1, Path -1 | the same | 12 of 12 identical |
| (by hand, one run) | two-file DLL on this track's `final.dll` (has `nr_d3d12_path`) | Running 1, Path 1 | the same | 12 of 12 identical |

All 16 PASS. Then every group on the same build (`sh ngx/run_tests.sh 60 "" "" all`, 55 runs: `two`, `one`, `alone`,
`missing`, `path`, `faults`): 53 PASS; the two others are `list_debug_layer` and `one_list_debug_layer`, whose pictures
are identical (12 of 12) and which report 8 and 9 stored debug-layer messages of the list-mode kind ("still referenced by
... GPU operations in-flight on another Command Queue"), as the builds of before do (INTEGRATION §I14, §I19: 11 there;
the count depends on the pace). Queue mode under the debug layer: 0 messages.

**Not done, limits.** Not run in a host or a game. The hosts do not read the parameters yet (LarpMoreBetter's F10
menu and the Vodka fork would show "FP8 / FP16 / off" from them: a host change, the user's). The forced failures are
`NR_FAIL_AT`'s, not real ones. Whether the chain is on in the drop-in DLL (§O23) and what the layer answers when the
network cannot run (§O25) are still the user's: this piece only makes the layer able to say which of the two happened.

## 2. `ngx\build.ps1 -OneFile -Sm75Only`

**Result.** The one-file DLL for an RTX 20 alone builds and is bit-identical to `compact_nr_sm75.dll` in the test host.
The option existed and had never been built; nothing in the link had to change. The one change: it writes
`ngx\out\onefile_sm75\nvngx_dlssnr.dll` (objects beside it) instead of replacing the four-image DLL in
`ngx\out\onefile\`.

- Build: `powershell -ExecutionPolicy Bypass -File ngx\build.ps1 -OneFile -Sm75Only` with `CUDA_PATH` set; 272 s here with two other
  compilations running (the SM75-only engine alone: 79 s). The DLL is 6.7 MB (the four-image one: 41.8 MB).
- Tests: `sh ngx/run_tests.sh 60 "" "" one75` (new group): the runs of `one` and `alone` and the reported path, with
  `NR_ALLOW_NEWER_SM=1` for every run (it lets the Turing image start on a newer card and does nothing on an RTX 20),
  against `native/out/compact_nr_sm75.dll` driven directly. **"SM75 on A": machine A runs the `sm_75` image's
  `m16n8k8` kernels; nothing here says anything about a Turing card.**

| Runs (machine A, 60 frames of `seq-004102` unless said) | Result |
|---|---|
| `one_list`, `one_queue` | 60 of 60 frames identical to `compact_nr_sm75.dll` driven directly; the DLL says Running 1, Path 2 |
| `one_queue_debug_layer`, `one_list_unpaced`, `one_hdr_smoke`, `one_model_queue` (20 frames, live parameters), `one_direct` (its own `nr_d3d12_*`, 20 frames) | PASS; identical where a reference is compared (12 of 12, 20 of 20) |
| `one_list_debug_layer` | pictures identical (12 of 12); "DIFFERENT" for the list-mode debug-layer messages, as every build (section 1) |
| `alone_queue`, `alone_list`, `alone_direct`, `alone_no_data_path`, `renamed_direct` (alone in a folder with the weights, `PATH` = the Windows folders; under the name `compact_nr.dll`) | PASS |
| `one75_path` (`--expect-path 2`) | PASS: Running 1, Path 2 behind creation and behind the last evaluation; 12 of 12 frames identical |

`ngx/run_tests.sh` also gained two switches for a card that many jobs wait for: `NR_TEST_BATCH` (runs to one hold of
the lock, default 4; these tests ran with 7) and `NR_TEST_LOCK` (another command that takes the same lock).

Not run for this build: the `missing` and `faults` groups (the layer's sources are the ones whose whole fault group
passed on the development build, section 1), and nothing on a card that needs the `sm_75` image.

## 3. The plan checks the engine's build; `NR_FLOW_DOWN` and `NR_FLOW_UP` run once

**Result.** A plan can name the engine build it was found with; an engine of another build does not use the file and
says so in its log. The two per-level band switches of the FP8 path, read by the engine since the first swarm and never
run, ran once each through a plan: same picture, and the graph changes, so they act. On the way a hole was closed: a
list written with the wrong separator was accepted by the plan reader and then silently not applied by the engine.

- **`build = <text>`** in `compact_nr.plan`, checked like `card`: when the text is not this engine's plan build
  (`nrplan::plan_build` in `native/plan.cuh`, today `2026-12-25`) the whole file is not used and the log's `switches:`
  line says `plan <file>: not used, made for another build of the engine (<its>; this one is <ours>)`. A plan without
  the line is used as before, so the plans of the first swarm's tools still work.
- **The rule that goes with it** (proposed for NATIVE §N17, "Rules for whoever changes the engine now"): whoever changes
  the meaning, the default or the range of a switch of `allowed` in `plan.cuh`, or the names of the kernel variants the
  build embeds, changes `plan_build`. It is a text on purpose, not the compile date: two builds of the same sources
  must accept each other's plans (the tester's kit is rebuilt without the plan becoming void).
- **`nr_plan_build()`**, a new export (`engine.cu` beside `nr_path`, `nr.h`): the tuner asks the DLL instead of knowing
  the text. `tools/tune_engine.py` reads it in its `info` process and writes the `build` line into the plan (an engine
  without the export: no line); `--replay` refuses a plan of another build the way it refuses one of another card;
  `tools/tune_card.py` keeps the line once when it joins the two plans.
- **The separators** (`in_range` in `plan.cuh`): `NR_FLOW_DOWN` and `NR_FLOW_UP` are now "exactly six integers
  separated by `,`" and `NR_FLOW_DUO` "one to three separated by `:`", which is how `engine.cu` reads them. Before, both
  kinds took either separator and any count: `NR_FLOW_DOWN=3:6:6:6:6:9` passed the plan's check and the engine then
  read one number, found that it was not six and used `NR_FLOW` without a word.

**Checked** (machine A, `final.dll`, 1920x1080, `tools/tune_engine.py --compare`, which loads the default engine and
the candidate in one process, compares the first six frames with history by SHA-256 and prints the candidate's log
line; the five plans are the candidate's `NR_PLAN`; the paired times are from one run of 3 s each with other tracks
compiling, so they say nothing but "no large effect"):

| Plan | Engine's log | Picture | Graph (default: 142 launches) |
|---|---|---|---|
| `build = 2026-12-25`, `NR_FLOW_DOWN=3,6,6,6,6,9` | `plan down.plan: NR_FLOW_DOWN=3,6,6,6,6,9` | same, 6 of 6 frames | 138 launches; paired -0.03 +-0.02 ms |
| `build = 2026-12-25`, `NR_FLOW_UP=9,6,4,6,6,3` | `plan up.plan: NR_FLOW_UP=9,6,4,6,6,3` | same | 135 launches; +0.03 +-0.02 ms |
| `build = 2026-12-24`, `NR_FLOW=3` | `not used, made for another build of the engine (2026-12-24; this one is 2026-12-25)` | same | 142 launches (the default's) |
| no `build` line, `NR_FLOW=3` | `plan nobuild.plan: NR_FLOW=3` | same | 94 launches, 3 bands |
| `NR_FLOW_DOWN=3:6:6:6:6:9`, `NR_FLOW_UP=9,6,4`, `NR_FLOW_DUO=2,100,0`, `NR_FLOW=4` | `NR_FLOW=4; refused: NR_FLOW_DOWN=3:6:6:6:6:9 (out of range), NR_FLOW_UP=9,6,4 (out of range), NR_FLOW_DUO=2,100,0 (out of range)` | same | 110 launches, 4 bands |

`NR_FLOW_DOWN` and `NR_FLOW_UP` were **run, not searched**: the two settings above are arbitrary ones that change the
graph. A search of them (`tune_engine.py` without `--no-levels`, second pass of the FP8 search) is 36 candidates and
was not made here; `NR_FLOW` itself found nothing on machine A in the first swarm (`t3.md` §6.1).

**Off is the base** (no plan file; `final.dll` and `final_sm75.dll` are the development and SM75-only builds of these
sources, pieces 1 and 3):

- Full gate, `final.dll` against `native/out/compact_nr.dll`: **PASS, every frame identical** (seq-004102 60 of 60,
  seq-003135 60 of 60, six 6, synth 10, six-720 6, six-1440 6, six-1366 6: `vs base FP8` 0.0e+00, max 0); FP16 path
  bit-identical to the base's on all 154 frames; second FP8 run bit-identical to the first.
- `sh tools/quality/same.sh native/out/compact_nr.dll <final.dll> 1920x1080 1280x720`: bit-identical, 10 of 10 frames
  at both sizes.
- `sh tools/quality/same.sh native/out/compact_nr_sm75.dll <final_sm75.dll> 1920x1080 1280x720 1366x768` ("SM75 on
  A"): bit-identical, 10 of 10 frames at the three sizes.

## 4. The tuner's missing families

**Result.** The candidate pack has the two families `t3.md` §8 named as missing, and `wide_project_f16` is searched.
On machine A, kernels alone (not a frame measurement): `wide_project_f16` keeps its default; the FP16 attention kernel is
5.3 % faster with 4 warps instead of 12 (0.018 ms a frame of eight launches), the E4M3 one 2.45 % faster without its
register limit (0.006 ms); every variant of the attention kernel writes the default's bytes. The four fused 32-channel FP8 blocks keep their
defaults: nr-dropin's register limit and its 8 bytes of bank padding are at the optimum here (without the padding a
block is 33 to 71 % slower, with a limit of 200 or 255 registers 7 to 24 % slower), and all 76 block variants write the
default's bytes.

**What was added.**

- `tools/ptx/gen/make.py` now writes five generator copies instead of three (defaults give today's text:
  `candidates.py --verify-defaults` says 139 of 139 kernels have the SHA-256 of `stats.json` when generated through
  the five copies):
  - `glob_wide.py`: `make_global_attn_wide(warps=12)`. The vendored kernel has 12 warps a block as a module
    constant. A warp holds 16 queries in registers and stages 8 keys and values, so the warp count is at once the
    query tile (16 x warps), the key tile (8 x warps) and the grid's first number. 4, 8, 12 and 16 are possible (the
    key tile is consumed in groups of 32). The sums per query stay in groups of 32 keys in the same order, so the
    output must be the same bytes; the tuner's identity check confirms it per variant.
  - `block_e4m3.py`: `make_block_c32_e4m3(row_pad=8)`: the bytes that move consecutive rows of the block's two shared
    tables to other banks (`V_ROW`, `E_ROW`). **The tile (32 x 16 pixels, 4 warps) is not an option**: it is the
    kernel's design (the pixel order inside a 16-pixel unit, the halo, the Toeplitz fragment all assume it), so
    "tile, warps" of the tester's note has no cheap variant here; what can vary without rewriting the kernel is the
    register limit and that padding.
- `tools/ptx/candidates.py`: families `global_attention_f16`, `global_attention_e4m3` (20 variants each: warps 4, 8, 12, 16 x
  register limit 80, none, 64, 96, 128; shape `540x32x32`, 8 launches a frame) and `block_c32_lift_avg_e4m3`,
  `block_c32_std_e4m3`, `block_c32_up_e4m3`, `block_c32_up_head_e4m3` (20 variants each: register limit as shipped,
  none, 128, 168, 200, 255 x padding 8, 0, 16, 24; shapes `1920x1152x32` and `960x576x32`; 1, 3, 1, 1 launches a
  frame, as nr-dropin's profile of this card counts them). Each default variant is checked to be the shipped text.
- Refused as before (DECISIONS §D35): anything that changes the sums or the weights' layout. None of the new
  variants does; the identity check on fixed operands is still what decides.

**The pack**: `native/build/packs/m2` (id `a28d375b47bd9984`, 7 families, 142 texts; build output, not tracked):
`python tools/ptx/candidates.py --families "global_attention|block_c32|wide_project_f16" --out native/build/packs/m2`
(needs `native/build/ptx/stats.json`: `python tools/ptx/build.py` first). ptxas refused no variant; one duplicate
by code (`global_attention_f16` `w16_r128` = `w16_rfree` on `sm_120`).

**The search** (machine A, `python swarm/merge2/pack/tools/ptx/tune_ptx.py --pack .../m2.zip --wrap "sh tools/gpu.sh"
--pause 5`, 25 s a batch, while four other tracks used the card and three compilations ran; the card was at 72 to
77 C and the tuner waited for it before most batches):

| Family, shape | Default, ms a frame | Candidates with the default's bytes | Best (second pass: the finalists again, 400 cycles) | Kept |
|---|---|---|---|---|
| `wide_project_f16` 540x1024x1024 (8 launches) | `bm96_bn128` 0.2744 | 21 of 21 | `bm96_bn128_rfree` -0.14 % (even cycles -0.15 %, odd -0.10 %): under the 1 % threshold | the default |
| `global_attention_f16` 540x1024x32 (8 launches) | `shipped` (12 warps, limit 80) 0.3443 | 18 of 18 timed (one duplicate by code left out) | **`w4_r128`: -5.3 % (even -5.2 %, odd -5.3 %), 0.3443 -> 0.3261 ms; paired saving 0.018 ms a frame.** `w4_r96` -5.2 %, `w4` -2.4 %. 8 warps: +14 to +30 %; 16 warps: +35 to +52 % | `w4_r128` |
| `global_attention_e4m3` 540x1024x32 (8 launches) | `shipped` 0.2319 | 19 of 19 | **`shipped_rfree` (no register limit): -2.45 % (even -2.42 %, odd -2.46 %), 0.2319 -> 0.2262 ms; 0.0057 ms a frame.** Every other variant is slower (4 warps: +17 to +27 %; 8 warps: +20 to +33 %; limit 128: +16 %) | `shipped_rfree` |
| `block_c32_lift_avg_e4m3` 1920x1152x32 (1 launch) | `shipped` (limit 168, padding 8) 0.9928 | 19 of 19 | `rfree-pad24` -0.2 %: nothing above the threshold. Without the padding +33 to +71 %; limit 200 or 255: +20 to +24 % | the default |
| `block_c32_std_e4m3` 960x576x32 (3 launches) | `shipped` 0.6611 | 19 of 19 | `pad24` -2.9 % in the median but +0.1 % in the even cycles and -4.1 % in the odd ones: not in both run orders, so not kept. Without the padding +44 to +66 %; limit 200 or 255: +12 to +15 % | the default |
| `block_c32_up_e4m3` 960x576x32 (1 launch) | `shipped` (no limit, padding 8) 0.2567 | 19 of 19 | `r168-pad24` +0.0 %: nothing faster. Without the padding +42 to +58 %; limit 128: +4 %; 200 or 255: +12 to +15 % | the default |
| `block_c32_up_head_e4m3` 1920x1152x32 (1 launch) | `shipped` (limit 168) 1.0293 | 19 of 19 | `rfree-pad16` -3.1 % in the first pass, -1.6 % in the second with the two run orders apart: not kept. Without the padding +36 to +53 %; limit 200 or 255: +7 to +11 % (first pass run twice: the first one was thrown away, the default drifted by 4 %) | the default |

The search wrote `native/out/ptx_tune_m2/ptx_tune_result.txt` (every candidate's numbers), `ptx_plan.json` and a
`ptx.plan` with the two attention choices; that plan carries the old family names and is a search output, not a file
to put beside a DLL.

(The search ran with the pack of before the families were renamed, where the two attention families were called
`glob_attn_*` with the shape `540x32x32`; `m3` holds the same 142 texts under the engine's names, id
`01a3ed179d3acc0e`.)

- **Every variant of the attention kernel with other warps writes the default's bytes** (4, 8, 16 warps, all register
  limits): the argument above (sums per query in groups of 32 keys, same order) holds on the card.
- The FP16 attention kernel is faster with a small block here (4 warps: 64 queries against 32 keys, 9 x 32 blocks
  instead of 3 x 32), the E4M3 one is not: there the shipped tile is best and only dropping the register limit helps.
  On a card with more SMs the order may differ; that is what the tuner is for.
- For the fused 32-channel blocks the search confirms nr-dropin's choices on this card and puts numbers on them: the
  padding that moves consecutive rows of the shared tables to other banks is worth a third to two thirds of the
  kernel's time, and more padding (16, 24) gains nothing that holds in both run orders.
- These are times of the kernel alone, captured into a graph, on a loaded and warm card. **Nothing of it is measured
  in a frame**, and by `rules.md` a gain that does not show in the frame is not a gain: 0.018 ms would be 0.15 % of an
  `NR_PTX=2` FP16 frame, under what `ab.py` resolves here.

**In the frame: what works today and what is three lines away.** Not run in a frame by this track.

- The engine already asks the plan for the attention kernel (`ptx_pick("global_attention_f16", 540, 1024, 32)` behind
  `NR_PTX` bit 2), which is why the families carry that name and shape: the tuner's line
  `ptx.global_attention_f16.540x1024x32=global_attention_f16-<variant>` is one the engine reads.
- But it launches that kernel with a fixed grid, `(m + 191) / 192` blocks (`engine.cu`, the global blocks behind
  `NR_PTX`), so a variant with other warps would run with the wrong grid. `tools/ptx/pack_variants.py` therefore
  writes, of the attention family, only the variants with the default's grid (other register limits) for embedding
  (`NR_PTX_VARIANTS`); a plan that names another one finds it "not in this build" and the default runs (the engine
  logs it). **The winner on machine A, `w4_r128`, is such a variant.**
- To let it run: an accessor in `ptx.cuh` (`unsigned threads(int handle) const { return
  kernels_.at(handle).source->threads; }`), the launch's grid as `(m + q - 1) / q` with `q = threads / 2` (16 queries a
  warp; 192 for the shipped text, so nothing changes without a plan), and the test in `pack_variants.py` relaxed as
  its comment says. Not made here: `ptx.cuh` and the launch sites of `engine.cu` are being edited by three tracks of
  this swarm. For the integrator, with an identity check (`tune_engine.py --compare <dll>@NR_PLAN=<file>` with
  `--base-env NR_FP16=1,NR_PTX=2`) and a paired frame time before anything is said about a gain.
- The fused 32-channel FP8 blocks and the E4M3 attention kernel of nr-dropin do not run in the engine today (track
  `p8` of this swarm brings nr-dropin's FP8 path in); their families are in the pack for when they do.
- Nothing here was run on a Turing card, and nothing could be: these families are `sm_80` and `sm_89` kernels.

## 5. The kit's tooling: the runs and the switches are tables

Nothing of the kit was rebuilt (`native/out/kit_rtx20.zip` is the integrator's to make from the joined engine).

- **`tools/bench/card.py`**: one table `RUNS`, a line per run: name, the engine's switches, when it runs (`always`:
  every DLL; `fp16`: the default list of a DLL named `*sm75*`; `ask`: only when named), what is read (`frame`: the
  frame's time; `log`: the engine is only made, the result is in its log), one line of text. The default lists, the
  check of `--runs`, `--list` and the table printed into `card_result.txt` all come from it; the docstring no longer
  repeats the runs. The lists are the ones of before, in the same order (checked: `--list` against the old `RUNS`,
  `FP16_RUNS` and `SHORT`). **A run can be typed as switches**, for a setting the file does not know:
  `--runs default,NR_PTX=24+NR_V2_FLOW=8`. The tester then needs no new kit for one more setting.
- **`tools/tune_engine.py`**: one table `SWITCHES` (name, path, values with the default first, the values of
  `--quick`, text); `V1`, `V2` and `QUICK` are made from it and are equal to the dictionaries of before (asserted when
  the table was written). A new tuning switch is one line there and its range in `allowed` of `native/plan.cuh`.
- **`tools/make_kit.sh`, `tools/kit_readme.txt`**: the README's table of runs is `card.py --list`, put in at the line
  `@CARD_RUNS@` when the kit is made; the prose around it stays in `kit_readme.txt`.
- **`tools/tune_card.py`**: the plan's `build` line (piece 3) is one of the notes it keeps once when it joins the two
  plans. The kernel tuner needs nothing for new families: it reads whatever the pack holds (piece 4).

**For the integrator, per track** (what to add when the tracks' switches are in; the text to use is in their reports):

| What a track adds | Where the line goes |
|---|---|
| a stage on nr-dropin's kernels, off by default, another rounding (`NR_PTX` bits 8 to 128, `NR_PTX8`) | `RUNS` in `card.py`, `when` = `fp16` for the FP16 bits, `ask` for `NR_PTX8` (an RTX 20 has no FP8 path); say "another rounding" in the text; never in `SWITCHES` (DECISIONS §D35: a plan cannot change the picture) |
| an FP16 switch of track `f16` whose every value gives the default's bytes | `SWITCHES` in `tune_engine.py` (path `fp16`) and `allowed` in `plan.cuh`, then change `plan_build`; a `RUNS` line for its off state if the default changed |
| a kernel family whose variants a plan may name | a family in `tools/ptx/candidates.py`; `ptx.cuh` asks `plan_.choice(family, shape)` |

## Found on the way

- **`ngx/run_tests.sh` from a git worktree took the worktree's own `tools/gpu.lock`**, not the shared one: it looks for
  "the repository" as the first folder above it that holds `tools/gpu.sh`, and a worktree is a full checkout. My first
  run of the `path` group (16 short test-host runs, 10:17 to 10:19) so ran outside the lock. Fixed: the script takes the
  main working tree (`git rev-parse --git-common-dir`) for the lock, the reference engine and the sequences. The same
  trap holds for every tool that derives the lock from its own path (`tools/quality/gate.py`, `tools/replay/replay.py`,
  `tools/bench/nodes.py`, `tools/quality/contract.py`) when it is run from a worktree's copy: said in `NOTES.md` at
  10:22. For the integrator: `tools/gpu.sh` could find the main tree the same way, which would close it for good.
- **A second slip, 25 seconds at 11:32**: a `tune_engine.py --replay` without `--wrap`, which I expected to stop at its
  build check, went on to its replay process on the card. Stopped by its process ids (`NOTES.md`, 11:33).
- **The lock starves `sh tools/gpu.sh` waiters when Python waiters are present**: `gpu.sh` polls every 2 s, the gate's
  `GpuLock` every second. One batch of my kernel search waited 40 minutes (10:45 to 11:26) while gates of other tracks
  went through; `t4` saw 22 minutes in the first swarm. A fair queue (a numbered ticket file) is a small change to
  `gpu.sh` and `GpuLock`; not made here, the lock is not this track's.
- **The plan reader accepted lists the engine does not read** (section 3): fixed.
- `tools/tune_engine.py --compare` cannot pass a switch whose value holds a comma (`NR_FLOW_DOWN=3,6,...`): the comma
  separates switches. Such a setting goes through a plan file (`@NR_PLAN=<file>`), which is what section 3 did.
- `ngx/run_tests.sh`'s debug-layer runs in list mode report "DIFFERENT" for the known list-mode messages while their
  pictures are identical; the summary reads as a failure to whoever does not know. Not changed (the wording is `t4`'s
  and INTEGRATION §I14 explains it).

## What remains

- **In a host or a game: nothing of this track ran there.** The one-file DLL (four images, or SM75-only) in the Vodka
  package and in the patched LarpMoreBetter needs the user (`t4.md`, "Steps for the hosts"). The hosts do not read
  `CompactNR.Running` / `Path` / `HalfResolution` yet.
- **The four-image one-file DLL was not rebuilt** from these sources (the integrator's `final` battery does it on the
  joined engine: `sh ngx/run_tests.sh 60 "" "" final`, which now holds the `path` group).
- **On a Turing card: nothing.** The SM75-only one-file DLL is "SM75 on A".
- §O23, §O25 (the user's): with this piece the facts a decision needs can be shown in a host. Advice, to weigh, not
  applied: `NR_FALLBACK=1` in the one-file DLL becomes reasonable once a host shows `Path`, because a fall to FP16
  (twice the frame time on machine A) or to a copy is then visible instead of silent.
- The engine launches nr-dropin's attention kernel with a fixed grid: a variant with other warps cannot run in the
  frame until that launch reads the block size (section 4). Estimate, not measured in the frame: 0.02 ms of an
  `NR_PTX=2` frame on machine A.
- `NR_FLOW_DOWN` / `NR_FLOW_UP` were run, not searched (section 3).
- The lock's fairness and `tools/gpu.sh` in a worktree (above).

## Ledger rows, ready to paste

None for the frame: this track changed no kernel and no default; the frame times are the base's (full gate and
`same.sh` say the pictures are, bit for bit; no interleaved timing was made, and none is claimed). The kernel-level
numbers of section 4 are timings of kernels alone on a loaded card and are not ledger rows by the ledger's own rule
("a gain in a stand-alone program that does not show in the frame is not a gain").

## Text proposed for `docs/`

**INTEGRATION §I19**, after the boundary table:

> **What a host can read back** (written behind `CreateFeature` and every `EvaluateFeature` into the host's parameter
> map; `NR_NGX_REPORT=0`: nothing): `CompactNR.Running` (1: frames go through the network; 0: Output is the Color it
> was given), `CompactNR.Path` (1 FP8, 2 FP16, 0 nothing, -1 an engine DLL of before 2026-12-25, which does not say),
> `CompactNR.HalfResolution`. The layer reads the engine's path (`nr_d3d12_path`, bit 32 of `nr_d3d12_features()`)
> behind the engine's creation and behind every frame. When the engine's own chain (`NR_FALLBACK`) ends in a copy, the
> layer says "not running" and passes the pictures through itself (the same frame, also in list mode). 81 exports in
> the one-file DLL. Tests: group `path` of `ngx/run_tests.sh` (16 runs with `NR_FAIL_AT`). Not read by a host yet.
>
> **`-OneFile -Sm75Only`** builds `ngx\out\onefile_sm75\nvngx_dlssnr.dll` (6.7 MB), the one file for an RTX 20
> alone; bit-identical to `compact_nr_sm75.dll` in the test host on machine A (`sh ngx/run_tests.sh 60 "" "" one75`).

Replace "(`-Sm75Only` exists and was never built)" in the build line accordingly, and "80 exports" by 81.

**NATIVE §N17**, the plan paragraph, add:

> A plan may hold `build = <text>`: an engine whose plan build (`nrplan::plan_build`; `nr_plan_build()`) is another one
> does not use the file. `NR_FLOW_DOWN` / `NR_FLOW_UP` take exactly six numbers separated by `,`, `NR_FLOW_DUO` one to
> three separated by `:`.

and to "Rules for whoever changes the engine now":

> Whoever changes the meaning, the default or the range of a switch of `allowed` in `plan.cuh`, or the names of the
> kernel variants the build embeds, changes `plan_build` in `plan.cuh`.

**DECISIONS §O23**: replace "Not done: the NGX layer does not read `nr_path()`" by "The NGX layer reads `nr_path()`
and tells the host (INTEGRATION §I19); the hosts do not show it yet." **§O25** is unchanged.

**`AGENTS.md`**: nothing to add (it is an entry point); §4's row for `tools/` may name `card.py --list`.
