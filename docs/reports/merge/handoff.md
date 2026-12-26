# Merge with nr-dropin: handoff (first session and swarm of 2026-12-24, merge swarm 2 of 2026-12-25)

**The merge is on `main` since 2026-12-25 and ran in the game that day. What is left is in `docs/TODO.md`; this file is kept as the
merge's account. Its section 6, item 1, is still how to read the tester's files. The scratch folders it names (`swarm/merge/`,
`swarm/merge2/`) and the branches `m2/*` are gone.**

**Updated after the swarm of the same day was joined** (`integ.md` beside this file; NATIVE §N17; DECISIONS §D33 to §D37,
§O23 to §O26). **Updated again after merge swarm 2 (2026-12-25; `integ2.md`; NATIVE §N18; DECISIONS §D38 to §D40, §O27)**:
sections 2, 4 and 6 say where things stand now; sections 1, 3 and 5 are as written after the first session.

For whoever continues: an agent or an engineer who was not in that session. It says what the user wants, what is
done, what the measurements say, what is left and how to split it. The decisions are in `docs/DECISIONS.md` §D28 to
§D32; the numbers in `docs/measurements/2026-12-24.md`; the engine changes in `docs/NATIVE.md` §N16; what nr-dropin
is in `docs/REFERENCES.md` §R6 and `vendor/nr-dropin/README.md`. `AGENTS.md` R1 to R9 bind you.

## 1. What the user wants

In the user's words, translated: one project that has the kernels made here and those of the other build
(nr-dropin), **all in our architecture, CUDA, not Vulkan**; nr-dropin's autotuner on top (the tester's notes on what
to tune are `autotune.txt` and `autotune_fp8.txt` in the repository root, untracked); in the end **one DLL to drop
into builds easily**. Tests in game go through the Vodka build; the patched LarpMoreBetter stays. No game file, no
weights, no model author's material in git.

Later statements of the same day, which bind as much:

- nr-dropin's sources may be tracked: "put what is needed, as clean as possible" (done: `vendor/nr-dropin/`).
- FP8 weights: the choice was left to the integrator (§D29: calibrated rounding stays the default, the FP8-trained
  weights are a supported second file).
- **The bar for the FP16 path**: the tester with the RTX 2080 Ti reached about 8 ms with nr-dropin and its autotuner
  (8.70 ms on record, small padding); "he has to get that back with our build" (§D30). **First result of ours on that
  card, 2026-12-24: 10.24 ms, 9.95 ms with small padding** (§O22; the frame only, the per-kernel run was not made).
- **The FP16 path is improved with what was done for FP8 during the merge** (§D32; the user first said "after", then
  changed their mind the same day). It is track `T8` below.
- Half resolution and small padding: as options. The 16-channel network (§O20): later, if it is relevant.
- Commit each finished step; push only with the user's agreement (CONVENTIONS §C3; since 2026-12-25, before that both only when asked). The swarm is committed and pushed on `merge-nr-dropin` (`5b7f2bc`, 2026-12-25); `main` does not have it. Ask before deleting anything of the user's: on 2026-12-24 the user
  chose what went and kept the checkpoints in `weights/`, `compact-nr-build-bundle.zip`, `swarm/`, and the rest.

## 2. What is done

| Step of §D28 | State | Where |
|---|---|---|
| 0. Both engines on the same card | done | ledger and note of 2026-12-24 |
| 1. Import | done | `vendor/nr-dropin/` (35 files, MIT), `tools/vendor_nr_dropin.py` (`apply`, `check`) |
| nr-dropin's kernels under the CUDA driver | done | `tools/ptx/build.py` (139 kernels into `native/build/ptx/`), `tools/ptx/check.py`, `tools/ptx/cuda.py`, `tools/ptx/manifest.py` |
| 2. A PTX module loader in the engine | **done** (swarm, `t1`) | `native/ptx.cuh`, `tools/ptx/build.py --embed`, `NR_PTX` (off by default) |
| 3. Its weight packs | converter done; fragment-order copies and 256-byte boundaries for the stages that run | `tools/dropin_pack.py`; `ptx::frag_order` |
| 4. Its paths as plans of this engine | **done for both FP16 paths, off by default** (swarm 2, `p16`, `p32`): `NR_PTX=255` runs every block on its kernels; two stages of its FP8 path (`p8`) | `NR_PTX` 1 to 128, `NR_PTX8` 1, 2; NATIVE §N18, §D38, §D39 |
| 5. The faster family per stage and per card | measured on machine A: ours at every stage, in the frame (nr-dropin's kernels lead alone at 512 and 256 channels, but run outside the bands). **A Turing card has not answered** | `integ2.md`; the kit's `ptx*` and `*flow0` runs |
| 6. The autotuner | **done as a plan file and two tuners** (swarm, `t3`; build check, attention and 32-channel FP8 families, launch geometry: swarm 2, `pack`, `f16`); never run on a Turing card | `native/plan.cuh`, `tools/tune_engine.py`, `tools/ptx/tune_ptx.py`, `candidates.py`, `tools/tune_card.py` |
| 7. Small padding, half resolution, the fallback chain, a self-test | **done**, the first three off by default (swarm, `t5`) | `NR_PADDING=small` (§N16); `NR_RESOLUTION=half`, `NR_FALLBACK`, `nr_self_test`, `tools/selftest.py` (§N17) |
| 8. Drop-in DLL | **done in a test host** (swarm, `t4`; tells the host what runs, and an SM75-only file: swarm 2, `pack`); not run in a game | `ngx\build.ps1 -OneFile`, INTEGRATION §I19 |
| The FP16 path with the FP8 path's techniques (§D32) | **steps 1 and 3 done and on by default** (swarm, `t8`): −1.0 to −1.1 ms (`m16n8k16`), −1.4 to −1.5 ms (SM75-only DLL), machine A, same picture | `NR_V2_EDGE`, `NR_V2_FLOW`, §N17 |
| FP8-trained weights | run with no switch | a `.qcal` without tensors carries the term counts |
| Tester kit for an RTX 20 | first kit run on the tester's card (frame only: 10.24 ms); **the kit of 2026-12-25 replaces the second one; not sent** | `native/out/kit_rtx20.zip` (untracked), `tools/make_kit.sh`, DECISIONS §O22 |

Step 9 is not started; of step 4 the FP8 path below 512 channels is left.

Unpacked for reading and for its own tools, untracked: `third_party/nr-dropin/nr-dropin-DEV/` (the developer package
of 2026-12-23 with its weights). Its self-test: `sh tools/gpu.sh powershell -NoProfile -ExecutionPolicy Bypass -File
third_party/nr-dropin/nr-dropin-DEV/start.ps1 test`. Its per-kernel profile: the commands at the end of the
measurement note. Its packages are in `<WORK>\nr-dropin-2026-12-23\` (`HOST` is not unpacked).

## 3. What the measurements say

All on machine A (RTX 5060 Laptop, 26 SMs), 1080p, one session, unless said otherwise.

- **This engine is faster than nr-dropin on all three paths here**: 6.1 / 12.1 / 17.4 ms against 8.3 / 13.6 / 20.4 ms
  (FP8 / FP16 `m16n8k16` / FP16 `m16n8k8`, preprocess and postprocess included). nr-dropin's published 3.5 and 5.8 ms
  are an RTX 5070's.
- Per level, this engine leads everywhere in FP8. In FP16 nr-dropin leads at 512 channels (0.08 to 0.15 ms) and in
  the preprocess and postprocess (0.3 ms: it writes 16 bytes a pixel where our `features_h` writes 32, and our
  `compose4` is a kernel of its own). A faster arithmetic in `features_h` gains nothing (tried).
- nr-dropin's PTX text loads with `cuModuleLoadDataEx` and runs with `cuLaunchKernel`: right results, and the two
  large products cost the same as through Vulkan (0.0965 against 0.0963 ms, 0.0562 against 0.0523 ms a launch).
- nr-dropin's tile sizes were chosen on 48 SMs; several of its global products launch 96 blocks at 1080p. This card
  has 26. That is where its autotuner's launch geometry would pay (the tester's `autotune_fp8.txt`).
- **Nothing is measured on a Turing card.** On machine A our `m16n8k8` path is 15 % faster than nr-dropin's; that
  proves nothing about an RTX 20.
- `NR_PADDING=small`: −0.31 ms (V1), −0.49 ms (both FP16 images), MSE ×1.03 to ×1.06.
- FP8-trained weights on our FP8 path: same speed; less extra grain and error flicker; 1.5 to 1.9 codes brighter than
  FP16 in the two game sequences (QUANTIZATION §Q9).

So on this card, porting nr-dropin's FP8 kernels stage by stage can win little. What the merge brings first: the
Turing side, the autotuner, the options, the drop-in packaging. The user still wants both families of kernels
available in the engine, chosen per stage and per card by measurement (§D28).

## 4. What is left, as tracks

`T1` is the critical path: `T2` and the in-engine half of `T3` wait for it. `T3` (its kernel-level half), `T4`,
`T5` and `T8` are independent of it; `T5` and `T8` both touch the feature and compose kernels and have to agree on
who does what first. `T6` and `T7` are small and need the user.

| Key | Subject (step of §D28) | Owns | Done when |
|---|---|---|---|
| `T1 loader` | PTX modules in the engine (2, rest of 3) | a new `native/ptx.cuh`; the embedding in `tools/ptx/build.py` and `compile.cmd`; weight copies in read order | one kernel of nr-dropin runs a stage of the frame in the engine, behind a switch, with the right picture and a node time beside ours |
| `T2 plans` | nr-dropin's paths as plans of this engine (4, 5) | the port of its dispatch | its `ptx_v2_k8` path, or the levels where it wins, selectable per stage; gate and ledger |
| `T3 tuner` | the autotuner (6) | `tools/ptx/` (a tuner beside `check.py`), later the engine's plan file | a plan per card found by measurement, replayed, bit-identical or gated |
| `T4 dropin` | one `nvngx_dlssnr.dll` (8) | `ngx/`, the build scripts | engine and NGX exports in one DLL, nothing else beside it but the weights; runs in `ngx/test/test_host.exe` and in the Vodka package |
| `T5 options` | half resolution, fallback chain, self-test (7) | feature and compose kernels, engine creation | each behind a switch, off by default; gate numbers |
| `T6 host` | the Vodka HOST package of 23 December | `local/vodka.ps1`, INTEGRATION §I17 | the user starts the game from it with our DLLs |
| `T7 turing` | the tester's `card_result.txt` | ledger, defaults of the `sm_75` image | rows in the ledger; our time against nr-dropin's on that card; what to change if it is above 8 ms |
| `T8 fp16` | the FP8 path's techniques on the FP16 path (§D32) | `onepass32_f16.cuh`, `mid16.cuh`, `global16.cuh`, their entries in `flow.cuh` | each step faster on the whole frame here, the FP16 output unchanged or within its tolerance, then confirmed on the tester's card |

**State of the tracks after the swarm** (`T1`, `T3`, `T4`, `T5`, `T8` ran at once; an integrator joined them; the
"done when" of the table above is the measure):

- `T1`: met. 20 of nr-dropin's 139 kernels run two stages of the FP16 path behind `NR_PTX`. What it leaves is `T2`.
- `T3`: met on machine A (no plan wins here, so none ships); the plan and the kernel choices act in the frame. Open: the
  tester's card; families not in the pack yet (attention kernels, the 32-channel blocks); template arguments of this
  engine's own kernels need a switch each before they can be searched.
- `T4`: met in the test host. Open: the Vodka package and the patched LarpMoreBetter (`T6`), `-OneFile -Sm75Only`, the
  images other than `sm_120` on a card that runs them, the user's decisions §O25 and §O26.
- `T5`: met. Open: the chain behind the NGX boundary (`nr_path()` is not read there), the user's decisions §O23 and
  §O24, anything in a game.
- `T8`: steps 1 and 3 met on machine A, **not confirmed on the tester's card**; step 2 dropped by its bound; step 4 (the
  window kernels of 64 to 512 channels, the global stage: 43 of the 66 kernels are still a chain) not started.
- `T2`: now on what `T1` left. The loader, the formats at the boundaries of two stages and the way to add a kernel are in
  `t1.md` ("For T2"). Next level: 256 channels (this engine 1.25 ms there on `m16n8k16`, nr-dropin 1.33 ms in its own
  profile). **Decide its depth with the tester's next file**: `ptx4` and `ptx7` are in the kit.
- `T6`, `T7`: waiting for the user (the HOST package; the tester's files).

**After merge swarm 2 (2026-12-25)**: `T2` is met for the FP16 paths; `T4`'s SM75-only file and the chain behind the NGX boundary are
built (the hosts do not show them yet); `T8`'s step 4 was tried (`f16.md`): other launch geometries gain nothing on machine A
and are switches for a card with many SMs. Open: `T3`'s families for the row kernels and the 32-channel `m16n8k8` kernels, PTX
kernels in the bands (§O27), the FP8 path below 512 channels (little to win here), `T6`, `T7`.

Notes per track (as written before the swarm).

**T1.** First settle, with a ten-line test, how a driver-API launch enters the engine's captured graph
(`cuLaunchKernel` on the capturing stream, or `cuGraphAddKernelNode` with the `CUfunction`); the frame is one
`cudaGraphLaunch`. On a card newer than Turing nr-dropin strips `.maxnreg` from its `sm_75` kernels before loading
(`uncapped()` in `tools/ptx/build.py` does the same). The generated PTX is build output: the build needs Python, and
`native/build/ptx/` is not tracked. A PTX kernel is `OTHER` to `flow.cuh`: correct, not banded. Suggested first
stage: the three large products of the global blocks (`gemm_wide_*`), whose layouts are plain row-major and already
checked in `tools/ptx/check.py`, on the FP16 path; then the 512-channel level, where nr-dropin leads.

**T2.** The dispatch is in `third_party/nr-dropin/nr-dropin-DEV/dll/src/nr_vulkan_fp16.cpp` (`v1_launch` and the
`v1_*` functions, the `KERNEL_SET` tables; the autotuner's version of that file is in `autotuner.zip`, `overlay/`).
The hard part is the format of what passes between kernels (features and hidden layers stored as E4M3, a 16-byte
preprocess pixel, weights in read order), not the kernels: write the table of formats per boundary first. Its
preprocess and postprocess are GLSL. **Decide the depth of this track with the Turing result**: if our path is at
least as fast on the RTX 2080 Ti, port levels where nr-dropin wins instead of the whole path.

**T3.** The vendored `autotune_sm75.py` drives nr-dropin's Vulkan test host: its method carries over (candidates from
generator options, deduplicated by assembled code, both run orders, a thermal guard, a pixel-identical check, a plan
per shape), its host does not. A kernel-level tuner can start today on `tools/ptx/cuda.py`, with the real shapes of
the frame (the `by_shape` keys of nr-dropin's profile, listed in the measurement note). The FP8 knobs the tester
asks for (`ldg2` with a cache operator, the residual reload) are changes to vendored generators: list them in
`vendor/nr-dropin/README.md`. For this engine's own kernels the knobs are template arguments and `NR_*` switches;
`NR_V2_BENCH` already times the six 32-channel launches per configuration, and `card.py` runs it.

**T4.** Today `ngx/out/nvngx_dlssnr.dll` loads `compact_nr.dll`. The CUDA runtime is linked statically already and
cuBLAS is imported on first use; whether cuBLAS can leave the link depends on dropping the fallback paths. nr-dropin's
rule to copy: never crash the host, end in a plain copy of the input.

**T5.** Half resolution in nr-dropin: the preprocess hands the network the mean of 2×2 pixels of the colour and of the
warped history; the postprocess enlarges the colour change and the blend weight and applies them to the full-size
picture (`dll/kernels/preprocess_v1.comp`, `postprocess_v1.comp`, `docs/reports/half_resolution_dec23.md` in its
package): about twice as fast, 35 dB.

**T6.** The package of 22 December in `<WORK>\dllss nr\nr-dropin-HOST\` is the one the user plays from; its
`run\cache` (12.7 GB of shader cache) is to be moved, not copied, and `run\data` holds the saves. Ask the user before
touching `run\`.

**T7.** The user will bring the file. Add the tester's card to the ledger as a machine of its own. Compare with
nr-dropin's 9.24 ms (embedded kernels) and 8.70 ms (tuned), both with small padding. The file also times
`NR_G16_ORDER=0`, `NR_MID16=15` and `7`, `NR_V2_ONEPASS=0`, every node, and the 32-channel launches with the weights
in three places.

**T8.** In order of what is known today (machine A; estimates unless a number is cited as measured):
1. The 16-byte feature pixel and the compose inside the last block. Measured gap to nr-dropin's preprocess and
   postprocess: 0.3 ms. `features_h` is bound by its 32-byte output, not its arithmetic (NATIVE §N16); the first
   block's lift (`onepass32_h`, MODE 3) has to read the smaller pixel. The FP8 path's `features16` and `last32_e4`
   are the models.
2. Two half-resolution blocks in one kernel, as `duo32_e4`: the four half-resolution nodes take 1.27 ms (`m16n8k16`)
   and 1.98 ms (`m16n8k8`) of the frame; on the FP8 path the pairing took 30 % off them.
3. The bands of `flow.cuh` for the V2 graph (NATIVE §N15 lists it as not tried). Today's frame equals the sum of its
   nodes on this path (17.4 ms both), so measure the gap before building it.
4. Whatever the Turing card's node table shows.

The path is bound by the tensor cores (`m16n8k8` does a quarter of the work of an E4M3 instruction): expect percents.
The acceptance of the FP16 output is its distance to PyTorch (max 1 code, MSE 5e-7 with history,
`tools/replay/replay.py`); the gate's FP16 check asks for bit-identity with the base, which a reordered sum breaks
without being wrong: say which of the two a step meets. A gain measured with the `sm_75` image on machine A says
little about a Turing card: each step goes to the tester with the kit (`tools/bench/card.py`).

**A swarm makes sense for `T1`, `T3`, `T4`, `T5` and `T8` at once**, with an integrator, then `T2` on what `T1` leaves. The
rules of round 4 hold as they are (`docs/reports/round4/rules.md`: a copy of the engine per track, every change behind
a switch whose off state is the base bit for bit, the GPU lock, the report's form). One card: the lock decides the
pace of anything that measures.

## 5. What cost time in the first session

- A folder-size scan (`du`, or anything that walks `native/out` or the shader cache) takes many minutes and disturbs
  every timing meanwhile. Sizes: `Scripting.FileSystemObject`'s `GetFolder(path).Size` from PowerShell, never while
  timing.
- The first run of a new DLL waits about a minute for the driver's compile, and an idle laptop card starts at a low
  clock: warm up before timing (`card.py` does). The machine was 0.7 ms slower on V1 in the afternoon than in the
  morning: only the paired lines of one `ab.py` run compare.
- `.gitattributes` says `* -text`. `engine.cu` is Latin-1 with CRLF, the docs are LF: edit with byte-preserving
  replacements and check `git diff --stat` after writing a file from Python on Windows.
- After a change to an author's file (`engine.cu`, `compile.cmd`, `build.ps1`, …):
  `python tools/engine_patch.py make native/sm75_mixed_int8_phase2.zip`, then `check`.
- Builds: SM75-only about 1 to 3.5 min, four images 9 to 20 min. Do not edit sources while one runs.
- nr-dropin's `build_ptx.ps1` cannot run in this tree (its gates read the Vulkan engine's source);
  `tools/ptx/manifest.py` reads it as the list of kernels. ptxas 13.5 spills a few bytes more than nr-dropin's limits
  (set with 12.9) on five kernels: reported, not refused.
- `ab.py` leaves `native/out/_ab*.dll` behind when it is killed.
- The gate judges a candidate with other weights through `--candidate-weights` (the FP16 check is then left out).

## 6. First things to do

1. **The tester's card (`T7`).** The kit is ready: `native/out/kit_rtx20.zip` (the user sends it). When `card_result.txt`,
   `tune_result.txt` and `card_tuned.txt` come back: a ledger row per run under machine T, then read them in this order.
   `default` against the first kit's 10.24 ms and nr-dropin's 9.24 / 8.70 ms (§D30's bar); `ptx255` against `default` (nr-dropin's
   whole path against ours in one engine), and `p255flow0`, `p60flow0` against `flow0` (the kernels alone); the single bits
   (`ptx4` to `ptx128`) say which stage goes on there (§D33, §D38) and whether §O27 is worth building; `cut2` to `cut4`,
   `att11`, `att12`, `tiles8`, `tiles12` (§D40) and `flow0`, `flow3`, `flow10` decide launch geometry and bands: a plan line, or
   a default by SM count. Nothing in the docs may say a step gains on Turing before that.
2. **The user's decisions**: §O23 (the chain in the drop-in DLL; the layer now tells the host what runs), §O24 (half
   resolution as a setting), §O25, §O26, and the older §O20 (the 16-channel network).
3. **In a host (`T6`)**: the one-file DLL in the Vodka package, then the patched LarpMoreBetter (INTEGRATION §I19 has what
   to expect; `t4.md` the steps). Ask before touching the package's `run\`. The hosts' copies still hold the engines of
   before both swarms. A host could show `CompactNR.Running` and `CompactNR.Path`.
4. **Before a combination of `NR_PTX` bits is recommended to anybody**: `tools/verify16` with it (it found a race that no
   picture showed, NATIVE §N18), then the replay.

Scratch folders, untracked: `swarm/merge/` (first swarm; `t5/examples/` has the stills the user has to look at) and
`swarm/merge2/` (git worktrees of the branches `m2/<key>`, with their logs in `native/out/`; `git worktree remove` once
the branches are merged). A job that was cut off leaves `tools/gpu.lock` (a folder) behind: a waiter removes it after 15
minutes, or remove it by hand when no job is running.
