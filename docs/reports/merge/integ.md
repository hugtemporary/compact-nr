# Merge swarm: the integrator's report (2026-12-24)

Five tracks worked on copies of the engine (`rules.md`, `notes.md`; their reports are `t1.md`, `t3.md`, `t4.md`, `t5.md`,
`t8.md`, as written, with their paths under `swarm/merge/`, which is not tracked). This is what was joined, in which
order, what each gain is worth in the joined frame, the defaults chosen and why, and what was left out. Machine A (RTX 5060
Laptop GPU, 26 SMs, driver 621.47), `model_dwconv.fp16` with its `.qcal` and `.gcal`, 1920x1080 unless said. "k16": the
four-image DLL with `NR_FP16=1` (`m16n8k16`). "SM75 on A": the SM75-only DLL with `NR_ALLOW_NEWER_SM=1` (`m16n8k8`).
**Nothing here was measured on a Turing card.**

## Result

| Path | Engine of before | Joined engine, default switches | Paired (three runs of `ab.py 40`) | Picture |
|---|---|---|---|---|
| V1, FP8 | 6.200, 6.212, 6.135 ms | 6.215, 6.195, 6.158 ms | -0.010 +-0.018, -0.032 +-0.028, +0.020 +-0.017: **unchanged** | identical (full gate, 154 of 154 frames) |
| FP16 `m16n8k16` (k16) | 12.185, 12.118, 12.127 ms | **11.104, 11.150, 11.184 ms** | **-1.100 +-0.036, -1.101 +-0.043, -1.032 +-0.066** (a hotter set: -0.980, -0.956, -0.977) | bit-identical to the FP16 output of before |
| FP16 `m16n8k8` (SM75 on A) | 17.438, 17.365, 17.384 ms | **15.963, 15.939, 15.923 ms** | **-1.498 +-0.048, -1.427 +-0.022, -1.450 +-0.047** | bit-identical at six sizes |

The engines of before are `native/out/compact_nr_before_swarm.dll` and `compact_nr_sm75_before_swarm.dll`. The whole FP16
gain is track `t8`'s: the 16-byte feature pixel and the compose inside the last block (`NR_V2_EDGE`, default 3), and the FP16
frame's graph in bands of rows (`NR_V2_FLOW`, default 6 since this join). Every other track's work is behind a switch that is
off, or outside the frame.

What else the engine has now, all off by default or outside the frame's path:

- `NR_PTX` (mask): stages of the FP16 path on nr-dropin's own kernels, embedded as PTX text (`t1`).
- `compact_nr.plan`, read at creation, and two tuners that write it (`t3`).
- `NR_RESOLUTION=half`, `NR_FALLBACK=1|2`, the exports `nr_self_test` and `nr_path` (`t5`).
- One `nvngx_dlssnr.dll` with the engine inside, no cuBLAS, a boundary that never hands a fault to the host (`t4`).

## The join

One track at a time into a copy of the base, a development build and an SM75-only build after each (134 s and 59 s alone
on the machine), then, with every new switch off: the quick gate against the engine of before (every frame identical, FP16
path bit-identical) and ten contract frames of the SM75-only build against the SM75-only DLL of before at 1080p. All five
steps passed both.

| Step | How | Where two tracks met |
|---|---|---|
| `t1` | its `tools/edit_engine.py` on the base; `ptx.cuh`; its `tools/ptx/build.py` | none: the result is `t1`'s sources byte for byte, so its own full gate stands and no build was made for this step alone |
| `t8` | `engine.cu` by a three-way merge (`git merge-file`, which keeps CRLF and Latin-1 bytes), no conflict; its four headers | `t1`'s launches in `pipeline()`: both sides' lines kept by the merge |
| `t5` | three-way merge, three conflicts in `pipeline()` (the first line; the feature kernels' `if` chain; `composed`), both sides kept by hand | **half resolution and `t8`'s formats**: `if (half_) edge16_ = 0;` in `initialize`, so that at half resolution `first` and `last` are the launches of before, with the 32-byte feature pixel and `head_`. `fail_here("module")` moved in front of `ptx_setup`. Checked: `NR_RESOLUTION=half` gives `t5`'s own build's picture bit for bit on V1 (1080p, 720p) and on FP16, and the same with the bands on |
| `t3` | three-way merge, one conflict in `initialize` (both kept); its `engine_edit.py --check` then finds every edit in place; `plan.cuh` | **the plan and `t1`'s loader**: `Engine::ptx_pick` asks `plan_.choice(family, "<M>x<N>x<K>")` when `NR_PTX_PICK` is not set (the lines of `t3`'s copy of `t1`'s engine) |
| `t4` | three-way merge, no conflict; `build.ps1` and `ngx/` are `t4`'s | **`compile.cmd`**: `t4`'s file with `t1`'s Python step in front (skipped with `NR_RELINK`), `build\ptx_embed.cpp` in both `NR_SRC` lines and its object in both `NR_OBJS` lines, `-lcuda` in `NR_LIBS` |
| defaults | `flow16_bands_ = 6`; `NR_V2_FLOW` (0 to 16) and `NR_V2_EDGE` (0 to 3) are read through the plan and are in `plan.cuh`'s list; `tools/tune_engine.py` searches them | `t3`'s plan and `t8`'s switches |

The suggested order was kept. Each track's own claim was measured again on the final state rather than after its own step
(below): the builds were quick enough that the bit-identity checks ran per step, and the frame times were taken once
everything was in, with each track's switch as the ablation.

**`flow.cuh` and the log.** V1 at 1080p: "62 kernels, 17 of them in up to 6 bands of rows: 142 launches", unchanged. FP16
at 1080p: "66 kernels, 23 of them in up to 6 bands of rows: 171 launches" (67 graph nodes in a chain before). `t8`'s FP16
kernels are registered (`features_h16`, `onepass32_h`, `window_pair16`, `dw16`, `compose4`); `t1`'s PTX kernels and `t5`'s
`half_features` and `half_compose` are unknown to `flow.cuh` and run whole, by decision: an unknown kernel waits for
everything in front of it.

## Checks of the final state

| Check | Result |
|---|---|
| Full gate, four-image `compact_nr.dll` against the engine of before | **PASS**; all seven sets identical (60 + 60 + 6 + 10 + 6 + 6 + 6), FP16 path (bands on) bit-identical 154 of 154, second FP8 run identical |
| Full gate, development build; full gate, one-file `nvngx_dlssnr.dll` through its `nr_*` exports | PASS, the same three lines, both |
| SM75-only DLL against the SM75-only DLL of before, ten contract frames a size | bit-identical at 1920x1080, 1280x720, 1366x768, 2560x1440, 640x360, 200x120; with small padding at 1080p and 1440p; with `NR_V2_EDGE` 0, 1, 2 |
| Race check of the banded FP16 graph (`tools/verify16`) | no conflict in any plan, both builds, at 1080p, 720p, 1366x768, 1440p, small padding; **and with `NR_PTX` 3, 4, 7** (the checker's floor of known kernels lowered from 20 to 12 for those). At half resolution the checker prints nothing: not verified that way (the picture with and without bands is the same on ten frames) |
| FP16 against PyTorch (`tools/replay/replay.py`, 24 frames with history, `--seed-history own`) | seq-004102: 4.16e-7, seq-003135: 4.81e-7, max 1 code. `NR_PTX=4`: 4.14e-7 and 4.78e-7; `NR_PTX=7`: 4.01e-7 and 4.75e-7; max 1 code (seq-003135 is new for `NR_PTX`) |
| `NR_PTX` 4 and 7 with the bands | `t1`'s pictures bit for bit (k16 at 1080p and 720p; SM75 on A at 1080p) |
| `t5`'s `chain_test.py` | ALL AS EXPECTED, including the three cases on a really full card |
| `t5`'s `selftest.py` | OK; both hashes as recorded (`ca7e5cc8d60991a6`, `ba536021f731decc`): the bands did not change the FP16 hash |
| A plan with `NR_V2_FLOW=3`, `NR_V2_EDGE=1`, `NR_PADDING=small`, `NR_V2_ONEPASS=0` | the first two taken, the others refused by name; same picture |
| NGX battery `final` on the one-file DLL | 22 of 23 PASS; `one_list_debug_layer` DIFFERENT as in `t4`'s runs and in round 3 (11 debug-layer messages of the list-mode kind, pictures 12 of 12 identical) |
| Two-file NGX DLL from the same sources, against the new engine | list and queue mode 60 of 60 identical; 24 messages in its list-mode debug run |
| One-file DLL, link tables | imports `d3d12.dll`, `KERNEL32.dll`; 80 exports: the 55 NGX names at ordinals 1 to 55, the engine's 25 behind (`nr_path`, `nr_self_test` are the two new ones) |
| The installed tree builds | a development build from `native/` passed the quick gate; `engine_patch.py make` then `check`: "native/ equals archive + patch"; `vendor_nr_dropin.py check`: nothing changed |

## What each track's gain is worth in the joined frame

Three runs of `ab.py 40` each, the default of the joined DLL first in every run; card 68 to 77 C in these (they ran back to
back).

| Switch | k16 (default 11.2 to 11.5 ms) | SM75 on A (default 15.92 to 15.95 ms) | The track's own number |
|---|---|---|---|
| `NR_V2_FLOW=0` (bands off; step 1 alone against the engine of before) | -0.118, -0.138, -0.126 | -0.194, -0.172, -0.104 | `t8`: -0.19 to -0.30 and -0.27 to -0.29 |
| the bands (the rest of the table's first row) | about -0.82 to -0.86 | about -1.26 to -1.35 | `t8`: -0.96 to -1.05 and -1.17 to -1.19 |
| `NR_V2_EDGE=0` with the bands on | +0.022 +-0.034, +0.068 +-0.095, +0.006 +-0.113: not resolved | +0.199, +0.120, +0.180 slower | |
| `NR_PTX=4` (nr-dropin's 512-channel level) | -0.060 +-0.076, -0.141 +-0.079, -0.228 +-0.123 | -0.154 +-0.067, -0.120 +-0.043, -0.068 +-0.037 | `t1`: -0.31 to -0.33 and -0.22 to -0.23, without the bands |
| `NR_PADDING=small` | -0.247, -0.296, -0.223 | -0.453, -0.477, -0.475 | §N16: -0.49 both |
| `NR_RESOLUTION=half` | 4.73 to 4.77 ms (-6.4 to -6.5) | 6.62 to 6.67 ms (-9.3) | `t5`: 4.8 to 5.0 and 6.8 ms |

- **`t8`'s two steps survive the join**: -1.0 to -1.1 ms on k16 with a cool card (its report: -1.2 to -1.35 on a
  development build that morning), -1.43 to -1.50 ms on SM75 on A (its report: -1.45).
- **`t1`'s 512-channel level is worth less beside the bands**: a level on nr-dropin's kernels leaves the bands (its kernels
  run whole), so part of what it gains by its kernels it loses in overlap. -0.07 to -0.15 ms on SM75 on A, between -0.06 and
  -0.23 on k16 with error bars of half the effect.
- V1 with the options: small padding 5.98 to 6.00 ms (-0.07 to -0.13 against the engine of before; in a run with small
  padding on both engines the two are level, +0.029, -0.009, -0.006); half resolution 2.85 to 2.90 ms (-3.22 to -3.27).
- Node tables (`tools/bench/nodes.py 3`, each node alone): k16 sums of minima 11.134 -> 11.030 ms, SM75 on A 16.573 ->
  16.258 ms; only the feature kernel, `first` and `last` differ (0.299 -> 0.196, 1.035 -> 1.085, 0.960 + 0.202 -> 1.021 on
  k16). The bands do not change a node alone: they take what the frame cost above the nodes' sum (1.0 ms on k16 before).

## Defaults, and why

| Switch | Default | Why |
|---|---|---|
| `NR_V2_EDGE` | 3 (on) | `t8`'s default. Bit-identical; faster in its own runs and in the SM75 ablation above; keeps 2 CTAs per Turing SM (its table, from `ptxas -v`) |
| `NR_V2_FLOW` | **6 (on), decided here** | Bit-identical on every check above; `verify16` finds no conflict at four sizes, also with `NR_PTX`; -0.8 to -1.3 ms on the two FP16 builds of machine A; it needs no more CTAs per SM and no more shared memory of any kernel (it fills SMs a launch leaves idle), so the rule "a change that lowers the CTAs per Turing SM waits for the tester's card" does not hold it back; 14 MB more card memory at 1080p. **Not measured on Turing**: the kit's `flow0` run is the comparison, `flow3` and `flow10` the other counts, and `NR_V2_FLOW=0` or a plan line turns it off without a build |
| `NR_PTX` | 0 (off) | Its pictures are within the FP16 tolerance of PyTorch but not the bytes of the default, so the gate's FP16 check cannot pass it (DECISIONS §D23's rule); on machine A its global stage loses and its 512-channel level gains 0.07 to 0.23 ms beside the bands. The kit times `ptx4` and `ptx7` on the tester's card |
| a plan file | none ships | `t3` found no setting of this engine's switches that beats the defaults on machine A, on any of the three paths; the kit's run found none either with `NR_V2_FLOW` and `NR_V2_EDGE` in the search |
| `NR_RESOLUTION`, `NR_PADDING` | off | they change the picture (§D23); half resolution fails the gate on the synthetic set |
| `NR_FALLBACK` | off | for the user to decide (§O23) |
| NGX layer: pass-through when the engine cannot be made or a frame fails | on, as `t4` built it (`NR_NGX_PASSTHROUGH=0`: the refusal of before) | for the user to decide (§O25) |
| Two-file NGX DLL | still built and installed beside the one file | for the user to decide (§O26) |

## The tester's kit

`sh tools/make_kit.sh` writes `native/out/kit_rtx20/` and `kit_rtx20.zip` (6.05 MB; the first kit is kept as
`kit_rtx20_first.zip`). It holds the SM75-only DLL of the joined sources **with the 128 launchable variants of the RTX 20
candidate pack embedded** (`tools/ptx/pack_variants.py`; six variants that `ptx.cuh`'s `product()` cannot launch are left
out), `card.py`, `tune_card.py` with `tune_engine.py`, `tune_ptx.py`, `cudrv.py` and `pack.zip`, `selftest.py`,
`dropin_pack.py`, a README and nr-dropin's two notices (its kernels are inside the DLL).

- `card.py` times each step one by one (`flow0`, `flow3`, `flow10`, `rows48`, `rows120`, `edge0`, `edge1`, `edge2`, `ptx4`,
  `ptx7`, `half`, beside the runs of the first kit) and never reads a plan file, except in two new runs, `tuned` and
  `ptx7tuned`. Its text no longer says that `mid7` and `onepass0` give the default's picture (`t3`'s finding).
- Because the variants are inside the DLL, the plan the tuner writes on the card acts at once: `card.py --runs
  default,tuned,ptx7,ptx7tuned` after `tune_card.py` times it in the frame, in the same round trip.
- Run end to end on machine A: every run of `card.py` ended; `tune_card.py` wrote a plan with no engine switch and four
  kernel choices; with it `NR_PTX=7` goes from +1.18 to +1.22 ms above the default to +0.39 to +0.43 ms (three runs of
  `ab.py 40`), same picture as without the plan. On this card nr-dropin's stages still lose; on the tester's card nothing
  is known.

It is the user's to send. No document may say a step gains on Turing until `card_result.txt` is back.

## Left out, and not verified

- **Not built**: `ngx\build.ps1 -OneFile -Sm75Only`. **Not run**: the `sm_75`, `sm_80` and `sm_89` images of the four-image
  DLLs (this card runs `sm_120`); the paths the one file loses without cuBLAS; anything in a host or a game; the
  licence resource `t4` proposes for the one-file DLL (the two notices are inside every DLL as `nr_ptx_notices`, and beside
  the DLL in the kit).
- **Not joined**: `NR_FALLBACK` is not read by the NGX layer (`nr_path()` is exported and nobody calls it yet); `t3`'s
  `full.dll` and `t1`'s `--embed` of a per-image subset; the FP8 row variants of `t3`'s pack have no stage in the engine.
- `tools/tune_engine.py --replay` and the gate with a winning engine plan: still never exercised on a real result (none
  exists).
- `NR_FLOW_DOWN` / `NR_FLOW_UP` (per-level bands of V1): read by the engine, never run.
- `verify16` at half resolution; the bands with `NR_MID16` below 31 or the attention model (unknown kernels run whole).
- The timings above are machine A's. The laptop's card went from 45 to 77 C during them; the paired lines of one run are
  what compares.
- Ledger: the tracks' rows were copied from their reports; their headline numbers (the paired frame times of `t1`, `t8`,
  `t5`, `t3` and `t4`'s gate) were checked against the tracks' output files, the others are as the reports state them.

## For the user to decide

1. `NR_FALLBACK` on in the drop-in DLL? (§O23; `t5` advises yes once the NGX boundary reads `nr_path()`, no in the
   development hosts; its FP16 rung takes twice the FP8 frame.)
2. Half resolution as a setting of the hosts? (§O24; stills in `swarm/merge/t5/examples/`, local.)
3. The NGX layer: after one failed frame the network stays off until the feature is released; `CreateFeature` answers
   success with a pass-through feature when the engine cannot be made (§O25).
4. Is the two-file arrangement retired? (§O26; `local/vodka.ps1 -Engine` swaps a `compact_nr.dll` the one file does not load.)
5. Sending the kit (§O22).

## Reproduce

```sh
# builds (CUDA_PATH set)
powershell -ExecutionPolicy Bypass -File native\build.ps1                    # four images; -Sm75Only for the Turing DLL
powershell -ExecutionPolicy Bypass -File ngx\build.ps1 -OneFile               # the one-file nvngx_dlssnr.dll
# checks
.venv/Scripts/python.exe tools/quality/gate.py native/out/compact_nr.dll --base native/out/compact_nr_before_swarm.dll
sh tools/quality/same.sh native/out/compact_nr_sm75_before_swarm.dll native/out/compact_nr_sm75.dll 1920x1080 1280x720
sh tools/verify16/build.sh && NR_LOG=0 NR_FP16=1 sh tools/gpu.sh tools/verify16/verify16.exe native/out/compact_nr.dll 1920 1080
sh ngx/run_tests.sh 60 "" "" final
sh tools/gpu.sh .venv/Scripts/python.exe tools/chain_test.py native/out/compact_nr.dll
# frame, before against after
sh tools/gpu.sh .venv/Scripts/python.exe tools/bench/ab.py 40 native/out/compact_nr_before_swarm.dll@NR_FP16=1 \
    native/out/compact_nr.dll@NR_FP16=1 native/out/compact_nr.dll@NR_FP16=1,NR_V2_FLOW=0
sh tools/make_kit.sh                                                           # the tester's kit
```
