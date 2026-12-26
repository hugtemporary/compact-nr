# Round 5, track verify: independent checks

## State

Done, 2026-12-26 14:20: every track has reported and its last commit is looked at. **No blocker is open.** The merged engine on `r5/integ`
was not checked here.

## For the integrator

- **Both race checkers on the merged `flow.cuh`**: `v1`'s `trim()`, `hmid`'s bands in tokens, `narrow`'s and `h32`'s kernels were each checked alone, never together.
  Take the last checker commit of this branch with `selftune` (its `flow.cuh` calls `nrpace::step()`). The name lists in `tools/verify16/bands.h` and `flow.h` need
  the kernels of all tracks: `narrow16_e4`, `last16_e4`, `enc16_e4`, `narrow16_h`, `enc16_h`, `warp_h` ("warp_hEPK" in `flow.h`), `window_duo16a`, `window_duo16b`; `verify16` should call `strangers()` as `verify8` does.
- **`tune-var`'s limits name instantiations that no longer run after `hmid` and `h32`** (`window_pair16` has a tenth argument, `onepass32_h` other EDGE values): search again on the merged DLL.
- `hmid`'s two windows a CTA are on by default for RTX 30 as well, where nothing was measured.
- `tune-core`'s plans were found on the round's base: the V1 one repeated here, the `m16n8k16` one not.
- `narrow` and `h32` with a file are another network: `narrow`'s gate says WORSE on two sets. The user decides.

## 1. The V1 race checker

`tools/verify8/`: `verify8.cpp`, `build.sh`, `mutants.sh`; it shares `flow.h` and `bands.h` with `tools/verify16/` (`bands.h`
got a guard so that a checker can bring the `flow.cuh` it checks).

| Check | Result |
|---|---|
| `base.dll`, 1920x1080, 1280x720, 2560x1440 | no conflict in any of 66 plans each; default plan 142, 140, 142 launches |
| Eight mistakes put into copies of `flow.cuh` on purpose (`mutants.sh`, 1080p, 125 s in all) | all eight reported, 71 to 1853 conflicts |

Against round 4's `verify.cpp`: the kernels of today (no 16-channel ones, `Merge32` without its fourth member, whose offset the old
model read past the argument's end); a kernel in bands that has no model is an error; a kernel without a band is an error.
Since the first commit: the narrow kernels of track `narrow` (its access model, read against `enc16.cuh` and the fetch loops of the
others); a field that one launch reads and writes is a conflict; `strangers()` (`tools/verify16/bands.h`) fails the run when a kernel
outside the global stage is planned whole. Without that a new kernel missing in the checker's lists of names passed unseen: it happened
to `h32` and `narrow` tonight. Not looked at: the counters inside `level_e4`.
Whoever adds a kernel to `flow.cuh` adds its accesses to `verify8.cpp` in the same commit.

## 2. Commits checked

| Commit | Claim | Verdict |
|---|---|---|
| tune-core `f960948` | plan in memory; bit-identical to the base | **Confirmed.** `same.sh` FP8 at 1080p, 720p, 1440p: identical, 10 frames each. Eleven plan texts of my own: each engine took what its text said (CRLF, `sms`, `driver`, `card`, a section for another size, out of range, not a switch, 5000 empty lines); a wrong `NrCreate::size` is refused |
| meas `08e3222`, `33ab150` | the lock in two classes, compatible with the old clients | **Confirmed by reading and in a sandbox repository of my own**: 15 dummy jobs, old and new clients mixed, no timing beside anything else, two checks shared. Not repeated: killed holders, the memory rule on the card |
| h32 `09e3de6` | 16-channel ends on FP16, off without a file | **Its race check was void** (the four new kernels were missing in the checker's name lists, planned whole: "19 known"). With them listed: no conflict, `m16n8k16` at 1080p, 720p, 1440p, `m16n8k8` build at 1080p and 720p, 23 known, 171 launches at 1080p; without the file no conflict at 1080p (k16). Frame with `final16.narrow`, three runs, order turned in run 2: **k16 -1.49, -1.41, -1.37 ms back to back, -1.17, -1.21, -1.19 at 120 a second (10.85 to 9.67); SM75 on A -2.07, -2.08, -2.07 and -2.03, -2.03, -2.05 (15.75 to 13.71): confirmed**. Without the file the base's bytes: k16 1080p and 720p, k8 1080p, V1 1080p |
| narrow `2358bfc` | V1 port, off without a file | No conflict with the file at 1080p, 720p, 1440p and without it at 1080p; without a file `same.sh` identical at 1080p, 720p, 1440p, 1366x768 (FP8) and 1080p (FP16). Frame, three runs, 40 rounds, order turned in run 2: without the file 0.00 (back to back -0.02 to +0.02, at 120 a second -0.007 to +0.007); **with it -0.753, -0.745, -0.733 ms back to back and -0.728, -0.705, -0.713 at 120 a second: confirmed** (75 W, 1.85 to 1.98 GHz, 6.07 to 5.35 ms paced) |
| meas `3d5ea07`, `62fa4e3` | memory of the checks; `gpu.sh` ends a hold after 480 s | Read, in use by me since; the limit itself not triggered by me. Its paced and back-to-back levels agree with my runs (V1 6.06 to 6.08 paced, 6.56 to 6.72 back to back) |
| tune-core `d81ff9f` | the tuner as a race with a publication rule | Read: identity before timing, candidates against the incumbent in one process, both orders, the verdict on data of its own. Not run by me on the card |
| hmid `a09279c` | nr-dropin's 512 and 256-channel kernels in the bands, off (`NR_PTX=12`) | No conflict: masks 0, 4, 8, 12 with k16 (1080p, 720p; 12 also 1440p) and k8 (1080p). Default: the base's bytes on k16 (1080p, 720p), k8, V1 and V1 with `NR_LEVEL=0` (1080p). `NR_PTX=12` in bands = launched whole: k16 at 1080p, 720p, 1440p, 1366x768, k8 at 1080p, 720p. Frame against the default, three runs, order turned: **k16 -0.21, -0.20, -0.18 ms at 120 a second, -0.09, -0.13, -0.08 (+-0.05) back to back; SM75 on A -0.32, -0.31, -0.30 and -0.24, -0.24, -0.20.** Its prototype said -0.23 and -0.33: confirmed, paced; about half of it on k16 under the power cap |
| narrow `14c990e` | the narrow encoder in one kernel: -0.034, -0.039 ms paced | `n4.dll`, 60 rounds, three runs, order turned: -0.076, -0.064, -0.069 ms at 120 a second, -0.024, -0.034, -0.031 back to back. The gain is there, twice the claim when paced. `head_bias.py` read, not run |
| tune-var `c8c2e41` | `NR_VARIANTS`, a diagnostic; nothing without it | Read: one `getenv` and a return when unset, before the graph is planned. `bench` runs kernels that work in place again on their own output: times only, no picture may be taken from that engine. Bytes: with the track's final DLL |
| v1 `19b5b52` | report and a stand-alone bench | Read. The two gains it names are not committed yet |
| narrow `1ac4d28` (code `14c990e`, `final.dll` = `n4.dll`) | gate PASS without a file; WORSE on two sets with `narrow_r5_96` | **Both reproduced**: without the file PASS, every frame, FP16 and second run identical; with it the same four rules broken with the same numbers (synth 1.71e-4 against 1.33e-4, worst frame 6.38e-4, bright bins -1.37 and, on seq-003135, +0.54), the six real sets at 0.43 to 0.77 of the base's MSE. `n4_full.dll` without a file = `base_full.dll` (1080p, 720p) |
| scout `8d8a2bc`, `94f35e5` | probes and report, nothing in the engine | Read: rates in SM clocks, bounds marked as bounds. Not repeated |
| h32 `c2825c2` | FP16 launches fixed at compile time (**on by default**), narrow encoder in one kernel, `NR_V2_WIDE` | `n6.dll`: no conflict (narrow: k16 three sizes, k8 two; default and `NR_V2_WIDE` 1, 2 on both builds at 1080p). Default = the base's bytes: k16 1080p, 720p, 1440p, 1366x768, k8 1080p, 720p, V1 1080p; `NR_V2_WIDE` 1 and 2 the same bytes (k16 two sizes, k8 1080p). Frame k16, 80 rounds, order turned: **default -0.096, -0.061, -0.083 ms at 120 a second, -0.078, -0.086, -0.067 back to back: confirmed; narrow -1.50, -1.45, -1.49 and -1.57, -1.63, -1.49: confirmed**. The narrow picture is not that of `09e3de6`: SiLU evaluated in another order; against the narrow PyTorch (exact weights, 12 frames with history, k16): max 1 code, seq-004102 MSE 4.2e-7. SM75 on A narrow -2.21, -2.20, -2.22 paced; default within the noise, one run refused for heat |
| hmid `91347ea` | `NR_PTX_FOLD`: expand * down (on with `NR_PTX` on k8) | `fold.dll`: no conflict for masks 4, 8, 12, both builds, 1080p and 720p. Default the base's bytes (k16 two sizes, k8, V1); `NR_PTX_FOLD=0` = the bytes of before; bands = launched whole (k8 three sizes, k16 two). Frame of `NR_PTX=12` against the default, order turned: **SM75 on A -0.42, -0.39, -0.39 ms at 120 a second, -0.35, -0.37, -0.39 back to back; k16 (`fold.dll` folds there too: it was built before the commit turned that off, shown by its bytes) -0.21, -0.24, -0.17 and -0.15, -0.17, -0.13: confirmed.** PyTorch comparison not repeated |
| v1 `62e3e51` | rows below the picture not launched, first band ends at 20 % (**on by default**), -0.063 ms in one run | `fin2.dll`: `verify8` no conflict at seven sizes (640x360 to 3440x1440, 1080x1920), `verify16` with its `flow.cuh` at three. The base's bytes: V1 at eight sizes and with `NR_LEVEL=0,NR_DWB=0,NR_DUO=0`, FP16 (k16) at five; full gate PASS, all frames, FP16 and second run identical. Frame, 100 rounds, order turned: **-0.055, -0.047, -0.064 ms at 120 a second, -0.040, -0.043, -0.035 back to back: confirmed, a little less than the one run said** (run 3 with 6 % of samples in software thermal throttling, does not count). FP16: no gain seen, all three runs refused for heat |
| hmid `e1f2731` | the products' bands end at whole CTAs | `tile.dll`, `tile75.dll`: no conflict, masks 4, 8, 12, k16 at three sizes, k8 at two. Default the base's bytes (k16 three sizes, k8, V1). `NR_PTX=12`: k16 = the base's `NR_PTX=12` at three sizes, k8 = the fold launched whole at four; with the fold on k16 = `fold.dll` at two. Frame of `NR_PTX=12` against the default, order turned: **SM75 on A -0.52, -0.52, -0.52 ms at 120 a second, -0.44, -0.49, -0.47 back to back: confirmed (its probe said -0.52)**; k16 -0.25, -0.25, -0.25 and -0.16, -0.23, -0.20, but all three refused (42 to 60 % of the samples in thermal throttling), so not a number yet; its probe said -0.31 to -0.40 |
| hmid `e1f2731`, repeat | k16, 25 rounds a run, card cooled 5 s | `NR_PTX=12`: -0.13, -0.26, -0.18 ms at 120 a second (+-0.03 to 0.05), -0.12, -0.23, -0.15 back to back: a gain, about 0.2 ms; the probe's -0.31 to -0.40 is not reached |
| h32 `b9c010a` | the staged SiLU, `NR_V2_WIDE` a mask | `n8.dll`: default the base's bytes (k16 three sizes, k8, V1), `NR_V2_WIDE=3` too (k16 two sizes, k8); narrow = `n6`'s bytes (k16 four sizes, k8), bands = chain at five sizes, with the 64-unit file at two |
| tune-core `7617e93`, `36cb366` | paced races; a found setting is pruned | Read. The verdict still rests on data that selected nothing |
| proxy `7bf5350` | a stand-in for a Turing SM, a diagnostic | Read: occupancy limits only, says so itself. Not run |

From 12:15 on (the usage limit stopped everyone at 04:55):

| Commit | Claim | Verdict |
|---|---|---|
| v1 `56bdb19` (`final.dll` = `fin2.dll`, byte for byte) | -0.055, -0.067, -0.059 ms paced | Three valid runs, 60 rounds: -0.054, -0.055, -0.014 ms at 120 a second (the frames of run 3 were 0.2 ms longer than those of run 1), -0.030, -0.047, -0.016 back to back. With 04:11: **about -0.05 ms, confirmed**. FP16 with the same change (k16): -0.028, -0.062, -0.009 paced (+-0.012 to 0.048): not resolved, not slower |
| h32 `b9c010a`, frame | the staged SiLU -0.044 ms in one run | `n8` against `n6`, narrow, k16: -0.058, -0.063, -0.038 paced (at 04:50: -0.019, -0.062, -0.058); back to back in the noise: **confirmed** |
| hmid `e1f2731`, k16, no throttling | | `NR_PTX=12`: **-0.23, -0.22, -0.20 ms at 120 a second**, -0.18, -0.21, -0.21 back to back |
| hmid `9dce327` | two windows a CTA at 128 and 256 channels (**on by default** on k16): -0.058 to -0.071 ms, bit-identical | `two3.dll`, `two375.dll`: no conflict at six sizes (k16), with `NR_PTX=4`, and with `NR_V2_TWO=6` on k8. The base's bytes: k16 at seven sizes and in the chain, k8, k8 with `NR_V2_TWO=6` at two, V1, `NR_PTX=4`. Frame, 60 rounds, order turned: **-0.081, -0.088, -0.053 ms at 120 a second, -0.041, -0.085, -0.027 back to back: confirmed**. For the integrator: the default also holds for sm_80 to sm_88 (RTX 30), where nothing was measured |
| tune-core `8c78906` | creation under the DLL's environment | Read. A true trap (the wide copy of the environment is made at the first request); `ab.py` and `contract.py` set the switches at creation too, my comparisons are not affected |
| h32 `7f8c633`, `c36f983` (`final.dll`, `final_sm75.dll`) | narrow -1.47 to -1.50 ms k16, -2.12 to -2.13 SM75 on A, paced | Without the file the base's bytes (k16 four sizes, k8, V1); with it bands = chain (k16 five sizes, k8), one launch = two (two sizes). Against the narrow PyTorch, k16, 12 frames: max 1 code, 4.23e-7 (seq-004102) and 4.72e-7 (seq-003135). Frame, order turned: **k16 -1.51, -1.50, -1.52 at 120 a second, -1.60, -1.66, -1.52 back to back; SM75 on A -2.16, -2.12, -2.17 and -2.28, -2.11, -2.13: confirmed** |
| hmid `8e5dccc` (`final.dll`) | `NR_PTX=12` with two windows: -0.35 ms on k16 | Default the base's bytes (k16 two sizes, k8, V1); `NR_PTX=12` = the base's `NR_PTX=12` at two sizes. Frame: table at the end |
| selftune `7369b8e` | a search for the plan inside the DLL, off without `NR_SELFTUNE=1` | **It broke `verify8` and `verify16`** (`nrpace::step()` in `flow.cuh` without its header, cuda_runtime); cured on the checkers' side, which now bring an empty `nrpace::step()`: with that both build against its `flow.cuh`. Off: `st.dll`, `st75.dll` give the base's bytes (V1 three sizes, k16 two, k8), frame +0.005, -0.011, +0.008 ms at 120 a second: no cost. Read: the hand-over of the candidate between the two threads is ordered (flag, then phase, both sequentially consistent); a check frame costs a whole second network behind the picture and is only made where the interval has room for it |
| proxy `1bf8de1` | the tester's kit in the stand-in's order | Read. `by_stage` did not know `window_duo16a/b`: told, being fixed. Nothing in the engine |
| tune-var `d17b352` | register limits and one store hint, sm_120 image only (**on by default**), bit-identical | `final.dll` = `var4.dll`: the base's bytes on V1 and k16 at five sizes each, V1 with `NR_LEVEL=0,NR_DWB=0`, the four-image build on k16; full gate PASS, all identical. Frame: table at the end. **For the merge**: its specializations name instantiations that `hmid` and `h32` changed; the limits have to be searched again there |
| tune-core `57397f7` | two small plans on machine A: V1 -0.047 to -0.055, k16 -0.067 to -0.107 ms paced | Both give the default's bytes (1080p). **V1 (`NR_FLOW_DUO=2:100:0`, `NR_ONEPASS_BAND=56`) confirmed: -0.050, -0.071, -0.042 paced. k16 (`NR_V2_FLOW=10`) not confirmed**: -0.024, -0.036, +0.031 paced (+-0.02 to 0.12, a disturbed card), +0.069, -0.093, +0.144 back to back |
| selftune `fde81ed`, `d3387f5`, `final.dll` | works end to end, off | `verify8`, `verify16` on its engine and `flow.cuh`: no conflict (V1 two sizes, k16 one). Its own host, my copy of the DLL of `7369b8e`: `find` found, confirmed twice and served `NR_FLOW=6`, every picture the one without the search. Released, resized or the device removed at eleven moments of a search: every run ended, no frame lost; one (`again 70`) was killed by its 40 s limit while the machine was loaded (a frame every 60 ms) and passed twice when repeated. In list mode it once kept the slower default: 0.125 +- 0.145 ms was not beyond its noise, the safe side. The change of `fde81ed` (journal of a stale plan) read, not run |
| proxy `14e8460` | rounding of the stand-in fixed, `by_stage` fixed, a run `two6` | Read: the fix asked for is in. Its stand-in numbers were not repeated |

**Frames of the last tracks**, three runs each, order turned in run 2, ms against the base, at 120 a second | back to back. The machine was shared with other work by
then (medians 0.3 to 0.7 ms above the night's, +- up to 0.07):

| | 120 a second | back to back |
|---|---|---|
| hmid `NR_PTX=12`, `final.dll`, k16 | -0.314, -0.358, -0.392 | -0.184, -0.420, -0.245 |
| the same, SM75 on A | -0.554, -0.509, -0.553 | -0.505, -0.506, -0.524 |
| tune-var `final.dll`, k16 (13:46) | -0.177, -0.182, -0.265 | -0.146, -0.217, -0.276 |
| the same, 13:10 | -0.158, -0.046, -0.203 | -0.152, -0.054, -0.133 |
| tune-var `final.dll`, V1 (13:46) | -0.128, -0.072, -0.117 | -0.044, -0.065, -0.112 |
| the same, 13:10 | -0.082, -0.021, -0.080 | +0.011, -0.036, -0.072 |

**Not done**: the merged engine; the full gate on `h32`, `hmid` and `selftune` (their default was compared by `same.sh` only); PyTorch for `hmid`'s `NR_PTX=12` and for `m16n8k8`; `replay.py` of `meas`; a full
search of `tune-core`; killed lock holders; anything on another card or in a game.

**Reproduce**: `sh swarm/r5/meas/tools/quality/same.sh <a.dll[@NR_X=1]> <b.dll> 1920x1080 ...`; three runs of `ab.py --fps 0,120 40 <new> <base>`, the second with the order turned; `tools/verify8/build.sh <flow.cuh> <name>`.
