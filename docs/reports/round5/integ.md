# Round 5: the join (track `integ`)

## State

2026-12-26 16:30. **Complete**: every track of round 5 is joined on `r5/integ`, checked, timed and written down. Nothing is running. Not merged into main, nothing pushed.
Everything this report measured ran on builds of c4a18c4, now `native/out/c4_final_full.dll` (four images), `c4_final.dll` (development image), `c4_final_sm75.dll`. The track `tune-run` came after it: `final*.dll` are its builds of
9350895 (four more switches in the plan's list, the base's bytes; `tune-run.md`). An audit came after both; its findings are corrected here, section "After the audit".
Next, outside this track: the user's three decisions, the merge into main (section "The merge into main"). **Main has moved since the round's base** (first RTX 3060 result, the loader's panel, D55): its
edits of NATIVE §N13, §N20, `docs/TODO.md`, README and the ledger will meet this branch's.

## Result

Machine A (RTX 5060 Laptop GPU, driver 621.47), 1920x1080, the round's base against the joined engine in one process. **The machine was in use while this was timed; only the paired differences count**, conditions in
`docs/measurements/2026-12-27.md`.

| Path | Before, median of each run, paced | Joined, no switch, paired | With `narrow_r5_96.narrow`, paired |
|---|---|---|---|
| V1, FP8 | 6.460, 6.954, 6.684, 6.587, 6.743 ms | **-0.10 ms** (three runs of 100 rounds: -0.097, -0.103, -0.097; five of 40: -0.06 to -0.20) | -0.82 to -1.02 |
| V2 `m16n8k16` | 11.461, 10.886, 12.300, 11.753, 11.835 | **-0.37 to -0.45 ms** (five runs) | -1.93 to -2.11 |
| V2 `m16n8k8`, SM75 on A | 17.108, 15.772, 17.768, 18.449, 18.607 | -0.02 to -0.08 paced, back to back +0.02, -0.06, -0.02, +0.26, -0.02: nothing to claim | -2.22 to -2.71 |

V1 paced at 120 frames a second, FP16 at 60; on SM75 on A the base's frame is longer than that period (16.7 ms) in four of five runs, so its "paced" column is back to back in effect. In runs 2 and 4 "joined" is the difference of two paired medians (the narrow engine came first).

**This is the `sm_120` image (RTX 50).** `tune-var`'s register limits and streaming hints are compiled into that image only. The audit measured what is left without them, each image against the same image of the base, on machine A: the `sm_89` image
-0.095, -0.063, -0.058 ms on V1, the `sm_80` image -0.186, -0.191, -0.221 on `m16n8k16`, paced. So about a third of V1's gain and about half of `m16n8k16`'s is not in the images of an RTX 40 and 30; what those cards gain is not known.
The audit's own three runs of the whole engine: V1 -0.104, -0.084, -0.100, `m16n8k16` -0.433, -0.410, -0.366, SM75 on A, there really paced (45/s), -0.079, -0.016, -0.043.

Sum of the nodes, minimum, before / joined / narrow: 5.792 / 5.754 / 4.984, 11.144 / 10.917 / 9.611, 16.531 / 16.473 / 14.096 ms.
On the quiet machine of 2026-12-25 the base takes 6.06 to 6.08, 11.0 and 15.85 ms; the joined engine was not timed on a quiet machine.

**With no switch and no `.narrow` file every path gives the base's bytes.**

**One loss: `m16n8k16` at 1280x720 is 0 to 0.07 ms slower** (of 5.7 to 6.3; four runs of mine at 60 rounds +0.03 to +0.07, `tune-run`'s three later ones -0.004 to +0.049). I did not find the change; `tune-run` did: the register limit of `global_dense_h<5,1,0,1>`, which gains at 1080p and
loses at 720p (`sm_120` image only). Left as it is, since 1080p is the target; a limit by size is an open lead (`docs/TODO.md`). 2560x1440: V1 -0.07 paced, `m16n8k16` -0.39 to -0.48.

### The frame after each join (one run a line, development builds, paced, against `base.dll`)

| | V1 | `m16n8k16` |
|---|---|---|
| `v1` + `narrow` (`j2`) | -0.073 | -0.009 |
| + `hmid` (`j3`) | -0.077 | -0.132 |
| + `h32` (`j4`) | -0.060 | -0.263 |
| + `tune-core`, `selftune`, `proxy`, `tune-var` (`j7`) | -0.088 | -0.515 |

One run each, +-0.005 to 0.008 (V1), +-0.035 to 0.066 (`m16n8k16`): the order of the gains, not their size.

## What is on, what is off

| On by default, the same bytes | From |
|---|---|
| Rows below the picture not launched; V1's first band ends at 20 % (`NR_FLOW_END`) | `v1` |
| The FP16 frame's 32-channel launches fixed at compile time (`NR_V2_FIXED`) | `h32` |
| Two windows a CTA at 128 and 256 channels, `m16n8k16` (`NR_V2_TWO`). **Also on an RTX 30, where nothing was measured**: the round's rule is "bit-identical: on" | `hmid` |
| Register limits and streaming hints, `sm_120` image only. The limits of `window_pair16<512>` are out: a gain in the chain, none in the bands | `tune-var` |
| A plan's `sms` and `driver` lines; `nr_create_ex`, `nr_plan_used`; `plan_build` `2026-12-27`, so plans of older builds are not used | `tune-core` |

| Off | Why | Gain, paced | Off state proven by |
|---|---|---|---|
| 16-channel ends (`<weights>.narrow`, `NR_NARROW`) | another network; gate WORSE on V1 (seq-003135, synth); **the user** | table above | the last checks: no file, the base's bytes |
| `NR_PADDING=small` (older than the round) | changes the picture; gate WORSE on V1 (seq-004102 x1.15 and 0.4 codes darker, six x1.07); **the user** | V1 -0.08 to -0.21, k16 -0.25 to -0.32, SM75 on A -0.28 to -0.48 | the same |
| `NR_PTX=12` | another rounding, max 1 code from PyTorch; **the user** | k16 -0.27 to -0.35, SM75 on A -0.50 to -0.58 | the same |
| `NR_V2_WIDE` | no gain here; made for a 64 KB SM; same bytes | none | 3 against 0: identical on both builds |
| `NR_SELFTUNE=1` | a prototype: two late pictures at each engine creation | | the same; and `ngx/run_tests.sh` below |
| `NR_VARIANTS` | a diagnostic | | the same |
| `tune-core`'s two plans | found on the base's launches; `tune-run` searched again on the joined engine and neither holds | -0.04 to -0.10 | no plan ships |

For the user's decision, 13 frames each beside the default's and the difference x16: `native/out/examples_padding/{v1,v2}/`, `native/out/examples_narrow/{v1,v2}/`; the gate per set in the dated note.

Launches at 1080p by the log: V1 62 kernels, 17 in bands, 140; FP16 66, 23, 171. Narrow: V1 62, 17, 141; FP16 65, 22, 165. `NR_PTX=12`: k16 110, 66, 429; SM75 111, 67, 433.

## Joins

| Join | Conflicts | Checks |
|---|---|---|
| `meas` efcee58, `verify` 2a841e4, `scout` 2642efa | none; no engine change | the tools are used by every check below |
| `v1` 9a07175 | none | `native/` byte-identical to `r5/v1`: the checks of `v1` and `verify` on that build hold. New: the SM75-only build |
| `narrow` | `engine.patch` only (made again) | builds `j2.dll`, `j2_sm75.dll`. Full gate PASS, every frame, FP16 and second run identical. `same.sh` against the bases: V1 and k16 at 1080p, 720p, 1440p, k8 at 1080p, 720p; `v1`'s SM75-only build alone too. `verify8`, `verify16` (k16, k8): no conflict at three sizes. With `narrow_r5_96`: the bytes of `narrow`'s `final.dll` at four sizes, `verify8` no conflict at three. Launches with every kernel in bands: 110 to 111 (V1), 161 to 167 (FP16) in the checker's last plan |
| `hmid` | `engine.cu`: one (two calls behind `prepare_resample`, both kept). `flow.cuh`: two, both sides kept. `verify16/bands.h`, `flow.h`: the union of the name lists. **By hand**: `v1`'s `trim()` counted rows where `hmid`'s nr-dropin kernels count tokens: `before.span()` | builds `j3.dll`, `j3_sm75.dll`. As for `narrow`: gate PASS and identical, `same.sh` identical on the three paths, checkers clean (110 to 111, 161 to 167 launches). `NR_PTX=12`: the bytes of `hmid`'s `final.dll` (three sizes) and `final_sm75.dll` (two); `verify16` clean on both builds at three sizes (429 to 460 launches in its last plan). `narrow_r5_96` on V1 as before |
| `h32` (7f8c633, report c36f983) | `engine.cu`: two (the end of `pipeline`: both narrow `last` blocks kept, each path its own; the signature list). `bands.h`, `flow.h`: union. **By hand**: `prepare_narrow16()` in front of `prepare_resample()`, `load_narrow` in place of the branch's own loading block, one include, one member, the empty function gone | builds `j4.dll`, `j4_sm75.dll`. Gate PASS and identical, `same.sh` identical on the three paths, checkers clean. With `final16.narrow` on V2: the bytes of `h32`'s `final.dll` (three sizes) and `final_sm75.dll` (two), `verify16` clean on both builds. `NR_PTX=12` and `narrow_r5_96` on V1 as in the joins before |
| `tune-core` | none by hand but `plan_build`, now `2026-12-27` (the list `allowed` is the sum of three tracks'), and `NR_FLOW_END` in the tuner's table | builds `j5.dll`, `j5_sm75.dll`. No kernel changes, so the gate stands for V1 and k16: PASS, FP8, FP16 and repeat identical on seven sets; SM75 on A identical at 1080p. Its last tool commit (8c78906) was read by `verify` |
| `selftune` (d3387f5), with `verify`'s 9915f41 | none by hand | builds `j6.dll`, `j6_sm75.dll`, `NR_SELFTUNE` unset. Gate PASS, FP8, FP16 and repeat identical; `same.sh` on the three paths at 1080p; `verify8` and `verify16` clean at three sizes; `verify16` on the SM75-only build at 720p and 1440p in that run, at 1080p cut by its time limit while the driver compiled (repeated by hand, no log kept). The NGX layer's own tests: not run on the joined tree at this point |
| `proxy` (14e8460) | none; tools and docs only | the kit has to be made again from the joined tree |
| `tune-var` (c5c6eff), the machinery and the limits whose kernels no other track changed | `mid16.cuh`, `onepass32_f16.cuh`: kept as joined, only `dw16`'s store hint taken. In: the limits of `global_dense_h`, `global_dense_workers`, `window_pair_e4` (three), `dw_g`. Out until searched again: those of `onepass32_h` and `window_pair16` | builds `j7.dll`, `j7_sm75.dll`. Gate PASS and identical, `same.sh` identical on the three paths at 1080p, 720p, 1440p, both checkers clean at three sizes on both builds |
| `tune-var`, the search on the joined engine (b8afee4) | none; sources byte-identical to `r5/tune-var` | the last checks, below |

`verify16` got the test that `verify8` has: a kernel that is planned whole outside the global stage, because a list of names misses it, is a failure (not with `NR_PTX`, which launches some whole on purpose). Its
first run failed on the 43 kernels of the global stage (`native/out/v16_j4.dll.txt`, one line each): their names were cut before "global"; two names in `flow.h` cure it. The engine was not at fault.

**The NGX layer on the joined tree** (one-file DLL, development image, sources of 68f856d, reference `base.dll`): `run_tests.sh 60 ... one`, 47 of 48 pass. The one that does not is the known one (INTEGRATION §I19): the list-mode run under the Direct3D 12 debug layer, with its messages; its 60 frames are identical to the reference. `run_tune_tests.sh` was not run on the joined tree.

## The last checks (`final.dll`, `final_sm75.dll`, `final_full.dll`)

| Check | Result |
|---|---|
| Full gate, `final.dll` against `base.dll` | PASS; every FP8 frame, every FP16 frame and the repeat identical, seven sets |
| `same.sh` against the bases | identical: V1, k16, SM75 on A at 1080p, 720p, 1440p, 1366x768; `final_full.dll` V1 and k16 at 1080p, 720p |
| With a `.narrow` file | the pictures of `narrow` (V1, three sizes) and of `h32` (k16 three sizes, SM75 on A two) |
| `NR_PTX=12` | the pictures of `hmid`, both builds, two sizes; together with the narrow file, bands = chain |
| The one-file DLL of `kit_cards` (four images, 9350895), `same.sh` against the base; run by the main session at 20:35, not by this track | identical: V1 at 1080p and 720p, `m16n8k16` at 1080p |
| `NR_V2_WIDE=3`, `NR_V2_TWO=0` (k16) and `6` (SM75), `NR_V2_FIXED=0`, `NR_V2_NARROW=0`, `NR_FLOW_END=30`, `NR_NARROW_PAIR=0` | the same bytes as without, 1080p |
| `verify8` (V1), `verify16` (k16, SM75 build) | no conflict in any plan at 1080p, 720p, 1440p: default, narrow, `NR_PTX=12`, both together |

Reproduce: `ab.py --fps 0,120 100 <base_full.dll> <final_full.dll>`; the rest as in the tracks' reports, with this tree's `tools/`.

## What stopped something, and mistakes of this track

- `selftune` broke both race checkers (a call without its header in `flow.cuh`); `verify` cured it on the checkers' side, joined together.
- `trim()` of `v1` and `hmid`'s token kernels: found by reading at the join (rows against tokens), before a build.
- Two builds from one folder overwrote each other's PTX texts: both failed, since then each build has a copy of the sources of its own.
- My check scripts held the card for 2 to 4 minutes at 1 % load (main's note of 13:23): from then on one hold a DLL and size. Once I started a check in front of the end of its build; it failed at once and was repeated.

## Not verified

Any other card (RTX 20, 30, 40): of the four images only `sm_120` and, as the SM75-only DLL, `sm_75` ran in this track's checks (`sm_80` and `sm_89`: the audit, below); a game; a quiet machine; the NGX layer's tests on the four-image one-file DLL (only on the development image); `ngx/run_tune_tests.sh` on the joined tree; PyTorch against the joined DLLs (their
bytes are those of builds that were compared, or the base's); half resolution; card memory of the joined engine; time at other sizes on SM75 on A; the example frames were made, not looked at.

## After the audit

`audit` read the branch at 9350895 without having seen the round. What it found, and where it stands:

| Finding | Now |
|---|---|
| A1: README and NATIVE gave an RTX 30 and 40 gains that are partly `sm_120` only | corrected in README, NATIVE §N20 and above, with the audit's times of the `sm_80` and `sm_89` images |
| A2: the `sm_80` and `sm_89` images had never been run | the audit built each alone at c4a18c4 and ran it on machine A: **the base's bytes**, `sm_80` with `NR_FP16=1` at 1080p, 720p, 1440p, `sm_89` on V1 at the three sizes and on `m16n8k16` at 1080p. That is their code compiled by this card's driver, not an RTX 30 or 40 |
| B1: "paced" where the frame is longer than the period | labels corrected in the note, the ledger, NATIVE, DECISIONS; CONVENTIONS §C4 has the condition. **The tracks' reports stay as written**: read every FP16 number "at 120 a second" of `h32`, `hmid` (`m16n8k16`), `tune-var` and `verify`, and `narrow`'s 2560x1440 row, as back to back; `proxy`'s base is at the period. The paired differences stand |
| B2: a checker without a verdict in `selftune`'s row | the row says what ran. The repeat by hand at that time has no log; the last checks on the final DLL have the verdict |
| B3, B5: DECISIONS §O29 left out a run of -0.08; §O20 said a quarter to a half | corrected (`tune-run`) |
| B4: 720p runs not told | over all readings, `tune-run`'s three later ones included, 0 to 0.07 ms: here, NATIVE §N20, the ledger |
| B6: five switches of the self-tuning not in NATIVE §N19 | named there (`tune-run`) |
| C1: differences of two medians in runs 2 and 4 | said above and in the note |
| C2, C3, C4 | corrected; the 43 kernels are in `native/out/v16_j4.dll.txt` |
| C5: the merge into main | next section |
| Half 2: the ledger said "no plan on any path" for `tune-run` | corrected: on SM75 on A a setting passes the rule; none ships |

**Open**: `NR_FLOW_END` is allowed in a plan at 86 values and proven at eight, `NR_NARROW_BAND` (not a plan switch) was not proven at the join: both need card time, not text. The tracks' reports keep their label "paced".
Another card and a game: nobody.

The logs of the last checks are kept: `native/out/last_same.log`, `last_rest.log` (untracked).

## The merge into main

`git merge-tree` against main at aa249db: three files conflict, everything else merges by itself.

| File, hunk | Take |
|---|---|
| `README.md`, "Where it stands", the rows FP8 and RTX 30 | **main's three rows** (its RTX 30 row is a measurement on the card), and into the FP8 row and "FP16 path with the same instruction as on RTX 30" this branch's half sentence on round 5. No round 5 number belongs in the row "FP16 path, RTX 30": the tester's DLL is older |
| `docs/NATIVE.md` §N20, from the row "Machine T" to the end | **this branch's side** (it holds §N21, and round 5's lists), plus from main: the row "Machine U" behind "Machine T", and its "On an RTX 30: the variants, the tuner, a game" beside this branch's "Round 5 on an RTX 30". Main's "FP16 at 720p / 1440p", "Options" and its list "Never measured" are replaced here. NATIVE has about 0.3 kB of room for the row |
| `docs/measurements/README.md`, the rows of 2026-12-26 at the table's end | both sides: main's three rows of 2026-12-26 (checkpoint 750, first RTX 30, the same DLL on machine A), then all of this branch's, from "bases of round 5" on |

Merged without a conflict, to read once: README "Not there yet" (main's sentence), `docs/TODO.md` (main's order of work and its RTX 30 line, this branch's three decisions), the ledger's paragraph on which cards have run (main's). After it: `python tools/docs_check.py`.
