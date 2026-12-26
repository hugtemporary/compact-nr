# Round 5, track tune-core: the engine tuner's base

## State

Done, 2026-12-26 13:35. No job is pending. `final.dll` (development image), `tc_full.dll` (four images) and `tc_sm75.dll` are in this worktree's
`native/out/`; the searches' folders are `native/out/t_*` (`engine_tune_result.txt`, `engine_plan.json`, the cache).

## Result

Machine A (RTX 5060 Laptop, 26 SMs, driver 621.47), 1920x1080, `model_dwconv.fp16`, 2026-12-26, tuner of this track, frames paced at 1.4 times
their own time.

| Path, DLL | Search | Holds, seconds on the card, wall | Outcome |
|---|---|---|---|
| V1, `final.dll` | full, 72 single settings | 19 (and one of an earlier start, from the cache), 463 s, 79 min on the shared card | **plan** `NR_FLOW_DUO=2:100:0` with `NR_ONEPASS_BAND=56`: -0.040 ms of 6.086, floor 0.013, 71 of 72 blocks, all six processes (-0.027 to -0.049) |
| V2 `m16n8k16`, `final.dll --fp16` | `--quick` | 20, 529 s, 9.3 min on a free card | **plan** `NR_V2_FLOW=10`: -0.048 ms of 10.830, floor 0.023, 49 of 72 blocks (p = 0.0015), all six processes (-0.029 to -0.066) |
| V2 `m16n8k8`, `tc_sm75.dll`, SM75 on A | `--quick` | 20, 600 s, 10.5 min on a free card | no plan: `NR_V2_FLOW=8` came out best, -0.020 ms of 15.725 on new data, below the floor of 0.031, one process without a gain |

**NATIVE N17's "no setting beats the defaults on machine A" no longer holds for V1 and `m16n8k16`**: 0.04 to 0.1 ms, which the old tuner could not see
(back to back a block scatters by 0.06 ms, and its margin asked for more). `ab.py`, another tool, says the same of the V1 plan in three runs:

| | run 1 | run 2 | run 3 |
|---|---|---|---|
| paced, 120 a second, 60 rounds | -0.047 +-0.009 | -0.052 +-0.003 | -0.055 +-0.002 |
| back to back | -0.056 +-0.019 | -0.068 +-0.022 | -0.043 +-0.014 |

(core 1880 MHz paced, 1750 back to back, limit 62 to 75 W, power cap active, 76 C.) For the `m16n8k16` plan four runs of `ab.py`: -0.070, -0.067, -0.107, -0.095
(+-0.005) at 60 a second, 1732 to 1740 MHz, limit 75 W, 82 to 84 C, cap active in 6 to 13 % of the samples; -0.052, -0.039, -0.065, -0.015 (+-0.03 to 0.04) back to back.

Both gains are for this card only. The plans are **not shipped and no default was changed**: that is the integrator's or the user's choice. The two
V1 values are bit-identical to the default (the search checks it for every engine it makes), so they could become the default of the merged
engine; `v1` changed the same graph (`NR_FLOW_END`), so they have to be searched again on that engine first, not added up.

**The rule tested**

| Test | Outcome |
|---|---|
| Base against base on the card (12 copies of the defaults, the best one judged) | no plan: +0.0013 ms, floor 0.012, 38 of 72 blocks, one process without a gain |
| A slowed default on the card (`NR_FLOW=0` taken for the default) | plan `NR_FLOW=4`: -0.351 ms of 6.434, 72 of 72 blocks. The engine's own 6 was within the noise of it in the race |
| The rule alone, synthetic noise, 500 draws (4 blocks an engine; now 6) | nothing to gain: 0.4 to 1.0 % pass; a true 0.05 ms: 97 % on V1's paced noise, 37 % on k8's; 0.1 ms: 100 %, 89 % |
| The whole search against a synthetic card, 20 to 60 searches a case | nothing gains: no plan in 80 of 80. One switch gains 0.10: that switch alone in 20 of 20. Two switches gain 0.08 and 0.06: both in 12 of 20, one of them in 8. Two values that gain **only together**: missed in 20 of 20 |

The last line is the limit of the interactions: pairs are built from the three best values of each switch (`--quick`: two). Among
values that are all level with the default, which three is chance.

**Before and after.** The old tool on V1, `final.dll`, two holds: 27.1 s for a process of three candidates, 9 s each, at 61 to 74 cycles back to
back. Its full V1 search is 36 single settings, 36 settings of bands per level and the closing runs: about 700 s on the card in 27 holds
(**estimate** from that one process; not run to the end), and its answer on this card has always been "no setting wins". The new one took 463 s
in 19 holds for the same 72 settings, 10 combinations, 16 of the descent and the publication, and found the 0.04 ms. The old tool was not timed on the FP16 paths.
An engine without `nr_create_ex` (`base.dll`) still works from copies: two rounds run (`NR_FLOW=4` +0.354 ms over `NR_FLOW=0`), then stopped by me.

## What changed, by file and function

| File | Change |
|---|---|
| `native/plan.cuh` | `Plan::load` takes a text in place of the file, and the SM count; `Plan::parse` is the reading of the lines; `driver_version()`; a plan with an `sms` or `driver` line of another card or driver is not used |
| `native/nr.h`, `native/engine.cu` | `nr_create_ex`, `nr_plan_used`; `nr_create` calls the same function (`create_engine`). Marked `r5/tune-core`; also one line each in `initialize` and beside `path()` |
| `native/options.cuh`, `native/fallback.cuh` | `Choice::plan`; the chain hands it to every rung |
| `tools/tune_engine.py` | rewritten but for the table of switches, the picture and the launch-shape bench |
| `tools/tune_card.py` | options of the new tuner; takes an old plan away when a finished search finds none |
| `tools/ptx/cudrv.py` | `slow_reasons()` (NVML) |

**Static state of a DLL between engines** (searched: every `getenv`, `static` and namespace variable of `native/`): no switch is kept. What stays is
the C runtime's copy of the environment (made when the DLL is loaded), the log's file handle, the last error, and a counter of logged errors.

**The driver's version** comes from the version resource of the loaded `nvcuda.dll` (32.0.16.2147 is 621.47). It is read only for a plan with a
`driver` line; where it cannot be read, the plan is used. A plan without `sms`, `driver`, `build` or `card` lines is not checked for them.

## The method, where it differs from the brief or was decided here

- **Paced frames** (`--pace 1.4`; 0 is back to back). Track meas showed that back to back the frame follows the power limit.
- **Heat**: the driver's counter `sw_thermal_slowdown` advances in lockstep with `sw_power_cap` on this laptop, also at idle and 64 C. The tuner
  reads NVML's active reasons instead (hardware slowdown, software or hardware thermal, power brake), after every block. A process with
  more than 5 % such blocks does not count; three in a row end the search. `tune_ptx.py` still uses the counter (track tune-var).
- **Creations**: the 0.6 ms groups that N18 reports for nr-dropin's port did not show here: base against base over new engines, one process each
  line of 10 to 12 engines, back to back: V1 within 0.09 ms, k16 0.13, k8 0.17 (noise of single medians of 6 blocks included).
- **Publication**: 6 processes, each with 2 engines of the setting and 2 controls, 6 blocks each: 72 blocks a side (the brief asks for 32). The gain
  is read over the controls of its own process.
- **Prune**, not in the brief: before publication a switch leaves the setting when its removal costs nothing measurable. The V1 search ran before
  this step existed: whether `NR_ONEPASS_BAND=56` earns its place beside `NR_FLOW_DUO` is not shown (alone it is level with the default).
- **No plan, no file**: the old tool wrote a `compact_nr.plan` that set nothing.
- **A plan file replayed** (V1 plan, three processes): taken by the engine, same picture, -0.022, -0.039, -0.044 ms.
- A refusal is cached only for another picture or a line the engine does not take; memory and dead processes are tried in three processes.

## Quality

`tc_full.dll` (four images): full gate PASS, FP8 and FP16 frames and the repeat identical to `base.dll`. `same.sh` at 1920x1080 and 1280x720:
`tc_full.dll` against `base.dll` (FP8, FP16) and `tc_sm75.dll` against `base_sm75.dll` bit-identical. `final.dll` is `tc.dll`, the development
build of the same sources. No check at other sizes, on no other card.

## Tried and dropped

- Back-to-back frames: spread of one block 0.057 ms (V1) and 0.058 (k8); in the race of k8 the first round scattered by 0.4 ms.
- The software-thermal counter as a guard: it threw away a sound process.
- Several searches at once: against the round's rule for the queue; my error from 02:12 to 03:47, reported in NOTES.

- `NR_V2_SHAPE` on SM75 on A: the engine's bench names one launch (`dec0.1`, 0.472 to 0.460 ms alone); on the frame -0.010 +-0.021 ms saved, two rounds,
  then stopped. In the big FP16 searches this one candidate was missing: the bench had found no log (fixed since). On k16 it was not run again.

## What remains

- **Not measured**: any other card or size; a tester's run of `tune_card.py` as a whole (its new code was not run end to end); the full
  (not `--quick`) search on the two FP16 paths; the watchdog and the three-in-a-row heat stop (never triggered).
- For the merge with `v1`: add `("NR_FLOW_END", "fp8", [<default>, 10, 15, 20, 25, 30, 40], [<default>, 15, 30], "end of the first band, percent")` to
  `SWITCHES` and put it into the first group of `GROUPS_V1`; take v1's `plan_build`.
- The tuner is slow on a shared card because it takes about 20 holds; on a free one a `--quick` search takes about 10 minutes.

## Reproduce

From the worktree, `A="--weights native/out/model_dwconv.fp16 --hold 54 --cool-wait 10"`, `W="sh <meas>/tools/gpu.sh"`:

```
python tools/tune_engine.py --dll native/out/final.dll $A --out native/out/t_v1 --wrap "$W"
python tools/tune_engine.py --dll native/out/final.dll $A --fp16 --quick --out native/out/t_k16 --wrap "$W"
python tools/tune_engine.py --dll native/out/tc_sm75.dll $A --quick --out native/out/t_k8 --wrap "$W"
python tools/tune_engine.py --dll native/out/final.dll $A --null 12 --out native/out/t_null_v1 --wrap "$W"
python tools/tune_engine.py --dll native/out/final.dll $A --quick --default NR_FLOW=0 --only 'NR_FLOW|NR_DUO|NR_EDGE' --out native/out/t_slow --wrap "$W"
```

## Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-26 | native V1 FP8 (`r5/tune-core` `final.dll`), plan `NR_FLOW_DUO=2:100:0`, `NR_ONEPASS_BAND=56` against the defaults | DWConv | A | 1920×1080 | 6.086 ms (default) | paced at 1.4 frame times, 6 processes, 72 blocks: -0.040 ms, floor 0.013; `ab.py --fps 0,120 60`, three runs: -0.047, -0.052, -0.055 paced, -0.056, -0.068, -0.043 back to back; same bytes; 62 to 75 W | [tune-core](../reports/round5/tune-core.md) |
| 2026-12-26 | native V2 FP16 `m16n8k16` (same DLL, `NR_FP16=1`), plan `NR_V2_FLOW=10` | DWConv | A | 1920×1080 | 10.830 ms (default) | as above: -0.048 ms, floor 0.023, 49 of 72 blocks; `ab.py --fps 0,60`, four runs: -0.070, -0.067, -0.107, -0.095 paced, -0.052, -0.039, -0.065, -0.015 back to back; 75 W | same |
| 2026-12-26 | native V2 FP16 `m16n8k8`, SM75 on A (`tc_sm75.dll`), search of the switches | DWConv | A | 1920×1080 | 15.725 ms (default) | no plan: the best, `NR_V2_FLOW=8`, -0.020 ms, below the floor of 0.031 | same |

## Text proposed for the docs

NATIVE N17, "The plan file and the tuners":

- `sms = <n>` and `driver = <version>` bind a plan to the SM count and the display driver, as `card` does to the card.
- **A plan in memory**: `nr_create_ex` (`nr.h`) takes the text of a plan in place of the file, whatever `NR_PLAN` says; `nr_plan_used` says what was
  taken. One DLL makes any number of engines with different plans. A switch in the environment still wins.
- `tools/tune_engine.py` races settings against the defaults from memory, and writes a plan only when new data pass its rule (its head).
- In place of "no setting of this engine's switches beats the defaults on any of the three paths": on machine A, 2026-12-26, V1 gains 0.04 to
  0.05 ms with `NR_FLOW_DUO=2:100:0`, `NR_ONEPASS_BAND=56`; `m16n8k16` 0.05 to 0.1 ms with `NR_V2_FLOW=10`; SM75 on A nothing. No plan ships.

NATIVE N14: the log's `switches:` line says "plan (in memory)" for such an engine.
