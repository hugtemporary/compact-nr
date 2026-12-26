# Round 5, track tune-run: the tuner on the joined engine, the 720p loss, and the kits

## State

2026-12-26 20:05. **Complete.** Nothing is running, nothing was sent, nothing pushed. The audit's second half and the integrator's corrections come after this track.

## Result

Machine A (RTX 5060 Laptop GPU, driver 621.47), engine sources of 9350895. Every number and its conditions: `docs/measurements/2026-12-27.md`, last section.

| Path | 1920x1080 | 1280x720 (`--quick`) | 2560x1440 |
|---|---|---|---|
| V1 | no plan | no plan | not run |
| V2 `m16n8k16` | no plan | **`NR_V2_ROWS=12` passes: 0.109 ms of 5.773** | not run |
| V2 `m16n8k8`, SM75 on A | **`NR_V2_ROWS=8`, `NR_V2_ROWS_CTAS=1` passes: 0.132 ms of 16.411** | not run | not run |

- **No plan ships and no default changes.** The two that pass are for paths that machine A does not run by itself (it runs V1), and SM75 on A says nothing about a Turing card. The conservative reading of the brief: the settings are
  here, no file lies beside a DLL or in a kit. For a Turing card the kit's own tuner tries `NR_V2_ROWS` with and without `NR_V2_ROWS_CTAS`.
- **`tune-core`'s two settings do not hold on the joined engine**, on new data, 144 blocks fixed before the run: V1 `NR_FLOW_DUO=2:100:0` + `NR_ONEPASS_BAND=56` loses 0.013 ms (floor 0.028); `m16n8k16` `NR_V2_FLOW=10` gains 0.045 and
  misses the floor of 0.052 by 0.007 (p = 0.057, four of six processes). The best the V1 search itself found, `NR_FLOW=4`, gives 0.003 ms against a floor of 0.057.
- **The day's 1080p searches are weak**: the machine was in use, a block of V1 scattered by 0.10 ms against 0.017 in `tune-core`'s night. A gain below about 0.05 ms could not have passed. "No plan" is not "nothing to gain".

## The 720p loss of `m16n8k16`: a register limit, not a switch

`tune-var`'s limit of 104 registers on `global_dense_h<5,1,0,1>` (the expand of the global blocks, eight launches a frame; `global16.cuh`, `regs.cuh`, `sm_120` image only). Three lines of evidence, all paced, three runs each:

1. The builds of the joins: before the limits (`j6`) -0.068, -0.094, -0.071 ms against the base; with them (`j7`) +0.048, +0.035, +0.054.
2. The node: 0.37 to 0.40 ms without, 0.45 to 0.46 with.
3. The kernel without the limit put into the final DLL: -0.121, -0.098, -0.096 ms at 720p; at 1080p the same change costs +0.090, +0.166, +0.061. At 1440p nothing can be said.

Why the shorter launch is hurt by the limit is not known. **The default stays**: 1080p is the target. Open lead: the kernel twice, chosen by the number of tiles; or `NR_V2_ROWS=12` at that size, which takes 720p from level with the base to
0.14 ms below it (-0.142, -0.135, -0.149 paced), with the limit still there. Both together were not tried. On V1 the limits were not looked at by size.

## What changed

| File | Change |
|---|---|
| `native/plan.cuh` | `NR_V2_TWO`, `NR_V2_FIXED`, `NR_V2_NARROW`, `NR_NARROW_PAIR` in `allowed` (`NR_FLOW_END`, `NR_V2_WIDE` were); `plan_build` `2026-12-27.2` |
| `native/engine.cu`, `narrow_host.cuh`, `narrow16_host.cuh` | the three switches that were read by `getenv` are read by `plan_.env` |
| `tools/tune_engine.py` | the switches in its table, the narrow two only beside a `.narrow` file. **A fault cured**: the prune step could take `NR_V2_ROWS` away and leave `NR_V2_ROWS_CTAS`, which does nothing alone; partners now go with their switch |
| `tools/bench/card.py` | `by_stage` knows the V1 kernels' names |
| `README.md`, `docs/` | the paragraphs of this track; and from the audit's first half A1, B1 (note and CONVENTIONS), B3, B5, B6, C4. Its other findings are open |

That fault gave an unplanned test of the rule: a setting that does nothing came out at +0.153 ms, above its floor, with p = 0.0001 in the sign test, on a noisy card. Only "every process must show a gain" refused it. **The blocks of one process are not
independent**, so the sign test alone is worth little; the rule as a whole held.

## Quality

| Check | Result |
|---|---|
| `same.sh`, 1080p, 720p, 1440p, development build | the base's bytes on V1 and `m16n8k16`; the default's with `NR_FLOW_END` 5, 10, 15, 25, 30, 40, 60, 90; `NR_V2_TWO` 0, 2, 4; `NR_V2_FIXED=0`; `NR_V2_WIDE` 1, 2, 3; `NR_V2_ROWS=12`; with the narrow file `NR_V2_NARROW` 0, 1, 2, `NR_NARROW_PAIR=0` |
| the same, SM75-only build | the base's bytes; the default's with `NR_V2_TWO` 2, 4, 6; `NR_V2_FIXED=0`; `NR_V2_WIDE` 1, 2, 3; `NR_V2_NARROW` 0, 1, 2; `NR_V2_ROWS=8` with `NR_V2_ROWS_CTAS=1` |
| the same, four-image build | the base's bytes on V1 and `m16n8k16` |
| Full gate, development build against `base.dll` | PASS; every FP8 frame, every FP16 frame and the repeat identical, seven sets |

`NR_FLOW_END` was proven at eight values of its 86, not at each. The race checkers were not run again: no kernel, launch or band changed at the defaults.

**DLLs**: `native/out/final.dll`, `final_sm75.dll`, `final_full.dll` are builds of 9350895, the last commit that touches the engine. The integrator's, of c4a18c4, are `c4_final*.dll`.

## Kits

- **RTX 20**, `native/out/kit_rtx20.zip` (9.7 MB), built by `make_kit.sh` from 9350895 with the cured tuner. From a copy of the folder, `card.py --runs default,tiles8 --frames 60` runs here and writes its file (17.0, 17.9, 17.2 ms:
  a check that it works, on a card that is not an RTX 20).
- **Any RTX card**, `native/out/kit_cards.zip` (146 MB): the one-file DLL built from 9350895, four images, the shipped model and the pack's variants inside. From a copy of the folder, `card_test.py --quick`, as a tester would: 0.6 minutes, self-test
  OK, `card_test_result.txt` written, no folder or user name in it. **The DLL holds the model: it is not for git.**
- That run showed a fault older than this track: `card.py`'s table of parts did not know the V1 kernels and put 64 to 512 channels on 0.000. Cured in `by_stage` (the FP16 tables stay as they were), both kits packed again, the quick run repeated.
- The tuner was not run from a kit.

## Not done, not measured

2560x1440 on every path and SM75 on A at 720p (stopped to come to an end); a 1080p search on a quiet machine; a search with the narrow file; any other card; a tuner run by `tune_card.py` as a whole.

## Reproduce

```
python tools/tune_engine.py --dll native/out/final.dll --weights native/out/model_dwconv.fp16 --hold 54 --cool-wait 10 --wrap "sh tools/gpu.sh" --out native/out/t_v1
   [--fp16] [--quick --size 1280x720]; final_sm75.dll for SM75 on A
AB_W=1280 AB_H=720 python tools/bench/ab.py --fps 0,60 60 <base.dll>@NR_FP16=1 native/out/final.dll@NR_FP16=1 native/out/final.dll@NR_FP16=1,NR_V2_ROWS=12
python tools/ptx/variants.py engine.sm_120.ptx <out> global_dense_hILi5ELi1ELi0ELi1ELb0ELb0 --sets regs     then NR_VARIANTS=<the regs-none line>
```

A setting named beforehand was put to the rule by calling `Search.publication` of `tune_engine.py` with `BLOCKS = 12`.
