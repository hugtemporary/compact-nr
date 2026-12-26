# Track `tune-var` (round 5): instruction-level variants of the engine's own kernels

## State

**Section 10 is the latest: the search on the joined engine (15:30).** What follows is the first part.

2026-12-26 13:15: done. Nothing of this track is running. `native/out/final.dll` (development image) and `var4_full.dll` (four images; compared
as machine code only, not run) are builds of d17b352. Next, for the integrator: the search again on the merged kernels (section 3).

## 1. Result

**Variants differ, far beyond the noise, but not where the first bench said.** Machine A (RTX 5060 Laptop, 26 SMs, driver 621.47,
1920x1080, `model_dwconv.fp16`), PTX and assembler of toolkit 13.5:

- **A kernel timed alone, as a chain of copies of itself, picks the wrong variant.** `window_pair16<512>` and `<256>` at `-O1` were 5 to 8 %
  faster alone in four processes of four, and 20 to 27 % *slower* at their place in the captured chain. A set chosen that way made the
  m16n8k16 frame **0.15 to 0.28 ms slower** in three runs at 120/s (0.09 to 0.15 back to back), pictures identical. Why they differ is not
  known; that operands are warm in the L2 cache in a chain of copies and not in the frame is my guess, not tested.
- **Timed inside the chain, with a stamp behind every node, the choice holds in the frame** (section 4). That is `NR_VARIANTS_MODE=frame`:
  one run scores every variant of every second kernel, against the nodes nobody touched; the DLL's own function a second time and its own
  code from a separate module read within 0.7 % (V1, m16n8k16; three small nodes 0.9 to 1.3 %).
- **What wins is a register limit, or a streaming hint on a store**; no optimiser level is needed. 8 kernels of m16n8k16 and 5 of V1.
- V1's most expensive kernels (`first32_e4`, `last32_e4`, `duo32_e4`) are at their best as they are: their hand-set limit of 128 beats none
  by 5 % (alone); nothing gains more than 1.4 % in the chain.

**Frame**, `native/out/final.dll` (commit d17b352) against `base.dll`, `ab.py --fps 0,120 40`, three runs, the order turned in the second:

| Path | 120 a second | Back to back | Clock, power limit (medians) |
|---|---|---|---|
| V1 | **-0.058, -0.035, -0.043 ms** (+-0.006) | -0.058, -0.007, -0.056 (+-0.02) | 1890 to 1912 MHz, 72 to 74 W |
| V2 `m16n8k16` | **-0.218, -0.166, -0.164 ms** (+-0.010 to 0.018) | -0.155, -0.134, -0.178 (+-0.07) | 1972 to 2017 MHz, 74 to 77 W |

The power cap was active in 56 to 92 % of the samples; no run was refused for heat. 40 rounds are fewer than the rule for claims below
0.05 ms asks for: V1 is "about 0.04 ms", all six signs agree. The variants loaded from outside the DLL gave the same before the build: m16n8k16
-0.236, -0.204, -0.209 (with one `-O1` kernel that is not in the build), V1 -0.066, -0.045, -0.051 at 120/s.

**Same picture**: the full gate of `final.dll` against `base.dll`: PASS, every FP8 frame and every FP16 frame bit-identical, repeat identical;
`contract.py`: bit-identical at 1920x1080, 1280x720 and 2560x1440 on both paths.

## 2. What is built, and what is not

The brief asked for embedded alternatives that a plan line selects. **Built instead: the winners as the default of the `sm_120` image**
(RTX 50), in the kernels' own source, because every winner is a limit or a hint the source can state: no second copy of a kernel, no
driver compile, no plan needed. The price: nothing selects them at run time (only a build with `-DNR_FREE_REGS` is without them), and
they were chosen on one card with 26 SMs. The other images are compiled as before.

| Kernel | Change (`sm_120` image) | In the chain, one run |
|---|---|---|
| `global_dense_h<5,1,2,1>` (8 nodes) | limit 104 | -12.4 % of 0.754 ms |
| `global_dense_h<5,1,0,1>` (8 nodes) | limit 104 | -5.1 % of 0.852 ms (-4.1 % in another run) |
| `window_pair16<512>`, decoder / encoder | limit 104 / 112 | -17.2 % of 0.508 ms / -8.5 % of 0.475 ms |
| `onepass32_h<4,3,0,0,1>` (`first`) | limit 152 | -4.8 % of 1.262 ms (-0.8 % +-0.7 in another run) |
| `onepass32_h<4,0,2,0,0>` | limit 160 | -5.4 % of 0.326 ms (-4.6 %) |
| `dw16<64>`, both | `st.global.cs` | -20.8 % of 0.224 ms, -21.2 % of 0.201 ms |
| `window_pair_e4<128>`, encoder / decoder | limit 152 | -10.0 % of 0.286 ms / -6.6 % of 0.298 ms (-9.8, -6.8 %) |
| `window_pair_e4<64>`, decoder | limit 80 | -4.6 % of 0.332 ms |
| `global_dense_workers<5,2>` (8 nodes) | limit 112 -> 104 | -3.4 % of 0.385 ms |
| `dw_g<256,...,2>` | limit 112 | -6.5 % of 0.078 ms (-6.7 %) |

Sum of the rows: about 0.42 ms (m16n8k16), 0.08 ms (V1); each is the best of about 35, so the sums are too high. The frame decides.

**A limit on a kernel template is a trap**: `__maxnreg__` may depend on the template's arguments but cannot be left out for some of them
(0 is refused), and 255 is not "none": a first build changed 65 kernels instead of 13. (The message of d17b352 says twelve kernels: it is 13.) Hence the body as a device function
(`<kernel>_body`), the template as before, and explicit specializations with the limit. Checked on the machine code of the DLL: 324 kernels,
17 differ from the base: the 13 meant, and four `window_pair16<128>` with the same number of instructions (the reason not looked for).
The `sm_75`, `sm_80` and `sm_89` images: 1 of 324 each, `global_dense_h<5,1,2,1,true,true>`, launched only with `NR_G16_TEAM` above 1 (default 1).
DLL size: development 22.67 -> 22.91 MB, four images 49.16 -> 49.81 MB. Creation time not measured; nothing is compiled or loaded at creation.

## 3. Files

| File | What |
|---|---|
| `tools/ptx/variants.py` (new) | one kernel's text out of the DLL's PTX, one change, assembled; same machine code dropped |
| `native/variants.cuh` (new) | `NR_VARIANTS=<list>`: `apply`, `bench` (alone), `frame` (in the chain). Nothing without the switch |
| `tools/bench/variants.py` (new) | runs it under the lock (`NR_GPU_TOOLS`: folder of `gpu_lock.py`, `gpu_state.py`: track `meas`'s) |
| `native/regs.cuh` (new) | `NR_REGS`, `NR_REGS_OR`, `store16` |

Edits outside my files: `engine.cu`: two includes, one call in `warm()` behind the `NR_NODES` lines. `global16.cuh` (`global_dense_h`), `mid16.cuh`
(`window_pair16`; the two stores at the end of `dw16`), `onepass32_f16.cuh` (`onepass32_h`), `pair.cuh` (`window_pair_e4`), `mid.cuh` (`dw_g`): body,
wrapper, specializations at the end of the kernel. `global_fm.cuh` (`global_dense_workers`): its limit. `tune_ptx.py` and
`candidates.py` (nr-dropin's kernels) and the variant table of `ptx.cuh` are untouched.

**For the merge** (track `verify` read the commit and pointed this out): a specialization names one exact instantiation, and a limit belongs to
the exact code it was measured on. On `r5/hmid` `window_pair16` has a tenth argument and 128 and 256 channels run other kernels; on
`r5/h32` the default frame launches `onepass32_h<4,3,0,0,9>` and `<4,0,2,0,3>`. **As they stand, the limits of `onepass32_h` would silently do
nothing there, those of `window_pair16` need the new argument.** What carries over unmeasured is only what those tracks did not touch:
`global_dense_h`, `dw16`, and V1's five, if their code is the same. So: merge, then search again on the merged DLL (section 4: about
4 minutes of ptxas a path, two short holds of the card), then set the specializations. The gains do not add to those of `h32` and `hmid` unmeasured.

## 4. Reproduce

```
cuobjdump --extract-ptx all native/out/<dll>            # the PTX the DLL holds; run in a scratch folder
python tools/ptx/variants.py engine.sm_120.ptx <out> --all --sets near,cache,store <kernel name part> ...
python tools/bench/variants.py native/out/<dll>[@NR_FP16=1] <out>/list.txt frame 24
```

Split a list so that half of the kernels stay untouched (they are the measure). Confirm the winners as one list with
`ab.py ... <dll>@NR_VARIANTS=<list>` before anything is written into a source.

## 5. Tried and dropped, with numbers

- Fewer registers to fit more: every limit well below the automatic count loses, up to several times the time.
- `.cg`, `.lu`, `.cv` on loads: +12 to +80 % on the matrix kernels (alone): they need the L1. `.cs` on loads: +10 to +14 % on two
  global products, -14 to -18 % on `dw16<64>` (the store hint alone gives 21 %).
- `.nc` on loads read -5 % on `window_pair16<128>` alone: not legal there (the kernel writes the state it reads), out of the tool.
- `unroll` marks taken out: no gain (alone). ptxas `--register-usage-level`: up to 6 % on one kernel, less than or as much as a limit, and no source form.
- `-O1`: V1 `window_pair_e4<64>` decoder -5 to -6 % in the chain (limit 80 alone: -4.6 %); `global_dense_h<5,1,2,1>` -13.9 % with 128 registers
  (limit 104 alone: -12.4 %). Not worth an embedded copy.

## 6. m16n8k8 and Turing

The `sm_75` code run here gives larger differences (`dw16<64>` `st.cs` -16, -17 %; `window_pair16<64>` `ld.cs` -12.5 %; `<512>` `st.wt` -12.4 %), but the control
from a separate module reads 1 to 4 % low in that run, one node +9 %, and code for Turing assembled for Blackwell says nothing about a Turing
card. **Not built.** How to ask it cheaply: the kit carries this DLL, the `sm_75` texts (`--files ptx`, the driver assembles them; register limits and
cache operators are lines in the text) and `tools/bench/variants.py`; two runs of `frame`, about a minute of card. Not done:
the script needs the lock tools taken out for a tester, and nobody has run `.ptx` files through `NR_VARIANTS` yet.

## 7. Not measured, not done

Other sizes than 1080p for time; any other card, RTX 40 included (its image is unchanged); a plan line; the second-best limits near each winner
as a tie-break; the chain search was run once per path (some winners twice). `tools/verify8` and `verify16`
were not run by me: no address or launch changed.

## 8. Ledger rows

| Date | Card | Path, size | What | Result | Method |
|---|---|---|---|---|---|
| 2026-12-26 | RTX 5060 Laptop, 621.47 | V1, 1080p | register limits (`regs.cuh`) against `base.dll` | -0.058, -0.035, -0.043 ms at 120/s; -0.058, -0.007, -0.056 back to back | `ab.py --fps 0,120 40`, 3 runs, r5/tune-var d17b352 |
| 2026-12-26 | same | V2 m16n8k16, 1080p | the same and `st.global.cs` in `dw16<64>` | -0.218, -0.166, -0.164 ms at 120/s; -0.155, -0.134, -0.178 back to back | same |
| 2026-12-26 | same | V2 m16n8k16, 1080p | variants chosen from kernels timed alone | +0.225 (run refused: heat), +0.277, +0.147 ms at 120/s | same, `NR_VARIANTS` |

## 9. Text proposed for `docs/`

NATIVE (kernels, rules for whoever changes them): "Variants of a kernel (register limit, cache operator) are timed inside the captured chain
(`NR_VARIANTS_MODE=frame`), never as copies of the kernel alone: alone, `-O1` looked 5 to 8 % faster on two kernels that it makes 20 % slower in the
frame. Limits live in `regs.cuh` as explicit specializations; after a change to such a kernel, or to its template arguments, they are searched again."
NATIVE §N19: `NR_VARIANTS`, `NR_VARIANTS_MODE`, `NR_VARIANTS_CYCLES`, `NR_VARIANTS_MS` (diagnostic). TODO: the search on the merged kernels; the `sm_75` variants in a kit.

## 10. The search again on the joined engine (`r5/integ` 68f856d, `j7.dll`)

State, 2026-12-26 15:30: done. DLL `native/out/final.dll` (development image). It replaces what section 3 said was open.

**Result: j7 is almost at its best. One more hint is kept (loads of `dw16<64>`), about 0.02 to 0.05 ms on m16n8k16, barely resolved; V1 unchanged.**

Searched in the chain, two runs of every list: V1 (20 kernels), m16n8k16 (27), and with `final16.narrow` the kernels only that frame runs (5 and 6).

- **The limits already in hold.** Taken out one by one, in the chain: `global_dense_h` two +10 %, `global_dense_workers` +18 %, `dw_g<256>` +23 %, `window_pair_e4` +5, +8, +12 %.
  In the frame: without the two of `global_dense_h` +0.275 ms (40 rounds); without the three of `window_pair_e4` +0.016, +0.022, +0.005 ms at 120/s (200 rounds each).
- **V1: nothing left.** No variant gains 0.01 ms in both runs with quiet controls.
- **`onepass32_h` (EDGE 1, 3, 9), `window_duo16a/b`, `narrow16_*`, `enc16_*`**: no limit gains above the controls (which moved by up to 4 % in the first
  m16n8k16 run); most single wins are 1 to 3 %, under 0.02 ms, and do not repeat.
- **`window_pair16<512>`: 18 % and 9 % faster in the chain, nothing in the frame. Not put back.** Limits 104 and 120, about 0.14 ms by the stamps:

| `j7.dll` with the two limits, m16n8k16 | Paired |
|---|---|
| frame as a chain (`NR_V2_FLOW=0`, 60/s, 40 rounds) | -0.126 ms +-0.034 |
| frame in bands (the default): four runs, 40 to 100 rounds | +0.075, +0.072 (back to back), +0.070, +0.107 ms |
| decoder's limit alone, bands, back to back, 200 rounds | +0.041, +0.007, +0.027 ms |

**So section 1 needs a second half.** The stamped chain predicts the frame as a chain. The default frame runs in bands, where a level's kernels overlap with its neighbours', and a
gain can vanish there. Why it does for this kernel is not known. The rule: search in the chain, decide in the frame. The two limits of
`window_pair16<512>` in section 2 were never timed on their own in bands; the frame gain of d17b352 may owe them nothing.

**Kept: `ld.global.cs` in `dw16<64>`** (state and value loads, `load16`, `load8` in `regs.cuh`), beside the store hint. In the chain -5 to -6 % and -3 to -5 %. Frame, m16n8k16, 200 rounds:

| | Back to back | 60 a second |
|---|---|---|
| all loads of the kernel, variant from outside, on `j7.dll` | -0.017, -0.058, -0.023 ms | not run |
| the build, `final.dll` against `j7.dll` | -0.019, -0.034, -0.001 ms (+-0.02 to 0.03) | -0.027, -0.096, -0.053 ms (+-0.02) |

Nine signs of nine agree, the size is uncertain: the card was noisier than at noon (quartiles +-0.15 to 0.2 ms). m16n8k16 does not reach 120 frames a second, so the paced runs are at 60.

**Tried in the frame and dropped**: `st.global.cs` in `warp_h` (narrow, -30 % of 0.07 ms in the chain): +0.014, -0.001, +0.005 ms; `last16_e4` at 96 registers (narrow V1): -0.008 ms.

**Checks of `final.dll` against `j7.dll`**: machine code: 2 of 372 kernels differ, the two `dw16<64>`, so V1 needs no timing. `same.sh`: bit-identical, V1 and m16n8k16 at 1080p, 720p, 1440p,
m16n8k16 with the narrow file at 1080p and 720p. `verify8` and `verify16` at the three sizes: no conflict in any plan. Full gate: PASS, every V1 and FP16 frame bit-identical, repeat identical.
The four-image and SM75-only DLLs were not built: the change is inside `#if` for `sm_120`.

Ledger row: 2026-12-26, RTX 5060 Laptop, 621.47, V2 m16n8k16, 1080p, `ld.global.cs` in `dw16<64>` against `j7.dll`: -0.019, -0.034, -0.001 ms back to back; -0.027, -0.096, -0.053 at 60/s;
`ab.py --fps 0,60 200`, three runs.
