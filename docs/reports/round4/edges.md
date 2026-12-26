# Round 4 report: features, `first`, `last`, compose (track `edges`)

2026-12-23. Sandbox `swarm/r4/edges/`. Base: `native/out/compact_nr.dll` (sha a864906076b2). RTX 5060 Laptop GPU, driver 621.47, DWConv
model with `.qcal` and `.gcal`, V1 FP8 path, 1920x1080 unless stated, every GPU command under the lock. The machine was shared with
six other tracks (compilations included): absolute times move by up to 1 ms, so the claims are paired differences. A game ran on the card
from 21:12:54 to about 22:00; no timing below was taken in that interval.

## Result

**0.57 ms less at 1080p, output bit-identical.** The two full-resolution blocks have new kernels, and the compose runs inside `last`.
Default `NR_EDGE=7`; `NR_EDGE=0` is the base's path.

| `tools/bench/ab.py`, paired difference to the base | `NR_EDGE=7` (default, bit-identical) | `NR_EDGE=15` (not identical) |
|---|---|---|
| 1080p, `final.dll` as delivered, three runs of 60 rounds (22:34, 22:46, 22:48) | **-0.601, -0.560, -0.563 ms** (medians 8.196, 8.062, 8.108 to 7.529, 7.484, 7.576) | -0.600 ms (first run only) |
| 1080p, the same kernels, build before the texture fix of section 4 (22:00 to 22:19) | -0.684, -0.485, -0.635, -0.573 ms | -0.655, -0.565, -0.718 ms |
| 720p, one run (that build) | -0.217 ms (4.298 to 4.056) | -0.289 ms |
| 1440p, one run of 40 rounds (that build) | -0.799 ms (13.466 to 12.597) | not timed |
| `NR_EDGE=0` against the base, 1080p (that build) | -0.006 ms | |

The median of the seven runs at 1080p is -0.573 ms.

**On top of the banded graph of `flow` it is worth 0.40 ms** (merge copy `edges/flow/native/out/fe.dll` against `flow/native/out/final.dll`, three
runs: -0.395, -0.403, -0.460 ms). Both together against the base: -1.16, -1.11, -1.19 ms (differences of the paired medians of the same runs).

Node times (`swarm/r4/tools/nodes.py`, three runs, minimum / median, ms; no history in this probe, so the features kernel does not warp):

| Node | Base | New |
|---|---|---|
| features | 0.199 / 0.200 | 0.197 / 0.200 |
| `first` | 0.874 / 0.880 | 0.695 / 0.697 |
| `last` | 0.755 / 0.758 | 0.643 / 0.651, compose included |
| compose | 0.201 / 0.203 | none |
| sum of all nodes | 6.902 / 7.013 | 6.401 / 6.547 |

## What each bit of `NR_EDGE` is

`NR_EDGE` is a mask, read when the engine is created (from the environment the DLL got when it was loaded). The bits are independent; run and
compared: 0, 1, 2, 4, 7 and 15 at several sizes, 3, 5 and 6 at 640x360.

| Bit | What it replaces | Output | Nodes (minimum) | Frame at 1080p, this bit alone, two runs | Bench, kernels alone (20:27) |
|---|---|---|---|---|---|
| 1 | `features16` by `features16_edge<false>` (`feat32.cuh`) | bit-identical | -0.002 ms (no warp in this probe) | -0.013, -0.056 ms (inside the noise) | 0.362 to 0.338 ms |
| 2 | `first` (`onepass32_e4` MODE 3) by `first32_e4` (`edges32.cuh`) | bit-identical | **-0.179 ms** | -0.127, -0.208 ms | 1.090 to 0.750 ms |
| 4 | `last` (`onepass32_e4` MODE 1) and `compose4` by the one kernel `last32_e4` | bit-identical | **-0.313 ms** | -0.212, -0.262 ms | 0.969 + 0.244 to 0.753 ms |
| 8 | bit 1's kernel in its approximate form, `features16_edge<true>` | **not identical**: single pixels off by 11 to 17 codes at most, MSE 1.2e-5 to 2.1e-5 against the base's FP8 | not timed | 15 against 7 in four runs: +0.029, -0.080, -0.083, +0.001 ms | 0.338 to 0.318 ms |

The runs of the single bits have four engines and wide quartiles (up to 0.6 ms apart): use them for the order of size only; the nodes separate the bits better. The bench runs each kernel
four times back to back on a warm card, with history, so its times are above the node times.

**My advice: merge 7 and leave 8 off.** Bit 8 passes the gate, but its gain (0.03 ms on average at 1080p, not resolved; 0.07 at 720p) does not pay for an output that changes.

## 1. What was done

`first` and `last` spent their time on shared-memory loads and on waiting for global reads, not on MMAs. Measured with stand-alone
loops (`bench/ub2.cu`, `ub3.cu`, four warps, 2.43 GHz): an MMA keeps the tensor unit for 16 cycles; 6 FP16 operations and 2 conversions
to E4M3 beside it cost nothing visible (17.6 cycles an MMA); one shared-memory load beside it costs 5 to 6 cycles whatever its width
(22.9 with a 64-bit load, 23.1 with a 128-bit one). So the number of loads is what counts. The two kernels were rewritten on that
basis (`edges32.cuh`), same MMAs (`m16n8k32` E4M3, FP16 accumulation), same tables, same layouts in global memory:

1. Weight tables in shared memory as pairs of MMAs: one 16-byte load feeds two MMAs. This also frees the 32 registers that held the
   expand weights.
2. The 3x3 depthwise convolution is a scatter over two unfinished sums in registers: a lane reads 2 neighbours a step from shared
   memory instead of 18 pixels. The additions keep the gather's order, so the result is the same bit for bit.
3. Rows g and g + 8 of a lane are the neighbouring pixels 2g and 2g + 1, and both conversions to E4M3 are chained in one register (both
   found by `half`): the pooling pair and the merge's interpolation need no exchange.
4. Rows are read ahead by texture fetch (`tex1Dfetch` on a linear texture) or `cp.async`; a plain load that misses the L1 holds back
   every later shared load of its warp (found by `half`).
5. The compose runs inside `last`, on the lanes that hold the head's result. In the old layout this cost more than it saved
   (`NR_ONEPASS_COMPOSE`, round 3); with 1 to 4 it removes the `compose4` launch and the 16.7 MB head field.
6. The feature build has the library's logarithm, root, sine, cosine and divisions written out without the branches for arguments that
   cannot occur (`feat32.cuh`), same polynomials, same bits.

Registers and spills (`-Xptxas -v`, SM120): `first32_e4` 126, `last32_e4` 128, `features16_edge` 44 (exact) and 48 (fast); no spills.
Shared memory 19.3 and 19.9 KB a CTA: four CTAs of four warps per SM, as before.

## 2. Edits by file

| File | Edit |
|---|---|
| `edges32.cuh` | new: `first32_e4<4>`, `last32_e4<4>` and their helpers |
| `feat32.cuh` | new: `features16_edge<FAST>` |
| **outside the track:** `engine.cu` | made by `exp/e1.py` from the base's file, byte-preserving: the two includes; `EngineResources::texture` (linear textures, made once per address, destroyed with the engine); the constructor reads `NR_EDGE`; `enqueue` refuses picture addresses or pitches that are not multiples of 4 bytes while `NR_EDGE` is not 0; `initialize` builds `edge_taps_` (the depthwise taps of `first` times the value rows' inverse scale); `network` launches the three kernels; members `edge_`, `edge_taps_` |

`onepass32.cuh`, `features16.cuh` and `resample.cuh` are the base's, untouched: `NR_EDGE=0` runs them. `build.ps1` differs only in not
copying the cuBLAS runtime into the sandbox: do not merge it.

When the path is taken: bits 2 and 4 need one E4M3 term per block weight (a `.qcal` file), the E4M3 skip in fragment order and the folded
lift / head, which is the default path with the shipped weights; otherwise the base's kernels run. Bit 4 also needs
`NR_ONEPASS_COMPOSE=0` (default). Bits 1 and 8 need a padding smaller than the picture. V1 only: the FP16 path and the SM75 image are
the base's.

`apply_params` (live parameters): nothing to add. The gains and the lift table are read from device memory, noise, blend cap and
intensity from the frame slot, as before; `edge_taps_` is a weight and does not change.

## 3. For `flow.cuh`: how to cut these kernels into bands of rows

All three take a first row (or first CTA); 0 is today's launch. Below, E is the first row behind the launch, `row0` + grid y * `band`. Tested lines are in `exp/flow_edges.py`, which makes a merged
`engine.cu` and `flow.cuh` from the two sandboxes (`python exp/flow_edges.py ../flow/native flow/native`, then copy `edges32.cuh` and `feat32.cuh`
in; the merge copy is `edges/flow/native/`).

| | `features16_edge<FAST>` | `first32_e4<4>` | `last32_e4<4>` |
|---|---|---|---|
| Kind in `flow.cuh` | `FEATURES`, **nothing to change**: same argument list as `features16` with `start`, and the name contains `features16` | `LIFT` | `HEAD`; it is `HEAD` and `COMPOSE` in one, so no `COMPOSE` node follows |
| Arguments | 7: slot, Geometry, Conditioning (unused), history, warped, output, **6: `start`** (first CTA) | 9: field (texture), skip, pooled, 3: width, 4: height, **5: `row0`**, **6: `band`**, Block32, Taps32 | 10: skip (texture), low (texture), 2: width, 3: height, **4: `row0`**, **5: `band`**, Block32, skip gain, up gain, Compose32 |
| Launch shape | 256 threads, one pixel each, `(w h + 255) / 256` CTAs in one dimension | 128 threads; grid x `(w + 59) / 60` strips, grid y `h / band` rounded up | 128 threads; grid x `(w + 61) / 62` strips, grid y picture height / `band` rounded up |
| Rows written by a launch | pixels `start * 256` onward | rows [`row0`, E) of the skip, half of them of the pooled state | the same rows of picture and history, none past the picture's height |
| Rows read | history: anywhere (motion); picture and motion field | field rows `row0` - 1 to E, both included | skip rows `row0` - 1 to E; low rows (`row0` - 2) >> 1 to E / 2, all included; warped history and picture: its own rows |
| `need()` / `first_needed()` | as today | the lines of `LIFT` hold | the lines of `HEAD` hold |
| Constraint | none | `row0` and `band` even | `row0` and `band` even |

- `read`, `launch_of`: the row and band arguments sit elsewhere than in `onepass32_e4`, and `row0` is an argument of its own, not packed above
  `order`. `flow_edges.py` adds three fields to `Kernel` (`row_at`, `band_at`, `packed`) for that.
- `flow_replay` must list the signatures `{"first32_e4", sizes_of(first32_e4<4>)}` and `{"last32_e4", sizes_of(last32_e4<4>)}`. Without them both
  kernels stay whole: right output, no bands at the two ends of the frame. The log's count is **23** kernels in bands instead of 24, because the
  compose is gone (22 or less: something is not registered).
- Both kernels read one row ahead of what they use: field or skip row E + 1 and low row E / 2 + 1 may be fetched before they are written. The
  values are dropped (the loop ends before it reads them), so this is no dependency; a checker that models raw loads would report it.
- Texture arguments: `verify.cpp` gets the address with `cuTexObjectGetResourceDesc`; the version for these kernels is `edges/flow/probe/verify.cpp`.
- `separate()` moves buffers by rewriting pointers. It never touches the field, the skip or the low state of `last`. **If another track moves
  `states_[0]` or `full_`, the texture objects must be made again for the new address.**
- With `half`'s fused pairs: `last32_e4` wants the low state as FP16 [h/2][w/2][32] in fragment order (what decoder.0.1 writes today), and `first32_e4` leaves the
  pooled state in that same format and order.

**Tested** in the merge copy (`edges/flow/native/`, `flow` + `edges` with those lines): the log says "66 kernels, 23 of them in up to 6 bands of rows: 171 launches"; race
check with the access model of the new kernels, 66 plans at each of 1920x1080, 1366x768, 1280x720 and 2560x1440: no conflict (`exp/flowcheck.txt`); full gate PASS, 154 of 154 frames
bit-identical to the base (`exp/gate_flow.txt`), and the quick gate again after the texture fix (`exp/gate_flow_quick.txt`). Timing: see "Result". Band counts and rows per band are `flow`'s,
not tuned again for these kernels.

## 4. Quality

**Default (`NR_EDGE=7`), full gate on `final.dll` (sha 786ea57d6971): PASS**, 154 of 154 frames bit-identical to the base's FP8 on all seven sets,
mean MSE ratio 1.00 on every set, second run identical, FP16 path identical (`exp/gate_final.txt`).

`NR_EDGE=15`, full gate: PASS (`exp/gate_final_15.txt`). Mean MSE against FP16, new / base: seq-004102 1.51e-4 / 1.49e-4 (x1.01), seq-003135 7.55e-5 / 7.60e-5
(x0.99), six 1.60e-4 / 1.59e-4 (x1.01), synth 1.26e-4 / 1.25e-4 (x1.01), six-720 1.48e-4 / 1.45e-4 (x1.02), six-1440 1.66e-4 / 1.65e-4 (x1.01), six-1366
1.45e-4 / 1.45e-4 (x1.00). No frame is bit-identical.

What the gate does not cover, `exp/contract.py`: ten frames each at 1920x1080, 1366x768, 1280x720, 640x360, 2560x1440, 1080x1920 and 200x120, with random motion
(40 pixels standard deviation) and motion that leaves the picture, a full-size motion field, intensity 0.5 and 1.5, all live parameters changed and reset, frames without
motion, resets, padded pitches and random alpha. `final.dll` with `NR_EDGE=7` and with `NR_EDGE=0`: bit-identical to the base in all 70 frames (`exp/contract.txt`). Bits 1, 2 and 4
alone: bit-identical at 1920x1080, 1366x768 and 2560x1440 (`exp/bits.txt`).

The four-image and the SM75-only builds (`final_full.dll`, `final_sm75.dll`, built from the final sources), on the frames of `contract.py`: bit-identical to the base's DLLs (FP8 and `NR_FP16=1` at 1080p, SM75-only at 720p; `exp/images.txt`).

**A fault found and fixed while closing**: with bit 4 and without bit 2 (`NR_EDGE=4`, 5) the engine could not be created ("create texture: operation not permitted when stream is capturing").
`onepass32` swaps two buffers at every call; `first` then calls it once a pass and `last` no more, so the captured pass met an address the warm-up pass had not made a texture for. `EngineResources::texture` now
creates it in the relaxed capture mode (`cudaThreadExchangeStreamCaptureMode`, documented in `cuda_runtime_api.h`). **`half` has a `texture` function without this guard**: keep
this track's version at the merge, or a changed number of swaps can stop the engine at creation.

**A trap in the tests, not in the engine.** While closing, single frames of `contract.py` differed from the base now and then (3 of about 110 runs of ten frames, `NR_EDGE=3` and 7). Cause, measured with
`exp/upload.py` (six engines in lockstep, 640x360, 6000 frames, `exp/upload.txt`): `cuMemcpyHtoD` from ordinary memory may return before the copy has landed, and the engine reads on
its own stream.

| Frames reach the card | base DLL | `final.dll` |
|---|---|---|
| uploaded just before `nr_enqueue` | 58 wrong frames | 63 wrong frames |
| the same with `cuCtxSynchronize` after the copy | 0 | 0 |
| on the card before the start | 0 | 0 |

`contract.py` now synchronizes; the 70-frame result above is from after that. The other checks predate it: the trap can show a difference that is not there, not hide one. **`native/smoke.py`, `tools/quality/gate.py`, `tools/replay/replay.py` and `tools/run_frame.py` upload without it**: a gate can report a
frame as different that is not. None did in this track's gates. Not changed here (shared files).

## 5. Tried and dropped

Bench: the four kernels of the frame's two ends on captured inputs, `bench/`, 1080p, paired difference of the sequence to the base; the quoted
reference is the kept variant in the same run.

| What | Numbers (kept variant in the same run) |
|---|---|
| Features folded into `first` (removes the 33 MB field) | -0.592, -0.633 against -0.751 ms: 0.12 to 0.16 ms worse; its first form also spilled 16 bytes |
| Compose into `last` in the old layout | -0.04 to +0.26 ms, four variants in two runs; it pays only with the new loads and layout |
| Noise and warped history as two fields | -0.140 against -0.137 ms: nothing |
| Upper bound of keeping the fields in the L2 (reads wrapped into a small region) | field -0.519, history -0.527, skip -0.483, all -0.429 against -0.589 ms: **DRAM traffic does not bound these kernels**, the lead of the smaller field is dead |
| Eight warps a CTA | -0.162 against -0.393 ms |
| 1, 2 or 3 CTAs an SM instead of 4 | +0.05 ms with three, +0.25 with two (`last`); one CTA is far worse |
| Band heights 48, 108, 144 rows | -0.708 (48), -0.728 (144) against -0.784 ms; 108 worse in an earlier run |
| Taps of `last` by value (as in `first`) | -0.478 against -0.784 ms: spills 28 bytes at 128 registers |
| Plain loads instead of textures / of `cp.async` / of both | -0.573 / -0.737 / -0.412 against -0.724 ms: the texture reads are worth 0.15 ms |
| Features in tiles of 32x4, 64x4, 32x8 pixels, register caps 32 and 40 | -0.779 to -0.832 against -0.826 ms: noise |

## 6. What remains (estimates)

- `first` runs at 0.70 ms and `last` at 0.65 ms (measured, hot nodes). At 17.6 cycles an MMA, the rate of the mix without shared loads, its 6.7 million MMAs would take about 0.5 ms at 2.2 GHz: a bound, not a plan.
- The features kernel runs alone for 0.2 ms (0.3 to 0.4 with history) while the tensor units idle; folding it into `first` was refuted here, bands beside `first` by `flow`.
- `prune`'s 16-channel state replaces `first` and changes the skip that `last` reads. `first32_e4` would then go; `last32_e4` stays.

## 7. Not verified

In game; a quiet machine (the three runs had other tracks' compilations beside them); any other card: the `sm_89` image compiles and has not run; 4K; picture
addresses or pitches that are not multiples of 4 (refused with an error while `NR_EDGE` is not 0, accepted by the base; the engine's own Direct3D bridge aligns its pitches to 256);
the bench findings on the card's pipes on another architecture.

Documentation used: `cuda_runtime_api.h` of toolkit 13.5 (capture mode, texture objects in graphs). No web source was used in this track.

## 8. Reproduce

    python swarm/r4/edges/exp/e1.py                                   # engine.cu of the sandbox from the base's
    sh swarm/r4/tools/build.sh edges final.dll -Xptxas -v             # FULL=1 / SM75=1 for the other two
    sh swarm/r4/edges/exp/final.sh; sh swarm/r4/edges/exp/bits.sh  # timings (they take the lock themselves)
    sh swarm/r4/edges/exp/contract.sh; sh swarm/r4/edges/exp/images.sh
    python swarm/r4/edges/exp/upload.py 640 360 6000 <dll>:resident <dll>:upload <dll>:synced
    python swarm/r4/edges/exp/flow_edges.py swarm/r4/flow/native swarm/r4/edges/flow/native   # then build "edges/flow", exp/flowcheck.sh, exp/flowtime.sh

`native/out/`: `final.dll` (development build, to merge), `final_full.dll` (four images), `final_sm75.dll`. The cuBLAS files there are hard links to those in
`native/out/`. `edges/flow/`: the merge copy with `flow`, its DLL and its race checker. `bench/`, `bench2/`: the stand-alone benches (`br.sh`, `run_edge.inc`).

## 9. Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | native, V1 FP8, `compact_nr.dll` (base of round 4) | DWConv, `.qcal` | A, native | 1920x1080 | 8.196, 8.062, 8.108 ms | `ab.py` 60 rounds, three runs, two or three engines interleaved, machine shared | swarm/r4/edges |
| 2026-12-23 | native, V1 FP8, edge kernels (`NR_EDGE=7`), development build | DWConv, `.qcal` | A, native | 1920x1080 | 7.529, 7.484, 7.576 ms | same runs; paired -0.601, -0.560, -0.563 ms; bit-identical | swarm/r4/edges |
| 2026-12-23 | the same with the approximate features (`NR_EDGE=15`) | DWConv, `.qcal` | A, native | 1920x1080 | 7.598, 7.561, 7.533, 7.495 ms | `ab.py` 60 rounds, four runs with three engines; paired -0.655, -0.565, -0.718, -0.600 ms; not identical, full gate PASS | swarm/r4/edges |
| 2026-12-23 | base and `NR_EDGE=7`, one run | DWConv, `.qcal` | A, native | 1280x720 | 4.298, 4.056 ms | `ab.py` 60 rounds; paired -0.217 ms | swarm/r4/edges |
| 2026-12-23 | base and `NR_EDGE=7`, one run | DWConv, `.qcal` | A, native | 2560x1440 | 13.466, 12.597 ms | `ab.py` 40 rounds; paired -0.799 ms | swarm/r4/edges |
| 2026-12-23 | banded graph (`NR_FLOW=6`) without and with the edge kernels | DWConv, `.qcal` | A, native | 1920x1080 | 7.359, 7.280, 7.261 to 7.028, 6.909, 6.809 ms | `ab.py` 60 rounds, three runs; paired -0.395, -0.403, -0.460 ms; bit-identical | swarm/r4/edges |
