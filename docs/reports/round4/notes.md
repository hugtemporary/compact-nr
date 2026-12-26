# Notes between tracks, for the integrator

- **2026-12-23, `global` for `flow`: an idle side leaf removes the 0.17 ms stall.** A one-CTA kernel that does nothing, hung
  on a node of the captured chain as a leaf nothing depends on. Reported by the track: stage-only bench 1.66 to 1.48 ms; whole
  frame at 1080p, leaf after every 5th node, -0.193 and -0.141 ms (`ab.py`, 40 rounds); every 7, 10, 20 or 33 nodes: no gain.
  Position rule and cause unknown, scan under way. Code: `global/native/side.cuh`, called in `warm` before
  `cudaGraphInstantiate` (`NR_SIDE=5`). Same 0.17 ms as the segmented or banded graph of `flow`: **the two do not add
  up**; measure one against the other, and both together, at the merge.
- `ab.py` with 8 engines at once overflows the 8 GB card into paging (frames of 250 to 460 ms): 3 or 4 at most.
- **2026-12-23, `prune` for `edges`, `half`, `mid`: `first`, encoder.0.0 and encoder.0.1 in a 16-channel state.** Interim, not in
  the engine. Stand-alone bench, random weights: 0.871 to 0.359, 0.245 to 0.100, 0.273 to 0.116 ms. Emulator, least-squares
  fit, 40 unseen pictures: MSE against FP16 x0.40 of the shipped FP8 on real frames, x0.74 on synthetic ones, **with the new
  weights not yet rounded to E4M3**, so the ratio is optimistic. Signed shift on the synthetic set -0.44 to -1.47 codes: beyond
  the gate's +0.15 code as it stands. It replaces the kernels `edges` (`first`) and `half` (encoder pair) tune, and changes the
  readers of these states: the skip in `last`, the merge in decoder.0.0, the down linear in `window_pair_e4<64>`. `last` and the
  decoder pair keep 32 channels, so the work of `edges` and `half` there stands either way. Keep both as switches; it changes
  the network (blocks refitted), so whether it ships is the user's decision, with pictures.
- **2026-12-23, `half` for `edges`, `mid`, `global`** (interim: both pairs fused in `half/native/duo32.cuh`, frame at 1080p -0.232,
  -0.244, -0.216 ms paired, stand-alone output bit-identical, gate not run). As reported, not re-measured by me:
  1. A global load that misses L1 holds back every later shared-memory load of the same warp, about 600 clocks
     (`half/bench/order2.cu`). `tex1Dfetch<uint4>` on a linear texture and `cp.async` do not. Worth 0 to 5 % in that kernel.
  2. `e4quad` (`duo32.cuh`): both E4M3 conversions into `:h` registers and `mov.b32 %0, {%1, %2}`; the PRMT disappears, same
     bits, 28 instructions fewer per 40 MMAs. 0.4 % on `onepass32_e4`, within noise.
  3. Rows g and g + 8 of a lane as adjacent pixels 2g and 2g + 1: the convolution reads 2 neighbours per lane instead of 4,
     pooling needs no shuffle, same bits. 0.01 ms (encoder pair), 0.02 ms (decoder pair) in the bench (`half/bench/duo_v4.cuh`).
- **2026-12-23 19:13, `flow` is finished** (`flow/REPORT.md`): banded graph, about -0.7 ms at 1080p, bit-identical, full gate PASS.
  Merge order: `flow` first, then every other gain re-measured with `NR_FLOW` on (tails it already hides will not pay twice).
  A new or changed kernel must be registered in `flow.cuh` (`read`, `need`, `first_needed`, `cut`, `launch_of`) and accept a first
  row; the log must say how many kernels run in bands (24 today); then rerun `flow/probe/verify.cpp` with its access model updated.
  The side leaf of `global` targets the same 0.17 ms stall, which the bands rarely show: expect nothing on top.
- `tools/bench/ab.py` leaves private copies `native/out/_ab*_<pid>.dll` when it is interrupted: clean them once all tracks are done.
- **2026-12-23 19:52 to 19:56, second orphaned GPU lock**: `mid` killed its bench queue at 19:53:12 (`taskkill /T /F`) while a job of
  it held the lock. No live holder found (every `gpu.sh` in its sleep, every Python job polling); removed by the main session.
- 2026-12-23 20:06:40 to 20:10, third orphaned lock: a gate run of `prune` (p5.dll) died after taking it; removed by the main session.
- **2026-12-23 20:28: the account's 5-hour usage limit stopped the agents** of `global`, `edges`, `mid`, `prune`, `quant` (20:28:10 to
  20:29:11; `half` at its next request). Resets at 21:30. `flow` had finished. Sandboxes and background jobs are intact. State then:
  - `global`: final.dll, full gate PASS bit-identical, -0.075 to -0.100 ms in three runs, REPORT.md being completed.
  - `half`: final.dll, full gate PASS bit-identical (fin_n), -0.39 to -0.59 ms in three runs, REPORT.md written 20:22; last switch check.
  - `edges`: e4.dll with NR_EDGE=15, full gate PASS (not bit-identical, MSE x0.99 to x1.02); e3 -0.573 ms in one run; no report.
  - `mid`: l2.dll, quick gate PASS bit-identical, -0.346 ms in one run; strip and texture variants under test; no report.
  - `prune`: d50.narrow one rule short in the quick gate (luma 0-32: 0.34 code against 0.30 allowed); full-sample fit f64 with the full
    gate launched at 20:28 (`prune/work/g_f64.txt`); c1/c2 -1.2 to -1.4 ms on the frame; no report.
  - `quant`: narrower network in training since 20:18, no gate PASS; no report.
- **2026-12-23 20:33, `half` is finished** (`half/REPORT.md`): both level-0 pairs fused (`duo32_e4`, `NR_DUO`), bit-identical, full gate PASS,
  -0.34 to -0.58 ms at 1080p in seven runs (count on 0.34). For the merge: `states_[0]` and `up_scratch_` of level 0 are in fragment order;
  `dw_g` has a new template parameter `FM`; two kernels to register in `flow.cuh` (first row, two rows of reach, texture arguments);
  at most 168 registers.
- **2026-12-23 21:12:54: a game (a game) runs on the card, started by the user: leave it alone.** Every frame or node timing taken from
  then until its end is void, whatever the track; end time to be added here. Gates and bit comparisons stay valid, only slower.
  `edges`: final.dll (NR_EDGE=7 by default) full gate PASS, 154 of 154 frames identical (reported by the track); three timings missing.
- **The game was closed by 22:00:27**: timings started after that count again; anything measured from 21:12:54 to 22:00:27 is void.
- **2026-12-23 22:20, `prune` is finished** (`prune/REPORT.md`): `first`, encoder.0.*, `last` in 16 channels, -1.36, -1.15, -1.27 ms at 1080p. Full gate
  WORSE on the synthetic set only (x1.24, bright pixels -1.44 codes); the six real-picture sets PASS (x0.34 to x0.66). It replaces `first`/`last`
  of `edges` and the encoder pair of `half`. Off unless `NR_NARROW` or `<weights>.narrow` exists. The user decides.
- **2026-12-23 22:41, `mid` is finished** (`mid/REPORT.md`): `level_e4` (256, 512; one cooperative launch per direction) and `dw_b` (64, 128). -0.51, -0.40,
  -0.32 ms alone; -0.17, -0.12, -0.15 ms on top of `flow`; bit-identical, full gate PASS. In `flow.cuh`: `level_e4` whole with
  `cuGraphKernelNodeCopyAttributes`; `dw_b` as DEPTHWISE (ready in `mid/merge/`). Clash with `half`: `dw_b` writes the 64-channel up linear in
  natural order, `half`'s decoder pair reads it in fragment order.
- `edges` on top of `flow` (`edges/flow/native`, fe.dll): full gate PASS bit-identical, -0.40, -0.40, -0.46 ms against `flow` alone.
- `global` on top of `flow` (`global/withflow`): -0.12, -0.10, -0.04 ms; the pair against the base -0.71, -0.78, -0.75 ms.
- 2026-12-23 23:21, `quant` is finished: defaults worth about 0.05 ms and void once `edges` and `half` are in; tuned files WORSE. Not merged. One unexplained non-identical frame (at most 9 codes) in a 20:35 run of its build h9: watch for it.
- **2026-12-23, `edges`: a rare non-identical frame can be the test's fault.** `cuMemcpyHtoD` just before `nr_enqueue` may still be on its way when the
  engine's stream starts reading: 58 (base) and 63 (edges) wrong frames of 6000 at 640x360; 0 with `cuCtxSynchronize` after the copy
  (`edges/exp/upload.py`). `native/smoke.py` uploads that way. Likely cause of the odd frame `quant` saw at 20:35. To fix in the shared tools.
- 2026-12-23 23:36, `edges` is finished: -0.601, -0.560, -0.563 ms alone, NR_EDGE=7, full gate PASS bit-identical. All tracks closed; only the integrator uses the card now.
