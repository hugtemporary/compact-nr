# Round 3 report: global blocks (1024 channels)

Track `global`, round 3, 2026-12-22. Sandbox: `swarm/r3/global/`. Base: `native/` as it stood (`native/out/compact_nr.dll`).
All numbers: RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 32 MB L2), driver 621.47, DWConv model with `.qcal` and `.gcal`,
V1 FP8 path, 1920x1080 (540 global tokens) unless stated, every GPU command through `tools/gpu.sh`.
**The card was shared by seven tracks all day: whole-frame timings moved by 0.3 to 1 ms between minutes.** The
numbers this report relies on are differences taken inside one process (graphs launched in alternation); where
only a whole-frame comparison exists, the spread is printed.

## Result

1. **The bench-to-graph gap does not exist.** It was two measurement artefacts, both found and reproduced:
   - `NR_NODES=1` overstated every node of 0.03 to 0.14 ms by 0.011 ms, because any submission that keeps this
     card busy for more than about 0.6 ms loses 0.17 ms once (below, "The 0.17 ms stall"), and the node timer
     subtracts a chain of 4 copies (shorter than that) from a chain of 20 (longer). 24 of the 40 global nodes
     are in that range: **the stage is 1.45 ms, not 1.70 ms**. The same error is in the other stages' rows of
     NATIVE §N11: the 67 nodes sum to 7.30 ms, not 7.62 to 7.67.
   - The round-two bench timed stream launches with the host clock and subtracted an empty-kernel time of
     0.010 ms, which is the host's submission time, not the card's (inside a graph the fixed part of a launch is
     0.003 ms). Timed the same way (graphs, events), bench and engine agree: 8 blocks in frame order 1.48 to
     1.52 ms in the bench (random operands), 1.53 to 1.61 ms in the engine.
   Clock or power state, the neighbouring nodes, the node order and the number of nodes were each measured and
   ruled out as a cause (table below).
2. **One real loss found and removed: contract was unevenly spread over the SMs.** The card deals the CTAs of a
   launch to its 26 SMs one at a time in a fixed round and never moves them. Contract was 96 two-warp CTAs: 18 SMs
   got four and 8 got three, and the fullest SM carried 14.7 % more row tiles than the mean. Launched as 104 nearly
   equal jobs ordered so that every SM gets the same work (a job table), contract goes from **0.0562 to 0.0517 ms**
   per launch in the bench (three quiet runs: 0.0562/0.0517, 0.0563/0.0517, 0.0561/0.0516) and from 0.0584, 0.0593
   to 0.0539, 0.0543 ms in the engine's graph. **Stage: about 0.035 ms off, output bit-identical.**
3. **The rest is the floor of this kernel family on this card**, with the cause of each part measured:
   MMAs at the card's peak 0.99 ms; fixed part of 43 launches 0.13 ms; operand loads 0.24 ms (weights 0.14, A
   operand 0.10); epilogues and the attention's FP16 instructions about 0.10 ms. The two redesigns that could
   remove the load part were built and measured slower (staged operands in SM-sized CTAs: expand 0.0548 against
   0.0502 ms, contract and project two times slower).

| 1080p | Base | This copy |
|---|---|---|
| Global stage, 40 block nodes + 3 boundary nodes, each node alone in a graph, corrected timer | 1.452 ms | 1.406 ms |
| The same by the timer of `native/nodes.cuh` (wrong, for reference to §N11's 1.70 + 0.04) | 1.726 ms | n/a |
| Contract, per launch, engine graph (chain of the eight) | 0.0584, 0.0593 ms | 0.0539, 0.0543 ms |
| Eight blocks in frame order, engine graph (same DLL, `NR_GLOBAL_JOBS=0` against default, two pairs) | 1.624, 1.575 ms | 1.542, 1.550 ms |
| Eight blocks in frame order, bench, quiet run | 1.476 ms | 1.438 ms |
| Frame, same DLL with `NR_GLOBAL_JOBS=0` against default, interleaved in one process, four runs | +0.031, +0.033, +0.010, +0.047 ms | reference |
| Frame, four-image DLLs, three settings interleaved in one process, 80 rounds, three runs with the order changed | 8.773, 8.659, 8.512 ms | 8.753, 8.568, 8.455 ms (-0.021, -0.091, -0.057) |
| Frame, `smoke.py` 24 frames, four-image DLLs, back to back (base, new, base, new) | 7.925, 7.908 ms | 7.884, 7.895 ms |

On whole frames the new DLL was the fastest of the three settings in each of the last three interleaved runs and
in both back-to-back pairs, by 0.02 to 0.09 ms, but the quartiles of those runs are 0.3 to 0.7 ms wide: the claim
is the 0.035 ms measured on the stage, not the frame differences. All readings are in "Whole-frame timings".
1280x720: no change (4.35, 4.30 ms base; 4.37, 4.37 ms new, back to back; the job table there is 52 CTAs against
48). 2560x1440: no change by construction (the table is not used when an SM cannot hold its share at once;
13.73, 13.15 ms base; 13.64, 13.18 ms new).

Per node, 1080p, ms (each node alone in a graph; base with both timers, same DLL, same hold of the lock):

| Node | Base, timer of `native/` | Base, corrected timer | This copy, corrected timer |
|---|---|---|---|
| expand 1024 -> 4096 (8) | 0.0599 | 0.0484 | 0.0471 |
| contract 4096 -> 1024 (8) | 0.0663 | 0.0543 | 0.0488 |
| qkv 1024 -> 3072 (8) | 0.0515 | 0.0403 | 0.0388 |
| attention (8) | 0.0180 | 0.0180 | 0.0192 |
| project (8) | 0.0155 | 0.0159 | 0.0170 |
| pool, down 512 -> 1024, up 1024 -> 512 | 0.0037, 0.0164, 0.0164 | 0.0039, 0.0168, 0.0164 | 0.0039, 0.0174, 0.0172 |
| stage | 1.726 | 1.452 | 1.406 |
| all 67 nodes | 7.674 | 7.301 | 7.136 |

The third column was taken while this sandbox's four-image build was compiling (frame 8.07 ms against 7.89 and
7.95 for the other two): only its contract row is a claim; expand, qkv, attention and project are the same code
as the base (the kernels' register counts are unchanged: 80, 78, 64, 201).

## The cause of the "gap": what was measured

Tools: `native/gdiag.cuh` (new, `NR_GDIAG=<mask>`: sub-graphs built from the captured graph and timed against each
other in one process), `probe/gb.cu` (the kernels standalone, timed as graphs with events, cases round-robin),
`probe/stall.cu` (a register-only MMA kernel in graphs and stream launches).

| Candidate | Experiment | Numbers | Verdict |
|---|---|---|---|
| The bench is faster than the graph | The same kernels standalone, timed as graphs: per launch expand 0.0500 to 0.0519, contract 0.0567 to 0.0573, qkv 0.0365 to 0.0370, attention 0.0249, project 0.0204 to 0.0219; eight blocks in frame order 1.48 to 1.52 ms. Engine: 1.53 to 1.61 ms | no gap | The round-two figure "12.5 to 13 M MMA/ms in the bench" came from subtracting the bench's empty-kernel time, 0.0103 to 0.0111 ms: stream launches of an empty kernel are bound by the host. The card's fixed part of a launch is 0.003 ms |
| `NR_NODES` is right | T(n) of n copies of one expand node in one graph: 1: 0.059, 2: 0.108, 4: 0.210, 8: 0.417, **16: 0.992**, 32: 1.752, 64: 3.326, 128: 6.470 ms | slope 0.049 per node everywhere except between 8 and 16, where 0.17 ms are lost once | (T(20) - T(4)) / 16 reads 0.0605 for a node of 0.049. Same curve for qkv (step between 16 and 32), project and attention (between 32 and 64): the step comes 0.55 to 0.8 ms after the launch starts, whatever the node |
| Clock or power state at a short duty cycle | The stage as one graph launch after an idle gap of 0, 1, 2, 4, 8, 16, 30, 100 ms | median 1.79 to 1.82 ms, minimum 1.60 to 1.63 ms at every gap (two runs; a third run 1.79 to 2.17) | not a cause. (At 30 and 100 ms one run read 7 to 9 ms: another process took the card during the sleep) |
| Cache state left by the neighbouring nodes | The stage right behind the 12 nodes that precede it in the frame, against right behind itself | 1.801 against 1.805; 1.807 against 1.809; 1.796 against 1.657 ms | not a cause |
| The rest of the frame | Frame with and without the stage's 43 nodes: by single launches 1.638, 1.849, 1.623 ms; by 1 against 3 copies of the frame 1.709, 1.657, 1.572 ms. The stage alone in frame order, 2 against 6 copies: 1.56 to 1.68 ms | the stage costs inside the frame what it costs alone in frame order | not a cause |
| Node order | The 40 block nodes in frame order against grouped by kind (eight expands, eight contracts, ...) | 1.689 / 1.621, 1.714 / 1.635, 1.671 / 1.607 ms | a real 0.07 ms: a kernel that follows one of its own kind finds its A operand in the SMs' L1. Not usable (the order is the data flow) |
| 40 small nodes, launch overhead | Fixed part of a launch in a graph 0.003 ms (round two, loop removed); a graph node costs 0.002 ms less than a stream launch (`stall.cu`) | 43 x 0.003 = 0.13 ms | real, and already at the floor of a launch |
| Weights cold from DRAM | Each node alone (its weights stay in L2) against the eight of a kind in rotation (32 MB) | expand 0.0484 / 0.0505, contract 0.0543 / 0.0576 | 0.002 to 0.003 ms per launch |

So in frame order the stage is 1.53 to 1.61 ms: 1.45 for the nodes one by one, 0.07 for the alternation of
kinds, 0.02 to 0.05 for cold weights.

### The 0.17 ms stall (new, affects every stage and every measurement)

`probe/stall.cu`, register-only MMA kernel, 208 one-warp CTAs:

- Extra time over the same nodes as stream launches, graphs of g nodes back to back (node 0.137 ms): g = 1, 2, 3,
  4: -0.001 to -0.008 ms; **g = 6 (0.82 ms): +0.175; g = 8: +0.168; 12 nodes as two graphs of 6: +0.340; as one
  graph of 12: +0.152**. Node 0.265 ms: g = 2 (0.53 ms) -0.003, g = 3 (0.80 ms) +0.177. Node 0.525 ms: g = 1
  +0.002, g = 2 +0.178.
- A single kernel of 1.22 ms costs 1.223 ms alone and 1.055 ms as a node of a graph of eight: one kernel that
  runs longer than the limit loses the 0.17 ms as well. Stream launches of short kernels never lose it.
- It happens once per submission: a graph of 48 nodes of 0.265 ms (12.7 ms) is +0.047 ms over 48 stream launches
  (one stall minus 0.002 ms saved per node).
- It does not depend on how the host waits (`cudaEventSynchronize` at once, after a 20 ms sleep, polling
  `cudaEventQuery`, `cudaStreamSynchronize`), on the scheduling flag of the context (auto, spin, blocking), on
  the process's D3DKMT scheduling priority class (normal, below normal, high, realtime: +0.174, +0.164, +0.174,
  +0.157 for g = 4 of the 0.27 ms node), on what was queued before the graph, or on an idle gap before it.

Consequences:
- **Every frame carries one such stall** (one graph of 8 ms). The frame is the sum of its nodes + 0.17 ms + what
  the nodes lose to each other.
- Cutting the frame's graph into several does not help today: `first` and `last` are 0.96 and 0.92 ms each, and
  every piece longer than the limit stalls on its own. Measured (`NR_GDIAG=64`, loaded session): one graph 9.25 ms,
  67 single-node graphs 9.67, graphs of at most 0.45 ms 9.93, of at most 1 ms 10.98. For the stage alone (no long
  node) it works: one graph 2.18, four graphs of at most 0.45 ms 1.95 ms.
- **Lead for the integrator, not built: 0.17 ms a frame** if no submission runs longer than about 0.5 ms. That
  needs the nodes above 0.5 ms cut into two launches each (`first`, `last`: a row offset in the one-pass kernel;
  nothing else is that long) and the frame launched as about 20 graphs back to back (`cudaGraphLaunch` costs the
  host 0.01 ms each: 0.21 ms of host time for 21 launches against 0.02 for one).
- `NR_NODES` is corrected in this copy (`nodes.cuh`): a node whose chain of 20 would be longer than 0.45 ms is
  timed with both chains past the limit.

## Where the stage's time is (after the correction)

Ablations of the dense kernel inside graphs (`probe/xk.cuh`, cases interleaved, quartiles within 1 %):

| ms per launch | expand | contract | qkv | project |
|---|---|---|---|---|
| as it runs | 0.0500 | 0.0573 | 0.0365 | 0.0204 |
| A operand not loaded (constants) | 0.0467 | 0.0479 | 0.0415 | 0.0196 |
| weights not loaded | 0.0429 | 0.0470 | 0.0405 | 0.0199 |
| neither | 0.0400 | 0.0446 | 0.0390 | 0.0134 |
| every CTA reads the weights of column block 0 (they stay in L1) | 0.0451 | 0.0536 | 0.0427 | 0.0208 |
| weights loaded every other step (half the traffic, same MMAs) | 0.0461 | 0.0558 | 0.0433 | 0.0213 |
| MMAs alone at 14.8 M/ms + 0.003 | 0.0407 | 0.0407 | 0.0313 | 0.0124 |

- Expand with no loads is at the card's peak. Its loads cost 0.010 ms, 0.007 of it the weights; half the weight
  traffic gives back half of that. The weights are read once per row group (7 times), and a row group cannot grow:
  its A operand (16 KB per row tile) has to stay in the SM's L1 (MT = 3 to 7: 0.052 to 0.057 ms; MT = 9, 12, 17:
  0.060 to 0.063).
- Contract loses 0.0127 ms to loads, both operands alike, and 0.004 to the split of K and its epilogue.
- QKV does not gain from removing loads (the constant-operand builds are slower than the real one; not
  explained). It moves between 0.034 and 0.042 ms from process to process in the bench, and between rounds
  inside one process (quartiles 0.0336 and 0.0399 in one run): 672 CTAs are within a few CTAs of what the SMs
  hold at once (78 registers: 25 or 26 per SM), so some launches are fully resident and balanced and others
  leave 20 to 50 CTAs to be placed afterwards. No shape tried made the fast state the rule (below).
- Sum over a block: loads 0.030 ms (0.24 ms a frame), which is the most a perfect operand path could return.

## What changed

- `native/global_fm.cuh`
  - `global_dense_finish<MODE>` (new): the epilogue of one accumulator tile, moved out of `global_dense_e4`
    unchanged, so that other kernels can use it (the probes do). Output bit-identical (720p, five frames with
    motion).
  - `GlobalJob` (new) and `global_dense_e4<MT, P, MODE, TERMS, NB, JOBS>`: with `JOBS = true` the launch is a
    one-dimensional grid and CTA i takes `jobs[i]` (first block of columns, first row tile, row tiles). `JOBS` is a
    template parameter on purpose: as a run-time test of the pointer it cost every instantiation 16 registers
    (expand 80 to 96, four CTAs fewer per SM). The kernel takes one more argument (`nullptr` without a table).
- `native/engine.cu` (`engine.diff`, 79 changed lines)
  - `initialize`: `NR_GLOBAL_JOBS`, the SM count and the SM's register file.
  - `global_jobs` (new): builds and caches the table of a layer shape: the smallest multiple of the SM count of
    jobs that respects MT, row ranges as equal as the tiles allow, dealt largest first to the SM with the least
    work (seat k of SM s is CTA k x SMs + s, the order in which the card places them). No table when that needs
    30 % more CTAs than the grid, or when an SM cannot hold its share at once.
  - `global_dense`: template parameter `BALANCED`; asks `cudaFuncGetAttributes` for the kernel's registers.
  - `transform_global_fm`: contract is launched `BALANCED`.
  - `warm`: `NR_GDIAG` hook. Includes: `<thread>`, `gdiag.cuh`. Three members.
- `native/nodes.cuh` (`nodes.diff`, not a file of this track): the timer correction above.
- `native/gdiag.cuh` (new, diagnostic only): `NR_GDIAG=<mask>`, described at the top of the file.
- No layout changed: **the `.gcal` and `.qcal` files are used as they are.**

| Variable | Effect |
|---|---|
| `NR_GLOBAL_JOBS=0` | contract as the plain 16 x 6 grid of round two |
| `NR_GDIAG=<mask>` | 1 nodes of the stage alone, by kind, in frame order, as stream launches; 2 frame with and without the stage; 4 after idle gaps; 8 frame order against grouped by kind; 16 behind the nodes before it; 32 T(n) curves; 64 the frame and the stage cut into several graphs. `NR_GDIAG_REPEAT=n` |

## How the card places CTAs (measured with `%smid`, `probe/xk.cuh`, `probe/gb.cu`)

- CTA i of a launch goes to SM `perm[i % 26]`, perm = 0 1 6 7 12 13 18 19 2 3 8 9 14 15 20 21 4 5 10 11 16 17 22
  23 24 25: one at a time, the same round every launch, as long as there is room.
- CTAs that do not fit at once wait and take the place of CTAs that finish, four at a time on the SM that frees
  first; nothing is moved between SMs. Round two's "128 one-warp CTAs: 9.2 M MMA/ms" is this rule.
- Fullest SM against the mean, in row tiles, as launched today: expand 5.7 % (several waves), contract and project
  14.7 % (96 CTAs, all resident: 18 SMs with four, 8 with three, and the short last row group), attention 0.4 %.
  (The placement probe's kernel has more registers than the timed one, so its figures for QKV, which sits at the
  limit of what is resident, do not describe the real launch.)
- Registers are granted in steps: contract uses 201 and four CTAs of 64 threads fit an SM, not five.

## Quality

Output bit-identical to the base on the V1 path, the FP16 path and the SM75-only DLL.

- Gate (`tools/quality/gate.py`, full mode, on `swarm/r3/global/native/out/compact_nr.dll`): **PASS**; candidate
  against base FP8 `0.0e+00 max 0` on all seven sets (seq-004102 60 frames, seq-003135 60, six, synth 10, six-720,
  six-1440, six-1366); MSE against FP16 the base's (1.47e-4, 7.57e-5, 1.60e-4 mean; six real frames 8.7e-5 to
  2.34e-4); FP16 path bit-identical 60/60, 60/60, 6/6, 10/10, 6/6, 6/6, 6/6; second run identical. Detail:
  `quality/gate_full.json`, `logs/gate_full.txt`.
- `smoke.py` 1280x720, five frames with motion, dev DLL against the dev build of the base: 0 on every frame.
- `NR_FP16=1` 1280x720 four frames, and `compact_nr_sm75.dll` with `NR_ALLOW_NEWER_SM=1` 1280x720 four frames,
  each against `native/out`: 0.

## Whole-frame timings (loaded sessions; for the record, not as evidence of the gain)

`tools/ab.py` (frames of the DLLs interleaved in one process, medians; quartiles in the logs), `smoke.py` medians.

| Run | Base | New | New with `NR_GLOBAL_JOBS=0` |
|---|---|---|---|
| 1080p, dev builds, 40 rounds (r3b: the table as a run-time branch, 16 registers more in expand and QKV) | 7.947 | 7.936 | 7.967 |
| 1080p, dev builds (r3c), 60 rounds, three runs, while the four-image build was compiling | 8.438, 8.493, 8.484 | 8.458, 8.491, 8.486 | 8.491, 8.501, 8.533 |
| 1080p, dev builds, 60 rounds, base first / new first | 9.052 / 8.495 | 9.111 / 8.406 | |
| 1080p, four-image, 60 rounds, base first / new first / base first | 8.884 / 8.160 / 8.425 | 8.761 / 8.052 / 8.458 | |
| 1080p, four-image, 80 rounds, three orders (`logs/batch10.txt`) | 8.773, 8.659, 8.512 | 8.753, 8.568, 8.455 | 8.836, 8.601, 8.469 |
| 1080p, `smoke.py` 24 frames, base, new, base, new | 7.925, 7.908 | 7.884, 7.895 | |
| 1280x720, four-image, 40 rounds, base first / new first | 4.398 / 5.019 | 4.388 / 5.036 | |
| 1280x720, `smoke.py` 24 frames, base, new, base, new | 4.353, 4.297 | 4.372, 4.365 | |
| 2560x1440, four-image, 20 rounds, base first / new first | 17.09 / 15.91 | 18.24 / 16.15 | |
| 2560x1440, `smoke.py` 12 frames, base, new, base, new | 13.734, 13.154 | 13.639, 13.182 | |
| SM75-only DLL, 1080p, 12 frames, `NR_ALLOW_NEWER_SM=1` | 39.20 | 40.02 | |

The 1440p rows of `ab.py` and the 720p "new first" row were taken while another process used the card (quartiles
15.2 to 20.1 ms and 4.8 to 5.4 ms).

## Tried and dropped (bench inside graphs, ms per launch unless stated; base in the same run)

| Variant | Result |
|---|---|
| Both operands staged in shared memory, one or two large CTAs per SM (`probe/xs.cuh`: `cp.async` into two buffers per chunk of k, one barrier per chunk, A-FM and B-FM read back from shared memory; 10 warps x 17 row tiles, grid 13 x 2) | expand 0.0548 (two steps per chunk), 0.0567 (one) against 0.0502; 26 x 2 CTAs of 5 warps 0.066 to 0.079; 13 x 4 0.065 to 0.068; 26 x 4 0.059. Contract 0.114 to 0.152 against 0.0576; project 0.038 to 0.039 against 0.0206; qkv 0.044 to 0.051 against 0.0371. Few large CTAs in lock-step lose more than the traffic they save |
| Job table for expand in the grid's order (936 = 26 x 36 jobs of 4 or 5 tiles) | alone 0.0496 to 0.0478 and 0.0500 to 0.0482, but the eight blocks in frame order 1.4376 with contract's table alone, 1.4392 with both: not used |
| Job tables for expand and QKV dealt to the SMs (as for contract) | expand 0.0495 to 0.0517 (936), 0.0522 (832), 0.0556 (1248), 0.0596 (1040); qkv 0.0342 to 0.0416 (728), 0.047 to 0.048 (832, 936, 624): the grid's order keeps the CTAs of a row group together on an SM, whose L1 then holds their A operand |
| Job tables for QKV in the grid's order | 0.0421 to 0.0428 (728), 0.0429 (832), 0.0425 (676), 0.0475 (624, MT 6) |
| Job table for project, other shapes for project | 104 jobs 0.0201 against 0.0202; (3,2,4) 0.0224; one-warp 208 to 416 jobs 0.0221 to 0.0281 |
| Contract with balanced tables of other shapes | (6,2,2) x 104 0.0528; (3,2,4) x 104 0.0584; (4,2,4) x 78 0.0642; (6,1,2) x 104 0.0629; (6,1,2) x 208 0.0736; (6,4,1) x 208 0.0787; (6,2,1) x 208 0.0746; (6,2,2) x 130 0.075 (five per SM do not fit); (6,2,2) x 104 in the grid's order 0.0572 |
| Shapes again, plain grids, cases interleaved | expand MT 3: 0.0527, 4: 0.0532, 5: 0.0519, 6: 0.0570, 7: 0.0534, 9: 0.0606, 12: 0.0629, 17: 0.0618; NB 2 with MT 3, 5, 7, 9: 0.0524, 0.0567, 0.0629, 0.0602; P 2: 0.0550, with NB 2 0.0502. Contract (6,2,2) 0.0567; (4,2,2) 0.0674; (5,2,2) 0.0697; (7,2,2) 0.0688; (6,1,2) 0.0715; (6,4,1) 0.0711; (3,2,4) 0.0577. Flat within the run's 8 % spread: round two's shapes stand |
| A operand loaded in its step (20 registers fewer), with and without reserved shared memory, MT 5 to 7, with job tables | qkv 0.046 to 0.058 against 0.0458; expand 0.054 to 0.067 against 0.0553 (loaded run) |
| The frame's graph cut into several graphs | slower (above): the long nodes stall one by one |
| Scheduling priority class of the process, how the host waits | no effect on the stall (above) |
| FP16 MMA kernels for the `sm_75` and `sm_80` images (V2) | not started |

## Limits and what is unverified

- The frame-level gain (0.03 ms) rests on in-process differences of the stage and of one DLL with its switch.
  Base against new on whole frames has the right sign in the last five comparisons and a spread ten times the
  effect: re-measure on a quiet machine before quoting a frame number.
- The placement rule and the stall were measured on this card and driver only. The job table is built from the
  SM count and the kernel's register count at run time; on a card where the plain grid already balances, or
  where the table would not be resident, the grid is used. `sm_89` compiles and was not run, as before.
- 1280x720: the table (52 jobs) is used and measured the same as the grid. 2560x1440 and 3840x2160: grid.
- QKV's two states (0.034 and 0.042 ms in the bench) are described, not cured: 0.05 ms a frame if the fast one
  can be made the rule.
- The stall's cause is not known (not the host's wait, not the context's scheduling flag, not the process's GPU
  priority). Whether it exists in game, where the card is never idle and the adapter waits on a fence, was not
  measured (only the `host` track starts the game).
- `gdiag.cuh` and the corrected `nodes.cuh` leave the state buffers with garbage, like `NR_NODES`: diagnostics only.

## How to build and reproduce

    # development build (SM120 image) and the four-image build of this copy
    sh swarm/r3/global/dev.sh r3c.dll
    cd swarm/r3/global/native && CUDA_PATH="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5" \
        powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1          # 8 min 40 s with other builds running; -Sm75Only: 31 s
    # diagnostics (one hold of the lock each)
    NR_GDIAG=127 NR_GDIAG_REPEAT=21 sh swarm/r3/global/t.sh r3c.dll 8
    NR_NODES=1 sh swarm/r3/global/t.sh r3c.dll 8
    # standalone kernels inside graphs: gb.sh <exe> <config in probe/> [defines]; gb_final, gb_jobs*, gb_abl, gb_xs, gb_place
    sh swarm/r3/global/gb.sh gb_final.exe c_final.h -DGB_XK '-DGB_EXTRA=\"xk.cuh\"'
    sh tools/gpu.sh swarm/r3/global/probe/gb_final.exe 540 0 25
    sh tools/gpu.sh swarm/r3/global/probe/stall.exe 0            # the stall; args: schedule flag, steps, priority class, brief
    # interleaved frames: names in swarm/r3/global/native/out, native:<name> for native/out
    sh swarm/r3/global/ab.sh 60 native:compact_nr compact_nr compact_nr@NR_GLOBAL_JOBS=0
    .venv/Scripts/python.exe tools/quality/gate.py swarm/r3/global/native/out/compact_nr.dll

Raw outputs: `logs/` (`gdiag*.txt`, `stall*.txt`, `gb_*.txt`, `batch*.txt`, `nodes_*.txt`, `gate_full.txt`).

## For the integrator

- Take `global_fm.cuh` whole, `gdiag.cuh` (optional), and the `engine.cu` hunks of `engine.diff`: they touch
  `initialize` (three lines next to `NR_GLOBAL_FOLD`), the `global_dense` helper (replaced, with `global_jobs`
  before it), one call in `transform_global_fm`, one line in `warm`, three members, two includes.
- `global_dense_e4` has a seventh argument: any other caller passes `nullptr` (the round-two probes in
  `swarm/r2/global/probe` were not touched; the copies in `swarm/r3/global/probe` are updated).
- `nodes.cuh`: take the correction whatever else is merged; without it the per-node tables of every track are
  0.011 ms too high for nodes of 0.03 to 0.14 ms (`dw_g`, the smaller pair kernels and the global nodes).
- Not for this track to do, worth 0.17 ms a frame: no submission longer than 0.5 ms (above).

## Ledger rows (ready to paste)

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | native, V1 FP8, base of round 3: the 67 graph nodes each alone, `NR_NODES=1` with the timer of `native/nodes.cuh` and with the corrected one (both chains on the same side of the 0.6 ms limit), same DLL, same minute | DWConv | A, native | 1920×1080 | sum 7.67 ms / 7.30 ms | global stage (43 nodes) 1.726 / 1.452 ms: expand 0.0599 / 0.0484, contract 0.0663 / 0.0543, qkv 0.0515 / 0.0403 per launch; attention 0.0180 and project 0.0155 to 0.0159 either way. The rows of NATIVE §N11's profile for nodes of 0.03 to 0.14 ms are 0.011 ms too high each | [docs/reports/round3/global.md](../../docs/reports/round3/global.md) |
| 2026-12-22 | register-only `m16n8k32` kernel, graphs against stream launches (`swarm/r3/global/probe/stall.cu`) | – | A | – | +0.17 ms once | every submission that runs longer than about 0.6 ms: graphs of 0.82, 0.80, 1.05 ms +0.175, +0.177, +0.178 ms over the same nodes as stream launches; graphs of 0.55, 0.53, 0.52 ms -0.008, -0.003, +0.002; one kernel of 1.22 ms: 1.223 ms alone, 1.055 ms as a node of a graph of eight. Independent of the host's wait, the context's scheduling flag and the D3DKMT priority class. The frame's graph carries it once | [docs/reports/round3/global.md](../../docs/reports/round3/global.md) |
| 2026-12-22 | native, V1 FP8, global stage inside the frame's graph (`NR_GDIAG`, graphs built from the captured nodes, timed in alternation in one process) | DWConv | A, native | 1920×1080 | 1.53 to 1.61 ms | 40 block nodes in frame order, several sessions; grouped by kind 1.61 to 1.64 against 1.67 to 1.71 in the same runs; frame with against without the stage 1.57 to 1.71 ms; the stage as one launch after idle gaps of 0 to 100 ms: 1.79 to 1.82 ms at every gap; the kernels standalone, timed the same way, 1.48 to 1.52 ms. The "bench-to-graph gap" of NATIVE §N11 does not exist | [docs/reports/round3/global.md](../../docs/reports/round3/global.md) |
| 2026-12-22 | native, V1 FP8, + contract launched as a job table (104 equal jobs dealt to the 26 SMs instead of a 16×6 grid) | DWConv | A, native | 1920×1080 | contract 0.0517 ms per launch (0.0562 before) | bench inside graphs, three quiet runs 0.0562/0.0517, 0.0563/0.0517, 0.0561/0.0516; engine graph, chain of the eight contracts 0.0584, 0.0593 → 0.0539, 0.0543; eight blocks in frame order 1.624, 1.575 → 1.542, 1.550 ms; frame, same DLL with `NR_GLOBAL_JOBS=0` against default, four interleaved runs: +0.031, +0.033, +0.010, +0.047 ms; four-image DLLs interleaved, three runs: 8.753, 8.568, 8.455 against the base's 8.773, 8.659, 8.512 (a loaded session, quartiles 0.3 to 0.7 ms wide); `smoke.py` back to back 7.884, 7.895 against 7.925, 7.908. Output bit-identical; gate PASS with 0 against the base on all sets | [docs/reports/round3/global.md](../../docs/reports/round3/global.md) |
| 2026-12-22 | dense layers of the global blocks with both operands staged in shared memory, 26 to 104 large CTAs (`swarm/r3/global/probe/xs.cuh`), bench inside graphs | – | A | 540 tokens | expand 0.0548 ms (0.0502 as it runs) | contract 0.114 to 0.152 against 0.0576, project 0.038 against 0.0206, qkv 0.044 against 0.0371: dropped | [docs/reports/round3/global.md](../../docs/reports/round3/global.md) |

| 2026-12-22 | native, V1 FP8, round-3 `global` copy, four-image DLL, other sizes, `smoke.py` back to back with the base | DWConv | A, native | 1280×720 / 2560×1440 | 4.37 ms / 13.2 to 13.6 ms | 720p: 4.372, 4.365 against the base's 4.353, 4.297 (24 frames); 1440p: 13.639, 13.182 against 13.734, 13.154 (12 frames): unchanged, as expected (the table is 52 jobs against 48 CTAs at 720p and not used at 1440p). FP16 path and SM75-only DLL bit-identical to the base (720p, four frames) | [docs/reports/round3/global.md](../../docs/reports/round3/global.md) |

## Proposed doc text

NATIVE §N11, "Findings", replace the sentence about the global blocks' bench and graph rates, and "Next" item 2:

> **Global blocks.** The gap between bench and graph reported here did not exist (round three,
> `docs/reports/round3/global.md`): `NR_NODES` overstated every node of 0.03 to 0.14 ms by 0.011 ms, and the bench's
> rate came from subtracting a host-bound empty launch. The stage is 1.45 ms node by node (1.41 with contract's
> job table) and 1.5 to 1.6 ms in frame order; the profile's rows for the global, `dw_g` and small pair nodes are
> too high by the same error, and the 67 nodes sum to 7.30 ms. Of the stage, 0.99 ms are MMAs at the card's peak,
> 0.13 ms the fixed part of 43 launches, 0.24 ms operand loads and 0.10 ms epilogues and the attention's FP16
> instructions.

NATIVE, new findings (wherever round three is written up):

> - **A submission that keeps the card busy for more than about 0.6 ms loses 0.17 ms once** (RTX 5060 Laptop,
>   driver 621.47; `swarm/r3/global/probe/stall.cu`): a graph, or a single kernel. It does not depend on how the
>   host waits, on the context's scheduling flag or on the process's GPU priority class. The frame's graph pays it
>   once. Cutting the graph does not help while single nodes are longer than the limit (`first`, `last`).
> - **CTAs are dealt to the SMs one at a time in a fixed round and are not moved.** A launch whose CTAs are all
>   resident is balanced only if their number is a multiple of the SM count and their work is equal; CTAs that
>   wait are placed four at a time on the SM that frees first. `global_dense_e4` can take a job table that the
>   host cuts and orders for the SM count (`Engine::global_jobs`); contract uses it (0.0562 to 0.0517 ms per
>   launch). Registers are granted in steps, and a run-time branch at the top of a kernel can cost 16 of them.
> - `NR_NODES=1` keeps both of its chains on the same side of that limit since round three.

NATIVE §N11 "Switches added": `NR_GLOBAL_JOBS=0` (contract as a plain grid); `NR_GDIAG=<mask>` (diagnostics of the
global stage and of the graph: `gdiag.cuh`).
