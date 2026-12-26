# Round 4 report: the global stage (track `global`)

2026-12-23. Sandbox `swarm/r4/global/`. Base: `native/out/compact_nr.dll`. RTX 5060 Laptop GPU (SM 12.0, 26 SMs, 32 MB
L2), driver 621.47, DWConv model with `.qcal` and `.gcal`, V1 FP8, 1920x1080 (540 global tokens, 34 row tiles) unless
stated, every GPU command under the lock. The card was shared by seven tracks. The stage figures come from a stand-alone
bench that runs the engine's kernels on random operands of the real sizes, as CUDA graphs timed with events, cases in
alternation in one process ("one pass": the stage's 40 block launches as one graph).

## Result

**About 0.09 ms less per frame at 1080p, output bit-identical, full gate PASS.** Nothing at 720p; at 1440p the readings are below
the noise. Inside `flow`'s banded graph: section 5.

| Base against `final.dll`, 1920x1080 | Difference |
|---|---|
| Frame, `ab.py`, two engines, 90 rounds, three runs | **-0.100 +-0.037, -0.075 +-0.032, -0.090 +-0.032 ms** (paired, 44 cycles each) |
| Frame, six earlier runs of 40 rounds, three engines | -0.069, -0.081, -0.085, -0.107, -0.058, -0.101 ms (paired) |
| Frame, `final.dll` with the switch at 0 against 3, 100 rounds, four engines, three runs | -0.057 +-0.059, -0.102 +-0.055, -0.043 +-0.061 ms (paired) |
| Stage alone, one pass, four runs of the bench | 1.522 to 1.461, 1.511 to 1.459, 1.497 to 1.442, 1.517 to 1.472 ms |
| Sum of the 43 nodes of the stage, each alone (minimum / median of three) | 1.365 / 1.431 to 1.327 / 1.496 ms: does not show it (section 3) |

The stage bench explains 0.05 of the 0.09 ms; I have no measurement for the rest. **Count on 0.05 ms.**

1. **The main lead is refuted.** Launch gaps are not where the stage loses its time: a CTA trace puts 0.5 to 0.9 us between
   the last CTA of a launch and the first of the next, about 0.03 ms for the 40 launches. Counters instead of barriers, and
   overlapping bands of rows through graph edges, were both built with the real kernels, gave the right output, and gained
   nothing against the base (section 2).
2. **What was lost was balance between the SMs, in expand and QKV.** Both grids take a little more than one cardful of CTAs.
   The late ones go four at a time to whichever SM frees first: in expand the last SM ends 11 % after the mean one (53.2
   against 47.8 us), in QKV 13 % (45.7 against 40.5). Two new launch forms fix that, with the same arithmetic in the same
   order: expand as one CTA per SM with a fixed equal share, QKV as workers that draw jobs from a counter.
   **Stage 0.045 to 0.06 ms shorter in one pass, output bit-identical.**
3. QKV's two states are this effect: 672 CTAs against 624 to 676 that fit. The worker form has one state in every run made.
4. Found on the way and handed to `flow` during the round: an idle one-CTA leaf in the graph removes the 0.17 ms stall. Their
   bands remove it as well, so the leaf is **not** in the sources to merge.

## 1. What changed

| File | Edit |
|---|---|
| `global_fm.cuh` | new, in front of `global_attention_fm`: `global_dense_job<MT, MODE>` (one job, the arithmetic of `global_dense_e4<MT, 1, MODE>` in the same order), `global_dense_team<TEAM, MT, MODE>` (expand), `global_dense_workers<MT, MODE>` (QKV). Existing kernels untouched |
| `global_plan.cuh` | new, host code: `global_cut` (a layer into jobs), `global_teams` (jobs to SMs, equal work; 0.1 ms once at creation) |
| `engine.cu` (outside my files) | `initialize`: `NR_GLOBAL_TEAMS`. `allocate`: `global_ticket_`, one zeroed word. New: `expand_teams`, `qkv_workers`, `upload_jobs`, in front of `transform_global_fm`. `transform_global_fm`: the expand and QKV launches try them first. Four members, one include |

`sh swarm/r4/global/diff.sh` prints the difference to `native/`.

**Switch.** `NR_GLOBAL_TEAMS` (bit mask, default 3): 1 expand in teams, 2 QKV by workers. `NR_GLOBAL_TEAMS=0` launches the base's
kernels with the base's grids. V1 only; the FP16 path and the SM75 DLL do not reach this code.

**When they apply** (decided once per size, else the plain grid runs):
- Teams: only if the layer cuts into `12 x SMs x rounds` jobs with at most 10 % more jobs than the grid. Here: 1080p (3 rounds,
  936 jobs against 896), 1440p (5), 4K (11). Not at 720p.
- Workers: only if the grid does not fit the card at once and less than half a cardful is left over. Here: 1080p only. At
  1440p they were 0.01 to 0.03 ms slower than the grid.
- On a card with another SM count the same rules decide. **Nothing was measured on another card.**

**Termination.** Neither kernel waits for anything another CTA does. Teams run a fixed number of rounds without a barrier. A
worker draws a number from a counter that only grows and leaves on the first one past the last job. All workers together
draw exactly `jobs + workers` numbers; whoever draws the last one sets the counter back to 0, when nobody else will touch it
again. If that word were ever corrupted the launch would still end, but QKV would be wrong from then on until the engine is
created again; nothing else writes to it.

## 2. The leads of the brief, with numbers

### Chaining without barriers: refuted

What is documented: CUDA promises no order between the CTAs of a launch and no concurrency between CTAs ("may be executed in
any order", CUDA programming guide, programming model and dynamic parallelism sections). OpenDLSS says the same of its own
scheme (`docs/execution.md`: the order is what the hardware does, not a guarantee). What I measured (`probe/order.cu`):
- Within a launch of 20 000 CTAs, starts follow the index to within 0.4 us and 220 places; an exact order it is not.
- Graph nodes without an edge between them do run at the same time, up to eight at once. A later one starts its CTAs when the
  earlier one has started all of its own, to within about 0.1 us, for launches of 3000, 1000 and 1000 CTAs.

So launches can be linked and keep their own registers, which is better than the single kernel of the brief (that one takes
the largest register count of all kinds: contract 202 against expand 80).

| Form (bench, stage, ms; base in the same run) | Base | Form |
|---|---|---|
| Counters between neighbouring launches, all five links (`mask 31`), per pass over three passes | 1.445 | 1.449, 1.433 (relaxed loads), 1.448 |
| One link at a time, five kinds | 1.445 | 1.442 to 1.506 |
| The linked kernels on ordinary edges, for reference | 1.445 | 1.487 |
| Two bands of rows per layer joined by graph edges, new kernels, best of seven cuts | 1.414 (unbanded, same kernels) | 1.436 to 1.480 |

Linking does give 0.04 to 0.05 ms against the same kernels on edges, which is what the waiting code and the lost job table
cost. `flow` found the same for halves of the stage (1.635 against 1.499 ms). I did not link the new team and worker
kernels; from the figures above I expect at most 0.03 ms (estimate), for a scheme that rests on an undocumented launch order.
Argument for termination, had it been kept: with job numbers drawn from a counter a job waits only for lower numbers, which
CTAs already running hold, so it ends by induction; between launches it needs the measured order, hence a watchdog (built:
20 ms on `%globaltimer`, never fired). The single launch of all kinds was not built as such: it has the overlap of the links
and worse registers, and contract in the one-warp shape it needs takes 0.55 to 0.70 ms per eight against 0.455.

### QKV's two states: fixed at 1080p

Eight QKV alone, one pass: base 0.376 to 0.423 ms over seven runs, workers 0.348 to 0.381. Register caps of 88 to 112 for the workers: the
same. **Twenty-four QKV in a row are the exception**: per eight, base 0.312 to 0.324, workers 0.336 to 0.347 ms. The grid's fast
state appears when QKV follows QKV, which the frame never does; `NR_NODES=1` measures exactly that (section 3).

### Loads: the round-3 figure was partly the clock

Removing loads by feeding constants also raises the clock: expand runs at 2.10 GHz with real operands and 2.43 with constants
(`clock64` over `%globaltimer`, `logs/clock1.txt`; random operands). In cycles expand needs 113 k with real operands, 99 k with
constants, 86 k for its MMAs alone. **With every load kept but the weights served from L1, nothing got faster**, so better
weight delivery has nothing to give here. Tried anyway, before that was known:

| Attempt (eight launches, ms, base first) | Result |
|---|---|
| Contract's job table ordered so that an SM's CTAs share rows and columns | 0.455 / 0.446 alone, nothing in frame order: dropped |
| 32 bytes per lane in one load (`ld.global.v8.b32`) | expand 0.441 / 0.436, contract 0.456 / 0.452: dropped |
| Weights with `L1::no_allocate` | expand 0.439 / 0.436, QKV workers slower: dropped |
| Lock-step teams (a barrier every 1, 2, 4, 8 steps) so that sharing through L1 works | expand 0.435 to 0.445 against 0.407 without the barrier: dropped |
| Queues per SM by `%smid`, with stealing | expand 0.415 to 0.424, teams 0.407 to 0.425 and simpler |
| Contract as one-warp jobs | 0.55 to 0.70 / 0.455 |
| Contract, project: old state read ahead of the epilogue | contract 0.463 / 0.466, project 0.145 / 0.148: dropped |
| Project in teams | 0.153 / 0.138 alone, nothing in frame order: dropped |

L2 on this card (`probe/lat.cu`): about 380 cycles for a warp's load at low load, 1.3 to 1.5 TB/s at most. An earlier probe of
mine read 0.70 TB/s; it had one load in flight per warp and measured latency.

**Cold weights** are the one part of the load cost that is real: the stage's 96 MB pass through 32 MB of L2 every frame.
With one block's weights for all eight, the stage takes 0.05 to 0.09 ms less. Not obtained:
- `prefetch.global.L2` in each launch for the next one: 0.01 to 0.04 ms slower per kind. It brings one 32-byte sector of a
  128-byte line, whatever the stride (`probe/pf.cu`).
- A leaf kernel that loads the next weights beside attention: -0.018 ms at best, slower with other sizes; beside expand or
  contract +0.1 to +0.3 ms.

### Alternation of kinds (0.07 ms)

Not pursued separately: round 3 explains it by the A operand left in L1, and the L1 experiment above shows no gain to be had.

## 3. Frame, nodes, quality

`tools/bench/ab.py`, base first, paired difference in ms, machine shared with the other tracks:

| Size | Engines, rounds | Base, median | `final.dll`, median | Paired |
|---|---|---|---|---|
| 1920x1080 | two, 90 | 8.503, 8.608, 8.743 | 8.458, 8.599, 8.676 | -0.100, -0.075, -0.090 |
| 2560x1440 | two, 40 | 14.796, 14.913, 14.774 | 14.918, 14.979, 14.758 | -0.065 +-0.147, -0.074 +-0.078, -0.130 +-0.197 |
| 2560x1440 | earlier, two, 30 | 13.811, 13.965, 13.875 | 13.763, 13.907, 13.860 | +0.002, -0.075, -0.041 (+-0.05 to 0.07) |
| 1280x720 (both forms off by rule) | earlier, two, 30 | 4.422, 4.409, 4.384 | 4.457, 4.401, 4.442 | +0.083, +0.038, +0.077; the base against itself in a control: -0.055 to +0.083 |

The medians of whole runs differ by less than the pairs do (-0.045, -0.009, -0.068 ms at 1080p): the drift between blocks is as
large as the gain, which is why the paired figure is the one to read. The switch set to 0 against the base: -0.005, -0.021, -0.058 ms.

**Each half alone**, `final.dll` against itself with the switch at 0, four engines, 24 cycles, three runs (`logs/frame_bits.txt`):

| `NR_GLOBAL_TEAMS` | Paired, ms | Stage bench, one pass, two runs |
|---|---|---|
| 1, expand in teams | +0.006 +-0.042, -0.048 +-0.021, -0.042 +-0.029 | -0.031, -0.006 |
| 2, QKV by workers | -0.007 +-0.039, -0.037 +-0.051, -0.012 +-0.040 | -0.036, -0.016 |
| 3, both | -0.057 +-0.059, -0.102 +-0.055, -0.043 +-0.061 | -0.055, -0.045 |

On whole frames neither half stands clear of the noise by itself in every run; both together have the right sign in all twelve
1080p readings. The two QKV readings are the weaker evidence.

**Nodes** (`nodes.py`, three runs, minimum / median of the sums over the eight launches, `logs/nodes_final.txt`):

| ms | Base | `final.dll` |
|---|---|---|
| expand | 0.367 / 0.385 | **0.313 / 0.369** |
| contract | 0.385 / 0.402 | 0.369 / 0.432 |
| QKV | 0.306 / 0.321 | 0.326 / 0.368 |
| attention | 0.143 / 0.150 | 0.149 / 0.152 |
| project | 0.127 / 0.135 | 0.133 / 0.137 |
| all 67 nodes | 7.023 / 7.515 | 6.914 / 7.363 |

Contract, attention and project are the same kernels in both, so their differences are the noise of this run (up to 0.03 ms). A node
timed alone is a chain of its own copies: for QKV that is the case above in which the grid is the faster form.

**Quality.** Full gate on `final.dll` (`logs/gate_full.txt`): **PASS**, FP8 output bit-identical to the base's on all 154 frames of the
seven sets, FP16 path bit-identical, mean MSE ratio 1.00 on every set. Bench: 0 of 20 passes differ between the forms, the
counter is 0 after each. SM75-only build: output identical to `compact_nr_sm75.dll` (720p, four frames). Four-image build: quick gate
PASS. The last two were built before the final clean-up, which removed the side-leaf call (off unless `NR_SIDE` is set) and
corrected one comment; they were not rebuilt.

## 4. Build and reproduce

    sh swarm/r4/tools/build.sh global final.dll                      # development build
    FULL=1 sh swarm/r4/tools/build.sh global final_full.dll          # four images
    sh swarm/r4/global/b.sh final.cu final.exe                       # bench of the production kernels
    sh tools/gpu.sh swarm/r4/global/probe/final.exe 540 31 0 1 2 3   # tokens, rounds, masks (1 teams, 2 workers)
    sh swarm/r4/global/b.sh chain.cu chain2.exe                      # everything tried: links, bands, queues, teams

`probe/`: `order` launch order, `lat`, `l2`, `pf` the L2, `chain` with `global_fm_exp.cuh`, `workers.cuh`, `team.cuh` and `queues.h`
the experiments, `final_p2` the production form with project teams and the gathered table. `logs/`: raw output.

## 5. For the integrator

- Take `global_fm.cuh` and `global_plan.cuh` whole, and the `engine.cu` hunks. They merge into `flow`'s `engine.cu` without a conflict
  (`withflow/make.sh` does it with `git merge-file`; `withflow/native/` is the result, the DLL is `withflow/native/out/both.dll`).
- `gdiag.cuh` counts a node as expand or QKV by the name `global_dense_e4`; the new kernels fall under "other" there
  (diagnostic only, `NR_GDIAG`). `NR_NODES` needs nothing.

### Inside `flow`'s banded graph

**`flow.cuh` has to know nothing, and must not be taught to cut these kernels.** It knows kernels by name; an unknown one is launched whole
and waits for everything in front of it, which is exactly what this stage needs.

| Kernel, name in the graph | Launch | Arguments |
|---|---|---|
| expand, `global_dense_team<12, 5, 0>` | (SMs, 1, 1) CTAs of 384 threads | `a, tiles, K, N, w, p, jobs, rounds` |
| QKV, `global_dense_workers<5, 2>` | (min(jobs, seats), 1, 1) CTAs of 32 threads | `a, tiles, K, N, w, p, jobs, count, ticket` |

- **Order**: `global_pool_fm`, the down linear, eight times expand, contract, QKV, attention, project, then the up linear: 43 kernels, each
  after the whole of the one in front. All blocks share one set of buffers (state, hidden, Q, K, V, attended), so two blocks never overlap.
- **Not to be cut**: a team CTA takes its jobs by `blockIdx.x`, one CTA per SM of the card; a job is a rectangle of rows and
  columns in an order of its own, not a range of rows.
- **Nothing may run beside expand in teams**: its shares are equal because every SM is free when it starts. A band still running in
  front of it would hold its SM's team back and the launch with it. The first expand comes after two whole kernels, so this holds.
- **Two QKV launches must never be in flight at once**: they share the counter `ticket`. A chain, inside a frame and from frame to
  frame, guarantees it; a graph launched on two streams at once would not (nor would the rest of the engine survive that).
- **The side leaf: no.** It is not in the sources to merge (`probe/side.cuh`). It targets the 0.17 ms stall, which the bands already avoid.
- `flow`'s check stays valid: the log line must still say 24 kernels in bands.

**Run together** (`both.dll`: `flow`'s sources with this track's edits, development build):

- Full gate **PASS**, 154 of 154 frames bit-identical to the base's FP8, FP16 path identical (`logs/gate_both.txt`).
- `flow`'s race checker on it at 1920x1080 (`logs/verify_both.txt`): 67 kernels, 24 known, 66 plans, 0 conflicts. It also checks that every
  kernel kept whole, these two included, is ordered against all others.
- **Time of the pair: not measured.** A game was running on the card from 21:12:54 on, which voids timings; `withflow/timing.sh` is ready
  (three interleaved runs of `both.dll` with `NR_GLOBAL_TEAMS=0` against 3, and of the base against `both.dll`, one hold of about 90 s;
  it refuses to run while that game is up). What I expect, as an estimate: the gain is inside whole kernels that the bands leave as they
  are, so most of the 0.05 ms of the stage bench should stay; the rest of the 0.09 ms read on the chain may not.

## 6. What remains (estimates)

- Contract: 13 us a launch above its MMAs, and none of seven attempts moved it. The largest item left in the stage (0.1 ms).
- Cold weights: 0.05 to 0.09 ms if the next weights could be brought in without taking SM time.
- Linking the new kernels: at most 0.03 ms, see above.
- Energy: the clock falls by 14 % under real operands, so fewer bytes moved may pay through the clock. Not tested as such.

## 7. Not verified

Any other card; the time together with `flow` (output checked, section 5) and any combination with the other tracks; in game; a quiet
machine for the frame figures.
The `sm_80` and `sm_89` images of the four-image build compile and have not run.

## 8. Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | native, V1 FP8, `compact_nr.dll` (base of round 4) | DWConv, `.qcal` | A, native | 1920x1080 | 8.503, 8.608, 8.743 ms | `ab.py` 90 rounds, three runs, two engines interleaved, machine loaded by other tracks | swarm/r4/global |
| 2026-12-23 | native, V1 FP8, expand in teams and QKV by workers (`NR_GLOBAL_TEAMS=3`) | DWConv, `.qcal` | A, native | 1920x1080 | 8.458, 8.599, 8.676 ms | same runs; paired -0.100, -0.075, -0.090 ms; bit-identical | swarm/r4/global |
| 2026-12-23 | the same two, 40 rounds | DWConv, `.qcal` | A, native | 2560x1440 | base 14.796, 14.913, 14.774; new 14.918, 14.979, 14.758 ms | paired -0.065, -0.074, -0.130 ms, within the noise (+-0.08 to 0.20) | swarm/r4/global |
| 2026-12-23 | the global stage alone (40 block launches, random operands), grids / teams and workers | - | A, native | 540 tokens | 1.522 / 1.461, 1.511 / 1.459, 1.497 / 1.442, 1.517 / 1.472 ms | `swarm/r4/global/probe/final.exe`, one graph, cases in alternation | swarm/r4/global |
