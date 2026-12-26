# Round 4 report: the time between the nodes and the frame (track `flow`)

2026-12-23. Sandbox `swarm/r4/flow/`. Base: `native/out/compact_nr.dll`. RTX 5060 Laptop GPU (26 SMs, 32 MB L2), driver
621.47, DWConv model with `.qcal` and `.gcal`, V1 FP8 path, 1920x1080 unless stated, every GPU command under the lock. The
machine was shared with six other tracks all afternoon (compilations included), so absolute times move by up to 1 ms.
What this report relies on are differences between variants run in alternation in one process.

## Result

**The frame's graph is no longer a chain. About 0.7 ms less at 1080p, output bit-identical.** Every kernel outside the
global stage is launched as up to six bands of rows, and a band waits only for the bands that hold its input rows
(`native/flow.cuh`). The 0.17 ms stall goes with it, and so do most of the idle tails.

| `tools/bench/ab.py`, paired difference to the base | Runs |
|---|---|
| 1080p, four-image build (`flow_full.dll`), two engines, 40 rounds | **-0.716, -0.669, -0.750 ms** |
| 1080p, development build (= `final.dll`), three engines, a compilation running | -0.817, -0.557, -0.585 ms |
| 720p, four-image build, one run | -0.501 ms |
| 720p, earlier build of this track with uneven band counts, two runs | -0.380, -0.372 ms |
| 1440p, the same earlier build, two runs | -0.913, -0.885 ms |
| 1440p, four-image build, one run on a loaded machine | -0.366 +- 0.29 ms (not usable) |
| 4K, graphs timed by `probe/wave.cpp` (source removed), 30 rounds | about -1.1 ms |

`smoke.py`, 40 frames, base and new in turn: 7.633 / 6.963, 7.983 / 6.980, 8.331 / 7.033 ms. Through the Direct3D 12 test
host (queue mode, 20 frames): 6.88 ms on the card by the engine's log; the base was not timed on that route.

Node times (`nodes.py`, two runs, sum of the minima / median of the sums): base 7.064 / 7.500, new 7.155 / 7.356 ms. The
nodes themselves did not change, and the frame is now shorter than their sum.

## 1. Where the time was: a table that adds up

One process, 2 to 3 ms of idle between measurements so that the power limit does not act, work queued in front so that the
host is not in the measurement (`probe/dec1.txt`). "Inside": an event record node behind every node of the graph. The cost
of a record (0.0065 ms) is the value that makes the stamped graph and the plain graph agree, less one extra stall that the
stamps give `last`; so the total is closed by construction, and the split over the groups is the measurement.

| ms | each node alone | inside the frame | difference |
|---|---|---|---|
| features | 0.315 | 0.375 | +0.061 |
| `first` | 0.863 | 0.868 | +0.005 |
| encoder.0.0, 0.1 | 0.485 | 0.514 | +0.029 |
| encoder 64 to 512 | 1.265 | 1.331 | +0.066 |
| global stage | 1.393 | 1.499 | +0.106 |
| decoder 512 to 64 | 1.329 | 1.438 | +0.109 |
| decoder.0.0, 0.1 | 0.589 | 0.464 | -0.125 |
| `last` | 0.754 | 0.779 | +0.025 |
| compose | 0.250 | 0.156 | -0.094 |
| sum | 7.242 | 7.425 | +0.18 |
| the stall, once | | 0.172 | |
| **graph** | | **7.60** (plain graph measured: 7.591) | |

On top of that, in `ab.py` and in any saturated use:
- `nr_enqueue` against the graph alone: +0.004 to +0.034 ms (`set_frame` and its launch). One more small kernel launch in front of the graph: 0 to +0.03 ms.
- **The power limit.** The same graph back to back took 8.85 ms, with a 4 ms pause 7.62 ms (SM clock 1.7 to 1.9 against
  2.0 GHz, "SW power cap" active). Minutes later the driver had put the memory at 9 GHz instead of 12 and the frame was
  7.85 to 7.93 ms at every pause. I did not control this. It is larger than anything else unexplained in the brief, and
  it means that energy per frame counts when the card is saturated.

So the brief's "0.5 to 0.8 ms" is 0.35 ms (0.18 + 0.17) at a free clock. My reading is that the rest is the clock.

`NR_NODES=1` misreads some nodes in both directions: a chain of copies of decoder.0.x or compose is slower than the node in the
frame (-0.125, -0.094), features is faster (+0.061). `NR_NODES=2` (new) stamps the nodes inside the chain.

### Candidates of the brief

| Candidate | Measured | Verdict |
|---|---|---|
| Stall of long submissions | 24 expands (1.2 ms): one graph 1.403 ms, three graphs of eight 1.229 | real, 0.17 ms once a frame. Back to back, a stretch stalls from about 0.7 ms (14 expands, 0.68 ms: a third of the launches; 15: most). After idle, from about 0.45 to 0.5 ms. About one launch in ten escapes |
| What ends a stretch | event record node 1.230, memset node 1.234, separate graphs 1.229, two graphs of 12 1.226; empty node 1.403, child graphs 1.402, memcpy node 1.404 | an event record or a memset node costs almost nothing on the card |
| Stream priority | 24 expands 1.398 to 1.403 ms at every priority 0 to -5 | no effect |
| Instruction-cache misses (codes of 7 to 139 KB) | kernels in turn against alone, data small: pair512 with dw512 +0.004, pair256 enc/dec +0.003, pair64 with dw64 +0.003, six other pairs within 0.001, some negative | **refuted**: at most 0.0025 ms per change of kernel |
| Cold L2 | features +0.061; eight expands with their own weights +0.0027 each | real, and part of the +0.18 |
| Tails | copies of a node without dependencies against a chain: pair 256/512 -13 to -22 %, dw 256/512 -15 to -19 %, global nodes -10 to -27 %, 64/128 -2 to -10 %, half resolution -3 to -6 % | **the largest item**, and hidden from the comparison of sum and frame because a node timed alone has its tail too |

The cause of the stall is not known. It behaves like a preemption request that is served at the next hand-over, or by saving
the SMs' state when none comes; that is a guess, nothing here proves it.

## 2. What was done

**Cutting the graph into short segments** (the brief's lead) was built first: `first` and `last` in two row ranges (13x64 +
8x40 and 15x56 + 5x48 bands times rows), event record nodes at every 0.6 ms. It gave **-0.092 and -0.060 ms** in the frame,
not 0.17: with plain halves the split itself cost 0.04 to 0.1 ms, and some segments near 0.56 ms still stalled. Dropped.

**Overlapping bands** came out of the tail measurement. Halves of the nodes 2 to 64 with only the data-flow dependencies
ran in 4.85 ms against 5.34 as a chain. With real row ranges and the whole frame:

- `native/flow.cuh` (new) reads the captured chain, recognises the five kernel families by name and argument sizes, plans
  the bands, and builds the graph with the driver API. A kernel it does not know stays whole and waits for everything.
- Phases (`probe/phase1.txt`, chain and bands): encoder without features 2.883 and 2.521 ms, last global kernel and decoder
  3.001 and 2.561, whole frame 7.547 and 6.866.
- The banded frame shows the stall rarely: cutting it into 2 to 5 graphs made it slower by 0.06 to 0.54 ms (`parts1.txt`).
- Buffers: the value field (`dw_a_`) and the up linear's output (`up_scratch_`) were shared by the levels in turn. Each
  level now has its own region inside the same allocations. No additional device memory.

### Edits by file

| File | Edit |
|---|---|
| `flow.cuh` | new |
| `nodes.cuh` | `dump_node_stamps` (`NR_NODES=2`), appended |
| `engine.cu` | `flow_replay` (new, called from `warm` in front of `cudaGraphInstantiate`); `initialize` reads `NR_FLOW`; member `flow_bands_`; include; `NR_NODES=2` in `warm`; `debug_graph` and the export `nr_debug_graph` (diagnostic, the probes need it); a trailing `0` in the launches of `features16`, `compose4`, `dw_g` |
| **outside this track:** `onepass32.cuh`, `onepass32_e4` | one line: `y0` starts at `order >> 8` (the launch's first row). Registers 128/133/128/128 as before (`-Xptxas -v`) |
| **`mid.cuh`**, `dw_g` | last argument `int start`, added to `blockIdx.x` |
| **`features16.cuh`**, `features16` | the same |
| **`resample.cuh`**, `compose4` | the same |

`flow.diff` has all of it except the new file. `window_pair_e4` needed no edit: the window grid's `top` moves the band.

### Switches

- `NR_FLOW=n` (default 6): bands per kernel. **`NR_FLOW=0` is the captured chain, the base's path** (paired difference to
  the base -0.023 and +0.049 ms with it second in the rotation; +0.12 to +0.15 ms in two of three runs with it third, where
  the base against itself read +0.015 +- 0.26).
- `NR_FLOW_INFO=1` prints the bands. `NR_NODES=2` as above.
- If the graph cannot be built the engine logs a `WARNING` and runs the chain. The log says how many kernels run in bands:
  **24 is right for today's network. Fewer means a kernel's name or arguments changed and `flow.cuh` was not told.**

V1 only. The FP16 path and the SM75 DLL are untouched.

## 3. Correctness

- Full gate on the development build: **PASS**, 154 of 154 frames bit-identical to the base's FP8 on all seven sets, second run
  identical, FP16 path identical. Mean MSE ratio 1.00 on every set. (`gate_full.txt`)
- `probe/verify.cpp`: the byte ranges each launch reads and writes, from the kernels' index arithmetic and the launch's final
  arguments, against the order the graph guarantees. 66 plans (bands 1 to 12, random settings) at each of 1920x1080, 1366x768,
  1280x720, 640x360, 3840x2160 and 1080x1920: no conflict. The access model is mine, written by hand from the kernels: it
  has to be updated with them.
- Nothing spins on memory; the only waits are graph dependencies.
- SM75-only build: 0 differing bytes from `compact_nr_sm75.dll` (720p, five frames).
- **Host side and contract**: still one `cudaGraphLaunch` on the engine's stream. Host time of `nr_enqueue` 0.03 to 0.06 ms before; the
  launch of the banded graph 0.01 to 0.03 ms against 0.005 to 0.025 for the chain. The Direct3D 12 test host in queue mode passes with the
  four-image build: 20 of 20 frames the same through the NGX DLL and through `nr_d3d12_*`.

## 4. For the integrator

1. **The gains of the other tracks will not simply add.** A job table or a better balanced launch removes a tail that the
   bands already hide. Re-measure each with `NR_FLOW` on; re-measure launch shapes too, they were tuned in a chain.
2. **A changed kernel must keep a way to start at a row**, and `flow.cuh` must know it: `read` (name, argument positions), `need` and
   `first_needed` (rows it reads), `cut` and `launch_of` (how a band is expressed), `flow_replay` (signature). Then run `verify`
   with its access model updated. Expected collisions:
   - `edges`: `onepass32.cuh`, `features16.cuh`, `compose4`. A fused features + `first` or `last` + compose needs a new kind.
   - `half`: a kernel of its own for encoder.0 and decoder.0 is unknown to `flow.cuh`; until registered, both runs are cut there.
   - `mid`: `dw_g`'s argument; a job table in `window_pair_e4` breaks "CTA i is window i", which `cut` relies on.
   - `global`: none expected. The stage stays whole kernels between the two runs of bands.
3. `flow.cuh` moves the value and up regions by finding the pointers in the arguments: `PairTail::out` must stay the last
   member and `PairHead::input` the first.

## 5. Tried and dropped

| What | Numbers |
|---|---|
| Short segments, see section 2 | -0.092, -0.060 ms |
| 67 stream launches instead of a graph | +0.41 to +0.51 ms, host 0.29 ms |
| Features in bands beside `first` | +0.08 to +0.16 ms with several root nodes in the graph (host time also up, 0.03 to 0.06 ms); with a single root 0.00 to +0.03: no gain. CTAs of 128, 352, 512, 704 threads: no better |
| Node priorities in the graph | lose the gain (+0.009 and -0.036 ms against the chain, where the same bands without them gave -0.29) |
| 2 or 3 bands | 0.15 to 0.6 ms less gained at 1080p than with 4 to 8 bands in the same run (two bands -0.09 ms against the chain with today's first band, about -0.3 with equal bands; three bands -0.37 to -0.68) |
| Band counts searched per level (about 180 candidates) | within 0.05 ms of a uniform count, not stable between runs: uniform kept |
| Rows per CTA 60 to 96, first band 0.17 to 0.5, order of insertion | inside the noise |
| Global stage in halves (timing only) | 1.635 ms against 1.499, the chain's fastest (stall-free) run |
| Leaf node behind the compose bands | slower or equal |

## 6. What remains (estimates unless marked)

- **The global stage** is now 1.5 to 1.6 ms of 6.9 and the only long run of whole launches (measured).
- **Features** run alone for 0.36 ms (measured), with the MMA units idle. Only a fusion into `first` would hide it.
- **The FP16 path (V2)** has the same shape and longer frames; the same rewrite needs row offsets in its kernels. Not tried.
- Energy per frame, given the power limit above. Not studied.

## 7. Not verified

In game (none started); any other card, in particular one with many more SMs, where six bands may be too many; `sm_89` compiles
only; a quiet machine; 1440p and 4K with the final build beyond the gate and the loaded run above; whether the stall exists
in game. The final settings were not timed at 4K through the DLL.

Documentation: the CUDA headers of toolkit 13.5 (`cuda.h`: graph nodes, `cuFuncGetParamInfo`, node priority). One web search on
compute preemption returned forum posts and papers only, nothing official on the stall; no claim here rests on it.

## 8. Reproduce

    sh swarm/r4/tools/build.sh flow final.dll                      # FULL=1: flow_full.dll, 810 s with other builds running
    sh tools/gpu.sh sh swarm/r4/flow/abm.sh 3 40 1920x1080 native/out/compact_nr.dll swarm/r4/flow/native/out/final.dll
    sh swarm/r4/flow/probe/cc.sh verify                            # then, from the root, under gpu.sh, with NR_FLOW=0:
    swarm/r4/flow/probe/verify.exe <dll> 1920 1080                 # tune, phase, parts, feat take the same arguments

`probe/`: `dec` decomposition, `clk` clocks, `stall` and `len` the stall, `prio` priorities, `sep` and `segp` segments (need the
dropped `NR_SPLIT` build for some variants), `mix` cold code, `tails`, `pipe` the upper bound, `sweep` band shapes. The `.txt` files
are the outputs quoted here; `wave*.txt` came from a search tool that `tune.cpp` replaces. "DIFFERENT OUTPUT" in `wave3.txt`
is a fault of that tool (the reference had another noise seed); `wave4.txt` onward have the corrected check, with none.

DLLs in `native/out/`: `final.dll` (development build, to merge), `flow_full.dll`, `flow_sm75.dll`.

## 9. Ledger rows

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-23 | native, V1 FP8, `compact_nr.dll` (base of round 4) | DWConv, `.qcal` | A, native | 1920x1080 | 8.754, 9.019, 9.020 ms | `ab.py` 40 rounds, three runs, two engines interleaved, machine loaded by other tracks | swarm/r4/flow |
| 2026-12-23 | native, V1 FP8, overlapping bands (`NR_FLOW=6`), four-image build | DWConv, `.qcal` | A, native | 1920x1080 | 8.200, 8.290, 8.268 ms | same runs; paired -0.716, -0.669, -0.750 ms; bit-identical | swarm/r4/flow |
| 2026-12-23 | the same two, `smoke.py` 40 frames, in turn | DWConv, `.qcal` | A, native | 1920x1080 | base 7.633, 7.983, 8.331; bands 6.963, 6.980, 7.033 ms | same session | swarm/r4/flow |
| 2026-12-23 | the same two, `ab.py` 40 rounds, one run | DWConv, `.qcal` | A, native | 1280x720 | base 4.460, bands 3.953 ms | paired -0.501 ms | swarm/r4/flow |
| 2026-12-23 | the same graph back to back / with a 4 ms pause (base kernels) | DWConv, `.qcal` | A, native | 1920x1080 | 8.853 / 7.616 ms | power limit active; memory at 12 GHz. Later, memory at 9 GHz: 7.926 / 7.854 | swarm/r4/flow |
