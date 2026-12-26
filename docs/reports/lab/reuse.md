# Lab report: reusing the bottleneck from the frame before (track `reuse`)

2026-12-27. Quality in PyTorch FP16 only; no engine kernel, no frame time. Script: `tools/replay/reuse.py`.
## Verdict

**The idea survives, as variant A**: blocks 0-3 computed on even frames, 4-7 on odd ones, the other half taken from the
frame before. Half of the bottleneck's work is saved on **every** frame, so the frame time does not alternate.

- On the two in-game sequences A adds 4.2e-5 and 1.5e-5 of MSE to FP16, where the shipped FP8 path adds 1.47e-4 and 7.6e-5
  on the same frames. Its worst frame, worst tile, shift and error flicker are below FP8's too.
- No 30 Hz shimmer was found by measurement: the error's *size* differs between even and odd frames (x1.6 to 1.8), but the part of
  it that changes sign every frame is no larger than its neighbours in frequency, and on a still picture it is 0.01 code.
- **Two conditions.** (1) A cut to another scene without a reset flag gives bad frames, up to 4e-3 when every frame is a cut, as
  if the bottleneck were left out: the engine would have to see such cuts itself. (2) At four times the motion of seq-004102 A is
  at the proposed limit: 1.44e-4 (worst frame 4.1e-4) against 0.95e-4 to 1.4e-4. On seq-003135 it stays below, 4.3e-5.
- Expected gain, **an estimate**: half of 1.4 ms on the FP8 path and of 1.6 on INT8, so 0.7 and 0.8 ms before the cost of
  storing and adding the cache.

Warping the cache by the vectors (variant C and the `w` arms) is not worth building: section "Results".

## What is cached

`x = ffn(x) + x * ffn_gain`, then `x = attn(x) + x * attn_gain`. The cache holds the raw `ffn()` and `attn()` results, never `x`: a
reused half-block is `x = cached + x * gain`, so `x` always carries the current frame's encoder. Four reused blocks fold
into `x_out = D + x_in * G`, with G the product of their eight gains and `D = x_out - x_in * G` of the frame that computed them.
Everything is computed on the first frame and after a reset.

| Arm | Computed each frame | Work saved, mean | Work saved, worst frame |
|---|---|---|---|
| **A** | blocks 0-3, then 4-7 | 50 % | **50 %** |
| B | all, then nothing | 50 % | 0 %: the frame time alternates |
| C | B, cache warped by the token's mean vector | 50 % | 0 % |
| D | odd blocks, then even blocks | 50 % | 50 % |
| E | all but blocks i with i mod 4 = n mod 4 | 25 % | 25 % |
| F | every feed-forward; attention of odd, then even blocks | 21 % | 21 % |
| P | a chain of its own, half per frame, used one and two frames late | 50 % | 50 % |
| H | one quarter of the blocks in turn | 75 % | 75 % |

F's 21 % uses the node times of `docs/reports/round4/rules.md` (feed-forward 0.78 of 1.37 ms, QKV, attention and projection 0.59).

## Results

1920x1080, 60 frames, own history per arm, same noise, against full FP16; frames 0 and 1 not counted. MSE in units of 1.0
on the 8-bit pictures; tile 64x64; shift and flicker (mean change of the error from frame to frame) in codes. Each cell:
seq-004102 / seq-003135 (mean motion 33 / 43 px a frame).

| Arm | MSE mean | worst frame | worst tile | shift | flicker | MSE even/odd | sign change every frame, codes |
|---|---|---|---|---|---|---|---|
| **A** | 4.2e-5 / 1.5e-5 | 1.2e-4 / 3.6e-5 | 3.4e-3 / 7.0e-4 | -0.06 / -0.05 | 1.11 / 0.83 | 1.80 / 1.64 | 0.094 / 0.058 |
| A warped | 3.2e-5 / 3.0e-5 | 7.1e-5 / 5.3e-5 | 2.0e-3 / 9.9e-4 | -0.21 / -0.29 | 1.01 / 0.94 | 1.74 / 1.84 | 0.105 / 0.144 |
| B | 1.8e-5 / 7.2e-6 | 8.0e-5 / 2.0e-5 | 2.9e-3 / 4.0e-4 | -0.01 / -0.02 | 0.80 / 0.61 | 0.18 / 0.12 | 0.070 / 0.049 |
| C | 1.3e-5 / 1.1e-5 | 5.2e-5 / 2.8e-5 | 2.8e-3 / 4.7e-4 | +0.04 / -0.04 | 0.76 / 0.74 | 0.13 / 0.09 | 0.150 / 0.166 |
| D | 7.6e-5 / 2.4e-5 | 1.8e-4 / 5.7e-5 | 8.0e-3 / 1.3e-3 | -0.16 / -0.09 | 1.19 / 0.82 | 1.22 / 1.18 | 0.100 / 0.058 |
| E | 3.9e-5 / 1.5e-5 | 1.3e-4 / 3.6e-5 | 4.0e-3 / 5.2e-4 | -0.08 / -0.09 | 0.94 / 0.71 | 0.82 / 0.84 | 0.073 / 0.055 |
| F | 1.7e-5 / 9.9e-6 | 4.3e-5 / 2.5e-5 | 9.9e-4 / 2.7e-4 | -0.00 / -0.02 | 0.81 / 0.67 | 1.30 / 1.27 | 0.058 / 0.044 |
| P | 5.7e-5 / 1.8e-5 | 1.5e-4 / 5.7e-5 | 4.2e-3 / 9.7e-4 | -0.03 / -0.02 | 1.22 / 0.90 | 1.70 / 1.75 | 0.097 / 0.062 |
| H | 1.2e-4 / 3.7e-5 | 3.0e-4 / 9.5e-5 | 8.2e-3 / 2.0e-3 | -0.21 / -0.13 | 1.36 / 0.92 | 1.20 / 1.18 | 0.109 / 0.066 |
| *shipped FP8* | 1.5e-4 / 7.6e-5 | 3.0e-4 / 9.1e-5 | 6.7e-3 / 1.1e-3 | +0.17 / +0.11 | 1.76 / 1.52 | 1.01 / 0.99 | 0.109 / 0.075 |
| *other noise draw* | 8.7e-6 / 8.1e-6 | 9.7e-6 / 8.5e-6 | 2.9e-5 / 1.8e-5 | 0.00 / 0.00 | 0.75 / 0.71 | 1.00 / 1.00 | 0.015 / 0.015 |
| *bottleneck left out* | 3.1e-3 / 3.5e-3 | 3.7e-3 / 3.7e-3 | 4.2e-2 / 2.4e-2 | -11.8 / -12.9 | 2.68 / 2.63 | 1.00 / 1.00 | 0.213 / 0.162 |

- The bottleneck does matter (last row). It changes slowly, which is why reuse works.
- The last column is the RMS, over 16x16 tiles, of the tile's mean error at a period of two frames. Its power over that of the other
  periods below four frames is 0.6 for A on both sequences (0.9 and 0.8 for FP8): no excess. Warping creates one: 3.7 and 5.9 for C,
  1.2 and 3.2 for A warped. Warping also helps one sequence and doubles A's error on the other. The cause was not looked for.
- What the error looks like: soft patches of slightly wrong tone, one or two tokens wide, in shadows on water and on objects near
  the camera (up to 32 codes on a pixel for A, 47 for FP8).

Other cases:

| Case | A | B | F | FP16, other noise |
|---|---|---|---|---|
| Still picture, 32 frames: mean; sign-changing part | 1.5e-6; 0.010 | 9.6e-7; 0.008 | - | 7.3e-6; 0.016 |
| Every 4th frame, vectors composed, 125 px a frame (004102): mean, worst | 1.4e-4, 4.1e-4 | 5.6e-5, 2.1e-4 | - | 9.1e-6 |
| The same, 166 px (003135) | 4.3e-5, 7.8e-5 | 1.7e-5, 4.6e-5 | - | 8.2e-6 |
| 30 pairs of other scenes, the frame that reuses: mean, worst (both phases) | 1.1e-5 and 1.0e-5, 4.4e-5 | 1.2e-5, 4.6e-5 | 7.7e-6, 3.0e-5 | 9.7e-6 |
| Cut from one sequence to the other, no reset flag: frames 1 to 4 | 4.2, 2.7, 3.2, 0.6 e-4 | 0.0, 1.2, 0.2, 0.3 e-4 | - | 9e-6 |
| The same with the flag: frames 1 to 4 | 0, 2.4, 3.8, 1.9 e-5 | 0, 3.1, 0.4, 2.0 e-5 | - | 9e-6 |
| 30 scenes in a row, a cut at every frame, no flag: mean, worst | 1.4e-3, 4.0e-3 | 1.1e-3, 7.9e-3 | 8.2e-4, 2.5e-3 | 9.5e-6 |

**After a reset, compute two frames in full.** The first frame has no history and the second has, which moves the bottleneck's
result: with one full frame the second is off by +0.8 code (A) and +1.6 (B) on the mean of the 30 pairs; the pairs above have two
(`--settle 2`). On seq-004102 this changes nothing past the first frames (4.1e-5 against 4.2e-5).

## Method

- Harness check, seq-004102, byte for byte: the baseline equals the unmodified model of `replay.py --paths torch --seed-history own`
  (12 frames), and the cache code with everything computed (`none`) equals the baseline (60 frames).
- The FP8 row: `native/out/compact_nr.dll` of the main tree through `replay.py --paths fp8 --keep`, scored by the same code.
- Fast motion: every 4th frame, vectors followed back through the skipped ones (the older field read where the newer one points).
  Sound for camera motion; what was hidden in between has a wrong vector, for all arms alike.
- Pairs: 4K pictures and vectors halved to 1080p; previous frame twice, then the current one, which alone is counted.
- RTX 5060 Laptop, checks under `tools/gpu.sh --check`, 3.6 GB at most. Crops for the eye: `examples/` in the track's worktree, untracked
  (input, FP16, variant, 8 x error around grey; worst tile).

## What an engine implementation needs (from reading the code, nothing tried)

Today `initialize` captures `pipeline()` once, `flow_replay()` may rewrite the capture in bands, and `enqueue` launches the one
`resources_.replay`. The frame slot carries per-frame values, but not which kernels run.

- **Three replays instead of one**: full, even, odd. `pipeline()` takes the variant, is captured three times over the same buffers, and
  each capture goes through `flow::read_chain`, `plan` and `build`. `enqueue` picks one: full when `use_history` is false, for two
  frames after that, and after `nr_set_params`; else by parity. No per-frame graph update is needed. `cudaGraphNodeSetEnabled` on one
  graph is the other route; it still needs the added kernels in the chain and one call per switched node and frame.
- **`flow.cuh` needs no new rule**: kernels it does not know are `OTHER`, whole launches that wait for everything in front.
- **New work per frame**: keep `x_in` of the computed half, store `D = x_out - x_in * G`, apply `x = D + x * G` for the other half and
  write its E4M3 image, as the epilogue of `GLOBAL_CONTRACT` and `GLOBAL_PROJECT` does. The residual state is FP16 on both paths. Two
  D and one `x_in`, 540 x 1024 halves each: 3.3 MB at 1080p.
- **What holds one graph today** must learn of three: destruction, `nr_debug_graph` and the node tools, the tuners. The gate and the
  identity checks need the switch off by default, since a frame would depend on parity. Creation takes longer.
- **Cuts without a flag** need a detector, for example the mean change of the bottleneck's input. Its answer is on the card when the CPU
  has already chosen the graph, so it can only correct the next frame; choosing on the same frame needs a cheap test on the CPU's
  side or a branch on the card. Open, and the main design question.

## Not measured

Any time in the engine; reuse on top of FP8 or INT8 (whether the errors add, whether the cache feeds rounding back); real night, interior
or interface content in sequences longer than two frames; how often games cut without a reset flag; other sizes than 1080p; the
picture judged by eye in motion; the Vulkan backend. The sequences show one game in daylight.
No ledger row was written (the track may not touch it): the two tables are to be entered when the round is joined.

## Addendum, the same day: which blocks change least, and caching those

The model author's question: measure what each block adds and how much of it changes between frames, keep the ones that change most running, cache the others and refresh them every N frames.
`reuse.py --blocks`, and arms `S<blocks>@N` (refreshes spread over the frames). First 40 frames of each sequence, which are harder for A than the 60 above.

**What changes.** Mean of 0 to 7: each half-block's raw result times the gains behind it, in percent of the bottleneck's output, and its change after one frame:

| seq-004102 / seq-003135 / 30 other scenes | blocks 0 to 4 | 5 | 6 | 7 |
|---|---|---|---|---|
| feed-forward: change | 2.5 to 4.8 / 2.0 to 3.8 / 1.7 to 2.8 | 6.8 / 5.1 / 3.9 | 11.4 / 8.6 / 6.4 | **24.1 / 17.5 / 13.4** |
| attention: change | 1.5 to 2.6 / 1.2 to 1.7 / 1.1 to 1.6 | 3.1 / 2.5 / 2.0 | 4.8 / 3.8 / 3.2 | 9.5 / 7.5 / 8.1 |

- The order holds on all three sets: the last two blocks carry most of the change. Not minor in itself: in one frame a feed-forward's result changes by 25 to 56 % of its own size, an attention's by 10 to 32 %.
- The change keeps growing with age: after 8 frames it is 1.6 to 3.4 times that of one frame.

**What it does to the picture.** MSE against full FP16, seq-004102 / seq-003135, by the work saved on every frame (blocks counted as equal):

| Saved | Cached, refreshed every | MSE | Idea |
|---|---|---|---|
| 31 % | 0 to 4, 2 frames | 3.1e-5 / 1.1e-5 | both |
| 38 % | 0 to 5, 2 | 3.5e-5 / 1.2e-5 | both |
| 38 % | 0 to 3, 4 | 7.7e-5 / 2.1e-5 | stable blocks |
| 44 % | 0 to 6, 2 | 4.3e-5 / 1.4e-5 | both |
| **50 %** | **all, 2 (arm A)** | **5.0e-5 / 1.5e-5** | halves in turn |
| 50 % | 0 to 4, 5 | 1.13e-4 / 3.0e-5 | stable blocks |
| 50 % | 3 to 7, 5 | 1.91e-4 / 3.7e-5 | the blocks that change most, as a control |
| 56 % | 0 to 4, 10 | 2.1e-4 / 5.7e-5 | stable blocks, older |
| 58 % | 0 to 6, 3 | 8.7e-5 / 2.3e-5 | both |
| **67 %** | **all, 3 (thirds in turn)** | **9.9e-5 / 2.5e-5** | |
| | *shipped FP8, 60 frames* | *1.5e-4 / 7.6e-5* | |

- **The choice of blocks helps, the age of the cache matters more.** At 50 % saved, the stable blocks are 1.2 to 1.7 times better to cache than the last five; caching every block for one frame is twice as good again.
- One block cached alone, refreshed every 4 frames: 1.3e-5 to 3.7e-5 and 6.4e-6 to 1.1e-5, block 0 the cheapest and block 7 the dearest on both sequences. Leaving block 7, or 6 and 7, always on takes 9 to 30 % off A's error
  for 6 to 12 points less saved.
- Attention refreshed less often than the feed-forward (4 against 2 frames) is worse than thirds: 1.3e-4 / 3.1e-5.
- **Thirds in turn save two thirds (at most 0.97 ms of 6.2) and stay under the FP8 path's mean error**; their worst 64x64 tile on seq-004102 equals FP8's (6.7e-3). Not tried on them: fast motion, cuts, a still picture.
