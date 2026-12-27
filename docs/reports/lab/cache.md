# Caching the deep blocks between frames: a test on real gameplay (2026-12-27)

The model author's proposal: run the network over continuous gameplay, watch every MLP and every attention block, find which change least and how fast they diverge, then cache those and refresh them
every N frames. This report is the answer. It follows `reuse.md`, which studied the 8 global blocks on two short captures. **Sections 1 to 4 are
PyTorch in FP16; section 6 is the engine, where a first form was built the same day.**

## Short answer

1. **The hypothesis holds: the deeper, the more stable.** Over all 60 modules (MLP and attention or DWConv of the 30 blocks), averaged over the two main clips, the 8 that change least are the 8 attentions of the global blocks.
2. **In those blocks the MLPs change 2 to 2.5 times more than the attentions**, and they are 54 % of the time. A cached MLP is worth little after 2 or 3 frames; an attention lasts longer.
3. **Best fixed schedule: each global block every second frame, half of the blocks in turn.** It saves half of the stage on every frame. On all eight clips its mean error is 4 to 22 times lower than that of the FP8 path
   we ship. Every third frame still beats FP8 on all eight.
4. **Driving is not the hard case.** Fast camera turns on foot and sudden changes are. A jump detector that forces a full pass fixes the sudden changes.
5. **What it brings, measured in the engine**: 6.21 to 5.54 ms on the FP8 path, 8.41 to 7.43 on the RTX 30's path (on this RTX 5060). Off by default. A hard cut without a reset flag costs one bad frame.

## The test

- Clips cut from the 30 fps gameplay video the author named, 4K scaled to 1080p, run with history as in a game: each output is warped by the vectors and fed to the next frame.
- Motion vectors: RAFT, current to previous frame. The author's `dataset_b` code was not in what we received, so the method was checked against ten of the 150 vector files we have: median error 0.1 to 1.4 pixels at 4K, same direction.
- Reference: the full network in FP16. Yardstick: the released FP8 DLL on the same frames. Error: MSE between 8-bit pictures, in units of 1e-5.

| Clip | Frames | What is hard in it | Median motion, pixels a frame |
|---|---|---|---|
| walk | 300 | fast camera turns by the water | 24 |
| neon | 300 | coloured light that changes | 8 |
| road, day | 200 | driving, low sun | 13 |
| highway, night | 300 | driving, headlights and street lamps | 35 |
| plane | 210 | fall over a city, then a hard cut | 8 |
| explosion | 150 | cut, blast, sparks, parachute | 29 |
| map | 300 | the map opens over a night scene | 0 |
| forest | 200 | dense leaves, sudden turns | 6 |

## 1. Which modules change least

Change of a module's output after one frame, relative to its size (walk / neon). 0 is identical; unrelated frames give about 1 to 1.4.

| Level | Resolution | MLP | Attention or DWConv |
|---|---|---|---|
| `first`, `encoder.0`, `decoder.0`, `last` | full, 1/2 | 0.48 to 0.65 / 0.43 to 0.65 | 0.30 to 0.68 / 0.21 to 0.65 |
| 64 channels | 1/4 | 0.52 to **1.23** / 0.39 to 1.00 | 0.34 to 1.11 / 0.24 to 0.91 |
| 128 | 1/8 | 0.71 to 1.13 / 0.52 to 0.88 | 0.34 to 0.59 / 0.24 to 0.42 |
| 256 | 1/16 | 0.60 to 0.97 / 0.38 to 0.71 | 0.29 to 0.76 / 0.19 to 0.53 |
| 512 | 1/32 | 0.50 to 0.76 / 0.32 to 0.53 | 0.26 to 0.47 / 0.17 to 0.35 |
| **Global blocks, 1024** | 1/64 | 0.41 to 0.52 / 0.29 to 0.37 | **0.16 to 0.24 / 0.11 to 0.19** |

- Inside the global stage it also holds: block 7's attention is the most stable module of the network. It is also one of the largest, so its small relative change is still a large absolute one. That is why `reuse.md`, which
  measured absolute change, ranked block 7 last. Both are right; for a cache, the picture decides (section 3).
- Clip by clip: on walk and on the day road the 8 most stable modules are exactly the 8 global attentions. On neon and on the night highway most of them are, with two or three attentions of the decoder among them.

## 2. When the cache goes stale

Mean of the 8 global blocks, change against the cached output after n frames:

| | 1 | 2 | 3 | 5 | 8 | 15 | 30 |
|---|---|---|---|---|---|---|---|
| Attention, walk | 0.20 | 0.28 | 0.33 | 0.39 | 0.46 | 0.54 | 0.63 |
| Attention, road | 0.14 | 0.20 | 0.25 | 0.30 | 0.36 | 0.43 | 0.49 |
| MLP, walk | 0.47 | 0.61 | 0.70 | 0.80 | 0.89 | 1.01 | 1.11 |
| MLP, road | 0.34 | 0.47 | 0.56 | 0.67 | 0.77 | 0.88 | 0.97 |

There is no plateau to exploit: the largest step is the first frame, then the drift slows but never stops. After 15 frames an MLP's output has nothing left in common with the cached one. This is at 30 fps; at 60 the
picture moves half as much between frames, so the same N should cost less (not measured).

## 3. What it does to the picture

Mean error. "Saved" is the part of the global blocks' work, blocks counted as equal.

| Schedule | Saved | walk | neon | road | night | plane | explosion | map | forest |
|---|---|---|---|---|---|---|---|---|---|
| **Every block, 2 frames, halves in turn** | 50 % | 6.1 | 2.5 | 1.9 | 2.1 | 1.6 | 5.7 | 0.5 | 1.7 |
| **The same with the jump detector** | 42 to 50 % | 5.2 | 2.2 | 1.9 | 1.9 | 1.4 | **2.9** | 0.5 | 1.5 |
| Every block, 3 frames, thirds in turn | 66 % | 14.0 | 5.5 | 4.3 | 3.7 | 4.0 | 13.4 | 1.1 | 3.3 |
| Blocks 0 to 4 only, 5 frames | 50 % | 16.8 | 7.1 | 5.7 | 4.0 | 4.6 | 17.6 | 1.3 | 4.3 |
| Refresh all when the input has drifted by 0.4 | 46 to 89 % | 3.8 | 3.5 | 3.2 | 3.2 | 3.3 | 1.8 | 1.7 | 2.2 |
| *Released FP8 path* | – | *22.3* | *32.2* | *33.2* | *23.3* | *14.5* | *21.4* | *11.6* | *10.8* |

- **A small N on everything beats a large N on the stable blocks.** At the same 50 %, caching only blocks 0 to 4 for 5 frames has 1.9 to 3.1 times the error of halves in turn. Age costs more than the choice of block.
- **MLPs or attentions alone**, every second frame: walk 5.2 and 3.4, neon 2.0 and 2.0. Attentions refreshed every 8 frames, the literal form of the proposal: walk 26.5, neon 12.7.
- **The worst frame** of halves in turn is 2.8e-4 on walk and 5.9e-4 on the explosion, against 5.9e-4 and 18.9e-4 for FP8. On the forest it is worse than FP8's (2.7e-4 against 1.6e-4) until the jump detector is on (1.2e-4).
- **Worst places**: FP8 spreads its error as grain; a stale cache makes a soft patch of wrong tone, one or two cells of 64 pixels wide. The worst 64x64 tile of halves in turn is above FP8's on the night drive (8.0e-3 against 4.0e-3),
  the plane and the forest. To be judged by eye in motion.

**Which level to cache.** Each level alone, reused every second frame, walk, 60 frames, error of the reused frames:

| `encoder.4` | global | `decoder.4` | `encoder.3` | `decoder.3` | `encoder.2` | `decoder.2` | `encoder.1` | `decoder.1` | `last` | `encoder.0` | `first` | `decoder.0` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2.6 | 4.0 | 4.3 | 6.6 | 9.1 | 15.9 | 19.0 | 23.3 | 38.9 | 42.2 | 65.7 | 85.0 | 88.3 |

The error rises almost in order from the bottom to the surface. **The 512-channel level caches as well as the global blocks** and costs another 0.41 ms: the next candidate. Moving the cache along the motion vectors
lowered the error at every level tried, from 128 channels to the bottom (`decoder.3` 9.1 to 4.5, global 4.0 to 2.8). For the global blocks alone `reuse.md` found the opposite on one capture of two, so that is not settled.
From 128 channels up to the surface, caching is not worth it.

## 4. Sudden changes

The detector compares the global stage's input with the frame before; if it moved by more than half of its size, three frames are computed in full (the history needs them to settle).

| | Halves in turn, worst frame | With the detector |
|---|---|---|
| Hard cut between two captures, frame of the cut | 42e-5 | 0.05e-5 |
| Explosion | 59e-5 | 20e-5 |
| Forest, sudden turn | 27e-5 | 12e-5 |

It never fired on the day drive or the map (which fades in). Elsewhere it added 1 to 7 points of work, 7 on the explosion. The threshold was chosen on these clips and nowhere else.

## 5. What the decision costs on the card

A stand-in frame of 60 kernels, 40 of them skippable, RTX 5060 Laptop, three runs of 54 rounds, medians:

| | Time |
|---|---|
| 20 kernels, nothing decided | 1229 to 1245 us |
| The same, drift computed as well | 1240 to 1263 us |
| The card decides by itself (conditional graph node) and skips | 1189 to 1244 us |
| The CPU waits for the answer | 1258 to 1265 us, with the CPU blocked meanwhile |
| All 60 kernels | 3319 to 3411 us |
| The card decides and computes the 40 | 3466 to 3553 us |

So measuring the drift costs next to nothing, skipping costs nothing we can see, and a conditional branch that is taken costs about 0.15 ms here. A fixed schedule needs no decision at all: a counter on the CPU is enough.

## 6. In the engine (`NR_REUSE=1`, off by default)

As the author describes it, with one change. The engine records its frame as a CUDA graph and replays it; it now records **three** instead of two, over the same weights and one fixed cache of about 3 MB on the card:

- **full**: first frames, after a reset or a jump. Fills the cache.
- **even**: computes blocks 0 to 3, reads 4 to 7 from the cache.
- **odd**: computes blocks 4 to 7, reads 0 to 3.

A counter on the CPU picks one. With only "full" and "cached", slow and fast frames would alternate; here every frame saves the same. The first two frames after a reset or a change of parameters are full.

| RTX 5060 Laptop, 1080p, 60 frames a second | Without | With | Paired difference |
|---|---|---|---|
| FP8 | 6.212 ms | 5.543 | -0.661, -0.697 (two runs, order turned) |
| INT8, the RTX 30's path | 8.407 | 7.432 | -0.834 (one run) |
| FP8, with the 16-channel ends as well | 6.285 | 4.837 | -1.439 (one run) |
| INT8, with the 16-channel ends as well | 8.462 | 6.367 | -1.974 (one run) |

| Error against the engine's FP16 path, x 1e-5, mean / worst frame | walk | explosion |
|---|---|---|
| FP16 with the cache (PyTorch had said 6.1 and 5.7) | 5.9 / 32 | 5.6 / 65 |
| INT8 without, with | 2.0 / 3, 7.4 / 32 | 2.1 / 3, 7.3 / 77 |
| FP8 without, with | 23.9 / 65, 28.3 / 90 | 20.9 / 201, 26.5 / 209 |

- The errors add, roughly: on top of FP8 the cache is a fifth to a quarter more, on top of INT8 it is most of the error, which stays a third of FP8's.
- Card memory: 12 to 20 MB more. Switched off, the bytes are the released DLL's on the three paths at three sizes; switched on, the first two frames are the full network's.
- It is in the pre-release `v0.2.0-test3`, as the switch "Faster" of the loader's panel (§D62).
- Not run: the pictures with the 16-channel ends as well, the race checkers on the two extra graphs, the RTX 20 and the RTX 40 images, half resolution, a game.

**The jump** is measured on the card. The CPU reads the answer at the next frame without waiting, and then asks for two full frames. On three hard cuts without a reset flag, the change the cache makes to the
FP8 picture is 33 to 70 on the frame of the cut, 4 to 8 on the next and 2 to 3 after that; without the detector PyTorch had 42, 27 and 32 on the first three. The conditional node would spare the first one too, for its 0.15 ms.

Next, if it is accepted: the 512-channel level in the same rotation.

## Not known yet

- How often games cut without telling, and how often the detector fires in play for nothing.
- How it looks in motion. Videos of the engine's FP8 path with and without the cache were made on walk, night, explosion and neon. On stills of the square that changes most in each: on walk a shoulder and an arm paler
  for one frame while the camera turns; on the explosion at most a slight change of tone in the water; nothing seen on the other two. The user's verdict, on the videos and in the game, is awaited.
- Other games, 60 fps, sizes other than 1080p. The clips are compressed video with estimated vectors, not a game's own.

## Reproduce

`tools/replay/layers.py` (sections 1, 2 and the levels), `tools/replay/reuse.py` (schedules: `A`, `A!0.5`, `S0-1-2-3-4-5-6-7@3`, `S0-1-2-3-4@5`, `X0.4`), `tools/probes/drift_graph.cu` (section 5). The clips and vectors are not in the repository.
