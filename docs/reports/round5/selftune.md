# Round 5, track selftune: a search for the plan inside the DLL (DECISIONS D45, step 2), a prototype, off

## State

2026-12-26. Done as a prototype, off unless `NR_SELFTUNE=1`. Nothing is open in the code; "What it is not" below lists what was left out.
Next step for whoever resumes: the two late pictures at each creation (below), then a run beside a real game, which nobody has made.

## Result

Machine A (RTX 5060 Laptop, driver 621.47), 1920x1080, one-file DLL (development image), the repository's own host at 60 frames a second, V1
unless said. No game, no NGX core. The machine was shared with builds and possibly with its user.

- **It works end to end.** Started on a slower default (`NR_FLOW=0`) it found, confirmed, served and kept `NR_FLOW=6` in five runs of five in queue mode and one of one in
  list mode (measured gain 0.27 to 0.48 ms); on V2 `m16n8k16` (`NR_V2_FLOW` 0 to 6, 30 a second) with 64 pairs, 0.94 and 0.96 ms, and with 24 pairs it refused the same plan (1.27 +- 0.46: not
  beyond the noise). Every picture compared (hash of every frame, queue mode) is the one of the run without the search.
- **The frame's thread.** Longest enqueue call while an engine was made, checked or released, machine quiet: **0.92 ms** over six runs (up to 1.30 while the search did nothing).
  An engine made the plain way (`nr_create_ex`, `nr_destroy` on another thread): 17 to 49 ms at each creation, 9 to 126 ms at each release. On a busy machine (the long run below): 7.9 ms while
  making, 5.6 ms while doing nothing.
- **Not free of visible effects.** Two pictures at each creation came 14 to 23 ms after their call instead of 8 (three before the last change): a missed refresh or two at 60 a second.
  The call is not held; the card is busy with the new engine's warm-up. This does not meet D45's "never a visible stall": **it stays off**.
- **Memory.** A second engine takes 1.16 GB at 1080p with the pool (5843 MiB free before, 4537 with it and the check's buffers: 1.3 GB). Weights are not shared: the file is 223 MB,
  each engine packs it by its plan. On 8 GB a search needs 2.3 GB free (1.3 + 1 GB of margin): beside many games it will never run.

| Host, 60 a second, V1 | evaluate: median / p99 / max ms | picture: median / p99 / max ms |
|---|---|---|
| search off, 1300 frames | 0.295 / 0.598 / 1.818 | 7.84 / 8.88 / 11.22 |
| search on, 1081 frames (before the last change) | 0.303 / 0.597 / 1.613 | 8.23 / 14.25 / 19.60 |
| the same again | 0.298 / 0.554 / 1.801 | 8.20 / 13.83 / 22.00 |
| search on, as committed, 1141 frames | 0.286 / 1.008 / 1.996 | 8.01 / 10.68 / 22.64 |
| list mode, search on, 961 frames | 0.069 / 0.163 / 0.813 | the network's picture is one frame late by design |

**Bursts, not explained.** One of the long runs without the search (90 s) had seconds of late pictures (up to 98 ms); two runs with it had such bursts too (up to 112 and 115 ms, call up to
19 ms), both while a candidate was being timed. Something outside the search makes them in the first case; that it is the same in the others is likely and **not proven**.

**The whole list** (`same`, 48 pairs, 160 s, machine busy): 12 of 16 candidates answered, none better, no false winner; not finished in the time given. Pictures: identical
(5400 compared).

## How it works

`ngx/src/selftune.{h,cpp}` holds the policy, `vodka_bridge` the mechanism, `engine.cu` the hand-over.

1. After 300 frames a thread of ours reads card, driver, builds and memory. It goes on only with steady frames (at most one interval in ten above 1.3 times the
   median) and room: `2.15 x network + 1 ms` in the interval for a check, `1.15 x network + 0.5` for a timing. At 120 a second at 1080p on this card there is no room: no engine is made.
2. A second engine is made, every call that can hold the driver's lock in a quiet moment (`native/pace.cuh`): stream empty, 45 % of the interval left; uploads in
   pieces of 1 MB; memory from a pool that stays between candidates.
3. **Bytes first**: four frames are made a second time by the candidate behind the output fence, from a copy of the input, with the history and seed the serving engine had;
   output and history are compared on the card, word by word. One differing word: refused.
4. Then the candidate makes at most one frame in eight in the serving engine's place: history (a copy), seed and parameters go over and come back, on the same stream. No reset.
   Its time is compared with the frames before and behind it. The first candidate is the serving plan itself ("control"): its difference is the method's bias.
5. Better means: more than 0.02 ms and 0.3 % of the network, 3 standard errors, against both neighbours, and a sign test; and the same again with a new engine and new frames. Then the
   candidate serves from the next frame on, and the old engine is released.
6. The plan is kept as `<folder>\<size>-<hash of the card's name>.plan` with card, SMs, plan build, driver, DLL (size and time) and path, and a checksum. The same head: used
   at the next creation, and no search if that one was finished. Another head: the defaults are served and the stored plan is the first candidate. A journal beside it names
   candidates that were begun, so that one that took the process down is not tried again.

Kill switches: `NR_SELFTUNE` absent or not 1; a file `STOP` in the folder (looked at every second); `NR_PLAN` or a `compact_nr.plan` beside the engine (the user's own plan wins).

## What happens when (ngx/run_tune_tests.sh)

| Case | Seen |
|---|---|
| Feature released and made again behind frame 70, 90, 110, 200, 400 | 30 to 39 ms, once 265 ms (an engine to give back); pictures go on |
| Released behind frame 80, 130, 260 | 30, 242, 52 ms |
| Device removed behind frame 80, 130, 260 (`RemoveDevice`) | release 44, 178, 48 ms; no hang, no crash |
| Candidate's creation refused; access violation in it | search ends, frames go on, pictures the same |
| Access violation in a candidate's frame | the layer's rule for any fault in the engine: pictures pass through from there on; release 2.0 s (its wait for the fence) |
| Stored file cut, garbage, empty, with refused or out-of-range switches, a folder in its place, the store's folder a file | creation goes on, pictures the same |
| Margin larger than the card; 120 frames a second | no engine is made |

If the search's thread does not end within 8 s of a release, it and the engine are left as they are (not provoked in a test).

## Off

Without the switch the feature calls `nr_d3d12_enqueue` as before. Engine DLL of these sources against the round's bases, `contract.py`, 1920x1080 and 1280x720:
**bit-identical on V1, V2 `m16n8k16` (`NR_FP16=1`), V2 `m16n8k8` (SM75-only DLL on A)**. `ngx/run_tests.sh 60 <base.dll> "" one` on the
one-file DLL as committed: 47 of 48 PASS; `one_list_debug_layer` is DIFFERENT by its debug-layer messages with 12 of 12 pictures identical, as in every build since round 3 (`merge/t4.md`, `merge/pack.md`).

## Files

- Mine: `native/pace.cuh`, `ngx/src/selftune.h`, `ngx/src/selftune.cpp`, `ngx/test/tune_host.cpp`, `ngx/run_tune_tests.sh`, `tools/selftune/{stall,calls}.cu` (probes).
- **`native/flow.cuh`**, `build()`: one line, `nrpace::step();   // r5/selftune`, ahead of `cuGraphInstantiate`. Without `nr_create_like` on this thread it tests one thread-local pointer.
- `native/engine.cu`, all marked `r5/selftune`: include of `pace.cuh`; `upload`; `EngineResources` (`pool`, `release`, `allocate`, destructor); `Engine::like`, `hand_over`,
  `history_address`, `seed`; `mark`; `release_calibrated`; `warm`; the block of exports behind tune-core's.
- `native/nr.h`: `NrLike`, `nr_create_like`, `nr_hand_over`, `nr_pool_*`, `nr_destroy_paced`, `nr_history`, `nr_driver_version`. `nr_create_ex` and `nr_plan_used` are untouched.
- `native/vodka_bridge.{h,cpp}`: `nr_d3d12_create` and `nr_d3d12_enqueue` are now thin callers of `create_bridge` and `enqueue_frame` (same calls, same order, with null); `nr_d3d12_create_plan`, `nr_d3d12_tune_*`.
- `ngx/src/common.{h,cpp}` (entries bound), `feature.{h,cpp}` (`make_engine`, `fail`, destructor, one call in `run_network_calls`), `ngx/build.ps1` (one source more).

## Reproduce

`powershell ngx/build.ps1 -OneFile` (`NR_DEV_ARCH=sm_120`), then in `ngx/test`: `cl /O2 /EHsc /MT /std:c++17 /DUNICODE /D_UNICODE tune_host.cpp /Fe..\out\tune_host.exe /link d3d12.lib
dxgi.lib dxguid.lib winmm.lib`; `sh ngx/run_tune_tests.sh`. The store is `ngx/out/tune/store`; the user's `%LOCALAPPDATA%` was never written.

## Tried and dropped

- `nr_create_ex` and `nr_destroy` on another thread: the numbers above. The calls one by one (`calls.cu`, launch of the other thread, max): `cudaMalloc` 128 MB 10.8 ms, `cudaFree`
  7 to 8.6 ms, also with the frame's stream idle, a 32 MB upload 17 ms, in 1 MB pieces 6; graph instantiation, stream creation, synchronizing an own stream: under 0.8.
- A lower priority for the search's thread: not done on purpose, it holds the driver's lock at times.

## What it is not

- Not run in a game, with a second program on the card, on an RTX 20, 30 or 40, or with the four-image or SM75-only one-file DLL.
- Two late pictures at a creation remain. Untried ways: the warm-up in smaller pieces (its first pass is where they fall), a pass that is spread over frames.
- "Paused when unsteady" acts on the next look at the times (20 ms) and on the last interval, not on a drop that has only begun.
- A host that never leaves room for a check never gets a search. Weights are not shared.
- The step after D45: switches that only change the graph (`NR_FLOW*`) need no second engine, only a second graph over the same buffers: no memory, no hand-over. Not tried.

## Ledger rows

| Date | GPU | Size | Variant | What | Value | Method |
|---|---|---|---|---|---|---|
| 2026-12-26 | RTX 5060 Laptop | 1920x1080 | V1 | enqueue call while a second engine is made or released by plain calls, max | 49 / 126 ms | `tools/selftune/stall.cu`, 60 and 120/s, 16 creations |
| 2026-12-26 | RTX 5060 Laptop | 1920x1080 | V1, one run V2 | the same with `NR_SELFTUNE=1`, machine quiet, max | 0.92 ms | `ngx/test/tune_host.cpp`, 60/s, 6 runs, 21 creations |
| 2026-12-26 | RTX 5060 Laptop | 1920x1080 | V1 | memory of a second engine | 1164 MiB | `stall.cu`, `cudaMemGetInfo` |

## Text proposed for docs/

NATIVE N17, in place of "not built": "A search on the player's card exists as a prototype, off (`NR_SELFTUNE=1`, `ngx/src/selftune.h`): it makes a second engine beside the running one, checks
its bytes, times it on one frame in eight and keeps a plan that wins. It still delays two pictures at each creation. Report: `reports/round5/selftune.md`."
TODO, D45 step 2: "prototype on `r5/selftune`; open: the late pictures at a creation, a run beside a game."
