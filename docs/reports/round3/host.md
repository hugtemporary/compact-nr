# Round 3, track `host`: the time around the network in game; intensity through the adapter and the host

2026-12-22. Machine A (RTX 5060 Laptop GPU 8 GB, driver 621.47, i7-13620H), GTA VI in LarpMoreBetter 0.8.1 built
from source (`third_party/larp-more-better`, branch `compact-nr-direct`, working tree, not committed), 1920×1080,
DLSS balanced (render 1120×624), no frame generation, route `route-short.txt`, zone "island-road".

## 1. Result first

**The premise of the task does not hold: the two intermediate copies cost 0.06 ms a frame, not a millisecond.**
The pass's time on the card was measured with timestamp queries in the host's two lists and CUDA events in the
adapter (new, `LARP_COMPACT_NR_TIMING`). Medians over the 40 s of the island road:

| Part of a frame, on the card | Before (legacy path) | After (direct path) |
|---|---|---|
| Input list: barriers, picture and motion vectors into the adapter's buffers | 0.085 ms (three runs) | 0.055 ms (0.054 to 0.056, three runs) |
| Input fence, engine, output fence, the queue's wait ("net") | 8.39 to 8.41 ms | 8.39 ms (same engine, same fences) |
| of which the engine on its CUDA stream (motion decode + network; CUDA events, mean) | 7.99 to 8.01 ms | 7.97 ms |
| of which the two hand-overs between the Direct3D queue and CUDA (net mean less engine mean) | **0.42 to 0.46 ms** | 0.45 ms |
| Output list: adapter's buffer into the picture | 0.089 to 0.091 ms | 0.059 to 0.061 ms |
| Copy of the motion vectors at the upscaler dispatch (title's list, not in the sum) | 0.018 ms | 0.018 ms |
| **The pass, input list to end of output list** | **8.57 to 8.59 ms** (three runs) | **8.50 ms** (run `r3-direct3`) |

Legacy: runs `r3-t-legacy-olddll`, `r3-legacy2`, `r3-legacy3`. Direct: `r3-direct3` (the clean one); the two other
direct runs with timing were taken while the processor was loaded (one by this track's own `cargo build`), their
list times are the same (0.054 to 0.056 and 0.060 to 0.061 ms) and their hand-over longer (0.47 to 0.57 ms).

So of the "9.5 ms a frame for 8.2 ms of network" of the ledger:

- 8.0 ms is the engine itself (the 8.2 ms of the log line is the engine plus about half of the hand-overs: it is
  taken by a thread that watches the two fences).
- **0.42 to 0.46 ms is the hand-over between the graphics queue and CUDA, twice a frame** (the queue signals the input
  fence, CUDA's wait on it ends, the engine runs, CUDA signals the output fence, the queue's `Wait` ends). It is the
  largest part of the time around the network and nothing in the host or the adapter shortens it: it is what the
  driver and the system need to pass the card from one context to the other. It grows when the processor is
  loaded by other programs (0.47 to 0.57 ms in the two runs taken while compilers ran), so part of it is
  processor-side wake-ups.
- 0.17 ms was the four full-frame copies and the copy of the vectors into the adapter's buffer (legacy path);
  **0.11 ms now** (direct path): the two intermediate textures and their copies are gone, **0.06 ms a frame
  saved** in the two lists (0.07 to 0.09 ms on the whole pass, 8.57 to 8.59 against 8.50 ms), and 16 MB of card
  memory.
- **The rest, about 0.9 ms (9.5 less 8.6), is not in the pass at all**: it is in the title's own part of the
  frame. With the pass on, that part (start of one frame's input list to the next, less the pass) measured 28.5
  to 28.9 ms in the three timed runs where the card was busy 93 to 97 % of the time, against a 27.4 ms median frame with
  the pass off this morning. Whether it is the engine's presence (1 GB more of the card's memory), the title's
  work resuming after the card ran CUDA, or the processor, is **not settled, and could not be today**: since the
  afternoon the zone is processor-limited with the pass off (§3), so "off" no longer measures the card.

**Frame rate: the direct path cannot be told from the legacy path in a bench run.** 0.07 ms of 37 ms is far
below the run-to-run spread (legacy 37.1, 37.3, 37.7, 39.8 ms median frame; direct 37.2, 37.6, 44.3 ms). And the
off state of this afternoon is slower than the on state (38.1 to 40.7 ms median, the card busy 68 to 73 %): the
zone is no longer card-limited without the pass, with the program of before this round as with the new one, so
the ledger's "36.3 fps off against 27.1 on" cannot be re-measured today. The statement that holds is the card
times above. Runs: §3.

**The picture is unchanged.** On eight frames dumped on the direct path with `LARP_COMPACT_NR_DUMP_CHECK=1`, the
network's input equals the picture as the title made it and the picture shown equals the network's output, byte
for byte (maximum difference 0 on all eight; §4).

**Intensity is plumbed** from `LARP_COMPACT_NR_INTENSITY` (and a file read while the game runs) through
`nr_d3d12_set_intensity` into `NrFrame.intensity` with `NR_INTENSITY`: verified by the adapter's log in a game
run (§5). **The end-to-end effect on the picture is untested**: the engine of this track ignores the field.

## 2. What changed

### Adapter (`swarm/r3/host/native/vodka_bridge.h`, `.cpp`; the files this track owns)

The ABI number stays 1 and the seven old entries are byte-for-byte what they were. Six entries are added; a host
looks the names up (`GetProcAddress`) and falls back to the old entries where they are missing, so an old host
runs the new DLL and the new host runs an old DLL.

| Export | Contract |
|---|---|
| `uint32_t nr_d3d12_features()` | Bit set: 1 host-barrier entries, 2 intensity, 4 buffers, 8 engine time. Returns 15 |
| `int nr_d3d12_record_input_copies(bridge, list, color, motion, motion_width, motion_height)` | The same copies as `nr_d3d12_record_input`, **without any barrier on the caller's textures**: the caller leaves `color` and `motion` readable by a copy where the call is recorded (legacy `COPY_SOURCE`, or an enhanced-barrier layout that holds the `COPY_SOURCE` access) and takes them back itself. The adapter records barriers for its own shared buffers only. `color`: `R8G8B8A8` typeless, UNORM or UNORM_SRGB (the codes are copied as they are; the footprint carries the texture's own format), at least the engine's size. `motion`: as before (RG16F or RG32F), or null |
| `int nr_d3d12_record_output_copy(bridge, list, output, left)` | The output buffer into `output`, which the caller leaves writable by a copy (legacy `COPY_DEST` or a layout that holds it). Only the columns from `left` to the engine's width are written, at the same place (0: the whole picture; half the width: the split view) |
| `void nr_d3d12_set_intensity(bridge, float)` | Sticky; clamped to 0.0 to 2.0; sets `NR_INTENSITY` and `NrFrame.intensity` on every frame enqueued from then on. Never called: the flag is not set (the engine uses 1.0). **Extension to RULES.md: a NaN takes the flag away again** (the host needs a way back to "not set") |
| `void* nr_d3d12_buffer(bridge, which, uint32_t* pitch)` | The adapter's shared buffers, borrowed `ID3D12Resource` pointers (0 input RGBA8, 1 output RGBA8, 2 motion as the title made it) and their row pitch, for a host that reads back what the network took and gave. They rest in `COMMON`; a list that only copies out of one needs no barrier |
| `int nr_d3d12_engine_time(bridge, float* mean_ms, uint32_t* frames)` | The engine's own time on its CUDA stream (between the input fence's wait and the output fence's signal: motion decode and network), from CUDA events: mean over the frames finished since the last call. The first call turns the events on; never called, nothing is recorded |

Also: `NR_D3D12_LOG=1` in the environment makes the adapter say on standard error what it hands the engine
(`flags`, `NrFrame.intensity`) for the first three frames and at every change. Read once, at `nr_d3d12_create`.

By function, in `vodka_bridge.cpp`: `Bridge` (new members: `intensity_set`, `intensity`, `spans`, `timing`,
`time_sum`, `time_count`, `log…`; `collect()`; the destructor frees the events), new helpers `copy_in_bare` and
`require_picture`, `nr_d3d12_create` (reads `NR_D3D12_LOG`), `nr_d3d12_enqueue` (events around the engine's work
when timing is on; intensity into the frame; the log), and the six new functions at the end of the file.

### Edits outside the files this track owns

- `native/nr.h` (the `intensity` track owns it; same text as RULES.md): `NR_INTENSITY = 4` and `float intensity;`
  after `motion_scale_y`. Take the `intensity` track's.
- `native/engine.cu`, `Engine::enqueue`, one line: the flag mask `~(NR_RESET | NR_MOTION)` became
  `~(NR_RESET | NR_MOTION | NR_INTENSITY)`. **The base engine rejects a frame with an unknown flag** ("invalid
  frame addresses, flags or pitches"), so without this the plumbing could not be run. The flag is accepted and not
  applied here. Take the `intensity` track's `engine.cu`; drop this edit.
- Consequence for the integrator: an adapter with `nr_d3d12_set_intensity` on top of an engine that still rejects
  the flag makes the host give the pass up at the first frame with an intensity set (logged). The two belong
  together.

### Host (`third_party/larp-more-better`, working tree, not committed)

`crates/larp-gpu/src/compactnr.rs` only (and the one-line `host.rs` change of this morning, kept). Before/after
copies: `swarm/r3/host/compactnr.rs.before-r3`, `host.rs.before-r3`, `larp-before-r3.diff` (the working tree's
diff against `4c7a2ac` as this track found it).

- **Direct path** (default where the engine has the entries): `make()` asks the adapter for its entries and its
  two buffers and no longer makes the two textures; `present_frame()` brackets the title's picture with the
  host's own enhanced barriers (`crate::barriers::bracket`, as before) and has the adapter copy from it and into
  it. The copy of the motion vectors (ours, legacy states) is taken to `COPY_SOURCE` and back around the call.
  Dump and sequence capture read the adapter's buffers (`CopyBufferRegion`), so their files are what they were.
- **Legacy path** kept whole: `LARP_COMPACT_NR_PATH=legacy`, or an engine without the entries.
- **Settings added** (documented in the file's header): `LARP_COMPACT_NR_INTENSITY`,
  `LARP_COMPACT_NR_INTENSITY_FILE`, `LARP_COMPACT_NR_PATH`, `LARP_COMPACT_NR_TIMING`,
  `LARP_COMPACT_NR_DUMP_CHECK`, `LARP_COMPACT_NR_IDLE` (a measurement: the engine is made and given no frame).
- **Timing** (`Stamps`, `stamps()`, `stamps_make()`, `Stamps::written()`): six timestamp queries (around the
  input list, around the output list, around the vector copy at the dispatch), resolved behind the output list,
  a CSV line a frame. Nothing is recorded unless the setting names a file.
- **Intensity** (`set_intensity()` public, `intensity()`, `intensity_file()`, `Engine::intensity_told`): told to
  the adapter when it changes, also after the engine is made again for another size.
- `dispatched()`: two timestamp queries around the vector copy when timing is on. Nothing else changed there.

### Tools (`tools/ingame/`, mirrored in the test copy's `compactnr-tools\`)

`run.ps1`: `-Intensity <v>`, `-IntensityFile <file>` (outside a `-Bench` run the default file is
`compactnr\intensity.txt`: nothing changes while it does not exist), `-LegacyPath`, `-Timing <file>`,
`-DumpCheck`, `-Idle`, `-AdapterLog`, `-Priority <class>`, `-Exe <name>`. `bench.ps1` passes them on, closes a
process named `larp*` (so `-Exe larp-before-r3.exe` is closed too) and also prints the adapter's log lines.
New: `set-intensity.ps1 <v|off>` writes `compactnr\intensity.txt`.

## 3. Runs in game

Fifteen game starts (the brief asked for about a dozen; two were spoiled by processor load and three were added
to find out why "off" was slow). All through `tools/gpu.sh`; `tasklist` showed no `larp*.exe` left after each.
Zone "island-road", 40 s. "Card busy": mean of `nvidia-smi` utilisation over the zone. `H`: game process at
priority class High (`-Priority High`), with the other processes' use of the processor sampled during the zone
(0.33 to 0.53 of 16 cores in every `H` run: quiet).

| # | Tag (`logs\bench-<tag>.log.err`) | State | fps | Median frame | 1% low | Card busy | Note |
|---|---|---|---|---|---|---|---|
| 1 | `r3-t-legacy-olddll` | on, legacy, DLL of before, timing | 26.7 | 37.1 ms | 22.4 | 96 % | new host, old DLL: the fallback works |
| 2 | `r3-t-direct` | on, direct, timing, dump check, intensity | 20.5 | 40.5 ms | 6.0 | 78 % | **spoiled**: this track's `cargo build` ran beside it |
| 3 | `r3-off1` | off | 25.2 | 39.1 ms | 18.5 | 73 % | |
| 4 | `r3-legacy1` | on, legacy | 26.7 | 37.3 ms | 21.7 | 96 % | |
| 5 | `r3-direct1` | on, direct | 26.2 | 37.6 ms | 20.1 | 96 % | |
| 6 | `r3-idle1` | engine made, no frame given | 28.2 | 35.0 ms | 21.6 | 81 % | |
| 7 | `r3-off2` | off | 24.3 | 40.3 ms | 15.1 | 68 % | |
| 8 | `r3-legacy2` | on, legacy, timing | 26.1 | 37.7 ms | 16.8 | 93 % | |
| 9 | `r3-direct2` | on, direct, timing | 22.0 | 44.3 ms | 12.3 | 81 % | processor-limited (title's part 35.5 ms); load of other processes not sampled |
| 10 | `r3-off3` | off, H | 24.7 | 40.7 ms | 14.3 | 68 % | quiet machine: still slow |
| 11 | `r3-idle2` | engine made, no frame given, H | 26.9 | 36.5 ms | 19.3 | 77 % | |
| 12 | `r3-direct3` | on, direct, timing, H | 26.6 | 37.2 ms | 19.2 | 95 % | the clean direct run |
| 13 | `r3-split` | on, direct, split view, dump check, sequence, H | 25.3 | 39.2 ms | 18.5 | 91 % | functional test (§4) |
| 14 | `r3-off-oldexe` | off, `larp-before-r3.exe`, H | 26.4 | 38.1 ms | 19.6 | 73 % | the program of before: the same slow "off" |
| 15 | `r3-legacy3` | on, legacy, timing, H | 24.9 | 39.8 ms | 18.8 | 89 % | |

Reference, this morning (ledger, 14:47 to 14:59 local time): off 36.2 and 36.3 fps (27.6 and 27.3 ms, card busy
96 %), on 27.1 to 27.3 fps (36.8 to 37.0 ms, 97 %).

**What the runs say.**

- Pass on, legacy against direct: no difference a bench run can show (see §1).
- **"Off" is 38 to 41 ms today, slower than "on" (37 to 38 ms), with the card a third idle.** Not this track's
  build (run 14: the program of before does the same; and with the pass off none of the changed code runs), not
  the other tracks' compilers (runs 10 and 14: 0.4 to 0.5 core used by everything else, game at priority High).
  The frame times fit one reading: the title's processor side now needs 35 to 44 ms a frame in this zone,
  varying by several milliseconds from run to run, and the card needs about 27 ms without the pass and 36 ms
  with it; so off, idle and on all land between 35 and 44 ms and the card's share of the time is 68 to 73 %,
  77 to 81 % and 81 to 96 %. This morning the processor side was under 27 ms.
- What changed between the morning's rows and these runs was not established. Known: the user's own session in
  the test copy rewrote `lmb.toml` at 16:52 (the bench reads it and overrides only resolution, upscaler, mode,
  frame generation, Reflex, V-Sync and the frame cap); the processor's performance counter read 84 to 138 % of
  nominal during a run (so it is power- or heat-limited at times); six other tracks were at work. **Until the
  zone is card-limited again without the pass, a frame-rate comparison of off against on means nothing here**,
  and the two "idle" runs (which were to say what the engine's mere presence costs) are not interpretable either:
  35.0 and 36.5 ms, faster than "off", which only shows the run-to-run spread of a processor-limited zone.
- The card times of the pass (§1) do not depend on any of this: they are taken on the card's own clock between
  our lists.

Per-part medians of every run with timing (ms; `swarm/r3/host/work/timing.py`, files in `swarm/r3/host/logs/`):

| Run | Path | in | net | out | vectors at dispatch | pass | engine (mean) | hand-overs | title's part | period |
|---|---|---|---|---|---|---|---|---|---|---|
| `r3-t-legacy-olddll` | legacy | 0.085 | 8.407 | 0.089 | 0.018 | 8.588 | (old DLL: no events) | | 28.58 | 37.18 |
| `r3-legacy2` | legacy | 0.085 | 8.401 | 0.091 | 0.018 | 8.578 | 8.012 | 0.424 | 28.90 | 37.54 |
| `r3-legacy3` | legacy | 0.085 | 8.391 | 0.090 | 0.018 | 8.567 | 7.988 | 0.457 | 31.16 | 39.76 |
| `r3-t-direct` (spoiled) | direct | 0.056 | 8.560 | 0.061 | 0.018 | 8.680 | 8.230 | 0.474 | 33.02 | 41.70 |
| `r3-direct2` | direct | 0.054 | 8.657 | 0.060 | 0.018 | 8.772 | 8.156 | 0.570 | 35.51 | 44.50 |
| `r3-direct3` | direct | 0.055 | 8.389 | 0.059 | 0.018 | 8.503 | 7.974 | 0.446 | 28.54 | 37.08 |

The present thread's own time inside the pass (recording two lists, `nr_d3d12_enqueue`, the queue's `Wait`):
0.38 to 0.57 ms a frame (medians 0.12 to 0.17, 0.15 to 0.25, 0.11 to 0.17 ms for the three steps). It is not on
the card's critical path where the card limits (the lists and the engine's work are queued long before the card
reaches them), but it is processor time of the thread that presents.

When the processor is short (runs 2 and 9) the engine itself reads 8.16 to 8.23 ms and the hand-overs 0.47 to
0.57 ms: the pass gets about 0.2 to 0.3 ms longer on the card.

## 4. The picture

Run `r3-t-direct` (direct path, `-Dump … -DumpCheck`): every 300th frame given to the network, four pictures are
read back: the adapter's input buffer, its output buffer, the title's picture in the input list (before the pass)
and the same texture behind the output copy (what is shown). `swarm/r3/host/work/dumpcheck.py`:

| Frame | output − input (mean, codes) | input against the title's picture | shown against output |
|---|---|---|---|
| 300 | +11.82 | max difference 0 | max difference 0 |
| 600 | +7.26 | 0 | 0 |
| 900 | +4.25 | 0 | 0 |
| 1200 | +5.62 | 0 | 0 |
| 1500 | +8.60 | 0 | 0 |
| 1800 | +6.60 | 0 | 0 |
| 2100 | +8.50 | 0 | 0 |
| 2400 | +12.40 | 0 | 0 |

So on the direct path the network is given exactly the title's picture and the title's picture becomes exactly
the network's output: the legacy path's two extra copies carried the same bytes. The engine is the same code on
both paths (same DLL, same buffers), and its lift is the known one (+4 to +12 codes, ledger). The pictures are in
`swarm/r3/host/dump-direct/` (24-bit BMP: the alpha byte is not compared). A pixel comparison of old path against
new path across two game runs is not possible: the game is not deterministic from run to run (water, traffic).

**Split view and sequence capture on the direct path** (run `r3-split`: `-Split -Dump … -DumpCheck -Seq … -SeqAt
700 -SeqFrames 6`): on nine dumped frames the input equals the title's picture, the right half of what is shown
equals the output and the left half equals the title's picture (maximum difference 0 everywhere;
`dumpcheck.py <folder> split`). The sequence `seq-001546` is complete (6 of 6 frames, vectors 1120×624 finite,
`.out.rgba` the network's whole picture: lift +6.1 to +6.3 codes on the whole and +6.0 to +6.1 on the left
half, as the layout says). `swarm/r3/host/work/seqcheck.py`. The sequence was not replayed through
`tools/replay`.

## 5. Intensity

**Interface.** `LARP_COMPACT_NR_INTENSITY=<0.0 to 2.0>` (not set: the adapter is never called, the flag is not
set, today's picture). `run.ps1 -Intensity <v>`. Read at the start; a value that is no number is refused with a
warning and the engine is told nothing. Out-of-range numbers are clamped (host and adapter).

**While the game runs.** The host's settings menu (F10) changes a setting live through three things: an entry in
`crates/larp-settings-core/src/registry.rs` (`SettingId`, kind `Live`, e.g. `Sharpening`), a link in
`crates/larp-hle/src/settings/overlay.rs` (`Link::Kept { …, takes: Takes::Now }`) and a hook that calls the
consumer (`larp_gpu::dof::set_enabled` through `set_dof_change_hook` in `crates/larp-hle/src/settings.rs` and
`modules/d3d12x.rs`), plus the `lmb.toml` key and the menu's texts. For intensity that is five files in three
crates and a menu entry to design: not small, **not done**. What is done instead, and is all the menu entry would
need on this side:

- `larp_gpu::compactnr::set_intensity(Option<f32>)`, public: the engine is told at the next frame.
- `LARP_COMPACT_NR_INTENSITY_FILE=<file>`: read four times a second; a number is the intensity, `off` (or
  nothing) takes the setting away, no file means the start's value. `run.ps1` names
  `compactnr\intensity.txt` by itself outside a `-Bench` run, and `compactnr-tools\set-intensity.ps1 0.5` (or
  `off`) writes it. The file stays from one start to the next: delete it or write `off` to go back.

**Test of the plumbing** (run `r3-t-direct`: `-Intensity 0.5 -IntensityFile … -AdapterLog`, the file written by a
script while the game ran: `0.75`, then `off`, then `banana`, then deleted). From `logs\bench-r3-t-direct.log.err`:

```
compact NR: intensity: changed by the file intensity=Some(0.75)
nr_d3d12: frame serial=1 flags=0x7 (reset=1 motion=1 intensity=1) NrFrame.intensity=0.7500 size=64
nr_d3d12: frame serial=2 flags=0x6 (reset=0 motion=1 intensity=1) NrFrame.intensity=0.7500 size=64
compact NR: intensity: changed by the file intensity=None                        (the file says "off")
nr_d3d12: frame serial=354 flags=0x2 (reset=0 motion=1 intensity=0) NrFrame.intensity=0.0000 size=64
WARN compact NR: intensity: …intensity.txt says "banana", which is no number from 0.0 to 2.0: the engine is told nothing
compact NR: intensity: changed by the file intensity=Some(0.5)                   (the file is gone: the start's value)
nr_d3d12: frame serial=898 flags=0x6 (reset=0 motion=1 intensity=1) NrFrame.intensity=0.5000 size=64
```

(The game took longer to start than the script waited, so the file already said 0.75 at the first frame.) The
field arrives in the `NrFrame` handed to `nr_enqueue` with the flag, follows every change within a quarter of a
second, and the flag goes away again. **Not tested: any effect on the picture.** The engine built here accepts
the flag and does nothing with it (the dumps of that run show the usual lift at 0.5 and 0.75). After the
integrator joins this adapter with the `intensity` track's engine, one run with `-Intensity 0` (output must equal
input: `dumpcheck.py` prints "output − input mean +0.00") and one with `-Intensity 0.5` settle it.

## 6. Build, deploy, reproduce

- **Adapter and engine DLL**: `swarm/r3/host/native/` is a copy of `native/`'s sources with the edits of §2.
  `$env:CUDA_PATH = 'C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5'; .\build.ps1` there: the
  four-image build passes (23 min 29 s while other tracks were compiling), result
  `swarm/r3/host/native/out/compact_nr.dll` (33,559,040 bytes). For the integrator: `vodka_bridge.h` and
  `vodka_bridge.cpp` are self-contained; they need only `NR_INTENSITY` and `NrFrame.intensity` in `nr.h`.
- **Host**: in `third_party/larp-more-better`, `cargo build --release -p larp` (5 min 45 s to 8 min here, with
  the machine loaded) gives `target\release\larp.exe`.
- **Deployed** in `<test copy>` (the test copy, nothing else
  touched): `bin\larp.exe` (this build; the one of before is `bin\larp-before-r3.exe`),
  `compactnr\compact_nr.dll` (this track's; the one of before, which is `native/out/compact_nr.dll`, is
  `compactnr\compact_nr-before-r3.dll`), `compactnr-tools\` identical to `tools/ingame/` (plus the generated
  `lmb-bench.toml`). The `Play - compact NR ….cmd` files are unchanged and now run the direct path.
  To go back: copy the two `-before-r3` files over `larp.exe` and `compact_nr.dll`; or keep the new files and
  start with `run.ps1 -LegacyPath`.
- **Reproduce the breakdown**: `sh tools/gpu.sh powershell -File <copy>\compactnr-tools\bench.ps1 -NR on -Tag x
  -Timing <file.csv>` (add `-LegacyPath` for the path of before), then
  `python swarm/r3/host/work/timing.py <file.csv> <copy>\logs\bench-x.log.err`. The picture check: add
  `-Dump <folder> -DumpCheck`, then `python swarm/r3/host/work/dumpcheck.py <folder>`.
- Raw material: `swarm/r3/host/logs/` (timing CSV files, series result lines, build logs), the bench logs
  `<copy>\logs\bench-r3-*.log.err` and `.gpu.csv`.

## 7. Tried and dropped, limits, unverified

**Tried and dropped, or looked at and left.**

- *Copying the motion vectors straight from the title's texture at the dispatch into the adapter's buffer* (no
  ring of copies, no second copy at the present): the two copies cost 0.018 ms and a share of 0.055 ms. Nothing
  to gain; the ring stays.
- *Shortening the hand-over.* 0.42 to 0.46 ms a frame is the largest item around the network. Roughly, from the
  three clocks (a thread's wake-up is in two of them): the log's thread sees input fence to output fence in 8.2 to 8.3 ms, the engine's own events say 8.0 ms
  and the card's clock says 8.4 ms from the end of the input list to the start of the output list; so about
  0.2 to 0.25 ms pass between the queue's signal and the end of the engine's signal, and about 0.15 to 0.2 ms
  between the output fence being signalled and the queue running the output list. Both are the driver's and the
  system's (CUDA's wait on a Direct3D fence, the queue's `Wait` on a fence CUDA signals). The host already does
  what it can: the engine's work is enqueued and the output list is submitted before the card reaches them. No
  change tried: nothing on our side of the two APIs is in that time. It is the price of running the network in
  CUDA under a Direct3D 12 presenter, and the NGX route with the same engine will pay it too.
- *What the engine's presence costs the title* (`-Idle`: engine made, 1 GB of card memory taken, no frame
  given): built and run twice, not interpretable today (§3).
- A menu entry for the intensity: not done (§5).

**Limits and what is unverified.**

- **Intensity end to end: untested** (the engine here ignores the field). The plumbing down to `nr_enqueue` is
  verified.
- **The 0.9 ms outside the pass is not explained**, and the off-against-on frame rates of the ledger could not
  be re-measured: the zone is processor-limited today without the pass (§3). To settle it when the zone is
  card-limited again (check: card busy 96 % with the pass off): `bench.ps1 -NR off`, `-NR on -Idle`,
  `-NR on -Timing <file>`, alternating; "idle" less "off" is the engine's presence, and the title's part of the
  CSV (`rest_us`) less "idle" is what the title loses by sharing the card with CUDA every frame. A heavier
  render (`-Scale native`) would make the card the limit again at the price of another memory load; not tried
  (run budget).
- The timestamp queries bracket our two lists; a copy's cost that the driver defers beyond the list's end would
  be counted in the next part. The sums agree with the frame period (pass + title's part = period by
  construction), so nothing is lost, only possibly attributed to the neighbour.
- The direct path was run only on this install's picture format (`R8G8B8A8_UNORM`, 28) and vector format
  (`R16G16_FLOAT`). Typeless and sRGB pictures and RG32F vectors are accepted by the code, never seen.
- A change of resolution in game, the watchdog, HDR output and a session by hand were not exercised (as before).
  Frame generation 2x was not run on the direct path (the pass's lists are the same; what it reads is the same
  texture).
- The D3D12 debug layer was not on in any run: the barrier mix (the host's enhanced barriers on the title's
  picture, the adapter's legacy barriers on its own buffers, in one list) is the mix the legacy path already
  had, and no device removal or error was logged in 15 runs.
- `nr_d3d12_engine_time` and `NR_D3D12_LOG` are measurement aids. The events cost two `cudaEventRecord` a frame
  and only when a host asks; without `LARP_COMPACT_NR_TIMING` nothing is recorded (runs 4, 5).
- Not rebuilt or measured: the SM75-only DLL (`build.ps1 -Sm75Only`); the adapter is the same source in it.
- Headless speed of this DLL against the base was not taken (`ab.py` reads `native/out/`, read-only for this
  track): the engine's source is the base's but for the flag mask, and in game its events read 7.97 to 8.01 ms.

**Scratch kept**: `swarm/r3/host/dump-direct/` and `dump-split/` (one frame's four pictures each; the rest was
deleted after the check), `seq-direct/seq-001546/` (`meta.json` and `frames.jsonl`; the frames were deleted after
the check), `logs/`, `work/` (the scripts), `native/` (sources and the built DLL).

## 8. Ledger rows (ready to paste)

```
| 2026-12-22 | in game, **the pass's time on the card by parts**, legacy path (two textures of the host's between the title's picture and the adapter): timestamp queries around the host's two lists (`LARP_COMPACT_NR_TIMING`), engine time from CUDA events in the adapter (`nr_d3d12_engine_time`); medians over zone "island-road" (40 s, 995 to 1069 frames a run), three runs | DWConv, `.qcal` and `.gcal` present | A, native (FP8) | 1920×1080 | pass 8.57 to 8.59 ms a frame | input list 0.085 ms; end of input list to start of output list 8.39 to 8.41 ms, of which engine on its stream 7.99 to 8.01 ms (mean) and the two hand-overs between the Direct3D queue and CUDA 0.42 to 0.46 ms; output list 0.089 to 0.091 ms; motion vectors copied at the dispatch 0.018 ms; present thread's own time in the pass 0.38 to 0.57 ms. GTA VI, DLSS balanced (render 1120×624), no frame generation, history and vectors on. Host: `compact-nr-direct` working tree of round 3 | [docs/reports/round3/host.md](../../docs/reports/round3/host.md) |
| 2026-12-22 | same, **direct path** (adapter entries `nr_d3d12_record_input_copies` / `nr_d3d12_record_output_copy`: the adapter copies from and into the title's picture, the host keeps the barriers), one clean run (`r3-direct3`, 1064 frames); two more runs under processor load | DWConv | A, native (FP8) | 1920×1080 | pass 8.50 ms a frame | input list 0.055 ms (0.054 to 0.056 over three runs), output list 0.059 ms (0.059 to 0.061), net 8.39 ms, engine 7.97 ms, hand-overs 0.45 ms. Against legacy: 0.06 ms less in the two lists, 0.07 to 0.09 ms less on the pass, 16 MB less card memory. Under processor load (two runs): engine 8.16 to 8.23 ms, hand-overs 0.47 to 0.57 ms, pass 8.68 to 8.77 ms | [docs/reports/round3/host.md](../../docs/reports/round3/host.md) |
| 2026-12-22 | in game, frame rate, zone "island-road", evening (17:30 to 19:20 local): pass off, on by the legacy path, on by the direct path, and the engine made but idle; 15 starts | DWConv | A, native (FP8) | 1920×1080 | off 24.3 to 26.4 fps (median frame 38.1 to 40.7 ms, four runs); on legacy 24.9 to 26.7 fps (37.1 to 39.8 ms, four runs); on direct 22.0 to 26.6 fps (37.2, 37.6, 44.3 ms); idle 26.9 and 28.2 fps (36.5, 35.0 ms) | **The zone was processor-limited without the pass** (card busy 68 to 73 % off, 77 to 81 % idle, 81 to 96 % on; 96 to 97 % in the rows of 14:47 to 14:59), with the program of before round 3 as with the new one, at priority High on a quiet machine as without: these rows do not measure the pass and **do not replace the rows of the morning**. Cause not established (the user's session rewrote `lmb.toml` at 16:52; processor performance counter 84 to 138 % during a run). Legacy and direct are not separable by frame rate (0.07 ms of 37) | [docs/reports/round3/host.md](../../docs/reports/round3/host.md) |
| 2026-12-22 | in game, the picture on the direct path: read-back of the adapter's input and output buffers, of the title's picture before the pass and of what is shown (`LARP_COMPACT_NR_DUMP_CHECK=1`), 8 frames full picture and 9 frames split view | DWConv | A, native (FP8) | 1920×1080 | n/a (quality) | input = title's picture, shown = output (right half with the split; left half = title's picture): maximum difference 0 on all 17 frames, R G B compared. Lift output − input +4.3 to +12.4 codes (the known one). Sequence capture on the direct path: 6 of 6 frames, complete | [docs/reports/round3/host.md](../../docs/reports/round3/host.md) |
```

The intensity plumbing test is not a measurement of the engine: no row.

## 9. Doc text (proposed)

**`docs/INTEGRATION.md` §I9**, replace the paragraph "The two intermediate textures exist because …" by:

> Since round 3 the frame goes by two adapter entries that leave the barriers to the host
> (`nr_d3d12_record_input_copies`, `nr_d3d12_record_output_copy`, §I14): the adapter copies from and into the
> title's picture itself, and the two intermediate textures are gone. The older entries and the path through the
> two textures remain (`LARP_COMPACT_NR_PATH=legacy`, or an engine DLL without the new entries). Steps 1 and 4
> of "A frame" above describe that legacy path.

and add to "Settings": `LARP_COMPACT_NR_INTENSITY` (0.0 to 2.0; not set: the engine is told nothing),
`LARP_COMPACT_NR_INTENSITY_FILE` (read four times a second while the game runs), `LARP_COMPACT_NR_PATH=legacy`,
`LARP_COMPACT_NR_TIMING=<file>`, `LARP_COMPACT_NR_DUMP_CHECK=1`, `LARP_COMPACT_NR_IDLE=1`.

**`docs/INTEGRATION.md`, new §I14. Round 3: the time around the network, and the adapter's new entries
(2026-12-22)**

> Report: `docs/reports/round3/host.md`; numbers in the ledger.
>
> **Where the time goes.** Timestamp queries around the host's two lists and CUDA events in the adapter
> (`LARP_COMPACT_NR_TIMING=<file>`, `run.ps1 -Timing`; `swarm/r3/host/work/timing.py` reads the file) give, a
> frame at 1080p on machine A: engine on its stream 8.0 ms; the two hand-overs between the Direct3D queue and
> CUDA (input fence to the engine's start, the engine's end to the queue running again) 0.42 to 0.46 ms
> together; the host's lists 0.17 ms on the legacy path and 0.11 ms on the direct one; the copy of the motion
> vectors at the dispatch 0.02 ms. The pass is 8.57 to 8.59 ms on the card by the legacy path and 8.50 ms by the
> direct one. The "8.2 ms" of the log line is the engine plus part of the hand-overs.
>
> So the two intermediate copies of §I9 were 0.06 ms, not the 1.3 ms between the network's time and the frame's
> loss. Of those 1.3 ms, 0.4 are the hand-overs, 0.2 were copies, and about 0.9 are not in the pass: the title's
> own part of the frame is that much longer with the pass on (28.5 to 28.9 ms against a 27.4 ms frame without
> it). Not explained: the engine's memory (1 GB of 8), the card going back and forth between two contexts every
> frame, or the processor. `LARP_COMPACT_NR_IDLE=1` (engine made, no frame given) is there to tell the first
> from the others; the runs of that day could not, because the zone had become processor-limited without the
> pass (card busy 68 to 73 %, 38 to 41 ms a frame against 27.4 ms earlier the same day; same with the program of
> before; cause not established).
>
> **The hand-over is the floor for a CUDA engine under a Direct3D 12 presenter**: nothing on the host's or the
> adapter's side of the two APIs is in it, and it grows to 0.5 to 0.6 ms when the processor is loaded. The NGX
> route with the same engine pays the same.
>
> **Adapter entries added** (`native/vodka_bridge.h`; ABI number unchanged, a host looks the names up and falls
> back): `nr_d3d12_features`, `nr_d3d12_record_input_copies`, `nr_d3d12_record_output_copy` (with a left column:
> the split view), `nr_d3d12_set_intensity` (a NaN takes the setting away), `nr_d3d12_buffer` (the shared
> buffers, for read-back), `nr_d3d12_engine_time`. `NR_D3D12_LOG=1` makes the adapter say what it hands the
> engine. An old host runs the new DLL and the new host runs an old DLL (run in game).
>
> **Intensity.** `LARP_COMPACT_NR_INTENSITY` at the start; while the game runs, `compactnr\intensity.txt`
> (`compactnr-tools\set-intensity.ps1 0.5`, or `off`), read four times a second, and
> `larp_gpu::compactnr::set_intensity` for a menu entry that does not exist yet (it needs an entry in
> `larp-settings-core`'s registry, a link in `larp-hle`'s overlay, a hook, the `lmb.toml` key and the texts).
>
> **The picture is the same on both paths**: on 17 frames read back, the network's input is the title's picture
> and what is shown is the network's output, byte for byte (`LARP_COMPACT_NR_DUMP_CHECK=1`,
> `swarm/r3/host/work/dumpcheck.py`).

**`docs/INTEGRATION.md` §I10**: `bin\larp-before-r3.exe` and `compactnr\compact_nr-before-r3.dll` are the files
of before round 3; `compactnr-tools\set-intensity.ps1` is new; `run.ps1` has `-Intensity`, `-IntensityFile`,
`-LegacyPath`, `-Timing`, `-DumpCheck`, `-Idle`, `-AdapterLog`, `-Priority`, `-Exe`.

**`docs/DECISIONS.md`**, a decision: "The in-game frame goes by adapter entries that leave the barriers to the
host (direct path); the old entries stay for old hosts. Measured gain 0.06 ms a frame: taken for the simpler
frame and 16 MB, not for speed." And an open question: "About 0.9 ms of the frame's loss with the pass on is in
the title's own part of the frame; cause not established (§I14)."

**`AGENTS.md` §4b**, in "It runs in game", replace "the 1.3 ms around the network (two copies exist only for the
adapter's legacy barriers)" by: "the time around the network is measured (INTEGRATION §I14): 0.4 ms hand-over
between the queue and CUDA, 0.1 ms copies (the two extra copies are gone: 0.06 ms), and about 0.9 ms in the
title's own part of the frame, unexplained".

**`docs/measurements/README.md`, "How to reproduce"**: add the two commands of §6 (timing run and
`timing.py`), and the warning that the island-road zone must be checked for "card busy 96 %" with the pass off
before a frame-rate comparison is trusted.
