# Round 3, track `ngxroute`: the integrated state in game; the NGX DLL loaded by the host; the F10 intensity slider

2026-12-22, 21:57 to 23:25 local. Machine A (RTX 5060 Laptop GPU 8 GB, driver 621.47, i7-13620H). GTA VI in the
LarpMoreBetter test copy `<test copy>`, 1920×1080, DLSS balanced
(render 1120×624), bench runs of `compactnr-tools\bench.ps1` (routes `route-short.txt` and `route-canal.txt`),
game at priority High in the timed runs. Engine: the merged round-3 `native/out/compact_nr.dll` (SHA-256
`889d3d49…`, the same file as the deployed one). Every game start and every GPU program went through
`sh tools/gpu.sh`. 15 game starts (three of them added to find out why frame generation generated nothing, one to check the
final build). No game is left running.

Machine load during the runs: other programs used 0.8 to 1.4 of 16 cores (a browser, Discord, a Moonlight
streaming client), the card held 1.2 to 1.3 GB before the game started and 7.6 to 7.7 GB of 8 with the game and
the engine. Absolute times are noisy; the comparisons below are between runs taken back to back.

## 1. Result first

**Task A, the integrated state in game.**

1. **It runs, the log is clean** (no "given up" in any run). **The engine is not faster in game than before the
   round: 7.97 to 8.24 ms a frame on its stream** (CUDA events, means over a zone; five runs), against 7.97 to
   8.01 ms measured the same way for the engine of before round 3 by the `host` track this afternoon. The 0.3 to
   0.4 ms expected from the round are not there in game. Headless, tonight, the same two DLLs interleaved read 8.19 against
   7.88 ms (−0.30 ms): the gain is there headless and does not show in game (§3.1). The pass on the card is 8.40 to 8.75 ms on the direct path (island road).
2. **Intensity works end to end, and `set-intensity.ps1` changes it while the game runs.** Still camera, same
   view, one run: output less input **+6.38 codes at 1.0, +3.08 at 0.5, −0.01 at 0** (means over three frames
   each). **At 0 the direct route is not an exact pass-through**: 3.7 to 3.8 % of the pixels differ from the
   input, by up to 12 to 17 codes (§3.2). That is the engine's, not the host's.
3. **Frame generation 2x: the pass runs under it and the log has no failure of ours, but no frame was generated**
   (`presented_per_real=1.00` through the whole run; Streamline reports "out of VRAM"). **This is not the pass
   and not the new build**: with the pass off, and with the host build of before round 3, frame generation
   generated nothing either tonight (§3.3). This afternoon the same settings generated (2.00). So "frame
   generation 2x with the integrated state" is **not verified**: the machine did not generate frames tonight
   in any state.

**Task B, the NGX DLL loaded by the host (`LARP_COMPACT_NR_ROUTE=ngx`).**

- **It works.** The host loads `nvngx_dlssnr.dll` itself with `LoadLibraryExW`, makes the five calls with a
  parameter map of its own written in Rust, hands the presented 8-bit picture, the title's motion vectors and
  its queue. NVIDIA's NGX core is not loaded, no signature or hash is looked at, no registry value is read or
  written. The NGX DLL was **not changed** (the file deployed is `ngx/out/nvngx_dlssnr.dll` as the
  `ngx` track left it). The direct route is unchanged and stays the default.
- **The picture is the direct route's, bit for bit.** 30 consecutive frames captured in game on each route from
  the engine's first frame, replayed offline through the engine driven directly: **0 pixels differ on either
  route** (§4.2). So the engine is deterministic from a reset, and the two routes give the same bits for the
  same frames.
- **It costs 0.11 to 0.14 ms a frame more on the card** than the direct route (pass 8.55 and 8.58 ms against
  8.44 and 8.45 ms, island road, four runs interleaved; §4.3), and 0.1 to 0.35 ms more of the present thread's
  own time.
- **List mode (the plain NGX protocol, `ngx-list`) is not one frame late in game but mostly two**, with pictures
  repeated and dropped; the network takes 21 to 23 ms a frame on its own queue beside the title, and about 8 % of the
  frames are not taken (each a history reset). In numbers in §4.4. It is selectable for comparison and should
  not be used for play.
- **Frame generation 2x on the NGX route**: runs, log clean, no frame generated, as on the direct route tonight
  (§3.3).
- Intensity through `DLSSNR.Intensity`: +6.65 codes at 1.0, +3.19 at 0.5, **exactly 0 at 0** (the DLL does not
  run the network at 0).

**Task C, the F10 slider.** A row "Compact NR intensity" is in the Graphics tab of the F10 menu: 0.00 to 2.00 in
steps of 0.05, live, not saved, fixed ("Locked by launch flag") when the pass is off. It calls
`larp_gpu::compactnr::set_intensity`, so it acts on both routes. **It was not operated in game** (a scripted
run has no overlay and no keyboard): what is verified is the menu's code path in a unit test and, in game, the
same `set_intensity` entry down to `NrFrame.intensity` and to the picture (§5).

## 2. What changed, by file and function

### Host (`third_party/larp-more-better`, branch `compact-nr-direct`, working tree, not committed)

Copies of the files as found: `swarm/r3/ngxroute/before/` (`compactnr.rs.before-ngxroute`,
`larp-before-ngxroute.diff`, `slider/`).

**New: `crates/larp-gpu/src/compactnr/ngx.rs`** (module `compactnr::ngx`, 499 lines).

- `ParamMap`, `Table`, `TABLE`, the `setter!`/`getter!` functions, `get_pointer`, `reset`: a parameter map with
  the layout of `NVSDK_NGX_Parameter` (a `#[repr(C)]` object whose first word is the address of a 17-entry
  table: set pointer 0, D3D12 1, D3D11 2, int 3, unsigned 4, double 5, float 6, u64 7; the same eight `Get` from
  8; `Reset` 16; the layout `crate::dlss` finds in the core's map and `ngx/src/ngx_abi.h` declares).
  Numbers convert between types on reading. Results: 1, `0xBAD00010` (absent), `0xBAD00005`.
- `load(folder, device, data_path)`: `LoadLibraryExW(…\nvngx_dlssnr.dll, LOAD_WITH_ALTERED_SEARCH_PATH)`, the
  five exports by name, then `NVSDK_NGX_D3D12_Init_Ext(application id, data path, device, 0x15, NULL)`. No
  signature, no hash. `Library::shutdown` is `NVSDK_NGX_D3D12_Shutdown1(device)`.
- `Feature::create`: `NVSDK_NGX_D3D12_CreateFeature(list, 18, map, &handle)` with `Width`, `Height`,
  `DLSSNR.Width`, `DLSSNR.Height`, `CreationNodeMask`, `VisibilityNodeMask` (unsigned), `DLSSNR.Hint.Render.Preset`,
  `FreeMemOnReleaseFeature` (int). `Feature::evaluate`: `NVSDK_NGX_D3D12_EvaluateFeature(list, handle, map, NULL)`
  with `DLSSNR.Color`, `DLSSNR.Output`, `DLSSNR.MVec` (pointers), the three subrects (unsigned),
  `DLSSNR.MVecScaleX/Y` (float), `DLSSNR.Reset`, `DLSSNR.Enabled` (int), `DLSSNR.Intensity` (float, only when an
  intensity is set), the look parameters with Vodka's values, and `DLSSNR.Queue` (pointer) in queue mode.
  `Drop` is `NVSDK_NGX_D3D12_ReleaseFeature`. `DLSSNR.Depth` and the jitter are not given: there is no depth at
  the present, and the DLL does not read them.
- `name_weights`: hands `LARP_COMPACT_NR_WEIGHTS` on to the DLL as `NR_NGX_WEIGHTS`.
- A unit test reads the map through its table by slot number (`the_map_reads_as_ngx_s_does`, passes).

**Changed: `crates/larp-gpu/src/compactnr.rs`** (2237 to 2712 lines).

- Header: the new setting and a section "The NGX feature DLL loaded by the host".
- `Route` (new enum), `Settings::route`, read in `settings()` from `LARP_COMPACT_NR_ROUTE`.
- `Engine`: `api` became `Option<Api>` (none on the NGX routes), new field `ngx: Option<ngx::Feature>`;
  `Drop for Engine` destroys the adapter's object only where there is one.
- `make()`: branches to the new `make_ngx()` on the NGX routes. `make_ngx()`: loads the DLL once (static `NGX`),
  creates the feature for the picture's size, two textures of ours (`DLSSNR.Color` in
  `NON_PIXEL_SHADER_RESOURCE`, `DLSSNR.Output` in `UNORDERED_ACCESS` with the flag: the states the DLL expects,
  so it needs no change for LarpMoreBetter's enhanced-barrier textures), two fences of ours.
- `present_frame()`: one branch to the new `present_ngx()` / `present_ngx_frame()`; `let api = engine.api`
  became `let Some(api) = engine.api else { return }`. Nothing else of the direct or legacy path changed.
- `present_ngx_frame()`: list 1 copies the title's picture into `DLSSNR.Color`; queue mode then calls
  `EvaluateFeature(NULL, …)` with `DLSSNR.Queue` under the graphics queue's lock (`Host::with_queue`), list
  mode calls it inside list 1; list 2 copies `DLSSNR.Output` into the picture (right half with the split).
  Same reset, vectors, sign and scale as the direct route; dumps (with the check), sequences and timing as
  there. An error gives the pass up as on the direct route.
- `worker()`, `Job::Unload`: `Shutdown1` when the pass is given up.
- `Stamped::direct: bool` became `path: &'static str` (`direct`, `legacy`, `ngx`, `ngx-list` in the timing file).

**Slider** (Task C): `crates/larp-ingame-ui/src/settings.rs` (`SettingId::CompactNrIntensity`, `SETTING_COUNT`
204, `SettingId::ALL`, its `SettingSpec` in `CATALOG`, `value::COMPACT_NR_INTENSITY_ONE`),
`crates/larp-ingame-ui/src/canon.rs` (the test list `ROWS_OUTSIDE_LMB_CANON`),
`crates/larp-hle/src/settings/overlay.rs` (`Link::CompactNr` and its arm in `link`, `apply`, `persist`, `shown`,
`lock_reason`, `timing`, `stage_lmb_persist`), `crates/larp-hle/src/settings/overlay/tests.rs` (assertions added
to `raw_rows_templates_and_exports_round_trip_through_lmb_toml`). Four files in two crates (one of them a test), not the five in
three the `host` track estimated: the row is a session row like "Raw Engine Tweaks" (`Link::Session`), so it
needs no entry in `larp-settings-core`'s registry and no `lmb.toml` key.

### Tools (`tools/ingame/`, identical copies in the test copy's `compactnr-tools\`)

- `run.ps1`: `-Via direct|ngx|ngx-list` (sets `LARP_COMPACT_NR_ROUTE`, and `NR_NGX_LOG` to
  `logs\compact_nr_ngx.log`, the one of before kept as `.prev`), `-DumpEvery <n>`; `NR_NGX_*` of the shell are
  cleared like `LARP_*`.
- `bench.ps1`: passes both on; on an NGX route prints the DLL's log and keeps it as `logs\bench-<tag>.ngx.log`.
- Test copy: `Play - compact NR via NGX DLL.cmd` (`run.ps1 -NR on -Via ngx`).

### Not changed

`native/` (nothing; no adapter change was needed, `swarm/r3/ngxroute/native/` does not exist), the NGX DLL's
sources, `docs/`, `AGENTS.md`, the ledger. In `ngx/` nothing was written. No commit.

## 3. Task A in detail

### 3.1 The pass on the card (direct path)

`bench.ps1 -NR on -Timing <file> -Priority High`; medians over a zone (40 s); `swarm/r3/ngxroute/work/summary.py`.
Times in ms.

| Run | Zone | Frames | in | net | out | **pass** | engine (mean) | frame period | fps | card busy |
|---|---|---|---|---|---|---|---|---|---|---|
| `a1-direct` (dumps with check, adapter log) | island-road | 1030 | 0.055 | 8.632 | 0.059 | **8.753** | 8.24 | 38.3 | 25.7 | 92 % |
| | downtown | 733 | 0.056 | 8.498 | 0.060 | **8.625** | 8.02 | 54.0 | 18.3 | 65 % |
| `b2-direct` (30-frame sequence at the start, dumps) | island-road | 1066 | 0.054 | 8.281 | 0.062 | **8.400** | 7.98 | 37.4 | 26.6 | 94 % |
| | downtown | 766 | 0.056 | 8.468 | 0.064 | **8.594** | 8.01 | 51.9 | 19.1 | 69 % |
| `b5-direct` | island-road | 1076 | 0.055 | 8.321 | 0.060 | **8.444** | 7.97 | 37.1 | 26.9 | 94 % |
| | downtown | 738 | 0.057 | 8.554 | 0.062 | **8.683** | 8.04 | 53.7 | 18.4 | 66 % |
| `b7-direct` | island-road | 1068 | 0.054 | 8.331 | 0.061 | **8.454** | 7.98 | 37.3 | 26.7 | 94 % |
| | downtown | 773 | 0.056 | 8.442 | 0.062 | **8.565** | 7.99 | 51.2 | 19.3 | 68 % |

- No "given up" in any log. On nine dumped frames of `a1-direct` the network's input is the title's picture and
  what is shown is the network's output, maximum difference 0 (`dumpcheck.py`: ALL EQUAL).
- **Engine 7.97 to 8.04 ms in the three later runs, 8.24 and 8.02 ms in the first.** The `host` track read 7.97
  to 8.01 ms for the engine of before round 3, the same way, this afternoon. The round's gain does not show in
  game. Downtown is processor-limited (card 65 to 70 % busy); island road is close to card-limited (92 to 94 %).
- **Headless, tonight (23:20), the two DLLs interleaved in one process** (`sh tools/gpu.sh python
  tools/bench/ab.py 150 compact_nr_before_round3 compact_nr`, 1920×1080, 150 rounds): before round 3
  **8.185 ms** (quartiles 8.05 to 8.41), merged **7.884 ms** (7.70 to 8.10): **−0.30 ms**, the round's gain.
  In game the same merged DLL reads 7.97 to 8.04 ms on its stream, where the old one read 7.97 to 8.01 ms in
  the afternoon (not interleaved with tonight's runs: the old DLL was not timed in game tonight; the one run
  with it, `c2`, has an adapter without the events). So either the in-game conditions (the card shared with
  the title's frame, 7.7 GB of 8 in use) take the gain away, or the afternoon's and the evening's in-game
  figures are not comparable to 0.3 ms. To settle it: two in-game runs back to back with `-EngineDir` naming a
  folder that holds the `host` track's old-engine build with the new adapter
  (`compactnr\compact_nr-r3-host-only.dll`, which has the events) against the merged one. Not done (run
  budget).

### 3.2 Intensity

Run `a2-intensity` (`swarm/r3/ngxroute/work/intensity.sh`): `bench.ps1 -Route route-canal.txt -Intensity 1.0
-IntensityFile <copy>\compactnr\intensity-test.txt -Seq … -SeqFrames 3 -AdapterLog`; while the still camera
looked at the bridge, a script called `compactnr-tools\set-intensity.ps1 0.5 -File …`, then `0`, then `off`, and
asked for a three-frame sequence about 2.3 s after each change. Output less input, R G B, over the whole
picture:

| State | Set by | `NrFrame.intensity` in the adapter's log | Mean (three frames) | Largest difference | Pixels that differ |
|---|---|---|---|---|---|
| 1.0 | `-Intensity 1.0` at the start | 1.0000, flag set | +6.38, +6.41, +6.34 codes | 73 to 74 codes | 99.7 % |
| 0.5 | `set-intensity.ps1 0.5` while running | 0.5000 from frame 1003 | +3.08, +3.07, +3.10 | 31 to 33 | 98.6 % |
| 0 | `set-intensity.ps1 0` while running | 0.0000 from frame 1138 | −0.010, −0.008, −0.011 | 12 to 17 | **3.7 to 3.8 %** |
| off | `set-intensity.ps1 off` | flag not set from frame 1311 | +5.53, +5.55, +5.46 (the camera had turned to the second view by then: another picture) | 58 to 59 | 99.5 % |

- The lift scales as expected: half at 0.5 (0.48 of the lift at 1.0), none at 0 on average.
- **At 0 the output is not the input.** 3.7 to 3.8 % of the pixels differ, mean −0.01 codes, up to 17 codes; the
  differing samples are mid to bright (median input code 123 against 41 for the whole picture) and sit in the
  right half of the middle band (the water and the bridge in light), up to 37 % of the pixels of a 120×120
  block. RULES.md says "0.0 no residual". Not investigated (engine code is not this track's): for the
  `intensity` track or the integrator. Through the NGX DLL the picture at 0 is exact, because the DLL does not
  run the network then (§4.5), so the two routes differ at 0, and only there.
- The log shows each change within the quarter second the file is read at:
  `compact NR: intensity: changed by the file intensity=Some(0.5)`, then
  `nr_d3d12: frame serial=1003 flags=0x6 (reset=0 motion=1 intensity=1) NrFrame.intensity=0.5000`.

### 3.3 Frame generation 2x

`bench.ps1 -NR on -FrameGen 2x` (DLSS Frame Generation through Streamline). `fg_state` lines of the host's log,
one a second:

| Run | State | Host build | `presented_per_real` while in the world | Streamline |
|---|---|---|---|---|
| `a3-direct-fg2x` (route-short, timing) | pass on, direct | round 3 (`larp-before-ngxroute.exe`) | **1.00** (130 lines) | `eWarnOutOfVRAM (39)` 3.5 s after it was switched on, as the engine was being made; every later switch answers "out of VRAM" |
| `b8-ngx-intensity-fg2x` (route-canal) | pass on, NGX route | this track's | **1.00** (74 lines) | the same |
| `c2-oldengine-fg2x` (route-canal) | pass on, engine of before round 3 (`-EngineDir`, legacy path) | this track's | **1.00** (75 lines) | the same |
| `c1-off-fg2x` (route-canal) | **pass off** | this track's | **1.00** (74 lines) | no warning at all: "switched on=true … result=ok", card 52 % busy, 6.8 GB |
| `c3-off-fg2x-exe-before-r3` (route-canal) | **pass off** | **before round 3** (`larp-before-r3.exe`) | **1.00** (74 lines) | no warning |
| this afternoon, `bench-on-fg2x` (15:01) and `bench-canal-bal-on-fg2x` (16:33), from the logs still in the copy | pass on | of that time | 2.00 | one `eWarnOutOfVRAM` later in the run, generation went on |

- With the pass on, in all three states: it runs, nothing of ours fails, the pass's time is the usual one
  (`a3`: pass 8.51 ms island road, engine 8.10 ms; a `cargo check` of this track ran beside that run, so its
  times are not clean).
- **Frame generation generated no frame tonight, whatever the state**, the pass off and the old build included.
  The cause is outside this round's code and was not found: the card's memory is the suspect only for the runs
  with the pass on (7.6 to 7.7 GB of 8, "out of VRAM"); with the pass off there is no warning and still no
  generated frame. What differs from the afternoon was not established (the Moonlight client and the other
  programs were not closed; the user's `lmb.toml` is as the `host` track found it).
- So the brief's item "frames generated per real frame" reads **1.00**, and the check "the pass works under
  frame generation 2x in the integrated state" is **open**: repeat `bench.ps1 -NR off -FrameGen 2x` until it
  reads 2.00, then `-NR on` and `-NR on -Via ngx`.

## 4. Task B in detail

### 4.1 Settings and how a frame goes

- `LARP_COMPACT_NR_ROUTE=ngx`: the NGX DLL, handed the queue (`DLSSNR.Queue`): the same frame's picture.
  `ngx-list`: the plain NGX protocol. Not set or `direct`: the adapter, as before. Anything else: a warning and
  the direct route.
- `LARP_COMPACT_NR_DIR`: the folder of `nvngx_dlssnr.dll`, `compact_nr.dll`, the two cuBLAS DLLs and the weights
  with `.qcal` and `.gcal` (the same folder as on the direct route; the test copy's `compactnr\`).
  `LARP_COMPACT_NR_WEIGHTS` is handed on as `NR_NGX_WEIGHTS`.
- `LARP_COMPACT_NR_INTENSITY`, the intensity file and `set_intensity` are the same on both routes: the number
  goes out as `DLSSNR.Intensity`, host 1.0 = ours 1.0 (the DLL's `NR_NGX_INTENSITY_SCALE` stays 1.0). Not set:
  the parameter is not given and the DLL takes 1.0.
- The DLL's own log: `NR_NGX_LOG` (`run.ps1` names `logs\compact_nr_ngx.log`), else `compact_nr_ngx.log` in
  `logs` under the working folder, which the host hands as NGX's data path.
- A frame, queue mode: (1) a list of ours copies the title's picture into a texture of ours; (2)
  `EvaluateFeature` with the queue: the DLL runs, on the host's queue, its encode pass and the adapter's copies,
  the engine between its two fences, the adapter's output copy and its resolve pass into our second texture;
  (3) a list of ours copies that into the picture. Frame generation and the window read the network's picture,
  as on the direct route.
- From the DLL's log of a run: `called: NVSDK_NGX_D3D12_Init_Ext`, `init: Direct3D 12, application
  0x4c4d42634e52, API version 0x15`, `called: NVSDK_NGX_D3D12_CreateFeature`, `feature 1920x1080 ready in 2975
  ms`, `called: NVSDK_NGX_D3D12_EvaluateFeature`, `first evaluate: queue mode (same frame); Color format 28,
  Output format 28, vectors given 1120x624, intensity 1.000`. `ReleaseFeature` and `Shutdown1` are called when
  the size changes or the pass is given up; **neither happened in a run, so those two calls were not exercised
  in game** (the test host of the `ngx` track exercises them). At the game's end the process ends without them,
  as it does for the adapter's object on the direct route.

### 4.2 The picture

Runs `b1-ngx` and `b2-direct`: `-Seq … -SeqAt 1 -SeqFrames 30` captures the first 30 frames the engine is given
(frame 0 is its first frame, with reset), then `-Dump … -DumpCheck` every 300th frame.

| Check | NGX route (`b1-ngx`) | Direct route (`b2-direct`) |
|---|---|---|
| The 30 frames replayed offline from a fresh engine driven directly (`ngx/out/test_host.exe` on the captured inputs, vectors, flags and scales; `work/replay.sh`), against what the game gave back | **mean MSE 0 over 30 frames**; frames 1, 15 and 29 compared pixel by pixel: 0 codes, 0 pixels differ | **mean MSE 0 over 30 frames**; frames 1, 15, 29: 0 codes, 0 pixels differ |
| In the same replay, the DLL through the NGX calls against the engine driven directly | 30 of 30 identical | 30 of 30 identical |
| What the network changed (output against input, MSE) | 1.7e-3 to 1.9e-3 | 1.7e-3 to 1.9e-3 |
| Nine frames dumped with the check: input against the title's picture, shown against output | maximum difference 0 on all nine | maximum difference 0 on all nine |

So: equality, not noise-level difference. The engine's output for a sequence from a reset does not depend on
the process or the route (the noise seed is not a source of difference), the host hands the DLL the same
inputs as it hands the adapter, and the DLL's two passes carry the codes unchanged. The two game runs
themselves cannot be compared with each other (the game is not deterministic from run to run), which is why
each is compared with the offline engine on its own frames. Note that the NGX DLL makes its engine for motion
vectors up to 1920×1080 and the direct route for 1120×624: no difference in the picture.

### 4.3 The time on the card

Four runs back to back (22:27 to 22:39), alternating, `-Timing`, priority High, other programs at 0.9 to 1.0
core; and the first pair (22:15 to 22:22), which also captured a sequence at the start.

| Run | Route | Zone | Frames | in | net | out | **pass** (median) | pass (mean) | frame period | fps | card busy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `b4-ngx` | ngx | island-road | 1062 | 0.030 | 8.493 | 0.030 | **8.554** | 8.630 | 37.5 | 26.5 | 94 % |
| `b5-direct` | direct | island-road | 1076 | 0.055 | 8.321 | 0.060 | **8.444** | 8.510 | 37.1 | 26.9 | 94 % |
| `b6-ngx` | ngx | island-road | 1067 | 0.030 | 8.521 | 0.029 | **8.583** | 8.646 | 37.4 | 26.7 | 94 % |
| `b7-direct` | direct | island-road | 1068 | 0.054 | 8.331 | 0.061 | **8.454** | 8.511 | 37.3 | 26.7 | 94 % |
| `b4-ngx` | ngx | downtown | 772 | 0.031 | 8.626 | 0.030 | **8.692** | 8.744 | 51.6 | 19.3 | 69 % |
| `b5-direct` | direct | downtown | 738 | 0.057 | 8.554 | 0.062 | **8.683** | 8.665 | 53.7 | 18.4 | 66 % |
| `b6-ngx` | ngx | downtown | 798 | 0.031 | 8.668 | 0.029 | **8.728** | 8.734 | 50.0 | 19.9 | 70 % |
| `b7-direct` | direct | downtown | 773 | 0.056 | 8.442 | 0.062 | **8.565** | 8.617 | 51.2 | 19.3 | 68 % |
| `b1-ngx` | ngx | island-road | 1011 | 0.031 | 8.597 | 0.029 | **8.664** | 8.770 | 39.2 | 25.3 | 93 % |
| `b2-direct` | direct | island-road | 1066 | 0.054 | 8.281 | 0.062 | **8.400** | 8.479 | 37.4 | 26.6 | 94 % |

- **Island road, interleaved: NGX route 8.55 and 8.58 ms, direct route 8.44 and 8.45 ms: +0.11 to +0.14 ms**
  (+0.26 in the first pair). Downtown: +0.01 to +0.16 ms (the pairs cross there; the zone is
  processor-limited). On the NGX route `in` and `out` are one copy each (0.03 ms) and `net` holds everything
  the DLL does on the queue: its encode pass, the adapter's two input copies, the engine, the adapter's output
  copy, its resolve pass. The two compute passes alone measure about 0.10 ms in list mode (§4.4), which is the
  difference.
- The engine's own time is not known on this route (the DLL holds the adapter's object; `engine_n` is 0 in the
  file). The pass's time is the comparable figure.
- The present thread's own time in the pass: 0.40 to 0.85 ms a frame on the NGX route (the evaluate call:
  0.24 to 0.60 ms median) against 0.35 to 0.57 ms on the direct route (enqueue step 0.16 to 0.25 ms).
- Frame rate: not separable (26.5, 26.7 against 26.9, 26.7 fps on the island road).
- Card memory beside the direct route's: three slots of three textures in the DLL and two textures of the
  host's, about 90 MB (computed, not measured; `nvidia-smi` read 7.64 to 7.69 GB at most on both routes).

### 4.4 List mode (`LARP_COMPACT_NR_ROUTE=ngx-list`)

Run `b3-ngx-list` (the same options as `b1`). It runs, the log is clean.

- **How late.** The first 30 frames, captured one after the other (`work/listdelay.py`, and the offline replay
  for the exact match, `work/seqcmp.py … 2`): frames 0 and 1 show the title's picture (output equals input, 0
  codes); from frame 2 on the picture shown is the network's picture of **two frames before in 23 of 28 frames
  and of one frame before in 5** (frames 4, 8, 12, 20, 28). Exact: the game's output of frames 3, 16 and 29
  equals the offline engine's picture of frames 1, 14 and 27, **0 pixels differ**, and the output of frame 28
  equals the engine's picture of frame 27 too: that picture was shown twice, and at each such place one
  network picture is never shown. Against the input of its own frame the picture shown differs by MSE 3.3e-3
  to 6.9e-3, where the network's own change is 1.7e-3 to 1.9e-3: the rest is the camera's and the scene's
  motion over one or two frames, laid under the title's interface.
- **Why two and not one.** The evaluate call is recorded on the present thread, which runs ahead of the card:
  when frame k+1 is recorded, the card has often not run frame k's list yet, so the newest finished picture is
  that of frame k−1. The `ngx` track's test host waited for the card after every frame and so always saw one.
  (The capture reads every frame back and so paces the game differently from play; in play the lag was not
  measured frame by frame.)
- **The network's time.** On the DLL's own queue, beside the title's frame: **20.6 to 23.5 ms a frame around the
  network** (the DLL's log, means over 600 frames), against 8.5 ms for the whole pass in queue mode: the card
  shares its time between the two queues.
- **Frames not taken.** 201 while 2400 went through the network (0 during the first 600, 108 during the next
  600, 92 during the next, 1 during the last): each is a frame without a free slot, and the next frame taken resets the history.
- **In the host's list**: `in` 0.136 ms (the copy and the DLL's two compute passes and marker; 0.031 ms for the
  copy alone in queue mode, so about 0.10 ms for the passes), `out` 0.028 ms; the title's frame is not made to
  wait: frame period 37.1 ms and 27.2 fps on the island road (36.6 ms median frame), against 37.4 ms and 26.5
  to 26.7 fps in queue mode, a difference inside the run-to-run spread.
- Ten dumped frames: input equals the title's picture, shown equals `DLSSNR.Output`, maximum difference 0.

### 4.5 Intensity and frame generation on the NGX route

Run `b8-ngx-intensity-fg2x`: the run of §3.2 with `-Via ngx -FrameGen 2x`.

| State | Mean output less input (three frames) | Largest | Pixels that differ |
|---|---|---|---|
| 1.0 (`-Intensity 1.0`) | +6.69, +6.61, +6.66 codes | 77 to 81 | 99.7 % |
| 0.5 (`set-intensity.ps1 0.5`) | +3.21, +3.22, +3.13 | 32 to 41 | 98.6 to 98.7 % |
| 0 (`set-intensity.ps1 0`) | 0.000 | **0** | **0 %** |
| off | +5.27, +5.32, +5.43 (second view) | 56 to 67 | 99.5 % |

The host's log: `compact NR: intensity: DLSSNR.Intensity from this frame on … intensity=Some(0.5)`. After the
step at 0 the adapter's log shows `reset=1` on the next frame taken: the DLL does not give the engine frames at
intensity 0, so the history starts anew when the intensity comes back (on the direct route the engine keeps
running at 0). Frame generation: §3.3.

## 5. Task C: the slider

**Where.** F10 opens the settings overlay; tab **Graphics**; row **"Compact NR intensity"**, the last row of
the tab's list (the row is appended to the catalogue; rows are also found by the menu's search). A slider like
"HDR Brightness": 41 steps, 0.00 to 2.00 by 0.05, the value shown as a number with two decimals. Left and right
(keys, pad or a click on the step arrows) move it, as for every slider of the menu.

**What it does.** Each step calls `larp_gpu::compactnr::set_intensity(Some(value))`; the engine is told at the
next frame given to it (adapter: `nr_d3d12_set_intensity`; NGX route: `DLSSNR.Intensity`). The row says "Now".

**What it shows.** The value in effect when the menu is opened, read from the pass
(`larp_gpu::compactnr::intensity()`), rounded to the nearest step: the start's `LARP_COMPACT_NR_INTENSITY`,
what the intensity file last said, or what the slider last set; 1.00 while nothing is set (then the engine is
told nothing, which is the same picture). It is read when the menu opens, not while it stays open.

**With the intensity file: last writer wins.** The file is acted on only when its content changes, so a value
set by the slider holds until the file is written again, and a file written after that replaces the slider's
value. The slider cannot take the setting away again ("off" in the file does); it can only set a number.

**Default and reset.** The catalogue's default is 1.00 (a constant: a row's default cannot depend on the
start's value); the menu has no per-row reset key that I found. To go back to the start's value, restart or use
the file.

**Not saved.** Nothing is written to `lmb.toml` (the other sliders are saved there automatically; this row is a
session row like "Raw Engine Tweaks" and its `persist` does nothing). The unit test asserts the file is
unchanged.

**When the pass is off** (`LARP_COMPACT_NR` not 1): the menu has no way to hide a row by the host's state; the
row is shown **fixed**, with the menu's reason "Locked by launch flag", and refuses changes.

**Verified.**

- The menu's code path, in a unit test (`cargo test --release -p larp-hle
  raw_rows_templates_and_exports_round_trip_through_lmb_toml`, passes): with the pass asked for, the row is
  not locked, shows 1.00, takes "Now"; `apply_live_setting(CompactNrIntensity, 10)` makes
  `larp_gpu::compactnr::intensity()` 0.5; the row then shows step 10; after another writer sets 1.3 it shows
  step 26; step 41 is refused; `lmb.toml` is unchanged.
- From `set_intensity` on, in game: §3.2 (the file calls the same `set_intensity`; `NrFrame.intensity=0.5000`
  in the adapter's log within a quarter second, and the picture's lift halves) and §4.5 (NGX route).
- `cargo test --release -p larp-ingame-ui`: 193 passed, 0 failed (the catalogue's own checks: count, order,
  the blurbs' width; two blurbs of the first draft were refused there and shortened).

**Not verified: the slider operated by hand or by script in the running game.** A bench run has no overlay
(the host turns it off under `LARP_INPUT_SCRIPT`), and the input script presses pad buttons only. How the row
looks, where exactly it sits in the Graphics tab and whether 41 steps are comfortable were not seen. The user
has to try it: `Play - compact NR ON.cmd`, F10, Graphics, "Compact NR intensity".

## 6. Deployed, and how to go back

In the test copy only (`<test copy>`):

| File | State |
|---|---|
| `bin\larp.exe` | this track's build: NGX route and slider (44,389,888 bytes, SHA-256 `686c8105…`, built 23:05 to 23:16). Run once after deployment (`d1-final-ngx`: NGX route, still camera, `-Intensity 0.5`: clean log, `DLSSNR.Intensity` 0.500, nine dumped frames input = title's picture and shown = output, lift +2.6 to +5.0 codes) |
| `bin\larp-before-ngxroute.exe` | the `host` track's build that was `larp.exe` (44,469,760 bytes) |
| `compactnr\nvngx_dlssnr.dll` | new: a copy of `ngx/out/nvngx_dlssnr.dll` (265,728 bytes, SHA-256 `fb28aa3a…`) |
| `compactnr\compact_nr.dll` and the rest of the folder | untouched |
| `compactnr-tools\run.ps1`, `bench.ps1` | replaced by the new ones (identical to `tools/ingame/`); the ones of before: `swarm/r3/ngxroute/before/` |
| `Play - compact NR via NGX DLL.cmd` | new |
| `logs\bench-<tag>.*`, `logs\compact_nr_ngx.log` | this track's runs (tags `a1` to `a3`, `b1` to `b8`, `c1` to `c3`, `d1`) |

To go back: copy `bin\larp-before-ngxroute.exe` over `bin\larp.exe`, delete `compactnr\nvngx_dlssnr.dll` and the
new `.cmd`, copy the two scripts of `swarm/r3/ngxroute/before/` into `compactnr-tools\` and `tools\ingame\`. In
the source tree: `swarm/r3/ngxroute/before/compactnr.rs.before-ngxroute` over `compactnr.rs`, delete
`crates/larp-gpu/src/compactnr/`, and the four files of `before/slider/` over theirs. Nothing needs undoing to
use the direct route: it is the default.

Build: `cargo build --release -p larp` in `third_party/larp-more-better` (about 8 minutes here).

## 7. Tried and dropped, limits, unverified

- **No change to the NGX DLL was needed.** Its queue mode reads `Color` and `MVec` as shader resources and
  writes `Output` as unordered access; the host hands it textures of its own in exactly those legacy states,
  as the legacy path of the direct route does for the adapter. The title's picture cannot be handed itself
  (it has no unordered-access flag and lives in an enhanced-barrier layout): hence one copy in and one out,
  0.03 ms each.
- **The engine's time through the NGX route** would need a parameter or an export of the DLL's own to hand the
  adapter's `nr_d3d12_engine_time` through; not added (the pass's time answers the question asked).
- **The list handed to `CreateFeature`** is an open list of ours that is closed and never run: the DLL of ours
  records nothing into it. A foreign feature DLL that records there would need it run. `EvaluateFeature` is
  handed a null list in queue mode (the DLL of ours runs its own lists); a DLL that does not know
  `DLSSNR.Queue` would dereference it. This path is written for the DLL of ours.
- **No watchdog on the NGX route**: an engine that never signals leaves the graphics queue standing in the
  DLL's `Wait`. The direct route's watchdog signals the adapter's fence, which the host does not hold here.
- **`ReleaseFeature` and `Shutdown1` were not exercised in game** (no size change, no give-up in a run).
  `Shutdown1` is not called at the game's end.
- **Frame generation with the pass, either route: not verified tonight** (§3.3).
- **List mode in play**: the lag frame by frame was measured only in a capture, which paces the game itself.
- **The slider was not operated in game** (§5).
- **A session by hand on the NGX route, a change of resolution, the split view on the NGX route, HDR output,
  the Direct3D 12 debug layer in game**: not exercised. The split and the dumps share the code that was run.
- **`vectors_at_output` titles** (vectors at the output size): the scale handed as `DLSSNR.MVecScale` is
  rescaled so that the DLL's division by the used size gives what the direct route hands; exact where the two
  sizes are equal (this title), within a unit of rounding otherwise; not run.
- The equality of §4.2 is on 30 frames from the engine's first frame in two runs; frames later in a run were
  checked only by the dump check (input and shown bytes), not against an offline engine.
- `a1-direct` read the engine at 8.24 ms on the island road, the three later runs 7.97 to 7.98 ms: the first
  run of the evening, nothing else different. Not explained.
- A `cargo check` of this track ran beside `a3-direct-fg2x` and `c3-off-fg2x-exe-before-r3`: their times are not
  clean (they were functional checks).
- Kept in `swarm/r3/ngxroute/`: `logs/` (result lines, timing CSV files), `work/` (scripts), one dumped frame of
  each of `dump-a1`, `-b1`, `-b2`, `-b3`, the `meta.json` and `frames.jsonl` of every sequence (the frames were
  deleted after the checks), the test host's result lines in `replay-b1`, `-b2`, `-b3`.

## 8. Ledger rows (ready to paste)

```
| 2026-12-22 | in game, **round-3 merged engine** (`native/out/compact_nr.dll` `889d3d49…`), direct path, the pass's time on the card by parts (`LARP_COMPACT_NR_TIMING`, CUDA events), zone "island-road" 40 s, four runs (`a1`, `b2`, `b5`, `b7`), 22:00 to 22:40 local, game at priority High | DWConv, `.qcal` and `.gcal` present | A, native (FP8) | 1920×1080 | pass 8.40 to 8.75 ms a frame (8.40, 8.44, 8.45 in the three later runs) | engine on its stream 7.97 to 8.24 ms (mean; 7.97 to 7.98 in the three later runs), input list 0.054 to 0.055 ms, output list 0.059 to 0.062 ms, hand-overs 0.37 to 0.42 ms; downtown: pass 8.57 to 8.68 ms, engine 7.99 to 8.04 ms. **Not faster than the engine of before round 3 measured the same way that afternoon (7.97 to 8.01 ms)**. Card 92 to 94 % busy on the island road, 7.6 to 7.7 GB of 8; other programs 0.8 to 1.4 of 16 cores. No give-up; 9 dumped frames: input = title's picture, shown = output, max difference 0 | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
| 2026-12-22 | in game, **intensity end to end**, direct path, still camera (`route-canal.txt`, first view), changed while running by `set-intensity.ps1`; three-frame sequences in each state; output less input over the whole picture | DWConv | A, native (FP8) | 1920×1080 | n/a (quality) | 1.0: +6.34 to +6.41 codes; 0.5: +3.07 to +3.10; 0: −0.008 to −0.011, **but 3.7 to 3.8 % of the pixels differ from the input, by up to 12 to 17 codes** (not an exact pass-through). The adapter's log shows `NrFrame.intensity` following each change within 0.25 s | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
| 2026-12-22 | in game, **NGX DLL of ours loaded by the host** (`LARP_COMPACT_NR_ROUTE=ngx`: `LoadLibraryExW`, `Init_Ext`, `CreateFeature(18)`, `EvaluateFeature` with `DLSSNR.Queue`; no NGX core, no signature check) against the direct path: first 30 frames given to the engine captured in game on each route (`-Seq -SeqAt 1`), replayed offline through the engine driven directly (`ngx/out/test_host.exe`) | DWConv | A, native (FP8) | 1920×1080, vectors 1120×624 | n/a (correctness) | **the game's output equals the offline engine's on both routes: mean MSE 0 over 30 frames, 0 pixels differ on the three frames compared pixel by pixel**; 9 dumped frames a route: input = title's picture, shown = output, max difference 0. NGX DLL unchanged (`fb28aa3a…`) | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
| 2026-12-22 | same, **the pass's time on the card, NGX route against direct path**, four runs back to back alternating (`b4` to `b7`, 22:27 to 22:39), zone "island-road", priority High | DWConv | A, native (FP8) | 1920×1080 | NGX route 8.55 and 8.58 ms; direct 8.44 and 8.45 ms | **+0.11 to +0.14 ms a frame** (the DLL's two compute passes, about 0.10 ms, and two more copies); downtown +0.01 to +0.16 ms (processor-limited zone). Present thread's own time in the pass 0.40 to 0.85 ms against 0.35 to 0.57 ms. Frame rate not separable (26.5 to 26.9 fps). Engine time not known on the NGX route | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
| 2026-12-22 | same DLL, **list mode in game** (`LARP_COMPACT_NR_ROUTE=ngx-list`, the plain NGX protocol), one run (`b3`) | DWConv | A, native (FP8) | 1920×1080 | 20.6 to 23.5 ms a frame around the network on the DLL's own queue (its log, means over 600 frames) | In a 30-frame capture from the first frame: frames 0 and 1 pass through, then the picture shown is the network's of **two frames before in 23 of 28 frames, of one frame before in 5** (exact: 0 pixels differ from the offline engine's picture of that frame), a picture repeated and one dropped at each of the 5. 201 frames not taken while 2400 went through the network (history reset each time). In the host's list: 0.136 ms (copy and the DLL's two passes), 0.028 ms out; frame period 37.1 ms (27.2 fps), as in queue mode within the spread | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
| 2026-12-22 | in game, intensity through the NGX route (`DLSSNR.Intensity`, host 1.0 = engine 1.0), still camera, changed while running | DWConv | A, native (FP8) | 1920×1080 | n/a (quality) | 1.0: +6.61 to +6.69 codes; 0.5: +3.13 to +3.22; 0: output = input, 0 pixels differ (the DLL does not run the network at 0; the history is reset when the intensity comes back) | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
| 2026-12-22 | in game, **DLSS Frame Generation 2x**, evening (22:04 to 22:52): pass on direct, pass on by the NGX route, pass on with the engine of before round 3, pass off, pass off with the host build of before round 3 | DWConv | A | 1920×1080 | n/a | **`presented_per_real` 1.00 in all five: no frame generated that evening in any state**, the pass off included (with the pass on Streamline says `eWarnOutOfVRAM`, card at 7.6 to 7.7 GB; with it off no warning). The afternoon's rows (2.00 with the pass on) stand; cause of the evening's state not found. The pass itself ran without failure in the three "on" runs. **Not a measurement of the round-3 state under frame generation: that check is open** | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
```

```
| 2026-12-22 | native engine headless, merged round-3 DLL against the DLL of before round 3, interleaved in one process (`tools/bench/ab.py 150`), 23:20 local, after the in-game runs | DWConv, `.qcal` and `.gcal` present | A, native (FP8) | 1920×1080 | before round 3 8.185 ms; merged 7.884 ms | −0.30 ms (quartiles 8.05 to 8.41 and 7.70 to 8.10). The same merged DLL reads 7.97 to 8.04 ms in game that evening | [docs/reports/round3/ngxroute.md](../../docs/reports/round3/ngxroute.md) |
```

## 9. Proposed doc text

**`docs/INTEGRATION.md`, new §I16. The NGX DLL loaded by the host: a second route in LarpMoreBetter, and the
F10 intensity row (2026-12-22)**

> Track `ngxroute` (`docs/reports/round3/ngxroute.md`), decided in DECISIONS §D22 (addition). Host changes in
> `crates/larp-gpu/src/compactnr.rs` and the new `crates/larp-gpu/src/compactnr/ngx.rs` of the branch
> `compact-nr-direct` (not committed).
>
> - **`LARP_COMPACT_NR_ROUTE=ngx`** (`run.ps1 -Via ngx`, `Play - compact NR via NGX DLL.cmd`): the host loads
>   `nvngx_dlssnr.dll` (ours, §I14) from `LARP_COMPACT_NR_DIR` with `LoadLibraryExW` and calls
>   `NVSDK_NGX_D3D12_Init_Ext`, `CreateFeature(18)`, `EvaluateFeature` a frame, `ReleaseFeature`, `Shutdown1`
>   itself, as Vodka's "openNR" path does, with a parameter map of its own in NGX's virtual-table layout.
>   NVIDIA's NGX core is not involved; the file's signature and hash are not looked at. The direct route of §I9
>   is unchanged and stays the default. The DLL needed no change.
> - **Where and what**: at the present, like the direct route: the presented 8-bit picture (copied into a
>   texture of the host's in `NON_PIXEL_SHADER_RESOURCE`), the title's motion vectors with the same scale, sign
>   and reset, a second texture for `DLSSNR.Output`, and the graphics queue as `DLSSNR.Queue`, so the picture
>   is the same frame's. `DLSSNR.Intensity` is the intensity of §I15, host 1.0 = engine 1.0.
> - **Same picture**: 30 frames captured in game on each route equal the engine driven directly offline, 0
>   pixels differ. **Cost**: +0.11 to +0.14 ms a frame on the card against the direct route (8.55 to 8.58
>   against 8.44 to 8.45 ms), and a few tenths of a millisecond of the present thread.
> - **`LARP_COMPACT_NR_ROUTE=ngx-list`** (the plain NGX protocol, no queue) is there for comparison only: in game
>   the picture shown is the network's of two frames before most of the time (the present thread records ahead
>   of the card), pictures are repeated and dropped, the network takes 21 to 23 ms beside the title's frame and
>   8 % of the frames are not taken.
> - **Differences from the direct route**: at intensity 0 the DLL hands the picture back untouched and does not
>   run the network (the direct route runs it, and its output at 0 differs from the input on 3.7 % of the
>   pixels); the engine's own time is not known to the host; there is no watchdog; `ReleaseFeature` and
>   `Shutdown1` are called on a size change and a give-up, not at the game's end.
> - **F10, Graphics, "Compact NR intensity"**: 0.00 to 2.00 by 0.05, live, on both routes
>   (`larp_gpu::compactnr::set_intensity`), not saved to `lmb.toml`, fixed when the pass is off. It shows the
>   value in effect when the menu opens; with the intensity file the last writer wins. Not yet tried in game.
> - **Open**: frame generation 2x with the round-3 state on either route (no frame was generated that evening
>   in any state, the pass off included).

**`docs/INTEGRATION.md` §I9, "Settings"**: add `LARP_COMPACT_NR_ROUTE` (`direct`, `ngx`, `ngx-list`).
**§I10**: `bin\larp-before-ngxroute.exe`, `compactnr\nvngx_dlssnr.dll`, `Play - compact NR via NGX DLL.cmd`,
`run.ps1 -Via`, `-DumpEvery`.

**`docs/DECISIONS.md`**

> §D22, a second addition: done 2026-12-22 (INTEGRATION §I16). The NGX DLL of ours runs in our LarpMoreBetter
> branch loaded by the host, with the same picture as the direct route bit for bit and 0.11 to 0.14 ms more a
> frame. The direct route stays the default: it is the shorter path and the only one with the watchdog and the
> engine's own time. One DLL now serves a Vodka-style host and LarpMoreBetter.
> §O18: answered for hosts that hand their queue (`DLSSNR.Queue`): same frame, measured in game. For the plain
> protocol the lateness in game is two frames most of the time, not one.
> New §O20: at intensity 0 the engine's output is not the input (3.7 to 3.8 % of the pixels, up to 17 codes, in
> game). Make 0 an exact pass-through in the engine, or leave it to the hosts (the NGX DLL already skips the
> network at 0)?
> New §O21: round 3's engine reads 7.97 to 8.24 ms in game, no better than the engine of before the round.
> Where did the headless gain go?
> New §O22: DLSS Frame Generation generated no frame on the evening of 2026-12-22 in any state. Re-run the
> check of the round-3 state under frame generation when the machine generates frames again.

**`AGENTS.md` §4b**, in "It runs in game": "A second route exists: `LARP_COMPACT_NR_ROUTE=ngx` has the host
load our `nvngx_dlssnr.dll` itself and make the NGX calls (no NGX core, no signature); same picture bit for
bit, +0.11 to +0.14 ms a frame (INTEGRATION §I16). The F10 menu has a "Compact NR intensity" row (Graphics),
not yet tried by hand."; and replace "Not started: NGX snippet interface" accordingly.

**`docs/measurements/README.md`, "How to reproduce"**:

```
# the NGX DLL loaded by the host, against the direct route (alternate the two)
& "$copy\compactnr-tools\bench.ps1" -NR on -Via ngx -Tag ngx -Timing C:\tmp\ngx.csv -Priority High
& "$copy\compactnr-tools\bench.ps1" -NR on          -Tag dir -Timing C:\tmp\dir.csv -Priority High
python swarm/r3/ngxroute/work/summary.py ...      # reads swarm/r3/ngxroute/logs/<tag>.csv
# the picture: capture the engine's first 30 frames, replay them offline, compare
& "$copy\compactnr-tools\bench.ps1" -NR on -Via ngx -Seq <folder> -SeqAt 1 -SeqFrames 30
sh swarm/r3/ngxroute/work/replay.sh <folder>/seq-<n> <name> 30 queue
python swarm/r3/ngxroute/work/seqcmp.py <folder>/seq-<n> swarm/r3/ngxroute/replay-<name>
```
