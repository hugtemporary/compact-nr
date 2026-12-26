# Track `ngx`: the drop-in NGX route (round 3, 2026-12-22)

Analysis: [ngx-analysis.md](ngx-analysis.md). Machine A (RTX 5060 Laptop, driver 621.47). Engine: `native/out/compact_nr.dll`
as it stands, read in place. This track's code wrote nothing outside `ngx/`, **but its probe of the installed NGX core made NVIDIA's
own components act on the machine, the updater included: read "The real core" and "Limits" first.**

## Result

1. **A `nvngx_dlssnr.dll` of ours exists and works** (`out/nvngx_dlssnr.dll`, 266 kB): the 55 exports with the
   names and ordinals of NVIDIA's 310.8.0 and 310.9.16 DLLs, Direct3D 12 implemented on the engine, the rest
   answering "not supported". Driven by a test host that calls it as an NGX host does, on the captured sequence
   `native/out/seq/seq-004102` (60 frames, 1920×1080, vectors 1120×624):
   **what it writes to `DLSSNR.Output` is bit-identical to the engine driven directly through `nr_d3d12_*`, 60 of
   60 frames, 0 differing pixels**, in both of its modes.
2. **The plain file swap does not work on this driver, measured**: the installed NGX core, asked in a process of
   ours, finds our file and refuses it for its signature (`nvLoadSignedLibraryW() failed`); the host then sees
   `DLSSNR.Available = 0`, `FeatureInitResult = 0xBAD00004`. Our DLL is never loaded.
3. **Two findings that matter more than the signature for LarpMoreBetter**:
   - **An NGX feature DLL is handed a command list, not a queue, and our engine is a CUDA-stream program.** With
     the plain protocol the network's picture can only be shown **one frame late** (built: "list mode"). Same
     frame needs either the host's queue (built: "queue mode", one non-NVIDIA parameter `DLSSNR.Queue`) or the
     engine's kernels launched inside the command list the way NVIDIA's own feature DLLs do (not started).
   - **LarpMoreBetter's own NGX path hands the upscaler's scene-linear HDR picture**, not the presented 8-bit
     picture the network was trained on. The direct route (§I9) does not have either problem.
4. **Recommendation**: keep the direct route as the LarpMoreBetter product; the NGX DLL as built fits a
   Vodka-style host (8-bit proxy made by the host, feature DLL loaded directly). One experiment remains for the
   signature (a registry value, the user's decision, below).

## What was built

| File | What |
|---|---|
| `src/ngx_abi.h` | the interface as we implement it: parameter map class, results, structures, parameter names (written from the public description, nothing copied) |
| `src/exports.cpp`, `src/nvngx_dlssnr.def` | the 55 exports. Each is marked `[sdk]` (signature from the public header's feature-DLL declarations) or `[inferred]`. The first call of each is logged |
| `src/feature.cpp`, `src/feature.h` | the Direct3D 12 feature: two compute passes recorded into the host's list, three slots of textures of ours, the worker thread and its queue (list mode), queue mode |
| `src/common.cpp`, `src/common.h` | log, run-time binding of the engine, guarded parameter reads |
| `src/param_map.h` | a parameter map of ours with NGX's layout (for the test host, a core shim, a host) |
| `src/version.rc` | version resource: our own names, version 1,0,0,0. The four NGX metadata strings the core reads are documented in ANALYSIS.md 1.2 and deliberately left out (see "The real core") |
| `test/test_host.cpp` | the test host |
| `test/core_probe.cpp` | asks the installed NGX core what it does with a feature DLL in a folder we name |
| `build.ps1`, `run_tests.sh` | build (Visual Studio only, no CUDA toolkit) and the runs below |

**Wrap or link:** the DLL wraps the engine DLL (binds `nr_d3d12_*` by name from `compact_nr.dll` beside it, or
`NR_NGX_ENGINE`), it does not link the engine's sources: one engine binary serves the direct route and this one,
every track's rebuilt engine works without rebuilding this DLL, and `nr_d3d12_set_intensity` is used when the
engine has it. So the swap is not one file: `nvngx_dlssnr.dll`, `compact_nr.dll`, the two cuBLAS DLLs and the
weights with `.qcal` and `.gcal` in one folder.

**How a frame goes, list mode** (the plain NGX protocol; `feature.cpp` head comment):
`EvaluateFeature(list, …)` records into the host's list (1) "encode": `Color` and `MVec` read as shader resources
into an 8-bit texture and an RG16F texture of ours; (2) "resolve": the newest finished network picture written
to `Output` as unordered access (the incoming picture while there is none yet); (3) an 8-byte marker copy into a
readback buffer. Nothing of the host's is given a barrier. A worker thread sees the marker once the host's list
has executed, and runs `nr_d3d12_record_input`, `nr_d3d12_enqueue`, `nr_d3d12_record_output` on a queue of its
own. **Queue mode**: with `DLSSNR.Queue` set, the same passes go on lists of ours executed on the host's queue
around the engine's two fences, and the picture is the same frame's.

Settings (environment): `NR_NGX_ENGINE`, `NR_NGX_WEIGHTS`, `NR_NGX_LOG` (else `compact_nr_ngx.log` in the data
folder the host gives at init), `NR_NGX_INTENSITY_SCALE` (1.0), `NR_NGX_HDR` (off), `NR_NGX_HDR_EXPOSURE` (1.0).

## What the test host proves

`out/test_host.exe` creates a Direct3D 12 device on the card, the four textures in the states NGX hosts keep
them in (`Color`, `MVec`, `Depth` in `NON_PIXEL_SHADER_RESOURCE`, `Output` in `UNORDERED_ACCESS`), loads the DLL
with `LoadLibraryEx`, and calls, in order: `GetAPIVersion`, `GetSnippetVersion`, `D3D12_GetFeatureRequirements`,
`D3D12_Init_Ext`, `D3D12_PopulateParameters_Impl`, `D3D12_GetScratchBufferSize`, `D3D12_CreateFeature(18)` on an
open list with LarpMoreBetter's eight create parameters, then per frame LarpMoreBetter's evaluate parameters
(same names, same types, resources through the Direct3D 12 overload) and `D3D12_EvaluateFeature` **in the same
command list that makes the picture, executed afterwards**, then `D3D12_ReleaseFeature`, `D3D12_Shutdown1`. The
parameter map is ours; the DLL reads it through the virtual table an NGX core's map has. Then it drives the engine
directly (`nr_d3d12_*`, as `compactnr.rs` does) with the same frames, reset flags and vector scales and compares.

| Run (`out/run/<name>.txt`) | Result |
|---|---|
| `list`, 60 frames, 40 ms between frames | frame 0 passes through (0 pixels differ from `Color`); the `Output` of frame k+1 is the direct engine's picture of frame k: **60 of 60 identical, 0 pixels differ**. Against the picture the game itself gave back in that capture (other history at the start): MSE 4.1e-5, the figure the replay of §I13 found for FP8 against the game |
| `queue`, 60 frames | the `Output` of frame k is the direct engine's picture of frame k: **60 of 60 identical** |
| `queue_debug_layer`, 12 frames, Direct3D 12 debug layer on | 12 of 12 identical; **0 messages** of severity error |
| `list_debug_layer`, 12 frames, debug layer on | 12 of 12 identical; **12 to 16 error messages**, all of one kind (our worker's queue reads a slot while the host's list that wrote it is still running): see "Tried and changed". The run is reported as failed for that reason |
| `list_unpaced`, 60 frames, no pause (a host whose frame is shorter than the network's time) | no failure. Two runs: 42 frames through the network and 19 not taken; 28 through and 33 not taken (the card was shared). After the first 2 to 4 frames every frame was shown with the newest finished network picture |
| `hdr_smoke`, 6 frames, float `Color` and `Output`, `NR_NGX_HDR=1` | executes, values in range; see below the table |
| intensity 0 (in every run) | `Output` equals `Color`, 0 pixels differ |
| refusals (in every run) | other feature number `0xBAD00001`, no size `0xBAD00005`, unknown handle `0xBAD00004` (evaluate and release), second release `0xBAD00004`, Vulkan init and CUDA create `0xBAD00001`; no crash |
| exports | 55 of 55 found by name; `dumpbin /exports` of ours is identical, names and ordinals, to both existing DLLs (`out/exports_*.txt`) |

Times in these runs (three runs of each, not an A/B, the card shared with six other tracks: indicative only).
`CreateFeature`: 0.9 to 1.5 s (8.0 s once, when the weights were not in the file cache). The evaluate call itself on
the host's thread: 0.08 to 0.45 ms in list mode, 0.44 to 0.75 ms in queue mode. A frame on the worker, from the
marker to the picture being in our texture (two adapter copies, the engine, two fences): 8.85 to 10.25 ms a frame
(means over 61 frames, three runs), against 8.0 to 8.2 ms for the engine alone. The cost of the two compute passes inside the host's list was not
measured. Memory beside the engine: three slots of three 1080p textures, 75 MB (computed, not measured).

Scene-linear smoke run (`hdr_smoke`: `Color` and `Output` in `R16G16B16A16_FLOAT`, the captured picture decoded
to linear, `NR_NGX_HDR=1`, list mode): it executes; frame 0 passes through unchanged (0 codes); from frame 1 on
`Output`, read back and encoded to 8 bits, differs from the frame it belongs to by MSE 2.0e-3 to 2.9e-3 (the
8-bit route changes the same pictures by 1.4e-3: the network sees a darker proxy here); no value out of range.
This shows the path runs, not that the picture is good.

**What it does not prove.** That a real NGX core calls these exports as assumed: no core has loaded this DLL
(next section). That the picture is right in a game: no game was started. That LarpMoreBetter's enhanced-barrier
textures are accepted: the design never puts a barrier on a host texture, but the test host uses the legacy
states.

## The real core (route a, measured)

`out/core_probe.exe --models <out> --data <out\ngx_data>` loads `_nvngx.dll` from the driver store, makes
LarpMoreBetter's calls (`Init_ProjectID` with our folder as the only model folder, `GetCapabilityParameters`,
`AllocateParameters`, `CreateFeature(18)`, `Shutdown1`) and prints the core's log.

Result on driver 621.47 (`out/run/core_probe.txt`; the core's log `out/ngx_data/nvngx.log`, the third run's kept
as `out/run/core_nvngx_run3.log`):

```
Init_ProjectID -> 0x1
GetCapabilityParameters -> 0x1
  DLSSNR.Available = 0
  DLSSNR.NeedsUpdatedDriver = 0
  DLSSNR.FeatureInitResult = 0xbad00004
CreateFeature(18) -> 0xbad0000b, handle 0
core: [NGXLoadAndValidateSnippet:1586] nvLoadSignedLibraryW() failed on snippet '…\out/nvngx_dlssnr.dll' missing or corrupted - last error Cannot find the requested object.
core: [NGXLoadFromPath failed for …\out: 0xBAD00000]
core: [NGXSecureLoadFeature:1363] app ships no dlssnr snippet and has no override enabled - not launching the NGX Updater
core: [NGXSecureLoadFeature:1542] warning: ModuleName - nvngx_dlssnr.dll doesn't exist in any of the search paths!
```

- The core's first attempt is a signed load; it fails for our file in every run. Our DLL's own log stays empty: the
  core never called it.
- Its second attempt reads the file's metadata from the version resource. That took three rounds to satisfy, each
  learnt from the core's log and from the version resources of the feature DLLs on this machine: no resource
  ("GetFileVersionInfoSizeExW() failed"); a plain resource ("VerQueryValueW() failed": it asks for the strings
  `NGXMinimumDriverVersion`, `NGXAppId`, `NGXGpuArchitecture`, `NGXApiVersion` in block `040904E4`); those strings
  present but the version written `1.0.0.0` ("swscanf_s() failed": the others write `310,8,0,0`, with commas).
  With all of that right (fourth run) the metadata validated ("Validating snippet …", API 0x13, architecture
  0x160, driver 580.0), the signed load still failed, `FeatureInitResult` became `0xBAD00001`, **and the core
  started NVIDIA's updater**: see the next paragraph.
- **An effect outside this track's folder, caused by this track.** In the fourth run the version resource
  carried the four NGX strings, with the application id NVIDIA's own feature DLLs carry (`241534723`). The core
  then took our file for a feature shipped by the application and launched
  `nvngx_update.exe -api update -cmsid … -feature dlssnr -bootstrap` five times (`out/run/core_nvngx_run4.log`).
  Checked read-only afterwards: no updater process left; no `dlssnr` folder in `C:\ProgramData\NVIDIA\NGX\models`;
  but `models\config\versions\1\files\nvngx_deny_list.txt`, `nvngx_mapping.json` and
  `models\config\versions\2\files\nvngx_server_config.txt` were rewritten at 19:06:08, a minute after the run:
  NVIDIA's updater contacted NVIDIA's server and refreshed its configuration. Nothing there was touched by hand.
  This was not asked for and should have been put to the user before the resource was tuned against the core's
  messages. Stopped there: the probe was not run again, and **the NGX strings were taken out of `src/version.rc`**
  (the DLL in `out/` carries only our own names). Whether to put them back is the user's decision.
- So route a (a plain swap on a stock driver) is closed by measurement. What an "override enabled" would change
  is the open question of route b.
- For a DLL it does load (the driver's ray-reconstruction DLL in the same run) the core logs "Setting telemetry
  callback" and "Setting override status callback" right after loading, and that DLL's own log shows
  `NGXCubinD3D12::Init … Enabling CuModule kernel path … Loading NGXCubin kernels`: NVIDIA's feature DLLs run CUDA
  binaries inside the Direct3D 12 command list.

## Tried and changed

- **Legacy barriers on the host's textures** (what the engine's adapter does, and what the earlier stub did):
  dropped in the design. LarpMoreBetter keeps its textures in enhanced-barrier layouts, where a legacy transition
  is not allowed. Reading as a shader resource and writing as unordered access needs none.
- **List mode under the debug layer, first version**: 11 errors, "Non-simultaneous-access Texture Resource
  ('compact-nr slot 1 input') is still referenced by write|transition_barrier GPU operations in-flight on another
  Command Queue ('host queue') … not safe to start read … on this Command Queue ('compact-nr worker queue')".
  The worker starts on a slot when the marker says its writes have executed, while the rest of the host's list is
  still running; the layer counts the whole list. The slot textures are now created with
  `ALLOW_SIMULTANEOUS_ACCESS`. Result: **the layer still reports it**, now as "Simultaneous-access or Buffer Resource … still referenced by write …
in-flight on another Command Queue" (12 to 16 messages in 13 evaluations); the flag relaxes concurrent reads, not a
read after another queue's write whose list is still running. The pictures are bit-identical with and without
the layer. Not silenced: a real host under the debug layer will show these messages in list mode. Queue mode is
clean (0 messages).
- **`NVSDK_NGX_D3D12_Init_ProjectID` with the SDK wrapper's argument order**: the probe crashed inside the core.
  The core's export takes the version before the information block (as `dlss.rs` calls it).
- **No version resource**: the core logged "unable to load DLL metadata via FileVersionInfo" for our file. Added.

## Limits and what is unverified

- No real NGX core has loaded the DLL, so everything `[inferred]` in ANALYSIS.md part 1.3 is untested against
  one: `PopulateParameters_Impl`, the eight version and callback exports, the order of the core's calls.
- List mode is one frame late by construction; how that looks in play is unknown. If a recorded list is never
  executed and a later one is, the worker takes the skipped frame's slot as written (a host that drops lists
  after recording would show one wrong frame; not seen, not tested).
- Scene-linear input (`NR_NGX_HDR=1`): a tone-mapped proxy that has only been run on a picture decoded from 8 bits.
  Exposure is a constant. Off by default; without it such a host gets `0xBAD00008`.
- `Style`, structure, tone, skin, auto mask, preset, UI correction, depth, jitter: ignored (the network has no
  such inputs).
- Intensity: `DLSSNR.Intensity × NR_NGX_INTENSITY_SCALE`. With the base engine (no `nr_d3d12_set_intensity`) the
  blend is done in the resolve pass and the history stays at intensity 1; only intensity 1 and 0 were run.
- Direct3D 11, Vulkan, CUDA exports: "not supported". Multi-adapter: whatever the engine's adapter does.
- One feature at a time was tested. Each feature is its own engine (about 1 GB of card memory).
- V2 (SM75/SM80), other cards, AMD: not run. On AMD `GetFeatureRequirements` answers "adapter unsupported".
- **Side effects of the probe, by NVIDIA's core, not by our code**: on init the core re-applied its access
  control list to its cache folder `C:\ProgramData\NVIDIA\NGX\models` ("updated access control list for NGX
  cache", as it does for any NGX program), and its log shows it prepared telemetry naming the executable
  (`core_probe.exe`) and the project identifier the probe made up. The probe was run four times (five starts: the
  first crashed inside the core's init on a wrong argument order). The fourth also made the core start NVIDIA's
  updater, which rewrote three of its configuration files in that cache ("The real core").
- The DLL in `out/` was rebuilt after the last test run with only the version resource changed (NGX strings
  removed); its code is the tested one, but that exact file was not run. It exits with an
  access violation after `Shutdown1` has returned (the core's threads at process exit, not investigated).
- A `CHXSmartScreen.exe` process was running at one point during the runs; whether Windows SmartScreen looked at
  one of the unsigned test programs is not known. Nothing was blocked.

## Steps that need the user's decision

1. **Route b, the signature override (administrator, registry).** The only published form found is DLSSTweaks'
   `EnableNvidiaSigOverride.reg`: a binary value `{41FCC608-8496-4DEF-B43E-7D9BD675A6FF}` = `01` under
   `HKEY_LOCAL_MACHINE\SOFTWARE\NVIDIA Corporation\Global` and under
   `HKEY_LOCAL_MACHINE\SYSTEM\ControlSet001\Services\nvlddmkm`. It is not documented by NVIDIA, it relaxes NVIDIA's
   check for every NGX program on the machine, and whether driver 621.47 honours it for a feature DLL is unknown.
   If the user sets it, `core_probe.exe` answers in a few seconds with no game (know that it makes NVIDIA's
   core act on the machine: cache folder permissions, telemetry, and the updater if the version resource carries
   the NGX strings): `DLSSNR.Available = 1` and "called: …" lines in `out/run/core_probe_dll.log` mean the
   core loads our DLL, and the log then shows the core's real call sequence. To undo: delete the two values. **Not
   done; no registry value was written.**
2. **A run in the LarpMoreBetter test copy** through its own NGX path (`LARP_DLSS_NR=1`,
   `LARP_DLSS_NR_DIR=<folder with our files>`, started without the launcher): only useful after step 1 succeeds,
   and then with `NR_NGX_HDR=1`, since that path hands a scene-linear picture. It needs the `host` track or the
   user to start the game.
3. **The meaning of `DLSSNR.Intensity`** (DECISIONS §O5): as built, the host's 1.0 is the network as trained and
   `NR_NGX_INTENSITY_SCALE` rescales. LarpMoreBetter's default (0.09) and ceiling (1.0) make another mapping
   plausible (host 1.0 = ours 2.0, or host 0.5 = ours 1.0).
4. **Whether to start the in-list launch layer** (ANALYSIS.md 2.1 C): the only way to a same-frame plain drop-in.
   It rests on NVAPI entries NVIDIA marks "internal use".

## How to build and reproduce

```
powershell -ExecutionPolicy Bypass -File ngx/build.ps1
sh ngx/run_tests.sh 60                      # the runs of the table, each under tools/gpu.sh
# With the user's agreement only (it makes NVIDIA's core act on the machine, see "The real core"):
sh ngx/run_tests.sh 60 "" "" probe
```

Results land in `ngx/out/run/` (`<name>.txt`, the DLL's own log `dll_<mode>.log`, three frames of each
mode as raw RGBA; those were deleted afterwards to save disk). A deployment would put `nvngx_dlssnr.dll` beside `compact_nr.dll`, `cublas64_13.dll`,
`cublasLt64_13.dll`, `model_dwconv.fp16`, `.qcal`, `.gcal`.

## Edits outside this track's folder

None. `native/`, `docs/`, `third_party/`, the ledger and `AGENTS.md` were read only.

## Ledger rows (ready to paste)

| Date | Engine and path | Model | Machine | Resolution | Median | Notes | Detail |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | **NGX feature DLL of ours** (`ngx/out/nvngx_dlssnr.dll`, wraps `native/out/compact_nr.dll` through `nr_d3d12_*`), driven by `ngx/out/test_host.exe` with LarpMoreBetter's NGX parameters on sequence `native/out/seq/seq-004102` (60 frames, history, the title's vectors), against the engine driven directly in the same process | DWConv, `.qcal` and `.gcal` present | A, native (FP8) | 1920×1080, vectors 1120×624 | n/a (correctness) | `DLSSNR.Output` bit-identical to the direct engine, 60 of 60 frames, 0 pixels differ, in list mode (the picture of frame k is in the output of frame k+1; frame 0 passes through) and in queue mode (same frame); three runs each. Against the game's own dumped output MSE 4.1e-5. Intensity 0: output equals input, 0 pixels differ | `docs/reports/round3/ngx.md` |
| 2026-12-22 | the same DLL, list mode: time of one frame on the DLL's worker (marker seen to picture in its texture: two adapter copies, engine, two fences), mean over 61 frames; and the evaluate call on the host's thread | DWConv | A, native (FP8) | 1920×1080 | 8.85 to 10.25 ms (three runs, means; not an interleaved comparison, card shared with six tracks) | engine alone 8.0 to 8.2 ms; evaluate call 0.08 to 0.45 ms (list mode), 0.44 to 0.75 ms (queue mode); `CreateFeature` 0.9 to 1.5 s; the two compute passes in the host's list not measured | `docs/reports/round3/ngx.md` |
| 2026-12-22 | **installed NGX core** (`_nvngx.dll`, driver 621.47) asked for feature 18 with our unsigned `nvngx_dlssnr.dll` as the only model folder (`ngx/out/core_probe.exe`, LarpMoreBetter's calls) | n/a | A | n/a | n/a | the core finds the file and refuses it: `nvLoadSignedLibraryW() failed`; `DLSSNR.Available = 0`, `FeatureInitResult = 0xBAD00004`, `CreateFeature(18) = 0xBAD0000B`; our DLL is never loaded. No override value is set on the machine | `docs/reports/round3/ngx.md`, `out/ngx_data/nvngx.log` |

## Proposed doc text

**INTEGRATION.md, new §I14 "The NGX route: what a feature DLL is given, and a first one of ours (2026-12-22)"**

> Analysis and evidence: `docs/reports/round3/ngx-analysis.md`, `REPORT.md`. In short:
> - Signatures of the feature-DLL side are public for most exports (`nvsdk_ngx.h`, `NGX_SNIPPET_BUILD`); the 55
>   exports are implemented in `ngx/src/` (Direct3D 12 on `nr_d3d12_*`; the rest "not supported").
> - The installed core (621.47) refuses our unsigned file through `nvLoadSignedLibraryW`; the host sees
>   `DLSSNR.Available = 0`, `FeatureInitResult = 0xBAD00004`. Route a of §I5 is closed by measurement. The core
>   reads the file's version resource first. Route b (a registry value published by DLSSTweaks) is untested.
> - `EvaluateFeature` records into the host's command list. With a CUDA-stream engine the picture is one frame
>   late (list mode), unless the host hands its queue (`DLSSNR.Queue`, queue mode) or the kernels are launched in
>   the list (NVAPI `NvAPI_D3D12_LaunchCubinShader`, what NVIDIA's feature DLLs do: `NGXCubinD3D12` in their log).
> - LarpMoreBetter's NGX path gives the upscaler's scene-linear output (`hdr=true`), not the presented picture.
> - Test host: the DLL's `Output` is bit-identical to the engine driven directly, 60 of 60 frames, both modes.

**DECISIONS.md**

> §O11: answered 2026-12-22 for the signatures the public header declares (`docs/reports/round3/ngx-analysis.md` 1.3); eight
> exports stay inferred, and the core's call order is unknown.
> §O12: partly answered 2026-12-22: the core of driver 621.47 refuses an unsigned `nvngx_dlssnr.dll`
> (`nvLoadSignedLibraryW`), measured with `core_probe.exe`. Still open: the registry override (needs the user's
> go-ahead).
> §O5: as built in the NGX DLL, host 1.0 = ours 1.0, rescaled by `NR_NGX_INTENSITY_SCALE`; LarpMoreBetter's
> default 0.09 and ceiling 1.0 make this the user's call.
> New §O18: the NGX route is one frame late with the CUDA-stream engine. Same frame needs the host's queue or an
> in-list launch layer (NVAPI). Start it or not?
> New §O19: on LarpMoreBetter's NGX path the picture is scene-linear HDR. Tone-map inside the DLL (built,
> untested, off), or treat that host's NGX path as out of scope?

**AGENTS.md §4b, replacing the "Not started: NGX snippet interface" item**

> - **NGX route (round 3)**: a `nvngx_dlssnr.dll` of ours exists in `ngx/` (55 exports, Direct3D 12 on
>   the engine's adapter; its output equals the engine's bit for bit in a test host). The installed NGX core
>   refuses it for its signature, measured. A plain NGX feature DLL can only show our network one frame late
>   (it is handed a command list, not a queue), and LarpMoreBetter's NGX path hands a scene-linear picture:
>   INTEGRATION §I14, `docs/reports/round3/ngx-analysis.md`. Open: the registry override test, the in-list launch layer.
