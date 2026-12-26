# Integration

How our DLL gets into a host and runs there, as things stand on 2026-12-25. Each section is the current statement
of its subject. What was tried first, the diagnoses and who did what on which day are in `docs/reports/` (one
report per track per round), in the ledger `docs/measurements/README.md`, in `docs/DECISIONS.md` and in git; the
sections point there.

**The product is one file**, `nvngx_dlssnr.dll`, with the engine and the NGX exports inside (§I19, DECISIONS
§D41). Built with the model inside (§I19, DECISIONS §D49) it needs nothing beside it; else the weights. A small `nvngx_dlssnr.dll` that binds `compact_nr.dll` at run time
(§I14) is the same code as two files and stays a development build.

**A host has to load the file itself.** NVIDIA's NGX core refuses a feature DLL NVIDIA did not sign (§I5), so
replacing the file in a stock game does not work. Where things run:

| Host | How the network gets in | In a game | Sections |
|---|---|---|---|
| The model author's Vodka fork | The host loads `nvngx_dlssnr.dll` itself, accepts it by its SHA-256, hands an 8-bit picture and its queue. No host change | Both builds of the merge, 2026-12-25: one file 6.03 to 6.09 ms, two files 6.02 to 6.06 ms on the card | §I17, §I18 |
| LarpMoreBetter 0.8.1, patched and built from source | The host loads `compact_nr.dll` and drives the engine (direct route, default), or loads our `nvngx_dlssnr.dll` and makes the NGX calls (NGX route) | Engines up to 2026-12-23. Nothing of the merge, and not the one file: the patch still looks for `compact_nr.dll` by name | §I9, §I10, §I11, §I15, §I16, §I18 |
| **LarpMoreBetter 0.8.1 as released**, no file of it changed | The loader (`loader/`), a DLL in the host's `mods` folder that takes the vectors and the finished picture from the running program | 2026-12-25: 5.9 to 6.1 ms on the card, with and without frame generation | §I20 |
| The same, and any host that asks NVIDIA's core for the feature | A file swap | Does not work: the launcher and the core each refuse an unsigned DLL | §I1 to §I3, §I5 |
| `ngx\out\test_host.exe` | A Direct3D 12 test program that calls the DLL as a host does, on a captured sequence | Not a game | §I14, §I19 |

**Decided on 2026-12-25 and not built yet** (the sections describe the DLL as built): one retry after a failed
frame (§D42); an intensity of 1.25 as the DLL's own default (§D47; the loader sets it, §I20); the DLL tuning itself (§D45); the patched LarpMoreBetter no longer looking for `compact_nr.dll` (§D41).

**Never exercised in a game**: `ReleaseFeature` and `Shutdown1` (both Vodka sessions of 2026-12-25 ended on the
host's timeout, §I17); a real fault (§I19); the FP16 path, the chain and half resolution; any card but machine
A's; a real NGX core calling the DLL.

Placeholders: `<package>` is the Vodka fork's package folder, `<copy>` the deployed copy of a LarpMoreBetter
install (§I10). The released LarpMoreBetter is in the user's game folder. Machine A is the development laptop
(RTX 5060 Laptop GPU, 8 GB, driver 621.47).

## I1. First target: LarpMoreBetter 0.8.1

`LarpMoreBetter-0.8.1\` in the user's game folder is a binary release: `larp-launcher.exe`, `bin\larp.exe`,
`bin\larp-znver5.exe`, no source. It is GPL-3.0-or-later; `bin\BUILD.txt` gives `engine_commit=ec5b73ab…` and
`bin\version.json` names the repository `larp-more-better/larp-more-better` (on `git.gtahub.st` and GitHub). The
source of the release is commit `82a3657`, which `host\larp-more-better\setup.ps1` checks out into
`third_party/larp-more-better` (§I10).

It renders with Direct3D 12 and supports DLSS 5 neural rendering through NGX, off by default (`logs\play.log`:
"DLSS 5 NR: off -> off"). The install holds no `nvngx_dlssnr.dll`, and `bin\dlssnr\` does not exist (read
2026-12-22). How it calls the feature: §I2. Where it looks for the DLL: §I3. Why our DLL cannot simply be put
there: §I5. How the network runs in it all the same: §I9.

## I2. How a host calls neural rendering through NGX

Read in LarpMoreBetter's source (`crates/larp-gpu/src/nr.rs` at `82a3657`, 2026-12-22):

1. The host loads NVIDIA's NGX core, `_nvngx.dll`, from the driver store (registry key
   `HKLM\SOFTWARE\NVIDIA Corporation\Global\NGXCore`, value `FullPath`). Nothing of NVIDIA's is linked.
2. It calls the core's exports: `NVSDK_NGX_D3D12_Init_ProjectID`, `GetCapabilityParameters`, `AllocateParameters`,
   `DestroyParameters`, `CreateFeature`, `EvaluateFeature`, `ReleaseFeature`.
3. The core finds and loads `nvngx_dlssnr.dll` from the model folders it was given. The host never loads the
   feature DLL itself.
4. The feature number is not in the public SDK. LarpMoreBetter probes 18 (`NVSDK_NGX_Feature_Reserved18`) first,
   then 14, 16, 17, and keeps the one that works; `LARP_DLSS_NR_FEATURE` forces one. Creation is skipped when the
   capability map reports `DLSSNR.Available = 0`.

Parameters the host sets (the model's own names, as in RTX Remix's `rtx_ngx_wrapper.cpp`):

| When | Parameters |
|---|---|
| Create | `Width`, `Height`, `DLSSNR.Width`, `DLSSNR.Height`, `DLSSNR.Hint.Render.Preset`, `CreationNodeMask`, `VisibilityNodeMask`, `FreeMemOnReleaseFeature` |
| Evaluate, resources | `DLSSNR.Color`, `DLSSNR.Output`, `DLSSNR.MVec`, `DLSSNR.Depth`, optional `DLSSNR.<name>Subrect…` |
| Evaluate, scalars | `DLSSNR.MVecScaleX`, `DLSSNR.MVecScaleY`, `DLSSNR.Reset`, `DLSSNR.DepthInverted`, `DLSSNR.Enabled` |
| Evaluate, look | `DLSSNR.Intensity`, `DLSSNR.LocalStructureStrength`, `DLSSNR.LocalToneStrength`, `DLSSNR.SkinStructureStrength`, `DLSSNR.Style` (0–2), `DLSSNR.UseAutoMask` |
| Capability | `DLSSNR.Available`, `DLSSNR.NeedsUpdatedDriver`, `DLSSNR.FeatureInitResult` |

The resources are `ID3D12Resource` textures. On this path the host copies the upscaled picture and passes the copy
as `Color`; `Output` is the title's own output texture. Neural rendering runs after DLSS or DLAA and needs one of
them as the upscaler. The picture is the upscaler's scene-linear HDR output, which is not what our network takes
(§I14).

What our DLL reads of these, and the parameters of its own: §I14.

## I3. Where the released 0.8.1 looks for the DLL

From strings in `larp.exe` and `larp-launcher.exe`, confirmed in the source:

- Search order (`find_dll_dir`): the explicit override; `bin\dlssnr\<build>` for each candidate build;
  `bin\dlssnr`; `bin\dlss-nr-compat`; the same `dlssnr` folders one level above `bin`; `LARP_DLSS_PATH`;
  `bin\dlss`; `bin`. `dlss-nr-compat` is only one more search folder: it loads nothing differently.
- Build resolution when unset: `fp16` on Ada, Ampere and Turing, `standard` on Blackwell. Naming `fp8` searches
  `fp8` then `standard`.
- Overrides: `LARP_DLSS_NR_PATH`, `LARP_DLSS_NR_DIR`. `[overrides]` in `lmb.toml` takes `LARP_*` entries.
- Build choice: `dlss_nr_build` / `LARP_DLSS_NR_BUILD`, values `fp8` and `fp16`. Messages: "RTX 20/30/40 requires
  FP16", "Using FP16 because bin/dlssnr/fp8 is missing".
- Other settings: `dlss_nr`, `dlss_nr_intensity`, `dlss_nr_structure`, `dlss_nr_tone`, `dlss_nr_skin`,
  `LARP_DLSS_NR_MODEL`, `LARP_DLSS_NR_PRESET`, `LARP_DLSS_NR_NETWORK`, `LARP_DLSS_NR_AUTOMASK`,
  `LARP_DLSS_NR_FEATURE`.

The host's `fp8` / `fp16` split lines up with our V1 / V2; a DLL that selects its own path can sit in both
folders. None of this gets our DLL loaded: the folders are handed to NVIDIA's core, which refuses it (§I5). The
patched host does not use this search (§I9).

## I4. What the DLL exports

An NGX feature DLL ("snippet") is called by the NGX core, not by the application. NVIDIA's `nvngx_dlssnr.dll`
(310.8.0 and 310.9.16) exports 55 functions: the 54 of the Ray Reconstruction DLL `nvngx_dlssd.dll` plus
`NVSDK_NGX_CUDA_GetScratchBufferSize` and `NVSDK_NGX_SetRuntimeParamsCallback`, minus
`NGX_SNIPPETS_GetRequiredDriverSupport` (DECISIONS §O11). The Direct3D 12 and common ones:

```
NVSDK_NGX_D3D12_Init                    NVSDK_NGX_D3D12_Init_Ext
NVSDK_NGX_D3D12_CreateFeature           NVSDK_NGX_D3D12_EvaluateFeature
NVSDK_NGX_D3D12_ReleaseFeature          NVSDK_NGX_D3D12_Shutdown        NVSDK_NGX_D3D12_Shutdown1
NVSDK_NGX_D3D12_GetFeatureRequirements  NVSDK_NGX_D3D12_GetScratchBufferSize
NVSDK_NGX_D3D12_PopulateParameters_Impl
NVSDK_NGX_GetSnippetVersion             NVSDK_NGX_GetAPIVersion         NVSDK_NGX_GetApplicationId
NVSDK_NGX_GetDriverVersionEx            NVSDK_NGX_GetGPUArchitecture
NVSDK_NGX_SetOverrideStatusCallback     NVSDK_NGX_SetTelemetryEvaluateCallback
```

The same families exist for Direct3D 11, Vulkan and CUDA.

**Ours** (`ngx/src/export_names.inc`, `nvngx_dlssnr.def`): the same 55 names at the same ordinals. Direct3D 12 is
implemented on the engine's adapter (`nr_d3d12_*`, `native/vodka_bridge.h`); Direct3D 11, Vulkan and CUDA answer
"not supported". Most signatures are public (`nvsdk_ngx.h`, `NGX_SNIPPET_BUILD`); eight exports stay inferred,
and the order in which a real core calls them is unknown, since no core has loaded the DLL (§I5). The two hosts
that load it themselves make five calls: `NVSDK_NGX_D3D12_Init_Ext`, `CreateFeature`, `EvaluateFeature`,
`ReleaseFeature`, `Shutdown1`. The one-file DLL adds the engine's own exports behind ordinal 55 (§I19). Detail:
`docs/reports/round3/ngx-analysis.md`.

## I5. The signature problem

This is why a file swap does not work. There are two gates, and nothing in LarpMoreBetter gets around either
(source read 2026-12-22):

1. **The launcher.** `launcher/apps/larp-launcher/src/nvidia.rs` runs `verify(&nr, true)` on `nvngx_dlssnr.dll`
   whenever DLSS 5 is set to `fp8` or `fp16`: `WinVerifyTrust` plus a check that the signer is "NVIDIA
   Corporation". An unsigned DLL stops the launch with "invalid nvngx_dlssnr.dll". Starting `bin\larp.exe`
   directly with the `LARP_*` variables skips the launcher and this gate.
2. **The NGX core.** It loads the feature DLL itself. Measured with our DLL on driver 621.47 (2026-12-22):
   `nvLoadSignedLibraryW() failed`; the host sees `DLSSNR.Available = 0` and `DLSSNR.FeatureInitResult =
   0xBAD00004` (feature not found); our DLL is never loaded. The host then prints: "NGX did not load
   nvngx_dlssnr.dll (verify a signed NVIDIA Blackwell nvngx_dlssnr.dll is in bin\dlssnr\ or bin\dlssnr\standard\;
   unsigned community openNR builds are rejected by signed NGX)".

The community FP16 build (`nvngx_dlssnr_compat-fp16-310_9_16-cuda13_4_3` in
`packaging/frontier-launcher/bin/graphicsmods.sha256`) is not signed either (DECISIONS §O14).

| # | Route | State |
|---|---|---|
| a | Load as the community build does | Closed: the host has no bypass, the core refuses the file |
| b | NGX signature override in the registry (DLSSTweaks' value: machine-wide, administrator) | Not set, not tested, and not to be without a new decision (DECISIONS §D22, §O12). On machine A the `NGXCore` key holds only `FullPath` and `Installed` |
| c | The host loads our NGX DLL itself and calls its exports, as Vodka's "openNR" path does | Done in the Vodka fork (§I17) and in the patched LarpMoreBetter (§I16) |
| d | The host drives the engine's own `nr_d3d12_*` ABI | Done in the patched LarpMoreBetter: its default route (§I9) |

Routes c and d need a host that is built for it or that accepts the file by other means. No registry change is
made without the user's explicit go-ahead (CONVENTIONS §C8).

**Do not load the driver's `_nvngx.dll` from a probe without the user's agreement.** The core then re-applies the access
rights of `C:\ProgramData\NVIDIA\NGX\models`, prepares telemetry and, when our version resource carried the four NGX metadata strings (`NGXMinimumDriverVersion`,
`NGXAppId`, `NGXGpuArchitecture`, `NGXApiVersion`) with NVIDIA's application id, started `nvngx_update.exe … -feature
dlssnr -bootstrap` and rewrote three of NVIDIA's configuration files in that cache. The strings stay out of
`ngx/src/version.rc`. The probe (`core_probe.exe`, round 3) and what it did: `docs/reports/round3/ngx.md`.

## I6. The other pattern: Bandaid's `larp_nr`

Parked; a reference only (REFERENCES §R4). `bandaid\` runs OpenDLSS's engine in another larp build with no NGX: a
seven-function C ABI (`neural\larp_nr.h`), a Direct3D 12 side with three shared buffers and a shared fence
(`neural\bridge.cpp`), and the Rust caller on which the host side of §I9 was modelled.

## I7. Plan for the first run in LarpMoreBetter

Replaced by §I9, then by §I20.

## I8. Build check of OpenDLSS

Parked: OpenDLSS is the reference engine, not what we ship (REFERENCES §R1). `third_party/open-dlss` at `b9d4f7e` builds
unmodified on machine A (`scripts\fetch_tools.ps1`, then `scripts\build.ps1`); `dlss5vk` takes `--model <dir>`, eleven
stage files extracted from NVIDIA's 310.8.0 DLL. Baseline timings: the ledger (DECISIONS §O15).

## I9. The patched LarpMoreBetter: the direct route

A LarpMoreBetter built from source with `host/larp-more-better/patches/0001-compact-nr.patch` (on `82a3657`,
v0.8.1) loads `compact_nr.dll` itself and drives the engine through its Direct3D 12 adapter
(`native/vodka_bridge.h`, `nr_d3d12_*`). NGX is not involved, no signature is checked or bypassed, no registry
value is touched, and the host's own DLSS 5 path (`crates/larp-gpu/src/nr.rs`) is unchanged and independent.
Build and deploy: §I10. The same host can reach the network through our NGX DLL instead: §I16.

**The patch.** `crates/larp-gpu/src/compactnr.rs` (with `compactnr/ngx.rs` and `compactnr/params.rs`), the menu
rows of §I16 and §I18, and five hooks: `pub mod compactnr;` in `lib.rs`; `crate::compactnr::dispatched(...)`
beside `crate::dlssfg::dispatched(...)` at the two dispatch sites of `dlss.rs` and in `fsr.rs` (copies the
frame's motion vectors); `crate::compactnr::submitted(lists)` in `queue.rs` (carries them to the present);
`crate::compactnr::present(...)` in `Host::present` of `host.rs`, before frame generation and the window's copy
read the picture. The header of `compactnr.rs` documents every setting, the frame, the sequence layout and the
timing columns.

**Where it runs.** At the title's present, on the first plane: the tone-mapped 8-bit picture (`R8G8B8A8_UNORM`) at
the output size, without the interface, which the title hands as a plane of its own. That is the display-referred
picture the network expects (MODEL). With one plane presented the pass does not run unless `LARP_COMPACT_NR_UI=1`.
An HDR output (a 10-bit picture) is refused with a log line.

**A frame.**

1. A list of the host's takes the title's picture to a layout a copy reads and has the adapter record its copies
   of the picture and of the motion vectors into its shared buffers (`nr_d3d12_record_input_copies`, which leaves
   the barriers to the host); the graphics queue signals the adapter's input fence.
2. `nr_d3d12_enqueue`: the engine's work waits for the input fence on its CUDA stream and signals the output fence.
3. The graphics queue waits for the output fence (`ID3D12CommandQueue::Wait`).
4. A second list: the adapter copies its output into the picture the title presents
   (`nr_d3d12_record_output_copy`). Frame generation, the window's copy and saved frames read the network's
   picture.

`LARP_COMPACT_NR_PATH=legacy`, or an engine without those two entries, goes through two textures of the host's
(`nr_d3d12_record_input`, `nr_d3d12_record_output`, which record legacy barriers): two more full copies a frame.

**Motion vectors.** The title's own (`R16G16_FLOAT`, at the render size), copied at the upscaler dispatch into a
ring of four textures. They are what the host hands DLSS with `MV.Scale`: render pixels from a pixel to where it
was. Divided by the render size that is the current-to-previous UV offset `nr.h` asks for, so
`motion_scale = vectors_scale / render size`, positive sign. Stills do not settle the sign (a flipped run showed
no ghosting either); the derivation does. Reset is the title's reset flag, or any present that was not given to
the network (menus, loading screens, the pass switched off).

**Failing soft.** A missing DLL or weight file, a create, record or enqueue call that fails, a list that cannot be
submitted: logged once ("compact NR: given up for this run"), and the picture is shown as the title made it
(verified with an empty engine folder). An output fence not signalled within 3 s is signalled by the worker thread
and the pass is given up; that watchdog has not been exercised by a real hang.

**Settings** (environment, or `[overrides]` in `lmb.toml`; the switches of `tools\ingame\run.ps1` set them):

| Variable | Meaning |
|---|---|
| `LARP_COMPACT_NR=1` | The pass on. Off without it |
| `LARP_COMPACT_NR_DIR` | The folder of `compact_nr.dll` and its cuBLAS DLLs; else `compactnr` beside the program, else `compactnr` one level above. The folder is recognised by `compact_nr.dll` |
| `LARP_COMPACT_NR_WEIGHTS` | The weight file; else `model_dwconv.fp16` in that folder (`.qcal` and `.gcal` beside it) |
| `LARP_COMPACT_NR_ROUTE` | `direct` (default); `ngx`, `ngx-list`: §I16 |
| `LARP_COMPACT_NR_PATH=legacy` | The frame through two textures of the host's, above |
| `LARP_COMPACT_NR_INTENSITY=<0..2>` | The strength of what the network adds (MODEL §M4). Not set: the engine is told nothing |
| `LARP_COMPACT_NR_INTENSITY_FILE=<file>` | The intensity while the game runs, read four times a second; `off` takes the setting away |
| `LARP_COMPACT_NR_ENABLED_FILE=<file>` | `off` / `on` while the game runs, read four times a second (§I16) |
| `LARP_COMPACT_NR_MOTION` | `0`: no vectors, so no history at all (the engine gets no `NR_MOTION` flag: "every frame a still", not "history without vectors"). `flip`: the other sign, wrong on purpose |
| `LARP_COMPACT_NR_UI=1` | Run also where the interface is drawn into the picture |
| `LARP_COMPACT_NR_SPLIT=1` | The title's picture left of the middle, the network's right |
| `LARP_COMPACT_NR_DUMP=<folder>`, `LARP_COMPACT_NR_DUMP_EVERY` | Pairs of BMP files, what the network took and gave back, every n-th frame (300), twelve at most |
| `LARP_COMPACT_NR_DUMP_CHECK=1` | With the dump: also the picture as the title made it and as it is shown |
| `LARP_COMPACT_NR_SEQ=<folder>`, `LARP_COMPACT_NR_SEQ_FRAMES` (60), `LARP_COMPACT_NR_SEQ_AT=<n>` | A sequence of consecutive frames for offline replay: §I13 |
| `LARP_COMPACT_NR_TIMING=<file>` | A CSV line a frame: the card's time for each part of the pass (§I15) |
| `LARP_COMPACT_NR_IDLE=1` | A measurement only: the engine is made and given no frame |

The engine's own variables (`NR_*`, NATIVE) are read from the same environment when the engine is created:
`NR_FP16=1`, for example, runs the FP16 path for a look.

**Log lines** (`logs\play.log.err`): "compact NR: the engine is made for the picture's size"; **"the first frame
was evaluated; the network's picture is the one shown"**, with the size, which is the line that says the network
ran; and every 600 frames "the network's time a frame on the card" (mean, minimum, maximum, mean since the start;
taken by a thread that waits on the two fences, inputs ready to output ready). Nothing is drawn in the performance
overlay.

Reports: `docs/reports/round3/host.md` (the direct path, the timing), `seqdump.md` (the capture).

## I10. The patched LarpMoreBetter: build, deploy, start

Work on a copy of the install, never the one the user plays on (CONVENTIONS §C8).

1. **Build**: `powershell -ExecutionPolicy Bypass -File host\larp-more-better\setup.ps1`. It clones the release
   (`82a3657`) into `third_party/larp-more-better`, branch `compact-nr`, applies the patches and runs
   `cargo build --release -p larp` (3 min 50 s on machine A). `make-patch.ps1` writes the patch back from that
   tree.
2. **Deploy**: `host\larp-more-better\deploy.ps1 -Install <the 0.8.1 install> -Target <copy>` makes the copy;
   `deploy.ps1 -Target <copy>` refreshes it after a build. The install is only read. The copy gets:
   - `bin\larp.exe`, the patched host; the release's program is kept as `bin\larp-0.8.1-release.exe`;
   - `compactnr\`: `compact_nr.dll`, our two-file `nvngx_dlssnr.dll` if built, `cublas64_13.dll`,
     `cublasLt64_13.dll`, `model_dwconv.fp16` with its `.qcal` and `.gcal` (985 MB), from `native\out` and
     `ngx\out`. A rebuilt engine has to be deployed again;
   - `compactnr-tools\`: the scripts of `tools\ingame\` (`run.ps1`, `bench.ps1`, `seq-go.ps1`,
     `set-intensity.ps1`, `set-enabled.ps1`, `canal-compare.ps1`, the route and input-script files);
   - starters to double-click: `Play - compact NR ON.cmd`, `Play - compact NR OFF.cmd`,
     `Play - compact NR SPLIT (left title, right network).cmd`, `Play - compact NR via NGX DLL.cmd`,
     `Capture sequence (8 s countdown).cmd`.
3. **Start**: a starter, or `compactnr-tools\run.ps1` with its switches (`-NR on|off`, `-Via direct|ngx|ngx-list`,
   `-Split`, `-Intensity`, `-NoFrameGen`, `-Seq`, `-Dump`, `-Timing`, …; its header lists them), or from the
   repository `tools\play.ps1`.

`run.ps1` starts `bin\larp.exe` directly, as the launcher does:
`run <game_dir> --execute --console <console> --config <copy>\lmb.toml --progress-file <copy>\logs\prewarm-progress.json --`,
working directory the copy's root, standard output and error into `logs\play.log` and `logs\play.log.err`, with
`LARP_CACHE_DIR`, `LARP_DATA_DIR` and `MIMALLOC_ALLOW_LARGE_OS_PAGES=1`. The launcher is not used; its signature
check (§I5) concerns only the NGX path through NVIDIA's core.

**From the repository**: `tools\play.ps1` starts the same copy through the repository's `tools\ingame\run.ps1`
with the settings file `local\lmb.toml` (not in git: it names the game's folder). `tools\play.ps1 -Init <copy>`
makes that file once from the copy's `lmb.toml` and adds a section `[compactnr]` with `copy = '<copy>'`, which the
game keeps. The F10 menu saves into that file; the copy's own `lmb.toml` is then read only by the `.cmd` starters.
The program, the engine, `data\` and `logs\` stay the copy's. `-Bench` goes through `bench.ps1` and writes its
settings to `<copy>\logs\lmb-bench.toml`; every other switch is passed on.

**The shader cache is shared with the install**: `%LOCALAPPDATA%\larp-epoch3-frontier\cache-v06`; its keys come from the
source, not from the build, so the patched program reads and adds the same entries. NVIDIA's driver cache is per
program path: the first start of a copy rebuilds pipelines for minutes (`run.ps1 -Prewarm off` skips that for a look).

**Measuring.** `bench.ps1` uses the host's own route mechanism (`apps/larp/src/bench_route.rs`,
`LARP_BENCH_ROUTE`, with `LARP_INPUT_SCRIPT` to press A through the menus) and prints average fps, 1 % low, median
and 99th percentile per zone. A run with `LARP_INPUT_SCRIPT` is a "bench" run for the host: the overlay is off and
the pipeline settings of `lmb.toml` are not applied, so `run.ps1 -Bench` names them in the environment. The
universal benchmark tool (`larp-universalbenchmark`) cannot drive this build: it runs its own `larp-bench.exe`.

**For the one-file DLL** (§D41): the patch finds its folder by `compact_nr.dll`; the one file under both names would do
without a host change. Not run; the released host with the loader (§I20) takes its place.

## I11. The patched LarpMoreBetter: what has been measured in the game

On machine A at 1920×1080 with engines of 2026-12-22 and 2026-12-23; conditions in the ledger and the dated notes.

- **The network's time in game**: 7.72 to 7.76 ms on the card, 7.96 to 8.16 ms for the pass (the engine of today: §I20).
- **What it costs the game**: where the card limits the frame rate (the island road), 36.3 fps without the pass and 27.1
  with it: 9.5 ms a frame for 8.2 ms of network. Where the processor limits it the runs do not separate the two.
- **Card memory**: the pass and its engine take about 1 GB more (6.4 to 7.4 GB of 8).
- **Frame generation** 2x through Streamline ran beside the pass on the morning of 2026-12-22, generated frames made from
  the network's picture; in later scripted runs it generated nothing, pass on or off (`presented_per_real = 1.00`), cause
  not found. §I20 has a run in which it generated.
- The network sees the title's vignette, film grain and motion blur, which are in the picture by then.

## I12. The user's first session by hand: artefacts with the network

Closed on 2026-12-22 (DECISIONS §D21, §O17); the outcome is in §I13.

## I13. Checking the in-game picture offline: capture and replay

**Capture** (patched LarpMoreBetter): `run.ps1 -Seq <folder>` (`LARP_COMPACT_NR_SEQ`; `-SeqFrames`,
`LARP_COMPACT_NR_SEQ_FRAMES`, 60; `-SeqAt <n>`, `LARP_COMPACT_NR_SEQ_AT`). A sequence starts when a file `go`
appears in the folder (`compactnr-tools\seq-go.ps1` counts down 8 s, beeps and creates it) or at the n-th frame
given to the network. It holds, for consecutive frames, the input, the output, the motion vectors, the reset flag
and the scales handed to `nr_d3d12_enqueue`; the layout is in the header of `compactnr.rs`. The game stalls while
it writes; 19.4 MB a frame at 1080p. Sequences are kept in `native/out/seq/`; the quality gate and
`ngx/run_tests.sh` use `seq-004102` (DLSS balanced, frame generation off) and `seq-003135` (the user's own play:
DLSS quality, render 1280×720, frame generation 2x).

**Replay**: `tools/replay/replay.py <seq> <out> --paths torch,fp16,fp8,fp8noqcal`, with `--motion zero`,
`--motion flip`, `--reset-every 1`. If the dumped output's grain is far above the replay's FP8 grain on the same
frames, the cause is outside the engine (host, frame generation, what is shown); if equal, it is in what the
network is given, and the `torch` path says whether it is the model.

**What the diagnosis of 2026-12-22 settled** (reports `docs/reports/round3/audit.md`, `replay.md`, `seqdump.md`;
numbers in the ledger):

- **The engine's history path is the reference's**: engine FP16 against PyTorch FP16 with history, MSE 3.2e-7 to
  5.5e-7 on synthetic sequences, 4e-7 and 5e-7 on the two captured ones; the FP8 replay equals the game's dumped
  output (4e-5 and 3.5e-5). The audit found no error in the engine's or the host's handling of history.
- **The brightening is the model's own response**, in the PyTorch reference as in the engine, on the first frame
  as on the sixtieth: +5 to +7 codes on the frame mean of the user's three pictures, +10 to +15 codes in the
  midtones. Its strength is the intensity (MODEL §M4; §I15, §I16).
- **The mosaic in water reflections is the title's**: it is in the picture the network is given and on screen with
  the network off; the network adds 13 to 19 % of fine grain there.
- Nothing offline produces a growing speckle: not history feedback over 60 frames, not wrong vectors, not FP8, not
  the calibration files (the same with `NR_QCAL=0` and without `.gcal`). FP8 has more fine grain than FP16 and
  changes a static picture 1.0 to 1.3 codes from frame to frame against 0.5; what frame generation does to that
  in motion was left open when the user stopped the diagnosis (§D21).

The user's later remarks on the picture in the Vodka fork (faces, trails behind moving things; seen without the
network too, not attributed): DECISIONS §D48.

## I14. Our NGX layer: what the DLL is given and what it does with it

Sources in `ngx/src/`; the same sources build the one-file DLL (§I19) and the two-file one. This section is what
both have in common, and the two-file build.

**The two-file build** (development): `powershell -ExecutionPolicy Bypass -File ngx\build.ps1` gives
`ngx\out\nvngx_dlssnr.dll`, which binds an engine DLL at run time: `NR_NGX_ENGINE` (a full path), else
`compact_nr.dll` beside itself. The swap is then several files: that DLL, `compact_nr.dll`, `cublas64_13.dll`,
`cublasLt64_13.dll`, and the weights with `.qcal` and `.gcal`. It is kept for comparing engines through one NGX
file and for the patched LarpMoreBetter (§D41).

**Same frame or late: queue mode and list mode.** `EvaluateFeature` is given the host's list; the engine needs a queue.

- **Queue mode**: the host hands its queue in one parameter that is not NVIDIA's, `DLSSNR.Queue`
  (`ID3D12CommandQueue*`, set as a pointer). The DLL runs lists of its own there (its copies in, the engine
  between its two fences, the result into `DLSSNR.Output`) before the call returns. The picture is the frame's
  own. Both hosts that load the DLL do this.
- **List mode**: the plain NGX protocol. What the DLL records writes into `Output` the newest picture the network
  has finished, and the network runs on a queue of the DLL's own behind the list. The picture is one frame late
  in the test host and two frames late in the game (23 of 28 frames; one late in 5), with repeated and dropped
  pictures, frames skipped with a history reset when the host is faster than the network, 12 to 16 debug-layer
  errors in the test host (11 messages in the run of §I19), and 20.6 to 23.5 ms a frame around the network beside
  the title (2026-12-22). For comparison only.
- Same frame from a list would need the kernels launched inside the list, as NVIDIA's feature DLLs do
  (`NGXCubinD3D12` in their log; NVAPI `NvAPI_D3D12_LaunchCubinShader`, marked "internal use"). Not started
  (DECISIONS §O18).

**What it reads.** `DLSSNR.Width` and `DLSSNR.Height` at creation (else `Width`, `Height`); `DLSSNR.Color`,
`DLSSNR.Output`, `DLSSNR.MVec`, `DLSSNR.MVecScaleX`, `DLSSNR.MVecScaleY`, `DLSSNR.Reset`, `DLSSNR.Enabled`,
`DLSSNR.Intensity` and `DLSSNR.Queue` at evaluate. It writes `DLSSNR.Available`, `DLSSNR.NeedsUpdatedDriver` and
`DLSSNR.FeatureInitResult` into the capability map. `Output` must allow unordered access. `DLSSNR.Depth` is not
used.

- `DLSSNR.Intensity` times `NR_NGX_INTENSITY_SCALE` (1.0) is the engine's intensity, 0 to 2: host 1.0 = ours 1.0.
  At 0 the DLL does not run the network and hands the picture back exactly.
- The model's own parameters (MODEL §M9) are floats under the prefix `CompactNR.` (`ngx/src/ngx_abi.h`):
  `CompactNR.Style`, `Tone`, `Structure`, `Skin`, `AutoMask`, `Noise`, `Blend`, `MainGain`, `FullSkip`, `Skip0`
  to `Skip4`. None given: the model as it is. The `DLSSNR.*` look parameters (style, tone, structure, skin, auto
  mask) are not read: both hosts send those with fixed values meant for another network (style 0, tone 0), which
  would change the picture unasked.
- What it writes back for the host (`CompactNR.Running`, `CompactNR.Path`, `CompactNR.HalfResolution`): §I19.

**The picture must be the presented 8-bit one**, which the network was trained on. A scene-linear picture, which
is what LarpMoreBetter's own NGX path hands (§I2, `hdr=true`), is passed through unchanged; `NR_NGX_HDR=1` turns
on a tone-mapped proxy inside the DLL (`NR_NGX_HDR_EXPOSURE`, 1.0), smoke-tested only (DECISIONS §O19).

**The layer's variables** (`NR_NGX_*`): `NR_NGX_ENGINE`, `NR_NGX_INTENSITY_SCALE`, `NR_NGX_HDR`,
`NR_NGX_HDR_EXPOSURE` above; `NR_NGX_WEIGHTS`, `NR_NGX_LOG`, `NR_NGX_PASSTHROUGH`, `NR_NGX_WATCHDOG_MS`,
`NR_NGX_REPORT` and the test switch `NR_NGX_FAULT` in §I19.

**The import table.** The Vodka fork's loader checks that the DLL imports both `GetModuleFileNameW` and
`GetModuleFileNameA` (§I17); the DLL calls both, and `test_host.exe` makes the same check.

**Checked in the test host**: with LarpMoreBetter's parameter names and types, `DLSSNR.Output` is bit-identical to
the engine driven directly, 60 of 60 frames of `seq-004102`, in both modes; `test_host.exe --model` sends preset E
through `CompactNR.*`: 20 of 20 frames identical to the engine told directly, both modes. Tests:
`sh ngx/run_tests.sh 60 "" "" two` (§I19 has the groups).

**No NGX core has loaded the DLL** (§I5). Reports: `docs/reports/round3/ngx-analysis.md`, `ngx.md`.

## I15. The patched LarpMoreBetter: the time around the network; the intensity

Report: `docs/reports/round3/host.md`. Measured 2026-12-22 on the island road at 1080p, with the engine of before
round 3.

- **The pass on the card, by parts** (timestamp queries and CUDA events, `LARP_COMPACT_NR_TIMING=<file>`): input
  list 0.085 ms, engine 8.0 ms, the two hand-overs between the Direct3D queue and CUDA 0.42 to 0.46 ms, output
  list 0.09 ms, motion-vector copy 0.018 ms: 8.57 to 8.59 ms on the legacy path.
- **The direct path** (the default, §I9; `LARP_COMPACT_NR_PATH=legacy` for the other): 8.50 ms, the same picture byte
  for byte. The two copies it saves were worth 0.06 to 0.07 ms.
- **The hand-over (about 0.45 ms) is the driver's**; it grows to 0.5 to 0.6 ms under processor load. About 0.9 ms of
  the 9.5 ms a frame lost in game (§I11) is unexplained.
- **Intensity** on the direct route: `LARP_COMPACT_NR_INTENSITY=<0..2>` at start (`run.ps1 -Intensity`); while the
  game runs, the F10 row (§I16) or the file `compactnr\intensity.txt`, read four times a second
  (`LARP_COMPACT_NR_INTENSITY_FILE`; written by `compactnr-tools\set-intensity.ps1 0.5|off`); the last writer
  wins. `nr_d3d12_set_intensity` is sticky; a NaN takes the setting away. It needs an engine that knows
  `NR_INTENSITY`. At 0 the direct route still blends the history (MODEL §M4), so 3.7 to 3.8 % of the pixels differ
  from the input; the NGX route at 0 skips the network (§I14). The two routes differ at 0 and only there.

## I16. The patched LarpMoreBetter: the NGX route; the two F10 rows

Report: `docs/reports/round3/ngxroute.md`, `toggle.md`. Decision: DECISIONS §D22 and its addition.

- **What it does.** With `LARP_COMPACT_NR_ROUTE=ngx` (`run.ps1 -Via ngx`, `Play - compact NR via NGX DLL.cmd`) the
  host loads `nvngx_dlssnr.dll` from `LARP_COMPACT_NR_DIR` with `LoadLibraryExW` and makes the five calls of §I4
  (`CreateFeature` with feature 18) with a parameter map of its own in NGX's virtual-table layout. It runs at the
  present, with the presented 8-bit picture as `DLSSNR.Color`, the title's vectors (same scale, sign and reset as
  §I9), a texture of the host's as `DLSSNR.Output`, and the host's queue as `DLSSNR.Queue`: queue mode. No NGX
  core, no signature or hash check, no registry. `LARP_COMPACT_NR_WEIGHTS` is handed on as `NR_NGX_WEIGHTS`. The
  DLL's log is `logs\compact_nr_ngx.log`. The direct route stays the default.
- `ReleaseFeature` is called when the size changes or the pass is given up, `Shutdown1` when it is given up;
  nothing of the pass is taken down at the program's end on either route. Neither call has been exercised in
  game. The direct route's watchdog does not exist here; the DLL's own does (§I19).
- **`-Via ngx-list`** (`LARP_COMPACT_NR_ROUTE=ngx-list`): list mode, two frames late in game (§I14).
- **The direct route's picture**, bit for bit (30 frames replayed offline, 2026-12-22), for 0.11 to 0.14 ms a frame more.
- **Intensity** goes as `DLSSNR.Intensity` (+6.65 codes at 1.0, +3.19 at 0.5).
- **F10, Graphics tab, row "Compact NR" (Off / On)**: Off returns before anything is recorded (no engine frame,
  no copy; the engine and its card memory stay); On resumes on the next present with the history reset; both
  routes. Starts On, session only, locked without `LARP_COMPACT_NR=1`. The same switch from outside:
  `larp_gpu::compactnr::set_enabled`, and the file `compactnr\enabled.txt` (`LARP_COMPACT_NR_ENABLED_FILE`;
  `compactnr-tools\set-enabled.ps1 on|off`; removed at every start).
- **F10, Graphics tab, row "Compact NR intensity"**: 0.00 to 2.00 by 0.05; each step calls
  `larp_gpu::compactnr::set_intensity`, effective on the next frame on both routes; not saved to `lmb.toml`; with
  the pass off the row is shown locked.
- Both rows were operated by hand by the user on 2026-12-23. The rows of the model's parameters: §I18. The DLL in the
  copy's `compactnr\` is the two-file one (§I14).

## I17. The author's Vodka fork

The fork (Vodka 0.8.1 with the `dropin` backend, package `nr-dropin-HOST`) loads `run\nr-dropin\nvngx_dlssnr.dll`
itself and gives it an 8-bit picture and its queue (`DLSSNR.Queue`): queue mode, same frame. **No change to the
host is needed.** A stock Vodka 0.8.1 accepts one fixed file only and does not take ours.

**How the host accepts the file.**

- By hash: a DLL whose SHA-256 is in `NR_FORK_EXTRA_SHA256`. The package's launcher (`launch.ps1`, `play.bat`)
  takes the DLL from `<package>\build_local\bin\` when `use_build.txt` says `local`, copies it into
  `run\nr-dropin\` and puts its hash into that variable at every start. So a replaced DLL goes into
  `build_local\bin\` and the game is started through the launcher.
- By its import table: the loader (`caller.rs`, `Imports::install`) wants both `GetModuleFileNameW` and
  `GetModuleFileNameA` there. A DLL without them is refused: "DLSS neural rendering: off for the rest of the run:
  Cannot verify openNR caller imports" in the host's log.

**Install.**

1. The DLL into `<package>\build_local\bin\nvngx_dlssnr.dll`: the one file, `ngx\out\onefile\nvngx_dlssnr.dll`,
   or for the two-file build `ngx\out\nvngx_dlssnr.dll`.
2. Into `<package>\run\nr-dropin\`, where the host loads it: `model_dwconv.fp16` with its `.qcal` and `.gcal`,
   from `native\out`. For the two-file build also `compact_nr.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`; for
   the one file no `compact_nr.dll` is needed, and it is not loaded if it is there.
3. `launch.ps1 -Use local` once; `play.bat` keeps the choice. `launch.ps1 -Use prebuilt` goes back to the
   package's own DLL.

On the development machine a local script, not in git, does steps 1 and 2 and starts the game:
`local/vodka_merge.ps1 -Build two|one|back` (`one` moves `compact_nr.dll` aside; `back` restores what was there
before, kept in `build_local\before-merge\`). `local/vodka.ps1 -Engine new|pruned|before` is the older script
that swaps `compact_nr.dll` for the two-file build; the one file does not load that DLL. Changing only the engine
of a two-file install needs only `compact_nr.dll` replaced in `run\nr-dropin\`.

**What reaches the DLL.** The launcher clears every `NR_*` variable, so no engine or layer switch can be set
there: not the FP16 path, half resolution, the chain, `NR_PTX` or any `NR_NGX_*`. Its `[model]` options do not
reach our DLL. The F10 intensity does (`DLSSNR.Intensity`), and the F10 rows of §I18 (`CompactNR.*`). An engine
that takes another weights file must find it beside the weights (`model_dwconv.fp16.narrow` for the 16-channel
network of DECISIONS §O20, which the merged engine does not read: §D46).

**Logs, and the proof that the network ran.**

- `run\nr-dropin\compact_nr.log`, the engine's: the `path:` line, then the frames and their time on the card.
  **Frames counted there are the proof.** "verified nr-dropin DLL hash" in the host's log alone does not say so.
- The layer's log `compact_nr_ngx.log` (in the sessions so far read from `%TEMP%`; the rule is in §I19): with the
  one file it says "engine inside this DLL".

**What ran in the game** (the user's sessions, machine A, 1920×1080, FP8 path, with history; ledger):

| Date | Build | Frames | On the card |
|---|---|---|---|
| 2026-12-23 | Two files, engine of before round 4 | two stretches of about 5000 | 8.3 to 8.7 ms |
| 2026-12-25 | Two files, the merge (`e8647a2`) | 16000 | 6.02 to 6.06 ms (means per thousand frames) |
| 2026-12-25 | One file, the merge, no `compact_nr.dll` in the folder | 5000 | 6.03 to 6.09 ms (means per thousand frames) |

On 2026-12-25 the vectors were 1280×720, the F10 presets and rows were operated (about 60 parameter changes in
the engine's log of the first session), and the card was full with the game: 0, 54, 221 and 550 MiB free after the
four creations of the evening. **Both sessions ended without `ReleaseFeature`, `Shutdown1` or "engine closed"**:
the host ended the title on a timeout ("title: ending (did not finish suspending in time)"), so the release path
is still not exercised in a game. Detail: `docs/measurements/2026-12-25.md`, last section. The user's judgement of
the picture: DECISIONS §D48.

**Not run in the game there**: the 16-channel network and the engine of round 4 on its own (each passed
`test_host.exe` through the installed NGX DLL on 2026-12-24: queue mode, `seq-003135`, 20 of 20 frames identical
to the engine driven directly); anything but the FP8 path.

## I18. The model's parameters in the F10 menu, in both hosts

Every parameter of MODEL §M9 has a row in F10, Graphics, in the patched LarpMoreBetter and in the Vodka fork: a
slider where it is continuous, a switch for "NR auto mask" and "NR face", and "NR preset" (A to H, or Custom),
which sets them all with the intensity. A change acts on the next frame. "NR face" off is `skin = -1`; on, "NR
face strength" is `skin`. Moving a row after a preset makes the preset row read Custom.

- **LarpMoreBetter**: `crates/larp-gpu/src/compactnr/params.rs`, rows below "Compact NR intensity" (§I16). This
  run only: nothing is saved. Each change is a line "compact NR: parameters" in the host's log. Both routes; the
  direct route needs an engine with `nr_d3d12_set_params`.
- **Vodka fork**: group "Neural Rendering model", shown while Neural Rendering is on. **Saved** in
  `run\data\<title>\settings.ini`. Rows of a switched-off parent are hidden. The intensity slider has steps of
  0.05. The change is in the package's `fork-source`, which is not under git; a patch is kept in `local/vodka/`
  (not tracked: it quotes the author's fork). Build: `build_host.ps1` of the package, then `vodka.exe` into
  `build_local\bin\`.
- **Our NGX DLL** takes them as the `CompactNR.*` floats of §I14.
- With the prebuilt DLL of the package, or an engine from before the parameters existed, the rows do nothing.
- **State**: both hosts built; their menu tests pass (every row's text is the number the engine gets; presets;
  what is saved comes back). In the Vodka fork the rows and presets were operated by the user in the game on
  2026-12-25, with both builds of the merge (§I17). LarpMoreBetter ran a scripted route in the game with them
  (§I11); no row has been operated by hand in the game there. To go back: `compactnr-old\before-params\` in the
  copy, `build_local\before-params\` in the Vodka package.

The loader's panel (§I20) has neither the presets nor the internal rows (DECISIONS §D55).

## I19. The product: the engine and the NGX layer in one `nvngx_dlssnr.dll`

DECISIONS §D37, §D41 to §D45. Reports: `docs/reports/merge/t4.md` (the tests one by one), `integ.md`, `pack.md`,
`integ2.md`.

**Build.** `powershell -ExecutionPolicy Bypass -File ngx\build.ps1 -OneFile` with `CUDA_PATH` set (`-Relink`
after a change in `ngx\src` only). Output `ngx\out\onefile\nvngx_dlssnr.dll`: four images, 41.8 MB on
2026-12-24. The layer is compiled with cl (`/DNR_ONE_FILE /EHa`) and linked into the engine's DLL by
`compile.cmd` (`build.ps1 -NoCublas -Objects ... -Link ...`, NATIVE §N17). `-OneFile -Sm75Only` builds
`ngx\out\onefile_sm75\nvngx_dlssnr.dll`, the one file for an RTX 20 alone; it is bit-identical to
`compact_nr_sm75.dll` in the test host on machine A and has never run on a Turing card.

**With the model inside.** `ngx\build.ps1 -OneFile -Weights <file> [-Relink]` links that weight file and, when they lie
beside it, its `.qcal` and `.gcal` into the DLL as resources: `ngx\out\onefile_model\nvngx_dlssnr.dll`, 163 MB with the
one weight file of NATIVE §N11. The engine reads them when there is no file at the weights' path, so a
`model_dwconv.fp16` beside the DLL, or `NR_NGX_WEIGHTS`, still wins, with its own calibration files. The layer's log
then says "the model inside this DLL is used". Tested alone in an empty folder on both routes, under the name
`compact_nr.dll`, on the FP8 and the FP16 path, and with weight files beside it: every frame identical to the engine
on those weights (`sh ngx/run_tests.sh 60 <engine beside the merged weights> "" model`). It is the file of the
releases. Not run in a game.

**What it is.** It imports `d3d12.dll` and `KERNEL32.dll` only: static CUDA runtime, no cuBLAS (so `NR_GENERIC=1`,
`NR_G16=0`, `NR_MID16=0` and attention-model weights end as a pass-through feature). Its exports are the 55 NGX
names at ordinals 1 to 55 (§I4), then the engine's own (`nr_*`, `nr_d3d12_*`): 27 since merge swarm 2, which added
`nr_d3d12_path` and `nr_plan_build`; 25, and 80 exports in all, before. nr-dropin's embedded kernels and their two
notices are inside.

**Install.** The DLL where the host loads it; beside it `model_dwconv.fp16` with its `.qcal` and `.gcal`, unless the
model is inside.
Per host: §I17 (Vodka fork), §I10 (patched LarpMoreBetter, not run).

**Where it looks, and its switches.**

| Variable or file | Meaning |
|---|---|
| `NR_NGX_WEIGHTS` | The weight file; else `model_dwconv.fp16` beside the DLL (`.qcal` and `.gcal` beside the weights) |
| `NR_NGX_LOG` | The layer's log file (`0`: none); else `compact_nr_ngx.log` in the folder the host gives at init, else beside the DLL, else `%TEMP%` |
| `compact_nr.log` beside the DLL | The engine's log: the `path:` line, the frames, their time |
| `NR_NGX_ENGINE` | An engine DLL to bind instead of the one inside (to compare engines through one NGX file) |
| `NR_NGX_PASSTHROUGH=0` | The refusals of before, instead of pass-through (below the next table) |
| `NR_NGX_WATCHDOG_MS` | How long the DLL waits for the engine's output fence (10000; `0`: no watchdog) |
| `NR_NGX_REPORT=0` | Nothing is written back into the host's parameter map |
| `NR_NGX_FAULT=<kind>[@n]` | Tests only: makes the n-th use of a place fail (`create-error`, `create-av`, `create-throw`, `frame-error`, `frame-av`, `frame-throw`, `evaluate-av`, `release-av`, `stall`) |
| `NR_RESOLUTION=half`, `NR_FALLBACK=1\|2`, `NR_PADDING=small`, `NR_PTX`, `NR_PLAN` | The engine's options (NATIVE §N17), read at the engine's creation: a host sets them in the process's environment before it loads the DLL |
| `compact_nr.plan` beside the DLL | Read by the engine without any switch (NATIVE §N17) |

In the one file `NR_FALLBACK=1` is the default (§D43, set in its `DllMain`; `0` turns the chain off); every other
option is off, half resolution hidden (§D44).

**The boundary: what the host gets when the network cannot run** (the same in the two-file DLL):

| Situation | What the DLL does |
|---|---|
| Weights or engine not found; engine creation fails | `DLSSNR.Available` 0; `CreateFeature` → 1 with a feature that copies Color to Output; the reason in the log |
| A frame the network cannot run | That frame and every later one: Output = Color, result 1; no retry until the feature is released |
| A scene-linear picture without `NR_NGX_HDR=1` (§I14) | Passed through |
| The engine never signals its output fence (queue mode) | After `NR_NGX_WATCHDOG_MS` (10 s) the fence is signalled from the DLL; one frame may show a stale picture; then pass-through |
| An exception or access violation inside an export | An error code, nothing reaches the host; from evaluate the frame is passed through if that can still be done |
| No Color or Output, a format the passes cannot address | An error code |

`NR_NGX_PASSTHROUGH=0` gives the answers of before the guard: `CreateFeature` → `0xBAD0000B` when the engine cannot
be made; a frame that fails makes that evaluate and every later one → `0xBAD00000`, Output not written; a
scene-linear picture is refused.

Pass-through stays the behaviour (§D42). The one retry after a failed frame decided there is not built.

**What a host can read back.** Behind `CreateFeature` and every `EvaluateFeature` the DLL writes into the host's
parameter map (`NR_NGX_REPORT=0`: nothing):

| Parameter | Value |
|---|---|
| `CompactNR.Running` | 1: frames go through the network; 0: Output is the Color it was given |
| `CompactNR.Path` | 1 FP8, 2 FP16, 0 nothing, -1 an engine DLL of before 2026-12-25, which does not say |
| `CompactNR.HalfResolution` | 1: the network runs at half resolution |

The layer reads the engine's path (`nr_d3d12_path`, bit 32 of `nr_d3d12_features()`) behind the engine's creation
and behind every frame. When the engine's own chain (`NR_FALLBACK`) ends in a copy, the layer says "not running"
and passes the pictures through itself (the same frame, also in list mode). **No host reads it yet.** Detail:
`docs/reports/merge/pack.md` §1.

**Tests.** `sh ngx/run_tests.sh [frames] [reference engine dll] [sequence folder] [what]` runs `ngx\out\test_host.exe`
on a captured sequence (default `native/out/seq/seq-004102`) against the reference engine driven directly
(default `native/out/compact_nr.dll`). It takes the GPU lock itself: do not wrap it.

Groups (`what`; the script's header has the detail): `two`, the two-file DLL in list and queue mode, both under
the Direct3D 12 debug layer, list mode unpaced, the scene-linear smoke run; `one`, the same runs on the one file
with the model parameters, then the groups that follow (the default when that DLL is there); `alone`, the one
file alone in a folder with the weights, on both routes (NGX and its own `nr_d3d12_*`), `PATH` = the Windows
folders; `missing`, the same without the weights; `faults` and `faults_short`, the `NR_NGX_FAULT` runs and every
export with wild arguments; `path`, what the DLL reports (`CompactNR.*`) for FP8, FP16, half resolution and every
rung of the chain; `one75`, the SM75-only one file against `compact_nr_sm75.dll`; `final`, `one` with
`faults_short` in place of `faults`, for a second build of sources whose whole fault group has passed; `all`.

Passed on machine A with the four-image build (`sh ngx/run_tests.sh 60 "" "" final`): list and queue mode 60 of
60 frames identical to the engine driven directly; alone in a folder; its own `nr_d3d12_*`; under the name
`compact_nr.dll`; without weights; five fault runs (track `t4` ran fifteen on its development build); the full
quality gate through its `nr_*` exports: PASS, all identical. The list-mode run under the debug layer reports 11
messages of the list-mode kind, as the two-file DLL does (§I14).

**In a game.** The Vodka fork, 2026-12-25: 5000 frames, 6.03 to 6.09 ms on the card, the layer's log says "engine
inside this DLL" (§I17). Not in LarpMoreBetter.

**Limits.** The faults are raised by the test switch, not real ones. A hang inside the engine on the host's
thread, a crash on a thread of the CUDA runtime and heap corruption are not caught. After a structured exception
from inside the engine the engine is leaked, not released. The engine's own exports (`nr_*`) behave as in
`compact_nr.dll`. The release path has not run in a game (§I17). List mode is late (§I14), which matters for any host that gives a list and no queue
(DECISIONS §O18).

## I20. The loader: the network in a host without a change to it

DECISIONS §D50, §D52. Sources in `loader/`; `loader\build.ps1` builds, `loader\package.ps1 -Version <v>` makes the
testers' zip with the notice `loader/package/README.txt`.
**A DLL to publish is built from a neutral path** (`subst`; `TEMP` on it, not in the repository): the GPU images hold the
sources' paths, compressed. Check with `cuobjdump -xelf all`, `-xptx all`.

**Install** (LarpMoreBetter 0.8.1 as released): `dlss5-loader.dll` and `compact-nr.dll` (the one file with the
model, §I19, under its own name; `nvngx_dlssnr.dll` is taken too) into `<LarpMoreBetter>\mods`, whose DLLs that host loads. No signature is checked or bypassed, no
registry value and no file of the host is touched.

**What it takes from the running program** (`host.cpp`; `hook.cpp` has the three ways, MinHook in `vendor/minhook`):

| What | From |
|---|---|
| Motion vectors, scale, reset, render size | `NVSDK_NGX_D3D12_EvaluateFeature` of the NGX core, feature 1 or 13; a copy is recorded into the host's own list. DLSS has to be on |
| The finished picture | The host's list that takes the window's surface from `PRESENT` and copies the picture into it, or draws it (the view made right before names the texture; a 16:10 window does that) |
| The queue and the moment | `ExecuteCommandLists` with that list: the lists before it go first, then ours (picture in, engine between its fences, picture out in place), then the host's, which lays the interface over it. Same frame |

**What the released host taught**, each with a comment in the code: mods come after the device and the NGX look-ups;
a list's function table belongs to the device, a list being recorded uses others than a closed one, and draws go
straight to the driver; lists are recorded on several threads, so a texture's state is followed in the order of
submission; Streamline copies the whole window and its generated frames the same way, so only calls that come from the
host's own code count.

**Stands aside**: a frame without new vectors (menus, loading, another upscaler than DLSS), a picture that is not 8-bit
(HDR output), a texture whose state is not known, a full card (the panel says so; another engine is made when
1.25 GB is free). Switched off for 5 s, the engine gives its memory back. A failure is final for the run, as is an engine that does not answer within 3 s.

**Panel** (`panel.cpp`): F2, which the released host leaves free (it uses F5 to F11 and Ctrl+F12), or `key` in
`mods\dlss5-loader.ini`. The switch, a split view, the intensity, style, local tone, structure and skin structure (§D55), by the
arrow keys, which the host does not see meanwhile. The same values in that file, read again whenever it is saved.
Default intensity 1.25 (§D47).

**Diagnostics** (`diag.cpp`), a folder a session under `mods\dlss5-loader\reports`: `session.txt` (hashes of host and
engine, card, driver, path, every event), `frames.csv` (every 5 s: frame times, the network's time, resets, card memory;
every 10 s what the network does to the picture: brightness, change, grain, flicker), marks (the picture before and
after), sequences of 4 frames in the layout of §I13, and one zip of it all, the user's and the machine's names taken
out of the logs. Nothing is sent. From a script: files `do-mark`, `do-record`, `do-report`,
`do-record-long` (60 frames, not in the zip) in `mods\dlss5-loader`.

**Tests**: `loader\out\mini_host.exe <loader> <frames> <planes> <sequence> <engine>` presents as that host does and
compares each picture with the engine alone; `MINI_DRAW`, `MINI_PANEL`, `NR_TEST_DEBUG_LAYER`: its header. It runs on the `D3D12Core.dll` in `loader\out\D3D12`, if any. `dlss5-probe.dll` is the same watching without the network: the first thing to put into an unknown host.

With `LARP_COMPACT_NR=1` (the patched host) the loader does nothing. **Another host**: only the way in (`mods`) and the two ways of showing a picture are LarpMoreBetter's.

**In the game** (released 0.8.1, its own `larp.exe` by hash, machine A, 1080p, scripted road; ledger): 5.9 to 6.6 ms a
frame on the card, the picture replaced in the same frame, the interface untouched, the history kept from frame to frame,
with DLSS Frame Generation 2x asked for as without. By hand, by the user: about 6.1 ms with DLSS balanced. A change
of the DLSS mode during play needs a restart (docs/TODO.md). Not yet: HDR, a change of resolution, another card.
