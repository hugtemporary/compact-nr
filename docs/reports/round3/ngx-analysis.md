# The drop-in NGX route: analysis (round 3, track `ngx`, 2026-12-22)

Every statement is tagged: **[read]** read in a file on this machine or in a public source named beside it,
**[measured]** observed in a run of this round, **[inferred]** concluded without direct evidence, **[unknown]**.
Paths without a root are under `<repo>`.

## 0. What was found on this machine

| Where | What | Use |
|---|---|---|
| `..\nvngx_dlssnr.dll` | 310.8.0, 165 MB, NVIDIA signature present but `HashMismatch` (modified) | export and import tables only |
| `..\DLSS5-NeuralRendering\nvngx_dlssnr.dll` | 310.9.16 community FP16 build, 276 MB, `NotSigned` | export and import tables only |
| `..\DLSS5-NeuralRendering\reference\DLSS5ForUE5_nvngx\` | source of an Unreal plugin that drives the feature through NGX: `DLSS5NRNGXABI.h` (parameter interface, feature number 18, result codes), `DLSS5NRRuntime.cpp` | a second host's view of the interface |
| `dlss-nr-dropin.zip` | an earlier drop-in project of the model's author (2026-12-19 to 22): `docs/SPEC.md` (interface specification from Vodka 0.8.1's source and a 200-evaluation host-side trace on an RTX 5070, driver 617.42), `dll/tests/conformance_stub/` (a stub `nvngx_dlssnr.dll` and its test host), reports. Also holds a 266 MB `tools/logging_proxy/nvngx_dlssnr.dll`, not opened | the trace is the only run-time evidence of the protocol there is; read from the archive into the scratch folder, nothing copied into the repository |
| `message.txt`, `message_2.txt` | status notes of that project (it reached 13.5 ms at 1080p in FP16 with a Vulkan engine, in a fork of Vodka) | context |
| `third_party/larp-more-better` (`82a3657`, v0.8.1) | `crates/larp-gpu/src/nr.rs`, `dlss.rs` (NGX core loading, parameter-map layout), `launcher/apps/larp-launcher/src/nvidia.rs` | the first target host |
| `third_party/open-dlss` | the reference engine: a Vulkan program driven by its own `dlss5vk.exe`; it implements no NGX export | nothing for the interface; its launch method matters in part 2 |
| `..\larp`, `..\open-dlss`, `..\vulkan-base`, `..\data`, `..\archive`, `..\DLSS_NETWORK_TRAINING` | an older larp checkout, a second OpenDLSS checkout, a model directory in OpenDLSS's layout, captures, a plan, training scripts | not needed here |
| NGX SDK headers | **none on this machine** (searched `DLSS_WORK` and the checkouts for `nvsdk_ngx*`) | the public ones were read from `github.com/NVIDIA/DLSS/include/` into the scratch folder, not copied: they are under NVIDIA's proprietary licence |

## 1. The interface

### 1.1 Who calls a feature DLL

An NGX feature DLL ("snippet") is called by the NGX core (`_nvngx.dll`, in the driver store), not by the
application. The application calls the core's `NVSDK_NGX_D3D12_Init_ProjectID`, `GetCapabilityParameters`,
`AllocateParameters`, `CreateFeature`, `EvaluateFeature`, `ReleaseFeature`; the core finds the DLL in the model
folders it was given and forwards. **[read]** `dlss.rs` 1575-1660, `nr.rs`.

One host family also calls the feature DLL itself: Vodka 0.8.1 has an "openNR" path that loads
`dlss-nr-compat\nvngx_dlssnr.dll` with `LoadLibraryExW` and calls five of its exports directly, after pinning the
file to one SHA-256 (the community build's). **[read]** SPEC §2, §3 of the earlier project. LarpMoreBetter 0.8.1 has
no such path: `nr.rs` only goes through the core. **[read]**

### 1.2 Exports

Both existing DLLs export the same 55 names with the same ordinals (1 to 55, alphabetical); ours does too
(`out/exports_ours.txt` is identical to `out/exports_310_8_0.txt` and `out/exports_310_9_16.txt`). **[measured]**
`dumpbin /exports`.

They import only `KERNEL32`, `USER32`, `ADVAPI32`, `VERSION`: no `d3d12.dll`, no CUDA runtime, no `nvapi64.dll` in
the import table, so everything else is loaded at run time. **[measured]** `dumpbin /imports`.

**The version resource is part of the interface.** The core reads a feature DLL's metadata from its
`VERSIONINFO` (`NGXLoadMetaDataViaGetFileVersionInfo` in its log) when it cannot get it by loading the file. Every
feature DLL on this machine carries, in the string block `040904E4`, four strings beside the usual ones:
`NGXMinimumDriverVersion` (`615.00` in both neural-rendering DLLs, `537.02` in the driver's ray-reconstruction
DLL, `520.00` in its frame-generation DLL), `NGXAppId` (`241534723` = `0xE658703`, the generic id; the 310.8.0 file
has the placeholder `APP_ID_HASH`), `NGXGpuArchitecture` (the name of an enumerator: `NVSDK_NGX_GPU_Arch_Blackwell2`
in **both** neural-rendering DLLs, the community FP16 build included; `_Ada` for frame generation, `_Turing` for ray
reconstruction) and `NGXApiVersion` (`0x0000013`). **[measured]** strings of the version resources. Ours carried
them in one probe run (driver `580.00`, the generic id, `NVSDK_NGX_GPU_Arch_Turing`, `0x0000013`, version
`1,0,0,0`): the core validated the metadata and then **started NVIDIA's updater for the feature** (REPORT.md,
"The real core"). They have been removed from `src/version.rc`; putting them back is the user's decision. The four getters
`GetAPIVersion`, `GetApplicationId`, `GetGPUArchitecture`, `GetDriverVersionEx` are presumably the same metadata
by call. **[inferred]**

In the 310.8.0 DLL the five plain `Init` exports (`CUDA_Init`, `CUDA_Init_Ext`, `D3D11_Init`, `D3D12_Init`,
`VULKAN_Init`) share one address: one stub that cannot use its arguments, since the five take different ones.
So the core must initialise through `D3D12_Init_Ext`, `VULKAN_Init_Ext`/`_Ext2`, `CUDA_Init_Ext1`.
**[measured]** the addresses; **[inferred]** the conclusion.

### 1.3 Signatures

The public header declares the feature-DLL side of most functions under `NGX_SNIPPET_BUILD` ("the function
signature in-use should be that of between NGX Core and the Snippet"). **[read]** `nvsdk_ngx.h` lines 99 to 178,
543 to 554; `nvsdk_ngx_vk.h` 170 to 186, 535 to 541, 692 to 704. All are `__cdecl`, return `NVSDK_NGX_Result`.

| Export (per API: D3D12 shown) | Signature | Source |
|---|---|---|
| `D3D12_Init` | `(u64 app, const wchar_t* data_path, ID3D12Device*, Version)` | header, snippet build |
| `D3D12_Init_Ext` | the same plus `const NVSDK_NGX_Parameter*` | header; Vodka's direct caller uses exactly this, with `app = 0x24480451`, `Version = 0x15`, data path the temp folder (SPEC §6.1) |
| `D3D12_Shutdown`, `D3D12_Shutdown1` | `(void)`, `(ID3D12Device*)` | header |
| `D3D12_GetScratchBufferSize` | `(Feature, const Parameter*, size_t* bytes)` | header |
| `D3D12_GetFeatureRequirements` | `(IDXGIAdapter*, const FeatureDiscoveryInfo*, FeatureRequirement* out)` | header |
| `D3D12_CreateFeature` | `(ID3D12GraphicsCommandList*, Feature, const Parameter*, Handle** out)` | header, snippet build (the application side has a non-const map) |
| `D3D12_EvaluateFeature` | `(ID3D12GraphicsCommandList*, const Handle*, const Parameter*, ProgressCallback)` | header |
| `D3D12_ReleaseFeature` | `(Handle*)` | header |
| `D3D12_PopulateParameters_Impl` | `(Parameter*)`: fills the capability map | **[inferred]**: not in the header; the name, and that the capability values hosts read must come from somewhere |
| `VULKAN_Init`, `_Init_Ext`, `_Init_Ext2` | `(app, path, VkInstance, VkPhysicalDevice, VkDevice, Version)`, `+ const Parameter*`, `(…, VkDevice, GIPA, GDPA, Version, const Parameter*)` | header |
| `VULKAN_CreateFeature`, `_CreateFeature1` | `(VkCommandBuffer, Feature, const Parameter*, Handle**)`, `(VkDevice, VkCommandBuffer, …)` | header |
| `VULKAN_GetFeature{Instance,Device}ExtensionRequirements`, `_GetFeatureRequirements` | as the header gives them | header |
| `CUDA_Init`, `_Init_Ext`, `_Init_Ext1` | `(app, path, Version)`, `+ const Parameter*`, `(app, path, CUDADevice*, Version, const Parameter*)` | header |
| `CUDA_Init1` | `(app, path, CUDADevice*, Version)` | **[inferred]**: the header gives `Init1` to the application side only (with a `FeatureCommonInfo`), yet the DLL exports it |
| `CUDA_CreateFeature`, `_CreateFeature1`, `_EvaluateFeature`, `_ReleaseFeature`, `_GetScratchBufferSize`, `_GetFeatureRequirements`, `_Shutdown`, `_Shutdown1` | `(Feature, const Parameter*, Handle**)`, `(CUDADevice*, …)`, `(const Handle*, const Parameter*, callback)`, … `(int cuda_device, …)` | header |
| `D3D11_*` | as D3D12 with `ID3D11Device*` / `ID3D11DeviceContext*` | header |
| `NVSDK_NGX_GetAPIVersion`, `GetApplicationId`, `GetGPUArchitecture`, `GetSnippetVersion`, `GetDriverVersionEx`, `SetOverrideStatusCallback`, `SetRuntimeParamsCallback`, `SetTelemetryEvaluateCallback` | not public. Ours: the four getters take nothing and return a number (0x13 as the other feature DLLs declare, the application id of init, 0, 0x00010000); `GetDriverVersionEx` reads and writes nothing and returns "not implemented"; the three setters take one pointer, keep nothing, return success | **[inferred]**, and **[unknown]** whether the core calls them at all (SPEC §11.2 item 1 lists this as never traced) |

Structures. `NVSDK_NGX_Parameter`: a C++ object, virtual table first: eight `Set` overloads (u64, float, double,
unsigned, int, `ID3D11Resource*`, `ID3D12Resource*`, `void*`), eight `Get`, `Reset`. **[read]** `nvsdk_ngx_params.h`;
the UE5 plugin declares the same. MSVC lays the overloads of one name out in reverse, so the table is: set pointer 0,
D3D12 1, D3D11 2, int 3, unsigned 4, double 5, float 6, u64 7; get 8 to 15 in the same order; `Reset` 16. LarpMoreBetter
probes for this at start and reports "parameter maps with overloads in reverse order" on this machine
(`logs\play.log` line 74), and the earlier trace found the same on driver 617.42. **[read]** Our DLL is built with
MSVC and declares the class in the public order, which yields that table; the test host's own map
(`src/param_map.h`) is read through it. **[measured]**

`NVSDK_NGX_Handle`: opaque in the current header; `{ unsigned int Id; }` in the UE5 plugin. Ours is a pointer to
our feature whose first member is that `Id`. `NVSDK_NGX_FeatureRequirement`: `{ FeatureSupported (0 = supported; bits
1, 2, 4, 8, 16), MinHWArchitecture, char MinOSVersion[255] }`. Results: success `0x1`; failures `0xBAD00000 | n`
(1 not supported, 4 feature not found, 5 invalid parameter, 7 not initialised, 8 unsupported input format, 9 RW flag
missing, 10 missing input, 11 unable to initialise, 12 out of date, 13 out of GPU memory, 18 not implemented);
success test `(r & 0xFFF00000) != 0xBAD00000`. **[read]** `nvsdk_ngx_defs.h`.

### 1.4 Which API variant, which thread, which order

- **Direct3D 12** is what every host here uses: LarpMoreBetter, Vodka, the UE5 plugin. **[read]** No host on this
  machine uses the Vulkan, Direct3D 11 or CUDA exports.
- The CUDA exports exist because NGX has a CUDA front end for programs that are CUDA programs themselves (the
  header's `NVSDK_NGX_CUDADevice { cudaContext, cudaStream }`). They say nothing about how the feature runs under
  Direct3D 12. **[read]** header; **[inferred]**
- **Order, core path (LarpMoreBetter)**: at start `Init_ProjectID` (project GUID, engine "custom", version "1.0",
  data path = temp folder, device, a path list: the DLSS model folders then the folder `find_dll_dir` found
  `nvngx_dlssnr.dll` in, API 0x15), a probe of the map layout, `GetCapabilityParameters`. At the first DLSS dispatch
  with neural rendering on: `GetCapabilityParameters` again and three `Get(int)`, then per candidate feature number
  (18, 14, 16, 17): `AllocateParameters`, eight `Set`, `CreateFeature(list, n, params, &handle)` on **the host's open
  command list**. Every frame: about forty `Set`, then `EvaluateFeature(list, handle, params, NULL)` on the open
  list of the upscaler dispatch. On a size change: a new feature; the old one is released
  (`ReleaseFeature`, `DestroyParameters`) once the lists that used it have run. All calls under one host lock;
  the thread is the one recording the title's frame. **[read]** `nr.rs` `make`, `record`, `Feature::drop`.
- **What the core calls in the DLL**, in which order: mostly **[unknown]**; our DLL logs the first call of every
  export, but this driver's core never loaded it (3.4). What the core's own log shows for a DLL it does load
  (ray reconstruction from the driver's built-ins, in the probe run): before loading it reads the file's
  **version resource** (`NGXLoadMetaDataViaGetFileVersionInfo`; a DLL without one is refused for that alone), then
  "Setting telemetry callback" and "Setting override status callback", i.e. `NVSDK_NGX_SetTelemetryEvaluateCallback`
  and `NVSDK_NGX_SetOverrideStatusCallback`, then the feature's own init. **[measured]** `out/ngx_data/nvngx.log`
  lines 295 to 298, 350. The only complete feature-DLL-side sequence with evidence is Vodka's direct path:
  `D3D12_Init_Ext`, `D3D12_CreateFeature`, `D3D12_EvaluateFeature` per frame, `D3D12_ReleaseFeature`,
  `D3D12_Shutdown1` (SPEC §3, §7; it works with the community DLL).
- The core's export is `NVSDK_NGX_D3D12_Init_ProjectID(project, engine type, engine version, data path, device,
  SDK version, common info)`: the version comes before the information block, unlike the SDK's
  `Init_with_ProjectID` wrapper. **[read]** `dlss.rs`; **[measured]** the probe crashed with the wrapper's order
  and works with this one.

### 1.5 Parameters

Create (**[read]** `nr.rs` `make`; Vodka sets more, SPEC §6.5):

| Name | Type | LarpMoreBetter | Vodka |
|---|---|---|---|
| `Width`, `Height` | unsigned | output size | not set |
| `DLSSNR.Width`, `DLSSNR.Height` | unsigned | output size | working size |
| `CreationNodeMask`, `VisibilityNodeMask` | unsigned | 1 | 1 |
| `DLSSNR.Hint.Render.Preset` | int / unsigned | 1 or 2 | 0 |
| `FreeMemOnReleaseFeature` | int | 1 | not set |
| the look parameters, `DLSSNR.UICorrection`, null `DLSSNR.UI`, `UIAlpha`, `Backbuffer`, `ControlMask` and their subrects | | not set | set |

Evaluate (**[read]** `nr.rs` `record`; SPEC §6.6 for Vodka, confirmed there by trace):

| Name | Type | Value |
|---|---|---|
| `DLSSNR.Color` | `ID3D12Resource*` (set through the D3D12 overload) | LarpMoreBetter: a copy of the upscaler's output, **in the upscaler's output format**; Vodka: an `R8G8B8A8_UNORM` proxy it encodes itself |
| `DLSSNR.Output` | `ID3D12Resource*` | LarpMoreBetter: the title's upscaler output texture itself; Vodka: a texture of its own, `R8G8B8A8_UNORM` |
| `DLSSNR.MVec`, `DLSSNR.Depth` | `ID3D12Resource*` | the upscaler's inputs, at render size (`R16G16_FLOAT` and a depth format in both hosts' titles) |
| `DLSSNR.{Color,Output,MVec,Depth}Subrect{BaseX,BaseY,Width,Height}` | unsigned | 0, 0, picture size; 0, 0, render size for vectors and depth |
| `DLSSNR.MVecScaleX`, `Y` | float | the upscaler's vector scale (0 replaced by 1) |
| `Jitter.Offset.X`, `Y` | float | LarpMoreBetter only |
| `DLSSNR.Reset` | int (LarpMoreBetter), unsigned (Vodka) | the upscaler's reset; Vodka also after any skipped frame |
| `DLSSNR.DepthInverted`, `DLSSNR.Enabled` | int / unsigned | |
| `DLSSNR.Intensity` | float | LarpMoreBetter: `LARP_DLSS_NR_INTENSITY`, **default 0.09, clamped to 0 to 1**; Vodka: 1.0 |
| `DLSSNR.LocalStructureStrength`, `LocalToneStrength`, `SkinStructureStrength`, `Style`, `UseAutoMask` | float, float, float, int, int | LarpMoreBetter 0.26, 0.16, 0.18, 0 to 2, 1; Vodka 1.0, 0.0, -1.0, 0, 1 |

Capability (read by the host from the core's map with `Get(int)`): `DLSSNR.Available`, `DLSSNR.NeedsUpdatedDriver`,
`DLSSNR.FeatureInitResult`. LarpMoreBetter gives up when `Available` is 0 or absent (unless
`LARP_DLSS_NR_FEATURE` names a number). **[read]**

### 1.6 Resource states

- Vodka, by trace: `Color` enters in `NON_PIXEL_SHADER_RESOURCE`, `Output` in `UNORDERED_ACCESS` (created with
  `ALLOW_UNORDERED_ACCESS`), `MVec` and `Depth` in `NON_PIXEL_SHADER_RESOURCE`; the exit states were never checked
  under the debug layer (SPEC §8.1). **[read]** These are exactly the states the engine's adapter was written for
  (`native/vodka_bridge.h`).
- LarpMoreBetter keeps its textures in enhanced-barrier layouts: `Color` in layout `COMMON` with shader-resource
  access, `Output` in layout `UNORDERED_ACCESS`. **[read]** `nr.rs` 517-531. A feature DLL cannot record legacy
  transition barriers on those. So a feature DLL that works in both hosts may only **read `Color`, `MVec` as shader
  resources and write `Output` as unordered access**, with no barrier on the host's textures. Ours does that
  (two compute passes).
- After evaluate the host must assume the list's bindings are gone: LarpMoreBetter calls `state.after_foreign`.
  **[read]**

## 2. Mapping onto the engine

### 2.1 The command-list problem (the main finding)

`EvaluateFeature` **records** into the caller's command list. The picture in `Color` does not exist yet when the
call is made (LarpMoreBetter records the copy that fills it a few lines earlier in the same list), and `Output` is
read by commands the host records right after. The list runs later, on a queue the DLL is never given.

Our engine does not record into a list: it runs on a CUDA stream, and its Direct3D 12 adapter needs a queue to signal
a fence before the engine and to wait on one after it (`nr_d3d12_input_fence`, `nr_d3d12_output_fence`). The direct
route of §I9 works because the host cuts its frame in two lists around the engine. A feature DLL behind the plain
NGX protocol cannot do that. Three ways out:

| | How | Same frame? | Needs from the host | State |
|---|---|---|---|---|
| **A. list mode** | Record two compute passes of ours into the host's list (encode the inputs into textures of ours; write the newest finished network picture into `Output`), plus a marker copy into a readback buffer. A worker thread of ours sees the marker when the host's list has executed and runs the engine on a queue of ours | **No: one frame late.** The frame shows the network's picture of the frame before; the first frames pass through | nothing: the plain NGX protocol | **built, tested** |
| **B. queue mode** | The host submits what makes `Color`, sets `DLSSNR.Queue` (its `ID3D12CommandQueue*`), and calls evaluate; our lists go on its queue around the engine's fences | yes | one extra parameter and a list cut where it calls evaluate. Not NVIDIA's protocol: the earlier drop-in project and its Vodka fork used this parameter name (its stub reads `DLSSNR.Queue`) | **built, tested** |
| **C. kernels in the list** | Launch the engine's kernels **inside** the host's command list, as NVIDIA's own feature DLLs do: the ray-reconstruction DLL's log on this machine reads `NGXCubinD3D12::Init`, "Enabling CuModule kernel path (load fatbin once, resolve entry points)", "Loading NGXCubin kernels" (**[measured]** `out/ngx_data/nvngx_dlssd_310_9_0.log`). The public way to do that is NVAPI's entries for CUDA binaries on Direct3D 12 command lists (`NvAPI_D3D12_CreateCubinComputeShader…`, `NvAPI_D3D12_LaunchCubinShader`, `NvAPI_D3D12_CaptureUAVInfo`, `NvAPI_D3D12_GetCudaTextureObject`), the Direct3D counterpart of the `VK_NV_cuda_kernel_launch` extension OpenDLSS uses | yes | nothing | **not started.** The entries are in the public NVAPI header (`github.com/NVIDIA/nvapi`, `nvapi.h`, MIT licence, lines 14597 and 18712 to 18828: also `NvAPI_D3D12_IsFatbinPTXSupported`, `NvAPI_D3D12_DestroyCubinComputeShader`) **[read]**; the header marks each of them "Experimental API for internal use. DO NOT USE!", so NVIDIA gives no promise on them; that they suffice for our graph is **[unknown]**, none was called here. It is a second launch layer for the engine's 67 graph nodes (no CUDA stream, no cuBLAS, buffers as Direct3D resources), R1-compatible: the kernels stay the same PTX. This is the only route to a same-frame plain drop-in |

In mode A the lateness is one whole frame of the scene, not of the whole display: what the host draws after
neural rendering (interface, sharpening, frame generation) is of the current frame. In LarpMoreBetter the pass sits
at the upscaler dispatch, before the title's post-processing and interface, so the interface is drawn over a scene
one frame old. Not seen in a game: **[unknown]** how it looks.

Mode A has our worker's queue read a slot that the host's list wrote, as soon as the marker shows those writes
have executed and while the rest of the host's list may still be running. The Direct3D 12 debug layer reports
that ("still referenced by write GPU operations in-flight on another Command Queue"): it counts a list as a
whole. The slots are created for simultaneous access and the pictures are bit-identical in every run, but a host
run under the debug layer will show these messages. A variant without a second queue exists on paper (the
adapter's copies recorded into the host's list too, one slot, a frame taken only when the worker is idle); it
drops frames sooner. **[measured]** the messages; **[inferred]** that they are harmless.

If the host's frame is shorter than the network's time, mode A does not take every frame (three slots: one shown,
one in the network, one being recorded); a frame not taken forces a reset of the history on the next one, since the
vectors no longer lead back to the last frame taken. Measured in the unpaced test (REPORT.md).

### 2.2 Which engine interface

`nr_d3d12_*` (textures), unchanged, bound by name at run time from `compact_nr.dll` beside our DLL. `nr_*` (CUDA
addresses) would be the base for the `NVSDK_NGX_CUDA_*` exports, which no host uses. The DLL wraps the engine DLL
and does not link its sources: the engine is rebuilt by other tracks and by the user, one engine binary then serves
the direct route and this one, and our DLL builds without the CUDA toolkit. The price is that "one file" is not
true: the swap is `nvngx_dlssnr.dll` + `compact_nr.dll` + two cuBLAS DLLs + the weight file with its `.qcal` and
`.gcal` (985 MB) in one folder. A single file would mean linking the engine and embedding or finding the weights;
that is packaging, to do once the route is chosen.

### 2.3 What the DLL converts

- **Formats.** The engine takes `R8G8B8A8_UNORM`, display-referred. Our encode pass reads `Color` through a view and
  writes an `R8G8B8A8_UNORM` texture of ours, so 8-bit RGBA and BGRA, typeless or UNORM, go through unchanged (bit
  exact, measured), and sRGB views are re-encoded. **LarpMoreBetter's own NGX path does not hand such a picture:**
  the title creates its upscaler with the HDR flag (`logs\play.log.err` line 353: `flags=0x29 hdr=true`), so
  `Color` and `Output` there are the upscaler's scene-linear output, before tone mapping. **[read]** NVIDIA's
  feature takes that; our network was trained on the presented picture (DECISIONS §D20.2). The DLL has a
  tone-mapped proxy for float formats (invertible Reinhard on the largest channel, sRGB encode, and back), **off by
  default** (`NR_NGX_HDR=1`), never run on real content: scene exposure is not in the parameters
  (`NR_NGX_HDR_EXPOSURE`, 1.0), and highlights go through 8 bits. Without it the DLL answers
  `0xBAD00008` (unsupported input format) and the host shows its own picture. **So in LarpMoreBetter the NGX route
  would run the network on a picture it was not trained on, even with the signature question solved.** Vodka's
  path builds the 8-bit proxy itself and resolves the result back; that is the host our network fits as it is.
- **Motion vectors.** Hosts forward the upscaler's vectors and scale: render pixels from a pixel to where it was,
  confirmed in Vodka by a photometric test over 119 frames (SPEC §8.3) and derived for LarpMoreBetter in §I9. The
  engine takes UV offsets current to previous: `motion_scale = MVecScale / size of the MVec subrect`, positive.
  The encode pass copies the used region into an `R16G16_FLOAT` texture of ours (so `R32G32_FLOAT` and four-channel
  float vectors work, and a subrect with an offset). Vectors larger than the picture, or in another format: no
  history at all for that frame (the engine has no "history without vectors").
- **History and reset.** `DLSSNR.Reset`, the first frame, and any frame after one that was not given to the
  network reset the engine's history.
- **Depth, jitter, `DepthInverted`**: not used by the network. **`Style`, `LocalStructureStrength`,
  `LocalToneStrength`, `SkinStructureStrength`, `UseAutoMask`, `Hint.Render.Preset`, `UICorrection`, the UI and
  control-mask textures: cannot be honoured**; the compact network has no such inputs. They are ignored.
- **Intensity (DECISIONS §O5).** Engine intensity = `DLSSNR.Intensity × NR_NGX_INTENSITY_SCALE` (default 1.0),
  clamped to 0 to 2: the host's 1.0 is the network as trained, as in the author's earlier project (its Vodka sends
  1.0 and its stub takes the value as 0 to 2). **LarpMoreBetter's default is 0.09 and its range stops at 1.0**: with
  an unset `LARP_DLSS_NR_INTENSITY` the picture would be nearly untouched, and above 1.0 is unreachable from
  that host without the scale. The right mapping is the user's and the author's call; the scale variable makes it
  a setting. The value goes to the engine through `nr_d3d12_set_intensity` when the engine has it (the `host`
  track's adapter of this round); with an older engine the resolve pass blends
  `input + (network - input) × intensity`, which is the same picture except where the engine's own clamp acts, but
  leaves the history at intensity 1. Intensity 0 or `DLSSNR.Enabled = 0`: the picture passes through, bit exact
  (measured), and the network is not run.
- **Sizes.** The feature is created for `DLSSNR.Width × DLSSNR.Height`; a picture of another size is refused
  (`0xBAD00005`). Hosts create a new feature on a size change.

## 3. The signature problem

### 3.1 Who checks what

| Gate | Where | What it checks | Evidence |
|---|---|---|---|
| LarpMoreBetter's launcher | `launcher/apps/larp-launcher/src/nvidia.rs`, `check_v07` → `verify(&nr, true)` | When DLSS 5 is `fp8` or `fp16`: PE header, then `WinVerifyTrust` and signer name "NVIDIA Corporation" on `nvngx_dlssnr.dll`. No option skips it (the launcher's "custom larp.exe bypass" concerns its own program hash only) | **[read]** |
| `larp.exe` itself | `nr.rs` | Nothing: it looks for the file and gives its folder to the core. Started directly with the `LARP_*` variables (as `tools/ingame/run.ps1` does), the launcher's gate is not passed through | **[read]** |
| The NGX core `_nvngx.dll` | the driver | It loads feature DLLs itself, through a loader of NVIDIA's that requires a signature (`nvLoadSignedLibraryW`), after reading the file's version resource. An unsigned file is treated as absent: `DLSSNR.Available = 0`, `FeatureInitResult = 0xBAD00004` | **[measured]** on driver 621.47 with our DLL, part 3.4; it is also the message LarpMoreBetter's authors wrote ("unsigned community openNR builds are rejected by signed NGX") |
| Vodka 0.8.1 | `runtime.rs`, `digest.rs` (SPEC §4) | Signed path: `WinVerifyTrust` + signer name on every copy on the search path, before the core sees it. Direct path: SHA-256 pin to the community build | **[read]** SPEC |

### 3.2 Is there an NVIDIA developer override?

- **Documented by NVIDIA: none found.** The public headers define no such macro or key; the search of NVIDIA's
  documentation turned up only `NGXCore\EnableOTA` and `NGXCore\ShowDlssIndicator`. **[read]**
- **Published by the community**: DLSSTweaks ships `EnableNvidiaSigOverride.reg`
  (`github.com/emoose/DLSSTweaks`, read 2026-12-22), which sets a binary value named
  `{41FCC608-8496-4DEF-B43E-7D9BD675A6FF}` to `01` under `HKLM\SOFTWARE\NVIDIA Corporation\Global` and under
  `HKLM\SYSTEM\ControlSet001\Services\nvlddmkm`; OptiScaler ships an `EnableSignatureOverride.reg` described as doing
  the same (not read: its file was not found at the addresses tried). Both projects use it so that NVIDIA's loader
  accepts an **`nvngx.dll` of theirs placed beside the game** (a replacement of the core). **[read]**
- Whether the core of driver 621.47 honours it, and whether it covers a **feature DLL** the core loads, or only the
  core replacement: **[unknown]**. Neither value exists on this machine (`Global` has no values; `NGXCore` holds
  `FullPath` and `Installed`). **[measured]** Testing it needs an administrator registry write: the user's decision
  (REPORT.md, steps).

### 3.3 The routes

| # | Route | What the end user does | Testable here without touching an install? |
|---|---|---|---|
| a | Plain swap, stock driver, stock host | copies files | **Tested, closed [measured]**: `core_probe.exe` gives the real core our folder (3.4) and the core refuses the file. A run in LarpMoreBetter would end the same way one step later |
| b | The community override value (3.2), then a plain swap | one administrator `.reg` import, once per machine; it lowers NVIDIA's own check for every NGX program on the machine | Only after the registry write. Then `core_probe.exe` answers in a second, without any game |
| c | A host that loads the feature DLL itself (Vodka's direct path) | copies files, if the host accepts the file: Vodka 0.8.1 pins one SHA-256, so it needs a Vodka built from source with our hash in its list (the author's fork did this) | The DLL side, yes: `test_host.exe` is that caller (same five calls). The host side: no Vodka build here |
| d | A host option that skips its own check | none exists in LarpMoreBetter 0.8.1 or Vodka 0.8.1. In a build from source it is a few lines (`nvidia.rs`) but then the core's gate remains | — |
| e | A core of our own beside the feature DLL: an `nvngx.dll` that implements the core's seven Direct3D 12 exports, forwards feature 18 to our DLL and everything else to the driver's core (OptiScaler's pattern) | copies files, **if the host loads a core by name from its own folder**. LarpMoreBetter does not: it reads the driver's folder from the registry first and falls back to `_nvngx.dll` / `nvngx.dll` by name only when that fails (`dlss.rs` `load_core`). Games that link NVIDIA's loader behave alike and check the local file's signature, which is what the override of 3.2 exists for | Not built. For LarpMoreBetter it would need a host change, and with a host change route d of §I5 (already running) is simpler |
| f | The direct route of §I9 (no NGX) | uses a LarpMoreBetter built from source | running since 2026-12-22 |

No route here patches or imitates anything of NVIDIA's; b uses a switch in NVIDIA's own code whose status is
"community knowledge".

### 3.4 What the installed core does with our DLL

`test/core_probe.cpp` loads `_nvngx.dll` from the driver store, initialises it as LarpMoreBetter does with our
`out` folder as the only model folder, reads the three capability values, and tries `CreateFeature(18)`.
**[measured]** 2026-12-22, driver 621.47, RTX 5060 Laptop (`out/run/core_probe.txt`, `out/ngx_data/nvngx.log`):

- The core knows the feature by the name `dlssnr` (the last of nineteen it walks through at init) and looks for
  `nvngx_dlssnr.dll` in this order: the application's model folders, its cache
  `C:\ProgramData\NVIDIA\NGX\models\dlssnr\versions\…`, the driver store, the driver's `ngx-builtins`. This
  driver ships no neural-rendering DLL in any of the last three.
- It found our file and logged:
  `NGXLoadAndValidateSnippet: nvLoadSignedLibraryW() failed on snippet '…\out/nvngx_dlssnr.dll' missing or corrupted - last error Cannot find the requested object.`
  then `NGXLoadFromPath failed … 0xBAD00000`, then "ModuleName - nvngx_dlssnr.dll doesn't exist in any of the
  search paths". Our DLL was never loaded: its own log is empty.
- In the first run our DLL had no version resource and the core also logged
  `GetFileVersionInfoSizeExW() failed … unable to load DLL metadata via FileVersionInfo`; in the second, with a
  plain version resource, `VerQueryValueW() failed`: it asks for the NGX strings of 1.2; in the third, with those
  strings, `swscanf_s() failed`: the version must be written with commas (`310,8,0,0`), as the other DLLs do. This
  metadata read is the core's second attempt, after the signed load has failed. In the fourth run it passed, the
  signed load still failed (`FeatureInitResult = 0xBAD00001`), and the core launched `nvngx_update.exe` for
  `dlssnr`: REPORT.md.
- The host sees `DLSSNR.Available = 0`, `DLSSNR.NeedsUpdatedDriver = 0`, `DLSSNR.FeatureInitResult = 0xBAD00004`;
  `CreateFeature(18)` returns `0xBAD0000B`.
- The core's log says "app ships no dlssnr snippet and has no override enabled": the core has a notion of an
  override per feature. Whether that is the registry value of 3.2 or NVIDIA's application-level DLSS override
  (the `[dlss_override]` sections of its configuration) is **[unknown]**.

So route a is closed by measurement, and the same program is the test of route b after a registry change.

## 4. Recommendation

1. **Decide what "drop-in" has to mean in LarpMoreBetter**, because two things stand in the way there besides the
   signature: the picture NGX hands over is scene-linear HDR (2.3), and the result is one frame late unless the
   engine's kernels are launched inside the command list (2.1, C). The direct route (§I9) has neither problem. For
   LarpMoreBetter the NGX route is therefore the worse product today, whatever happens with the signature.
2. **The host our DLL fits now is a Vodka-style one**: 8-bit proxy made by the host, feature DLL loaded directly
   (route c), queue handed over (mode B) or one frame late (mode A). That is what the author's earlier project
   targeted. It needs that host built with our file's hash.
3. **The signature question needs one more experiment.** Route a is closed (3.4: the core refuses our unsigned
   file). If the user agrees to the registry change, route b takes one run of `core_probe.exe`. If b works, a plain
   swap works in any NGX host on a machine with that value set; if not, no plain swap exists on this driver, and
   the product is "a host that loads our DLL" (routes c, f).
4. **If a same-frame plain drop-in is the goal**: route C of 2.1, a Direct3D 12 launch layer for the kernels
   through NVAPI. First step: a probe that launches one of our cubins on a command list on this card. Unknowns:
   whether the entries (which NVIDIA marks internal) are enough for 67 nodes with our buffer layouts, FP8 `mma`
   kernels included; SM75 behaviour; AMD has no counterpart (the Vulkan route would be the AMD one).

Unknown after this round: the core-to-DLL call sequence on a signed path; whether the override value works on
621.47 and for feature DLLs; how a one-frame-late scene looks in play; the picture of the HDR proxy; anything on
Vulkan hosts.
