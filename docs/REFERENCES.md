# References

Facts below were read from each project's README on 2026-12-22 unless marked otherwise. Re-check before relying
on a detail: these projects move fast.

## R1. OpenDLSS-NR — the engine we start from

<https://github.com/aloshdenny/open-dlss> · MIT

A Vulkan reimplementation of the DLSS 5 neural rendering network, stated to be bit-exact against the original. It
targets **build 310.8.0**: 71 blocks, about 141 MiB of weights, FP8 E4M3 on tensor cores. It ships no weights.

| Path | Use to us |
|---|---|
| `scripts/ptx/` | Python generators for the fast-path PTX kernels. **This is what we modify.** |
| `shaders/` | GLSL reference route: cooperative-matrix FP8 GEMMs, fused blocks, attention, MLP |
| `src/` | C++20 host: Vulkan context, model loading and weight re-layout (`src/nr_model.cpp`), network graph (`src/nr_graph.cpp`), CPU reference, the `dlss5vk` tool |
| `docs/` | `network.md`, `numerics.md`, `weights.md`, `execution.md`, `frame.md` |
| `demo/` | The network inside a Filament frame, including the temporal loop |
| `ports/browser-webgpu/` | WebGPU port, no tensor cores; not relevant to speed |

Build: `scripts\fetch_tools.ps1`, then `scripts\build.ps1`, producing `build\dlss5vk.exe` (modes `bench`,
`profile`, `parity`, `verify`). It produces an executable, **not a DLL**, and has no NGX interface.

Requirements: Windows, an Ada or newer NVIDIA GPU, and a driver exposing `VK_KHR_cooperative_matrix`,
`VK_NV_cooperative_matrix2`, `VK_EXT_shader_float8` and `VK_NV_cuda_kernel_launch`.

Timings on an RTX 4070 SUPER, whole network, 241 dispatches: 2.8 ms at 768², 7.8 ms at 1080p, 12.6 ms at 1440p,
29.3 ms at 4K.

Pinned commit used by Bandaid: `b9d4f7e8dc04a946a60207db73330177a586f1f1`. Start from the same one so that
`bridge.cpp` (§R4) applies unchanged.

## R2. DLSSNR-AMD — the AMD reference

<https://github.com/Overclockers/DLSSNR-AMD> · MIT

Runs the network on AMD RX 9000 (RDNA4) as Vulkan compute shaders, on the game's own Vulkan device, with matrix
instructions through `VK_KHR_cooperative_matrix`. Supports both 310.9.16 (the default, "new" smaller model) and
310.8.0. Weights are extracted by the installer from the user's own `nvngx_dlssnr.dll`.

- Tested only on an RX 9070 XT. RX 7000 and earlier are not supported: they lack the FP8 matrix instructions. So
  there is nothing here for our V2 AMD (RDNA3 and RDNA2).
- Timings, 310.9.16, RX 9070 XT, Linux: 3.27 ms at 1080p, 5.53 ms at 1440p, 12.67 ms at 4K. Windows with the
  driver's compiler: 4.67, 7.98, 16.94 ms.
- Quality against NVIDIA's DLL: PSNR about 49 to 50.6 dB, SSIM 0.997.
- An optional "int4 mixed" network exists for 310.8.0 only, calibrated on 1,112 game frames.
- Worth reading: `docs/ARCHITECTURE.md` and `docs/ngx-verification/310.9.16/NGX-VERIFICATION.md`. The second
  should document the NGX interface of the build our model derives from (DECISIONS §O11). Not read yet.

Linux is its main platform; Windows is an experimental preview. Everything is cross-compiled on Linux.

## R3. OptiScaler-NR — a wrapper that hosts NR backends

<https://github.com/wilsjo2/OptiScaler-DLSSNR-PreSR-Multipass>

Named by DLSSNR-AMD as the wrapper that uses it as a DLSS-NR backend. Not read. Upstream OptiScaler
(<https://github.com/optiscaler/OptiScaler>, GPL-3, `586c83c` in `third_party/optiscaler`) was looked at on 2026-12-25 for
its panel over the game and for how it keeps the panel's keys from the game; no code was taken.

## R4. Local trees under `<GAMES>`

| Path | Use to us |
|---|---|
| `LarpMoreBetter-0.8.1\` | The integration target. Binary only. |
| `larp-frontier\crates\larp-gpu\src\nr.rs` | Readable source of the NGX call sequence and `DLSSNR.*` parameters |
| `larp-frontier\crates\larp-gpu\src\dlss.rs` | NGX core loading, parameter-map layout, feature creation |
| `larp-frontier\package\bin\launch.ps1` | How the model DLL is placed and which environment variables are set |
| `bandaid\neural\larp_nr.h`, `bridge.cpp`, `selftest.cpp` | A working D3D12 ↔ OpenDLSS Vulkan bridge with a plain C ABI |
| `bandaid\scripts\neural.ps1` | How to build OpenDLSS's engine into a DLL |
| `bandaid\crates\larp-gpu\src\neural.rs` | The Rust caller of that DLL |

## R5. Other projects named in those trees

| Project | Why it matters |
|---|---|
| `larp-more-better/larp-more-better` (git.gtahub.st, GitHub) | Source of the integration target; GPL-3.0-or-later |
| `squatmaster420/GraphicsMods` | Where launchers download the standard NR model and the community FP16 build |
| `ShyVortex/dlss-unlocked` | Cited by larp-frontier as a reference for DLSS 5 parameters |
| NVIDIA RTX Remix, `rtx_ngx_wrapper.cpp` | The public code that sets the `DLSSNR.*` parameters |
| `PEQHUB/RenoDX-DLSS5-Generic` | A ReShade-side DLSS 5 add-on named by DLSSNR-AMD |

## R6. NVIDIA material

- DLSS 5 report: <https://research.nvidia.com/labs/adlr/DLSS5/files/DLSS5_Report.pdf>
- Project page: <https://research.nvidia.com/labs/adlr/DLSS5/>
- PTX ISA reference, for the `mma.sync` forms and their operand layouts (KERNELS §K2).
- Transformer Engine, for the FP8 recipes the PyTorch model uses (QUANTIZATION §Q2).
- NVIDIA Performance Primitives, for resampling (KERNELS §K6).

## R6. nr-dropin — the other implementation of the compact model

Not public yet; read from its packages of 2026-12-23 (`nr-dropin-DEV.zip`, SHA-256 `4eda62f7…`, with `HOST`, `TEST` and
`WEIGHTS`) and from the SM75 autotuner handoff (`autotuner.zip`, SHA-256 `31237ac9…`). MIT for its DLL and tools; its host is
a GPL fork of Vodka; its weights are under no licence and are not passed on. Merged into this project by DECISIONS §D28.

One `nvngx_dlssnr.dll` (own NGX interface, no vendor header) for the same checkpoint as ours (`e2e_distill_0007000`, its
FP16 pack is our weights file bit for bit) and for `qat_v5_step100`, the model trained further for FP8. The engine is
Vulkan: Direct3D 12 textures shared with Vulkan, three frames in flight, pre- and postprocess as compute shaders. A chain
of paths chosen from what the driver reports, each falling back to the next and at last to a copy:
`ptx_v1` (FP8, `m16n8k32`) → `ptx_v2` (FP16, `m16n8k16`) → `ptx_v2_k8` (FP16, `m16n8k8`; INT8 on request) → `fp8` and
`fp16` (cooperative matrix, for AMD) → `fp16_generic`.

| In the package | Use to us |
|---|---|
| `tools/ptx_gen/` | Python generators of every NVIDIA kernel, parameterised (tiles, registers, cache operators, pipeline depth), and `build_ptx.ps1`, which lists the 139 kernels. **Vendored**: `vendor/nr-dropin/`; built and run under CUDA by `tools/ptx/` |
| `tools/ptx_gen/autotune_sm75.py` (autotuner archive) | Instruction-level tuner for 18 kernel entries of `ptx_v2_k8`: candidates from generator options, deduplicated by machine code, profiled both ways round, thermal guard, pixel-identical check, a plan per shape. 9.24 to 8.70 ms on an RTX 2080 Ti. **Vendored**; drives nr-dropin's Vulkan test host, so it needs porting to this engine (§D28 step 6) |
| `dll/src/nr_weights.cpp` | Weight packs: JSON manifest, SHA-256 per tensor, copies of matrices in the order a kernel reads them (`fragment_order()` in `row_f16.py`), 256-byte alignment. **Vendored**; `tools/dropin_pack.py` reads the packs for this engine |
| `dll/src/nr_vulkan_fp16.cpp` | The engine: which kernel runs which stage with which arguments (`v1_launch` and the `KERNEL_SET` tables). The reference for porting a path; not vendored |
| `dll/src/nr_dispatch.cpp`, `nr_settings.cpp` | Path chain and fallbacks; `settings.ini` read once a second. Not vendored yet |
| `tools/selftest`, `tools/bench_sm75` | What a tester runs without a game. Ran here: ledger 2026-12-24 |
| `docs/reports/` | `speedup_dec23.md` (what made it faster, what was tried and dropped, the tensor cores' peak), `rtx20_dec23.md` (first numbers from a real RTX 2080 Ti: blocks per SM is not what decides), `shader_tables.md` (time of every kernel on an RTX 5070) |

Its numbers, 1080p: RTX 5070 3.5 ms (FP8), 5.8 ms (FP16 k16), 9.0 ms (FP16 k8); RTX 2080 Ti 9.24 ms, 8.70 ms tuned (small
padding). On our RTX 5060 Laptop: 8.1, 13.4 and 20.2 ms, against 6.1, 12.1 and 17.4 ms for this engine with its preprocess
and postprocess included (ledger, 2026-12-24). Its report credits "fewer, larger kernels" and "weights in read order" to the
published description of this project; no code went either way before §D28.

Options it has and we do not: `padding = small` (1088 instead of 1152 working rows at 1080p, a few percent), `resolution =
half` (the network at 960×540, its effect enlarged: about twice as fast, 35 dB), a settings file with live values, a
self-test with reference pictures. Limits it states: only its own host passes the command queue it needs; 8-bit RGBA only;
Direct3D 12 only; never run in a game in this version.
