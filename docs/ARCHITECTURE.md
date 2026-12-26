# Architecture

Nothing here is built yet. This is the target, and it changes only through an entry in `DECISIONS.md`.

## A1. Deliverable

One DLL, named `nvngx_dlssnr.dll`, plus the kernel files and model files it loads. If it is isolated to a DLL
that takes the host's inputs and returns its outputs the way NVIDIA's does, it works across host builds.

## A2. Layers

```
host (D3D12)                       e.g. LarpMoreBetter
   │  NGX core (_nvngx.dll) or a direct load       INTEGRATION §I2, §I5
   ▼
interface layer                    NGX snippet exports, parameter map, feature lifetime
   ▼
frame layer                        resource hand-off, motion-vector unpack, history warp, composite
   ▼
network graph                      the compact model: block order, working extent, control tensor
   ▼
backend                            one of four, chosen once at feature creation (§A3)
   ▼
kernels                            PTX (NVIDIA) or SPIR-V compute (AMD)
```

The interface layer knows nothing about precision. The backends know nothing about NGX. The network graph is
shared by all backends; only the kernels and the weight format differ.

## A3. Backend selection

Chosen once, at feature creation, from device queries. No user setting is required; an environment variable may
force a backend for testing.

| Vendor | Test | Backend |
|---|---|---|
| NVIDIA | compute capability ≥ 8.9 | V1: FP8 E4M3 |
| NVIDIA | compute capability 8.0–8.7 | V2: FP16, `m16n8k16` |
| NVIDIA | compute capability 7.5 | V2: FP16, `m16n8k8` |
| other | Vulkan lists 16x16x16 FP8 matrices (RDNA4) | V1 AMD (VULKAN §V2) |
| other | Vulkan lists 16x16x16 FP16 matrices (RDNA3) | V2 AMD, matrices |
| other | Vulkan 1.3 with FP16 (RDNA2) | V2 AMD, plain shaders |
| other | none of these | the host gets its picture back |

A machine that cannot run V1 is never handed V1 kernels: selection comes before any kernel is loaded.

## A4. Frame layer

Per frame, in order: take the host's color, motion vectors and depth; unpack motion to UV; warp the previous
enhanced frame to the current one (five-tap Catmull-Rom, clamped); build the 16-channel feature tensor
(MODEL §M5); run the network; composite the residual and the temporal blend; write the output and keep it as
the next frame's history. `Reset` drops the history.

OpenDLSS does this in `velocity_unpack.comp`, `nr_preprocess.comp` and `nr_composite.comp`, described in its
`docs/frame.md`. Note that its temporal loop lives in its demo, not in its engine: we have to own it.

## A5. Open structural choice: how NVIDIA kernels are launched

OpenDLSS runs a Vulkan engine and launches PTX through `VK_NV_cuda_kernel_launch`. It requires an Ada or newer
GPU and also `VK_NV_cooperative_matrix2` and `VK_EXT_shader_float8`. Whether that launch extension exists on
Turing and Ampere drivers decides how V2 is built:

- If it does, V2 reuses the same engine with different kernels.
- If it does not, V2 loads its PTX through the CUDA driver API instead, importing the host's D3D12 resources as
  external memory.

This is §O4 and must be answered before V2 design starts.

## A6. Toolchain

OpenDLSS builds with Visual Studio 2022 or later (C++ x64), git and Python 3, and fetches glslang, Vulkan-Headers,
volk, CMake and Ninja into its own `tools\` folder with `scripts\fetch_tools.ps1`. PTX is text assembled by the
driver at load time, so the CUDA Toolkit is not needed to build or run the kernels.

On the development machine as of 2026-12-22:

| Tool | State |
|---|---|
| Python 3.11 | installed |
| numpy, Pillow | installed |
| PyTorch | 2.14.1+cu130 in the project environment `.venv`; sees the GPU (compute capability 12.0) |
| Transformer Engine | not installed; the reference model definition imports it, and it has no Windows build that we know of |
| MSVC | Visual Studio 2022 Community 17.14 with the C++ x64 tools; found by OpenDLSS's `find_vcvars.ps1` |
| glslang, Vulkan-Headers, volk, CMake, Ninja | fetched into `third_party/open-dlss/tools` |
| Rust (`cargo`), Node.js, git | installed |
| CUDA Toolkit | 13.5.1 at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5`; `nvcc` targets `sm_75` |
| GPU | RTX 5060 Laptop, 8 GB, driver 621.47 (Blackwell: V1 path); all four Vulkan extensions OpenDLSS needs are exposed |

V2 cannot be validated on real hardware here. It needs an RTX 20 or 30 card, or a tester who has one.

## A7. Target source tree

```
src/
  interface/     NGX snippet exports, parameter map
  frame/         hand-off, warp, features, composite
  graph/         network definition, working extent, weight loading
  backend/
    nv_fp8/      V1
    nv_fp16/     V2
    amd_fp8/     V1 AMD
    amd_fp16/    V2 AMD
kernels/
  ptx/           Python generators → build/ptx
  glsl/          compute shaders   → build/shaders
tools/
  convert/       checkpoint → engine weight files
  calibrate/     quantization and QAT
  bench/         timing and image comparison
tests/
docs/
```

Build output goes to `build/`, which is not tracked.

## A8. The repository as it is (2026-12-26)

§A7 was the target before anything was built. What exists, path by path (the short form is AGENTS.md §4):

| Path | What it is |
|---|---|
| `native/` | The engine (`compact_nr.dll`): the model author's CUDA engine (NATIVE §N1) with this project's work on top: FP8 E4M3 kernels for SM89+ (`onepass32.cuh`, `features16.cuh`, `pair.cuh`, `mid.cuh`, `global_fm.cuh`, `window_e4.cuh`, `fp8.cuh`, `fused.cuh`, and since round 4 `flow.cuh`, `edges32.cuh`, `feat32.cuh`, `duo32.cuh`, `level.cuh`, `dwb.cuh`, `global_plan.cuh`; §N15), FP16 kernels for the V2 path (`onepass32_f16.cuh`, `mid16.cuh`, `global16.cuh`; NATIVE §N13, §N17), and since the merge swarm (§N17) `ptx.cuh` (nr-dropin's PTX kernels), `plan.cuh` (the plan file), `halfres.cuh`, `options.cuh`, `fallback.cuh`, `selftest.cuh`, since merge swarm 2 (§N18) `ptx32.cuh` and `ptx8.cuh` (this project's side of nr-dropin's 32-channel and FP8 stages), since round 5 (§N21) the 16-channel ends (`narrow_file.cuh`, `narrow_host.cuh`, `narrow16.cuh`, `enc16.cuh`, `last16.cuh`; V2: `narrow16_f16.cuh`, `narrow16_host.cuh`), `regs.cuh`, `variants.cuh`, `pace.cuh`, resampling, node timing, the log file (`log.cuh`, §N14). **The author's own files are not tracked**: `tools/engine_patch.py apply <archive>` puts them in from the author's archive and applies `native/patches/engine.patch`; after changing one of them, `tools/engine_patch.py make <archive>` refreshes the patch (commit the patch). Builds one DLL with SM75, SM80, SM89 and SM120 images (§N8); `build.ps1 -Sm75Only` gives the SM75-only DLL |
| `native/out/` | Untracked: built DLLs, the weights (`model_dwconv.fp16`, `.qcal`, `.gcal`), captured sequences (`seq/`), the gate's cache, examples |
| `vendor/nr-dropin/` | Tracked third-party source, MIT (DECISIONS §D28, REFERENCES §R6): nr-dropin's PTX kernel generators, SM75 autotuner and weight-pack loader, written by `tools/vendor_nr_dropin.py`. Its Vulkan engine is not here |
| `ngx/` | Our `nvngx_dlssnr.dll`: the 55 NGX exports on top of the engine's adapter, and its test host (INTEGRATION §I14, §I16). `build.ps1 -OneFile`: the engine inside the same DLL (`out/onefile/`, §I19; with `-Sm75Only`: `out/onefile_sm75/`); `run_tests.sh` (groups `two`, `one`, `alone`, `missing`, `path`, `faults`, `final`, `one75`) |
| `vulkan/`, `tools/vulkan/` | The Vulkan backend and its tools (VULKAN) |
| `loader/` | `dlss5-loader.dll`, which runs the network in a host that is not changed (INTEGRATION §I20): `src/`, `test/` (the mini host), `package/`. `vendor/minhook/`: MinHook 1.3.4 (BSD), by `tools/vendor_minhook.py` |
| `host/larp-more-better/` | The host side: `patches/` against LarpMoreBetter v0.8.1 (`82a3657`), `setup.ps1` (clone, patch, build into `third_party/larp-more-better`), `make-patch.ps1` (refresh the patch from that working tree), `deploy.ps1` (make or refresh a playable copy of an install) |
| `local/` | Untracked: `lmb.toml`, the settings file `tools/play.ps1` starts the game with from here (INTEGRATION §I10); `vodka_merge.ps1 -Build two\|one\|back`, which puts a build into the Vodka package and starts it (INTEGRATION §I17, §I19), with its starters `Play 5` and `Play 6`; `vodka.ps1`, the older script for `compact_nr.dll` there; `vodka/`, the patch of the fork's F10 rows (§I18) |
| `tools/` | `docs_check.py` (size budgets and paragraph references of the docs, CONVENTIONS §C6); `play.ps1` (start the deployed copy from here with `local/lmb.toml`); `engine_patch.py`; `gpu.sh`, `gpu_lock.py` (the card's lock, for every worktree: a timing alone, two checks together); `verify8/`, `verify16/` (race checkers of the graph in bands); `turing/` (Turing stand-in); `narrow/` (the `.narrow` file); `selftune/`, `probes/`; `ptx/variants.py` with `bench/variants.py`; `bench/ab.py` (interleaved timing of DLLs); `quality/gate.py` (the quality gate, QUANTIZATION §Q8); `replay/` (a captured sequence through the PyTorch reference and the engine, INTEGRATION §I13); `qcal/` (the `.qcal` file, NATIVE §N11); `calibrate_global.py` (the `.gcal` file, NATIVE §N10); `run_frame.py`; `ptx/` (nr-dropin's kernels: `build.py` generates and assembles the 139 of them into `native/build/ptx/`, `check.py` starts them with the CUDA driver, `cuda.py`, `manifest.py`); `dropin_pack.py` (an nr-dropin weight pack as this engine's weights file); `vendor_nr_dropin.py`; `bench/nodes.py` (the time of every graph node); since the merge swarm (NATIVE §N17): `ptx/build.py --embed` (the kernels `ptx.cuh` names, as text for the DLL; run by `compile.cmd`), `ptx/check_global.py`, `check_level512.py`, `check_levels.py` (256 to 64 channels), `check_c32.py` and `check_fp8.py` (the embedded stages outside the engine), `tune_engine.py`, `ptx/tune_ptx.py` with `cudrv.py`, `ptx/candidates.py` (the candidate pack; `ptx/gen/make.py`, `ptx/pack_variants.py`) and `tune_card.py` (the tuners and the plan file), `bench/card.py` and `selftest.py` (what a tester runs), `card_test.py` (all of it in one command, one file back), `make_kit.sh` (the testers' kits: RTX 20, and `--cards` for any RTX card), `chain_test.py` (the fallback chain), `quality/same.sh` with `contract.py` (two DLLs bit for bit, the SM75-only DLL too), `quality/close.py` (the same frames by distance), `verify16/` (race check of the banded FP16 graph), `replay/stack_diff.py`, `quality/stills.py`, `bench/loadtime.py`, `bench/nodes_table.py`; `ingame/` (`run.ps1`, `bench.ps1`, `seq-go.ps1`, `set-intensity.ps1`, `set-enabled.ps1`, routes, `launchers/`) |
| `docs/` | Design, decisions, the measurement ledger, and `reports/` (what each track of each round wrote) |
| `third_party/` | Untracked external checkouts: `larp-more-better` (made by `setup.ps1`), `open-dlss` at `b9d4f7e` (the reference engine and the baseline timings), `nr-dropin` (its developer package of 2026-12-23 unpacked, with its weights: its self-test, and its Vulkan engine to read) |
