# Track `amd`: a Vulkan backend for AMD cards (2026-12-26)

Branch `amd`, from `0a95a54`. The backend as it stands is VULKAN; this is what was done, measured and found, and what only an AMD card
can say. **No AMD card has run any of it.** An NVIDIA or Intel time in this file says nothing about AMD.

Conditions unless a line says otherwise: machine A (RTX 5060 Laptop GPU, driver 621.47, Vulkan 1.4.357), 1920x1080, history on in the
sequences, released weights `model_dwconv.fp16` (merged, DECISIONS §D51), times from GPU timestamps around the whole frame (input,
network, compose), median, under the GPU lock. Another session and, from about 01:15, a kernel swarm used the same machine: their CPU
load was there. "Distance" is the MSE on the 0..1 scale from the CUDA engine's FP16 output on the same frames with the same noise.
Sets: `six` (six stills), `004102` and `003135` (the captured sequences, first 24 frames), as in the quality gate.

## 1. nr-dropin's Vulkan paths, run here

Six stills, one frame each, `nr_dll_host.exe dump` on its DLL (`c8059181…`) with `NR_DROPIN_FORCE_PATH`; reference: this engine's
FP16 path on the exact weights, which are its FP16 pack. Times: its self-test on this machine, 2026-12-24, same driver, network only.

| Path | Distance, mean of six | Largest difference | Time |
|---|---|---|---|
| `ptx_v2` (its CUDA-kernel path, as a control) | 1.09e-5 | 8 codes | 13.4 ms |
| `fp16` (16x16x16 matrices) | 1.09e-5 | 8 codes | 221 ms |
| `fp16_generic` | 1.09e-5 | 8 codes | 634 ms |
| `fp8` (16x16x32, on its FP8 weights) | 9.3e-5 | 46 codes | 67.5 ms |

They are right: the 1.1e-5 is another noise draw, the same for its proven NVIDIA path. They are slow by construction (one pass per
layer, no fusion, FP32 through shared memory). **Decision taken: an engine of our own**, with this engine's noise, warp, weights file
and parameters, and nr-dropin's as the proof that the approach works. No code of nr-dropin or DLSSNR-AMD was copied, so nothing was
vendored; facts taken from them are named where they are used.

## 2. What was built

VULKAN §V1 to §V3. In short: 4x4-block activations, so that attention windows and their shifts are whole blocks; the 32-channel blocks
in two passes in registers; one generator for three families of shaders; a path chosen from the listed matrix shapes.

## 3. Picture

| Path | `six` | `004102` | `003135` | Worst frame | Largest difference |
|---|---|---|---|---|---|
| plain FP16 | 1.46e-6 | 1.09e-6 | 1.82e-6 | 2.15e-6 | 2 codes |
| FP16 matrices | 4.24e-7 | 3.75e-7 | 3.60e-7 | 4.92e-7 | 1 code |
| FP8, the arithmetic of 16x16x16 emulated | 1.13e-4 | 9.53e-5 | 7.34e-5 | 1.68e-4 | 27 codes |
| FP8, 16x16x32 (NVIDIA's shape) | 1.12e-4 | 9.74e-5 | 7.42e-5 | 1.61e-4 | 28 codes |
| FP8 emulated, 32-channel blocks in FP16 | 8.13e-6 | 6.48e-6 | 1.14e-5 | 1.53e-5 | 8 codes |
| *the CUDA engine's FP8 path, for comparison* | 1.39e-4 | 1.02e-4 | 9.31e-5 | 2.03e-4 | 30 codes |

The history holds only numbers in [0, 1] in every run.

- Every size tried is right, with motion: 64x64, 65x67, 320x200, 333x217, 640x360, 853x480, 1001x777, 1366x768, 1600x900, 1920x1200,
  2560x1080, 2560x1440, 3840x2160, plain (9.5e-7 to 3.0e-6, at most 5 codes) and FP16 matrices (3.0e-7 to 6.4e-7, 1 code).
- The parameters of MODEL §M9 and the intensity, ten settings against the CUDA engine with the same values: at most 1 code (FP16
  matrices, 960x540). FP8 emulated, the same ten: 7.8e-7 to 1.1e-4, 3.6e-4 at intensity 2. Taken back while running: the bytes of an engine that never had them. Vectors that are NaN, infinite or far
  outside: the same bytes as no vectors.
- Half resolution (`NR_RESOLUTION=half`) against the CUDA engine's: 1.1e-6 to 1.6e-6 plain, 3.9e-7 to 4.5e-7 matrices.
- **FP8.** The rounding that costs is in the six 32-channel blocks, as NATIVE §N9 found on CUDA: with those in FP16
  (`NR_VK_EDGES=fp16`) the FP8 path is 10 to 15 times closer. The products between the levels are not on the E4M3 grid and stay FP16:
  rounding them cost 1.62e-4 against 1.11e-4 on `six`. All 98.5 % of the weights that are on the grid pack without one rounding.
- Twelve engines made and released: the memory of the process and of the card stays where the second one left it.
- The Khronos validation layer (1.4.370, with synchronisation checks) is silent on the three product paths, full and half, and on the
  three ways of sharing with Direct3D 12. It objects to the K = 32 test path, which loads FP16 activations as 16x32 matrices.

## 4. The DLL

- `ngx\build.ps1 -OneFile` links the backend in. Imports: `d3d12.dll`, `KERNEL32.dll`, as before. 49.2 to 55.1 MB.
- **NVIDIA unchanged**: 12 of 12 frames bit-identical to `compact_nr.dll`, NGX and direct route. The CUDA objects are those of the main
  tree but for the Direct3D adapter, compiled again under other names; `native/` has no change. `ngx/run_tests.sh` on
  that DLL, groups `one`, `alone` and four runs of `missing`: 16 of 17 PASS; the other is `one_list_debug_layer`, pictures 12 of 12
  identical and the list-mode messages every build has (INTEGRATION §I14). The rest of `missing`, and the groups `path` and `faults`, were not run on it: the card was wanted elsewhere.
  The Vulkan backend under the Direct3D 12 debug layer, queue mode: no message.
- **Another vendor's adapter, end to end**: on the Intel UHD of the same machine (no matrices, driver 101.6556) the product DLL ran six
  frames of 640x360 through Direct3D 12 and the NGX layer in queue mode: 7.4e-7 to 8.0e-7 from the CUDA FP16 picture, 1 code.
- The NGX layer refused adapters that are not NVIDIA's in `GetFeatureRequirements`; with the backend inside it no longer does.
- Not tested: a machine that has no NVIDIA driver at all. The routing makes no CUDA call there, and the DLL imports none.
- Creation: 0.6 to 0.9 s, 2.1 to 2.8 s the first time in a process with the self-check; on the Intel GPU 12.9 s, its shader compiler.
  Memory on the card at 1080p: 684 MB, weights included (plain).

## 5. Time here, for the record only

| Path | Median | Notes |
|---|---|---|
| plain FP16 | 132.1 ms | |
| FP16 matrices | 34.0 ms | |
| FP8, 16x16x32 | 29.9 ms | the CUDA engine has its own FP8 path at about 6 ms: this one is not for NVIDIA cards |
| FP8 emulated (FP16 matrices with rounding) | 35.1 ms | 34.9 ms with the 32-channel blocks in FP16 |
| half resolution: plain, FP16 matrices, FP8 | 65.7, 11.3, 9.6 ms | the testers' program, one run |

20 frames each, 02:00 to 02:15, with the swarm's builds on the CPU; the runs of one path were up to 5 % apart over the evening.

## 6. AMD's compiler without an AMD card

`tools/vulkan/isa.py` runs the shaders through Radeon GPU Analyzer, offline mode (2.15.1 for gfx1101 and gfx1201, 2.9.1 for gfx1030;
AMD's LLPC, not the driver's own build of it).

- All plain shaders compile for RDNA2, 3 and 4, the FP16 matrix ones for RDNA3 and 4, the FP8 ones for RDNA4: no register spilled.
  The weights are scalar loads and the arithmetic is packed FP16, as the layout intended. The matrix shaders hold exactly the matrix
  instructions their products need (36 for the 32-channel feed-forward and value projection of 16 pixels).
- **A compiler fault that would have broken the FP8 picture on RDNA4.** A conversion of a whole FP32 matrix to E4M3 kept 2 of the 8
  elements a lane holds: 16 of 48 conversions left in the machine code, the rest stored unconverted. The same shader was right on NVIDIA.
  By way of an FP16 matrix all 48 are there. This is why a matrix path now has to give the plain path's picture before it is used.
- Reading weights by whole 64-byte rows took the scalar instructions of the 32-channel block from 2040 to 347 (gfx1101).
- Ordinary vector instructions matter on RDNA4, where they do not overlap with the FP8 matrix ones (DLSSNR-AMD's measurement). Clamp
  and plain conversion instead of the saturating one, two elements at a time, and queries, keys and values stored as operands: 949 to
  612 for the 32-channel block (+104 packed), 1742 to 796 for the global attention, 1639 to 647 for the window attention.

## 7. What a tester's file answers

`sh tools/make_kit.sh --amd` makes `native/out/kit_amd.zip` (95 MB: one program with the model inside, README, licence). Nothing was sent.

| Question | Where in the file |
|---|---|
| Which matrix shapes, types and subgroup sizes the Windows driver lists on each generation | the head |
| Does each path run, and is its picture right on that driver's compiler | self-check and `picture:` of every run |
| Does the real FP8 path give the picture of its emulation | `fp8` and `fp8emul` against `plain` |
| 32 or 64 lanes | `plain32`, `plain64`, `fp16w64`, `fp8w64` |
| What the 32-channel blocks in FP16 cost on RDNA4 | `fp8edges` against `fp8` |
| Which way of sharing with Direct3D 12 works | `d3d12`, `d3d12heap`, `d3d12texture` |
| Where the time goes, registers and spills of the driver's own compiler | time by shader, the statistics lines |
| Is half resolution needed | `half`, `fp16half`, `fp8half` |

## 8. Proposed decisions (for the integrator and the user)

1. The Vulkan backend is this repository's own; nr-dropin's engine stays a reference and is not vendored.
2. The product DLL carries it by default (`-NoVulkan` leaves it out). A full build of the engine is needed once, since the CUDA
   adapter's object has other names: `-Relink` on older objects fails at the link.
3. FP8 on RDNA4 with the 32-channel blocks in FP16 or in FP8: 10 to 15 times closer against a cost only a tester can give. Until then
   FP8 throughout, as on NVIDIA.
4. Half resolution as the default for cards that need it (RDNA2 first of all): after the first timings.
5. A budget of 8 kB for `docs/VULKAN.md` in `tools/docs_check.py`, and its prefix §V.
6. Who gets the kit: one tester for each of RDNA 2, 3 and 4 (§O13).

## 9. Limits and what is left

- **Vectors.** The loader takes the motion vectors from the host's DLSS call. An AMD player has no DLSS, so in LarpMoreBetter the
  network would stand aside until the vectors of FSR or XeSS are read (docs/TODO.md, "The loader"). The backend is not the obstacle.
- No retry on another path after a frame has failed on the card (as DECISIONS §D42, to build for both engines): the NGX layer then passes
  the picture through.
- The engine's `nr_self_test` and `nr_create` stay CUDA's; the backend's own are `nr_vk_*`.
- Not looked for: tuning on an AMD card, bands of rows for its large cache, several rows of blocks per matrix workgroup.

## 10. The merge behind round 5 (2026-12-26)

Written at the merge, on the joined tree. **One clash that no text conflict showed**: `route.cpp` hands the host a session of its own, and
round 5's self-tuning gave that session to the CUDA engine's `nr_d3d12_tune_*` entries as if it were the engine's. With `NR_SELFTUNE=1`
(off by default) that is a wrong pointer; found by reading, before a run. These entries go through the switch now, and refuse on a
Vulkan session.

Four-image one-file DLL with both backends, no model inside: 61498880 bytes. Machine A, the card free (LarpMoreBetter closed):

| Check | Result |
|---|---|
| `ngx/run_tests.sh 60 "" "" one`, all groups, reference the CUDA engine of before round 5 | 47 of 48 PASS, the pictures identical; the other is `one_list_debug_layer`, the known one (pictures 12 of 12 identical) |
| `ngx/run_tune_tests.sh`, all groups | 31 of 32 PASS; `fp16` ended at its limit of 90 s before its second confirmation. Repeated with 200 s: PASS in 69 s, on round 5's own DLL 70 s |
| `NR_BACKEND=vulkan` with `NR_SELFTUNE=1`, with and without a default plan, 40 frames each | PASS; the log: "no plan and no search of one on the Vulkan backend: off" |
| The Intel UHD through the NGX layer, 4 frames | PASS, plain shaders; no CUDA reference on that adapter |

An earlier try of `one_list` beside other work had no card memory left (0 of 8123 MiB free): the engine's chain ended in a copy, as it is
meant to. Not run: an AMD card, a game, the DLL with the model inside, `tools/vulkan/check.py` on the joined tree.
