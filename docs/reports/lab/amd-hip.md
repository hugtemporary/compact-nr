# HIP or Vulkan for AMD cards on Windows (2026-12-27)

Marks: **[V]** read in a primary source or run here; **[F]** reported by others, not checked; **[I]** inferred. Pages read 2026-12-27. No AMD card was used.

## 1. Recommendation

**Keep Vulkan. Do not replace it by HIP. Reopen HIP as a second backend for RDNA3 and RDNA4 only if a tester's file shows that the
driver's shader compiler is what holds us back.**

- It can be done: HIP ships with AMD's driver, reaches Direct3D 12 without copies, and another project runs DLSS 5 on it (section 4).
- It costs more and reaches less: new kernels (none of the CUDA ones carries over, question 6), RDNA2 players who may have to install a runtime.
- The matrix instructions are the same ones. The one comparison of two engines by the same people on the same card went to Vulkan.
- HIP's real advantages are control: we choose the compiler and ship the machine code, and we know which lane holds which element.

| Choice | Gain | Cost |
|---|---|---|
| **Keep Vulkan** | One backend for RDNA 2, 3, 4 and Intel; nothing to install; it exists | Not what the author asked; machine code is up to the driver's compiler, which has already dropped conversions (VULKAN §V4) |
| Replace by HIP | The author's wish; our own compiler; fixed fragment layout | All AMD kernels and the host layer again (today 2635 lines of C++ and 1680 of shaders and generator); loses Intel, weakens RDNA2; no card here to develop on |
| HIP second, RDNA3/4 only | The advantages where they count, Vulkan as the way back | The same kernels again for two generations, and two AMD backends to test without a card |

## 2. The questions

**1. Runtime with the driver: yes.** "AMD GPU drivers are distributed with the HIP runtime included"; "Applications do not distribute the HIP
runtime" [V, [deployment guidelines](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/conceptual/deployment-guidelines.html), 2026-02-19]. The file is `amdhip64_7.dll` for HIP 7 and 10 (`amdhip64_6.dll` for HIP 6), in
`System32` [F, [TheRock #8461](https://github.com/ROCm/TheRock/issues/8461), Adrenalin 26.8.1]; Blender looks for `_7`, then `_6` [V, [hipew.c](https://github.com/blender/blender/blob/main/extern/hipew/src/hipew.c)]. HIP SDK libraries (rocBLAS and
the like) are not in it; we would need none. Run-time compilation: whether the driver also brings `hiprtc` is **not established**. We would ship code objects anyway. #8461 is
also a card on which HIP finds no device while OpenCL does: a way back stays necessary.

**2. Cards.**

| | HIP SDK 6.4.2, Windows | HIP SDK 7.2.0, Windows (2026-07-31) | ROCm 10 development page, Windows |
|---|---|---|---|
| RDNA4, gfx1200/1201 | runtime and SDK | runtime and SDK | release-ready |
| RDNA3, gfx1100/1101/1102 | runtime and SDK | runtime and SDK | release-ready |
| RDNA2, gfx1030 | runtime and SDK | **neither** | release-ready |
| RDNA2, gfx1031/1032 | runtime only | **neither** | release-ready |

[V: [6.4.2](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-6.4.2/reference/system-requirements.html), [7.2.0](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/reference/system-requirements.html), [TheRock](https://github.com/ROCm/TheRock/blob/main/SUPPORTED_GPUS.md)]. The pages disagree on RDNA2. In the field it works, but that project tells RX 6000 owners
to install the HIP SDK 7.2 when the runtime is missing [F, [its releases](https://github.com/danielblnc/DLSS-NR-on-AMD/releases)]: a step our one-file goal does not allow.
Generic objects exist: `gfx10-3-generic`, `gfx11-generic`, `gfx12-generic`, code object V6; no restriction on the first and third, some lost
registers and hazard work-arounds on gfx11 [V, [LLVM](https://llvm.org/docs/AMDGPUUsage.html), 24.0 development]. So three or four objects cover everything.

**3. Direct3D 12: supported.** The API has `D3D12Heap`, `D3D12Resource` and `D3D12Fence` handle types [V, [hip_runtime_api.h](https://github.com/ROCm/rocm-systems/blob/develop/projects/hip/include/hip/hip_runtime_api.h)] and the Windows
runtime passes them to the driver [V, [paldevice.cpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/rocclr/device/pal/paldevice.cpp)]. Zero-copy inputs and outputs are logged on RX 7900 XT, 9060 XT and 9070 [F]. A D3D12
fence signals and waits through the stream API on a PRO W7900 [F, [#15967](https://github.com/ROCm/rocm-systems/issues/15967)]. Faults: the same fence as a **graph node** crashes on a null
pointer (same issue, open, 2026-11-17); Vulkan timeline semaphores are refused on Windows and the runtime reports
`timelineSemaphoreInteropSupported = 0` [V in the source; F, [HIP #3909](https://github.com/ROCm/hip/issues/3909)].

**4. Matrix instructions: the same hardware, all 16x16x16.** Builtins from [clang's table](https://github.com/llvm/llvm-project/blob/main/clang/include/clang/Basic/BuiltinsAMDGPU.td) [V]; Vulkan from [AMD's open driver](https://github.com/GPUOpen-Drivers/xgl/blob/dev/icd/api/vk_physical_device.cpp) (gfx11
types; its gfx12 branch is empty) and [Mesa](https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/radv_physical_device.c) [V].

| | HIP builtins | `VK_KHR_cooperative_matrix` |
|---|---|---|
| RDNA2 | none | none |
| RDNA3 | FP16 with FP16 or FP32 sum; BF16; INT8, INT4 with s32 sum; 32 or 64 lanes | FP16 with FP16 or FP32 sum; INT8 with s32 sum |
| RDNA4 | those, and FP8 (E4M3, E5M2) with an **FP32 sum only** | the same in Mesa; `VK_EXT_shader_float8` in Adrenalin from 25.10.2 [V, [notes](https://www.amd.com/en/resources/support-articles/release-notes/RN-RAD-WIN-25-10-2.html)] |

- FP8 with FP16 sums (AGENTS R3) exists on RDNA4 in neither API.
- What HIP adds: documented fragments ([GPUOpen](https://gpuopen.com/learn/using_matrix_core_amd_rdna4/)), so element-wise work needs no detour through shared memory (VULKAN §V3); on RDNA3
  two FP16 sums in one register (`op_sel`, the `_tied_` builtins); inline assembly.

**5. Graphs and launches.** `hipGraph` exists, but on Windows it takes the "classic" path, which queues node by node instead of ready-made
packets [V, comment and code of [hip_graph_internal.cpp](https://github.com/ROCm/rocm-systems/blob/develop/projects/clr/hipamd/src/hip_graph_internal.cpp)]. Open faults: a launch is not fully submitted until the application synchronises
[F, [PR 15521](https://github.com/ROCm/rocm-systems/pull/15521), draft; it measures 20 to 50 us a submission]; repeated launches corrupt the heap on gfx1201 [F, [#13246](https://github.com/ROCm/rocm-systems/issues/13246)]. One
measurement: 1.5 to 3.9 ms before the GPU starts a graph of about 1000 nodes, 0.06 to 0.13 ms for small ones [F, [Strata #9144](https://github.com/Niko1221/Strata/issues/9144)]. We would
use plain launches. A Vulkan command buffer recorded once, as we have, has no such cost by design [I].

**6. What our CUDA code could give: the host's structure, no kernel.** 20 of the 56 kernel files hold `mma.sync` PTX, and the others share its
layouts. HIP lists "PTX assembly" as not supported, "HIP-Clang supports inline GCN assembly" [V, [HIP FAQ 6.2](https://rocm.docs.amd.com/projects/HIP/en/docs-6.2.0/how-to/faq.html)]. hipify renames API
calls; it cannot turn a 16x8x32 or 8x8x16 fragment into a 16x16x16 one, and AMD says not to assume 32 lanes [V, [porting guide](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_porting_guide.html)]. What
carries over: weight reading, the order of passes, parameters, the adapter's shape. Nearer for kernels: `vulkan/shaders/`.

## 3. Tried here: HIP kernels compiled offline [V]

The clang 23 inside Radeon GPU Analyzer 2.15 (already on the machine) compiled three small HIP kernels without an SDK, linked by its `ld.lld`. Not run: no card.

| Target | Object | Instructions in the machine code |
|---|---|---|
| gfx1201, gfx12-generic | yes, 6264 bytes | 4 `v_wmma_f32_16x16x16_fp8_fp8`, 4 `v_wmma_f16_16x16x16_f16`, 1 `v_wmma_i32_16x16x16_iu8` |
| gfx1101, gfx11-generic | yes, 5040 bytes | 4 `v_wmma_f16_16x16x16_f16`, 1 `v_wmma_i32_16x16x16_iu8` |
| gfx1101 with the FP8 builtin; gfx1030 with any | refused | "needs target feature wmma-128b-insts" / "wmma-256b-insts" |

So HIP kernels can be built on this machine without the SDK (the linker has to be called by hand).

## 4. Evidence from the field [F]

- **HIP, shipped to players**: [DLSS-NR on AMD / NeuralHub](https://github.com/danielblnc/DLSS-NR-on-AMD) 0.9.0 (2026-11-18), closed source, "HIP kernels" (since 0.8.0 also Direct3D 12 compute), RDNA 2, 3, 4, Windows 11, Adrenalin
  26.1.1 or later. Its log lists objects for gfx1200, 1201, 1100 to 1102, `gfx11-generic`, `gfx10-3-generic`. It claims 90 to 100 FPS at 1080p on an
  RX 9070 XT with the full model, and publishes no milliseconds for the network.
- **Vulkan, shipped to players**: DLSSNR-AMD, RX 9070 XT, Windows, 1080p: 4.67 ms for the 310.9.16 model. For the 310.8.0 model 7.21 ms with the
  driver's compiler and **5.70 ms with machine code made in advance by Mesa's compiler** (its README; 5.60 ms on Linux). So HIP could help through the compiler, not the instructions, and that project got it inside Vulkan, on one driver version.
- **The same people on both**: [AMDLSS5 2.5.0](https://github.com/Wehaveall/AMDLSS5/releases/tag/v2.5.0) (2026-11-20) dropped its HIP engine for one built on DLSSNR-AMD: network "up to about 60 %
  faster", about 0.5 GB less memory. Another engine, not only another API.
- llama.cpp, same machine, prompt speed HIP / Vulkan: RX 7800 XT on Windows 2152 / 2146 t/s (different builds); R9700 2746 / 1944 without and 1300 / 1864 with flash attention ([discussion](https://github.com/ggml-org/llama.cpp/discussions/15021), 2025-08). Neither API wins in general.

## 5. The cheapest experiment

One owner of an **RX 9070 / 9070 XT on Windows** (else an RX 7800 / 7900) runs the kit that exists, `native/out/kit_amd.zip` (one program, no
install), and sends the file back. Read `fp8`, `fp8edges`, `fp16`, `d3d12*` and the compiler statistics.

- FP8 at 1080p within 8 ms (our target on the development machine; none is set for AMD) and the picture right: close the question.
- Slower, and the driver's statistics show spills or many more instructions than `tools/vulkan/isa.py` does offline: the compiler is the problem. Build **one** HIP kernel (the 1024-channel feed-forward) and time it against its Vulkan twin on that card.
- Vulkan fails outright (shapes not listed, sharing refused): HIP becomes the first option for RDNA3 and 4.

## 6. Unknown

- Any time or picture of ours on any AMD card, in either API; HIP against Vulkan for the same network with equal care (nobody has published it).
- Whether `hiprtc` comes with the driver; whether today's Adrenalin gives RX 6000 a working `amdhip64_7.dll` (the sources disagree).
- The matrix shapes the Windows driver lists on RDNA4: known from DLSSNR-AMD's use of them, not from an AMD document.
