# The Vulkan backend

`vulkan/`: the network of MODEL as Vulkan compute shaders, for every card CUDA does not run on; AMD RDNA 2, 3 and 4 are the
target (DECISIONS §D26, §D54). On NVIDIA cards the CUDA engine stays (NATIVE). **It has never run on an AMD card**: what is
known comes from an NVIDIA card, an Intel one, and AMD's shader compiler run offline (§V6). First measurements and the
reasons behind the design: `docs/reports/round5/amd.md`.

## V1. Files

| Path | What it is |
|---|---|
| `src/vk.*` | The Vulkan loader bound at run time, a device and its queue, what the driver offers |
| `src/weights.*` | The weight file, as the CUDA engine reads it (both forms, or the resource inside the DLL) |
| `src/network.*` | Weight layouts, the list of passes, memory, submission, the parameters (MODEL §M9) and half resolution |
| `src/backend.*` | The choice of a path (§V2) and its self-check |
| `src/adapter.*`, `src/route.cpp` | The Direct3D 12 entries of the engine's adapter (INTEGRATION §I15) and the routing by adapter |
| `src/api.*` | The same network on pictures in host memory: the tools' and the testers' interface |
| `shaders/`, `shaders.py` | GLSL templates with compile-time loops, and the generator that makes `out/shaders.inc` |
| `test/card_test.cpp` | `vulkan_card_test.exe`, the testers' program |
| `build.ps1` | `out/nr_vulkan.dll` (the backend alone); `-Objects`, for the product DLL; `-CardTest -Weights <file>` |

`ngx\build.ps1 -OneFile` links it into the product DLL (`-NoVulkan` leaves it out). An NVIDIA adapter then gets the CUDA engine,
any other the Vulkan backend; the DLL imports nothing of either. It needs glslang and the Vulkan headers, which OpenDLSS's
`fetch_tools.ps1` brings (REFERENCES §R1), and no SDK.

## V2. Paths

Chosen at creation from what the driver lists, never from the card's name; one that cannot be made gives way to the next.

| Path | Needs | Meant for |
|---|---|---|
| FP8 E4M3 matrices | 16x16x16 E4M3 with an FP32 sum, and the FP16 matrices below | RDNA4 |
| FP16 matrices | 16x16x16 FP16 with an FP16 or FP32 sum, whole subgroups of a chosen size | RDNA3 |
| plain | Vulkan 1.3 with FP16 arithmetic and storage | RDNA2, and everybody's last |

- **Self-check.** Before a matrix path is used it runs two frames of a built-in picture, and so does the plain path; too large a
  difference (MSE 1e-4 for FP16, 2e-3 for FP8) sends the engine to the next path. Once per process and card, about 1.5 s here.
- On the FP8 path the lift, the head, the depthwise convolutions and the products between the levels are FP16.
- NVIDIA lists E4M3 with K = 32 only: a build of the FP8 shaders for that shape, and one that does the arithmetic of K = 16 on FP16
  matrices with rounded operands (`matrix8-emulated`), exist to check the FP8 path without its card.

## V3. How it is laid out

- **Activations** are FP16 in blocks of 4 x 4 pixels, the blocks row by row. Sixteen consecutive rows of a matrix are a block, an
  8 x 8 attention window is four blocks in the order of the model's bias, and every shift of the model is a whole block.
- **Plain shaders**: one pixel per invocation, everything in registers. The weights of a workgroup are the same for all its
  invocations, which AMD's compiler turns into scalar loads; outputs of one step of K lie together in rows of 64 bytes.
- **Matrix shaders**: a workgroup is one subgroup and owns a block. Weights lie in fragments of 16 outputs x K. What needs
  coordinates inside a matrix goes through shared memory, since the order of its elements is the driver's own.
- The passes are recorded once; a frame adds its own 112 bytes and the gains that changed. Up to three frames are on their way.
- **Direct3D 12**: the shared resources are buffers, buffers in shared heaps or textures, whichever the driver takes first; the
  fences are imported as timeline semaphores.

## V4. Rules for its shaders

- No conversion of a whole matrix from FP32 to E4M3: AMD's compiler drops most of its elements (§V6). By way of FP16.
- Loops over matrices are unrolled by the generator: an array of matrices indexed by a loop variable may end in memory.
- Two elements at a time in element-wise work: one packed instruction on AMD.
- After a change: `tools/vulkan/check.py` for the picture, `tools/vulkan/isa.py` for what AMD's compiler makes of it.

## V5. Switches

| Variable | Effect |
|---|---|
| `NR_BACKEND=vulkan` or `cuda` | Forces the engine in the product DLL |
| `NR_VK_PATH=plain`, `matrix16`, `matrix8`, `matrix8-emulated` | That path only |
| `NR_VK_SUBGROUP=32` or `64` | The subgroup size. By default 32 for AMD's matrix shaders, else the driver's |
| `NR_VK_EDGES=fp16` | FP8 path with its six 32-channel blocks in FP16: 10 to 15 times closer to the FP16 picture |
| `NR_RESOLUTION=half` | As in the CUDA engine (NATIVE §N17) |
| `NR_VK_SHARE=buffer`, `heap`, `texture`; `NR_VK_QUEUE=graphics`; `NR_VK_DEVICE=n` | The way of sharing; the queue; the device, without Direct3D |
| `NR_VK_CHECK=0`, `NR_VK_FAULT=<family>` | No self-check; a family whose self-check fails (tests) |
| `NR_VK_VALIDATE=1`, `NR_VK_PROFILE=1`, `NR_VK_STATS=1` | The validation layer; the time of every pass; the driver's shader statistics |

It writes into the engine's log file (NATIVE §N14): the card with everything its driver offers, each path tried, the choice.

## V6. Checking it

| Tool | What it does |
|---|---|
| `tools/vulkan/refs.py`, `check.py` | The CUDA engine's pictures on the gate's sets, and the backend's distance from them; timing and pass times |
| `tools/vulkan/stress.py` | Sizes, parameters, live changes, bad vectors, creation and release |
| `tools/vulkan/isa.py` | The shaders through AMD's compiler (Radeon GPU Analyzer, offline): registers, spills, instructions |
| `vulkan_card_test.exe` | A tester's card: `sh tools/make_kit.sh --amd`; `tools/vulkan/expected.py` remakes its reference |
| `ngx/test/test_host.cpp` with `NR_TEST_VENDOR=8086` or `1002` | The NGX layer on another vendor's adapter |

A timing on an NVIDIA card says nothing about an AMD one. What the kit's file is to answer: `docs/reports/round5/amd.md`, section 7.
