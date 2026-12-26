# Lab, report 1: the original brief against what exists (2026-12-27)

Branch `lab`, from `main` at f9335fd. The brief is the model author's, in a set of messages the user passed on (paraphrased here, §D24). "nr-dropin" is
the other implementation of the same model (REFERENCES §R6). Status words: **done**, **partly**, **missing**, **differs** (built another way, on purpose).

## Point by point

| # | The brief | State | What exists, and the gap |
|---|---|---|---|
| 1 | Take nr-dropin, remove Vulkan, use the author's CUDA + C++ structure | **differs, same result** | The author's CUDA engine is the base and nr-dropin's kernels run inside it (`NR_PTX=255`: its whole FP16 path; `NR_PTX8`: two FP8 stages). No Vulkan on an NVIDIA card (§D28) |
| 2 | One DLL, two modes: FP16 for SM75 up to SM89, FP8 from SM89 | **done, and more** | Chosen from the card at creation. An RTX 30 also gets INT8 products by stage (§D57). Four images in one file |
| 3 | No Vulkan dependency; CUDA, CUDA streams, simulated NGX functions | **done on NVIDIA, differs for AMD** | The product DLL imports `d3d12.dll` and `KERNEL32.dll` only (read from the file today); 55 NGX exports. But it carries a Vulkan backend, loaded at run time on other vendors' cards (§D56) |
| 4 | Keep nr-dropin's kernels rather than the autotuner's; benchmark at 1080p | **differs, by measurement** | On this machine ours are faster on every path (6.1 / 12.1 / 17.4 ms against 8.3 / 13.6 / 20.4, ledger 2026-12-24). **On the only RTX 20 tested it is the other way round**: 10.24 ms for ours, 9.24 for nr-dropin, 8.70 tuned |
| 5 | A kernel good on one card may be bad on another: test on several machines | **the weakest point** | Kernels were tuned on one laptop RTX 5060. One RTX 2080 Ti and one RTX 3060 have timed older builds; no RTX 40 and no AMD card has run anything. The tuner exists and no foreign card has run it |
| 6 | Place the network at the very end, before the interface; before frame generation, probably | **done** | The loader takes the finished 8-bit picture before the interface; generated frames are left alone (INTEGRATION §I20) |
| 7 | AMD: C++ and AMD's counterpart of CUDA, no Vulkan backend | **differs** | The AMD backend is Vulkan compute, never run on an AMD card. AMD's counterpart is HIP. The author's first brief pointed at a Vulkan project for AMD, so the two briefs disagree; §D26, §D54 and §D56 followed the first |
| 8 | Put the new fine-tuned checkpoint in | **partly** | The engine runs it (exported, calibrated for FP8). The shipped weights are still `e2e_distill_0007000`; the choice waits for blind votes (§D54) |
| 9 | Control vectors changeable at run time **the way hosts drive the original DLL** | **missing for the original's names** | The controls are live through `nr_set_params`, `CompactNR.*` and the loader's panel. **`DLSSNR.Style`, `.LocalToneStrength`, `.LocalStructureStrength`, `.SkinStructureStrength` and `.UseAutoMask`, which hosts send, are ignored** (`ngx/src/ngx_abi.h`): a deliberate choice, since hosts send values meant for NVIDIA's network. An existing host therefore moves the intensity and nothing else |
| 10 | Training scripts and LoRA weights in a folder people can use | **waits for the author** | Nothing here takes a LoRA. Merging one into the weights before the export would need no kernel |

## Timings today

RTX 5060 Laptop, driver 621.47, 1920x1080, `ngx/out/onefile_model/nvngx_dlssnr.dll` (merged weights inside), the frame on the card, `ab.py --fps 0,60 25`, medians:

| Path | Back to back | 60 frames a second |
|---|---|---|
| FP8 (RTX 40, 50) | 6.749 ms | 6.185 ms |
| FP16 `m16n8k16` with INT8 stages (RTX 30) | 8.996 ms | 8.216 ms |
| FP16 `m16n8k16` | 11.909 ms | 11.030 ms |

The target of 8 ms (§D14) is met on this machine by the FP8 path. The INT8 row is this card's, not an RTX 30's.

## To correct, add, remove

**Correct**
1. The original's control parameters (row 9): the one point of the brief the DLL plainly does not meet.
2. The RTX 20 gap (row 4): only a Turing card can close it; what can be prepared here is limited.

**Add**
3. Results from other cards (row 5): RTX 20, 30, 40, one AMD per generation. The kits exist; nobody has sent anything back since INT8.
4. A LoRA merge step in front of the export, so that row 10 has a place to land.

**Remove, or decide to keep**
5. Vulkan for AMD against HIP (row 7): needs facts first: does HIP come with the Windows display driver, does it reach RDNA 2, 3 and 4, can it share Direct3D 12 memory.
6. Paths kept only for comparison (NATIVE §N19 marks them "old"): weight in the DLL and in the head.

**For the user**: the checkpoint votes, the 16-channel ends (§O20), small padding (§O29), then row 7 once the facts are in.
