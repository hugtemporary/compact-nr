# Lab, report 2: what the round found (2026-12-27)

A short exploration on the branch `lab`: a scout chose the topics, three tracks and the pilot worked on them, a reviewer who had written none of it read the code.
Point of departure: `1-state.md`. Every number is machine A's (RTX 5060 Laptop, 1920x1080, 60 frames a second); conditions in `measurements/2026-12-27.md`, "Lab round".
**No other card has run any of it.**

## Findings

| # | What | Result | State |
|---|---|---|---|
| 1 | INT8 stages together with the 16-channel ends, on the RTX 30's path | **8.3 to 7.15 ms**. Error against FP16 2.3e-5 to 3.1e-5 on six real sets, a fifth to a quarter of the shipped FP8 path's | Both existed; nobody had timed them together. Off without a `.narrow` file; the user's decision (§O20) |
| 2 | The 16-channel ends cost two to three times the card memory | **1124 to 292 MB on FP8, 927 to about 420 on INT8**; same bytes, same speed | Built and reviewed |
| 3 | Half of the 8 global blocks each frame, the other half from the frame before | Error 4.2e-5 and 1.5e-5 on the two sequences, FP8's is 1.5e-4 and 7.6e-5. Gain at most **0.73 ms of 6.2** (half of a stage measured at 1.45) | Quality study only (`reuse.md`). An unflagged scene cut gives bad frames: needs a detector |
| 4 | The original DLL's control names (`DLSSNR.Style`, `.LocalToneStrength`, ...) | They drive our network live, bit for bit as if the engine were told directly | Built, `NR_NGX_CONTROLS=1`, off by default (`controls.md`) |
| 5 | HIP instead of Vulkan for AMD | Same matrix instructions, no kernel of ours carries over, RDNA2 support uncertain; one project went from HIP to Vulkan | Facts only (`amd-hip.md`): keep Vulkan until an AMD card has answered |
| 6 | LoRA weights | `tools/lora_merge.py` merges them into a checkpoint before the export; refuses what it does not understand | Built, tested on synthetic files; the author's format is unknown (`lora.md`) |

Finding 1 in the gate: **WORSE**, not PASS. seq-004102 is 0.71 codes too dark in bright areas (FP8: 0.27), and one synthetic image of ten has a worst frame at 9.3e-4 (FP8: 3.3e-4).

On the FP8 path the 16-channel ends alone give 6.19 to 5.50 ms, with small padding 5.34.

## What the review changed

It found no wrong picture. Corrected after it: about 60 MB still wasted in finding 2; a `.narrow` file made for FP8 only cost an RTX 30 its INT8 ends and its small memory layout although it was not used;
the NGX layer asked the host for five values at every frame even when switched off; three ways a LoRA file could end in a bare traceback, a needless refusal or a wrong scale; a choice of the self-tuning that left the small memory layout.

## Proposed for `main`

**Merge now**: findings 2, 4 (off), 6, and these reports. Without a `.narrow` file and without the switch, pictures, speed and memory are today's.

**The user decides**
1. The 16-channel ends (§O20). The case is stronger than it was: on an RTX 30 the pair is both faster and closer to FP16 than what an RTX 50 shows today, and the memory argument against it is gone. Look at
   `native/out/examples_lab/` first, then in a game. To ship it, the file has to go into the DLL (not built).
2. `NR_NGX_CONTROLS` on or off. Recommended: off, until a host with real sliders is seen.
3. AMD on Vulkan or HIP. Recommended: Vulkan.

**Next round**: finding 3 in the engine. If it holds and the gains add, FP8 would come to about 4.8 ms with the narrow ends (computed: 6.2 - 0.7 - 0.7), and it is the only new lever seen that helps every card, AMD included.

**What matters more than any of these**: results from other cards. An RTX 30 for INT8, an RTX 20 for the bar of 8 ms (§D30), one AMD card.

## Tried by nobody, or not checked

- Finding 3 on top of FP8 or INT8, in motion by eye, at night or indoors. Findings 1 and 4 in a game.
- Finding 1 with real `sm_80` code: machine A runs the `sm_120` image.
