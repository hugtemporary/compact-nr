# Decisions and open questions

Append only. A reversed decision keeps its entry and gains a "replaced by" line.

## Decisions

Decisions D1 to D10 come from the model author's messages in `Context.txt`. They are undated there; they were
recorded here on 2026-12-22.

### D1. The deliverable is a drop-in DLL
The end user replaces the DLSS 5 DLL with ours. The host is not expected to change. Check how an existing host
calls the DLL and match it.

### D2. Four variants
V1 and V2 for NVIDIA, V1 and V2 for AMD, selected from the device (ARCHITECTURE §A3).

### D3. PTX kernels are modified, not replaced
Replacing the attention kernel and leaving DWConv unfused gave 90 ms. The fast path stays PTX (KERNELS §K1).

### D4. FP16 accumulation is the primary path in both NVIDIA variants
V1: `m16n8k32 … f16.e4m3.e4m3.f16`. V2: `m16n8k8` on SM75 and `m16n8k16` on SM80–87, all f16. This replaces an
earlier instruction to use the f32-accumulating E4M3 form, which stays as a fallback (KERNELS §K2).

### D5. V1 is FP8 end to end, including DWConv
No FP32 DWConv. FP8 convolution on SM89 runs on tensor cores as MMAs accumulating in FP16.

### D6. No FMA stop-gap
Use the MMA form from the start. A different instruction means a different memory layout and rework later.

### D7. Default intensity 1.0 is divisor 2, tunable 0.0 to 2.0 — the default replaced by D47
Intensity 0.5 is divisor 4; intensity 2.0 is divisor 1 (MODEL §M4).

### D8. Throughput over exactness
Do not try to match numerical precision exactly. Output MSE around 0.01 is fine, with frames checked by eye.

### D9. DWConv implementation is chosen by benchmark
Toeplitz MMA against vectorised FP16 on CUDA cores; lowest real latency wins, packing included (KERNELS §K4).

### D10. V1 needs QAT, V2 does not
QAT is set up for the E4M3 MMA instruction. V2 runs the FP16 checkpoint as trained.

### D11. Everything in the repository is in English (2026-12-22, user)

### D12. First integration target is LarpMoreBetter 0.8.1 (2026-12-22, user)
The build in `Documents\GTAVI\LarpMoreBetter-0.8.1` (INTEGRATION §I1).

### D14. The performance target is 8 ms at 1080p on the user's RTX 5060 Laptop GPU (2026-12-22, user)
The unmodified OpenDLSS engine runs NVIDIA's 71-block model at 20.3 ms on that machine, so the target is 2.5
times faster than the reference network on the reference engine.

### D15. `native/` is the SM75 engine; SM75 is its ceiling (2026-12-22, model author)
See NATIVE §N4. Narrowed by D16: the ceiling now applies to the SM75 image, not to the whole DLL.

### D16. `native/` builds one DLL with an image per architecture (2026-12-22, user)
The user asked for the code to be adapted to their card (RTX 5060, SM 12.0) instead of running SM75 code on it.
`native/build.ps1` now compiles the same source for `compute_75`, `compute_80`, `compute_89` and `compute_120`;
the CUDA runtime picks the newest image the card can run. The `compute_75` image still contains nothing newer
than Turing (it would not assemble otherwise), so D15 holds for RTX 20. `build.ps1 -Sm75Only` builds the
SM75-only DLL as before. The SM80+ images use `m16n8k16` FP16 (KERNELS §K2). See NATIVE §N8.

### D17. V1 on the user's card: FP8 E4M3 blocks, with three measured departures (2026-12-22)
On SM89 and newer the DWConv model runs its 32 to 512 channel blocks with
`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` (NATIVE §N9). The checkpoint has no QAT, so three things
were decided by measurement on real frames, each reversible by an environment variable:
1. Weights carry one power-of-two scale per tensor; raw E4M3 would make half of them subnormal.
2. `first`, `encoder.0.*` and `decoder.0.*` use two E4M3 terms per weight (two MMAs): one term there costs an MSE
   of 1.1e-3 against FP16, two cost 3.0e-4 (`NR_FP8_TERMS`).
3. The state of the 32-channel levels is FP16; from 64 channels up it is E4M3 (answers §O6).
Not FP8 yet: lift, head, the `down`/`up` linears, the 1024-channel global blocks, and the two inner products of
window attention. QAT by the model's author (D10) would remove the need for 2 and probably 3.
Sign-off (2026-12-22, user): the default setting's output, one to three codes darker than FP16 on average, was
checked by eye on the example frames and accepted (QUANTIZATION §Q5). `NR_FP8_MIN=64` stays an option, not the
default.

### D18. V1 after the swarm round: who owns what, and the quantization choices (2026-12-22)
Five stage tracks were merged into `native/` (NATIVE §N10); V1 runs at 10.7 ms at 1080p on the user's card. Decided
at the merge, each by measurement and each reversible by an environment variable:
1. The passes at 32 channels (lift, poolings, merges, head) are stages of the one-pass block kernels
   (`onepass32.cuh`). The competing folds into the two-pass kernels are not in the tree (23.3 ms against 25.5 ms
   for the two tracks alone).
2. The global blocks run in E4M3 on SM89+, which completes D5 for the network's blocks; their residual state stays
   FP16. Their weights are rounded with a per-channel calibration of the layer inputs, read from `<weights>.gcal`
   next to the model file; without the file the rounding error is diffused along each row. The file is derived
   from calibration frames and stays out of git like the weights (CONVENTIONS §C2).
3. The down and up linears run on `m16n8k32` with two-term weights at every level; lift and head use two-term
   operands. This supersedes the "Not FP8 yet" list of D17, except for the `sm_75` and `sm_80` images.
4. History and warped history are four halves per pixel, validity in the fourth.
5. Terms at 32 channels: one for `expand`, two for `contract`, `value` and `project` in `first`, `encoder.0.*` and
   `decoder.0.*`; `last` stays one term (D17 item 2, refined).
Quality: MSE 1.9e-4 to 3.5e-4 against FP16 on the six example frames (3.0e-4 at worst before), mean shift −1.3 to
−3.5 codes. The example frames in `native/out/examples_swarm/` are for the user's check by eye; that sign-off is
still open for this state.

### D19. V1 after the second round: calibrated one-term weights, and who owns the down and up linears (2026-12-22)
Four tracks were merged into `native/` (NATIVE §N11); V1 runs at 7.95 ms at 1080p on the user's card, 0.05 ms
under the target of D14. Decided at the merge, each by measurement and each reversible by an environment variable:
1. The block weights are rounded with a calibration of each layer's input (GPTQ) and read from
   `<weights>.qcal` next to the model file; with it every block runs one E4M3 term per weight. This replaces
   item 2 of D17 and item 5 of D18 (two terms in `first`, `encoder.0.*`, `decoder.0.*`) and, for the global
   blocks, the `.gcal` rounding of D18 item 2. Without the file the engine falls back to those by itself
   (8.27 ms). The file is derived from 64 calibration frames, belongs to one model file and stays out of git
   (CONVENTIONS §C2); `tools/qcal/` produces it.
2. The down and up linears keep two-term weights and the model's own values (not calibrated): from 64 channels
   up they are stages of the window, DWConv and global kernels, which exist with two terms only. One term there
   (the `quant` track's proposal) costs 0.18 ms more than it saves until those kernels have a one-term form.
3. Where two tracks built the same linear, the faster form runs and the other is its fallback: folds in the pair
   kernel and `dw_g` at levels 0 to 3, the global track's dense kernel at the 1024 boundary.
4. The full-resolution skip from `first` to `last` is stored as E4M3 bytes: 0.07 ms for 2e-6 to 9e-6 of MSE
   (D8: throughput first). `NR_ONEPASS_SKIP8=0` restores FP16. This departs from item 3 of D17 for that one field.
5. The one-pass kernels run 72 rows per CTA: a measurement on this card (0.10 ms at 1080p), not a rule.
6. The least-squares refit of the `quant` track is not used: it removes the mean shift on game footage and
   costs up to 9.1e-4 on synthetic patterns.
Quality: MSE 8.7e-5 to 2.3e-4 against FP16 on the six example frames (1.9e-4 to 3.5e-4 before), mean shift −0.4
to −2.0 codes (−1.3 to −3.5 before); lower than before on all 22 images checked, none of which was calibrated on.
The example frames in `native/out/examples_round2/` are for the user's check by eye; that sign-off is open for
this state, as it still is for D18's.

### D20. First in-game route: LarpMoreBetter loads the engine directly, at the present (2026-12-22, user's request)
The user asked to try the engine in game in LarpMoreBetter. Taken: route d of INTEGRATION §I5, as built in
INTEGRATION §I9: a LarpMoreBetter built from source (`third_party/larp-more-better`, branch `compact-nr-direct`)
loads `compact_nr.dll` and drives its `nr_d3d12_*` adapter; opt-in by `LARP_COMPACT_NR=1`; deployed into a copy
of the install (§I10). Decided with it:
1. No NGX, no signature and no registry change on this route. D1 (the drop-in DLL) stays the goal and is not
   advanced by this: routes a to c of §I5 are where they were.
2. The pass runs at the present on the title's 8-bit picture without its interface, not inside the upscaler
   dispatch where the host's own DLSS 5 path runs: the network is trained on display-referred pictures.
3. The engine DLL and its adapter ABI were not changed. The host pays two extra full-frame copies a frame for the
   adapter's legacy barriers (§I9); folding them away is an adapter change for later.
4. Motion vectors are given with the DLSS convention's sign and `vectors_scale / render size` (§I9), on by
   default.
5. The shader cache is shared with the user's install, because the disk could not hold a copy (§I10).
Measured in game (ledger): 8.2 ms of network a frame at 1080p; 36.3 to 27.1 fps where the card limits.

### D21. The in-game diagnosis is closed: the mosaic is the title's, the network is faithful (2026-12-22, user)
The user checked the canal with the network off, their own settings (DLSS quality, frame generation 2x,
reflections high): the mosaic in the water reflections is there without the network
(`native/out/examples_ingame/user_report/normal-play-fg2x-canal-network-OFF.png`). With the evidence of
INTEGRATION §I13 (on captured in-game sequences the engine equals the PyTorch reference, MSE 5e-7 in FP16, and the
FP8 path is 7e-5 to 3e-4 from FP16; the network adds 13 to 19 % of fine grain and +5 to +7 codes), the user's
decision: stop the diagnosis here and go on with the work on the network. Answers §O17. Left as they are, by that
decision: what frame generation does to the network's picture was not measured; the brightening is the model's
own and whether to lower it (MODEL §M4, no intensity field in `NrFrame`) is undecided. The user has not said the
in-game picture is accepted as final.

### D22. The direct route stays the LarpMoreBetter product; the NGX route is not pursued for it (2026-12-22, user)
After the `ngx` track of round 3 (INTEGRATION §I14): the installed NGX core refuses our unsigned
`nvngx_dlssnr.dll` (measured, driver 621.47), a plain feature DLL can only show the network one frame late, and
LarpMoreBetter's NGX path hands a scene-linear picture. The user's decision: keep the direct route (§D20,
INTEGRATION §I9). Not done, and not to be done without a new decision: the registry signature override, another
run of `core_probe.exe`, the NGX metadata strings in the version resource, the in-list launch layer (NVAPI). The
DLL built in `ngx/` is kept for a host that loads a feature DLL itself.

Addition, same day (user, relaying the model's author): the signature is to be avoided the way Vodka's "openNR"
path does it, the host loading `nvngx_dlssnr.dll` itself and calling its exports, our DLL answering the rest with
boilerplate. In Vodka the host's hash check of the file will be turned off. **To do after the round-3
integration: add the same direct-load path to our LarpMoreBetter branch** (the host loads `nvngx_dlssnr.dll`,
makes the five calls, hands an 8-bit picture and its queue), so one DLL serves both hosts. The direct route of
§I9 stays until that path is measured against it.

### D23. Round 3: speed changes that cost quality stay off (2026-12-22, user)
The one-term down and up linears of the `midwin` track (0.04 to 0.06 ms; gate at the limit or WORSE) and the
one-term head state of the `n32` track (0.03 ms; 0.5 % more MSE) are in the code and off by default. The user:
a gain that small is not worth a loss of quality. They may be reopened with numbers if the 8 ms target ends up
depending on a few hundredths. Quality is judged by the gate of QUANTIZATION §Q8, which replaces the "MSE around
0.01" test of §Q5. The default intensity stays 1.0 until the user picks one (MODEL §M4). V2 (SM75) gets none of
the round's speed gains; porting them is deferred by the user.

### D24. The repository: public, GPL v3, third-party code as patches (2026-12-23, user)
- The repository is public and holds this project's own work and the docs, under GPL v3. No weights, dataset,
  game file or NVIDIA binary (R8), and **not the model author's material**: `Context.txt`, the author's messages
  and archives and `tools/reference/model_compact_te.py` stay local and ignored.
- **The engine**: the author's files are not tracked. `native/` tracks the files that are this project's, and
  `native/patches/engine.patch` carries the changes to the author's 14 files against the author's archive
  (`sm75_mixed_int8_phase2.zip`, SHA-256 in `tools/engine_patch.py`), which whoever builds brings. `apply`
  rebuilds the sources byte for byte (checked from an export of the tracked files).
- **LarpMoreBetter** is not vendored: `host/larp-more-better/patches/` against v0.8.1 (`82a3657`), with scripts
  that clone, patch, build and deploy. Checked: the patch applies to a clean checkout and gives the working tree.
- `AGENTS.md` is the tracked entry point; a local `CLAUDE.md` only points to it and is ignored.
- The rounds' scratch (`swarm/`) is gone; the reports are in `docs/reports/`, the NGX DLL in `ngx/`, the timing
  tool in `tools/bench/`, the GPU lock in `tools/gpu.sh`. The program that loaded NVIDIA's NGX core
  (`core_probe`) was not kept.
- In the host, the network can be switched off and on and its intensity set from F10 (INTEGRATION §I16); both
  are session settings, not saved.

### D25. Round v2: V2 runs FP16 kernels of ours in every stage, cuBLAS nowhere (2026-12-23, integrator; the user may reverse the last point)
- The FP16 path (V2: the `sm_75` and `sm_80` images, and `NR_FP16=1`) runs the kernels of NATIVE §N13 by default:
  `onepass32_f16.cuh`, `mid16.cuh`, `global16.cuh`. `NR_V2=0` is the path of before, bit for bit.
- Where two tracks took the same pass (the down and up linears of levels 0 to 3), the folds into the window and
  DWConv kernels run; the dense form runs only where a fold is switched off.
- **The global kernels stay on in the `sm_75` image although they gain nothing there on the development card**
  (−0.13 ms at 1080p, +0.29 ms at 720p, SM75-only DLL on the RTX 5060). Reasons: on that card cuBLAS runs
  Blackwell `m16n8k16` kernels inside the SM75-only DLL, which a Turing card cannot; with `m16n8k16` on both sides
  the kernels win 1.95 ms at 1080p and 0.55 ms at 720p; R1 asks for no cuBLAS. This rests on reasoning, not on a
  Turing measurement: `NR_G16=0` against the default is the first thing to run on a real RTX 20.
- V2 stays FP16 end to end (R3). INT8 for V2 ("to be tried" in the table of AGENTS §1) was not part of the round.

### D26. AMD target: RDNA 2, 3 and 4 (2026-12-23, user)
Our build is to support RDNA4 (RX 9000), RDNA3 (RX 7000) and RDNA2 (RX 6000) in time. This makes D2 precise: V1 AMD
is RDNA4, V2 AMD is RDNA3 and RDNA2 (it read "older RDNA" until now). RDNA1 and older are not in the target.
It is a long-term goal: nothing is started, the order of work does not change (AGENTS §5), and no time per frame is
set for AMD. What each generation needs is in KERNELS §K8; test hardware is §O13.

### D27. Round 4: only bit-identical changes are on by default (2026-12-24, integrator; the user may reverse)
- The merge of `flow`, `edges`, `half`, `mid` and `global` is the engine (NATIVE §N15). It gives the picture of before, bit for bit.
- `level_e4` runs at 512 channels only (`NR_LEVEL=8`): at 256 it is slower in the merged frame. Its CTAs wait for each other; kept for 0.07
  to 0.10 ms because the launch is cooperative and a watchdog releases it. `NR_LEVEL=0` if it ever misbehaves.
- `prune` is not merged: it changes the network (§O20). `quant`'s retrained files failed the gate and are dropped.

### D28. The merge with nr-dropin happens in this repository, on the CUDA engine (2026-12-24, user)
nr-dropin (REFERENCES §R6) is the other implementation of the same compact model: one `nvngx_dlssnr.dll` whose engine is
Vulkan and whose NVIDIA kernels are PTX text started with `VK_NV_cuda_kernel_launch`. The user wants one project with the
kernels of both, in this engine's architecture (CUDA, not Vulkan), and its autotuner.
- **No new repository.** This one is adapted, on the branch `merge-nr-dropin` (from `round4-fp8`). nr-dropin is MIT and this
  repository GPL v3, so its code can come here with its notices and the merged engine cannot go back into its package; and the
  ledger, the gate, the replay and both hosts stay.
- **Its kernels run under the CUDA driver.** They are PTX text from Python generators; the same text loads with
  `cuModuleLoadDataEx` and starts with `cuLaunchKernel` (checked: same results, same time, ledger 2026-12-24). The generators are
  the source (R1), the generated PTX is build output (CONVENTIONS §C2).
- **What is tracked** (user: "the sources may stay in the repository; put what is needed, as clean as possible"):
  `vendor/nr-dropin/`, written by `tools/vendor_nr_dropin.py` from the developer package of 2026-12-23 and the autotuner
  archive, both named by SHA-256: the kernel generators, the autotuner, the weight-pack loader, the licences. Not taken: the
  Vulkan engine, the shaders, the test programs, every binary; they stay in the archive (`third_party/nr-dropin/`, untracked).
- **Both kernel families stay.** Which one runs a stage on which card is decided by measurement, in the end by the autotuner.
- **Both sets of FP8 weights are supported**: the original model with calibrated rounding, and nr-dropin's `qat_v5_step100`
  (§O21). `tools/dropin_pack.py` turns a pack into this engine's weights file.
- **Options, off by default**: half resolution and small padding, as nr-dropin has them.
- **The 16-channel network (§O20) is not part of the merge**; it can follow if the user wants it.
- **Tests in game go through the Vodka fork** (nr-dropin's HOST package, INTEGRATION §I17). The patched LarpMoreBetter stays
  the second host.
- The model author's material and the weights stay out of git as before (§D24, R8).

Order of work, each step closed by a ledger row and the gate:
0. Both engines on the same card (done 2026-12-24, below).
1. The import (done): `vendor/nr-dropin/`, `tools/ptx/` (generate, assemble, start under CUDA).
2. A PTX module loader in the engine, kernels embedded at build time.
3. nr-dropin's weight packs read by the engine (done as a converter, `tools/dropin_pack.py`; its read-order copies and the
   256-byte alignment come with the kernels that need them).
4. Its paths as plans of this engine, `ptx_v2_k8` first (it has the Turing measurements and the autotuner), then `ptx_v2`,
   then `ptx_v1`.
5. Stage by stage, where the formats between kernels agree: the faster family per stage and per card.
6. The autotuner: its SM75 search as it is, then wider coverage and launch geometry, then FP8 with a result cache per card;
   this engine's own kernels enter as compile-time variants.
7. Small padding, half resolution, the fallback chain, a self-test.
8. One `nvngx_dlssnr.dll` to drop in: engine and NGX exports together, static CUDA runtime, no cuBLAS.
9. AMD later; nr-dropin's cooperative-matrix shaders stay a reference.

State after the swarm of 2026-12-24 (NATIVE §N17): 2 done (D33); 3 done for the stages that run; 4 not started; 5 started
(two stages of the FP16 path behind `NR_PTX`); 6 done as a plan file and two tuners (D35), not yet run on a Turing card;
7 done (D36); 8 done in a test host (D37), not in a game.
State after merge swarm 2 of 2026-12-25 (NATIVE §N18): **4 done for both FP16 paths** (`NR_PTX=255`, D38) and started for the FP8
path (two stages, `NR_PTX8`, D39); 5 measured on machine A for every stage of the FP16 path: no stage goes to nr-dropin's
kernels there; a Turing card has not answered yet. 9 not started.

**What step 0 says** (machine A, 1080p, one session; `docs/measurements/2026-12-24.md`): nr-dropin 8.3 / 13.6 / 20.4 ms
(FP8 / FP16 k16 / FP16 k8, with its preprocess and postprocess), this engine 6.1 / 12.1 / 17.4 ms. Per level this engine is
ahead everywhere in FP8; in FP16 nr-dropin is ahead at 512 channels (0.08 to 0.15 ms) and twice as fast in the preprocess and
postprocess (0.27 to 0.30 ms). nr-dropin's published 3.5 and 5.8 ms are an RTX 5070's. So on this card steps 4 and 5 can win
little in FP8; what the merge brings first is the Turing side (never measured for this engine, §O22), the autotuner, the
FP8-trained weights and the options. The order above stands; the FP16 preprocess and postprocess of this engine are a find
of their own (0.3 ms, this engine's FP8 techniques, no kernel of nr-dropin needed).

### D29. FP8 weights: the calibrated rounding of the original model stays the default; nr-dropin's FP8-trained weights are supported (2026-12-24, left to the integrator by the user)
The model's author: "PTQ or QAT is fine, it'll throw hissyfits about it but you just force fp8 throughout with fp16 accum".
The user could not tell the stills apart with confidence and left the choice. Decided on the measurements of §O21:
- **Default: the original model with its `.qcal` and `.gcal`**, as before. In the two game sequences with history, which is
  what the engine is for, it is 1.8 to 2.1 times closer to the FP16 output and within 0.1 to 0.3 code of its brightness; the
  FP8-trained weights are 1.5 to 1.9 codes brighter there, on top of the model's own brightening of 5 to 7 codes, whose
  strength is still undecided (MODEL §M4).
- **`qat_v5_step100` runs as a second weights file**, at the same speed and with no switch: `tools/dropin_pack.py` writes it
  with a `.qcal` that holds no tensor, only the term counts. It has less extra grain and less error flicker, and it needs no
  calibration files, which matters for whoever has nr-dropin's pack and not our 220 MB `.qcal`. A tester's V1 run may use it.
- FP8 throughout with FP16 accumulation is what both do (R3); nothing changes there.
To revisit if the brightness of the FP8-trained weights is corrected (a `.gcal` for them, or a bias in the head), or when the
user sees a difference in game.

### D30. The FP16 path has to match what the tester reached with nr-dropin on his RTX 2080 Ti (2026-12-24, user)
"With the autotuner and the most recent other build he had reached 8 ms; he has to get that back with our build." The number
on record is 8.70 ms (nr-dropin `ptx_v2_k8`, its autotuner's plan, `padding = small`, driver 610.88); the logs are not at
hand. So the bar for the SM75 image on that card is **about 8 ms at 1080p with small padding**, and the comparison is made
with the same padding on both sides. What exists for it: `NR_PADDING=small` in this engine (D28's option), and a kit that
needs no toolkit (`native/out/kit_rtx20.zip`: the SM75-only DLL, `tools/bench/card.py`, `tools/dropin_pack.py`), which
reports the frame, the variants only a Turing card can decide, and every kernel's time (§O22). Nothing can be claimed
about that card until its `card_result.txt` is back.

### D31. The FP16 path gets the FP8 path's techniques after the merge, not during it (2026-12-24, user) — replaced by D32 the same day
"I was thinking of improving FP16 by adapting what we did for FP8, but later, when the big merge is done." So the 0.3 ms of
the FP16 preprocess and postprocess (NATIVE §N16), the bands of `flow.cuh` for the V2 graph and the like wait. What a Turing
card's result demands to reach D30's bar is not covered by this: that is part of the merge.

### D32. The FP16 path is improved during the merge after all (2026-12-24, user; replaces D31)
"I changed my mind, we can improve FP16 during it." It becomes a track of the merge (`T8` of
`docs/reports/merge/handoff.md`), which serves D30's bar directly: the FP8 path's techniques on the FP16 kernels, cheapest
first (the 16-byte feature pixel and the compose inside the last block, then two half-resolution blocks in one kernel, then
the bands of `flow.cuh`), re-ordered by what a Turing card's node table shows. Two limits to keep in mind: the path is bound
by the tensor cores (`m16n8k8` does a quarter of the work of an E4M3 instruction), so the gains are percents, not a factor;
and nothing measured on machine A proves a gain on a Turing card, so each step goes to the tester's card with the kit.

### D33. nr-dropin's kernels are embedded as PTX text; a stage on them is a bit of `NR_PTX`, off by default (2026-12-24, track `t1` on its measurements; the default by the integrator)
Steps 2 and 3 of D28, and the start of step 5. The DLL carries the generators' text unchanged (R1) and the driver compiles
it at creation: 18 ms for 11 kernels with the driver's cache warm, 1.8 s the first time on a machine, against 9 to 26 ms for
assembled modules, which would be one image per architecture family and none for a card newer than the toolkit. The build
needs Python. Which family runs a stage is decided by measurement, per card: on machine A nr-dropin's global stage loses to
ours (+0.23 ms on the `m16n8k16` frame, +1.2 to +1.4 ms with `m16n8k8`) and its 512-channel level wins (0.07 to 0.23 ms in
the joined frame). **Off by default**: its output is within the FP16 tolerance of PyTorch (max 1 code, MSE 4.0e-7 to 4.8e-7)
but not the bytes of the default path, which is D23's rule for a default; the tester's card decides whether a stage goes on
there (O22). NATIVE §N17.

### D34. The FP16 path's 16-byte feature pixel, compose inside the last block and bands of rows are on by default (2026-12-24, track `t8`; the bands' default by the integrator)
D32's first and third steps. Both are bit-identical to the FP16 output of before (full gate, six sizes on the SM75-only
build, the race checker `tools/verify16` at four sizes) and together take 1.0 to 1.1 ms off the `m16n8k16` frame and 1.4 to
1.5 ms off the SM75-only DLL's on machine A. The bands (`NR_V2_FLOW=6`) were handed over off; they are on because they keep
the picture, are faster on the whole frame on both builds, and need no more CTAs per SM or shared memory of any kernel, so
nothing in them can fail to fit a Turing SM. **What a Turing card makes of them is not measured**: the kit times `flow0`
against the default first, and `NR_V2_FLOW=0` or a plan line turns them off without a build. D32's second step (two
half-resolution blocks in one kernel) was dropped by its bound: 0.18 ms at most here, and one CTA of four warps on a Turing SM.

### D35. The autotuner is a plan file the engine reads, and a plan cannot change the picture (2026-12-24, track `t3`)
Step 6 of D28. `compact_nr.plan` beside the DLL sets tuning switches of a fixed list (launch shapes, orders, band counts,
all bit-identical to each other) where the environment sets none, and names kernel variants embedded in the DLL; it brings
no code. The candidate set of the kernel tuner is made on a development machine with ptxas and shipped as text with an id; a
candidate whose output differs from the default kernel's on fixed operands is never timed. Both tuners run with Python's
standard library and the display driver. On machine A the defaults are the best found on all three paths: **no plan ships
for it**. The kit's SM75-only DLL carries every launchable variant of the RTX 20 pack, so that a plan found on the tester's
card acts there at once (integrator). NATIVE §N17.

### D36. Half resolution, the fallback chain and the self-test are in the engine; the first two are off by default (2026-12-24, track `t5`; defaults by the integrator)
Step 7 of D28. `NR_RESOLUTION=half` halves the frame (2.9 ms at 1080p on V1) for 35 to 36 dB against the full-resolution
picture and a change without fine grain; the gate says FAIL on the synthetic set, so it is an option somebody chooses (D23).
`NR_FALLBACK` falls from the best path to FP16 to a plain copy of the input, and a failed frame ends in a copy. Whether the
chain is on in the drop-in DLL and whether half resolution becomes a setting of the hosts are open (O23, O24).

### D37. One `nvngx_dlssnr.dll` holds the engine and the NGX layer; the two-file arrangement is still built (2026-12-24, track `t4`; integrator)
Step 8 of D28. `ngx\build.ps1 -OneFile`: static CUDA runtime, no cuBLAS, imports `d3d12.dll` and `KERNEL32.dll`, the 55 NGX
names at their ordinals and the engine's own entries behind; nr-dropin's kernels are inside it as text. Its boundary keeps
faults from the host and passes the picture through when the engine cannot run. Bit-identical to the engine in the test
host; not run in a host or a game. The two-file DLL is built from the same sources and stays until the user decides (O26).
INTEGRATION §I19.

### D38. nr-dropin's whole FP16 path runs in this engine; every stage of it stays off by default (2026-12-25, tracks `p16`, `p32`; the default by the integrator)
Step 4 of D28 for `ptx_v2` and `ptx_v2_k8`: `NR_PTX` bits 8 to 128 beside 1, 2 and 4, 255 for all. D33 holds as written: within the
FP16 tolerance of PyTorch, not the default's bytes, so off by default. On machine A every new bit loses on the frame, because
a PTX kernel runs whole and leaves the bands of `NR_V2_FLOW`, also where the kernel itself is faster (512 and 256 channels).
What decides a default for Turing is the tester's card: the `ptx*` runs of the kit against `default`, and `p60flow0`,
`p255flow0` against `flow0` for the kernels alone. NATIVE §N18.

### D39. nr-dropin's FP8 kernels run only with weights trained for FP8 (2026-12-25, track `p8`)
`NR_PTX8` (global blocks, 512-channel level) is off by default and meant for `dropin_qat_v5.fp16` (D29's second file), where it
passes the gate. Those kernels have no weight scale, so the original model fails the gate in the global blocks; giving them
one means changing the generators (R1: not done). On machine A this engine's kernels are faster in both stages. It is there
for a card where that turns out otherwise.

### D40. Launch geometry for other SM counts is a run-time switch, not a new default (2026-12-25, track `f16`)
`NR_G16_CUT`, `_TEAM`, `_ROUNDS`, `_ATT`, `NR_V2_ROWS`, `NR_V2_ROWS_CTAS`: bit-identical at every value, no gain on machine A, computed
to help on 68 SMs and not measured there. A plan may set them (D35), the tuner searches three, the kit times seven settings.
If a card shows a gain, the default can follow the SM count; until then it does not.

### D41. The product is the one-file `nvngx_dlssnr.dll`; the two-file pair stays a development build (2026-12-25, user)
Answers O26, after the one file ran in the game in the Vodka fork (ledger, 2026-12-25). The user's aim: one DLL loaded in
every build, with a tool to make a host load it where a host needs one (LarpMoreBetter, for example). The README and
whatever is handed out describe the one file. `ngx\build.ps1` without `-OneFile` and `compact_nr.dll` are kept for
comparing engines and for the patched LarpMoreBetter, which still looks for `compact_nr.dll` by name: to change.

### D42. When the network cannot run, the NGX layer copies Color to Output; a failed frame gets one retry (2026-12-25, user)
Answers O25. Both behaviours of INTEGRATION §I19 stay the default: `CreateFeature` succeeds with a pass-through feature
when the engine cannot be made, and a failed frame is passed through (`NR_NGX_PASSTHROUGH=0`: the refusal of before).
**To build**: after a failed frame the layer makes the engine again once, a few seconds later, and gives up for the
session if that fails too. Seen with raised faults in the test host only; the user asked for no test in the game.

### D43. The fallback chain is on in the one-file DLL, without its half-resolution rungs (2026-12-25, user)
Answers O23. The product's default becomes `NR_FALLBACK=1`: the card's best path, else FP16, else a copy ("FP16 when FP8
does not pass seems wise"). `NR_FALLBACK=2` is never a default. The development builds keep it off. Built on 2026-12-25 in the
one-file DLL (`ngx/src/exports.cpp`). Its memory rule worked in the game that evening: with a full card FP8 was left, and at
113 MiB FP16 was taken, which the loader now counts as no room (INTEGRATION §I20).

### D44. Half resolution stays a hidden option; not a priority (2026-12-25, user)
Answers O24. `NR_RESOLUTION=half` is kept as built, off, with no setting in a host and no rung in the chain (D43). Not
seen in a game.

### D45. The DLL tunes itself: plans per card family inside it first, then a search on the player's card (2026-12-25, user)
Answers O28. The aim is the DLL alone in a folder, the network as fast as the card allows, nothing to start by hand.
1. **Plans per card family inside the DLL**, chosen at creation. No tester is available, so the first plans are
   presupposed: derived from the card's SM count and architecture and from what machine A's images show, each marked
   "not measured on this family" where it is written down. A family with nothing to derive keeps the defaults.
2. **A search inside the DLL on the player's own card**, which the user holds to be the best in every case (machines of
   one family differ). The integrator agrees: without testers it is the only way a plan gets measured on the card it
   runs on. Conditions: never a visible stall, the defaults until a candidate has won beyond the noise in both orders,
   the result kept per card, driver and build. A plan still cannot change the picture (D35).
Step 1 is built for the RTX 20 (2026-12-27, NATIVE §N17), for no other family; step 2 is a prototype, off (§N17).

### D46. The 16-channel network goes into the merged engine as a capability that is off; whether it ships waits for the preset (2026-12-25, user) — the lean to "E Balanced" replaced by D55
Answers the engine half of O20. **To build**: the port of `docs/reports/round4/narrow.md` onto the merged engine, the DLL
bit-identical while no `.narrow` file lies beside the weights. It is not a default now: the default preset is chosen
first (the user leans to "E Balanced" of the F10 menu and will test further), then the refit is redone for that preset
if its error asks for it, then the user compares with and without the file in one DLL.

### D47. The default intensity becomes 1.25; the preset stays the model's own for now (2026-12-25, user) — the lean to "E Balanced" replaced by D55
Replaces the default of D7 (1.0); the range stays 0 to 2. The preset is not chosen: the user leans to "E Balanced" and
tests further (MODEL §M9). **To build**: 1.25 where the DLL and the hosts have 1.0 as the value nobody set, and the
`.qcal`, the gate and the examples looked at again at that intensity (the FP8 error grows a little faster than the
square of the intensity above 1.0, MODEL §M4).

### D48. The sign-off by eye on the FP8 picture is closed by the user's sessions in the game, with two things seen and not attributed (2026-12-25, user)
Closes what D18 and D19 left open on the example stills. The user's words, translated: it looks good, but hard to say;
faces sometimes look a little pixelated, and moving things leave shadows, as if each past position stayed on screen a
little too long; the same problems seem to occur without the network, the game does not run at its highest settings on
this machine, and upscaling with this network on top may not be ideal. Nothing was measured. To tell the network's
share when it matters: the same place with Neural Rendering off, and with the F10 row "NR blend" lowered (the weight
of the history, MODEL §M5). The game ran at 17 to 28 frames a second in those sessions, from a 1280×720 render.

### D49. One set of weights for every path, stored as bytes, and inside the product (2026-12-25, user)
The user: the FP8 path already shows a rounded model, so every card runs those weights, the best that can be found
later; and the DLL holds them, so that nothing goes beside it. The model's author agrees to the DLL being shared (user).
- `tools/qcal/merge.py` puts the `.qcal`'s tensors in place of the model's (98.5 % of the values); `--bytes` stores each
  as one E4M3 byte: 113 MB where the model and its `.qcal` took 223 + 220, the same bits once loaded (NATIVE §N11).
- `ngx\build.ps1 -OneFile -Weights <file>` links that file, its `.qcal` header and its `.gcal` into the DLL; a weight
  file beside the DLL still wins (INTEGRATION §I19).
- Measured against the exact model's FP16 output (quick gate, machine A, ledger): the FP8 path as before (1.19e-4,
  7.63e-5, 1.58e-4), not the same bytes; the FP16 path at 1.69e-5, 5.36e-5 and 1.28e-5 where it was the reference
  itself, +1.0 code on one sequence. So the FP16 path no longer equals the PyTorch model within a code on these weights.

### D50. Loading the DLL: one concept, adapted host by host, LarpMoreBetter first; no signature override (2026-12-25, user)
The DLL gets into a host by a tool outside the host's sources, built on one concept and adapted per build, a few of
them made; LarpMoreBetter is the first, and its picture has to be right (it looked strange to the user when tested).
OptiScaler and the Vodka fork are the models to read. **NVIDIA's signature override in the registry (INTEGRATION §I5,
route b) is not a way for the product**: it makes a machine accept any unsigned feature DLL, which the user will not
ask of other people's machines. Answers the product half of O12. Nothing is built.

### D51. The tests run on the weights that are released (2026-12-25, user)
The gate's base and the development files in `native/out` are the merged weights of D49, to be reversed if they stop
being satisfactory. The exact model with its `.qcal` is kept in `native/out/model_exact/`: the calibration tools, the
comparison with PyTorch and `merge.py` start from it. On the merged weights the quick gate gives the FP8 path
1.02e-4, 9.31e-5 and 1.39e-4 from the FP16 path (ledger).

### D52. The loader has a panel of its own, on F2; the test build is a pre-release under its own tag (2026-12-25, user)
The rows of LarpMoreBetter's F10 menu are compiled into its program, so the loader (INTEGRATION §I20) shows our settings on
a panel of its own rather than change that program; the key is F2, free in the released host. A test build that writes
logs for us goes out as a pre-release with its own tag, not over v0.1.0, so that every log names one build. Nothing is
sent by the DLL: the player makes a file and sends it. The network takes the finished 8-bit picture before the interface,
with the vectors of the DLSS call; without them it stands aside. Closes O19 for that host (its HDR path is not used).

### D53. The mod is `dlss5-loader.dll`, the network with its model `compact-nr.dll`, side by side (2026-12-25, user)
Under NVIDIA's file name our DLL can be taken for NVIDIA's. The loader opens it by path, so its name is free; hosts that look
for the feature themselves (the Vodka fork) still need `nvngx_dlssnr.dll`, which the build keeps as output name and the loader
takes too. **The loader runs our engine only.** NVIDIA's own DLL would need a second way, through NVIDIA's core, which checks the
signature; the two copies in `DLSS_WORK` are not intact (O14), and modified or unsigned ones stay out (D50).

### D54. Order of work: weights, then parameters, then QAT; AMD in the background (2026-12-26, user)
The controls act differently on each set of weights, and the QAT trains at the chosen preset, so each step waits for the one
before. AMD depends on none of them: its backend reads weights and parameters at run time. It is a Vulkan backend beside the
CUDA engine, for cards CUDA cannot run on; §D28 (CUDA, not Vulkan) stays for NVIDIA.
Reopens O2: the `checkpoint_*` files continue the training of the one we ship (MODEL §M7), which was read the other way round.

### D55. The player sets five things: intensity, `style`, `local_tone`, `structure`, `skin_structure` (2026-12-26, user)
Four are the model's input control vector (MODEL §M5); the intensity acts on its output. The rest of MODEL §M9 (noise,
history blend, gains, skips) are internals we had added: they stay at the model's values, and so does the auto mask (on). The
loader's panel loses them and presets A to H, which were built on them. The default is therefore chosen among the five only.
Replaces the lean to "E Balanced" of D46 and D47. The engine's entry (`NrParams`) and the F10 menus of the patched hosts are unchanged.

### D56. The Vulkan backend for AMD is in the product DLL (2026-12-26, branch `amd` merged at the user's request)
It is this repository's own (VULKAN); nr-dropin's Vulkan engine stays a reference. The one-file DLL carries it unless built with
`-NoVulkan` or `-Sm75Only`; an NVIDIA adapter keeps the CUDA engine. A plan and the self-tuning exist for CUDA only: on another
adapter their entries refuse (`vulkan/src/route.cpp`).
Open until an AMD card has run it: the 32-channel blocks in FP16 on RDNA4 (10 to 15 times closer, cost unknown; FP8 until then),
half resolution as the default on slow cards, who gets the kit (§O13). Source: `docs/reports/round5/amd.md`, section 8.

### D57. The RTX 30 runs INT8 operands with s32 sums where that is faster: an exception to R3 (2026-12-27, user)
s8 `m16n8k32` has no other accumulator than s32. The exception covers the sums of those MMAs on sm_80 to sm_88 only: state, gains,
depthwise convolutions and activations stay FP16, V1 and the RTX 20 are untouched. Not on the RTX 20: two engines ran INT8 slower
than FP16 on an RTX 2080 Ti (nr-dropin 14.2 against 13.3 ms; the author's 105 against 78). FP16 stays the way back for every stage.

### D58. A plan may choose FP16 or INT8 stage by stage (2026-12-27, user)
An exception to D35, whose rule (same bytes) holds for every other switch. Only for `NR_INT8`, and only for stages that have passed the
quality gate: the picture may then differ slightly between two cards. Within one choice of stages the launch shapes give the same bytes.

### D59. `NR_PTX=12` waits for an RTX 2080 Ti (2026-12-27, user)
Answers the default half of O27: about 0.5 ms on the SM75 image on machine A, a rounding of its own (1 code at most). It becomes the RTX 20's
default when a real one has shown the gain.

### D60. AMD stays on Vulkan (2026-12-27, user)
The model's author asked for AMD's counterpart of CUDA instead. On the facts of `docs/reports/lab/amd-hip.md` the Vulkan backend stays; HIP comes back only if a tester's
card shows that AMD's shader compiler is what holds us back.

### D61. We set the values of the controls, not the hosts (2026-12-27, user)
The five settings of D55 are to be fixed by us as soon as possible. `NR_NGX_CONTROLS` (a host's `DLSSNR.*` controls act) therefore stays off by default: hosts send values made for another network.

### D62. The faster mode goes to the testers as a switch, off by default (2026-12-27, user)
`NR_REUSE` (docs/reports/lab/cache.md): half of the global blocks each frame. The loader's panel gets one row for it beside the five settings of D55, since it is a matter of speed and is best judged
by switching it during play. On by default only once it has been seen in the game.

### D13. External checkouts live in `third_party/`, untracked (2026-12-22)
`third_party/open-dlss` at `b9d4f7e8dc04a946a60207db73330177a586f1f1`, the commit Bandaid's bridge was written
against. `third_party/larp-more-better` at `82a3657` (release v0.8.1).

## Open questions

### O1. Performance target hardware — answered 2026-12-22 (user)
The target is 8 ms at 1080p **on the user's machine**, an RTX 5060 Laptop GPU (decision D14). What is acceptable
on an RTX 20 card is still unstated.

### O2. Which checkpoint ships — reopened 2026-12-26 (D54) — closed 2026-12-25: every build and measurement since 2026-12-22 runs the DWConv model exported from `e2e_distill_0007000.pt` (README); the author was not asked again
Contents are now known (MODEL §M7): `model_0001000.pt` is the all-attention compact model, the others are the
DWConv model. Still to confirm with the author: that `e2e_distill_0007000.pt` is the one to ship.

### O3. Weight conversion script — closed 2026-12-25, overtaken: the weights reach the engine through `native/export.py` or `tools/dropin_pack.py`
The model source mentions `convert_vulkan_to_torch.py`. It is not in this folder. Can the author provide it, and
is there a torch → Vulkan counterpart?

### O4. How PTX is launched on Turing and Ampere — closed 2026-12-25, overtaken: every path runs under the CUDA runtime and driver API, not Vulkan (D28)
Does `VK_NV_cuda_kernel_launch` exist on RTX 20 and 30 drivers? If not, V2 needs the CUDA driver API
(ARCHITECTURE §A5).

### O5. Mapping host intensity to ours
The host sends `DLSSNR.Intensity` in 0 to 1. Ours is 0 to 2 with 1.0 as default. Does host 1.0 mean ours 1.0, or
ours 2.0? In NVIDIA's DLL, is intensity a scale on the head or a blend after it?
Note 2026-12-22: the NGX DLL of `ngx/` takes host 1.0 as ours 1.0, rescaled by `NR_NGX_INTENSITY_SCALE`;
LarpMoreBetter's default is 0.09 and its ceiling 1.0. Undecided, and not pressing while the direct route is the
product (D22): there the value is ours (`LARP_COMPACT_NR_INTENSITY`).
Note 2026-12-25: pressing again, since the NGX DLL is the product (D41) and the default becomes 1.25 (D47). The Vodka fork sends
our scale as it is (1.250 and 1.000 in the layer's log of that day).

### O6. Residual stream precision in V1 — answered 2026-12-22 by measurement
E4M3 state is harmless from 64 channels up (MSE 1.4e-5 against FP16 on a real frame) and costly at 32 channels
(1.6e-4, emulated on the FP16 path). Decision D17: FP16 state at 32 channels, E4M3 above. Note that most of the
32-channel loss comes from the E4M3 *operands* of those blocks, not from how the state is stored (NATIVE §N9).

### O7. "TMA warping" — closed 2026-12-25, not pursued: V1's DWConv was built without it and is under the target
The author suggested it for DWConv's memory access on V1. The term needs clarifying with the author before
anything is designed around it.

### O8. Motion-vector convention in the calibration set — closed 2026-12-25 on the partial answer below; the calibration was made with it
Unit (pixels or UV), direction (current to previous or the reverse), y axis, channel order. The sampled frames
are 3840×2160, not 1440p as briefed (QUANTIZATION §Q3).
Partly answered 2026-12-22 by measurement (`docs/reports/round3/replay.md` §4.3): `motion.npy` reads as pixels of
the 4K file, current to previous, same sign as the engine (warp error 12.73 without warp, 6.66 with, 18.28 with
the opposite sign on pair 1950; pair 4800 does not separate the correct sign from no warp). Two pairs only.

### O9. LarpMoreBetter's own NR source — answered 2026-12-22
Read at release commit `82a3657` in `third_party/larp-more-better`. It confirms INTEGRATION §I2 and §I3.
`LARP_DLSS_NR_NETWORK` is an alias of `LARP_DLSS_NR_PRESET`.

### O10. `bin\dlss-nr-compat` — answered 2026-12-22
One more folder in the DLL search order. It changes nothing about how the DLL is loaded.

### O11. Exact export list and signatures of `nvngx_dlssnr.dll` — export list answered 2026-12-22; closed 2026-12-25 as far as it can be: two hosts load the DLL, no NGX core has (O12)
`<WORK>\nvngx_dlssnr.dll` (310.8.0) exports 55 functions: the 54 of the Ray
Reconstruction DLL (INTEGRATION §I4) plus `NVSDK_NGX_CUDA_GetScratchBufferSize` and
`NVSDK_NGX_SetRuntimeParamsCallback`, minus `NGX_SNIPPETS_GetRequiredDriverSupport`. Signatures are still to be
taken from the public NGX headers and DLSSNR-AMD's `NGX-VERIFICATION.md`.
Answered 2026-12-22 for the signatures the public header declares (`docs/reports/round3/ngx-analysis.md` 1.3); eight exports
stay inferred, and the core's call order is unknown (no core has loaded our DLL).

### O12. How unsigned feature DLLs get past the NGX core — closed 2026-12-25: they need not, the loader brings the DLL in (INTEGRATION §I20); the registry override stays ruled out (D50)
The central integration risk (INTEGRATION §I5). Partly answered 2026-12-22: LarpMoreBetter has no bypass, and its
launcher adds a second signature check. Still open: whether the NGX registry override works on driver 621.47.
Measured 2026-12-22: the core of driver 621.47 refuses an unsigned `nvngx_dlssnr.dll` (`nvLoadSignedLibraryW`,
INTEGRATION §I14). The registry override stays untested, by decision D22.
Note 2026-12-25: this is what stands between the one-file DLL (D41) and a game that loads NGX through NVIDIA's core: only a host that
loads the file itself (the Vodka fork by its hash, the patched LarpMoreBetter) takes it.

### O13. AMD test hardware
No AMD card is available on the development machine. Who tests V1 and V2 AMD?
Since D26 this means one card or tester for each of RDNA4, RDNA3 and RDNA2.

### O14. Is the community FP16 build signed? — answered 2026-12-22: no
`<repo>-NeuralRendering\nvngx_dlssnr.dll` (310.9.16, 276 MB) has SHA-256
`cdfa6c1e…`, the hash LarpMoreBetter lists for `nvngx_dlssnr_compat-fp16-310_9_16-cuda13_4_3`.
`Get-AuthenticodeSignature` reports it as not signed. So the community build cannot pass LarpMoreBetter's launcher
check or a signed NGX core either; whoever runs it uses a wrapper or a signature override. The 310.8.0 DLL in
`DLSS_WORK` carries an NVIDIA signature whose hash does not match, so it has been modified too.

### O15. A model directory for OpenDLSS — answered 2026-12-22
`<WORK>\vulkan-base` works with the unmodified engine. Baseline timings are in
`docs/measurements/2026-12-22.md`.

### O16. Graph for the compact network — closed 2026-12-25, overtaken: the engine in `native/` has the compact network's graph (NATIVE)
OpenDLSS's graph and weight layout are hard-coded for the 71-block 310.8.0 model. DLSSNR-AMD supports the
310.9.16 small model and may already describe its block plan (`docs/ARCHITECTURE.md` there). Read it before
writing our graph.

### O17. Where do the in-game artefacts come from? (opened 2026-12-22) — answered 2026-12-22 (D21)
The user's first session by hand shows speckled water reflections and a washed-out picture on the network's half
(INTEGRATION §I12, screenshots in `native/out/examples_ingame/user_report/`). Not diagnosed: the model on game
content, the FP8 path with history, the motion vectors, or the split view itself. The offline quality gate
(QUANTIZATION §Q5: single frames, no history, against our own FP16 path) did not catch it, so it is not a
sufficient acceptance test for the in-game picture.

Partly answered 2026-12-22 (INTEGRATION §I13, `swarm/r3/`): the brightening is the model's own response (same in
the PyTorch reference, on the first frame, +10 to +15 codes in the midtones); the engine's history path matches
the reference; history feedback, wrong vectors, FP8 and the calibration files do not produce the speckle offline.
Still open: the speckle, to be settled on a sequence captured in game (`LARP_COMPACT_NR_SEQ`, `tools/replay/`),
and FP8's doubled frame-to-frame flicker as a candidate for it.

Answered 2026-12-22: decision D21. The mosaic is in the title's picture with the network off.

### O18. Same-frame output on the NGX route (opened 2026-12-22)
A feature DLL is handed a command list; the CUDA-stream engine makes the picture one frame late (INTEGRATION
§I14). Same frame needs the host's queue or an in-list launch layer on NVAPI entries marked "internal use". Not
started; parked by D22. Note 2026-12-25: the Vodka fork gives its queue, so the frame is the same one there; the question stands for
a host that gives a list, which D41 makes the product's concern again.

### O19. Scene-linear input on LarpMoreBetter's NGX path (opened 2026-12-22) — closed 2026-12-25 (D52)
That path hands the upscaler's HDR output. Tone-map inside the DLL (built, off, smoke-tested only) or leave that
path out of scope? Parked by D22. Note 2026-12-25: comes back if LarpMoreBetter is to load the one-file DLL over NGX (D41).

### O20. Does the 16-channel version of the full-resolution blocks ship? (opened 2026-12-24) — the engine half answered 2026-12-25 (D46); whether it ships is open
Track `prune` of round 4 (`docs/reports/round4/prune.md`): refitted `first`, `encoder.0.*` and `last`, 1.15 to 1.36 ms less on the engine of before
the round. Error against FP16 x0.47 and x0.66 on the two in-game sequences, x0.34 to x0.43 on photos, **x1.24 on the synthetic set** (gate:
WORSE). The error rises with some F10 settings (preset F x1.8, preset H x3.2), so the choice of a preset comes first, or a refit after it.
Pictures: `swarm/r4/prune/pictures/` (local).
**Ported to the merged engine on 2026-12-24** (`docs/reports/round4/narrow.md`, sources in `swarm/r4/narrow/native/`, not in `native/`): 6.15 to 5.45 ms at 1080p,
frames of `prune` bit for bit. Without a `.narrow` file that DLL is today's engine bit for bit, so one DLL can serve both networks. What is left to
decide is only the network: the user's verdict in game.
**In the engine since round 5 (2026-12-26, NATIVE §N21), on both paths, off without a file.** −0.82 to −1.02 ms on V1, −1.9 to −2.1 on `m16n8k16`, −2.2 to −2.7 on SM75 on A (five runs, machine A). Gate of `narrow_r5_96` on V1: WORSE by four rules (synthetic set ×1.28, its
worst frame and bright areas; bright areas of seq-003135), the six real sets at ×0.43 to ×0.77 of the FP8 error. On V2 its distance to the 32-channel network is 2.5e-5 to 7.3e-5, a fifth to a little over a half of
the FP8 path's. Pictures: `native/out/examples_narrow/v1`, `v2`. What it would need to pass: a refit on the weights that ship.

### O21. Which FP8 weights ship: calibrated rounding of the original, or nr-dropin's `qat_v5_step100`? (opened 2026-12-24) — answered 2026-12-24 (D29)
Both run on this engine at the same speed (6.14 ms; since §N16 the QAT weights' own `.qcal` carries the term counts). Against
the FP16 output of the original model (quick gate): the QAT weights have less extra grain (1.30 against 1.38 on seq-004102, FP16
1.29) and less error flicker, no darkening on the photographs, and a lower MSE there (x0.61); in the two game sequences they are
1.5 to 1.9 codes brighter than FP16 and their MSE is x1.8 and x2.1. They were trained for nr-dropin's rounding points, not ours.
The user's eye could not decide on the stills (`native/out/examples_qat/`); D29 keeps the calibrated rounding as the default.
Still to try for the QAT weights: a `.gcal`. Not measured: these weights in nr-dropin's
own engine on our sequences.

### O22. This engine's FP16 path on a Turing card, against nr-dropin's (opened 2026-12-24)
nr-dropin's `ptx_v2_k8` on an RTX 2080 Ti: 13.3 ms (22 December), 9.24 ms (23 December, small padding), 8.70 ms with its
autotuner's plan. This engine's FP16 path has never run on a Turing card; on machine A it is 15 % faster than nr-dropin's
(17.4 against 20.4 ms), which proves nothing there. The user says the tester with the RTX 2080 Ti can run it, and sets the bar
(D30). **To send: `native/out/kit_rtx20.zip`** (5 MB; made from `native/out/compact_nr_sm75.dll`, `tools/bench/card.py`,
`tools/dropin_pack.py` and a README; the tester's own nr-dropin pack gives the weights). **To ask for: `card_result.txt`**, and
nr-dropin's time on the same day with `padding = trained`, `padding = small` and the tuned plan.
**First answer, 2026-12-24** (ledger, machine T; `docs/measurements/2026-12-24.md`): on the tester's RTX 2080 Ti the kit's
DLL takes **10.24 ms at 1080p and 9.95 ms with small padding**, against nr-dropin's 9.24 ms (embedded kernels) and 8.70 ms
(tuned) of the day before: 0.71 and 1.25 ms slower, 1.95 ms above D30's bar. The order of the two engines on machine A does
not hold on Turing. The run was limited to the two paddings (`--runs default,small`), so where the time goes is not known.
**Still open. To ask for: a plain `python card.py`** (the per-kernel table and the variants), then the same with the
SM75-only DLL of track `T8` and the tuner of track `T3` when the swarm of the merge is joined.
**The swarm is joined (2026-12-24, NATIVE §N17): the second kit is `native/out/kit_rtx20.zip`** (6 MB, made by
`tools/make_kit.sh`; the first is kept as `kit_rtx20_first.zip`). On machine A its SM75-only DLL is 1.4 to 1.5 ms faster than
the first kit's (15.9 against 17.4 ms, same picture), which says nothing about that card. It asks for two commands and three
files: `python card.py` (`card_result.txt`: every step of track `t8` one by one, nr-dropin's kernels inside this engine as
`ptx4` and `ptx7`, half resolution, the kernel table, the overlap probe), `python tune_card.py` (`tune_result.txt` and a
`compact_nr.plan` that the DLL reads at once: the pack's variants are inside it), then `python card.py --runs
default,tuned,ptx7,ptx7tuned --out card_tuned.txt`. Its README corrects the first kit's: `mid7` and `onepass0` are other
roundings, not the default's picture. **It is the user's to send.**
**Replaced on 2026-12-25, before it was sent**: the kit of merge swarm 2 (same name, `native/out/kit_rtx20.zip`) asks for the same
commands and files. Its DLL has the same default frame; `card.py` also times nr-dropin's whole path inside this engine
(`ptx8` to `ptx255`, `p60flow0`, `p255flow0`) and the launch geometries for many SMs (`cut2` to `cut4`, `att11`, `att12`, `tiles8`,
`tiles12`). `ptx255` is the comparison D30 has lacked: nr-dropin's kernels and ours in one engine on that card. **Still the
user's to send.**

### O23. Is the fallback chain on in the drop-in DLL? (opened 2026-12-24) — answered 2026-12-25 (D43)
`NR_FALLBACK=1` is off everywhere today (D36). Track `t5` advises: on in the one-file DLL once its NGX boundary reads
`nr_path()` (a game can do nothing with a failed `nr_create`; a copy of the input is the picture without the network), off
in the two development hosts, which would otherwise show a network that is in fact a copy. To weigh: the FP16 rung takes
twice the FP8 frame (12 against 6 ms on machine A), which a player may like less than no network; `NR_FALLBACK=2`'s
half-resolution rungs change the picture without anybody having asked. Since 2026-12-25 the NGX layer reads the engine's
path and tells the host (INTEGRATION §I19); the hosts do not show it yet.

### O24. Is half resolution offered as a setting? (opened 2026-12-24) — answered 2026-12-25 (D44)
The switch is read at creation, so a host has to make the engine again to change it. Numbers in NATIVE §N17 and
`docs/reports/merge/t5.md`; stills (input, full, half, the place where they differ most) in `native/out/examples_halfres/`
(local; moved there on 2026-12-25). Not seen in a game: frame generation and a fast camera are the first things to look at.

### O25. What the NGX layer does when the network cannot run (opened 2026-12-24) — answered 2026-12-25 (D42)
As built (track `t4`): `CreateFeature` answers success with a feature that copies Color to Output when the engine cannot
be made (`Available` stays 0; `NR_NGX_PASSTHROUGH=0` gives the refusal of before), and after one failed frame the network
stays off until the feature is released, with no retry. Both are the user's to confirm or reverse: a host that hits a
transient error loses the network for the session; a host that relies on the refusal to show "not available" no longer
gets it.

### O26. Is the two-file arrangement retired? (opened 2026-12-24) — answered 2026-12-25 (D41)
The one-file DLL replaces `nvngx_dlssnr.dll` + `compact_nr.dll`. Against retiring the pair now: `local/vodka.ps1 -Engine`
compares engines by swapping a `compact_nr.dll`, which the one file does not load; the patched LarpMoreBetter looks for
`compact_nr.dll` by name (the one file works under that name in the test host); in the Vodka package the host checks the
DLL's hash, so the one file needs `launch.ps1 -Use local` after every replacement. Neither host has run the one file.

### O27. Do nr-dropin's kernels go into the bands of `flow.cuh`? (opened 2026-12-25)
A stage on its kernels loses on the frame of machine A even where its kernels are faster, because they run whole. Its products,
`ffn_expmid`, `ffn_row` (not `_up`) and `down_row` could be cut by shifted pointers and smaller row counts; the kernels with a
vertical reach need a first-row argument in the generator, a change to vendored files. Worth doing only if a card shows
those kernels ahead: decide with the tester's `flow0`, `p60flow0` and `p255flow0`.
**Answered for machine A by round 5 (NATIVE §N21)**: the 512 and 256-channel levels (`NR_PTX=12`) run in the bands and beat ours on the frame. The levels of 128 and 64 channels stay whole: their kernels are
slower by the nodes. **Open, for the user: is `NR_PTX=12` the default of the FP16 path?** It is another rounding, as close to PyTorch as today's; not timed on an RTX 20 or 30.

### O29. Is small padding the default? (opened 2026-12-26)
`NR_PADDING=small` (NATIVE §N16) takes 0.15 to 0.21 ms off V1 (one run of five: 0.08), 0.25 to 0.32 off `m16n8k16`, 0.28 to 0.48 off SM75 on A at 1080p (machine A, five runs; paced on V1 and `m16n8k16`, the third path's frame is about as long as the period). The gate says WORSE on V1 (seq-004102 ×1.15 and 0.4 codes darker, the six photographs ×1.07; the other sets pass); on V2 the picture is 4e-6 to 7e-6 from the
default's, one set 0.38 codes darker. Pictures: `native/out/examples_padding/v1`, `v2`. Off until the user decides.

### O28. How does the DLL tune itself? (opened 2026-12-25) — answered 2026-12-25 (D45)
The user's aim: the DLL alone in a folder, and the network runs as fast as the card allows; so the autotuner has to run
without anybody starting a script. Today a plan exists only if `tools/tune_card.py` was run by hand (D35). Two ways, not
exclusive: plans per card family inside the DLL, chosen at creation (needs testers' results per family, no search on the
player's machine); a search inside the DLL on the player's card (the engine is made again per candidate, the game holds
the card and its memory meanwhile, the result is kept in a file per card and build). What tuning gains on this engine is
not known: nothing on machine A, no Turing card has run it.
