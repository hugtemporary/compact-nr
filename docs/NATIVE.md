# The engine (`native/`)

`native/` holds the engine of the project: a CUDA C++ program for the compact model, built with nvcc into
`compact_nr.dll`, or linked together with the NGX layer into the one-file `nvngx_dlssnr.dll`, which is the product
(DECISIONS §D41; INTEGRATION §I19). The network is recorded once as a CUDA graph and replayed for every frame. It
started as the model author's SM75 engine, received on 2026-12-22, and carries this project's kernels on top.

This file describes the engine as it is on 2026-12-25. What each round of work did, the numbers a later round
replaced and what was tried and dropped are in `docs/reports/` (one report per track per round, index in §N6), in the
ledger `docs/measurements/README.md` and in git. Unless a line says otherwise, timings are for machine A (RTX 5060
Laptop GPU, 26 SMs, compute capability 12.0), the DWConv model, 1920×1080.

| Subject | Section |
|---|---|
| What is in `native/`, how it gets there, the exports | §N1 |
| The models and weight files the engine runs | §N2 |
| Constraints of the SM75 image | §N4 |
| Building, running, the tools that check a change | §N5 |
| Which report holds which round | §N6 |
| Findings and traps that still hold | §N7 |
| The four images, the first FP16 kernels (`NR_V2=0`) | §N8 |
| V1, the FP8 path: formats, kernels, quality | §N9, with the graph in bands in §N15 |
| Calibration files (`.qcal`, `.gcal`) | §N11 |
| Run-time intensity and parameters, the adapter's exports | §N12 |
| V2, the FP16 path, and what is computed for Turing | §N13 |
| The log file | §N14 |
| Small padding, weights trained for FP8, cuBLAS on first use, the tester's script | §N16 |
| nr-dropin's kernels in the engine, the plan file, the tuners, the options, one file | §N17, §N18 |
| Every switch, with its default | §N19 |
| Current timings, and what has never been measured | §N20 |

## N1. What it is

A CUDA C++ engine for the compact model. One source tree gives three paths, chosen at creation from the card
(AGENTS.md §1): V1 (FP8 E4M3, compute capability 8.9 and newer, §N9), V2 with `m16n8k16` (the `sm_80` image, or
`NR_FP16=1` on a newer card) and V2 with `m16n8k8` (the `sm_75` image), both §N13. The engine itself does not go
through NGX: `ngx/` puts the NGX exports on top of it (INTEGRATION §I14, §I19).

**How the files get there.** The author's files are not in git. `python tools/engine_patch.py apply
<author-archive.zip>` puts them into `native/` from the author's archive (`sm75_mixed_int8_phase2.zip`, named by its
SHA-256 in the script) and applies `native/patches/engine.patch`, which carries this project's changes to them;
`make` refreshes the patch from `native/`, `check` compares. The files that are entirely this project's are tracked.

| File | Whose | Role |
|---|---|---|
| `engine.cu` | author's, patched | The engine class: weight loading and packing, the choice of path, every switch, the frame's graph |
| `nr.h` | author's, patched | Core C ABI on CUDA device pointers (exports below) |
| `vodka_bridge.cpp`, `.h` | author's, patched | D3D12 adapter (`nr_d3d12_*`): shared buffers and fences, for the Vodka host and the NGX layer |
| `kernels.cuh` | author's, patched | Warp (five-tap Catmull-Rom), feature build, compose, small linear, SiLU, pooling, upsample-merge |
| `attention.cuh` | author's | Window and global attention with `mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16` |
| `fused32.cuh`, `int8_32.cuh` | author's | Experiments: fused 32-channel attention block (`NR_FUSED32=1`); INT8 32-channel blocks, `m8n8k16` with s32 accumulation (`NR_INT8_32=1`) |
| `export.py`, `smoke.py`, `compare.py` | author's, patched | Checkpoint to weight file; headless run and timing through the CUDA driver API (NumPy only); the same inputs through PyTorch |
| `build.ps1`, `compile.cmd`, `README.md` | author's, patched (the README as received) | The build (§N5) |
| `dwconv.cuh` | ours | Generic DWConv block (`depthwise3x3`) and the first 32-channel kernels (`NR_DW32_OLD=1`) |
| `fused.cuh` | ours | `mma16` and the first FP16 fused kernels, 32 to 512 channels (§N8) |
| `fp8.cuh` | ours | E4M3 packing and conversions, and the first FP8 block kernels (§N9) |
| `onepass32.cuh`, `features16.cuh`, `edges32.cuh`, `feat32.cuh`, `duo32.cuh` | ours | V1, 32 channels: one-pass block kernels, the 16-byte feature pixel, `first32_e4` and `last32_e4`, the warp and feature routines, `duo32_e4` |
| `resample.cuh` | ours | Resampling, input and output kernels in E4M3 and FP16 forms (`features_fused`, `compose4`, `pool_down_e4`, `up_linear_e4`, `up_merge_quad`, `lift_fused`, `head_compose`, `pool2_f16`) |
| `window_e4.cuh`, `pair.cuh`, `mid.cuh`, `level.cuh`, `dwb.cuh` | ours | V1, 64 to 512 channels: `window_cta_e4`, `window_pair_e4`, `ffn_g` and `dw_g`, `level_e4`, `dw_b` |
| `global.cuh`, `global_fm.cuh`, `global_plan.cuh` | ours | V1, 1024 channels: staged kernels (statistics and `.gcal` calibration), `global_dense_e4` in fragment order, job tables and teams |
| `onepass32_f16.cuh`, `mid16.cuh`, `global16.cuh` | ours | V2: `onepass32_h`, `features_h`, `features_h16`; `window_pair16`, `dw16`; `global_dense_h`, `global_attention_h` |
| `int8.cuh`, `global_i8.cuh`, `mid_i8.cuh`, `onepass32_i8.cuh`, `int8*_host.cuh` | ours | The RTX 30's INT8 products (KERNELS §K9) |
| `flow.cuh` | ours | The frame's graph in bands of rows (§N15, §N13) |
| `ptx.cuh`, `ptx32.cuh`, `ptx8.cuh` | ours | nr-dropin's kernels loaded as PTX text and launched in the graph (§N17, §N18) |
| `plan.cuh`, `builtin_plan.cuh` | ours | The plan file; built-in lines (§N17) |
| `options.cuh`, `fallback.cuh`, `halfres.cuh`, `selftest.cuh` | ours | Forced failures (`NR_FAIL_AT`), the fallback chain, half resolution, `nr_self_test` (§N17) |
| `embed.cuh` | ours | The model inside the DLL: resources `NR_MODEL`, `NR_QCAL`, `NR_GCAL`, `NR_I8CAL`, read when no weight file is at the path given (§N11, §N17) |
| `log.cuh`, `nodes.cuh`, `gdiag.cuh` | ours | The log file (§N14); the node timer (`NR_NODES`); diagnostics of the global stage (`NR_GDIAG`) |
| `patches/engine.patch` | ours | This project's changes to the author's files |
| `build/` | build output | `ptx_embed.cpp` and the generated PTX |
| `out/` | untracked | Built DLLs, the weights with their `.qcal` and `.gcal`, cuBLAS runtime DLLs, captured sequences (`seq/`), the gate's cache and sets, example frames (`examples_*/`), the tester's kit |

**Exports.** Core (`nr.h`): `nr_create`, `nr_stream`, `nr_enqueue`, `nr_destroy`, `nr_error`, `nr_path` (the path
that runs, as text), `nr_plan_build`, `nr_self_test`, `nr_set_params`; and `nr_debug_graph` for the tools. Adapter
(`vodka_bridge.h`): `nr_d3d12_abi`, `_error`, `_create`, `_destroy`, `_input_fence`, `_output_fence`, `_record_input`,
`_enqueue`, `_record_output`, and since round 3, with the ABI number unchanged, `_features`, `_record_input_copies`,
`_record_output_copy`, `_set_intensity`, `_buffer`, `_engine_time`, then `_set_params` and `_path` (INTEGRATION §I15,
§I19). 27 in all.

## N2. Which models it runs

Both compact models, told apart by the weight file's header version (written by `export.py`; header `CNRFP16`, then
named FP16 tensors):

| Version | Model | Upsampling | Tensors | Export |
|---|---|---|---|---|
| 1 | All-attention compact model (`model/model_0001000.pt`) | nearest neighbour | 372 | `native/out/model.fp16` |
| 2 | DWConv-distilled model (`weights/e2e_distill_0007000.pt`) | bilinear | 358 | `native/out/model_dwconv.fp16` |

"Full" in `Context.txt` means the version 1 model: the compact network before the DWConv distillation, not NVIDIA's
71-block network.

- The engine decides per block: a block with an `attn.dwconv.weight` tensor runs as value projection → 3×3 depthwise
  convolution → output projection; any other block runs attention. Field edges are zero-padded, as
  `Conv2d(padding=1)`. The nine taps accumulate in FP16 (R3); only the generic `depthwise3x3` of `NR_GENERIC=1` and
  `NR_DW_GENERIC=1` accumulates in FP32.
- **The product is the DWConv model.** The V1 path exists for it only. On the attention model the FP16 path runs
  this project's global kernels (checked there: max 2 codes against the cuBLAS path, no PyTorch reference) and the
  author's kernels and cuBLAS for the rest; the log has a `WARNING` line for such weights.
- Beside the weights the V1 path looks for `<weights>.qcal` and `<weights>.gcal` (§N11). A second weight file,
  `dropin_qat_v5.fp16`, holds weights trained for FP8 and runs through a `.qcal` without tensors (§N16).
- Checked against the PyTorch reference (`tools/reference/model_compact_te.py`, the definition from `Context.txt`):
  the FP16 path is within 1 RGB8 code at 720p, 1080p and 1440p, and 4.8e-7 to 5.0e-7 of MSE with history on the two
  in-game sequences (2026-12-23). The FP8 path is judged against the FP16 output (§N9).
- The 16-channel version of the full-resolution blocks (`docs/reports/round4/prune.md`, `narrow.md`) is not in this
  engine; its port, off unless a `.narrow` file lies beside the weights, is to build (DECISIONS §D46).

## N3. Where the time goes, by construction

This was a reading of the engine as received: most dense layers on cuBLAS, unfused elementwise passes between the
GEMMs, a fused 32-channel kernel its author had never compiled. Its reported starting point was **76.2 ms at 1080p on
the author's RTX 2080 Ti** (attention model). Replaced by §N9 and §N13: with the defaults neither path launches
anything on cuBLAS. Where the time goes today: `NR_NODES=1` and `tools/bench/nodes.py` (§N5); the per-stage tables
of each round are in its reports (§N6). The target is KERNELS §K7.

## N4. Hard constraints

The author's brief of 2026-12-22 for this folder:

> this folder has the model and a cpp wrapper for compiling the dll - what youre trying to do is maximize
> throughput by various optimizations to the kernels. so you always ensure that this build uses SM75 as a maximum,
> never use anything that is higher than that. […] optimize it, speed test its throughput, then optimize it even
> more. if [it] can do int8 to increase throughput you might want some data, […] let me know i can send you some.

- **SM75 is the ceiling of the SM75 image** (DECISIONS §D16: the DLL also carries SM80, SM89 and SM120 images).
  Nothing newer than Turing in it: `m16n8k8` FP16 MMA, `m8n8k16` INT8 MMA, no `cp.async`, no `m16n8k16`, no FP8. Its
  build flag stays `-arch=sm_75`.
- INT8 is allowed if it raises throughput: on the RTX 30 (KERNELS §K9), not on the RTX 20 (DECISIONS §D57).
- The loop is: optimize, measure throughput, optimize again. Every step is measured (CONVENTIONS §C4).

## N5. Building and running here

### Build

Set `CUDA_PATH` to the toolkit (CUDA Toolkit 13.5.1 at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5`
on the development machine) and run `native\build.ps1`. It needs Visual Studio C++ Build Tools and **Python 3**
(standard library only; `NR_PYTHON`, else the repository's `.venv`, else `python`): `compile.cmd` first runs
`tools/ptx/build.py --embed`, which generates nr-dropin's kernels and writes `native/build/ptx_embed.cpp` (§N17).

| Command | Result |
|---|---|
| `native\build.ps1` | `out/compact_nr.dll` with four images (`sm_75`, `sm_80`, `sm_89`, `sm_120`, §N8); accepts any card of compute capability 7.5 or newer. About 8 minutes on the development machine (2026-12-23) |
| `native\build.ps1 -Sm75Only -Out compact_nr_sm75.dll` | The SM75-only DLL. It refuses a card that is not exactly 7.5 unless `NR_ALLOW_NEWER_SM=1` (below) |
| `-NoCublas` (`NR_NO_CUBLAS`) | No cuBLAS in the DLL at all; a path that needs it refuses at creation (§N16) |
| `-Objects <folder>`, `-Relink`, `-Link <text>` | Keep the engine's objects and link from them; link only; more objects and linker options for the link. `ngx\build.ps1 -OneFile` uses these to make the one-file DLL (§N17) |
| `NR_EXTRA` (environment, read by `compile.cmd`) | More compiler flags: `-DNR_V2_ABLATE`, `-DNR_G16_PROBE`, `-DNR_P16_<C>=...`, `-DNR_D16_<C>=...` (launch shapes of `window_pair16` and `dw16`, for tuning builds), `-Xptxas -v` |
| `NR_ONE_ARCH=sm_80` with `-Sm75Only`; `NR_DEV_ARCH=sm_120` | A one-image build of that architecture; the second keeps the card's own path, for a quick build while developing |
| `NR_PTX_VARIANTS=<folder>` | Also embed every `<name>.ptx` of that folder beside the default kernels (§N17) |

`compile.cmd` takes its sources from `NR_SRC` and its objects from `NR_OBJS`: a new source goes into both.
`build.ps1` copies the toolkit's `cublas64_*.dll` and `cublasLt64_*.dll` into `out/`; the DLL loads them on first use
only (§N16).

**`NR_ALLOW_NEWER_SM=1`** lets the SM75-only DLL run on a newer card through the embedded PTX, so the `sm_75` code
can be worked on without a Turing card. Timings taken this way ("SM75 on A" in the ledger) do not describe Turing: a
newer card has more shared memory per SM, another occupancy and another tensor-core rate (§N13).

### Run and check

Every tool that uses the card goes through `sh tools/gpu.sh <command>` (`tools/gpu_lock.py`: one GPU job at a time, in
order of arrival, from every worktree). The ledger's "How to reproduce" has the command lines.

| Tool | What it does |
|---|---|
| `native/smoke.py` | Headless run and median time; `--dll`, `--weights`, `--width`, `--height`, `--frames`, `--dump`. `CUDA_PATH` is read only to add a DLL directory |
| `native/compare.py` | A dump of `smoke.py` through PyTorch; `--model-source tools/reference/model_compact_te.py` runs the reference on the GPU |
| `tools/run_frame.py` | One real image through the engine: input, output and a split view |
| `tools/bench/ab.py` | Interleaved timing of several DLLs, or of one DLL with several settings (`dll@VAR=value,VAR2=value`), each in a private copy loaded with its variables set (§N7) |
| `tools/bench/nodes.py` | The time of every graph node (`NR_NODES`) |
| `tools/bench/card.py`, `tools/card_test.py` | The tester's script; the whole offline test of a card in one command (§N16) |
| `tools/quality/gate.py` | The quality gate: replays the two in-game sequences with history and the still sets (QUANTIZATION §Q8, `docs/quality-gate.md`). Two runs of one DLL are bit-identical, so there is no noise to average |
| `tools/quality/same.sh` | Bit identity of two DLLs or settings: `sh tools/quality/same.sh <a.dll[@VAR=v]> <b.dll[@VAR=v]> 1920x1080 ...` |
| `tools/replay/replay.py` | A captured sequence through the PyTorch reference and the engine (INTEGRATION §I13); judges a change that reorders sums |
| `tools/verify16/` | Race checker of the FP16 graph in bands (§N13) |
| `tools/selftest.py`, `tools/chain_test.py` | `nr_self_test`; the fallback chain under forced failures (§N17) |
| `tools/ptx/check_*.py` | nr-dropin's kernels against references, stage by stage |
| `tools/tune_engine.py`, `tools/ptx/tune_ptx.py`, `tools/ptx/candidates.py`, `tools/tune_card.py` | The tuners (§N17) |
| `tools/qcal/`, `tools/calibrate_global.py`, `tools/dropin_pack.py` | The calibration files (§N11); nr-dropin's weight pack to a weight file and its `.qcal` (§N16) |
| `tools/make_kit.sh` | The tester's kit (DECISIONS §O22) |

`NR_PROFILE=n` prints a per-stage profile to stderr at creation (a synchronize per stage; mean of n passes, from
n = 2 with history so the warp does its real work). Inside the graph the stages cost less than it says: use
`NR_NODES=1` for times in the graph.

## N6. Optimization log

The round-by-round table that stood here is replaced by the reports. Which report holds what:

| Date | Round | What it brought (current statement) | Reports |
|---|---|---|---|
| 2026-12-22 | before the swarms | DWConv model, fused FP16 kernels, the four-image build, first FP8 kernels (§N8, §N9) | `docs/measurements/2026-12-22.md` |
| 2026-12-22 | round 1 | every V1 stage on FP8 kernels of ours (§N10) | `docs/reports/round1/` |
| 2026-12-22 | round 2 | pair kernels, fragment-order global kernels, calibrated rounding (§N11) | `docs/reports/round2/` |
| 2026-12-22 | round 3 | run-time intensity, adapter exports, the quality gate (§N12) | `docs/reports/round3/` |
| 2026-12-23 | round v2 | the FP16 path on kernels of ours (§N13) | `docs/reports/v2/` |
| 2026-12-24 | round 4 | the V1 graph in bands, round-4 kernels (§N15) | `docs/reports/round4/` |
| 2026-12-24 | merge, first session and swarm | §N16, §N17 | `docs/reports/merge/handoff.md`, `integ.md`, `t1`, `t3`, `t4`, `t5`, `t8` |
| 2026-12-25 | merge swarm 2 | §N18 | `docs/reports/merge/integ2.md`, `p16`, `p32`, `p8`, `f16`, `pack` |
| 2026-12-26 | round 5 | §N21 | `docs/reports/round5/integ.md` first |

The frame of each state is in the ledger. Paths under `swarm/` in the reports point at scratch folders that were not
kept (`docs/reports/README.md`).

## N7. Findings that shape the next steps

The profile of 2026-12-22 that stood here is superseded (ledger and note of that date). What the rounds found and
still holds, each with the section or report that has the measurement:

**Traps**

- **A switch set after the DLL is loaded does nothing**: the DLL's static C runtime copies the environment when it is
  loaded. Compare settings with `tools/bench/ab.py` (`dll@VAR=value`), never by changing a variable in a process that
  already holds the DLL (round 2).
- **A plain `cudaMemcpy` from pageable memory may return before the data has arrived**, and the engine's non-blocking
  stream does not wait for it. All weight uploads go through `upload()`, which waits.
- **Timings on the development laptop drift with temperature and power**: one graph took 8.85 ms back to back,
  7.62 with a 4 ms pause. Only interleaved runs of one session compare (CONVENTIONS §C4).
- **A submission that keeps the card busy for more than about 0.6 ms loses 0.17 ms once** (cause unknown).
 The captured chain pays it; the graph in bands shows no sign of it (round 5). `NR_NODES` is corrected for it.
- **On Windows a full card does not refuse memory**: the driver keeps what does not fit in system memory and the
  frame takes 36 to 250 ms with the right picture. The log has a `WARNING` line for it (§N17).
- **A value that follows `nr_set_params` cannot be a launch argument in the captured graph**: it is read from the
  card, or folded into a tensor that `apply_params` rewrites.
- `Engine` has two geometries: `geometry_` is the network's, `picture_` the picture's (history, warped field, pitch
  checks, warm-up image). A kernel that touches the picture or the history takes `picture_`.
- cuBLAS inside the SM75-only DLL is not held to Turing's instructions: on machine A it runs Blackwell `m16n8k16`
  kernels. A comparison with a cuBLAS route on machine A says nothing about Turing (round v2).

**What bounds the kernels on machine A**

- The MMA was not the first bound. Weight reads were: a B register read from an `[N][K]` matrix touches eight cache
  lines for 128 bytes. Weights are stored in the order the MMAs read them, in contiguous 512-byte loads, or kept in
  registers (rounds 1 and 2).
- A load whose value is used by the next instructions holds the warp until the memory answers; rows are read one
  step ahead and kept untouched until used. A global load that misses holds back the warp's later shared loads by
  about 600 clocks; texture reads and `cp.async` do not (rounds 2 and 4, §N17).
- Scattered global access is expensive: fragments written straight to global memory (16 bytes on each of 16 rows per
  instruction) made a kernel take 16 to 24 ms where contiguous 128-byte accesses took 4.8 ms (2026-12-22).
- Occupancy matters once the loads are out of the way; a grid slightly larger than the number of CTA slots costs a
  whole extra wave; the card deals CTAs to its 26 SMs in a fixed round and never moves them (rounds 1 to 3).
- **One MMA in four SM clocks whatever the format** (`tools/probes/mma_rate.cu`, round 5; 14.8 M a ms at the quiet peak): f16 `m16n8k8` and
  `m16n8k16`, s8 and E4M3 `m16n8k32`, 2:4 sparse and block-scaled FP4 `m16n8k64`; FP32 sums and FP6 take eight. So the `sm_75`
  image pays twice per product here; a Turing card has its own rate. L2 access windows, programmatic dependent launch and
  `cp.async` for the FP16 window weights (+1.4 ms) gain nothing (`docs/reports/round5/scout.md`).
- The card copies at about 280 GB/s (1 GiB device copy in 7.0 to 7.7 ms, 2026-12-22).
- The P·V accumulator of the global attention overflows FP16 at 1440p (920 tokens) unless V is stored divided by 16;
  it is, on both paths.

## N8. Fused kernels and the multi-architecture build (2026-12-22)

**The four images.** The default build holds one image per architecture family and the CUDA runtime picks the newest
the card can run:

| Image | Cards | What it runs | Ever run on such a card |
|---|---|---|---|
| `sm_75` | RTX 20 | V2, two `m16n8k8` per step | its code as the SM75-only DLL, once, machine T, 2026-12-24 (§N20) |
| `sm_80` | RTX 30 | V2, INT8 `m16n8k32` by stage, else `m16n8k16` | no |
| `sm_89` | RTX 40 | V1, FP8 | no; it compiles |
| `sm_120` | RTX 50 | V1, FP8; V2 with `NR_FP16=1` | yes, machine A |

Kernels of a path an image does not run compile to empty bodies there and are never launched.

**`mma16`** (`fused.cuh`). One MMA step of every FP16 product covers 16 in k: two `m16n8k8` in the `sm_75` image, one
`m16n8k16` in the others. Both read the same words, so there is one memory layout (R2, R5).

**The first fused FP16 kernels** (`fused.cuh`) are no longer the default: §N13 replaced them. They run with
`NR_V2=0` (or one stage at a time with `NR_V2_ONEPASS=0`, `NR_MID16=0`), bit for bit the FP16 path of before round
v2:

| Kernel | Used for |
|---|---|
| `ffn_reg<C>`, `dw_project_reg<C>` | Feed-forward, residual, value projection; depthwise 3×3, projection, residual. C = 32 to 256, activations kept in registers from layer to layer. `NR_REG_MAX=n` limits them to n channels (0: the shared-memory kernels everywhere) |
| `fused_ffn<C, ROWS>`, `fused_dw_project<C, ROWS>` | The same at 512 channels, on shared-memory tiles |
| `fused_window_head<C>`, `fused_project_scatter<C>` | QKV projection and window attention, one CTA per window and head; output projection, residual, scatter |

On this old path the global blocks and the down and up linears are on cuBLAS. `NR_GENERIC=1` forces the cuBLAS route
for every block, `NR_DW_GENERIC=1` for the DWConv blocks only, `NR_DW32_OLD=1` selects the first 32-channel kernels of
`dwconv.cuh`. Measurements and the design notes of that day: `docs/measurements/2026-12-22.md`.

## N9. V1: FP8 E4M3 on SM89 and newer (2026-12-22)

On a card of compute capability 8.9 or newer, with the DWConv model, every block runs on
`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16`, with FP16 accumulation. The instruction and the two
conversions (`cvt.rn.satfinite.e4m3x2.f16x2`, `cvt.rn.f16x2.e4m3x2`) were probed on the RTX 5060 (KERNELS §K2):
accepted for `sm_89` and `sm_120`, results correct. `NR_FP16=1` runs the FP16 path of §N13 on the same card.

### Formats

- A k step is 32: four words of A, two of B. An accumulator holds two adjacent columns per lane, an E4M3 fragment
  four adjacent k. Converting two neighbouring column tiles gives a fragment whose k order within each 16 is
  `0 1 8 9 | 2 3 10 11 | 4 5 12 13 | 6 7 14 15`; the weights of every layer fed from registers have their K axis
  permuted to match when they are packed, so chaining needs no shuffle.
- Weights: E4M3, one power-of-two scale per tensor that puts the largest weight in [16, 32); the FP16 accumulator is
  multiplied by the inverse. Without a scale 34 to 60 % of the `contract` and `project` weights would fall below the
  smallest normal E4M3 value. The expand weights of the six 32-channel blocks are packed so that their scale is at
  most 1 (`NR_ONEPASS_EFLOOR`, default 16), which lets the SiLU run on the raw accumulator.
- **Terms.** With the `.qcal` file (§N11) one E4M3 term per weight is enough in every block. Without it the engine
  falls back by itself to two terms in `first`, `encoder.0.*` and `decoder.0.*` (the second term is the rounding
  error of the first; both share one accumulator). The lift, the head and the down and up linears keep two terms
  and the model's own weights (one-term linears: `NR_RS_ONE`, off, DECISIONS §D23). `NR_FP8_TERMS`,
  `NR_ONEPASS_TERMS` and `NR_RS_TERMS` override the counts.
- State: FP16 at 32 channels, in fragment order between the one-pass kernels; E4M3 bytes from 64 channels up, FP16
  at 1024. The full-resolution skip from `first` to `last` is stored as E4M3 bytes.

### The frame at the defaults

| Stage | Kernels | Notes |
|---|---|---|
| Input | warp and feature build on `feat32.cuh` | 16 bytes of features a pixel, stored as the lift's A operand with the constant features in a bias column |
| `first` | `first32_e4` | lift in front, 2×2 pooling behind |
| Four half-resolution blocks | two launches of `duo32_e4` | the two blocks of each side in one streaming kernel; `encoder.0.1` writes the 2×2 average of level 0, the decoder side takes the bilinear merge |
| 64, 128, 256 channels | `window_pair_e4`, then `dw_g` (`dw_b` at 64 and 128) | the window kernel also runs the feed-forward and value projection of the DWConv block behind it; its gather is pooling + down linear going down, the merge going up; `dw_g` has the up linear of the finer level |
| 512 channels | `level_e4` | one cooperative launch per direction |
| 1024 channels, eight blocks | `global_dense_e4`, attention | every operand in fragment order; expand as one CTA per SM, contract as nearly equal jobs dealt so every SM gets the same work (104 on machine A), QKV by workers that draw jobs; the linears into and out of the level on the same kernel |
| `last` and output | `last32_e4` | merge in front, head and compose inside |

The graph runs in bands of rows (§N15): 62 kernels, 17 of them in bands, 142 launches at 1080p. The older kernels of
each stage stay reachable through switches (§N19); all the round-4 switches at 0 give the engine of before round 4,
bit for bit, and `NR_QCAL=0 NR_ONEPASS=0 NR_RS_OLD=31 NR_WINDOW=0 NR_MID=0 NR_GLOBAL_OLD=1` gave the first FP8 path
of 2026-12-22 bit for bit when last checked (round 2, 720p, five frames with motion).

Blocks with two-term weights from 64 channels up (only through `NR_FP8_TERMS=2` or `3`) keep the first kernels of
`fp8.cuh` and `window_e4.cuh` (`ffn_e4`, `dw_project_e4`, `window_head_e4`, `project_scatter_e4`).

### Quality (QUANTIZATION §Q5, §Q8)

- Judged by `tools/quality/gate.py` against the FP16 output: full gate PASS, 154 of 154 frames identical to the
  engine of before, at every round since round 3 (latest 2026-12-25).
- On the six real frames (`pair_000000001950/…/curr.jpg`, 1080p, no history): MSE 8.7e-5 to 2.3e-4 against FP16 with
  the `.qcal` file, 2.1e-4 to 3.3e-4 without it (2026-12-22, round 2). The FP16 model itself changes its input by 9
  to 11 codes on average.
- **Darkening.** The FP8 picture is a little darker than the FP16 one. Calibrated rounding removed the part that
  came from the weights (round 2: mean signed difference on the six frames −2.14 to −1.13 codes, MSE 2.68e-4 to
  1.60e-4); what is left is the network's answer to the rounding noise of its E4M3 operands (2.6 % rms), which no
  rounding of weights removes. The user accepts it (DECISIONS §D17; the sign-off by eye is closed by §D48). Only
  training for the format removes it (DECISIONS §D10; weights trained for FP8: §N16).
- Where the loss comes from, one frame, each cause alone on the FP16 path (2026-12-22, diagnostics `NR_Q_WEIGHTS`,
  `NR_Q_STATE`, `NR_Q_VALUE`):

| Cause | MSE |
|---|---|
| E4M3 weights, all blocks, one term, rounded to nearest | 1.1e-3 |
| … `first` only | 7.0e-4 |
| … `encoder.0`, `decoder.0` only | 7.2e-4 |
| … `last` only | 1.1e-5 |
| … each of the 64, 128, 256, 512 levels | 0.9e-5 to 2.2e-5 |
| E4M3 weights, two terms everywhere | 1.8e-6 |
| E4M3 state, 32-channel levels | 1.6e-4 |
| E4M3 state, 64 to 512 | 1.4e-5 |
| E4M3 value field | 1.0e-5 |

  The kernels add nothing of their own: the FP16 kernels with E4M3-rounded weights give the same error as the FP8
  path. The loss is in the first 32-channel blocks, where K = 32 and the features are close to the image.
  `NR_FP8_MIN=64` keeps the 32-channel blocks on the FP16 kernels (5.5e-5 to 9.6e-5 on the six frames that day).

### Limits

- `sm_89` (RTX 40) compiles and has never run. There the round-3 one-pass kernels compile to 129 to 132 registers
  (three CTAs per SM instead of four).
- The 512-channel pair kernel (the path of `NR_LEVEL=0`) needs 87 KB of shared memory.
- The calibration covers one game (§N11).

## N10. Every stage on FP8 kernels of ours: 31.6 to 10.7 ms (2026-12-22)

Round 1: five tracks put every V1 stage on FP8 kernels of this project (`onepass32.cuh`, `resample.cuh`,
`window_e4.cuh`, `mid.cuh`, `nodes.cuh`, `global.cuh`) and took the frame from 31.6 to 10.7 ms. The current V1 path is
stated in §N9; rounds 2 to 4 replaced most of these kernels as defaults, and they remain as the paths of `NR_PAIR=0`,
`NR_GLOBAL_FM=0`, `NR_EDGE=0` and `NR_DUO=0` (§N19). The `.gcal` calibration that came with the global kernels is in
§N11, the findings that still hold in §N7. Detail, intermediate numbers and what was tried and dropped:
`docs/reports/round1/` and `docs/measurements/2026-12-22.md` ("Swarm round").

## N11. Second round: 10.7 to 7.95 ms, calibrated rounding (2026-12-22)

Round 2 took the frame from 10.7 to 7.95 ms: rows read ahead in the one-pass kernels, the pair kernels (`pair.cuh`),
the global stage in fragment order (`global_fm.cuh`), calibrated rounding. The kernels are stated in §N9; detail in
`docs/reports/round2/` and `docs/measurements/2026-12-22.md` ("Second round"). This section is the current statement
of the **calibration files**.

### `<weights>.qcal`: calibrated rounding of the block weights

GPTQ for the 240 weight matrices of the 30 blocks: the weights of a row are rounded one after the other and each
rounding error is compensated on the weights not yet rounded, through the second moments of the layer's input
measured on 64 calibration frames. The file holds FP16 tensors that lie on the E4M3 grid at the engine's scale; the
engine uses them as the source of every packing routine, whatever the layout. With it one E4M3 term is enough in
every block (§N9).

- `native/out/model_dwconv.fp16.qcal`, 220 MB, derived data, not for git. Read at start-up; its device memory is
  freed before the first frame. It belongs to one model file: a tensor whose name or size does not match is an error.
- **Without it** the engine runs two-term weights and the `.gcal` rounding, slower and with a larger error (8.27
  against 7.95 ms when both were measured, in round 2; MSE in §N9); the log says `NOT FOUND` on the `path:` line.
- `NR_QCAL=path` names another file, `NR_QCAL=0` none. The header carries the term counts the file was made for
  (`NR_FP8_TERMS`, `NR_ONEPASS_TERMS`, `NR_RS_TERMS`) and a mask of one-term linears (`NR_RS_ONE`); the variables
  still override them. A file without tensors only carries the counts (§N16).
- The lift, the head and the down and up linears are not in the file. A calibrated down or up tensor is taken only
  for a level that runs one term.
- To rebuild it:

      # second moments of every linear layer's input on the emulated V1 path, 64 calibration frames (13 min, 1.4 GB)
      .venv/Scripts/python.exe tools/qcal/collect.py native/out/model_dwconv.fp16 pair_000000001950 hess64.pt 64
      # calibrated rounding of every block tensor, one term everywhere (4 min); the engine reads <weights>.qcal
      .venv/Scripts/python.exe tools/qcal/gptq.py native/out/model_dwconv.fp16 hess64.pt native/out/model_dwconv.fp16.qcal --set all

  Calibration frames are `curr.jpg` of every second pair minus the six test frames and six held-out frames
  (`tools/qcal/frames.py`). `tools/qcal/emu.py` is a PyTorch emulation of the V1 path, used for statistics only; it
  applies the same scale floor as the engine, so the tensors lie on the grid the engine uses. `--set all+rs` also
  calibrates the down and up linears for one term (not the default, DECISIONS §D23).
- The calibration covers one game (all 150 pairs).
- The intensity default is to become 1.25 (DECISIONS §D47, to build): the `.qcal`, the gate and the examples are to
  be looked at again at that intensity.

### One weight file for every path (DECISIONS §D49)

`python tools/qcal/merge.py <weights> <out folder> [--bytes]` writes the model with the `.qcal`'s tensors in place of
its own (240 of 358 tensors, 98.5 % of the values), a `.qcal` that is a header only (the weights are on the grid as
they are; it carries the term counts) and a copy of the `.gcal`. With `--bytes` the file is "CNRE4M3": a tensor on one
E4M3 grid is one byte per value with its exponent, the others FP16; `load` expands it to the same bits (113 MB where the
model and its `.qcal` took 223 + 220; the Python tools read "CNRFP16" only). On these weights the FP8 path is at the
gate's numbers of before but not at its bytes, and the FP16 path is 1.3e-5 to 5.4e-5 from the exact model (ledger,
2026-12-25): the product runs them on every card. Since DECISIONS §D51 they are also the development files and the
gate's base: `native/out/model_dwconv.fp16` is the merged file in its FP16 form, and the exact model with its `.qcal`
is in `native/out/model_exact/`, from which `collect.py`, `gptq.py`, the PyTorch comparison and `merge.py` start.

### `<weights>.gcal`: rounding of the global blocks' weights

One-term E4M3 weights rounded to nearest darken the image by about 2 codes at 1024 channels: a fixed per-channel
offset sum(e_k · mean_k), because layer inputs have non-zero means. `<weights>.gcal` holds the measured mean and
variance of each input channel of the global layers, and the packing minimizes that offset (`pack_calibrated_e4m3`).
It is what the engine uses for the global blocks when there is no `.qcal`; without either file the rounding error
is diffused along each row. `NR_GLOBAL_CALIB=path` names another file. To write one:

    NR_STATS=1 NR_GLOBAL_CALIB_OUT=native/out/model_dwconv.fp16.gcal .venv/Scripts/python.exe \
        tools/calibrate_global.py --dll native/out/compact_nr.dll --weights native/out/model_dwconv.fp16 <image>...

Left set, the two variables slow every later run down. Statistics and this calibration run on the staged kernels of
`global.cuh`.

## N12. Third round: 7.95 to about 7.8 ms, run-time intensity, a quality gate (2026-12-22)

Round 3 (`docs/reports/round3/`) gained 0.32 to 0.46 ms on the V1 frame and brought three things that are stated
here as they are today. Its kernel changes (four CTAs per SM in the one-pass kernels, the pooled field written by
`encoder.0.1`, the job table of the global contract) are part of §N9.

- **Run-time intensity** (`nr.h`; MODEL §M4). `NR_INTENSITY = 4` in `NrFrame.flags` and `float intensity`: neural =
  clamp(frame + head_rgb · intensity / 2, 0, 1), intensity clamped to [0, 2]; without the flag, 1.0. It is a
  per-frame `residual_scale` read by every compose; no graph, weight or object is rebuilt and the cost is not
  measurable (+0.006 ms mean). Bit-identical to before without the flag and at 1.0, on every path. The default of
  the DLL and the hosts is to become 1.25 (DECISIONS §D47, to build).
- **Run-time parameters** (`nr_set_params`, `NrParams` in `nr.h`; MODEL §M9). A change uploads a few kilobytes on the engine's stream and rebuilds nothing.
- **Registers.** Four CTAs per SM in the one-pass kernels need at most 128 registers and 24 576 bytes of shared
  memory a CTA. After any change to those kernels or to `compose_pixel`, build with `-Xptxas -v` and check; the
  current limits per kernel are in §N15.
- **One-term down and up linears** exist and are off (`NR_RS_ONE`; DECISIONS §D23).

## N13. Round v2: the V2 path (FP16) on kernels of ours, 37.6 to 18.0 ms (2026-12-23)

The FP16 path is what the `sm_75` and `sm_80` images run (RTX 20 and 30), and what `NR_FP16=1` selects on a newer
card. Round v2 (`docs/reports/v2/`) put it on kernels of this project; the merge swarm (`docs/reports/merge/t8.md`)
added the 16-byte feature pixel, the compose inside `last` and the bands; merge swarm 2 added launch geometry
(§N18). Timings: §N20.

### What it is

Every product goes through `mma16` (§N8): the prescribed `m16n8k8` pairs in the `sm_75` image, one `m16n8k16` of the
same words in the others (R2, R5). FP16 operands, state, weights and accumulation (R3). No `cp.async`, no FP8, no
conversion instruction, no `ldmatrix`; nothing on cuBLAS with the defaults (it is created on first use, §N16).
**An FP16 `m16n8` accumulator pair already is half of the A fragment of the next layer**, so there is no conversion
and no permutation of the K axis anywhere: a state has one form, and an epilogue stores what the next kernel loads.

| Stage | Kernels | Notes |
|---|---|---|
| Input | `features_h16` | 16 bytes of features a pixel, on `feat32.cuh`'s arithmetic (`NR_V2_EDGE` bit 1; without it `features_h`, 32 bytes) |
| 32 channels | `onepass32_h<WARPS, MODE, PLACE, …, EDGE>`, six launches | One kernel per block: a CTA of four warps owns a strip of 64 pixels and marches down its rows, rows read one step ahead, states in fragment order. Folded in: the lift in front of `first` (through a host-computed `expand × lift` matrix), 2×2 pooling behind `first` and `encoder.0.1`, the merges in front of `decoder.0.0` and `last`, the head and the compose behind `last` (`NR_V2_EDGE` bit 2, `compose_half16`; without it `compose4`). The weights are a 20 480-byte table per block read as 512 contiguous bytes per warp |
| 64 to 512 channels | `window_pair16`, then `dw16` | One CTA per window: gather (own state, or the pooled field + down linear, or the decoder merge), window feed-forward, QKV, attention, projection, then the feed-forward and value projection of the DWConv block behind it, scatter. `dw16`: depthwise 3×3 with a sliding window, projection, residual, the up linear of the finer level. A window's tiles are in shared memory at 64 channels and in a window-private slot of a global scratch buffer at 128 to 512: a 256 or 512-channel window does not fit a Turing SM. The encoder's expand reads the pooled operand through a host-computed `expand × down` matrix |
| 1024 channels | `global_dense_h`, `global_attention_h` | Weights, activations, state, Q, K and V in fragment order; contract and project through the job table; the global weights are reordered in place (no second copy of the 200 MB) |

- **Placement.** Where the 32-channel weight table lives (`PLACE`: shared memory, expand in registers, value in
  registers) is chosen per launch as the placement that puts the most CTAs on an SM of the card the engine runs on
  (`cudaOccupancyMaxActiveBlocksPerMultiprocessor`), and the rows per CTA from the SM count (`Engine::band16`, whose
  throughput table is machine A's). `NR_V2_PLACE`, `NR_V2_BAND` and `NR_V2_SHAPE` fix them; `NR_V2_INFO=1` and the
  log print them.
- **Bands.** The FP16 graph runs in bands of rows through `flow.cuh` as V1's does (§N15): `NR_V2_FLOW` (default 6;
  0: the captured chain), `NR_V2_FLOW_ROWS` (80), `NR_V2_FLOW_FIRST` (0.3). The global stage stays whole kernels. The
  log at 1080p: "66 kernels, 23 of them in up to 6 bands of rows: 171 launches". Every level has its own stretch of the
  windows' scratch buffer and of the value field. The global stage, 43 of the 66 kernels, is still a chain.
- **Bit identity.** `NR_V2_EDGE` and `NR_V2_FLOW` give the same bytes in every state. `NR_V2=0` is the FP16 path of
  before round v2, which differs within one code. `NR_MID16=7` and `NR_V2_ONEPASS=0` are **not** the default
  picture (6 of 6 frames differ; both are valid roundings within a code of PyTorch).
- `NR_V2_EDGE` is 0 at half resolution and without the one-pass kernels. With `NR_ONEPASS_POOL=0` the level-0 state
  stays in natural order and the 64-channel window kernel pools it itself.
- `NR_REG_MAX`, `NR_Q_STATE`, `NR_Q_VALUE`, `NR_STATS` act on the old kernels only: set `NR_V2=0` with them, and with `NR_DW_GENERIC`,
  `NR_FUSED32` or `NR_INT8_32`, which leave the global kernels on. `NR_GENERIC` turns the new kernels off by itself.
- **Card memory at 1080p: FP8 346 MB, FP16 498**, the CUDA context 91 more (`lean_path`, `lean_path16`); with a switch that asks for other
  kernels 1162 and 1006 (logged). Buffers that never live at the same time share memory: a kernel that uses another one has to be entered in
  `allocate_shared` or `allocate_shared16`, then `verify8`, `verify16`. (Note 2026-12-27.)

### Registers, shared memory and CTAs per SM on Turing

Built with `-Xptxas -v` (full table: `docs/measurements/2026-12-23.md`; the kernels of the merge: `t8.md`). A Turing
SM has 65 536 registers, 64 KB of shared memory and 16 CTAs. **Computed, not measured**, except the first row, which
the log of machine T confirms (2 CTAs of 4 warps per SM on the six 32-channel launches, 2026-12-24):

| Kernels | Registers (`sm_75`) | Shared memory | CTAs per Turing SM |
|---|---|---|---|
| `onepass32_h`, the placements the engine picks there (other placements compile to up to 228) | 123 to 139 | 26.0 to 31.6 KB | 2 of four warps (3 on the RTX 5060) |
| `window_pair16` 64 / 128 / 256 / 512 | 70–72 / 76–86 / 102–146 / 108–110 | 32 / 8 / 16 / 32 KB | 2 / 5 / 3–4 / 2 |
| `window_duo16a` 128, `window_duo16b` 256 (two windows a CTA; `m16n8k16` only, §N21) | 80, 128 | 16, 32 KB | not launched there |
| `dw16` 64 / 128 / 256 / 512 | 66–72 | 32 / 16 / 32 / 32 KB | 2 / 4 / 2 / 2 |
| `global_dense_h` (5,1,·,1) / (6,2,·,2) | 108–110 / 188–191 | 0 / 12 KB | 16 / 5 |
| `global_attention_h<2,3>` | 96 | 0 | 10 |

Nothing needs more than a Turing SM has, and no default shape uses the shared-memory opt-in. The 64-channel shape
(eight warps) was chosen with the SM held to Turing's two CTAs.

### Rules for whoever changes an FP16 kernel

- It must be registered in `flow.cuh` **and in the access model of `tools/verify16/verify16.cpp`**
  (`sh tools/verify16/build.sh`; it must end with "no conflict in any plan" on both FP16 builds). The log must say 66
  kernels, 23 in bands, 171 launches at 1080p. **A band does not wait for bands far below it**: a buffer that two levels use needs a region for
  each, even when the later one uses only its first rows.
- `onepass32_h` has a fifth template argument (`EDGE`) and a tenth argument (`Compose32`); `dw16` a tenth (`start`).
- The gate's FP16 check asks for the bytes of the base. A change that reorders sums is judged by
  `tools/replay/replay.py` against PyTorch (max 1 code, MSE 5e-7 with history) and stays off by default. The check
  fails against a base older than round v2 unless run with `--env NR_V2=0`.
- Bit identity of the SM75-only DLL: `tools/quality/same.sh` (§N5).

### Limits and open points

- **Machine A does not describe Turing or an RTX 30** (§N20). The SM75-only DLL there is `sm_75` code compiled by
  Blackwell's JIT: 100 KB of shared memory per SM (Turing: 64 KB), three CTAs where Turing holds two, another MMA
  rate, 26 SMs (Turing: 30 to 68), a larger L2. What a Turing card has answered so far: §N20.
- `NR_G16` on in the `sm_75` image rests on reasoning (DECISIONS §D25): machine A cannot show it (§N7). The kit times it on a Turing card (§N16).
- Two half-resolution blocks in one kernel (`duo32_e4` on V1) were not built: one CTA on a Turing SM, for a bound of 0.18 ms on machine A.

## N14. The engine's log file (2026-12-23)

The engine keeps a log (`native/log.cuh`), so that a tester's report says which DLL, weights, path and size ran.

**Where.** `compact_nr.log` next to the DLL (in a deployed copy: `compactnr\compact_nr.log`); if that folder cannot
be written, `%TEMP%\compact_nr.log`. `NR_LOG=<file>` names another file; `NR_LOG=0` turns the log and its timing
events off. Appended to by every engine; started again past 4 MB.

**What a run writes.**

- `nr_create`: the size asked, the CUDA device, the DLL's build date and kind (SM75-only or multi-architecture).
- The card: name, compute capability, SMs, registers and shared memory per SM, free memory, CUDA driver.
- The weights file, without its folder, and **which model it is** (DWConv, or the attention model of version 1).
- `frame:` the working size (with `NR_PADDING=small` it says so).
- `path:` **the path the engine chose**: V1 FP8 with each stage's kernels and which of the three `.qcal` cases
  applies (found with tensors, found without, `NOT FOUND`), or V2 FP16 with the image's MMA (`m16n8k8` or
  `m16n8k16`) and the three kernel groups of §N13. A `WARNING` line when the weights are not the DWConv model, when
  part of the FP16 path runs the kernels of before round v2, when `NR_PTX8` runs weights not trained for FP8, when
  the card is full.
- On the FP16 path, each one-pass launch of the captured frame: grid, rows per CTA, weight placement and **CTAs per
  SM on that card**.
- `switches:` the `NR_*` variables the process was started with, and what a plan file gave and what was refused
  (§N17); the graph's node count, kernels, bands and launches; the time to create the engine.
- **The network's time on the card**: the first five frames one by one, then one line per 1000 frames (mean,
  minimum, maximum, and how often the host submits a frame), and a total when the engine is destroyed. Two CUDA
  events on the engine's stream around the launch, read without waiting when the next frame is submitted; a frame
  still running then is not sampled.
- Every error of `nr_create`, and the first 20 of `nr_enqueue`.
- Whatever the diagnostics print to stderr (`NR_PROFILE`, `NR_NODES`, `NR_STATS`, `NR_V2_INFO`, `NR_FLOW_INFO`,
  `NR_GDIAG`, the benches) is copied into the log, so `NR_PROFILE=4` or `NR_NODES=1` plus the log file is a full
  report.

**Cost.** Not resolved by the interleaved bench (2026-12-23); output bit-identical.

**Not logged.** The adapter (`vodka_bridge.cpp`) writes its frame lines to stderr, which the host redirects to
`logs\play.log.err`. The NGX layer has its own log (INTEGRATION §I19).

**The first report from an RTX 2080 Ti** ("about 100 ms a frame", 2026-12-23) was the author's engine as received on the attention model (ledger); it says
nothing about this project's kernels, but for one fact: a CTA of `fused_transform32` needs 45 056 bytes, so a Turing SM holds one of four warps.

## N15. Round 4: the V1 frame from 8.0 to 6.4 ms, bit-identical (2026-12-24)

Round 4 (`docs/reports/round4/`; `integ.md` is the merge's) took the V1 frame from 8.182, 8.193, 8.187 to 6.430,
6.413, 6.416 ms with every output bit-identical. Its kernels are part of §N9. This section states the graph in
bands and the rules that came with it.

**The graph in bands** (`flow.cuh`, `NR_FLOW`, default 6). The captured graph is not a chain: kernels outside the
global stage run as up to six bands of rows, and a band waits only for the bands that hold its input rows, so the
SMs no longer idle at the end of every launch. `NR_FLOW=0` is the captured chain. `NR_FLOW_INFO=1` prints the bands;
`NR_NODES=2` stamps the nodes inside the frame. `NR_FLOW_DUO=<bands>:<share>:<skew>` sets the bands of `duo32_e4`;
`NR_FLOW_DOWN` and `NR_FLOW_UP` (bands per level, six numbers separated by `,`) gained nothing in twelve settings. The first band
ends at `NR_FLOW_END` percent of the rows (20). Rows of the decoder below the picture that nothing reads are not launched (`flow::trim`).

**Switches of the round** (all on by default; all six at 0 give the engine of before, bit for bit): `NR_FLOW=6`,
`NR_EDGE=7`, `NR_DUO=1`, `NR_LEVEL=8`, `NR_DWB=3`, `NR_GLOBAL_TEAMS=3` (§N19).

**Rules for whoever changes a V1 kernel**

- `flow.cuh` knows the kernels by name and argument position. A new or changed kernel must be registered there (rows
  read, first row, how a band is launched); an unknown one is launched whole, which is correct and slower. **The log
  must say 62 kernels, 17 in bands, 140 launches at 1080p.**
- Then run the race checker with its access model updated in the same commit: `tools/verify8` for V1, `tools/verify16` for the FP16 graph
  (§N13). A kernel missing in the lists of names of `bands.h` and `flow.h` is planned whole; both checkers now fail on it.
- `level_e4`'s CTAs wait for each other on counters inside a cooperative launch, with a watchdog of about 0.1 s a
  launch. `NR_LEVEL=0` removes it for 0.07 to 0.10 ms, same picture. The watchdog has never been seen firing inside
  the engine.
- Registers: `duo32_e4` at most 168, `first32_e4` and `last32_e4` 128, `dw_b` 127 (`-Xptxas -v`, §N12).

**Between the nodes and the frame**: nothing is left when the card is not saturated; the paced banded frame is at the sum of its nodes. The 0.8 to 1.1
ms more back to back come with the laptop's power limit (round 5, `meas.md`). DRAM does not bound the 32-channel kernels.

**Open: an engine is now and then created slightly different.** 1 of 145 fresh processes of the engine of before
round 4 gave another picture in every frame (at most 39 codes, MSE 1.6e-5). The upload fault of §N7 may be the cause;
0 of 120 with the fix does not prove it. An earlier DLL was also not run-to-run deterministic at 320×192 on the smoke
sequence (round 1). Next step: a checksum of every device allocation at the end of `initialize`.

**Not merged**: `quant` (`quant.md`), a retrained narrower network, WORSE on three sets. `prune`'s 16-channel ends: §N21.

## N16. First engine changes of the merge with nr-dropin (2026-12-24)

DECISIONS §D28 to §D30. Four things, all current:

- **`NR_PADDING=small`** (read once, at creation; off by default because it changes the picture a little). The picture is rounded up to 64 both
  ways instead of the network's own rule (64 or 128): 1920×1088 instead of 1920×1152 at 1080p, as nr-dropin's `padding = small`. Sizes whose rule
  already gives 64 (720p, 1440p) do not change. The gain is less than the 5.6 % of rows left out: at 34, 68 and 136 rows the window levels launch
  as many windows as at 36, 72 and 144. Gain and gate: §N21; on machine T: §N20.
- **A `.qcal` without tensors.** The term counts of the file's header are taken whether it carries tensors or not.
  With none, the weights are packed as they are, one E4M3 term where the header says so: that is how weights trained
  for FP8 run (`dropin_qat_v5.fp16`; `tools/dropin_pack.py` writes the file; QUANTIZATION §Q9, DECISIONS §D29).
- **cuBLAS on first use** (`compile.cmd` `/DELAYLOAD`, `engine.cu` `ensure_blas`). The DLL does not need
  `cublas64_<n>.dll` and `cublasLt64_<n>.dll` beside it: no default path calls cuBLAS. A path that does
  (`NR_GENERIC=1`, `NR_G16=0`, `NR_MID16=0`, the attention model) fails at creation with a message that names the
  two files when they are missing. `NR_BLAS_EAGER=1` creates cuBLAS at creation as before. A DLL built with
  `-NoCublas` (`NR_NO_CUBLAS`, the one-file DLL) refuses those paths.
- **The tester's script, `tools/bench/card.py`** (standard library only; DECISIONS §O22): a fresh process per setting, a warm-up run that is not
  reported, the default again behind the eighth run and at the end, the settings in the order of §N21's stand-in, a table of every kernel; the file
  `card_result.txt` is written after every run and holds no folder name.
- **The whole test of a card, `tools/card_test.py`** (any RTX card, no game): `selftest.py`, `card.py` at 1080p, the FP8-trained weights
  when `model_fp8.fp16` is there, `tune_card.py`, and the default against the plan; one file comes back, `card_test_result.txt`. `--quick`
  leaves the tuner out, `--sizes` adds sizes to the one cards are compared on (1080p; user, 2026-12-25). `sh tools/make_kit.sh --cards` makes
  `native/out/kit_cards.zip` around it with the one-file DLL as `compact-nr.dll`, which holds the 128 `sm_75` variants of the RTX 20 pack
  (`NR_PTX_VARIANTS`): the test searches them on an RTX 20 and nowhere else. The pre-release carries it as the folder `card-test`
  (`loader\package.ps1`).

## N17. The merge swarm joined: the FP16 path in bands, nr-dropin's kernels in the engine, the plan file, the options, one file (2026-12-24)

DECISIONS §D33 to §D37. Reports: `docs/reports/merge/t1.md`, `t3.md`, `t4.md`, `t5.md`, `t8.md`, `integ.md`. The
FP16 path's part (`NR_V2_EDGE`, `NR_V2_FLOW`, track `t8`) is stated in §N13.

### nr-dropin's kernels inside the engine

- `native/ptx.cuh`: the kernels `embedded[]` names are generated by the vendored generators at build time
  (`tools/ptx/build.py --embed`), written as text into `native/build/ptx_embed.cpp` with both MIT notices, loaded
  with `cuModuleLoadDataEx` at creation and launched on the engine's stream, so they are nodes of the frame's graph.
  Text, not assembled code: 18 ms for 11 kernels with the driver's cache warm, 1.8 s the first time on a machine.
- **`NR_PTX`** (mask, default 0; FP16 path, both images; its `m16n8k16` kernels, or its `m16n8k8` kernels in the
  `sm_75` image) and **`NR_PTX8`** (V1): the bits and what each costs are in §N18. `NR_PTX_PICK="<family>=<kernel>,..."`
  names a variant by hand.
- **Within the FP16 tolerance of PyTorch, not the bytes of the default** (1.3 to 1.7 % of the values differ by one
  code): off by default (DECISIONS §D33, §D38), and judged by the replay, not by the gate's FP16 check.
- To add a kernel: its name in `embedded[]`, a `load` in `Engine::ptx_setup` under the stage's bit, a launch at the
  call site with the arguments in the order of the generator's "Params:" line (`t1.md`, "For T2";
  `tools/ptx/check_global.py` and `check_level512.py` are the references for the argument lists).

### The plan file and the tuners

- The engine reads `compact_nr.plan` beside the DLL when it is created (`NR_PLAN=<file>`; `NR_PLAN=0`: none;
  `native/plan.cuh`). `NR_X=v` lines are taken **where the environment does not set the switch, and only for the switches marked P in §N19 (the list
  `allowed`) with a value in its range**.
- `card = <name>` binds the file to a card, `[<width>x<height>]` a section to an output size, `build = <text>` to an
  engine build: an engine whose `nrplan::plan_build` (`nr_plan_build()`) is another does not use the file.
  `ptx.<family>.<M>x<N>x<K>=<kernel>` chooses a variant embedded in the DLL (`Engine::ptx_pick`), also an attention
  variant of nr-dropin with another warp count (the launch takes its grid from the variant's block size; every warp
  count 4, 8, 12, 16 gives the default's bytes).
- **A plan cannot change the picture** (DECISIONS §D35; but for `NR_INT8`, §D58). What it took and what it refused is on the log's
  `switches:` line. No file: the defaults, or the next line.
- **Built-in plan for the RTX 20** (`builtin_plan.cuh`; DECISIONS §D45, step 1), without a file or `NR_PLAN=0`: `NR_G16_CUT` and `NR_V2_ROWS=8` by SM count and
  size (720p, 1080p, 1440p). **Not measured on this family**: computed (`tools/turing/plan.py`), timed on the stand-in ([note](measurements/2026-12-27.md)).
- Rules: a switch goes into `plan.cuh`'s list `allowed` only if every value in its range gives the same output bit
  for bit; it is then read through `plan_.env()`. Whoever changes the meaning, default or range of a switch of
  `allowed`, or the names of the embedded variants, changes `plan_build`.
- `sms = <n>` and `driver = <version>` bind a plan to the SM count and the display driver. **A plan in memory**: `nr_create_ex` (`nr.h`) takes the
  text of a plan in place of the file; `nr_plan_used` says what was taken. One DLL makes any number of engines with different plans.
- **Tuners.** `tools/tune_engine.py` races the settings of the list against the default on paced frames, bytes first, and writes a plan only when
  data that selected nothing pass its rule (its head). `tools/ptx/tune_ptx.py` tunes nr-dropin's kernels from a pack of candidate texts that
  `tools/ptx/candidates.py` makes. Both need only Python's standard library and the display driver; `tools/tune_card.py` runs both on a tester's machine.
- **No plan file ships.**
- **The DLL tunes itself** (DECISIONS §D45, step 2): a prototype, off (`NR_SELFTUNE=1`, `ngx/src/selftune.h`). A second engine beside the running one
  (0.4 GB more at 1080p on FP8) is checked and timed on one frame in eight. Two pictures come late at each creation; never run in a game (`reports/round5/selftune.md`).

### Options, all off by default in the development builds

- **`NR_RESOLUTION=half`** (`halfres.cuh`; read at creation): the network on half the width and height, between `half_features` (the mean of 2×2
  pixels) and `half_compose` (the head enlarged bilinearly); history, warp and blend at the picture's size. V1 2.85 to 2.90 ms at 1080p, FP16 `m16n8k16`
  4.7 to 4.8 (2026-12-24). **Gate: FAIL by the synthetic set, WORSE elsewhere**, 35 to 36 dB from the full-resolution picture. Not
  below 640×360. The log: "63 kernels, 16 of them in up to 6 bands of rows". A hidden option, with no setting in a host and no rung in
  the chain (DECISIONS §D44); `verify16` has not been run at half resolution.
- **`NR_FALLBACK=1`** (`fallback.cuh`; `2`: each path also at half resolution): creation falls from the card's best
  path to the FP16 path to an engine without a network whose every frame is a device copy of the input; a frame that
  throws ends in a copy and `nr_enqueue` returns 0. `nr_path()` names what runs ("none: ..." for the last rung); the
  NGX layer reads it (INTEGRATION §I19). The chain leaves a rung that has less than 32 MiB free behind creation.
  `NR_FAIL_AT=<step>[:<n>]` forces failures (steps `load`, `module`, `memory`, `capture`, `check`, `frame`, `frames`;
  `options.cuh`), in engines the chain makes only (`tools/chain_test.py`). `NR_FALLBACK=1` is the default of the
  one-file DLL (DECISIONS §D43); the engine alone keeps it off.
- **`nr_self_test`** (export; `tools/selftest.py`, standard library only): each path on a built-in moving picture
  with history; a hash per path, sanity of the history, FP8 against FP16 inside the gate's bounds. Hashes are
  recorded for compute capability 12.0 only (`tools/selftest_expected.txt`).

### One file

`ngx\build.ps1 -OneFile` gives `ngx/out/onefile/nvngx_dlssnr.dll`: the engine and the NGX layer in one DLL, built
with `build.ps1 -NoCublas -Objects ... -Link ...` (§N5); `-OneFile -Sm75Only` gives `ngx/out/onefile_sm75/`. It is the
product (DECISIONS §D41); `compact_nr.dll` with the two-file NGX DLL stays the development build. `-OneFile -Weights
<file>` links a weight file with its `.qcal` and `.gcal` into the DLL (`ngx/out/onefile_model/`, `embed.cuh`): 163 MB
with the file of §N11, the engine ready in 0.59 s from it; a weight file beside the DLL wins over the one inside. What it exports,
where it looks for the weights, what it does when the network cannot run (DECISIONS §D42): INTEGRATION §I19. It ran
in the game on 2026-12-25 (§N20).

## N18. Merge swarm 2 joined: nr-dropin's whole FP16 path in the engine, two stages of its FP8 path, launch geometry for cards with other SM counts (2026-12-25)

Reports: `docs/reports/merge/integ2.md` first, then `p16`, `p32`, `p8`, `f16`, `pack`. DECISIONS §D38 to §D40.
**Everything in this section is off by default**; with no switch set the engine is bit for bit and as fast as before
on all three paths. Timings: machine A, 1080p, quiet machine, `ab.py 120`, three runs, paired to the engine of
before (10.96 to 11.06 ms and 15.81 to 15.86 ms in these runs; each ±0.01 to 0.02).

### nr-dropin's FP16 path (`NR_PTX`)

Bits: **1** the global blocks' feed-forward, **2** their QKV, attention and projection, **4** the 512-channel level,
**8, 16, 32** the levels of 256, 128 and 64 channels (each with the down linear into it and the up linears into and
out of it), **64** the four half-resolution 32-channel blocks, **128** `first` and `last` (`native/ptx32.cuh`).
**`NR_PTX=255` runs every block of the network on nr-dropin's kernels**: its `ptx_v2` in the `m16n8k16` images, its
`ptx_v2_k8` in the `sm_75` image, the generators' text unchanged. Still ours in it: the feature kernel
(`ptx32_features`, writing nr-dropin's 16-byte pixel) and `compose4` (its own are GLSL and are not taken), two small
poolings and the linear out of the global stage (0.03 ms together), the graph and the history. 132 kernels (`sm_75`
image: 138) as one chain: no band.

Within the FP16 tolerance of PyTorch in every combination run (max 1 code, 3.9e-7 to 5.0e-7 of MSE with history,
both sequences, both FP16 builds), not the default's bytes.

| `NR_PTX` | On nr-dropin's kernels | `m16n8k16`, paired (ms) | SM75-only DLL on A, paired (ms) |
|---|---|---|---|
| 16 | 128 | +0.397, +0.401, +0.398 | +1.017, +1.049, +1.050 |
| 32 | 64 | +0.333, +0.336, +0.321 | +0.490, +0.529, +0.506 |
| 64 | 32 channels, half resolution | +0.810, +0.798, +0.790 | +0.933, +0.957, +0.966 |
| 128 | `first`, `last` | +0.956, +0.942, +0.950 | +1.469, +1.478, +1.469 |
| 255 | **every block** | +2.188, +2.178, +2.167 | +4.461, +4.514, +4.522 |
| 255, `NR_V2_FLOW=0` on both sides | | +1.171, +1.170, +1.170 | +3.276, +2.696, +2.685 |

- nr-dropin's global stage is slower than ours by the nodes (2.90 against 2.65 ms), its 512 and 256-channel levels are faster.
- **Why every bit lost on this card**: a PTX kernel was launched whole, so a stage on them left the bands of `NR_V2_FLOW`. Since round 5
  bits 4 and 8 run in the bands and gain (§N21; the table is from before); bits 16 to 128 are slower by the nodes too.
- **No conversion at any boundary.** From 64 channels up both engines keep the state in natural order; a 32-channel
  state differs by a permutation of the channels, which goes into the weights on the host (`ptx32::Order`). Bit 32
  puts level 0 in natural order and writes no pooled field; bit 64 does the same from its side; the two agree when
  both are set.
- On a Turing SM nr-dropin's `m16n8k8` 32-channel kernels hold four CTAs of eight warps where `onepass32_h` holds two
  of four (computed, `p32.md`): the reason to time them on the tester's card, which decides a default for Turing
  (DECISIONS §D38).

### Two stages of nr-dropin's FP8 path (`NR_PTX8`)

Mask, default 0, V1 path, SM 8.9 and newer: 1 the eight global blocks, 2 the 512-channel level (`native/ptx8.cuh`
holds the one kernel of ours they need). These kernels take a weight as the E4M3 byte of its value, with no scale:
**they are for weights trained for FP8** (`dropin_qat_v5.fp16`: gate PASS for 1, 2 and 3; DECISIONS §D39). With the
original model the gate says FAIL for 1 and 3, WORSE for 2; the log warns. On machine A they add +0.269, +0.270,
+0.278 ms (1), +0.089, +0.074, +0.085 (2), +0.354, +0.361, +0.369 (3) to a V1 frame of 6.05 to 6.08 ms. No plan
variant helps `NR_PTX8=1`.

### Launch geometry of this engine's FP16 kernels: every value gives the default's bytes

| Switch | Values | Effect |
|---|---|---|
| `NR_G16_CUT=e:c:q:p` | 0 to 32 each, 0 = today's launch | expand, contract, QKV, project of the global blocks as a job table of that many CTAs per SM; refused with a log line when the layer does not cut that way |
| `NR_G16_TEAM`, `NR_G16_ROUNDS` | 1 to 16, 1 to 64, four numbers | with `NR_G16_CUT`: jobs side by side in a CTA, jobs one after the other |
| `NR_G16_ATT=w:m` | 1:1, 1:2, 1:3, 2:2, 2:3 (default), 4:2 | global attention: warps a CTA, query tiles a warp |
| `NR_V2_ROWS` | mask, 8 = 512 channels, 4 = 256 | a window block as `window_front16` + `window_back16`, whose CTAs own row tiles, not windows: any number of CTAs |
| `NR_V2_ROWS_CTAS=a:b` | 0 to 64, 0 = automatic | CTAs per SM of those kernels at 512 and 256 channels |

The lists are separated by `:`. For a card the default launches do not fill: on 68 SMs `global_jobs` finds no table for contract and
project (96 CTAs: 28 SMs with two, 40 with one) and the 512-channel level has 40 CTAs.

The plan may set all of them; `tune_engine.py` searches three. Defaults on the RTX 20 only (§N17; DECISIONS §D40).

### Rules for whoever changes the engine now (beside those of §N13, §N15 and §N17)

- A stage on nr-dropin's kernels is compared twice: with the bands (what the user gets) and with `NR_V2_FLOW=0` on
  both sides (whose kernels are faster).
- **A new combination of `NR_PTX` bits goes through `tools/verify16`**, not only through the replay: a race can leave
  the picture right on this card. One was found that way at the join, with `NR_PTX=8` (and, by the same arithmetic,
  16 and 24): `flow::separate` kept room for the first decoder merge's up field only. Fixed (the room is that of the
  largest field read unmoved); the default path never had it.
- The channel order of a 32-channel state handed to nr-dropin's kernels is a property of the weights given to them:
  a change of this engine's fragment order must change `ptx32::fragment_channel` with it.
- A stage on nr-dropin's FP8 kernels keeps tensors and E4M3 weight bytes of its own (`ptx8_bytes`) and meets this
  engine where values are plain (FP16 state, unscaled E4M3 state).

## N19. Switches

All are environment variables read when the engine is created, unless marked as build variables. They must be set
before the DLL is loaded (§N7). A switch marked **P** may also come from the plan file (§N17): every value in its
range gives the same picture bit for bit. "Old" means a path kept for comparison.

### Path, files, options

| Switch | Default | Meaning | Section |
|---|---|---|---|
| `NR_FP16=1` | off | The FP16 path on a card that has the FP8 path | §N9, §N13 |
| `NR_ALLOW_NEWER_SM=1` | off | The SM75-only DLL accepts a newer card; development only | §N5 |
| `NR_QCAL=path`, `NR_QCAL=0` | `<weights>.qcal` when it exists | The calibrated weights file, or none | §N11 |
| `NR_GLOBAL_CALIB=path` | `<weights>.gcal` when it exists | The global blocks' calibration | §N11 |
| `NR_GLOBAL_CALIB_OUT=path` with `NR_STATS=1` | off | Write a `.gcal` | §N11 |
| `NR_LOG=<file>`, `NR_LOG=0` | `compact_nr.log` beside the DLL | The log file, or none | §N14 |
| `NR_PLAN=<file>`, `NR_PLAN=0` | `compact_nr.plan` beside the DLL; else an RTX 20's built-in lines | The plan file, or neither | §N17 |
| `NR_PLAN_SMS=<n>` | off | Development: the launches of an RTX 20 with n SMs | §N17 |
| `NR_NARROW=<file>`, `NR_NARROW=0` | `<weights>.narrow` when it exists | **Another network**: the ends in 16 channels, V1 and V2; or never. `NR_NARROW_BAND=<rows>`: rows per CTA | §N21 |
| `NR_SELFTUNE=1` | off | NGX layer: the search of a plan while frames run; `NR_SELFTUNE_STORE=<folder>`; `_DEFAULT`, `_MARGIN_MB`, `_PAIRS`, `_PLANS`, `_WAIT`: `ngx/src/selftune.cpp` | §N17 |
| `NR_PADDING=small` | off | Working size rounded up to 64 both ways; changes the picture a little | §N16 |
| `NR_RESOLUTION=half` | off | The network at half resolution; hidden option | §N17 |
| `NR_FALLBACK=1`, `2` | off; 1 in the one-file DLL (DECISIONS §D43) | The fallback chain; 2: each path also at half resolution | §N17 |
| `NR_FAIL_AT=<step>[:<n>]` | off | Forced failures in the chain's engines | §N17 |
| `NR_BLAS_EAGER=1` | off | cuBLAS created at creation instead of on first use | §N16 |
| `NR_INTENSITY` | — | Not a variable: the flag of `NrFrame.flags` (value 4) for the per-frame intensity | §N12 |

### V1, the FP8 path

| Switch | Default | Meaning | Section |
|---|---|---|---|
| `NR_FP8_TERMS` | 1; the `.qcal` header's count when the file is used | 0: one E4M3 term per weight everywhere. 1: two terms in `first`, `encoder.0.*`, `decoder.0.*`. 2: also `last` and the 64-channel level. 3: everywhere | §N9 |
| `NR_FP8_MIN=64` | 32 | The 32-channel blocks run the FP16 kernels; FP8 from 64 channels up | §N9 |
| `NR_FLOW` **P** | 6 | Bands of rows per kernel; 0: the captured chain | §N15 |
| `NR_FLOW_DUO` **P**, `NR_FLOW_DOWN` **P**, `NR_FLOW_UP` **P** | — | `<bands>:<share>:<skew>` for `duo32_e4`; bands per level (six numbers) | §N15 |
| `NR_FLOW_END` **P** (5 to 90) | 20 | End of the first band of a run of kernels, percent | §N15 |
| `NR_NARROW_LATE=0`, `NR_NARROW_PAIR=0` **P** | 1, 1 | With a `.narrow` file: only the early blocks in 16 channels (another picture); the narrow encoder as two launches | §N21 |
| `NR_EDGE` **P** (0 to 7) | 7 | 1 the warp and feature build on `feat32.cuh`, 2 `first` as `first32_e4`, 4 `last` with the compose as `last32_e4`. 8 (not in the plan): approximate noise and an FP16 warp, not bit-identical, no measurable gain | §N15 |
| `NR_DUO` **P** | 1 | The four half-resolution blocks as two launches of `duo32_e4`; 0: four of `onepass32_e4` | §N15 |
| `NR_LEVEL` **P** | 8 | Levels on `level.cuh`: 8 the 512-channel level, 4 the 256-channel level (slower here); +16 only the encoder, +32 only the decoder; 0: `window_pair_e4` and `dw_g` | §N15 |
| `NR_DWB` **P** | 3 | DWConv blocks of 64 (1) and 128 (2) channels on `dw_b` instead of `dw_g` | §N15 |
| `NR_GLOBAL_TEAMS` **P** | 3 | 1 expand as one CTA per SM with equal shares, 2 QKV by workers that draw jobs; 0: plain grids | §N15 |
| `NR_GLOBAL_JOBS` **P** | 1 | 0: the contract launch as a plain grid instead of the job table | §N9 |
| `NR_ONEPASS=0` | 1 | Old: 32-channel blocks on the two-pass kernels of `fp8.cuh` | §N10 |
| `NR_ONEPASS_HEAD`, `NR_ONEPASS_POOL`, `NR_ONEPASS_LIFT`, `NR_ONEPASS_MERGE` = 0 | 1 | One fold of the one-pass kernels off (head, pooling, lift, decoder merges stay kernels). Also on the FP16 one-pass kernels | §N10, §N13 |
| `NR_ONEPASS_ROWS=0`, `NR_ONEPASS_ORDER=0` | 1 | The padding rows are computed; natural channel order between the one-pass kernels. Also on the FP16 one-pass kernels | §N10, §N13 |
| `NR_ONEPASS_SKIP8=0` | 1 | FP16 skip from `first` to `last` instead of E4M3 bytes | §N9 |
| `NR_ONEPASS_COMPOSE=1` | 0 | Compose inside the one-pass `last` kernel (slower; `last32_e4` of `NR_EDGE` has its own) | §N10 |
| `NR_ONEPASS_BAND` **P** | 72 | Rows per CTA of the one-pass kernels (a measurement on machine A, no rule) | §N10 |
| `NR_ONEPASS_TERMS` | 122 | Terms of expand, contract, and value and project in the two-term blocks: 122, 112 or 111 | §N9 |
| `NR_ONEPASS_EFLOOR` | 16 | Floor of the expand weights' peak in the one-pass blocks; 16 gives a scale of at most 1 | §N9 |
| `NR_RS_OLD` (mask) | 0 | Old resampling: 1 separate warp, features, lift, head, compose; 2 per-element pooling; 4 pooling + cuBLAS down + conversion; 8 conversion + cuBLAS up; 16 per-element merge | §N10 |
| `NR_RS_TERMS=n` | 5 | Two-term weights in the down and up linears of the first n levels | §N9 |
| `NR_RS_ONE` (mask) | 0, or the `.qcal` header's | Linears that run one term: bit l the down linear of level l, bit 8 + l the up linear | §N12 |
| `NR_RS_DENSE` (mask) | 238 | Which down and up linears of levels 0 to 3 may run on the dense global kernel when the pair folds are off | §N10 |
| `NR_WINDOW=0` | 1 | Old: window blocks on the three kernels of `fp8.cuh` | §N10 |
| `NR_MID=0` | 1 | Old: DWConv blocks of 64 to 512 channels on the kernels of `fp8.cuh` | §N10 |
| `NR_PAIR` (mask) | 63 | 1 feed-forward and value of the DWConv block in the window kernel before it; 2 pooling + down linear in the next level's window kernel; 4 up linear in the `dw_g` below it; 8 fragment-major weights in `pool_down_e4` and `up_linear_e4` at the 1024 boundary (only without the global fold); 16 decoder merge in the window kernel's gather; 32 the 64-channel window kernel reads the pooled field `encoder.0.1` wrote. `NR_LEVEL` needs bits 1, 2, 4, 16, 32 | §N10 |
| `NR_GLOBAL_OLD=1` | off | Old: global blocks on cuBLAS FP16 | §N10 |
| `NR_GLOBAL_FM=0` | 1 | Old: global blocks on the staged kernels of `global.cuh` (also used by `NR_STATS=1` and the `.gcal` calibration) | §N10 |
| `NR_GLOBAL_FOLD=0` | 1 | Boundary linears of the 1024 level as separate kernels | §N10 |
| `NR_PTX8` (mask) | 0 | nr-dropin's FP8 kernels: 1 global blocks, 2 the 512-channel level; for weights trained for FP8 | §N18 |

### V2, the FP16 path

| Switch | Default | Meaning | Section |
|---|---|---|---|
| `NR_V2=0` | 1 | The three stage switches below off at once: the FP16 path of before round v2 | §N8, §N13 |
| `NR_V2_ONEPASS=0` | 1 | 32 channels on the two-pass kernels of `fused.cuh` with separate lift, pooling, merge, head kernels. Not the default picture | §N13 |
| `NR_MID16` (mask) **P** (15 or 31) | 31 | 1 `window_pair16` + `dw16`; 2 pooling + down linear as the gather; 4 up linear in `dw16`; 8 `expand × down`; 16 decoder merge as the gather. 0: the kernels of `fused.cuh`; needs cuBLAS. 7 is not the default picture | §N13 |
| `NR_G16=0` | 1 | Global blocks, and the linears not folded elsewhere, on cuBLAS | §N13 |
| `NR_G16_FOLD=0`, `NR_G16_DENSE=mask` | 1, 255 | The linears into and out of the 1024 level as separate kernels; which linears of the other levels may run on the dense kernel where a fold is off | §N13 |
| `NR_G16_JOBS` **P**, `NR_G16_ORDER` **P** | 1, 1 | 0: contract and project as plain grids; 0: column-major launch order, for a card with a small L2 (+0.21 ms on machine A) | §N13 |
| `NR_G16_CUT`, `NR_G16_TEAM`, `NR_G16_ROUNDS`, `NR_G16_ATT`, `NR_V2_ROWS`, `NR_V2_ROWS_CTAS` **P** | today's launches | Launch geometry | §N18 |
| `NR_V2_EDGE` (mask) **P** (0 to 3) | 3 | 1 the 16-byte feature pixel and `first` building the lift's operand from it; 2 the compose inside `last` | §N13 |
| `NR_V2_FLOW` **P** (0 to 16) | 6 | Bands of rows; 0: the captured chain. `NR_V2_FLOW_ROWS` (80), `NR_V2_FLOW_FIRST` (0.3) | §N13 |
| `NR_V2_PLACE` **P**, `NR_V2_BAND` **P** | per launch | Fix the weight placement (0 shared memory, 1 expand in registers, 2 value in registers) or the rows per CTA of the 32-channel kernels | §N13 |
| `NR_V2_SHAPE` **P** | — | `<mode>.<order>.<rows>:<place>.<band>;...`: weight place and rows per CTA of single 32-channel launches | §N13 |
| `NR_V2_TWO` (mask) **P** (0 to 6) | 6 with `m16n8k16`, 0 with `m16n8k8` | Two windows a CTA at 128 (2) and 256 (4) channels; same picture | §N21 |
| `NR_V2_WIDE` (mask) **P** (0 to 3) | 0 | Shapes for a 64 KB SM: 1 half-resolution blocks in CTAs of eight warps, 2 three CTAs of four; same picture | §N21 |
| `NR_V2_NARROW` (mask) **P** (0 to 3) | 3 | With a `.narrow` file: 1 the encoder in one launch, 2 `first` without a feature field; same picture | §N21 |
| `NR_PTX` (mask) | 0 | nr-dropin's FP16 kernels, 1 to 128; 255: every block. Not the default's bytes | §N18, §N21 |
| `NR_PTX_FOLD`, `NR_PTX_FLOW` | 1 with `m16n8k8`, 0 with `m16n8k16`; 0 | With `NR_PTX` 4 or 8: the encoder's expand through `expand × down` (another rounding); bands of these kernels (0 as the others, 1 whole) | §N21 |
| `NR_PTX_PICK="<family>=<kernel>,..."` | — | Name an embedded variant by hand | §N17 |
| `NR_INT8` (mask) **P** (its default's bits; another picture) | 111 on an RTX 30, else 0 | Stages on INT8: 1 global, 2, 4, 8, 16 for 512, 256, 128, 64 channels, 32 half resolution, 64 `first` and `last` | KERNELS §K9 |
| `NR_I8CAL=<file>`; `NR_I8_SHAPE`, `NR_I8_MID` **P** | `<weights>.i8cal`; `0:1:0:1`, `0:0:0:1` | The steps; launch shapes, same bytes | `int8*_host.cuh` |

### The author's and the first kernels

| Switch | Meaning | Section |
|---|---|---|
| `NR_GENERIC=1`, `NR_DW_GENERIC=1` | The cuBLAS route for every block, or for the DWConv blocks only | §N8 |
| `NR_DW32_OLD=1` | The first 32-channel DWConv kernels (`fused_ffn_value32`, `fused_dw_project32`) | §N8 |
| `NR_REG_MAX=n` | Register kernels of `fused.cuh` up to n channels (default 256; 0: shared-memory kernels) | §N8 |
| `NR_FUSED32=1`, `NR_INT8_32=1` | The author's experiments on the attention model; the INT8 one takes precedence | §N1, §N4 |

### Diagnostics

| Switch | Meaning |
|---|---|
| `NR_PROFILE=n` | Per-stage profile at creation (§N5) |
| `NR_NODES=1`, `NR_NODES=2`, `NR_NODES_ONLY=text` | Time of every graph node; nodes stamped inside the frame; only the nodes whose kernel name contains the text are timed. `NR_NODES_REPEAT=n`: timed launches per chain (5). The state buffers hold garbage afterwards |
| `NR_MEM_INFO=1` | Every allocation, and the kernels that use it |
| `NR_LEAN=0`, `NR_G16_BYTES=0` | The memory of every path; global matrices as halves on FP16 (+96 MB, −0.1 ms) |
| `NR_GDIAG=<mask>` | Diagnostics of the global stage built from the captured graph (`gdiag.cuh` lists the bits; `NR_GDIAG_REPEAT`) |
| `NR_VARIANTS=<list>`, `NR_VARIANTS_MODE` (`apply`, `bench`, `frame`), `_CYCLES`, `_MS` | Other machine code for single kernels, timed alone or inside the chain (`tools/bench/variants.py`; no picture may be taken from `bench`) |
| `NR_V2_FIXED=0` **P** | The general 32-channel kernels in the FP16 frame instead of those with the launch fixed at compile time; same picture |
| `NR_STATS=1` | Activation magnitudes per stage, old FP16 kernels and the staged global kernels |
| `NR_FLOW_INFO=1`, `NR_V2_INFO=1` | Print the bands; print grid, placement and CTAs per SM of each FP16 one-pass launch |
| `NR_V2_BENCH="place.warps.band.pad;..."` | The six FP16 one-pass launches of a frame alone, for each configuration (`NR_V2_BENCH_REPEAT`, 20) |
| `NR_V2_PAD`, `NR_MID16_PAD`, `NR_PAIR_PAD` | Extra dynamic shared memory per CTA, to lower the CTAs per SM to a smaller card's |
| `NR_MID16_STOP`, `NR_MID16_FOLD`, `NR_G16_SAMEW=1` | FP16 path: `window_pair16` returns after phase n; the `expand × down` fold on the levels of a mask only; every global block runs the weights of the first (output invalid) |
| `NR_WINDOW_SKIP`, `NR_WINDOW_BENCH=n`, `NR_GLOBAL_SKIP=1` | V1: the window blocks do nothing (1, or those of c channels); each window block alone n times; the global stage left out |
| `NR_GLOBAL_NEAREST=1` | V1: global weights rounded to nearest, for comparison |
| `NR_Q_WEIGHTS=1`, `NR_Q_STATE=lo-hi`, `NR_Q_VALUE=lo-hi`, `NR_Q_GLOBAL=mask` | On the old FP16 path: E4M3 round trip of the weights, of the state, of the value field; of the global blocks' weights (1 expand, 2 contract, 4 qkv, 8 project) |
| `NR_D3D12_LOG`, `NR_Q_DIFFUSE`, `NR_V2_WARPS` | Read by `vodka_bridge.cpp` and `engine.cu`; see the code (`NR_V2_WARPS=8` exists in `NR_V2_ABLATE` builds only) |

### Build variables

`NR_EXTRA`, `NR_ONE_ARCH`, `NR_DEV_ARCH`, `NR_PYTHON`, `NR_PTX_VARIANTS`, `NR_NO_CUBLAS`, `NR_SRC`, `NR_OBJS`, and the
compile-time flags `-DNR_V2_ABLATE`, `-DNR_G16_PROBE`, `-DNR_P16_<C>`, `-DNR_D16_<C>`: §N5.

## N20. Current timings, and what has never been measured

The ledger has every row with its full conditions. Machine A, DWConv model with `.qcal` and `.gcal`, 1920×1080, no switch set, the frame on the card
(network with warp, features and compose). **Absolute times: the quiet machine of 2026-12-25, before round 5. Round 5: paired differences** of 2026-12-26, the
laptop in use and slower (`docs/measurements/2026-12-27.md`).

| Path | Before round 5, quiet machine | Round 5 against it, paced / back to back | With a `.narrow` file (another network) |
|---|---|---|---|
| V1, FP8 (four-image DLL, `sm_120` image) | 6.060, 6.084, 6.074 ms | **−0.10** (three runs of 100 rounds) / −0.05 to −0.10 ms | −0.82 to −1.02 ms |
| V2, `m16n8k16` (`NR_FP16=1`, `sm_120` image) | 10.997, 11.038, 10.999 ms | **−0.37 to −0.45** / −0.31 to −0.44 ms | −1.93 to −2.11 ms |
| V2, `m16n8k8` (SM75-only DLL, SM75 on A; says nothing about a Turing card) | 15.850, 15.862, 15.850 ms | −0.02 to −0.08 ms (longer than the period in four of five runs: not paced) / nothing | −2.22 to −2.71 ms |

**These gains are the `sm_120` image's.** Without its tuning (`regs.cuh`, §N21) the `sm_89` image gains about 0.06 ms on V1 and the `sm_80` image about 0.2 on `m16n8k16`, on machine A.

In the game (Vodka fork, 2026-12-25, before round 5): V1 6.02 to 6.09 ms by the engine's log. The target is 8 ms (AGENTS.md §1): V1 meets it, V2 does not on this card.

Other sizes and cards, latest readings:

| What | Value | Date and conditions |
|---|---|---|
| 1280×720, round 5 against before | V1 −0.01 to −0.03 ms (3.4 to 3.8 ms); **`m16n8k16` 0 to +0.07 ms** (5.7 to 6.3 ms) | 2026-12-26; one register limit (§N21) |
| 2560×1440, the same | V1 −0.07 paced, −0.01 to −0.04 back to back (10.5 to 12.4 ms); `m16n8k16` −0.39 to −0.56 (18.3 to 21.2 ms) | same |
| V1 at 4K | 28.2 ms | 2026-12-22, the engine of round 2; not measured since |
| **Machine T** (RTX 2080 Ti, 68 SMs), FP16 `m16n8k8`, 1080p | 10.242 ms, again 10.279 ms; 9.953 ms with `NR_PADDING=small` | 2026-12-24, `tools/bench/card.py`, the kit's SM75-only DLL (round v2's kernels, before the bands), the frame only. nr-dropin there: 9.24 ms, tuned 8.70 (the tester's notes); the bar is about 8 ms (DECISIONS §D30, §O22) |
| **Machine U** (RTX 3060 12 GB, 28 SMs), FP16 `m16n8k16`, `sm_80` image, 1080p | 15.481, again 15.511 ms; 14.958 ms with `NR_PADDING=small` | 2026-12-26, `card_test.py --quick`, the released one-file DLL, no tuner; per stage: [note](measurements/2026-12-26.md) |

**Never measured or never run**

- On a Turing card: anything since the bands of §N13, any per-kernel time, the plan and the tuners, nr-dropin's kernels inside this engine, the launch
  geometry of §N18, round 5.
- On an RTX 30: INT8 (−2.70 ms of 11.3 on machine A with its image, note of 2026-12-27), the variants, the tuner, a game, round 5. An RTX 40 (`sm_89` image), an AMD card.
- In a game: nothing of round 5; not the FP16 path, not half resolution, not the fallback chain.
- 4K on any engine since round 2; the watchdog of `level_e4` firing; `verify16` at half resolution; card memory with `NR_PTX=255`.

## N21. Round 5: kernels, bands and the narrow ends joined (2026-12-26)

Reports: `docs/reports/round5/integ.md` first. **With no switch and no `.narrow` file the three paths give the bytes of the engine of before**; timings §N20.

**On by default, bit-identical**

- V1: two changes to the bands (§N15).
- FP16: the frame's launches of `onepass32_h` are fixed at compile time (EDGE 1, 3, 9; `NR_V2_FIXED=0` the general ones). With `m16n8k16`, two windows a CTA at 128
  and 256 channels (`window_duo16a`, `window_duo16b`; `NR_V2_TWO`): a weight leaves the L2 for eight row tiles instead of four. It is on for an RTX 30 too, where
  nothing was measured; with `m16n8k8` it is slower and off.
- `sm_120` image only: register limits, and streaming hints on `dw16`'s stores and loads at 64 channels (`regs.cuh`). **A limit belongs to the exact instantiation it was measured on**: an
  explicit specialization, never the template (it would hold for every instantiation). After a change to such a kernel they are searched again. **And to the size**: the limit on
  `global_dense_h<5,1,0,1>` gains 0.06 to 0.17 ms at 1080p on `m16n8k16` and loses 0.10 to 0.12 at 1280×720, that size's whole loss. No switch turns it off; `NR_V2_ROWS=12` more than makes up for it there.
- **Variants of a kernel are timed inside the captured chain** (`NR_VARIANTS_MODE=frame`), never as copies of the kernel alone: alone `-O1` looked 5 to 8 % faster on
  two kernels that it makes 20 % slower in the frame. The choice is then decided on the frame: two limits of `window_pair16<512>` gain 0.14 ms in the chain and nothing in the bands.

**Off, the user decides**

- **The 16-channel ends** (DECISIONS §D46, §O20), both paths: `first`, `encoder.0.*` and `last` in a state of 16 channels with refitted weights from a `.narrow` file (`narrow_file.cuh`:
  round 4's tensors for V1, `fp16.*` for V2). `<weights>.narrow` is taken when it is there; a file made for another model is refused (`model.down.0`), a missing or broken file
  that `NR_NARROW` names refuses the creation. V1: `narrow16.cuh`, `enc16.cuh`, `last16.cuh`, KIND 3 of `duo32_e4`; V2: `narrow16_f16.cuh`, EDGE 2 and 4 of `onepass32_h`, max 1 code from the same
  narrow network in PyTorch. The log: 62 kernels, 141 launches (V1); 65 kernels, 165 launches (V2). Times: §N20; gate WORSE on V1.
- **`NR_PTX=12`**: nr-dropin's 512 and 256-channel kernels, now in the bands (kind `TOKENS` of `flow.cuh`: bands counted in tokens, ending at a whole CTA). Another rounding of the FP16
  network, as close to PyTorch as the default (max 1 code, 4.24e-7 against 4.29e-7). −0.27 to −0.35 ms on `m16n8k16`, −0.50 to −0.58 on SM75 on A. The first thing to time on a Turing card.
- **`NR_PADDING=small`** (§N16). −0.15 to −0.21 ms on V1 (one run −0.08), −0.25 to −0.32 on `m16n8k16`, −0.28 to −0.48 on SM75 on A. Gate WORSE on V1: seq-004102 ×1.15 and 0.4 codes darker, the six photographs ×1.07.

**For a Turing card.** `tools/turing/` holds every kernel of an SM75-only DLL to a Turing SM's CTAs on a newer card; it puts `NR_PTX=12` first (−0.9 ms of 8 at 1216×704).
Among the bit-identical switches `NR_G16_CUT` and `NR_V2_ROWS` gain there (the built-in plan, §N17), `NR_V2_WIDE` does not. It does not reproduce the tester's comparison with nr-dropin.
