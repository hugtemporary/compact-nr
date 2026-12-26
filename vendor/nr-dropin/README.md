# vendor/nr-dropin

The part of nr-dropin that this project builds on (DECISIONS §D28, REFERENCES §R6). nr-dropin is MIT
([LICENSE](LICENSE)); its kernel generators derive in structure from open-dlss, MIT as well
([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Both notices go with every binary that embeds a kernel made by
these generators. This file is the only one here that is not nr-dropin's.

## Where it comes from

| Archive | SHA-256 | What is taken |
|---|---|---|
| `nr-dropin-DEV.zip`, package of 2026-12-23 | `4eda62f7932faa2ce0fb2f11c28eab5f659db22664433a506d1e6c981d05abc3` | `LICENSE`, `THIRD_PARTY_NOTICES.md`, `tools/ptx_gen/`, `dll/src/nr_weights.cpp`, `dll/src/nr_weights.h` |
| `autotuner.zip`, the SM75 autotuner handoff | `31237ac9701db04af0954e570a0b6b79d21a0f83223af1823985cc6703e2cfce` | its `overlay/tools/ptx_gen/`: the tuner, its guide, and five generators with the options the tuner searches |

Paths are those of the developer package. `python tools/vendor_nr_dropin.py apply <DEV.zip> <autotuner.zip>` writes
this tree byte for byte; `check` lists what differs from the archives.

Not taken, and why: the Vulkan engine (`dll/src/nr_vulkan_fp16.cpp`), the shaders and the path selection, because
this project runs the kernels from its own CUDA engine; the test programs, the host and every prebuilt binary; the
weights, which are not covered by any licence here and are never committed. To read them, unpack the developer
package into `third_party/nr-dropin/` (untracked).

## What is here

| Path | Content |
|---|---|
| `tools/ptx_gen/*.py` | Generators of the PTX kernels: `ptxgen.py` (the emitter), one file per kernel family. Standard library only; run as `python <generator>.py <out.ptx> <options>` |
| `tools/ptx_gen/build_ptx.ps1` | nr-dropin's build script. **Here it is read as the list of kernels** (name, generator, options, architecture, spill limit) by `tools/ptx/manifest.py`; it does not run in this tree, because its gates read the Vulkan engine's source |
| `tools/ptx_gen/autotune_sm75.py`, `SM75-autotuning.md` | The instruction-level tuner for the `sm_75` FP16 kernels and its guide. It drives nr-dropin's Vulkan test host: to be ported to this engine |
| `dll/src/nr_weights.*` | The weight packs: manifest, checks, copies of matrices in the order a kernel reads them |

**Into the engine**: `tools/ptx/build.py --embed native/ptx.cuh` (run by `native/compile.cmd`) generates the kernels that
`ptx.cuh` names and writes them, with both notices, as text into the DLL (NATIVE §N17). The tuner's candidates
(`tools/ptx/candidates.py`) come from five copies of generators with more options, written by `tools/ptx/gen/make.py`
into `native/build/ptx_gen/` (build output, untracked): `e4m3_common.py` (`ldg2(..., cache=)`), `row_f16.py` (the weight
loads take the cache operator; `reload_residual=None|True|False`), `wide_gemm.py` (`by_cols`),
`glob_wide.py` (`warps`), `block_e4m3.py` (`row_pad`). With the defaults all 139
kernels keep their text (`candidates.py --verify-defaults`). The files in this folder are not changed.

Build and run them: `python tools/ptx/build.py` (144 kernels into `native/build/ptx/`, assembled with ptxas), then
`sh tools/gpu.sh python tools/ptx/check.py` (three of them started by the CUDA driver, against NumPy).

## Changes made here

Five files of `tools/ptx_gen/` (round 5, track hmid): `v2_f16.py`, `v2_lr.py` and `resample_f16.py` can give the depthwise 3x3
and the decoder merge two more parameters, the first and the last output row of a launch (`rows=True`), because this engine launches
them in bands of rows; `v2_f16.py` and `frag_gemm.py` can give `ffn_expmid` a K of its own (`fold=True`: expand * down on the operand of the down linear);
`build_ptx.ps1` lists the five kernels made that way (`dwconv3x3_f16x2_rows_ptx`,
`dwconv3x3_lr_f16x2_rows_ptx`, `upsample_add_f16_rows_ptx`, `ffn_expmid_fold_f16_k16_ptx`,
`ffn_expmid_frag_fold_f16_k8_ptx`: 144 kernels). Without the option every text is the one of before.
`tools/vendor_nr_dropin.py check` reports 35 vendored files, these 5 changed, and this file as the one added here. A change to a vendored file is listed
in this section, with its reason, in the commit that makes it.
