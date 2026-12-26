# Depthwise 3x3 of `dw_g` on the FP8 MMA: built, measured, slower

Date 2026-12-22. Sandbox `swarm/dwmma/` (a copy of `native/` as it stood before the round 3 merge; `native/` was
not touched). Asked by the model's author: run the depthwise convolution itself as
`mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16` with FP16 accumulation, instead of FP16 multiply-adds on
ordinary cores (KERNELS §K4, DECISIONS §D9: benchmark both, keep the faster).

Machine A (RTX 5060 Laptop GPU, SM 12.0, driver 621.47), DWConv model `native/out/model_dwconv.fp16` with `.qcal`
and `.gcal`, V1 FP8 default path, 1920x1080, SM120-only development build, every GPU command under
`tools/gpu.sh`. Other agents were compiling during the session: frame medians carry 0.1 ms of noise, node times
are the minimum of three alternating runs.

## Result

**Both MMA forms are slower than the FP16 taps: +0.25 to +0.5 ms a frame.** The default stays as it is; the
variants are off unless `NR_DW_MMA` or `NR_DW_MMA_DIAG` is set.

| | FP16 taps (today) | MMA, gather form | MMA, all-diagonal form |
|---|---|---|---|
| Frame at 1080p, interleaved in one process, three runs (`work/ab_1080_final.txt`) | 8.36, 8.30, 8.40 ms | +0.35, +0.50, +0.34 ms (all four levels) | +0.51, +0.33, +0.24 ms (64 and 128 channels only) |
| The four `dw_g` nodes of 64 and 128 channels (`NR_NODES=1`) | 0.319 ms | 0.568 ms | 0.536 ms |
| All eight `dw_g` nodes, earlier run of the session | 0.549 ms | 0.925 ms (1.008 ms reading straight from the value field) | not built for 256 and 512 |
| Output against the FP16-tap kernel, 720p smoke sequence, five frames | - | MSE 2.3e-5 to 2.7e-5, mean 0.9 code, no shift | MSE 2.2e-5 to 2.7e-5 |
| Output against the FP16 path (`NR_FP16=1`), same sequence | MSE 1.2e-4 to 1.7e-4 | 1.1e-4 to 1.8e-4 | 1.1e-4 to 1.6e-4 (three frames read) |

## What was built (`native/mid.cuh`, `native/engine.cu`)

A template parameter `DWM` of `dw_g`; everything else of the kernel (projection, residual, folded up linear) is
unchanged. Taps are one E4M3 term at a power of two that puts the largest in [4, 8), so nine products of E4M3
values cannot overflow the FP16 accumulator.

- **Gather form** (`DWM` 1 staged, 2 direct; `NR_DW_MMA` = mask of levels, 1: 64 ... 8: 512). Per tile of 16
  pixels by 8 channels, three MMAs chained into one accumulator: one with the plain 32-channel fragment and a
  diagonal B (centre tap), two with A[pixel][k = 4 * tap + channel] over the eight other taps for four channels
  each. 12 MMAs per 16 pixels and 32 channels; a lane's A word is an aligned 4-byte read. Staged: the three
  value strips of the unit are copied to shared memory first (fits at 64 and 128 channels only); direct: read
  from the value field. Both give the same bits.
- **All-diagonal form** (`DWM` 3, `NR_DW_MMA_DIAG`, 64 and 128 channels). Nine MMAs per tile, one per tap, each
  with the neighbour pixels' plain fragment (one `ldmatrix` from the staged strips) and a diagonal B. 36 MMAs per
  16 pixels and 32 channels, nothing gathered word by word.
- `pack_dw_e4`, `pack_dw_diag_e4`: the tap tables (3072 and 9216 bytes per 32 channels).
- `engine.cu`: `Layer::dwt`, `dwd`; the switches `NR_DW_MMA`, `NR_DW_MMA_DIRECT`, `NR_DW_MMA_DIAG`,
  `NR_DW_MMA_TOP`; the choice in `launch_dw`. `dw_g` takes one more argument (the table).
- Bench only: `-DNR_DWM_ABL=` 1 no MMAs, 2 no staging, 4 no tap loads.

With the switches unset the DLL's output is bit-identical to `native/out/compact_nr.dll` (five frames at 720p).

## Why it is slower (ablations, the four nodes of 64 and 128 channels unless stated)

| Build | Time |
|---|---|
| FP16 taps | 0.319 to 0.327 ms |
| Gather form | 0.568 ms |
| ... without its MMAs (all eight nodes: 0.915 against 0.925 ms) | no change |
| ... without the tap loads (all eight nodes: 0.631 against 0.925 ms) | most of the loss |
| ... without staging, tap loads and MMAs | 0.288 ms |
| All-diagonal form | 0.536 ms |
| ... without its MMAs | 0.569 ms (no change) |
| ... without staging | 0.451 ms |

- **The MMAs are free, 12 or 36 of them alike.** What costs is putting the operands where an MMA wants them:
  the copy of the value strips into shared memory (0.07 to 0.09 ms), the word loads of the gather form
  (0.29 ms over the eight nodes), the nine `ldmatrix` and 18 table loads per block of the diagonal form.
- **The arithmetic an MMA can replace is worth at most 0.04 ms**: the kernel with no convolution at all (no
  staging, no loads, no MMA) is 0.288 ms against 0.327 ms for the FP16 taps in the same session. The FP16 form
  reads the value field once, straight into registers, and its 18 multiply-adds per lane cost almost nothing.
  Any MMA form pays for a second placement of the same bytes.

## Not tried

- Diagonal B fragments built in registers from 18 tap bytes per lane instead of 18 table loads per block: it
  would cut part of the diagonal form's 0.13 ms over FP16 before staging, not the staging.
- The convolution fused into the kernel that produces the value field (the pair kernel), with the value rows
  already in shared memory. That removes the staging, and is a different kernel, not a variant of `dw_g`.
- The 32-channel one-pass kernels (their taps are FP16 on a ring in shared memory already).
- The six real frames and the in-game gate: not run, since the variant is not proposed.
- The four-image build (`native/build.ps1`): not run; only the SM120 image was built.

## Reproduce

    swarm/dwmma/work/build.cmd dwm3.dll            (SM120 image, about 3 min; second argument: NR_DWM_ABL value)
    cd swarm/dwmma
    sh ../gpu.sh python work/ab.py 30 dwm3@NR_DW_MMA=0 dwm3@NR_DW_MMA=15 dwm3@NR_DW_MMA_DIAG=3
    NR_NODES=1 NR_DW_MMA=15 sh ../gpu.sh python native/smoke.py --dll native/out/dwm3.dll \
        --weights ../../native/out/model_dwconv.fp16 --width 1920 --height 1080 --frames 4
    python work/tab.py n3 off gather diag diagnomma diagnostage     (tables of the node files in work/)

At most three engines in one `ab.py` run: five overflow the card's 8 GB and the times are meaningless.
