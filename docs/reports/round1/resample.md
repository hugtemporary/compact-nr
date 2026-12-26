# Resampling and input/output stage: report

Agent "resample", 2026-12-22. Sandbox: `swarm/resample/`. Nothing outside it was written.

All measurements: RTX 5060 Laptop GPU (SM 12.0, driver 621.47), DWConv model `native/out/model_dwconv.fp16`,
1920x1080 (padded 1920x1152), `smoke.py` through `tools/gpu.sh`, multi-architecture DLL running its SM120 image,
V1 FP8 path unless stated. "Graph" is the median GPU time of the CUDA graph over 24 frames (reset, 22 motion
frames, reset). Four other agents were building on the same CPU; the GPU was locked for each run.

## Result

| | Whole frame, graph | Stage (io + resample), synchronize per stage |
|---|---|---|
| Base DLL (`out/compact_nr_base.dll`) | **31.67 ms** (31.40, 31.90, 31.91, 31.45) | 8.05 ms (8.08, 8.02) |
| New DLL (`out/compact_nr.dll`), default | **25.49 ms** median (25.43, 25.50, 25.47, 26.64) | about 1.7 ms (derived, see below) |

Base and new were run interleaved, four rounds of 24 frames each. The gain is 6.2 ms per frame.

The stage cannot be read off the profile any more, because five of its passes now live inside the 32-channel
block kernels. Measured with a synchronize per stage, averaged over 8 passes with history on, same DLL,
`NR_RS_OLD=1023` against default, twice: io + resample + 32-channel blocks 18.03 and 18.00 ms before, 11.46 and
11.98 ms after; the whole profile 36.60 and 36.77 ms before, 29.45 and 30.48 ms after. With the block work
itself unchanged, 8.05 ms of stage became about 1.7 ms.

Other paths, same session:

| Path | Base | New |
|---|---|---|
| FP16 path on the same card (`NR_FP16=1`), graph | 40.72 ms (40.98, 40.46) | 37.02 ms (37.46, 36.59) |
| SM75-only DLL with `NR_ALLOW_NEWER_SM=1` (does not describe Turing) | not re-measured | 36.26 ms, max 1 code from base FP16 |
| 1280x720, V1, 4 frames | 16.47 ms | 13.29 ms |

## What changed

One new file, `native/resample.cuh`, and local edits in `native/engine.cu`. No other source file changed
(`cmp` against `swarm/base/native`).

### New kernels (`resample.cuh`)

| Kernel | Replaces | Design |
|---|---|---|
| `lift_fused<E4>` | `warp`, `features` (34 chunks), `small_linear` | One lane per padded pixel, 32 pixels per warp: warp, 16 features into a warp tile, lift MMA, 64-byte rows written contiguously. E4: two-term E4M3 features, `m16n8k32`. FP16: `mma16` |
| `head_compose<E4>` | `small_linear`, `compose` | 32 output pixels per warp: state rows staged, one column tile of MMA, compose per lane |
| `pool2_f16` | `pooling` | 16 bytes per thread instead of 2 |
| `pool_down_e4<C, ATERMS, OUT16, TILES, CHUNKS, TERMS>` | `pooling`/`pooling_e4`, cuBLAS down linear, `to_e4m3` | Pools straight into the E4M3 A operand in shared memory, `m16n8k32` MMA, publishes in the next level's format |
| `up_linear_e4<K, IN16, TILES, CHUNKS, TERMS>` | `from_e4m3`, cuBLAS up linear | The level's E4M3 state is the A operand as it is |
| `up_merge_quad<E4>` | `up_merge_bilinear`, `up_merge_e4` | One thread per quad of four output pixels sharing their four source texels, and per four channels. Still bilinear, `align_corners=False`, same formula |
| `ffn32_src_e4<Source, TERMS>` with `LiftSource`, `PoolSource`, `MergeSource` | lift pass, first pooling pass, level-0 merge pass, final merge pass | The body of `ffn_e4<32>` (fp8.cuh), with the input tile filled by a Source instead of read from the state |
| `last_ffn_e4<Source, TERMS>`, `last_dw_e4` | final merge pass, head pass, compose pass, and the last block's state | See below |

The conversions `to_e4m3`, `from_e4m3`, `pooling_e4`, `up_merge_e4` are no longer launched on the default path.
cuBLAS is no longer used by the down/up linears on the V1 path (it still serves the global blocks, and the
down/up linears of the FP16 path and of the older images).

### Folding into the 32-channel blocks

The block kernels work on warp-private tiles of 16 consecutive pixels. A Source is a plain struct with
`fill(exact, scratch, tile, valid)` that writes that FP16 tile; the kernel then continues as `ffn_e4<32>` does.

- `first`: `LiftSource` (two tiles per warp, so every lane builds one pixel). No lift pass, no 141 MB read.
- `encoder.0.0`: `PoolSource` reads the full field 2x2. No pooling pass.
- `decoder.0.0`: `MergeSource` over the up linear's FP16 result. No merge pass.
- `last`: `MergeSource` over level 0 and the full-resolution skip, and the head and compose folded in.

The last block is rewritten around the fact that everything after its expansion is linear. With `x` the merged
input, `H = silu(expand x)`:

    value = V (g_ffn x + contract H)
    head  = W (g_attn (g_ffn x + contract H)) + (W P) conv(value)

The products `V diag(g_ffn)`, `V contract`, `W diag(g_attn g_ffn)`, `W diag(g_attn) contract` and `W P` are taken
on the host (`Engine::prepare_resample`) and quantized to two-term E4M3. `last_ffn_e4` writes the value field
and four FP16 values per pixel (the first half of the head); `last_dw_e4` runs the depthwise convolution, one
column tile of MMA with `W P` on the convolution tile, adds the first half and composes. The block's 64-byte
state is never formed, written or read; its output projection and both residuals are gone as separate steps;
tiles in the padding (6 % at 1080p) return at once.

### Formats

- History and warped history are four halves per pixel (r, g, b, and 1 or 0 = valid in the warped field): one
  8-byte access per texel, no separate validity plane. The Catmull-Rom cross reads 12 texels instead of 20 (the
  outer taps sit on integer coordinates, where the second texel of an axis has weight zero).
- Two-term activations where an E4M3 operand would carry the image or a 32-channel state: the 16 lift features,
  the head's input, the level-0 pooling. `x s ~ q1 + q2 / 16`, stored `[q1 | q2]` against weights `[W | W / 16]`,
  so K doubles and one MMA step does both.
- Weights of these kernels are quantized on the host (`quantize_matrix`, `quantize_host`), two E4M3 terms,
  power-of-two scale.

### Edits in `engine.cu`

- `#include "resample.cuh"`.
- `initialize`: `NR_RS_OLD`, `NR_RS_TERMS`, call to `prepare_resample()`.
- New methods before `allocate()`: `encode_e4m3`, `decode_e4m3`, `read_host`, `quantize_matrix`,
  `quantize_host`, `prepare_resample`.
- `allocate()`: `history_` and `warped_` hold 4 halves per pixel instead of 3.
- New methods before `merge_up`: `launch_down`, `launch_up`, `transform_from`, `finish_block`, `folded`.
- `merge_up`: the quad kernel first, for the bilinear model.
- `pipeline()`: the new launches, each with the old code kept in its `else`.
- `warm()`: `NR_PROFILE=n` runs n passes and averages; from n = 2 they run with history and zero motion, so the
  warp and the blend do their real work (the single pass of before ran without history and did not see the warp).
- Members: `qlift_`, `qhead_`, `last_value_`, `last_head_`, `last_project_`, `qdown_`, `qup_`, `head8_`,
  `rs_old_`, `rs_terms_`.

`head_` now holds the first half of the head (4 halves per padded pixel). `valid_`, `input_` and `pool_` are
only used by the old path.

### Switches

| Variable | Effect |
|---|---|
| `NR_RS_OLD` (bit mask) | 1 old warp/features/lift/head/compose kernels and no folding; 2 per-element pooling; 4 old pooling + cuBLAS down + conversion; 8 old conversion + cuBLAS up; 16 per-element merge; folding off pass by pass: 32 lift, 64 first pooling, 128 level-0 merge, 256 final merge, 512 head and compose (needs 256). 1023 = the path of before (bit-identical to the base DLL), 992 = new kernels, nothing folded |
| `NR_RS_TERMS=n` | Two-term weights in the down/up linears of the first n levels (default 5 = all) |
| `NR_PROFILE=n` | n profile passes, averaged, with history from n = 2 |

## Measurements behind each step

Graph medians, 24 or 32 frames, interleaved where a comparison is made.

| Step | Before | After |
|---|---|---|
| Separate new kernels, nothing folded (`NR_RS_OLD=992`) against old path (`1023`), final DLL, 4 rounds | 31.68 ms | 28.66 ms |
| ... of which the fused lift and head/compose (`NR_RS_OLD=30` against `31`, first build, one round) | 31.68 ms | 29.48 ms |
| Folding, each alone switched off, against all on (26.15 to 26.31 ms), 2 rounds | | lift +0.09 to +0.39, first pooling +0.21 to +0.36, level-0 merge +0.12 to +0.25, final merge +0.92 to +1.16, head +0.47 to +0.60 ms |
| All folding (default against `992`), final DLL | 28.66 ms | 25.49 ms |
| Two tiles per warp in `LiftSource` (kernel time, 12 passes) | 2.56 ms | 2.44 ms |
| Small levels: one warp per tile running all columns, then column split across warps and CTAs (pool + down, c = 512) | 0.36 ms | 0.08 ms |
| Last block as linear products (kernels `last_ffn_e4` + `last_dw_e4` against `ffn32_src_e4` + block tail with head) | 1.58 + 1.43 ms (kernel times, 12 passes); graph 25.79 and 26.04 ms | 1.62 + 0.97 ms; graph 25.42 and 25.43 ms. One interleaved run of three rounds was inconclusive (25.71 against 25.78 ms mean, spread 25.44 to 26.11) |
| Skipping the padding in the last block's first kernel | 25.9 to 26.1 ms | 25.6 to 25.7 ms |

Profile of the old path with a synchronize per stage, 8 passes, history on (what the stage was): warp, features,
lift 2.94 ms; head, compose 0.63; first pooling 0.57; pooling + down 0.58; up linears 0.35; merges of the five
levels 0.85; final merge 2.02. Sum 7.94 ms (8.05 on the final DLL).

Profile of the new path, same method, final DLL: lift + first ffn 2.62; first pooling + ffn 0.89; level-0 merge
+ ffn 0.64; final merge + last ffn 1.57; last conv + head + compose 1.01; pool + down, five levels 0.43; up
linears 0.40; merges of 64 to 512 channels 0.23.

## Quality

Reference: base DLL with `NR_FP16=1`. Six real frames at 1080p (`pair_000000001950/pair_*/curr.jpg`: 900, 1950,
3000, 3750, 4800, 5550), `tools/run_frame.py`, 8-bit outputs.

| Setting | MSE (0 to 1) per frame | Mean abs. difference |
|---|---|---|
| Base, FP8 default | 7.1e-4, 3.0e-4, 3.8e-4, 3.3e-4, 4.0e-4, 8.6e-4 | 3.6 to 5.9 codes |
| **New, default** | 6.9e-4, 2.8e-4, 4.2e-4, 3.6e-4, 4.1e-4, 8.4e-4 | 3.5 to 5.8 codes |
| New, one-term weights in the down/up linears (`NR_RS_TERMS=0`, earlier build, 5 frames) | 1.06e-3, 4.1e-4, 5.4e-4, 5.4e-4, 4.7e-4 | 4.2 to 6.4 |
| New, two terms on levels 0 and 1 only (`NR_RS_TERMS=2`) | 1.06e-3, 3.8e-4, 4.8e-4, 5.5e-4, 4.6e-4, 1.27e-3 | 4.1 to 7.1 |

- All six frames stay under 1e-3 on the default. New against base directly: MSE 2.3e-5 to 3.7e-5, mean 0.9 to 1.1
  codes, no signed shift (-0.15 to +0.12).
- The base's own range on these six frames is 3.0e-4 to 8.6e-4, above the 1.7e-4 to 3.0e-4 of NATIVE N9; I did
  not look for the reason (different frames or reference build).
- The down/up linears need two-term weights at every level: one term from level 2 down already breaks the bound
  on two frames. This contradicts the expectation that 64 channels and more quantize for free.
- Looked at with the Read tool: `examples/pair_5550_fp16ref_left_new_right.png` (FP16 reference left, new right),
  a 1:1 crop of the bottom-right corner, and the difference new against base times 24. No tile seams, no banding,
  no edge errors; the difference is unstructured. Mean difference by x mod 16, x mod 32 and y mod 2 is flat
  (1.12 to 1.14 codes on frame 5550), and the last rows and columns are like the interior.

Correctness of the parts that are not quantization:

- `NR_RS_OLD=1023` is bit-identical to the base DLL (4 frames with motion).
- Folded and unfolded kernels were bit-identical before the last block was rewritten as products (4 frames, also
  with fractional, non-uniform motion and invalid regions, `work/smoke_frac.py`). After it: MSE 6.6e-6 on reset
  frames, 2.3e-5 on frames with history.
- FP16 path with the new kernels against the base FP16 path: max 1 code, mean 0.02, on 1920x1080, 1280x720
  (64 columns of padding), 1000x562, 322x194 and 64x64, with integer and with fractional motion. So the warp, the
  blend and the bilinear merge are the same arithmetic as before.

## Tried and dropped

- **Pooling written by the first block's second kernel** (tiles of 8 pixels by 2 rows): 25.742 ms against
  25.740 ms for `PoolSource`, 26.15 ms with neither. No gain over the simpler form; removed.
- **First half of the head from the state tile, without the products**: 25.96 against 25.75 ms. Removing 280 MB
  of traffic gained nothing, because the two-term conversion it needed cost as much. The kernels here are bound
  by instruction count as much as by bytes; the rewrite as products is what paid (it removes the projection and
  the conversion).
- **Up linear fused with the bilinear upsample in one kernel**: not built. The linear's result at low resolution
  is 8.8 MB at level 0 against 70 MB of merge traffic, and level 0 and the final merge are folded into the block
  anyway. A halo version would redo 1.5 to 3.4 times the MMA work for under 0.06 ms of traffic.
- **Down/up linears on MMA against cuBLAS, graph, 5 rounds**: new 25.77 ms; old up linears 25.70; old down 25.80;
  old merges 25.87; all three old 25.90. The MMA kernels are at parity (0.13 ms better in total, up linears alone
  0.07 ms worse). They are kept because they take cuBLAS and four conversion passes out of the V1 path.
- **Lanes 0-15 for noise and colour, 16-31 for the warp** in the folded lift: 0.12 ms slower than one lane per
  pixel with two tiles per warp.
- **Noise and warp cost**: constant noise 0.05 ms, no warp 0.1 ms (kernel time). Not worth an approximation.
- **32-bit coordinate arithmetic in the Sources** instead of 64-bit divisions: no measurable change; kept.

## What remains in this stage

About 1.7 ms, in these places:

1. Small levels, about 1.0 ms with a synchronize per stage, less in the graph: 14 launches at 0.02 to 0.14 ms.
   Each is near the launch floor. Folding the 64-channel merge and the level-0 pooling + down into their
   neighbours would take 0.1 to 0.2 ms.
2. `last_ffn_e4` costs as much as the plain kernel did (1.6 ms) although it writes no state: the 36 MMAs of the
   products replace 20. Dropping the second activation term for the value rows would save 4 of them.
3. Compose and the depthwise taps in `last_dw_e4` (0.97 ms): the nine taps are 288 loads per pixel as in
   `dw_project_e4`.
4. The larger gain is outside the stage: `first` still writes and re-reads its state between its two kernels.
   A one-pass 32-channel block would remove that.

## For the merge

- `ffn32_src_e4`, `last_ffn_e4` and `last_dw_e4` duplicate the bodies of `ffn_e4<32>` and `dw_project_e4<32>`.
  If another agent replaces those kernels, the folding has to be carried over: the Sources are per-tile
  functions and can be called from any kernel that fills a 16-pixel FP16 tile; the last block's products only
  need its expansion output as E4M3 fragments.
- `first`, `encoder.0.0`, `decoder.0.0` and `last` are launched from `pipeline()` through `transform_from`,
  `finish_block` and direct launches, not through `transform()`. `NR_RS_OLD=1` restores `transform()` everywhere.
- Folding applies only on the V1 path with FP8 from 32 channels (`fp8_ && fp8_min_ <= 32`); with
  `NR_FP8_MIN=64` the separate new kernels run.
- If the global blocks move to E4M3, `pool_down_e4<512, ..., OUT16>` and `up_linear_e4<1024, IN16, ...>` take the
  other format by flipping their `OUT16` / `IN16` arguments.
- Older images and the FP16 path: `lift_fused<false>`, `head_compose<false>`, `pool2_f16`, `up_merge_quad<false>`
  are used; the down/up linears stay on cuBLAS there.

## Files

- `swarm/resample/native/resample.cuh` (new)
- `swarm/resample/native/engine.cu` (edited)
- `swarm/resample/native/out/compact_nr.dll` (four images, default path = best version),
  `out/compact_nr_sm75.dll` (SM75-only build of the same sources)
- `swarm/resample/work/`: `dev.cmd` (SM120-only build for iteration, 50 s), `rep.py` (byte-preserving edits;
  `engine.cu` is not UTF-8), `t.sh`, `ab.sh`, `prof.sh`, `dump.sh`, `cmp.py`, `quality.sh`, `qcmp.py`, `view.py`,
  `smoke_frac.py`, the last profiles (`prof_0_*.txt`, `prof_1023_*.txt`)
- `swarm/resample/examples/`: the images looked at
