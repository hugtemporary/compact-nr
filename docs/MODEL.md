# Model

The authoritative definition is the PyTorch source embedded in `Context.txt` (lines 23 to 379), extracted
unchanged to `tools/reference/model_compact_te.py`. This file summarises it. If the two disagree, the source wins and this file is fixed.

## M1. What the network does

DLSS-NR re-renders a frame the engine has already drawn. Input and output have the same resolution: it is not an
upscaler. It takes the current frame and, when there is history, the previous enhanced frame warped to the current
one. It outputs a residual added to the current frame, plus a per-pixel blend logit for temporal blending.

## M2. Architecture of the compact model

A U-Net of transformer blocks, width 32, five levels of depth 2, and a bottleneck of 8 blocks.

| Stage | Blocks | Channels | Resolution |
|---|---|---|---|
| `lift` | linear 16 → 32 | 32 | full |
| `first` | 1 | 32 | full |
| `encoder.0` … `encoder.4` | 2 each | 32, 64, 128, 256, 512 | 1/2 … 1/32 |
| `bottleneck` | 8 | 1024 | 1/64 |
| `decoder.4` … `decoder.0` | 2 each | 512 … 32 | 1/32 … 1/2 |
| `last` | 1 | 32 | full |
| `head` | linear 32 → 4 | 4 | full |

That is 30 blocks. Each block is a feed-forward followed by an attention-like stage, both with a learned
per-channel gain on the residual:

```
x = ffn(x)  + x * ffn_gain
x = attn(x) + x * attn_gain
```

- **Downsampling** is a 2×2 average pool followed by a linear `C → 2C`.
- **Upsampling** is a linear `2C → C` followed by a 2× upsample, then the skip is added with `skip_gain`.
- **Feed-forward** in windowed blocks uses grouped linears (groups of 32 channels; 8 groups at 512 channels). The
  activation is a clamped polynomial: `t = clamp(h, -4, 4); h * (0.89453125 + t * (0.447265625 - 0.055908203125 * |t|))`.
- **Windowed attention** is cosine attention over 8×8 windows (64 tokens), 32 channels per head, with a learned
  64×64 bias per head and four shift phases: (0,0), (4,4), (0,4), (4,0).
- **Global attention** (bottleneck only) is cosine attention over all tokens, with no bias.
- The attention exponential is an approximation built from a clamped ramp and FP16 bit manipulation
  (`attention_exp` in the source). Any kernel must reproduce that function, not a true `exp`.

## M3. The three changes from the original

| # | Change | Original | Ours |
|---|---|---|---|
| 1 | Head intensity | residual ÷ 4 | residual ÷ 2 (`rgb_divisor = 2.0`) |
| 2 | Upsampling | nearest neighbour | bilinear, `align_corners=False` |
| 3 | Attention in 14 blocks | cosine attention | `DepthwiseAttention` |

The 14 replaced blocks (`COMPACT_REPLACEMENTS`):

- `first`, `last`
- `encoder.0.0`, `encoder.0.1`, `decoder.0.0`, `decoder.0.1`
- `encoder.L.1` and `decoder.L.1` for L = 1 to 4

What still uses real attention: 8 windowed blocks (`encoder.L.0` and `decoder.L.0` for L = 1 to 4) and the 8
global-attention bottleneck blocks.

`DepthwiseAttention` is:

```
value   = Linear(C, C)(x)                       # the V slice of the old QKV weight
context = Conv2d(C, C, 3, padding=1, groups=C)  # depthwise, no bias
out     = project(context)                      # the old attention output projection
```

Q and K no longer exist in those blocks. The depthwise conv works on a spatial neighbourhood, so it touches memory
differently from the attention it replaces (KERNELS §K4).

## M4. Output intensity

`neural = clamp(frame + head_rgb / divisor, 0, 1)`.

Decision D7: the model runs with divisor 2 by default, which is intensity 1.0. Intensity is tunable from 0.0 to
2.0, with `divisor = 2 / intensity`:

| Intensity | Divisor | Meaning |
|---|---|---|
| 0.0 | — | no neural residual |
| 0.5 | 4 | the original NVIDIA strength |
| 1.0 | 2 | our default |
| 2.0 | 1 | maximum |

How the host's `DLSSNR.Intensity` (0 to 1 in LarpMoreBetter) maps onto this scale is open: §O5.

**Implemented 2026-12-22 (NATIVE §N12).** `NrFrame.intensity` with the flag `NR_INTENSITY` sets it per frame:
`neural = clamp(frame + head_rgb × intensity / 2, 0, 1)`, clamped to 0 to 2; without the flag 1.0; a value that
is not finite refuses the frame. Only the RGB residual is scaled; the blend with the history is unchanged, and the
stored history is the blended output at that frame's intensity, as in the reference. So 0.0 means "no residual",
not "network off": a still comes out equal to its input, a frame with history still blends the history in.
Against the PyTorch reference with `rgb_divisor = 2 / intensity`: at most 1 code at 0, 0.5, 1, 1.5 and 2. The
brightening on the two in-game sequences (FP8, codes over the input, whole frame / midtones): 0.25: +1.3 to +1.5 /
+1.7; 0.5: +2.6 to +3.1 / +3.6; 0.75: +4.1 to +4.7 / +5.6; 1.0: +5.6 to +6.5 / +7.7. The FP8 error against FP16
scales as intensity squared up to 1.0 and a little faster above. Pictures to choose a default from:
`native/out/examples_intensity/`. **The default stays 1.0 until the user picks.**

## M5. Inputs and outputs

Input tensor, 16 channels per pixel, channels last:

| Channels | Content |
|---|---|
| 0–2 | noise (standard normal) |
| 3 | ones |
| 4–6 | `(current RGB − 0.5) / 8` |
| 7–9 | `(previous RGB − 0.5) / 8`; the current frame again when there is no history |
| 10–15 | controls: `style/128`, `local_tone`, then structure, skin and mask terms (see `set_controls`) |

Control defaults: style 2, local tone 1.0, structure 1.0, skin structure −1 (follow structure), auto mask on.

Padding: the frame is mirror-padded to the working extent. Alignment is 64, doubled per axis depending on the
parity of `ceil(size / 8)`, with a minimum of 320 and one extra cell when both sides are multiples of four
alignments (`working_extent`). This matches the reference plan for native 5-level networks and must not be
"simplified".

Output: 4 channels. Channels 0–2 are the RGB residual. Channel 3 is a blend logit:

```
weight = clamp(sigmoid(logit) * blend_scale * blend_multiplier, 0, 1)
out    = lerp(neural, previous, weight where history is valid, else 0)
```

Stills and the first frame do not blend. `blend_scale` is stored in the checkpoint and must be in (0, 1].

**What the controls do on this checkpoint (2026-12-23, ledger; `tools/replay/controls.py`).** Its metadata lists one
setting only (style 2, tone 1, structure 1, skin -1, auto mask on), so other values may be outside what the
distillation covered. They still act. On ten varied scenes, `local_tone` 0 is worth about intensity 0.5 (brightening
+4.1 codes for both, texture 1.06 for both); the first sweep, on two sequences, had it ahead. Structure 0.5 keeps the
texture with less grain; 2 blurs faces. Style 0 and 1 and auto mask off brighten more; skin structure and the history
blend are at or near the noise floor. More input noise adds grain, not detail. The engine reads the controls once, from the weight file's header; the
`.qcal` and `.gcal` were calibrated with the defaults.

**Gains and controls together (2026-12-23, `tools/params/sweep.py`, `tools/params/stages.py`, ledger).** 199
combinations on ten pairs, then eight finalists on nine unseen pairs, in FP8 and on both sequences. Scaling
`main_gain` by 0.85, `full_skip_gain` by 1.3, `skip_gain.0` and `.1` by 0.7, with structure 0.5 and the noise columns
of `lift` by 0.5 (finalist E) keeps the texture of the shipped setting (1.14 against 1.13), with grain 0.16 against
0.28 codes, shadows raised by 5.9 against 10.5 codes and contrast 1.03 against 0.96. In the bright in-game sequences
it brightens more than the shipped setting (+6.5 and +7.4 against +5.4 and +6.0) and its frame-to-frame change is 3
to 6 % higher. All but the intensity are values of the weight file: no kernel changes, but none can be set per frame
today. **Nothing is adopted: the user judges the pictures** (`native/out/params/3_finalistes/`, `comparer.html`).

## M6. Weight mapping

The first task of the project. Two layouts must be reconciled:

- **PyTorch**: the state dict of `DLSSModel`. Grouped linears are stored as one `[G, O, I]` tensor in reference
  checkpoints and split into `weight0…weightG-1` on load. `head.weight` has 4 output channels.
- **Vulkan / PTX**: the layout the OpenDLSS engine loads (its `src/nr_model.cpp` re-lays weights out for the
  kernels; see its `docs/weights.md`).

The model source refers to a `convert_vulkan_to_torch.py` script. It is not in this folder and not in OpenDLSS's
README. We need it, or we rewrite the inverse direction ourselves: §O3.

New tensors with no counterpart in the original layout: `value.weight` and `dwconv.weight` in each of the 14
replaced blocks. Removed: their `qkv.weight`, `temperature` and `bias`.

## M7. Checkpoints on disk

Opened with PyTorch on 2026-12-22 (`weights_only=True`). All share `meta.format = dlss-compact-te-full-v1`,
width 32, depths (2,2,2,2,2), bottleneck 8, a 4-channel head and `blend_scale = 0.7671`. Weights are FP16 with a
few FP32 tensors.

| File | Tensors | Parameters | Attention | Extra contents |
|---|---|---|---|---|
| `model/model_0001000.pt` | 372 | 113.34 M | 30 `qkv` (22 windowed, 8 global), no DWConv | none |
| `weights/checkpoint_0000250.pt` … `_0001000.pt` | 358 | 111.69 M | 14 DWConv, 16 `qkv` (8 windowed, 8 global) | optimizer, grad scaler |
| `weights/e2e_distill_0007000.pt` | 358 | 111.69 M | 14 DWConv, 16 `qkv` | optimizer, grad scaler, distillation discriminator, `stage`, `meta.progressive` |

- `model_0001000.pt` is the compact model with attention in every one of its 30 blocks. It is the teacher of the
  DWConv models and what `native/` runs (NATIVE §N2). Its `model_kwargs` carry no `rgb_divisor`.
- The four `checkpoint_*` files and `e2e_distill_0007000.pt` are the DWConv model of §M3, with
  `rgb_divisor = 2.0` and the 14 `attention_replacements` in `model_kwargs`.
- **Order of training** (metadata against the files' SHA-256, 2026-12-26): `model_0001000` → `e2e_distill_0007000` →
  `checkpoint_0000250` … `_0001000`. The `base_sha256` of the last four is the hash of `e2e_distill_0007000.pt`; they add up
  to 1000 steps with a "dual teacher, material preservation" objective, and move single tensors by up to 1.6 %
  (the bottleneck's `ffn.contract`): a visibly different picture (ledger, 2026-12-26).
- All list the same `dataset_b` (9899 pairs of 13 videos). The 150 pairs of `pair_000000001950/` carry names found in it, so
  they are probably training frames for every one of them.
- The optimizer state explains the 1.34 GB size. Only `model` is needed for deployment.

`e2e_distill_0007000.pt` ships (§O2); whether a later file replaces it: DECISIONS §D54.

`load_model` expects either a bare state dict or `{"model": ..., "meta": {...}}`.

## M8. Relation to NVIDIA's builds

| Build | Network | Notes |
|---|---|---|
| 310.8.0 | 71 blocks, about 141 MiB of weights | What OpenDLSS reimplements |
| 310.9.16 | "new", smaller model | What our compact checkpoint derives from; DLSSNR-AMD calls it `dlssnr-small.bin` |

OpenDLSS's kernels were written for 310.8.0. Our network is the 310.9.16 compact one plus the changes in §M3.
Expect differences in block count and channel plan, not just in the three changes.

## M9. The model's parameters at run time (2026-12-23)

`nr_set_params` (`native/nr.h`, `NrParams`) changes them from the next frame on; `nr_d3d12_set_params` is the same on
the Direct3D adapter (`nr_d3d12_features` bit 16). The intensity keeps its own entry (§M4).

| Field | Shipped | Range | What it is |
|---|---|---|---|
| `style` | 2 | 0 to 10 | conditioning lane 0, `style / 128`; made for 0, 1, 2 |
| `tone` | 1 | -1 to 2 | lane 1 |
| `structure` | 1 | 0 to 2 | lanes 2 to 4, as `set_controls` lays them out |
| `skin` | -1 | 0 to 2, or negative | structure of faces and skin; negative: follows `structure` |
| `auto_mask` | 1 | 0 or 1 | 0: `structure` alone, `skin` unused |
| `noise` | 1 | 0 to 2 | factor on the three noise features |
| `blend` | 1 | 0 to 2 | factor on `blend_scale`, which stops at 1 (reached at 1.30) |
| `main_gain`, `full_skip` | 1 | 0 to 2 | factors on `main_gain` and `full_skip_gain` (the last merge) |
| `skip[0..4]` | 1 | 0 to 2 | factors on `skip_gain.0` (1/2 of the size) to `skip_gain.4` (1/32) |

- **How.** Noise, lanes and the blend's cap are fields of the frame slot. The gains are rewritten in card memory, where
  every merge kernel reads them. On the FP8 path the lanes sit in the bias column of the lift's table
  (`features16.cuh`), which is packed again with its first scale. Nothing is rebuilt, no kernel was added to the graph.
- **Checked** (`tools/params/live_check.py`, four-image DLL on the RTX 5060): without a call, with null, and after a
  change taken back, the output is bit-identical to the DLL of before, in FP8 and FP16. Twelve settings against the same values
  written in the weight file: identical, or 1 code where the noise is scaled (FP16); in FP8 the noise is rounded at
  another place, and the live path is no further from FP16 than the file (E: 2.1e-4 against 2.2e-4). Switching while
  running gives the bits of an engine that had the setting from the start.
- **The `.qcal` and `.gcal` were made at the shipped values.** They hold no lift and no gain. Far from the shipped
  values FP8 leaves FP16: 1.1e-2 of MSE with everything at its largest.
- **What the player sets** is the intensity, `style`, `tone`, `structure` and `skin` (DECISIONS §D55), or a host's `DLSSNR.*` controls (INTEGRATION §I14); the other fields stay at 1.
  Presets A to H (§M5) remain only in the F10 menus of the patched hosts.
