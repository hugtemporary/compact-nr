# Merging a LoRA into the weights: `tools/lora_merge.py` (2026-12-27)

    python tools/lora_merge.py <checkpoint.pt> <merged.pt> --lora <file> <strength> [--lora <file> <strength> ...]
    python native/export.py <merged.pt> <weights.fp16>

The engine needs no change and no kernel: the LoRA is in the weights before the export. **The author's format is unknown**; the tool reads the
common ones (listed at the top of the file) and refuses the rest before it writes anything. The test files were made by us: his first file
is the real test. If a name is refused, the place to extend is `PAIR`, `PREFIXES` or `targets`.

## After a merge, the calibration has to be made again

`.qcal`, `.gcal` and `.i8cal` belong to one set of weights (NATIVE §N11, QUANTIZATION §Q6); the tool says so after every merge. By those pages, an old
full `.qcal` puts the old weights back on the FP8 path (the LoRA would seem to do nothing), and an old `.i8cal` passes the self-check and is wrong
(TODO). So a player cannot drop a LoRA in: `collect.py` 13 min, `gptq.py` 4 min, `int8cal.py` 40 s by the docs, then `merge.py`, the `.gcal` and the gate.

## Tests (CPU, `e2e_distill_0007000.pt`, 358 tensors, synthetic LoRAs)

| Check | Result |
|---|---|
| Strength 0 | every tensor identical byte for byte; the exported file identical to the checkpoint's (223384620 bytes) |
| Known change at 0.75: two linears, a split grouped linear (8 parts) as one [G,O,I], one part of another, a 3x3 depthwise | the 12 weights equal the FP32 result exactly, 2.8e-8 at most from FP64; the other 346 untouched |
| `export.py` on the result, and on a bare state dict with `--meta-from` | taken unchanged |
| +0.5 and -0.5 of one file | the base again, exactly |
| FP16 checkpoint | summed in FP32, rounded once |
| 18 bad files: unknown names, DoRA, bias, wrong or transposed shapes, half pairs, two adapters, NaN, FP16 overflow, ... | all refused, nothing written |
| PEFT's `adapter_config.json`, with and without `use_rslora` | alpha / rank, alpha / sqrt(rank) |

## Limits

- **Without an alpha in the file, alpha = rank is assumed**, and the output says so; `--alpha` sets it. A wrong guess only scales the change.
- Convolutions: only A [r,I,h,w] with B [O,r,1,1] whose product has the weight's own shape. All 3x3 weights here are depthwise (I = 1).
- The optimizer state is dropped: the output is for the export, not for training on.
- `.safetensors`: the reading code has not run, the package is not in this environment (the refusal without it was tested).
- Not run: the engine on merged weights, and no picture was looked at.
- If the LoRA carries a `base_sha256`, as the author's checkpoints do, another base gives a warning, not a refusal.
