"""Sweep the model's own controls (MODEL M5, channels 10-15), the input noise and the history blend on a captured
sequence, with history, through the PyTorch FP16 reference (the engine equals it to 5e-7, INTEGRATION I13).

    python tools/replay/controls.py native/out/seq/seq-003135 <out-dir> [--frames 0:12] [--only base,style0]
        [--set "name:style=1,local_tone=0.5,structure=1.2,skin_structure=-1,auto_mask=1,noise=1,blend=1,intensity=1"]

Every variant starts from its own frame 0 run as a still. Writes the last frame of each variant as a PNG, a table
(controls.md, controls.json) and a sheet of a crop. In 8-bit codes: lift = mean(out - in); shadows/mids/highs = the
same for input luma 0-64, 64-128, 128-255; diff = mean |out - base|; detail = mean |luma - 5x5 box mean| over the
input's; grain = 2x2 mixed difference over the input's; sat = mean (max - min of RGB) over the input's; flick = mean
|out(t) - out(t-1)| over the input's. The four ratios are 1.00 for a picture left as it is.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay  # noqa: E402  (also puts native/ on the path)

DEFAULT = dict(style=2, local_tone=1.0, structure=1.0, skin_structure=-1.0, auto_mask=1, noise=1.0, blend=1.0, intensity=1.0)
SWEEP = {
    "base": {}, "style0": dict(style=0), "style1": dict(style=1),
    "tone0": dict(local_tone=0.0), "tone0.5": dict(local_tone=0.5), "tone1.5": dict(local_tone=1.5),
    "struct0": dict(structure=0.0), "struct0.5": dict(structure=0.5), "struct1.5": dict(structure=1.5),
    "struct2": dict(structure=2.0), "skin0": dict(skin_structure=0.0), "skin2": dict(skin_structure=2.0),
    "mask_off": dict(auto_mask=0), "noise0": dict(noise=0.0), "noise0.5": dict(noise=0.5),
    "blend0": dict(blend=0.0), "blend0.5": dict(blend=0.5), "blend1.25": dict(blend=1.25),
    "intensity0.5": dict(intensity=0.5),
}


def parse_set(text):
    name, _, body = text.partition(":")
    values = {}
    for item in filter(None, body.split(",")):
        key, value = item.split("=")
        if key not in DEFAULT:
            raise SystemExit(f"unknown control {key}; known: {', '.join(DEFAULT)}")
        values[key] = int(value) if key in ("style", "auto_mask") else float(value)
    return name, values


def detail(rgb):
    y = np.pad(replay.luma(rgb.astype(np.float32)), 2, mode="edge").astype(np.float64)
    table = np.pad(y, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    box = (table[5:, 5:] - table[:-5, 5:] - table[5:, :-5] + table[:-5, :-5]) / 25
    return float(np.abs(y[2:-2, 2:-2] - box).mean())


def saturation(rgb):
    return float((rgb.max(-1).astype(np.int16) - rgb.min(-1)).mean())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--frames", default="0:12")
    parser.add_argument("--only")
    parser.add_argument("--set", action="append", default=[], dest="sets")
    parser.add_argument("--crop-view", help="x,y,w,h of the sheet's crop; default: where the base changes the picture most")
    parser.add_argument("--checkpoint", type=Path, default=replay.ROOT / "weights/e2e_distill_0007000.pt")
    args = parser.parse_args()
    import compare
    import torch
    from PIL import Image

    variants = dict(SWEEP)
    if args.only:
        variants = {k: variants[k] for k in args.only.split(",")}
    variants.update(parse_set(s) for s in args.sets)
    variants = {"base": {}, **variants}
    (args.out / "work").mkdir(parents=True, exist_ok=True)
    common = SimpleNamespace(sequence=args.sequence, frames=args.frames, crop=None, seed_history="own", seed="counter",
                             reset_every=0, motion="as-is", mv_scale=1.0, mv_sampling="bilinear", torch_stats=False,
                             out=args.out, checkpoint=args.checkpoint)
    plan = replay.Plan(common)
    pictures = [plan.cut(plan.seq.picture(i, "in"))[..., :3].copy() for i in plan.indices]
    level = replay.luma(pictures[-1].astype(np.float32))
    masks = [level < 64, (level >= 64) & (level < 128), level >= 128]
    in_flick = np.mean([np.abs(a.astype(np.int16) - b).mean() for a, b in zip(pictures[1:], pictures)])
    reference, noise = compare.reference_model, compare.noise
    model = reference(args.checkpoint, replay.ROOT / "tools/reference/model_compact_te.py", "cuda")
    cached = {}
    rows, base, finals = {}, None, {}
    for name, change in variants.items():
        v = {**DEFAULT, **change}
        model.set_controls(v["style"], v["local_tone"], v["structure"], v["skin_structure"], bool(v["auto_mask"]))
        compare.reference_model = lambda *_: model

        def scaled(h, w, seed, factor=v["noise"]):
            if seed not in cached:
                cached[seed] = noise(h, w, seed)
            return cached[seed] * factor
        compare.noise = scaled
        common.blend_multiplier = v["blend"]
        model.rgb_divisor = 2.0
        common.intensity = None if v["intensity"] == 1.0 else v["intensity"]
        start = time.time()
        with replay.GpuLock():
            replay.run_torch(common, plan, "torch")
        stack = np.load(replay.stack_path(args.out, "torch"))
        last, picture = stack[-1], pictures[-1]
        if base is None:
            base = last
        delta = last.astype(np.int16) - picture
        rows[name] = dict(
            settings=v, lift=float(delta.mean()), **{k: float(delta[m].mean()) for k, m in zip(("shadows", "mids", "highs"), masks)},
            diff=float(np.abs(last.astype(np.int16) - base).mean()), detail=detail(last) / detail(picture),
            grain=float(replay.grain_map(last).mean() / replay.grain_map(picture).mean()), sat=saturation(last) / saturation(picture),
            flick=float(np.mean([np.abs(a.astype(np.int16) - b).mean() for a, b in zip(stack[1:], stack)]) / in_flick))
        finals[name] = last
        Image.fromarray(last).save(args.out / f"{name}.png")
        print(f"{name}: {time.time() - start:.0f} s", file=sys.stderr, flush=True)
    replay.stack_path(args.out, "torch").unlink(missing_ok=True)
    Image.fromarray(pictures[-1]).save(args.out / "input.png")

    keys = ("lift", "shadows", "mids", "highs", "diff", "detail", "grain", "sat", "flick")
    lines = [f"# Controls on `{args.sequence}`, frames {args.frames}, last frame", "", "| variant | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    lines += [f"| {n} | " + " | ".join(f"{r[k]:.2f}" for k in keys) + " |" for n, r in rows.items()]
    (args.out / "controls.md").write_text("\n".join(lines) + "\n")
    (args.out / "controls.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(lines))

    if args.crop_view:
        x, y, w, h = map(int, args.crop_view.split(","))
    else:
        w, h = 480, 300
        change = np.abs(base.astype(np.int16) - pictures[-1]).mean(-1)
        spots = [(change[b:b + h, a:a + w].mean(), a, b) for b in range(0, plan.height - h + 1, 60) for a in range(0, plan.width - w + 1, 60)]
        _, x, y = max(spots)
    tiles = [replay.label(np.ascontiguousarray(p[y:y + h, x:x + w]), n) for n, p in {"input": pictures[-1], **finals}.items()]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    Image.fromarray(np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)])).save(args.out / "sheet.png")


if __name__ == "__main__":
    main()
