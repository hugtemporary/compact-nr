"""Run the engine on the clean pairs with the model's parameters changed, measure, and draw comparison sheets.

    python tools/params/sweep.py <stage> <out-dir> [--no-sheets]        stages: see tools/params/stages.py
    python tools/params/sweep.py check <out-dir>                                engine against PyTorch, a few settings

Scenes: ten pairs of pair_000000001950/ (4K JPEG, Lanczos to 1920x1080). Each variant runs prev.jpg as a still, then
curr.jpg with prev's output as history through motion.npy (current-to-previous, 4K pixels): one frame of history, not a
settled one. Every variant sees the same noise seeds.

Parameters (default in brackets). Those of the weight file are changed in a scratch copy of model_dwconv.fp16, so the
engine is the one that ships, unmodified:
  style [2], tone [1], structure [1], skin [-1: follows structure], mask [1]    the header's controls (MODEL M5)
  intensity [1]                                                                  NrFrame.intensity (MODEL M4)
  noise [1]        scale of the three noise columns of lift.weight
  blend [1]        scale of blend_scale (at most 1.30: the engine wants blend_scale <= 1)
  full_skip, main [1]              scale of full_skip_gain, main_gain (the last merge, full resolution)
  skip_fine, skip_deep [1]         scale of skip_gain.0-1, skip_gain.2-4
  seed [0]         frames run before the scenes: another noise draw, nothing else (the floor of what counts as a change)

Metrics, 8-bit codes or ratios to the input: lift = mean(out - in); shadows, mids, highs = the same for input luma
0-64, 64-128, 128-255; tone = mean |33x33 box mean of (out - in)|, the broad change of level; contrast = std of luma;
detail = mean |luma - 5x5 mean| (texture: outside the calmest
quarter of the input; grain: the codes added inside that quarter, where nothing should be added); sat = mean (max - min of RGB); diff = mean |out - base|. Means over the scenes.
"""
import argparse
import ctypes as C
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT / "native"), str(ROOT / "tools" / "replay")]
W, H = 1920, 1080
CW, CH = 480, 360
# pair: (name, x, y of the 1:1 crop)
SCENES = {55500: ("face-sun", 840, 60), 68850: ("face-window", 600, 80), 57300: ("face-shade", 480, 150), 42900: ("face-tattoo", 270, 130),
          109500: ("road-clouds", 700, 180), 128400: ("garden", 700, 640), 72450: ("sunset", 760, 420),
          24900: ("fence", 760, 220), 97200: ("night-neon", 900, 200), 83850: ("corridor", 420, 300)}
DEFAULT = dict(style=2.0, tone=1.0, structure=1.0, skin=-1.0, mask=1, intensity=1.0, noise=1.0, blend=1.0, full_skip=1.0, main=1.0,
               skip_fine=1.0, skip_deep=1.0, seed=0)
METRICS = ("lift", "shadows", "mids", "highs", "tone", "contrast", "detail", "texture", "grain", "sat", "diff")


def settings(change):
    unknown = set(change) - set(DEFAULT)
    if unknown:
        raise SystemExit(f"unknown parameters {unknown}")
    return {**DEFAULT, **change}


def controls(v):
    """The six conditioning values, as set_controls (tools/reference/model_compact_te.py) but without its range check."""
    s, skin = v["structure"], v["structure"] if v["skin"] == -1 else v["skin"]
    return (v["style"] / 128, v["tone"], 1.0 if v["mask"] else s, skin if v["mask"] else -1.0, s if v["mask"] else -1.0, 0.0)


class Weights:
    """A scratch copy of the weight file whose header and small tensors are rewritten for each variant."""

    def __init__(self, source, target):
        shutil.copyfile(source, target)   # never the original: it is hard-linked elsewhere
        self.path, self.where, self.original = target, {}, {}
        with open(target, "rb") as f:
            self.header = list(struct.unpack("<8sII7f", f.read(44)))
            for _ in range(self.header[2]):
                length, count = struct.unpack("<II", f.read(8))
                name, offset = f.read(length).decode(), 0
                offset = f.tell()
                if name in ("lift.weight", "full_skip_gain", "main_gain", "blend_scale") or name.startswith("skip_gain."):
                    self.where[name], self.original[name] = offset, np.frombuffer(f.read(2 * count), np.float16).copy()
                else:
                    f.seek(2 * count, 1)

    def apply(self, v):
        tensors = {k: a.astype(np.float32) for k, a in self.original.items()}
        tensors["lift.weight"].reshape(32, 16)[:, :3] *= v["noise"]
        tensors["blend_scale"][:] = np.clip(tensors["blend_scale"] * v["blend"], 1e-5, 1.0)
        tensors["full_skip_gain"] *= v["full_skip"]
        tensors["main_gain"] *= v["main"]
        for level in range(5):
            tensors[f"skip_gain.{level}"] *= v["skip_fine"] if level < 2 else v["skip_deep"]
        with open(self.path, "r+b") as f:
            f.write(struct.pack("<8sII7f", *self.header[:3], *controls(v), self.header[9]))
            for name, a in tensors.items():
                f.seek(self.where[name])
                f.write(a.astype(np.float16).tobytes())


def load_scene(pair):
    folder = ROOT / "pair_000000001950" / f"pair_{pair:012d}"
    pictures = []
    for name in ("prev.jpg", "curr.jpg"):
        rgb = np.asarray(Image.open(folder / name).convert("RGB").resize((W, H), Image.LANCZOS))
        pictures.append(np.dstack([rgb, np.full((H, W), 255, np.uint8)]))
    motion = np.load(folder / "motion.npy").astype(np.float32).reshape(H, 2, W, 2, 2).mean((1, 3))   # still in 4K pixels
    return pictures[0], pictures[1], np.ascontiguousarray(motion)


def worker(job):
    """Every variant on every scene through one DLL; outputs into a memory-mapped stack [variant][scene]."""
    import smoke
    nr, cu = smoke.native(Path(job["dll"])), smoke.cuda()
    ok = smoke.check
    device, context = C.c_int(), smoke.P()
    ok(cu.cuInit(0)); ok(cu.cuDeviceGet(C.byref(device), 0)); ok(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); ok(cu.cuCtxSetCurrent(context))
    with ThreadPoolExecutor(5) as pool:
        scenes = list(pool.map(load_scene, job["scenes"]))

    def upload(a):
        p = smoke.U64()
        ok(cu.cuMemAlloc_v2(C.byref(p), a.nbytes)); ok(cu.cuMemcpyHtoD_v2(p, a.ctypes.data, a.nbytes))
        return p
    scenes = [[upload(a) for a in s] for s in scenes]
    target, picture = smoke.U64(), np.empty((H, W, 4), np.uint8)
    ok(cu.cuMemAlloc_v2(C.byref(target), picture.nbytes))
    weights = Weights(ROOT / "native/out/model_dwconv.fp16", Path(job["scratch"]) / f"w{job['part']}.fp16")
    stack = np.load(job["stack"], mmap_mode="r+")
    for index, v in job["variants"]:
        weights.apply(v)
        engine = smoke.P()
        if nr.nr_create(str(weights.path), 0, W, H, C.byref(engine)):
            raise RuntimeError(nr.nr_error().decode())
        stream = nr.nr_stream(engine)

        def run(source, motion):
            f = smoke.Frame(C.sizeof(smoke.Frame), (smoke.NR_MOTION if motion else smoke.NR_RESET) | smoke.NR_INTENSITY, source.value, target.value,
                            0, W * 4, W * 4, 0, 0, 0, 0.0, 0.0, v["intensity"])
            if motion:
                f.motion_xy, f.motion_width, f.motion_height, f.motion_pitch = motion.value, W, H, W * 8
                f.motion_scale_x, f.motion_scale_y = 1 / 3840, 1 / 2160
            if nr.nr_enqueue(engine, C.byref(f)):
                raise RuntimeError(nr.nr_error().decode())
            ok(cu.cuStreamSynchronize(stream))
        for _ in range(int(v["seed"])):
            run(scenes[0][0], None)
        for s, (before, now, motion) in enumerate(scenes):
            run(before, None)
            run(now, motion)
            ok(cu.cuMemcpyDtoH_v2(picture.ctypes.data, target, picture.nbytes))
            stack[index, s] = picture[..., :3]
        nr.nr_destroy(engine)
    stack.flush()


def worker_sequence(job):
    """Every variant on in-game sequences with their whole history: last frames, and per-frame level and flicker."""
    import smoke
    import replay
    nr, cu, ok = smoke.native(Path(job["dll"])), smoke.cuda(), smoke.check
    device, context = C.c_int(), smoke.P()
    ok(cu.cuInit(0)); ok(cu.cuDeviceGet(C.byref(device), 0)); ok(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); ok(cu.cuCtxSetCurrent(context))

    def upload(a):
        p = smoke.U64()
        ok(cu.cuMemAlloc_v2(C.byref(p), a.nbytes)); ok(cu.cuMemcpyHtoD_v2(p, a.ctypes.data, a.nbytes))
        return p
    weights = Weights(ROOT / "native/out/model_dwconv.fp16", Path(job["scratch"]) / f"w{job['part']}.fp16")
    target, picture = smoke.U64(), np.empty((H, W, 4), np.uint8)
    ok(cu.cuMemAlloc_v2(C.byref(target), picture.nbytes))
    stack = np.load(job["stack"], mmap_mode="r+")
    for s in job["sequences"]:
        plan = replay.Plan(argparse.Namespace(sequence=ROOT / "native/out/seq" / s, frames=f"0:{stack.shape[2]}", crop=None, seed_history="own", reset_every=0,
                                              motion="as-is", mv_scale=1.0, mv_sampling="bilinear"))
        frames = []
        for k in range(len(plan)):
            rgba, flags, field, sx, sy = plan.frame(k)
            field = None if field is None else np.ascontiguousarray(field, np.float32)
            frames.append((upload(rgba), flags, None if field is None else (upload(field), field.shape), sx, sy))
        for index, v in job["variants"]:
            weights.apply(v)
            engine = smoke.P()
            if nr.nr_create(str(weights.path), 0, W, H, C.byref(engine)):
                raise RuntimeError(nr.nr_error().decode())
            for k, (source, flags, field, sx, sy) in enumerate(frames):
                f = smoke.Frame(C.sizeof(smoke.Frame), flags | smoke.NR_INTENSITY, source.value, target.value, 0, W * 4, W * 4, 0, 0, 0, 0.0, 0.0, v["intensity"])
                if field:
                    f.motion_xy, f.motion_width, f.motion_height, f.motion_pitch = field[0].value, field[1][1], field[1][0], field[1][1] * 8
                    f.motion_scale_x, f.motion_scale_y = sx, sy
                if nr.nr_enqueue(engine, C.byref(f)):
                    raise RuntimeError(nr.nr_error().decode())
                ok(cu.cuStreamSynchronize(nr.nr_stream(engine)))
                ok(cu.cuMemcpyDtoH_v2(picture.ctypes.data, target, picture.nbytes))
                stack[index, job["sequences"].index(s), k] = picture[..., :3]
            nr.nr_destroy(engine)
        for source, _, field, _, _ in frames:
            cu.cuMemFree_v2(source)
            if field:
                cu.cuMemFree_v2(field[0])
    stack.flush()


def run_engine(variants, scratch, fp8=False, parts=3, scenes=None, sequences=None, frames=30):
    """uint8 [variant][scene][H][W][3] of a {name: change} table, in three processes under one hold of the GPU lock."""
    from replay import GpuLock
    scenes = list(scenes or SCENES)
    path = Path(scratch) / f"stack{'8' if fp8 else '16'}.npy"
    shape = (len(sequences), frames) if sequences else (len(scenes),)
    np.lib.format.open_memmap(path, "w+", np.uint8, (len(variants), *shape, H, W, 3)).flush()
    table = list(enumerate(settings(c) for c in variants.values()))
    env = {k: v for k, v in os.environ.items() if not k.startswith("NR_")}
    env["NR_LOG"] = "0"
    if fp8:
        env.update(NR_QCAL=str(ROOT / "native/out/model_dwconv.fp16.qcal"), NR_GLOBAL_CALIB=str(ROOT / "native/out/model_dwconv.fp16.gcal"))
    else:
        env["NR_FP16"] = "1"
    start = time.time()
    with GpuLock():
        running = []
        for part in range(min(parts, len(table))):
            job = Path(scratch) / f"job{part}.json"
            job.write_text(json.dumps(dict(dll=str(ROOT / "native/out/compact_nr.dll"), scratch=str(scratch), part=part, stack=str(path),
                                           scenes=scenes, sequences=sequences, variants=table[part::parts])))
            running.append(subprocess.Popen([sys.executable, __file__, "--worker", str(job)], env=env))
        if any([p.wait() for p in running]):
            raise SystemExit("an engine process failed")
    print(f"  engine: {len(table)} variants x {shape} pictures in {time.time() - start:.0f} s", file=sys.stderr, flush=True)
    return np.load(path, mmap_mode="r")


# ---- metrics --------------------------------------------------------------------------------------------------------

def luma(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def measure_all(stack, inputs, base):
    """METRICS of every [variant][scene], on the GPU. base: [scene] pictures of the variant `diff` refers to."""
    import torch
    from torch.nn.functional import avg_pool2d, pad
    from replay import GpuLock

    def box(y, r):
        return avg_pool2d(pad(y[None, None], (r, r, r, r), mode="replicate"), 2 * r + 1, 1)[0, 0]

    def basics(rgb):
        y = luma(rgb)
        return y, (y - box(y, 2)).abs(), (rgb.amax(-1) - rgb.amin(-1)).mean()
    rows = [[None] * len(inputs) for _ in stack]
    with GpuLock(), torch.inference_mode():
        load = lambda a: torch.from_numpy(np.array(a)).cuda().float()
        for s, picture in enumerate(inputs):
            y0, d0, sat0 = basics(load(picture))
            bins = [y0 < 64, (y0 >= 64) & (y0 < 128), y0 >= 128]
            busy = box(d0, 7)                       # flat: the calmest quarter of what is not a black bar
            flat = (y0 > 8) & (y0 < 250) & (busy <= torch.quantile(busy[(y0 > 8) & (y0 < 250)][::7], 0.25))
            reference = load(base[s])
            for v in range(len(stack)):
                rgb = load(stack[v, s])
                y, d, sat = basics(rgb)
                e = y - y0
                rows[v][s] = {k: float(x) for k, x in dict(
                    lift=e.mean(), shadows=e[bins[0]].mean(), mids=e[bins[1]].mean(), highs=e[bins[2]].mean(), tone=box(e, 16).abs().mean(),
                    contrast=y.std() / y0.std(), detail=d.mean() / d0.mean(), texture=d[~flat].mean() / d0[~flat].mean(), grain=d[flat].mean() - d0[flat].mean(),
                    sat=sat / sat0, diff=(rgb - reference).abs().mean()).items()}
    return rows


def mean_row(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in METRICS}


def table(names, results):
    lines = ["| variant | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for name, rows in zip(names, results):
        m = mean_row(rows)
        lines.append(f"| {name} | " + " | ".join(f"{m[k]:.2f}" for k in METRICS) + " |")
    return "\n".join(lines) + "\n"


# ---- sheets ---------------------------------------------------------------------------------------------------------

def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def tag(picture, lines, size=18):
    image = Image.fromarray(np.ascontiguousarray(picture))
    draw, f = ImageDraw.Draw(image), font(size)
    width = max(draw.textlength(t, font=f) for t in lines) + 10
    draw.rectangle((0, 0, width, (size + 4) * len(lines) + 4), fill=(0, 0, 0))
    for i, t in enumerate(lines):
        draw.text((5, 2 + i * (size + 4)), t, fill=(255, 230, 0) if i == 0 else (255, 255, 255), font=f)
    return np.asarray(image)


def crop(picture, scene, size, full):
    """The scene's 1:1 crop, or the whole frame scaled to that width."""
    if full:
        return np.asarray(Image.fromarray(np.asarray(picture)).resize((size[0], size[0] * H // W), Image.LANCZOS))
    x, y = max(0, min(scene[1] + (CW - size[0]) // 2, W - size[0])), max(0, min(scene[2] + (CH - size[1]) // 2, H - size[1]))
    return np.asarray(picture)[y:y + size[1], x:x + size[0]]


def sheet(path, columns, rows=None, full=False, size=(CW, CH), numbers=None, scenes=None):
    """columns: [(title, [picture per scene])]; one row per scene. full: whole frames at 480x270, else 1:1 crops."""
    scenes = scenes or list(SCENES.values())
    lines = []
    for s in rows if rows is not None else range(len(scenes)):
        name = scenes[s][0]
        tiles = []
        for c, (title, pictures) in enumerate(columns):
            p = crop(pictures[s], scenes[s], size, full)
            text = [title] + ([name] if c == 0 else []) + ([numbers[c][s]] if numbers and numbers[c] else [])
            tiles.append(tag(p, text))
        lines.append(np.concatenate(tiles, 1))
    Image.fromarray(np.concatenate(lines)).save(path, quality=93, subsampling=0)


def check(out):
    """The patched engine (FP16) against the PyTorch reference with the same settings, on one scene."""
    import torch
    import compare
    import replay
    variants = {"base": {}, "tone0": dict(tone=0), "style6": dict(style=6), "mask0": dict(mask=0, structure=0.5), "skin2": dict(skin=2), "noise0": dict(noise=0),
                "blend0.5": dict(blend=0.5), "gains": dict(full_skip=1.1, main=0.9, skip_fine=1.15, skip_deep=0.85), "i0.5": dict(intensity=0.5)}
    pair = 109500
    with tempfile.TemporaryDirectory(dir=os.environ.get("SWEEP_TMP"), ignore_cleanup_errors=True) as scratch:
        stack = np.array(run_engine(variants, scratch, scenes=[pair]))[:, 0]
    model = compare.reference_model(ROOT / "weights/e2e_distill_0007000.pt", ROOT / "tools/reference/model_compact_te.py", "cuda")
    keep = {k: p.detach().clone() for k, p in model.state_dict().items() if "skip_gain" in k or k in ("main_gain", "lift.weight")}
    before, now, motion = load_scene(pair)
    offsets = torch.from_numpy(replay.motion_pixels(motion, 1 / 3840, 1 / 2160, W, H)).cuda()
    noises = [compare.noise(*model.working_extent(H, W), seed).cuda() for seed in (1, 2)]
    lines = ["| variant | MSE | max codes |", "|---|---|---|"]
    with torch.inference_mode(), replay.GpuLock():
        for (name, change), picture in zip(variants.items(), stack):
            v = settings(change)
            model.controls, model.rgb_divisor = controls(v), 2 / v["intensity"]
            state = model.state_dict()
            for k, p in keep.items():
                f = v["full_skip"] if k == "full_skip_gain" else v["main"] if k == "main_gain" else 1.0 if k == "lift.weight" else v["skip_fine"] if int(k[-1]) < 2 else v["skip_deep"]
                state[k].copy_((p.float() * f).half())
            state["lift.weight"][:, :3] = (keep["lift.weight"][:, :3].float() * v["noise"]).half()
            image = [(torch.from_numpy(p[..., :3].copy()).cuda().float() / 255).half() for p in (before, now)]
            history = model(image[0].permute(2, 0, 1)[None], noise=noises[0])[0].permute(1, 2, 0).half()
            value, valid = replay.torch_warp(history.float(), offsets)
            warped = torch.where(valid[..., None], value.half(), image[1])
            r = model(image[1].permute(2, 0, 1)[None], warped_frame=warped.permute(2, 0, 1)[None], noise=noises[1], history_valid=valid[None, None],
                      blend_multiplier=v["blend"])[0].permute(1, 2, 0)
            d = (r.float() * 255).round().clamp(0, 255).cpu().numpy() - picture
            lines.append(f"| {name} | {float(((d / 255) ** 2).mean()):.1e} | {np.abs(d).max():.0f} |")
    (out / "check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage")
    parser.add_argument("out", type=Path)
    parser.add_argument("--no-sheets", action="store_true", help="measure only")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "check":
        return check(args.out)
    import stages
    start = time.time()
    with tempfile.TemporaryDirectory(dir=os.environ.get("SWEEP_TMP"), ignore_cleanup_errors=True) as scratch:
        getattr(stages, args.stage)(args, scratch)
    print(f"{args.stage}: {time.time() - start:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        job = json.loads(Path(sys.argv[2]).read_text())
        (worker_sequence if job["sequences"] else worker)(job)
    else:
        main()
