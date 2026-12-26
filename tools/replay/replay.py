"""Replay a frame sequence WITH HISTORY through three paths and compare them frame by frame.

    python tools/replay/replay.py <folder>/seq-000000 <out-dir> [options]

Paths (each in its own process: the engine reads its switches when the DLL is loaded):
  torch   PyTorch reference in FP16 (tools/reference/model_compact_te.py, weights/e2e_distill_0007000.pt), with the
          engine's surroundings reproduced here: bilinear read of the motion field, five-tap Catmull-Rom warp of the
          previous FP16 output, validity, noise seed per frame, reset (native/kernels.cuh, native/resample.cuh)
  fp16    native/out/compact_nr.dll with NR_FP16=1, through nr_enqueue and the motion fields of NrFrame
  fp8     the same DLL, default path (FP8 E4M3 on SM89+)
  fp8noqcal  FP8 with NR_QCAL=0 (no calibrated weight rounding of the blocks, NATIVE N11)
  fp8nocal   FP8 with NR_QCAL=0 and no .gcal either (NR_GLOBAL_CALIB pointed at a file that does not exist)
  name@A=1;B=2  any other engine path: the DLL with these environment switches
Sequence format: tools/replay/seqio.py (the in-game capture writes it; make_seq.py generates test ones).

Options (the experiments of INTEGRATION I12):
  --paths torch,fp16,fp8     which paths to run
  --motion as-is|off|zero|flip
                             off: NR_MOTION not set. In the engine that means NO HISTORY AT ALL (every frame a still);
                             zero: history on, vectors zero; flip: sign of the vectors flipped
  --mv-scale F               extra factor on the vectors
  --mv-sampling bilinear|nearest
                             how a motion field smaller than the picture is read. bilinear: as the engine does
                             (motion_uv, kernels.cuh). nearest: as the Vulkan reference does (nr_common.glsl,
                             motionTexel); the field is then expanded per pixel here, for every path
  --reset-every N            NR_RESET on every Nth frame (1: every frame)
  --frames A:B               replay frames A..B-1 only
  --crop x,y,w,h             replay a crop (the motion field is resampled per pixel as the engine would read it)
  --region x,y,w,h           region of the fine-grain measure and of the montages (default: where the last frame's
                             output gained the most grain over the input)
  --save 0,1,5,...           frames saved as PNG (default 0,1,2,5,10,20,last)
  --engine-env A=1,B=2       extra environment switches for the engine paths
  --blend-multiplier F       torch path only: factor on the history blend weight (0: no blend, history still an input)
  --seed-history auto|own|dumped
                             a capture normally starts with history already there (frame 0 has reset false). dumped:
                             the torch path takes frame 0's dumped output (out.rgba, 8-bit: the engine's real history
                             was FP16) as the history of frame 1. The engine has no entry for a history picture, so the
                             engine paths always start from their own frame 0 run as a still: compare from frame 1 on,
                             and expect the engine paths to need a few frames to forget their start. auto: dumped when
                             frame 0 has reset false and an out.rgba
  --seed counter|given       torch path's noise seed. counter: 1, 2, ... as a fresh engine counts, so torch and the
                             engine paths here see the same noise. given: the capture's "given" count, the seed the
                             game's engine used if it was created once (then compare torch with `game`, not with
                             the engine paths; these always count from 1)
  --keep                     keep the raw output stacks (<out>/work/*.npy)
  --intensity F              output intensity, 0 to 2 (MODEL M4): engine paths set NR_INTENSITY and NrFrame.intensity,
                             the torch path runs with rgb_divisor = 2 / F. Default: flag not set (1.0)

  --narrow F.narrow          torch path: the narrow network of that file in FP16 (narrow_ref.py); engine paths: give NR_NARROW

Per frame the report gives, in 8-bit codes unless said: lift = mean(out - in) over RGB; mse = mean squared difference
in units of 1.0; lift per bin of input luma (0-32, 32-64, 64-128, 128-255); grain = mean |Y(x,y) - Y(x+1,y) - Y(x,y+1) + Y(x+1,y+1)| of luma (2x2 mixed difference: zero on any
gradient, large on per-pixel speckle), whole picture and region; flick = mean |out(t) - out(t-1)| (on a static
sequence: what changes although the input does not). Written to <out>/report.md, report.json and PNGs.

Needs NumPy, Pillow, PyTorch with CUDA (torch path). Takes tools/gpu.lock while a path runs.
"""
import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "native"))
import seqio  # noqa: E402
sys.path.insert(0, str(ROOT / "tools"))
from gpu_lock import GpuLock  # noqa: E402  (the lock of tools/gpu.sh, in order of arrival)

NR_RESET, NR_MOTION, NR_INTENSITY = 1, 2, 4


# ---- the sequence as every path sees it (options applied) ---------------------------------------------------------

def motion_pixels(field, sx, sy, width, height, nearest=False):
    """The engine's read of the motion field (motion_uv, kernels.cuh): per-pixel current-to-previous offset in
    output pixels, float32 [height][width][2]. nearest: the Vulkan reference's texel fetch instead."""
    mh, mw = field.shape[:2]
    f32 = np.float32
    if nearest:
        tx = np.minimum(((np.arange(width, dtype=f32) + f32(0.5)) / f32(width) * f32(mw)).astype(np.int32), mw - 1)
        ty = np.minimum(((np.arange(height, dtype=f32) + f32(0.5)) / f32(height) * f32(mh)).astype(np.int32), mh - 1)
        return (field[ty][:, tx] * np.array([sx * width, sy * height], f32)).astype(f32)
    mx = np.clip((np.arange(width, dtype=f32) + f32(0.5)) * f32(mw) / f32(width) - f32(0.5), 0, mw - 1).astype(f32)
    my = np.clip((np.arange(height, dtype=f32) + f32(0.5)) * f32(mh) / f32(height) - f32(0.5), 0, mh - 1).astype(f32)
    x0, y0 = mx.astype(np.int32), my.astype(np.int32)
    x1, y1 = np.minimum(x0 + 1, mw - 1), np.minimum(y0 + 1, mh - 1)
    fx, fy = (mx - x0).astype(f32)[None, :, None], (my - y0).astype(f32)[:, None, None]
    top = field[y0][:, x0] + fx * (field[y0][:, x1] - field[y0][:, x0])
    bottom = field[y1][:, x0] + fx * (field[y1][:, x1] - field[y1][:, x0])
    value = top + fy * (bottom - top)
    return (value * np.array([sx * width, sy * height], f32)).astype(f32)


class Plan:
    """Frames of a sequence with the command-line overrides applied; every path reads its inputs from here."""

    def __init__(self, args):
        self.seq = seqio.Sequence(args.sequence)
        first, last = 0, len(self.seq)
        if args.frames:
            a, b = args.frames.split(":")
            first, last = int(a or 0), min(int(b or last), last)
        self.indices = list(range(first, last))
        self.crop = tuple(int(v) for v in args.crop.split(",")) if args.crop else None
        self.width, self.height = (self.crop[2], self.crop[3]) if self.crop else (self.seq.width, self.seq.height)
        self.args = args

    def __len__(self):
        return len(self.indices)

    def seed_picture(self):
        """Frame 0's dumped output when the torch path is to start from it (--seed-history), else None."""
        mode = self.args.seed_history
        entry = self.seq.frames[self.indices[0]]
        if mode == "own" or entry.get("skipped"):
            return None
        dumped = self.cut(self.seq.picture(self.indices[0], "out"))
        if mode == "auto" and entry.get("reset", True):
            return None
        if dumped is None and mode == "dumped":
            raise SystemExit("--seed-history dumped: frame 0 has no out.rgba")
        return dumped

    def cut(self, picture):
        if picture is None or not self.crop:
            return picture
        x, y, w, h = self.crop
        return np.ascontiguousarray(picture[y:y + h, x:x + w])

    def frame(self, k):
        """(rgba or None when skipped, flags, motion field float32 or None, scale_x, scale_y)."""
        i = self.indices[k]
        entry = self.seq.frames[i]
        if entry.get("skipped"):
            return None, 0, None, 0.0, 0.0
        args = self.args
        rgba = self.cut(self.seq.picture(i, "in"))
        reset = bool(entry.get("reset")) or k == 0 or bool(self.seq.frames[self.indices[k - 1]].get("skipped"))
        if args.reset_every and k % args.reset_every == 0:
            reset = True
        field, sx, sy = None, 0.0, 0.0
        if args.motion != "off":
            field = self.seq.motion(i)
        if field is not None:
            sx, sy = self.seq.scale(i)
            if args.motion == "zero":
                field, sx, sy = np.zeros((1, 1, 2), np.float32), 1.0, 1.0
            else:
                factor = args.mv_scale * (-1.0 if args.motion == "flip" else 1.0)
                sx, sy = sx * factor, sy * factor
                if self.crop or args.mv_sampling == "nearest":
                    x, y, w, h = self.crop or (0, 0, self.seq.width, self.seq.height)
                    pixels = motion_pixels(field, sx, sy, self.seq.width, self.seq.height, args.mv_sampling == "nearest")
                    field, sx, sy = np.ascontiguousarray(pixels[y:y + h, x:x + w]), 1.0 / w, 1.0 / h
        flags = (NR_RESET if reset else 0) | (NR_MOTION if field is not None else 0)
        return rgba, flags, field, sx, sy


BUILTIN = {"fp16": {"NR_FP16": "1"}, "fp8": {}, "fp8noqcal": {"NR_QCAL": "0"},
           "fp8nocal": {"NR_QCAL": "0", "NR_GLOBAL_CALIB": "no-such-file.gcal"}}


def path_env(spec):
    """(name, environment switches) of an engine path given as a built-in name or name@A=1;B=2."""
    name, _, switches = spec.partition("@")
    env = dict(BUILTIN.get(name, {}))
    env.update(dict(item.split("=", 1) for item in switches.split(";") if item))
    return name, env


def stack_path(out, name):
    return out / "work" / f"{name}.npy"


# ---- engine paths --------------------------------------------------------------------------------------------------

def run_engine(args, plan, name):
    import smoke
    nr, cu = smoke.native(args.dll), smoke.cuda()   # cuBLAS is found beside the DLL
    w, h, n = plan.width, plan.height, len(plan)
    device, context, engine = C.c_int(), smoke.P(), smoke.P()
    smoke.check(cu.cuInit(0))
    smoke.check(cu.cuDeviceGet(C.byref(device), 0))
    smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device))
    smoke.check(cu.cuCtxSetCurrent(context))
    stack = np.lib.format.open_memmap(stack_path(args.out, name), "w+", np.uint8, (n, h, w, 3))
    source, target, motion = smoke.U64(), smoke.U64(), smoke.U64()
    motion_bytes = max(w * h, plan.seq.mv_width * plan.seq.mv_height, 1) * 8
    output = np.empty((h, w, 4), np.uint8)
    try:
        if nr.nr_create(str(args.weights.resolve()), 0, w, h, C.byref(engine)):
            raise RuntimeError(nr.nr_error().decode())
        smoke.check(cu.cuMemAlloc_v2(C.byref(source), output.nbytes))
        smoke.check(cu.cuMemAlloc_v2(C.byref(target), output.nbytes))
        smoke.check(cu.cuMemAlloc_v2(C.byref(motion), motion_bytes))
        stream = nr.nr_stream(engine)
        for k in range(n):
            rgba, flags, field, sx, sy = plan.frame(k)
            if rgba is None:
                continue
            smoke.check(cu.cuMemcpyHtoD_v2(source, rgba.ctypes.data, rgba.nbytes))
            frame = smoke.Frame(C.sizeof(smoke.Frame), flags, source.value, target.value, 0, w * 4, w * 4, 0, 0, 0, 0.0, 0.0)
            if args.intensity is not None:
                frame.flags |= NR_INTENSITY
                frame.intensity = args.intensity
            if field is not None:
                field = np.ascontiguousarray(field, np.float32)
                smoke.check(cu.cuMemcpyHtoD_v2(motion, field.ctypes.data, field.nbytes))
                frame.motion_xy, frame.motion_width, frame.motion_height = motion.value, field.shape[1], field.shape[0]
                frame.motion_pitch, frame.motion_scale_x, frame.motion_scale_y = field.shape[1] * 8, sx, sy
            smoke.check(cu.cuCtxSynchronize())  # the copy may still be on its way when the engine's stream starts reading (docs/quality-gate.md)
            if nr.nr_enqueue(engine, C.byref(frame)):
                raise RuntimeError(nr.nr_error().decode())
            smoke.check(cu.cuStreamSynchronize(stream))
            smoke.check(cu.cuMemcpyDtoH_v2(output.ctypes.data, target, output.nbytes))
            stack[k] = output[..., :3]
    finally:
        if engine.value:
            nr.nr_destroy(engine)
        for ptr in (source, target, motion):
            if ptr.value:
                cu.cuMemFree_v2(ptr)
        cu.cuCtxSetCurrent(None)
        cu.cuDevicePrimaryCtxRelease_v2(device)
    stack.flush()


# ---- PyTorch reference path ----------------------------------------------------------------------------------------

def torch_warp(history, offsets):
    """The engine's warp (cubic_history4, resample.cuh): history float32 [H][W][3] (FP16 values), offsets [H][W][2]
    in pixels. Returns (warped float32 [H][W][3], valid bool [H][W])."""
    import torch
    h, w = history.shape[:2]
    xs = torch.arange(w, device=history.device, dtype=torch.float32)[None, :]
    ys = torch.arange(h, device=history.device, dtype=torch.float32)[:, None]
    ox, oy = xs + offsets[..., 0], ys + offsets[..., 1]
    valid = (ox >= -0.5) & (ox <= w - 0.5) & (oy >= -0.5) & (oy <= h - 0.5)

    def axis(position):
        base = position.floor()
        f = position - base
        square, cube = f * f, f * f * f
        w0 = (f + cube) * -0.5 + square
        w1 = 1 + 1.5 * cube - 2.5 * square
        w3 = 0.5 * (cube - square)
        w2 = ((1 - w0) - w1) - w3
        middle = w1 + w2
        return base - 1, base + w2 / middle, base + 2, w0, middle, w3

    def tap(x, y):
        x, y = x.clamp(0, w - 1), y.clamp(0, h - 1)
        x0, y0 = x.long(), y.long()
        x1, y1 = (x0 + 1).clamp_max(w - 1), (y0 + 1).clamp_max(h - 1)
        fx, fy = (x - x0)[..., None], (y - y0)[..., None]
        top = torch.lerp(history[y0, x0], history[y0, x1], fx)
        bottom = torch.lerp(history[y1, x0], history[y1, x1], fx)
        return torch.lerp(top, bottom, fy)

    xl, xc, xh, xw0, xm, xw3 = axis(ox)
    yl, yc, yh, yw0, ym, yw3 = axis(oy)
    a, b, mid, d, e = xw0 * ym, yw0 * xm, xm * ym, yw3 * xm, xw3 * ym
    value = tap(xl, yc) * a[..., None] + tap(xc, yl) * b[..., None] + tap(xc, yc) * mid[..., None] \
        + tap(xc, yh) * d[..., None] + tap(xh, yc) * e[..., None]
    return value / (e + (d + (mid + (a + b))))[..., None], valid


def run_torch(args, plan, name):
    import torch
    import compare
    device = "cuda"
    model = compare.reference_model(args.checkpoint, ROOT / "tools/reference/model_compact_te.py", device)
    if args.narrow:
        import narrow_ref
        model = narrow_ref.narrow(model, args.narrow)
    if args.intensity is not None:
        model.rgb_divisor = 2.0 / args.intensity if args.intensity > 0 else float("inf")
    w, h, n = plan.width, plan.height, len(plan)
    padded = model.working_extent(h, w)
    stack = np.lib.format.open_memmap(stack_path(args.out, name), "w+", np.uint8, (n, h, w, 3))
    history, seed, notes = None, 0, []
    seeded = plan.seed_picture()
    with torch.inference_mode():
        for k in range(n):
            rgba, flags, field, sx, sy = plan.frame(k)
            if rgba is None:
                notes.append({})
                continue
            seed += 1                                                  # the engine: ++seed_ at every enqueue
            given = plan.seq.frames[plan.indices[k]].get("given")
            if given is not None and args.seed == "given":
                seed = int(given)                                      # the capture's count of frames given (one engine since start)
            frame = (torch.from_numpy(rgba[..., :3].copy()).to(device).float() / 255).half()     # half(src / 255.f)
            use_history = bool(flags & NR_MOTION) and history is not None and not flags & NR_RESET
            warped = valid = None
            if use_history:
                offsets = torch.from_numpy(motion_pixels(field, sx, sy, w, h)).to(device)
                value, valid = torch_warp(history.float(), offsets)
                warped = torch.where(valid[..., None], value.half(), frame)    # invalid: the current colour, weight 0
            call = dict(noise=compare.noise(*padded, seed).to(device))
            if use_history:
                call.update(warped_frame=warped.permute(2, 0, 1)[None], history_valid=valid[None, None],
                            blend_multiplier=args.blend_multiplier)
            image = frame.permute(2, 0, 1)[None]
            result = model(image, **call)
            note = {"history": use_history}
            if use_history and args.torch_stats:
                neural, logit = model(image, warped_frame=call["warped_frame"], noise=call["noise"], return_logit=True)
                weight = (logit.sigmoid() * model.blend_scale.float()).clamp(0, 1) * valid[None, None]
                note.update(valid=float(valid.float().mean()), weight=float(weight.mean()),
                            neural_lift=float((neural - image.float()).mean() * 255),
                            history_lift=float((warped.float() - frame.float()).mean() * 255))
            notes.append(note)
            if not bool(result.isfinite().all()):
                raise RuntimeError("reference output contains nonfinite values")
            history = result[0].permute(1, 2, 0).half()                # the engine keeps the blended output as FP16
            if k == 0 and seeded is not None:                          # the game's own frame 0, 8-bit (--seed-history)
                history = (torch.from_numpy(seeded[..., :3].copy()).to(device).float() / 255).half()
            stack[k] = (result[0].permute(1, 2, 0).float() * 255).round().clamp(0, 255).byte().cpu().numpy()
    stack.flush()
    (args.out / "work" / f"{name}.json").write_text(json.dumps(notes))


# ---- report --------------------------------------------------------------------------------------------------------

BINS = ((0, 32), (32, 64), (64, 128), (128, 256))


def luma(rgb):
    return rgb[..., 0] * np.float32(0.299) + rgb[..., 1] * np.float32(0.587) + rgb[..., 2] * np.float32(0.114)


def grain_map(rgb):
    y = luma(rgb.astype(np.float32))
    return np.abs(y[:-1, :-1] - y[:-1, 1:] - y[1:, :-1] + y[1:, 1:])


def pick_region(before, after, size=192):
    """The size x size window (on a grid of size/4) where `after` gained the most grain over `before`."""
    gain = grain_map(after) - grain_map(before)
    h, w = gain.shape
    size = min(size, h, w)
    table = np.pad(gain, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    best, where = -1e9, (0, 0)
    for y in range(0, h - size + 1, max(1, size // 4)):
        for x in range(0, w - size + 1, max(1, size // 4)):
            total = table[y + size, x + size] - table[y, x + size] - table[y + size, x] + table[y, x]
            if total > best:
                best, where = total, (x, y)
    return where[0], where[1], size, size


def label(picture, text):
    from PIL import Image, ImageDraw
    image = Image.fromarray(picture)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, 8 + 6 * len(text), 14), fill=(0, 0, 0))
    draw.text((3, 1), text, fill=(255, 255, 0))
    return np.asarray(image)


def report(args, plan, names):
    from PIL import Image
    out, n = args.out, len(plan)
    stacks = {name: np.load(stack_path(out, name), mmap_mode="r") for name in names}
    ran = [k for k in range(n) if not plan.seq.frames[plan.indices[k]].get("skipped")]
    has_game = plan.seq.picture(plan.indices[ran[0]], "out") is not None
    last = ran[-1]
    main = next((p for p in ("fp8", "fp16", "torch", *stacks) if p in stacks), None)
    first_in = plan.cut(plan.seq.picture(plan.indices[last], "in"))[..., :3]
    if args.region:
        region = tuple(int(v) for v in args.region.split(","))
    else:
        region = pick_region(first_in, stacks[main][last]) if main else (0, 0, min(192, plan.width), min(192, plan.height))
    rx, ry, rw, rh = region
    cut = lambda a: a[ry:ry + rh, rx:rx + rw]
    save = sorted({min(int(v), last) if v != "last" else last for v in args.save.split(",")} & set(ran))
    torch_notes = json.loads((out / "work" / "torch.json").read_text()) if "torch" in stacks and (out / "work" / "torch.json").exists() else None

    def mse(a, b):
        d = (a.astype(np.float32) - b.astype(np.float32)) / 255
        return float((d * d).mean())

    engines = [name for name in names if name not in ("torch", "fp16")]
    PAIRS = [("fp16", "torch")] + [(e, "fp16") for e in engines] + [(e, "game") for e in engines] + [("fp16", "game"), ("torch", "game")]
    if "fp16" not in names:
        PAIRS += [(e, "torch") for e in engines] + [(e, engines[0]) for e in engines[1:]]
    rows, previous = [], {}
    for k in ran:
        i = plan.indices[k]
        picture = plan.cut(plan.seq.picture(i, "in"))[..., :3]
        row = {"k": k, "i": i, "in_grain": float(grain_map(picture).mean()), "in_grain_region": float(grain_map(cut(picture)).mean())}
        if "in" in previous:
            row["in_flick"] = float(np.abs(picture.astype(np.int16) - previous["in"]).mean())
        previous["in"] = picture.astype(np.int16)
        outputs = {name: np.asarray(stack[k]) for name, stack in stacks.items()}
        if has_game:
            game = plan.cut(plan.seq.picture(i, "out"))
            if game is not None:
                outputs["game"] = game[..., :3]
        level = luma(picture.astype(np.float32))
        bins = [(level >= lo) & (level < hi) for lo, hi in BINS]
        row["bin_share"] = [float(b.mean()) for b in bins]
        for name, image in outputs.items():
            delta = image.astype(np.int16) - picture
            row[f"{name}_lift_bins"] = [float(delta[b].mean()) if b.any() else 0.0 for b in bins]
            row[f"{name}_lift"] = float(delta.mean())
            row[f"{name}_lift_region"] = float(cut(delta).mean())
            row[f"{name}_absdiff"] = float(np.abs(delta).mean())
            row[f"{name}_grain"] = float(grain_map(image).mean())
            row[f"{name}_grain_region"] = float(grain_map(cut(image)).mean())
            if name in previous:
                row[f"{name}_flick"] = float(np.abs(image.astype(np.int16) - previous[name]).mean())
                row[f"{name}_flick_region"] = float(np.abs(cut(image).astype(np.int16) - cut(previous[name])).mean())
            previous[name] = image.astype(np.int16)
        for a, b in PAIRS:
            if a in outputs and b in outputs:
                row[f"mse_{a}_{b}"] = mse(outputs[a], outputs[b])
                row[f"mse_{a}_{b}_region"] = mse(cut(outputs[a]), cut(outputs[b]))
                row[f"bias_{a}_{b}"] = float((outputs[a].astype(np.int16) - outputs[b]).mean())
        if torch_notes and torch_notes[k]:
            row.update({f"torch_{key}": value for key, value in torch_notes[k].items()})
        rows.append(row)
        if k in save:
            tiles = [label(np.ascontiguousarray(cut(picture)), f"in f{k}")] + [
                label(np.ascontiguousarray(cut(image)), f"{name} f{k}") for name, image in outputs.items()]
            zoom = max(1, 384 // max(rw, rh))
            strip = np.concatenate(tiles, axis=1)
            Image.fromarray(strip).resize((strip.shape[1] * zoom, strip.shape[0] * zoom), Image.NEAREST).save(out / f"region_f{k:04d}.png")
            for name, image in outputs.items():
                if name != "game":
                    Image.fromarray(image).save(out / f"f{k:04d}_{name}.png")
            if k == save[0] or k == save[-1]:
                Image.fromarray(picture).save(out / f"f{k:04d}_in.png")
                full = np.concatenate([label(np.ascontiguousarray(picture), f"in f{k}")] + [
                    label(np.ascontiguousarray(image), f"{name} f{k}") for name, image in outputs.items()], axis=1)
                Image.fromarray(full).save(out / f"montage_f{k:04d}.jpg", quality=92)
    # The region over time: one strip per path, saved frames left to right.
    if main:
        for name in list(stacks) + ["in"]:
            tiles = []
            for k in save:
                image = plan.cut(plan.seq.picture(plan.indices[k], "in"))[..., :3] if name == "in" else np.asarray(stacks[name][k])
                tiles.append(label(np.ascontiguousarray(cut(image)), f"{name} f{k}"))
            Image.fromarray(np.concatenate(tiles, axis=1)).save(out / f"region_over_time_{name}.png")

    paths = [p for p in (*names, "game") if any(f"{p}_lift" in r for r in rows)]
    columns = [("k", "k", "d")]
    columns += [(f"{p}_lift", f"lift {p}", ".2f") for p in paths]
    columns += [(f"{p}_lift_region", f"lift.r {p}", ".2f") for p in paths]
    columns += [("in_grain", "grain in", ".3f")] + [(f"{p}_grain", f"grain {p}", ".3f") for p in paths]
    columns += [("in_grain_region", "grain.r in", ".3f")] + [(f"{p}_grain_region", f"grain.r {p}", ".3f") for p in paths]
    columns += [(f"{p}_flick", f"flick {p}", ".2f") for p in paths]
    columns += [(f"mse_{a}_{b}", f"mse {a}/{b}", ".2e") for a, b in PAIRS if any(f"mse_{a}_{b}" in r for r in rows)]
    columns += [(f"mse_{a}_{b}_region", f"mse.r {a}/{b}", ".2e") for a, b in PAIRS if any(f"mse_{a}_{b}" in r for r in rows)]
    columns += [(key, key.replace("_", " "), ".3f") for key in ("torch_weight", "torch_valid", "torch_neural_lift", "torch_history_lift") if any(key in r for r in rows)]
    step = -(-len(rows) // args.table_rows)
    shown = [r for n_, r in enumerate(rows) if n_ < 4 or n_ % step == 0 or r["k"] == last]
    lines = [f"# Replay of `{plan.seq.folder}`", "",
             f"- size {plan.width}x{plan.height}, frames {len(rows)} run of {n}, crop {plan.crop}, region (x,y,w,h) {region}",
             f"- options: motion {args.motion}, mv-scale {args.mv_scale}, reset-every {args.reset_every}, engine-env {args.engine_env!r}, blend-multiplier {args.blend_multiplier}, intensity {args.intensity}",
             f"- sequence notes: {plan.seq.meta.get('notes', '')}",
             f"- history at frame 0: torch {'seeded from the dumped out.rgba of frame 0 (8-bit)' if plan.seed_picture() is not None else 'none (still)'}; engine paths: none (still)",
             *[f"- WARNING {w}" for w in plan.seq.check()],
             "- lift, grain, flick in 8-bit codes; `.r` = in the region; mse in units of 1.0 (full picture)", "",
             "| " + " | ".join(title for _, title, _ in columns) + " |", "|" + "---|" * len(columns)]
    for r in shown:
        lines.append("| " + " | ".join(format(r[key], fmt) if key in r else "" for key, _, fmt in columns) + " |")
    lines += ["", "Lift per bin of input luma (share of the pixels in each bin on the last frame: "
              + ", ".join(f"{lo}-{hi - (hi == 256)}: {share:.1%}" for (lo, hi), share in zip(BINS, rows[-1]["bin_share"])) + ")", "",
              "| k | " + " | ".join(f"{p} {lo}-{hi - (hi == 256)}" for p in paths for lo, hi in BINS) + " |",
              "|---|" + "---|" * (len(paths) * len(BINS))]
    for r in shown:
        lines.append(f"| {r['k']} | " + " | ".join(f"{v:.2f}" for p in paths for v in r.get(f"{p}_lift_bins", [float('nan')] * 4)) + " |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "report.json").write_text(json.dumps({"sequence": str(plan.seq.folder), "width": plan.width, "height": plan.height,
                                                 "region": region, "options": {k: str(v) for k, v in vars(args).items()}, "rows": rows}, indent=1))
    print("\n".join(lines))


# ---- driver --------------------------------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--paths", default="torch,fp16,fp8")
    parser.add_argument("--motion", choices=("as-is", "off", "zero", "flip"), default="as-is")
    parser.add_argument("--mv-scale", type=float, default=1.0)
    parser.add_argument("--mv-sampling", choices=("bilinear", "nearest"), default="bilinear")
    parser.add_argument("--reset-every", type=int, default=0)
    parser.add_argument("--frames")
    parser.add_argument("--crop")
    parser.add_argument("--region")
    parser.add_argument("--save", default="0,1,2,5,10,20,last")
    parser.add_argument("--engine-env", default="")
    parser.add_argument("--blend-multiplier", type=float, default=1.0)
    parser.add_argument("--no-torch-stats", dest="torch_stats", action="store_false",
                        help="skip the second forward that reports the blend weight (halves the torch path's time)")
    parser.add_argument("--table-rows", type=int, default=40)
    parser.add_argument("--seed-history", choices=("auto", "own", "dumped"), default="auto")
    parser.add_argument("--seed", choices=("counter", "given"), default="counter")
    parser.add_argument("--keep", action="store_true")
    parser.add_argument("--intensity", type=float)
    parser.add_argument("--narrow", type=Path, help="torch path: the narrow network of this .narrow file, FP16 (narrow_ref.py); name the file for the engine paths with NR_NARROW")
    parser.add_argument("--report-only", action="store_true", help="recompute the report from kept stacks")
    parser.add_argument("--dll", type=Path, default=ROOT / "native/out/compact_nr.dll")
    parser.add_argument("--weights", type=Path, default=ROOT / "native/out/model_dwconv.fp16")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/e2e_distill_0007000.pt")
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    plan = Plan(args)
    if args.worker:
        (run_torch if args.worker == "torch" else run_engine)(args, plan, args.worker)
        return
    for warning in plan.seq.check():
        print(f"WARNING {warning}", file=sys.stderr, flush=True)
    specs = [p for p in args.paths.split(",") if p]
    names = [path_env(p)[0] for p in specs]
    (args.out / "work").mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        for spec in specs:
            name, switches = path_env(spec)
            env = dict(os.environ, NR_ALLOW_NEWER_SM="1")
            for variable in ("NR_FP16", "NR_QCAL", "NR_GLOBAL_CALIB"):
                env.pop(variable, None)
            if name != "torch":
                env.update(switches)
                env.update(dict(item.split("=", 1) for item in args.engine_env.split(",") if item))
            start = time.time()
            with GpuLock("check", need=5000 if name == "torch" else 2600):
                subprocess.run([sys.executable, __file__, *sys.argv[1:], "--worker", name], check=True, env=env)
            print(f"[{name}] {len(plan)} frames in {time.time() - start:.1f} s", file=sys.stderr, flush=True)
    report(args, plan, names)
    if not args.keep and not args.report_only:
        for name in names:
            try:
                stack_path(args.out, name).unlink(missing_ok=True)
            except OSError:
                pass


if __name__ == "__main__":
    main()
