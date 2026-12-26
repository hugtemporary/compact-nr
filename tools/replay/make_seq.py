"""Generate a test sequence in the in-game capture format (seqio.py) from one still picture.

    python tools/replay/make_seq.py static <image> <folder> [--frames 60] [--crop x,y,w,h]
    python tools/replay/make_seq.py pan    <image> <folder> [--frames 30] --dx 2 [--dy 0] [--size w,h] [--ss 2]
                                           [--crop x,y,w,h]
    python tools/replay/make_seq.py blocks <image> <folder> [--frames 40] [--block 6] [--amp 24] [--crop x,y,w,h]
    python tools/replay/make_seq.py pair   <pair folder> <folder> [--size 1920,1080] [--unit pixels|uv] [--mv-div 4]

static  the same frame every time, zero motion vectors (history on from the second frame).
pan     the picture slides by (dx, dy) output pixels a frame (camera pan) with exact matching motion vectors:
        current-to-previous offset = (-dx, -dy) pixels. --ss N renders at N times the size and box-filters down, so
        steps of 1/N pixel are exact (the source must be N times larger than the frame plus the travel).
blocks  the same frame with a pattern of coarse blocks (--block pixels wide, uniform in +-amp codes, all three
        channels alike) that is new every frame, zero motion vectors: a stand-in for reflections that the title
        renders as blocks changing every frame while the vectors say "nothing moved" (INTEGRATION I12).
pair    prev.jpg / curr.jpg / motion.npy of a calibration pair as a two-frame sequence. The motion convention of
        these files is not known (DECISIONS O8): --unit says how the values are read; try replay's --motion flip.
--crop is applied to the source picture first (x,y,w,h in source pixels), e.g. 0,60,960,1080 for the title's half
of the user's 1920x1200 split screenshots.

Wrong motion (zero, flipped, scaled), motion off and reset-every-frame are options of replay.py, not of this tool.
The sequence is written to <folder>/seq-000000/. Motion fields are written at 7/12 of the frame size (as the game:
1120x624 for 1920x1080) unless --mv-size is given, in mv texels, motion_scale = 1 / mv size.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seqio  # noqa: E402


def pair_of(text):
    return tuple(int(v) for v in text.split(","))


def source(args):
    picture = Image.open(args.image).convert("RGB")
    if args.crop:
        x, y, w, h = pair_of(args.crop)
        picture = picture.crop((x, y, x + w, y + h))
    return np.asarray(picture)


def mv_size(args, w, h):
    if args.mv_size:
        return pair_of(args.mv_size)
    return max(1, round(w * 7 / 12)), max(1, round(h * 7 / 12))


def uniform_motion(mw, mh, dx_frame_px, dy_frame_px, w, h):
    """A constant field, in mv texels, whose UV offset is (dx/w, dy/h) with scale (1/mw, 1/mh)."""
    field = np.empty((mh, mw, 2), np.float32)
    field[..., 0] = dx_frame_px * mw / w
    field[..., 1] = dy_frame_px * mh / h
    return field


def static(args):
    rgb = source(args)
    h, w = rgb.shape[:2]
    mw, mh = mv_size(args, w, h)
    out = seqio.Writer(args.folder, w, h, mw, mh, notes=f"static: {args.image.name} crop {args.crop}, zero motion")
    zero = np.zeros((mh, mw, 2), np.float32)
    for i in range(args.frames):
        out.add(rgb, zero, (1 / mw, 1 / mh), reset=i == 0)
    return out.close()


def blocks(args):
    rgb = source(args).astype(np.int16)
    h, w = rgb.shape[:2]
    mw, mh = mv_size(args, w, h)
    out = seqio.Writer(args.folder, w, h, mw, mh,
                       notes=f"blocks: {args.image.name} crop {args.crop}, {args.block} px blocks of +-{args.amp} codes, new every frame, zero motion")
    zero = np.zeros((mh, mw, 2), np.float32)
    random = np.random.default_rng(1)
    b = args.block
    for i in range(args.frames):
        coarse = random.integers(-args.amp, args.amp + 1, (-(-h // b), -(-w // b)), dtype=np.int16)
        pattern = np.repeat(np.repeat(coarse, b, axis=0), b, axis=1)[:h, :w, None]
        out.add(np.clip(rgb + pattern, 0, 255).astype(np.uint8), zero, (1 / mw, 1 / mh), reset=i == 0)
    return out.close()


def pan(args):
    rgb = source(args).astype(np.float32)
    n = args.ss
    sh, sw = rgb.shape[:2]
    step_x, step_y = args.dx * n, args.dy * n
    if abs(step_x - round(step_x)) > 1e-6 or abs(step_y - round(step_y)) > 1e-6:
        raise SystemExit(f"dx and dy must be multiples of 1/{n} (use --ss)")
    step_x, step_y = round(step_x), round(step_y)
    travel_x, travel_y = abs(step_x) * (args.frames - 1), abs(step_y) * (args.frames - 1)
    if args.size:
        w, h = pair_of(args.size)
    else:
        w, h = (sw - travel_x) // n // 2 * 2, (sh - travel_y) // n // 2 * 2
    if w * n + travel_x > sw or h * n + travel_y > sh or w < 2 or h < 2:
        raise SystemExit(f"source {sw}x{sh} is too small for {w}x{h} at x{n} plus a travel of {travel_x},{travel_y}")
    mw, mh = mv_size(args, w, h)
    out = seqio.Writer(args.folder, w, h, mw, mh, mv_format="rg32f",
                       notes=f"pan: {args.image.name} crop {args.crop}, {args.dx},{args.dy} px a frame, ss {n}")
    # The picture moves by +dx on screen: the window on the source moves by -dx.
    x0 = travel_x if step_x > 0 else 0
    y0 = travel_y if step_y > 0 else 0
    field = uniform_motion(mw, mh, -args.dx, -args.dy, w, h)
    for i in range(args.frames):
        x, y = x0 - i * step_x, y0 - i * step_y
        window = rgb[y:y + h * n, x:x + w * n]
        frame = window.reshape(h, n, w, n, 3).mean(axis=(1, 3))
        out.add(np.clip(np.rint(frame), 0, 255).astype(np.uint8), field, (1 / mw, 1 / mh), reset=i == 0)
    return out.close()


def pair(args):
    w, h = pair_of(args.size)
    prev = Image.open(args.image / "prev.jpg").convert("RGB").resize((w, h), Image.LANCZOS)
    curr = Image.open(args.image / "curr.jpg").convert("RGB").resize((w, h), Image.LANCZOS)
    motion = np.load(args.image / "motion.npy").astype(np.float32)
    mh, mw = motion.shape[:2]
    # The field is box-filtered down by --mv-div (4: 960x540 for a 4K file, about the game's ratio to a 1080p picture).
    d = args.mv_div
    motion = motion[:mh // d * d, :mw // d * d].reshape(mh // d, d, mw // d, d, 2).mean(axis=(1, 3))
    scale = (1 / mw, 1 / mh) if args.unit == "pixels" else (1.0, 1.0)
    out = seqio.Writer(args.folder, w, h, mw // d, mh // d, notes=f"pair: {args.image.name}, motion unit {args.unit}, field 1/{d}")
    out.add(np.asarray(prev), None, reset=True)
    out.add(np.asarray(curr), motion, scale)
    return out.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=("static", "pan", "blocks", "pair"))
    parser.add_argument("image", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--crop")
    parser.add_argument("--size")
    parser.add_argument("--mv-size")
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--ss", type=int, default=1)
    parser.add_argument("--mv-div", type=int, default=4)
    parser.add_argument("--block", type=int, default=6)
    parser.add_argument("--amp", type=int, default=24)
    parser.add_argument("--unit", choices=("pixels", "uv"), default="pixels")
    args = parser.parse_args()
    if args.kind == "pair" and not args.size:
        args.size = "1920,1080"
    print({"static": static, "pan": pan, "blocks": blocks, "pair": pair}[args.kind](args))


if __name__ == "__main__":
    main()
