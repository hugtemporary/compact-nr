"""How much every feed-forward and every attention (or depthwise convolution) of the 30 blocks changes from frame to frame,
and what caching a level does to the picture. PyTorch FP16, with history, on a sequence (seqio.py). Beside reuse.py,
which studies the bottleneck's 8 blocks alone.

    sh tools/gpu.sh --check --need 5000 python tools/replay/layers.py measure <sequence folder> --json out.json [--limit N]
    sh tools/gpu.sh --check --need 5000 python tools/replay/layers.py cache   <sequence folder> --arms encoder.4,decoder.4w,...

measure  per half-block, y the raw result of ffn() or attn(), x_out = y + x * gain the state behind it:
         rel   |y(t) - y(t-1)| / |y(t)|, at the same place
         warp  the same with y(t-1) moved along the motion vectors (their mean over the level's cell)
         share |y(t) - y(t-1)| / |x_out(t)|: what of the residual stream it changes
         age   |y(t) - y(t-n)| / |y(t)| for n = 1, 2, 3, 5, 8, 15, 30, on 1024 fixed cells
         Norms over all cells and channels; means over the frames. "rows" in the JSON: rel per frame.
cache    an arm names a level (first, encoder.0 to encoder.4, bottleneck, decoder.4 to decoder.0, last) or one block (decoder.1.0):
         its results are computed on even frames and reused on odd ones, with a trailing w moved along the vectors. Printed: MSE of
         the odd frames against the full network (units of 1.0, 8-bit pictures), the worst, and the even frames' (through the history)."""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/replay"), str(ROOT / "native")]
import compare  # noqa: E402
import replay  # noqa: E402
import seqio  # noqa: E402
import torch  # noqa: E402
from torch.nn import functional as F  # noqa: E402

LAGS = (1, 2, 3, 5, 8, 15, 30)


class Shared:
    """What all wrapped halves see of the frame: the arm that runs, the vectors, the measurements."""
    arm, frame, offsets, extent, rows, measuring = None, 0, None, None, {}, False
    grids = {}

    @classmethod
    def grid(cls, cell):
        """grid_sample's grid of a level whose cells are `cell` pixels wide, at last frame's place of each cell."""
        if cell not in cls.grids:
            h, w = cls.offsets.shape[:2]
            m = F.pad(cls.offsets.permute(2, 0, 1)[None], (0, cls.extent[1] - w, 0, cls.extent[0] - h), mode="replicate")
            m = (F.avg_pool2d(m, cell) if cell > 1 else m)[0]
            rows, cols = m.shape[1:]
            ys, xs = torch.meshgrid(torch.arange(rows, device=m.device) + 0.5, torch.arange(cols, device=m.device) + 0.5, indexing="ij")
            cls.grids[cell] = torch.stack(((xs + m[0] / cell) / cols * 2 - 1, (ys + m[1] / cell) / rows * 2 - 1), -1)[None]
        return cls.grids[cell]

    @classmethod
    def moved(cls, y):
        grid = cls.grid(cls.extent[1] // y.shape[2])
        return F.grid_sample(y.movedim(-1, 1).float(), grid, padding_mode="border", align_corners=False).movedim(1, -1).half()


class Half(torch.nn.Module):
    def __init__(self, inner, block, part, gain):
        super().__init__()
        self.inner, self.block, self.name, self.gain = inner, block, f"{block}.{part}", gain
        self.cache, self.last, self.ring, self.at = {}, None, [], None

    def forward(self, x, first):
        s = Shared
        if s.arm is not None and (self.block + ".").startswith(s.arm.rstrip("w") + "."):
            if s.frame % 2 == 0:
                self.cache[s.arm] = y = self.inner(x, first)
                return y
            y = self.cache[s.arm]
            return s.moved(y) if s.arm.endswith("w") else y
        y = self.inner(x, first)
        if s.measuring:
            size = lambda t: float(t.float().square().sum().sqrt())           # noqa: E731
            flat = y.flatten(0, 2)
            if self.at is None:
                self.at = torch.randperm(len(flat), device=y.device, generator=torch.Generator(y.device).manual_seed(1))[:1024]
            now, whole = flat[self.at].clone(), size(y)
            row = dict(size=whole / size(y + x * self.gain))
            if self.last is not None:
                change = size(y - self.last)
                row.update(rel=change / whole, share=change / size(y + x * self.gain), warp=size(y - s.moved(self.last)) / whole,
                           age={n: size(now - self.ring[-n]) / size(now) for n in LAGS if n <= len(self.ring)})
            s.rows.setdefault(self.name, []).append(row)
            self.last, self.ring = y.clone(), [*self.ring, now][-max(LAGS):]
        return y


def wrap(model):
    names = ["first", *(f"encoder.{l}.{i}" for l in range(5) for i in range(2)), *(f"bottleneck.{i}" for i in range(8)),
             *(f"decoder.{l}.{i}" for l in reversed(range(5)) for i in range(2)), "last"]
    for name in names:
        block = model.get_submodule(name)
        block.ffn, block.attn = Half(block.ffn, name, "ffn", block.ffn_gain), Half(block.attn, name, "attn", block.attn_gain)
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("measure", "cache"))
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--arms", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/e2e_distill_0007000.pt")
    args = parser.parse_args()
    seq = seqio.Sequence(args.sequence)
    frames = min(len(seq), args.limit or len(seq))
    model = compare.reference_model(args.checkpoint, ROOT / "tools/reference/model_compact_te.py", "cuda")
    names = wrap(model)
    arms = [None, *(a for a in args.arms.split(",") if a)] if args.what == "cache" else [None]
    for a in arms[1:]:
        if not any((n + ".").startswith(a.rstrip("w") + ".") for n in names):
            parser.error(f"no block or level {a}")
    Shared.measuring = args.what == "measure"
    Shared.extent = model.working_extent(seq.height, seq.width)
    history, errors = {}, {a: [] for a in arms[1:]}

    def prepare(k):
        return (seq.picture(k)[..., :3].copy(), replay.motion_pixels(seq.motion(k), *seq.scale(k), seq.width, seq.height) if k else None,
                compare.noise(*Shared.extent, k + 1))
    with torch.inference_mode(), ThreadPoolExecutor(3) as pool:
        ahead = [pool.submit(prepare, k) for k in range(min(4, frames))]
        for k in range(frames):
            rgb, offsets, noise = ahead.pop(0).result()
            if k + 4 < frames:
                ahead.append(pool.submit(prepare, k + 4))
            frame, noise = (torch.from_numpy(rgb).cuda().float() / 255).half(), noise.cuda()
            Shared.frame, Shared.grids = k, {}
            if k:
                Shared.offsets = offsets = torch.from_numpy(offsets).cuda()
            for a in arms:
                Shared.arm, call = a, dict(noise=noise)
                if k:
                    value, valid = replay.torch_warp(history[a].float(), offsets)
                    call.update(warped_frame=torch.where(valid[..., None], value.half(), frame).permute(2, 0, 1)[None], history_valid=valid[None, None])
                result = model(frame.permute(2, 0, 1)[None], **call)[0].permute(1, 2, 0)
                history[a] = result.half()
                picture = (result.float() * 255).round().clamp(0, 255)
                if a is None:
                    base = picture
                else:
                    errors[a].append(float(((picture - base) / 255).square().mean()))
    print(f"{args.sequence.parent.name}/{args.sequence.name}: {frames} frames, peak {torch.cuda.max_memory_allocated() >> 20} MB")
    if args.what == "measure":
        mean = lambda rows, key: float(np.mean([r[key] for r in rows if key in r]))  # noqa: E731
        table = {}
        print("| half-block | size of y / state | rel | warp | share | age " + ", ".join(map(str, LAGS)) + " |")
        for name, rows in Shared.rows.items():
            rows = rows[2:]                                   # the first two frames settle the history
            table[name] = dict(size=mean(rows, "size"), rel=mean(rows, "rel"), warp=mean(rows, "warp"), share=mean(rows, "share"),
                               age=[float(np.mean([r["age"][n] for r in rows if n in r["age"]])) for n in LAGS if any(n in r["age"] for r in rows)],
                               rows=[r["rel"] for r in rows])
            t = table[name]
            print(f"| {name} | {t['size']:.3f} | {t['rel']:.3f} | {t['warp']:.3f} | {t['share']:.3f} | " + ", ".join(f"{v:.2f}" for v in t["age"]) + " |")
        out = dict(sequence=str(args.sequence), frames=frames, halves=table)
    else:
        print("| cached every second frame | mse of the reused frames | worst | mse of the computed ones |")
        for a, e in errors.items():
            print(f"| {a} | {np.mean(e[3::2]):.2e} | {max(e[3::2]):.2e} | {np.mean(e[4::2]):.2e} |")
        out = dict(sequence=str(args.sequence), frames=frames, errors=errors)
    if args.json:
        args.json.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
