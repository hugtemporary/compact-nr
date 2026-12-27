"""Reuse of the bottleneck's work from the frame before, judged in PyTorch FP16 on frame sequences with history.

    sh tools/gpu.sh --check --need 5000 python tools/replay/reuse.py <case> --arms A,B,D --json out.json [options]

A block of the bottleneck is x = ffn(x) + x * ffn_gain; x = attn(x) + x * attn_gain. What is cached is the raw result of a
ffn() or an attn(), never x: a reused half-block is x = cached + x * gain, so x itself always carries the frame's own
encoder. A run of reused half-blocks folds into one x = D + x * G. A cache entry is refreshed whenever it is computed. After
a reset (and on the first frame) everything is computed. Every arm keeps its own history, as the product would; all arms
and the baseline get the same noise.

Cases: seq-004102, seq-003135 (native/out/seq); <seq>@N: every Nth frame, vectors composed over the skipped ones;
cut: 16 frames of one sequence, then 16 of the other without a reset flag; cutreset: with it; static: one frame repeated, zero
vectors; pairs:<folder>: prev, prev again, curr (the one that counts) of the pair_* there (150; --limit N: about N of them), halved
to 1080p, each starting with a reset; cuts:<folder>: curr of the same pairs in a row and no reset flag: every frame another
scene.
Arms: see ARMS. "none" (nothing reused) must equal the baseline bit for bit. "noise" is the full network with another noise
draw: what the picture owes to chance. "skip" replaces every ffn() and attn() of the bottleneck by zero.
S<blocks>@N, as S2-5-7f@4: the blocks named (f or a: that half alone) are cached and each computed again every N frames, in turn, so
that the work of a frame stays even; T<blocks>@N: all of them on the same frame;
two schedules are joined by a +.
X<d>, as X0.4: everything is reused until the bottleneck's input has moved by more than d of its size since the last full frame, then everything
is computed. <arm>!<d>: that arm, and three full frames when the input has moved by more than d since the frame before (a cut). Column "work":
the part of the half-blocks that was computed.
A case may also be the folder of any sequence (seqio.py). The other blocks run every frame.
--blocks: what each half-block of the full network adds to the bottleneck's output and how much of it changes over 1, 2, 4 and 8
frames: sizes of the raw result times the gains behind it, over the size of the output (RMS over all tokens and channels).
--stack NAME=FILE.npy adds the uint8 stack of another path (replay.py --keep) as an arm.
--check FILE.npy compares the baseline with replay.py's own torch stack.

Numbers, on the 8-bit pictures: mse in units of 1.0; tile = worst 64x64 tile's mse; shift = mean signed error, codes;
flick = mean |error(t) - error(t-1)|, codes; ev/odd = mse of even over odd frames; nyq = RMS over 16x16 tiles of the part of the
tile's mean error that changes sign every frame (30 Hz at 60), codes, its worst tile, and its power over the mean power of the
other periods below 4 frames (1 = no alternation of its own)."""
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

# name: (is this half-block computed on frame n after a reset?, warp the cache by the vectors?)   i: block, p: "f" or "a"
ARMS = {
    "none": (lambda n, i, p: True, False),
    "A": (lambda n, i, p: (i < 4) == (n % 2 == 0), False),            # halves in turn
    "Aw": (lambda n, i, p: (i < 4) == (n % 2 == 0), True),
    "B": (lambda n, i, p: n % 2 == 0, False),                         # everything every second frame
    "C": (lambda n, i, p: n % 2 == 0, True),                          # the same, warped
    "D": (lambda n, i, p: i % 2 == n % 2, False),                     # odd and even blocks in turn
    "Dw": (lambda n, i, p: i % 2 == n % 2, True),
    "E": (lambda n, i, p: i % 4 != n % 4, False),                     # 2 of 8 reused, period 4
    "F": (lambda n, i, p: p == "f" or i % 2 == n % 2, False),         # attention only, odd and even blocks in turn
    "G": (lambda n, i, p: i % 8 != n % 8, False),                     # 1 of 8 reused, period 8
    "H": (lambda n, i, p: i // 2 == n % 4, False),                    # 6 of 8 reused, quarters in turn
    "B4": (lambda n, i, p: n % 4 == 0, False),                        # everything every fourth frame
    "Ao": (lambda n, i, p: (i < 4) == (n % 2 == 1), False),           # A and B in the other phase (pairs count one frame only)
    "Bo": (lambda n, i, p: n % 2 == 1, False),
    "P": (lambda n, i, p: False, False),                              # "pipeline": blocks 0-3 of an even frame's own chain now,
    "Pw": (lambda n, i, p: False, True),                              # 4-7 of it on the next frame; the pictures use it at age 1 and 2
}


def arm(name):
    """ARMS, or a schedule S<blocks>@N or T<blocks>@N."""
    name = name.partition("!")[0]
    if name[0] == "X" and name not in ARMS:
        return lambda n, i, p: False, False                                # Bottleneck decides
    if name in ARMS or name[0] not in "ST" or "@" not in name:
        return ARMS[name]
    turn = {}
    for piece in name.split("+"):
        listed, _, every = piece[1:].partition("@")
        items, every = listed.split("-"), int(every)
        for j, item in enumerate(items):
            for part in item[1:] or "fa":
                turn[int(item[0]), part] = (every, j * every // len(items) if piece[0] == "S" else 0)
    return lambda n, i, p: (i, p) not in turn or n % turn[i, p][0] == turn[i, p][1], False


class Bottleneck(torch.nn.Module):
    """Takes the place of the 8 blocks. state is None for the plain network."""

    def __init__(self, blocks):
        super().__init__()
        self.blocks, self.state = blocks, None
        self.kept, self.stats = None, []                 # --blocks: the raw results of the last 8 frames of the plain network

    def measure(self, parts, before, after):
        size = lambda t: float(t.float().square().mean().sqrt())            # noqa: E731
        gain, row, out = torch.ones_like(before[0, 0, 0]).float(), {}, size(after)
        for i in reversed(range(len(self.blocks))):
            for part in "af":
                now = parts[i, part].float() * gain
                row[f"{i}{part}"] = dict(size=size(now) / out, change={lag: size(now - self.kept[-lag][0][i, part].float() * gain) / out
                                                                       for lag in (1, 2, 4, 8) if lag <= len(self.kept)})
                gain = gain * (self.blocks[i].attn_gain if part == "a" else self.blocks[i].ffn_gain).float()
        row["in"] = dict(size=size(before.float() * gain) / out, change={lag: size((before - self.kept[-lag][1]).float() * gain) / out for lag in (1, 2, 4, 8) if lag <= len(self.kept)})
        self.stats.append(row)
        self.kept = [*self.kept, (parts, before)][-8:]

    def forward(self, x, first, checkpoint):
        s, before, parts = self.state, x, {}
        if s is not None and s["n"] == 0:
            s["next"] = {}
        if s is not None and s.get("pipe") and s["n"] > 0:
            odd = s["n"] % 2
            y = s["chain"] if odd and s["n"] > 1 else x
            for i in range(4 * odd, 4 * odd + 4) if s["n"] > 1 else ():
                block = self.blocks[i]
                s["next"][i, "f"] = f = block.ffn(y, first)
                y = f + y * block.ffn_gain
                s["next"][i, "a"] = f = block.attn(y, first)
                y = f + y * block.attn_gain
            s["chain"] = y
            if odd:
                s["cache"].update(s["next"])
                s["next"] = {}
        full = False
        if s is not None and (s.get("drift") or s.get("jump")) and s["n"] >= 0:
            far = lambda old: float((x - old).float().norm() / x.float().norm())      # noqa: E731
            if s["n"] and s["jump"] and far(s["before"]) > s["jump"]:
                s["hold"] = 3                                               # and two more: the history settles
            full = s["n"] < s["settle"] or s.get("hold", 0) > 0 or bool(s["drift"] and far(s["at_full"]) > s["drift"])
            s["hold"] = s.get("hold", 0) - 1
            s["before"] = x
            if full:
                s["at_full"] = x
        for i, block in enumerate(self.blocks):
            for part, run, gain in (("f", block.ffn, block.ffn_gain), ("a", block.attn, block.attn_gain)):
                if s is None or (s["n"] >= 0 and (full or s["n"] < s["settle"] or s["fresh"](s["n"], i, part))):
                    y = run(x, first)
                    if s is not None:
                        s["work"] = s.get("work", 0) + 1
                        s["cache"][i, part] = y
                    elif self.kept is not None:
                        parts[i, part] = y
                elif s["n"] < 0:
                    y = torch.zeros_like(x)
                else:
                    y = s["cache"][i, part]
                    if s["grid"] is not None:
                        y = F.grid_sample(y.movedim(-1, 1).float(), s["grid"], mode="bilinear", padding_mode="border",
                                          align_corners=False).movedim(1, -1).half()
                        s["cache"][i, part] = y
                x = y + x * gain
        if parts:
            self.measure(parts, before, x)
        return x


def token_grid(offsets, height, width):
    """grid_sample's grid over the padded picture's 64x64 tokens; offsets [h][w][2], current to previous, in pixels."""
    h, w = offsets.shape[:2]
    m = F.avg_pool2d(F.pad(offsets.permute(2, 0, 1)[None], (0, width - w, 0, height - h), mode="replicate"), 64)[0]
    rows, cols = m.shape[1:]
    ys, xs = torch.meshgrid(torch.arange(rows, device=m.device) + 0.5, torch.arange(cols, device=m.device) + 0.5, indexing="ij")
    return torch.stack(((xs + m[0] / 64) / cols * 2 - 1, (ys + m[1] / 64) / rows * 2 - 1), -1)[None]


def load_case(name, limit):
    """List of thunks, each giving (rgb uint8, offsets float32 [h][w][2] in pixels or None, reset)."""
    folder = ROOT / "native/out/seq"
    if name.startswith(("pairs:", "cuts:")):
        from PIL import Image
        jobs = []

        def jpg(path, d=None):                               # 4K pictures and vectors in their pixels: halved
            rgb = np.asarray(Image.open(path).convert("RGB").reduce(2))
            if d is None:
                return rgb, None, True
            h, w = rgb.shape[:2]
            return rgb, np.load(d)[:2 * h, :2 * w].astype(np.float32).reshape(h, 2, w, 2, 2).mean((1, 3)) / 2, False
        for p in sorted(Path(name.partition(":")[2]).glob("pair_*"))[2::150 // (limit or 150)]:
            jobs += [lambda p=p: jpg(p / "prev.jpg"), lambda p=p: (jpg(p / "prev.jpg")[0], np.zeros((1080, 1920, 2), np.float32), False), lambda p=p: jpg(p / "curr.jpg", p / "motion.npy")]
        return jobs if name[0] == "p" else jobs[:1] + jobs[2::3]
    if name.startswith("static"):
        seq = seqio.Sequence(folder / "seq-004102")
        rgb = seq.picture(30)[..., :3]
        return [lambda k=k: (rgb, np.zeros((*rgb.shape[:2], 2), np.float32), k == 0) for k in range(limit or 32)]

    def one(seq, i, step, reset):
        w, h = seq.width, seq.height
        total = replay.motion_pixels(seq.motion(i), *seq.scale(i), w, h)
        if reset:
            return seq.picture(i)[..., :3], total, True
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        for back in range(1, step):                      # t -> t-1 -> ...: the older field is read where the newer one points
            older = torch.from_numpy(replay.motion_pixels(seq.motion(i - back), *seq.scale(i - back), w, h)).permute(2, 0, 1)[None]
            grid = torch.from_numpy(np.stack(((xs + total[..., 0] + 0.5) / w * 2 - 1, (ys + total[..., 1] + 0.5) / h * 2 - 1), -1))[None]
            total = total + F.grid_sample(older, grid, padding_mode="border", align_corners=False)[0].permute(1, 2, 0).numpy()
        return seq.picture(i)[..., :3], total, False
    if name.startswith("cut"):
        a, b = (seqio.Sequence(folder / s) for s in ("seq-003135", "seq-004102"))
        return [lambda i=i: one(a, i, 1, i == 0) for i in range(16)] + \
               [lambda i=i: one(b, i, 1, i == 0 and name == "cutreset") for i in range(16)]
    base, _, step = name.partition("@")
    seq, step = seqio.Sequence(folder / base), int(step or 1)
    return [lambda i=i: one(seq, i, step, i == 0) for i in range(0, len(seq), step)][:limit or None]


class Score:
    def __init__(self):
        self.rows, self.tiles, self.last, self.worst = [], [], None, (-1,)

    def add(self, k, reset, picture, base, rgb):
        e = picture.float() - base.float()                                  # [h][w][3], codes
        sq = (e / 255).square().mean(-1)[None, None]
        tile = F.avg_pool2d(sq, 64, ceil_mode=True)[0, 0]
        top, at = float(tile.max()), int(tile.argmax())
        self.rows.append(dict(k=k, mse=float(sq.mean()), tile=top, shift=float(e.mean()), max=float(e.abs().max()), reset=reset,
                              flick=float((e - self.last).abs().mean()) if self.last is not None and not reset else None))
        self.last = e
        self.tiles.append(F.avg_pool2d(e.mean(-1)[None, None], 16)[0, 0].cpu().numpy())
        if top > self.worst[0]:
            h, w = e.shape[:2]
            y, x = (min(max(v * 64 - 96, 0), m - 256) for v, m in ((at // tile.shape[1], h), (at % tile.shape[1], w)))
            cut = lambda t: t[y:y + 256, x:x + 256].float()                 # noqa: E731
            strip = torch.cat((cut(rgb), cut(base), cut(picture), (128 + 8 * cut(e)).clamp(0, 255)), 1)
            self.worst = (top, k, x, y, strip.byte().cpu().numpy())

    def summary(self, skip, triples=False):
        rows = [r for r in self.rows if r["k"] >= skip and not r["reset"] and (not triples or r["k"] % 3 == 2)]
        mse = np.array([r["mse"] for r in rows])
        odd = np.array([r["k"] % 2 for r in rows], bool)
        flick = [r["flick"] for r in rows if r["flick"] is not None]
        worst = max(rows, key=lambda r: r["mse"])
        out = dict(mse=float(mse.mean()), worst=worst["mse"], worst_k=worst["k"], tile=max(r["tile"] for r in rows), max=max(r["max"] for r in rows),
                   shift=float(np.mean([r["shift"] for r in rows])), flick=float(np.mean(flick)) if flick else 0.0,
                   ev_odd=float(mse[~odd].mean() / max(mse[odd].mean(), 1e-12)) if odd.any() and (~odd).any() else 1.0)
        t = np.stack(self.tiles[skip:])
        n = len(t) // 4 * 4
        if n >= 12 and not any(r["reset"] for r in self.rows[skip:]):
            power = np.abs(np.fft.rfft(t[-n:], axis=0) / n) ** 2           # [n/2+1][rows][cols]
            others = power[n // 4 + 1:n // 2].mean()                       # periods strictly between 2 and 4 frames
            out.update(nyq=float(np.sqrt(power[-1].mean())), nyq_tile=float(np.sqrt(power[-1].max())),
                       nyq_ratio=float(power[-1].mean() / max(others, 1e-12)))
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("case")
    parser.add_argument("--arms", default="none,noise,A,B,C,D")
    parser.add_argument("--blocks", action="store_true")
    parser.add_argument("--settle", type=int, default=1, help="frames computed in full after a reset (not for P, Pw)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save", type=Path, help="folder: per arm the worst 64x64 tile's surroundings, input | reference | arm | 8 x error")
    parser.add_argument("--stack", action="append", default=[])
    parser.add_argument("--check", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "weights/e2e_distill_0007000.pt")
    args = parser.parse_args()
    model = compare.reference_model(args.checkpoint, ROOT / "tools/reference/model_compact_te.py", "cuda")
    reuse = Bottleneck(model.bottleneck)
    model.bottleneck = torch.nn.ModuleList([reuse])
    if args.blocks:
        reuse.kept = []
    names = ["base"] + [a for a in args.arms.split(",") if a]
    dynamic = lambda a: dict(drift=float(a[1:].partition("!")[0]) if a[0] == "X" else 0, jump=float(a.partition("!")[2] or 0))  # noqa: E731
    state = {a: dict(**dynamic(a), n=0, cache={}, fresh=arm(a)[0], grid=None, pipe=a[0] == "P", next={}, settle=args.settle) if a in ARMS or "@" in a or "!" in a or a[0] == "X" else dict(n=-1, grid=None) if a == "skip" else None for a in names}
    stacks = {s.partition("=")[0]: np.load(s.partition("=")[2], mmap_mode="r") for s in args.stack}
    history, scores = dict.fromkeys(names), {a: Score() for a in [*names[1:], *stacks]}
    check = np.load(args.check, mmap_mode="r") if args.check else None
    jobs, differ, speeds = load_case(args.case, args.limit), 0, []

    def prepare(k):
        rgb, offsets, reset = jobs[k]()
        size = model.working_extent(*rgb.shape[:2])
        return rgb, offsets, reset, compare.noise(*size, k + 1), compare.noise(*size, k + 100001) if "noise" in names else None
    with torch.inference_mode(), ThreadPoolExecutor(3) as pool:
        ahead = [pool.submit(prepare, k) for k in range(min(4, len(jobs)))]
        for k in range(len(jobs)):
            rgb, offsets, reset, noise, other = ahead.pop(0).result()
            if k + 4 < len(jobs):
                ahead.append(pool.submit(prepare, k + 4))
            rgb = torch.from_numpy(rgb.copy()).cuda()
            frame = (rgb.float() / 255).half()
            if not reset:
                offsets = torch.from_numpy(offsets).cuda()
                speeds.append(float(offsets.norm(dim=-1).mean()))
                grid = token_grid(offsets, *model.working_extent(*frame.shape[:2]))
            for a in names:
                s = reuse.state = state[a]
                if s is not None and a != "skip":
                    s["n"] = 0 if reset else s["n"]
                    s["grid"] = grid if arm(a)[1] and not reset else None
                call = dict(noise=(other if a == "noise" else noise).cuda())
                if not reset:
                    value, valid = replay.torch_warp(history[a].float(), offsets)
                    call.update(warped_frame=torch.where(valid[..., None], value.half(), frame).permute(2, 0, 1)[None],
                                history_valid=valid[None, None])
                result = model(frame.permute(2, 0, 1)[None], **call)[0].permute(1, 2, 0)
                if not bool(result.isfinite().all()):
                    raise RuntimeError(f"{a}: nonfinite output on frame {k}")
                if s is not None and a != "skip":
                    s["n"] += 1
                history[a] = result.half()
                picture = (result.float() * 255).round().clamp(0, 255).byte()
                if a == "base":
                    base = picture
                    if check is not None:
                        differ += int((base != torch.from_numpy(np.array(check[k])).cuda()).sum())
                else:
                    scores[a].add(k, reset, picture, base, rgb)
            for a, stack in stacks.items():
                scores[a].add(k, reset, torch.from_numpy(np.array(stack[k])).cuda(), base, rgb)
    skip = 16 if args.case.startswith("cut") else 2 if not args.case.startswith("pairs") else 0
    report = dict(case=args.case, frames=len(jobs), mean_motion_px=float(np.mean(speeds)), peak_mb=torch.cuda.max_memory_allocated() >> 20,
                  arms={a: s.summary(skip, args.case.startswith("pairs")) for a, s in scores.items()}, per_frame={a: s.rows for a, s in scores.items()})
    print(f"{args.case}: {len(jobs)} frames, mean motion {report['mean_motion_px']:.2f} px, peak {report['peak_mb']} MB"
          + (f", values that differ from {args.check.name}: {differ}" if check is not None else ""))
    print("| arm | mse | worst frame | worst tile | max | shift | flick | ev/odd | nyq | nyq tile | nyq ratio | work |")
    for a, s in report["arms"].items():
        s["work"] = (state.get(a) or {}).get("work", 0) / 16 / len(jobs)
        print(f"| {a} | {s['mse']:.2e} | {s['worst']:.2e} ({s['worst_k']}) | {s['tile']:.1e} | {s['max']:.0f} | {s['shift']:+.2f} | {s['flick']:.2f} | {s['ev_odd']:.2f} | "
              f"{s.get('nyq', 0):.3f} | {s.get('nyq_tile', 0):.2f} | {s.get('nyq_ratio', 0):.1f} | {s['work']:.2f} |")
    if args.case.startswith("cut"):
        for a in scores:
            print(a, "mse per frame from the cut:", " ".join(f"{r['mse']:.1e}" for r in scores[a].rows[16:28]))
    if args.blocks:
        mean = lambda rows: float(np.mean(rows))                            # noqa: E731
        print("| half-block | size | change over 1, 2, 4, 8 frames | change(1) / size |")
        table = report["blocks"] = {}
        for name in ["in", *(f"{i}{part}" for i in range(8) for part in "fa")]:
            rows = [r[name] for r in reuse.stats[2::3 if args.case.startswith("pairs") else 1]]
            table[name] = dict(size=mean([r["size"] for r in rows]), change={lag: mean([r["change"][lag] for r in rows if lag in r["change"]]) for lag in ((1,) if args.case.startswith("pairs") else (1, 2, 4, 8))})
            t = table[name]
            print(f"| {name} | {t['size']:.4f} | " + ", ".join(f"{v:.4f}" for v in t["change"].values()) + f" | {t['change'][1] / t['size']:.3f} |")
    if args.json:
        args.json.write_text(json.dumps(report))
    if args.save:
        from PIL import Image
        args.save.mkdir(parents=True, exist_ok=True)
        for a, s in scores.items():
            Image.fromarray(s.worst[4]).save(args.save / f"{args.case.split(':')[0]}_{a}_f{s.worst[1]:02d}_x{s.worst[2]}_y{s.worst[3]}.png")


if __name__ == "__main__":
    main()
