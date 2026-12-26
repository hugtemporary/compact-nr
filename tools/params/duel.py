"""Blind duels between variants of the picture: a page with a vertical slider, one vote per pair, a ranking at the end.

    .venv/Scripts/python.exe tools/params/duel.py make  <plan.json> <out folder> [--share]
    .venv/Scripts/python.exe tools/params/duel.py tally <out folder> <votes.json or folder of them> ...

plan.json: {"title": "...", "rounds": [{"name": "...", "question": "...", "variants": {"label": {"set": "stack.npy", ...}},
"pictures": [["set", index], ...], "per_pair": n}], "inputs": {"set": "inputs.npy"}, "controls": n}; stacks are uint8
[n][H][W][3 or 4]. A round may give "pairs": [["label", "label"], ...] instead of every pair of its variants.
Every pair is shown on per_pair pictures; sides and order are drawn on the page. The votes stay in the browser and are saved
as a file. Opens from disk, no server.

--share: one HTML file with the pictures inside (AVIF), for other people: French and English, touch screens, a name to give, all rounds
mixed, no variant named anywhere in it: the key is in <out folder>/key.json, which stays here. "controls" duels show one picture on both
sides: who often sees a difference there is guessing.
tally: every vote file against key.json: per pair the votes, the share, and the probability of a split at least this uneven by chance.
"""
import argparse, base64, collections, io, itertools, json, math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def make(args):
    plan, out = json.loads(args.plan.read_text(encoding="utf-8")), args.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    jobs, duels, code = {}, [], {}

    def image(key, stack, index):
        if key not in jobs:
            code[key] = f"p{len(jobs):03d}"            # the name says nothing about the variant
            jobs[key] = (code[key], stack, index)
        return code[key]

    def duel(r, a, b, s, i, control=False):
        v = plan["rounds"][r]["variants"]
        duels.append(dict(round=r, scene=f"{s} {i}", a=a, b=b, control=control, ia=image((a, s, i), v[a][s], i), ib=image((b, s, i), v[b][s], i),
                          input=image(("input", s, i), plan["inputs"][s], i)))
    for r, rnd in enumerate(plan["rounds"]):
        pictures = rnd["pictures"]
        for p, (a, b) in enumerate(rnd.get("pairs") or itertools.combinations(rnd["variants"], 2)):
            for k in range(rnd["per_pair"]):
                duel(r, a, b, *pictures[(p * rnd["per_pair"] + k) % len(pictures)])
    for k in range(plan.get("controls", 0)):
        first = next(iter(plan["rounds"][0]["variants"]))
        duel(0, first, first, *plan["rounds"][0]["pictures"][3 + 7 * k], control=True)

    shown_only = {n for k, n in code.items() if k[0] == "input"}      # the original, never judged

    def encode(job):
        name, stack, index = job
        picture = Image.fromarray(np.ascontiguousarray(np.load(stack, mmap_mode="r")[index][..., :3]))
        data = io.BytesIO()
        if args.share:
            # measured 2026-12-26: 95 keeps 97 % of the fine grain, 80 loses more than the FP8 rounding adds
            picture.save(data, "AVIF", quality=75 if name in shown_only else args.quality, subsampling="4:4:4", speed=6)
        else:
            picture.save(data, "JPEG", quality=96, subsampling=0)
            (out / "img" / f"{name}.jpg").write_bytes(data.getvalue())
        return name, data.getvalue()
    with ThreadPoolExecutor(6) as pool:
        images = dict(pool.map(encode, jobs.values()))
    page = Path(__file__).with_name("duel.html").read_text(encoding="utf-8")
    if args.share:
        (out / "key.json").write_text(json.dumps(dict(title=plan["title"], rounds=[r["name"] for r in plan["rounds"]], duels=duels), ensure_ascii=False, indent=1), encoding="utf-8")
        data = dict(title=plan["title"], share=True, duels=[{k: d[k] for k in ("ia", "ib", "input")} for d in duels])
        blobs = "\n".join(f'<script type="text/plain" id="{n}">{base64.b64encode(b).decode()}</script>' for n, b in images.items())
        target = out / "duels.html"
        page = page.replace("<script>\n", blobs + "\n<script>\n", 1)
    else:
        data = dict(title=plan["title"], share=False, rounds=[dict(name=r["name"], question=r["question"]) for r in plan["rounds"]], duels=duels)
        target = out / "duel.html"
    target.write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)), encoding="utf-8")
    print(f"{target}: {len(duels)} duels, {len(jobs)} pictures, {target.stat().st_size / 1e6:.1f} MB")


def chance(a, b):
    """Two-sided probability of a split at least as uneven as a against b if both were equally liked."""
    n = a + b
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(max(a, b), n + 1)) / 2 ** n) if n else 1.0


def tally(args):
    key = json.loads((args.out / "key.json").read_text(encoding="utf-8"))
    files = [f for p in args.votes for f in (sorted(p.glob("*.json")) if p.is_dir() else [p]) if f.name != "key.json"]
    pairs, voters, scenes = collections.defaultdict(lambda: [0, 0, 0]), [], collections.defaultdict(lambda: [0, 0, 0])
    by_voter = collections.defaultdict(list)
    for f in files:
        sheet = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(sheet, dict) or sheet.get("title") != key["title"]:
            print(f"{f.name}: not a vote file of these duels, left out")
            continue
        wrong, mine = 0, collections.defaultdict(lambda: [0, 0, 0])
        for v in sheet["votes"]:
            d = key["duels"][v["duel"]]
            if d["control"]:
                wrong += v["winner"] is not None
                continue
            at = {"a": 0, None: 1, "b": 2}[v["winner"]]
            name = (key["rounds"][d["round"]], d["a"], d["b"])
            pairs[name][at] += 1; mine[name][at] += 1; scenes[name + (d["scene"],)][at] += 1
        times = sorted(v["seconds"] for v in sheet["votes"]) or [0]
        voters.append((sheet.get("voter") or f.stem, len(sheet["votes"]), wrong, times[len(times) // 2]))
        for name, m in mine.items():
            by_voter[name].append(m)
    print("| voter | votes | difference seen where there is none | median s |\n|---|---|---|---|")
    for v in voters:
        print("| " + " | ".join(map(str, v)) + " |")
    print("\n| round | first | second | first wins | no difference | second wins | chance of this split | voters for first / second |\n|---|---|---|---|---|---|---|---|")
    for (r, a, b), (x, t, y) in pairs.items():
        side = [sum(m[0] > m[2] for m in by_voter[(r, a, b)]), sum(m[2] > m[0] for m in by_voter[(r, a, b)])]
        print(f"| {r} | {a} | {b} | {x} | {t} | {y} | {chance(x, y):.3f} | {side[0]} / {side[1]} |")
    print("\nVotes of one person are not independent: with several voters, the last column weighs more than the chance.")
    if args.scenes:
        for (r, a, b, s), v in sorted(scenes.items()):
            print(f"{r} | {a} | {b} | {s} | {v}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    p = sub.add_parser("make"); p.add_argument("plan", type=Path); p.add_argument("out", type=Path); p.add_argument("--share", action="store_true")
    p.add_argument("--quality", type=int, default=95)
    p = sub.add_parser("tally"); p.add_argument("out", type=Path); p.add_argument("votes", type=Path, nargs="+"); p.add_argument("--scenes", action="store_true")
    args = parser.parse_args()
    {"make": make, "tally": tally}[args.what](args)
