"""Compare weight files of the same network: which one gives the better picture, and is the difference visible at all.

    .venv/Scripts/python.exe tools/quality/weights.py run <out> name=file.fp16[@seed=1][@fp8] ... [--stills folder ...]
    .venv/Scripts/python.exe tools/quality/weights.py report <out> --base <name> [--teacher <name>]

run: every weight file through the engine, on the two in-game sequences with history, the ten scenes of
tools/params/sweep.py (training pictures of these weights, MODEL M7) and the pictures of --stills (resized to 1080p).
FP16 path unless @fp8 (then <file>.qcal and .gcal count, as in the product). @seed=1 draws another noise: what that
changes is the floor under which a difference means nothing. Three processes at a time under one hold of the GPU lock; a
name already in <out> is not run again. Not under tools/gpu.sh.
report: the metrics of tools/params/sweep.py per set, distance to base and teacher, and the frame-to-frame change.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/quality"), str(ROOT / "tools/params"), str(ROOT / "tools/replay"), str(ROOT / "native")]
import gate, sweep  # noqa: E402

DLL = ROOT / "native/out/compact_nr.dll"
W, H = 1920, 1080


def make_sets(out, stills):
    from PIL import Image
    sets = [s for s in gate.all_sets(False) if s["kind"] == "seq"]
    groups = {"scenes": [ROOT / f"pair_000000001950/pair_{p:012d}/curr.jpg" for p in sweep.SCENES]}
    for folder in stills:
        groups[Path(folder).name] = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".png", ".jpg"))

    def picture(path):
        rgb = np.asarray(Image.open(path).convert("RGB").resize((W, H), Image.LANCZOS))
        return np.dstack((rgb, np.full((H, W), 255, np.uint8)))
    for name, paths in groups.items():
        target = out / f"inputs_{name}.npy"
        if not target.exists():
            with ThreadPoolExecutor(6) as pool:
                np.save(target, np.stack(list(pool.map(picture, paths))))
        sets.append(dict(name=name, kind="single", fresh=False, width=W, height=H, images=[p.name for p in paths],
                         frames=list(range(len(paths))), all_frames=len(paths), inputs=str(target)))
    (out / "sets.json").write_text(json.dumps(sets))
    return sets


def worker(job):
    job = json.loads(Path(job).read_text())
    for name, (stack, _, ran) in gate.gpu_run(job["spec"]).items():
        if not all(ran):
            raise SystemExit(f"{name}: frames skipped")
        np.save(Path(job["out"]) / f"{job['name']}__{name}.npy", stack)


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    sets, waiting, start = make_sets(args.out, args.stills), [], time.time()
    for item in args.weights:
        name, _, rest = item.partition("=")
        file, *flags = rest.split("@")
        if all((args.out / f"{name}__{s['name']}.npy").exists() for s in sets):
            continue
        env = {k: v for k, v in os.environ.items() if not k.startswith("NR_")} | {"NR_LOG": "0"}
        env["PATH"] = str(DLL.parent) + os.pathsep + env.get("PATH", "")      # cuBLAS, for the attention model
        if "fp8" not in flags:
            env["NR_FP16"] = "1"
        seed = next((int(f[5:]) for f in flags if f.startswith("seed=")), 0)
        job = args.out / f"{name}.job.json"
        job.write_text(json.dumps(dict(name=name, out=str(args.out), spec=dict(dll=str(DLL), dll_dirs=[str(d) for d in gate.dll_dirs(DLL)],
                                                                             weights=file, sets=sets, seed_offset=seed))))
        waiting.append((job, env))
    while waiting:
        batch, waiting = waiting[:3], waiting[3:]
        with gate.GpuLock(need=5000):
            running = [subprocess.Popen([sys.executable, __file__, "--worker", str(j)], env=e) for j, e in batch]
            if any([p.wait() for p in running]):
                raise SystemExit("an engine process failed")
    print(f"run: {time.time() - start:.0f} s")


class Picked:
    """[variant, picture] view of the stacks on disk, as sweep.measure_all indexes it: nothing is copied before it is used."""
    def __init__(self, stacks, picks):
        self.stacks, self.picks = stacks, picks

    def __len__(self):
        return len(self.stacks)

    def __iter__(self):
        return iter(self.stacks)

    def __getitem__(self, at):
        return self.stacks[at[0]][self.picks[at[1]]]


def report(args):
    import torch
    sets = [s for s in json.loads((args.out / "sets.json").read_text()) if not args.sets or s["name"] in args.sets]
    names = [args.base] + sorted({p.name.split("__")[0] for p in args.out.glob("*__*.npy")} - {args.base})
    lines, data, tag = [], {}, "_" + "_".join(args.sets) if args.sets else ""
    keys = ("lift", "shadows", "mids", "highs", "contrast", "texture", "grain", "sat", "diff")
    for s in sets:
        stacks = [np.load(args.out / f"{n}__{s['name']}.npy", mmap_mode="r") for n in names]
        seq = gate.seqio.Sequence(s["path"]) if s["kind"] == "seq" else None
        inputs = np.load(s["inputs"], mmap_mode="r") if seq is None else None
        picks = list(range(5, len(s["frames"]), 6)) if seq else list(range(len(s["frames"])))
        given = [np.ascontiguousarray(gate.input_rgb(s, k, seq, inputs)) for k in picks]
        rows = sweep.measure_all(Picked(stacks, picks), given, [stacks[0][k] for k in picks])
        extra = []
        with gate.GpuLock(need=5000), torch.inference_mode():
            load = lambda a: torch.from_numpy(np.array(a)).cuda().float()
            for st in stacks:
                e = {}
                if args.teacher:
                    ref = stacks[names.index(args.teacher)]
                    e["mse_teacher"] = float(np.mean([float(((load(st[k]) - load(ref[k])) / 255).square().mean()) for k in picks]))
                if seq:
                    e["flick"] = float(np.mean([float((load(st[k]) - load(st[k - 1])).abs().mean()) for k in range(1, len(st), 2)]))
                extra.append(e)
        more = list(extra[0])
        lines += [f"\n## {s['name']} ({len(picks)} pictures measured)\n", "| weights | " + " | ".join(keys) + " | " + " | ".join(more) + " |",
                  "|---|" + "---|" * (len(keys) + len(more))]
        for n, r, e in zip(names, rows, extra):
            m = {k: float(np.mean([x[k] for x in r])) for k in keys}
            data.setdefault(s["name"], {})[n] = dict(mean=m, extra=e, rows=r)
            lines.append(f"| {n} | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " | " + " | ".join(f"{e[k]:.2e}" if k.startswith("mse") else f"{e[k]:.3f}" for k in more) + " |")
    (args.out / f"report{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (args.out / f"report{tag}.json").write_text(json.dumps(data))
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="what", required=True)
    p = sub.add_parser("run"); p.add_argument("out", type=Path); p.add_argument("weights", nargs="+"); p.add_argument("--stills", nargs="*", default=[])
    p = sub.add_parser("report"); p.add_argument("out", type=Path); p.add_argument("--base", required=True); p.add_argument("--teacher"); p.add_argument("--sets", nargs="*", default=[], help="only these sets: several reports can run side by side")
    args = parser.parse_args()
    {"run": run, "report": report}[args.what](args)
