"""Stills of an engine DLL at full and at half resolution (NR_RESOLUTION=half), for the user's eye, and the distance between the two.

usage (repository root, NOT under tools/gpu.sh: it takes the lock itself, once per configuration):
    .venv/Scripts/python.exe tools/quality/stills.py <engine.dll> [--out native/out/examples_half] [--configs full,half,fp16,fp16half]

Runs the two in-game sequences with history (60 frames each) and the six frames of the quality gate (tools/quality/gate.py:
same sets, same protocol, its own code) through the DLL once per configuration, each in a fresh process, and writes for
frames 20, 40 and 59 of each sequence and two of the six: <set>_f<k>_input.png, _full.png, _half.png (and _fp16.png,
_fp16half.png when asked), a crop three times enlarged of the place where half and full differ most (<set>_f<k>_crop.png:
input | full | half), and a table of MSE and PSNR between the configurations on those frames.
The numbers over all frames are the gate's: `gate.py <dll> --env NR_RESOLUTION=half --no-fp16-check` ("vs base FP8" is the
distance to the same path at full resolution, "MSE mean c" the distance to the FP16 output at full resolution)."""
import argparse, json, os, subprocess, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "quality"))
import gate  # noqa: E402

CONFIGS = {"full": {}, "half": {"NR_RESOLUTION": "half"}, "fp16": {"NR_FP16": "1"}, "fp16half": {"NR_FP16": "1", "NR_RESOLUTION": "half"}}
PICK = {"seq-004102": (20, 40, 59), "seq-003135": (20, 40, 59), "six": (0, 3)}


def worker(dll, config, out):
    from PIL import Image
    sets = gate.all_sets(False)[:3]
    gate.prepare_inputs(sets)
    spec = dict(dll=str(dll), dll_dirs=gate.dll_dirs(dll), weights=str(ROOT / "native" / "out" / "model_dwconv.fp16"), sets=sets)
    results = gate.gpu_run(spec)
    import seqio
    for s in sets:
        stack, alpha_ok, ran = results[s["name"]]
        seq = seqio.Sequence(s["path"]) if s["kind"] == "seq" else None
        inputs = np.load(s["inputs"], mmap_mode="r") if s["kind"] == "single" else None
        for k in PICK[s["name"]]:
            Image.fromarray(stack[k]).save(out / f"{s['name']}_f{k:02d}_{config}.png")
            if config == "full":
                Image.fromarray(np.ascontiguousarray(gate.input_rgb(s, k, seq, inputs))).save(out / f"{s['name']}_f{k:02d}_input.png")
        print(f"{config} {s['name']}: {len(stack)} frames, alpha kept {all(alpha_ok)}, ran {all(ran)}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dll", type=Path)
    ap.add_argument("--out", type=Path, default=ROOT / "native" / "out" / "examples_half")
    ap.add_argument("--configs", default="full,half")
    ap.add_argument("--worker")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.worker:
        return worker(a.dll.resolve(), a.worker, a.out)
    configs = a.configs.split(",")
    for config in configs:
        with gate.GpuLock():
            subprocess.run([sys.executable, str(Path(__file__).resolve()), str(a.dll), "--out", str(a.out), "--worker", config],
                           env=gate.clean_env(CONFIGS[config]), check=True)
    from PIL import Image
    load = lambda name: np.asarray(Image.open(a.out / name).convert("RGB")).astype(np.float64)
    rows, table = [], {}
    pairs = [(x, y) for x, y in (("half", "full"), ("fp16half", "fp16"), ("full", "fp16"), ("half", "fp16"), ("fp16half", "half")) if x in configs and y in configs]
    for name, frames in PICK.items():
        for k in frames:
            stem = f"{name}_f{k:02d}"
            line = f"{stem:18s}"
            for x, y in pairs:
                d = load(f"{stem}_{x}.png") - load(f"{stem}_{y}.png")
                mse = float(np.mean(d * d)) / 255 ** 2
                table[f"{stem} {x}-{y}"] = mse
                line += f"  {x} to {y}: MSE {mse:.2e} PSNR {-10 * np.log10(max(mse, 1e-12)):5.2f} dB mean {d.mean():+.2f}"
            rows.append(line)
            if "half" in configs and "full" in configs:
                # the 240x135 place where half and full differ most, three times enlarged: input | full | half
                full, half, inp = load(f"{stem}_full.png"), load(f"{stem}_half.png"), load(f"{stem}_input.png")
                e = ((half - full) ** 2).sum(axis=2)
                h, w = e.shape
                ch, cw = 135, 240
                c = np.cumsum(np.cumsum(np.pad(e, ((1, 0), (1, 0))), axis=0), axis=1)
                s = c[ch:, cw:] - c[:-ch, cw:] - c[ch:, :-cw] + c[:-ch, :-cw]
                y, x = np.unravel_index(int(np.argmax(s)), s.shape)
                tiles = [np.repeat(np.repeat(p[y:y + ch, x:x + cw], 3, axis=0), 3, axis=1).astype(np.uint8) for p in (inp, full, half)]
                Image.fromarray(np.concatenate(tiles, axis=1)).save(a.out / f"{stem}_crop.png")
    print("\n".join(rows))
    (a.out / "stills.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
