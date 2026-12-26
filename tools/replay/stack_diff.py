"""Pairs of output stacks of tools/replay/replay.py runs (--keep): MSE, largest difference in 8-bit codes, share of values that differ.

usage:  python tools/replay/stack_diff.py <replay out dir> [<a>:<b> ...] [--from K]
        a, b: a path's name in that run (fp16, torch, ptx3, ...) or <other replay out dir>/<name> for a stack of another run.
        Default: every pair of the run. --from K: frames K and later only (a replay of a capture starts the PyTorch
        path from the dumped 8-bit history and the engine paths from a still: they agree after a few frames).

The acceptance of the FP16 path is its distance to PyTorch with history: max 1 code, MSE 5e-7 (RULES.md).
"""
import itertools, sys
from pathlib import Path

import numpy as np

args = sys.argv[1:]
start = 0
if "--from" in args:
    at = args.index("--from")
    start = int(args[at + 1])
    del args[at:at + 2]
home = Path(args[0])


def stack(name):
    p = Path(name)
    path = (p.parent / "work" / f"{p.name}.npy") if len(p.parts) > 1 else home / "work" / f"{name}.npy"
    return np.load(path, mmap_mode="r")


names = [p.stem for p in sorted((home / "work").glob("*.npy"))]
pairs = [tuple(a.split(":")) for a in args[1:]] or list(itertools.combinations(names, 2))
print(f"{home}: {', '.join(names)}" + (f"; frames {start} on" if start else ""))
for a, b in pairs:
    x, y = stack(a), stack(b)
    n = min(len(x), len(y))
    worst, mses, differ, count = 0, [], 0, 0
    for k in range(start, n):
        d = x[k].astype(np.int16) - y[k].astype(np.int16)
        worst = max(worst, int(np.abs(d).max()))
        mses.append(float(((d.astype(np.float32) / 255) ** 2).mean()))
        differ += int((d != 0).sum())
        count += d.size
    print(f"  {a} against {b}: {n - start} frames, MSE mean {np.mean(mses):.2e} (first {mses[0]:.2e}, last {mses[-1]:.2e}, max {max(mses):.2e}),"
          f" largest difference {worst} codes, {100 * differ / count:.3f} % of the values differ")
