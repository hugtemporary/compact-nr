"""Hot node times of several DLLs, alternating:  python tools/bench/nodes.py <runs> <W> <H> <dll[@VAR=v,VAR2=w]> ...
Takes tools/gpu.lock itself, one short hold per run: do not wrap it in gpu.sh. Prints per node the minimum / median of
the runs for each DLL, then the sums. A DLL is a path, or a name in native/out without ".dll"."""
import os, re, statistics, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
runs, w, h = int(sys.argv[1]), sys.argv[2], sys.argv[3]; specs = sys.argv[4:]
os.environ.setdefault("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
got = {s: [] for s in specs}; names = {}
for r in range(runs):
    for s in specs:
        p, _, sw = s.partition("@"); dll = Path(p) if p.lower().endswith(".dll") else R / "native/out" / (p + ".dll")
        env = dict(os.environ, NR_NODES="1", NR_NODES_REPEAT="9", **dict(kv.split("=", 1) for kv in sw.split(",") if kv))
        out = subprocess.run(["sh", str(R / "tools/gpu.sh"), sys.executable, str(R / "native/smoke.py"), "--dll", str(dll),
            "--weights", str(R / "native/out/model_dwconv.fp16"), "--width", w, "--height", h, "--frames", "6"],
            capture_output=True, text=True, errors="replace", env=env)
        t = out.stdout + out.stderr
        rows = [l.split() for l in t.splitlines() if re.match(r"\s+\d+\s+\d+\.\d{4}\s", l)]
        if not rows: print(t[-2000:]); sys.exit(1)
        got[s].append([float(x[1]) for x in rows]); names[s] = [x[-1][:44] for x in rows]
for s in specs:
    print(f"\n{s}\n node   min    median  kernel")
    for i, n in enumerate(names[s]):
        v = [g[i] for g in got[s]]; print(f"{i:4d}  {min(v):.4f}  {statistics.median(v):.4f}  {n}")
    print(f" sum   {sum(min(g[i] for g in got[s]) for i in range(len(names[s]))):.3f}  {statistics.median(sum(g) for g in got[s]):.3f}")
