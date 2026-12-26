"""Hot node times of several DLLs, alternating:  python tools/bench/nodes.py <runs> <W> <H> <dll[@VAR=v,VAR2=w]> ...
Takes the GPU lock itself (class "timing"), one short hold per run, and only once the process that makes the engine has
loaded its DLL and read the weights. Prints per node the minimum / median of the runs for each DLL, then the sums, and
the card's state per run. A DLL is a path, or a name in native/out without ".dll". NR_NODES_REPEAT (9) from the
environment: fewer launches a node make the hold shorter. Exit code 3: a run was throttled for another reason than the
power cap; it was repeated once and is throttled still."""
import os, re, statistics, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(R / "native"), str(R / "tools")]
os.environ.setdefault("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
WEIGHTS = R / "native/out/model_dwconv.fp16"


def worker(dll, w, h):
    """Everything but the card, then "READY"; on a line from the parent the engine (the table comes with its creation)."""
    import ctypes as C, smoke
    with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")), os.add_dll_directory(str(R / "native/out")):
        nr, engine = smoke.native(Path(dll)), smoke.P()
    for f in WEIGHTS.parent.glob(WEIGHTS.name + "*"):
        with open(f, "rb") as data:
            while data.read(1 << 24): pass
    print("READY", flush=True)
    if not sys.stdin.readline(): os._exit(1)
    if nr.nr_create(str(WEIGHTS), 0, w, h, C.byref(engine)): print(nr.nr_error().decode(errors="replace"), file=sys.stderr, flush=True); os._exit(1)
    sys.stdout.flush(); os._exit(0)          # the process ends without the tear-down: the driver frees the card


def main():
    import gpu_state
    from gpu_lock import GpuLock
    runs, w, h, specs = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4:]
    got, names, cards, bad = {s: [] for s in specs}, {}, {s: [] for s in specs}, False
    for r in range(runs):
        for s in specs:
            p, _, sw = s.partition("@"); dll = Path(p) if p.lower().endswith(".dll") else R / "native/out" / (p + ".dll")
            env = dict({"NR_NODES_REPEAT": "9"}, **os.environ, NR_NODES="1", **dict(kv.split("=", 1) for kv in sw.split(",") if kv))
            for attempt in range(2):
                child = subprocess.Popen([sys.executable, __file__, "--worker", str(dll.resolve()), w, h], env=env, text=True,
                                         errors="replace", stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                first = child.stdout.readline()
                if "READY" not in first: print(first + child.communicate()[0][-2000:]); sys.exit(1)
                with GpuLock(), gpu_state.Watch() as watch:
                    t = child.communicate("GO\n")[0]
                if not watch.refused(): break
                print(f"{'REFUSED' if attempt else 'repeated'}: {watch.refused()}"); bad = bad or attempt == 1
            rows = [l.split() for l in t.splitlines() if re.match(r"\s+\d+\s+\d+\.\d{4}\s", l)]
            if not rows: print(t[-2000:]); sys.exit(1)
            got[s].append([float(x[1]) for x in rows]); names[s] = [x[-1][:44] for x in rows]; cards[s].append(watch.summary() if watch.card else "unknown")
    for s in specs:
        print(f"\n{s}\n node   min    median  kernel")
        for i, n in enumerate(names[s]):
            v = [g[i] for g in got[s]]; print(f"{i:4d}  {min(v):.4f}  {statistics.median(v):.4f}  {n}")
        print(f" sum   {sum(min(g[i] for g in got[s]) for i in range(len(names[s]))):.3f}  {statistics.median(sum(g) for g in got[s]):.3f}")
        for c in cards[s]: print("  card:", c)
    sys.exit(3 if bad else 0)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]: worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else: main()
