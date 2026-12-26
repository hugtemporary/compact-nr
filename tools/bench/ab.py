"""Interleaved frame timing of several engine DLLs in one process, in blocks of AB_BLOCK frames per DLL. Prints the
median per DLL and, per DLL, the paired difference to the first one (block median minus the first DLL's in the same
cycle), which cancels the machine's slow drift.

usage: sh tools/gpu.sh python tools/bench/ab.py <rounds> <name[@VAR=v,VAR2=w]> ...
  <name> is a DLL in native/out without ".dll" (or a path to a DLL); "@..." sets engine switches for that DLL, which
  is then loaded from a private copy (a DLL reads its switches when it is loaded).
  AB_W, AB_H: size (1920x1080); AB_WEIGHTS: weights file (native/out/model_dwconv.fp16); CUDA_PATH must be set.
Keep to three engines per process on an 8 GB card."""
import ctypes as C, os, statistics, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "native"))
import smoke
W, H = int(os.environ.get("AB_W", "1920")), int(os.environ.get("AB_H", "1080"))
WEIGHTS = Path(os.environ.get("AB_WEIGHTS", ROOT / "native" / "out" / "model_dwconv.fp16"))
rounds = int(sys.argv[1]); names = sys.argv[2:]
out = ROOT / "native" / "out"
cu = smoke.cuda()
# A DLL with switches ("name@VAR=v,VAR2=w") is loaded from a private copy with the variables set before the load:
# the DLL's static C runtime takes its copy of the environment when it is loaded, so setting them later does nothing.
import shutil
def envof(n): return dict(kv.split("=") for kv in n.split("@")[1].split(",")) if "@" in n else {}
dlls = []
with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")), os.add_dll_directory(str(out)):
    for i, n in enumerate(names):
        path = Path(n.split("@")[0]) if n.split("@")[0].lower().endswith(".dll") else out / (n.split("@")[0] + ".dll")
        extra = envof(n)
        if extra:
            copy = out / f"_ab{i}_{os.getpid()}.dll"; shutil.copyfile(path, copy); path = copy
        os.environ.update(extra)
        try: dlls.append(smoke.native(path))
        finally:
            for k in extra: os.environ.pop(k, None)
device, context = C.c_int(), smoke.P()
smoke.check(cu.cuInit(0)); smoke.check(cu.cuDeviceGet(C.byref(device), 0))
smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(cu.cuCtxSetCurrent(context))
engines = []
for nr, n in zip(dlls, names):
    e = smoke.P()
    extra = envof(n)
    os.environ.update(extra)
    try:
        rc = nr.nr_create(str(WEIGHTS), 0, W, H, C.byref(e))
    finally:
        for k in extra: os.environ.pop(k, None)
    if rc: raise RuntimeError(nr.nr_error().decode())
    engines.append(e)
    continue
    if nr.nr_create(str(WEIGHTS), 0, W, H, C.byref(e)): raise RuntimeError(nr.nr_error().decode())
    engines.append(e)
image = smoke.scene(W, H)
guide = np.empty(((H + 1) // 2, (W + 1) // 2, 2), dtype=np.float32); guide[..., 0], guide[..., 1] = 1.0, 0.0
ptrs = []
for size in (image.nbytes, image.nbytes, guide.nbytes):
    p = smoke.U64(); smoke.check(cu.cuMemAlloc_v2(C.byref(p), size)); ptrs.append(p)
source, target, motion = ptrs
smoke.check(cu.cuMemcpyHtoD_v2(motion, guide.ctypes.data, guide.nbytes))
smoke.check(cu.cuMemcpyHtoD_v2(source, image.ctypes.data, image.nbytes))
frame = smoke.Frame(C.sizeof(smoke.Frame), 1, source.value, target.value, motion.value, image.strides[0], image.strides[0],
                    guide.shape[1], guide.shape[0], guide.strides[0], 1 / W, 1 / H)
times = [[] for _ in names]
blocks_ = {}   # (cycle, dll) -> frame times of that block
ev = []
for _ in range(2):
    e = smoke.P(); smoke.check(cu.cuEventCreate(C.byref(e), 0)); ev.append(e)
BLOCK = int(os.environ.get("AB_BLOCK", "6"))
for r in range((rounds + 1) * BLOCK):
    k = r % BLOCK; r //= BLOCK
    for i, (nr, e) in enumerate(zip(dlls, engines)) if k == 0 else ():
        pass
    for i in ([r % len(names)] if True else []):
        nr, e = dlls[i], engines[i]
        frame.flags = 1 if r < len(names) and k == 0 else 2
        stream = nr.nr_stream(e)
        smoke.check(cu.cuEventRecord(ev[0], stream))
        if nr.nr_enqueue(e, C.byref(frame)): raise RuntimeError(nr.nr_error().decode())
        smoke.check(cu.cuEventRecord(ev[1], stream)); smoke.check(cu.cuEventSynchronize(ev[1]))
        t = C.c_float(); smoke.check(cu.cuEventElapsedTime(C.byref(t), *ev))
        if r >= len(names) and k >= 2:
            times[i].append(t.value)
            blocks_.setdefault((r // len(names), i), []).append(t.value)
base = statistics.median(times[0])
for n, t in zip(names, times):
    q = sorted(t)
    print(f"{n[-40:]:40s} median {statistics.median(t):7.3f} ms  ({statistics.median(t) - base:+.3f})  quartiles {q[len(q)//4]:.3f} {q[3*len(q)//4]:.3f}  p10 {q[len(q)//10]:.3f} min {q[0]:.3f}")
# Paired statistics: per cycle (one block of every DLL, back to back), block median minus the first DLL's; then the
# median over the cycles and a robust standard error. Slow drift of the laptop cancels inside a cycle.
cycles = sorted({c for c, _ in blocks_})
cycles = [c for c in cycles if all((c, i) in blocks_ for i in range(len(names)))]
for i, n in enumerate(names):
    d = sorted(statistics.median(blocks_[(c, i)]) - statistics.median(blocks_[(c, 0)]) for c in cycles)
    med = statistics.median(d)
    mad = statistics.median(abs(x - med) for x in d)
    print(f"  paired {n[-40:]:40s} {med:+.3f} ms  (+-{1.4826 * mad / max(1, len(d)) ** 0.5 * 1.25:.3f}, {len(d)} cycles, quartiles {d[len(d)//4]:+.3f} {d[3*len(d)//4]:+.3f})")
for nr, e in zip(dlls, engines): nr.nr_destroy(e)
import glob
for f in glob.glob(str(out / f"_ab*_{os.getpid()}.dll")):
    try: os.remove(f)
    except OSError: pass
