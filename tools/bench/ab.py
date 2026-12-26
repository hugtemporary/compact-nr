"""Interleaved frame timing of several engine DLLs in one process, in blocks of AB_BLOCK frames per DLL. Prints the
median per DLL and, per DLL, the paired difference to the first one (block median minus the first DLL's in the same
cycle), which cancels the machine's slow drift; and the card's clocks, power and throttle reasons.

usage: python tools/bench/ab.py [--fps 0,60,120] <rounds> <name[@VAR=v,VAR2=w]> ...
       python tools/bench/ab.py --compile <name[@...]> ...      only makes the driver compile new DLLs (class "check")
  <name> is a DLL in native/out without ".dll" (or a path to a DLL); "@..." sets engine switches for that DLL, which
  is then loaded from a private copy (a DLL reads its switches when it is loaded).
  --fps: one pass per number: 0 back to back (the default), else that many frames a second with the card idle between.
  AB_W, AB_H: size (1920x1080); AB_WEIGHTS: weights file (native/out/model_dwconv.fp16); AB_PER=1: also every
  engine's frame times as a histogram.
It takes the GPU lock itself (class "timing"), after everything that does not need the card; under gpu.sh it runs too, and
then holds the card for its start as well. Exit code 3: the card throttled for another reason than its power cap, the
numbers do not count. Keep to three engines per process on an 8 GB card."""
import collections, ctypes as C, os, shutil, statistics, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "native"), str(ROOT / "tools")]
import smoke
import gpu_state
from gpu_lock import GpuLock
W, H = int(os.environ.get("AB_W", "1920")), int(os.environ.get("AB_H", "1080"))
WEIGHTS = Path(os.environ.get("AB_WEIGHTS", ROOT / "native" / "out" / "model_dwconv.fp16"))
BLOCK = int(os.environ.get("AB_BLOCK", "6"))
os.environ.setdefault("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
out = ROOT / "native" / "out"
args = sys.argv[1:]
paces, compile_only = [0.0], False
while args and args[0].startswith("--"):
    if args[0] == "--compile": compile_only = True; args = args[1:]
    elif args[0] == "--fps": paces = [float(x) for x in args[1].split(",")]; args = args[2:]
    else: sys.exit(__doc__)
if not args: sys.exit(__doc__)
rounds, names = (0, args) if compile_only else (int(args[0]), args[1:])


def alive(pid):
    from gpu_lock import process
    return process(pid) is not None


# ---- in front of the lock: the DLLs, the weights in the file cache, the pictures ------------------------------------
for old in out.glob("_ab*_*.dll"):          # private copies of runs that ended (a loaded DLL cannot be deleted)
    try:
        if not alive(int(old.stem.rsplit("_", 1)[1])): old.unlink()
    except (OSError, ValueError): pass
# A DLL with switches ("name@VAR=v,VAR2=w") is loaded from a private copy with the variables set before the load:
# the DLL's static C runtime takes its copy of the environment when it is loaded, so setting them later does nothing.
# A hard link does not do for the copy: Windows gives the same module back for another name of the same file.
def envof(n): return dict(kv.split("=", 1) for kv in n.split("@", 1)[1].split(",")) if "@" in n else {}
dlls, copies, seen = [], [], set()
with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")), os.add_dll_directory(str(out)):
    for i, n in enumerate(names):
        path = Path(n.split("@")[0]) if n.split("@")[0].lower().endswith(".dll") else out / (n.split("@")[0] + ".dll")
        path = path.resolve()
        extra = envof(n)
        if extra or path in seen:
            copy = out / f"_ab{i}_{os.getpid()}.dll"; shutil.copyfile(path, copy); path = copy; copies.append(copy)
        seen.add(path)
        os.environ.update(extra)
        try: dlls.append(smoke.native(path))
        finally:
            for k in extra: os.environ.pop(k, None)
for f in WEIGHTS.parent.glob(WEIGHTS.name + "*"):
    with open(f, "rb") as h:
        while h.read(1 << 24): pass
image = smoke.scene(W, H)
guide = np.empty(((H + 1) // 2, (W + 1) // 2, 2), dtype=np.float32); guide[..., 0], guide[..., 1] = 1.0, 0.0
cu = smoke.cuda()


def run(watch):
    device, context = C.c_int(), smoke.P()
    smoke.check(cu.cuInit(0)); smoke.check(cu.cuDeviceGet(C.byref(device), 0))
    smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(cu.cuCtxSetCurrent(context))
    engines, ptrs, ev = [], [], []
    memory = [watch.card.used() if watch.card else 0]
    for nr, n in zip(dlls, names):
        e, extra = smoke.P(), envof(n)
        os.environ.update(extra)
        try: rc = nr.nr_create(str(WEIGHTS), 0, W, H, C.byref(e))
        finally:
            for k in extra: os.environ.pop(k, None)
        if rc: raise RuntimeError(nr.nr_error().decode())
        engines.append(e); memory.append(watch.card.used() if watch.card else 0)
    for size in (image.nbytes, image.nbytes, guide.nbytes):
        p = smoke.U64(); smoke.check(cu.cuMemAlloc_v2(C.byref(p), size)); ptrs.append(p)
    source, target, motion = ptrs
    smoke.check(cu.cuMemcpyHtoD_v2(motion, guide.ctypes.data, guide.nbytes))
    smoke.check(cu.cuMemcpyHtoD_v2(source, image.ctypes.data, image.nbytes))
    smoke.check(cu.cuCtxSynchronize())
    frame = smoke.Frame(C.sizeof(smoke.Frame), 1, source.value, target.value, motion.value, image.strides[0], image.strides[0],
                        guide.shape[1], guide.shape[0], guide.strides[0], 1 / W, 1 / H)
    for _ in range(2):
        e = smoke.P(); smoke.check(cu.cuEventCreate(C.byref(e), 0)); ev.append(e)
    created, results = time.time(), []
    for fps in paces:
        blocks, first, tick = {}, len(watch.samples), time.perf_counter()     # (cycle, dll) -> frame times of that block
        for r in range((rounds + 1) * len(names) if rounds else 0):
            i = r % len(names)
            nr, e = dlls[i], engines[i]
            stream = nr.nr_stream(e)
            for k in range(BLOCK):
                frame.flags = 1 if r < len(names) and k == 0 else 2
                if fps:
                    tick = max(tick + 1 / fps, time.perf_counter() - 0.5 / fps)
                    while (left := tick - time.perf_counter()) > 0:
                        if left > 0.002: time.sleep(left - 0.0015)
                smoke.check(cu.cuEventRecord(ev[0], stream))
                if nr.nr_enqueue(e, C.byref(frame)): raise RuntimeError(nr.nr_error().decode())
                smoke.check(cu.cuEventRecord(ev[1], stream)); smoke.check(cu.cuEventSynchronize(ev[1]))
                t = C.c_float(); smoke.check(cu.cuEventElapsedTime(C.byref(t), *ev))
                if r >= len(names) and k >= 2: blocks.setdefault((r // len(names), i), []).append(t.value)
        results.append((fps, blocks, watch.samples[first:]))
    for nr, e in zip(dlls, engines): nr.nr_destroy(e)
    return memory, created, results


if compile_only:
    with GpuLock("check", need=1900 * len(names)), gpu_state.Watch() as watch:
        start = time.time(); memory, _, _ = run(watch)
    print(f"created {len(names)} engines in {time.time() - start:.1f} s"); sys.stdout.flush(); os._exit(0)
timer = C.WinDLL("winmm") if os.name == "nt" and any(paces) else None
if timer: timer.timeBeginPeriod(1)
with GpuLock():
    start = time.time()
    with gpu_state.Watch() as watch:
        memory, created, results = run(watch)
    end = time.time()
if timer: timer.timeEndPeriod(1)
for fps, blocks, samples in results:
    cycles = sorted({c for c, _ in blocks})
    cycles = [c for c in cycles if all((c, i) in blocks for i in range(len(names)))]
    if not cycles: continue
    print(f"-- {f'paced, {fps:g} frames a second' if fps else 'back to back'}, {W}x{H}")
    times = [[t for c in cycles for t in blocks[(c, i)]] for i in range(len(names))]
    base = statistics.median(times[0])
    for n, t in zip(names, times):
        q = sorted(t)
        print(f"{n[-40:]:40s} median {statistics.median(t):7.3f} ms  ({statistics.median(t) - base:+.3f})  quartiles {q[len(q)//4]:.3f} {q[3*len(q)//4]:.3f}  p10 {q[len(q)//10]:.3f} min {q[0]:.3f}")
        if os.environ.get("AB_PER"):
            h = collections.Counter(int(v / 0.05) for v in q); print("   ", " ".join(f"{b * 0.05:.2f}:{c}" for b, c in sorted(h.items())))
    # Paired statistics: per cycle (one block of every DLL, one after the other), block median minus the first DLL's; then
    # the median over the cycles and a robust standard error. Slow drift of the laptop cancels inside a cycle.
    for i, n in enumerate(names):
        d = sorted(statistics.median(blocks[(c, i)]) - statistics.median(blocks[(c, 0)]) for c in cycles)
        med = statistics.median(d)
        mad = statistics.median(abs(x - med) for x in d)
        print(f"  paired {n[-40:]:40s} {med:+.3f} ms  (+-{1.4826 * mad / max(1, len(d)) ** 0.5 * 1.25:.3f}, {len(d)} cycles, quartiles {d[len(d)//4]:+.3f} {d[3*len(d)//4]:+.3f})")
    if len(paces) > 1: print("  card:", watch.summary(samples))
print(watch.text())
print(f"lock held {end - start:.1f} s, {created - start:.1f} of it creation; engines' memory "
      + ", ".join(f"{b - a:.0f}" for a, b in zip(memory, memory[1:])) + " MB")
sys.stdout.flush()
free = C.windll.kernel32.FreeLibrary if os.name == "nt" else None
if free: free.argtypes = [C.c_void_p]
refused = watch.refused()
if refused: print(f"REFUSED: {refused}. These numbers do not count.")
sys.stdout.flush()
for nr in dlls if free else []: free(nr._handle)
for f in copies:
    try: f.unlink()
    except OSError: pass          # the next run removes it
os._exit(3 if refused else 0)
