"""The ten frames a size of contract.py (motion, history, intensity, live parameters, padded pitches, random alpha) through
one DLL, kept as pictures, and two such runs compared by distance: for a path that is right without being the same bytes
(NR_PTX: nr-dropin's kernels sum in another order).
  sh tools/gpu.sh python tools/quality/close.py run <dll> <out.npz> <WxH> ...     (switches from the environment; it does not take the GPU lock itself)
  python tools/quality/close.py compare <a.npz> <b.npz>           per size and frame: largest difference in 8-bit codes, MSE in units of 1.0
The frames, the calls and their order are contract.py's."""
import ctypes as C, os, sys
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]
if sys.argv[1] == "compare":
    a, b = (np.load(p) for p in sys.argv[2:4])
    worst = 0
    for size in a.files:
        d = a[size].astype(np.int32) - b[size].astype(np.int32)
        per = [(int(np.abs(f).max()), float((f.astype(np.float64) ** 2).mean()) / 255 ** 2, float((f != 0).mean())) for f in d]
        worst = max(worst, max(p[0] for p in per))
        print(size, "largest difference per frame (codes):", " ".join(str(p[0]) for p in per), "| MSE:", " ".join(f"{p[1]:.1e}" for p in per),
              "| values that differ: %.2f %%" % (100 * np.mean([p[2] for p in per])))
    print("largest difference:", worst, "codes")
    sys.exit()
sys.path.insert(0, str(R / "native"))
import smoke
class Params(C.Structure):
    _fields_ = [("size", C.c_uint32), ("auto_mask", C.c_uint32)] + [(n, C.c_float) for n in ("style", "tone", "structure", "skin", "noise", "blend", "main", "full")] + [("skip", C.c_float * 5)]
dll, out, sizes = Path(sys.argv[2]), sys.argv[3], [tuple(map(int, s.split("x"))) for s in sys.argv[4:]]
os.environ.setdefault("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5")
with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")), os.add_dll_directory(str(R / "native/out")):
    nr, cu = smoke.native(dll), smoke.cuda()
nr.nr_set_params.argtypes, nr.nr_set_params.restype = [smoke.P, C.POINTER(Params)], C.c_int
def frames(W, H):
    rng = np.random.default_rng(7); y, x = np.mgrid[0:H, 0:W].astype(np.float32); made = []
    for i in range(10):
        p = W * 4 + 256 if i >= 5 else W * 4; a = np.zeros((H, p), np.uint8); v = np.empty((H, W, 4), np.float32); t = 0.2 * i
        for c in range(3): v[..., c] = 128 + 90 * np.sin(x / (17 + 9 * c) + t) * np.cos(y / (23 + 5 * c)) + rng.normal(0, 12, (H, W))
        v[..., 3] = rng.integers(0, 256, (H, W)); a[:, :W * 4] = np.clip(v, 0, 255).astype(np.uint8).reshape(H, W * 4)
        mw, mh = (W, H) if i == 9 else ((W + 1) // 2, (H + 1) // 2)
        m = np.zeros((mh, mw, 2), np.float32); m[..., 0], m[..., 1] = 1.25, -0.6
        if i in (2, 4, 6, 9): m += rng.normal(0, 40, m.shape).astype(np.float32); m[: mh // 8] += 3 * W
        made.append((a, p, m))
    return made
device, context, ready = C.c_int(), smoke.P(), False
def run(W, H, made):
    global ready
    if not ready:
        smoke.check(cu.cuInit(0)); smoke.check(cu.cuDeviceGet(C.byref(device), 0))
        smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(cu.cuCtxSetCurrent(context)); ready = True
    engine = smoke.P(); hashes = []; ptrs = []
    if nr.nr_create(str(R / "native/out/model_dwconv.fp16"), 0, W, H, C.byref(engine)): raise RuntimeError(nr.nr_error().decode())
    stream = nr.nr_stream(engine); size = (W * 4 + 256) * H
    for n in (size, size, W * H * 8):
        p = smoke.U64(); smoke.check(cu.cuMemAlloc_v2(C.byref(p), n)); ptrs.append(p)
    source, target, motion = ptrs
    params = Params(C.sizeof(Params), 1, 3.0, 0.5, 0.5, 0.8, 0.5, 0.7, 0.9, 0.8, (C.c_float * 5)(0.7, 0.8, 0.9, 1.1, 1.2))
    for i, (a, p, m) in enumerate(made):
        smoke.check(cu.cuMemcpyHtoD_v2(source, a.ctypes.data, a.nbytes)); smoke.check(cu.cuMemcpyHtoD_v2(motion, m.ctypes.data, m.nbytes))
        smoke.check(cu.cuCtxSynchronize())   # the copy may still be on its way when cuMemcpyHtoD returns, and the engine runs on another stream
        mh, mw = m.shape[:2]
        f = smoke.Frame(C.sizeof(smoke.Frame), [1, 2, 2, 6, 2, 2, 6, 0, 3, 2][i], source.value, target.value, motion.value, p, p, mw, mh, mw * 8, 1 / W, 1 / H)
        f.intensity = 0.5 if i == 3 else 1.5
        if i == 4 and nr.nr_set_params(engine, C.byref(params)): raise RuntimeError(nr.nr_error().decode())
        if i == 6: nr.nr_set_params(engine, None)
        if nr.nr_enqueue(engine, C.byref(f)): raise RuntimeError(nr.nr_error().decode())
        smoke.check(cu.cuStreamSynchronize(stream)); o = np.empty_like(a)
        smoke.check(cu.cuMemcpyDtoH_v2(o.ctypes.data, target, o.nbytes)); hashes.append(o[:, :W * 4].reshape(H, W, 4)[..., :3].copy())
    nr.nr_destroy(engine)
    for q in ptrs: smoke.check(cu.cuMemFree_v2(q))
    return np.stack(hashes)
result = {}
for W, H in sizes:
    made = frames(W, H)
    result[f"{W}x{H}"] = run(W, H, made)
np.savez(out, **result)
