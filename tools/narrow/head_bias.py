"""The constant of the narrow network's head, set again when the weights beside it change (round 5). The FP8 path hands `last` a state that is
off by a mean per picture; round 4 moved the head's target by one constant per colour, measured against the model of that day
(docs/reports/round4/prune.md, section 3). This measures what is left against today's FP16 path on calibration pairs with history (never a
gate picture: tools/qcal/frames.py, "calibrate") and solves the head with the constant moved by it. Nothing else of the file changes.

    python tools/narrow/head_bias.py inputs  <pairs folder> <inputs.npz> [pairs=24]                       no GPU
    sh tools/gpu.sh python tools/narrow/head_bias.py measure <engine.dll> <model.fp16> <x.narrow> <inputs.npz> <bias.json>
    python tools/narrow/head_bias.py apply   <round 4 folder: swarm/r4/prune> <x.narrow.pt> <moments.pt> <bias.json>[,<bias.json>...] <out.narrow>   no GPU"""
import ctypes as C, json, os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
W, H = 1920, 1080


def load_pair(folder):
    from PIL import Image
    pictures = [np.asarray(Image.open(folder / n).convert("RGB").resize((W, H), Image.LANCZOS)) for n in ("prev.jpg", "curr.jpg")]
    motion = np.load(folder / "motion.npy").astype(np.float32).reshape(H, 2, W, 2, 2).mean((1, 3))      # in pixels of 3840x2160
    return (*(np.dstack([p, np.full((H, W), 255, np.uint8)]) for p in pictures), motion.astype(np.float16))


def inputs(root, out, count=24):
    sys.path.insert(0, str(ROOT / "tools" / "qcal"))
    import frames
    folders = [p.parent for p in frames.paths(Path(root), "calibrate", int(count))]
    with ThreadPoolExecutor(6) as pool: loaded = list(pool.map(load_pair, folders))
    np.savez(out, before=np.stack([p[0] for p in loaded]), now=np.stack([p[1] for p in loaded]), motion=np.stack([p[2] for p in loaded]))
    print(len(folders), "pairs")


def run(smoke, cu, dll, env, model, data):
    """The second frame (with history) of every pair. The DLL reads its switches when it is loaded: a private copy per setting."""
    copy = dll.with_name(f"_bias_{os.getpid()}_{len(env)}_{abs(hash(tuple(env.items())))}.dll"); shutil.copyfile(dll, copy)
    os.environ.update(env)
    try: nr = smoke.native(copy)
    finally:
        for k in env: os.environ.pop(k, None)
    ok, engine, out = smoke.check, smoke.P(), []
    if nr.nr_create(str(model), 0, W, H, C.byref(engine)): raise RuntimeError(nr.nr_error().decode())
    def memory(n): p = smoke.U64(); ok(cu.cuMemAlloc_v2(C.byref(p), n)); return p
    before, now, target, motion = memory(W * H * 4), memory(W * H * 4), memory(W * H * 4), memory(W * H * 8)
    picture = np.empty((H, W, 4), np.uint8)
    for a, b, m in zip(data["before"], data["now"], data["motion"]):
        m = np.ascontiguousarray(m.astype(np.float32))
        for p, v in ((before, a), (now, b), (motion, m)): v = np.ascontiguousarray(v); ok(cu.cuMemcpyHtoD_v2(p, v.ctypes.data, v.nbytes))
        for history in (False, True):
            f = smoke.Frame(C.sizeof(smoke.Frame), smoke.NR_MOTION if history else smoke.NR_RESET, (now if history else before).value, target.value, 0, W * 4, W * 4, 0, 0, 0, 0.0, 0.0, 0.0)
            if history:
                f.motion_xy, f.motion_width, f.motion_height, f.motion_pitch = motion.value, W, H, W * 8
                f.motion_scale_x, f.motion_scale_y = 1 / 3840, 1 / 2160
            if nr.nr_enqueue(engine, C.byref(f)): raise RuntimeError(nr.nr_error().decode())
        ok(cu.cuStreamSynchronize(nr.nr_stream(engine)))
        ok(cu.cuMemcpyDtoH_v2(picture.ctypes.data, target, picture.nbytes)); out.append(picture[..., :3].copy())
    nr.nr_destroy(engine)
    for p in (before, now, target, motion): cu.cuMemFree_v2(p)
    return np.stack(out).astype(np.int16)


def measure(dll, model, narrow, data, out):
    sys.path.insert(0, str(ROOT / "native"))
    import smoke
    os.environ.setdefault("CUDA_PATH", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"); os.environ.update(NR_LOG="0")
    data = dict(np.load(data)); dll, cu = Path(dll).resolve(), smoke.cuda()
    for old in dll.parent.glob("_bias_*.dll"):
        try: old.unlink()
        except OSError: pass
    device, context = C.c_int(), smoke.P(); ok = smoke.check
    ok(cu.cuInit(0)); ok(cu.cuDeviceGet(C.byref(device), 0)); ok(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); ok(cu.cuCtxSetCurrent(context))
    with os.add_dll_directory(str(Path(os.environ["CUDA_PATH"]) / "bin")), os.add_dll_directory(str(dll.parent)):
        got = {n: run(smoke, cu, dll, e, Path(model).resolve(), data) for n, e in
               (("fp16", {"NR_FP16": "1", "NR_NARROW": "0"}), ("base", {"NR_NARROW": "0"}), ("narrow", {"NR_NARROW": str(Path(narrow).resolve())}))}
    luma = (data["now"][..., :3] @ np.array([.299, .587, .114])); bins = np.digitize(luma, (32, 64, 128))
    result = {}
    for name in ("base", "narrow"):
        d = (got[name] - got["fp16"]).astype(np.float32)
        result[name] = [float(v) for v in d.mean((0, 1, 2))]
        pictures = d.mean((1, 2, 3))
        print(f"{name:7s} MSE {float((d ** 2).mean()) / 65025:.2e}  mean per colour {' '.join('%+.2f' % v for v in result[name])}  rms of the pictures' means "
              f"{float((pictures ** 2).mean()) ** .5:.2f}  luma bins {' '.join('%+.2f' % d[bins == k].mean() for k in range(4))}")
    Path(out).write_text(json.dumps(result))


def apply(folder, saved, moments, bias, out):
    folder = Path(folder).resolve(); saved, moments, out = (Path(p).resolve() for p in (saved, moments, out))
    move = np.sum([json.loads(Path(b).read_text())["narrow"] for b in bias.split(",")], 0)                # narrow - FP16, codes
    sys.dont_write_bytecode = True; sys.path.insert(0, str(folder)); os.chdir(folder)                     # epilogue.py, late_round.py: read only
    import torch, __main__, late_round, epilogue
    from common import emu
    __main__.LateRounded = late_round.LateRounded
    S = torch.load(moments); M, kinds = S["moments"], S["kinds"]
    _, c = epilogue.solve(M, kinds, 0.0)
    c = c.clone(); c[:3] -= torch.tensor(move / 127.5)
    print("constant, codes:", [round(float(v) * 127.5, 2) for v in c[:3]])
    T = torch.zeros(57, 32, dtype=torch.float64); T[1:17, :16] = torch.eye(16); T[17:33, 16:] = torch.eye(16); T[33:49, 16:] = torch.eye(16) / 16
    A = M.sum((0, 1)); h = T.t() @ A @ T; h.diagonal().mul_(1 + 1e-7)
    P = torch.linalg.solve(h, T.t() @ A[:, 49:53] + (T.t() @ A[:, 0])[:, None] * c).t()
    data = torch.load(saved, map_location="cpu", weights_only=False); r, q = data["late"], emu.e4m3
    P = torch.cat((P, P[:, 16:] / 16), 1); e = late_round.exponent(P.float()); w = P.float() * 2.0 ** e; a = q(w); b = q(w - a)
    r.b["last"]["P"], r.b["last"]["P_codes"], r.scale["last.P"] = (a + b) / 2.0 ** e, torch.cat((a, b), 0), 2.0 ** -e
    late_round.append("work/a.narrow", str(out), r)
    torch.save(data, str(out) + ".pt")


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in ("inputs", "measure", "apply"): sys.exit(__doc__)
    globals()[sys.argv[1]](*sys.argv[2:])
