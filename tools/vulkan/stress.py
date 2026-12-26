"""What a player does to the Vulkan backend and a picture comparison does not show.

    sh tools/gpu.sh <python> tools/vulkan/stress.py [--dll D] [--weights W] [--main <main tree>] [--only sizes,params,live,cycle]

  sizes   every size of a list, odd ones too: two frames with motion, the picture against the CUDA engine's (FP16)
  params  the run-time parameters and the intensity (MODEL M9, M4), each against the CUDA engine with the same values
  live    parameters changed and taken back while running give the pictures of an engine that never saw them; a reset gives the
          first frame of history again; vectors that are not numbers, or point outside, fall back to no history
  cycle   engines made and released: the memory of the process and of the card at the end is that of the second cycle
NR_VK_PATH and the other switches choose the path as everywhere. Exit code 1 when a check fails.
"""
import argparse, ctypes as C, os, subprocess, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nrvk, refs  # noqa: E402

FP8 = os.environ.get("NR_VK_PATH", "").startswith("matrix8")
LIMIT = 1e-3 if FP8 else 1e-5
failed = []


def picture(root, w, h):
    from PIL import Image
    image = Image.open(root / "pair_000000001950" / "pair_000000024900" / "curr.jpg").convert("RGB").resize((w, h), Image.LANCZOS)
    return np.ascontiguousarray(np.dstack((np.asarray(image), np.full((h, w), 200, np.uint8))))


class Cuda:
    """The CUDA engine's FP16 path on host pictures."""
    def __init__(self, root):
        os.environ["NR_FP16"] = "1"
        os.environ["NR_ALLOW_NEWER_SM"] = "1"
        os.environ["NR_LOG"] = "0"
        sys.path.insert(0, str(root / "native"))
        import smoke
        self.s, self.root = smoke, root
        self.nr, self.cu = smoke.native(root / "native/out/compact_nr.dll"), smoke.cuda()
        self.nr.nr_set_params.argtypes = [C.c_void_p, C.POINTER(nrvk.Params)]
        device, context = C.c_int(), smoke.P()
        smoke.check(self.cu.cuInit(0)); smoke.check(self.cu.cuDeviceGet(C.byref(device), 0))
        smoke.check(self.cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(self.cu.cuCtxSetCurrent(context))

    def run(self, frames, weights, params=None, intensity=None):
        s, cu, engine, out, held = self.s, self.cu, self.s.P(), [], []
        h, w = frames[0][0].shape[:2]
        if self.nr.nr_create(str(weights), 0, w, h, C.byref(engine)):
            raise RuntimeError(self.nr.nr_error().decode())
        def card(size):
            p = s.U64(); s.check(cu.cuMemAlloc_v2(C.byref(p), size)); held.append(p); return p
        a, b, m = card(w * h * 4), card(w * h * 4), card(w * h * 8 + 64)
        if params is not None and self.nr.nr_set_params(engine, C.byref(params)):
            raise RuntimeError(self.nr.nr_error().decode())
        for rgba, motion, scale in frames:
            s.check(cu.cuMemcpyHtoD_v2(a, rgba.ctypes.data, rgba.nbytes))
            f = s.Frame(C.sizeof(s.Frame), 0, a.value, b.value, 0, w * 4, w * 4, 0, 0, 0, 0.0, 0.0)
            if motion is not None:
                s.check(cu.cuMemcpyHtoD_v2(m, motion.ctypes.data, motion.nbytes))
                f.flags, f.motion_xy, f.motion_width, f.motion_height, f.motion_pitch = 2, m.value, motion.shape[1], motion.shape[0], motion.shape[1] * 8
                f.motion_scale_x, f.motion_scale_y = scale
            if intensity is not None:
                f.flags |= 4; f.intensity = intensity
            s.check(cu.cuCtxSynchronize())
            if self.nr.nr_enqueue(engine, C.byref(f)):
                raise RuntimeError(self.nr.nr_error().decode())
            s.check(cu.cuStreamSynchronize(self.nr.nr_stream(engine)))
            o = np.empty_like(rgba); s.check(cu.cuMemcpyDtoH_v2(o.ctypes.data, b, o.nbytes)); out.append(o)
        self.nr.nr_destroy(engine)
        for p in held: s.check(cu.cuMemFree_v2(p))
        return out


def vulkan(dll, weights, frames, params=None, intensity=None):
    h, w = frames[0][0].shape[:2]
    e = nrvk.Engine(dll, weights, w, h, (w, h))
    if params is not None: e.params(**params)
    out = [e.frame(rgba, motion, scale, intensity=intensity)[0] for rgba, motion, scale in frames]
    fine = dll.nr_vk_history_ok(e.handle)
    e.close()
    return out, fine


def moving(rgba):
    h, w = rgba.shape[:2]
    field = np.empty(((h + 1) // 2, (w + 1) // 2, 2), np.float32)
    field[..., 0], field[..., 1] = 3.25, -1.5
    return [(rgba, None, (0, 0)), (np.ascontiguousarray(np.roll(rgba, 3, axis=1)), field, (-1 / w, -1 / h))]


def say(name, a, b, fine=1, limit=LIMIT):
    worst = max(float(np.mean(((x[..., :3].astype(np.float32) - y[..., :3]) / 255) ** 2)) for x, y in zip(a, b))
    most = max(int(np.abs(x.astype(int) - y).max()) for x, y in zip(a, b))
    good = worst <= limit and fine and all((x[..., 3] == y[..., 3]).all() for x, y in zip(a, b))
    if not good: failed.append(name)
    print(f"  {'ok  ' if good else 'FAIL'} {name}: MSE {worst:.1e}, at most {most} codes{'' if fine else ', HISTORY BAD'}", flush=True)


def card_memory():
    run = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(run.stdout.split()[0]) if run.returncode == 0 else 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dll", type=Path, default=HERE / "vulkan/out/nr_vulkan.dll")
    p.add_argument("--main", type=Path, default=refs.main_tree())
    p.add_argument("--weights", type=Path)
    p.add_argument("--only", default="sizes,params,live,cycle")
    p.add_argument("--sizes", default="64x64,65x67,320x200,333x217,640x360,853x480,1001x777,1366x768,1600x900,1920x1200,2560x1080,2560x1440")
    a = p.parse_args()
    weights = a.weights or a.main / "native/out/model_dwconv.fp16"
    dll = nrvk.load(a.dll)
    want = a.only.split(",")
    cuda = Cuda(a.main) if "sizes" in want or "params" in want else None
    if "sizes" in want:
        for size in a.sizes.split(","):
            w, h = map(int, size.split("x"))
            frames = moving(picture(a.main, w, h))
            out, fine = vulkan(dll, weights, frames)
            say(size, out, cuda.run(frames, weights), fine)
    if "params" in want:
        frames = moving(picture(a.main, 960, 540))
        for name, values, intensity in (("defaults", {}, None), ("intensity 0", {}, 0.0), ("intensity 1.25", {}, 1.25), ("intensity 2", {}, 2.0), ("style 0, tone 0.3", dict(style=0, tone=0.3), None),
                                        ("structure 0.5, skin 1.5", dict(structure=0.5, skin=1.5), None), ("no mask, structure 2", dict(auto_mask=0, structure=2), None),
                                        ("noise 0.5, blend 0", dict(noise=0.5, blend=0), None), ("blend 2", dict(blend=2), None), ("gains", dict(main_gain=0.85, full_skip=1.3, skip=(0.7, 0.7, 1.2, 0.9, 1.1)), None)):
            c = nrvk.Params(C.sizeof(nrvk.Params), 1, 2, 1, 1, -1, 1, 1, 1, 1, (C.c_float * 5)(1, 1, 1, 1, 1))
            for key, value in values.items(): setattr(c, key, (C.c_float * 5)(*value) if key == "skip" else value)
            out, fine = vulkan(dll, weights, frames, values, intensity)
            say(name, out, cuda.run(frames, weights, c, intensity), fine)
    if "live" in want:
        rgba = picture(a.main, 640, 360)
        still, motion = moving(rgba)
        e = nrvk.Engine(dll, weights, 640, 360, (640, 360)); q = nrvk.Engine(dll, weights, 640, 360, (640, 360))
        for i in range(6):      # e: parameters on for the frames 2 and 3, then off again, both with a reset at 4
            if i == 2: e.params(style=0, main_gain=0.5, skip=(0.5,) * 5)
            if i == 4: e.params()
            x, _ = e.frame(motion[0], motion[1], motion[2], reset=i == 4); y, _ = q.frame(motion[0], motion[1], motion[2], reset=i == 4)
            if i in (0, 1, 4, 5): say(f"parameters taken back, frame {i}", [x], [y], limit=0)
            elif np.array_equal(x, y): failed.append("parameters without effect")
        for name, value in (("vectors that are not numbers", np.nan), ("infinite vectors", np.inf), ("vectors that point outside", 1e6)):
            field = np.full_like(motion[1], value)
            x, _ = e.frame(rgba, field, (1.0, 1.0)); y, _ = q.frame(rgba, None)
            say(name, [x], [y], dll.nr_vk_history_ok(e.handle), limit=0)
        e.close(); q.close()
    if "cycle" in want:
        import ctypes.wintypes as W
        class Counters(C.Structure):
            _fields_ = [("cb", W.DWORD), ("faults", W.DWORD)] + [(f"v{i}", C.c_size_t) for i in range(9)]
        def private():
            c = Counters(C.sizeof(Counters))
            C.windll.kernel32.GetCurrentProcess.restype = C.c_void_p
            C.windll.kernel32.K32GetProcessMemoryInfo(C.c_void_p(C.windll.kernel32.GetCurrentProcess()), C.byref(c), c.cb)
            return c.v8 >> 20
        frames, seen = moving(picture(a.main, 640, 360)), []
        for i in range(12):
            out, _ = vulkan(dll, weights, frames)
            seen.append((private(), card_memory()))
        print("  process MiB, card MiB after each release:", seen)
        if seen[-1][0] > seen[1][0] + 60 or seen[-1][1] > seen[1][1] + 300: failed.append("memory grows")
    if dll.nr_vk_validation(): failed.append(f"{dll.nr_vk_validation()} validation messages")
    print("FAILED: " + ", ".join(failed) if failed else "all fine")
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
