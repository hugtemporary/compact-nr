"""Reference pictures for the Vulkan backend: the CUDA engine's own output, kept as files.

    sh tools/gpu.sh <python> tools/vulkan/refs.py <out folder> [--fp8] [--weights W] [--dll D]
                             [--main <main tree>] [--sets six,seq-004102,...] [--frames 24]

What it runs is the quality gate's protocol (docs/quality-gate.md): the six still frames, each on a fresh engine
(noise seed 1, no history); the in-game sequences with history, frame 0 a reset; the six frames at other sizes on one
engine. The engine runs its FP16 path (NR_FP16=1), or its FP8 path with --fp8. Outputs: <out>/<set>/<n>.rgba.
tools/vulkan/check.py runs the Vulkan backend on the same inputs and compares.

The engine DLL, the weights and the captures are untracked and live in the main working tree: --main names it
(default: the parent of the common git folder).
"""
import argparse, ctypes as C, os, subprocess, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[2]
SIX = ("000000001950", "000000024900", "000000047250", "000000070650", "000000093600", "000000116850")
SIZES = {"six": (1920, 1080), "six-720": (1280, 720), "six-1440": (2560, 1440), "six-1366": (1366, 768), "six-540": (960, 540),
         "six-small": (333, 217), "six-2160": (3840, 2160)}


def main_tree():
    common = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--path-format=absolute", "--git-common-dir"],
                            capture_output=True, text=True).stdout.strip()
    return Path(common).parent


def frames(name, root, limit):
    """Yields (rgba, motion or None, scale, reset, fresh engine) of a set."""
    if name.startswith("seq"):
        sys.path.insert(0, str(HERE / "tools" / "replay"))
        import seqio
        seq = seqio.Sequence(root / "native/out/seq" / name)
        for i in range(min(limit, len(seq))):
            yield seq.picture(i), None if i == 0 else seq.motion(i), seq.scale(i), i == 0, i == 0
        return
    from PIL import Image
    w, h = SIZES[name]
    for i, n in enumerate(SIX):
        image = Image.open(root / "pair_000000001950" / f"pair_{n}" / "curr.jpg").convert("RGB").resize((w, h), Image.LANCZOS)
        yield np.dstack((np.asarray(image), np.full((h, w), 255, np.uint8))), None, (0.0, 0.0), True, name == "six" or i == 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--main", type=Path, default=main_tree())
    p.add_argument("--dll", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--sets", default="six,seq-004102,seq-003135")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--env", default="", help="more engine switches, A=1,B=2 (NR_RESOLUTION=half)")
    a = p.parse_args()
    root = a.main
    dll = a.dll or root / "native/out/compact_nr.dll"
    weights = a.weights or root / "native/out/model_dwconv.fp16"
    for key in [k for k in os.environ if k.startswith("NR_")]:
        del os.environ[key]
    os.environ["NR_ALLOW_NEWER_SM"] = "1"
    if not a.fp8:
        os.environ["NR_FP16"] = "1"
    os.environ.update(item.split("=", 1) for item in a.env.split(",") if item)
    sys.path.insert(0, str(root / "native"))
    import smoke
    nr, cu = smoke.native(dll), smoke.cuda()
    device, context = C.c_int(), smoke.P()
    smoke.check(cu.cuInit(0)); smoke.check(cu.cuDeviceGet(C.byref(device), 0))
    smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(cu.cuCtxSetCurrent(context))
    for name in a.sets.split(","):
        (a.out / name).mkdir(parents=True, exist_ok=True)
        engine, buffers = smoke.P(), []
        for i, (rgba, motion, scale, reset, fresh) in enumerate(frames(name, root, a.frames)):
            rgba = np.ascontiguousarray(rgba)
            h, w = rgba.shape[:2]
            if fresh and engine.value:
                nr.nr_destroy(engine); engine = smoke.P()
            if not engine.value and nr.nr_create(str(weights), 0, w, h, C.byref(engine)):
                raise SystemExit(nr.nr_error().decode())
            if not buffers:
                for size in (rgba.nbytes, rgba.nbytes, max(rgba.nbytes, 0 if motion is None else motion.nbytes) * 2):
                    ptr = smoke.U64(); smoke.check(cu.cuMemAlloc_v2(C.byref(ptr), size)); buffers.append(ptr)
            smoke.check(cu.cuMemcpyHtoD_v2(buffers[0], rgba.ctypes.data, rgba.nbytes))
            frame = smoke.Frame(C.sizeof(smoke.Frame), 1 if reset else 0, buffers[0].value, buffers[1].value, 0, w * 4, w * 4, 0, 0, 0, 0.0, 0.0)
            if motion is not None:
                motion = np.ascontiguousarray(motion, np.float32)
                smoke.check(cu.cuMemcpyHtoD_v2(buffers[2], motion.ctypes.data, motion.nbytes))
                frame.flags |= 2; frame.motion_xy = buffers[2].value
                frame.motion_height, frame.motion_width = motion.shape[:2]
                frame.motion_pitch = motion.shape[1] * 8
                frame.motion_scale_x, frame.motion_scale_y = scale
            smoke.check(cu.cuCtxSynchronize())
            if nr.nr_enqueue(engine, C.byref(frame)):
                raise SystemExit(nr.nr_error().decode())
            smoke.check(cu.cuStreamSynchronize(nr.nr_stream(engine)))
            out = np.empty_like(rgba)
            smoke.check(cu.cuMemcpyDtoH_v2(out.ctypes.data, buffers[1], out.nbytes))
            out.tofile(a.out / name / f"{i:03d}.rgba")
        if engine.value:
            nr.nr_destroy(engine)
        for ptr in buffers:
            smoke.check(cu.cuMemFree_v2(ptr))
        print(name, i + 1, "frames")


if __name__ == "__main__":
    main()
