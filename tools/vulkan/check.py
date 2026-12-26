"""The Vulkan backend against the CUDA engine's pictures (tools/vulkan/refs.py).

    sh tools/gpu.sh <python> tools/vulkan/check.py <refs folder> [--dll vulkan/out/nr_vulkan.dll] [--weights W] [--sets a,b]
                             [--frames 24] [--save folder] [--env A=1,B=2] [--bench 60] [--profile]

Per set: the mean squared error (0..1 scale) against the reference, mean and worst frame, the mean signed difference and the
largest one in 8-bit codes, and whether the history holds only numbers in [0, 1]. --bench: frames back to back on the last
set's engine, median and minimum of the time on the card. --profile: the time of every pass of the last frame.
"""
import argparse, os, statistics, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nrvk, refs  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("refs", type=Path)
    p.add_argument("--dll", type=Path, default=HERE / "vulkan/out/nr_vulkan.dll")
    p.add_argument("--main", type=Path, default=refs.main_tree())
    p.add_argument("--weights", type=Path)
    p.add_argument("--sets", default="six,seq-004102,seq-003135")
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--save", type=Path)
    p.add_argument("--env", default="")
    p.add_argument("--bench", type=int, default=0)
    p.add_argument("--profile", action="store_true")
    a = p.parse_args()
    for item in filter(None, a.env.split(",")):
        key, value = item.split("=", 1)
        os.environ[key] = value
    if a.profile:
        os.environ["NR_VK_PROFILE"] = "1"
    dll = nrvk.load(a.dll)
    weights = a.weights or a.main / "native/out/model_dwconv.fp16"
    for name in a.sets.split(","):
        engine, rows, times = None, [], []
        for i, (rgba, motion, scale, reset, fresh) in enumerate(refs.frames(name, a.main, a.frames)):
            rgba = np.ascontiguousarray(rgba)
            h, w = rgba.shape[:2]
            if fresh and engine:
                engine.close(); engine = None
            if not engine:
                guide = (w, h)
                engine = nrvk.Engine(dll, weights, w, h, guide)
            if motion is not None:
                motion = np.ascontiguousarray(motion, np.float32)
            out, ms = engine.frame(rgba, motion, scale, reset)
            times.append(ms)
            if a.save:
                (a.save / name).mkdir(parents=True, exist_ok=True)
                out.tofile(a.save / name / f"{i:03d}.rgba")
            target = a.refs / name / f"{i:03d}.rgba"
            if target.exists():
                d = out.astype(np.int16) - np.fromfile(target, np.uint8).reshape(h, w, 4)
                rgb = d[..., :3].astype(np.float32)
                rows.append((float(np.mean((rgb / 255) ** 2)), float(rgb.mean()), int(np.abs(d).max())))
                if d[..., 3].any():
                    print("ALPHA CHANGED")
        print(f"{name}: {engine.path}; {len(times)} frames, median {statistics.median(times):.2f} ms on the card; history "
              f"{'fine' if dll.nr_vk_history_ok(engine.handle) else 'NOT A NUMBER OR OUT OF RANGE'}")
        if rows:
            mse = [r[0] for r in rows]
            print(f"  MSE mean {np.mean(mse):.2e} worst {max(mse):.2e} (frame {int(np.argmax(mse))}), signed {np.mean([r[1] for r in rows]):+.3f} codes, "
                  f"largest difference {max(r[2] for r in rows)} codes")
    if a.bench:
        t = engine.bench(a.bench)
        print(f"  bench {a.bench} frames: median {statistics.median(t):.2f} ms, minimum {min(t):.2f} ms")
    if a.profile:
        lines = [x.split("\t") for x in nrvk.text(dll.nr_vk_profile, engine.handle).splitlines()]
        total = sum(float(ms) for _, ms in lines)
        groups = {}
        for label, ms in lines:
            shader = label.split("|")[1]
            groups[shader] = groups.get(shader, 0.0) + float(ms)
        for label, ms in lines:
            print(f"  {float(ms):8.3f}  {label}")
        print(f"  {total:8.3f}  sum")
        for shader, ms in sorted(groups.items(), key=lambda x: -x[1]):
            print(f"  {ms:8.3f}  {shader}")
    engine.close()
    if dll.nr_vk_validation():
        print("VALIDATION MESSAGES:", dll.nr_vk_validation())


if __name__ == "__main__":
    main()
