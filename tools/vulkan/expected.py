"""vulkan/test/expected.inc: the mean colours the testers' program compares the plain path with (vulkan/test/card_test.cpp).

    vulkan_card_test.exe --scene <folder>                                        its four frames as files
    sh tools/gpu.sh <python> tools/vulkan/expected.py <folder> [--main <main tree>]

Runs them through the CUDA engine's FP16 path with the test's motion and writes the last picture's means over 16 x 9 tiles, in
hundredths of a code. To be redone when the scene or the released weights change.
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import refs, stress  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("folder", type=Path)
p.add_argument("--main", type=Path, default=refs.main_tree())
p.add_argument("--weights", type=Path)
a = p.parse_args()
field = np.array([[[-4.0, 0.0]]], np.float32)
frames = [(np.fromfile(a.folder / f"{i}.rgba", np.uint8).reshape(1080, 1920, 4), field if i else None, (-1 / 1920, 1 / 1080)) for i in range(4)]
out = stress.Cuda(a.main).run(frames, a.weights or a.main / "native/out/model_dwconv.fp16")[-1]
means = out[..., :3].reshape(9, 120, 16, 120, 3).mean(axis=(1, 3)).reshape(-1)
text = "// Written by tools/vulkan/expected.py.\nstatic const int expected[432] = {\n"
values = [str(int(round(v * 100))) for v in means]
text += "".join("    " + ", ".join(values[i:i + 24]) + ",\n" for i in range(0, 432, 24)) + "};\n"
(refs.HERE / "vulkan/test/expected.inc").write_text(text, newline="\n")
