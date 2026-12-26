"""Second moments E[x x^T] of the input of every linear layer, on the emulated V1 path (operands rounded to E4M3,
weights as the base engine quantizes them), over the calibration frames. Takes the GPU lock one frame at a time.

    python collect.py <weights> <pairs-dir> <out.pt> [frames=48]
"""
import sys, time
import torch
import emu, frames

weights, root, out = sys.argv[1:4]
count = int(sys.argv[4]) if len(sys.argv) > 4 else 48
m = emu.Model(weights)
table = m.engine_weights()
hess = emu.Hessians()
start = time.time()
for i, path in enumerate(frames.paths(root, "calibrate", count)):
    with emu.gpu_lock():
        emu.forward(m, emu.Context(table, collect=hess), emu.load_frame(path))
    print(i, path.parent.name, "%.0f s" % (time.time() - start), flush=True)
torch.save({"h": {k: v.cpu() for k, v in hess.h.items()}, "n": hess.n, "frames": count}, out)
