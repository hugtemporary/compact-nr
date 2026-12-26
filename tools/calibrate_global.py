"""Feed calibration frames through one engine with NR_STATS=1 and NR_GLOBAL_CALIB_OUT set.

    NR_STATS=1 NR_GLOBAL_CALIB_OUT=<file> python tools/calibrate_global.py --dll <dll> --weights <fp16> <image>...
"""
import argparse, ctypes as C, sys
from pathlib import Path
import numpy as np
from PIL import Image
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
import smoke  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--dll", type=Path, required=True)
parser.add_argument("--weights", type=Path, required=True)
parser.add_argument("images", nargs="+", type=Path)
args = parser.parse_args()
W, H = 1920, 1080
nr, cu = smoke.native(args.dll), smoke.cuda()
device, context, engine = C.c_int(), smoke.P(), smoke.P()
smoke.check(cu.cuInit(0)); smoke.check(cu.cuDeviceGet(C.byref(device), 0))
smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(cu.cuCtxSetCurrent(context))
if nr.nr_create(str(args.weights.resolve()), 0, W, H, C.byref(engine)):
    raise RuntimeError(nr.nr_error().decode())
source, target = smoke.U64(), smoke.U64()
smoke.check(cu.cuMemAlloc_v2(C.byref(source), W * H * 4)); smoke.check(cu.cuMemAlloc_v2(C.byref(target), W * H * 4))
for image in args.images:
    picture = Image.open(image).convert("RGB").resize((W, H), Image.LANCZOS)
    rgba = np.dstack((np.asarray(picture), np.full((H, W), 255, np.uint8))).copy()
    smoke.check(cu.cuMemcpyHtoD_v2(source, rgba.ctypes.data, rgba.nbytes))
    frame = smoke.Frame(C.sizeof(smoke.Frame), 1, source.value, target.value, 0, rgba.strides[0], rgba.strides[0], 0, 0, 0, 0.0, 0.0)
    if nr.nr_enqueue(engine, C.byref(frame)):
        raise RuntimeError(nr.nr_error().decode())
    smoke.check(cu.cuStreamSynchronize(nr.nr_stream(engine)))
nr.nr_destroy(engine)
print("calibrated on", len(args.images), "frames")
