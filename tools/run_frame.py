"""Run one real frame through the native engine (no history) and save input, output and a side-by-side image.

    python tools/run_frame.py <image> <out-dir> [--weights native/out/model_dwconv.fp16] [--width 1920 --height 1080]
                              [--intensity 0.5[,1.0,...]]

--intensity: output intensity (NR_INTENSITY, MODEL M4), one fresh engine per value; with several values
the outputs are <stem>_output_i<value>.png. Without it the flag is not set (intensity 1.0) and the names are as before.

Needs NumPy and Pillow. Set NR_ALLOW_NEWER_SM=1 on a GPU newer than SM75.
"""
import argparse
import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))
import smoke  # noqa: E402  (the engine's ctypes bindings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--dll", type=Path, default=ROOT / "native/out/compact_nr.dll")
    parser.add_argument("--weights", type=Path, default=ROOT / "native/out/model_dwconv.fp16")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--intensity", help="comma-separated output intensities (0 to 2); default: flag not set")
    args = parser.parse_args()
    intensities = [float(v) for v in args.intensity.split(",")] if args.intensity else [None]

    picture = Image.open(args.image).convert("RGB").resize((args.width, args.height), Image.LANCZOS)
    rgba = np.dstack((np.asarray(picture), np.full((args.height, args.width), 255, np.uint8))).copy()
    outputs = []

    nr, cu = smoke.native(args.dll), smoke.cuda()
    device, context, engine = C.c_int(), smoke.P(), smoke.P()
    smoke.check(cu.cuInit(0))
    smoke.check(cu.cuDeviceGet(C.byref(device), 0))
    smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device))
    smoke.check(cu.cuCtxSetCurrent(context))
    source, target = smoke.U64(), smoke.U64()
    try:
        smoke.check(cu.cuMemAlloc_v2(C.byref(source), rgba.nbytes))
        smoke.check(cu.cuMemAlloc_v2(C.byref(target), rgba.nbytes))
        smoke.check(cu.cuMemcpyHtoD_v2(source, rgba.ctypes.data, rgba.nbytes))
        # A fresh engine per intensity: every output is the engine's first frame (noise seed 1), so two intensities
        # differ by the intensity alone.
        for intensity in intensities:
            if nr.nr_create(str(args.weights.resolve()), 0, args.width, args.height, C.byref(engine)):
                raise RuntimeError(nr.nr_error().decode())
            frame = smoke.Frame(C.sizeof(smoke.Frame), 1, source.value, target.value, 0,
                                rgba.strides[0], rgba.strides[0], 0, 0, 0, 0.0, 0.0)
            if intensity is not None:
                frame.flags |= smoke.NR_INTENSITY
                frame.intensity = intensity
            if nr.nr_enqueue(engine, C.byref(frame)):
                raise RuntimeError(nr.nr_error().decode())
            smoke.check(cu.cuStreamSynchronize(nr.nr_stream(engine)))
            output = np.empty_like(rgba)
            smoke.check(cu.cuMemcpyDtoH_v2(output.ctypes.data, target, output.nbytes))
            outputs.append(output)
            nr.nr_destroy(engine)
            engine.value = None
    finally:
        if engine.value:
            nr.nr_destroy(engine)
        for ptr in (source, target):
            if ptr.value:
                cu.cuMemFree_v2(ptr)
        cu.cuCtxSetCurrent(None)
        cu.cuDevicePrimaryCtxRelease_v2(device)

    args.out.mkdir(parents=True, exist_ok=True)
    stem = args.image.parent.name + "_" + args.image.stem
    before = rgba[..., :3]
    Image.fromarray(before).save(args.out / f"{stem}_input.png")
    for intensity, output in zip(intensities, outputs):
        after = output[..., :3]
        tag = "" if len(intensities) == 1 else f"_i{intensity:g}"
        Image.fromarray(after).save(args.out / f"{stem}_output{tag}.png")
        half = args.width // 2
        split = np.concatenate((before[:, :half], after[:, half:]), axis=1)
        split[:, half - 1:half + 1] = 255
        Image.fromarray(split).save(args.out / f"{stem}_split{tag}.png")
        diff = np.abs(after.astype(np.int16) - before.astype(np.int16))
        print(f"{stem}{tag}: finite output, mean change {diff.mean():.2f} codes, max {diff.max()} codes, "
              f"output range {after.min()}..{after.max()}")


if __name__ == "__main__":
    main()
