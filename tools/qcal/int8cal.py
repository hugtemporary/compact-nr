"""Scales of the INT8 path (QUANTIZATION Q6): writes <weights>.i8cal, which native/int8.cuh reads.

    python tools/qcal/int8cal.py <weights.fp16> <pairs-dir> [frames=32] [out] [stage=room,...]

For every product of the network, the step of each input channel of its s8 activation operand (value = step * code, -127..127): the
largest value the channel took on the calibration frames (frames.py, floating-point network) times ROOM, over 127. The room is for
pictures unlike them: on the two in-game sequences of the gate, clipping at the peak or below it made nearly all of the error of the
global blocks (MSE 4.6e-5 at 1 times the peak, 5.3e-6 at 3 times; docs/measurements/2026-12-27.md), the coarser step next to none.
"512=2,32 full=1" on the command line: other rooms for these stages (names: `stage` of the probe, or the ones ROOM adds).
Only scales are calibrated. The weights are not in the file: the engine rounds the ones it loads, so the file belongs to a
network and not to one rounding of it. Windows of 960x576 at native scale, one frame, no history, as the probe
tools/probes/int8_error.py, whose table says what the picture loses. Takes the card's lock itself, in holds of 30 s.

File: "CNRI8C1\\0", u32 count, then per product u32 length, name, u32 channels, f32 step[channels]. Keys: the name of the weight,
"<block>.q", ".k", ".v" for the attention's operands, "<block>.weights" for its weights (u8, 0..255, one step).
"""
import struct
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "probes")]
import emu
import frames
from int8_error import Int8, stage

ROOM = {"1024": 3.0, "512": 2.0, "256": 2.0, "128": 2.0, "64": 1.4, "32 half": 2.0, "32 full": 2.0, "resample": 2.0, "ends": 2.0,
        "down.0.weight": 1.2}   # one product: the 64-channel level's pooled operand, whose rounding (not clipping) makes that level's error


@torch.no_grad()
def main():
    weights, root = Path(sys.argv[1]), sys.argv[2]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 32
    out = Path(sys.argv[4]) if len(sys.argv) > 4 else weights.with_name(weights.name + ".i8cal")
    room = dict(ROOM)
    for item in sys.argv[5].split(",") if len(sys.argv) > 5 else ():
        name, _, value = item.partition("=")
        assert name in room, name
        room[name] = float(value)
    torch.manual_seed(1)
    torch.cuda.set_per_process_memory_fraction(0.62)
    crops = [emu.calibration_crop(path, i, False, "cpu") for i, path in enumerate(frames.paths(root, "calibrate", count))]
    peaks, model = {}, None

    class Sampler(Int8):
        def operand(self, key, x):
            flat = x.reshape(-1, x.shape[-1])
            top = (flat.reshape(-1, 1) if key.endswith(".weights") else flat).abs().amax(0)
            peaks[key] = torch.maximum(peaks[key], top) if key in peaks else top
            return x

    at = 0
    while at < len(crops):
        with emu.gpu_lock():
            start = time.time()
            model = model or emu.Model(str(weights))
            while at < len(crops) and time.time() - start < 30:
                emu.forward(model, Sampler(model), crops[at].cuda())
                at += 1
        print(f"frame {at} of {len(crops)}", file=sys.stderr, flush=True)
    body = bytearray(b"CNRI8C1\0" + struct.pack("<I", len(peaks)))
    for key, peak in sorted(peaks.items()):
        table = key.endswith(".weights")                                  # attention weights end at 1: no room
        step, name = peak.cpu() * (1 / 255 if table else room.get(key, room[stage(key)]) / 127), key.encode()
        body += struct.pack("<I", len(name)) + name + struct.pack("<I", step.numel()) + step.numpy().astype("<f4").tobytes()
    out.write_bytes(body)
    print(f"{out.name}: {len(peaks)} operands, {len(body)} bytes, {len(crops)} frames")


if __name__ == "__main__":
    main()
