"""Adds the FP16 path's tensors to a .narrow file (native/narrow_file.cuh): the fit before its rounding to E4M3, [output][input] in natural
channel order, and a copy of the checkpoint's down.0.weight, by which the engine knows the model the file belongs to.
No GPU. The fits are those of round 4's track `prune` (its report: docs/reports/round4/prune.md).
    python tools/narrow/fp16_tensors.py <in.narrow> <early fit.pt> <late fit.pt> <moments.pt> <model.fp16> <out.narrow>
The head is solved once more from the moments, towards the model's own function only: the constants and the up linear's correction of the
file's FP8 tensors undo errors of the FP8 path, which this path does not have."""
import struct, sys
from pathlib import Path
import numpy as np
import torch


def read_model(path, wanted):
    """The wanted FP16 tensors of an engine weight file (export.py; tools/qcal/merge.py --bytes for CNRE4M3)."""
    data = Path(path).read_bytes()
    packed = data[:8] == b"CNRE4M3\0"
    version, count = struct.unpack_from("<II", data, 8)
    at, out = 16 + 4 * 7, {}
    for _ in range(count):
        length, size = struct.unpack_from("<II", data, at); at += 8
        name = data[at:at + length].decode(); at += length
        assert not packed, "give the FP16 file, not the one stored as bytes"
        if name in wanted: out[name] = np.frombuffer(data, np.float16, size, at)
        at += 2 * size
    missing = set(wanted) - set(out)
    assert not missing, missing
    return out


def head(moments_file):
    """[4][conv 16 | z1 16], least squares on all pictures (round 4's stats.py: rows [1 | conv | z1 q1 | z1 q2 | own 4 | true 4])."""
    moments = torch.load(moments_file, map_location="cpu")["moments"]
    t = torch.zeros(57, 32, dtype=torch.float64)
    t[1:17, :16] = torch.eye(16); t[17:33, 16:] = torch.eye(16); t[33:49, 16:] = torch.eye(16) / 16
    a = moments.sum((0, 1))
    h = t.t() @ a @ t; h.diagonal().mul_(1 + 1e-7)
    return torch.linalg.solve(h, t.t() @ a[:, 49:53]).t()


def main(source, early, late, moments, model, target):
    data = bytearray(Path(source).read_bytes())
    assert data[:8] == b"CNRNARR\0"
    early, late = (torch.load(p, map_location="cpu")["blocks"] for p in (early, late))
    raw = read_model(model, ("down.0.weight", "skip_gain.0", "full_skip_gain"))
    down = torch.tensor(raw["down.0.weight"].reshape(64, 32).astype(np.float64))
    out = []
    def add(name, value):
        a = np.atleast_2d(value.detach().double().numpy()).astype(np.float16)
        assert np.isfinite(a).all(), name
        out.append((name, a))
    def block(p, b, first):
        add(f"fp16.{p}.expand", b["E"]); add(f"fp16.{p}.contract", b["C"])
        add(f"fp16.{p}.linear", torch.cat((b["L"], b["F"]), 1) if "F" in b else b["L"])
        add(f"fp16.{p}.value", b["V"]); add(f"fp16.{p}.taps", b["taps"].reshape(16, 9))
        if not first: add(f"fp16.{p}.gain", b["D"])
    for p in ("first", "encoder.0.0", "encoder.0.1"):
        b = early[p]
        block(p, b, p == "first")
        add(f"fp16.{p}.project", b["P"]); add(f"fp16.{p}.linear2", b["L2"]); add(f"fp16.{p}.gain2", b["D2"])
    block("last", late["last"], False)
    add("fp16.last.head", head(moments))
    add("fp16.decoder.0.1.out", torch.cat((late["out"]["C"], late["out"]["X"]), 1))
    full, state = early["first"]["B"].double(), early["encoder.0.1"]["B"].double()
    gain = lambda n: torch.tensor(raw[n].astype(np.float64))[:, None]
    add("fp16.last.skip", gain("full_skip_gain") * full)
    add("fp16.decoder.0.0.skip", gain("skip_gain.0") * state)
    add("fp16.down.0", down @ state)
    add("model.down.0", down)
    count, = struct.unpack_from("<I", data, 12)
    for name, a in out:
        tag = name.encode("ascii")
        data += struct.pack("<I", len(tag)) + tag + struct.pack("<III", 1, *a.shape) + a.tobytes()
    struct.pack_into("<I", data, 12, count + len(out))
    Path(target).write_bytes(data)
    print(target, count + len(out), "tensors,", len(data), "bytes")
    for name, a in out: print(f"  {name:28s} {a.shape[0]:3d} x {a.shape[1]:3d}   largest {np.abs(a).max():.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:7])
