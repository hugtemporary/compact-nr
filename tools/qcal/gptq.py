"""Calibrated E4M3 rounding of the engine's weights (GPTQ: each weight is rounded in turn and its rounding error is
compensated on the weights not yet rounded, through the second moments of the layer's input measured by
collect.py). Writes the file the engine reads as "<weights>.qcal" (or NR_QCAL): FP16 tensors that lie on the
E4M3 grid at the engine's scale, so that the engine's own round-to-nearest packing reproduces them.

    python gptq.py <weights> <hessians.pt> <out.qcal> [--set one|all|all+rs] [--damp 0.01] [--eval image...]

--set all     every block tensor, for one term everywhere (file header: NR_FP8_TERMS=0, NR_ONEPASS_TERMS=111).
              The default, and the file the merged engine of NATIVE N11 runs with: its down and up linears are
              stages of other kernels with two-term weights, which need no calibration.
--set one     the tensors the engine quantizes to one term without the file; term counts unchanged
--set all+rs  also the down and up linears (file header: NR_RS_TERMS=0 as well). In the engine of N11 that turns
              the folded down and up linears off (they exist with two terms only) and costs more than it saves.

The hessians come from collect.py (64 calibration frames, 13 minutes on the RTX 5060).
"""
import argparse, struct
from pathlib import Path
import numpy as np, torch
import emu


def gptq(w, h, exponent, damp):
    """w [N][K], h [K][K] (float64). Returns the rounded weights and the proxy losses of nearest and of GPTQ."""
    scale = 2.0 ** exponent
    target = w.double() * scale
    h = h.double().clone()
    k = h.shape[0]
    diagonal = torch.diagonal(h)
    dead = diagonal <= 0
    diagonal[dead] = 1.0
    diagonal += damp * diagonal.mean()
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    upper = torch.linalg.cholesky(inverse, upper=True)
    work, out = target.clone(), torch.empty_like(target)
    for i in range(k):
        q = emu.e4m3(work[:, i])
        out[:, i] = q
        if i + 1 < k:
            work[:, i + 1:] -= ((work[:, i] - q) / upper[i, i])[:, None] * upper[i, i + 1:][None, :]
    loss = lambda q: float((((q - target) @ h) * (q - target)).sum()) / scale ** 2
    return (out / scale).float(), loss(emu.e4m3(target)), loss(out)


def block_of(name):
    return name.split(".ffn.")[0].split(".attn.")[0]


def chosen(m, which):
    names = []
    for name in m.layers:
        block = block_of(name)
        if name.startswith(("lift.", "head.")):
            continue
        if name.startswith(("down.", "up.")):
            if which == "all+rs":
                names.append(name)
            continue
        early = block == "first" or block.startswith(("encoder.0.", "decoder.0."))
        if which == "one" and early and ".expand." not in name:
            continue
        names.append(name)
    return names


def write(path, m, table, names, fp8_terms=-1, onepass_terms=-1, rs_terms=-1):
    with open(path, "wb") as f:
        f.write(struct.pack("<8sII4i", b"CNRQCAL\0", 1, len(names), fp8_terms, onepass_terms, rs_terms, 0))
        for name in names:
            data = table[name].cpu().numpy().astype("<f2")
            assert np.array_equal(data.astype(np.float32), table[name].cpu().numpy()), name + ": not exact in FP16"
            tag = name.encode("ascii")
            f.write(struct.pack("<II", len(tag), data.size))
            f.write(tag)
            f.write(data.tobytes())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("weights"); parser.add_argument("hessians"); parser.add_argument("out")
    parser.add_argument("--set", default="all", choices=("one", "all", "all+rs"))
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--eval", nargs="*", default=[])
    args = parser.parse_args()
    m = emu.Model(args.weights)
    saved = torch.load(args.hessians)
    names = chosen(m, args.set)
    table = dict(m.engine_weights(onepass_terms=111, fp8_terms=0) if args.set != "one" else m.engine_weights())
    if args.set == "all+rs":
        for name in names:
            table[name] = m.rtn(name)
    base = dict(table)
    total = [0.0, 0.0]
    for name in names:
        with emu.gpu_lock():
            q, nearest, ours = gptq(m.fp[name], saved["h"][name].cuda() / saved["n"][name], m.exponent[name], args.damp)
        on_grid = emu.e4m3(q * 2.0 ** m.exponent[name]) / 2.0 ** m.exponent[name]
        assert torch.equal(on_grid, q), name
        table[name] = q
        total[0] += nearest; total[1] += ours
        print(f"{name:44s} {tuple(q.shape)}  nearest {nearest:.3e}  gptq {ours:.3e}  x{nearest / max(ours, 1e-30):.1f}", flush=True)
    print("sum of layer losses: nearest %.4e, gptq %.4e" % tuple(total))
    terms = {"one": (-1, -1, -1), "all": (0, 111, -1), "all+rs": (0, 111, 0)}[args.set]
    write(args.out, m, table, names, *terms)
    print("wrote", args.out, len(names), "tensors")
    torch.save({n: table[n].cpu() for n in names}, str(args.out) + ".pt")
    for image in args.eval:
        with emu.gpu_lock():
            frame = emu.load_frame(image)
            ref = emu.to_codes(emu.forward(m, emu.Context(m.fp, quant=False), frame))
            for label, t in (("nearest", base), ("gptq", table)):
                print(Path(image).parent.name, label, "mse %.2e abs %.2f signed %+.2f" %
                      emu.compare(emu.to_codes(emu.forward(m, emu.Context(t), frame)), ref), flush=True)


if __name__ == "__main__":
    main()
