"""The levels of 256, 128 and 64 channels on nr-dropin's FP16 kernels, started by the CUDA driver, against NumPy.

usage:  sh tools/gpu.sh python tools/ptx/check_levels.py [--ptx native/build/ptx] [--repeats 40] [--levels 256,128,64]

The kernels that nr-dropin's record_v2_net() and v2_block() run at these levels, with the arguments and grids that the
engine's ptx.cuh stages (NR_PTX bits 8, 16, 32) use for them, at the shape of a 1080p frame (padded 1920x1152):
  256 channels (120x72)   down_row_c128, ffn_expmid (ptx_v2: natural weights; ptx_v2_k8: ffn_expmid_frag, fragment order),
                          the products it shares with the 512-channel level (tools/ptx/check_level512.py)
  128 channels (240x144)  down_row_c64, ffn_row_c128_qkv, ffn_row_c128_value, ffn_row_c128_up_qkv, dw_project_c128
  64 channels (480x288)   down_row_c32, ffn_row_c64, ffn_row_c64_value, ffn_row_c64_up, dw_project_c64, window_block_c64
Every weight matrix of the row kernels is in fragment order on both paths (frag(), append_fragments() of
vendor/nr-dropin/dll/src/nr_weights.cpp); the grouped mid matrix is flattened to [C][128] first; the depthwise taps are
[C / 8][9][8]; the projection behind the 64-channel window attention is in fragment order after natural_k().
Products against the exact arithmetic on the same FP16 operands; window_block_c64 against the exact QKV, the
window-attention kernel of the 512-channel level and the exact projection.
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ptx"))
from cuda import Cuda, u32, u64          # noqa: E402
import build as ptx_build                # noqa: E402
from check_global import act, frag       # noqa: E402
from check import upsample_reference     # noqa: E402

f16 = lambda v: v.astype(np.float16)
f64 = lambda v: v.astype(np.float64)


def natural_k(w):
    """row_f16.py natural_k(): position 8t + 2q + b <- 8q + 2t + b, per 32 columns."""
    k = [32 * c + 8 * q + 2 * t + b for c in range(w.shape[1] // 32) for t in range(4) for q in range(4) for b in range(2)]
    return w[:, k]


def row_taps(w):
    """[C][9] -> [C / 8][9][8] (nr_prepare_fp16_pack, "dwconv.taps")."""
    c = w.shape[0]
    return np.ascontiguousarray(w.reshape(c // 8, 8, 9).transpose(0, 2, 1))


def conv3x3(x, w):
    h, wd, c = x.shape
    padded = np.zeros((h + 2, wd + 2, c)); padded[1:-1, 1:-1] = f64(x)
    return sum(padded[ky:ky + h, kx:kx + wd] * f64(w)[:, 3 * ky + kx] for ky in range(3) for kx in range(3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--repeats", type=int, default=40)
    ap.add_argument("--levels", default="256,128,64")
    ap.add_argument("--size", default="1920x1152", help="padded frame size")
    a = ap.parse_args()
    cu = Cuda()
    newer = cu.sm > 75
    fw, fh = (int(v) for v in a.size.split("x"))

    def kernel(name):
        text = (Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8")
        return cu.kernel(ptx_build.uncapped(text, name) if newer else text, name)

    def threads_of(name):
        text = (Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8")
        at = text.index(".maxntid ") + 9
        return int(text[at:text.index(",", at)])

    print(f"{cu.name}, SM {cu.sm // 10}.{cu.sm % 10}, {cu.sm_count} SMs; frame {fw}x{fh}")
    rng = np.random.default_rng(5)
    bad = 0
    zero = u64(0)
    total = {}

    def compare(label, got, exact, ms, loose=1.0):
        nonlocal bad
        got = f64(got)
        err, scale = np.abs(got - exact), np.sqrt((exact ** 2).mean())
        rms = np.sqrt((err ** 2).mean())
        ok = bool(np.isfinite(got).all() and err.max() < 0.05 * loose * scale and rms < 0.004 * loose * scale)
        bad += not ok
        print(f"  {label:44s} {'OK   ' if ok else 'WRONG'} size {scale:.3g}: error rms {rms:.2e}, max {err.max():.2e}; {ms:.4f} ms")

    def run(name, grid, args):
        f = kernel(name)
        t = threads_of(name)
        cu.launch(f, grid, t, args)
        return cu.time(f, grid, t, args, a.repeats, batch=8)

    for C in (int(v) for v in a.levels.split(",")):
        W, H = fw * 16 // C, fh * 16 // C                    # 256: 120x72 at 1080p
        M, groups, heads = W * H, C // 32, C // 32
        x = f16(rng.uniform(-1, 1, (M, C)))
        w1 = f16(rng.uniform(-1, 1, (4 * C, C)) / np.sqrt(C))
        wmid = f16(rng.uniform(-1, 1, (groups, 32, 128)) / 8)
        w3 = f16(rng.uniform(-1, 1, (C, C)) / np.sqrt(C))
        wv = f16(rng.uniform(-1, 1, (C, C)) / np.sqrt(C))
        wqkv = f16(rng.uniform(-1, 1, (3 * C, C)) / np.sqrt(C))
        wo = f16(rng.uniform(-1, 1, (C, C)) / np.sqrt(C))
        wdw = f16(rng.uniform(-1, 1, (C, 9)) / 3)
        wdown = f16(rng.uniform(-1, 1, (C, C // 2)) / np.sqrt(C))
        gain = f16(rng.uniform(0.5, 1.5, C))
        gain2 = f16(rng.uniform(0.5, 1.5, C))
        below = f16(rng.uniform(-1, 1, (2 * H, 2 * W, C // 2)))       # the state of the level above, for the down kernel
        low = f16(rng.uniform(-1, 1, (H // 2, W // 2, C)))            # the up linear's result, for the merge
        hidden = act(np.einsum("mk,ghk->mgh", f64(x), f64(w1).reshape(groups, 128, C)))
        mid_exact = np.einsum("mgh,goh->mgo", hidden, f64(wmid)).reshape(M, C)
        for path in ("ptx_v2", "ptx_v2_k8"):
            k16 = path == "ptx_v2"
            if k16 and cu.sm < 80:
                print(f"{path}: not run, needs SM 8.0")
                continue
            fk = "f16_k16" if k16 else "f16_k8"
            print(f"{path}, {C} channels, {W}x{H}:")
            dx, dy, dout, dt = cu.upload(x), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C * 2, fill=0)
            dgain, dgain2 = cu.upload(gain), cu.upload(gain2)
            # pooling + down linear from the level above
            name = f"down_row_c{C // 2}_{fk}_ptx"
            span = 16 if C == 64 else 4
            ms = run(name, ((W + 15) // 16, (H + span - 1) // span, 1), [cu.upload(below), cu.upload(frag(wdown)), dt, u32(W), u32(H)])
            pooled = f64(below).reshape(H, 2, W, 2, C // 2).mean(axis=(1, 3)).reshape(M, C // 2)
            compare(name, cu.download(dt, np.float16, (M, C)), pooled @ f64(wdown).T, ms)
            total[path, C, "down"] = ms
            if C == 256:
                if k16:
                    name = "ffn_expmid_f16_k16_ptx"
                    ms = run(name, ((M + 127) // 128, groups, 1), [dx, cu.upload(w1), cu.upload(wmid), dt, u32(M), u32(C)])
                else:
                    name = "ffn_expmid_frag_f16_k8_ptx"
                    ms = run(name, (groups, (M + 127) // 128, 1), [dx, cu.upload(frag(w1)), cu.upload(frag(wmid.reshape(C, 128))), dt, u32(M), u32(C)])
                compare(name, cu.download(dt, np.float16, (M, C)), mid_exact, ms, loose=2.0)
                total[path, C, "expmid"] = ms
                cu.free_all()
                continue
            # the row kernels: feed-forward of a block and the projection behind it
            y_exact = mid_exact @ f64(w3).T + f64(x) * f64(gain)
            fw1, fmid, fw3 = cu.upload(frag(w1)), cu.upload(frag(wmid.reshape(C, 128))), cu.upload(frag(w3))
            variants = [("_value", wv, C)] + ([("_qkv", wqkv, 3 * C)] if C == 128 else [("", None, 0)])
            y = None
            for suffix, w4, n2 in variants:
                name = f"ffn_row_c{C}{suffix}_{fk}_ptx"
                dout2 = cu.alloc(M * max(n2, 8) * 2, fill=0)
                ms = run(name, ((M + 255) // 256, 1, 1), [dx, zero, zero, fw1, fmid, fw3, dgain, cu.upload(frag(w4)) if n2 else zero, dy, dout2, u32(M), u32(W)])
                y = cu.download(dy, np.float16, (M, C))
                compare(name + " Y", y, y_exact, ms, loose=2.0)
                if n2:
                    compare(name + " Out2", cu.download(dout2, np.float16, (M, n2)), f64(y) @ f64(w4).T, ms)
                total[path, C, "ffn" + suffix] = ms
            # the decoder's first block: merge (bilinear 2x of the up linear's result + skip * gain) in front
            suffix, w4, n2 = ("_up_qkv", wqkv, 3 * C) if C == 128 else ("_up", None, 0)
            name = f"ffn_row_c{C}{suffix}_{fk}_ptx"
            dout2 = cu.alloc(M * max(n2, 8) * 2, fill=0)
            ms = run(name, ((M + 255) // 256, 1, 1), [cu.upload(low), dx, dgain2, fw1, fmid, fw3, dgain, cu.upload(frag(w4)) if n2 else zero, dy, dout2, u32(M), u32(W)])
            merged = f64(upsample_reference(low, x.reshape(H, W, C), gain2)).reshape(M, C)
            hid = act(np.einsum("mk,ghk->mgh", merged, f64(w1).reshape(groups, 128, C)))
            exact = np.einsum("mgh,goh->mgo", hid, f64(wmid)).reshape(M, C) @ f64(w3).T + merged * f64(gain)
            yu = cu.download(dy, np.float16, (M, C))
            compare(name + " Y", yu, exact, ms, loose=2.0)
            if n2:
                compare(name + " Out2", cu.download(dout2, np.float16, (M, n2)), f64(yu) @ f64(w4).T, ms)
            total[path, C, "ffn" + suffix] = ms
            # depthwise 3x3 + projection + residual
            name = f"dw_project_c{C}_{fk}_ptx"
            dv = cu.upload(f16(rng.uniform(-1, 1, (M, C))))
            v = cu.download(dv, np.float16, (H, W, C))
            ms = run(name, ((W + 15) // 16, (H + 15) // 16, 1), [dv, cu.upload(row_taps(wdw)), cu.upload(frag(wo)), dx, dgain, dout, u32(W), u32(H)])
            exact = conv3x3(v, wdw).reshape(M, C) @ f64(wo).T + f64(x) * f64(gain)
            compare(name, cu.download(dout, np.float16, (M, C)), exact, ms)
            total[path, C, "dw_project"] = ms
            if C == 64:
                # QKV, window attention, projection and residual in one kernel; shifted windows (top 4, left 4) too
                name = f"window_block_c64_{fk}_ptx"
                attn = "window_attn_f16_k16_f16acc_ptx" if k16 else "window_attn_f16_k8_f16acc_ptx"
                temperature, bias = f16(rng.uniform(0.5, 2.0, heads)), f16(rng.uniform(-1, 1, (heads, 64, 64)))
                dtemp, dbias = cu.upload(temperature), cu.upload(bias)
                qkv = f16(f64(x) @ f64(wqkv).T)
                dq, dctx = cu.upload(qkv), cu.alloc(M * C * 2, fill=0)
                for top, left in ((0, 0), (4, 4)):
                    windows = ((W + left + 7) // 8) * ((H + top + 7) // 8)
                    ms = run(name, ((windows + 3) // 4, 1, 1), [dx, cu.upload(frag(wqkv)), dtemp, dbias, cu.upload(frag(natural_k(wo))), dgain, dout,
                                                               u32(W), u32(H), u32(top), u32(left)])
                    f = kernel(attn)
                    cu.launch(f, ((W + left + 7) // 8, (H + top + 7) // 8, heads), threads_of(attn), [dq, dtemp, dbias, dctx, u32(W), u32(H), u32(heads), u32(top), u32(left)])
                    ctx = cu.download(dctx, np.float16, (M, C))
                    compare(f"{name} top {top} left {left}", cu.download(dout, np.float16, (M, C)), f64(ctx) @ f64(wo).T + f64(x) * f64(gain), ms, loose=2.0)
                    total[path, C, f"window{top}"] = ms
            cu.free_all()
    print("launch times, ms (eager, one launch):")
    for key, ms in total.items():
        print(f"  {key[0]:10s} {key[1]:4d} {key[2]:12s} {ms:.4f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
