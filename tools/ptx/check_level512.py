"""The 512-channel level (60x36 tokens at 1080p) on nr-dropin's FP16 kernels, started by the CUDA driver, against NumPy.

usage:  sh tools/gpu.sh python tools/ptx/check_level512.py [--ptx native/build/ptx] [--repeats 60]

The kernels that nr-dropin's v2_block() runs for a block of 512 channels, with the arguments and grids the engine's
ptx.cuh stage uses for them:
  ptx_v2    gemm_f16_64x128x32_k16_f16acc (expand, value, down, up), mlp_split_l4_f16_k16_f16acc, gemm_wide_f16_96x128_res
            (contract, project), gemm_wide_f16_144x128 (QKV), window_attn_f16_k16_f16acc, dwconv3x3_f16x2, upsample_add_f16
  ptx_v2_k8 gemm_frag_f16_k8_128x64_staged[_res] with weights in fragment order, mlp_split_l4_lr_f16_k8,
            window_attn_f16_k8_f16acc, dwconv3x3_lr_f16x2, upsample_add_f16
Products and the grouped feed-forward against the exact arithmetic on the same FP16 operands; the depthwise convolution
against NumPy (zero border); the window attention of the two paths against each other.
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ptx"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuda import Cuda, u32, u64          # noqa: E402
import build as ptx_build                # noqa: E402
from check_global import act, frag       # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--repeats", type=int, default=60)
    a = ap.parse_args()
    cu = Cuda()
    newer = cu.sm > 75

    def kernel(name):
        text = (Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8")
        return cu.kernel(ptx_build.uncapped(text, name) if newer else text, name)

    W, H, C = 60, 36, 512
    M, heads = W * H, C // 32
    print(f"{cu.name}, SM {cu.sm // 10}.{cu.sm % 10}, {cu.sm_count} SMs; {W}x{H} tokens, {C} channels")
    rng = np.random.default_rng(3)
    f16 = lambda v: v.astype(np.float16)
    f64 = lambda v: v.astype(np.float64)
    x = f16(rng.uniform(-1, 1, (M, C)))
    w_sq = f16(rng.uniform(-1, 1, (C, C)) / 16)                 # expand, value, contract, project: [512][512]
    w_qkv = f16(rng.uniform(-1, 1, (3 * C, C)) / 16)
    w_g1 = f16(rng.uniform(-1, 1, (8, 256, 64)) / 4)            # expand_grouped [8][256][64]
    w_g2 = f16(rng.uniform(-1, 1, (8, 64, 256)) / 8)            # mid [8][64][256]
    w_dw = f16(rng.uniform(-1, 1, (C, 9)) / 3)
    w_down = f16(rng.uniform(-1, 1, (C, C // 2)) / 8)           # down.3: 256 -> 512
    gain = f16(rng.uniform(0.5, 1.5, C))
    temperature = f16(rng.uniform(0.5, 2.0, heads))
    bias = f16(rng.uniform(-1, 1, (heads, 64, 64)))
    pooled = f16(rng.uniform(-1, 1, (M, C // 2)))
    low = f16(rng.uniform(-1, 1, (H // 2, W // 2, C)))
    bad = 0
    zero = u64(0)

    def compare(label, got, exact, ms, loose=1.0):
        nonlocal bad
        got = f64(got)
        err, scale = np.abs(got - exact), np.sqrt((exact ** 2).mean())
        ok = bool(np.isfinite(got).all() and err.max() < 0.05 * loose * scale and np.sqrt((err ** 2).mean()) < 0.004 * loose * scale)
        bad += not ok
        print(f"  {label:46s} {'OK   ' if ok else 'WRONG'} size {scale:.3g}: error rms {np.sqrt((err ** 2).mean()):.2e}, max {err.max():.2e}; {ms:.4f} ms")

    def run(name, grid, threads, args):
        f = kernel(name)
        cu.launch(f, grid, threads, args)
        return cu.time(f, grid, threads, args, a.repeats, batch=8)

    kept = {}
    for path in ("ptx_v2", "ptx_v2_k8"):
        k16 = path == "ptx_v2"
        if k16 and cu.sm < 80:
            print(f"{path}: not run, needs SM 8.0")
            continue
        print(f"{path}:")
        order = (lambda w: w) if k16 else frag
        dx, dy, dout, dt = cu.upload(x), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C * 2, fill=0)
        dgain = cu.upload(gain)

        def gemm(A, w, out, m, n, k, res=None):
            """nr-dropin's v2_gemm(): plain (flags 0) or + res * gain (flags 2)."""
            B = cu.upload(order(w))
            if k16 and res is not None:
                return run("gemm_wide_f16_96x128_res_ptx", (-(-m // 96), n // 128, 1), 256, [A, B, out, u32(m), u32(n), u32(k), u32(k), res, dgain]), "gemm_wide_f16_96x128_res_ptx"
            if k16 and n in (1536, 768):
                return run("gemm_wide_f16_144x128_ptx", (-(-m // 144), n // 128, 1), 384, [A, B, out, u32(m), u32(n), u32(k), u32(k)]), "gemm_wide_f16_144x128_ptx"
            if k16:
                name = "gemm_f16_64x128x32_k16_f16acc_ptx"
                return run(name, (-(-m // 64), -(-n // 128), 1), 256, [A, B, out, zero, zero, u32(m), u32(n), u32(k), u32(0)]), name
            name = "gemm_frag_f16_k8_128x64_staged" + ("_res" if res is not None else "") + "_ptx"
            by_cols = 1 if m > n else 0
            rows, cols = -(-m // 128), n // 64
            grid = (cols, rows, 1) if by_cols else (rows, cols, 1)
            return run(name, grid, 256, [A, B, out, res or zero, dgain if res is not None else zero, u32(m), u32(n), u32(k), u32(k), u32(by_cols)]), name

        # down linear 256 -> 512 on the pooled field, expand 512 -> 512
        dpool = cu.upload(pooled)
        ms, name = gemm(dpool, w_down, dt, M, C, C // 2)
        compare(f"{name} {M}x{C}x{C // 2}", cu.download(dt, np.float16, (M, C)), f64(pooled) @ f64(w_down).T, ms)
        ms, name = gemm(dx, w_sq, dt, M, C, C)
        t = cu.download(dt, np.float16, (M, C))
        compare(f"{name} {M}x{C}x{C}", t, f64(x) @ f64(w_sq).T, ms)
        # grouped 64 -> 256 -> 64, in place
        name = "mlp_split_l4_f16_k16_f16acc_ptx" if k16 else "mlp_split_l4_lr_f16_k8_ptx"
        ms = run(name, (-(-M // 128), 8, 1), 256, [dt, cu.upload(w_g1), cu.upload(w_g2), dt, u32(M), u32(8)])
        # the timing launches ran it in place again: recompute once from a fresh copy of t
        dt2 = cu.upload(t)
        cu.launch(kernel(name), (-(-M // 128), 8, 1), 256, [dt2, cu.upload(w_g1), cu.upload(w_g2), dt2, u32(M), u32(8)])
        mid = cu.download(dt2, np.float16, (M, C))
        tg = f64(t).reshape(M, 8, 64)
        exact = np.einsum("mgh,goh->mgo", act(np.einsum("mgk,ghk->mgh", tg, f64(w_g1))), f64(w_g2)).reshape(M, C)
        compare(name, mid, exact, ms, loose=2.0)
        # contract + x * gain
        ms, name = gemm(dt2, w_sq, dy, M, C, C, res=dx)
        y = cu.download(dy, np.float16, (M, C))
        compare(f"{name} {M}x{C}x{C}", y, f64(mid) @ f64(w_sq).T + f64(x) * f64(gain), ms)
        # QKV and the window attention (shifted windows: phase 2 is top 0, left 4)
        dqkv = cu.alloc(M * 3 * C * 2, fill=0)
        ms, name = gemm(dy, w_qkv, dqkv, M, 3 * C, C)
        qkv = cu.download(dqkv, np.float16, (M, 3 * C))
        compare(f"{name} {M}x{3 * C}x{C}", qkv, f64(y) @ f64(w_qkv).T, ms)
        kept.setdefault("qkv", qkv)
        dq = cu.upload(kept["qkv"])
        name = "window_attn_f16_k16_f16acc_ptx" if k16 else "window_attn_f16_k8_f16acc_ptx"
        for top, left in ((0, 0), (0, 4)):
            ms = run(name, ((W + left + 7) // 8, (H + top + 7) // 8, heads), 128,
                     [dq, cu.upload(temperature), cu.upload(bias), dout, u32(W), u32(H), u32(heads), u32(top), u32(left)])
            ctx = cu.download(dout, np.float16, (M, C))
            key = f"ctx{top}{left}"
            if key in kept:
                compare(f"{name} top {top} left {left} (against k16)", ctx, f64(kept[key]), ms)
            else:
                kept[key] = ctx
                print(f"  {name} top {top} left {left}: {'finite' if np.isfinite(ctx).all() else 'NOT FINITE'}, rms {np.sqrt((f64(ctx) ** 2).mean()):.3g}; {ms:.4f} ms")
        # depthwise 3x3 (zero border)
        name = "dwconv3x3_f16x2_ptx" if k16 else "dwconv3x3_lr_f16x2_ptx"
        ms = run(name, ((M * (C // 8) + 255) // 256, 1, 1), 256, [dx, cu.upload(w_dw), dout, u32(W), u32(H), u32(C)])
        conv = cu.download(dout, np.float16, (H, W, C))
        padded = np.zeros((H + 2, W + 2, C)); padded[1:-1, 1:-1] = f64(x).reshape(H, W, C)
        exact = sum(padded[ky:ky + H, kx:kx + W] * f64(w_dw)[:, 3 * ky + kx] for ky in range(3) for kx in range(3))
        compare(name, conv, exact, ms)
        # bilinear upsample of the level below + skip * gain
        ms = run("upsample_add_f16_ptx", ((W * H * (C // 8) + 255) // 256, 1, 1), 256,
                 [cu.upload(low), dx, dgain, zero, dout, u32(W), u32(H), u32(C), u32(0)])
        up = cu.download(dout, np.float16, (H, W, C))
        print(f"  upsample_add_f16_ptx: {'finite' if np.isfinite(up).all() else 'NOT FINITE'}; {ms:.4f} ms (bit-exact against NumPy in tools/ptx/check.py)")
        cu.free_all()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
