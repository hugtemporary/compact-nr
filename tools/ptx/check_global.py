"""One global block (1024 channels, 540 tokens) on nr-dropin's FP16 kernels, started by the CUDA driver, against NumPy.

usage:  sh tools/gpu.sh python tools/ptx/check_global.py [--ptx native/build/ptx] [--tokens 540] [--repeats 100]

It checks, kernel by kernel, the arguments, grids and layouts that the engine's ptx.cuh uses for the stage:
  ptx_v2    (m16n8k16)  gemm_wide_f16_192x128_silu, _192x128_part + wide_sum_f16, _144x128, global_attn_wide_f16_k16, _96x128_res
  ptx_v2_k8 (m16n8k8)   gemm_frag_f16_k8_128x64_staged_silu, _part + wide_sum_f16, (plain), global_attn_lr_f16_k8, _res
The products are compared with the exact product of the same FP16 operands (what is left is the FP16 rounding of the
sums); the two attention kernels with each other, on the same Q, K, V. The k8 kernels read their weights in fragment
order: frag() below is append_fragments() of vendor/nr-dropin/dll/src/nr_weights.cpp.
Times: one launch, median, eager on an idle stream (batch of 8); in a graph they are lower (docs/measurements/2026-12-24.md).
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ptx"))
from cuda import Cuda, u32, u64          # noqa: E402
import build as ptx_build                # noqa: E402  (uncapped)


def frag(w):
    """[N][K] -> [N / 8][K / 32][32 lanes][8 values]: the order nr-dropin's sm_75 products read their weights in."""
    n, k = w.shape
    tile, lane = np.meshgrid(np.arange(n // 8), np.arange(32), indexing="ij")
    g = lane >> 2
    row = 32 * (tile // 4) + 8 * (g >> 1) + (g & 1) + 2 * (tile % 4)                 # [N / 8][32]
    col = 32 * np.arange(k // 32)[None, :, None, None] + 8 * (lane & 3)[:, None, :, None] + np.arange(8)[None, None, None, :]
    return np.ascontiguousarray(w[row[:, None, :, None], col])


def act(x):
    """The feed-forward activation, x * poly(clamp(x, -4, 4)), in float64."""
    t = np.clip(x, -4, 4)
    return x * (t * (np.abs(t) * -0.055908203125 + 0.447265625) + 0.89453125)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--tokens", type=int, default=540)
    ap.add_argument("--repeats", type=int, default=100)
    a = ap.parse_args()
    cu = Cuda()
    newer = cu.sm > 75

    def kernel(name):
        text = (Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8")
        return cu.kernel(ptx_build.uncapped(text, name) if newer else text, name)

    print(f"{cu.name}, SM {cu.sm // 10}.{cu.sm % 10}, {cu.sm_count} SMs; {a.tokens} tokens")
    rng = np.random.default_rng(11)
    M, C = a.tokens, 1024
    f16 = lambda v: v.astype(np.float16)
    f64 = lambda v: v.astype(np.float64)
    x = f16(rng.uniform(-1, 1, (M, C)))
    w_expand = f16(rng.uniform(-1, 1, (4 * C, C)) / 16)
    w_contract = f16(rng.uniform(-1, 1, (C, 4 * C)) / 32)
    w_qkv = f16(rng.uniform(-1, 1, (3 * C, C)) / 16)
    w_project = f16(rng.uniform(-1, 1, (C, C)) / 16)
    gain1, gain2 = f16(rng.uniform(0.5, 1.5, C)), f16(rng.uniform(0.5, 1.5, C))
    temperature = f16(rng.uniform(0.5, 2.0, C // 32))
    bad = 0

    def compare(label, got, exact, ms):
        nonlocal bad
        got = f64(got)
        err, scale = np.abs(got - exact), np.sqrt((exact ** 2).mean())
        ok = bool(np.isfinite(got).all() and err.max() < 0.05 * scale and np.sqrt((err ** 2).mean()) < 0.003 * scale)
        bad += not ok
        print(f"  {label:44s} {'OK   ' if ok else 'WRONG'} size {scale:.3g}: error rms {np.sqrt((err ** 2).mean()):.2e}, max {err.max():.2e}; {ms:.4f} ms")

    results = {}
    for path in ("ptx_v2", "ptx_v2_k8"):
        k16 = path == "ptx_v2"
        if k16 and cu.sm < 80:
            print(f"{path}: not run, needs SM 8.0")
            continue
        print(f"{path} ({'m16n8k16' if k16 else 'm16n8k8'}):")
        dx, dh = cu.upload(x), cu.alloc(M * 4 * C * 2, fill=0)
        dy, dqkv, dctx, dout = cu.alloc(M * C * 2, fill=0), cu.alloc(M * 3 * C * 2, fill=0), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C * 2, fill=0)
        dg1, dg2, dtemp = cu.upload(gain1), cu.upload(gain2), cu.upload(temperature)
        splits = 4 if k16 else 2
        dpart = cu.alloc(splits * M * C * 2, fill=0)
        order = (lambda w: w) if k16 else frag
        we, wc, wq, wp = (cu.upload(order(w)) for w in (w_expand, w_contract, w_qkv, w_project))
        zero = u64(0)

        def product(kind, A, B, out, N, K, k_per, n_splits=1, res=None, gain=None):
            """kind: silu, part, plain or res. Returns (name, grid, threads, args)."""
            if k16:
                bm, name = {"silu": (192, "gemm_wide_f16_192x128_silu_ptx"), "part": (192, "gemm_wide_f16_192x128_part_ptx"),
                            "plain": (144, "gemm_wide_f16_144x128_ptx"), "res": (96, "gemm_wide_f16_96x128_res_ptx")}[kind]
                args = [A, B, out, u32(M), u32(N), u32(K), u32(k_per)] + ([res, gain] if kind == "res" else [])
                return name, (-(-M // bm), N // 128, n_splits), bm // 48 * 128, args
            name = "gemm_frag_f16_k8_128x64_staged" + ("" if kind == "plain" else "_" + kind) + "_ptx"
            args = [A, B, out, res or zero, gain or zero, u32(M), u32(N), u32(K), u32(k_per), u32(0)]
            return name, (-(-M // 128), N // 64, n_splits), 256, args

        def run(spec):
            name, grid, threads, args = spec
            f = kernel(name)
            cu.launch(f, grid, threads, args)
            return name, cu.time(f, grid, threads, args, a.repeats, batch=8)

        # expand + activation
        name, ms = run(product("silu", dx, we, dh, 4 * C, C, C))
        h = cu.download(dh, np.float16, (M, 4 * C))
        compare(name, h, act(f64(x) @ f64(w_expand).T), ms)
        # contract as partial sums over K, then their sum + x * gain
        k_per = 4 * C // splits
        name, ms = run(product("part", dh, wc, dpart, C, 4 * C, k_per, splits))
        part = cu.download(dpart, np.float16, (splits, M, C))
        exact = np.stack([f64(h)[:, s * k_per:(s + 1) * k_per] @ f64(w_contract)[:, s * k_per:(s + 1) * k_per].T for s in range(splits)])
        compare(f"{name} ({splits} splits)", part, exact, ms)
        f = kernel("wide_sum_f16_ptx")
        total = M * C
        args = [dpart, dy, dx, dg1, zero, u32(C), u32(total), u32(splits)]
        grid = ((total + 2047) // 2048, 1, 1)
        cu.launch(f, grid, 256, args)
        y = cu.download(dy, np.float16, (M, C))
        compare("wide_sum_f16_ptx", y, f64(part).sum(0) + f64(x) * f64(gain1), cu.time(f, grid, 256, args, a.repeats, batch=8))
        # QKV
        name, ms = run(product("plain", dy, wq, dqkv, 3 * C, C, C))
        qkv = cu.download(dqkv, np.float16, (M, 3 * C))
        compare(name, qkv, f64(y) @ f64(w_qkv).T, ms)
        # attention: the same Q, K, V for both paths (those of the first path that ran), so that the two kernels compare
        if "qkv" not in results:
            results["qkv"] = qkv
        dq = cu.upload(results["qkv"])
        heads = C // 32
        if k16:
            name, grid, threads, args = "global_attn_wide_f16_k16_ptx", (-(-M // 192), heads, 1), 384, [dq, dtemp, dctx, u32(M), u32(heads)]
        else:
            name, grid, threads, args = "global_attn_lr_f16_k8_ptx", (-(-M // 64), heads, 1), 128, [dq, dtemp, dctx, zero, u32(M), u32(heads)]
        f = kernel(name)
        cu.launch(f, grid, threads, args)
        ctx = cu.download(dctx, np.float16, (M, C))
        ms = cu.time(f, grid, threads, args, a.repeats, batch=8)
        if "ctx" in results:
            compare(f"{name} (against the k16 kernel)", ctx, f64(results["ctx"]), ms)
        else:
            results["ctx"] = ctx
            finite = bool(np.isfinite(ctx).all())
            bad += not finite
            print(f"  {name:44s} {'finite' if finite else 'NOT FINITE'}, rms {np.sqrt((f64(ctx) ** 2).mean()):.3g}; {ms:.4f} ms")
        # project + y * gain
        name, ms = run(product("res", dctx, wp, dout, C, C, C, 1, dy, dg2))
        out = cu.download(dout, np.float16, (M, C))
        compare(name, out, f64(ctx) @ f64(w_project).T + f64(y) * f64(gain2), ms)
        cu.free_all()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
