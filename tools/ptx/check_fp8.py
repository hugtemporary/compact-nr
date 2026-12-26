"""The global stage and the 512-channel level on nr-dropin's FP8 kernels (its path ptx_v1), started by the CUDA driver, against NumPy.

usage:  sh tools/gpu.sh python tools/ptx/check_fp8.py [--ptx native/build/ptx] [--tokens 540] [--repeats 60]

It checks, kernel by kernel, the arguments, grids and layouts that the engine uses behind NR_PTX8 (engine.cu, ptx8_*):
  global block   gemm_e4m3_64x128x64_o8 (first block's expand), gemm_wide_e4m3_192x128_silu_o8, gemm_wide_e4m3_192x128_part,
                 wide_sum_f16_o8, gemm_wide_e4m3_96x192, global_attn_wide_e4m3, gemm_e4m3_64x128x64_a8_dual, gemm_e4m3_64x128x64_a8
  512 channels   gemm_e4m3_pool_128x128_a8, gemm_e4m3_64x128x64[_o8|_a8], mlp_split_l4_io8_e4m3, window_attn_o8_e4m3,
                 dwconv3x3_io8_e4m3, upsample_add_f16
nr-dropin's FP8 path has no scales: a weight or a stored activation is the E4M3 byte of its value, sums are FP16. A product
is compared with the exact product of the decoded operands (what is left is the FP16 rounding of the sums), an E4M3 output
with the nearest E4M3 value of the exact result, the two attention kernels with nr-dropin's FP16 kernels on the same Q, K, V.
Times: one launch, median, eager on an idle stream (batch of 8); in the engine's graph they are lower.
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ptx"))
from cuda import Cuda, u32, u64          # noqa: E402


def dec(b):
    """E4M3 bytes -> float64."""
    b = np.asarray(b, dtype=np.uint8).astype(np.int64)
    e, m = (b >> 3) & 15, b & 7
    v = np.where(e == 0, m * 2.0 ** -9, (1 + m / 8) * 2.0 ** (e - 7))
    return np.where(b & 128, -v, v)


def enc(x):
    """float -> E4M3 bytes, nearest (ties to even), saturating at 448: nr_e4m3_from_float of nr-dropin's nr_weights.cpp."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), 448.0).astype(np.float32)
    small = np.rint(a.astype(np.float64) * 512).astype(np.uint32)
    u = a.view(np.uint32).astype(np.uint64)
    big = (((u + 0x7FFFF + ((u >> 20) & 1)) >> 20) - 960).astype(np.int64)
    code = np.where(a < 0.015625, small, big).astype(np.uint8)
    return (code | np.where(x < 0, 128, 0).astype(np.uint8)).astype(np.uint8)


def q(x):
    return dec(enc(x))


def act(x):
    """The feed-forward activation, x * poly(clamp(x, -4, 4)), in float64."""
    t = np.clip(x, -4, 4)
    return x * (t * (np.abs(t) * -0.055908203125 + 0.447265625) + 0.89453125)


def toeplitz(w9):
    """E4M3 taps [C][9] -> [C][32 lanes][8]: toeplitz_lane() of nr-dropin's nr_weights.cpp."""
    c = w9.shape[0]
    out = np.zeros((c, 32, 8), np.uint8)
    for lane in range(32):
        n, t = lane >> 2, lane & 3

        def at(ky, px):
            kx = px - n
            return w9[:, ky * 3 + kx] if 0 <= kx < 3 else np.zeros(c, np.uint8)
        vals = [at(t, px) for px in range(8)] if t < 3 else [at(0, 8), at(0, 9), at(1, 8), at(1, 9), at(2, 8), at(2, 9), np.zeros(c, np.uint8), np.zeros(c, np.uint8)]
        out[:, lane, :] = np.stack(vals, axis=1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--tokens", type=int, default=540)
    ap.add_argument("--repeats", type=int, default=60)
    a = ap.parse_args()
    cu = Cuda()
    if cu.sm < 89:
        print(f"{cu.name}: SM {cu.sm}, the E4M3 kernels need SM 8.9")
        sys.exit(0)

    def kernel(name):
        return cu.kernel((Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8"), name)

    rng = np.random.default_rng(8)
    f16 = lambda v: v.astype(np.float16)
    f64 = lambda v: v.astype(np.float64)
    zero = u64(0)
    bad = 0

    def compare(label, got, exact, ms, rms=0.004, worst=0.05):
        nonlocal bad
        got = f64(got)
        err, scale = np.abs(got - exact), np.sqrt((exact ** 2).mean())
        ok = bool(np.isfinite(got).all() and err.max() < worst * scale and np.sqrt((err ** 2).mean()) < rms * scale)
        bad += not ok
        print(f"  {label:52s} {'OK   ' if ok else 'WRONG'} size {scale:.3g}: error rms {np.sqrt((err ** 2).mean()):.2e}, max {err.max():.2e}; {ms:.4f} ms")

    def compare8(label, got8, exact, ms, same=0.97):
        """An E4M3 output against the nearest E4M3 value of the exact result: the share of identical bytes (a sum that lands
        on a rounding boundary may go either way)."""
        nonlocal bad
        want = enc(exact)
        share = float((got8 == want).mean())
        off = np.abs(dec(got8) - exact) - (0.075 * np.abs(exact) + 0.003)   # half a step of E4M3 is at most 1/16 of the value
        scale = np.sqrt((dec(want) ** 2).mean())
        ok = bool(share >= same and off.max() <= 0)
        bad += not ok
        print(f"  {label:52s} {'OK   ' if ok else 'WRONG'} size {scale:.3g}: {100 * share:.2f} % of the bytes identical, the others {'a neighbouring code' if off.max() <= 0 else 'FURTHER OFF'}; {ms:.4f} ms")

    def run(name, grid, threads, args):
        f = kernel(name)
        cu.launch(f, grid, threads, args)
        return cu.time(f, grid, threads, args, a.repeats, batch=8)

    def gemm(kind, A, B, out, m, n, k, flags=0, res=None, gain=None, out8=None):
        """nr-dropin's v1_gemm() below 8192 rows: gemm_e4m3_64x128x64[_a8|_o8|_a8_dual]_f16acc_ptx."""
        name = f"gemm_e4m3_64x128x64{kind}_f16acc_ptx"
        args = [A, B, out, res or zero, gain or zero, u32(m), u32(n), u32(k), u32(flags)] + ([out8] if out8 is not None else [])
        return run(name, (-(-m // 64), -(-n // 128), 1), 256, args), name

    # ---- one global block -------------------------------------------------------------------------------------------
    M, C = a.tokens, 1024
    print(f"{cu.name}, SM {cu.sm // 10}.{cu.sm % 10}, {cu.sm_count} SMs")
    print(f"global block, {M} tokens, {C} channels:")
    x = f16(rng.uniform(-1, 1, (M, C)))
    w_expand = enc(rng.uniform(-1, 1, (4 * C, C)) / 16)
    w_contract = enc(rng.uniform(-1, 1, (C, 4 * C)) / 32)
    w_qkv = enc(rng.uniform(-1, 1, (3 * C, C)) / 16)
    w_project = enc(rng.uniform(-1, 1, (C, C)) / 16)
    gain1, gain2 = f16(rng.uniform(0.5, 1.5, C)), f16(rng.uniform(0.5, 1.5, C))
    temperature = f16(rng.uniform(0.5, 2.0, C // 32))
    dx, dx8 = cu.upload(x), cu.upload(enc(x))
    dh8 = cu.alloc(M * 4 * C, fill=0)
    dy, dy8, dqkv, dctx8, dout, dout8 = cu.alloc(M * C * 2, fill=0), cu.alloc(M * C, fill=0), cu.alloc(M * 3 * C * 2, fill=0), cu.alloc(M * C, fill=0), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C, fill=0)
    dg1, dg2, dtemp = cu.upload(gain1), cu.upload(gain2), cu.upload(temperature)
    we, wc, wq, wp = (cu.upload(w) for w in (w_expand, w_contract, w_qkv, w_project))
    splits = 4
    dpart = cu.alloc(splits * M * C * 2, fill=0)
    exact_h = act(q(x) @ dec(w_expand).T)
    # the first block's expand: FP16 state in, E4M3 hidden out, activation (flags 1)
    ms, name = gemm("_o8", dx, we, dh8, M, 4 * C, C, flags=1)
    compare8(f"{name} + activation", cu.download(dh8, np.uint8, (M, 4 * C)), exact_h, ms)
    # the other blocks' expand: the state's E4M3 copy in
    name = "gemm_wide_e4m3_192x128_silu_o8_ptx"
    ms = run(name, (-(-M // 192), 4 * C // 128, 1), 512, [dx8, we, dh8, u32(M), u32(4 * C), u32(C), u32(C)])
    h8 = cu.download(dh8, np.uint8, (M, 4 * C))
    compare8(name, h8, exact_h, ms)
    # contract as four partial sums over K, then their sum + x * gain, as FP16 and as E4M3
    k_per = 4 * C // splits
    name = "gemm_wide_e4m3_192x128_part_ptx"
    ms = run(name, (-(-M // 192), C // 128, splits), 512, [dh8, wc, dpart, u32(M), u32(C), u32(4 * C), u32(k_per)])
    part = cu.download(dpart, np.float16, (splits, M, C))
    compare(f"{name} ({splits} splits)", part, np.stack([dec(h8)[:, s * k_per:(s + 1) * k_per] @ dec(w_contract)[:, s * k_per:(s + 1) * k_per].T for s in range(splits)]), ms)
    total = M * C
    name = "wide_sum_f16_o8_ptx"
    ms = run(name, ((total + 2047) // 2048, 1, 1), 256, [dpart, dy, dx, dg1, dy8, u32(C), u32(total), u32(splits)])
    y = cu.download(dy, np.float16, (M, C))
    compare(name, y, f64(part).sum(0) + f64(x) * f64(gain1), ms)
    y8 = cu.download(dy8, np.uint8, (M, C))
    compare8(f"{name}, its E4M3 copy", y8, f64(y), ms, same=0.9999)
    # QKV from the E4M3 copy, FP16 out
    name = "gemm_wide_e4m3_96x192_ptx"
    ms = run(name, (-(-M // 96), 3 * C // 192, 1), 384, [dy8, wq, dqkv, u32(M), u32(3 * C), u32(C), u32(C)])
    qkv = cu.download(dqkv, np.float16, (M, 3 * C))
    compare(name, qkv, dec(y8) @ dec(w_qkv).T, ms)
    # attention: E4M3 out; against nr-dropin's FP16 kernel on the same Q, K, V (the E4M3 rounding of Q, K, V and of the result is what differs)
    heads = C // 32
    name = "global_attn_wide_e4m3_ptx"
    ms = run(name, (-(-M // 192), heads, 1), 384, [dqkv, dtemp, dctx8, u32(M), u32(heads)])
    ctx8 = cu.download(dctx8, np.uint8, (M, C))
    dref = cu.alloc(M * C * 2, fill=0)
    cu.launch(kernel("global_attn_wide_f16_k16_ptx"), (-(-M // 192), heads, 1), 384, [dqkv, dtemp, dref, u32(M), u32(heads)])
    compare(f"{name} (against the FP16 kernel)", dec(ctx8), f64(cu.download(dref, np.float16, (M, C))), ms, rms=0.08, worst=1.0)
    # projection + y * gain, as FP16 and as E4M3 (flags 2); the last block's writes FP16 only
    ms, name = gemm("_a8_dual", dctx8, wp, dout, M, C, C, flags=2, res=dy, gain=dg2, out8=dout8)
    out = cu.download(dout, np.float16, (M, C))
    exact = dec(ctx8) @ dec(w_project).T + f64(y) * f64(gain2)
    compare(name, out, exact, ms)
    compare8(f"{name}, its E4M3 copy", cu.download(dout8, np.uint8, (M, C)), f64(out), ms, same=0.9999)
    ms, name = gemm("_a8", dctx8, wp, dout, M, C, C, flags=2, res=dy, gain=dg2)
    compare(name, cu.download(dout, np.float16, (M, C)), exact, ms)
    cu.free_all()

    # ---- the 512-channel level --------------------------------------------------------------------------------------
    W, H, C = 60, 36, 512
    M, heads = W * H, C // 32
    print(f"512-channel level, {W}x{H} tokens:")
    x = f16(rng.uniform(-1, 1, (M, C)))
    w_sq = enc(rng.uniform(-1, 1, (C, C)) / 16)
    w_qkv = enc(rng.uniform(-1, 1, (3 * C, C)) / 16)
    w_g1 = enc(rng.uniform(-1, 1, (8, 256, 64)) / 4)
    w_g2 = enc(rng.uniform(-1, 1, (8, 64, 256)) / 8)
    w_dw = enc(rng.uniform(-1, 1, (C, 9)) / 3)
    w_down = enc(rng.uniform(-1, 1, (C, C // 2)) / 8)
    w_up = enc(rng.uniform(-1, 1, (C // 2, C)) / 16)
    gain = f16(rng.uniform(0.5, 1.5, C))
    temperature = f16(rng.uniform(0.5, 2.0, heads))
    bias = f16(rng.uniform(-1, 1, (heads, 64, 64)))
    below8 = enc(rng.uniform(-1, 1, (2 * H, 2 * W, C // 2)))
    low = f16(rng.uniform(-1, 1, (H // 2, W // 2, C)))
    dx, dy, dout, dgain = cu.upload(x), cu.alloc(M * C * 2, fill=0), cu.alloc(M * C * 2, fill=0), cu.upload(gain)
    dt8, db8 = cu.alloc(M * C, fill=0), cu.alloc(M * C, fill=0)
    dsq = cu.upload(w_sq)
    # into the level: 2x2 average of the E4M3 state of the level below, then down.3; FP16 out
    name = "gemm_e4m3_pool_128x128_a8_f16acc_ptx"
    ms = run(name, (-(-M // 128), -(-C // 128), 1), 256, [cu.upload(below8), cu.upload(w_down), dout, zero, zero, u32(M), u32(C), u32(C // 2), u32(W)])
    b = dec(below8)
    pooled = q(f64(f16((b[0::2, 0::2] + b[0::2, 1::2] + b[1::2, 0::2] + b[1::2, 1::2]) * 0.25))).reshape(M, C // 2)
    compare(name, cu.download(dout, np.float16, (M, C)), pooled @ dec(w_down).T, ms, rms=0.02, worst=0.2)
    # expand: FP16 in, E4M3 out
    ms, name = gemm("_o8", dx, dsq, dt8, M, C, C)
    t8 = cu.download(dt8, np.uint8, (M, C))
    compare8(name, t8, q(x) @ dec(w_sq).T, ms)
    # grouped 64 -> 256 -> 64 with the activation between, E4M3 in and out, in place
    name = "mlp_split_l4_io8_e4m3_f16acc_ptx"
    dg1, dg2 = cu.upload(w_g1), cu.upload(w_g2)
    ms = run(name, (-(-M // 128), 8, 1), 256, [dt8, dg1, dg2, db8, u32(M), u32(8)])
    dt2 = cu.upload(t8)
    cu.launch(kernel(name), (-(-M // 128), 8, 1), 256, [dt2, dg1, dg2, dt2, u32(M), u32(8)])
    mid8 = cu.download(dt2, np.uint8, (M, C))
    hidden = act(np.einsum("mgk,ghk->mgh", dec(t8).reshape(M, 8, 64), dec(w_g1)))
    for label, hid in (("hidden layer exact", hidden), ("hidden layer as E4M3", q(hidden))):
        exact = np.einsum("mgh,goh->mgo", hid, dec(w_g2)).reshape(M, C)
        compare(f"{name}, in place ({label})", dec(mid8), q(exact), ms, rms=0.05, worst=1.0)
    same = bool((cu.download(db8, np.uint8, (M, C)) == mid8).all())
    bad += not same
    print(f"  {name}: in place and into another tensor {'agree' if same else 'DIFFER'}")
    # contract + x * gain: E4M3 in, FP16 out
    ms, name = gemm("_a8", dt2, dsq, dy, M, C, C, flags=2, res=dx, gain=dgain)
    y = cu.download(dy, np.float16, (M, C))
    compare(name, y, dec(mid8) @ dec(w_sq).T + f64(x) * f64(gain), ms)
    # QKV: FP16 in and out; then the window attention, E4M3 out, against nr-dropin's FP16 kernel
    dqkv = cu.alloc(M * 3 * C * 2, fill=0)
    ms, name = gemm("", dy, cu.upload(w_qkv), dqkv, M, 3 * C, C)
    compare(f"{name} {M}x{3 * C}x{C}", cu.download(dqkv, np.float16, (M, 3 * C)), q(y) @ dec(w_qkv).T, ms)
    dtemp, dbias, dref = cu.upload(temperature), cu.upload(bias), cu.alloc(M * C * 2, fill=0)
    name = "window_attn_o8_e4m3_f16acc_ptx"
    for top, left in ((0, 0), (4, 4), (0, 4), (4, 0)):
        grid = ((W + left + 7) // 8, (H + top + 7) // 8, heads)
        args = [dqkv, dtemp, dbias, dt8, u32(W), u32(H), u32(heads), u32(top), u32(left)]
        ms = run(name, grid, 128, args)
        args[3] = dref
        cu.launch(kernel("window_attn_f16_k16_f16acc_ptx"), grid, 128, args)
        compare(f"{name} top {top} left {left} (against FP16)", dec(cu.download(dt8, np.uint8, (M, C))), f64(cu.download(dref, np.float16, (M, C))), ms, rms=0.08, worst=1.0)
    # value: FP16 in, E4M3 out; depthwise 3x3 on E4M3 (zero border); projection + y * gain
    ms, name = gemm("_o8", dy, dsq, dt8, M, C, C)
    v8 = cu.download(dt8, np.uint8, (M, C))
    compare8(f"{name} (value)", v8, q(y) @ dec(w_sq).T, ms)
    name = "dwconv3x3_io8_e4m3_f16acc_ptx"
    ms = run(name, ((W + 31) // 32, (H + 15) // 16, C // 32), 128, [dt8, cu.upload(toeplitz(w_dw)), db8, u32(W), u32(H), u32(C)])
    conv8 = cu.download(db8, np.uint8, (H, W, C))
    padded = np.zeros((H + 2, W + 2, C)); padded[1:-1, 1:-1] = dec(v8).reshape(H, W, C)
    compare8(name, conv8, sum(padded[ky:ky + H, kx:kx + W] * dec(w_dw)[:, 3 * ky + kx] for ky in range(3) for kx in range(3)), ms)
    ms, name = gemm("_a8", db8, dsq, dout, M, C, C, flags=2, res=dy, gain=dgain)
    compare(f"{name} (projection)", cu.download(dout, np.float16, (M, C)), dec(conv8).reshape(M, C) @ dec(w_sq).T + f64(y) * f64(gain), ms)
    # out of the level: up.3, FP16 in and out
    ms, name = gemm("", dy, cu.upload(w_up), dout, M, C // 2, C)
    compare(f"{name} {M}x{C // 2}x{C} (up)", cu.download(dout, np.float16, (M, C // 2)), q(y) @ dec(w_up).T, ms)
    # decoder merge: bilinear upsample of the level below + skip * gain (bit-exact against NumPy in tools/ptx/check.py)
    ms = run("upsample_add_f16_ptx", ((W * H * (C // 8) + 255) // 256, 1, 1), 256, [cu.upload(low), dx, dgain, zero, dout, u32(W), u32(H), u32(C), u32(0)])
    up = cu.download(dout, np.float16, (H, W, C))
    print(f"  upsample_add_f16_ptx: {'finite' if np.isfinite(up).all() else 'NOT FINITE'}; {ms:.4f} ms")
    cu.free_all()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
