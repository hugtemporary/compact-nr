"""nr-dropin's PTX kernels started by the CUDA driver instead of Vulkan: do they give the right numbers, and in what time?

usage:  sh tools/gpu.sh python tools/ptx/check.py [--ptx native/build/ptx] [--repeats 200]

Three kernels with plain layouts, at shapes the 1080p frame has, on random data, against the same arithmetic in NumPy:
  upsample_add_f16_ptx          no matrix instruction; FP16 step by step, so the result must be the same bit for bit
  gemm_wide_f16_144x128_ptx     m16n8k16 FP16, FP16 accumulation (the global blocks' QKV product of nr-dropin's ptx_v2)
  gemm_wide_e4m3_96x192_ptx     m16n8k32 E4M3, FP16 accumulation (the same product in ptx_v1); needs SM 8.9 or newer
The products are compared with the exact product of the same operands: what is left is the FP16 rounding of the sums.
Times are medians on the card for one launch (events around a batch of launches). Build the kernels first:
python tools/ptx/build.py.
"""
import argparse, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuda import Cuda, u32

ROOT = Path(__file__).resolve().parents[2]


def e4m3_decode(b):
    """FP8 E4M3 bytes to float64: 1 sign, 4 exponent (bias 7), 3 mantissa bits; no infinities."""
    b = b.astype(np.int64)
    sign, e, m = np.where(b & 0x80, -1.0, 1.0), (b >> 3) & 0xF, b & 7
    return sign * np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e - 7.0))


def upsample_reference(src, skip, skip_gain):
    """Out = up2(In) + Skip * SkipGain as the kernel does it: each line below is one FP16 operation."""
    h, w, _ = skip.shape
    f = lambda v: v.astype(np.float64)
    r16 = lambda v: v.astype(np.float16)
    def near_far(n_out, n_in):
        v = np.arange(n_out); near = v >> 1
        return near, np.clip(near + ((v & 1) << 1) - 1, 0, n_in - 1)
    yn, yf = near_far(h, h // 2); xn, xf = near_far(w, w // 2)
    nn, nf = src[yn][:, xn], src[yn][:, xf]
    fn, ff = src[yf][:, xn], src[yf][:, xf]
    a = r16(f(nn) * 0.5625)
    b = r16(f(nf) + f(fn))
    t = r16(f(b) * 0.1875 + f(a))
    up = r16(f(ff) * 0.0625 + f(t))
    return r16(f(skip) * f(skip_gain) + f(up))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--repeats", type=int, default=200)
    a = ap.parse_args()
    ptx = lambda name: (Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8")
    cu = Cuda()
    print(f"{cu.name}, SM {cu.sm // 10}.{cu.sm % 10}, {cu.sm_count} SMs; PTX text compiled by the driver")
    rng = np.random.default_rng(7)
    bad = 0

    # ---- upsample + skip: output 120x72x256, as between the 512- and the 256-channel level ----------------------------
    w, h, c = 120, 72, 256
    src = rng.uniform(-2, 2, (h // 2, w // 2, c)).astype(np.float16)
    skip = rng.uniform(-2, 2, (h, w, c)).astype(np.float16)
    gain = rng.uniform(0.5, 1.5, c).astype(np.float16)
    f = cu.kernel(ptx("upsample_add_f16_ptx"), "upsample_add_f16_ptx")
    out = cu.alloc(skip.nbytes, fill=0)
    args = [cu.upload(src), cu.upload(skip), cu.upload(gain), 0, out, u32(w), u32(h), u32(c), u32(0)]
    grid = ((w * h * (c // 8) + 255) // 256, 1, 1)
    cu.launch(f, grid, 256, args)
    got, want = cu.download(out, np.float16, skip.shape), upsample_reference(src, skip, gain)
    same = np.array_equal(got.view(np.uint16), want.view(np.uint16))
    bad += not same
    print(f"upsample_add_f16_ptx       {w}x{h}x{c}: {'bit-identical to the reference' if same else 'DIFFERS'}"
          f" (max difference {np.abs(got.astype(np.float64) - want.astype(np.float64)).max():.3g});"
          f" {cu.time(f, grid, 256, args, a.repeats, batch=8):.4f} ms")

    # ---- the wide products: 540 tokens, 1024 inputs, 3072 outputs ----------------------------------------------------
    m, n, k = 540, 3072, 1024
    for name, e4, bm, bn, needs in (("gemm_wide_f16_144x128_ptx", False, 144, 128, 80), ("gemm_wide_e4m3_96x192_ptx", True, 96, 192, 89)):
        if cu.sm < needs:
            print(f"{name}: not run, needs SM {needs // 10}.{needs % 10}")
            continue
        if e4:
            # exponent field 0 to 6: magnitudes under 1, so that no sum leaves the FP16 range
            raw = lambda shape: (rng.integers(0, 7 * 8, shape) | (rng.integers(0, 2, shape) << 7)).astype(np.uint8)
            A, B = raw((m, k)), raw((n, k))
            exact = e4m3_decode(A) @ e4m3_decode(B).T
        else:
            A = rng.uniform(-1, 1, (m, k)).astype(np.float16)
            B = (rng.uniform(-1, 1, (n, k)) / 16).astype(np.float16)
            exact = A.astype(np.float64) @ B.astype(np.float64).T
        f = cu.kernel(ptx(name), name)
        out = cu.alloc(m * n * 2, fill=0)
        args = [cu.upload(A), cu.upload(B), out, u32(m), u32(n), u32(k), u32(k)]
        grid, threads = (-(-m // bm), n // bn, 1), bm // 48 * bn
        cu.launch(f, grid, threads, args)
        got = cu.download(out, np.float16, (m, n)).astype(np.float64)
        err, scale = np.abs(got - exact), np.sqrt((exact ** 2).mean())
        ok = bool(np.isfinite(got).all() and err.max() < 0.02 * scale and np.sqrt((err ** 2).mean()) < 0.002 * scale)
        bad += not ok
        print(f"{name:26s} {m}x{n}x{k}: {'OK' if ok else 'WRONG'} (values of size {scale:.3g}: error rms {np.sqrt((err ** 2).mean()):.2e},"
              f" max {err.max():.2e}); {cu.time(f, grid, threads, args, a.repeats, batch=8):.4f} ms")
    cu.free_all()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
