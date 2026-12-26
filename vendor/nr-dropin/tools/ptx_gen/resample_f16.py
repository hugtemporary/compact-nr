"""FP16 bilinear 2x upsample + skip * gain (sm_75, no matmul), shared by V1 and V2.

  Out[y, x] = up2(In)[y, x] (* InGain) + Skip[y, x] * SkipGain     half-pixel centres, clamped borders
Every thread produces 8 channels of one pixel with 16-byte loads and stores.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from e4m3_common import fma_f16x2, ldg4


def make_upsample_add_f16(cfg: KernelConfig, max_regs=None, rows=False):
    """Params: (u64 pIn, pSkip, pSkipGain, pInGain, pOut, u32 outW, u32 outH, u32 C, u32 useInGain)
    Grid: (ceil(outW * outH * C / 2048), 1, 1), Block: 256. C: multiple of 8.
    rows: two more parameters (u32 row0, row1): the launch computes the output rows [row0, row1) of the field;
    Grid: (ceil(outW * (row1 - row0) * C / 2048), 1, 1)."""
    name = "upsample_add_f16_rows_ptx" if rows else "upsample_add_f16_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pIn", "pSkip", "pSkipGain", "pInGain", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", n) for n in ("outW", "outH", "C", "useInGain") + (("row0", "row1") if rows else ())], 0, 256,
            max_regs=max_regs)
    p_in, p_skip, p_sg, p_ig, p_out = (p.load_param_u64(n) for n in ptrs)
    W, H, C, use_ig = (p.load_param_u32(n) for n in ("outW", "outH", "C", "useInGain"))
    row0, row1 = (p.load_param_u32("row0"), p.load_param_u32("row1")) if rows else (None, None)
    idx = p.mad32(p.special("ctaid.x"), 256, p.special("tid.x"))
    c8 = p.shr32(C, 3)
    if rows:
        idx = p.add32(idx, p.mul32(p.mul32(row0, W), c8))
    px, y = p.reg("b32"), p.reg("b32")
    p.emit(f"div.u32 {px}, {idx}, {c8};")
    ch = p.shl32(p.sub32(idx, p.mul32(px, c8)), 4)
    p.emit(f"@{p.setp('ge.u32', px, p.mul32(W, row1 or H))} ret;")
    p.emit(f"div.u32 {y}, {px}, {W};")
    x = p.sub32(px, p.mul32(y, W))
    in_w, in_h = p.shr32(W, 1), p.shr32(H, 1)
    pix_b, chw = p.shl32(C, 1), p.widen(ch)
    near_far = []
    for v, n in ((y, in_h), (x, in_w)):
        nv, fv = p.shr32(v, 1), p.reg("b32")
        p.emit(f"max.s32 {fv}, {p.sub32(p.add32(nv, p.shl32(p.and32(v, 1), 1)), 1)}, 0;")
        p.emit(f"min.s32 {fv}, {fv}, {p.sub32(n, 1)};")
        near_far.append((nv, fv))
    (yn, yf), (xn, xf) = near_far

    def src(yy, xx):
        return ldg4(p, p.add64(p.add64(p_in, p.mad_wide(p.mad32(yy, in_w, xx), pix_b, 0)), chw))

    nn, nf, fn, ff = src(yn, xn), src(yn, xf), src(yf, xn), src(yf, xf)
    off = p.add64(p.mad_wide(px, pix_b, 0), chw)
    sk, sg = ldg4(p, p.add64(p_skip, off)), ldg4(p, p.add64(p_sg, chw))
    k = []
    for v in (0x38803880, 0x32003200, 0x2C002C00):  # 9/16, 3/16, 1/16
        r = p.reg("b32")
        p.emit(f"mov.b32 {r}, {v};")
        k.append(r)
    up = []
    for i in range(4):
        a, b, r = p.reg("b32"), p.reg("b32"), p.reg("b32")
        p.emit(f"mul.rn.f16x2 {a}, {nn[i]}, {k[0]};")
        p.emit(f"add.rn.f16x2 {b}, {nf[i]}, {fn[i]};")
        p.emit(f"mov.b32 {r}, {fma_f16x2(p, ff[i], k[2], fma_f16x2(p, b, k[1], a))};")
        up.append(r)
    p.emit(f"@{p.setp('eq.u32', use_ig, 0)} bra L_no_gain;")
    ig = ldg4(p, p.add64(p_ig, chw))
    for i in range(4):
        p.emit(f"mul.rn.f16x2 {up[i]}, {up[i]}, {ig[i]};")
    p.emit("L_no_gain:")
    o = [fma_f16x2(p, sk[i], sg[i], up[i]) for i in range(4)]
    p.emit(f"st.global.v4.b32 [{p.add64(p_out, off)}], {{{', '.join(o)}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--rows", action="store_true")
    args = ap.parse_args()
    name, src = make_upsample_add_f16(KernelConfig(target=args.target), rows=args.rows)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
