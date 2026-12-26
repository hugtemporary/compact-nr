"""V1 row-Toeplitz 3x3 DWConv kernels: sm_89+ E4M3 m16n8k32, FP16 accumulate.

One MMA computes a 16 (y) x 8 (x) output patch of one channel:
  A[m, k] = the 3 input rows y-1..y+1, 10 pixels each (30 of 32 K slots), B[n, k] = Toeplitz(w[ky][kx], x = n).
K layout per lane t (4 bytes in the low word, 4 in the high word):
  t = 0..2 : input row ky = t, pixels 0..3 | 4..7
  t = 3    : pixels 8,9 of ky = 0 and ky = 1 | pixels 8,9 of ky = 2, 0, 0
B fragments are precomputed per channel and lane ("toep": [C][32 lanes][8 B]) by nr_build_toeplitz().

  dwconv3x3_e4m3_f16acc_ptx            : plain DWConv, C >= 64, FP16 in / out
  dwconv_blk_c32_e4m3_f16acc_ptx       : value -> DWConv -> project + residual * gain, C = 32
  dwconv_blk_c32_head_e4m3_f16acc_ptx  : same, followed by the 4-channel head (writes only the head)
"""

import argparse
from ptxgen import KernelConfig, Ptx
from e4m3_common import (
    ldg2,
    and_pred, cvt2, cvt4, fma_f16x2, ldg4, ldm4, mma_k32, pack16, prmt, row32_off, sts4, zero2,
)

TILE_W, TILE_H = 32, 16
PAD_H = TILE_H + 2        # input rows
QUADS = 9                 # 4-pixel words per input row (34 pixels, padded to 36)
C_STRIDE = 40             # 9 words + 1 pad: keeps ld.v2 aligned
ROW_STRIDE = 32 * C_STRIDE + 8   # +2 words so that consecutive rows fall into different banks
V_BYTES = PAD_H * ROW_STRIDE     # 23184 B: V[y][channel][pixel] in E4M3


def toeplitz_fragment(w9, lane):
    """Reference for the CPU packer: 8 bytes of B for one lane, w9[ky*3 + kx] are E4M3 bytes."""
    n, t = lane >> 2, lane & 3

    def at(ky, px):
        kx = px - n
        return int(w9[ky * 3 + kx]) if 0 <= kx < 3 else 0

    if t < 3:
        return [at(t, px) for px in range(8)]
    return [at(0, 8), at(0, 9), at(1, 8), at(1, 9), at(2, 8), at(2, 9), 0, 0]


class _Conv:
    """Per-lane state of the Toeplitz MMA for one 16 x 8 output patch (x tile = warp)."""

    def __init__(self, p: Ptx, smem, lane, warp, toep_base):
        g, t = p.shr32(lane, 2), p.and32(lane, 3)
        self.p, self.toep = p, p.add64(toep_base, p.widen(p.shl32(lane, 3)))
        self.is3 = p.setp("eq.u32", t, 3)
        dy = p.selp32(self.is3, 0, t)
        q_off = p.add32(p.shl32(warp, 3), p.selp32(self.is3, 8, 0))
        self.addr = [p.add32(smem, p.mad32(p.add32(p.add32(g, 8 * ri), dy), ROW_STRIDE, q_off)) for ri in range(2)]

    def channel(self, c):
        """-> [f16x2 (x = 2t, 2t+1) for rows g, g+8] of channel c."""
        p, a = self.p, [None] * 4
        for ri in range(2):
            w0, w1 = p.reg("b32"), p.reg("b32")
            p.emit(f"ld.shared.v2.b32 {{{w0}, {w1}}}, [{self.addr[ri]}+{c * C_STRIDE}];")
            e1, e2 = p.imm32(0), p.imm32(0)
            p.emit(f"@{self.is3} ld.shared.b32 {e1}, [{self.addr[ri]}+{c * C_STRIDE + ROW_STRIDE}];")
            p.emit(f"@{self.is3} ld.shared.b32 {e2}, [{self.addr[ri]}+{c * C_STRIDE + 2 * ROW_STRIDE}];")
            a[ri] = p.selp32(self.is3, prmt(p, w0, e1, 0x5410), w0)
            a[ri + 2] = p.selp32(self.is3, p.and32(e2, 0xFFFF), w1)
        b0, b1 = p.reg("b32"), p.reg("b32")
        p.emit(f"ld.global.nc.v2.b32 {{{b0}, {b1}}}, [{self.toep}+{c * 256}];")
        d = zero2(p)
        mma_k32(p, d, a, (b0, b1))
        return d


def _ids(p: Ptx):
    tid = p.special("tid.x")
    lane = p.and32(tid, 31)
    tile_x = p.shl32(p.special("ctaid.x"), 5)
    tile_y = p.shl32(p.special("ctaid.y"), 4)
    return tid, lane, p.shr32(tid, 5), p.shr32(lane, 2), p.and32(lane, 3), tile_x, tile_y


def _quad_yq(p: Ptx, qd):
    yy, qq = p.reg("b32"), p.reg("b32")
    p.emit(f"div.u32 {yy}, {qd}, {QUADS};")
    p.emit(f"rem.u32 {qq}, {qd}, {QUADS};")
    return yy, qq


def make_dwconv3x3_e4m3(cfg: KernelConfig, max_regs=None, io8=False):
    """io8: input and output are stored as E4M3. Both only ever feed E4M3 products, so the result does not change.
    Params: (u64 pIn, u64 pToep, u64 pOut, u32 W, u32 H, u32 C); Grid: (ceil(W/32), ceil(H/16), C/32); 128 threads."""
    assert cfg.target in ("sm_89", "sm_120")
    name = f"dwconv3x3{'_io8' if io8 else ''}_e4m3_f16acc_ptx"
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(name, [("u64", "pIn"), ("u64", "pToep"), ("u64", "pOut"), ("u32", "W"), ("u32", "H"), ("u32", "C")],
            V_BYTES, 128, max_regs=max_regs)
    p_in, p_toep, p_out = (p.load_param_u64(n) for n in ("pIn", "pToep", "pOut"))
    W, H, C = (p.load_param_u32(n) for n in ("W", "H", "C"))
    tid, lane, warp, g, t, tile_x, tile_y = _ids(p)
    cz = p.special("ctaid.z")
    smem = p.shared_addr(p.imm32(0))
    pix_b = C if io8 else p.shl32(C, 1)
    grp_b = p.widen(p.shl32(cz, 5 if io8 else 6))
    in_g, out_g = p.add64(p_in, grp_b), p.add64(p_out, grp_b)

    # Pack: one task = 4 pixels x 8 channels -> 8 words V[y][c][quad].
    task = p.reg("b32")
    p.emit(f"mov.b32 {task}, {tid};")
    p.emit("L_pack:")
    yy, qq = _quad_yq(p, p.shr32(task, 2))
    cg = p.and32(task, 3)
    iy = p.sub32(p.add32(tile_y, yy), 1)
    y_ok = p.setp("lt.u32", iy, H)
    x0 = p.sub32(p.add32(tile_x, p.shl32(qq, 2)), 1)
    e = []
    for j in range(4):
        ix = p.add32(x0, j)
        ok = and_pred(p, y_ok, p.setp("lt.u32", ix, W))
        a = p.add64(p.add64(in_g, p.mad_wide(p.mad32(iy, W, ix), pix_b, 0)), p.widen(p.shl32(cg, 3 if io8 else 4)))
        if io8:
            e.append(ldg2(p, a, ok))
            continue
        f = ldg4(p, a, ok)
        e.append((cvt4(p, f[0], f[1]), cvt4(p, f[2], f[3])))
    dst = p.add32(smem, p.add32(p.mad32(yy, ROW_STRIDE, p.shl32(qq, 2)), p.mul32(cg, 8 * C_STRIDE)))
    for h in range(2):
        t0, t1 = prmt(p, e[0][h], e[1][h], 0x5140), prmt(p, e[2][h], e[3][h], 0x5140)
        t2, t3 = prmt(p, e[0][h], e[1][h], 0x7362), prmt(p, e[2][h], e[3][h], 0x7362)
        for i, w in enumerate((prmt(p, t0, t1, 0x5410), prmt(p, t0, t1, 0x7632),
                               prmt(p, t2, t3, 0x5410), prmt(p, t2, t3, 0x7632))):
            p.emit(f"st.shared.b32 [{dst}+{(h * 4 + i) * C_STRIDE}], {w};")
    p.emit(f"add.u32 {task}, {task}, 128;")
    p.emit(f"@{p.setp('lt.u32', task, PAD_H * QUADS * 4)} bra L_pack;")
    p.emit("bar.sync 0;")

    conv = _Conv(p, smem, lane, warp, p.add64(p_toep, p.mad_wide(cz, 32 * 256, 0)))
    ok, out = {}, {}
    for ri in range(2):
        oy = p.add32(tile_y, p.add32(g, 8 * ri))
        for xb in range(2):
            ox = p.add32(p.add32(tile_x, p.shl32(warp, 3)), p.add32(p.shl32(t, 1), xb))
            ok[ri, xb] = and_pred(p, p.setp("lt.u32", oy, H), p.setp("lt.u32", ox, W))
            out[ri, xb] = p.add64(out_g, p.mad_wide(p.mad32(oy, W, ox), pix_b, 0))
    for c8 in range(4):
        d = [conv.channel(c8 * 8 + i) for i in range(8)]
        for ri in range(2):
            for xb, sel in ((0, 0x5410), (1, 0x7632)):
                v = [prmt(p, d[2 * i][ri], d[2 * i + 1][ri], sel) for i in range(4)]
                if io8:
                    p.emit(f"@{ok[ri, xb]} st.global.v2.b32 [{out[ri, xb]}+{c8 * 8}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
                    continue
                p.emit(f"@{ok[ri, xb]} st.global.v4.b32 [{out[ri, xb]}+{c8 * 16}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def make_dwconv_blk_c32_e4m3(cfg: KernelConfig, head=False, max_regs=None):
    """Fused C = 32 value -> DWConv 3x3 -> project + X * gain (optionally + head).

    Params: (u64 pX, u64 pWv, u64 pToep, u64 pWo, u64 pGain, [u64 pHead,] u64 pOut, u32 W, u32 H)
      X [H, W, 32] FP16; Wv, Wo [32, 32] E4M3; Head [4, 32] E4M3; Gain [32] FP16
      Out: [H, W, 32] FP16, or [H, W, 4] FP16 with head=True. Out must not alias X.
    Grid: (ceil(W/32), ceil(H/16), 1); 128 threads.
    """
    assert cfg.target in ("sm_89", "sm_120")
    name = "dwconv_blk_c32_head_e4m3_f16acc_ptx" if head else "dwconv_blk_c32_e4m3_f16acc_ptx"
    p = Ptx(target=cfg.target, version="8.7")
    ptrs = ["pX", "pWv", "pToep", "pWo", "pGain"] + (["pHead"] if head else []) + ["pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "W"), ("u32", "H")], V_BYTES, 128, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    W, H = p.load_param_u32("W"), p.load_param_u32("H")
    tid, lane, warp, g, t, tile_x, tile_y = _ids(p)
    smem = p.shared_addr(p.imm32(0))
    t4, t8 = p.shl32(t, 2), p.shl32(t, 3)

    # --- value: acc[channel rows][pixel cols] = Wv @ X^T, so four x-neighbours of a channel meet in one lane ---
    wv = []
    for mi in range(2):
        a = []
        base = p.add64(ptr["pWv"], p.widen(p.add32(p.shl32(g, 5), t4)))
        for kh in range(2):
            for ri in range(2):
                r = p.reg("b32")
                p.emit(f"ld.global.nc.b32 {r}, [{base}+{(mi * 16 + ri * 8) * 32 + kh * 16}];")
                a.append(r)
        wv.append(a)
    unit = p.reg("b32")
    p.emit(f"mov.b32 {unit}, {warp};")
    p.emit("L_val:")
    u4 = p.shl32(unit, 2)
    yy, qq = _quad_yq(p, p.add32(u4, p.shr32(g, 1)))
    iy = p.sub32(p.add32(tile_y, yy), 1)
    y_ok = p.setp("lt.u32", iy, H)
    x0 = p.sub32(p.add32(p.add32(tile_x, p.shl32(qq, 2)), p.and32(g, 1)), 1)
    bx = []
    for j in range(2):
        ix = p.add32(x0, 2 * j)
        ok = and_pred(p, y_ok, p.setp("lt.u32", ix, W))
        src = p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(iy, W, ix), 64, 0)), p.widen(t8))
        b = []
        for kh in range(2):
            lo, hi = p.imm32(0), p.imm32(0)
            p.emit(f"@{ok} ld.global.nc.v2.b32 {{{lo}, {hi}}}, [{src}+{kh * 32}];")
            b.append(cvt4(p, lo, hi))
        bx.append(b)
    qd = p.add32(u4, t)
    q_ok = p.setp("lt.u32", qd, PAD_H * QUADS)
    vy, vq = _quad_yq(p, qd)
    v_dst = p.add32(smem, p.add32(p.mad32(vy, ROW_STRIDE, p.shl32(vq, 2)), p.mul32(g, C_STRIDE)))
    for mi in range(2):
        d = [zero2(p) for _ in range(2)]
        for j in range(2):
            mma_k32(p, d[j], wv[mi], bx[j])
        for ri in range(2):
            p.emit(f"@{q_ok} st.shared.b32 [{v_dst}+{(mi * 16 + ri * 8) * C_STRIDE}], {cvt4(p, d[0][ri], d[1][ri])};")
    p.emit(f"add.u32 {unit}, {unit}, 4;")
    p.emit(f"@{p.setp('lt.u32', unit, (PAD_H * QUADS + 3) // 4)} bra L_val;")
    p.emit("bar.sync 0;")

    # --- DWConv, all 32 channels; results converted to E4M3 and kept in registers ---
    conv = _Conv(p, smem, lane, warp, ptr["pToep"])
    words = {}
    for cq in range(8):
        d = [conv.channel(cq * 4 + i) for i in range(4)]
        for ri in range(2):
            lo = pack16(p, cvt2(p, d[0][ri]), cvt2(p, d[1][ri]))
            hi = pack16(p, cvt2(p, d[2][ri]), cvt2(p, d[3][ri]))
            words[ri, 0, cq] = prmt(p, lo, hi, 0x6420)
            words[ri, 1, cq] = prmt(p, lo, hi, 0x7531)
    p.emit("bar.sync 0;")  # everybody is done with V: reuse it for the project input
    d_base = p.add32(smem, p.shl32(warp, 12))
    for ri in range(2):
        for xb in range(2):
            pr = p.mad32(p.add32(p.shl32(t, 1), xb), 16, p.add32(g, 8 * ri))
            for ch in range(2):
                sts4(p, p.add32(d_base, row32_off(p, pr, p.imm32(ch))), [words[ri, xb, ch * 4 + i] for i in range(4)])
    p.emit("bar.sync 0;")

    # --- project + residual * gain ---
    wo = []
    for ni in range(4):
        c = p.add32(p.add32(p.shl32(p.shr32(g, 1), 3), p.and32(g, 1)), 2 * ni)
        base = p.add64(ptr["pWo"], p.widen(p.add32(p.shl32(c, 5), t4)))
        b0, b1 = p.reg("b32"), p.reg("b32")
        p.emit(f"ld.global.nc.b32 {b0}, [{base}];")
        p.emit(f"ld.global.nc.b32 {b1}, [{base}+16];")
        wo.append((b0, b1))
    gain = ldg4(p, p.add64(ptr["pGain"], p.widen(p.shl32(t, 4))))
    if head:
        h_ok = p.setp("lt.u32", g, 4)
        hb = (p.imm32(0), p.imm32(0))
        p.emit(f"@{h_ok} ld.global.nc.v2.b32 {{{hb[0]}, {hb[1]}}}, "
               f"[{p.add64(ptr['pHead'], p.widen(p.add32(p.shl32(g, 5), t8)))}];")
        t_ok = p.setp("lt.u32", t, 2)
    a_row, a_ch = p.and32(lane, 15), p.shr32(lane, 4)
    ox0 = p.add32(tile_x, p.shl32(warp, 3))
    oys = [p.add32(tile_y, p.add32(g, 8 * ri)) for ri in range(2)]
    y_oks = [p.setp("lt.u32", oy, H) for oy in oys]
    y_pix = [p.mad32(oy, W, ox0) for oy in oys]
    for x in range(8):
        a = ldm4(p, p.add32(d_base, row32_off(p, p.add32(a_row, x * 16), a_ch)))
        d = [zero2(p) for _ in range(4)]
        for ni in range(4):
            mma_k32(p, d[ni], a, wo[ni])
        x_ok = p.setp("lt.u32", p.add32(ox0, x), W)
        res, oks, pix = [], [], []
        for ri in range(2):
            oks.append(and_pred(p, x_ok, y_oks[ri]))
            pix.append(p.add32(y_pix[ri], x))
            off = p.add64(p.mad_wide(pix[ri], 64, 0), p.widen(p.shl32(t, 4)))
            skip = ldg4(p, p.add64(ptr["pX"], off), oks[ri])
            res.append([fma_f16x2(p, skip[ni], gain[ni], d[ni][ri]) for ni in range(4)])
            if not head:
                p.emit(f"@{oks[ri]} st.global.v4.b32 [{p.add64(ptr['pOut'], off)}], {{{', '.join(res[ri])}}};")
        if head:
            ha = (cvt4(p, res[0][0], res[0][1]), cvt4(p, res[1][0], res[1][1]),
                  cvt4(p, res[0][2], res[0][3]), cvt4(p, res[1][2], res[1][3]))
            hd = zero2(p)
            mma_k32(p, hd, ha, hb)
            for ri in range(2):
                o = p.add64(p.add64(ptr["pOut"], p.mad_wide(pix[ri], 8, 0)), p.widen(t4))
                p.emit(f"@{and_pred(p, oks[ri], t_ok)} st.global.b32 [{o}], {hd[ri]};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--variant", choices=["dw", "blk_c32", "blk_c32_head"], required=True)
    ap.add_argument("--io8", action="store_true")
    ap.add_argument("--target", default="sm_89")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    if args.variant == "dw":
        name, src = make_dwconv3x3_e4m3(cfg, io8=args.io8)
    else:
        name, src = make_dwconv_blk_c32_e4m3(cfg, head=args.variant == "blk_c32_head")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
