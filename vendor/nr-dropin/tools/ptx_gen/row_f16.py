"""Row-wise kernels: FP16 (m16n8k16, sm_80; m16n8k8, sm_75) or E4M3 (m16n8k32, sm_89) products with FP16 accumulate, weights not staged.

  ffn_row_c<C>[_up][_value|_qkv]_<f16_k16|e4m3>_ptx : complete FFN of a C = 64 .. 256 block plus the projection that follows it
  dw_project_c<C>_f16_k16_ptx                : DWConv, project and residual
  down_row_c<C>_f16_k16_ptx                  : 2x2 average and projection to twice the channels
  window_block_c64_f16_k16_ptx               : QKV, window attention, project and residual of a C = 64 block

A warp owns 16 rows (pixels) and keeps their activations in registers. Every B fragment is one 16- or 8-byte load per lane straight
from the weight matrix. The matrices are in fragment_order(), so that a fragment is 4 or 2 cache lines, and all blocks of an SM share
them in the L1 cache. Lane n = g of output tile ni holds row 8*(g>>1) + (g&1) + 2*ni, word q of lane t is K position 8t + 2q. Hidden
units use the same order: the C fragments of one product are the A fragment of the next one ("handoff"), and every output row ends
up as 8 neighbouring channels per lane.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import mma_f16_f16, mma_f16_k16_f16, pack_f32x2_to_f16x2_sm75, unpack_f16x2_to_f32
from win_attn_f16 import ldm4_trans, shfl_bfly_f32
from e4m3_common import WindowSoftmax, and_pred, cvt4, dec4, f32op, fma_f16x2, ldg2, ldg4, ldm4, mma_k32, sts4, zero2
from v2_f16 import _bin, _const, _handoff, _silu, _swz, mma32, silu_sat, up_pair_xy


def _ids(p):
    tid = p.special("tid.x")
    lane = p.and32(tid, 31)
    return tid, lane, p.shr32(tid, 5), p.shr32(lane, 2), p.and32(lane, 3)


def _fk(cfg):
    return "f16_k8" if cfg.target == "sm_75" else "f16_k16"


class _Prec:
    """What differs between the FP16 (m16n8k16) and the E4M3 (m16n8k32) rows. A fragments cover 16 rows x 32 K."""

    def __init__(self, p, prec, weight_cache="nc"):
        self.weight_cache = weight_cache
        self.p, self.e4, self.size = p, prec == "e4m3", 1 if prec == "e4m3" else 2
        self.k = 8 if p.target == "sm_75" else 16   # K of one FP16 product

    def mma(self, d, a, b):
        if self.e4:
            mma_k32(self.p, d, a, b)
        else:
            mma32(self.p, self.k, d, a, b)

    def frag(self, words):
        """[row half][4 f16x2 words, channels 8t + 2q] -> A fragment"""
        if not self.e4:
            return words
        e = [(cvt4(self.p, w[0], w[1]), cvt4(self.p, w[2], w[3])) for w in words]
        return e[0][0], e[1][0], e[0][1], e[1][1]

    def handoff(self, tiles):
        return self.frag(_handoff(tiles))

    def weights(self, base, k_total, tile, k):
        """B fragment of output tile `tile` (8 rows) and K = k .. k + 31 from a matrix in fragment order."""
        off = (tile * (k_total // 32) + k // 32) * 256 * self.size
        return ldg2(self.p, base, None, off) if self.e4 else ldg4(self.p, base, None, off, cache=self.weight_cache)

    def base(self, ptr, lane):
        p = self.p
        return p.add64(ptr, p.widen(p.shl32(lane, 3 if self.e4 else 4)))


def fragment_order(w):
    """[N][K] matrix (numpy or torch) -> the order in which the row kernels read it: [N/8 tiles][K/32][32 lanes][8 values].
    Lane 4g + t of tile 4i + ni holds row 32i + 8*(g>>1) + (g&1) + 2*ni, K = 32k + 8t .. +7. Grouped matrices: flatten them first."""
    N, K = w.shape
    rows = [32 * (tile // 4) + 8 * (g >> 1) + (g & 1) + 2 * (tile % 4) for tile in range(N // 8) for g in range(8)]
    x = w[rows].reshape(N // 8, 8, K // 32, 4, 8)
    return x.transpose(1, 2) if hasattr(x, "permute") else x.swapaxes(1, 2)


def natural_k(w):
    """Column order for products whose A fragment holds K = 8q + 2t, +1 in word q of lane t: position 8t + 2q + b <- 8q + 2t + b."""
    k = [32 * c + 8 * q + 2 * t + b for c in range(w.shape[1] // 32) for t in range(4) for q in range(4) for b in range(2)]
    return w[:, k]


def make_ffn_row(cfg: KernelConfig, prec="f16", C=64, n2=0, up=False, rounds=2, warps=8, max_regs=None, io8=False,
                 weight_cache="nc", reload_residual=False, paired_xy=False):
    """H = SiLU(X @ W1^T) [C/32 groups x 128], M = H_g @ Wmid[g]^T, Y = M @ W3^T + X * gain, Out2 = Y @ W4^T (n2 columns).
    up: X = bilinear 2x of pX [H/2, W/2, C] + pSkip [H, W, C] * pSkipGain.
    X, Y and Out2 are FP16; with E4M3 products the value projection (n2 = C) is stored as E4M3, because it only feeds products.
    io8: X (or the skip when up) and Y are stored as E4M3 too; the half-resolution input of up stays FP16.
    The weight matrices are in fragment_order(). Params: (u64 pX, pSkip, pSkipGain, pW1, pWmid, pW3, pGain, pW4, pY, pOut2,
    u32 rows, u32 W); Grid: (ceil(rows / (16 * warps * rounds)), 1, 1), Block: 32 * warps."""
    e4 = prec == "e4m3"
    assert n2 in (0, C, 3 * C) and (not e4 or cfg.target in ("sm_89", "sm_120"))
    name = f"ffn_row_c{C}{'_up' if up else ''}{ {0: '', C: '_value', 3 * C: '_qkv'}[n2]}{'_io8' if io8 else ''}_{'e4m3' if e4 else _fk(cfg)}_ptx"
    p = Ptx(target=cfg.target, version="8.7" if e4 else cfg.version)
    ptrs = ["pX", "pSkip", "pSkipGain", "pW1", "pWmid", "pW3", "pGain", "pW4", "pY", "pOut2"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "rows"), ("u32", "W")], 0, 32 * warps, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    rows, W = p.load_param_u32("rows"), p.load_param_u32("W")
    tid, lane, warp, g, t = _ids(p)
    t16w = p.widen(p.shl32(t, 4))
    q = _Prec(p, prec, weight_cache)
    blks = C // 32
    w1, mid, w3 = (q.base(ptr[n], lane) for n in ("pW1", "pWmid", "pW3"))
    w4 = q.base(ptr["pW4"], lane) if n2 else None
    gain_a, sgain_a = p.add64(ptr["pGain"], t16w), p.add64(ptr["pSkipGain"], t16w)
    if up:
        k_w = [_const(p, v) for v in (0x38803880, 0x32003200, 0x2C002C00)]  # 9/16, 3/16, 1/16
        in_w, H = p.shr32(W, 1), p.reg("b32")
        p.emit(f"div.u32 {H}, {rows}, {W};")
        in_h1, in_w1 = p.sub32(p.shr32(H, 1), 1), p.sub32(in_w, 1)
    silu = silu_sat(p) if cfg.target == "sm_75" else _silu(p, cfg)
    span = 16 * warps
    block = p.special("ctaid.x")
    row = p.add32(p.mad32(block, span * rounds, p.shl32(warp, 4)), g)
    end = p.mad32(block, span * rounds, span * rounds)
    p.emit("L_row:")
    rr = [row, p.add32(row, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]
    pix_b, blk_b, t_io = (C, 32, p.widen(p.shl32(t, 3))) if io8 else (2 * C, 64, t16w)
    raw8 = {}   # first FP16 word -> the stored E4M3 words

    def ldpix(a, o, b):
        if not io8:
            return ldg4(p, a, o, 64 * b)
        e = ldg2(p, a, o, 32 * b)
        v = dec4(p, e[0]) + dec4(p, e[1])
        raw8[v[0]] = e
        return v

    def frag(words):
        e = [raw8.get(v[0]) for v in words]
        return (e[0][0], e[1][0], e[0][1], e[1][1]) if all(e) else q.frag(words)

    xy = up_pair_xy(p, row, W) if up and paired_xy else None
    xw = []   # [row half][block][4 words]
    for ri, (r, o) in enumerate(zip(rr, ok)):
        if not up:
            a = p.add64(p.add64(ptr["pX"], p.mad_wide(r, pix_b, 0)), t_io)
            xw.append([ldpix(a, o, b) for b in range(blks)])
            continue
        if xy is not None:
            y, x = xy[ri]
        else:
            y = p.reg("b32")
            p.emit(f"div.u32 {y}, {r}, {W};")
            x = p.sub32(r, p.mul32(y, W))
        nf = []
        for v, last in ((y, in_h1), (x, in_w1)):
            nv, fv = p.shr32(v, 1), p.reg("b32")
            p.emit(f"max.s32 {fv}, {p.sub32(p.add32(nv, p.shl32(p.and32(v, 1), 1)), 1)}, 0;")
            p.emit(f"min.s32 {fv}, {fv}, {last};")
            nf.append((nv, fv))
        pts = [p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(yy, in_w, xx), 2 * C, 0)), t16w) for yy in nf[0] for xx in nf[1]]
        sk = p.add64(p.add64(ptr["pSkip"], p.mad_wide(r, pix_b, 0)), t_io)
        out = []
        for b in range(blks):
            nn, a, c, ff = (ldg4(p, v, o, 64 * b) for v in pts)
            s, sg = ldpix(sk, o, b), ldg4(p, sgain_a, None, 64 * b)
            out.append([fma_f16x2(p, s[i], sg[i], fma_f16x2(p, ff[i], k_w[2], fma_f16x2(
                p, _bin(p, "add", a[i], c[i]), k_w[1], _bin(p, "mul", nn[i], k_w[0])))) for i in range(4)])
        xw.append(out)

    def gemm(a, base, row0):
        """32 output columns (rows row0.. of the weights) of a [.., C] input."""
        d = [zero2(p) for _ in range(4)]
        for b in range(blks):
            for ni in range(4):
                q.mma(d[ni], a[b], q.weights(base, C, row0 // 8 + ni, 32 * b))
        return d

    xa = [frag([xw[ri][b] for ri in range(2)]) for b in range(blks)]
    mids = []
    for grp in range(blks):
        m = [zero2(p) for _ in range(4)]
        for sub in range(4):
            h = gemm(xa, w1, grp * 128 + sub * 32)
            ha = q.handoff([[silu(v) for v in tile] for tile in h])
            for ni in range(4):
                q.mma(m[ni], ha, q.weights(mid, 128, grp * 4 + ni, 32 * sub))
        mids.append(q.handoff(m))
    reread = (e4 or reload_residual) and not up
    if reread:   # trade an extra cached read for a shorter register lifetime
        z = p.widen(p.shl32(p.special("ctaid.z"), 4))   # 0, which the compiler cannot know
        again = [p.add64(z, p.add64(p.add64(ptr["pX"], p.mad_wide(r, pix_b, 0)), t_io)) for r in rr]
    out_y = [p.add64(p.add64(ptr["pY"], p.mad_wide(rr[ri], pix_b, 0)), t_io) for ri in range(2)]
    ya = []
    for b in range(blks):
        d = gemm(mids, w3, 32 * b)
        gain = ldg4(p, gain_a, None, 64 * b)
        res = [ldpix(a, o, b) for a, o in zip(again, ok)] if reread else [xw[ri][b] for ri in range(2)]
        yw = [[fma_f16x2(p, res[ri][ni], gain[ni], d[ni][ri]) for ni in range(4)] for ri in range(2)]
        fr = q.frag(yw)
        for ri in range(2):
            if io8:
                p.emit(f"@{ok[ri]} st.global.v2.b32 [{out_y[ri]}+{32 * b}], {{{fr[ri]}, {fr[ri + 2]}}};")
            else:
                p.emit(f"@{ok[ri]} st.global.v4.b32 [{out_y[ri]}+{64 * b}], {{{', '.join(yw[ri])}}};")
        ya.append(fr)
    if n2:
        o8 = e4 and n2 == C
        outs = [p.add64(p.add64(ptr["pOut2"], p.mad_wide(r, n2 if o8 else 2 * n2, 0)), p.widen(p.shl32(t, 3)) if o8 else t16w) for r in rr]
        for b in range(n2 // 32):
            d = _handoff(gemm(ya, w4, 32 * b))
            for ri in range(2):
                if o8:
                    p.emit(f"@{ok[ri]} st.global.v2.b32 [{outs[ri]}+{32 * b}], "
                           f"{{{cvt4(p, d[ri][0], d[ri][1])}, {cvt4(p, d[ri][2], d[ri][3])}}};")
                else:
                    p.emit(f"@{ok[ri]} st.global.v4.b32 [{outs[ri]}+{64 * b}], {{{', '.join(d[ri])}}};")
    p.emit(f"add.u32 {row}, {row}, {span};")
    p.emit(f"@{p.setp('lt.u32', row, end)} bra L_row;")
    p.emit("ret;")
    return name, p.finish()


def make_window_block_c64_f16(cfg: KernelConfig, rounds=4, max_regs=None):
    """C = 64 window attention from Y to the block output (2 heads, 64 tokens per window), same math as window_attn_f16:
      QKV = Y @ Wqkv^T,  ctx = softmax(cos(Q, K) * temp + bias) @ V,  Out = ctx @ Wo^T + Y * gain
    Wqkv is in fragment_order(), Wo in fragment_order() after natural_k().
    Params: (u64 pY, pWqkv, pTemp, pBias, pWo, pGain, pOut, u32 W, u32 H, u32 top, u32 left); Out must not alias Y.
    Grid: (ceil(windows / rounds), 1, 1), Block: 128 = 4 warps x 16 tokens. SMEM: K and V, 4096 B each."""
    name = f"window_block_c64_{_fk(cfg)}_ptx"
    KEY, VAL = 0, 4096
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pY", "pWqkv", "pTemp", "pBias", "pWo", "pGain", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", n) for n in ("W", "H", "top", "left")], 8192, 128, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    W, H, top, left = (p.load_param_u32(n) for n in ("W", "H", "top", "left"))
    tid, lane, warp, g, t = _ids(p)
    smem = p.shared_addr(p.imm32(0))
    t16w = p.widen(p.shl32(t, 4))
    w = _Prec(p, "f16")
    wq, wo = w.base(ptr["pWqkv"], lane), w.base(ptr["pWo"], lane)
    gain_a = p.add64(ptr["pGain"], t16w)
    temps = []
    for h in range(2):
        th, tf = p.reg("b16"), p.reg("f32")
        p.emit(f"ld.global.nc.b16 {th}, [{ptr['pTemp']}+{2 * h}];")
        p.emit(f"cvt.f32.f16 {tf}, {th};")
        temps.append(tf)
    one = p.reg("f32")
    p.emit(f"mov.f32 {one}, 0f3F800000;")
    cols = p.shr32(p.add32(p.add32(W, left), 7), 3)
    n_win = p.mul32(cols, p.shr32(p.add32(p.add32(H, top), 7), 3))
    toks = [p.mad32(warp, 16, g), p.mad32(warp, 16, p.add32(g, 8))]
    kv_dst = [p.add32(smem, _swz(p, tk, t)) for tk in toks]
    bias = [p.add64(ptr["pBias"], p.widen(p.add32(p.shl32(tk, 7), p.shl32(t, 2)))) for tk in toks]
    # ldmatrix: K as B fragments of two n8 tiles, V transposed (16 tokens x 16 dims)
    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    k_adr = [[p.add32(smem, _swz(p, p.add32(n_in, 16 * i), p.add32(n_ch, 2 * h))) for h in range(2)] for i in range(2)]
    v_tok = p.add32(p.and32(lane, 7), p.shl32(p.and32(p.shr32(lane, 3), 1), 3))
    v_adr = [p.add32(smem, _swz(p, v_tok, p.add32(p.shr32(lane, 4), 2 * d))) for d in range(2)]
    win = p.mul32(p.special("ctaid.x"), rounds)
    end = p.add32(win, rounds)

    p.emit("L_win:")
    p.emit(f"@{p.setp('ge.u32', win, n_win)} bra L_done;")
    wy = p.reg("b32")
    p.emit(f"div.u32 {wy}, {win}, {cols};")
    wx = p.sub32(win, p.mul32(wy, cols))
    ok, off, yw = [], [], []
    for tk in toks:
        ty = p.or32(p.shl32(p.shr32(tk, 5), 2), p.and32(p.shr32(tk, 2), 3))
        tx = p.or32(p.shl32(p.and32(p.shr32(tk, 4), 1), 2), p.and32(tk, 3))
        iy, ix = p.sub32(p.mad32(wy, 8, ty), top), p.sub32(p.mad32(wx, 8, tx), left)
        ok.append(and_pred(p, p.setp("lt.u32", iy, H), p.setp("lt.u32", ix, W)))
        off.append(p.add64(p.mad_wide(p.mad32(iy, W, ix), 128, 0), t16w))
        a = p.add64(ptr["pY"], off[-1])
        yw.append([ldg4(p, a, ok[-1], 64 * b) for b in range(2)])
    ya = [[yw[ri][b] for ri in range(2)] for b in range(2)]

    def project(row32):
        d = [zero2(p) for _ in range(4)]
        for b in range(2):
            for ni in range(4):
                mma32(p, w.k, d[ni], ya[b], w.weights(wq, 64, row32 * 4 + ni, 32 * b))
        return _handoff(d)   # [row half][4 words]: channels 8t + 2q

    def unit_rows(d, scale):
        """Cosine norm (eps 2^-7) of the two token rows, times scale."""
        out = []
        for ri in range(2):
            vals, ss = [unpack_f16x2_to_f32(p, v) for v in d[ri]], p.reg("f32")
            p.emit(f"mov.f32 {ss}, 0f00000000;")
            for a, b in vals:
                p.emit(f"fma.rn.f32 {ss}, {a}, {a}, {ss};")
                p.emit(f"fma.rn.f32 {ss}, {b}, {b}, {ss};")
            s = f32op(p, "add.f32", ss, shfl_bfly_f32(p, ss, 1))
            s = f32op(p, "add.f32", s, shfl_bfly_f32(p, s, 2))
            inv = f32op(p, "div.full.f32", scale, f32op(p, "max.f32", f32op(p, "sqrt.approx.f32", s), "0f3C000000"))
            out.append([pack_f32x2_to_f16x2_sm75(p, f32op(p, "mul.f32", a, inv), f32op(p, "mul.f32", b, inv)) for a, b in vals])
        return out

    out, sm = [zero2(p) for _ in range(8)], WindowSoftmax(p)
    for h in range(2):
        # Q stays in registers: word q of lane t holds dims 8t + 2q, the K tile below is stored in the same K order.
        q_frag = unit_rows(project(3 * h), temps[h])
        kk, vv = unit_rows(project(3 * h + 1), one), project(3 * h + 2)
        for ri in range(2):
            for q in range(4):   # K: dims 8t + 2q -> K position 8q + 2t of the ldmatrix fragment
                p.emit(f"st.shared.b32 [{p.add32(p.add32(smem, _swz(p, toks[ri], p.imm32(q))), p.shl32(t, 2))}+{KEY}], {kk[ri][q]};")
            sts4(p, f"{kv_dst[ri]}+{VAL}", vv[ri])
        p.emit("bar.sync 0;")
        wts = [[None] * 8, [None] * 8]
        for ks in range(2):
            s = [zero2(p) for _ in range(4)]
            for i in range(2):
                lo, hi = (ldm4(p, f"{k_adr[i][x]}+{KEY + ks * 2048}") for x in range(2))
                mma32(p, w.k, s[2 * i], q_frag, (lo[0], lo[1], hi[0], hi[1]))
                mma32(p, w.k, s[2 * i + 1], q_frag, (lo[2], lo[3], hi[2], hi[3]))
            for ni in range(4):
                for ri in range(2):
                    bp = p.reg("b32")
                    p.emit(f"ld.global.nc.b32 {bp}, [{bias[ri]}+{h * 8192 + (ks * 32 + ni * 8) * 2}];")
                    wts[ri][ks * 4 + ni] = sm.weights(s[ni][ri], bp)
        inv = [sm.inverse_sum(wts[ri], shfl_bfly_f32) for ri in range(2)]
        ctx = [zero2(p) for _ in range(4)]   # tile d: dims 8d + 2t, +1
        for kt in range(4):                  # 16 keys per product
            pf = [sm.scale(wts[ri][2 * kt + i], inv[ri]) for i in range(2) for ri in range(2)]
            for d in range(2):
                r = ldm4_trans(p, f"{v_adr[d]}+{VAL + kt * 1024}")
                for i in range(2):
                    c, b = ctx[2 * d + i], r[2 * i:2 * i + 2]
                    if w.k == 16:
                        mma_f16_k16_f16(p, c, pf, b, c)
                    else:
                        mma_f16_f16(p, c, pf[:2], b[0], c)
                        mma_f16_f16(p, c, pf[2:], b[1], c)
        ca = _handoff(ctx)   # word q of lane t: dims 8q + 2t
        for b in range(2):
            for ni in range(4):
                mma32(p, w.k, out[4 * b + ni], ca, w.weights(wo, 64, 4 * b + ni, 32 * h))
        p.emit("bar.sync 0;")
    for ri in range(2):
        o = p.add64(ptr["pOut"], off[ri])
        for b in range(2):
            gain = ldg4(p, gain_a, None, 64 * b)
            v = [fma_f16x2(p, yw[ri][b][ni], gain[ni], out[4 * b + ni][ri]) for ni in range(4)]
            p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}+{64 * b}], {{{', '.join(v)}}};")
    p.emit(f"add.u32 {win}, {win}, 1;")
    p.emit(f"@{p.setp('lt.u32', win, end)} bra L_win;")
    p.emit("L_done:")
    p.emit("ret;")
    return name, p.finish()


def make_dw_project_f16(cfg: KernelConfig, C=64, rounds=2, warps=8, max_regs=None, weight_cache="nc", tap_group=1):
    """Out = DWConv3x3(V) @ Wo^T + Y * gain. The convolution runs on the CUDA cores and lands directly in the A fragment.
    Params: (u64 pV, pTaps, pWo, pY, pGain, pOut, u32 W, u32 H); V, Y, Out [H, W, C]; Taps [C/8][9 taps][8 channels];
    Wo in fragment_order().
    A warp owns 16 x-neighbours of one row. Grid: (ceil(W / 16), ceil(H / (warps * rounds)), 1), Block: 32 * warps."""
    assert C % 32 == 0
    name = f"dw_project_c{C}_{_fk(cfg)}_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pV", "pTaps", "pWo", "pY", "pGain", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "W"), ("u32", "H")], 0, 32 * warps, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    W, H = p.load_param_u32("W"), p.load_param_u32("H")
    tid, lane, warp, g, t = _ids(p)
    t16w = p.widen(p.shl32(t, 4))
    w = _Prec(p, "f16", weight_cache)
    wo = w.base(ptr["pWo"], lane)
    taps = p.add64(ptr["pTaps"], p.mad_wide(t, 9 * 16, 0))
    x0 = p.add32(p.shl32(p.special("ctaid.x"), 4), g)
    xs = [x0, p.add32(x0, 8)]
    first = p.mul32(p.special("ctaid.y"), warps * rounds)
    y, end = p.add32(first, warp), p.add32(first, warps * rounds)
    p.emit("L_row:")
    p.emit(f"@{p.setp('ge.u32', y, H)} bra L_done;")
    a = [[[None] * 4 for _ in range(2)] for _ in range(C // 32)]
    addr, col_ok = {}, {}
    y_ok = [p.setp("lt.u32", p.add32(y, ky - 1), H) for ky in range(3)]
    for ri in range(2):
        for kx in range(3):
            col_ok[ri, kx] = p.setp("lt.u32", p.add32(xs[ri], kx - 1), W)
        for ky in range(3):
            pix = p.mad32(p.add32(y, ky - 1), W, xs[ri])
            r = p.reg("b64")
            p.emit(f"mul.wide.s32 {r}, {pix}, {2 * C};")   # pixel (x, y-1) of the first row is never read
            addr[ri, ky] = p.add64(p.add64(ptr["pV"], r), t16w)
    for b in range(C // 32):
        acc = [None, None]
        # Read ahead one convolution row, or consume each tap immediately.
        assert tap_group in (1, 3)
        for first_tap in range(0, 9, tap_group):
            taps_in_group = range(first_tap, first_tap + tap_group)
            weights = [ldg4(p, taps, None, b * 4 * 144 + tap * 16, cache=weight_cache)
                       for tap in taps_in_group]
            for tap, wt in zip(taps_in_group, weights):
                ky, kx = divmod(tap, 3)
                for ri in range(2):
                    v = ldg4(p, addr[ri, ky], and_pred(p, y_ok[ky], col_ok[ri, kx]), 64 * b + (kx - 1) * 2 * C)
                    acc[ri] = [_bin(p, "mul", v[i], wt[i]) if tap == 0 else fma_f16x2(p, v[i], wt[i], acc[ri][i]) for i in range(4)]
        a[b] = acc
    row_a = [p.mad32(y, W, x) for x in xs]
    ya, oa = ([p.add64(p.add64(ptr[n], p.mad_wide(r, 2 * C, 0)), t16w) for r in row_a] for n in ("pY", "pOut"))
    for b in range(C // 32):
        d = [zero2(p) for _ in range(4)]
        for kb in range(C // 32):
            for ni in range(4):
                mma32(p, w.k, d[ni], a[kb], w.weights(wo, C, 4 * b + ni, 32 * kb))
        gain = ldg4(p, p.add64(ptr["pGain"], t16w), None, 64 * b)
        for ri in range(2):
            res = ldg4(p, ya[ri], col_ok[ri, 1], 64 * b)
            v = [fma_f16x2(p, res[ni], gain[ni], d[ni][ri]) for ni in range(4)]
            p.emit(f"@{col_ok[ri, 1]} st.global.v4.b32 [{oa[ri]}+{64 * b}], {{{', '.join(v)}}};")
    p.emit(f"add.u32 {y}, {y}, {warps};")
    p.emit(f"@{p.setp('lt.u32', y, end)} bra L_row;")
    p.emit("L_done:")
    p.emit("ret;")
    return name, p.finish()


def make_down_row_f16(cfg: KernelConfig, C=32, rounds=4, warps=4, max_regs=None):
    """Out[H, W, 2C] = (2x2 average of pX [2H, 2W, C]) @ W^T; W [2C, C] in fragment_order().
    Params: (u64 pX, pW, pOut, u32 W, u32 H). A warp owns 16 x-neighbours of an output row.
    Grid: (ceil(W / 16), ceil(H / (warps * rounds)), 1), Block: 32 * warps."""
    assert C % 32 == 0
    name = f"down_row_c{C}_{_fk(cfg)}_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    p.entry(name, [("u64", n) for n in ("pX", "pW", "pOut")] + [("u32", "W"), ("u32", "H")], 0, 32 * warps, max_regs=max_regs)
    p_x, p_w, p_out = (p.load_param_u64(n) for n in ("pX", "pW", "pOut"))
    W, H = p.load_param_u32("W"), p.load_param_u32("H")
    tid, lane, warp, g, t = _ids(p)
    t16w, blks = p.widen(p.shl32(t, 4)), C // 32
    w = _Prec(p, "f16")
    wb, quarter = w.base(p_w, lane), _const(p, 0x34003400)
    xs = [p.add32(p.shl32(p.special("ctaid.x"), 4), p.add32(g, 8 * ri)) for ri in range(2)]
    ok = [p.setp("lt.u32", x, W) for x in xs]
    first = p.mul32(p.special("ctaid.y"), warps * rounds)
    y, end, in_row = p.add32(first, warp), p.add32(first, warps * rounds), p.mad_wide(p.shl32(W, 1), 2 * C, 0)
    p.emit("L_row:")
    p.emit(f"@{p.setp('ge.u32', y, H)} bra L_done;")
    rows = []
    for x, o in zip(xs, ok):
        up = p.add64(p.add64(p_x, p.mad_wide(p.mad32(p.shl32(y, 1), p.shl32(W, 1), p.shl32(x, 1)), 2 * C, 0)), t16w)
        lo, out = p.add64(up, in_row), []
        for b in range(blks):
            v = [ldg4(p, a, o, 64 * b + d) for a in (up, lo) for d in (0, 2 * C)]
            out.append([_bin(p, "mul", _bin(p, "add", _bin(p, "add", v[0][i], v[1][i]), _bin(p, "add", v[2][i], v[3][i])), quarter)
                        for i in range(4)])
        rows.append(out)
    outs = [p.add64(p.add64(p_out, p.mad_wide(p.mad32(y, W, x), 4 * C, 0)), t16w) for x in xs]
    for n in range(2 * blks):
        d = [zero2(p) for _ in range(4)]
        for b in range(blks):
            for ni in range(4):
                mma32(p, w.k, d[ni], [rows[0][b], rows[1][b]], w.weights(wb, C, 4 * n + ni, 32 * b))
        for ri, v in enumerate(_handoff(d)):
            p.emit(f"@{ok[ri]} st.global.v4.b32 [{outs[ri]}+{64 * n}], {{{', '.join(v)}}};")
    p.emit(f"add.u32 {y}, {y}, {warps};")
    p.emit(f"@{p.setp('lt.u32', y, end)} bra L_row;")
    p.emit("L_done:")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--variant", choices=("ffn", "win", "dw_project", "down"), required=True)
    ap.add_argument("--prec", choices=("f16", "e4m3"), default="f16")
    ap.add_argument("--channels", type=int, default=64)
    ap.add_argument("--follow", choices=("none", "value", "qkv"), default="none")
    ap.add_argument("--up", action="store_true")
    ap.add_argument("--max-regs", type=int, default=0)
    ap.add_argument("--target", default="sm_80")
    args = ap.parse_args()
    cfg, mr = KernelConfig(target=args.target), args.max_regs or None
    if args.variant == "win":
        name, src = make_window_block_c64_f16(cfg, max_regs=mr)
    elif args.variant == "down":
        name, src = make_down_row_f16(cfg, args.channels, 4 if args.channels == 32 else 1, max_regs=mr)
    elif args.variant == "dw_project":
        name, src = make_dw_project_f16(cfg, args.channels, 4, 4, max_regs=mr)
    else:
        name, src = make_ffn_row(cfg, args.prec, args.channels, args.channels * {"none": 0, "value": 1, "qkv": 3}[args.follow], args.up,
                                 *((1, 4) if args.channels == 256 else (2, 8)), max_regs=mr)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
