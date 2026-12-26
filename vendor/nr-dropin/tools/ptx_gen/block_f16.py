"""V2 fused C = 32 block: FP16 matmuls with FP16 accumulate, m16n8k16 (sm_80) or m16n8k8 (sm_75).

The FP16 counterpart of block_e4m3.py: one dispatch computes the input stage, the FFN, value, DWConv, project and both
residuals, so Y never goes through video memory:
  X   = source                                      (std, up, lift; see block_e4m3.py)
  Y   = SiLU(X @ W1^T) @ W2^T + X * ffn_gain        (hidden 128)
  Out = DWConv3x3(Y @ Wv^T) @ Wo^T + Y * attn_gain  (head variant: Out @ Head^T, 4 channels)

A CTA produces 32 x 16 pixels with 8 warps; the one-pixel halo of the DWConv is recomputed (100 of 612 pixels).
Pixel unit = 16 horizontal pixels, row r of a unit holds pixel x = 4*((r&7)>>1) + (r&1) + 2*(r>>3).
Word q (0..3) of lane t is K position 8q + 2t. X and Y are in "kword" order (channel 8t + 2q), D is in natural order.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import mma_f16_f16, mma_f16_k16_f16
from e4m3_common import and_pred, fma_f16x2, ldg2, ldg4, ldm4, prmt, sts4, zero2
from v2_f16 import _bin, _const, _handoff, _silu, _swz, mma32, short_features

TILE_W, TILE_H = 32, 16
PAD_H = TILE_H + 2
V_CH, E_CH = 64, 16                    # V[y][channel][32 pixels], E[y][channel][x tile][left, right], FP16
V_ROW, E_ROW = 32 * V_CH + 8, 32 * E_CH + 8   # +8 B moves consecutive rows to other banks
E_OFF = PAD_H * V_ROW
SHARED = (E_OFF + PAD_H * E_ROW + 15) & ~15   # 46368 B, below the 48 KB limit of statically allocated memory


def toeplitz_fragment_f16_block(w9, lane):
    """8 FP16 values of B for one lane: word q < 3 -> input row q, pixels 2t, 2t+1; q = 3 -> pixels -1 and 8 of row t (t < 3)."""
    n, t = lane >> 2, lane & 3

    def at(ky, x):
        kx = x - n + 1
        return w9[ky * 3 + kx] if 0 <= kx < 3 else 0.0
    v = [at(q, 2 * t + b) for q in range(3) for b in range(2)]
    return v + ([at(t, -1), at(t, 8)] if t < 3 else [0.0, 0.0])


PARAMS = ["pX", "pSkip", "pInGain", "pSkipGain", "pLift", "pW1", "pW2", "pFfnGain", "pWv", "pToep", "pWo",
          "pAttnGain", "pHead", "pOut"]


def make_block_c32_f16(cfg: KernelConfig, source="std", k=16, head=False, avg_out=False, max_regs=None):
    """14 pointers (unused ones may be 0), then u32 W, H (size of the output, multiples of 32 and 16).
    Two products are folded into their neighbours, which is exact except for FP16 rounding:
      lift: pW1 is W1 @ Lift [16 tiles][32 lanes][4 values], so the expansion has 16 inputs instead of 32
      head: pWo is Head @ Wo [32 lanes][8 values]; the head is D @ (Head @ Wo)^T + (Y * attn_gain) @ Head^T
    lift: three more u32, the constant feature channels 10 .. 15 as FP16 pairs. X is [H, W, 4 words] from preprocess_v1.comp:
    noise xy | noise z, previous r | previous gb (all FP16) | the 8-bit colour.
    avg_out: also writes the 2x2 average of the result to pSkip [H/2, W/2, 32]. Out must not alias X or skip.
    Grid: (W/32, H/16, 1), Block: 256 threads."""
    assert (k == 8) == (cfg.target == "sm_75") and source in ("std", "up", "lift")
    name = f"block_c32_{source}{'_head' if head else ''}{'_avg' if avg_out else ''}_f16_k{k}_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    ctrl = ["c01", "c23", "c45"] if source == "lift" else []
    p.entry(name, [("u64", n) for n in PARAMS] + [("u32", n) for n in ["W", "H"] + ctrl], SHARED, 256, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in PARAMS}
    W, H = p.load_param_u32("W"), p.load_param_u32("H")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    tile_x, tile_y = p.shl32(p.special("ctaid.x"), 5), p.shl32(p.special("ctaid.y"), 4)
    smem = p.shared_addr(p.imm32(0))
    t4, t8 = p.shl32(t, 2), p.shl32(t, 3)
    t16w = p.widen(p.shl32(t, 4))

    # ---- weights ---------------------------------------------------------------------------------------
    n_row_c = p.add32(p.shl32(p.shr32(g, 1), 3), p.and32(g, 1))   # output channel of lane row n = g in tile 0
    wv_base = p.add64(ptr["pWv"], p.widen(p.add32(p.shl32(g, 6), p.shl32(t, 4))))
    wv = [[ldg4(p, wv_base, None, (mi * 16 + ri * 8) * 64) for ri in range(2)] for mi in range(2)]
    held_gain = ldg4(p, p.add64(ptr["pFfnGain"], t16w)) if source == "up" else None
    if source == "up":
        in_gain, skip_gain = ldg4(p, p.add64(ptr["pInGain"], t16w)), ldg4(p, p.add64(ptr["pSkipGain"], t16w))
        k_nn, k_nf, k_ff = _const(p, 0x38803880), _const(p, 0x32003200), _const(p, 0x2C002C00)   # 9/16, 3/16, 1/16
        in_w, in_h = p.shr32(W, 1), p.shr32(H, 1)
        in_w1, in_h1 = p.sub32(in_w, 1), p.sub32(in_h, 1)
    elif source == "lift":
        lb = []
        for ni in range(4):
            lo, hi = p.reg("b32"), p.reg("b32")
            a = p.add64(ptr["pLift"], p.widen(p.add32(p.shl32(p.add32(n_row_c, 2 * ni), 5), t8)))
            p.emit(f"ld.global.nc.v2.b32 {{{lo}, {hi}}}, [{a}];")
            lb.append((lo, hi))
        c01, c23, c45 = (p.load_param_u32(n) for n in ctrl)
        is_t = [p.setp("eq.u32", t, i) for i in range(3)]
    # One 16 B load per lane is one B fragment of W1 [128 hidden][32] or W2 [4 x 32 hidden][32 out][32]; all blocks of an SM
    # share them in the L1 cache. z is 0, which the compiler cannot know: it would keep the weights in registers otherwise.
    z = p.special("ctaid.z")
    frag_w = p.widen(p.add32(p.shl32(n_row_c, 6), p.shl32(t, 4)))
    units = [0]

    def fresh(name, off):
        """Address of a weight or gain that is loaded again for every unit."""
        units[0] += 1
        return p.add64(p.add64(ptr[name], off), p.widen(p.mul32(z, 16 * units[0])))
    silu = _silu(p, cfg)

    def pixel(y, x):
        """4 f16x2 words of X (channels 8t..8t+7) of one pixel, or the 2 words of the features for source == lift."""
        ok = and_pred(p, p.setp("lt.u32", y, H), p.setp("lt.u32", x, W))
        if source == "std":
            return ldg4(p, p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(y, W, x), 64, 0)), t16w), ok)
        if source == "lift":
            w = ldg4(p, p.add64(ptr["pX"], p.mad_wide(p.mad32(y, W, x), 16, 0)), ok)
            return short_features(p, w, ok, is_t, (c01, c23, c45))
        near, far = [], []
        for v, last in ((y, in_h1), (x, in_w1)):
            nv = p.shr32(v, 1)
            r = p.reg("b32")
            p.emit(f"max.s32 {r}, {p.sub32(p.add32(nv, p.shl32(p.and32(v, 1), 1)), 1)}, 0;")
            p.emit(f"min.s32 {r}, {r}, {last};")
            near.append(nv)
            far.append(r)

        def src(yy, xx):
            return ldg4(p, p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(yy, in_w, xx), 64, 0)), t16w), ok)

        nn, nf, fn, ff = src(near[0], near[1]), src(near[0], far[1]), src(far[0], near[1]), src(far[0], far[1])
        sk = ldg4(p, p.add64(p.add64(ptr["pSkip"], p.mad_wide(p.mad32(y, W, x), 64, 0)), t16w), ok)
        out = []
        for i in range(4):
            u = fma_f16x2(p, ff[i], k_ff, fma_f16x2(p, _bin(p, "add", nf[i], fn[i]), k_nf, _bin(p, "mul", nn[i], k_nn)))
            out.append(fma_f16x2(p, u, in_gain[i], _bin(p, "mul", sk[i], skip_gain[i])))
        return out

    def ffn(coords):
        """16 pixels -> Y words [row half][4]."""
        px = [pixel(y, x) for y, x in coords]
        fa = None
        if source == "lift":
            fa = (px[0][0], px[1][0], px[0][1], px[1][1])
            xt = [zero2(p) for _ in range(4)]
            for ni in range(4):
                if k == 16:
                    mma_f16_k16_f16(p, xt[ni], (px[0][0], px[1][0], px[0][1], px[1][1]), lb[ni], xt[ni])
                else:
                    mma_f16_f16(p, xt[ni], (px[0][0], px[1][0]), lb[ni][0], xt[ni])
                    mma_f16_f16(p, xt[ni], (px[0][1], px[1][1]), lb[ni][1], xt[ni])
            px = _handoff(xt)
        out = [zero2(p) for _ in range(4)]
        w1, w2 = fresh("pW1", p.widen(p.shl32(lane, 3)) if fa else frag_w), fresh("pW2", frag_w)
        for sub in range(4):
            h = [zero2(p) for _ in range(4)]
            for ni in range(4):
                if fa:
                    b = ldg2(p, w1, None, (4 * sub + ni) * 256)
                    if k == 16:
                        mma_f16_k16_f16(p, h[ni], fa, b, h[ni])
                    else:
                        mma_f16_f16(p, h[ni], fa[:2], b[0], h[ni])
                        mma_f16_f16(p, h[ni], fa[2:], b[1], h[ni])
                    continue
                mma32(p, k, h[ni], px, ldg4(p, w1, None, sub * 2048 + ni * 128))
            ha = _handoff([[silu(v) for v in tile] for tile in h])
            for ni in range(4):
                mma32(p, k, out[ni], ha, ldg4(p, w2, None, sub * 2048 + ni * 128))
        ffn_gain = held_gain or ldg4(p, fresh("pFfnGain", t16w))
        return [[fma_f16x2(p, px[ri][ni], ffn_gain[ni], out[ni][ri]) for ni in range(4)] for ri in range(2)]

    def value(yw):
        """[channel half][pixel tile][row half]: channels 16*mi + 8*ri + g, pixels 2t, 2t+1 of the tile (Wv @ Y^T)."""
        d = [[zero2(p) for _ in range(2)] for _ in range(2)]
        for mi in range(2):
            for j in range(2):
                mma32(p, k, d[mi][j], wv[mi], yw[j])
        return d

    def half_reg(w, hi):
        a, b = p.reg("b16"), p.reg("b16")
        p.emit(f"mov.b32 {{{a}, {b}}}, {w};")
        return b if hi else a

    # Edge copy: pixel 8k is the right neighbour of tile k-1, pixel 8k+7 the left neighbour of tile k+1.
    t_odd = p.setp("ne.u32", p.and32(t, 1), 0)
    g_v, g_e = p.shl32(g, 6), p.shl32(g, 4)

    def row_unit(vy, y, xr):
        """Unit at tile row vy (0..17), x = tile_x + xr (0 / 16): FFN + value -> V and E. Returns the Y words."""
        x0 = p.add32(p.add32(tile_x, xr), p.add32(p.shl32(p.shr32(g, 1), 2), p.and32(g, 1)))
        yw = ffn([(y, x0), (y, p.add32(x0, 2))])
        d = value(yw)
        v = p.add32(p.add32(smem, p.mad32(vy, V_ROW, p.add32(g_v, p.shl32(xr, 1)))), t8)
        kt = p.add32(p.shr32(xr, 3), p.shr32(t, 1))
        kk = p.selp32(t_odd, p.add32(kt, 1), p.sub32(kt, 1))
        e_ok = p.setp("lt.u32", kk, 4)
        e = p.add32(p.add32(smem, p.mad32(vy, E_ROW, g_e)), p.add32(p.shl32(kk, 2), p.selp32(t_odd, 0, 2)))
        for mi in range(2):
            for ri in range(2):
                a, b = d[mi][0][ri], d[mi][1][ri]
                c = mi * 16 + ri * 8
                p.emit(f"st.shared.v2.b32 [{v}+{c * V_CH}], {{{a}, {b}}};")
                w = p.selp32(t_odd, p.shr32(b, 16), a)
                p.emit(f"@{e_ok} st.shared.b16 [{e}+{E_OFF + c * E_CH}], {half_reg(w, False)};")
        return yw

    # Inner units: tile rows 2*warp, 2*warp+1, both halves; Y stays in registers for the residual.
    warp2 = p.shl32(warp, 1)
    y_words = {}
    for r in range(2):
        vy = p.add32(warp2, r + 1)
        y = p.add32(tile_y, p.add32(warp2, r))
        for h in range(2):
            y_words[r, h] = row_unit(vy, y, p.imm32(16 * h))
    # Halo: warps 0..3 the rows above and below, warps 4..6 the columns x = -1 and x = 32 (36 pixels, they only feed E).
    p.emit(f"@{p.setp('ge.u32', warp, 4)} bra L_cols;")
    bottom = p.shr32(warp, 1)
    row_unit(p.mul32(bottom, TILE_H + 1), p.sub32(p.mad32(bottom, TILE_H + 1, tile_y), 1), p.shl32(p.and32(warp, 1), 4))
    p.emit("bra L_cols_done;")
    p.emit("L_cols:")
    p.emit(f"@{p.setp('eq.u32', warp, 7)} bra L_cols_done;")
    first = p.shl32(p.sub32(warp, 4), 4)

    def edge_pixel(idx):
        side = p.selp32(p.setp("ge.u32", idx, PAD_H), 1, 0)
        return side, p.sub32(idx, p.mul32(side, PAD_H))

    coords = []
    for ri in range(2):
        side, row = edge_pixel(p.add32(first, p.add32(g, 8 * ri)))
        coords.append((p.sub32(p.add32(tile_y, row), 1), p.sub32(p.mad32(side, TILE_W + 1, tile_x), 1)))
    d = value(ffn(coords))
    for j in range(2):
        for b in range(2):
            idx = p.add32(first, p.add32(p.shl32(t, 1), 8 * j + b))
            side, row = edge_pixel(idx)
            ok = p.setp("lt.u32", idx, 2 * PAD_H)
            e = p.add32(p.add32(smem, p.mad32(row, E_ROW, g_e)), p.mul32(side, 14))   # tile 0 left / tile 3 right
            for mi in range(2):
                for ri in range(2):
                    p.emit(f"@{ok} st.shared.b16 [{e}+{E_OFF + (mi * 16 + ri * 8) * E_CH}], {half_reg(d[mi][j][ri], b)};")
    p.emit("L_cols_done:")
    p.emit("bar.sync 0;")

    # ---- row-Toeplitz DWConv: warp = 8-pixel tile x 16 channels, one product = 16 rows x 8 pixels of one channel
    t_ok = p.setp("lt.u32", t, 3)
    ch_half, xw = p.shr32(warp, 2), p.and32(warp, 3)
    toep = p.add64(ptr["pToep"], p.widen(p.add32(p.shl32(ch_half, 13), p.shl32(lane, 4))))
    v_addr = [p.add32(p.add32(smem, p.mad32(p.add32(g, 8 * ri), V_ROW, t4)), p.add32(p.shl32(ch_half, 10), p.shl32(xw, 4))) for ri in range(2)]
    e_addr = [p.add32(p.add32(smem, p.mad32(p.add32(p.add32(g, 8 * ri), t), E_ROW, 0)), p.add32(p.shl32(ch_half, 8), p.shl32(xw, 2)))
              for ri in range(2)]
    words = {}
    for cq in range(2):
        d8 = []
        for c in range(cq * 8, cq * 8 + 8):
            a = []
            for ri in range(2):
                w = [p.reg("b32") for _ in range(3)] + [p.imm32(0)]
                for q in range(3):
                    p.emit(f"ld.shared.b32 {w[q]}, [{v_addr[ri]}+{c * V_CH + q * V_ROW}];")
                p.emit(f"@{t_ok} ld.shared.b32 {w[3]}, [{e_addr[ri]}+{E_OFF + c * E_CH}];")
                a.append(w)
            acc = zero2(p)
            mma32(p, k, acc, a, ldg4(p, toep, None, c * 512))
            d8.append(acc)
        for ri in range(2):
            for xb, sel in ((0, 0x5410), (1, 0x7632)):
                words[ri, xb, cq] = [prmt(p, d8[2 * i][ri], d8[2 * i + 1][ri], sel) for i in range(4)]
    p.emit("bar.sync 0;")   # V is free: it now receives the project input D[unit = y*2 + half][row][32 channels]
    for ri in range(2):
        for xb in range(2):
            xt = p.add32(p.shl32(xw, 3), p.add32(p.shl32(t, 1), xb))
            x4 = p.and32(xt, 15)
            r = p.add32(p.add32(p.shl32(p.shr32(x4, 2), 1), p.and32(x4, 1)), p.shl32(p.and32(p.shr32(x4, 1), 1), 3))
            unit = p.add32(p.shl32(p.add32(g, 8 * ri), 1), p.shr32(xt, 4))
            base = p.add32(smem, p.shl32(unit, 10))
            for ch in range(2):
                sts4(p, p.add32(base, _swz(p, r, p.add32(p.shl32(ch_half, 1), ch))), words[ri, xb, ch])
    p.emit("bar.sync 0;")

    # ---- project + Y * gain (+ head) -------------------------------------------------------------------
    wo = []
    for ni in range(0 if head else 4):
        base = p.add64(ptr["pWo"], p.widen(p.add32(p.shl32(p.add32(n_row_c, 2 * ni), 6), t4)))
        b = [p.reg("b32") for _ in range(4)]
        for q in range(4):
            p.emit(f"ld.global.nc.b32 {b[q]}, [{base}+{16 * q}];")
        wo.append(b)
    gain = ldg4(p, p.add64(ptr["pAttnGain"], t16w))
    if head:
        hb = ldg4(p, p.add64(ptr["pHead"], p.widen(p.add32(p.shl32(g, 6), p.shl32(t, 4)))), p.setp("lt.u32", g, 4))
        hwo = ldg4(p, p.add64(ptr["pWo"], p.widen(p.shl32(lane, 4))))
        h_ok = p.setp("lt.u32", t, 2)
    d_frag = [p.add32(smem, _swz(p, p.and32(lane, 15), p.add32(p.shr32(lane, 4), 2 * h))) for h in range(2)]
    x_in_unit = p.add32(p.shl32(p.shr32(g, 1), 2), p.and32(g, 1))
    if avg_out:
        g_even, quarter, upper = p.setp("eq.u32", p.and32(g, 1), 0), _const(p, 0x34003400), {}
    for r in range(2):
        y = p.add32(tile_y, p.add32(warp2, r))
        for h in range(2):
            u = p.shl32(p.add32(p.shl32(p.add32(warp2, r), 1), h), 10)
            lo, hi = ldm4(p, p.add32(d_frag[0], u)), ldm4(p, p.add32(d_frag[1], u))
            a = [[lo[0], lo[2], hi[0], hi[2]], [lo[1], lo[3], hi[1], hi[3]]]
            if head:
                hd = zero2(p)
                mma32(p, k, hd, a, hwo)
                mma32(p, k, hd, [[_bin(p, "mul", y_words[r, h][ri][ni], gain[ni]) for ni in range(4)] for ri in range(2)], hb)
                o = p.add64(p.add64(ptr["pOut"], p.mad_wide(p.mad32(y, W, p.add32(p.add32(tile_x, x_in_unit), 16 * h)), 8, 0)), p.widen(t4))
                for ri in range(2):
                    p.emit(f"@{h_ok} st.global.b32 [{o}+{ri * 16}], {hd[ri]};")
                continue
            d = [zero2(p) for _ in range(4)]
            for ni in range(4):
                mma32(p, k, d[ni], a, wo[ni])
            res = [[fma_f16x2(p, y_words[r, h][ri][ni], gain[ni], d[ni][ri]) for ni in range(4)] for ri in range(2)]
            pix = p.mad32(y, W, p.add32(p.add32(tile_x, x_in_unit), 16 * h))
            o = p.add64(p.add64(ptr["pOut"], p.mad_wide(pix, 64, 0)), t16w)
            for ri in range(2):
                p.emit(f"st.global.v4.b32 [{o}+{ri * 128}], {{{', '.join(res[ri])}}};")
            if avg_out:   # rows g (even) and g^1 are x-neighbours; tile rows 2*warp and 2*warp+1 are y-neighbours
                def shfl(v):
                    s = p.reg("b32")
                    p.emit(f"shfl.sync.bfly.b32 {s}, {v}, 4, 0x1f, 0xffffffff;")
                    return s
                half_sum = [[_bin(p, "add", w, shfl(w)) for w in res[ri]] for ri in range(2)]
                if r == 0:
                    upper[h] = half_sum
                    continue
                ao = p.add64(p.add64(ptr["pSkip"], p.mad_wide(
                    p.mad32(p.shr32(y, 1), p.shr32(W, 1), p.add32(p.add32(p.shr32(tile_x, 1), p.shr32(x_in_unit, 1)), 8 * h)), 64, 0)), t16w)
                for ri in range(2):
                    v = [_bin(p, "mul", _bin(p, "add", upper[h][ri][i], half_sum[ri][i]), quarter) for i in range(4)]
                    p.emit(f"@{g_even} st.global.v4.b32 [{ao}+{ri * 64}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--source", choices=("std", "up", "lift"), required=True)
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--avg", action="store_true")
    ap.add_argument("--k-step", type=int, choices=(8, 16), default=16)
    ap.add_argument("--max-regs", type=int, default=0)
    ap.add_argument("--target", default="sm_80")
    args = ap.parse_args()
    name, src = make_block_c32_f16(KernelConfig(target=args.target), args.source, args.k_step, args.head, args.avg, args.max_regs or None)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
