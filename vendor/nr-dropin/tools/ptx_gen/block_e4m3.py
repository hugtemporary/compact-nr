"""V1 fused C = 32 block: sm_89+ E4M3 m16n8k32, FP16 accumulate.

One dispatch computes a complete DWConv block, including the stage in front of it:
  X   = source                                      (see SOURCES)
  Y   = SiLU(X @ W1^T) @ W2^T + X * ffn_gain        (hidden 128)
  Out = DWConv3x3(Y @ Wv^T) @ Wo^T + Y * attn_gain  (head variant: Out @ Head^T, 4 channels)

SOURCES
  std  : X [H, W, 32] FP16
  pool : 2x2 average of [2H, 2W, 32] FP16
  up   : bilinear 2x of [H/2, W/2, 32] * in_gain + skip [H, W, 32] * skip_gain
  lift : packed features [H, W, 4 words] (12 E4M3 channels, the last 4 are the constant pCtrl) @ Lift^T

Nothing but the final result is written to video memory: Y would otherwise be stored and read back once per block.
A CTA produces 32 x 16 pixels with 4 warps. The one-pixel halo of the DWConv is recomputed (100 of 612 pixels).

Pixel unit = 16 horizontal pixels. Row r (0..15) of a unit holds pixel x = 4*((r&7)>>1) + (r&1) + 2*(r>>3), so that
one lane ends up with four neighbouring pixels of a channel after the value projection (computed as Wv @ Y^T).
"""

import argparse
from ptxgen import KernelConfig, Ptx
from e4m3_common import (
    and_pred, cvt2, cvt4, dec4, fma_f16x2, handoff, ldg2, ldg4, ldm4, mma_k32, out_row_perm, pack16, perm_weight16, prmt,
    row32_off, silu_f16x2, store_kword_perm, sts4, zero2,
)

SOURCES = ("std", "pool", "up", "lift")
TILE_W, TILE_H = 32, 16
PAD_H = TILE_H + 2
V_ROW = 32 * 32 + 8            # V[y][channel][32 pixels]; +8 B moves consecutive rows to other banks
E_ROW = 32 * 8 + 8             # E[y][channel][x tile][left, right]: the pixels next to each 8-pixel tile
V_OFF = 0
E_OFF = PAD_H * V_ROW          # 18576
W1_OFF = E_OFF + PAD_H * E_ROW + 8   # 23336 -> 16-byte aligned below
W1_OFF = (W1_OFF + 15) & ~15
W2_OFF = W1_OFF + 4096
SHARED = W2_OFF + 4096


def toeplitz_fragment(w9, lane):
    """B fragment of one lane: t = 0..2 -> input row t, pixels 0..7 of the tile; t = 3 -> the pixels at -1 and 8."""
    n, t = lane >> 2, lane & 3

    def at(ky, x):
        kx = x - n + 1
        return int(w9[ky * 3 + kx]) if 0 <= kx < 3 else 0

    if t < 3:
        return [at(t, x) for x in range(8)]
    return [at(0, -1), at(0, 8), at(1, -1), at(1, 8), at(2, -1), at(2, 8), 0, 0]


def _mul2(p, a, b):
    r = p.reg("b32")
    p.emit(f"mul.rn.f16x2 {r}, {a}, {b};")
    return r


def _add2(p, a, b):
    r = p.reg("b32")
    p.emit(f"add.rn.f16x2 {r}, {a}, {b};")
    return r


def _shfl(p, v, mask):
    r = p.reg("b32")
    p.emit(f"shfl.sync.bfly.b32 {r}, {v}, {mask}, 0x1f, 0xffffffff;")
    return r


def _const(p, v):
    r = p.reg("b32")
    p.emit(f"mov.b32 {r}, {v};")
    return r


PARAMS = ["pX", "pSkip", "pInGain", "pSkipGain", "pLift", "pW1", "pW2", "pFfnGain", "pWv", "pToep", "pWo",
          "pAttnGain", "pHead", "pOut"]


def make_block_c32_e4m3(cfg: KernelConfig, source="std", head=False, avg_out=False, max_regs=None, io8=False):
    """All variants share one ABI: 14 pointers (unused ones may be 0), then u32 W, H, ctrl.

    avg_out: additionally writes the 2x2 average of the result to pSkip [H/2, W/2, 32], so that the next block does
    not have to read the full-resolution result back.
    io8: X, skip, Out and the average are stored as E4M3 (32 B per pixel instead of 64), and Y waits for the residual
    in the E4M3 form it was projected from. All arithmetic on them stays FP16.
    W, H: size of the output, multiples of 32 and 16. Grid: (W/32, H/16, 1), Block: 128 threads.
    """
    assert cfg.target in ("sm_89", "sm_120") and source in SOURCES
    name = f"block_c32_{source}{'_head' if head else ''}{'_avg' if avg_out else ''}{'_io8' if io8 else ''}_e4m3_f16acc_ptx"
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(name, [("u64", n) for n in PARAMS] + [("u32", "W"), ("u32", "H"), ("u32", "ctrl")],
            SHARED, 128, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in PARAMS}
    W, H = p.load_param_u32("W"), p.load_param_u32("H")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    tile_x, tile_y = p.shl32(p.special("ctaid.x"), 5), p.shl32(p.special("ctaid.y"), 4)
    smem = p.shared_addr(p.imm32(0))
    t4, t8, t16 = p.shl32(t, 2), p.shl32(t, 3), p.shl32(t, 4)
    t16w = p.widen(t16)
    pix_b = 32 if io8 else 64
    t_io = p.widen(t8) if io8 else t16w

    def ldpix(addr, ok, off=0, raw=False):
        """Channels 8t..8t+7 of a stored pixel as 4 f16x2 words (raw: also the 2 E4M3 words, io8 only)."""
        if not io8:
            return ldg4(p, addr, ok, off)
        w = ldg2(p, addr, ok, off)
        v = dec4(p, w[0]) + dec4(p, w[1])
        return (v, w) if raw else v

    def stpix(addr, off, v, guard=""):
        if io8:
            p.emit(f"{guard}st.global.v2.b32 [{addr}+{off}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
        else:
            p.emit(f"{guard}st.global.v4.b32 [{addr}+{off}], {{{', '.join(v)}}};")

    # ---- weights ---------------------------------------------------------------------------------------
    for i in range(2):
        idx = p.add32(tid, 128 * i)
        src = p.widen(p.shl32(idx, 4))
        r1 = p.shr32(idx, 1)
        store_kword_perm(p, ldg4(p, p.add64(ptr["pW1"], src)), p.and32(idx, 1),
                         lambda ch: p.add32(smem, row32_off(p, r1, ch, W1_OFF)))
        c2 = p.and32(idx, 7)
        d2 = p.add32(p.shl32(p.shr32(c2, 1), 10), row32_off(p, out_row_perm(p, p.shr32(idx, 3)), p.and32(c2, 1), W2_OFF))
        sts4(p, p.add32(smem, d2), perm_weight16(p, ldg4(p, p.add64(ptr["pW2"], src))))
    ffn_gain = ldg4(p, p.add64(ptr["pFfnGain"], t16w))
    n_row_c = p.add32(p.shl32(p.shr32(g, 1), 3), p.and32(g, 1))  # output channel of lane row n = g in tile 0
    wv = []
    base = p.add64(ptr["pWv"], p.widen(p.add32(p.shl32(g, 5), t8)))
    for mi in range(2):
        frag = [None] * 4
        for ri in range(2):
            lo, hi = p.reg("b32"), p.reg("b32")
            p.emit(f"ld.global.nc.v2.b32 {{{lo}, {hi}}}, [{base}+{(mi * 16 + ri * 8) * 32}];")
            frag[ri], frag[ri + 2] = lo, hi
        wv.append(frag)
    if source == "up":
        in_gain, skip_gain = ldg4(p, p.add64(ptr["pInGain"], t16w)), ldg4(p, p.add64(ptr["pSkipGain"], t16w))
        k_nn, k_nf, k_ff = _const(p, 0x38803880), _const(p, 0x32003200), _const(p, 0x2C002C00)  # 9/16, 3/16, 1/16
        in_w, in_h = p.shr32(W, 1), p.shr32(H, 1)
        in_w1, in_h1 = p.sub32(in_w, 1), p.sub32(in_h, 1)
    elif source == "pool":
        k_q = _const(p, 0x34003400)  # 1/4
        in_w2 = p.shl32(W, 1)
    elif source == "lift":
        ctrl = p.load_param_u32("ctrl")
        t_is3 = p.setp("eq.u32", t, 3)
        lift = []
        for ni in range(4):
            b0 = p.reg("b32")
            p.emit(f"ld.global.nc.b32 {b0}, [{p.add64(ptr['pLift'], p.widen(p.add32(p.shl32(p.add32(n_row_c, 2 * ni), 4), t4)))}];")
            lift.append((b0, p.imm32(0)))
    p.emit("bar.sync 0;")

    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    b_off = [p.add32(smem, row32_off(p, p.add32(n_in, 16 * i), n_ch)) for i in range(2)]
    silu = silu_f16x2(p)

    raw8 = {}   # first FP16 word of a pixel -> its stored E4M3 words

    def pixel(y, x):
        """-> 4 f16x2 words of X (channels 8t..8t+7) of one pixel, or the E4M3 lift input for source == lift."""
        ok = and_pred(p, p.setp("lt.u32", y, H), p.setp("lt.u32", x, W))
        if source == "std":
            v = ldpix(p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(y, W, x), pix_b, 0)), t_io), ok, raw=io8)
            if io8:
                raw8[v[0][0]] = v[1]
                return v[0]
            return v
        if source == "lift":
            r = p.imm32(0)
            a = p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(y, W, x), 16, 0)), p.widen(t4))
            p.emit(f"@{ok} ld.global.nc.b32 {r}, [{a}];")
            c = p.selp32(ok, ctrl, 0)
            return p.selp32(t_is3, c, r)
        if source == "pool":
            row = p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(p.shl32(y, 1), in_w2, p.shl32(x, 1)), pix_b, 0)), t_io)
            row2 = p.add64(row, p.mad_wide(in_w2, pix_b, 0))
            a, b = ldpix(row, ok), ldpix(row, ok, pix_b)
            c, d = ldpix(row2, ok), ldpix(row2, ok, pix_b)
            return [_mul2(p, _add2(p, _add2(p, a[i], b[i]), _add2(p, c[i], d[i])), k_q) for i in range(4)]
        # up: near sample (weight 3/4) and far sample (1/4) per axis, clamped at the border
        near, far = [], []
        for v, last in ((y, in_h1), (x, in_w1)):
            nv = p.shr32(v, 1)
            fv = p.sub32(p.add32(nv, p.shl32(p.and32(v, 1), 1)), 1)
            r = p.reg("b32")
            p.emit(f"max.s32 {r}, {fv}, 0;")
            p.emit(f"min.s32 {r}, {r}, {last};")
            near.append(nv)
            far.append(r)

        def src(yy, xx):
            return ldpix(p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(yy, in_w, xx), pix_b, 0)), t_io), ok)

        nn, nf, fn, ff = src(near[0], near[1]), src(near[0], far[1]), src(far[0], near[1]), src(far[0], far[1])
        sk = ldpix(p.add64(p.add64(ptr["pSkip"], p.mad_wide(p.mad32(y, W, x), pix_b, 0)), t_io), ok)
        out = []
        for i in range(4):
            u = fma_f16x2(p, ff[i], k_ff, fma_f16x2(p, _add2(p, nf[i], fn[i]), k_nf, _mul2(p, nn[i], k_nn)))
            out.append(fma_f16x2(p, u, in_gain[i], _mul2(p, sk[i], skip_gain[i])))
        return out

    def ffn(coords):
        """16 pixels -> (Y words [row half][4], Y as E4M3 [row half][low, high])."""
        px = [pixel(y, x) for y, x in coords]
        if source == "lift":
            z = p.imm32(0)
            xt = [zero2(p) for _ in range(4)]
            for ni in range(4):
                mma_k32(p, xt[ni], (px[0], px[1], z, z), lift[ni])
            px = [[xt[ni][ri] for ni in range(4)] for ri in range(2)]
        e = [tuple(raw8[w[0]]) if w[0] in raw8 else (cvt4(p, w[0], w[1]), cvt4(p, w[2], w[3])) for w in px]
        a = (e[0][0], e[1][0], e[0][1], e[1][1])
        out = [zero2(p) for _ in range(4)]
        for sub in range(4):
            h = [zero2(p) for _ in range(4)]
            for i in range(2):
                b = ldm4(p, f"{b_off[i]}+{W1_OFF + sub * 1024}")
                mma_k32(p, h[2 * i], a, (b[0], b[1]))
                mma_k32(p, h[2 * i + 1], a, (b[2], b[3]))
            ha = handoff(p, [[silu(v) for v in tile] for tile in h])
            for i in range(2):
                b = ldm4(p, f"{b_off[i]}+{W2_OFF + sub * 1024}")
                mma_k32(p, out[2 * i], ha, (b[0], b[1]))
                mma_k32(p, out[2 * i + 1], ha, (b[2], b[3]))
        yw = [[fma_f16x2(p, px[ri][ni], ffn_gain[ni], out[ni][ri]) for ni in range(4)] for ri in range(2)]
        return yw, [(cvt4(p, w[0], w[1]), cvt4(p, w[2], w[3])) for w in yw]

    def value(ye):
        """[channel half][pixel tile][row half]: channels 16*mi + 8*ri + g, pixels 2t, 2t+1 of the tile."""
        d = [[zero2(p) for _ in range(2)] for _ in range(2)]
        for mi in range(2):
            for j in range(2):
                mma_k32(p, d[mi][j], wv[mi], ye[j])
        return d

    # Edge copy: pixel 8k is the right neighbour of tile k-1, pixel 8k+7 the left neighbour of tile k+1.
    t_odd = p.setp("ne.u32", p.and32(t, 1), 0)
    e_shift = p.selp32(t_odd, 24, 0)
    g_v, g_e = p.shl32(g, 5), p.shl32(g, 3)

    def row_unit(vy, y, xr):
        """Unit at tile row vy (0..17), x = tile_x + xr (0 / 16): FFN + value -> V and E. Returns the Y words."""
        x0 = p.add32(p.add32(tile_x, xr), p.add32(p.shl32(p.shr32(g, 1), 2), p.and32(g, 1)))
        yw, ye = ffn([(y, x0), (y, p.add32(x0, 2))])
        d = value(ye)
        v = p.add32(p.add32(smem, p.mad32(vy, V_ROW, p.add32(g_v, xr))), t4)
        k = p.add32(xr // 8, p.shr32(t, 1))                     # this lane's word lies in tile k
        kk = p.selp32(t_odd, p.add32(k, 1), p.sub32(k, 1))
        e_ok = p.setp("lt.u32", kk, 4)
        side = p.selp32(t_odd, 0, 1)
        e = p.add32(p.add32(smem, p.mad32(vy, E_ROW, g_e)), p.add32(p.shl32(kk, 1), side))
        for mi in range(2):
            for ri in range(2):
                w = cvt4(p, d[mi][0][ri], d[mi][1][ri])
                c = mi * 16 + ri * 8
                p.emit(f"st.shared.b32 [{v}+{V_OFF + c * 32}], {w};")
                p.emit(f"@{e_ok} st.shared.b8 [{e}+{E_OFF + c * 8}], {p.shr32(w, e_shift)};")
        return ye if io8 else yw

    # Inner units: tile rows 4*warp .. 4*warp+3, both halves; Y stays in registers for the residual.
    warp4 = p.shl32(warp, 2)
    y_words = {}
    for r in range(4):
        vy = p.add32(warp4, r + 1)
        y = p.add32(tile_y, p.add32(warp4, r))
        for h in range(2):
            y_words[r, h] = row_unit(vy, y, 16 * h)
    # Halo rows above and below: 4 units.
    bottom = p.shr32(warp, 1)
    hy = p.sub32(p.mad32(bottom, TILE_H + 1, tile_y), 1)
    hv = p.mul32(bottom, TILE_H + 1)
    left_half = p.setp("eq.u32", p.and32(warp, 1), 0)
    p.emit(f"@!{left_half} bra L_halo_r;")
    row_unit(hv, hy, 0)
    p.emit("bra L_halo_done;")
    p.emit("L_halo_r:")
    row_unit(hv, hy, 16)
    p.emit("L_halo_done:")
    # Halo columns x = -1 and x = 32: 36 pixels in 3 units, they only feed E.
    p.emit(f"@{p.setp('eq.u32', warp, 3)} bra L_cols_done;")
    first = p.shl32(warp, 4)

    def edge_pixel(idx):
        side = p.selp32(p.setp("ge.u32", idx, PAD_H), 1, 0)
        row = p.sub32(idx, p.mul32(side, PAD_H))
        return side, row

    coords = []
    for ri in range(2):
        side, row = edge_pixel(p.add32(first, p.add32(g, 8 * ri)))
        coords.append((p.sub32(p.add32(tile_y, row), 1), p.sub32(p.mad32(side, TILE_W + 1, tile_x), 1)))
    _, ye = ffn(coords)
    d = value(ye)
    for j in range(2):
        for b in range(2):
            idx = p.add32(first, p.add32(p.shl32(t, 1), 8 * j + b))
            side, row = edge_pixel(idx)
            ok = p.setp("lt.u32", idx, 2 * PAD_H)
            e = p.add32(p.add32(smem, p.mad32(row, E_ROW, g_e)), p.mul32(side, 7))   # tile 0 left / tile 3 right
            for mi in range(2):
                for ri in range(2):
                    h8 = cvt2(p, d[mi][j][ri])
                    w = pack16(p, h8, h8)
                    p.emit(f"@{ok} st.shared.b8 [{e}+{E_OFF + (mi * 16 + ri * 8) * 8}], {p.shr32(w, 8 * b)};")
    p.emit("L_cols_done:")
    p.emit("bar.sync 0;")

    # ---- row-Toeplitz DWConv: warp = 8-pixel tile, one MMA = 16 rows x 8 pixels of one channel ----------
    is3 = p.setp("eq.u32", t, 3)
    toep = p.add64(ptr["pToep"], p.widen(p.shl32(lane, 3)))
    v_addr = [p.add32(p.add32(smem, p.mad32(p.add32(p.add32(g, 8 * ri), p.selp32(is3, 0, t)), V_ROW, 0)), p.shl32(warp, 3))
              for ri in range(2)]
    e_addr = [p.add32(p.add32(smem, p.mad32(p.add32(g, 8 * ri), E_ROW, 0)), p.shl32(warp, 1)) for ri in range(2)]
    words = {}
    for cq in range(8):
        dq = []
        for c in range(cq * 4, cq * 4 + 4):
            a = [None] * 4
            for ri in range(2):
                w0, w1 = p.imm32(0), p.imm32(0)
                p.emit(f"@!{is3} ld.shared.v2.b32 {{{w0}, {w1}}}, [{v_addr[ri]}+{V_OFF + c * 32}];")
                ed = []
                for ky in range(3):
                    h = p.reg("b16")
                    p.emit(f"mov.b16 {h}, 0;")
                    p.emit(f"@{is3} ld.shared.b16 {h}, [{e_addr[ri]}+{E_OFF + c * 8 + ky * E_ROW}];")
                    ed.append(h)
                zero = p.reg("b16")
                p.emit(f"mov.b16 {zero}, 0;")
                a[ri] = p.or32(w0, pack16(p, ed[0], ed[1]))
                a[ri + 2] = p.or32(w1, pack16(p, ed[2], zero))
            b0, b1 = p.reg("b32"), p.reg("b32")
            p.emit(f"ld.global.nc.v2.b32 {{{b0}, {b1}}}, [{toep}+{c * 256}];")
            acc = zero2(p)
            mma_k32(p, acc, a, (b0, b1))
            dq.append(acc)
        for ri in range(2):
            lo = pack16(p, cvt2(p, dq[0][ri]), cvt2(p, dq[1][ri]))
            hi = pack16(p, cvt2(p, dq[2][ri]), cvt2(p, dq[3][ri]))
            words[ri, 0, cq] = prmt(p, lo, hi, 0x6420)
            words[ri, 1, cq] = prmt(p, lo, hi, 0x7531)
    p.emit("bar.sync 0;")  # V is free: it now receives the project input D[unit = y*2 + half][row][32 channels]
    for ri in range(2):
        for xb in range(2):
            xt = p.add32(p.shl32(warp, 3), p.add32(p.shl32(t, 1), xb))
            x4 = p.and32(xt, 15)
            r = p.add32(p.add32(p.shl32(p.shr32(x4, 2), 1), p.and32(x4, 1)), p.shl32(p.and32(p.shr32(x4, 1), 1), 3))
            unit = p.add32(p.shl32(p.add32(g, 8 * ri), 1), p.shr32(xt, 4))
            for ch in range(2):
                sts4(p, p.add32(p.add32(smem, p.shl32(unit, 9)), row32_off(p, r, p.imm32(ch))),
                     [words[ri, xb, ch * 4 + i] for i in range(4)])
    p.emit("bar.sync 0;")

    # ---- project + Y * gain (+ head) -------------------------------------------------------------------
    wo = []
    for ni in range(4):
        base = p.add64(ptr["pWo"], p.widen(p.add32(p.shl32(p.add32(n_row_c, 2 * ni), 5), t4)))
        b0, b1 = p.reg("b32"), p.reg("b32")
        p.emit(f"ld.global.nc.b32 {b0}, [{base}];")
        p.emit(f"ld.global.nc.b32 {b1}, [{base}+16];")
        wo.append((b0, b1))
    gain = ldg4(p, p.add64(ptr["pAttnGain"], t16w))
    if head:
        hb = (p.imm32(0), p.imm32(0))
        p.emit(f"@{p.setp('lt.u32', g, 4)} ld.global.nc.v2.b32 {{{hb[0]}, {hb[1]}}}, "
               f"[{p.add64(ptr['pHead'], p.widen(p.add32(p.shl32(g, 5), t8)))}];")
        t_ok = p.setp("lt.u32", t, 2)
    d_frag = p.add32(smem, row32_off(p, p.and32(lane, 15), p.shr32(lane, 4)))
    x_in_unit = p.add32(p.shl32(p.shr32(g, 1), 2), p.and32(g, 1))
    if avg_out:
        g_even, quarter, upper = p.setp("eq.u32", p.and32(g, 1), 0), _const(p, 0x34003400), {}
    for r in range(4):
        y = p.add32(tile_y, p.add32(warp4, r))
        for h in range(2):
            a = ldm4(p, p.add32(d_frag, p.shl32(p.add32(p.shl32(p.add32(warp4, r), 1), h), 9)))
            d = [zero2(p) for _ in range(4)]
            for ni in range(4):
                mma_k32(p, d[ni], a, wo[ni])
            yv = [dec4(p, w[0]) + dec4(p, w[1]) for w in y_words[r, h]] if io8 else y_words[r, h]
            res = [[fma_f16x2(p, yv[ri][ni], gain[ni], d[ni][ri]) for ni in range(4)] for ri in range(2)]
            pix = p.mad32(y, W, p.add32(p.add32(tile_x, x_in_unit), 16 * h))
            if not head:
                o = p.add64(p.add64(ptr["pOut"], p.mad_wide(pix, pix_b, 0)), t_io)
                for ri in range(2):
                    stpix(o, ri * 2 * pix_b, res[ri])
                if avg_out:
                    # Rows g (even) and g^1 are x-neighbours; tile rows r and r+1 (r even) are y-neighbours of this warp.
                    half_sum = [[_add2(p, w, _shfl(p, w, 4)) for w in res[ri]] for ri in range(2)]
                    if r % 2 == 0:
                        upper[h] = half_sum
                    else:
                        ao = p.add64(p.add64(ptr["pSkip"], p.mad_wide(
                            p.mad32(p.shr32(y, 1), p.shr32(W, 1), p.add32(p.add32(p.shr32(tile_x, 1), p.shr32(x_in_unit, 1)), 8 * h)),
                            pix_b, 0)), t_io)
                        for ri in range(2):
                            v = [_mul2(p, _add2(p, upper[h][ri][i], half_sum[ri][i]), quarter) for i in range(4)]
                            stpix(ao, ri * pix_b, v, f"@{g_even} ")
                continue
            ha = (cvt4(p, res[0][0], res[0][1]), cvt4(p, res[1][0], res[1][1]),
                  cvt4(p, res[0][2], res[0][3]), cvt4(p, res[1][2], res[1][3]))
            hd = zero2(p)
            mma_k32(p, hd, ha, hb)
            o = p.add64(p.add64(ptr["pOut"], p.mad_wide(pix, 8, 0)), p.widen(t4))
            for ri in range(2):
                p.emit(f"@{t_ok} st.global.b32 [{o}+{ri * 16}], {hd[ri]};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--source", choices=SOURCES, required=True)
    ap.add_argument("--head", action="store_true")
    ap.add_argument("--avg", action="store_true")
    ap.add_argument("--io8", action="store_true")
    ap.add_argument("--max-regs", type=int, default=0)
    ap.add_argument("--target", default="sm_89")
    args = ap.parse_args()
    name, src = make_block_c32_e4m3(KernelConfig(target=args.target), args.source, args.head, args.avg, args.max_regs or None, args.io8)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
