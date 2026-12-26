"""V1 grouped FFN kernels: sm_89+ E4M3 m16n8k32, FP16 accumulate.

  ffn_expmid_e4m3_f16acc_ptx : fused expand (C -> 4C) + SiLU + grouped mid (128 -> 32 per group), C = 64..256
  mlp_split_l4_e4m3_f16acc_ptx : grouped 64 -> 256 + SiLU + grouped 256 -> 64 (C = 512 split FFN)

Every warp owns 16 rows and keeps them in registers from input to output; shared memory only holds weights.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import swizzle_chunk
from e4m3_common import (
    dec4, ldg2,
    cvt4, fma_f16x2, handoff, ldg4, ldm4, load_a_rows, mma_k32, out_row_perm, perm_weight16, row32_off, silu_f16x2,
    store_kword_perm, sts4, zero2,
)


def _lane_ids(p: Ptx):
    tid = p.special("tid.x")
    lane = p.and32(tid, 31)
    return tid, lane, p.shr32(tid, 5), p.shr32(lane, 2), p.and32(lane, 3)


def _b_rows(p: Ptx, lane):
    """ldmatrix.x4 addressing of two n8 tiles: (row inside 16, 16 B chunk)."""
    return p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)


def make_ffn_expmid_e4m3(cfg: KernelConfig, max_regs=None, o8=False):
    """Out[m, g*32 : +32] = SiLU(In[m, :C] @ W1[g*128 : +128, :C]^T) @ Wmid[g, 32, 128]^T.

    Params: (u64 pIn, u64 pW1, u64 pWmid, u64 pOut, u32 rows, u32 C)
    Grid: (ceil(rows / 128), C / 32, 1), Block: 256 = 8 warps x 16 rows.
    SMEM: 2 x W1 tile [128][64] + Wmid [32][128] = 20480 B.
    """
    assert cfg.target in ("sm_89", "sm_120")
    name = f"ffn_expmid{'_o8' if o8 else ''}_e4m3_f16acc_ptx"   # o8: Out is stored as E4M3
    BT, MID = 8192, 16384
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(name, [("u64", "pIn"), ("u64", "pW1"), ("u64", "pWmid"), ("u64", "pOut"), ("u32", "rows"), ("u32", "C")],
            MID + 4096, 256, max_regs=max_regs or 96)
    p_in, p_w1 = p.load_param_u64("pIn"), p.load_param_u64("pW1")
    p_mid, p_out = p.load_param_u64("pWmid"), p.load_param_u64("pOut")
    rows, C = p.load_param_u32("rows"), p.load_param_u32("C")
    tid, lane, warp, g, t = _lane_ids(p)
    grp = p.special("ctaid.y")
    smem = p.shared_addr(p.imm32(0))
    row0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rowb = p.shl32(C, 1)
    ok, a_base = [], []
    for ri in range(2):
        r = p.add32(row0, 8 * ri)
        ok.append(p.setp("lt.u32", r, rows))
        a_base.append(p.add64(p.add64(p_in, p.mad_wide(r, rowb, 0)), p.widen(p.shl32(t, 4))))

    # Mid weights: [32 out][128 hidden] -> 4 swizzled [32][32 B] tiles, rows in output order, bytes in handoff order.
    m_row, m_ch = p.shr32(tid, 3), p.and32(tid, 7)
    m = ldg4(p, p.add64(p.add64(p_mid, p.mad_wide(grp, 4096, 0)), p.widen(p.shl32(tid, 4))))
    m_dst = p.add32(p.shl32(p.shr32(m_ch, 1), 10), row32_off(p, out_row_perm(p, m_row), p.and32(m_ch, 1), MID))
    sts4(p, p.add32(smem, m_dst), perm_weight16(p, m))

    # W1 tile loader: 128 rows x 64 B, 2 x 16 B per thread.
    b_ch = p.and32(tid, 3)
    b_rows = [p.shr32(tid, 2), p.add32(p.shr32(tid, 2), 64)]
    w1g = p.add64(p.add64(p_w1, p.mad_wide(grp, p.shl32(C, 7), 0)), p.widen(p.shl32(b_ch, 4)))
    b_src = [p.add64(w1g, p.mad_wide(r, C, 0)) for r in b_rows]

    def swz(row, chunk):
        return p.mad32(swizzle_chunk(p, row, chunk), 16, p.shl32(row, 6))

    def fetch(k):
        return [ldg4(p, p.add64(b, p.widen(k))) for b in b_src]

    def put(base, vals):
        for r, v in zip(b_rows, vals):
            store_kword_perm(p, v, b_ch, lambda chunk, r=r: p.add32(base, swz(r, chunk)))

    n_in, n_ch = _b_rows(p, lane)
    cur, nxt = p.reg("b32"), p.reg("b32")
    p.emit(f"mov.b32 {cur}, {smem};")
    p.emit(f"add.u32 {nxt}, {smem}, {BT};")
    k = p.imm32(0)
    put(cur, fetch(k))
    p.emit("bar.sync 0;")
    acc = [zero2(p) for _ in range(16)]

    p.emit("L_k:")
    kn = p.add32(k, 64)
    more = p.setp("lt.u32", kn, C)
    p.emit(f"@!{more} bra L_nopre;")
    put(nxt, fetch(kn))
    p.emit("L_nopre:")
    k2 = p.widen(p.shl32(k, 1))
    for kk in range(2):
        a = load_a_rows(p, [p.add64(b, k2) for b in a_base], ok, kk * 64)[0]
        ch = p.add32(n_ch, kk * 2)
        for np_ in range(8):
            b = ldm4(p, p.add32(cur, swz(p.add32(n_in, np_ * 16), ch)))
            mma_k32(p, acc[2 * np_], a, (b[0], b[1]))
            mma_k32(p, acc[2 * np_ + 1], a, (b[2], b[3]))
    p.emit(f"@!{more} bra L_mid;")
    p.emit("bar.sync 0;")
    s = p.reg("b32")
    p.emit(f"mov.b32 {s}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {s};")
    p.emit(f"mov.b32 {k}, {kn};")
    p.emit("bra L_k;")

    p.emit("L_mid:")
    out = [zero2(p) for _ in range(4)]
    silu = silu_f16x2(p)
    for sub in range(4):
        a = handoff(p, [[silu(acc[sub * 4 + ni][ri]) for ri in range(2)] for ni in range(4)])
        for np_ in range(2):
            b = ldm4(p, p.add32(smem, row32_off(p, p.add32(n_in, np_ * 16), n_ch, MID + sub * 1024)))
            mma_k32(p, out[2 * np_], a, (b[0], b[1]))
            mma_k32(p, out[2 * np_ + 1], a, (b[2], b[3]))
    for ri in range(2):
        r = p.add32(row0, 8 * ri)
        v = [out[ni][ri] for ni in range(4)]
        if o8:
            o = p.add64(p.add64(p_out, p.mad_wide(r, C, 0)), p.widen(p.add32(p.shl32(grp, 5), p.shl32(t, 3))))
            p.emit(f"@{ok[ri]} st.global.v2.b32 [{o}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
            continue
        o = p.add64(p.add64(p_out, p.mad_wide(r, rowb, 0)), p.widen(p.add32(p.shl32(grp, 6), p.shl32(t, 4))))
        p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}], {{{', '.join(out[ni][ri] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def make_mlp_split_l4_e4m3(cfg: KernelConfig, max_regs=None, io8=False):
    """Out[m, g, 64] = SiLU(In[m, g, 64] @ W1[g, 256, 64]^T) @ W2[g, 64, 256]^T (In == Out allowed).

    Params: (u64 pIn, u64 pW1, u64 pW2, u64 pOut, u32 rows, u32 groups)
    Grid: (ceil(rows / 128), groups, 1), Block: 256 = 8 warps x 16 rows. SMEM: W1 + W2 = 32768 B.
    """
    assert cfg.target in ("sm_89", "sm_120")
    name = f"mlp_split_l4{'_io8' if io8 else ''}_e4m3_f16acc_ptx"   # io8: In and Out are stored as E4M3
    W2 = 16384
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(name, [("u64", "pIn"), ("u64", "pW1"), ("u64", "pW2"), ("u64", "pOut"), ("u32", "rows"), ("u32", "groups")],
            32768, 256, max_regs=max_regs)
    p_in, p_w1 = p.load_param_u64("pIn"), p.load_param_u64("pW1")
    p_w2, p_out = p.load_param_u64("pW2"), p.load_param_u64("pOut")
    rows, groups = p.load_param_u32("rows"), p.load_param_u32("groups")
    tid, lane, warp, g, t = _lane_ids(p)
    grp = p.special("ctaid.y")
    smem = p.shared_addr(p.imm32(0))
    row0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    io_off = p.widen(p.add32(p.shl32(grp, 6 if io8 else 7), p.shl32(t, 3 if io8 else 4)))
    ok, off = [], []
    for ri in range(2):
        r = p.add32(row0, 8 * ri)
        ok.append(p.setp("lt.u32", r, rows))
        off.append(p.add64(p.mad_wide(r, p.shl32(groups, 6 if io8 else 7), 0), io_off))
    w1g, w2g = p.add64(p_w1, p.mad_wide(grp, 16384, 0)), p.add64(p_w2, p.mad_wide(grp, 16384, 0))

    def swz(row, chunk):
        return p.mad32(swizzle_chunk(p, row, chunk), 16, p.shl32(row, 6))

    for i in range(4):
        idx = p.add32(tid, i * 256)
        src = p.widen(p.shl32(idx, 4))
        r, ch = p.shr32(idx, 2), p.and32(idx, 3)
        store_kword_perm(p, ldg4(p, p.add64(w1g, src)), ch, lambda chunk: p.add32(smem, swz(r, chunk)))
        r2, ch2 = p.shr32(idx, 4), p.and32(idx, 15)
        d = p.add32(p.shl32(p.shr32(ch2, 1), 11), row32_off(p, out_row_perm(p, r2), p.and32(ch2, 1), W2))
        sts4(p, p.add32(smem, d), perm_weight16(p, ldg4(p, p.add64(w2g, src))))
    p.emit("bar.sync 0;")

    n_in, n_ch = _b_rows(p, lane)
    if io8:
        e = [[ldg2(p, p.add64(p_in, o), k, kk * 32) for o, k in zip(off, ok)] for kk in range(2)]
        a_in = [(w[0][0], w[1][0], w[0][1], w[1][1]) for w in e]
    else:
        a_in = [load_a_rows(p, [p.add64(p_in, o) for o in off], ok, kk * 64)[0] for kk in range(2)]
    out = [zero2(p) for _ in range(8)]
    silu = silu_f16x2(p)
    for sub in range(8):
        h = [zero2(p) for _ in range(4)]
        for kk in range(2):
            for np_ in range(2):
                b = ldm4(p, p.add32(smem, swz(p.add32(n_in, sub * 32 + np_ * 16), p.add32(n_ch, kk * 2))))
                mma_k32(p, h[2 * np_], a_in[kk], (b[0], b[1]))
                mma_k32(p, h[2 * np_ + 1], a_in[kk], (b[2], b[3]))
        a = handoff(p, [[silu(x) for x in tile] for tile in h])
        for np_ in range(4):
            b = ldm4(p, p.add32(smem, row32_off(p, p.add32(n_in, np_ * 16), n_ch, W2 + sub * 2048)))
            mma_k32(p, out[2 * np_], a, (b[0], b[1]))
            mma_k32(p, out[2 * np_ + 1], a, (b[2], b[3]))
    for ri in range(2):
        for nb in range(2):
            if io8:
                v = [out[nb * 4 + ni][ri] for ni in range(4)]
                p.emit(f"@{ok[ri]} st.global.v2.b32 [{p.add64(p_out, off[ri])}+{nb * 32}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
                continue
            p.emit(f"@{ok[ri]} st.global.v4.b32 [{p.add64(p_out, off[ri])}+{nb * 64}], "
                   f"{{{', '.join(out[nb * 4 + ni][ri] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def make_ffn_c64_e4m3(cfg: KernelConfig, n2=192, up=False, rounds=4, max_regs=None, io8=False):
    """Complete C = 64 FFN plus the projection that follows it, all in registers (one 16-row unit per warp and round):

      H = SiLU(X @ W1^T)  [2 groups x 128]    M = H_g @ Wmid[g]^T  [2 x 32]
      Y = M @ W3^T + X * gain  (stored FP16)  Out2 = Y @ W4^T  (QKV: n2 = 192, value: n2 = 64, none: n2 = 0)

    io8: X (or the skip when up), Y and Out2 are stored as E4M3; the half-resolution input of up stays FP16.
    up = True: X = bilinear 2x of pX [H/2, W/2, 64] + pSkip [H, W, 64] * pSkipGain, otherwise pX is X itself.
    Params: (u64 pX, pSkip, pSkipGain, pW1, pWmid, pW3, pGain, pW4, pY, pOut2, u32 rows, u32 W)
    Grid: (ceil(rows / (128 * rounds)), 1, 1), Block: 256. SMEM: weights only.
    """
    assert cfg.target in ("sm_89", "sm_120") and n2 in (0, 64, 192)
    name = f"ffn_c64_{'up_' if up else ''}{ {0: 'only', 64: 'value', 192: 'qkv'}[n2]}{'_io8' if io8 else ''}_e4m3_f16acc_ptx"
    MID, W3, W4 = 16384, 16384 + 8192, 16384 + 8192 + 4096
    p = Ptx(target=cfg.target, version="8.7")
    ptrs = ["pX", "pSkip", "pSkipGain", "pW1", "pWmid", "pW3", "pGain", "pW4", "pY", "pOut2"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "rows"), ("u32", "W")], W4 + n2 * 64, 256, max_regs=max_regs or 128)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    rows, W = p.load_param_u32("rows"), p.load_param_u32("W")
    tid, lane, warp, g, t = _lane_ids(p)
    smem = p.shared_addr(p.imm32(0))
    t16w = p.widen(p.shl32(t, 4))
    pix_b, t_io = (64, p.widen(p.shl32(t, 3))) if io8 else (128, t16w)
    raw8 = {}   # first FP16 word -> the stored E4M3 words

    def ldpix(addr, o, blk):
        if not io8:
            return ldg4(p, addr, o, 64 * blk)
        w = ldg2(p, addr, o, 32 * blk)
        v = dec4(p, w[0]) + dec4(p, w[1])
        raw8[v[0]] = w
        return v

    def stpix(addr, o, blk, v):
        if io8:
            e = (cvt4(p, v[0], v[1]), cvt4(p, v[2], v[3]))
            p.emit(f"@{o} st.global.v2.b32 [{addr}+{32 * blk}], {{{e[0]}, {e[1]}}};")
            raw8[v[0]] = e
        else:
            p.emit(f"@{o} st.global.v4.b32 [{addr}+{64 * blk}], {{{', '.join(v)}}};")

    def swz(row, chunk):
        return p.mad32(swizzle_chunk(p, row, chunk), 16, p.shl32(row, 6))

    def load_kword(src, n_rows, dst, perm_rows):
        """[n_rows][64] weights, K in load_a_rows order."""
        for i in range(n_rows // 64):
            idx = p.add32(tid, 256 * i)
            r = p.shr32(idx, 2)
            rr = out_row_perm(p, r) if perm_rows else r
            store_kword_perm(p, ldg4(p, p.add64(src, p.widen(p.shl32(idx, 4)))), p.and32(idx, 3),
                             lambda ch: p.add32(smem, p.add32(swz(rr, ch), dst)))

    load_kword(ptr["pW1"], 256, 0, False)
    load_kword(ptr["pW4"], n2, W4, True)
    for i in range(2):   # mid: group i, [32 out][128 hidden] -> 4 tiles of [32][32 B]
        src = p.add64(ptr["pWmid"], p.widen(p.add32(p.shl32(tid, 4), 4096 * i)))
        ch = p.and32(tid, 7)
        # mid output feeds the contract A fragment through handoff(): rows stay in natural order there
        d = p.add32(p.shl32(p.shr32(ch, 1), 10), row32_off(p, p.shr32(tid, 3), p.and32(ch, 1), MID + 4096 * i))
        sts4(p, p.add32(smem, d), perm_weight16(p, ldg4(p, src)))
    ch = p.and32(tid, 3)  # contract: [64 out][64 mid] -> 2 tiles (one per group) of [64][32 B]
    d = p.add32(p.shl32(p.shr32(ch, 1), 11), row32_off(p, out_row_perm(p, p.shr32(tid, 2)), p.and32(ch, 1), W3))
    sts4(p, p.add32(smem, d), perm_weight16(p, ldg4(p, p.add64(ptr["pW3"], p.widen(p.shl32(tid, 4))))))
    gain = [ldg4(p, p.add64(ptr["pGain"], t16w), None, 64 * b) for b in range(2)]
    if up:
        sgain = [ldg4(p, p.add64(ptr["pSkipGain"], t16w), None, 64 * b) for b in range(2)]
        k_w = []
        for v in (0x38803880, 0x32003200, 0x2C002C00):  # 9/16, 3/16, 1/16
            r = p.reg("b32")
            p.emit(f"mov.b32 {r}, {v};")
            k_w.append(r)
        in_w = p.shr32(W, 1)
        H = p.reg("b32")
        p.emit(f"div.u32 {H}, {rows}, {W};")
        in_h1, in_w1 = p.sub32(p.shr32(H, 1), 1), p.sub32(in_w, 1)
    p.emit("bar.sync 0;")

    n_in, n_ch = _b_rows(p, lane)
    b64 = {(kk, i): p.add32(smem, swz(p.add32(n_in, 16 * i), p.add32(n_ch, 2 * kk))) for kk in range(2) for i in range(2)}
    b32 = [p.add32(smem, row32_off(p, p.add32(n_in, 16 * i), n_ch)) for i in range(2)]
    silu = silu_f16x2(p)
    block = p.special("ctaid.x")
    row = p.add32(p.mad32(block, 128 * rounds, p.shl32(warp, 4)), g)
    end = p.mad32(block, 128 * rounds, 128 * rounds)
    p.emit("L_row:")
    rr = [row, p.add32(row, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]
    if not up:
        bases = [p.add64(p.add64(ptr["pX"], p.mad_wide(r, pix_b, 0)), t_io) for r in rr]
        xw = [[ldpix(b, o, blk) for blk in range(2)] for b, o in zip(bases, ok)]
    else:
        xw = []
        for r, o in zip(rr, ok):
            y = p.reg("b32")
            p.emit(f"div.u32 {y}, {r}, {W};")
            x = p.sub32(r, p.mul32(y, W))
            nf = []
            for v, last in ((y, in_h1), (x, in_w1)):
                nv = p.shr32(v, 1)
                fv = p.reg("b32")
                p.emit(f"max.s32 {fv}, {p.sub32(p.add32(nv, p.shl32(p.and32(v, 1), 1)), 1)}, 0;")
                p.emit(f"min.s32 {fv}, {fv}, {last};")
                nf.append((nv, fv))
            pts = [p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(yy, in_w, xx), 128, 0)), t16w)
                   for yy, xx in ((nf[0][0], nf[1][0]), (nf[0][0], nf[1][1]), (nf[0][1], nf[1][0]), (nf[0][1], nf[1][1]))]
            sk = p.add64(p.add64(ptr["pSkip"], p.mad_wide(r, pix_b, 0)), t_io)
            blks = []
            for blk in range(2):
                nn, a, b, ff = (ldg4(p, q, o, 64 * blk) for q in pts)
                s = ldpix(sk, o, blk)
                w = []
                for i in range(4):
                    m, e = p.reg("b32"), p.reg("b32")
                    p.emit(f"mul.rn.f16x2 {m}, {nn[i]}, {k_w[0]};")
                    p.emit(f"add.rn.f16x2 {e}, {a[i]}, {b[i]};")
                    u = fma_f16x2(p, ff[i], k_w[2], fma_f16x2(p, e, k_w[1], m))
                    w.append(fma_f16x2(p, s[i], sgain[blk][i], u))
                blks.append(w)
            xw.append(blks)

    def a_frags(w):
        out = []
        for blk in range(2):
            e = [raw8.get(w[ri][blk][0]) or (cvt4(p, w[ri][blk][0], w[ri][blk][1]), cvt4(p, w[ri][blk][2], w[ri][blk][3])) for ri in range(2)]
            out.append((e[0][0], e[1][0], e[0][1], e[1][1]))
        return out

    def gemm64(a, base, blk):
        """32 output columns of a [.., 64] weight block starting at row 32 * blk."""
        d = [zero2(p) for _ in range(4)]
        for kk in range(2):
            for i in range(2):
                b = ldm4(p, f"{b64[kk, i]}+{base + blk * 32 * 64}")
                mma_k32(p, d[2 * i], a[kk], (b[0], b[1]))
                mma_k32(p, d[2 * i + 1], a[kk], (b[2], b[3]))
        return d

    xa = a_frags(xw)
    mids = []
    for grp in range(2):
        m = [zero2(p) for _ in range(4)]
        for sub in range(4):
            h = gemm64(xa, 0, grp * 4 + sub)
            ha = handoff(p, [[silu(v) for v in tile] for tile in h])
            for i in range(2):
                b = ldm4(p, f"{b32[i]}+{MID + grp * 4096 + sub * 1024}")
                mma_k32(p, m[2 * i], ha, (b[0], b[1]))
                mma_k32(p, m[2 * i + 1], ha, (b[2], b[3]))
        mids.append(handoff(p, m))
    yw = [[None, None], [None, None]]
    for blk in range(2):
        d = [zero2(p) for _ in range(4)]
        for grp in range(2):
            for i in range(2):
                b = ldm4(p, f"{b32[i]}+{W3 + grp * 2048 + blk * 1024}")
                mma_k32(p, d[2 * i], mids[grp], (b[0], b[1]))
                mma_k32(p, d[2 * i + 1], mids[grp], (b[2], b[3]))
        for ri in range(2):
            yw[ri][blk] = [fma_f16x2(p, xw[ri][blk][ni], gain[blk][ni], d[ni][ri]) for ni in range(4)]
    for ri in range(2):
        o = p.add64(p.add64(ptr["pY"], p.mad_wide(rr[ri], pix_b, 0)), t_io)
        for blk in range(2):
            stpix(o, ok[ri], blk, yw[ri][blk])
    ya = a_frags(yw)
    outs = [p.add64(p.add64(ptr["pOut2"], p.mad_wide(r, n2 if io8 else 2 * n2, 0)), t_io) for r in rr]
    for blk in range(n2 // 32):
        d = gemm64(ya, W4, blk)
        for ri in range(2):
            stpix(outs[ri], ok[ri], blk, [d[ni][ri] for ni in range(4)])
    p.emit(f"add.u32 {row}, {row}, 128;")
    p.emit(f"@{p.setp('lt.u32', row, end)} bra L_row;")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--variant", choices=["expmid", "split_l4", "c64_only", "c64_value", "c64_up_only"], required=True)
    ap.add_argument("--io8", action="store_true")
    ap.add_argument("--target", default="sm_89")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    if args.variant.startswith("c64"):
        name, src = make_ffn_c64_e4m3(cfg, n2=64 if args.variant == "c64_value" else 0, up="up" in args.variant, io8=args.io8)
    else:
        name, src = make_ffn_expmid_e4m3(cfg, o8=args.io8) if args.variant == "expmid" else make_mlp_split_l4_e4m3(cfg, io8=args.io8)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
