# MIT License
#
# Copyright (c) 2026 maan
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# Adapted in structure from reference/open-dlss/scripts/ptx/qkv_e4m3.py
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for sm_89+ E4M3 f16acc.

"""Stage 2 V1: sm_89+ E4M3 8x8 windowed cosine attention PTX generator (f16acc)."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import pack_f32x2_to_f16x2_sm75, swizzle_chunk, unpack_f16x2_to_f32
from win_attn_f16 import shfl_bfly_f32
from e4m3_common import (
    WindowSoftmax, dec4, ldg2,
    and_pred, cvt2, cvt4, f32op, fma_f16x2, handoff, ldg4, ldm4, mma_k32, out_row_perm, pack16, perm_weight16,
    prmt, row32_off, split_even_odd, store_kword_perm, sts4, zero2,
)


def make_window_attn_e4m3(cfg: KernelConfig, max_regs=None, o8=False):
    """Shifted 8x8 windowed cosine attention (64 tokens/window, head_dim=32), E4M3 m16n8k32 f16acc.

    Same parameter ABI, token order, bias, shift and softmax ramp as window_attn_f16_ptx:
      (u64 pQkv, u64 pTemp, u64 pBias, u64 pOut, u32 W, u32 H, u32 heads, u32 top, u32 left)
      QKV  : [H, W, heads, 3, 32] FP16,  Bias : [heads, 64, 64] FP16,  Out : [H, W, heads*32] FP16
    Out-of-frame tokens are zero vectors that still count through the bias.
    Grid: (cols, rows, heads), Block: (128, 1, 1) = 4 warps (16 query tokens/warp).
    SMEM: sQ + sK + sV, 64 x 32 B each = 6144 B. Probabilities go C -> A fragment in registers.
    """
    assert cfg.target in ("sm_89", "sm_120")
    THREADS = 128
    Q_OFF, K_OFF, V_OFF = 0, 2048, 4096
    SHARED_BYTES = 6144

    name = f"window_attn{'_o8' if o8 else ''}_e4m3_f16acc_ptx"   # o8: Out is stored as E4M3
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(
        name,
        [("u64", "pQkv"), ("u64", "pTemp"), ("u64", "pBias"), ("u64", "pOut"),
         ("u32", "W"), ("u32", "H"), ("u32", "heads"), ("u32", "top"), ("u32", "left")],
        SHARED_BYTES, THREADS, max_regs=max_regs,
    )
    p_qkv = p.load_param_u64("pQkv")
    p_temp = p.load_param_u64("pTemp")
    p_bias = p.load_param_u64("pBias")
    p_out = p.load_param_u64("pOut")
    W = p.load_param_u32("W")
    H = p.load_param_u32("H")
    heads = p.load_param_u32("heads")
    top = p.load_param_u32("top")
    left = p.load_param_u32("left")

    tid = p.special("tid.x")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    g = p.shr32(lane, 2)
    t = p.and32(lane, 3)
    wx8 = p.shl32(p.special("ctaid.x"), 3)
    wy8 = p.shl32(p.special("ctaid.y"), 3)
    head = p.special("ctaid.z")
    smem = p.shared_addr(p.imm32(0))

    th = p.reg("b16")
    p.emit(f"ld.global.nc.b16 {th}, [{p.add64(p_temp, p.widen(p.shl32(head, 1)))}];")
    temp_f = p.reg("f32")
    p.emit(f"cvt.f32.f16 {temp_f}, {th};")

    def token_pixel(tok):
        """Token order (2_yc, 2_xc, 4_yf, 4_xf) -> (inside predicate, pixel index)."""
        ty = p.or32(p.shl32(p.shr32(tok, 5), 2), p.and32(p.shr32(tok, 2), 3))
        tx = p.or32(p.shl32(p.and32(p.shr32(tok, 4), 1), 2), p.and32(tok, 3))
        iy = p.sub32(p.add32(wy8, ty), top)
        ix = p.sub32(p.add32(wx8, tx), left)
        ok = and_pred(p, p.setp("lt.u32", iy, H), p.setp("lt.u32", ix, W))
        return ok, p.mad32(iy, W, ix)

    # --- Load: 2 threads per token (16 channels each), cosine norm in FP32, E4M3 into SMEM ---
    r_ld = p.shr32(tid, 1)
    c_ld = p.and32(tid, 1)
    ld_ok, ld_pix = token_pixel(r_ld)
    src_off = p.add32(p.mul32(head, 192), p.shl32(c_ld, 5))
    src = p.add64(p.add64(p_qkv, p.mad_wide(ld_pix, p.mul32(heads, 192), 0)), p.widen(src_off))
    dst = p.add32(smem, row32_off(p, r_ld, c_ld))

    def load_plane(plane, dst_off, scale):
        f = ldg4(p, src, ld_ok, plane * 64) + ldg4(p, src, ld_ok, plane * 64 + 16)
        if scale is not None:
            vals, ss = [], p.reg("f32")
            p.emit(f"mov.f32 {ss}, 0f00000000;")
            for rr in f:
                a, b = unpack_f16x2_to_f32(p, rr)
                vals.append((a, b))
                p.emit(f"fma.rn.f32 {ss}, {a}, {a}, {ss};")
                p.emit(f"fma.rn.f32 {ss}, {b}, {b}, {ss};")
            nsq = f32op(p, "add.f32", ss, shfl_bfly_f32(p, ss, 1))
            den = f32op(p, "max.f32", f32op(p, "sqrt.approx.f32", nsq), "0f3C000000")  # 2^-7
            inv = f32op(p, "div.full.f32", scale, den)
            f = [pack_f32x2_to_f16x2_sm75(p, f32op(p, "mul.f32", a, inv), f32op(p, "mul.f32", b, inv))
                 for a, b in vals]
        e = [cvt4(p, f[2 * i], f[2 * i + 1]) for i in range(4)]
        sts4(p, f"{dst}+{dst_off}", e)

    one = p.reg("f32")
    p.emit(f"mov.f32 {one}, 0f3F800000;")
    load_plane(0, Q_OFF, temp_f)
    load_plane(1, K_OFF, one)
    load_plane(2, V_OFF, None)
    p.emit("bar.sync 0;")

    # --- QK^T + bias -> softmax ramp weights (FP32), 64 keys = 2 x 32 ---
    q_row = p.mad32(warp, 16, p.and32(lane, 15))
    q_frag = ldm4(p, p.add32(smem, row32_off(p, q_row, p.shr32(lane, 4), Q_OFF)))
    toks = [p.mad32(warp, 16, g), None]
    toks[1] = p.add32(toks[0], 8)
    bias_base = [
        p.add64(p_bias, p.widen(p.add32(p.shl32(head, 13), p.add32(p.shl32(tk, 7), p.shl32(t, 2)))))
        for tk in toks
    ]
    n_sub, n_ch, n_grp = p.and32(lane, 7), p.and32(p.shr32(lane, 3), 1), p.shr32(lane, 4)
    sm = WindowSoftmax(p)
    wts = [[None] * 8, [None] * 8]
    for ksub in range(2):
        s = [zero2(p) for _ in range(4)]
        for npair in range(2):
            rn = p.add32(p.mad32(n_grp, 8, ksub * 32 + npair * 16), n_sub)
            kf = ldm4(p, p.add32(smem, row32_off(p, rn, n_ch, K_OFF)))
            mma_k32(p, s[2 * npair], q_frag, (kf[0], kf[1]))
            mma_k32(p, s[2 * npair + 1], q_frag, (kf[2], kf[3]))
        for ni in range(4):
            for ri in range(2):
                bp = p.reg("b32")
                p.emit(f"ld.global.nc.b32 {bp}, [{bias_base[ri]}+{(ksub * 32 + ni * 8) * 2}];")
                wts[ri][ksub * 4 + ni] = sm.weights(s[ni][ri], bp)
    inv = [sm.inverse_sum(wts[ri], shfl_bfly_f32) for ri in range(2)]

    # --- P @ V: normalised probabilities handed over in registers, V through ldmatrix.trans ---
    out = [[zero2(p), zero2(p)] for _ in range(2)]  # [d half][even/odd d]
    v_key, v_grp = p.and32(lane, 7), p.shr32(lane, 3)
    for ksub in range(2):
        tiles = []
        for ni in range(4):
            tiles.append([sm.scale(wts[ri][ksub * 4 + ni], inv[ri]) for ri in range(2)])
        pf = handoff(p, tiles)
        vr = p.add32(p.mad32(v_grp, 8, ksub * 32), v_key)
        for dh in range(2):
            even, odd = split_even_odd(
                p, ldm4(p, p.add32(smem, row32_off(p, vr, p.imm32(dh), V_OFF)), trans=True))
            mma_k32(p, out[dh][0], pf, even)
            mma_k32(p, out[dh][1], pf, odd)

    for ri in range(2):
        ok, pix = token_pixel(toks[ri])
        base = p.add64(p.add64(p_out, p.mad_wide(pix, p.shl32(heads, 5 if o8 else 6), 0)),
                       p.widen(p.add32(p.shl32(head, 5 if o8 else 6), p.shl32(t, 2 if o8 else 3))))
        for dh in range(2):
            e, o = out[dh][0][ri], out[dh][1][ri]
            if o8:
                p.emit(f"@{ok} st.global.b32 [{base}+{dh * 16}], {cvt4(p, prmt(p, e, o, 0x5410), prmt(p, e, o, 0x7632))};")
                continue
            p.emit(f"@{ok} st.global.v2.b32 [{base}+{dh * 32}], "
                   f"{{{prmt(p, e, o, 0x5410)}, {prmt(p, e, o, 0x7632)}}};")
    p.emit("ret;")
    return name, p.finish()


def make_window_block_c64_e4m3(cfg: KernelConfig, rounds=4, max_regs=None, io8=False):
    """C = 64 window attention from Y to the block output in one kernel (2 heads, 64 tokens per window):
      QKV = Y @ Wqkv^T,  ctx = softmax(cos(Q, K) * temp + bias) @ V,  Out = ctx @ Wo^T + Y * gain
    Only Y is read and only Out is written; K and V pass through shared memory, everything else stays in registers.

    Params: (u64 pY, pWqkv, pTemp, pBias, pWo, pGain, pOut, u32 W, u32 H, u32 top, u32 left)
      Y, Out [H, W, 64] FP16;  Wqkv [2 heads x (Q, K, V) x 32, 64], Wo [64, 64] E4M3;  Bias [2, 64, 64] FP16
    Grid: (ceil(windows / rounds), 1, 1), Block: 128 = 4 warps x 16 tokens. Out must not alias Y.
    """
    assert cfg.target in ("sm_89", "sm_120")
    name = f"window_block_c64{'_io8' if io8 else ''}_e4m3_f16acc_ptx"   # io8: Y and Out are stored as E4M3
    WO, KEY, VAL = 12288, 16384, 18432
    p = Ptx(target=cfg.target, version="8.7")
    ptrs = ["pY", "pWqkv", "pTemp", "pBias", "pWo", "pGain", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", n) for n in ("W", "H", "top", "left")], 20480, 128, max_regs=max_regs or 152)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    W, H, top, left = (p.load_param_u32(n) for n in ("W", "H", "top", "left"))
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    smem = p.shared_addr(p.imm32(0))
    t16w = p.widen(p.shl32(t, 4))

    def swz(row, chunk):
        return p.mad32(swizzle_chunk(p, row, chunk), 16, p.shl32(row, 6))

    for i in range(6):
        idx = p.add32(tid, 128 * i)
        rr = p.shr32(idx, 2)
        store_kword_perm(p, ldg4(p, p.add64(ptr["pWqkv"], p.widen(p.shl32(idx, 4)))), p.and32(idx, 3),
                         lambda ch: p.add32(smem, swz(rr, ch)))
    for i in range(2):  # project: [64 out][64 ctx] -> one [64][32 B] tile per head
        idx = p.add32(tid, 128 * i)
        ch = p.and32(idx, 3)
        d = p.add32(p.shl32(p.shr32(ch, 1), 11), row32_off(p, out_row_perm(p, p.shr32(idx, 2)), p.and32(ch, 1), WO))
        sts4(p, p.add32(smem, d), perm_weight16(p, ldg4(p, p.add64(ptr["pWo"], p.widen(p.shl32(idx, 4))))))
    gain = [ldg4(p, p.add64(ptr["pGain"], t16w), None, 64 * b) for b in range(2)]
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
    p.emit("bar.sync 0;")

    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    b64 = {(kk, i): p.add32(smem, swz(p.add32(n_in, 16 * i), p.add32(n_ch, 2 * kk))) for kk in range(2) for i in range(2)}
    b32 = [p.add32(smem, row32_off(p, p.add32(n_in, 16 * i), n_ch)) for i in range(2)]
    v_row = p.mad32(p.shr32(lane, 3), 8, p.and32(lane, 7))
    v_adr = [p.add32(smem, row32_off(p, v_row, p.imm32(dh), VAL)) for dh in range(2)]
    toks = [p.mad32(warp, 16, g), p.mad32(warp, 16, p.add32(g, 8))]
    kv_dst = [[p.add32(p.add32(smem, row32_off(p, tk, p.imm32(c))), p.shl32(t, 2)) for c in range(2)] for tk in toks]
    bias = [p.add64(ptr["pBias"], p.widen(p.add32(p.shl32(tk, 7), p.shl32(t, 2)))) for tk in toks]
    win = p.mul32(p.special("ctaid.x"), rounds)
    end = p.add32(win, rounds)

    p.emit("L_win:")
    p.emit(f"@{p.setp('ge.u32', win, n_win)} bra L_done;")
    wy, wx = p.reg("b32"), p.reg("b32")
    p.emit(f"div.u32 {wy}, {win}, {cols};")
    p.emit(f"mul.lo.u32 {wx}, {wy}, {cols};")
    p.emit(f"sub.u32 {wx}, {win}, {wx};")
    ok, off, yw, raw = [], [], [], []
    for tk in toks:
        ty = p.or32(p.shl32(p.shr32(tk, 5), 2), p.and32(p.shr32(tk, 2), 3))
        tx = p.or32(p.shl32(p.and32(p.shr32(tk, 4), 1), 2), p.and32(tk, 3))
        iy, ix = p.sub32(p.mad32(wy, 8, ty), top), p.sub32(p.mad32(wx, 8, tx), left)
        ok.append(and_pred(p, p.setp("lt.u32", iy, H), p.setp("lt.u32", ix, W)))
        off.append(p.add64(p.mad_wide(p.mad32(iy, W, ix), 64 if io8 else 128, 0), p.widen(p.shl32(t, 3)) if io8 else t16w))
        a = p.add64(ptr["pY"], off[-1])
        if io8:
            raw.append([ldg2(p, a, ok[-1], 32 * b) for b in range(2)])
            yw.append([dec4(p, w[0]) + dec4(p, w[1]) for w in raw[-1]])
        else:
            yw.append([ldg4(p, a, ok[-1], 64 * b) for b in range(2)])
    ya = []
    for b in range(2):
        if io8:
            ya.append((raw[0][b][0], raw[1][b][0], raw[0][b][1], raw[1][b][1]))
            continue
        lo = [cvt4(p, yw[ri][b][0], yw[ri][b][1]) for ri in range(2)]
        hi = [cvt4(p, yw[ri][b][2], yw[ri][b][3]) for ri in range(2)]
        ya.append((lo[0], lo[1], hi[0], hi[1]))

    def project(row32):
        d = [zero2(p) for _ in range(4)]
        for kk in range(2):
            for i in range(2):
                b = ldm4(p, f"{b64[kk, i]}+{row32 * 32 * 64}")
                mma_k32(p, d[2 * i], ya[kk], (b[0], b[1]))
                mma_k32(p, d[2 * i + 1], ya[kk], (b[2], b[3]))
        return d

    def unit_rows(d, scale):
        """Cosine norm (eps 2^-7) of the two token rows, times scale."""
        out = [[None, None] for _ in range(4)]
        for ri in range(2):
            vals, ss = [unpack_f16x2_to_f32(p, d[ni][ri]) for ni in range(4)], p.reg("f32")
            p.emit(f"mov.f32 {ss}, 0f00000000;")
            for a, b in vals:
                p.emit(f"fma.rn.f32 {ss}, {a}, {a}, {ss};")
                p.emit(f"fma.rn.f32 {ss}, {b}, {b}, {ss};")
            s = f32op(p, "add.f32", ss, shfl_bfly_f32(p, ss, 1))
            s = f32op(p, "add.f32", s, shfl_bfly_f32(p, s, 2))
            inv = f32op(p, "div.full.f32", scale, f32op(p, "max.f32", f32op(p, "sqrt.approx.f32", s), "0f3C000000"))
            for ni, (a, b) in enumerate(vals):
                out[ni][ri] = pack_f32x2_to_f16x2_sm75(p, f32op(p, "mul.f32", a, inv), f32op(p, "mul.f32", b, inv))
        return out

    def to_smem(frag, base):
        """A fragment -> [token][32 B]; B fragments read it back with the same K order."""
        for ri in range(2):
            for c in range(2):
                p.emit(f"st.shared.b32 [{kv_dst[ri][c]}+{base}], {frag[2 * c + ri]};")

    out, sm = [zero2(p) for _ in range(8)], WindowSoftmax(p)
    for h in range(2):
        q_frag = handoff(p, unit_rows(project(3 * h), temps[h]))
        to_smem(handoff(p, unit_rows(project(3 * h + 1), one)), KEY)
        to_smem(handoff(p, project(3 * h + 2)), VAL)
        p.emit("bar.sync 0;")
        wts = [[None] * 8, [None] * 8]
        for ks in range(2):
            s = [zero2(p) for _ in range(4)]
            for i in range(2):
                kf = ldm4(p, f"{b32[i]}+{KEY + ks * 1024}")
                mma_k32(p, s[2 * i], q_frag, (kf[0], kf[1]))
                mma_k32(p, s[2 * i + 1], q_frag, (kf[2], kf[3]))
            for ni in range(4):
                for ri in range(2):
                    bp = p.reg("b32")
                    p.emit(f"ld.global.nc.b32 {bp}, [{bias[ri]}+{h * 8192 + (ks * 32 + ni * 8) * 2}];")
                    wts[ri][ks * 4 + ni] = sm.weights(s[ni][ri], bp)
        inv = [sm.inverse_sum(wts[ri], shfl_bfly_f32) for ri in range(2)]
        ctx = [[zero2(p), zero2(p)] for _ in range(2)]
        for ks in range(2):
            pf = handoff(p, [[sm.scale(wts[ri][ks * 4 + ni], inv[ri]) for ri in range(2)] for ni in range(4)])
            for dh in range(2):
                even, odd = split_even_odd(p, ldm4(p, f"{v_adr[dh]}+{ks * 1024}", trans=True))
                mma_k32(p, ctx[dh][0], pf, even)
                mma_k32(p, ctx[dh][1], pf, odd)
        # even / odd stored V bytes -> bytes 4t..4t+3 of the project input
        w = [[None, None], [None, None]]
        for dh in range(2):
            for ri in range(2):
                x = pack16(p, cvt2(p, ctx[dh][0][ri]), cvt2(p, ctx[dh][1][ri]))
                w[dh][ri] = prmt(p, x, x, 0x3120)
        ca = (w[0][0], w[0][1], w[1][0], w[1][1])
        for blk in range(2):
            for i in range(2):
                b = ldm4(p, f"{b32[i]}+{WO + h * 2048 + blk * 1024}")
                mma_k32(p, out[4 * blk + 2 * i], ca, (b[0], b[1]))
                mma_k32(p, out[4 * blk + 2 * i + 1], ca, (b[2], b[3]))
        p.emit("bar.sync 0;")
    for ri in range(2):
        o = p.add64(ptr["pOut"], off[ri])
        for blk in range(2):
            v = [fma_f16x2(p, yw[ri][blk][ni], gain[blk][ni], out[4 * blk + ni][ri]) for ni in range(4)]
            if io8:
                p.emit(f"@{ok[ri]} st.global.v2.b32 [{o}+{32 * blk}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
            else:
                p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}+{64 * blk}], {{{', '.join(v)}}};")
    p.emit(f"add.u32 {win}, {win}, 1;")
    p.emit(f"@{p.setp('lt.u32', win, end)} bra L_win;")
    p.emit("L_done:")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--target", default="sm_89")
    ap.add_argument("--block-c64", action="store_true")
    ap.add_argument("--io8", action="store_true")
    ap.add_argument("--o8", action="store_true")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    name, src = make_window_block_c64_e4m3(cfg, io8=args.io8) if args.block_c64 else make_window_attn_e4m3(cfg, o8=args.o8)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
