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
# Adapted in structure from reference/open-dlss/scripts/ptx/gemm2_e4m3.py
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for sm_89+ E4M3 f16acc:
#   - 64x128x64 tile (256 threads, 8 warps 2x4 over M x N)
#   - Double-buffered SMEM (2 x 12 KB = 24 KB): A [64, 64] E4M3 + B [128, 64] E4M3
#   - mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 (FP16 accumulate)
#   - FP16 A loaded in registers, converted to saturated E4M3 in-flight
#   - E4M3 B loaded directly from weights_e4m3.bin (1 byte/weight, 2x less BW)
#   - 64-byte row XOR swizzle: chunk ^= (row >> 1) & 3 (0 ldmatrix bank conflicts)
#   - Optional deterministic Split-K partial pass (FP32 unrounded partials)

"""Stage 2 V1: sm_89+ E4M3 64x128x64 PTX GEMM (f16acc) + Split-K."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import ldm4, swizzle_chunk, unpack_f16x2_to_f32
from e4m3_common import (
    dec4, ldg2,
    and_pred, cvt4, fma_f16x2, ldg4, mma_k32, out_row_perm, silu_f16x2, store_kword_perm, zero2,
)


def mma_e4m3_k32_f16(p: Ptx, d, a, b, c):
    """mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 (sm_89+)."""
    p.emit(
        f"mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        f"{{{d[0]}, {d[1]}}}, "
        f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
        f"{{{b[0]}, {b[1]}}}, "
        f"{{{c[0]}, {c[1]}}};"
    )


def f16x8_to_e4m3x8(p: Ptx, f16_regs):
    """Convert 4 x b32 (8 FP16) -> 2 x b32 (8 saturated E4M3)."""
    h0 = p.reg("b16"); h1 = p.reg("b16")
    h2 = p.reg("b16"); h3 = p.reg("b16")
    p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {h0}, {f16_regs[0]};")
    p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {h1}, {f16_regs[1]};")
    p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {h2}, {f16_regs[2]};")
    p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {h3}, {f16_regs[3]};")
    e0 = p.reg("b32"); e1 = p.reg("b32")
    p.emit(f"mov.b32 {e0}, {{{h0}, {h1}}};")
    p.emit(f"mov.b32 {e1}, {{{h2}, {h3}}};")
    return e0, e1


def make_gemm_e4m3(cfg: KernelConfig, bm: int = 64, bn: int = 128, bk: int = 64,
                   split_k: bool = False, max_regs=None, a8=False, o8=False, dual=False):
    assert cfg.target in ("sm_89", "sm_120")
    assert (bm, bn, bk) == (64, 128, 64)

    A_STAGE_BYTES = bm * bk                      # 4096 B
    B_STAGE_BYTES = bn * bk                      # 8192 B
    STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES  # 12288 B
    SHARED_BYTES = 2 * STAGE_BYTES               # 24576 B
    THREADS = 256

    name = (
        f"gemm_e4m3_{bm}x{bn}x{bk}{'_sk' if split_k else ''}"
        f"{'_' if a8 or o8 else ''}{'a8' * a8}{'o8' * o8}{'_dual' * dual}_f16acc_ptx"      # dual: FP16 Out plus an E4M3 copy in pOut8; a8 / o8: A / Out are stored as E4M3
    )
    p = Ptx(target=cfg.target, version="8.7")
    if split_k:
        params = [
            ("u64", "pA"), ("u64", "pB"), ("u64", "pPart"),
            ("u32", "M"), ("u32", "N"), ("u32", "K"), ("u32", "kPerSplit"),
        ]
    else:
        params = [
            ("u64", "pA"), ("u64", "pB"), ("u64", "pOut"),
            ("u64", "pRes"), ("u64", "pGain"),
            ("u32", "M"), ("u32", "N"), ("u32", "K"), ("u32", "flags"),
        ] + ([("u64", "pOut8")] if dual else [])
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

    p_a = p.load_param_u64("pA")
    p_b = p.load_param_u64("pB")
    M = p.load_param_u32("M")
    N = p.load_param_u32("N")
    K = p.load_param_u32("K")
    if split_k:
        p_part = p.load_param_u64("pPart")
        k_per_split = p.load_param_u32("kPerSplit")
    else:
        p_out = p.load_param_u64("pOut")
        p_res = p.load_param_u64("pRes")
        p_gain = p.load_param_u64("pGain")
        flags = p.load_param_u32("flags")
        p_out8 = p.load_param_u64("pOut8") if dual else None

    tid = p.special("tid.x")
    cm = p.special("ctaid.x")
    cn = p.special("ctaid.y")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    wy = p.shr32(warp, 2)        # 0..1 (32 rows/warp)
    wx = p.and32(warp, 3)        # 0..3 (32 cols/warp)
    row_base = p.shl32(cm, 6)    # *64
    col_base = p.shl32(cn, 7)    # *128
    smem = p.shared_addr(p.imm32(0))

    if split_k:
        cs = p.special("ctaid.z")
        k_start = p.mul32(cs, k_per_split)
        k_end = p.add32(k_start, k_per_split)
        p_gt = p.setp("gt.u32", k_end, K)
        k_end = p.selp32(p_gt, K, k_end)
    else:
        k_start = p.imm32(0)
        k_end = K

    # Per-thread A loader: 64 rows x 4 chunks (16 E4M3 = 16 FP16 = 32 B global)
    a_row = p.shr32(tid, 2)
    a_ch = p.and32(tid, 3)
    a_swz = swizzle_chunk(p, a_row, a_ch)
    a_soff = p.mad32(a_swz, 16, p.shl32(a_row, 6))
    a_grow = p.add32(row_base, a_row)
    a_valid = p.setp("lt.u32", a_grow, M)
    a_ptr_base = p.add64(p.add64(p_a, p.widen(p.shl32(a_ch, 4 if a8 else 5))), p.mad_wide(a_grow, K if a8 else p.shl32(K, 1), 0))

    # Per-thread B loader: 2 x 16 B chunks (128x64 E4M3 = 8192 B)
    b_ch = p.and32(tid, 3)
    b_row0 = p.shr32(tid, 2)
    b_row1 = p.add32(b_row0, 64)
    # Rows sit in output order, so that one lane ends up with 8 consecutive output channels per row.
    b_srow0, b_srow1 = out_row_perm(p, b_row0), out_row_perm(p, b_row1)
    b_soff0 = p.mad32(swizzle_chunk(p, b_srow0, b_ch), 16, p.shl32(b_srow0, 6))
    b_soff1 = p.mad32(swizzle_chunk(p, b_srow1, b_ch), 16, p.shl32(b_srow1, 6))
    ch_k = p.shl32(p.and32(tid, 3), 4)   # first K index of this thread's 16-wide chunk
    b_grow0 = p.add32(col_base, b_row0)
    b_grow1 = p.add32(col_base, b_row1)
    b_val0 = p.setp("lt.u32", b_grow0, N)
    b_val1 = p.setp("lt.u32", b_grow1, N)
    b_col_b = p.widen(p.shl32(b_ch, 4))
    b_ptr0_base = p.add64(p.add64(p_b, b_col_b), p.mad_wide(b_grow0, K, 0))
    b_ptr1_base = p.add64(p.add64(p_b, b_col_b), p.mad_wide(b_grow1, K, 0))

    # ldmatrix offsets for A [2][2] and B [2][2]
    lm_row_m16 = p.and32(lane, 15)
    lm_m_quad = p.shr32(lane, 4)
    a_lm_base = [[None, None], [None, None]]
    for mi in range(2):
        rm = p.add32(p.mad32(wy, 32, mi * 16), lm_row_m16)
        for kk in range(2):
            ch_swz = swizzle_chunk(p, rm, p.add32(lm_m_quad, kk * 2))
            a_lm_base[mi][kk] = p.mad32(ch_swz, 16, p.shl32(rm, 6))

    lm_n_sub = p.and32(lane, 7)
    lm_n_k = p.and32(p.shr32(lane, 3), 1)
    lm_n_grp = p.shr32(lane, 4)
    b_lm_base = [[None, None], [None, None]]
    for npair in range(2):
        rn = p.add32(p.mad32(lm_n_grp, 8, p.mad32(wx, 32, npair * 16)), lm_n_sub)
        for kk in range(2):
            ch_swz = swizzle_chunk(p, rn, p.add32(lm_n_k, kk * 2))
            b_lm_base[npair][kk] = p.add32(p.mad32(ch_swz, 16, p.shl32(rn, 6)), A_STAGE_BYTES)

    def load_stage(k_off_reg):
        k64 = p.widen(k_off_reg)
        # Chunks at or beyond K are zero (down.0 has K = 32, lift K = 16).
        k_ok = p.setp("lt.u32", p.add32(k_off_reg, ch_k), K)
        a_ok, b_ok0, b_ok1 = (and_pred(p, k_ok, q) for q in (a_valid, b_val0, b_val1))
        ap_lo = p.add64(a_ptr_base, k64 if a8 else p.widen(p.shl32(k_off_reg, 1)))
        ap_hi = p.add64(ap_lo, 16)
        af0 = [p.imm32(0) for _ in range(4)]
        af1 = [p.imm32(0) for _ in range(4)]
        p.emit(f"@{a_ok} ld.global.nc.v4.b32 {{{af0[0]}, {af0[1]}, {af0[2]}, {af0[3]}}}, [{ap_lo}];")
        if a8:
            ae0, ae1, ae2, ae3 = af0
        else:
            p.emit(f"@{a_ok} ld.global.nc.v4.b32 {{{af1[0]}, {af1[1]}, {af1[2]}, {af1[3]}}}, [{ap_hi}];")
            ae0, ae1 = f16x8_to_e4m3x8(p, af0)
            ae2, ae3 = f16x8_to_e4m3x8(p, af1)
        bp0 = p.add64(b_ptr0_base, k64)
        bp1 = p.add64(b_ptr1_base, k64)
        bv0 = [p.imm32(0) for _ in range(4)]
        bv1 = [p.imm32(0) for _ in range(4)]
        p.emit(f"@{b_ok0} ld.global.nc.v4.b32 {{{bv0[0]}, {bv0[1]}, {bv0[2]}, {bv0[3]}}}, [{bp0}];")
        p.emit(f"@{b_ok1} ld.global.nc.v4.b32 {{{bv1[0]}, {bv1[1]}, {bv1[2]}, {bv1[3]}}}, [{bp1}];")
        return (ae0, ae1, ae2, ae3), bv0, bv1

    def store_stage(stage_off_reg, a_vec, bv0, bv1):
        sa = p.add32(p.add32(smem, stage_off_reg), a_soff)
        p.emit(f"st.shared.v4.b32 [{sa}], {{{a_vec[0]}, {a_vec[1]}, {a_vec[2]}, {a_vec[3]}}};")
        sb = p.add32(p.add32(smem, stage_off_reg), A_STAGE_BYTES)
        sb0 = p.add32(sb, b_soff0)
        sb1 = p.add32(sb, b_soff1)
        p.emit(f"st.shared.v4.b32 [{sb0}], {{{bv0[0]}, {bv0[1]}, {bv0[2]}, {bv0[3]}}};")
        p.emit(f"st.shared.v4.b32 [{sb1}], {{{bv1[0]}, {bv1[1]}, {bv1[2]}, {bv1[3]}}};")

    # Accumulators: 2 m16 x 4 n8 x 2 b32 (f16x2) = 16 regs
    acc = [[[p.imm32(0), p.imm32(0)] for _ in range(4)] for _ in range(2)]

    k_cur = p.reg("u32"); p.emit(f"mov.u32 {k_cur}, {k_start};")
    has_k = p.setp("lt.u32", k_cur, k_end)
    p.emit(f"@!{has_k} bra L_epilogue;")

    stage_off = p.reg("u32"); p.emit(f"mov.u32 {stage_off}, 0;")
    a0, b0v, b1v = load_stage(k_cur)
    store_stage(stage_off, a0, b0v, b1v)
    p.emit("bar.sync 0;")
    p.emit(f"add.u32 {k_cur}, {k_cur}, {bk};")

    p.emit("L_k_loop:")
    has_next = p.setp("lt.u32", k_cur, k_end)
    p.emit(f"@!{has_next} bra L_k_last;")

    an, bn0, bn1 = load_stage(k_cur)
    for kk in range(2):
        af = [ldm4(p, p.add32(p.add32(smem, stage_off), a_lm_base[mi][kk])) for mi in range(2)]
        for npair in range(2):
            bf = ldm4(p, p.add32(p.add32(smem, stage_off), b_lm_base[npair][kk]))
            for mi in range(2):
                mma_e4m3_k32_f16(p, acc[mi][npair * 2 + 0], af[mi], (bf[0], bf[1]), acc[mi][npair * 2 + 0])
                mma_e4m3_k32_f16(p, acc[mi][npair * 2 + 1], af[mi], (bf[2], bf[3]), acc[mi][npair * 2 + 1])

    p.emit(f"xor.b32 {stage_off}, {stage_off}, {STAGE_BYTES};")
    store_stage(stage_off, an, bn0, bn1)
    p.emit("bar.sync 0;")
    p.emit(f"add.u32 {k_cur}, {k_cur}, {bk};")
    p.emit("bra L_k_loop;")

    p.emit("L_k_last:")
    for kk in range(2):
        af = [ldm4(p, p.add32(p.add32(smem, stage_off), a_lm_base[mi][kk])) for mi in range(2)]
        for npair in range(2):
            bf = ldm4(p, p.add32(p.add32(smem, stage_off), b_lm_base[npair][kk]))
            for mi in range(2):
                mma_e4m3_k32_f16(p, acc[mi][npair * 2 + 0], af[mi], (bf[0], bf[1]), acc[mi][npair * 2 + 0])
                mma_e4m3_k32_f16(p, acc[mi][npair * 2 + 1], af[mi], (bf[2], bf[3]), acc[mi][npair * 2 + 1])

    p.emit("L_epilogue:")
    t_row = p.shr32(lane, 2)
    lane_c = p.shl32(p.and32(lane, 3), 3)              # channels lane_c .. lane_c + 7 of this warp's 32
    cg = p.add32(p.mad32(wx, 32, col_base), lane_c)
    pn = p.setp("lt.u32", p.or32(cg, 7), N)
    if split_k:
        mn = p.reg("b64"); p.emit(f"mul.wide.u32 {mn}, {M}, {N};")
        sp_off = p.reg("b64"); p.emit(f"mul.lo.u64 {sp_off}, {p.widen(p.special('ctaid.z'))}, {mn};")
        p.emit(f"shl.b64 {sp_off}, {sp_off}, 2;")
        out_base = p.add64(p_part, sp_off)
    else:
        is_f1 = p.setp("eq.u32", flags, 1)
        is_f2 = p.setp("eq.u32", flags, 2)
        silu = silu_f16x2(p)
        gain = ldg4(p, p.mad_wide(cg, 2, p_gain), and_pred(p, is_f2, pn))
    for mi in range(2):
        for ri in range(2):
            rg = p.add32(p.add32(row_base, t_row), p.mad32(wy, 32, mi * 16 + ri * 8))
            pv = and_pred(p, p.setp("lt.u32", rg, M), pn)
            idx = p.add64(p.mad_wide(rg, N, 0), p.widen(cg))
            v = [acc[mi][ni][ri] for ni in range(4)]
            if split_k:
                addr = p.reg("b64"); p.emit(f"mad.lo.u64 {addr}, {idx}, 4, {out_base};")
                f = [x for w in v for x in unpack_f16x2_to_f32(p, w)]
                for h in range(2):
                    p.emit(f"@{pv} st.global.v4.f32 [{addr}+{h * 16}], {{{', '.join(f[4 * h:4 * h + 4])}}};")
                continue
            off = p.reg("b64"); p.emit(f"shl.b64 {off}, {idx}, 1;")
            o = [p.reg("b32") for _ in range(4)]
            for x, y in zip(o, v):
                p.emit(f"mov.b32 {x}, {y};")
            p.emit(f"@!{is_f1} bra L_f2_{mi}_{ri};")
            for x, y in zip(o, v):
                p.emit(f"mov.b32 {x}, {silu(y)};")
            p.emit(f"L_f2_{mi}_{ri}:")
            p.emit(f"@!{is_f2} bra L_st_{mi}_{ri};")
            res = ldg4(p, p.add64(p_res, off), pv)
            for ni in range(4):
                p.emit(f"mov.b32 {o[ni]}, {fma_f16x2(p, res[ni], gain[ni], v[ni])};")
            p.emit(f"L_st_{mi}_{ri}:")
            if o8 or dual:
                p.emit(f"@{pv} st.global.v2.b32 [{p.add64(p_out8 if dual else p_out, idx)}], {{{cvt4(p, o[0], o[1])}, {cvt4(p, o[2], o[3])}}};")
            if o8:
                continue
            p.emit(f"@{pv} st.global.v4.b32 [{p.add64(p_out, off)}], {{{', '.join(o)}}};")
    p.emit("ret;")
    return name, p.finish()


def make_gemm_direct_e4m3(cfg: KernelConfig, bn=128, pool=False, split_k=False, prefetch=False, warps=8, max_regs=None, a8=False, r8=False, o8=False):
    """Second-generation GEMM: Out[M, N] = A[M, K] @ B[N, K]^T, 16 * warps rows x bn columns per CTA.

    Every warp owns 16 rows: A goes from global memory straight into its registers, SMEM only holds the weight
    tile that all warps share (2 x bn x 64 B). The tile height decides how evenly a small problem spreads over the
    SMs: for the 540 bottleneck tokens 144 rows (QKV) or 192 rows (expand, contract, project) fill every SM equally.

    Params: (u64 pA, u64 pB, u64 pOut, u64 pRes, u64 pGain, u32 M, u32 N, u32 K, u32 flags)
      flags: 0 plain, 1 SiLU on the output, 2 + res * gain. K, N: multiples of 32.
      pool : A is [2H, 2W, K] and is averaged 2x2 on the fly; flags carries W (output is always plain)
      split_k: pOut receives FP32 partial sums [split][M][N], flags = K per split, ctaid.z = split
      a8 / r8 / o8: A / Res / Out are stored as E4M3 (1 byte per value) instead of FP16
    Grid: (ceil(M / (16 * warps)), ceil(N / bn), splits), Block: 32 * warps threads.
    """
    assert cfg.target in ("sm_89", "sm_120") and bn in (64, 128) and warps >= 8
    name = f"gemm_e4m3_{'pool_' if pool else ''}{'sk_' if split_k else ''}{16 * warps}x{bn}{'_' if a8 or r8 or o8 else ''}{'a8' * a8}{'r8' * r8}{'o8' * o8}_f16acc_ptx"
    BT = bn * 64
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(name, [("u64", n) for n in ("pA", "pB", "pOut", "pRes", "pGain")] +
            [("u32", n) for n in ("M", "N", "K", "flags")], 2 * BT, 32 * warps, max_regs=max_regs)
    p_a, p_b, p_out, p_res, p_gain = (p.load_param_u64(n) for n in ("pA", "pB", "pOut", "pRes", "pGain"))
    M, N, K, flags = (p.load_param_u32(n) for n in ("M", "N", "K", "flags"))
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    smem = p.shared_addr(p.imm32(0))
    row0 = p.add32(p.mad32(p.special("ctaid.x"), 16 * warps, p.shl32(warp, 4)), g)
    col0 = p.mul32(p.special("ctaid.y"), bn)
    k_first, k_end = p.imm32(0), K
    if split_k:
        k_first = p.mul32(p.special("ctaid.z"), flags)
        k_end = p.reg("b32")
        p.emit(f"min.u32 {k_end}, {p.add32(k_first, flags)}, {K};")

    kbytes = K if a8 else p.shl32(K, 1)
    ok, a_base = [], []
    t16w = p.widen(p.shl32(t, 4))
    for ri in range(2):
        r = p.add32(row0, 8 * ri)
        ok.append(p.setp("lt.u32", r, M))
        if pool:
            y, x = p.reg("b32"), p.reg("b32")
            p.emit(f"div.u32 {y}, {r}, {flags};")
            p.emit(f"mul.lo.u32 {x}, {y}, {flags};")
            p.emit(f"sub.u32 {x}, {r}, {x};")
            r = p.add32(p.mul32(p.shl32(y, 1), p.shl32(flags, 1)), p.shl32(x, 1))
        a_base.append(p.add64(p.add64(p_a, p.mad_wide(r, kbytes, 0)), p.widen(p.shl32(t, 3)) if a8 else t16w))
    if pool:
        px_b = p.widen(kbytes)
        row_b = p.mad_wide(p.shl32(flags, 1), kbytes, 0)
        quarter = p.reg("b32")
        p.emit(f"mov.b32 {quarter}, {0x34003400};")

    # Weight tile loader: bn rows x 64 B
    n_ld = bn // 64
    ltid = p.and32(tid, 255)  # threads beyond 256 repeat the loads of the first ones
    b_ch = p.and32(ltid, 3)
    b_rows = [p.add32(p.shr32(ltid, 2), 64 * i) for i in range(n_ld)]
    b_ok = [p.setp("lt.u32", p.add32(col0, r), N) for r in b_rows]
    b_src = [p.add64(p.add64(p_b, p.widen(p.shl32(b_ch, 4))), p.mad_wide(p.add32(col0, r), K, 0)) for r in b_rows]
    if prefetch:
        for i in range(n_ld):
            q = p.add32(k_first, p.shl32(p.and32(ltid, 3), 7))
            p.emit(f"L_pf{i}:")
            go = and_pred(p, p.setp("lt.u32", q, k_end), b_ok[i])
            p.emit(f"@!{go} bra L_pfe{i};")
            a = p.add64(p_b, p.add64(p.mad_wide(p.add32(col0, b_rows[i]), K, 0), p.widen(q)))
            p.emit(f"prefetch.global.L2 [{a}];")
            p.emit(f"add.u32 {q}, {q}, 512;")
            p.emit(f"bra L_pf{i};")
            p.emit(f"L_pfe{i}:")
    s_rows = [out_row_perm(p, r) for r in b_rows]

    def swz(row, chunk):
        return p.mad32(swizzle_chunk(p, row, chunk), 16, p.shl32(row, 6))

    def fetch(k):
        in_k = p.setp("lt.u32", p.add32(k, p.shl32(b_ch, 4)), k_end)
        kw = p.widen(k)
        return [ldg4(p, p.add64(b, kw), and_pred(p, in_k, o)) for b, o in zip(b_src, b_ok)]

    def put(base, vals):
        for r, v in zip(s_rows, vals):
            store_kword_perm(p, v, b_ch, lambda chunk, r=r: p.add32(base, swz(r, chunk)))

    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    b_off = {(kk, i): swz(p.add32(n_in, 16 * i), p.add32(n_ch, 2 * kk)) for kk in range(2) for i in range(2)}
    cur, nxt, k = p.reg("b32"), p.reg("b32"), p.reg("b32")
    p.emit(f"mov.b32 {cur}, {smem};")
    p.emit(f"add.u32 {nxt}, {smem}, {BT};")
    p.emit(f"mov.b32 {k}, {k_first};")

    def fetch_a(kreg):
        out = []
        kb = p.widen(kreg if a8 else p.shl32(kreg, 1))
        step = 32 if a8 else 64

        def load(addr, pr, off):
            return [x for v in ldg2(p, addr, pr, off) for x in dec4(p, v)] if a8 else ldg4(p, addr, pr, off)
        for kk in range(2):
            in_k = p.setp("lt.u32", p.add32(kreg, 32 * kk), k_end)
            w = []
            for b, o in zip(a_base, ok):
                pr = and_pred(p, in_k, o)
                a = p.add64(b, kb)
                if a8 and not pool:
                    w.append(tuple(ldg2(p, a, pr, kk * step)))
                    continue
                r = load(a, pr, kk * step)
                if pool:
                    a2, b2 = p.add64(a, px_b), p.add64(a, row_b)
                    others = [load(q, pr, kk * step) for q in (a2, b2, p.add64(b2, px_b))]
                    s = []
                    for i in range(4):
                        x, y, z = p.reg("b32"), p.reg("b32"), p.reg("b32")
                        p.emit(f"add.rn.f16x2 {x}, {r[i]}, {others[0][i]};")
                        p.emit(f"add.rn.f16x2 {y}, {others[1][i]}, {others[2][i]};")
                        p.emit(f"add.rn.f16x2 {x}, {x}, {y};")
                        p.emit(f"mul.rn.f16x2 {z}, {x}, {quarter};")
                        s.append(z)
                    r = s
                w.append((cvt4(p, r[0], r[1]), cvt4(p, r[2], r[3])))
            out.append((w[0][0], w[1][0], w[0][1], w[1][1]))
        return out

    a_cur = [[p.reg("b32") for _ in range(4)] for _ in range(2)]
    first = fetch_a(k)
    for d, s in zip(a_cur, first):
        for x, y in zip(d, s):
            p.emit(f"mov.b32 {x}, {y};")
    put(cur, fetch(k))
    p.emit("bar.sync 0;")
    acc = [zero2(p) for _ in range(bn // 8)]

    p.emit("L_k:")
    kn = p.add32(k, 64)
    more = p.setp("lt.u32", kn, k_end)
    a_nxt = [[p.reg("b32") for _ in range(4)] for _ in range(2)]
    p.emit(f"@!{more} bra L_nopre;")
    bn_v = fetch(kn)
    for d, s in zip(a_nxt, fetch_a(kn)):
        for x, y in zip(d, s):
            p.emit(f"mov.b32 {x}, {y};")
    put(nxt, bn_v)
    p.emit("L_nopre:")
    for kk in range(2):
        for np_ in range(bn // 16):
            # rows 16*np_ + n_in; the swizzle only depends on the row inside 8, so b_off repeats every 32 rows
            b = ldm4(p, f"{p.add32(cur, b_off[kk, np_ & 1])}+{(np_ >> 1) * 32 * 64}")
            mma_k32(p, acc[2 * np_], a_cur[kk], (b[0], b[1]))
            mma_k32(p, acc[2 * np_ + 1], a_cur[kk], (b[2], b[3]))
    p.emit(f"@!{more} bra L_out;")
    p.emit("bar.sync 0;")
    for d, s in zip(a_cur, a_nxt):
        for x, y in zip(d, s):
            p.emit(f"mov.b32 {x}, {y};")
    s = p.reg("b32")
    p.emit(f"mov.b32 {s}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {s};")
    p.emit(f"mov.b32 {k}, {kn};")
    p.emit("bra L_k;")

    p.emit("L_out:")
    plain = pool or split_k
    if split_k:
        mn = p.reg("b64")
        p.emit(f"mul.wide.u32 {mn}, {M}, {N};")
        off = p.reg("b64")
        p.emit(f"mul.lo.u64 {off}, {mn}, {p.widen(p.special('ctaid.z'))};")
        p.emit(f"shl.b64 {off}, {off}, 2;")
        p_out = p.add64(p_out, off)
    if not plain:
        is_f1, is_f2 = p.setp("eq.u32", flags, 1), p.setp("eq.u32", flags, 2)
        silu = silu_f16x2(p)
    for blk in range(bn // 32):
        c = p.add32(p.add32(col0, 32 * blk), p.shl32(t, 3))
        c_ok = p.setp("lt.u32", c, N)
        if not plain:
            gain = ldg4(p, p.mad_wide(c, 2, p_gain), and_pred(p, is_f2, c_ok))
        for ri in range(2):
            pv = and_pred(p, ok[ri], c_ok)
            v = [acc[4 * blk + ni][ri] for ni in range(4)]
            idx = p.add64(p.mad_wide(p.add32(row0, 8 * ri), N, 0), p.widen(c))
            b_off64 = p.reg("b64")
            p.emit(f"shl.b64 {b_off64}, {idx}, {2 if split_k else 1};")
            if split_k:
                f = [x for w in v for x in unpack_f16x2_to_f32(p, w)]
                for h in range(2):
                    p.emit(f"@{pv} st.global.v4.f32 [{p.add64(p_out, b_off64)}+{h * 16}], {{{', '.join(f[4 * h:4 * h + 4])}}};")
                continue
            o = v
            if not plain:
                o = [p.reg("b32") for _ in range(4)]
                for x, y in zip(o, v):
                    p.emit(f"mov.b32 {x}, {y};")
                p.emit(f"@!{is_f1} bra L_f2_{blk}_{ri};")
                for x, y in zip(o, v):
                    p.emit(f"mov.b32 {x}, {silu(y)};")
                p.emit(f"L_f2_{blk}_{ri}:")
                p.emit(f"@!{is_f2} bra L_st_{blk}_{ri};")
                res = [x for q in ldg2(p, p.add64(p_res, idx), pv) for x in dec4(p, q)] if r8 else ldg4(p, p.add64(p_res, b_off64), pv)
                for ni in range(4):
                    p.emit(f"mov.b32 {o[ni]}, {fma_f16x2(p, res[ni], gain[ni], v[ni])};")
                p.emit(f"L_st_{blk}_{ri}:")
            if o8:
                p.emit(f"@{pv} st.global.v2.b32 [{p.add64(p_out, idx)}], {{{cvt4(p, o[0], o[1])}, {cvt4(p, o[2], o[3])}}};")
                continue
            p.emit(f"@{pv} st.global.v4.b32 [{p.add64(p_out, b_off64)}], {{{', '.join(o)}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--variant", choices=["std", "sk", "d128", "d64", "pool128", "pool64", "dsk128"], default="std")
    ap.add_argument("--warps", type=int, default=8)
    ap.add_argument("--dual", action="store_true")
    ap.add_argument("--io", default="", help="tensors stored as E4M3: any of a8, r8, o8")
    ap.add_argument("--target", default="sm_89")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    if args.variant in ("std", "sk"):
        name, src = make_gemm_e4m3(cfg, split_k=(args.variant == "sk"), a8="a8" in args.io, o8="o8" in args.io, dual=args.dual)
    else:
        name, src = make_gemm_direct_e4m3(cfg, bn=64 if args.variant.endswith("64") else 128,
                                          pool=args.variant.startswith("pool"), split_k=args.variant.startswith("dsk"), warps=args.warps,
                                          a8="a8" in args.io, r8="r8" in args.io, o8="o8" in args.io)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
