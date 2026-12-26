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
# Adapted in structure from reference/open-dlss/scripts/ptx/global_attention_e4m3.py
# and scripts/ptx/swin.py (commit b9d4f7e8dc04a946a60207db73330177a586f1f1)
# for FP16 sm_75 baseline (k_step=8) and sm_80 m16n8k16 variant (k_step=16):
#   - Bottleneck global cosine attention (head_dim=32, QKV [tokens, 3, heads, 32])
#   - Exact global_attn.comp Q/K cosine norm (FP16 rounded) and bit-exact attention_exp_global
#   - mma.sync m16n8k8 (sm_75) / m16n8k16 (sm_80) for QK^T and AV (FP32 accumulate only)
#   - ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 for V
#   - IEEE div.rn.f32 for final ctx[d] / total normalization
#   - 64-byte row XOR swizzle: chunk ^= (row >> 1) & 3 (0 bank conflicts)
#   - Zero cp.async, zero sm_80 f16x2 ops, zero FP8/bf16/wgmma/TMA.

"""Step G: FP16 global cosine attention PTX generator (sm_75 k8 + sm_80 k16)."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import (
    ldm4,
    mma_f16_f16,
    mma_f16_f32,
    mma_f16_k16_f16,
    pack_f32x2_to_f16x2_sm75,
    swizzle_chunk,
    unpack_f16x2_to_f32,
)
from gemm_f16 import mma_f16_k16_f32
from win_attn_f16 import ldm4_trans, shfl_bfly_f32, unpack_f16x2_to_f32x2


def attn_exp_global_pred(p, logit, key_valid_pred):
    """Bit-exact match to global_attn.comp attention_exp_global() with tail predication.

    Returns (w_f32, w_h16). Out-of-range keys produce exact (+0.0f, 0x0000).
    """
    ramp = p.reg("f32")
    p.emit(f"fma.rn.f32 {ramp}, {logit}, 0f3DB76078, 0f3FDACC5B;")  # 0.08953947, 1.70936143
    p.emit(f"max.f32 {ramp}, {ramp}, 0f3FB84000;")                  # 1.439453125
    p.emit(f"min.f32 {ramp}, {ramp}, 0f3FFD2000;")                  # 1.9775390625
    hb = p.reg("b16")
    p.emit(f"cvt.rn.f16.f32 {hb}, {ramp};")
    p.emit(f"and.b16 {hb}, {hb}, 0x03FF;")
    p.emit(f"shl.b16 {hb}, {hb}, 4;")
    # Zero out-of-range key rows BEFORE accumulating total or AV.
    hb_m = p.reg("b16")
    p.emit(f"selp.b16 {hb_m}, {hb}, 0, {key_valid_pred};")
    wf = p.reg("f32")
    p.emit(f"cvt.f32.f16 {wf}, {hb_m};")
    return wf, hb_m


def make_global_attn_f16(cfg: KernelConfig, k_step: int = 8, accum: str = "f32", max_regs=None):
    """Global cosine attention (head_dim=32, arbitrary tokens).

    Params: (u64 pQkv, u64 pTemp, u64 pOut, u64 pTotDbg, u32 tokens, u32 heads)
      QKV     : [tokens, 3, heads, 32] FP16
      Temp    : [heads]                FP16
      Out     : [tokens, heads * 32]   FP16
      TotDbg  : [heads, tokens]        FP32 (nullable; written only when non-zero)
    Grid: (ceil(tokens / 64), heads, 1), Block: (128, 1, 1) = 4 warps (16 Q tokens/warp).
    SMEM: sQ (4096 B) + sK (4096 B) + sV (4096 B) = 12,288 B.
    """
    assert cfg.target in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_120")
    assert k_step in (8, 16)
    assert accum in ("f32", "f16")
    if k_step == 16:
        assert cfg.target != "sm_75", "k_step=16 requires sm_80 or newer"
    use_f16acc = (accum == "f16")

    SQ_OFF = 0
    SK_OFF = 4096
    SV_OFF = 8192
    SHARED_BYTES = 12288
    THREADS = 128

    if use_f16acc:
        ktag = f"_k{k_step}"
        atag = "_f16acc"
    else:
        ktag = "_k16" if k_step == 16 else ""
        atag = ""
    name = f"global_attn_f16{ktag}{atag}_ptx"
    ptx_ver = "8.0" if (k_step == 16 and cfg.version == "7.5") else cfg.version
    p = Ptx(target=cfg.target, version=ptx_ver)

    params = [
        ("u64", "pQkv"), ("u64", "pTemp"), ("u64", "pOut"), ("u64", "pTotDbg"),
        ("u32", "tokens"), ("u32", "heads"),
    ]
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

    p_qkv = p.load_param_u64("pQkv")
    p_temp = p.load_param_u64("pTemp")
    p_out = p.load_param_u64("pOut")
    p_totdbg = p.load_param_u64("pTotDbg")
    tokens = p.load_param_u32("tokens")
    heads = p.load_param_u32("heads")

    tid = p.special("tid.x")
    cq = p.special("ctaid.x")
    head = p.special("ctaid.y")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    g = p.shr32(lane, 2)  # 0..7
    t = p.and32(lane, 3)  # 0..3 (4 lanes x 8 FP16 = 32 channels)
    block_q = p.shl32(cq, 6)
    smem = p.shared_addr(p.imm32(0))

    # Load bTemp[head] * sqrt(32.0) (FP32)
    temp_h = p.reg("b16")
    temp_addr = p.add64(p_temp, p.widen(p.shl32(head, 1)))
    p.emit(f"ld.global.nc.b16 {temp_h}, [{temp_addr}];")
    temp_f = p.reg("f32")
    p.emit(f"cvt.f32.f16 {temp_f}, {temp_h};")
    q_scale = p.reg("f32")
    p.emit(f"mul.rn.f32 {q_scale}, {temp_f}, 0f40B504F3;")  # sqrt(32.0)

    # Strides for QKV [tokens, 3, heads, 32] (head-packed inside each Q/K/V plane)
    # Plane offsets: Q=0, K=heads*64 B, V=heads*128 B; row stride = heads*192 B.
    row_qkv_bytes = p.mul32(heads, 192)
    k_plane_off = p.mul32(heads, 64)
    v_plane_off = p.mul32(heads, 128)
    head_ch_off = p.mul32(head, 64)
    t16 = p.shl32(t, 4)
    t4 = p.shl32(t, 2)

    # This warp owns local query/key row indices tok[0] = 16*warp + g, tok[1] = 16*warp + g + 8
    tok = []
    q_tok = []
    q_ok = []
    row_soff = []
    for h in range(2):
        tk = p.add32(p.shl32(warp, 4), p.add32(g, p.imm32(8 * h)))
        qt = p.add32(block_q, tk)
        ok = p.setp("lt.u32", qt, tokens)
        pchk = swizzle_chunk(p, tk, t, "row1_m3")
        roff = p.add32(p.shl32(tk, 6), p.shl32(pchk, 4))
        tok.append(tk)
        q_tok.append(qt)
        q_ok.append(ok)
        row_soff.append(roff)

    # --- Load, cosine-normalize, and store Q tile into sQ ONCE ---
    for h in range(2):
        q_off = p.add32(p.mad32(q_tok[h], row_qkv_bytes, head_ch_off), t16)
        q_addr = p.add64(p_qkv, p.widen(q_off))
        qr = p.regs("b32", 4)
        for x in qr:
            p.emit(f"mov.b32 {x}, 0;")
        p.emit(f"@{q_ok[h]} ld.global.nc.v4.b32 {{{qr[0]}, {qr[1]}, {qr[2]}, {qr[3]}}}, [{q_addr}];")

        qf = []
        qn = p.reg("f32"); p.emit(f"mov.f32 {qn}, 0f00000000;")
        for i in range(4):
            a0, a1 = unpack_f16x2_to_f32x2(p, qr[i])
            qf.extend((a0, a1))
            p.emit(f"fma.rn.f32 {qn}, {a0}, {a0}, {qn};")
            p.emit(f"fma.rn.f32 {qn}, {a1}, {a1}, {qn};")
        p.emit(f"add.f32 {qn}, {qn}, {shfl_bfly_f32(p, qn, 2)};")
        p.emit(f"add.f32 {qn}, {qn}, {shfl_bfly_f32(p, qn, 1)};")

        qden = p.reg("f32"); p.emit(f"sqrt.rn.f32 {qden}, {qn};")
        p.emit(f"max.f32 {qden}, {qden}, 0f3C000000;")  # 2^-7
        qinv = p.reg("f32"); p.emit(f"div.rn.f32 {qinv}, {q_scale}, {qden};")

        qpk = []
        for i in range(4):
            s0 = p.reg("f32"); p.emit(f"mul.rn.f32 {s0}, {qf[2 * i]}, {qinv};")
            s1 = p.reg("f32"); p.emit(f"mul.rn.f32 {s1}, {qf[2 * i + 1]}, {qinv};")
            qpk.append(pack_f32x2_to_f16x2_sm75(p, s0, s1))
        p.emit(f"st.shared.v4.b32 [{p.add32(smem, p.add32(SQ_OFF, row_soff[h]))}], {{{qpk[0]}, {qpk[1]}, {qpk[2]}, {qpk[3]}}};")

    p.emit("bar.sync 0;")

    # --- Preload Q fragments from sQ (kept live across key loop) ---
    l8 = p.and32(lane, 7)
    lm = p.shr32(lane, 3)  # 0..3
    a_r_l = p.add32(l8, p.shl32(p.and32(lm, 1), 3))
    a_c_l = p.shr32(lane, 4)  # 0 or 1
    a_r_abs = p.add32(p.shl32(warp, 4), a_r_l)
    aQ_raw = []
    for kh in range(2):
        bc = p.add32(a_c_l, 2 * kh)
        q_saddr = p.add32(smem, p.add32(SQ_OFF, p.add32(p.shl32(a_r_abs, 6), p.shl32(swizzle_chunk(p, a_r_abs, bc, "row1_m3"), 4))))
        aQ_raw.append(ldm4(p, q_saddr))

    # Precompute K and V ldmatrix lane offsets (reused every key tile)
    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(lm, 1)
    k_ld_off = {}
    for np_ in range(4):
        bn = p.add32(b_n_l, np_ * 16)
        for kh in range(2):
            bc = p.add32(b_c_l, 2 * kh)
            k_ld_off[(np_, kh)] = p.add32(
                smem, p.add32(SK_OFF, p.add32(p.shl32(bn, 6), p.shl32(swizzle_chunk(p, bn, bc, "row1_m3"), 4)))
            )

    v_k_l = p.add32(l8, p.shl32(p.and32(lm, 1), 3))
    v_c_l = p.shr32(lm, 1)
    v_ld_off = {}
    for kh in range(4):
        vk = p.add32(v_k_l, kh * 16)
        for np_ in range(2):
            vc = p.add32(v_c_l, np_ * 2)
            v_ld_off[(kh, np_)] = p.add32(
                smem, p.add32(SV_OFF, p.add32(p.shl32(vk, 6), p.shl32(swizzle_chunk(p, vk, vc, "row1_m3"), 4)))
            )

    # Persistent accumulators across all key tiles: ctx[4] + tot0/tot1 (tot stays FP32!)
    if use_f16acc:
        ctx = [p.regs("b32", 2) for _ in range(4)]
        for tile in ctx:
            for r in tile:
                p.emit(f"mov.b32 {r}, 0;")
    else:
        ctx = [p.regs("f32", 4) for _ in range(4)]
        for tile in ctx:
            for r in tile:
                p.emit(f"mov.f32 {r}, 0f00000000;")
    tot0 = p.reg("f32"); p.emit(f"mov.f32 {tot0}, 0f00000000;")
    tot1 = p.reg("f32"); p.emit(f"mov.f32 {tot1}, 0f00000000;")

    # --- Key-tile loop: k0 = 0, 64, ... < tokens ---
    k0 = p.reg("b32"); p.emit(f"mov.u32 {k0}, 0;")
    loop_lbl = p.label("KLOOP")
    end_lbl = p.label("KEND")
    p.emit(f"{loop_lbl}:")
    p_more = p.setp("lt.u32", k0, tokens)
    p.emit(f"@!{p_more} bra {end_lbl};")

    # Cooperative load & L2-normalize K tile + load V tile (predicated on k_tok < tokens)
    for h in range(2):
        kt = p.add32(k0, tok[h])
        k_ok = p.setp("lt.u32", kt, tokens)
        row_base = p.mad32(kt, row_qkv_bytes, head_ch_off)
        k_addr = p.add64(p_qkv, p.widen(p.add32(p.add32(row_base, k_plane_off), t16)))
        v_addr = p.add64(p_qkv, p.widen(p.add32(p.add32(row_base, v_plane_off), t16)))
        kr = p.regs("b32", 4)
        vr = p.regs("b32", 4)
        for rx in (kr, vr):
            for x in rx:
                p.emit(f"mov.b32 {x}, 0;")
        p.emit(f"@{k_ok} ld.global.nc.v4.b32 {{{kr[0]}, {kr[1]}, {kr[2]}, {kr[3]}}}, [{k_addr}];")
        p.emit(f"@{k_ok} ld.global.nc.v4.b32 {{{vr[0]}, {vr[1]}, {vr[2]}, {vr[3]}}}, [{v_addr}];")

        kf = []
        kn = p.reg("f32"); p.emit(f"mov.f32 {kn}, 0f00000000;")
        for i in range(4):
            b0, b1 = unpack_f16x2_to_f32x2(p, kr[i])
            kf.extend((b0, b1))
            p.emit(f"fma.rn.f32 {kn}, {b0}, {b0}, {kn};")
            p.emit(f"fma.rn.f32 {kn}, {b1}, {b1}, {kn};")
        p.emit(f"add.f32 {kn}, {kn}, {shfl_bfly_f32(p, kn, 2)};")
        p.emit(f"add.f32 {kn}, {kn}, {shfl_bfly_f32(p, kn, 1)};")
        kden = p.reg("f32"); p.emit(f"sqrt.rn.f32 {kden}, {kn};")
        p.emit(f"max.f32 {kden}, {kden}, 0f3C000000;")
        kinv = p.reg("f32"); p.emit(f"rcp.rn.f32 {kinv}, {kden};")

        kpk = []
        for i in range(4):
            u0 = p.reg("f32"); p.emit(f"mul.rn.f32 {u0}, {kf[2 * i]}, {kinv};")
            u1 = p.reg("f32"); p.emit(f"mul.rn.f32 {u1}, {kf[2 * i + 1]}, {kinv};")
            kpk.append(pack_f32x2_to_f16x2_sm75(p, u0, u1))
        p.emit(f"st.shared.v4.b32 [{p.add32(smem, p.add32(SK_OFF, row_soff[h]))}], {{{kpk[0]}, {kpk[1]}, {kpk[2]}, {kpk[3]}}};")
        p.emit(f"st.shared.v4.b32 [{p.add32(smem, p.add32(SV_OFF, row_soff[h]))}], {{{vr[0]}, {vr[1]}, {vr[2]}, {vr[3]}}};")

    p.emit("bar.sync 0;")

    # QK^T: s[0..7] = Q[16, 32] @ K_tile[64, 32]^T
    if use_f16acc:
        s = [p.regs("b32", 2) for _ in range(8)]
        for tile in s:
            for r in tile:
                p.emit(f"mov.b32 {r}, 0;")
    else:
        s = [p.regs("f32", 4) for _ in range(8)]
        for tile in s:
            for r in tile:
                p.emit(f"mov.f32 {r}, 0f00000000;")
    for np_ in range(4):
        for kh in range(2):
            rk = ldm4(p, k_ld_off[(np_, kh)])
            aq = aQ_raw[kh]
            if k_step == 16:
                fn16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                fn16(p, s[2 * np_],     aq, (rk[0], rk[1]), s[2 * np_])
                fn16(p, s[2 * np_ + 1], aq, (rk[2], rk[3]), s[2 * np_ + 1])
            else:
                fn8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                fn8(p, s[2 * np_],     (aq[0], aq[1]), rk[0], s[2 * np_])
                fn8(p, s[2 * np_],     (aq[2], aq[3]), rk[1], s[2 * np_])
                fn8(p, s[2 * np_ + 1], (aq[0], aq[1]), rk[2], s[2 * np_ + 1])
                fn8(p, s[2 * np_ + 1], (aq[2], aq[3]), rk[3], s[2 * np_ + 1])

    # Bit-exact attention_exp_global with exact tail predication (out-of-range keys -> exact +0.0)
    aW = []
    kcol_base = p.add32(k0, p.shl32(t, 1))
    for m in range(8):
        if use_f16acc:
            sf0, sf1 = unpack_f16x2_to_f32(p, s[m][0])
            sf2, sf3 = unpack_f16x2_to_f32(p, s[m][1])
        else:
            sf0, sf1, sf2, sf3 = s[m][0], s[m][1], s[m][2], s[m][3]
        kc0 = p.add32(kcol_base, p.imm32(m * 8))
        kc1 = p.add32(kc0, p.imm32(1))
        pv0 = p.setp("lt.u32", kc0, tokens)
        pv1 = p.setp("lt.u32", kc1, tokens)
        w0, wh0 = attn_exp_global_pred(p, sf0, pv0)
        w1, wh1 = attn_exp_global_pred(p, sf1, pv1)
        w2, wh2 = attn_exp_global_pred(p, sf2, pv0)
        w3, wh3 = attn_exp_global_pred(p, sf3, pv1)
        p.emit(f"add.rn.f32 {tot0}, {tot0}, {w0};")
        p.emit(f"add.rn.f32 {tot0}, {tot0}, {w1};")
        p.emit(f"add.rn.f32 {tot1}, {tot1}, {w2};")
        p.emit(f"add.rn.f32 {tot1}, {tot1}, {w3};")
        pk0 = p.reg("b32"); p.emit(f"mov.b32 {pk0}, {{{wh0}, {wh1}}};")
        pk1 = p.reg("b32"); p.emit(f"mov.b32 {pk1}, {{{wh2}, {wh3}}};")
        aW.append((pk0, pk1))

    # AV: ctx[0..3] += W[16, 64] @ V_tile[64, 32] (ldmatrix.trans sV)
    for kh in range(4):
        w_ev = aW[2 * kh]
        w_od = aW[2 * kh + 1]
        for np_ in range(2):
            rv = ldm4_trans(p, v_ld_off[(kh, np_)])
            if k_step == 16:
                a16 = (w_ev[0], w_ev[1], w_od[0], w_od[1])
                fn16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                fn16(p, ctx[2 * np_],     a16, (rv[0], rv[1]), ctx[2 * np_])
                fn16(p, ctx[2 * np_ + 1], a16, (rv[2], rv[3]), ctx[2 * np_ + 1])
            else:
                fn8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                fn8(p, ctx[2 * np_],     w_ev, rv[0], ctx[2 * np_])
                fn8(p, ctx[2 * np_],     w_od, rv[1], ctx[2 * np_])
                fn8(p, ctx[2 * np_ + 1], w_ev, rv[2], ctx[2 * np_ + 1])
                fn8(p, ctx[2 * np_ + 1], w_od, rv[3], ctx[2 * np_ + 1])

    p.emit("bar.sync 0;")
    p.emit(f"add.u32 {k0}, {k0}, 64;")
    p.emit(f"bra {loop_lbl};")
    p.emit(f"{end_lbl}:")

    # Reduce denominators across t=0..3, clamp >= 2^-14
    p.emit(f"add.rn.f32 {tot0}, {tot0}, {shfl_bfly_f32(p, tot0, 2)};")
    p.emit(f"add.rn.f32 {tot0}, {tot0}, {shfl_bfly_f32(p, tot0, 1)};")
    p.emit(f"add.rn.f32 {tot1}, {tot1}, {shfl_bfly_f32(p, tot1, 2)};")
    p.emit(f"add.rn.f32 {tot1}, {tot1}, {shfl_bfly_f32(p, tot1, 1)};")
    p.emit(f"max.f32 {tot0}, {tot0}, 0f38800000;")  # 2^-14
    p.emit(f"max.f32 {tot1}, {tot1}, 0f38800000;")

    # Optional debug denominator store (only when pTotDbg != 0 && t == 0 && q_ok)
    p_dbg_nz = p.setp("ne.u64", p_totdbg, 0)
    p_t0 = p.setp("eq.u32", t, 0)
    p_dbg = p.reg("pred"); p.emit(f"and.pred {p_dbg}, {p_dbg_nz}, {p_t0};")
    p_d0 = p.reg("pred"); p.emit(f"and.pred {p_d0}, {p_dbg}, {q_ok[0]};")
    p_d1 = p.reg("pred"); p.emit(f"and.pred {p_d1}, {p_dbg}, {q_ok[1]};")
    dbg_base = p.add64(p_totdbg, p.widen(p.shl32(p.mul32(head, tokens), 2)))
    p.emit(f"@{p_d0} st.global.f32 [{p.add64(dbg_base, p.widen(p.shl32(q_tok[0], 2)))}], {tot0};")
    p.emit(f"@{p_d1} st.global.f32 [{p.add64(dbg_base, p.widen(p.shl32(q_tok[1], 2)))}], {tot1};")

    # Epilogue: IEEE div.rn.f32(ctx[d], total), single FP16 round at store (predicated on q_ok)
    out_row_bytes = p.mul32(heads, 64)
    out0 = p.add64(p_out, p.widen(p.add32(p.mad32(q_tok[0], out_row_bytes, head_ch_off), t4)))
    out1 = p.add64(p_out, p.widen(p.add32(p.mad32(q_tok[1], out_row_bytes, head_ch_off), t4)))
    for nt in range(4):
        if use_f16acc:
            cf0, cf1 = unpack_f16x2_to_f32(p, ctx[nt][0])
            cf2, cf3 = unpack_f16x2_to_f32(p, ctx[nt][1])
        else:
            cf0, cf1, cf2, cf3 = ctx[nt][0], ctx[nt][1], ctx[nt][2], ctx[nt][3]
        d0 = p.reg("f32"); p.emit(f"div.rn.f32 {d0}, {cf0}, {tot0};")
        d1 = p.reg("f32"); p.emit(f"div.rn.f32 {d1}, {cf1}, {tot0};")
        d2 = p.reg("f32"); p.emit(f"div.rn.f32 {d2}, {cf2}, {tot1};")
        d3 = p.reg("f32"); p.emit(f"div.rn.f32 {d3}, {cf3}, {tot1};")
        pk0 = pack_f32x2_to_f16x2_sm75(p, d0, d1)
        pk1 = pack_f32x2_to_f16x2_sm75(p, d2, d3)
        p.emit(f"@{q_ok[0]} st.global.b32 [{out0}+{nt * 16}], {pk0};")
        p.emit(f"@{q_ok[1]} st.global.b32 [{out1}+{nt * 16}], {pk1};")

    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--k-step", type=int, default=8)
    ap.add_argument("--accum", choices=["f32", "f16"], default="f32")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    name, ptx = make_global_attn_f16(cfg, k_step=args.k_step, accum=args.accum)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(ptx)
    print(name)


if __name__ == "__main__":
    main()
