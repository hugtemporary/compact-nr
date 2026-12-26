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
# Adapted in structure from reference/open-dlss/scripts/ptx/qkv_e4m3.py and swin.py
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for FP16 sm_75 baseline:
#   - Shifted 8x8 windowed cosine attention (head_dim=32, 64 tokens in (2_yc,2_xc,4_yf,4_xf))
#   - Exact window_attn.comp Q/K cosine norm (FP16 rounded) and bit-exact attention_exp_local
#   - mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 for both QK^T and AV (FP32 accum only)
#   - ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 for V (avoids manual transpose)
#   - 64-byte row XOR swizzle: chunk ^= (row >> 1) & 3 (0 bank conflicts)
#   - Single bar.sync 0; NO cp.async, NO sm_80 f16x2 ops.

"""Step G item 2c: sm_75 FP16 shifted 8x8 windowed attention PTX generator."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import ldm4, mma_f16_f16, mma_f16_f32, mma_f16_k16_f16, pack_f32x2_to_f16x2_sm75, swizzle_chunk


def ldm4_trans(p, addr):
    r = p.regs("b32", 4)
    p.emit(f"ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}];")
    return r


def shfl_bfly_f32(p, val, mask):
    r = p.reg("f32")
    p.emit(f"shfl.sync.bfly.b32 {r}, {val}, {mask}, 0x1f, 0xffffffff;")
    return r


def unpack_f16x2_to_f32x2(p, pk):
    h0, h1 = p.reg("b16"), p.reg("b16")
    p.emit(f"mov.b32 {{{h0}, {h1}}}, {pk};")
    f0, f1 = p.reg("f32"), p.reg("f32")
    p.emit(f"cvt.f32.f16 {f0}, {h0};")
    p.emit(f"cvt.f32.f16 {f1}, {h1};")
    return f0, f1


def attn_exp_local_sm75(p, logit):
    """Bit-exact match to window_attn.comp attention_exp_local(), sm_75 scalar only."""
    ramp = p.reg("f32")
    p.emit(f"fma.rn.f32 {ramp}, {logit}, 0f3D380000, 0f3FA68000;")  # 0.044921875, 1.30078125
    p.emit(f"max.f32 {ramp}, {ramp}, 0f3F840000;")                  # 1.03125
    p.emit(f"min.f32 {ramp}, {ramp}, 0f3FC8E000;")                  # 1.5693359375
    hb = p.reg("b16")
    p.emit(f"cvt.rn.f16.f32 {hb}, {ramp};")
    p.emit(f"and.b16 {hb}, {hb}, 0x03FF;")
    p.emit(f"shl.b16 {hb}, {hb}, 5;")
    w = p.reg("f32")
    p.emit(f"cvt.f32.f16 {w}, {hb};")
    return w


def make_window_attn_f16(cfg: KernelConfig, max_regs=None, k_step=8, accum="f32"):
    """Shifted 8x8 windowed cosine attention (head_dim=32, 64 tokens).

    Params: (u64 pQkv, u64 pTemp, u64 pBias, u64 pOut, u32 W, u32 H, u32 heads, u32 top, u32 left)
      QKV  : [H, W, heads, 3, 32] FP16
      Temp : [heads]              FP16
      Bias : [heads, 64, 64]      FP16
      Out  : [H, W, heads * 32]   FP16
    Grid: (winCols, winRows, heads), Block: (128, 1, 1) = 4 warps (16 tokens/warp).
    SMEM: sQ (4096 B) + sK (4096 B) + sV (4096 B) = 12,288 B.

    accum "f32": m16n8k8 f32.f16.f16.f32 (diagnostic path only).
    accum "f16": f16.f16.f16.f16, m16n8k8 (k_step 8, sm_75) or m16n8k16 (k_step 16, sm_80+). Softmax and norms stay FP32.
    """
    f16acc = accum == "f16"
    assert k_step == 8 or (f16acc and cfg.target != "sm_75")

    def mma16(d, a, b):
        """d += A[16 x 16] @ B[8 x 16]^T; a = two k8 fragments, b = two k8 fragments."""
        if not f16acc:
            mma_f16_f32(p, d, a[0], b[0], d)
            mma_f16_f32(p, d, a[1], b[1], d)
        elif k_step == 16:
            mma_f16_k16_f16(p, d, (*a[0], *a[1]), b, d)
        else:
            mma_f16_f16(p, d, a[0], b[0], d)
            mma_f16_f16(p, d, a[1], b[1], d)
    assert cfg.target in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_120")
    SQ_OFF = 0
    SK_OFF = 4096
    SV_OFF = 8192
    SHARED_BYTES = 12288
    THREADS = 128

    name = f"window_attn_f16_k{k_step}_f16acc_ptx" if f16acc else "window_attn_f16_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    params = [
        ("u64", "pQkv"), ("u64", "pTemp"), ("u64", "pBias"), ("u64", "pOut"),
        ("u32", "W"), ("u32", "H"), ("u32", "heads"), ("u32", "top"), ("u32", "left"),
    ]
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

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
    wc = p.special("ctaid.x")
    wr = p.special("ctaid.y")
    head = p.special("ctaid.z")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    g = p.shr32(lane, 2)  # 0..7
    t = p.and32(lane, 3)  # 0..3 (4 lanes x 8 FP16 = 32 channels)
    smem = p.shared_addr(p.imm32(0))

    # Load bTemp[head] (FP16 -> FP32)
    temp_h = p.reg("b16")
    temp_addr = p.add64(p_temp, p.widen(p.shl32(head, 1)))
    p.emit(f"ld.global.nc.b16 {temp_h}, [{temp_addr}];")
    temp_f = p.reg("f32")
    p.emit(f"cvt.f32.f16 {temp_f}, {temp_h};")

    # Pixel strides
    qkvc_bytes = p.mul32(heads, 192)
    outc_bytes = p.mul32(heads, 64)
    head_qkv_off = p.mul32(head, 192)
    head_out_off = p.mul32(head, 64)
    wx8 = p.shl32(wc, 3)
    wy8 = p.shl32(wr, 3)

    # This warp owns tokens 16*warp + g (h=0) and 16*warp + g + 8 (h=1)
    # Token order: (2_yc, 2_xc, 4_yf, 4_xf) matches window_attn.comp directly.
    tok = []
    inside = []
    pix = []
    for h in range(2):
        tk = p.add32(p.shl32(warp, 4), p.add32(g, p.imm32(8 * h)))
        ty = p.or32(p.shl32(p.shr32(tk, 5), 2), p.and32(p.shr32(tk, 2), 3))
        tx = p.or32(p.shl32(p.and32(p.shr32(tk, 4), 1), 2), p.and32(tk, 3))
        iy = p.sub32(p.add32(wy8, ty), top)
        ix = p.sub32(p.add32(wx8, tx), left)
        py_ok = p.setp("lt.u32", iy, H)
        px_ok = p.setp("lt.u32", ix, W)
        ok = p.reg("pred")
        p.emit(f"and.pred {ok}, {py_ok}, {px_ok};")
        tok.append(tk)
        inside.append(ok)
        pix.append(p.mad32(iy, W, ix))

    # Load Q, K, V (16B/lane = 8 FP16s; 4 lanes = 32 channels), cosine-norm Q/K, store sQ/sK/sV
    t16 = p.shl32(t, 4)
    for h in range(2):
        qkv_addr = p.add64(p_qkv, p.widen(p.add32(p.mad32(pix[h], qkvc_bytes, head_qkv_off), t16)))
        qr = p.regs("b32", 4)
        kr = p.regs("b32", 4)
        vr = p.regs("b32", 4)
        for rx in (qr, kr, vr):
            for x in rx:
                p.emit(f"mov.b32 {x}, 0;")
        p.emit(f"@{inside[h]} ld.global.nc.v4.b32 {{{qr[0]}, {qr[1]}, {qr[2]}, {qr[3]}}}, [{qkv_addr}];")
        p.emit(f"@{inside[h]} ld.global.nc.v4.b32 {{{kr[0]}, {kr[1]}, {kr[2]}, {kr[3]}}}, [{qkv_addr}+64];")
        p.emit(f"@{inside[h]} ld.global.nc.v4.b32 {{{vr[0]}, {vr[1]}, {vr[2]}, {vr[3]}}}, [{qkv_addr}+128];")

        # Unpack to FP32 and accumulate squared norms (Q and K)
        qf = []
        kf = []
        qn = p.reg("f32"); p.emit(f"mov.f32 {qn}, 0f00000000;")
        kn = p.reg("f32"); p.emit(f"mov.f32 {kn}, 0f00000000;")
        for i in range(4):
            a0, a1 = unpack_f16x2_to_f32x2(p, qr[i])
            b0, b1 = unpack_f16x2_to_f32x2(p, kr[i])
            qf.extend((a0, a1))
            kf.extend((b0, b1))
            p.emit(f"fma.rn.f32 {qn}, {a0}, {a0}, {qn};")
            p.emit(f"fma.rn.f32 {qn}, {a1}, {a1}, {qn};")
            p.emit(f"fma.rn.f32 {kn}, {b0}, {b0}, {kn};")
            p.emit(f"fma.rn.f32 {kn}, {b1}, {b1}, {kn};")

        # Reduce across the 4 lanes t=0..3 sharing this token row
        p.emit(f"add.f32 {qn}, {qn}, {shfl_bfly_f32(p, qn, 2)};")
        p.emit(f"add.f32 {qn}, {qn}, {shfl_bfly_f32(p, qn, 1)};")
        p.emit(f"add.f32 {kn}, {kn}, {shfl_bfly_f32(p, kn, 2)};")
        p.emit(f"add.f32 {kn}, {kn}, {shfl_bfly_f32(p, kn, 1)};")

        qden = p.reg("f32"); p.emit(f"sqrt.rn.f32 {qden}, {qn};")
        p.emit(f"max.f32 {qden}, {qden}, 0f3C000000;")  # 2^-7
        qinv = p.reg("f32"); p.emit(f"div.rn.f32 {qinv}, {temp_f}, {qden};")

        kden = p.reg("f32"); p.emit(f"sqrt.rn.f32 {kden}, {kn};")
        p.emit(f"max.f32 {kden}, {kden}, 0f3C000000;")
        kinv = p.reg("f32"); p.emit(f"rcp.rn.f32 {kinv}, {kden};")

        qpk = []
        kpk = []
        for i in range(4):
            s0 = p.reg("f32"); p.emit(f"mul.rn.f32 {s0}, {qf[2 * i]}, {qinv};")
            s1 = p.reg("f32"); p.emit(f"mul.rn.f32 {s1}, {qf[2 * i + 1]}, {qinv};")
            qpk.append(pack_f32x2_to_f16x2_sm75(p, s0, s1))
            u0 = p.reg("f32"); p.emit(f"mul.rn.f32 {u0}, {kf[2 * i]}, {kinv};")
            u1 = p.reg("f32"); p.emit(f"mul.rn.f32 {u1}, {kf[2 * i + 1]}, {kinv};")
            kpk.append(pack_f32x2_to_f16x2_sm75(p, u0, u1))

        # Store swizzled rows to sQ, sK, sV (64B row, chunk ^= (row >> 1) & 3)
        pchk = swizzle_chunk(p, tok[h], t, "row1_m3")
        roff = p.add32(p.shl32(tok[h], 6), p.shl32(pchk, 4))
        p.emit(f"st.shared.v4.b32 [{p.add32(smem, p.add32(SQ_OFF, roff))}], {{{qpk[0]}, {qpk[1]}, {qpk[2]}, {qpk[3]}}};")
        p.emit(f"st.shared.v4.b32 [{p.add32(smem, p.add32(SK_OFF, roff))}], {{{kpk[0]}, {kpk[1]}, {kpk[2]}, {kpk[3]}}};")
        p.emit(f"st.shared.v4.b32 [{p.add32(smem, p.add32(SV_OFF, roff))}], {{{vr[0]}, {vr[1]}, {vr[2]}, {vr[3]}}};")

    # Pre-load bBias[head, tok[0..1], 8*m + 2*t .. +1] straight into s[0..7] FP32 accumulators!
    bias_head_off = p.shl32(head, 13)  # 64 * 64 * 2 = 8192 B
    bias_base = []
    for h in range(2):
        # Row byte offset = tok[h] * 128 + t * 4
        boff = p.add32(bias_head_off, p.add32(p.shl32(tok[h], 7), p.shl32(t, 2)))
        bias_base.append(p.add64(p_bias, p.widen(boff)))
    s = [None if f16acc else p.regs("f32", 4) for _ in range(8)]
    for m in range(8):
        bp0 = p.reg("b32"); p.emit(f"ld.global.nc.b32 {bp0}, [{bias_base[0]}+{m * 16}];")
        bp1 = p.reg("b32"); p.emit(f"ld.global.nc.b32 {bp1}, [{bias_base[1]}+{m * 16}];")
        if f16acc:
            s[m] = [bp0, bp1]
            continue
        f0, f1 = unpack_f16x2_to_f32x2(p, bp0)
        f2, f3 = unpack_f16x2_to_f32x2(p, bp1)
        p.emit(f"mov.f32 {s[m][0]}, {f0};")
        p.emit(f"mov.f32 {s[m][1]}, {f1};")
        p.emit(f"mov.f32 {s[m][2]}, {f2};")
        p.emit(f"mov.f32 {s[m][3]}, {f3};")

    # Single barrier for the entire kernel!
    p.emit("bar.sync 0;")

    # --- QK^T: s[0..7] = bBias + Q[16, 32] @ K[64, 32]^T (FP32 accumulate) ---
    l8 = p.and32(lane, 7)
    lm = p.shr32(lane, 3)  # 0..3
    a_r_l = p.add32(l8, p.shl32(p.and32(lm, 1), 3))
    a_c_l = p.shr32(lane, 4)  # 0 or 1
    a_r_abs = p.add32(p.shl32(warp, 4), a_r_l)
    aQ = []
    for kh in range(2):
        bc = p.add32(a_c_l, 2 * kh)
        q_addr = p.add32(smem, p.add32(SQ_OFF, p.add32(p.shl32(a_r_abs, 6), p.shl32(swizzle_chunk(p, a_r_abs, bc, "row1_m3"), 4))))
        r = ldm4(p, q_addr)
        aQ.append((r[0], r[1]))
        aQ.append((r[2], r[3]))

    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(lm, 1)
    for np_ in range(4):
        bn = p.add32(b_n_l, np_ * 16)
        for kh in range(2):
            bc = p.add32(b_c_l, 2 * kh)
            k_addr = p.add32(smem, p.add32(SK_OFF, p.add32(p.shl32(bn, 6), p.shl32(swizzle_chunk(p, bn, bc, "row1_m3"), 4))))
            r = ldm4(p, k_addr)
            mma16(s[2 * np_], aQ[2 * kh:2 * kh + 2], (r[0], r[1]))
            mma16(s[2 * np_ + 1], aQ[2 * kh:2 * kh + 2], (r[2], r[3]))

    # --- FP32 Softmax (bit-exact attention_exp_local) -> FP16 A-fragments (1:1 C->A register handoff) ---
    aP = []
    # Compute exp weights and per-row sums in FP32 (row0 = m[0],m[1]; row1 = m[2],m[3])
    tot0 = p.reg("f32"); p.emit(f"mov.f32 {tot0}, 0f00000000;")
    tot1 = p.reg("f32"); p.emit(f"mov.f32 {tot1}, 0f00000000;")
    ws = []
    for m in range(8):
        if f16acc:
            s[m] = [*unpack_f16x2_to_f32x2(p, s[m][0]), *unpack_f16x2_to_f32x2(p, s[m][1])]
        w0 = attn_exp_local_sm75(p, s[m][0])
        w1 = attn_exp_local_sm75(p, s[m][1])
        w2 = attn_exp_local_sm75(p, s[m][2])
        w3 = attn_exp_local_sm75(p, s[m][3])
        p.emit(f"add.f32 {tot0}, {tot0}, {w0};")
        p.emit(f"add.f32 {tot0}, {tot0}, {w1};")
        p.emit(f"add.f32 {tot1}, {tot1}, {w2};")
        p.emit(f"add.f32 {tot1}, {tot1}, {w3};")
        ws.append((w0, w1, w2, w3))

    p.emit(f"add.f32 {tot0}, {tot0}, {shfl_bfly_f32(p, tot0, 2)};")
    p.emit(f"add.f32 {tot0}, {tot0}, {shfl_bfly_f32(p, tot0, 1)};")
    p.emit(f"add.f32 {tot1}, {tot1}, {shfl_bfly_f32(p, tot1, 2)};")
    p.emit(f"add.f32 {tot1}, {tot1}, {shfl_bfly_f32(p, tot1, 1)};")
    p.emit(f"max.f32 {tot0}, {tot0}, 0f38800000;")  # 2^-14
    p.emit(f"max.f32 {tot1}, {tot1}, 0f38800000;")
    inv0 = p.reg("f32"); p.emit(f"rcp.rn.f32 {inv0}, {tot0};")
    inv1 = p.reg("f32"); p.emit(f"rcp.rn.f32 {inv1}, {tot1};")

    for m in range(8):
        p0 = p.reg("f32"); p.emit(f"mul.rn.f32 {p0}, {ws[m][0]}, {inv0};")
        p1 = p.reg("f32"); p.emit(f"mul.rn.f32 {p1}, {ws[m][1]}, {inv0};")
        p2 = p.reg("f32"); p.emit(f"mul.rn.f32 {p2}, {ws[m][2]}, {inv1};")
        p3 = p.reg("f32"); p.emit(f"mul.rn.f32 {p3}, {ws[m][3]}, {inv1};")
        pk0 = pack_f32x2_to_f16x2_sm75(p, p0, p1)
        pk1 = pack_f32x2_to_f16x2_sm75(p, p2, p3)
        aP.append((pk0, pk1))

    # --- AV: out[0..3] = P[16, 64] @ V[64, 32] (ldmatrix.trans on sV, FP32 accumulate) ---
    out = [[p.imm32(0), p.imm32(0)] if f16acc else p.regs("f32", 4) for _ in range(4)]
    for tile in out:
        for r in tile if not f16acc else ():
            p.emit(f"mov.f32 {r}, 0f00000000;")

    v_k_l = p.add32(l8, p.shl32(p.and32(lm, 1), 3))  # 0..15
    v_c_l = p.shr32(lm, 1)                           # 0 or 1
    for kh in range(4):
        vk = p.add32(v_k_l, kh * 16)
        for np_ in range(2):
            vc = p.add32(v_c_l, np_ * 2)
            v_addr = p.add32(smem, p.add32(SV_OFF, p.add32(p.shl32(vk, 6), p.shl32(swizzle_chunk(p, vk, vc, "row1_m3"), 4))))
            r = ldm4_trans(p, v_addr)
            mma16(out[2 * np_], aP[2 * kh:2 * kh + 2], (r[0], r[1]))
            mma16(out[2 * np_ + 1], aP[2 * kh:2 * kh + 2], (r[2], r[3]))

    # --- Epilogue: direct FP16 store to bOut[H, W, heads * 32] ---
    t4 = p.shl32(t, 2)
    out0 = p.add64(p_out, p.widen(p.add32(p.mad32(pix[0], outc_bytes, head_out_off), t4)))
    out1 = p.add64(p_out, p.widen(p.add32(p.mad32(pix[1], outc_bytes, head_out_off), t4)))
    for nt in range(4):
        if f16acc:
            pk0, pk1 = out[nt]
        else:
            pk0 = pack_f32x2_to_f16x2_sm75(p, out[nt][0], out[nt][1])
            pk1 = pack_f32x2_to_f16x2_sm75(p, out[nt][2], out[nt][3])
        p.emit(f"@{inside[0]} st.global.b32 [{out0}+{nt * 16}], {pk0};")
        p.emit(f"@{inside[1]} st.global.b32 [{out1}+{nt * 16}], {pk1};")

    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--k-step", type=int, choices=(8, 16), default=8)
    ap.add_argument("--accum", choices=("f32", "f16"), default="f32")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    name, ptx = make_window_attn_f16(cfg, k_step=args.k_step, accum=args.accum)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(ptx)
    print(name)


if __name__ == "__main__":
    main()

