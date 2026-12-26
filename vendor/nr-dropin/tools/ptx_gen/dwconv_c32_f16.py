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
# Step G item 2e: sm_75 FP16 fused V-proj -> DWConv 3x3 -> out-proj (+ f2 residual+gain)
# for C=32 DWConv blocks (6 blocks: first, last, enc.0.{0,1}, dec.0.{0,1}).
#   - 18x18 halo-padded input tile -> 16x16 valid output tile (100% warp util in Phase 2,
#     zero partial edge CTAs on 1920x1152 and 960x576).
#   - Exact GLSL rounding points reproduced:
#       1) V-proj FP32 accum -> round to FP16 -> sV (out-of-image forced exact +0.0)
#       2) DWConv 3x3 FP32 accum over 9 taps -> round once to FP16 -> 1:1 register handoff
#          into m16n8k8 A-fragment (zero sD SMEM staging, zero extra barrier)
#       3) out-proj FP32 accum -> fused f2 (fma res*gain) -> single FP16 st.global.b32
#   - sV pixel stride = 80 B (20 words): 32/32 unique banks, max_way = 1 (0 bank conflicts)
#   - Total SMEM = 25,920 (sV) + 2,048 (sWv) + 2,048 (sWo) = 30,016 B (29.31 KB)
#   - sm_75-allowed instructions only; NO cp.async, NO m16n8k16, NO sm_80 f16x2 ops.

"""Step G item 2e: sm_75 FP16 fused C=32 V-proj -> DWConv 3x3 -> out-proj PTX generator."""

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


def make_dwconv_blk_c32_f16(cfg: KernelConfig, k_step: int = 8, accum: str = "f32", max_regs=None, mode=None):
    """Fused C=32 V-proj -> DWConv 3x3 -> out-proj (+ f2 residual+gain).

    Params: (u64 pX, u64 pWv, u64 pWdw, u64 pWo, u64 pGain, u64 pOut, u32 W, u32 H)
      X    : [H, W, 32]      FP16 (immutable residual skip + V-proj input)
      Wv   : [32, 32]        FP16 row-major
      Wdw  : [32, 1, 3, 3]   FP16 ([c * 9 + ky * 3 + kx])
      Wo   : [32, 32]        FP16 row-major
      Gain : [32]            FP16
      Out  : [H, W, 32]      FP16 (may not alias X)
    Grid: (ceil(W / 16), ceil(H / 16), 1), Block: (256, 1, 1) = 8 warps.
    """
    assert cfg.target in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_120")
    assert k_step in (8, 16)
    assert accum in ("f32", "f16")
    if k_step == 16:
        assert cfg.target != "sm_75", "k_step=16 requires sm_80 or newer"
    use_f16acc = (accum == "f16")

    SV_STRIDE = 80                # 80 B/pixel (20 words -> 32/32 unique banks, 0 conflicts)
    SV_OFF = 0
    SV_BYTES = 324 * SV_STRIDE    # 25,920 B
    SWV_OFF = SV_BYTES            # 25,920
    SWV_BYTES = 32 * 64           # 2,048 B
    SWO_OFF = SWV_OFF + SWV_BYTES # 27,968
    SWO_BYTES = 32 * 64           # 2,048 B
    SHARED_BYTES = SWO_OFF + SWO_BYTES  # 30,016 B (29.31 KB)
    THREADS = 256

    if use_f16acc:
        ktag = f"_k{k_step}"
        atag = "_f16acc"
    else:
        ktag = "_k16" if k_step == 16 else ""
        atag = ""
    name = f"dwconv_blk_c32_f16{ktag}{atag}_ptx"
    ptx_ver = "8.0" if (k_step == 16 and cfg.version == "7.5") else cfg.version
    if mode:
        # V2 graph variants: DWConv as fma.f16x2; pAux = 2x2 average output (avg) or head weights [4, 32] (head: Out [H, W, 4])
        assert use_f16acc and mode in ("std", "avg", "head")
        name = f"dwblk_c32_{mode}_f16_k{k_step}_ptx"
    p = Ptx(target=cfg.target, version=ptx_ver)
    params = [
        ("u64", "pX"), ("u64", "pWv"), ("u64", "pWdw"), ("u64", "pWo"),
        ("u64", "pGain"), ("u64", "pOut"), ("u32", "W"), ("u32", "H"),
    ] + ([("u64", "pAux")] if mode else [])
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

    p_x = p.load_param_u64("pX")
    p_wv = p.load_param_u64("pWv")
    p_wdw = p.load_param_u64("pWdw")
    p_wo = p.load_param_u64("pWo")
    p_gain = p.load_param_u64("pGain")
    p_out = p.load_param_u64("pOut")
    W = p.load_param_u32("W")
    H = p.load_param_u32("H")

    tid = p.special("tid.x")
    bx = p.special("ctaid.x")
    by = p.special("ctaid.y")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    g = p.shr32(lane, 2)  # 0..7
    t = p.and32(lane, 3)  # 0..3
    tile_x = p.shl32(bx, 4)  # bx * 16
    tile_y = p.shl32(by, 4)  # by * 16
    smem = p.shared_addr(p.imm32(0))

    # --- Load sWv (tid 0..127) and sWo (tid 128..255) in parallel (16B/thread exact) ---
    w_is_o = p.setp("ge.u32", tid, 128)
    w_cid = p.and32(tid, 127)
    w_row = p.shr32(w_cid, 2)       # 0..31
    w_chk = p.and32(w_cid, 3)       # 0..3
    w_pchk = swizzle_chunk(p, w_row, w_chk, "row1_m3")
    w_src_base = p.reg("b64")
    p.emit(f"selp.b64 {w_src_base}, {p_wo}, {p_wv}, {w_is_o};")
    w_src = p.add64(w_src_base, p.widen(p.shl32(w_cid, 4)))
    w_dst_base = p.selp32(w_is_o, p.imm32(SWO_OFF), p.imm32(SWV_OFF))
    w_dst = p.add32(smem, p.add32(w_dst_base, p.add32(p.shl32(w_row, 6), p.shl32(w_pchk, 4))))
    wr = p.regs("b32", 4)
    p.emit(f"ld.global.nc.v4.b32 {{{wr[0]}, {wr[1]}, {wr[2]}, {wr[3]}}}, [{w_src}];")
    p.emit(f"st.shared.v4.b32 [{w_dst}], {{{wr[0]}, {wr[1]}, {wr[2]}, {wr[3]}}};")

    # Barrier #1: sWv and sWo ready
    p.emit("bar.sync 0;")

    # --- Precompute ldmatrix B addresses for sWv and sWo (64B swizzled rows) ---
    l8 = p.and32(lane, 7)
    lm = p.shr32(lane, 3)
    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(lm, 1)
    wv_b = {}
    wo_b = {}
    for np_ in range(2):
        bn = p.add32(b_n_l, np_ * 16)
        for kh in range(2):
            bc = p.add32(b_c_l, 2 * kh)
            off = p.add32(p.shl32(bn, 6), p.shl32(swizzle_chunk(p, bn, bc, "row1_m3"), 4))
            wv_b[(np_, kh)] = p.add32(smem, p.add32(SWV_OFF, off))
            wo_b[(np_, kh)] = p.add32(smem, p.add32(SWO_OFF, off))

    # Preload Wv B-fragments into registers once (reused across all 3 Phase-1 rounds!)
    wv_frags = [[ldm4(p, wv_b[(np_, kh)]) for np_ in range(2)] for kh in range(2)]

    # --- Phase 1: V-proj on all 324 halo-padded tokens (21 m16 tiles across 8 warps) ---
    # Round 0: warps 0..7 -> tiles 0..7
    # Round 1: warps 0..7 -> tiles 8..15
    # Round 2: warps 0..4 -> tiles 16..20 (tile 20 masks tk >= 324)
    w_bytes = p.shl32(W, 6)  # W * 64 bytes/row
    t4 = p.shl32(t, 2)

    def emit_vproj_tile(tile_idx_reg, guard_pred=None):
        skip_lbl = p.label("SKVP")
        if guard_pred is not None:
            p.emit(f"@!{guard_pred} bra {skip_lbl};")
        tk0 = p.add32(p.shl32(tile_idx_reg, 4), g)
        tk1 = p.add32(tk0, 8)
        tks = [tk0, tk1]
        in_ok = []
        x_addrs = []
        sv_addrs = []
        for h in range(2):
            tk = tks[h]
            in_tk = p.setp("lt.u32", tk, 324)
            hy = p.reg("b32"); hx = p.reg("b32")
            p.emit(f"div.u32 {hy}, {tk}, 18;")
            p.emit(f"rem.u32 {hx}, {tk}, 18;")
            iy = p.sub32(p.add32(tile_y, hy), p.imm32(1))
            ix = p.sub32(p.add32(tile_x, hx), p.imm32(1))
            py = p.setp("lt.u32", iy, H)   # unsigned < handles negative -1 as out-of-bounds!
            px = p.setp("lt.u32", ix, W)
            ok = p.reg("pred")
            p.emit(f"and.pred {ok}, {py}, {px};")
            p.emit(f"and.pred {ok}, {ok}, {in_tk};")
            in_ok.append(ok)
            # Global X address (safe even when !ok because load is predicated)
            off = p.mad32(iy, w_bytes, p.add32(p.shl32(ix, 6), t4))
            x_addrs.append(p.add64(p_x, p.widen(off)))
            # sV pixel address (stride 80 B, bank-conflict-free)
            sv_off = p.add32(p.mul32(tk, SV_STRIDE), t4)
            sv_addrs.append(p.add32(smem, p.add32(SV_OFF, sv_off)))

        # Load X directly into m16n8k8 A-fragments: 4 k8 steps x 2 rows
        a_x = []
        for kh in range(4):
            a0 = p.reg("b32"); p.emit(f"mov.b32 {a0}, 0;")
            a1 = p.reg("b32"); p.emit(f"mov.b32 {a1}, 0;")
            p.emit(f"@{in_ok[0]} ld.global.cg.b32 {a0}, [{x_addrs[0]}+{kh * 16}];")
            p.emit(f"@{in_ok[1]} ld.global.cg.b32 {a1}, [{x_addrs[1]}+{kh * 16}];")
            a_x.append((a0, a1))

        if use_f16acc:
            acc_v = [p.regs("b32", 2) for _ in range(4)]
            for tile in acc_v:
                for r in tile:
                    p.emit(f"mov.b32 {r}, 0;")
        else:
            acc_v = [p.regs("f32", 4) for _ in range(4)]
            for tile in acc_v:
                for r in tile:
                    p.emit(f"mov.f32 {r}, 0f00000000;")

        for kh in range(2):
            for np_ in range(2):
                b = wv_frags[kh][np_]
                if k_step == 16:
                    a16 = (a_x[2 * kh][0], a_x[2 * kh][1], a_x[2 * kh + 1][0], a_x[2 * kh + 1][1])
                    fn16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                    fn16(p, acc_v[2 * np_],     a16, (b[0], b[1]), acc_v[2 * np_])
                    fn16(p, acc_v[2 * np_ + 1], a16, (b[2], b[3]), acc_v[2 * np_ + 1])
                else:
                    fn8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                    fn8(p, acc_v[2 * np_],     a_x[2 * kh],     b[0], acc_v[2 * np_])
                    fn8(p, acc_v[2 * np_],     a_x[2 * kh + 1], b[1], acc_v[2 * np_])
                    fn8(p, acc_v[2 * np_ + 1], a_x[2 * kh],     b[2], acc_v[2 * np_ + 1])
                    fn8(p, acc_v[2 * np_ + 1], a_x[2 * kh + 1], b[3], acc_v[2 * np_ + 1])

        # Round V to FP16 & force exact IEEE-754 +0.0 on out-of-image halo tokens!
        for nt in range(4):
            if use_f16acc:
                pk0, pk1 = acc_v[nt][0], acc_v[nt][1]
            else:
                pk0 = pack_f32x2_to_f16x2_sm75(p, acc_v[nt][0], acc_v[nt][1])
                pk1 = pack_f32x2_to_f16x2_sm75(p, acc_v[nt][2], acc_v[nt][3])
            in_tk0 = p.setp("lt.u32", tk0, 324)
            in_tk1 = p.setp("lt.u32", tk1, 324)
            pk0_z = p.selp32(in_ok[0], pk0, p.imm32(0))
            pk1_z = p.selp32(in_ok[1], pk1, p.imm32(0))
            p.emit(f"@{in_tk0} st.shared.b32 [{sv_addrs[0]}+{nt * 16}], {pk0_z};")
            p.emit(f"@{in_tk1} st.shared.b32 [{sv_addrs[1]}+{nt * 16}], {pk1_z};")
        if guard_pred is not None:
            p.emit(f"{skip_lbl}:")

    emit_vproj_tile(warp)
    emit_vproj_tile(p.add32(warp, 8))
    p_r2 = p.setp("lt.u32", warp, 5)
    emit_vproj_tile(p.add32(warp, 16), guard_pred=p_r2)

    # Barrier #2: all 324 V halo-padded tokens ready in sV
    p.emit("bar.sync 0;")

    # --- Preload gain[32] (4 x f16 -> f32 pairs) and sWo B-fragments ---
    gain_addr = p.add64(p_gain, p.widen(t4))
    gains = []
    for nt in range(4):
        gp = p.reg("b32")
        p.emit(f"ld.global.nc.b32 {gp}, [{gain_addr}+{nt * 16}];")
        gh0, gh1 = p.reg("b16"), p.reg("b16")
        p.emit(f"mov.b32 {{{gh0}, {gh1}}}, {gp};")
        gf0, gf1 = p.reg("f32"), p.reg("f32")
        p.emit(f"cvt.f32.f16 {gf0}, {gh0};")
        p.emit(f"cvt.f32.f16 {gf1}, {gh1};")
        gains.append((gf0, gf1))

    wo_frags = [[ldm4(p, wo_b[(np_, kh)]) for np_ in range(2)] for kh in range(2)]

    # --- Preload Wdw[c0, 0..8] and Wdw[c1, 0..8] for all 4 k8 slices (reused across 2 output rows) ---
    # Each lane (g, t) owns channels c0 = 8*kh + 2*t, c1 = c0 + 1
    wdw = []  # wdw[kh][tap] = (w0_f32, w1_f32)
    for kh in range(4):
        c0 = p.add32(p.imm32(kh * 8), p.shl32(t, 1))
        w0_base = p.add64(p_wdw, p.widen(p.mul32(c0, 18)))  # 9 * 2 bytes per channel
        taps = []
        for tap in range(9):
            wh0 = p.reg("b16"); wh1 = p.reg("b16")
            p.emit(f"ld.global.nc.b16 {wh0}, [{w0_base}+{tap * 2}];")
            p.emit(f"ld.global.nc.b16 {wh1}, [{w0_base}+{18 + tap * 2}];")
            if mode:
                wp = p.reg("b32")
                p.emit(f"mov.b32 {wp}, {{{wh0}, {wh1}}};")
                taps.append((wp, None))
                continue
            wf0 = p.reg("f32"); wf1 = p.reg("f32")
            p.emit(f"cvt.f32.f16 {wf0}, {wh0};")
            p.emit(f"cvt.f32.f16 {wf1}, {wh1};")
            taps.append((wf0, wf1))
        wdw.append(taps)

    p_aux = p.load_param_u64("pAux") if mode else None
    if mode == "head":
        head_b = [p.imm32(0) for _ in range(4)]
        g_ok = p.setp("lt.u32", g, 4)
        hb = p.add64(p_aux, p.widen(p.add32(p.shl32(g, 6), t4)))
        for q in range(4):
            p.emit(f"@{g_ok} ld.global.nc.b32 {head_b[q]}, [{hb}+{q * 16}];")

    # --- Phase 2: 2 interior output rows per warp (100% warp util, 256 exact pixels) ---
    for rm in range(2):
        oy = p.add32(p.shl32(warp, 1), p.imm32(rm))
        iy = p.add32(tile_y, oy)
        ix0 = p.add32(tile_x, g)
        ix1 = p.add32(ix0, 8)
        ok0 = p.reg("pred"); ok1 = p.reg("pred")
        py_ok = p.setp("lt.u32", iy, H)
        p.emit(f"and.pred {ok0}, {py_ok}, {p.setp('lt.u32', ix0, W)};")
        p.emit(f"and.pred {ok1}, {py_ok}, {p.setp('lt.u32', ix1, W)};")

        # DWConv 3x3: sV center is (hy = oy + 1, hx = g + 1 / g + 9)
        # Top-left tap (ky=0, kx=0) is at (oy, g) and (oy, g + 8)
        a_d = []
        for kh in range(4):
            if mode:
                acc = [p.imm32(0), p.imm32(0)]
                for ky in range(3):
                    b0 = p.add32(smem, p.add32(SV_OFF, p.add32(p.mul32(p.add32(p.mul32(p.add32(oy, ky), 18), g), SV_STRIDE),
                                                               p.add32(p.imm32(kh * 16), t4))))
                    for kx in range(3):
                        for h in range(2):
                            vp = p.reg("b32")
                            p.emit(f"ld.shared.b32 {vp}, [{b0}+{(kx + 8 * h) * SV_STRIDE}];")
                            p.emit(f"fma.rn.f16x2 {acc[h]}, {vp}, {wdw[kh][ky * 3 + kx][0]}, {acc[h]};")
                a_d.append((acc[0], acc[1]))
                continue
            acc0_lo = p.reg("f32"); p.emit(f"mov.f32 {acc0_lo}, 0f00000000;")
            acc0_hi = p.reg("f32"); p.emit(f"mov.f32 {acc0_hi}, 0f00000000;")
            acc1_lo = p.reg("f32"); p.emit(f"mov.f32 {acc1_lo}, 0f00000000;")
            acc1_hi = p.reg("f32"); p.emit(f"mov.f32 {acc1_hi}, 0f00000000;")
            c_off = p.add32(p.imm32(kh * 16), t4)
            for ky in range(3):
                row_tok = p.mul32(p.add32(oy, ky), 18)
                base0 = p.add32(smem, p.add32(SV_OFF, p.add32(p.mul32(p.add32(row_tok, g), SV_STRIDE), c_off)))
                base1 = p.add32(base0, 8 * SV_STRIDE)
                for kx in range(3):
                    tap = ky * 3 + kx
                    wf0, wf1 = wdw[kh][tap]
                    vp0 = p.reg("b32"); vp1 = p.reg("b32")
                    p.emit(f"ld.shared.b32 {vp0}, [{base0}+{kx * SV_STRIDE}];")
                    p.emit(f"ld.shared.b32 {vp1}, [{base1}+{kx * SV_STRIDE}];")
                    h0l, h0h = p.reg("b16"), p.reg("b16")
                    h1l, h1h = p.reg("b16"), p.reg("b16")
                    p.emit(f"mov.b32 {{{h0l}, {h0h}}}, {vp0};")
                    p.emit(f"mov.b32 {{{h1l}, {h1h}}}, {vp1};")
                    f0l, f0h, f1l, f1h = p.reg("f32"), p.reg("f32"), p.reg("f32"), p.reg("f32")
                    p.emit(f"cvt.f32.f16 {f0l}, {h0l};")
                    p.emit(f"cvt.f32.f16 {f0h}, {h0h};")
                    p.emit(f"cvt.f32.f16 {f1l}, {h1l};")
                    p.emit(f"cvt.f32.f16 {f1h}, {h1h};")
                    p.emit(f"fma.rn.f32 {acc0_lo}, {f0l}, {wf0}, {acc0_lo};")
                    p.emit(f"fma.rn.f32 {acc0_hi}, {f0h}, {wf1}, {acc0_hi};")
                    p.emit(f"fma.rn.f32 {acc1_lo}, {f1l}, {wf0}, {acc1_lo};")
                    p.emit(f"fma.rn.f32 {acc1_hi}, {f1h}, {wf1}, {acc1_hi};")
            # Round once to FP16 -> exact 1:1 m16n8k8 A-fragment register handoff!
            pk0 = pack_f32x2_to_f16x2_sm75(p, acc0_lo, acc0_hi)
            pk1 = pack_f32x2_to_f16x2_sm75(p, acc1_lo, acc1_hi)
            a_d.append((pk0, pk1))

        # out-proj: out[0..3] = D @ Wo^T
        if use_f16acc:
            out_acc = [p.regs("b32", 2) for _ in range(4)]
            for tile in out_acc:
                for r in tile:
                    p.emit(f"mov.b32 {r}, 0;")
        else:
            out_acc = [p.regs("f32", 4) for _ in range(4)]
            for tile in out_acc:
                for r in tile:
                    p.emit(f"mov.f32 {r}, 0f00000000;")
        for kh in range(2):
            for np_ in range(2):
                b = wo_frags[kh][np_]
                if k_step == 16:
                    a16 = (a_d[2 * kh][0], a_d[2 * kh][1], a_d[2 * kh + 1][0], a_d[2 * kh + 1][1])
                    fn16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                    fn16(p, out_acc[2 * np_],     a16, (b[0], b[1]), out_acc[2 * np_])
                    fn16(p, out_acc[2 * np_ + 1], a16, (b[2], b[3]), out_acc[2 * np_ + 1])
                else:
                    fn8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                    fn8(p, out_acc[2 * np_],     a_d[2 * kh],     b[0], out_acc[2 * np_])
                    fn8(p, out_acc[2 * np_],     a_d[2 * kh + 1], b[1], out_acc[2 * np_])
                    fn8(p, out_acc[2 * np_ + 1], a_d[2 * kh],     b[2], out_acc[2 * np_ + 1])
                    fn8(p, out_acc[2 * np_ + 1], a_d[2 * kh + 1], b[3], out_acc[2 * np_ + 1])

        # Fused f2 epilogue: acc + skip * gain in FP32, single FP16 store
        off0 = p.mad32(iy, w_bytes, p.add32(p.shl32(ix0, 6), t4))
        off1 = p.mad32(iy, w_bytes, p.add32(p.shl32(ix1, 6), t4))
        x_addr0 = p.add64(p_x, p.widen(off0))
        x_addr1 = p.add64(p_x, p.widen(off1))
        o_addr0 = p.add64(p_out, p.widen(off0))
        o_addr1 = p.add64(p_out, p.widen(off1))

        res = []
        for nt in range(4):
            rp0 = p.reg("b32"); p.emit(f"mov.b32 {rp0}, 0;")
            rp1 = p.reg("b32"); p.emit(f"mov.b32 {rp1}, 0;")
            p.emit(f"@{ok0} ld.global.cg.b32 {rp0}, [{x_addr0}+{nt * 16}];")
            p.emit(f"@{ok1} ld.global.cg.b32 {rp1}, [{x_addr1}+{nt * 16}];")
            rh0l, rh0h = p.reg("b16"), p.reg("b16")
            rh1l, rh1h = p.reg("b16"), p.reg("b16")
            p.emit(f"mov.b32 {{{rh0l}, {rh0h}}}, {rp0};")
            p.emit(f"mov.b32 {{{rh1l}, {rh1h}}}, {rp1};")
            rf0l, rf0h, rf1l, rf1h = p.reg("f32"), p.reg("f32"), p.reg("f32"), p.reg("f32")
            p.emit(f"cvt.f32.f16 {rf0l}, {rh0l};")
            p.emit(f"cvt.f32.f16 {rf0h}, {rh0h};")
            p.emit(f"cvt.f32.f16 {rf1l}, {rh1l};")
            p.emit(f"cvt.f32.f16 {rf1h}, {rh1h};")
            gf0, gf1 = gains[nt]
            if use_f16acc:
                of0l, of0h = unpack_f16x2_to_f32(p, out_acc[nt][0])
                of1l, of1h = unpack_f16x2_to_f32(p, out_acc[nt][1])
            else:
                of0l, of0h, of1l, of1h = out_acc[nt][0], out_acc[nt][1], out_acc[nt][2], out_acc[nt][3]
            v0l, v0h, v1l, v1h = p.reg("f32"), p.reg("f32"), p.reg("f32"), p.reg("f32")
            p.emit(f"fma.rn.f32 {v0l}, {rf0l}, {gf0}, {of0l};")
            p.emit(f"fma.rn.f32 {v0h}, {rf0h}, {gf1}, {of0h};")
            p.emit(f"fma.rn.f32 {v1l}, {rf1l}, {gf0}, {of1l};")
            p.emit(f"fma.rn.f32 {v1h}, {rf1h}, {gf1}, {of1h};")
            pk0 = pack_f32x2_to_f16x2_sm75(p, v0l, v0h)
            pk1 = pack_f32x2_to_f16x2_sm75(p, v1l, v1h)
            res.append((pk0, pk1))
            if mode == "head":
                continue
            p.emit(f"@{ok0} st.global.b32 [{o_addr0}+{nt * 16}], {pk0};")
            p.emit(f"@{ok1} st.global.b32 [{o_addr1}+{nt * 16}], {pk1};")

        if mode == "head":
            hd = [p.imm32(0), p.imm32(0)]
            for q in range(0, 4, 2):
                if k_step == 16:
                    mma_f16_k16_f16(p, hd, (res[q][0], res[q][1], res[q + 1][0], res[q + 1][1]), (head_b[q], head_b[q + 1]), hd)
                else:
                    mma_f16_f16(p, hd, res[q], head_b[q], hd)
                    mma_f16_f16(p, hd, res[q + 1], head_b[q + 1], hd)
            for ix, ok, h in ((ix0, ok0, hd[0]), (ix1, ok1, hd[1])):
                pv = p.reg("pred")
                p.emit(f"and.pred {pv}, {ok}, {p.setp('lt.u32', t, 2)};")
                a = p.add64(p.add64(p_out, p.mad_wide(p.mad32(iy, W, ix), 8, 0)), p.widen(t4))
                p.emit(f"@{pv} st.global.b32 [{a}], {h};")
        elif mode == "avg":
            sums = []
            for pk in res:
                for w in pk:
                    o, a = p.reg("b32"), p.reg("b32")
                    p.emit(f"shfl.sync.bfly.b32 {o}, {w}, 4, 0x1f, 0xffffffff;")   # lane row g^1 = x neighbour
                    p.emit(f"add.rn.f16x2 {a}, {w}, {o};")
                    sums.append(a)
            if rm == 0:
                upper = sums
            else:
                quarter = p.reg("b32")
                p.emit(f"mov.b32 {quarter}, {0x34003400};")
                for h, (ix, ok) in enumerate(((ix0, ok0), (ix1, ok1))):
                    pv = p.reg("pred")
                    p.emit(f"and.pred {pv}, {ok}, {p.setp('eq.u32', p.and32(g, 1), 0)};")
                    a = p.add64(p.add64(p_aux, p.mad_wide(p.mad32(p.shr32(iy, 1), p.shr32(W, 1), p.shr32(ix, 1)), 64, 0)), p.widen(t4))
                    for nt in range(4):
                        s = p.reg("b32")
                        p.emit(f"add.rn.f16x2 {s}, {upper[2 * nt + h]}, {sums[2 * nt + h]};")
                        p.emit(f"mul.rn.f16x2 {s}, {s}, {quarter};")
                        p.emit(f"@{pv} st.global.b32 [{a}+{nt * 16}], {s};")

    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--k-step", type=int, default=8)
    ap.add_argument("--accum", choices=["f32", "f16"], default="f32")
    ap.add_argument("--mode", choices=["std", "avg", "head"], default=None)
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    name, ptx = make_dwconv_blk_c32_f16(cfg, k_step=args.k_step, accum=args.accum, mode=args.mode)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(ptx)
    print(name)


if __name__ == "__main__":
    main()
