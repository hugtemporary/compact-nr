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
# Adapted in structure from reference/open-dlss/scripts/ptx/mlp_e4m3.py
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for FP16 sm_75 baseline:
#   - mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (FP32 accum only)
#   - non-transposed ldmatrix.sync.aligned.m8n8.x4.shared.b16 (weights are [G, N, K])
#   - 64-byte row XOR swizzle: chunk ^= (row >> 1) & 3 (0 bank conflicts)
#   - register-staged software double buffering (NO cp.async)
#   - scalar cvt.rn.f16.f32 + mov.b32 pack, min/max.f32 (NO sm_80 f16x2 ops)

"""Step G item 2a: sm_75 FP16 Expert MLP PTX generators."""

import argparse
from ptxgen import KernelConfig, Ptx


def mma_f16_f32(p, d, a, b, c):
    """mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (sm_75+, FP32 accumulate only)."""
    p.emit(
        f"mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
        f"{{{a[0]}, {a[1]}}}, {{{b}}}, "
        f"{{{c[0]}, {c[1]}, {c[2]}, {c[3]}}};"
    )


def mma_f16_f16(p, d, a, b, c):
    """mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 (sm_75+, FP16 accumulate)."""
    p.emit(
        f"mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        f"{{{d[0]}, {d[1]}}}, "
        f"{{{a[0]}, {a[1]}}}, {{{b}}}, "
        f"{{{c[0]}, {c[1]}}};"
    )


def mma_f16_k16_f16(p, d, a, b, c):
    """mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 (sm_80+, FP16 accumulate)."""
    p.emit(
        f"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        f"{{{d[0]}, {d[1]}}}, "
        f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
        f"{{{b[0]}, {b[1]}}}, "
        f"{{{c[0]}, {c[1]}}};"
    )


def unpack_f16x2_to_f32(p, pk):
    h0, h1 = p.reg("b16"), p.reg("b16")
    p.emit(f"mov.b32 {{{h0}, {h1}}}, {pk};")
    f0, f1 = p.reg("f32"), p.reg("f32")
    p.emit(f"cvt.f32.f16 {f0}, {h0};")
    p.emit(f"cvt.f32.f16 {f1}, {h1};")
    return f0, f1


def ldm4(p, addr):
    r = p.regs("b32", 4)
    p.emit(f"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}];")
    return r


def swizzle_chunk(p, row, chunk, mode="row1_m3"):
    """64-byte FP16 row (4 x 16B chunks).
    row1_m3: chunk ^= (row >> 1) & 3  -> bank-conflict-free for ldmatrix.m8n8.x4.
    row2_m1: chunk ^= (row >> 2) & 1  -> legacy 2-way conflict (microbench A/B only).
    """
    if mode == "row1_m3":
        return p.xor32(chunk, p.and32(p.shr32(row, 1), 3))
    return p.xor32(chunk, p.and32(p.shr32(row, 2), 1))


def poly_act_f32(p, x):
    """Exact FFN polynomial activation in FP32 (sm_20+/sm_75 legal, no f16x2 min/max)."""
    t = p.reg("f32")
    p.emit(f"min.f32 {t}, {x}, 0f40800000;")      # 4.0
    p.emit(f"max.f32 {t}, {t}, 0fC0800000;")      # -4.0
    ab = p.reg("f32")
    p.emit(f"abs.f32 {ab}, {t};")
    inner = p.reg("f32")
    p.emit(f"fma.rn.f32 {inner}, {ab}, 0fBD650000, 0f3EE50000;")  # -0.055908203125, 0.447265625
    poly = p.reg("f32")
    p.emit(f"fma.rn.f32 {poly}, {t}, {inner}, 0f3F650000;")       # 0.89453125
    out = p.reg("f32")
    p.emit(f"mul.rn.f32 {out}, {x}, {poly};")
    return out


def pack_f32x2_to_f16x2_sm75(p, f0, f1):
    """Scalar cvt.rn.f16.f32 + mov.b32 pack (sm_75 safe; NO cvt.rn.f16x2.f32)."""
    h0 = p.reg("b16")
    h1 = p.reg("b16")
    p.emit(f"cvt.rn.f16.f32 {h0}, {f0};")
    p.emit(f"cvt.rn.f16.f32 {h1}, {f1};")
    pk = p.reg("b32")
    p.emit(f"mov.b32 {pk}, {{{h0}, {h1}}};")
    return pk


def emit_global_load_v4(p, valid_pred, addr):
    r = p.regs("b32", 4)
    for x in r:
        p.emit(f"mov.b32 {x}, 0;")
    p.emit(f"@{valid_pred} ld.global.cg.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}];")
    return r


def emit_global_load_nc_v4(p, addr):
    r = p.regs("b32", 4)
    p.emit(f"ld.global.nc.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}];")
    return r


def store_stage_v4(p, saddr, r):
    p.emit(f"st.shared.v4.b32 [{saddr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")


def make_grouped_mid_f16(cfg: KernelConfig, swizzle_mode="row1_m3", name_override=None, max_regs=64):
    """L1-L3 grouped GEMM: Out[m, g, 0:32] = In[m, g, 0:128] @ W[g, 0:32, 0:128]^T.

    Tile: BM=64, BN=32, BK=32 (64B FP16 rows, 4 k32 steps).
    Threads: 128 (4 warps x 16 rows).
    B layout: row-major [G, N=32, K=128] -> non-transposed ldmatrix.m8n8.x4.
    SMEM: 2 x (64*64 + 32*64) = 12,288 B (double-buffered, reg-staged, NO cp.async).
    Grid: (ceil(M / 64), G, 1)  -- M on ctaid.x to avoid 65535 Y-limit.
    """
    assert cfg.target in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_120")
    K, N = 128, 32
    BM, BN, BK = 64, 32, 32
    A_STAGE_BYTES = BM * BK * 2     # 4096 B
    B_STAGE_BYTES = BN * BK * 2     # 2048 B
    STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES  # 6144 B
    SHARED_BYTES = 2 * STAGE_BYTES  # 12288 B
    THREADS = 128
    STEPS = K // BK                 # 4

    name = name_override or "grouped_mid_f16_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    params = [("u64", "pIn"), ("u64", "pW"), ("u64", "pOut"), ("u32", "rows"), ("u32", "groups")]
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

    p_in = p.load_param_u64("pIn")
    p_w = p.load_param_u64("pW")
    p_out = p.load_param_u64("pOut")
    rows = p.load_param_u32("rows")
    groups = p.load_param_u32("groups")

    tid = p.special("tid.x")
    rg = p.special("ctaid.x")
    grp = p.special("ctaid.y")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    block_row = p.shl32(rg, 6)
    smem = p.shared_addr(p.imm32(0))

    # A copy mapping: 64*4 = 256 chunks of 16B -> 2 chunks/thread (128 thr)
    a_copies = []
    in_row_stride = p.mul32(groups, K * 2)  # bytes per [G, 128] row
    grp_in_off = p.mul32(grp, K * 2)
    for i in range(2):
        cid = p.add32(tid, i * THREADS)
        row = p.shr32(cid, 2)        # 0..63
        chk = p.and32(cid, 3)        # 0..3
        pchk = swizzle_chunk(p, row, chk, swizzle_mode)
        dst_off = p.add32(p.shl32(row, 6), p.shl32(pchk, 4))
        gm = p.add32(block_row, row)
        pv = p.setp("lt.u32", gm, rows)
        g_off = p.add32(p.mad32(gm, in_row_stride, grp_in_off), p.shl32(chk, 4))
        src = p.add64(p_in, p.widen(g_off))
        a_copies.append((dst_off, src, pv))

    # W copy mapping: 32*4 = 128 chunks of 16B -> 1 chunk/thread
    w_grp_base = p.mad_wide(grp, N * K * 2, p_w)
    w_row = p.shr32(tid, 2)          # 0..31
    w_chk = p.and32(tid, 3)          # 0..3
    w_pchk = swizzle_chunk(p, w_row, w_chk, swizzle_mode)
    w_dst_off = p.add32(A_STAGE_BYTES, p.add32(p.shl32(w_row, 6), p.shl32(w_pchk, 4)))
    w_src = p.add64(w_grp_base, p.widen(p.add32(p.mul32(w_row, K * 2), p.shl32(w_chk, 4))))

    # ldmatrix lane addresses (64B rows, non-transposed)
    l8 = p.and32(lane, 7)
    # A (16x16 per load): m0=(r 0..7, c=0), m1=(r 8..15, c=0), m2=(r 0..7, c=1), m3=(r 8..15, c=1)
    a_r_l = p.add32(l8, p.shl32(p.and32(p.shr32(lane, 3), 1), 3))
    a_c_l = p.shr32(lane, 4)  # 0 or 1
    a_r_abs = p.add32(p.shl32(warp, 4), a_r_l)
    a_ld_off = [
        p.add32(p.shl32(a_r_abs, 6), p.shl32(swizzle_chunk(p, a_r_abs, p.add32(a_c_l, 2 * kh), swizzle_mode), 4))
        for kh in range(2)
    ]
    # B (16x16 per load): m0=(n 0..7, c=0), m1=(n 0..7, c=1), m2=(n 8..15, c=0), m3=(n 8..15, c=1)
    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(p.shr32(lane, 3), 1)  # 0 or 1
    b_ld_off = {}
    for np_ in range(2):
        bn = p.add32(b_n_l, np_ * 16)
        for kh in range(2):
            bc = p.add32(b_c_l, 2 * kh)
            b_ld_off[(np_, kh)] = p.add32(
                A_STAGE_BYTES,
                p.add32(p.shl32(bn, 6), p.shl32(swizzle_chunk(p, bn, bc, swizzle_mode), 4)),
            )

    # 4 n8 tiles x 4 FP32 regs = 16 accumulator regs per thread
    acc = [p.regs("f32", 4) for _ in range(4)]
    for tile in acc:
        for r in tile:
            p.emit(f"mov.f32 {r}, 0f00000000;")

    def load_gmem_regs(step_idx):
        k_byte = step_idx * (BK * 2)
        ar = [emit_global_load_v4(p, pv, p.add64(src, p.widen(p.imm32(k_byte)))) for _, src, pv in a_copies]
        wr = emit_global_load_nc_v4(p, p.add64(w_src, p.widen(p.imm32(k_byte))))
        return ar, wr

    def store_smem_regs(stage_idx, ar, wr):
        sbase = p.add32(smem, p.imm32(stage_idx * STAGE_BYTES))
        for i, (dst_off, _, _) in enumerate(a_copies):
            store_stage_v4(p, p.add32(sbase, dst_off), ar[i])
        store_stage_v4(p, p.add32(sbase, w_dst_off), wr)

    # Prologue: load stage 0 into SMEM
    ar0, wr0 = load_gmem_regs(0)
    store_smem_regs(0, ar0, wr0)
    p.emit("bar.sync 0;")

    # Register-staged double-buffered K loop (NO cp.async)
    for step in range(STEPS):
        cur_s = step & 1
        nxt_s = cur_s ^ 1
        if step + 1 < STEPS:
            ar_nxt, wr_nxt = load_gmem_regs(step + 1)

        sbase = p.add32(smem, p.imm32(cur_s * STAGE_BYTES))
        for kh in range(2):
            a = ldm4(p, p.add32(sbase, a_ld_off[kh]))
            for np_ in range(2):
                b = ldm4(p, p.add32(sbase, b_ld_off[(np_, kh)]))
                mma_f16_f32(p, acc[2 * np_], (a[0], a[1]), b[0], acc[2 * np_])
                mma_f16_f32(p, acc[2 * np_], (a[2], a[3]), b[1], acc[2 * np_])
                mma_f16_f32(p, acc[2 * np_ + 1], (a[0], a[1]), b[2], acc[2 * np_ + 1])
                mma_f16_f32(p, acc[2 * np_ + 1], (a[2], a[3]), b[3], acc[2 * np_ + 1])

        if step + 1 < STEPS:
            store_smem_regs(nxt_s, ar_nxt, wr_nxt)
            p.emit("bar.sync 0;")

    # Direct FP16 store from m16n8 C fragments: row g/g+8, cols 8*nt + 2*t .. +1
    g = p.shr32(lane, 2)
    t = p.and32(lane, 3)
    out_row_stride = p.mul32(groups, N * 2)
    grp_out_off = p.mul32(grp, N * 2)
    row0 = p.add32(p.add32(block_row, p.shl32(warp, 4)), g)
    row1 = p.add32(row0, 8)
    ok0 = p.setp("lt.u32", row0, rows)
    ok1 = p.setp("lt.u32", row1, rows)
    base0 = p.add64(p_out, p.widen(p.mad32(row0, out_row_stride, p.add32(grp_out_off, p.shl32(t, 2)))))
    base1 = p.add64(p_out, p.widen(p.mad32(row1, out_row_stride, p.add32(grp_out_off, p.shl32(t, 2)))))
    for nt in range(4):
        pk0 = pack_f32x2_to_f16x2_sm75(p, acc[nt][0], acc[nt][1])
        pk1 = pack_f32x2_to_f16x2_sm75(p, acc[nt][2], acc[nt][3])
        p.emit(f"@{ok0} st.global.b32 [{base0}+{nt * 16}], {pk0};")
        p.emit(f"@{ok1} st.global.b32 [{base1}+{nt * 16}], {pk1};")
    p.emit("ret;")
    return name, p.finish()


def make_mlp_split_l4_f16(cfg: KernelConfig, swizzle_mode="row1_m3", max_regs=None):
    """L4 fused 2-layer expert MLP:
    Out[m, g, 0:64] = round_f16(poly_act(In[m, g, 0:64] @ W1[g, 0:256, 0:64]^T)) @ W2[g, 0:64, 0:256]^T.

    Hidden 256 streamed in 4 x 64 chunks so Out[16x64] (32 f32 regs) + H[16x64] (32 f32 regs)
    both fit comfortably under .maxnreg 128 with zero spills on sm_75 and sm_120.
    Activated hidden H is explicitly rounded to FP16 via scalar cvt.rn.f16.f32 before storing
    to sH (matching GLSL intermediate rounding bit-for-bit).
    All SMEM tiles use 64-byte FP16 rows (32 cols) with XOR swizzle chunk ^= (row >> 1) & 3.
    SMEM: sA (8 KB, 2 k32 halves) + sH (8 KB, 2 k32 halves) + sW (8 KB, 2-stage 64x32 ring) = 24 KB.
    Grid: (ceil(M / 64), G, 1)  -- at L4 (M=2160, G=8): 34 x 8 = 272 CTAs.
    """
    K_IN, H_DIM, N_OUT = 64, 256, 64
    BM, BK = 64, 32
    THREADS = 128
    # Layout:
    #   sA: [2][64][32] f16 = 8192 B (k=0..31 at 0, k=32..63 at 4096)
    #   sH: [2][64][32] f16 = 8192 B (hc_k=0..31 at 8192, hc_k=32..63 at 12288)
    #   sW: [2][64][32] f16 = 8192 B (double-buffered weight ring reused for W1 and W2)
    SA_OFF = 0
    HALF_BYTES = BM * BK * 2        # 4096 B
    SH_OFF = 2 * HALF_BYTES         # 8192 B
    SW_OFF = SH_OFF + 2 * HALF_BYTES  # 16384 B
    SHARED_BYTES = SW_OFF + 2 * HALF_BYTES  # 24576 B

    name = "mlp_split_l4_f16_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    params = [("u64", "pIn"), ("u64", "pW1"), ("u64", "pW2"), ("u64", "pOut"), ("u32", "rows"), ("u32", "groups")]
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

    p_in = p.load_param_u64("pIn")
    p_w1 = p.load_param_u64("pW1")
    p_w2 = p.load_param_u64("pW2")
    p_out = p.load_param_u64("pOut")
    rows = p.load_param_u32("rows")
    groups = p.load_param_u32("groups")

    tid = p.special("tid.x")
    rg = p.special("ctaid.x")
    grp = p.special("ctaid.y")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    block_row = p.shl32(rg, 6)
    smem = p.shared_addr(p.imm32(0))

    in_row_stride = p.mul32(groups, K_IN * 2)
    grp_in_off = p.mul32(grp, K_IN * 2)

    # Load entire sA[2][64][32] once (4 chunks/thr)
    for half in range(2):
        for i in range(2):
            cid = p.add32(tid, i * THREADS)
            row = p.shr32(cid, 2)
            chk = p.and32(cid, 3)
            pchk = swizzle_chunk(p, row, chk, swizzle_mode)
            gm = p.add32(block_row, row)
            pv = p.setp("lt.u32", gm, rows)
            g_off = p.add32(p.mad32(gm, in_row_stride, grp_in_off), p.add32(p.shl32(chk, 4), p.imm32(half * 64)))
            vr = emit_global_load_v4(p, pv, p.add64(p_in, p.widen(g_off)))
            dst = p.add32(smem, p.add32(p.imm32(SA_OFF + half * HALF_BYTES), p.add32(p.shl32(row, 6), p.shl32(pchk, 4))))
            store_stage_v4(p, dst, vr)

    # Weight copy indexing: 64*4 = 256 chunks of 16B -> 2 chunks/thr
    w_row_info = []
    for i in range(2):
        cid = p.add32(tid, i * THREADS)
        r = p.shr32(cid, 2)          # 0..63
        chk = p.and32(cid, 3)        # 0..3
        pchk = swizzle_chunk(p, r, chk, swizzle_mode)
        dst_off = p.add32(p.shl32(r, 6), p.shl32(pchk, 4))
        w_row_info.append((r, chk, dst_off))

    w1_grp = p.mad_wide(grp, H_DIM * K_IN * 2, p_w1)
    w2_grp = p.mad_wide(grp, N_OUT * H_DIM * 2, p_w2)

    def load_w_tile(w_base64, n0, k0_bytes, w_stride_bytes):
        regs = []
        for r, chk, _ in w_row_info:
            off = p.add32(p.mul32(p.add32(r, n0), w_stride_bytes), p.add32(p.shl32(chk, 4), k0_bytes))
            regs.append(emit_global_load_nc_v4(p, p.add64(w_base64, p.widen(off))))
        return regs

    def store_w_tile(slot, regs):
        base = p.add32(smem, p.imm32(SW_OFF + slot * HALF_BYTES))
        for i, (_, _, dst_off) in enumerate(w_row_info):
            store_stage_v4(p, p.add32(base, dst_off), regs[i])

    # ldmatrix lane addressing for 64B rows
    l8 = p.and32(lane, 7)
    a_r_l = p.add32(l8, p.shl32(p.and32(p.shr32(lane, 3), 1), 3))
    a_c_l = p.shr32(lane, 4)
    a_r_abs = p.add32(p.shl32(warp, 4), a_r_l)
    a_ld_off = [
        p.add32(p.shl32(a_r_abs, 6), p.shl32(swizzle_chunk(p, a_r_abs, p.add32(a_c_l, 2 * kh), swizzle_mode), 4))
        for kh in range(2)
    ]
    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(p.shr32(lane, 3), 1)
    # Recompute B ldmatrix offsets on demand inside each loop to keep register pressure low (0 spills on sm_75 & sm_120)
    def get_b_ld_off(np_, kh):
        bn = p.add32(b_n_l, np_ * 16)
        bc = p.add32(b_c_l, 2 * kh)
        return p.add32(p.shl32(bn, 6), p.shl32(swizzle_chunk(p, bn, bc, swizzle_mode), 4))

    g = p.shr32(lane, 2)
    t = p.and32(lane, 3)
    sh_r0 = p.add32(p.shl32(warp, 4), g)
    sh_r1 = p.add32(sh_r0, 8)
    def get_sh_store_off(nt, r_half):
        half = nt >> 2
        chk = nt & 3
        sr = sh_r0 if r_half == 0 else sh_r1
        pchk = swizzle_chunk(p, sr, p.imm32(chk), swizzle_mode)
        base_half = SH_OFF + half * HALF_BYTES
        return p.add32(smem, p.add32(p.imm32(base_half), p.add32(p.shl32(sr, 6), p.add32(p.shl32(pchk, 4), p.shl32(t, 2)))))

    # Out accumulator: 8 n8 tiles x 4 f32 = 32 regs/thr
    out_acc = [p.regs("f32", 4) for _ in range(8)]
    for tile in out_acc:
        for r in tile:
            p.emit(f"mov.f32 {r}, 0f00000000;")

    # Hidden chunk accumulator: 8 n8 tiles x 4 f32 = 32 regs/thr (reused every hc)
    h_acc = [p.regs("f32", 4) for _ in range(8)]

    # Preload first W1 tile into slot 0 alongside sA
    w1_0 = load_w_tile(w1_grp, 0, 0, K_IN * 2)
    store_w_tile(0, w1_0)
    p.emit("bar.sync 0;")

    # Stream hidden dimension 256 in 4 x 64 chunks (in exact K order 0..255!)
    for hc in range(4):
        for tile in h_acc:
            for r in tile:
                p.emit(f"mov.f32 {r}, 0f00000000;")

        # Phase 1: H[16x64] = A[16x64] @ W1[hc*64 : (hc+1)*64, 0:64]^T
        for half in range(2):
            cur_slot = half
            if half == 0:
                w1_nxt = load_w_tile(w1_grp, hc * 64, 64, K_IN * 2)
            a_base = p.add32(smem, p.imm32(SA_OFF + half * HALF_BYTES))
            w_base = p.add32(smem, p.imm32(SW_OFF + cur_slot * HALF_BYTES))
            for kh in range(2):
                a = ldm4(p, p.add32(a_base, a_ld_off[kh]))
                for np_ in range(4):
                    b = ldm4(p, p.add32(w_base, get_b_ld_off(np_, kh)))
                    mma_f16_f32(p, h_acc[2 * np_], (a[0], a[1]), b[0], h_acc[2 * np_])
                    mma_f16_f32(p, h_acc[2 * np_], (a[2], a[3]), b[1], h_acc[2 * np_])
                    mma_f16_f32(p, h_acc[2 * np_ + 1], (a[0], a[1]), b[2], h_acc[2 * np_ + 1])
                    mma_f16_f32(p, h_acc[2 * np_ + 1], (a[2], a[3]), b[3], h_acc[2 * np_ + 1])
            if half == 0:
                store_w_tile(1, w1_nxt)
                p.emit("bar.sync 0;")

        # Start loading W2[0:64, hc*64 : hc*64+32] into slot 0 while doing poly_act + FP16 store to sH!
        # Wait: ensure all warps finished reading slot 0 before overwriting? Half 0 read slot 0, then bar.sync 0 ran!
        # So slot 0 is SAFE to overwrite right now!
        w2_0 = load_w_tile(w2_grp, 0, hc * 128, H_DIM * 2)

        # Apply poly_act in FP32 and EXPLICITLY round to FP16 before storing to sH!
        for nt in range(8):
            a0 = poly_act_f32(p, h_acc[nt][0])
            a1 = poly_act_f32(p, h_acc[nt][1])
            a2 = poly_act_f32(p, h_acc[nt][2])
            a3 = poly_act_f32(p, h_acc[nt][3])
            pk0 = pack_f32x2_to_f16x2_sm75(p, a0, a1)
            pk1 = pack_f32x2_to_f16x2_sm75(p, a2, a3)
            p.emit(f"st.shared.b32 [{get_sh_store_off(nt, 0)}], {pk0};")
            p.emit(f"st.shared.b32 [{get_sh_store_off(nt, 1)}], {pk1};")

        store_w_tile(0, w2_0)
        p.emit("bar.sync 0;")

        # Phase 2: Out[16x64] += H[16x64] @ W2[0:64, hc*64 : (hc+1)*64]^T
        for half in range(2):
            cur_slot = half
            if half == 0:
                w2_nxt = load_w_tile(w2_grp, 0, hc * 128 + 64, H_DIM * 2)
            h_base = p.add32(smem, p.imm32(SH_OFF + half * HALF_BYTES))
            w_base = p.add32(smem, p.imm32(SW_OFF + cur_slot * HALF_BYTES))
            for kh in range(2):
                a = ldm4(p, p.add32(h_base, a_ld_off[kh]))
                for np_ in range(4):
                    b = ldm4(p, p.add32(w_base, get_b_ld_off(np_, kh)))
                    mma_f16_f32(p, out_acc[2 * np_], (a[0], a[1]), b[0], out_acc[2 * np_])
                    mma_f16_f32(p, out_acc[2 * np_], (a[2], a[3]), b[1], out_acc[2 * np_])
                    mma_f16_f32(p, out_acc[2 * np_ + 1], (a[0], a[1]), b[2], out_acc[2 * np_ + 1])
                    mma_f16_f32(p, out_acc[2 * np_ + 1], (a[2], a[3]), b[3], out_acc[2 * np_ + 1])
            if half == 0:
                store_w_tile(1, w2_nxt)
                p.emit("bar.sync 0;")

        # Prefetch next hc's W1 tile 0 into slot 0 (safe after bar.sync 0 above!)
        if hc + 1 < 4:
            w1_next_hc = load_w_tile(w1_grp, (hc + 1) * 64, 0, K_IN * 2)
            store_w_tile(0, w1_next_hc)
            p.emit("bar.sync 0;")

    # Single FP16 store: Out[m, g, 0:64]
    out_row_stride = p.mul32(groups, N_OUT * 2)
    grp_out_off = p.mul32(grp, N_OUT * 2)
    row0 = p.add32(p.add32(block_row, p.shl32(warp, 4)), g)
    row1 = p.add32(row0, 8)
    ok0 = p.setp("lt.u32", row0, rows)
    ok1 = p.setp("lt.u32", row1, rows)
    base0 = p.add64(p_out, p.widen(p.mad32(row0, out_row_stride, p.add32(grp_out_off, p.shl32(t, 2)))))
    base1 = p.add64(p_out, p.widen(p.mad32(row1, out_row_stride, p.add32(grp_out_off, p.shl32(t, 2)))))
    for nt in range(8):
        pk0 = pack_f32x2_to_f16x2_sm75(p, out_acc[nt][0], out_acc[nt][1])
        pk1 = pack_f32x2_to_f16x2_sm75(p, out_acc[nt][2], out_acc[nt][3])
        p.emit(f"@{ok0} st.global.b32 [{base0}+{nt * 16}], {pk0};")
        p.emit(f"@{ok1} st.global.b32 [{base1}+{nt * 16}], {pk1};")
    p.emit("ret;")
    return name, p.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=["grouped_mid", "grouped_mid_swz_old", "mlp_split_l4"], required=True)
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--version", default=None)
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target, version=args.version)
    if args.variant == "grouped_mid":
        kname, text = make_grouped_mid_f16(cfg, swizzle_mode="row1_m3")
    elif args.variant == "grouped_mid_swz_old":
        kname, text = make_grouped_mid_f16(cfg, swizzle_mode="row2_m1", name_override="grouped_mid_f16_swz_old_ptx")
    else:
        kname, text = make_mlp_split_l4_f16(cfg, swizzle_mode="row1_m3")
    with open(args.out, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)
    print(kname)
