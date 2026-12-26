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
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for FP16 sm_75 baseline:
#   - 64x128x32 tile (256 threads, 8 warps arranged 2x4 over M x N)
#   - Double-buffered SMEM (2 x 12 KB = 24 KB), register-staged (NO cp.async)
#   - 64-byte row XOR swizzle: chunk ^= (row >> 1) & 3 (0 bank conflicts)
#   - Parameterized by k_step (Step 1 asserts k_step == 8; emits NO k16 code)
#   - Exact GLSL gemm_f16_coop.comp epilogue rounding (f0/f1/f2: single FP16 round at store)
#   - Optional deterministic Split-K partial pass (unrounded FP32, no atomics) + reduce kernel

"""Step G item 2d Step 1: sm_75 FP16 64x128x32 PTX GEMM (+ deterministic Split-K)."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import (
    emit_global_load_v4,
    ldm4,
    mma_f16_f16,
    mma_f16_f32,
    mma_f16_k16_f16,
    pack_f32x2_to_f16x2_sm75,
    poly_act_f32,
    store_stage_v4,
    swizzle_chunk,
    unpack_f16x2_to_f32,
)


def mma_f16_k16_f32(p, d, a, b, c):
    """mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 (sm_80+, FP32 accumulate only)."""
    p.emit(
        f"mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        f"{{{d[0]}, {d[1]}, {d[2]}, {d[3]}}}, "
        f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, "
        f"{{{b[0]}, {b[1]}}}, "
        f"{{{c[0]}, {c[1]}, {c[2]}, {c[3]}}};"
    )


def make_gemm_f16(cfg: KernelConfig, bm: int = 64, bn: int = 128, bk: int = 32,
                  k_step: int = 8, split_k: bool = False, accum: str = "f32", max_regs=None):
    """Generic FP16 GEMM: Out[M, N] = A[M, K] @ B[N, K]^T (+ optional f1 poly_act / f2 res*gain).

    Tile: bm=64, bn=128, bk=32, 256 threads (8 warps, 2x4 over MxN).
    Grid: (ceil(M/64), ceil(N/128), split_k ? numSplits : 1).
    Requires K % 32 == 0 and N % 2 == 0; handles arbitrary M and N via predication.
    """
    assert cfg.target in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_120")
    assert (bm, bn, bk) == (64, 128, 32)
    assert k_step in (8, 16), f"Unsupported k_step={k_step} (expected 8 or 16)"
    assert accum in ("f32", "f16"), f"Unsupported accum={accum}"
    if k_step == 16:
        assert cfg.target != "sm_75", "k_step=16 requires sm_80 or newer"
    use_f16acc = (accum == "f16")

    A_STAGE_BYTES = bm * bk * 2               # 4096 B
    B_STAGE_BYTES = bn * bk * 2               # 8192 B
    STAGE_BYTES = A_STAGE_BYTES + B_STAGE_BYTES  # 12288 B
    SHARED_BYTES = 2 * STAGE_BYTES            # 24576 B
    THREADS = 256

    if use_f16acc:
        ktag = f"_k{k_step}"
        atag = "_f16acc"
    else:
        ktag = "_k16" if k_step == 16 else ""
        atag = ""
    name = (
        f"gemm_f16_{bm}x{bn}x{bk}{ktag}_sk{atag}_ptx"
        if split_k
        else f"gemm_f16_{bm}x{bn}x{bk}{ktag}{atag}_ptx"
    )
    ptx_ver = "8.0" if (k_step == 16 and cfg.version == "7.5") else cfg.version
    p = Ptx(target=cfg.target, version=ptx_ver)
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
        ]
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

    tid = p.special("tid.x")
    cm = p.special("ctaid.x")
    cn = p.special("ctaid.y")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    warp_m = p.shr32(warp, 2)  # 0..1
    warp_n = p.and32(warp, 3)  # 0..3
    block_m = p.shl32(cm, 6)   # cm * 64
    block_n = p.shl32(cn, 7)   # cn * 128
    smem = p.shared_addr(p.imm32(0))

    k_bytes = p.shl32(K, 1)    # K * 2 bytes per row
    if split_k:
        cs = p.special("ctaid.z")
        k_start = p.mul32(cs, k_per_split)
        k_end = p.add32(k_start, k_per_split)
        p_gt = p.setp("gt.u32", k_end, K)
        k_end = p.selp32(p_gt, K, k_end)
    else:
        k_start = p.imm32(0)
        k_end = K

    # Guard empty split (should never happen for valid splits)
    done_early = p.label("DONE_EARLY")
    p_has_k = p.setp("lt.u32", k_start, k_end)
    p.emit(f"@!{p_has_k} bra {done_early};")

    # A copy mapping: 64*4 = 256 chunks -> 1 chunk/thread
    a_row = p.shr32(tid, 2)     # 0..63
    a_chk = p.and32(tid, 3)     # 0..3
    a_pchk = swizzle_chunk(p, a_row, a_chk, "row1_m3")
    a_dst_off = p.add32(p.shl32(a_row, 6), p.shl32(a_pchk, 4))
    a_gm = p.add32(block_m, a_row)
    a_pred = p.setp("lt.u32", a_gm, M)
    a_base_off = p.add32(p.mad32(a_gm, k_bytes, p.shl32(k_start, 1)), p.shl32(a_chk, 4))
    a_src = p.add64(p_a, p.widen(a_base_off))

    # B copy mapping: 128*4 = 512 chunks -> 2 chunks/thread
    b_copies = []
    for i in range(2):
        cid = p.add32(tid, i * THREADS)
        br = p.shr32(cid, 2)    # 0..127
        bc = p.and32(cid, 3)    # 0..3
        bpc = swizzle_chunk(p, br, bc, "row1_m3")
        b_dst_off = p.add32(A_STAGE_BYTES, p.add32(p.shl32(br, 6), p.shl32(bpc, 4)))
        b_gn = p.add32(block_n, br)
        b_pred = p.setp("lt.u32", b_gn, N)
        b_base_off = p.add32(p.mad32(b_gn, k_bytes, p.shl32(k_start, 1)), p.shl32(bc, 4))
        b_src = p.add64(p_b, p.widen(b_base_off))
        b_copies.append((b_dst_off, b_src, b_pred))

    # ldmatrix lane addresses (64B swizzled rows, non-transposed)
    l8 = p.and32(lane, 7)
    lm = p.shr32(lane, 3)
    a_r_l = p.add32(l8, p.shl32(p.and32(lm, 1), 3))
    a_c_l = p.shr32(lane, 4)  # 0 or 1
    a_ld_off = {}
    for mt in range(2):
        ar = p.add32(p.add32(p.shl32(warp_m, 5), mt * 16), a_r_l)
        for kh in range(2):
            ac = p.add32(a_c_l, 2 * kh)
            a_ld_off[(mt, kh)] = p.add32(p.shl32(ar, 6), p.shl32(swizzle_chunk(p, ar, ac, "row1_m3"), 4))

    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(lm, 1)
    b_ld_off = {}
    for np_ in range(2):
        bn_r = p.add32(p.add32(p.shl32(warp_n, 5), np_ * 16), b_n_l)
        for kh in range(2):
            bc = p.add32(b_c_l, 2 * kh)
            b_ld_off[(np_, kh)] = p.add32(
                A_STAGE_BYTES,
                p.add32(p.shl32(bn_r, 6), p.shl32(swizzle_chunk(p, bn_r, bc, "row1_m3"), 4)),
            )

    # Accumulators: 2 (mt) x 4 (nt) = 8 m16n8 tiles (32 f32 regs OR 16 b32 f16x2 regs)
    if use_f16acc:
        acc = [[p.regs("b32", 2) for _ in range(4)] for _ in range(2)]
        for mt in range(2):
            for nt in range(4):
                for r in acc[mt][nt]:
                    p.emit(f"mov.b32 {r}, 0;")
    else:
        acc = [[p.regs("f32", 4) for _ in range(4)] for _ in range(2)]
        for mt in range(2):
            for nt in range(4):
                for r in acc[mt][nt]:
                    p.emit(f"mov.f32 {r}, 0f00000000;")

    # Total steps = (k_end - k_start) / 32
    steps = p.shr32(p.sub32(k_end, k_start), 5)

    # Prologue: load step 0 into stage 0
    k_cur = p.reg("b32"); p.emit("mov.u32 " + k_cur + ", 0;")
    a_ptr = p.reg("b64"); p.emit(f"mov.b64 {a_ptr}, {a_src};")
    b_ptrs = [p.reg("b64") for _ in range(2)]
    for i in range(2):
        p.emit(f"mov.b64 {b_ptrs[i]}, {b_copies[i][1]};")

    ar0 = emit_global_load_v4(p, a_pred, a_ptr)
    br0 = [emit_global_load_v4(p, b_copies[i][2], b_ptrs[i]) for i in range(2)]
    store_stage_v4(p, p.add32(smem, a_dst_off), ar0)
    for i in range(2):
        store_stage_v4(p, p.add32(smem, b_copies[i][0]), br0[i])
    p.emit("bar.sync 0;")

    # Double-buffered register-staged K loop (NO cp.async)
    stage = p.reg("b32"); p.emit(f"mov.u32 {stage}, 0;")
    loop_lbl = p.label("KLOOP")
    no_pref = p.label("NOPREF")
    loop_end = p.label("KEND")

    p.emit(f"{loop_lbl}:")
    # Advance global pointers & decide if next step exists
    next_k = p.add32(k_cur, 1)
    p_has_next = p.setp("lt.u32", next_k, steps)
    p.emit(f"add.u64 {a_ptr}, {a_ptr}, 64;")
    for i in range(2):
        p.emit(f"add.u64 {b_ptrs[i]}, {b_ptrs[i]}, 64;")

    # Issue prefetch into registers (predicated on both bounds and has_next)
    a_pref = p.regs("b32", 4)
    b_pref = [p.regs("b32", 4) for _ in range(2)]
    for r in a_pref:
        p.emit(f"mov.b32 {r}, 0;")
    for br in b_pref:
        for r in br:
            p.emit(f"mov.b32 {r}, 0;")
    pa_ld = p.reg("pred"); p.emit(f"and.pred {pa_ld}, {p_has_next}, {a_pred};")
    p.emit(f"@{pa_ld} ld.global.cg.v4.b32 {{{a_pref[0]}, {a_pref[1]}, {a_pref[2]}, {a_pref[3]}}}, [{a_ptr}];")
    for i in range(2):
        pb_ld = p.reg("pred"); p.emit(f"and.pred {pb_ld}, {p_has_next}, {b_copies[i][2]};")
        p.emit(f"@{pb_ld} ld.global.nc.v4.b32 {{{b_pref[i][0]}, {b_pref[i][1]}, {b_pref[i][2]}, {b_pref[i][3]}}}, [{b_ptrs[i]}];")

    # Compute on current stage
    sbase = p.add32(smem, p.mul32(stage, STAGE_BYTES))
    for kh in range(2):
        a0 = ldm4(p, p.add32(sbase, a_ld_off[(0, kh)]))
        a1 = ldm4(p, p.add32(sbase, a_ld_off[(1, kh)]))
        for np_ in range(2):
            b = ldm4(p, p.add32(sbase, b_ld_off[(np_, kh)]))
            if k_step == 16:
                fn_k16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                fn_k16(p, acc[0][2 * np_],     a0, (b[0], b[1]), acc[0][2 * np_])
                fn_k16(p, acc[0][2 * np_ + 1], a0, (b[2], b[3]), acc[0][2 * np_ + 1])
                fn_k16(p, acc[1][2 * np_],     a1, (b[0], b[1]), acc[1][2 * np_])
                fn_k16(p, acc[1][2 * np_ + 1], a1, (b[2], b[3]), acc[1][2 * np_ + 1])
            else:
                fn_k8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                fn_k8(p, acc[0][2 * np_],     (a0[0], a0[1]), b[0], acc[0][2 * np_])
                fn_k8(p, acc[0][2 * np_],     (a0[2], a0[3]), b[1], acc[0][2 * np_])
                fn_k8(p, acc[0][2 * np_ + 1], (a0[0], a0[1]), b[2], acc[0][2 * np_ + 1])
                fn_k8(p, acc[0][2 * np_ + 1], (a0[2], a0[3]), b[3], acc[0][2 * np_ + 1])
                fn_k8(p, acc[1][2 * np_],     (a1[0], a1[1]), b[0], acc[1][2 * np_])
                fn_k8(p, acc[1][2 * np_],     (a1[2], a1[3]), b[1], acc[1][2 * np_])
                fn_k8(p, acc[1][2 * np_ + 1], (a1[0], a1[1]), b[2], acc[1][2 * np_ + 1])
                fn_k8(p, acc[1][2 * np_ + 1], (a1[2], a1[3]), b[3], acc[1][2 * np_ + 1])

    p.emit(f"@!{p_has_next} bra {loop_end};")
    p.emit(f"xor.b32 {stage}, {stage}, 1;")
    nbase = p.add32(smem, p.mul32(stage, STAGE_BYTES))
    store_stage_v4(p, p.add32(nbase, a_dst_off), a_pref)
    for i in range(2):
        store_stage_v4(p, p.add32(nbase, b_copies[i][0]), b_pref[i])
    p.emit("bar.sync 0;")
    p.emit(f"mov.u32 {k_cur}, {next_k};")
    p.emit(f"bra {loop_lbl};")
    p.emit(f"{loop_end}:")

    if use_f16acc:
        # Unpack f16x2 accumulators to f32 once at epilogue so f1/f2/split-K epilogues stay unchanged!
        acc_f = [[p.regs("f32", 4) for _ in range(4)] for _ in range(2)]
        for mt in range(2):
            for nt in range(4):
                f0, f1 = unpack_f16x2_to_f32(p, acc[mt][nt][0])
                f2, f3 = unpack_f16x2_to_f32(p, acc[mt][nt][1])
                acc_f[mt][nt] = [f0, f1, f2, f3]
        acc_ep = acc_f
    else:
        acc_ep = acc

    # Epilogue addressing
    g = p.shr32(lane, 2)
    t = p.and32(lane, 3)
    col_base = p.add32(p.add32(block_n, p.shl32(warp_n, 5)), p.shl32(t, 1))

    if split_k:
        # Write unrounded FP32 partial sums: pPart + (cs * M * N + row * N + col) * 4
        split_off = p.mul32(p.mul32(cs, M), N)
        for mt in range(2):
            for h in range(2):
                row = p.add32(p.add32(block_m, p.shl32(warp_m, 5)), p.add32(mt * 16 + 8 * h, g))
                r_ok = p.setp("lt.u32", row, M)
                row_idx = p.add32(split_off, p.mad32(row, N, col_base))
                for nt in range(4):
                    col = p.add32(col_base, nt * 8)
                    c_ok = p.setp("lt.u32", col, N)
                    ok = p.reg("pred"); p.emit(f"and.pred {ok}, {r_ok}, {c_ok};")
                    addr = p.add64(p_part, p.widen(p.shl32(p.add32(row_idx, nt * 8), 2)))
                    f0 = acc_ep[mt][nt][2 * h]
                    f1 = acc_ep[mt][nt][2 * h + 1]
                    p.emit(f"@{ok} st.global.v2.f32 [{addr}], {{{f0}, {f1}}};")
        p.emit(f"{done_early}:")
        p.emit("ret;")
        return name, p.finish()

    # Non-split epilogue: uniform branch on flags (0 = plain, 1 = poly_act_f32, 2 = + res * gain)
    n_bytes = p.shl32(N, 1)
    row_addrs_out = []
    row_addrs_res = []
    row_ok = []
    for mt in range(2):
        for h in range(2):
            row = p.add32(p.add32(block_m, p.shl32(warp_m, 5)), p.add32(mt * 16 + 8 * h, g))
            ok = p.setp("lt.u32", row, M)
            row_ok.append(ok)
            off = p.mad32(row, n_bytes, p.shl32(col_base, 1))
            row_addrs_out.append(p.add64(p_out, p.widen(off)))
            row_addrs_res.append(p.add64(p_res, p.widen(off)))
    col_oks = [p.setp("lt.u32", p.add32(col_base, nt * 8), N) for nt in range(4)]

    lbl_f1 = p.label("EP_F1")
    lbl_f2 = p.label("EP_F2")
    lbl_ep_done = p.label("EP_DONE")
    p_f1 = p.setp("eq.u32", p.and32(flags, 1), 1)
    p_f2 = p.setp("eq.u32", p.and32(flags, 2), 2)
    p.emit(f"@{p_f1} bra {lbl_f1};")
    p.emit(f"@{p_f2} bra {lbl_f2};")

    # f0: single FP16 round at store (direct b32 store for f16acc!)
    for mt in range(2):
        for h in range(2):
            ri = mt * 2 + h
            for nt in range(4):
                ok = p.reg("pred"); p.emit(f"and.pred {ok}, {row_ok[ri]}, {col_oks[nt]};")
                pk = acc[mt][nt][h] if use_f16acc else pack_f32x2_to_f16x2_sm75(p, acc_ep[mt][nt][2 * h], acc_ep[mt][nt][2 * h + 1])
                p.emit(f"@{ok} st.global.b32 [{row_addrs_out[ri]}+{nt * 16}], {pk};")
    p.emit(f"bra {lbl_ep_done};")

    # f1: poly_act_f32 in FP32, single FP16 round at store
    p.emit(f"{lbl_f1}:")
    for mt in range(2):
        for h in range(2):
            ri = mt * 2 + h
            for nt in range(4):
                ok = p.reg("pred"); p.emit(f"and.pred {ok}, {row_ok[ri]}, {col_oks[nt]};")
                v0 = poly_act_f32(p, acc_ep[mt][nt][2 * h])
                v1 = poly_act_f32(p, acc_ep[mt][nt][2 * h + 1])
                pk = pack_f32x2_to_f16x2_sm75(p, v0, v1)
                p.emit(f"@{ok} st.global.b32 [{row_addrs_out[ri]}+{nt * 16}], {pk};")
    p.emit(f"bra {lbl_ep_done};")

    # f2: v + res * gain in FP32, single FP16 round at store
    p.emit(f"{lbl_f2}:")
    gains = []
    for nt in range(4):
        gp = p.reg("b32"); p.emit(f"mov.b32 {gp}, 0;")
        ga = p.add64(p_gain, p.widen(p.shl32(p.add32(col_base, nt * 8), 1)))
        p.emit(f"@{col_oks[nt]} ld.global.nc.b32 {gp}, [{ga}];")
        gh0, gh1 = p.reg("b16"), p.reg("b16")
        p.emit(f"mov.b32 {{{gh0}, {gh1}}}, {gp};")
        gf0, gf1 = p.reg("f32"), p.reg("f32")
        p.emit(f"cvt.f32.f16 {gf0}, {gh0};")
        p.emit(f"cvt.f32.f16 {gf1}, {gh1};")
        gains.append((gf0, gf1))
    for mt in range(2):
        for h in range(2):
            ri = mt * 2 + h
            for nt in range(4):
                ok = p.reg("pred"); p.emit(f"and.pred {ok}, {row_ok[ri]}, {col_oks[nt]};")
                rp = p.reg("b32"); p.emit(f"mov.b32 {rp}, 0;")
                p.emit(f"@{ok} ld.global.cg.b32 {rp}, [{row_addrs_res[ri]}+{nt * 16}];")
                rh0, rh1 = p.reg("b16"), p.reg("b16")
                p.emit(f"mov.b32 {{{rh0}, {rh1}}}, {rp};")
                rf0, rf1 = p.reg("f32"), p.reg("f32")
                p.emit(f"cvt.f32.f16 {rf0}, {rh0};")
                p.emit(f"cvt.f32.f16 {rf1}, {rh1};")
                v0, v1 = p.reg("f32"), p.reg("f32")
                p.emit(f"fma.rn.f32 {v0}, {rf0}, {gains[nt][0]}, {acc_ep[mt][nt][2 * h]};")
                p.emit(f"fma.rn.f32 {v1}, {rf1}, {gains[nt][1]}, {acc_ep[mt][nt][2 * h + 1]};")
                pk = pack_f32x2_to_f16x2_sm75(p, v0, v1)
                p.emit(f"@{ok} st.global.b32 [{row_addrs_out[ri]}+{nt * 16}], {pk};")

    p.emit(f"{lbl_ep_done}:")
    p.emit(f"{done_early}:")
    p.emit("ret;")
    return name, p.finish()


def make_splitk_reduce_f16(cfg: KernelConfig, max_regs=None):
    """Deterministic 2-way FP32 Split-K reducer with f0/f1/f2 epilogue.

    Params: (u64 pPart, u64 pOut, u64 pRes, u64 pGain, u32 N, u32 total, u32 flags)
      Sums part[0][idx] + part[1][idx] in fixed order (zero atomics), applies f0/f1/f2,
      single cvt.rn.f16.f32 store.
    """
    name = "gemm_splitk_reduce_f16_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    params = [
        ("u64", "pPart"), ("u64", "pOut"), ("u64", "pRes"), ("u64", "pGain"),
        ("u32", "N"), ("u32", "total"), ("u32", "flags"),
    ]
    p.entry(name, params, 0, 256, max_regs=max_regs)
    p_part = p.load_param_u64("pPart")
    p_out = p.load_param_u64("pOut")
    p_res = p.load_param_u64("pRes")
    p_gain = p.load_param_u64("pGain")
    N = p.load_param_u32("N")
    total = p.load_param_u32("total")
    flags = p.load_param_u32("flags")

    tid = p.special("tid.x")
    ctaid = p.special("ctaid.x")
    idx = p.mad32(ctaid, 256, tid)
    done = p.label("DONE")
    p_ok = p.setp("lt.u32", idx, total)
    p.emit(f"@!{p_ok} bra {done};")

    off4 = p.widen(p.shl32(idx, 2))
    off2 = p.widen(p.shl32(idx, 1))
    s0 = p.reg("f32"); s1 = p.reg("f32")
    p.emit(f"ld.global.f32 {s0}, [{p.add64(p_part, off4)}];")
    p.emit(f"ld.global.f32 {s1}, [{p.add64(p_part, p.widen(p.shl32(p.add32(idx, total), 2)))}];")
    v = p.reg("f32"); p.emit(f"add.rn.f32 {v}, {s0}, {s1};")

    lbl_f1 = p.label("RF1")
    lbl_f2 = p.label("RF2")
    lbl_st = p.label("RST")
    p.emit(f"@{p.setp('eq.u32', p.and32(flags, 1), 1)} bra {lbl_f1};")
    p.emit(f"@{p.setp('eq.u32', p.and32(flags, 2), 2)} bra {lbl_f2};")
    p.emit(f"bra {lbl_st};")

    p.emit(f"{lbl_f1}:")
    va = poly_act_f32(p, v)
    p.emit(f"mov.f32 {v}, {va};")
    p.emit(f"bra {lbl_st};")

    p.emit(f"{lbl_f2}:")
    col = p.reg("b32"); p.emit(f"rem.u32 {col}, {idx}, {N};")
    rh = p.reg("b16"); p.emit(f"ld.global.cg.b16 {rh}, [{p.add64(p_res, off2)}];")
    gh = p.reg("b16"); p.emit(f"ld.global.nc.b16 {gh}, [{p.add64(p_gain, p.widen(p.shl32(col, 1)))}];")
    rf = p.reg("f32"); p.emit(f"cvt.f32.f16 {rf}, {rh};")
    gf = p.reg("f32"); p.emit(f"cvt.f32.f16 {gf}, {gh};")
    p.emit(f"fma.rn.f32 {v}, {rf}, {gf}, {v};")

    p.emit(f"{lbl_st}:")
    oh = p.reg("b16"); p.emit(f"cvt.rn.f16.f32 {oh}, {v};")
    p.emit(f"st.global.b16 [{p.add64(p_out, off2)}], {oh};")
    p.emit(f"{done}:")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=["std", "sk", "reduce"], default="std")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--k-step", type=int, default=8)
    ap.add_argument("--accum", choices=["f32", "f16"], default="f32")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    if args.variant == "std":
        name, ptx = make_gemm_f16(cfg, k_step=args.k_step, split_k=False, accum=args.accum)
    elif args.variant == "sk":
        name, ptx = make_gemm_f16(cfg, k_step=args.k_step, split_k=True, accum=args.accum)
    else:
        name, ptx = make_splitk_reduce_f16(cfg)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(ptx)
    print(name)


if __name__ == "__main__":
    main()
