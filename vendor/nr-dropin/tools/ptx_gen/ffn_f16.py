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
# Adapted in structure from reference/open-dlss/scripts/ptx/ffn_e4m3.py
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for FP16 sm_75 baseline:
#   - Fused C=32 FFN: Out[m, 32] = round_f16(poly_act(X[m, 32] @ W1[128, 32]^T)) @ W2[32, 128]^T
#                                  + X[m, 32] * gain[32]
#   - Eliminates the entire [M, 128] FP16 intermediate round trip to DRAM (3.82 GB/frame saved
#     across 6 blocks at 1920x1152) and reads X once per block (skip read from sX in epilogue).
#   - Hidden dim 128 is split into 4 chunks of 32 (sub=0..3) so peak accumulator regs are 32
#     (16 hid + 16 out) instead of 80. Exact 1:1 m16n8 C -> m16n8k8 A register handoff;
#     explicit FP16 rounding before W2 MMA to match GLSL intermediate semantics.
#   - mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 (FP32 accumulate only)
#   - non-transposed ldmatrix.sync.aligned.m8n8.x4.shared.b16 (row-major [N, K] weights)
#   - 64-byte row XOR swizzle: chunk ^= (row >> 1) & 3 (0 bank conflicts)
#   - Single bar.sync 0 in the entire kernel; NO cp.async, NO sm_80 f16x2 ops.

"""Step G item 2b: sm_75 FP16 fused C=32 FFN PTX generators."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import (
    ldm4,
    mma_f16_f16,
    mma_f16_f32,
    mma_f16_k16_f16,
    pack_f32x2_to_f16x2_sm75,
    poly_act_f32,
    swizzle_chunk,
    unpack_f16x2_to_f32,
)
from gemm_f16 import mma_f16_k16_f32


def make_ffn_c32_f16(cfg: KernelConfig, rowt: int = 8, k_step: int = 8,
                     accum: str = "f32", name_override: str = None, max_regs=None):
    """Fused C=32 FFN + residual gain.

    Params: (u64 pX, u64 pW1, u64 pW2, u64 pGain, u64 pOut, u32 rows)
      X    : [rows, 32]  FP16 row-major
      W1   : [128, 32]   FP16 row-major (8,192 B)
      W2   : [32, 128]   FP16 row-major (8,192 B, staged as 4 x [32, 32] sub-tiles)
      Gain : [32]        FP16
      Out  : [rows, 32]  FP16 row-major (may not alias X)

    Tile: BM = 16 * rowt, warps = rowt, threads = 32 * rowt.
    SMEM:
      sW1 : 128 * 64 B = 8,192 B
      sW2 : 4 * 32 * 64 B = 8,192 B
      sX  : BM * 64 B = 4,096 B (rowt=4) or 8,192 B (rowt=8)
    Total SMEM = 20,480 B (rowt=4, BM=64) or 24,576 B (rowt=8, BM=128).
    """
    assert cfg.target in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_120")
    assert rowt in (4, 8)
    assert k_step in (8, 16), f"Unsupported k_step={k_step}"
    assert accum in ("f32", "f16"), f"Unsupported accum={accum}"
    if k_step == 16:
        assert cfg.target != "sm_75", "k_step=16 requires sm_80 or newer"
    use_f16acc = (accum == "f16")
    C = 32
    H = 128
    BM = 16 * rowt
    THREADS = 32 * rowt
    W1_OFF = 0
    W1_BYTES = H * C * 2          # 8192 B
    W2_OFF = W1_OFF + W1_BYTES    # 8192
    W2_BYTES = C * H * 2          # 8192 B
    X_OFF = W2_OFF + W2_BYTES     # 16384
    X_BYTES = BM * C * 2          # 4096 (rowt=4) or 8192 (rowt=8)
    SHARED_BYTES = X_OFF + X_BYTES

    if use_f16acc:
        ktag = f"_k{k_step}"
        atag = "_f16acc"
    else:
        ktag = "_k16" if k_step == 16 else ""
        atag = ""
    name = name_override or (
        f"ffn_c32_f16{ktag}{atag}_ptx" if rowt == 8 else f"ffn_c32_bm{BM}_f16{ktag}{atag}_ptx"
    )
    ptx_ver = "8.0" if (k_step == 16 and cfg.version == "7.5") else cfg.version
    p = Ptx(target=cfg.target, version=ptx_ver)
    params = [("u64", "pX"), ("u64", "pW1"), ("u64", "pW2"), ("u64", "pGain"), ("u64", "pOut"), ("u32", "rows")]
    p.entry(name, params, SHARED_BYTES, THREADS, max_regs=max_regs)

    p_x = p.load_param_u64("pX")
    p_w1 = p.load_param_u64("pW1")
    p_w2 = p.load_param_u64("pW2")
    p_gain = p.load_param_u64("pGain")
    p_out = p.load_param_u64("pOut")
    rows = p.load_param_u32("rows")

    tid = p.special("tid.x")
    ctaid = p.special("ctaid.x")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    block_row = p.mul32(ctaid, BM)
    smem = p.shared_addr(p.imm32(0))

    # --- Issue all cooperative global loads (16B chunks, 100% coalesced) ---
    # W1: 128 x 4 = 512 chunks of 16B
    w1_iters = 512 // THREADS
    w1_loads = []
    for i in range(w1_iters):
        cid = p.add32(tid, i * THREADS)
        r = p.shr32(cid, 2)       # 0..127
        chk = p.and32(cid, 3)     # 0..3
        pchk = swizzle_chunk(p, r, chk, "row1_m3")
        dst = p.add32(smem, p.add32(W1_OFF, p.add32(p.shl32(r, 6), p.shl32(pchk, 4))))
        src = p.add64(p_w1, p.widen(p.shl32(cid, 4)))
        reg = p.regs("b32", 4)
        p.emit(f"ld.global.nc.v4.b32 {{{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}}}, [{src}];")
        w1_loads.append((dst, reg))

    # W2: 32 x 16 = 512 chunks of 16B (staged as 4 x [32, 32] sub-tiles, 2048B each)
    w2_iters = 512 // THREADS
    w2_loads = []
    for i in range(w2_iters):
        cid = p.add32(tid, i * THREADS)
        n = p.shr32(cid, 4)        # 0..31
        kchk = p.and32(cid, 15)    # 0..15 (16B chunks across K=128)
        sub = p.shr32(kchk, 2)     # 0..3 (which 32-FP16 sub-tile)
        chk4 = p.and32(kchk, 3)    # 0..3 (within 64B sub-row)
        pchk = swizzle_chunk(p, n, chk4, "row1_m3")
        sub_off = p.shl32(sub, 11) # sub * 2048
        dst = p.add32(smem, p.add32(W2_OFF, p.add32(sub_off, p.add32(p.shl32(n, 6), p.shl32(pchk, 4)))))
        src = p.add64(p_w2, p.widen(p.shl32(cid, 4)))
        reg = p.regs("b32", 4)
        p.emit(f"ld.global.nc.v4.b32 {{{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}}}, [{src}];")
        w2_loads.append((dst, reg))

    # X: BM x 4 = (4 * BM) chunks of 16B (exact 2 chunks/thread for both rowt=4 and rowt=8)
    x_chunks = BM * 4
    x_iters = x_chunks // THREADS
    assert x_iters * THREADS == x_chunks
    x_loads = []
    for i in range(x_iters):
        cid = p.add32(tid, i * THREADS)
        r = p.shr32(cid, 2)        # 0..BM-1
        chk = p.and32(cid, 3)      # 0..3
        pchk = swizzle_chunk(p, r, chk, "row1_m3")
        dst = p.add32(smem, p.add32(X_OFF, p.add32(p.shl32(r, 6), p.shl32(pchk, 4))))
        gm = p.add32(block_row, r)
        pv = p.setp("lt.u32", gm, rows)
        src = p.add64(p_x, p.widen(p.add32(p.shl32(gm, 6), p.shl32(chk, 4))))
        reg = p.regs("b32", 4)
        for rx in reg:
            p.emit(f"mov.b32 {rx}, 0;")
        p.emit(f"@{pv} ld.global.cg.v4.b32 {{{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}}}, [{src}];")
        x_loads.append((dst, reg))

    # Store all loaded tiles to SMEM and wait once (ONLY barrier in the entire kernel!)
    for dst, reg in w1_loads:
        p.emit(f"st.shared.v4.b32 [{dst}], {{{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}}};")
    for dst, reg in w2_loads:
        p.emit(f"st.shared.v4.b32 [{dst}], {{{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}}};")
    for dst, reg in x_loads:
        p.emit(f"st.shared.v4.b32 [{dst}], {{{reg[0]}, {reg[1]}, {reg[2]}, {reg[3]}}};")

    # Pre-load gain[32] (4 x f16x2 per lane, covering cols 8*nt + 2*t .. +1)
    t = p.and32(lane, 3)
    g_lane = p.shr32(lane, 2)
    gain_addr = p.add64(p_gain, p.widen(p.shl32(t, 2)))
    gain_pk = []
    for nt in range(4):
        gp = p.reg("b32")
        p.emit(f"ld.global.nc.b32 {gp}, [{gain_addr}+{nt * 16}];")
        gain_pk.append(gp)

    p.emit("bar.sync 0;")

    # --- Precompute ldmatrix lane addresses (64B swizzled rows, non-transposed) ---
    l8 = p.and32(lane, 7)
    a_r_l = p.add32(l8, p.shl32(p.and32(p.shr32(lane, 3), 1), 3))
    a_c_l = p.shr32(lane, 4)  # 0 or 1
    a_r_abs = p.add32(p.shl32(warp, 4), a_r_l)
    sx_ld_off = [
        p.add32(smem, p.add32(X_OFF, p.add32(p.shl32(a_r_abs, 6), p.shl32(swizzle_chunk(p, a_r_abs, p.add32(a_c_l, 2 * kh), "row1_m3"), 4))))
        for kh in range(2)
    ]

    b_n_l = p.add32(l8, p.shl32(p.shr32(lane, 4), 3))
    b_c_l = p.and32(p.shr32(lane, 3), 1)

    # Precompute B load offsets for W2 sub-tile relative offsets (n=0..31, K=32 within sub-tile)
    w2_b_rel = {}
    for np_ in range(2):
        bn = p.add32(b_n_l, np_ * 16)
        for kh in range(2):
            bc = p.add32(b_c_l, 2 * kh)
            w2_b_rel[(np_, kh)] = p.add32(
                p.shl32(bn, 6),
                p.shl32(swizzle_chunk(p, bn, bc, "row1_m3"), 4),
            )

    # Out accumulator: 4 n8 tiles (16 f32 regs OR 8 b32 f16x2 regs)
    if use_f16acc:
        acc = [p.regs("b32", 2) for _ in range(4)]
        for tile in acc:
            for r in tile:
                p.emit(f"mov.b32 {r}, 0;")
    else:
        acc = [p.regs("f32", 4) for _ in range(4)]
        for tile in acc:
            for r in tile:
                p.emit(f"mov.f32 {r}, 0f00000000;")

    # --- Loop hidden dim 128 as 4 sub-blocks of 32 ---
    for sub in range(4):
        if use_f16acc:
            hid = [p.regs("b32", 2) for _ in range(4)]
            for tile in hid:
                for r in tile:
                    p.emit(f"mov.b32 {r}, 0;")
        else:
            hid = [p.regs("f32", 4) for _ in range(4)]
            for tile in hid:
                for r in tile:
                    p.emit(f"mov.f32 {r}, 0f00000000;")

        # Phase 1: hid[0..3] = X[16, 32] @ W1[32*sub : 32*(sub+1), 32]^T
        for kh in range(2):
            a = ldm4(p, sx_ld_off[kh])
            for np_ in range(2):
                bn = p.add32(b_n_l, sub * 32 + np_ * 16)
                bc = p.add32(b_c_l, 2 * kh)
                w1_addr = p.add32(smem, p.add32(W1_OFF, p.add32(p.shl32(bn, 6), p.shl32(swizzle_chunk(p, bn, bc, "row1_m3"), 4))))
                b = ldm4(p, w1_addr)
                if k_step == 16:
                    fn16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                    fn16(p, hid[2 * np_],     a, (b[0], b[1]), hid[2 * np_])
                    fn16(p, hid[2 * np_ + 1], a, (b[2], b[3]), hid[2 * np_ + 1])
                else:
                    fn8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                    fn8(p, hid[2 * np_], (a[0], a[1]), b[0], hid[2 * np_])
                    fn8(p, hid[2 * np_], (a[2], a[3]), b[1], hid[2 * np_])
                    fn8(p, hid[2 * np_ + 1], (a[0], a[1]), b[2], hid[2 * np_ + 1])
                    fn8(p, hid[2 * np_ + 1], (a[2], a[3]), b[3], hid[2 * np_ + 1])

        # Phase 2a: poly_act in FP32, then round & pack to FP16 A-fragments (exact 1:1 C->A match!)
        a_h = []
        for nt in range(4):
            if use_f16acc:
                hf0, hf1 = unpack_f16x2_to_f32(p, hid[nt][0])
                hf2, hf3 = unpack_f16x2_to_f32(p, hid[nt][1])
            else:
                hf0, hf1, hf2, hf3 = hid[nt][0], hid[nt][1], hid[nt][2], hid[nt][3]
            h0 = poly_act_f32(p, hf0)
            h1 = poly_act_f32(p, hf1)
            h2 = poly_act_f32(p, hf2)
            h3 = poly_act_f32(p, hf3)
            pk0 = pack_f32x2_to_f16x2_sm75(p, h0, h1)
            pk1 = pack_f32x2_to_f16x2_sm75(p, h2, h3)
            a_h.append((pk0, pk1))

        # Phase 2b: acc[0..3] += a_h[0..3] @ W2[0..31, 32*sub : 32*(sub+1)]^T
        w2_sub_base = p.add32(smem, W2_OFF + sub * 2048)
        for kh in range(2):
            ah0 = a_h[2 * kh]
            ah1 = a_h[2 * kh + 1]
            for np_ in range(2):
                b = ldm4(p, p.add32(w2_sub_base, w2_b_rel[(np_, kh)]))
                if k_step == 16:
                    a16 = (ah0[0], ah0[1], ah1[0], ah1[1])
                    fn16 = mma_f16_k16_f16 if use_f16acc else mma_f16_k16_f32
                    fn16(p, acc[2 * np_],     a16, (b[0], b[1]), acc[2 * np_])
                    fn16(p, acc[2 * np_ + 1], a16, (b[2], b[3]), acc[2 * np_ + 1])
                else:
                    fn8 = mma_f16_f16 if use_f16acc else mma_f16_f32
                    fn8(p, acc[2 * np_], ah0, b[0], acc[2 * np_])
                    fn8(p, acc[2 * np_], ah1, b[1], acc[2 * np_])
                    fn8(p, acc[2 * np_ + 1], ah0, b[2], acc[2 * np_ + 1])
                    fn8(p, acc[2 * np_ + 1], ah1, b[3], acc[2 * np_ + 1])

    # --- Epilogue: Out = acc + skip * gain (in FP32, single FP16 store; skip read from sX) ---
    row_local0 = p.add32(p.shl32(warp, 4), g_lane)
    row_local1 = p.add32(row_local0, 8)
    row0 = p.add32(block_row, row_local0)
    row1 = p.add32(block_row, row_local1)
    ok0 = p.setp("lt.u32", row0, rows)
    ok1 = p.setp("lt.u32", row1, rows)
    out0 = p.add64(p_out, p.widen(p.add32(p.shl32(row0, 6), p.shl32(t, 2))))
    out1 = p.add64(p_out, p.widen(p.add32(p.shl32(row1, 6), p.shl32(t, 2))))
    sx_row0 = p.add32(smem, p.add32(X_OFF, p.add32(p.shl32(row_local0, 6), p.shl32(t, 2))))
    sx_row1 = p.add32(smem, p.add32(X_OFF, p.add32(p.shl32(row_local1, 6), p.shl32(t, 2))))

    def fma_skip_gain_pack(acc_f0, acc_f1, skip_pk, g_pk):
        sh0, sh1 = p.reg("b16"), p.reg("b16")
        gh0, gh1 = p.reg("b16"), p.reg("b16")
        p.emit(f"mov.b32 {{{sh0}, {sh1}}}, {skip_pk};")
        p.emit(f"mov.b32 {{{gh0}, {gh1}}}, {g_pk};")
        sf0, sf1, gf0, gf1 = p.reg("f32"), p.reg("f32"), p.reg("f32"), p.reg("f32")
        p.emit(f"cvt.f32.f16 {sf0}, {sh0};")
        p.emit(f"cvt.f32.f16 {sf1}, {sh1};")
        p.emit(f"cvt.f32.f16 {gf0}, {gh0};")
        p.emit(f"cvt.f32.f16 {gf1}, {gh1};")
        v0, v1 = p.reg("f32"), p.reg("f32")
        p.emit(f"fma.rn.f32 {v0}, {sf0}, {gf0}, {acc_f0};")
        p.emit(f"fma.rn.f32 {v1}, {sf1}, {gf1}, {acc_f1};")
        return pack_f32x2_to_f16x2_sm75(p, v0, v1)

    for nt in range(4):
        pchk0 = swizzle_chunk(p, row_local0, p.imm32(nt), "row1_m3")
        pchk1 = swizzle_chunk(p, row_local1, p.imm32(nt), "row1_m3")
        sk0 = p.reg("b32")
        sk1 = p.reg("b32")
        p.emit(f"ld.shared.b32 {sk0}, [{p.add32(sx_row0, p.shl32(pchk0, 4))}];")
        p.emit(f"ld.shared.b32 {sk1}, [{p.add32(sx_row1, p.shl32(pchk1, 4))}];")
        if use_f16acc:
            af0, af1 = unpack_f16x2_to_f32(p, acc[nt][0])
            af2, af3 = unpack_f16x2_to_f32(p, acc[nt][1])
        else:
            af0, af1, af2, af3 = acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]
        pk0 = fma_skip_gain_pack(af0, af1, sk0, gain_pk[nt])
        pk1 = fma_skip_gain_pack(af2, af3, sk1, gain_pk[nt])
        p.emit(f"@{ok0} st.global.b32 [{out0}+{nt * 16}], {pk0};")
        p.emit(f"@{ok1} st.global.b32 [{out1}+{nt * 16}], {pk1};")

    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=["bm128", "bm64"], default="bm128")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--k-step", type=int, default=8)
    ap.add_argument("--accum", choices=["f32", "f16"], default="f32")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    rowt = 8 if args.variant == "bm128" else 4
    name, ptx = make_ffn_c32_f16(cfg, rowt=rowt, k_step=args.k_step, accum=args.accum)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(ptx)
    print(name)


if __name__ == "__main__":
    main()
