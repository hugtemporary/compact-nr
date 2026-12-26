"""Large-tile GEMMs for the 1024-channel bottleneck, FP16 (m16n8k16, sm_80) or E4M3 (m16n8k32, sm_89), FP16 accumulate.

The bottleneck multiplies 540 tokens by matrices of up to 4096 x 1024. With small tiles the same weights travel from the L2 cache
to many SMs, and waiting for them costs more than the products. Here a block covers 192 x 128 or 96 x 192 outputs with 512 or 384
threads, and two of them fill an SM.

  gemm_wide_<f16|e4m3>_<bm>x<bn>[_part][_silu][_o8][_res]_ptx : one product; _part: FP16 partial sums of a slice of K
  wide_sum_f16[_o8]_ptx : sum of the partials + residual * gain, optionally with an E4M3 copy

Shared memory holds three stages of 32 bytes of K (16 FP16 or 32 E4M3 values), or two of 64 bytes (wide_stage, half as many
barriers). cp.async fills them ahead, so that no registers wait for the L2 cache.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import mma_f16_k16_f16
from e4m3_common import cvt4, fma_f16x2, ldg4, ldm4, mma_k32, out_row_perm, row32_off, silu_f16x2, zero2
from v2_f16 import _swz


def make_wide_gemm(cfg: KernelConfig, prec="f16", bn=128, part=False, silu=False, o8=False, max_regs=None, bm=192, res=False, wide_stage=False):
    """Out[M, N] = A[M, K] @ B[N, K]^T; part: Out[split][M][N] = the same for K values split * kPer .. (split + 1) * kPer - 1.
    Params: (u64 pA, u64 pB, u64 pOut, u32 M, u32 N, u32 K, u32 kPer); kPer: multiple of the stage, K when not part.
    A and B are FP16 or E4M3 like the product; Out is FP16, or E4M3 with o8. N: multiple of bn.
    res: Out += Res[M, N] (FP16) * Gain[N], two more parameters u64 pRes, pGain.
    Grid: (ceil(M / bm), N / bn, splits), Block: bm / 48 * bn threads, a warp owns 48 rows x 32 columns."""
    e4 = prec == "e4m3"
    assert bn in (128, 192, 256) and bm in (48, 96, 144, 192) and cfg.target != "sm_75" and (not e4 or cfg.target in ("sm_89", "sm_120"))
    BM = bm
    threads, wide = bm // 48 * bn, bn // 32
    name = f"gemm_wide_{prec}_{BM}x{bn}{'_part' if part else ''}{'_silu' if silu else ''}{'_o8' if o8 else ''}{'_res' if res else ''}_ptx"
    SB, STAGES = (64, 2) if wide_stage else (32, 3)   # bytes of K per stage, stages in shared memory
    CH = SB // 16
    A_B = BM * SB
    STAGE = A_B + bn * SB
    p = Ptx(target=cfg.target, version="8.7" if e4 else cfg.version)
    p.entry(name, [("u64", n) for n in ("pA", "pB", "pOut")] + [("u32", n) for n in ("M", "N", "K", "kPer")] +
            ([("u64", "pRes"), ("u64", "pGain")] if res else []), STAGES * STAGE, threads,
            max_regs=max_regs)
    p_a, p_b, p_out = (p.load_param_u64(n) for n in ("pA", "pB", "pOut"))
    M, N, K, k_per = (p.load_param_u32(n) for n in ("M", "N", "K", "kPer"))
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    wr, wc = p.reg("b32"), p.reg("b32")
    p.emit(f"div.u32 {wr}, {warp}, {wide};")
    p.emit(f"rem.u32 {wc}, {warp}, {wide};")
    row0, col0 = p.mul32(p.special("ctaid.x"), BM), p.mul32(p.special("ctaid.y"), bn)
    smem = p.shared_addr(p.imm32(0))
    esz = 1 if e4 else 2                               # bytes per value of A and B
    row_b = K if e4 else p.shl32(K, 1)
    first_b = p.mul32(p.special("ctaid.z"), p.mul32(k_per, esz))   # byte offset of this slice inside a row
    len_b = p.mul32(k_per, esz)

    def row_off(row, ch):
        return _swz(p, row, ch) if wide_stage else row32_off(p, row, ch)

    # 16 B chunks of a stage: 2 * bm of A, then 2 * bn of B.
    tasks = []
    for i in range((CH * (BM + bn) + threads - 1) // threads):
        idx = p.add32(tid, threads * i)
        is_a = p.setp("lt.u32", idx, CH * BM)
        idx = p.selp32(is_a, idx, p.sub32(idx, CH * BM))
        r, ch = p.shr32(idx, 2 if wide_stage else 1), p.and32(idx, CH - 1)
        a_row, ok, src = p.add32(row0, r), p.reg("pred"), p.reg("b64")
        use = p.selp32(is_a, p.selp32(p.setp("lt.u32", a_row, M), 1, 0), p.selp32(p.setp("lt.u32", idx, CH * bn), 1, 0))
        p.emit(f"setp.ne.b32 {ok}, {use}, 0;")
        sa = p.add64(p_a, p.mad_wide(a_row, row_b, 0))
        sb = p.add64(p_b, p.mad_wide(p.add32(col0, r), row_b, 0))
        p.emit(f"selp.b64 {src}, {sa}, {sb}, {is_a};")
        src = p.add64(src, p.widen(p.add32(first_b, p.shl32(ch, 4))))
        s_row = p.selp32(is_a, r, out_row_perm(p, r))  # weight rows in output order: a lane ends up with 8 neighbouring columns
        tasks.append((ok, src, p.add32(p.add32(smem, row_off(s_row, ch)), p.selp32(is_a, 0, A_B))))

    def copy(k_reg, buf):
        for ok, src, dst in tasks:
            p.emit(f"@{ok} cp.async.cg.shared.global [{p.add32(dst, buf)}], [{p.add64(src, p.widen(k_reg))}], 16;")
        p.emit("cp.async.commit_group;")

    halves = SB // 32
    a_rel = [[row_off(p.add32(p.mad32(wr, 48, 16 * i), p.and32(lane, 15)), p.add32(p.shr32(lane, 4), 2 * h)) for i in range(3)] for h in range(halves)]
    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    b_rel = [[p.add32(row_off(p.add32(p.mad32(wc, 32, 16 * i), n_in), p.add32(n_ch, 2 * h)), A_B) for i in range(2)] for h in range(halves)]
    acc = [[zero2(p) for _ in range(4)] for _ in range(3)]
    k, cur, ahead = p.imm32(0), p.imm32(0), p.imm32((STAGES - 1) * STAGE)
    copy(k, cur)
    if not wide_stage:
        one = p.setp("gt.u32", len_b, 32)
        p.emit(f"@!{one} bra L_k;")
        copy(p.imm32(32), p.imm32(STAGE))

    p.emit("L_k:")
    k1 = p.add32(k, SB)
    more = p.setp("lt.u32", k1, len_b)
    if not wide_stage:
        p.emit(f"@{more} bra L_w1;")
    p.emit("cp.async.wait_all;")
    if not wide_stage:
        p.emit("bra L_wd;")
        p.emit("L_w1:")
        p.emit("cp.async.wait_group 1;")
        p.emit("L_wd:")
    p.emit("bar.sync 0;")
    k2 = p.add32(k, (STAGES - 1) * SB)
    p.emit(f"@{p.setp('ge.u32', k2, len_b)} bra L_nocopy;")
    copy(k2, ahead)
    p.emit("L_nocopy:")
    base = p.add32(smem, cur)
    for kh in range(halves):
        a = [ldm4(p, p.add32(base, o)) for o in a_rel[kh]]
        for i in range(2):
            b = ldm4(p, p.add32(base, b_rel[kh][i]))
            for mi in range(3):
                for h in range(2):
                    d = acc[mi][2 * i + h]
                    if e4:
                        mma_k32(p, d, a[mi], b[2 * h:2 * h + 2])
                    else:
                        mma_f16_k16_f16(p, d, a[mi], b[2 * h:2 * h + 2], d)
    p.emit(f"@!{more} bra L_out;")
    for v in (cur, ahead):
        p.emit(f"add.u32 {v}, {v}, {STAGE};")
        p.emit(f"@{p.setp('ge.u32', v, STAGES * STAGE)} mov.b32 {v}, 0;")
    p.emit(f"mov.b32 {k}, {k1};")
    p.emit("bra L_k;")

    p.emit("L_out:")
    act = silu_f16x2(p) if silu else (lambda v: v)
    if part:
        mn, off = p.reg("b64"), p.reg("b64")
        p.emit(f"mul.wide.u32 {mn}, {M}, {N};")
        p.emit(f"mul.lo.u64 {off}, {mn}, {p.widen(p.shl32(p.special('ctaid.z'), 1))};")
        p_out = p.add64(p_out, off)
    c = p.add32(p.mad32(wc, 32, col0), p.shl32(t, 3))
    if res:
        p_res, gain = p.load_param_u64("pRes"), ldg4(p, p.mad_wide(c, 2, p.load_param_u64("pGain")))
    for mi in range(3):
        for ri in range(2):
            rr = p.add32(p.add32(row0, p.mad32(wr, 48, 16 * mi + 8 * ri)), g)
            pv = p.setp("lt.u32", rr, M)
            v = [act(acc[mi][ni][ri]) for ni in range(4)]
            i64 = p.add64(p.mad_wide(rr, N, 0), p.widen(c))
            if res:
                x = ldg4(p, p.add64(p_res, p.add64(i64, i64)), pv)
                v = [fma_f16x2(p, x[ni], gain[ni], v[ni]) for ni in range(4)]
            if o8:
                p.emit(f"@{pv} st.global.v2.b32 [{p.add64(p_out, i64)}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
            else:
                p.emit(f"@{pv} st.global.v4.b32 [{p.add64(p_out, p.add64(i64, i64))}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def make_wide_sum(cfg: KernelConfig, o8=False):
    """Out = sum of the FP16 partials [splits][M * N] + Res * gain, summed in FP32. o8: also writes Out as E4M3 to pOut8.
    Params: (u64 pPart, pOut, pRes, pGain, pOut8, u32 N, u32 total, u32 splits); Grid: (ceil(total / 2048), 1, 1), Block: 256."""
    name = f"wide_sum_f16{'_o8' if o8 else ''}_ptx"
    p = Ptx(target=cfg.target, version="8.7" if o8 else cfg.version)
    p.entry(name, [("u64", n) for n in ("pPart", "pOut", "pRes", "pGain", "pOut8")] + [("u32", n) for n in ("N", "total", "splits")], 0, 256)
    part, out, res, gain, out8 = (p.load_param_u64(n) for n in ("pPart", "pOut", "pRes", "pGain", "pOut8"))
    N, total, splits = (p.load_param_u32(n) for n in ("N", "total", "splits"))
    i = p.shl32(p.mad32(p.special("ctaid.x"), 256, p.special("tid.x")), 3)
    p.emit(f"@{p.setp('ge.u32', i, total)} ret;")
    c = p.reg("b32")
    p.emit(f"rem.u32 {c}, {i}, {N};")
    i2, step = p.mad_wide(i, 2, 0), p.mad_wide(total, 2, 0)

    def f32s(words):
        o = []
        for w in words:
            lo, hi = p.reg("b16"), p.reg("b16")
            p.emit(f"mov.b32 {{{lo}, {hi}}}, {w};")
            for h in (lo, hi):
                f = p.reg("f32")
                p.emit(f"cvt.f32.f16 {f}, {h};")
                o.append(f)
        return o

    acc = f32s(ldg4(p, p.add64(res, i2)))
    gn = f32s(ldg4(p, p.mad_wide(c, 2, gain)))
    for a, b in zip(acc, gn):
        p.emit(f"mul.rn.f32 {a}, {a}, {b};")
    a_part, s = p.add64(part, i2), p.imm32(0)
    p.emit("L_s:")
    for a, b in zip(acc, f32s(ldg4(p, a_part))):
        p.emit(f"add.rn.f32 {a}, {a}, {b};")
    p.emit(f"add.u64 {a_part}, {a_part}, {step};")
    p.emit(f"add.u32 {s}, {s}, 1;")
    p.emit(f"@{p.setp('lt.u32', s, splits)} bra L_s;")
    v = []
    for q in range(4):
        h = [p.reg("b16"), p.reg("b16")]
        for x, a in zip(h, acc[2 * q:2 * q + 2]):
            p.emit(f"cvt.rn.f16.f32 {x}, {a};")
        r = p.reg("b32")
        p.emit(f"mov.b32 {r}, {{{h[0]}, {h[1]}}};")
        v.append(r)
    p.emit(f"st.global.v4.b32 [{p.add64(out, i2)}], {{{', '.join(v)}}};")
    if o8:
        p.emit(f"st.global.v2.b32 [{p.add64(out8, p.widen(i))}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--variant", choices=("gemm", "sum"), default="gemm")
    ap.add_argument("--prec", choices=("f16", "e4m3"), default="f16")
    ap.add_argument("--bm", type=int, default=192)
    ap.add_argument("--bn", type=int, default=128)
    for f in ("part", "silu", "o8", "res", "wide-stage"):
        ap.add_argument("--" + f, action="store_true")
    ap.add_argument("--target", default="sm_80")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    if args.variant == "sum":
        name, src = make_wide_sum(cfg, args.o8)
    else:
        name, src = make_wide_gemm(cfg, args.prec, args.bn, args.part, args.silu, args.o8, 64, args.bm, args.res, args.wide_stage)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
