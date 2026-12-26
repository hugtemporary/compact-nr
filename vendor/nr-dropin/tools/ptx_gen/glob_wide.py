"""Global cosine attention of the bottleneck with 192 queries per block, FP16 (sm_80, k16) or E4M3 (sm_89, k32), FP16 accumulate.

Same math as glob_attn_f16.py / glob_attn_e4m3.py: P = exp_approx(cos(Q, K) * temp * sqrt(32)), ctx = P @ V / sum(P), norms and sums in
FP32. Twelve warps share one tile of 96 keys and values, so that a tile is read and normalised by 3 blocks instead of 9.

Params: (u64 pQkv, pTemp, pOut, u32 tokens, u32 heads); QKV [tokens, 3, heads, 32] FP16, Out [tokens, heads * 32] FP16, or E4M3 for
the E4M3 kernel (it only feeds a product). Grid: (ceil(tokens / 192), heads, 1), Block: 384.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import mma_f16_k16_f16, pack_f32x2_to_f16x2_sm75, unpack_f16x2_to_f32
from win_attn_f16 import ldm4_trans, shfl_bfly_f32
from e4m3_common import cvt4, f32op, fma_f16x2, handoff, ldg4, ldm4, mma_k32, prmt, row32_off, split_even_odd, sts4, zero2
from v2_f16 import _bin, _const, _swz, mma32

WARPS, KEYS = 12, 96


def make_global_attn_wide(cfg: KernelConfig, prec="f16", max_regs=None):
    e4 = prec == "e4m3"
    assert cfg.target != "sm_75" and (not e4 or cfg.target in ("sm_89", "sm_120"))
    name = f"global_attn_wide_{'e4m3' if e4 else 'f16_k16'}_ptx"
    row_b = 32 if e4 else 64
    V_OFF, STAGE = KEYS * row_b, 2 * KEYS * row_b
    p = Ptx(target=cfg.target, version="8.7" if e4 else cfg.version)
    p.entry(name, [("u64", n) for n in ("pQkv", "pTemp", "pOut")] + [("u32", "tokens"), ("u32", "heads")], 2 * STAGE, 32 * WARPS, max_regs=max_regs)
    p_qkv, p_temp, p_out = (p.load_param_u64(n) for n in ("pQkv", "pTemp", "pOut"))
    tokens, heads = p.load_param_u32("tokens"), p.load_param_u32("heads")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    head = p.special("ctaid.y")
    smem = p.shared_addr(p.imm32(0))
    th, temp_f, one = p.reg("b16"), p.reg("f32"), p.reg("f32")
    p.emit(f"ld.global.nc.b16 {th}, [{p.add64(p_temp, p.widen(p.shl32(head, 1)))}];")
    p.emit(f"cvt.f32.f16 {temp_f}, {th};")
    p.emit(f"mul.rn.f32 {temp_f}, {temp_f}, 0f40B504F3;")  # sqrt(head_dim)
    p.emit(f"mov.f32 {one}, 0f3F800000;")
    tok_b, plane = p.mul32(heads, 192), p.widen(p.shl32(heads, 6))
    col = p.add64(p_qkv, p.widen(p.add32(p.shl32(head, 6), p.shl32(t, 4))))   # channels 8t .. 8t+7 of this head
    kcol = p.add64(col, plane)
    vcol = p.add64(kcol, plane)

    def unit(w, scale):
        """Cosine norm (eps 2^-7) of a row spread over the 4 lanes with equal g, times scale."""
        vals, ss = [unpack_f16x2_to_f32(p, x) for x in w], p.reg("f32")
        p.emit(f"mov.f32 {ss}, 0f00000000;")
        for a, b in vals:
            p.emit(f"fma.rn.f32 {ss}, {a}, {a}, {ss};")
            p.emit(f"fma.rn.f32 {ss}, {b}, {b}, {ss};")
        s = f32op(p, "add.f32", ss, shfl_bfly_f32(p, ss, 1))
        s = f32op(p, "add.f32", s, shfl_bfly_f32(p, s, 2))
        inv = f32op(p, "div.full.f32", scale, f32op(p, "max.f32", f32op(p, "sqrt.approx.f32", s), "0f3C000000"))
        return [pack_f32x2_to_f16x2_sm75(p, f32op(p, "mul.f32", a, inv), f32op(p, "mul.f32", b, inv)) for a, b in vals]

    # Queries: rows g and g + 8 of this warp stay in registers (K order: word q of lane t = dims 8t + 2q).
    q_rows = [p.add32(p.mad32(p.special("ctaid.x"), 16 * WARPS, p.shl32(warp, 4)), p.add32(g, 8 * ri)) for ri in range(2)]
    q_ok = [p.setp("lt.u32", r, tokens) for r in q_rows]
    q = [unit(ldg4(p, p.add64(col, p.mad_wide(r, tok_b, 0)), o), temp_f) for r, o in zip(q_rows, q_ok)]
    if e4:
        e = [(cvt4(p, w[0], w[1]), cvt4(p, w[2], w[3])) for w in q]
        q = (e[0][0], e[1][0], e[0][1], e[1][1])

    # Keys and values: one row per 4 threads.
    kv_row = p.shr32(tid, 2)
    t4 = p.shl32(t, 2)
    if e4:
        k_dst = [p.add32(p.add32(smem, row32_off(p, kv_row, p.imm32(c))), t4) for c in range(2)]
        v_dst = p.add32(p.add32(smem, row32_off(p, kv_row, p.shr32(t, 1), V_OFF)), p.shl32(p.and32(t, 1), 3))
    else:
        k_dst = [p.add32(p.add32(smem, _swz(p, kv_row, p.imm32(c))), t4) for c in range(4)]
        v_dst = p.add32(p.add32(smem, _swz(p, kv_row, t)), V_OFF)

    def stage(first, buf):
        r = p.add32(first, kv_row)
        ok, off = p.setp("lt.u32", r, tokens), p.mad_wide(r, tok_b, 0)
        k, v = unit(ldg4(p, p.add64(kcol, off), ok), one), ldg4(p, p.add64(vcol, off), ok)
        if e4:
            for d, w in zip(k_dst, (cvt4(p, k[0], k[1]), cvt4(p, k[2], k[3]))):
                p.emit(f"st.shared.b32 [{p.add32(d, buf)}], {w};")
            p.emit(f"st.shared.v2.b32 [{p.add32(v_dst, buf)}], {{{cvt4(p, v[0], v[1])}, {cvt4(p, v[2], v[3])}}};")
        else:
            for d, w in zip(k_dst, k):
                p.emit(f"st.shared.b32 [{p.add32(d, buf)}], {w};")
            sts4(p, p.add32(v_dst, buf), v)

    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    if e4:
        k_off = [[row32_off(p, p.add32(n_in, 32 * ks + 16 * i), n_ch) for i in range(2)] for ks in range(3)]
        v_row = p.mad32(p.shr32(lane, 3), 8, p.and32(lane, 7))
        v_off = [[row32_off(p, p.add32(v_row, 32 * ks), p.imm32(dh), V_OFF) for dh in range(2)] for ks in range(3)]
    else:
        k_off = [[[_swz(p, p.add32(n_in, 32 * ks + 16 * i), p.add32(n_ch, 2 * h)) for h in range(2)] for i in range(2)] for ks in range(3)]
        v_tok = p.add32(p.and32(lane, 7), p.shl32(p.and32(p.shr32(lane, 3), 1), 3))
        v_off = [[p.add32(_swz(p, p.add32(v_tok, 16 * kt), p.add32(p.shr32(lane, 4), 2 * d)), V_OFF) for d in range(2)] for kt in range(6)]

    e_a, e_b, e_lo, e_hi = (_const(p, v) for v in (0x2DBB2DBB, 0x3ED63ED6, 0x3DC23DC2, 0x3FE93FE9))

    def exp_pair(x, mask):
        """attn_exp_global_pred() for two logits at once: the mantissa of a clamped ramp, moved up by 4 bits; 0 for missing keys."""
        r = p.reg("b32")
        p.emit(f"max.f16x2 {r}, {fma_f16x2(p, x, e_a, e_b)}, {e_lo};")
        p.emit(f"min.f16x2 {r}, {r}, {e_hi};")
        return p.and32(p.shl32(r, 4), mask)

    tot = [p.reg("f32") for _ in range(2)]
    ctx = [[[p.reg("f32"), p.reg("f32")] for _ in range(2)] for _ in range(4)]
    for r in tot + [x for a in ctx for b in a for x in b]:
        p.emit(f"mov.f32 {r}, 0f00000000;")
    base, cur, nxt = p.imm32(0), p.imm32(0), p.imm32(STAGE)
    stage(base, cur)
    p.emit("bar.sync 0;")
    p.emit("L_kv:")
    after = p.add32(base, KEYS)
    more = p.setp("lt.u32", after, tokens)
    p.emit(f"@!{more} bra L_nopre;")
    stage(after, nxt)
    p.emit("L_nopre:")
    at = p.add32(smem, cur)
    for ks in range(3):
        s = [zero2(p) for _ in range(4)]
        for i in range(2):
            if e4:
                kf = ldm4(p, p.add32(at, k_off[ks][i]))
                mma_k32(p, s[2 * i], q, (kf[0], kf[1]))
                mma_k32(p, s[2 * i + 1], q, (kf[2], kf[3]))
            else:
                lo, hi = (ldm4(p, p.add32(at, k_off[ks][i][h])) for h in range(2))
                mma32(p, 16, s[2 * i], q, (lo[0], lo[1], hi[0], hi[1]))
                mma32(p, 16, s[2 * i + 1], q, (lo[2], lo[3], hi[2], hi[3]))
        tiles = [[None, None] for _ in range(4)]
        for ni in range(4):
            c0 = p.add32(base, p.add32(p.shl32(t, 1), ks * 32 + ni * 8))
            mask = p.selp32(p.setp("lt.u32", c0, tokens), 0x3FF0, 0)
            mask = p.or32(mask, p.selp32(p.setp("lt.u32", p.add32(c0, 1), tokens), 0x3FF00000, 0))
            for ri in range(2):
                tiles[ni][ri] = exp_pair(s[ni][ri], mask)
        for ri in range(2):   # 4 weights below 2 per half: FP16 is exact enough for the partial sum
            x = _bin(p, "add", _bin(p, "add", tiles[0][ri], tiles[1][ri]), _bin(p, "add", tiles[2][ri], tiles[3][ri]))
            for v in unpack_f16x2_to_f32(p, x):
                p.emit(f"add.f32 {tot[ri]}, {tot[ri]}, {v};")
        part = [zero2(p) for _ in range(4)]
        if e4:
            pf = handoff(p, tiles)
            for dh in range(2):
                for eo, b in enumerate(split_even_odd(p, ldm4(p, p.add32(at, v_off[ks][dh]), trans=True))):
                    mma_k32(p, part[2 * dh + eo], pf, b)
        else:
            for kt in range(2):
                pf = (tiles[2 * kt][0], tiles[2 * kt][1], tiles[2 * kt + 1][0], tiles[2 * kt + 1][1])
                for d in range(2):
                    r = ldm4_trans(p, p.add32(at, v_off[2 * ks + kt][d]))
                    mma_f16_k16_f16(p, part[2 * d], pf, (r[0], r[1]), part[2 * d])
                    mma_f16_k16_f16(p, part[2 * d + 1], pf, (r[2], r[3]), part[2 * d + 1])
        for i in range(4):
            for ri in range(2):
                for c, x in zip(ctx[i][ri], unpack_f16x2_to_f32(p, part[i][ri])):
                    p.emit(f"add.f32 {c}, {c}, {x};")
    p.emit(f"@!{more} bra L_out;")
    p.emit("bar.sync 0;")
    s = p.reg("b32")
    p.emit(f"mov.b32 {s}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {s};")
    p.emit(f"mov.b32 {base}, {after};")
    p.emit("bra L_kv;")
    p.emit("L_out:")
    for ri in range(2):
        x = f32op(p, "add.f32", tot[ri], shfl_bfly_f32(p, tot[ri], 1))
        x = f32op(p, "add.f32", x, shfl_bfly_f32(p, x, 2))
        inv = f32op(p, "rcp.approx.f32", f32op(p, "max.f32", x, "0f38800000"))  # 2^-14
        v = [pack_f32x2_to_f16x2_sm75(p, *[f32op(p, "mul.f32", y, inv) for y in ctx[i][ri]]) for i in range(4)]
        if e4:   # tiles: even / odd dims of each half; lane t holds dims 16 * half + 4t .. 4t + 3
            o = p.add64(p.add64(p_out, p.mad_wide(q_rows[ri], p.shl32(heads, 5), 0)), p.widen(p.add32(p.shl32(head, 5), t4)))
            for dh in range(2):
                a, b = v[2 * dh], v[2 * dh + 1]
                p.emit(f"@{q_ok[ri]} st.global.b32 [{o}+{dh * 16}], {cvt4(p, prmt(p, a, b, 0x5410), prmt(p, a, b, 0x7632))};")
        else:    # tile i: dims 8i + 2t, +1
            o = p.add64(p.add64(p_out, p.mad_wide(q_rows[ri], p.shl32(heads, 6), 0)), p.widen(p.add32(p.shl32(head, 6), t4)))
            for i in range(4):
                p.emit(f"@{q_ok[ri]} st.global.b32 [{o}+{i * 16}], {v[i]};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--prec", choices=("f16", "e4m3"), default="f16")
    ap.add_argument("--max-regs", type=int, default=0)
    ap.add_argument("--target", default="sm_80")
    args = ap.parse_args()
    name, src = make_global_attn_wide(KernelConfig(target=args.target), args.prec, args.max_regs or None)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
