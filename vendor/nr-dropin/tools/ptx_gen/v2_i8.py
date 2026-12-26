"""INT8 sm_75 kernels (mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32) of the opt-in path ptx_v2_k8_i8.

Quantiser, two f16x2 FMAs per channel pair (tools/ptq/i8_sim.py computes the same):
    t = sat(x * inv + 0.5), u = t * 254 + 1409  ->  the low byte of u is q in -127 .. 127
Weight order in weights_i8.bin (tools/ptq/make_i8_pack.py), so that shared memory gets plain copies:
    rows:    position 8j + 2t + i of 32 holds output 8t + 2j + i   -> a lane owns outputs 8t .. 8t + 7
    columns: 4-byte word 4q + t of 32 bytes holds channels 8t + 4q .. + 3 -> a lane quantises channels 8t .. 8t + 7
Scales: pInv[K] f16, pSw[N] f32, natural order. 256 threads, <= 64 registers, <= 16 KB shared: 4 blocks per Turing SM.
"""

import argparse

from e4m3_common import ldg4, ldm4, sts4
from mlp_f16 import pack_f32x2_to_f16x2_sm75, poly_act_f32, unpack_f16x2_to_f32
from v2_lr import _start


def _zero(p):
    r = p.regs("b32", 2)
    for x in r:
        p.emit(f"mov.b32 {x}, 0;")
    return r


def _mma(p, d, a, b):
    p.emit(f"mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {{{d[0]}, {d[1]}}}, {{{a}}}, {{{b}}}, {{{d[0]}, {d[1]}}};")


def _quant(p, x, inv):
    """4 x f16x2 (channels 8t .. 8t+7) -> 2 words of 4 INT8 (K chunk 0 and 1 of 16)."""
    u, (half, k254, bias) = [], [p.imm32(v) for v in (0x38003800, 0x5BF05BF0, 0x65816581)]   # f16x2 takes no literals
    for a, s in zip(x, inv):
        r = p.reg("b32")
        p.emit(f"fma.rn.sat.f16x2 {r}, {a}, {s}, {half};")
        p.emit(f"fma.rn.f16x2 {r}, {r}, {k254}, {bias};")
        u.append(r)
    return [_prmt(p, u[0], u[1], 0x6420), _prmt(p, u[2], u[3], 0x6420)]


def _prmt(p, a, b, sel):
    r = p.reg("b32")
    p.emit(f"prmt.b32 {r}, {a}, {b}, {sel};")
    return r


def _product(p, acc, qa, smem, const, cols):
    """acc[row half][n8 tile] += qa[row half] x tile [cols][16 B] at smem + const."""
    lane16 = p.shl32(p.and32(p.special("tid.x"), 31), 4)
    base = p.add32(smem, lane16)
    for c in range(cols // 32):
        f = ldm4(p, f"{base}+{const + 512 * c}")
        for r in range(len(acc)):
            for j in range(4):
                _mma(p, acc[r][4 * c + j], qa[r], f[j])


def _to_f32(p, d, s):
    r = p.reg("f32")
    p.emit(f"cvt.rn.f32.s32 {r}, {d};")
    p.emit(f"mul.rn.f32 {r}, {r}, {s};")
    return r


def _ldf4(p, addr, off=0):
    r = p.regs("f32", 4)
    p.emit(f"ld.global.nc.v4.f32 {{{', '.join(r)}}}, [{addr}+{off}];")
    return r


def _hidden(p, acc, sw, inv):
    """SiLU of one 32-channel hidden tile and its INT8 form. acc: 4 n8 tiles of one row half, sw: 8 f32, inv: 4 f16x2."""
    out = []
    for q in range(2):
        b = []
        for j in (2 * q, 2 * q + 1):
            iv = unpack_f16x2_to_f32(p, inv[j])
            for i in range(2):
                y = poly_act_f32(p, _to_f32(p, acc[j][i], sw[2 * j + i]))
                r = p.reg("f32")
                p.emit(f"fma.rn.sat.f32 {r}, {y}, {iv[i]}, 0f3F000000;")
                p.emit(f"fma.rn.f32 {r}, {r}, 0f437E0000, 0f4B3FFF81;")   # * 254 + 1.5 * 2^23 - 127
                w = p.reg("b32")
                p.emit(f"mov.b32 {w}, {r};")
                b.append(w)
        out.append(_prmt(p, _prmt(p, b[0], b[1], 0x40), _prmt(p, b[2], b[3], 0x40), 0x5410))
    return out


def make_gemm_i8(max_regs=64):
    """Out[M, N] = A[M, K] @ W[N, K]^T, flags 1: SiLU, 2: + Res * Gain. 64 x 64 per block (32-bit sums of 16 rows would not fit into 64 registers), 64 K per step, two 4 KB weight tiles.
    Grid: (ceil(M / 64), N / 64, 1), Block: 256. N and K multiples of 64."""
    name = "gemm_i8_k16_ptx"
    p, ptr, u, tid, lane, warp, g, t, smem = _start(name, ["pA", "pB", "pOut", "pRes", "pGain", "pInv", "pSw"], ["M", "N", "K", "flags"], 8192, 256, max_regs)
    N, K = u["N"], u["K"]
    n0 = p.shl32(p.special("ctaid.y"), 6)
    r0 = p.add32(p.mad32(p.special("ctaid.x"), 64, p.shl32(warp, 3)), g)
    rr = [r0]
    ok = [p.setp("lt.u32", r, u["M"]) for r in rr]
    t16 = p.shl32(t, 4)
    kb = p.shl32(K, 1)
    n, c = p.shr32(tid, 2), p.and32(tid, 3)
    dst = p.add32(smem, p.add32(p.shl32(c, 10), p.shl32(n, 4)))
    row, c16 = p.add32(n0, n), p.shl32(c, 4)
    acc = [[_zero(p) for _ in range(8)]]
    k = p.imm32(0)

    def load_b():   # this thread's 16 B of the 64 K tile at k, into the tile of (k / 64) & 1
        v = ldg4(p, p.add64(p.mad_wide(row, K, ptr["pB"]), p.widen(p.add32(k, c16))))
        sts4(p, p.add32(dst, p.shl32(p.and32(k, 64), 6)), v)
    load_b()
    p.emit("bar.sync 0;")
    p.emit("L_k:")   # 32 K per step, a new tile every second one
    kt = p.widen(p.mad32(k, 2, t16))
    iv = ldg4(p, p.add64(ptr["pInv"], kt))
    qa = [_quant(p, ldg4(p, p.add64(p.mad_wide(r, kb, ptr["pA"]), kt), o), iv) for r, o in zip(rr, ok)]
    tile = p.add32(smem, p.shl32(p.and32(k, 96), 6))
    for q in range(2):
        _product(p, acc, [qa[0][q]], tile, 1024 * q, 64)
    p.emit(f"add.u32 {k}, {k}, 32;")
    end = p.label("K_END")
    p.emit(f"@{p.setp('ge.u32', k, K)} bra {end};")
    p.emit(f"@{p.setp('ne.u32', p.and32(k, 32), 0)} bra L_k;")
    load_b()
    p.emit("bar.sync 0;")
    p.emit("bra L_k;")
    p.emit(f"{end}:")
    f1, f2 = p.setp("eq.u32", u["flags"], 1), p.setp("eq.u32", u["flags"], 2)
    nt = p.add32(p.shl32(n0, 1), t16)
    s_ptr = p.add64(ptr["pSw"], p.widen(p.shl32(nt, 1)))
    for r in range(len(rr)):
        done = p.label("ROW_END")
        p.emit(f"@!{ok[r]} bra {done};")
        off = p.mad_wide(rr[r], p.shl32(N, 1), p.widen(nt))
        for c32 in range(2):
            rp, gp, op = p.add64(ptr["pRes"], off), p.add64(ptr["pGain"], p.widen(nt)), p.add64(ptr["pOut"], off)
            for h in range(2):
                sw = _ldf4(p, s_ptr, 128 * c32 + 16 * h)
                y = [_to_f32(p, acc[r][4 * c32 + 2 * h + j][i], sw[2 * j + i]) for j in range(2) for i in range(2)]
                res, store = p.label("R"), p.label("P")
                p.emit(f"@{f2} bra {res};")
                p.emit(f"@!{f1} bra {store};")
                for v in y:
                    p.emit(f"mov.f32 {v}, {poly_act_f32(p, v)};")
                p.emit(f"bra {store};")
                p.emit(f"{res}:")
                rs, gn = p.regs("b32", 2), p.regs("b32", 2)
                p.emit(f"ld.global.nc.v2.b32 {{{rs[0]}, {rs[1]}}}, [{rp}+{64 * c32 + 8 * h}];")
                p.emit(f"ld.global.nc.v2.b32 {{{gn[0]}, {gn[1]}}}, [{gp}+{64 * c32 + 8 * h}];")
                for j in range(2):
                    a, b = unpack_f16x2_to_f32(p, rs[j]), unpack_f16x2_to_f32(p, gn[j])
                    for i in range(2):
                        p.emit(f"fma.rn.f32 {y[2 * j + i]}, {a[i]}, {b[i]}, {y[2 * j + i]};")
                p.emit(f"{store}:")
                w = [pack_f32x2_to_f16x2_sm75(p, y[2 * j], y[2 * j + 1]) for j in range(2)]
                p.emit(f"mov.b32 {acc[r][4 * c32 + h][0]}, {w[0]};")
                p.emit(f"mov.b32 {acc[r][4 * c32 + h][1]}, {w[1]};")
            f = acc[r][4 * c32] + acc[r][4 * c32 + 1]
            p.emit(f"st.global.v4.b32 [{op}+{64 * c32}], {{{', '.join(f)}}};")
        p.emit(f"{done}:")
    p.emit("ret;")
    return name, p.finish()


def make_expmid_i8(max_regs=64):
    """Out[m, g*32 : +32] = SiLU(In[m, :C] @ W1[g*128 : +128, :C]^T) @ Wmid[g, 32, 128]^T, hidden layer in 4 passes of 32.
    Shared: W1 of the pass [C / 16 chunks][32][16 B] (8 KB at C = 256), Wmid [8 chunks][32][16 B]. Grid: (ceil(rows / 128), C / 32, 1), Block: 256."""
    name, MID = "ffn_expmid_i8_k16_ptx", 8192
    p, ptr, u, tid, lane, warp, g, t, smem = _start(name, ["pIn", "pW1", "pWmid", "pOut", "pInv1", "pSw1", "pInv2", "pSw2"], ["rows", "C"], 12288, 256, max_regs)
    C, grp = u["C"], p.special("ctaid.y")
    rowb = p.shl32(C, 1)
    n5, c3 = p.shr32(tid, 3), p.and32(tid, 7)
    sts4(p, f"{p.add32(smem, p.add32(p.shl32(c3, 9), p.shl32(n5, 4)))}+{MID}", ldg4(p, p.add64(p.mad_wide(grp, 4096, ptr["pWmid"]), p.widen(p.shl32(tid, 4)))))
    r0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rr = [r0, p.add32(r0, 8)]
    ok = [p.setp("lt.u32", r, u["rows"]) for r in rr]
    t16 = p.shl32(t, 4)
    t16w = p.widen(t16)
    s1 = p.add64(p.mad_wide(grp, 512, ptr["pSw1"]), p.widen(p.shl32(t16, 1)))
    i2 = p.add64(p.mad_wide(grp, 256, ptr["pInv2"]), t16w)
    out = [[_zero(p) for _ in range(4)] for _ in range(2)]
    ps = p.imm32(0)
    p.emit("L_pass:")
    # W1 of the pass: 2 C chunks of 16 B, thread i takes chunks i and i + 256
    p.emit("bar.sync 0;")
    w_row = p.mad32(grp, 128, p.shl32(ps, 5))
    for i in range(2):
        idx = p.add32(tid, 256 * i)
        skip = p.label("W_SKIP")
        p.emit(f"@!{p.setp('lt.u32', idx, p.shl32(C, 1))} bra {skip};")
        v = ldg4(p, p.add64(p.mad_wide(p.add32(w_row, p.and32(idx, 31)), C, ptr["pW1"]), p.widen(p.shl32(p.shr32(idx, 5), 4))))
        sts4(p, p.add32(smem, p.shl32(idx, 4)), v)
        p.emit(f"{skip}:")
    p.emit("bar.sync 0;")
    acc = [[_zero(p) for _ in range(4)] for _ in range(2)]
    k = p.imm32(0)
    p.emit("L_k:")
    kw = p.widen(p.shl32(k, 1))
    iv = ldg4(p, p.add64(p.add64(ptr["pInv1"], t16w), kw))
    qa = [_quant(p, ldg4(p, p.add64(p.add64(p.mad_wide(r, rowb, ptr["pIn"]), t16w), kw), o), iv) for r, o in zip(rr, ok)]
    tile = p.mad32(k, 32, smem)
    for q in range(2):
        _product(p, acc, [qa[0][q], qa[1][q]], tile, 512 * q, 32)
    p.emit(f"add.u32 {k}, {k}, 32;")
    p.emit(f"@{p.setp('lt.u32', k, C)} bra L_k;")
    so, io = p.widen(p.shl32(ps, 7)), p.widen(p.shl32(ps, 6))
    sp = p.add64(s1, so)
    sw = _ldf4(p, sp) + _ldf4(p, sp, 16)
    iv2 = ldg4(p, p.add64(i2, io))
    qh = [_hidden(p, acc[r], sw, iv2) for r in range(2)]
    tile = p.mad32(ps, 1024, smem)
    for q in range(2):
        _product(p, out, [qh[0][q], qh[1][q]], tile, MID + 512 * q, 32)
    p.emit(f"add.u32 {ps}, {ps}, 1;")
    p.emit(f"@{p.setp('lt.u32', ps, 4)} bra L_pass;")
    s2 = p.add64(p.mad_wide(grp, 128, ptr["pSw2"]), p.widen(p.shl32(t16, 1)))
    sw = _ldf4(p, s2) + _ldf4(p, s2, 16)
    for r in range(2):
        w = [pack_f32x2_to_f16x2_sm75(p, _to_f32(p, out[r][j][0], sw[2 * j]), _to_f32(p, out[r][j][1], sw[2 * j + 1])) for j in range(4)]
        o = p.add64(p.mad_wide(rr[r], rowb, ptr["pOut"]), p.widen(p.add32(p.shl32(grp, 6), t16)))
        p.emit(f"@{ok[r]} st.global.v4.b32 [{o}], {{{', '.join(w)}}};")
    p.emit("ret;")
    return name, p.finish()


def make_split_l4_i8(max_regs=64):
    """Out[m, g, 0:64] = SiLU(In[m, g, 0:64] @ W1[g, 256, 64]^T) @ W2[g, 64, 256]^T, hidden layer in 8 passes of 32, 8 rows per warp.
    In == Out is allowed. Shared: W1 [4 chunks][32][16 B] and W2 [2 chunks][64][16 B] of the pass. Grid: (ceil(rows / 64), groups, 1), Block: 256."""
    name, W2 = "mlp_split_l4_i8_k16_ptx", 2048
    p, ptr, u, tid, lane, warp, g, t, smem = _start(name, ["pIn", "pW1", "pW2", "pOut", "pInv1", "pSw1", "pInv2", "pSw2"], ["rows", "groups"], 4096, 256, max_regs)
    grp = p.special("ctaid.y")
    t16 = p.shl32(t, 4)
    row = p.add32(p.mad32(p.special("ctaid.x"), 64, p.shl32(warp, 3)), g)
    ok = p.setp("lt.u32", row, u["rows"])
    io = p.add64(p.mad_wide(row, p.shl32(u["groups"], 7), 0), p.widen(p.add32(p.shl32(grp, 7), t16)))
    out = [[_zero(p) for _ in range(8)]]
    ps = p.imm32(0)
    p.emit("L_pass:")
    # threads 0..127: W1 chunk [row 0..31][4], threads 128..255: W2 chunk [row 0..63][2]
    is2, c = p.setp("ge.u32", tid, 128), p.and32(tid, 127)
    o1 = p.mad32(ps, 2048, p.shl32(c, 4))
    o2 = p.mad32(ps, 32, p.mad32(p.shr32(c, 1), 256, p.shl32(p.and32(c, 1), 4)))
    src = p.reg("b64")
    p.emit(f"selp.b64 {src}, {ptr['pW2']}, {ptr['pW1']}, {is2};")
    v = ldg4(p, p.add64(p.mad_wide(grp, 16384, src), p.widen(p.selp32(is2, o2, o1))))
    d1 = p.add32(p.shl32(p.and32(c, 3), 9), p.shl32(p.shr32(c, 2), 4))
    d2 = p.add32(p.add32(p.shl32(p.and32(c, 1), 10), p.shl32(p.shr32(c, 1), 4)), W2)
    p.emit("bar.sync 0;")
    sts4(p, p.add32(smem, p.selp32(is2, d2, d1)), v)
    p.emit("bar.sync 0;")
    acc = [[_zero(p) for _ in range(4)]]
    i1 = p.add64(p.mad_wide(grp, 128, ptr["pInv1"]), p.widen(t16))
    for h in range(2):
        qa = _quant(p, ldg4(p, p.add64(ptr["pIn"], io), ok, 64 * h), ldg4(p, i1, None, 64 * h))
        for q in range(2):
            _product(p, acc, [qa[q]], smem, 512 * (2 * h + q), 32)
    s1 = p.add64(p.mad_wide(grp, 1024, ptr["pSw1"]), p.widen(p.mad32(ps, 128, p.shl32(t16, 1))))
    i2 = p.add64(p.mad_wide(grp, 512, ptr["pInv2"]), p.widen(p.mad32(ps, 64, t16)))
    qh = _hidden(p, acc[0], _ldf4(p, s1) + _ldf4(p, s1, 16), ldg4(p, i2))
    for q in range(2):
        _product(p, out, [qh[q]], smem, W2 + 1024 * q, 64)
    p.emit(f"add.u32 {ps}, {ps}, 1;")
    p.emit(f"@{p.setp('lt.u32', ps, 8)} bra L_pass;")
    s2 = p.add64(p.mad_wide(grp, 256, ptr["pSw2"]), p.widen(p.shl32(t16, 1)))
    o = p.add64(ptr["pOut"], io)
    for h in range(2):
        sw = _ldf4(p, s2, 128 * h) + _ldf4(p, s2, 128 * h + 16)
        w = [pack_f32x2_to_f16x2_sm75(p, _to_f32(p, out[0][4 * h + j][0], sw[2 * j]), _to_f32(p, out[0][4 * h + j][1], sw[2 * j + 1])) for j in range(4)]
        p.emit(f"@{ok} st.global.v4.b32 [{o}+{64 * h}], {{{', '.join(w)}}};")
    p.emit("ret;")
    return name, p.finish()


VARIANTS = {"gemm": make_gemm_i8, "expmid": make_expmid_i8, "split_l4": make_split_l4_i8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    args = ap.parse_args()
    name, src = VARIANTS[args.variant]()
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
