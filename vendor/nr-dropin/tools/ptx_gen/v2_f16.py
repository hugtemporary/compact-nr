"""V2 fused kernels: FP16 matmuls with FP16 accumulate, m16n8k16 (sm_80) or m16n8k8 (sm_75).

  ffn_c32_<src>_f16_k<k>_ptx : C = 32 FFN with its input stage: std, lift, pool (2x2 average) or up (upsample + skip)
  ffn_expmid_f16_k<k>_ptx    : fused expand (C -> 4C) + SiLU + grouped mid (128 -> 32 per group), C = 64..256
  mlp_split_l4_f16_k<k>_f16acc_ptx : grouped 64 -> 256 -> SiLU -> 64 expert MLP of level 4
  dwconv3x3_f16x2_ptx        : depthwise 3x3 on CUDA cores (fma.f16x2), any C (multiple of 8)
  dwconv3x3_toep_f16_k16_ptx : the same as a row-Toeplitz MMA (K = 3 rows x 10 pixels), benchmark partner

K layout of a 32-wide fragment: word q (0..3) of lane t holds K positions 8q + 2t, 8q + 2t + 1.
  handoff   : C tile ni becomes word q = ni, so K is in natural channel order
  load_a    : lane t loads channels 8t..8t+7 with one 16 B access, word q = channels 8t + 2q, +1 ("kword" weight order)
"""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import mma_f16_f16, mma_f16_k16_f16, pack_f32x2_to_f16x2_sm75, poly_act_f32, swizzle_chunk, unpack_f16x2_to_f32
from e4m3_common import and_pred, fma_f16x2, ldg4, ldm4, out_row_perm, row32_off, silu_f16x2, store_kword_perm, sts4, zero2


def _bin(p, op, a, b):
    r = p.reg("b32")
    p.emit(f"{op}.rn.f16x2 {r}, {a}, {b};")
    return r


def _const(p, v):
    r = p.reg("b32")
    p.emit(f"mov.b32 {r}, {v};")
    return r


def mma32(p, k, d, a, b):
    """d += A[16 x 32] @ B[8 x 32]^T; a[row half][q], b[q]."""
    for q in range(0, 4, 2):
        if k == 16:
            mma_f16_k16_f16(p, d, (a[0][q], a[1][q], a[0][q + 1], a[1][q + 1]), (b[q], b[q + 1]), d)
        else:
            mma_f16_f16(p, d, (a[0][q], a[1][q]), b[q], d)
            mma_f16_f16(p, d, (a[0][q + 1], a[1][q + 1]), b[q + 1], d)


def _silu(p, cfg):
    if cfg.target != "sm_75":
        return silu_f16x2(p)

    def act(x):  # no f16x2 min / max on sm_75
        a, b = unpack_f16x2_to_f32(p, x)
        return pack_f32x2_to_f16x2_sm75(p, poly_act_f32(p, a), poly_act_f32(p, b))
    return act


def silu_sat(p):
    """The FFN activation on f16x2 for sm_75, which has no f16x2 min / max / abs: s = saturate(|x| / 4) = min(|x|, 4) / 4 is exact,
    and x * poly(clamp(x)) = x * (sign(x) * s * (16 a s + 4 b) + c)."""
    k = [_const(p, v) for v in (0x34003400, 0xBB28BB28, 0x3F283F28, 0x3B283B28)]   # 1/4, 16 a, 4 b, c

    def act(x):
        s = p.reg("b32")
        p.emit(f"mul.rn.sat.f16x2 {s}, {p.and32(x, '0x7FFF7FFF')}, {k[0]};")
        u = p.or32(s, p.and32(x, "0x80008000"))
        return _bin(p, "mul", x, fma_f16x2(p, u, fma_f16x2(p, s, k[1], k[2]), k[3]))
    return act


def _swz(p, row, chunk):
    return p.mad32(swizzle_chunk(p, row, chunk), 16, p.shl32(row, 6))


def _store_kword(p, v, chunk, base, row):
    for q in range(4):
        p.emit(f"st.shared.b32 [{p.add32(p.add32(base, _swz(p, row, p.imm32(q))), p.shl32(chunk, 2))}], {v[q]};")


def _handoff(tiles):
    return [[tiles[ni][ri] for ni in range(4)] for ri in range(2)]


class _B:
    """B fragments of two neighbouring n8 tiles from a [rows][32 FP16] shared tile."""

    def __init__(self, p, smem, lane):
        self.p = p
        n, c = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
        self.off = [[p.add32(smem, _swz(p, p.add32(n, 16 * i), p.add32(c, 2 * h))) for h in range(2)] for i in range(2)]

    def pair(self, i, base):
        lo, hi = ldm4(self.p, f"{self.off[i][0]}+{base}"), ldm4(self.p, f"{self.off[i][1]}+{base}")
        return (lo[0], lo[1], hi[0], hi[1]), (lo[2], lo[3], hi[2], hi[3])


def short_features(p, w, ok, is_t, ctrl):
    """The two f16x2 feature words (channels 4t .. 4t+3) of lane t from the 16-byte pixels of preprocess_v1.comp:
    noise xy | noise z, previous r | previous gb (all FP16) | the 8-bit colour. is_t: predicates t == 0, 1, 2; ctrl: channels 10 .. 15."""
    c = []
    for i in range(3):   # (colour - 0.5) / 8, computed like the shader does it for the long form
        u, f, h = p.reg("b32"), p.reg("f32"), p.reg("b16")
        p.emit(f"bfe.u32 {u}, {w[3]}, {8 * i}, 8;")
        p.emit(f"cvt.rn.f32.u32 {f}, {u};")
        p.emit(f"mul.rn.f32 {f}, {f}, 0f3B808081;")
        p.emit(f"add.rn.f32 {f}, {f}, 0fBF000000;")
        p.emit(f"mul.rn.f32 {f}, {f}, 0f3E000000;")
        p.emit(f"cvt.rn.f16.f32 {h}, {f};")
        c.append(h)
    rg, br, zr = p.reg("b32"), p.reg("b32"), [p.reg("b16"), p.reg("b16")]
    p.emit(f"mov.b32 {rg}, {{{c[0]}, {c[1]}}};")
    p.emit(f"mov.b32 {{{zr[0]}, {zr[1]}}}, {w[1]};")
    p.emit(f"mov.b32 {br}, {{{c[2]}, {zr[1]}}};")
    z1 = p.or32(p.and32(w[1], 0xFFFF), 0x3C000000)
    # noise xyz, 1 | colour rgb, previous r | previous gb, control 0, 1 | control 2 .. 5
    lo = p.selp32(is_t[0], w[0], p.selp32(is_t[1], rg, p.selp32(is_t[2], w[2], ctrl[1])))
    hi = p.selp32(is_t[0], z1, p.selp32(is_t[1], br, p.selp32(is_t[2], ctrl[0], ctrl[2])))
    return p.selp32(ok, lo, 0), p.selp32(ok, hi, 0)


def up_pair_xy(p, row, width):
    """Upsampler rows are eight pixels apart. Padded widths are at least 8."""
    y = p.reg("b32")
    p.emit(f"div.u32 {y}, {row}, {width};")
    x = p.sub32(row, p.mul32(y, width))
    next_x = p.add32(x, 8)
    wrap = p.setp("ge.u32", next_x, width)
    return [(y, x), (p.add32(y, p.selp32(wrap, 1, 0)), p.selp32(wrap, p.sub32(next_x, width), next_x))]


def make_ffn_c32_v2(cfg: KernelConfig, source="std", k=16, rounds=4, max_regs=None, hold_gains=True, folded=False,
                    paired_xy=False, prefetch_w2=False):   # False: reload all gains per row step, "skip": reload only pGain
    """Params: (u64 pX, pSkip, pInGain, pSkipGain, pLift, pW1, pW2, pGain, pOut, u32 rows, u32 W, u32 useInGain)
    folded (lift only): X has the short features, pW1 is W1 @ Lift [128][16] (exact except for FP16 rounding, half the products),
    and three u32 with the constant channels 10 .. 15 follow.
    Out [rows, 32]; rows = W * H of the output. Grid: (ceil(rows / (128 * rounds)), 1, 1), Block: 256."""
    assert (k == 8) == (cfg.target == "sm_75")
    assert source == "lift" or not folded
    name = f"ffn_c32_{source}{'_folded' if folded else ''}_f16_k{k}_ptx"
    W2 = 8192
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pX", "pSkip", "pInGain", "pSkipGain", "pLift", "pW1", "pW2", "pGain", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", n) for n in ("rows", "W", "useInGain") + (("c01", "c23", "c45") if folded else ())],
            16384, 256, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    rows, W = p.load_param_u32("rows"), p.load_param_u32("W")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    smem = p.shared_addr(p.imm32(0))
    t16w = p.widen(p.shl32(t, 4))
    for i in range(2):
        idx = p.add32(tid, 256 * i)
        src = p.widen(p.shl32(idx, 4))
        if not folded:
            _store_kword(p, ldg4(p, p.add64(ptr["pW1"], src)), p.and32(idx, 3), smem, p.shr32(idx, 2))
        elif i == 0:
            row = p.shr32(idx, 1)
            store_kword_perm(p, ldg4(p, p.add64(ptr["pW1"], src)), p.and32(idx, 1), lambda ch: p.add32(smem, row32_off(p, row, ch)))
        c2 = p.and32(idx, 15)   # W2 [32 out][128 hidden] -> 4 tiles [32][32]
        d = p.add32(p.shl32(p.shr32(c2, 2), 11), _swz(p, out_row_perm(p, p.shr32(idx, 4)), p.and32(c2, 3)))
        sts4(p, f"{p.add32(smem, d)}+{W2}", ldg4(p, p.add64(ptr["pW2"], src)))
    load_gain = lambda n: ldg4(p, p.add64(ptr[n], t16w))
    gain = load_gain("pGain") if hold_gains is True else None
    if source == "up":
        use_ig = p.setp("ne.u32", p.load_param_u32("useInGain"), 0)

        def load_in_gain():
            one = _const(p, 0x3C003C00)
            v = [p.reg("b32") for _ in range(4)]
            for r in v:
                p.emit(f"mov.b32 {r}, {one};")
            p.emit(f"@{use_ig} ld.global.nc.v4.b32 {{{', '.join(v)}}}, [{p.add64(ptr['pInGain'], t16w)}];")
            return v
        ig, sg = (load_in_gain(), load_gain("pSkipGain")) if hold_gains else (None, None)
        kw = [_const(p, v) for v in (0x38803880, 0x32003200, 0x2C002C00)]
        H = p.reg("b32")
        p.emit(f"div.u32 {H}, {rows}, {W};")
        in_w = p.shr32(W, 1)
        last = (p.sub32(p.shr32(H, 1), 1), p.sub32(in_w, 1))
    elif source == "pool":
        quarter, in_w2 = _const(p, 0x34003400), p.shl32(W, 1)
    elif source == "lift":
        lb = []
        for ni in range(4):   # Lift [32, 16]: K position 2t+b = channel 4t+b, 8+2t+b = channel 4t+2+b
            c = p.add32(p.add32(p.shl32(p.shr32(g, 1), 3), p.and32(g, 1)), 2 * ni)
            lo, hi = p.reg("b32"), p.reg("b32")
            p.emit(f"ld.global.nc.v2.b32 {{{lo}, {hi}}}, [{p.add64(ptr['pLift'], p.widen(p.add32(p.shl32(c, 5), p.shl32(t, 3))))}];")
            lb.append((lo, hi))
        if folded:
            ctrl, is_t = [p.load_param_u32(n) for n in ("c01", "c23", "c45")], [p.setp("eq.u32", t, i) for i in range(3)]
            n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
            b16 = [p.add32(smem, row32_off(p, p.add32(n_in, 16 * i), n_ch)) for i in range(2)]
    p.emit("bar.sync 0;")

    B = _B(p, smem, lane)
    silu = _silu(p, cfg)
    row = p.add32(p.mad32(p.special("ctaid.x"), 128 * rounds, p.shl32(warp, 4)), g)
    end = p.mad32(p.special("ctaid.x"), 128 * rounds, 128 * rounds)
    p.emit("L_row:")
    rr = [row, p.add32(row, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]

    xy = up_pair_xy(p, row, W) if source == "up" and paired_xy else None

    def load_x(r, o, ri):
        if source == "std":
            return ldg4(p, p.add64(p.add64(ptr["pX"], p.mad_wide(r, 64, 0)), t16w), o)
        if xy is not None:
            y, x = xy[ri]
        else:
            y = p.reg("b32")
            p.emit(f"div.u32 {y}, {r}, {W};")
            x = p.sub32(r, p.mul32(y, W))
        if source == "pool":
            a = p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(p.shl32(y, 1), in_w2, p.shl32(x, 1)), 64, 0)), t16w)
            b = p.add64(a, p.mad_wide(in_w2, 64, 0))
            s = [ldg4(p, a, o), ldg4(p, a, o, 64), ldg4(p, b, o), ldg4(p, b, o, 64)]
            return [_bin(p, "mul", _bin(p, "add", _bin(p, "add", s[0][i], s[1][i]), _bin(p, "add", s[2][i], s[3][i])), quarter)
                    for i in range(4)]
        nf = []
        for v, l in ((y, last[0]), (x, last[1])):
            nv, fv = p.shr32(v, 1), p.reg("b32")
            p.emit(f"max.s32 {fv}, {p.sub32(p.add32(nv, p.shl32(p.and32(v, 1), 1)), 1)}, 0;")
            p.emit(f"min.s32 {fv}, {fv}, {l};")
            nf.append((nv, fv))
        s = [ldg4(p, p.add64(p.add64(ptr["pX"], p.mad_wide(p.mad32(yy, in_w, xx), 64, 0)), t16w), o)
             for yy in nf[0] for xx in nf[1]]
        sk = ldg4(p, p.add64(p.add64(ptr["pSkip"], p.mad_wide(r, 64, 0)), t16w), o)
        ig_, sg_ = (ig, sg) if hold_gains else (load_in_gain(), load_gain("pSkipGain"))
        out = []
        for i in range(4):
            u = fma_f16x2(p, s[3][i], kw[2], fma_f16x2(p, _bin(p, "add", s[1][i], s[2][i]), kw[1], _bin(p, "mul", s[0][i], kw[0])))
            out.append(fma_f16x2(p, u, ig_[i], _bin(p, "mul", sk[i], sg_[i])))
        return out

    if source == "lift":
        f = []
        for r, o in zip(rr, ok):
            if folded:
                f.append(short_features(p, ldg4(p, p.add64(ptr["pX"], p.mad_wide(r, 16, 0)), o), o, is_t, ctrl))
                continue
            lo, hi = p.imm32(0), p.imm32(0)
            p.emit(f"@{o} ld.global.nc.v2.b32 {{{lo}, {hi}}}, "
                   f"[{p.add64(p.add64(ptr['pX'], p.mad_wide(r, 32, 0)), p.widen(p.shl32(t, 3)))}];")
            f.append((lo, hi))
        x = [zero2(p) for _ in range(4)]
        for ni in range(4):
            if k == 16:
                mma_f16_k16_f16(p, x[ni], (f[0][0], f[1][0], f[0][1], f[1][1]), lb[ni], x[ni])
            else:
                mma_f16_f16(p, x[ni], (f[0][0], f[1][0]), lb[ni][0], x[ni])
                mma_f16_f16(p, x[ni], (f[0][1], f[1][1]), lb[ni][1], x[ni])
        xw = _handoff(x)   # channels 8t + 2ni: already in load_a order
    else:
        xw = [load_x(r, o, ri) for ri, (r, o) in enumerate(zip(rr, ok))]
    out = [zero2(p) for _ in range(4)]
    for sub in range(4):
        h = [zero2(p) for _ in range(4)]
        for i in range(2):
            if folded:
                b = ldm4(p, f"{b16[i]}+{sub * 1024}")
                for j in range(2):
                    if k == 16:
                        mma_f16_k16_f16(p, h[2 * i + j], (f[0][0], f[1][0], f[0][1], f[1][1]), b[2 * j:2 * j + 2], h[2 * i + j])
                    else:
                        mma_f16_f16(p, h[2 * i + j], (f[0][0], f[1][0]), b[2 * j], h[2 * i + j])
                        mma_f16_f16(p, h[2 * i + j], (f[0][1], f[1][1]), b[2 * j + 1], h[2 * i + j])
                continue
            b0, b1 = B.pair(i, sub * 2048)
            mma32(p, k, h[2 * i], xw, b0)
            mma32(p, k, h[2 * i + 1], xw, b1)
        # Optionally issue the shared-memory matrix reads before the activation.
        ahead = [B.pair(i, W2 + sub * 2048) for i in range(2)] if prefetch_w2 else None
        ha = _handoff([[silu(v) for v in tile] for tile in h])
        for i in range(2):
            b0, b1 = ahead[i] if ahead else B.pair(i, W2 + sub * 2048)
            mma32(p, k, out[2 * i], ha, b0)
            mma32(p, k, out[2 * i + 1], ha, b1)
    gain = gain or load_gain("pGain")
    for ri in range(2):
        v = [fma_f16x2(p, xw[ri][ni], gain[ni], out[ni][ri]) for ni in range(4)]
        p.emit(f"@{ok[ri]} st.global.v4.b32 [{p.add64(p.add64(ptr['pOut'], p.mad_wide(rr[ri], 64, 0)), t16w)}], {{{', '.join(v)}}};")
    p.emit(f"add.u32 {row}, {row}, 128;")
    p.emit(f"@{p.setp('lt.u32', row, end)} bra L_row;")
    p.emit("ret;")
    return name, p.finish()


def make_ffn_expmid_v2(cfg: KernelConfig, k=16, max_regs=None, fold=False):
    """Out[m, g*32 : +32] = SiLU(In[m, :C] @ W1[g*128 : +128, :C]^T) @ Wmid[g, 32, 128]^T.
    Params: (u64 pIn, pW1, pWmid, pOut, u32 rows, u32 C); Grid: (ceil(rows / 128), C / 32, 1), Block: 256.
    fold: one more parameter (u32 K, a multiple of 32): In is [rows][K] and W1 [4 C][K], K not C (W1 = expand * down, on the operand of the
    down linear)."""
    assert (k == 8) == (cfg.target == "sm_75")
    name = f"ffn_expmid_fold_f16_k{k}_ptx" if fold else f"ffn_expmid_f16_k{k}_ptx"
    BT, MID = 8192, 16384          # W1 tile: 128 rows x 32 K
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pIn", "pW1", "pWmid", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "rows"), ("u32", "C")] + ([("u32", "K")] if fold else []), MID + 8192, 256, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    rows, C = p.load_param_u32("rows"), p.load_param_u32("C")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    grp = p.special("ctaid.y")
    smem = p.shared_addr(p.imm32(0))
    t16w = p.widen(p.shl32(t, 4))
    rowb = p.shl32(C, 1)
    K = p.load_param_u32("K") if fold else C
    colb = p.shl32(K, 1) if fold else rowb
    row0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rr = [row0, p.add32(row0, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]
    a_base = [p.add64(p.add64(ptr["pIn"], p.mad_wide(r, colb, 0)), t16w) for r in rr]
    for i in range(2):   # mid [32 out][128 hidden] -> 4 tiles
        idx = p.add32(tid, 256 * i)
        c2 = p.and32(idx, 15)
        d = p.add32(p.shl32(p.shr32(c2, 2), 11), _swz(p, out_row_perm(p, p.shr32(idx, 4)), p.and32(c2, 3)))
        src = p.add64(p.add64(ptr["pWmid"], p.mad_wide(grp, 8192, 0)), p.widen(p.shl32(idx, 4)))
        sts4(p, f"{p.add32(smem, d)}+{MID}", ldg4(p, src))
    ch = p.and32(tid, 3)
    w_rows = [p.shr32(tid, 2), p.add32(p.shr32(tid, 2), 64)]
    w1g = p.add64(p.add64(ptr["pW1"], p.mad_wide(p.shl32(grp, 7), colb, 0)), p.widen(p.shl32(ch, 4)))
    w_src = [p.add64(w1g, p.mad_wide(r, colb, 0)) for r in w_rows]

    def stage(kreg, dst):
        kb = p.widen(p.shl32(kreg, 1))
        for r, s in zip(w_rows, w_src):
            _store_kword(p, ldg4(p, p.add64(s, kb)), ch, dst, r)

    cur, nxt, kk = p.reg("b32"), p.reg("b32"), p.imm32(0)
    p.emit(f"mov.b32 {cur}, {smem};")
    p.emit(f"add.u32 {nxt}, {smem}, {BT};")
    stage(kk, cur)
    p.emit("bar.sync 0;")
    rel = _B(p, p.imm32(0), lane)
    acc = [zero2(p) for _ in range(16)]
    p.emit("L_k:")
    kn = p.add32(kk, 32)
    more = p.setp("lt.u32", kn, K)
    p.emit(f"@!{more} bra L_nopre;")
    stage(kn, nxt)
    p.emit("L_nopre:")
    kb = p.widen(p.shl32(kk, 1))
    a = [ldg4(p, p.add64(b, kb), o) for b, o in zip(a_base, ok)]
    for np_ in range(8):
        o = [p.add32(cur, x) for x in rel.off[np_ & 1]]
        lo, hi = (ldm4(p, f"{x}+{(np_ >> 1) * 2048}") for x in o)
        mma32(p, k, acc[2 * np_], a, (lo[0], lo[1], hi[0], hi[1]))
        mma32(p, k, acc[2 * np_ + 1], a, (lo[2], lo[3], hi[2], hi[3]))
    p.emit(f"@!{more} bra L_mid;")
    p.emit("bar.sync 0;")
    s = p.reg("b32")
    p.emit(f"mov.b32 {s}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {s};")
    p.emit(f"mov.b32 {kk}, {kn};")
    p.emit("bra L_k;")
    p.emit("L_mid:")
    B, silu = _B(p, smem, lane), _silu(p, cfg)
    out = [zero2(p) for _ in range(4)]
    for sub in range(4):
        ha = _handoff([[silu(acc[sub * 4 + ni][ri]) for ri in range(2)] for ni in range(4)])
        for i in range(2):
            b0, b1 = B.pair(i, MID + sub * 2048)
            mma32(p, k, out[2 * i], ha, b0)
            mma32(p, k, out[2 * i + 1], ha, b1)
    for ri in range(2):
        o = p.add64(p.add64(ptr["pOut"], p.mad_wide(rr[ri], rowb, 0)), p.widen(p.add32(p.shl32(grp, 6), p.shl32(t, 4))))
        p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}], {{{', '.join(out[ni][ri] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def make_split_l4_v2(cfg: KernelConfig, k=16, max_regs=None):
    """Out[m, g, 0:64] = SiLU(In[m, g, 0:64] @ W1[g, 256, 64]^T) @ W2[g, 64, 256]^T; In == Out is allowed.
    The 256 hidden channels are streamed in 4 chunks of 64 with a double-buffered pair of weight tiles.
    Params: (u64 pIn, pW1, pW2, pOut, u32 rows, u32 groups); Grid: (ceil(rows / 128), groups, 1), Block: 256."""
    assert (k == 8) == (cfg.target == "sm_75")
    name = f"mlp_split_l4_f16_k{k}_f16acc_ptx"
    BUF, HALF, W2 = 16384, 4096, 8192   # per buffer: W1 [2 K halves][64 hidden][32], W2 [2 K halves][64 out][32]
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pIn", "pW1", "pW2", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "rows"), ("u32", "groups")], 2 * BUF, 256, max_regs=max_regs)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    rows, groups = p.load_param_u32("rows"), p.load_param_u32("groups")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    grp = p.special("ctaid.y")
    smem = p.shared_addr(p.imm32(0))
    rowb = p.shl32(groups, 7)
    col = p.widen(p.add32(p.shl32(grp, 7), p.shl32(t, 4)))
    row0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rr = [row0, p.add32(row0, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]
    a_base = [p.add64(p.add64(ptr["pIn"], p.mad_wide(r, rowb, 0)), col) for r in rr]
    a = [[ldg4(p, b, o, 64 * h) for b, o in zip(a_base, ok)] for h in range(2)]
    # 1024 chunks of 16 B per buffer = 4 per thread: 2 of W1, 2 of W2
    idx = [p.add32(tid, 256 * i) for i in range(2)]
    ch = p.and32(tid, 3)
    half = p.shl32(p.and32(p.shr32(tid, 2), 1), 12)
    row = [p.shr32(i, 3) for i in idx]
    c16 = p.shl32(p.and32(tid, 7), 4)
    w1g, w2g = p.mad_wide(grp, 32768, ptr["pW1"]), p.mad_wide(grp, 32768, ptr["pW2"])
    s1 = [p.add64(w1g, p.widen(p.add32(p.shl32(r, 7), c16))) for r in row]
    s2 = [p.add64(w2g, p.widen(p.add32(p.shl32(r, 9), c16))) for r in row]
    d1 = p.add32(smem, half)
    d2 = [p.add32(d1, _swz(p, out_row_perm(p, r), ch)) for r in row]

    def stage(hc, buf):
        base = p.add32(d1, buf * BUF)
        for i in range(2):
            _store_kword(p, ldg4(p, s1[i], None, hc * 64 * 128), ch, base, row[i])
            sts4(p, f"{d2[i]}+{buf * BUF + W2}", ldg4(p, s2[i], None, hc * 128))

    stage(0, 0)
    p.emit("bar.sync 0;")
    B, silu = _B(p, smem, lane), _silu(p, cfg)
    out = [zero2(p) for _ in range(8)]

    def product(d, frag, base):
        for h in range(2):
            for i in range(4):
                b0, b1 = B.pair(i & 1, base + h * HALF + (i >> 1) * 2048)
                mma32(p, k, d[2 * i], frag[h], b0)
                mma32(p, k, d[2 * i + 1], frag[h], b1)

    for hc in range(4):
        buf = (hc & 1) * BUF
        if hc < 3:
            stage(hc + 1, (hc + 1) & 1)
        hid = [zero2(p) for _ in range(8)]
        product(hid, a, buf)
        hid = [[silu(v) for v in tile] for tile in hid]
        product(out, [_handoff(hid[:4]), _handoff(hid[4:])], buf + W2)
        if hc < 3:
            p.emit("bar.sync 0;")
    for ri in range(2):
        o = p.add64(p.add64(ptr["pOut"], p.mad_wide(rr[ri], rowb, 0)), col)
        for h in range(2):
            p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}+{64 * h}], {{{', '.join(out[4 * h + ni][ri] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def make_dwconv3x3_f16x2(cfg: KernelConfig, max_regs=None, rows=False):
    """Params: (u64 pIn, pW, pOut, u32 W, u32 H, u32 C); W [C, 1, 3, 3]. One thread = one pixel x 8 channels.
    Grid: (ceil(W * H * C / 2048), 1, 1), Block: 256. sm_75.
    rows: two more parameters (u32 row0, row1): the launch computes the output rows [row0, row1) of the field, whose taps read
    the rows around them; Grid: (ceil(W * (row1 - row0) * C / 2048), 1, 1)."""
    name = "dwconv3x3_f16x2_rows_ptx" if rows else "dwconv3x3_f16x2_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    p.entry(name, [("u64", n) for n in ("pIn", "pW", "pOut")] + [("u32", n) for n in ("W", "H", "C") + (("row0", "row1") if rows else ())], 0, 256, max_regs=max_regs)
    p_in, p_w, p_out = (p.load_param_u64(n) for n in ("pIn", "pW", "pOut"))
    W, H, C = (p.load_param_u32(n) for n in ("W", "H", "C"))
    row0, row1 = (p.load_param_u32("row0"), p.load_param_u32("row1")) if rows else (None, None)
    idx = p.mad32(p.special("ctaid.x"), 256, p.special("tid.x"))
    c8, px, y = p.shr32(C, 3), p.reg("b32"), p.reg("b32")
    if rows:
        idx = p.add32(idx, p.mul32(p.mul32(row0, W), c8))
    p.emit(f"div.u32 {px}, {idx}, {c8};")
    ch = p.shl32(p.sub32(idx, p.mul32(px, c8)), 3)
    p.emit(f"@{p.setp('ge.u32', px, p.mul32(W, row1 or H))} ret;")
    p.emit(f"div.u32 {y}, {px}, {W};")
    x = p.sub32(px, p.mul32(y, W))
    pix_b, chw = p.shl32(C, 1), p.widen(p.shl32(ch, 1))
    # weights of the 8 channels: 8 x 9 FP16 = 144 B, regrouped into f16x2 pairs per tap
    wb = p.add64(p_w, p.mad_wide(ch, 18, 0))
    raw = []
    for i in range(9):
        raw += ldg4(p, wb, None, 16 * i)
    half = []
    for r in raw:
        lo, hi = p.reg("b16"), p.reg("b16")
        p.emit(f"mov.b32 {{{lo}, {hi}}}, {r};")
        half += [lo, hi]
    acc = [p.imm32(0) for _ in range(4)]
    for ky in range(3):
        iy = p.add32(y, ky - 1)
        y_ok = p.setp("lt.u32", iy, H)
        for kx in range(3):
            ix = p.add32(x, kx - 1)
            o = and_pred(p, y_ok, p.setp("lt.u32", ix, W))
            v = ldg4(p, p.add64(p.add64(p_in, p.mad_wide(p.mad32(iy, W, ix), pix_b, 0)), chw), o)
            for i in range(4):
                w = p.reg("b32")
                p.emit(f"mov.b32 {w}, {{{half[2 * i * 9 + ky * 3 + kx]}, {half[(2 * i + 1) * 9 + ky * 3 + kx]}}};")
                p.emit(f"fma.rn.f16x2 {acc[i]}, {v[i]}, {w}, {acc[i]};")
    p.emit(f"st.global.v4.b32 [{p.add64(p.add64(p_out, p.mad_wide(px, pix_b, 0)), chw)}], {{{', '.join(acc)}}};")
    p.emit("ret;")
    return name, p.finish()


TW, TH, TPAD = 32, 16, 18
T_CH = 72                         # 34 pixels x FP16 + 4 B
T_ROW = 32 * T_CH + 8


def toeplitz_fragment_f16(w9, lane):
    """4 f16x2 words (as 8 values) of B[n][32]: q < 3 -> row q, pixels 2t, 2t+1; q = 3 -> pixels 8, 9 of row t (t < 3)."""
    n, t = lane >> 2, lane & 3

    def at(ky, px):
        kx = px - n
        return w9[ky * 3 + kx] if 0 <= kx < 3 else 0.0
    v = [at(q, 2 * t + b) for q in range(3) for b in range(2)]
    return v + ([at(t, 8), at(t, 9)] if t < 3 else [0.0, 0.0])


def make_dwconv3x3_toep_f16(cfg: KernelConfig, max_regs=None):
    """Row-Toeplitz MMA (16 x 8 pixels of one channel per K = 32 product). sm_80, k16.
    Params: (u64 pIn, pToep [C][32 lanes][16 B], pOut, u32 W, u32 H, u32 C); Grid: (ceil(W/32), ceil(H/16), C/32), 128 threads."""
    name = "dwconv3x3_toep_f16_k16_ptx"
    p = Ptx(target=cfg.target, version=cfg.version)
    p.entry(name, [("u64", n) for n in ("pIn", "pToep", "pOut")] + [("u32", n) for n in ("W", "H", "C")], TPAD * T_ROW, 128, max_regs=max_regs)
    p_in, p_toep, p_out = (p.load_param_u64(n) for n in ("pIn", "pToep", "pOut"))
    W, H, C = (p.load_param_u32(n) for n in ("W", "H", "C"))
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    tx, ty, cz = p.shl32(p.special("ctaid.x"), 5), p.shl32(p.special("ctaid.y"), 4), p.special("ctaid.z")
    smem = p.shared_addr(p.imm32(0))
    pix_b, grp_b = p.shl32(C, 1), p.widen(p.shl32(cz, 6))
    in_g, out_g = p.add64(p_in, grp_b), p.add64(p_out, grp_b)
    task = p.reg("b32")          # pack: 2 pixels x 8 channels per task -> 8 f16x2 words (x, x+1)
    p.emit(f"mov.b32 {task}, {tid};")
    p.emit("L_pack:")
    pr, vy, vx = p.shr32(task, 2), p.reg("b32"), p.reg("b32")
    p.emit(f"div.u32 {vy}, {pr}, 17;")
    p.emit(f"rem.u32 {vx}, {pr}, 17;")
    cg = p.and32(task, 3)
    iy = p.sub32(p.add32(ty, vy), 1)
    y_ok = p.setp("lt.u32", iy, H)
    e = []
    for j in range(2):
        ix = p.sub32(p.add32(p.add32(tx, p.shl32(vx, 1)), j), 1)
        o = and_pred(p, y_ok, p.setp("lt.u32", ix, W))
        e.append(ldg4(p, p.add64(p.add64(in_g, p.mad_wide(p.mad32(iy, W, ix), pix_b, 0)), p.widen(p.shl32(cg, 4))), o))
    dst = p.add32(smem, p.add32(p.mad32(vy, T_ROW, p.shl32(vx, 2)), p.mul32(cg, 8 * T_CH)))
    for i in range(4):
        for b, sel in ((0, 0x5410), (1, 0x7632)):
            r = p.reg("b32")
            p.emit(f"prmt.b32 {r}, {e[0][i]}, {e[1][i]}, {sel};")
            p.emit(f"st.shared.b32 [{dst}+{(2 * i + b) * T_CH}], {r};")
    p.emit(f"add.u32 {task}, {task}, 128;")
    p.emit(f"@{p.setp('lt.u32', task, TPAD * 17 * 4)} bra L_pack;")
    p.emit("bar.sync 0;")
    base = p.add32(p.shl32(warp, 4), 0)
    toep = p.add64(p.add64(p_toep, p.mad_wide(cz, 32 * 512, 0)), p.widen(p.shl32(lane, 4)))
    t_ok = p.setp("lt.u32", t, 3)
    adr = [p.add32(p.add32(smem, base), p.mul32(p.add32(g, 8 * ri), T_ROW)) for ri in range(2)]
    main = [p.add32(a, p.shl32(t, 2)) for a in adr]
    edge = [p.add32(p.add32(a, 16), p.mul32(t, T_ROW)) for a in adr]
    ok, out = {}, {}
    for ri in range(2):
        oy = p.add32(ty, p.add32(g, 8 * ri))
        for xb in range(2):
            ox = p.add32(p.add32(tx, p.shl32(warp, 3)), p.add32(p.shl32(t, 1), xb))
            ok[ri, xb] = and_pred(p, p.setp("lt.u32", oy, H), p.setp("lt.u32", ox, W))
            out[ri, xb] = p.add64(out_g, p.mad_wide(p.mad32(oy, W, ox), pix_b, 0))
    for c8 in range(4):
        d8 = []
        for c in range(c8 * 8, c8 * 8 + 8):
            a = []
            for ri in range(2):
                w = [p.reg("b32") for _ in range(3)] + [p.imm32(0)]
                for q in range(3):
                    p.emit(f"ld.shared.b32 {w[q]}, [{main[ri]}+{c * T_CH + q * T_ROW}];")
                p.emit(f"@{t_ok} ld.shared.b32 {w[3]}, [{edge[ri]}+{c * T_CH}];")
                a.append(w)
            b = ldg4(p, toep, None, c * 512)
            d = zero2(p)
            mma32(p, 16, d, a, b)
            d8.append(d)
        for ri in range(2):
            for xb, sel in ((0, 0x5410), (1, 0x7632)):
                v = []
                for i in range(4):
                    r = p.reg("b32")
                    p.emit(f"prmt.b32 {r}, {d8[2 * i][ri]}, {d8[2 * i + 1][ri]}, {sel};")
                    v.append(r)
                p.emit(f"@{ok[ri, xb]} st.global.v4.b32 [{out[ri, xb]}+{c8 * 16}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=["std", "lift", "pool", "up", "expmid", "expmid_fold", "split_l4", "dw", "dw_rows", "dw_toep"], required=True)
    ap.add_argument("--k-step", type=int, choices=(8, 16), default=16)
    ap.add_argument("--target", default="sm_80")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    if args.variant == "expmid":
        name, src = make_ffn_expmid_v2(cfg, args.k_step)
    elif args.variant == "expmid_fold":
        name, src = make_ffn_expmid_v2(cfg, args.k_step, fold=True)
    elif args.variant == "split_l4":
        name, src = make_split_l4_v2(cfg, args.k_step)
    elif args.variant == "dw":
        name, src = make_dwconv3x3_f16x2(cfg)
    elif args.variant == "dw_rows":
        name, src = make_dwconv3x3_f16x2(cfg, rows=True)
    elif args.variant == "dw_toep":
        name, src = make_dwconv3x3_toep_f16(cfg)
    else:
        name, src = make_ffn_c32_v2(cfg, args.variant, args.k_step)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
