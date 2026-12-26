"""Low-register sm_75 kernels of the V2 graph (m16n8k8, FP16 accumulate).

A Turing SM holds 1024 threads, 65536 registers and 64 KB of shared memory. Target of every kernel here:
  256 threads: <= 64 registers and <= 16 KB shared -> 4 blocks per SM
  128 threads: <= 64 registers and <=  8 KB shared -> 8 blocks per SM
How: A fragments come straight from global memory in load_a order (no shared copy), 64 output columns per block instead of 128,
hidden layers in passes of 64, weight fragments used as soon as they are loaded, attention keeps Q in registers.
Orders (load_a, kword, handoff) are explained in v2_f16.py. Parameters are the same as those of the v2_f16 / *_f16acc kernels.
"""

import argparse

from e4m3_common import and_pred, fma_f16x2, ldg4, ldm4, out_row_perm, sts4, zero2
from mlp_f16 import mma_f16_f16, pack_f32x2_to_f16x2_sm75, unpack_f16x2_to_f32
from ptxgen import KernelConfig, Ptx
from v2_f16 import _bin, _const, _store_kword, _swz, make_dwconv3x3_f16x2, make_ffn_c32_v2, silu_sat
from win_attn_f16 import ldm4_trans, shfl_bfly_f32


def _start(name, ptrs, u32s, shared, threads, max_regs):
    p = Ptx(target="sm_75", version=KernelConfig(target="sm_75").version)
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", n) for n in u32s], shared, threads, max_regs=max_regs)
    tid = p.special("tid.x")
    lane = p.and32(tid, 31)
    return p, {n: p.load_param_u64(n) for n in ptrs}, {n: p.load_param_u32(n) for n in u32s}, tid, lane, p.shr32(tid, 5), \
        p.shr32(lane, 2), p.and32(lane, 3), p.shared_addr(p.imm32(0))


def _act(p, x):
    return silu_sat(p)(x)


def _b_offsets(p, lane):
    """ldmatrix byte offsets inside a [32 rows][32 FP16] tile: [row block of 16][K half of 16]."""
    n, c = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    return [[_swz(p, p.add32(n, 16 * i), p.add32(c, 2 * h)) for h in range(2)] for i in range(2)]


def _product(p, d, a, off, base, rows):
    """d[n8 tile] += A[16 x 32] @ B[rows x 32]^T, one ldmatrix (4 registers) alive at a time. base: register + constant."""
    reg, const = base
    for i in range(rows // 16):
        for h in range(2):
            f = ldm4(p, f"{p.add32(reg, off[i & 1][h])}+{const + (i >> 1) * 2048}")
            for n in range(2):
                for q in range(2):
                    mma_f16_f16(p, d[2 * i + n], (a[0][2 * h + q], a[1][2 * h + q]), f[2 * n + q], d[2 * i + n])


def _k_loop(p, K, a_ptr, ok, b_ptr, row, ch, smem, off, acc, ahead=True, first_bar=False):
    """acc (8 n8 tiles) += A[16 rows, K] @ B[64 rows, K]^T, 32 K per step, two 4 KB weight tiles at smem.
    a_ptr: 2 row pointers, b_ptr: this thread's 16 B chunk; all three are advanced."""
    cur, nxt, left = p.reg("b32"), p.reg("b32"), p.reg("b32")
    p.emit(f"mov.b32 {cur}, {smem};")
    p.emit(f"add.u32 {nxt}, {smem}, 4096;")
    p.emit(f"mov.b32 {left}, {K};")
    v = ldg4(p, b_ptr)
    if first_bar:
        p.emit("bar.sync 0;")   # everybody has left the tiles of the previous pass
    _store_kword(p, v, ch, cur, row)
    a = [p.regs("b32", 4) for _ in range(2)]
    if ahead:
        an = [ldg4(p, q, o) for q, o in zip(a_ptr, ok)]
    p.emit("bar.sync 0;")
    top, end = p.label("K_LOOP"), p.label("K_END")
    p.emit(f"{top}:")
    more = p.setp("gt.u32", left, 32)
    for ri in range(2):
        for q in range(4):
            p.emit(f"mov.b32 {a[ri][q]}, {an[ri][q] if ahead else 0};")
        if not ahead:
            p.emit(f"@{ok[ri]} ld.global.nc.v4.b32 {{{', '.join(a[ri])}}}, [{a_ptr[ri]}];")
    p.emit(f"add.u64 {b_ptr}, {b_ptr}, 64;")
    for q in a_ptr:
        p.emit(f"add.u64 {q}, {q}, 64;")
    bn = p.regs("b32", 4)
    p.emit(f"@{more} ld.global.nc.v4.b32 {{{', '.join(bn)}}}, [{b_ptr}];")
    if ahead:
        for ri in range(2):
            p.emit(f"@{and_pred(p, more, ok[ri])} ld.global.nc.v4.b32 {{{', '.join(an[ri])}}}, [{a_ptr[ri]}];")
    _product(p, acc, a, off, (cur, 0), 64)
    p.emit(f"@!{more} bra {end};")
    _store_kword(p, bn, ch, nxt, row)
    p.emit("bar.sync 0;")
    s = p.reg("b32")
    p.emit(f"mov.b32 {s}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {s};")
    p.emit(f"sub.u32 {left}, {left}, 32;")
    p.emit(f"bra {top};")
    p.emit(f"{end}:")


def make_gemm_lr(split_k=False, max_regs=64):
    """Out[M, N] = A[M, K] @ B[N, K]^T, flags 1: SiLU, 2: + Res * Gain; split_k: FP32 partial sums.
    128 x 64 per block. Grid: (ceil(M / 128), ceil(N / 64), splits), Block: 256. N and K multiples of 32."""
    name = "gemm_lr_f16_k8_sk_ptx" if split_k else "gemm_lr_f16_k8_ptx"
    ptrs = ["pA", "pB", "pPart"] if split_k else ["pA", "pB", "pOut", "pRes", "pGain"]
    p, ptr, u, tid, lane, warp, g, t, smem = _start(name, ptrs, ["M", "N", "K", "kPer" if split_k else "flags"], 8192, 256, max_regs)
    M, N, K = u["M"], u["N"], u["K"]
    kb = p.shl32(K, 1)
    n0 = p.shl32(p.special("ctaid.y"), 6)
    r0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rr = [r0, p.add32(r0, 8)]
    ok = [p.setp("lt.u32", r, M) for r in rr]
    k0 = p.mul32(p.special("ctaid.z"), u["kPer"]) if split_k else None
    t16 = p.shl32(t, 4)
    a_ptr = [p.add64(p.mad_wide(r, kb, ptr["pA"]), p.widen(p.mad32(k0, 2, t16) if split_k else t16)) for r in rr]
    n = p.shr32(tid, 2)
    ch = p.and32(tid, 3)
    ch16 = p.shl32(ch, 4)
    b_ptr = p.add64(p.mad_wide(p.add32(n0, n), kb, ptr["pB"]), p.widen(p.mad32(k0, 2, ch16) if split_k else ch16))
    acc = [zero2(p) for _ in range(8)]
    if split_k:
        rest = p.sub32(K, k0)
        K = p.reg("b32")
        p.emit(f"min.u32 {K}, {rest}, {u['kPer']};")
    # The second half does not exist when N is an odd multiple of 32: read row 0 instead, its result is not stored.
    p.emit(f"@!{p.setp('lt.u32', p.add32(n0, n), N)} mov.b64 {b_ptr}, {ptr['pB']};")
    _k_loop(p, K, a_ptr, ok, b_ptr, out_row_perm(p, n), ch, smem, _b_offsets(p, lane), acc)
    col_ok = [p.setp("lt.u32", p.add32(n0, 32 * j), N) for j in range(2)]
    if split_k:
        base = p.mul32(p.mul32(p.special("ctaid.z"), u["M"]), N)
        for ri in range(2):
            o = p.add64(ptr["pPart"], p.mad_wide(p.add32(p.mad32(rr[ri], N, n0), base), 4, p.widen(p.shl32(t, 5))))
            for j in range(2):
                q = and_pred(p, ok[ri], col_ok[j])
                for h in range(2):
                    f = [x for ni in (2 * h, 2 * h + 1) for x in unpack_f16x2_to_f32(p, acc[4 * j + ni][ri])]
                    p.emit(f"@{q} st.global.v4.f32 [{o}+{128 * j + 16 * h}], {{{', '.join(f)}}};")
        p.emit("ret;")
        return name, p.finish()
    f1, f2 = p.setp("eq.u32", u["flags"], 1), p.setp("eq.u32", u["flags"], 2)
    nb = p.shl32(N, 1)
    nt = p.add32(p.shl32(n0, 1), t16)
    for ri in range(2):
        off = p.mad_wide(rr[ri], nb, p.widen(nt))
        o = p.add64(ptr["pOut"], off)
        for j in range(2):
            v = [acc[4 * j + ni][ri] for ni in range(4)]
            done, res, store = p.label("E"), p.label("R"), p.label("P")
            p.emit(f"@!{and_pred(p, ok[ri], col_ok[j])} bra {done};")
            p.emit(f"@{f2} bra {res};")
            p.emit(f"@!{f1} bra {store};")
            for x in v:
                p.emit(f"mov.b32 {x}, {_act(p, x)};")
            p.emit(f"bra {store};")
            p.emit(f"{res}:")
            r = ldg4(p, p.add64(ptr["pRes"], off), None, 64 * j)
            gn = ldg4(p, p.add64(ptr["pGain"], p.widen(nt)), None, 64 * j)
            for i in range(4):
                p.emit(f"fma.rn.f16x2 {v[i]}, {r[i]}, {gn[i]}, {v[i]};")
            p.emit(f"{store}:")
            p.emit(f"st.global.v4.b32 [{o}+{64 * j}], {{{', '.join(v)}}};")
            p.emit(f"{done}:")
    p.emit("ret;")
    return name, p.finish()


def make_expmid_lr(max_regs=64, ahead=False):
    """Out[m, g*32 : +32] = SiLU(In[m, :C] @ W1[g*128 : +128, :C]^T) @ Wmid[g, 32, 128]^T, hidden layer in 2 passes of 64.
    Grid: (ceil(rows / 128), C / 32, 1), Block: 256."""
    name, MID = "ffn_expmid_lr_f16_k8_ptx", 8192
    p, ptr, u, tid, lane, warp, g, t, smem = _start(name, ["pIn", "pW1", "pWmid", "pOut"], ["rows", "C"], 16384, 256, max_regs)
    grp = p.special("ctaid.y")
    rowb = p.shl32(u["C"], 1)
    for i in range(2):   # mid [32 out][128 hidden] -> 4 tiles
        idx = p.add32(tid, 256 * i)
        c2 = p.and32(idx, 15)
        d = p.add32(p.shl32(p.shr32(c2, 2), 11), _swz(p, out_row_perm(p, p.shr32(idx, 4)), p.and32(c2, 3)))
        sts4(p, f"{p.add32(smem, d)}+{MID}", ldg4(p, p.add64(p.mad_wide(grp, 8192, ptr["pWmid"]), p.widen(p.shl32(idx, 4)))))
    r0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rr = [r0, p.add32(r0, 8)]
    ok = [p.setp("lt.u32", r, u["rows"]) for r in rr]
    t16w = p.widen(p.shl32(t, 4))
    n, ch = p.shr32(tid, 2), p.and32(tid, 3)
    off = _b_offsets(p, lane)
    out = [zero2(p) for _ in range(4)]
    for ps in range(2):
        a_ptr = [p.add64(p.mad_wide(r, rowb, ptr["pIn"]), t16w) for r in rr]
        b_ptr = p.add64(p.mad_wide(p.add32(p.mad32(grp, 128, n), 64 * ps), rowb, ptr["pW1"]), p.widen(p.shl32(ch, 4)))
        acc = [zero2(p) for _ in range(8)]
        _k_loop(p, u["C"], a_ptr, ok, b_ptr, n, ch, smem, off, acc, ahead=ahead, first_bar=ps > 0)
        for s in range(2):
            ha = [[_act(p, acc[4 * s + ni][ri]) for ni in range(4)] for ri in range(2)]
            _product(p, out, ha, off, (smem, MID + (2 * ps + s) * 2048), 32)
    for ri in range(2):
        o = p.add64(p.mad_wide(rr[ri], rowb, ptr["pOut"]), p.widen(p.add32(p.shl32(grp, 6), p.shl32(t, 4))))
        p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}], {{{', '.join(out[ni][ri] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def make_split_l4_lr(max_regs=64):
    """Out[m, g, 0:64] = SiLU(In[m, g, 0:64] @ W1[g, 256, 64]^T) @ W2[g, 64, 256]^T, hidden layer in 8 passes of 32.
    In == Out is allowed. Shared: W1 [2 K halves][32][32] and W2 [64][32] of the pass. Grid: (ceil(rows / 128), groups, 1), Block: 256."""
    name, W2 = "mlp_split_l4_lr_f16_k8_ptx", 4096
    p, ptr, u, tid, lane, warp, g, t, smem = _start(name, ["pIn", "pW1", "pW2", "pOut"], ["rows", "groups"], 8192, 256, max_regs)
    grp = p.special("ctaid.y")
    rowb = p.shl32(u["groups"], 7)
    col = p.widen(p.add32(p.shl32(grp, 7), p.shl32(t, 4)))
    r0 = p.add32(p.mad32(p.special("ctaid.x"), 128, p.shl32(warp, 4)), g)
    rr = [r0, p.add32(r0, 8)]
    ok = [p.setp("lt.u32", r, u["rows"]) for r in rr]
    off = _b_offsets(p, lane)
    out = [zero2(p) for _ in range(8)]
    ps = p.imm32(0)
    p.emit("L_pass:")
    # 256 chunks of 16 B per tile, one of each per thread
    c = p.and32(tid, 7)
    v = ldg4(p, p.add64(p.mad_wide(grp, 32768, ptr["pW1"]), p.widen(p.mad32(ps, 4096, p.shl32(tid, 4)))))
    w = ldg4(p, p.add64(p.mad_wide(grp, 32768, ptr["pW2"]), p.widen(p.mad32(ps, 64, p.mad32(p.shr32(tid, 2), 512, p.shl32(p.and32(tid, 3), 4))))))
    p.emit("bar.sync 0;")   # everybody has used the tiles of the previous pass
    _store_kword(p, v, p.and32(c, 3), p.add32(smem, p.shl32(p.shr32(c, 2), 11)), p.shr32(tid, 3))
    sts4(p, f"{p.add32(smem, _swz(p, out_row_perm(p, p.shr32(tid, 2)), p.and32(tid, 3)))}+{W2}", w)
    p.emit("bar.sync 0;")
    acc = [zero2(p) for _ in range(4)]
    for h in range(2):
        a = [ldg4(p, p.add64(p.mad_wide(r, rowb, ptr["pIn"]), col), o, 64 * h) for r, o in zip(rr, ok)]
        _product(p, acc, a, off, (smem, h * 2048), 32)
    _product(p, out, [[_act(p, acc[ni][ri]) for ni in range(4)] for ri in range(2)], off, (smem, W2), 64)
    p.emit(f"add.u32 {ps}, {ps}, 1;")
    p.emit(f"@{p.setp('lt.u32', ps, 8)} bra L_pass;")
    for ri in range(2):
        o = p.add64(p.mad_wide(rr[ri], rowb, ptr["pOut"]), col)
        for h in range(2):
            p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}+{64 * h}], {{{', '.join(out[4 * h + ni][ri] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def _lds4(p, addr):
    r = p.regs("b32", 4)
    p.emit(f"ld.shared.v4.b32 {{{', '.join(r)}}}, [{addr}];")
    return r


def make_dwblk_lr(mode, max_regs=64, unroll_x=False, early_residual=False, reuse_gain=False):
    """C = 32: value projection -> DWConv 3x3 (fma.f16x2) -> output projection + residual, 16 x 8 pixels per block.
    mode std; avg: also writes the 2x2 average to pAux; head: Out [H, W, 4] = result @ Head [4, 32]^T (pAux), with
    pWo = Head @ Wo [32 lanes][8 values] so that the 32 channels in between are never computed.
    pWdw: taps [4 lanes][9 taps][8 channels]. A lane convolves the 8 channels it stored (8t .. 8t+7) with 16 B loads, so the output
    projection uses "load_a" order. A warp owns 8 x 2 pixels: the two rows share 6 of their 9 input pixels.
    Shared: 18 x 10 halo pixels x 64 B in plain order, Wv 2 KB, Wo 2 KB, DWConv weights 576 B. Grid: (ceil(W / 16), ceil(H / 8), 1), Block: 256."""
    assert mode in ("std", "avg", "head")
    name = f"dwblk_c32_{mode}_lr_f16_k8_ptx"
    WV, WO, WD = 11520, 13568, 15616
    p, ptr, u, tid, lane, warp, g, t, smem = _start(
        name, ["pX", "pWv", "pWdw", "pWo", "pGain", "pOut"], ["W", "H"], 16192, 256, max_regs)
    p._entry = (p._entry[0].replace(".u32 H)", ".u32 H, .param .u64 pAux)"), p._entry[1])   # same parameter order as before
    W, H = u["W"], u["H"]
    tile_x, tile_y = p.shl32(p.special("ctaid.x"), 4), p.shl32(p.special("ctaid.y"), 3)
    t4, t16 = p.shl32(t, 2), p.shl32(t, 4)
    t16w = p.widen(t16)

    # --- weights: Wv and Wo in kword K order, rows permuted for load_a output
    is_o = p.setp("ge.u32", tid, 128)
    cid = p.and32(tid, 127)
    wrow, wch = out_row_perm(p, p.shr32(cid, 2)), p.and32(cid, 3)
    src = p.reg("b64")
    p.emit(f"selp.b64 {src}, {ptr['pWv' if mode == 'head' else 'pWo']}, {ptr['pWv']}, {is_o};")
    v = ldg4(p, p.add64(src, p.widen(p.shl32(cid, 4))))
    _store_kword(p, v, wch, p.add32(p.add32(smem, WV), p.selp32(is_o, WO - WV, 0)), wrow)
    dw_ok, c16 = p.setp("lt.u32", tid, 36), p.shl32(tid, 4)   # 576 B, threads 0 .. 35
    v = ldg4(p, p.add64(ptr["pWdw"], p.widen(c16)), dw_ok)
    p.emit(f"@{dw_ok} st.shared.v4.b32 [{p.add32(smem, c16)}+{WD}], {{{', '.join(v)}}};")
    p.emit("bar.sync 0;")

    off = _b_offsets(p, lane)
    wb = p.shl32(W, 6)

    # --- value projection of the 180 halo pixels: 12 tiles of 16, warps 0..7 then 0..3
    end1 = p.label("V_END")
    for rnd in range(2):
        if rnd:
            p.emit(f"@{p.setp('ge.u32', warp, 4)} bra {end1};")
        tk0 = p.add32(p.add32(p.shl32(warp, 4), 128 * rnd), g)
        tks = [tk0, p.add32(tk0, 8)]
        a, inside = [], []
        for tk in tks:
            hy, hx = p.reg("b32"), p.reg("b32")
            p.emit(f"div.u32 {hy}, {tk}, 18;")
            p.emit(f"rem.u32 {hx}, {tk}, 18;")
            iy, ix = p.sub32(p.add32(tile_y, hy), 1), p.sub32(p.add32(tile_x, hx), 1)
            inside.append(p.setp("lt.u32", tk, 180))
            o = and_pred(p, inside[-1], and_pred(p, p.setp("lt.u32", iy, H), p.setp("lt.u32", ix, W)))
            a.append(ldg4(p, p.add64(p.mad_wide(iy, wb, ptr["pX"]), p.add64(p.mad_wide(ix, 64, 0), t16w)), o))
        acc = [zero2(p) for _ in range(4)]
        _product(p, acc, a, off, (smem, WV), 32)
        for ri, tk in enumerate(tks):   # pixels outside the image had A = 0 and stay 0
            p.emit(f"@{inside[ri]} st.shared.v4.b32 [{p.add32(p.add32(smem, p.shl32(tk, 6)), t16)}], {{{', '.join(acc[ni][ri] for ni in range(4))}}};")
    p.emit(f"{end1}:")
    p.emit("bar.sync 0;")

    # --- 8 x 2 pixels per warp; the 2x2 average stays inside the warp
    px = [p.add32(p.shl32(p.and32(warp, 1), 3), g)] * 2
    y0 = p.shl32(p.shr32(warp, 1), 1)
    py = [y0, p.add32(y0, 1)]
    d = [zero2(p) for _ in range(4)]          # [word: channels 8t + 2q][row half]
    x0 = p.add32(p.add32(smem, p.shl32(p.mad32(y0, 18, px[0]), 6)), t16)
    w0 = p.add32(smem, p.mul32(t, 144))
    def pixel_rows():
        ok, rows = [], []
        for ri in range(2):
            iy, ix = p.add32(tile_y, py[ri]), p.add32(tile_x, px[ri])
            ok.append(and_pred(p, p.setp("lt.u32", iy, H), p.setp("lt.u32", ix, W)))
            rows.append(p.mad32(iy, W, ix))
        return ok, rows

    if early_residual:
        ok, rows = pixel_rows()
        residual = [ldg4(p, p.add64(p.mad_wide(r, 64, ptr["pX"]), t16w), valid)
                    for r, valid in zip(rows, ok)]

    # Preserve the column-major tap order. Unrolling trades loop overhead for live registers.
    if not unroll_x:
        w_end = p.add32(p.add32(w0, 48), p.special("ctaid.z"))
        p.emit("L_kx:")
    for kx in range(3 if unroll_x else 1):
        w = [_lds4(p, f"{w0}+{WD + ky * 48 + kx * 16}") for ky in range(3)]
        for ky in range(4):
            x = _lds4(p, f"{x0}+{(ky * 18 + kx) * 64}")
            for ri in range(2):
                if 0 <= ky - ri < 3:
                    for q in range(4):
                        p.emit(f"fma.rn.f16x2 {d[q][ri]}, {x[q]}, {w[ky - ri][q]}, {d[q][ri]};")
    if not unroll_x:
        p.emit(f"add.u32 {x0}, {x0}, 64;")
        p.emit(f"add.u32 {w0}, {w0}, 16;")
        p.emit(f"@{p.setp('ne.u32', w0, w_end)} bra L_kx;")
    out = [zero2(p) for _ in range(4)]
    if mode == "head":
        hd, hwo = zero2(p), ldg4(p, p.add64(ptr["pWo"], p.widen(p.shl32(lane, 4))))
        for q in range(4):
            mma_f16_f16(p, hd, (d[q][0], d[q][1]), hwo[q], hd)
    else:
        _product(p, out, [[d[kh][ri] for kh in range(4)] for ri in range(2)], off, (smem, WO), 32)

    if not early_residual:
        ok, rows = pixel_rows()
    shared_gain = ldg4(p, p.add64(ptr["pGain"], t16w)) if reuse_gain else None
    p_aux = p.load_param_u64("pAux") if mode != "std" else None
    res = [[out[ni][ri] for ni in range(4)] for ri in range(2)]
    if mode == "head":
        res = [zero2(p) + zero2(p) for _ in range(2)]
    for ri in range(2):   # behind a branch: otherwise ptxas loads this before the products and spills
        skip = p.label("NO_PIXEL")
        p.emit(f"@!{ok[ri]} bra {skip};")
        gain = shared_gain or ldg4(p, p.add64(ptr["pGain"], t16w))
        x = residual[ri] if early_residual else ldg4(p, p.add64(p.mad_wide(rows[ri], 64, ptr["pX"]), t16w))
        for ni in range(4):
            if mode == "head":
                p.emit(f"mul.rn.f16x2 {res[ri][ni]}, {x[ni]}, {gain[ni]};")
            else:
                p.emit(f"fma.rn.f16x2 {res[ri][ni]}, {x[ni]}, {gain[ni]}, {res[ri][ni]};")
        if mode != "head":
            p.emit(f"st.global.v4.b32 [{p.add64(p.mad_wide(rows[ri], 64, ptr['pOut']), t16w)}], {{{', '.join(res[ri])}}};")
        p.emit(f"{skip}:")
    if mode == "head":   # Head [4, 32]: row g < 4, load_a order
        hb = ldg4(p, p.add64(p.mad_wide(g, 64, p_aux), t16w), p.setp("lt.u32", g, 4))
        for q in range(4):
            mma_f16_f16(p, hd, (res[0][q], res[1][q]), hb[q], hd)
        t_ok = p.setp("lt.u32", t, 2)
        for ri in range(2):
            p.emit(f"@{and_pred(p, ok[ri], t_ok)} st.global.b32 [{p.add64(p.mad_wide(rows[ri], 8, ptr['pOut']), p.widen(t4))}], {hd[ri]};")
    elif mode == "avg":
        quarter, s4 = _const(p, 0x34003400), []
        for ni in range(4):
            s, o = p.reg("b32"), p.reg("b32")
            p.emit(f"add.rn.f16x2 {s}, {res[0][ni]}, {res[1][ni]};")
            p.emit(f"shfl.sync.bfly.b32 {o}, {s}, 4, 0x1f, 0xffffffff;")   # lane row g ^ 1 = x neighbour
            p.emit(f"add.rn.f16x2 {s}, {s}, {o};")
            p.emit(f"mul.rn.f16x2 {s}, {s}, {quarter};")
            s4.append(s)
        ay, ax = p.shr32(p.add32(tile_y, py[0]), 1), p.shr32(p.add32(tile_x, px[0]), 1)
        o = p.add64(p.mad_wide(p.mad32(ay, p.shr32(W, 1), ax), 64, p_aux), t16w)
        p.emit(f"@{and_pred(p, ok[0], p.setp('eq.u32', p.and32(g, 1), 0))} st.global.v4.b32 [{o}], {{{', '.join(s4)}}};")
    p.emit("ret;")
    return name, p.finish()


def _normalised(p, r, scale):
    """8 FP16 of a 32-vector (4 lanes) times scale / max(|v|, 2^-7)."""
    n = p.reg("f32")
    p.emit(f"mov.f32 {n}, 0f00000000;")
    for w in r:
        for x in unpack_f16x2_to_f32(p, w):
            p.emit(f"fma.rn.f32 {n}, {x}, {x}, {n};")
    for m in (2, 1):
        p.emit(f"add.rn.f32 {n}, {n}, {shfl_bfly_f32(p, n, m)};")
    p.emit(f"sqrt.rn.f32 {n}, {n};")
    p.emit(f"max.f32 {n}, {n}, 0f3C000000;")
    if scale is None:
        p.emit(f"rcp.rn.f32 {n}, {n};")
    else:
        p.emit(f"div.rn.f32 {n}, {scale}, {n};")
    out = []
    for i in range(4):
        a, b = p.reg("f32"), p.reg("f32")
        x, y = unpack_f16x2_to_f32(p, r[i])   # unpacked again: 2 floats alive instead of 8
        p.emit(f"mul.rn.f32 {a}, {x}, {n};")
        p.emit(f"mul.rn.f32 {b}, {y}, {n};")
        out.append(pack_f32x2_to_f16x2_sm75(p, a, b))
    return out


def _exp_weights(p, s, mul, add, lo, hi, shift, mask=None):
    """Softmax weights of an f16x2 logit pair, in place. mask: register with 0xFFFF per valid key."""
    a, b = unpack_f16x2_to_f32(p, s)
    for x in (a, b):
        p.emit(f"fma.rn.f32 {x}, {x}, {mul}, {add};")
        p.emit(f"max.f32 {x}, {x}, {lo};")
        p.emit(f"min.f32 {x}, {x}, {hi};")
    w = pack_f32x2_to_f16x2_sm75(p, a, b)
    p.emit(f"and.b32 {w}, {w}, 0x03FF03FF;")
    p.emit(f"shl.b32 {s}, {w}, {shift};")   # at most 15 bits per half: nothing crosses
    if mask:
        p.emit(f"and.b32 {s}, {s}, {mask};")


def _add_halves(p, total, w):
    for x in unpack_f16x2_to_f32(p, w):
        p.emit(f"add.rn.f32 {total}, {total}, {x};")


def _v_offsets(p, lane, smem, base):
    """ldmatrix.trans addresses of V [64 tokens][32 channels]: [K block of 16][N half]; 16 rows further = 1024 B, same swizzle."""
    l8, lm = p.and32(lane, 7), p.shr32(lane, 3)
    k, c = p.add32(l8, p.shl32(p.and32(lm, 1), 3)), p.shr32(lm, 1)
    r = [p.add32(smem, _swz(p, k, p.add32(c, 2 * h))) for h in range(2)]
    return [[f"{r[h]}+{base + kh * 1024}" for h in range(2)] for kh in range(4)]


def _pv(p, out, w, voff):
    for kh in range(4):
        for h in range(2):
            f = ldm4_trans(p, voff[kh][h])
            for n in range(2):
                for q in range(2):
                    mma_f16_f16(p, out[2 * h + n], w[2 * kh + q], f[2 * n + q], out[2 * h + n])


def make_window_attn_lr(max_regs=64):
    """Shifted 8x8 window attention, Q in registers, K and V in shared memory (8 KB). Grid: (cols, rows, heads), Block: 128."""
    name = "window_attn_lr_f16_k8_ptx"
    p, ptr, u, tid, lane, warp, g, t, smem = _start(
        name, ["pQkv", "pTemp", "pBias", "pOut"], ["W", "H", "heads", "top", "left"], 8192, 128, max_regs)
    W, H, heads = u["W"], u["H"], u["heads"]
    head = p.special("ctaid.z")
    th, temp = p.reg("b16"), p.reg("f32")
    p.emit(f"ld.global.nc.b16 {th}, [{p.mad_wide(head, 2, ptr['pTemp'])}];")
    p.emit(f"cvt.f32.f16 {temp}, {th};")
    t16 = p.shl32(t, 4)
    wx, wy = p.sub32(p.shl32(p.special("ctaid.x"), 3), u["left"]), p.sub32(p.shl32(p.special("ctaid.y"), 3), u["top"])
    tok, ok, pix, q = [], [], [], []
    for h in range(2):
        tk = p.add32(p.add32(p.shl32(warp, 4), g), 8 * h)
        iy = p.add32(wy, p.or32(p.shl32(p.shr32(tk, 5), 2), p.and32(p.shr32(tk, 2), 3)))
        ix = p.add32(wx, p.or32(p.shl32(p.and32(p.shr32(tk, 4), 1), 2), p.and32(tk, 3)))
        tok.append(tk)
        ok.append(and_pred(p, p.setp("lt.u32", iy, H), p.setp("lt.u32", ix, W)))
        pix.append(p.mad32(iy, W, ix))
        src = p.add64(p.mad_wide(pix[h], p.mul32(heads, 192), ptr["pQkv"]), p.widen(p.mad32(head, 192, t16)))
        q.append(_normalised(p, ldg4(p, src, ok[h]), temp))
        _store_kword(p, _normalised(p, ldg4(p, src, ok[h], 64), None), t, smem, tk)
        _store_kword(p, ldg4(p, src, ok[h], 128), t, p.add32(smem, 4096), tk)
    s = [p.regs("b32", 2) for _ in range(8)]
    for h in range(2):
        b = p.add64(p.mad_wide(head, 8192, ptr["pBias"]), p.widen(p.mad32(tok[h], 128, p.shl32(t, 2))))
        for m in range(8):
            p.emit(f"ld.global.nc.b32 {s[m][h]}, [{b}+{m * 16}];")
    p.emit("bar.sync 0;")
    _product(p, s, q, _b_offsets(p, lane), (smem, 0), 64)
    for h in range(2):
        total = p.reg("f32")
        p.emit(f"mov.f32 {total}, 0f00000000;")
        for m in range(8):
            _exp_weights(p, s[m][h], "0f3D380000", "0f3FA68000", "0f3F840000", "0f3FC8E000", 5)
            _add_halves(p, total, s[m][h])
        for x in (2, 1):
            p.emit(f"add.rn.f32 {total}, {total}, {shfl_bfly_f32(p, total, x)};")
        p.emit(f"max.f32 {total}, {total}, 0f38800000;")
        p.emit(f"rcp.rn.f32 {total}, {total};")
        for m in range(8):
            a, b = unpack_f16x2_to_f32(p, s[m][h])
            p.emit(f"mul.rn.f32 {a}, {a}, {total};")
            p.emit(f"mul.rn.f32 {b}, {b}, {total};")
            p.emit(f"mov.b32 {s[m][h]}, {pack_f32x2_to_f16x2_sm75(p, a, b)};")
    out = [zero2(p) for _ in range(4)]
    _pv(p, out, s, _v_offsets(p, lane, smem, 4096))
    for h in range(2):
        o = p.add64(p.mad_wide(pix[h], p.shl32(heads, 6), ptr["pOut"]), p.widen(p.mad32(head, 64, t16)))
        p.emit(f"@{ok[h]} st.global.v4.b32 [{o}], {{{', '.join(out[ni][h] for ni in range(4))}}};")
    p.emit("ret;")
    return name, p.finish()


def make_global_attn_lr(max_regs=64):
    """Global attention, 64 query tokens per block, keys streamed 64 at a time. pUnused keeps the old parameter list.
    Grid: (ceil(tokens / 64), heads, 1), Block: 128."""
    name = "global_attn_lr_f16_k8_ptx"
    p, ptr, u, tid, lane, warp, g, t, smem = _start(
        name, ["pQkv", "pTemp", "pOut", "pUnused"], ["tokens", "heads"], 8192, 128, max_regs)
    tokens, heads = u["tokens"], u["heads"]
    head = p.special("ctaid.y")
    th, temp = p.reg("b16"), p.reg("f32")
    p.emit(f"ld.global.nc.b16 {th}, [{p.mad_wide(head, 2, ptr['pTemp'])}];")
    p.emit(f"cvt.f32.f16 {temp}, {th};")
    p.emit(f"mul.rn.f32 {temp}, {temp}, 0f40B504F3;")   # sqrt(32)
    rowb, plane = p.mul32(heads, 192), p.shl32(heads, 6)
    col = p.mad32(head, 64, p.shl32(t, 4))
    base = p.add64(ptr["pQkv"], p.widen(col))
    tk = [p.add32(p.shl32(warp, 4), g)]
    tk.append(p.add32(tk[0], 8))
    qt = [p.mad32(p.special("ctaid.x"), 64, x) for x in tk]
    ok = [p.setp("lt.u32", x, tokens) for x in qt]
    q = [_normalised(p, ldg4(p, p.mad_wide(x, rowb, base), o), temp) for x, o in zip(qt, ok)]
    ctx = [zero2(p) for _ in range(4)]
    tot = [p.reg("f32"), p.reg("f32")]
    for x in tot:
        p.emit(f"mov.f32 {x}, 0f00000000;")
    k0 = p.imm32(0)
    p.emit("L_keys:")
    for h in range(2):
        kt = p.add32(k0, tk[h])
        o = p.setp("lt.u32", kt, tokens)
        kp = p.add64(p.mad_wide(kt, rowb, base), p.widen(plane))
        _store_kword(p, _normalised(p, ldg4(p, kp, o), None), t, smem, tk[h])
        _store_kword(p, ldg4(p, p.add64(kp, p.widen(plane)), o), t, p.add32(smem, 4096), tk[h])
    p.emit("bar.sync 0;")
    s = [zero2(p) for _ in range(8)]
    lk = p.add32(lane, p.and32(k0, 63))   # = lane; depends on k0, so the offsets live only where they are used
    _product(p, s, q, _b_offsets(p, lk), (smem, 0), 64)
    kc = p.add32(k0, p.shl32(t, 1))
    for m in range(8):
        c = p.add32(kc, 8 * m)
        # 0xFFFF per key below `tokens`, without predicates (a Turing thread has only 7)
        hi, lo, mask = p.reg("b32"), p.reg("b32"), p.reg("b32")
        p.emit(f"shr.s32 {lo}, {p.sub32(c, tokens)}, 31;")
        p.emit(f"shr.s32 {hi}, {p.sub32(p.add32(c, 1), tokens)}, 31;")
        p.emit(f"mov.b32 {mask}, {p.or32(p.and32(lo, '0xFFFF'), p.and32(hi, '0xFFFF0000'))};")
        for h in range(2):
            _exp_weights(p, s[m][h], "0f3DB76078", "0f3FDACC5B", "0f3FB84000", "0f3FFD2000", 4, mask)
            _add_halves(p, tot[h], s[m][h])
    _pv(p, ctx, s, _v_offsets(p, lk, smem, 4096))
    p.emit("bar.sync 0;")
    p.emit(f"add.u32 {k0}, {k0}, 64;")
    p.emit(f"@{p.setp('lt.u32', k0, tokens)} bra L_keys;")
    for h in range(2):
        for x in (2, 1):
            p.emit(f"add.rn.f32 {tot[h]}, {tot[h]}, {shfl_bfly_f32(p, tot[h], x)};")
        p.emit(f"max.f32 {tot[h]}, {tot[h]}, 0f38800000;")
        v = []
        for ni in range(4):
            a, b = unpack_f16x2_to_f32(p, ctx[ni][h])
            p.emit(f"div.rn.f32 {a}, {a}, {tot[h]};")
            p.emit(f"div.rn.f32 {b}, {b}, {tot[h]};")
            v.append(pack_f32x2_to_f16x2_sm75(p, a, b))
        o = p.add64(p.mad_wide(qt[h], p.shl32(heads, 6), ptr["pOut"]), p.widen(col))
        p.emit(f"@{ok[h]} st.global.v4.b32 [{o}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def _renamed(made, old, new):
    name, src = made
    assert old in name
    return name.replace(old, new), src.replace(name, name.replace(old, new))


CFG75 = KernelConfig(target="sm_75")
VARIANTS = {
    "gemm": lambda r: make_gemm_lr(False, r),
    "gemm_sk": lambda r: make_gemm_lr(True, r),
    "expmid": make_expmid_lr,
    "split_l4": make_split_l4_lr,
    "dw_std": lambda r: make_dwblk_lr("std", r),
    "dw_avg": lambda r: make_dwblk_lr("avg", r),
    "dw_head": lambda r: make_dwblk_lr("head", r),
    "win": make_window_attn_lr,
    "glob": make_global_attn_lr,
    # same kernels as before with a register limit; "up" reloads the residual gain instead of holding it
    "lift": lambda r: _renamed(make_ffn_c32_v2(CFG75, "lift", 8, max_regs=r), "_f16_k8", "_lr_f16_k8"),
    "lift_folded": lambda r: _renamed(make_ffn_c32_v2(CFG75, "lift", 8, max_regs=r, folded=True), "_f16_k8", "_lr_f16_k8"),
    "up": lambda r: _renamed(make_ffn_c32_v2(CFG75, "up", 8, max_regs=r, hold_gains="skip"), "_f16_k8", "_lr_f16_k8"),
    "dw3x3": lambda r: _renamed(make_dwconv3x3_f16x2(CFG75, max_regs=r), "_f16x2", "_lr_f16x2"),
    "dw3x3_rows": lambda r: _renamed(make_dwconv3x3_f16x2(CFG75, max_regs=r, rows=True), "_f16x2", "_lr_f16x2"),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--variant", choices=sorted(VARIANTS), required=True)
    args = ap.parse_args()
    # split_l4 needs 76 registers without spills (3 blocks per SM); at 64 ptxas spills 72 B
    name, src = VARIANTS[args.variant](None if args.variant == "split_l4" else 64)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
