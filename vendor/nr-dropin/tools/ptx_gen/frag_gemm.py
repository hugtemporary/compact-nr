"""FP16 GEMMs for sm_75 (m16n8k8, FP16 accumulate) with weights in fragment_order() (row_f16.py).

  gemm_frag_f16_k8_<bm>x<bn>[_staged][_part|_silu|_res]_ptx

In that order the B fragment of a lane is 16 consecutive bytes, so nothing has to be rearranged on the GPU:
  direct: every lane loads its fragments from global memory; the warps of a block share them in the L1 cache
  staged: the block copies one tile of 32 K values ahead into shared memory; lanes read their 16 bytes with a plain ld.shared
ffn_expmid_frag_f16_k8_ptx: C -> 4C, activation and the grouped 4C -> C of an FFN in one kernel.
A warp owns 16 * mr rows x 32 * nc columns and keeps A and the sums in registers.
"""

import argparse
from ptxgen import KernelConfig, Ptx
from e4m3_common import fma_f16x2, ldg4, silu_f16x2, sts4, zero2
from mlp_f16 import mma_f16_f16
from v2_f16 import _handoff, mma32, silu_sat


def make_frag_gemm(cfg: KernelConfig, mode="plain", bm=128, bn=64, mr=1, nc=2, staged=False, unroll=2, max_regs=None,
                   a_cache="nc", b_cache="nc", prefetch_a=False, b_group=1):
    """Out[M, N] = A[M, K] @ B[N, K]^T; silu: activation on Out; res: + Res[M, N] * Gain[N];
    part: Out[split][M][N] = the same for K = split * kPer .. + kPer - 1.
    Params: (u64 pA, pB, pOut, pRes, pGain, u32 M, u32 N, u32 K, u32 kPer, u32 byCols); kPer = K when not part, multiple of 32 * unroll.
    N: multiple of bn. Grid: (ceil(M / bm), N / bn, splits), with byCols = 1 (N / bn, ceil(M / bm), splits), so that blocks with the
    same rows of A start together. Block: bm / (16 mr) * bn / (32 nc) warps."""
    assert mode in ("plain", "silu", "res", "part") and bm % (16 * mr) == 0 and bn % (32 * nc) == 0
    k = 8 if cfg.target == "sm_75" else 16
    name = f"gemm_frag_f16_k{k}_{bm}x{bn}{'_staged' if staged else ''}{'' if mode == 'plain' else '_' + mode}_ptx"
    wide, warps = bn // (32 * nc), bm // (16 * mr) * (bn // (32 * nc))
    threads, tile_b, tiles = 32 * warps, bn * 64, bn // 8
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pA", "pB", "pOut", "pRes", "pGain"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", n) for n in ("M", "N", "K", "kPer", "byCols")], 2 * tile_b if staged else 0, threads, max_regs=max_regs)
    p_a, p_b, p_out = (p.load_param_u64(n) for n in ptrs[:3])
    M, N, K, k_per = (p.load_param_u32(n) for n in ("M", "N", "K", "kPer"))
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    if wide > 1:
        wr, wc = p.reg("b32"), p.reg("b32")
        p.emit(f"div.u32 {wr}, {warp}, {wide};")
        p.emit(f"rem.u32 {wc}, {warp}, {wide};")
    else:
        wr, wc = warp, p.imm32(0)
    split = p.special("ctaid.z")
    by_cols = p.setp("ne.u32", p.load_param_u32("byCols"), 0)
    cx, cy = p.special("ctaid.x"), p.special("ctaid.y")
    row_block, col_block = p.selp32(by_cols, cy, cx), p.selp32(by_cols, cx, cy)
    k0 = p.mul32(split, k_per)
    row0 = p.add32(p.mad32(row_block, bm, p.mul32(wr, 16 * mr)), g)
    rows = [p.add32(row0, 8 * i) for i in range(2 * mr)]
    ok = [p.setp("lt.u32", r, M) for r in rows]
    t16 = p.shl32(t, 4)
    row_b = p.shl32(K, 1)
    a_ptr = [p.add64(p_a, p.add64(p.mad_wide(r, row_b, 0), p.widen(p.mad32(k0, 2, t16)))) for r in rows]
    # weights: [N / 8 tiles][K / 32][32 lanes][16 B]; the tiles of a warp are K / 32 * 512 = 16 K bytes apart
    ctile = p.mad32(col_block, tiles, p.mul32(wc, 4 * nc))
    tile_pitch = p.shl32(K, 4)
    k_off = p.widen(p.shl32(k0, 4))
    acc = [[zero2(p) for _ in range(4 * nc)] for _ in range(mr)]
    left = p.reg("b32")
    p.emit(f"mov.b32 {left}, {k_per};")

    def load_vector(addr, pred=None, off=0, cache="nc"):
        # Predicated loads initialize inactive lanes to zero for tail rows.
        words = p.regs("b32", 4) if pred is None else [p.imm32(0) for _ in range(4)]
        guard = "" if pred is None else f"@{pred} "
        p.emit(f"{guard}ld.global.{cache}.v4.b32 {{{', '.join(words)}}}, [{addr}+{off}];")
        return words

    def load_a(off):
        return [[load_vector(a_ptr[2 * m + h], ok[2 * m + h], off, a_cache) for h in range(2)] for m in range(mr)]

    # Keep each accumulator's K order. With multiple live B fragments,
    # interleave independent m16n8k8 instructions between dependent updates.
    if b_group not in (1, 2, 4) or (b_group > 1 and k != 8):
        raise ValueError("B groups of 2 or 4 require m16n8k8")

    def issue_group(a, c, first, load_b):
        bs = [load_b(first + j) for j in range(b_group)]
        if b_group == 1:
            for m in range(mr):
                mma32(p, k, acc[m][4 * c + first], a[m], bs[0])
            return
        for q in range(4):
            for j, b in enumerate(bs):
                for m in range(mr):
                    dst = acc[m][4 * c + first + j]
                    mma_f16_f16(p, dst, (a[m][0][q], a[m][1][q]), b[q], dst)

    if not staged:
        b_ptr = [p.add64(p.add64(p_b, p.mad_wide(p.add32(ctile, 4 * c), tile_pitch, p.widen(p.shl32(lane, 4)))), k_off) for c in range(nc)]
        pitch = [p.widen(p.mul32(tile_pitch, i)) for i in range(4)]
        p.emit("L_k:")
        for u in range(unroll):
            a = load_a(64 * u)
            for c in range(nc):
                def global_b(ni):
                    addr = b_ptr[c] if ni == 0 else p.add64(b_ptr[c], pitch[ni])
                    return load_vector(addr, off=512 * u, cache=b_cache)
                for first in range(0, 4, b_group):
                    issue_group(a, c, first, global_b)
        for q in a_ptr:
            p.emit(f"add.u64 {q}, {q}, {64 * unroll};")
        for q in b_ptr:
            p.emit(f"add.u64 {q}, {q}, {512 * unroll};")
        p.emit(f"sub.u32 {left}, {left}, {32 * unroll};")
        p.emit(f"@{p.setp('ne.u32', left, 0)} bra L_k;")
    else:
        smem = p.shared_addr(p.imm32(0))
        copies = (tile_b // 16 + threads - 1) // threads
        assert tile_b // 16 == threads * copies
        src, dst = [], []
        for i in range(copies):
            idx = p.add32(tid, threads * i)       # tile * 32 + lane
            tl = p.mad32(col_block, tiles, p.shr32(idx, 5))
            src.append(p.add64(p.add64(p_b, p.mad_wide(tl, tile_pitch, p.widen(p.shl32(p.and32(idx, 31), 4)))), k_off))
            dst.append(p.shl32(idx, 4))
        cur, nxt = p.reg("b32"), p.reg("b32")
        p.emit(f"mov.b32 {cur}, {smem};")
        p.emit(f"add.u32 {nxt}, {smem}, {tile_b};")
        for s, d in zip(src, dst):
            sts4(p, p.add32(cur, d), load_vector(s, cache=b_cache))
        mine = p.shl32(p.add32(p.shl32(p.mul32(wc, 4 * nc), 5), lane), 4)
        a = load_a(0)
        p.emit("bar.sync 0;")
        p.emit("L_k:")
        more = p.setp("gt.u32", left, 32)
        for q in src:
            p.emit(f"add.u64 {q}, {q}, 512;")
        for q in a_ptr:
            p.emit(f"add.u64 {q}, {q}, 64;")
        bn_ = []
        for s in src:
            v = p.regs("b32", 4)
            p.emit(f"@{more} ld.global.{b_cache}.v4.b32 {{{', '.join(v)}}}, [{s}];")
            bn_.append(v)
        def fetch_a():
            for m in range(mr):
                for h in range(2):
                    valid = ok[2 * m + h]
                    if prefetch_a:
                        keep = p.reg("pred")
                        p.emit(f"and.pred {keep}, {valid}, {more};")
                        valid = keep
                    dest = next_a[m][h]
                    p.emit(f"@{valid} ld.global.{a_cache}.v4.b32 {{{', '.join(dest)}}}, [{a_ptr[2 * m + h]}];")

        if prefetch_a:
            next_a = [[[p.imm32(0) for _ in range(4)] for _ in range(2)] for _ in range(mr)]
            fetch_a()
        else:
            next_a = a
        own = p.add32(cur, mine)
        for c in range(nc):
            def shared_b(ni):
                b = p.regs("b32", 4)
                p.emit(f"ld.shared.v4.b32 {{{', '.join(b)}}}, [{own}+{512 * (4 * c + ni)}];")
                return b
            for first in range(0, 4, b_group):
                issue_group(a, c, first, shared_b)
        p.emit(f"@!{more} bra L_end;")
        if prefetch_a:
            for old_rows, new_rows in zip(a, next_a):
                for old, new in zip(old_rows, new_rows):
                    for target, value in zip(old, new):
                        p.emit(f"mov.b32 {target}, {value};")
        else:
            fetch_a()
        for v, d in zip(bn_, dst):
            sts4(p, p.add32(nxt, d), v)
        p.emit("bar.sync 0;")
        s = p.reg("b32")
        p.emit(f"mov.b32 {s}, {cur};")
        p.emit(f"mov.b32 {cur}, {nxt};")
        p.emit(f"mov.b32 {nxt}, {s};")
        p.emit(f"sub.u32 {left}, {left}, 32;")
        p.emit("bra L_k;")
        p.emit("L_end:")

    act = silu_sat(p) if mode == "silu" else (lambda v: v)
    if mode == "part":
        mn, off = p.reg("b64"), p.reg("b64")
        p.emit(f"mul.wide.u32 {mn}, {M}, {N};")
        p.emit(f"mul.lo.u64 {off}, {mn}, {p.widen(p.shl32(split, 1))};")
        p_out = p.add64(p_out, off)
    out_b = p.shl32(N, 1)
    c0 = p.widen(p.mad32(ctile, 16, t16))
    if mode == "res":
        p_res, p_gain = p.load_param_u64("pRes"), p.add64(p.load_param_u64("pGain"), c0)
    for c in range(nc):
        gain = ldg4(p, p_gain, None, 64 * c) if mode == "res" else None
        for m in range(mr):
            for ri, v in enumerate(_handoff(acc[m][4 * c:4 * c + 4])):
                r = rows[2 * m + ri]
                o = p.mad_wide(r, out_b, c0)
                v = [act(x) for x in v]
                if mode == "res":
                    x = ldg4(p, p.add64(p_res, o), ok[2 * m + ri], 64 * c)
                    v = [fma_f16x2(p, x[i], gain[i], v[i]) for i in range(4)]
                p.emit(f"@{ok[2 * m + ri]} st.global.v4.b32 [{p.add64(p_out, o)}+{64 * c}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def make_frag_expmid(cfg: KernelConfig, max_regs=None, fold=False):
    """Out[m, g*32 : +32] = SiLU(In[m, :C] @ W1[g*128 : +128, :C]^T) @ Wmid[g, 32, 128]^T for groups of 128 hidden units.
    W1 is staged tile by tile, Wmid is read directly; both in fragment_order().
    Params: (u64 pIn, pW1, pWmid, pOut, u32 rows, u32 C); Grid: (C / 32, ceil(rows / 128), 1), Block: 256.
    fold: one more parameter (u32 K, a multiple of 32): In is [rows][K] and W1 [4 C][K], K not C."""
    k = 8 if cfg.target == "sm_75" else 16
    name, tile_b = f"ffn_expmid_frag_{'fold_' if fold else ''}f16_k{k}_ptx", 8192
    p = Ptx(target=cfg.target, version=cfg.version)
    ptrs = ["pIn", "pW1", "pWmid", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "rows"), ("u32", "C")] + ([("u32", "K")] if fold else []), 2 * tile_b, 256, max_regs=max_regs)
    p_in, p_w1, p_mid, p_out = (p.load_param_u64(n) for n in ptrs)
    rows, C = p.load_param_u32("rows"), p.load_param_u32("C")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    grp, row_b, t16 = p.special("ctaid.x"), p.shl32(C, 1), p.shl32(t, 4)
    row0 = p.add32(p.mad32(p.special("ctaid.y"), 128, p.shl32(warp, 4)), g)
    rr = [row0, p.add32(row0, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]
    K = p.load_param_u32("K") if fold else C
    a_ptr = [p.add64(p_in, p.mad_wide(r, p.shl32(K, 1) if fold else row_b, p.widen(t16))) for r in rr]
    smem = p.shared_addr(p.imm32(0))
    # 16 tiles of 8 hidden units, [16 grp + tile][C / 32][32 lanes][16 B]: every thread copies one chunk of tile `warp` and one of `warp` + 8
    pitch = p.shl32(K, 4)
    src = [p.add64(p_w1, p.mad_wide(p.add32(p.mad32(grp, 16, warp), 8 * i), pitch, p.widen(p.shl32(lane, 4)))) for i in range(2)]
    dst = p.shl32(tid, 4)
    cur, nxt, left = p.reg("b32"), p.reg("b32"), p.reg("b32")
    p.emit(f"mov.b32 {cur}, {smem};")
    p.emit(f"add.u32 {nxt}, {smem}, {tile_b};")
    p.emit(f"mov.b32 {left}, {K};")
    for i, q in enumerate(src):
        sts4(p, f"{p.add32(cur, dst)}+{4096 * i}", ldg4(p, q))
    a = [ldg4(p, q, o) for q, o in zip(a_ptr, ok)]
    acc = [zero2(p) for _ in range(16)]
    lane16 = p.shl32(lane, 4)
    p.emit("bar.sync 0;")
    p.emit("L_k:")
    more = p.setp("gt.u32", left, 32)
    for q in src:
        p.emit(f"add.u64 {q}, {q}, 512;")
    for q in a_ptr:
        p.emit(f"add.u64 {q}, {q}, 64;")
    ahead = []
    for q in src:
        v = p.regs("b32", 4)
        p.emit(f"@{more} ld.global.nc.v4.b32 {{{', '.join(v)}}}, [{q}];")
        ahead.append(v)
    own = p.add32(cur, lane16)
    for ni in range(16):
        b = p.regs("b32", 4)
        p.emit(f"ld.shared.v4.b32 {{{', '.join(b)}}}, [{own}+{512 * ni}];")
        mma32(p, k, acc[ni], a, b)
    p.emit(f"@!{more} bra L_end;")
    for h in range(2):
        p.emit(f"@{ok[h]} ld.global.nc.v4.b32 {{{', '.join(a[h])}}}, [{a_ptr[h]}];")
    for i, v in enumerate(ahead):
        sts4(p, f"{p.add32(nxt, dst)}+{4096 * i}", v)
    p.emit("bar.sync 0;")
    s = p.reg("b32")
    p.emit(f"mov.b32 {s}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {s};")
    p.emit(f"sub.u32 {left}, {left}, 32;")
    p.emit("bra L_k;")
    p.emit("L_end:")
    act = silu_sat(p) if k == 8 else silu_f16x2(p)
    mid = p.add64(p_mid, p.mad_wide(grp, 8192, p.widen(lane16)))
    out = [zero2(p) for _ in range(4)]
    for sub in range(4):
        ha = _handoff([[act(v) for v in acc[4 * sub + ni]] for ni in range(4)])
        for ni in range(4):
            mma32(p, k, out[ni], ha, ldg4(p, mid, None, (ni * 4 + sub) * 512))
    col = p.widen(p.add32(p.shl32(grp, 6), t16))
    for ri, v in enumerate(_handoff(out)):
        p.emit(f"@{ok[ri]} st.global.v4.b32 [{p.add64(p_out, p.mad_wide(rr[ri], row_b, col))}], {{{', '.join(v)}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--mode", choices=("plain", "silu", "res", "part", "expmid", "expmid_fold"), default="plain")
    ap.add_argument("--staged", action="store_true")
    ap.add_argument("--bm", type=int, default=128)
    ap.add_argument("--bn", type=int, default=64)
    ap.add_argument("--max-regs", type=int, default=0)
    ap.add_argument("--target", default="sm_75")
    a = ap.parse_args()
    cfg, regs = KernelConfig(target=a.target), a.max_regs or None
    if a.mode.startswith("expmid"):
        name, src = make_frag_expmid(cfg, regs, fold=a.mode == "expmid_fold")
    else:
        name, src = make_frag_gemm(cfg, a.mode, a.bm, a.bn, 1, 2, a.staged, max_regs=regs)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
