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
# Adapted in structure from reference/open-dlss/scripts/ptx/global_attention_e4m3.py
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for sm_89+ E4M3 f16acc.

"""Stage 2 V1: sm_89+ E4M3 global cosine attention PTX generator (f16acc)."""

import argparse
from ptxgen import KernelConfig, Ptx
from mlp_f16 import pack_f32x2_to_f16x2_sm75, unpack_f16x2_to_f32
from win_attn_f16 import shfl_bfly_f32
from glob_attn_f16 import attn_exp_global_pred
from e4m3_common import (
    cvt4, f32op, handoff, ldg4, ldm4, mma_k32, pack16, prmt, row32_off, split_even_odd, sts4, zero2,
)


def make_global_attn_e4m3(cfg: KernelConfig, max_regs=None, o8=False):
    """Global cosine attention (head_dim=32, arbitrary token count), E4M3 m16n8k32 f16acc.

    Same parameter ABI as global_attn_f16_k16_f16acc_ptx (pTotDbg is accepted but unused):
      (u64 pQkv, u64 pTemp, u64 pOut, u64 pTotDbg, u32 tokens, u32 heads)
      QKV : [tokens, 3, heads, 32] FP16,  Out : [tokens, heads*32] FP16
    Grid: (ceil(tokens / 64), heads, 1), Block: (128, 1, 1) = 4 warps (16 query tokens/warp).
    SMEM: Q then K (shared slot) + V, 64 x 32 B each, double buffered = 8192 B.
    Softmax weights go C -> A fragment in registers; V is read through ldmatrix.trans.
    """
    assert cfg.target in ("sm_89", "sm_120")
    THREADS = 128
    STAGE = 4096                     # K [64][32] + V [64][32]
    SHARED_BYTES = 2 * STAGE

    name = f"global_attn{'_o8' if o8 else ''}_e4m3_f16acc_ptx"   # o8: Out is stored as E4M3
    p = Ptx(target=cfg.target, version="8.7")
    p.entry(
        name,
        [("u64", "pQkv"), ("u64", "pTemp"), ("u64", "pOut"),
         ("u64", "pTotDbg"), ("u32", "tokens"), ("u32", "heads")],
        SHARED_BYTES, THREADS, max_regs=max_regs,
    )
    p_qkv = p.load_param_u64("pQkv")
    p_temp = p.load_param_u64("pTemp")
    p_out = p.load_param_u64("pOut")
    tokens = p.load_param_u32("tokens")
    heads = p.load_param_u32("heads")

    tid = p.special("tid.x")
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    g = p.shr32(lane, 2)
    t = p.and32(lane, 3)
    q_block = p.shl32(p.special("ctaid.x"), 6)
    head = p.special("ctaid.y")
    smem = p.shared_addr(p.imm32(0))

    th = p.reg("b16")
    p.emit(f"ld.global.nc.b16 {th}, [{p.add64(p_temp, p.widen(p.shl32(head, 1)))}];")
    temp_f = p.reg("f32")
    p.emit(f"cvt.f32.f16 {temp_f}, {th};")
    p.emit(f"mul.rn.f32 {temp_f}, {temp_f}, 0f40B504F3;")  # sqrt(head_dim)
    one = p.reg("f32")
    p.emit(f"mov.f32 {one}, 0f3F800000;")

    # 2 threads per token row, 16 channels each. Row stride = heads*192 B, plane stride = heads*64 B.
    r_ld, c_ld = p.shr32(tid, 1), p.and32(tid, 1)
    row_bytes = p.mul32(heads, 192)
    plane_b = p.widen(p.shl32(heads, 6))
    src0 = p.add64(p.add64(p_qkv, p.widen(p.add32(p.shl32(head, 6), p.shl32(c_ld, 5)))),
                   p.mad_wide(r_ld, row_bytes, 0))
    dst = p.add32(smem, row32_off(p, r_ld, c_ld))

    def fetch(first_row, plane, scale):
        """FP16 rows -> optional cosine norm * scale -> 16 E4M3 bytes in 4 b32."""
        ok = p.setp("lt.u32", p.add32(first_row, r_ld), tokens)
        a = p.add64(src0, p.mad_wide(first_row, row_bytes, 0))
        for _ in range(plane):
            a = p.add64(a, plane_b)
        f = ldg4(p, a, ok, 0) + ldg4(p, a, ok, 16)
        if scale is not None:
            vals, ss = [], p.reg("f32")
            p.emit(f"mov.f32 {ss}, 0f00000000;")
            for rr in f:
                x, y = unpack_f16x2_to_f32(p, rr)
                vals.append((x, y))
                p.emit(f"fma.rn.f32 {ss}, {x}, {x}, {ss};")
                p.emit(f"fma.rn.f32 {ss}, {y}, {y}, {ss};")
            nsq = f32op(p, "add.f32", ss, shfl_bfly_f32(p, ss, 1))
            den = f32op(p, "max.f32", f32op(p, "sqrt.approx.f32", nsq), "0f3C000000")  # 2^-7
            inv = f32op(p, "div.full.f32", scale, den)
            f = [pack_f32x2_to_f16x2_sm75(p, f32op(p, "mul.f32", x, inv), f32op(p, "mul.f32", y, inv))
                 for x, y in vals]
        return [cvt4(p, f[2 * i], f[2 * i + 1]) for i in range(4)]

    # Query fragment (stays in registers), staged through the second buffer.
    sts4(p, f"{dst}+{STAGE}", fetch(q_block, 0, temp_f))
    k_base = p.imm32(0)
    kv = fetch(k_base, 1, one), fetch(k_base, 2, None)
    sts4(p, dst, kv[0])
    sts4(p, f"{dst}+2048", kv[1])
    p.emit("bar.sync 0;")
    q_row = p.mad32(warp, 16, p.and32(lane, 15))
    q_frag = ldm4(p, p.add32(smem, row32_off(p, q_row, p.shr32(lane, 4), STAGE)))
    p.emit("bar.sync 0;")

    tot = [p.reg("f32") for _ in range(2)]
    ctx = [[[p.reg("f32"), p.reg("f32")] for _ in range(2)] for _ in range(4)]  # [tile][row half][lo, hi]
    for r in tot + [x for a in ctx for b in a for x in b]:
        p.emit(f"mov.f32 {r}, 0f00000000;")

    n_sub, n_ch, n_grp = p.and32(lane, 7), p.and32(p.shr32(lane, 3), 1), p.shr32(lane, 4)
    v_key = p.mad32(p.shr32(lane, 3), 8, p.and32(lane, 7))
    k_off = [[row32_off(p, p.add32(p.mad32(n_grp, 8, ks * 32 + np_ * 16), n_sub), n_ch)
              for np_ in range(2)] for ks in range(2)]
    v_off = [[row32_off(p, p.add32(v_key, ks * 32), p.imm32(dh), 2048) for dh in range(2)] for ks in range(2)]
    cur = p.reg("b32")
    p.emit(f"mov.b32 {cur}, {smem};")
    nxt = p.reg("b32")
    p.emit(f"add.u32 {nxt}, {smem}, {STAGE};")
    dst_rel = p.sub32(dst, smem)

    p.emit("L_kv_loop:")
    k_next = p.add32(k_base, 64)
    p_more = p.setp("lt.u32", k_next, tokens)
    # Prefetch the next K/V tile into the idle buffer while this one is consumed.
    p.emit(f"@!{p_more} bra L_nopre;")
    nk, nv = fetch(k_next, 1, one), fetch(k_next, 2, None)
    nd = p.add32(nxt, dst_rel)
    sts4(p, nd, nk)
    sts4(p, f"{nd}+2048", nv)
    p.emit("L_nopre:")

    for ks in range(2):
        s = [zero2(p) for _ in range(4)]
        for np_ in range(2):
            kf = ldm4(p, p.add32(cur, k_off[ks][np_]))
            mma_k32(p, s[2 * np_], q_frag, (kf[0], kf[1]))
            mma_k32(p, s[2 * np_ + 1], q_frag, (kf[2], kf[3]))
        tiles = [[None, None] for _ in range(4)]
        for ni in range(4):
            c0 = p.add32(k_base, p.add32(ks * 32 + ni * 8, p.shl32(t, 1)))
            ok0, ok1 = p.setp("lt.u32", c0, tokens), p.setp("lt.u32", p.add32(c0, 1), tokens)
            for ri in range(2):
                l0, l1 = unpack_f16x2_to_f32(p, s[ni][ri])
                w0, h0 = attn_exp_global_pred(p, l0, ok0)
                w1, h1 = attn_exp_global_pred(p, l1, ok1)
                p.emit(f"add.f32 {tot[ri]}, {tot[ri]}, {w0};")
                p.emit(f"add.f32 {tot[ri]}, {tot[ri]}, {w1};")
                tiles[ni][ri] = pack16(p, h0, h1)
        pf = handoff(p, tiles)
        for dh in range(2):
            even, odd = split_even_odd(p, ldm4(p, p.add32(cur, v_off[ks][dh]), trans=True))
            for eo, b in enumerate((even, odd)):
                a = zero2(p)
                mma_k32(p, a, pf, b)
                for ri in range(2):
                    x, y = unpack_f16x2_to_f32(p, a[ri])
                    c = ctx[2 * dh + eo][ri]
                    p.emit(f"add.f32 {c[0]}, {c[0]}, {x};")
                    p.emit(f"add.f32 {c[1]}, {c[1]}, {y};")

    p.emit("bar.sync 0;")
    swap = p.reg("b32")
    p.emit(f"mov.b32 {swap}, {cur};")
    p.emit(f"mov.b32 {cur}, {nxt};")
    p.emit(f"mov.b32 {nxt}, {swap};")
    p.emit(f"mov.b32 {k_base}, {k_next};")
    p.emit(f"@{p_more} bra L_kv_loop;")

    for ri in range(2):
        x = f32op(p, "add.f32", tot[ri], shfl_bfly_f32(p, tot[ri], 1))
        x = f32op(p, "add.f32", x, shfl_bfly_f32(p, x, 2))
        inv = f32op(p, "rcp.approx.f32", f32op(p, "max.f32", x, "0f38800000"))  # 2^-14
        row = p.add32(q_block, p.add32(p.mad32(warp, 16, ri * 8), g))
        ok = p.setp("lt.u32", row, tokens)
        base = p.add64(p.add64(p_out, p.mad_wide(row, p.shl32(heads, 5 if o8 else 6), 0)),
                       p.widen(p.add32(p.shl32(head, 5 if o8 else 6), p.shl32(t, 2 if o8 else 3))))
        for dh in range(2):
            e, o = [pack_f32x2_to_f16x2_sm75(p, *[f32op(p, "mul.f32", v, inv) for v in ctx[2 * dh + eo][ri]])
                    for eo in range(2)]
            if o8:
                p.emit(f"@{ok} st.global.b32 [{base}+{dh * 16}], {cvt4(p, prmt(p, e, o, 0x5410), prmt(p, e, o, 0x7632))};")
                continue
            p.emit(f"@{ok} st.global.v2.b32 [{base}+{dh * 32}], "
                   f"{{{prmt(p, e, o, 0x5410)}, {prmt(p, e, o, 0x7632)}}};")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--o8", action="store_true")
    ap.add_argument("--target", default="sm_89")
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target)
    name, src = make_global_attn_e4m3(cfg, o8=args.o8)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
