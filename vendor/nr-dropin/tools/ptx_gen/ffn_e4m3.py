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
# (commit b9d4f7e8dc04a946a60207db73330177a586f1f1) for sm_89+ E4M3 f16acc.

"""Stage 2 V1: sm_89+ E4M3 fused C=32 FFN PTX generator (f16acc), optionally with the lift layer in front."""

import argparse
from ptxgen import KernelConfig, Ptx
from e4m3_common import (
    cvt4, fma_f16x2, handoff, ldg4, ldm4, load_a_rows, mma_k32, out_row_perm, perm_weight16, row32_off,
    silu_f16x2, store_kword_perm, sts4, zero2,
)

ROUNDS = 4           # 16-row rounds per warp: the 8 KB of weights is loaded once per 512 rows
ROWS_PER_CTA = 8 * 16 * ROUNDS


def make_ffn_c32_e4m3(cfg: KernelConfig, lift=False, max_regs=None):
    """Out = SiLU(X @ W1^T) @ W2^T + X * gain for C = 32, hidden 128.

    Params: (u64 pX, [u64 pLift,] u64 pW1, u64 pW2, u64 pGain, u64 pOut, u32 rows)
      lift=False : X [rows, 32] FP16
      lift=True  : pX is the packed feature buffer (4 words / row, channels 12..15 = ctrl) and X = features @ Lift[32, 16]^T (never stored)
      W1 [128, 32], W2 [32, 128], Lift: E4M3; gain [32], Out [rows, 32]: FP16
    Grid: (ceil(rows / 512), 1, 1), Block: 256 = 8 warps x 16 rows x 4 rounds.
    Activations stay in registers (C -> A handoff), SMEM holds W1 + W2 only (8192 B, one barrier).
    """
    assert cfg.target in ("sm_89", "sm_120")
    name = "ffn_c32_lift_e4m3_f16acc_ptx" if lift else "ffn_c32_e4m3_f16acc_ptx"
    W2_OFF = 4096
    p = Ptx(target=cfg.target, version="8.7")
    ptrs = ["pX"] + (["pLift"] if lift else []) + ["pW1", "pW2", "pGain", "pOut"]
    p.entry(name, [("u64", n) for n in ptrs] + [("u32", "rows")] + ([("u32", "ctrl")] if lift else []), 8192, 256, max_regs=max_regs or 80)
    ptr = {n: p.load_param_u64(n) for n in ptrs}
    rows = p.load_param_u32("rows")
    tid = p.special("tid.x")
    lane, warp = p.and32(tid, 31), p.shr32(tid, 5)
    g, t = p.shr32(lane, 2), p.and32(lane, 3)
    smem = p.shared_addr(p.imm32(0))

    src = p.widen(p.shl32(tid, 4))
    r1, c1 = p.shr32(tid, 1), p.and32(tid, 1)
    store_kword_perm(p, ldg4(p, p.add64(ptr["pW1"], src)), c1, lambda ch: p.add32(smem, row32_off(p, r1, ch)))
    r2, c2 = p.shr32(tid, 3), p.and32(tid, 7)
    d2 = p.add32(p.shl32(p.shr32(c2, 1), 10), row32_off(p, out_row_perm(p, r2), p.and32(c2, 1), W2_OFF))
    sts4(p, p.add32(smem, d2), perm_weight16(p, ldg4(p, p.add64(ptr["pW2"], src))))
    gain = ldg4(p, p.add64(ptr["pGain"], p.widen(p.shl32(t, 4))))
    if lift:
        lb = []
        for ni in range(4):
            c = p.add32(p.add32(p.shl32(p.shr32(g, 1), 3), p.and32(g, 1)), 2 * ni)
            b0 = p.reg("b32")
            p.emit(f"ld.global.nc.b32 {b0}, [{p.add64(ptr['pLift'], p.widen(p.add32(p.shl32(c, 4), p.shl32(t, 2))))}];")
            lb.append((b0, p.imm32(0)))
    p.emit("bar.sync 0;")

    n_in, n_ch = p.mad32(p.shr32(lane, 4), 8, p.and32(lane, 7)), p.and32(p.shr32(lane, 3), 1)
    b_off = [p.add32(smem, row32_off(p, p.add32(n_in, np_ * 16), n_ch)) for np_ in range(2)]  # rows repeat every 32
    silu = silu_f16x2(p)
    row = p.add32(p.mad32(p.special("ctaid.x"), ROWS_PER_CTA, p.shl32(warp, 4)), g)
    end = p.mad32(p.special("ctaid.x"), ROWS_PER_CTA, ROWS_PER_CTA)

    p.emit("L_row:")
    rr = [row, p.add32(row, 8)]
    ok = [p.setp("lt.u32", r, rows) for r in rr]
    t16 = p.widen(p.shl32(t, 4))
    if lift:
        ctrl, t_is3 = p.load_param_u32("ctrl"), p.setp("eq.u32", t, 3)
        a = [None, None, p.imm32(0), p.imm32(0)]
        for ri in range(2):
            r = p.imm32(0)
            src_a = p.add64(p.add64(ptr["pX"], p.mad_wide(rr[ri], 16, 0)), p.widen(p.shl32(t, 2)))
            p.emit(f"@{ok[ri]} ld.global.nc.b32 {r}, [{src_a}];")
            a[ri] = p.selp32(t_is3, p.selp32(ok[ri], ctrl, 0), r)
        x = [zero2(p) for _ in range(4)]
        for ni in range(4):
            mma_k32(p, x[ni], a, lb[ni])
        xw = [[x[ni][ri] for ni in range(4)] for ri in range(2)]
        xa = (cvt4(p, xw[0][0], xw[0][1]), cvt4(p, xw[1][0], xw[1][1]),
              cvt4(p, xw[0][2], xw[0][3]), cvt4(p, xw[1][2], xw[1][3]))
    else:
        xa, xw = load_a_rows(p, [p.add64(p.add64(ptr["pX"], p.mad_wide(r, 64, 0)), t16) for r in rr], ok)
    out = [zero2(p) for _ in range(4)]
    for sub in range(4):
        h = [zero2(p) for _ in range(4)]
        for np_ in range(2):
            b = ldm4(p, f"{b_off[np_]}+{sub * 1024}")
            mma_k32(p, h[2 * np_], xa, (b[0], b[1]))
            mma_k32(p, h[2 * np_ + 1], xa, (b[2], b[3]))
        ha = handoff(p, [[silu(v) for v in tile] for tile in h])
        for np_ in range(2):
            b = ldm4(p, f"{b_off[np_]}+{W2_OFF + sub * 1024}")
            mma_k32(p, out[2 * np_], ha, (b[0], b[1]))
            mma_k32(p, out[2 * np_ + 1], ha, (b[2], b[3]))
    for ri in range(2):
        v = [fma_f16x2(p, xw[ri][ni], gain[ni], out[ni][ri]) for ni in range(4)]
        o = p.add64(p.add64(ptr["pOut"], p.mad_wide(rr[ri], 64, 0)), t16)
        p.emit(f"@{ok[ri]} st.global.v4.b32 [{o}], {{{', '.join(v)}}};")
    p.emit(f"add.u32 {row}, {row}, 128;")
    p.emit(f"@{p.setp('lt.u32', row, end)} bra L_row;")
    p.emit("ret;")
    return name, p.finish()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="Output .ptx path")
    ap.add_argument("--variant", choices=["std", "lift"], default="std")
    ap.add_argument("--target", default="sm_89")
    args = ap.parse_args()
    name, src = make_ffn_c32_e4m3(KernelConfig(target=args.target), lift=args.variant == "lift")
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(src)
    print(name)


if __name__ == "__main__":
    main()
