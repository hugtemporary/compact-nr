"""Shared sm_89+ E4M3 (m16n8k32 f16acc) PTX helpers for the V1 kernels.

Register-level conventions (lane = 4*g + t inside a warp):
  C fragment of an m16n8 tile : rows g / g+8, columns 2t, 2t+1 (one f16x2 per row)
  A fragment (m16 x k32 E4M3) : a0/a1 = rows g / g+8, k = 4t..4t+3 ; a2/a3 = same rows, k = 16+4t..
  B fragment (n8 x k32 E4M3)  : n = g, b0 = k 4t..4t+3, b1 = k 16+4t..

"Handoff": four n8 C tiles (32 columns) become one k32 A fragment without touching shared memory.
Shared K position 4t+j holds source column 8*(j>>1) + 2t + (j&1) (plus 16 for the upper half), so the
matching weight bytes must be stored with HANDOFF_PERM applied inside every 16-byte chunk.
"""

from ptxgen import Ptx

# byte at destination position i comes from source byte HANDOFF_PERM[i] (within a 16-byte chunk)
HANDOFF_PERM = [8 * ((i & 3) >> 1) + 2 * (i >> 2) + (i & 1) for i in range(16)]


def mma_k32(p: Ptx, d, a, b):
    """d += a @ b^T, FP16 accumulate."""
    p.emit(
        f"mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {{{d[0]}, {d[1]}}}, "
        f"{{{a[0]}, {a[1]}, {a[2]}, {a[3]}}}, {{{b[0]}, {b[1]}}}, {{{d[0]}, {d[1]}}};"
    )


def zero2(p: Ptx):
    return [p.imm32(0), p.imm32(0)]


def cvt2(p: Ptx, pk):
    """f16x2 -> 2 saturated E4M3 bytes in a b16."""
    h = p.reg("b16")
    p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {h}, {pk};")
    return h


def pack16(p: Ptx, lo, hi):
    r = p.reg("b32")
    p.emit(f"mov.b32 {r}, {{{lo}, {hi}}};")
    return r


def split16(p: Ptx, r):
    lo, hi = p.reg("b16"), p.reg("b16")
    p.emit(f"mov.b32 {{{lo}, {hi}}}, {r};")
    return lo, hi


def cvt4(p: Ptx, pk0, pk1):
    """2 x f16x2 -> 4 E4M3 bytes in a b32."""
    return pack16(p, cvt2(p, pk0), cvt2(p, pk1))


def prmt(p: Ptx, a, b, sel):
    r = p.reg("b32")
    p.emit(f"prmt.b32 {r}, {a}, {b}, {sel};")
    return r


def handoff(p: Ptx, tiles):
    """tiles[4][row_half] f16x2 C fragments -> E4M3 A fragment (K order = HANDOFF_PERM)."""
    a0 = cvt4(p, tiles[0][0], tiles[1][0])
    a1 = cvt4(p, tiles[0][1], tiles[1][1])
    a2 = cvt4(p, tiles[2][0], tiles[3][0])
    a3 = cvt4(p, tiles[2][1], tiles[3][1])
    return (a0, a1, a2, a3)


def perm_weight16(p: Ptx, r):
    """Apply HANDOFF_PERM to a 16-byte weight chunk held in 4 b32."""
    return [
        prmt(p, r[0], r[2], 0x5410), prmt(p, r[0], r[2], 0x7632),
        prmt(p, r[1], r[3], 0x5410), prmt(p, r[1], r[3], 0x7632),
    ]


def ldm4(p: Ptx, addr, trans=False):
    r = p.regs("b32", 4)
    tr = ".trans" if trans else ""
    p.emit(f"ldmatrix.sync.aligned.m8n8.x4{tr}.shared.b16 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}];")
    return r


def split_even_odd(p: Ptx, r):
    """x4.trans fragments of V [key][d bytes] -> B fragments for even / odd d (K order = HANDOFF_PERM)."""
    even = (prmt(p, r[0], r[1], 0x6420), prmt(p, r[2], r[3], 0x6420))
    odd = (prmt(p, r[0], r[1], 0x7531), prmt(p, r[2], r[3], 0x7531))
    return even, odd


def ldg4(p: Ptx, addr, pred=None, off=0, cache="nc"):
    """16-byte global load, zero when the predicate is false."""
    if pred is None:
        r = p.regs("b32", 4)
        g = ""
    else:
        r = [p.imm32(0) for _ in range(4)]
        g = f"@{pred} "
    p.emit(f"{g}ld.global.{cache}.v4.b32 {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}}, [{addr}+{off}];")
    return r


def dec4(p: Ptx, w):
    """4 E4M3 bytes -> 2 f16x2 words."""
    out = []
    for h in split16(p, w):
        r = p.reg("b32")
        p.emit(f"cvt.rn.f16x2.e4m3x2 {r}, {h};")
        out.append(r)
    return out


def ldg2(p: Ptx, addr, pred=None, off=0):
    """8-byte global load, zero when the predicate is false."""
    r = p.regs("b32", 2) if pred is None else [p.imm32(0), p.imm32(0)]
    p.emit(f"{'' if pred is None else f'@{pred} '}ld.global.nc.v2.b32 {{{r[0]}, {r[1]}}}, [{addr}+{off}];")
    return r


def sts4(p: Ptx, addr, r):
    p.emit(f"st.shared.v4.b32 [{addr}], {{{r[0]}, {r[1]}, {r[2]}, {r[3]}}};")


def and_pred(p: Ptx, a, b):
    r = p.reg("pred")
    p.emit(f"and.pred {r}, {a}, {b};")
    return r


def f32op(p: Ptx, op, *args):
    r = p.reg("f32")
    p.emit(f"{op} {r}, {', '.join(str(a) for a in args)};")
    return r


def swz16(p: Ptx, row, chunk):
    """32-byte E4M3 rows (2 x 16 B chunks): conflict-free ldmatrix banks."""
    return p.xor32(chunk, p.and32(p.shr32(row, 2), 1))


def row32_off(p: Ptx, row, chunk, base=0):
    """Byte offset of a 16 B chunk in a swizzled [row][32 B] shared tile."""
    return p.add32(p.mad32(swz16(p, row, chunk), 16, p.shl32(row, 5)), base)


# --- 16-byte global rows -------------------------------------------------------------------------------
# Lane t loads / stores channels 8t..8t+7 of a 32-channel FP16 row (one 16 B access per lane and row).
#   input : A fragment K position 4t+j = channel 8t+j, 16+4t+j = channel 8t+4+j -> weights need KWORD order
#   output: tile ni, column 2t+b must hold channel 8t+2ni+b               -> weight rows need out_row_perm

def load_a_rows(p: Ptx, bases, oks, off=0):
    """Rows g / g+8 of a 32-channel FP16 block -> (E4M3 A fragment, raw f16x2 words [row half][4])."""
    w = [ldg4(p, b, ok, off) for b, ok in zip(bases, oks)]
    lo = [cvt4(p, r[0], r[1]) for r in w]
    hi = [cvt4(p, r[2], r[3]) for r in w]
    return (lo[0], lo[1], hi[0], hi[1]), w


def store_kword_perm(p: Ptx, v, chunk, addr_of_chunk):
    """Store a 16 B weight chunk so that K matches load_a_rows (even words first, odd words 16 B later)."""
    half = p.and32(chunk, "0xFFFFFFFE")
    sub = p.shl32(p.and32(chunk, 1), 3)
    for i in range(2):
        a = p.add32(addr_of_chunk(p.or32(half, i)), sub)
        p.emit(f"st.shared.v2.b32 [{a}], {{{v[i]}, {v[i + 2]}}};")


def out_row_perm(p: Ptx, c):
    """Shared-memory row of output channel c (inside every block of 32)."""
    ni = p.and32(p.shr32(c, 1), 3)
    t = p.and32(p.shr32(c, 3), 3)
    r = p.add32(p.shl32(ni, 3), p.add32(p.shl32(t, 1), p.and32(c, 1)))
    return p.add32(p.and32(c, "0xFFFFFFE0"), r)


# --- f16x2 math ----------------------------------------------------------------------------------------

def fma_f16x2(p: Ptx, a, b, c):
    r = p.reg("b32")
    p.emit(f"fma.rn.f16x2 {r}, {a}, {b}, {c};")
    return r


class WindowSoftmax:
    """attn_exp_local() of the window attention for two logits at once (f16x2 instead of FP32 and a 16-bit detour).

    weight(x) = mantissa of clamp(x * 0.044921875 + 1.30078125, 1.03125, 1.5693359375), moved up by 5 bits.
    sm_75 has no f16x2 min / max: there the clamp is lo + (hi - lo) * saturate(..)."""

    def __init__(self, p: Ptx):
        self.p = p
        self.a, self.b, self.lo, self.hi = (p.regs("b32", 1)[0] for _ in range(4))
        self.sat = p.target == "sm_75"
        vals = (0x29C029C0, 0x3D343D34, 0x3C203C20, 0x3E473E47)
        if self.sat:   # slope and offset divided by (hi - lo), hi - lo, lo
            vals = (0x2D582D58, 0x38023802, 0x384E384E, 0x3C203C20)
        for r, v in zip((self.a, self.b, self.lo, self.hi), vals):
            p.emit(f"mov.b32 {r}, {v};")

    def _op(self, op, a, b):
        r = self.p.reg("b32")
        self.p.emit(f"{op}.f16x2 {r}, {a}, {b};")
        return r

    def weights(self, logits, bias):
        """Unnormalised weights of one f16x2 word."""
        r = self._op("add.rn", logits, bias)
        if self.sat:
            u = self.p.reg("b32")
            self.p.emit(f"fma.rn.sat.f16x2 {u}, {r}, {self.a}, {self.b};")
            r = fma_f16x2(self.p, u, self.lo, self.hi)
            return self.p.and32(self.p.shl32(r, 5), 0x7FE07FE0)
        r = fma_f16x2(self.p, r, self.a, self.b)
        r = self._op("min", self._op("max", r, self.lo), self.hi)
        return self.p.and32(self.p.shl32(r, 5), 0x7FE07FE0)

    def inverse_sum(self, words, xor_shuffle):
        """1 / sum over 8 words of each of the 4 lanes of a row, as an f16x2 pair of equal values."""
        p, tot = self.p, None
        for i in range(0, len(words), 4):   # weights stay below 10: four of them add up in FP16 without a visible error
            x = self._op("add.rn", self._op("add.rn", words[i], words[i + 1]), self._op("add.rn", words[i + 2], words[i + 3]))
            for h in split16(p, x):
                f = p.reg("f32")
                p.emit(f"cvt.f32.f16 {f}, {h};")
                tot = f if tot is None else f32op(p, "add.f32", tot, f)
        tot = f32op(p, "add.f32", tot, xor_shuffle(p, tot, 1))
        tot = f32op(p, "add.f32", tot, xor_shuffle(p, tot, 2))
        inv, h = f32op(p, "rcp.approx.f32", f32op(p, "max.f32", tot, "0f38800000")), p.reg("b16")   # 2^-14
        p.emit(f"cvt.rn.f16.f32 {h}, {inv};")
        return pack16(p, h, h)

    def scale(self, w, inv):
        return self._op("mul.rn", w, inv)


def silu_f16x2(p: Ptx):
    """Returns the FFN activation x * poly(clamp(x, -4, 4)) on f16x2, same polynomial as poly_act_f32."""
    c = {}
    for k, v in (("hi", 0x44004400), ("lo", 0xC400C400), ("a", 0xAB28AB28), ("b", 0x37283728), ("c", 0x3B283B28)):
        c[k] = p.reg("b32")
        p.emit(f"mov.b32 {c[k]}, {v};")

    def act(x):
        t, ab, y = p.reg("b32"), p.reg("b32"), p.reg("b32")
        p.emit(f"min.f16x2 {t}, {x}, {c['hi']};")
        p.emit(f"max.f16x2 {t}, {t}, {c['lo']};")
        p.emit(f"abs.f16x2 {ab}, {t};")
        poly = fma_f16x2(p, t, fma_f16x2(p, ab, c["a"], c["b"]), c["c"])
        p.emit(f"mul.rn.f16x2 {y}, {x}, {poly};")
        return y

    return act
