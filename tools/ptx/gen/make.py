"""Makes copies of five vendored generators (vendor/nr-dropin/tools/ptx_gen), each with new options
whose defaults give the text of today:

  e4m3_common.py   ldg2(..., cache="nc"): the cache operator of the 8-byte global load (it was fixed to nc)
  row_f16.py       _Prec.weights passes weight_cache to ldg2 too, so that it acts on the E4M3 rows;
                   make_ffn_row(reload_residual=None): None is today's rule (E4M3 rereads the residual, FP16 does not),
                   True or False now decide for both precisions (False was ignored for E4M3)
  wide_gemm.py     make_wide_gemm(by_cols=False): True launches the grid as (N / bn, ceil(M / bm), splits), so that the
                   blocks that share rows of A start together (as byCols of frag_gemm.py)
  glob_wide.py     make_global_attn_wide(warps=12): the warps of a block, 4, 8, 12 or 16. A warp holds 16 queries and
                   stages 8 keys, so a block takes 16 * warps queries (the grid's first number) against tiles of
                   8 * warps keys. The sums per query stay in groups of 32 keys in the same order: the same output
  block_e4m3.py    make_block_c32_e4m3(row_pad=8): the bytes that move consecutive rows of the block's two shared
                   tables to other banks (V_ROW, E_ROW), 0 to 24 in steps of 8

usage:  python tools/ptx/gen/make.py        (writes the five files into native/build/ptx_gen, which is build output
        and not tracked; fails if an anchor moved. tools/ptx/candidates.py runs it when the copies are not there)
The other generators are imported from the vendored folder: put this folder first on sys.path, the vendored one second.
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
VENDOR = ROOT / "vendor" / "nr-dropin" / "tools" / "ptx_gen"
OUT = ROOT / "native" / "build" / "ptx_gen"

EDITS = {
    "e4m3_common.py": [
        ('def ldg2(p: Ptx, addr, pred=None, off=0):',
         'def ldg2(p: Ptx, addr, pred=None, off=0, cache="nc"):'),
        ("""p.emit(f"{'' if pred is None else f'@{pred} '}ld.global.nc.v2.b32 {{{r[0]}, {r[1]}}}, [{addr}+{off}];")""",
         """p.emit(f"{'' if pred is None else f'@{pred} '}ld.global.{cache}.v2.b32 {{{r[0]}, {r[1]}}}, [{addr}+{off}];")"""),
    ],
    "row_f16.py": [
        ("return ldg2(self.p, base, None, off) if self.e4 else \\\n",
         "return ldg2(self.p, base, None, off, cache=self.weight_cache) if self.e4 else \\\n"),
        ("return ldg2(self.p, base, None, off) if self.e4 else ldg4(self.p, base, None, off, cache=self.weight_cache)",
         "return ldg2(self.p, base, None, off, cache=self.weight_cache) if self.e4 else ldg4(self.p, base, None, off, cache=self.weight_cache)"),
        ('weight_cache="nc", reload_residual=False, paired_xy=False):\n    """H = SiLU(X @ W1^T) [C/32 groups x 128]',
         'weight_cache="nc", reload_residual=None, paired_xy=False):\n    """H = SiLU(X @ W1^T) [C/32 groups x 128]'),
        ("    reread = (e4 or reload_residual) and not up\n",
         "    reread = (e4 if reload_residual is None else reload_residual) and not up   # None: the rule of before\n"),
    ],
    "wide_gemm.py": [
        ("max_regs=None, bm=192, res=False, wide_stage=False):",
         "max_regs=None, bm=192, res=False, wide_stage=False, by_cols=False):"),
        ('    row0, col0 = p.mul32(p.special("ctaid.x"), BM), p.mul32(p.special("ctaid.y"), bn)\n',
         '    cta_row, cta_col = ("ctaid.y", "ctaid.x") if by_cols else ("ctaid.x", "ctaid.y")\n'
         '    row0, col0 = p.mul32(p.special(cta_row), BM), p.mul32(p.special(cta_col), bn)\n'),
    ],
    # (old, new, n): a text that stands n times
    "glob_wide.py": [
        ('def make_global_attn_wide(cfg: KernelConfig, prec="f16", max_regs=None):',
         'def make_global_attn_wide(cfg: KernelConfig, prec="f16", max_regs=None, warps=12):'),
        ("""    name = f"global_attn_wide_{'e4m3' if e4 else 'f16_k16'}_ptx"\n""",
         """    assert warps in (4, 8, 12, 16)\n"""
         """    WARPS, KEYS = warps, 8 * warps          # the module's 12 and 96 by default\n"""
         """    name = f"global_attn_wide_{'e4m3' if e4 else 'f16_k16'}{'' if warps == 12 else f'_w{warps}'}_ptx"\n"""),
        ("for ks in range(3)", "for ks in range(KEYS // 32)", 4),
        ("for kt in range(6)]", "for kt in range(KEYS // 16)]"),
    ],
    "block_e4m3.py": [
        ("""V_ROW = 32 * 32 + 8            # V[y][channel][32 pixels]; +8 B moves consecutive rows to other banks
E_ROW = 32 * 8 + 8             # E[y][channel][x tile][left, right]: the pixels next to each 8-pixel tile
V_OFF = 0
E_OFF = PAD_H * V_ROW          # 18576
W1_OFF = E_OFF + PAD_H * E_ROW + 8   # 23336 -> 16-byte aligned below
W1_OFF = (W1_OFF + 15) & ~15
W2_OFF = W1_OFF + 4096
SHARED = W2_OFF + 4096
""", """def set_row_pad(pad=8):
    global V_ROW, E_ROW, V_OFF, E_OFF, W1_OFF, W2_OFF, SHARED
    V_ROW = 32 * 32 + pad          # V[y][channel][32 pixels]; +8 B moves consecutive rows to other banks
    E_ROW = 32 * 8 + pad           # E[y][channel][x tile][left, right]: the pixels next to each 8-pixel tile
    V_OFF = 0
    E_OFF = PAD_H * V_ROW          # 18576
    W1_OFF = E_OFF + PAD_H * E_ROW + 8   # 23336 -> 16-byte aligned below
    W1_OFF = (W1_OFF + 15) & ~15
    W2_OFF = W1_OFF + 4096
    SHARED = W2_OFF + 4096


set_row_pad()
"""),
        ('def make_block_c32_e4m3(cfg: KernelConfig, source="std", head=False, avg_out=False, max_regs=None, io8=False):',
         'def make_block_c32_e4m3(cfg: KernelConfig, source="std", head=False, avg_out=False, max_regs=None, io8=False, row_pad=8):'),
        ("""    assert cfg.target in ("sm_89", "sm_120") and source in SOURCES\n""",
         """    assert cfg.target in ("sm_89", "sm_120") and source in SOURCES and row_pad in (0, 8, 16, 24)\n"""
         """    set_row_pad(row_pad)\n"""),
    ],
}


def main():
    for name, edits in EDITS.items():
        text = (VENDOR / name).read_text(encoding="utf-8")
        applied = 0
        for old, new, *times in edits:
            if text.count(old) == (times[0] if times else 1):
                text = text.replace(old, new); applied += 1
        # row_f16.py: the weights line exists in one of two spellings (one line or continued)
        need = len(edits) - (1 if name == "row_f16.py" else 0)
        if applied != need:
            raise SystemExit(f"{name}: {applied} of {need} edits found their place; the vendored file changed")
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / name).write_text(text, encoding="utf-8", newline="\n")
        print(f"{name}: {applied} edits")


if __name__ == "__main__":
    main()
