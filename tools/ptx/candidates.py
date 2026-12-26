"""Makes the candidate pack the kernel tuner (tune_ptx.py) searches: variants of nr-dropin's PTX kernels as text.

usage:  python tools/ptx/candidates.py [--out native/build/packs/dev] [--families <regex>] [--no-ptxas]
        python tools/ptx/candidates.py --join <pack folder> ... --out <folder> [--families <regex>]
                                                                             one pack from families of packs made before
                                                                             (nothing is generated or assembled again)
        python tools/ptx/candidates.py --verify-defaults      every kernel of the package, generated through
                                                                             this track's generator copies, has the SHA-256
                                                                             that native/build/ptx/stats.json records

This runs where the generators and ptxas are (a development machine). The tuner runs where only the display driver and
Python are (a tester's machine) and reads the pack: index.json and ptx/<sha>.ptx, also as one zip beside the folder.

Why the candidates are made here and shipped as text, and not generated on the card:
  - two variants whose options differ can assemble to the same machine code (a register limit above what the kernel
    needs, an option that does not apply to a mode). Only an assembler shows it, and a tester has none. Here every
    variant is assembled for the kernel's own architecture and for sm_120 with the entry point renamed to one name,
    and a variant whose module equals an earlier one's is listed as its duplicate ("same_as"), per architecture. The
    tuner skips it on that architecture. (A heuristic, as in nr-dropin's own tuner: the driver compiles the text
    itself. Variants with equal modules under ptxas are the ones a compiler cannot tell apart.)
  - the set that was timed is then a file with a SHA-256, the same on every tester's card, and the engine can embed
    exactly that set (ptx.cuh): a plan names a member of it and never brings code of its own.
  - on the card the tuner still drops what is the same *text* after the register limit of an sm_75 kernel is removed
    for a newer card (as nr-dropin's loader does there).

A family is one step of the frame (one launch, or the two launches of a split product and its sum) at the shapes the
1080p frame has (the by_shape keys of nr-dropin's profile on this project's development card). Per variant the pack
holds the launches: PTX file, entry point, grid, threads per block and arguments (buffer names and numbers) per shape.
Buffers are described, not shipped: the tuner fills them with the same pseudo-random finite values everywhere.
An argument is a buffer's name (its address), a number (32 bits) or null (a pointer the kernel does not use).

Families:
  wide_expand_<f16|e4m3>, wide_contract_<f16|e4m3>, wide_qkv_<f16|e4m3>   the three wide products of the global blocks
       (wide_gemm.py): tile bm x bn against the card's SM count, 32- or 64-byte stages, register limit, launch order,
       and for contract the number of K slices (which changes the sums: the tuner's identity check must refuse it)
  frag_silu_k8, frag_part_k8, frag_plain_k8    the same three products on sm_75 (frag_gemm.py, m16n8k8): the options the
       vendored tuner searches, and the tile and launch order it leaves fixed
  wide_project_f16, frag_res_k8    the fourth product of a global block (projection + residual), FP16
  row_c256_value_e4m3, row_c256_qkv_e4m3, row_c128_value_e4m3   one block family, FP8 (row_f16.py): the cache operator of
       the weight loads (the tester's first knob: ldg2 took none), the residual reload (his second: it was forced on for
       FP8), rows per block, register limit
  global_attention_<f16|e4m3>    the global blocks' attention (glob_wide.py): the warps of a block (4, 8, 12, 16: a block takes
       16 queries a warp against tiles of 8 keys a warp, so this is the query tile, the key tile and the grid), register limit
  block_c32_<lift_avg|std|up|up_head>_e4m3    the fused 32-channel blocks of the FP8 path (block_e4m3.py): register limit,
       and the bytes that move consecutive rows of the block's shared tables to other banks. The tile (32 x 16 pixels,
       4 warps) is the kernel's design and has no option
"""
import argparse, hashlib, json, re, runpy, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MINE = ROOT / "native" / "build" / "ptx_gen"            # copies of three generators with more options (gen/make.py writes them)
VENDOR = ROOT / "vendor" / "nr-dropin" / "tools" / "ptx_gen"
if not all((MINE / n).is_file() for n in ("wide_gemm.py", "glob_wide.py", "block_e4m3.py")):   # build output: made from the vendored generators on first use
    subprocess.run([sys.executable, str(HERE / "gen" / "make.py")], check=True)
sys.path[:0] = [str(MINE), str(VENDOR), str(ROOT / "tools" / "ptx")]
import build as ptxbuild                                 # tools/ptx/build.py: ptxas_path, assemble, uncapped
import manifest
from ptxgen import KernelConfig
import block_e4m3, frag_gemm, glob_wide, row_f16, wide_gemm

TOKENS = 540                                             # 1080p: 1920x1152 working size, 64x64 pixels a token


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Pack:
    def __init__(self, ptxas):
        self.ptxas, self.texts, self.families, self.modules = ptxas, {}, [], {}
        self.tmp = Path(tempfile.mkdtemp(prefix="nrcand_"))

    def text(self, source):
        """Registers a PTX text; returns its file name in the pack."""
        source = source.replace("\r\n", "\n")
        name = sha(source)[:20] + ".ptx"
        self.texts[name] = source
        return name

    def assembled(self, source, entry, arch):
        """ptxas's figures for a text and the SHA-256 of its module with the entry point renamed (None without ptxas)."""
        if not self.ptxas:
            return None
        key = (sha(source), arch)
        if key not in self.modules:
            text = source.replace(entry, "nr_candidate")
            if arch != "sm_75":
                text = ptxbuild.uncapped(text, entry)
            src, out = self.tmp / "c.ptx", self.tmp / "c.cubin"
            src.write_text(text, encoding="utf-8", newline="\n")
            try:
                stats = ptxbuild.assemble(self.ptxas, arch, src, out)
                stats["module"] = hashlib.sha256(out.read_bytes()).hexdigest()
            except RuntimeError as e:
                stats = {"error": str(e).strip().splitlines()[-1][:200]}
            self.modules[key] = stats
        return self.modules[key]


def arches(target):
    return [target] if target == "sm_120" else [target, "sm_120"]


def launch(pack, source, entry, threads, grids, args, target):
    row = {"ptx": pack.text(source), "entry": entry, "threads": threads, "grid": grids, "args": args}
    if pack.ptxas:
        row["ptxas"] = {a: pack.assembled(source, entry, a) for a in arches(target)}
    return row


def finish(pack, family):
    """Marks duplicates: a variant all of whose launches have the same modules as an earlier variant's, with the same grids."""
    for arch in arches(family["target"]):
        seen = {}
        for v in family["variants"]:
            if not pack.ptxas:
                continue
            mods = tuple((l["ptxas"][arch].get("module"), json.dumps(l["grid"], sort_keys=True), l["threads"],
                          json.dumps(l["args"], sort_keys=True)) for l in v["launches"])
            if any(m[0] is None for m in mods):
                v.setdefault("ptxas_failed", []).append(arch)
                continue
            if mods in seen:
                v.setdefault("same_as", {})[arch] = seen[mods]
            else:
                seen[mods] = v["name"]
    pack.families.append(family)


def expect_shipped(text, name, stats):
    """The default variant must be the kernel nr-dropin ships: same SHA-256 as native/build/ptx/stats.json."""
    if stats is not None and name in stats and stats[name]["sha256"] != sha(text.replace("\r\n", "\n")):
        raise SystemExit(f"{name}: the default variant is not the text of stats.json")


# ---- the wide products of the global blocks (sm_80 FP16 m16n8k16, sm_89 E4M3 m16n8k32) -------------------------------
def wide_family(pack, prec, kind, stats, tokens):
    e4 = prec == "e4m3"
    target = "sm_89" if e4 else "sm_80"
    cfg = KernelConfig(target=target)
    M = tokens
    N, K = {"expand": (4096, 1024), "contract": (1024, 4096), "qkv": (3072, 1024), "project": (1024, 1024)}[kind]
    esz = 1 if e4 else 2
    shape = f"{M}x{N}x{K}"
    default = {"expand": dict(bm=192, bn=128), "contract": dict(bm=192, bn=128, splits=4),
               "qkv": dict(bm=96, bn=192) if e4 else dict(bm=144, bn=128, wide_stage=True),
               "project": dict(bm=96, bn=128)}[kind]                # FP16 only: nr-dropin's E4M3 path projects with another kernel
    buffers = {"A": ["e4m3" if e4 else "f16", M * K * esz, 1], "B": ["e4m3" if e4 else "f16", N * K * esz, 8]}
    if kind == "expand":
        buffers["Out"] = ["out", M * N * (1 if e4 else 2), 1]
        check = ["Out"]
    elif kind == "qkv":
        buffers["Out"] = ["out", M * N * 2, 1]
        check = ["Out"]
    elif kind == "project":
        buffers.update(Out=["out", M * N * 2, 1], Res=["f16", M * N * 2, 1], Gain=["f16", N * 2, 1])
        check = ["Out"]
    else:
        buffers.update(Part=["out", 8 * M * N * 2, 1], Out=["out", M * N * 2, 1], Res=["f16", M * N * 2, 1], Gain=["f16", N * 2, 1])
        check = ["Out"]
        if e4:
            buffers["Out8"] = ["out", M * N, 1]
            check.append("Out8")
    sum_name, sum_text = wide_gemm.make_wide_sum(KernelConfig(target="sm_89" if e4 else "sm_75"), o8=e4)

    def variant(bm, bn, wide_stage=False, max_regs=64, by_cols=False, splits=None, single=False):
        if N % bn or bm // 48 * bn > 1024:
            return None
        stage = ((64, 2) if wide_stage else (32, 3))
        if stage[1] * (bm + bn) * stage[0] > 48 * 1024:          # static shared memory above what a block gets without opt-in
            return None
        name = f"bm{bm}_bn{bn}" + ("_ws" if wide_stage else "") + ("" if max_regs == 64 else f"_r{max_regs or 'free'}") + \
               ("_cols" if by_cols else "") + (f"_s{splits}" if splits and splits != default.get("splits") else "") + ("_single" if single else "")
        rows, cols = -(-M // bm), N // bn
        grid2 = [cols, rows] if by_cols else [rows, cols]
        threads = bm // 48 * bn
        options = dict(bm=bm, bn=bn, wide_stage=wide_stage, max_regs=max_regs, by_cols=by_cols)
        if kind == "contract" and single:                        # one product over all of K with the residual inside: other sums
            entry, text = wide_gemm.make_wide_gemm(cfg, prec, bn, False, False, False, max_regs, bm, True, wide_stage, by_cols)
            return {"name": name, "options": dict(options, single=True), "launches": [
                launch(pack, text, entry, threads, {shape: grid2 + [1]}, {shape: ["A", "B", "Out", M, N, K, K, "Res", "Gain"]}, target)]}
        if kind == "contract":
            k_per = ((K // splits) + 31) & ~31
            entry, text = wide_gemm.make_wide_gemm(cfg, prec, bn, True, False, False, max_regs, bm, False, wide_stage, by_cols)
            total = M * N
            return {"name": name, "options": dict(options, splits=splits), "launches": [
                launch(pack, text, entry, threads, {shape: grid2 + [splits]}, {shape: ["A", "B", "Part", M, N, K, k_per]}, target),
                launch(pack, sum_text, sum_name, 256, {shape: [(total + 2047) // 2048, 1, 1]},
                       {shape: ["Part", "Out", "Res", "Gain", "Out8" if e4 else None, N, total, splits]}, target)]}
        if kind == "project":
            entry, text = wide_gemm.make_wide_gemm(cfg, prec, bn, False, False, False, max_regs, bm, True, wide_stage, by_cols)
            return {"name": name, "options": options, "launches": [
                launch(pack, text, entry, threads, {shape: grid2 + [1]}, {shape: ["A", "B", "Out", M, N, K, K, "Res", "Gain"]}, target)]}
        entry, text = wide_gemm.make_wide_gemm(cfg, prec, bn, False, kind == "expand", kind == "expand" and e4, max_regs, bm, False, wide_stage, by_cols)
        return {"name": name, "options": options, "launches": [
            launch(pack, text, entry, threads, {shape: grid2 + [1]}, {shape: ["A", "B", "Out", M, N, K, K]}, target)]}

    first = variant(**default)
    expect_shipped(pack.texts[first["launches"][0]["ptx"]], first["launches"][0]["entry"], stats)
    variants, names = [first], {first["name"]}

    def add(**options):
        v = variant(**{**default, **options})
        if v and v["name"] not in names:
            variants.append(v); names.add(v["name"])

    for bm in (48, 96, 144, 192):                               # launch geometry: the tile against the SM count
        for bn in (128, 192, 256):
            for ws in (False, True):
                add(bm=bm, bn=bn, wide_stage=ws)
    for regs in (None, 80, 96, 128):                            # the register limit (64 in every shipped wide kernel)
        add(max_regs=regs)
    for bm, bn in ((96, 128), (96, 256), (144, 128), (48, 256)):
        add(bm=bm, bn=bn, max_regs=None)
    add(by_cols=True)                                           # launch order: blocks that share rows of A side by side
    add(bm=96, bn=128, by_cols=True)
    if kind == "contract":                                      # other K slices: other sums, so the identity check refuses them
        add(splits=2); add(splits=8); add(single=True)
    finish(pack, {"name": f"wide_{kind}_{prec}", "target": target, "min_sm": 89 if e4 else 80, "generator": "wide_gemm.py",
                  "about": {"expand": "global block, expand: SiLU(A @ B^T)", "contract": "global block, contract: K slices and their sum + residual",
                            "qkv": "global block, QKV: A @ B^T", "project": "global block, projection: A @ B^T + residual * gain"}[kind]
                           + (", E4M3 m16n8k32" if e4 else ", FP16 m16n8k16"),
                  "shapes": [{"shape": shape, "per_frame": 8, "buffers": buffers, "check": check}],
                  "default": first["name"], "variants": variants})


# ---- the same products on sm_75 (m16n8k8), weights in fragment order -------------------------------------------------
def frag_family(pack, mode, stats, tokens):
    cfg = KernelConfig(target="sm_75")
    M = tokens
    N, K, splits = {"silu": (4096, 1024, 1), "part": (1024, 4096, 2), "plain": (3072, 1024, 1), "res": (1024, 1024, 1)}[mode]
    shape = f"{M}x{N}x{K}"
    buffers = {"A": ["f16", M * K * 2, 1], "B": ["f16", N * K * 2, 8]}
    if mode == "part":
        buffers.update(Part=["out", 4 * M * N * 2, 1], Out=["out", M * N * 2, 1], Res=["f16", M * N * 2, 1], Gain=["f16", N * 2, 1])
    else:
        buffers["Out"] = ["out", M * N * 2, 1]
    if mode == "res":
        buffers.update(Res=["f16", M * N * 2, 1], Gain=["f16", N * 2, 1])
    sum_name, sum_text = wide_gemm.make_wide_sum(cfg, o8=False)
    base = dict(bm=128, bn=64, mr=1, nc=2, staged=True, unroll=1, max_regs=64)   # the shipped staged kernel (unroll acts on direct loads only)

    def variant(name, by_cols=None, splits_=None, **changes):
        o = {**base, **changes}
        s = splits_ or splits
        k_per = K if s == 1 else ((K // s) + 31) & ~31
        warps = o["bm"] // (16 * o["mr"]) * (o["bn"] // (32 * o["nc"]))
        if o["bm"] % (16 * o["mr"]) or o["bn"] % (32 * o["nc"]) or N % o["bn"] or warps > 32:
            return None
        if o["staged"] and (o["bn"] * 4) % (32 * warps):
            return None
        if not o["staged"] and k_per % (32 * o["unroll"]):
            return None
        try:
            entry, text = frag_gemm.make_frag_gemm(cfg, mode=mode, **o)
        except (AssertionError, ValueError):
            return None
        cols_first = (1 if M > N else 0) if by_cols is None else by_cols          # nr-dropin's rule: v2_frag_gemm
        rows, cols = -(-M // o["bm"]), N // o["bn"]
        grid = ([cols, rows] if cols_first else [rows, cols]) + [s]
        out = "Part" if mode == "part" else "Out"
        res = ["Res", "Gain"] if mode == "res" else [None, None]
        launches = [launch(pack, text, entry, 32 * warps, {shape: grid}, {shape: ["A", "B", out, *res, M, N, K, k_per, cols_first]}, "sm_75")]
        if mode == "part":
            total = M * N
            launches.append(launch(pack, sum_text, sum_name, 256, {shape: [(total + 2047) // 2048, 1, 1]},
                                   {shape: ["Part", "Out", "Res", "Gain", None, N, total, s]}, "sm_75"))
        return {"name": name, "options": dict(o, by_cols=cols_first, splits=s), "launches": launches}

    first = variant("staged")
    shipped = f"gemm_frag_f16_k8_128x64_staged{'' if mode == 'plain' else '_' + mode}_ptx"
    expect_shipped(pack.texts[first["launches"][0]["ptx"]], shipped, stats)
    variants = [first]

    def add(name, **changes):
        v = variant(name, **changes)
        if v:
            variants.append(v)

    # the vendored tuner's search (autotune_sm75.py, CONFIGS), same names
    add("staged-r72", max_regs=72); add("staged-r80", max_regs=80); add("staged-a-ca", a_cache="ca"); add("staged-b-cg", b_cache="cg")
    add("staged-early-a", prefetch_a=True, max_regs=80); add("direct-u1", staged=False, max_regs=72)
    for staged in (True, False):
        for mr, nc in ((1, 2), (2, 1)):
            for group in (1, 2, 4):
                if (mr, group) != (1, 1):
                    add(f"{'staged' if staged else 'direct'}-m{mr}-g{group}", staged=staged, mr=mr, nc=nc, b_group=group, max_regs=80 if mr == 2 else 72)
    add("early-a-g2-r80", prefetch_a=True, b_group=2, max_regs=80); add("early-a-g2-r96", prefetch_a=True, b_group=2, max_regs=96)
    add("direct-g2-r64", staged=False, b_group=2, max_regs=64); add("direct-g2-r80", staged=False, b_group=2, max_regs=80)
    for regs in (64, 72, 80):
        add(f"direct-u2-r{regs}", staged=False, unroll=2, max_regs=regs)
    # what it leaves fixed: the tile, the warps per block, the launch order (the tester's notes)
    for bm, bn in ((64, 64), (64, 128), (128, 128), (256, 64)):
        for staged in (True, False):
            add(f"{'staged' if staged else 'direct'}-{bm}x{bn}", bm=bm, bn=bn, staged=staged, max_regs=72)
    add("staged-128x128-m2", bm=128, bn=128, mr=2, nc=2, max_regs=96)
    add("staged-cols" if not (M > N) else "staged-rows", by_cols=0 if M > N else 1)
    if mode == "part":
        add("staged-s4", splits_=4); add("staged-s1", splits_=1)
    finish(pack, {"name": f"frag_{mode}_k8", "target": "sm_75", "min_sm": 75, "generator": "frag_gemm.py",
                  "about": {"silu": "global block, expand", "part": "global block, contract: K slices and their sum + residual",
                            "plain": "global block, QKV", "res": "global block, projection + residual * gain"}[mode]
                           + ", FP16 m16n8k8, weights in fragment order",
                  "shapes": [{"shape": shape, "per_frame": 8, "buffers": buffers, "check": ["Out"]}],
                  "default": first["name"], "variants": variants})


# ---- one block family: the FP8 row kernels (feed-forward of a 128- or 256-channel block and the projection behind it) --
def row_family(pack, C, follow, stats, rows):
    cfg = KernelConfig(target="sm_89")
    n2 = C * {"value": 1, "qkv": 3}[follow]
    shipped = f"ffn_row_c{C}_{follow}_e4m3_ptx"
    base = dict(rounds=1 if C == 256 else 2, warps=4 if C == 256 else 8, max_regs=168 if C == 256 else 128,
                weight_cache="nc", reload_residual=None)
    shape = f"{rows}x{C}x{4 * C}"
    out2 = rows * n2 * (1 if follow == "value" else 2)
    buffers = {"X": ["f16", rows * C * 2, 1], "W1": ["e4m3", 4 * C * C, 2], "Wmid": ["e4m3", 128 * C, 2], "W3": ["e4m3", C * C, 2],
               "Gain": ["f16", C * 2, 1], "W4": ["e4m3", n2 * C, 2], "Y": ["out", rows * C * 2, 1], "Out2": ["out", out2, 1]}
    width = {8640: 120, 34560: 240}.get(rows, 1)

    def variant(name, **changes):
        o = {**base, **changes}
        entry, text = row_f16.make_ffn_row(cfg, "e4m3", C, n2, False, **o)
        span = 16 * o["warps"] * o["rounds"]
        return {"name": name, "options": o, "launches": [
            launch(pack, text, entry, 32 * o["warps"], {shape: [-(-rows // span), 1, 1]},
                   {shape: ["X", None, None, "W1", "Wmid", "W3", "Gain", "W4", "Y", "Out2", rows, width]}, "sm_89")]}

    first = variant("shipped")
    expect_shipped(pack.texts[first["launches"][0]["ptx"]], shipped, stats)
    variants = [first]
    for cache in ("ca", "cg"):                                   # the tester's first knob
        variants.append(variant(f"w-{cache}", weight_cache=cache))
    variants.append(variant("keep-residual", reload_residual=False))   # his second: the residual stays in registers
    variants.append(variant("keep-residual-w-ca", reload_residual=False, weight_cache="ca"))
    for regs in (None, 96, 128, 168, 200):
        if regs != base["max_regs"]:
            variants.append(variant(f"r{regs or 'free'}", max_regs=regs))
    variants.append(variant("keep-residual-rfree", reload_residual=False, max_regs=None))
    for rounds, warps in ((1, 4), (2, 4), (4, 4), (1, 8), (2, 8), (4, 8), (1, 2), (2, 2), (4, 2)):
        if (rounds, warps) != (base["rounds"], base["warps"]):
            variants.append(variant(f"rounds{rounds}-warps{warps}", rounds=rounds, warps=warps))
            variants.append(variant(f"rounds{rounds}-warps{warps}-rfree", rounds=rounds, warps=warps, max_regs=None))
    finish(pack, {"name": f"row_c{C}_{follow}_e4m3", "target": "sm_89", "min_sm": 89, "generator": "row_f16.py",
                  "about": f"feed-forward of a {C}-channel block and its {follow} projection, E4M3 m16n8k32, weights read in place",
                  "shapes": [{"shape": shape, "per_frame": 2, "buffers": buffers, "check": ["Y", "Out2"]}],
                  "default": "shipped", "variants": variants})


# ---- the global blocks' attention (sm_80 FP16 m16n8k16, sm_89 E4M3 m16n8k32) -----------------------------------------
def attn_family(pack, prec, stats, tokens):
    e4 = prec == "e4m3"
    target = "sm_89" if e4 else "sm_80"
    cfg = KernelConfig(target=target)
    heads = 32
    shape = f"{tokens}x{heads * 32}x32"                       # tokens x channels x head width: the engine's name for it (ptx_pick)
    buffers = {"Qkv": ["f16", tokens * 3 * heads * 32 * 2, 1], "Temp": ["f16", heads * 2, 8],
               "Out": ["out", tokens * heads * 32 * (1 if e4 else 2), 1]}

    def variant(warps=12, max_regs=80):
        name = ("shipped" if warps == 12 else f"w{warps}") + ("" if max_regs == 80 else f"_r{max_regs or 'free'}")
        entry, text = glob_wide.make_global_attn_wide(cfg, prec, max_regs, warps)
        return {"name": name, "options": dict(warps=warps, queries=16 * warps, keys=8 * warps, max_regs=max_regs), "launches": [
            launch(pack, text, entry, 32 * warps, {shape: [-(-tokens // (16 * warps)), heads, 1]},
                   {shape: ["Qkv", "Temp", "Out", tokens, heads]}, target)]}

    first = variant()
    expect_shipped(pack.texts[first["launches"][0]["ptx"]], first["launches"][0]["entry"], stats)
    variants = [first]
    for warps in (12, 4, 8, 16):                                # the tile: queries and keys per block, and the grid with them
        for regs in (80, None, 64, 96, 128):                    # the register limit (80 in both shipped kernels)
            if (warps, regs) != (12, 80):
                variants.append(variant(warps, regs))
    finish(pack, {"name": f"global_attention_{prec}", "target": target, "min_sm": 89 if e4 else 80, "generator": "glob_wide.py",
                  "about": "global block, cosine attention of all tokens, " + ("E4M3 m16n8k32" if e4 else "FP16 m16n8k16"),
                  "shapes": [{"shape": shape, "per_frame": 8, "buffers": buffers, "check": ["Out"]}],
                  "default": "shipped", "variants": variants})


# ---- the fused 32-channel blocks of the FP8 path (sm_89 E4M3 m16n8k32): one launch is a whole block ------------------
def block_family(pack, kind, stats, tokens):
    cfg = KernelConfig(target="sm_89")
    source, head, avg, regs0, per_frame, full = {"lift_avg": ("lift", False, True, 168, 1, True), "std": ("std", False, False, 168, 3, False),
                                                 "up": ("up", False, False, None, 1, False), "up_head": ("up", True, False, 168, 1, True)}[kind]
    scale = (tokens / TOKENS) ** 0.5                            # the 1080p frame's sizes, for another token count in proportion
    W, H = (int(1920 * scale) & ~31, int(1152 * scale) & ~15) if full else (int(960 * scale) & ~31, int(576 * scale) & ~15)
    shape = f"{W}x{H}x32"
    small = lambda nbytes, kind_="e4m3": [kind_, nbytes, per_frame]     # a block's own weights: one copy per launch of the frame
    buffers = {"W1": small(4096), "W2": small(4096), "FfnGain": small(64, "f16"), "Wv": small(1024), "Toep": small(8192),
               "Wo": small(1024), "AttnGain": small(64, "f16"), "Out": ["out", W * H * (8 if head else 32) + 64, 1]}
    check = ["Out"]
    if source == "lift":
        buffers.update(X=["e4m3", W * H * 16, 1], Lift=small(512), Skip=["out", (W // 2) * (H // 2) * 32, 1])
        check.append("Skip")
    elif source == "std":
        buffers["X"] = ["e4m3", W * H * 32, 1]
    else:
        buffers.update(X=["e4m3", (W // 2) * (H // 2) * 32, 1], Skip=["e4m3", W * H * 32, 1], InGain=small(64, "f16"), SkipGain=small(64, "f16"))
    if head:
        buffers["Head"] = small(128)
    order = ["X", "Skip", "InGain", "SkipGain", "Lift", "W1", "W2", "FfnGain", "Wv", "Toep", "Wo", "AttnGain", "Head", "Out"]   # PARAMS
    args = [n if n in buffers else None for n in order] + [W, H, 0x38383838]      # ctrl: four E4M3 ones (the lift's constant channels)

    def variant(max_regs=regs0, row_pad=8):
        name = "-".join(([] if max_regs == regs0 else [f"r{max_regs or 'free'}"]) + ([] if row_pad == 8 else [f"pad{row_pad}"])) or "shipped"
        entry, text = block_e4m3.make_block_c32_e4m3(cfg, source, head, avg, max_regs, True, row_pad)
        return {"name": name, "options": dict(max_regs=max_regs, row_pad=row_pad), "launches": [
            launch(pack, text, entry, 128, {shape: [W // 32, H // 16, 1]}, {shape: args}, "sm_89")]}

    first = variant()
    expect_shipped(pack.texts[first["launches"][0]["ptx"]], first["launches"][0]["entry"], stats)
    variants = [first]
    for regs in (regs0, None, 128, 168, 200, 255):
        for pad in (8, 0, 16, 24):
            if (regs, pad) != (regs0, 8):
                v = variant(regs, pad)
                if v["name"] not in {x["name"] for x in variants}:
                    variants.append(v)
    finish(pack, {"name": f"block_c32_{kind}_e4m3", "target": "sm_89", "min_sm": 89, "generator": "block_e4m3.py",
                  "about": f"a whole 32-channel block in one launch ({source} source{', head' if head else ''}{', 2x2 average out' if avg else ''}), "
                           "E4M3 m16n8k32, stored as E4M3",
                  "shapes": [{"shape": shape, "per_frame": per_frame, "buffers": buffers, "check": check}],
                  "default": "shipped", "variants": variants})


FAMILIES = (
    [(f"wide_{k}_{p}", lambda pack, stats, t, k=k, p=p: wide_family(pack, p, k, stats, t)) for p in ("f16", "e4m3") for k in ("expand", "contract", "qkv")] +
    [(f"frag_{m}_k8", lambda pack, stats, t, m=m: frag_family(pack, m, stats, t)) for m in ("silu", "part", "plain")] +
    [("wide_project_f16", lambda pack, stats, t: wide_family(pack, "f16", "project", stats, t)),
     ("frag_res_k8", lambda pack, stats, t: frag_family(pack, "res", stats, t))] +
    [("row_c256_value_e4m3", lambda pack, stats, t: row_family(pack, 256, "value", stats, 16 * t)),
     ("row_c256_qkv_e4m3", lambda pack, stats, t: row_family(pack, 256, "qkv", stats, 16 * t)),
     ("row_c128_value_e4m3", lambda pack, stats, t: row_family(pack, 128, "value", stats, 64 * t))] +
    [(f"global_attention_{p}", lambda pack, stats, t, p=p: attn_family(pack, p, stats, t)) for p in ("f16", "e4m3")] +
    [(f"block_c32_{k}_e4m3", lambda pack, stats, t, k=k: block_family(pack, k, stats, t)) for k in ("lift_avg", "std", "up", "up_head")])


def verify_defaults():
    """Every kernel of the package through this track's generator copies: the text must be the one stats.json records."""
    stats = {r["name"]: r for r in json.loads((ROOT / "native" / "build" / "ptx" / "stats.json").read_text(encoding="utf-8"))}
    tmp = Path(tempfile.mkdtemp(prefix="nrverify_"))
    bad = 0
    kernels = manifest.kernels()
    for k in kernels:
        script = (MINE / k.script) if (MINE / k.script).is_file() else (VENDOR / k.script)
        out = tmp / f"{k.name}.ptx"
        r = subprocess.run([sys.executable, "-c",
                            "import sys, runpy; sys.path[:0] = [sys.argv[1], sys.argv[2]]; s = sys.argv[3]; sys.argv = sys.argv[3:]; runpy.run_path(s, run_name='__main__')",
                            str(MINE), str(VENDOR), str(script), str(out), *k.args], capture_output=True, text=True)
        text = out.read_text(encoding="utf-8").replace("\r\n", "\n") if out.is_file() else ""
        if r.returncode or sha(text) != stats[k.name]["sha256"]:
            bad += 1
            print(f"DIFFERS  {k.name}  ({k.script}) {r.stderr.strip()[-200:]}")
    shutil.rmtree(tmp, ignore_errors=True)
    copies = sorted(p.name for p in MINE.glob("*.py") if p.name != "make.py")
    print(f"{len(kernels) - bad} of {len(kernels)} kernels have the SHA-256 of stats.json when generated through {', '.join(copies)} of this track")
    return bad


def write_pack(out, index, texts):
    """index.json, ptx/<name> and the zip beside the folder; the id is a hash of all of it."""
    if out.exists():
        shutil.rmtree(out)
    (out / "ptx").mkdir(parents=True)
    for name in sorted(texts):
        (out / "ptx" / name).write_text(texts[name], encoding="utf-8", newline="\n")
    index.pop("id", None)
    body = json.dumps(index, indent=1)
    index["id"] = hashlib.sha256((body + "".join(sorted(texts))).encode()).hexdigest()[:16]
    (out / "index.json").write_text(json.dumps(index, indent=1), encoding="utf-8", newline="\n")
    with zipfile.ZipFile(out.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(out / "index.json", "index.json")
        for name in sorted(texts):
            z.write(out / "ptx" / name, "ptx/" + name)
    print(f"pack {index['id']}: {len(index['families'])} families, {len(texts)} PTX texts, {out} and {out.with_suffix('.zip').name} ({out.with_suffix('.zip').stat().st_size >> 10} KB)")


def join(a):
    index, texts = None, {}
    for folder in a.join:
        part = json.loads((Path(folder) / "index.json").read_text(encoding="utf-8"))
        if index is None:
            index = {k: v for k, v in part.items() if k not in ("families", "id")}
            index["families"], index["joined_from"] = [], []
        index["joined_from"].append(part["id"])
        for f in part["families"]:
            if re.search(a.families, f["name"]) and f["name"] not in {x["name"] for x in index["families"]}:
                index["families"].append(f)
                for v in f["variants"]:
                    for l in v["launches"]:
                        texts[l["ptx"]] = (Path(folder) / "ptx" / l["ptx"]).read_text(encoding="utf-8")
    write_pack(Path(a.out), index, texts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "native" / "build" / "packs" / "dev"))
    ap.add_argument("--families", default="", help="regular expression on the family name")
    ap.add_argument("--tokens", type=int, default=TOKENS, help="tokens of the 1024-channel level (540 at 1080p)")
    ap.add_argument("--no-ptxas", action="store_true", help="no assembling: nothing is deduplicated by code")
    ap.add_argument("--verify-defaults", action="store_true")
    ap.add_argument("--join", nargs="+", default=[], help="pack folders to take the families from")
    a = ap.parse_args()
    if a.verify_defaults:
        sys.exit(1 if verify_defaults() else 0)
    if a.join:
        return join(a)
    ptxas = None if a.no_ptxas else ptxbuild.ptxas_path()
    if not ptxas and not a.no_ptxas:
        raise SystemExit("ptxas not found: set NR_PTXAS or CUDA_PATH, or pass --no-ptxas")
    stats_file = ROOT / "native" / "build" / "ptx" / "stats.json"
    stats = {r["name"]: r for r in json.loads(stats_file.read_text(encoding="utf-8"))} if stats_file.is_file() else None
    pack = Pack(ptxas)
    for name, make in FAMILIES:
        if re.search(a.families, name):
            make(pack, stats, a.tokens)
    shutil.rmtree(pack.tmp, ignore_errors=True)
    used = {l["ptx"] for f in pack.families for v in f["variants"] for l in v["launches"]}
    version = subprocess.run([ptxas, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[0] if ptxas else "not assembled"
    generators = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:16] + (" (this track's copy)" if p.parent == MINE else "")
                  for p in [(MINE / n) if (MINE / n).is_file() else (VENDOR / n)
                            for n in ("wide_gemm.py", "frag_gemm.py", "row_f16.py", "glob_wide.py", "block_e4m3.py", "e4m3_common.py", "ptxgen.py")]}
    index = {"format": 1, "what": "candidate variants of nr-dropin's PTX kernels for tune_ptx.py", "tokens": a.tokens,
             "ptxas": version, "generators": generators, "families": pack.families}
    for f in pack.families:
        dup = {a: sum(1 for v in f["variants"] if a in v.get("same_as", {})) for a in arches(f["target"])}
        print(f"{f['name']:24s} {len(f['variants']):3d} variants; same module as an earlier one: " + ", ".join(f"{n} on {a}" for a, n in dup.items()))
    write_pack(Path(a.out), index, {n: pack.texts[n] for n in used})


if __name__ == "__main__":
    main()
