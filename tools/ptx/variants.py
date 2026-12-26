"""Instruction-level variants of the engine's own kernels, made from the PTX that the engine DLL carries (track tune-var, round 5).

usage:  python tools/ptx/variants.py <engine.ptx> <out folder> [--arch sm_120] [--sets regs,cache,store,level,opt,unroll] [--files ptx|cubin]
                                     [--list] <part of a kernel's mangled name> ...
  <engine.ptx>: cuobjdump --extract-ptx all <engine dll> (an image without its PTX has none); --list: names and sizes only.

The kernel's own PTX is adapted, never written anew (AGENTS R1): the text of one entry, the variables it names, and one change:
  regs    .maxnreg <n>, or none where the kernel has one
  cache   one operator on every plain ld.global: .ca, .cg, .cs, .lu, .cv (not .nc: it needs memory that nobody writes during the
          launch, and several kernels here write the state they read); "-body" only behind the first barrier (the row loop, not the tables in front of it)
  store   the same for st.global: .cg, .cs, .wt
  unroll  the "nounroll" marks taken out: the assembler is then free to unroll
  level   ptxas --register-usage-level (needs cubins: the driver's assembler has no such option)
  near    a search's set: the register limits around what the assembler takes on its own, each at -O3 and -O1, and the few others that ever won
  opt     ptxas -O1, -O2 (the driver: CU_JIT_OPTIMIZATION_LEVEL)
Each text is assembled by ptxas for --arch; variants whose machine code (.text section) and register count are those of an earlier one are
dropped. Writes <n>/<label>.cubin, or .ptx with --files ptx (the driver's assembler: what an embedded text would become),
and list.txt in the form native/variants.cuh reads. Needs the CUDA toolkit (CUDA_PATH).
"""
import argparse, concurrent.futures, hashlib, os, re, struct, subprocess, sys
from pathlib import Path

ENTRY = re.compile(r"(?m)^(?:\.visible |\.weak )?\.entry ([\w$]+)")


def entries(text):
    """name -> (start, end) of every entry, by its braces."""
    out = {}
    for m in ENTRY.finditer(text):
        at, depth = text.index("{", m.end()), 0
        for b in re.compile(r"[{}]").finditer(text, at):
            depth += 1 if b.group() == "{" else -1
            if not depth:
                out[m.group(1)] = (m.start(), b.end())
                break
    return out


def short(name):
    return re.sub(r"^.*?engine_cu_[0-9a-f]{8}\d+", "", name)[:70]


def alone(text, name, span):
    """A module of one entry: the header, the module variables and functions it names, and its text without line marks."""
    body = text[span[0]:span[1]]
    head = "".join(m.group(0) + "\n" for m in re.finditer(r"(?m)^\.(?:version|target|address_size)[^\n]*", text))
    needed = [m.group(0) for m in re.finditer(r"(?m)^(?:\.visible |\.extern |\.weak )?\.(?:global|const|shared) [^;]*;", text[:200000] + text[200000:])
              if re.search(r"(?<![\w$])" + re.escape(re.search(r"([\w$]+)(?:\[[^]]*\])*\s*(?:=|;)", m.group(0)).group(1)) + r"(?![\w$])", body)]
    return head + "\n".join(needed) + "\n" + body + "\n"


def code_of(cubin):
    """(bytes of the .text section, registers) of a cubin with one kernel."""
    shoff, = struct.unpack_from("<Q", cubin, 40)
    size, count, names = struct.unpack_from("<HHH", cubin, 58)
    rows = [struct.unpack_from("<IIQQQQIIQQ", cubin, shoff + i * size) for i in range(count)]
    base = rows[names][4]
    for r in rows:
        name = cubin[base + r[0]:cubin.index(b"\0", base + r[0])]
        if name.startswith(b".text."):
            return cubin[r[4]:r[4] + r[5]]
    raise SystemExit("no .text section")


def variants(text, sets, used=128):
    """(label, PTX, ptxas options) of every variant; the first is the text as it is."""
    out = [("base", text, [])]
    brace = text.index("{", ENTRY.search(text).end())
    capped = re.search(r"\.maxnreg (\d+)\n?", text[:brace])
    if "regs" in sets:
        if capped:
            out.append(("regs-none", text[:capped.start()] + text[capped.end():], []))
        for n in (40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 176, 192, 224):
            clean = text[:capped.start()] + text[capped.end():] if capped else text
            at = clean.index("{", ENTRY.search(clean).end())
            out.append((f"regs-{n}", clean[:at] + f".maxnreg {n}\n" + clean[at:], []))
    loop = re.search(r"\bbar\.sync\b[^\n]*", text)
    if "cache" in sets:
        load = re.compile(r"\bld\.global\.(?=(?:v\d\.)?[a-z]+\d+\b)")
        for op in ("ca", "cg", "cs", "lu", "cv"):
            out.append((f"ld-{op}", load.sub(f"ld.global.{op}.", text), []))
            if loop:
                out.append((f"ld-{op}-body", text[:loop.start()] + load.sub(f"ld.global.{op}.", text[loop.start():]), []))
    if "store" in sets:
        store = re.compile(r"\bst\.global\.(?=(?:v\d\.)?[a-z]+\d+\b)")
        out += [(f"st-{op}", store.sub(f"st.global.{op}.", text), []) for op in ("cg", "cs", "wt")]
    if "near" in sets:                 # around the registers the assembler takes on its own (`used`), at both levels
        clean = text[:capped.start()] + text[capped.end():] if capped else text
        at = clean.index("{", ENTRY.search(clean).end())
        start = -(-used // 8) * 8
        for n in range(max(32, start - 40), min(252, start + 48) + 1, 8):
            limited = clean[:at] + f".maxnreg {n}\n" + clean[at:]
            out += [(f"regs-{n}", limited, []), (f"regs-{n}-opt-1", limited, ["-O1"])]
        if capped:
            out += [("regs-none", clean, []), ("regs-none-opt-1", clean, ["-O1"])]
        out += [("opt-1", text, ["-O1"]), ("level-0", text, ["-regUsageLevel", "0"]), ("level-6", text, ["-regUsageLevel", "6"]),
                ("plain", text, ["-allow-expensive-optimizations", "false"]), ("blocks", text, ["-no-bb-merge"])]
        load = re.compile(r"\bld\.global\.(?=(?:v\d\.)?[a-z]+\d+\b)")
        out += [(f"ld-{op}", load.sub(f"ld.global.{op}.", text), []) for op in ("ca", "cs")]
    if "unroll" in sets:
        out.append(("unroll-free", re.sub(r'\.pragma "nounroll";', "", text), []))
    if "level" in sets:
        out += [(f"level-{n}", text, ["-regUsageLevel", str(n)]) for n in range(11) if n != 5]
    if "opt" in sets:
        out += [("opt-1", text, ["-O1"]), ("opt-2", text, ["-O2"])]
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ptx"), p.add_argument("out"), p.add_argument("kernels", nargs="*")
    p.add_argument("--arch", default="sm_120"), p.add_argument("--sets", default="regs,cache,store,unroll,level,opt")
    p.add_argument("--files", choices=("cubin", "ptx"), default="cubin"), p.add_argument("--list", action="store_true")
    p.add_argument("--all", action="store_true", help="a name part may stand for several kernels")
    a = p.parse_args()
    text = re.sub(r"(?m)^[ \t]*\.loc\s[^\n]*\n", "", Path(a.ptx).read_text(encoding="latin-1"))
    text = re.sub(r"(?ms)^\.section .*?^\}\s*$", "", re.sub(r"(?m)^[ \t]*\.file\s[^\n]*\n", "", text))
    spans = entries(text)
    if a.list:
        for n, (s, e) in spans.items():
            print(e - s, short(n))
        return
    ptxas = str(Path(os.environ["CUDA_PATH"]) / "bin" / "ptxas.exe") if os.environ.get("CUDA_PATH") else "ptxas"
    out = Path(a.out).resolve()
    lines, jobs = [], []
    for part in a.kernels:
        names = [n for n in spans if part in n]
        if len(names) != 1 and not (a.all and names):
            sys.exit(f"{part}: {len(names)} kernels: " + ", ".join(short(n) for n in names[:8]))
        jobs += names
    for k, name in enumerate(dict.fromkeys(jobs)):
        names = [name]
        folder = out / f"{k}"
        folder.mkdir(parents=True, exist_ok=True)
        own = alone(text, names[0], spans[names[0]])

        def build(v):
            label, source, options = v
            src, dst = folder / f"{label}.ptx", folder / f"{label}.cubin"
            src.write_text(source, encoding="latin-1", newline="\n")
            r = subprocess.run([ptxas, "-arch=" + a.arch, "-v", *options, str(src), "-o", str(dst)], capture_output=True, text=True)
            return label, r.returncode, (r.stdout + r.stderr).strip(), dst, options

        print(short(names[0]))
        first = build(("base", own, []))
        used = int(re.search(r"Used (\d+) registers", first[2]).group(1)) if not first[1] else 128
        seen = {}
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for label, code, said, cubin, options in pool.map(build, variants(own, set(a.sets.split(",")), used)):
                if code:
                    print(f"  {label:16} refused: {said[:200]}")
                    continue
                m = re.search(r"Used (\d+) registers", said)
                spill = re.search(r"(\d+) bytes (?:lmem|local mem)|Local memory used : (\d+)", said)
                body = code_of(cubin.read_bytes())
                key = (hashlib.sha256(body).hexdigest(), m and m.group(1))
                note = f"  {label:16} {len(body) // 16:6} instructions, {m.group(1) if m else '?':>3} registers" + (f", {spill.group(1) or spill.group(2)} bytes of spill" if spill else "")
                if key in seen:
                    print(note + f"  = {seen[key]}")
                    continue
                seen[key] = label
                print(note)
                if a.files == "ptx" and options:
                    continue
                lines.append(f"{re.sub(r'^.*?engine_cu_[0-9a-f]{8}', '', names[0])} {label} {cubin.with_suffix('.' + a.files)}")
    (out / "list.txt").write_text("\n".join(lines) + "\n", encoding="ascii")
    print(f"{len(lines)} variants: {out / 'list.txt'}")


if __name__ == "__main__":
    main()
