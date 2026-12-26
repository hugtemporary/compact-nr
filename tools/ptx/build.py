"""Generates the PTX kernels of nr-dropin from the vendored generators and assembles each with ptxas.

usage:  python tools/ptx/build.py [--out native/build/ptx] [--only <regex>] [--jobs N] [--no-ptxas]
        python tools/ptx/build.py --embed native/ptx.cuh --embed-out native/build/ptx_embed.cpp [--embed-extra <folder>]

Per kernel it writes <name>.ptx (the generator's text, as nr-dropin embeds it), <name>.<arch>.cubin for the
architecture the kernel is written for, and <name>.sm_120.cubin for what a newer card runs: the same text without
the Turing register limit of the sm_75 kernels, as nr-dropin's engine loads it there. stats.json holds registers,
shared memory, spills, blocks per SM and the matrix instructions of every kernel.

It fails when a generator or ptxas fails, and when a kernel holds a matrix instruction its architecture must not use
(KERNELS K2: m16n8k8 on sm_75, m16n8k16 on sm_80, m16n8k32 E4M3 on sm_89). A kernel that spills more than its entry
allows is reported. ptxas: NR_PTXAS, or <CUDA_PATH>/bin/ptxas.exe. Generated PTX is build output and is not tracked (CONVENTIONS C2).

--embed is the engine's build step (native/compile.cmd runs it before nvcc): it builds only the kernels that the header
names in its `embedded[]` list and writes them, as text, into one C++ file that is linked into the DLL (native/ptx.cuh
reads the table). Nothing is read from disk at run time. --embed-extra adds every <variant>.ptx of a folder under its
file name (a tuner's candidates: the same entry point may come in several variants); their matrix instructions are
checked like the others'. Both MIT notices of vendor/nr-dropin go into the file as well.
"""
import argparse, hashlib, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import manifest
except ImportError:      # a copy of this file outside tools/ptx: the list of kernels stays the repository's
    root = next(d for d in HERE.parents if (d / "vendor" / "nr-dropin" / "tools" / "ptx_gen").is_dir())
    sys.path.insert(0, str(root / "tools" / "ptx"))
    import manifest

ROOT = manifest.ROOT
# The one sm_75 kernel that keeps a register limit on newer cards (nr-dropin's load_ptx: without it ptxas spills there).
KEEPS_LIMIT = {"mlp_split_l4_i8_k16_ptx": ".maxnreg 128"}
# Resident blocks per SM: threads, blocks, shared memory (bytes) and registers of one SM.
SM = {"sm_75": (1024, 16, 65536), "sm_80": (2048, 32, 167936), "sm_89": (1536, 24, 101376), "sm_120": (1536, 24, 101376)}


def ptxas_path():
    for c in (os.environ.get("NR_PTXAS"),
              os.environ.get("CUDA_PATH") and str(Path(os.environ["CUDA_PATH"]) / "bin" / "ptxas.exe"),
              r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\ptxas.exe"):
        if c and Path(c).is_file():
            return c
    return None


def uncapped(text, name):
    """The text a card newer than Turing is given for an sm_75 kernel."""
    if "\n.target sm_75\n" not in text:
        return text
    return re.sub(r"(?m)^\.maxnreg \d+$", KEEPS_LIMIT.get(name, ""), text)


def blocks_per_sm(arch, regs, smem, threads):
    max_threads, max_blocks, max_smem = SM[arch]
    per_block = (-(-regs // 8) * 8) * 32 * (threads // 32)
    return min(max_blocks, max_threads // threads, 65536 // per_block if per_block else max_blocks,
               max_smem // smem if smem else max_blocks)


def assemble(ptxas, arch, source, cubin):
    r = subprocess.run([ptxas, "-v", f"-arch={arch}", str(source), "-o", str(cubin)], capture_output=True, text=True)
    log = r.stdout + r.stderr
    if r.returncode:
        raise RuntimeError(f"ptxas -arch={arch} {source.name}:\n{log}")
    def num(pattern):
        m = re.search(pattern, log)
        return int(m.group(1)) if m else 0
    return {"regs": num(r"Used\s+(\d+)\s+registers"), "smem": num(r"(\d+)\s+bytes smem"),
            "spill_stores": num(r"(\d+)\s+bytes spill stores"), "spill_loads": num(r"(\d+)\s+bytes spill loads")}


def check_mma(name, arch, text):
    """The matrix instructions of a kernel's text; fails on one its architecture must not use (KERNELS K2)."""
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("//"))
    mma = sorted(set(re.findall(r"mma\.sync\.aligned\.(\S+)", code)))
    # Floating-point products only: the INT8 kernels of sm_75 use m8n8k16 on s8, which Turing has.
    fp = [i for i in mma if ".f16." in i or "e4m3" in i or "e5m2" in i]
    wrong = [i for i in fp if (arch == "sm_75" and i.split(".")[0] not in ("m16n8k8", "m8n8k4"))
             or (arch in ("sm_75", "sm_80") and ("e4m3" in i or "e5m2" in i or i.startswith("m16n8k32.")))]
    if wrong:
        raise RuntimeError(f"{name} ({arch}): matrix instruction not allowed there: {', '.join(wrong)}")
    return mma


def build_one(k, out, ptxas):
    ptx = out / f"{k.name}.ptx"
    r = subprocess.run([sys.executable, str(manifest.GEN / k.script), str(ptx), *k.args],
                       capture_output=True, text=True, cwd=manifest.GEN)
    if r.returncode or r.stdout.strip() != k.name:
        raise RuntimeError(f"{k.script} {' '.join(k.args)}: gave '{r.stdout.strip()}' for {k.name}\n{r.stderr}")
    text = ptx.read_text(encoding="utf-8")
    ptx.write_text(text, encoding="utf-8", newline="\n")      # the same bytes on every system: the generators write the platform's line ends
    mma = check_mma(k.name, k.arch, text)
    row = {"name": k.name, "arch": k.arch, "threads": k.threads, "bytes": len(text),
           "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(), "mma": mma,
           "dynamic_shared": int(m.group(1)) if (m := re.search(r"(?m)^// dynamic_shared (\d+)", text)) else 0}
    if ptxas:
        own = assemble(ptxas, k.arch, ptx, out / f"{k.name}.{k.arch}.cubin")
        newer_text = uncapped(text, k.name)
        newer_src = ptx if newer_text == text else out / f"{k.name}.uncapped.ptx"
        if newer_src != ptx:
            newer_src.write_text(newer_text, encoding="utf-8", newline="\n")
        newer = assemble(ptxas, "sm_120", newer_src, out / f"{k.name}.sm_120.cubin")
        # nr-dropin's limits were set with ptxas 12.9; another ptxas, and the driver's own compiler, place registers
        # differently. Over the limit is reported, not refused.
        row["over_spill"] = [f"{label}: {s['spill_stores']} / {s['spill_loads']} bytes, allowed {k.max_spill} / {2 * k.max_spill}"
                             for label, s in ((k.arch, own), ("sm_120", newer))
                             if s["spill_stores"] > k.max_spill or s["spill_loads"] > 2 * k.max_spill]
        row.update(own, blocks_per_sm=blocks_per_sm(k.arch, own["regs"], own["smem"] or row["dynamic_shared"], k.threads),
                   sm_120={**newer, "blocks_per_sm": blocks_per_sm("sm_120", newer["regs"], newer["smem"] or row["dynamic_shared"], k.threads)})
    return row


def embedded_names(header):
    """The kernel names of the header's `embedded[] = { "name", ... };` list (native/ptx.cuh)."""
    text = Path(header).read_text(encoding="utf-8")
    m = re.search(r"embedded\[\]\s*=\s*\{(.*?)\};", text, re.S)
    if not m:
        raise SystemExit(f"{header}: no `embedded[] = {{ ... }};` list")
    body = "\n".join(l.split("//")[0] for l in m.group(1).splitlines())
    names = re.findall(r'"(\w+)"', body)
    if not names or len(names) != len(set(names)):
        raise SystemExit(f"{header}: the embedded[] list is empty or names a kernel twice")
    return names


def _bytes(data):
    """A C array initializer for `data` plus a terminating zero, 40 values a line."""
    values = [str(b) for b in data] + ["0"]
    return ",\n".join(",".join(values[i:i + 40]) for i in range(0, len(values), 40))


def write_embed(target, sources, notices):
    """sources: dicts with name, entry, arch, text, threads, dynamic_shared, newer_maxnreg. One C++ file, no include."""
    lines = ["// Generated by tools/ptx/build.py --embed: nr-dropin's PTX kernels as text, for native/ptx.cuh. Build output: do not",
             "// edit, do not track. The kernels are made by the generators of vendor/nr-dropin (MIT; they derive in structure",
             "// from open-dlss, MIT): both notices are in nr_ptx_notices below and go with every binary that holds this file.",
             "struct NrPtxSource { const char *name, *entry, *arch, *text; unsigned bytes, threads, dynamic_shared, newer_maxnreg; };",
             ""]
    for i, s in enumerate(sources):
        lines.append(f"// {s['name']} ({s['arch']}, {len(s['text'])} bytes, sha256 {hashlib.sha256(s['text']).hexdigest()[:16]})")
        lines.append(f"static const char text{i}[] = {{\n{_bytes(s['text'])}}};")
    lines.append(f"static const char notices[] = {{\n{_bytes(notices)}}};")
    lines.append("extern \"C\" {")
    lines.append("extern const NrPtxSource nr_ptx_sources[] = {")
    for i, s in enumerate(sources):
        lines.append(f'    {{"{s["name"]}", "{s["entry"]}", "{s["arch"]}", text{i}, sizeof text{i} - 1, {s["threads"]}, {s["dynamic_shared"]}, {s["newer_maxnreg"]}}},')
    lines.append("};")
    lines.append(f"extern const unsigned nr_ptx_source_count = {len(sources)};")
    lines.append("extern const char* const nr_ptx_notices = notices;")
    lines.append("}")
    content = "\n".join(lines) + "\n"
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_file() or target.read_text(encoding="utf-8") != content:
        target.write_text(content, encoding="utf-8", newline="\n")


def source_of(name, text, arch=None):
    """What the engine needs to load and launch one kernel text (the launch's block size is the text's .maxntid)."""
    entry = re.search(r"(?m)^\.visible \.entry (\w+)\(", text)
    target = re.search(r"(?m)^\.target (sm_\d+)", text)
    threads = re.search(r"(?m)^\.maxntid (\d+), 1, 1", text)
    if not entry or not target or not threads:
        raise RuntimeError(f"{name}: no .entry, .target or .maxntid line")
    shared = re.search(r"(?m)^// dynamic_shared (\d+)", text)
    keep = re.search(r"\d+", KEEPS_LIMIT.get(entry.group(1), ""))
    return {"name": name, "entry": entry.group(1), "arch": arch or target.group(1), "text": text.encode("utf-8"),
            "threads": int(threads.group(1)), "dynamic_shared": int(shared.group(1)) if shared else 0,
            "newer_maxnreg": int(keep.group(0)) if keep else 0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--only", default="", help="regular expression on the kernel name")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--no-ptxas", action="store_true", help="generate only; nothing is checked")
    ap.add_argument("--embed", default="", help="header whose embedded[] list names the kernels to build and embed (native/ptx.cuh)")
    ap.add_argument("--embed-out", default="", help="the C++ file to write (native/build/ptx_embed.cpp)")
    ap.add_argument("--embed-extra", default="", help="folder of <variant>.ptx texts to embed as well, under their file names")
    a = ap.parse_args()
    wanted = embedded_names(a.embed) if a.embed else None
    if a.embed and not a.embed_out:
        raise SystemExit("--embed needs --embed-out")
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)      # the generators run in their own folder
    ptxas = None if a.no_ptxas else ptxas_path()
    if not ptxas and not a.no_ptxas:
        raise SystemExit("ptxas not found: set NR_PTXAS or CUDA_PATH (or pass --no-ptxas to generate without checking)")
    todo = [k for k in manifest.kernels() if re.search(a.only, k.name)]
    if wanted is not None:
        known = manifest.by_name()
        missing = [n for n in wanted if n not in known]
        if missing:
            raise SystemExit(f"{a.embed}: not kernels of nr-dropin (vendor/nr-dropin/tools/ptx_gen/build_ptx.ps1): {', '.join(missing)}")
        todo = [known[n] for n in wanted]
    rows, failed = [], []
    with ThreadPoolExecutor(a.jobs) as pool:
        for k, f in [(k, pool.submit(build_one, k, out, ptxas)) for k in todo]:
            try:
                rows.append(f.result())
            except RuntimeError as e:
                failed.append((k.name, str(e)))
    stats = out / "stats.json"
    old = {r["name"]: r for r in json.loads(stats.read_text(encoding="utf-8"))} if (a.only or a.embed) and stats.is_file() else {}
    old.update((r["name"], r) for r in rows)
    stats.write_text(json.dumps(sorted(old.values(), key=lambda r: r["name"]), indent=1), encoding="utf-8", newline="\n")
    for r in rows:
        for line in r.get("over_spill", []):
            print(f"spills  {r['name']} ({line})")
    for name, why in failed:
        print(f"FAILED {name}\n  " + why.replace("\n", "\n  "))
    print(f"{len(rows)} kernels built in {out}" + (f", {len(failed)} FAILED" if failed else "")
          + ("" if ptxas else " (not assembled; matrix instructions checked)"))
    if wanted is not None and not failed:
        sources = [source_of(k.name, (out / f"{k.name}.ptx").read_text(encoding="utf-8"), k.arch) for k in todo]
        extra = sorted(Path(a.embed_extra).glob("*.ptx")) if a.embed_extra else []
        for path in extra:
            text = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            s = source_of(path.stem, text)
            if s["name"] in {x["name"] for x in sources}:
                raise SystemExit(f"{path}: a kernel of that name is embedded already")
            check_mma(s["name"], s["arch"], text)
            if ptxas:
                assemble(ptxas, s["arch"], path, out / f"{path.stem}.variant.cubin")
            sources.append(s)
        gen = manifest.GEN.parents[1]
        notices = b"\n\n".join((gen / n).read_bytes().replace(b"\r\n", b"\n") for n in ("LICENSE", "THIRD_PARTY_NOTICES.md"))
        write_embed(a.embed_out, sources, notices)
        print(f"{len(sources)} kernels ({sum(len(s['text']) for s in sources)} bytes of PTX text, {len(extra)} of them variants) in {a.embed_out}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
