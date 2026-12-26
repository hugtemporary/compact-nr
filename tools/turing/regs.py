"""Registers and static shared memory of every kernel of the sm_75 code in a DLL, for tools/turing/standin.cpp:

usage:  python tools/turing/regs.py <out.txt> <engine.dll> [<ptx stats.json>] ...

One line a kernel: name, registers a thread, static shared memory in bytes. The numbers are those of ptxas for sm_75
(the cubin in the DLL), not those of the card this runs on, whose driver compiles the PTX again. nr-dropin's kernels are
in the DLL as text: theirs come from the stats.json that tools/ptx/build.py writes. Needs CUDA_PATH (cuobjdump)."""
import json, os, struct, subprocess, sys, tempfile
from pathlib import Path


def bare(name):
    """Without the anonymous namespace, whose name differs between two builds."""
    head = "_ZN"
    digits = name[3:5]
    return name[5 + int(digits):] if name.startswith(head) and digits.isdigit() and "_GLOBAL__N_" in name[:20] else name


def cubin(data):
    """(name, registers, shared) of the kernels of one 64-bit cubin."""
    shoff, = struct.unpack_from("<Q", data, 0x28)
    size, count, names = struct.unpack_from("<HHH", data, 0x3A)
    sections = []
    for i in range(count):
        name, kind, _, _, off, length, link, info = struct.unpack_from("<IIQQQQII", data, shoff + i * size)
        sections.append((name, kind, off, length, link))
    text = lambda table, at: data[table[2] + at:data.index(b"\0", table[2] + at)].decode()
    label = [text(sections[names], s[0]) for s in sections]
    symtab = next(s for s in sections if s[1] == 2)
    strings = sections[symtab[4]]
    symbol = lambda i: text(strings, struct.unpack_from("<I", data, symtab[2] + 24 * i)[0])
    shared = {n[len(".nv.shared."):]: s[3] for n, s in zip(label, sections) if n.startswith(".nv.shared.")}
    regs = {}
    for n, s in zip(label, sections):
        if n != ".nv.info": continue
        at, end = s[2], s[2] + s[3]
        while at < end:
            form, attribute, value = struct.unpack_from("<BBH", data, at); at += 4
            if form == 4:                                    # a sized entry; 0x2f: EIATTR_REGCOUNT (symbol, count)
                if attribute == 0x2F:
                    index, number = struct.unpack_from("<II", data, at); regs[symbol(index)] = number
                at += value
    return [(k, v, shared.get(k, 0)) for k, v in regs.items() if ".text." + k in label]


rows = {}
tool = Path(os.environ["CUDA_PATH"]) / "bin" / "cuobjdump.exe"
for source in sys.argv[2:]:
    if source.endswith(".json"):
        for k in json.loads(Path(source).read_text()):
            if k["arch"] == "sm_75": rows[k["name"]] = (k["regs"], k["smem"])
        continue
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([str(tool), "-xelf", "all", str(Path(source).resolve())], cwd=tmp, check=True, capture_output=True)
        for f in Path(tmp).glob("*sm_75*.cubin"):
            for name, regs, shared in cubin(f.read_bytes()): rows[bare(name)] = (regs, shared)
Path(sys.argv[1]).write_text("".join(f"{n} {r} {s}\n" for n, (r, s) in sorted(rows.items())), newline="\n")
print(len(rows), "kernels")
