"""The kernels of nr-dropin: name, generator, arguments, target and limits.

The list is the `$kernels` table of the vendored build script (vendor/nr-dropin/tools/ptx_gen/build_ptx.ps1), read
as text: that script stays the one place where a kernel is declared, so a new package of nr-dropin needs no change
here. Its own gates need the Vulkan engine's source, which this repository does not carry; tools/ptx/build.py does
the generating and the assembling instead.
"""
import re
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEN = ROOT / "vendor" / "nr-dropin" / "tools" / "ptx_gen"
DEFAULT_ARCH = "sm_75"          # $TargetArch of the build script


@dataclass
class Kernel:
    name: str                   # the entry point, and the file name without ".ptx"
    script: str                 # generator in GEN
    args: list                  # its arguments after the output file
    arch: str                   # the architecture it is assembled for: sm_75, sm_80 or sm_89
    threads: int = 256          # threads per block, for the blocks-per-SM arithmetic
    max_spill: int = 0          # bytes of spill stores it may have (loads: twice that)
    allow_k16: bool = False
    allow_fp8: bool = False
    extra: dict = field(default_factory=dict)


_ROW = re.compile(r'@\{\s*Name\s*=\s*"(\w+)"\s*;\s*Script\s*=\s*"([\w.]+)"\s*;\s*Args\s*=\s*@\((.*?)\)(.*?)\}\s*,?\s*$', re.M)


def _value(text):
    text = text.strip()
    return DEFAULT_ARCH if text == "$TargetArch" else text.strip('"')


def kernels():
    text = (GEN / "build_ptx.ps1").read_text(encoding="utf-8")
    table = text[text.index("$kernels = @("):]
    out = []
    for name, script, args, rest in _ROW.findall(table):
        fields = dict((k, _value(v)) for k, v in re.findall(r'(\w+)\s*=\s*("[^"]*"|\$\w+|\d+)', rest))
        out.append(Kernel(name=name, script=script, args=[_value(a) for a in args.split(",") if a.strip()],
                          arch=fields.get("Arch", DEFAULT_ARCH), threads=int(fields.get("Threads", 256)),
                          max_spill=int(fields.get("MaxSpill", 0)), allow_k16=fields.get("AllowK16") == "$true",
                          allow_fp8=fields.get("AllowFp8") == "$true"))
    names = [k.name for k in out]
    rows = len(re.findall(r"\bScript\s*=", table))
    if len(names) != len(set(names)) or len(out) != rows:
        raise RuntimeError(f"build_ptx.ps1: read {len(out)} kernels of {rows}; the table's form changed")
    return out


def by_name():
    return {k.name: k for k in kernels()}


if __name__ == "__main__":
    for k in kernels():
        print(f"{k.name:48s} {k.arch}  {k.script} {' '.join(k.args)}")
