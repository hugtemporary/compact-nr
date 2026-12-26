"""The output of tools/bench/nodes.py as one table per DLL: launches and milliseconds a frame per kernel (medians summed).

usage:  python tools/bench/nodes_table.py <nodes.py output file> [<text a kernel name must contain> ...]

Kernel names are cut at 44 characters by nodes.py; template arguments that tell two uses of one kernel apart are kept.
"""
import re, sys
from collections import OrderedDict

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
only = sys.argv[2:]
sections = re.split(r"\n(?=\S.*\n node   min    median  kernel)", "\n" + text)
for section in sections:
    lines = section.strip().splitlines()
    if len(lines) < 3 or "node   min" not in lines[1]:
        continue
    groups = OrderedDict()
    total = 0.0
    for line in lines[2:]:
        m = re.match(r"\s*(\d+)\s+(\d+\.\d+)\s+(\d+\.\d+)\s+(\S+)", line)
        if not m:
            continue
        name = re.sub(r"^_ZN\d+_GLOBAL__N__[0-9a-f_]+\d*", "", m.group(4))
        name = re.sub(r"^_Z\d*", "", name)
        total += float(m.group(3))
        if only and not any(o in name for o in only):
            continue
        g = groups.setdefault(name, [0, 0.0, 0.0])
        g[0] += 1; g[1] += float(m.group(2)); g[2] += float(m.group(3))
    print(f"\n{lines[0]}\n  launches  min sum  median sum  kernel")
    for name, (count, low, mid) in groups.items():
        print(f"  {count:8d}  {low:7.4f}  {mid:10.4f}  {name}")
    shown = sum(g[2] for g in groups.values())
    print(f"  shown {shown:.3f} ms of {total:.3f} ms (sum of the medians of every node)")
