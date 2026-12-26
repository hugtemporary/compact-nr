"""Writes every variant of a candidate pack that the engine's loader can launch as <family>-<variant>.ptx, the names a plan
file uses (tools/ptx/tune_ptx.py), so that a build can embed them all:

    python tools/ptx/pack_variants.py <pack.zip> <folder>
    set NR_PTX_VARIANTS=<folder>      then build (native\\build.ps1; compile.cmd passes the folder to build.py --embed-extra)

A DLL built that way runs whatever plan the tuner finds on a card from that pack, with no second build. Left out: a variant
whose grid is not (ceil(M / bm), N / bn, splits of the default), which ptx.cuh's product() cannot launch (launch by columns,
another number of K slices; the tuner's identity check refuses the second kind anyway). The attention kernels
(glob_wide.py) are written with every warp count: the engine takes that launch's grid from the variant's block size
(16 queries a warp: threads / 2; engine.cu, global blocks behind NR_PTX and NR_PTX8). Left out as well: families the
engine does not launch (the fused 32-channel FP8 blocks).
"""
import json, sys, zipfile
from pathlib import Path


def main():
    pack, out = zipfile.ZipFile(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index = json.loads(pack.read("index.json"))
    kept = left = 0
    for family in index["families"]:
        default = next(v for v in family["variants"] if v["name"] == family["default"])
        for v in family["variants"]:
            first, base = v["launches"][0], default["launches"][0]
            o = v.get("options", {})
            same_shape = len(v["launches"]) == len(default["launches"]) and not o.get("by_cols") and \
                o.get("splits") == default.get("options", {}).get("splits")
            tile = all(first["grid"][s] == [-(-int(s.split("x")[0]) // o["bm"]), int(s.split("x")[1]) // o["bn"], g[2]]
                       for s, g in base["grid"].items()) if same_shape and "bm" in o and "bn" in o else False
            if family.get("generator") == "glob_wide.py":     # any warp count: the grid the engine computes (see above)
                tile = all(g[0] == -(-int(s.split("x")[0]) // (first["threads"] // 2)) and g[1:] == base["grid"][s][1:]
                           for s, g in first["grid"].items())
            if not tile:
                left += 1
                continue
            (out / f"{family['name']}-{v['name']}.ptx").write_bytes(pack.read("ptx/" + first["ptx"]))
            kept += 1
    print(f"{kept} variants written to {out.name}, {left} left out; pack {index.get('id', '?')}")


if __name__ == "__main__":
    main()
