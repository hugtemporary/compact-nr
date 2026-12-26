"""What AMD's shader compiler makes of the backend's shaders, without an AMD card (Radeon GPU Analyzer, offline mode).

    <python> tools/vulkan/isa.py --rga <rga.exe> [--asic gfx1030,gfx1101,gfx1201] [--spv vulkan/out/spv] [--only name] [--keep folder]

Per shader and architecture: vector registers used and spilled, scalar spills, scratch, code size, and the static count of
the instructions that matter: packed FP16 (v_pk_*_f16), other vector arithmetic, matrix (v_wmma*), scalar loads (weights
that the compiler knows to be uniform), vector memory. RGA's compiler is not the installed driver's: a guide, not a
measurement. Radeon GPU Analyzer is AMD's, free to download, never committed.
"""
import argparse, collections, csv, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[2]


def kinds(text):
    count = collections.Counter()
    for line in text.splitlines():
        m = re.match(r"\s+([a-z]\w+)", line)
        if not m:
            continue
        op = m.group(1)
        if op.startswith("v_wmma"): count["wmma"] += 1
        elif op.startswith("v_pk_") or op.startswith("v_dot2"): count["pk"] += 1
        elif op.startswith("v_"): count["valu"] += 1
        elif re.match(r"s_(buffer_)?load", op): count["smem"] += 1
        elif re.match(r"(buffer|global|tbuffer|image)_", op): count["vmem"] += 1
        elif op.startswith("ds_"): count["lds"] += 1
        elif op.startswith("scratch"): count["scratch"] += 1
        elif op.startswith("s_"): count["salu"] += 1
    return count


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rga", type=Path, required=True)
    p.add_argument("--asic", default="gfx1101,gfx1201")
    p.add_argument("--spv", type=Path, default=HERE / "vulkan/out/spv")
    p.add_argument("--only", default="")
    p.add_argument("--keep", type=Path)
    a = p.parse_args()
    root = a.keep or Path(tempfile.mkdtemp())
    jobs = [(s, g) for s in sorted(a.spv.glob("*.spv")) if a.only in s.stem for g in a.asic.split(",")]

    def one(job):
        spv, asic = job
        folder = root / f"{spv.stem}.{asic}"
        folder.mkdir(parents=True, exist_ok=True)
        run = subprocess.run([str(a.rga.resolve()), "-s", "vk-offline", "-c", asic, "--isa", str(folder.resolve() / "isa.txt"), "-a", str(folder.resolve() / "stats.csv"),
                              "--comp", str(spv.resolve())], capture_output=True, text=True)
        stats, isa = list(folder.glob("*stats*.csv")), list(folder.glob("*isa*.txt"))
        if not stats or not isa:
            return f"{spv.stem:24} {asic}  FAILED: {(run.stdout + run.stderr).strip().splitlines()[-1:]}"
        row = next(csv.DictReader(open(stats[0])))
        c = kinds(isa[0].read_text(errors="replace"))
        return (f"{spv.stem:24} {asic}  vgpr {row['USED_VGPRs']:>3} spill {row['VGPR_SPILLS']:>3}  sgpr spill {row['SGPR_SPILLS']:>3}  scratch {row['SCRATCH_MEM']:>5}  code {row['ISA_SIZE']:>6}  "
                + "  ".join(f"{k} {c[k]}" for k in ("wmma", "pk", "valu", "salu", "smem", "vmem", "lds") if c[k]) + (f"  SCRATCH OPS {c['scratch']}" if c["scratch"] else ""))

    with ThreadPoolExecutor(3) as pool:
        for line in pool.map(one, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
