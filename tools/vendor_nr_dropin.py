"""The part of nr-dropin that this repository carries: vendor/nr-dropin/ (DECISIONS D28, REFERENCES R6).

usage:  python tools/vendor_nr_dropin.py apply <nr-dropin-DEV.zip> [<autotuner.zip>]
        python tools/vendor_nr_dropin.py check <nr-dropin-DEV.zip> [<autotuner.zip>]

apply  writes the files listed below into vendor/nr-dropin/, at the paths they have in the developer package, then the
       autotuner's overlay over them (it replaces five generators and adds the tuner). Files are written byte for byte.
check  compares vendor/nr-dropin/ with the archives and lists every file that differs or is missing: after `apply`
       that list is this project's own changes to the vendored code, which vendor/nr-dropin/README.md names.

Both archives are named by their SHA-256; another archive is refused. Nothing but the listed files is taken: the
Vulkan engine, the shaders, the test programs and every prebuilt binary stay in the archive (third_party/, untracked).
"""
import hashlib, sys, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "vendor" / "nr-dropin"
DEV_SHA = "4eda62f7932faa2ce0fb2f11c28eab5f659db22664433a506d1e6c981d05abc3"   # nr-dropin-DEV.zip, package of 2026-12-23
TUNER_SHA = "31237ac9701db04af0954e570a0b6b79d21a0f83223af1823985cc6703e2cfce"  # autotuner.zip, SM75 autotuner handoff
DEV_ROOT = "nr-dropin-DEV/"
# What is taken from the developer package: single files, and whole folders (trailing slash).
TAKEN = [
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "tools/ptx_gen/",              # the PTX kernel generators; build_ptx.ps1 is read as the kernel list (tools/ptx/manifest.py)
    "dll/src/nr_weights.cpp",      # the weight packs: manifest, checks, copies in read order
    "dll/src/nr_weights.h",
]
OVERLAY = "overlay/"               # in autotuner.zip; only what lies under a path of TAKEN is used


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def wanted(rel):
    return any(rel == t or (t.endswith("/") and rel.startswith(t)) for t in TAKEN)


def collect(dev_zip, tuner_zip):
    """{relative path: bytes} of the vendored tree as the archives give it."""
    if sha256(dev_zip) != DEV_SHA:
        raise SystemExit(f"{dev_zip}: not the developer package this was written for (SHA-256 {DEV_SHA[:16]}...)")
    files = {}
    with zipfile.ZipFile(dev_zip) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.startswith(DEV_ROOT):
                continue
            rel = name[len(DEV_ROOT):]
            if wanted(rel) and "__pycache__" not in rel:
                files[rel] = z.read(info)
    if tuner_zip:
        if sha256(tuner_zip) != TUNER_SHA:
            raise SystemExit(f"{tuner_zip}: not the autotuner archive this was written for (SHA-256 {TUNER_SHA[:16]}...)")
        with zipfile.ZipFile(tuner_zip) as z:
            for info in z.infolist():
                name = info.filename
                if info.is_dir() or not name.startswith(OVERLAY):
                    continue
                rel = name[len(OVERLAY):]
                if wanted(rel):
                    files[rel] = z.read(info)
    return files


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ("apply", "check"):
        raise SystemExit(__doc__)
    files = collect(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    if sys.argv[1] == "apply":
        for rel, data in sorted(files.items()):
            target = DEST / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        print(f"{len(files)} files written to {DEST.relative_to(ROOT).as_posix()}/")
        return
    changed = [rel for rel, data in sorted(files.items())
               if not (DEST / rel).is_file() or (DEST / rel).read_bytes() != data]
    ours = sorted(p.relative_to(DEST).as_posix() for p in DEST.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.relative_to(DEST).as_posix() not in files)
    for rel in changed:
        print(("missing  " if not (DEST / rel).is_file() else "changed  ") + rel)
    for rel in ours:
        print("added    " + rel)
    print(f"{len(files)} vendored files, {len(changed)} changed or missing, {len(ours)} added here")


if __name__ == "__main__":
    main()
