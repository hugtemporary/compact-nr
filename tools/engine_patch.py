"""The engine in `native/` is the model author's CUDA engine plus this project's work on top of it.

The author's files are not in this repository. You bring the author's archive; this script puts its files into
`native/` and applies `native/patches/engine.patch`, which carries this project's changes to them. The files that
are entirely this project's (the FP8 kernels and so on) are tracked in `native/` as they are.

    python tools/engine_patch.py apply <author-archive.zip>     # a fresh clone: make native/ complete
    python tools/engine_patch.py make  <author-archive.zip>     # a developer: refresh the patch from native/
    python tools/engine_patch.py check <author-archive.zip>     # does archive + patch equal native/ ?

`apply` refuses to overwrite an author's file that is already in `native/` unless `--force` is given.
Needs `git` on the path (only `git diff --no-index` and `git apply`; no repository is required).
"""
import argparse, hashlib, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NATIVE = ROOT / "native"
PATCH = NATIVE / "patches" / "engine.patch"
# SHA-256 of the archive the patch was made against (the author's "sm75_mixed_int8_phase2" drop of 2026-12-22).
ARCHIVE_SHA256 = "f521039466da7174e8fa7de13927c90417281b1fa3f703274e1a3ed128505687"
# The author's files. Everything else in native/ is this project's and is tracked in git.
AUTHOR_FILES = ["README.md", "attention.cuh", "build.ps1", "compare.py", "compile.cmd", "engine.cu", "export.py",
                "fused32.cuh", "int8_32.cuh", "kernels.cuh", "nr.h", "smoke.py", "vodka_bridge.cpp", "vodka_bridge.h"]
GIT = ["git", "-c", "core.autocrlf=false", "-c", "core.safecrlf=false"]


def extract(archive: Path, target: Path, allow_other: bool) -> None:
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != ARCHIVE_SHA256:
        message = f"{archive.name}: SHA-256 {digest[:16]}… is not the archive the patch was made against ({ARCHIVE_SHA256[:16]}…)"
        if not allow_other:
            sys.exit(message + "; pass --any-archive to try anyway")
        print("warning: " + message)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for name in AUTHOR_FILES:
            (target / name).write_bytes(z.read(name))


def apply_patch(tree: Path) -> None:
    """tree holds a folder `native/` with the author's files; the patch paths are a/native/... b/native/..."""
    subprocess.run(GIT + ["apply", "--binary", "--whitespace=nowarn", str(PATCH)], cwd=tree, check=True)


def patched_copy(archive: Path, allow_other: bool, work: Path) -> Path:
    extract(archive, work / "native", allow_other)
    apply_patch(work)
    return work / "native"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["apply", "make", "check"])
    parser.add_argument("archive", type=Path)
    parser.add_argument("--force", action="store_true", help="apply: overwrite author's files already in native/")
    parser.add_argument("--any-archive", action="store_true", help="accept an archive with another SHA-256")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        if args.command == "make":
            extract(args.archive, work / "a" / "native", args.any_archive)
            (work / "b" / "native").mkdir(parents=True)
            for name in AUTHOR_FILES:
                shutil.copyfile(NATIVE / name, work / "b" / "native" / name)
            # --no-index exits with 1 when the trees differ. Paths come out as a/a/native/...; strip one level.
            out = subprocess.run(GIT + ["diff", "--no-index", "--binary", "--no-color", "a", "b"], cwd=work,
                                 stdout=subprocess.PIPE).stdout
            out = out.replace(b" a/a/native/", b" a/native/").replace(b" b/b/native/", b" b/native/")
            PATCH.parent.mkdir(exist_ok=True)
            PATCH.write_bytes(out)
            print(f"wrote {PATCH.relative_to(ROOT)} ({len(out)} bytes, {out.count(b'diff --git')} files)")
            return

        result = patched_copy(args.archive, args.any_archive, work)
        if args.command == "check":
            wrong = [n for n in AUTHOR_FILES if not (NATIVE / n).exists() or (NATIVE / n).read_bytes() != (result / n).read_bytes()]
            if wrong:
                sys.exit("native/ differs from archive + patch: " + ", ".join(wrong) + " (run `make` after an intended change)")
            print("native/ equals archive + patch")
            return
        present = [n for n in AUTHOR_FILES if (NATIVE / n).exists()]
        if present and not args.force:
            sys.exit("already in native/: " + ", ".join(present) + " (pass --force to overwrite)")
        for name in AUTHOR_FILES:
            shutil.copyfile(result / name, NATIVE / name)
        print(f"native/ is complete: {len(AUTHOR_FILES)} files from the archive with the project's changes applied")


if __name__ == "__main__":
    main()
