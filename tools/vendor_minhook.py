"""MinHook as this repository carries it: vendor/minhook/, the calls the loader takes over inside a loaded DLL.

usage:  python tools/vendor_minhook.py apply|check <minhook-1.3.4.zip>

apply  writes the 64-bit part of the library, byte for byte, with its licence.
check  lists every file that differs from the archive (none: this project changes nothing in it).
The archive is GitHub's of tag v1.3.4 (TsudaKageyu/minhook), named by its SHA-256; another one is refused.
"""
import hashlib, sys, zipfile
from pathlib import Path

DEST = Path(__file__).resolve().parents[1] / "vendor" / "minhook"
SHA = "172708123daa0c98d20d3a980b16a50be14af243dc95dee6f79c24193ad010e4"
ROOT = "minhook-1.3.4/"
TAKEN = ["LICENSE.txt", "include/MinHook.h", "src/buffer.c", "src/buffer.h", "src/hook.c", "src/trampoline.c",
         "src/trampoline.h", "src/hde/hde64.c", "src/hde/hde64.h", "src/hde/pstdint.h", "src/hde/table64.h",
         "src/hde/hde32.h"]


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in ("apply", "check"):
        raise SystemExit(__doc__)
    data = Path(sys.argv[2]).read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA:
        raise SystemExit(f"{sys.argv[2]}: not the archive this was written for (SHA-256 {SHA[:16]}...)")
    differ = 0
    with zipfile.ZipFile(sys.argv[2]) as z:
        for rel in TAKEN:
            want, path = z.read(ROOT + rel), DEST / rel
            if sys.argv[1] == "apply":
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(want)
            elif not path.is_file() or path.read_bytes().replace(b"\r\n", b"\n") != want.replace(b"\r\n", b"\n"):
                differ += 1
                print("differs:", rel)
    print(f"{sys.argv[1]}: {len(TAKEN)} files, {differ} differ")
    raise SystemExit(1 if differ else 0)


main()
