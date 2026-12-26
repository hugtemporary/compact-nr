"""Self-test of the engine on this card, with nothing but Python and the display driver: what a tester runs and sends back.

usage:  python selftest.py [--dll compact_nr.dll] [--weights model_dwconv.fp16] [--size 1920x1080] [--frames 8]
                           [--runs default,half,small] [--out selftest_result.txt] [--record]

Put this file, the engine's DLL and the weights file (with its .qcal and .gcal if you have them) in one folder and run it
there. It needs no toolkit, no NumPy and no game. Close what else uses the graphics card; it takes about half a minute.

The test itself is inside the DLL (nr_self_test, native/selftest.cuh). For each path the DLL has on this card (FP8 where
the card has it, then FP16) it makes an engine and runs a built-in moving picture through it with history. It says, per
path: which one ran, a hash of the output, whether a second run gave the same bytes, whether the history holds only
numbers inside [0, 1], how far the output is from the input, the frame's time on the card; and, where both paths ran, how
far the FP8 output is from the FP16 output, against the bounds of the project's quality gate.
Each run is a fresh process (the engine reads its switches when it is loaded, and a crash must not take the report along):
  default   the engine as a game would get it
  half      NR_RESOLUTION=half: the network at half resolution
  small     NR_PADDING=small: the smaller working size
  chain     NR_FALLBACK=1: creation through the fallback chain (same picture, same hash as default)
A hash is compared with a recorded one only when selftest_expected.txt, beside this script, has a line for the same weights,
size, frame count, switches, path and compute capability: the output is known to be the same from process to process on
one card; it is not known to be the same on a card of another generation (the matrix instructions may round differently
there), so another card's hash is reported, not judged. --record appends this card's hashes to that file.

It writes selftest_result.txt: the report of every run and the engine's own log. That file holds no folder name and no
user name. Please send it whole, also when a run failed: the failure is what we need to see.
RTX 20: compact_nr_sm75.dll (taken by itself where compact_nr.dll is not beside this script). RTX 30 and newer: compact_nr.dll.
"""
import argparse, ctypes as C, hashlib, os, re, subprocess, sys, tempfile, time
from pathlib import Path

RUNS = {"default": {}, "half": {"NR_RESOLUTION": "half"}, "small": {"NR_PADDING": "small"}, "chain": {"NR_FALLBACK": "1"}}
SAME_AS_DEFAULT = ("chain",)   # runs whose picture must be the default's: they are looked up under the default's switches


def child(a):
    """One run in this process: prints the DLL's report, exits with its result."""
    dll = Path(a.dll).resolve()
    os.add_dll_directory(str(dll.parent))
    nr = C.WinDLL(str(dll))
    try:
        test = nr.nr_self_test
    except AttributeError:
        print("error this DLL has no nr_self_test (it is older than the self-test)", flush=True)
        sys.exit(2)
    test.argtypes = [C.c_wchar_p, C.c_int, C.c_uint32, C.c_uint32, C.c_uint32, C.c_char_p, C.c_uint32]
    test.restype = C.c_int
    report = C.create_string_buffer(1 << 16)
    result = test(str(Path(a.weights).resolve()), 0, a.width, a.height, a.frames, report, len(report))
    print(report.value.decode("utf-8", errors="replace"), flush=True)
    sys.exit(result)


def digest(path):
    if not path.is_file():
        return "none"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:16]


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", default=str(next((p for p in (here / "compact_nr.dll", here / "compact_nr_sm75.dll", here / "compact-nr.dll") if p.is_file()), here / "compact_nr.dll")))
    ap.add_argument("--weights", default=str(here / "model_dwconv.fp16"))
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--runs", default="default")
    ap.add_argument("--out", default="selftest_result.txt")
    ap.add_argument("--expected", default=str(here / "selftest_expected.txt"))
    ap.add_argument("--record", action="store_true", help="append this card's hashes to the file of expected ones")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.width, a.height = (int(v) for v in a.size.lower().split("x"))
    if a.child:
        try:
            return child(a)
        except SystemExit:
            raise
        except Exception as e:                               # one line, no traceback: tracebacks carry folder names
            print(f"error {type(e).__name__}: {e}", flush=True)
            sys.exit(3)
    # No weights file: the engine takes the model inside its DLL when it has one (the released DLL), and says so if not.
    if not Path(a.dll).is_file():
        sys.exit(f"{Path(a.dll).name} is not here: put the engine's DLL next to this script, or name it with --dll")
    weights = Path(a.weights)
    files = " ".join(digest(Path(str(weights) + suffix)) for suffix in ("", ".qcal", ".gcal"))
    report = [f"selftest.py, {time.strftime('%Y-%m-%d %H:%M')}, {Path(a.dll).name} ({Path(a.dll).stat().st_size} bytes), {weights.name if weights.is_file() else 'the model inside the DLL'}, "
              f"{a.width}x{a.height}, {a.frames} frames", f"weights, .qcal, .gcal (SHA-256, first 16): {files}"]
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,memory.used,memory.total",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        report.append("nvidia-smi: " + smi.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        report.append("nvidia-smi: not available")
    expected = {}
    if Path(a.expected).is_file():
        for line in Path(a.expected).read_text(encoding="utf-8").splitlines():
            part = [p.strip() for p in line.split("|")]
            if len(part) == 4 and not line.startswith("#"):
                expected[(part[0], part[1])] = (part[2], part[3])
    verdicts, logs, recorded = [], [], []
    names = a.runs.split(",")
    for run in names:
        if run not in RUNS:
            sys.exit(f"unknown run {run}: {', '.join(RUNS)}")
    with tempfile.TemporaryDirectory() as tmp:
        for run in names:
            log = Path(tmp) / f"{run}.log"
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith("NR_")}
            # NR_ALLOW_NEWER_SM lets the RTX 20 DLL start on a newer card; it does nothing on an RTX 20.
            env.update(RUNS[run], NR_LOG=str(log), NR_ALLOW_NEWER_SM="1")
            print(f"[{run}] ...", flush=True)
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", run, "--dll", a.dll, "--weights", a.weights,
                                "--size", a.size, "--frames", str(a.frames)], env=env, capture_output=True, text=True, errors="replace")
            lines = [re.sub(r" ?NR_LOG=\S+", "", l) for l in r.stdout.splitlines() if l.strip()]   # the log's own path is a folder name
            said = [l for l in lines if l.startswith("RESULT: ")]
            if said:
                verdict = said[-1][8:]
            elif any(l.startswith("error ") for l in lines):
                verdict = "FAILED: " + [l for l in lines if l.startswith("error ")][-1][6:]
            else:
                verdict = f"FAILED: the process stopped without a result (exit {r.returncode}): a crash in the engine or the driver"
            capability = next((m.group(1) for l in lines for m in [re.search(r"compute capability (\d+\.\d+)", l)] if m), "?")
            switches = " ".join(f"{k}={v}" for k, v in sorted(RUNS["default" if run in SAME_AS_DEFAULT else run].items())) or "none"
            notes = []
            for l in lines:
                m = re.match(r"path: (.*?)\. Engine made .*? Hash ([0-9a-f]{16})\.", l)
                if not m:
                    continue
                key = f"{files} | {a.width}x{a.height} {a.frames} frames, switches {switches}, {m.group(1)}, compute capability {capability}"
                known = expected.get((key.split(" | ")[0], key.split(" | ")[1]))
                if known:
                    same = known[0] == m.group(2)
                    notes.append(f"  hash of '{m.group(1)}': {'as recorded' if same else 'DIFFERS from the recorded ' + known[0]} ({known[1]})")
                    if not same and "OK" in verdict:
                        verdict = "HASH DIFFERS (every other check passed)"
                else:
                    notes.append(f"  hash of '{m.group(1)}': nothing recorded for these weights, this size, these switches and compute capability "
                                 f"{capability}: reported, not judged")
                recorded.append(f"{key} | {m.group(2)} | recorded {time.strftime('%Y-%m-%d')}")
            verdicts.append(f"{run:8s} {verdict}")
            print("\n".join("  " + l for l in lines + notes), flush=True)
            text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else "(the engine wrote no log)\n"
            text = re.sub(r" ?NR_LOG=\S+", "", text)             # the one place a folder name could be: the log's own path
            logs.append(f"\n==== run '{run}': the DLL's report ====\n" + "\n".join(lines + notes) + f"\n==== run '{run}': engine log ====\n" + text.rstrip())
    report += ["", "Verdicts:"] + verdicts + logs
    text = "\n".join(report) + "\n"
    for folder in {str(Path(a.dll).resolve().parent), str(weights.resolve().parent), str(Path.home()), tempfile.gettempdir(), str(here)}:
        text = text.replace(folder, "<folder>")              # an engine message may name a file with its folder
    Path(a.out).write_text(text, encoding="utf-8")
    if a.record and recorded:
        with open(a.expected, "a", encoding="utf-8") as f:
            if f.tell() == 0:
                f.write("# weights .qcal .gcal (SHA-256, first 16) | size, frames, switches, path, compute capability | hash | note\n")
            f.write("\n".join(recorded) + "\n")
        print(f"recorded {len(recorded)} hashes in {Path(a.expected).name}")
    print("\n" + "\n".join(verdicts) + f"\n\nWritten: {a.out}. Please send this file back.")
    sys.exit(0 if all(" OK" in v for v in verdicts) else 1)


if __name__ == "__main__":
    main()
