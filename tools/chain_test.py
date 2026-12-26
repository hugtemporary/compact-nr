"""Forced failures of the fallback chain (NR_FALLBACK, NR_FAIL_AT; native/fallback.cuh), each in a fresh process.

usage (repository root):
    sh tools/gpu.sh .venv/Scripts/python.exe tools/chain_test.py <engine.dll> [case ...] [--size 1920x1080] [--log file]
With no case named, all of them. A case sets the engine's switches, makes an engine, runs eight frames with history and says
for each frame whether the output is the network's (it differs from the input) or the input itself (a copy), which path
nr_path() names, and what the engine's log wrote about the chain. It then checks what the case expects.
`oom`, `oom-half`, `oom-off`: this process first takes the card's free memory down to 300 MiB (`oom-half`: 650 MiB) with
allocations of its own, then makes the engine: what the driver really does when the card is full, not a simulated refusal.
"""
import argparse, ctypes as C, hashlib, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native"))

# case: (switches, what nr_path must contain, frames that must be copies (1-based) or "all" / "none", nr_create must succeed)
CASES = {
    "off":        ({}, "V1, FP8", "none"),
    "hooks-off":  ({"NR_FAIL_AT": "memory,frame:3"}, "V1, FP8", "none"),                 # without NR_FALLBACK the hooks do nothing
    "chain":      ({"NR_FALLBACK": "1"}, "V1, FP8", "none"),
    "load:1":     ({"NR_FALLBACK": "1", "NR_FAIL_AT": "load:1"}, "V2, FP16", "none"),
    "load":       ({"NR_FALLBACK": "1", "NR_FAIL_AT": "load"}, "none:", "all"),
    "module:1":   ({"NR_FALLBACK": "1", "NR_FAIL_AT": "module:1"}, "V2, FP16", "none"),
    "module":     ({"NR_FALLBACK": "1", "NR_FAIL_AT": "module"}, "none:", "all"),
    "memory:1":   ({"NR_FALLBACK": "1", "NR_FAIL_AT": "memory:1"}, "V2, FP16", "none"),
    "memory":     ({"NR_FALLBACK": "1", "NR_FAIL_AT": "memory"}, "none:", "all"),
    "capture:1":  ({"NR_FALLBACK": "1", "NR_FAIL_AT": "capture:1"}, "V2, FP16", "none"),
    "capture":    ({"NR_FALLBACK": "1", "NR_FAIL_AT": "capture"}, "none:", "all"),
    "check:1":    ({"NR_FALLBACK": "1", "NR_FAIL_AT": "check:1"}, "V2, FP16", "none"),
    "check":      ({"NR_FALLBACK": "1", "NR_FAIL_AT": "check"}, "none:", "all"),
    "half-rung":  ({"NR_FALLBACK": "2", "NR_FAIL_AT": "memory:1"}, "V1, FP8 E4M3 (m16n8k32), network at half resolution", "none"),
    "half-rung3": ({"NR_FALLBACK": "2", "NR_FAIL_AT": "memory:3"}, "V2, FP16 (m16n8k16), network at half resolution", "none"),
    "frame:3":    ({"NR_FALLBACK": "1", "NR_FAIL_AT": "frame:3"}, "V1, FP8", [3]),
    "frames:4":   ({"NR_FALLBACK": "1", "NR_FAIL_AT": "frames:4"}, "none:", [4, 5, 6, 7, 8]),
    "badargs":    ({"NR_FALLBACK": "1"}, "V1, FP8", [3]),                                # frame 3 has a null motion field
    "badargs-off": ({}, "V1, FP8", "none"),                                              # the same without the chain: nr_enqueue returns 1
    "weights":    ({"NR_FALLBACK": "1"}, "none:", "all"),                                # a weights file that is not there
    "weights-off": ({}, None, "none"),                                                   # the same without the chain: nr_create returns 1
    # this process first takes the card's memory down to 300 MiB (oom-half: 650 MiB), then makes the engine: at 1080p the FP8 engine's
    # own allocations are about 910 MiB, 380 MiB at half resolution
    "oom":        ({"NR_FALLBACK": "1"}, "none:", "all"),                                # neither path fits: the last rung
    "oom-half":   ({"NR_FALLBACK": "2"}, "network at half resolution", "none"),          # the FP8 path fits at half resolution only
    "oom-off":    ({}, None, None),                                                      # without the chain: whatever the driver does, reported
}


def child(a):
    import numpy as np
    import smoke
    case = a.child
    w, h = a.width, a.height
    dll = Path(a.dll).resolve()
    os.add_dll_directory(str(dll.parent)); os.add_dll_directory(str(ROOT / "native" / "out"))
    nr, cu = smoke.native(dll), smoke.cuda()
    try:
        nr.nr_path.argtypes, nr.nr_path.restype = [smoke.P], C.c_char_p
        path_of = lambda e: nr.nr_path(e).decode(errors="replace")
    except AttributeError:                                   # a DLL of before this track
        path_of = lambda e: "(this DLL has no nr_path)"
    cu.cuMemGetInfo_v2.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    device, context = C.c_int(), smoke.P()
    smoke.check(cu.cuInit(0)); smoke.check(cu.cuDeviceGet(C.byref(device), 0))
    smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); smoke.check(cu.cuCtxSetCurrent(context))
    free, total = C.c_size_t(), C.c_size_t()
    hog = []
    if case.startswith("oom"):
        smoke.check(cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
        print(f"  card memory before: {free.value >> 20} of {total.value >> 20} MiB free")
        leave, block = (650 if case == "oom-half" else 300) << 20, 128 << 20
        while True:
            smoke.check(cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
            if free.value < leave + block or len(hog) * block > total.value:
                break
            p = smoke.U64()
            rc = cu.cuMemAlloc_v2(C.byref(p), block)
            if rc:
                print(f"  the driver refused a block of this process after {len(hog)} of them: status {rc}")
                break
            hog.append(p)
        smoke.check(cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
        print(f"  this process holds {len(hog) * 128} MiB; the card says {free.value >> 20} MiB free")
    weights = ROOT / "native" / "out" / ("no_such_file.fp16" if case.startswith("weights") else "model_dwconv.fp16")
    engine = smoke.P()
    rc = nr.nr_create(str(weights), 0, w, h, C.byref(engine))
    if rc:
        print(f"  nr_create returned {rc}: {nr.nr_error().decode(errors='replace')}")
        print("RESULT created=0")
        return
    path = path_of(engine)
    print(f"  nr_path: {path}")
    if case.startswith("oom"):
        smoke.check(cu.cuMemGetInfo_v2(C.byref(free), C.byref(total)))
        print(f"  after creation the card says {free.value >> 20} MiB free")
    y, x = np.mgrid[0:h, 0:w]
    base = np.stack(((x * 3 + y) % 256, (y * 5 + 80) % 256, ((x // 16 + y // 16) % 2) * 160 + 40, np.full_like(x, 255)), axis=-1).astype(np.uint8)
    motion = np.zeros((1, 1, 2), np.float32); motion[..., 0] = 2.0
    ptrs = []
    for size in (base.nbytes, base.nbytes, 8):
        p = smoke.U64(); smoke.check(cu.cuMemAlloc_v2(C.byref(p), size)); ptrs.append(p)
    source, target, field = ptrs
    smoke.check(cu.cuMemcpyHtoD_v2(field, motion.ctypes.data, 8))
    events = []
    for _ in range(2):
        e = smoke.P(); smoke.check(cu.cuEventCreate(C.byref(e), 0)); events.append(e)
    out = np.empty_like(base)
    blank = np.zeros_like(base)
    kinds, codes, times, digest = [], [], [], hashlib.sha256()
    stream = nr.nr_stream(engine)
    for t in range(8):
        image = np.roll(base, -2 * t, axis=1).copy()
        smoke.check(cu.cuMemcpyHtoD_v2(source, image.ctypes.data, image.nbytes))
        smoke.check(cu.cuMemcpyHtoD_v2(target, blank.ctypes.data, blank.nbytes))   # a stale output would show
        smoke.check(cu.cuCtxSynchronize())
        frame = smoke.Frame(C.sizeof(smoke.Frame), 1 if t == 0 else 2, source.value, target.value, field.value, w * 4, w * 4, 1, 1, 8, 1 / w, 1 / h, 1.0)
        if case.startswith("badargs") and t == 2:
            frame.motion_xy = 0
        smoke.check(cu.cuEventRecord(events[0], stream))
        code = nr.nr_enqueue(engine, C.byref(frame))
        smoke.check(cu.cuEventRecord(events[1], stream)); smoke.check(cu.cuEventSynchronize(events[1]))
        ms = C.c_float(); smoke.check(cu.cuEventElapsedTime(C.byref(ms), *events))
        smoke.check(cu.cuStreamSynchronize(stream))
        smoke.check(cu.cuMemcpyDtoH_v2(out.ctypes.data, target, out.nbytes))
        digest.update(out.tobytes())
        kinds.append("failed" if code else "copy" if np.array_equal(out, image) else "untouched" if not out.any() else "network")
        codes.append(code); times.append(ms.value)
    print("  frames: " + " ".join(f"{t + 1}:{k}" for t, k in enumerate(kinds)))
    print("  nr_enqueue returned: " + " ".join(str(c) for c in codes) + "; times ms: " + " ".join(f"{t:.2f}" for t in times))
    path = path_of(engine)
    print(f"  nr_path after the frames: {path}")
    nr.nr_destroy(engine)
    for p in ptrs + hog:
        smoke.check(cu.cuMemFree_v2(p))
    print(f"  SHA-256 of the eight outputs: {digest.hexdigest()[:16]}")
    print(f"RESULT created=1 path={path!r} kinds={','.join(kinds)} sha={digest.hexdigest()[:16]}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dll")
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--log", help="append every case's engine log here")
    ap.add_argument("--child")
    a = ap.parse_args()
    a.width, a.height = (int(v) for v in a.size.split("x"))
    if a.child:
        return child(a)
    failed, shas = [], {}
    for case in a.cases or list(CASES):
        switches, want_path, want_copies = CASES[case]
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "engine.log"
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith("NR_")}
            env.update(switches, NR_LOG=str(log), NR_ALLOW_NEWER_SM="1")   # the SM75-only DLL starts on this card with it; nothing else changes
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), a.dll, "--child", case, "--size", a.size], env=env, capture_output=True, text=True, errors="replace")
            text = log.read_text(errors="replace") if log.is_file() else ""
        print(f"[{case}] {' '.join(f'{k}={v}' for k, v in switches.items()) or '(no switches)'}")
        lines = r.stdout.splitlines()
        print("\n".join(l for l in lines if not l.startswith("RESULT")))
        notes = [l.split("] ", 1)[1] for l in text.splitlines() if "] " in l and any(key in l for key in ("fallback:", "self-check", "path:", "ERROR", "WARNING"))]
        print("\n".join("  log: " + n[:260] for n in notes))
        if a.log:
            with open(a.log, "a", encoding="utf-8") as f:
                f.write(f"==== case {case}: {switches} ====\n{r.stdout}\n{text}\n")
        result = next((l for l in lines if l.startswith("RESULT")), None)
        problems = []
        if result is None:
            problems.append(f"the process ended without a result (exit {r.returncode:#x}): {r.stderr.strip()[-300:]}")
        elif want_copies is not None:
            created = "created=1" in result
            if case == "weights-off":
                if created: problems.append("nr_create succeeded without a weights file")
            elif not created:
                problems.append("nr_create failed")
            else:
                kinds = result.split("kinds=")[1].split()[0].split(",")
                copies = [i + 1 for i, k in enumerate(kinds) if k == "copy"]
                expect = list(range(1, 9)) if want_copies == "all" else [] if want_copies == "none" else want_copies
                if case == "badargs-off":
                    if kinds[2] != "failed" or any(k != "network" for i, k in enumerate(kinds) if i != 2): problems.append(f"frames {kinds}")
                elif copies != expect or any(k not in ("copy", "network") for k in kinds):
                    problems.append(f"copies in frames {copies}, expected {expect}; frames {kinds}")
                if want_path and want_path not in result.split("path=")[1]:
                    problems.append(f"path is not '{want_path}'")
                shas[case] = result.split("sha=")[1].strip()
        print(f"  => {'as expected' if not problems else 'NOT AS EXPECTED: ' + '; '.join(problems)}\n")
        if problems:
            failed.append(case)
    if "off" in shas and "chain" in shas:
        same = shas["off"] == shas["chain"]
        print(f"the eight frames with NR_FALLBACK=1 and without it: {'the same bytes' if same else 'DIFFERENT BYTES'} ({shas['chain']}, {shas['off']})")
        if not same:
            failed.append("chain differs from off")
    print("ALL AS EXPECTED" if not failed else "NOT AS EXPECTED: " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
