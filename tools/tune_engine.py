"""Autotuner for this engine's own kernels: looks, on this card, for a setting of the engine's tuning switches (NR_*) with a
shorter frame than the defaults and the same picture bit for bit. When it finds one, and only then, it writes the plan file the
engine reads when it is created (compact_nr.plan beside the DLL; native/plan.cuh). Python's standard library and the display
driver only: no toolkit, no NumPy, no game.

usage:  python tune_engine.py                 search; writes --out/compact_nr.plan when a setting passes the publication rule
        python tune_engine.py --replay        the plan of an earlier search against the defaults again (identity, time)
        python tune_engine.py --compare other.dll[@NR_X=1,NR_Y=2] ...
                                              other builds of the engine (with these switches) against --dll: same
                                              picture? paired time. For development: "off is the base".
  --dll <file>        the engine (default: compact_nr.dll beside this file; an RTX 20 runs compact_nr_sm75.dll)
  --weights <file>    default: model_dwconv.fp16 beside this file; where there is none, the model inside the DLL
  --size 1920x1080    the output size the plan is for
  --fp16              tune the FP16 path of a DLL that would run FP8 on this card (NR_FP16=1)
  --out <folder>      results, cache, plan (default: engine_tune beside this file)
  --quick             fewer values per switch
  --only <regex>      only the switches whose name matches
  --pace <x>          a frame every x times its own time (default 1.4; 0: back to back)
  --hold <n>          seconds a hold of the card may take, about (default 45)
  --wrap "<command>"  a command every process is started through, e.g. "sh tools/gpu.sh" where a lock guards the card
  --limit <n>         stop after n holds; the same command goes on from the cache (results.jsonl)
  --null <n>          test of the rule: n copies of the defaults as candidates, the best one judged. Must give no plan.
  --default NR_X=v,.. test of the rule: takes this (slower) setting for the defaults. Must find a plan where it is slower.
To stop between two processes: create a file named STOP in the --out folder.

It writes into --out:
  engine_tune_result.txt   what to send back: card, every candidate's paired time, what was refused and why, the verdict;
                           no folder name and no user name in it
  compact_nr.plan          the plan, when there is one: put it beside the engine's DLL
  engine_plan.json         the same with every number
  results.jsonl            the cache: one line per finished measurement (never a failure that may pass the next time)

Method:
  - One DLL in the process makes every engine; a candidate's switches are a plan in memory (nr_create_ex, native/nr.h). An
    older DLL without that entry: each candidate from a private copy of the DLL, switches in the environment.
  - A measurement is a fresh engine beside the incumbent's. Identity first: its first six frames, with motion and history,
    must be the same bytes as the incumbent's (SHA-256), or the setting is out. (An engine seeds its noise by its frame
    count, so only engines of the same age compare.) Then ABBA or BAAB blocks (drawn at random, as many of each) of legs of
    six frames, the first two of a leg not counted, timed on the card by events; a block gives one paired difference.
    The frames are paced: one every 1.4 times its own time, the card idle in between, as beside a game. Back to back
    (--pace 0) a laptop's card runs into its power limit, and the pairs are several times noisier.
    Every process also measures a fresh default against the default ("control").
  - Race: rounds of 2, 4, 8 and 16 blocks, each round with new engines in new processes, candidates in random order. After
    a round those go that can no longer reach the smallest gain worth a plan (0.01 ms, 0.2 % of the frame), and the worse
    half of the rest.
  - Interactions: the switches that act on the same launches (GROUPS) are raced together too, with values that alone were
    level with the default or a little slower. Then coordinate descent: the winner becomes the incumbent and the other
    values are raced against it, until nothing beats it. Last, a switch whose removal costs nothing measurable leaves the
    setting.
  - Publication: the final setting against the defaults on new data that selected nothing: 6 processes, each with two new
    engines of the setting and two controls, 72 blocks each side. A plan is written only when (1) the median gain over the
    control is above the noise floor: 0.01 ms, 0.2 % of the frame, and the error of the controls themselves; (2) a sign
    test over the blocks gives p < 0.01; (3) both block orders say so, and both orders of creation; (4) every process says
    so. Else there is no plan, and the defaults stay.
  - Heat: at 70 C or more it waits for 64 C. A process in which the card was in thermal slowdown does not count and
    runs again; after three it stops with that said. (A power limit alone is no reason.)
  - Only switches whose settings give the same picture are searched (the engine accepts no other from a plan): launch
    shapes, bands, and which of two equivalent kernels runs a stage. Nothing with a quality cost is ever tried.
  - One exception, on cards that run INT8 (RTX 30; DECISIONS D58): NR_INT8, which stages of the network run on INT8 instead of
    FP16. Every stage has passed the quality gate; a setting with other stages than the incumbent's must give a picture close to
    its (mean difference below 2 codes) and the bytes of an engine with those stages and no other switch.
"""
import argparse, contextlib, ctypes as C, hashlib, itertools, json, math, os, random, re, shlex, shutil, signal, statistics, struct, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "ptx")]
import cudrv

U, U64, P = C.c_uint32, C.c_uint64, C.c_void_p

# The switches a plan may set: one line per switch. To add one (a new tuning switch of the engine): a line here and its
# name and range in `allowed` of native/plan.cuh (the engine takes no other from a plan), nothing else. A switch belongs
# here only if every value gives the same picture bit for bit: launch shapes, bands, which of two equivalent kernels runs
# a stage. The search checks it anyway (identity first) and refuses a value that does not.
#   path     "fp8" (V1; NATIVE N15) or "fp16" (V2; NATIVE N13, N17)
#   values   what to try; the first one is the engine's default (not tried)
#   quick    the values of --quick: what the notes of the rounds leave open, for a shared card or a first look
INT8_DEFAULT = 111                                               # on an RTX 30: Engine::i8_default (native/int8_host.cuh)
INT8_VALUES = [INT8_DEFAULT, 0] + [INT8_DEFAULT ^ (1 << b) for b in range(7) if INT8_DEFAULT >> b & 1]
SWITCHES = [
    # name,              path,   values,                                  quick,              what it is
    ("NR_FLOW",          "fp8",  [6, 0, 3, 4, 5, 7, 8, 10, 12],           [6, 0, 4, 8],       "bands of rows per kernel in the frame's graph"),
    ("NR_FLOW_DUO",      "fp8",  ["0:100:0", "1:100:0", "2:100:0", "3:100:0", "0:100:1", "0:50:0"], ["0:100:0", "2:100:0"],
                                                                                              "bands, share, skew of the half-resolution pair"),
    ("NR_FLOW_END",      "fp8",  [20, 10, 15, 25, 30, 40],                [20, 15, 30],       "end of the first band of a run of kernels, percent"),
    ("NR_LEVEL",         "fp8",  [8, 0, 4, 12, 24, 40],                   [8, 0, 12],         "256 (4) and 512 (8) channels as one launch; 16, 32: encoder, decoder only"),
    ("NR_DWB",           "fp8",  [3, 0, 1, 2],                            [3, 1, 2],          "one-warp DWConv blocks at 64 (1) and 128 (2) channels"),
    ("NR_GLOBAL_TEAMS",  "fp8",  [3, 0, 1, 2],                            [3, 0],             "global expand as teams (1), QKV as workers (2)"),
    ("NR_GLOBAL_JOBS",   "fp8",  [1, 0],                                  [1, 0],             "global contract as a job table"),
    ("NR_DUO",           "fp8",  [1, 0],                                  [1, 0],             "the half-resolution blocks in pairs"),
    ("NR_EDGE",          "fp8",  [7, 6, 5, 3],                            [7, 3],             "round-4 feature build (1), first (2), last + compose (4)"),
    ("NR_ONEPASS_BAND",  "fp8",  [72, 48, 56, 64, 80, 96, 120, 144],      [72, 56, 96],       "rows per block of the 32-channel kernels"),
    ("NR_G16_ORDER",     "fp16", [1, 0],                                  [1, 0],             "0: the global products' blocks in column-major order (small L2)"),
    ("NR_G16_JOBS",      "fp16", [1, 0],                                  [1, 0],             "job tables for contract and project"),
    # Not searched, because they are other roundings of the FP16 path and not the default's picture (measured: the first
    # six frames differ): NR_V2_ONEPASS=0, and NR_MID16 without bit 8 (7, 23). The engine takes neither from a plan.
    ("NR_MID16",         "fp16", [31, 15],                                [31, 15],           "the decoder merge as the window kernel's gather (bit 16)"),
    ("NR_V2_BAND",       "fp16", [0, 32, 48, 64, 72, 96, 128],            [0, 48, 64, 96],    "rows per block at 32 channels (0: per launch, by the SM count)"),
    ("NR_V2_PLACE",      "fp16", [-1, 0, 1, 2],                           [-1, 0, 1, 2],      "where the 32-channel weights live (-1: per launch, by occupancy)"),
    ("NR_V2_FLOW",       "fp16", [6, 0, 3, 4, 8, 10, 12],                 [6, 0, 3, 10],      "bands of rows per kernel in the FP16 frame's graph (NATIVE N17)"),
    ("NR_V2_EDGE",       "fp16", [3, 0, 1, 2],                            [3, 0],             "16-byte feature pixel (1), compose inside the last block (2)"),
    # Round 5 (NATIVE N21). NR_V2_TWO's default is 0 where the path runs m16n8k8 (table() turns the list).
    ("NR_V2_TWO",        "fp16", [6, 0, 2, 4],                            [6, 0, 2, 4],       "two windows a CTA at 128 (2) and 256 (4) channels"),
    ("NR_V2_WIDE",       "fp16", [0, 1, 2, 3],                            [0, 2],             "32 channels: CTAs of eight warps (1), three of four an SM (2)"),
    ("NR_V2_FIXED",      "fp16", [1, 0],                                  [1, 0],             "the 32-channel launches with their shape fixed at compile time"),
    # Only with a <weights>.narrow file (table() leaves them out without one).
    ("NR_V2_NARROW",     "fp16", [3, 0, 1, 2],                            [3, 1, 2],          "narrow encoder in one launch (1), first without a feature field (2)"),
    ("NR_NARROW_PAIR",   "fp8",  [1, 0],                                  [1, 0],             "the narrow encoder's blocks in one launch"),
    # Launch geometry for a card with other SM counts than the one it was written on (NATIVE N18). NR_V2_ROWS_CTAS (CTAs per
    # SM of those kernels) and NR_G16_TEAM, NR_G16_ROUNDS act only beside another switch: see BESIDE.
    ("NR_G16_CUT",       "fp16", ["0:0:0:0", "0:2:0:2", "0:3:0:3", "0:4:0:4"], ["0:0:0:0", "0:2:0:2"], "global contract and project: CTAs per SM of a job table"),
    ("NR_G16_ATT",       "fp16", ["2:3", "1:1", "1:2", "1:3", "2:2", "4:2"], ["2:3", "1:1", "1:2"], "global attention: warps a CTA, query tiles a warp"),
    ("NR_V2_ROWS",       "fp16", [0, 4, 8, 12],                           [0, 8, 12],         "window blocks of 256 (4) and 512 (8) channels in CTAs of row tiles"),
    # Cards that run INT8 only (table() leaves them out elsewhere). NR_INT8 is the exception of DECISIONS D58: other stages, another picture.
    ("NR_INT8",          "fp16", INT8_VALUES,                             INT8_VALUES,        "the stages on INT8 (int8_host.cuh): the default, none, one less"),
    ("NR_I8_SHAPE",      "fp16", ["0:1:0:1", "1:0:1:0", "2:2:2:2", "5:5:5:5"], ["0:1:0:1", "1:1:1:1"], "launch shapes of the global INT8 products"),
    ("NR_I8_MID",        "fp16", ["0:0:0:1", "1:1:1:0", "2:2:2:2", "0:1:0:1", "0:0:1:1", "0:0:0:0", "0:0:0:2"], ["0:0:0:1", "1:1:1:0", "2:2:2:2"], "launch shapes of the INT8 window kernels, 64 to 512 channels"),
]
INT8_ONLY = ("NR_INT8", "NR_I8_SHAPE", "NR_I8_MID")
V1 = {name: values for name, path, values, _, _ in SWITCHES if path == "fp8"}
V2 = {name: values for name, path, values, _, _ in SWITCHES if path == "fp16"}
QUICK = {name: quick for name, _, _, quick, _ in SWITCHES}
# Switches that act on the same launches: raced together too, two and three at a time, from the values that alone are level or better.
GROUPS_V1 = [("NR_FLOW", "NR_FLOW_DUO", "NR_FLOW_END", "NR_ONEPASS_BAND", "NR_LEVEL"), ("NR_DUO", "NR_EDGE", "NR_ONEPASS_BAND"), ("NR_GLOBAL_TEAMS", "NR_GLOBAL_JOBS"), ("NR_DWB", "NR_LEVEL")]
GROUPS_V2 = [("NR_INT8", "NR_I8_MID", "NR_V2_FLOW"), ("NR_G16_CUT", "NR_G16_ORDER", "NR_G16_JOBS"), ("NR_V2_FLOW", "NR_V2_BAND", "NR_V2_PLACE"), ("NR_V2_ROWS", "NR_MID16", "NR_V2_FLOW"), ("NR_V2_TWO", "NR_V2_FLOW", "NR_V2_ROWS"), ("NR_V2_WIDE", "NR_V2_BAND", "NR_V2_PLACE"), ("NR_V2_EDGE", "NR_V2_PLACE")]
# (switch, its partner that does nothing alone): the partner's values to try beside it.
BESIDE = {("NR_G16_CUT", "NR_G16_TEAM"): ["2:2:2:2", "4:4:4:4"], ("NR_G16_CUT", "NR_G16_ROUNDS"): ["2:2:2:2", "4:4:4:4"], ("NR_V2_ROWS", "NR_V2_ROWS_CTAS"): [1, 2, 4]}
PLAN_NAMES = {s[0] for s in SWITCHES} | {partner for _, partner in BESIDE} | {"NR_V2_SHAPE", "NR_FLOW_DOWN", "NR_FLOW_UP"}   # `allowed` of plan.cuh
# FP16 path, the six 32-channel launches one by one (NR_V2_SHAPE): the engine's own bench of them (NR_V2_BENCH) with the
# weights in each place and these rows per block; -1 and 0 are the engine's choice.
BENCH_PLACES, BENCH_BANDS = (-1, 0, 1, 2), (0, 32, 48, 64, 96, 128)
class Frame(C.Structure):   # NrFrame of native/nr.h
    _fields_ = [("size", U), ("flags", U), ("input_rgba8", U64), ("output_rgba8", U64), ("motion_xy", U64),
                ("input_pitch", U), ("output_pitch", U), ("motion_width", U), ("motion_height", U), ("motion_pitch", U),
                ("motion_scale_x", C.c_float), ("motion_scale_y", C.c_float), ("intensity", C.c_float)]


class Create(C.Structure):  # NrCreate of native/nr.h
    _fields_ = [("size", U), ("flags", U), ("plan", C.c_char_p)]


def picture(width, height):
    """tools/bench/card.py's picture: edges, gradients and fine detail; no library needed, the same on every machine."""
    rows = []
    for band in range(8):
        row = bytearray(width * 4)
        for x in range(width):
            v = x * 255 // width if band % 2 == 0 else ((x // 16) % 2) * 180 + ((x * 31) & 31)
            i = 4 * x
            row[i], row[i + 1], row[i + 2], row[i + 3] = v, (v * 3 // 4 + band * 9) & 255, 255 - v if band > 3 else v // 2, 255
        rows.append(bytes(row))
    out = bytearray()
    for y in range(height):
        row, shift = rows[(y // 90) & 7], 4 * ((y * 3) % width)
        out += row[shift:] + row[:shift]
    return bytes(out)


def settings_of(text):
    """NR_X=1,NR_Y=2 as a dictionary; a value may hold commas itself (NR_FLOW_DOWN=3,6,6,6,6,6)."""
    return dict(kv.split("=", 1) for kv in re.split(r",(?=\w+=)", text) if kv)


def setting_name(s):
    return " ".join(f"{k}={v}" for k, v in sorted(s.items())) or "(default)"


# ---- one process on the card: the incumbent and the candidates, one after another ------------------------------------
def child(job_file):
    """job: tasks [{env, blocks, dll, text, first}], incumbent {switch: value}, hold (seconds). Every task is a fresh engine beside the
    incumbent's: created, checked (its first six frames against the incumbent's), timed in ABBA blocks, destroyed. dll: another
    engine; text: a plan's text in place of env; first (the first task only): made before the incumbent's engine."""
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    Path(job_file + ".pid").write_text(str(os.getpid()))
    out = {"tasks": [], "state": "starting", "at": job.get("at")}
    began, slowed = time.monotonic(), []                         # slowed: per block the reasons the card gives for a thermal slowdown

    def save():
        out["seconds"] = round(time.monotonic() - began, 1)      # how long this process has had the card
        out["slowed"] = round(sum(map(bool, slowed)) / max(1, len(slowed)), 3)
        Path(job["result"]).write_text(json.dumps(out), encoding="utf-8")

    save()
    for name in [n for n in os.environ if n.upper().startswith("NR_")]:
        del os.environ[name]                                     # a switch of the shell would win over every candidate's
    cu = C.WinDLL("nvcuda.dll") if sys.platform == "win32" else C.CDLL("libcuda.so.1")

    def ok(code, what):
        if code:
            raise RuntimeError(f"{what}: CUDA error {code}")

    ok(cu.cuInit(0), "cuInit")
    dev, ctx = C.c_int(), P()
    ok(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
    name = C.create_string_buffer(128)
    cu.cuDeviceGetName(name, 128, dev)
    major, minor, sms = C.c_int(), C.c_int(), C.c_int()
    cu.cuDeviceGetAttribute(C.byref(major), 75, dev); cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)
    cu.cuDeviceGetAttribute(C.byref(sms), 16, dev)
    out["card"] = {"name": name.value.decode(), "sm": major.value * 10 + minor.value, "sms": sms.value}
    dll = Path(job["dll"]).resolve()
    os.add_dll_directory(str(dll.parent))
    if job.get("info"):
        try:
            nr = C.WinDLL(str(dll))
            out["card"]["in_memory"] = hasattr(nr, "nr_create_ex")
            nr.nr_plan_build.restype = C.c_char_p                # the engine's plan build, for the plan's "build" line (native/plan.cuh)
            out["card"]["plan_build"] = nr.nr_plan_build().decode()
        except (OSError, AttributeError):                        # an engine of before 2026-12-25 has no such entry: no line
            pass
        out["state"] = "done"
        return save()
    ok(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    ok(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    cu.cuMemAlloc_v2.argtypes = [C.POINTER(U64), C.c_size_t]
    cu.cuMemcpyHtoD_v2.argtypes = [U64, C.c_char_p, C.c_size_t]
    cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, U64, C.c_size_t]
    cu.cuEventRecord.argtypes = [P, P]
    w, h = job["width"], job["height"]
    scratch = Path(job["scratch"])

    @contextlib.contextmanager
    def environment(full):
        old = {k: os.environ.get(k) for k in full}
        os.environ.update({k: str(v) for k, v in full.items()})
        try:
            yield
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def load(path, env, log):
        """Loads a DLL with `env` set. Its C runtime copies the environment when it is loaded, but the wide-character copy (NR_LOG, NR_PLAN)
        only when it is first asked for: every creation has to run under nr.env too."""
        full = {"NR_PLAN": "0", **job["base_env"], **env, "NR_LOG": str(log)}
        with environment(full):
            nr = C.WinDLL(str(path))
        nr.env, nr.log, nr.read = full, Path(log), 0
        nr.nr_create.argtypes, nr.nr_create.restype = [C.c_wchar_p, C.c_int, U, U, C.POINTER(P)], C.c_int
        nr.nr_stream.argtypes, nr.nr_stream.restype = [P], P
        nr.nr_enqueue.argtypes, nr.nr_enqueue.restype = [P, C.POINTER(Frame)], C.c_int
        nr.nr_destroy.argtypes, nr.nr_destroy.restype = [P], None
        nr.nr_error.restype = C.c_char_p
        nr.in_memory = hasattr(nr, "nr_create_ex")
        if nr.in_memory:
            nr.nr_create_ex.argtypes, nr.nr_create_ex.restype = [C.c_wchar_p, C.c_int, U, U, C.POINTER(Create), C.POINTER(P)], C.c_int
            nr.nr_plan_used.argtypes, nr.nr_plan_used.restype = [P], C.c_char_p
        return nr

    if job.get("bench"):
        # NR_V2_BENCH: the engine times its six 32-channel launches alone for each configuration while it is created
        # (native/engine.cu, bench_v2) and writes the table into its log.
        out["state"] = "bench"
        save()
        nr, e = load(dll, {"NR_V2_BENCH": job["bench"], "NR_V2_BENCH_REPEAT": str(job.get("repeat", 12))}, scratch / "bench.log"), P()
        with environment(nr.env):
            code = nr.nr_create(job["weights"], 0, w, h, C.byref(e))
        if code:
            raise RuntimeError("engine: " + nr.nr_error().decode(errors="replace"))
        nr.nr_destroy(e)
        text = (scratch / "bench.log").read_text(encoding="utf-8", errors="replace")
        out["bench"] = re.findall(r"NR_V2_BENCH place.*", text)
        out["frame"] = (re.findall(r"\] frame: (\d+x\d+, padded \d+x\d+)", text) or [""])[-1]
        out["state"] = "done"
        return save()

    image = picture(w, h)
    mw, mh = (w + 1) // 2, (h + 1) // 2
    motion = struct.pack("<2f", 1.0, 0.0) * (mw * mh)
    source, target, field = U64(), U64(), U64()
    for p, n in ((source, len(image)), (target, len(image)), (field, len(motion))):
        ok(cu.cuMemAlloc_v2(C.byref(p), n), "cuMemAlloc")
    ok(cu.cuMemcpyHtoD_v2(source, image, len(image)), "upload picture")
    ok(cu.cuMemcpyHtoD_v2(field, motion, len(motion)), "upload motion")
    ok(cu.cuCtxSynchronize(), "synchronize")
    frame = Frame(C.sizeof(Frame), 1, source.value, target.value, field.value, w * 4, w * 4, mw, mh, mw * 8, 1 / w, 1 / h, 1.0)
    start, stop = P(), P()
    ok(cu.cuEventCreate(C.byref(start), 0), "cuEventCreate"); ok(cu.cuEventCreate(C.byref(stop), 0), "cuEventCreate")
    readback = C.create_string_buffer(len(image))
    shared, copies = [], {}

    def engine(env, other=None, text=None):
        """A new engine with these switches. With nr_create_ex: from the one DLL of this process, the switches as a plan in memory. An
        older DLL, another DLL or a switch a plan may not set: from a private copy of the DLL loaded with the switches in the environment."""
        e, plan = P(), None
        if text is not None or not other and all(k in PLAN_NAMES for k in env):
            if not shared:
                shared.append(load(dll, {}, scratch / "engine.log"))
            if shared[0].in_memory:
                nr, plan = shared[0], text if text is not None else "".join(f"{k}={v}\n" for k, v in env.items())
        if plan is None:
            key = (str(other or dll), json.dumps(env, sort_keys=True))
            if key not in copies:
                path = scratch / f"copy{len(copies)}.dll"
                shutil.copyfile(other or dll, path)
                copies[key] = load(path, env, scratch / f"copy{len(copies)}.log")
            nr = copies[key]
        t = time.monotonic()
        with environment(nr.env):
            if plan is None:
                code = nr.nr_create(job["weights"], 0, w, h, C.byref(e))
            else:
                code = nr.nr_create_ex(job["weights"], 0, w, h, C.byref(Create(C.sizeof(Create), 0, plan.encode())), C.byref(e))
        if code:
            raise RuntimeError("the engine is not created: " + nr.nr_error().decode(errors="replace")[:300])
        said = {"create_s": round(time.monotonic() - t, 2)}
        if plan is not None:
            said["switches"] = nr.nr_plan_used(e).decode(errors="replace")
        try:                                                     # what this engine wrote into its DLL's log
            whole = nr.log.read_text(encoding="utf-8", errors="replace")
            wrote, nr.read = whole[nr.read:], len(whole)
        except OSError:
            wrote = ""
        said["int8"] = (re.findall(r"\] path: NR_INT8=(\d+)", wrote) or ["0"])[-1]
        for key in ("path", "switches", "graph"):
            m = re.findall(r"\] " + key + r": (.*)", wrote)
            if m:
                said.setdefault(key, re.sub(r" ?NR_(LOG|PLAN)=\S+", "", m[-1 if key != "graph" else 0])[:300])
        if plan is not None and (any(w in said["switches"] for w in ("refused", "not used", "not taken")) or any(f"{k}={v}" not in said["switches"] for k, v in env.items())):
            nr.nr_destroy(e)
            raise ValueError("the engine does not take the setting from a plan" + said["switches"][:300])
        return nr, e, nr.nr_stream(e), said

    pace = [0.0, 0.0]                                            # seconds a frame, when the next one starts

    def run(eng, flags):
        nr, e, stream = eng[:3]
        frame.flags = flags
        if pace[0]:                                              # one frame every pace[0] seconds, the card idle in between, as in a game
            pace[1] = max(pace[1] + pace[0], time.perf_counter() - 0.5 * pace[0])
            while (left := pace[1] - time.perf_counter()) > 0:
                if left > 0.002:
                    time.sleep(left - 0.0015)
        ok(cu.cuEventRecord(start, stream), "cuEventRecord")
        if nr.nr_enqueue(e, C.byref(frame)):
            raise RuntimeError("frame: " + nr.nr_error().decode(errors="replace"))
        ok(cu.cuEventRecord(stop, stream), "cuEventRecord"); ok(cu.cuEventSynchronize(stop), "cuEventSynchronize")
        ms = C.c_float()
        ok(cu.cuEventElapsedTime(C.byref(ms), start, stop), "cuEventElapsedTime")
        return ms.value

    def pictures(eng):
        """The first six frames of a new engine, with motion and history: the SHA-256 of each output. (An engine seeds its noise by
        its frame count, so only engines of the same age compare.)"""
        hashes = []
        for i in range(6):
            run(eng, 1 if i == 0 else 2)
            ok(cu.cuMemcpyDtoH_v2(readback, target, len(image)), "read the output")
            hashes.append(hashlib.sha256(readback.raw).hexdigest())
        return hashes

    def sample():
        return readback.raw[::251]                               # of the last picture read: every channel, all over the frame

    def distance(a, b):
        """(mean difference in codes, the largest mean of a 64th of the rows): a band that is wrong shows in the second."""
        d = [abs(x - y) for x, y in zip(a, b)]
        step = len(d) // 64
        return statistics.fmean(d), max(statistics.fmean(d[i * step:(i + 1) * step]) for i in range(64))

    def leg(eng):
        return statistics.median([run(eng, 2) for _ in range(job.get("block", 6))][2:])

    out["state"] = "incumbent"
    save()
    order = random.Random(job["seed"])
    # the first task may ask for its engine to be made before the incumbent's: the second engine gets other memory
    early = None
    if job["tasks"] and job["tasks"][0].get("first"):
        try:
            early = engine(job["tasks"][0]["env"])
        except (RuntimeError, ValueError, OSError):
            pass                                                 # it is asked again, and reported, in its turn
    out["early"] = early is not None
    base = engine(job["incumbent"])
    out["incumbent_log"] = base[3]
    reference, near = pictures(base), sample()
    out["stages"] = base[3]["int8"]                              # the engine's own word: settings that differ in it differ in the picture (D58)
    of_stages = {out["stages"]: reference}                       # stages on INT8 -> the pictures of an engine with them and nothing else set
    out["reference"] = hashlib.sha256("".join(reference).encode()).hexdigest()[:16]
    if len(set(reference)) < 2:
        raise RuntimeError("the default engine gives the same picture every frame: the check would mean nothing")
    warm = time.monotonic() + job.get("warm", 2.0)               # an idle card starts at a low clock: load it before any timing
    took = []
    while time.monotonic() < warm:
        took.append(run(base, 2))
    pace[0] = job.get("pace", 0) * statistics.median(took[-50:]) / 1000
    out["pace_ms"] = round(1000 * pace[0], 2)
    for i, task in enumerate(job["tasks"]):
        if i and time.monotonic() - began > job["hold"]:         # the hold of the card ends here; the parent asks for the rest again
            break
        row = {"i": i, "state": "creating"}
        out["tasks"].append(row)
        out["state"] = "task"
        save()
        try:
            eng = early if i == 0 and early else engine(task["env"], task.get("dll"), task.get("text"))
        except ValueError as e:
            row["state"], row["why"] = "refused", str(e)
            continue
        except (RuntimeError, OSError) as e:                     # out of memory, a DLL that is held: may pass the next time
            row["state"], row["why"] = "failed", str(e)
            continue
        row["log"] = eng[3]
        row["state"] = "checking"
        save()
        got = pictures(eng)                                      # its first frames against the incumbent's first frames
        mask = eng[3]["int8"]
        if mask != out["stages"]:                                # other stages: close to the incumbent, and the bytes of these stages alone
            apart, worst = distance(sample(), near)
            row["apart"] = round(apart, 3)                       # codes, mean, frame 6
            if mask not in of_stages:
                plain = engine({"NR_INT8": mask})
                of_stages[mask] = pictures(plain)
                plain[0].nr_destroy(plain[1])
        if mask != out["stages"] and (apart >= 2.0 or worst >= 6.0):
            row["state"], row["why"] = "refused", f"other stages on INT8, and its picture is {apart:.1f} codes from the incumbent's, {worst:.1f} in the worst rows"
        elif mask != out["stages"] and got != of_stages[mask]:
            row["state"], row["why"] = "refused", "its picture is not that of the same stages on INT8 with nothing else set"
        elif mask == out["stages"] and got != reference:
            row["state"], row["why"] = "refused", f"its picture differs from the default's ({sum(a != b for a, b in zip(got, reference))} of {len(got)} frames)"
        else:
            row["state"] = "timing"
            save()
            for _ in range(6):
                run(eng, 2); run(base, 2)
            blocks = []
            flips = [k % 2 for k in range(task["blocks"])]       # as many ABBA as BAAB, in random order
            order.shuffle(flips)
            for flip in flips:
                t = [leg((base, eng)[k ^ flip]) for k in (0, 1, 1, 0)]
                slowed.append(cudrv.slow_reasons() or 0)
                a, b = (t[1] + t[2], t[0] + t[3]) if flip else (t[0] + t[3], t[1] + t[2])
                blocks.append([flip, round(a / 2, 5), round(b / 2, 5)])   # order, incumbent's ms, candidate's ms
            row["state"], row["blocks"] = "timed", blocks
        eng[0].nr_destroy(eng[1])
        save()
    base[0].nr_destroy(base[1])
    out["state"] = "done"
    save()


# ---- numbers ---------------------------------------------------------------------------------------------------------
def spread(values):
    """The standard deviation as the median absolute deviation gives it."""
    m = statistics.median(values)
    return 1.4826 * statistics.median(abs(v - m) for v in values)


def savings(blocks):
    """Per block what the candidate saves, in ms at the incumbent's median (a ratio, so that a clock that moves cancels)."""
    base = statistics.median(b[1] for b in blocks)
    return [(1 - b[2] / b[1]) * base for b in blocks]


def sign_p(wins, n):
    """Probability of `wins` or more heads in n throws of a fair coin."""
    return sum(math.comb(n, k) for k in range(wins, n + 1)) / 2 ** n


class Stopped(Exception):
    pass


class Aborted(Exception):
    pass


# ---- the search (parent) -------------------------------------------------------------------------------------------
class Search:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.width, self.height = (int(v) for v in a.size.lower().split("x"))
        self.cache_file = self.out / "results.jsonl"
        self.cache = {}
        if self.cache_file.is_file():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                try:
                    row = json.loads(line)
                except ValueError:                               # a line cut by a stop
                    continue
                self.cache[row["key"]] = row["row"]
        self.holds, self.card_seconds, self.slow_in_a_row = 0, 0.0, 0
        self.began = time.monotonic()
        self.thermal, self.notes, self.controls = [], [], []
        self.reference = {}                                      # stages on INT8 -> the incumbent's picture
        self.incumbent_log = {}
        self.random = random.Random(a.seed)
        self.default = settings_of(a.default)                    # {} but in a test of the rule
        self.base_env = {"NR_ALLOW_NEWER_SM": "1"}               # lets the RTX 20 DLL start on a newer card; nothing on an RTX 20
        if a.fp16:
            self.base_env["NR_FP16"] = "1"
        self.base_env.update(settings_of(a.base_env))
        self.dll_id = hashlib.sha256(Path(a.dll).read_bytes()).hexdigest()[:16]
        self.card = None
        self.sigma, self.frame_ms = 0.05, 10.0                   # one block's spread and the frame, until measured

    def say(self, text):
        print(text, flush=True)

    # ---- processes ---------------------------------------------------------------------------------------------------
    def run_children(self, jobs, seconds):
        """The jobs in one hold of the card, each in a process of its own, one after another. Returns [(what it wrote or None, why)]."""
        scratch = Path(tempfile.mkdtemp(prefix="nrtune_"))
        files = []
        for i, job in enumerate(jobs):
            own = scratch / str(i)
            own.mkdir()
            job.update(pace=self.a.pace, result=str(own / "result.json"), scratch=str(own), dll=str(Path(self.a.dll).resolve()), weights=str(Path(self.a.weights).resolve()),
                       width=self.width, height=self.height, base_env=self.base_env)
            files.append(own / "job.json")
            files[-1].write_text(json.dumps(job), encoding="utf-8")
        wrap = [] if jobs[0].get("info") else shlex.split(self.a.wrap)   # reading the card's name needs no hold of the card
        cmd = wrap + [sys.executable, str(Path(__file__).resolve()), "--child", *map(str, files)]
        said_file = scratch / "said.txt"                       # a file, not a pipe: an engine that prints a table would fill a pipe nobody reads
        with said_file.open("w", encoding="utf-8", errors="replace") as said_to:
            process = subprocess.Popen(cmd, stdout=said_to, stderr=subprocess.STDOUT)
        limit, at, killed = time.monotonic() + seconds, -1, set()
        while process.poll() is None:
            time.sleep(0.2)
            now = sum(Path(str(f) + ".pid").exists() for f in files) - 1
            if now < 0 or now != at:
                at, limit = now, time.monotonic() + seconds       # waiting for the card (a lock), or a new job: its clock starts when it does
            elif time.monotonic() > limit and at not in killed:
                try:                                             # the watchdog: the job's own process, by its id
                    os.kill(int(Path(str(files[at]) + ".pid").read_text()), signal.SIGTERM)
                except (OSError, ValueError):
                    pass
                killed.add(at)
                limit = time.monotonic() + 30
            elif time.monotonic() > limit:
                process.kill()
        text = said_file.read_text(encoding="utf-8", errors="replace").strip() if said_file.exists() else ""
        said = [l[6:] for l in text.splitlines() if l.startswith("error ")]
        out = []
        for i, job in enumerate(jobs):
            try:
                data = json.loads(Path(job["result"]).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            out.append((data, f"exit {process.returncode}{', stopped by the watchdog' if i in killed else ''}: {said[-1] if said else text[-300:]}"))
        shutil.rmtree(scratch, ignore_errors=True)
        return out

    def info(self):
        (data, why), = self.run_children([{"info": True}], 60)
        if not data or "card" not in data:
            sys.exit("no CUDA card answered: " + why)
        self.card = data["card"]
        smi = cudrv.smi("name,driver_version")
        self.card["driver"] = smi[1] if smi else "unknown"
        self.identity = [self.card["name"], self.card["sms"], self.card["driver"], self.dll_id, self.width, self.height, self.base_env, self.a.pace]
        return self.card

    def hold(self, jobs, seconds):
        """One hold of the card. Returns [(what the job wrote, why it ended early)], without the jobs during which the card was in thermal
        slowdown: they do not count, and the caller asks again."""
        if (self.out / "STOP").exists() or (self.a.limit and self.holds >= self.a.limit):
            raise Stopped()
        if self.holds and self.a.pause:
            time.sleep(self.a.pause)                             # leave the card to others between two holds
        before = cudrv.cool(wait=self.a.cool_wait, say=self.say)
        got = self.run_children(jobs, seconds)
        self.holds += 1
        took = sum((data or {}).get("seconds") or 0 for data, _ in got)
        self.card_seconds += took
        self.thermal.append((before, cudrv.temperature(), round(took, 1)))
        good = []
        for data, why in got:
            slowed = (data or {}).get("slowed") or 0
            if slowed > 0.05:
                self.slow_in_a_row += 1
                self.say(f"    thrown away: the card was in thermal slowdown in {slowed:.0%} of the blocks")
                if self.slow_in_a_row >= 3:
                    raise Aborted("the card was in thermal slowdown in three processes in a row: nothing measured now would hold. Let it cool, "
                                  "check its fans, and run the same command again")
            else:
                self.slow_in_a_row = 0 if data else self.slow_in_a_row
                good.append((data, why))
        return good

    def block_s(self, blocks):
        """Seconds that ABBA blocks of six frames a leg take."""
        return blocks * 0.024 * max(1.05, self.a.pace) * self.frame_ms

    def key(self, *what):
        return hashlib.sha256(json.dumps([self.identity, *what], sort_keys=True).encode()).hexdigest()[:24]

    def keep(self, key, stage, name, row):
        self.cache[key] = row
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "stage": stage, "name": name, "row": row}) + "\n")

    def measure(self, stage, wanted, incumbent):
        """wanted: [(label, setting, blocks)], each a new engine against the incumbent's, spread over as many processes as --hold asks
        for, a control in each. Returns {label: row}; row: state timed (blocks) | refused | failed (why). Failures that may pass the
        next time (memory, a process that died) are tried in three processes and never cached."""
        rows, todo, failures, crashes = {}, [], {}, 0
        for label, setting, blocks in wanted:
            k = self.key(stage, incumbent, label, setting, blocks)
            if k in self.cache:
                rows[label] = self.cache[k]
            else:
                todo.append((k, label, setting, blocks))
        self.random.shuffle(todo)
        while todo:
            def cost(blocks):
                return 1.3 + self.block_s(blocks)
            group, seconds = [], 6 + cost(4)
            for t in todo:
                if group and (seconds + cost(t[3]) > self.a.hold or not self.card["in_memory"] and len(group) >= 4):   # a copy of the DLL each
                    break
                group.append(t)
                seconds += cost(t[3])
            tasks = [{"env": s, "blocks": b, "at": j} for j, (_, _, s, b) in enumerate(group)]
            tasks.insert(self.random.randrange(len(tasks) + 1), {"env": incumbent, "blocks": 4, "at": -1})
            got = self.hold([{"tasks": tasks, "incumbent": incumbent, "hold": self.a.hold, "seed": self.random.randrange(1 << 30)}], self.a.hold + 150)
            if not got:
                continue
            (data, why), = got
            done = set()
            for r in (data or {}).get("tasks", []):
                at = tasks[r["i"]]["at"]
                if r["state"] not in ("timed", "refused", "failed"):      # the process ended while it was at this one
                    r["state"], r["why"] = "failed", f"the process ended while the candidate was {r['state']} ({why})"
                if at < 0:
                    if r["state"] == "timed":
                        self.controls.append(savings(r["blocks"]))
                    continue
                k, label, setting, _ = group[at]
                row = {"state": r["state"], "env": setting, "log": r.get("log", {}), **({"blocks": r["blocks"]} if r["state"] == "timed" else {"why": r["why"]}), **({"apart": r["apart"]} if "apart" in r else {})}
                if r["state"] == "failed":
                    failures[label] = failures.get(label, 0) + 1
                    if failures[label] < 3:
                        continue
                else:
                    self.keep(k, stage, label, row)
                rows[label] = row
                done.add(label)
            self.look(data, why)
            crashes = 0 if done else crashes + 1
            if crashes >= 4:
                raise Aborted(f"four processes in a row measured nothing ({why})")
            todo = [t for t in todo if t[1] not in done]
        return rows

    def look(self, data, why):
        """What a process says about the incumbent: its picture must be the same in every process."""
        if not data or "reference" not in data:
            self.notes.append(f"a process ended before the first candidate ({why})")
            return
        self.incumbent_log = data["incumbent_log"]
        if self.reference.setdefault(data.get("stages"), data["reference"]) != data["reference"]:
            raise Aborted("the incumbent's picture is not the same in every process: no comparison can hold")

    # ---- selection -----------------------------------------------------------------------------------------------------
    def score(self, creations):
        """creations: the blocks of each engine of one setting. The median saving over all blocks and its error."""
        d = [v for blocks in creations for v in savings(blocks)]
        by_engine = [statistics.median(savings(blocks)) for blocks in creations]
        engines = spread([statistics.median(c) for c in self.controls]) if len(self.controls) >= 4 else self.sigma / 2
        return {"saving": statistics.median(d), "error": math.sqrt(1.57 * self.sigma ** 2 / len(d) + engines ** 2 / len(creations)),
                "blocks": len(d), "engines": [round(v, 4) for v in by_engine],
                "default_ms": statistics.median(b[1] for blocks in creations for b in blocks), "ms": statistics.median(b[2] for blocks in creations for b in blocks)}

    def race(self, stage, settings, incumbent, rounds=(2, 4, 8, 16), halve=True):
        """settings: {label: setting}. Rounds of new engines, the worse half dropped after each (halve=False: none, all rounds for all).
        Returns {label: row with its score}."""
        alive, blocks_of, rows = list(settings), {}, {}
        for number, blocks in enumerate(rounds):
            got = self.measure(f"{stage}, round {number + 1}", [(l, settings[l], blocks) for l in alive], incumbent)
            timed = [l for l in alive if got[l]["state"] == "timed"]
            for l in alive:
                if l not in timed:
                    rows[l] = {**got[l], "round": number + 1}
            if not timed:
                break
            self.sigma = max(0.002, statistics.median([spread(savings(got[l]["blocks"])) for l in timed] + [spread(c) for c in self.controls]) * (1.3 if blocks < 4 else 1.0))
            self.frame_ms = statistics.median(b[1] for l in timed for b in got[l]["blocks"])
            for l in timed:
                blocks_of.setdefault(l, []).append(got[l]["blocks"])
                rows[l] = {"state": "timed", "env": settings[l], "round": number + 1, "log": got[l].get("log", {}), **({"apart": got[l]["apart"]} if "apart" in got[l] else {}), **self.score(blocks_of[l])}
            ranked = sorted(timed, key=lambda l: -rows[l]["saving"])
            alive = ranked if not halve else [l for l in ranked[:max(1, (len(ranked) + 1) // 2)] if rows[l]["saving"] + 3 * rows[l]["error"] > self.least(rows[l]["default_ms"])]
            if number + 1 < len(rounds) and alive:
                self.say(f"    {stage}, round {number + 1} ({blocks} blocks): {len(alive)} of {len(settings)} go on, best {alive[0]} {rows[alive[0]]['saving']:+.4f} +-{rows[alive[0]]['error']:.4f} ms")
            if not alive:
                break
        return rows

    @staticmethod
    def least(frame_ms):
        """The smallest gain worth a plan: a setting that cannot reach it leaves the race."""
        return max(0.01, 0.002 * frame_ms)

    def passes(self, row):
        """Good enough to become the incumbent of the search (not to be published)."""
        return row["state"] == "timed" and row["blocks"] >= 6 and row["saving"] > max(2 * row["error"], self.least(row["default_ms"]))

    def near(self, row):
        """Level with the incumbent or a little slower: may pay beside another switch."""
        return row["state"] == "timed" and row["saving"] > -max(0.004 * row["default_ms"], min(2 * row["error"], 0.01 * row["default_ms"]))

    def table(self):
        self.fp16 = self.a.fp16 or "sm75" in Path(self.a.dll).name.lower() or self.card["sm"] < 89
        table = V2 if self.fp16 else V1
        if self.a.quick:
            table = {k: QUICK[k] for k in table}
        if "NR_V2_TWO" in table and ("sm75" in Path(self.a.dll).name.lower() or self.card["sm"] < 80):
            table = {**table, "NR_V2_TWO": sorted(table["NR_V2_TWO"])}   # m16n8k8: the engine's default is 0
        if not Path(self.a.weights + ".narrow").is_file():
            table = {k: v for k, v in table.items() if k not in ("NR_V2_NARROW", "NR_NARROW_PAIR")}
        if not (80 <= self.card["sm"] < 89 or "NR_INT8" in self.default):
            table = {k: v for k, v in table.items() if k not in INT8_ONLY}
        return {k: v for k, v in table.items() if re.search(self.a.only, k)}

    def singles(self, table, incumbent):
        """Every value of every switch that is not the incumbent's own, one at a time."""
        out = {}
        for switch, values in table.items():
            now = str(incumbent.get(switch, values[0]))
            for v in values:
                if str(v) != now:
                    s = dict(incumbent)
                    if switch in self.default or str(v) != str(values[0]):
                        s[switch] = str(v)
                    else:
                        s.pop(switch, None)                      # back to the engine's default
                    out[f"{switch}={v}"] = s
        return out

    def combinations(self, table, single_rows, incumbent):
        """Settings of two or three switches that act on the same launches, from the values that alone were near the incumbent or better,
        and the switches that act only beside another one."""
        out = {}
        for group in GROUPS_V2 if self.fp16 else GROUPS_V1:
            choices = {}
            for switch in group:
                rows = [(r["saving"], l.split("=", 1)[1]) for l, r in single_rows.items() if l.split("=", 1)[0] == switch and self.near(r)]
                choices[switch] = sorted(rows, reverse=True)[:2 if self.a.quick else 3]
            found = []
            for n in (2, 3):
                for some in itertools.combinations([s for s in group if choices[s]], n):
                    for values in itertools.product(*(choices[s] for s in some)):
                        found.append((sum(v[0] for v in values), {s: v[1] for s, v in zip(some, values)}))
            found = [s for _, s in sorted(found, key=lambda f: -f[0])[:4 if self.a.quick else 12]]
            for (switch, partner), values in BESIDE.items():
                if switch in table and switch in group:
                    own = [v for _, v in choices[switch]] or [str(v) for v in table[switch][1:2]]
                    found += [{switch: v, partner: str(p)} for v in own[:1 if self.a.quick else 3] for p in values]
            for s in found:
                out[" ".join(f"{k}={v}" for k, v in s.items())] = {**incumbent, **s}
        return out

    def levels(self, incumbent):
        """FP8 path: the bands of one level of the frame's graph at a time."""
        bands = int(incumbent.get("NR_FLOW", 6))
        if self.fp16 or self.a.quick or self.a.no_levels or bands < 2 or not re.search(self.a.only, "NR_FLOW_DOWN"):
            return {}
        out = {}
        for switch in ("NR_FLOW_DOWN", "NR_FLOW_UP"):
            for position in range(6):
                for value in sorted({max(1, bands - 3), max(1, bands - 2), bands + 3} - {bands}):
                    v = [bands] * 6
                    v[position] = value
                    out[f"{switch}={','.join(map(str, v))}"] = {**incumbent, switch: ",".join(map(str, v))}
        return out

    def merged(self, incumbent, setting, result_of):
        """`setting` (found against `result_of`) on top of a newer incumbent; two lists of bands per level join position by position."""
        out = dict(incumbent)
        for k in set(setting) | set(result_of):
            if setting.get(k) == result_of.get(k):
                continue
            if k not in setting:
                out.pop(k, None)
            elif k in ("NR_FLOW_DOWN", "NR_FLOW_UP") and k in incumbent:
                plain = str(incumbent.get("NR_FLOW", 6))
                out[k] = ",".join(b if b != plain else a for a, b in zip(incumbent[k].split(","), setting[k].split(",")))
            else:
                out[k] = setting[k]
        return out

    def search(self):
        card = self.info()
        table = self.table()
        start = dict(self.default)
        self.say(f"{card['name']}, {card['sms']} SMs, driver {card['driver']}; {Path(self.a.dll).name}, {self.width}x{self.height}, "
                 f"{'FP16' if self.fp16 else 'FP8'} path; candidates {'from memory' if card.get('in_memory') else 'from copies of the DLL (an older engine)'}")
        result = {"singles": {}, "together": {}, "descent": [], "shapes": None, "publication": None, "plan": {}, "candidate": None}
        self.result, state = result, "complete"
        try:
            incumbent = self.select(table, start, result)
            if incumbent == start and not self.a.null:
                self.say("  nothing beats the defaults: no plan")
            else:
                result["candidate"] = incumbent
                result["publication"] = self.publication(incumbent, start)
                if result["publication"]["pass"]:
                    result["plan"] = incumbent
        except Stopped:
            state = "stopped"
        except Aborted as e:
            state = "aborted"
            self.notes.append(str(e))
            self.say("aborted: " + str(e))
        self.write(result, state)
        return {"complete": 0, "stopped": 0, "aborted": 1}[state]

    def select(self, table, start, result):
        def tell(rows):
            for l, r in sorted(rows.items(), key=lambda kv: -kv[1].get("saving", -99)):
                self.say(f"  {l[:60]:44s} " + (f"{r['saving']:+.4f} +-{r['error']:.4f} ms ({r['blocks']} blocks)" if r["state"] == "timed" else f"{r['state'].upper()}: {r['why']}"))

        if self.a.null:
            rows = self.race("null", {f"(default) #{i + 1}": dict(start) for i in range(self.a.null)}, start)
            result["singles"] = rows
            tell(rows)
            return dict(start)                                   # whatever came out best is judged as a candidate would be
        settings = self.singles(table, start)
        if self.fp16 and re.search(self.a.only, "NR_V2_SHAPE") and not self.default and "NR_INT8" not in table:   # INT8 launches take no weight place
            setting, result["shapes"] = self.launch_shapes()
            if result["shapes"].get("failed"):
                self.notes.append(result["shapes"]["failed"])
            if setting:
                settings["NR_V2_SHAPE=" + setting["NR_V2_SHAPE"]] = {**start, **setting}
        settings.update(self.levels(start))
        rows = self.race("one switch", settings, start)
        result["singles"] = rows
        tell(rows)
        more = {l: s for l, s in self.combinations(table, rows, start).items() if l not in settings}
        if more:
            result["together"] = self.race("together", more, start)
            tell(result["together"])
        every = {**{l: (settings[l], r) for l, r in rows.items()}, **{l: (more[l], r) for l, r in result["together"].items()}}
        incumbent = start
        for step in range(6):
            if step == 0:
                best = max((l for l in every if self.passes(every[l][1])), key=lambda l: every[l][1]["saving"], default=None)
                setting, row = every[best] if best else (None, None)
            else:                                                # coordinate descent: every value that was near, against the new incumbent
                trials = {}
                for l, (s, r) in every.items():
                    m = self.merged(incumbent, s, start)
                    if self.near(r) and m != incumbent and m not in trials.values():
                        trials[l] = m
                trials = dict(sorted(trials.items(), key=lambda kv: -every[kv[0]][1]["saving"])[:16])
                if not trials:
                    break
                got = self.race(f"descent {step}", trials, incumbent)
                best = max((l for l in got if self.passes(got[l])), key=lambda l: got[l]["saving"], default=None)
                setting, row = (trials[best], got[best]) if best else (None, None)
            if not best:
                break
            self.say(f"  incumbent {step + 1}: {setting_name(setting)}: {row['saving']:+.4f} +-{row['error']:.4f} ms against the one before")
            result["descent"].append({"to": setting, "row": row})
            incumbent = setting
        # a switch that rode along on the noise goes: what the setting gives without it must be measurably less
        while len([k for k in incumbent if incumbent[k] != start.get(k)]) > 1:
            without = {}
            for k in incumbent:
                if incumbent[k] != start.get(k):
                    s = dict(incumbent)
                    if k in start:
                        s[k] = start[k]
                    else:
                        del s[k]
                    for switch, partner in BESIDE:               # a partner does nothing alone: it goes with its switch
                        if switch == k:
                            s.pop(partner, None)
                    without[f"without {k}={incumbent[k]}"] = s
            got = self.race("prune", without, incumbent, rounds=(8, 16), halve=False)
            idle = max((l for l in got if got[l]["state"] == "timed" and got[l]["saving"] > -max(2 * got[l]["error"], self.least(got[l]["default_ms"]))),
                       key=lambda l: got[l]["saving"], default=None)
            if not idle:
                break
            self.say(f"  {idle}: {got[idle]['saving']:+.4f} +-{got[idle]['error']:.4f} ms: it goes")
            result["descent"].append({"to": without[idle], "row": got[idle]})
            incumbent = without[idle]
        return incumbent

    # ---- publication ---------------------------------------------------------------------------------------------------
    PROCESSES, BLOCKS = 6, 6

    def publication(self, plan, start):
        """The rule of the file's head, on processes of its own. In each: an engine of the plan or a control made before the default's (in
        turn), then the other three; the plan's saving is read over the controls of the same process."""
        self.say(f"  publication: {setting_name(plan)} against the defaults, {self.PROCESSES} new processes")
        keys = [self.key("publication", self.BLOCKS, start, plan, n, self.a.null) for n in range(self.PROCESSES)]
        tries = 0
        while any(k not in self.cache for k in keys):
            jobs = []
            for n, k in enumerate(keys):
                if k not in self.cache and len(jobs) < max(1, int(self.a.hold / (8 + 4 * (1.3 + self.block_s(self.BLOCKS))))):
                    kinds = ["plan", "control", "plan", "control"] if n % 2 == 0 else ["control", "plan", "control", "plan"]
                    tasks = [{"env": plan if kind == "plan" else start, "blocks": self.BLOCKS, "first": i == 0} for i, kind in enumerate(kinds)]
                    jobs.append({"tasks": tasks, "incumbent": start, "hold": 1000, "seed": self.random.randrange(1 << 30), "at": n, "warm": 3.0})
            ran = self.hold(jobs, 150)
            for data, why in ran:
                self.look(data, why)
                got = (data or {}).get("tasks", [])
                refused = [r for r in got if r["state"] == "refused"]
                if refused:
                    return {"pass": False, "why": ["refused: " + refused[0]["why"]]}
                if len(got) < 4 or any(r["state"] != "timed" for r in got):
                    tries += 1
                    if tries >= 6:
                        raise Aborted(f"the publication runs keep failing ({why})")
                    continue
                kinds = ["plan", "control", "plan", "control"] if data["at"] % 2 == 0 else ["control", "plan", "control", "plan"]
                self.keep(keys[data["at"]], "publication", setting_name(plan), {"kinds": kinds, "blocks": [r["blocks"] for r in got], "early": data["early"]})
        done = [self.cache[k] for k in keys]
        verdict = self.judge(done)
        self.say(f"  publication: saving {verdict['saving']:+.4f} ms of {verdict['default_ms']:.3f}, floor {verdict['floor']:.4f}: " + ("PASS" if verdict["pass"] else "no plan: " + "; ".join(verdict["why"])))
        return verdict

    @staticmethod
    def judge(processes):
        plan, control, per, early, late, base = [], [], [], [], [], []
        for p in processes:
            sides = {"plan": [], "control": []}
            for i, (kind, blocks) in enumerate(zip(p["kinds"], p["blocks"])):
                sides[kind].append((i, blocks))
                base += [b[1] for b in blocks]
            c = statistics.median(v for _, blocks in sides["control"] for v in savings(blocks))
            control += [v for _, blocks in sides["control"] for v in savings(blocks)]
            mine = [(b[0], v - c) for _, blocks in sides["plan"] for b, v in zip(blocks, savings(blocks))]
            plan += mine
            per.append(statistics.median(v for _, v in mine))
            for i, blocks in sides["plan"]:                      # made before the default's engine, or after it
                (early if i == 0 and p["early"] else late).append(statistics.median(savings(blocks)) - c)
        base = statistics.median(base)
        engines = [statistics.median(savings(b)) for p in processes for k, b in zip(p["kinds"], p["blocks"]) if k == "control"]
        floor = max(Search.least(base), 2 * 1.2533 * spread(engines) / math.sqrt(len(engines)), abs(statistics.median(engines)))
        values = [v for _, v in plan]
        saving, positive = statistics.median(values), sum(v > 0 for v in values)
        orders = [statistics.median(v for f, v in plan if f == flip) for flip in (0, 1)]
        made = [statistics.median(v) for v in (early, late) if v]
        p = sign_p(positive, len(values))
        why = []
        if len(values) < 32:
            why.append(f"only {len(values)} blocks")
        if saving <= floor:
            why.append(f"the gain {saving:+.4f} ms is not above the noise floor {floor:.4f} ms")
        if p >= 0.01:
            why.append(f"sign test: {positive} of {len(values)} blocks, p = {p:.3f}")
        if min(orders) <= 0 or min(made) <= 0:
            why.append(f"the orders disagree (blocks {orders[0]:+.4f}, {orders[1]:+.4f}; creation {', '.join('%+.4f' % m for m in made)})")
        if min(per) <= 0:
            why.append(f"{sum(v <= 0 for v in per)} of {len(per)} processes show no gain")
        return {"pass": not why, "why": why, "saving": saving, "floor": floor, "blocks": len(values), "positive": positive, "p": p, "orders": orders, "made": made,
                "per_process": per, "control": statistics.median(control), "control_engines": engines, "default_ms": base}

    def launch_shapes(self):
        """FP16 path: per 32-channel launch the weight place and rows per block that the engine's own bench finds fastest,
        as an NR_V2_SHAPE setting to try on the whole frame. Returns (setting or None, what to report)."""
        spec = ";".join(f"{p}.4.{b}.0" for p in BENCH_PLACES for b in BENCH_BANDS)
        key = self.key("bench32", spec)
        data = self.cache.get(key)
        if data is None:
            (data, why), = self.hold([{"bench": spec}], 180)
            if not data or not data.get("bench"):
                return None, {"failed": f"the bench of the 32-channel launches gave nothing ({why})"}
            data = {"bench": data["bench"], "frame": data["frame"]}
            self.keep(key, "bench32", "NR_V2_BENCH", data)
        table = {}                                              # (place, band) -> {launch: (fastest, median)}
        for line in data["bench"]:
            m = re.match(r"NR_V2_BENCH place (-?\d+) warps \d+ band\s+(\d+) pad\s+\d+:(.*?)\s+sum", line)
            if m:
                table[(int(m.group(1)), int(m.group(2)))] = {n: (float(a), float(b)) for n, a, b in re.findall(r"(\S+) ([\d.]+)/([\d.]+)", m.group(3))}
        size = re.match(r"(\d+)x(\d+), padded (\d+)x(\d+)", data["frame"] or "")
        own = table.get((-1, 0))
        if not own or not size:
            return None, {"failed": "the bench's table could not be read"}
        height, padded = int(size.group(2)), int(size.group(4))
        needed = (height - 1) // 2 + 2
        # the launches as onepass32h names them: mode, order, rows computed (engine.cu, bench_v2 and onepass32h)
        keys = {"first": (3, 0, padded), "enc0.0": (0, 0, padded // 2), "enc0.1": (2, 16, padded // 2),
                "dec0.0": (0, 32, needed + 1), "dec0.1": (0, 0, needed), "last": (1, 0, height)}
        chosen, report = [], {"own": own, "launches": {}}
        for name, (mode, order, rows) in keys.items():
            if name not in own:
                continue
            best = min(table, key=lambda c: table[c].get(name, (9e9, 9e9))[1])
            saved = own[name][1] - table[best][name][1]
            wins = best != (-1, 0) and saved > max(0.002, 0.01 * own[name][1]) and table[best][name][0] < own[name][0]
            report["launches"][name] = {"own_ms": own[name][1], "best": list(best), "best_ms": table[best][name][1], "wins": wins}
            if wins:
                chosen.append(f"{mode}.{order}.{rows}:{best[0]}.{best[1]}")
        report["setting"] = ";".join(chosen)
        return ({"NR_V2_SHAPE": ";".join(chosen)} if chosen else None), report

    # ---- what is written -----------------------------------------------------------------------------------------------
    def write(self, result, state):
        card, plan, verdict = self.card, result["plan"], result["publication"]
        date = time.strftime("%Y-%m-%d")
        path = "FP16" if self.fp16 else "FP8"
        lines, plan_file = [], self.out / "compact_nr.plan"
        if plan:
            lines = [f"# found by tune_engine.py on {date}: {Path(self.a.dll).name}, {path} path, {self.width}x{self.height}",
                     f"# against the defaults: {-verdict['saving']:+.3f} ms a frame of {verdict['default_ms']:.3f} ms, " + ("other stages on INT8: a picture as good, not the same bytes" if "NR_INT8" in plan else "same picture bit for bit"),
                     f"card = {card['name']}", f"sms = {card['sms']}"]
            if re.match(r"\d", card["driver"]):                  # the engine checks it: another driver, another search
                lines.append(f"driver = {card['driver']}")
            lines.append(f"date = {date}")
            if card.get("plan_build"):                           # an engine of another plan build will not use the file
                lines.append(f"build = {card['plan_build']}")
            lines += [f"[{self.width}x{self.height}]"] + [f"{k}={v}" for k, v in plan.items()]
            plan_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        elif state == "complete" and plan_file.is_file():
            plan_file.unlink()                                   # of an earlier search in this folder: it holds no longer
        seconds = round(time.monotonic() - self.began)
        (self.out / "engine_plan.json").write_text(json.dumps({"card": card, "date": date, "dll": Path(self.a.dll).name, "dll_sha256_16": self.dll_id,
                                                              "size": [self.width, self.height], "path": path, "base_env": self.base_env, "state": state, "default": self.default,
                                                              "holds": self.holds, "card_seconds": round(self.card_seconds, 1), "seconds": seconds,
                                                              "controls": [round(statistics.median(c), 4) for c in self.controls], **result}, indent=1), encoding="utf-8")
        log = self.incumbent_log
        ended = {"complete": "", "stopped": "  ** NOT COMPLETE: stopped; run the same command again **", "aborted": "  ** NOT COMPLETE: aborted, see the notes **"}[state]
        text = [f"tune_engine.py, {time.strftime('%Y-%m-%d %H:%M')}, {Path(self.a.dll).name} ({Path(self.a.dll).stat().st_size} bytes, SHA-256 {self.dll_id}...), "
                f"{Path(self.a.weights).name}, {self.width}x{self.height}, {f'a frame every {self.a.pace:g} times its own time' if self.a.pace else 'back to back'}" + ended,
                f"card: {card['name']} | compute capability {card['sm'] // 10}.{card['sm'] % 10} | {card['sms']} SMs | driver {card['driver']}",
                "nvidia-smi: " + cudrv.card_line(), "engine: " + log.get("path", "?"), "graph: " + log.get("graph", "?"),
                f"this run: {self.holds} holds of the card, {self.card_seconds:.0f} s on it, {seconds} s in all"]
        if self.default:
            text.append("TEST OF THE RULE: taken for the defaults: " + setting_name(self.default))
        if self.a.null:
            text.append("TEST OF THE RULE: the defaults against themselves; no plan may come out")

        def show(name, r):
            if r["state"] != "timed":
                return f"  {name:44s} {r['state'].upper()}: {r['why']}"
            return f"  {name[:76]:44s} {r['default_ms']:8.4f} -> {r['ms']:8.4f} ms  saving {r['saving']:+.4f} +-{r['error']:.4f} ({r['blocks']} blocks; by engine {', '.join('%+.3f' % v for v in r['engines'])})"

        def ranked(rows):
            return [show(n, r) for n, r in sorted(rows.items(), key=lambda kv: -kv[1].get("saving", -99))]

        if self.controls:
            c = [statistics.median(v) for v in self.controls]
            text += ["", f"Controls, a fresh default against the default ({len(c)} engines): median {statistics.median(c):+.4f}, spread {spread(c):.4f}, from {min(c):+.4f} to {max(c):+.4f} ms"]
        text += ["", "One switch at a time (same picture bit for bit unless REFUSED; NR_INT8: other stages, another picture):"] + ranked(result["singles"])
        if result.get("shapes") and result["shapes"].get("launches"):
            text += ["", "The six 32-channel launches alone (the engine's NR_V2_BENCH; place -1 and band 0 are its own choice):"]
            text += [f"  {n:8s} own {r['own_ms']:.3f} ms; best: place {r['best'][0]}, band {r['best'][1]}, {r['best_ms']:.3f} ms{'  -> into NR_V2_SHAPE' if r['wins'] else ''}"
                     for n, r in result["shapes"]["launches"].items()]
        if result["together"]:
            text += ["", "Switches that act on the same launches, together:"] + ranked(result["together"])
        if result["descent"]:
            text += ["", "Descent (each against the one before):"] + [show(setting_name(d["to"]), d["row"]) for d in result["descent"]]
        text += ["", "Publication, " + (setting_name(result["candidate"]) + " against the defaults on new data:" if verdict else "not run: " + ("no setting beat the defaults" if state == "complete" else "the search did not get there"))]
        if verdict and "saving" in verdict:
            text += [f"  saving {verdict['saving']:+.4f} ms of {verdict['default_ms']:.4f}; noise floor {verdict['floor']:.4f}; {verdict['positive']} of {verdict['blocks']} blocks gain (p = {verdict['p']:.2g})",
                     f"  block orders {verdict['orders'][0]:+.4f}, {verdict['orders'][1]:+.4f}; made before the default, after it {', '.join('%+.4f' % v for v in verdict['made'])}",
                     "  by process " + ", ".join("%+.4f" % v for v in verdict["per_process"])]
        if verdict:
            text.append("  PASS" if verdict["pass"] else "  no plan: " + "; ".join(verdict["why"]))
        text += ["", "compact_nr.plan:"] + (["  " + l for l in lines] or ["  none: the defaults stay" if state == "complete" else "  none yet"])
        if self.notes:
            text += ["", "Notes:"] + ["  " + n for n in self.notes]
        text += ["", "Per hold, card temperature before and after, seconds on the card: " + ", ".join(f"{b}->{a2} C {s} s" for b, a2, s in self.thermal)]
        body = "\n".join(text) + "\n"
        body = cudrv.scrub(body, [HERE, self.out.resolve(), Path(self.a.dll).resolve().parent, Path(self.a.weights).resolve().parent,
                                  Path.home(), tempfile.gettempdir()])
        (self.out / "engine_tune_result.txt").write_text(body, encoding="utf-8")
        self.say(f"written: {self.out.name}/engine_tune_result.txt" + (", compact_nr.plan" if plan else "") + f" ({self.holds} holds of the card, {self.card_seconds:.0f} s on it, {seconds} s in all)")
        if state == "complete":
            self.say("plan: " + (setting_name(plan) if plan else "none, the defaults stay"))

    def against(self, items, runs):
        """[(label, task)] against --dll with its defaults, `runs` processes. Returns [(label, row)]."""
        blocks = max(4, round(self.a.seconds / self.block_s(1)))
        out = []
        for _ in range(runs):
            ran = []
            while not ran:                                       # a process in thermal slowdown runs again; hold() ends it after three
                ran = self.hold([{"tasks": [{"blocks": blocks, **task} for _, task in items], "incumbent": {}, "hold": 1000, "seed": self.random.randrange(1 << 30)}],
                                150 + len(items) * (60 + 3 * self.a.seconds))
            (data, why), = ran
            self.look(data, why)
            got = {r["i"]: r for r in (data or {}).get("tasks", [])}
            for i, (label, _) in enumerate(items):
                r = got.get(i, {"state": "failed", "why": why})
                if r["state"] == "timed":
                    d = savings(r["blocks"])
                    r["text"] = (f"{statistics.median(b[1] for b in r['blocks']):.4f} -> {statistics.median(b[2] for b in r['blocks']):.4f} ms, paired "
                                 f"{-statistics.median(d):+.4f} +-{1.2533 * spread(d) / math.sqrt(len(d)):.4f} ms ({len(d)} blocks)")
                out.append((label, r))
        return out

    def compare(self):
        """Other builds or settings against --dll: same picture? paired time. --runs processes."""
        card = self.info()
        items = []
        for spec in self.a.compare:
            path, _, switches = spec.partition("@")
            env = settings_of(switches)
            other = Path(path).resolve()
            items.append((f"{other.name}{' with ' + setting_name(env) if env else ''}", {"env": env, "dll": None if other == Path(self.a.dll).resolve() else str(other)}))
        out = [f"against {Path(self.a.dll).name} on {card['name']}, {time.strftime('%Y-%m-%d %H:%M')}, {self.width}x{self.height}{', NR_FP16=1' if self.a.fp16 else ''}"]
        bad = 0
        for label, r in self.against(items, self.a.runs):
            bad += r["state"] != "timed"
            out.append(f"  {label}: " + (f"DIFFERENT PICTURE OR FAILED: {r.get('why')}" if r["state"] != "timed" else
                       f"same picture (6 frames with history); {r['text']}   its log: switches: {r['log'].get('switches', '?')}; graph: {r['log'].get('graph', '?')}"))
        body = cudrv.scrub("\n".join(out), [HERE, Path.home(), tempfile.gettempdir(), Path(self.a.dll).resolve().parent,
                                            *[Path(p.partition("@")[0]).resolve().parent for p in self.a.compare]])
        self.say(body)
        return 1 if bad else 0

    def replay(self):
        plan_file = Path(self.a.plan) if self.a.plan else self.out / "compact_nr.plan"
        if not plan_file.is_file():
            sys.exit("no compact_nr.plan to replay in " + self.out.name)
        card = self.info()
        text = plan_file.read_text(encoding="utf-8")
        switches = dict(re.findall(r"(?m)^(NR_\w+)\s*=\s*(\S+)\s*$", text))
        if not switches:
            self.say("the plan keeps every default: nothing to replay")
            return 0
        # the engine reads the plan's own text: what is replayed is the file, not this script's reading of it
        task = {"env": {}, "text": text} if card.get("in_memory") else {"env": {"NR_PLAN": str(plan_file.resolve())}}
        out = [f"replay of {plan_file.name} ({setting_name(switches)}) on {card['name']}, {time.strftime('%Y-%m-%d %H:%M')}, {Path(self.a.dll).name}, {self.width}x{self.height}"]
        bad = 0
        for label, r in self.against([("plan", task)], 3):
            bad += r["state"] != "timed"
            out.append(f"  NOT IDENTICAL, NOT USED OR FAILED: {r.get('why')}" if r["state"] != "timed" else f"  {'picture %.2f codes away (other stages on INT8)' % r['apart'] if 'apart' in r else 'identical picture'}; {r['text']}   engine: switches: {r['log'].get('switches', '?')}")
        body = cudrv.scrub("\n".join(out) + "\n", [plan_file.resolve().parent, HERE, Path.home(), tempfile.gettempdir(), Path(self.a.dll).resolve().parent])
        (self.out / "engine_replay.txt").write_text(body, encoding="utf-8")
        self.say(body)
        return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", default=str(next((p for p in (HERE / "compact_nr.dll", HERE / "compact-nr.dll") if p.is_file()), HERE / "compact_nr.dll")))
    ap.add_argument("--weights", default=str(HERE / "model_dwconv.fp16"))
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--out", default=str(HERE / "engine_tune"))
    ap.add_argument("--only", default="")
    ap.add_argument("--hold", type=float, default=45, help="seconds a process may have the card")
    ap.add_argument("--seconds", type=float, default=6, help="with --compare and --replay: timed seconds per engine")
    ap.add_argument("--pace", type=float, default=1.4, help="a frame every <pace> times the frame's own time; 0: back to back")
    ap.add_argument("--wrap", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0, help="seconds between two processes (a shared card)")
    ap.add_argument("--cool-wait", type=float, default=60, help="seconds to wait at most for a hot card before a process")
    ap.add_argument("--quick", action="store_true", help="fewer settings per switch (see QUICK in this file)")
    ap.add_argument("--no-levels", action="store_true", help="FP8 path: leave out the per-level bands (NR_FLOW_DOWN, NR_FLOW_UP)")
    ap.add_argument("--null", type=int, default=0, help="test of the rule: this many copies of the defaults as candidates")
    ap.add_argument("--default", default="", help="test of the rule: this setting taken for the defaults")
    ap.add_argument("--seed", type=int, default=None, help="of the random orders")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--plan", default="", help="with --replay: the plan file (default: compact_nr.plan in --out)")
    ap.add_argument("--compare", nargs="+", default=[], help="engine DLLs to hold against --dll, each <file>[@NR_X=1,NR_Y=2]")
    ap.add_argument("--runs", type=int, default=1, help="with --compare: processes")
    ap.add_argument("--base-env", default="", help="switches of every engine, the default's too: NR_X=1,NR_Y=2 (development)")
    ap.add_argument("--child", nargs="+", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        if len(a.child) > 1:                                     # one hold, several processes one after another
            for job_file in a.child:
                subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", job_file])
            return
        try:
            return child(a.child[0])
        except Exception as e:                                   # one line, no traceback: tracebacks carry folder names
            print(f"error {type(e).__name__}: {e}", flush=True)
            sys.exit(1)
    # No weights file: the engine takes the model inside its DLL when it has one (the released DLL), and says so if not.
    if not Path(a.dll).is_file():
        sys.exit(f"{Path(a.dll).name} is not here: put the engine's DLL next to this script, or name it with --dll")
    s = Search(a)
    try:
        sys.exit(s.compare() if a.compare else s.replay() if a.replay else s.search())
    except (Stopped, Aborted) as e:                              # a search writes what it has before it ends; these two have nothing to keep
        sys.exit(str(e) or "stopped")


if __name__ == "__main__":
    main()
