"""Autotuner for this engine's own kernels: finds, on this card, the setting of the engine's tuning switches (NR_*)
with the shortest frame, checks that the picture stays the same bit for bit, and writes the plan file the engine reads
when it is created (compact_nr.plan beside the DLL; native/plan.cuh). Python's standard library and the display driver
only: no toolkit, no NumPy, no game.

usage:  python tune_engine.py                 search, write compact_nr.plan into --out
        python tune_engine.py --replay        the plan of an earlier search against the defaults again (identity, time)
        python tune_engine.py --compare other.dll[@NR_X=1,NR_Y=2] ...
                                              other builds of the engine (with these switches) against --dll, in one
                                              process: same picture? paired time. For development: "off is the base".
  --dll <file>        the engine (default: compact_nr.dll beside this file; an RTX 20 runs compact_nr_sm75.dll)
  --weights <file>    default: model_dwconv.fp16 beside this file; where there is none, the model inside the DLL
  --size 1920x1080    the output size the plan is for
  --fp16              tune the FP16 path of a DLL that would run FP8 on this card (NR_FP16=1)
  --out <folder>      results, cache, plan (default: engine_tune beside this file)
  --only <regex>      only the switches whose name matches
  --seconds <n>       timed seconds per candidate (default 6)
  --batch <n>         candidates per process, which is one hold of the card (default 3: under a minute)
  --wrap "<command>"  a command every process is started through, e.g. "sh tools/gpu.sh" where a lock guards the card
  --limit <n>         stop after n processes; the same command goes on from the cache (results.jsonl)
To stop between two processes: create a file named STOP in the --out folder.

It writes into --out:
  engine_tune_result.txt   what to send back: card, every candidate's paired time against the default, what was refused
                           and why, the plan; no folder name and no user name in it
  compact_nr.plan          the plan: put it beside the engine's DLL (an engine without plan support ignores it)
  engine_plan.json         the same with every number
  results.jsonl            the cache: one line per finished process

Method (as tools/bench/card.py and the vendored SM75 tuner):
  - a fresh process per batch. In it the default engine and one candidate at a time, the candidate loaded from a private
    copy of the DLL with its switches set (an engine reads them when its DLL is loaded). NR_PLAN=0 for all: the default
    is the engine without any plan.
  - identity first: the first six frames of each engine, with motion and history; every output frame must be the same
    bytes as the default's (SHA-256), or the candidate is out. A candidate whose engine cannot be created is out.
    (An engine seeds its noise by its frame count, so only engines of the same age compare.)
  - time: blocks of six frames, default and candidate in turn, the order swapped every cycle; the first two frames of a
    block are not counted. The card's time by events around the frame. Per cycle the ratio of the block medians (a
    clock that moves during the run cancels), read in milliseconds at the default's median;
    a candidate wins if the median saving of the even cycles and of the odd cycles (the two orders) are both above
    0.01 ms and 0.2 % of the frame, and the saving is above three times its own error.
  - the first candidate of the search is the default itself: what it "saves" is the method's own error (reported).
  - at 70 C or more it waits for the card to cool to 64 C; every process loads the card for three seconds before it
    times anything (an idle card starts at a low clock); a process during which the default's time moved by 8 %
    (--drift) or more between its first and last candidate is thrown away and run again, twice at most.
  - winners are joined greedily: best first, each further switch kept only if the joined setting beats the one before
    in a paired run. The joined setting is then timed against the default three times (the plan's numbers).
  - only switches whose settings give the same picture are searched (the engine accepts no other from a plan):
    launch shapes, bands, and which of two equivalent kernels runs a stage. NR_PADDING and everything else with a
    quality cost is never tried.
"""
import argparse, ctypes as C, hashlib, json, os, re, shlex, shutil, signal, statistics, struct, subprocess, sys, tempfile, time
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
SWITCHES = [
    # name,              path,   values,                                  quick,              what it is
    ("NR_FLOW",          "fp8",  [6, 0, 3, 4, 5, 7, 8, 10, 12],           [6, 0, 4, 8],       "bands of rows per kernel in the frame's graph"),
    ("NR_FLOW_DUO",      "fp8",  ["0:100:0", "1:100:0", "2:100:0", "3:100:0", "0:100:1", "0:50:0"], ["0:100:0", "2:100:0"],
                                                                                              "bands, share, skew of the half-resolution pair"),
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
    # Launch geometry for a card with other SM counts than the one it was written on (NATIVE N18). NR_V2_ROWS_CTAS (CTAs per
    # SM of those kernels) and NR_G16_TEAM, NR_G16_ROUNDS act only beside another switch: a plan may set them by hand.
    ("NR_G16_CUT",       "fp16", ["0:0:0:0", "0:2:0:2", "0:3:0:3", "0:4:0:4"], ["0:0:0:0", "0:2:0:2"], "global contract and project: CTAs per SM of a job table"),
    ("NR_G16_ATT",       "fp16", ["2:3", "1:1", "1:2", "1:3", "2:2", "4:2"], ["2:3", "1:1", "1:2"], "global attention: warps a CTA, query tiles a warp"),
    ("NR_V2_ROWS",       "fp16", [0, 4, 8, 12],                           [0, 8, 12],         "window blocks of 256 (4) and 512 (8) channels in CTAs of row tiles"),
]
V1 = {name: values for name, path, values, _, _ in SWITCHES if path == "fp8"}
V2 = {name: values for name, path, values, _, _ in SWITCHES if path == "fp16"}
QUICK = {name: quick for name, _, _, quick, _ in SWITCHES}
# FP16 path, the six 32-channel launches one by one (NR_V2_SHAPE): the engine's own bench of them (NR_V2_BENCH) with the
# weights in each place and these rows per block; -1 and 0 are the engine's choice.
BENCH_PLACES, BENCH_BANDS = (-1, 0, 1, 2), (0, 32, 48, 64, 96, 128)
# Per-level bands (flow::Options down and up): second pass of the FP8 search, one position at a time.
LEVELS = {"NR_FLOW_DOWN": "full, half, 64, 128, 256, 512 channels", "NR_FLOW_UP": "512, 256, 128, 64 channels, half, full"}


class Frame(C.Structure):   # NrFrame of native/nr.h
    _fields_ = [("size", U), ("flags", U), ("input_rgba8", U64), ("output_rgba8", U64), ("motion_xy", U64),
                ("input_pitch", U), ("output_pitch", U), ("motion_width", U), ("motion_height", U), ("motion_pitch", U),
                ("motion_scale_x", C.c_float), ("motion_scale_y", C.c_float), ("intensity", C.c_float)]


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


def setting_name(s):
    return " ".join(f"{k}={v}" for k, v in sorted(s.items())) or "(default)"


# ---- one process on the card: the default engine and the batch's candidates, one at a time ---------------------------
def child(job_file):
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    Path(job_file + ".pid").write_text(str(os.getpid()))
    out = {"candidates": [], "state": "starting"}
    began = time.monotonic()

    def save():
        out["seconds"] = round(time.monotonic() - began, 1)      # how long this process has had the card
        Path(job["result"]).write_text(json.dumps(out), encoding="utf-8")

    save()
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
    if job.get("info"):
        try:                                                 # the engine's plan build, for the plan's "build" line (native/plan.cuh)
            os.add_dll_directory(str(Path(job["dll"]).resolve().parent))
            said = C.WinDLL(str(Path(job["dll"]).resolve())).nr_plan_build
            said.restype = C.c_char_p
            out["card"]["plan_build"] = said().decode()
        except (OSError, AttributeError, KeyError):          # an engine of before 2026-12-25 has no such entry: no line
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
    dll = Path(job["dll"]).resolve()
    scratch = Path(job["scratch"])
    os.add_dll_directory(str(dll.parent))

    def engine(path, env, log):
        """Loads a DLL with `env` set (its C runtime copies the environment when it is loaded) and creates an engine."""
        full = {**job["base_env"], **env, "NR_LOG": str(log)}
        full.setdefault("NR_PLAN", "0")
        old = {k: os.environ.get(k) for k in full}
        os.environ.update({k: str(v) for k, v in full.items()})
        try:
            nr = C.WinDLL(str(path))
            nr.nr_create.argtypes, nr.nr_create.restype = [C.c_wchar_p, C.c_int, U, U, C.POINTER(P)], C.c_int
            nr.nr_stream.argtypes, nr.nr_stream.restype = [P], P
            nr.nr_enqueue.argtypes, nr.nr_enqueue.restype = [P, C.POINTER(Frame)], C.c_int
            nr.nr_destroy.argtypes, nr.nr_destroy.restype = [P], None
            nr.nr_error.restype = C.c_char_p
            e = P()
            if nr.nr_create(str(Path(job["weights"]).resolve()), 0, w, h, C.byref(e)):
                raise RuntimeError("engine: " + nr.nr_error().decode(errors="replace"))
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        return nr, e, nr.nr_stream(e)

    def run(eng, flags):
        nr, e, stream = eng
        frame.flags = flags
        ok(cu.cuEventRecord(start, stream), "cuEventRecord")
        if nr.nr_enqueue(e, C.byref(frame)):
            raise RuntimeError("frame: " + nr.nr_error().decode(errors="replace"))
        ok(cu.cuEventRecord(stop, stream), "cuEventRecord"); ok(cu.cuEventSynchronize(stop), "cuEventSynchronize")
        ms = C.c_float()
        ok(cu.cuEventElapsedTime(C.byref(ms), start, stop), "cuEventElapsedTime")
        return ms.value

    def pictures(eng):
        """The first six frames of a new engine, with motion and history: the SHA-256 of each output."""
        hashes = []
        for i in range(6):
            run(eng, 1 if i == 0 else 2)
            ok(cu.cuMemcpyDtoH_v2(readback, target, len(image)), "read the output")
            hashes.append(hashlib.sha256(readback.raw).hexdigest())
        return hashes

    def log_lines(log):
        try:
            text = Path(log).read_text(encoding="utf-8", errors="replace")
        except OSError:
            return {}
        found = {}
        for key in ("path", "switches", "graph"):
            m = re.findall(r"\] " + key + r": (.*)", text)
            if m:
                found[key] = re.sub(r" ?NR_(LOG|PLAN)=\S+", "", m[-1 if key != "graph" else 0])[:300]
        return found

    if job.get("bench"):
        # NR_V2_BENCH: the engine times its six 32-channel launches alone for each configuration while it is created
        # (native/engine.cu, bench_v2) and writes the table into its log.
        out["state"] = "bench"
        save()
        copy = scratch / "bench.dll"
        shutil.copyfile(dll, copy)
        eng = engine(copy, {"NR_V2_BENCH": job["bench"], "NR_V2_BENCH_REPEAT": str(job.get("repeat", 12))}, scratch / "bench.log")
        eng[0].nr_destroy(eng[1])
        text = (scratch / "bench.log").read_text(encoding="utf-8", errors="replace")
        out["bench"] = re.findall(r"NR_V2_BENCH place.*", text)
        out["frame"] = (re.findall(r"\] frame: (\d+x\d+, padded \d+x\d+)", text) or [""])[-1]
        out["state"] = "done"
        return save()
    out["state"] = "default"
    save()
    base = engine(dll, job.get("default_env", {}), scratch / "default.log")
    reference = pictures(base)                               # an engine's first frames: its noise is seeded by its frame count
    warm = time.monotonic() + job.get("warm", 3.0)           # an idle card starts at a low clock: load it before any timing
    while time.monotonic() < warm:
        run(base, 2)
    out["reference"] = reference[-1]
    if len(set(reference)) < 2:
        raise RuntimeError("the default engine gives the same picture every frame: the check would mean nothing")
    out["default_log"] = log_lines(scratch / "default.log")
    for i, cand in enumerate(job["candidates"]):
        row = {"name": cand["name"], "env": cand["env"], "state": "creating"}
        out["candidates"].append(row)
        out["state"] = f"candidate {i}"
        save()
        copy = scratch / f"cand{i}.dll"
        shutil.copyfile(cand.get("dll") or dll, copy)
        try:
            eng = engine(copy, cand["env"], scratch / f"cand{i}.log")
        except (RuntimeError, OSError) as e:
            row["state"], row["why"] = "refused", "the engine is not created: " + str(e)[:300]
            continue
        row["log"] = log_lines(scratch / f"cand{i}.log")
        row["state"] = "checking"
        save()
        got = pictures(eng)                                  # its first frames against the default's first frames
        for _ in range(40):
            run(eng, 2)
            run(base, 2)
        row["identical"] = got == reference
        if not row["identical"]:
            row["state"], row["why"] = "refused", f"its picture differs from the default's ({sum(a != b for a, b in zip(got, reference))} of {len(got)} frames)"
            eng[0].nr_destroy(eng[1])
            continue
        row["state"] = "timing"
        save()
        block, both = job.get("block", 6), (base, eng)
        base_ms, cand_ms = [], []
        end = time.monotonic() + job["seconds"]
        cycle = 0
        while time.monotonic() < end or cycle < 8:
            for which in ((0, 1) if cycle % 2 == 0 else (1, 0)):
                t = [run(both[which], 2) for _ in range(block)][2:]
                (cand_ms if which else base_ms).append(statistics.median(t))
            cycle += 1
        row["state"] = "timed"
        row["default_ms"], row["ms"] = [round(v, 5) for v in base_ms], [round(v, 5) for v in cand_ms]
        eng[0].nr_destroy(eng[1])
        save()
    base[0].nr_destroy(base[1])
    out["state"] = "done"
    save()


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
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row["row"]
        self.processes = 0
        self.thermal, self.notes = [], []
        self.base_env = {"NR_ALLOW_NEWER_SM": "1"}           # lets the RTX 20 DLL start on a newer card; nothing on an RTX 20
        if a.fp16:
            self.base_env["NR_FP16"] = "1"
        self.base_env.update(kv.split("=", 1) for kv in a.base_env.split(",") if kv)
        self.dll_id = hashlib.sha256(Path(a.dll).read_bytes()).hexdigest()[:16]
        self.card = None

    def say(self, text):
        print(text, flush=True)

    def stopped(self):
        return (self.out / "STOP").exists() or (self.a.limit and self.processes >= self.a.limit)

    def run_child(self, job, seconds):
        scratch = Path(tempfile.mkdtemp(prefix="nrtune_"))
        job_file, result = scratch / "job.json", scratch / "result.json"
        job.update(result=str(result), scratch=str(scratch), dll=str(Path(self.a.dll).resolve()), weights=str(Path(self.a.weights).resolve()),
                   width=self.width, height=self.height, base_env=self.base_env)
        job_file.write_text(json.dumps(job), encoding="utf-8")
        wrap = [] if job.get("info") else shlex.split(self.a.wrap)   # reading the card's name needs no hold of the card
        cmd = wrap + [sys.executable, str(Path(__file__).resolve()), "--child", str(job_file)]
        said_file = scratch / "said.txt"                       # a file, not a pipe: an engine that prints a table would fill a pipe nobody reads
        with said_file.open("w", encoding="utf-8", errors="replace") as said_to:
            process = subprocess.Popen(cmd, stdout=said_to, stderr=subprocess.STDOUT)
        pid_file = Path(str(job_file) + ".pid")
        limit, killed = time.monotonic() + seconds, False
        while process.poll() is None:
            time.sleep(0.2)
            if not pid_file.exists():
                limit = time.monotonic() + seconds               # waiting for the card (a lock): the clock starts when it has it
            elif time.monotonic() > limit and not killed:
                try:                                             # the watchdog: the batch's own process, by its id
                    os.kill(int(pid_file.read_text()), signal.SIGTERM)
                except (OSError, ValueError):
                    pass
                killed, limit = True, time.monotonic() + 30
            elif time.monotonic() > limit:
                process.kill()
        text = said_file.read_text(encoding="utf-8", errors="replace").strip() if said_file.exists() else ""
        data = json.loads(result.read_text(encoding="utf-8")) if result.exists() else None
        shutil.rmtree(scratch, ignore_errors=True)
        said = [l[6:] for l in text.splitlines() if l.startswith("error ")]
        return data, process.returncode, killed, (said[-1] if said else text[-300:])

    def info(self):
        data, code, _, text = self.run_child({"info": True}, 60)
        if not data or "card" not in data:
            sys.exit("no CUDA card answered: " + text)
        self.card = data["card"]
        smi = cudrv.smi("name,driver_version")
        self.card["driver"] = smi[1] if smi else "unknown"
        return self.card

    def key(self, stage, default_env, env):
        text = json.dumps([self.card["name"], self.card["driver"], self.dll_id, self.width, self.height, self.base_env, stage,
                           sorted(default_env.items()), sorted(env.items()), self.a.seconds])
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def measure(self, stage, settings, default_env=None, fresh=False, other=None):
        """Candidate settings against the default (or against `default_env`), from the cache where it has them.
        Returns {name: row} or None when stopped. row: state, why | default_ms, ms, saving, even, odd, wins."""
        default_env = default_env or {}
        rows, todo = {}, []
        for s in settings:
            k = self.key(stage, default_env, s)
            if k in self.cache and not fresh:
                rows[setting_name(s)] = self.cache[k]
            else:
                todo.append((k, s))
        for i in range(0, len(todo), self.a.batch):
            group = todo[i:i + self.a.batch]
            for attempt in range(3 + len(group)):
                if self.stopped():
                    return None
                if self.processes and self.a.pause:
                    time.sleep(self.a.pause)                     # leave the card to others between two holds
                before = cudrv.cool(wait=self.a.cool_wait, say=self.say)
                budget = 150 + len(group) * (self.a.seconds + 60)
                data, code, killed, text = self.run_child({"candidates": [{"name": setting_name(s), "env": {k2: str(v) for k2, v in s.items()}, "dll": other} for _, s in group],
                                                           "default_env": {k2: str(v) for k2, v in default_env.items()}, "seconds": self.a.seconds}, budget)
                self.processes += 1
                after = cudrv.temperature()
                self.thermal.append((stage, before, after, (data or {}).get("seconds")))
                got = {c["name"]: c for c in (data or {}).get("candidates", [])}
                if not data or data.get("state") != "done":
                    # the process ended early: what it was at is refused, the candidates behind it run again
                    at = next((c for c in got.values() if c["state"] in ("creating", "checking", "timing")), None)
                    if at is None:
                        why = f"the process ended before the first candidate (exit {code}{', stopped by the watchdog' if killed else ''}): {text}"
                        self.notes.append(why)
                        for _, s in group:
                            rows[setting_name(s)] = {"state": "refused", "why": why, "env": s}
                        group = []
                        break
                    at["state"], at["why"] = "refused", (f"the process {'did not end and was stopped by the watchdog' if killed else f'ended (exit {code})'}"
                                                         f" while the candidate was {at['state']}: {text}")
                timed = [c for c in got.values() if c["state"] == "timed"]
                if len(timed) > 1 and attempt < 2:
                    first, last = statistics.median(timed[0]["default_ms"]), statistics.median(timed[-1]["default_ms"])
                    if abs(last / first - 1) >= self.a.drift:
                        self.say(f"    thrown away: the default moved from {first:.3f} to {last:.3f} ms inside the process; again")
                        continue
                if data and "default_log" in data:
                    self.default_log = data["default_log"]
                rest = []
                for k, s in group:
                    c = got.get(setting_name(s))
                    if c is None:
                        rest.append((k, s))
                        continue
                    row = self.judge(c)
                    rows[setting_name(s)] = row
                    with self.cache_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": k, "stage": stage, "name": setting_name(s), "row": row}) + "\n")
                    self.cache[k] = row
                group = rest
                if not group:
                    break
            for _, s in group:                                   # never reached: the processes kept ending early
                rows.setdefault(setting_name(s), {"state": "refused", "why": "not measured: the processes before it ended early", "env": s})
        return rows

    def together(self, stage, items, default_env=None):
        """Named candidates in one process, each against the default: items = [(label, env, dll or None)]. Returns the rows in
        order, or None when stopped. For the runs that close a search (the plan three times, the default again)."""
        default_env = default_env or {}
        keys = [self.key(f"{stage} / {label} / {dll or ''}", default_env, env) for label, env, dll in items]
        if all(k in self.cache for k in keys):
            return [self.cache[k] for k in keys]
        for attempt in range(3):
            if self.stopped():
                return None
            if self.processes and self.a.pause:
                time.sleep(self.a.pause)
            before = cudrv.cool(wait=self.a.cool_wait, say=self.say)
            data, code, killed, text = self.run_child({"candidates": [{"name": label, "env": {k: str(v) for k, v in env.items()}, "dll": dll} for label, env, dll in items],
                                                       "default_env": {k: str(v) for k, v in default_env.items()}, "seconds": self.a.seconds},
                                                      150 + len(items) * (self.a.seconds + 60))
            self.processes += 1
            self.thermal.append((stage, before, cudrv.temperature(), (data or {}).get("seconds")))
            got = {c["name"]: c for c in (data or {}).get("candidates", [])}
            timed = [c for c in got.values() if c["state"] == "timed"]
            if len(timed) > 1 and attempt < 2:
                first, last = statistics.median(timed[0]["default_ms"]), statistics.median(timed[-1]["default_ms"])
                if abs(last / first - 1) >= self.a.drift:
                    self.say(f"    thrown away: the default moved from {first:.3f} to {last:.3f} ms inside the process; again")
                    continue
            if data and "default_log" in data:
                self.default_log = data["default_log"]
            rows = []
            for (label, env, dll), k in zip(items, keys):
                c = got.get(label)
                row = self.judge(c) if c else {"state": "refused", "why": f"not run: the process ended early (exit {code}): {text}", "env": env}
                rows.append(row)
                if c and data.get("state") == "done":
                    with self.cache_file.open("a", encoding="utf-8") as f:
                        f.write(json.dumps({"key": k, "stage": stage, "name": label, "row": row}) + "\n")
                    self.cache[k] = row
            return rows
        return None

    def launch_shapes(self):
        """FP16 path: per 32-channel launch the weight place and rows per block that the engine's own bench finds fastest,
        as an NR_V2_SHAPE setting to try on the whole frame. Returns (setting or None, what to report)."""
        spec = ";".join(f"{p}.4.{b}.0" for p in BENCH_PLACES for b in BENCH_BANDS)
        key = self.key("bench32", {}, {"NR_V2_BENCH": spec})
        if key in self.cache:
            data = self.cache[key]
        else:
            if self.stopped():
                return None, None
            cudrv.cool(wait=self.a.cool_wait, say=self.say)
            data, code, killed, text = self.run_child({"bench": spec, "candidates": []}, 180)
            self.processes += 1
            if not data or not data.get("bench"):
                return None, {"failed": f"the bench of the 32-channel launches gave nothing (exit {code}): {text}"}
            data = {"bench": data["bench"], "frame": data["frame"]}
            with self.cache_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "stage": "bench32", "name": "NR_V2_BENCH", "row": data}) + "\n")
            self.cache[key] = data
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

    @staticmethod
    def judge(c):
        if c["state"] != "timed":
            return {"state": "refused", "why": c.get("why", c["state"]), "env": c["env"]}
        # per cycle the candidate's time over the default's, so that a clock that moves during the run cancels;
        # in milliseconds at the default's median
        base = statistics.median(c["default_ms"])
        diffs = [(1 - t / b) * base for b, t in zip(c["default_ms"], c["ms"])]
        even, odd = statistics.median(diffs[0::2]), statistics.median(diffs[1::2])
        med = statistics.median(diffs)
        mad = statistics.median(abs(d - med) for d in diffs)
        return {"state": "timed", "env": c["env"], "default_ms": base, "ms": statistics.median(c["ms"]), "saving": med,
                "error": 1.4826 * mad / max(1, len(diffs)) ** 0.5 * 1.25, "even": even, "odd": odd, "cycles": len(diffs),
                "wins": min(even, odd) > max(0.01, 0.002 * base) and med > 3 * 1.4826 * mad / max(1, len(diffs)) ** 0.5 * 1.25, "log": c.get("log", {})}

    def table(self):
        fp16 = self.a.fp16 or "sm75" in Path(self.a.dll).name.lower() or self.card["sm"] < 89
        table = V2 if fp16 else V1
        if self.a.quick:
            table = {k: QUICK[k] for k in table}
        return fp16, {k: v for k, v in table.items() if re.search(self.a.only, k)}

    def search(self):
        card = self.info()
        fp16, table = self.table()
        self.fp16 = fp16
        self.say(f"{card['name']}, {card['sms']} SMs, driver {card['driver']}; {Path(self.a.dll).name}, {self.width}x{self.height}, "
                 f"{'FP16' if fp16 else 'FP8'} path; {sum(len(v) - 1 for v in table.values())} settings of {len(table)} switches")
        result = {"singles": {}, "control": None, "joined": [], "levels": {}, "final": [], "plan": {}, "shapes": None}
        complete = True

        def done():
            self.write(result, complete)
            return 0

        control = self.measure("control", [{}])
        if control is None:
            complete = False
            return done()
        result["control"] = control[setting_name({})]
        c = result["control"]
        self.say(f"  control (the default against itself): {c.get('saving', 0):+.4f} ms" if c["state"] == "timed" else f"  control failed: {c['why']}")
        if c["state"] != "timed":
            complete = False
            return done()
        # every setting of every switch, as many to a process as --batch says
        rows = self.measure("single", [{switch: v} for switch, values in table.items() for v in values[1:]])
        if rows is None:
            complete = False
            return done()
        result["singles"].update(rows)
        for name, r in rows.items():
            self.say(f"  {name:28s} " + (f"{r['saving']:+.4f} ms (even {r['even']:+.4f}, odd {r['odd']:+.4f}){'  WINS' if r['wins'] else ''}" if r["state"] == "timed" else "REFUSED: " + r["why"]))
        if fp16 and re.search(self.a.only, "NR_V2_SHAPE"):
            setting, report = self.launch_shapes()
            if report is None:
                complete = False
                return done()
            result["shapes"] = report
            if report.get("failed"):
                self.notes.append(report["failed"])
            for name, r in report.get("launches", {}).items():
                self.say(f"  32-channel launch {name:7s} alone: own choice {r['own_ms']:.3f} ms, best place {r['best'][0]} band {r['best'][1]} {r['best_ms']:.3f} ms{'  taken' if r['wins'] else ''}")
            if setting:
                rows = self.measure("single", [setting])
                if rows is None:
                    complete = False
                    return done()
                result["singles"].update(rows)
                for name, r in rows.items():
                    self.say(f"  {name[:60]:28s} " + (f"{r['saving']:+.4f} ms (even {r['even']:+.4f}, odd {r['odd']:+.4f}){'  WINS' if r['wins'] else ''}" if r["state"] == "timed" else "REFUSED: " + r["why"]))
        # join the winners, best value per switch, best switch first
        best = {}
        for name, r in result["singles"].items():
            if r["state"] == "timed" and r["wins"]:
                (switch, value), = r["env"].items()
                if switch not in best or min(r["even"], r["odd"]) > min(best[switch][1]["even"], best[switch][1]["odd"]):
                    best[switch] = (value, r)
        plan = {}
        for switch, (value, r) in sorted(best.items(), key=lambda kv: -min(kv[1][1]["even"], kv[1][1]["odd"])):
            trial = {**plan, switch: value}
            if not plan:
                plan = trial
                continue
            rows = self.measure("join", [trial], default_env=plan)
            if rows is None:
                complete = False
                break
            r2 = rows[setting_name(trial)]
            kept = r2["state"] == "timed" and r2["wins"]
            result["joined"].append({"added": f"{switch}={value}", "to": setting_name(plan), "row": r2, "kept": kept})
            self.say(f"  join {switch}={value} to {setting_name(plan)}: " + (f"{r2['saving']:+.4f} ms{'  kept' if kept else '  not kept'}" if r2["state"] == "timed" else "REFUSED: " + r2["why"]))
            if kept:
                plan = trial
        # per-level bands, FP8 path: one position at a time around the plan's band count
        if complete and not fp16 and re.search(self.a.only, "NR_FLOW_DOWN") and not self.a.no_levels and int(plan.get("NR_FLOW", 6)) >= 2:
            bands = int(plan.get("NR_FLOW", 6))
            current = {"NR_FLOW_DOWN": [bands] * 6, "NR_FLOW_UP": [bands] * 6}
            for switch in LEVELS:
                for position in range(6):
                    trials = []
                    for value in sorted({max(1, bands - 3), max(1, bands - 2), bands + 3} - {bands}):
                        levels = list(current[switch]); levels[position] = value
                        trials.append({**plan, **{s: ",".join(map(str, v)) for s, v in current.items() if s != switch and v != [bands] * 6},
                                       switch: ",".join(map(str, levels))})
                    base_env = {**plan, **{s: ",".join(map(str, v)) for s, v in current.items() if v != [bands] * 6}}
                    rows = self.measure("levels", trials, default_env=base_env)
                    if rows is None:
                        complete = False
                        break
                    result["levels"].update({f"{n}  [against {setting_name(base_env)}]": r for n, r in rows.items()})
                    won = [(n, r) for n, r in rows.items() if r["state"] == "timed" and r["wins"]]
                    for n, r in rows.items():
                        self.say(f"  {switch} position {position}: {r['env'].get(switch)} " + (f"{r['saving']:+.4f} ms{'  WINS' if r['wins'] else ''}" if r["state"] == "timed" else "REFUSED: " + r["why"]))
                    if won:
                        n, r = max(won, key=lambda nr: min(nr[1]["even"], nr[1]["odd"]))
                        current[switch] = [int(v) for v in r["env"][switch].split(",")]
                if not complete:
                    break
            for s, v in current.items():
                if v != [bands] * 6:
                    plan[s] = ",".join(map(str, v))
        # the plan against the default, three times
        if plan and complete:
            rows = self.together("final", [(f"plan, run {i + 1}", plan, None) for i in range(3)] + [("(default) again", {}, None)])
            if rows is None:
                complete = False
            else:
                result["final"], result["control_end"] = rows[:3], rows[3]
            good = [r for r in result["final"] if r["state"] == "timed"]
            if len(good) < 3 or statistics.median(r["saving"] for r in good) <= 0 or not all(r["saving"] > 0 for r in good):
                self.notes.append(f"the joined setting ({setting_name(plan)}) did not save time in all three final runs: the plan keeps the defaults")
                result["rejected_plan"] = plan
                plan = {}
        if complete and not result.get("control_end"):
            again = self.measure("control at the end", [{}])
            if again:
                result["control_end"] = again[setting_name({})]
        result["plan"] = plan if complete else {}
        return done()

    def write(self, result, complete):
        card, plan = self.card, result["plan"]
        date = time.strftime("%Y-%m-%d")
        fp16 = getattr(self, "fp16", False)
        final = [r for r in result["final"] if r["state"] == "timed"]
        lines = [f"# found by tune_engine.py on {date}: {Path(self.a.dll).name}, {'FP16' if fp16 else 'FP8'} path, {self.width}x{self.height}",
                 f"card = {card['name']}", f"sms = {card['sms']}", f"driver = {card['driver']}", f"date = {date}"]
        if card.get("plan_build"):                           # an engine of another plan build will not use the file
            lines.append(f"build = {card['plan_build']}")
        if final and plan:
            changes = ", ".join("%+.3f" % -r["saving"] for r in final)
            frame_ms = statistics.median(r["default_ms"] for r in final)
            lines.append(f"# against the defaults: {changes} ms a frame of {frame_ms:.3f} ms, same picture bit for bit")
        lines.append(f"[{self.width}x{self.height}]")
        lines += [f"{k}={v}" for k, v in plan.items()] or ["# the defaults are the best found here: no switch"]
        if complete:
            (self.out / "compact_nr.plan").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (self.out / "engine_plan.json").write_text(json.dumps({"card": card, "date": date, "dll": Path(self.a.dll).name, "dll_sha256_16": self.dll_id,
                                                              "size": [self.width, self.height], "path": "FP16" if fp16 else "FP8",
                                                              "base_env": self.base_env, "complete": complete, **result}, indent=1), encoding="utf-8")
        log = getattr(self, "default_log", {})
        text = [f"tune_engine.py, {time.strftime('%Y-%m-%d %H:%M')}, {Path(self.a.dll).name} ({Path(self.a.dll).stat().st_size} bytes, SHA-256 {self.dll_id}...), "
                f"{Path(self.a.weights).name}, {self.width}x{self.height}, {self.a.seconds} s a candidate" + ("" if complete else "  ** NOT COMPLETE: stopped; run the same command again **"),
                f"card: {card['name']} | compute capability {card['sm'] // 10}.{card['sm'] % 10} | {card['sms']} SMs | driver {card['driver']}",
                "nvidia-smi: " + cudrv.card_line(), "engine: " + log.get("path", "?"), "graph: " + log.get("graph", "?"), ""]

        def show(name, r):
            if r["state"] != "timed":
                return f"  {name:44s} REFUSED: {r['why']}"
            return (f"  {name[:76]:44s} {r['default_ms']:8.4f} -> {r['ms']:8.4f} ms  saving {r['saving']:+.4f} +-{r['error']:.4f} (even {r['even']:+.4f}, odd {r['odd']:+.4f}; "
                    f"{r['cycles']} cycles){'  WINS' if r['wins'] else ''}")

        if result["control"]:
            text += ["Control, the default against itself (the method's own error):", show("(default)", result["control"])]
        if result.get("control_end"):
            text.append(show("(default), at the end", result["control_end"]))
        text += ["", "One switch at a time against the default (same picture bit for bit unless REFUSED):"]
        text += [show(n, r) for n, r in result["singles"].items()]
        if result.get("shapes") and result["shapes"].get("launches"):
            text += ["", "The six 32-channel launches alone (the engine's NR_V2_BENCH; place -1 and band 0 are its own choice):"]
            text += [f"  {n:8s} own {r['own_ms']:.3f} ms; best: place {r['best'][0]}, band {r['best'][1]}, {r['best_ms']:.3f} ms{'  -> into NR_V2_SHAPE' if r['wins'] else ''}"
                     for n, r in result["shapes"]["launches"].items()]
        if result["joined"]:
            text += ["", "Joining the winners (each against the setting before it):"]
            text += [show(f"{j['added']} added to {j['to']}", j["row"]) + ("  kept" if j["kept"] else "  not kept") for j in result["joined"]]
        if result["levels"]:
            text += ["", "Bands per level (each against the setting before it):"]
            text += [show(n[:44], r) for n, r in result["levels"].items()]
        text += ["", "The plan against the default, three runs:"] + ([show(setting_name(result.get("rejected_plan") or plan), r) for r in result["final"]] or ["  (no switch won: nothing to run)"])
        text += ["", "compact_nr.plan:"] + ["  " + l for l in lines]
        if self.notes:
            text += ["", "Notes:"] + ["  " + n for n in self.notes]
        text += ["", "Per process, card temperature before and after and seconds on the card: " + ", ".join(f"{b}->{a2} C {s} s" for _, b, a2, s in self.thermal)]
        body = "\n".join(text) + "\n"
        body = cudrv.scrub(body, [HERE, self.out.resolve(), Path(self.a.dll).resolve().parent, Path(self.a.weights).resolve().parent,
                                  Path.home(), tempfile.gettempdir()])
        (self.out / "engine_tune_result.txt").write_text(body, encoding="utf-8")
        self.say(f"written: {self.out.name}/engine_tune_result.txt" + (", compact_nr.plan" if complete else " (not complete: run the same command again)"))
        if complete:
            self.say("plan: " + (setting_name(plan) if plan else "the defaults stay"))

    def compare(self):
        """Other builds or settings against --dll in one process: same picture? paired time. --runs processes."""
        card = self.info()
        items = []
        for spec in self.a.compare:
            path, _, switches = spec.partition("@")
            env = dict(kv.split("=", 1) for kv in switches.split(",") if kv)
            items.append((f"{Path(path).name}{' with ' + setting_name(env) if env else ''}", env, str(Path(path).resolve())))
        out = [f"against {Path(self.a.dll).name} on {card['name']}, {time.strftime('%Y-%m-%d %H:%M')}, {self.width}x{self.height}{', NR_FP16=1' if self.a.fp16 else ''}"]
        bad = 0
        for i in range(self.a.runs):
            rows = self.together(f"compare {time.strftime('%Y%m%d-%H%M%S')} {i}", items)
            if rows is None:
                self.say("stopped"); return 1
            for (label, env, dll), r in zip(items, rows):
                bad += r["state"] != "timed"
                out.append(f"  {label}: " + ("DIFFERENT PICTURE OR FAILED: " + r["why"] if r["state"] != "timed" else
                           f"same picture (6 frames with history); {r['default_ms']:.4f} -> {r['ms']:.4f} ms, paired {-r['saving']:+.4f} +-{r['error']:.4f} ms ({r['cycles']} cycles)"
                           f"   its log: switches: {r['log'].get('switches', '?')}; graph: {r['log'].get('graph', '?')}"))
        body = "\n".join(out)
        plans = [Path(v).resolve().parent for p in self.a.compare for k, _, v in [kv.partition("=") for kv in p.partition("@")[2].split(",") if kv] if k == "NR_PLAN"]
        body = cudrv.scrub(body, [HERE, Path.home(), tempfile.gettempdir(), Path(self.a.dll).resolve().parent, *plans,
                                  *[Path(p.partition("@")[0]).resolve().parent for p in self.a.compare]])
        self.say(body)
        return 1 if bad else 0

    def replay(self):
        plan_file = Path(self.a.plan) if self.a.plan else self.out / "compact_nr.plan"
        if not plan_file.is_file():
            sys.exit("no compact_nr.plan to replay in " + self.out.name)
        card = self.info()
        text = plan_file.read_text(encoding="utf-8")
        named = re.search(r"(?m)^card\s*=\s*(.+)$", text)
        if named and named.group(1).strip() != card["name"]:
            self.say(f"the plan is for {named.group(1).strip()}; this card is {card['name']}: the engine would not use it")
            return 1
        built = re.search(r"(?m)^build\s*=\s*(.+)$", text)
        if built and card.get("plan_build") and built.group(1).strip() != card["plan_build"]:
            self.say(f"the plan was found with plan build {built.group(1).strip()}; this engine's is {card['plan_build']}: the engine would not use it")
            return 1
        switches = dict(re.findall(r"(?m)^(NR_\w+)\s*=\s*(\S+)\s*$", text))
        if not switches:
            self.say("the plan keeps every default: nothing to replay")
            return 0
        # the engine reads the file itself (NR_PLAN): what is replayed is the file, not this script's reading of it
        env = {"NR_PLAN": str(plan_file.resolve())}
        rows = self.together(f"replay {time.strftime('%Y%m%d-%H%M%S')}", [(f"plan, run {i + 1}", env, None) for i in range(3)])
        if rows is None:
            self.say("stopped"); return 1
        bad = [r for r in rows if r["state"] != "timed"]
        out = [f"replay of {plan_file.name} ({setting_name(switches)}) on {card['name']}, {time.strftime('%Y-%m-%d %H:%M')}, {Path(self.a.dll).name}, {self.width}x{self.height}"]
        for r in rows:
            if r["state"] != "timed":
                out.append("  NOT IDENTICAL OR FAILED: " + r["why"])
            else:
                out.append(f"  identical picture; {r['default_ms']:.4f} -> {r['ms']:.4f} ms, saving {r['saving']:+.4f} +-{r['error']:.4f} ms (even {r['even']:+.4f}, odd {r['odd']:+.4f})"
                           f"   engine: switches: {r['log'].get('switches', '?')}")
        body = "\n".join(out) + "\n"
        body = cudrv.scrub(body, [plan_file.resolve().parent, HERE, Path.home(), tempfile.gettempdir(), Path(self.a.dll).resolve().parent])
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
    ap.add_argument("--seconds", type=float, default=6)
    ap.add_argument("--batch", type=int, default=3)
    ap.add_argument("--wrap", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0, help="seconds between two processes (a shared card)")
    ap.add_argument("--cool-wait", type=float, default=60, help="seconds to wait at most for a hot card before a process")
    ap.add_argument("--drift", type=float, default=0.08, help="a process whose default moved by this fraction or more is run again")
    ap.add_argument("--quick", action="store_true", help="fewer settings per switch (see QUICK in this file)")
    ap.add_argument("--no-levels", action="store_true", help="FP8 path: leave out the per-level bands (NR_FLOW_DOWN, NR_FLOW_UP)")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--plan", default="", help="with --replay: the plan file (default: compact_nr.plan in --out)")
    ap.add_argument("--compare", nargs="+", default=[], help="engine DLLs to hold against --dll, each <file>[@NR_X=1,NR_Y=2]")
    ap.add_argument("--runs", type=int, default=1, help="with --compare: processes")
    ap.add_argument("--base-env", default="", help="switches of every engine, the default's too: NR_X=1,NR_Y=2 (development)")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        try:
            return child(a.child)
        except Exception as e:                                   # one line, no traceback: tracebacks carry folder names
            print(f"error {type(e).__name__}: {e}", flush=True)
            sys.exit(1)
    # No weights file: the engine takes the model inside its DLL when it has one (the released DLL), and says so if not.
    if not Path(a.dll).is_file():
        sys.exit(f"{Path(a.dll).name} is not here: put the engine's DLL next to this script, or name it with --dll")
    s = Search(a)
    sys.exit(s.compare() if a.compare else s.replay() if a.replay else s.search())


if __name__ == "__main__":
    main()
