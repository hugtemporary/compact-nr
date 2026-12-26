"""Kernel-level autotuner for nr-dropin's PTX kernels under the CUDA driver: finds, per kernel family and shape, the
variant and launch geometry that is fastest on this card, and writes a plan. No Vulkan, no toolkit, no NumPy: Python's
standard library and the display driver.

usage:  python tune_ptx.py                         search every family of the pack this card can run, write the plan
        python tune_ptx.py --replay                re-check and re-time the plan of an earlier search against the defaults
  --pack <folder or zip>   the candidate pack (default: pack.zip or pack/ beside this file; made by candidates.py)
  --out <folder>           results, cache and plan (default: ptx_tune beside this file)
  --families <regex>       only these families
  --seconds <n>            time on the card per batch (default 25; a batch is one process and one hold of the card)
  --wrap "<command>"       a command every batch is started through, e.g. "sh tools/gpu.sh" where a lock guards the card
  --limit <n>              stop after n batches (the search resumes from its cache with the same command)
To stop a search between two batches: create a file named STOP in the --out folder. Nothing is lost: results.jsonl
is the cache, and the same command goes on where it stopped.

Put this file, cudrv.py and pack.zip in one folder and run it there. Close what else uses the graphics card and plug
a laptop in. It writes into --out:
  ptx_tune_result.txt   what to send back: the card, per family the default's and the chosen variant's time, every
                        candidate's result and why it was refused; no folder name and no user name in it
  ptx_plan.json         the plan: card, SM count, driver, date, pack; per family and shape the variant chosen, its
                        launch geometry and both times
  ptx.plan              the same choices as lines for the engine's plan file (compact_nr.plan)
  variants/             the PTX text of every chosen variant, under the name the plan line uses
  results.jsonl         the cache: one line per finished batch

Method (nr-dropin's SM75 tuner, tools/ptx_gen/SM75-autotuning.md, without its Vulkan host):
  - a candidate is first run once on fixed operands (pseudo-random finite values, the same everywhere): the bytes it
    writes must be the default kernel's, bit for bit, or it is out. A candidate the driver refuses is out too.
  - what is timed is the family's launches as the frame issues them: `per_frame` times in a row, each with another
    copy of the weights (a block of the network has its own, so they do not stay in the L2 cache), by events on the card.
    As in the engine the launches are captured into a graph and started with one call, behind work still in progress
    on the same stream: the host's pace is not in the time.
  - every cycle times the default and every candidate once; odd cycles run them in reverse order. A candidate is kept
    only if it saves more than 1 % and more than 0.0005 ms in the even cycles and in the odd cycles (both run orders).
  - a batch first loads the card for a few seconds without counting (an idle card starts at a low clock). A batch
    whose default still drifts by 8 % (--drift) or more between its first and last third is thrown away and run
    again, twice at most. Savings are taken per cycle as the candidate's time over the default's.
  - at 70 C or more the search waits (--cool-wait seconds at most) for the card to cool to 64 C before a batch. A batch
    during which the card's thermal-slowdown counters moved and its default drifted by 3 % or more is thrown away and
    run again, once (where the driver reports the counters; a laptop under load counts all the time, which is why
    the drift decides).
  - the best candidates of the first pass are timed again together, longer; the plan is made from that second pass.
  - replay: the plan's choice against the default again (identity, then time).
"""
import argparse, hashlib, json, os, random, re, shlex, signal, statistics, subprocess, sys, tempfile, time, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cudrv
from cudrv import u32, u64

KEEP_LIMIT = {"mlp_split_l4_i8_k16_ptx": ".maxnreg 128"}     # nr-dropin's load_ptx: the one sm_75 kernel that keeps a limit


# ---- the pack ----------------------------------------------------------------------------------------------------
class Pack:
    def __init__(self, path):
        self.path = Path(path)
        self.zip = zipfile.ZipFile(self.path) if self.path.is_file() else None
        self.index = json.loads(self._read("index.json"))
        self.id = self.index["id"]

    def _read(self, name):
        if self.zip:
            return self.zip.read(name).decode("utf-8")
        return (self.path / name).read_text(encoding="utf-8")

    def text(self, name):
        return self._read("ptx/" + name)

    def family(self, name):
        return next(f for f in self.index["families"] if f["name"] == name)


def find_pack(named):
    for c in ([Path(named)] if named else [HERE / "pack.zip", HERE / "pack"]):
        if c.exists():
            return c
    sys.exit("the candidate pack is not here: put pack.zip next to this script or name it with --pack")


def for_card(text, entry, sm):
    """The text this card is given: an sm_75 kernel loses its register limit on a newer card, as in nr-dropin's loader."""
    if sm > 75 and "\n.target sm_75\n" in text:
        return re.sub(r"(?m)^\.maxnreg \d+$", KEEP_LIMIT.get(entry, ""), text)
    return text


def arch_of(sm, target):
    return "sm_120" if sm >= 100 else target


# ---- operands ------------------------------------------------------------------------------------------------------
def operand(kind, nbytes, seed):
    """Pseudo-random finite values, the same on every machine. f16: magnitudes 2^-7 to 2^-3; e4m3: 2^-3 to 2^-1.
    Sums of a few thousand products of them stay far inside FP16."""
    raw = random.Random(seed).getrandbits(8 * nbytes)          # what randbytes() of Python 3.9 gives, also on 3.8
    if kind == "f16":        # keep sign, mantissa and two exponent bits; exponent field 8 to 11
        keep, put = b"\xff\x8f" * (nbytes // 2), b"\x00\x20" * (nbytes // 2)
    elif kind == "e4m3":     # keep sign, mantissa and one exponent bit; exponent field 4 or 5
        keep, put = b"\x8f" * nbytes, b"\x20" * nbytes
    else:
        raise ValueError(kind)
    return ((raw & int.from_bytes(keep, "little")) | int.from_bytes(put, "little")).to_bytes(nbytes, "little")


# ---- one batch on the card (a process of its own) --------------------------------------------------------------------
def child(job_file):
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    Path(job_file + ".pid").write_text(str(os.getpid()))
    result = {"jobs": []}

    def save():
        Path(job["result"]).write_text(json.dumps(result), encoding="utf-8")

    if job.get("info"):                                         # the card's figures only: no context, nothing launched
        cu = cudrv.Cuda(context=False)
        result["card"] = {"name": cu.name, "sm": cu.sm, "sms": cu.sm_count, "cuda_driver": cu.cuda_driver, "l2_mib": cu.l2_bytes >> 20,
                          "threads_per_sm": cu.threads_per_sm, "regs_per_sm": cu.regs_per_sm, "shared_per_sm": cu.shared_per_sm}
        return save()
    cu = cudrv.Cuda()
    pack = Pack(job["pack"])
    for sub in job["jobs"]:                                     # one family and shape each, one after the other
        out = {"variants": {}, "order": []}
        result["jobs"].append(out)
        one(cu, pack, sub, out, save)
    save()


def one(cu, pack, job, out, save):
    """One batch: the variants of a family at a shape. Fills `out`; `save()` writes where the process is."""
    functions_loaded = []
    family = pack.family(job["family"])
    shape = next(s for s in family["shapes"] if s["shape"] == job["shape"])
    names = job["variants"]
    variants = {v["name"]: v for v in family["variants"] if v["name"] in names}
    # buffers: name -> list of device addresses (several copies for the weights of several blocks)
    buffers, sizes, outputs = {}, {}, []
    for name, (kind, nbytes, copies) in shape["buffers"].items():
        sizes[name] = nbytes
        if kind == "out":
            buffers[name] = [cu.alloc(nbytes, fill=0)]
            outputs.append(name)
        else:
            data = operand(kind, nbytes, f"{job['family']}/{name}")
            buffers[name] = [cu.upload(data) for _ in range(copies)]
            del data
    cu.synchronize()
    per_frame = shape["per_frame"]

    loaded = {}
    for name in names:
        v = variants[name]
        out["variants"][name] = row = {"state": "loading"}
        save()                                                   # if the driver takes the process down, the file says where
        try:
            functions = []
            for l in v["launches"]:
                f = cu.kernel(for_card(pack.text(l["ptx"]), l["entry"], cu.sm), l["entry"])
                functions.append(f)
                functions_loaded.append(f)
            row["regs"] = [f.regs for f in functions]
            row["resident"] = [cu.resident(f, l["threads"]) for f, l in zip(functions, v["launches"])]
            row["blocks"] = [l["grid"][job["shape"]][0] * l["grid"][job["shape"]][1] * l["grid"][job["shape"]][2] for l in v["launches"]]
        except cudrv.CudaError as e:
            row["state"] = "refused"
            row["why"] = "the driver does not load it: " + str(e).replace("\n", " ")[:300]
            continue
        # one launch = (function, grid, threads, [params per weight copy])
        steps = []
        for f, l in zip(functions, v["launches"]):
            per_copy = []
            for c in range(per_frame):
                # an argument: a buffer's name (its address, the copy this launch of the frame uses), a number (32 bits),
                # or null (a pointer the kernel does not use)
                args = [buffers[a][c % len(buffers[a])] if isinstance(a, str) else u64(0) if a is None else u32(a)
                        for a in l["args"][job["shape"]]]
                per_copy.append(cu.params(args))
            steps.append((f, tuple(l["grid"][job["shape"]]), l["threads"], per_copy))
        loaded[name] = steps
        row["state"] = "loaded"
    save()

    def run(name, frames=1, stream=None):
        steps = loaded[name]
        for _ in range(frames):
            for c in range(per_frame):
                for f, grid, threads, per_copy in steps:
                    cu.launch(f, grid, threads, per_copy[c][1], stream=stream)

    def result_hash(name):
        for b in outputs:
            cu.fill(buffers[b][0], sizes[b], 0)
        steps = loaded[name]
        for f, grid, threads, per_copy in steps:                # once, with the first copy of the weights
            cu.launch(f, grid, threads, per_copy[0][1])
        cu.synchronize()
        h = hashlib.sha256()
        for b in shape["check"]:
            h.update(cu.download(buffers[b][0], sizes[b]))
        return h.hexdigest()

    default = job["default"]
    reference = None
    for name in [default] + [n for n in names if n != default]:
        if name not in loaded:
            continue
        row = out["variants"][name]
        row["state"] = "checking"
        save()
        try:
            digest = result_hash(name)
        except cudrv.CudaError as e:
            row["state"], row["why"] = "refused", "it fails when launched: " + str(e)[:200]
            del loaded[name]
            save()
            if name == default:
                raise
            continue
        if name == default:
            reference = digest
            out["reference"] = digest
            # a default that writes nothing would make every check pass: its output must not be all zero
            cu.synchronize()
            if not any(cu.download(buffers[shape["check"][0]][0], min(sizes[shape["check"][0]], 1 << 20))):
                raise RuntimeError("the default kernel wrote only zeros: the check would mean nothing")
        row["identical"] = digest == reference
        if not row["identical"]:
            row["state"], row["why"] = "refused", "its output differs from the default kernel's"
            del loaded[name]
        else:
            row["state"] = "timing"
    save()
    order = [default] + [n for n in names if n in loaded and n != default]
    out["order"] = order
    for name in order:                                           # warm: first launches, clocks
        run(name, 2)
    cu.synchronize()
    once = statistics.median(cu.timed(lambda: run(default)) for _ in range(5))
    frames = max(1, min(64, round(2.0 / max(once, 1e-3))))      # a sample is about 2 ms of work on the card
    # As the engine runs its frame: each variant's launches captured into a graph (a chain), started with one call,
    # behind a graph that is still running (one frame of the default), so that the host's own pace is not timed.
    graphs = {}
    try:
        before = cu.capture(lambda stream: run(default, 1, stream))
        for name in order:
            graphs[name] = cu.capture(lambda stream: run(name, frames, stream))
        sample = lambda name: cu.timed_graph(before, graphs[name]) / frames
        out["method"] = "graph"
    except cudrv.CudaError as e:                                # a driver without stream capture: launch by launch
        sample = lambda name: cu.timed(lambda: run(name, frames)) / frames
        out["method"] = "launches (no graph: " + str(e)[:80] + ")"
    warm = time.monotonic() + min(4.0, 0.2 * job["seconds"])   # an idle card starts at a low clock: load it before any timing
    while time.monotonic() < warm:
        for name in order:
            sample(name)
    times = {name: [] for name in order}
    end = time.monotonic() + job["seconds"]
    cycle = 0
    while (time.monotonic() < end and cycle < job.get("cycles", 400)) or cycle < 6:
        for name in (order if cycle % 2 == 0 else order[::-1]):
            times[name].append(sample(name))
        cycle += 1
    cu.synchronize()
    for handle in list(graphs.values()) + ([before] if graphs else []):
        cu.graph_free(handle)
    for name in order:
        out["variants"][name]["state"] = "timed"
        out["variants"][name]["ms"] = [round(t, 6) for t in times[name]]
    out["frames_per_sample"], out["cycles"] = frames, cycle
    save()
    cu.synchronize()
    cu.free_all()
    for f in functions_loaded:
        cu.unload(f)


# ---- the search (parent) -------------------------------------------------------------------------------------------
class Search:
    def __init__(self, a):
        self.a = a
        self.pack_path = find_pack(a.pack)
        self.pack = Pack(self.pack_path)
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cache_file = self.out / "results.jsonl"
        self.cache = {}
        if self.cache_file.is_file():
            for line in self.cache_file.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row
        self.batches_run = 0
        self.thermal = []
        self.card = None

    def say(self, text):
        print(text, flush=True)

    def stopped(self):
        return (self.out / "STOP").exists() or (self.a.limit and self.batches_run >= self.a.limit)

    def run_child(self, job, seconds):
        """One process on the card. Returns its result dict, or None with a reason."""
        job_file = self.out / "_job.json"
        result = self.out / "_result.json"
        job["result"] = str(result)
        job["pack"] = str(self.pack_path)
        for f in (result, Path(str(job_file) + ".pid")):
            if f.exists():
                f.unlink()
        job_file.write_text(json.dumps(job), encoding="utf-8")
        wrap = [] if job.get("info") else shlex.split(self.a.wrap)   # reading the card's name needs no hold of the card
        cmd = wrap + [sys.executable, str(Path(__file__).resolve()), "--child", str(job_file)]
        said_file = self.out / "_said.txt"                     # a file, not a pipe that nobody reads while the batch runs
        with said_file.open("w", encoding="utf-8", errors="replace") as said_to:
            process = subprocess.Popen(cmd, stdout=said_to, stderr=subprocess.STDOUT)
        limit = time.monotonic() + seconds + self.a.patience
        killed = False
        while process.poll() is None:
            time.sleep(0.2)
            pid_file = Path(str(job_file) + ".pid")
            if not pid_file.exists():
                limit = time.monotonic() + seconds + self.a.patience      # still waiting for the card (a lock): the clock starts when it has it
            elif time.monotonic() > limit and not killed:
                # the watchdog: a kernel that does not end. Stop the batch's own process by its id; a wrapper that
                # holds a lock for it then ends by itself and releases it.
                try:
                    os.kill(int(pid_file.read_text()), signal.SIGTERM)
                except (OSError, ValueError):
                    pass
                killed = True
                limit = time.monotonic() + 30
            elif time.monotonic() > limit and killed:
                process.kill()
        text = said_file.read_text(encoding="utf-8", errors="replace") if said_file.exists() else ""
        if said_file.exists():
            said_file.unlink()
        data = json.loads(result.read_text(encoding="utf-8")) if result.exists() else None
        for f in (job_file, result, Path(str(job_file) + ".pid")):
            if f.exists():
                f.unlink()
        return data, process.returncode, killed, text.strip()[-400:]

    def info(self):
        data, code, _, text = self.run_child({"info": True}, 20)
        if not data or "card" not in data:
            sys.exit("no CUDA card answered: " + text)
        self.card = data["card"]
        smi = cudrv.smi("name,driver_version")
        self.card["driver"] = smi[1] if smi else "unknown"
        return self.card

    def key(self, family, shape, stage, names):
        text = json.dumps([self.card["name"], self.card["driver"], self.pack.id, family, shape, stage, names, self.a.seconds, "graph"])
        return hashlib.sha256(text.encode()).hexdigest()[:24]

    def batch(self, family, shape, stage, names, default, seconds):
        """Runs (or reads from the cache) one batch. Returns the row: {"variants": {name: {...}}, ...} or None when stopped."""
        key = self.key(family, shape, stage, names)
        if key in self.cache:
            return self.cache[key]["result"]
        todo = list(names)
        gone = {}
        for attempt in range(8):
            if self.stopped():
                return None
            if self.batches_run and self.a.pause:
                time.sleep(self.a.pause)                         # leave the card to others between two holds
            before = cudrv.cool(wait=self.a.cool_wait, say=self.say)
            throttle = cudrv.throttle_count()
            data, code, killed, text = self.run_child({"jobs": [{"family": family, "shape": shape, "variants": todo, "default": default,
                                                                  "seconds": seconds}]}, seconds + 4 * len(todo))
            data = (data or {}).get("jobs", [None])[0] if data and data.get("jobs") else None
            self.batches_run += 1
            after, throttle_after = cudrv.temperature(), cudrv.throttle_count()
            self.thermal.append((family, shape, stage, before, after, None if throttle is None or throttle_after is None else throttle_after - throttle))
            done = data and all(v["state"] in ("timed", "refused") for v in data["variants"].values()) and data.get("cycles")
            if not done:
                # the process ended early: the variant it was at is refused, the rest runs again
                at = next((n for n, v in (data or {}).get("variants", {}).items() if v["state"] in ("loading", "checking")), None)
                if at is None or at == default:
                    return {"failed": f"the batch did not finish (exit {code}{', stopped by the watchdog' if killed else ''}): {text}", "variants": {}}
                gone[at] = {"state": "refused", "why": "the process " + ("did not end and was stopped by the watchdog" if killed else f"ended (exit {code})")
                            + " while it was " + data["variants"][at]["state"]}
                todo = [n for n in todo if n != at]
                continue
            ms = data["variants"][default]["ms"]
            third = max(1, len(ms) // 3)
            drift = abs(statistics.median(ms[-third:]) / statistics.median(ms[:third]) - 1)
            data["drift"] = round(drift, 4)
            throttled = throttle is not None and throttle_after is not None and throttle_after > throttle
            # once more after a thermal slowdown, twice after a drift; then the batch is kept and says so
            if (drift >= self.a.drift and attempt < 2) or (throttled and drift >= 0.03 and attempt < 1):
                self.say(f"    thrown away ({f'the default drifted by {100 * drift:.0f} %'}{', thermal slowdown' if throttled else ''}), again")
                continue
            data["throttled"] = throttled
            data["variants"].update(gone)
            data["temperature"] = [before, after]
            return self.store(key, family, shape, stage, data)
        return {"failed": "too many variants ended the process", "variants": gone}

    def store(self, key, family, shape, stage, data):
        row = {"key": key, "family": family, "shape": shape, "stage": stage, "result": data}
        with self.cache_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        self.cache[key] = row
        return data

    def finalists(self, first):
        return sorted((n for n, r in first.items() if r.get("wins")), key=lambda n: -min(first[n]["even"], first[n]["odd"]))[:self.a.finalists]

    def prefill(self, families, stage):
        """A pass of several families in one process each time (--hold): fewer, fuller holds of a shared card. "screen":
        every candidate of a family; "refine": the finalists of the families whose first pass is in the cache.
        What finishes clean goes into the cache; anything else is run again alone by tune()."""
        jobs = []
        for family in families:
            fam = self.pack.family(family)
            default = fam["default"]
            for shape in fam["shapes"]:
                names, _ = self.candidates(fam, shape)
                parts = [[default] + names[1:][i:i + self.a.batch] for i in range(0, max(1, len(names) - 1), self.a.batch)]
                if stage == "screen":
                    jobs += [(family, shape["shape"], part, default, self.a.seconds) for part in parts
                             if self.key(family, shape["shape"], "screen", part) not in self.cache]
                    continue
                keys = [self.key(family, shape["shape"], "screen", part) for part in parts]
                if not all(k in self.cache for k in keys):
                    continue
                first = {}
                for k in keys:
                    first.update({n: r for n, r in self.judge(self.cache[k]["result"], default).items() if n != default})
                part = [default] + self.finalists(first)
                if len(part) > 1 and self.key(family, shape["shape"], "refine", part) not in self.cache:
                    jobs.append((family, shape["shape"], part, default, 2 * self.a.seconds))
        groups, current, used = [], [], 0.0
        for job in jobs:                                         # as many as fit a hold; about 4 s to load and check a family
            cost = job[4] + 4
            if current and used + cost > self.a.hold:
                groups.append(current)
                current, used = [], 0.0
            current.append(job)
            used += cost
        if current:
            groups.append(current)
        for group in groups:
            if len(group) < 2:
                continue                                         # alone: tune() runs it, with its own retries
            if self.stopped():
                return
            if self.batches_run and self.a.pause:
                time.sleep(self.a.pause)
            before = cudrv.cool(wait=self.a.cool_wait, say=self.say)
            throttle = cudrv.throttle_count()
            self.say(f"one process ({stage}) for " + ", ".join(f"{f} {s}" for f, s, _, _, _ in group))
            # the watchdog's patience grows with the texts the driver has to compile (seconds each, the first time on a machine)
            data, code, killed, text = self.run_child({"jobs": [{"family": f, "shape": s, "variants": n, "default": d, "seconds": sec}
                                                                 for f, s, n, d, sec in group]},
                                                      sum(sec + 4 * len(n) for _, _, n, _, sec in group))
            if killed or code:
                self.say(f"    the process ended early (exit {code}{', stopped by the watchdog' if killed else ''}): {text[-200:]}")
            self.batches_run += 1
            after, throttle_after = cudrv.temperature(), cudrv.throttle_count()
            throttled = throttle is not None and throttle_after is not None and throttle_after > throttle
            for (f, s, n, d, sec), r in zip(group, (data or {}).get("jobs", [])):
                self.thermal.append((f, s, stage, before, after, None if throttle is None or throttle_after is None else throttle_after - throttle))
                if not (r.get("cycles") and all(v["state"] in ("timed", "refused") for v in r["variants"].values())):
                    continue
                ms = r["variants"][d]["ms"]
                third = max(1, len(ms) // 3)
                r["drift"] = round(abs(statistics.median(ms[-third:]) / statistics.median(ms[:third]) - 1), 4)
                if r["drift"] >= self.a.drift or (throttled and r["drift"] >= 0.03):
                    self.say(f"    {f}: thrown away (the default drifted by {100 * r['drift']:.0f} %), it runs again alone")
                    continue
                r["throttled"], r["temperature"] = throttled, [before, after]
                self.store(self.key(f, s, stage, n), f, s, stage, r)

    def candidates(self, fam, shape):
        """The variants to run at a shape on this card, the default first, and why the others are left out."""
        sm, default = self.card["sm"], fam["default"]
        arch = arch_of(sm, fam["target"])
        names, seen, skipped = [], {}, {}
        for v in fam["variants"]:
            if v["name"] != default and arch in v.get("same_as", {}):
                skipped[v["name"]] = f"same machine code as {v['same_as'][arch]} ({arch}, ptxas)"
                continue
            if arch in v.get("ptxas_failed", []):
                skipped[v["name"]] = f"ptxas refuses it for {arch}"
                continue
            text = tuple((hashlib.sha256(for_card(self.pack.text(l["ptx"]), l["entry"], sm).encode()).hexdigest(),
                          json.dumps(l["grid"][shape["shape"]]), json.dumps(l["args"][shape["shape"]])) for l in v["launches"])
            if text in seen and v["name"] != default:
                skipped[v["name"]] = f"same text as {seen[text]} on this card"
                continue
            seen.setdefault(text, v["name"])
            names.append(v["name"])
        return [default] + [n for n in names if n != default], skipped

    @staticmethod
    def judge(data, default):
        """Per variant: median, and the saving against the default in even and in odd cycles (the two run orders)."""
        base = data["variants"][default]["ms"]
        rows = {}
        for name, v in data["variants"].items():
            if v["state"] != "timed":
                rows[name] = {"state": v["state"], "why": v.get("why", "")}
                continue
            # per cycle the candidate's time over the default's (a clock that moves during the batch cancels, as the
            # vendored tuner normalises by its untuned kernels), in milliseconds at the default's median
            mid = statistics.median(base)
            diffs = [(1 - t / b) * mid for b, t in zip(base, v["ms"])]
            even, odd = statistics.median(diffs[0::2]), statistics.median(diffs[1::2])
            med = statistics.median(v["ms"])
            need = max(0.0005, 0.01 * mid)
            rows[name] = {"state": "timed", "ms": med, "base_ms": mid, "saving": statistics.median(diffs), "even": even, "odd": odd,
                          "wins": name != default and min(even, odd) > need, "regs": v.get("regs"), "resident": v.get("resident"),
                          "blocks": v.get("blocks")}
        return rows

    def tune(self, family):
        fam = self.pack.family(family)
        default = fam["default"]
        report = []
        for shape in fam["shapes"]:
            names, skipped = self.candidates(fam, shape)
            self.say(f"{family} {shape['shape']}: {len(names) - 1} candidates ({len(skipped)} duplicates left out)")
            first = {}
            size = self.a.batch
            groups = [names[1:][i:i + size] for i in range(0, len(names) - 1, size)] or [[]]
            for g in groups:
                data = self.batch(family, shape["shape"], "screen", [default] + g, default, self.a.seconds)
                if data is None:
                    return None
                if data.get("failed"):
                    self.say("    " + data["failed"])
                    for n in g:
                        first[n] = {"state": "refused", "why": data["failed"]}
                    continue
                rows = self.judge(data, default)
                first.update({n: r for n, r in rows.items() if n != default or default not in first})
            winners = self.finalists(first)
            chosen, final = default, None
            if winners:
                data = self.batch(family, shape["shape"], "refine", [default] + winners, default, 2 * self.a.seconds)
                if data is None:
                    return None
                if not data.get("failed"):
                    final = self.judge(data, default)
                    best = [n for n in winners if final.get(n, {}).get("wins")]
                    if best:
                        chosen = max(best, key=lambda n: min(final[n]["even"], final[n]["odd"]))
            variant = next(v for v in fam["variants"] if v["name"] == chosen)
            base = final[default] if final else first.get(default, {})
            entry = {"family": family, "shape": shape["shape"], "per_frame": shape["per_frame"], "default": default, "chosen": chosen,
                     "default_ms": base.get("ms"), "chosen_ms": (final or first).get(chosen, {}).get("ms"),
                     "saving_ms": 0.0 if chosen == default else final[chosen]["saving"],
                     "saving_even_odd": None if chosen == default else [final[chosen]["even"], final[chosen]["odd"]],
                     "options": variant["options"],
                     "launches": [{"entry": l["entry"], "ptx": l["ptx"], "grid": l["grid"][shape["shape"]], "threads": l["threads"]} for l in variant["launches"]],
                     "screen": first, "refine": final, "skipped": skipped}
            report.append(entry)
            if chosen == default:
                self.say(f"    the default stays ({base.get('ms', 0):.4f} ms a frame)")
            else:
                self.say(f"    {chosen}: {final[default]['ms']:.4f} -> {final[chosen]['ms']:.4f} ms a frame, paired saving {final[chosen]['saving']:.4f} ms")
        return report

    def families(self):
        sm = self.card["sm"]
        return [f["name"] for f in self.pack.index["families"] if sm >= f["min_sm"] and re.search(self.a.families, f["name"])]

    def write(self, entries, complete):
        card = self.card
        plan = {"card": card["name"], "sms": card["sms"], "compute_capability": f"{card['sm'] // 10}.{card['sm'] % 10}",
                "driver": card["driver"], "cuda_driver": card["cuda_driver"], "date": time.strftime("%Y-%m-%d"),
                "pack": self.pack.id, "seconds_per_batch": self.a.seconds, "complete": complete,
                "choices": [{k: e[k] for k in ("family", "shape", "per_frame", "default", "chosen", "default_ms", "chosen_ms", "saving_ms",
                                               "saving_even_odd", "options", "launches")} for e in entries]}
        (self.out / "ptx_plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
        lines = [f"# kernel choices found by tune_ptx.py on {plan['date']}, pack {self.pack.id}", f"card = {card['name']}",
                 f"sms = {card['sms']}", f"driver = {card['driver']}", f"date = {plan['date']}"]
        # A chosen variant's text goes into variants/ under the name the plan uses: what the engine's build embeds
        # beside the default kernels (tools/ptx/build.py --embed-extra). Its tile, and so its grid, is in its entry point.
        variants = self.out / "variants"
        for e in entries:
            if e["chosen"] != e["default"]:
                name = f"{e['family']}-{e['chosen']}"
                variants.mkdir(exist_ok=True)
                (variants / f"{name}.ptx").write_text(self.pack.text(e["launches"][0]["ptx"]), encoding="utf-8", newline="\n")
                lines.append(f"# {e['family']} {e['shape']}: {e['default']} {e['default_ms']:.4f} ms -> {e['chosen']} {e['chosen_ms']:.4f} ms a frame")
                lines.append(f"ptx.{e['family']}.{e['shape']}={name}")
        (self.out / "ptx.plan").write_text("\n".join(lines) + "\n", encoding="utf-8")
        text = [f"tune_ptx.py, {time.strftime('%Y-%m-%d %H:%M')}, pack {self.pack.id}, {self.a.seconds} s a batch" + ("" if complete else "  ** NOT COMPLETE: stopped; run the same command again **"),
                f"card: {card['name']} | compute capability {card['sm'] // 10}.{card['sm'] % 10} | {card['sms']} SMs | L2 {card['l2_mib']} MiB | driver {card['driver']} | CUDA driver {card['cuda_driver']}",
                "nvidia-smi: " + cudrv.card_line(), "",
                "Chosen per family and shape (milliseconds for the family's launches of one frame; saving = median of the paired differences):"]
        total = 0.0
        for e in entries:
            if e["chosen"] == e["default"]:
                text.append(f"  {e['family']:24s} {e['shape']:16s} default stays    {e['default_ms'] or 0:8.4f} ms")
            else:
                total += e["saving_ms"]
                g = " + ".join("x".join(str(x) for x in l["grid"]) + f" blocks of {l['threads']}" for l in e["launches"])
                text.append(f"  {e['family']:24s} {e['shape']:16s} {e['chosen']:18s} {e['default_ms']:8.4f} -> {e['chosen_ms']:8.4f} ms  saving {e['saving_ms']:.4f} "
                            f"(even cycles {e['saving_even_odd'][0]:.4f}, odd {e['saving_even_odd'][1]:.4f})  grid {g}")
        text.append(f"  sum of the savings: {total:.4f} ms a frame (kernels timed alone; the frame decides)")
        for e in entries:
            text += ["", f"{e['family']} {e['shape']} (default {e['default']}):"]
            for stage in ("screen", "refine"):
                rows = e[stage]
                if not rows:
                    continue
                text.append(f"  {stage}:")
                # by saving: a time compares only with the default's of the same batch, the saving is that comparison
                for name, r in sorted(rows.items(), key=lambda kv: (kv[1].get("ms") is None, -(kv[1].get("saving") or 0))):
                    if r["state"] == "timed":
                        text.append(f"    {name:26s} saving {r['saving']:+.4f} ms (even {r['even']:+.4f}, odd {r['odd']:+.4f})  {r['ms']:8.4f} ms against {r['base_ms']:.4f}"
                                    f"  blocks {r['blocks']} resident/SM {r['resident']} regs {r['regs']}{'  WINS' if r.get('wins') else ''}")
                    else:
                        text.append(f"    {name:26s} REFUSED: {r['why']}")
            for name, why in e["skipped"].items():
                text.append(f"    {name:26s} not run: {why}")
        text += ["", "Card temperature per batch (before, after, thermal-slowdown counter):"]
        text += [f"  {f} {s} {st}: {b} -> {a2} C, {'n/a' if d is None else str(d) + ' us'}" for f, s, st, b, a2, d in self.thermal]
        body = "\n".join(text) + "\n"
        body = cudrv.scrub(body, [HERE, self.out.resolve(), Path.home(), tempfile.gettempdir(), self.pack_path.resolve().parent])
        (self.out / "ptx_tune_result.txt").write_text(body, encoding="utf-8")

    def search(self):
        card = self.info()
        self.say(f"{card['name']}, compute capability {card['sm'] // 10}.{card['sm'] % 10}, {card['sms']} SMs, driver {card['driver']}; pack {self.pack.id}")
        entries, complete = [], True
        if self.a.hold:
            self.prefill(self.families(), "screen")
            self.prefill(self.families(), "refine")
        for family in self.families():
            got = self.tune(family)
            if got is None:
                complete = False
                self.say("stopped (STOP file or --limit): run the same command again to go on")
                break
            entries += got
        self.write(entries, complete)
        self.say(f"written: {self.out.name}/ptx_tune_result.txt, ptx_plan.json, ptx.plan")
        return 0

    def replay(self):
        plan = json.loads((self.out / "ptx_plan.json").read_text(encoding="utf-8"))
        card = self.info()
        if (plan["card"], plan["driver"], plan["pack"]) != (card["name"], card["driver"], self.pack.id):
            self.say(f"the plan is for {plan['card']}, driver {plan['driver']}, pack {plan['pack']}; here: {card['name']}, {card['driver']}, {self.pack.id}")
            return 1
        bad, lines, total = 0, [], 0.0
        for c in plan["choices"]:
            if c["chosen"] == c["default"] or not re.search(self.a.families, c["family"]):
                continue
            data = self.batch(c["family"], c["shape"], f"replay-{time.strftime('%Y%m%d-%H%M%S')}", [c["default"], c["chosen"]], c["default"], self.a.seconds)
            if data is None:
                self.say("stopped"); return 1
            rows = self.judge(data, c["default"]) if not data.get("failed") else {}
            r = rows.get(c["chosen"], {"state": "refused", "why": data.get("failed", "no result")})
            if r["state"] != "timed":
                bad += 1
                lines.append(f"  {c['family']:24s} {c['shape']:16s} {c['chosen']:18s} NOT IDENTICAL OR FAILED: {r['why']}")
                continue
            total += r["saving"]
            lines.append(f"  {c['family']:24s} {c['shape']:16s} {c['chosen']:18s} identical; {rows[c['default']]['ms']:.4f} -> {r['ms']:.4f} ms, saving {r['saving']:+.4f} "
                         f"(even {r['even']:+.4f}, odd {r['odd']:+.4f}); the search said {c['saving_ms']:+.4f}{'' if r['wins'] else '  ** no longer a win by the rule **'}")
        text = "\n".join([f"replay of the plan of {plan['date']} on {card['name']}, {time.strftime('%Y-%m-%d %H:%M')}"] + (lines or ["  the plan keeps every default: nothing to replay"])
                         + [f"  sum of the savings: {total:.4f} ms a frame"]) + "\n"
        (self.out / "ptx_replay.txt").write_text(text, encoding="utf-8")
        self.say(text)
        return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", default="")
    ap.add_argument("--out", default=str(HERE / "ptx_tune"))
    ap.add_argument("--families", default="")
    ap.add_argument("--seconds", type=float, default=25)
    ap.add_argument("--batch", type=int, default=40, help="candidates per batch")
    ap.add_argument("--hold", type=float, default=0, help="seconds of timing that one process may hold: with it, several families share a process (a shared card)")
    ap.add_argument("--finalists", type=int, default=4)
    ap.add_argument("--patience", type=float, default=90, help="seconds a batch may take beyond its time on the card before the watchdog stops it")
    ap.add_argument("--wrap", default="")
    ap.add_argument("--cool-wait", type=float, default=60, help="seconds to wait at most for a hot card before a batch")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=0, help="seconds between two batches (a shared card)")
    ap.add_argument("--drift", type=float, default=0.08, help="a batch whose default drifted by this fraction or more is run again")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        try:
            return child(a.child)
        except Exception as e:                                   # one line, no traceback: tracebacks carry folder names
            print(f"error {type(e).__name__}: {e}", flush=True)
            sys.exit(1)
    s = Search(a)
    sys.exit(s.replay() if a.replay else s.search())


if __name__ == "__main__":
    main()
