"""Quality gate: is a candidate engine DLL as good as the base? (round 3; QUANTIZATION Q5, NATIVE N11, INTEGRATION I13)

    python tools/quality/gate.py <candidate.dll> [--base native/out/compact_nr.dll] [--weights native/out/model_dwconv.fp16]
                                 [--env A=1,B=2] [--quick] [--intensity F] [--json out.json]

**It takes tools/gpu.lock itself**, once per run: the GPU steps of its engine processes (candidate FP8, FP16 check,
repeat) run back to back under one hold (15 to 55 s), and the metrics are computed after the lock is released. Do NOT
run it under `sh tools/gpu.sh`: the lock is not re-entrant and the gate would wait on its own caller until the lock
is stolen after 15 minutes.

What it runs (each DLL configuration in its own process: the engine reads its switches when the DLL is loaded;
NR_ALLOW_NEWER_SM=1 is set, every inherited NR_* variable is dropped, --env adds the candidate's switches):

  sets        seq-004102, seq-003135  in-game captures (native/out/seq), 1920x1080, WITH HISTORY: frame 0 is a still
                                      (reset), every later frame warps the previous output with the title's vectors
                                      (as tools/replay/replay.py does). --quick: the first 24 frames of each
              six                     the six real frames of the earlier rounds (pair_000000001950/pair_<n>/curr.jpg,
                                      Lanczos to 1920x1080, one fresh engine per frame: seed 1, no history; exactly
                                      tools/run_frame.py, so the numbers compare with the ledger)
              synth (full only)       the ten synthetic or altered images of round two (native/out/quality_sets/ood), one engine
              six-720, six-1440,      the six frames at 1280x720, 2560x1440 and 1366x768 (full only), one engine
              six-1366
  candidate   FP8 path (default) with --env, against the references below
  FP16 check  the candidate with NR_FP16=1: must be bit-identical to the base's FP16 output (a track must not change
              the FP16 path). Skipped with --intensity F != 1 (then the FP16 output changes by design)
  repeat      (full mode, or --repeat) the candidate's FP8 path a second time: are two runs bit-identical?

References, computed once per (base DLL, weights, .qcal, .gcal, protocol) and cached under native/out/quality_cache/<key>/
(about 0.75 GB per key, plus 0.25 GB of resized inputs; a key unused for half an hour is removed when the cache passes
2 GB): the base's FP16 output (it matches the PyTorch reference to MSE 5e-7 on the sequences; stored as its
difference to the input) and the base's own FP8 output (difference to FP16), with their metrics. The first run with a
new base takes one to two extra minutes of GPU time.

Per set it reports: MSE of the candidate's FP8 output against FP16 (mean, worst frame, drift = mean of the last 10
frames over the first 10), the same for the base, mean signed difference (codes; negative = darker), lift per bin of
input luma (0-32, 32-64, 64-128, 128-255; mean out - in in codes), fine-grain ratio (2x2 mixed difference of luma,
output over input, as replay.py), frame-to-frame flicker of the output and of its error against FP16 (mean
|e(t) - e(t-1)|), the worst 64x64 tile (mean MSE over the set's frames), the 64x64 tile and the row or column whose
MSE rose most over the base's at the same place (blocks, seams), and the distance to the base's FP8 output (MSE, max,
identical frames). Then a verdict line, exit code 0 PASS, 1 WORSE, 2 FAIL (3: the gate itself failed).
The rule is printed with the verdict and is in docs/quality-gate.md. Details: --json (default
native/out/quality_cache/runs/<time>-<dll>.json) and crops of the worst place of each set beside it (input, FP16,
base FP8, candidate).

--intensity F sets NR_INTENSITY (= 4) and NrFrame.intensity = F on every frame of the candidate (docs/reports/round3/rules.md).
The base has no such field, so for F != 1 the reference is the candidate's own FP16 path at F, the numbers are shown
against the base at 1.0 scaled (MSE x F^2, signed x F) but not judged (verdict PASS or FAIL only), and a semantic
check runs on the six frames: FP16 at F must equal clamp(in + F * (base FP16 at 1.0 - in)) within rounding.

Needs NumPy and Pillow (the project's .venv). Windows, CUDA driver, the engine's ctypes bindings (native/smoke.py).
"""
import argparse
import ctypes as C
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "native"))
sys.path.insert(0, str(ROOT / "tools" / "replay"))
import seqio  # noqa: E402

CACHE = ROOT / "native" / "out" / "quality_cache"
sys.path.insert(0, str(ROOT / "tools"))
import gpu_lock  # noqa: E402
PROTOCOL = 2                       # bump when a set, the run protocol or the storage changes: the cache key includes it
INPUTS = 1                         # bump when a resized input changes (native/out/quality_cache/inputs-p<INPUTS>)
WORKER = 3                         # bump when the parent-worker exchange changes (a gate started before refuses)
CACHE_LIMIT = 2 * 1024 ** 3
NR_RESET, NR_MOTION, NR_INTENSITY = 1, 2, 4
QUICK_FRAMES = 24
TILE = 64
LUMA_EDGES = (32, 64, 128)
BIN_NAMES = ("0-32", "32-64", "64-128", "128-255")
SIX = ("000000001950", "000000024900", "000000047250", "000000070650", "000000093600", "000000116850")
SYNTH = ("ood_dark", "ood_gamma04", "ood_negative", "ood_noise", "ood_scene", "ood_swapped",
         "unseen_bars", "unseen_blocks", "unseen_contrast", "unseen_poster")

# ---- the verdict rule (docs/quality-gate.md explains where each number comes from) -------------------------------------

# FAIL = broken: beyond the worst frame of any state accepted so far (base, NR_QCAL=0, the DLL of before round 2:
# frame MSE up to 7.4e-4, 64x64 tile up to 1.8e-2, frame signed down to -3.6 codes, a pixel off by 55, drift up to
# 1.8) by 2.7, 2.8, 1.4, 2.3 times; the network with its global blocks left out reads 4.0e-3 to 8.3e-3 per frame.
FAIL_RULES = {
    "frame_mse": 2e-3,         # any frame, MSE against FP16
    "tile_mse": 5e-2,          # any 64x64 tile of any frame (a broken tile or block)
    "frame_signed": 5.0,       # any frame, |mean signed difference| against FP16, codes (colour or level shift)
    "pixel": 128,              # any pixel channel off by more than this many codes (NaN, garbage); seen so far: 55
    "drift": 2.0,              # sequences: last 10 frames over first 10, and more than base + 0.5
}
# WORSE = measurably worse than the base on the same frames (paired: same inputs, same noise seeds). Tolerances set
# from two measured spreads (docs/reports/round3/gate.md section 4): switches of the base that compute the same network
# another way (mean MSE moves up to 2.2 %, worst frame 7.5 %, local gains up to 4.5e-5 / 2.6e-5) and a change of the
# noise draw alone (sequences: mean 1.1 %, worst frame 7.7 %, worst tile 7 %, local 5e-5 / 3e-5; single-frame sets of
# 6 to 10 frames: mean up to 10.8 %, worst frame 13 %, worst tile 23 %, bins 0.42 code, local 2.3e-4 / 9.4e-5).
# Single-frame sets are noisier (few frames), so their tolerances are wider.
WORSE_RULES = {
    "seq": {
        "mse_mean": 0.03,      # mean MSE against FP16 above base x (1 + this) (plus 2e-6)
        "mse_worst": 0.15,     # worst frame above base x (1 + this) (plus 2e-6)
        "signed": 0.15,        # |mean signed| above base's + this, codes
        "bin": 0.30,           # a luma bin holding >= bin_share of the pixels: |lift - FP16 lift| above base's + this
        "bin_share": 0.01,
        "grain": 0.010,        # fine-grain ratio, relative to FP16's: |cand / FP16 - 1| above |base / FP16 - 1| + this
        "err_flick": 0.05,     # error flicker above base x (1 + this)
        "tile": 0.25,          # worst tile (mean over frames) above base's worst tile x (1 + this)
        "drift": 0.15,         # drift above base's + this
        "tile_gain": 5e-4,     # a 64x64 tile's mean MSE above the base's at the same place by more than this
        "line_gain": 1e-4,     # a row's or column's mean MSE above the base's at the same place by more than this
    },
    "single": {
        "mse_mean": 0.06, "mse_worst": 0.20, "signed": 0.15, "bin": 0.60, "bin_share": 0.10, "grain": 0.020,
        "tile": 0.50, "tile_gain": 1e-3, "line_gain": 2.5e-4,
    },
}
MSE_FLOOR = 2e-6


def rule_text():
    f, w, v = FAIL_RULES, WORSE_RULES["seq"], WORSE_RULES["single"]
    return (f"FAIL if the candidate does not run, changes alpha, changes the FP16 path, or on any set: a frame with MSE "
            f"> {f['frame_mse']:.1e} or |signed| > {f['frame_signed']} codes, a pixel off by > {f['pixel']} codes, "
            f"a 64x64 tile with MSE > {f['tile_mse']:.1e}, "
            f"drift > {f['drift']} (and > base + 0.5). WORSE if on any set, against the base on the same frames "
            f"(sequences; single-frame sets in brackets): mean MSE > base x {1 + w['mse_mean']:.2f} ({1 + v['mse_mean']:.2f}), "
            f"worst frame > base x {1 + w['mse_worst']:.2f} ({1 + v['mse_worst']:.2f}), |signed| > base + {w['signed']}, "
            f"a luma bin's (>= {w['bin_share']:.0%} ({v['bin_share']:.0%}) of the pixels) |lift - FP16| > base + {w['bin']} ({v['bin']}), |grain ratio / FP16's - 1| > base + "
            f"{w['grain']} ({v['grain']}), error flicker > base x {1 + w['err_flick']:.2f}, worst tile > base x "
            f"{1 + w['tile']:.2f} ({1 + v['tile']:.2f}), drift > base + {w['drift']}, a 64x64 tile's MSE > the base's at "
            f"the same place + {w['tile_gain']:.0e} ({v['tile_gain']:.0e}), a row's or column's MSE > the base's + "
            f"{w['line_gain']:.0e} ({v['line_gain']:.1e}). Else PASS.")


# ---- small helpers --------------------------------------------------------------------------------------------------

def log(text):
    print(text, file=sys.stderr, flush=True)


def sha_file(path, memo={}):
    """SHA-256 of a file, remembered by (path, size, mtime) in the cache folder so big weight files are read once."""
    path = Path(path).resolve()
    stat = path.stat()
    tag = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
    store = CACHE / "hashes.json"
    if not memo:
        try:
            memo.update(json.loads(store.read_text()))
        except (OSError, ValueError):
            pass
    if tag not in memo:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
        memo[tag] = digest.hexdigest()
        CACHE.mkdir(parents=True, exist_ok=True)
        try:
            scratch = store.with_suffix(f".{os.getpid()}.tmp")
            scratch.write_text(json.dumps(memo, indent=0))
            os.replace(scratch, store)
        except OSError:
            pass
    return memo[tag]


def parse_env(text):
    env = {}
    for item in (text or "").split(","):
        item = item.strip()
        if item:
            name, sep, value = item.partition("=")
            if not sep:
                raise SystemExit(f"--env: expected NAME=value, got {item!r}")
            env[name.strip()] = value.strip()
    return env


class GpuLock(gpu_lock.GpuLock):
    """The lock of tools/gpu.sh: the main working tree's, taken in order of arrival (tools/gpu_lock.py)."""

    def __init__(self):
        super().__init__(say=lambda text: log(f"  {text}. If this gate was started under tools/gpu.sh, stop it: "
                                              f"the gate takes the lock itself"))


# ---- sets -----------------------------------------------------------------------------------------------------------

def all_sets(quick):
    sets = []
    for name in ("seq-004102", "seq-003135"):
        folder = ROOT / "native" / "out" / "seq" / name
        seq = seqio.Sequence(folder)
        frames = list(range(len(seq)))
        sets.append(dict(name=name, kind="seq", path=str(folder), width=seq.width, height=seq.height,
                         frames=frames[:QUICK_FRAMES] if quick else frames, all_frames=len(frames)))
    six = [str(ROOT / "pair_000000001950" / f"pair_{n}" / "curr.jpg") for n in SIX]
    sets.append(dict(name="six", kind="single", fresh=True, width=1920, height=1080, images=six))
    if not quick:
        synth = [str(ROOT / "native" / "out" / "quality_sets" / "ood" / n / "curr.png") for n in SYNTH]
        sets.append(dict(name="synth", kind="single", fresh=False, width=1920, height=1080, images=synth))
        sets.append(dict(name="six-720", kind="single", fresh=False, width=1280, height=720, images=six))
        sets.append(dict(name="six-1440", kind="single", fresh=False, width=2560, height=1440, images=six))
        # a width that is not a multiple of 8, and the other padding step of the engine (nr_create pads the width to
        # 128-pixel steps here, 64 for every size above)
        sets.append(dict(name="six-1366", kind="single", fresh=False, width=1366, height=768, images=six))
    for s in sets:
        if s["kind"] == "single":
            s["frames"] = list(range(len(s["images"])))
            s["all_frames"] = len(s["images"])
            s["inputs"] = str(CACHE / f"inputs-p{INPUTS}" / f"{s['name']}.npy")
    return sets


def prepare_inputs(sets):
    """Single images resized as tools/run_frame.py does (Lanczos, RGBA with alpha 255), stored once."""
    from PIL import Image
    for s in sets:
        if s["kind"] != "single" or Path(s["inputs"]).exists():
            continue
        Path(s["inputs"]).parent.mkdir(parents=True, exist_ok=True)
        w, h = s["width"], s["height"]
        stack = np.empty((len(s["images"]), h, w, 4), np.uint8)
        for k, path in enumerate(s["images"]):
            picture = Image.open(path).convert("RGB").resize((w, h), Image.LANCZOS)
            stack[k] = np.dstack((np.asarray(picture), np.full((h, w), 255, np.uint8)))
        np.save(s["inputs"] + ".tmp.npy", stack)
        os.replace(s["inputs"] + ".tmp.npy", s["inputs"])


def set_input(s, k, seq=None, inputs=None):
    """(rgba uint8 [h][w][4] or None when skipped, flags, field float32 or None, scale_x, scale_y) of frame k of a set,
    as tools/replay/replay.py builds them (no options)."""
    if s["kind"] == "single":
        return inputs[k], NR_RESET, None, 0.0, 0.0
    i = s["frames"][k]
    entry = seq.frames[i]
    if entry.get("skipped"):
        return None, 0, None, 0.0, 0.0
    reset = bool(entry.get("reset")) or k == 0 or bool(seq.frames[s["frames"][k - 1]].get("skipped"))
    field = seq.motion(i)
    sx, sy = seq.scale(i) if field is not None else (0.0, 0.0)
    flags = (NR_RESET if reset else 0) | (NR_MOTION if field is not None else 0)
    return seq.picture(i, "in"), flags, field, sx, sy


def input_rgb(s, k, seq=None, inputs=None):
    if s["kind"] == "single":
        return inputs[k][..., :3]
    return seq.picture(s["frames"][k], "in")[..., :3]


# ---- worker: one DLL configuration, one process ---------------------------------------------------------------------

def gpu_run(spec):
    """Runs every set through the DLL. Returns {set: (stack uint8 [n][h][w][3], alpha ok per frame, ran per frame)}."""
    import smoke

    class Frame(C.Structure):
        # native/smoke.py has carried the field itself since round 3: add it only to an older smoke.Frame.
        _fields_ = smoke.Frame._fields_ + ([] if any(n == "intensity" for n, _ in smoke.Frame._fields_) else [("intensity", C.c_float)])

    for folder in spec["dll_dirs"]:
        if Path(folder).is_dir():
            os.add_dll_directory(folder)
    nr, cu = smoke.native(Path(spec["dll"])), smoke.cuda()
    nr.nr_enqueue.argtypes = [smoke.P, C.POINTER(Frame)]     # NrFrame with the intensity field of round 3 (64 bytes)
    weights = str(Path(spec["weights"]).resolve())
    intensity, warmups = spec.get("intensity"), int(spec.get("seed_offset") or 0)
    device, context = C.c_int(), smoke.P()
    smoke.check(cu.cuInit(0))
    smoke.check(cu.cuDeviceGet(C.byref(device), 0))
    smoke.check(cu.cuDevicePrimaryCtxRetain(C.byref(context), device))
    smoke.check(cu.cuCtxSetCurrent(context))
    results = {}
    try:
        for s in spec["sets"]:
            start = time.time()
            w, h, n = s["width"], s["height"], len(s["frames"])
            seq = seqio.Sequence(s["path"]) if s["kind"] == "seq" else None
            inputs = np.load(s["inputs"], mmap_mode="r") if s["kind"] == "single" else None
            stack = np.zeros((n, h, w, 3), np.uint8)
            alpha_ok, ran = [True] * n, [False] * n
            mv_bytes = max(seq.mv_width * seq.mv_height * 8 if seq else 8, 8)
            buffers = [smoke.U64() for _ in range(3)]
            output = np.empty((h, w, 4), np.uint8)
            engine = smoke.P()

            def create():
                handle = smoke.P()
                if nr.nr_create(weights, 0, w, h, C.byref(handle)):
                    raise RuntimeError(f"nr_create {w}x{h}: {nr.nr_error().decode()}")
                return handle

            def enqueue(handle, rgba, flags, field, sx, sy):
                smoke.check(cu.cuMemcpyHtoD_v2(buffers[0], np.ascontiguousarray(rgba).ctypes.data, w * h * 4))
                frame = Frame(C.sizeof(Frame), flags, buffers[0].value, buffers[1].value, 0, w * 4, w * 4, 0, 0, 0,
                              0.0, 0.0, 0.0)
                if field is not None:
                    field = np.ascontiguousarray(field, np.float32)
                    smoke.check(cu.cuMemcpyHtoD_v2(buffers[2], field.ctypes.data, field.nbytes))
                    frame.motion_xy, frame.motion_width, frame.motion_height = buffers[2].value, field.shape[1], field.shape[0]
                    frame.motion_pitch, frame.motion_scale_x, frame.motion_scale_y = field.shape[1] * 8, sx, sy
                if intensity is not None:
                    frame.flags |= NR_INTENSITY
                    frame.intensity = float(intensity)
                smoke.check(cu.cuCtxSynchronize())  # the copy may still be on its way when the engine's stream starts reading (docs/quality-gate.md)
                if nr.nr_enqueue(handle, C.byref(frame)):
                    raise RuntimeError(f"nr_enqueue: {nr.nr_error().decode()}")
                smoke.check(cu.cuStreamSynchronize(nr.nr_stream(handle)))
                smoke.check(cu.cuMemcpyDtoH_v2(output.ctypes.data, buffers[1], output.nbytes))

            try:
                for buffer, size in zip(buffers, (w * h * 4, w * h * 4, mv_bytes)):
                    smoke.check(cu.cuMemAlloc_v2(C.byref(buffer), size))
                if not s.get("fresh"):
                    engine = create()
                for k in range(n):
                    rgba, flags, field, sx, sy = set_input(s, k, seq, inputs)
                    if rgba is None:
                        continue
                    if s.get("fresh"):
                        engine = create()
                    if (k == 0 or s.get("fresh")) and warmups:
                        for _ in range(warmups):      # --seed-offset: advance the engine's noise seed
                            enqueue(engine, rgba, NR_RESET, None, 0.0, 0.0)
                    enqueue(engine, rgba, flags, field, sx, sy)
                    stack[k] = output[..., :3]
                    alpha_ok[k] = bool(np.array_equal(output[..., 3], rgba[..., 3]))
                    ran[k] = True
                    if s.get("fresh"):
                        nr.nr_destroy(engine)
                        engine = smoke.P()
            finally:
                if engine.value:
                    nr.nr_destroy(engine)
                for buffer in buffers:
                    if buffer.value:
                        cu.cuMemFree_v2(buffer)
            results[s["name"]] = (stack, alpha_ok, ran)
            log(f"    {s['name']}: {n} frames {w}x{h} in {time.time() - start:.1f} s")
    finally:
        cu.cuCtxSetCurrent(None)
        cu.cuDevicePrimaryCtxRelease_v2(device)
    return results


def luma(rgb):
    rgb = rgb.astype(np.float32)
    return rgb[..., 0] * np.float32(0.299) + rgb[..., 1] * np.float32(0.587) + rgb[..., 2] * np.float32(0.114)


def grain(y):
    return float(np.abs(y[:-1, :-1] - y[:-1, 1:] - y[1:, :-1] + y[1:, 1:]).mean())


def tile_edges(h, w):
    return np.arange(0, h, TILE), np.arange(0, w, TILE)


def frame_metrics(inp, out, ref=None, base=None, prev=None):
    """Per-frame numbers of one output. inp, out, ref (FP16), base (base FP8): uint8 [h][w][3]. prev: (input, output,
    reference) of the previous frame of the same run, or None. Returns (row, tile map of MSE against ref or None)."""
    h, w = inp.shape[:2]
    count = h * w * 3
    y_in = luma(inp)
    bins = np.digitize(y_in, LUMA_EDGES).ravel()
    bin_count = np.bincount(bins, minlength=4)
    o16 = out.astype(np.int16)
    lift_px = (o16 - inp).sum(-1, dtype=np.int32).ravel()
    bin_sum = np.bincount(bins, weights=lift_px, minlength=4)
    row = {"lift": float(lift_px.sum() / count),
           "bin_sum": bin_sum.tolist(), "bin_count": bin_count.tolist(),
           "grain_in": grain(y_in), "grain": grain(luma(out)),
           "sha1": hashlib.sha1(np.ascontiguousarray(out).tobytes()).hexdigest()}
    row["grain_ratio"] = row["grain"] / max(row["grain_in"], 1e-9)
    if prev is not None:
        row["flick"] = float(np.abs(o16 - prev[1]).mean())
        row["in_flick"] = float(np.abs(inp.astype(np.int16) - prev[0]).mean())
    tiles = None
    if ref is not None:
        err = o16 - ref
        sq = np.square(err, dtype=np.int32).sum(-1, dtype=np.int32)
        row["mse"] = float(sq.sum(dtype=np.int64) / count / 65025.0)
        row["signed"] = float(err.sum(dtype=np.int64) / count)
        absolute = np.abs(err)
        row["abs"] = float(absolute.mean())
        row["max"] = int(absolute.max())
        ty, tx = tile_edges(h, w)
        sums = np.add.reduceat(np.add.reduceat(sq, ty, axis=0), tx, axis=1).astype(np.float64)
        sizes = np.outer(np.diff(np.append(ty, h)), np.diff(np.append(tx, w))) * 3
        tiles = sums / sizes / 65025.0
        worst = np.unravel_index(int(np.argmax(tiles)), tiles.shape)
        row["tile_max"] = float(tiles[worst])
        row["tile_max_at"] = [int(tx[worst[1]]), int(ty[worst[0]])]
        if prev is not None and prev[2] is not None:
            row["err_flick"] = float(np.abs(err - (prev[1] - prev[2])).mean())
    if base is not None:
        diff = o16 - base
        row["base_mse"] = float(np.square(diff, dtype=np.int32).sum(dtype=np.int64) / count / 65025.0)
        row["base_max"] = int(np.abs(diff).max())
        row["base_same"] = bool(row["base_max"] == 0)
    return row, tiles


def line_profiles(out, ref):
    """(per-row, per-column) mean squared error against ref, 0..1 scale: a seam along a CTA band or tile edge shows
    as one row or column far above its base value even when the frame's MSE barely moves."""
    sq = np.square(out.astype(np.int16) - ref, dtype=np.int32).sum(-1, dtype=np.int32)
    scale = 3 * 65025.0
    return sq.mean(1) / scale, sq.mean(0) / scale


# Reference outputs are kept as differences, one zlib stream per frame (level 1: about 0.1 s a frame; NumPy's
# savez_compressed took minutes per sequence): the base's FP16 output against the input picture, the base's FP8
# output against the base's FP16 output. About 0.75 GB per base instead of 1.9 GB raw.
ZMAGIC = b"GATEZL1\0"


def save_deltas(path, stack, basis, threads):
    """stack and basis: uint8 [n][h][w][3], frame k of a full run at position k."""
    import zlib
    from concurrent.futures import ThreadPoolExecutor

    def one(k):
        delta = stack[k].astype(np.int16) - basis[k]
        wide = bool(np.abs(delta).max() > 127)
        return wide, zlib.compress((delta if wide else delta.astype(np.int8)).tobytes(), 1)

    with ThreadPoolExecutor(threads) as pool:
        blobs = list(pool.map(one, range(stack.shape[0])))
    header = json.dumps({"shape": list(stack.shape), "wide": [b[0] for b in blobs], "sizes": [len(b[1]) for b in blobs]}).encode()
    scratch = Path(str(path) + ".tmp")
    with open(scratch, "wb") as handle:
        handle.write(ZMAGIC + len(header).to_bytes(4, "little") + header)
        for _, blob in blobs:
            handle.write(blob)
    os.replace(scratch, path)


def load_deltas(path, basis, frames, threads):
    """The stored output (uint8 [len(frames)][h][w][3]) of the given frame numbers: basis[j] (the picture it was
    stored against, for frame frames[j]) + the stored difference of frame frames[j]."""
    import zlib
    from concurrent.futures import ThreadPoolExecutor
    with open(path, "rb") as handle:
        data = handle.read()
    if data[:8] != ZMAGIC:
        raise RuntimeError(f"{path}: not a gate delta file")
    size = int.from_bytes(data[8:12], "little")
    header = json.loads(data[12:12 + size])
    offsets = np.concatenate(([12 + size], 12 + size + np.cumsum(header["sizes"])))
    shape = header["shape"][1:]
    out = np.empty((len(frames),) + tuple(shape), np.uint8)

    def one(j):
        k = frames[j]
        raw = zlib.decompress(data[offsets[k]:offsets[k + 1]])
        delta = np.frombuffer(raw, np.int16 if header["wide"][k] else np.int8).reshape(shape)
        out[j] = (basis[j].astype(np.int16) + delta).astype(np.uint8)

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, range(len(frames))))
    return out


def worst_crop(s, k, inp, ref, base, out, at, folder, tag):
    """Input | FP16 | base FP8 | candidate around (x, y) of the worst tile, 2x nearest, labelled."""
    from PIL import Image, ImageDraw
    size = 192
    h, w = inp.shape[:2]
    x = int(np.clip(at[0] + TILE // 2 - size // 2, 0, max(0, w - size)))
    y = int(np.clip(at[1] + TILE // 2 - size // 2, 0, max(0, h - size)))
    tiles = []
    for picture, text in ((inp, "input"), (ref, "FP16 (base)"), (base, "FP8 base"), (out, f"FP8 {tag}")):
        if picture is None:
            continue
        crop = Image.fromarray(np.ascontiguousarray(picture[y:y + size, x:x + size]))
        crop = crop.resize((crop.width * 2, crop.height * 2), Image.NEAREST)
        draw = ImageDraw.Draw(crop)
        draw.rectangle((0, 0, 8 + 6 * len(text), 13), fill=(0, 0, 0))
        draw.text((3, 1), text, fill=(255, 255, 0))
        tiles.append(np.asarray(crop))
    Path(folder).mkdir(parents=True, exist_ok=True)
    name = Path(folder) / f"{s['name']}_f{s['frames'][k]:04d}_x{x}_y{y}.png"
    Image.fromarray(np.concatenate(tiles, axis=1)).save(name)
    return str(name)


def worker(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    if spec.get("protocol") != PROTOCOL or spec.get("worker") != WORKER:
        log("tools/quality/gate.py was replaced while this gate was running: run it again")
        return 3
    print("READY", flush=True)
    if sys.stdin.readline().strip() != "GO":
        return 3
    try:
        outputs = gpu_run(spec)
    except Exception:  # noqa: BLE001  the DLL failed (nr_create, nr_enqueue, CUDA): exit 4, the candidate's fault
        import traceback
        traceback.print_exc()
        return 4
    finally:
        print("GPU-DONE", flush=True)
    # metrics only once the parent has let go of the GPU lock: they would slow the next worker's GPU step and so
    # make the lock last longer for everybody
    if sys.stdin.readline().strip() != "GO-CPU":
        return 3
    from concurrent.futures import ThreadPoolExecutor
    threads = max(2, min(6, (os.cpu_count() or 4) // 2))
    result = {}
    ref_dir = Path(spec["ref"]) if spec.get("ref") else None
    base_dir = Path(spec["base"]) if spec.get("base") else None
    for s in spec["sets"]:
        stack, alpha_ok, ran = outputs.pop(s["name"])
        n = len(s["frames"])
        seq = seqio.Sequence(s["path"]) if s["kind"] == "seq" else None
        inputs = np.load(s["inputs"], mmap_mode="r") if s["kind"] == "single" else None
        pictures = None                       # the inputs, RGB, at the stack's positions (a skipped frame stays black)
        if spec.get("metrics") or spec.get("store_fp16"):
            pictures = np.zeros_like(stack)
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(lambda k: pictures.__setitem__(k, input_rgb(s, k, seq, inputs)) if ran[k] else None, range(n)))
        ref = base = None                     # all at the stack's positions k (frame number s["frames"][k])
        if ref_dir and spec.get("metrics"):
            ref = load_deltas(ref_dir / f"{s['name']}.fp16.zl", pictures, s["frames"], threads)
        if base_dir and spec.get("metrics"):
            base = load_deltas(base_dir / f"{s['name']}.fp8.zl", ref, s["frames"], threads)

        def one(k):
            index = s["frames"][k]
            if not ran[k]:
                return {"k": k, "frame": index, "skipped": True}, None, None
            tiles = lines = None
            if spec.get("metrics"):
                prev = None
                if s["kind"] == "seq" and k and ran[k - 1]:
                    prev = (pictures[k - 1].astype(np.int16), stack[k - 1].astype(np.int16), None if ref is None else ref[k - 1])
                row, tiles = frame_metrics(pictures[k], stack[k], None if ref is None else ref[k],
                                           None if base is None else base[k], prev)
                if ref is not None and base is not None:     # per-row and per-column error, candidate and base
                    lines = line_profiles(stack[k], ref[k]) + line_profiles(base[k], ref[k])
            else:
                row = {"sha1": hashlib.sha1(np.ascontiguousarray(stack[k]).tobytes()).hexdigest()}
            row.update(k=k, frame=index, alpha_ok=alpha_ok[k])
            return row, tiles, lines

        with ThreadPoolExecutor(threads) as pool:
            done = list(pool.map(one, range(n)))
        rows = [row for row, _, _ in done]
        tile_maps = None
        for k, (_, tiles, _) in enumerate(done):
            if tiles is not None:
                if tile_maps is None:
                    tile_maps = np.full((n,) + tiles.shape, np.nan, np.float32)
                tile_maps[k] = tiles
        entry = {"rows": rows}
        profiles = [lines for _, _, lines in done if lines is not None]
        if profiles:                         # mean over the run's frames (the frames the verdict compares)
            entry["lines"] = {key: np.mean([p[i] for p in profiles], axis=0).tolist()
                              for i, key in enumerate(("rows_c", "cols_c", "rows_b", "cols_b"))}
        if tile_maps is not None:            # per-frame 64x64 tile MSE, so a summary can take any frame subset
            folder = Path(spec["store_fp8"]) if spec.get("store_fp8") else Path(spec["result"]).parent
            name = folder / f"{s['name']}.{spec.get('tag', 'candidate')}.tiles.npy"
            np.save(name, tile_maps)
            entry["tiles"] = str(name)
        if spec.get("pictures") and ref is not None:
            scored = [r for r in rows if "mse" in r]
            if scored:
                worst = max(scored, key=lambda r: r["mse"])
                k = worst["k"]
                entry["picture"] = worst_crop(s, k, pictures[k], ref[k], None if base is None else base[k], stack[k],
                                              worst["tile_max_at"], spec["pictures"], spec.get("tag", "candidate"))
        if spec.get("store_fp16"):           # store runs are full runs: k = frame number
            folder = Path(spec["store_fp16"])
            folder.mkdir(parents=True, exist_ok=True)
            save_deltas(folder / f"{s['name']}.fp16.zl", stack, pictures, threads)
        if spec.get("store_fp8"):
            save_deltas(Path(spec["store_fp8"]) / f"{s['name']}.fp8.zl", stack, ref, threads)
        result[s["name"]] = entry
        del stack, base, ref, pictures
    Path(spec["result"]).write_text(json.dumps(result))
    return 0


# ---- parent: runs the workers, keeps the cache, judges ---------------------------------------------------------------

def pid_alive(pid):
    """Windows: is that process still running? (os.kill(pid, 0) would terminate it on Windows.)"""
    kernel = C.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = C.c_void_p
    handle = kernel.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return C.get_last_error() == 5                      # access denied: it exists
    code = C.c_ulong()
    try:
        kernel.GetExitCodeProcess(C.c_void_p(handle), C.byref(code))
        return code.value == 259                            # STILL_ACTIVE
    finally:
        kernel.CloseHandle(C.c_void_p(handle))


class DllError(RuntimeError):
    """The engine DLL itself failed in a worker (exit code 4)."""


def clean_env(extra):
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("NR_")}
    env["NR_ALLOW_NEWER_SM"] = "1"
    env.update(extra)
    return env


def private_copy(dll, folder):
    """The DLL is loaded from a private copy: a track can rebuild its DLL while the gate runs."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / Path(dll).name
    shutil.copyfile(dll, target)
    return target


def run_workers(jobs, tmp):
    """jobs: [(label, spec, engine switches)]. One process per DLL configuration; their GPU steps run back to back
    under ONE hold of the GPU lock (each process computes its metrics after its GPU step, while the next one runs
    on the card), so a gate run waits for the shared lock once. Returns [(result, GPU seconds)] in job order."""
    import queue
    import threading
    events, processes, began = queue.Queue(), [], time.time()
    for index, (label, spec, env_extra) in enumerate(jobs):
        spec_path = tmp / f"{label}.spec.json"
        spec["result"] = str(tmp / f"{label}.result.json")
        spec["protocol"], spec["worker"] = PROTOCOL, WORKER
        spec_path.write_text(json.dumps(spec))
        shown = ",".join(f"{k}={v}" for k, v in env_extra.items()) or "-"
        log(f"  [{label}] {Path(spec['dll']).name} env {shown}")
        process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--worker", str(spec_path)],
                                   env=clean_env(env_extra), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        processes.append(process)

        def pump(index=index, label=label, process=process):
            for line in process.stdout:
                line = line.rstrip()
                if line in ("READY", "GPU-DONE"):
                    events.put((index, line))
                elif line:
                    log(f"  [{label}] {line}")
            events.put((index, "EXIT"))
        threading.Thread(target=pump, daemon=True).start()
    n = len(jobs)
    ready, exited, gpu, started = set(), set(), [0.0] * n, [0.0] * n
    lock, current, turn, released = None, None, 0, False
    try:
        while len(exited) < n:
            index, what = events.get()
            if what == "READY":
                ready.add(index)
            elif what == "GPU-DONE":
                gpu[index] = time.time() - started[index]
                current = None
            else:
                exited.add(index)
                if current == index:            # died during its GPU step
                    current = None
            while current is None and turn < n and (turn in ready or turn in exited):
                if turn in exited:              # died before it was ready: nothing to run
                    turn += 1
                    continue
                if lock is None:
                    lock = GpuLock().__enter__()
                started[turn] = time.time()
                processes[turn].stdin.write("GO\n")
                processes[turn].stdin.flush()
                current, turn = turn, turn + 1
            if lock is not None and current is None and turn >= n:
                lock.__exit__()
                lock = None
            if lock is None and turn >= n and not released:   # every GPU step done: let the metrics run
                released = True
                for process in processes:
                    try:
                        process.stdin.write("GO-CPU\n")
                        process.stdin.flush()
                    except OSError:
                        pass
    finally:
        if lock is not None:
            lock.__exit__()
        for process in processes:
            if process.poll() is None and len(exited) < n:
                process.kill()
    out = []
    for (label, spec, _), process in zip(jobs, processes):
        code = process.wait()
        if code not in (0, 3):     # 4: the DLL reported an error; anything else (0xC0000005, ...): the process crashed
            raise DllError(f"{label}: the DLL failed, exit {code:#x} (see the messages above)")
        if code:
            raise RuntimeError(f"{label}: worker failed (exit {code}); see the messages above")
        out.append((json.loads(Path(spec["result"]).read_text()), gpu[len(out)]))
    log(f"  GPU {' + '.join(f'{g:.1f}' for g in gpu)} s under one hold of the lock; {time.time() - began:.1f} s in all")
    return out


def run_worker(label, spec, env_extra, tmp):
    return run_workers([(label, spec, env_extra)], tmp)[0]


def dll_dirs(dll):
    dirs = [str(Path(dll).resolve().parent), str(ROOT / "native" / "out")]
    if os.environ.get("CUDA_PATH"):
        dirs.append(str(Path(os.environ["CUDA_PATH"]) / "bin"))
    return dirs


def cache_size(path):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def prune_cache(keep):
    """Removes the least recently used reference folders until the cache is under CACHE_LIMIT."""
    def used(p):
        return (p / "used").stat().st_mtime if (p / "used").exists() else 0

    # a folder used in the last half hour may be read by another gate right now: never removed
    folders = [p for p in CACHE.glob("ref-*") if p.is_dir() and p.name not in keep and time.time() - used(p) > 1800]
    folders.sort(key=used)
    while folders and cache_size(CACHE) > CACHE_LIMIT:
        victim = folders.pop(0)
        log(f"  cache over {CACHE_LIMIT / 2**30:.0f} GB: removing {victim.name}")
        shutil.rmtree(victim, ignore_errors=True)
    runs = sorted((CACHE / "runs").glob("*.json")) if (CACHE / "runs").exists() else []
    for old in runs[:-60]:
        old.unlink(missing_ok=True)
        shutil.rmtree(old.with_suffix(""), ignore_errors=True)


def ensure_references(args, sets_full, tmp):
    """The base's FP16 and FP8 outputs of every set (full), cached by the hashes of what decides them."""
    weights = args.weights.resolve()
    parts = {"protocol": PROTOCOL, "base": sha_file(args.base), "weights": sha_file(weights), "seed_offset": args.seed_offset}
    for suffix in (".qcal", ".gcal"):
        side = Path(str(weights) + suffix)
        parts[suffix[1:]] = sha_file(side) if side.exists() else None
    key = "ref-" + hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]
    folder = CACHE / key
    building = CACHE / f"{key}.building"          # two gates started at once: one builds, the other waits
    while True:
        if (folder / "complete.json").exists() and not args.refresh:
            (folder / "used").touch()
            return folder, json.loads((folder / "complete.json").read_text())
        try:
            building.mkdir(parents=True)
            (building / "pid").write_text(str(os.getpid()))
            break
        except FileExistsError:
            try:
                holder = int((building / "pid").read_text())
            except (OSError, ValueError):
                holder = None
            if (holder is not None and not pid_alive(holder)) or time.time() - building.stat().st_mtime > 1800:
                shutil.rmtree(building, ignore_errors=True)
                continue
            log(f"  another gate (pid {holder}) is computing these references: waiting")
            time.sleep(10)
    try:
        log(f"references for this base are not cached: computing them once into {folder} (about two minutes of GPU)")
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        base = private_copy(args.base, tmp / "base")
        common = dict(dll=str(base), dll_dirs=dll_dirs(args.base), weights=str(weights), sets=sets_full,
                      seed_offset=args.seed_offset, tag="base")
        fp16, t16 = run_worker("base-fp16", dict(common, metrics=True, store_fp16=str(folder)), {"NR_FP16": "1"}, tmp)
        fp8, t8 = run_worker("base-fp8", dict(common, metrics=True, ref=str(folder), store_fp8=str(folder)), {}, tmp)
        meta = {"parts": parts, "base": str(Path(args.base).resolve()), "weights": str(weights),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "gpu_seconds": {"fp16": t16, "fp8": t8}, "fp16": fp16, "fp8": fp8}
        (folder / "complete.json").write_text(json.dumps(meta))
        (folder / "used").touch()
    finally:
        shutil.rmtree(building, ignore_errors=True)
    prune_cache({key})
    return folder, meta


# ---- summaries and verdict ------------------------------------------------------------------------------------------

def pick(rows, frames):
    wanted = set(frames)
    return [r for r in rows if r.get("frame", r.get("k")) in wanted and not r.get("skipped")]


def tile_mean(entry, rows):
    """Mean 64x64 tile MSE map over the given rows of a run (None when the run kept no tile maps)."""
    if not entry.get("tiles") or not rows or not Path(entry["tiles"]).exists():
        return None
    maps = np.load(entry["tiles"], mmap_mode="r")
    return np.nanmean(np.stack([maps[r["k"]] for r in rows]), axis=0)


def summarize(rows, kind, tile_map=None):
    """Aggregate of one run over one set (rows already restricted to the frames compared)."""
    out = {"n": len(rows)}
    if not rows:
        return out
    bin_sum = np.sum([r["bin_sum"] for r in rows], axis=0)
    bin_count = np.sum([r["bin_count"] for r in rows], axis=0)
    out["lift"] = float(np.mean([r["lift"] for r in rows]))
    out["bins"] = [float(s / (3 * c)) if c else None for s, c in zip(bin_sum, bin_count)]
    out["bin_share"] = [float(c / bin_count.sum()) for c in bin_count]
    out["grain_ratio"] = float(np.mean([r["grain_ratio"] for r in rows]))
    if any("flick" in r for r in rows):
        out["flick"] = float(np.mean([r["flick"] for r in rows if "flick" in r]))
        out["in_flick"] = float(np.mean([r["in_flick"] for r in rows if "in_flick" in r]))
    if "mse" in rows[0]:
        mse = np.array([r["mse"] for r in rows])
        worst = int(np.argmax(mse))
        out.update(mse=float(mse.mean()), mse_worst=float(mse[worst]), worst_frame=rows[worst]["frame"],
                   mse_min=float(mse.min()), signed=float(np.mean([r["signed"] for r in rows])),
                   signed_worst=float(max((r["signed"] for r in rows), key=abs)), abs=float(np.mean([r["abs"] for r in rows])),
                   max=int(max(r["max"] for r in rows)), tile_max=float(max(r["tile_max"] for r in rows)))
        if kind == "seq" and len(mse) >= 20:
            out["drift"] = float(mse[-10:].mean() / max(mse[:10].mean(), 1e-12))
        if any("err_flick" in r for r in rows):
            out["err_flick"] = float(np.mean([r["err_flick"] for r in rows if "err_flick" in r]))
    if tile_map is not None:
        tiles = np.asarray(tile_map)
        at = np.unravel_index(int(np.argmax(tiles)), tiles.shape)
        out["tile_worst"] = float(tiles[at])
        out["tile_worst_at"] = [int(at[1] * TILE), int(at[0] * TILE)]
    if "base_mse" in rows[0]:
        out["base_mse"] = float(np.mean([r["base_mse"] for r in rows]))
        out["base_max"] = int(max(r["base_max"] for r in rows))
        out["base_same"] = int(sum(r["base_same"] for r in rows))
    return out


def local_gains(c_sum, c_map, b_map, lines):
    """Paired local comparison with the base on the same frames: the 64x64 tile and the row or column whose mean
    MSE against FP16 rose most over the base's at the same place (a small block, a seam)."""
    if c_map is not None and b_map is not None and c_map.shape == b_map.shape:
        gain = c_map - b_map
        at = np.unravel_index(int(np.nanargmax(gain)), gain.shape)
        c_sum["tile_gain"], c_sum["tile_gain_at"] = float(gain[at]), [int(at[1] * TILE), int(at[0] * TILE)]
    if lines:
        best = None
        for axis in ("rows", "cols"):
            gain = np.asarray(lines[f"{axis}_c"]) - np.asarray(lines[f"{axis}_b"])
            i = int(np.argmax(gain))
            if best is None or gain[i] > best[0]:
                best = (float(gain[i]), f"{'row' if axis == 'rows' else 'column'} {i}")
        c_sum["line_gain"], c_sum["line_gain_at"] = best


def judge(name, kind, cand, base, fp16, scale=1.0):
    """(verdict, reasons) of one set. scale: intensity factor F for the base's numbers (MSE x F^2, signed x F)."""
    fails, worse, better = [], [], []
    f, w = FAIL_RULES, WORSE_RULES["seq" if kind == "seq" else "single"]
    if cand.get("alpha_bad"):
        fails.append(f"alpha changed on {cand['alpha_bad']} frames")
    if cand["mse_worst"] > f["frame_mse"]:
        fails.append(f"frame {cand['worst_frame']} MSE {cand['mse_worst']:.2e} > {f['frame_mse']:.1e}")
    if cand["tile_max"] > f["tile_mse"]:
        fails.append(f"a 64x64 tile with MSE {cand['tile_max']:.2e} > {f['tile_mse']:.1e}")
    if abs(cand["signed_worst"]) > f["frame_signed"]:
        fails.append(f"a frame with mean signed {cand['signed_worst']:+.2f} codes")
    if cand["max"] > f["pixel"]:
        fails.append(f"a pixel off by {cand['max']} codes")
    if "drift" in cand and cand["drift"] > f["drift"] and cand["drift"] > base.get("drift", 1.0) + 0.5:
        fails.append(f"drift {cand['drift']:.2f} (base {base.get('drift', float('nan')):.2f})")
    s2 = scale * scale
    if cand["mse"] > base["mse"] * s2 * (1 + w["mse_mean"]) + MSE_FLOOR:
        worse.append(f"mean MSE {cand['mse']:.3e} vs base {base['mse'] * s2:.3e} (x{cand['mse'] / max(base['mse'] * s2, 1e-12):.3f})")
    elif cand["mse"] < base["mse"] * s2 * (1 - w["mse_mean"]) - MSE_FLOOR:
        better.append(f"mean MSE x{cand['mse'] / max(base['mse'] * s2, 1e-12):.3f}")
    if cand["mse_worst"] > base["mse_worst"] * s2 * (1 + w["mse_worst"]) + MSE_FLOOR:
        worse.append(f"worst frame {cand['mse_worst']:.3e} vs base {base['mse_worst'] * s2:.3e}")
    if abs(cand["signed"]) > abs(base["signed"] * scale) + w["signed"]:
        worse.append(f"signed {cand['signed']:+.2f} vs base {base['signed'] * scale:+.2f} codes")
    for b, (cb, bb, fb, share) in enumerate(zip(cand["bins"], base["bins"], fp16["bins"], fp16["bin_share"])):
        if None in (cb, bb, fb) or share < w["bin_share"]:
            continue
        if abs(cb - fb) > abs(bb - fb) * scale + w["bin"]:
            worse.append(f"lift in luma {BIN_NAMES[b]}: {cb - fb:+.2f} vs base {bb - fb:+.2f} codes from FP16")
    g = fp16["grain_ratio"]
    if abs(cand["grain_ratio"] / g - 1) > abs(base["grain_ratio"] / g - 1) * scale + w["grain"]:
        worse.append(f"grain ratio {cand['grain_ratio']:.3f} vs base {base['grain_ratio']:.3f} (FP16 {fp16['grain_ratio']:.3f})")
    if "err_flick" in w and "err_flick" in cand and "err_flick" in base and cand["err_flick"] > base["err_flick"] * scale * (1 + w["err_flick"]):
        worse.append(f"error flicker {cand['err_flick']:.3f} vs base {base['err_flick'] * scale:.3f} codes")
    if "tile_worst" in cand and "tile_worst" in base and cand["tile_worst"] > base["tile_worst"] * s2 * (1 + w["tile"]) + MSE_FLOOR:
        worse.append(f"worst tile {cand['tile_worst']:.2e} at {cand['tile_worst_at']} vs base {base['tile_worst'] * s2:.2e}")
    if "drift" in w and "drift" in cand and "drift" in base and cand["drift"] > base["drift"] + w["drift"]:
        worse.append(f"drift {cand['drift']:.2f} vs base {base['drift']:.2f}")
    if cand.get("tile_gain", 0) > w["tile_gain"]:
        worse.append(f"64x64 tile at {cand['tile_gain_at']}: MSE +{cand['tile_gain']:.1e} over the base's at the same place")
    if cand.get("line_gain", 0) > w["line_gain"]:
        worse.append(f"{cand['line_gain_at']}: MSE +{cand['line_gain']:.1e} over the base's (a seam?)")
    if scale != 1.0:
        # No base exists at this intensity: the scaled comparison is shown, not judged (part of the error, e.g. the
        # 8-bit rounding of the output, does not scale with F; at F = 0.5 it read WORSE on error flicker alone).
        worse = [f"not judged at intensity {scale}: {reason}" for reason in worse]
        return ("FAIL" if fails else "PASS"), fails + worse, better
    verdict = "FAIL" if fails else "WORSE" if worse else "PASS"
    return verdict, fails + worse, better


def fmt(value, spec):
    return "-" if value is None else format(value, spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("--base", type=Path, default=ROOT / "native" / "out" / "compact_nr.dll")
    parser.add_argument("--weights", type=Path, default=ROOT / "native" / "out" / "model_dwconv.fp16")
    parser.add_argument("--candidate-weights", type=Path,
                        help="another weights file for the candidate (e.g. a checkpoint trained for FP8): it is judged "
                             "against the base's FP16 output with --weights; the FP16 check is left out")
    parser.add_argument("--env", default="", help="engine switches for the candidate, A=1,B=2 (e.g. NR_QCAL=path)")
    parser.add_argument("--quick", action="store_true", help=f"first {QUICK_FRAMES} frames of each sequence and the six frames")
    parser.add_argument("--intensity", type=float, help="NR_INTENSITY flag and NrFrame.intensity for the candidate")
    parser.add_argument("--repeat", action="store_true", help="run the candidate's FP8 path twice (default in full mode)")
    parser.add_argument("--no-repeat", action="store_true")
    parser.add_argument("--no-fp16-check", action="store_true")
    parser.add_argument("--sets", help="comma list: restrict to these sets (seq-004102,seq-003135,six,synth,six-720,six-1440,six-1366)")
    parser.add_argument("--json", type=Path, help="detail file (default native/out/quality_cache/runs/<time>-<dll>.json)")
    parser.add_argument("--refresh", action="store_true", help="recompute the cached references of the base")
    parser.add_argument("--seed-offset", type=int, default=0, help=argparse.SUPPRESS)   # spread measurement only
    parser.add_argument("--cache", type=Path, help=argparse.SUPPRESS)                  # another cache folder (experiments)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        return worker(args.worker)
    if args.cache:
        global CACHE
        CACHE = args.cache.resolve()
    if not args.candidate:
        parser.error("the candidate DLL is required")
    for path in (args.candidate, args.base, args.weights, args.candidate_weights):
        if path and not path.exists():
            parser.error(f"{path} does not exist")
    if args.candidate_weights:
        args.no_fp16_check = True    # other weights give another FP16 output by design
    began = time.time()
    env = parse_env(args.env)
    dropped = sorted(k for k in os.environ if k.upper().startswith("NR_"))
    if dropped:
        log(f"note: inherited {', '.join(dropped)} dropped; pass engine switches with --env")
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tmp = CACHE / "tmp" / f"{stamp}-{os.getpid()}"
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        sets_full = all_sets(quick=False)
        sets = all_sets(quick=args.quick)
        if args.sets:
            names = set(args.sets.split(","))
            sets = [s for s in sets if s["name"] in names]
            unknown = names - {s["name"] for s in sets}
            if unknown:
                parser.error(f"unknown or not in this mode: {', '.join(sorted(unknown))}")
        prepare_inputs(sets_full)
        ref_dir, meta = ensure_references(args, sets_full, tmp)
        mode = "quick" if args.quick else "full"
        cand_sha = sha_file(args.candidate)[:12]
        where = [p for p in args.candidate.resolve().relative_to(ROOT).parts[:-1] if p not in ("native", "out", "swarm")] \
            if args.candidate.resolve().is_relative_to(ROOT) else [args.candidate.resolve().parent.name]
        run_name = "-".join([stamp] + where + [args.candidate.stem])
        detail = args.json or CACHE / "runs" / f"{run_name}.json"
        pictures = detail.with_suffix("")
        cand = private_copy(args.candidate, tmp / "cand")
        common = dict(dll=str(cand), dll_dirs=dll_dirs(args.candidate),
                      weights=str((args.candidate_weights or args.weights).resolve()), sets=sets,
                      seed_offset=args.seed_offset, tag="candidate")
        intensity = args.intensity
        scaled = intensity is not None and intensity != 1.0
        timings = {}
        fp16_check = repeat = None
        try:
            jobs, names = [], []
            if scaled:    # the FP16 output at F is the reference of the FP8 run: stored first, then the rest
                own = tmp / "ref-intensity"
                fp16_f, timings["fp16_at_F"] = run_worker("cand-fp16@F", dict(common, intensity=intensity, metrics=True,
                                                                              store_fp16=str(own)), dict(env, NR_FP16="1"), tmp)
                jobs.append(("cand-fp8@F", dict(common, intensity=intensity, metrics=True, ref=str(own), pictures=str(pictures)), env))
            else:
                jobs.append(("cand-fp8", dict(common, intensity=intensity, metrics=True, ref=str(ref_dir), base=str(ref_dir),
                                              pictures=str(pictures)), env))
            names.append("fp8")
            if not args.no_fp16_check and not scaled:
                jobs.append(("cand-fp16", dict(common, intensity=intensity, metrics=False), dict(env, NR_FP16="1")))
                names.append("fp16_check")
            if (args.repeat or not args.quick) and not args.no_repeat:
                jobs.append(("cand-fp8-again", dict(common, intensity=intensity, metrics=False), env))
                names.append("repeat")
            outcome = dict(zip(names, run_workers(jobs, tmp)))
            result, timings["fp8"] = outcome["fp8"]
            if "fp16_check" in outcome:
                fp16_check, timings["fp16_check"] = outcome["fp16_check"]
            if "repeat" in outcome:
                repeat, timings["repeat"] = outcome["repeat"]
        except DllError as error:   # the candidate did not run: that is a verdict, not a failure of the gate
            print(f"VERDICT FAIL  the candidate did not run: {error}", flush=True)
            return 2
        semantic = intensity_semantic(sets, ref_dir, tmp / "ref-intensity", intensity) if scaled else None

        # ---- judge
        report = {"candidate": str(args.candidate.resolve()), "candidate_sha256": cand_sha, "env": env, "mode": mode,
                  "intensity": intensity, "base": meta["base"], "base_sha256": meta["parts"]["base"][:12],
                  "weights": meta["weights"], "reference": str(ref_dir), "sets": {}, "timings": timings}
        overall, reasons_all = "PASS", []
        rank = {"PASS": 0, "WORSE": 1, "FAIL": 2}
        lines = []
        for s in sets:
            name, kind = s["name"], s["kind"]
            frames = s["frames"]
            c_rows = pick(result[name]["rows"], frames)
            b_rows = pick(meta["fp8"][name]["rows"], frames)
            f_rows = pick((fp16_f if scaled else meta["fp16"])[name]["rows"], frames)
            c_map, b_map = tile_mean(result[name], c_rows), tile_mean(meta["fp8"][name], b_rows)
            c_sum = summarize(c_rows, kind, c_map)
            b_sum = summarize(b_rows, kind, b_map)
            f_sum = summarize(f_rows, kind)
            c_sum["alpha_bad"] = sum(not r["alpha_ok"] for r in c_rows)
            local_gains(c_sum, c_map, None if b_map is None else b_map * (intensity ** 2 if scaled else 1.0),
                        result[name].get("lines"))
            verdict, reasons, better = judge(name, kind, c_sum, b_sum, f_sum, intensity if scaled else 1.0)
            entry = {"verdict": verdict, "reasons": reasons, "better": better, "candidate": c_sum, "base": b_sum, "fp16": f_sum,
                     "picture": result[name].get("picture")}
            if fp16_check:
                ref_rows = {r["frame"]: r["sha1"] for r in meta["fp16"][name]["rows"] if "sha1" in r}
                rows16 = pick(fp16_check[name]["rows"], frames)
                same = sum(ref_rows.get(r["frame"]) == r["sha1"] for r in rows16)
                entry["fp16_identical"] = [same, len(rows16)]
                if same != len(rows16):
                    verdict = "FAIL"
                    reasons.insert(0, f"FP16 path differs from the base's on {len(rows16) - same} of {len(rows16)} frames")
                    entry["verdict"] = verdict
            if repeat:
                first = {r["frame"]: r["sha1"] for r in c_rows}
                again = pick(repeat[name]["rows"], frames)
                entry["repeat_identical"] = [sum(first.get(r["frame"]) == r["sha1"] for r in again), len(again)]
            report["sets"][name] = entry
            if rank[verdict] > rank[overall]:
                overall = verdict
            reasons_all += [f"{name}: {r}" for r in reasons]
        if semantic is not None:
            report["intensity_semantic"] = semantic
            if not semantic["ok"]:
                overall = "FAIL"
                reasons_all.insert(0, f"intensity semantic: {semantic['why']}")
        report["verdict"], report["reasons"], report["rule"] = overall, reasons_all, rule_text()
        report["seconds"] = time.time() - began
        detail.parent.mkdir(parents=True, exist_ok=True)
        detail.write_text(json.dumps(report, indent=1))
        print_summary(report, sets, detail)
        prune_cache({ref_dir.name})
        return rank[overall]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def intensity_semantic(sets, ref_dir, own_dir, intensity):
    """Six frames, no history: FP16 at F against clamp(in + F * (base FP16 at 1.0 - in)), pixels not clipped at 1.0."""
    s = next((s for s in sets if s["name"] == "six"), None)
    if s is None:
        return {"ok": True, "why": "six not run"}
    pictures = np.ascontiguousarray(np.load(s["inputs"])[..., :3])
    one = load_deltas(ref_dir / "six.fp16.zl", pictures, s["frames"], 4).astype(np.float32)
    at_f = load_deltas(own_dir / "six.fp16.zl", pictures, s["frames"], 4).astype(np.float32)
    inputs = pictures.astype(np.float32)
    usable = (one > 0) & (one < 255)
    predicted = np.clip(inputs + intensity * (one - inputs), 0, 255)
    error = np.abs(at_f - predicted)[usable]
    tolerance = intensity / 2 + 1.5
    beyond = float((error > tolerance).mean())
    mean = float(error.mean())
    ok = beyond < 1e-3 and mean < 0.5 + intensity / 4
    return {"ok": ok, "mean_abs": mean, "share_beyond": beyond, "tolerance": tolerance,
            "why": f"FP16 at {intensity} differs from in + {intensity} x (FP16 at 1 - in) by {mean:.2f} codes on average, "
                   f"{beyond:.2%} of the pixels beyond {tolerance:.1f}"}


def print_summary(report, sets, detail):
    out = []
    add = out.append
    add(f"gate {report['mode']}: {report['candidate']} (sha {report['candidate_sha256']}) env "
        f"{','.join(f'{k}={v}' for k, v in report['env'].items()) or '-'}"
        + (f" intensity {report['intensity']}" if report['intensity'] is not None else ""))
    add(f"  base {report['base']} (sha {report['base_sha256']}); weights {Path(report['weights']).name} with its .qcal/.gcal")
    add("  MSE against the base's FP16 output (0..1 scale); signed, lift, flicker in 8-bit codes; c = candidate FP8, b = base FP8")
    add(f"  {'set':<11}{'n':>3}  {'MSE mean c / b':<20}{'worst c / b (frame)':<26}{'signed c/b':<14}{'drift c/b':<12}"
        f"{'errflick c/b':<14}{'grain c/b/16':<18}{'tile c/b':<19}{'vs base FP8':<22}verdict")
    for s in sets:
        e = report["sets"][s["name"]]
        c, b, f = e["candidate"], e["base"], e["fp16"]
        drift = f"{c['drift']:.2f}/{b['drift']:.2f}" if "drift" in c and "drift" in b else "-"
        flick = f"{c['err_flick']:.2f}/{b['err_flick']:.2f}" if "err_flick" in c and "err_flick" in b else "-"
        tile = f"{c['tile_worst']:.1e}/{b['tile_worst']:.1e}" if "tile_worst" in c and "tile_worst" in b else f"{c['tile_max']:.1e}/{b.get('tile_max', 0):.1e}*"
        vs = f"{c['base_mse']:.1e} max {c['base_max']} ={c['base_same']}" if "base_mse" in c else "-"
        add(f"  {s['name']:<11}{c['n']:>3}  {c['mse']:.2e} / {b['mse']:.2e}  {c['mse_worst']:.2e} / {b['mse_worst']:.2e} ({c['worst_frame']:>2})  "
            f"{c['signed']:+.2f}/{b['signed']:+.2f}   {drift:<12}{flick:<14}"
            f"{c['grain_ratio']:.3f}/{b['grain_ratio']:.3f}/{f['grain_ratio']:.3f} {tile:<19}{vs:<22}{e['verdict']}")
    add("  lift per input luma bin " + "/".join(BIN_NAMES) + " (codes; FP16 | base | candidate):")
    for s in sets:
        e = report["sets"][s["name"]]
        bins = lambda d: " ".join(fmt(v, "+5.1f") for v in d["bins"])
        add(f"    {s['name']:<11} {bins(e['fp16'])} | {bins(e['base'])} | {bins(e['candidate'])}")
    local = [f"{s['name']} {report['sets'][s['name']]['candidate']['tile_gain']:+.1e}"
             + (f" / {report['sets'][s['name']]['candidate']['line_gain']:+.1e} ({report['sets'][s['name']]['candidate']['line_gain_at']})"
                if "line_gain" in report["sets"][s["name"]]["candidate"] else "")
             for s in sets if "tile_gain" in report["sets"][s["name"]]["candidate"]]
    if local:
        add("  largest local MSE increase over the base, 64x64 tile / row or column: " + ", ".join(local))
    checks = []
    for s in sets:
        e = report["sets"][s["name"]]
        if "fp16_identical" in e:
            checks.append(f"{s['name']} {e['fp16_identical'][0]}/{e['fp16_identical'][1]}")
    if checks:
        add("  FP16 path bit-identical to the base's: " + ", ".join(checks))
    reps = [f"{s['name']} {report['sets'][s['name']]['repeat_identical'][0]}/{report['sets'][s['name']]['repeat_identical'][1]}"
            for s in sets if "repeat_identical" in report["sets"][s["name"]]]
    if reps:
        add("  second FP8 run bit-identical to the first: " + ", ".join(reps))
    if report.get("intensity_semantic"):
        add(f"  intensity semantic: {report['intensity_semantic']['why']}")
    better = [f"{n}: {', '.join(e['better'])}" for n, e in report["sets"].items() if e["better"] and e["verdict"] == "PASS"]
    if better:
        add("  better than base: " + "; ".join(better))
    for reason in report["reasons"][:12]:
        add(f"  - {reason}")
    add(f"  detail {detail} (crops of the worst place per set beside it); {report['seconds']:.0f} s, GPU "
        + ", ".join(f"{k} {v:.0f} s" for k, v in report["timings"].items()))
    add(f"VERDICT {report['verdict']}  rule: {report['rule']}")
    print("\n".join(out), flush=True)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except BaseException as error:  # noqa: BLE001  the gate itself failed: exit 3, not a verdict
        import traceback
        traceback.print_exc()
        if "--worker" not in sys.argv:
            print(f"VERDICT ERROR  the gate could not judge: {error}", flush=True)
        sys.exit(3)
