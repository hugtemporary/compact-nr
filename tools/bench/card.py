"""Time the engine on this card, with nothing but Python and the display driver: what a tester runs and sends back.

usage:  python card.py [--dll compact_nr_sm75.dll] [--weights model_dwconv.fp16] [--frames 200] [--size 1920x1080]
                       [--runs default,small,...] [--out card_result.txt]

Put this file, the engine's DLL and the weights file in one folder and run it there. It needs no toolkit, no NumPy
and no game. Close what else uses the graphics card and plug a laptop in. The RTX 20 list takes about a quarter of an
hour, the largest questions first.

It runs the engine in a fresh process per setting (the engine reads its switches when it is loaded). The settings
are the lines of RUNS below, one per run: `python card.py --list` prints them. A DLL whose name holds "sm75" (the RTX 20
build) runs every line marked "fp16" by default, any other DLL the lines marked "always"; --runs names others. A run
can also be given as switches, for a setting this file does not know: --runs default,NR_V2_FLOW=8+NR_V2_EDGE=1
After the tuner (tune_card.py) has written compact_nr.plan beside the DLL, the runs that read that file:
--runs default,tuned,ptx7,ptx7tuned --out card_tuned.txt (every other run ignores the plan file).
Before the first run the card is warmed with a run that is not reported (an idle card starts at a low clock, and
the driver compiles the kernels the first time), and the default setting runs again behind the first eight runs of a long list and at the end ("again"): if they
differ, the card's temperature or clock moved during the test.
It writes card_result.txt, again after every run, so that a test that is stopped leaves what it has done: the card, the
frame time of each setting (median, quartiles, fastest), the time of every kernel, part by part and one by one (the runs
"nodes"), and the engine's own log. That file holds no folder name and no user name. Please send it whole, also when a
run failed: the failure is what we need to see.

The frame is a synthetic picture with motion vectors and history, as tools/bench/ab.py uses; the time is the card's,
by CUDA events around one frame. RTX 20: use compact_nr_sm75.dll. RTX 30 and newer: compact_nr.dll. The released
compact-nr.dll runs on all of them and has the model inside: with it no weights file is needed (one beside it wins).
"""
import argparse, ctypes as C, os, re, statistics, struct, subprocess, sys, tempfile, time
from pathlib import Path

U, U64, P = C.c_uint32, C.c_uint64, C.c_void_p
NARROW = "<the .narrow file of this folder>"     # replaced by the file's path when a run asks for it
# One line per run: name, the engine's switches, when it runs, what is read, what it is.
#   when   "always": for every DLL;  "fp16": in the default list of the RTX 20 DLL (the FP16 path);  "ask": only when named;
#          "int8": an RTX 30, whose default runs stages on INT8 (native/int8_host.cuh; card_test.py names them there)
#   read   "frame": the frame's time over --frames frames;  "log": the engine is only made, the result is in its log
#   A switch whose value is None is left to the environment's default with the plan file read (NR_PLAN is not set to 0).
# To add a run (a new switch of the engine, a new NR_PTX bit): one line here, nothing else. The order of the lines is
# the order of the runs. Say in the text whether the setting keeps the default's picture.
RUNS = [
    # the order of the runs below: what a stand-in for a Turing SM on another card ranked first (docs/reports/round5/proxy.md) comes
    # first, so that a test that is stopped has answered the largest questions
    ("default",   {},                         "always", "frame", "the working size the network was made with (1920x1152 for a 1080p picture)"),
    ("small",     {"NR_PADDING": "small"},    "always", "frame", "1920x1088: what nr-dropin calls padding = small (changes the picture a little)"),
    ("builtin",   {"NR_PLAN": None},          "fp16",   "frame", "the settings the DLL has inside for an RTX 20 with this many units, as a game gets them (same picture; with a compact_nr.plan: that file)"),
    ("ptx12",     {"NR_PTX": "12"},           "fp16",   "frame", "the levels of 512 and 256 channels on nr-dropin's kernels, in bands since 26 December"),
    ("nodes",     {"NR_NODES": "1"},          "always", "log",   "the time of every kernel of the frame, each alone"),
    ("nodes12",   {"NR_NODES": "1", "NR_PTX": "12"},  "fp16", "log", "the same with ptx12's kernels"),
    ("allfp16",   {"NR_INT8": "0"},           "int8",   "frame", "every stage in FP16: what this card ran before INT8 (a slightly different picture)"),
    ("nodesfp16", {"NR_NODES": "1", "NR_INT8": "0"}, "int8", "log", "the time of every kernel, all in FP16"),
    ("no1024",    {"NR_INT8": "110"},      "int8",   "frame", "the global blocks in FP16, the others as the default has them"),
    ("no512",     {"NR_INT8": "109"},      "int8",   "frame", "the 512-channel level in FP16, the others as the default has them"),
    ("no256",     {"NR_INT8": "107"},      "int8",   "frame", "the 256-channel level in FP16, the others as the default has them"),
    ("no128",     {"NR_INT8": "103"},      "int8",   "frame", "the 128-channel level in FP16, the others as the default has them"),
    ("with64",    {"NR_INT8": "127"},         "ask",    "frame", "the 64-channel level on INT8 too (its picture does not pass our quality check)"),
    ("nohalf32",  {"NR_INT8": "79"},       "int8",   "frame", "the half-resolution 32-channel blocks in FP16, the others as the default has them"),
    ("noends32",  {"NR_INT8": "47"},       "int8",   "frame", "the first and the last block in FP16, the others as the default has them"),
    ("tiles12",   {"NR_V2_ROWS": "12"},       "fp16",   "frame", "the 512 and 256-channel windows cut into as many blocks as the card has units, or a multiple (same picture)"),
    ("ptx255",    {"NR_PTX": "255"},          "fp16",   "frame", "every block of the network on nr-dropin's kernels (its whole FP16 path inside this engine)"),
    ("nodes255",  {"NR_NODES": "1", "NR_PTX": "255"}, "fp16", "log", "the same with nr-dropin's kernels everywhere"),
    # one part of the network at a time on nr-dropin's own kernels: other roundings of the same FP16 network, within one 8-bit
    # code of the default's picture, not the same bytes
    ("ptx4",      {"NR_PTX": "4"},            "fp16",   "frame", "the 512-channel level on nr-dropin's own kernels, loaded inside this engine"),
    ("ptx8",      {"NR_PTX": "8"},            "fp16",   "frame", "the 256-channel level on nr-dropin's kernels (another rounding, as every ptx run)"),
    ("p12flow10", {"NR_PTX": "12", "NR_V2_FLOW": "10"}, "fp16", "frame", "ptx12 with 10 bands of rows per kernel"),
    ("p12rows48", {"NR_PTX": "12", "NR_V2_FLOW_ROWS": "48"}, "fp16", "frame", "ptx12 with 48 rows of the picture per block of the first and last kernels"),
    ("p12wide2",  {"NR_PTX": "12", "NR_V2_WIDE": "2"}, "fp16", "frame", "ptx12 with three blocks a unit where the 32-channel kernels have two"),
    ("ptx32",     {"NR_PTX": "32"},           "fp16",   "frame", "the 64-channel level on nr-dropin's row kernels"),
    ("ptx60",     {"NR_PTX": "60"},           "fp16",   "frame", "the levels of 512 to 64 channels on nr-dropin's kernels"),
    ("ptx64",     {"NR_PTX": "64"},           "fp16",   "frame", "the four half-resolution 32-channel blocks on nr-dropin's kernels"),
    ("ptx128",    {"NR_PTX": "128"},          "fp16",   "frame", "the first and the last block on nr-dropin's kernels, compose as a kernel of its own"),
    ("ptx16",     {"NR_PTX": "16"},           "fp16",   "frame", "the 128-channel level on nr-dropin's row kernels"),
    ("ptx7",      {"NR_PTX": "7"},            "fp16",   "frame", "ptx4 and the global blocks on nr-dropin's kernels"),
    ("ptx63",     {"NR_PTX": "63"},           "fp16",   "frame", "ptx60 and the global blocks: nr-dropin's kernels between this engine's 32-channel blocks"),
    ("ptx192",    {"NR_PTX": "192"},          "ask",    "frame", "all six 32-channel blocks on nr-dropin's kernels"),
    ("p60flow0",  {"NR_PTX": "60", "NR_V2_FLOW": "0"},  "fp16", "frame", "ptx60 without bands: compare with flow0"),
    ("p255flow0", {"NR_PTX": "255", "NR_V2_FLOW": "0"}, "fp16", "frame", "ptx255 without bands: compare with flow0"),
    # choices made without an RTX 20, which only such a card can settle; the default's picture bit for bit (NATIVE N13, N18)
    ("flow0",     {"NR_V2_FLOW": "0"},        "fp16",   "frame", "the frame's kernels one after the other (the default cuts each into 6 bands of rows)"),
    ("flow3",     {"NR_V2_FLOW": "3"},        "fp16",   "frame", "3 bands of rows per kernel"),
    ("flow6",     {"NR_V2_FLOW": "6"},        "ask",    "frame", "6 bands, named (the default)"),
    ("flow10",    {"NR_V2_FLOW": "10"},       "fp16",   "frame", "10 bands of rows per kernel"),
    ("rows48",    {"NR_V2_FLOW": "6", "NR_V2_FLOW_ROWS": "48"},  "fp16", "frame", "the default's bands with 48 rows of the picture per block (80)"),
    ("rows120",   {"NR_V2_FLOW": "6", "NR_V2_FLOW_ROWS": "120"}, "fp16", "frame", "rows48 with 120 rows per block"),
    ("tiles8",    {"NR_V2_ROWS": "8"},        "fp16",   "frame", "tiles12 for the 512-channel windows only"),
    ("tiles12b",  {"NR_V2_ROWS": "12", "NR_V2_ROWS_CTAS": "0:1"}, "ask", "frame", "tiles12 with one block per unit at 256 channels"),
    ("wide2",     {"NR_V2_WIDE": "2"},        "fp16",   "frame", "32 channels: three blocks of four warps a unit instead of two (same picture)"),
    ("two6",      {"NR_V2_TWO": "6"},         "fp16",   "frame", "two windows a block at 128 and 256 channels, so that a weight is read half as often (same picture)"),
    ("wide1",     {"NR_V2_WIDE": "1"},        "fp16",   "frame", "32 channels, half resolution: blocks of eight warps (same picture)"),
    ("wide3",     {"NR_V2_WIDE": "3"},        "ask",    "frame", "wide2 where three fit, else wide1 (same picture)"),
    ("att11",     {"NR_G16_ATT": "1:1"},      "fp16",   "frame", "global attention in the smallest blocks (1088 at 1080p)"),
    ("att12",     {"NR_G16_ATT": "1:2"},      "fp16",   "frame", "global attention in blocks twice that size"),
    ("cut2",      {"NR_G16_CUT": "0:2:0:2"},  "fp16",   "frame", "global blocks: contract and project as two blocks of work per unit (SM) of the card"),
    ("cut3",      {"NR_G16_CUT": "0:3:0:3"},  "fp16",   "frame", "cut2 with three per unit"),
    ("cut4",      {"NR_G16_CUT": "0:4:0:4"},  "fp16",   "frame", "cut2 with four per unit"),
    ("edge0",     {"NR_V2_EDGE": "0"},        "fp16",   "frame", "without the 16-byte feature field and without the compose inside the last block"),
    ("edge1",     {"NR_V2_EDGE": "1"},        "fp16",   "frame", "the 16-byte feature field only"),
    ("edge2",     {"NR_V2_EDGE": "2"},        "fp16",   "frame", "the compose inside the last block only (the default has both: 3)"),
    ("order",     {"NR_G16_ORDER": "0"},      "fp16",   "frame", "the global blocks' products launched in column-major order (same picture)"),
    ("mid15",     {"NR_MID16": "15"},         "fp16",   "frame", "the decoder's merge at 64 to 512 channels as a kernel of its own (same picture)"),
    # the default's own kernels with fewer of them fused: other roundings
    ("mid7",      {"NR_MID16": "7"},          "fp16",   "frame", "the 64- to 512-channel levels with fewer fused kernels (another rounding)"),
    ("onepass0",  {"NR_V2_ONEPASS": "0"},     "fp16",   "frame", "the 32-channel blocks on the two-pass kernels (another rounding)"),
    # an option that changes the picture
    ("half",      {"NR_RESOLUTION": "half"},  "fp16",   "frame", "the network on half the width and height (about 35 dB from the full-resolution picture)"),
    # another network, only when its file (*.narrow) is in the folder: the first and last blocks in 16 channels
    ("narrow",    {"NR_NARROW": NARROW},      "ask",    "frame", "the 16-channel ends (changes the picture)"),
    ("p12narrow", {"NR_NARROW": NARROW, "NR_PTX": "12"}, "ask", "frame", "narrow with ptx12's kernels"),
    ("nodesnarrow", {"NR_NARROW": NARROW, "NR_NODES": "1"}, "ask", "log", "the kernels of narrow, each alone"),
    # a card that runs FP8 by itself (RTX 40 and newer)
    ("fp16",      {"NR_FP16": "1"},           "ask",    "frame", "the FP16 path on a card that runs FP8 by default (on an RTX 20 or 30: the default again)"),
    # what the engine's log says, no frame time; place.warps.band.pad per configuration (native/engine.cu, bench_v2): -1 and 0 are
    # the engine's own choice
    ("overlap",   {"NR_NODES": "3"},          "fp16",   "log",   "how much of the card a frame leaves idle: the kernels once, and twice side by side"),
    ("tune32",    {"NR_V2_BENCH": "-1.4.0.0;0.4.0.0;1.4.0.0;2.4.0.0;-1.4.16.0;-1.4.32.0;-1.4.64.0"},
                                              "fp16",   "log",   "the six 32-channel launches alone, weights in three places, three band heights"),
    # with the tuner's compact_nr.plan beside the DLL
    ("tuned",     {"NR_PLAN": None},          "ask",    "frame", "the default with the plan's switches"),
    ("ptx7tuned", {"NR_PTX": "7", "NR_PLAN": None}, "ask", "frame", "nr-dropin's kernels with the variants the plan names (they are inside the kit's DLL)"),
]


def run_of(name):
    """(switches, read) of a run: a line of RUNS, or switches written out as NR_X=1+NR_Y=2 (their frame time)."""
    for n, switches, _, read, _ in RUNS:
        if n == name:
            return switches, read
    if re.fullmatch(r"NR_\w+=[^+=]*(\+NR_\w+=[^+=]*)*", name):
        return dict(part.split("=", 1) for part in name.split("+")), "frame"
    return None


def default_runs(fp16, int8=False):
    return ",".join(n for n, _, when, _, _ in RUNS if when == "always" or (int8 and when == "int8") or (fp16 and when == "fp16" and not (int8 and n.startswith(("ptx", "p12", "p60", "p255", "nodes12", "nodes255")))))


STAGES = ["in, 32 ch", "64 ch", "128 ch", "256+512", "global", "256+512 up", "128 ch up", "64 ch up", "32 ch, out"]


def node_table(text):
    """[(kernel, ms)] of the NR_NODES=1 table of an engine log, in the frame's order."""
    rows = [re.search(r"\s(\d+)\s+(\d+\.\d{4})\s+\d+\.\d{3}\s+\S+\s+\d+\s+\d+\s+(\S+)$", l) for l in text.splitlines()]
    rows = [(int(m[1]), m[3], float(m[2])) for m in rows if m]
    return [(name, ms) for i, (n, name, ms) in enumerate(rows) if n == i]


def by_stage(nodes):
    """The time of each part of the network (STAGES), so that two sets of kernels can be read side by side. The channel
    count is in a kernel's name, or, where it is not (nr-dropin's products), it is that of the part the frame is in."""
    middle = [i for i, (n, _) in enumerate(nodes) if n.lstrip("0123456789").startswith(("global_", "global16_"))]
    first, last = (middle[0], middle[-1]) if middle else (len(nodes), len(nodes))
    out, at = [0.0] * len(STAGES), 0
    for i, (name, ms) in enumerate(nodes):
        if first <= i <= last:
            at = 4
        else:
            up = i > last
            m = re.search(r"_c(\d+)_|(?:window_\w+(?:16[ab]?|_e4)|dw16|dw_[bg]|level_e4)ILi(\d+)E", name)
            c = int(m[1] or m[2]) if m else 256 if name.startswith(("ffn_expmid", "mlp_split")) else 32 if re.search(r"32_h|32_e4|narrow16|enc16|compose|features|warp_h", name) else 0
            if c:
                step = {32: 0, 64: 1, 128: 2}.get(c, 3)
                at = 8 - step if up else step
                if name.startswith("down_row"):              # the linear into the next level is that level's
                    at += 1
            elif up and at == 4:
                at = 5
        out[at] += ms
    return out


def stage_report(tables):
    """The per-kernel tables of the result file: every run with NR_NODES=1, part by part, then kernel by kernel."""
    names = [n for n, nodes in tables if nodes]
    if not names:
        return []
    columns = [by_stage(nodes) for _, nodes in tables if nodes]
    lines = ["", "Every kernel alone, in ms (runs with NR_NODES=1; the frame overlaps some of them, so it can take less than the sum):",
             "  " + "part".ljust(12) + "".join(n.rjust(max(10, len(n) + 2)) for n in names)]
    for i, stage in enumerate(STAGES + ["sum"]):
        lines.append("  " + stage.ljust(12) + "".join(f"{(c[i] if i < len(STAGES) else sum(c)):.3f}".rjust(max(10, len(n) + 2)) for n, c in zip(names, columns)))
    for run, nodes in tables:
        total = {}
        for name, ms in nodes:
            count, sum_ms = total.get(name, (0, 0.0))
            total[name] = (count + 1, sum_ms + ms)
        if total:
            lines += ["", f"  run '{run}', kernel by kernel (launches, ms together, name):"]
            lines += [f"  {count:4d} {ms:8.3f}  {name}" for name, (count, ms) in sorted(total.items(), key=lambda x: -x[1][1])]
    return lines


def listing():
    lines = []
    for n, switches, when, read, text in RUNS:
        said = " ".join(f"{k}={v}" if v is not None else "(plan file read)" for k, v in switches.items()) or "-"
        lines.append(f"  {n:10s} {when:6s} {said:40s} {text}" + ("" if read == "frame" else "  [engine log only]"))
    return "\n".join(lines)


class Frame(C.Structure):   # NrFrame of native/nr.h
    _fields_ = [("size", U), ("flags", U), ("input_rgba8", U64), ("output_rgba8", U64), ("motion_xy", U64),
                ("input_pitch", U), ("output_pitch", U), ("motion_width", U), ("motion_height", U), ("motion_pitch", U),
                ("motion_scale_x", C.c_float), ("motion_scale_y", C.c_float), ("intensity", C.c_float)]


def picture(width, height):
    """A picture with edges, gradients and fine detail; no library needed, the same on every machine."""
    rows = []
    for band in range(8):                                   # one row per band of 90 lines: a gradient, or a checker with grain
        row = bytearray(width * 4)
        for x in range(width):
            v = x * 255 // width if band % 2 == 0 else ((x // 16) % 2) * 180 + ((x * 31) & 31)
            i = 4 * x
            row[i], row[i + 1], row[i + 2], row[i + 3] = v, (v * 3 // 4 + band * 9) & 255, 255 - v if band > 3 else v // 2, 255
        rows.append(bytes(row))
    out = bytearray()
    for y in range(height):                                 # each line is its band's row, shifted: diagonal structure
        row, shift = rows[(y // 90) & 7], 4 * ((y * 3) % width)
        out += row[shift:] + row[:shift]
    return bytes(out)


def child(a):
    """One engine in this process: prints `time <ms>` per measured frame, then `done`."""
    cu = C.WinDLL("nvcuda.dll")
    def ok(code, what):
        if code:
            raise RuntimeError(f"{what}: CUDA error {code}")
    ok(cu.cuInit(0), "cuInit")
    dev, ctx = C.c_int(), P()
    ok(cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
    name = C.create_string_buffer(128); cu.cuDeviceGetName(name, 128, dev)
    major, minor, sms = C.c_int(), C.c_int(), C.c_int()
    cu.cuDeviceGetAttribute(C.byref(major), 75, dev); cu.cuDeviceGetAttribute(C.byref(minor), 76, dev)
    cu.cuDeviceGetAttribute(C.byref(sms), 16, dev)
    print(f"card {name.value.decode()} | compute capability {major.value}.{minor.value} | {sms.value} SMs", flush=True)
    ok(cu.cuDevicePrimaryCtxRetain(C.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
    ok(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")
    dll = Path(a.dll).resolve()
    os.add_dll_directory(str(dll.parent))
    nr = C.WinDLL(str(dll))
    nr.nr_create.argtypes, nr.nr_create.restype = [C.c_wchar_p, C.c_int, U, U, C.POINTER(P)], C.c_int
    nr.nr_stream.argtypes, nr.nr_stream.restype = [P], P
    nr.nr_enqueue.argtypes, nr.nr_enqueue.restype = [P, C.POINTER(Frame)], C.c_int
    nr.nr_destroy.argtypes, nr.nr_destroy.restype = [P], None
    nr.nr_error.restype = C.c_char_p
    w, h = a.width, a.height
    engine = P()
    began = time.time()
    if nr.nr_create(str(Path(a.weights).resolve()), 0, w, h, C.byref(engine)):
        raise RuntimeError("engine: " + nr.nr_error().decode(errors="replace"))
    print(f"ready {time.time() - began:.1f}", flush=True)
    cu.cuMemAlloc_v2.argtypes = [C.POINTER(U64), C.c_size_t]
    cu.cuMemcpyHtoD_v2.argtypes = [U64, C.c_char_p, C.c_size_t]
    image = picture(w, h)
    mw, mh = (w + 1) // 2, (h + 1) // 2
    motion = struct.pack("<2f", 1.0, 0.0) * (mw * mh)       # one pixel to the left per frame, at half resolution
    source, target, field = U64(), U64(), U64()
    for p, n in ((source, len(image)), (target, len(image)), (field, len(motion))):
        ok(cu.cuMemAlloc_v2(C.byref(p), n), "cuMemAlloc")
    ok(cu.cuMemcpyHtoD_v2(source, image, len(image)), "upload picture")
    ok(cu.cuMemcpyHtoD_v2(field, motion, len(motion)), "upload motion")
    ok(cu.cuCtxSynchronize(), "synchronize")
    frame = Frame(C.sizeof(Frame), 1, source.value, target.value, field.value, w * 4, w * 4, mw, mh, mw * 8, 1 / w, 1 / h, 1.0)
    start, stop = P(), P()
    ok(cu.cuEventCreate(C.byref(start), 0), "cuEventCreate"); ok(cu.cuEventCreate(C.byref(stop), 0), "cuEventCreate")
    cu.cuEventRecord.argtypes = [P, P]
    stream = nr.nr_stream(engine)
    warm = 30
    for i in range(warm + a.frames):
        frame.flags = 1 if i == 0 else 2                     # NR_RESET, then NR_MOTION: history on
        ok(cu.cuEventRecord(start, stream), "cuEventRecord")
        if nr.nr_enqueue(engine, C.byref(frame)):
            raise RuntimeError("frame: " + nr.nr_error().decode(errors="replace"))
        ok(cu.cuEventRecord(stop, stream), "cuEventRecord"); ok(cu.cuEventSynchronize(stop), "cuEventSynchronize")
        ms = C.c_float()
        ok(cu.cuEventElapsedTime(C.byref(ms), start, stop), "cuEventElapsedTime")
        if i >= warm:
            print(f"time {ms.value:.4f}", flush=True)
    nr.nr_destroy(engine)
    print("done", flush=True)


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", default=str(next((p for p in (here / "compact_nr_sm75.dll", here / "compact_nr.dll", here / "compact-nr.dll") if p.is_file()), here / "compact_nr_sm75.dll")))
    ap.add_argument("--weights", default=str(here / "model_dwconv.fp16"))
    ap.add_argument("--frames", type=int, default=200)
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--runs", default="", help="comma list of run names (--list) or of switches as NR_X=1+NR_Y=2; "
                                               "default: the RTX 20 list for a DLL named *sm75*, else the runs marked always")
    ap.add_argument("--list", action="store_true", help="print the runs and stop")
    ap.add_argument("--out", default="card_result.txt")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    a.width, a.height = (int(v) for v in a.size.lower().split("x"))
    if a.list:
        return print(listing())
    if a.child:
        try:
            return child(a)
        except Exception as e:                               # one line, no traceback: tracebacks carry folder names
            print(f"error {type(e).__name__}: {e}", flush=True)
            sys.exit(1)
    # No weights file: the engine takes the model inside its DLL when it has one (the released DLL), and says so if not.
    if not Path(a.dll).is_file():
        sys.exit(f"{Path(a.dll).name} is not here: put the engine's DLL next to this script, or name it with --dll")
    report = [f"card.py, {time.strftime('%Y-%m-%d %H:%M')}, {Path(a.dll).name} ({Path(a.dll).stat().st_size} bytes), "
              f"{Path(a.weights).name if Path(a.weights).is_file() else 'the model inside the DLL'}, {a.width}x{a.height}, {a.frames} frames per run"]
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,temperature.gpu,clocks.current.graphics",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        report.append("nvidia-smi: " + smi.stdout.strip())
    except (OSError, subprocess.SubprocessError):
        report.append("nvidia-smi: not available")
    if not a.runs:
        a.runs = default_runs("sm75" in Path(a.dll).name.lower())
    table, logs, tables = [], [], []
    def why(r):
        said = [l[6:] for l in r.stdout.splitlines() if l.startswith("error ")]
        return said[-1] if said else "the process stopped without a message (a crash in the engine or the driver)"
    def write(note=""):
        """The result file as it stands, after every run: a test that is stopped, or a machine that hangs, leaves what was done."""
        lines = (report + ["", "Frame time on the card:" + note] + table + stage_report(tables)
                 + ["", "The runs of this file (name, when, switches, what):", listing()] + logs)
        text = "\n".join(lines) + "\n"
        for folder in {str(Path(a.dll).resolve().parent), str(Path(a.weights).resolve().parent), str(Path.home()), tempfile.gettempdir()}:
            text = text.replace(folder, "<folder>")          # an engine message may name a file with its folder
        Path(a.out).write_text(text, encoding="utf-8")
    with tempfile.TemporaryDirectory() as tmp:
        names = a.runs.split(",")
        for run in names:
            if not run_of(run):
                sys.exit(f"unknown run {run}: {', '.join(r[0] for r in RUNS)}, or switches as NR_X=1+NR_Y=2")
        narrow = next(iter(sorted(Path(a.weights).resolve().parent.glob("*.narrow"))), None)
        if not narrow and (left := [n for n in names if run_of(n)[0].get("NR_NARROW") == NARROW]):
            print(f"no .narrow file beside the weights: {', '.join(left)} left out")
            names = [n for n in names if n not in left]
        if len(names) > 1 and names[0] == "default":
            if len(names) > 12:                              # a long list: the default in the middle too, for the drift
                names = names[:8] + ["again"] + names[8:]
            names = ["warm-up"] + names + ["again"]
        for number, run in enumerate(names):
            switches, read = run_of(run) or ({}, "frame")        # warm-up and again: the default
            short = read == "log"
            log = Path(tmp) / f"run{number}.log"
            env = {k: v for k, v in os.environ.items() if not k.upper().startswith("NR_")}
            # NR_ALLOW_NEWER_SM lets the RTX 20 DLL start on a newer card; it does nothing on an RTX 20.
            # NR_PLAN=0: a tuner's compact_nr.plan beside the DLL is not read, so that "default" is the build's default.
            # NR_NARROW=0: nor is a file of the 16-channel network, which the engine takes by itself when it is beside the weights.
            env.update({"NR_PLAN": "0", "NR_NARROW": "0", **switches}, NR_LOG=str(log), NR_ALLOW_NEWER_SM="1")
            env = {k: v for k, v in env.items() if v is not None}
            if env.get("NR_NARROW") == NARROW:
                env["NR_NARROW"] = str(narrow)
            frames = "8" if short else str(a.frames)
            print(f"[{run}] ...", flush=True)
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--child", run, "--dll", a.dll, "--weights", a.weights,
                                "--frames", frames, "--size", a.size], env=env, capture_output=True, text=True, errors="replace")
            times = sorted(float(l.split()[1]) for l in r.stdout.splitlines() if l.startswith("time "))
            head = [l for l in r.stdout.splitlines() if l.startswith(("card ", "ready "))]
            if run == "warm-up":
                if r.returncode:
                    table.append(f"warm-up  FAILED (exit {r.returncode}): {why(r)}")
                continue
            if not short:
                if times and "done" in r.stdout:
                    q = lambda f: times[min(len(times) - 1, int(f * len(times)))]
                    line = (f"{run:9s} median {statistics.median(times):7.3f} ms   quartiles {q(.25):.3f} {q(.75):.3f}   "
                            f"fastest {times[0]:.3f}   slowest {times[-1]:.3f}   ({len(times)} frames)")
                else:
                    line = f"{run:9s} FAILED (exit {r.returncode}): {why(r)}"
                table.append(line); print("  " + line, flush=True)
            elif r.returncode:
                table.append(f"{run:9s} FAILED (exit {r.returncode}): {why(r)}")
            if head and len(report) < 3:
                report.append(head[0])
            text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else "(the engine wrote no log)\n"
            text = re.sub(r" ?NR_LOG=\S+", "", text)             # the one place a folder name could be: the log's own path
            keep = [l for l in text.splitlines() if short or "] frame " not in l or "frame:" in l]
            if switches.get("NR_NODES") == "1":
                tables.append((run, node_table(text)))
            logs.append(f"\n==== engine log, run '{run}' ====\n" + "\n".join(keep))
            write(f" (so far: {number} of {len(names) - 1} runs)" if number < len(names) - 1 else "")
    print(f"\nWritten: {a.out}. Please send this file back.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nstopped: the result file holds the runs that were done")
