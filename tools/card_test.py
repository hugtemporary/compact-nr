"""The whole offline test of the engine on one card, in one command: what a tester runs and sends back. No game, no
toolkit, no package: Python's standard library and the display driver.

usage:  python card_test.py [--quick] [--steps selftest,frame,fp8weights,tune,tuned] [--sizes 1280x720,...]
                            [--dll compact_nr.dll] [--weights model_dwconv.fp16] [--out card_test_result.txt]

Put in one folder: this file, card.py, selftest.py (with selftest_expected.txt), tune_card.py, tune_engine.py,
tune_ptx.py, cudrv.py, pack.zip and the engine's DLL (tools/make_kit.sh --cards makes that folder; in the test package
for LarpMoreBetter the DLL is the one of the folder mods beside this one, found by itself). The released
compact-nr.dll has the model inside and needs no weights file; any other DLL needs model_dwconv.fp16 beside it, and a
weights file that is there always wins. Close what else uses the graphics card, plug a laptop in, and run it there.

Everything is at 1920x1080, so that every card is compared on the same frame (user, 2026-12-25).
It reads the card, then runs, each step a script of its own that can also be run alone:
  selftest    selftest.py: the engine's own check of its picture on every path the card has (hash, same bytes twice,
              history in range, FP8 against FP16 where both run)
  frame       card.py at 1920x1080: the frame's time on the card, a fresh process per setting. A card that runs the
              FP16 path (RTX 20 and 30) gets card.py's whole FP16 list, an RTX 30 its INT8 stages one by one too; a card that runs FP8 (RTX 40 and newer) gets
              default, small, half, the FP16 path on that card, and the time of every kernel
  sizes       only when --sizes names other sizes: card.py there, default and small, and the FP16 path on an FP8 card
  fp8weights  on an FP8 card, when model_fp8.fp16 is in the folder (weights trained for FP8: dropin_pack.py makes the
              file from nr-dropin's FP8 pack): default and small at 1920x1080 with it
  tune        tune_card.py: the autotuner. The engine's switches on the whole frame, same picture bit for bit, and on
              an RTX 20 nr-dropin's kernels family by family (the pack's variants are kernels of that generation: the
              engine runs them on no other). Writes compact_nr.plan beside the DLL
  tuned       card.py again: the default against the engine with that plan
--quick leaves out tune and tuned, and runs the short lists: half a minute on an RTX 5060 Laptop GPU. The whole test:
7.3 minutes there (2026-12-26), about half an hour on an RTX 20 (an estimate), most of it the tuner and, the first time, the driver compiling the kernels.

A step that fails does not stop the next one: the failure is what we need to see. Ctrl+C stops the test and still
writes the file with what was done.

It writes card_test_result.txt: the card, a summary (verdicts, frame times per size and path, what the tuner found and
what it is worth), then the file of every step whole, with the engine's own log of every run. That one file is what
to send back. It holds no folder name and no user name.
"""
import argparse, hashlib, platform, re, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "bench"), str(HERE / "ptx")]     # the kit's folder is flat; the repository's is not
import card
import cudrv

STEPS = ("selftest", "frame", "sizes", "fp8weights", "tune", "tuned")
QUICK = ("selftest", "frame", "sizes", "fp8weights")


def script(name):
    return next((p for p in (HERE / name, HERE / "bench" / name, HERE / "ptx" / name) if p.is_file()), HERE / name)


def digest(path):
    if not path.is_file():
        return "none"
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()[:16]


def medians(text):
    """{run: median ms or 'FAILED ...'} of a card.py result file."""
    found = {}
    for line in text.splitlines():
        m = re.match(r"(\S+)\s+median\s+([\d.]+) ms", line)
        if m:
            found[m.group(1)] = float(m.group(2))
        m = re.match(r"(\S+)\s+(FAILED .*)", line)
        if m and m.group(1) not in found:
            found[m.group(1)] = m.group(2)
        if line.startswith("The runs of this file"):
            break
    return found


def said(value):
    return f"{value:7.3f} ms" if isinstance(value, float) else str(value if value is not None else "not run")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", default="")
    ap.add_argument("--weights", default=str(HERE / "model_dwconv.fp16"))
    ap.add_argument("--quick", action="store_true", help="no tuner, short lists")
    ap.add_argument("--steps", default="", help="comma list of " + ", ".join(STEPS))
    ap.add_argument("--sizes", default="", help="other sizes for the step sizes, e.g. 1280x720,2560x1440,3840x2160")
    ap.add_argument("--frames", type=int, default=200, help="frames per run at 1920x1080 (half as many at the other sizes)")
    ap.add_argument("--out", default="card_test_result.txt")
    a = ap.parse_args()
    steps = a.steps.split(",") if a.steps else list(QUICK if a.quick else STEPS)
    if not a.sizes and not a.steps:
        steps.remove("sizes")                               # 1920x1080 only, unless other sizes are asked for
    for s in steps:
        if s not in STEPS:
            sys.exit(f"unknown step {s}: {', '.join(STEPS)}")
    dll = Path(a.dll) if a.dll else next((p for p in (HERE / "compact-nr.dll", HERE / "compact_nr.dll", HERE / "compact_nr_sm75.dll", HERE.parent / "mods" / "compact-nr.dll") if p.is_file()), HERE / "compact-nr.dll")
    weights = Path(a.weights)
    if not dll.is_file():
        sys.exit(f"{dll.name} is not here: put the engine's DLL next to this script (or in ..\\mods), or name it with --dll")
    try:
        cu = cudrv.Cuda(context=False)
    except Exception as e:
        sys.exit(f"no NVIDIA card can be read through the display driver ({type(e).__name__}: {e})")
    fp16 = cu.sm < 89 or "sm75" in dll.name.lower()         # the path the engine takes by itself on this card
    int8 = 80 <= cu.sm < 89 and "sm75" not in dll.name.lower()   # the image and the card that run stages on INT8 (NR_INT8)
    turing = fp16 and (cu.sm < 80 or "sm75" in dll.name.lower())   # the image that runs the kernels the pack has variants of
    fp8_weights = weights.with_name("model_fp8.fp16")
    work = Path(a.out).resolve().parent
    began = time.time()
    smi = cudrv.smi("name,driver_version,memory.total,temperature.gpu,power.limit,clocks.max.graphics")
    head = [f"card_test.py, {time.strftime('%Y-%m-%d %H:%M')}, steps {','.join(steps)}{' (--quick)' if a.quick else ''}",
            f"card: {cu.describe()}",
            "nvidia-smi (name, driver, MiB, C, W limit, MHz max): " + (", ".join(smi) if smi else "not available"),
            f"path the engine takes on this card: {'V2, FP16 with INT8 products' if int8 else 'V2, FP16' if fp16 else 'V1, FP8 (FP16 accumulation)'}",
            f"engine: {dll.name}, {dll.stat().st_size} bytes, SHA-256 {digest(dll)}",
            ("weights: the model inside the DLL" if not weights.is_file() else f"weights: {weights.name} {digest(weights)}, .qcal {digest(Path(str(weights) + '.qcal'))}, .gcal {digest(Path(str(weights) + '.gcal'))}, .i8cal {digest(Path(str(weights) + '.i8cal'))}")
            + (f"; {fp8_weights.name} {digest(fp8_weights)}, .qcal {digest(Path(str(fp8_weights) + '.qcal'))}" if fp8_weights.is_file() else ""),
            f"system: {platform.system()} {platform.release()} {platform.version()}, Python {platform.python_version()}"]
    print("\n".join(head), flush=True)

    parts, ended = {}, {}                                   # step -> [(title, file)], step -> how it ended
    def run(step, title, command, out):
        out = work / out
        if out.is_file():
            out.unlink()                                    # an older run's file is not this run's result
        print(f"\n######## {step}: {title}", flush=True)
        t = time.time()
        code = subprocess.run([sys.executable, *map(str, command)]).returncode
        ended.setdefault(step, []).append(f"{title}: exit {code}, {time.time() - t:.0f} s")
        parts.setdefault(step, []).append((title, out))
        return code

    common = ["--dll", dll, "--weights", weights]
    short = ["default", "small"] + ([] if fp16 else ["fp16"])
    stopped = False
    try:
        for step in steps:
            if step == "selftest":
                run(step, "selftest.py", [script("selftest.py"), *common, "--runs", "default" if a.quick else "default,half,small,chain",
                                          "--out", work / "selftest_result.txt"], "selftest_result.txt")
            elif step == "frame":
                if a.quick:
                    runs = short + (["builtin", "ptx12", "nodes", "nodes12"] if turing else ["allfp16", "nodes", "nodesfp16"] if int8 else ["nodes"])
                elif fp16:
                    runs = card.default_runs(True, int8).split(",")
                else:
                    runs = ["default", "small", "half", "fp16", "nodes"]
                run(step, "card.py 1920x1080", [script("card.py"), *common, "--runs", ",".join(runs), "--frames", a.frames,
                                                "--out", work / "card_result.txt"], "card_result.txt")
            elif step == "sizes":
                for size in filter(None, a.sizes.split(",")):
                    run(step, f"card.py {size}", [script("card.py"), *common, "--size", size, "--runs", ",".join(short),
                                                  "--frames", max(40, a.frames // 2), "--out", work / f"card_{size}.txt"], f"card_{size}.txt")
            elif step == "fp8weights":
                if fp16 or not fp8_weights.is_file():
                    ended[step] = ["not run: " + ("the card runs the FP16 path" if fp16 else f"{fp8_weights.name} is not in the folder")]
                    continue
                run(step, f"card.py 1920x1080, {fp8_weights.name}", [script("card.py"), "--dll", dll, "--weights", fp8_weights,
                    "--runs", "default,small", "--frames", a.frames, "--out", work / "card_fp8weights.txt"], "card_fp8weights.txt")
            elif step == "tune":
                # The pack's variants are sm_75 kernels (m16n8k8), which only the RTX 20 image runs (NR_PTX, native/engine.cu
                # ptx_pick): on every other card only the engine's own switches are searched.
                run(step, "tune_card.py", [script("tune_card.py"), *common, *([] if turing else ["--skip", "kernels"])], "tune_result.txt")
                made = script("tune_card.py").parent / "tune_result.txt"   # tune_card.py writes beside itself
                if made.is_file() and made.resolve() != (work / "tune_result.txt").resolve():
                    (work / "tune_result.txt").write_bytes(made.read_bytes())
            elif step == "tuned":
                if not (dll.parent / "compact_nr.plan").is_file():
                    ended[step] = ["not run: there is no compact_nr.plan beside the DLL (the tuner found nothing, or did not run)"]
                    continue
                runs = "default,tuned" + (",ptx7,ptx7tuned" if turing else "")
                run(step, "card.py 1920x1080, with the plan", [script("card.py"), *common, "--runs", runs, "--frames", a.frames,
                                                               "--out", work / "card_tuned.txt"], "card_tuned.txt")
    except KeyboardInterrupt:
        stopped = True
        print("\nstopped: writing what was done", flush=True)

    read = lambda f: f.read_text(encoding="utf-8", errors="replace") if f.is_file() else ""
    summary = ["", "=" * 100, "SUMMARY" + (" (the test was stopped before its end)" if stopped else ""), "=" * 100]
    for step in steps:
        for line in ended.get(step, ["not reached"]):
            summary.append(f"{step:10s} {line}")
    for title, f in parts.get("selftest", []):
        text = read(f)
        if "Verdicts:" in text:
            summary += ["", "Self-test:"] + ["  " + l for l in text.split("Verdicts:")[1].split("\n====")[0].strip().splitlines()]
    times = [(title, medians(read(f))) for step in ("frame", "sizes", "fp8weights") for title, f in parts.get(step, [])]
    if times:
        summary += ["", "Frame time on the card, median, a fresh process per setting (default: the engine as a game gets it; small: NR_PADDING=small"
                    + ("" if fp16 else "; fp16: the FP16 path on this card") + "):"]
        for title, m in times:
            summary.append(f"  {title[8:]:32s} " + "   ".join(f"{k} {said(m.get(k))}" for k in short if k in m or k == "default")
                           + (f"   again {said(m['again'])}" if "again" in m else ""))
    for title, f in parts.get("frame", []):
        m = medians(read(f))
        rest = [(k, v) for k, v in m.items() if k not in ("default", "small", "fp16", "again", "warm-up")]
        base = m.get("default")
        if rest and isinstance(base, float):
            summary += ["", "The other settings at 1920x1080, against default (a negative number is faster):"]
            summary += [f"  {k:10s} {said(v)}" + (f"   {v - base:+.3f} ms" if isinstance(v, float) else "") for k, v in rest]
    tune = read(work / "tune_result.txt") if "tune" in parts else ""
    if tune:
        plan = tune.rsplit("compact_nr.plan\n" + "=" * 100, 1)[-1].strip().splitlines()
        summary += ["", "The plan the tuner wrote:"] + ["  " + l for l in plan]
    for title, f in parts.get("tuned", []):
        m = medians(read(f))
        summary += ["", "With the plan, 1920x1080 (card.py, fresh processes; the tuner's own paired numbers are in its part below):"]
        for base, with_plan in (("default", "tuned"), ("ptx7", "ptx7tuned")):
            if base in m:
                b, t = m.get(base), m.get(with_plan)
                summary.append(f"  {base} {said(b)}   {with_plan} {said(t)}"
                               + (f"   {t - b:+.3f} ms" if isinstance(b, float) and isinstance(t, float) else ""))
        if "again" in m:
            summary.append(f"  default again {said(m['again'])}")
    summary.append(f"\nThe whole test took {(time.time() - began) / 60:.1f} minutes.")
    body = []
    for step in steps:
        for title, f in parts.get(step, []):
            body += ["", "=" * 100, f"{step}: {title} ({f.name})", "=" * 100, read(f).rstrip() or "(the step wrote no file)"]
    text = cudrv.scrub("\n".join(head + summary + body) + "\n", [HERE, work, dll.resolve().parent, weights.resolve().parent, Path.home()])
    Path(a.out).write_text(text, encoding="utf-8")
    print("\n".join(summary))
    print(f"\nWritten: {a.out}. Please send this one file back.")


if __name__ == "__main__":
    main()
