"""Tune this card: one command for a tester. Python's standard library and the display driver only.

usage:  python tune_card.py [--full] [--dll compact_nr_sm75.dll] [--weights model_dwconv.fp16] [--skip engine|kernels]

Put in one folder: this file, tune_engine.py, tune_ptx.py, cudrv.py, pack.zip, the engine's DLL (compact_nr_sm75.dll
for an RTX 20, compact_nr.dll for an RTX 30 and newer) and the weights file. Close what else uses the graphics card,
plug a laptop in, and run it there. It takes some minutes (--full: every value of every switch) and can be stopped with
Ctrl+C and started again: both searches go on from what they have already measured.

It runs
  1. tune_engine.py   the engine's own tuning switches on the whole frame: writes compact_nr.plan when a setting beats
                      the defaults on data that did not select it; else none, which is a result too
  2. tune_ptx.py      nr-dropin's kernels, family by family: writes the kernel choices (ptx.plan)
and joins what they wrote into tune_result.txt in this folder and compact_nr.plan beside the DLL. Send back tune_result.txt, also
when something failed: the failure is what we need to see. It holds no folder name and no user name.
To use the plan: leave compact_nr.plan beside the engine's DLL (NR_PLAN=0 turns it off). When a finished search finds
none, a compact_nr.plan of an earlier run of these tools is taken away from there.
"""
import argparse, json, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dll", default="")
    ap.add_argument("--weights", default=str(HERE / "model_dwconv.fp16"))
    ap.add_argument("--size", default="1920x1080")
    ap.add_argument("--full", action="store_true", help="every value of every switch, longer timings of the kernels")
    ap.add_argument("--skip", default="", choices=("", "engine", "kernels"))
    ap.add_argument("--wrap", default="")
    a = ap.parse_args()
    dll = Path(a.dll) if a.dll else next((p for p in (HERE / "compact_nr_sm75.dll", HERE / "compact_nr.dll", HERE / "compact-nr.dll") if p.is_file()), None)
    parts = [f"tune_card.py, {time.strftime('%Y-%m-%d %H:%M')}"]
    wrap = ["--wrap", a.wrap] if a.wrap else []
    engine_out, ptx_out = HERE / "engine_tune", HERE / "ptx_tune"
    searched = False
    if a.skip != "engine":
        if dll and dll.is_file():                           # no weights file: the model inside the DLL
            how = [] if a.full else ["--quick"]
            r = subprocess.run([sys.executable, str(HERE / "tune_engine.py"), "--dll", str(dll), "--weights", a.weights, "--size", a.size,
                                *how, "--out", str(engine_out), *wrap])
            parts.append(f"tune_engine.py ended with {r.returncode}")
            try:
                searched = r.returncode == 0 and json.loads((engine_out / "engine_plan.json").read_text(encoding="utf-8"))["state"] == "complete"
            except (OSError, ValueError, KeyError):
                pass
        else:
            parts.append("tune_engine.py not run: the engine's DLL is not in this folder")
    if a.skip != "kernels":
        if (HERE / "pack.zip").is_file() or (HERE / "pack").is_dir():
            r = subprocess.run([sys.executable, str(next((p for p in (HERE / "tune_ptx.py", HERE / "ptx" / "tune_ptx.py") if p.is_file()), HERE / "tune_ptx.py")), "--seconds", "25" if a.full else "8", "--out", str(ptx_out), *wrap])
            parts.append(f"tune_ptx.py ended with {r.returncode}")
        else:
            parts.append("tune_ptx.py not run: pack.zip is not in this folder")
    # one plan file: the engine's switches (under their size), then the kernel choices, which hold for every size
    notes = ("card", "sms", "driver", "date", "build")
    plan = (engine_out / "compact_nr.plan").read_text(encoding="utf-8").splitlines() if (engine_out / "compact_nr.plan").is_file() else []
    if (ptx_out / "ptx.plan").is_file():
        lines = (ptx_out / "ptx.plan").read_text(encoding="utf-8").splitlines()
        if plan:
            lines = ["[*]"] + [l for l in lines if l.split("=")[0].strip() not in notes]
        plan += lines
    # beside the DLL, where the engine looks for it (the DLL may lie in another folder than this script)
    beside = (dll.resolve().parent if dll and dll.is_file() else HERE) / "compact_nr.plan"
    if plan:
        beside.write_text("\n".join(plan) + "\n", encoding="utf-8")
    elif not a.skip and searched and beside.is_file() and beside.read_text(encoding="utf-8", errors="replace").startswith(("# found by tune_", "# kernel choices found by tune_")):
        beside.unlink()
    for f in (engine_out / "engine_tune_result.txt", ptx_out / "ptx_tune_result.txt"):
        parts += ["", "=" * 100, f.name, "=" * 100, f.read_text(encoding="utf-8") if f.is_file() else "(not written)"]
    parts += ["", "=" * 100, "compact_nr.plan", "=" * 100] + (plan or ["(none)"])
    (HERE / "tune_result.txt").write_text("\n".join(parts) + "\n", encoding="utf-8")
    print("\nWritten: tune_result.txt (please send this file back)" + (" and compact_nr.plan." if plan else ". No plan: the defaults stay."))


if __name__ == "__main__":
    main()
