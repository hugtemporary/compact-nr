"""nr_set_params against the same settings written in the weight file (what tools/params/sweep.py runs), FP16 and FP8.

    python tools/params/live_check.py native/out/<dll> [--base native/out/<older dll>]

Per setting: the live engine against the patched file, two frames (a still, then one with history); and the live engine
switched to the setting from another one while running against one that had it from the start. Then: no call, a call
with null, and a change taken back must equal the base DLL bit for bit.
"""
import argparse
import ctypes as C
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep as S  # noqa: E402

G = dict(main=0.85, full_skip=1.3, skip_fine=0.7, structure=0.5, noise=0.5)
SETTINGS = {"tone 0": dict(tone=0), "style 6": dict(style=6), "mask off, struct 0.5": dict(mask=0, structure=0.5), "skin 2": dict(skin=2),
            "noise 0": dict(noise=0), "noise 2": dict(noise=2), "blend 0.5": dict(blend=0.5), "blend 1.3": dict(blend=1.3), "deep 1.5": dict(skip_deep=1.5),
            "E": G, "H": dict(G, main=0.7, tone=0.5), "extremes": dict(style=10, tone=2, structure=2, skin=2, noise=2, full_skip=2, main=2, skip_fine=2)}


class Params(C.Structure):
    _fields_ = [("size", C.c_uint32), ("auto_mask", C.c_uint32)] + [(n, C.c_float) for n in
                "style tone structure skin noise blend main_gain full_skip".split()] + [("skip", C.c_float * 5)]


def params(v):
    v = S.settings(v)
    return Params(C.sizeof(Params), int(v["mask"]), v["style"], v["tone"], v["structure"], v["skin"], v["noise"], v["blend"], v["main"], v["full_skip"],
                  (C.c_float * 5)(v["skip_fine"], v["skip_fine"], v["skip_deep"], v["skip_deep"], v["skip_deep"]))


def worker(job):
    import smoke
    nr, cu, ok = smoke.native(Path(job["dll"])), smoke.cuda(), smoke.check
    live = hasattr(nr, "nr_set_params")
    if live:
        nr.nr_set_params.argtypes, nr.nr_set_params.restype = [C.c_void_p, C.c_void_p], C.c_int
    device, context = C.c_int(), smoke.P()
    ok(cu.cuInit(0)); ok(cu.cuDeviceGet(C.byref(device), 0)); ok(cu.cuDevicePrimaryCtxRetain(C.byref(context), device)); ok(cu.cuCtxSetCurrent(context))

    def upload(a):
        p = smoke.U64()
        ok(cu.cuMemAlloc_v2(C.byref(p), a.nbytes)); ok(cu.cuMemcpyHtoD_v2(p, a.ctypes.data, a.nbytes))
        return p
    before, now, motion = [upload(a) for a in S.load_scene(109500)]
    target, picture = smoke.U64(), np.empty((S.H, S.W, 4), np.uint8)
    ok(cu.cuMemAlloc_v2(C.byref(target), picture.nbytes))
    original = str(S.ROOT / "native/out/model_dwconv.fp16")

    class Engine:
        def __init__(self, weights=original):
            self.p = smoke.P()
            if nr.nr_create(str(weights), 0, S.W, S.H, C.byref(self.p)):
                raise RuntimeError(nr.nr_error().decode())

        def set(self, change):
            if nr.nr_set_params(self.p, None if change is None else C.byref(params(change))):
                raise RuntimeError(nr.nr_error().decode())

        def frame(self, history):
            f = smoke.Frame(C.sizeof(smoke.Frame), smoke.NR_MOTION if history else smoke.NR_RESET, (now if history else before).value, target.value,
                            0, S.W * 4, S.W * 4, 0, 0, 0, 0.0, 0.0, 0.0)
            if history:
                f.motion_xy, f.motion_width, f.motion_height, f.motion_pitch = motion.value, S.W, S.H, S.W * 8
                f.motion_scale_x, f.motion_scale_y = 1 / 3840, 1 / 2160
            if nr.nr_enqueue(self.p, C.byref(f)):
                raise RuntimeError(nr.nr_error().decode())
            ok(cu.cuStreamSynchronize(nr.nr_stream(self.p)))
            ok(cu.cuMemcpyDtoH_v2(picture.ctypes.data, target, picture.nbytes))
            return picture[..., :3].copy()

        def close(self):
            nr.nr_destroy(self.p)

    out = {}
    e = Engine()
    out["plain"] = np.stack([e.frame(False), e.frame(True)])
    e.close()
    if job["live"]:
        e = Engine(); e.set(None); out["null"] = np.stack([e.frame(False), e.frame(True)]); e.close()
        weights = S.Weights(Path(original), Path(job["scratch"]) / "w.fp16")
        for i, (name, change) in enumerate(SETTINGS.items()):
            weights.apply(S.settings(change))
            e = Engine(weights.path); out[f"file{i}"] = np.stack([e.frame(False), e.frame(True)]); e.close()
            e = Engine(); e.set(change)
            live_frames = [e.frame(False), e.frame(True)]
            out[f"live{i}"] = np.stack(live_frames)
            again = e.frame(False)                                # frame 3, history reset
            e.close()
            e = Engine(); e.set(SETTINGS["extremes" if name != "extremes" else "H"]); e.frame(False); e.frame(True)
            e.set(change); out[f"switch{i}"] = np.stack([again, e.frame(False)]); e.close()
        e = Engine(); e.set(SETTINGS["extremes"]); e.frame(False); e.set({}); e.frame(True); out["back"] = e.frame(False); e.close()
        e = Engine(); e.frame(False); e.frame(True); out["third"] = e.frame(False); e.close()
        bad = params({}); bad.tone = float("nan")
        e = Engine(); assert nr.nr_set_params(e.p, C.byref(bad)) == 1, "a NaN must be refused"
        e.close()
    np.savez(job["out"], **out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dll", type=Path)
    parser.add_argument("--base", type=Path, default=S.ROOT / "native/out/compact_nr_before_params.dll")
    args = parser.parse_args()
    from replay import GpuLock
    failed, exact = False, None
    with tempfile.TemporaryDirectory(dir=os.environ.get("SWEEP_TMP"), ignore_cleanup_errors=True) as scratch:
        for path in ("FP16", "FP8"):
            env = {k: v for k, v in os.environ.items() if not k.startswith("NR_")}
            env.update(NR_LOG="0", NR_ALLOW_NEWER_SM="1", **({"NR_FP16": "1"} if path == "FP16" else dict(NR_QCAL=str(S.ROOT / "native/out/model_dwconv.fp16.qcal"),
                                                                                 NR_GLOBAL_CALIB=str(S.ROOT / "native/out/model_dwconv.fp16.gcal"))))
            got = {}
            with GpuLock():
                for name, dll in (("new", args.dll), ("base", args.base)):
                    job = dict(dll=str(dll.resolve()), scratch=scratch, live=name == "new", out=f"{scratch}/{name}.npz")
                    (Path(scratch) / "job.json").write_text(json.dumps(job))
                    subprocess.run([sys.executable, __file__, "--worker", f"{scratch}/job.json"], check=True, env=env)
                    got[name] = dict(np.load(job["out"]))
            new = got["new"]
            same = {"no call = base DLL": np.array_equal(new["plain"], got["base"]["plain"]), "null = no call": np.array_equal(new["null"], new["plain"]),
                    "changed and taken back = never changed": np.array_equal(new["back"], new["third"])}
            print(f"## {path}\n" + "\n".join(f"- {k}: {'identical' if v else 'DIFFERENT'}" for k, v in same.items()))
            print("| setting | live against file: MSE, max | FP8 error to FP16: live, file | effect of the setting (mean codes) | switched while running |\n|---|---|---|---|---|")
            failed |= not all(same.values())
            for i, name in enumerate(SETTINGS):
                d = new[f"live{i}"].astype(np.float32) - new[f"file{i}"]
                effect = np.abs(new[f"live{i}"].astype(np.float32) - new["plain"]).mean()
                switched = np.array_equal(*new[f"switch{i}"])
                error = [float(((new[f"{k}{i}"].astype(np.float32) - exact[f"live{i}"]) ** 2).mean() / 65025) if exact else 0.0 for k in ("live", "file")]
                # FP16: the same numbers but for the noise's rounding. FP8: the noise is rounded at another place, so the
                # two differ like two draws; what counts is that the live one is not further from FP16.
                failed |= not switched or (error[0] > 1.15 * error[1] + 1e-6 if exact else float((d * d).mean() / 65025) > 2e-6)
                print(f"| {name} | {(d * d).mean() / 65025:.1e}, {np.abs(d).max():.0f} | {f'{error[0]:.1e}, {error[1]:.1e}' if exact else '-'} | {effect:.2f} | {'identical' if switched else 'DIFFERENT'} |")
            exact = new
    print("RESULT", "FAIL" if failed else "PASS")
    sys.exit(failed)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--worker":
        worker(json.loads(Path(sys.argv[2]).read_text()))
    else:
        main()
