"""Offline instruction autotuning for the December 23 SM75 Vulkan test host."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
from statistics import median
import subprocess
import time
from tempfile import TemporaryDirectory

from frag_gemm import make_frag_gemm
from ptxgen import KernelConfig
from row_f16 import make_dw_project_f16, make_ffn_row
from v2_f16 import make_ffn_c32_v2
from v2_lr import make_dwblk_lr

MODES = ("plain", "res", "silu", "part")
GEMM = {m: f"gemm_frag_f16_k8_128x64_staged{'' if m == 'plain' else '_' + m}_ptx" for m in MODES}
# Retain the original probes and cross the inner-loop schedule with warp shape
# and memory source. Each block still computes 128x64 with 256 threads.
CONFIGS = {
    "staged-r72": dict(max_regs=72),
    "staged-r80": dict(max_regs=80),
    "staged-a-ca": dict(a_cache="ca"),
    "staged-b-cg": dict(b_cache="cg"),
    "staged-early-a": dict(prefetch_a=True, max_regs=80),
    "direct-u1": dict(staged=False, max_regs=72),
}
for staged in (True, False):
    for mr, nc in ((1, 2), (2, 1)):
        for group in (1, 2, 4):
            if (mr, group) == (1, 1):
                continue  # covered by the original probes
            source = "staged" if staged else "direct"
            CONFIGS[f"{source}-m{mr}-g{group}"] = dict(staged=staged, mr=mr, nc=nc,
                                                      b_group=group, max_regs=80 if mr == 2 else 72)
CONFIGS.update({
    "early-a-g2-r80": dict(prefetch_a=True, b_group=2, max_regs=80),
    "early-a-g2-r96": dict(prefetch_a=True, b_group=2, max_regs=96),
    "direct-g2-r64": dict(staged=False, b_group=2, max_regs=64),
    "direct-g2-r80": dict(staged=False, b_group=2, max_regs=80),
})
for regs in (64, 72, 80):
    CONFIGS[f"direct-u2-r{regs}"] = dict(staged=False, unroll=2, max_regs=regs)


CFG75 = KernelConfig(target="sm_75")
C32 = {
    "ffn_std": "ffn_c32_std_f16_k8_ptx",
    "ffn_lift": "ffn_c32_lift_folded_lr_f16_k8_ptx",
    "ffn_up": "ffn_c32_up_lr_f16_k8_ptx",
    **{f"dw_{mode}": f"dwblk_c32_{mode}_lr_f16_k8_ptx" for mode in ("std", "avg", "head")},
}
# (channels, extra projection columns, upsampling). Launch dimensions stay fixed.
ROW_FFNS = {
    "c64": (64, 0, False), "c64_value": (64, 64, False), "c64_up": (64, 0, True),
    "c128_qkv": (128, 384, False), "c128_value": (128, 128, False), "c128_up_qkv": (128, 384, True),
}
PROJECTIONS = {"project64": 64, "project128": 128}
ROWS = {**{m: f"ffn_row_{m}_f16_k8_ptx" for m in ROW_FFNS},
        **{m: f"dw_project_c{c}_f16_k8_ptx" for m, c in PROJECTIONS.items()}}
ENTRIES = {**GEMM, **C32, **ROWS}

# Group disjoint kernels for measurement. Selection is independent by shape.
def block_recipes():
    for regs in (64, 80):
        for unroll in (False, True):
            for early in (False, True):
                name = f"block-r{regs}-u{int(unroll)}-e{int(early)}"
                dw = dict(max_regs=regs, unroll_x=unroll, early_residual=early, reuse_gain=early or unroll)
                ffn = dict(max_regs=regs, hold_gains=not early, prefetch_w2=unroll)
                row = dict(max_regs=96 if regs == 64 else 128, weight_cache="ca" if unroll else "nc")
                yield name, {
                    "dw": dw, "ffn": ffn,
                    "up": dict(ffn, paired_xy=True, hold_gains="skip" if early else not unroll),
                    "row": dict(row, reload_residual=early, paired_xy=early),
                    "project": dict(row, tap_group=3 if early else 1),
                }


def generate_kernel(mode, recipe):
    if mode in GEMM:
        return make_frag_gemm(CFG75, mode=mode, **recipe["gemm"])
    if mode in C32:
        group, variant = mode.split("_")
        if group == "dw":
            return make_dwblk_lr(variant, **recipe["dw"])
        return make_ffn_c32_v2(CFG75, variant, 8, folded=variant == "lift",
                               **recipe["up" if variant == "up" else "ffn"])
    if mode in ROW_FFNS:
        channels, n2, up = ROW_FFNS[mode]
        return make_ffn_row(CFG75, C=channels, n2=n2, up=up, **recipe["row"])
    return make_dw_project_f16(CFG75, C=PROJECTIONS[mode], rounds=4, warps=4, **recipe["project"])


def invoke(cmd, env=None):
    return subprocess.run([str(x) for x in cmd], env=env, text=True, errors="replace",
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=150)


def expect(ok, message):
    if not ok:
        raise RuntimeError(message)


def thermal_state():
    # NVIDIA's counters also catch throttling that ended before the host exited.
    fields = ("temperature.gpu,clocks_event_reasons_counters.hw_thermal_slowdown,"
              "clocks_event_reasons_counters.sw_thermal_slowdown")
    r = invoke(["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"])
    if r.returncode:
        r = invoke(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"])
    rows = [line.split(",") for line in r.stdout.splitlines() if line.split(",")[0].strip().isdigit()]
    return (max((int(row[0]) for row in rows), default=None),
            sum(int(v) for row in rows for v in row[1:] if v.strip().isdigit()))


def cool_gpu():
    temp, count = thermal_state()
    if temp is not None and temp >= 70:
        print(f"GPU at {temp} C, cooling before measurement.", flush=True)
        deadline = time.monotonic() + 60
        while temp is not None and temp > 64:
            if time.monotonic() >= deadline:
                raise TimeoutError("GPU did not cool down for a stable measurement")
            time.sleep(2)
            temp, count = thermal_state()
    return temp, count


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def plan_hashes(folder):
    return {p.name: digest(p) for p in folder.iterdir() if p.name == "shapes.txt" or p.suffix == ".ptx"}


def generate(path, modes, options):
    path.mkdir()
    stats = {}
    for mode in modes:
        entry = ENTRIES[mode]
        symbol, source = generate_kernel(mode, options)
        ptx = path / (entry + ".ptx")
        ptx.write_bytes(source.replace(symbol, entry).encode())
        result = invoke(["ptxas", "-arch=sm_75", "-v", ptx, "-o", path / (entry+".cubin")])
        (path / (entry+".ptxas.log")).write_text(result.stdout, encoding="utf-8")
        expect(result.returncode == 0, f"Assembly failed for {ptx}")
        spill = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", result.stdout)
        regs = re.search(r"Used (\d+) registers", result.stdout)
        stats[mode] = dict(cubin_sha256=digest(path / (entry+".cubin")),
                           registers=int(regs[1]) if regs else None,
                           spill_store_bytes=int(spill[1]) if spill else None,
                           spill_load_bytes=int(spill[2]) if spill else None)
    return stats


def select_shapes(ranked, candidates, plan, report):
    # Estimate clock drift from kernels outside the search. Require a saving
    # in BOTH sweep orders so a single lucky dispatch cannot win a shape.
    baseline = ranked["baseline"]
    control = median(row["control_ms"] for row in baseline)
    selected, slots, routes = {}, {}, []
    plan.mkdir()
    with report.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["shape", "selected", "baseline_ms", "normalized_ms", "estimated_saving_ms"])
        for shape in sorted(baseline[0]["shapes"]):
            def timings(rows):
                return [r["shapes"][shape] * control / r["control_ms"] for r in rows]
            base = median(timings(baseline))
            best, fastest = "baseline", base
            for name, rows in ranked.items():
                if name == "baseline" or shape.split("|")[0] not in rows[0]["tested"]:
                    continue
                times = timings(rows)
                if max(times) < base - max(0.0005, 0.01 * base) and median(times) < fastest:
                    best, fastest = name, median(times)
            selected[shape] = best
            writer.writerow([shape, best, f"{base:.6f}", f"{fastest:.6f}", f"{base-fastest:.6f}"])
            if best == "baseline":
                continue
            entry, mnk, flags = shape.split("|")
            slot = slots.setdefault(best, len(slots) + 1)
            dest = plan / f"{entry}_{slot}.ptx"
            if not dest.exists():
                shutil.copyfile(candidates / best / (entry + ".ptx"), dest)
            routes.append(" ".join([entry, *mnk.split("x"), flags[1:], str(slot)]))
    (plan / "shapes.txt").write_text("\n".join(routes) + "\n", encoding="ascii")
    return selected


def paired_stats(text, iters):
    pairs = 2 * ((iters + 15) // 16)
    times = {(int(p), int(a), int(i)): float(v)
             for p, a, i, v in re.findall(r"^PAIR (\d+) ([01]) (\d+) ([\d.]+)$", text, re.M)}
    expect(len(times) == pairs * 16 and all(math.isfinite(v) and v > 0 for v in times.values()),
           "Missing comparison timings")
    # One observation per eight-frame block, with the same history and seeds.
    blocks = [[median(times[p, a, i] for i in range(8)) for a in (0, 1)] for p in range(pairs)]
    savings = [b - w for b, w in blocks]
    before, after = (median(b[a] for b in blocks) for a in (0, 1))
    wins = sum(x > 0 for x in savings)
    passed = (pairs >= 6 and wins * 3 >= pairs * 2 and median(savings) > before * 0.005
              and after < before * 0.995 and min(median(savings[::2]), median(savings[1::2])) > 0)
    return dict(network_ms_baseline=before, network_ms_candidate=after, paired_saving_ms=median(savings),
                wins=wins, pairs=pairs, blocks_ms=blocks, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--autotune", action="store_true")
    mode.add_argument("--benchmark-winner", type=Path)
    parser.add_argument("--host", type=Path, required=True, help="Development nr_step_e_test.exe")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset-inputs", type=Path, help="Folder with color_0.raw..7 and motion_0.raw..7")
    parser.add_argument("--out", type=Path, required=True, help="A new output directory")
    parser.add_argument("--small-padding", action="store_true")
    parser.add_argument("--warmup", type=int, default=25)
    parser.add_argument("--iters", type=int, default=70)
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 10 or (args.autotune and not args.dataset_inputs):
        parser.error("Use warmup >= 1 and iters >= 10. Autotuning requires --dataset-inputs.")
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    host = args.host.resolve()
    env = {k:v for k,v in os.environ.items() if not k.startswith(("NR_DROPIN_", "NR_SM75_", "NR_VK_", "NR_NAN_", "NR_INTEROP_"))}
    env.update(NR_DROPIN_WEIGHTS_DIR=str(args.weights.resolve()), NR_DROPIN_FORCE_PATH="ptx_v2_k8",
               NR_DROPIN_SETTINGS="none")
    if args.small_padding:
        env["NR_DROPIN_SMALL_PADDING"] = "1"
    gpu = invoke(["nvidia-smi", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"])
    expect(gpu.returncode == 0 and any(line.split(",")[1].strip() == "7.5"
           for line in gpu.stdout.splitlines() if line.count(",") == 2), "An SM75 GPU is required")
    key = dict(gpus=gpu.stdout.strip(), host_sha256=digest(host), weights_manifest_sha256=digest(args.weights / "manifest.json"),
               weights_sha256=digest(args.weights / "weights.bin"), width=1920, height=1080, small_padding=args.small_padding)

    def call(label, variant, params, profile=False):
        run_env = env.copy()
        if profile:
            run_env["NR_VK_PROFILE"] = "1"
        if variant:
            run_env["NR_SM75_AUTOTUNE_PTX_DIR"] = str(variant.resolve())
        timed = profile or params[0] in ("compare_kernels", "compare_gemms")
        log = args.out / f"{label}.log"
        for attempt in range(2):
            if timed:
                start, ticks = cool_gpu()
            r = invoke([host, *params], run_env)
            log.write_text(r.stdout, encoding="utf-8")
            if not timed or r.returncode:
                break
            end, new_ticks = thermal_state()
            with (args.out / "thermal.csv").open("a", newline="") as f:
                csv.writer(f).writerow([label, attempt, start, end, new_ticks - ticks])
            if new_ticks <= ticks:
                break
            print(f"Thermal throttling in {label}, discarding measurement.", flush=True)
            log.rename(args.out / f"{label}.throttled-{attempt}.log")
        else:
            raise RuntimeError(f"Repeated throttling in {label}")
        expected = {p.stem for p in variant.glob("*.ptx")} if variant else set()
        actual = set(re.findall(r"SM75_AUTOTUNE loaded (\w+)", r.stdout))
        expect(r.returncode == 0 and re.search(r"(?:path|dispatch)=ptx_v2_k8\b", r.stdout) and expected == actual,
               f"{label} did not run the expected kernels. See {log}")
        if variant and (variant / "shapes.txt").exists():
            routes = [ln.split() for ln in (variant / "shapes.txt").read_text().splitlines() if ln.strip()]
            wanted = {f"{e}|{m}x{n}x{k}|f{s}" for e, m, n, k, s, slot in routes}
            seen = set(re.findall(r"SM75_AUTOTUNE dispatched (\S+)", r.stdout))
            expect(seen == wanted and len(wanted) == len(routes), f"Shape dispatch mismatch in {log}")
        return r.stdout

    def profile(label, variant=None):
        path = args.out / (label+".json")
        text = call(label, variant, ["profile", path, args.warmup, args.iters], True)
        net = re.search(r"PROFILE DONE .*?\bnet=(\d+\.\d+)", text)
        d = json.loads(path.read_text())
        expect(net and d["frames"] == args.iters, f"Missing GPU timings for {label}")
        shader = {m:d["by_shader"][e]["ms_per_frame"] for m,e in ENTRIES.items() if e in d["by_shader"]}
        control = sum(v["ms_per_frame"] for e, v in d["by_shader"].items() if e not in ENTRIES.values())
        shapes = {k:v["ms_per_frame"] for k,v in d["by_shape"].items() if k.split("|")[0] in ENTRIES.values()}
        expect(control > 0 and shapes and min(shapes.values()) > 0, f"Invalid timings for {label}")
        tested = sorted(p.stem for p in variant.glob("*.ptx")) if variant else []
        row = dict(network_ms=float(net[1]), kernel_ms=shader, shapes=shapes, tested=tested, control_ms=control)
        totals = [sum(shader.get(m, 0) for m in group) for group in (GEMM, C32, ROWS)]
        print(f"{label}  {net[1]} ms  GEMM {totals[0]:.3f}  C32 {totals[1]:.3f}  rows {totals[2]:.3f}", flush=True)
        return row

    (args.out / "thermal.csv").write_text("run,attempt,start_c,end_c,thermal_counter_delta_us\n")
    raw = args.out / "validation-inputs"
    if args.dataset_inputs:
        raw.mkdir()
        for i in range(8):
            for prefix, suffix in (("color", "rgba"), ("motion", "f16")):
                src = args.dataset_inputs / f"{prefix}_{i}.raw"
                expect(src.stat().st_size == 1920*1080*4, f"Unexpected frame size in {src}")
                name = "mvec" if prefix == "motion" else prefix
                shutil.copyfile(src, raw / f"{name}_{i:04}.{suffix}")

    def compare(variant, command="compare_kernels"):
        iters = max(96, args.iters)
        text = call("paired", variant, [command, raw, args.warmup, iters])
        stats = paired_stats(text, iters)
        print(f"Real frames: {stats['network_ms_baseline']:.4f} -> {stats['network_ms_candidate']:.4f} ms, "
              f"median paired saving {stats['paired_saving_ms']:.4f} ms, "
              f"won {stats['wins']}/{stats['pairs']} blocks.", flush=True)
        (args.out / "paired.json").write_text(json.dumps(stats, indent=2))
        return stats

    if args.benchmark_winner:
        data = json.loads((args.benchmark_winner / "summary.json").read_text())
        expect(data["key"] == key, "Incompatible GPU, driver, host, weights or padding")
        if not data["published"]:
            profile("baseline")
            print("This sweep retained the embedded PTX.")
            return
        winner = args.benchmark_winner / "winner"
        expect(plan_hashes(winner) == data["winner_sha256"], "Winner files missing or changed")
        if args.dataset_inputs:
            # Earlier GEMM-only hosts expose the same paired harness under its old name.
            legacy = "gemm_ms" in data["by_candidate"]["baseline"][0]
            compare(winner, "compare_gemms" if legacy else "compare_kernels")
        else:
            profile("baseline")
            profile("winner", winner)
        return

    def render(label, variant=None):
        with TemporaryDirectory(dir=args.out) as directory:
            call(label, variant, ["dump", raw, directory, 0, 8, 1.0, 12345])
            hashes = []
            for i in range(8):
                im = (Path(directory) / f"vk_out_{i:04}.rgba").read_bytes()
                expect(len(im) == 1920*1080*4 and any(any(im[c::4]) for c in range(3)),
                       f"Black or missing output in {label}")
                hashes.append(hashlib.sha256(im).hexdigest())
            return hashes

    reference = render("reference")
    baseline = [profile("baseline_start")]
    configs, rejected, scores, assembler = {}, {}, {}, {}
    seen_code, duplicates = {}, {}
    # The direct loop decrements kPer by 32 * unroll and has no tail path.
    # Never launch a whole-entry trial if any dispatch would miss zero.
    k_steps = []
    for shape in baseline[0]["shapes"]:
        entry, mnk, split = shape.split("|")
        if entry not in GEMM.values():
            continue
        k, splits = int(mnk.split("x")[-1]), int(split[1:])
        k_steps.append(((k // splits + 31) // 32) if splits != 1 else k // 32)
    candidates = args.out / "candidates"
    candidates.mkdir()
    failures = (RuntimeError, OSError, KeyError, ValueError, subprocess.TimeoutExpired)
    recipes = dict(block_recipes())
    for name, changes in CONFIGS.items():
        options = dict(staged=True, unroll=1, max_regs=64)
        options.update(changes)
        recipes[name] = {"gemm": options}
    for name, options in recipes.items():
        path = candidates / name
        modes = [m for m in baseline[0]["kernel_ms"] if (m in GEMM) == ("gemm" in options)]
        if not modes:
            continue
        if "gemm" in options and any(steps % options["gemm"]["unroll"] for steps in k_steps):
            rejected[name] = "K per split is incompatible with unroll"
            continue
        configs[name] = options
        try:
            assembler[name] = generate(path, modes, options)
            code = tuple(assembler[name][m]["cubin_sha256"] for m in modes)
            if code in seen_code:
                duplicates[name] = seen_code[code]
                continue
            expect(render("check_"+name, path) == reference, "Different real-frame pixels")
            scores[name] = [profile("profile_"+name, path)]
            seen_code[code] = name
        except failures as err:
            rejected[name] = str(err)
            print("Rejected", name, err, flush=True)

    baseline.append(profile("baseline_middle"))
    for name in reversed(list(scores)):
        try:
            rows = scores[name]
            rows.append(profile("repeat_"+name, candidates / name))
            expect(all(row["shapes"].keys() == baseline[0]["shapes"].keys() for row in rows),
                   "Different dispatch shapes")
        except failures as err:
            rejected[name] = str(err)
            del scores[name]
    baseline.append(profile("baseline_end"))
    controls = [row["control_ms"] for row in baseline]
    expect(max(controls) < 1.08 * min(controls), "Untuned kernels drifted by over 8%, repeat on an idle GPU")
    ranked = {"baseline":baseline, **scores}
    plan = args.out / "trial"
    selected = select_shapes(ranked, candidates, plan, args.out / "shape_candidates.csv")
    changed = sum(name != "baseline" for name in selected.values())
    print(f"Selected {changed}/{len(selected)} shape overrides.", flush=True)
    verified, comparison = False, {}
    if changed:
        try:
            verified = render("check_winner", plan) == reference
            expect(verified, "Combined plan changed output")
            comparison = compare(plan)
        except failures as err:
            rejected["combined"] = str(err)
    keep = verified and comparison.get("passed", False)
    if keep:
        plan.rename(args.out / "winner")
    result = dict(key=key, configurations=configs, rejected=rejected, duplicates=duplicates, ptxas=assembler, by_candidate=ranked,
                  selected=selected, winner_verified=verified, published=keep,
                  winner_sha256=plan_hashes(args.out / "winner") if keep else {},
                  reference_frame_sha256=reference, **comparison)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Winner saved: {keep}. Rejections: {rejected}", flush=True)
    expect(scores and (not changed or comparison), "No valid measurements, see summary.json")


if __name__ == "__main__":
    main()
