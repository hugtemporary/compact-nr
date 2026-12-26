"""The compute shaders of the Vulkan backend: templates in vulkan/shaders/ -> SPIR-V inside a C++ header.

    python vulkan/shaders.py [--out vulkan/out] [--glslang <glslang.exe>] [--spirv-val <spirv-val.exe>] [--only name]

A template is GLSL with compile-time loops, because no compiler on the way is sure to unroll them and an array of
matrix or row registers indexed by a loop variable ends in memory (DLSSNR-AMD measured it on two AMD compilers):

    @for i in 8 {          the lines up to the matching "@}" once per value; "a..b" gives a range
    @if EXPR {             kept when the expression holds; "@else" on a line of its own
    $name  ${expression}   a loop variable, a define of the variant, or a Python expression of them
    @include "file"        another template, expanded with the same names

VARIANTS lists every shader the engine can ask for: name, template, defines. Output: <out>/spv/<name>.spv and
<out>/shaders.inc (one array per shader and a table). Standard library only.
"""
import argparse, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def substitute(line, names):
    line = re.sub(r"\$\{([^}]*)\}", lambda m: str(eval(m.group(1), {"__builtins__": {}, "min": min, "max": max}, names)), line)
    return re.sub(r"\$([A-Za-z_]\w*)", lambda m: str(names[m.group(1)]), line)


def block(lines, at):
    """The index of the "@}" (and "@else") that belongs to the block opened on line at."""
    depth, other = 0, None
    for i in range(at, len(lines)):
        s = lines[i].strip()
        if s.startswith("@for") or s.startswith("@if"):
            depth += 1
        elif s == "@else" and depth == 1:
            other = i
        elif s == "@}":
            depth -= 1
            if not depth:
                return i, other
    raise SystemExit(f"unclosed block: {lines[at]}")


def expand(lines, names, folder):
    out, i = [], 0
    while i < len(lines):
        s = lines[i].strip()
        if s.startswith("@include"):
            text = (folder / s.split('"')[1]).read_text(encoding="utf-8").splitlines()
            out += expand(text, names, folder)
        elif s.startswith("@set "):
            name, value = s[5:].split("=", 1)
            names[name.strip()] = eval(substitute(value, names), {"__builtins__": {}}, names)
        elif s.startswith("@for"):
            end, _ = block(lines, i)
            m = re.match(r"@for (\w+) in (.+) \{$", s)
            span = substitute(m.group(2), names).split("..")
            span = [eval(x, {"__builtins__": {}}, names) for x in span]
            for value in range(*span):
                out += expand(lines[i + 1:end], dict(names, **{m.group(1): value}), folder)
            i = end
        elif s.startswith("@if"):
            end, other = block(lines, i)
            test = eval(re.match(r"@if (.+) \{$", s).group(1), {"__builtins__": {}}, names)
            body = lines[i + 1:other if other else end] if test else lines[other + 1:end] if other else []
            out += expand(body, names, folder)
            i = end
        else:
            out.append(substitute(lines[i], names))
        i += 1
    return out


def variants():
    v = []
    # Plain FP16: one row of activations (one pixel) per invocation, the weights uniform over the workgroup.
    for mode in ("FEAT", "FEATHALF", "POOL", "RAW", "MERGE", "MERGEG"):
        v.append((f"g_c32a_{mode.lower()}", "g_c32a.comp", dict(MODE=mode)))
    for out in ("BUF", "HEAD", "ONLY"):
        v.append((f"g_c32b_{out.lower()}", "g_c32b.comp", dict(OUT=out)))
    for name, src, end, nc, wide in (("raw_lin", "RAW", "LIN", 2, 0), ("raw_lin32", "RAW", "LIN", 1, 0), ("up_lin", "RAW", "LIN", 2, 0), ("raw_res", "RAW", "RES", 2, 0), ("raw_norm", "RAW", "NORM", 3, 0),
                                     ("wide_act", "RAW", "ACT", 2, 1), ("wide_res", "RAW", "RES", 2, 1), ("wide_norm", "RAW", "NORM", 3, 1),
                                     ("pool_lin", "POOL", "LIN", 2, 0), ("poolflat_lin", "POOLFLAT", "LIN", 2, 0), ("flat_tiled", "FLAT", "LIN", 2, 1)):
        v.append((f"g_gemm_{name}", "g_gemm.comp", dict(SRC=src, END=end, NC=nc, WIDE=wide)))
    v.append(("g_mlp_32", "g_mlp.comp", dict(OC=1)))
    v.append(("g_mlp_64", "g_mlp.comp", dict(OC=2)))
    v.append(("g_dw", "g_dw.comp", {}))
    v.append(("g_window", "g_window.comp", {}))
    v.append(("g_global", "g_global.comp", {}))
    v.append(("g_merge", "merge.comp", {}))
    v.append(("g_feat", "g_feat.comp", dict(HALF=0)))
    v.append(("g_feathalf", "g_feat.comp", dict(HALF=1)))
    v.append(("g_compose_half", "compose_half.comp", {}))
    # Cooperative matrices: 16 rows (one block of pixels) per workgroup of one subgroup. The families, by operand type, inner size
    # and accumulator (coop.glsl); the engine takes the one whose shape the driver lists, and falls back shader by shader.
    for prefix, t, kf, acc in (("m_", "f16", 16, "f16"), ("n_", "f16", 16, "f32"), ("e16_", "e4m3", 16, "f32"), ("q16_", "q16", 16, "f32"), ("e32_", "e4m3", 32, "f32")):
        base = dict(T=t, KF=kf, ACC=acc)
        for mode in ("POOL", "RAW", "MERGE", "MERGEG"):
            v.append((f"{prefix}c32a_{mode.lower()}", "c_c32a.comp", dict(base, MODE=mode)))
        for out in ("BUF", "HEAD", "ONLY"):
            v.append((f"{prefix}c32b_{out.lower()}", "c_c32b.comp", dict(base, OUT=out)))
        for name, src, end, nc in (("raw_lin", "RAW", "LIN", 4), ("raw_lin32", "RAW", "LIN", 2), ("up_lin", "RAW", "LIN", 4), ("raw_act", "RAW", "ACT", 4), ("raw_res", "RAW", "RES", 4), ("raw_norm", "RAW", "NORM", 6),
                                   ("pool_lin", "POOL", "LIN", 4), ("poolflat_lin", "POOLFLAT", "LIN", 4), ("flat_tiled", "FLAT", "LIN", 4)):
            # The products between the levels stay FP16 on the FP8 paths: their weights are not on the E4M3 grid (NATIVE N11).
            if t != "f16" and (src != "RAW" or name in ("raw_lin32", "up_lin")):
                continue
            v.append((f"{prefix}gemm_{name}", "c_gemm.comp", dict(base, SRC=src, END=end, NC=nc)))
        v.append((f"{prefix}mlp_32", "c_mlp.comp", dict(base, OC=1)))
        v.append((f"{prefix}mlp_64", "c_mlp.comp", dict(base, OC=2)))
        if kf == 16:
            v.append((f"{prefix}window", "c_window.comp", base))
            v.append((f"{prefix}global", "c_global.comp", base))
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "out")
    p.add_argument("--glslang", default="glslang")
    p.add_argument("--spirv-val")
    p.add_argument("--spirv-opt")
    p.add_argument("--only")
    a = p.parse_args()
    (a.out / "spv").mkdir(parents=True, exist_ok=True)
    (a.out / "glsl").mkdir(parents=True, exist_ok=True)
    folder = HERE / "shaders"

    def one(item):
        name, template, defines = item
        text = "\n".join(expand((folder / template).read_text(encoding="utf-8").splitlines(), dict(defines), folder)) + "\n"
        source, target = a.out / "glsl" / f"{name}.comp", a.out / "spv" / f"{name}.spv"
        if target.exists() and source.exists() and source.read_text(encoding="utf-8") == text:
            return name, ""
        target.unlink(missing_ok=True)
        source.write_text(text, encoding="utf-8")
        run = subprocess.run([a.glslang, "-V", "--target-env", "vulkan1.3", "--quiet", "-o", str(target), str(source)], capture_output=True, text=True)
        message = run.stdout + run.stderr if run.returncode else ""
        if not message and a.spirv_opt:
            run = subprocess.run([a.spirv_opt, "-O", "--target-env=vulkan1.3", str(target), "-o", str(target)], capture_output=True, text=True)
            message = run.stdout + run.stderr if run.returncode else ""
        if not message and a.spirv_val:
            run = subprocess.run([a.spirv_val, "--target-env", "vulkan1.3", str(target)], capture_output=True, text=True)
            message = run.stdout + run.stderr if run.returncode else ""
        if message:
            target.unlink(missing_ok=True)
        return name, message

    items = [v for v in variants() if not a.only or a.only in v[0]]
    with ThreadPoolExecutor(3) as pool:
        failed = [(n, m) for n, m in pool.map(one, items) if m]
    for name, message in failed:
        print(f"== {name}\n{message}")
    if failed:
        sys.exit(1)
    with open(a.out / "shaders.inc", "w", newline="\n") as f:
        f.write("// Written by vulkan/shaders.py. Do not edit.\n")
        names = [v[0] for v in variants()]
        for name in names:
            data = (a.out / "spv" / f"{name}.spv").read_bytes()
            words = [int.from_bytes(data[i:i + 4], "little") for i in range(0, len(data), 4)]
            f.write(f"static const uint32_t spv_{name}[] = {{\n")
            for i in range(0, len(words), 16):
                f.write(",".join(f"0x{w:x}" for w in words[i:i + 16]) + ",\n")
            f.write("};\n")
        f.write("struct ShaderText { const char* name; const uint32_t* code; size_t bytes; };\nstatic const ShaderText shader_table[] = {\n")
        for name in names:
            f.write(f'    {{"{name}", spv_{name}, sizeof(spv_{name})}},\n')
        f.write("};\n")
    print(f"{len(items)} shaders")


if __name__ == "__main__":
    main()
