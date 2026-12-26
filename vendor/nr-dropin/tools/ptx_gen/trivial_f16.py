"""Trivial FP16 elementwise scale smoke-test kernel (Step G item 1 skeleton).

Proves vkCreateCudaModuleNV + vkCmdCudaLaunchKernelNV + shader device address
buffers inside the Step E Vulkan command buffer, targeting sm_75 (Turing baseline)
and JIT-loading cleanly on sm_120 (consumer Blackwell).

Signature: trivial_scale_f16(u64 pIn, u64 pOut, u32 count, f32 scale)
Math: out[i] = float16(float32(in[i]) * scale)  (all sm_53+/sm_75 instructions)
"""
import argparse
from ptxgen import KernelConfig, Ptx


def generate(cfg: KernelConfig, threads: int = 256):
    name = "trivial_scale_f16"
    p = Ptx(target=cfg.target, version=cfg.version)
    params = [("u64", "pIn"), ("u64", "pOut"), ("u32", "count"), ("f32", "scale")]
    p.entry(name, params, shared_bytes=0, max_threads=threads)

    p_in = p.load_param_u64("pIn")
    p_out = p.load_param_u64("pOut")
    count = p.load_param_u32("count")
    scale = p.load_param_f32("scale")

    ctaid = p.special("ctaid.x")
    ntid = p.special("ntid.x")
    tid = p.special("tid.x")
    idx = p.mad32(ctaid, ntid, tid)

    ok = p.setp("lt.u32", idx, count)
    done = p.label("DONE")
    p.emit(f"@!{ok} bra {done};")

    off = p.widen(p.shl32(idx, 1))
    in_addr = p.add64(p_in, off)
    out_addr = p.add64(p_out, off)

    h_in = p.reg("b16")
    p.emit(f"ld.global.u16 {h_in}, [{in_addr}];")

    f_val = p.reg("f32")
    p.emit(f"cvt.f32.f16 {f_val}, {h_in};")
    p.emit(f"mul.rn.f32 {f_val}, {f_val}, {scale};")

    h_out = p.reg("b16")
    p.emit(f"cvt.rn.f16.f32 {h_out}, {f_val};")
    p.emit(f"st.global.u16 [{out_addr}], {h_out};")

    p.emit(f"{done}:")
    p.emit("ret;")
    return name, p.finish()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--target", default="sm_75")
    ap.add_argument("--version", default=None)
    ap.add_argument("--threads", type=int, default=256)
    args = ap.parse_args()
    cfg = KernelConfig(target=args.target, version=args.version)
    kname, text = generate(cfg, threads=args.threads)
    with open(args.out, "w", newline="\n", encoding="utf-8") as f:
        f.write(text)
    print(kname)
