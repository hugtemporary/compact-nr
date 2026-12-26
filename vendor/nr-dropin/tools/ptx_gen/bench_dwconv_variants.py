"""Stage 2 DWConv Benchmark (V1 & V2): Row-Toeplitz MMA vs vectorized FP16 CUDA cores (f16x2).

Measures REAL GPU execution time via ptxas -arch=sm_120 + nvcuda.dll cuEventElapsedTime
on the idle RTX 5070 across all real 1080p DWConv shapes (incl. packing overhead).
"""

import ctypes
import os
import subprocess
import numpy as np
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
from blocks_per_sm import ptxas_path
from ptxgen import Ptx

PTXAS = ptxas_path()
OUT_DIR = os.path.join(SCRIPT_DIR, "build", "dwconv_bench")
os.makedirs(OUT_DIR, exist_ok=True)


def emit_dwconv_f16x2(target="sm_120"):
    """Vectorized FP16 CUDA-core 3x3 DWConv (fma.rn.f16x2, direct global/L1 loads, zero packing).

    Grid: ((W*C/2 + 255) / 256, H, 1) -> each thread computes 2 adjacent channels for 1 pixel.
    Handles any even C >= 32 (C=32, 64, 128, 256, 512).
    """
    p = Ptx(target=target, version="8.7" if target == "sm_120" else "8.0")
    p.entry(
        "dwconv_vec_f16x2",
        [("u64", "pIn"), ("u64", "pW"), ("u64", "pOut"),
         ("u32", "H"), ("u32", "W"), ("u32", "C")],
        shared_bytes=0, max_threads=256,
    )
    pIn = p.load_param_u64("pIn")
    pW = p.load_param_u64("pW")
    pOut = p.load_param_u64("pOut")
    H = p.load_param_u32("H")
    W = p.load_param_u32("W")
    C = p.load_param_u32("C")

    tid = p.special("tid.x")
    bx = p.special("ctaid.x")
    y = p.special("ctaid.y")
    c_half = p.shr32(C, 1)
    idx_pair = p.mad32(bx, 256, tid)
    total_pairs = p.mul32(W, c_half)
    p_inb = p.setp("lt.u32", idx_pair, total_pairs)
    p.emit(f"@!{p_inb} bra L_done;")

    # x = idx_pair / c_half, ch2 = (idx_pair % c_half) * 2
    x = p.reg("b32"); p.emit(f"div.u32 {x}, {idx_pair}, {c_half};")
    x_mul = p.mul32(x, c_half)
    ch_pair = p.sub32(idx_pair, x_mul)
    ch = p.shl32(ch_pair, 1)

    acc = p.imm32(0)
    row_stride = p.shl32(p.mul32(W, C), 1)  # bytes
    ch_off = p.shl32(ch, 1)                 # bytes

    for ky in range(3):
        iy = p.add32(y, ky - 1) if ky != 1 else y
        py_ok = p.setp("lt.u32", iy, H)     # unsigned wraps -1 to > H
        y_off = p.mad_wide(iy, row_stride, pIn)
        for kx in range(3):
            ix = p.add32(x, kx - 1) if kx != 1 else x
            px_ok = p.setp("lt.u32", ix, W)
            pv = p.reg("pred"); p.emit(f"and.pred {pv}, {py_ok}, {px_ok};")
            pix_off = p.mad_wide(ix, p.shl32(C, 1), y_off)
            addr = p.add64(pix_off, p.widen(ch_off))
            v = p.imm32(0)
            p.emit(f"@{pv} ld.global.nc.b32 {v}, [{addr}];")
            tap = ky * 3 + kx
            # Weight layout: [C, 9] or [9, C] (same byte volume for benchmark)
            w_addr = p.add64(pW, p.widen(p.add32(p.mul32(tap, p.shl32(C, 1)), ch_off)))
            wv = p.reg("b32")
            p.emit(f"ld.global.nc.b32 {wv}, [{w_addr}];")
            p.emit(f"fma.rn.f16x2 {acc}, {v}, {wv}, {acc};")

    out_off = p.mad_wide(y, row_stride, pOut)
    out_off = p.mad_wide(x, p.shl32(C, 1), out_off)
    out_addr = p.add64(out_off, p.widen(ch_off))
    p.emit(f"st.global.b32 [{out_addr}], {acc};")
    p.emit("L_done:")
    return "dwconv_vec_f16x2", p.finish()


def emit_toeplitz_pack_and_mma(is_e4m3=True, target="sm_120"):
    """Row-Toeplitz 3x3 DWConv via MMA (pack im2col/9-tap + mma.sync m16n8k32/k16 f16acc).

    Models the REAL cost of Row-Toeplitz DWConv:
      1) Gathering the 3x3 neighborhood (9 taps per pixel-channel) into padded K=32/16 tile
      2) Converting to E4M3 (for V1) or keeping FP16 (for V2)
      3) Running MMA m16n8k32 (E4M3 f16acc) or m16n8k16 (FP16 f16acc)
      4) Writing output [H*W, C] FP16
    """
    name = "dwconv_toeplitz_e4m3_mma" if is_e4m3 else "dwconv_toeplitz_f16_mma"
    p = Ptx(target=target, version="8.7" if target == "sm_120" else "8.0")
    # SMEM: A_patch [16*8, 32] (for E4M3: 4KB, for FP16: 8KB) + W_toep [32, 32]
    p.entry(
        name,
        [("u64", "pIn"), ("u64", "pW"), ("u64", "pOut"),
         ("u32", "H"), ("u32", "W"), ("u32", "C")],
        shared_bytes=8192 if is_e4m3 else 16384, max_threads=128,
    )
    pIn = p.load_param_u64("pIn")
    pW = p.load_param_u64("pW")
    pOut = p.load_param_u64("pOut")
    H = p.load_param_u32("H")
    W = p.load_param_u32("W")
    C = p.load_param_u32("C")

    tid = p.special("tid.x")
    bx = p.special("ctaid.x")  # channel group (C/8)
    by = p.special("ctaid.y")  # pixel block (H*W / 64)
    lane = p.and32(tid, 31)
    warp = p.shr32(tid, 5)
    HW = p.mul32(H, W)
    pix_base = p.mad32(by, 64, p.shl32(warp, 4))
    ch_base = p.shl32(bx, 3)

    # 1. Gather 9-tap patch per thread + optional FP16->E4M3 pack (real packing overhead!)
    a_regs = p.regs("b32", 4)
    for r in a_regs:
        p.emit(f"mov.b32 {r}, 0;")

    row_stride = p.shl32(p.mul32(W, C), 1)
    ch_off = p.shl32(p.add32(ch_base, p.and32(lane, 7)), 1)
    p_row = p.add32(pix_base, p.shr32(lane, 3))
    py = p.reg("b32"); p.emit(f"div.u32 {py}, {p_row}, {W};")
    px = p.sub32(p_row, p.mul32(py, W))
    p_ok = p.setp("lt.u32", p_row, HW)

    # Load 9 taps (as f16) and pack into MMA A-regs (0..3 for E4M3 k32 or 0..3 for FP16 k16)
    vals = []
    for ky in range(3):
        iy = p.add32(py, ky - 1) if ky != 1 else py
        py_ok = p.setp("lt.u32", iy, H)
        y_off = p.mad_wide(iy, row_stride, pIn)
        for kx in range(3):
            ix = p.add32(px, kx - 1) if kx != 1 else px
            px_ok = p.setp("lt.u32", ix, W)
            pv = p.reg("pred"); p.emit(f"and.pred {pv}, {py_ok}, {px_ok};")
            p.emit(f"and.pred {pv}, {pv}, {p_ok};")
            addr = p.add64(p.mad_wide(ix, p.shl32(C, 1), y_off), p.widen(ch_off))
            h = p.reg("b16"); p.emit(f"mov.b16 {h}, 0;")
            p.emit(f"@{pv} ld.global.nc.b16 {h}, [{addr}];")
            vals.append(h)

    # Pack 9 taps -> padded K=16/32 via mov + cvt (E4M3)
    if is_e4m3:
        pk = []
        for i in range(0, 8, 2):
            r = p.reg("b32"); p.emit(f"mov.b32 {r}, {{{vals[i]}, {vals[i+1]}}};")
            hb = p.reg("b16"); p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {hb}, {r};")
            pk.append(hb)
        p.emit(f"mov.b32 {a_regs[0]}, {{{pk[0]}, {pk[1]}}};")
        p.emit(f"mov.b32 {a_regs[1]}, {{{pk[2]}, {pk[3]}}};")
        r8 = p.reg("b32"); p.emit(f"mov.b32 {r8}, {{{vals[8]}, 0}};")
        hb8 = p.reg("b16"); p.emit(f"cvt.rn.satfinite.e4m3x2.f16x2 {hb8}, {r8};")
        p.emit(f"mov.b32 {a_regs[2]}, {{{hb8}, 0}};")
    else:
        for i in range(4):
            p.emit(f"mov.b32 {a_regs[i]}, {{{vals[2*i]}, {vals[2*i+1]}}};")

    # Load Toeplitz weight fragment B (2 b32, 8-byte aligned)
    b0 = p.reg("b32"); b1 = p.reg("b32")
    w_addr = p.add64(pW, p.widen(p.shl32(p.mad32(ch_base, 16, lane), 3)))
    p.emit(f"ld.global.nc.v2.b32 {{{b0}, {b1}}}, [{w_addr}];")

    # Execute MMA (m16n8k32 E4M3 f16acc or m16n8k16 FP16 f16acc)
    d0 = p.imm32(0); d1 = p.imm32(0)
    if is_e4m3:
        p.emit(
            f"mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
            f"{{{d0}, {d1}}}, {{{a_regs[0]}, {a_regs[1]}, {a_regs[2]}, {a_regs[3]}}}, "
            f"{{{b0}, {b1}}}, {{{d0}, {d1}}};"
        )
    else:
        p.emit(
            f"mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
            f"{{{d0}, {d1}}}, {{{a_regs[0]}, {a_regs[1]}, {a_regs[2]}, {a_regs[3]}}}, "
            f"{{{b0}, {b1}}}, {{{d0}, {d1}}};"
        )

    # Write output [H*W, C] FP16
    out_row = p.add32(pix_base, p.shr32(lane, 2))
    out_col = p.add32(ch_base, p.shl32(p.and32(lane, 3), 1))
    po = p.setp("lt.u32", out_row, HW)
    o_addr = p.add64(p.mad_wide(out_row, p.shl32(C, 1), pOut), p.widen(p.shl32(out_col, 1)))
    p.emit(f"@{po} st.global.b32 [{o_addr}], {d0};")
    return name, p.finish()


def compile_cubin(name, ptx_src):
    ptx_p = os.path.join(OUT_DIR, f"{name}.ptx")
    cub_p = os.path.join(OUT_DIR, f"{name}.sm_120.cubin")
    with open(ptx_p, "w", encoding="utf-8") as f:
        f.write(ptx_src)
    r = subprocess.run([PTXAS, "-v", "-arch=sm_120", ptx_p, "-o", cub_p], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ptxas failed for {name}:\n{r.stderr}")
    line = [l.strip() for l in r.stderr.splitlines() if "Used " in l or "spill" in l]
    print(f"Compiled {name}: {' | '.join(line)}")
    return cub_p


def main():
    cuda = ctypes.WinDLL("nvcuda.dll")
    assert cuda.cuInit(0) == 0
    dev = ctypes.c_int()
    assert cuda.cuDeviceGet(ctypes.byref(dev), 0) == 0
    ctx = ctypes.c_void_p()
    assert cuda.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0

    def load_fn(cubin_path, fn_name):
        mod = ctypes.c_void_p()
        with open(cubin_path, "rb") as f:
            data = f.read()
        assert cuda.cuModuleLoadData(ctypes.byref(mod), data) == 0
        fn = ctypes.c_void_p()
        assert cuda.cuModuleGetFunction(ctypes.byref(fn), mod, fn_name.encode()) == 0
        return mod, fn

    def alloc(nbytes):
        ptr = ctypes.c_uint64()
        assert cuda.cuMemAlloc_v2(ctypes.byref(ptr), nbytes) == 0
        cuda.cuMemsetD8_v2(ptr, 0, nbytes)
        return ptr

    n_vec, s_vec = emit_dwconv_f16x2("sm_120")
    n_e4, s_e4 = emit_toeplitz_pack_and_mma(True, "sm_120")
    n_f16, s_f16 = emit_toeplitz_pack_and_mma(False, "sm_120")

    _, fn_vec = load_fn(compile_cubin(n_vec, s_vec), n_vec)
    _, fn_e4 = load_fn(compile_cubin(n_e4, s_e4), n_e4)
    _, fn_f16 = load_fn(compile_cubin(n_f16, s_f16), n_f16)

    # All real 1080p DWConv shapes (dispatches per frame)
    shapes = [
        ("C=32  1920x1152 (first/last)", 1152, 1920, 32, 2),
        ("C=32   960x576  (enc.0/dec.0)", 576, 960, 32, 4),
        ("C=64   480x288  (enc.1/dec.1)", 288, 480, 64, 2),
        ("C=128  240x144  (enc.2/dec.2)", 144, 240, 128, 2),
        ("C=256  120x72   (enc.3/dec.3)", 72, 120, 256, 2),
        ("C=512   60x36   (enc.4/dec.4)", 36, 60, 512, 2),
    ]

    ev0 = ctypes.c_void_p(); ev1 = ctypes.c_void_p()
    cuda.cuEventCreate(ctypes.byref(ev0), 0)
    cuda.cuEventCreate(ctypes.byref(ev1), 0)

    def bench(fn, grid, block, pIn, pW, pOut, H, W, C, warmup=10, iters=50):
        a0 = ctypes.c_uint64(pIn.value)
        a1 = ctypes.c_uint64(pW.value)
        a2 = ctypes.c_uint64(pOut.value)
        a3 = ctypes.c_uint32(H)
        a4 = ctypes.c_uint32(W)
        a5 = ctypes.c_uint32(C)
        params = (ctypes.c_void_p * 6)(
            ctypes.addressof(a0), ctypes.addressof(a1), ctypes.addressof(a2),
            ctypes.addressof(a3), ctypes.addressof(a4), ctypes.addressof(a5),
        )
        for _ in range(warmup):
            rc = cuda.cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, params, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel rc={rc} grid={grid}")
        rc = cuda.cuCtxSynchronize()
        if rc != 0:
            raise RuntimeError(f"cuCtxSynchronize rc={rc} grid={grid}")
        cuda.cuEventRecord(ev0, None)
        for _ in range(iters):
            rc = cuda.cuLaunchKernel(fn, grid[0], grid[1], grid[2], block[0], block[1], block[2], 0, None, params, None)
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel(iter) rc={rc} grid={grid}")
        cuda.cuEventRecord(ev1, None)
        cuda.cuEventSynchronize(ev1)
        ms = ctypes.c_float()
        cuda.cuEventElapsedTime(ctypes.byref(ms), ev0, ev1)
        return ms.value / iters

    tot_vec = tot_e4 = tot_f16 = 0.0
    print("\nShape                           cnt |  f16x2 (ms) | Toep-E4M3 (ms) | Toep-F16 (ms) | Winner")
    print("-" * 96)
    for label, H, W, C, cnt in shapes:
        nb = H * W * C * 2
        pIn = alloc(nb)
        pOut = alloc(nb)
        pW = alloc(max(C * 16 * 8, C * 9 * 2))

        gv = ((W * (C // 2) + 255) // 256, H, 1)
        gt = (max(1, C // 8), (H * W + 63) // 64, 1)

        t_vec = bench(fn_vec, gv, (256, 1, 1), pIn, pW, pOut, H, W, C) * cnt
        t_e4  = bench(fn_e4,  gt, (128, 1, 1), pIn, pW, pOut, H, W, C) * cnt
        t_f16 = bench(fn_f16, gt, (128, 1, 1), pIn, pW, pOut, H, W, C) * cnt
        tot_vec += t_vec; tot_e4 += t_e4; tot_f16 += t_f16

        best = min((t_vec, "f16x2"), (t_e4, "Toep-E4M3"), (t_f16, "Toep-F16"))[1]
        print(f"{label:31s} {cnt:3d} | {t_vec:10.4f}  | {t_e4:13.4f}  | {t_f16:12.4f}  | {best}")
        cuda.cuMemFree_v2(pIn); cuda.cuMemFree_v2(pOut); cuda.cuMemFree_v2(pW)

    print("-" * 96)
    print(f"{'TOTAL ALL 14 DWCONVS':31s}  14 | {tot_vec:10.4f}  | {tot_e4:13.4f}  | {tot_f16:12.4f}  | "
          f"{min((tot_vec,'f16x2'),(tot_e4,'Toep-E4M3'),(tot_f16,'Toep-F16'))[1]}")
    cuda.cuCtxDestroy_v2(ctx)


if __name__ == "__main__":
    main()
