"""nr-dropin's 32-channel block kernels of its FP16 paths, started by the CUDA driver, against NumPy.

usage:  sh tools/gpu.sh python tools/ptx/check_c32.py [--ptx native/build/ptx] [--repeats 30] [--no-time]

The kernels that nr-dropin's record_v2_net() runs for `first`, the four half-resolution blocks and `last`, with the
arguments, grids and derived weights the engine's stage uses for them (native/ptx32.cuh; NR_PTX bits 64 and 128):
  ptx_v2     block_c32_lift_avg_f16_k16, block_c32_std_f16_k16, block_c32_up_f16_k16, block_c32_up_head_f16_k16
  ptx_v2_k8  ffn_c32_lift_folded_lr_f16_k8 / ffn_c32_std_f16_k8 / ffn_c32_up_lr_f16_k8, then
             dwblk_c32_avg_lr_f16_k8 / dwblk_c32_std_lr_f16_k8 / dwblk_c32_head_lr_f16_k8
Each block against the exact arithmetic (float64) on the same FP16 operands, on a small field with every kind of
border; then one launch of each at the frame's sizes for its time. Also checked: the same kernels on a state whose
channels are in this engine's fragment order (weights permuted on the host, nothing else), and the constant features
10 to 15 folded into the column of the constant feature 3 (the kernel is given zeros for them).
derive() is the reference of ptx32.cuh's host code (nr_prepare_fp16_pack of vendor/nr-dropin/dll/src/nr_weights.cpp).
"""
import argparse, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cuda import Cuda, u32, u64          # noqa: E402
import build as ptx_build                # noqa: E402
from check_global import act             # noqa: E402

f16 = lambda v: np.asarray(v).astype(np.float16)
f64 = lambda v: np.asarray(v).astype(np.float64)

# This engine's fragment order of a 32-channel pixel: memory word 4j + q holds the channel pair 8q + 2j, 8q + 2j + 1.
FRAGMENT = np.array([8 * q + 2 * j + b for j in range(4) for q in range(4) for b in range(2)])
NATURAL = np.arange(32)


def random_block(rng):
    return dict(
        w1=f16(rng.uniform(-1, 1, (128, 32)) / 6), w2=f16(rng.uniform(-1, 1, (32, 128)) / 10),
        wv=f16(rng.uniform(-1, 1, (32, 32)) / 5), dw=f16(rng.uniform(-1, 1, (32, 9)) / 3),
        wo=f16(rng.uniform(-1, 1, (32, 32)) / 5), fg=f16(rng.uniform(0.5, 1.5, 32)), ag=f16(rng.uniform(0.5, 1.5, 32)))


def derive(b, perm=NATURAL, lift=None, head=None, ctrl=None):
    """The tensors nr-dropin's kernels read, for a state whose memory channel m is the model's channel perm[m]."""
    w1, w2, wv, wo = b["w1"][:, perm], b["w2"][perm, :], b["wv"][:, perm], b["wo"][perm, :]
    d = dict(w1=w1, w2=w2, wv=wv, wo=wo, dw=b["dw"], fg=b["fg"][perm], ag=b["ag"][perm])
    d["contract_frag"] = np.ascontiguousarray(w2.reshape(32, 4, 32).transpose(1, 0, 2))   # [hidden / 32][channel][hidden % 32]
    toep = np.zeros((32, 32, 8), np.float16)
    for lane in range(32):
        n, t = lane >> 2, lane & 3

        def at(ky, x):
            kx = x - n + 1
            return b["dw"][:, ky * 3 + kx] if 0 <= kx < 3 else 0
        for q in range(3):
            toep[:, lane, 2 * q] = at(q, 2 * t)
            toep[:, lane, 2 * q + 1] = at(q, 2 * t + 1)
        if t < 3:
            toep[:, lane, 6] = at(t, -1)
            toep[:, lane, 7] = at(t, 8)
    d["toep"] = toep
    d["taps"] = np.ascontiguousarray(b["dw"].reshape(4, 8, 9).transpose(0, 2, 1))          # [channel / 8][tap][channel % 8]
    if lift is not None:
        lifted = f64(b["w1"]) @ f64(lift)                                                 # [128][16]
        lift_p = f64(lift[perm, :])
        if ctrl is not None:   # constant features 10..15 into the column of the constant feature 3
            lifted[:, 3] += lifted[:, 10:16] @ f64(ctrl)
            lift_p[:, 3] += lift_p[:, 10:16] @ f64(ctrl)
        d["lift"] = f16(lift_p)
        d["folded"] = f16(lifted)
        wl = np.zeros((16, 32, 4), np.float16)
        for tile in range(16):
            for lane in range(32):
                g = lane >> 2
                row = 32 * (tile // 4) + 8 * (g >> 1) + (g & 1) + 2 * (tile % 4)
                wl[tile, lane] = d["folded"][row, 4 * (lane & 3):4 * (lane & 3) + 4]
        d["lifted"] = wl
    if head is not None:
        headed = f16(f64(head) @ f64(b["wo"]))                                            # [4][32]
        d["head"] = head[:, perm]
        wh = np.zeros((32, 8), np.float16)
        for lane in range(16):
            for i in range(8):
                wh[lane, i] = headed[lane >> 2, 8 * (i >> 1) + 2 * (lane & 3) + (i & 1)]
        d["headed"] = wh
        hr = np.zeros((8, 32), np.float16)
        hr[:4] = headed
        d["headrow"] = hr
    return d


def conv3x3(v, dw):
    H, W, C = v.shape
    padded = np.zeros((H + 2, W + 2, C))
    padded[1:-1, 1:-1] = v
    return sum(padded[ky:ky + H, kx:kx + W] * f64(dw)[:, 3 * ky + kx] for ky in range(3) for kx in range(3))


def exact_block(x, b, head=None):
    x = f64(x)
    y = act(x @ f64(b["w1"]).T) @ f64(b["w2"]).T + x * f64(b["fg"])
    out = conv3x3(y @ f64(b["wv"]).T, b["dw"]) @ f64(b["wo"]).T + y * f64(b["ag"])
    return y, (out @ f64(head).T if head is not None else out)


def upsampled(low, H, W):
    def pair(n, last):
        v = np.arange(n)
        return v >> 1, np.clip((v >> 1) + 2 * (v & 1) - 1, 0, last)
    yn, yf = pair(H, H // 2 - 1)
    xn, xf = pair(W, W // 2 - 1)
    low = f64(low)
    return (9 * low[yn][:, xn] + 3 * (low[yn][:, xf] + low[yf][:, xn]) + low[yf][:, xf]) / 16


def pooled(x):
    H, W, C = x.shape
    return f64(x).reshape(H // 2, 2, W // 2, 2, C).mean(axis=(1, 3))


def short_pixels(rng, H, W):
    """nr-dropin's 16-byte feature pixel and the 10 features it stands for."""
    noise, past = f16(rng.normal(0, 1, (H, W, 3))), f16(rng.uniform(-0.0625, 0.0625, (H, W, 3)))
    colour = rng.integers(0, 256, (H, W, 3)).astype(np.uint32)
    px = np.zeros((H, W, 4), np.uint32)
    h = lambda a: a.view(np.uint16).astype(np.uint32)
    px[..., 0] = h(noise[..., 0]) | h(noise[..., 1]) << 16
    px[..., 1] = h(noise[..., 2]) | h(past[..., 0]) << 16
    px[..., 2] = h(past[..., 1]) | h(past[..., 2]) << 16
    px[..., 3] = colour[..., 0] | colour[..., 1] << 8 | colour[..., 2] << 16
    c = f16((colour.astype(np.float32) * np.float32(1 / 255) + np.float32(-0.5)) * np.float32(0.125))
    features = np.concatenate([f64(noise), np.ones((H, W, 1)), f64(c), f64(past)], axis=2)
    return px, features


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ptx", default=str(ROOT / "native" / "build" / "ptx"))
    ap.add_argument("--repeats", type=int, default=30)
    ap.add_argument("--no-time", action="store_true")
    a = ap.parse_args()
    cu = Cuda()
    newer = cu.sm > 75
    kernels = {}

    def kernel(name):
        if name not in kernels:
            text = (Path(a.ptx) / f"{name}.ptx").read_text(encoding="utf-8")
            kernels[name] = cu.kernel(ptx_build.uncapped(text, name) if newer else text, name)
        return kernels[name]

    print(f"{cu.name}, SM {cu.sm // 10}.{cu.sm % 10}, {cu.sm_count} SMs")
    rng = np.random.default_rng(32)
    bad = 0
    zero = u64(0)
    up = cu.upload

    def compare(label, got, exact, loose=1.0):
        nonlocal bad
        got = f64(got)
        err, scale = np.abs(got - exact), np.sqrt((exact ** 2).mean())
        rms = np.sqrt((err ** 2).mean())
        ok = bool(np.isfinite(got).all() and err.max() < 0.05 * loose * scale and rms < 0.004 * loose * scale)
        bad += not ok
        print(f"  {label:66s} {'OK   ' if ok else 'WRONG'} size {scale:.3g}: error rms {rms:.2e}, max {err.max():.2e}")

    def run_block(k16, kind, d, W, H, x, out, skip=zero, aux=zero, in_gain=zero, skip_gain=zero, ctrl=(0, 0, 0), y=None, rows=0, time=False):
        """One block as the engine launches it. kind: lift (writes the pooled field to aux), std, avg (k8 only: std + pooled
        field to aux), up, head (up + head). y: the k8 pair's field between its two kernels. Returns the time of a launch."""
        W_, H_ = u32(W), u32(H)
        launches = []
        if k16:
            name = {"lift": "block_c32_lift_avg_f16_k16_ptx", "std": "block_c32_std_f16_k16_ptx", "up": "block_c32_up_f16_k16_ptx",
                    "head": "block_c32_up_head_f16_k16_ptx"}[kind]
            args = [x, aux if kind == "lift" else skip, in_gain, skip_gain, up(d["lift"]) if kind == "lift" else zero,
                    up(d["lifted"] if kind == "lift" else d["w1"]), up(d["contract_frag"]), up(d["fg"]), up(d["wv"]), up(d["toep"]),
                    up(d["headed"] if kind == "head" else d["wo"]), up(d["ag"]), up(d["head"]) if kind == "head" else zero, out, W_, H_]
            if kind == "lift":
                args += [u32(c) for c in ctrl]
            launches.append((name, (W // 32, (rows + 15) // 16 if rows else H // 16, 1), args))
        else:
            n = W * H
            source = {"lift": "ffn_c32_lift_folded_lr_f16_k8_ptx", "std": "ffn_c32_std_f16_k8_ptx", "avg": "ffn_c32_std_f16_k8_ptx",
                      "up": "ffn_c32_up_lr_f16_k8_ptx", "head": "ffn_c32_up_lr_f16_k8_ptx"}[kind]
            args = [x, skip, in_gain, skip_gain, up(d["lift"]) if kind == "lift" else zero, up(d["folded"] if kind == "lift" else d["w1"]),
                    up(d["w2"]), up(d["fg"]), y, u32(n), W_, u32(1 if in_gain is not zero else 0)]
            if kind == "lift":
                args += [u32(c) for c in ctrl]
            launches.append((source, ((n + 511) // 512, 1, 1), args))
            dw = {"lift": "dwblk_c32_avg_lr_f16_k8_ptx", "avg": "dwblk_c32_avg_lr_f16_k8_ptx", "head": "dwblk_c32_head_lr_f16_k8_ptx"}.get(kind, "dwblk_c32_std_lr_f16_k8_ptx")
            last = up(d["head"]) if kind == "head" else aux
            launches.append((dw, ((W + 15) // 16, (H + 7) // 8, 1),
                             [y, up(d["wv"]), up(d["taps"]), up(d["headrow"] if kind == "head" else d["wo"]), up(d["ag"]), out, W_, H_, last]))
        ms = []
        for name, grid, args in launches:
            cu.launch(kernel(name), grid, 256, args)
            if time:
                ms.append((name, cu.time(kernel(name), grid, 256, args, a.repeats, batch=4)))
        return ms

    lift = f16(rng.uniform(-1, 1, (32, 16)) / 4)
    head = f16(rng.uniform(-1, 1, (4, 32)) / 4)
    ctrl = f16([0.25, -0.5, 1.0, -1.0, 0.75, 0.0])
    half_word = lambda a, b: int(f16(a).view(np.uint16)) | int(f16(b).view(np.uint16)) << 16
    ctrl_words = (half_word(ctrl[0], ctrl[1]), half_word(ctrl[2], ctrl[3]), half_word(ctrl[4], ctrl[5]))
    W, H = 96, 48
    for path in ("ptx_v2", "ptx_v2_k8"):
        k16 = path == "ptx_v2"
        if k16 and cu.sm < 80:
            print(f"{path}: not run, needs SM 8.0")
            continue
        print(f"{path}, {W}x{H}:")
        for order_name, perm in (("natural", NATURAL), ("fragment order", FRAGMENT)):
            b = random_block(rng)
            x = f16(rng.uniform(-1, 1, (H, W, 32)))
            dy = cu.alloc(W * H * 64, fill=0)
            # std (and, on the k8 path, its pooled output)
            d = derive(b, perm)
            dout, daux = cu.alloc(W * H * 64, fill=0), cu.alloc(W * H * 16, fill=0)
            run_block(k16, "std" if k16 else "avg", d, W, H, up(np.ascontiguousarray(x[..., perm])), dout, aux=daux, y=dy)
            ey, eo = exact_block(x, b)
            got = cu.download(dout, np.float16, (H, W, 32))
            compare(f"std, {order_name}", got, eo[..., perm])
            if not k16:
                compare(f"  its 2x2 average, {order_name}", cu.download(daux, np.float16, (H // 2, W // 2, 32)), pooled(got))
            # lift + pooled output, constants as launch parameters and folded into feature 3
            px, features = short_pixels(rng, H, W)
            full = np.concatenate([features, np.broadcast_to(f64(ctrl), (H, W, 6))], axis=2)
            ey, eo = exact_block(full @ f64(lift).T, b)
            for label, c, words in (("constants as parameters", None, ctrl_words), ("constants folded", ctrl, (0, 0, 0))):
                d = derive(b, perm, lift=lift, ctrl=c)
                run_block(k16, "lift", d, W, H, up(px), dout, aux=daux, ctrl=words, y=dy)
                got = cu.download(dout, np.float16, (H, W, 32))
                compare(f"lift + block, {label}, {order_name}", got, eo[..., perm])
                compare("  its 2x2 average", cu.download(daux, np.float16, (H // 2, W // 2, 32)), pooled(got))
            # up (decoder.0.0: no gain on the upsampled field) and up + head (last)
            low, skip = f16(rng.uniform(-1, 1, (H // 2, W // 2, 32))), f16(rng.uniform(-1, 1, (H, W, 32)))
            g_in, g_skip = f16(rng.uniform(0.5, 1.5, 32)), f16(rng.uniform(0.5, 1.5, 32))
            one = f16(np.ones(32))
            d = derive(b, perm, head=head)
            dlow, dskip = up(np.ascontiguousarray(low[..., perm])), up(np.ascontiguousarray(skip[..., perm]))
            ey, eo = exact_block(upsampled(low, H, W) + f64(skip) * f64(g_skip), b)
            run_block(k16, "up", d, W, H, dlow, dout, skip=dskip, in_gain=up(one) if k16 else zero, skip_gain=up(g_skip[perm]), y=dy)
            compare(f"up + block, {order_name}", cu.download(dout, np.float16, (H, W, 32)), eo[..., perm])
            ey, eo = exact_block(upsampled(low, H, W) * f64(g_in) + f64(skip) * f64(g_skip), b, head=head)
            dhead = cu.alloc(W * H * 8, fill=0)
            run_block(k16, "head", d, W, H, dlow, dhead, skip=dskip, in_gain=up(g_in[perm]), skip_gain=up(g_skip[perm]), y=dy)
            compare(f"up + block + head, {order_name}", cu.download(dhead, np.float16, (H, W, 4)), eo, loose=2.0)
            # the head kernel with fewer rows than the field (the picture's rows only)
            if k16:
                dhead2 = cu.alloc(W * H * 8, fill=0)
                run_block(k16, "head", d, W, H, dlow, dhead2, skip=dskip, in_gain=up(g_in[perm]), skip_gain=up(g_skip[perm]), y=dy, rows=20)
                part = cu.download(dhead2, np.float16, (H, W, 4))
                compare(f"  the same, 20 rows asked: rows 0..31, {order_name}", part[:32], eo[:32], loose=2.0)
                print(f"    rows 32.. left alone: {'yes' if not part[32:].any() else 'NO'}")
            cu.free_all()
    if not a.no_time:
        b = random_block(rng)
        d = derive(b, NATURAL, lift=lift, head=head, ctrl=ctrl)
        for path in ("ptx_v2", "ptx_v2_k8"):
            k16 = path == "ptx_v2"
            if k16 and cu.sm < 80:
                continue
            for (W, H, what) in ((960, 576, ("std", "up")), (1920, 1152, ("lift", "head"))):
                print(f"{path}, {W}x{H}, one launch each (random operands):")
                x = cu.alloc(W * H * 64, fill=0)
                cu_x = up(f16(rng.uniform(-1, 1, (H, W, 32)))) if W < 1000 else x
                dout, daux, dy = cu.alloc(W * H * 64, fill=0), cu.alloc(W * H * 16, fill=0), cu.alloc(W * H * 64, fill=0)
                dlow = cu.alloc(W * H * 16, fill=0)
                gains = up(f16(np.ones(32)))
                for kind in what:
                    src = up(short_pixels(rng, H, W)[0]) if kind == "lift" else dlow if kind in ("up", "head") else cu_x
                    for name, ms in run_block(k16, kind, d, W, H, src, dout, skip=x, aux=daux, in_gain=gains if (k16 or kind == "head") else zero,
                                              skip_gain=gains, y=dy, time=True):
                        print(f"  {kind:5s} {name:40s} {ms:.4f} ms")
                cu.free_all()
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
