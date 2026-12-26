"""What INT8 operands (m16n8k32 s8.s8 -> s32) cost in the picture, stage by stage, after a calibration of the scales only.

    python tools/probes/int8_error.py <weights.fp16> <pairs-dir> [calibration frames=16]

The PyTorch emulation of tools/qcal/emu.py with every operand of an MMA rounded to s8 instead of E4M3; the sums, the state, the
residuals and the depthwise convolutions stay FP16/FP32. Weights: one scale per output channel (the peak). Activations: a scale
per tensor, or one per input channel ("pc": free at run time, the factor goes into the weights and into the epilogue that
wrote the tensor), chosen on the calibration frames as the clip that minimizes the squared rounding error. Attention weights
are u8 (non-negative). Reference: the same forward in floating point. Compare with the V1 row (E4M3, round to nearest).
"""
import sys
import time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "qcal"))
import emu, frames

STAGES = ["1024", "512", "256", "128", "64", "32 half", "32 full", "resample"]


def stage(name):
    head = name.split(".")[0]
    if head in ("first", "last"): return "32 full"
    if head in ("lift", "head"): return "ends"            # stay FP16
    if head in ("down", "up"): return "resample"
    if head == "bottleneck": return "1024"
    return ("32 half", "64", "128", "256", "512")[int(name.split(".")[1])]


def best_scale(x, levels):
    """x [rows, channels]; the clip per column that minimizes the squared error of rounding to `levels` steps."""
    peak = x.abs().amax(0).clamp_min(1e-9)
    best, scale = torch.full_like(peak, float("inf")), peak / levels
    for r in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2):
        s = peak * r / levels
        e = ((x / s).round().clamp(-levels, levels) * s - x).pow(2).sum(0)
        scale = torch.where(e < best, s, scale)
        best = torch.minimum(e, best)
    return scale


class Int8(emu.Context):
    """Stages in `on` run in s8; `samples` not None: collect instead."""

    def __init__(self, m, on=(), scales=None, per_channel=False, samples=None, tables=None):
        super().__init__(m.fp, quant=False)
        self.m, self.on, self.scales, self.pc, self.samples, self.tables = m, set(on), scales, per_channel, samples, tables
        self.counter = {}

    def operand(self, key, x):
        flat = x.reshape(-1, x.shape[-1])
        if self.samples is not None:
            pick = torch.randint(0, flat.shape[0], (min(1024, flat.shape[0]),), device=x.device)
            self.samples.setdefault(key, []).append(flat[pick].cpu())   # not on the card: 8 GB fill up
            return x
        if stage(key) not in self.on:
            return x
        s = self.scales[key][1 if self.pc else 0]
        levels = 255 if key.endswith("weights") else 127
        return (x / s).round_().clamp_(-levels, levels).mul_(s)

    def lin(self, name, x, residual=None):
        x = self.operand(name, x)
        w = self.tables[name] if stage(name) in self.on else self.m.fp[name]
        y = x @ w.t()
        return y if residual is None else y + residual

    def q(self, x, kind):
        if kind not in ("attn", "attn_g"):
            return x
        # window_block and global_block round, in this order: q, k, v, weights (one or more chunks), context (goes to lin: skipped)
        n = self.counter.get(self.where, 0)
        shape = x.shape
        if x.dim() == 3 and shape[-1] == self.m.fp[self.where + ".attn.project.weight"].shape[1]:
            self.counter[self.where] = 0                                 # the context: `lin` rounds it
            return x
        self.counter[self.where] = n + 1
        key = f"{self.where}.{('q', 'k', 'v')[n] if n < 3 else 'weights'}"
        if key.endswith("weights"):                                      # per-tensor only: the channel axis is the keys
            y = self.operand(key, x.reshape(-1, 1))
            return y.reshape(shape)
        return self.operand(key, x)


def int8_weights(m, scales, per_channel):
    table = {}
    for name, w in m.fp.items():
        s = scales[name][1] if per_channel else None                     # the input-channel factor sits in the stored weight
        v = w * s if per_channel else w
        step = v.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
        v = (v / step).round().clamp(-127, 127) * step
        table[name] = v / s if per_channel else v
    return table


@torch.no_grad()
def main():
    weights, root = sys.argv[1:3]
    count = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    torch.manual_seed(1)
    torch.cuda.set_per_process_memory_fraction(0.62)                      # an error, not paging, when the card is full
    # Windows of 960x576 at native scale: a whole 1080p frame takes 6 GB here. The global attention sees fewer tokens than in a frame.
    calibration = [emu.calibration_crop(path, i, False, "cpu") for i, path in enumerate(frames.paths(root, "calibrate", count))]
    test = [emu.calibration_crop(path, 100 + i, False, "cpu") for i, path in enumerate(frames.paths(root, "test") + frames.paths(root, "heldout"))]
    state = {}

    def load():
        state["m"] = emu.Model(weights)

    def observe(frame):
        emu.forward(state["m"], Int8(state["m"], samples=samples), frame.cuda())

    def calibrate():
        for key, parts in samples.items():
            x = torch.cat(parts).cuda()
            levels = 255 if key.endswith("weights") else 127
            scales[key] = (best_scale(x.reshape(-1, 1), levels), best_scale(x, levels))
        for key in (False, True, "e4"):                                  # kept off the card between the holds
            table = state["m"].engine_weights() if key == "e4" else int8_weights(state["m"], scales, key)
            tables[key] = {k: v.cpu() for k, v in table.items()}

    def reference(i):
        state["frame"] = test[i].cuda()
        state["ref"] = emu.to_codes(emu.forward(state["m"], emu.Context(state["m"].fp, quant=False), state["frame"]))

    def judge(name, on, pc):
        m = state["m"]
        table = {k: v.cuda() for k, v in tables["e4" if on is None else pc].items()}
        ctx = emu.Context(table) if on is None else Int8(m, on, scales, pc, tables=table)
        sums[name].append(emu.compare(emu.to_codes(emu.forward(m, ctx, state["frame"])), state["ref"]))

    samples, scales, tables = {}, {}, {}
    runs = [("V1 (E4M3, rtn)", None, None)]
    for pc in (False, True):
        runs += [(f"s8 {'pc' if pc else 'pt'} {s}", (s,), pc) for s in STAGES]
        runs += [(f"s8 {'pc' if pc else 'pt'} all", STAGES, pc)]
    sums = {name: [] for name, _, _ in runs}
    steps = [load] + [lambda f=f: observe(f) for f in calibration] + [calibrate]
    for i in range(len(test)):
        steps += [lambda i=i: reference(i)] + [lambda r=r: judge(*r) for r in runs]
    at = 0
    while at < len(steps):                                               # holds of the card of about 30 seconds, whatever a step takes
        with emu.gpu_lock():
            start = time.time()
            while at < len(steps) and time.time() - start < 30:
                steps[at]()
                torch.cuda.synchronize()
                at += 1
        print(f"step {at} of {len(steps)}, hold {time.time() - start:.0f} s, {torch.cuda.max_memory_reserved() >> 20} MiB", file=sys.stderr, flush=True)
    print(f"{len(test)} windows of 960x576 of as many 1080p frames, not calibrated on; calibration {count} frames")
    print(f"{'run':18s} {'MSE mean':>9s} {'MSE max':>9s} {'|d| codes':>9s} {'shift':>7s}")
    for name, rows in sums.items():
        a = torch.tensor(rows)
        print(f"{name:18s} {a[:, 0].mean():9.2e} {a[:, 0].max():9.2e} {a[:, 1].mean():9.3f} {a[:, 2].mean():7.3f}")


if __name__ == "__main__":
    main()
