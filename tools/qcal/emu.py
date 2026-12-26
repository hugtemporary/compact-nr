"""PyTorch emulation of the native engine's V1 (FP8 E4M3) path, for calibration only.

Reads the engine's own weight file (model_dwconv.fp16), runs the DWConv model on a frame and rounds every operand
the engine rounds: the input of every linear layer to E4M3, the state of the 64 to 512 channel levels, the value
field, Q, K, V and the attention weights. Weights come from a table (FP16 values, E4M3 round to nearest, or an
override), so the same code gives the FP16 reference, the engine's present quantization and any candidate.

It is not bit exact (FP32 accumulation here, FP16 in the engine): it is a source of statistics, and is checked
against the engine's real output before anything derived from it is trusted (docs/reports/round2/quant.md).
"""
import struct
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

LEVELS = 5
DW_BLOCKS = ("first", "encoder.0.0", "encoder.0.1", "encoder.1.1", "encoder.2.1", "encoder.3.1", "encoder.4.1",
             "decoder.4.1", "decoder.3.1", "decoder.2.1", "decoder.1.1", "decoder.0.0", "decoder.0.1", "last")


def e4m3(x):
    """Round to nearest E4M3, saturating at 448; subnormals have a step of 2^-9. Float32 tensors take the fast
    path (the mantissa is rounded to three bits in the bit pattern; ties go away from zero there)."""
    if x.dtype == torch.float32:
        a = x.abs()
        normal = ((a.view(torch.int32) + 0x00080000) & -0x00100000).view(torch.float32)
        small = torch.round(a * 512.0) * (1.0 / 512.0)
        return torch.copysign(torch.where(a < 0.015625, small, normal).clamp_(max=448.0), x)
    return e4m3_exact(x)


def e4m3_exact(x):
    """Round to nearest E4M3 (ties to even), saturating at 448; subnormals have a step of 2^-9."""
    a = x.abs().clamp(max=448.0)
    _, e = torch.frexp(a)
    step = torch.ldexp(torch.ones_like(a), (e - 1).clamp(min=-6) - 3)
    return torch.copysign((torch.round(a / step) * step).clamp(max=448.0), x)


def e4m3_neighbours(x):
    """The E4M3 values just below and just above |x| (same sign as x), for rounding searches."""
    a = x.abs().clamp(max=448.0)
    _, e = torch.frexp(a)
    step = torch.ldexp(torch.ones_like(a), (e - 1).clamp(min=-6) - 3)
    lo = torch.floor(a / step) * step
    hi = (lo + step).clamp(max=448.0)
    return torch.copysign(lo, x), torch.copysign(hi, x)


def load_weights(path, device):
    data = Path(path).read_bytes()
    magic, version, count = struct.unpack_from("<8sII", data, 0)
    assert magic == b"CNRFP16\0" and version == 2, "expected the DWConv model"
    controls = struct.unpack_from("<6f", data, 16)
    divisor, = struct.unpack_from("<f", data, 40)
    at, tensors = 44, {}
    for _ in range(count):
        length, n = struct.unpack_from("<II", data, at)
        at += 8
        name = data[at:at + length].decode("ascii")
        at += length
        tensors[name] = torch.from_numpy(np.frombuffer(data, "<f2", n, at).astype(np.float32)).to(device)
        at += 2 * n
    return tensors, controls, divisor


def noise(height, width, seed):
    def mix(x):
        x = np.asarray(x, dtype=np.uint32)
        x = (x ^ (x >> 16)) * np.uint32(0x7feb352d)
        x = (x ^ (x >> 15)) * np.uint32(0x846ca68b)
        return x ^ (x >> 16)

    def uniform(x):
        return ((mix(x) >> 8).astype(np.float32) + np.float32(0.5)) / np.float32(16777216)

    with np.errstate(over="ignore"):
        offsets = mix(seed) + np.arange(height * width, dtype=np.uint32) * 4
        a = np.sqrt(-2 * np.log(uniform(offsets)))
        t = np.float32(6.28318530718) * uniform(offsets + 1)
        b = np.sqrt(-2 * np.log(uniform(offsets + 2))) * np.cos(np.float32(6.28318530718) * uniform(offsets + 3))
    result = np.stack((a * np.cos(t), a * np.sin(t), b), axis=-1)
    return torch.from_numpy(result.reshape(height, width, 3).astype(np.float16).astype(np.float32))


def working_extent(height, width):
    ah = 64 * (1 + ((height + 7) // 8) % 2)
    aw = 64 * (1 + ((width + 7) // 8) % 2)
    ph = max(320, (height + ah - 1) // ah * ah)
    pw = max(320, (width + aw - 1) // aw * aw)
    if ph % (4 * ah) == 0 and pw % (4 * aw) == 0:
        pw += aw
    return ph, pw


def mirror_indices(size, padded, device):
    edge = max(1, size - 1)
    i = torch.arange(padded, device=device) % (2 * edge)
    return (edge - (i - edge).abs()).clamp_max(size - 1)


def silu(h):
    t = h.clamp(-4, 4)
    return h * (0.89453125 + t * (0.447265625 - 0.055908203125 * t.abs()))


def attention_exp(logits, is_global):
    if is_global:
        slope, offset, low, high, shift = 0.08953947, 1.70936143, 1.439453125, 1.9775390625, 4
    else:
        slope, offset, low, high, shift = 0.044921875, 1.30078125, 1.03125, 1.5693359375, 5
    ramp = (logits * slope + offset).clamp(low, high)
    bits = (ramp.half().view(torch.int16) & 0x3ff) << shift
    return bits.view(torch.float16).float()


def exponent_of(peak):
    """The engine's power-of-two weight scale: the largest weight lands in [16, 32)."""
    e = 4 - int(np.floor(np.log2(peak))) if peak > 0 else 0
    return min(max(e, -8), 14)


class Model:
    """Layer table of the DWConv model: every linear layer with its shape, group and scale exponent."""

    def __init__(self, path, device="cuda"):
        self.device = device
        self.raw, self.controls, self.divisor = load_weights(path, device)
        self.layers = {}      # name -> (n, k)
        self.group = {}       # name -> names sharing one scale (grouped weights)
        for name in DW_BLOCKS:
            self._block(name, self._channels(name), dw=True)
        for l in range(1, LEVELS):
            self._block(f"encoder.{l}.0", 32 << l, dw=False)
            self._block(f"decoder.{l}.0", 32 << l, dw=False)
        for i in range(8):
            self._block(f"bottleneck.{i}", 1024, dw=False, is_global=True)
        for l in range(LEVELS):
            c = 32 << l
            self.layers[f"down.{l}.weight"] = (2 * c, c)
            self.layers[f"up.{l}.weight"] = (c, 2 * c)
        self.layers["lift.weight"] = (32, 16)
        self.layers["head.weight"] = (4, 32)
        for name, (n, k) in self.layers.items():
            assert self.raw[name].numel() == n * k, name
        self.fp = {name: self.raw[name].reshape(shape) for name, shape in self.layers.items()}
        self.exponent = {}
        for name in self.layers:
            names = self.group.get(name, (name,))
            peak = max(float(self.raw[n].abs().max()) for n in names)
            # The expand weights of the one-pass 32-channel kernels are quantized with a scale of at most 16
            # (engine.cu, layer(): the peak has a floor of 1, NATIVE N11).
            if self.layers[name] == (128, 32) and ".ffn.expand." in name:
                peak = max(peak, 1.0)
            self.exponent[name] = exponent_of(peak)

    @staticmethod
    def _channels(name):
        return 32 if name in ("first", "last") else 32 << int(name.split(".")[1])

    def _block(self, p, c, dw, is_global=False):
        split = c == 512 and not is_global
        groups = 1 if is_global else 8 if split else c // 32
        wide = c if split else 4 * c
        narrow = wide if groups == 1 else c
        self.layers[p + ".ffn.expand.weight"] = (wide, c)
        if split:
            names = tuple(f"{p}.ffn.expand_grouped.weight{g}" for g in range(groups))
            for n in names:
                self.layers[n] = (256, 64)
                self.group[n] = names
        if groups > 1:
            names = tuple(f"{p}.ffn.mid.weight{g}" for g in range(groups))
            for n in names:
                self.layers[n] = (64, 256) if split else (32, 128)
                self.group[n] = names
        self.layers[p + ".ffn.contract.weight"] = (c, narrow)
        self.layers[p + ".attn.project.weight"] = (c, c)
        if dw:
            self.layers[p + ".attn.value.weight"] = (c, c)
        else:
            self.layers[p + ".attn.qkv.weight"] = (3 * c, c)

    def rtn(self, name, w=None):
        """One E4M3 term, round to nearest, at the engine's scale."""
        s = 2.0 ** self.exponent[name]
        return e4m3((self.fp[name] if w is None else w) * s) / s

    def engine_weights(self, onepass_terms=122, fp8_terms=1, global_table=None):
        """The weights as the base engine quantizes them: two-term tensors are taken as exact."""
        table = {}
        for name in self.layers:
            block = name.split(".ffn.")[0].split(".attn.")[0]
            two = name.startswith(("down.", "up.", "lift.", "head."))
            early = block == "first" or block.startswith(("encoder.0.", "decoder.0."))
            if fp8_terms >= 1 and early:
                kind = "expand" if ".expand." in name else "contract" if ".contract." in name else "attn"
                digit = {"expand": onepass_terms // 100, "contract": onepass_terms // 10 % 10, "attn": onepass_terms % 10}[kind]
                two = digit == 2
            if block.startswith("bottleneck") and global_table is not None:
                table[name] = global_table[name]
            else:
                table[name] = self.fp[name] if two else self.rtn(name)
        return table


# Roundings the engine does not do today, for what-if runs (Context.extra): the full-resolution skip between
# `first` and `last` stored as E4M3, and the output of every 32-channel block stored as E4M3.
OPTIONAL = ("skip_full", "store32")


class Context:
    """What a forward pass does at each linear layer and each rounding point."""

    def __init__(self, weights, quant=True, collect=None, off=()):
        self.weights, self.quant, self.collect, self.off = weights, quant, collect, set(off)
        self.tap = None
        self.stats = None
        self.refit = self.record = self.stop = None
        self.extra = set()
        self.record_names = ()
        self.where = ''

    def q(self, x, kind):
        if self.stats is not None:
            a = x.abs()
            row = self.stats.setdefault((self.where, kind), [0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            r = e4m3(x) - x
            row[0] += a.numel(); row[1] += float(a.double().pow(2).sum()); row[2] = max(row[2], float(a.max()))
            row[3] += float((a < 2 ** -6).sum()); row[4] += float((a < 2 ** -10).sum())
            row[5] += float(r.double().pow(2).sum()); row[6] += float(r.double().sum())
        if not self.quant or kind in self.off or (kind in OPTIONAL and kind not in self.extra):
            return x
        return e4m3(x)

    def lin(self, name, x, residual=None):
        """x @ W^T (+ residual: the branch that is added to the layer's output on the state stream)."""
        if self.collect is not None:
            self.collect(name, x)
        if self.refit is not None and name in self.refit.names:
            self.refit.add(name, x, residual)
        y = x @ self.weights[name].t()
        if residual is not None:
            y = y + residual
        if self.record is not None and name in self.record_names:
            self.record[name] = y.half()
        if name == self.stop:
            raise Stop()
        return y


class Stop(Exception):
    """Raised by Context.lin after the layer named by Context.stop: the rest of the pass is not needed."""


class Refit:
    """Sums for the least-squares refit of layers on the rounded path against the FP16 path's outputs:
    for layer `name` with input a (rounded path) and residual branch r (rounded path), and the FP16 path's output
    y (with its own residual), H = sum a a^T and C = sum (y - r) a^T. The weights that minimize
    |y - (W a + r)|^2 are C H^-1."""

    def __init__(self, names, targets):
        self.names, self.targets, self.h, self.c, self.n = set(names), targets, {}, {}, {}

    def add(self, name, a, residual):
        t = self.targets[name].float()
        if residual is not None:
            t = t - residual
        a, t = a.reshape(-1, a.shape[-1]), t.reshape(-1, t.shape[-1])
        if name not in self.h:
            self.h[name] = torch.zeros(a.shape[1], a.shape[1], dtype=torch.float64, device=a.device)
            self.c[name] = torch.zeros(t.shape[1], a.shape[1], dtype=torch.float64, device=a.device)
            self.n[name] = 0
        step = max(1, (1 << 24) // a.shape[1])
        for at in range(0, a.shape[0], step):
            self.h[name] += (a[at:at + step].t() @ a[at:at + step]).double()
            self.c[name] += (t[at:at + step].t() @ a[at:at + step]).double()
        self.n[name] += a.shape[0]


class Hessians:
    """Uncentered second moments E[x x^T] of every linear layer's input, in float64."""

    def __init__(self, names=None):
        self.h, self.n, self.names = {}, {}, names

    def __call__(self, name, x):
        if self.names is not None and name not in self.names:
            return
        flat = x.reshape(-1, x.shape[-1])
        k = flat.shape[1]
        if name not in self.h:
            self.h[name] = torch.zeros(k, k, dtype=torch.float64, device=x.device)
            self.n[name] = 0
        step = max(1, (1 << 24) // k)
        for at in range(0, flat.shape[0], step):
            part = flat[at:at + step]
            self.h[name] += (part.t() @ part).double()
        self.n[name] += flat.shape[0]


def ffn(m, ctx, p, x, c, is_global=False, residual=None):
    split = c == 512 and not is_global
    groups = 1 if is_global else 8 if split else c // 32
    kind = "g" if is_global else "32" if c == 32 else "mid"
    h = ctx.lin(p + ".ffn.expand.weight", x)
    if groups == 1:
        return ctx.lin(p + ".ffn.contract.weight", ctx.q(silu(h), "hidden" + kind), residual)
    shape = h.shape[:-1]
    h = h.reshape(*shape, groups, -1)
    if split:
        h = ctx.q(h, "hidden" + kind)
        h = torch.stack([ctx.lin(f"{p}.ffn.expand_grouped.weight{g}", h[..., g, :]) for g in range(groups)], dim=-2)
    h = ctx.q(silu(h), "hidden" + kind)
    h = torch.stack([ctx.lin(f"{p}.ffn.mid.weight{g}", h[..., g, :]) for g in range(groups)], dim=-2)
    h = ctx.q(h.reshape(*shape, c), "hidden" + kind)
    return ctx.lin(p + ".ffn.contract.weight", h, residual)


def store(ctx, x, c):
    """The state is E4M3 in memory from 64 to 512 channels, FP16 at 32 and 1024."""
    return ctx.q(x, "state_mid") if 64 <= c <= 512 else x


def operand(ctx, x, c):
    return ctx.q(x, "state32" if c == 32 else "state_g" if c == 1024 else "state_mid")


def dw_block(m, ctx, p, x, c):
    ctx.where = p
    x = store(ctx, ffn(m, ctx, p, operand(ctx, x, c), c, residual=x * m.raw[p + ".ffn_gain"]), c)
    kind = "32" if c == 32 else "mid"
    v = ctx.q(ctx.lin(p + ".attn.value.weight", operand(ctx, x, c)), "value" + kind)
    taps = m.raw[p + ".attn.dwconv.weight"].reshape(c, 1, 3, 3)
    conv = F.conv2d(v.permute(2, 0, 1)[None], taps, padding=1, groups=c)[0].permute(1, 2, 0)
    out = store(ctx, ctx.lin(p + ".attn.project.weight", ctx.q(conv, "conv" + kind), x * m.raw[p + ".attn_gain"]), c)
    return ctx.q(out, "store32") if c == 32 else out


def window_block(m, ctx, p, x, c, shift):
    ctx.where = p
    x = store(ctx, ffn(m, ctx, p, operand(ctx, x, c), c, residual=x * m.raw[p + ".ffn_gain"]), c)
    heads = c // 32
    qkv = ctx.lin(p + ".attn.qkv.weight", operand(ctx, x, c))
    height, width, _ = qkv.shape
    top, left = shift
    rows, cols = (height + top + 7) // 8, (width + left + 7) // 8
    qkv = F.pad(qkv, (0, 0, left, cols * 8 - width - left, top, rows * 8 - height - top))
    w = qkv.reshape(rows, 2, 4, cols, 2, 4, 3 * c).permute(0, 3, 1, 4, 2, 5, 6).reshape(-1, 64, heads, 3, 32)
    w = w.permute(3, 0, 2, 1, 4)
    q, k, v = w[0], w[1], w[2]                       # [windows, heads, 64, 32]
    temperature = m.raw[p + ".attn.temperature"].reshape(1, heads, 1, 1)
    q = ctx.q(F.normalize(q, dim=-1, eps=2 ** -7) * temperature, "attn")
    k = ctx.q(F.normalize(k, dim=-1, eps=2 ** -7), "attn")
    v = ctx.q(v, "attn")
    bias = m.raw[p + ".attn.bias"].reshape(1, heads, 64, 64)
    out = torch.empty_like(v)
    step = max(1, (1 << 22) // (heads * 64 * 64) * 8)
    for at in range(0, q.shape[0], step):
        weights = attention_exp(q[at:at + step] @ k[at:at + step].transpose(-2, -1) + bias, False)
        total = weights.sum(-1, keepdim=True).clamp_min(2 ** -14)
        weights = ctx.q(weights * (64 / total), "attn") / 64
        out[at:at + step] = weights @ v[at:at + step]
    context = out.transpose(1, 2).reshape(rows, cols, 2, 2, 4, 4, c).permute(0, 2, 4, 1, 3, 5, 6)
    context = context.reshape(rows * 8, cols * 8, c)[top:top + height, left:left + width]
    return store(ctx, ctx.lin(p + ".attn.project.weight", ctx.q(context, "attn"), x * m.raw[p + ".attn_gain"]), c)


def global_block(m, ctx, p, x):
    ctx.where = p
    c, heads = 1024, 32
    x = ffn(m, ctx, p, operand(ctx, x, c), c, True, residual=x * m.raw[p + ".ffn_gain"])
    height, width, _ = x.shape
    qkv = ctx.lin(p + ".attn.qkv.weight", operand(ctx, x, c)).reshape(height * width, 3, heads, 32).permute(1, 2, 0, 3)
    q, k, v = qkv[0], qkv[1], qkv[2]                 # [heads, tokens, 32]
    scale = m.raw[p + ".attn.temperature"].reshape(heads, 1, 1) * 32 ** 0.5
    q = ctx.q(F.normalize(q, dim=-1, eps=2 ** -7) * scale, "attn_g")
    k = ctx.q(F.normalize(k, dim=-1, eps=2 ** -7), "attn_g")
    v = ctx.q(v / 16, "attn_g") * 16
    weights = ctx.q(attention_exp(q @ k.transpose(-2, -1), True) * 4, "attn_g")
    total = weights.sum(-1, keepdim=True).clamp_min(2 ** -14)
    context = ((weights @ v) / total).transpose(0, 1).reshape(height, width, c)
    return ctx.lin(p + ".attn.project.weight", ctx.q(context, "attn_g"), x * m.raw[p + ".attn_gain"])


def pool(x):
    return F.avg_pool2d(x.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)


def upsample(x):
    return F.interpolate(x.permute(2, 0, 1)[None], scale_factor=2, mode="bilinear", align_corners=False)[0].permute(1, 2, 0)


def features(m, frame, seed=1):
    """frame: uint8 [H, W, 3] tensor on the device -> (color [H, W, 3] in 0..1, features [PH, PW, 16])."""
    height, width, _ = frame.shape
    ph, pw = working_extent(height, width)
    color = frame.float() / 255
    y, x = mirror_indices(height, ph, frame.device), mirror_indices(width, pw, frame.device)
    padded = color[y][:, x]
    both = torch.cat((padded, padded), dim=-1)
    controls = torch.tensor(m.controls, device=frame.device).expand(ph, pw, 6)
    n = noise(ph, pw, seed).to(frame.device)
    return color, torch.cat((n, torch.ones_like(n[..., :1]), (both - 0.5) / 8, controls), dim=-1)


@torch.no_grad()
def forward(m, ctx, frame, seed=1):
    """Returns the output image as float [H, W, 3] in 0..1 (before 8-bit rounding)."""
    height, width, _ = frame.shape
    color, feats = features(m, frame, seed)
    full = dw_block(m, ctx, "first", ctx.lin("lift.weight", feats), 32)
    x = pool(full)
    skips = []
    for l in range(LEVELS):
        c = 32 << l
        if l == 0:
            x = dw_block(m, ctx, "encoder.0.0", x, c)
        else:
            x = window_block(m, ctx, f"encoder.{l}.0", x, c, (0, 0))
        x = dw_block(m, ctx, f"encoder.{l}.1", x, c)
        skips.append(x)
        pooled = pool(x)
        if l > 0:
            pooled = ctx.q(pooled, "resample")       # level 0 feeds its down linear as two E4M3 terms
        x = store(ctx, ctx.lin(f"down.{l}.weight", pooled), 2 * c)
    for i in range(8):
        x = global_block(m, ctx, f"bottleneck.{i}", x)
    for l in reversed(range(LEVELS)):
        c = 32 << l
        up = upsample(ctx.lin(f"up.{l}.weight", ctx.q(x, "resample")))
        x = store(ctx, up + skips[l] * m.raw[f"skip_gain.{l}"], c)
        if l == 0:
            x = dw_block(m, ctx, "decoder.0.0", x, c)
        else:
            x = window_block(m, ctx, f"decoder.{l}.0", x, c, (0, 4))
        x = dw_block(m, ctx, f"decoder.{l}.1", x, c)
    x = upsample(x * m.raw["main_gain"]) + ctx.q(full, "skip_full") * m.raw["full_skip_gain"]
    x = dw_block(m, ctx, "last", x, 32)[:height, :width]
    if ctx.tap is not None:
        ctx.tap["last"] = x
    head = ctx.lin("head.weight", x)
    return (color + head[..., :3] / m.divisor).clamp(0, 1)


def calibration_crop(path, index, augment, device="cuda", size=(576, 960)):
    """Crop number `index` of the refit's calibration set: a window of the 1080p frame at native scale. With
    `augment`, half of the crops are changed so that the refit also sees inputs unlike the game footage:
    photometric changes, added noise, a synthetic picture, noise blended over the frame."""
    rng = np.random.default_rng(1000 + index)
    picture = np.asarray(Image.open(path).convert("RGB").resize((1920, 1080), Image.LANCZOS)).astype(np.float32)
    y, x = int(rng.integers(0, 1080 - size[0] + 1)), int(rng.integers(0, 1920 - size[1] + 1))
    a = picture[y:y + size[0], x:x + size[1]]
    kind = index % 8 if augment else 0
    if kind == 4:
        choice = (index // 8) % 4
        a = (255 - a, 255 * (a / 255) ** 0.4, 255 * (a / 255) ** 2.2, a[..., ::-1] * 0.25 + 0)[choice]
    elif kind == 5:
        a = a + rng.normal(0, 24, a.shape)
    elif kind == 6:
        yy, xx = np.mgrid[0:size[0], 0:size[1]].astype(np.float32)
        a = np.empty_like(a)
        for c in range(3):
            fx, fy, phase = rng.uniform(-6, 6) / size[1], rng.uniform(-6, 6) / size[0], rng.uniform(0, 6.28)
            a[..., c] = 127.5 + 127.5 * np.sin(6.2832 * (fx * xx + fy * yy) + phase)
        for _ in range(12):
            h, w = int(rng.integers(16, 200)), int(rng.integers(16, 300))
            top, left = int(rng.integers(0, size[0] - h)), int(rng.integers(0, size[1] - w))
            a[top:top + h, left:left + w] = rng.integers(0, 256, 3)
    elif kind == 7:
        alpha = (1.0, 0.5)[(index // 8) % 2]
        a = (1 - alpha) * a + alpha * rng.integers(0, 256, a.shape)
    return torch.from_numpy(np.clip(np.rint(a), 0, 255).astype(np.uint8)).to(device)


def load_frame(path, device="cuda", width=1920, height=1080):
    picture = Image.open(path).convert("RGB").resize((width, height), Image.LANCZOS)
    return torch.from_numpy(np.asarray(picture).copy()).to(device)


def to_codes(image):
    return (image * 255).round().clamp(0, 255)


def compare(a, b):
    """8-bit code tensors -> (MSE on a 0..1 scale, mean absolute, mean signed a - b in codes)."""
    d = a.double() - b.double()
    return float((d / 255).pow(2).mean()), float(d.abs().mean()), float(d.mean())


class gpu_lock:
    """The agents' GPU lock (tools/gpu.sh: a directory that exists while somebody uses the GPU), for long runs
    that take it piece by piece instead of holding it for minutes."""

    def __enter__(self):
        import sys, time
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gpu_lock import GpuLock   # the main working tree's lock, in order of arrival
        self.lock = GpuLock("check", need=5000).__enter__()   # its speed does not matter; PyTorch may take most of the card
        self.since = time.time()
        return self

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        self.lock.__exit__()
        import time
        # leave the card a moment between two holds of a long run (the queue itself is fair)
        time.sleep(min(5.0, 0.5 + time.time() - self.since))
