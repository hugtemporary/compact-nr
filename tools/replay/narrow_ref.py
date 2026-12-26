"""The PyTorch reference with the ends of the narrow network: `first`, encoder.0.0, encoder.0.1 and `last` in 16 channels, from
the "fp16.*" tensors of a .narrow file (native/narrow_file.cuh). What the FP16 path is compared with when it runs with that file
(replay.py --narrow): the same FP16 tensors, PyTorch's arithmetic, no FP8 anywhere.
    model = narrow_ref.narrow(compare.reference_model(...), "final16.narrow")
    model.narrow_factors = (main_gain, full_skip, skip[0])     # nr_set_params' factors on the merges, 1 by default"""
import struct
import types
import numpy as np
import torch
import torch.nn.functional as F


def load(path):
    """{name: array} of a .narrow file."""
    data = open(path, "rb").read()
    magic, version, count = struct.unpack_from("<8sII", data, 0)
    if magic != b"CNRNARR\0" or version != 1:
        raise ValueError("not a .narrow file")
    at, out = 16, {}
    for _ in range(count):
        length, = struct.unpack_from("<I", data, at)
        name = data[at + 4:at + 4 + length].decode("ascii")
        kind, rows, columns = struct.unpack_from("<III", data, at + 4 + length)
        at += 16 + length
        kind = (np.float32, np.float16, np.uint8)[kind]
        out[name] = np.frombuffer(data, kind, rows * columns, at).reshape(rows, columns)
        at += out[name].nbytes
    return out


def silu(x):
    t = x.clamp(-4, 4)
    return x * (0.89453125 + t * (0.447265625 - 0.055908203125 * t.abs()))


def narrow(model, path):
    device, dtype = model.lift.weight.device, model.lift.weight.dtype
    weights = {name[5:]: torch.from_numpy(a.copy()).to(device, dtype) for name, a in load(path).items() if name.startswith("fp16.")}
    if "first.expand" not in weights:
        raise ValueError("the .narrow file has no fp16 tensors")

    def conv(v, taps):
        return F.conv2d(v.movedim(-1, 1), taps.reshape(-1, 1, 3, 3), padding=1, groups=taps.shape[0]).movedim(1, -1)

    def feed(p, x, gain):
        w = lambda name: weights[f"{p}.{name}"]
        z = silu(F.linear(x, w("expand"))) @ w("contract").t() + F.linear(x, w("linear")) + gain
        return z, conv(F.linear(z, w("value")), w("taps"))

    def block(p, x):
        w = lambda name: weights[f"{p}.{name}"]
        z, c = feed(p, x, 0 if p == "first" else x * w("gain")[0])
        return z * w("gain2")[0] + F.linear(c, w("project")) + F.linear(z, w("linear2"))

    pool = lambda x: F.avg_pool2d(x.movedim(-1, 1), 2).movedim(1, -1)

    def forward(self, input_frame, warped_frame=None, *, noise=None, return_logit=False, history_valid=None, blend_multiplier=1.0, **_):
        _, _, height, width = input_frame.shape
        frame = input_frame.to(dtype=dtype)
        previous = frame if warped_frame is None else warped_frame.to(frame)
        ph, pw = self.working_extent(height, width)
        mirror = lambda size, padded: ((size - 1) - (torch.arange(padded, device=device) % (2 * (size - 1)) - (size - 1)).abs())
        color = torch.cat((frame, previous), dim=1)[:, :, mirror(height, ph)][:, :, :, mirror(width, pw)].movedim(1, -1)
        noise = noise.to(color)
        controls = color.new_tensor(self.controls).expand(1, ph, pw, 6)
        full = block("first", torch.cat((noise, torch.ones_like(noise[..., :1]), (color - 0.5) / 8, controls), dim=-1))
        state = block("encoder.0.1", block("encoder.0.0", pool(full)))
        x, skips = F.linear(pool(state), weights["down.0"]), [None]
        for blocks, down in list(zip(self.encoder, self.down))[1:]:
            for b in blocks: x = b(x, None, False)
            skips.append(x)
            x = down(pool(x), is_first_microbatch=None)
        for b in self.bottleneck: x = b(x, None, False)
        for level in reversed(range(1, len(skips))):
            x = self.upsample(self.up[level](x, is_first_microbatch=None)) + skips[level] * self.skip_gain[level]
            for b in self.decoder[level]: x = b(x, None, False)
        x = self.upsample(self.up[0](x, is_first_microbatch=None)) + F.linear(state, weights["decoder.0.0.skip"]) * self.narrow_factors[2]
        x = self.decoder[0][0](x, None, False)
        d = self.decoder[0][1]
        z = d.ffn(x, None) + x * d.ffn_gain                     # its state behind the feed-forward and its convolution, straight to 16 channels
        c = d.attn.dwconv(d.attn.value(z, is_first_microbatch=None).movedim(-1, 1)).movedim(1, -1)
        low = self.upsample(F.linear(torch.cat((c, z), -1), weights["decoder.0.1.out"])) * self.narrow_factors[0]
        full = full * self.narrow_factors[1]
        z, c = feed("last", torch.cat((low, full), -1), low * weights["last.gain"][0])
        head = F.linear(torch.cat((c, z), -1), weights["last.head"])[:, :height, :width].movedim(-1, 1).float()
        neural = (frame.float() + head[:, :3] / self.rgb_divisor).clamp(0, 1)
        logit = head[:, 3:4]
        if return_logit: return neural, logit
        if warped_frame is not None and history_valid is not None and blend_multiplier != 0:
            weight = (logit.sigmoid() * self.blend_scale.float() * blend_multiplier).clamp(0, 1)
            neural = torch.lerp(neural, previous.float(), torch.where(history_valid.bool(), weight, 0.0)).clamp(0, 1)
        return neural

    model.narrow_factors = (1.0, 1.0, 1.0)
    model.forward = types.MethodType(forward, model)
    return model
