"""Merge LoRA weights into a compact checkpoint, so that native/export.py takes the result as it is.

usage:  python tools/lora_merge.py <checkpoint.pt> <output.pt> --lora <file> <strength> [--lora <file> <strength> ...]

Each LoRA adds  strength * alpha / rank * B @ A  to the tensors it names. The layout a LoRA file will have is not known
yet, so the common ones are read:
  names    lora_A / lora_B, lora_down / lora_up (with .weight, an adapter name, or a torch parametrization around them),
           prefixes such as base_model.model., and names with "_" for "."
  alpha    <module>.alpha in the file, "alpha" or "lora_alpha" beside the tensors, or PEFT's adapter_config.json; else --alpha;
           else alpha = rank, and the output says so
  grouped  A [G,r,I] and B [G,O,r], for a linear stored as [G,O,I] or split in weight0, weight1, ...
  3x3      A [r,I,h,w] and B [O,r,1,1], when their product has the shape of the weight itself
Anything else stops the merge before a file is written: a name that matches no weight, a shape that does not fit, half a pair.

Computed in FP32, stored in each tensor's own type. The output holds "model" and "meta" only: an optimizer state belongs to the
weights before the merge. A bare state dict has no "meta", which export.py needs: give a checkpoint that has it with --meta-from.
"""
import argparse, hashlib, json, math, os, re, sys
from pathlib import Path

import torch

PREFIXES = ("base_model.", "model.", "module.", "_orig_mod.", "diffusion_model.", "transformer.", "lora_unet_", "lora.")
PAIR = re.compile(r"^(.+?)\.(?:lora_?(A|B|a|b|down|up))(?:\.(?!(?:weight|bias)$)([^.]+))?(?:\.weight)?$")
ALPHA = re.compile(r"^(.+?)\.(?:lora_)?alpha(?:\.[^.]+)?$")
CONTAINERS = ("model", "state_dict", "lora", "lora_state_dict", "lora_weights", "weights")
CALIBRATION = """
CALIBRATION FILES: .qcal, .gcal and .i8cal belong to ONE set of weights. None made before this merge may lie beside the new weight file:
  .qcal    can hold the rounded weights themselves: an old one puts the weights from before the merge back on the FP8 path
  .gcal    the rounding offsets of the global blocks, measured on the old weights
  .i8cal   the INT8 steps of the RTX 30: old steps are plausible, pass the self-check and give a worse picture without a word
Make them again from the exported file: docs/NATIVE.md N11 (.qcal, .gcal), docs/QUANTIZATION.md Q6 (.i8cal), then the quality gate."""


class Refused(Exception):
    pass


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def is_tensors(value):
    return isinstance(value, dict) and bool(value) and all(isinstance(v, torch.Tensor) for v in value.values())


def load(path):
    if path.suffix == ".safetensors":
        try:
            from safetensors import safe_open
        except ImportError:
            raise Refused(f"{path.name}: the package 'safetensors' is not installed (pip install safetensors), or give a .pt")
        with safe_open(str(path), "pt") as file:
            return {**{name: file.get_tensor(name) for name in file.keys()}, "metadata": dict(file.metadata() or {})}
    try:
        return torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except OSError:
        raise
    except Exception as error:   # an old format, a pickle that weights_only does not allow, a broken file
        raise Refused(f"{path.name}: PyTorch cannot read it safely: {str(error).splitlines()[0][:200]}")


def number(value):
    """A finite float from a number, a one-element tensor or a string (safetensors metadata), else None."""
    try:
        value = float(value.item() if isinstance(value, torch.Tensor) else value)
        return value if math.isfinite(value) else None
    except (TypeError, ValueError, RuntimeError):
        return None


def read_lora(path):
    """The file as {name: tensor}, its global alpha (or None), rank -> divisor, and the hash of its base when it carries one."""
    data = load(path)
    if not isinstance(data, dict):
        raise Refused(f"{path.name}: not a dictionary of tensors")
    inside = [key for key in CONTAINERS if is_tensors(data.get(key))]
    if len(inside) > 1:
        raise Refused(f"{path.name}: several sets of tensors ({', '.join(inside)}), which one is meant?")
    if inside:
        tensors, extras = data[inside[0]], {k: v for k, v in data.items() if k != inside[0]}
    else:
        tensors = {k: v for k, v in data.items() if isinstance(v, torch.Tensor)}
        extras = {k: v for k, v in data.items() if k not in tensors}
        for key in [k for k in tensors if k in ("alpha", "lora_alpha") and number(tensors[k]) is not None]:   # the file's own, stored as a tensor
            extras[key] = number(tensors.pop(key))
        # a plain number can be a module's alpha
        for key in [k for k, v in extras.items() if ALPHA.match(k) and number(v) is not None]:
            tensors[key] = torch.tensor(float(extras.pop(key)))
    if not tensors:
        raise Refused(f"{path.name}: no tensors found at the top or under {', '.join(CONTAINERS)}; keys: {', '.join(map(str, data))[:300]}")
    for key, value in extras.items():
        if key in ("alpha", "lora_alpha") and number(value) is not None:
            continue
        if isinstance(value, torch.Tensor) or is_tensors(value):
            raise Refused(f"{path.name}: tensors under '{key}' that would not be merged")

    alpha, base, rslora, found = None, None, False, []
    settings = [extras] + [v for v in extras.values() if isinstance(v, dict)]
    config = path.with_name("adapter_config.json")
    if path.stem != "adapter_model" and config.exists():
        raise Refused(f"{config.name} lies beside {path.name}: if it belongs to it, the file has to be named adapter_model; else move one of them")
    if config.exists():
        peft = json.loads(config.read_text(encoding="utf-8"))
        for key in ("alpha_pattern", "rank_pattern", "use_dora", "fan_in_fan_out"):
            if peft.get(key):
                raise Refused(f"{config.name}: '{key}' is set and not supported")
        rslora = bool(peft.get("use_rslora"))
        settings.append(peft)
    for group in settings:
        found += [number(group[key]) for key in ("alpha", "lora_alpha") if key in group]
        base = group.get("base_sha256", base)
    if found:
        if None in found or len(set(found)) > 1:
            raise Refused(f"{path.name}: its global alpha is not one number: {found}")
        alpha = found[0]
    if extras:
        print(f"  beside the tensors, not merged: {', '.join(map(str, extras))}")
    return tensors, alpha, (math.sqrt if rslora else float), base


def targets(name, state):
    """The weights of the checkpoint a LoRA's module name means: one tensor, or the parts of a split grouped linear."""
    split = re.search(r"^(.*)\.parametrizations\.(weight\d*)(?:\.\d+)?$", name)
    name = f"{split[1]}.{split[2]}" if split else name
    names = [name]
    while True:
        prefix = next((p for p in PREFIXES if name.startswith(p)), None)
        if prefix is None:
            break
        name = name[len(prefix):]
        names.append(name)
    flat = {}
    for key in state:
        for form in (key, re.sub(r"\.weight\d*$", "", key)):
            flat.setdefault(form.replace(".", "_"), set()).add(form)
    for name in names:
        forms = flat.get(name, ())
        if len(forms) > 1:
            raise Refused(f"'{name}' could be {' or '.join(sorted(forms))}")
        for form in (name, *forms):
            if form in state:
                return [form]
            if form + ".weight" in state:
                return [form + ".weight"]
            parts = [key for key in state if re.fullmatch(re.escape(form) + r"\.weight\d+", key)]
            if parts:
                parts.sort(key=lambda key: int(re.search(r"\d+$", key)[0]))
                if [int(re.search(r"\d+$", key)[0]) for key in parts] != list(range(len(parts))):
                    raise Refused(f"{form}: its parts in the checkpoint are not numbered 0 to {len(parts) - 1}")
                return parts
    return None


def product(name, down, up, shape):
    """B @ A in FP32 with exactly the shape of the weight, and the rank."""
    def refuse(why):
        raise Refused(f"{name}: {why} (A {list(down.shape)}, B {list(up.shape)}, weight {list(shape)})")
    if not (down.is_floating_point() and up.is_floating_point()):
        refuse("not floating-point tensors")
    if not (torch.isfinite(down).all() and torch.isfinite(up).all()):
        refuse("values that are not finite")
    down, up = down.float(), up.float()
    if len(shape) in (2, 3) and down.dim() == up.dim() == len(shape):
        rank = down.shape[-2]
        if rank == 0 or up.shape[-1] != rank:
            refuse("the ranks of A and B differ")
        if (*up.shape[:-1], down.shape[-1]) != tuple(shape) or down.shape[:-2] != up.shape[:-2]:
            refuse("the product does not have the weight's shape")
        return up @ down, rank
    if len(shape) == 4 and down.dim() == up.dim() == 4:
        rank = down.shape[0]
        if rank == 0 or up.shape[1:] != (rank, 1, 1):
            refuse("B is not [outputs, rank, 1, 1]")
        if (up.shape[0], *down.shape[1:]) != tuple(shape):
            refuse("the product does not have the weight's shape")
        return (up.flatten(1) @ down.flatten(1)).reshape(shape), rank
    refuse("dimensions that do not go together")


def plan(path, tensors, alpha, divisor, state):
    """Every change one file makes, {weight: delta at strength 1}. Every tensor of the file is used or the file is refused."""
    pairs, alphas, unknown = {}, {}, []
    for key, value in tensors.items():
        pair, single = PAIR.match(key), ALPHA.match(key)
        name = (pair or single)[1] if pair or single else None
        weights = targets(name, state) if name else None
        if weights is None:
            unknown.append(key)
        elif pair:
            side = "A" if pair[2] in ("A", "a", "down") else "B"
            entry = pairs.setdefault(tuple(weights), {})
            if side in entry:
                raise Refused(f"{path.name}: {name} has two tensors for {side} (two adapters in one file?)")
            entry[side] = (key, value)
        else:
            if tuple(weights) in alphas or number(value) is None:
                raise Refused(f"{path.name}: {key} is given twice or is not one number")
            alphas[tuple(weights)] = number(value)
    if unknown:
        raise Refused(f"{path.name}: {len(unknown)} of {len(tensors)} tensors match nothing in the checkpoint:\n    " + "\n    ".join(unknown[:20])
                      + ("\n    ..." if len(unknown) > 20 else ""))
    lonely = [str(weights[0]) for weights in alphas if weights not in pairs]
    lonely += [entry[side][0] for entry in pairs.values() for side in entry if len(entry) == 1]
    if lonely:
        raise Refused(f"{path.name}: half a pair, or an alpha without one: {', '.join(lonely)}")
    if not pairs:
        raise Refused(f"{path.name}: no LoRA pair in it")

    changes = {}
    for weights, entry in pairs.items():
        shapes = {tuple(state[w].shape) for w in weights}
        if len(shapes) > 1:
            raise Refused(f"{weights[0]}: the parts of the grouped weight differ in shape")
        shape = shapes.pop()
        shape = (len(weights), *shape) if re.search(r"\.weight\d+$", weights[0]) and entry["A"][1].dim() == len(shape) + 1 else shape
        if len(weights) > 1 and len(shape) != 3:
            raise Refused(f"{weights[0]}: a grouped linear of {len(weights)} parts needs A [G,r,I] and B [G,O,r], "
                          f"got A {list(entry['A'][1].shape)}, B {list(entry['B'][1].shape)}")
        delta, rank = product(entry["A"][0], entry["A"][1], entry["B"][1], shape)
        own = alphas.get(weights, alpha)
        delta = delta * (1.0 if own is None else own / divisor(rank))
        for index, weight in enumerate(weights):
            if weight in changes:
                raise Refused(f"{path.name}: {weight} is changed twice, whole and by its parts")
            changes[weight] = (delta[index] if len(weights) > 1 or len(shape) > state[weight].dim() else delta, rank, own)
    return changes


def merge(checkpoint, loras, default_alpha=None, meta_from=None):
    data = load(checkpoint)
    bare = is_tensors(data)
    if not bare and not (isinstance(data, dict) and is_tensors(data.get("model"))):
        raise Refused(f"{checkpoint.name}: neither a checkpoint with 'model' nor a state dict")
    state = dict(data if bare else data["model"])
    meta = None if bare else data.get("meta")
    if meta_from:
        if meta is not None:
            raise Refused("--meta-from is for a checkpoint without a 'meta' of its own")
        source = load(meta_from)
        meta = source.get("meta") if isinstance(source, dict) else None
        if meta is None or {k: v.shape for k, v in source["model"].items()} != {k: v.shape for k, v in state.items()}:
            raise Refused(f"{meta_from.name}: no 'meta', or not the same tensors as {checkpoint.name}")
    base = sha256(checkpoint)
    print(f"base: {checkpoint.name}, {len(state)} tensors, sha256 {base[:16]}")

    sums, record = {}, []
    for path, strength in loras:
        print(f"LoRA: {path.name}, strength {strength:g}")
        tensors, alpha, divisor, trained_on = read_lora(path)
        if trained_on and str(trained_on).lower() != base:
            print(f"  WARNING: trained on another base, sha256 {str(trained_on)[:16]}")
        changes = plan(path, tensors, alpha if alpha is not None else default_alpha, divisor, state)
        if any(own is None for _, _, own in changes.values()):
            print("  NO ALPHA in the file and no --alpha: alpha = rank is ASSUMED, so B @ A is added at the strength given")
        for weight, (delta, rank, own) in changes.items():
            size = delta.norm().item() * abs(strength) / max(state[weight].float().norm().item(), 1e-30)
            print(f"  {weight:42s} {str(tuple(delta.shape)):16s} rank {rank:<4d} alpha {'-' if own is None else format(own, 'g'):6s} change {100 * size:.3g} %")
            if strength:   # strength 0 leaves the very same bits
                sums[weight] = sums.get(weight, 0) + strength * delta
        print(f"  {len(changes)} weights, all {len(tensors)} tensors of the file used")
        record.append({"file": path.name, "sha256": sha256(path), "strength": strength, "weights": len(changes)})

    for weight, delta in sums.items():
        old = state[weight]
        if not old.is_floating_point():
            raise Refused(f"{weight}: not a floating-point weight")
        new = (old.float() + delta).to(old.dtype)
        if not torch.isfinite(new.to(torch.float16)).all():   # what export.py writes
            raise Refused(f"{weight}: values outside FP16 after the merge")
        state[weight] = new.contiguous()
    print(f"changed: {len(sums)} of {len(state)} tensors")
    if meta is None:
        print("WARNING: no 'meta': the result is a bare state dict, which native/export.py refuses (--meta-from)")
        return state
    return {"model": state, "meta": {**meta, "lora_merge": {"base_sha256": base, "loras": record}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--lora", nargs=2, action="append", required=True, metavar=("FILE", "STRENGTH"))
    parser.add_argument("--alpha", type=float, help="alpha of every LoRA that does not carry its own")
    parser.add_argument("--meta-from", type=Path, metavar="CHECKPOINT", help="where a bare state dict takes its 'meta' from")
    args = parser.parse_args()
    part = args.output.with_name(args.output.name + ".part")
    try:
        loras = [(Path(path), number(strength)) for path, strength in args.lora]
        if any(strength is None for _, strength in loras) or (args.alpha is not None and number(args.alpha) is None):
            raise Refused("a strength and --alpha are finite numbers")
        if args.output.exists() or part.exists():
            raise Refused(f"{args.output} (or its .part) exists: not overwritten")
        result = merge(args.checkpoint, loras, args.alpha, args.meta_from)
        try:
            torch.save(result, part)
            os.rename(part, args.output)
        except BaseException:
            part.unlink(missing_ok=True)
            raise
    except (Refused, OSError) as error:
        print(f"REFUSED, nothing written: {error}", file=sys.stderr)
        return 1
    print(f"written: {args.output}\n{CALIBRATION}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
