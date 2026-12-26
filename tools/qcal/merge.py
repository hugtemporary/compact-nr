"""One weight file for every path (DECISIONS D49): the model with its calibrated tensors in place of the originals.

    python tools/qcal/merge.py <weights> <out folder> [--bytes]

Reads <weights> and <weights>.qcal (tools/qcal/gptq.py) and writes into <out folder>, under the same file name:
  <name>        the model file where every tensor of the .qcal replaces the model's own;
  <name>.qcal   a header without tensors: it tells the engine that the weights are on the E4M3 grid as they are, and
                carries the term counts of the .qcal that was merged;
  <name>.gcal, <name>.i8cal   copies, when they are there.
The FP8 path packs these weights as it packed the .qcal's; the FP16 path, which ran the model's own weights, now runs
the same rounded ones.

--bytes  writes the model file as "CNRE4M3" instead of "CNRFP16": a tensor whose every value is an E4M3 number at one
         power-of-two scale is stored as one byte per value, the others as FP16. The engine expands it to the same
         bits (native/engine.cu, load); the file is about half the size. The Python tools read "CNRFP16" only.
A .qcal that has no tensors (weights merged already, or trained for FP8) is copied as it is.
Standard library only.
"""
import array, math, shutil, struct, sys
from pathlib import Path

MODEL_HEADER = 44   # magic[8], version, count, controls[6], divisor (native/engine.cu, ModelHeader)
QCAL_HEADER = 32    # magic[8], version, count, four term counts


def tensors(data, offset, count):
    out = []
    for _ in range(count):
        name_size, elements = struct.unpack_from("<II", data, offset)
        name = data[offset + 8:offset + 8 + name_size]
        start = offset + 8 + name_size
        out.append((name, elements, data[start:start + 2 * elements]))
        offset = start + 2 * elements
    if offset != len(data):
        sys.exit("unexpected data after the last tensor")
    return out


def decode_e4m3(code):
    """As Engine::decode_e4m3."""
    exponent, m = (code >> 3) & 15, code & 7
    a = math.ldexp(1 + m / 8, exponent - 7) if exponent else math.ldexp(m, -9)
    return -a if code & 0x80 else a


def half_bits(value):
    """The FP16 bits of a value, or None when FP16 does not hold it exactly."""
    try:
        bits = struct.pack("<e", value)
    except OverflowError:
        return None
    return bits if struct.unpack("<e", bits)[0] == value else None


def as_bytes(body):
    """(exponent, one E4M3 byte per value) when the tensor lies on one E4M3 grid, else None."""
    values = array.array("H"); values.frombytes(body)
    present = set(values)
    peak = max(abs(struct.unpack("<e", struct.pack("<H", v))[0]) for v in present)
    if not peak or not math.isfinite(peak):
        return None
    first = 4 - math.floor(math.log2(peak))   # the engine's rule: the largest weight in [16, 32)
    for exponent in (first, first + 1, first - 1, first + 2, first - 2):
        if not -128 <= exponent <= 127:
            continue
        code_of = {}
        for code in range(256):
            if code & 0x7F == 0x7F:
                continue   # not a number
            bits = half_bits(math.ldexp(decode_e4m3(code), -exponent))
            if bits is not None:
                code_of.setdefault(struct.unpack("<H", bits)[0], code)
        if present <= code_of.keys():
            table = bytearray(65536)
            for bits, code in code_of.items():
                table[bits] = code
            # two bytes in, one out: translate the low and the high byte through a 65536-entry table
            return exponent, bytes(table[v] for v in values)
    return None


def main():
    arguments = [a for a in sys.argv[1:] if a != "--bytes"]
    if len(arguments) != 2:
        sys.exit(__doc__)
    packed = "--bytes" in sys.argv
    weights, folder = Path(arguments[0]), Path(arguments[1])
    model = weights.read_bytes()
    qcal = Path(str(weights) + ".qcal").read_bytes()
    if model[:8] != b"CNRFP16\0" or qcal[:8] != b"CNRQCAL\0":
        sys.exit("not a CNRFP16 model file with its .qcal")
    count = struct.unpack_from("<I", model, 12)[0]
    calibrated = {name: (elements, body) for name, elements, body in tensors(qcal, QCAL_HEADER, struct.unpack_from("<I", qcal, 12)[0])}
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / weights.name).resolve() == weights.resolve():
        sys.exit("the out folder is the weights' own folder")
    replaced = stored = 0
    with open(folder / weights.name, "wb") as out:
        out.write((b"CNRE4M3\0" if packed else b"CNRFP16\0") + model[8:MODEL_HEADER])
        for name, elements, body in tensors(model, MODEL_HEADER, count):
            if name in calibrated:
                if calibrated[name][0] != elements:
                    sys.exit(f"{name.decode()}: the .qcal has another size")
                body = calibrated[name][1]
                replaced += 1
            out.write(struct.pack("<II", len(name), elements) + name)
            if packed:
                form = as_bytes(body) if elements >= 64 else None
                if form:
                    stored += 1
                    out.write(struct.pack("<Bb", 1, form[0]) + form[1])
                    continue
                out.write(struct.pack("<Bb", 0, 0))
            out.write(body)
    terms = struct.unpack_from("<4i", qcal, 16)
    Path(str(folder / weights.name) + ".qcal").write_bytes(struct.pack("<8sII4i", b"CNRQCAL\0", 1, 0, *terms))
    for suffix in (".gcal", ".i8cal"):
        if Path(str(weights) + suffix).is_file():
            shutil.copyfile(str(weights) + suffix, str(folder / weights.name) + suffix)
    size = (folder / weights.name).stat().st_size
    print(f"{folder / weights.name}: {replaced} of {count} tensors taken from the .qcal"
          + (f", {stored} stored as bytes" if packed else "") + f"; {len(model)} -> {size} bytes; term counts {terms}")


if __name__ == "__main__":
    main()
