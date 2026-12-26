"""An nr-dropin weight pack as a weights file of this engine.

usage:  python tools/dropin_pack.py <manifest.json> <output.fp16>

    manifest.json       with weights.bin       the FP16 pack (the checkpoint e2e_distill_0007000)
    manifest_e4m3.json  with weights_e4m3.bin  the FP8 pack (qat_v5_step100, trained further for FP8)

Whoever has nr-dropin's weights has this engine's: the FP16 pack holds the 358 tensors of native/out/model_dwconv.fp16,
bit for bit (checked 2026-12-24), only stored differently: grouped linears as one [G, O, I] tensor, 16-byte aligned,
described by a JSON manifest. This writes them back under their names in the engine's file (magic, version, count, the
six conditioning values, the divisor; then name, size and FP16 values per tensor). The engine finds tensors by name,
so their order does not matter.

The FP8 pack stores its matrices as one byte E4M3. Every E4M3 value is an FP16 value, so they are written out as
FP16 without loss; the engine's FP8 path rounds them back to the same E4M3 where it uses a matrix as it is. For that
pack a second file is written, <output>.qcal, with no tensor in it: it tells the engine that these weights need no
calibrated rounding and run one E4M3 term everywhere (the term counts of the shipped calibration, NATIVE N11).
A calibration file (.qcal, .gcal) belongs to the weights it was made from: none of the original model's fits this one.

Standard library only. The pack's own checks are repeated: size and SHA-256 of the .bin, every tensor inside it.
The weights are not covered by this repository's licence and are never committed (AGENTS R8).
"""
import hashlib, json, math, struct, sys
from pathlib import Path


def e4m3_to_f16(byte):
    """The FP16 bit pattern of an E4M3 byte: sign, 4 exponent bits (bias 7), 3 mantissa bits, subnormals, no infinity."""
    sign, e, m = byte >> 7, (byte >> 3) & 15, byte & 7
    if e == 15 and m == 7:
        raise ValueError("NaN in an E4M3 tensor")
    if e == 0:
        if m == 0:
            return sign << 15
        shift = 3 - m.bit_length()                          # normalise m / 8 * 2^-6
        e16, m16 = -6 - 1 - shift + 15, ((m << (shift + 1)) & 7) << 7
    else:
        e16, m16 = e - 7 + 15, m << 7
    return (sign << 15) | (e16 << 10) | m16


def convert(manifest_path, output):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fmt = manifest["format"]
    if fmt not in ("nr-dropin-fp16-v1", "nr-dropin-fp16-v2", "nr-dropin-e4m3-v2"):
        raise SystemExit(f"{manifest_path.name}: format {fmt} is not one this tool reads")
    info = manifest["weights"]
    blob = (manifest_path.parent / info["file"]).read_bytes()
    if len(blob) != info["byteLength"] or hashlib.sha256(blob).hexdigest() != info["sha256"].lower():
        raise SystemExit(f"{info['file']}: size or SHA-256 is not the manifest's")
    arch, run = manifest["architecture"], manifest["runtimeParameters"]
    if (arch["width"], tuple(arch["depths"]), arch["bottleneck_depth"]) != (32, (2, 2, 2, 2, 2), 8) or not arch.get("dwconv_count"):
        raise SystemExit("not the compact DWConv model")
    lut = b"".join(struct.pack("<H", e4m3_to_f16(b)) if not (b & 0x7F) == 0x7F else b"\0\0" for b in range(256))
    grouped = arch["grouped_linears"]
    tensors = {}
    for t in manifest["tensors"]:
        data = blob[t["offset"]:t["offset"] + t["byteLength"]]
        if len(data) != t["byteLength"] or ("sha256" in t and hashlib.sha256(data).hexdigest() != t["sha256"].lower()):
            raise SystemExit(f"{t['name']}: outside the file, or not the bytes the manifest describes")
        if t["dtype"] == "float8_e4m3fn":
            if data.count(b"\x7f") or data.count(b"\xff"):
                raise SystemExit(f"{t['name']}: NaN")
            data = b"".join(lut[2 * b:2 * b + 2] for b in data) if len(data) < 4096 else _wide(data, lut)
        elif t["dtype"] != "float16":
            raise SystemExit(f"{t['name']}: dtype {t['dtype']}")
        if len(data) != 2 * math.prod(t["shape"]):
            raise SystemExit(f"{t['name']}: {len(data)} bytes for shape {t['shape']}")
        if t["name"] in grouped:                             # [G, O, I] back to weight0 .. weight{G-1}
            step = len(data) // t["shape"][0]
            for g in range(t["shape"][0]):
                tensors[f"{t['name']}.weight{g}"] = data[g * step:(g + 1) * step]
        else:
            tensors[t["name"]] = data
    c = run["controls"]
    style, tone, structure, skin, mask = int(c["style"]), float(c["local_tone"]), float(c["structure"]), float(c["skin_structure"]), bool(c["auto_mask"])
    # As native/export.py writes them: style / 128, tone, then the three lanes the mask setting decides, then zero.
    controls = (style / 128, tone, 1.0 if mask else structure, (structure if skin == -1 else skin) if mask else -1.0,
                structure if mask else -1.0, 0.0)
    with open(output, "wb") as f:
        f.write(struct.pack("<8sII7f", b"CNRFP16\0", 2, len(tensors), *controls, float(run["rgb_divisor"])))
        for name, data in tensors.items():
            tag = name.encode("ascii")
            f.write(struct.pack("<II", len(tag), len(data) // 2) + tag + data)
    print(f"{output}: {len(tensors)} tensors from {info['file']} ({fmt})")
    if fmt.startswith("nr-dropin-e4m3"):
        # CalibrationHeader of native/engine.cu: magic, version, tensor count, then the term counts NR_FP8_TERMS,
        # NR_ONEPASS_TERMS, NR_RS_TERMS (negative: the engine's default) and a reserved field.
        side = Path(str(output) + ".qcal")
        side.write_bytes(struct.pack("<8sII4i", b"CNRQCAL\0", 1, 0, 0, 111, -1, 0))
        print(f"{side}: no tensors, one E4M3 term per weight")


def _wide(data, lut):
    """E4M3 bytes to FP16 bytes for a large tensor, one translate call per output byte plane."""
    low = data.translate(bytes(lut[2 * b] for b in range(256)))
    high = data.translate(bytes(lut[2 * b + 1] for b in range(256)))
    out = bytearray(2 * len(data))
    out[0::2], out[1::2] = low, high
    return bytes(out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    convert(Path(sys.argv[1]), Path(sys.argv[2]))
