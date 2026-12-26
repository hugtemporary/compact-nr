"""The frame sets of this calibration. 150 pairs in pair_000000001950/, sorted by name.
test:       the six frames every agent reports on (never calibrated on)
heldout:    six more frames that are never calibrated on
calibrate:  curr.jpg of every second pair, minus the two sets above (69 frames)
    python frames.py <pairs-dir> test|heldout|calibrate [count]     prints the paths
"""
import sys
from pathlib import Path

TEST = (1950, 24900, 47250, 70650, 93600, 116850)


def sets(root):
    pairs = sorted(p for p in Path(root).iterdir() if p.is_dir())
    test = [p for p in pairs if int(p.name.split("_")[1]) in TEST]
    heldout = [p for p in pairs[10::25] if p not in test]
    calibrate = [p for p in pairs[1::2] if p not in test and p not in heldout]
    return {"test": test, "heldout": heldout, "calibrate": calibrate}


def paths(root, which, count=None):
    chosen = sets(root)[which]
    if count and count < len(chosen):   # an even spread
        chosen = [chosen[i * len(chosen) // count] for i in range(count)]
    return [p / "curr.jpg" for p in chosen]


if __name__ == "__main__":
    print(" ".join(str(p).replace("\\", "/") for p in paths(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)))
