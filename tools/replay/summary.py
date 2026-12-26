"""One compact table per replay output folder: frame 0, frame 1 and the mean of the last frames, per path.

    python tools/replay/summary.py <replay out-dir>... [--tail 10]

Columns: lift (mean out - in, codes), lift.r (same in the region), lift per input-luma bin (0-32, 32-64, 64-128,
128-255), grain ratio out/in (2x2 mixed difference of luma; whole picture and region), flick (mean |out(t) -
out(t-1)|, codes), mse against fp16 (against torch for fp16), whole picture and region, in units of 1.0.
"""
import argparse
import json
from pathlib import Path


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--tail", type=int, default=10)
    args = parser.parse_args()
    for folder in args.folders:
        data = json.loads((folder / "report.json").read_text())
        rows = data["rows"]
        paths = [key[:-10] for key in rows[0] if key.endswith("_lift_bins")]
        print(f"\n### {folder.name}  ({data['width']}x{data['height']}, {len(rows)} frames, region {data['region']})\n")
        print("| path | frames | lift | lift.r | lift 0-32 | 32-64 | 64-128 | 128-255 | grain out/in | grain.r out/in | flick | mse vs ref | mse.r vs ref |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        spans = [("0", rows[:1]), ("1", rows[1:2]), (f"last {min(args.tail, len(rows))}", rows[-args.tail:])]
        for path in paths:
            ref = "torch" if path == "fp16" else "fp16"
            for title, span in spans:
                if not span:
                    continue
                get = lambda key: mean([r.get(key) for r in span])
                bins = [mean([r[f"{path}_lift_bins"][b] for r in span]) for b in range(4)]
                print(f"| {path} | {title} | {get(f'{path}_lift'):.2f} | {get(f'{path}_lift_region'):.2f} | "
                      + " | ".join(f"{v:.2f}" for v in bins)
                      + f" | {get(f'{path}_grain') / get('in_grain'):.3f} | {get(f'{path}_grain_region') / get('in_grain_region'):.3f} | "
                      f"{get(f'{path}_flick'):.2f} | {get(f'mse_{path}_{ref}'):.2e} ({ref}) | {get(f'mse_{path}_{ref}_region'):.2e} |")
        if any("torch_weight" in r for r in rows):
            print(f"\ntorch: mean history blend weight {mean([r.get('torch_weight') for r in rows[-args.tail:]]):.3f}, "
                  f"valid {mean([r.get('torch_valid') for r in rows[-args.tail:]]):.3f} (last frames)")
        print(f"\ninput: grain {mean([r['in_grain'] for r in rows]):.3f} (region {mean([r['in_grain_region'] for r in rows]):.3f}), "
              f"flick {mean([r.get('in_flick') for r in rows]):.2f}")


if __name__ == "__main__":
    main()
