"""A kernel search's cache as a Markdown table: per family the default, the best candidate of the last pass that ran,
its saving in both run orders, and what was refused.   usage:  python report_table.py <out folder> <pack>"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_ptx

out, pack = Path(sys.argv[1]), tune_ptx.Pack(sys.argv[2])
last = {}
for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if r["stage"] in ("screen", "refine"):
        last.setdefault(r["family"], {})[r["stage"]] = r["result"]
print("| Family, shape | Default: variant, ms | Candidates timed | Best: variant, ms | Saving (even / odd cycles) | Blocks, resident per SM | Pass | Refused |")
print("|---|---|---|---|---|---|---|---|")
total = 0.0
for f in pack.index["families"]:
    name, default = f["name"], f["default"]
    if name not in last:
        continue
    stage = "refine" if "refine" in last[name] else "screen"
    d = last[name][stage]
    if d["variants"].get(default, {}).get("state") != "timed":
        continue
    j = tune_ptx.Search.judge(d, default)
    screen = tune_ptx.Search.judge(last[name]["screen"], default) if "screen" in last[name] else j
    timed = [(n, x) for n, x in j.items() if x["state"] == "timed" and n != default]
    refused = [n for n, x in screen.items() if x["state"] != "timed"]
    n_timed = sum(1 for x in screen.values() if x["state"] == "timed") - 1
    wins = [(n, x) for n, x in timed if x["wins"]]
    if wins:
        n, x = max(wins, key=lambda nx: min(nx[1]["even"], nx[1]["odd"]))
        if stage == "refine":
            total += x["saving"]
        best = f"`{n}`, {x['ms']:.4f} | **{x['saving']:+.4f}** ({x['even']:+.4f} / {x['odd']:+.4f}), {100 * x['saving'] / j[default]['ms']:.1f} % | {x['blocks']} against {j[default]['blocks']}, {x['resident']} against {j[default]['resident']}"
    else:
        best = "the default stays | | "
    print(f"| `{name}` {f['shapes'][0]['shape']} | `{default}`, {j[default]['ms']:.4f} | {n_timed} | {best} | {'second' if stage == 'refine' else 'first only'} | {', '.join('`' + n + '`' for n in refused) or 'none'} |")
print(f"\nSum of the second-pass savings: {total:.3f} ms a frame.")
