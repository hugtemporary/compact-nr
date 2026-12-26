"""Prints the batches of a kernel search's cache (results.jsonl): per batch the best candidates and what was refused.
usage:  python show_cache.py <out folder> <pack> [top]      (development aid; tune_ptx.py writes the full table itself)"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tune_ptx

out, pack = Path(sys.argv[1]), tune_ptx.Pack(sys.argv[2])
top = int(sys.argv[3]) if len(sys.argv) > 3 else 6
for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    d = r["result"]
    default = pack.family(r["family"])["default"]
    if d["variants"].get(default, {}).get("state") != "timed":
        continue
    j = tune_ptx.Search.judge(d, default)
    print(f"{r['family']} {r['stage']}: {d.get('method', 'launches')}, {d.get('cycles')} cycles of {d.get('frames_per_sample')} frames, drift {d.get('drift')}, "
          f"{d.get('temperature')} C, {len(d['variants'])} variants, default {j[default]['ms']:.4f} ms")
    timed = sorted(((n, x) for n, x in j.items() if x["state"] == "timed" and n != default), key=lambda nx: -min(nx[1]["even"], nx[1]["odd"]))
    for n, x in timed[:top]:
        print(f"   {n:24s} {x['saving']:+.4f} (even {x['even']:+.4f}, odd {x['odd']:+.4f})  blocks {x['blocks']} resident {x['resident']} regs {x['regs']} {'WINS' if x['wins'] else ''}")
    refused = [n for n, x in j.items() if x["state"] != "timed"]
    if refused:
        print("   refused:", ", ".join(f"{n} ({j[n]['why'][:60]})" for n in refused))
