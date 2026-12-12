"""Summarise timing.jsonl (ABBA, no instrumentation): per card us/row (min and median of runs) and totals."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(line) for line in open(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "timing.jsonl"))]
rows.sort(key=lambda r: (r["n"], r["path"], r["card"]))
print("| card | n | path | us/row r1 (min / median) | us/row r2 (min / median) | us/row r0 | r2/r1 min | r2/r1 median |")
print("|---|---|---|---|---|---|---|---|")
tot = {}
for r in rows:
    n = r["n"]
    mn, md = r["min"], r["median"]
    print(f"| {r['card']} | {n} | {r['path']} | {1e6 * mn['r1'] / n:.1f} / {1e6 * md['r1'] / n:.1f} | "
          f"{1e6 * mn['r2'] / n:.1f} / {1e6 * md['r2'] / n:.1f} | {1e6 * mn['r0'] / n:.1f} | {mn['r2'] / mn['r1']:.3f} | "
          f"{md['r2'] / md['r1']:.3f} |")
    t = tot.setdefault((n, r["path"]), {k: 0.0 for k in ("r1", "r2", "r0", "r1m", "r2m", "r1s", "r2s")})
    for o in ("r1", "r2", "r0"):
        t[o] += mn[o]
    t["r1m"] += md["r1"]
    t["r2m"] += md["r2"]
    t["r1s"] += r["sum"]["r1"]
    t["r2s"] += r["sum"]["r2"]
print()
for k, t in sorted(tot.items()):
    print(f"n={k[0]} {k[1]}: min-of-runs r1 {t['r1']:.2f} s, r2 {t['r2']:.2f} s, r0 {t['r0']:.2f} s; r2/r1 min {t['r2'] / t['r1']:.3f}, "
          f"median {t['r2m'] / t['r1m']:.3f}, all runs {t['r2s'] / t['r1s']:.3f}; r2/r0 {t['r2'] / t['r0']:.3f}")
a1 = sum(t["r1"] for t in tot.values())
a2 = sum(t["r2"] for t in tot.values())
s1 = sum(t["r1s"] for t in tot.values())
s2 = sum(t["r2s"] for t in tot.values())
print(f"all: min-of-runs r1 {a1:.2f} s, r2 {a2:.2f} s, ratio {a2 / a1:.3f}; all runs ratio {s2 / s1:.3f}")
