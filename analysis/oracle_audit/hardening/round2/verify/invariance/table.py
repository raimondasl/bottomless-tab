"""Summarise results.jsonl: one row per card x n x path, plus totals and the pass checks."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(line) for line in open(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "results.jsonl"))]
rows.sort(key=lambda r: (r["n"], r["path"], r["card"]))
SHA = "7b1fa2e188af5e153c8bbe31ee039cc60e1da5d1c2490ff7e9b89878f03b2fa4"
print("| card | n | path | max|d| r1 | bit-id r1 | max|d| r0 | max err r2 | max err r1 | err>1e-12 r2 | fast-path misses"
      " | kink cells | zone rows | pieces>1 | group | flags/dead/missed/lost | path-diff rows vs r1 | us/row r1 | us/row r2"
      " | us/row r0 | r2/r1 |")
print("|" + "---|" * 20)
tot = {}
bad = []
for r in rows:
    p2, d = r["paths_r2"], r["diff"]
    flags = (p2["locate_flagged"], p2["dead"], p2["fine_missed"], p2["fine_lost"])
    flags_s = "/".join(str(x) for x in flags)
    kd = d.get("kinks_vs_r1")
    print(f"| {r['card']} | {r['n']} | {r['path']} | {r['max_abs_d_r1']:.1e} | {r['bit_identical_r1']} | "
          f"{r['max_abs_d_r0']:.1e} | {r['err_r2']['max']:.1e} | {r['err_r1']['max']:.1e} | {r['err_r2']['gt_1e-12']} | "
          f"{p2['fast_path_misses']} | {p2['kink_bisect_cells']} | {p2['zone_rows']} | {p2['fine_pieces_gt1_rows']} | "
          f"{p2['fine_group_rows_width_gt64']} | {flags_s} | {d['rows_any_path_difference_r1']} | "
          f"{r['cpu_per_row_us']['r1']:.1f} | {r['cpu_per_row_us']['r2']:.1f} | {r['cpu_per_row_us']['r0']:.1f} | "
          f"{r['ratio_r2_r1_min']:.3f} |")
    k = (r["n"], r["path"])
    t = tot.setdefault(k, {"r1": 0.0, "r2": 0.0, "r0": 0.0, "r1_sum": 0.0, "r2_sum": 0.0, "cards": 0})
    for o in ("r1", "r2", "r0"):
        t[o] += r["cpu_min"][o]
    t["r1_sum"] += sum(r["cpu"]["r1"])
    t["r2_sum"] += sum(r["cpu"]["r2"])
    t["cards"] += 1
    checks = {"dP<=1e-12": r["max_abs_d_r1"] <= 1e-12 and r["max_abs_d_r0"] <= 1e-12,
              "no slow/flag": (p2["fast_path_misses"] == 0 and p2["resolve_rows"] == 0 and p2["zone_rows"] == 0
                               and sum(flags) == 0 and p2["kink_flagged"] == 0 and p2["zone_flagged"] == 0
                               and p2["fine_pieces_gt1_rows"] == 0 and p2["fine_group_rows_width_gt64"] == 0
                               and r["err_r2"]["inf"] == 0 and r["err_r2"]["gt_budget"] == 0),
              "no warnings": not r["warn"]["r2"],
              "sha": r["oracle_sha_start"] == SHA and r["oracle_sha_end"] == SHA,
              "card hash": r["card_hash_ok"],
              "same scans/window/panels as r1": (d["scan_sequence_identical_r1"] and d["window_rows_differ_r1"] == 0
                                                 and d["panels_rows_differ_r1"] == 0)}
    for c, ok in checks.items():
        if not ok:
            bad.append((r["card"], r["n"], r["path"], c))
print()
for k, t in sorted(tot.items()):
    print(f"n={k[0]} {k[1]} ({t['cards']} cards): CPU min-of-runs r1 {t['r1']:.2f} s, r2 {t['r2']:.2f} s, r0 {t['r0']:.2f} s;"
          f" ratio r2/r1 {t['r2'] / t['r1']:.3f} (sum of all runs {t['r2_sum'] / t['r1_sum']:.3f}); r2/r0 {t['r2'] / t['r0']:.3f}")
g1 = sum(t["r1"] for t in tot.values())
g2 = sum(t["r2"] for t in tot.values())
g0 = sum(t["r0"] for t in tot.values())
print(f"all: r1 {g1:.2f} s, r2 {g2:.2f} s, r0 {g0:.2f} s, r2/r1 {g2 / g1:.3f}, r2/r0 {g2 / g0:.3f}")
print("failed checks:", bad if bad else "none")
