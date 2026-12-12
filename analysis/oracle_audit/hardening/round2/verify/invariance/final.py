"""Per-card summary for the report: correctness from results.jsonl (20k + 100k rows, class and PIT), timing from
timing.jsonl (ABBA, uninstrumented, one process at a time)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
res = [json.loads(line) for line in open(os.path.join(HERE, "results.jsonl"))]
tim = [json.loads(line) for line in open(os.path.join(HERE, "timing.jsonl"))]
cards = sorted({r["card"] for r in res})
print("| card | rows (class + PIT) | max abs dP vs r1 | max abs dcdf (PIT) vs r1 | max abs d vs r0 (class / PIT) | max err r2 (r1) "
      "| slow or flagged rows | path diffs vs r1 | us/row r1 -> r2, 20k class | 20k PIT | 100k class |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
T = {}
for c in cards:
    rs = [r for r in res if r["card"] == c]
    rows = {p: sum({r["n"]: r["n"] for r in rs if r["path"] == p}.values()) for p in ("class", "pit")}
    cl = [r for r in rs if r["path"] == "class"]
    pi = [r for r in rs if r["path"] == "pit"]
    slow = 0
    pdiff = 0
    for r in rs:
        p2 = r["paths_r2"]
        slow += (p2["fast_path_misses"] + p2["resolve_rows"] + p2["zone_rows"] + p2["kink_bisect_cells"]
                 + p2["fine_pieces_gt1_rows"] + p2["fine_group_rows_width_gt64"] + p2["locate_flagged"] + p2["dead"]
                 + p2["fine_missed"] + p2["fine_lost"] + p2["kink_flagged"] + p2["zone_flagged"] + r["err_r2"]["inf"]
                 + r["err_r2"]["gt_budget"])
        d = r["diff"]
        pdiff += (d["rows_any_path_difference_r1"] + d["window_rows_differ_r1"] + d["panels_rows_differ_r1"]
                  + (0 if d["scan_sequence_identical_r1"] else 1)
                  + (0 if r["paths_r2"]["extension_rows"] == r["paths_r1"]["extension_rows"] else 1))
    t = {}
    for x in tim:
        if x["card"] == c:
            t[(x["n"], x["path"])] = x
    def us(k):
        if k not in t:
            return "n/a"
        x = t[k]
        return f"{1e6 * x['min']['r1'] / k[0]:.0f} -> {1e6 * x['min']['r2'] / k[0]:.0f} ({x['min']['r2'] / x['min']['r1']:.2f})"
    print(f"| {c} | {rows['class']:,} + {rows['pit']:,} | {max(r['max_abs_d_r1'] for r in cl):.1e} | "
          f"{max(r['max_abs_d_r1'] for r in pi):.1e} | {max(r['max_abs_d_r0'] for r in cl):.1e} / "
          f"{max(r['max_abs_d_r0'] for r in pi):.1e} | {max(r['err_r2']['max'] for r in rs):.1e} "
          f"({max(r['err_r1']['max'] for r in rs):.1e}) | {slow} | {pdiff} | {us((20000, 'class'))} | {us((20000, 'pit'))} | "
          f"{us((100000, 'class'))} |")
tot = {}
for x in tim:
    k = (x["n"], x["path"])
    a = tot.setdefault(k, [0.0, 0.0, 0.0])
    a[0] += x["min"]["r1"]
    a[1] += x["min"]["r2"]
    a[2] += x["min"]["r0"]
print()
for k, a in sorted(tot.items()):
    print(f"timing n={k[0]} {k[1]}: r1 {a[0]:.1f} s, r2 {a[1]:.1f} s, r0 {a[2]:.1f} s, r2/r1 {a[1] / a[0]:.3f}, r2/r0 {a[1] / a[2]:.3f}")
s1, s2, s0 = (sum(a[i] for a in tot.values()) for i in range(3))
print(f"timing all: r1 {s1:.1f} s, r2 {s2:.1f} s, r0 {s0:.1f} s, r2/r1 {s2 / s1:.3f}, r2/r0 {s2 / s0:.3f}")
