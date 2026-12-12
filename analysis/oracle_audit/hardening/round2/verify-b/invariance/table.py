"""Summaries of results_*.jsonl, timing*.jsonl and margins.jsonl.  usage: uv run python table.py"""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def load(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, pattern))):
        out += [json.loads(x) for x in open(f) if x.strip()]
    return out


def g(x):
    return f"{x:.1e}" if isinstance(x, float) else str(x)


res = load("results_*.jsonl")
shas = {r["oracle_sha_start"] for r in res} | {r["oracle_sha_end"] for r in res}
print("oracle sha256 seen:", shas)
print("card hashes ok:", all(r["card_hash_ok"] for r in res))
print("\n| card | n | path | max dP r3-r1 | max dP r3-r0 | max dP r3-r2 | bit-id r1 | rows dP>0 vs r1 | argmax flips r1/r0 "
      "| err max r3 | err max r1 | err max r0 | rows err>1e-12 r3 | inf r3 | warn r3 |")
print("|" + "---|" * 15)
for r in sorted(res, key=lambda r: (r["n"], r["path"], r["card"])):
    print(f"| {r['card']} | {r['n']} | {r['path']} | {g(r['max_abs_d_r1'])} | {g(r['max_abs_d_r0'])} | "
          f"{g(r.get('max_abs_d_r2', '-'))} | {r['bit_identical_r1']} | {r['rows_d_r1_nonzero']} | "
          f"{r.get('argmax_flips_r1', '-')}/{r.get('argmax_flips_r0', '-')} | {g(r['err_r3']['max'])} | "
          f"{g(r['err_r1']['max'])} | {g(r['err_r0']['max'])} | {r['err_r3']['gt_1e-12']} | {r['err_r3']['inf']} | "
          f"{len(r['warn']['r3'])} |")
print("\nr3 code paths")
keys = ["fast_path_rows", "fast_path_misses", "resolve_rows", "locate_flagged", "dead", "refined_rows", "extension_rows",
        "scan_G_gt_401_rows", "kink_flagged", "kink_bisect_cells", "zone_rows", "zone_flagged", "fine_pieces_gt1_rows",
        "fine_missed", "fine_lost", "panels_values", "fine_max_extra_width", "floor_max", "rows_floor_is_err",
        "quad_err_max", "max_trunc_rel"]
print("| card | n | path | " + " | ".join(keys) + " |")
print("|" + "---|" * (len(keys) + 3))
for r in sorted(res, key=lambda r: (r["n"], r["path"], r["card"])):
    p = r["paths_r3"]
    print(f"| {r['card']} | {r['n']} | {r['path']} | " + " | ".join(g(p.get(k, '-')) for k in keys) + " |")
print("\nr1 code paths and differences")
k1 = ["resolve_rows", "locate_flagged", "refined_rows", "extension_rows", "kink_flagged", "fine_P_gt32_rows",
      "fine_missed", "panels_values"]
kd = ["scan_sequence_identical_r1", "scan_sequence_identical_r0", "window_rows_differ_r1", "window_rows_differ_r0",
      "panels_rows_differ_r1", "panels_rows_differ_r0", "log_norm_max_abs_d_r1", "log_norm_max_abs_d_r0",
      "rows_any_path_difference_r1", "scan_sequence_identical_r2", "window_rows_differ_r2", "panels_rows_differ_r2"]
print("| card | n | path | " + " | ".join("r1." + k for k in k1) + " | " + " | ".join(kd) + " | kinks |")
print("|" + "---|" * (len(k1) + len(kd) + 4))
for r in sorted(res, key=lambda r: (r["n"], r["path"], r["card"])):
    p, d = r["paths_r1"], r["diff"]
    kk = ""
    if "kinks_vs_r1" in d:
        kk = (f"r3 {d['kinks_total_r3']}; vs r1 cnt-diff {d['kinks_vs_r1']['rows_count_differs']} "
              f"dz {d['kinks_vs_r1']['max_abs_root_diff']:.1e}; vs r0 cnt-diff {d['kinks_vs_r0']['rows_count_differs']} "
              f"dz {d['kinks_vs_r0']['max_abs_root_diff']:.1e}")
        if "kinks_vs_r2" in d:
            kk += f"; vs r2 cnt-diff {d['kinks_vs_r2']['rows_count_differs']} dz {d['kinks_vs_r2']['max_abs_root_diff']:.1e}"
    print(f"| {r['card']} | {r['n']} | {r['path']} | " + " | ".join(g(p.get(k, '-')) for k in k1) + " | "
          + " | ".join(g(d.get(k, '-')) for k in kd) + f" | {kk} |")
agg = {}
for r in res:
    a = agg.setdefault((r["n"], r["path"]), {"rows": 0, "max_d_r1": 0.0, "max_d_r0": 0.0, "max_err_r3": 0.0,
                                              "off_fast": 0, "slow": 0})
    p = r["paths_r3"]
    a["rows"] += r["n"]
    a["max_d_r1"] = max(a["max_d_r1"], r["max_abs_d_r1"])
    a["max_d_r0"] = max(a["max_d_r0"], r["max_abs_d_r0"])
    a["max_err_r3"] = max(a["max_err_r3"], r["err_r3"]["max"])
    a["off_fast"] += p["fast_path_misses"]
    a["slow"] += (p["resolve_rows"] + p["locate_flagged"] + p["dead"] + p["kink_flagged"] + p["zone_rows"]
                  + p["fine_pieces_gt1_rows"] + p["fine_missed"] + p["fine_lost"] + p["err_inf_rows"])
print("\naggregate:", json.dumps({f"{k[0]}-{k[1]}": v for k, v in sorted(agg.items())}, indent=1))

tim = load("timing*.jsonl")
if tim:
    print("\ntiming (process_time, min over runs; us per row)")
    print("| card | n | path | runs r1/r3 | r1 min s | r3 min s | r0 s | r3/r1 min | r3/r1 sum | us/row r1 | us/row r3 | "
          "us/row r0 |")
    print("|" + "---|" * 12)
    tot = {}
    for t in sorted(tim, key=lambda t: (t["n"], t["path"], t["card"])):
        mn, sm = t["min"], t["sum"]
        print(f"| {t['card']} | {t['n']} | {t['path']} | {len(t['cpu']['r1'])}/{len(t['cpu']['r3'])} | {mn['r1']:.3f} | "
              f"{mn['r3']:.3f} | {mn['r0']:.3f} | {mn['r3'] / mn['r1']:.3f} | {sm['r3'] / sm['r1']:.3f} | "
              f"{1e6 * mn['r1'] / t['n']:.1f} | {1e6 * mn['r3'] / t['n']:.1f} | {1e6 * mn['r0'] / t['n']:.1f} |")
        a = tot.setdefault((t["n"], t["path"]), {"r1": 0.0, "r3": 0.0, "r0": 0.0, "r1sum": 0.0, "r3sum": 0.0})
        for k in ("r1", "r3", "r0"):
            a[k] += mn[k]
        a["r1sum"] += sm["r1"]
        a["r3sum"] += sm["r3"]
    for k, a in sorted(tot.items()):
        print(f"total {k}: r1 {a['r1']:.2f} s, r3 {a['r3']:.2f} s, r0 {a['r0']:.2f} s; r3/r1 (min) {a['r3'] / a['r1']:.3f}, "
              f"r3/r1 (sum of all runs) {a['r3sum'] / a['r1sum']:.3f}, r3/r0 {a['r3'] / a['r0']:.3f}")
    print("timing sha256 seen:", {t["oracle_sha_start"] for t in tim} | {t["oracle_sha_end"] for t in tim})
mar = load("margins.jsonl")
if mar:
    print("\nfast-path margins (ratio to limit; >1 leaves the fast path)")
    print("| card | n | off fast | max a (cell) | max b (sum) | max c (panel rss) | max c w/o prior | binding |")
    print("|" + "---|" * 8)
    for m in sorted(mar, key=lambda m: (m["n"], m["card"])):
        print(f"| {m['card']} | {m['n']} | {m['off_fast']} | {m['max_a_cell']:.3f} | {m['max_b_sum']:.3f} | "
              f"{m['max_c_panel']:.3f} | {m['max_c_panel_without_prior']:.3f} | {m['binding']} |")
