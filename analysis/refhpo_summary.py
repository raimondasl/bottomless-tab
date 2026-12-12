"""Summary of a reference-tuning run (bottomless/refhpo.py; PLAN §5.1; results/decisions.md, 2026-10-04).

Reads the committed record of one ref-hpo run, results/ref-hpo/<run_id>/ (meta.json, partition-<ns>.json,
pairs-<ns>-w<k>.jsonl, sessions-<ns>-w<k>.jsonl), and reports, per pair and per instance:
- **progress:** pairs done of the partition's planned pairs, per namespace; a run still going is labelled partial;
- **R_ref and the headroom** T_start − R_ref on each draw (paired SE), beside the admission headroom of
  results/admission/admission-20261002/ that δ's floor uses; the winning library entry;
- **host vs sandbox** (the 2026-10-04 decision: "the difference is reported ... before PREREG decides which one
  'headroom closed' uses"): R_ref_sandbox − R_ref in nats and as a share of the draw's headroom, whether the
  replay matched the host within the replay tolerance, the largest probability difference, replays and breaches;
- **diagnostics the run was designed to record:** the selection gap (the 10^6 risk of the entry chosen on the
  20,000 ref-eval rows, minus R_ref, on pairs where R_ref is the lowest entry risk: in expectation at least R_ref's
  shortfall below the best entry's true risk); the 100-vs-200 trial gap (the best entry risk with every entry at
  its first-100 best, minus the best at 200; host scores, not replayed); R_ref minus the best fixed admission-grid entry (≤ 0 unless a grid
  entry broke a limit: the library was built so R_ref is never worse than admission's); the largest refit
  difference and oracle error.
- **consistency checks:** each pair's card hash against the run's meta.json, instances/<id>.json and the
  admission record; one code hash and one image across the run; R_ref is the lowest entry risk; repeated pair
  records (identical but for the file and finish time: used once; any other difference: "ambiguous", left out).

Shares of headroom use the draw's own headroom. Nothing is imputed: a planned pair without a record is pending.

    uv run python analysis/refhpo_summary.py --run ref-hpo-YYYYMMDD --run-id refhpo-summary-YYYYMMDD [--root DIR]

``--root`` is the folder holding the run (default results/ref-hpo). Writes <out-root>/<run_id>/ (default
results/refhpo-summary/<run_id>/: pairs.csv, instances.csv, summary.md, meta.json).
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import subprocess
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from bottomless.seeds import REPO_ROOT

ADMISSION_CSV = REPO_ROOT / "results" / "admission" / "admission-20261002" / "candidates.csv"
GRID_PREFIX = "grid:"


def read_jsonl(path: Path) -> list[dict]:
    """Complete lines only: a torn last line (a worker writing) is skipped."""
    data = Path(path).read_bytes()
    return [json.loads(x) for x in data[:data.rfind(b"\n") + 1].decode("utf-8").splitlines() if x.strip()]


def load_run(run_dir: Path) -> dict:
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    parts = {f.stem.removeprefix("partition-"): json.loads(f.read_text(encoding="utf-8"))
             for f in sorted(run_dir.glob("partition-*.json"))}
    pairs = [{**p, "_source": f.name} for f in sorted(run_dir.glob("pairs-*.jsonl")) for p in read_jsonl(f)]
    sessions = [s for f in sorted(run_dir.glob("sessions-*.jsonl")) for s in read_jsonl(f)]
    return {"meta": meta, "partitions": parts, "pairs": pairs, "sessions": sessions}


def _content(r: dict) -> str:
    return json.dumps({k: v for k, v in r.items() if k not in ("_source", "finished_utc")}, sort_keys=True)


def dedupe(pairs: list[dict]) -> tuple[list[dict], list[str], list[str]]:
    """One record per pair id. Repeats identical in every field but the file and finish time are used once; repeats
    that differ in anything else are ambiguous and left out. Returns (records, duplicate ids, ambiguous ids)."""
    by = defaultdict(list)
    for p in pairs:
        by[p["pair"]].append(p)
    out, dup, amb = [], [], []
    for pid, recs in sorted(by.items()):
        if len({_content(r) for r in recs}) > 1:
            amb.append(pid)
            continue
        if len(recs) > 1:
            dup.append(pid)
        out.append(recs[0])
    return out, dup, amb


def _share(x: float | None, h: float | None) -> float | None:
    return None if x is None or not h else x / h


def pair_row(p: dict) -> dict:
    ok = [e for e in p.get("entries", []) if e.get("ok")]
    best = min((e["risk"] for e in ok), default=None)
    # refhpo.finalize sets risk_first100 on every ok entry that had a successful trial among its first 100; an entry
    # without one had nothing to offer at 100 trials and is left out of the 100-trial best
    best100 = min((e["risk_first100"] for e in ok if e.get("risk_first100") is not None), default=None)
    grid = [e["risk"] for e in ok if e["entry"].startswith(GRID_PREFIX)]
    h, R = p.get("headroom"), p.get("R_ref")
    gap_sb = None if R is None or p.get("R_ref_sandbox") is None else p["R_ref_sandbox"] - R
    # the selection gap reads as a bound only when R_ref is the lowest entry risk (no limit breach moved it)
    ref_is_min = R is not None and best is not None and R == best
    sel = p["eval_selected_risk"] - R if ref_is_min and p.get("eval_selected_risk") is not None else None
    g100 = None if best is None or best100 is None else best100 - best
    vs_grid = None if R is None or not grid else R - min(grid)
    reps = p.get("replays", [])
    return {
        "namespace": p["namespace"], "instance_id": p["instance_id"], "draw": p["draw"], "pair": p["pair"],
        "status": p.get("status"), "R_ref": R, "R_ref_se": p.get("R_ref_se"), "ref_entry": p.get("ref_entry"),
        "ref_rank_in_entry": p.get("ref_rank_in_entry"), "T_start": p.get("T_start"), "headroom": h,
        "headroom_paired_se": p.get("headroom_paired_se"), "R_ref_sandbox": p.get("R_ref_sandbox"),
        "sandbox_gap": gap_sb, "sandbox_gap_share": _share(gap_sb, h), "ref_matches_host": p.get("ref_matches_host"),
        "max_abs_diff": reps[-1].get("max_abs_diff") if reps else None, "replays": len(reps),
        "replays_failed": sum(not r.get("passes") for r in reps), "known_breaches_skipped":
            len(p.get("skipped_known_breaches", [])), "eval_selected_entry": p.get("eval_selected_entry"),
        "ref_is_lowest_entry": ref_is_min, "selection_gap": sel, "selection_gap_share": _share(sel, h),
        "first100_gap": g100,
        "first100_gap_share": _share(g100, h), "R_ref_minus_best_grid": vs_grid,
        "entries_failed": sum(not e.get("ok") for e in p.get("entries", [])),
        "max_refit_diff": max((e.get("refit_diff", 0.0) for e in ok), default=None),
        "priv_err_max": p.get("priv_err_max"), "card_hash": p.get("card_hash"),
        "code_hashes": ";".join(p.get("code_hashes", [])), "image_id": p.get("image_id"),
        "finished_utc": p.get("finished_utc"), "source": p.get("_source")}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _sd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else None


def _maxabs(xs):
    xs = [abs(x) for x in xs if x is not None]
    return max(xs) if xs else None


def _argmax_abs(rows: list[dict], key: str) -> tuple[float | None, str | None]:
    """The largest |row[key]| and its pair."""
    have = [(abs(r[key]), r["pair"]) for r in rows if r[key] is not None]
    return max(have) if have else (None, None)


def instance_rows(rows: list[dict], planned: dict[tuple, int], admission: dict[str, dict]) -> list[dict]:
    by = defaultdict(list)
    for r in rows:
        by[(r["namespace"], r["instance_id"])].append(r)
    out = []
    for (ns, iid) in sorted(set(by) | set(planned)):
        rs = sorted(by.get((ns, iid), []), key=lambda r: r["draw"])
        ok = [r for r in rs if r["R_ref"] is not None]
        hs = [r["headroom"] for r in ok]
        adm = admission.get(iid, {}).get("headroom")
        mean_h = _mean(hs)
        out.append({
            "namespace": ns, "instance_id": iid, "planned": planned.get((ns, iid), 0), "done": len(rs),
            "with_ref": len(ok), "headroom_mean": mean_h, "headroom_sd": _sd(hs),
            "headroom_min": min(hs, default=None), "headroom_max": max(hs, default=None),
            "admission_headroom": adm, "headroom_mean_over_admission": None if mean_h is None or not adm else mean_h / adm,
            "R_ref_mean": _mean([r["R_ref"] for r in ok]),
            "ref_entries": ";".join(f"{e}:{n}" for e, n in Counter(r["ref_entry"] for r in ok).most_common()),
            "host_matches": sum(r["ref_matches_host"] is True for r in ok),
            "sandbox_gap_share_maxabs": _maxabs([r["sandbox_gap_share"] for r in ok]),
            "max_abs_diff_max": max((r["max_abs_diff"] for r in ok if r["max_abs_diff"] is not None), default=None),
            "selection_gap_share_mean": _mean([r["selection_gap_share"] for r in ok]),
            "selection_gap_share_max": max((r["selection_gap_share"] for r in ok if r["selection_gap_share"] is not None),
                                           default=None),
            "first100_gap_share_max": max((r["first100_gap_share"] for r in ok if r["first100_gap_share"] is not None),
                                          default=None),
            "replays_failed": sum(r["replays_failed"] for r in rs)})
    return out


def checks(run: dict, rows: list[dict], cards: dict[str, str] | None, admission: dict[str, dict], dup: list[str],
           amb: list[str]) -> list[str]:
    """Consistency problems, as sentences; empty when everything agrees."""
    meta = run["meta"]
    out = []
    for r in rows:
        want = meta.get("card_hashes", {}).get(r["instance_id"])
        if want is not None and r["card_hash"] != want:
            out.append(f"{r['pair']}: card hash differs from the run's meta.json")
        if cards is not None and cards.get(r["instance_id"]) not in (None, r["card_hash"]):
            out.append(f"{r['pair']}: card hash differs from instances/{r['instance_id']}.json")
        if admission.get(r["instance_id"], {}).get("card_hash") not in (None, r["card_hash"]):
            out.append(f"{r['pair']}: card hash differs from the admission record")
    codes = {c for r in rows for c in r["code_hashes"].split(";") if c}
    if len(codes) > 1 or (codes and meta.get("code_hash") not in codes):
        out.append(f"code hashes {sorted(codes)} vs the run's {meta.get('code_hash')}")
    images = {r["image_id"] for r in rows if r["image_id"]}
    if len(images) > 1 or (images and meta.get("image_id") not in images):
        out.append(f"images {sorted(images)} vs the run's {meta.get('image_id')}")
    for pid in amb:
        out.append(f"{pid}: several differing records (left out)")
    for r in rows:
        if r["status"] != "ok":
            out.append(f"{r['pair']}: status {r['status']!r}")
        if r["R_ref"] is not None and not r["ref_is_lowest_entry"]:
            out.append(f"{r['pair']}: R_ref is not the lowest entry risk (a limit breach moved it); no selection gap")
    if dup:
        out.append(f"identical repeated records (used once): {', '.join(dup)}")
    return out


def planned_pairs(partitions: dict[str, dict]) -> dict[tuple, int]:
    return {(ns, iid): len(p["draws"]) for ns, p in partitions.items() for iid in p["instances"]}


def summarise(run: dict, admission: dict[str, dict], cards: dict[str, str] | None = None) -> dict:
    recs, dup, amb = dedupe(run["pairs"])
    rows = sorted((pair_row(p) for p in recs), key=lambda r: (r["namespace"], r["instance_id"], r["draw"]))
    planned = planned_pairs(run["partitions"])
    inst = instance_rows(rows, planned, admission)
    ok = [r for r in rows if r["R_ref"] is not None]
    fin = [r["finished_utc"] for r in rows if r["finished_utc"]]
    started = [s for s in run["sessions"] if s.get("started_utc")]  # exit and error records have no start time
    span_h = ((datetime.fromisoformat(max(fin)) - datetime.fromisoformat(min(s["started_utc"] for s in started)))
              .total_seconds() / 3600 if fin and started else None)
    by_ns = {}
    for ns in sorted({r["namespace"] for r in rows} | set(run["partitions"])):
        n_plan = sum(v for (n, _), v in planned.items() if n == ns)
        n_done = sum(r["namespace"] == ns for r in rows)
        by_ns[ns] = {"planned": n_plan, "done": n_done, "complete": n_plan > 0 and n_done >= n_plan}
    gap, gap_pair = _argmax_abs(ok, "sandbox_gap")
    gap_share, gap_share_pair = _argmax_abs(ok, "sandbox_gap_share")
    diff, diff_pair = _argmax_abs(ok, "max_abs_diff")
    sel = [r["selection_gap_share"] for r in ok if r["selection_gap_share"] is not None]
    g100 = [r["first100_gap_share"] for r in ok if r["first100_gap_share"] is not None]
    return {
        "run_id": run["meta"].get("run_id"), "namespaces": by_ns, "pairs": rows, "instances": inst,
        "with_ref": len(ok), "status_counts": dict(Counter(r["status"] for r in rows)),
        "ref_entries": dict(Counter(r["ref_entry"] for r in ok).most_common()),
        "host_matches": sum(r["ref_matches_host"] is True for r in ok),
        "sandbox_gap_maxabs": gap, "sandbox_gap_maxabs_pair": gap_pair,
        "sandbox_gap_share_maxabs": gap_share, "sandbox_gap_share_maxabs_pair": gap_share_pair,
        "max_abs_diff": diff, "max_abs_diff_pair": diff_pair,
        "max_abs_diff_matching": max((r["max_abs_diff"] for r in ok if r["ref_matches_host"] is True
                                      and r["max_abs_diff"] is not None), default=None),
        "mismatched_pairs": [r["pair"] for r in ok if r["ref_matches_host"] is not True],
        "replays": sum(r["replays"] for r in rows), "replays_failed": sum(r["replays_failed"] for r in rows),
        "known_breaches_skipped": sum(r["known_breaches_skipped"] for r in rows),
        "selected_entry_is_ref": sum(r["eval_selected_entry"] == r["ref_entry"] for r in ok),
        "ref_not_lowest_entry": [r["pair"] for r in ok if not r["ref_is_lowest_entry"]],
        "selection_gap_pairs": len(sel), "selection_gap_share_mean": _mean(sel),
        "selection_gap_share_max": max(sel, default=None),
        "first100_gap_pairs": len(g100), "first100_gap_share_mean": _mean(g100),
        "first100_gap_share_max": max(g100, default=None), "first100_gap_share_min": min(g100, default=None),
        "first100_gap_zero": sum(x == 0 for x in g100), "first100_gap_negative": sum(x < 0 for x in g100),
        "ref_worse_than_grid": [r["pair"] for r in ok if (r["R_ref_minus_best_grid"] or 0) > 0],
        "max_refit_diff": max((r["max_refit_diff"] for r in rows if r["max_refit_diff"] is not None), default=None),
        "priv_err_max": max((r["priv_err_max"] for r in rows if r["priv_err_max"] is not None), default=None),
        "entries_failed": sum(r["entries_failed"] for r in rows),
        "hours_first_start_to_last_pair": span_h, "worker_sessions": len(started),
        "duplicates": dup, "ambiguous": amb, "checks": checks(run, rows, cards, admission, dup, amb)}


def _f(x, d=4, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.{d}f}%" if pct else f"{x:.{d}f}"


def _g(x):
    return "—" if x is None else f"{x:.2g}"


def render(s: dict, source: str) -> str:
    partial = any(not v["complete"] for v in s["namespaces"].values())
    L = [f"# Reference tuning summary: {s['run_id']}{' (partial: the run is not finished)' if partial else ''}", "",
         "Generated by `analysis/refhpo_summary.py`; do not edit by hand.", "",
         f"Source: `{source}`. R_ref is the lowest 10^6-row risk among library entries whose model passed the "
         "sandbox replay (`bottomless/refhpo.py`). Shares are of the draw's own headroom T_start − R_ref. "
         "Nothing is imputed: a planned pair without a record is pending.", "", "## Progress", ""]
    for ns, v in s["namespaces"].items():
        L.append(f"- {ns}: {v['done']} of {v['planned']} planned pairs done"
                 f"{'' if v['complete'] else ' (run not finished)'}.")
    L.append(f"- Pairs with a reference: {s['with_ref']}; statuses: "
             f"{', '.join(f'{k} {n}' for k, n in s['status_counts'].items()) or 'none'}.")
    if s["hours_first_start_to_last_pair"] is not None:
        L.append(f"- {s['hours_first_start_to_last_pair']:.1f} h from the first worker start to the last finished "
                 f"pair; {s['worker_sessions']} worker sessions started (restarts included).")
    L += ["", "## Host vs sandbox (decided 2026-10-04: reported before PREREG decides which one \"headroom closed\" uses)", "",
          f"- The winner's sandbox predictions matched the host within the replay tolerance on {s['host_matches']} "
          f"of {s['with_ref']} pairs"
          + (f" (largest probability difference among them {_g(s['max_abs_diff_matching'])})"
             if s["max_abs_diff_matching"] is not None else "") + "."
          + (f" Not matching: {', '.join(s['mismatched_pairs'])}." if s["mismatched_pairs"] else ""),
          f"- Largest probability difference between sandbox and host: {_g(s['max_abs_diff'])}"
          + (f" ({s['max_abs_diff_pair']})" if s["max_abs_diff_pair"] else "") + ".",
          f"- Largest |R_ref_sandbox − R_ref|: {_g(s['sandbox_gap_maxabs'])} nats"
          + (f" ({s['sandbox_gap_maxabs_pair']})" if s["sandbox_gap_maxabs_pair"] else "")
          + f"; as a share of the draw's headroom, at most {_f(s['sandbox_gap_share_maxabs'], 3, pct=True)}"
          + (f" ({s['sandbox_gap_share_maxabs_pair']})" if s["sandbox_gap_share_maxabs_pair"] else "") + ".",
          f"- Replays: {s['replays']}, of which {s['replays_failed']} broke a limit; known breaches skipped without "
          f"a replay: {s['known_breaches_skipped']}.", "", "## Diagnostics", "",
          f"- Winning entries: {', '.join(f'`{e}` {n}' for e, n in s['ref_entries'].items()) or 'none'}.",
          f"- Selection on the 20,000 ref-eval rows picks the same entry as R_ref on {s['selected_entry_is_ref']} of "
          f"{s['with_ref']} pairs. On the {s['selection_gap_pairs']} pairs where R_ref is the lowest entry risk, the "
          f"10^6 risk of that pick exceeds R_ref by {_f(s['selection_gap_share_mean'], 3, pct=True)} of headroom on "
          f"average, at most {_f(s['selection_gap_share_max'], 3, pct=True)}. The ref-eval rows are separate from the "
          "10^6 rows, so the pick's 10^6 risk is unbiased for its true risk, which is at least the best entry's; in "
          "expectation the gap is therefore at least R_ref's shortfall below the best entry's true risk.",
          f"- 100 vs 200 TPE trials: on {s['first100_gap_pairs']} pairs, the best entry risk at 100 trials differs "
          f"from the best at 200 by {_f(s['first100_gap_share_mean'], 3, pct=True)} of headroom on average (largest "
          f"{_f(s['first100_gap_share_max'], 3, pct=True)}, smallest {_f(s['first100_gap_share_min'], 3, pct=True)}); "
          f"no difference on {s['first100_gap_zero']}, lower at 100 trials on {s['first100_gap_negative']} (host "
          "scores, not replayed).",
          f"- R_ref above the best fixed admission-grid entry: {len(s['ref_worse_than_grid'])} pairs"
          + (f" ({', '.join(s['ref_worse_than_grid'])})" if s["ref_worse_than_grid"] else "") + ".",
          f"- Largest refit difference {_g(s['max_refit_diff'])}; largest oracle error on the private rows "
          f"{_g(s['priv_err_max'])}; entries that failed: {s['entries_failed']}.", "",
          "## Per instance", "",
          "| ns | instance | done / planned | headroom mean ± SD (nats) | range | admission headroom | mean / admission "
          "| winners | host match | largest prob. difference | largest sandbox gap (share) | selection gap mean / max "
          "| 100-trial gap max |",
          "|---|---|---:|---|---|---:|---:|---|---:|---:|---:|---|---:|"]
    for i in s["instances"]:
        sd = f" ± {i['headroom_sd']:.4f}" if i["headroom_sd"] is not None else ""
        rng = f"{i['headroom_min']:.4f}-{i['headroom_max']:.4f}" if i["headroom_min"] is not None else "—"
        L.append(f"| {i['namespace']} | {i['instance_id']} | {i['done']} / {i['planned']} | "
                 f"{_f(i['headroom_mean'])}{sd} | {rng} | {_f(i['admission_headroom'])} | "
                 f"{_f(i['headroom_mean_over_admission'], 3)} | {i['ref_entries'] or '—'} | "
                 f"{i['host_matches']}/{i['with_ref']} | {_g(i['max_abs_diff_max'])} | "
                 f"{_f(i['sandbox_gap_share_maxabs'], 3, pct=True)} | "
                 f"{_f(i['selection_gap_share_mean'], 2, pct=True)} / {_f(i['selection_gap_share_max'], 2, pct=True)} | "
                 f"{_f(i['first100_gap_share_max'], 2, pct=True)} |")
    L += ["", "## Checks", ""]
    L += [f"- {c}" for c in s["checks"]] or ["- Card hashes (run meta, instance cards, admission record), code hash and "
                                             "image agree across the run; R_ref is the lowest entry risk on every "
                                             "pair; no repeated records."]
    L += ["", "## What this does not show", "",
          "- The 100-trial gap uses host scores and is not replayed in the sandbox.",
          "- The selection gap bounds, in expectation, how far R_ref sits below the best entry's true risk; it is not "
          "an estimate of that, and it does not bound how far R_ref understates the true risk of the model it picked. "
          "The 10 draws of an instance share the same 10^6 rows, so the average is noisier than the pair count suggests.",
          "- The admission headroom comes from the admission draw and the fixed admission-grid winner as reference, "
          "so \"mean / admission\" mixes draw-to-draw variation with what tuning gains over the grid."]
    return "\n".join(L) + "\n"


def load_admission(path: Path = ADMISSION_CSV) -> dict[str, dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {r["candidate_id"]: {"headroom": float(r["headroom"]), "card_hash": r["card_hash"]}
                for r in csv.DictReader(f) if r["admitted"] == "True"}


def load_cards(ids) -> dict[str, str]:
    from bottomless.scm import Instance

    out = {}
    for iid in ids:
        p = REPO_ROOT / "instances" / f"{iid}.json"
        if p.exists():
            out[iid] = Instance.from_card(json.loads(p.read_text(encoding="utf-8"))).card_hash()
    return out


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        if rows:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the ref-hpo run id to summarise")
    ap.add_argument("--run-id", required=True, help="this summary's run id")
    ap.add_argument("--root", default=str(REPO_ROOT / "results" / "ref-hpo"))
    ap.add_argument("--out-root", default=str(REPO_ROOT / "results" / "refhpo-summary"))
    a = ap.parse_args(argv)
    run_dir = Path(a.root) / a.run
    run = load_run(run_dir)
    admission = load_admission()
    ids = sorted({p["instance_id"] for p in run["pairs"]} | {i for p in run["partitions"].values() for i in p["instances"]})
    s = summarise(run, admission, load_cards(ids))
    out = Path(a.out_root) / a.run_id
    out.mkdir(parents=True, exist_ok=False)
    try:
        source = run_dir.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        source = run_dir.as_posix()
    _write_csv(out / "pairs.csv", s["pairs"])
    _write_csv(out / "instances.csv", s["instances"])
    text = render(s, source)
    (out / "summary.md").write_text(text, encoding="utf-8")
    git = lambda *x: subprocess.run(["git", *x], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    meta = {"experiment": "refhpo-summary", "run_id": a.run_id, "source_run": a.run, "source": source,
            "admission_source": ADMISSION_CSV.relative_to(REPO_ROOT).as_posix(),
            "pairs_read": len(run["pairs"]), "namespaces": s["namespaces"],
            "partial": any(not v["complete"] for v in s["namespaces"].values()),
            "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
            "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "completed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"wrote {out.as_posix()}: {len(s['pairs'])} pairs{' (partial)' if meta['partial'] else ''}")


if __name__ == "__main__":
    main()
