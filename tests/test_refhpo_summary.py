"""analysis/refhpo_summary.py on hand-made ref-hpo records, with the expected numbers worked out by hand."""

from __future__ import annotations

import json

import pytest

from analysis import refhpo_summary as rs

CARD = {"pool-a": "ha", "pool-b": "hb"}


def entry(name, risk, first100=None, ok=True):
    e = {"entry": name, "ok": ok, "risk": risk, "se": 0.001, "error": 0.1, "risk_eval": risk, "refit_diff": 0.0}
    if first100 is None and name.startswith("grid:"):
        first100 = risk  # a one-trial grid entry's first-100 best is its only trial, as refhpo.finalize records it
    if first100 is not None:
        e["risk_first100"] = first100
    return e


def pair(iid, d, R=0.30, T=0.40, sandbox=None, match=True, sel_risk=None, entries=None, card=None, ns="main",
         code="c1", image="img", status="ok", replays=None):
    entries = entries if entries is not None else [entry("tpe:a", R, R + 0.005), entry("tpe:b", R + 0.01, R + 0.01),
                                                   entry("grid:x", R + 0.02)]
    reps = replays if replays is not None else [{"passes": True, "max_abs_diff": 1e-15 if match else 1e-3,
                                                 "matches_host": match, "risk_sandbox": sandbox if sandbox is not None else R}]
    return {"pair": f"{ns}-{iid}-d{d}", "namespace": ns, "instance_id": iid, "draw": d,
            "card_hash": card or CARD[iid], "priv_err_max": 1e-14, "entries": entries, "T_start": T, "status": status,
            "replays": reps, "skipped_known_breaches": [], "code_hashes": [code], "image_id": image,
            "eval_selected_entry": "tpe:a" if sel_risk is None else "tpe:b",
            "eval_selected_risk": R if sel_risk is None else sel_risk, "ref_entry": "tpe:a", "ref_rank_in_entry": 0,
            "R_ref": R, "R_ref_se": 0.001, "R_ref_sandbox": sandbox if sandbox is not None else R,
            "ref_matches_host": match, "headroom": T - R, "headroom_paired_se": 0.0005,
            "finished_utc": f"2026-10-05T0{d}:00:00+00:00"}


def make_run(tmp_path, pairs_by_file, partition=None, meta_extra=None, sessions=None):
    d = tmp_path / "ref-hpo-x"
    d.mkdir()
    meta = {"run_id": "ref-hpo-x", "code_hash": "c1", "image_id": "img", "card_hashes": dict(CARD), **(meta_extra or {})}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    part = partition or {"instances": ["pool-a", "pool-b"], "draws": [0, 1], "workers": 2, "trials": 200, "replay": True}
    (d / "partition-main.json").write_text(json.dumps(part), encoding="utf-8")
    for name, recs in pairs_by_file.items():
        (d / name).write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    sessions = sessions or [{"namespace": "main", "worker": 0, "started_utc": "2026-10-04T22:00:00+00:00"}]
    (d / "sessions-main-w0.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sessions), encoding="utf-8")
    return d


ADM = {"pool-a": {"headroom": 0.1, "card_hash": "ha"}, "pool-b": {"headroom": 0.2, "card_hash": "hb"}}


def test_pair_row_by_hand():
    # headroom 0.1; sandbox 0.3001 -> gap 1e-4 = 0.1% of headroom; the 20k pick's 10^6 risk 0.302 -> 2%;
    # best at 100 trials min(0.305, 0.31, 0.32) = 0.305 vs best 0.30 -> 0.005 = 5%; R_ref − best grid = −0.02
    r = rs.pair_row(pair("pool-a", 0, R=0.30, T=0.40, sandbox=0.3001, sel_risk=0.302))
    assert r["headroom"] == pytest.approx(0.1)
    assert r["sandbox_gap"] == pytest.approx(1e-4) and r["sandbox_gap_share"] == pytest.approx(1e-3)
    assert r["selection_gap"] == pytest.approx(0.002) and r["selection_gap_share"] == pytest.approx(0.02)
    assert r["first100_gap"] == pytest.approx(0.005) and r["first100_gap_share"] == pytest.approx(0.05)
    assert r["R_ref_minus_best_grid"] == pytest.approx(-0.02)
    assert (r["replays"], r["replays_failed"], r["entries_failed"]) == (1, 0, 0)


def test_failed_entries_are_left_out_and_counted():
    es = [entry("tpe:a", 0.30, 0.30), entry("tpe:b", 0.25, 0.25, ok=False), entry("grid:x", 0.29)]
    r = rs.pair_row(pair("pool-a", 0, R=0.30, entries=es))
    # the failed entry's 0.25 is ignored: best 0.29 (grid), best at 100 min(0.30, 0.29) = 0.29 -> gap 0
    assert r["entries_failed"] == 1 and r["first100_gap"] == 0
    assert r["R_ref_minus_best_grid"] == pytest.approx(0.01)  # R_ref above the grid entry: flagged


def test_summary_progress_instances_and_checks(tmp_path):
    p_a0 = pair("pool-a", 0, R=0.30, T=0.40, sandbox=0.30005, match=False)  # headroom 0.10, gap 5e-5 = 0.05%
    p_a1 = pair("pool-a", 1, R=0.31, T=0.43)  # headroom 0.12
    p_b0 = pair("pool-b", 0, R=0.50, T=0.70, sel_risk=0.504)  # headroom 0.20; selection gap 0.004 = 2%
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [p_a0, p_b0], "pairs-main-w1.jsonl": [p_a1]})
    s = rs.summarise(rs.load_run(run_dir), ADM, dict(CARD))
    assert s["namespaces"]["main"] == {"planned": 4, "done": 3, "complete": False}
    assert s["host_matches"] == 2 and s["mismatched_pairs"] == ["main-pool-a-d0"]
    assert s["sandbox_gap_maxabs"] == pytest.approx(5e-5) and s["sandbox_gap_share_maxabs"] == pytest.approx(5e-4)
    assert s["selected_entry_is_ref"] == 2
    assert s["selection_gap_share_mean"] == pytest.approx(0.02 / 3) and s["selection_gap_share_max"] == pytest.approx(0.02)
    # 100-trial gaps: 0.005 / 0.10, 0.005 / 0.12, 0.005 / 0.20
    assert s["first100_gap_share_max"] == pytest.approx(0.05)
    assert s["first100_gap_share_mean"] == pytest.approx((0.05 + 0.005 / 0.12 + 0.025) / 3)
    assert s["hours_first_start_to_last_pair"] == pytest.approx(3.0)  # 22:00 to 01:00
    a = next(i for i in s["instances"] if i["instance_id"] == "pool-a")
    b = next(i for i in s["instances"] if i["instance_id"] == "pool-b")
    assert (a["planned"], a["done"], a["with_ref"]) == (2, 2, 2)
    assert a["headroom_mean"] == pytest.approx(0.11) and a["headroom_sd"] == pytest.approx(0.02 / 2 ** 0.5)
    assert a["headroom_mean_over_admission"] == pytest.approx(1.1) and a["host_matches"] == 1
    assert (b["done"], b["headroom_sd"], b["headroom_mean_over_admission"]) == (1, None, pytest.approx(1.0))
    assert s["checks"] == []
    text = rs.render(s, "results/ref-hpo/ref-hpo-x")
    assert "(partial: the run is not finished)" in text and "main: 3 of 4 planned pairs done" in text
    assert "Not matching: main-pool-a-d0" in text


def test_duplicates_are_used_once_and_differing_records_are_left_out(tmp_path):
    same = pair("pool-a", 0)
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [same, pair("pool-b", 0, R=0.5, T=0.7)],
                                  "pairs-main-w1.jsonl": [same, pair("pool-b", 0, R=0.51, T=0.7)]})
    s = rs.summarise(rs.load_run(run_dir), ADM, dict(CARD))
    assert s["duplicates"] == ["main-pool-a-d0"] and s["ambiguous"] == ["main-pool-b-d0"]
    assert [r["pair"] for r in s["pairs"]] == ["main-pool-a-d0"]
    assert any("several differing records" in c for c in s["checks"])
    assert any("identical repeated records" in c for c in s["checks"])


def test_checks_flag_card_code_image_and_status(tmp_path):
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [
        pair("pool-a", 0, card="other"), pair("pool-a", 1, code="c2"), pair("pool-b", 0, image="img2"),
        pair("pool-b", 1, status="no candidate passed the sandbox limits")]})
    s = rs.summarise(rs.load_run(run_dir), ADM, {"pool-a": "ha", "pool-b": "hb"})
    msgs = "\n".join(s["checks"])
    assert "main-pool-a-d0: card hash differs from the run's meta.json" in msgs
    assert "main-pool-a-d0: card hash differs from instances/pool-a.json" in msgs
    assert "code hashes ['c1', 'c2']" in msgs and "images ['img', 'img2']" in msgs
    assert "main-pool-b-d1: status 'no candidate passed the sandbox limits'" in msgs


def test_a_torn_last_line_is_skipped(tmp_path):
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [pair("pool-a", 0)]})
    with (run_dir / "pairs-main-w0.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"pair": "main-pool-a-d1", "namesp')
    assert [p["pair"] for p in rs.load_run(run_dir)["pairs"]] == ["main-pool-a-d0"]


def test_main_writes_the_files(tmp_path):
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [pair("pool-a", d) for d in (0, 1)] +
                                  [pair("pool-b", d, R=0.5, T=0.7) for d in (0, 1)]})
    out_root = tmp_path / "out"
    rs.main(["--run", "ref-hpo-x", "--run-id", "s1", "--root", str(run_dir.parent), "--out-root", str(out_root)])
    out = out_root / "s1"
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["partial"] is False and meta["pairs_read"] == 4 and meta["source_run"] == "ref-hpo-x"
    assert (out / "pairs.csv").read_text(encoding="utf-8").count("\n") == 5
    assert (out / "instances.csv").read_text(encoding="utf-8").count("\n") == 3
    assert "(partial" not in (out / "summary.md").read_text(encoding="utf-8")


def test_worker_sessions_count_start_records_only(tmp_path):
    # refhpo.py also writes exit records (worker, no namespace) and per-pair error records (neither) to the sessions
    # files; one worker started twice, plus one exit and one error record, is 2 sessions
    sess = [{"namespace": "main", "worker": 0, "started_utc": "2026-10-04T22:00:00+00:00"},
            {"namespace": "main", "worker": 0, "started_utc": "2026-10-04T23:00:00+00:00"},
            {"worker": 0, "exit_reason": "done"}, {"pair": "main-pool-a-d0", "error": "x"}]
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [pair("pool-a", 0)]}, sessions=sess)
    s = rs.summarise(rs.load_run(run_dir), ADM, dict(CARD))
    assert s["worker_sessions"] == 2 and s["hours_first_start_to_last_pair"] == pytest.approx(2.0)


def test_every_table_row_has_the_header_s_cell_count(tmp_path):
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [pair("pool-a", 0), pair("pool-b", 0, R=0.5, T=0.7)]})
    text = rs.render(rs.summarise(rs.load_run(run_dir), ADM, dict(CARD)), "x")
    table = [ln for ln in text.splitlines() if ln.startswith("|")]
    assert len(table) == 4  # header, delimiter, 2 instances
    assert len({ln.count("|") for ln in table}) == 1


def test_largest_probability_difference_is_reported(tmp_path):
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [pair("pool-a", 0, match=False), pair("pool-a", 1)]})
    s = rs.summarise(rs.load_run(run_dir), ADM, dict(CARD))
    assert (s["max_abs_diff"], s["max_abs_diff_pair"]) == (1e-3, "main-pool-a-d0")
    assert s["max_abs_diff_matching"] == 1e-15
    assert "Largest probability difference between sandbox and host: 0.001 (main-pool-a-d0)" in rs.render(s, "x")


def test_a_lower_100_trial_best_and_a_missing_first_100_score():
    # tpe:b's first-100 best scores 0.299 on 10^6 rows, below the 200-trial best 0.30: a gap of -1% of 0.1
    r = rs.pair_row(pair("pool-a", 0, R=0.30, entries=[entry("tpe:a", 0.30, 0.30), entry("tpe:b", 0.31, 0.299)]))
    assert r["first100_gap"] == pytest.approx(-0.001) and r["first100_gap_share"] == pytest.approx(-0.01)
    # tpe:a had no successful trial among its first 100: at 100 trials the best is tpe:b's 0.35, a gap of 0.05
    r = rs.pair_row(pair("pool-a", 0, R=0.30, entries=[entry("tpe:a", 0.30), entry("tpe:b", 0.35, 0.35)]))
    assert r["first100_gap"] == pytest.approx(0.05)


def test_negative_100_trial_gaps_are_counted(tmp_path):
    lower = pair("pool-a", 1, R=0.30, entries=[entry("tpe:a", 0.30, 0.30), entry("tpe:b", 0.31, 0.299)])
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [pair("pool-a", 0), lower]})
    s = rs.summarise(rs.load_run(run_dir), ADM, dict(CARD))
    assert (s["first100_gap_negative"], s["first100_gap_zero"], s["first100_gap_pairs"]) == (1, 0, 2)
    assert s["first100_gap_share_min"] == pytest.approx(-0.01) and s["first100_gap_share_max"] == pytest.approx(0.05)


def test_no_selection_gap_when_a_breach_moved_r_ref(tmp_path):
    # the lowest entry (tpe:a, 0.30) broke a limit, so R_ref is tpe:b's 0.31; the 20k pick's 0.30 would give a
    # negative "gap"; it is left out and the pair is flagged
    moved = pair("pool-a", 0, R=0.31, T=0.41, sel_risk=0.30,
                 entries=[entry("tpe:a", 0.30, 0.30), entry("tpe:b", 0.31, 0.31)])
    r = rs.pair_row(moved)
    assert r["ref_is_lowest_entry"] is False and r["selection_gap"] is None
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [moved, pair("pool-a", 1)]})
    s = rs.summarise(rs.load_run(run_dir), ADM, dict(CARD))
    assert s["ref_not_lowest_entry"] == ["main-pool-a-d0"] and s["selection_gap_pairs"] == 1
    assert any("R_ref is not the lowest entry risk" in c for c in s["checks"])


def test_admission_card_hash_is_checked_and_any_difference_makes_repeats_ambiguous(tmp_path):
    a = pair("pool-a", 0)
    b = {**a, "R_ref_sandbox": a["R_ref"] + 1e-5}  # same R_ref and T_start, different sandbox risk
    run_dir = make_run(tmp_path, {"pairs-main-w0.jsonl": [a, pair("pool-b", 0, R=0.5, T=0.7)],
                                  "pairs-main-w1.jsonl": [b]})
    adm = {**ADM, "pool-b": {"headroom": 0.2, "card_hash": "other"}}
    s = rs.summarise(rs.load_run(run_dir), adm, dict(CARD))
    assert s["ambiguous"] == ["main-pool-a-d0"] and s["duplicates"] == []
    assert any("main-pool-b-d0: card hash differs from the admission record" in c for c in s["checks"])
