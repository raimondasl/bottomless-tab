"""analysis/h285_trials.py: the 285H's trial loops against the N100 pilot (issue #67, step 3), on synthetic records:
the cited figures against the committed files they cite, the rule's N100 constants against the committed contention
record, the interval helpers against published values, the factor rule (its loop bootstrap within n against the exact
distribution, the verdict in both directions, the guards that keep it unread), row 19's paired criterion, the memory
at full load, the superseded reading, the trial and N100 sides read and compared, and the written outputs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from analysis import h285_trials as ht
from analysis import memlog as ml
from bottomless.seeds import REPO_ROOT
from harness import machines

LUNA = ["pilot-pool-000-d0-n200-F1-D1-K100-luna-flex", "pilot-pool-003-d0-n2000-F1-D1-K100-luna-flex"]
CELLS = [f"pilot-pool-{i:03d}-d0-n{n}-F1-D1-K100-luna-flex" for n in (200, 2000, 20000) for i in (0, 3, 7, 29)]
CSV_FIELDS = ["loop_id", "n_val", "a", "k", "tercile", "status", "outcome", "failure_stage", "stage_reached",
              "predict_timeout_s", "tries", "phase_start_utc", "phase_end_utc", "phase_seconds", "overlap_seconds",
              "overlap_share", "overlap_uncapped_seconds", "overlap_nopoll_seconds", "busy", "any_overlap",
              "busy_no_polls", "train_seconds", "predict_seconds", "excluded"]


def test_every_cited_figure_is_in_the_file_it_cites():
    missing = sorted({path for (_, path, _) in ht.CITED.values() if not (REPO_ROOT / path).exists()})
    for key, (value, path, text) in ht.CITED.items():
        if path in missing:
            continue
        body = (REPO_ROOT / path).read_text(encoding="utf-8")
        assert text in body, (key, path)
    # the trials ran at G1's factor 0.303, which ht.FACTOR states; the h285 profile holds the grid's 0.292 since the M2
    # configs' PR (decisions 2026-10-17, item 1), so the trials' factor is no longer the profile's
    assert ht.FACTOR == machines.G1_FACTOR == 0.303 and machines.PROFILES["h285"].time_factor == 0.292
    if ht.CITED["n100_slot_s_per_attempt"][1] not in missing:
        assert str(ht.CITED["n100_slot_s_per_attempt"][0]) in (REPO_ROOT / ht.CITED["n100_slot_s_per_attempt"][1]
                                                              ).read_text(encoding="utf-8")
    if missing:
        pytest.skip(f"not in this clone, not checked: {missing}")


def test_the_rule_constants_are_the_n100_record_and_the_decision():
    rows, meta = ht.n100_quiet()  # the committed contention record, quiet reading
    r = ht.rates(rows, ht.n100_kind)
    assert (r["attempts"], r["failed"], r["predict_timeout"]) == (3464, 412, 270) == tuple(ht.N100_QUIET.values())
    assert f"{ht.RULE_THRESHOLD:.6f}" == "0.077945" and ht.RULE_THRESHOLD == 270 / 3464
    assert ht.RULE_RUN == "h285-trial-luna12-20261015" and ht.RULE_REPS == 10_000
    cfg = json.loads((REPO_ROOT / "harness" / "configs" / "h285-trial-luna.json").read_text(encoding="utf-8"))
    (g,) = cfg["groups"]
    assert ht.RULE_CELLS == {(i, n, d) for i in g["instances"] for n in g["n_val"] for d in g["draws"]}
    assert len(ht.RULE_CELLS) == 12 and ht.ROW19_MARGIN == 0.05
    assert ht.cited("n100_quiet_predict_timeouts") == ht.N100_QUIET["predict_timeout"]


def test_the_intervals_match_published_values():
    # Newcombe (1998), Statistics in Medicine 17, 873-890, Table II example (method 10): 56/70 - 48/80
    d, lo, hi = ht.newcombe(56, 70, 48, 80)
    assert d == pytest.approx(0.2) and lo == pytest.approx(0.0524, abs=5e-4) and hi == pytest.approx(0.3339, abs=5e-4)
    lo, hi = ht.wilson(81, 263)  # Newcombe (1998), Statistics in Medicine 17, 857-872: 81/263 -> 0.2553-0.3662

    assert lo == pytest.approx(0.2553, abs=5e-4) and hi == pytest.approx(0.3662, abs=5e-4)
    assert ht.wilson(0, 0) is None and ht.newcombe(1, 0, 1, 2) is None


def _counts(per_n: dict[int, list[tuple[int, int]]]) -> list[dict]:
    return [{"loop": f"L{n}-{i}", "n_val": n, "predict_timeout": e, "attempts": m}
            for n, loops in per_n.items() for i, (e, m) in enumerate(loops)]


def test_the_loop_bootstrap_resamples_within_n_and_matches_the_exact_distribution():
    # identical loops within each n, different across n: every replicate keeps each n's share, so the interval is
    # the point; resampling across n would spread it
    same = ht.cluster_rate(_counts({200: [(0, 10)] * 4, 2000: [(1, 10)] * 4, 20000: [(2, 10)] * 4}), "predict_timeout")
    assert same["rate"] == pytest.approx(0.1) and same["lo"] == pytest.approx(0.1) and same["hi"] == pytest.approx(0.1)
    # loops (0, 0, 2, 2) of 10 at each n: a replicate's events are 2 x Binomial(12, 1/2) over 120 attempts.
    # P(X <= 2) = 79/4096 = 0.019 and P(X <= 3) = 299/4096 = 0.073, so the 2.5% point is 3 (rate 0.05) and by
    # symmetry the 97.5% point is 9 (0.15)
    mix = ht.cluster_rate(_counts({n: [(0, 10), (0, 10), (2, 10), (2, 10)] for n in (200, 2000, 20000)}),
                          "predict_timeout")
    assert (mix["events"], mix["attempts"], mix["rate"]) == (12, 120, pytest.approx(0.1))
    assert mix["lo"] == pytest.approx(0.05) and mix["hi"] == pytest.approx(0.15) and mix["reps_used"] == 10_000
    again = ht.cluster_rate(_counts({n: [(0, 10), (0, 10), (2, 10), (2, 10)] for n in (200, 2000, 20000)}),
                            "predict_timeout")
    assert again == mix  # the fixed seed
    # the estimate is total over total, not the mean of the loops' rates
    uneven = ht.cluster_rate(_counts({200: [(1, 10), (1, 40)]}), "predict_timeout")
    assert uneven["rate"] == pytest.approx(2 / 50)
    assert ht.cluster_rate(_counts({200: [(0, 0)]}), "predict_timeout") is None


def test_each_replicate_is_total_over_total_drawn_as_the_docstring_says():
    # unequal attempts per loop, so total over total and the mean of the loops' rates differ; the draws as documented:
    # per n in increasing order, one (reps, loops) block of rng.integers from the seeded generator
    per_n = {2000: [(2, 40), (0, 3), (1, 1), (5, 60)], 200: [(1, 2), (0, 50), (3, 10), (0, 5)]}
    got = ht.cluster_rate(_counts(per_n), "predict_timeout")
    rng = np.random.default_rng(ht.RULE_SEED)
    ev, at, mr = np.zeros(ht.RULE_REPS), np.zeros(ht.RULE_REPS), np.zeros(ht.RULE_REPS)
    for n in sorted(per_n):
        e = np.array([x[0] for x in per_n[n]], dtype=float)
        m = np.array([x[1] for x in per_n[n]], dtype=float)
        idx = rng.integers(0, len(e), size=(ht.RULE_REPS, len(e)))
        ev, at, mr = ev + e[idx].sum(axis=1), at + m[idx].sum(axis=1), mr + (e / m)[idx].sum(axis=1)
    lo, hi = np.quantile(ev / at, [0.025, 0.975])
    assert (got["lo"], got["hi"]) == (pytest.approx(lo), pytest.approx(hi))
    assert got["rate"] == pytest.approx(12 / 171)
    mlo, mhi = np.quantile(mr / 8, [0.025, 0.975])  # the mean of the loops' rates: a different interval
    assert abs(mlo - lo) > 0.01 or abs(mhi - hi) > 0.01


def test_row19s_bootstrap_resamples_cells_within_n():
    cells = [{"n_val": n, "d": d} for n, d in ((200, 0.1), (2000, -0.2), (20000, 0.4)) for _ in range(4)]
    m = ht.cluster_mean_diff(cells, "d", np.random.default_rng(1))
    assert m["mean"] == pytest.approx(0.1) and m["lo"] == pytest.approx(0.1) and m["hi"] == pytest.approx(0.1)
    assert m["cells"] == 12 and ht.cluster_mean_diff([], "d", np.random.default_rng(1)) is None


def test_the_verdict_reads_both_directions_and_needs_the_interval_to_exclude():
    t = ht.RULE_THRESHOLD
    assert ht.rule_verdict(t + 1e-9, 0.2) == "fires (above)"
    assert ht.rule_verdict(0.0, t - 1e-9) == "fires (below)"
    assert ht.rule_verdict(0.05, 0.10) == "stands"
    assert ht.rule_verdict(t, 0.2) == "stands" and ht.rule_verdict(0.0, t) == "stands"  # touching is not excluding


def _rec(loop: str, a: int, t0: float, *, status="valid", kind=None, train=10.0, pred=6.0, pto=60.0, blocked=None,
         would=False, api=5.0, wait=0.0, cpu=20.0, cost=0.001) -> dict:
    def iso(x):
        return datetime.fromtimestamp(x, timezone.utc).isoformat()

    phase = (train or 0.0) + (pred or 0.0)
    return {"loop_id": loop, "a": a, "status": status, "failure_kind": kind, "created_utc": iso(t0),
            "committed_utc": iso(t0 + api + wait + phase), "api_seconds": api, "slot_wait_seconds": wait,
            "train_seconds": train, "predict_seconds": pred if status == "valid" or kind == "predict_timeout" else None,
            "predict_timeout_s": pto, "accept_blocked": blocked, "would_accept": would, "cpu_seconds": cpu,
            "cost_usd_list": cost}


def _n_val(loop: str) -> int:
    return int(loop.split("-n")[1].split("-")[0])


def _cell(loop: str) -> dict:
    """The spec's cell fields from a pilot loop id (pilot-pool-000-d0-n200-...)."""
    parts = loop.split("-")
    return {"instance_id": f"{parts[1]}-{parts[2]}", "draw": int(parts[3][1:]), "n_val": _n_val(loop)}


def _write_run(raw: Path, run: str, recs: dict[str, list[dict]], train_limit: float = 90.9,
               done: dict[str, bool] | None = None) -> None:
    for loop, rows in recs.items():
        d = raw / "loops" / run / "loops" / loop
        d.mkdir(parents=True)
        (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [{"a": 0, "loop_id": loop}] + rows),
                                           encoding="utf-8")
        (d / "spec.json").write_text(json.dumps({"machine": "h285", "machine_time_factor": 0.303, **_cell(loop),
                                                 "limits": {"train_seconds": train_limit}}), encoding="utf-8")
        ok = True if done is None else done.get(loop, True)
        (d / "loop.json").write_text(json.dumps({"loop_id": loop, "exit_reason": "done" if ok else "stopped by request",
                                                 "done": ok}), encoding="utf-8")


def _n100_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})


def _n(loop, a, status="valid", outcome="valid", busy=0, anyo=0, excluded="", train=100.0, pred=30.0, pto=60.0):
    return {"loop_id": loop, "n_val": 200, "a": a, "status": status, "outcome": outcome, "busy": busy if not excluded
            else "", "any_overlap": anyo if not excluded else "", "excluded": excluded, "train_seconds": train,
            "predict_seconds": pred if status == "valid" else "", "predict_timeout_s": pto}


def _rule_run(tmp_path: Path, done: dict[str, bool] | None = None, dupe: bool = False,
              cells: list[str] = CELLS) -> tuple[Path, Path]:
    """12 cells of 10 attempts: predict time-outs (0, 0, 2, 2) at each n (the 2nd and 4th instance's loops), one
    reply failure (no training) in every loop, and a duplicate record if asked. The N100 side: 10 quiet attempts per
    cell, 1 failed (a predict time-out in the first cell of each n, else a syntax error)."""
    raw, t = tmp_path / "raw", 1_800_000_000.0
    recs = {}
    for j, loop in enumerate(cells):
        timeouts = 2 if j % 2 else 0
        rows = [_rec(loop, a, t + 100 * a, status="failed" if a <= timeouts else "valid",
                     kind="predict_timeout" if a <= timeouts else None, pred=60.0 if a <= timeouts else 6.0)
                for a in range(1, 10)]
        rows.append(_rec(loop, 10, t + 1000, status="failed", kind="reply_error", train=None, pred=None))
        if dupe and j == 0:
            rows.append(dict(rows[-1]))
        recs[loop] = rows
    _write_run(raw, "trial-luna12", recs, done=done)
    contention = tmp_path / "attempts.csv"
    rows = []
    for j, loop in enumerate(cells):
        for a in range(1, 11):
            if a == 1:
                kind = "predict_timeout" if j % 4 == 0 else "syntax_error"
                rows.append(_n(loop, a, "failed", kind))
            else:
                rows.append(_n(loop, a))
    _n100_csv(contention, rows)
    return raw, contention


def test_the_rule_reads_every_committed_attempt_of_the_twelve_cells(tmp_path):
    raw, contention = _rule_run(tmp_path)
    s = ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")
    r = s["rule"]
    assert r["per_n"] == {"200": 4, "2000": 4, "20000": 4} and r["not_ended"] == [] and r["duplicates"] == 0
    # 12 loops x 10 committed attempts (the reply failures count); 2 time-outs in 6 loops
    assert (r["events"], r["attempts"], r["rate"]) == (12, 120, pytest.approx(0.1))
    assert r["lo"] == pytest.approx(0.05) and r["hi"] == pytest.approx(0.15) and r["verdict"] == "stands"
    assert r["wilson"] == ht.wilson(12, 120)
    assert r["failed"]["events"] == 6 * 3 + 6 and r["failed"]["n100"] == [412, 3464]
    assert r["failed"]["diff"] == ht.newcombe(24, 120, 412, 3464)
    # row 19: per cell, trial minus N100. failures: 0.1 - 0.1 = 0 in the loops without time-outs, 0.3 - 0.1 in the
    # others, so the mean is +0.1; predict time-outs: per n (0 - 0.1, 0.2 - 0, 0 - 0, 0.2 - 0), mean +0.075
    r19 = r["row19"]
    assert len(r19["cells"]) == 12 and r19["missing"] == []
    assert r19["failed"]["mean"] == pytest.approx(0.1) and r19["predict_timeout"]["mean"] == pytest.approx(0.075)
    assert r19["failed"]["excludes_0"] and r19["failed"]["passes_margin"] and r19["failed"]["material"]
    assert r19["predict_timeout"]["passes_margin"]
    assert s["n100"]["matches_rule_constants"] is False  # synthetic N100 side


@pytest.mark.parametrize("timeouts, verdict", [(0, "fires (below)"), (6, "fires (above)")])
def test_the_rule_fires_in_both_directions(tmp_path, timeouts, verdict):
    raw, t = tmp_path / "raw", 1_800_000_000.0
    recs = {loop: [_rec(loop, a, t + 100 * a, status="failed" if a <= timeouts else "valid",
                        kind="predict_timeout" if a <= timeouts else None) for a in range(1, 11)] for loop in CELLS}
    _write_run(raw, "trial-luna12", recs)
    contention = tmp_path / "attempts.csv"
    _n100_csv(contention, [_n(loop, 1) for loop in CELLS])
    r = ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")["rule"]
    assert r["verdict"] == verdict and r["lo"] == r["hi"] == pytest.approx(timeouts / 10)


def test_before_every_loop_ends_the_rules_run_is_not_reported_at_all(tmp_path):
    # one loop paused: no section may show the run's rates, so the script refuses and writes nothing
    raw, contention = _rule_run(tmp_path / "a", done={CELLS[5]: False})
    with pytest.raises(SystemExit, match="1 of its 12 loops have not ended"):
        ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")
    out = tmp_path / "a" / "out"
    with pytest.raises(SystemExit, match="no interim look"):
        ht.main(["--run", "luna=trial-luna12", "--run-id", "t1", "--rule-run", "trial-luna12", "--raw-root", str(raw),
                 "--contention", str(contention), "--out-root", str(out)])
    assert not out.exists()
    # a loop that has not started has no folder: fewer than 12 loops is not the end either
    raw, t = tmp_path / "c" / "raw", 1_800_000_000.0
    _write_run(raw, "trial-luna12", {LUNA[0]: [_rec(LUNA[0], 1, t)]})
    contention = tmp_path / "c" / "attempts.csv"
    _n100_csv(contention, [_n(LUNA[0], 1)])
    with pytest.raises(SystemExit, match="0 of its 1 loops have not ended"):
        ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")
    assert ht.analyse({"luna": "trial-luna12"}, raw, contention)["rule"] is None  # not the rule's run: reported
    # the same folder (the first two on Windows; the folder actually read for the others): refused, not reported
    for spelling in ("TRIAL-LUNA12", "trial-luna12.", "trial-luna12/", "./trial-luna12", "trial-luna12/loops/.."):
        with pytest.raises(SystemExit, match="spell it exactly"):
            ht.analyse({"luna": spelling}, raw, contention, rule_run="trial-luna12")


def test_the_rule_is_not_read_with_two_records_for_an_attempt_or_other_cells(tmp_path):
    raw, contention = _rule_run(tmp_path / "b", dupe=True)
    r = ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")["rule"]
    assert r["verdict"] == "not read: 1 attempts have more than one record" and "rate" not in r
    # 12 ended loops, 4 per n, but a draw-1 loop in place of one cell
    other = [c.replace("pool-029-d0-n2000", "pool-029-d1-n2000") for c in CELLS]
    raw, contention = _rule_run(tmp_path / "d", cells=other)
    r = ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")["rule"]
    assert r["per_n"] == {"200": 4, "2000": 4, "20000": 4} and not r["cells_ok"]
    assert r["verdict"].startswith("not read: the run is not exactly the 12 pilot draw-0 cells") and "rate" not in r


def test_the_memory_at_full_load_is_read_at_the_samples_with_six_containers_running():
    t = 1_800_000_000.0
    # six containers from t+5 for 150 s (committed t+155), then one from t+405 for 20 s (committed t+421)
    rows = [_rec(f"L{i}", 1, t, train=100.0, pred=50.0, cpu=150.0) for i in range(6)] + [_rec("L0", 2, t + 400)]

    def smp(dt, gib, pct):
        return {"t": datetime.fromtimestamp(t + dt, timezone.utc), "vmmem_gib": gib, "commit_pct": pct}

    samples = [smp(0, 15.0, 90.0), smp(60, 7.5, 60.0), smp(200, 9.0, 70.0), smp(410, 5.0, 50.0), smp(500, 12.0, 80.0)]
    m = ht.memory_in_run(samples, rows)
    assert m["samples"] == 3 and m["running_counts"] == {"0": 1, "1": 1, "6": 1} and m["max_running"] == 6
    assert m["vmmem_peak"]["value"] == 9.0 and m["vmmem_peak"]["running"] == 0 and m["commit_peak"]["value"] == 70.0
    assert m["full_load_samples"] == 1 and m["full_load_vmmem_peak"]["value"] == 7.5
    assert m["full_load_commit_peak"]["value"] == 60.0
    assert ht.memory_in_run([], rows)["full_load_vmmem_peak"] is None and ht.memory_in_run(samples, []) is None


def test_the_slowdown_interpolates_the_285h_figures_and_the_superseded_call():
    s1, s6 = ht.cited("s1"), ht.cited("s6")
    assert ht.slowdown(0.5) == ht.slowdown(1) == s1 and ht.slowdown(3) == 1.0 and ht.slowdown(6) == ht.slowdown(9) == s6
    assert ht.slowdown(2) == pytest.approx((s1 + 1) / 2) and ht.slowdown(4.5) == pytest.approx((1 + s6) / 2)
    exp = ht.slowdown(4) / s6
    right = ht.factor_check({"ratio": exp, "lo": exp * 0.9, "hi": exp * 1.1}, 4)
    assert right["implied_factor"] == pytest.approx(ht.FACTOR) and right["call"] == "consistent"
    loose = ht.factor_check({"ratio": exp * 0.5, "lo": exp * 0.45, "hi": exp * 0.55}, 4)
    assert loose["call"] == "too loose" and loose["implied_hi"] < ht.FACTOR
    tight = ht.factor_check({"ratio": exp * 1.5, "lo": exp * 1.4, "hi": exp * 1.6}, 4)
    assert tight["call"] == "too tight" and tight["implied_lo"] > ht.FACTOR
    assert ht.factor_check(None, 4) is None and ht.factor_check({"ratio": 1, "lo": 1, "hi": 1}, None) is None


def test_the_trial_and_the_n100_sides_are_read_and_compared(tmp_path):
    raw = tmp_path / "raw"
    t = 1_800_000_000.0
    # two loops whose container phases overlap: loop A 5-21 s, loop B 10-26 s after t (16 s each); then A alone
    recs = {LUNA[0]: [_rec(LUNA[0], 1, t), _rec(LUNA[0], 2, t + 100, status="failed", kind="predict_timeout", pred=60.0),
                      _rec(LUNA[0], 3, t + 200, blocked="predict_headroom", would=True, pred=50.0)],
            LUNA[1]: [_rec(LUNA[1], 1, t + 5), _rec(LUNA[1], 2, t + 300, status="failed", kind="train_timeout",
                                                    train=90.9, pred=None)]}
    _write_run(raw, "trial-luna", recs)
    contention = tmp_path / "attempts.csv"
    _n100_csv(contention, [_n(LUNA[0], 1), _n(LUNA[0], 2, "failed", "predict_timeout", pred=60.0),
                           _n(LUNA[0], 3, busy=1, anyo=1),  # busy: not quiet, left out
                           _n(LUNA[1], 1, anyo=1),  # low overlap: not quiet, left out
                           _n(LUNA[1], 2, "failed", "syntax_error", excluded="no container (the reply failed before "
                                                                              "training)", train="", pred=""),
                           _n("pilot-pool-007-d0-n2000-F1-D1-K100-luna-flex", 1)])  # another cell: all-loops only
    s = ht.analyse({"luna": "trial-luna"}, raw, contention)
    assert s["rule"] is None and s["runs"]["luna"]["memory"] is None
    lr = s["runs"]["luna"]["rates"]
    assert (lr["attempts"], lr["failed"], lr["predict_timeout"], lr["train_timeout"]) == (5, 2, 1, 1)
    b = s["runs"]["luna"]["blocked"]
    assert (b["blocked"], b["would_accept"], b["attempts"]) == (1, 1, 5)
    assert s["n100"]["quiet"] == 4 and s["n100"]["attempts"] == 6  # quiet: 2 + the zero-exposure one + pool-007
    cmp = s["luna_vs_n100"]
    assert (cmp["same_cells"]["attempts"], cmp["same_cells"]["failed"], cmp["same_cells"]["predict_timeout"]) == (3, 2, 1)
    assert cmp["all_loops"]["attempts"] == 4
    assert cmp["diff_same_cells"]["failed"][0] == pytest.approx(2 / 5 - 2 / 3)
    # shares of the limit, valid attempts: trial predict 6/60, 6/60, 50/60; N100 same cells 30/60 (one valid)
    assert s["runs"]["luna"]["shares"]["predict"]["median"] == pytest.approx(0.1)
    assert cmp["n100_shares_same_cells"]["predict"]["median"] == pytest.approx(0.5)
    assert cmp["ratio_predict"]["ratio"] == pytest.approx(0.2)
    assert s["runs"]["luna"]["shares"]["train"]["median"] == pytest.approx(10 / 90.9)  # the spec's train limit
    assert cmp["n100_shares_same_cells"]["train"]["median"] == pytest.approx(100 / 300)
    f = cmp["factor_predict"]
    assert f["implied_factor"] == pytest.approx(ht.FACTOR * 0.2 * ht.cited("s6") / ht.slowdown(f["concurrency"]))
    # containers at once: A1 [t+5, t+21], B1 [t+10, t+26] overlap 11 s; every other phase alone
    c = s["runs"]["luna"]["concurrency"]
    assert c["max"] == 2 and 1 < c["mean"] < 2
    # as the valid attempts saw it: A1 and B1 each (5 x 1 + 11 x 2) / 16, A3 alone; the superseded reading's c
    assert c["attempt_mean"] == pytest.approx((27 / 16 + 27 / 16 + 1) / 3) and c["attempts"] == 3
    assert cmp["factor_predict"]["concurrency"] == c["attempt_mean"]
    busy = 16 + 16 - 11 + 70 + 60 + 90.9  # A1-B1 union, A2, A3, B2
    area = 16 + 16 + 70 + 60 + 90.9
    assert c["mean"] == pytest.approx(area / busy) and c["busy_hours"] == pytest.approx(busy / 3600)
    # slots busy (post hoc): 5 attempts x 20 slot-s over the run t+5..t+395.9; while both loops ran, t+5..t+265 (loop
    # A's last commit), the 4 attempts committed in it
    assert c["slots_busy_run"] == pytest.approx(100 / 390.9) and c["slots_busy_full"] == pytest.approx(80 / 260)
    assert cmp["factor_predict_slots_full"]["concurrency"] == c["slots_busy_full"] and cmp["cells"] == 2
    pl = {p["loop"]: p for p in s["runs"]["luna"]["per_loop"]}
    assert pl[LUNA[0]]["attempts"] == 3 and pl[LUNA[0]]["slot_s_per_attempt"] == pytest.approx(20.0)
    assert pl[LUNA[0]]["cost_usd_list"] == pytest.approx(0.003)
    assert s["projection"]["at_6"] == pytest.approx(287.3 * 0.190 * 1.466)


def _memlog_csv(path: Path, t: float, rows: list[tuple[float, float | None, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(ml.COLUMNS)
        for dt, gib, pct in rows:
            w.writerow([datetime.fromtimestamp(t + dt, timezone.utc).isoformat(), 300,
                        "" if gib is None else int(gib * ml.GIB), 1, 1e10, 4e10, pct,
                        "vmmem: no reading" if gib is None else ""])


def test_main_writes_its_three_files_names_its_inputs_and_never_overwrites(tmp_path):
    raw, contention = _rule_run(tmp_path)
    t = 1_800_000_000.0
    _write_run(raw, "trial-sol", {"pilot-pool-000-d0-n200-F1-D1-K100-sol": [
        _rec("pilot-pool-000-d0-n200-F1-D1-K100-sol", 1, t)]})
    stopped = "pilot-pool-003-d0-n2000-F1-D1-K100-luna-flex"
    _write_run(raw, "trial-luna4", {stopped: [_rec(stopped, 1, t + 300)]}, done={stopped: False})  # inside its window
    # t+110: all 12 loops' first containers run (t+105 to t+125), but the WSL query failed at that sample
    _memlog_csv(tmp_path / "memlog" / "trial.csv", t, [(110, None, 58.0), (150, 5.1, 61.0), (5000, 4.0, 55.0)])
    args = ["--run", "luna=trial-luna12", "--run", "sol=trial-sol", "--run", "luna4=trial-luna4", "--run-id", "t1",
            "--memlog", "trial",
            "--rule-run", "trial-luna12", "--raw-root", str(raw), "--contention", str(contention),
            "--out-root", str(tmp_path / "out"), "--memlog-root", str(tmp_path / "memlog")]
    assert ht.main(args) == 0
    out = tmp_path / "out" / "t1"
    s, meta = (json.loads((out / f).read_text(encoding="utf-8")) for f in ("summary.json", "meta.json"))
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert set(s["runs"]) == {"luna", "sol", "luna4"} and "files" not in s and s["rule"]["verdict"] == "stands"
    # the stopped run's phase (t+305 to t+321) lies inside the 12-loop run's window; sol's (t+5 to t+21) before it
    ov = s["rule"]["overlapping_runs"]
    assert [o["label"] for o in ov] == ["luna4"] and ov[0]["overlap_hours"] == pytest.approx(16 / 3600)
    assert "luna4 (`trial-luna4`), 0.00 h" in md
    assert meta["versions"]["numpy"] == np.__version__ and len(meta["rule"]["cells"]) == 12
    assert "gives 120 attempts, 12 failed and 3 predict time-outs; the constants are 3464, 412 and 270: " \
           "**they differ.**" in md and "the log samples every 300 s" in md
    assert s["memlog"]["wsl_memory_gib"] == 20.0 and meta["memlog"]["unreadable_rows"] == 0
    assert "**With 6 or more running** (1 samples): WSL memory peak not read (no WSL reading at those samples); " \
           "commit charge peak 58.0 %." in md
    assert "In the window: WSL memory peak 5.10 GiB" in md and "commit charge peak 61.0 % at" in md
    assert any(k.endswith("proposals.jsonl") for k in meta["inputs"]) and any(k.endswith("loop.json")
                                                                             for k in meta["inputs"])
    assert meta["contention"]["quiet"] == 120 and meta["memlog"]["sha256"] and meta["rule"]["seed"] == ht.RULE_SEED
    assert meta["rule"]["threshold"] == ht.RULE_THRESHOLD and meta["rule"]["run"] == "trial-luna12"
    for head in ("## 1.", "## 2.", "## 3.", "## 4.", "## 5.", "## 6.", "## 7.", "## 8."):
        assert head in md
    assert "**0.303 stands**" in md and "0.077945" in md and "WSL peak 5.10 GiB" in md
    assert "commit charge peak 61.0 %" in md and "Row 19's paired criterion" in md
    assert md.endswith("\n") and "\r\n" not in md
    with pytest.raises(SystemExit, match="never overwrites"):
        ht.main(args)
    for bad in (["--run", "luna"], ["--run", "Luna=x y"]):
        with pytest.raises(SystemExit):
            ht.main([*bad, "--run-id", "t2", "--raw-root", str(raw), "--contention", str(contention)])
    with pytest.raises(SystemExit, match="each run once"):
        ht.main(["--run", "luna=trial-luna12", "--run", "x=trial-luna12", "--run-id", "t3", "--raw-root", str(raw),
                 "--contention", str(contention), "--out-root", str(tmp_path / "out")])


def test_without_the_rules_run_the_report_says_so(tmp_path):
    raw, t = tmp_path / "raw", 1_800_000_000.0
    _write_run(raw, "trial-luna", {LUNA[0]: [_rec(LUNA[0], a, t + 100 * a) for a in range(1, 4)]})
    contention = tmp_path / "attempts.csv"
    _n100_csv(contention, [_n(LUNA[0], a) for a in range(1, 4)])
    assert ht.main(["--run", "luna=trial-luna", "--run-id", "t1", "--raw-root", str(raw), "--contention",
                    str(contention), "--out-root", str(tmp_path / "out")]) == 0
    md = (tmp_path / "out" / "t1" / "summary.md").read_text(encoding="utf-8")
    assert f"Not read: the rule's run (`{ht.RULE_RUN}`) was not given." in md and "## 2." not in md
    assert "No memory log was given." in md
