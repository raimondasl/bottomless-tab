"""analysis/h285_whatif.py and analysis/h285_rule_verify.py, on synthetic records: the readings come from
harness.machines, each attempt's what-if outcome, the censored cells, the what-if read with the rule's statistic, the
seed spread, the outputs; and the independent re-derivation agreeing with analysis/h285_trials.py."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from analysis import h285_rule_verify as hv
from analysis import h285_trials as ht
from analysis import h285_whatif as hw
from harness import machines

CELLS = [f"pilot-pool-{i:03d}-d0-n{n}-F1-D1-K100-luna-flex" for n in (200, 2000, 20000) for i in (0, 3, 7, 29)]
CSV_FIELDS = ["loop_id", "n_val", "a", "k", "tercile", "status", "outcome", "failure_stage", "stage_reached",
              "predict_timeout_s", "tries", "phase_start_utc", "phase_end_utc", "phase_seconds", "overlap_seconds",
              "overlap_share", "overlap_uncapped_seconds", "overlap_nopoll_seconds", "busy", "any_overlap",
              "busy_no_polls", "train_seconds", "predict_seconds", "excluded"]


def test_the_readings_are_design_section_4s():
    rs = hw.readings()
    assert [r["name"] for r in rs] == list(machines.FACTOR_READINGS)
    assert rs[0]["factor"] == ht.FACTOR == 0.303
    assert sorted(r["factor"] for r in rs) == [0.206, 0.269, 0.279, 0.292, 0.303, 0.318]


def _r(status="valid", kind=None, train=10.0, pred=30.0, pto=60.0):
    return {"a": 1, "status": status, "failure_kind": kind, "train_seconds": train, "predict_seconds": pred,
            "predict_timeout_s": pto}


def test_each_attempts_what_if_outcome():
    tl = 90.9
    assert hw.outcome(_r("failed", "reply_error", train=None, pred=None), 3.0, tl) == "reply_error"  # no container
    assert hw.outcome(_r(train=50.0), 2.0, tl) == "train_timeout"  # 100 > 90.9
    assert hw.outcome(_r(pred=50.0), 1.3, tl) == "predict_timeout"  # 65 > 60
    assert hw.outcome(_r(pred=40.0), 1.3, tl) == "valid"  # 52 <= 60
    assert hw.outcome(_r("failed", "predict_timeout", train=80.0, pred=60.0), 1.2, tl) == "train_timeout"  # 96
    assert hw.outcome(_r("failed", "predict_timeout", pred=60.0), 1.2, tl) == "predict_timeout"
    assert hw.outcome(_r("failed", "train_error", train=5.0, pred=None), 1.5, tl) == "train_error"
    assert hw.outcome(_r("failed", "train_timeout", train=90.9, pred=None), 1.0, tl) == "train_timeout"
    assert hw.whatif_counts({}, {}, 0.99) is None  # looser limits: censored


def _iso(x: float) -> str:
    return datetime.fromtimestamp(x, timezone.utc).isoformat()


def _rec(loop: str, a: int, t0: float, pred: float | None, status="valid", kind=None, train=10.0) -> dict:
    phase = (train or 0.0) + (pred or 0.0)
    return {"loop_id": loop, "a": a, "status": status, "failure_kind": kind, "created_utc": _iso(t0),
            "committed_utc": _iso(t0 + 5.0 + phase), "api_seconds": 5.0, "slot_wait_seconds": 0.0,
            "train_seconds": train, "predict_seconds": pred, "predict_timeout_s": 60.0, "cpu_seconds": phase,
            "cost_usd_list": 0.001}


def _run(tmp_path: Path, run: str = "trial-luna12") -> tuple[Path, Path]:
    """12 cells; per loop attempts a = 1..9 valid with predict 6a s of a 60 s limit, and a = 10 a reply failure."""
    raw, t = tmp_path / "raw", 1_800_000_000.0
    for loop in CELLS:
        d = raw / "loops" / run / "loops" / loop
        d.mkdir(parents=True)
        recs = [{"a": 0, "loop_id": loop}] + [_rec(loop, a, t + 100 * a, 6.0 * a) for a in range(1, 10)]
        recs.append(_rec(loop, 10, t + 1000, None, "failed", "reply_error", train=None))
        (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        parts = loop.split("-")
        (d / "spec.json").write_text(json.dumps({"instance_id": f"{parts[1]}-{parts[2]}", "draw": 0,
                                                 "n_val": int(parts[4][1:]), "machine": "h285",
                                                 "machine_time_factor": 0.303, "limits": {"train_seconds": 90.9}}),
                                     encoding="utf-8")
        (d / "loop.json").write_text(json.dumps({"loop_id": loop, "exit_reason": "done", "done": True,
                                                 "attempts": 10}), encoding="utf-8")
    contention = tmp_path / "attempts.csv"
    with contention.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for j, loop in enumerate(CELLS):
            for a in range(1, 11):
                bad = a == 1 and j % 3 == 0
                w.writerow({k: "" for k in CSV_FIELDS} | {
                    "loop_id": loop, "n_val": 200, "a": a, "status": "failed" if bad else "valid",
                    "outcome": "predict_timeout" if bad else "valid", "busy": 0, "any_overlap": 0,
                    "train_seconds": 100.0, "predict_seconds": "" if bad else 30.0, "predict_timeout_s": 60.0})
    return raw, contention


def test_the_what_if_reads_each_reading_with_the_rules_statistic(tmp_path):
    raw, _ = _run(tmp_path)
    s = hw.analyse("trial-luna12", raw, seeds=20)
    rows = {r["factor"]: r["loads"]["as run"] for r in s["readings"]}
    # as run, m = 0.303 / F; a valid attempt times out in predict when 6a x m > 60. Per loop: 0.292 (m 1.038) and
    # 0.279 (m 1.086) none, as the largest predict is 54 s; 0.269 (m 1.126): a = 9; 0.206 (m 1.471): a = 7, 8, 9
    assert rows[0.303]["m"] == 1.0 and rows[0.303]["read"]["events"] == 0
    assert rows[0.292]["read"]["events"] == 0 and rows[0.279]["read"]["events"] == 0
    assert rows[0.269]["read"]["events"] == 12 and rows[0.269]["read"]["rate"] == pytest.approx(0.1)
    assert rows[0.206]["read"]["events"] == 36 and rows[0.206]["read"]["against_threshold"] == "entirely above 0.077945"
    assert rows[0.303]["read"]["against_threshold"] == "entirely below 0.077945" and rows[0.318]["read"] is None  # censored
    assert s["as_run_equals_recorded"] and s["recorded"]["events"] == 0 and s["recorded"]["failed"] == 12
    # the loads: k = s(6) / s(c), c from the slots busy
    for label, ld in s["loads"].items():
        if label != "as run":
            assert ld["k"] == pytest.approx(ht.slowdown(6) / ht.slowdown(ld["c"]))
    sp = s["seed_spread"]
    assert sp["seeds"] == 20 and sp["hi_max"] == 0.0 and sp["share_hi_at_or_above"] == 0.0
    assert sp["rule_seed_verdict"] == "fires (below)" and sp["seeds_with_another_verdict"] == 0


def test_the_what_if_refuses_a_run_that_has_not_ended(tmp_path):
    raw, _ = _run(tmp_path)
    lj = raw / "loops" / "trial-luna12" / "loops" / CELLS[3] / "loop.json"
    lj.write_text(json.dumps({"done": False, "exit_reason": "api errors"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="have not ended"):
        hw.analyse("trial-luna12", raw, seeds=2)


def test_main_writes_and_never_overwrites(tmp_path):
    raw, _ = _run(tmp_path)
    args = ["--run-id", "w1", "--run", "trial-luna12", "--raw-root", str(raw), "--out-root", str(tmp_path / "out"),
            "--seeds", "5"]
    assert hw.main(args) == 0
    md = (tmp_path / "out" / "w1" / "summary.md").read_text(encoding="utf-8")
    meta = json.loads((tmp_path / "out" / "w1" / "meta.json").read_text(encoding="utf-8"))
    assert "## 1." in md and "## 3." in md and "not computable (looser limits)" in md and meta["post_hoc"] and meta["exploratory"]
    with pytest.raises(SystemExit, match="never overwrites"):
        hw.main(args)


def test_the_independent_re_derivation_agrees_with_the_script(tmp_path, capsys, monkeypatch):
    raw, contention = _run(tmp_path)
    # 0 to 3 predict time-outs per loop (j % 4) and 0 to 4 fewer attempts (j % 5, the last valid ones): unequal
    # loops, so the interval moves with the seed
    for j, loop in enumerate(CELLS):
        p = raw / "loops" / "trial-luna12" / "loops" / loop / "proposals.jsonl"
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
        for r in recs[1:1 + j % 4]:
            r.update(status="failed", failure_kind="predict_timeout", predict_seconds=60.0)
        recs = [r for r in recs if not 10 - j % 5 <= r["a"] <= 9]
        p.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    s = ht.analyse({"luna": "trial-luna12"}, raw, contention, rule_run="trial-luna12")["rule"]
    monkeypatch.chdir(ht.REPO_ROOT)
    out = tmp_path / "verify"
    assert hv.main(["--raw-root", str(raw), "--run", "trial-luna12", "--contention", str(contention), "--seed",
                    str(ht.RULE_SEED), "--out-dir", str(out)]) == 0
    v = json.loads(capsys.readouterr().out)
    assert v["checks"]["final"] and v["rule"]["predict_timeouts"] == s["events"] == 18
    assert v["rule"]["attempts"] == s["attempts"] == 99 and v["threshold"]["value"] == ht.RULE_THRESHOLD
    assert v["rule"]["bootstrap"]["lo"] == pytest.approx(s["lo"]) and v["rule"]["bootstrap"]["hi"] == pytest.approx(s["hi"])
    assert {"0.303 stands": "stands", "fires: above": "fires (above)", "fires: below": "fires (below)"}[
        v["rule"]["verdict"]] == s["verdict"] == "fires (above)"  # 0.15, interval above 0.078
    assert v["rule"]["wilson95"] == pytest.approx(list(s["wilson"]))
    assert v["row19"]["d_failure"]["mean"] == pytest.approx(s["row19"]["failed"]["mean"])
    assert v["row19"]["d_predict_timeout"]["mean"] == pytest.approx(s["row19"]["predict_timeout"]["mean"])
    assert json.loads((out / "verify.json").read_text(encoding="utf-8")) == v
    assert json.loads((out / "meta.json").read_text(encoding="utf-8"))["seed"] == ht.RULE_SEED
    with pytest.raises(SystemExit, match="never overwritten"):
        hv.main(["--raw-root", str(raw), "--run", "trial-luna12", "--contention", str(contention), "--out-dir",
                 str(out)])


def test_the_two_bootstraps_draw_alike_at_every_seed():
    # heterogeneous loops (attempts 10-55, time-outs 0-4): intervals that move with the seed; the two
    # implementations agree draw for draw at each seed, so the end-to-end agreement above is not the lattice's
    per_n = {n: [(e, m) for e, m in ((0, 10), (3, 25), (1, 40), (4, 55))[::s]] for n, s in ((200, 1), (2000, -1),
                                                                                            (20000, 1))}
    ours = [{"loop": f"{n}-{i}", "n_val": n, "predict_timeout": e, "attempts": m}
            for n, xs in per_n.items() for i, (e, m) in enumerate(xs)]
    theirs = [{"n_val": p["n_val"], "predict_timeouts": p["predict_timeout"], "attempts": p["attempts"]} for p in ours]
    seen = set()
    for seed in range(1, 21):
        a = ht.cluster_rate(ours, "predict_timeout", seed=seed)
        b = hv.stratified_ratio_bootstrap(theirs, "predict_timeouts", "attempts", ht.RULE_REPS, seed)
        assert (b["lo"], b["hi"]) == (pytest.approx(a["lo"]), pytest.approx(a["hi"]))
        seen.add((round(a["lo"], 9), round(a["hi"], 9)))
    assert len(seen) > 1
