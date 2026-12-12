"""analysis/h285_load_trial.py, the 285H load trial's rule (issue #67; #89, approved 2026-10-16), on synthetic
records: its constants; the gates (cells, sessions, deadline, the load over live time, Flex), each withholding the rate
when it fails; every outcome of the table, through ``outcome()`` and through ``analyse()``; R and its interval against
a separate reference, with censored time-outs; the figures beside it; the refusals before the end (here, in
analysis/h285_trials.py and in analysis/h285_rule_verify.py); the progress and pre-flight commands; the outputs."""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from analysis import h285_load_trial as lt
from analysis import h285_rule_verify as hv
from analysis import h285_trials as ht
from analysis import h285_whatif as wi
from harness import runner

CELLS = [f"pilot-pool-{i:03d}-d{d}-n{n}-F1-D1-K100-luna-flex" for n in (200, 2000, 20000) for i in (0, 3, 7, 29)
         for d in (0, 1)]
CSV_FIELDS = ["loop_id", "n_val", "a", "k", "tercile", "status", "outcome", "failure_stage", "stage_reached",
              "predict_timeout_s", "tries", "phase_start_utc", "phase_end_utc", "phase_seconds", "overlap_seconds",
              "overlap_share", "overlap_uncapped_seconds", "overlap_nopoll_seconds", "busy", "any_overlap",
              "busy_no_polls", "train_seconds", "predict_seconds", "excluded"]
T0 = datetime(2026, 10, 17, tzinfo=timezone.utc).timestamp()  # before the deadline


def test_the_constants_are_the_pre_stated_ones():
    assert lt.LOAD_RUN == "h285-trial-luna24-20261016" and len(lt.LOAD_CELLS) == 24
    assert lt.THRESHOLD == 270 / 3464 and lt.REPS == 10_000 and lt.MIN_SLOTS_BUSY == 5.5 and lt.FACTOR == 0.303
    assert lt.MAX_SESSIONS == 2 and lt.DEADLINE_UTC == "2026-10-18T12:00:00+00:00" and lt.FLEX_MAX_SHARE == 0.05
    assert lt.PROPOSED == {"above": 0.318, "below": 0.292} and lt.MACHINE == "h285"
    assert lt.RESUMABLE_EXITS == ("api errors", "network unavailable", "docker unavailable", "error")  # #89's list
    assert len({lt.LOAD_SEED, lt.SHARE_SEED, lt.CONTAINER_SEED, ht.RULE_SEED, ht.ROW19_SEED}) == 5
    assert lt.round3(0.3125) == 0.312 and lt.round3(0.3135) == 0.314 and lt.round3(0.36360) == 0.364
    assert lt.slots_text(5.4996) == "5.499" and lt.slots_text(5.5) == "5.500" and lt.slots_text(None) == "—"


def _r(ratio, lo, hi):
    return {"ratio": ratio, "lo": lo, "hi": hi}


def test_every_outcome_of_the_table():
    for v in ("stands", "fires (above)", "fires (below)"):
        o = lt.outcome(v, 5.49, _r(1.2, 1.1, 1.3))
        assert o["factor"] is None and o["action"] == "stop and ask" and "nothing is chosen in advance" in o["why"]
    assert "5.499 < 5.5" in lt.outcome("stands", 5.4996, None)["why"]
    assert lt.outcome("stands", 5.5, None) == {"factor": 0.303, "action": "the grid uses 0.303",
                                                "why": "the interval contains 0.077945"}
    up = lt.outcome("fires (above)", 5.8, _r(1.2, 1.1, 1.3))
    assert up["factor"] == 0.364 and up["action"] == "the grid uses 0.364" and "follow-up PR" in up["why"]
    for r in (_r(1.2, 0.99, 1.3), None, {"ratio": None, "lo": None, "hi": None, "reason": "x"}):  # inconclusive
        o = lt.outcome("fires (above)", 5.8, r)
        assert o["action"] == "stop and ask" and o["why"].endswith("Claude proposes 0.318 (stated in advance, #89)")
    # the approved mapping: any R not entirely on the rate's side gives the proposal; the case is reported beside it
    o = lt.outcome("fires (above)", 5.8, _r(0.9, 0.8, 0.95))
    assert o["r_case"] == "lies on the other side of 1" and o["why"].endswith("Claude proposes 0.318 (stated in "
                                                                             "advance, #89)")
    assert lt.outcome("fires (above)", 5.8, _r(1.2, 0.99, 1.3))["r_case"] == "spans 1"
    assert lt.outcome("fires (above)", 5.8, None)["r_case"] == "not computable"
    o = lt.outcome("fires (below)", 5.8, _r(1.2, 1.1, 1.3))
    assert o["r_case"] == "lies on the other side of 1" and o["why"].endswith("Claude proposes 0.292 (stated in "
                                                                             "advance, #89)")
    down = lt.outcome("fires (below)", 5.8, _r(0.9, 0.85, 0.95))
    assert down["factor"] == 0.273 and down["action"] == "the grid uses 0.273"  # 0.2727 -> 0.273
    for r in (_r(0.9, 0.85, 1.01), None):
        o = lt.outcome("fires (below)", 5.8, r)
        assert o["action"] == "stop and ask" and o["why"].endswith("Claude proposes 0.292 (stated in advance, #89)")


def _iso(x: float) -> str:
    return datetime.fromtimestamp(x, timezone.utc).isoformat()


def _rec(loop, a, t0, pred, status="valid", kind=None, train=50.0, stage=None):
    phase = (train or 0.0) + (pred or 0.0)
    return {"loop_id": loop, "a": a, "status": status, "failure_kind": kind, "failure_stage": stage,
            "created_utc": _iso(t0), "committed_utc": _iso(t0 + 5.0 + phase), "api_seconds": 5.0,
            "slot_wait_seconds": 0.0, "train_seconds": train, "predict_seconds": pred, "predict_timeout_s": 60.0,
            "cpu_seconds": phase if train is not None else None, "cost_usd_list": 0.001}


def _run(tmp_path: Path, run: str = "trial-load", timeouts=lambda j: 3, done: dict | None = None,
         dupe: bool = False, cells: list[str] = CELLS, valid_pred=lambda a: 36.0, start=lambda j, a: T0 + 100 * a,
         sessions: list | None = None, spec_extra: dict | None = None, reply=None,
         spec_one: dict | None = None) -> tuple[Path, Path, Path]:
    """24 loops (by default side by side, so far more than 6 containers overlap): 10 attempts each, the first
    ``timeouts(j)`` predict time-outs, the rest valid with predict ``valid_pred(a)`` s of 60; ``reply(j, a)`` may make
    an attempt a reply failure (a kind, or a (kind, stage) pair for another stage). The N100 side: 10 quiet attempts
    per cell, valid with predict 30 s of 60 (share 0.5), one a syntax error at the reply stage. One session spans the
    run unless ``sessions`` is given."""
    raw, committed = tmp_path / "raw", tmp_path / "committed"
    all_recs = []
    for j, loop in enumerate(cells):
        d = raw / "loops" / run / "loops" / loop
        d.mkdir(parents=True)
        recs = [{"a": 0, "loop_id": loop}]
        for a in range(1, 11):
            k = reply(j, a) if reply else None
            if k:
                kind, stage = k if isinstance(k, tuple) else (k, "reply")
                recs.append(_rec(loop, a, start(j, a), None, "failed", kind, train=None, stage=stage))
            elif a <= timeouts(j):
                recs.append(_rec(loop, a, start(j, a), 60.0, "failed", "predict_timeout", stage="predict"))
            else:
                recs.append(_rec(loop, a, start(j, a), valid_pred(a)))
        if dupe and j == 0:
            recs.append(dict(recs[-1]))
        all_recs += recs[1:]
        (d / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
        p = loop.split("-")
        (d / "spec.json").write_text(json.dumps({"instance_id": f"{p[1]}-{p[2]}", "draw": int(p[3][1:]),
                                                 "n_val": int(p[4][1:]), "machine": "h285",
                                                 "machine_time_factor": 0.303, "limits": {"train_seconds": 90.9},
                                                 **(spec_extra or {}), **((spec_one or {}) if j == 5 else {})}),
                                     encoding="utf-8")
        ok = (done or {}).get(loop, True)
        (d / "loop.json").write_text(json.dumps({"loop_id": loop, "done": ok,
                                                 "exit_reason": "done" if ok else "api errors"}), encoding="utf-8")
    first = min(datetime.fromisoformat(r["created_utc"]).timestamp() for r in all_recs)
    last = max(datetime.fromisoformat(r["committed_utc"]).timestamp() for r in all_recs)
    sess = sessions if sessions is not None else [("start", first - 10, cells, 6), ("exit", last + 10)]
    lines = []
    for x in sess:  # ("start", t, loops, slots[, spend_usd_before]) or ("exit", t[, exit_reason[, spend_usd_before]])
        if x[0] == "start":
            lines.append({"utc": _iso(x[1]), "run_id": run, "type": "start", "loops": list(x[2]),
                          "slots_eligible": list(range(x[3])), "spend_usd_before": x[4] if len(x) > 4 else None})
        else:
            lines.append({"utc": _iso(x[1]), "run_id": run, "type": "exit", "exit_reason": x[2] if len(x) > 2 else
                          "done", "spend_usd_before": x[3] if len(x) > 3 else None})
    (committed / run).mkdir(parents=True)
    (committed / run / "sessions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    contention = tmp_path / "attempts.csv"
    with contention.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        for loop in cells:
            for a in range(1, 11):
                bad = a == 1
                w.writerow({k: "" for k in CSV_FIELDS} | {
                    "loop_id": loop, "n_val": 200, "a": a, "status": "failed" if bad else "valid",
                    "outcome": "syntax_error" if bad else "valid", "failure_stage": "reply" if bad else "",
                    "busy": 0, "any_overlap": 0, "train_seconds": "" if bad else 100.0,
                    "predict_seconds": "" if bad else 30.0, "predict_timeout_s": 60.0})
    return raw, contention, committed


def _analyse(paths, run="trial-load"):
    raw, contention, committed = paths
    return lt.analyse(run, raw, contention, committed_root=committed)


def test_every_gate_passed_and_the_rule_names_the_factor(tmp_path):
    s = _analyse(_run(tmp_path))
    r = s["rule"]
    assert not r["withheld"] and all(g["ok"] for g in r["gates"]) and r["cells_ok"]
    assert (r["events"], r["attempts"], r["rate"]) == (72, 240, pytest.approx(0.3)) and r["seed"] == lt.LOAD_SEED
    assert r["lo"] == r["hi"] == pytest.approx(0.3) and r["verdict"] == "fires (above)"
    assert r["load"]["slots_busy_full"] > lt.MIN_SLOTS_BUSY and r["load"]["not_live_hours"] == pytest.approx(0)
    assert r["load"]["attempt_load"] > 6 and r["load"]["share_after_window"] == 0  # every loop ends together
    sr = r["share_ratio"]  # 0.6 over 0.5 in every cell; the 72 time-outs counted, censored at 1
    assert sr["ratio"] == pytest.approx(1.2) and sr["lo"] == pytest.approx(1.2) and sr["trial_censored"] == 72
    assert sr["per_n"] == {"200": pytest.approx(1.2), "2000": pytest.approx(1.2), "20000": pytest.approx(1.2)}
    assert r["outcome"]["factor"] == 0.364
    b = s["beside"]
    assert b["failed"]["events"] == 72 and b["per_n"]["2000"]["rate"] == pytest.approx(0.3)
    assert b["row19"]["predict_timeout"]["mean"] == pytest.approx(0.3) and len(b["row19"]["cells"]) == 24
    ct, cq = b["container_rate"]["trial"], b["container_rate"]["n100"]
    assert (ct["events"], ct["attempts"], ct["seed"]) == (72, 240, lt.CONTAINER_SEED)
    assert (cq["events"], cq["attempts"]) == (0, 216)  # the N100's reply failures reached no container
    assert b["train"]["trial_rate"] == 0 and b["train"]["train_share_ratio"] == pytest.approx((50 / 90.9) / (100 / 300))
    fl = s["always"]["flex_n100"]
    assert fl["by_kind"] == {"syntax_error": {"count": 24, "share": pytest.approx(0.1)}} and fl["rate_limited"] == 0
    assert s["twelve_loop"] is None  # no 12-loop records under the synthetic root


def test_the_interval_containing_the_threshold_keeps_0303_whatever_r_says(tmp_path):
    # 2 time-outs in half the loops (j odd), none in the others: 24/240 = 0.1, and the loop bootstrap within n spans
    # 0.0779; R stays 1.2 (above 1)
    s = _analyse(_run(tmp_path, timeouts=lambda j: 2 if j % 2 else 0))
    r = s["rule"]
    assert r["rate"] == pytest.approx(0.1) and r["lo"] < lt.THRESHOLD < r["hi"] and r["verdict"] == "stands"
    assert r["share_ratio"]["lo"] > 1 and r["outcome"] == {"factor": 0.303, "action": "the grid uses 0.303",
                                                           "why": "the interval contains 0.077945"}


def _withheld(s, gate):
    r = s["rule"]
    assert r["withheld"] and not next(g for g in r["gates"] if g["gate"] == gate)["ok"]
    assert r["outcome"]["action"] == "stop and ask" and s["beside"] is None
    for k in ("rate", "lo", "hi", "events", "wilson", "share_ratio"):
        assert k not in r
    return r


def test_a_failed_load_check_withholds_the_rate(tmp_path):
    # the loops one after another: about one container at a time
    paths = _run(tmp_path, start=lambda j, a: T0 + 2000 * j + 100 * a)
    s = _analyse(paths)
    r = _withheld(s, "load")
    assert r["load"]["slots_busy_full"] < 2 and "nothing is chosen in advance" in r["outcome"]["why"]
    raw, contention, committed = paths
    out = tmp_path / "out"
    assert lt.main(["--run-id", "w", "--load-run", "trial-load", "--raw-root", str(raw), "--contention",
                    str(contention), "--committed-root", str(committed), "--out-root", str(out)]) == 0
    md = (out / "w" / "summary.md").read_text(encoding="utf-8")
    js = json.loads((out / "w" / "summary.json").read_text(encoding="utf-8"))
    assert "**load: FAILED**" in md and "withheld" in md and "Predict time-outs:" not in md and "## 2." not in md
    assert "idle tail before the crash is left out of live time" in md  # the load figures' limits, gates failed too
    assert js["beside"] is None and not {"rate", "lo", "hi", "events", "share_ratio"} & set(js["rule"])


def test_paused_time_is_left_out_of_the_load_window(tmp_path):
    # two sessions: attempts 1-5 in the first, a 10,000 s gap with no session, attempts 6-10 in the second
    def start(j, a):
        return T0 + 100 * a + (10_000 if a > 5 else 0)

    first, last = T0 + 100 - 10, T0 + 1000 + 10_000 + 200
    sess = [("start", first, CELLS, 6), ("exit", T0 + 700, "api errors"), ("start", T0 + 10_500, CELLS, 6),
            ("exit", last)]
    s = _analyse(_run(tmp_path, start=start, sessions=sess))
    ld = s["rule"]["load"]
    assert ld["not_live_hours"] == pytest.approx((T0 + 10_500 - (T0 + 700)) / 3600)
    assert ld["slots_busy_full"] > lt.MIN_SLOTS_BUSY and not s["rule"]["withheld"]  # with the gap live: about 2
    # a crash (no exit line): the first session ends at its last commit before the restart
    sess = [("start", first, CELLS, 6), ("start", T0 + 10_500, CELLS, 6), ("exit", last)]
    ld = _analyse(_run(tmp_path / "crash", start=start, sessions=sess))["rule"]["load"]
    assert ld["slots_busy_full"] > lt.MIN_SLOTS_BUSY and ld["not_live_hours"] > 2.5
    # a crash, then a restart refused (Docker not up: an exit line with no start of its own), then the resume: the
    # refused exit closes nothing, so the gap stays out
    sess = [("start", first, CELLS, 6, 0.0), ("exit", T0 + 10_400, "refused", None),
            ("start", T0 + 10_500, CELLS, 6, 1.5), ("exit", last, "done", 1.5)]
    s = _analyse(_run(tmp_path / "refused", start=start, sessions=sess))
    assert s["rule"]["load"]["not_live_hours"] > 2.5 and s["rule"]["load"]["slots_busy_full"] > lt.MIN_SLOTS_BUSY
    assert not s["rule"]["withheld"] and s["rule"]["sessions"]["exits"] == ["crash", "done"]


@pytest.mark.parametrize("sessions", [
    [("start", 0, CELLS, 6), ("exit", 1, "api errors"), ("start", 2, CELLS, 6), ("exit", 3, "api errors"),
     ("start", 4, CELLS, 6), ("exit", 9e4)],  # a second stop
    [("start", 0, CELLS, 6), ("exit", 1, "api errors"), ("start", 2, CELLS[:1], 6), ("exit", 9e4)],  # with --only
    [("start", 0, CELLS, 5), ("exit", 9e4)],  # 5 slots eligible
    [("start", 0, CELLS, 6), ("exit", 1, "stopped by request"), ("start", 2, CELLS, 6), ("exit", 9e4)],  # not soft
    [("start", 0, CELLS, 6), ("exit", 1, "checks pending"), ("start", 2, CELLS, 6), ("exit", 9e4)],  # not on the list
    [("start", 0, CELLS, 6), ("exit", 1, "budget"), ("start", 2, CELLS, 6), ("exit", 9e4)],
])
def test_the_session_gate(tmp_path, sessions):
    sess = [(x[0], T0 + x[1] - 10, *x[2:]) for x in sessions]
    _withheld(_analyse(_run(tmp_path, sessions=sess)), "sessions")


# every session exit reason the runner writes (harness/runner.py: EXIT_PRIORITY, and the others it returns)
RUNNER_EXITS = (*runner.EXIT_PRIORITY, "checks pending", "done", "paused", "paused: infrastructure", "error", "refused")


@pytest.mark.parametrize("reason", RUNNER_EXITS)
def test_a_resume_follows_only_the_listed_exits(tmp_path, reason):
    assert set(lt.RESUMABLE_EXITS) <= set(RUNNER_EXITS)
    sess = [("start", T0 - 10, CELLS, 6, 0.0), ("exit", T0 - 9, reason, 0.0), ("start", T0 - 8, CELLS, 6, 1.0),
            ("exit", T0 + 9e4, "done", 1.0)]
    r = _analyse(_run(tmp_path, sessions=sess))["rule"]
    ok = next(g for g in r["gates"] if g["gate"] == "sessions")["ok"]
    assert ok == (reason in lt.RESUMABLE_EXITS)
    assert r["sessions"]["resumed_after"] == ([] if ok else [{"session": 1, "after": reason}])


def test_a_loop_resumed_alone_fails_the_session_gate_and_a_soft_stop_with_all_loops_passes(tmp_path):
    # loop 0's last attempt comes after a gap; the others end before it
    def start(j, a):
        return T0 + 100 * a + (10_000 if (j == 0 and a == 10) else 0)

    first, last = T0 + 90, T0 + 11_200
    for name, sess in (("paused", [("start", first, CELLS, 6), ("exit", T0 + 2000, "paused"),
                                   ("start", T0 + 10_900, CELLS, 6), ("exit", last)]),
                       ("crash", [("start", first, CELLS, 6), ("start", T0 + 10_900, CELLS, 6), ("exit", last)])):
        s = _analyse(_run(tmp_path / name, start=start, sessions=sess))
        r = _withheld(s, "sessions")
        assert r["sessions"]["resumed_alone"] == [{"session": 1, "loop": CELLS[0]}]
        if name == "paused":
            assert r["sessions"]["resumed_after"] == [{"session": 1, "after": "paused"}]
    # a soft stop ("api errors") resumed at once with every loop still running: the gate passes
    def start2(j, a):
        return T0 + 100 * a + (3000 if a > 5 else 0)

    sess = [("start", first, CELLS, 6), ("exit", T0 + 800, "api errors"), ("start", T0 + 3000, CELLS, 6),
            ("exit", T0 + 4300)]
    s = _analyse(_run(tmp_path / "soft", start=start2, sessions=sess))
    assert next(g for g in s["rule"]["gates"] if g["gate"] == "sessions")["ok"] and not s["rule"]["withheld"]


def test_the_deadline_and_the_cells_gates(tmp_path):
    late = datetime(2026, 10, 18, 13, tzinfo=timezone.utc).timestamp()
    _withheld(_analyse(_run(tmp_path / "late", start=lambda j, a: late + 100 * a)), "deadline")
    _withheld(_analyse(_run(tmp_path / "factor", spec_extra={"machine_time_factor": 0.318})), "cells")
    _withheld(_analyse(_run(tmp_path / "one-factor", spec_one={"machine_time_factor": 0.318})), "cells")
    _withheld(_analyse(_run(tmp_path / "one-machine", spec_one={"machine": "n100"})), "cells")
    _withheld(_analyse(_run(tmp_path / "dupe", dupe=True)), "cells")
    other = [c.replace("pool-029-d1-n2000", "pool-030-d1-n2000") for c in CELLS]
    _withheld(_analyse(_run(tmp_path / "other", cells=other)), "cells")


def test_the_flex_gate(tmp_path):
    # 2 of 10 attempts per loop end as reply failures of kind rate_limited: 20% > 5%
    s = _analyse(_run(tmp_path, reply=lambda j, a: "rate_limited" if a in (9, 10) else None))
    r = _withheld(s, "flex")
    fl = s["always"]["flex"]
    assert fl["rate_limited"] == 48 and fl["rate_limited_share"] == pytest.approx(0.2)
    ck = s["always"]["ledger"]["committed_by_kind"]  # read from the rows, not a constant
    assert ck["rate_limited"] == {"count": 48, "share": pytest.approx(0.2)} and ck["server"]["count"] == 0
    assert r["verdict"] == "not read: flex gate failed"
    md = lt.render(s, "f", "test")  # the summary does not call a non-zero count zero
    assert "rate_limited 48 (20.00%)" in md and "NOT zero, though zero is expected by construction" in md
    assert "zero, as expected by construction" not in md
    # at 5% exactly it passes (at most 5%): 12 of 240
    s = _analyse(_run(tmp_path / "edge", reply=lambda j, a: "rate_limited" if a == 10 and j % 2 else None))
    assert s["always"]["flex"]["rate_limited_share"] == pytest.approx(0.05) and not s["rule"]["withheld"]
    assert "NOT zero" in lt.render(s, "f", "test")
    # the same kind at another stage is not a reply failure: neither the Flex gate nor committed_by_kind counts it
    s = _analyse(_run(tmp_path / "stage", reply=lambda j, a: ("rate_limited", "predict") if a == 10 else None))
    assert s["always"]["flex"]["rate_limited"] == 0 and s["always"]["flex"]["by_kind"] == {}
    assert all(v["count"] == 0 for v in s["always"]["ledger"]["committed_by_kind"].values())
    md = lt.render(_analyse(_run(tmp_path / "none")), "f", "test")
    assert "zero, as expected by construction" in md and "NOT zero" not in md


def test_r_against_a_separate_reference(tmp_path):
    # heterogeneous cells: valid predict shares vary by attempt, and loops have 0-2 time-outs censored at their limit
    raw, contention, _ = _run(tmp_path, timeouts=lambda j: j % 3, valid_pred=lambda a: 5.0 * a + 1.0)
    # the N100 side varied too: per-cell shares (10 + 2j)/60, and 2 predict time-outs (one with no seconds) in the
    # cells where the trial has 2, so the pairing, the N100 resampling and its censoring all matter
    rows = list(csv.DictReader(contention.open(encoding="utf-8")))
    for r in rows:
        j, a = CELLS.index(r["loop_id"]), int(r["a"])
        if r["status"] == "valid":
            if j % 3 == 2 and a in (2, 3):
                r.update(status="failed", outcome="predict_timeout", failure_stage="predict",
                         predict_seconds="60.0" if a == 2 else "")
            else:
                r["predict_seconds"] = str(10.0 + 2 * j)
    with contention.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    loops, specs, _ = ht.read_run(raw, "trial-load", {})
    n100 = ht.n100_quiet(contention)[0]
    got = lt.share_ratio(loops, specs, n100, reps=400, seed=11)
    # the reference: plain lists, the documented draws (per n in increasing order, one (reps, cells) block)
    cells: dict[int, list] = {}
    for f in sorted(loops):
        t = []
        for r in loops[f]:
            if r.get("a", 0) >= 1:
                if r["status"] == "valid":
                    t.append(r["predict_seconds"] / r["predict_timeout_s"])
                elif r["failure_kind"] == "predict_timeout":
                    t.append(max(1.0, r["predict_seconds"] / r["predict_timeout_s"]))
        q = []
        for r in n100:
            if r["loop_id"] != f:
                continue
            if r["status"] == "valid":
                q.append(r["predict_seconds"] / r["predict_timeout_s"])
            elif r["outcome"] == "predict_timeout":
                q.append(max(1.0, r["predict_seconds"] / r["predict_timeout_s"]) if r["predict_seconds"] else 1.0)
        cells.setdefault(specs[f]["n_val"], []).append((t, q))
    rng = np.random.default_rng(11)
    idx = {n: rng.integers(0, len(cells[n]), size=(400, len(cells[n]))) for n in sorted(cells)}
    reps = []
    for k in range(400):
        tt, qq = [], []
        for n in sorted(cells):
            for j in idx[n][k]:
                tt += cells[n][j][0]
                qq += cells[n][j][1]
        reps.append(float(np.median(tt) / np.median(qq)))
    all_t = [x for n in cells for c in cells[n] for x in c[0]]
    all_q = [x for n in cells for c in cells[n] for x in c[1]]
    assert got["ratio"] == pytest.approx(float(np.median(all_t) / np.median(all_q)))
    lo, hi = np.quantile(reps, [0.025, 0.975])
    assert (got["lo"], got["hi"]) == (pytest.approx(lo), pytest.approx(hi)) and got["lo"] < got["hi"]
    assert got["trial_censored"] == sum(j % 3 for j in range(24)) and got["n100_censored"] == 16
    assert got["per_n"] == {str(n): pytest.approx(float(np.median([x for c in cells[n] for x in c[0]]) /
                                                         np.median([x for c in cells[n] for x in c[1]])))
                            for n in sorted(cells)}


def test_r_counts_predict_time_outs_censored_at_their_limit(tmp_path):
    # per loop: 3 time-outs (share at least 1), 5 valid at 0.4 and 2 at 0.8; with the time-outs the trial's median
    # share is 0.6 (positions 120 and 121 of 240), without them it would be 0.4; the N100's is 0.5
    raw, contention, _ = _run(tmp_path, valid_pred=lambda a: 24.0 if a <= 8 else 48.0)
    sr = lt.share_ratio(*ht.read_run(raw, "trial-load", {})[:2], ht.n100_quiet(contention)[0])
    assert sr["trial_median"] == pytest.approx(0.6) and sr["ratio"] == pytest.approx(1.2)
    assert (sr["trial_shares"], sr["trial_censored"], sr["n100_shares"], sr["n100_censored"]) == (240, 72, 216, 0)
    # half the trial's shares censored: not computable, so the rule stops and asks, and says why
    paths = _run(tmp_path / "half", timeouts=lambda j: 5)
    sr = lt.share_ratio(*ht.read_run(paths[0], "trial-load", {})[:2], ht.n100_quiet(paths[1])[0])
    assert sr["ratio"] is None and sr["reason"].startswith("120 of 240 trial shares and 0 of 216 N100 shares")
    r = _analyse(paths)["rule"]
    assert r["verdict"] == "fires (above)" and r["outcome"]["action"] == "stop and ask"
    assert "R is not computable (120 of 240 trial shares" in r["outcome"]["why"]


def test_no_script_reports_the_run_before_every_loop_ends(tmp_path):
    raw, contention, committed = _run(tmp_path, run=lt.LOAD_RUN, done={CELLS[7]: False})
    with pytest.raises(SystemExit, match="1 of its 24 loops have not ended"):
        lt.analyse(lt.LOAD_RUN, raw, contention, committed_root=committed)
    out = tmp_path / "out"
    with pytest.raises(SystemExit, match="no interim look"):
        lt.main(["--run-id", "x", "--raw-root", str(raw), "--contention", str(contention), "--committed-root",
                 str(committed), "--out-root", str(out)])
    assert not out.exists()
    assert ht.GUARDED_RUNS == {lt.LOAD_RUN: len(lt.LOAD_CELLS)}
    for spelling in (lt.LOAD_RUN, lt.LOAD_RUN.upper(), lt.LOAD_RUN + "/", "./" + lt.LOAD_RUN,
                     lt.LOAD_RUN + "/loops/.."):
        with pytest.raises(SystemExit, match="have not ended"):
            ht.analyse({"load": spelling}, raw, contention)
    assert hv.GUARDED == {lt.LOAD_RUN: 24}
    with pytest.raises(SystemExit, match="have not ended"):
        hv.main(["--raw-root", str(raw), "--run", lt.LOAD_RUN, "--contention", str(contention)])
    with pytest.raises(SystemExit, match="have not ended"):
        wi.analyse(lt.LOAD_RUN, raw)
    # 23 loops, all done (one never started): every script refuses, the what-if by the load run's count of 24
    raw, contention, committed = _run(tmp_path / "23", run=lt.LOAD_RUN, cells=CELLS[:23])
    for spelling in (lt.LOAD_RUN, lt.LOAD_RUN + "/", "./" + lt.LOAD_RUN, lt.LOAD_RUN + "/loops/..",
                     lt.LOAD_RUN.upper()):
        with pytest.raises(SystemExit, match=r"loops have not ended \(24 expected\)"):
            ht.analyse({"load": spelling}, raw, contention)
        with pytest.raises(SystemExit, match=r"\(24 expected\)"):
            wi.analyse(spelling, raw)
        with pytest.raises(SystemExit, match=r"\(24 expected\)"):
            hv.main(["--raw-root", str(raw), "--run", spelling, "--contention", str(contention)])
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        lt.analyse(lt.LOAD_RUN, raw, contention, committed_root=committed)
    # named as the 12-loop rule's run (--rule-run, tests only): still its count of 24
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        ht.analyse({"luna": lt.LOAD_RUN}, raw, contention, rule_run=lt.LOAD_RUN)
    out = tmp_path / "23" / "out"
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        ht.main(["--run", f"luna={lt.LOAD_RUN}", "--run-id", "t", "--rule-run", lt.LOAD_RUN, "--raw-root", str(raw),
                 "--contention", str(contention), "--out-root", str(out)])
    assert not out.exists()
    with pytest.raises(SystemExit, match="under the default raw root only"):
        ht.main(["--run", "luna=x", "--run-id", "t", "--rule-run", lt.LOAD_RUN])


def _link(link: Path, target: Path) -> None:
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:  # Windows without the symlink privilege: a junction
        try:
            import _winapi
            _winapi.CreateJunction(str(target), str(link))
        except (ImportError, AttributeError, OSError):
            pytest.skip("cannot create a directory link here")


def test_a_load_run_folder_linked_to_another_name_is_still_refused(tmp_path):
    raw, contention, _ = _run(tmp_path, run="elsewhere", done={CELLS[7]: False})
    _link(raw / "loops" / lt.LOAD_RUN, raw / "loops" / "elsewhere")
    assert ht.run_keys(raw, lt.LOAD_RUN) == {lt.LOAD_RUN, "elsewhere"}
    assert ht.guarded_count(raw, lt.LOAD_RUN) == 24 and ht.guarded_count(raw, "elsewhere") is None
    with pytest.raises(SystemExit, match="have not ended"):
        ht.analyse({"load": lt.LOAD_RUN}, raw, contention)
    with pytest.raises(SystemExit, match="have not ended"):
        hv.main(["--raw-root", str(raw), "--run", lt.LOAD_RUN, "--contention", str(contention)])
    # the other direction: a link under another name pointing at the load run's folder (23 loops, all done)
    raw, contention, _ = _run(tmp_path / "alias", run=lt.LOAD_RUN, cells=CELLS[:23])
    _link(raw / "loops" / "aliasrun", raw / "loops" / lt.LOAD_RUN)
    assert ht.guarded_count(raw, "aliasrun") == 24
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        ht.analyse({"load": "aliasrun"}, raw, contention)
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        ht.analyse({"luna": "aliasrun"}, raw, contention, rule_run="aliasrun")
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        hv.main(["--raw-root", str(raw), "--run", "aliasrun", "--contention", str(contention)])
    with pytest.raises(SystemExit, match=r"\(24 expected\)"):
        wi.analyse("aliasrun", raw)


def test_api_failures_by_final_kind_are_read_from_the_pauses_and_the_ledger(tmp_path):
    paths = _run(tmp_path)
    base = paths[0] / "loops" / "trial-load"
    t = T0 + 50
    ledger = [{"type": "call_failed", "loop_id": CELLS[0], "a": 4, "utc": _iso(t + i), "error_kind": "rate_limited"}
              for i in range(6)]
    ledger += [{"type": "call_unknown", "loop_id": CELLS[1], "a": 2, "utc": _iso(t + 9),
                "reason": "transport: request to openai failed: TimeoutError"},
               {"type": "call", "loop_id": CELLS[1], "a": 2, "utc": _iso(t + 700)},
               {"type": "call", "loop_id": CELLS[2], "a": 3, "utc": _iso(t + 800), "problem": "bad_response"}]
    (base / "ledger.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ledger), encoding="utf-8")
    events = [{"utc": _iso(t + 7), "event": "api_pause", "loop_id": CELLS[0], "a": 4, "reason": "api", "wait_s": 600},
              {"utc": _iso(t + 10), "event": "api_pause", "loop_id": CELLS[1], "a": 2, "reason": "api", "wait_s": 600}]
    (base / "events.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events), encoding="utf-8")
    lg = _analyse(paths)["always"]["ledger"]
    assert lg["committed_by_kind"] == {k: {"count": 0, "share": 0.0} for k in lt.FINAL_KINDS} and lg["attempts"] == 240
    assert lg["exhausted"] == {"api": {"rate_limited": {"count": 1, "share": pytest.approx(1 / 240)},
                                       "transport": {"count": 1, "share": pytest.approx(1 / 240)}}}
    assert lg["attempts_paused"] == 2
    assert lg["failed_tries_by_kind"] == {"bad_response": 1, "rate_limited": 6, "transport": 1}
    assert lg["calls"] == 1  # the 200 with a problem is a failed try, not a completed call


def test_the_load_figures_on_a_staggered_fixture():
    # loop A: one container [0, 10); loop B: [5, 15) and [20, 30). The window ends at A's last commit (10): B's
    # first attempt is not yet committed, so its slot-seconds wait; slots busy 10 / 10 = 1.0. Each attempt's own load:
    # A and B1 overlap on [5, 10), so 1.5 each, and B2 is alone (1): mean 4/3. Two of three commits come after 10.
    def row(f, s0, e):
        return {"_folder": f, "a": 1, "status": "valid", "created_utc": _iso(T0 + s0 - 5), "api_seconds": 5.0,
                "slot_wait_seconds": 0.0, "committed_utc": _iso(T0 + e), "train_seconds": 1.0,
                "cpu_seconds": float(e - s0)}

    rows = [row("A", 0, 10), row("B", 5, 15), row("B", 20, 30)]
    ld = lt.load_check(rows, [(T0 - 1, T0 + 31)])
    assert ld["slots_busy_full"] == pytest.approx(1.0) and ld["attempt_load"] == pytest.approx(4 / 3)
    assert ld["share_after_window"] == pytest.approx(2 / 3) and ld["window_hours"] == pytest.approx(10 / 3600)
    # half the window not live: the busy slots double
    ld = lt.load_check(rows, [(T0 - 1, T0 + 5)])
    assert ld["slots_busy_full"] == pytest.approx(2.0) and ld["not_live_hours"] == pytest.approx(5 / 3600)


def test_the_load_run_cannot_be_renamed_under_the_raw_root():
    with pytest.raises(SystemExit, match="under the default raw root only"):
        lt.main(["--run-id", "x", "--load-run", "h285-trial-luna12-20261015"])


def test_the_progress_command_prints_no_rate(tmp_path, capsys):
    d = tmp_path / "raw" / "loops" / "trial-load"
    d.mkdir(parents=True)
    (d / "status.json").write_text(json.dumps({"written_utc": "x", "loops": {CELLS[0]: {
        "state": "waiting_slot", "attempt": 7, "valid": 5, "k": 5, "accepted": 2, "failures": 2, "spend": 0.1}},
        "runner": {"slots_in_use": 5, "slot_utilisation": 0.8, "spent_usd": 23.9, "reserved_usd": 24.88}}),
        encoding="utf-8")
    c = tmp_path / "committed" / "trial-load"
    c.mkdir(parents=True)
    lines = [{"utc": "u1", "type": "start"}, {"utc": "u2", "type": "exit", "exit_reason": "api errors", "loops_done": 3},
             {"utc": "u3", "type": "budget", "room_usd": 1}]
    (c / "sessions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert lt.main(["--progress", "--load-run", "trial-load", "--raw-root", str(tmp_path / "raw"),
                    "--committed-root", str(tmp_path / "committed")]) == 0
    p = json.loads(capsys.readouterr().out)
    assert p["last_start_or_exit"] == {"type": "exit", "utc": "u2", "exit_reason": "api errors"}
    assert p["loops"] == {CELLS[0]: {"state": "waiting_slot", "attempt": 7}} and p["states"] == {"waiting_slot": 1}
    assert (p["spent_usd"], p["slots_in_use"], p["slot_utilisation"]) == (23.9, 5, 0.8)
    assert not {"valid", "failures", "accepted", "k", "spend"} & set(p["loops"][CELLS[0]])


def test_the_preflight_needs_six_slots(monkeypatch, capsys):
    from harness import slots

    monkeypatch.setattr(slots, "N_SLOTS", 6)  # the 285H's (the tests run as the N100, at 3)
    monkeypatch.setattr(slots, "live_refhpo_workers", lambda *a, **k: 1)
    assert lt.main(["--preflight"]) == 1 and json.loads(capsys.readouterr().out)["eligible"] == 5
    monkeypatch.setattr(slots, "live_refhpo_workers", lambda *a, **k: 0)
    assert lt.main(["--preflight"]) == 0 and json.loads(capsys.readouterr().out)["eligible"] == 6


def test_the_preflight_names_the_records_it_counts(tmp_path, monkeypatch):
    from harness import slots

    for name in ("timing-h285-sbx3-b", "loops-trial-x", "memlog-trial"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "launch.json").write_text(json.dumps({"name": name, "pid": 5096, "created": "x"}),
                                                     encoding="utf-8")
    monkeypatch.setattr(slots, "RUNS", tmp_path)
    monkeypatch.setattr(slots, "_launch_alive", lambda pid, created: True)
    monkeypatch.setattr(slots, "live_refhpo_workers", lambda *a, **k: 1)
    pf = lt.preflight()
    assert pf["counted_records"] == ["timing-h285-sbx3-b"] and pf["live_other_workers"] == 1


def test_the_re_derivation_refuses_a_respelled_load_run(tmp_path):
    raw, contention, _ = _run(tmp_path, run=lt.LOAD_RUN, done={CELLS[7]: False})
    for spelling in (lt.LOAD_RUN + "/", "./" + lt.LOAD_RUN, lt.LOAD_RUN.upper() + ".", lt.LOAD_RUN + "/loops/.."):
        with pytest.raises(SystemExit, match="have not ended"):
            hv.main(["--raw-root", str(raw), "--run", spelling, "--contention", str(contention)])


def test_main_writes_and_never_overwrites(tmp_path):
    raw, contention, committed = _run(tmp_path)
    args = ["--run-id", "l1", "--load-run", "trial-load", "--raw-root", str(raw), "--contention", str(contention),
            "--committed-root", str(committed), "--out-root", str(tmp_path / "out")]
    assert lt.main(args) == 0
    out = tmp_path / "out" / "l1"
    md = (out / "summary.md").read_text(encoding="utf-8")
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert "**Outcome: the grid uses 0.364**" in md and "**load: passed**" in md and "**flex: passed**" in md
    assert "| difference: failed | difference: predict time-outs |" in md and md.count("-luna-flex |") == 24
    assert "Reply failures by final error kind" in md and "API pauses" in md
    assert meta["rule"]["seed"] == lt.LOAD_SEED and meta["rule"]["deadline_utc"] == lt.DEADLINE_UTC
    assert len(meta["rule"]["cells"]) == 24 and "analysis/h285_load_trial.py" in meta["scripts"]
    assert any(k.endswith("sessions.jsonl") for k in meta["inputs"])
    with pytest.raises(SystemExit, match="never overwrites"):
        lt.main(args)
