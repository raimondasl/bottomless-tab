"""analysis/m4_failures.py (R28) and analysis/gate_failures.py (R28-GATES): the gates' failure and time-out shares by n
and by (source machine, replay machine), on hand-built gate run folders in gates/replay.py's, gates/occam.py's and
gates/judge.py's formats (no record of a real run is read).

Every field the reading must not use (a unit's first edit, failure detail, seconds, seeds, losses, a decision's score,
acceptance, gain, a judge's probability, an Occam description, the run's settings and sources, loop ids and unit ids)
carries a marker value, and no marker may reach an output. The expected counts are worked out by hand from the
planted failures (docstrings of the fixtures).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from analysis import b1_check
from analysis import g3_screen
from analysis import gate_failures as gf
from analysis import m4_failures as mf
from analysis import timeout_sensitivity as ts
from gates import replay as greplay

MARK = "SENTINEL-OUTCOME"
MARK_INT = 987654
MARK_NUM = 987654.321
LOOPMARK = "LOOPIDMARK"
UNITMARK = "UNITIDMARK"
HOME_MARK = "HOMEUSERMARK"
MARKS = (MARK, str(MARK_INT), f"{MARK_INT:,}", "987654.321", LOOPMARK, UNITMARK, HOME_MARK)
HN, NN, HH = ("h285", "n100", True), ("n100", "n100", False), ("h285", "h285", False)  # (source, machine, rescaled)


def _lines(rows) -> bytes:
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def lid(x: str) -> str:
    return f"main-pool-000-{LOOPMARK}-{x}"


def uid(x: str) -> str:
    return f"{UNITMARK}-{x}"


def unit(x: str, *, status: str = "ok", kind: str | None = None, stage: str | None = None, pair=HN, **extra) -> dict:
    """A finished sandbox unit as gates/replay.py's run_unit (and Occam's reproduce) writes it; every field outside
    the whitelist, and the whitelisted fields the reading does not use, carry markers."""
    src, mach, resc = pair
    if status == "failed" and stage is None:
        stage = {"cv_timeout": "cv", "cv_error": "cv", "predict_timeout": "predict"}.get(kind, "train")
    return {"unit": uid(x), "gate": MARK, "namespace": MARK, "instance_id": MARK, "draw": MARK_INT,
            "executed_sha256": MARK, "op": MARK, "seed": MARK_INT, "seed_index": MARK_INT, "stage": MARK,
            "m": MARK_INT, "slot_wait_seconds": MARK_NUM, "first_edit": MARK, "first_side": MARK,
            "source_machine": src, "source_time_factor": MARK_NUM, "machine": mach, "machine_time_factor": MARK_NUM,
            "rescaled": resc, "limits_used": {"limits": MARK, "id": MARK}, "status": status,
            "failure_stage": stage if status == "failed" else None, "failure_kind": kind, "failure_detail": MARK,
            "seconds": {"fit": MARK_NUM, MARK: MARK_NUM}, "cpu_seconds": MARK_NUM, "launch_retries": MARK_INT,
            "predict_fraction": MARK_NUM, "arrays": MARK, "utc": MARK, "v_ll": MARK_NUM, **extra}


def describe(x: str, B: int) -> dict:
    """An Occam describe unit as gates/occam.py writes it (no machine fields: no sandbox)."""
    return {"unit": uid(x), "kind": "describe", "edit": MARK, "B": B, "status": "ok", "description": MARK,
            "description_bytes": MARK_INT, "cut": MARK, "redactions": MARK_INT, "exploratory": MARK,
            "llm_cost_usd": MARK_NUM, "model_returned": MARK, "utc": MARK}


def reproduce(x: str, B: int, j: int, **kw) -> dict:
    return unit(x, pair=HH, **kw) | {"kind": "reproduce", "edit": MARK, "B": B, "j": j, "summary": MARK,
                                                  "static_flags": MARK, "seeds_equal": MARK, "seed": MARK_INT}


def judged(x: str, parse: str) -> dict:
    return {"unit": uid(x), "kind": "judge", "edit": MARK, "status": "ok", "parse": parse, "probability": MARK_NUM,
            "redactions": MARK_INT, "show_validation_gain": MARK, "llm_cost_usd": MARK_NUM, "model_returned": MARK,
            "utc": MARK}


def make_run(gates_root: Path, run_id: str, gate: str, decisions: list[dict], units: list[dict], *,
             machine: str | None = "n100", sample: bool = True, pending: int = 0) -> tuple[Path, str]:
    """A gate run folder (gates/common.py GateRun, write_decisions). ``decisions``: the decisions' whitelisted fields
    (gate, loop_id, a, n_val, namespace, units or unit, B, why); markers are added to every other field. Returns the
    folder and its results.jsonl's sha256."""
    d = Path(gates_root) / run_id
    (d / "arrays").mkdir(parents=True)
    params = {"gate": gate, "settings": {"x": MARK}, "source_runs": [MARK],
              "source_root": f"C:\\Users\\{HOME_MARK}\\bottomless\\results\\raw\\loops",
              "loop_sample": {"seed": MARK, "loops": [MARK]}, "key_fingerprint": MARK, "draw_cache_hash": MARK}
    if machine is not None:
        params["machine"] = {"profile": machine, "time_factor": MARK_NUM}
    meta = {"experiment": f"gate-{gate}", "gate": gate, "run_id": run_id, "params": params,
            "sessions": [{"token": MARK, "edits": MARK_INT, "units": MARK_INT, "source_machines": {MARK: MARK_INT},
                          "machine_check": {"profile": machine or "h285", "time_factor": MARK_NUM,
                                            "hardware": {"processor": MARK}},
                          "loop_sample_status": {"sampled": MARK_INT, "not_done": [MARK]}, "git_commit": MARK}]}
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "units.jsonl").write_bytes(_lines(units))
    full = [{"edit": MARK, "source_run": MARK, "parent_a": MARK_INT, "instance_id": MARK, "draw": MARK_INT,
             "accepted": True, "would_accept": MARK, "score": MARK_NUM, "accept": True, "gain": MARK_NUM,
             "dV": [MARK_NUM], "dV_mean": MARK_NUM, "pairs_used": MARK_INT, "failed_pairs": MARK_INT,
             "projection_unit": MARK, "exploratory": MARK, "in_subsample": MARK, "why": None, **x} for x in decisions]
    (d / "decisions.jsonl").write_bytes(_lines(full))
    res = [{"gate": x["gate"], "loop_id": x["loop_id"], "a": x["a"], "score": MARK_NUM, "accept": True,
            "extra_fits": MARK_NUM, "extra_llm_calls": MARK_NUM, "extra_usd": MARK_NUM, "extra_cpu_seconds": MARK_NUM}
           for x in decisions]
    (d / "results.jsonl").write_bytes(_lines(res))
    dm = {"gate": gate, "run_id": run_id, "pending": pending, "prereg_sha256": MARK, "settings_sha256": MARK,
          "decided": MARK_INT, "results": MARK_INT, "utc": MARK}
    if sample:
        dm["loop_sample"] = {"sampled": 12, "done": 9, "not_done": [MARK, MARK], "not_started": [MARK]}
    (d / "decisions.meta.json").write_text(json.dumps(dm), encoding="utf-8")
    for name in ("status.json", "events.jsonl", "run.lock"):  # unreadable: the reading must not open them
        (d / name).write_text("{{{ " + MARK, encoding="utf-8")
    (d / "arrays" / "x.npz").write_bytes(MARK.encode())
    return d, hashlib.sha256((d / "results.jsonl").read_bytes()).hexdigest()


def rd(x: str, a: int, n: int, child, parent, gate: str = "fresh_seed", **kw) -> dict:
    return {"gate": gate, "loop_id": lid(x), "a": a, "n_val": n, "namespace": "main",
            "units": {"child": [uid(i) for i in child], "parent": [uid(i) for i in parent]}, **kw}


def fresh_seed(root: Path, run_id: str = "m2-fresh-seed", *, second_pair=NN) -> tuple[Path, str]:
    """Fresh-seed replay at two n and two machine pairs. The starter's units s1-s3 are the parent at n = 200 and at
    n = 2,000 (a unit shared across n). c2 failed with a predict time-out and s3 with a train error (h285 -> n100);
    e1 failed with a train time-out on the second pair (n100 -> n100). x1 is listed by no decision.

    n = 200: units c, s, d (9): (h285, n100) 6 units, 2 failed, 1 time-out; (n100, n100) 3, none failed.
    n = 2,000: units e, s, g (9): (h285, n100) 6 units, 1 failed (s3), 0 time-outs; (n100, n100) 3, 1 failed, 1."""
    units = [unit("c1"), unit("c2", status="failed", kind="predict_timeout"), unit("c3"),
             unit("s1"), unit("s2"), unit("s3", status="failed", kind="train_error"),
             unit("d1", pair=second_pair), unit("d2", pair=second_pair), unit("d3", pair=second_pair),
             unit("e1", status="failed", kind="train_timeout", pair=second_pair), unit("e2", pair=second_pair),
             unit("e3", pair=second_pair), unit("g1"), unit("g2"), unit("g3"),
             unit("x1", status="failed", kind="train_timeout")]
    decisions = [rd("L1", 1, 200, ["c1", "c2", "c3"], ["s1", "s2", "s3"]),
                 rd("L1", 2, 200, ["d1", "d2", "d3"], ["c1", "c2", "c3"]),
                 rd("L2", 1, 2000, ["e1", "e2", "e3"], ["s1", "s2", "s3"]),
                 rd("L2", 2, 2000, ["g1", "g2", "g3"], ["e1", "e2", "e3"])]
    return make_run(root, run_id, "fresh-seed", decisions, units)


def train_cv(root: Path, run_id: str = "m2-train-cv") -> tuple[Path, str]:
    """Training CV: v1 (a child) failed with a CV time-out at n = 200; x1 (a parent of three edits at n = 2,000) failed
    with a CV error; t1 (a child) failed with a CV time-out. Every edit with a failed CV says so in its why.
    n = 200: 1 rejected (child 1, parent 0). n = 2,000: 3 rejected (child 1, parent 3)."""
    units = [unit("v1", status="failed", kind="cv_timeout"), unit("w1"), unit("y1"),
             unit("k1"), unit("x1", status="failed", kind="cv_error"), unit("z1"),
             unit("t1", status="failed", kind="cv_timeout")]
    why = mf.CV_REJECT_WHY
    decisions = [rd("M1", 1, 200, ["v1"], ["w1"], "train_cv", why=why), rd("M1", 2, 200, ["y1"], ["w1"], "train_cv"),
                 rd("M2", 1, 2000, ["k1"], ["x1"], "train_cv", why=why),
                 rd("M2", 2, 2000, ["z1"], ["x1"], "train_cv", why=why),
                 rd("M3", 1, 2000, ["t1"], ["x1"], "train_cv", why=why)]
    return make_run(root, run_id, "train-cv", decisions, units)


def od(x: str, a: int, n: int, B: int, ids) -> dict:
    return {"gate": "fresh_agent_recovery" if B == 0 else f"occam_B{B}", "loop_id": lid(x), "a": a, "n_val": n,
            "namespace": "main", "B": B, "units": [uid(i) for i in ids]}


def occam(root: Path, run_id: str = "m2-occam") -> tuple[Path, str]:
    """Occam on the 285H (reproductions (h285, h285); describe units record no machine). At n = 200: B = 0 has a reply
    failure (r1b); B = 32 a headroom block (r2a) and a train time-out (r2b). At n = 2,000: B = 16 (exploratory) a predict
    time-out (r5c); B = 0 and B = 32 none."""
    units = [reproduce("r1a", 0, 0), reproduce("r1b", 0, 1, status="failed", stage="reply", kind="no_code_block"),
             reproduce("r1c", 0, 2), describe("d1", 32),
             reproduce("r2a", 32, 0, status="failed", stage="predict", kind="predict_headroom"),
             reproduce("r2b", 32, 1, status="failed", kind="train_timeout"), reproduce("r2c", 32, 2),
             reproduce("r3a", 0, 0), reproduce("r3b", 0, 1), reproduce("r3c", 0, 2),
             describe("d2", 32), reproduce("r4a", 32, 0), reproduce("r4b", 32, 1), reproduce("r4c", 32, 2),
             describe("d3", 16), reproduce("r5a", 16, 0), reproduce("r5b", 16, 1),
             reproduce("r5c", 16, 2, status="failed", kind="predict_timeout")]
    decisions = [od("O1", 1, 200, 0, ["r1a", "r1b", "r1c"]), od("O1", 1, 200, 32, ["d1", "r2a", "r2b", "r2c"]),
                 od("O2", 1, 2000, 0, ["r3a", "r3b", "r3c"]), od("O2", 1, 2000, 32, ["d2", "r4a", "r4b", "r4c"]),
                 od("O2", 1, 2000, 16, ["d3", "r5a", "r5b", "r5c"])]
    return make_run(root, run_id, "occam", decisions, units, machine="h285")


def judge(root: Path, run_id: str = "m2-judge") -> tuple[Path, str]:
    """The judge: 1 of 2 replies unparsable at n = 200, 2 of 3 at n = 2,000. No machine, no loop sample."""
    units = [judged("j1", "ok"), judged("j2", "unparsable"), judged("j3", "ok"), judged("j4", "unparsable"),
             judged("j5", "unparsable")]
    decisions = [{"gate": "llm_judge", "loop_id": lid(x), "a": a, "n_val": n, "namespace": "main", "unit": uid(u),
                  "why": MARK} for x, a, n, u in (("J1", 1, 200, "j1"), ("J1", 2, 200, "j2"), ("J2", 1, 2000, "j3"),
                                                   ("J3", 1, 2000, "j4"), ("J3", 2, 2000, "j5"))]
    return make_run(root, run_id, "judge", decisions, units, machine=None, sample=False)


def summarise(d: Path, sha: str) -> dict:
    return mf.summarise_run(mf.read_gate_run(d.parent, d.name, results_copy_sha256=sha))


def pair(rows, s, m) -> dict:
    (r,) = [x for x in rows if (x["source_machine"], x["machine"]) == (s, m)]
    return r


# ---------------------------------------------------------------------------------------------- the counts by hand
def test_the_replay_counts_by_n_and_machine_pair(tmp_path):
    r = summarise(*fresh_seed(tmp_path))
    assert r["gate"] == "fresh-seed" and r["namespace"] == "main" and r["machine"] == "n100"
    assert sorted(r["by_n"]) == ["200", "2000"]
    a, b = r["by_n"]["200"], r["by_n"]["2000"]
    assert (a["n"], a["edits"], a["units"], a["failed"], a["timeouts"]) == (200, 2, 9, 2, 1)
    p = pair(a["by_pair"], "h285", "n100")
    assert (p["units"], p["failed"], p["timeouts"], p["rescaled_units"]) == (6, 2, 1, 6)
    assert p["failed_share"] == pytest.approx(2 / 6) and p["timeout_share"] == pytest.approx(1 / 6)
    assert p["failed_by_kind"] == {"train_timeout": 0, "predict_timeout": 1, "cv_timeout": 0, "other": 1}
    q = pair(a["by_pair"], "n100", "n100")
    assert (q["units"], q["failed"], q["timeouts"], q["failed_share"], q["timeout_share"]) == (3, 0, 0, 0.0, 0.0)
    p = pair(b["by_pair"], "h285", "n100")
    assert (p["units"], p["failed"], p["timeouts"]) == (6, 1, 0)
    assert p["failed_by_kind"] == {"train_timeout": 0, "predict_timeout": 0, "cv_timeout": 0, "other": 1}
    q = pair(b["by_pair"], "n100", "n100")
    assert (q["units"], q["failed"], q["timeouts"], q["rescaled_units"]) == (3, 1, 1, 0)
    assert q["failed_by_kind"]["train_timeout"] == 1
    # edits with a failed unit, by side: L1/1 child c2 and parent s3; L1/2 parent c2; L2/1 child e1 and parent s3;
    # L2/2 parent e1. With a time-out: L1/1 child c2; L1/2 parent c2; L2/1 child e1; L2/2 parent e1
    assert a["edits_with_failure"] == {"child": 1, "parent": 2, "any": 2}
    assert a["edits_with_timeout"] == {"child": 1, "parent": 1, "any": 2}
    assert b["edits_with_failure"] == {"child": 1, "parent": 2, "any": 2}
    assert b["edits_with_timeout"] == {"child": 1, "parent": 1, "any": 2}
    assert a["cv_reject"] is None and a["unparsable"] is None and a["occam"] is None
    assert a["pooled_B"] is None and a["pooled_label"] is None
    assert r["loop_sample"] == {"sampled": 12, "done": 9, "not_done": 2, "not_started": 1}
    assert r["decide_pending"] == 0 and r["problems"] == []


def test_the_edits_with_a_failed_unit_by_machine_pair(tmp_path):
    """Within each pair's row an edit counts if it lists a unit of the pair, on the pair's units only. n = 200:
    (h285, n100) holds L1/1 (child c, parent s) and L1/2's parent c; (n100, n100) L1/2's child d. n = 2,000:
    (h285, n100) L2/1's parent s and L2/2's child g; (n100, n100) L2/1's child e and L2/2's parent e."""
    r = summarise(*fresh_seed(tmp_path))
    a, b, t = r["by_n"]["200"], r["by_n"]["2000"], r["totals"]
    p, q = pair(a["by_pair"], "h285", "n100"), pair(a["by_pair"], "n100", "n100")
    assert p["edits"] == 2 and p["edits_with_failure"] == {"child": 1, "parent": 2, "any": 2}
    assert p["edits_with_timeout"] == {"child": 1, "parent": 1, "any": 2}
    assert q["edits"] == 1 and q["edits_with_failure"] == q["edits_with_timeout"] == {"child": 0, "parent": 0, "any": 0}
    p, q = pair(b["by_pair"], "h285", "n100"), pair(b["by_pair"], "n100", "n100")
    assert p["edits"] == 2 and p["edits_with_failure"] == {"child": 0, "parent": 1, "any": 1}
    assert p["edits_with_timeout"] == {"child": 0, "parent": 0, "any": 0}
    assert q["edits"] == 2 and q["edits_with_failure"] == q["edits_with_timeout"] == {"child": 1, "parent": 1, "any": 2}
    # L1/2, L2/1 and L2/2 list units of both pairs: each counts in both rows
    assert (a["edits_in_more_than_one_pair"], b["edits_in_more_than_one_pair"], t["edits_in_more_than_one_pair"]) \
        == (1, 2, 3)
    assert pair(t["by_pair"], "h285", "n100")["edits"] == 4 and pair(t["by_pair"], "n100", "n100")["edits"] == 3
    # on one machine pair the row's edit counts are the n's
    one = summarise(*fresh_seed(tmp_path / "one", second_pair=HN))
    for x in one["by_n"].values():
        (row,) = x["by_pair"]
        assert x["edits_in_more_than_one_pair"] == 0 and row["edits"] == x["edits"]
        assert row["edits_with_failure"] == x["edits_with_failure"]
        assert row["edits_with_timeout"] == x["edits_with_timeout"]


def test_a_unit_shared_across_n_counts_once_in_each_n_and_once_in_the_totals(tmp_path):
    r = summarise(*fresh_seed(tmp_path))
    t = r["totals"]
    # s1-s3 are listed at n = 200 and at n = 2,000: 9 + 9 unit counts over n, 15 distinct listed units
    assert r["by_n"]["200"]["units"] + r["by_n"]["2000"]["units"] == t["unit_counts_over_n"] == 18
    assert (t["units_listed"], t["units_in_more_than_one_n"], t["units"]) == (15, 3, 15)
    # s3's failure is counted at both n and once in the totals: 2 + 1 + 1 failed over n, 3 distinct
    assert r["by_n"]["200"]["failed"] + r["by_n"]["2000"]["failed"] == 4 and t["failed"] == 3
    assert pair(t["by_pair"], "h285", "n100")["units"] == 9 and pair(t["by_pair"], "n100", "n100")["units"] == 6
    # x1 is recorded but listed by no decision: in the totals only
    assert (t["units_recorded"], t["units_unlisted"], t["units_unlisted_failed"]) == (16, 1, 1)
    assert t["failure_kinds"] == {"predict/predict_timeout": 1, "train/train_error": 1, "train/train_timeout": 1}
    assert t["edits"] == 4 and t["edits_with_failure"] == {"child": 2, "parent": 4, "any": 4}


def test_training_cv_rejections_are_split_by_the_side_whose_cv_failed(tmp_path):
    r = summarise(*train_cv(tmp_path))
    a, b, t = r["by_n"]["200"], r["by_n"]["2000"], r["totals"]
    assert (a["cv_reject"], a["cv_reject_child"], a["cv_reject_parent"]) == (1, 1, 0)
    assert (b["cv_reject"], b["cv_reject_child"], b["cv_reject_parent"]) == (3, 1, 3)
    assert (t["cv_reject"], t["cv_reject_child"], t["cv_reject_parent"]) == (4, 2, 3)
    assert t["cv_reject_unexplained"] == 0 and t["cv_failed_not_rejected"] == 0 and r["problems"] == []
    assert b["timeouts"] == 1 and pair(b["by_pair"], "h285", "n100")["failed_by_kind"]["cv_timeout"] == 1
    # x1, the parent of three edits, counts once among n = 2,000's units (k1, x1, z1, t1)
    assert b["units"] == 4 and b["failed"] == 2


def test_the_cv_reject_text_is_the_gates_own():
    s = greplay.TrainCVSettings()
    assert greplay.train_cv_decision(None, np.zeros(3), np.zeros(3), s)["why"] == mf.CV_REJECT_WHY
    assert greplay.train_cv_decision(np.zeros(3), None, np.zeros(3), s)["why"] == mf.CV_REJECT_WHY


def test_a_cv_failure_the_decision_does_not_name_is_a_problem(tmp_path):
    units = [unit("v1", status="failed", kind="cv_timeout"), unit("w1"), unit("y1"), unit("z1")]
    d, sha = make_run(tmp_path, "m2-train-cv", "train-cv",
                      [rd("M1", 1, 200, ["v1"], ["w1"], "train_cv"),  # failed, but no why
                       rd("M1", 2, 200, ["y1"], ["z1"], "train_cv", why=mf.CV_REJECT_WHY)], units)  # why, none failed
    r = summarise(d, sha)
    assert r["totals"]["cv_failed_not_rejected"] == 1 and r["totals"]["cv_reject_unexplained"] == 1
    assert mf.PROBLEM_CV_NOT_REJECTED in r["problems"] and mf.PROBLEM_CV_UNEXPLAINED in r["problems"]


def test_occam_failures_by_B_with_reply_failures_and_the_headroom_block(tmp_path):
    r = summarise(*occam(tmp_path))
    assert r["machine"] == "h285"
    a, b, t = r["by_n"]["200"], r["by_n"]["2000"], r["totals"]
    assert sorted(a["occam"]) == ["0", "32"] and sorted(b["occam"]) == ["0", "16", "32"]
    o0, o32 = a["occam"]["0"], a["occam"]["32"]
    assert (o0["decisions"], o0["decisions_with_failure"], o0["exploratory"]) == (1, 1, False)
    assert o0["describe"]["units"] == 0
    assert (o0["reproduce"]["units"], o0["reproduce"]["failed"], o0["reproduce"]["reply_failures"],
            o0["reproduce"]["timeouts"], o0["reproduce"]["headroom_blocks"]) == (3, 1, 1, 0, 0)
    assert o0["reproduce"]["kinds"] == {"reply/no_code_block": 1}
    assert (o32["describe"]["units"], o32["describe"]["failed"]) == (1, 0)
    assert (o32["reproduce"]["units"], o32["reproduce"]["failed"], o32["reproduce"]["timeouts"],
            o32["reproduce"]["headroom_blocks"], o32["reproduce"]["reply_failures"]) == (3, 2, 1, 1, 0)
    assert o32["reproduce"]["kinds"] == {"predict/predict_headroom": 1, "train/train_timeout": 1}
    o16 = b["occam"]["16"]
    assert o16["exploratory"] is True and (o16["reproduce"]["failed"], o16["reproduce"]["timeouts"]) == (1, 1)
    assert b["occam"]["0"]["decisions_with_failure"] == 0 and b["occam"]["32"]["decisions_with_failure"] == 0
    # reproductions on the source machine; describe units record no machine
    assert pair(a["by_pair"], "h285", "h285")["units"] == 6 and pair(a["by_pair"], None, None)["units"] == 1
    assert pair(a["by_pair"], "h285", "h285")["failed"] == 3 and pair(a["by_pair"], "h285", "h285")["timeouts"] == 1
    assert a["edits_with_failure"] == {"child": None, "parent": None, "any": 2}
    assert b["edits_with_failure"]["any"] == 1 and b["edits_with_timeout"]["any"] == 1
    assert t["occam"]["32"]["decisions"] == 2 and t["occam"]["16"]["reproduce"]["timeout_share"] == pytest.approx(1 / 3)
    # the pooled rows: labelled where they include an exploratory B (B = 16 at n = 2,000 only)
    assert (a["pooled_B"], a["pooled_label"]) == ([0, 32], None)
    assert (b["pooled_B"], b["pooled_label"]) == ([0, 16, 32], "includes exploratory B = 16")
    assert (t["pooled_B"], t["pooled_label"]) == ([0, 16, 32], "includes exploratory B = 16")
    assert mf.pooled_label([16, 64]) == "includes exploratory B = 16, 64"
    # edits by pair: the B = 32 decision lists its describe unit (none, none) beside its reproductions (h285, h285)
    hh, nn = pair(a["by_pair"], "h285", "h285"), pair(a["by_pair"], None, None)
    assert (hh["edits"], hh["edits_with_failure"], hh["edits_with_timeout"]) == (
        2, {"child": None, "parent": None, "any": 2}, {"child": None, "parent": None, "any": 1})
    assert (nn["edits"], nn["edits_with_failure"]["any"]) == (1, 0) and a["edits_in_more_than_one_pair"] == 1


def test_the_judges_unparsable_share_by_n(tmp_path):
    r = summarise(*judge(tmp_path))
    a, b = r["by_n"]["200"], r["by_n"]["2000"]
    assert (a["edits"], a["unparsable"], a["unparsable_share"]) == (2, 1, 0.5)
    assert (b["edits"], b["unparsable"]) == (3, 2) and b["unparsable_share"] == pytest.approx(2 / 3)
    assert r["totals"]["unparsable"] == 3 and r["loop_sample"] is None and r["machine"] is None
    p = pair(a["by_pair"], None, None)  # no sandbox: no machine recorded
    assert (p["units"], p["failed"], p["failed_share"]) == (2, 0, 0.0)


def test_two_namespaces_are_keyed_apart(tmp_path):
    units = [unit(x) for x in ("a1", "a2", "b1", "b2")]
    dec = [rd("L1", 1, 200, ["a1"], ["a2"]), {**rd("R1", 1, 200, ["b1"], ["b2"]), "namespace": "real"}]
    r = summarise(*make_run(tmp_path, "m2-fresh-seed", "fresh-seed", dec, units))
    assert sorted(r["by_n"]) == ["main/n=200", "real/n=200"] and r["namespace"] == ["main", "real"]


def test_the_time_out_edits_agree_with_timeout_sensitivity(tmp_path):
    """On a fixture timeout_edits accepts (every unit an h285 -> n100 re-scaled replay), the edits with a time-out
    unit at each n and side are its flagged edits."""
    for make, gate in ((lambda: fresh_seed(tmp_path / "fs", second_pair=HN), "fresh_seed"),
                       (lambda: train_cv(tmp_path / "cv"), "train_cv")):
        d, sha = make()
        flagged = ts.timeout_edits(d, gate, results_copy_sha256=sha)["flagged"]
        r = summarise(d, sha)
        for key, x in r["by_n"].items():
            mine = {k: v for k, v in flagged.items() if v["n"] == int(key)}
            assert x["edits_with_timeout"]["any"] == len(mine)
            for side in ("child", "parent"):
                assert x["edits_with_timeout"][side] == sum(side in v["sides"] for v in mine.values())


# --------------------------------------------------------------------------------------------------- the refusals
def test_a_results_copy_that_is_not_the_recorded_one_is_refused(tmp_path):
    d, sha = fresh_seed(tmp_path)
    with pytest.raises(mf.Refused, match="not the recorded copy"):
        mf.read_gate_run(tmp_path, d.name, results_copy_sha256="0" * 64)
    (d / "results.jsonl").write_bytes((d / "results.jsonl").read_bytes() + b"\n")  # a later decide
    with pytest.raises(mf.Refused, match="not the recorded copy"):
        mf.read_gate_run(tmp_path, d.name, results_copy_sha256=sha)


def _rewrite(p: Path, fn) -> None:
    rows = [json.loads(x) for x in p.read_bytes().split(b"\n") if x.strip()]
    p.write_bytes(_lines(fn(rows)))


def _results_sha(d: Path) -> str:
    return hashlib.sha256((d / "results.jsonl").read_bytes()).hexdigest()


@pytest.mark.parametrize("case, match", [
    ("unrecorded", "is not recorded"),
    ("twice", "two decisions"),
    ("not_results", "not exactly the edits"),
    ("other_gate", "decision in a fresh-seed run"),
    ("no_parent", "no child or no parent"),
    ("no_n", "n_val"),
    ("meta_gate", "meta.json names gate"),
    ("dmeta_run", "decisions.meta.json names"),
    ("missing", "no decisions.meta.json"),
    ("damaged", "damaged line"),
])
def test_the_checks_before_counting_refuse(tmp_path, case, match):
    d, _ = fresh_seed(tmp_path)
    dec, units = d / "decisions.jsonl", d / "units.jsonl"
    if case == "unrecorded":
        units.write_bytes(b"\n".join(x for x in units.read_bytes().split(b"\n") if uid("g3").encode() not in x))
    elif case == "twice":
        _rewrite(dec, lambda rows: rows + rows[:1])
        _rewrite(d / "results.jsonl", lambda rows: rows + rows[:1])
    elif case == "not_results":
        _rewrite(dec, lambda rows: rows[1:])
    elif case == "other_gate":
        _rewrite(dec, lambda rows: [{**r, "gate": "train_cv"} for r in rows])
        _rewrite(d / "results.jsonl", lambda rows: [{**r, "gate": "train_cv"} for r in rows])
    elif case == "no_parent":
        _rewrite(dec, lambda rows: [{**rows[0], "units": {"child": rows[0]["units"]["child"], "parent": []}}]
                 + rows[1:])
    elif case == "no_n":
        _rewrite(dec, lambda rows: [{**rows[0], "n_val": "200"}] + rows[1:])
    elif case == "meta_gate":
        m = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        (d / "meta.json").write_text(json.dumps({**m, "gate": "probe"}), encoding="utf-8")
    elif case == "dmeta_run":
        m = json.loads((d / "decisions.meta.json").read_text(encoding="utf-8"))
        (d / "decisions.meta.json").write_text(json.dumps({**m, "run_id": "m2-other"}), encoding="utf-8")
    elif case == "missing":
        (d / "decisions.meta.json").unlink()
    elif case == "damaged":
        units.write_bytes(b"{{{ not json\n" + units.read_bytes())
    with pytest.raises(mf.Refused, match=match) as exc:
        mf.read_gate_run(tmp_path, d.name, results_copy_sha256=_results_sha(d))
    # a refusal names the run and a decisions.jsonl line, never a loop id or a unit id
    assert LOOPMARK not in str(exc.value) and UNITMARK not in str(exc.value), str(exc.value)


def test_an_occam_unit_of_another_B_and_a_torn_last_line(tmp_path):
    d, sha = occam(tmp_path)
    units = d / "units.jsonl"
    whole = units.read_bytes()
    units.write_bytes(whole + b'{"unit": "torn')  # a write in progress: skipped by read_units
    assert summarise(d, sha)["totals"]["units_recorded"] == 18
    units.write_bytes(whole)
    _rewrite(units, lambda rows: [{**r, "B": 64} if r["unit"] == uid("r2c") else r for r in rows])
    with pytest.raises(mf.Refused, match="another B") as exc:
        mf.read_gate_run(tmp_path, d.name, results_copy_sha256=sha)
    assert "decisions.jsonl line 2" in str(exc.value) and UNITMARK not in str(exc.value)
    assert LOOPMARK not in str(exc.value)


# ----------------------------------------------------------------------------------------------------------- CLI
@pytest.fixture
def raw(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    copies = {}
    for make in (fresh_seed, train_cv, occam, judge):
        d, sha = make(root / "gates")
        copies[d.name] = sha
    monkeypatch.setattr(mf, "RECORDED_RESULTS_SHA256", copies)
    monkeypatch.setattr(mf, "this_machine", lambda: "n100")
    return root


LINE_RES = (re.compile(r"^wrote \S+$"), re.compile(r"^summary\.json sha256 [0-9a-f]{64}$"),
            re.compile(r"^inputs: \d+ (gate runs|parts), \d+ files$"))


def run_cli(raw: Path, out: Path, runs, capsys, run_id: str = "m4-failures-test") -> list[str]:
    assert mf.main(["--run-id", run_id, *[x for r in runs for x in ("--gate-run", r)], "--raw-root", str(raw),
                    "--out", str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert all(any(p.match(x) for p in LINE_RES) for x in lines), lines
    return lines


def outputs(out: Path) -> dict[str, str]:
    assert sorted(p.name for p in out.iterdir()) == sorted(mf.OUTPUTS)
    return {f: (out / f).read_text(encoding="utf-8") for f in mf.OUTPUTS}


def test_the_cli_writes_three_files_and_prints_fixed_lines_only(raw, tmp_path, capsys):
    out = tmp_path / "out"
    lines = run_cli(raw, out, ["m2-fresh-seed", "m2-train-cv", "m2-occam", "m2-judge"], capsys)
    assert len(lines) == 5 and lines[-1] == "inputs: 4 gate runs, 20 files"
    texts = outputs(out)
    s, m = json.loads(texts["summary.json"]), json.loads(texts["meta.json"])
    assert lines[3] == f"summary.json sha256 {hashlib.sha256((out / 'summary.json').read_bytes()).hexdigest()}"
    assert s["format"] == mf.FORMAT and s["kind"] == "part" and s["machine"] == "n100"
    assert sorted(s["runs"]) == ["m2-fresh-seed", "m2-judge", "m2-occam", "m2-train-cv"]
    assert s["statistics"] == mf.STATISTICS and "Claude's choice" in s["statistics"]["unit_per_n"]
    assert s["exploratory"] is False and "exploratory" in texts["summary.md"]
    assert s["blinding"] == mf.BLINDING and "may object" in texts["summary.md"]
    for k in ("git_commit", "git_dirty_tracked", "git_untracked_code", "started_utc", "finished_utc", "command",
              "packages", "scripts_sha256"):
        assert k in m, k
    assert m["prereg_sha256"] == hashlib.sha256((mf.REPO_ROOT / "PREREG.md").read_bytes()).hexdigest()
    assert m["outputs_sha256"]["summary.json"] == hashlib.sha256((out / "summary.json").read_bytes()).hexdigest()
    assert len(m["inputs"]) == 20 and all(re.fullmatch(r"[0-9a-f]{64}", i["sha256"]) for i in m["inputs"])
    want = {f"{{raw-root}}/gates/{r}/{f}" for r in s["runs"] for f in mf.RUN_FILES}
    assert {i["path"] for i in m["inputs"]} == want
    assert m["raw_root"] == "{raw-root}" and m["command"].startswith("uv run python -m analysis.m4_failures --run-id")
    # the summary's figures are the library's on the same folders
    d = raw / "gates" / "m2-fresh-seed"
    assert s["runs"]["m2-fresh-seed"] == json.loads(json.dumps(summarise(d, mf.RECORDED_RESULTS_SHA256[d.name])))


def test_no_marker_and_no_absolute_path_reaches_an_output(raw, tmp_path, capsys):
    out = tmp_path / "out"
    lines = run_cli(raw, out, ["m2-fresh-seed", "m2-train-cv", "m2-occam", "m2-judge"], capsys)
    texts = outputs(out)
    for name, t in [*texts.items(), ("stdout", "\n".join(lines))]:
        for x in MARKS:
            assert x not in t, (name, x)
        assert str(tmp_path) not in t and Path.home().name not in t, name
    # the privacy screen's own five checks (paths, user names, e-mail addresses, key formats, long random strings)
    screen = g3_screen.Screen([HOME_MARK, Path.home().name], ())
    for name in mf.OUTPUTS:
        assert screen.group(g3_screen.file_pieces(out / name)) == [False] * len(g3_screen.KINDS), name
    # Occam's pooled rows that include an exploratory B are labelled in summary.md too
    assert "| 2000 (includes exploratory B = 16) |" in texts["summary.md"]
    assert "| 200 (includes exploratory B" not in texts["summary.md"]


def test_an_opt_equals_value_path_is_shown_relative(raw, tmp_path, capsys):
    """``--out=<path>`` and ``--raw-root=<path>``: the value is written as a path is, never as typed."""
    out = tmp_path / "eq"
    home = Path.home() / HOME_MARK / "raw"
    assert mf.shown_command("analysis.m4_failures", [f"--raw-root={home}", "--run-id=x", f"--out={out}"],
                            {"out": out}) == ("uv run python -m analysis.m4_failures --raw-root={outside the "
                                              "repository}/raw --run-id=x --out={out}")
    assert mf.main(["--run-id", "m4-failures-eq", "--gate-run", "m2-judge", f"--raw-root={raw}", f"--out={out}"]) == 0
    capsys.readouterr()
    m = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert m["command"].endswith("--raw-root={raw-root} --out={out}"), m["command"]
    for name in mf.OUTPUTS:
        t = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in t and Path.home().name not in t, name


def test_the_whitelists_hold_no_outcome_field():
    for f in ("first_edit", "failure_detail", "probability", "description", "score", "accept", "gain", "dV",
              "accepted", "would_accept", "v_ll", "arrays", "summary"):
        assert f not in mf.UNIT_FIELDS + mf.DECISION_FIELDS + mf.RESULT_FIELDS, f
    assert mf.UNIT_FIELDS[:len(mf.ro.UNIT_FIELDS)] == mf.ro.UNIT_FIELDS


def test_an_unknown_gate_run_and_a_used_out_folder_are_refused(raw, tmp_path, capsys):
    assert mf.main(["--run-id", "x", "--gate-run", "m2-other", "--raw-root", str(raw), "--out",
                    str(tmp_path / "o")]) == 2
    assert "no recorded copy" in capsys.readouterr().err and not (tmp_path / "o").exists()
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "other.txt").write_text("x", encoding="utf-8")
    assert mf.main(["--run-id", "x", "--gate-run", "m2-judge", "--raw-root", str(raw), "--out",
                    str(tmp_path / "used")]) == 2
    assert "other files" in capsys.readouterr().err
    d = raw / "gates" / "m2-judge"
    (d / "results.jsonl").write_bytes(b"")
    assert mf.main(["--run-id", "x", "--gate-run", "m2-judge", "--raw-root", str(raw), "--out",
                    str(tmp_path / "o")]) == 2
    err = capsys.readouterr()
    assert "not the recorded copy" in err.err and err.out == "" and not (tmp_path / "o").exists()


def test_the_recorded_copies_are_b6s_and_the_real_sides():
    t = mf.RECORDED_RESULTS_SHA256  # the module's own table (the CLI tests' fixture patches it only within a test)
    for r in ("m2-judge", "m2-occam", "m2-fresh-seed", "m2-train-cv"):
        assert t[r] == b1_check.COPIES_SHA256[f"{r}/results.jsonl"]
    assert t["m3-real-fresh-seed"] == "4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba"
    assert t["m3-real-train-cv"] == "02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61"
    assert t["m3-real-judge"] == "b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758"
    assert t["m3-real-occam"] == "41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71"
    assert len(t) == 8
    assert set(mf.TIMEOUT_KINDS) == {k for ks in ts.TIMEOUT_KINDS.values() for k in ks}


# ------------------------------------------------------------------------------------------------------- combine
def test_combine_merges_the_parts_and_refuses_a_run_in_two(raw, tmp_path, capsys):
    a, b = tmp_path / "part-n100", tmp_path / "part-h285"
    run_cli(raw, a, ["m2-fresh-seed", "m2-train-cv"], capsys, "m4-failures-n100-test")
    run_cli(raw, b, ["m2-occam", "m2-judge"], capsys, "m4-failures-h285-test")
    out = tmp_path / "all"
    assert mf.main(["combine", "--run-id", "m4-failures-test", "--part", str(a), "--part", str(b), "--out",
                    str(out)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert all(any(p.match(x) for p in LINE_RES) for x in lines) and lines[-1] == "inputs: 2 parts, 4 files"
    texts = outputs(out)
    s, m = json.loads(texts["summary.json"]), json.loads(texts["meta.json"])
    assert s["kind"] == "combined" and list(s["runs"]) == ["m2-fresh-seed", "m2-judge", "m2-occam", "m2-train-cv"]
    sa = json.loads((a / "summary.json").read_text(encoding="utf-8"))
    assert s["runs"]["m2-fresh-seed"] == sa["runs"]["m2-fresh-seed"]
    assert [p["runs"] for p in s["parts"]] == [["m2-fresh-seed", "m2-train-cv"], ["m2-occam", "m2-judge"]]
    assert all(re.fullmatch(r"[0-9a-f]{64}", p["summary_sha256"]) for p in s["parts"]) and len(m["inputs"]) == 4
    for t in texts.values():
        assert all(x not in t for x in MARKS) and str(tmp_path) not in t
    # a gate run in two parts
    c = tmp_path / "part-again"
    run_cli(raw, c, ["m2-judge"], capsys, "m4-failures-again")
    assert mf.main(["combine", "--run-id", "x", "--part", str(b), "--part", str(c), "--out", str(tmp_path / "x")]) == 2
    assert "in two parts" in capsys.readouterr().err
    # a combined summary is not a part; nor is a summary its meta.json does not record
    assert mf.main(["combine", "--run-id", "x", "--part", str(out), "--out", str(tmp_path / "y")]) == 2
    assert "is not a" in capsys.readouterr().err
    (a / "summary.json").write_bytes((a / "summary.json").read_bytes().replace(b'"edits": 2', b'"edits": 3', 1))
    assert mf.main(["combine", "--run-id", "x", "--part", str(a), "--out", str(tmp_path / "z")]) == 2
    assert "not the one its meta.json records" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------- R28-GATES
def test_gate_failures_reads_the_replays_and_occam_only_and_prints_wrote(raw, tmp_path, capsys, monkeypatch):
    gates = raw / "gates"
    out = tmp_path / "gf"
    assert gf.main(["--run-id", "m4-gate-failures-test", "--gate-run", "m2-fresh-seed", "--gate-run", "m2-occam",
                    "--gates-root", str(gates), "--out", str(out)]) == 0
    assert capsys.readouterr().out.splitlines() == [f"wrote {mf.shown(out)}"]
    texts = outputs(out)
    s = json.loads(texts["summary.json"])
    assert s["format"] == gf.FORMAT and s["reading"] == "R28-GATES"
    fs, oc = s["runs"]["m2-fresh-seed"], s["runs"]["m2-occam"]
    assert "loop_sample" not in fs and all("cv_reject" not in x and "unparsable" not in x for x in fs["by_n"].values())
    full = summarise(gates / "m2-fresh-seed", mf.RECORDED_RESULTS_SHA256["m2-fresh-seed"])
    assert fs["by_n"]["200"]["by_pair"] == full["by_n"]["200"]["by_pair"]
    assert fs["by_n"]["2000"]["edits_with_timeout"] == full["by_n"]["2000"]["edits_with_timeout"]
    r32 = oc["by_n"]["200"]["occam_reproductions_by_B"]["32"]
    assert (r32["units"], r32["failed"], r32["timeouts"], r32["exploratory"]) == (3, 2, 1, False)
    assert r32["failed_by_kind"] == {"train_timeout": 1, "predict_timeout": 0, "cv_timeout": 0, "other": 1}
    assert oc["by_n"]["2000"]["occam_reproductions_by_B"]["16"]["exploratory"] is True
    assert oc["by_n"]["2000"]["pooled_label"] == "includes exploratory B = 16"
    assert oc["by_n"]["200"]["pooled_label"] is None
    assert oc["totals"]["pooled_label"] == "includes exploratory B = 16"
    assert fs["by_n"]["2000"]["edits_in_more_than_one_pair"] == full["by_n"]["2000"]["edits_in_more_than_one_pair"]
    assert "### Occam's reproduction units by B" in texts["summary.md"]
    assert "(includes exploratory B = 16)" in texts["summary.md"]
    for t in texts.values():
        assert all(x not in t for x in MARKS) and str(tmp_path) not in t
    # the judge is R28's, not R28-GATES's
    assert gf.main(["--run-id", "x", "--gate-run", "m2-judge", "--gates-root", str(gates), "--out",
                    str(tmp_path / "j")]) == 2
    assert "replay gates and Occam only" in capsys.readouterr().err and not (tmp_path / "j").exists()
    # --out defaults to results/gate-failures/<run-id>
    monkeypatch.setattr(gf, "DEFAULT_OUT_ROOT", tmp_path / "gate-failures")
    assert gf.main(["--run-id", "m4-gate-failures-dflt", "--gate-run", "m2-train-cv", "--gates-root", str(gates)]) == 0
    capsys.readouterr()
    assert (tmp_path / "gate-failures" / "m4-gate-failures-dflt" / "summary.json").is_file()
