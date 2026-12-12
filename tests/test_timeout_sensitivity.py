"""analysis/timeout_sensitivity.py: the exploratory reading without time-outs (decisions 2026-10-31, the researcher's
decision, item 2, approved 2026-11-01), on hand-built replay run folders and summaries only (no loop record of a real
run is read):

- which edits each gate flags (a time-out kind on a child or parent unit, at each n; other kinds counted once per unit,
  not flagged), from keys, ``units``, status and failure kinds only, and the refusals that tie the decide to B6's copy;
- the filtered inputs: each gate's own row of its time-out edits removed, every other line byte for byte, counted per
  stratum;
- the reading beside the all-edits run, at B9's settings, with both runs and the counts checked.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from analysis import post_freeze as pf
from analysis import timeout_sensitivity as ts

OK = {"source_machine": "h285", "machine": "n100", "rescaled": True}


def _lines(rows) -> bytes:
    # bytes with LF, as the gates write their files (write_text would write CRLF on Windows)
    return "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in rows).encode("utf-8")


def _run(tmp_path: Path, name: str, gate: str, decisions: list[dict], units: list[dict]) -> tuple[Path, str]:
    """A replay run folder: ``decisions`` as (loop_id, a, n, child unit ids, parent unit ids); ``units`` as records."""
    d = tmp_path / name
    d.mkdir()
    dec = [{"gate": gate, "loop_id": lo, "a": a, "n_val": n, "units": {"child": c, "parent": p},
            "score": 9.9, "accept": True} for lo, a, n, c, p in decisions]  # a score the reading never reads
    res = [{"gate": gate, "loop_id": lo, "a": a, "score": 9.9, "accept": True} for lo, a, *_ in decisions]
    (d / "decisions.jsonl").write_bytes(_lines(dec))
    (d / "results.jsonl").write_bytes(_lines(res))
    (d / "units.jsonl").write_bytes(_lines(units))
    return d, hashlib.sha256((d / "results.jsonl").read_bytes()).hexdigest()


def _u(uid, status="ok", kind=None, **kw):
    return {"unit": uid, "status": status, "failure_kind": kind, **OK, **kw}


def _fresh(tmp_path):
    units = [_u("c1"), _u("c2", "failed", "predict_timeout"), _u("c3"), _u("p1"), _u("p2"), _u("p3"),
             _u("d1"), _u("d2"), _u("d3"), _u("q1", "failed", "train_timeout"), _u("q2"), _u("q3"),
             _u("e1", "failed", "train_error"), _u("e2"), _u("e3"), _u("g1"), _u("g2", "failed", "predict_timeout"),
             _u("g3"), _u("f1", "failed", "train_timeout"), _u("f2"), _u("f3")]
    decisions = [("L1", 1, 200, ["c1", "c2", "c3"], ["p1", "p2", "p3"]),  # child predict time-out: flagged
                 ("L1", 2, 200, ["d1", "d2", "d3"], ["q1", "q2", "q3"]),  # parent train time-out: flagged
                 ("L2", 1, 2000, ["e1", "e2", "e3"], ["p1", "p2", "p3"]),  # another kind only: kept, counted
                 ("L2", 2, 2000, ["g1", "g2", "g3"], ["e1", "e2", "e3"]),  # flagged; its failed parent e1 counts once
                 ("L3", 1, 20000, ["f1", "f2", "f3"], ["p1", "p2", "p3"])]  # flagged at n = 20,000
    return _run(tmp_path, "m2-fresh-seed", "fresh_seed", decisions, units)


def _cv(tmp_path):
    units = [_u("v1", "failed", "cv_timeout"), _u("w1"), _u("x1", "failed", "cv_error"), _u("y1"),
             _u("k1", "failed", "cv_timeout"), _u("z1"), _u("t1", "failed", "cv_timeout")]
    decisions = [("L1", 1, 200, ["v1"], ["w1"]), ("L2", 1, 2000, ["x1"], ["y1"]), ("L1", 2, 200, ["y1"], ["w1"]),
                 ("L2", 2, 2000, ["k1"], ["x1"]),  # flagged; its failed parent x1 counts once
                 ("L3", 1, 20000, ["z1"], ["t1"])]  # a parent time-out at n = 20,000
    return _run(tmp_path, "m2-train-cv", "train_cv", decisions, units)


def test_each_gate_flags_its_own_time_out_kinds_on_child_or_parent(tmp_path):
    d, sha = _fresh(tmp_path)
    fs = ts.timeout_edits(d, "fresh_seed", results_copy_sha256=sha)
    assert fs["flagged"] == {("L1", 1): {"n": 200, "kinds": ["predict_timeout"], "sides": ["child"]},
                             ("L1", 2): {"n": 200, "kinds": ["train_timeout"], "sides": ["parent"]},
                             ("L2", 2): {"n": 2000, "kinds": ["predict_timeout"], "sides": ["child"]},
                             ("L3", 1): {"n": 20000, "kinds": ["train_timeout"], "sides": ["child"]}}
    assert fs["scanned"] == {("L1", 1): 200, ("L1", 2): 200, ("L2", 1): 2000, ("L2", 2): 2000, ("L3", 1): 20000}
    assert fs["other_failures"] == {"train_error": 1}  # e1, listed by two edits (as child, then as parent)
    d2, sha2 = _cv(tmp_path)
    cv = ts.timeout_edits(d2, "train_cv", results_copy_sha256=sha2)
    assert cv["flagged"] == {("L1", 1): {"n": 200, "kinds": ["cv_timeout"], "sides": ["child"]},
                             ("L2", 2): {"n": 2000, "kinds": ["cv_timeout"], "sides": ["child"]},
                             ("L3", 1): {"n": 20000, "kinds": ["cv_timeout"], "sides": ["parent"]}}
    assert cv["other_failures"] == {"cv_error": 1}
    assert ts.TIMEOUT_KINDS["fresh_seed"] == ("train_timeout", "predict_timeout")
    with pytest.raises(ts.Refused, match="not a replay gate"):
        ts.timeout_edits(d, "llm_judge", results_copy_sha256=sha)


def test_the_decide_must_be_b6s_copy_and_every_unit_a_rescaled_replay(tmp_path):
    d, sha = _fresh(tmp_path)
    with pytest.raises(ts.Refused, match="not B6's copy"):  # a later decide rewrote results.jsonl
        ts.timeout_edits(d, "fresh_seed", results_copy_sha256="0" * 64)
    with pytest.raises(ts.Refused, match="decision in"):  # the other gate's decide
        ts.timeout_edits(d, "train_cv", results_copy_sha256=sha)
    units = (d / "units.jsonl").read_bytes()
    (d / "units.jsonl").write_bytes(units.replace(b'"machine":"n100"', b'"machine":"h285"', 1))
    with pytest.raises(ts.Refused, match="re-scaled replay"):
        ts.timeout_edits(d, "fresh_seed", results_copy_sha256=sha)
    (d / "units.jsonl").write_bytes(b"\n".join(l for l in units.split(b"\n") if b'"c3"' not in l))
    with pytest.raises(ts.Refused, match="not recorded"):
        ts.timeout_edits(d, "fresh_seed", results_copy_sha256=sha)
    (d / "units.jsonl").write_bytes(units)
    dec = (d / "decisions.jsonl").read_bytes()
    (d / "decisions.jsonl").write_bytes(dec + dec.split(b"\n")[0] + b"\n")
    with pytest.raises(ts.Refused, match="two decisions"):
        ts.timeout_edits(d, "fresh_seed", results_copy_sha256=sha)
    (d / "decisions.jsonl").write_bytes(b"\n".join(dec.split(b"\n")[1:]))
    with pytest.raises(ts.Refused, match="not exactly the edits"):
        ts.timeout_edits(d, "fresh_seed", results_copy_sha256=sha)
    for name, child, parent in (("m2-no-child", [], ["p1"]), ("m2-no-parent", ["c2"], [])):  # a timed-out child alone
        d3, sha3 = _run(tmp_path, name, "fresh_seed", [("L1", 1, 200, child, parent)],
                        [_u("p1"), _u("c2", "failed", "predict_timeout")])
        with pytest.raises(ts.Refused, match="no child or no parent"):
            ts.timeout_edits(d3, "fresh_seed", results_copy_sha256=sha3)


def _copies(tmp_path):
    """B6's copies as the reading takes them: each replay gate's results.jsonl and one other gate's file."""
    d1, s1 = _fresh(tmp_path)
    d2, s2 = _cv(tmp_path)
    judge = tmp_path / "m2-judge"
    judge.mkdir()
    (judge / "results.jsonl").write_bytes(_lines([{"gate": "llm_judge", "loop_id": "L1", "a": 1}]))
    t = {"fresh_seed": ts.timeout_edits(d1, "fresh_seed", results_copy_sha256=s1),
         "train_cv": ts.timeout_edits(d2, "train_cv", results_copy_sha256=s2)}
    return [d1 / "results.jsonl", d2 / "results.jsonl", judge / "results.jsonl"], t


def test_the_inputs_drop_only_each_gates_own_rows_of_its_time_out_edits(tmp_path):
    paths, t = _copies(tmp_path)
    out = ts.write_without_timeouts(paths, t, tmp_path / "out")
    by = {Path(f["source"]).parent.name: f for f in out["files"]}
    fs = Path(by["m2-fresh-seed"]["path"]).read_bytes()
    assert [json.loads(l)["loop_id"] + str(json.loads(l)["a"]) for l in fs.split(b"\n") if l] == ["L21"]
    cv = Path(by["m2-train-cv"]["path"]).read_bytes()  # (L1, 2) is a fresh-seed time-out only: its CV row stays
    assert [json.loads(l)["loop_id"] + str(json.loads(l)["a"]) for l in cv.split(b"\n") if l] == ["L21", "L12"]
    assert by["m2-judge"]["path"] == str(paths[2]) and by["m2-judge"]["rows_removed"] == 0
    assert by["m2-fresh-seed"]["source_sha256"] == hashlib.sha256(paths[0].read_bytes()).hexdigest()
    assert by["m2-fresh-seed"]["sha256"] == hashlib.sha256(fs).hexdigest()
    kept = paths[0].read_bytes().split(b"\n")[2]  # the kept line, byte for byte, with its line end
    assert fs == kept + b"\n"
    assert out["removed_per_stratum"] == {
        "fresh_seed": {"n=200": 2, "n=2000": 1, "n=20000": 1, "n>=2000": 2, "pooled": 4},
        "train_cv": {"n=200": 1, "n=2000": 1, "n=20000": 1, "n>=2000": 2, "pooled": 3}}
    assert out["flagged_edits"] == {"fresh_seed": 4, "train_cv": 3} and out["flagged_by_both"] == 3
    assert out["flag_list_sha256"] == ts.flag_list_sha256(t)
    assert out["other_failures"] == {"fresh_seed": {"train_error": 1}, "train_cv": {"cv_error": 1}}


def test_the_inputs_refuse_what_was_not_checked(tmp_path):
    paths, t = _copies(tmp_path)
    with pytest.raises(ts.Refused, match="both gates"):
        ts.write_without_timeouts(paths, {"fresh_seed": t["fresh_seed"]}, tmp_path / "o1")
    short = {**t, "fresh_seed": {**t["fresh_seed"], "scanned": {("L1", 1): 200, ("L1", 2): 200}}}
    with pytest.raises(ts.Refused, match="did not check"):
        ts.write_without_timeouts(paths, short, tmp_path / "o2")
    far = {**t, "train_cv": {**t["train_cv"], "flagged": {("L1", 1): {"n": 500}}}}
    with pytest.raises(ts.Refused, match="outside the grid"):
        ts.write_without_timeouts(paths, far, tmp_path / "o3")
    other = {**t, "fresh_seed": {**t["fresh_seed"], "results_sha256": "0" * 64}}
    with pytest.raises(ts.Refused, match="not the copy"):
        ts.write_without_timeouts(paths, other, tmp_path / "o4")
    swapped = {"fresh_seed": t["train_cv"], "train_cv": t["fresh_seed"]}
    with pytest.raises(ts.Refused, match="given for fresh_seed are 'train_cv''s"):
        ts.write_without_timeouts(paths, swapped, tmp_path / "o6")
    with pytest.raises(ts.Refused, match="two inputs would be written"):  # one copy given twice
        ts.write_without_timeouts([paths[0], paths[0], paths[1], paths[2]], t, tmp_path / "o7")
    ts.write_without_timeouts(paths, t, tmp_path / "o5")
    with pytest.raises(ts.Refused, match="not empty"):
        ts.write_without_timeouts(paths, t, tmp_path / "o5")


def _eval(summary, files_sha256, *, B=2000, seed="20261016/bootstrap/scm/joint", runs=("grid",)):
    cmd = pf.frozen_command(pf.PREREG_CHAIN[0], "scm")
    meta = {"run_id": "timeouts", "settings": dict(cmd["settings"], bootstrap=B), "gate_settings": cmd["gate_settings"],
            "bootstrap_seed": seed, "gate_results_sha256": {f"f{i}": s for i, s in enumerate(files_sha256)},
            "input_runs": list(runs), "prereg_sha256": pf.FROZEN_PREREG_SHA256}
    return pf.Evaluation(summary, meta, None)


def _summary():
    g = lambda n: {"n_edits": n, "auc": 0.6, "auc_ci": [0.5, 0.7], "cost": {"extra_usd": 0.0}}  # noqa: E731
    return {"strata": {st: {"gates": {"fresh_seed": g(10), "train_cv": g(10)}}
                       for st in ("n=200", "n=2000", "n=20000", "n>=2000", "pooled")}}


def test_the_reading_sets_the_two_runs_side_by_side_and_checks_them(tmp_path):
    s_all, s_wo = _summary(), _summary()
    removed = {g: {st: 0 for st in s_all["strata"]} for g in ts.GATES}
    for st in ("n=200", "pooled"):
        s_wo["strata"][st]["gates"]["fresh_seed"]["n_edits"] -= 2
        removed["fresh_seed"][st] = 2
    s_wo["strata"]["n=200"]["gates"]["fresh_seed"]["auc"] = 0.55
    without = {"files": [{"source_sha256": "a" * 64, "sha256": "b" * 64}, {"source_sha256": "c" * 64, "sha256": "c" * 64}],
               "removed_per_stratum": removed, "flag_list_sha256": "f" * 64, "flagged_by_both": 0, "other_failures": {}}
    out = ts.timeout_sensitivity(_eval(s_all, ["a" * 64, "c" * 64]), _eval(s_wo, ["b" * 64, "c" * 64]),
                                 copies_sha256=["a" * 64, "c" * 64], without=without)
    assert out["role"].startswith("descriptive") and "exploratory, not part of the pre-registered" in out["role"]
    assert "pre-specified" not in out["role"]
    row = next(r for r in out["rows"] if r["stratum"] == "n=200" and r["gate"] == "fresh_seed")
    assert row["edits_removed"] == 2 and row["auc"]["without"]["point"] == 0.55 and row["auc"]["all"]["ci95"] == [0.5, 0.7]
    assert out["flag_list_sha256"] == "f" * 64
    ok = dict(copies_sha256=["a" * 64, "c" * 64], without=without)
    cs, ws = ["a" * 64, "c" * 64], ["b" * 64, "c" * 64]
    for e_all, e_wo, match in (
            (_eval(s_all, cs, B=20000), _eval(s_wo, ws), "all-edits run is not at the frozen settings with B = 2000"),
            (_eval(s_all, cs), _eval(s_wo, ws, B=20000), "without-time-out run is not at the frozen settings"),
            (_eval(s_all, cs), _eval(s_wo, ws, seed="20261016/bootstrap/real/joint"), "without-time-out run's seed"),
            (_eval(s_all, cs), _eval(s_wo, ["x" * 64, "c" * 64]), "without-time-out run did not read exactly"),
            (_eval(s_all, cs), _eval(s_wo, ws, runs=("other",)), "input_runs"),
            (_eval(s_all, cs), _eval(s_all, ws), "but 2 removed")):
        with pytest.raises(ts.Refused, match=match) as e:
            ts.timeout_sensitivity(e_all, e_wo, **ok)
        assert "B9" not in str(e.value)  # this reading's runs, not B9's
    live = {**without, "files": [{"source_sha256": "z" * 64, "sha256": "b" * 64}, without["files"][1]]}
    with pytest.raises(ts.Refused, match="not made from exactly B6's copies"):
        ts.timeout_sensitivity(_eval(s_all, ["a" * 64, "c" * 64]), _eval(s_wo, ["b" * 64, "c" * 64]),
                               copies_sha256=["a" * 64, "c" * 64], without=live)
    short = copy.deepcopy(without)
    del short["removed_per_stratum"]["train_cv"]
    with pytest.raises(ts.Refused, match="no count of the edits removed"):
        ts.timeout_sensitivity(_eval(s_all, ["a" * 64, "c" * 64]), _eval(s_wo, ["b" * 64, "c" * 64]),
                               copies_sha256=["a" * 64, "c" * 64], without=short)
