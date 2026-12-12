"""analysis/contention_rules.py: the affected-loops rule (one of the two decided readings) counted from attempts.csv
and scoped to the record's pilot run, the loop-list file (and the committed list of 8), the exposure classes and
readings, the record's meta.json checks (hash, busy threshold), the decided status in the rule's text, and the rule on
the committed record (a second count of what summary.md section 6 shows)."""

from __future__ import annotations

import argparse
import json

import pytest

from analysis import contention_rules as cr
from contention_fixtures import BEFORE_COVERAGE, NO_CONTAINER, PILOT, att, csv_text, write_record


def rule_rows() -> list[dict]:
    rows = []
    # L5: 5 predict time-outs among its 7 busy attempts (one at exactly 0.5) -> affected
    rows += [att("L5", a, outcome="predict_timeout", share=0.8 if a > 1 else 0.5) for a in range(1, 6)]
    rows += [att("L5", 6, share=0.9), att("L5", 7, outcome="train_timeout", share=0.6)]
    # L4: 4 busy predict time-outs and 9 quiet ones -> not affected (quiet time-outs never count)
    rows += [att("L4", a, outcome="predict_timeout", share=0.5) for a in range(1, 5)]
    rows += [att("L4", a, outcome="predict_timeout", share=0.0) for a in range(5, 14)]
    # L3: 6 predict time-outs whose overlap stays below 0.5 -> not affected; an attempt the record left out is never busy
    rows += [att("L3", a, outcome="predict_timeout", share=0.49) for a in range(1, 7)]
    rows += [att("L3", 7, outcome="no_code", excluded=NO_CONTAINER)]
    return rows


def test_the_affected_rule_counts_predict_timeouts_among_busy_attempts(tmp_path):
    rec = cr.read_record(write_record(tmp_path / "rec", rule_rows()))
    aff = cr.affected_loops(rec.rows)
    assert list(aff) == ["L5"]
    assert aff["L5"] == {"attempts": 7, "busy": 7, "busy_predict_timeouts": 5}
    assert list(cr.affected_loops(rec.rows, 4)) == ["L4", "L5"]  # the threshold is the rule's 5
    assert cr.AFFECTED_MIN == 5


def test_exclusion_from_the_rule_and_a_loop_list(tmp_path):
    p = write_record(tmp_path / "rec", rule_rows(), run_id="contention-x")
    ex = cr.exclusion_from(affected_csv=p)
    assert list(ex.loops) == ["L5"]
    assert ex.loops["L5"] == ("affected: 5 predict time-outs among its 7 busy attempts (the rule: at least 5), "
                              "contention record contention-x")
    (src,) = ex.sources
    assert src["kind"] == "rule" and src["rule"] == cr.AFFECTED_RULE and src["loops"] == ["L5"]
    assert src["record"]["csv_matches_meta"] is True and src["record"]["coverage_end_utc"].startswith("2026-10-12")
    # the rule's loops are loops of the record's pilot run: left out of that run only
    assert ex.only_run == {"L5": PILOT}
    assert ex.why(PILOT, "L5") == ex.loops["L5"]
    assert ex.why("pilot-luna-20261009", "L5") is None and ex.why(PILOT, "L1") is None
    assert ex.meta()["loops"] == [{"loop_id": "L5", "why": ex.loops["L5"], "only_run": PILOT}]
    lst = tmp_path / "loops.txt"
    lst.write_text("# loops to leave out\n\nL1   # rerun planned\nL5\nL1 # twice: the first reason stays\n",
                   encoding="utf-8")
    both = cr.exclusion_from(lst, p)
    assert list(both.loops) == ["L1", "L5"]  # sorted, each once
    assert both.loops["L1"] == "rerun planned"
    assert both.loops["L5"].startswith("affected: 5") and both.loops["L5"].endswith(f"listed in {cr.rel(lst)}")
    assert [s["kind"] for s in both.sources] == ["rule", "file"] and both.sources[1]["loops"] == ["L1", "L5"]
    # a listed loop is left out of every run, the rule's L5 too once the list names it
    assert both.only_run == {} and both.why("any-run", "L1") == "rerun planned"
    assert both.why("any-run", "L5") == both.loops["L5"]
    meta = both.meta()
    assert meta["loops"] == [{"loop_id": "L1", "why": "rerun planned", "only_run": None},
                             {"loop_id": "L5", "why": both.loops["L5"], "only_run": None}]
    assert cr.DECISION in meta["what"]
    md = "\n".join(cr.source_lines(both.sources))
    assert "By the rule *affected: at least 5 predict time-outs" in md and "coverage to 2026-10-12" in md
    assert f"1 loop(s); loops of `{PILOT}` only." in md
    assert "Listed in `" in md and "2 loop(s), left out of every selected run." in md
    assert cr.exclusion_from() is None


def test_the_rule_needs_the_records_pilot_run(tmp_path):
    """A record with no meta.json (or one naming no pilot run) cannot scope the rule's loops: refused."""
    for name, kw in (("bare", {"meta": False}), ("no-run", {"pilot_run": None})):
        p = write_record(tmp_path / name, rule_rows(), **kw)
        with pytest.raises(cr.SelectionError, match="names the record's pilot run"):
            cr.exclusion_from(affected_csv=p)
    assert cr.read_record(write_record(tmp_path / "bare2", rule_rows(), meta=False)).rows  # reading it alone is fine


def test_the_rule_text_states_the_decided_status():
    """The researcher decided on 2026-10-12 (night) to report the rule's loops beside the 8 listed ones (decision 1)
    and to count reply failures with no container phase as quiet (decision 2): no output calls either Claude's
    proposal or undecided any more, and none claims the rule was pre-stated."""
    assert cr.DECIDED == "decisions.md, 2026-10-12 (night)"
    for text in (cr.AFFECTED_RULE, cr.QUIET_DECIDED):
        assert cr.DECIDED in text and "the researcher" in text
        assert "not yet decided" not in text and "Claude's proposal" not in text and "pre-stated" not in text
    assert "decision 1" in cr.AFFECTED_RULE and "decision 2" in cr.QUIET_DECIDED
    ap = argparse.ArgumentParser()
    cr.add_args(ap)
    assert "proposed" not in ap.format_help() and "not yet decided" not in ap.format_help()


def test_the_committed_loop_list_is_the_8_listed_loops():
    """results/contention/contention-20261012/affected-listed-8.txt is reading (a) of decisions.md, 2026-10-12 (night):
    the 8 loops the 2026-10-12 (evening) entry lists as most affected, each a loop of the record; the rule's 6 are among
    them, and the two readings differ by pool-007-d0-n20000 and pool-029-d0-n200 only. A listed loop is left out of
    every run."""
    folder = cr.REPO_ROOT / "results" / "contention" / "contention-20261012"
    listed = cr.read_loop_list((folder / "affected-listed-8.txt").read_text(encoding="utf-8"), "affected-listed-8.txt")

    def short(k: str) -> str:
        return k.removeprefix("pilot-").removesuffix("-F1-D1-K100-luna-flex")
    assert sorted(map(short, listed)) == sorted([
        "pool-000-d1-n200", "pool-000-d1-n2000", "pool-000-d1-n20000", "pool-003-d0-n200", "pool-003-d1-n200",
        "pool-003-d0-n20000", "pool-007-d0-n20000", "pool-029-d0-n200"])
    rec = cr.read_record(folder / "attempts.csv")
    assert set(listed) <= {r["loop_id"] for r in rec.rows}
    rule = set(cr.affected_loops(rec.rows))
    assert rule <= set(listed) and sorted(map(short, set(listed) - rule)) == ["pool-007-d0-n20000", "pool-029-d0-n200"]
    ex = cr.exclusion_from(loops_file=folder / "affected-listed-8.txt")
    assert set(ex.loops) == set(listed) and ex.only_run == {}
    assert all(ex.why(run, lid) is not None for lid in listed for run in ("pilot-luna-20261009", "pilot-luna-20261010"))


def test_a_loop_list_must_name_loops_one_per_line(tmp_path):
    with pytest.raises(cr.SelectionError, match="names no loop"):
        cr.read_loop_list("# nothing\n\n", "x.txt")
    with pytest.raises(cr.SelectionError, match="one loop id per line"):
        cr.read_loop_list("L1 L2\n", "x.txt")
    assert cr.read_loop_list("L1\n", "x.txt") == {"L1": "listed in x.txt"}


def test_exposure_classes_and_readings(tmp_path):
    rows = [att("A", 1, share=0.0), att("A", 2, share=0.2), att("A", 3, share=0.5), att("A", 4, share=1.0),
            att("A", 5, outcome="no_code", excluded=NO_CONTAINER), att("A", 6, excluded=BEFORE_COVERAGE)]
    rec = cr.read_record(write_record(tmp_path / "rec", rows))
    cls = cr.classes(rec.rows)
    assert cls == {("A", 1): "quiet", ("A", 2): "low", ("A", 3): "busy", ("A", 4): "busy", ("A", 5): "quiet",
                   ("A", 6): "unknown"}
    assert cr.zero_exposure_keys(rec.rows) == {("A", 5)}
    assert [cr.in_reading(cls[("A", a)], "quiet") for a in range(1, 7)] == [True, False, False, False, True, False]
    assert [cr.in_reading(cls[("A", a)], "not_busy") for a in range(1, 7)] == [True, True, False, False, True, False]
    assert not cr.in_reading(None, "quiet")  # not in the record
    # only a reply that failed before training joins the quiet class (decision 2); the record's other reasons for
    # leaving an attempt out keep it in no reading
    other = [att("B", 1, excluded="empty container phase"), att("B", 2, outcome="no_code", excluded="no timestamps")]
    ocls = cr.classes(cr.read_record(write_record(tmp_path / "other", other)).rows)
    assert ocls == {("B", 1): "unknown", ("B", 2): "unknown"}
    assert not any(cr.in_reading(c, rd) for c in ocls.values() for rd in cr.READING_CLASSES)
    r1 = rec.rows[0]
    assert (r1["n_val"], r1["busy"], r1["any_overlap"], r1["excluded"]) == (200, False, False, None)
    assert rec.rows[4]["busy"] is None and rec.rows[4]["excluded"] == NO_CONTAINER


def test_a_malformed_record_is_refused(tmp_path):
    good = att("A", 1, share=0.7)
    with pytest.raises(cr.SelectionError, match="busy without any overlap"):
        cr.parse_rows(csv_text([{**good, "any_overlap": 0}]))
    with pytest.raises(cr.SelectionError, match="0 or 1 expected"):
        cr.parse_rows(csv_text([{**good, "busy": ""}]))
    with pytest.raises(cr.SelectionError, match="repeated"):
        cr.parse_rows(csv_text([good, good]))
    with pytest.raises(cr.SelectionError, match="no column busy"):
        cr.parse_rows("loop_id,n_val,a,status,outcome,any_overlap,excluded\n")


def test_the_records_meta_json_is_read_and_its_hash_checked(tmp_path):
    rows = [att("A", 1)]
    rec = cr.read_record(write_record(tmp_path / "ok", rows, run_id="contention-r"))
    assert rec.meta == {"run_id": "contention-r", "pilot_run": "pilot-luna-20261010",
                        "coverage_end_utc": "2026-10-12T18:08:34.882+00:00", "busy_share_threshold": 0.5,
                        "csv_matches_meta": True}
    assert rec.name == "contention-r"
    bad = cr.read_record(write_record(tmp_path / "bad", rows, sha="0" * 64))
    assert bad.meta["csv_matches_meta"] is False
    assert "differs from the one the record's meta.json holds" in "\n".join(cr.source_lines(
        [{"kind": "rule", "rule": "r", "path": "p", "sha256": bad.sha256, "record": bad.meta, "loops": []}]))
    bare = cr.read_record(write_record(tmp_path / "bare", rows, meta=False))
    assert bare.meta == {} and bare.name == cr.rel(bare.path)


def test_a_record_with_another_busy_threshold_is_refused(tmp_path):
    """The rule and the readings mean busy as share >= 0.5; the CSV's busy column carries the record's own threshold,
    so a record that states another one is refused (one that states none is read, its threshold None)."""
    rows = [att("A", 1, share=0.45)]
    for thr in (0.4, 0.6, "0.5"):
        with pytest.raises(cr.SelectionError, match="busy threshold"):
            cr.read_record(write_record(tmp_path / f"t{thr}", rows, busy_share=thr))
        with pytest.raises(cr.SelectionError, match="busy threshold"):
            cr.exclusion_from(affected_csv=tmp_path / f"t{thr}" / "attempts.csv")
    assert cr.read_record(write_record(tmp_path / "none", rows, busy_share=None)).meta["busy_share_threshold"] is None
    assert cr.BUSY_SHARE == 0.5


def test_paths_and_the_command_line():
    assert cr.rel(cr.REPO_ROOT / "results" / "x.csv") == "results/x.csv"
    a = argparse.Namespace(exclude_loops=None, exclude_affected=cr.REPO_ROOT / "results" / "c" / "attempts.csv")
    assert cr.command_args(a) == " --exclude-affected results/c/attempts.csv"
    assert cr.command_args(argparse.Namespace(exclude_loops=None, exclude_affected=None)) == ""
    ap = argparse.ArgumentParser()
    cr.add_args(ap)
    ns = ap.parse_args(["--exclude-loops", "f.txt"])
    assert str(ns.exclude_loops) == "f.txt" and ns.exclude_affected is None


def test_the_rule_on_the_committed_record():
    """The rule on contention-20261012: the loops with at least 5 busy predict time-outs in summary.md's
    section 6 (pool-000-d1 at all three n, pool-003-d0 at n = 200 and 20,000, pool-003-d1 at n = 200), counted
    independently there; pool-007-d0-n20000 (0 of 7 busy) and pool-029-d0-n200 (1 of 9), the other 2 of the 8 loops
    the 2026-10-12 (evening) entry lists as most affected, are not."""
    p = cr.REPO_ROOT / "results" / "contention" / "contention-20261012" / "attempts.csv"
    rec = cr.read_record(p)
    assert rec.meta["csv_matches_meta"] is True and rec.meta["pilot_run"] == "pilot-luna-20261010"
    assert rec.meta["busy_share_threshold"] == 0.5
    aff = cr.affected_loops(rec.rows)

    def short(k: str) -> str:
        return k.removeprefix("pilot-").removesuffix("-F1-D1-K100-luna-flex")
    assert {short(k): v["busy_predict_timeouts"] for k, v in aff.items()} == {
        "pool-000-d1-n200": 9, "pool-000-d1-n2000": 8, "pool-000-d1-n20000": 11, "pool-003-d0-n200": 8,
        "pool-003-d0-n20000": 10, "pool-003-d1-n200": 8}
    every = {short(k): v for k, v in cr.affected_loops(rec.rows, 0).items()}
    assert (every["pool-007-d0-n20000"]["busy"], every["pool-007-d0-n20000"]["busy_predict_timeouts"]) == (7, 0)
    assert (every["pool-029-d0-n200"]["busy"], every["pool-029-d0-n200"]["busy_predict_timeouts"]) == (9, 1)
    ex = cr.exclusion_from(affected_csv=p)
    assert set(ex.only_run.values()) == {"pilot-luna-20261010"} and set(ex.only_run) == set(aff)
    meta = json.loads((p.parent / "meta.json").read_text(encoding="utf-8"))
    cls = cr.classes(rec.rows)
    assert len(rec.rows) == meta["summarise"]["attempts_rows"]
    assert sum(c == "busy" for c in cls.values()) == 115  # summary.md: 115 busy attempts
    assert sum(c == "unknown" for c in cls.values()) == 0 and len(cr.zero_exposure_keys(rec.rows)) == 3
