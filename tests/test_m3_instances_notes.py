"""analysis/m3_instances_notes.py: the descriptive notes written after the M3 draw (they decide nothing)."""

import json
from fractions import Fraction
from itertools import combinations

import pytest

from analysis import m3_instances as m3
from analysis import m3_instances_notes as nt

DRAWN = {"two_step": ["pool-004", "pool-002", "pool-006"], "one_step": ["pool-013", "pool-029", "pool-035"]}
FOUR = {"two_step": ["pool-004", "pool-002"], "one_step": ["pool-013", "pool-029"]}


def _committed():
    by = m3.strata(json.loads(m3.SOURCE.read_text(encoding="utf-8")))
    counts = nt.pilot_counts(json.loads(nt.PILOT.read_text(encoding="utf-8")))
    return by, counts


def _brute(by, drawn, rates):
    """A second count: every 6 (or 4) of the 12, kept when its stratum make-up matches the drawn set's."""
    where = {i: s for s, ids in by.items() for i in ids}
    k = {s: len(v) for s, v in drawn.items()}
    size = sum(k.values())
    mine = sum(rates[i] for v in drawn.values() for i in v) / size
    total = below = 0
    for c in combinations(sorted(where), size):
        if all(sum(where[i] == s for i in c) == k[s] for s in k):
            total += 1
            below += sum(rates[i] for i in c) / size <= mine
    return total, below


def test_pilot_counts_take_one_row_per_instance_of_the_variant():
    rows = [{"proposer_label": "luna-flex", "arm": "F1", "instance_id": "a", "improving": 1, "labelled": 10},
            {"proposer_label": "luna-flex", "arm": "F0", "instance_id": "a", "improving": 9, "labelled": 10},
            {"proposer_label": "other", "arm": "F1", "instance_id": "b", "improving": 9, "labelled": 10}]
    assert nt.pilot_counts({"quality": {"per_instance": rows}}) == {"a": (1, 10)}
    with pytest.raises(nt.Refused, match="two"):
        nt.pilot_counts({"quality": {"per_instance": rows[:1] * 2}})


def test_the_committed_pilot_rates():
    """The rates of decisions 2026-10-14 (night), item 4."""
    _, counts = _committed()
    rates = nt.pilot_rates(counts)
    assert {i: round(float(r), 3) for i, r in rates.items()} == {
        "pool-035": 0.280, "pool-008": 0.130, "pool-000": 0.120, "pool-029": 0.117, "pool-007": 0.112,
        "pool-010": 0.110, "pool-002": 0.100, "pool-003": 0.070, "pool-006": 0.070, "pool-009": 0.070,
        "pool-013": 0.060, "pool-004": 0.050}
    below = {i for i, r in rates.items() if r < nt.THRESHOLD}
    assert below == {"pool-003", "pool-004", "pool-006", "pool-009", "pool-013"}
    assert below & {i for v in DRAWN.values() for i in v} == {"pool-004", "pool-006", "pool-013"}


def test_standing_of_the_6_and_the_4_against_a_second_count():
    by, counts = _committed()
    rates = nt.pilot_rates(counts)
    st6, st4 = nt.standing(by, DRAWN, rates), nt.standing(by, FOUR, rates)
    assert (st6["draws"], st6["at_or_below"]) == _brute(by, DRAWN, rates) == (350, 161)
    assert (st4["draws"], st4["at_or_below"]) == _brute(by, FOUR, rates) == (210, 27)
    assert st6["mean"] == Fraction(203, 1800) and st6["share"] == Fraction(161, 350)


def test_standing_refuses_a_missing_rate():
    with pytest.raises(nt.Refused, match="no pilot rate"):
        nt.standing({"two_step": ["a", "b"]}, {"two_step": ["a"]}, {"a": Fraction(1, 2)})


def test_lean_words():
    assert nt.lean(Fraction(27, 210)) == "it leans towards low pilot rates"
    assert nt.lean(Fraction(161, 350)).startswith("it is not favourable")
    assert nt.lean(Fraction(6, 10)) == "it leans somewhat towards high pilot rates"
    assert nt.lean(Fraction(9, 10)) == "it leans towards high pilot rates"


def test_pass_multistep_is_not_the_measured_climb_type():
    import csv
    by, _ = _committed()
    with nt.CANDIDATES.open(encoding="utf-8") as f:
        ms = nt.multistep(list(csv.DictReader(f)), by)
    assert ms == {"pass_multistep": 6, "measured_two_step": 7, "admitted": 12, "differ": ["pool-009"]}


def test_the_committed_notes_match_a_fresh_computation():
    paths = sorted((m3.REPO / "results" / "m3-instances").glob("*/notes.json"))
    assert paths, "no committed m3-instances notes"
    by, counts = _committed()
    rates = nt.pilot_rates(counts)
    for p in paths:
        notes = json.loads(p.read_text(encoding="utf-8"))
        record = json.loads((p.parent / "meta.json").read_text(encoding="utf-8"))
        assert notes["pilot_counts"] == {i: {"improving": x, "labelled": n} for i, (x, n) in sorted(counts.items())}
        assert notes["drawn_below_10pct"] == sorted(i for i in record["instances"] if rates[i] < nt.THRESHOLD)
        for key, drawn in (("standing_6", record["drawn"]), ("standing_step5_4", record["if_descoping_step_5"]["drawn"])):
            draws, below = _brute(by, drawn, rates)
            assert (notes[key]["draws"], notes[key]["at_or_below"]) == (draws, below)
        assert notes["multistep"]["differ"] == ["pool-009"]
        assert nt.SECTION in (p.parent / "summary.md").read_text(encoding="utf-8")


def _fake_git(monkeypatch):
    monkeypatch.setattr(m3, "_git", lambda: {"git_commit": "x" * 40, "git_dirty": False})
    monkeypatch.setattr(nt, "_seed_commits", lambda: {"module": "a" * 40, "tests": "a" * 40})


def test_main_appends_one_labelled_section_after_the_draw(tmp_path, monkeypatch):
    monkeypatch.setattr(m3, "OUT", tmp_path / "out")
    _fake_git(monkeypatch)
    with pytest.raises(nt.Refused, match="no draw record"):
        nt.main(["--run-id", "r"])
    assert m3.main(["--run-id", "r"]) == 0
    before = (tmp_path / "out" / "r" / "summary.md").read_text(encoding="utf-8")
    meta_before = (tmp_path / "out" / "r" / "meta.json").read_bytes()
    assert nt.main(["--run-id", "r"]) == 0
    after = (tmp_path / "out" / "r" / "summary.md").read_text(encoding="utf-8")
    assert after.startswith(before) and after.count(nt.SECTION) == 1
    assert (tmp_path / "out" / "r" / "meta.json").read_bytes() == meta_before  # the draw record is untouched
    added = after[len(before):]
    for s in ("pool-004 (0.050), pool-013 (0.060), pool-006 (0.070)", "161 (46%)", "27 (13%)",
              "committed together in `aaaaaaaaaaaa`", "differ on pool-009"):
        assert s in added
    notes = json.loads((tmp_path / "out" / "r" / "notes.json").read_text(encoding="utf-8"))
    assert notes["drawn_below_10pct"] == ["pool-004", "pool-006", "pool-013"]
    assert notes["standing_6"]["at_or_below"] == 161 and notes["standing_step5_4"]["at_or_below"] == 27
    assert notes["descriptive"] is True
    with pytest.raises(nt.Refused, match="already has its notes"):
        nt.main(["--run-id", "r"])
