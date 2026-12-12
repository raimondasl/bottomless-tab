"""analysis/leftover_contention.py on synthetic fixtures only (the researcher's answer 9, 2026-11-01: tested now, run on
the real records only after B6): share bands, ratios from whole rows within one attempt third and from reference cells
of 20 rows or more (item 21.1), F0/F3's train fields only (12(a)) and its train ratio by stage (item 20), the starter
records skipped, Occam's empty sessions skipped (11(a)), the reset windows and their edges (item 21.2) with the
comparison within loop and third (each cell's medians, summarised over cells) and how rows reach its cells, main()'s
output and its ``--out`` rules (a ':' past the drive refused among them), and the stops (13(a), 19, the end-event check
at whole seconds and the F0/F3 session through the update among them), none of which prints a count or a path."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis import leftover_contention as lc
from harness import rules

UTC = timezone.utc
EDIT = "m2-f1-grid/scm-a-d{draw}-n{n}-F1-D1-K100-glm/a{a}"


def t(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


def iso(x: datetime) -> str:
    return x.isoformat().replace("+00:00", "Z")


def when(r: dict, key: str = "utc") -> datetime:
    return t(r[key][:-1])


def unit(at: datetime, *, fit=100.0, predict=50.0, status="ok", kind=None, edit=None, pf=0.3) -> dict:
    return {"kind": "reproduce", "edit": edit or EDIT.format(draw=0, n=100, a=1), "utc": iso(at), "stage": "validation",
            "status": status, "failure_kind": kind, "seconds": {"fit": fit, "predict": predict}, "predict_fraction": pf}


def attempt(at: datetime, *, train=80.0, status="valid", kind=None, stage=None, failed_at=None, a=None,
            proposer_kind="llm", **extra) -> dict:
    """An F0/F3 record; ``a`` None is numbered in its loop by ``make_repo``, and ``_loop`` names its loop folder."""
    return {"committed_utc": iso(at), "instance_id": "scm-a", "n_val": 100, "arm": "F0", "a": a,
            "proposer_kind": proposer_kind, "status": status, "failure_stage": stage, "failure_kind": kind,
            "failed_at": failed_at, "train_seconds": train, **extra}


def timeout(at: datetime) -> dict:
    return attempt(at, status="failed", kind="train_timeout", stage="train", train=900.0)


# Occam: two sessions before the 285H's restart (2026-10-30 13:35:18) and one after; F0/F3: two sessions, the second
# across Claude's update (from 23:19) and restart (2026-10-31 23:23:27).
OCCAM_SESSIONS = [("2026-10-30T06:00:00", "2026-10-30T09:00:00"), ("2026-10-30T09:30:00", "2026-10-30T13:30:00"),
                  ("2026-10-30T14:00:00", "2026-10-30T18:00:00")]
F0F3_SESSIONS = [("2026-10-31T08:00:00", "2026-10-31T12:00:00"), ("2026-10-31T20:00:00", "2026-11-01T03:00:00")]
ENDS = [t("2026-10-30T13:35:18"), t("2026-10-31T23:23:27")]
STRAYS = [{"kill": t("2026-10-30T07:00:00")}, {"kill": t("2026-10-30T10:00:00")}, {"kill": t("2026-10-31T21:00:00")}]
WITHIN = "  after over before, median over median within each loop and attempt third (median/p90 over those cells): "


def spread(t0: str, t1: str, k: int) -> list[datetime]:
    a, b = t(t0), t(t1)
    return [a + (b - a) * (i + 0.5) / k for i in range(k)]


def make_repo(root: Path, occam: list[list[dict]] | None = None, f0f3: list[list[dict]] | None = None, *,
              occam_sessions=OCCAM_SESSIONS, f0f3_sessions=F0F3_SESSIONS) -> Path:
    """A results/ tree with the given rows per session (default: 53 units or attempts in each session). F0/F3's rows
    go to one loop per session (``loop-<session>``) unless a row names its ``_loop``; a row with no ``a`` is numbered
    in its loop's order from 1. A session whose end is None has no recorded end (a hard kill)."""
    if occam is None:
        occam = [[unit(x) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    if f0f3 is None:
        f0f3 = [[attempt(x) for x in spread(a, b, 53)] for a, b in F0F3_SESSIONS]
    g = root / "results" / "raw" / "gates" / "m2-occam"
    g.mkdir(parents=True)
    (g / "meta.json").write_text(json.dumps({"sessions": [
        {"started_utc": iso(t(a)), **({"finished_utc": iso(t(b))} if b else {})} for a, b in occam_sessions]}),
        encoding="utf-8")
    (g / "units.jsonl").write_text("".join(json.dumps(r) + "\n" for s in occam for r in s), encoding="utf-8")
    loops = defaultdict(list)
    for i, s in enumerate(f0f3):
        for r in s:
            r = dict(r)
            loops[r.pop("_loop", f"loop-{i + 1}")].append(r)
    for name, rows in loops.items():
        nxt = 1
        for r in rows:
            if r["a"] is None:
                r["a"], nxt = nxt, nxt + 1
        lp = root / "results" / "raw" / "loops" / "m2-f0f3" / "loops" / name
        lp.mkdir(parents=True)
        (lp / "proposals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    sj = root / "results" / "loops" / "m2-f0f3"
    sj.mkdir(parents=True)
    sj.joinpath("sessions.jsonl").write_text("".join(
        json.dumps({"type": k, "utc": iso(t(x))}) + "\n" for a, b in f0f3_sessions for k, x in (("start", a),
                                                                                            ("exit", b)) if x),
        encoding="utf-8")
    return root


def no_real_reads(monkeypatch) -> None:
    """main() must stop before it reads a record: the leftover monitors' record and transcripts refuse to be read."""
    def refuse(*_a, **_k):
        raise AssertionError("a real record or transcript would be read")

    monkeypatch.setattr(lc.lm, "recorded_reads", refuse)
    monkeypatch.setattr(lc.lm, "leftovers", refuse)


def strays() -> list[dict]:
    return [dict(s) for s in STRAYS]


def stop_message(repo: Path, leftovers=None, ends=None) -> str:
    with pytest.raises(SystemExit) as e:
        lc.check(repo, strays() if leftovers is None else leftovers, ENDS if ends is None else ends)
    return str(e.value)


def part(text: str, run: str) -> list[str]:
    """The output lines of one run."""
    return text.split(f"== {run}")[1].split("\n== ")[0].splitlines()


def test_share_bands_hold_their_lower_bound():
    assert [lc._share(x) for x in (0, 0.004, 0.01, 0.0199, 0.02, 0.05, 0.0999, 0.10, 0.5)] == [
        "0", "under 1%", "1-2%", "1-2%", "2-5%", "5-10%", "5-10%", "10% or more", "10% or more"]


def test_attempt_thirds_and_their_edges():
    assert lc.MAX_ATTEMPTS == 150 and lc.THIRD == 50
    assert [lc.third("m2-f0f3", a) for a in (1, 50, 51, 100, 101, 150)] == [1, 1, 2, 2, 3, 3]
    for a in (0, 151, None, True, 2.5, "7"):
        with pytest.raises(SystemExit) as e:
            lc.third("m2-f0f3", a)
        assert str(e.value) == ("m2-f0f3: an attempt index is missing or outside 1-150 (no index, count, path or loop "
                                "is printed)")


def test_the_cap_is_the_configs_150_attempts():
    root = Path(lc.__file__).resolve().parents[1] / "harness" / "configs"
    for name in ("m2-f1-grid.json", "m2-f0f3.json"):
        cfg = json.loads((root / name).read_text(encoding="utf-8"))
        assert cfg["max_attempts"] == lc.MAX_ATTEMPTS and "a 150-attempt cap" in cfg["comment"]


def test_an_attempt_index_outside_the_cap_is_a_stop(tmp_path):
    f0f3 = [[attempt(x) for x in spread(a, b, 53)] for a, b in F0F3_SESSIONS]
    f0f3[1][5] = attempt(when(f0f3[1][5], "committed_utc"), a=151)
    msg = stop_message(make_repo(tmp_path / "f", f0f3=f0f3))
    assert msg.startswith("m2-f0f3: an attempt index is missing or outside 1-150") and "151" not in msg
    occam = [[unit(x) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    occam[2][7] = unit(when(occam[2][7]), edit=EDIT.format(draw=3, n=200, a="0000"))
    msg = stop_message(make_repo(tmp_path / "o", occam=occam))
    assert msg.startswith("m2-occam: an attempt index is missing or outside 1-150") and "d3" not in msg


def test_ratios_use_only_rows_that_did_not_fail():
    # the N100's fixture: 118 quick train_error rows beside 40 normal fits moved a fit median from 1.00 to 0.01
    cell = ("scm-a", "100", "validation")
    rows = ([{"cell": cell, "third": 1, "ok": True, "seconds": {"fit": 100.0}} for _ in range(40)]
            + [{"cell": cell, "third": 1, "ok": False, "seconds": {"fit": 0.5}} for _ in range(118)])
    lc.ratios(rows)
    assert all(r["ratio"] == {"fit": 1.0} for r in rows[:40])
    assert all(r["ratio"] == {} for r in rows[40:])


def test_ratios_are_within_one_third_and_need_a_reference_cell_of_20_rows():
    cell = ("scm-a", "100", "validation")
    rows = ([{"cell": cell, "third": 1, "ok": True, "seconds": {"fit": 100.0}} for _ in range(20)]
            + [{"cell": cell, "third": 2, "ok": True, "seconds": {"fit": 200.0}} for _ in range(20)]
            + [{"cell": cell, "third": 3, "ok": True, "seconds": {"fit": 300.0}} for _ in range(19)])
    lc.ratios(rows)
    assert all(r["ratio"] == {"fit": 1.0} for r in rows[:40])  # pooled over thirds, 100 and 200 would give 0.67, 1.33
    assert all(r["ratio"] == {} for r in rows[40:])  # 19 rows: no reference cell (MIN_GROUP)


def test_rows_carry_their_loop_and_third(tmp_path):
    # Occam: the loop is the edit path's whole loop id (draw included) and the third its a####; F0/F3: the loop is the
    # folder's name and the third its index a (the adversarial review: no test checked this wiring)
    x = t("2026-10-30T07:00:00")
    occam = [[unit(x, edit=EDIT.format(draw=d, n=200, a=a)) for d in (3, 4) for a in ("0010", "0060", "0150")], [], []]
    y = t("2026-10-31T09:00:00")
    f0f3 = [[attempt(y, a=a, _loop=f"loop-{c}") for c in "pq" for a in (10, 60, 101)], []]
    raw = make_repo(tmp_path, occam=occam, f0f3=f0f3) / "results" / "raw"
    assert [(r["loop"], r["cell"], r["third"]) for r in lc.occam_units(raw)] == [
        (f"scm-a-d{d}-n200-F1-D1-K100-glm", ("scm-a", "200", "validation"), k) for d in (3, 4) for k in (1, 2, 3)]
    assert [(r["loop"], r["cell"], r["third"]) for r in lc.f0f3_attempts(raw)] == [
        (f"loop-{c}", ("scm-a", 100, "F0"), k) for c in "pq" for k in (1, 2, 3)]


def test_occam_bins_keep_the_thirds_apart(tmp_path):
    # session 2 alternates edits a0010 (third 1, 100 s) and a0060 (third 2, 200 s) of one loop: each third is its own
    # cell, so every ratio is 1.00; with the thirds pooled, the a0060 rows would read 2.00 and the bins 1.50/2.00
    s2 = [unit(x, fit=200.0 if i % 2 else 100.0, edit=EDIT.format(draw=0, n=100, a="0060" if i % 2 else "0010"))
          for i, x in enumerate(spread(*OCCAM_SESSIONS[1], 53))]
    occam = [[unit(x) for x in spread(*OCCAM_SESSIONS[0], 53)], s2, [unit(x) for x in spread(*OCCAM_SESSIONS[2], 53)]]
    lines = part("\n".join(lc.check(make_repo(tmp_path, occam=occam), strays(), ENDS)), "m2-occam")
    rest = ": fit 1.00/1.00; predict 1.00/1.00; time-outs 0; headroom 0; predict share of limit 0.30/0.30"
    assert "  session  2 h 0-2  leftovers 1-2" + rest in lines
    assert "  session  2 h 2-4  leftovers 2-2" + rest in lines


def test_check_writes_bands_and_medians_only(tmp_path):
    occam = [[unit(x) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    occam[1][:3] = [unit(when(r), status="failed", kind="predict_timeout", predict=600.0) for r in occam[1][:3]]
    text = "\n".join(lc.check(make_repo(tmp_path, occam=occam), strays(), ENDS))
    assert "== m2-occam" in text and "== m2-f0f3" in text
    assert "159" not in text and "53" not in text  # no unit or attempt count
    # the 3 time-outs fall in session 2's first 2-hour bin and in the 1-9 band, and both shares are given as bands
    assert "session  2 h 0-2  leftovers 1-2: fit 1.00/1.00; predict 1.00/1.00; time-outs 10% or more;" in text
    assert "  1-9: fit 1.00/1.00; predict 1.00/1.00; time-outs 2-5%;" in text
    labels = {"0", "under 1%", "1-2%", "2-5%", "5-10%", "10% or more"}
    assert set(re.findall(r"(?:time-outs|headroom) ([^;\n]*)", text)) <= labels
    assert "skipped" not in text
    assert "loop-" not in text and "scm-a" not in text  # no loop id or cell


def test_f0f3_reads_train_fields_only(tmp_path):
    # predict seconds missing everywhere and every attempt of session 2 failed at stage-B completion: neither stops
    # the check, and a predict time-out is not counted (12(a))
    f0f3 = [[attempt(x) for x in spread(a, b, 53)] for a, b in F0F3_SESSIONS]
    f0f3[1][:30] = [attempt(when(r, "committed_utc"), status="failed", kind="predict_timeout", stage="predict",
                            failed_at="completion") for r in f0f3[1][:30]]
    rows = lc.f0f3_attempts(make_repo(tmp_path, f0f3=f0f3) / "results" / "raw")
    assert all(set(r["seconds"]) == {"train"} for r in rows)
    assert not any(r["timeout"] for r in rows)
    text = "\n".join(lc.check(tmp_path, strays(), ENDS))
    f0f3_part = text.split("== m2-f0f3")[1]
    assert "predict" not in f0f3_part and "train time-outs 0" in f0f3_part


def test_f0f3_train_ratio_reads_every_attempt_whose_training_finished(tmp_path):
    # item 20: valid, or failed at the predict or cv stage, chosen by failure_stage only; failed_at and the
    # score-linked fields are never read
    x = t("2026-10-31T09:00:00")
    cases = [(attempt(x), True),
             (attempt(x, status="failed", kind="impure", stage="predict"), True),
             (attempt(x, status="failed", kind="predict_timeout", stage="predict", failed_at="completion"), True),
             (attempt(x, status="failed", kind="predict_error", stage="predict", would_accept=True, V_ll=0.1), True),
             (attempt(x, status="failed", kind="cv_timeout", stage="cv"), True),
             (timeout(x), False),
             (attempt(x, status="failed", kind="train_error", stage="train", failed_at="completion", train=1.0), False),
             (attempt(x, status="failed", kind="no_code", stage="reply", train=None), False)]
    rows = lc.f0f3_attempts(make_repo(tmp_path, f0f3=[[r for r, _ in cases], []]) / "results" / "raw")
    assert [r["ok"] for r in rows] == [ok for _, ok in cases]
    assert [r["timeout"] for r in rows] == [False] * 5 + [True, False, False]


def test_f0f3_counts_train_timeouts(tmp_path):
    f0f3 = [[attempt(x) for x in spread(a, b, 53)] for a, b in F0F3_SESSIONS]
    f0f3[0][0] = timeout(when(f0f3[0][0], "committed_utc"))
    text = "\n".join(lc.check(make_repo(tmp_path, f0f3=f0f3), strays(), ENDS))
    assert "train time-outs 1-2%" in text.split("== m2-f0f3")[1]


def test_starter_records_are_skipped(tmp_path):
    # the N100's review: 3 starter rows beside a 20-attempt bin moved its time-out band from 5-10% to 2-5%
    first = [attempt(x, _loop="loop-1a") for x in spread("2026-10-31T08:00:00", "2026-10-31T10:00:00", 20)]
    first[4] = timeout(when(first[4], "committed_utc")) | {"_loop": "loop-1a"}
    s0 = t("2026-10-31T08:00:00")
    starters = [attempt(s0, a=0, proposer_kind="starter", train=None, _loop="loop-1a"),
                attempt(s0, a=0, train=None, _loop="loop-1b"),  # skipped by its index
                attempt(s0, a=999, proposer_kind="c2-base", train=None, _loop="loop-1c")]  # by its kind (999: a stop)
    f0f3 = [starters + first, [attempt(x) for x in spread(*F0F3_SESSIONS[1], 53)]]
    rows = lc.f0f3_attempts(make_repo(tmp_path, f0f3=f0f3) / "results" / "raw")
    assert len(rows) == 20 + 53
    text = "\n".join(lc.check(tmp_path, strays(), ENDS))
    assert "  session  1 h 0-2  leftovers 0-0: train few; train time-outs 5-10%" in part(text, "m2-f0f3")


def test_occam_session_with_no_units_is_skipped(tmp_path):
    occam = [[unit(x) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    occam[1] = []
    text = "\n".join(lc.check(make_repo(tmp_path, occam=occam), strays(), ENDS))
    assert "-- sessions with no reproduction units, skipped: 2" in text


def test_most_occam_sessions_empty_is_a_stop(tmp_path):
    occam = [[unit(x) for x in spread(*OCCAM_SESSIONS[0], 53)], [], []]
    msg = stop_message(make_repo(tmp_path, occam=occam))
    assert msg == "m2-occam: most of its sessions have no reproduction units (none is named, and no count is printed)"


def test_f0f3_session_with_no_attempts_is_a_stop(tmp_path):
    # item 19: an empty F0/F3 session is a stop, and one holding only its loops' starter records is empty
    msg = "m2-f0f3: a session has no attempts (none is named, and no count is printed)"
    first = [attempt(x) for x in spread(*F0F3_SESSIONS[0], 53)]
    assert stop_message(make_repo(tmp_path / "a", f0f3=[first, []])) == msg
    starters = [attempt(t("2026-10-31T20:00:00"), a=0, proposer_kind="starter", train=None, _loop=f"loop-2{c}")
                for c in "abc"]
    assert stop_message(make_repo(tmp_path / "b", f0f3=[first, starters])) == msg


def test_no_unit_beside_a_leftover_is_a_stop(tmp_path):
    msg = stop_message(make_repo(tmp_path), leftovers=[])
    assert msg.startswith("m2-occam: none of its reproduction units falls at a time with a leftover")


def test_no_attempt_beside_a_leftover_is_f0f3s_own_stop(tmp_path):
    # Occam's units overlap the Oct 30 leftovers, so the stop reached is F0/F3's own (13(a))
    msg = stop_message(make_repo(tmp_path), leftovers=[s for s in strays() if s["kill"] < ENDS[0]])
    assert msg == ("m2-f0f3: none of its attempts falls at a time with a leftover (check --transcript and --inputs; "
                   "no count is printed)")


def test_end_events_must_hold_both_reset_times(tmp_path):
    repo = make_repo(tmp_path)
    msg = "the inputs' end events don't hold both reset times (check --inputs; no count, time or path is printed)"
    for ends in ([ENDS[0]], [ENDS[1]], [], [ENDS[0], ENDS[1] + timedelta(seconds=1)]):
        assert stop_message(repo, ends=ends) == msg
    assert lc.check(repo, strays(), sorted(ENDS + [t("2026-10-29T00:00:00")]))  # other end events are fine


def test_end_events_match_the_reset_times_at_whole_seconds(tmp_path):
    # the N100's review of #154: an end event recorded with a fraction of a second at a reset's second (23:23:27.412)
    # is that reset's, and the output is the same as with whole seconds; an end event in another second is not
    repo = make_repo(tmp_path)
    frac = [ENDS[0] + timedelta(microseconds=412000), ENDS[1] + timedelta(microseconds=999999)]
    lc.check_resets(frac)
    assert lc.check(repo, strays(), frac) == lc.check(repo, strays(), ENDS)
    msg = "the inputs' end events don't hold both reset times (check --inputs; no count, time or path is printed)"
    for ends in ([frac[0], ENDS[1] + timedelta(seconds=1, microseconds=412000)], [frac[0]], [frac[1]],
                 [ENDS[0] - timedelta(microseconds=1), frac[1]]):
        assert stop_message(repo, ends=ends) == msg


def test_an_edit_path_that_does_not_parse_is_a_stop(tmp_path):
    occam = [[unit(x) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    occam[2][7] = unit(when(occam[2][7]), edit="secret/unparsable-path")
    msg = stop_message(make_repo(tmp_path, occam=occam))
    assert "secret" not in msg and "doesn't parse" in msg


def test_missing_seconds_is_a_stop(tmp_path):
    occam = [[unit(x, fit=None) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    msg = stop_message(make_repo(tmp_path, occam=occam))
    assert msg == "m2-occam: fit seconds are missing from most of its reproduction units that should have them (no " \
                  "count is printed)"


def test_open_sessions_end_at_the_next_start(tmp_path):
    raw = tmp_path / "results" / "raw" / "gates" / "m2-occam"
    raw.mkdir(parents=True)
    raw.joinpath("meta.json").write_text(json.dumps({"sessions": [
        {"started_utc": "2026-10-30T06:00:00Z"}, {"started_utc": "2026-10-30T09:00:00Z",
                                                  "finished_utc": "2026-10-30T10:00:00Z"}]}), encoding="utf-8")
    assert lc.occam_sessions(tmp_path / "results" / "raw") == [
        (t("2026-10-30T06:00:00"), t("2026-10-30T09:00:00")), (t("2026-10-30T09:00:00"), t("2026-10-30T10:00:00"))]
    sj = tmp_path / "results" / "loops" / "m2-f0f3"
    sj.mkdir(parents=True)
    sj.joinpath("sessions.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
        {"type": "start", "utc": "2026-10-31T08:00:00Z"}, {"type": "start", "utc": "2026-10-31T09:00:00Z"},
        {"type": "exit", "utc": "2026-10-31T10:00:00Z"})), encoding="utf-8")
    assert lc.loop_sessions(tmp_path, "m2-f0f3") == [
        (t("2026-10-31T08:00:00"), t("2026-10-31T09:00:00")), (t("2026-10-31T09:00:00"), t("2026-10-31T10:00:00"))]


def test_reset_windows_and_their_rules():
    occ = [(t(a), t(b)) for a, b in OCCAM_SESSIONS]
    after = (t("2026-10-30T14:00:00"), t("2026-10-30T17:00:00"))
    assert lc.reset_windows("m2-occam", occ) == {"before": (t("2026-10-30T10:30:00"), t("2026-10-30T13:30:00")),
                                                 "after": after}
    # the N100's nit: session 2 hard-killed by the restart ends at session 3's start, so "before" ends at the restart,
    # and "after" still starts at session 3's start, not at the restart
    killed = [occ[0], (occ[1][0], occ[2][0]), occ[2]]
    assert lc.reset_windows("m2-occam", killed) == {"before": (t("2026-10-30T10:35:18"), t("2026-10-30T13:35:18")),
                                                    "after": after}
    with pytest.raises(SystemExit) as e:
        lc.reset_windows("m2-occam", occ[:2])
    assert str(e.value).startswith("m2-occam: no session starts before its reset, or none at or after it")
    # F0/F3: "before" ends when Claude's update began, "after" starts 10 minutes after its restart, at fixed times not
    # clipped to the session; but one session must run through the update, the restart and the 10 minutes after
    f0f3 = {"before": (t("2026-10-31T20:19:00"), t("2026-10-31T23:19:00")),
            "after": (t("2026-10-31T23:33:27"), t("2026-11-01T02:33:27"))}
    s1 = (t(F0F3_SESSIONS[0][0]), t(F0F3_SESSIONS[0][1]))
    for through in ((t("2026-10-31T20:00:00"), t("2026-11-01T03:00:00")),  # the fixture's session 2
                    (t("2026-10-31T23:19:00"), t("2026-10-31T23:33:27")),  # exactly the gap: windows reach past it
                    (t("2026-10-31T22:00:00"), None)):  # no end yet
        assert lc.reset_windows("m2-f0f3", [s1, through]) == f0f3
    msg = "m2-f0f3: no session runs through Claude's update and restart (check its sessions.jsonl; no count, time or " \
          "path is printed)"
    for short in ([], [s1], [s1, (t("2026-10-31T20:00:00"), t("2026-10-31T23:33:26"))],
                  [s1, (t("2026-10-31T23:19:01"), t("2026-11-01T03:00:00"))],
                  [s1, (t("2026-10-31T20:00:00"), t("2026-10-31T23:20:00")),  # one session to the update's middle,
                   (t("2026-10-31T23:25:00"), t("2026-11-01T03:00:00"))]):  # the next from after the restart
        with pytest.raises(SystemExit) as e:
            lc.reset_windows("m2-f0f3", short)
        assert str(e.value) == msg
    assert lc.update_gap("m2-f0f3") == (t("2026-10-31T23:19:00"), t("2026-10-31T23:33:27"))
    assert lc.update_gap("m2-occam") is None  # Occam's table is never marked


def test_f0f3_needs_a_session_through_the_update(tmp_path):
    # the adversarial review: a stale sessions.jsonl whose session 2 ends at 22:00 stops the check (at 1df6d16 it
    # stopped on an exception of its own; the fixed windows alone would pass it)
    sessions = [F0F3_SESSIONS[0], ("2026-10-31T18:00:00", "2026-10-31T22:00:00")]
    f0f3 = [[attempt(x) for x in spread(a, b, 53)] for a, b in sessions]
    assert stop_message(make_repo(tmp_path, f0f3=f0f3, f0f3_sessions=sessions)) == (
        "m2-f0f3: no session runs through Claude's update and restart (check its sessions.jsonl; no count, time or "
        "path is printed)")


def test_occam_reset_lines_and_their_edges(tmp_path):
    # a time-out at each edge: at the window's start it counts (1 of 21: 2-5%), at its end it doesn't (2 of 22: 5-10%)
    s2 = ([unit(t("2026-10-30T10:30:00"), status="failed", kind="predict_timeout")]
          + [unit(x) for x in spread("2026-10-30T10:30:00", "2026-10-30T13:30:00", 20)]
          + [unit(t("2026-10-30T13:30:00"), status="failed", kind="predict_timeout")])
    s3 = ([unit(t("2026-10-30T14:00:00"), status="failed", kind="predict_timeout")]
          + [unit(x, fit=150.0) for x in spread("2026-10-30T14:00:00", "2026-10-30T17:00:00", 20)]
          + [unit(t("2026-10-30T17:00:00"), status="failed", kind="predict_timeout")])
    occam = [[unit(x) for x in spread(*OCCAM_SESSIONS[0], 30)], s2, s3]
    lines = part("\n".join(lc.check(make_repo(tmp_path, occam=occam), strays(), ENDS)), "m2-occam")
    assert "-- per session and 2-hour bin since the session's start (the leftover count's range at the reproduction " \
           "units' times in the bin)" in lines
    assert not any(" *:" in x or "* marks" in x for x in lines)
    i = lines.index("-- the reset at 2026-10-30T13:35:18Z (the 285H's restart): the 3 hours of reproduction units "
                    "before it (to 2026-10-30 13:30, the end of the last session before it) and after it (from "
                    "2026-10-30 14:00, the start of the first session at or after it); the leftover range is over the "
                    "window's time, reproduction units or not")
    assert lines[i + 1:i + 4] == [
        "  before (leftovers 2-2): fit 1.00/1.00; predict 1.00/1.00; time-outs 2-5%; headroom 0; predict share of "
        "limit 0.30/0.30",
        "  after (leftovers 0-0): fit 1.50/1.50; predict 1.00/1.00; time-outs 2-5%; headroom 0; predict share of "
        "limit 0.30/0.30",
        WITHIN + "fit few; predict few"]  # one (loop, third) cell, under MIN_GROUP cells: few


def test_occam_reset_header_after_a_hard_kill(tmp_path):
    # session 2 has no recorded end, so it ends at session 3's start: "before" ends at the restart, and the header
    # names the restart as its edge, not a session's end
    sessions = [OCCAM_SESSIONS[0], (OCCAM_SESSIONS[1][0], None), OCCAM_SESSIONS[2]]
    lines = part("\n".join(lc.check(make_repo(tmp_path, occam_sessions=sessions), strays(), ENDS)), "m2-occam")
    i = lines.index("-- the reset at 2026-10-30T13:35:18Z (the 285H's restart): the 3 hours of reproduction units "
                    "before it (to 2026-10-30 13:35, the restart itself, as the last session before it has no recorded "
                    "end before it) and after it (from 2026-10-30 14:00, the start of the first session at or after "
                    "it); the leftover range is over the window's time, reproduction units or not")
    assert lines[i + 1] == ("  before (leftovers 2-2): fit 1.00/1.00; predict 1.00/1.00; time-outs 0; headroom 0; "
                            "predict share of limit 0.30/0.30")


def test_f0f3_reset_lines_their_edges_and_the_marked_bin(tmp_path):
    s2 = ([timeout(t("2026-10-31T20:19:00"))]
          + [attempt(x) for x in spread("2026-10-31T20:19:00", "2026-10-31T23:19:00", 20)]
          + [timeout(t(x)) for x in ("2026-10-31T23:19:00", "2026-10-31T23:20:00", "2026-10-31T23:25:00",
                                     "2026-10-31T23:30:00", "2026-10-31T23:33:27")]
          + [attempt(x, train=100.0) for x in spread("2026-10-31T23:33:27", "2026-11-01T02:33:27", 20)]
          + [timeout(t("2026-11-01T02:33:27"))])
    f0f3 = [[attempt(x) for x in spread(*F0F3_SESSIONS[0], 25)], s2]
    lines = part("\n".join(lc.check(make_repo(tmp_path, f0f3=f0f3), strays(), ENDS)), "m2-f0f3")
    assert "-- per session and 2-hour bin since the session's start (the leftover count's range at the attempts' " \
           "times in the bin); * marks a bin holding 2026-10-31 23:19-23:33 UTC, Claude's update, its restart and " \
           "the 10 minutes after, whose attempts are in neither reset window but are in the bands below" in lines
    assert [x for x in lines if " *:" in x] == ["  session  2 h 2-4  leftovers 0-1 *: few"]
    i = lines.index("-- the reset at 2026-10-31T23:23:27Z (Claude's restart): the 3 hours of attempts before it (to "
                    "2026-10-31 23:19, the start of Claude's update) and after it (from 2026-10-31 23:33, 10 minutes "
                    "after the restart); the leftover range is over the window's time, attempts or not")
    # the time-outs at 23:19, in the gap and at 02:33:27 are in neither window; the ones at 20:19 and 23:33:27 are
    assert lines[i + 1:i + 4] == ["  before (leftovers 0-1): train 1.00/1.00; train time-outs 2-5%",
                                  "  after (leftovers 0-0): train 1.25/1.25; train time-outs 2-5%",
                                  WITHIN + "train few"]  # one loop, so one cell


def test_gap_attempts_are_in_the_bands_not_the_windows(tmp_path):
    # the adversarial review's case: 30 train time-outs between 23:23:30 and 23:33:00 (after the restart, in the 10
    # minutes) are in neither reset window, but they are in the 0 band, as the docstring and the mark's header say
    s2 = [attempt(x) for x in spread(*F0F3_SESSIONS[1], 53)] + [timeout(x) for x in spread("2026-10-31T23:23:30",
                                                                                         "2026-10-31T23:33:00", 30)]
    f0f3 = [[attempt(x) for x in spread(*F0F3_SESSIONS[0], 53)], s2]
    lines = part("\n".join(lc.check(make_repo(tmp_path, f0f3=f0f3), strays(), ENDS)), "m2-f0f3")
    assert "  0-0: train 1.00/1.00; train time-outs 10% or more" in lines
    assert "  before (leftovers 0-1): train 1.00/1.00; train time-outs 0" in lines
    assert "  after (leftovers 0-0): train 1.00/1.00; train time-outs 0" in lines


def test_within_loop_and_third():
    # item 21.1: each (loop, cell, third, stage) compares its medians after and before; the line summarises the cells
    b0, a0 = t("2026-10-31T20:00:00"), t("2026-10-31T23:40:00")
    win = {"before": (b0, b0 + timedelta(hours=3)), "after": (a0, a0 + timedelta(hours=3))}

    def rows(loop, third, sec, at, k=20, ok=True):
        secs = sec if isinstance(sec, list) else [sec] * k
        return [{"t": at + timedelta(minutes=i), "loop": loop, "third": third, "cell": ("scm-a", 100, "F0"), "ok": ok,
                 "seconds": {"train": s}} for i, s in enumerate(secs)]

    def cells(n):  # n cells of 20 whole rows on each side, after at 1.5x in odd loops
        return [r for c in range(n) for r in rows(f"L{c}", 1, 100.0, b0) + rows(f"L{c}", 1, 150.0 if c % 2 else 100.0,
                                                                                  a0)]

    # each cell weighs the same: 10 at 1.00 and 10 at 1.50 give a median of 1.25 and a p90 of 1.50
    assert lc.within(cells(20), win, ("train",)) == "train 1.25/1.50"
    # a cell's after side is its median: 11 rows at 100 s and 9 at 1000 s read 1.00, not nine rows of 10.00
    mixed = cells(20)[:-20] + rows("L19", 1, [100.0] * 11 + [1000.0] * 9, a0)
    assert lc.within(mixed, win, ("train",)) == "train 1.00/1.50"
    # none of these is a cell with a ratio, so the line doesn't move
    others = (rows("S", 1, 100.0, b0) + rows("S", 1, 900.0, a0, k=19)  # 19 whole rows after: few
              + rows("R", 1, 100.0, b0, k=19) + rows("R", 1, 900.0, a0)  # 19 before: no reference cell (MIN_GROUP)
              + rows("Q", 1, 4.0, b0) + rows("Q", 1, 40.0, a0)  # a median before of 5 s or less
              + rows("F", 1, 100.0, b0) + rows("F", 1, 900.0, a0, ok=False)  # failed rows after: no whole row
              + rows("L0", 2, 900.0, a0)  # loop L0's third 2 has no "before"
              + rows("L1", 1, 900.0, b0 + timedelta(hours=3)))  # between the windows: in neither
    assert lc.within(cells(20) + others, win, ("train",)) == "train 1.25/1.50"
    assert lc.within(cells(19) + others, win, ("train",)) == "train few"  # 19 cells: under MIN_GROUP
    # the review's case: 20 cells with one row after each are all few, though the rows after number 20
    one = [r for c in range(20) for r in rows(f"L{c}", 1, 100.0, b0) + rows(f"L{c}", 1, 100.0 + 10 * c, a0, k=1)]
    assert lc.within(one, win, ("train",)) == "train few"


def test_within_windows_hold_their_start_and_not_their_end():
    # each window is [start, end): rows exactly at a start count, rows exactly at an end don't
    b0, a0 = t("2026-10-31T20:19:00"), t("2026-10-31T23:33:27")
    b1, a1 = b0 + timedelta(hours=3), a0 + timedelta(hours=3)
    win = {"before": (b0, b1), "after": (a0, a1)}

    def at(loop, when, sec, k):
        return [{"t": when, "loop": loop, "third": 1, "cell": ("scm-a", 100, "F0"), "ok": True,
                 "seconds": {"train": sec}} for _ in range(k)]

    def cells(extra):  # 20 cells of 20 rows at 100 s inside each window, plus 21 rows per cell at ``extra``
        return [r for c in range(20) for r in at(f"L{c}", b0 + timedelta(minutes=1), 100.0, 20)
                + at(f"L{c}", a0 + timedelta(minutes=1), 100.0, 20) + extra(f"L{c}")]

    assert lc.within(cells(lambda lo: []), win, ("train",)) == "train 1.00/1.00"
    assert lc.within(cells(lambda lo: at(lo, a1, 1000.0, 21)), win, ("train",)) == "train 1.00/1.00"
    assert lc.within(cells(lambda lo: at(lo, b1, 1000.0, 21)), win, ("train",)) == "train 1.00/1.00"
    assert lc.within(cells(lambda lo: at(lo, a0, 300.0, 21)), win, ("train",)) == "train 3.00/3.00"
    assert lc.within(cells(lambda lo: at(lo, b0, 50.0, 21)), win, ("train",)) == "train 2.00/2.00"


def test_missing_seconds_counts_only_the_rows_that_should_have_them():
    # most F0/F3 rows can be reply failures with no training, so no train seconds: that is no stop
    whole = [{"ok": True, "seconds": {"train": 100.0}} for _ in range(10)]
    untrained = [{"ok": False, "seconds": {"train": None}} for _ in range(30)]
    lc.check_seconds("m2-f0f3", whole + untrained, ("train",))
    with pytest.raises(SystemExit):  # most of the trained rows missing their seconds is
        lc.check_seconds("m2-f0f3", whole[:4] + [{"ok": True, "seconds": {"train": None}} for _ in range(5)],
                         ("train",))


@pytest.mark.parametrize("ignore, out", [("only/*\n!only/*.txt\n", "only/r.txt")])
def test_out_freed_by_a_negation_is_refused(tmp_path, monkeypatch, ignore, out):
    no_real_reads(monkeypatch)
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / ".gitignore").write_text(ignore, encoding="utf-8")
    (repo / "only").mkdir()
    with pytest.raises(SystemExit) as e:
        lc.main(["--transcript", "x", "--inputs", "y", "--out", str(repo / out), "--repo", str(repo)])
    assert "not in a gitignored folder" in str(e.value) and not (repo / out).exists()


def test_out_is_made_at_once_and_removed_on_a_stop(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / ".gitignore").write_text("out/\n", encoding="utf-8")
    out = repo / "out" / "r.txt"
    seen = {}

    def leftovers(transcript, reads):
        seen["made"] = out.is_file()
        raise SystemExit("a stop")

    monkeypatch.setattr(lc.lm, "recorded_reads", lambda: ({}, "2026-11-01T15:53:00Z"))
    monkeypatch.setattr(lc.lm, "leftovers", leftovers)
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"ends": []}), encoding="utf-8")
    with pytest.raises(SystemExit):
        lc.main(["--transcript", "x", "--inputs", str(inputs), "--out", str(out), "--repo", str(repo)])
    assert seen == {"made": True} and not out.exists()


def occam_around_the_reset(loops: int) -> list[list[dict]]:
    """Occam units in its reset windows ([10:30, 13:30) and [14:00, 17:00) on 2026-10-30): source loops of draws
    1-``loops`` with 20 units on each side (after at 1.5x the fit in odd draws), draw 90 only before and draw 91 only
    after (at 9x), and draws 95-97 whose "before" is edit a0010 (third 1) and "after" edit a0060 (third 2, at 5x)."""
    def side(d, span, fit=100.0, a="5"):
        return [unit(x, fit=fit, edit=EDIT.format(draw=d, n=100, a=a)) for x in spread(*span, 20)]

    before, after = ("2026-10-30T10:30:00", "2026-10-30T13:30:00"), ("2026-10-30T14:00:00", "2026-10-30T17:00:00")
    s2 = [u for d in range(1, loops + 1) for u in side(d, before)] + side(90, before) + [
        u for d in (95, 96, 97) for u in side(d, before, a="0010")]
    s3 = [u for d in range(1, loops + 1) for u in side(d, after, fit=150.0 if d % 2 else 100.0)] + side(
        91, after, fit=900.0) + [u for d in (95, 96, 97) for u in side(d, after, fit=500.0, a="0060")]
    return [[unit(x) for x in spread(*OCCAM_SESSIONS[0], 53)], s2, s3]


def test_occam_cells_are_within_source_loop_and_third(tmp_path):
    # the adversarial review: Occam's loop is the edit path's whole loop id (so draws 90 and 91 of one instance are
    # two loops) and its third the edit's; 20 loops give 10 cells at 1.00 and 10 at 1.50. Keyed by instance alone,
    # or with every third 1, the line would read few, or 1.50/1.50 with draws 95-97's three cells at 5.00
    text = "\n".join(lc.check(make_repo(tmp_path / "a", occam=occam_around_the_reset(20)), strays(), ENDS))
    assert WITHIN + "fit 1.25/1.50; predict 1.00/1.00" in part(text, "m2-occam")
    text = "\n".join(lc.check(make_repo(tmp_path / "b", occam=occam_around_the_reset(19)), strays(), ENDS))
    assert WITHIN + "fit few; predict few" in part(text, "m2-occam")  # 19 cells


def test_f0f3_cells_are_within_loop_folder_and_third(tmp_path):
    # session 2 (n_val 200, its own cells): 20 loop folders with 20 attempts in third 1 on each side of the reset
    # (after at 1.5x in even folders), and 3 folders whose "before" is a 31-50 (third 1) and "after" a 51-70 (third 2,
    # at 5x). The third-2 rows are their own cell (ratio 1.00), and no folder pairs its thirds
    before, after = ("2026-10-31T20:19:00", "2026-10-31T23:19:00"), ("2026-10-31T23:33:27", "2026-11-01T02:33:27")

    def side(loop, span, first, train):
        return [attempt(x, a=first + i, train=train, n_val=200, _loop=loop) for i, x in enumerate(spread(*span, 20))]

    s2 = [r for c in range(20) for r in side(f"loop-2-{c:02}", before, 1, 100.0)
          + side(f"loop-2-{c:02}", after, 21, 150.0 if c % 2 == 0 else 100.0)]
    s2 += [r for c in range(3) for r in side(f"loop-2-x{c}", before, 31, 100.0)
           + side(f"loop-2-x{c}", after, 51, 500.0)]
    f0f3 = [[attempt(x) for x in spread(*F0F3_SESSIONS[0], 53)], s2]
    lines = part("\n".join(lc.check(make_repo(tmp_path, f0f3=f0f3), strays(), ENDS)), "m2-f0f3")
    # h2-4: 246 rows at 1.00 and 30 at 1.50; h4-6: 169 at 1.00 and 130 at 1.50 (with every third 1: 1.50/5.00)
    assert [x for x in lines if x.startswith("  session  2")][:3] == [
        "  session  2 h 0-2  leftovers 0-1: train 1.00/1.00; train time-outs 0",
        "  session  2 h 2-4  leftovers 0-1 *: train 1.00/1.50; train time-outs 0",
        "  session  2 h 4-6  leftovers 0-0: train 1.00/1.50; train time-outs 0"]
    assert WITHIN + "train 1.25/1.50" in lines


def test_out_must_be_in_a_gitignored_folder(tmp_path, monkeypatch):
    no_real_reads(monkeypatch)
    monkeypatch.setattr(sys, "argv", ["leftover_contention.py", "--transcript", "x", "--inputs", "y",
                                      "--out", str(tmp_path / "out.txt"), "--repo", str(tmp_path)])
    with pytest.raises(SystemExit) as e:
        lc.main()
    assert "not in a gitignored folder" in str(e.value)


def test_out_is_checked_before_any_folder_is_made_and_printed_scrubbed(tmp_path, monkeypatch):
    no_real_reads(monkeypatch)
    monkeypatch.setattr(lc.lm, "HOME", str(tmp_path.resolve()))
    out = tmp_path / "new" / "deeper" / "out.txt"
    with pytest.raises(SystemExit) as e:
        lc.main(["--transcript", "x", "--inputs", "y", "--out", str(out), "--repo", str(tmp_path)])
    assert str(e.value) == f"{lc.lm.scrub(str(out.resolve()))} is not in a gitignored folder; the output stays local " \
                           "until B6"
    assert str(e.value).startswith("~") and str(tmp_path.resolve()).lower() not in str(e.value).lower()
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize("name", ["private/master_seed", ".env", "results/raw/gates/m2-occam/units.jsonl",
                                  "private/inputs.json"])
def test_out_never_replaces_an_existing_file(tmp_path, monkeypatch, name):
    no_real_reads(monkeypatch)
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / ".gitignore").write_text("private/\nresults/raw/\n.env\n", encoding="utf-8")
    target = repo / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("keep me\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        lc.main(["--transcript", "x", "--inputs", "y", "--out", str(target), "--repo", str(repo)])
    assert str(e.value).endswith(" exists already; the output never replaces a file")
    assert target.read_text(encoding="utf-8") == "keep me\n"


def test_out_naming_a_file_stream_is_refused_and_a_plain_one_still_works(tmp_path, monkeypatch, capsys):
    # the N100's review of #154: --out <ignored file>:x passed every check and wrote the report into a hidden NTFS
    # stream of that file (its probe used private/master_seed:report). A ':' past the drive, in the file's name or a
    # folder's, is refused before anything is made; a plain ignored --out beside that file still works. (On Windows,
    # resolve() turns out/s:t/r.txt into s:t/r.txt, on a drive s:, so only the path as given shows that ':'.)
    repo = make_repo(tmp_path / "repo")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    (repo / ".gitignore").write_text("private/\nout/\n", encoding="utf-8")
    seed = repo / "private" / "master_seed"
    seed.parent.mkdir()
    seed.write_bytes(b"keep me\n")
    (repo / "out").mkdir()
    no_real_reads(monkeypatch)
    for name in ("private/master_seed:report", "out/r.txt:x", "out/s:t/r.txt"):
        out = str(repo / name)
        with pytest.raises(SystemExit) as e:
            lc.main(["--transcript", "x", "--inputs", "y", "--out", out, "--repo", str(repo)])
        assert str(e.value) == "the output's name holds ':' (a Windows file stream); nothing ran"
        assert not Path(out).exists()  # no stream (on Windows, os.stat finds one that exists), and no file
    assert [p.name for p in (repo / "private").iterdir()] == ["master_seed"] and not any((repo / "out").iterdir())
    assert seed.read_bytes() == b"keep me\n"
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"ends": [{"utc": iso(x), "what": "a restart"} for x in ENDS]}), encoding="utf-8")
    monkeypatch.setattr(lc.lm, "recorded_reads", lambda: ({}, "2026-11-01T15:53:00Z"))  # no real record is read
    monkeypatch.setattr(lc.lm, "leftovers", lambda transcript, reads: (strays(), [{"sha256": "ab" * 32}], [], 0))
    monkeypatch.setattr(lc.lm, "git_info", lambda: {"git_commit": "c" * 40, "git_dirty": False})
    plain = repo / "private" / "report.txt"
    assert lc.main(["--transcript", "x.jsonl", "--inputs", str(inputs), "--out", str(plain), "--repo", str(repo)]) == 0
    assert capsys.readouterr() == (f"wrote {lc.lm.scrub(str(plain.resolve()))}\n", "")
    assert plain.read_text(encoding="utf-8").startswith("# analysis/leftover_contention.py: LOCAL and unread until B6")
    assert seed.read_bytes() == b"keep me\n"


def test_out_stream_check_comes_first_and_reads_the_resolved_path_too(tmp_path, monkeypatch):
    # A stream that exists already (<seed>:old) gets the fixed ':' message, not "<path> exists already": the ':' check
    # comes before the exists check. And a ':' that only the resolved path holds (a link whose target is
    # <seed>:report; here resolve() is patched, as a symlink may not be permitted) is refused too, making no stream.
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / ".gitignore").write_text("private/\nout/\n", encoding="utf-8")
    seed = repo / "private" / "master_seed"
    seed.parent.mkdir()
    seed.write_bytes(b"keep me\n")
    (repo / "out").mkdir()
    no_real_reads(monkeypatch)
    msg = "the output's name holds ':' (a Windows file stream); nothing ran"
    old = Path(f"{seed}:old")
    old.write_bytes(b"old\n")
    assert old.exists()  # so the exists check, were it first, would stop with its own message
    with pytest.raises(SystemExit) as e:
        lc.main(["--transcript", "x", "--inputs", "y", "--out", str(old), "--repo", str(repo)])
    assert str(e.value) == msg
    assert old.read_bytes() == b"old\n"
    old.unlink()
    assert not old.exists()
    link, stream, resolve = repo / "out" / "link.txt", Path(f"{seed}:report"), Path.resolve

    def resolved(self, strict=False):
        return stream if self == link else resolve(self, strict)

    monkeypatch.setattr(lc.Path, "resolve", resolved)
    assert ":" not in str(link)[len(link.drive):] and lc.Path(str(link)).resolve() == stream
    with pytest.raises(SystemExit) as e:
        lc.main(["--transcript", "x", "--inputs", "y", "--out", str(link), "--repo", str(repo)])
    assert str(e.value) == msg
    assert not stream.exists() and not link.exists()
    assert [p.name for p in (repo / "private").iterdir()] == ["master_seed"] and not any((repo / "out").iterdir())
    assert seed.read_bytes() == b"keep me\n"


def test_out_matched_only_by_a_file_pattern_in_a_tracked_folder_is_refused(tmp_path, monkeypatch):
    no_real_reads(monkeypatch)
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True, capture_output=True)
    (repo / ".gitignore").write_text("*.npy\nout/\n", encoding="utf-8")
    (repo / "analysis").mkdir()
    with pytest.raises(SystemExit) as e:
        lc.main(["--transcript", "x", "--inputs", "y", "--out", str(repo / "analysis" / "report.npy"),
                 "--repo", str(repo)])
    assert "not in a gitignored folder" in str(e.value)
    with pytest.raises(FileNotFoundError):  # an ignored folder passes the check and goes on to read the inputs
        lc.main(["--transcript", "x", "--inputs", str(tmp_path / "missing.json"),
                 "--out", str(repo / "out" / "new" / "r.txt"), "--repo", str(repo)])


def test_main_writes_a_sha256_header_and_prints_one_line(tmp_path, monkeypatch, capsys):
    repo = make_repo(tmp_path / "repo")
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True, capture_output=True)
    (repo / ".gitignore").write_text("out/\n", encoding="utf-8")
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps({"ends": [{"utc": iso(x), "what": "a restart"} for x in ENDS]}), encoding="utf-8")
    monkeypatch.setattr(lc.lm, "recorded_reads", lambda: ({}, "2026-11-01T15:53:00Z"))  # no real record is read
    monkeypatch.setattr(lc.lm, "leftovers", lambda transcript, reads: (strays(), [{"sha256": "ab" * 32}], [], 0))
    monkeypatch.setattr(lc.lm, "git_info", lambda: {"git_commit": "c" * 40, "git_dirty": False})
    out = repo / "out" / "new" / "report.txt"  # its folder doesn't exist yet
    assert lc.main(["--transcript", "x.jsonl", "--inputs", str(inputs), "--out", str(out), "--repo", str(repo)]) == 0
    assert capsys.readouterr() == (f"wrote {lc.lm.scrub(str(out.resolve()))}\n", "")

    def sha(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    raw, loops = repo / "results" / "raw", repo / "results" / "raw" / "loops" / "m2-f0f3" / "loops"
    props = hashlib.sha256("\n".join(f"{p.parent.name}/proposals.jsonl {sha(p)}"
                                     for p in sorted(loops.glob("*/proposals.jsonl"))).encode("utf-8")).hexdigest()
    lines = out.read_text(encoding="utf-8").splitlines()
    assert re.fullmatch(r"# analysis/leftover_contention\.py: LOCAL and unread until B6; \{'git_commit': 'c{40}', "
                        r"'git_dirty': False\}; run \d{4}-\d\d-\d\d \d\d:\d\d:\d\d UTC", lines[0])
    assert lines[1] == (
        f"# read (SHA256 only, no sizes): transcripts {hashlib.sha256(('ab' * 32).encode('utf-8')).hexdigest()}; "
        f"inputs file {sha(inputs)}; m2-occam meta.json {sha(raw / 'gates' / 'm2-occam' / 'meta.json')}, "
        f"units.jsonl {sha(raw / 'gates' / 'm2-occam' / 'units.jsonl')}; m2-f0f3 sessions.jsonl "
        f"{sha(repo / 'results' / 'loops' / 'm2-f0f3' / 'sessions.jsonl')}, proposals files {props}; "
        f"--repo {lc.lm.scrub(str(repo.resolve()))}")
    assert lines[2].startswith("== m2-occam: ") and not any(x.startswith("#") for x in lines[2:])


def test_headroom_failures_count_in_their_share_not_the_ratio(tmp_path):
    occam = [[unit(x) for x in spread(a, b, 53)] for a, b in OCCAM_SESSIONS]
    occam[0][:6] = [unit(when(r), status="failed", kind=rules.ACCEPT_BLOCKED_HEADROOM, predict=400.0, pf=0.9)
                    for r in occam[0][:6]]
    rows = lc.place(lc.occam_units(make_repo(tmp_path, occam=occam) / "results" / "raw"),
                    lc.occam_sessions(tmp_path / "results" / "raw"), lambda _: 1)
    lc.ratios(rows)
    assert all(r["ratio"] == {} for r in rows if r["headroom"])
    assert all(r["ratio"] == {"fit": 1.0, "predict": 1.0} for r in rows if r["ok"])


def test_an_unexpected_exception_names_only_its_type(monkeypatch):
    def boom(argv=None):
        raise KeyError("scm-a-d3-n200-F1-D1-K100-glm/a17")

    monkeypatch.setattr(lc, "main", boom)
    with pytest.raises(SystemExit) as e:
        lc.cli()
    assert str(e.value) == "stopped on an unexpected KeyError (its message is not printed)"
    assert e.value.__cause__ is None and e.value.__suppress_context__


def test_the_scripts_own_stops_pass_through(monkeypatch):
    def stop(argv=None):
        raise SystemExit("m2-occam: no reproduction units were read (check the path and the kind and time fields)")

    monkeypatch.setattr(lc, "main", stop)
    with pytest.raises(SystemExit) as e:
        lc.cli()
    assert str(e.value).startswith("m2-occam: no reproduction units were read")
