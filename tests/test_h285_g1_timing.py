"""analysis/h285_g1_timing.py on synthetic timing runs under tmp_path, with the expected numbers worked out by hand. No
Docker, no seed, no key, no network, no machine query.

The fixture world, one card (pool-000), two steps of sandbox:lgbm_default; per process (call / inner / overhead, s):

| round | processes | train | predict_1000000 | round median (train; predict) |
|---|---|---|---|---|
| N100 3 | a, b, c | 20/1.2/18.8, 21/1.0/20, 19/1.4/17.6 | 44/29/15, 40/28/12, 48/30/18 | 20/1.2/18.8; 44/29/15 |
| day 3 | a, b, c | 2/0.15/1.85, 3/0.1/2.9, 2.5/0.2/2.3 | 7/5/2, 8/4.8/3.2, 7.5/5.2/2.3 | 2.5/0.15/2.3; 7.5/5/2.3 |
| day 6 | a..f | (a) | (b) | 4/0.25/3.75; 10.5/6.5/4 |
| day 8 | a..h | call 4, 4, 4.6, 4.6, 5, 5, 5.5, 6; inner .3; overhead 4.45 | 13/9/4 each | 4.8/0.3/4.45; 13/9/4 |
| calibration 3 | a, b, c | 2/0.1/1.9 each | 8/5/3 each | 2/0.1/1.9; 8/5/3 |
| calibration 8 | a..h | 3.6/0.18/3.42 each | 14/9.5/4.5 each | 3.6/0.18/3.42; 14/9.5/4.5 |

(a) call 3, 3.5, 4, 4, 4.5, 5; inner .2, .2, .25, .25, .3, .3; overhead 2.8, 3.3, 3.75, 3.75, 4.2, 4.7.
(b) call 9, 9.5, 10, 11, 12, 13; inner 6, 6, 6.5, 6.5, 7, 7; overhead 3, 3.5, 3.5, 4.5, 5, 6.

The rounds start 10 minutes apart, each process 2 s after the one before, and each runs 5 minutes.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from analysis import h285_g1_timing as g
from analysis import machine_calibration as mc

IMG = "sha256:e18dbe7d7c6501be4ee2631862084c66ab950fe788ed0351f2a53c0f9e961478"
TRAIN, PRED = ("sandbox:lgbm_default", "sandbox_train"), ("sandbox:lgbm_default", "sandbox_predict_1000000")
D = "20261011"


def procs(train: list[tuple], pred: list[tuple]) -> list[dict]:
    return [{TRAIN: t, PRED: p} for t, p in zip(train, pred)]


def col(call, inner, over):
    return list(zip(call, inner, over))


ROUNDS = {  # run-id prefix: (workers, first start, per-process values)
    "timing-20261009-n100-sbx3": (3, "2026-10-09T22:00:00", procs(
        [(20, 1.2, 18.8), (21, 1.0, 20), (19, 1.4, 17.6)], [(44, 29, 15), (40, 28, 12), (48, 30, 18)])),
    f"timing-{D}-h285-sbx3": (3, "2026-10-11T10:00:00", procs(
        [(2, 0.15, 1.85), (3, 0.1, 2.9), (2.5, 0.2, 2.3)], [(7, 5, 2), (8, 4.8, 3.2), (7.5, 5.2, 2.3)])),
    f"timing-{D}-h285-sbx6": (6, "2026-10-11T10:10:00", procs(
        col([3, 3.5, 4, 4, 4.5, 5], [0.2, 0.2, 0.25, 0.25, 0.3, 0.3], [2.8, 3.3, 3.75, 3.75, 4.2, 4.7]),
        col([9, 9.5, 10, 11, 12, 13], [6, 6, 6.5, 6.5, 7, 7], [3, 3.5, 3.5, 4.5, 5, 6]))),
    f"timing-{D}-h285-sbx8": (8, "2026-10-11T10:20:00", procs(
        col([4, 4, 4.6, 4.6, 5, 5, 5.5, 6], [0.3] * 8, [4.45] * 8), [(13, 9, 4)] * 8)),
    "timing-20261010-h285-sbx3": (3, "2026-10-11T05:30:00", procs([(2, 0.1, 1.9)] * 3, [(8, 5, 3)] * 3)),
    "timing-20261010-h285-sbx8": (8, "2026-10-11T05:40:00", procs([(3.6, 0.18, 3.42)] * 8, [(14, 9.5, 4.5)] * 8)),
}


def iso(t: datetime) -> str:
    return t.isoformat()


def write_run(repo: Path, run_id: str, values: dict, workers: int, start: datetime, finish: bool = True) -> None:
    """One timing run as analysis/timing.py --sandbox writes it (units-sandbox.jsonl and sessions.jsonl)."""
    d = repo / "results" / "timing" / run_id
    d.mkdir(parents=True)
    by_model: dict = {}
    for (model, step), (call, inner, over) in values.items():
        by_model.setdefault(model, []).append(
            {"instance": "pool-000", "climb": "two_step", "model": model, "step": step, "seconds": call,
             "all_seconds": [call] * 3, "docker_seconds": call - 0.01, "inner_seconds": inner,
             "overhead_seconds": over})
    end = start + timedelta(minutes=5)
    (d / "units-sandbox.jsonl").write_text(
        "".join(json.dumps({"unit": f"sandbox|{m.split(':')[1]}", "finished_utc": iso(end), "records": r}) + "\n"
                for m, r in by_model.items()), encoding="utf-8")
    sid = f"{run_id}-s"
    sess = [{"session": sid, "event": "start", "utc": iso(start), "git_commit": "abc1234def", "git_dirty": False,
             "cards": ["pool-000"], "sandbox": True, "workers": workers, "repeats": 3, "image": None, "image_id": IMG}]
    if finish:
        sess.append({"session": sid, "event": "finish", "utc": iso(end), "exit_reason": "ok"})
    (d / "sessions.jsonl").write_text("".join(json.dumps(s) + "\n" for s in sess), encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    for prefix, (workers, t0, values) in ROUNDS.items():
        base = datetime.fromisoformat(t0).replace(tzinfo=timezone.utc)
        for i, v in enumerate(values):
            write_run(repo, f"{prefix}-{'abcdefgh'[i]}", v, workers, base + timedelta(seconds=2 * i))
    return repo


def run(repo: Path, date: str = D) -> str:
    return g.summarise(date, repo, repo / "out")


# ------------------------------------------------------------------------------------------------- the numbers
def test_round_medians_and_ratios_are_the_hand_worked_ones(repo):
    text = run(repo)
    rows = [
        # section 1: day D's medians, call / inner / overhead at 3, 6 and 8 at once
        "| sandbox:lgbm_default | sandbox_train | 2.500 | 0.150 | 2.300 | 4.000 | 0.250 | 3.750 | 4.800 | 0.300 | "
        "4.450 |",
        "| sandbox:lgbm_default | sandbox_predict_1000000 | 7.500 | 5.000 | 2.300 | 10.500 | 6.500 | 4.000 | 13.000 | "
        "9.000 | 4.000 |",
        # section 2: 6/3 (4/2.5, .25/.15), 8/3 (4.8/2.5, .3/.15), calibration 8/3 (3.6/2, .18/.1)
        "| sandbox:lgbm_default | sandbox_train | 1.600 | 1.667 | 1.920 | 2.000 | 1.800 | 1.800 |",
        # 10.5/7.5, 6.5/5, 13/7.5, 9/5, 14/8, 9.5/5
        "| sandbox:lgbm_default | sandbox_predict_1000000 | 1.400 | 1.300 | 1.733 | 1.800 | 1.750 | 1.900 |",
        # section 3, call: 2.5/20, 4/20, 4.8/20; 7.5/44, 10.5/44, 13/44
        "| sandbox:lgbm_default | sandbox_train | 20.000 | 0.125 | 0.200 | 0.240 |",
        "| sandbox:lgbm_default | sandbox_predict_1000000 | 44.000 | 0.170 | 0.239 | 0.295 |",
        # inner: .15/1.2, .25/1.2, .3/1.2; 5/29, 6.5/29, 9/29
        "| sandbox:lgbm_default | sandbox_train | 1.200 | 0.125 | 0.208 | 0.250 |",
        "| sandbox:lgbm_default | sandbox_predict_1000000 | 29.000 | 0.172 | 0.224 | 0.310 |",
        # overhead: 2.3/18.8, 3.75/18.8, 4.45/18.8; 2.3/15, 4/15, 4/15
        "| sandbox:lgbm_default | sandbox_train | 18.800 | 0.122 | 0.199 | 0.237 |",
        "| sandbox:lgbm_default | sandbox_predict_1000000 | 15.000 | 0.153 | 0.267 | 0.267 |",
        # section 4: median (of two steps: their mean), min, max
        "| call, 6 / 3, same day | 2 | 1.500 | 1.400 | 1.600 |",
        "| inner, 6 / 3, same day | 2 | 1.483 | 1.300 | 1.667 |",
        "| call, 8 / 3, same day | 2 | 1.827 | 1.733 | 1.920 |",
        "| inner, 8 / 3, same day | 2 | 1.900 | 1.800 | 2.000 |",
        "| call, 8 / 3, calibration | 2 | 1.775 | 1.750 | 1.800 |",
        "| inner, 8 / 3, calibration | 2 | 1.850 | 1.800 | 1.900 |",
        "| call, 3 at once / N100 | 2 | 0.148 | 0.125 | 0.170 |",
        "| call, 6 at once / N100 | 2 | 0.219 | 0.200 | 0.239 |",
        "| call, 8 at once / N100 | 2 | 0.268 | 0.240 | 0.295 |",
        "| inner, 3 at once / N100 | 2 | 0.149 | 0.125 | 0.172 |",
        "| inner, 6 at once / N100 | 2 | 0.216 | 0.208 | 0.224 |",
        "| inner, 8 at once / N100 | 2 | 0.280 | 0.250 | 0.310 |",
        "| overhead, 3 at once / N100 | 2 | 0.138 | 0.122 | 0.153 |",
        "| overhead, 6 at once / N100 | 2 | 0.233 | 0.199 | 0.267 |",
        "| overhead, 8 at once / N100 | 2 | 0.252 | 0.237 | 0.267 |",
        # in brief
        "- 6 at once over 3 at once, same day: the whole call median 1.500 over 2 steps (steps range from 1.400 to "
        "1.600); the compute inside the container median 1.483 over 2 steps (steps range from 1.300 to 1.667).",
        "- The calibration's 8 over 3, for reference: the whole call median 1.775 over 2 steps (steps range from 1.750 "
        "to 1.800);",
        "- 285H time over the N100's at 3 at once (below 1 = the 285H is faster), the whole call (the median over the "
        "steps): 3 at once 0.148, 6 at once 0.219, 8 at once 0.268.",
        # runs: present, workers, image, commit, span and the 2 s start spread per process
        f"| 285H, 3 at once (`timing-{D}-h285-sbx3-*`) | 3 of 3 | 3 (3) | sha256:e18dbe7d | abc1234 | 0 | "
        "2026-10-11 10:00:00 | 2026-10-11 10:05:04 | 4.0 |",
        f"| 285H, 6 at once (`timing-{D}-h285-sbx6-*`) | 6 of 6 | 6 (6) | sha256:e18dbe7d | abc1234 | 0 | "
        "2026-10-11 10:10:00 | 2026-10-11 10:15:10 | 10.0 |",
        "| N100, 3 at once, current image and launch code (`timing-20261009-n100-sbx3-*`) | 3 of 3 |",
        "| 285H calibration, 8 at once (`timing-20261010-h285-sbx8-*`) | 8 of 8 | 8 (8) |",
        "- Runs not present: none.", "- Workers recorded differing from the round's count: none.",
        f"- Day {D}'s rounds overlapping in time: none.", f"- Images recorded across all rounds: `{IMG}`.",
        "- Runs with a start session but no finish event for it: none.",
        # what it does not show, with the day's own range of times
        f"In day {D}'s rounds a step's whole call took 2.500 to 13.000 s and its compute inside the container 0.150 to "
        "9.000 s.",
        "the calibration's 8 over 3 beside the same-day one is the only repeat.",
    ]
    for r in rows:
        assert r in text, r


def test_section_5_and_the_head_say_what_the_numbers_do_not(repo):
    """The wording added on review: what "day" means, the order of the rounds, the heaviest step's 6 / 3, memory at 6
    and 8, Run B's length and where the conditions before Run A are."""
    text = run(repo)
    for s in (
            # the calibration's rounds are named 20261010 but ran on 2026-10-11 by UTC (05:30 and 05:40 here)
            f"\"Day {D}\" and \"same day\" mean the date in the run ids (`timing-{D}-h285-*`), not the UTC date: 285H "
            "calibration, 3 at once (`timing-20261010-h285-sbx3-*`) ran on 2026-10-11 by UTC; 285H calibration, 8 at once "
            "(`timing-20261010-h285-sbx8-*`) ran on 2026-10-11 by UTC.",
            # the rounds start at 10:00, 10:10 and 10:20 (+2 s per process) and run 5 minutes: 3 ends 10:05:04, 6 starts
            # 10:10:00 (296 s later) and ends 10:15:10, 8 starts 10:20:00 (290 s later) and ends 10:25:14
            "- Order. The rounds ran once each, in a fixed order (3, 6, 8 at once), from 2026-10-11 10:00:00 to "
            "2026-10-11 10:25:14 UTC (25.2 min), with 296 s and 290 s between one round's last end and the next one's "
            "first start. Warming over that time is not told apart from the number of containers. 6 over 3 has no "
            "repeat.",
            # the heaviest step is predict (inner 5 s at 3 at once); its 6 / 3 are 1.400 and 1.300, the lower of the two
            "The heaviest step (the longest compute inside the container at 3 at once), sandbox:lgbm_default "
            "sandbox_predict_1000000, has 6 / 3: the whole call 1.400 (the lowest of the 2 steps); the compute inside "
            "the container 1.300 (the lowest of the 2 steps). The medians over the steps are 1.500 and 1.483 (In brief). "
            "Which ratio to scale by is the researcher's choice. Run B ran only at 6 at once, so it gives no heavy-load "
            "6 over 3.",
            "neither the 6- nor the 8-container round tests the sandbox's 3 GB limit per container against WSL's 20 GB "
            "(6 x 3 GB = 18 GB, 8 x 3 GB = 24 GB; docs/h285-g1-runs.md).",
            "Run B (`analysis/soak.py`) measures two hours under a heavy, fixed load at 6 at once; longer runs are not "
            "measured.",
            "Conditions before Run A are in `results/raw/soak/g1-conditions/before-run-a.json` (not committed), and the "
            "PR description gives them."):
        assert s in text, s
    assert "a long, heavy load" not in text and "recorded for the run (docs" not in text
    assert "not run" not in text
    assert "are the calibration's own runs" not in text
    assert "| `results/timing/timing-20261011-h285-sbx6-f/units-sandbox.jsonl` |" in text


def test_the_numbers_follow_machine_calibration_functions(repo):
    """The same medians as machine_calibration's combine_group over its own load_timing_run, read independently."""
    d = g.load(D, repo, repo / "out")
    rd = mc.Reader(repo, repo / "out")
    six = [mc.load_timing_run(rd, repo / "results" / "timing", f"timing-{D}-h285-sbx6-{c}", "sandbox")
           for c in "abcdef"]
    assert d["rounds"]["d6"]["combined"] == mc.combine_group(six)
    k = ("pool-000", *TRAIN)
    assert d["rounds"]["d6"]["combined"][k] == {"n": 6, "seconds": 4.0, "inner": 0.25, "overhead": 3.75,
                                                "docker": pytest.approx(3.99)}
    # day D's 3 and 8 are machine_calibration's own groups under the prefix timing-D-h285
    groups = {x.key: x for x in g.rounds(D)}
    assert groups["d8"].runs == mc.timing_groups(f"timing-{D}-h285")[4].runs
    assert groups["n100"].runs == tuple(f"timing-20261009-n100-sbx3-{c}" for c in "abc")
    assert groups["cal8"].runs == tuple(f"timing-20261010-h285-sbx8-{c}" for c in "abcdefgh")


def test_section_1_prints_the_reference_rounds_seconds(repo):
    """Every ratio's two sides are printed: the N100's and the calibration's medians too (call / inner / overhead)."""
    text = run(repo)
    sec1 = text[text.index("## 1. Median seconds per round"):text.index("## 2. ")]
    assert f"Day {D}:" in sec1 and "| model | step | N100 3: call | N100 3: inner | N100 3: overhead |" in sec1
    assert ("| sandbox:lgbm_default | sandbox_train | 20.000 | 1.200 | 18.800 | 2.000 | 0.100 | 1.900 | 3.600 | 0.180 | "
            "3.420 |") in sec1
    assert ("| sandbox:lgbm_default | sandbox_predict_1000000 | 44.000 | 29.000 | 15.000 | 8.000 | 5.000 | 3.000 | "
            "14.000 | 9.500 | 4.500 |") in sec1
    # the calibration's 8 / 3 in section 2 is the quotient of two printed values: 3.6 / 2 = 1.800, 14 / 8 = 1.750
    assert "| sandbox:lgbm_default | sandbox_train | 1.600 | 1.667 | 1.920 | 2.000 | 1.800 | 1.800 |" in text


def test_short_steps_inner_precision_is_stated(repo):
    text = run(repo)
    assert "printed to 1 ms" not in text  # every inner median is at least 0.1 s here
    t = repo / "results" / "timing"
    for i, c in enumerate("abc"):  # the calibration's 3-at-once train computes for 14 ms
        shutil.rmtree(t / f"timing-20261010-h285-sbx3-{c}")
        write_run(repo, f"timing-20261010-h285-sbx3-{c}", {TRAIN: (2, 0.014, 1.986), PRED: (8, 5, 3)}, 3,
                  datetime(2026, 10, 11, 5, 30, tzinfo=timezone.utc) + timedelta(seconds=2 * i))
    text = run(repo)
    # 0.5 ms of rounding on 14 ms is 3.6%
    assert ("- The compute inside the container to better than a few percent for the shortest steps (a 0.014 s inner "
            "median printed to 1 ms carries up to about ±4%).") in text
    assert ("`inner_seconds` is the entry point's own timer printed to 1 ms (`harness/entry.py`, `%.3f`)") in text
    assert ("Steps whose inner median is under 0.1 s in some round (its lowest in brackets): sandbox:lgbm_default "
            "sandbox_train (0.014 s). The step least affected is the one with the longest compute, sandbox:lgbm_default "
            "sandbox_predict_1000000 (5.000 s inside the container in 285H, 3 at once).") in text


def test_an_out_dir_another_script_wrote_is_refused(repo, capsys):
    calib = repo / "results" / "machine-calibration" / "calib-20261010-h285"
    calib.mkdir(parents=True)
    theirs = ("# Machine calibration: 285H against N100\n\nGenerated by `analysis/machine_calibration.py summarise` from "
              "committed files; do not edit by hand.\n")
    (calib / "summary.md").write_text(theirs, encoding="utf-8")
    with pytest.raises(g.Refused, match="summary.md was not written by analysis/h285_g1_timing.py"):
        g.summarise(D, repo, calib)
    assert g.main(["--date", D, "--repo-root", str(repo), "--out", str(calib)]) == 1
    assert "refused: results/machine-calibration/calib-20261010-h285/summary.md" in capsys.readouterr().out
    assert (calib / "summary.md").read_text(encoding="utf-8") == theirs and not (calib / "meta.json").exists()
    other = repo / "other"  # a meta.json alone, from another script
    other.mkdir()
    (other / "meta.json").write_text(json.dumps({"script": "analysis/machine_calibration.py"}), encoding="utf-8")
    with pytest.raises(g.Refused, match="meta.json was not written"):
        g.summarise(D, repo, other)
    run(repo)  # this script's own folder is rewritten on a rerun
    assert run(repo) == (repo / "out" / "summary.md").read_text(encoding="utf-8")


# -------------------------------------------------------------------------------------------- absent and partial
def test_absent_rounds_give_not_run_lines(repo):
    for c in "abcdef":
        shutil.rmtree(repo / "results" / "timing" / f"timing-{D}-h285-sbx6-{c}")
    shutil.rmtree(repo / "results" / "timing" / f"timing-{D}-h285-sbx8-h")  # 7 of 8: the median of 7 processes
    text = run(repo)
    for s in (f"| 285H, 6 at once (`timing-{D}-h285-sbx6-*`) | 0 of 6 (not run) | | | | | | | |",
              f"- 6 at once over 3 at once, same day: not run: 285H, 6 at once (`timing-{D}-h285-sbx6-*`).",
              f"285H, 6 at once (`timing-{D}-h285-sbx6-*`): not run.",
              f"Not run: 285H, 6 at once (`timing-{D}-h285-sbx6-*`).",
              "| call, 6 / 3, same day | not run | | | |", "| overhead, 6 at once / N100 | not run | | | |",
              # the 8-container call over the N100's: 4.6/20 = 0.23 and 13/44, their median 0.263
              "3 at once 0.148, 6 at once not run, 8 at once 0.263.",
              f"| 285H, 8 at once (`timing-{D}-h285-sbx8-*`) | 7 of 8 | 7 (8) |",
              f"- Rounds with only some of their runs: 285H, 8 at once (`timing-{D}-h285-sbx8-*`).",
              f"- Runs not present: `timing-{D}-h285-sbx6-a`,",
              # call 4, 4, 4.6, 4.6, 5, 5, 5.5 -> 4.6; 4.6 / 2.5
              "| sandbox:lgbm_default | sandbox_train | - | - | 1.840 | 2.000 | 1.800 | 1.800 |",
              f"`results/timing/timing-{D}-h285-sbx6-a/units-sandbox.jsonl`"):
        assert s in text, s
    # nothing at all: every round not run, and the tables say so
    shutil.rmtree(repo / "results" / "timing")
    text = run(repo)
    assert text.count("(not run) | | | | | | | |") == 6
    assert "| not available |" in text and "| call, 8 / 3, calibration | not run | | | |" in text
    assert "- Against the N100: not run: N100, 3 at once" in text and "| none | | |" in text


def test_the_checks_report_a_wrong_worker_count_an_overlap_and_a_run_without_its_end(repo):
    t = repo / "results" / "timing"
    p = t / f"timing-{D}-h285-sbx6-c" / "sessions.jsonl"
    sess = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    sess[0]["workers"] = 3  # recorded the wrong round count
    p.write_text("".join(json.dumps(s) + "\n" for s in sess), encoding="utf-8")
    p = t / f"timing-{D}-h285-sbx8-a" / "sessions.jsonl"
    sess = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
    sess[0]["utc"] = "2026-10-11T10:12:00+00:00"  # started inside the 6-container round
    sess[0]["git_dirty"] = True
    p.write_text(json.dumps(sess[0]) + "\n", encoding="utf-8")  # and no finish event
    text = run(repo)
    for s in (f"- Workers recorded differing from the round's count: `timing-{D}-h285-sbx6-c`.",
              f"- Runs with a start session but no finish event for it: `timing-{D}-h285-sbx8-a`.",
              f"- Day {D}'s rounds overlapping in time: 285H, 6 at once (`timing-{D}-h285-sbx6-*`) and 285H, 8 at once "
              f"(`timing-{D}-h285-sbx8-*`).",
              f"| 285H, 6 at once (`timing-{D}-h285-sbx6-*`) | 6 of 6 | 6 (3, 6) |",
              # the 8-container round: dirty 1, first start 10:12:00, last end from b..h (10:20:14 + 5 min)
              "| 1 | 2026-10-11 10:12:00 | 2026-10-11 10:25:14 | 494.0 |"):
        assert s in text, s


def test_the_calibration_date_is_flagged_as_the_same_runs(repo):
    text = run(repo, "20261010")
    assert ("- Day 20261010's 3-container and 8-container rounds are the calibration's own runs, so the same-day and "
            "calibration ratios coincide.") in text
    assert "| call, 8 / 3, same day | 2 | 1.775 | 1.750 | 1.800 |" in text
    assert "the calibration's 8-container round is this day's own, so there is no repeat." in text
    assert "| call, 6 / 3, same day | not run | | | |" in text


# --------------------------------------------------------------------------------------------------- determinism
def test_a_rerun_gives_identical_bytes_and_writes_only_the_out_dir(repo):
    out = repo / "out"

    def snapshot():
        return {p.relative_to(repo).as_posix(): (p.stat().st_mtime_ns, p.read_bytes())
                for p in repo.rglob("*") if p.is_file() and out not in p.parents}
    before = snapshot()
    run(repo)
    first = (out / "summary.md").read_bytes()
    run(repo)
    assert (out / "summary.md").read_bytes() == first
    assert b"\r\n" not in first and snapshot() == before
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["summary"]["sha256"] == mc.sha256_bytes(first) and meta["created_utc"]
    assert meta["git_commit"] is None and meta["git_note"].startswith("not read: ")  # the fixture is no repository
    paths = {x["path"]: x["sha256"] for x in meta["inputs"]}
    p = f"results/timing/timing-{D}-h285-sbx6-a/units-sandbox.jsonl"
    assert paths[p] == mc.sha256_bytes((repo / p).read_bytes()) and len(paths) == 2 * (3 + 3 + 6 + 8 + 3 + 8)
    assert meta["absent"] == [] and meta["date"] == D and meta["out_dir"] == "out"
    assert meta["rounds"]["d6"]["present"] == [f"timing-{D}-h285-sbx6-{c}" for c in "abcdef"]
    assert b"created" not in first and str(repo).encode() not in first


def test_the_default_out_dir_and_the_cli(repo, capsys):
    assert g.main(["--date", D, "--repo-root", str(repo)]) == 0
    out = repo / "results" / "machine-calibration" / f"g1-timing-{D}-h285"
    assert capsys.readouterr().out == (out / "summary.md").read_text(encoding="utf-8")
    assert (out / "meta.json").is_file()
    with pytest.raises(SystemExit):
        g.parser().parse_args(["--date", "2026-10-11"])
    assert g.parser().parse_args([]).date == g.DEFAULT_DATE == "20261011"


def test_summarise_never_touches_the_machine(repo, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the summary queried the machine")
    # git is the one process it starts (it reads the repository, not the machine); stub it, then forbid the rest
    monkeypatch.setattr(mc, "git_state", lambda root: {"git_commit": "c", "git_dirty_tracked": False,
                                                       "git_untracked_code": False, "untracked_code": []})
    for name in ("run", "Popen", "check_output", "check_call", "call"):
        monkeypatch.setattr(subprocess, name, boom)
    for name in ("node", "processor", "platform", "uname", "system"):
        monkeypatch.setattr(platform, name, boom)
    monkeypatch.setattr(os, "system", boom)
    assert "## 5. What this does not show" in run(repo)
