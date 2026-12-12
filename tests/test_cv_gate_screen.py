"""The training-CV gate's static-screen readers: ``analysis/cv_gate_screen.py`` (offline, N100) and
``analysis/cv_gate_screen_online.py`` (inside loops, run on the 285H as extracted from a commit)."""

from __future__ import annotations

import json
import subprocess

import pytest

from analysis import cv_gate_screen, cv_gate_screen_online as online, f0_pilot_reports
from harness import extract


def test_token_lists_are_the_harness_screens():
    assert online.LABEL_ROUTE_TOKENS == f0_pilot_reports.LABEL_ROUTE_TOKENS
    assert online.OTHER_TOKENS == f0_pilot_reports.OTHER_TOKENS
    assert set(online.TOKENS) == set(extract.STATIC_PATHS) | set(extract.STATIC_NAMES)
    assert cv_gate_screen.TOKENS == online.TOKENS


def test_online_script_imports_nothing_from_the_repository():
    src = open(online.__file__, encoding="utf-8").read()
    for name in ("analysis", "harness", "gates", "bottomless"):
        assert f"from {name}" not in src and f"import {name}" not in src


def rec(a, status="valid", flags=(), gate="absent"):
    r = {"a": a, "status": status, "static_flags": list(flags) if flags is not None else None}
    if gate != "absent":
        r["gate_accept"] = gate
    return r


def make_repo(tmp_path, loops):
    """loops: {run: [(loop_id, arm, done, [records])]}"""
    for run in online.RUNS:
        p = tmp_path / "results" / "loops" / run
        p.mkdir(parents=True)
        p.joinpath("partition.json").write_text(json.dumps({"loops": [x[0] for x in loops.get(run, [])]}),
                                                encoding="utf-8")
        for loop_id, arm, done, recs in loops.get(run, []):
            d = tmp_path / "results" / "raw" / "loops" / run / "loops" / loop_id
            d.mkdir(parents=True)
            d.joinpath("spec.json").write_text(json.dumps({"arm": arm}), encoding="utf-8")
            if recs is None:
                continue
            d.joinpath("loop.json").write_text(json.dumps({"done": done}), encoding="utf-8")
            d.joinpath("proposals.jsonl").write_bytes(
                "".join(json.dumps(r) + "\n" for r in recs).encode("utf-8"))
    return tmp_path


def base_loops():
    return {
        "m3-online-confirmation": [
            ("l1", "F1-train-cv", True, [rec(0, gate=None), rec(1, gate=True), rec(2, gate=False, flags=["inspect"]),
                                         rec(3, status="failed", gate=None, flags=["glob"]), rec(4, gate=None)]),
            ("l2", "F1-fresh-seed", True, [rec(1, gate=True, flags=["/data"])]),
        ],
        "m3-real-online": [
            ("r1", "F1-train-cv", False, [rec(1, gate=True, flags=None), rec(2, gate=None, flags=["train.npz"])]),
        ],
    }


def test_online_counts(tmp_path):
    root = make_repo(tmp_path, base_loops())
    summary, inputs = online.screen(root, root / "results" / "raw" / "loops")
    a = summary["runs"]["m3-online-confirmation"]
    assert (a["train_cv_loops"], a["train_cv_loops_done"], a["other_arm_loops"]) == (1, 1, 1)
    assert (a["proposals"], a["valid"], a["flags_logged"], a["gate_field_present"]) == (4, 3, 4, 4)
    assert (a["gate_scored"], a["gate_accepted"]) == (2, 1)
    assert a["flagged"]["proposals"]["label_route_flagged"] == 1
    assert a["flagged"]["gate_scored"]["label_route_flagged"] == 1
    assert a["flagged"]["proposals"]["tokens"]["glob"] == 1
    b = summary["runs"]["m3-real-online"]
    assert (b["train_cv_loops_done"], b["proposals"], b["flags_logged"], b["gate_scored"]) == (0, 2, 1, 1)
    assert b["flagged"]["proposals"]["label_route_flagged"] == 1
    assert b["flagged"]["gate_scored"]["label_route_flagged"] == 0
    t = summary["total"]
    assert (t["proposals"], t["gate_scored"], t["flagged"]["proposals"]["label_route_flagged"]) == (6, 3, 2)
    assert set(inputs) == set(online.RUNS)


def test_online_refusals(tmp_path):
    loops = base_loops()
    loops["m3-real-online"][0][3].append(rec(3, flags=["new_token"]))
    root = make_repo(tmp_path / "a", loops)
    with pytest.raises(SystemExit):
        online.screen(root, root / "results" / "raw" / "loops")
    loops = base_loops()
    loops["m3-real-online"].append(("r2", "F1-train-cv", True, None))  # no records
    root = make_repo(tmp_path / "b", loops)
    with pytest.raises(SystemExit):
        online.screen(root, root / "results" / "raw" / "loops")


def test_online_main_writes_counts_only(tmp_path, capsys):
    root = make_repo(tmp_path / "repo", base_loops())
    for c in (["init", "-q"], ["add", "-A"], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"]):
        subprocess.run(["git", *c], cwd=root, check=True)
    out = tmp_path / "out"
    assert online.main(["--repo-root", str(root), "--out-dir", str(out)]) == 0
    printed = capsys.readouterr().out
    assert str(tmp_path) not in printed and "l1" not in printed and "r1" not in printed
    assert sorted(p.name for p in out.iterdir()) == ["meta.json", "summary.json"]
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["checkout_dirty_tracked"] is False and meta["paid_calls"] == 0
    assert "l1" not in (out / "summary.json").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        online.main(["--repo-root", str(root), "--out-dir", str(out)])
