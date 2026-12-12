"""M4 reading R45, part a (``analysis/m4_sensitivity.py``), on synthetic loop summaries only.

Synthetic runs (``tests/synthetic_logs.py``) are summarised by the frozen ``loop_summary.summarise`` and written by its
``write``; the check then reads those summary.json files: with and without a truncated loop in an export input run,
with a not-done loop and a loop that never started, a missing export input run, a run in two summaries, the run-id
list's replacements, and its refusals (a sensitivity summary, a file that is not a loop summary, rows that do not
match the runs block, two summaries that disagree, an existing --out, a malformed run-id list). The console holds the
fixed lines only, and no output holds an absolute or temporary path.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from analysis import loop_summary as LS
from analysis import m4_sensitivity as M
from harness import config
from synthetic_logs import SEEDSWAP, make_spec, simulate, write_run

FIXED = re.compile(r"^(inputs: \d+ summaries, \d+ loop runs|run [A-Za-z0-9._-]+: config (\d+|unknown), started \d+, "
                   r"done \d+, pending \d+, not started \d+|export input runs with a truncated loop: .+|"
                   r"export input runs not in the summaries: .+|loops not done: \d+|wrote \S+ sha256 [0-9a-f]{64})$")


def _loop(spec: dict, seed: int, model=SEEDSWAP, info: bool = True) -> tuple:
    recs, arrays, inf = simulate(model, spec, np.random.default_rng(seed))
    return spec, recs, arrays, inf if info else None


def _truncated(draw: int = 0) -> tuple:
    """A loop that runs out of attempts before K (``test_loop_summary``'s truncated fixture)."""
    lp = _loop(make_spec(None, max_attempts=14, draws=[draw]), 10, replace(SEEDSWAP, p_fail=0.5))
    assert lp[3]["truncated"] and lp[3]["done"]
    return lp


def _summary(root, run_ids: list[str], name: str) -> Path:
    s = LS.summarise(run_ids, raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "no-refs")
    out = root / "summaries" / name
    LS.write(s, out, root / "committed", "test", per_run_loops=False)
    return out / "summary.json"


def _runlist(root, replacements=(), name: str = "runlist.json") -> Path:
    p = root / name
    p.write_text(json.dumps({"format": M.RUNLIST_FORMAT, "replacements": list(replacements)}), encoding="utf-8")
    return p


def _main(root, summaries, out, runlist=None, run_id: str = "m4-sens-test") -> int:
    args = ["--run-id", run_id]
    for p in summaries:
        args += ["--summary", str(p)]
    return M.main(args + ["--runlist", str(runlist or _runlist(root)), "--out", str(out)])


@pytest.fixture
def clean(tmp_path):
    """m2-f1-grid and m3-real-greedy, two done loops each, none truncated."""
    write_run(tmp_path, "m2-f1-grid", [_loop(make_spec(None, draws=[d]), d) for d in (0, 1)])
    big = [_loop(make_spec(None, draws=[d], n_val=[2000], shadow_R=1), 5 + d) for d in (0, 1)]  # m_n fits the rows
    write_run(tmp_path, "m3-real-greedy", big)
    return [_summary(tmp_path, ["m2-f1-grid"], "grid"), _summary(tmp_path, ["m3-real-greedy"], "real")]


def test_no_truncated_and_no_not_done_loop(tmp_path, clean, capsys):
    out = tmp_path / "out"
    assert _main(tmp_path, clean, out) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert (s["format"], s["role"], s["exploratory"]) == (M.FORMAT, "check", False)
    assert s["export_inputs_truncated"] == {"m2-f1-grid": [], "m3-real-greedy": []}
    assert (s["not_done_total"], s["not_started_total"], s["replacements"]) == (0, 0, [])
    g = s["per_run"]["m2-f1-grid"]
    assert (g["config"], g["started"], g["done"], g["pending"], g["not_started"]) == (2, 2, 2, [], [])
    assert g["truncated_by_n"] == {"200": 0} and s["per_run"]["m3-real-greedy"]["loops_by_n"] == {"2000": 2}
    assert s["estimand_subsets"]["all"] and s["estimand_subsets"]["groups"] > 0
    assert any("no truncated loop: m2-f1-grid, m3-real-greedy" in c for c in s["conclusions"])
    assert any("no replacement" in c for c in s["conclusions"])
    lines = capsys.readouterr().out.splitlines()
    assert all(FIXED.match(x) for x in lines), lines
    assert lines[:5] == ["inputs: 2 summaries, 2 loop runs",
                         "run m2-f1-grid: config 2, started 2, done 2, pending 0, not started 0",
                         "run m3-real-greedy: config 2, started 2, done 2, pending 0, not started 0",
                         "export input runs with a truncated loop: none", "loops not done: 0"]
    assert len(lines) == 5 + len(M.OUTPUTS)


def test_a_truncated_export_loop_a_not_done_loop_and_one_never_started(tmp_path, capsys):
    tr = _truncated(draw=0)
    write_run(tmp_path, "m3-real-greedy", [tr, _loop(make_spec(None, draws=[1]), 3)])
    pend = _loop(make_spec(None, draws=[0], experiment="m2-other"), 4, info=False)  # no loop.json: not done
    write_run(tmp_path, "m2-other", [pend, _loop(make_spec(None, draws=[1], experiment="m2-other"), 5)])
    part = tmp_path / "committed" / "m2-other" / "partition.json"
    p = json.loads(part.read_text(encoding="utf-8"))
    p["loops"].append("pilot-ghost-never-started")
    part.write_text(json.dumps(p), encoding="utf-8")
    write_run(tmp_path, "m2-f1-grid", [_loop(make_spec(None, draws=[0]), 6)])
    paths = [_summary(tmp_path, ["m3-real-greedy"], "real"), _summary(tmp_path, ["m2-other"], "other"),
             _summary(tmp_path, ["m2-f1-grid"], "grid")]
    out = tmp_path / "out"
    assert _main(tmp_path, paths, out) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    tid = config.LoopSpec.from_json(tr[0]).loop_id
    pid = config.LoopSpec.from_json(pend[0]).loop_id
    assert s["export_inputs_truncated"] == {"m2-f1-grid": [], "m3-real-greedy": [tid]}
    r = s["per_run"]["m3-real-greedy"]
    assert r["truncated_by_n"] == {"200": 1} and r["truncated_loops"] == [tid] and r["done"] == 2
    o = s["per_run"]["m2-other"]
    assert (o["config"], o["started"], o["done"], o["pending"], o["not_started"]) == \
        (3, 2, 1, [pid], ["pilot-ghost-never-started"])
    assert (s["not_done_total"], s["not_started_total"]) == (1, 1)
    assert any("R45 part b" in c and "m3-real-greedy" in c for c in s["conclusions"])
    assert any("needs a new reader" in c for c in s["conclusions"])
    assert any("never started" in c for c in s["conclusions"])
    lines = capsys.readouterr().out.splitlines()
    assert all(FIXED.match(x) for x in lines), lines
    assert "export input runs with a truncated loop: m3-real-greedy" in lines and "loops not done: 1" in lines
    assert "run m2-other: config 3, started 2, done 1, pending 1, not started 1" in lines
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert tid in md and "What this does not show" in md


def test_a_missing_export_run_is_reported_as_not_given(tmp_path, clean, capsys):
    out = tmp_path / "out"
    assert _main(tmp_path, clean[:1], out) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["export_inputs_truncated"] == {"m2-f1-grid": [], "m3-real-greedy": None}
    assert any("not in the summaries given: m3-real-greedy" in c for c in s["conclusions"])
    lines = capsys.readouterr().out.splitlines()
    assert "export input runs not in the summaries: m3-real-greedy" in lines
    assert all(FIXED.match(x) for x in lines)


def test_a_run_in_two_summaries_counts_once_and_disagreement_is_refused(tmp_path, clean, capsys):
    both = _summary(tmp_path, ["m2-f1-grid", "m3-real-greedy"], "both")
    out = tmp_path / "out"
    assert _main(tmp_path, [*clean, both], out) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["per_run"]["m2-f1-grid"]["started"] == 2 and len(s["per_run"]["m2-f1-grid"]["summaries"]) == 2
    # a copy whose runs block disagrees
    bad = json.loads(both.read_text(encoding="utf-8"))
    bad["runs"]["m2-f1-grid"]["loops_done"] = 1
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(bad), encoding="utf-8")
    assert _main(tmp_path, [clean[0], p], tmp_path / "out2") == 2
    assert "different loop counts" in capsys.readouterr().err and not (tmp_path / "out2").exists()


def test_replacements_come_from_the_run_id_list(tmp_path, clean):
    rep = [{"run_id": "m3-real-greedy-r", "loop_id": "pilot-x", "replaces": "m3-real-greedy/pilot-x"}]
    out = tmp_path / "out"
    assert _main(tmp_path, clean, out, runlist=_runlist(tmp_path, rep, "rl.json")) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["replacements"] == rep and any("1 replacement(s)" in c for c in s["conclusions"])
    assert s["runlist"]["path"] == "rl.json"


def test_refusals(tmp_path, clean, capsys):
    # a sensitivity summary (loops left out)
    sens = json.loads(clean[0].read_text(encoding="utf-8"))
    sens["exclusion"] = {"left_out": []}
    p1 = tmp_path / "sens.json"
    p1.write_text(json.dumps(sens), encoding="utf-8")
    # not a loop summary
    p2 = tmp_path / "other.json"
    p2.write_text(json.dumps({"generated_by": "analysis/other.py"}), encoding="utf-8")
    # rows that do not match the runs block (a loop row removed)
    short = json.loads(clean[0].read_text(encoding="utf-8"))
    short["loops"] = short["loops"][:1]
    p3 = tmp_path / "short.json"
    p3.write_text(json.dumps(short), encoding="utf-8")
    # a malformed run-id list
    rl = tmp_path / "rl-bad.json"
    rl.write_text(json.dumps({"format": "x", "replacements": []}), encoding="utf-8")
    for i, (paths, runlist) in enumerate([([p1], None), ([p2], None), ([p3], None), (clean, rl),
                                          ([clean[0], clean[0]], None)]):
        assert _main(tmp_path, paths, tmp_path / f"o{i}", runlist=runlist) == 2, i
        assert not (tmp_path / f"o{i}").exists()
    existing = tmp_path / "exists"
    existing.mkdir()
    assert _main(tmp_path, clean, existing) == 2 and list(existing.iterdir()) == []
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.count("refused:") == 6 and str(tmp_path) not in cap.err


def test_estimand_subsets_are_checked_by_key(tmp_path, clean):
    s = json.loads(clean[0].read_text(encoding="utf-8"))
    del s["estimands"][0]["no_truncated_reads"]
    p = tmp_path / "nosub.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    out = tmp_path / "out"
    assert _main(tmp_path, [p, clean[1]], out) == 0
    sub = json.loads((out / "summary.json").read_text(encoding="utf-8"))["estimand_subsets"]
    assert not sub["all"] and sub["with_both_subsets"] == sub["groups"] - 1


def test_meta_json_and_no_absolute_or_temporary_path(tmp_path, clean):
    out = tmp_path / "out"
    assert _main(tmp_path, clean, out) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in ("git", "prereg_sha256", "inputs", "code_sha256", "started_utc", "finished_utc", "command", "packages",
              "exit_reason", "loop_runs"):
        assert k in meta, k
    assert [x["sha256"] for x in meta["inputs"]] == [M._sha_bytes(p.read_bytes()) for p in clean] + \
        [M._sha_bytes((tmp_path / "runlist.json").read_bytes())]
    assert meta["command"].startswith("uv run python -m analysis.m4_sensitivity --run-id m4-sens-test --summary ")
    for name in M.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and tmp_path.as_posix() not in text
        assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), name
