"""M4 reading R32 with Gap 22a's fix (``analysis/m4_gated_counts.py``), on synthetic gated loops only.

- a fake-sandbox run of an F1 loop and two gated loops (fresh-seed, train-CV), as ``tests/test_gated_arms.py`` builds
  them on the ``loop_data`` fixture: the F1 loop is skipped, and every group's sums equal the counts made by hand from
  the loops' own proposals.jsonl (and the fresh-seed loop's equal ``test_gated_arms``' known values);
- hand-built gated records with known sums and shares, a not-done loop (counted in the all-loops sums, left out of the
  done-only ones) and a group with nothing judged;
- rows.jsonl equals ``analysis.gated_summary``'s stdout rows; the console holds the fixed lines only;
- refusals: mixed namespaces, an existing ``--out`` (even an empty one), runs with no gated loop;
- meta.json's fields, its input sha256s, and no absolute or temporary path in any output.
"""

from __future__ import annotations

import json
import re

import pytest

from analysis import gated_summary as GS
from analysis import m4_gated_counts as M
from gate_fakes import logistic
from harness import config, records, runner
from harness.proposer import FIXTURES, ScriptedProposer
from loop_fakes import config_dict, roots
from synthetic_logs import make_spec, write_run

FRESH, CV = "F1-fresh-seed", "F1-train-cv"
SPLINE = (FIXTURES / "valid_spline.md").read_text(encoding="utf-8")
FIXED = re.compile(r"^(inputs: \d+ loop run\(s\), \d+ gated loop\(s\)|wrote \S+ sha256 [0-9a-f]{64})$")


def _directive(text: str, extra: dict) -> str:
    head, sep, rest = text.partition("# fake-sandbox: {")
    assert sep
    return head + sep + json.dumps(extra)[1:-1] + ", " + rest


def _proposer_files(folder, replies: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(replies, start=1):
        (folder / f"a{i}.md").write_text(text, encoding="utf-8", newline="\n")
    (folder / "s.json").write_text(json.dumps({"replies": [{"file": f"a{i}.md"} for i in range(1, len(replies) + 1)]}),
                                   encoding="utf-8")


def _run(tmp, raw, committed, run_id, *extra):
    return M.main(["--run-id", run_id, *extra, "--raw-root", str(raw), "--committed-root", str(committed)])


# a fake-sandbox gated run -------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def sandbox_run(loop_data, tmp_path_factory):
    """One run of an F1 loop and two gated loops (n = 200, K = 3): a1 improves on the starter; a2 improves on a1 but
    every fresh-seed unit of its code fails; a3 is worse (``test_gated_arms``' runner test, with the CV arm added)."""
    tmp = tmp_path_factory.mktemp("m4gated")
    rts = roots(tmp)
    replies = [logistic(0.3), _directive(logistic(0.25), {"predict": {"A": "error"}}), SPLINE]
    cfg = config.parse_config(config_dict(arms=["F1", FRESH, CV], K=3, max_attempts=6))
    folders = {s.loop_id: tmp / f"fx-{s.arm}" for s in cfg.loops}
    for s in cfg.loops:
        _proposer_files(folders[s.loop_id], replies)
    out = runner.Session(cfg, "gated", runner.Options(fake_sandbox=True), rts, loop_data,
                         proposer_factory=lambda s: ScriptedProposer({"script": "s"}, fixtures=folders[s.loop_id])
                         ).run()
    assert out["exit_reason"] == "done"
    return {"tmp": tmp, "raw": rts.raw, "committed": rts.committed, "loops": {s.arm: s.loop_id for s in cfg.loops}}


def _by_hand(recs: list[dict]) -> dict:
    """The gate counts and outcome classes of one loop, counted from its records directly."""
    sums = {"greedy_accepted": 0, "gate_accepted": 0, "gate_blocked": 0, "with_failed_units": 0,
            "gate_cpu_seconds": 0.0, "gate_fits": 0}
    classes = dict.fromkeys(GS.EDIT_CLASSES, 0)
    for r in recs:
        if r["gate_accept"] is not None:
            sums["greedy_accepted"] += 1
            sums["gate_accepted"] += r["gate_accept"] is True
            failures = r["gate_failures"] or {}
            sums["with_failed_units"] += any(v > 0 for v in failures.values())
        sums["gate_blocked"] += r["gate_blocked"] is True
        sums["gate_cpu_seconds"] += r["gate_cpu_seconds"] or 0.0
        sums["gate_fits"] += r["gate_fits"] or 0
        if r["a"] == 0:
            classes["index0"] += 1
        elif r["status"] != "valid":
            classes["failed"] += 1
        elif r["accepted"]:
            classes["accepted"] += 1
        elif r["accept_blocked"]:
            classes["headroom_blocked"] += 1
        elif r["gate_blocked"]:
            classes["gate_blocked"] += 1
        else:
            classes["greedy_rejected"] += 1
    return {"sums": sums, "classes": classes}


def test_the_sums_equal_the_hand_counted_records_and_the_f1_loop_is_skipped(sandbox_run, tmp_path, capsys):
    r = sandbox_run
    out = tmp_path / "out"
    assert _run(tmp_path, r["raw"], r["committed"], "m4-gc-test", "--loops-run", "gated", "--out", str(out)) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = [json.loads(x) for x in (out / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert {x["loop_id"] for x in rows} == {r["loops"][FRESH], r["loops"][CV]}  # the F1 loop is skipped
    assert (s["format"], s["namespace"], s["gated_loops"], s["role"], s["exploratory"]) == \
        (M.FORMAT, "pilot", 2, "descriptive", False)
    assert [(g["arm"], g["gate"], g["n_val"], g["loops"], g["loops_done"]) for g in s["groups"]] == \
        [(FRESH, "fresh-seed", 200, 1, 1), (CV, "train-cv", 200, 1, 1)]
    for g in s["groups"]:
        recs = records.read_jsonl(r["raw"] / "gated" / "loops" / r["loops"][g["arm"]] / "proposals.jsonl")
        hand = _by_hand(recs)
        assert {k: v for k, v in g["sums"].items() if k != "gate_cpu_seconds"} == \
            {k: v for k, v in hand["sums"].items() if k != "gate_cpu_seconds"}
        assert g["sums"]["gate_cpu_seconds"] == pytest.approx(hand["sums"]["gate_cpu_seconds"])
        assert g["classes"] == hand["classes"] and sum(g["classes"].values()) == len(recs)
        ga = hand["sums"]["greedy_accepted"]
        assert g["shares"] == {"gate_accepted_of_greedy_accepted": hand["sums"]["gate_accepted"] / ga,
                               "gate_blocked_of_greedy_accepted": hand["sums"]["gate_blocked"] / ga,
                               "with_failed_units_of_greedy_accepted": hand["sums"]["with_failed_units"] / ga}
    fresh = s["groups"][0]["sums"]  # test_gated_arms' known values for this loop
    assert (fresh["greedy_accepted"], fresh["gate_accepted"], fresh["gate_blocked"], fresh["with_failed_units"],
            fresh["gate_fits"]) == (2, 1, 1, 1, 9)
    lines = capsys.readouterr().out.splitlines()
    assert lines and all(FIXED.match(x) for x in lines), lines
    assert lines[0] == "inputs: 1 loop run(s), 2 gated loop(s)" and len(lines) == 1 + len(M.OUTPUTS)


def test_rows_jsonl_equals_gated_summarys_stdout_rows(sandbox_run, tmp_path, capsys):
    r = sandbox_run
    out = tmp_path / "out"
    assert _run(tmp_path, r["raw"], r["committed"], "m4-gc-test", "--loops-run", "gated", "--out", str(out)) == 0
    capsys.readouterr()
    assert GS.main(["--run-id", "gated", "--raw-root", str(r["raw"]), "--committed-root", str(r["committed"])]) == 0
    printed = json.loads(capsys.readouterr().out)
    lines = [json.loads(x) for x in (out / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert lines == sorted(printed, key=lambda x: (x["run_id"], x["loop_id"]))


# hand-built gated loops -----------------------------------------------------------------------------------------------
def _grec(a: int, *, status="valid", accepted=False, accept_blocked=None, gate_accept=None, gate_blocked=False,
          failures=None, cpu=None, fits=None) -> dict:
    """The record fields ``gated_summary`` reads, for a hand-built gated loop."""
    return {"a": a, "status": status, "accepted": accepted, "accept_blocked": accept_blocked,
            "gate_accept": gate_accept, "gate_blocked": gate_blocked, "gate_failures": failures,
            "gate_cpu_seconds": cpu, "gate_fits": fits}


def _info(done: bool = True) -> dict:
    return {"exit_reason": "done" if done else None, "done": done, "truncated": False}


def _hand_loops(namespace: str = "main") -> list[tuple]:
    """Loop A (fresh-seed, d0): one accepted, one gate-blocked with a failed unit, one greedy-rejected, one failed, one
    headroom-blocked. Loop B (fresh-seed, d1): two accepted, one with a failed parent unit. Loop C (train-CV, d0, not
    done): one gate-blocked with a failed unit. Loop D (F1): skipped. Loop E (fresh-seed, n = 2,000): nothing judged."""
    def spec(arm, draw=0, n=200):
        return make_spec(None, namespace=namespace, arms=[arm], draws=[draw], n_val=[n])
    i0 = _grec(0, accepted=True)
    ok = {"child": 0, "parent": 0}
    a = [i0, _grec(1, accepted=True, gate_accept=True, failures=ok, cpu=2.0, fits=6),
         _grec(2, gate_accept=False, gate_blocked=True, failures={"child": 1, "parent": 0}, cpu=1.0, fits=3),
         _grec(3), _grec(4, status="failed"), _grec(5, accept_blocked="predict_headroom")]
    b = [i0, _grec(1, accepted=True, gate_accept=True, failures={"child": 0, "parent": 1}, cpu=0.5, fits=3),
         _grec(2, accepted=True, gate_accept=True, failures=ok, cpu=1.5, fits=3)]
    c = [i0, _grec(1, gate_accept=False, gate_blocked=True, failures={"child": 1, "parent": 0}, cpu=4.0, fits=5)]
    d = [i0, _grec(1, accepted=True)]
    e = [i0, _grec(1)]
    return [(spec(FRESH, 0), a, {}, _info()), (spec(FRESH, 1), b, {}, _info()), (spec(CV, 0), c, {}, _info(False)),
            (spec("F1", 0), d, {}, _info()), (spec(FRESH, 0, 2000), e, {}, _info())]


def test_hand_built_sums_shares_and_classes(tmp_path, capsys):
    write_run(tmp_path, "hand-main", _hand_loops())
    out = tmp_path / "out"
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-hand", "--loops-run", "hand-main",
                "--out", str(out)) == 0
    s = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert s["namespace"] == "main" and s["gated_loops"] == 4
    g = {(x["arm"], x["n_val"]): x for x in s["groups"]}
    assert list(g) == [(FRESH, 200), (FRESH, 2000), (CV, 200)]
    f = g[(FRESH, 200)]
    assert (f["loops"], f["loops_done"]) == (2, 2)
    assert f["sums"] == {"greedy_accepted": 4, "gate_accepted": 3, "gate_blocked": 1, "with_failed_units": 2,
                         "gate_cpu_seconds": 5.0, "gate_fits": 15}
    assert f["classes"] == {"index0": 2, "failed": 1, "greedy_rejected": 1, "headroom_blocked": 1, "gate_blocked": 1,
                            "accepted": 3}
    assert f["shares"] == {"gate_accepted_of_greedy_accepted": 0.75, "gate_blocked_of_greedy_accepted": 0.25,
                           "with_failed_units_of_greedy_accepted": 0.5} and f["shares_label"] == "descriptive"
    c = g[(CV, 200)]
    assert (c["loops"], c["loops_done"], c["gate"]) == (1, 0, "train-cv")  # a loop not done is counted, and said so
    assert c["sums"] == {"greedy_accepted": 1, "gate_accepted": 0, "gate_blocked": 1, "with_failed_units": 1,
                         "gate_cpu_seconds": 4.0, "gate_fits": 5}
    assert c["shares"] == {"gate_accepted_of_greedy_accepted": 0.0, "gate_blocked_of_greedy_accepted": 1.0,
                           "with_failed_units_of_greedy_accepted": 1.0}
    # done loops alone: equal to the all-loops block where every loop is done; empty for the not-done loop's group
    assert {k: f["done_only"][k] for k in ("loops", "sums", "classes", "shares")} == \
        {"loops": 2, "sums": f["sums"], "classes": f["classes"], "shares": f["shares"]}
    cd = c["done_only"]
    assert cd["loops"] == 0 and set(cd["sums"].values()) == {0} and set(cd["classes"].values()) == {0}
    assert set(cd["shares"].values()) == {None} and cd["shares_label"] == "descriptive"
    e = g[(FRESH, 2000)]
    assert e["sums"]["greedy_accepted"] == 0 and set(e["shares"].values()) == {None}
    assert "Claude's proposal" in s["statistics"]["status"] and set(s["statistics"]) >= {"groups", "sums", "shares"}
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "What this does not show" in md and "Descriptive" in md and "## Done loops only" in md
    assert "done_only" in s["statistics"]
    assert all(FIXED.match(x) for x in capsys.readouterr().out.splitlines())


def test_meta_json_and_no_absolute_or_temporary_path(tmp_path):
    write_run(tmp_path, "hand-main", _hand_loops())
    out = tmp_path / "out"
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-hand", "--loops-run", "hand-main",
                "--out", str(out)) == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in ("git", "prereg_sha256", "inputs", "code_sha256", "started_utc", "finished_utc", "command", "packages",
              "exit_reason", "n_val", "draws", "arms", "instances", "card_hashes"):
        assert k in meta, k
    assert set(meta["git"]) >= {"commit", "dirty_tracked"}
    assert meta["code_sha256"]["analysis/gated_summary.py"] == M._sha_file(M.REPO_ROOT / "analysis/gated_summary.py")
    assert re.fullmatch(r"[0-9a-f]{64}", meta["prereg_sha256"])
    loop_a = make_spec(None, namespace="main", arms=[FRESH], draws=[0], n_val=[200])
    lid = config.LoopSpec.from_json(loop_a).loop_id
    want = f"<raw-root>/hand-main/loops/{lid}/proposals.jsonl"
    got = {x["path"]: x["sha256"] for x in meta["inputs"]}
    assert got[want] == M._sha_file(tmp_path / "raw" / "hand-main" / "loops" / lid / "proposals.jsonl")
    assert "<committed-root>/hand-main/partition.json" in got
    f1 = config.LoopSpec.from_json(make_spec(None, namespace="main", arms=["F1"], draws=[0], n_val=[200])).loop_id
    assert not any(f"/{f1}/" in p for p in got)  # the skipped F1 loop's files are not inputs of the rows
    assert meta["command"].startswith("uv run python -m analysis.m4_gated_counts --run-id m4-gc-hand")
    for name in M.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and tmp_path.as_posix() not in text
        assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), name


# refusals -------------------------------------------------------------------------------------------------------------
def test_mixed_namespaces_are_refused(tmp_path, capsys):
    write_run(tmp_path, "hand-main", _hand_loops("main"))
    write_run(tmp_path, "hand-pilot", _hand_loops("pilot")[:1])
    out = tmp_path / "out"
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-mixed", "--loops-run", "hand-main",
                "--loops-run", "hand-pilot", "--out", str(out)) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and "namespaces" in cap.err and not out.exists()
    # each namespace alone is accepted
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-pilot", "--loops-run", "hand-pilot",
                "--out", str(tmp_path / "pilot")) == 0


def test_an_existing_out_is_refused_even_when_empty(tmp_path, capsys):
    write_run(tmp_path, "hand-main", _hand_loops())
    out = tmp_path / "out"
    out.mkdir()
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-hand", "--loops-run", "hand-main",
                "--out", str(out)) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and "exists" in cap.err and list(out.iterdir()) == []


def test_runs_without_a_gated_loop_or_records_are_refused(tmp_path, capsys):
    write_run(tmp_path, "only-f1", [_hand_loops()[3]])
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-none", "--loops-run", "only-f1",
                "--out", str(tmp_path / "a")) == 2
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "m4-gc-none", "--loops-run", "missing",
                "--out", str(tmp_path / "b")) == 2
    assert _run(tmp_path, tmp_path / "raw", tmp_path / "committed", "../bad", "--loops-run", "only-f1",
                "--out", str(tmp_path / "c")) == 2
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.count("refused:") == 3 and str(tmp_path) not in cap.err
    assert not any((tmp_path / x).exists() for x in "abc")
