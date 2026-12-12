"""M4 reading R54 (``analysis/m4_ops.py``), on synthetic loop summaries and records only.

Synthetic runs (``tests/synthetic_logs.py``) under the predict headroom rule, prefix-scored so that labels sit on both
the m_n prefix and the full private rows, are summarised by the frozen ``loop_summary.summarise`` and written by its
``write``. Checked: each table equals ``loop_summary.ops()`` (and the mixed-settings flags their summary's); the
per-loop headroom counts equal the records counted by hand and add up to ops' group counts; the label-rows split and
the would-accept share from raw records equal hand counts (an unresolved label counted apart); a loop in two
summaries is listed once; refusals (mixed namespaces in --loops-run, a sensitivity summary, a file that is not a loop
summary, a summary given twice, an existing --out); the exploratory label; meta.json; fixed console lines; no
absolute or temporary path in any output.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace

import numpy as np
import pytest

from analysis import loop_summary as LS
from analysis import m4_ops as M
from harness import config
from synthetic_logs import EDIT, make_spec, simulate, write_run

FIXED = re.compile(r"^(inputs: \d+ summaries, \d+ raw loop runs|wrote \S+ sha256 [0-9a-f]{64})$")
PREFIX = {"F1": "accepted_or_near_delta", "default": "near_delta"}
SLOW = replace(EDIT, p_slow=0.4)


def _spec(draw: int, headroom: float | None = 0.8, namespace: str = "main", **over) -> dict:
    kw = {"accept_predict_headroom": headroom} if headroom is not None else {}
    return make_spec(None, namespace=namespace, draws=[draw], full_scoring=PREFIX, **kw, **over)


def _loop(spec: dict, seed: int, unresolved: int | None = None) -> tuple:
    recs, arrays, info = simulate(SLOW, spec, np.random.default_rng(seed))
    if unresolved is not None:  # one valid proposal's label left unresolved (a near-δ rescore time-out, §9.3)
        r = next(x for x in recs[unresolved:] if x["status"] == "valid")
        r["label_status"] = "unresolved"
    return spec, recs, arrays, info


@pytest.fixture
def agent(tmp_path):
    """Run "agent": loops d0 and d1 under the rule at 0.8 (d1 with one unresolved label), d2 without the rule."""
    loops = [_loop(_spec(0), 1), _loop(_spec(1), 2, unresolved=3), _loop(_spec(2, headroom=None), 3)]
    write_run(tmp_path, "agent", loops)
    return loops


def _summary(root, run_ids, name: str, **kw):
    s = LS.summarise(run_ids, raw_root=root / "raw", committed_root=root / "committed", ref_root=root / "no-refs", **kw)
    out = root / "summaries" / name
    LS.write(s, out, root / "committed", "test", per_run_loops=False)
    return s, out / "summary.json"


def _main(root, summaries, out, *extra) -> int:
    args = ["--run-id", "m4-ops-test"]
    for p in summaries:
        args += ["--summary", str(p)]
    return M.main(args + list(extra) + ["--raw-root", str(root / "raw"), "--committed-root", str(root / "committed"),
                                        "--out", str(out)])


def _read(out) -> dict:
    return json.loads((out / "summary.json").read_text(encoding="utf-8"))


def _rt(x):
    return json.loads(json.dumps(LS.committed(x)))


def test_each_table_equals_loop_summarys_ops_and_flags(tmp_path, agent, capsys):
    s, path = _summary(tmp_path, ["agent"], "agent")
    out = tmp_path / "out"
    assert _main(tmp_path, [path], out) == 0
    t = _read(out)["summaries"][0]
    assert t["ops"] == _rt(LS.ops(s["loops"])) == _rt(s["ops"])
    assert {o["scope"] for o in t["ops"]} == {"group", "variant"}
    for k in ("headroom_mix", "machine_mix", "joint_hashes"):
        assert t[k] == _rt(s[k]), k
    assert t["headroom_mix"]["variants"]  # the d2 loop ran without the rule: the variant is flagged, never refused
    assert (t["run_ids"], t["namespaces"], t["exploratory"]) == (["agent"], ["main"], False)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "inputs: 1 summaries, 0 raw loop runs" and all(FIXED.match(x) for x in lines)
    assert len(lines) == 1 + len(M.OUTPUTS)


def test_per_loop_headroom_equals_the_records_and_adds_up_to_ops(tmp_path, agent):
    s, path = _summary(tmp_path, ["agent"], "agent")
    out = tmp_path / "out"
    assert _main(tmp_path, [path], out) == 0
    res = _read(out)
    rows = {r["loop_id"]: r for r in res["per_loop_headroom"]}
    with_rule = [lp for lp in agent if lp[0].get("accept_predict_headroom") is not None]
    assert set(rows) == {config.LoopSpec.from_json(sp).loop_id for sp, *_ in with_rule}
    assert res["agent_loops_without_headroom_rule"] == 1
    for sp, recs, _, _ in with_rule:
        r = rows[config.LoopSpec.from_json(sp).loop_id]
        valid = [x for x in recs if x["a"] > 0 and x["status"] == "valid"]
        blocked = [x for x in valid if x["accept_blocked"]]
        assert (r["valid"], r["headroom_blocked"], r["headroom_blocked_would_accept"]) == \
            (len(valid), len(blocked), sum(bool(x["would_accept"]) for x in blocked))
        assert r["headroom_blocked_share_of_valid"] == len(blocked) / len(valid)
        assert r["accept_predict_headroom"] == 0.8 and "would_accept" not in r  # no raw records read
    assert sum(r["headroom_blocked"] for r in rows.values()) > 0
    group = [o for o in res["summaries"][0]["ops"] if o["scope"] == "group"]
    assert len(group) == 1
    assert sum(r["headroom_blocked"] for r in rows.values()) == group[0]["headroom_blocked"]
    assert sum(r["headroom_blocked_would_accept"] for r in rows.values()) == group[0]["headroom_blocked_would_accept"]
    md = (out / "summary.md").read_text(encoding="utf-8")
    assert "needs `--loops-run`" in md and "pooled over instances" in md  # PREREG.md:571's share is not computed


def test_label_rows_split_and_would_accept_share_from_raw_records(tmp_path, agent, capsys):
    _, path = _summary(tmp_path, ["agent"], "agent")
    out = tmp_path / "out"
    assert _main(tmp_path, [path], out, "--loops-run", "agent") == 0
    res = _read(out)
    lr = res["label_rows"]
    assert (lr["loops_runs"], lr["namespaces"], lr["done_loops"]) == (["agent"], ["main"], 3)
    hand: dict = {}
    for sp, recs, _, _ in agent:
        full = recs[0]["T_rows"]
        for x in recs:
            if x["a"] == 0 or x["status"] != "valid":
                continue
            g = hand.setdefault("full" if x["label_rows"] == full else "prefix",
                                {"valid": 0, "labelled": 0, "improving": 0, "unresolved": 0, "values": set()})
            g["valid"] += 1
            g["values"].add(x["label_rows"])
            if x["label_status"] == "unresolved":
                g["unresolved"] += 1
            else:
                g["labelled"] += 1
                g["improving"] += bool(x["label"])
    assert set(hand) == {"full", "prefix"}  # labels on both row sets
    got = {g["label_rows_class"]: g for g in lr["groups"]}
    assert set(got) == set(hand)
    for cls, h in hand.items():
        g = got[cls]
        assert (g["valid"], g["labelled"], g["improving"], g["unresolved"]) == \
            (h["valid"], h["labelled"], h["improving"], h["unresolved"])
        assert g["label_rows_values"] == sorted(h["values"]) and g["p_label"] == h["improving"] / h["labelled"]
        assert (g["arm"], g["n_val"], g["loops"]) == ("F1", 200, 3)
    assert sum(g["unresolved"] for g in got.values()) == 1
    assert got["prefix"]["label_rows_values"] == [2000] and got["full"]["label_rows_values"] == [4000]
    for sp, recs, _, _ in agent:
        if sp.get("accept_predict_headroom") is None:
            continue
        r = next(x for x in res["per_loop_headroom"] if x["loop_id"] == config.LoopSpec.from_json(sp).loop_id)
        w = sum(x["would_accept"] is True for x in recs if x["a"] > 0 and x["status"] == "valid")
        assert r["would_accept"] == w
        assert r["headroom_blocked_would_accept_share_of_would_accept"] == r["headroom_blocked_would_accept"] / w
    assert "needs `--loops-run`" not in (out / "summary.md").read_text(encoding="utf-8")
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "inputs: 1 summaries, 1 raw loop runs" and all(FIXED.match(x) for x in lines)
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    lid = config.LoopSpec.from_json(agent[0][0]).loop_id
    got_in = {x["path"]: x["sha256"] for x in meta["inputs"]}
    p = tmp_path / "raw" / "agent" / "loops" / lid / "proposals.jsonl"
    assert got_in[f"<raw-root>/agent/loops/{lid}/proposals.jsonl"] == M._sha_bytes(p.read_bytes())


def test_a_loop_in_two_summaries_is_listed_once(tmp_path, agent):
    _, p1 = _summary(tmp_path, ["agent"], "one")
    write_run(tmp_path, "agent2", [_loop(_spec(5), 9)])
    _, p2 = _summary(tmp_path, ["agent", "agent2"], "two")
    out = tmp_path / "out"
    assert _main(tmp_path, [p1, p2], out) == 0
    res = _read(out)
    keys = [(r["run_id"], r["loop_id"]) for r in res["per_loop_headroom"]]
    assert len(keys) == len(set(keys)) == 3 and len(res["summaries"]) == 2


def test_refusals(tmp_path, agent, capsys):
    _, path = _summary(tmp_path, ["agent"], "agent")
    write_run(tmp_path, "pilot-run", [_loop(_spec(0, namespace="pilot"), 4)])
    sens = json.loads(path.read_text(encoding="utf-8"))
    sens["exclusion"] = {"left_out": []}
    p1 = tmp_path / "sens.json"
    p1.write_text(json.dumps(sens), encoding="utf-8")
    p2 = tmp_path / "other.json"
    p2.write_text(json.dumps({"generated_by": "analysis/loop_replay.py"}), encoding="utf-8")
    cases = [([path], ["--loops-run", "agent", "--loops-run", "pilot-run"]),  # namespaces pooled
             ([path], ["--loops-run", "missing"]), ([p1], []), ([p2], []), ([path, path], [])]
    for i, (paths, extra) in enumerate(cases):
        assert _main(tmp_path, paths, tmp_path / f"o{i}", *extra) == 2, i
        assert not (tmp_path / f"o{i}").exists()
    existing = tmp_path / "exists"
    existing.mkdir()
    assert _main(tmp_path, [path], existing) == 2 and list(existing.iterdir()) == []
    cap = capsys.readouterr()
    assert cap.out == "" and cap.err.count("refused:") == 6 and str(tmp_path) not in cap.err
    assert "namespaces" in cap.err


def test_an_exploratory_summary_makes_the_output_exploratory(tmp_path, agent):
    write_run(tmp_path, "pilot-run", [_loop(_spec(0, namespace="pilot"), 4)])
    _, path = _summary(tmp_path, ["agent", "pilot-run"], "pooled", exploratory=True)
    out = tmp_path / "out"
    assert _main(tmp_path, [path], out) == 0
    res = _read(out)
    assert res["exploratory"] and res["summaries"][0]["exploratory"]
    assert "EXPLORATORY" in (out / "summary.md").read_text(encoding="utf-8")
    assert json.loads((out / "meta.json").read_text(encoding="utf-8"))["exploratory"] is True


def test_meta_json_and_no_absolute_or_temporary_path(tmp_path, agent):
    _, path = _summary(tmp_path, ["agent"], "agent")
    out = tmp_path / "out"
    assert _main(tmp_path, [path], out, "--loops-run", "agent") == 0
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    for k in ("git", "prereg_sha256", "inputs", "code_sha256", "started_utc", "finished_utc", "command", "packages",
              "exit_reason", "loop_runs_in_summaries", "loops_runs"):
        assert k in meta, k
    assert meta["inputs"][0] == {"path": "summary.json", "sha256": M._sha_bytes(path.read_bytes())}
    assert meta["command"].startswith("uv run python -m analysis.m4_ops --run-id m4-ops-test --summary ")
    res = _read(out)
    assert "Claude's proposal" in res["statistics"]["status"] and res["role"] == "descriptive"
    for name in M.OUTPUTS:
        text = (out / name).read_text(encoding="utf-8")
        assert str(tmp_path) not in text and tmp_path.as_posix() not in text
        assert not re.search(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]", text), name
