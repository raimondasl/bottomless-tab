"""Counting toward K (design §4.5, §5.9, §11): ``failures_count_toward_K`` true and false give the stop rule, the
budget line and the system sentence; nested K reads by t and by a; ``max_attempts``; truncated loops under each
``truncated_K_rule``."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from harness import config, prompt, records, rules
from harness.proposer import FIXTURES, ScriptedProposer
from loop_fakes import LoopKit

SCRIPT = ["valid_logistic_c.md", "syntax_error.md", "valid_spline.md", "no_code.md"]  # valid on odd attempts


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory):
    d = tmp_path_factory.mktemp("fixtures")
    for f in SCRIPT:
        shutil.copy(FIXTURES / f, d / f)
    (d / "count.json").write_text(json.dumps({"replies": [{"file": f} for f in SCRIPT]}), encoding="utf-8")
    return d


def run(tmp_path, loop_data, fixtures, **over):
    kit = LoopKit(tmp_path, loop_data, {"K": 4, **over})
    info = kit.loop(ScriptedProposer({"script": "count"}, fixtures=fixtures)).run()
    recs = kit.records()
    reqs = {r["a"]: records.read_json(kit.loop_dir() / "attempts" / f"a{r['a']:04d}" / "request.json")
            for r in recs if r["a"] > 0}
    return info, recs, reqs


def _budget(req) -> str:
    line = next(ln for ln in req["messages"][1]["content"].splitlines() if ln.startswith("Budget:"))
    return line.split(" Write")[0]


def test_failures_do_not_count_and_the_attempt_cap_truncates(tmp_path, loop_data, fixtures):
    info, recs, reqs = run(tmp_path, loop_data, fixtures, failures_count_toward_K=False, max_attempts=6)
    assert (info["exit_reason"], info["K_reached"], info["attempts"], info["truncated"]) == ("truncated", 3, 6, True)
    assert [r["k"] for r in recs] == [0, 1, 1, 2, 2, 3, 3] and [r["t"] for r in recs] == [0, 1, None, 2, None, 3,
                                                                                          None]
    assert [_budget(reqs[a]) for a in range(1, 7)] == [f"Budget: {k} of 4 proposals used." for k in
                                                       (0, 1, 1, 2, 2, 3)]
    assert prompt.FAILURE_SENTENCES[False] in reqs[1]["messages"][0]["content"]
    assert prompt.FAILURE_SENTENCES[True] not in reqs[1]["messages"][0]["content"]
    inc, ex = recs[-1]["incumbent_after"], info["exit_reason"]
    assert rules.read_at_K(recs, 2, exit_reason=ex)["incumbent"] == recs[4]["incumbent_after"]
    assert rules.read_at_K(recs, 4, exit_reason=ex) == {"incumbent": inc, "K_read": 4, "K_reached": 3,
                                                        "truncated": True}
    assert rules.read_at_K(recs, 4, "read_at_t_max", exit_reason=ex)["K_read"] == 3
    assert rules.read_at_K(recs, 4, "exclude", exit_reason=ex)["incumbent"] is None


def test_failures_do_not_count_and_the_loop_reaches_k(tmp_path, loop_data, fixtures):
    info, recs, _ = run(tmp_path, loop_data, fixtures, failures_count_toward_K=False, max_attempts=8)
    assert (info["exit_reason"], info["K_reached"], info["attempts"], info["valid"]) == ("done", 4, 7, 4)
    assert rules.read_at_K(recs, 4, exit_reason="done")["truncated"] is False


def test_failures_count(tmp_path, loop_data, fixtures):
    info, recs, reqs = run(tmp_path, loop_data, fixtures, failures_count_toward_K=True)
    assert (info["exit_reason"], info["K_reached"], info["attempts"], info["valid"]) == ("done", 4, 4, 2)
    assert [r["k"] for r in recs] == [0, 1, 2, 3, 4]
    assert [_budget(reqs[a]) for a in range(1, 5)] == [f"Budget: {k} of 4 proposals used." for k in (0, 1, 2, 3)]
    assert prompt.FAILURE_SENTENCES[True] in reqs[1]["messages"][0]["content"]
    assert rules.read_at_K(recs, 3, exit_reason="done")["incumbent"] == recs[3]["incumbent_after"]


def test_a_stopped_loop_below_k_is_not_read_as_truncated(tmp_path, loop_data, fixtures):
    """BRK-09: a loop paused or stopped with k < K is resumable, not truncated: no read above K_reached."""
    kit = LoopKit(tmp_path, loop_data, {"K": 4})
    kit.env.gate = lambda: "stopped by request" if len(kit.records()) > 3 else None
    info = kit.loop(ScriptedProposer({"script": "count"}, fixtures=fixtures)).run()
    recs = kit.records()
    assert (info["exit_reason"], info["done"], info["truncated"], info["K_reached"]) == ("stopped by request", False,
                                                                                         False, 2)
    assert rules.read_at_K(recs, 2, exit_reason=info["exit_reason"])["truncated"] is False  # below K_reached: fine
    for rule in rules.TRUNCATED_K_RULES:
        with pytest.raises(rules.LoopIncomplete):
            rules.read_at_K(recs, 4, rule, exit_reason=info["exit_reason"])
    paused = [{"a": a, "k": a, "incumbent_after": 0 if a < 3 else 3} for a in range(6)]  # paused at k = 5 of 10
    for reason in ("paused: infrastructure", "error", None):
        with pytest.raises(rules.LoopIncomplete):
            rules.read_at_K(paused, 10, "carry_forward", exit_reason=reason)
    assert rules.read_at_K(paused, 10, exit_reason="truncated")["incumbent"] == 3


def _synthetic(counting: str, n: int = 160, seed: int = 0) -> list[dict]:
    """Records of a loop with failures and acceptances, k by the given counting index."""
    g = np.random.default_rng(seed)
    recs, t, inc = [{"a": 0, "t": 0, "k": 0, "status": "valid", "accepted": True, "incumbent_after": 0}], 0, 0
    for a in range(1, n + 1):
        valid = g.random() > 0.3
        t += valid
        acc = valid and g.random() < 0.2
        inc = a if acc else inc
        recs.append({"a": a, "t": t if valid else None, "k": a if counting == "a" else t,
                     "status": "valid" if valid else "failed", "accepted": acc, "incumbent_after": inc})
    return recs


def test_nested_k_reads_by_t_and_by_a():
    for counting in ("t", "a"):
        recs = _synthetic(counting)
        for K in (10, 30, 100):
            got = rules.read_at_K(recs, K, exit_reason="done")
            if counting == "a":
                want = recs[K]["incumbent_after"]  # after the K-th attempt
            else:
                kth = next(r for r in recs if r["t"] == K)  # after the K-th valid proposal
                want = kth["incumbent_after"]
            assert got == {"incumbent": want, "K_read": K, "K_reached": recs[-1]["k"], "truncated": False}
    short = _synthetic("t", n=40)
    final = short[-1]["incumbent_after"]
    got = rules.read_at_K(short, 100, exit_reason="truncated")
    assert got["incumbent"] == final and got["truncated"]
    with pytest.raises(ValueError):
        rules.read_at_K(short, 10, "drop", exit_reason="truncated")
    assert set(rules.TRUNCATED_K_RULES) == set(config.CHOICES["truncated_K_rule"])
