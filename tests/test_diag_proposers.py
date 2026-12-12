"""analysis/diag_proposers.py (exploratory): the per-variant table, the real-improvement count against the δ headroom
term, the per-call costs, the K = 100 projection with the 150-attempt cap, the grid projection, and the check against
summary.md, on synthetic units whose summary.md is written by the diagnostic's own ``summarise``; and the committed
outputs are what the script writes from the committed run.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import shutil
import sys

import pytest

from bottomless.seeds import REPO_ROOT
from harness import diag, llm

spec = importlib.util.spec_from_file_location("diag_proposers", REPO_ROOT / "analysis" / "diag_proposers.py")
dp = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = dp
spec.loader.exec_module(dp)

DELTA = {"inst-a": 0.002, "inst-b": 0.010}


def prompt(i: int) -> dict:
    return {"id": f"L/a{i:04d}", "loop_id": "L", "a": i, "b_refused": None, "parent": {"V_ll": 0.5, "T_ll": 0.6},
            "orig": {"status": "valid", "failure_stage": None, "failure_kind": None, "cause": None, "V_ll": 0.45,
                     "T_ll": 0.58, "accepted": True}}


def unit(v: str, i: int, *, failed: bool = False, dT: float | None = 0.005, inst: str = "inst-a",
         lst: float = 0.001, prov: float | None = None, usage: bool = True, status: str | None = None) -> dict:
    """A units.jsonl line: valid with dT (incumbent T 0.6), or failed in train."""
    st = status or ("failed" if failed else "valid")
    T = None if st != "valid" or dT is None else 0.6 - dT
    return {"unit": f"{v}/L/a{i:04d}", "variant": v, "prompt": f"L/a{i:04d}", "instance_id": inst, "status": st,
            "failure_stage": "train" if st == "failed" else None, "failure_kind": "train_error" if st == "failed"
            else None, "cause": "library_api" if st == "failed" else None, "V_ll": None if T is None else T - 0.01,
            "T_ll": T, "dV": None if T is None else 0.5 - (T - 0.01), "dT_ll": None if T is None else dT,
            "would_accept": st == "valid", "calls": 1, "worst_case_rows": 0 if usage else 1,
            "cost_usd": lst if usage else 0.01,
            "call": {"cost_usd_list": lst if usage else 0.0, "cost_usd_provider": prov if usage else None,
                     "output_tokens": 100, "reasoning_tokens": 50, "seconds": 2.0, "model_requested": "m",
                     "model_returned": "m", "served_tier": "default",
                     "flags": [] if usage else [llm.USAGE_MISSING]}}


def make_run(tmp_path, units: list[dict], n_prompts: int = 4, summary: str | None = None):
    """A run folder with meta.json, units.jsonl and the summary.md the diagnostic writes for them."""
    d = tmp_path / "diag" / "run-x"
    d.mkdir(parents=True)
    variants = list(dict.fromkeys(u["variant"] for u in units))
    meta = {"run_id": "run-x", "source_run": "s", "args": {"per_loop": n_prompts, "frontier_prompts": 2},
            "variants": {v: {"setting": f"setting of {v}"} for v in diag.VARIANTS if v in variants}}
    sample = [prompt(i) for i in range(1, n_prompts + 1)]
    (d / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (d / "units.jsonl").write_text("".join(json.dumps(u) + "\n" for u in units), encoding="utf-8")
    (d / "summary.md").write_text(summary if summary is not None else diag.summarise(meta, sample, units),
                                  encoding="utf-8")
    delta = tmp_path / "delta.csv"
    with delta.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance_id", "family", "card_hash", "headroom_nats", "mc_se_headroom", "ref_name",
                    "delta_headroom_term"])
        for k, x in DELTA.items():
            w.writerow([k, "fam", "h", x * 100, 0.001, "ref", x])
    return d, delta


def run(d, delta) -> int:
    return dp.main(["--run", d.name, "--root", str(d.parent), "--delta", str(delta)])


UNITS = [
    # v0: 1 failure in 4; valid dT 0.005 > 0.002 (real), 0.002 = 0.002 (not: strictly above), -0.01 on inst-b
    unit("v0", 1, failed=True), unit("v0", 2, dT=0.005), unit("v0", 3, dT=0.002), unit("v0", 4, dT=-0.01, inst="inst-b"),
    # v7s: half fail (projection 200 attempts: over the cap); provider cost below list (a promotion)
    unit("v7s", 1, failed=True, lst=0.02, prov=0.0125), unit("v7s", 2, failed=True, lst=0.02, prov=0.0125),
    unit("v7s", 3, dT=0.02, inst="inst-b", lst=0.02, prov=0.0125), unit("v7s", 4, dT=0.005, inst="inst-b", lst=0.02,
                                                                        prov=0.0125),
    # v8s: no failure; no provider cost (billed estimate = list); one call without usage left out of the means
    unit("v8s", 1, dT=0.003, lst=0.0008), unit("v8s", 2, dT=0.003, lst=0.0008), unit("v8s", 3, dT=0.001, lst=0.0008),
    unit("v8s", 4, dT=0.004, lst=0.0016, usage=False),
    # v4s (on the first two prompts): an API error is not counted
    unit("v4s", 1, dT=0.03, lst=0.015), unit("v4s", 2, status="api_error", lst=0.015)]


def test_wilson_is_the_diagnostics():
    for k, n in ((0, 10), (3, 10), (6, 40), (12, 40), (40, 40), (2, 4)):
        assert dp.wilson(k, n) == pytest.approx(diag.wilson(k, n), abs=1e-12)
    assert dp.wilson(0, 0) is None and dp.rate_text(6, 40) == "6/40 = 0.15 [0.07, 0.29]"
    assert dp.USAGE_MISSING == llm.USAGE_MISSING and dp.DELTA_CSV == diag.rules.DELTA_FLOOR_CSV


def test_the_per_variant_numbers_on_a_hand_worked_example(tmp_path):
    d, delta = make_run(tmp_path, UNITS)
    assert run(d, delta) == 0
    rs = {r["variant"]: r for r in csv.DictReader((d / "proposers.csv").open(encoding="utf-8"))}
    assert list(rs) == ["v0", "v4s", "v7s", "v8s"]  # the diagnostic's order
    v0, v7s, v8s, v4s = rs["v0"], rs["v7s"], rs["v8s"], rs["v4s"]
    # failures among valid and failed units; real improvements: dT strictly above the instance's term
    assert (v0["units"], v0["failures"], v0["valid"], v0["real_improvements"]) == ("4", "1", "3", "1")
    assert float(v0["real_share_of_units"]) == 0.25 and float(v0["real_share_of_valid"]) == pytest.approx(1 / 3)
    assert float(v0["mean_dT_valid"]) == pytest.approx((0.005 + 0.002 - 0.01) / 3)
    assert (v7s["real_improvements"], v8s["real_improvements"]) == ("1", "3")  # inst-b's 0.01; inst-a's 0.002
    assert (v4s["units"], v4s["failures"], v4s["valid"]) == ("1", "0", "1")  # the API error is left out
    # $ per call: billed = the provider's cost where reported, else list; a call without usage is left out
    assert float(v7s["usd_per_call_billed_est"]) == 0.0125 and float(v7s["usd_per_call_list"]) == 0.02
    assert v7s["billed_est_source"] == "provider" and v8s["billed_est_source"] == "list"
    assert float(v8s["usd_per_call_list"]) == pytest.approx(0.0008) and v8s["priced_calls"] == "3"
    assert float(v8s["usd_per_call_billed_est"]) == pytest.approx(0.0008)
    # K = 100: 100 / (1 - rate); over the 150-attempt cap the loop stops at 150 with 150 (1 - rate) valid proposals
    assert float(v0["attempts_per_loop"]) == pytest.approx(100 / 0.75) and v0["over_attempt_cap"] == "False"
    assert float(v0["valid_per_loop"]) == 100.0
    assert float(v7s["attempts_per_loop"]) == 150.0 and v7s["over_attempt_cap"] == "True"
    assert float(v7s["valid_per_loop"]) == 75.0
    assert float(v7s["usd_per_loop_billed_est"]) == pytest.approx(150 * 0.0125)
    assert float(v7s["usd_per_loop_list"]) == pytest.approx(150 * 0.02)
    assert float(v8s["attempts_per_loop"]) == 100.0 and float(v8s["usd_per_loop_list"]) == pytest.approx(0.08)
    md = (d / "proposers.md").read_text(encoding="utf-8")
    assert "**over the cap: 200.0; stops at 150**" in md and "| v0 | 133.3 | 100.0 |" in md
    assert "| v8s (primary proposer from 2026-10-08) | setting of v8s | 4 | 0/4 = 0.00 [0.00, 0.49] | 4 |" in md
    assert "0.00080 (list) | 0.00080 |" in md and "| 0.01250 | 0.02000 |" in md


def test_the_grid_projection_uses_the_plans_loop_counts(tmp_path):
    d, delta = make_run(tmp_path, UNITS)
    run(d, delta)
    md = (d / "proposers.md").read_text(encoding="utf-8")
    assert [(ms, v, n) for ms, _, v, n in dp.GRID] == [("M1", "v8s", 32), ("M1", "v7s", 6), ("M1", "v4s", 2),
                                                       ("M2", "v8s", 712), ("M3", "v8s", 480), ("M3", "v7s", 60)]
    assert "PLAN §13's (M2: 712 loop-equivalents; M3: 480 primary loops and 60 second-proposer loops)" in md
    # v8s: 100 attempts x $0.0008 = $0.08 a loop; v7s: 150 x $0.0125 billed, x $0.02 list
    assert "| M2 | main grid: 712 loop-equivalents (PLAN §13) | v8s | 712 | 0.0800 | 0.0800 | 56.96 | 56.96 |" in md
    assert "| M3 | second-proposer subset: 60 loops (PLAN §13) | v7s | 60 | 1.8750 | 3.0000 | 112.50 | 180.00 |" in md
    # v4s: 100 / (1 - 0) attempts x $0.015
    assert "| M1 | frontier pilot (PLAN §6.5) | v4s | 2 | 1.5000 | 1.5000 | 3.00 | 3.00 |" in md
    for caveat in ("prompts taken from DeepSeek loops", "real-improvement rates will be lower", "lower bound on δ",
                   "upper bound", "promotions", "may end", "Exploratory"):
        assert caveat in md, caveat


def test_the_check_against_summary_md_fails_loudly(tmp_path):
    good = make_run(tmp_path / "good", UNITS)
    assert run(*good) == 0
    text = (good[0] / "summary.md").read_text(encoding="utf-8")
    assert "| v7s | setting of v7s | 4 | 0 | 4 | 2 | 2/4 = 0.50 [0.15, 0.85] |" in text  # diag's own table
    for i, (old, new) in enumerate((("2/4 = 0.50 [0.15, 0.85]", "2/4 = 0.51 [0.15, 0.85]"),  # a failure rate
                                    ("| v8s | 4 | 1 | 1 | 0.00080 |", "| v8s | 4 | 1 | 1 | 0.00081 |"),  # list $/call
                                    ("| 0.02000 | 0.01250 |", "| 0.02000 | 0.01251 |"))):  # provider $/call
        assert old in text, old
        d, delta = make_run(tmp_path / f"bad{i}", UNITS, summary=text.replace(old, new, 1))
        with pytest.raises(dp.CheckFailed, match="disagrees with summary.md"):
            run(d, delta)
        assert not (d / "proposers.md").exists()
    # a variant missing from summary.md, and a variant whose calls mix provider and list costs
    meta = json.loads((good[0] / "meta.json").read_text(encoding="utf-8"))
    d, delta = make_run(tmp_path / "missing", UNITS, summary=diag.summarise(
        meta, [prompt(i) for i in range(1, 5)], [u for u in UNITS if u["variant"] != "v8s"]))
    with pytest.raises(dp.CheckFailed, match="variants"):
        run(d, delta)
    mixed = UNITS + [unit("v5", 1, lst=0.008, prov=0.006), unit("v5", 2, lst=0.008, prov=None)]
    d, delta = make_run(tmp_path / "mixed", mixed)
    with pytest.raises(dp.CheckFailed, match="v5: some calls report a provider cost"):
        run(d, delta)


def test_an_instance_without_a_delta_term_is_refused(tmp_path):
    d, delta = make_run(tmp_path, UNITS + [unit("v5", 1, inst="inst-z")])
    with pytest.raises(dp.CheckFailed, match="no δ headroom term for \\['inst-z'\\]"):
        run(d, delta)


def test_the_committed_outputs_are_what_the_script_writes(tmp_path):
    """From the committed run diag-20261007 (its check against summary.md passing), the script writes exactly the
    committed proposers.md and proposers.csv."""
    src = REPO_ROOT / "results" / "diag" / "diag-20261007"
    d = tmp_path / "diag" / "diag-20261007"
    d.mkdir(parents=True)
    for name in ("meta.json", "units.jsonl", "summary.md"):
        shutil.copy(src / name, d / name)
    assert run(d, dp.DELTA_CSV) == 0
    for name in ("proposers.md", "proposers.csv"):
        assert (d / name).read_bytes() == (src / name).read_bytes(), name
    md = (d / "proposers.md").read_text(encoding="utf-8")
    assert "| v8s (primary proposer from 2026-10-08) | gpt-6-luna flex medium + speed line | 40 | " \
           "6/40 = 0.15 [0.07, 0.29] | 34 |" in md
    assert "| v7s (second proposer from 2026-10-08) | zai-org/GLM-5.3 default high + speed line | 40 | " \
           "12/40 = 0.30 [0.18, 0.45] | 28 |" in md
