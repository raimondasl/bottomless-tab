"""analysis/h4_mixed_check.py (the check of H4's mixed model before any real-data gate score, PREREG section 1): its
real-shaped synthetic counts, its independent recomputation of the counts and per-loop values, one replicate's
agreement with the module, the judge catching each kind of disagreement, the summary, and a tiny end-to-end run with
its resume. Synthetic data only."""

from __future__ import annotations

import copy
import json
import math

import numpy as np
import pytest

from analysis import h4_mixed_check as chk
from analysis import inference as inf
from analysis import mixed_model as mm


def test_real_shape_and_the_draw_cells():
    """PREREG section 5.11's shape: 6 datasets x 10 draws x n in {200, 2,000}; a draw's two loops share its cell."""
    e = chk.edits(1, 0)  # no empty loops in this setting
    loops = list(dict.fromkeys(e["loop"]))
    assert len(loops) == chk.DATASETS * chk.DRAWS * len(chk.NS) == 120
    cell = {}
    for lp, d, dr, n in zip(e["loop"], e["dataset"], e["draw"], e["n"]):
        assert cell.setdefault(lp, (d, dr, n)) == (d, dr, n)
    cells = {(d, dr) for d, dr, _ in cell.values()}
    assert len(cells) == 60 and {n for *_, n in cell.values()} == {200, 2000}
    c = inf.h4_loop_counts(e["loop"], e["dataset"], e["label"], e["accept"], draw=e["draw"])
    assert c["datasets"] == 6 and c["L"] == 120
    again = chk.edits(1, 0)  # one stream per replicate
    assert again["loop"] == e["loop"] and np.array_equal(again["accept"], e["accept"])
    assert not np.array_equal(chk.edits(1, 1)["accept"][:50], e["accept"][:50])
    # the unbalanced setting drops loops with no accepted edit, leaving cells with one loop
    u = [chk.independent_counts(chk.edits(2, r)) for r in range(5)]
    assert any(x["L"] < 120 for x in u)


def test_independent_counts_match_the_module_and_by_hand():
    e = chk.edits(2, 3)
    ind = chk.independent_counts(e)
    c = inf.h4_loop_counts(e["loop"], e["dataset"], e["label"], e["accept"], draw=e["draw"])
    assert ind["loops"] == c["loops"] and ind["draw"] == c["draw"] and ind["dataset"] == c["dataset"]
    lab, acc = e["label"], e["accept"]
    assert ind["fpr_gate"] == pytest.approx((acc & ~lab).sum() / acc.sum(), abs=1e-15)
    assert ind["fpr_greedy"] == pytest.approx((~lab).sum() / lab.size, abs=1e-15)
    assert ind["cut"] == pytest.approx(c["cut"], abs=1e-15)
    d = mm.gate_greedy_loop_differences(c, "delta")
    assert np.max(np.abs(ind["d"] - d)) < 1e-12
    assert ind["d"].mean() == pytest.approx(ind["fpr_gate"] - ind["fpr_greedy"], abs=1e-12)


def test_one_replicate_agrees_and_its_decision_is_rebuilt():
    ref = chk.load_reference()
    r = chk.one(1, 0, ref)
    assert chk.judge(r) == [] and r["orientation_ok"] and r["module"]["draw_term"]
    assert r["df"] == {"module": 5.0, "independent": 5.0}
    for row in r["decisions"]:
        q = float(chk.stats.t.ppf(1 - row["alpha"] / 2, 5))
        assert row["reference_upper"] == pytest.approx(r["reference"]["beta"] + q * r["reference"]["se"])
        assert row["module_upper"] == pytest.approx(row["reference_upper"], abs=1e-5)
        assert row["agree"]
    assert [row["alpha"] for row in r["decisions"]] == [0.05 / 8, 0.05]
    assert json.loads(json.dumps(r)) == r  # the record is plain JSON


def test_the_judge_catches_each_disagreement():
    r = chk.one(4, 0, chk.load_reference())
    assert chk.judge(r) == []
    cases = [("counts_diff", lambda x: x.__setitem__("counts_diff", 1e-9), "counts differ"),
             ("d", lambda x: x.__setitem__("d_diff", 1e-10), "per-loop values"),
             ("beta", lambda x: x["diff"].__setitem__("beta", 2e-6), "beta differs"),
             ("se", lambda x: x["diff"].__setitem__("se_rel", 2e-3), "SE differs"),
             ("sd", lambda x: x["diff"].__setitem__("sd_draw", 1.0), "sd_draw differs"),
             ("crit", lambda x: x["diff"].__setitem__("crit_excess", 1e-5), "criterion exceeds"),
             ("df", lambda x: x["df"].__setitem__("module", 4.0), "df"),
             ("orientation", lambda x: x.__setitem__("orientation_ok", False), "the evidence is not"),
             ("decision", lambda x: x["decisions"][0].update(agree=False, near_boundary=False), "decision at"),
             ("error", lambda x: x.update(module=None, failed="FitError"), "stopped on an error")]
    for name, mutate, text in cases:
        x = copy.deepcopy(r)
        mutate(x)
        assert any(text in w for w in chk.judge(x)), name
    near = copy.deepcopy(r)
    near["decisions"][0].update(agree=False, near_boundary=True)  # near the boundary: reported, not judged
    assert chk.judge(near) == []
    # a module failure under the failure rule has no decision, and is not a disagreement by itself
    failed = copy.deepcopy(r)
    failed.update(failed="the Hessian is not positive definite", orientation_ok=None)
    for row in failed["decisions"]:
        row.update(agree=None, module_rejects=None)
    assert chk.judge(failed) == []


def test_end_tolerance():
    assert chk.end_tolerance(0.03, 4.0) == pytest.approx(1e-6 + 4.0 * 0.03 * 1e-3)


def test_tiny_run_resumes_and_renders(tmp_path, monkeypatch):
    """Two settings, two replicates each: the record is written, a restart fits nothing new, render-only keeps it."""
    monkeypatch.setattr(chk, "SETTINGS", chk.SETTINGS[:2])
    out = tmp_path / "run"
    assert chk.main(["--run-id", "t", "--reps", "2", "--out", str(out)]) == 0
    reps = [json.loads(x) for x in (out / "reps.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(reps) == 4
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["summary"]["agrees"] and meta["synthetic_only"] and not meta["decides_h4"]
    assert meta["checked"]["per_loop"] == "delta" and meta["checked"]["reference_distribution"] == "t"
    assert meta["prereg_version"] == chk.pf.FROZEN_PREREG_SHA256 and len(meta["prereg_sha256_at_run"]) == 64
    assert meta["checked"]["is_frozen_file"] == (meta["checked"]["file_sha256"] == chk.FROZEN_MIXED_MODEL_SHA256)
    summary = (out / "summary.md").read_text(encoding="utf-8")
    assert "Verdict: AGREES" in summary and "decides nothing about H4" in summary

    calls = []
    monkeypatch.setattr(chk, "one", lambda *a, **k: calls.append(a))
    assert chk.main(["--run-id", "t", "--reps", "2", "--out", str(out)]) == 0
    assert calls == []
    assert chk.main(["--run-id", "t", "--out", str(out), "--render-only"]) == 0
    meta2 = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta2["rendered"]["command"].endswith("--render-only") and meta2["summary"]["agrees"]


def test_summary_counts_by_hand():
    ref = chk.load_reference()
    reps = [chk.one(0, i, ref) for i in range(2)]
    s = chk.summarise(reps)
    st = s["settings"][0]
    assert st["reps"] == 2 and st["agrees"] and s["agrees"]
    assert st["max_beta_diff"] == max(r["diff"]["beta"] for r in reps)
    for i, dd in enumerate(st["decisions"]):
        assert dd["reference_rejects"] == sum(r["decisions"][i]["reference_rejects"] for r in reps)
        assert dd["judged"] + dd["near_boundary"] + dd["no_decision_failed_fit"] >= 2
    assert math.isclose(chk.ALPHAS[0], 0.00625)
