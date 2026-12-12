"""analysis/h4_mixed_sim.py (exploratory): its closed-form target against Monte Carlo, one replicate's fits (the same
point for both per-loop values, the linearisation's SE smaller), and the summary's coverage by hand. Synthetic data
only."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from analysis import h4_mixed_sim as sim


def test_clipped_normal_mean_and_truth():
    rng = np.random.default_rng(1)
    for mu, sd, lo, hi in ((0.3, 0.1, 0.02, 0.98), (0.05, 0.1, 0.02, 0.98), (0.3, 0.0, 0.02, 0.98)):
        x = np.clip(mu + sd * rng.standard_normal(400_000), lo, hi)
        assert sim.clipped_normal_mean(mu, sd, lo, hi) == pytest.approx(x.mean(), abs=5e-4)
    t = sim.truth(0.0)
    assert t["fpr_greedy"] == pytest.approx(0.7) and t["fpr_gate"] == pytest.approx(0.21 / 0.45)
    assert t["diff"] == pytest.approx(0.21 / 0.45 - 0.7) and t["cut"] == pytest.approx(1 / 3)


def test_an_abnormal_line_search_end_at_the_optimum_is_converged(monkeypatch):
    """Replicate (dataset SD 0.05, 56), flagged "not converged" before the review fix: its first L-BFGS-B start ends
    ABNORMAL at the optimum, a hair below the other starts, which converge to the same point."""
    from analysis import mixed_model as mm

    c = sim.dataset(1, 56)
    d = mm.gate_greedy_loop_differences(c, "fixed")
    real = mm.optimize.minimize
    runs = []

    def spy(*a, **k):
        r = real(*a, **k)
        runs.append(r)
        return r

    monkeypatch.setattr(mm.optimize, "minimize", spy)
    f = mm.lmm(d, np.ones((d.size, 1)), c["dataset"], [("loop", k) for k in c["loops"]])
    assert not runs[0].success and all(r.success for r in runs[1:])
    assert max(abs(r.x[0] - runs[0].x[0]) for r in runs) < 1e-5 and f.converged


def test_one_replicate_and_the_summary_by_hand():
    a, b = sim.one(1, 0), sim.one(1, 1)
    for r in (a, b):
        assert r["fixed"]["beta"] == pytest.approx(r["delta"]["beta"], abs=1e-9)
        assert r["fixed"]["beta"] == pytest.approx(r["fpr_gate"] - r["fpr_greedy"], abs=1e-9)
        assert r["delta"]["se"] < r["fixed"]["se"]
    again = sim.one(1, 0)  # one generator stream per replicate: a rerun gives the same fit
    assert again["fixed"]["beta"] == a["fixed"]["beta"] and again["delta"]["se"] == a["delta"]["se"]
    assert b["fpr_gate"] != a["fpr_gate"]
    s = sim.summarise([a, b])
    st = s["settings"][0]
    assert st["sd_ds"] == sim.SD_DS[1] and st["reps"] == 2
    target = sim.truth(sim.SD_DS[1])["diff"]
    for p in ("fixed", "delta"):
        bs = np.array([a[p]["beta"], b[p]["beta"]])
        se = np.array([a[p]["se"], b[p]["se"]])
        q = stats.t.ppf(0.975, 5)
        assert st[p]["coverage"]["t5_0.95000"] == pytest.approx(np.mean(np.abs(bs - target) <= q * se))
        assert st[p]["se_ratio"] == pytest.approx(se.mean() / bs.std(ddof=1))
        assert st[p]["bias"] == pytest.approx(bs.mean() - target)
    assert "decides nothing" in sim.render(s, "t", {"git": {"commit": "x"}})
    assert math.isclose(sim.LEVELS[1], 1 - 0.05 / 8)
