"""The production oracle on the admitted instances themselves (instances/*.json), not public-key look-alikes.

For every admitted card: the card hash matches its admission record, and on 22 rows (12 drawn from the SCM;
from a 20k-row pool, the 4 most extreme target residuals and the 2 rows with the largest standardised child
residual; 4 with the target pushed to the tail a 10^6-row private set reaches, children resimulated
consistently) production P(y|x) agrees with the independent reference (tests/reference_oracle.py, QUADPACK at
1e-13) to 1e-9, with both error estimates within budget. Rows are drawn with the public test key; the cards
are public. (analysis/oracle_g0.py checks PIT and no-beat-Bayes on the same cards; this test is the committed
numerical cross-check.)
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from bottomless.oracle import Oracle, QuadConfig
from bottomless.scm import Instance
from bottomless.seeds import REPO_ROOT

from helpers import make_rng
from reference_oracle import ReferenceOracle

CARDS = sorted(p.stem for p in (REPO_ROOT / "instances").glob("*.json"))


def admitted_rows(inst: Instance, iid: str) -> np.ndarray:
    t, tn = inst.target, inst.nodes[inst.target]
    rand = inst.sample(12, make_rng("admitted", iid, "random")).Z
    pool = inst.sample(20_000, make_rng("admitted", iid, "pool")).Z
    resid = pool[:, t] - tn.mean(pool)
    order = np.argsort(resid)
    child_z = np.max([np.abs(pool[:, c] - inst.nodes[c].mean(pool)) / inst.nodes[c].noise.sd
                      for c in inst.children(t)], axis=0)
    extreme = pool[np.r_[order[:2], order[-2:], np.argsort(child_z)[-2:]]]
    # target residuals at about the 1e-6 two-sided quantile, children resimulated with their own noise
    b = tn.noise.scale
    r = np.array([-1.0, 1.0, -0.8, 0.8]) * (5.0 * b if tn.noise.family == "gaussian" else 14.0 * b)
    tail = pool[:4].copy()
    eps = {c: tail[:, c] - inst.nodes[c].mean(tail) for c in inst.children(t)}
    tail[:, t] = tn.mean(tail) + r
    for c in sorted(eps):  # topological order, so a child that feeds another child is updated first
        tail[:, c] = inst.nodes[c].mean(tail) + eps[c]
    return np.vstack([rand, extreme, tail])


@pytest.mark.parametrize("iid", CARDS)
def test_admitted_card_matches_reference(iid):
    card = json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text())
    inst = Instance.from_card(card)
    assert inst.card_hash() == card["meta"]["admission"]["card_hash"]
    X = inst.observe(admitted_rows(inst, iid))
    P, err = Oracle(inst).class_probs(X, strict=True)
    ref = ReferenceOracle(inst).quadrature(X)
    assert np.max(ref["rel_err"]) < 1e-9 and np.max(ref["tail_bound"]) < 1e-15 and not any(ref["flags"])
    dP = np.abs(P - ref["P"]).max()
    print(f"\n  {iid}: max|dP| {dP:.1e}, oracle err max {err.max():.1e}, ref rel_err max {ref['rel_err'].max():.1e}")
    assert dP <= 1e-9
    assert err.max() <= QuadConfig().error_budget


def test_every_admitted_card_is_covered():
    assert len(CARDS) == 12, CARDS
