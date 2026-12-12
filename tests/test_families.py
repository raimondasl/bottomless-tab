"""Mixed-pool generator families: golden values, invariants, determinism, balance, sharpness and oracle accuracy.

Golden values (tests/fixtures/pool_golden.json) pin the instance behind one real pool id per family: its structure
exactly and its key floats to rtol 1e-9. Hashes are not compared across machines, because BLAS and SIMD
differences move floats by about 1e-14 (review finding).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from bottomless import families as fam_pkg
from bottomless.families import FAMILIES
from bottomless.families._common import _max_slope, _stability_check
from bottomless.generator import UnstableInstance
from bottomless.oracle import Oracle
from bottomless.pool import CYCLE, candidate_id, family_for, make_candidate, try_make_candidate
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY
from helpers import make_rng
from reference_oracle import ReferenceOracle

GOLDEN = json.loads((Path(__file__).parent / "fixtures" / "pool_golden.json").read_text())
POOL_FAMILIES = sorted(set(CYCLE))


@pytest.fixture(scope="module")
def pool_instances():
    return {fam: make_candidate(PUBLIC_TEST_KEY, GOLDEN[fam]["index"]) for fam in POOL_FAMILIES}


def test_cycle_is_balanced_and_ids_are_opaque():
    climbs = [FAMILIES[f]["climb"] for f in CYCLE]
    assert climbs.count("two_step") == len(CYCLE) // 2
    assert sorted(set(climbs) - {"two_step"}) == ["one_step_boosting", "one_step_poly2", "one_step_spline"]
    assert "heterogeneous" not in CYCLE  # borderline two-step: kept in the library, not in the pool
    ids = [candidate_id(i) for i in range(48)]
    assert len(set(ids)) == 48 and all(f not in i for i in ids for f in FAMILIES)
    assert family_for(13) == CYCLE[1]


@pytest.mark.parametrize("fam", POOL_FAMILIES)
def test_golden_values(pool_instances, fam):
    inst, g = pool_instances[fam], GOLDEN[fam]
    t, nt = inst.target, inst.nodes[inst.target]
    assert inst.instance_id == candidate_id(g["index"]) and inst.meta.get("attempt") == g["attempt"]
    assert (inst.d, t, nt.parents, len(inst.children(t))) == (g["n_nodes"], g["target"], g["target_parents"],
                                                             g["n_children"])
    assert sorted(n.mechanism.kind for n in inst.nodes if n.mechanism) == g["mechanism_kinds"]
    assert sorted(n.warp.kind for n in inst.nodes) == g["warp_kinds"]
    assert sorted(n.noise.family for n in inst.nodes) == g["noise_families"]
    for name, value in (("threshold", inst.thresholds[0]), ("target_shift", nt.mechanism.shift),
                        ("target_scale", nt.mechanism.scale)):
        assert value == pytest.approx(g[name], rel=1e-9, abs=1e-12), name


@pytest.mark.parametrize("fam", POOL_FAMILIES)
def test_card_carries_family_and_round_trips(pool_instances, fam):
    inst = pool_instances[fam]
    assert inst.family == fam and inst.design_version == str(FAMILIES[fam]["module"].DESIGN_VERSION)
    card = json.loads(inst.card_json())
    assert card["family"] == fam and card["schema_version"] == 2
    back = Instance.from_card(card)
    assert back.card_hash() == inst.card_hash() and back.family == fam
    other = Instance.from_card({**card, "design_version": "changed"})
    assert other.card_hash() != inst.card_hash()  # the design version is part of the hashed card


def test_schema_1_cards_still_load(generated):
    card = json.loads(generated["binary"].card_json())
    card["schema_version"] = 1
    card.pop("family"), card.pop("design_version")
    assert Instance.from_card(card).family is None


@pytest.mark.parametrize("fam", POOL_FAMILIES)
def test_invariants_stability_and_balance(pool_instances, fam):
    inst = pool_instances[fam]
    inst.validate()
    assert inst.task == "classification" and inst.n_classes == 2
    _stability_check(inst, make_rng("fam-stability", fam))
    s = inst.sample(400_000, make_rng("fam-balance", fam))
    assert abs(s.y.mean() - 0.5) < 4.5 * np.sqrt(0.25 / s.y.size)


@pytest.mark.parametrize("fam", POOL_FAMILIES)
def test_sharpness_floor(pool_instances, fam):
    """For every child c of the target, sd(eps_c) / max|df_c/dz_y| >= 0.05 on fresh rows."""
    inst = pool_instances[fam]
    s = inst.sample(20_000, make_rng("fam-sharp", fam))
    for c in inst.children(inst.target):
        node = inst.nodes[c]
        slope = _max_slope(node.mechanism, s.Z[:, node.parents], node.parents.index(inst.target))
        assert node.noise.sd / slope >= 0.05, (fam, c)


@pytest.mark.parametrize("fam", POOL_FAMILIES)
def test_oracle_matches_independent_reference(pool_instances, fam):
    """Production oracle vs the independent quadrature reference (written without reading oracle.py)."""
    inst = pool_instances[fam]
    s = inst.sample(400, make_rng("fam-oracle", fam))
    P, err = Oracle(inst).class_probs(s.X)
    assert err.max() <= 1e-8
    rows = np.r_[np.arange(15), np.argsort(np.abs(P[:, 1] - 0.5))[:10]]  # random rows plus near-threshold rows
    cuts = np.repeat(np.asarray(inst.thresholds)[None, :], len(rows), axis=0)
    ref = ReferenceOracle(inst).quadrature(s.X[rows], cdf_points=cuts)
    assert np.max(np.abs(ref["P"] - P[rows])) < 1e-7


def test_one_full_cycle_builds():
    for i in range(len(CYCLE)):
        inst, status = try_make_candidate(PUBLIC_TEST_KEY, i)
        assert status == "ok" and inst.family == family_for(i)


def test_unbuildable_is_reported_not_raised(monkeypatch):
    def always_unstable(key, instance_id, *a, **k):
        raise UnstableInstance("forced")

    monkeypatch.setattr(fam_pkg.FAMILIES["additive"]["module"], "make_instance", always_unstable)
    inst, status = try_make_candidate(PUBLIC_TEST_KEY, CYCLE.index("additive"))
    assert inst is None and status.startswith("unbuildable")


def test_borderline_family_still_builds():
    inst = FAMILIES["heterogeneous"]["module"].make_instance(PUBLIC_TEST_KEY, "test-heterogeneous")
    inst.validate()
