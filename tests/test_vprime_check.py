"""analysis/vprime_check.py: the reconstruction of p̂ and the split of a block's excess (synthetic data only)."""

import numpy as np

from analysis import vprime_check as vc


def test_reconstruct_p1_from_binary_log_loss():
    rng = np.random.default_rng(0)
    p1 = rng.uniform(0.01, 0.99, 1000)
    y = (rng.uniform(size=1000) < 0.5).astype(int)
    ll = -np.log(np.where(y == 1, p1, 1 - p1))
    assert np.allclose(vc.reconstruct_p1(ll, y), p1, atol=1e-12)


def test_expected_loss_matches_the_definition_and_is_minimal_at_the_truth():
    p_true = np.array([0.1, 0.5, 0.9])
    e_true = vc.expected_loss(p_true, p_true)
    assert np.allclose(e_true, -(p_true * np.log(p_true) + (1 - p_true) * np.log(1 - p_true)))
    assert np.all(vc.expected_loss(np.array([0.3, 0.2, 0.6]), p_true) > e_true)


def test_block_split_sums_to_the_excess_and_counts_blocks():
    rng = np.random.default_rng(1)
    ll, e = rng.uniform(0, 2, 1000), rng.uniform(0, 2, 1000)
    bl = vc.blocks(ll, e, t0=0.7, su=0.05, size=200)
    assert len(bl) == 5
    for b in bl:
        assert np.isclose(b["excess_su"], b["labels_su"] + b["inputs_su"])
    s = slice(200, 400)
    assert np.isclose(bl[1]["excess_su"], (ll[s].mean() - 0.7) / 0.05)


def test_rank_desc_counts_from_the_largest():
    assert vc.rank_desc([0.1, 3.0, 2.0], 1) == 0
    assert vc.rank_desc([0.1, 3.0, 2.0], 0) == 2
