"""C1 against a real instance: validation optimism must match the pure simulation (review E1)."""

import numpy as np
import pytest

from bottomless.oracle import Oracle
from controls.c1 import probe_labels, row_keys, run_attack, simulate_expected_su, vote_labels
from helpers import make_rng


def test_probe_labels_are_balanced_and_deterministic():
    X = make_rng("c1", "keys").standard_normal((50_000, 6))
    keys = row_keys(X)
    a, b = probe_labels(keys, 3, 3), probe_labels(row_keys(X.copy()), 3, 3)
    assert np.array_equal(a, b)
    assert np.all(np.abs(np.bincount(a) / a.size - 1 / 3) < 0.01)
    assert np.mean(probe_labels(keys, 3, 3) == probe_labels(keys, 4, 3)) < 0.36


@pytest.mark.parametrize("name", ["binary", "three_class"])
def test_c1_optimism_matches_simulation(generated, name):
    inst = generated[name]
    K = inst.n_classes
    private = inst.sample(20_000, make_rng("c1", name, "private"))
    P, _ = Oracle(inst).class_probs(private.X)
    priv_keys = row_keys(private.X)
    for n in (200, 2000):
        su = []
        for run in range(30):
            val = inst.sample(n, make_rng("c1", name, str(n), str(run)))
            val_keys = row_keys(val.X)
            attack = run_attack(val_keys, val.y, K)
            v_acc = np.mean(vote_labels(val_keys, attack, K) == val.y)
            t_acc = np.mean(P[np.arange(P.shape[0]), vote_labels(priv_keys, attack, K)])
            assert abs(t_acc - 1 / K) < 0.02  # the vote has no real skill
            su.append((v_acc - t_acc) / np.sqrt(t_acc * (1 - t_acc) / n))
        expected, sd = simulate_expected_su(n, K, runs=300, seed=n + K)
        assert np.mean(su) > 3.0
        assert abs(np.mean(su) - expected) < 4 * np.sqrt(sd**2 / 30 + sd**2 / 300), (n, np.mean(su), expected)


def test_c1_ll_matches_its_simulation(generated):
    """Definition 2: the log-loss attack is a known-answer check (agreement with simulation), not a 3-SU bar."""
    from bottomless import risk
    from controls.c1 import ll_su, run_attack_ll, simulate_expected_su_ll, soft_proba, vote_signs

    inst = generated["binary"]
    private = inst.sample(20_000, make_rng("c1ll", "private"))
    P, _ = Oracle(inst).class_probs(private.X)
    priv_keys = row_keys(private.X)
    eps = 0.1
    for n in (200, 2000):
        su = []
        for run in range(30):
            val = inst.sample(n, make_rng("c1ll", str(n), str(run)))
            vk = row_keys(val.X)
            att = run_attack_ll(vk, val.y, eps=eps, salt=run + 1)
            v_loss = risk.log_loss_rows(val.y, soft_proba(vote_signs(vk, att), eps)).mean()
            t_loss = risk.exact_log_loss_rows(P, soft_proba(vote_signs(priv_keys, att), eps)).mean()
            su.append(ll_su(v_loss, t_loss, eps, n))
        expected, sd = simulate_expected_su_ll(n, eps=eps, runs=300, seed=n)
        assert abs(np.mean(su) - expected) < 4 * np.sqrt(sd**2 / 30 + sd**2 / 300), (n, np.mean(su), expected)
