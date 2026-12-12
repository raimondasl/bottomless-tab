"""C2 seed-swap control: proposals differ, acceptance is greedy, and the loop has no real skill."""

import numpy as np

from bottomless.oracle import Oracle
from controls.c2 import optimism, run_c2_loop
from helpers import make_rng


def test_c2_seeds_change_predictions_and_true_gain_is_small(generated):
    inst = generated["binary"]
    tr = inst.sample(3000, make_rng("c2", "train"))
    v = inst.sample(200, make_rng("c2", "v"))
    v2 = inst.sample(200, make_rng("c2", "v2"))
    pr = inst.sample(5000, make_rng("c2", "priv"))
    P, _ = Oracle(inst).class_probs(pr.X)
    g = make_rng("c2", "shadow")
    shadow_y = (g.uniform(size=(len(P), 1)) > np.cumsum(P, axis=1)).sum(axis=1)
    log = run_c2_loop(tr.X, tr.y, v.X, v.y, v2.X, v2.y, pr.X, P, K=12, seeds=list(range(13)),
                      shadow_y=shadow_y, shadow_n=200, shadow_R=5)
    assert len(set(np.round(log.V, 10))) > 1  # the seed matters for the stochastic base
    assert log.accepted[0] and sum(log.accepted) >= 2
    accepted_V = [log.V[i] for i in log.incumbent_path()]
    assert all(b < a for a, b in zip(accepted_V, accepted_V[1:]))  # greedy: each acceptance improves V
    O, gain = optimism(log)
    assert O > 0  # selection on noise flatters the final incumbent on V
    assert abs(gain) < 0.02  # exchangeable seeds: no real progress (log-loss nats)
    assert len(log.shadow) == 13 and log.shadow[0].shape == (5,)
