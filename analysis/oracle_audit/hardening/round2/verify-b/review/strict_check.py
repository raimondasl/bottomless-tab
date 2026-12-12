"""Strict paths on two rows: (1) a NaN round-off floor row (a coparent of 1.7e308 saturates a tanh unit) must raise
OracleError naming it, under class_probs(strict=True) and checked_class_probs; (2) the unit_shift probe row (W = 100,
row 8) is accepted by checked_class_probs although it is off by about 6.7e-6.

Transcribes the review verifier's inline command; its output is strict_check_out.txt.
usage: uv run python strict_check.py"""
import numpy as np, warnings
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node
nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.7], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([2, 1], Mechanism("tanh", 2, {"w": [1.0, 10.0], "b": 0.0}), Noise("gaussian", 0.5))]
inst = Instance("adv-nan-floor", "classification", 2, nodes, 2, [0.1], [0, 1, 3])
S = inst.sample(32, np.random.default_rng(5))
X = S.X.copy(); X[7, 1] = 1.7e308
with np.errstate(over="ignore", invalid="ignore"):
    try:
        Oracle(inst).class_probs(X, strict=True); print("strict: no raise (BAD)")
    except OracleError as e:
        print("strict NaN-floor row: OracleError rows", e.rows.tolist())
    try:
        checked_class_probs(inst, X); print("checked: no raise (BAD)")
    except OracleError as e:
        print("checked_class_probs: OracleError rows", e.rows.tolist())
# the probe row: accepted by checked_class_probs although |dP| ~ 6.7e-6
W, a, s = 100.0, 1.0, 0.3
nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 1e13}), Noise("gaussian", 10.0)),
         Node([1, 2], Mechanism("tanh", 2, {"w": [W, 0.1], "b": -1e12}, 0.0, a), Noise("gaussian", s))]
inst = Instance("probe-unit-shift", "classification", 2, nodes, 1, [0.0], [0, 2, 3])
S = inst.sample(64, np.random.default_rng(12345))
P, emax = checked_class_probs(inst, S.X[8:9])
print("probe row 8 via checked_class_probs: P0 %.13f, err %.2e (accepted; exact-offset truth 0.3895981692490)" % (P[0, 0], emax))
