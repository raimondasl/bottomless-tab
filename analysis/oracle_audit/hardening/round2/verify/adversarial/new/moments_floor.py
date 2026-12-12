"""Precision floor on the regression moments path: regression card, target = MU + N(0, S^2) (bias MU), uninformative
child. Exact posterior mean MU and variance S^2; compare Oracle.moments (absolute err budget 1e-8) and its err."""
import warnings
from fractions import Fraction as F
import numpy as np
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node
for S in (1.0, 1e-3):
    for MU in (1e6, 1e8, 1e9, 1e10, 1e12):
        nodes = [Node([], None, Noise("gaussian", 1.0)),
                 Node([0], Mechanism("linear", 1, {"w": [0.0], "b": MU}), Noise("gaussian", S)),
                 Node([1], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0))]
        inst = Instance("adv-moments", "regression", 0, nodes, 1, [], [0, 2])
        X = inst.sample(16, np.random.default_rng(4)).X
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            mean, var, err = Oracle(inst).moments(X)
        dm = np.array([abs(float(F(m) - F(MU))) for m in mean])
        dv = np.abs(var - S * S)
        fl = ~(err <= 1e-8)
        bad = (np.maximum(dm, dv) > 1e-8) & ~fl
        print(f"S={S:g} MU={MU:g}: max|mean - MU|={dm.max():.2e} max|var - S^2|={dv.max():.2e} err max {err.max():.1e} "
              f"flagged {fl.sum()}/16 SILENT(>1e-8) {bad.sum()}/16 (ulp(MU)/2 = {np.spacing(MU) / 2:.1e})", flush=True)
