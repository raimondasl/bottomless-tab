"""Mechanism.varying(fixed, j, z) == Mechanism(P with column j := z) for every kind, every j, every pair case
(product pairs (j,j), (j,k), (i,j), (i,k)) -- including paths not exercised by the admitted cards."""
import json
import numpy as np
from bottomless.components import Mechanism
g = np.random.default_rng(5)
p, h, r, N = 4, 6, 50, 33
mechs = {
    "linear": Mechanism("linear", p, {"w": g.normal(size=p), "b": 0.3}, 0.2, 1.7),
    "tanh": Mechanism("tanh", p, {"w": g.normal(size=p), "b": -0.1}, 0.1, 2.0),
    "threshold": Mechanism("threshold", p, {"w": 3 * g.normal(size=p), "b": 0.4}, 0.5, 3.0),
    "mlp": Mechanism("mlp", p, {"W": g.normal(size=(p, h)), "c": g.normal(size=h), "v": g.normal(size=h)}, -0.3, 0.8),
    "product": Mechanism("product", p, {"w": g.normal(size=p), "b": 0.2,
                                        "pairs": [[0, 0, 0.7], [0, 2, -0.4], [1, 3, 0.9], [2, 2, 0.3], [1, 2, 0.5],
                                                  [3, 3, -0.2], [0, 1, 0.6], [2, 3, 0.25], [0, 2, 0.1]]}, 0.05, 1.3),
}
out = {}
for name, m in mechs.items():
    worst = 0.0
    for j in range(p):
        fixed = g.normal(size=(r, p))
        z = g.normal(size=(r, N)) * 2
        full = np.repeat(fixed[:, None, :], N, axis=1)
        full[:, :, j] = z
        ref = m(full)
        fx = fixed.copy(); fx[:, j] = 0.0  # what the oracle passes
        got = m.varying(fx, j, z)
        got2 = m.varying(fixed, j, z)  # column j must be ignored
        worst = max(worst, float(np.abs(got - ref).max()), float(np.abs(got2 - ref).max()))
    out[name] = worst
print(json.dumps(out, indent=1))
