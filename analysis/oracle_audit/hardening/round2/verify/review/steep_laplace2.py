"""Which check flags the steep-Laplace rows? Disable the edge terms of the node check in-process; and compare P with
a brute-force truth (quad split at the root) on the flagged rows."""
import sys, warnings, math, numpy as np
from scipy import integrate, stats
import bottomless.oracle as O
from bottomless.components import Mechanism, Noise
from bottomless.scm import Instance, Node
w = 1e8
nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([1], Mechanism("linear", 1, {"w": [w], "b": 0.0}), Noise("laplace", 1.0))]
inst = Instance("steep-laplace", "classification", 2, nodes, 1, [0.3], [0, 2])
g = np.random.default_rng(5)
z0 = g.uniform(-2, 2, 40)
X = np.column_stack([g.normal(size=40), w * z0 + g.laplace(0, 0.7, 40)])
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P, err = O.Oracle(inst).class_probs(X)
orig = O._LogPost.__call__
def no_edges(self, z, panel_nodes=0, edges=None):
    if not panel_nodes:
        return orig(self, z)
    out, _ = orig(self, z, panel_nodes, edges)
    # recompute the nodes-only check (round 1)
    missed = np.zeros(z.shape[0], dtype=bool)
    for mech, fixed, j, zc, noise in self.children:
        if noise.family == "laplace":
            res = zc[:, None] - mech.varying(fixed, j, z)
            tiny = 1e-9 * noise.scale
            sh = (z.shape[0], -1, panel_nodes)
            missed |= (((res > tiny).reshape(sh).any(axis=2)) & ((res < -tiny).reshape(sh).any(axis=2))).any(axis=1)
    return out, missed
O._LogPost.__call__ = no_edges
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P2, err2 = O.Oracle(inst).class_probs(X)
O._LogPost.__call__ = orig
b = Noise("laplace", 1.0).scale
flag = np.isinf(err)
print("flagged with edges:", int(flag.sum()), " flagged without edge terms:", int(np.isinf(err2).sum()))
worst = 0.0
for i in np.flatnonzero(flag):
    root = X[i, 1] / w
    mu = X[i, 0]
    f = lambda z: math.exp(-0.5 * (z - mu) ** 2 - abs(X[i, 1] - w * z) / b + 0.5 * (root - mu) ** 2)
    pts = sorted([root - 1e-5, root - 1e-7, root, root + 1e-7, root + 1e-5])
    lo_, hi_ = pts[0], pts[-1]
    tot = sum(integrate.quad(f, a, c, epsabs=0, epsrel=1e-13, limit=200)[0] for a, c in zip(pts[:-1], pts[1:]))
    below = 0.0
    for a, c in zip(pts[:-1], pts[1:]):
        if a < 0.3:
            below += integrate.quad(f, a, min(c, 0.3), epsabs=0, epsrel=1e-13, limit=200)[0]
    T0 = below / tot
    worst = max(worst, abs(P2[i, 0] - T0))
    print(f"row {i}: root {root:.6f} err(new) {err[i]} err(no edge terms) {err2[i]:.2e} P0 {P2[i,0]:.12f} truth {T0:.12f}")
print("worst |P - truth| on flagged rows (values from the no-edge run):", worst)
