"""Does the |r|-dependent part of the Gaussian 1-nat rule matter? A conflict row: a Gaussian child sits at residual
R = 200 sds everywhere except a narrow bump (residual change 0.45 sd, total variation 0.9 sd < 1) at z1 = 11, which
lifts its log density by ~90 nats there, so the bump is the dominant mode although every scan point near it is far
below the maximum. Current code vs a monkeypatched round-1 style rule (Gaussian variation = T / s)."""
import math, warnings, numpy as np
import bottomless.oracle as O
from bottomless.components import Mechanism, Noise
from bottomless.scm import Instance, Node
R, d, z1, h, W = 200.0, 0.45, 11.0, 0.004, 1e4
mlp = Mechanism("mlp", 1, {"W": [[W, W]], "c": [-W * (z1 - h), -W * (z1 + h)], "v": [d / 2, -d / 2]})
nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([1], mlp, Noise("gaussian", 1.0))]
inst = Instance("large-r-bump", "classification", 2, nodes, 1, [5.0], [0, 2])
inst.validate()
X = np.array([[0.0, R]])
f = lambda z: (d / 2) * (np.tanh(W * (z - z1 + h)) - np.tanh(W * (z - z1 - h)))
# truth: fine composite Gauss-Legendre over [-15, 15] graded around the bump, log space
xg, wg = np.polynomial.legendre.leggauss(20)
pts = np.unique(np.concatenate([np.linspace(-15, 15, 3001), z1 + np.linspace(-0.05, 0.05, 4001)]))
a, b = pts[:-1], pts[1:]
z = 0.5 * (a + b)[:, None] + 0.5 * (b - a)[:, None] * xg
lw = -0.5 * z * z - 0.5 * (R - f(z)) ** 2 + np.log(0.5 * (b - a))[:, None] + np.log(wg)
from scipy.special import logsumexp
T0 = math.exp(logsumexp(lw[(0.5 * (a + b)) < 5.0]) - logsumexp(lw))
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    P, err = O.Oracle(inst).class_probs(X)
print(f"current: P0 {P[0,0]:.12f} truth {T0:.12f} |dP| {abs(P[0,0]-T0):.2e} err {err[0]:.2e} warned {len(wl)>0}")
orig = O._variation
O._variation = lambda noise, ra, rb, tv: tv / noise.scale if noise.family == "gaussian" else orig(noise, ra, rb, tv)
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    P, err = O.Oracle(inst).class_probs(X)
print(f"variation = T/s: P0 {P[0,0]:.12f} truth {T0:.12f} |dP| {abs(P[0,0]-T0):.2e} err {err[0]:.2e} warned {len(wl)>0}")
