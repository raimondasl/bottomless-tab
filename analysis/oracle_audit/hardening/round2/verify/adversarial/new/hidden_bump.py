"""New attack on the 1-nat cell rule: it bounds each child's log-density change across a cell (max over children), not
their sum. N 'up' children (sharp tanh step, residual r0 -> r0 - a at z1) and N 'down' children (r0 - a -> r0 at z2),
with z1 < z2 in ONE scan cell: each child changes by r0 a < 1 nat on that cell (so the cell is never bisected), but
together they raise the log density by N g, g = r0 a - a^2 / 2, on [z1, z2] only, i.e. between two grid points.
The bump sits just outside the 40-nat hull. The likelihood is piecewise constant (W = 1e12), so the truth is closed
form: P(z <= t) = [Phi(t) + (e^{Ng} - 1) mass of [z1, z2] below t] / [1 + (e^{Ng} - 1) (Phi(z2) - Phi(z1))]."""
import math, sys, warnings
import numpy as np
from scipy.special import log_ndtr, ndtr
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle, OracleError, checked_class_probs
from bottomless.scm import Instance, Node

W = 1e12

def make(N, z1, z2, r0=20.0, ra=0.99, thr=(0.5,)):
    a = ra / r0
    A = a / 2.0
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0))]
    for _ in range(N):  # up: f = A tanh(W (z - z1))
        nodes.append(Node([1], Mechanism("tanh", 1, {"w": [W], "b": -W * z1}, 0.0, A), Noise("gaussian", 1.0)))
    for _ in range(N):  # down: f = A tanh(-W (z - z2))
        nodes.append(Node([1], Mechanism("tanh", 1, {"w": [-W], "b": W * z2}, 0.0, A), Noise("gaussian", 1.0)))
    inst = Instance("adv-hidden-bump", "classification", len(thr) + 1, nodes, 1, list(thr), [0] + list(range(2, 2 + 2 * N)))
    inst.validate()
    x = np.concatenate([[0.0], np.full(2 * N, r0 - A)])[None, :]
    g = r0 * a - a * a / 2.0
    return inst, x, g

def truth(N, g, z1, z2, thr):
    B = math.expm1(N * g)
    bump = ndtr(z2) - ndtr(z1)  # tiny: use the log form for accuracy
    lb = np.logaddexp(log_ndtr(-z1), 0) if False else None
    tail1, tail2 = math.exp(log_ndtr(-z1)), math.exp(log_ndtr(-z2))
    bump = tail1 - tail2
    out = []
    for t in thr:
        below = ndtr(t) + B * (0.0 if t <= z1 else (tail1 - math.exp(log_ndtr(-min(t, z2)))))
        out.append(below / (1.0 + B * bump))
    cdf = np.array(out)
    return np.diff(np.concatenate([[0.0], cdf, [1.0]])), B * bump / (1.0 + B * bump)

if __name__ == "__main__":
    # scan grid: mu + 12 * linspace(-1, 1, 401) -> points -12 + 0.06 k; hull ends at 8.94 (padded to 9.0)
    for N in (10, 20, 27, 30, 35, 40, 48):
        for z1, z2 in ((9.005, 9.055), (9.065, 9.115), (9.49, 9.53)):
            inst, x, g = make(N, z1, z2)
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                P, err = Oracle(inst).class_probs(x)
            T, w_bump = truth(N, g, z1, z2, inst.thresholds)
            d = float(np.abs(P[0] - T).max())
            try:
                checked_class_probs(inst, x); strict = "accepts"
            except OracleError as e:
                strict = f"raises (rows {e.rows.tolist()})"
            status = "SILENT" if (d > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
            print(f"N={N} pairs ({2*N} children), bump [{z1}, {z2}], N g={N*g:.2f} nats: P={P[0]} err={err[0]:.1e} warns={len(wl)} | "
                  f"truth={T} (bump mass {w_bump:.2e}) |dP|={d:.2e} checked_class_probs {strict} -> {status}", flush=True)
