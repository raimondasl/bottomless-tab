"""Adversarial resolution rule: a child step whose residual change is BELOW tv_frac (so its cell is never bisected and
it needs no panel edge of its own) but arbitrarily narrow. The log density then jumps by -(r a + a^2 / 2) nats across
the step (a = step height in noise sds, r = residual in noise sds), inside one fine panel. Is K15 - G7 honest?
Child: f(z) = A tanh(b (z - c)) with 2A = a sd, Gaussian noise; prior N(0, 2^2); observed so that the residual at
the step is r sd. Thresholds away from the step. Truth: quad split exactly at c."""
import math
import os
import sys
import warnings

import numpy as np
from scipy import integrate, stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")))  # repo root
from bottomless.components import Mechanism, Noise  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance, Node  # noqa: E402


def make(A, b, c, sd_c=1.0, thr=(-1.5, 2.5), prior_fam="gaussian", sd_y=2.0):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise(prior_fam, sd_y)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * c}, 0.0, A), Noise("gaussian", sd_c))]
    return Instance("adv-step", "classification", len(thr) + 1, nodes, 1, list(thr), [0, 2])


def truth(inst, A, b, c, xc, sd_c, thr, sd_y, prior_fam):
    pr = inst.nodes[1].noise

    def logf(z):
        return float(pr.logpdf(np.array([z]))[0]) - 0.5 * ((xc - A * math.tanh(b * (z - c))) / sd_c) ** 2

    top = max(logf(z) for z in np.linspace(-12 * sd_y, 12 * sd_y, 4001))
    f = lambda z: math.exp(logf(z) - top)  # noqa: E731
    w = 40.0 / b
    L = 14 * sd_y if prior_fam == "gaussian" else 60 * sd_y  # laplace: exp(-60 sd / b) ~ e^-85
    cuts = sorted(set([-L, L, c - w, c, c + w, 0.0] + list(thr)))
    parts = np.array([integrate.quad(f, a, e, limit=1000, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])])
    mids = 0.5 * (np.array(cuts[:-1]) + np.array(cuts[1:]))
    cls = np.searchsorted(np.asarray(thr), mids)
    return np.array([parts[cls == k].sum() for k in range(len(thr) + 1)]) / parts.sum()


if __name__ == "__main__":
    worst = (0.0, None)
    counts = dict(rows=0, silent=0, flagged=0, ok=0)
    for prior_fam in ("gaussian", "laplace"):
        for a in (0.3, 0.6, 0.9, 0.99):
            for r in (0.0, 1.0, 2.0, 3.0, 4.0):
                for b in (1e3, 1e6):
                    A = a / 2.0
                    rows = []
                    for c in np.linspace(0.3, 1.7, 29):
                        inst = make(A, b, c, prior_fam=prior_fam)
                        xc = r - A * 0.0  # residual at the step centre (tanh = 0 there) is r
                        X = np.array([[0.0, xc]])
                        with warnings.catch_warnings(record=True) as wl:
                            warnings.simplefilter("always")
                            P, err = Oracle(inst).class_probs(X)
                        T = truth(inst, A, b, c, xc, 1.0, (-1.5, 2.5), 2.0, prior_fam)
                        d = float(np.abs(P[0] - T).max())
                        fl = (not np.isfinite(err[0])) or bool(wl)
                        silent = d > 1e-9 and d > err[0] and not fl
                        counts["rows"] += 1
                        counts["silent"] += silent
                        counts["flagged"] += fl
                        counts["ok"] += d <= max(1e-9, err[0])
                        rows.append((c, d, err[0], silent))
                        if silent and d > worst[0]:
                            worst = (d, dict(prior=prior_fam, a=a, r=r, b=b, c=c, err=err[0], P=P[0].tolist(), T=T.tolist()))
                    rows = np.array(rows, dtype=float)
                    s = rows[:, 3] > 0
                    print(f"{prior_fam} a={a} r={r} b={b:.0e}: 29 positions, max|dP|={rows[:,1].max():.1e}, max err={rows[:,2].max():.1e}, "
                          f"silent={int(s.sum())}" + (f" (worst {rows[s,1].max():.1e} with err {rows[s,2][np.argmax(rows[s,1])]:.1e})" if s.any() else ""),
                          flush=True)
    print(counts)
    print("worst silent:", worst)
