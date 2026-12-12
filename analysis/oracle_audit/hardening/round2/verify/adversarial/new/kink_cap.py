"""Multi-root rows at the kink caps: a Laplace child whose mlp is a square wave of H alternating units (|W| = 1e3 or
1e6) spread over the posterior, observed at the wave's midline +- a little, so its residual has about H roots in the
mass interval (max_kinks = 64), with tangent-like near misses when the offset is close to the half amplitude. Also
an mlp with 2 opposed units whose residual has a near-double root (gap 1e-3 .. 1e-12 noise scales). Truth: the
graded Gauss-Legendre of sharp_fuzz.truth (breakpoints at every unit centre +- 2^k / |W| and every root).
Silent: |dP| > 1e-8 and err <= 1e-8."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sharp_fuzz import truth  # noqa: E402

from bottomless.components import Mechanism, Noise  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance, Node  # noqa: E402


def card(mech, sd_child=0.3, prior_sd=1.0):
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", prior_sd)),
             Node([2, 1], mech, Noise("laplace", sd_child))]
    return Instance("adv-kinkcap", "classification", 3, nodes, 2, [-0.3, 0.4], [0, 1, 3])


def square_wave(H, W, span=3.0, amp=0.5):
    cs = np.linspace(-span, span, H)
    Wm = np.vstack([np.full(H, W), np.zeros(H)])
    v = amp * np.where(np.arange(H) % 2 == 0, 1.0, -1.0)
    return Mechanism("mlp", 2, {"W": Wm.tolist(), "c": (-W * cs).tolist(), "v": v.tolist()})


tot = dict(rows=0, silent=0, flagged=0, no_truth=0)
for W in (1e3, 1e6):
    for H in (8, 32, 63, 64, 65, 66, 100, 130):
        mech = square_wave(H, W)
        inst = card(mech)
        rows = []
        for off in (0.0, 0.1, 0.45, 0.499, 0.4999999, 0.5 - 1e-10, 0.5, 0.5 + 1e-10, 0.6):
            for xc_sign in (1.0, -1.0):
                rows.append([0.0, 0.0, 0.0, xc_sign * off])
        Z = np.array(rows)
        X = inst.observe(Z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = Oracle(inst).class_probs(X)
        n_s = n_f = n_nt = 0
        worst = 0.0
        for i in range(len(X)):
            if not err[i] <= 1e-8:
                n_f += 1
                continue
            T = truth(inst, Z[i])
            if T is None:
                n_nt += 1
                continue
            d = float(np.abs(P[i] - T).max())
            worst = max(worst, d)
            if d > 1e-8:
                n_s += 1
                print(f"  SILENT W={W:g} H={H} offset={Z[i, 3]:+.10f}: P={P[i]} truth={T} err={err[i]:.1e}", flush=True)
        print(f"W={W:g} H={H}: rows={len(X)} flagged={n_f} silent={n_s} no_truth={n_nt} worst unflagged |dP|={worst:.1e}",
              flush=True)
        for k, v in (("rows", len(X)), ("silent", n_s), ("flagged", n_f), ("no_truth", n_nt)):
            tot[k] += v
# near-double roots: f = a [tanh(W (z - c1)) - tanh(W (z - c2))] / 2 (a bump), observed at a - gap
for W in (1e2, 1e4, 1e6):
    for gap in (1e-3, 1e-6, 1e-9, 1e-12, 0.0, -1e-12, -1e-6):
        Wm = np.vstack([[W, W], [0.0, 0.0]])
        mech = Mechanism("mlp", 2, {"W": Wm.tolist(), "c": [-W * 0.1, -W * 0.1 - 5.0], "v": [0.25, -0.25]})
        inst = card(mech, sd_child=0.05)
        top = float(mech(np.array([[0.1 + 2.5 / W, 0.0]]))[0])
        Z = np.array([[0.0, 0.0, 0.0, top - gap * 0.05], [0.5, 0.0, 0.0, top - gap * 0.05]])
        X = inst.observe(Z)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = Oracle(inst).class_probs(X)
        for i in range(2):
            tot["rows"] += 1
            if not err[i] <= 1e-8:
                tot["flagged"] += 1
                print(f"bump W={W:g} gap={gap:g} row {i}: flagged (err {err[i]:.1e})", flush=True)
                continue
            T = truth(inst, Z[i])
            if T is None:
                tot["no_truth"] += 1
                print(f"bump W={W:g} gap={gap:g} row {i}: no truth", flush=True)
                continue
            d = float(np.abs(P[i] - T).max())
            tot["silent"] += d > 1e-8
            print(f"bump W={W:g} gap={gap:g} row {i}: |dP|={d:.1e} err={err[i]:.1e}" + ("  SILENT" if d > 1e-8 else ""),
                  flush=True)
print("TOTAL", tot)
