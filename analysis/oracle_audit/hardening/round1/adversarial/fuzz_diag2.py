"""Candidate seed 1996 row 2: which fine panel carries the error that K15 - G7 misses?"""
import json
import os
import sys
import warnings

import numpy as np
from scipy import integrate

import bottomless.oracle as O
from bottomless.oracle import NODES, W_GAUSS, W_KRONROD, Oracle, _LogPost
from bottomless.scm import Instance

A = os.path.dirname(os.path.abspath(__file__))
rec = [json.loads(line) for line in open(os.path.join(A, "fuzz.jsonl")) if json.loads(line)["seed"] == 1996][0]
inst = Instance.from_card(rec["card"])
X = np.array([rec["x"]])
lp = _LogPost(inst, inst.latents_from_features(X))
o = Oracle(inst)
lo, hi, m, info = o._locate(lp)
print("mu", lp.mu, "prior", inst.nodes[inst.target].noise, "thresholds", inst.thresholds)
for c in inst.children(inst.target):
    nd = inst.nodes[c]
    print(" child", c, nd.mechanism.kind, nd.noise, {k: np.round(np.asarray(v, float), 3).tolist() for k, v in nd.mechanism.params.items()})
print("hull", lo, hi, "refined edges", None if info["refined"] is None else np.round(info["refined"][0][np.isfinite(info["refined"][0])], 4))
# reconstruct production's panels at 32 uniform + breaks + mu + refined
breaks = np.asarray(inst.thresholds)[None, :]
extra = [lp.mu[:, None]] + ([info["refined"]] if info["refined"] is not None else [])
extra = np.concatenate(extra, axis=1)
extra = np.where(np.isnan(extra), lo[:, None], extra)
allb = np.sort(np.concatenate([lo[:, None] + (hi - lo)[:, None] * np.linspace(0, 1, 33)[None, :],
                               np.clip(breaks, lo[:, None], hi[:, None]), np.clip(extra, lo[:, None], hi[:, None])], axis=1)[0])
f = lambda z: float(np.exp(lp(np.array([[z]]))[0, 0] - m[0]))  # noqa: E731
rows = []
for a, b in zip(allb[:-1], allb[1:]):
    if b <= a:
        continue
    z = 0.5 * (a + b) + 0.5 * (b - a) * NODES
    vals = np.exp(lp(z[None, :])[0] - m[0]) * 0.5 * (b - a)
    K, G = float((vals * W_KRONROD).sum()), float((vals * W_GAUSS).sum())
    T = integrate.quad(f, a, b, limit=500, epsabs=1e-300, epsrel=1e-14)[0]
    rows.append((a, b, K, G, T))
rows = np.array(rows)
tot = rows[:, 4].sum()
print(f"total mass (rel. e^m) {tot:.6e}")
order = np.argsort(-np.abs(rows[:, 2] - rows[:, 4]))
for a, b, K, G, T in rows[order[:6]]:
    print(f"  panel [{a:.5f},{b:.5f}] width {b-a:.4f}: K={K:.6e} G={G:.6e} quad={T:.6e} |K-quad|/tot={abs(K-T)/tot:.2e} |K-G|/tot={abs(K-G)/tot:.2e}")
zz = np.linspace(-0.9, 1.6, 26)
print("log post (rel m) on [-0.9, 1.6]:", np.round(lp(zz[None, :])[0] - m[0], 2).tolist())
