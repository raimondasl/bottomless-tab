"""Verifier for DER-1: the Markov-blanket reduction against the full joint, written independently of the
derivation auditor's indep.py.

Full joint: log p(x, z_y = z) = sum over ALL nodes j of log p_eps_j(z_j - f_j(z_pa(j))) + sum over observed
columns of log|d g_j^{-1}/dx_j|. Mechanisms are evaluated through the production forward path
Mechanism.__call__ on the full latent matrix (a different code path from Mechanism.varying used by the
oracle); noise densities come from scipy.stats with scale conversions written here.

(1) (full - _LogPost) must be constant in z per row (random z values, including far tails).
(2) End to end: P(y = 1 | x) from scipy.integrate.quad over exp(full joint) vs Oracle.class_probs.
(3) Negative controls: drop one child factor; drop the target's own factor.
"""
import glob
import json
import math
import os
import sys
import time

import numpy as np
from scipy import integrate, stats

from bottomless.oracle import Oracle, _LogPost
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng


def dist(nz):
    if nz.family == "gaussian":
        return stats.norm(0, nz.sd)
    if nz.family == "laplace":
        return stats.laplace(0, nz.sd / math.sqrt(2))
    return stats.t(nz.nu, 0, nz.sd * math.sqrt((nz.nu - 2) / nz.nu))


def logjac(w, x):
    if w.kind == "identity":
        return np.zeros_like(x)
    if w.kind == "affine":
        return np.full_like(x, -math.log(abs(w.a)))
    if w.kind == "exp":
        return -np.log(w.a * x)
    return -0.5 * np.log1p((w.a * x) ** 2)


def full_joint_rows(inst, D, Zobs, lj, zvals, skip=()):
    """Zobs [n, d] (target NaN), zvals [n, G] -> [n, G]."""
    n, G = zvals.shape
    t = inst.target
    Z = np.repeat(Zobs[:, None, :], G, axis=1).reshape(n * G, inst.d)
    Z[:, t] = zvals.reshape(-1)
    out = np.repeat(lj, G)
    for j, node in enumerate(inst.nodes):
        if j in skip:
            continue
        mean = np.zeros(n * G) if node.mechanism is None else node.mechanism(Z[:, node.parents])
        out = out + D[j].logpdf(Z[:, j] - mean)
    return out.reshape(n, G)


