"""The Markov-blanket step checked against the full joint density (audit DER-1).

Every other oracle check starts from the blanket formula p(z | x) ∝ p_y(z - f_y) prod_{c in ch(y)} p_c(...), so
none of them tests the reduction itself (docs/oracle-note.md §2). Here the joint density of (x, z_y = z) is written
out from the card alone, over ALL nodes plus every warp's log-Jacobian, with this file's own mechanism code, warp
inverses and scipy densities (no Instance.children, no Mechanism methods, no oracle code). Bayes' rule then says
full(x, z) - log p_oracle(z | x, unnormalised) must be constant in z for every row. Negative controls drop a child's
factor, drop the target's factor, or feed z into a node that is not a child; each must break the constancy.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from scipy import stats

from bottomless.oracle import _LogPost
from bottomless.scm import Instance
from bottomless.seeds import REPO_ROOT

from helpers import make_rng

OFFSETS = np.array([-6.0, -3.0, -2.0, -1.0, -0.5, -0.1, 0.0, 0.1, 0.5, 1.0, 2.0, 3.0, 6.0])  # prior sds
N_ROWS = 150


def density(noise: dict):
    """scipy distribution with standard deviation noise["sd"] (scale conversions derived here)."""
    sd = float(noise["sd"])
    if noise["family"] == "gaussian":
        return stats.norm(scale=sd)
    if noise["family"] == "laplace":  # Var(Laplace(b)) = 2 b^2
        return stats.laplace(scale=sd / math.sqrt(2.0))
    nu = float(noise["nu"])  # Var(s t_nu) = s^2 nu / (nu - 2)
    return stats.t(df=nu, scale=sd * math.sqrt((nu - 2.0) / nu))


def unwarp(warp: dict, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """z = g^-1(x) and log |dz / dx|."""
    kind, a, b = warp["kind"], float(warp["a"]), float(warp["b"])
    if kind == "identity":
        return x.copy(), np.zeros_like(x)
    if kind == "affine":  # x = a z + b
        return (x - b) / a, np.full_like(x, -math.log(abs(a)))
    if kind == "exp":  # x = exp(a z)
        return np.log(x) / a, -np.log(a * x)
    return np.arcsinh(a * x) / a, -0.5 * np.log1p((a * x) ** 2)  # x = sinh(a z) / a


def mean_of(mech: dict | None, P: np.ndarray) -> np.ndarray:
    """f(pa) = scale * (raw(pa) - shift) from the card's parameters; P has shape [..., n_inputs]."""
    if mech is None:
        return np.zeros(P.shape[:-1])
    prm, kind = mech["params"], mech["kind"]
    if kind == "mlp":
        W, c, v = (np.asarray(prm[k], dtype=float) for k in ("W", "c", "v"))
        raw = sum(v[h] * np.tanh(c[h] + sum(W[i, h] * P[..., i] for i in range(W.shape[0]))) for h in range(v.size))
    else:
        pre = float(prm["b"]) + sum(float(w) * P[..., i] for i, w in enumerate(prm["w"]))
        raw = {"linear": pre, "product": pre, "tanh": np.tanh(pre), "threshold": 0.5 * (1.0 + np.tanh(0.5 * pre))}[kind]
        for i, k, q in prm.get("pairs", []):
            raw = raw + float(q) * P[..., int(i)] * P[..., int(k)]
    return float(mech["scale"]) * (raw - float(mech["shift"]))


def full_joint(card: dict, X: np.ndarray, zgrid: np.ndarray, skip=(), inject=None) -> np.ndarray:
    """log p(x, z_y = z) [n, G] over all nodes and Jacobians. skip: nodes whose factor is left out (controls);
    inject: (node, parent slot) whose input is replaced by z (control)."""
    nodes, t = card["nodes"], card["target"]
    Z = np.full((X.shape[0], len(nodes)), np.nan)
    out = np.zeros(X.shape[0])
    for col, j in enumerate(card["feature_nodes"]):
        Z[:, j], lj = unwarp(nodes[j]["warp"], X[:, col])
        out = out + lj
    Zg = np.repeat(Z[:, None, :], zgrid.shape[1], axis=1)
    Zg[:, :, t] = zgrid
    out = np.repeat(out[:, None], zgrid.shape[1], axis=1)
    for j, node in enumerate(nodes):
        if j in skip:
            continue
        P = Zg[:, :, node["parents"]]
        if inject is not None and inject[0] == j:
            P = P.copy()
            P[:, :, inject[1]] = zgrid
        out = out + density(node["noise"]).logpdf(Zg[:, :, j] - mean_of(node["mechanism"], P))
    return out


# admitted: mlp, product, Laplace and Student-t children; a Laplace target with sinh warps; a gated (z * G) child
NAMES = ["pool-007", "pool-009", "pool-035", "binary", "sharp", "heavy"]


def spread(d: np.ndarray) -> np.ndarray:
    return d.max(axis=1) - d.min(axis=1)


@pytest.mark.parametrize("name", NAMES)
def test_full_joint_minus_blanket_is_constant(generated, name):
    if name in generated:
        inst = generated[name]
    else:
        inst = Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{name}.json").read_text()))
    card, t = inst.to_card(), inst.target
    s = inst.sample(N_ROWS, make_rng("full-joint", name))
    zgrid = s.Z[:, t][:, None] + OFFSETS[None, :] * inst.nodes[t].noise.sd
    blanket = _LogPost(inst, inst.latents_from_features(s.X))(zgrid)
    full = full_joint(card, s.X, zgrid)
    sp = spread(full - blanket)
    tol = 1e-9 * np.maximum(1.0, np.abs(full).max(axis=1))
    print(f"\n  {name}: max spread of (full joint - blanket) over z: {sp.max():.1e}")
    assert np.all(sp <= tol), sp.max()

    # negative controls: each must break the constancy on (nearly) every row
    children = [j for j, node in enumerate(card["nodes"]) if t in node["parents"]]  # read off the card here
    others = [j for j, node in enumerate(card["nodes"]) if node["parents"] and j != t and j not in children]
    controls = {"drop a child": dict(skip=(children[0],)), "drop the target": dict(skip=(t,))}
    if others:
        controls["z into a non-child"] = dict(inject=(others[-1], 0))
    for label, kw in controls.items():
        sc = spread(full_joint(card, s.X, zgrid, **kw) - blanket)
        assert np.median(sc) > 1e-2 and np.mean(sc > 1e-6) > 0.9, (label, np.median(sc))
