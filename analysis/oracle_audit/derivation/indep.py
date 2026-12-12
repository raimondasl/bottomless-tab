"""Independent from-scratch model of an instance card (audit, derivation lens).

Reads the card JSON directly; does not import bottomless.components. Noise log-densities come from
scipy.stats with scale conversions derived here from the card's "sd" (standard deviation) field:
  gaussian:  N(0, sd^2)                         -> scale = sd
  laplace:   Laplace(0, b), Var = 2 b^2         -> b = sd / sqrt(2)
  student_t: s * t_nu, Var = s^2 nu / (nu - 2)  -> s = sd * sqrt((nu - 2) / nu)
Warps x = g(z) and their inverses / log-Jacobians |d g^{-1} / dx| are written out here.
"""
from __future__ import annotations

import json
import math

import numpy as np
from scipy import stats


def noise_dist(nz: dict):
    fam, sd = nz["family"], float(nz["sd"])
    if fam == "gaussian":
        return stats.norm(loc=0.0, scale=sd)
    if fam == "laplace":
        return stats.laplace(loc=0.0, scale=sd / math.sqrt(2.0))
    if fam == "student_t":
        nu = float(nz["nu"])
        return stats.t(df=nu, loc=0.0, scale=sd * math.sqrt((nu - 2.0) / nu))
    raise ValueError(fam)


def warp_fwd(w: dict, z):
    k, a, b = w["kind"], float(w["a"]), float(w["b"])
    if k == "identity":
        return np.array(z, dtype=float)
    if k == "affine":
        return a * z + b
    if k == "exp":
        return np.exp(a * z)
    if k == "sinh":
        return np.sinh(a * z) / a
    raise ValueError(k)


def warp_inv(w: dict, x):
    """z = g^{-1}(x) and log |dz/dx|."""
    k, a, b = w["kind"], float(w["a"]), float(w["b"])
    x = np.asarray(x, dtype=float)
    if k == "identity":
        return x.copy(), np.zeros_like(x)
    if k == "affine":
        return (x - b) / a, np.full_like(x, -math.log(abs(a)))
    if k == "exp":
        # x = exp(a z)  ->  z = ln(x) / a,  dz/dx = 1 / (a x)
        return np.log(x) / a, -np.log(a * x)
    if k == "sinh":
        # x = sinh(a z) / a  ->  z = asinh(a x) / a,  dz/dx = 1 / sqrt(1 + (a x)^2)
        return np.arcsinh(a * x) / a, -0.5 * np.log1p((a * x) ** 2)
    raise ValueError(k)


def sigmoid(u):
    return 0.5 * (1.0 + np.tanh(0.5 * u))  # written differently from scipy.expit on purpose


def mech_eval(m: dict, P: np.ndarray) -> np.ndarray:
    """f(pa) = scale * (raw(pa) - shift), P [..., n_inputs]; loops written explicitly."""
    kind, prm = m["kind"], m["params"]
    p = int(m["n_inputs"])
    if kind in ("linear", "tanh", "threshold", "product"):
        w = [float(v) for v in prm["w"]]
        pre = float(prm["b"]) + sum(w[i] * P[..., i] for i in range(p))
        if kind == "linear":
            raw = pre
        elif kind == "tanh":
            raw = np.tanh(pre)
        elif kind == "threshold":
            raw = sigmoid(pre)
        else:
            raw = pre
            for i, k, q in prm.get("pairs", []):
                raw = raw + float(q) * P[..., int(i)] * P[..., int(k)]
    elif kind == "mlp":
        W = [[float(v) for v in row] for row in prm["W"]]
        c = [float(v) for v in prm["c"]]
        v = [float(t) for t in prm["v"]]
        h = len(v)
        raw = 0.0
        for u in range(h):
            act = c[u] + sum(W[i][u] * P[..., i] for i in range(p))
            raw = raw + v[u] * np.tanh(act)
    else:
        raise ValueError(kind)
    return float(m["scale"]) * (raw - float(m["shift"]))


class Card:
    def __init__(self, path: str):
        self.card = json.load(open(path))
        c = self.card
        self.nodes = c["nodes"]
        self.d = len(self.nodes)
        self.t = int(c["target"])
        self.thr = [float(v) for v in c["thresholds"]]
        self.feat = [int(j) for j in c["feature_nodes"]]
        self.dists = [noise_dist(n["noise"]) for n in self.nodes]

    def mean_of(self, j: int, Z: np.ndarray) -> np.ndarray:
        n = self.nodes[j]
        if n["mechanism"] is None:
            return np.zeros(Z.shape[:-1])
        return mech_eval(n["mechanism"], Z[..., n["parents"]])

    def latents(self, X: np.ndarray):
        """Z [n, d] (target column NaN) and the summed log-Jacobian of all inverse warps [n]."""
        Z = np.full((X.shape[0], self.d), np.nan)
        lj = np.zeros(X.shape[0])
        for col, j in enumerate(self.feat):
            Z[:, j], l = warp_inv(self.nodes[j]["warp"], X[:, col])
            lj += l
        return Z, lj

    def full_joint(self, X: np.ndarray, zgrid: np.ndarray) -> np.ndarray:
        """log p(x, z_y = z) for every row and every z in zgrid[n, G]: ALL nodes' factors + Jacobians."""
        Zo, lj = self.latents(X)
        n, G = zgrid.shape
        Z = np.repeat(Zo[:, None, :], G, axis=1)  # [n, G, d]
        Z[:, :, self.t] = zgrid
        out = np.repeat(lj[:, None], G, axis=1)
        for j in range(self.d):
            out = out + self.dists[j].logpdf(Z[:, :, j] - self.mean_of(j, Z))
        return out

    def label(self, z: np.ndarray) -> np.ndarray:
        # label k iff t_{k-1} < z <= t_k  (explicit counting, not searchsorted)
        lab = np.zeros(z.shape, dtype=int)
        for tk in self.thr:
            lab += (z > tk).astype(int)
        return lab
