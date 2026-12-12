"""Exact Bayes oracle for a tabular SCM instance (PLAN §5.1).

Given the observed features x, the only unknown is the target's latent value z = z_y. Its posterior
depends only on the target's Markov blanket:

    p(z | x) ∝ p_eps_y(z - f_y(pa_y)) * prod_{c in ch(y)} p_eps_c(z_c - f_c(pa_c with z_y = z))

where every z_c and every other parent value is recovered exactly from x by inverting the warps
(warp Jacobians do not depend on z and cancel).

Integration, per row (vectorised over chunks of rows):
1. Window. A uniform grid of 401 points over a window centred on the prior location. The window doubles until
   both edge values sit ``drop_nats`` below the grid maximum and the posterior mass beyond the edges is
   certified negligible. Every noise density peaks at residual 0, so the likelihood is at most
   C = prod_c max p_c, and the mass beyond an edge is at most C times the prior's tail mass there (closed form).
   That bound must sit ``tail_margin`` nats below the mass on the grid. When only this test fails, the band out
   to where it would pass is covered by ``extension_cells`` cells per side, each with a rigorous upper bound of
   the log density (step 2); the window doubles only if one of them can come within ``drop_nats`` of the grid
   maximum. A row that needs more than ``max_doublings`` doublings is flagged.
2. Resolution. The grid quadruples until ``min_peak_points`` lie within 4 nats of the maximum. Also, wherever
   the posterior can matter, no child's log density may change by more than ``cell_nats`` across a grid cell, and
   the prior may not rise by more than that above its end values (on the cell holding the prior location). A
   child's change is bounded from a bound T on the total variation of its residual r on the cell: T / b
   (Laplace), (min(|r(a)|, |r(b)|) + T) T / s^2 (Gaussian) and (nu + 1) T / (2 s sqrt(nu)) (Student-t, its largest
   log-density slope). Inside a cell the log density can exceed the larger end value by the sum of these changes
   (plus the prior's rise), which grows with the number of children. For ordinary rows a bound on every child
   mechanism's slope over the window, with |r| <= s sqrt(2 (L - m + drop_nats)) where cells can matter (L the
   largest possible log density, m the grid maximum), settles this: each change at most ``cell_nats``, their sum
   at most ``cell_sum_nats``, and the fine stage's panel width too (step 4). Otherwise each grid cell gets an upper
   bound of the log density: the prior at the cell's point nearest mu, plus each child's density at the distance
   from 0 to its residual's range on the cell (endpoint values widened by T). Cells more than ``drop_nats`` below
   the maximum are ignored; the rest are bisected until each child's change is at most ``cell_nats``. Hitting a cap
   flags the row. A very wide row (grid points x hidden units above ``point_budget``) is scanned in blocks of
   columns.
3. Mass interval [lo, hi]: the hull of grid points within ``drop_nats`` of the maximum, padded by one point; for rows
   checked cell by cell, also every final cell whose upper bound comes within ``drop_nats`` of the maximum, since
   the cell rule does not bound how far the sum over many children rises inside a cell.
4. Fine integration over [lo, hi] with Gauss-Kronrod 15 panels: ``panels`` equal panels, plus an edge at every
   requested breakpoint (class thresholds, or z values for a PIT), at the prior location for a Laplace target,
   at every root of a Laplace child's residual (density kinks), across the transition zone of every sharp tanh
   unit, and, for rows checked cell by cell, edges from the final cells that can matter (scan cells and bisected
   pieces): at both ends of every run of adjacent cells, and at the start of each cell at which the cumulative
   residual change (root-sum-square over the children, in noise scales) crosses a multiple of ``panel_tv``. Where
   the uniform panels are wider than ``panel_tv`` prior scales, the prior's residual z - mu counts too, so the
   prior's own mode cannot fall between Kronrod nodes. A cell whose combined change exceeds panel_tv / 2 is cut
   into equal pieces that share it. On the fast path the uniform panels already keep the root-sum-square of the
   children's and the prior's residual changes within ``panel_tv``. Panels follow residual change and unit scale
   rather than log-density change: GK15 integrates a smooth factor accurately however many nats it spans, as long
   as the panel is not wide next to the factor's own scale.
   Sharp units: a child's tanh unit (an mlp hidden unit, or a tanh or threshold mechanism) a tanh(W z + beta)
   is sharp when |W| times the uniform panel width exceeds ``unit_width``. Its zone is where the unit's residual
   change beyond it could still move the log density by more than ``unit_nats``; edges cross the zone at most
   unit_width / |W| apart, so no panel there is wider than a fixed multiple of the unit's own scale (its poles sit
   pi / (2 |W|) off the real axis), and on any panel outside it the unit moves the log density by at most
   unit_nats. Kinks: residuals are bracketed on a grid; a cell is bisected until it is provably root-free (no sign
   change, and a total variation below |r(a)| + |r(b)|) or provably monotone (its excursions against the main
   direction total at most 1e-12 noise scales); monotone cells with a sign change are then bisected to machine
   precision. A residual sign change among the Kronrod nodes and the two edges of one panel means a missed kink
   and flags the row.
5. Error. Per row, the largest of: the Kronrod-15 minus Gauss-7 difference over the outputs, the certified mass
   outside the window relative to the integral, and an estimate of the floating-point floor (one ulp of each
   factor's log density, plus its slope times one ulp of the terms behind its residual, at the posterior's 1% and
   99% quantiles, where the slopes bound those over the bulk of the mass). Rows above ``tol``
   have every panel split in two, up to ``max_panels`` / ``panels`` pieces per panel. Flagged rows get err = inf.
   Rows above ``error_budget`` warn, or raise OracleError naming them with strict=True.
Rows are independent. A row that cannot be resolved (non-finite features or log density, too many doublings, a
cap, or more than ``max_row_work`` evaluations in the fine stage) is flagged without affecting the others; rows
with many extra panel edges are integrated in groups of their own, and evaluations are split so that no array
exceeds ``point_budget`` (rows x points x hidden units).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.special import log_ndtr, logsumexp, ndtri_exp

from .scm import Instance

# Gauss-Kronrod 15 / Gauss 7 on [-1, 1] (QUADPACK qk15 constants).
_XGK = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                 0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                 0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                 0.207784955007898467600689403773245, 0.0])
_WGK = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                 0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                 0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                 0.204432940075298892414161999234649, 0.209482141084727828012999174891714])
_WG = np.array([0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
                0.381830050505118944950369775488975, 0.417959183673469387755102040816327])
NODES = np.concatenate([-_XGK[:-1], _XGK[::-1]])  # 15 nodes, ascending
W_KRONROD = np.concatenate([_WGK[:-1], _WGK[::-1]])
_wg_full = np.zeros(8)
_wg_full[[1, 3, 5, 7]] = _WG
W_GAUSS = np.concatenate([_wg_full[:-1], _wg_full[::-1]])


@dataclass(frozen=True)
class QuadConfig:
    window_sd: float = 12.0  # initial half-window in prior sds (gaussian target noise)
    laplace_window_sd: float = 30.0
    coarse_points: int = 401
    min_peak_points: int = 5
    max_coarse_points: int = 401 * 64
    drop_nats: float = 40.0
    tail_margin: float = 40.0  # certified mass beyond the window <= exp(-tail_margin) x the mass on the grid
    extension_cells: int = 8  # cells per side that certify the band out to where the tail bound passes
    max_doublings: int = 12  # window doublings per row before the row is flagged
    cell_nats: float = 1.0  # max change of a child's log density across a grid cell where the posterior can matter
    cell_sum_nats: float = 4.0  # fast path: max change of all factors' log densities together across a grid cell
    panel_tv: float = 2.0  # max combined residual change (noise scales, root-sum-square) across one fine panel
    unit_width: float = 2.0  # max |W| x panel width across a sharp tanh unit's transition zone
    unit_nats: float = 1e-14  # max change of the log density a sharp unit can make on a panel outside its zone
    max_refine_depth: int = 50
    max_refine_points: int = 20_000  # bisection points, or unit-zone edges, per row before the row is flagged
    kink_grid: int = 129
    max_kink_depth: int = 60
    max_kink_cells: int = 20_000  # cells bisected per Laplace child per row in the kink search before flagging
    max_kinks: int = 64  # roots per Laplace child per row before the row is flagged
    panels: int = 32  # uniform panels over the mass window, before breakpoints are inserted
    max_panels: int = 2048  # panels x pieces per panel when rows above tol are refined
    tol: float = 1e-10
    error_budget: float = 1e-8  # rows above this after refinement warn (raise with strict=True)
    chunk_rows: int = 512
    point_budget: int = 2_000_000  # max (rows x points x hidden units) evaluated at once
    max_row_work: int = 200_000_000  # fine-stage (points x hidden units) per row before the row is flagged


class OracleError(RuntimeError):
    """A strict call found rows whose error estimate exceeds the budget (err = inf: rows the oracle flagged).
    ``rows`` holds their indices."""

    def __init__(self, msg: str, rows: np.ndarray | None = None):
        super().__init__(msg)
        self.rows = np.array([], dtype=int) if rows is None else np.asarray(rows)


@dataclass
class Posterior:
    log_norm: np.ndarray  # [n] log of the integral of the unnormalised posterior density
    cdf: np.ndarray | None  # [n, m] P(z <= break_k | x)
    mean: np.ndarray | None  # [n] E[z | x]
    var: np.ndarray | None  # [n] Var(z | x)
    err: np.ndarray  # [n] estimated max abs error over the returned cdf / mean / var (inf: flagged row, maybe NaN)
    panels: np.ndarray  # [n] uniform panels times pieces per panel actually used


# per-mechanism bounds in the target's input z (the mechanism kinds of components.Mechanism) -----------------
def _n_units(mech) -> int:
    return int(np.asarray(mech.params["v"]).shape[0]) if mech.kind == "mlp" else 1


def _product_quad(mech, j: int) -> float:
    """Coefficient of z^2 in a product mechanism's raw output."""
    return float(sum(float(q) for i, k, q in mech.params.get("pairs", []) if int(i) == j and int(k) == j))


def _product_lin(mech, fixed: np.ndarray, j: int) -> np.ndarray:
    """Per-row coefficient of z in a product mechanism's raw output."""
    B = np.full(fixed.shape[0], float(np.asarray(mech.params["w"], dtype=float)[j]))
    for i, k, q in mech.params.get("pairs", []):
        i, k, q = int(i), int(k), float(q)
        if (i == j) != (k == j):
            B = B + q * fixed[:, k if i == j else i]
    return B


def _mlp_hidden(mech, fixed: np.ndarray, j: int, z: np.ndarray) -> np.ndarray:
    """Hidden-unit activations [r, N, H] of an mlp mechanism with input j set to z [r, N]."""
    W = np.asarray(mech.params["W"], dtype=float)
    base = fixed @ W - fixed[:, j : j + 1] * W[j] + np.asarray(mech.params["c"], dtype=float)
    return np.tanh(base[:, None, :] + z[..., None] * W[j])


def _units(mech, fixed: np.ndarray, j: int):
    """A child mechanism as tanh units of the target: f varies by a_h tanh(W_h z + beta_h) per unit. Returns W [H],
    the per-row offsets beta [r, H] and the amplitudes a [H], or None for linear and product mechanisms."""
    s = abs(mech.scale)
    if mech.kind == "mlp":
        W = np.asarray(mech.params["W"], dtype=float)
        beta = fixed @ W - fixed[:, j : j + 1] * W[j] + np.asarray(mech.params["c"], dtype=float)
        return W[j], beta, s * np.abs(np.asarray(mech.params["v"], dtype=float))
    if mech.kind in ("tanh", "threshold"):
        w = np.asarray(mech.params["w"], dtype=float)
        beta = (fixed @ w - fixed[:, j] * w[j] + float(np.asarray(mech.params["b"], dtype=float)))[:, None]
        if mech.kind == "tanh":
            return w[j : j + 1], beta, np.array([s])
        return 0.5 * w[j : j + 1], 0.5 * beta, np.array([0.5 * s])  # expit(u) = (1 + tanh(u / 2)) / 2
    return None


def _magnitude(mech, P: np.ndarray, j: int, dens: np.ndarray) -> np.ndarray:
    """Per row, the size of the round-off in a mechanism's output at inputs P [r, n_inputs] (input j the target), in
    ulp: the terms it adds up, and for tanh units the terms of each pre-activation times the unit's slope there. A
    unit's slope counts at most 16 dens / |W|, dens being the posterior's peak density (per row): rounding its
    pre-activation moves its transition by an ulp of the terms over |W|, which moves at most that distance times dens
    of the mass. dens is at least 1 / (hi - lo), so a mass concentrated at a transition is not discounted."""
    A = {k: np.abs(np.asarray(v, dtype=float)) for k, v in mech.params.items() if k != "pairs"}
    absP = np.abs(P)
    with np.errstate(divide="ignore"):
        if mech.kind == "mlp":
            W, c = np.asarray(mech.params["W"], dtype=float), np.asarray(mech.params["c"], dtype=float)
            slope = np.minimum(1.0 - np.tanh(P @ W + c) ** 2, 16.0 * dens[:, None] / np.abs(W[j]))
            out = (slope * (absP @ A["W"] + A["c"]) + 1.0) @ A["v"]
        else:
            out = absP @ A["w"] + A["b"]
            for i, k, q in mech.params.get("pairs", []):
                out = out + abs(float(q)) * absP[:, int(i)] * absP[:, int(k)]
            if mech.kind in ("tanh", "threshold"):
                w = np.asarray(mech.params["w"], dtype=float)
                pre = P @ w + float(np.asarray(mech.params["b"], dtype=float))
                slope = 1.0 - np.tanh(pre) ** 2 if mech.kind == "tanh" else 0.25 * (1.0 - np.tanh(0.5 * pre) ** 2)
                out = np.minimum(slope, 16.0 * dens / abs(w[j])) * out + 1.0
    return abs(mech.scale) * (out + abs(mech.shift))


def _slope_bound(mech, fixed: np.ndarray, j: int, zlo: np.ndarray, zhi: np.ndarray) -> np.ndarray:
    """Per-row upper bound on |df/dz| over [zlo, zhi]."""
    s = abs(mech.scale)
    if mech.kind == "mlp":
        p = mech.params
        return np.full(zlo.shape, s * float(np.abs(np.asarray(p["v"], float) * np.asarray(p["W"], float)[j]).sum()))
    if mech.kind == "product":
        B, C = _product_lin(mech, fixed, j), _product_quad(mech, j)
        return s * np.maximum(np.abs(B + 2.0 * C * zlo), np.abs(B + 2.0 * C * zhi))
    w = abs(float(np.asarray(mech.params["w"], dtype=float)[j]))
    return np.full(zlo.shape, s * w / (4.0 if mech.kind == "threshold" else 1.0))


def _tv(mech, fixed, j, zc, za, zb, ra, rb) -> tuple[np.ndarray, np.ndarray]:
    """Upper bound on the total variation of a child's residual over each cell [za, zb] ([r, n]; ra, rb at the ends,
    zc the child's value), and the residual's excursions against its main direction on the cell (0: monotone).
    Exact for linear, tanh, threshold and product mechanisms; unit by unit for mlp."""
    d = np.abs(rb - ra)
    if mech.kind in ("linear", "tanh", "threshold"):
        return d, np.zeros_like(d)  # monotone in z
    if mech.kind == "product":  # quadratic: through its vertex on the cells that hold it
        C = _product_quad(mech, j)
        if C == 0.0:
            return d, np.zeros_like(d)
        zs = (-_product_lin(mech, fixed, j) / (2.0 * C))[:, None]
        inside = (za < zs) & (zs < zb)
        if not inside.any():
            return d, np.zeros_like(d)
        rs = zc[:, None] - mech.varying(fixed, j, zs)
        left, right = np.abs(rs - ra), np.abs(rb - rs)
        return np.where(inside, left + right, d), np.where(inside, np.minimum(left, right), 0.0)
    dT = (_mlp_hidden(mech, fixed, j, zb) - _mlp_hidden(mech, fixed, j, za)) * (mech.scale * np.asarray(
        mech.params["v"], dtype=float))  # a sum of monotone units
    up, down = np.maximum(dT, 0.0).sum(axis=-1), np.maximum(-dT, 0.0).sum(axis=-1)
    return up + down, np.minimum(up, down)


def _grid_residual_tv(mech, fixed: np.ndarray, j: int, zc: np.ndarray, z: np.ndarray):
    """A child's residual on sorted grids z [r, N], and per cell [r, N-1] the bound on its total variation and its
    excursions against the main direction (as _tv)."""
    if mech.kind == "mlp":  # one pass over the hidden units gives everything
        T = _mlp_hidden(mech, fixed, j, z)
        v = np.asarray(mech.params["v"], dtype=float)
        res = zc[:, None] - mech.scale * (T @ v - mech.shift)
        dT = np.diff(T, axis=1) * (mech.scale * v)
        up, down = np.maximum(dT, 0.0).sum(axis=-1), np.maximum(-dT, 0.0).sum(axis=-1)
        return res, up + down, np.minimum(up, down)
    res = zc[:, None] - mech.varying(fixed, j, z)
    return (res,) + _tv(mech, fixed, j, zc, z[:, :-1], z[:, 1:], res[:, :-1], res[:, 1:])


def _variation(noise, ra: np.ndarray, rb: np.ndarray, tv: np.ndarray) -> np.ndarray:
    """Upper bound on the change of a child's log density over a cell, from its residual at the ends and the bound on
    the residual's total variation (module docstring, step 2)."""
    s = noise.scale
    if noise.family == "laplace":
        return tv / s
    if noise.family == "gaussian":  # |r^2 - r'^2| / (2 s^2), with |r| <= min(|r(a)|, |r(b)|) + tv on the cell
        return (np.minimum(np.abs(ra), np.abs(rb)) + tv) * tv / s ** 2
    return (noise.nu + 1.0) / (2.0 * s * math.sqrt(noise.nu)) * tv


def _log_slope(noise, r_max: np.ndarray) -> np.ndarray:
    """Upper bound on |d log p / dr| for |r| <= r_max."""
    s = noise.scale
    if noise.family == "laplace":
        return np.full(np.shape(r_max), 1.0 / s)
    if noise.family == "gaussian":
        return r_max / s ** 2
    return np.full(np.shape(r_max), (noise.nu + 1.0) / (2.0 * s * math.sqrt(noise.nu)))


def _by_row(rows: np.ndarray, values: np.ndarray, r: int) -> np.ndarray:
    """Scatter values into a NaN-padded [r, M] array, sorted within each row."""
    order = np.lexsort((values, rows))
    rows, values = rows[order], values[order]
    counts = np.bincount(rows, minlength=r)
    slot = np.arange(rows.size) - np.repeat(np.cumsum(counts) - counts, counts)
    out = np.full((r, int(max(counts.max(initial=0), 1))), np.nan)
    out[rows, slot] = values
    return out


def _pieces(n: int, size: int):
    """Slices of at most size (at least 1) covering range(n)."""
    size = max(1, size)
    return (slice(s, min(n, s + size)) for s in range(0, n, size))


_NO_POINTS = (np.array([], dtype=int), np.array([]))


class _LogPost:
    """Unnormalised log posterior of z for a block of rows."""

    def __init__(self, inst: Instance, Zobs: np.ndarray):
        t = inst.target
        node_t = inst.nodes[t]
        self.mu = node_t.mean(Zobs)
        self.prior = node_t.noise
        self.children = []
        for c in inst.children(t):
            node = inst.nodes[c]
            j = node.parents.index(t)
            fixed = Zobs[:, node.parents].copy()
            fixed[:, j] = 0.0  # placeholder for the target; every other parent is observed and finite
            self.children.append((node.mechanism, fixed, j, Zobs[:, c], node.noise))
        # every noise density peaks at residual 0, so the likelihood never exceeds exp(log_cmax)
        self.log_cmax = float(sum(nz.logpdf(np.zeros(1))[0] for *_, nz in self.children))
        self.lmax = self.log_cmax + float(self.prior.logpdf(np.zeros(1))[0])  # the log posterior never exceeds this
        self.units = max([_n_units(ch[0]) for ch in self.children], default=1)  # hidden units per evaluated point

    def rows(self, idx: np.ndarray) -> "_LogPost":
        sub = object.__new__(_LogPost)
        sub.mu = self.mu[idx]
        sub.prior = self.prior
        sub.children = [(m, f[idx], j, xc[idx], nz) for m, f, j, xc, nz in self.children]
        sub.log_cmax, sub.lmax, sub.units = self.log_cmax, self.lmax, self.units
        return sub

    def __call__(self, z: np.ndarray, panel_nodes: int = 0, edges: np.ndarray | None = None):
        """Log posterior at z [r, N]. With panel_nodes, z holds consecutive panels of that many nodes between the
        given edges [r, N / panel_nodes + 1], and a second output flags rows where a Laplace child's residual takes
        both signs among one panel's nodes and edges (a missed kink)."""
        out = self.prior.logpdf(z - self.mu[:, None])
        missed = np.zeros(z.shape[0], dtype=bool) if panel_nodes else None
        for mech, fixed, j, zc, noise in self.children:
            res = zc[:, None] - mech.varying(fixed, j, z)
            out = out + noise.logpdf(res)
            if panel_nodes and noise.family == "laplace":
                tiny = 1e-9 * noise.scale  # excursions this small change the integral negligibly
                shape = (z.shape[0], -1, panel_nodes)
                re = zc[:, None] - mech.varying(fixed, j, edges)  # the edges close the zone before the first node
                pos = (res > tiny).reshape(shape).any(axis=2) | (re[:, :-1] > tiny) | (re[:, 1:] > tiny)
                neg = (res < -tiny).reshape(shape).any(axis=2) | (re[:, :-1] < -tiny) | (re[:, 1:] < -tiny)
                missed |= (pos & neg).any(axis=1)
        return out if missed is None else (out, missed)

    def parts(self, z: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        """Log posterior and every child's residual at z [r, N]."""
        out = self.prior.logpdf(z - self.mu[:, None])
        res = []
        for mech, fixed, j, zc, noise in self.children:
            res.append(zc[:, None] - mech.varying(fixed, j, z))
            out = out + noise.logpdf(res[-1])
        return out, res

    def tv(self, za, zb, ra, rb) -> list[np.ndarray]:
        return [_tv(mech, fixed, j, zc, za, zb, a, b)[0]
                for (mech, fixed, j, zc, _), a, b in zip(self.children, ra, rb)]

    def cell_ub(self, za, zb, ra, rb, tv, mu=None) -> np.ndarray:
        """Upper bound of the log posterior on each cell [za, zb]: the prior at the cell's point nearest mu, plus each
        child's log density at the distance from 0 to its residual's range on the cell. mu: per-row prior locations, if
        the rows of za are not those of this block."""
        mu = (self.mu if mu is None else mu)[:, None]
        ub = self.prior.logpdf(np.maximum(0.0, np.maximum(za - mu, mu - zb)))
        for (*_, nz), a, b, t in zip(self.children, ra, rb, tv):
            e = np.maximum(0.0, 0.5 * (t - np.abs(b - a)))  # how far the residual can leave [min, max] of its ends
            ub = ub + nz.logpdf(np.maximum(0.0, np.maximum(np.minimum(a, b) - e, -np.maximum(a, b) - e)))
        return ub

    def variation(self, za, zb, ra, rb, tv, mu=None) -> np.ndarray:
        """Per cell, the largest change of any child's log density, or the prior's rise above its end values on the
        cell that holds mu (module docstring, step 2). mu as for cell_ub."""
        mu = (self.mu if mu is None else mu)[:, None]
        d = np.maximum(0.0, np.minimum(mu - za, zb - mu))  # from mu to the nearer end, if mu is inside
        s = self.prior.scale
        v = d / s if self.prior.family == "laplace" else 0.5 * (d / s) ** 2
        for (*_, nz), a, b, t in zip(self.children, ra, rb, tv):
            v = np.maximum(v, _variation(nz, a, b, t))
        return v

    def kinks(self, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray, cfg: QuadConfig):
        """Points in [lo, hi] where a Laplace child's residual is zero (density kinks), for the given rows, as
        (rows, z), and a flag for rows whose roots could not all be isolated within the caps (module docstring,
        step 4)."""
        r = self.mu.shape[0]
        flag = np.zeros(r, dtype=bool)
        out_r, out_z = [_NO_POINTS[0]], [_NO_POINTS[1]]
        u = np.linspace(0.0, 1.0, cfg.kink_grid)
        for mech, fixed, j, zc, nz in self.children:
            if nz.family != "laplace" or not rows.size:
                continue
            tol = 1e-12 * nz.scale  # excursions this small move the log density by less than 2e-12 nats
            per = max(1, cfg.point_budget // _n_units(mech))  # points per mechanism evaluation

            def resid(cr, x):
                out = np.empty(cr.size)
                for k in _pieces(cr.size, per):
                    out[k] = zc[cr[k]] - mech.varying(fixed[cr[k]], j, x[k, None])[:, 0]
                return out

            def tv_cells(cr, a, b, fa, fb):
                t, w = np.empty(cr.size), np.empty(cr.size)
                for k in _pieces(cr.size, per):
                    i = cr[k]
                    tk, wk = _tv(mech, fixed[i], j, zc[i], a[k, None], b[k, None], fa[k, None], fb[k, None])
                    t[k], w[k] = tk[:, 0], wk[:, 0]
                return t, w

            for blk in _pieces(rows.size, per // cfg.kink_grid):
                rr = rows[blk]
                z = lo[rr][:, None] + (hi[rr] - lo[rr])[:, None] * u[None, :]
                res, tv, wig = _grid_residual_tv(mech, fixed[rr], j, zc[rr], z)
                cr = np.repeat(rr, cfg.kink_grid - 1)
                a, b, fa, fb, t, w = (x.ravel() for x in (z[:, :-1], z[:, 1:], res[:, :-1], res[:, 1:], tv, wig))
                R, A, B, FA = [], [], [], []
                cells = np.zeros(r, dtype=int)
                for depth in range(cfg.max_kink_depth + 1):
                    if depth:
                        t, w = tv_cells(cr, a, b, fa, fb)
                    lost = ~(np.isfinite(fa) & np.isfinite(fb) & np.isfinite(t))
                    flag[cr[lost]] = True
                    change = np.sign(fa) * np.sign(fb) <= 0
                    mono = w <= tol
                    one = change & mono & ~lost  # exactly one root, up to a negligible excursion
                    free = ~change & (mono | (t < np.abs(fa) + np.abs(fb)))  # cannot reach 0
                    R.append(cr[one]), A.append(a[one]), B.append(b[one]), FA.append(fa[one])
                    split = ~(one | free | lost)
                    n = np.bincount(cr[split], minlength=r)
                    over = (n > 0) & ((cells + n > cfg.max_kink_cells) | (depth == cfg.max_kink_depth))
                    flag |= over
                    split &= ~over[cr]
                    if not split.any():
                        break
                    cells += np.bincount(cr[split], minlength=r)
                    cr, a, b, fa, fb = cr[split], a[split], b[split], fa[split], fb[split]
                    mid = 0.5 * (a + b)
                    fm = resid(cr, mid)
                    cr = np.concatenate([cr, cr])
                    a, b, fa, fb = (np.concatenate(p) for p in ((a, mid), (mid, b), (fa, fm), (fm, fb)))
                cr, a, b, fa = (np.concatenate(p) for p in (R, A, B, FA))
                for _ in range(64):  # bisection to machine precision
                    mid = 0.5 * (a + b)
                    fm = resid(cr, mid)
                    same = np.sign(fm) == np.sign(fa)
                    a = np.where(same, mid, a)
                    fa = np.where(same, fm, fa)
                    b = np.where(same, b, mid)
                flag |= np.bincount(cr, minlength=r) > cfg.max_kinks
                out_r.append(cr), out_z.append(0.5 * (a + b))
        return np.concatenate(out_r), np.concatenate(out_z), flag

    def zones(self, rows: np.ndarray, lo: np.ndarray, hi: np.ndarray, m: np.ndarray, cfg: QuadConfig):
        """Panel edges across the transition zones of sharp tanh units (module docstring, step 4), for the given rows,
        as (rows, z), and a flag for rows that would need more than max_refine_points of them."""
        r = self.mu.shape[0]
        flag = np.zeros(r, dtype=bool)
        out_r, out_z = [_NO_POINTS[0]], [_NO_POINTS[1]]
        if not rows.size:
            return out_r[0], out_z[0], flag
        lo_r, hi_r = lo[rows], hi[rows]
        href = (hi_r - lo_r) / cfg.panels
        R = np.sqrt(2.0 * (np.maximum(self.lmax - m[rows], 0.0) + cfg.drop_nats))  # |r| / s where cells can matter
        total = np.zeros(rows.size)
        for mech, fixed, j, zc, nz in self.children:
            if mech.kind not in ("mlp", "tanh", "threshold"):  # linear and product mechanisms have no tanh units
                continue
            for blk in _pieces(rows.size, cfg.point_budget // _n_units(mech)):
                W, beta, amp = _units(mech, fixed[rows[blk]], j)
                aW = np.abs(W)
                K = _log_slope(nz, R[blk, None] * nz.scale + 2.0 * amp[None, :])  # [n, H]
                reach = 2.0 * amp * K  # the most the unit can move the log density
                sharp = (aW * href[blk, None] > cfg.unit_width) & (reach > cfg.unit_nats)
                if not sharp.any():
                    continue
                i, h = np.nonzero(sharp)
                half = 0.5 * np.log(reach[i, h] / cfg.unit_nats) / aW[h]  # beyond it: K 2a exp(-2|W|d) <= unit_nats
                centre = -beta[i, h] / W[h]
                i = i + blk.start
                zl, zh = np.maximum(centre - half, lo_r[i]), np.minimum(centre + half, hi_r[i])
                keep = zh > zl
                i, h, zl, zh = i[keep], h[keep], zl[keep], zh[keep]
                n = np.ceil((zh - zl) * aW[h] / cfg.unit_width).astype(int)
                total += np.bincount(i, weights=n + 1, minlength=rows.size)
                k = np.repeat(np.arange(i.size), n + 1)
                pos = np.arange(k.size) - np.repeat(np.cumsum(n + 1) - (n + 1), n + 1)
                out_r.append(rows[i][k]), out_z.append(zl[k] + (zh - zl)[k] * (pos / n[k]))
        over = total > cfg.max_refine_points
        flag[rows[over]] = True
        er, ez = np.concatenate(out_r), np.concatenate(out_z)
        keep = ~flag[er]
        return er[keep], ez[keep], flag


class Oracle:
    def __init__(self, inst: Instance, config: QuadConfig | None = None):
        self.inst = inst
        self.cfg = config or QuadConfig()

    # public API ----------------------------------------------------------------------------------
    def posterior(self, X: np.ndarray, breaks: np.ndarray | None = None, moments: bool = False,
                  strict: bool = False) -> Posterior:
        """breaks: None, [m] (same for every row) or [n, m]. Rows the oracle cannot resolve get err = inf (their values
        may be NaN). strict: raise OracleError naming the rows whose error estimate exceeds the budget, instead of
        warning."""
        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        if breaks is not None:
            breaks = np.asarray(breaks, dtype=float)
            if breaks.ndim == 1:
                breaks = np.broadcast_to(breaks, (n, breaks.shape[0]))
        Zobs = self.inst.latents_from_features(X)
        observed = [j for j in range(self.inst.d) if j != self.inst.target]
        ok = np.flatnonzero(np.all(np.isfinite(Zobs[:, observed]), axis=1))  # rows with non-finite features: flagged
        out = {"log_norm": np.full(n, np.nan), "err": np.full(n, np.inf), "panels": np.zeros(n, dtype=int),
               "cdf": None if breaks is None else np.full((n, breaks.shape[1]), np.nan),
               "mean": np.full(n, np.nan) if moments else None, "var": np.full(n, np.nan) if moments else None}
        for s in range(0, ok.size, self.cfg.chunk_rows):
            idx = ok[s : s + self.cfg.chunk_rows]
            lp = _LogPost(self.inst, Zobs[idx])
            res = self._solve(lp, None if breaks is None else breaks[idx], moments)
            for k, v in res.items():
                if out.get(k) is not None:
                    out[k][idx] = v
        if np.any(np.isnan(out["err"])):
            raise FloatingPointError("NaN error estimate in the posterior")
        done = np.isfinite(out["err"])
        for k in ("log_norm", "cdf", "mean", "var"):
            if out[k] is not None and not np.all(np.isfinite(out[k][done])):
                raise FloatingPointError(f"non-finite {k} in a row the oracle did not flag")
        over = np.flatnonzero(~(out["err"] <= self.cfg.error_budget))
        if over.size:
            msg = (f"{over.size} of {n} rows have an estimated error above {self.cfg.error_budget:g} "
                   f"(max {out['err'].max():.3g}; inf marks rows the oracle could not resolve): rows "
                   f"{', '.join(str(int(i)) for i in over[:10])}{', ...' if over.size > 10 else ''}")
            if strict:
                raise OracleError(msg, over)
            warnings.warn(msg, RuntimeWarning)
        return Posterior(**out)

    def class_probs(self, X: np.ndarray, strict: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """P(y = k | x) for every row, and the per-row error estimate."""
        if self.inst.task != "classification":
            raise ValueError("class_probs needs a classification instance")
        post = self.posterior(X, breaks=np.asarray(self.inst.thresholds), strict=strict)
        cdf = np.concatenate([np.zeros((X.shape[0], 1)), post.cdf, np.ones((X.shape[0], 1))], axis=1)
        P = np.clip(np.diff(cdf, axis=1), 0.0, None)  # round-off can leave -1e-16
        return P / P.sum(axis=1, keepdims=True), post.err

    def moments(self, X: np.ndarray, strict: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """E[z | x], Var(z | x) and the per-row error estimate."""
        post = self.posterior(X, moments=True, strict=strict)
        return post.mean, post.var, post.err

    # internals -----------------------------------------------------------------------------------
    def _solve(self, lp: _LogPost, breaks: np.ndarray | None, moments: bool) -> dict:
        cfg = self.cfg
        r = lp.mu.shape[0]
        n_user = 0 if breaks is None else breaks.shape[1]
        res = {"log_norm": np.full(r, np.nan), "err": np.full(r, np.inf), "panels": np.zeros(r, dtype=int)}
        if breaks is not None:
            res["cdf"] = np.full((r, n_user), np.nan)
        if moments:
            res["mean"], res["var"] = np.full(r, np.nan), np.full(r, np.nan)
        lo, hi, m, info = self._locate(lp)
        bad = info["flagged"] | info["dead"]
        alive = np.flatnonzero(~info["dead"])
        if not alive.size:
            return res
        pts = [info["refined"]]  # extra panel edges as (rows, z)
        if lp.prior.family == "laplace":
            pts.append((alive, lp.mu[alive]))  # kink of the target's own noise density
        kr, kz, kflag = lp.kinks(alive, lo, hi, cfg)
        ur, uz, uflag = lp.zones(alive, lo, hi, m, cfg)
        bad |= kflag | uflag
        er = np.concatenate([p[0] for p in pts] + [kr, ur])
        ez = np.concatenate([p[1] for p in pts] + [kz, uz])
        keep = (ez > lo[er]) & (ez < hi[er])
        er, ez = er[keep], ez[keep]
        order = np.lexsort((ez, er))
        er, ez = er[order], ez[order]
        first = np.ones(er.size, dtype=bool)
        first[1:] = (er[1:] != er[:-1]) | (ez[1:] != ez[:-1])
        er, ez = er[first], ez[first]
        n_extra = np.bincount(er, minlength=r)
        work = (cfg.panels + 1 + n_user + n_extra) * NODES.size * lp.units  # fine-stage work per row and pass
        bad |= work > cfg.max_row_work
        # rows with many extra edges are integrated in groups of their own, so they do not pad the other rows
        group = np.where(n_extra <= 64, 0, np.ceil(np.log2(np.maximum(n_extra, 1))).astype(int))
        pieces = np.ones(r, dtype=int)
        where = np.full(r, -1)
        zq = np.zeros((r, 2))  # the nodes at the posterior's 1% and 99% quantiles
        dens = np.zeros(r)  # the posterior's peak density (largest node value over the integral)
        todo = alive[~(work[alive] > cfg.max_row_work)]
        while todo.size:
            for g, p in sorted(set(zip(group[todo].tolist(), pieces[todo].tolist()))):
                idx = todo[(group[todo] == g) & (pieces[todo] == p)]
                where[idx] = np.arange(idx.size)
                sel = where[er] >= 0
                extra = _by_row(where[er[sel]], ez[sel], idx.size) if sel.any() else None
                where[idx] = -1
                sub = self._fine(lp if idx.size == r else lp.rows(idx), lo[idx], hi[idx], m[idx],
                                 None if breaks is None else breaks[idx], extra, moments, p)
                bad[idx] |= sub.pop("missed") | sub.pop("lost")
                zq[idx], dens[idx] = sub.pop("zq"), sub.pop("dens")
                for k, v in sub.items():
                    res[k][idx] = v
            # NaN counts as unconverged
            todo = todo[~(res["err"][todo] <= cfg.tol) & ~bad[todo] & (2 * pieces[todo] * cfg.panels <= cfg.max_panels)
                        & (2 * pieces[todo] * work[todo] <= cfg.max_row_work)]
            pieces[todo] *= 2
        with np.errstate(over="ignore", invalid="ignore"):
            trunc = np.exp(info["log_tail"] - res["log_norm"])  # certified relative mass outside the scanned window
        floor = np.zeros(r)  # applied after refinement, which cannot lower it
        for k in _pieces(r, cfg.point_budget // lp.units):
            sub = lp if k.stop - k.start == r else lp.rows(np.arange(k.start, k.stop))
            for c in range(zq.shape[1]):
                floor[k] = np.maximum(floor[k], self._round_off(sub, zq[k, c], dens[k]))
        floor[np.isnan(floor)] = np.inf  # e.g. 0 x inf when a saturated unit's terms overflow: flag the row
        res["err"] = np.where(bad, np.inf, np.maximum(np.maximum(res["err"], trunc), floor))
        res["panels"] = np.where(info["dead"], 0, pieces * cfg.panels)
        return res

    def _scan(self, lp: _LogPost, center: np.ndarray, half: np.ndarray, G: int):
        u = np.linspace(-1.0, 1.0, G)
        z = center[:, None] + half[:, None] * u[None, :]
        vals, lost, _ = self._eval(lp, z)
        return z, vals, lost

    def _eval(self, lp: _LogPost, z: np.ndarray, panel_nodes: int = 0, edges: np.ndarray | None = None):
        """Log posterior at z [r, N], in pieces of at most point_budget (rows x points x hidden units). Returns the
        values (-inf in rows with a non-finite value), a flag for those rows and, with panel_nodes, the missed-kink
        flag of _LogPost.__call__."""
        r, N = z.shape
        missed = np.zeros(r, dtype=bool)
        per_row = max(N, 1) * lp.units
        if per_row <= self.cfg.point_budget:
            step = self.cfg.point_budget // per_row
            blocks = [(np.arange(s, min(r, s + step)), slice(0, N)) for s in range(0, r, step)]
        else:  # one row at a time, in blocks of whole panels
            cols = max(1, self.cfg.point_budget // lp.units)
            if panel_nodes:
                cols = max(panel_nodes, cols // panel_nodes * panel_nodes)
            blocks = [(np.array([i]), slice(c, min(N, c + cols))) for i in range(r) for c in range(0, N, cols)]
        if len(blocks) == 1:
            out = lp(z, panel_nodes, edges) if panel_nodes else lp(z)
            vals, missed = out if panel_nodes else (out, missed)
        else:
            vals = np.empty_like(z)
            for idx, cs in blocks:
                sub = lp.rows(idx)
                if panel_nodes:
                    p0, p1 = cs.start // panel_nodes, cs.stop // panel_nodes
                    vals[idx, cs], m_ = sub(z[idx, cs], panel_nodes, edges[idx, p0 : p1 + 1])
                    missed[idx] |= m_
                else:
                    vals[idx, cs] = sub(z[idx, cs])
        lost = ~np.all(np.isfinite(vals) | (vals == -np.inf), axis=1)
        if lost.any():
            vals[lost] = -np.inf
        return vals, lost, missed

    @staticmethod
    def _round_off(lp: _LogPost, z: np.ndarray, dens: np.ndarray) -> np.ndarray:
        """Per row, an estimate of the relative error that floating-point round-off in the log density at z (a point
        where the posterior has mass; dens its peak density) can cause: one ulp of each factor's log density, plus each
        factor's slope times one ulp of the terms behind its residual, z's own rounding included (large when the prior
        location is far from z, or a child's value or mechanism terms are large; mu counts with one ulp of its value,
        not of the terms behind it). _solve takes the larger estimate at the posterior's 1% and 99% quantiles: for a
        factor whose log density is unimodal in a monotone residual, the slope and the log density there bound those
        over the central 98% of the mass, while at the mode a slope can vanish. The integral averages these errors over
        its nodes, so the actual error is usually well below this. Below 1e-12 on ordinary rows."""
        with np.errstate(over="ignore", invalid="ignore"):  # only flagged rows can overflow here
            u = z - lp.mu
            tot = np.abs(lp.prior.logpdf(u)) + _log_slope(lp.prior, np.abs(u)) * (np.abs(z) + np.abs(lp.mu))
            for mech, fixed, j, zc, nz in lp.children:
                r = zc - mech.varying(fixed, j, z[:, None])[:, 0]
                P = fixed.copy()
                P[:, j] = z
                size = np.abs(zc) + _magnitude(mech, P, j, dens)  # the terms behind the residual
                tot = tot + np.abs(nz.logpdf(r)) + _log_slope(nz, np.abs(r)) * size
            return np.finfo(float).eps * tot

    def _log_tail(self, lp: _LogPost, half: np.ndarray) -> np.ndarray:
        """Log of the certified bound on the unnormalised posterior mass beyond mu +- half: C P_prior(|eps| > half)."""
        pr = lp.prior
        if pr.family == "laplace":
            return lp.log_cmax - half / pr.scale  # P(|eps| > h) = exp(-h / b)
        return lp.log_cmax + math.log(2.0) + log_ndtr(-half / pr.scale)

    def _half_needed(self, lp: _LogPost, log_z: np.ndarray) -> np.ndarray:
        """Half-width at which the certified tail mass falls to exp(-tail_margin) x exp(log_z)."""
        target = log_z - self.cfg.tail_margin - lp.log_cmax  # log P(|eps| > h) must not exceed this
        pr = lp.prior
        if pr.family == "laplace":
            return -pr.scale * target
        return -pr.scale * ndtri_exp(np.minimum(target - math.log(2.0), 0.0))

    def _fast_path(self, lp: _LogPost, half: np.ndarray, step: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                   m: np.ndarray) -> np.ndarray:
        """Rows whose resolution (step 2) and fine panels (step 4) a bound on every child mechanism's slope over the
        window settles: across a grid cell no child's log density changes by more than cell_nats where cells can
        matter, nor all factors together by more than cell_sum_nats, and across a uniform panel the residual changes
        of the children and the prior (z - mu), in noise scales, have a root-sum-square of at most panel_tv."""
        cfg = self.cfg
        r = lp.mu.shape[0]
        R = np.sqrt(2.0 * (np.maximum(lp.lmax - m, 0.0) + cfg.drop_nats))  # |r| / s on cells that can matter
        var, total = np.zeros(r), np.zeros(r)
        d = 0.5 * step / lp.prior.scale  # the prior's rise on the cell holding mu
        rise = d if lp.prior.family == "laplace" else 0.5 * d * d
        rho_sq = (step / lp.prior.scale) ** 2
        for mech, fixed, j, _, nz in lp.children:
            rho = _slope_bound(mech, fixed, j, lp.mu - half, lp.mu + half) * step / nz.scale
            s = nz.scale  # min(|r(a)|, |r(b)|) <= (R + rho) s on a cell that can matter
            v = _variation(nz, (R + rho) * s, (R + rho) * s, rho * s)
            var, total, rho_sq = np.maximum(var, v), total + v, rho_sq + rho * rho
        return ((np.maximum(var, rise) <= cfg.cell_nats) & (total + rise <= cfg.cell_sum_nats)
                & (np.sqrt(rho_sq) * (hi - lo) / step <= cfg.panel_tv * cfg.panels))

    def _extension(self, lp: _LogPost, half: np.ndarray, need: np.ndarray, mx: np.ndarray):
        """Certify the bands half < |z - mu| <= need with an upper bound of the log density on extension_cells cells
        per side. Returns the certified rows and the log of a bound on the bands' unnormalised mass."""
        n = self.cfg.extension_cells
        r = lp.mu.shape[0]
        good, log_mass = np.zeros(r, dtype=bool), np.zeros(r)
        for k in _pieces(r, self.cfg.point_budget // (2 * (n + 1) * lp.units)):
            sub = lp if k.stop - k.start == r else lp.rows(np.arange(k.start, k.stop))
            band = half[k, None] + (need[k] - half[k])[:, None] * np.linspace(0.0, 1.0, n + 1)[None, :]
            z = np.concatenate([sub.mu[:, None] - band[:, ::-1], sub.mu[:, None] + band], axis=1)  # ascending
            _, res = sub.parts(z)
            za, zb = z[:, :-1], z[:, 1:]
            ra, rb = [x[:, :-1] for x in res], [x[:, 1:] for x in res]
            ub = sub.cell_ub(za, zb, ra, rb, sub.tv(za, zb, ra, rb))
            ub[:, n] = -np.inf  # the scanned window itself
            good[k] = np.all(ub < mx[k, None] - self.cfg.drop_nats, axis=1)
            log_mass[k] = logsumexp(ub + np.log(zb - za), axis=1)
        return good, log_mass

    def _locate(self, lp: _LogPost):
        """Window, resolution and mass interval (module docstring, steps 1-3). Returns lo, hi, m (grid maximum) and
        a dict: log_tail (log of the certified unnormalised mass outside the window), refined (extra panel edges inside
        [lo, hi] as (rows, z)), flagged (caps hit) and dead (rows without a window: NaN lo, hi and m)."""
        cfg = self.cfg
        r = lp.mu.shape[0]
        pr = lp.prior
        L = cfg.laplace_window_sd if pr.family == "laplace" else cfg.window_sd
        half = np.full(r, L * pr.sd)
        G = np.full(r, cfg.coarse_points)
        doublings = np.zeros(r, dtype=int)
        lo, hi, m, log_tail, step_r = (np.full(r, np.nan) for _ in range(5))
        G_acc = np.zeros(r, dtype=int)
        dead = np.zeros(r, dtype=bool)
        pending = np.arange(r)
        for _ in range(64):
            if pending.size == 0:
                break
            next_pending = []
            G_pass = G.copy()  # rows moved to a denser grid wait for the next pass
            for g in np.unique(G_pass[pending]):
                rows = pending[G_pass[pending] == g]
                sub = lp.rows(rows)
                z, vals, lost = self._scan(sub, lp.mu[rows], half[rows], int(g))
                mx = vals.max(axis=1)
                lost |= ~np.isfinite(mx)  # a non-finite log density, or -inf over the whole window
                if lost.any():
                    dead[rows[lost]] = True
                    keep = np.flatnonzero(~lost)
                    rows, z, vals, mx, sub = rows[keep], z[keep], vals[keep], mx[keep], sub.rows(keep)
                    if not rows.size:
                        continue
                step = 2.0 * half[rows] / (g - 1)
                edge = np.maximum(vals[:, 0], vals[:, -1]) > mx - cfg.drop_nats
                peak_ok = ((vals > mx[:, None] - 4.0).sum(axis=1) >= cfg.min_peak_points) | (g >= cfg.max_coarse_points)
                # at the densest grid an unresolved peak is accepted here and bisected below (resolution step)
                cand = ~edge & peak_ok
                need = self._half_needed(sub, mx + np.log(step))  # the largest term understates the mass on the grid
                short = cand & (need > half[rows])
                ok = cand & ~short
                ext_log = np.full(rows.size, -np.inf)
                certified = half[rows].copy()
                if np.any(short):
                    si = np.flatnonzero(short)
                    good, ext_log[si] = self._extension(sub.rows(si), half[rows[si]], need[si], mx[si])
                    ok[si[good]], short[si[good]] = True, False
                    certified[si[good]] = need[si[good]]
                widen = edge | short
                if np.any(widen):
                    half[rows[widen]] *= 2.0
                    doublings[rows[widen]] += 1
                capped = doublings[rows] > cfg.max_doublings
                dead[rows[capped]] = True
                denser = ~edge & ~peak_ok
                if np.any(denser):
                    G[rows[denser]] = np.minimum(G[rows[denser]] * 4, cfg.max_coarse_points)
                mask = vals > mx[:, None] - cfg.drop_nats
                first = mask.argmax(axis=1)
                last = g - 1 - mask[:, ::-1].argmax(axis=1)
                ar = np.arange(rows.size)
                acc = rows[ok]
                lo[acc] = (z[ar, first] - step)[ok]
                hi[acc] = (z[ar, last] + step)[ok]
                m[acc] = mx[ok]
                step_r[acc], G_acc[acc] = step[ok], g
                log_tail[acc] = np.logaddexp(self._log_tail(sub, certified)[ok], ext_log[ok])
                next_pending.append(rows[~ok & ~capped])
            pending = np.concatenate(next_pending) if next_pending else np.array([], dtype=int)
        dead[pending] = True  # not located within the passes
        flagged = np.zeros(r, dtype=bool)
        refined = _NO_POINTS
        acc = np.flatnonzero(~dead)
        if acc.size:
            # for ordinary rows the slope bound settles both the grid's resolution and the fine panels'; the rest are
            # checked cell by cell
            fast = self._fast_path(lp.rows(acc), half[acc], step_r[acc], lo[acc], hi[acc], m[acc])
            detail = acc[~fast]
            if detail.size:
                refined, flagged = self._resolve(lp, detail, half, G_acc, lo, hi, m)
        lo[dead], hi[dead], m[dead] = np.nan, np.nan, np.nan
        return lo, hi, m, {"log_tail": log_tail, "refined": refined, "flagged": flagged, "dead": dead}

    def _resolve(self, lp: _LogPost, rows: np.ndarray, half, G, lo, hi, m):
        """For the given rows, bisect the scan cells where the log density can come within drop_nats of the maximum
        and some child's log density can change by more than cell_nats, or the prior rise by more than that (module
        docstring, step 2; vectorised over cells, rows in sub-batches, a very wide row in blocks of columns). Updates
        lo, hi and m in place: [lo, hi] covers every final cell that can matter, since a cell's interior can rise above
        both its end values. Returns the fine stage's extra panel edges inside [lo, hi] as (rows, z), and the rows that
        hit a cap. The edges come from the final cells that can matter (scan cells and bisected pieces alike): each
        run of adjacent cells starts and ends with an edge, and walking through the cells in order of z, an edge
        starts the cell at which the cumulative residual change (root-sum-square over the children, in noise scales)
        crosses a multiple of panel_tv. Where the uniform panels are wider than panel_tv prior scales, the prior
        (z - mu) counts as one more residual. A cell whose combined change exceeds panel_tv / 2 is first cut into equal
        pieces that share it."""
        cfg = self.cfg
        r = lp.mu.shape[0]
        scales = [nz.scale for *_, nz in lp.children]
        flagged = np.zeros(r, dtype=bool)
        count = np.zeros(r, dtype=int)
        per = max(1, cfg.point_budget // lp.units)  # cells per evaluation
        cell_r, cell_a, cell_b, cell_u, cell_d, new_r, new_z, new_v = [], [], [], [], [], [], [], []

        def cat(x, y):
            return None if x is None else np.concatenate([x, y])

        def take(x, sel):
            return None if x is None else x[sel]

        def state(cr, z):
            """Log density, and every child's residual and (mlp) hidden activations [n, H], at one point per cell."""
            v = lp.prior.logpdf(z - lp.mu[cr])
            res, hid = [np.empty(cr.size) for _ in scales], [None] * len(scales)
            for c, (mech, fixed, j, zc, nz) in enumerate(lp.children):
                if mech.kind == "mlp":
                    hid[c] = np.empty((cr.size, _n_units(mech)))
                for k in _pieces(cr.size, per):
                    i = cr[k]
                    if mech.kind == "mlp":
                        T = _mlp_hidden(mech, fixed[i], j, z[k, None])[:, 0, :]
                        res[c][k] = zc[i] - mech.scale * (T @ np.asarray(mech.params["v"], dtype=float) - mech.shift)
                        hid[c][k] = T
                    else:
                        res[c][k] = zc[i] - mech.varying(fixed[i], j, z[k, None])[:, 0]
                v = v + nz.logpdf(res[c])
            return v, res, hid

        def demand(tv, shape):
            """The children's combined residual change (root-sum-square of the bounds tv, in noise scales), in units
            of panel_tv."""
            q = np.zeros(shape)
            for t, sc in zip(tv, scales):
                q = q + (t / sc) ** 2
            return np.sqrt(q) / cfg.panel_tv

        def bounds(cr, a, b, ra, rb, ha, hb):
            """Per cell: upper bound of the log density, the largest change of a factor's log density, and the
            children's demand (from residuals and activations at the ends)."""
            tv = []
            for (mech, fixed, j, zc, _), x, y, p, q in zip(lp.children, ra, rb, ha, hb):
                if mech.kind == "mlp":  # a sum of monotone units
                    tv.append(np.abs((q - p) * (mech.scale * np.asarray(mech.params["v"], dtype=float))).sum(axis=1))
                    continue
                t = np.empty(cr.size)
                for k in _pieces(cr.size, per):
                    i = cr[k]
                    t[k] = _tv(mech, fixed[i], j, zc[i], a[k, None], b[k, None], x[k, None], y[k, None])[0][:, 0]
                tv.append(t)
            args = (a[:, None], b[:, None], [x[:, None] for x in ra], [x[:, None] for x in rb],
                    [t[:, None] for t in tv])
            ub = lp.cell_ub(*args, mu=lp.mu[cr])[:, 0]
            var = lp.variation(*args, mu=lp.mu[cr])[:, 0]
            return ub, var, demand(tv, cr.shape)

        for g in np.unique(G[rows]):
            g = int(g)
            rg = rows[G[rows] == g]
            u = np.linspace(-1.0, 1.0, g)
            if g * lp.units <= cfg.point_budget:
                blocks = [(rg[k], slice(0, g)) for k in _pieces(rg.size, cfg.point_budget // (g * lp.units))]
            else:  # one row at a time, in blocks of columns that share their end points
                cols = max(2, cfg.point_budget // lp.units)
                blocks = [(rg[i : i + 1], slice(c, min(g, c + cols))) for i in range(rg.size)
                          for c in range(0, g - 1, cols - 1)]
            for rr, cs in blocks:
                sub = lp.rows(rr)
                z = sub.mu[:, None] + half[rr][:, None] * u[None, cs]  # the scan grid, or a block of its columns
                vals = sub.prior.logpdf(z - sub.mu[:, None])
                res, tv, hid = [], [], []
                for mech, fixed, j, zc, nz in sub.children:
                    if mech.kind == "mlp":  # keep the activations for the cells that get bisected
                        T = _mlp_hidden(mech, fixed, j, z)
                        v = np.asarray(mech.params["v"], dtype=float)
                        x = zc[:, None] - mech.scale * (T @ v - mech.shift)
                        t = np.abs(np.diff(T, axis=1) * (mech.scale * v)).sum(axis=-1)
                    else:
                        T = None
                        x, t, _ = _grid_residual_tv(mech, fixed, j, zc, z)
                    vals = vals + nz.logpdf(x)
                    res.append(x), tv.append(t), hid.append(T)
                m[rr] = np.maximum(m[rr], vals.max(axis=1))
                za, zb, ra, rb = z[:, :-1], z[:, 1:], [x[:, :-1] for x in res], [x[:, 1:] for x in res]
                ub = sub.cell_ub(za, zb, ra, rb, tv)
                live = ub >= m[rr][:, None] - cfg.drop_nats
                dem = demand(tv, za.shape)
                split = live & (sub.variation(za, zb, ra, rb, tv) > cfg.cell_nats)
                i, k = np.nonzero(live & ~split)
                cell_r.append(rr[i]), cell_a.append(za[i, k]), cell_b.append(zb[i, k])
                cell_u.append(ub[i, k]), cell_d.append(dem[i, k])
                i, k = np.nonzero(split)
                cr, a, b = rr[i], za[i, k], zb[i, k]
                ca, cb = [x[i, k] for x in ra], [x[i, k] for x in rb]
                ha, hb = [take(T, (i, k)) for T in hid], [take(T, (i, k + 1)) for T in hid]
                del hid
                for depth in range(1, cfg.max_refine_depth + 1):
                    n = np.bincount(cr, minlength=r)
                    over = (n > 0) & (count + n > cfg.max_refine_points)
                    flagged |= over
                    keep = ~over[cr]
                    if not keep.all():
                        cr, a, b = cr[keep], a[keep], b[keep]
                        ca, cb = [x[keep] for x in ca], [x[keep] for x in cb]
                        ha, hb = [take(x, keep) for x in ha], [take(x, keep) for x in hb]
                    if not cr.size:
                        break
                    mid = 0.5 * (a + b)
                    vm, rm, hm = state(cr, mid)
                    lost = ~(np.isfinite(vm) | (vm == -np.inf))
                    if lost.any():
                        flagged[cr[lost]] = True
                        vm[lost] = -np.inf
                    np.maximum.at(m, cr, vm)
                    count += np.bincount(cr, minlength=r)
                    new_r.append(cr), new_z.append(mid), new_v.append(vm)
                    cr, a, b = np.concatenate([cr, cr]), np.concatenate([a, mid]), np.concatenate([mid, b])
                    ca = [np.concatenate([x, y]) for x, y in zip(ca, rm)]
                    cb = [np.concatenate([y, x]) for x, y in zip(cb, rm)]
                    ha, hb = [cat(x, y) for x, y in zip(ha, hm)], [cat(y, x) for x, y in zip(hb, hm)]
                    ub, var, dem = bounds(cr, a, b, ca, cb, ha, hb)
                    alive = ub >= m[cr] - cfg.drop_nats
                    need = alive & (var > cfg.cell_nats) & ~flagged[cr]
                    done = alive & ~need
                    cell_r.append(cr[done]), cell_a.append(a[done]), cell_b.append(b[done])
                    cell_u.append(ub[done]), cell_d.append(dem[done])
                    if depth == cfg.max_refine_depth:
                        flagged[cr[need]] = True
                        break
                    cr, a, b = cr[need], a[need], b[need]
                    ca, cb = [x[need] for x in ca], [x[need] for x in cb]
                    ha, hb = [take(x, need) for x in ha], [take(x, need) for x in hb]
        cr, ca, cb, cu, cd = (np.concatenate(p) for p in (cell_r, cell_a, cell_b, cell_u, cell_d))
        if not cr.size:  # every row was flagged
            return _NO_POINTS, flagged
        # the mass interval covers every final cell that can matter under the final maximum: the log density inside a
        # cell can exceed both end values by the sum of the factors' changes, which the cell rule does not bound
        live = cu >= m[cr] - cfg.drop_nats
        np.minimum.at(lo, cr[live], ca[live])
        np.maximum.at(hi, cr[live], cb[live])
        if new_r:
            nr, nz, nv = (np.concatenate(p) for p in (new_r, new_z, new_v))
            live = nv > m[nr] - cfg.drop_nats  # widen the mass interval to cover them, padded by one scan step
            step = 2.0 * half / (G - 1)
            np.minimum.at(lo, nr[live], nz[live] - step[nr[live]])
            np.maximum.at(hi, nr[live], nz[live] + step[nr[live]])
        # where the uniform panels are wide next to the prior's scale, the prior is one more residual of the walk
        sp = lp.prior.scale
        dp = np.where(((hi - lo) / cfg.panels > cfg.panel_tv * sp)[cr], (cb - ca) / (sp * cfg.panel_tv), 0.0)
        cd = np.sqrt(cd * cd + dp * dp)
        k = np.maximum(1, np.ceil(2.0 * cd)).astype(int)  # cells above half a unit are cut into equal pieces
        if np.any(k > 1):
            j = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k)
            cr, ca0, cb0, cd, k = (np.repeat(x, k) for x in (cr, ca, cb, cd, k))
            ca = np.where(j == 0, ca0, ca0 + (cb0 - ca0) * (j / k))
            cb = np.where(j == k - 1, cb0, ca0 + (cb0 - ca0) * ((j + 1) / k))
            cd = cd / k
        # panel edges: walk each row's final cells that can matter in order of z
        order = np.lexsort((ca, cr))
        cr, ca, cb, cd = cr[order], ca[order], cb[order], cd[order]
        cum = np.cumsum(cd)
        first = np.ones(cr.size, dtype=bool)
        first[1:] = cr[1:] != cr[:-1]
        start = np.flatnonzero(first)
        band = np.floor(cum - np.repeat(cum[start] - cd[start], np.diff(np.append(start, cr.size))))
        prev = np.concatenate([[0.0], band[:-1]])
        prev[first] = 0.0
        run = first.copy()  # a cell not adjacent to the one before it starts a run of cells
        run[1:] |= ca[1:] != cb[:-1]
        last = np.append(run[1:], True)
        er = np.concatenate([cr[(band > prev) | run], cr[last]])
        ez = np.concatenate([ca[(band > prev) | run], cb[last]])
        inside = (ez > lo[er]) & (ez < hi[er])
        return (er[inside], ez[inside]), flagged

    def _fine(self, lp, lo, hi, m, breaks, extra, moments, pieces):
        """``panels`` uniform panels over [lo, hi]; every breakpoint and extra edge (NaN: unused) is inserted as a panel
        edge, and every panel is then split into ``pieces`` equal parts."""
        r = lo.shape[0]
        P = self.cfg.panels
        n_user = 0 if breaks is None else breaks.shape[1]
        parts = [lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, P + 1)[None, :]]
        if breaks is not None:
            parts.append(np.clip(breaks, lo[:, None], hi[:, None]))
        if extra is not None:  # unused slots become empty segments
            parts.append(np.clip(np.where(np.isnan(extra), lo[:, None], extra), lo[:, None], hi[:, None]))
        allb = np.concatenate(parts, axis=1)
        order = np.argsort(allb, axis=1, kind="stable")
        edges = np.take_along_axis(allb, order, axis=1)
        user_pos = np.argsort(order, axis=1)[:, P + 1 : P + 1 + n_user] * pieces  # edge index of each user break
        if pieces > 1:
            a, b = edges[:, :-1], edges[:, 1:]
            split = a[..., None] + (b - a)[..., None] * (np.arange(pieces) / pieces)
            edges = np.concatenate([split.reshape(r, -1), edges[:, -1:]], axis=1)
        a, b = edges[:, :-1], edges[:, 1:]  # panels [r, E-1]
        h = b - a
        z = (0.5 * (a + b))[..., None] + (0.5 * h)[..., None] * NODES  # [r, E-1, 15]
        vals, lost, missed = self._eval(lp, z.reshape(r, -1), panel_nodes=NODES.size, edges=edges)
        vals = vals.reshape(z.shape)
        off = np.maximum(m, vals.max(axis=(1, 2)))  # a node above the grid maximum must not overflow exp
        w = np.exp(vals - off[:, None, None]) * (0.5 * h)[..., None]
        zf = z.reshape(r, -1)  # ascending in each row
        cmass = np.cumsum((w * W_KRONROD).reshape(r, -1), axis=1)
        at = np.stack([(cmass < q * cmass[:, -1:]).sum(axis=1) for q in (0.01, 0.99)], axis=1)
        zq = np.take_along_axis(zf, np.minimum(at, zf.shape[1] - 1), axis=1)  # the nodes at the 1% and 99% quantiles
        results = {}
        with np.errstate(divide="ignore", invalid="ignore"):  # rows without mass are flagged below
            for name, wts in (("K", W_KRONROD), ("G", W_GAUSS)):
                pan = (w * wts).sum(axis=2)  # [r, E-1]
                total = pan.sum(axis=1)
                out = {"total": total}
                if breaks is not None:
                    cum = np.concatenate([np.zeros((r, 1)), np.cumsum(pan, axis=1)], axis=1)  # mass below each edge
                    out["cdf"] = np.take_along_axis(cum, user_pos, axis=1) / total[:, None]
                if moments:
                    z0 = 0.5 * (lo + hi)
                    dz = z - z0[:, None, None]
                    m1 = (w * dz * wts).sum(axis=(1, 2)) / total
                    m2 = (w * dz * dz * wts).sum(axis=(1, 2)) / total
                    out["mean"] = z0 + m1
                    out["var"] = m2 - m1 * m1
                results[name] = out
            K, G = results["K"], results["G"]
            err = np.zeros(r)
            res = {"log_norm": np.log(K["total"]) + off}
            if breaks is not None:
                res["cdf"] = K["cdf"]
                err = np.maximum(err, np.abs(K["cdf"] - G["cdf"]).max(axis=1, initial=0.0))
            if moments:
                res["mean"], res["var"] = K["mean"], K["var"]
                err = np.maximum(err, np.abs(K["mean"] - G["mean"]))
                err = np.maximum(err, np.abs(K["var"] - G["var"]))
            if breaks is None and not moments:
                err = np.abs(K["total"] - G["total"]) / K["total"]
        res["err"] = err
        res["missed"] = missed
        res["zq"] = zq
        with np.errstate(divide="ignore", invalid="ignore"):
            res["dens"] = np.exp(vals.max(axis=(1, 2)) - off) / K["total"]  # peak density of the normalised posterior
        res["lost"] = lost | ~np.isfinite(res["log_norm"])
        return res


def checked_class_probs(inst: Instance, X: np.ndarray, config: QuadConfig | None = None) -> tuple[np.ndarray, float]:
    """P(y = k | x) for a path that produces T or a Bayes risk: raises OracleError if any row's error estimate
    exceeds the budget (naming the rows), and returns the largest estimate for the run's records."""
    P, err = Oracle(inst, config).class_probs(X, strict=True)
    return P, float(err.max(initial=0.0))
