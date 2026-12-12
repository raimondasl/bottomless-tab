"""Independent reference implementation of the exact posterior of the target's latent value.

Written from the SCM definition only (``bottomless/scm.py``, ``components.py``), without reading the
production oracle, so that the two can be cross-checked. Nothing here is used by production code.

Model (PLAN §5.1). Every node j has latent z_j = f_j(z_pa(j)) + eps_j, with independent additive noise of a
known density. Every non-target node is observed through a strictly monotone warp x_j = g_j(z_j), so its
latent value is recovered exactly by inverting g_j. The target y is the only unobserved quantity. For a
row x, Bayes' rule over z = z_y gives

    p(z | x)  ∝  p_eps_y(z - f_y(z_pa(y)))  ·  Π_{c in ch(y)} p_eps_c(z_c - f_c(z_pa(c) with z_y = z)).

Every other factor of the joint density (other nodes' noise densities, all warp Jacobians) does not depend
on z and cancels. Classification: label k iff t_{k-1} < z <= t_k, so P(k | x) is the posterior mass of
(t_{k-1}, t_k]. Regression: the Bayes predictor is E[z | x], with irreducible risk Var(z | x).

Two independent methods per row:

(a) ``quadrature``: scipy.integrate.quad (QUADPACK QAGP) on a finite per-row window, epsabs = epsrel = 1e-13,
    with explicit break points at class thresholds, at every posterior mode (located on a dense grid and
    polished with a bounded scalar optimiser), at mode ± a few local scales, and at the kinks of Laplace
    factors. The window is justified by a tail bound: the likelihood product is at most
    C = Π_c max p_eps_c, so the posterior mass outside [m - w, m + w] is at most
    C · P_prior(|z - m| > w) / Z, and w is chosen to make that < ``tail_tol``. Inside the window, a coarse
    grid carries a rigorous upper bound of the log density on every cell (prior at the nearest point, each
    child's density at the distance from x_c to the cell's range of f_c, widened by the h^2/8 max|f''|
    interpolation error); only cells whose bound comes within ``drop_nats`` + 5 of the max get a fine grid
    that resolves the narrowest likelihood factor (spacing <= width / 6). That grid locates modes and kinks
    and drops the region more than ``drop_nats`` below the max. QUADPACK's own error estimate and status
    are returned per row, so the reference reports its own accuracy.

(b) ``importance``: draws z from the target's own prior (its noise around f_y(pa_y)), weights each draw by
    the children's likelihoods, and returns self-normalised estimates with delta-method standard errors and
    the effective sample size (ESS). Draws whose weight provably cannot exceed exp(-50) times the largest
    weight are skipped (an exact bound from Π_c max p_eps_c), which changes the estimate by < 1e-17.
    When the prior proposal is unreliable (ESS below ``fallback_ess``, or more than ``fallback_edge`` of the
    weight on the outermost 0.1% of draws: posteriors far in the prior's tail, or much narrower than the
    prior), the row is redone with a defensive mixture proposal: 10% the prior, 90%
    Student-t(4) components at the posterior modes found on the grid. Importance sampling is consistent
    for any such proposal, so this is still an independent check of the integration.

Mechanisms are evaluated two ways: vectorised through ``Mechanism.__call__`` (the sampler's own code path,
used on grids and for importance sampling) and through scalar closures built here from the card
parameters (used inside quad, which calls the integrand one point at a time). Every row checks that the two
agree on its grid. Noise log-densities come from scipy.stats on that grid and are written out by hand
elsewhere; warp inverses are written out here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy import integrate, optimize, stats
from scipy.special import logsumexp

LOG_2PI = math.log(2.0 * math.pi)


# ------------------------------------------------------------------------------------------ noise


@dataclass(frozen=True)
class RefNoise:
    """Noise with standard deviation ``sd``; ``scale`` is the family's own scale parameter."""

    family: str
    sd: float
    nu: float | None

    @classmethod
    def of(cls, noise) -> "RefNoise":
        return cls(noise.family, float(noise.sd), None if noise.nu is None else float(noise.nu))

    @property
    def scale(self) -> float:
        # Var(N(0, s)) = s^2;  Var(Laplace(0, b)) = 2 b^2;  Var(s * t_nu) = s^2 nu / (nu - 2).
        if self.family == "gaussian":
            return self.sd
        if self.family == "laplace":
            return self.sd / math.sqrt(2.0)
        if self.family == "student_t":
            return self.sd * math.sqrt((self.nu - 2.0) / self.nu)
        raise ValueError(self.family)

    def _scipy(self):
        """(unfrozen scipy distribution, shape args). Freezing costs ~1 ms per call, so it is avoided."""
        if self.family == "gaussian":
            return stats.norm, ()
        if self.family == "laplace":
            return stats.laplace, ()
        return stats.t, (self.nu,)

    def logpdf_vec(self, u: np.ndarray) -> np.ndarray:
        """scipy.stats log-density (independent of the hand-written formulas below). scipy's Laplace logpdf is the log
        of its pdf and underflows to -inf beyond |u| / b ~ 745; there the hand-written value stands in."""
        d, args = self._scipy()
        out = d.logpdf(u, *args, loc=0.0, scale=self.scale)
        if self.family == "laplace":
            out = np.where(np.isfinite(out), out, self.logpdf_fast(u))
        return out

    def logpdf_fast(self, u: np.ndarray) -> np.ndarray:
        """Hand-written vectorised log-density (the formulas of ``scalar_logpdf``)."""
        s = self.scale
        if self.family == "gaussian":
            return (-math.log(s) - 0.5 * LOG_2PI) - 0.5 * (u / s) ** 2
        if self.family == "laplace":
            return -math.log(2.0 * s) - np.abs(u) / s
        nu = self.nu
        k = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi) - math.log(s)
        return k - 0.5 * (nu + 1.0) * np.log1p(u * u / (nu * s * s))

    def scalar_logpdf(self):
        """A fast scalar log-density for quad's integrand (cross-checked against scipy on every row)."""
        s = self.scale
        if self.family == "gaussian":
            k = -math.log(s) - 0.5 * LOG_2PI
            inv = 1.0 / s
            return lambda u: k - 0.5 * (u * inv) ** 2
        if self.family == "laplace":
            k = -math.log(2.0 * s)
            inv = 1.0 / s
            return lambda u: k - abs(u) * inv
        nu = self.nu
        k = math.lgamma((nu + 1.0) / 2.0) - math.lgamma(nu / 2.0) - 0.5 * math.log(nu * math.pi) - math.log(s)
        e = -0.5 * (nu + 1.0)
        c = 1.0 / (nu * s * s)
        return lambda u: k + e * math.log1p(u * u * c)

    def log_max_density(self) -> float:
        return float(self.logpdf_vec(np.array([0.0]))[0])

    def standard_draws(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws with unit scale parameter (multiply by ``scale``)."""
        if self.family == "gaussian":
            return rng.standard_normal(n)
        if self.family == "laplace":
            return rng.laplace(0.0, 1.0, n)
        return rng.standard_t(self.nu, n)

    def two_sided_tail(self, w: float) -> float:
        """P(|eps| > w)."""
        d, args = self._scipy()
        return float(2.0 * d.sf(w, *args, loc=0.0, scale=self.scale))

    def log_two_sided_tail(self, w: float) -> float:
        """log P(|eps| > w), finite far beyond where P underflows (gaussian or laplace)."""
        if self.family == "laplace":  # P(|eps| > w) = exp(-w / b)
            return -w / self.scale
        if self.family == "gaussian":
            return math.log(2.0) + float(stats.norm.logsf(w / self.scale))
        raise ValueError("the target's prior must be gaussian or laplace")

    def halfwidth_for_tail(self, log_mass: float) -> float:
        """A w with P(|eps| > w) <= exp(log_mass) (gaussian or laplace)."""
        log_mass = min(log_mass, 0.0)
        if self.family == "laplace":  # P(|eps| > w) = exp(-w / b)
            return -self.scale * log_mass
        if self.family == "gaussian":
            if log_mass > -700:
                return float(self.scale * -stats.norm.ppf(math.exp(log_mass) / 2.0))
            return float(self.scale * math.sqrt(-2.0 * log_mass))  # 2 Phi(-x) <= exp(-x^2 / 2)
        raise ValueError("the target's prior must be gaussian or laplace")


# --------------------------------------------------------------------------------------- warps


def warp_inverse(warp, x: np.ndarray) -> np.ndarray:
    """x = g(z) inverted, written from the warp definitions (identity, affine, exp, sinh)."""
    x = np.asarray(x, dtype=float)
    if warp.kind == "identity":
        return x.copy()
    if warp.kind == "affine":  # x = a z + b
        return (x - warp.b) / warp.a
    if warp.kind == "exp":  # x = exp(a z)
        return np.log(x) / warp.a
    if warp.kind == "sinh":  # x = sinh(a z) / a
        return np.arcsinh(warp.a * x) / warp.a
    raise ValueError(warp.kind)


# ---------------------------------------------------------------------------------- mechanisms


def _expit(u: float) -> float:
    if u >= 0:
        return 1.0 / (1.0 + math.exp(-u))
    e = math.exp(u)
    return e / (1.0 + e)


def scalar_mean_function(mech, fixed: np.ndarray, j: int):
    """f(z) = mechanism with input j set to z and the other inputs at ``fixed``, as a scalar closure.

    Coefficients are collected by hand from the card parameters; this shares no code with
    ``Mechanism.raw_varying``.
    """
    P = mech.params
    S, shift = float(mech.scale), float(mech.shift)
    others = [i for i in range(mech.n_inputs) if i != j]
    if mech.kind in ("linear", "tanh", "threshold", "product"):
        w = [float(v) for v in np.atleast_1d(np.asarray(P["w"], dtype=float))]
        a0 = float(np.asarray(P["b"], dtype=float)) + sum(w[i] * float(fixed[i]) for i in others)
        a1 = w[j]
        a2 = 0.0
        if mech.kind == "product":
            for i, k, q in P.get("pairs", []):
                i, k, q = int(i), int(k), float(q)
                if i == j and k == j:
                    a2 += q
                elif i == j:
                    a1 += q * float(fixed[k])
                elif k == j:
                    a1 += q * float(fixed[i])
                else:
                    a0 += q * float(fixed[i]) * float(fixed[k])
        if mech.kind in ("linear", "product"):
            return lambda z: S * ((a0 + z * (a1 + a2 * z)) - shift)
        if mech.kind == "tanh":
            return lambda z: S * (math.tanh(a0 + a1 * z) - shift)
        return lambda z: S * (_expit(a0 + a1 * z) - shift)
    if mech.kind == "mlp":
        W = np.asarray(P["W"], dtype=float)
        c = np.asarray(P["c"], dtype=float)
        v = np.asarray(P["v"], dtype=float)
        base = c + sum(float(fixed[i]) * W[i] for i in others) if others else c.copy()
        terms = [(float(base[h]), float(W[j, h]), float(v[h])) for h in range(W.shape[1])]
        tanh = math.tanh

        def f(z: float) -> float:
            acc = 0.0
            for a, b, vv in terms:
                acc += vv * tanh(a + b * z)
            return S * (acc - shift)

        return f
    raise ValueError(mech.kind)


def vector_mean_function(mech, fixed: np.ndarray, j: int, z: np.ndarray) -> np.ndarray:
    """Mechanism evaluated through ``Mechanism.__call__`` (the sampler's path) at every z."""
    Pm = np.empty((z.size, mech.n_inputs))
    Pm[:] = fixed
    Pm[:, j] = z
    return mech(Pm)


# ------------------------------------------------------------------------------------ row model


@dataclass
class ChildTerm:
    node: int
    mech: object
    noise: RefNoise
    fixed: np.ndarray  # latent values of the child's parents (the target's slot is a placeholder)
    j: int  # position of the target among the child's parents
    x_obs: float  # the child's latent value (warp inverted)

    def mean_vec(self, z: np.ndarray) -> np.ndarray:
        return vector_mean_function(self.mech, self.fixed, self.j, z)

    def loglik_vec(self, z: np.ndarray) -> np.ndarray:
        return self.noise.logpdf_vec(self.x_obs - self.mean_vec(z))

    def loglik_fast(self, z: np.ndarray) -> np.ndarray:
        return self.noise.logpdf_fast(self.x_obs - self.mean_vec(z))


@dataclass
class RowPosterior:
    """Everything quad needs for one row."""

    m: float  # prior mean f_y(pa_y)
    ell: object  # scalar unnormalised log posterior
    ell_ref: float  # reference level (the log density at the highest mode)
    lo: float  # integration window
    hi: float
    modes: list[float]
    mode_scales: list[float]
    breaks: list[float]  # modes, mode +- k * scale, Laplace kinks (all inside (lo, hi))
    grid: np.ndarray
    ell_grid: np.ndarray
    tail_bound: float = 0.0  # bound on the relative posterior mass outside the prior window
    flags: list[str] = field(default_factory=list)  # QUADPACK messages (ier != 0)
    diag: dict = field(default_factory=dict)

    def density(self, z: float) -> float:
        return math.exp(self.ell(z) - self.ell_ref)

    def grid_moments(self) -> tuple[float, float]:
        wts = np.exp(self.ell_grid - self.ell_grid.max())
        mu = float(np.sum(wts * self.grid) / wts.sum())
        return mu, math.sqrt(max(float(np.sum(wts * (self.grid - mu) ** 2) / wts.sum()), 0.0))

    def quad(self, fn, a: float, b: float, eps: float) -> tuple[float, float]:
        if not b > a:
            return 0.0, 0.0
        tol = 1e-9 * (self.hi - self.lo)
        pts: list[float] = []  # break points strictly inside (a, b), no two closer than tol
        for p in sorted(self.breaks):
            if p - a > tol and b - p > tol and (not pts or p - pts[-1] > tol):
                pts.append(p)
        res = integrate.quad(fn, a, b, points=pts or None, epsabs=eps, epsrel=eps, limit=2000, full_output=1)
        if len(res) > 3:
            self.flags.append(str(res[3]).strip().split("\n")[0][:80])
        return float(res[0]), float(res[1])

    def piece_masses(self, cuts, eps: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Unnormalised integrals of exp(ell - ell_ref) over (-inf, c_(1)], (c_(1), c_(2)], ..., (c_(n), inf)
        for the sorted cuts; the window [lo, hi] stands in for the real line. Returns (values, abserr,
        sort order of the cuts)."""
        cuts = np.asarray(cuts, dtype=float)
        order = np.argsort(cuts, kind="stable")
        edges = np.concatenate([[self.lo], np.clip(cuts[order], self.lo, self.hi), [self.hi]])
        vals = np.zeros(len(edges) - 1)
        errs = np.zeros(len(edges) - 1)
        for i in range(len(edges) - 1):
            vals[i], errs[i] = self.quad(self.density, edges[i], edges[i + 1], eps)
        return vals, errs, order


class ReferenceOracle:
    """Independent quadrature and importance-sampling references for one instance."""

    def __init__(self, inst, *, tail_tol: float = 1e-20, drop_nats: float = 80.0, eps: float = 1e-13,
                 coarse_points: int = 2001, max_fine_points: int = 400_000):
        self.inst = inst
        self.t = inst.target
        tnode = inst.nodes[self.t]
        self.prior_mech = tnode.mechanism
        self.prior_parents = list(tnode.parents)
        self.prior = RefNoise.of(tnode.noise)
        if self.prior.family not in ("gaussian", "laplace"):
            raise ValueError("reference assumes a gaussian or laplace target")
        self.child_nodes = [c for c, node in enumerate(inst.nodes) if self.t in node.parents]
        self.thresholds = np.asarray(inst.thresholds, dtype=float)
        self.tail_tol = tail_tol
        self.drop_nats = drop_nats
        self.eps = eps
        self.coarse_points = coarse_points
        self.max_fine_points = max_fine_points
        self.child_log_max = [RefNoise.of(inst.nodes[c].noise).log_max_density() for c in self.child_nodes]
        self.log_cmax = float(sum(self.child_log_max))

    # ------------------------------------------------------------------------------ latents
    def latents(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        Z = np.full((X.shape[0], self.inst.d), np.nan)
        for col, j in enumerate(self.inst.feature_nodes):
            Z[:, j] = warp_inverse(self.inst.nodes[j].warp, X[:, col])
        return Z

    def prior_means(self, Z: np.ndarray) -> np.ndarray:
        return self.prior_mech(Z[:, self.prior_parents])

    def _children(self, zrow: np.ndarray) -> list[ChildTerm]:
        out = []
        for c in self.child_nodes:
            node = self.inst.nodes[c]
            fixed = zrow[node.parents].copy()
            j = node.parents.index(self.t)
            fixed[j] = 0.0
            out.append(ChildTerm(c, node.mechanism, RefNoise.of(node.noise), fixed, j, float(zrow[c])))
        return out

    def _ell_vec(self, m: float, children: list[ChildTerm], z: np.ndarray, fast: bool) -> np.ndarray:
        if fast:
            out = self.prior.logpdf_fast(z - m)
            for ch in children:
                out = out + ch.loglik_fast(z)
            return out
        out = self.prior.logpdf_vec(z - m)
        for ch in children:
            out = out + ch.loglik_vec(z)
        return out

    # ------------------------------------------------------------------------------- per row
    def row(self, zrow: np.ndarray) -> RowPosterior:
        m = float(self.prior_mech(zrow[self.prior_parents][None, :])[0])
        children = self._children(zrow)

        prior_lp = self.prior.scalar_logpdf()
        terms = [(scalar_mean_function(ch.mech, ch.fixed, ch.j), ch.noise.scalar_logpdf(), ch.x_obs)
                 for ch in children]

        def ell(z: float) -> float:
            total = prior_lp(z - m)
            for f, lp, x in terms:
                total += lp(x - f(z))
            return total

        # 1) prior window from the tail bound: mass outside [m-w, m+w] <= exp(log_cmax) * tail(w) / Z.
        #    Z is estimated by a rectangle rule; an underestimate only widens the window.
        s = self.prior.scale
        w = 12.0 * s if self.prior.family == "gaussian" else 40.0 * s
        for _ in range(8):
            g = np.linspace(m - w, m + w, self.coarse_points)
            lg = self._ell_vec(m, children, g, fast=True)
            log_z_est = float(logsumexp(lg) + math.log(g[1] - g[0]))
            w_need = self.prior.halfwidth_for_tail(math.log(self.tail_tol) + log_z_est - self.log_cmax)
            if w_need <= w:
                break
            w = 1.1 * w_need
        else:
            raise RuntimeError("prior window did not converge")

        # 2) where the posterior can reach the window at all: outside {log prior + log_cmax >= max - drop - 10},
        #    even the likelihood upper bound keeps the log density more than drop_nats + 10 below the max
        lp_budget = float(np.max(lg)) - (self.drop_nats + 10.0) - self.log_cmax
        if self.prior.family == "gaussian":
            a = s * math.sqrt(max(0.0, 2.0 * (-math.log(s) - 0.5 * LOG_2PI - lp_budget)))
        else:
            a = s * max(0.0, -math.log(2.0 * s) - lp_budget)
        a = min(a, w)
        lo_a, hi_a = m - a, m + a

        # 3) a coarse grid with a rigorous upper bound of the log density on each cell [g_i, g_i+1]:
        #    the prior at the cell point nearest m, plus for each child its log density at the distance from
        #    x_c to the range of f_c on the cell. That range lies within the endpoint values widened by
        #    h^2 / 8 * max|f''| (interpolation error; max|f''| from second differences, doubled for safety).
        #    Only cells whose bound comes within drop_nats + 5 of the max can matter; the fine grid covers them.
        #    When that grid would be too large (a very narrow posterior inside a wide region), the coarse grid is
        #    rebuilt over the region and the cells are selected again (the bound holds at any resolution).
        for _ in range(8):
            g = np.linspace(lo_a, hi_a, self.coarse_points)
            hc = float(g[1] - g[0])
            zc = np.clip(m, g[:-1], g[1:])
            ub = self.prior.logpdf_fast(zc - m)
            lg_c = self.prior.logpdf_fast(g - m)
            fvals = []
            for ch in children:
                f = ch.mean_vec(g)
                fvals.append(f)
                lg_c = lg_c + ch.noise.logpdf_fast(ch.x_obs - f)
                m2 = 2.0 * float(np.max(np.abs(np.diff(f, 2)))) / hc ** 2 if f.size > 2 else 0.0
                eps = hc ** 2 / 8.0 * m2
                lo_f = np.minimum(f[:-1], f[1:]) - eps
                hi_f = np.maximum(f[:-1], f[1:]) + eps
                dist = np.maximum(0.0, np.maximum(lo_f - ch.x_obs, ch.x_obs - hi_f))
                ub = ub + ch.noise.logpdf_fast(dist)
            cells = np.nonzero(ub >= float(np.max(lg_c)) - self.drop_nats - 5.0)[0]
            if cells.size == 0:  # cannot happen (the cell holding the max qualifies); keep the whole range
                cells = np.arange(g.size - 1)
            c0, c1 = int(cells[0]), int(cells[-1]) + 1  # region [g[c0], g[c1]]
            # grid spacing that resolves the narrowest likelihood factor in that region (width = scale / slope)
            widths = []
            for ch, f in zip(children, fvals):
                smax = float(np.max(np.abs(np.gradient(f, g)[c0:c1 + 1])))
                if smax > 0:
                    widths.append(ch.noise.scale / smax)
            h = min(hc, min(widths) / 6.0 if widths else np.inf)
            lo_r, hi_r = float(g[c0]), float(g[c1])
            n_fine = int(math.ceil((hi_r - lo_r) / h)) + 1
            if n_fine <= self.max_fine_points or (c0 == 0 and c1 == g.size - 1):
                break
            lo_a, hi_a = lo_r, hi_r
        if n_fine > self.max_fine_points:
            raise RuntimeError(f"fine grid would need {n_fine} points")
        grid = np.linspace(lo_r, hi_r, max(n_fine, 201))
        h = float(grid[1] - grid[0])
        lgrid = self._ell_vec(m, children, grid, fast=False)  # scipy.stats densities

        # the scalar closure (hand-written densities, coefficient-based mechanisms) must agree with the
        # vectorised path (scipy.stats densities, Mechanism.__call__) where the density is within 600 nats of
        # the max, to 1e-11 relative plus the round-off of each factor's argument: a residual x - f(z) with
        # |x|, |f| >> |x - f| carries an absolute error of a few ulp(|x| + |f|), which moves the log density
        # by up to its slope times that (a sharp child with large co-parents, review N6).
        idx = np.union1d(np.unique(np.linspace(0, grid.size - 1, 65).astype(int)), [int(np.argmax(lgrid))])
        zi = grid[idx]
        sc = np.array([ell(float(z)) for z in zi])
        live = lgrid[idx] > np.max(lgrid) - 600.0
        ulp = 64.0 * np.finfo(float).eps
        slack = ulp * (np.abs(zi) + abs(m)) * np.abs(zi - m) / self.prior.scale ** 2
        if self.prior.family == "laplace":
            slack = ulp * (np.abs(zi) + abs(m)) / self.prior.scale
        for ch in children:
            f = ch.mean_vec(zi)
            r, s_ = np.abs(ch.x_obs - f), ch.noise.scale
            if ch.noise.family == "gaussian":
                slope = r / s_ ** 2
            elif ch.noise.family == "laplace":
                slope = 1.0 / s_
            else:  # the largest slope of a Student-t log density
                slope = (ch.noise.nu + 1.0) / (2.0 * s_ * math.sqrt(ch.noise.nu))
            slack = slack + slope * ulp * (abs(ch.x_obs) + np.abs(f))
        dev = np.abs(sc - lgrid[idx]) / (1e-11 * (1.0 + np.abs(lgrid[idx])) + slack)
        if not (np.all(dev[live] < 1.0) and np.all(sc[~live] < np.max(lgrid) - 500.0)):
            raise AssertionError(f"scalar and vector log densities disagree by {dev[live].max(initial=0.0):.3g} "
                                 f"times the tolerance")

        # 4) integration window: log density within drop_nats of the max, plus one grid step
        gmax = float(np.max(lgrid))
        keep = np.nonzero(lgrid > gmax - self.drop_nats)[0]
        i0, i1 = max(int(keep[0]) - 1, 0), min(int(keep[-1]) + 1, grid.size - 1)
        lo, hi = float(grid[i0]), float(grid[i1])

        # 5) modes: grid local maxima within 40 nats of the max, polished by a bounded optimiser
        inner = lgrid[1:-1]
        cand = np.nonzero((inner >= lgrid[:-2]) & (inner >= lgrid[2:]) & (inner > gmax - 40.0))[0] + 1
        if int(np.argmax(lgrid)) in (0, grid.size - 1):
            cand = np.union1d(cand, [int(np.argmax(lgrid))])
        if cand.size > 50:
            cand = cand[np.argsort(lgrid[cand])[-50:]]
        modes, mode_vals, mode_scales = [], [], []
        for i in cand:
            a_i, b_i = float(grid[max(i - 1, 0)]), float(grid[min(i + 1, grid.size - 1)])
            res = optimize.minimize_scalar(lambda z: -ell(z), bounds=(a_i, b_i), method="bounded",
                                           options={"xatol": 1e-12 * max(1.0, abs(a_i)) + 1e-14})
            zm = float(res.x) if -res.fun >= lgrid[i] else float(grid[i])
            modes.append(zm)
            mode_vals.append(ell(zm))
            # local scale: half the distance between the points 2 nats below the mode (sigma for a Gaussian)
            below = lgrid < lgrid[i] - 2.0
            left = np.nonzero(below[:i])[0]
            right = np.nonzero(below[i:])[0]
            zl = grid[left[-1]] if left.size else grid[0]
            zr = grid[i + right[0]] if right.size else grid[-1]
            mode_scales.append(max(0.25 * float(zr - zl), h))
        ell_ref = max(max(mode_vals), gmax)

        # 6) break points: modes, mode +- k * local scale, and the kinks of Laplace factors
        breaks = []
        for zm, sc_m in zip(modes, mode_scales):
            breaks.append(zm)
            for kk in (1.0, 3.0, 6.0):
                breaks.extend([zm - kk * sc_m, zm + kk * sc_m])
        kinks = []
        if self.prior.family == "laplace":
            kinks.append(m)
        for ch in children:
            if ch.noise.family != "laplace":
                continue
            r = ch.x_obs - ch.mean_vec(grid)
            fs = scalar_mean_function(ch.mech, ch.fixed, ch.j)
            for i in np.nonzero(np.sign(r[:-1]) * np.sign(r[1:]) <= 0)[0]:
                a_i, b_i = float(grid[i]), float(grid[i + 1])
                if r[i] == 0:
                    kinks.append(a_i)
                elif r[i + 1] != 0:
                    kinks.append(optimize.brentq(lambda z: ch.x_obs - fs(z), a_i, b_i, xtol=1e-15, rtol=1e-15))
        breaks.extend(kinks)
        breaks = sorted(p for p in breaks if lo < p < hi)

        # in log space: C / Z alone overflows when the prior and the likelihood conflict strongly (review N6)
        tail_bound = math.exp(min(self.log_cmax - log_z_est + self.prior.log_two_sided_tail(w), 0.0))
        row = RowPosterior(m=m, ell=ell, ell_ref=ell_ref, lo=lo, hi=hi, modes=modes, mode_scales=mode_scales,
                           breaks=breaks, grid=grid, ell_grid=lgrid, tail_bound=tail_bound)
        row.diag = {"h": h, "n_grid": grid.size, "window_halfwidth": w, "n_modes": len(modes),
                    "n_kinks": len(kinks)}
        return row

    # ----------------------------------------------------------------------- quadrature API
    def quadrature(self, X: np.ndarray, cdf_points: np.ndarray | None = None, moments: bool = False) -> dict:
        """Per-row reference: class probabilities (classification), CDF at ``cdf_points`` ([B] or [n, B]),
        posterior mean and variance (``moments``), log normaliser log ∫ p_eps_y Π_c p_eps_c dz, and the
        reference's own error diagnostics (``rel_err`` from QUADPACK's abserr, ``tail_bound``, ``flags``)."""
        Z = self.latents(X)
        n = Z.shape[0]
        K = len(self.thresholds) + 1
        nt = len(self.thresholds)
        out = {"log_norm": np.empty(n), "rel_err": np.empty(n), "tail_bound": np.empty(n),
               "n_modes": np.empty(n, dtype=int), "flags": []}
        if self.inst.task == "classification":
            out["P"] = np.empty((n, K))
        Q = None
        if cdf_points is not None:
            cdf_points = np.asarray(cdf_points, dtype=float)
            Q = np.broadcast_to(cdf_points, (n, cdf_points.shape[-1])) if cdf_points.ndim == 1 else cdf_points
            out["cdf"] = np.empty(Q.shape)
        if moments:
            out["mean"] = np.empty(n)
            out["var"] = np.empty(n)
        for r in range(n):
            row = self.row(Z[r])
            cuts = list(self.thresholds) + ([] if Q is None else list(Q[r]))
            vals, errs, order = row.piece_masses(cuts, self.eps)
            total = float(vals.sum())
            rel = float(errs.sum()) / total
            out["log_norm"][r] = math.log(total) + row.ell_ref
            out["tail_bound"][r] = row.tail_bound
            out["n_modes"][r] = len(row.modes)
            cum = np.cumsum(vals)[:-1] / total  # mass at or below each sorted cut
            at_cut = np.empty(len(cuts))
            at_cut[order] = cum
            if self.inst.task == "classification":
                # Every threshold is a cut, so piece i (between sorted cuts i-1 and i) lies in one class:
                # the number of thresholds <= its lower edge (label k iff t_{k-1} < z <= t_k).
                sorted_cuts = np.asarray(cuts, dtype=float)[order]
                Pk = np.zeros(K)
                for i in range(len(vals)):
                    k = 0 if i == 0 else int(np.searchsorted(self.thresholds, sorted_cuts[i - 1], side="right"))
                    Pk[k] += vals[i]
                out["P"][r] = Pk / total
            if Q is not None:
                out["cdf"][r] = at_cut[nt:]
            if moments:
                c = max(zip([row.ell(zm) for zm in row.modes], row.modes))[1]
                I0, e0 = row.quad(row.density, row.lo, row.hi, self.eps)
                I1, e1 = row.quad(lambda z: (z - c) * row.density(z), row.lo, row.hi, self.eps)
                I2, e2 = row.quad(lambda z: (z - c) ** 2 * row.density(z), row.lo, row.hi, self.eps)
                mu1 = I1 / I0
                var = I2 / I0 - mu1 * mu1
                out["mean"][r] = c + mu1
                out["var"][r] = var
                rel = max(rel, e0 / I0, e1 / (I0 * math.sqrt(var)), e2 / I2)
            out["rel_err"][r] = rel
            out["flags"].append(row.flags)
        return out

    # ------------------------------------------------------------------ importance sampling
    def _prior_is_logweights(self, children: list[ChildTerm], z: np.ndarray, slack: float = 50.0,
                             n_probe: int = 64) -> np.ndarray:
        """log Π_c p_c(x_c - f_c(z)) for prior draws z; draws provably below exp(-slack) times the largest
        weight are set to -inf. Bound: after children 0..k, log w_final <= log w_k + Σ_{c > k} log max p_c,
        and the largest final log weight is at least that of any fully evaluated probe draw."""
        # cheap children first (mlp children cost one tanh per hidden unit per draw), so that pruning
        # happens before the expensive ones
        cost = [int(np.asarray(ch.mech.params["W"]).shape[1]) if ch.mech.kind == "mlp" else 1 for ch in children]
        order = sorted(range(len(children)), key=lambda i: cost[i])
        children = [children[i] for i in order]
        log_max = [self.child_log_max[i] for i in order]
        rest = np.concatenate([np.cumsum(log_max[::-1])[::-1][1:], [0.0]])
        lw = children[0].loglik_fast(z)
        if len(children) == 1:
            return lw
        probe = np.argpartition(lw, -n_probe)[-n_probe:]
        full = lw[probe].copy()
        for ch in children[1:]:
            full += ch.loglik_fast(z[probe])
        floor = float(full.max()) - slack
        alive = None  # None: all draws
        for k, ch in enumerate(children[1:], start=1):
            cur = lw if alive is None else lw[alive]
            keep = cur + rest[k - 1] >= floor
            if keep.mean() < 0.5:  # compact only when it pays for the indexing
                drop = np.nonzero(~keep)[0] if alive is None else alive[~keep]
                lw[drop] = -np.inf
                alive = np.nonzero(keep)[0] if alive is None else alive[keep]
            if alive is None:
                lw += ch.loglik_fast(z)
            else:
                lw[alive] += ch.loglik_fast(z[alive])
        return lw

    def _mixture_is(self, zrow: np.ndarray, m: float, children: list[ChildTerm], n_draws: int,
                    rng: np.random.Generator, alpha: float = 0.1, df: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
        """Draws and log weights from a defensive mixture: alpha * prior + (1 - alpha) * equal mixture of
        Student-t(df) components at the grid's posterior modes (scale 2 x local scale) and at the grid mean."""
        row = self.row(zrow)
        locs = [(zm, sc) for zm, sc in zip(row.modes, row.mode_scales) if row.ell(zm) > row.ell_ref - 20.0]
        gm, gsd = row.grid_moments()
        locs.append((gm, max(gsd, row.diag["h"])))
        M = len(locs)
        n_prior = int(rng.binomial(n_draws, alpha))
        counts = rng.multinomial(n_draws - n_prior, [1.0 / M] * M)
        parts = [m + self.prior.scale * self.prior.standard_draws(rng, n_prior)]
        for (mu, sc), cnt in zip(locs, counts):
            parts.append(mu + 2.0 * sc * rng.standard_t(df, cnt))
        z = np.concatenate(parts)
        log_prior = self.prior.logpdf_fast(z - m)
        comp = [math.log(alpha) + log_prior]
        for mu, sc in locs:
            # Student-t with scale parameter 2 sc, i.e. standard deviation 2 sc sqrt(df / (df - 2))
            t_comp = RefNoise("student_t", 2.0 * sc * math.sqrt(df / (df - 2.0)), df)
            comp.append(math.log((1.0 - alpha) / M) + t_comp.logpdf_fast(z - mu))
        log_q = logsumexp(np.vstack(comp), axis=0)
        lw = log_prior - log_q
        for ch in children:
            lw = lw + ch.loglik_fast(z)
        order = np.argsort(z)
        return z[order], lw[order]

    def _estimates(self, z: np.ndarray, lw: np.ndarray, q: np.ndarray | None) -> dict:
        """Self-normalised estimates from sorted draws z with log weights lw, with delta-method SEs:
        for an indicator mass p, SE^2 = Σ_i wn_i^2 (1_i - p)^2 = (1 - p)^2 A_in + p^2 (A - A_in)."""
        wts = np.exp(lw - lw.max())
        wn = wts / wts.sum()
        cw = np.concatenate([[0.0], np.cumsum(wn)])
        cw2 = np.concatenate([[0.0], np.cumsum(wn * wn)])
        n_edge = max(1, z.size // 1000)  # the outermost 0.1% of draws on each side
        res = {"ess": 1.0 / cw2[-1], "edge_mass": max(cw[n_edge], 1.0 - cw[z.size - n_edge])}

        def prefix(idx):
            p, a_in = cw[idx], cw2[idx]
            return p, np.sqrt(np.maximum((1.0 - p) ** 2 * a_in + p ** 2 * (cw2[-1] - a_in), 0.0))

        if self.inst.task == "classification":
            # label k iff t_{k-1} < z <= t_k
            edges = np.concatenate([[0], np.searchsorted(z, self.thresholds, side="right"), [z.size]])
            p = cw[edges[1:]] - cw[edges[:-1]]
            a_in = cw2[edges[1:]] - cw2[edges[:-1]]
            res["P"] = p
            res["P_se"] = np.sqrt(np.maximum((1.0 - p) ** 2 * a_in + p ** 2 * (cw2[-1] - a_in), 0.0))
        else:
            mu = float(np.sum(wn * z))
            res["mean"] = mu
            res["mean_se"] = math.sqrt(float(np.sum(wn * wn * (z - mu) ** 2)))
        if q is not None:
            res["cdf"], res["cdf_se"] = prefix(np.searchsorted(z, q, side="right"))
        return res

    def importance(self, X: np.ndarray, n_draws: int = 100_000, rng: np.random.Generator | None = None,
                   cdf_points: np.ndarray | None = None, fallback_ess: float = 1000.0,
                   fallback_edge: float = 1e-2) -> dict:
        """Self-normalised importance sampling, proposal = the target's prior (fallback: defensive mixture).

        Returns per row: class probabilities (classification) or mean (regression) with standard errors,
        CDF values at ``cdf_points`` with standard errors, the ESS of the estimate used, the ESS of the
        prior proposal, and which proposal was used ("prior" or "mixture").

        ESS alone cannot see posterior mass the draws never reached (a posterior far in the prior's tail can
        show ESS ~ 100 while the estimate is badly off), so the fallback also triggers when the outermost
        0.1% of prior draws on either side carry more than ``fallback_edge`` of the weight, i.e. when the
        posterior may extend past the sampled range."""
        rng = rng or np.random.default_rng(0)
        Z = self.latents(X)
        n = Z.shape[0]
        Q = None
        if cdf_points is not None:
            cdf_points = np.asarray(cdf_points, dtype=float)
            Q = np.broadcast_to(cdf_points, (n, cdf_points.shape[-1])) if cdf_points.ndim == 1 else cdf_points
        base = np.sort(self.prior.standard_draws(rng, n_draws) * self.prior.scale)  # common, sorted draws
        ms = self.prior_means(Z)
        rows = []
        for r in range(n):
            children = self._children(Z[r])
            z = ms[r] + base
            est = self._estimates(z, self._prior_is_logweights(children, z), None if Q is None else Q[r])
            est["ess_prior"], est["proposal"] = est["ess"], "prior"
            if est["ess"] < fallback_ess or est["edge_mass"] > fallback_edge:
                zz, lw = self._mixture_is(Z[r], float(ms[r]), children, n_draws, rng)
                ess_prior = est["ess"]
                est = self._estimates(zz, lw, None if Q is None else Q[r])
                est["ess_prior"], est["proposal"] = ess_prior, "mixture"
            rows.append(est)
        out = {k: np.array([e[k] for e in rows]) for k in rows[0]}
        return out


# ------------------------------------------------------------------------- closed form check


def linear_gaussian_posterior(inst, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Exact Gaussian posterior (mean, var) when the target and all its children are linear-Gaussian.

    The children's means are affine in z: f_c(z) = alpha_c + beta_c z, with alpha_c and beta_c read off by
    evaluating the mechanism at z = 0 and z = 1.
    """
    ref = ReferenceOracle(inst)
    Z = ref.latents(X)
    if ref.prior.family != "gaussian":
        raise ValueError("closed form needs a gaussian target")
    m = ref.prior_means(Z)
    prec = np.full(Z.shape[0], 1.0 / ref.prior.sd ** 2)
    num = m / ref.prior.sd ** 2
    for c in ref.child_nodes:
        node = inst.nodes[c]
        if node.mechanism.kind != "linear" or node.noise.family != "gaussian":
            raise ValueError("closed form needs linear-gaussian children")
        j = node.parents.index(ref.t)
        P0 = Z[:, node.parents].copy()
        P0[:, j] = 0.0
        P1 = P0.copy()
        P1[:, j] = 1.0
        alpha = node.mechanism(P0)
        beta = node.mechanism(P1) - alpha
        s2 = node.noise.sd ** 2
        prec = prec + beta ** 2 / s2
        num = num + beta * (Z[:, c] - alpha) / s2
    return num / prec, 1.0 / prec
