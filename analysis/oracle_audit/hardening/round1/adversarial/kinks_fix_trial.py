"""Scratch trial of a fix for the three-root gap (in-process monkeypatch only, the repo is untouched): a cell WITH a
sign change holds exactly one root only if the residual's total variation on it equals |r(a)| + |r(b)|; when the
TV bound exceeds that, the cell is bisected like a no-sign-change cell instead of being bracketed. For monotone
mechanisms the bound is exact, so they never take the new path. Reruns the three-root scan with the patch."""
import os
import sys
import warnings

import numpy as np
from scipy import optimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bottomless.oracle as O  # noqa: E402
from bottomless.oracle import _by_row, _grid_residual_tv, _tv  # noqa: E402
from three_roots import f_of, make, roots, truth  # noqa: E402


def kinks_fixed(self, lo, hi, cfg):
    r = lo.shape[0]
    flag = np.zeros(r, dtype=bool)
    laplace = [ch for ch in self.children if ch[4].family == "laplace"]
    if not laplace:
        return None, flag
    z = lo[:, None] + (hi - lo)[:, None] * np.linspace(0.0, 1.0, cfg.kink_grid)[None, :]
    cols = []
    for mech, fixed, j, zc, nz in laplace:
        res, tv = _grid_residual_tv(mech, fixed, j, zc, z)
        tiny = 1e-9 * nz.scale

        def single(fa, fb, t):  # a sign change and no room for more than one root
            return (np.sign(fa) * np.sign(fb) <= 0) & ((t <= (np.abs(fa) + np.abs(fb)) * (1 + 1e-9) + tiny) | (t <= tiny))

        def suspect(fa, fb, t):  # may hide roots: no sign change but room for a pair, or a sign change with extra room
            nochange = (np.sign(fa) * np.sign(fb) > 0) & (t >= np.abs(fa) + np.abs(fb)) & (t > tiny)
            return nochange | ((np.sign(fa) * np.sign(fb) <= 0) & ~single(fa, fb, t))

        fa, fb = res[:, :-1], res[:, 1:]
        ri, ci = np.nonzero(single(fa, fb, tv))
        R, A, B, FA = [ri], [z[ri, ci]], [z[ri, ci + 1]], [fa[ri, ci]]
        sr, si = np.nonzero(suspect(fa, fb, tv))
        sa, sb, sfa, sfb = z[sr, si], z[sr, si + 1], fa[sr, si], fb[sr, si]
        for _ in range(cfg.max_kink_depth):
            if not sr.size:
                break
            mid = 0.5 * (sa + sb)
            fm = zc[sr] - mech.varying(fixed[sr], j, mid[:, None])[:, 0]
            sr = np.concatenate([sr, sr])
            sa, sb, sfa, sfb = (np.concatenate(p) for p in ((sa, mid), (mid, sb), (sfa, fm), (fm, sfb)))
            tvh = _tv(mech, fixed[sr], j, sa[:, None], sb[:, None], sfa[:, None], sfb[:, None])[:, 0]
            one = single(sfa, sfb, tvh)
            R.append(sr[one]), A.append(sa[one]), B.append(sb[one]), FA.append(sfa[one])
            keep = suspect(sfa, sfb, tvh)
            sr, sa, sb, sfa, sfb = sr[keep], sa[keep], sb[keep], sfa[keep], sfb[keep]
        flag[sr] = True
        rows, a, b, fa = (np.concatenate(p) for p in (R, A, B, FA))
        for _ in range(64):
            mid = 0.5 * (a + b)
            fm = zc[rows] - mech.varying(fixed[rows], j, mid[:, None])[:, 0]
            same = np.sign(fm) == np.sign(fa)
            a = np.where(same, mid, a)
            fa = np.where(same, fm, fa)
            b = np.where(same, b, mid)
        flag |= np.bincount(rows, minlength=r) > cfg.max_kinks
        cols.append(_by_row(rows, 0.5 * (a + b), r, cfg.max_kinks))
    return np.concatenate(cols, axis=1), flag


for patched in (False, True):
    if patched:
        O._LogPost.kinks = kinks_fixed
    tot = dict(rows=0, silent=0, flagged=0, worst=0.0)
    for sd_c in (1.0, 3.0, 6.0):
        for A, w in ((0.02, 0.004), (0.05, 0.01)):
            inst = make(A=A, w=w, sd_c=sd_c)
            zm = optimize.minimize_scalar(lambda z: -float(f_of(inst, np.array([z]))[0]), bounds=(-3 * w, 0),
                                          method="bounded", options={"xatol": 1e-14}).x
            fmax = float(f_of(inst, np.array([zm]))[0])
            for delta in (5e-5, 1e-4, 2e-4, 4e-4):
                xc = fmax - delta
                rts = roots(inst, xc, zm - 5 * w, zm + 5 * A + 10 * w)
                mus = np.linspace(-1.0, 1.0, 121)
                X = np.column_stack([mus, np.full(mus.size, xc)])
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    P, err = O.Oracle(inst).class_probs(X)
                T = np.array([truth(inst, mu, xc, rts) for mu in mus])
                d = np.abs(P[:, 0] - T)
                fl = ~np.isfinite(err)
                tot["rows"] += mus.size
                tot["flagged"] += int(fl.sum())
                tot["silent"] += int(((d > 1e-9) & (d > err) & ~fl).sum())
                tot["worst"] = max(tot["worst"], float(d[~fl].max(initial=0)))
    print(("PATCHED kink finder: " if patched else "production kink finder: ") + str(tot), flush=True)
