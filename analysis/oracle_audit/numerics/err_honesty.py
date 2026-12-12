"""Is the Kronrod-Gauss error estimate an upper bound on the true error?

For each card, take the audit rows (results/<iid>.json: X and the brute-force P) and rerun production with
deliberately coarse settings, refinement disabled (panels = max_panels = P0), so the integrand is
under-resolved and the estimate is exercised. Then again with Laplace kink insertion disabled
(monkeypatched, in this process only) to test the claim that missed kinks keep the estimate honest.
Reports per setting: rows, max true |dP| (vs brute force), fraction of rows with true error > estimate
(counting only rows with true error > 1e-13), and the worst ratio true/estimate.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
import bottomless.oracle as O  # noqa: E402


class NoPriorKinkOracle(O.Oracle):
    """_solve without the Laplace-target kink (copy of production logic minus that line)."""

    def _solve(self, lp, breaks, moments):
        cfg = self.cfg
        r = lp.mu.shape[0]
        lo, hi, m = self._locate(lp)
        internal = []
        kinks = lp.kinks(lo, hi)
        if kinks is not None:
            internal.append(kinks)
        extra = None
        if internal:
            extra = np.concatenate(internal, axis=1)
            extra = np.where(np.isnan(extra), lo[:, None], extra)
        panels = np.full(r, cfg.panels)
        res = self._fine(lp, lo, hi, m, breaks, extra, moments, cfg.panels)
        todo = np.flatnonzero(~(res["err"] <= cfg.tol))
        P = cfg.panels
        while todo.size and P < cfg.max_panels:
            P *= 2
            sub = self._fine(lp.rows(todo), lo[todo], hi[todo], m[todo], None if breaks is None else breaks[todo],
                             None if extra is None else extra[todo], moments, P)
            for k, v in sub.items():
                res[k][todo] = v
            panels[todo] = P
            todo = todo[~(sub["err"] <= cfg.tol)]
        res["panels"] = panels
        return res


def run(inst, X, cfg, no_kinks=False):
    orig = O._LogPost.kinks
    try:
        if no_kinks:
            O._LogPost.kinks = lambda self, lo, hi, grid=1025, max_per_child=16: None
            orc = NoPriorKinkOracle(inst, cfg)
        else:
            orc = O.Oracle(inst, cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = orc.class_probs(X)
    finally:
        O._LogPost.kinks = orig
    return P, err


def main():
    ids = sys.argv[1:]
    for iid in ids:
        R = json.load(open(os.path.join(OUT, "results", f"{iid}.json")))
        inst = cards()[iid]
        X = np.array(R["X"])
        Pb = np.array(R["P_brute"], dtype=float)
        ok = np.all(np.isfinite(Pb), axis=1) & np.array([str(i) not in R["prod_exc"] for i in range(len(X))])
        X, Pb = X[ok], Pb[ok]
        has_kink = inst.nodes[inst.target].noise.family == "laplace" or any(
            inst.nodes[c].noise.family == "laplace" for c in inst.children(inst.target))
        settings = [(p, False) for p in (1, 2, 4, 8, 16)]
        if has_kink:
            settings += [(p, True) for p in (1, 4, 32, 2048)]
            settings += [("default", True)]
        for p0, nk in settings:
            if p0 == "default":
                cfg = QuadConfig()
            else:
                cfg = QuadConfig(panels=p0, max_panels=p0)
            P, err = run(inst, X, cfg, nk)
            true = np.abs(P - Pb).max(axis=1)
            sig = true > 1e-13
            under = sig & (true > err)
            ratio = np.max(true[sig] / np.maximum(err[sig], 1e-300)) if sig.any() else 0.0
            print(f"{iid} panels={p0!s:7s} kinks={'off' if nk else 'on '} rows={len(X)} max true|dP|={true.max():.2e}"
                  f" max est={err.max():.2e} rows true>1e-13: {sig.sum():4d}  under-reported: {under.sum():4d}"
                  f"  worst true/est={ratio:.2f}  rows est>1e-8: {(err > 1e-8).sum()}", flush=True)
            if under.any():
                for i in np.flatnonzero(under)[np.argsort(-true[under])][:3]:
                    print(f"     row {i} {np.array(R['cats'])[ok][i]} true {true[i]:.2e} est {err[i]:.2e}")


if __name__ == "__main__":
    main()
