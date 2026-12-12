"""N3: is the K15-G7 estimate honest when a kink is NOT inserted? In-process subclass only (repo untouched).
Truth: production with kinks at a refined config (more panels, tighter tol)."""
import warnings
from vcommon import *
from bottomless.oracle import QuadConfig
import bottomless.oracle as O

class NoKink(Oracle):
    def _solve(self, lp, breaks, moments):
        cfg = self.cfg
        r = lp.mu.shape[0]
        lo, hi, m = self._locate(lp)
        panels = np.full(r, cfg.panels)
        res = self._fine(lp, lo, hi, m, breaks, None, moments, cfg.panels)
        todo = np.flatnonzero(~(res["err"] <= cfg.tol)); P = cfg.panels
        while todo.size and P < cfg.max_panels:
            P *= 2
            sub = self._fine(lp.rows(todo), lo[todo], hi[todo], m[todo], None if breaks is None else breaks[todo], None, moments, P)
            for k, v in sub.items(): res[k][todo] = v
            panels[todo] = P
            todo = todo[~(sub["err"] <= cfg.tol)]
        res["panels"] = panels
        return res

REF = QuadConfig(panels=512, max_panels=8192, tol=1e-14, coarse_points=1601)
for nm in ["pool-009", "pool-003", "pool-013", "pool-007"]:
    inst = card(nm)
    s = inst.sample(3000, drng(PUBLIC_TEST_KEY, "audit", "verify-n3", nm))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Pk, ek = Oracle(inst).class_probs(s.X)
        Pr, er = Oracle(inst, REF).class_probs(s.X)
        Pn, en = NoKink(inst).class_probs(s.X)
    true_n = np.abs(Pn[:, 0] - Pr[:, 0]); true_k = np.abs(Pk[:, 0] - Pr[:, 0])
    under = (true_n > en) & (true_n > 1e-13)
    silent = (true_n > 1e-10) & (en <= 1e-10)
    i = np.argmax(true_n / np.maximum(en, 1e-300) * (true_n > 1e-12))
    print(f"{nm}: with kinks max|P-ref|={true_k.max():.1e} (max err est {ek.max():.1e}); "
          f"NO kinks: max true err={true_n.max():.1e}, rows true>est (and >1e-13)={under.sum()}/{len(true_n)}, "
          f"rows true>1e-10 but est<=tol (silent stop)={silent.sum()}, worst ratio row {i}: true={true_n[i]:.2e} est={en[i]:.2e}; "
          f"rows est>1e-8 (would warn)={(en>1e-8).sum()}")
