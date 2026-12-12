"""Round-1 n3_err_honesty_new / n3_nodecheck_detail on the round-2 oracle: audit rows (numerics/results/<iid>.json,
brute-force truth) with (a) production as is, (b) the kink finder disabled in-process, so only the node check (now with
panel edges) stands between a missed root and a silent error. Counts rows silent (> 1e-9 and > err, finite err)."""
import json, os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "numerics"))  # round1/adversarial/numerics: common
from common import *  # noqa
import bottomless.oracle as O

RES = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..")), "analysis", "oracle_audit", "numerics", "results")  # the audit's rows

def run(inst, X, nokink, cfg=None):
    orig = O._LogPost.kinks
    try:
        if nokink:
            O._LogPost.kinks = lambda self, rows, lo, hi, cfg: (np.array([], dtype=int), np.array([]),
                                                                np.zeros(self.mu.shape[0], dtype=bool))
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            P, err = O.Oracle(inst, cfg).class_probs(X)
    finally:
        O._LogPost.kinks = orig
    return P, err, len(wl)

for iid in sys.argv[1:]:
    R = json.load(open(os.path.join(RES, f"{iid}.json")))
    inst = cards()[iid]
    X = np.array(R["X"]); Pb = np.array(R["P_brute"], dtype=float)
    ok = np.all(np.isfinite(Pb), axis=1)
    X, Pb = X[ok], Pb[ok]
    for nk in (False, True):
        for cfg_name, cfg in (("default", None), ("1panel", O.QuadConfig(panels=1, max_panels=1))):
            P, err, nw = run(inst, X, nk, cfg)
            true = np.abs(P - Pb).max(axis=1)
            flagged = ~(err <= 1e-8)
            silent = (true > 1e-9) & (true > err) & ~flagged
            silent8 = (true > 1e-8) & ~flagged
            print(f"{iid} kinks={'off' if nk else 'on '} cfg={cfg_name:7s} rows={len(X)} max true|dP| unflagged={true[~flagged].max(initial=0):.2e} "
                  f"flagged={flagged.sum()} SILENT(>1e-9, >err)={silent.sum()} SILENT(>1e-8)={silent8.sum()}", flush=True)
            for i in np.flatnonzero(silent)[:4]:
                print(f"    row {i} true {true[i]:.2e} err {err[i]:.2e}")
