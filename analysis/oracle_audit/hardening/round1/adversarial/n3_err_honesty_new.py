"""N3 rerun on the hardened oracle: audit rows (numerics/results/<iid>.json, brute-force truth) with
(a) production as is, (b) Laplace-child kink insertion disabled in-process (kinks() returns nothing).
Pass for (b): every row whose true error exceeds max(err, 1e-9) must be flagged (err = inf) or warned."""
import json, os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics"))
from common import *  # noqa
import bottomless.oracle as O

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "numerics", "results")  # the audit's rows: analysis/oracle_audit/numerics/results

def run(inst, X, nokink, cfg=None):
    orig = O._LogPost.kinks
    try:
        if nokink:
            O._LogPost.kinks = lambda self, lo, hi, cfg: (None, np.zeros(lo.shape[0], dtype=bool))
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
        for cfg_name, cfg in (("default", None), ("1panel", QuadConfig(panels=1, max_panels=1))):
            P, err, nw = run(inst, X, nk, cfg)
            true = np.abs(P - Pb).max(axis=1)
            flagged = ~np.isfinite(err)
            silent = (true > 1e-9) & (true > err)  # err finite and below the truth
            under = (true > 1e-13) & (true > err)
            print(f"{iid} kinks={'off' if nk else 'on '} cfg={cfg_name:7s} rows={len(X)} max true|dP|={true.max():.2e} "
                  f"(unflagged rows: {true[~flagged].max(initial=0):.2e}) flagged={flagged.sum()} warnings={nw} "
                  f"under-reported(>1e-13)={under.sum()} SILENT(>1e-9, err<true)={silent.sum()}", flush=True)
            for i in np.flatnonzero(under)[:3]:
                print(f"    row {i} true {true[i]:.2e} err {err[i]:.2e}")
