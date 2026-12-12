"""N6 rerun: every audit row on which the old reference raised (numerics/results/<iid>.json 'ref_exc'): does the
current reference return, and does it agree with the brute force / hardened production?"""
import json, os, sys, warnings, collections, traceback
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics"))
from common import *  # noqa
from reference_oracle import ReferenceOracle
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "numerics", "results")  # the audit's rows: analysis/oracle_audit/numerics/results
C = cards(); tot = collections.Counter(); still = collections.Counter(); worst = 0.0
for iid in sorted(C):
    R = json.load(open(os.path.join(RES, f"{iid}.json")))
    rows = sorted(int(k) for k in R.get("ref_exc", {}))
    if not rows:
        continue
    inst = C[iid]; ref = ReferenceOracle(inst)
    X = np.array(R["X"])[rows]; Pb = np.array(R["P_brute"], dtype=float)[rows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); Pp, ep = Oracle(inst).class_probs(X)
    for i, r in enumerate(rows):
        old = R["ref_exc"][str(r)].split(":")[0]
        tot[old] += 1
        try:
            q = ref.quadrature(X[i:i + 1])
            d = np.abs(q["P"][0] - Pp[i]).max(); db = np.abs(Pb[i] - Pp[i]).max() if np.all(np.isfinite(Pb[i])) else np.nan
            worst = max(worst, d)
            if d > 1e-9:
                print(f"{iid} row {r} ({R['cats'][r]}): ref returns but |ref-prod|={d:.2e} |brute-prod|={db:.2e} flags={q['flags'][0]}")
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)[-1]
            still[f"{old} -> {type(e).__name__} @{tb.lineno}"] += 1
            db = np.abs(Pb[i] - Pp[i]).max() if np.all(np.isfinite(Pb[i])) else np.nan
            print(f"{iid} row {r} ({R['cats'][r]}): old {old}; ref still raises {type(e).__name__}: {str(e)[:70]}; prod err {ep[i]:.1e} |brute-prod|={db:.1e}")
print("old exceptions:", dict(tot)); print("still raising:", dict(still)); print(f"max |ref-prod| where ref returns: {worst:.2e}")
