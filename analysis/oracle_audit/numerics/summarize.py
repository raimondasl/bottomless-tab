import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

D = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(D, "results", "*.json")))
if len(sys.argv) > 1:
    files = [f for f in files if any(a in f for a in sys.argv[1:])]
for f in files:
    R = json.load(open(f))
    n = R["n"]
    Pp, Pr, Pb = (np.array(R[k], dtype=float) for k in ("P_prod", "P_ref", "P_brute"))
    ep = np.array(R["err_prod"], dtype=float)
    cats = np.array(R["cats"])
    d_pr = np.nanmax(np.abs(Pp - Pr), axis=1)
    d_pb = np.nanmax(np.abs(Pp - Pb), axis=1)
    d_rb = np.nanmax(np.abs(Pr - Pb), axis=1)
    berr = np.array([i["brute_err"] if i and "brute_err" in i else np.nan for i in R["brute_info"]])
    print(f"== {R['iid']}  rows {n}  prod exc {len(R['prod_exc'])}  ref exc {len(R['ref_exc'])}  brute exc {len(R['brute_exc'])}"
          f"  warnings {len(R['warnings'])}  batch dev {R['batch_dev']:.1e}  {R['seconds']:.0f}s")
    print(f"   max|prod-ref| {np.nanmax(d_pr):.2e}  max|prod-brute| {np.nanmax(d_pb):.2e}  max|ref-brute| {np.nanmax(d_rb):.2e}"
          f"  max prod err {np.nanmax(ep):.2e}  max brute err {np.nanmax(berr):.1e}")
    for c in sorted(set(cats)):
        m = cats == c
        print(f"   {c:32s} n={m.sum():4d}  |p-r| {np.nanmax(d_pr[m]) if np.any(~np.isnan(d_pr[m])) else np.nan:.1e}"
              f"  |p-b| {np.nanmax(d_pb[m]) if np.any(~np.isnan(d_pb[m])) else np.nan:.1e}"
              f"  |r-b| {np.nanmax(d_rb[m]) if np.any(~np.isnan(d_rb[m])) else np.nan:.1e}"
              f"  prod err {np.nanmax(ep[m]):.1e}")
    # under-reporting: best truth = brute (if its own err small) else ref
    truth = np.where(np.isfinite(d_pb), d_pb, d_pr)
    under = np.flatnonzero((truth > np.maximum(ep, 0) * 1.0) & (truth > 1e-13))
    if under.size:
        print("   rows where |true dP| > prod err and > 1e-13:", under.size)
        for i in under[np.argsort(-truth[under])][:8]:
            print(f"     row {i} {cats[i]} dP {truth[i]:.2e} prod err {ep[i]:.1e} P_prod {Pp[i].round(6)} P_brute {Pb[i].round(6)} P_ref {Pr[i].round(6)}")
    big = np.flatnonzero(truth > 1e-10)
    if big.size:
        print("   rows with |dP| > 1e-10:", big.size)
    if R["prod_exc"]:
        for k, v in list(R["prod_exc"].items())[:5]:
            print("   prod exc", k, cats[int(k)], v)
    if R["ref_exc"]:
        ex = defaultdict(int)
        for k, v in R["ref_exc"].items():
            ex[(cats[int(k)], v[:70])] += 1
        for k, v in ex.items():
            print("   ref exc", v, k)
    if R["brute_exc"]:
        for k, v in list(R["brute_exc"].items())[:5]:
            print("   brute exc", k, cats[int(k)], v)
    if R["warnings"]:
        for w in R["warnings"][:5]:
            print("   warn", w)
