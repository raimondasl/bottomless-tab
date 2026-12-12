"""Combine check3 per-card z statistics: primary (100k rows, seed A) and replicate (200k rows, seed B)."""
import json, os, glob
import numpy as np
from scipy import stats
d = os.path.dirname(__file__)
def load(tags):
    out = {}
    for t in tags:
        out.update(json.load(open(os.path.join(d, f"check3_labels_{t}.json"))))
    return out
prim, rep = load(["a", "b", "c"]), load(["rep1", "rep2", "rep3", "rep4"])
keys = ["pit_mean_z", "calib_z", "z_oracle_P_log_loss", "z_oracle_P_error", "z_oracle_P_brier",
        "z_noisy_log_loss", "z_noisy_error", "z_noisy_brier", "z_half_error", "z_hard_error"]
print("cards primary", len(prim), "replicate", len(rep))
for name, D, n in (("primary", prim, 1e5), ("replicate", rep, 2e5)):
    print(name)
    for k in keys:
        z = np.array([D[c][k] for c in sorted(D) if np.isfinite(D[c][k])])
        print(f"  {k:24s} n={z.size:2d} stouffer={z.sum()/np.sqrt(z.size):+.2f}  min={z.min():+.2f} max={z.max():+.2f}")
    print("  min pit_ks_p", min(D[c]["pit_ks_p"] for c in D), " min calib_chi2_p", min(D[c]["calib_chi2_10bins_p"] for c in D),
          " max |P - class_probs|", max(D[c]["P_matches_class_probs"] for c in D), " max oracle err", max(D[c]["max_oracle_err"] for c in D))
print("pooled (sqrt-N weighted Stouffer over both samples)")
for k in ("pit_mean_z", "calib_z", "z_oracle_P_error", "z_oracle_P_log_loss"):
    zs = [(prim[c][k], 1.0) for c in prim] + [(rep[c][k], np.sqrt(2)) for c in rep]
    num = sum(z * w for z, w in zs); den = np.sqrt(sum(w * w for _, w in zs))
    print(f"  {k:24s} {num/den:+.2f}")
