"""Verifier for DER-3: a third, fresh-seed label sample on all admitted cards (written separately from
check3_labels.py). Per card N rows; one posterior call with breaks [threshold, z_true].

Statistics (each ~N(0,1) under a correct oracle):
 pit_z    = (mean u - 1/2) / sqrt(1/(12 N)),  u = P(z <= z_true | x)
 calib_z  = (sum 1[y=1] - sum P1) / sqrt(sum P1 P0)
 err_z    = (sampled 0-1 error of argmax P - exact error) / label-noise SE
 ll_z     = (sampled log-loss of P - exact log-loss of P) / label-noise SE
Combined over cards with Stouffer (sum z / sqrt(12)).
"""
import glob
import json
import os
import time

import numpy as np
from scipy import stats

from bottomless import risk
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

N = int(os.environ.get("N", "100000"))
TAG = os.environ.get("TAG", "v3")
CARDS = os.environ.get("CARDS", "instances/*.json")
out = {}
for path in sorted(glob.glob(CARDS)):
    t0 = time.time()
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    s = inst.sample(N, rng(PUBLIC_TEST_KEY, "audit", "verify-derivation-labels", TAG, iid))
    zt = s.Z[:, inst.target]
    thr = float(inst.thresholds[0])
    post = Oracle(inst).posterior(s.X, breaks=np.column_stack([np.full(N, thr), zt]))
    p0 = post.cdf[:, 0]
    P = np.column_stack([p0, 1 - p0])
    u = post.cdf[:, 1]
    y = s.y
    pit_z = (u.mean() - 0.5) / np.sqrt(1 / (12 * N))
    calib_z = (np.sum(y == 1) - P[:, 1].sum()) / np.sqrt(np.sum(P[:, 0] * P[:, 1]))
    pa = P.max(axis=1)
    err_s = risk.error_rows(y, P)
    err_e = risk.exact_error_rows(P, P)
    err_z = (err_s.mean() - err_e.mean()) / (np.sqrt(np.sum(pa * (1 - pa))) / N)
    lq = -np.log(risk.clip_renorm(P))
    ll_s = risk.log_loss_rows(y, P)
    ll_e = risk.exact_log_loss_rows(P, P)
    v = (P * lq**2).sum(1) - ll_e**2
    ll_z = (ll_s.mean() - ll_e.mean()) / (np.sqrt(np.clip(v, 0, None).sum()) / N)
    rec = {"pit_z": float(pit_z), "pit_ks_p": float(stats.kstest(u, "uniform").pvalue), "calib_z": float(calib_z),
           "err_z": float(err_z), "ll_z": float(ll_z), "max_err": float(post.err.max()), "sec": round(time.time() - t0, 1)}
    out[iid] = rec
    print(iid, json.dumps(rec), flush=True)
k = len(out)
for name in ("pit_z", "calib_z", "err_z", "ll_z"):
    zs = np.array([r[name] for r in out.values()])
    print(f"{name:8s} stouffer={zs.sum() / np.sqrt(k):+.2f}  mean={zs.mean():+.2f}  min={zs.min():+.2f}  max={zs.max():+.2f}")
print("min pit KS p", min(r["pit_ks_p"] for r in out.values()))
json.dump(out, open(os.path.join(os.path.dirname(__file__), f"v3_labels_{TAG}.json"), "w"), indent=1)
