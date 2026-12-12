"""Checks (d)(f)(g) end to end on admitted cards: do labels drawn by sample() follow the oracle's P?

Per card, N rows from the production sampler; one oracle call with breaks = [thresholds, true z_y]:
- latent PIT u = P(z <= z_true | x): KS vs U(0,1), mean(u) z-score;
- calibration: sum(1[y=1] - P1) / sqrt(sum P1 P0), and a 10-bin chi-square;
- label-noise identity behind V vs T: for several predictors F, the mean sampled loss on the true labels
  minus the mean exact loss on the same rows, divided by its label-noise SE (should be ~N(0,1)).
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
out = {}
for path in sorted(glob.glob(os.environ.get("CARDS", "instances/*.json"))):
    t0 = time.time()
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    s = inst.sample(N, rng(PUBLIC_TEST_KEY, "audit", "derivation-labels" + os.environ.get("SEEDTAG", ""), iid))
    zt = s.Z[:, inst.target]
    thr = np.asarray(inst.thresholds)
    breaks = np.concatenate([np.broadcast_to(thr, (N, thr.size)), zt[:, None]], axis=1)
    post = Oracle(inst).posterior(s.X, breaks=breaks)
    cdf = np.concatenate([np.zeros((N, 1)), post.cdf[:, :-1], np.ones((N, 1))], axis=1)
    P = np.clip(np.diff(cdf, axis=1), 0, None)
    P /= P.sum(axis=1, keepdims=True)
    P2, _ = Oracle(inst).class_probs(s.X[:2000])
    u = post.cdf[:, -1]
    rec = {"P_matches_class_probs": float(np.abs(P[:2000] - P2).max()),
           "pit_ks_p": float(stats.kstest(u, "uniform").pvalue),
           "pit_mean_z": float((u.mean() - 0.5) / np.sqrt(1 / 12 / N))}
    y = s.y
    p1 = P[:, 1]
    rec["calib_z"] = float((np.sum(y == 1) - p1.sum()) / np.sqrt(np.sum(p1 * (1 - p1))))
    bins = np.minimum((p1 * 10).astype(int), 9)
    chi = 0.0
    for b in range(10):
        m = bins == b
        if m.sum() > 50:
            chi += (np.sum(y[m] == 1) - p1[m].sum()) ** 2 / np.sum(p1[m] * (1 - p1[m]))
    rec["calib_chi2_10bins_p"] = float(stats.chi2.sf(chi, 10))
    g = np.random.default_rng(3)
    preds = {"oracle_P": P, "half": np.full_like(P, 0.5),
             "noisy": np.clip(P + 0.2 * g.standard_normal((N, 1)) * np.array([1, -1]), 0, 1),
             "hard": np.eye(2)[(p1 > 0.5).astype(int)]}
    preds["noisy"] /= preds["noisy"].sum(axis=1, keepdims=True)
    for name, F in preds.items():
        for metric in ("log_loss", "error", "brier"):
            v = risk.SAMPLED[metric](y, F)
            t = risk.EXACT[metric](P, F)
            # label-noise SE of mean(v - t): sqrt(sum_i Var(loss_i | x_i)) / N
            losses_k = np.stack([risk.SAMPLED[metric](np.full(N, k), F) for k in range(2)], axis=1)
            var_i = (P * losses_k**2).sum(axis=1) - (P * losses_k).sum(axis=1) ** 2
            se = np.sqrt(np.clip(var_i, 0, None).sum()) / N
            rec[f"z_{name}_{metric}"] = float((v.mean() - t.mean()) / se) if se > 0 else float(v.mean() - t.mean())
    rec["max_oracle_err"] = float(post.err.max())
    rec["seconds"] = round(time.time() - t0, 1)
    out[iid] = rec
    print(iid, json.dumps(rec), flush=True)
fn = os.path.join(os.path.dirname(__file__), f"check3_labels_{os.environ.get('TAG', 'all')}.json")
json.dump(out, open(fn, "w"), indent=1)
