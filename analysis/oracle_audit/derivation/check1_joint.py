"""Checks (a), (b), (c), (d), (e) on every admitted card.

(e)/(d) sampler vs card: sample with the production sampler, then recompute every node from scratch:
      X == g(Z) per column, label == count(z_y > t_k), residuals Z_j - f_j(Z_pa) have the card's
      distribution (KS vs scipy with this file's own scale conversions; sd ratio).
(b)   warp round trip: my inverse of X vs the true Z, and the production inverse vs mine.
(a)(c) full joint log p(x, z_y = z) over ALL nodes + ALL warp log-Jacobians, at 13 z values per row,
      minus the production unnormalised log posterior (_LogPost). Must be constant in z per row.
      Negative controls: drop one child factor / add a non-child factor with z injected -> must vary.
"""
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from indep import Card, warp_fwd, warp_inv  # noqa: E402

from bottomless.oracle import _LogPost  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

N_SAMPLE = int(os.environ.get("N_SAMPLE", "200000"))
N_ROWS = 400
out = {}
for path in sorted(glob.glob("instances/*.json")):
    t0 = time.time()
    iid = os.path.basename(path)[:-5]
    card = json.load(open(path))
    inst = Instance.from_card(card)
    C = Card(path)
    s = inst.sample(N_SAMPLE, rng(PUBLIC_TEST_KEY, "audit", "derivation", iid))
    rec = {}
    # (d)/(e): features are warps of latents, column order = feature_nodes
    xerr = 0.0
    for col, j in enumerate(C.feat):
        ref = warp_fwd(C.nodes[j]["warp"], s.Z[:, j])
        xerr = max(xerr, float(np.max(np.abs(s.X[:, col] - ref) / np.maximum(1.0, np.abs(ref)))))
    rec["max_rel_X_vs_g(Z)"] = xerr
    rec["label_mismatches"] = int(np.sum(C.label(s.Z[:, C.t]) != s.y))
    rec["class_freq"] = np.bincount(s.y).tolist()
    # residuals
    ks_min_p, sd_ratio_dev, worst = 1.0, 0.0, None
    for j in range(C.d):
        eps = s.Z[:, j] - C.mean_of(j, s.Z)
        p = stats.kstest(eps, C.dists[j].cdf).pvalue
        r = float(np.std(eps) / C.nodes[j]["noise"]["sd"])
        if p < ks_min_p:
            ks_min_p, worst = p, (j, C.nodes[j]["noise"]["family"])
        sd_ratio_dev = max(sd_ratio_dev, abs(r - 1.0))
    rec["residual_KS_min_p_over_nodes"] = ks_min_p
    rec["residual_KS_worst_node"] = worst
    rec["residual_sd_ratio_max_dev"] = sd_ratio_dev
    # (b) warp round trips
    Zmine, _ = C.latents(s.X)
    Zprod = inst.latents_from_features(s.X)
    obs = [j for j in range(C.d) if j != C.t]
    rec["max_abs_Zinv_minus_Ztrue"] = float(np.max(np.abs(Zmine[:, obs] - s.Z[:, obs])))
    rec["max_abs_Zprod_minus_Zmine"] = float(np.max(np.abs(Zprod[:, obs] - Zmine[:, obs])))
    rec["target_column_nan_in_prod"] = bool(np.all(np.isnan(Zprod[:, C.t])))
    # (a) children set
    my_children = sorted(c for c in range(C.d) if C.t in C.nodes[c]["parents"])
    rec["children_match"] = my_children == sorted(inst.children(inst.target))
    # (a)(c) full joint vs production log posterior
    X = s.X[:N_ROWS]
    zt = s.Z[:N_ROWS, C.t]
    sd0 = C.nodes[C.t]["noise"]["sd"]
    offs = np.array([-6, -3, -2, -1, -0.5, -0.1, 0, 0.1, 0.5, 1, 2, 3, 6]) * sd0
    zgrid = zt[:, None] + offs[None, :]
    lp = _LogPost(inst, Zprod[:N_ROWS])
    prod = lp(zgrid)
    full = C.full_joint(X, zgrid)
    diff = full - prod
    spread = diff.max(axis=1) - diff.min(axis=1)
    rec["joint_minus_prod_spread_max"] = float(spread.max())
    rec["joint_minus_prod_spread_rel_max"] = float((spread / np.maximum(1.0, np.abs(full).max(axis=1))).max())
    rec["logpost_range_over_grid_median"] = float(np.median(prod.max(axis=1) - prod.min(axis=1)))
    # negative control 1: drop the first child's factor from the full joint
    c0 = my_children[0]
    Zo, _ = C.latents(X)
    Zg = np.repeat(Zo[:, None, :], len(offs), axis=1)
    Zg[:, :, C.t] = zgrid
    f_c0 = C.dists[c0].logpdf(Zg[:, :, c0] - C.mean_of(c0, Zg))
    d1 = (full - f_c0) - prod
    rec["negctl_drop_child_spread_median"] = float(np.median(d1.max(axis=1) - d1.min(axis=1)))
    # negative control 2: a non-child node whose factor is evaluated as if z_y fed into it (shows power)
    gc = [j for j in range(C.d) if j != C.t and j not in my_children and C.nodes[j]["parents"]]
    if gc:
        g = gc[-1]
        Zg2 = Zg.copy()
        p0 = C.nodes[g]["parents"][0]
        Zg2[:, :, p0] = zgrid  # pretend z_y replaced that parent
        f_g_fake = C.dists[g].logpdf(Zg2[:, :, g] - C.mean_of(g, Zg2))
        f_g = C.dists[g].logpdf(Zg[:, :, g] - C.mean_of(g, Zg))
        d2 = (full - f_g + f_g_fake) - prod
        rec["negctl_fake_grandchild_spread_median"] = float(np.median(d2.max(axis=1) - d2.min(axis=1)))
    rec["seconds"] = round(time.time() - t0, 1)
    out[iid] = rec
    print(iid, json.dumps(rec), flush=True)

json.dump(out, open(os.path.join(os.path.dirname(__file__), "check1_joint.json"), "w"), indent=1)
