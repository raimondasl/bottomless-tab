"""Family-level scan of exactness conditions on PUBLIC_TEST_KEY instances (read-only; no master key).

Per instance: target noise family, Student-t nu range, warp kinds, min sd/slope over fresh rows (slope by
central differences through Mechanism.__call__), the sup over z on a grid, max |a z| on exp/sinh warps,
non-finite features in a fresh sample, oracle error and posterior sd on fresh rows.
"""
import json
import sys
import time

import numpy as np

from bottomless.families import FAMILIES
from bottomless.generator import UnstableInstance
from bottomless.oracle import Oracle
from bottomless.seeds import PUBLIC_TEST_KEY, rng

fam = sys.argv[1]
count = int(sys.argv[2])
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
mod = FAMILIES[fam]["module"]
rows = []
for k in range(count):
    iid = f"audit-{fam}-{k:02d}"
    t0 = time.time()
    try:
        inst = mod.make_instance(PUBLIC_TEST_KEY, iid)
    except UnstableInstance as e:
        print(iid, "unbuildable:", e, flush=True)
        continue
    t = inst.target
    s = inst.sample(N, rng(PUBLIC_TEST_KEY, "audit", "families", "scan", iid))
    ratios, sup_ratios, kinds = [], [], []
    zg = np.linspace(-10, 10, 1001)
    for c in inst.children(t):
        nd = inst.nodes[c]
        m = nd.mechanism
        j = nd.parents.index(t)
        P = s.Z[:, nd.parents]
        d = 1e-5
        Pu, Pd = P.copy(), P.copy()
        Pu[:, j] += d
        Pd[:, j] -= d
        sl = float((np.abs(m(Pu) - m(Pd)) / (2 * d)).max())
        sub = P[:1000]
        Z = np.repeat(sub[:, None, :], zg.size, axis=1)
        Z[:, :, j] = zg[None, :]
        F = m(Z.reshape(-1, P.shape[1])).reshape(sub.shape[0], zg.size)
        sup = float((np.abs(np.diff(F, axis=1)) / np.diff(zg)).max())
        ratios.append(nd.noise.sd / sl)
        sup_ratios.append(nd.noise.sd / max(sl, sup))
        kinds.append(f"{m.kind}/{nd.noise.family}")
    az = [float(np.abs(nd.warp.a * s.Z[:, j]).max()) for j, nd in enumerate(inst.nodes)
          if j != t and nd.warp.kind in ("exp", "sinh")]
    nus = [nd.noise.nu for nd in inst.nodes if nd.noise.family == "student_t"]
    finite = bool(np.all(np.isfinite(s.X)))
    post = Oracle(inst).posterior(s.X[:3000], breaks=np.asarray(inst.thresholds), moments=True)
    psd = np.sqrt(np.maximum(post.var, 0))
    rec = dict(id=iid, d=inst.d, target_noise=inst.nodes[t].noise.family, n_children=len(kinds), child_kinds=kinds,
               min_ratio_rows=round(min(ratios), 4), min_ratio_sup=round(min(sup_ratios), 4),
               max_abs_az=None if not az else round(max(az), 2), min_nu=None if not nus else round(min(nus), 2),
               max_abs_z=round(float(np.abs(s.Z).max()), 2), X_finite=finite,
               oracle_err_max=float(post.err.max()), panels_max=int(post.panels.max()),
               post_sd_min=round(float(psd.min()), 4), secs=round(time.time() - t0, 1))
    rows.append(rec)
    print(json.dumps(rec), flush=True)
print(fam, "SUMMARY: min ratio rows %.4f, min ratio sup %.4f, max |az| %s, min nu %s, max |z| %.1f, min post sd %.4f, max err %.1e"
      % (min(r["min_ratio_rows"] for r in rows), min(r["min_ratio_sup"] for r in rows),
         max((r["max_abs_az"] or 0) for r in rows), min((r["min_nu"] or 99) for r in rows),
         max(r["max_abs_z"] for r in rows), min(r["post_sd_min"] for r in rows), max(r["oracle_err_max"] for r in rows)))
