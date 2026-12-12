"""F2/F6 on fresh PUBLIC_TEST_KEY instances of each family (ids different from the other auditor's):
min sd/max|df_c/dz_y| (analytic derivative, 200k rows), min posterior sd, oracle error and panels (5k rows).

usage: famscan.py <count per family> [families comma]
"""
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from slopes import deriv  # noqa: E402

from bottomless.families import FAMILIES  # noqa: E402
from bottomless.generator import UnstableInstance  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

count = int(sys.argv[1])
fams = sys.argv[2].split(",") if len(sys.argv) > 2 else list(FAMILIES)
summary = {}
for fam in fams:
    mod = FAMILIES[fam]["module"]
    agg = {"min_ratio": np.inf, "min_post_sd": np.inf, "max_err": 0.0, "max_panels": 0, "warnings": 0, "n": 0}
    for k in range(count):
        iid = f"verify-{fam}-{k:02d}"
        t0 = time.time()
        try:
            inst = mod.make_instance(PUBLIC_TEST_KEY, iid)
        except UnstableInstance as e:
            print(iid, "unbuildable", e, flush=True)
            continue
        t = inst.target
        s = inst.sample(200_000, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "famscan", iid))
        ratios = []
        for c in inst.children(t):
            nd = inst.nodes[c]
            d = np.abs(deriv(nd.mechanism, s.Z[:, nd.parents], nd.parents.index(t)))
            ratios.append(nd.noise.sd / d.max())
        o = Oracle(inst)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mom = o.posterior(s.X[:5000], moments=True)
            P, err = o.class_probs(s.X[:5000])
        row = {"id": iid, "tnoise": inst.nodes[t].noise.family, "min_ratio": float(min(ratios)),
               "post_sd_min": float(np.sqrt(mom.var).min()), "err_max": float(max(err.max(), mom.err.max())),
               "panels_max": int(max(mom.panels.max(), 32)), "warnings": len(w), "secs": round(time.time() - t0, 1)}
        print(json.dumps(row), flush=True)
        agg["min_ratio"] = min(agg["min_ratio"], row["min_ratio"])
        agg["min_post_sd"] = min(agg["min_post_sd"], row["post_sd_min"])
        agg["max_err"] = max(agg["max_err"], row["err_max"])
        agg["max_panels"] = max(agg["max_panels"], row["panels_max"])
        agg["warnings"] += row["warnings"]
        agg["n"] += 1
    summary[fam] = agg
    print(fam, "SUMMARY", json.dumps(agg), flush=True)
print(json.dumps(summary, indent=1))
