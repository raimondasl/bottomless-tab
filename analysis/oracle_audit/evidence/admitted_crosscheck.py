"""Numerical cross-checks of the production oracle on ALL 12 admitted cards (the test suite only uses public-key
instances of the same families, never the admitted cards).

For each card:
  rows = 2,000 random rows + 10 rows with P closest to 0.5 + for each Markov-blanket node the argmin/argmax of its
         latent in a 100k pool + for each child of the target the argmin/argmax of its residual in the pool;
  (1) production QuadConfig vs a much finer and wider configuration (drop_nats 80, initial window x2,
      coarse 3201, panels 128, tol 1e-14): max |dP| on all rows;
  (2) production vs the independent reference (tests/reference_oracle.py, scipy QUADPACK at 1e-13) on 40 rows
      (15 random + all targeted rows, up to 40), and the reference's own error estimate.
Usage: uv run python admitted_crosscheck.py [card ...]
"""

import glob
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("tests").resolve()))
from reference_oracle import ReferenceOracle  # noqa: E402

from bottomless.oracle import Oracle, QuadConfig  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

warnings.filterwarnings("error", message=".*estimated error above.*")
WIDE = QuadConfig(window_sd=24.0, laplace_window_sd=60.0, coarse_points=3201, drop_nats=80.0, panels=128, tol=1e-14)

cards = sys.argv[1:] or sorted(glob.glob("instances/*.json"))
summary = []
for path in cards:
    inst = Instance.from_card(json.load(open(path)))
    t = inst.target
    g = rng(PUBLIC_TEST_KEY, "audit", "evidence", "crosscheck", inst.instance_id)
    rand = inst.sample(2000, g)
    pool = inst.sample(100_000, g)
    ch = inst.children(t)
    blanket = sorted(set(ch) | set(inst.nodes[t].parents) | {p for c in ch for p in inst.nodes[c].parents} - {t})
    idx = []
    for b in blanket:
        idx += [int(np.argmin(pool.Z[:, b])), int(np.argmax(pool.Z[:, b]))]
    for c in ch:
        res = pool.Z[:, c] - inst.nodes[c].mean(pool.Z)
        idx += [int(np.argmin(res)), int(np.argmax(res))]
    tres = pool.Z[:, t] - inst.nodes[t].mean(pool.Z)
    idx += [int(np.argmin(tres)), int(np.argmax(tres))]
    idx = list(dict.fromkeys(idx))
    X = np.vstack([rand.X, pool.X[idx]])
    t0 = time.perf_counter()
    P, err = Oracle(inst).class_probs(X)
    t_prod = time.perf_counter() - t0
    near = np.argsort(np.abs(P[:2000, 1] - 0.5))[:10]
    t0 = time.perf_counter()
    P_w, err_w = Oracle(inst, WIDE).class_probs(X)
    t_wide = time.perf_counter() - t0
    d_wide = np.abs(P - P_w).max()
    targeted = list(near) + list(range(2000, X.shape[0]))
    sel = (list(range(15)) + targeted)[:40]
    t0 = time.perf_counter()
    ref = ReferenceOracle(inst).quadrature(X[sel], cdf_points=np.repeat(np.asarray(inst.thresholds)[None, :], len(sel), 0))
    t_ref = time.perf_counter() - t0
    d_ref = np.abs(ref["P"] - P[sel]).max()
    flags = sum(1 for f in ref["flags"] if f)
    rec = {"card": Path(path).name, "family": inst.family, "rows": int(X.shape[0]), "targeted_rows": len(idx),
           "prod_err_max": float(err.max()), "wide_err_max": float(err_w.max()),
           "max_dP_prod_vs_wide": float(d_wide), "ref_rows": len(sel), "max_dP_prod_vs_ref": float(d_ref),
           "ref_rel_err_max": float(ref["rel_err"].max()), "ref_tail_bound_max": float(ref["tail_bound"].max()),
           "ref_quadpack_flag_rows": flags, "ref_max_modes": int(ref["n_modes"].max()),
           "P1_range_targeted": [float(P[2000:, 1].min()), float(P[2000:, 1].max())],
           "seconds": {"prod": round(t_prod, 1), "wide": round(t_wide, 1), "ref": round(t_ref, 1)}}
    print(json.dumps(rec), flush=True)
    summary.append(rec)

print("WORST max_dP_prod_vs_wide", max(r["max_dP_prod_vs_wide"] for r in summary))
print("WORST max_dP_prod_vs_ref", max(r["max_dP_prod_vs_ref"] for r in summary))
print("WORST ref_rel_err", max(r["ref_rel_err_max"] for r in summary))
