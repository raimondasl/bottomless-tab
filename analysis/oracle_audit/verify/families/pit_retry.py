"""Retry the PIT on one card with fresh seeds (pool-006 gave KS p = 0.0037 on 20k rows in diag.py).
Also reports the reference oracle's PIT on a subsample, as an independent check of the same rows.

usage: pit_retry.py <id> <n> <reps>
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

ROOT = Path(__file__).resolve().parents[4]  # repo root
iid, n, reps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
inst = Instance.from_card(json.loads((ROOT / "instances" / f"{iid}.json").read_text()))
o = Oracle(inst)
us = []
for r in range(reps):
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "pit-retry", iid, str(r)))
    u = o.posterior(s.X, breaks=s.Z[:, inst.target][:, None]).cdf[:, 0]
    us.append(u)
    ks = stats.kstest(u, "uniform")
    print(f"rep {r}: n={n} KS p={ks.pvalue:.4f} mean z={(u.mean() - 0.5) / np.sqrt(1 / 12 / n):+.2f}", flush=True)
u = np.concatenate(us)
ks = stats.kstest(u, "uniform")
print(f"pooled: n={u.size} KS p={ks.pvalue:.4f} mean z={(u.mean() - 0.5) / np.sqrt(1 / 12 / u.size):+.2f}")
# the diag.py seed again, 20k rows, to confirm the earlier p-value is a property of that sample
s = inst.sample(20000, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "diag", iid))
u0 = o.posterior(s.X, breaks=s.Z[:, inst.target][:, None]).cdf[:, 0]
print(f"diag seed: KS p={stats.kstest(u0, 'uniform').pvalue:.4f}")
sys.path.insert(0, str(ROOT / "tests"))
from reference_oracle import ReferenceOracle
idx = np.arange(300)
ref = ReferenceOracle(inst).quadrature(s.X[idx], cdf_points=s.Z[idx, inst.target][:, None])
print(f"diag-seed rows 0..299: max |PIT_oracle - PIT_reference| = {np.abs(ref['cdf'][:, 0] - u0[idx]).max():.2e}")
