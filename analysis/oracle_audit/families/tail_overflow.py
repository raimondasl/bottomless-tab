"""Tail risk that a sampled row has a non-finite feature (warp overflow/underflow) on the admitted cards.

For every Student-t node r and tail level p (two-sided), draw M rows with eps_r conditioned on |eps_r| beyond
its p-quantile (inverse-CDF sampling in the tail) and every other noise as usual. The fraction of rows with
a non-finite X (or a latent beyond the generator's |z| <= 50 stability bound) times p estimates the
per-row probability contributed by that tail region. Read-only.
"""
import glob
import json
import math
import sys

import numpy as np
from scipy import stats

from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

M = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
LEVELS = [1e-6, 1e-8, 1e-10, 1e-12, 1e-14]
for path in sorted(glob.glob("instances/*.json")):
    inst = Instance.from_card(json.load(open(path)))
    heavy = [j for j, nd in enumerate(inst.nodes) if nd.noise.family == "student_t"]
    if not heavy:
        continue
    g = rng(PUBLIC_TEST_KEY, "audit", "families", "tail", inst.instance_id)
    rows = []
    for r in heavy:
        nz = inst.nodes[r].noise
        for p in LEVELS:
            # |eps| beyond the two-sided p-quantile: u ~ U(0, p/2) in each tail
            u = g.uniform(0, p / 2, M)
            sign = np.where(g.uniform(size=M) < 0.5, -1.0, 1.0)
            eps_r = sign * nz.scale * stats.t.isf(u, nz.nu)
            Z = np.empty((M, inst.d))
            with np.errstate(over="ignore", invalid="ignore"):
                for j, nd in enumerate(inst.nodes):
                    e = eps_r if j == r else nd.noise.sample(g, M)
                    Z[:, j] = nd.mean(Z) + e
                X = inst.observe(Z)
            bad = ~np.all(np.isfinite(X), axis=1)
            big = np.abs(Z).max(axis=1) > 50
            rows.append((r, nz.nu, p, float(np.abs(eps_r).min()), float(bad.mean()), float(big.mean())))
    print(inst.instance_id, inst.family)
    for r, nu, p, emin, fb, fbig in rows:
        if fb > 0 or p == LEVELS[0]:
            print("   node %d nu %.2f tail p %.0e (|eps|>%.3g): frac non-finite X %.4f -> per-row %.2e ; frac |z|>50 %.3f"
                  % (r, nu, p, emin, fb, fb * p, fbig))
