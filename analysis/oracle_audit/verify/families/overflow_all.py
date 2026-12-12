"""F3 sweep: for every Student-t node of every admitted card, stratify on that node's noise tail and estimate
the per-row probability of a non-finite feature through that channel.

usage: overflow_all.py <n per band>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

ROOT = Path(__file__).resolve().parents[4]  # repo root
warnings.filterwarnings("ignore", category=RuntimeWarning)


def sample_with_eps(inst, jr, eps, g):
    n = eps.size
    Z = np.empty((n, inst.d))
    for j, node in enumerate(inst.nodes):
        Z[:, j] = node.mean(Z) + (eps if j == jr else node.noise.sample(g, n))
    return Z


n = int(sys.argv[1])
edges = [10.0 ** -k for k in range(4, 21)]
for p in sorted((ROOT / "instances").glob("*.json")):
    inst = Instance.from_card(json.loads(p.read_text()))
    g = rng(PUBLIC_TEST_KEY, "audit", "verify-families", "overflow_all", inst.instance_id)
    for jr, node in enumerate(inst.nodes):
        if node.noise.family != "student_t":
            continue
        dist = stats.t(df=node.noise.nu)
        total, first_bad = 0.0, None
        for p_hi, p_lo in zip(edges[:-1], edges[1:]):
            u = g.uniform(p_lo / 2, p_hi / 2, n)
            eps = node.noise.scale * dist.isf(u) * g.choice([-1.0, 1.0], n)
            X = inst.observe(sample_with_eps(inst, jr, eps, g))
            frac = float((~np.all(np.isfinite(X), axis=1)).mean())
            total += (p_hi - p_lo) * frac
            if frac > 0 and first_bad is None:
                first_bad = p_hi
        print(f"{inst.instance_id} node {jr:2d} nu={node.noise.nu:5.2f} root={not node.parents} "
              f"P(non-finite) ~ {total:.2e} (bands to 1e-20; first band with failures: {first_bad})", flush=True)
