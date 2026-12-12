"""F3: per-row probability that a sampled row of an admitted card has a non-finite feature.

Stratified on the |value| of one heavy-tailed root (default pool-009 node 1): band k holds two-sided tail
probabilities in (p_{k+1}, p_k]; inside each band the root is drawn by inverse CDF, everything else by the
instance's own sampler order. P(non-finite) = sum_k P(band k) * fraction non-finite in band k.
Then: does the production oracle raise on such a row, and does the oracle work on huge-but-finite rows?

usage: overflow.py <instance> <root node> <n per band>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy import stats

from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

ROOT = Path(__file__).resolve().parents[4]  # repo root
warnings.filterwarnings("ignore", category=RuntimeWarning)


def sample_with_root(inst, j_root, root_vals, g):
    n = root_vals.size
    Z = np.empty((n, inst.d))
    for j, node in enumerate(inst.nodes):
        if j == j_root:
            Z[:, j] = root_vals
        else:
            Z[:, j] = node.mean(Z) + node.noise.sample(g, n)
    return Z


def main():
    iid, jr, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    inst = Instance.from_card(json.loads((ROOT / "instances" / f"{iid}.json").read_text()))
    nz = inst.nodes[jr].noise
    assert nz.family == "student_t" and not inst.nodes[jr].parents
    s = nz.scale
    dist = stats.t(df=nz.nu)
    g = rng(PUBLIC_TEST_KEY, "audit", "verify-families", "overflow", iid)
    edges = [10.0 ** -k for k in range(4, 17)]  # two-sided tail probabilities
    total = 0.0
    rows = []
    example = None
    for p_hi, p_lo in zip(edges[:-1], edges[1:]):
        u = g.uniform(p_lo / 2, p_hi / 2, n)  # one-sided tail mass in (p_lo/2, p_hi/2]
        T = dist.isf(u) * g.choice([-1.0, 1.0], n)
        Z = sample_with_root(inst, jr, s * T, g)
        X = inst.observe(Z)
        bad = ~np.all(np.isfinite(X), axis=1)
        frac = float(bad.mean())
        contrib = (p_hi - p_lo) * frac
        total += contrib
        rows.append({"band_two_sided_p": [p_hi, p_lo], "abs_root_range": [float(s * dist.isf(p_hi / 2)), float(s * dist.isf(p_lo / 2))],
                     "frac_nonfinite": frac, "contrib": contrib, "max_abs_z": float(np.abs(Z).max())})
        print(json.dumps(rows[-1]), flush=True)
        if example is None and bad.any():
            example = (X[bad][:1], Z[bad][:1])
    tail_beyond = edges[-1]
    print(f"P(non-finite row) ~ {total:.3e}  (+ at most {tail_beyond:.0e} beyond the last band)")
    print(f"expected non-finite rows per 1e6-row set: {total * 1e6:.2e}")
    # what happens in the oracle on such a row
    if example is not None:
        Xb, Zb = example
        cols = [inst.feature_nodes[c] for c in np.flatnonzero(~np.isfinite(Xb[0]))]
        print("non-finite feature nodes in the example row:", cols, "z there:", [float(Zb[0, c]) for c in cols])
        try:
            Oracle(inst).class_probs(Xb)
            print("ORACLE DID NOT RAISE")
        except Exception as e:  # noqa: BLE001
            print("oracle raised:", type(e).__name__, e)
    # huge but finite rows: compare oracle with the reference on rows from a band where X is still finite
    sys.path.insert(0, str(ROOT / "tests"))
    from reference_oracle import ReferenceOracle
    u = g.uniform(1e-9 / 2, 1e-8 / 2, 200)
    T = dist.isf(u) * g.choice([-1.0, 1.0], 200)
    Z = sample_with_root(inst, jr, s * T, g)
    X = inst.observe(Z)
    ok = np.all(np.isfinite(X), axis=1)
    X = X[ok][:30]
    P, err = Oracle(inst).class_probs(X)
    ref = ReferenceOracle(inst).quadrature(X, cdf_points=np.repeat(np.asarray(inst.thresholds)[None, :], X.shape[0], 0))
    print(f"huge-but-finite rows ({X.shape[0]}): max |X| = {np.abs(X).max():.3e}, oracle err max = {err.max():.2e}, "
          f"max |P_oracle - P_ref| = {np.abs(P - ref['P']).max():.2e}")


if __name__ == "__main__":
    main()
