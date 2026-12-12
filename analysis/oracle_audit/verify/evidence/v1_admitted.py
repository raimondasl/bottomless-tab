"""Skeptic re-check of V1 / V2(d) / V7 on the 12 admitted cards (public-key rows only; no master key).

Rows per card: 150 fresh random rows (namespace audit/verify-evidence) + the committed adversarial row builder
from tests/test_oracle_independent.py (threshold-straddling, prior/likelihood conflict, sharpest, extreme
blanket features, tail residuals) applied to the ADMITTED card.
Checks:
  (a) production vs ReferenceOracle.quadrature: max |dP| and max |dF| at z_true + offsets; ref self-diagnostics;
  (b) production vs ReferenceOracle.importance (1e5 draws, prior or mixture proposal): max |d|/max(SE, 1e-4);
  (c) production vs a refined config that ALSO changes drop_nats, min_peak_points, max_panels and the kink grid
      (monkeypatched: 8193 bracket points, 64 roots per child), which the committed REFINED config leaves alone.
Usage: uv run python v1_admitted.py instances/pool-000.json ...
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path("tests").resolve()))
from reference_oracle import ReferenceOracle  # noqa: E402
import test_oracle_independent as toi  # noqa: E402

from bottomless import oracle as omod  # noqa: E402
from bottomless.oracle import Oracle, QuadConfig  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

warnings.filterwarnings("error", message=".*estimated error above.*")

FINE = QuadConfig(window_sd=24.0, laplace_window_sd=60.0, coarse_points=1601, min_peak_points=25,
                  drop_nats=80.0, panels=96, max_panels=8192, tol=1e-14)
_orig_kinks = omod._LogPost.kinks


def fine_kinks(self, lo, hi, grid=1025, max_per_child=16):
    return _orig_kinks(self, lo, hi, grid=8193, max_per_child=64)


OFFS = np.array([-0.3, -0.05, 0.0, 0.05, 0.3])
worst = {}
for path in sys.argv[1:]:
    card = json.load(open(path))
    inst = Instance.from_card(card)
    iid = inst.instance_id
    t = inst.target
    rand = inst.sample(150, rng(PUBLIC_TEST_KEY, "audit", "verify-evidence", iid, "rand"))
    Zadv, kadv = toi.adversarial_latents(inst, iid)
    Z = np.vstack([rand.Z, Zadv])
    kinds = np.array(["random"] * 150 + kadv)
    X = inst.observe(Z)
    zt = Z[:, t]
    Q = zt[:, None] + OFFS[None, :]
    rec = {"card": Path(path).name, "family": inst.family, "rows": int(len(X)),
           "adv_kinds": {k: int((kinds == k).sum()) for k in sorted(set(kadv))}}
    t0 = time.perf_counter()
    ora = Oracle(inst)
    P, err = ora.class_probs(X)
    post = ora.posterior(X, breaks=Q)
    rec["prod_err_max"] = float(max(err.max(), post.err.max()))
    rec["sec_prod"] = round(time.perf_counter() - t0, 1)

    t0 = time.perf_counter()
    ref = ReferenceOracle(inst).quadrature(X, cdf_points=Q)
    rec["sec_ref"] = round(time.perf_counter() - t0, 1)
    dP = np.abs(P - ref["P"]).max(axis=1)
    dF = np.abs(post.cdf - ref["cdf"]).max(axis=1)
    dL = np.abs(post.log_norm - ref["log_norm"])
    i = int(np.argmax(np.maximum(dP, dF)))
    rec.update(ref_dP_max=float(dP.max()), ref_dF_max=float(dF.max()), ref_dlogZ_max=float(dL.max()),
               ref_worst_kind=str(kinds[i]), ref_rel_err_max=float(ref["rel_err"].max()),
               ref_tail_bound_max=float(ref["tail_bound"].max()),
               ref_flag_rows=int(sum(1 for f in ref["flags"] if f)), ref_max_modes=int(ref["n_modes"].max()))

    t0 = time.perf_counter()
    imp = ReferenceOracle(inst).importance(X, n_draws=100_000, cdf_points=Q,
                                           rng=rng(PUBLIC_TEST_KEY, "audit", "verify-evidence", iid, "is"))
    rec["sec_is"] = round(time.perf_counter() - t0, 1)
    zP = np.abs(P - imp["P"]) / np.maximum(imp["P_se"], 1e-4)
    zF = np.abs(post.cdf - imp["cdf"]) / np.maximum(imp["cdf_se"], 1e-4)
    zz = np.max(np.hstack([zP, zF]), axis=1)
    rec.update(is_z_max=float(zz.max()), is_z_worst_kind=str(kinds[int(np.argmax(zz))]),
               is_ess_min=float(imp["ess"].min()), is_mixture_rows=int((imp["proposal"] == "mixture").sum()),
               is_absdiff_max=float(np.abs(P - imp["P"]).max()))

    t0 = time.perf_counter()
    omod._LogPost.kinks = fine_kinks
    try:
        fo = Oracle(inst, FINE)
        P_f, err_f = fo.class_probs(X)
        post_f = fo.posterior(X, breaks=Q)
    finally:
        omod._LogPost.kinks = _orig_kinks
    rec["sec_fine"] = round(time.perf_counter() - t0, 1)
    rec.update(fine_dP_max=float(np.abs(P - P_f).max()), fine_dF_max=float(np.abs(post.cdf - post_f.cdf).max()),
               fine_err_max=float(max(err_f.max(), post_f.err.max())))
    print(json.dumps(rec), flush=True)
    for k in ("ref_dP_max", "ref_dF_max", "ref_dlogZ_max", "ref_rel_err_max", "is_z_max", "fine_dP_max",
              "fine_dF_max", "prod_err_max"):
        worst[k] = max(worst.get(k, 0.0), rec[k])
print("WORST", json.dumps(worst))
