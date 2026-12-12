"""F6: reproduce the 2.2e-12 error estimate on public-key regime instances with Laplace targets, and compare
the worst-estimate rows with the reference oracle."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "tests"))  # repo tests/
from reference_oracle import ReferenceOracle  # noqa: E402

from bottomless.families import FAMILIES  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

for iid in ("audit-regime-00", "audit-regime-05"):
    inst = FAMILIES["regime"]["module"].make_instance(PUBLIC_TEST_KEY, iid)
    s = inst.sample(20000, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "regime05", iid))
    P, err = Oracle(inst).class_probs(s.X)
    top = np.argsort(-err)[:20]
    ref = ReferenceOracle(inst).quadrature(s.X[top], cdf_points=np.repeat(np.asarray(inst.thresholds)[None, :], 20, 0))
    print(iid, "target noise", inst.nodes[inst.target].noise.family, f"err max {err.max():.2e}",
          f"rows err>1e-13: {(err > 1e-13).sum()}", f"max |P - ref| on the 20 worst-estimate rows: {np.abs(P[top] - ref['P']).max():.2e}")
