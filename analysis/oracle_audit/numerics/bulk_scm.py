"""Bulk check on SCM-sampled rows: production vs reference QUADPACK on N rows per card, plus production's
own err and the coarse-scan statistics (grid step vs posterior width; hull width; rows needing doubling).
usage: uv run python bulk_scm.py N iid [iid ...]
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
from bottomless.oracle import _LogPost  # noqa: E402
from reference_oracle import ReferenceOracle  # noqa: E402


def main():
    N = int(sys.argv[1])
    C = cards()
    for iid in sys.argv[2:]:
        t0 = time.time()
        inst = C[iid]
        s = inst.sample(N, derive_rng(PUBLIC_TEST_KEY, "audit", "bulk", iid))
        P, err, w = run_production(inst, s.X)
        ref = ReferenceOracle(inst)
        q = ref.quadrature(s.X)
        d = np.abs(P - q["P"]).max(axis=1)
        orc = Oracle(inst)
        lp = _LogPost(inst, inst.latents_from_features(s.X))
        lo, hi, m = orc._locate(lp)
        # posterior sd from the reference grid is not returned; use production moments instead
        mean, var, _ = orc.moments(s.X)
        sd = np.sqrt(var)
        L = orc.cfg.laplace_window_sd if inst.nodes[inst.target].noise.family == "laplace" else orc.cfg.window_sd
        step0 = 2 * L * inst.nodes[inst.target].noise.sd / (orc.cfg.coarse_points - 1)
        far = np.abs(mean - lp.mu) / inst.nodes[inst.target].noise.sd
        print(f"{iid} N={N} max|prod-ref|={d.max():.2e} mean={d.mean():.1e} max prod err={err.max():.2e} warnings={len(w)}"
              f" ref max rel_err={np.max(q['rel_err']):.1e} | post sd min={sd.min():.3f} coarse step={step0:.3f}"
              f" hull/sd min={np.min((hi - lo) / sd):.1f} max={np.max((hi - lo) / sd):.1f}"
              f" max |E[z|x]-mu|/prior_sd={far.max():.1f}  {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
