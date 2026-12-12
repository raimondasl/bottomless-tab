"""Oracle diagnostics on the admitted cards (F6): posterior sd, error estimates, panels used, warnings,
plus a PIT KS test with z_true as a breakpoint (independent rows from oracle_g0's).

usage: diag.py <n_rows> <out.json> [ids]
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


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    ids = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(p.stem for p in (ROOT / "instances").glob("*.json"))
    res = {}
    for iid in ids:
        inst = Instance.from_card(json.loads((ROOT / "instances" / f"{iid}.json").read_text()))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "diag", iid))
        o = Oracle(inst)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            mom = o.posterior(s.X, moments=True)
            pit = o.posterior(s.X, breaks=s.Z[:, inst.target][:, None])
            P, perr = o.class_probs(s.X)
        sd = np.sqrt(mom.var)
        u = pit.cdf[:, 0]
        ks = stats.kstest(u, "uniform")
        res[iid] = {"post_sd_min": float(sd.min()), "post_sd_median": float(np.median(sd)),
                    "moments_err_max": float(mom.err.max()), "pit_err_max": float(pit.err.max()),
                    "class_err_max": float(perr.max()),
                    "panels_moments": {int(k): int(v) for k, v in zip(*np.unique(mom.panels, return_counts=True))},
                    "panels_pit": {int(k): int(v) for k, v in zip(*np.unique(pit.panels, return_counts=True))},
                    "warnings": [str(x.message) for x in w],
                    "pit_ks_p": float(ks.pvalue), "pit_mean_z": float((u.mean() - 0.5) / np.sqrt(1 / 12 / n))}
        print(json.dumps({iid: res[iid]}), flush=True)
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
