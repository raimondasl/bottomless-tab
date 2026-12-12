"""How close admitted SCM rows come to leaving the fast path of the working-tree oracle (r3).

Recomputes, for every row that reaches Oracle._fast_path, the three conditions as ratios to their limits:
  a = max(largest child variation, prior rise) / cell_nats
  b = (sum of child variations + prior rise) / cell_sum_nats          (new in round 2-b)
  c = rss residual change per uniform panel / panel_tv                 (prior included since round 2-b)
A row stays on the fast path iff all three are <= 1. Cross-checked against the real _fast_path output.

usage: uv run python margins.py N CARD [CARD ...]     appends JSON lines to margins.jsonl
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)

from threadpoolctl import threadpool_limits  # noqa: E402

import bottomless.oracle as N  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

ACC = []
orig = N.Oracle._fast_path


def spy(self, lp, half, step, lo, hi, m):
    fast = orig(self, lp, half, step, lo, hi, m)
    cfg = self.cfg
    r = lp.mu.shape[0]
    R = np.sqrt(2.0 * (np.maximum(lp.lmax - m, 0.0) + cfg.drop_nats))
    var, total = np.zeros(r), np.zeros(r)
    d = 0.5 * step / lp.prior.scale
    rise = d if lp.prior.family == "laplace" else 0.5 * d * d
    rho_sq = (step / lp.prior.scale) ** 2
    prior_sq = rho_sq.copy()
    for mech, fixed, j, _, nz in lp.children:
        rho = N._slope_bound(mech, fixed, j, lp.mu - half, lp.mu + half) * step / nz.scale
        s = nz.scale
        v = N._variation(nz, (R + rho) * s, (R + rho) * s, rho * s)
        var, total, rho_sq = np.maximum(var, v), total + v, rho_sq + rho * rho
    a = np.maximum(var, rise) / cfg.cell_nats
    b = (total + rise) / cfg.cell_sum_nats
    c = np.sqrt(rho_sq) * (hi - lo) / step / (cfg.panel_tv * cfg.panels)
    c_noprior = np.sqrt(rho_sq - prior_sq) * (hi - lo) / step / (cfg.panel_tv * cfg.panels)
    mine = (a <= 1) & (b <= 1) & (c <= 1)
    assert np.array_equal(mine, fast), "recomputed fast path differs from the oracle's"
    ACC.append((a, b, c, c_noprior, fast))
    return fast


N.Oracle._fast_path = spy


def main():
    n = int(sys.argv[1])
    for card_id in sys.argv[2:]:
        ACC.clear()
        inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{card_id}.json"))))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-r2-verify-b", "invariance", f"n{n}", inst.instance_id))
        with threadpool_limits(1):
            N.Oracle(inst).class_probs(s.X, strict=True)
        a, b, c, c0, fast = (np.concatenate([x[i] for x in ACC]) for i in range(5))
        out = {"card": card_id, "n": n, "rows": int(a.size), "off_fast": int(np.sum(~fast)),
               "max_a_cell": float(a.max()), "max_b_sum": float(b.max()), "max_c_panel": float(c.max()),
               "max_c_panel_without_prior": float(c0.max()),
               "q999_a": float(np.quantile(a, 0.999)), "q999_b": float(np.quantile(b, 0.999)),
               "q999_c": float(np.quantile(c, 0.999)),
               "max_any": float(np.max(np.maximum(np.maximum(a, b), c))),
               "binding": ["a_cell", "b_sum", "c_panel"][int(np.argmax([a.max(), b.max(), c.max()]))]}
        line = json.dumps(out)
        print(line, flush=True)
        with open(os.path.join(HERE, "margins.jsonl"), "a") as fh:
            fh.write(line + "\n")


if __name__ == "__main__":
    main()
