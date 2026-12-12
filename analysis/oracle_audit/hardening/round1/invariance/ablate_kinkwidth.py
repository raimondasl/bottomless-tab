"""Laplace-child cards: is the leftover dP (new with old offset vs old) only the number of empty NaN->lo kink panels?
Old kinks() returns 16 columns per Laplace child; new returns max(roots per row, 1). Trim old to the new width."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))  # round1/: oracle_old
from threadpoolctl import threadpool_limits
import oracle_old as O, oracle_new_offm as M
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
orig = O._LogPost.kinks
def trimmed(self, lo, hi, grid=1025, max_per_child=16):
    out = orig(self, lo, hi, grid, max_per_child)
    if out is None:
        return None
    blocks = [out[:, i:i + max_per_child] for i in range(0, out.shape[1], max_per_child)]
    return np.concatenate([b[:, :max(int((~np.isnan(b)).sum(axis=1).max()), 1)] for b in blocks], axis=1)
O._LogPost.kinks = trimmed
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
with threadpool_limits(1):
    for iid in ("pool-003", "pool-007", "pool-013"):
        inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", iid + ".json"))))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-hardening-verify", "invariance", inst.instance_id))
        Po, _ = O.Oracle(inst).class_probs(s.X)
        Pm, _ = M.Oracle(inst).class_probs(s.X)
        po = O.Oracle(inst).posterior(s.X, breaks=s.Z[:, inst.target][:, None])
        pm = M.Oracle(inst).posterior(s.X, breaks=s.Z[:, inst.target][:, None])
        print(iid, "laplace children", sum(inst.nodes[c].noise.family == "laplace" for c in inst.children(inst.target)),
              "| class P bit-identical", bool(np.array_equal(Po, Pm)), float(np.abs(Po - Pm).max()),
              "| pit cdf bit-identical", bool(np.array_equal(po.cdf, pm.cdf)), "log_norm", bool(np.array_equal(po.log_norm, pm.log_norm)), flush=True)
