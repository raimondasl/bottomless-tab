"""New oracle with the old exp offset (off = m) vs the old oracle: is the offset the only source of dP on SCM rows?"""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))  # round1/: oracle_old
from threadpoolctl import threadpool_limits
import oracle_old as O, oracle_new_offm as M
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
with threadpool_limits(1):
    for f in sorted(glob.glob(os.path.join(REPO, "instances", "*.json"))):
        inst = Instance.from_card(json.load(open(f)))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-hardening-verify", "invariance", inst.instance_id))
        Po, eo = O.Oracle(inst).class_probs(s.X)
        Pm, em = M.Oracle(inst).class_probs(s.X)
        po = O.Oracle(inst).posterior(s.X, breaks=s.Z[:, inst.target][:, None])
        pm = M.Oracle(inst).posterior(s.X, breaks=s.Z[:, inst.target][:, None])
        print(inst.instance_id, "class: bit-identical P", bool(np.array_equal(Po, Pm)), "max|dP|", float(np.abs(Po - Pm).max()),
              "| pit: bit-identical cdf", bool(np.array_equal(po.cdf, pm.cdf)), "log_norm", bool(np.array_equal(po.log_norm, pm.log_norm)),
              "| err new>=old everywhere", bool(np.all(em >= eo)), "err differ rows", int(np.sum(em != eo)), flush=True)
