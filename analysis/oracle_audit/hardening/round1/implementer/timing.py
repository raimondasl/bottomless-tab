"""Single-threaded oracle timing + outputs on the 12 admitted cards (5,000 SCM rows each, public test key).
usage: timing.py <tag> [module]   module = 'orig' to time the saved HEAD copy (b3782e1, loaded from git)."""
import glob, json, sys, time, importlib.util, os
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
from threadpoolctl import threadpool_limits
tag = sys.argv[1]
H = os.path.dirname(os.path.abspath(__file__))
if len(sys.argv) > 2 and sys.argv[2] == "orig":
    sys.path.insert(0, os.path.dirname(H)); import gitsrc  # the saved HEAD copy oracle_orig.py was bottomless/oracle.py at b3782e1
    mod = gitsrc.load_module("bottomless.oracle_orig", gitsrc.OLD, "bottomless/oracle.py")
    Oracle = mod.Oracle
else:
    from bottomless.oracle import Oracle
n = 5000
reps = int(os.environ.get("REPS", "3"))
out = {}
with threadpool_limits(1):
    for f in sorted(glob.glob(os.path.join(REPO, "instances", "*.json"))):
        inst = Instance.from_card(json.load(open(f)))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "harden-timing", inst.instance_id))
        ts = []
        for _ in range(reps):
            t0 = time.process_time(); P, err = Oracle(inst).class_probs(s.X); ts.append(time.process_time() - t0)
        out[inst.instance_id] = (P, err)
        print(f"{tag} {inst.instance_id}: min {min(ts):.3f}s  all {[round(t,3) for t in ts]}  ms/row {1e3*min(ts)/n:.3f}  errmax {err.max():.1e}", flush=True)
np.savez(os.path.join(H, f"out_{tag}.npz"), **{k + "_P": v[0] for k, v in out.items()}, **{k + "_err": v[1] for k, v in out.items()})
