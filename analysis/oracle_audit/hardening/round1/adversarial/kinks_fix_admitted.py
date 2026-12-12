"""The trial kink fix on admitted cards with Laplace children: same kinks and P as production on 2,000 SCM rows."""
import json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
import bottomless.oracle as O
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "kinks_fix_trial.py")).read().split("for patched in")[0]
exec(src)
orig = O._LogPost.kinks
for iid in ("pool-003", "pool-007", "pool-013"):
    inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{iid}.json"))))
    X = inst.sample(2000, drng(PUBLIC_TEST_KEY, "adv", "kfix", iid)).X
    out = []
    for f in (orig, kinks_fixed):
        O._LogPost.kinks = f
        lp = O._LogPost(inst, inst.latents_from_features(X)); o = O.Oracle(inst)
        lo, hi, m, _ = o._locate(lp); k, fl = lp.kinks(lo, hi, o.cfg)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); P, err = o.class_probs(X)
        out.append((np.sort(np.nan_to_num(k, nan=np.inf), axis=1), fl, P, err))
    O._LogPost.kinks = orig
    print(iid, "kinks identical:", np.array_equal(out[0][0], out[1][0]), "flags identical:", np.array_equal(out[0][1], out[1][1]),
          "P identical:", np.array_equal(out[0][2], out[1][2]), f"max|dP| {np.abs(out[0][2]-out[1][2]).max():.1e}")
