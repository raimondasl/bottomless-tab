"""nan_floor rows against the round-1 oracle (607a198): does a +-1.7e308 coparent kill the batch there too?"""
import json, sys, os, warnings
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "old"))
import oracle_r1
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng
inst = Instance.from_card(json.load(open(os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", "..")), "instances", "pool-035.json"))))
S = inst.sample(32, drng(PUBLIC_TEST_KEY, "r2verify", "nan", "pool-035"))
for v in (1.7e308, -1.7e308, 1e308):
    X = S.X.copy(); X[0, 6] = v
    with warnings.catch_warnings(record=True) as wl, np.errstate(all="ignore"):
        warnings.simplefilter("always")
        try:
            P, e = oracle_r1.Oracle(inst).class_probs(X)
            print(f"round-1, pool-035 col 6 = {v:g}: returned; bad row P={P[0]} err={e[0]:.1e}; normal rows max err {e[1:].max():.1e}")
        except Exception as ex:  # noqa
            print(f"round-1, pool-035 col 6 = {v:g}: RAISED {type(ex).__name__}: {str(ex)[:80]}")
