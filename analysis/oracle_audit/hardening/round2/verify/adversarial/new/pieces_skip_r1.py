"""The pieces_skip card against the round-1 oracle (git 607a198, scratch copy): is the H >= 78 silent row a round-2
regression?"""
import sys, os, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "old"))
from pieces_skip import make, truth
import oracle_r1
for H in (5, 78, 100):
    inst, x, c = make(H, 0.3, 0.012, 0.006)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = oracle_r1.Oracle(inst).class_probs(x)
    T = truth(inst, x, c, 1e6, 0.3)
    print(f"round-1 oracle, H={H}: P={P[0]} err={err[0]:.1e} warnings={len(wl)} truth={T} |dP|={np.abs(P[0]-T).max():.2e}")
