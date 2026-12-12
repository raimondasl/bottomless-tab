"""hidden_bump and precision_floor rows against the round-1 oracle (607a198): regressions or pre-existing?"""
import sys, os, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "old"))
from hidden_bump import make, truth
import precision_floor as pf
import oracle_r1
for N in (30, 48):
    inst, x, g = make(N, 9.005, 9.055)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = oracle_r1.Oracle(inst).class_probs(x)
    T, _ = truth(N, g, 9.005, 9.055, inst.thresholds)
    print(f"round-1, hidden bump N={N}: P={P[0]} err={err[0]:.1e} warnings={len(wl)} truth={T} |dP|={np.abs(P[0]-T).max():.2e}")
for MU, S, offs in ((1e8, 1e-6, (3e-7,)), (1e14, 1.0, (0.3,))):
    inst = pf.make(MU, S, offs)
    rng = np.random.default_rng(1)
    zs = MU + S * rng.standard_normal(8); xc = rng.standard_normal(8)
    X = np.column_stack([np.zeros(8), xc])
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = oracle_r1.Oracle(inst).class_probs(X)
    T = np.array([pf.truth(inst, MU, S, xc[i], 0.0, 1.0) for i in range(8)])
    print(f"round-1, precision floor MU={MU:g} S={S:g}: max|dP|={np.abs(P-T).max():.2e} max err={err.max():.1e} warnings={len(wl)}")
