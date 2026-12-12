"""How wide is the silent region? Sweep D2 around the tuned value and delta, D1 = 3000 (Gaussian target)."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_prior_mode import run
cnt = {}
for delta in (4.0, 6.0, 7.0):
    for D2 in 2836.5057 + np.linspace(-30.0, 30.0, 13):
        P, T, err, w = run(3000.0, float(D2), delta=delta, thr=1000.0)
        d = abs(P[0] - T[0])
        tag = "SILENT" if d > 1e-8 and err <= 1e-8 else ("flagged" if err > 1e-8 else "ok")
        cnt[tag] = cnt.get(tag, 0) + 1
        print(f"delta={delta} D2={D2:.2f} P0={P[0]:.8f} T0={T[0]:.8f} |dP|={d:.2e} err={err:.2e} {tag}", flush=True)
print(cnt)
