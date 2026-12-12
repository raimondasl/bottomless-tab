"""pool-035: very sharp posteriors (child 24 slope grows with z16) pinned at threshold + k * width, where the
class probability is non-trivial; production vs brute force (and the Gaussian approximation)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import norm
inst = cards()["pool-035"]; t = inst.target; thr = inst.thresholds[0]
r = derive_rng(PUBLIC_TEST_KEY, "audit", "sharp-thr", "pool-035")
node = inst.nodes[24]
worst = 0.0
for val in (30.0, 300.0, 3e3, 1e4, 3e4, 1e5):
    for rep in range(2):
        Z1, eps = simulate(inst, 1, r)
        # keep z16 = val, put the prior centre near the threshold by choosing z_y's parents as sampled, then
        # pin the child: child 24 value consistent with z = thr + k * width (no child noise)
        Z2, _ = simulate(inst, 1, r, override={16: val}, eps=eps)
        slope = abs(node.mechanism.scale * (node.mechanism._arrays["w"][2] + node.mechanism._pairs[0][2] * val))
        width = node.noise.sd / slope
        for k in (-2.0, -0.5, 0.0, 0.5, 2.0):
            Z3 = Z2[0].copy()
            Z3[24] = child_value(inst, Z3, 24, thr + k * width)
            X = inst.observe(Z3[None, :])
            Zr = inst.latents_from_features(X)
            mu = float(inst.nodes[t].mean(Zr)[0])
            try:
                P, err, w = run_production(inst, X); ps = f"{P[0,1]:.10f} err={err[0]:.0e} warn={len(w)}"
            except Exception as e:
                P = None; ps = f"EXC {type(e).__name__}"
            Pb, info = brute_row(inst, Zr[0])
            bs = "-" if Pb is None else f"{Pb[1]:.10f} (bf err {info['brute_err']:.0e})"
            d = np.nan if (P is None or Pb is None) else abs(P[0, 1] - Pb[1])
            if np.isfinite(d): worst = max(worst, d)
            print(f"z16={val:8.0e} mu-thr={mu - thr:10.3g} width={width:.1e} k={k:+.1f}: prod P1={ps} | brute P1={bs} | |dP|={d:.1e}", flush=True)
print("worst |dP|", worst)
