"""pool-035 child 24 slope = scale*(w_j + q*z16): push z16 (consistent resimulation) to make the posterior
arbitrarily sharp and exercise the coarse-scan 'stuck' acceptance and the exp(vals - m) offset."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from bottomless.oracle import _LogPost
from reference_oracle import ReferenceOracle
inst = cards()["pool-035"]; t = inst.target
r = derive_rng(PUBLIC_TEST_KEY, "audit", "stuck", "pool-035")
ref = ReferenceOracle(inst)
for val in (1e2, 1e3, 3e3, 1e4, 3e4, 1e5, 1e6, -1e4, -1e5, -1e6):
    for rep in range(3):
        Z1, eps = simulate(inst, 1, r)
        Z2, _ = simulate(inst, 1, r, override={16: val}, eps=eps)
        X = inst.observe(Z2)
        if not np.all(np.isfinite(X)):
            print(val, "non-finite X"); continue
        Zr = inst.latents_from_features(X)
        node = inst.nodes[24]
        slope = abs(node.mechanism.scale * (node.mechanism._arrays["w"][2] + node.mechanism._pairs[0][2] * Zr[0, 16]))
        width = node.noise.sd / slope
        try:
            P, err, w = run_production(inst, X)
            prod = f"P1={P[0,1]:.12f} err={err[0]:.1e} warn={len(w)}"
        except Exception as e:
            P = None; prod = f"EXC {type(e).__name__}: {str(e)[:50]}"
        try:
            q = ref.quadrature(X); rs = f"{q['P'][0,1]:.12f}"; Pr = q["P"][0]
        except Exception as e:
            rs = f"EXC {type(e).__name__}"; Pr = None
        Pb, info = brute_row(inst, Zr[0])
        bs = "-" if Pb is None else f"{Pb[1]:.12f}"
        d = "" if (P is None or Pb is None) else f"|p-b|={abs(P[0,1]-Pb[1]):.1e}"
        d2 = "" if (P is None or Pr is None) else f"|p-r|={abs(P[0,1]-Pr[1]):.1e}"
        print(f"z16={val:9.0e} mu={float(inst.nodes[t].mean(Zr)[0]):11.4g} child-24 width={width:.1e}: prod {prod} | ref {rs} | brute {bs} {d} {d2}", flush=True)
