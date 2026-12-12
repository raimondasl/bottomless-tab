"""Diagnose a sharp_fuzz under-reported row: card, row, production internals (fast path or not, zones, kinks, panels),
production at finer settings, and the truth at higher resolution. Usage: sfuzz_diag.py seed row"""
import sys
import os
import warnings

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sharp_fuzz as sf  # noqa: E402

import bottomless.oracle as O  # noqa: E402

seed, row = int(sys.argv[1]), int(sys.argv[2])
inst, r = sf.rcard(seed)
Z = sf.rows_for(inst, r)
X = inst.observe(Z)
z = Z[row]
print("target noise", inst.nodes[2].noise, "mu", sf.Row(inst, z).mu, "thresholds", inst.thresholds)
for c in range(3, inst.d):
    m = inst.nodes[c].mechanism
    cs, ws = sf.unit_centres(m, z)
    print(f"child {c}: {m.kind} noise {inst.nodes[c].noise} value {z[c]:.6g}; unit centres {np.round(cs, 6).tolist()} |W| {ws.tolist()}"
          f" params {({k: np.round(np.asarray(v, float), 4).tolist() for k, v in m.params.items() if k != 'pairs'})} scale {m.scale}")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P, err = O.Oracle(inst).class_probs(X[row:row + 1])
T = sf.truth(inst, z)
print("production", P[0], "err", err[0], "truth", T, "|dP|", np.abs(P[0] - T).max())
o = O.Oracle(inst)
lp = O._LogPost(inst, inst.latents_from_features(X[row:row + 1]))
lo, hi, m, info = o._locate(lp)
print(f"[lo,hi]=[{lo[0]:.6f},{hi[0]:.6f}] m={m[0]:.3f} refined edges {info['refined'][0].size} flagged {info['flagged'][0]}")
kr, kz, kf = lp.kinks(np.array([0]), lo, hi, o.cfg)
ur, uz, uf = lp.zones(np.array([0]), lo, hi, m, o.cfg)
print(f"kinks {np.round(kz, 8).tolist()[:12]} flag {kf[0]}; zone edges {uz.size} flag {uf[0]}")
for name, cfg in (("panels=256", O.QuadConfig(panels=256)), ("cell_nats=0.1,panel_tv=0.5", O.QuadConfig(cell_nats=0.1, panel_tv=0.5)),
                  ("unit_width=0.5,unit_nats=1e-16", O.QuadConfig(unit_width=0.5, unit_nats=1e-16)),
                  ("tol=1e-14,max_panels=8192", O.QuadConfig(tol=1e-14, max_panels=8192))):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P2, e2 = O.Oracle(inst, cfg).class_probs(X[row:row + 1])
    print(f"  {name}: P={P2[0]} err={e2[0]:.1e} |dP| vs truth {np.abs(P2[0] - T).max():.1e}")
