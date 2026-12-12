import os, sys, json, numpy as np, math
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
from scipy.special import ndtri_exp, log_ndtr
from bottomless.oracle import Oracle, _LogPost, QuadConfig
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng
inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", "pool-035.json"))))
S = inst.sample(3, drng(PUBLIC_TEST_KEY, "adv", "mix", "035"))
print("ndtri_exp", [ndtri_exp(y) for y in (-1e3, -1e6, -1e9, -1e12, -1e15, -1e18)])
o = Oracle(inst)
def cm(z, c, zt):
    node = inst.nodes[c]; P = z[node.parents].copy(); P[node.parents.index(inst.target)] = zt
    return float(node.mechanism(P[None, :])[0])
for z16 in (1e4, 1e5, 1e6, 1e7, 1e8):
    z = S.Z[0].copy(); z[16] = z16; z[24] = cm(z, 24, z[inst.target])
    X = inst.observe(z[None, :]); lp = _LogPost(inst, inst.latents_from_features(X))
    # replicate the first acceptance pass at the densest grid
    half = np.array([12 * inst.nodes[inst.target].noise.sd])
    for G in (401, 401 * 64):
        zz, vals = o._scan(lp, lp.mu, half, G)
        mx = vals.max(axis=1); step = 2 * half / (G - 1)
        need = o._half_needed(lp, mx + np.log(step))
        print(f"z16={z16:g} G={G} mx={mx[0]:.4g} need={need[0]:.4g} half={half[0]:.3g} log_cmax={lp.log_cmax:.3g}")
    try:
        P, err = o.class_probs(X); print("   P", P[0], "err", err[0])
    except Exception as e:
        print("   raised", type(e).__name__, e)
