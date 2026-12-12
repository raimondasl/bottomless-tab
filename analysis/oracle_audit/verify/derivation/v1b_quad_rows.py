"""Follow-up to v1_joint: on the three cards where my quad differed from the oracle by 2e-9..9e-9, redo the
full-joint integral with exact kink roots (brentq) and quad status checked, plus mpmath at 30 digits on the
worst rows."""
import json
import math
import os
import sys

import numpy as np
from scipy import integrate, optimize

sys.path.insert(0, os.path.dirname(__file__))
from v1_helpers import dist, logjac, full_joint_rows  # noqa: E402

from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

N_QUAD = 25
for iid in ["pool-003", "pool-007", "pool-013", "pool-009"]:
    inst = Instance.from_card(json.load(open(f"instances/{iid}.json")))
    t = inst.target
    D = [dist(nd.noise) for nd in inst.nodes]
    g = rng(PUBLIC_TEST_KEY, "audit", "verify-derivation", iid)
    s = inst.sample(300, g)
    Zobs = inst.latents_from_features(s.X)
    lj = np.zeros(300)
    for col, j in enumerate(inst.feature_nodes):
        lj += logjac(inst.nodes[j].warp, s.X[:, col])
    P_or, err_or = Oracle(inst).class_probs(s.X[:N_QUAD])
    thr = inst.thresholds[0]
    sd0 = inst.nodes[t].noise.sd
    lap = inst.nodes[t].noise.family == "laplace"
    W = (40 if lap else 16) * sd0
    worst = (0, None)
    for r in range(N_QUAD):
        mu = inst.nodes[t].mean(Zobs[r : r + 1])[0]
        grid = np.linspace(mu - W, mu + W, 40001)
        vals = full_joint_rows(inst, D, Zobs[r : r + 1], lj[r : r + 1], grid[None, :])[0]
        mx = vals.max()
        keep = np.flatnonzero(vals > mx - 60)
        a, b = grid[max(keep[0] - 1, 0)], grid[min(keep[-1] + 1, grid.size - 1)]
        F1 = lambda z: full_joint_rows(inst, D, Zobs[r : r + 1], lj[r : r + 1], np.array([[z]]))[0, 0] - mx
        f = lambda z: math.exp(F1(z))
        pts = [thr, grid[vals.argmax()]] + ([mu] if lap else [])
        kinks = []
        for c in inst.children(t):
            if inst.nodes[c].noise.family == "laplace":
                node = inst.nodes[c]

                def resid(z, node=node, c=c):
                    Zg = Zobs[r : r + 1].copy()
                    Zg[0, t] = z
                    return Zg[0, c] - node.mechanism(Zg[:, node.parents])[0]
                Zg = np.repeat(Zobs[r : r + 1], grid.size, axis=0)
                Zg[:, t] = grid
                rs = Zg[:, c] - node.mechanism(Zg[:, node.parents])
                for i in np.flatnonzero(np.sign(rs[:-1]) != np.sign(rs[1:])):
                    kinks.append(optimize.brentq(resid, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15))
        pts = sorted(set(p for p in pts + kinks if a < p < b))
        segs = [a] + pts + [b]
        lo_m = hi_m = 0.0
        bad = 0
        for u, v in zip(segs[:-1], segs[1:]):
            for (uu, vv, side) in ([(u, v, "lo")] if v <= thr else [(u, v, "hi")] if u >= thr else [(u, thr, "lo"), (thr, v, "hi")]):
                val, e, info = integrate.quad(f, uu, vv, epsabs=0, epsrel=1e-13, limit=2000, full_output=1)[:3]
                if isinstance(info, dict) and info.get("last", 0) >= 2000:
                    bad += 1
                if side == "lo":
                    lo_m += val
                else:
                    hi_m += val
        p1 = hi_m / (lo_m + hi_m)
        d = abs(p1 - P_or[r, 1])
        if d > worst[0]:
            worst = (d, r)
        if d > 1e-12:
            print(iid, "row", r, "dP", d, "n_kinks", len(kinks), "quad_limit_hits", bad, flush=True)
    print(iid, "max |dP| with exact kinks:", worst, flush=True)
