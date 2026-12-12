"""Verifier for DER-4: the sharpness floor on admitted cards.

Per child c of the target: ratio sd(eps_c) / slope where slope is
 (a) the generator's statistic (_max_slope, finite differences) on 200k fresh rows,
 (b) the max over fresh rows' co-parents of the analytic sup over z_y of |df_c/dz_y| (z_y unrestricted),
 (c) a global analytic bound over ALL inputs where finite (linear: exact; tanh/threshold: |w_j| scale (x 1/4 for
     sigmoid); mlp: scale sum_u |v_u W_ju|; product: unbounded if any pair couples z_y with a co-parent or itself).
Also: does Instance.validate / from_card check anything of this kind? (grep result printed by the caller.)
Plus the smallest posterior sd over 20k rows per card (DER-4 evidence).
"""
import glob
import json
import os

import numpy as np

from bottomless.families._common import _max_slope
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

out = {}
for path in sorted(glob.glob("instances/*.json")):
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    t = inst.target
    s = inst.sample(200_000, rng(PUBLIC_TEST_KEY, "audit", "verify-derivation-sharp", iid))
    recs = []
    for c in inst.children(t):
        node = inst.nodes[c]
        m = node.mechanism
        j = node.parents.index(t)
        P = s.Z[:, node.parents]
        a = node.noise.sd / _max_slope(m, P, j)
        # (b) sup over z_y on a wide grid for each of 2000 co-parent rows
        Pp = P[:2000]
        zg = np.linspace(-12, 12, 4801)[None, :].repeat(Pp.shape[0], 0)
        f = m.varying(Pp, j, zg)
        sl = np.abs(np.diff(f, axis=1) / np.diff(zg, axis=1)).max()
        b = node.noise.sd / sl
        A = m._arrays
        if m.kind == "linear":
            g = abs(m.scale * A["w"][j])
        elif m.kind == "tanh":
            g = abs(m.scale * A["w"][j])
        elif m.kind == "threshold":
            g = abs(m.scale * A["w"][j]) / 4
        elif m.kind == "mlp":
            g = abs(m.scale) * np.sum(np.abs(A["v"] * A["W"][j]))
        else:
            coupled = any(i == j or k == j for i, k, q in m._pairs)
            g = np.inf if coupled else abs(m.scale * A["w"][j])
        cbound = node.noise.sd / g if g > 0 else np.inf
        recs.append({"child": c, "kind": m.kind, "noise": node.noise.family,
                     "ratio_generator_stat_200k": round(float(a), 4),
                     "ratio_sup_over_zy": round(float(b), 4), "ratio_global_bound": float(cbound)})
    P2 = Oracle(inst).moments(s.X[:20000])
    out[iid] = {"children": recs, "min_posterior_sd_20k": float(np.sqrt(P2[1].min())),
                "max_err": float(P2[2].max())}
    print(iid, json.dumps(out[iid]), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "v4_sharp.json"), "w"), indent=1)
