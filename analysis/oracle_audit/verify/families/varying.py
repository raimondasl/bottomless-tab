"""F4: Mechanism.varying (the oracle's path) vs Mechanism.__call__ on the full input (the sampler's path),
for every child of the target in every admitted card, on 2000 rows x 2001 z values in mu +- 8.
Also: pool-035 child 24 slope a + q*G range and its sign changes."""
import json
from pathlib import Path

import numpy as np

from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

ROOT = Path(__file__).resolve().parents[4]  # repo root
worst = 0.0
for p in sorted((ROOT / "instances").glob("*.json")):
    inst = Instance.from_card(json.loads(p.read_text()))
    t = inst.target
    s = inst.sample(2000, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "varying", inst.instance_id))
    zg = s.Z[:, t][:, None] + np.linspace(-8, 8, 2001)[None, :]
    for c in inst.children(t):
        nd = inst.nodes[c]
        j = nd.parents.index(t)
        fixed = s.Z[:, nd.parents].copy()
        fixed[:, j] = 0.0
        v = nd.mechanism.varying(fixed, j, zg)
        P = np.repeat(s.Z[:, nd.parents][:, None, :], zg.shape[1], axis=1)
        P[:, :, j] = zg
        full = nd.mechanism(P)
        d = float(np.max(np.abs(v - full)) / max(1.0, np.max(np.abs(full))))
        worst = max(worst, d)
        print(inst.instance_id, c, nd.mechanism.kind, f"max rel diff {d:.2e}")
print("worst", worst)

inst = Instance.from_card(json.loads((ROOT / "instances" / "pool-035.json").read_text()))
m = inst.nodes[24].mechanism
print("pool-035 child 24 parents", inst.nodes[24].parents, "pairs", m._pairs, "w", m._arrays["w"].tolist(), "scale", m.scale)
S = inst.sample(1_000_000, rng(PUBLIC_TEST_KEY, "audit", "verify-families", "g35"))
G = S.Z[:, 16]
slope = m.scale * (m._arrays["w"][2] + m._pairs[0][2] * G)
print(f"G range [{G.min():.3f}, {G.max():.3f}]  slope range [{slope.min():.4f}, {slope.max():.4f}]  "
      f"|slope| max {np.abs(slope).max():.4f}  first 50k |slope| max {np.abs(slope[:50000]).max():.4f}  "
      f"frac slope>0 {np.mean(slope > 0):.4f}  sd/max {inst.nodes[24].noise.sd / np.abs(slope).max():.3f}")
