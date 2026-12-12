"""pool-035 with z16 huge, resimulated consistently (descendants of node 16 recomputed with the same noise draws):
child 24's slope in z_y explodes, everything else is an ordinary SCM row. Alone and inside 511 normal rows."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics"))
from batch_mix import card, report, run, child_mean
from common import simulate, brute_row
import numpy as np
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng
inst = card("pool-035")
print("children of node 16:", inst.children(16), "target children:", inst.children(inst.target), "target parents:", inst.nodes[inst.target].parents)
S = inst.sample(511, drng(PUBLIC_TEST_KEY, "adv", "mix", "035"))
r = drng(PUBLIC_TEST_KEY, "adv", "mix2", "035")
Z1, eps = simulate(inst, 1, r)
for z16 in (1e4, 1e6, 1e8, 1e12, 1e17):
    Z2, _ = simulate(inst, 1, r, override={16: z16}, eps=eps)
    x = inst.observe(Z2)[0]
    report(f"pool-035 consistent z16={z16:g}", inst, S.X, x)
    P, err, w, _ = run(inst, x[None, :])
    if P is not None and z16 <= 1e4:
        Pb, info = brute_row(inst, inst.latents_from_features(x[None, :])[0])
        print("    brute:", Pb, None if Pb is None else f"|dP|={np.abs(Pb - P[0]).max():.1e}", "" if Pb is not None else info)
