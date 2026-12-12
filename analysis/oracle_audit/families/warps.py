"""Warp range, overflow margin and inversion error on the admitted cards (read-only)."""
import json, glob, sys, math
import numpy as np
from bottomless.scm import Instance
from bottomless.seeds import rng, PUBLIC_TEST_KEY

N = int(sys.argv[1]); CH = 250_000
res = {}
for path in sorted(glob.glob("instances/*.json")):
    inst = Instance.from_card(json.load(open(path)))
    t = inst.target
    g = rng(PUBLIC_TEST_KEY, "audit", "families", "warps", inst.instance_id)
    zmin = np.full(inst.d, np.inf); zmax = np.full(inst.d, -np.inf)
    xabs_max = np.zeros(inst.d); xabs_min = np.full(inst.d, np.inf)
    inv_err = np.zeros(inst.d); inv_rel = np.zeros(inst.d)
    done = 0
    while done < N:
        n = min(CH, N - done)
        s = inst.sample(n, g)
        Zr = inst.latents_from_features(s.X)
        for col, j in enumerate(inst.feature_nodes):
            z = s.Z[:, j]; x = s.X[:, col]
            zmin[j] = min(zmin[j], z.min()); zmax[j] = max(zmax[j], z.max())
            xabs_max[j] = max(xabs_max[j], np.abs(x).max()); xabs_min[j] = min(xabs_min[j], np.abs(x).min())
            e = np.abs(Zr[:, j] - z)
            inv_err[j] = max(inv_err[j], e.max())
        done += n
    worst = {}
    for j, nd in enumerate(inst.nodes):
        if j == t: continue
        w = nd.warp
        # overflow margin: largest |a z| reached vs the 709 (exp) / 710 (sinh) limit; underflow for exp at a z < -745
        az = max(abs(w.a * zmin[j]), abs(w.a * zmax[j])) if w.kind in ("exp", "sinh") else None
        worst[j] = dict(kind=w.kind, a=w.a, noise=nd.noise.family, zmin=zmin[j], zmax=zmax[j],
                        xabsmax=xabs_max[j], xabsmin=xabs_min[j], max_abs_az=az, inv_err=inv_err[j])
    exp_nodes = [v for v in worst.values() if v["kind"] in ("exp", "sinh")]
    print(inst.instance_id, inst.family,
          "max|z| %.2f" % max(max(abs(v["zmin"]), abs(v["zmax"])) for v in worst.values()),
          "max |a z| exp/sinh %s" % (None if not exp_nodes else round(max(v["max_abs_az"] for v in exp_nodes), 2)),
          "max x %.3g" % max(v["xabsmax"] for v in worst.values()),
          "min |x| exp %s" % (None if not [v for v in exp_nodes if v["kind"] == "exp"] else "%.3g" % min(v["xabsmin"] for v in exp_nodes if v["kind"] == "exp")),
          "max inversion err %.2e" % max(v["inv_err"] for v in worst.values()), flush=True)
    res[inst.instance_id] = worst
json.dump(res, open(sys.argv[2], "w"), indent=1, default=float)
