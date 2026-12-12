"""Sharpness floor and varying-vs-raw consistency on the admitted cards (read-only).

For every child c of the target:
  (1) slope at sampled rows, by central differences through Mechanism.__call__ (independent of varying);
  (2) sup over z in [-10, 10] of |df_c/dz_y| with the other parents fixed at sampled values (the oracle
      evaluates f_c over the whole window, not only at the true z);
  (3) max |varying(fixed, j, z) - __call__(P with column j := z)| over rows x a z-grid.
"""
import json, glob, sys, time
import numpy as np
from bottomless.scm import Instance
from bottomless.seeds import rng, PUBLIC_TEST_KEY

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1_000_000
CH = 200_000
res = {}
for path in sorted(glob.glob("instances/*.json")):
    t0 = time.time()
    inst = Instance.from_card(json.load(open(path)))
    t = inst.target
    kids = inst.children(t)
    g = rng(PUBLIC_TEST_KEY, "audit", "families", "slopes", inst.instance_id)
    stats = {c: {"max_slope_rows": 0.0, "min_slope_rows": np.inf, "sup_slope_grid": 0.0, "vary_err": 0.0} for c in kids}
    zgrid = np.linspace(-10, 10, 2001)
    done = 0
    while done < N:
        n = min(CH, N - done)
        s = inst.sample(n, g)
        for c in kids:
            nd = inst.nodes[c]
            m = nd.mechanism
            j = nd.parents.index(t)
            P = s.Z[:, nd.parents].copy()
            d = 1e-5
            Pu, Pd = P.copy(), P.copy()
            Pu[:, j] += d; Pd[:, j] -= d
            sl = np.abs(m(Pu) - m(Pd)) / (2 * d)
            st = stats[c]
            st["max_slope_rows"] = max(st["max_slope_rows"], float(sl.max()))
            st["min_slope_rows"] = min(st["min_slope_rows"], float(sl.min()))
            # sup over z on a grid, for a subsample of rows (all rows if the mechanism is linear in z)
            sub = P[:2000]
            Z = np.repeat(sub[:, None, :], zgrid.size, axis=1)  # [r, G, p]
            Z[:, :, j] = zgrid[None, :]
            F = m(Z.reshape(-1, P.shape[1])).reshape(sub.shape[0], zgrid.size)
            dF = np.abs(np.diff(F, axis=1)) / np.diff(zgrid)[None, :]
            st["sup_slope_grid"] = max(st["sup_slope_grid"], float(dF.max()))
            fixed = sub.copy(); fixed[:, j] = 0.0
            V = m.varying(fixed, j, np.broadcast_to(zgrid, (sub.shape[0], zgrid.size)).copy())
            st["vary_err"] = max(st["vary_err"], float(np.max(np.abs(V - F) / (1 + np.abs(F)))))
        done += n
    out = {}
    for c in kids:
        nd = inst.nodes[c]; st = stats[c]
        out[c] = dict(mech=nd.mechanism.kind, noise=nd.noise.family, sd=nd.noise.sd,
                      max_slope_rows=st["max_slope_rows"], min_slope_rows=st["min_slope_rows"],
                      sup_slope_grid=st["sup_slope_grid"],
                      ratio_rows=nd.noise.sd / st["max_slope_rows"],
                      ratio_sup=nd.noise.sd / max(st["sup_slope_grid"], st["max_slope_rows"]),
                      vary_rel_err=st["vary_err"])
    res[inst.instance_id] = {"family": inst.family, "children": out, "secs": round(time.time() - t0, 1)}
    mins = min(v["ratio_rows"] for v in out.values()); mins2 = min(v["ratio_sup"] for v in out.values())
    print(inst.instance_id, inst.family, "min ratio rows %.4f  min ratio sup-z %.4f" % (mins, mins2),
          "vary err %.2e" % max(v["vary_rel_err"] for v in out.values()), f"{time.time()-t0:.0f}s", flush=True)
    for c, v in out.items():
        print("   child", c, v["mech"], v["noise"], "sd %.4f slope rows [%.4f, %.4f] sup %.4f ratio %.4f" %
              (v["sd"], v["min_slope_rows"], v["max_slope_rows"], v["sup_slope_grid"], v["ratio_rows"]))
json.dump(res, open(sys.argv[2], "w"), indent=1, default=float)
