"""Sharpness ratios on the admitted cards (F2, F6), with an analytic derivative written here.

For every child c of the target: slope_i = |d f_c / d z_y| at fresh row i (analytic), over n rows.
Reports sd/max slope, scale/max slope (density scale), the max over the first 50k rows vs all rows, the
min slope, and _max_slope (the generator's finite-difference helper) on the first 50k rows for comparison.
Also: max |Z| per card (stability bound 50) and the regime 'mod' child's G range.

usage: slopes.py <n_rows> <out.json>
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

from bottomless.families._common import _max_slope
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

ROOT = Path(__file__).resolve().parents[4]  # repo root


def dscale(nz):
    if nz.family == "gaussian":
        return nz.sd
    if nz.family == "laplace":
        return nz.sd / math.sqrt(2.0)
    return nz.sd * math.sqrt((nz.nu - 2.0) / nz.nu)


def deriv(mech, P, j):
    A = mech._arrays
    if mech.kind == "linear":
        d = np.full(P.shape[0], A["w"][j])
    elif mech.kind == "tanh":
        d = A["w"][j] * (1 - np.tanh(P @ A["w"] + A["b"]) ** 2)
    elif mech.kind == "threshold":
        s = 1 / (1 + np.exp(-(P @ A["w"] + A["b"])))
        d = A["w"][j] * s * (1 - s)
    elif mech.kind == "mlp":
        H = np.tanh(P @ A["W"] + A["c"])
        d = (1 - H ** 2) @ (A["v"] * A["W"][j])
    else:
        d = np.full(P.shape[0], A["w"][j])
        for i, k, q in mech._pairs:
            if i == j and k == j:
                d = d + 2 * q * P[:, j]
            elif i == j:
                d = d + q * P[:, k]
            elif k == j:
                d = d + q * P[:, i]
    return mech.scale * d


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    res = {}
    for p in sorted((ROOT / "instances").glob("*.json")):
        inst = Instance.from_card(json.loads(p.read_text()))
        t = inst.target
        g = rng(PUBLIC_TEST_KEY, "audit", "verify-families", "slopes", inst.instance_id)
        chunk = 250_000
        stats_c = {c: {"max": 0.0, "min": np.inf, "max50k": None} for c in inst.children(t)}
        zmax = 0.0
        first = None
        for s0 in range(0, n, chunk):
            S = inst.sample(min(chunk, n - s0), g)
            zmax = max(zmax, float(np.abs(S.Z).max()))
            if first is None:
                first = S.Z[:50_000]
            for c in inst.children(t):
                nd = inst.nodes[c]
                j = nd.parents.index(t)
                d = np.abs(deriv(nd.mechanism, S.Z[:, nd.parents], j))
                st = stats_c[c]
                st["max"] = max(st["max"], float(d.max()))
                st["min"] = min(st["min"], float(d.min()))
                if st["max50k"] is None:
                    st["max50k"] = float(d[:50_000].max())
        card = {"zmax": zmax, "children": {}}
        for c, st in stats_c.items():
            nd = inst.nodes[c]
            j = nd.parents.index(t)
            fd = _max_slope(nd.mechanism, first[:, nd.parents], j)
            card["children"][c] = {"kind": nd.mechanism.kind, "noise": nd.noise.family,
                                   "slope_max": st["max"], "slope_max_first50k": st["max50k"],
                                   "slope_min": st["min"], "fd_max_slope_first50k": fd,
                                   "sd_over_max": nd.noise.sd / st["max"],
                                   "scale_over_max": dscale(nd.noise) / st["max"]}
        res[inst.instance_id] = card
        worst = min(card["children"].items(), key=lambda kv: kv[1]["sd_over_max"])
        print(inst.instance_id, f"zmax={zmax:.2f}", "worst child", worst[0],
              {k: (round(v, 4) if isinstance(v, float) else v) for k, v in worst[1].items()}, flush=True)
    Path(out).write_text(json.dumps(res, indent=1))
    allr = [(i, c, v["sd_over_max"], v["scale_over_max"]) for i, cc in res.items() for c, v in cc["children"].items()]
    print("min sd/max:", min(allr, key=lambda r: r[2]))
    print("min scale/max:", min(allr, key=lambda r: r[3]))
    exceed = [(i, c, v["slope_max"], v["slope_max_first50k"]) for i, cc in res.items()
              for c, v in cc["children"].items() if v["slope_max"] > v["slope_max_first50k"] * (1 + 1e-9)]
    print("children whose max slope on all rows exceeds the first-50k max:", exceed)


if __name__ == "__main__":
    main()
