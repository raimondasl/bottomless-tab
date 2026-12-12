"""Check that inv.py's path counters fire: crafted rows (from the test suite) that must take the cell path, get
kink-certificate bisection, sharp-unit zone edges, flags, or refinement. If a counter stayed 0 here, a 0 on the
admitted cards would prove nothing."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
import inv  # noqa: E402  (instruments on instrument())
import test_oracle_hardening as T  # noqa: E402

inv.instrument()
N = inv.N


def run(name, inst, X, keys, cfg=None):
    inv.REC.clear()
    inv.ON[0] = True
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        P, err = N.Oracle(inst, cfg).class_probs(X)
    R = inv.REC
    out = {"fast_miss": sum(x[1] for x in R.get("n_fast", [])), "resolve_rows": sum(x[0] for x in R.get("n_resolve", [])),
           "kink_cells": sum(R.get("n_kink_cells", [])), "zone_rows": sum(x[0] for x in R.get("n_zones", [])),
           "zone_edges": sum(x[1] for x in R.get("n_zones", [])),
           "pieces_gt1": sum(x[0] for x in R["n_fine"] if x[2] > 1), "width_gt64": sum(x[0] for x in R["n_fine"] if x[1] > 64),
           "dead": int(sum(np.sum(x[4]) for x in R["n_locate"])), "flag": int(sum(np.sum(x[3]) for x in R["n_locate"])),
           "ext_rows": sum(x[0] for x in R.get("n_ext", [])), "scan_G_gt_401": sum(x[0] for x in R["n_scan"] if x[1] > 401),
           "err_max": float(np.max(err)), "warn": len(w)}
    print(name, {k: out[k] for k in keys}, "| all:", out, flush=True)
    return out


o = run("three-roots", T.three_root_instance(5e-5, -0.3, 0.2), np.array([[0.0, float(
    T.three_root_instance(5e-5, -0.3, 0.2).nodes[2].mechanism(np.array([[-0.3]]))[0])]]), ["kink_cells", "zone_rows"])
assert o["kink_cells"] > 0 and o["zone_rows"] > 0
o = run("step", T.step_instance("gaussian", 0.6, 1e3, 0.6), np.array([[0.0, 0.0]]), ["zone_rows", "zone_edges"])
assert o["zone_rows"] > 0
inst = T.narrow_peak_instance(1e4, 10.0, sd_prior=1.0, ratio=np.sqrt(120.0))
o = run("narrow-peak", inst, inst.observe(np.zeros((1, 3))), ["fast_miss", "resolve_rows"])
assert o["fast_miss"] > 0 and o["resolve_rows"] > 0
inst = T.card("pool-000")
S = inst.sample(8, T.make_rng("hardening", "batch", "pool-000"))
bad = inst.observe(T._consistent_children(inst, S.Z[0], 1e5)[None, :])
o = run("window-cap", inst, np.vstack([S.X, bad]), ["dead", "ext_rows"])
assert o["dead"] == 1
o = run("refine", inst, S.X, ["pieces_gt1"], N.QuadConfig(tol=0.0))
assert o["pieces_gt1"] > 0
print("sanity OK")
