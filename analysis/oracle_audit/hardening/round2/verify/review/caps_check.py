"""Behavioural check of the caps no test covers: kink cells / depth, zone edges, refine depth / points."""
import os, sys, warnings, numpy as np
sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
from test_oracle_hardening import three_root_instance, step_instance, narrow_peak_instance
from bottomless.oracle import Oracle, QuadConfig
def show(tag, inst, X, cfg):
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = Oracle(inst, cfg).class_probs(X)
    print(f"{tag}: err {err} warned {len(wl) > 0}")
inst = three_root_instance(5e-5, -0.3, 0.2)
x = float(inst.nodes[2].mechanism(np.array([[-0.3]]))[0])
X = np.array([[0.0, x]])
show("kinks default", inst, X, QuadConfig())
show("kinks max_kink_cells=2", inst, X, QuadConfig(max_kink_cells=2))
show("kinks max_kink_depth=3", inst, X, QuadConfig(max_kink_depth=3))
st = step_instance("gaussian", 0.99, 1e6, 0.42)
Xs = np.array([[0.0, 4.0]])
show("zones default", st, Xs, QuadConfig())
show("zones max_refine_points=5", st, Xs, QuadConfig(max_refine_points=5))
npk = narrow_peak_instance(1e4, 10.0, sd_prior=1.0, ratio=np.sqrt(120.0))
Xn = npk.observe(np.zeros((1, 3)))
show("resolve default", npk, Xn, QuadConfig())
show("resolve max_refine_depth=3", npk, Xn, QuadConfig(max_refine_depth=3))
show("resolve max_refine_points=3", npk, Xn, QuadConfig(max_refine_points=3))
