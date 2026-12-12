"""Memory: one row with a wide mlp child (H hidden units) and a narrow posterior (an informative linear child,
posterior sd 1e-3, so the scan grid quadruples to 401 x 64 points) that fails the fast path, so _resolve scans the
grid cell by cell. point_budget (2e6 rows x points x units) should bound every evaluation; tracemalloc peak and CPU
per H. Truth: brute force (the audit's) for the class probabilities. Usage: mem_wide.py H [H ...]"""
import os, sys, time, tracemalloc, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "numerics"))  # round1/adversarial/numerics: common
from common import *  # noqa
from bottomless.components import Mechanism, Noise
from bottomless.scm import Node
import bottomless.oracle as O

def make(H):
    rng = np.random.default_rng(3)
    W = np.full((1, H), 1000.0)
    c = -1000.0 * rng.uniform(-3, 3, H)
    v = rng.choice([-1.0, 1.0], H) / H
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.5], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [1000.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("mlp", 1, {"W": W.tolist(), "c": c.tolist(), "v": v.tolist()}), Noise("gaussian", 0.5))]
    return Instance("adv-wide", "classification", 2, nodes, 1, [0.1], [0, 2, 3])

for H in [int(a) for a in sys.argv[1:]]:
    inst = make(H)
    S = inst.sample(4, np.random.default_rng(11))
    X = S.X[:1]
    lp = O._LogPost(inst, inst.latents_from_features(X))
    tracemalloc.start()
    t0 = time.process_time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = O.Oracle(inst).class_probs(X)
    dt = time.process_time() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    o = O.Oracle(inst)
    lo, hi, m, info = o._locate(lp)
    Pb, bi = brute_row(inst, inst.latents_from_features(X)[0], max_scan=4_000_000, max_fine=2_000_000)
    d = np.abs(P[0] - Pb).max() if Pb is not None else float("nan")
    print(f"H={H}: 1 row, P={P[0]} err={err[0]:.1e} |dP| vs brute={d:.1e}; CPU {dt:.1f}s; tracemalloc peak {peak:.0f} MiB "
          f"(point_budget x 8 B = {O.QuadConfig().point_budget * 8 / 2**20:.0f} MiB); cell-by-cell rows "
          f"{int(info['refined'][0].size > 0 or info['flagged'][0])}", flush=True)
