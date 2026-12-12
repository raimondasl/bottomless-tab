"""mem_wide.py with instrumentation: records which rows take the cell-by-cell path (_resolve) and their scan grid
size, and the largest array _resolve allocates. Threshold at the row's own z so P is not trivial."""
import os, sys, time, tracemalloc, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "numerics"))  # round1/adversarial/numerics: common
from common import *  # noqa
from bottomless.components import Mechanism, Noise
from bottomless.scm import Node
import bottomless.oracle as O

seen = {}
orig = O.Oracle._resolve
def spy(self, lp, rows, half, G, lo, hi, m):
    seen["rows"] = rows.size; seen["G"] = sorted(set(G[rows].tolist())); seen["units"] = lp.units
    return orig(self, lp, rows, half, G, lo, hi, m)
O.Oracle._resolve = spy

def make(H, thr, wlin):
    rng = np.random.default_rng(3)
    W = np.full((1, H), 1000.0)
    c = -1000.0 * rng.uniform(-3, 3, H)
    v = rng.choice([-1.0, 1.0], H) * 0.2 / H
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.5], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [wlin], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("mlp", 1, {"W": W.tolist(), "c": c.tolist(), "v": v.tolist()}), Noise("gaussian", 0.5))]
    return Instance("adv-wide", "classification", 2, nodes, 1, [thr], [0, 2, 3])

for H in [int(a) for a in sys.argv[1:]]:
    for wlin in (1000.0, 3000.0):
        base = make(H, 0.0, wlin)
        S = base.sample(1, np.random.default_rng(11))
        inst = make(H, float(S.Z[0, 1]) + 2e-4, wlin)
        X = S.X
        seen.clear()
        tracemalloc.start()
        t0 = time.process_time()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = O.Oracle(inst).class_probs(X)
        dt = time.process_time() - t0
        peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        Pb, bi = brute_row(inst, inst.latents_from_features(X)[0], max_scan=4_000_000, max_fine=2_000_000)
        d = np.abs(P[0] - Pb).max() if Pb is not None else float("nan")
        print(f"H={H} linear child slope {wlin:g}: P={P[0]} err={err[0]:.1e} |dP| vs brute={d:.1e}; CPU {dt:.1f}s; "
              f"tracemalloc peak {peak:.0f} MiB; _resolve: {seen or 'not called'}; G x H x 8 B = "
              f"{(max(seen.get('G', [0])) * H * 8) / 2**20:.0f} MiB", flush=True)
