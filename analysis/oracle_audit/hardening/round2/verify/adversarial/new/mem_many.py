"""Memory when MANY rows of one chunk need many panel edges: a Student-t child (nu 3, sd 1) with slope 400 observed
1e7 away, so its log density is nearly flat over the posterior but its residual moves by ~7,000 noise scales (sd units): the
cell rule bisects to ~16,000 cells and the fine stage gets an edge every 2 noise scales (~7,000 edges) per row, with
one hidden unit. n such rows in one call: tracemalloc peak, CPU, and P against the brute force (first row).
Usage: mem_many.py n [n ...]"""
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "numerics"))  # round1/adversarial/numerics: common
from common import brute_row  # noqa: E402

import bottomless.oracle as O  # noqa: E402
from bottomless.components import Mechanism, Noise  # noqa: E402
from bottomless.scm import Instance, Node  # noqa: E402

nodes = [Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.5], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([1], Mechanism("linear", 1, {"w": [400.0], "b": 0.0}), Noise("student_t", 1.0, 3.0))]
inst = Instance("adv-many", "classification", 2, nodes, 1, [0.1], [0, 2])
seen = {}
orig = O.Oracle._fine


def spy(self, lp, lo, hi, m, breaks, extra, moments, pieces):
    n = 0 if extra is None else extra.shape[1]
    seen["max_edges"] = max(seen.get("max_edges", 0), n)
    seen["max_rows_x_edges"] = max(seen.get("max_rows_x_edges", 0), lo.shape[0] * (n + 33) * pieces)
    return orig(self, lp, lo, hi, m, breaks, extra, moments, pieces)


O.Oracle._fine = spy
for n in [int(a) for a in sys.argv[1:]]:
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.normal(size=n), 1e7 + rng.normal(size=n)])
    seen.clear()
    tracemalloc.start()
    t0 = time.process_time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = O.Oracle(inst).class_probs(X)
    dt = time.process_time() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    Pb, info = brute_row(inst, inst.latents_from_features(X[:1])[0], max_scan=4_000_000, max_fine=2_000_000)
    d = np.abs(P[0] - Pb).max() if Pb is not None else float("nan")
    print(f"n={n} rows: CPU {dt:.1f}s, tracemalloc peak {peak:.0f} MiB ({peak / n:.1f} MiB per row); flagged "
          f"{int((~(err <= 1e-8)).sum())}; max extra edges per row {seen.get('max_edges')}; largest fine-stage call "
          f"rows x panels {seen.get('max_rows_x_edges')}; row 0 |dP| vs brute {d:.1e} (err {err[0]:.1e})", flush=True)
