"""Memory with very wide mlp children (one row), measured with tracemalloc, against point_budget (2e6 values = 16 MB):
(a) a Laplace child with H hidden units: the kink search's first grid is _grid_residual_tv on [rows, 129, H] (blocks
    of max(1, (2e6 // H) // 129) rows), so one row allocates 129 x H values per array;
(b) a Gaussian child with H sharp units whose zones lie inside [lo, hi]: zones() builds every edge (about 20 per unit
    per row) before the max_refine_points check.
The units are weak (small v) so the posterior stays ordinary; P is checked against the same card with the wide child
removed only for (a), where the child is exactly inert (v = 0 for all units except a tiny one)."""
import time
import tracemalloc
import warnings

import numpy as np

from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node


def card(H, family, sharp):
    rng = np.random.default_rng(H)
    if sharp:  # transitions spread over [-3, 3], very steep, tiny amplitude
        W = np.full(H, 1e6)
        c = -W * np.linspace(-3.0, 3.0, H)
        v = np.full(H, 1e-3) * np.where(np.arange(H) % 2 == 0, 1.0, -1.0)
    else:  # smooth units, tiny total amplitude
        W = rng.normal(size=H)
        c = rng.normal(size=H)
        v = np.full(H, 1e-6)
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("mlp", 1, {"W": [W.tolist()], "c": c.tolist(), "v": v.tolist()}), Noise(family, 1.0))]
    inst = Instance("adv-wide", "classification", 2, nodes, 1, [0.3], [0, 2, 3])
    inst.validate()
    return inst


if __name__ == "__main__":
    for label, H, fam, sharp in (("laplace smooth", 20_000, "laplace", False), ("laplace smooth", 100_000, "laplace", False),
                                 ("gaussian smooth (control)", 100_000, "gaussian", False),
                                 ("gaussian sharp", 2_000, "gaussian", True), ("gaussian sharp", 20_000, "gaussian", True)):
        inst = card(H, fam, sharp)
        X = np.array([[0.0, 0.4, 0.0]])
        tracemalloc.start()
        t0 = time.process_time()
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                P, err = Oracle(inst).class_probs(X)
            res = f"P={P[0]} err={err[0]:.1e} warnings={len(wl)}"
        except Exception as e:  # noqa: BLE001
            res = f"RAISED {type(e).__name__}: {str(e)[:120]}"
        peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        print(f"{label} H={H}: {res}; peak traced {peak:.0f} MiB (point_budget = 15 MiB of float64), "
              f"{time.process_time() - t0:.1f} s CPU", flush=True)
    # many rows with many sharp units: zone edges for the whole chunk exist before any row is flagged
    for H, n in ((2_000, 64), (2_000, 256)):
        inst = card(H, "gaussian", True)
        X = np.tile(np.array([[0.0, 0.4, 0.0]]), (n, 1))
        tracemalloc.start()
        t0 = time.process_time()
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            P, err = Oracle(inst).class_probs(X)
        peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
        tracemalloc.stop()
        print(f"gaussian sharp H={H}, {n} rows: flagged {int((~(err <= 1e-8)).sum())}/{n}; peak traced {peak:.0f} MiB, "
              f"{time.process_time() - t0:.1f} s CPU", flush=True)
