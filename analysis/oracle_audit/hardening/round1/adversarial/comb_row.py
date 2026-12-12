"""One row that hits the refinement caps, inside a batch of ordinary rows of the same card. The child is a square
wave in z_y (400 alternating sharp tanh units, residual jumps of 2 noise sds) that a coparent x' moves: for x' near 1
the transitions sit inside the prior's range (every transition cell is live and cannot be resolved), for other x'
they sit far away and the child is flat. Does the bad row get flagged, do the others stay unchanged, and what does it
cost the chunk (every row of a chunk gets the bad row's extra panel edges as zero-width panels)?"""
import os
import sys
import time
import tracemalloc
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")))  # repo root
from bottomless.components import Mechanism, Noise  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance, Node  # noqa: E402

H, SHARP = 400, 1e15
cprime = 100.0 + np.linspace(-5.0, 5.0, H)
W = np.vstack([np.full(H, SHARP), np.full(H, SHARP * 100.0)])  # pre-activation = SHARP * (z - c'_k + 100 x')
c = -SHARP * cprime * 1.0 + 0.0
c = c  # transitions at z = c'_k - 100 x'
v = np.where(np.arange(H) % 2 == 0, 1.0, -1.0)
nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
         Node([0], Mechanism("linear", 1, {"w": [0.5], "b": 0.0}), Noise("gaussian", 1.0)),
         Node([2, 1], Mechanism("mlp", 2, {"W": W.tolist(), "c": c.tolist(), "v": v.tolist()}), Noise("gaussian", 1.0))]
inst = Instance("adv-comb", "classification", 2, nodes, 2, [0.1], [0, 1, 3])
rng = np.random.default_rng(5)


def run(X):
    tracemalloc.start()
    t0 = time.process_time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            P, err = Oracle(inst).class_probs(X)
        except Exception as e:  # noqa: BLE001
            P, err = None, f"{type(e).__name__}: {str(e)[:80]}"
    dt = time.process_time() - t0
    peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
    tracemalloc.stop()
    return P, err, len(wl), dt, peak


for n_norm in (31, 127):
    S = inst.sample(4 * n_norm, rng)
    keep = np.abs(S.Z[:, 1] - 1.0) > 0.3  # transitions far outside the live region
    Xn = S.X[keep][:n_norm]
    z = S.Z[0].copy(); z[1] = 1.0; z[2] = 0.3
    z[3] = float(inst.nodes[3].mechanism(z[[2, 1]][None, :])[0]) + 0.5
    xb = inst.observe(z[None, :])[0]
    Pn, en, wn, tn, mn = run(Xn)
    Pb, eb, wb, tb, mb = run(xb[None, :])
    Pm, em, wm, tm, mm = run(np.vstack([Xn, xb[None, :]]))
    bad = (f"P={Pb[0]} err={eb[0]:.1e} warnings={wb}" if Pb is not None else eb)
    mixed = (f"normal rows max|dP| vs alone={np.abs(Pm[:-1] - Pn).max():.1e}, bad row err={em[-1]:.1e}" if Pm is not None else em)
    print(f"{n_norm} normal rows alone: {tn:.2f}s peak {mn:.0f} MiB (err max {en.max():.1e}) | bad row alone: {bad}, {tb:.2f}s "
          f"peak {mb:.0f} MiB | mixed ({n_norm + 1} rows): {tm:.2f}s peak {mm:.0f} MiB; {mixed}", flush=True)
