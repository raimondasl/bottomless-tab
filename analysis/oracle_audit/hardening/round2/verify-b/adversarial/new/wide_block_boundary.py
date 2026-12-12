"""Column blocks of a wide row in _resolve (grid points x hidden units > point_budget): blocks of cols = point_budget //
units columns share their end points. Put the round-2 spike (pieces_skip card: child A slope 1000 -> 25,664-point
grid; an H-unit mlp child with v = 0 that only sets the unit count; a sharp tanh spike 28 nats above child A's peak,
7e-8 wide) exactly at, and next to, a block boundary column, and in the first/last cell of a block. Truth: the
round-2 verifier's graded Gauss-Legendre written out from the card. Also H where cols = 2 (every block one cell)."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "verify", "adversarial", "new"))  # verify/adversarial/new: pieces_skip
from pieces_skip import make, truth  # noqa: E402
from bottomless.oracle import Oracle, OracleError, QuadConfig, checked_class_probs  # noqa: E402

if __name__ == "__main__":
    G = 401 * 64
    u = np.linspace(-1.0, 1.0, G)
    step = 24.0 / (G - 1)
    for H, budget in ((1000, None), (5000, None), (300, 600)):  # (300, 600): point_budget 600 -> cols 2
        cfg = QuadConfig() if budget is None else QuadConfig(point_budget=budget)
        cols = max(2, cfg.point_budget // H)
        k = int(np.argmin(np.abs(12.0 * u[:: cols - 1] - (-0.78))))  # a boundary column near z = -0.78
        col = k * (cols - 1)
        zb = 12.0 * u[col]
        for off in (0.0, 0.5 * step, -0.5 * step, 0.1 * step, -0.1 * step, 1e-9, -1e-9):
            c = zb + off
            d = 0.012
            zA = c - d
            inst, x, cc = make(H, zA, d, 0.006)
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always")
                P, err = Oracle(inst, cfg).class_probs(x)
            T = truth(inst, x, cc, 1e6, zA)
            dd = float(np.abs(P[0] - T).max())
            status = "SILENT" if (dd > 1e-8 and err[0] <= 1e-8) else ("flagged" if not err[0] <= 1e-8 else "ok")
            print(f"H={H} point_budget={cfg.point_budget} cols={cols} boundary col {col} (z={zb:.6f}) spike offset "
                  f"{off / step:+.2f} steps: P={P[0]} err={err[0]:.1e} truth={T} |dP|={dd:.1e} -> {status}", flush=True)
