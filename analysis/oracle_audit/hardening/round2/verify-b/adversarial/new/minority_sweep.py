"""Sweep of the minority round-off gap (plateau_spikes card, kappa >= 50 so the dropped plateau is negligible:
plateau / Z <= 1e-10): five spikes on the scan grid, the dominant one at z = 0 (no round-off), four minority spikes at
z = +-0.06, +-0.12 (each 0.1-1% of the mass, outside the 1%/99% quantile nodes) whose pre-activations W_k z ~ 1e12 carry
round-off. Thresholds between spikes make P depend on the minority masses. Counts rows with |dP| > 1e-8 and err <= 1e-8
(accepted by checked_class_probs)."""
import math
import warnings

import numpy as np

from plateau_spikes import make, truth
from bottomless.oracle import Oracle

if __name__ == "__main__":
    n = silent = flagged = 0
    worst = (0.0, "")
    for kappa in (50.0, 55.0, 60.0):
        for W0 in (3e10, 1e11, 3e11):
            for ratio in (100.0, 300.0, 1000.0):
                Wk = W0 * ratio
                for thr in ((0.03,), (0.09,), (-0.03,), (-0.09,)):
                    inst, zk, Ws, A = make(W0, Wk, kappa, thr)
                    T, S, plat = truth(zk, Ws, kappa, thr)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        P, err = Oracle(inst).class_probs(np.array([[0.0, 0.0]]))
                    d = float(np.abs(P[0] - T).max())
                    n += 1
                    fl = not err[0] <= 1e-8
                    flagged += fl
                    if d > 1e-8 and not fl:
                        silent += 1
                        line = (f"kappa={kappa} W0={W0:.0e} Wk={Wk:.0e} thr={thr}: |dP|={d:.2e} err={err[0]:.1e} "
                                f"plateau/Z={plat / (plat + S.sum()):.1e} minority shares {np.round(S / S.sum(), 4).tolist()}")
                        print("SILENT", line, flush=True)
                        if d > worst[0]:
                            worst = (d, line)
    print(f"rows={n} flagged={flagged} silent(>1e-8, err<=1e-8)={silent}; worst: {worst}")
