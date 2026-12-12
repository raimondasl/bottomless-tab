"""Is the plateau_more (b) silent row (W0=1e11, Wk=3e13, kappa=60, thr=0.03: |dP| 6.1e-8, err 5.0e-10) round-off in
the minority spikes, or quadrature? Three runs of the same row:
  production;
  production with a finer configuration (4x panels, finer units);
  production with the mlp evaluated round-off free: tanh(W_k (z - z_k)) with z - z_k formed first (exact for these
  floats), monkeypatched into Mechanism.raw_varying for this card only.
If the finer run keeps the error and the round-off-free run removes it, the error is round-off that err does not see
(the floor estimate is taken only at the 1%/99% quantile nodes, both inside the dominant spike)."""
import warnings

import numpy as np

import bottomless.components as C
from plateau_spikes import make, truth
from bottomless.oracle import Oracle, QuadConfig

if __name__ == "__main__":
    rows = [(1e11, 3e13, 60.0, (0.03,)), (1e11, 3e13, 60.0, (0.09,)), (1e10, 1e13, 60.0, (-0.03,)),
            (3e10, 1e13, 60.0, (0.03,)), (3e10, 1e13, 60.0, (-0.03,)), (1e11, 2e13, 60.0, (0.03,))]
    fine = QuadConfig(panels=128, max_panels=8192, unit_width=0.5, tol=1e-13)
    orig = C.Mechanism.raw_varying
    for W0, Wk, kappa, thr in rows:
        inst, zk, Ws, A = make(W0, Wk, kappa, thr)
        T, S, plat = truth(zk, Ws, kappa, thr)
        x = np.array([[0.0, 0.0]])
        mech = inst.nodes[2].mechanism
        out = []
        for name, cfg, exact in (("production", None, False), ("finer", fine, False), ("round-off free", None, True)):
            if exact:
                def rv(self, fixed, j, z, _orig=orig, _m=mech):
                    if self is not _m:
                        return _orig(self, fixed, j, z)
                    h = np.tanh((z[:, :, None] - zk[None, None, :]) * Ws[None, None, :])
                    return h @ self._arrays["v"]
                C.Mechanism.raw_varying = rv
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    P, err = Oracle(inst, cfg).class_probs(x)
            finally:
                C.Mechanism.raw_varying = orig
            out.append(f"{name}: |dP|={abs(P[0, 0] - T[0]):.2e} err={err[0]:.1e}")
        print(f"W0={W0:.0e} Wk={Wk:.0e} thr={thr} truth P0={T[0]:.12f}: " + "; ".join(out), flush=True)
