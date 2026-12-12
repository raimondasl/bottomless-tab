"""Convergence of the outer-spike masses (kappa=60, W0=1e11, Wk=3e13) as the walk and zone knobs are refined."""
import warnings
import numpy as np
from plateau_spikes import make, truth
from bottomless.oracle import Oracle, QuadConfig, _LogPost
import bottomless.oracle as O

if __name__ == "__main__":
    np.set_printoptions(precision=3, linewidth=200)
    mids = (-0.09, -0.03, 0.03, 0.09)
    for W0, Wk in ((1e11, 3e13), (1e9, 1e12)):
        inst, zk, Ws, A = make(W0, Wk, 60.0, mids)
        T, S, plat = truth(zk, Ws, 60.0, mids)
        x = np.array([[0.0, 0.0]])
        for name, cfg in (("default", QuadConfig()), ("panel_tv=0.5", QuadConfig(panel_tv=0.5)),
                          ("panel_tv=0.1", QuadConfig(panel_tv=0.1)), ("unit_width=0.1", QuadConfig(unit_width=0.1)),
                          ("cell_nats=0.05", QuadConfig(cell_nats=0.05)), ("tol=1e-14", QuadConfig(tol=1e-14))):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                post = Oracle(inst, cfg).posterior(x, breaks=np.array(mids))
            share = np.diff(np.concatenate([[0.0], post.cdf[0], [1.0]]))
            print(f"W0={W0:.0e} Wk={Wk:.0e} {name:15s}: (oracle-truth)/truth per spike {(share - T) / T}, err {post.err[0]:.1e}, panels {post.panels[0]}", flush=True)
        # the edges the default oracle uses around spike 1 (z = -0.06), in p = W (z - z_k)
        o = Oracle(inst)
        lp = _LogPost(inst, inst.latents_from_features(x))
        lo, hi, m, info = o._locate(lp)
        rr, rz = info["refined"]
        ur, uz, _ = lp.zones(np.array([0]), lo, hi, m, o.cfg)
        k = 1
        p_ref = np.sort((rz - zk[k]) * Ws[k]); p_ref = p_ref[np.abs(p_ref) < 30]
        p_z = np.sort((uz - zk[k]) * Ws[k]); p_z = p_z[np.abs(p_z) < 30]
        print(f"   walk/run edges near spike 1 (p units, spike width ~{1/np.sqrt(120):.3f}): {p_ref}")
        print(f"   zone edges near spike 1 (p units): {p_z}")
