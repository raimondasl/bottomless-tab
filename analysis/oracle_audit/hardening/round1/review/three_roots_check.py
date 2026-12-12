"""Second opinion on the silent above-budget case: brute force with exact roots and dense Simpson near z0, plus a z0 scan."""
import math, os, sys, warnings
import numpy as np
from scipy import integrate, optimize
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from three_roots import inst_for, truth
from bottomless.oracle import Oracle, QuadConfig

def brute(mech, delta, z0, sd_l, x, thr):
    b = sd_l / math.sqrt(2.0)
    logd = lambda z: -0.5 * z * z - np.abs(x - mech.varying(np.zeros((1, 1)), 0, z[None, :])[0]) / b
    # dense Simpson on [z0 - 200 delta, z0 + 200 delta] (2e6+1 points), quad (vectorised trapezoid check) elsewhere
    zc = np.linspace(z0 - 200 * delta, z0 + 200 * delta, 2_000_001)
    core = integrate.simpson(np.exp(logd(zc)), x=zc)
    f = lambda z: float(np.exp(logd(np.array([z])))[0])
    left = integrate.quad(f, -12.0, z0 - 200 * delta, limit=2000, epsabs=1e-300, epsrel=1e-13, points=None)[0]
    r1 = integrate.quad(f, z0 + 200 * delta, thr, limit=2000, epsabs=1e-300, epsrel=1e-13)[0]
    r2 = integrate.quad(f, thr, 12.0, limit=2000, epsabs=1e-300, epsrel=1e-13)[0]
    return (left + core + r1) / (left + core + r1 + r2)

REF = QuadConfig(window_sd=18.0, laplace_window_sd=45.0, coarse_points=1601, drop_nats=60.0, tail_margin=60.0,
                 min_peak_points=9, tv_frac=0.5, panel_tv=1.0, kink_grid=513, panels=64, max_panels=8192, tol=1e-13)
worst = (0, None)
for sd_l, delta, z0 in [(0.2, 3e-5, -0.377), (0.07, 3e-5, -0.377)] + [(0.2, 3e-5, z) for z in np.linspace(-0.5, 0.5, 21)] + [(0.2, 5e-5, z) for z in np.linspace(-0.5, 0.5, 21)]:
    inst, mech = inst_for(delta, float(z0), sd_l)
    x = float(mech(np.array([[z0]]))[0])
    X = np.array([[0.0, x]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        P, err = Oracle(inst).class_probs(X)
        Pr, errr = Oracle(inst, REF).class_probs(X)
    t, _ = truth(mech, delta, float(z0), sd_l, x, float(z0) + 0.3)
    d = abs(P[0, 0] - t)
    line = (f"sd_l={sd_l} delta={delta:.0e} z0={z0:+.3f}: |dP|={d:.2e} err={err[0]:.1e} warns={len(w)} "
            f"| REFINED |dP|={abs(Pr[0,0]-t):.2e} err={errr[0]:.1e} | prod-vs-REFINED {abs(P[0,0]-Pr[0,0]):.2e}")
    if z0 == -0.377:
        bt = brute(mech, delta, float(z0), sd_l, x, float(z0) + 0.3)
        line += f" | brute-vs-quad truth {abs(bt - t):.2e}"
    if d > worst[0] and np.isfinite(err[0]) and err[0] < 1e-10:
        worst = (d, line)
    print(line); sys.stdout.flush()
print("WORST SILENT:", worst[1])
