"""Confirm the silent hidden-prior-mode row: independent truth (closed-form mu mode + scipy quad on the far modes),
strict paths (checked_class_probs, posterior strict) and the round-1 / pre-audit oracles."""
import os, sys, math, warnings, importlib.util, numpy as np
from scipy import integrate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hidden_prior_mode import make
from bottomless.oracle import Oracle, checked_class_probs, OracleError
import bottomless.oracle as cur

D1, D2, delta, thr = 3000.0, 2836.5057, 6.0, 1000.0
inst, a1, a2 = make(D1, D2, delta, thr)
X = np.zeros((1, 3))
# independent truth. log f(z) = -z^2/2 - (a1 tanh(z-D1))^2/2 - (a2 tanh(z+D2))^2/2, offset by off = -(a1^2+a2^2)/2
off = -(a1 * a1 + a2 * a2) / 2
def g(z):  # f(z) / exp(off), written to avoid cancellation: a^2 tanh^2 = a^2 - a^2 sech^2
    s1 = 1.0 / np.cosh(z - D1); s2 = 1.0 / np.cosh(z + D2)
    return np.exp(-z * z / 2 + 0.5 * a1 * a1 * s1 * s1 + 0.5 * a2 * a2 * s2 * s2)
mu_mass = math.sqrt(2 * math.pi)  # children saturated (sech^2 ~ e^-5600) near 0
def far(c, a):
    w = 1.0 / a
    pts = [c - 40 * w, c - 10 * w, c - 3 * w, c, c + 3 * w, c + 10 * w, c + 40 * w]
    tot = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        tot += integrate.quad(g, lo, hi, epsabs=0, epsrel=1e-13, limit=200)[0]
    return tot
mR, mL = far(D1, a1), far(-D2, a2)
T0 = (mu_mass + mL) / (mu_mass + mL + mR)
print("masses mu, left, right:", mu_mass, mL, mR, " truth P0 =", T0)
with warnings.catch_warnings(record=True) as wl:
    warnings.simplefilter("always")
    P, err = Oracle(inst).class_probs(X)
print("production P", P[0], "err", err[0], "warnings", [str(w.message) for w in wl], "|dP|", abs(P[0, 0] - T0))
try:
    Pc, em = checked_class_probs(inst, X)
    print("checked_class_probs accepted: P", Pc[0], "err_max", em)
except OracleError as e:
    print("checked_class_probs raised", e)
post = Oracle(inst).posterior(X, breaks=np.array([thr]), strict=True)
print("posterior strict cdf", post.cdf[0], "err", post.err[0], "panels", post.panels[0])
for name, path in (("round1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_r1_mod.py")),
                   ("preaudit", os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_b3_mod.py"))):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod)
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            Po, eo = mod.Oracle(inst).class_probs(X)
            print(name, "P", Po[0], "err", eo[0], "|dP|", abs(Po[0, 0] - T0), [str(w.message)[:60] for w in wl])
        except Exception as e:
            print(name, "raised", type(e).__name__, e)
