import warnings, sys
sys.argv = ["x"]
from vcommon import *
from bottomless.oracle import QuadConfig, _LogPost
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "n3_kinks.py")).read().split("REF =")[0].split("import bottomless.oracle as O")[1])  # NoKink class
inst = card("pool-009")
s = inst.sample(3000, drng(PUBLIC_TEST_KEY, "audit", "verify-n3", "pool-009"))
i = 675
X = s.X[i:i+1]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pk = Oracle(inst).posterior(X, breaks=np.asarray(inst.thresholds))
    pn = NoKink(inst).posterior(X, breaks=np.asarray(inst.thresholds))
lp = _LogPost(inst, inst.latents_from_features(X))
lo, hi, m = Oracle(inst)._locate(lp)
print("thr", inst.thresholds, "mu", lp.mu, "hull", lo, hi, "z_true", s.Z[i, inst.target])
print("kinked: cdf", pk.cdf, "err", pk.err, "panels", pk.panels)
print("nokink: cdf", pn.cdf, "err", pn.err, "panels", pn.panels)
# brute force with a split at mu and thr
z = s.Z[i].copy()
Pb, L = brute_probs(inst, z, lo[0] - 1, hi[0] + 1, 4_000_000)
# brute_probs splits only at thresholds -> add mu split by doing two halves
from scipy.special import logsumexp
def piece(a, b, n=2_000_001):
    g = np.linspace(a, b, n); v, _ = logpost_full(inst, z, g)
    w = np.full(n, (b - a) / (n - 1)); w[0] *= .5; w[-1] *= .5
    return logsumexp(v + np.log(w))
mu = lp.mu[0]; thr = inst.thresholds[0]
e = sorted([lo[0] - 1, mu, thr, hi[0] + 1])
ms = [piece(a, b) for a, b in zip(e[:-1], e[1:])]
below = [mm for (a, b), mm in zip(zip(e[:-1], e[1:]), ms) if b <= thr + 1e-15]
print("brute (split at mu and thr) cdf:", np.exp(logsumexp(below) - logsumexp(ms)))
