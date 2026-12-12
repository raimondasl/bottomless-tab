"""Mixed groups: the comb card (400 sharp alternating units; a coparent x' moves the transitions) with rows whose x'
puts 0..400 transitions in the live region, so their extra-edge counts fall in different power-of-two groups,
shuffled with ordinary rows. Every row is compared with (a) the same row alone and (b) the closed-form truth
(piecewise-constant likelihood). Also tracemalloc peak and CPU for the whole call."""
import os, sys, time, tracemalloc, warnings
import numpy as np
from scipy.stats import norm
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "comb_row.py")).read().split("rng = np.random.default_rng(5)")[0]
exec(src)
from bottomless.oracle import Oracle

def closed(z0, xprime, z3):
    mu = 0.5 * z0
    t = np.sort(cprime - 100.0 * xprime); vs = v[np.argsort(cprime - 100.0 * xprime)]
    edges = np.concatenate([[-np.inf], t, [np.inf]])
    thr = inst.thresholds[0]
    m0 = m1 = 0.0
    for k in range(len(edges) - 1):
        f = vs[:k].sum() - vs[k:].sum()
        lik = norm.pdf(z3 - f)
        a, b = edges[k], edges[k + 1]
        lo_mass = norm.cdf(min(b, thr), mu, 1.0) - norm.cdf(a, mu, 1.0) if a < thr else 0.0
        hi_mass = norm.cdf(b, mu, 1.0) - norm.cdf(max(a, thr), mu, 1.0) if b > thr else 0.0
        m0 += lik * max(lo_mass, 0.0); m1 += lik * max(hi_mass, 0.0)
    return np.array([m0, m1]) / (m0 + m1)

rng = np.random.default_rng(17)
rows, kind = [], []
for xp in np.concatenate([np.linspace(0.93, 1.07, 24), [0.5, 1.5, 0.0, 2.0]]):
    z0 = rng.normal(); z2 = 0.5 * z0 + rng.normal()
    z = np.array([z0, xp, z2, 0.0]); z[3] = float(inst.nodes[3].mechanism(z[[2, 1]][None, :])[0]) + rng.normal()
    rows.append(z); kind.append(f"x'={xp:.3f}")
S = inst.sample(36, rng)
for i in range(36):
    if abs(S.Z[i, 1] - 1.0) > 0.12:
        rows.append(S.Z[i]); kind.append("ordinary")
Z = np.array(rows)
perm = rng.permutation(len(Z)); Z = Z[perm]; kind = [kind[i] for i in perm]
X = inst.observe(Z)
tracemalloc.start(); t0 = time.process_time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P, err = Oracle(inst).class_probs(X)
dt = time.process_time() - t0; peak = tracemalloc.get_traced_memory()[1] / 2 ** 20; tracemalloc.stop()
print(f"{len(X)} rows in one call: CPU {dt:.1f}s, tracemalloc peak {peak:.0f} MiB", flush=True)
worst_alone = worst_truth = 0.0; silent = 0; flagged = 0
for i in range(len(X)):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Pa, ea = Oracle(inst).class_probs(X[i:i + 1])
    T = closed(Z[i, 0], Z[i, 1], Z[i, 3])
    da = np.abs(P[i] - Pa[0]).max() if np.all(np.isfinite(P[i])) else np.nan
    dt_ = np.abs(P[i] - T).max() if np.all(np.isfinite(P[i])) else np.nan
    fl = not err[i] <= 1e-8
    flagged += fl
    if not fl:
        worst_truth = max(worst_truth, dt_)
        silent += dt_ > 1e-8
    worst_alone = max(worst_alone, da if np.isfinite(da) else 0)
    if (not fl and dt_ > 1e-10) or (np.isfinite(da) and da > 1e-15) or (fl != (not ea[0] <= 1e-8)):
        print(f"  row {i} ({kind[i]}): P={P[i]} err={err[i]:.1e} | alone P={Pa[0]} err={ea[0]:.1e} | truth {T} |dP| truth {dt_:.1e} alone {da:.1e}")
print(f"rows={len(X)} flagged={flagged} SILENT(>1e-8)={silent} worst |dP| vs truth (unflagged) {worst_truth:.1e}; worst |dP| batch vs alone {worst_alone:.1e}")
