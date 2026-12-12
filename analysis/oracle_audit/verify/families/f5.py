"""F5: (a) frozen helpers in families/_common.py are source-identical to generator.py's;
(b) for every distinct noise in the admitted cards, Noise.sample matches Noise.logpdf: the density integrates
to 1, its implied variance equals sd^2, and sample quantiles match the CDF implied by integrating the logpdf
(z-score of the empirical CDF at 9 quantiles, 200k draws); also logpdf vs scipy.stats with the scale derived
independently."""
import inspect
import json
import math
from pathlib import Path

import numpy as np
from scipy import integrate, stats

import bottomless.families._common as common
import bottomless.generator as gen
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

for name in ("_max_slope", "_stability_check", "_forward_target"):
    a, b = inspect.getsource(getattr(common, name)), inspect.getsource(getattr(gen, name))
    print(name, "identical" if a == b else "DIFFERENT", "lines gen:",
          inspect.getsourcelines(getattr(gen, name))[1], "common:", inspect.getsourcelines(getattr(common, name))[1])

ROOT = Path(__file__).resolve().parents[4]  # repo root
noises = {}
for p in sorted((ROOT / "instances").glob("*.json")):
    inst = Instance.from_card(json.loads(p.read_text()))
    for n in inst.nodes:
        noises[(n.noise.family, n.noise.sd, n.noise.nu)] = n.noise
print("distinct noises:", len(noises))
g = rng(PUBLIC_TEST_KEY, "audit", "verify-families", "f5")
worst_z, worst_int, worst_var, worst_scipy = 0.0, 0.0, 0.0, 0.0
for nz in noises.values():
    f = lambda u: math.exp(float(nz.logpdf(np.array([u]))[0]))  # noqa: E731
    pts = [0.0]
    tot = sum(integrate.quad(f, a, b, epsabs=1e-14, epsrel=1e-13, limit=500)[0] for a, b in ((-np.inf, 0), (0, np.inf)))
    var = sum(integrate.quad(lambda u: u * u * f(u), a, b, epsabs=1e-14, epsrel=1e-12, limit=500)[0]
              for a, b in ((-np.inf, 0), (0, np.inf)))
    worst_int = max(worst_int, abs(tot - 1))
    worst_var = max(worst_var, abs(var / nz.sd ** 2 - 1))
    x = nz.sample(g, 200_000)
    for q in (0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999):
        xq = float(np.quantile(x, q))
        F = integrate.quad(f, -np.inf, min(xq, 0.0), epsabs=1e-14)[0] + (integrate.quad(f, 0.0, xq, epsabs=1e-14)[0] if xq > 0 else 0.0)
        z = (F - q) / math.sqrt(q * (1 - q) / x.size)
        worst_z = max(worst_z, abs(z))
    u = np.linspace(-20, 20, 2001) * nz.sd
    if nz.family == "gaussian":
        ref = stats.norm.logpdf(u, scale=nz.sd)
    elif nz.family == "laplace":
        ref = stats.laplace.logpdf(u, scale=nz.sd / math.sqrt(2))
    else:
        ref = stats.t.logpdf(u, df=nz.nu, scale=nz.sd * math.sqrt((nz.nu - 2) / nz.nu))
    worst_scipy = max(worst_scipy, float(np.max(np.abs(nz.logpdf(u) - ref))))
print(f"max |int p - 1| = {worst_int:.2e}; max |var/sd^2 - 1| = {worst_var:.2e}; "
      f"max |z| of sample-vs-logpdf CDF over 9 quantiles = {worst_z:.2f}; max |logpdf - scipy| = {worst_scipy:.2e}")
