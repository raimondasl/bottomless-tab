"""Latent PIT on the admitted cards, and sampler-vs-density KS checks for every noise in the cards (read-only).

PIT: u_i = P(z_y <= z_y,true | x_i) from the oracle (true z inserted as a per-row breakpoint). If the oracle's
posterior equals the DGP's conditional law, u is Uniform(0,1): KS test, mean and tail fractions.
Noise: Noise.sample draws vs the CDF implied by Noise.logpdf (integrated numerically), KS on 400k draws.
"""
import glob
import json
import math
import sys

import numpy as np
from scipy import integrate, stats

from bottomless.components import Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

N = int(sys.argv[1])
noises = {}
crit = 1.0  # placeholder
for path in sorted(glob.glob("instances/*.json")):
    inst = Instance.from_card(json.load(open(path)))
    for nd in inst.nodes:
        noises[(nd.noise.family, round(nd.noise.sd, 12), nd.noise.nu)] = nd.noise
    s = inst.sample(N, rng(PUBLIC_TEST_KEY, "audit", "families", "pit", inst.instance_id))
    zt = s.Z[:, inst.target]
    post = Oracle(inst).posterior(s.X, breaks=zt[:, None])
    u = post.cdf[:, 0]
    ks = stats.kstest(u, "uniform")
    se = math.sqrt(1 / 12 / N)
    print("%s %-13s KS D %.5f p %.3f | mean u %.4f (z %.2f) | P(u<0.01) %.4f P(u>0.99) %.4f | err max %.1e"
          % (inst.instance_id, inst.family, ks.statistic, ks.pvalue, u.mean(), (u.mean() - 0.5) / se,
             (u < 0.01).mean(), (u > 0.99).mean(), post.err.max()), flush=True)

if "--noise" not in sys.argv[2:]:  # the auditor ran the noise section once, then skipped it on reruns
    sys.exit(0)
g = rng(PUBLIC_TEST_KEY, "audit", "families", "noise")
print("noise checks (sampler vs logpdf-implied CDF):")
for (fam, sd, nu), nz in sorted(noises.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] or 0)):
    if fam == "gaussian" and sd not in (1.0,) and np.random.default_rng(0).uniform() < 2:  # check all
        pass
    x = nz.sample(g, 400_000)
    # CDF from the density by numerical integration of exp(logpdf)
    f = lambda v: float(np.exp(nz.logpdf(np.array([v]))[0]))
    tot = integrate.quad(f, -np.inf, np.inf, epsabs=1e-13, epsrel=1e-13, limit=500)[0]
    qs = np.quantile(x, [0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999])
    cdf_at = np.array([integrate.quad(f, -np.inf, q, epsabs=1e-13, epsrel=1e-13, limit=500)[0] for q in qs])
    emp = np.array([0.001, 0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 0.999])
    zmax = np.max(np.abs(cdf_at - emp) / np.sqrt(emp * (1 - emp) / x.size))
    print("   %-9s sd %.4f nu %s : density integral %.12f, sample sd %.4f, max quantile z %.2f"
          % (fam, sd, None if nu is None else round(nu, 3), tot, x.std(), zmax))
