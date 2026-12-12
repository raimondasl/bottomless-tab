"""The 4 pool-009 rows (100k class rows) with the largest r2 err: their P, z_true and mu, and each factor's term of
the round-off estimate (prior and children), computed with r2's internals.

Transcribes the invariance verifier's inline ``python -c`` command; its terminal output is pool009_top_err_out.txt. It
needs arrays/pool-009_100000_class.npz (gitignored; inv.py writes it) and the r2 code (it calls r2's _magnitude with
a width argument; r3 changed that argument to a density), so it reproduces only on a gitsrc.py snapshot of r2.
usage: uv run python pool009_top_err.py"""
import os, sys, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", "..", ".."))  # repo root
import bottomless.oracle as N
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
inst = Instance.from_card(json.load(open(os.path.join(REPO, 'instances', 'pool-009.json'))))
s = inst.sample(100000, rng(PUBLIC_TEST_KEY, 'oracle-r2-verify', 'invariance', 'n100000', inst.instance_id))
a = np.load(os.path.join(HERE, 'arrays', 'pool-009_100000_class.npz'))
i = np.argsort(a['e2'])[-4:]
print('rows', i, 'err', a['e2'][i], 'P', a['v2'][i], 'z_true', s.Z[i, inst.target])
lp = N._LogPost(inst, inst.latents_from_features(s.X[i]))
o = N.Oracle(inst)
lo, hi, m, info = o._locate(lp)
z = s.Z[i, inst.target]
u = z - lp.mu
eps = np.finfo(float).eps
print('mu', lp.mu, 'prior sd', lp.prior.sd)
print('prior term', eps*(np.abs(lp.prior.logpdf(u)) + N._log_slope(lp.prior, np.abs(u))*(np.abs(z)+np.abs(lp.mu))))
for mech, fixed, j, zc, nz in lp.children:
    P = fixed.copy(); P[:, j] = z
    r = zc - mech.varying(fixed, j, z[:, None])[:, 0]
    print(mech.kind, nz.family, 'zc', zc, 'term', eps*(np.abs(nz.logpdf(r)) + N._log_slope(nz, np.abs(r))*(np.abs(zc)+N._magnitude(mech, P, j, hi-lo))))
