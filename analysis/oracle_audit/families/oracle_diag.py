"""Oracle diagnostics on the admitted cards: error estimates, panels, posterior sd, warnings (read-only).
Saves the sampled rows' X and the oracle outputs so adversarial rows can be re-checked independently."""
import json, glob, sys, time, warnings
import numpy as np
from bottomless.scm import Instance
from bottomless.oracle import Oracle
from bottomless.seeds import rng, PUBLIC_TEST_KEY

N = int(sys.argv[1]); outdir = sys.argv[2]
summary = {}
for path in sorted(glob.glob("instances/*.json")):
    inst = Instance.from_card(json.load(open(path)))
    g = rng(PUBLIC_TEST_KEY, "audit", "families", "diag", inst.instance_id)
    s = inst.sample(N, g)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        post = Oracle(inst).posterior(s.X, breaks=np.asarray(inst.thresholds), moments=True)
    secs = time.time() - t0
    sd = np.sqrt(np.maximum(post.var, 0))
    P1 = 1 - post.cdf[:, 0]
    # calibration of P against sampled labels (z-score of sum(y - P))
    zcal = float((s.y - P1).sum() / np.sqrt((P1 * (1 - P1)).sum()))
    # latent PIT-ish: standardised error of the posterior mean
    zres = (s.Z[:, inst.target] - post.mean) / sd
    summary[inst.instance_id] = dict(family=inst.family, n=N, secs=round(secs, 1), warnings=[str(w.message) for w in wl],
        err_max=float(post.err.max()), err_p99=float(np.quantile(post.err, 0.99)),
        panels_counts={int(k): int(v) for k, v in zip(*np.unique(post.panels, return_counts=True))},
        post_sd_min=float(sd.min()), post_sd_median=float(np.median(sd)), post_sd_max=float(sd.max()),
        prior_sd=inst.nodes[inst.target].noise.sd, calib_z=zcal,
        zres_mean=float(zres.mean()), zres_var=float(zres.var()), zres_absmax=float(np.abs(zres).max()))
    print(inst.instance_id, json.dumps(summary[inst.instance_id]), flush=True)
    np.savez(f"{outdir}/diag_{inst.instance_id}.npz", X=s.X, Z=s.Z, y=s.y, P1=P1, err=post.err, mean=post.mean, sd=sd,
             panels=post.panels)
json.dump(summary, open(f"{outdir}/oracle_diag.json", "w"), indent=1)
