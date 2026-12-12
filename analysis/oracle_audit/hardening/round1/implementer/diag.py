"""Diagnostics on admitted cards: timing split, N1 slack at the initial window, N2 cheap TV ratio."""
import glob, json, math, os, sys, time
import numpy as np
from scipy.special import log_ndtr
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # round1/: oracle_old (b3782e1, from git)
from oracle_old import Oracle, _LogPost  # diag.py ran before any edit, on the b3782e1 oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

n = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
for f in sorted(glob.glob(os.path.join(REPO, "instances", "*.json"))):
    inst = Instance.from_card(json.load(open(f)))
    if only and inst.instance_id not in only:
        continue
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "harden-diag", inst.instance_id))
    o = Oracle(inst)
    t0 = time.process_time(); P, err = o.class_probs(s.X); t_all = time.process_time() - t0
    Z = inst.latents_from_features(s.X)
    lp = _LogPost(inst, Z)
    t0 = time.process_time(); lo, hi, m = o._locate(lp); t_loc = time.process_time() - t0
    t0 = time.process_time(); k = lp.kinks(lo, hi); t_k = time.process_time() - t0
    post = o.posterior(s.X)
    logC = sum(nz.logpdf(np.zeros(1))[0] for *_, nz in lp.children)
    pr = lp.prior
    L = o.cfg.laplace_window_sd if pr.family == "laplace" else o.cfg.window_sd
    half = L * pr.sd
    if pr.family == "gaussian":
        ltail = log_ndtr(-half / pr.scale)
    else:
        ltail = math.log(0.5) - half / pr.scale
    bound = logC + math.log(2) + ltail
    slack = post.log_norm - bound  # need > margin
    # N2 cheap: global Lipschitz per child in z
    h = 2 * half / (o.cfg.coarse_points - 1)
    ratios = []
    t = inst.target
    for c in inst.children(t):
        node = inst.nodes[c]; mech = node.mechanism; j = node.parents.index(t)
        A = mech._arrays
        if mech.kind in ("linear", "tanh"):
            Lc = abs(mech.scale * A["w"][j])
        elif mech.kind == "threshold":
            Lc = abs(mech.scale * A["w"][j]) / 4
        elif mech.kind == "mlp":
            Lc = abs(mech.scale) * np.sum(np.abs(A["v"] * A["W"][j]))
        else:
            Lc = np.nan  # product: row dependent
        ratios.append((mech.kind, round(Lc * h / node.noise.scale, 3) if np.isfinite(Lc) else None))
    print(f"{inst.instance_id}: n={n} total {t_all:.2f}s ({1e3*t_all/n:.3f} ms/row) locate {t_loc:.2f}s kinks {t_k:.2f}s | "
          f"N1 slack min {slack.min():.1f} p01 {np.quantile(slack, 0.01):.1f} median {np.median(slack):.1f} frac<40 {np.mean(slack<40):.4f} frac<30 {np.mean(slack<30):.4f} | "
          f"h={h:.4f} TV/scale per child {ratios} | errmax {err.max():.1e} hull/h min {((hi-lo)/h).min():.1f} max {((hi-lo)/h).max():.1f}", flush=True)
