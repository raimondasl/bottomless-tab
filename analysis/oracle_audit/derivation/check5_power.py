"""High-power follow-up of borderline PIT statistics (pool-004) and of the sampler-vs-card residual check.

1. pool-004: the only child is linear-Gaussian, so p(z_y | x) is Gaussian in closed form (written here from
   the card). With several million fresh rows: r = (z_true - m) / s must be N(0,1): mean, variance, KS;
   and the oracle on a 200k subset must match the closed form.
2. Every card: residuals eps_j = Z_j - f_j(Z_pa) (my mechanism code) on 2e6 rows: mean z-score, sd ratio
   z-score (kurtosis-aware SE), KS p. Reported as the most extreme over nodes, plus a global count.
"""
import glob
import json
import os
import sys
import time

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(__file__))
from indep import Card, mech_eval  # noqa: E402

from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402

out = {}
# ---- 1. pool-004 closed form
path = "instances/pool-004.json"
inst = Instance.from_card(json.load(open(path)))
C = Card(path)
t = C.t
(c,) = [k for k in range(C.d) if t in C.nodes[k]["parents"]]
mc = C.nodes[c]["mechanism"]
assert mc["kind"] == "linear"
jt = C.nodes[c]["parents"].index(t)
B = mc["scale"] * mc["params"]["w"][jt]
s0, sc = C.nodes[t]["noise"]["sd"], C.nodes[c]["noise"]["sd"]
lam = 1 / s0**2 + B**2 / sc**2
r_all = []
t0 = time.time()
for chunk in range(8):
    s = inst.sample(500_000, rng(PUBLIC_TEST_KEY, "audit", "derivation-power", "pool-004", str(chunk)))
    Zo, _ = C.latents(s.X)
    mu = C.mean_of(t, np.nan_to_num(Zo))
    Zc0 = Zo.copy()
    Zc0[:, t] = 0.0
    A = mech_eval(mc, Zc0[:, C.nodes[c]["parents"]])
    m = (mu / s0**2 + B * (Zo[:, c] - A) / sc**2) / lam
    r_all.append((s.Z[:, t] - m) * np.sqrt(lam))
    if chunk == 0:
        post = Oracle(inst).posterior(s.X[:200_000], moments=True)
        out["pool004_oracle_vs_closed_form"] = {
            "max_abs_mean": float(np.max(np.abs(post.mean - m[:200_000]))),
            "max_abs_var": float(np.max(np.abs(post.var - 1 / lam)))}
r = np.concatenate(r_all)
N = r.size
out["pool004_closed_form_N"] = N
out["pool004_r_mean_z"] = float(r.mean() * np.sqrt(N))
out["pool004_r_var"] = float(r.var())
out["pool004_r_var_z"] = float((r.var() - 1) / np.sqrt(2 / N))
out["pool004_r_ks_p"] = float(stats.kstest(r, "norm").pvalue)
out["pool004_pit_mean_z"] = float((stats.norm.cdf(r).mean() - 0.5) / np.sqrt(1 / 12 / N))
out["pool004_seconds"] = round(time.time() - t0, 1)
print(json.dumps(out), flush=True)

# ---- 2. residuals on every card
res = {}
all_mean_z, all_sd_z = [], []
for path in sorted(glob.glob("instances/*.json")):
    t0 = time.time()
    iid = os.path.basename(path)[:-5]
    inst = Instance.from_card(json.load(open(path)))
    C = Card(path)
    eps_chunks = []
    for chunk in range(4):
        s = inst.sample(250_000, rng(PUBLIC_TEST_KEY, "audit", "derivation-resid", iid, str(chunk)))
        eps_chunks.append(np.stack([s.Z[:, j] - C.mean_of(j, s.Z) for j in range(C.d)], axis=1))
    E = np.concatenate(eps_chunks)
    N = E.shape[0]
    rec = {"worst_mean_z": 0.0, "worst_sd_z": 0.0, "min_ks_p": 1.0}
    for j in range(C.d):
        sd = C.nodes[j]["noise"]["sd"]
        e = E[:, j]
        mz = float(e.mean() / (sd / np.sqrt(N)))
        kurt = float(C.dists[j].stats(moments="k")) + 3.0  # non-excess kurtosis of the card's distribution
        v = e.var()
        vz = float((v - sd**2) / (sd**2 * np.sqrt((kurt - 1) / N)))
        p = float(stats.kstest(e, C.dists[j].cdf).pvalue)
        all_mean_z.append(mz)
        all_sd_z.append(vz)
        if abs(mz) > abs(rec["worst_mean_z"]):
            rec["worst_mean_z"], rec["worst_mean_node"] = mz, j
        if abs(vz) > abs(rec["worst_sd_z"]):
            rec["worst_sd_z"], rec["worst_sd_node"] = vz, (j, C.nodes[j]["noise"]["family"])
        if p < rec["min_ks_p"]:
            rec["min_ks_p"], rec["min_ks_node"] = p, (j, C.nodes[j]["noise"]["family"])
    rec["seconds"] = round(time.time() - t0, 1)
    res[iid] = rec
    print(iid, json.dumps(rec), flush=True)
amz, asz = np.array(all_mean_z), np.array(all_sd_z)
out["residuals"] = res
out["residual_tests_total"] = int(amz.size)
out["mean_z_abs_gt_4"] = int(np.sum(np.abs(amz) > 4))
out["var_z_abs_gt_4"] = int(np.sum(np.abs(asz) > 4))
out["mean_z_rms"] = float(np.sqrt(np.mean(amz**2)))
out["var_z_rms"] = float(np.sqrt(np.mean(asz**2)))
print(json.dumps({k: v for k, v in out.items() if k != "residuals"}), flush=True)
json.dump(out, open(os.path.join(os.path.dirname(__file__), "check5_power.json"), "w"), indent=1)
