"""Resolution of the sampled-label checks: how large an oracle modelling error do they detect?

Rows and labels are sampled from the TRUE admitted card. A deliberately wrong oracle is built from a perturbed copy
of the card (one noise sd multiplied by a factor). For each perturbation: max and mean |dP| against the true oracle,
the induced error in the Bayes log-loss T, and the same statistics the audit's e2e check uses (calibration z,
reliability chi-square p, sampled-vs-exact log-loss z, latent-PIT KS p on 50k and on all rows).
Usage: uv run python power_check.py <card> <n>
"""

import copy
import json
import sys

import numpy as np
from scipy import stats

from bottomless import risk
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

path, n = sys.argv[1], int(sys.argv[2])
card = json.load(open(path))
inst = Instance.from_card(card)
t = inst.target
s = inst.sample(n, rng(PUBLIC_TEST_KEY, "audit", "evidence", "power", inst.instance_id, str(n)))
P0, _ = Oracle(inst).class_probs(s.X)
T0 = risk.exact_log_loss_rows(P0, P0).mean()
child = inst.children(t)[0]


def stats_for(P, u):
    y = s.y
    onehot = np.eye(inst.n_classes)[y]
    zc = float(((onehot - P).sum(0) / np.sqrt((P * (1 - P)).sum(0)))[1])
    p1 = P[:, 1]
    edges = np.quantile(p1, np.linspace(0, 1, 11))
    idx = np.clip(np.searchsorted(edges, p1, side="right") - 1, 0, 9)
    chi2 = 0.0
    for b in range(10):
        m = idx == b
        chi2 += ((y[m] == 1).sum() - p1[m].sum()) ** 2 / (p1[m] * (1 - p1[m])).sum()
    d = risk.log_loss_rows(y, P) - risk.exact_log_loss_rows(P, P)
    zll = float(d.mean() / (d.std(ddof=1) / np.sqrt(n)))
    return {"class1_z": round(zc, 2), "reliability_chi2_p": float(stats.chi2.sf(chi2, 10)), "ll_z": round(zll, 2),
            "pit_ks_p_50k": float(stats.kstest(u[:50_000], "uniform").pvalue),
            "pit_ks_p_all": float(stats.kstest(u, "uniform").pvalue)}


u0 = Oracle(inst).posterior(s.X, breaks=s.Z[:, t][:, None]).cdf[:, 0]
results = {"card": path, "n": n, "T_bayes": float(T0), "unperturbed": stats_for(P0, u0)}
for where in ("target", "child"):
    node = t if where == "target" else child
    for f in (1.01, 1.03, 1.1):
        c2 = copy.deepcopy(card)
        c2["nodes"][node]["noise"]["sd"] *= f
        wrong = Instance.from_card(c2)
        P, _ = Oracle(wrong).class_probs(s.X)
        u = Oracle(wrong).posterior(s.X, breaks=s.Z[:, t][:, None]).cdf[:, 0]
        dP = np.abs(P - P0)[:, 1]
        dT = float(risk.exact_log_loss_rows(P, P0).mean() - T0)  # T of the true Bayes predictor scored with the wrong P
        results[f"{where}_sd_x{f}"] = {"max_dP": float(dP.max()), "mean_dP": float(dP.mean()),
                                       "T_error_for_bayes_predictor": dT, **stats_for(P, u)}
print(json.dumps(results, indent=1))
