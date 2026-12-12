"""End-to-end calibration check of the production oracle on an admitted card (audit, lens: verification evidence).

Samples n labelled rows from the card with a public-key audit stream, computes the oracle's P(y|x) and the
latent PIT u = F(z_true | x), and checks:
  - per-class calibration z = sum(onehot - P) / sqrt(sum P(1-P));
  - binned reliability over 10 equal-width bins and 10 equal-count bins of P(y=1|x) (chi-square, df = 10);
  - mean sampled-label log-loss of P vs mean exact log-loss -sum_k P log P (clipped as in risk.py, and unclipped),
    with the exact conditional SE and the empirical SE; same for Brier and 0-1 error;
  - KS of the latent PIT (PLAN G0 criterion 1 asks KS p > 0.01 on 50k rows), on the first 50k rows and on all n;
  - the oracle's own error estimates and panel counts.
Usage: uv run python e2e_check.py <card path> <n rows>
"""

import json
import sys
import time
import warnings

import numpy as np
from scipy import stats

from bottomless import risk
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

warnings.filterwarnings("error", message=".*estimated error above.*")  # an over-budget row must not pass silently

path, n = sys.argv[1], int(sys.argv[2])
inst = Instance.from_card(json.load(open(path)))
t0 = time.perf_counter()
s = inst.sample(n, rng(PUBLIC_TEST_KEY, "audit", "evidence", inst.instance_id, str(n)))
t_sample = time.perf_counter() - t0

ora = Oracle(inst)
t0 = time.perf_counter()
P, err = ora.class_probs(s.X)
t_P = time.perf_counter() - t0
t0 = time.perf_counter()
post = ora.posterior(s.X, breaks=s.Z[:, inst.target][:, None])
t_pit = time.perf_counter() - t0
u = post.cdf[:, 0]

K = inst.n_classes
y = s.y
onehot = np.eye(K)[y]
out = {"card": path, "instance": inst.instance_id, "family": inst.family, "n": n,
       "seconds": {"sample": round(t_sample, 1), "class_probs": round(t_P, 1), "pit_posterior": round(t_pit, 1)},
       "label_balance": np.bincount(y, minlength=K).tolist()}

# oracle self-diagnostics
out["oracle_err"] = {"max": float(err.max()), "p99.9": float(np.quantile(err, 0.999)),
                     "rows_gt_1e-10": int((err > 1e-10).sum()), "pit_err_max": float(post.err.max()),
                     "panels_max": int(post.panels.max()), "rows_refined": int((post.panels > 32).sum()),
                     "rowsum_dev_max": float(np.abs(P.sum(1) - 1).max())}

# per-class calibration z
zc = (onehot - P).sum(0) / np.sqrt((P * (1 - P)).sum(0))
out["class_z"] = [round(float(v), 3) for v in zc]


def binned(p1, y1, edges):
    rows = []
    idx = np.clip(np.searchsorted(edges, p1, side="right") - 1, 0, len(edges) - 2)
    for b in range(len(edges) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        v = (p1[m] * (1 - p1[m])).sum()
        z = (y1[m].sum() - p1[m].sum()) / np.sqrt(v) if v > 0 else 0.0
        rows.append({"bin": b, "n": int(m.sum()), "mean_P": round(float(p1[m].mean()), 4),
                     "mean_y": round(float(y1[m].mean()), 4), "z": round(float(z), 3)})
    chi2 = float(sum(r["z"] ** 2 for r in rows))
    return {"bins": rows, "chi2": round(chi2, 2), "df": len(rows), "p": float(stats.chi2.sf(chi2, len(rows))),
            "max_abs_z": max(abs(r["z"]) for r in rows)}


p1 = P[:, 1]
y1 = (y == 1).astype(float)
out["reliability_equal_width"] = binned(p1, y1, np.linspace(0, 1, 11))
out["reliability_equal_count"] = binned(p1, y1, np.quantile(p1, np.linspace(0, 1, 11)))

# sampled vs exact risk of the Bayes predictor itself
def compare(name, sampled, exact, second_moment=None):
    d = sampled - exact
    se_emp = d.std(ddof=1) / np.sqrt(n)
    res = {"sampled_mean": float(sampled.mean()), "exact_mean": float(exact.mean()), "diff": float(d.mean()),
           "se_empirical": float(se_emp), "z_empirical": float(d.mean() / se_emp)}
    if second_moment is not None:
        var_cond = np.maximum(second_moment - exact ** 2, 0.0)
        se_exact = np.sqrt(var_cond.sum()) / n
        res["se_exact_conditional"] = float(se_exact)
        res["z_exact_conditional"] = float(d.mean() / se_exact)
    return res

ll_s = risk.log_loss_rows(y, P)
ll_e = risk.exact_log_loss_rows(P, P)
out["log_loss_clipped"] = compare("ll", ll_s, ll_e, risk.exact_log_loss_second_moment_rows(P, P))
Pc = np.clip(P, 1e-300, None)
ll_su = -np.log(Pc[np.arange(n), y])
ll_eu = -(P * np.log(Pc)).sum(1)
out["log_loss_unclipped"] = compare("llu", ll_su, ll_eu, (P * np.log(Pc) ** 2).sum(1))
out["brier"] = compare("brier", risk.brier_rows(y, P), risk.exact_brier_rows(P, P))
e_s, e_e = risk.error_rows(y, P), risk.exact_error_rows(P, P)
out["error"] = compare("err", e_s, e_e, e_e)  # Bernoulli: E[l^2|x] = E[l|x]

# latent PIT
for m in (50_000, n):
    if m > n:
        continue
    ks = stats.kstest(u[:m], "uniform")
    out[f"pit_ks_{m}"] = {"D": float(ks.statistic), "p": float(ks.pvalue),
                          "mean_u_z": float((u[:m].mean() - 0.5) / np.sqrt(1 / 12 / m))}
# PIT on rows selected by x only (P near 0.5; selecting on x keeps u uniform, selecting on z_true would not)
near = np.abs(p1 - 0.5) < 0.2
ks = stats.kstest(u[near], "uniform")
out["pit_ks_P_in_0.3_0.7"] = {"rows": int(near.sum()), "D": float(ks.statistic), "p": float(ks.pvalue)}

print(json.dumps(out, indent=1))
