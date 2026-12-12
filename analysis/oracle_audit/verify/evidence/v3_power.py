"""Skeptic re-check of V3: which deliberately wrong oracles pass the committed G0 rules (analysis/oracle_g0.py)?

Rows/labels come from the TRUE card. Rules applied exactly as oracle_g0.py words them:
  PIT: KS p > 0.01 on n_pit rows; calibration: |z| < 5 per class on n_test rows; entropy match:
  |mean(sampled LL) - mean(exact LL)| <= 3 SE on n_test rows.
For each wrong oracle: max/mean |dP|, the T error of the Bayes predictor (T_wrong(P0) - T_true(P0)), and
KL = T_true(P_wrong) - T_true(P0) (what a no-beat-Bayes test would have to resolve).
Wrong oracles: child noise sd x1.10; target noise sd x1.03; a child mechanism scale x1.05; one child's factor
dropped from the posterior (a derivation-type error).
Usage: uv run python v3_power.py <card> <n_test> <n_pit>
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

path, n_test, n_pit = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
card = json.load(open(path))
inst = Instance.from_card(card)
t = inst.target
test = inst.sample(n_test, rng(PUBLIC_TEST_KEY, "audit", "verify-evidence", "power", inst.instance_id, "test"))
pit = inst.sample(n_pit, rng(PUBLIC_TEST_KEY, "audit", "verify-evidence", "power", inst.instance_id, "pit"))
P0, _ = Oracle(inst).class_probs(test.X)
T0 = risk.exact_log_loss_rows(P0, P0).mean()
ch = inst.children(t)


def rules(o):
    P, _ = o.class_probs(test.X)
    u = o.posterior(pit.X, breaks=pit.Z[:, t][:, None]).cdf[:, 0]
    onehot = np.eye(inst.n_classes)[test.y]
    z = (onehot - P).sum(axis=0) / np.sqrt((P * (1 - P)).sum(axis=0))
    gap, gap_se = risk.mean_and_se(risk.log_loss_rows(test.y, P) - risk.exact_log_loss_rows(P, P))
    ks_p = float(stats.kstest(u, "uniform").pvalue)
    out = {"max_dP": float(np.abs(P - P0).max()), "mean_dP": float(np.abs(P - P0)[:, 1].mean()),
           "T_err_bayes": float(risk.exact_log_loss_rows(P, P0).mean() - T0),
           "KL": float(risk.exact_log_loss_rows(P0, P).mean() - T0),
           "pit_ks_p": ks_p, "calib_z_max": float(np.abs(z).max()), "entropy_gap_over_se": float(gap / gap_se),
           "passes_pit": ks_p > 0.01, "passes_calib": bool(np.all(np.abs(z) < 5)),
           "passes_entropy": bool(abs(gap) <= 3 * gap_se)}
    out["passes_all"] = out["passes_pit"] and out["passes_calib"] and out["passes_entropy"]
    return out


res = {"card": path, "n_test": n_test, "n_pit": n_pit, "T_bayes": float(T0), "children": ch,
       "true": rules(Oracle(inst))}


def perturbed(mut):
    c2 = copy.deepcopy(card)
    mut(c2)
    return Oracle(Instance.from_card(c2))


res["child_sd_x1.10"] = rules(perturbed(lambda c: c["nodes"][ch[0]]["noise"].__setitem__(
    "sd", c["nodes"][ch[0]]["noise"]["sd"] * 1.10)))
res["target_sd_x1.03"] = rules(perturbed(lambda c: c["nodes"][t]["noise"].__setitem__(
    "sd", c["nodes"][t]["noise"]["sd"] * 1.03)))
res["child_mech_scale_x1.05"] = rules(perturbed(lambda c: c["nodes"][ch[0]]["mechanism"].__setitem__(
    "scale", c["nodes"][ch[0]]["mechanism"]["scale"] * 1.05)))
if len(ch) > 1:
    # derivation-type error: the posterior omits the LAST child's factor
    wrong = Instance.from_card(copy.deepcopy(card))
    keep = ch[:-1]
    wrong.children = lambda j, _k=keep, _t=t, _f=wrong.children: _k if j == _t else _f(j)
    res["drop_last_child"] = rules(Oracle(wrong))
print(json.dumps(res, indent=1))
