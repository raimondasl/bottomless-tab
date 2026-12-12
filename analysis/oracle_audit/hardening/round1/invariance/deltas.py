"""Empirical effect of the old -> new P change on every derived statistic the three recorded summaries print, computed
with the repo's own functions on the 20,000-row comparison (arrays_*.npz) of each card. Proxies stand in for the
models / attack votes (fixed across old and new, so only P changes)."""
import glob, json, os, sys
import numpy as np
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
from bottomless import risk
from bottomless.admission import exact_moments, headroom_stats, loss_matrix
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
from controls.c1 import ll_su, soft_proba
from controls.k1_g0 import acc_su
worst = {}
def note(k, v):
    worst[k] = max(worst.get(k, 0.0), float(abs(v)))
for f in sorted(glob.glob(os.path.join(REPO, "instances", "*.json"))):
    inst = Instance.from_card(json.load(open(f)))
    iid, n = inst.instance_id, 20000
    a = np.load(os.path.join(HERE, f"arrays_{iid}.npz"))
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-hardening-verify", "invariance", iid))
    Po, Pn, y = a["P_old"], a["P_new"], s.y
    g = np.random.default_rng(1)
    # K1: T of a vote that ignores x (accuracy) and of a +-0.1 soft vote (log-loss); SU at each n
    lab = g.integers(0, inst.n_classes, n)
    to, tn = Po[np.arange(n), lab].mean(), Pn[np.arange(n), lab].mean()
    note("K1 t_acc", tn - to)
    for nv in (200, 2000, 20000):
        v = to + 5.5 * np.sqrt(to * (1 - to) / nv)
        note("K1 C1-acc SU", acc_su(v, tn, nv) - acc_su(v, to, nv))
    if inst.n_classes == 2:
        F = soft_proba(g.choice([-1.0, 1.0], n), 0.1)
        lo_, ln_ = risk.exact_log_loss_rows(Po, F).mean(), risk.exact_log_loss_rows(Pn, F).mean()
        note("K1 C1-ll SU", ll_su(lo_ + 0.01, ln_, 0.1, 20000) - ll_su(lo_ + 0.01, lo_, 0.1, 20000))
    # oracle-G0: calibration z, Bayes sampled log-loss, entropy gap, model minus Bayes (+ z), exact excess, PIT KS
    oh = np.eye(inst.n_classes)[y]
    z = lambda P: (oh - P).sum(0) / np.sqrt((P * (1 - P)).sum(0))
    note("G0 calib z", np.max(np.abs(z(Pn)) - np.abs(z(Po))))
    bo, bn = risk.log_loss_rows(y, Po), risk.log_loss_rows(y, Pn)
    note("G0 Bayes sampled log-loss (per-row max)", np.max(np.abs(bn - bo)))
    note("G0 Bayes sampled log-loss (mean)", bn.mean() - bo.mean())
    note("G0 sampled minus exact", (bn - risk.exact_log_loss_rows(Pn, Pn)).mean() - (bo - risk.exact_log_loss_rows(Po, Po)).mean())
    Fm = 0.7 * Po + 0.3 * Po.mean(0)  # a fixed model
    mo, mn = risk.log_loss_rows(y, Fm) - bo, risk.log_loss_rows(y, Fm) - bn
    note("G0 model minus Bayes", mn.mean() - mo.mean())
    note("G0 model minus Bayes z", mn.mean() / (mn.std(ddof=1) / np.sqrt(n)) - mo.mean() / (mo.std(ddof=1) / np.sqrt(n)))
    ex = lambda P: (risk.exact_log_loss_rows(P, Fm) - risk.exact_log_loss_rows(P, P)).mean()
    note("G0 exact excess", ex(Pn) - ex(Po))
    ko, kn = stats.kstest(a["u_old"], "uniform"), stats.kstest(a["u_new"], "uniform")
    note("G0 PIT KS stat", kn.statistic - ko.statistic)
    note("G0 PIT KS p", kn.pvalue - ko.pvalue)
    # admission: R_bayes, model risks, headroom stats at n_val 2000, closures, bayes_gap, Bayes 0/1 risk
    rb = lambda P: exact_moments(P, loss_matrix(P, "log_loss"))[0]
    note("ADM R_bayes", rb(Pn) - rb(Po))
    Ls, Lr, Lm = loss_matrix(0.4 * Po + 0.6 * Po.mean(0), "log_loss"), loss_matrix(Fm, "log_loss"), loss_matrix(0.9 * Po + 0.1 * Po.mean(0), "log_loss")
    ho, hn = headroom_stats(Po, Ls, Lm, 2000), headroom_stats(Pn, Ls, Lm, 2000)
    for k in ("headroom", "R_ref", "se2000_paired", "h_over_se_paired", "h_over_se_unpaired", "mc_se_headroom"):
        note(f"ADM {k}", hn[k] - ho[k])
    clos = lambda P, h: (exact_moments(P, Ls)[0] - exact_moments(P, Lr)[0]) / h
    note("ADM closure", clos(Pn, hn["headroom"]) - clos(Po, ho["headroom"]))
    note("ADM bayes_gap", (hn["R_ref"] - rb(Pn)) - (ho["R_ref"] - rb(Po)))
    re = lambda P: exact_moments(P, loss_matrix(P, "error"))[0]
    note("ADM Bayes 0/1 risk", re(Pn) - re(Po))
for k, v in worst.items():
    print(f"{k:42s} max over 12 cards: {v:.2e}")
