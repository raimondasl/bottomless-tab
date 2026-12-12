# Figure 4 `m4-fig4-20261129`: transfer of the gate ranking

- Role: **descriptive**.
- Inputs: `results/g3/g3-confirmatory/g3.json` (its tau row), SCM `m4-eval-scm-all-20261129`, real `m4-eval-real-all-20261129`.
- Statistic: Kendall's tau-b per stratum between the SCM and the real matched_dfpr points of tau's six gates after B4's rounding, as post_freeze.tau computes it (post_freeze.kendall_tau_b), checked against g3.json; the ranks are for display (RANK_RULE).
- Checks: tau-b per stratum recomputed from the summaries' rounded points by post_freeze.kendall_tau_b and g3_rederive.kendall_b equals g3.json's per-stratum values to 1e-12, and their rounded mean its bootstrap point.
- Ranks: each side's rank of tau's six gates by matched_dfpr after B4's rounding (post_freeze.r12), 1 = the lowest (the best, as H3's 'lowest'), tied values sharing their average rank (scipy.stats.rankdata, method 'average'). Claude's choice, for display only.
- Files: `figure4.svg`, `figure4.json` (the plotted numbers).

## What this does not show

Descriptive: the scatter shows the full-sample points behind H4's tau, decided at G3 (g3.json); the ranks are display only and the per-gate intervals are each side's evaluator intervals, not a joint interval for tau.

