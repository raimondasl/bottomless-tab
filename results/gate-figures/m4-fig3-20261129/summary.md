# Figure 3 `m4-fig3-20261129`: gate ROC and FPR at matched acceptance

- Role: **descriptive**, except the curves and dots labelled exploratory: Real side, train_cv, fresh_seed, fresh_agent_recovery, occam_B32 (dashed: the shared loop sample): exploratory; outside BH (PREREG.md:680).
- Evaluator runs: SCM `m4-eval-scm-all-20261129` (B = 2000), real `m4-eval-real-all-20261129` (B = 2000); ROC folders `results/raw/gate-figures/m4-gate-roc-scm-20261129` and `results/raw/gate-figures/m4-gate-roc-real-20261129`.
- Panels: SCM n=200, n=2000, n>=2000; real n=200, n=2000 (no real n >= 2,000 pool).
- Encoding: figure 3's ROC curves: greedy (dV) in the secondary ink, solid; the six gates scored on every accepted edit (post_freeze.EVERY_EDIT) in categorical slots 1-6, solid; the four gates of the shared loop sample (post_freeze.SAMPLED, on their own edits) in slots 1-4, dashed. The dot plot: one series (slot 1), a hollow dot for a gate scored on part of the stratum's edits (edit_set 'subset'). Claude's choice.
- Drawing: drawing only (Claude's choice): a ROC vertex is drawn unless it lies within 0.001 in both FPR and TPR of the last vertex drawn (about a quarter of a pixel at the panel size); the first and last vertices are always drawn. roc.json keeps every vertex, and every AUC is the evaluator's.
- Files: `figure3.svg`, `figure3.json` (the plotted numbers; each curve and dot with its label).

## What this does not show

The curves have no interval, and the dot plot's intervals are the evaluator's 95% percentile intervals, which enter no test. Subset gates are on their own edits. It does not show what a gated loop would have done.

