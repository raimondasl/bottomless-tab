# R23: greedy's false-promotion rate at each n

**Role: descriptive (no test; not in Holm or BH).** "Falls only slowly with n" is outside Holm and BH (`PREREG.md:124`, `:151`) and stays descriptive (`PREREG.md:1159`). It is pre-specified, not exploratory, and is described, never tested.

Run `m4-fpr-slow-20261129`, from `results/loops/m2-f1-grid/loops.jsonl` (sha256 `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a`). The setting is `F1/D1/K100/luna-flex` in namespace `main`, with the read at K = 100 and B = 2,000 bootstrap replicates.

## The statistic (`results/decisions.md:5998`, verbatim)

> **The FPR statistic** for "falls only slowly with n" (`PREREG.md:99`): E4 (`PREREG.md:701`, "FPR = P(ΔT ≤ δ | accepted)") at each n over that n's 120 luna F1 loops: the share of their accepted edits, up to the read at K = 100 and pooled over the loops, whose full-set ΔT ≤ δ, with δ as PREREG sets it, and with the count of such edits beside it. Its 95% interval is the percentile interval of the two-stage cluster bootstrap (instances, then loops within each drawn instance, `PREREG.md:1098`) at B = 2,000, seed 20261016 (`inference.BOOTSTRAP` and `SEED`), from the seed string `20261016/fpr-slow/n<n>` (Claude's choice). It is described, never tested.

- *Estimator:* FPR_n = Σ n_accepted_false / Σ (n_accepted − n_accepted_unresolved) over the done loops' reads at K = 100 (each read's own counts), pooled over the loops; with Σ n_accepted_false beside it.
- *Interval:* two-stage cluster bootstrap per n (inference.stream_weights: instances with replacement, then loops with replacement within each drawn instance), B replicates from the seed string 20261016/fpr-slow/n<n>; the ratio on the replicates by inference._ratio; a replicate with no resolved accepted edit is undefined, dropped and counted; the equal-tailed 95% percentile interval of the defined replicates (inference.Boot.interval).
- *SE:* the SD (ddof = 1) of the defined replicates; none with fewer than 2 defined replicates.
- *Cross-n statistic:* none: results/decisions.md:5998 states no cross-n statistic, so no difference or ratio between the n values is computed.

## Readings

| n | loops | instances | accepted edits (resolved) | false (ΔT ≤ δ) | FPR | 95% interval | SE | undefined replicates | seed string |
|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 200 | 120 | 12 | 4036 | 2834 | 0.7022 | [0.6684, 0.7326] | 0.0163 | 0 of 2,000 | `20261016/fpr-slow/n200` |
| 2,000 | 120 | 12 | 3809 | 2649 | 0.6955 | [0.6638, 0.7253] | 0.0161 | 0 of 2,000 | `20261016/fpr-slow/n2000` |
| 20,000 | 120 | 12 | 4183 | 3030 | 0.7244 | [0.6970, 0.7483] | 0.0134 | 0 of 2,000 | `20261016/fpr-slow/n20000` |

Unresolved accepted edits left out of the denominator: 0 at n = 200, 0 at n = 2,000, 0 at n = 20,000.
Loops left out: none.

## Cross-check against the SCM gate evaluation

Greedy's `native_fpr` per n in `results/gates/m2-eval-scm/summary.json` (stratum `n=<n>`). Two values within 1e-12 agree. This is a consistency check of one edit set counted two ways, not an independent re-derivation.

- n = 200: this reading 0.7022, the evaluator's 0.7022; difference +0.00e+00; agree: yes; edits 4036 here, 4036 there (same count: yes).
- n = 2,000: this reading 0.6955, the evaluator's 0.6955; difference +0.00e+00; agree: yes; edits 3809 here, 3809 there (same count: yes).
- n = 20,000: this reading 0.7244, the evaluator's 0.7244; difference +0.00e+00; agree: yes; edits 4183 here, 4183 there (same count: yes).

## Context

PREREG.md:99: "The false-promotion rate falls only slowly with n. REUSE's best-of-K made 75 → 71 false promotions from n = 2k to 10k." That prediction is what this reading describes; REUSE's figures are cited as `PREREG.md:99` cites them.

## What this does not show

- It is no test, and it does not judge whether the rate falls only slowly. No cross-n statistic and no threshold for "slowly" is defined (results/decisions.md:5998), so the per-n readings are described side by side only.
- It is not comparable with REUSE's 75 → 71, which are counts of false promotions by best-of-K in another setting (n = 2k to 10k). These are rates among greedy-accepted edits on these loops.
- It covers greedy acceptance under full-score feedback (F1) by one proposer (gpt-6-luna, D1, K = 100) on this design's SCM instances. It says nothing about gated arms, other proposers or feedback arms, or real data.
- Its interval reflects resampling of this design's instances and loops at B = 2,000, not uncertainty about other instance families.

## Claude's readings

1. Unit order (Claude's reading): within each n the loops are sorted by (instance, namespace, draw, loop id) before resampling, so the replicates do not depend on the order of the file's lines (as analysis/online_fpr.py orders its cells).
2. Unresolved accepted edits (Claude's reading): the denominator leaves them out (the build spec's formula). loop_summary counts n_accepted_false as label false over every accepted edit (analysis/loop_summary.py:636), so an unresolved one logged false would stay in the numerator. The harness never leaves an accepted edit unresolved: harness/loop.py:819-823 fails a would-be-accepted proposal whose completion fails, and only a proposal that is not accepted keeps the status unresolved. So on harness records the unresolved count is 0 and the two agree. A read whose false count exceeds its resolved count refuses, and the unresolved count is reported per n (accepted_unresolved).
3. Loops left out (Claude's reading): a line that is not done, or is done with no read at K = 100, is left out and counted by reason per n (left_out). Truncated reads are kept, since the statistic names no exclusion. The one exception is a read the truncated-K rule exclude left with no incumbent (harness/rules.py:397-398): loop_summary writes no counts for it (analysis/loop_summary.py:619-637), so it is left out and counted as excluded truncated read (or no incumbent at K = 100 if it is not marked truncated). A read that has an incumbent but no counts refuses, and a line of another setting, namespace or n refuses the whole file.
4. On main (Claude's reading): the cross-check is made only when the evaluator's summary.json is in this checkout, tracked by git and unchanged against HEAD. Otherwise its status says why: absent, not committed or unreadable.

## Provenance

- git commit `64463eac4b76cb493c2d0899ac2612e42febc691`, dirty (tracked) False, untracked code False; PREREG.md sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`.
- `analysis/m4_fpr_slow.py` sha256 `0888f6fb9366215ba8ea9bac437579c09040efd2b61a8422f0a5983afe50aa24`.
- Command (effective: rebuilt from the parsed arguments, defaults filled in): `uv run python -m analysis.m4_fpr_slow --run-id m4-fpr-slow-20261129 --loops results/loops/m2-f1-grid/loops.jsonl --K 100 --B 2000 --out results/m4-fpr-slow/m4-fpr-slow-20261129 --eval-summary results/gates/m2-eval-scm/summary.json`.
