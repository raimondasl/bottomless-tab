# comment 94: how the accepted edits' true gain splits

**Role: exploratory, descriptive (not pre-registered; no test; not in Holm or BH).** The researcher asked for it on the draft (comment 94). The statistic was recorded before it was first computed (results/decisions.md, 2026-12-04 (evening): the gain split, recorded before first use).

Run `m4-gain-split-20261204`, from `results/loops/m2-f1-grid/loops.jsonl` (sha256 `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a`) and the raw records of 360 loops (digest `20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8`). The loops, reads and edits are R23's; B = 2,000.

## The statistic (verbatim)

> **The gain split** (comment 94 on the draft; exploratory: not pre-registered): at each n ∈ {200, 2,000, 20,000}, over the loops and reads of R23 (`analysis/m4_fpr_slow.py`: the luna F1 grid's loops in `results/loops/m2-f1-grid/loops.jsonl`, up to the read at K = 100), each accepted edit's true gain is its logged full-set ΔT over its parent (`dT_ll`, in nats) divided by its loop's SU (σ0_ll / √n), and its class is its logged label: truly improving when ΔT > δ, a false promotion otherwise. The share is Σ true gain of the truly improving edits / Σ true gain of all accepted edits, pooled over the loops (a ratio of sums in SU, as the true share E6 is pooled), with the class counts and each class's mean true gain per edit beside it. Its 95% interval is the percentile interval of the two-stage cluster bootstrap (instances, then loops within each drawn instance) at B = 2,000, seed 20261016, from the seed string `20261016/gain-split/n<n>`. It is described, never tested.

- *Estimator:* share_n = Σ_loops Σ_(accepted, label true) dT_ll / SU_loop ÷ Σ_loops Σ_(accepted) dT_ll / SU_loop, SU_loop = σ0_ll / √n; the class counts and Σ per class beside it.
- *Interval:* two-stage cluster bootstrap per n (inference.stream_weights: instances with replacement, then loops with replacement within each drawn instance), B replicates from the seed string 20261016/gain-split/n<n>; the share on the replicates by inference._ratio; a replicate whose Σ true gain of all accepted edits is ≤ 0 is undefined, dropped and counted; the equal-tailed 95% percentile interval of the defined replicates (inference.Boot.interval).
- *SE:* the SD (ddof = 1) of the defined replicates; none with fewer than 2 defined replicates.

## Readings

| n | loops | accepted | truly improving | false promotions | Σ true gain, SU: improving | false | all | mean per loop, SU | mean per edit, SU: improving | false | share carried by the improving edits | 95% interval | SE | undefined |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| 200 | 120 | 4036 | 1202 | 2834 | 332.4838 | 0.1799 | 332.6636 | 2.7722 | 0.2766 | 0.0001 | 0.9995 | [0.9820, 1.0218] | 0.0102 | 0 of 2,000 |
| 2,000 | 120 | 3809 | 1160 | 2649 | 1068.5526 | 32.3591 | 1100.9117 | 9.1743 | 0.9212 | 0.0122 | 0.9706 | [0.9629, 0.9777] | 0.0038 | 0 of 2,000 |
| 20,000 | 120 | 4183 | 1153 | 3030 | 3320.6271 | 141.0769 | 3461.7040 | 28.8475 | 2.8800 | 0.0466 | 0.9592 | [0.9477, 0.9683] | 0.0052 | 0 of 2,000 |

Nats sums (improving, false): n = 200: 13.014079, 0.002253; n = 2,000: 13.228427, 0.400341; n = 20,000: 13.006352, 0.551197.
Loops left out: none.

## Cross-check against R23's summary

- n = 200: accepted 4036 here, 4036 there; false 2834 here, 2834 there; agree: yes.
- n = 2,000: accepted 3809 here, 3809 there; false 2649 here, 2649 there; agree: yes.
- n = 20,000: accepted 4183 here, 4183 there; false 3030 here, 3030 there; agree: yes.

## What this does not show

- It is exploratory and descriptive: no claim was registered for it, and no test is made.
- It describes how the true gain the loops kept is spread over their accepted edits. It does not say which edits a loop could have told apart without the truth.
- It covers greedy acceptance under full-score feedback (F1) by one proposer (gpt-6-luna, D1, K = 100) on this design's SCM tasks. It says nothing about other arms, proposers or real data.
- Its interval reflects resampling of this design's instances and loops at B = 2,000, not uncertainty about other instance families.

## Claude's readings

1. Loops and edits (Claude's reading): the loops, the reads and the accepted edits are R23's, taken by its own functions (m4_fpr_slow.select and read_counts), so the counts here equal Table 2's FPR counts; a loop left out there is left out here.
2. Units (Claude's reading): the gains are summed in SU, each loop's ΔT divided by its own σ0_ll / √n, because the true share E6 and Table 2's true gain are ratios and means in SU. The nats sums are reported beside them.
3. Unit order (Claude's reading): within each n the loops are sorted by (instance, namespace, draw, loop id) before resampling, as R23 sorts them.

## Provenance

- git commit `7b57b162e514ac520b0c5941a70962a3576353e5`, dirty (tracked) False, untracked code False; PREREG.md sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`.
- `analysis/m4_gain_split.py` sha256 `f58b0d5946d4f46b68afa1daaf5f6c8865f0bb4a3b284a496028f64b20b11e83`.
- `analysis/m4_fpr_slow.py` sha256 `0888f6fb9366215ba8ea9bac437579c09040efd2b61a8422f0a5983afe50aa24`.
- Command (effective: rebuilt from the parsed arguments, defaults filled in): `uv run python -m analysis.m4_gain_split --run-id m4-gain-split-20261204 --loops results/loops/m2-f1-grid/loops.jsonl --raw-root results/raw/loops --out results/m4-gain-split/m4-gain-split-20261204 --fpr-summary results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json`.
