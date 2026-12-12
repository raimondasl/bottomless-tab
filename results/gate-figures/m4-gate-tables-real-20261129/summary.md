# Gate tables `m4-gate-tables-real-20261129`

- Role: **descriptive**; rows labelled 'exploratory' are exploratory readings.
- Selection: `--select all` (every gate and pair).
- Evaluator runs: `m4-eval-real-all-20261129`; the tables are in `tables.md` and `tables.csv`.
- Statistics: none computed: each row copies the evaluator's summary.json fields (gates/evaluate.py render's columns and its pairs block); the intervals are the evaluator's own percentile intervals over the B replicates its run used (meta.json settings.bootstrap), as stated per row.

## What this does not show

Each row is the evaluator's per-edit offline comparison against the logged parent (PLAN section 10); it does not show what a gated loop would have done. The intervals are descriptive and enter no test; a gate scored on part of the edits ('subset') is compared with k = 1 on its own edits only, so rows on different edit sets are not paired with each other.

