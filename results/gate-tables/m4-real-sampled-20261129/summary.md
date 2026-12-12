# Gate tables `m4-real-sampled-20261129`

- Role: **exploratory; outside BH**; rows labelled 'exploratory' are exploratory readings.
- Selection: `--select sampled-real` (R25: the real-data sampled gates on the fixed 50% loop sample (PREREG.md:680, :1669), each a subset gate compared with k = 1 on its own edits (PREREG.md:843)).
- Evaluator runs: `m3-eval-real`; the tables are in `tables.md` and `tables.csv`.
- Statistics: none computed: each row copies the evaluator's summary.json fields (gates/evaluate.py render's columns and its pairs block); the intervals are the evaluator's own percentile intervals over the B replicates its run used (meta.json settings.bootstrap), as stated per row.

## What this does not show

Each row is the evaluator's per-edit offline comparison against the logged parent (PLAN section 10); it does not show what a gated loop would have done. The intervals are descriptive and enter no test; a gate scored on part of the edits ('subset') is compared with k = 1 on its own edits only, so rows on different edit sets are not paired with each other.

