# Generator design panel, round 2 (2026-10-01): exploratory, no design meets the multi-step goal

Same setup as round 1 (public test key, N_train = 3,000, 20k exact-scored inputs), with one change: candidates were judged by the stricter harness `admission.evaluate_candidate_v2`. Its reference includes combined recipes; its rule 2 adds the default spline-logistic and LightGBM; and it reports how much each single model family closes. `panel_reports.json` holds the design reports and the verifier report.

| Design | Multi-step / strict / plan pass rate (own run) | Fresh run | What closes it in one step |
|---|---|---|---|
| interactions_dense | 0.46 / 0.79 / 0.79 | multi-step 0.375, plan 0.83 | degree-2 polynomial logistic, tuned on validation: median 1.04, above 0.8 on 24/24; tuned MLP above 0.8 on 15/24 |
| regime_mixture | 0.08 / 0.17 / 0.21 | not verified | best boosting member: median 0.90 |
| round1_plus_interactions | 0.21 / 0.79 / 0.79 | not verified | degree-2 polynomial logistic: median 0.97-1.07, above 0.8 on 21-24/24 |
| free_design2 | 0.21 / 0.375 / 0.42 | not verified | MLP family: median 0.84 |

**Common pattern.** Whatever single structure a design injects, one model family that matches it closes most of the headroom:
- additive structure (round 1): splines;
- product mechanisms (a degree-2 polynomial logit): polynomial logistic;
- regimes: boosting.

For the reference to reach the structure at all, some recipe family must match it, and an agent can pick that family in one edit. Untested ideas that might break this: curved warps on the interacting parents (unwarp, then multiply), and interactions through saturating units.
