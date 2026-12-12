# Generator design panel, round 3 (2026-10-02): two designs meet the multi-step bar (exploratory)

The setup matches rounds 1-2 (public test key, N_train = 3,000, 20k exact-scored inputs), with two differences.

**The harness.** Candidates were judged by `admission.evaluate_candidate_v3`:
- rule 2 and the single-family closures also cover degree-2 polynomial logistic and power-transformed logistic;
- the reference includes transform + interaction recipes.

**The verifiers' probes.** Every design with at least 25% multi-step passes was re-run on 24 fresh ids, and the verifier also ran honest probes: single edits and two-edit combinations, each tuned on a 2,000-row validation draw with sampled labels, never on truth. `panel_reports.json` holds the full reports.

| Design | Multi-step pass (own / fresh) | Best honest single edit: median closure (above 0.8) | Two-edit route: median closure (at least 0.8) | Verifier verdict |
|---|---|---|---|---|
| free_design3 | 24/24 / 24/24 | tuned LightGBM 0.58 (0/24) | log or power transform + poly2: 1.00-1.04 (24/24); power + MLP 0.93 | meets the bar; recognisable; thin rule-2 margin under tuned boosting |
| warp_then_interact | 20/24 / 23/24 | tuned LightGBM 0.65 (0/24) | unwarp + poly2: 1.00-1.02 (24/24) | meets the bar; recognisable; short climb, same shape on every task |
| heterogeneous | 22/24 / 24/24 | tuned LightGBM 0.79-0.81 (9-13/24) | power + poly2 0.88 (24/24) | borderline: honestly tuned boosting nearly closes it |
| saturating_interactions | 21/24 / 23/24 | MLP with strong L2, no early stopping: 0.97 (23/24) | spline + pairs 0.99 | fails the adversarial test (one MLP edit) |

**Mechanism of the two passing designs.** Interacting features are observed only through strong curved warps. A transform alone stays linear, polynomial features on the raw columns are mis-specified, and trees are warp-invariant but fit the dense linear part poorly. Only transform + interactions reaches the reference. The most rewarding first step (boosting, about 0.6) is a dead end, because reaching about 1.0 means abandoning trees.

**Caveats** (from the verifiers):
1. **Two families is not two proposals.** "Log the skewed columns + PolynomialFeatures" fits in one diff, and summary statistics make the skewed columns, and so the transform step, obvious.
2. **The reference library must include transform + polynomial recipes.** PLAN §5.1's library (LightGBM, ExtraTrees, MLP, spline-logistic) has none, so under it the headroom would shrink to what boosting reaches.
3. **Sinh (zero-mean) warps are not unwarped by Yeo-Johnson.** Variants using them need a QuantileTransformer + poly2 recipe.
