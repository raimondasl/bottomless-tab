# Generator design panel, round 1 (2026-10-01): exploratory, all four designs rejected

Four independent agents each designed a generator for option B (a multi-step climb), pre-screened it on 24 candidates, and had it re-checked by a separate verifier agent on 24 fresh candidates. All runs used the public test key, N_train = 3,000, 20k exact-scored inputs, and the pre-screen reference grid. `panel_reports.json` holds both reports for each design. The modules are kept as evidence and are not used by the library.

| Design | Pass rate, plan rules, paired (own run / fresh) | Fresh unpaired | Verifier verdict |
|---|---|---|---|
| dense_plus_spikes | 0.375 / 0.25 | 0.08 | reject: one-step climb |
| feature_engineering | 0.25 / 0.17 | 0.00 | reject: one-step climb |
| additive_smooth | 0.67 / 0.58 | 0.17 | reject: one-step climb |
| free_design | 0.46 / 0.58 | 0.125 | reject: one-step climb |

**Common failure.** In every design, one natural edit closes about 100% of the headroom: a spline-logistic model, tuned on the agent's own validation set. The plan's rule 2 checks only default HGB, RF and MLP, so it misses this. For free_design, adding a default spline-logistic to that list leaves 1/24 passing.

**Diagnosis.** The Bayes logit is essentially additive (a GAM), and the reference library's best recipe is a GAM. So the counted headroom is exactly what one spline edit achieves. A multi-step climb needs non-additive structure: interactions, and signal spread obliquely across many features. It also needs a reference library that can combine families.
