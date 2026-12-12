# Non-grid gate reading `m4-nongrid-gates-20261129` (exploratory)

**Exploratory.** Role: exploratory gate reading on non-grid edits (PREREG.md:1159). A gate reading on edits outside the gate evaluation (PREREG.md:803, :1048); it decides no claim and sits outside Holm and BH.

- Input run: `m2-d2`; 40 loops used, skipped {}, outside the grid by {"disclosure D2": 40}.
- PREREG: `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d` (sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`).
- Loops read: every done loop of the input run whose arm is F1 and whose proposer is an LLM, and which the frozen scope of the gate evaluation (the luna F1 grid: D1, K = 100, proposer model exactly gpt-6-luna; gates.common.scope_miss) leaves out; a loop of a gated arm, of any other arm, with a non-LLM proposer (the controls) or of the grid is refused. EvalSettings' scope fields keep the grid's frozen values and are not applied here (they act only in gates.evaluate.load_loops, which this module does not call).
- Gates: the score-only gates (greedy, effect_size_k0.5, effect_size_k1, effect_size_k2, split_validation, thresholdout, reuse, reuse_sign, bonferroni, bonferroni_mcnemar) on every edit by `accepted` (gates.evaluate.build_table, no external results); reference gate `effect_size_k1`; matched acceptance: each stratum's share accepted by the reference gate, ties at the threshold accepted fractionally.
- Bootstrap: 2000 replicates, 95% percentile intervals, one joint two-stage draw for every stratum (instances, then (instance, draw) cells); seed string `20261016/bootstrap/scm/joint`, the grid evaluation's frozen string, reused (disclosed).

## What this does not show

- Exploratory: these edits are outside the gate evaluation (PREREG.md:803, :1048, :1159); the reading decides no claim, sits outside Holm and BH, and is no test of any hypothesis.
- Each comparison is per edit against the logged parent (PLAN §10's offline approximation); it does not show what a gated loop would have done.
- Only the score-only gates are read: the judge, fresh-seed replay, training-CV and Occam gates never ran on these edits, and the Occam-fresh-seed pair is not evaluated.
- K = 300 loops' edits run to K = 300, so their AUC and FPR are not comparable with the grid's K = 100 edit set.
- F0, F3 and control edits are not read: F0 and F3 loops are not of the F1 arm, the controls' proposers are not LLMs, and their edit sets are for the researcher to define.
- A comparison of GLM-5.3 with luna is a model comparison, for the publication only (CLAUDE.md, "Employer sensitivity").
- The bootstrap draws from the same seeded stream as the grid's evaluation: the joint draw reuses the frozen 'scm' seed string of the grid's evaluation (20261016/bootstrap/scm/joint); acceptable for an exploratory reading, and disclosed.

## n=2000

1047 edits with resolved labels (0 unresolved), 40 loops, 40 (instance, draw) cells, 4 instances; share with dT > delta 0.325.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 1047 | 0.975 [0.961, 0.994] | 0.646 | 0.501 [0.441, 0.558] | -0.025 [-0.041, -0.010] | 0.998 [0.994, 1.001] | 1.000 | 0.675 |
| effect_size_k0.5 | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.806 | 0.611 |
| effect_size_k1 | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.646 | 0.527 |
| effect_size_k2 | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.449 | 0.374 |
| split_validation | 1047 | 0.925 [0.877, 0.974] | 0.646 | 0.533 [0.469, 0.582] | 0.006 [-0.009, 0.023] | 0.990 [0.977, 0.999] | 0.733 | 0.587 |
| thresholdout | 1047 | 0.776 [0.718, 0.833] | 0.646 | 0.578 [0.525, 0.627] | 0.052 [0.026, 0.091] | 0.890 [0.836, 0.943] | 0.678 | 0.599 |
| reuse | 1047 | 0.854 [0.806, 0.905] | 0.646 | 0.547 [0.498, 0.591] | 0.021 [-0.001, 0.049] | 0.969 [0.957, 0.982] | 0.000 | n/a |
| reuse_sign | 1047 | 0.835 [0.794, 0.887] | 0.646 | 0.543 [0.499, 0.594] | 0.016 [-0.003, 0.053] | 0.966 [0.948, 0.983] | 0.048 | 0.000 |
| bonferroni | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.296 | 0.210 |
| bonferroni_mcnemar | 1047 | 0.739 [0.684, 0.821] | 0.646 | 0.594 [0.541, 0.632] | 0.067 [0.042, 0.091] | 0.941 [0.906, 0.973] | 0.042 | 0.000 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## pooled

1047 edits with resolved labels (0 unresolved), 40 loops, 40 (instance, draw) cells, 4 instances; share with dT > delta 0.325.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 1047 | 0.975 [0.961, 0.994] | 0.646 | 0.501 [0.441, 0.558] | -0.025 [-0.041, -0.010] | 0.998 [0.994, 1.001] | 1.000 | 0.675 |
| effect_size_k0.5 | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.806 | 0.611 |
| effect_size_k1 | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.646 | 0.527 |
| effect_size_k2 | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.449 | 0.374 |
| split_validation | 1047 | 0.925 [0.877, 0.974] | 0.646 | 0.533 [0.469, 0.582] | 0.006 [-0.009, 0.023] | 0.990 [0.977, 0.999] | 0.733 | 0.587 |
| thresholdout | 1047 | 0.776 [0.718, 0.833] | 0.646 | 0.578 [0.525, 0.627] | 0.052 [0.026, 0.091] | 0.890 [0.836, 0.943] | 0.678 | 0.599 |
| reuse | 1047 | 0.854 [0.806, 0.905] | 0.646 | 0.547 [0.498, 0.591] | 0.021 [-0.001, 0.049] | 0.969 [0.957, 0.982] | 0.000 | n/a |
| reuse_sign | 1047 | 0.835 [0.794, 0.887] | 0.646 | 0.543 [0.499, 0.594] | 0.016 [-0.003, 0.053] | 0.966 [0.948, 0.983] | 0.048 | 0.000 |
| bonferroni | 1047 | 0.889 [0.859, 0.931] | 0.646 | 0.527 [0.468, 0.577] | 0.000 [0.000, 0.000] | 0.991 [0.984, 0.998] | 0.296 | 0.210 |
| bonferroni_mcnemar | 1047 | 0.739 [0.684, 0.821] | 0.646 | 0.594 [0.541, 0.632] | 0.067 [0.042, 0.091] | 0.941 [0.906, 0.973] | 0.042 | 0.000 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

