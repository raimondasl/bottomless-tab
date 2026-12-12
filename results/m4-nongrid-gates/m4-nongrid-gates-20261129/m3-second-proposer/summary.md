# Non-grid gate reading `m4-nongrid-gates-20261129` (exploratory)

**Exploratory.** Role: exploratory gate reading on non-grid edits (PREREG.md:1159). A gate reading on edits outside the gate evaluation (PREREG.md:803, :1048); it decides no claim and sits outside Holm and BH.

- Input run: `m3-second-proposer`; 60 loops used, skipped {}, outside the grid by {"proposer_model zai-org/GLM-5.3": 60}.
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

## n=200

505 edits with resolved labels (0 unresolved), 30 loops, 30 (instance, draw) cells, 6 instances; share with dT > delta 0.331.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 505 | 0.821 [0.770, 0.867] | 0.242 | 0.270 [0.163, 0.343] | -0.197 [-0.341, -0.080] | 0.941 [0.862, 1.006] | 1.000 | 0.669 |
| effect_size_k0.5 | 505 | 0.660 [0.582, 0.734] | 0.242 | 0.467 [0.363, 0.590] | 0.000 [0.000, 0.000] | 0.747 [0.597, 0.870] | 0.479 | 0.579 |
| effect_size_k1 | 505 | 0.660 [0.582, 0.734] | 0.242 | 0.467 [0.363, 0.590] | 0.000 [0.000, 0.000] | 0.747 [0.597, 0.870] | 0.242 | 0.467 |
| effect_size_k2 | 505 | 0.660 [0.582, 0.734] | 0.242 | 0.467 [0.363, 0.590] | 0.000 [0.000, 0.000] | 0.747 [0.597, 0.870] | 0.077 | 0.179 |
| split_validation | 505 | 0.556 [0.459, 0.665] | 0.242 | 0.385 [0.271, 0.532] | -0.082 [-0.152, 0.000] | 0.779 [0.632, 0.892] | 0.398 | 0.562 |
| thresholdout | 505 | 0.580 [0.488, 0.677] | 0.242 | 0.426 [0.297, 0.550] | -0.041 [-0.203, 0.107] | 0.771 [0.641, 0.865] | 0.513 | 0.625 |
| reuse | 505 | 0.778 [0.723, 0.836] | 0.242 | 0.320 [0.193, 0.465] | -0.148 [-0.317, 0.041] | 0.870 [0.791, 0.956] | 0.000 | n/a |
| reuse_sign | 505 | 0.788 [0.727, 0.851] | 0.242 | 0.324 [0.193, 0.455] | -0.143 [-0.323, 0.031] | 0.892 [0.816, 0.970] | 0.006 | 0.000 |
| bonferroni | 505 | 0.660 [0.582, 0.734] | 0.242 | 0.467 [0.363, 0.590] | 0.000 [0.000, 0.000] | 0.747 [0.597, 0.870] | 0.032 | 0.250 |
| bonferroni_mcnemar | 505 | 0.580 [0.524, 0.639] | 0.242 | 0.459 [0.332, 0.557] | -0.008 [-0.185, 0.141] | 0.709 [0.559, 0.836] | 0.002 | 0.000 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## n=2000

687 edits with resolved labels (0 unresolved), 30 loops, 30 (instance, draw) cells, 6 instances; share with dT > delta 0.345.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 687 | 0.903 [0.868, 0.943] | 0.501 | 0.387 [0.269, 0.474] | -0.119 [-0.180, -0.078] | 0.983 [0.972, 0.994] | 1.000 | 0.655 |
| effect_size_k0.5 | 687 | 0.754 [0.695, 0.820] | 0.501 | 0.506 [0.408, 0.579] | 0.000 [0.000, 0.000] | 0.930 [0.874, 0.964] | 0.686 | 0.558 |
| effect_size_k1 | 687 | 0.754 [0.695, 0.820] | 0.501 | 0.506 [0.408, 0.579] | 0.000 [0.000, 0.000] | 0.930 [0.874, 0.964] | 0.501 | 0.506 |
| effect_size_k2 | 687 | 0.754 [0.695, 0.820] | 0.501 | 0.506 [0.408, 0.579] | 0.000 [0.000, 0.000] | 0.930 [0.874, 0.964] | 0.249 | 0.339 |
| split_validation | 687 | 0.759 [0.653, 0.844] | 0.501 | 0.477 [0.377, 0.552] | -0.029 [-0.054, 0.000] | 0.919 [0.851, 0.962] | 0.600 | 0.558 |
| thresholdout | 687 | 0.586 [0.488, 0.698] | 0.501 | 0.596 [0.491, 0.680] | 0.090 [0.004, 0.183] | 0.833 [0.720, 0.912] | 0.533 | 0.620 |
| reuse | 687 | 0.808 [0.746, 0.866] | 0.501 | 0.436 [0.317, 0.535] | -0.070 [-0.132, 0.000] | 0.909 [0.848, 0.963] | 0.000 | n/a |
| reuse_sign | 687 | 0.815 [0.751, 0.871] | 0.501 | 0.448 [0.332, 0.548] | -0.058 [-0.116, 0.018] | 0.934 [0.871, 0.970] | 0.041 | 0.000 |
| bonferroni | 687 | 0.754 [0.695, 0.820] | 0.501 | 0.506 [0.408, 0.579] | 0.000 [0.000, 0.000] | 0.930 [0.874, 0.964] | 0.141 | 0.247 |
| bonferroni_mcnemar | 687 | 0.666 [0.614, 0.726] | 0.501 | 0.520 [0.444, 0.595] | 0.015 [-0.025, 0.070] | 0.888 [0.812, 0.932] | 0.038 | 0.000 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## pooled

1192 edits with resolved labels (0 unresolved), 60 loops, 30 (instance, draw) cells, 6 instances; share with dT > delta 0.339.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 1192 | 0.866 [0.833, 0.895] | 0.391 | 0.341 [0.282, 0.398] | -0.155 [-0.201, -0.114] | 0.965 [0.945, 0.985] | 1.000 | 0.661 |
| effect_size_k0.5 | 1192 | 0.710 [0.661, 0.755] | 0.391 | 0.496 [0.434, 0.556] | 0.000 [0.000, 0.000] | 0.845 [0.765, 0.908] | 0.598 | 0.565 |
| effect_size_k1 | 1192 | 0.710 [0.661, 0.755] | 0.391 | 0.496 [0.434, 0.556] | 0.000 [0.000, 0.000] | 0.845 [0.765, 0.908] | 0.391 | 0.496 |
| effect_size_k2 | 1192 | 0.710 [0.661, 0.755] | 0.391 | 0.496 [0.434, 0.556] | 0.000 [0.000, 0.000] | 0.845 [0.765, 0.908] | 0.176 | 0.310 |
| split_validation | 1192 | 0.673 [0.600, 0.746] | 0.391 | 0.442 [0.369, 0.503] | -0.054 [-0.093, -0.014] | 0.853 [0.778, 0.910] | 0.514 | 0.560 |
| thresholdout | 1192 | 0.583 [0.518, 0.654] | 0.391 | 0.524 [0.426, 0.604] | 0.028 [-0.070, 0.109] | 0.812 [0.731, 0.875] | 0.524 | 0.622 |
| reuse | 1192 | 0.660 [0.606, 0.713] | 0.391 | 0.541 [0.433, 0.610] | 0.045 [-0.040, 0.107] | 0.524 [0.488, 0.553] | 0.000 | n/a |
| reuse_sign | 1192 | 0.765 [0.729, 0.803] | 0.391 | 0.443 [0.373, 0.494] | -0.053 [-0.121, -0.006] | 0.901 [0.869, 0.940] | 0.026 | 0.000 |
| bonferroni | 1192 | 0.710 [0.661, 0.755] | 0.391 | 0.496 [0.434, 0.556] | 0.000 [0.000, 0.000] | 0.845 [0.765, 0.908] | 0.095 | 0.248 |
| bonferroni_mcnemar | 1192 | 0.634 [0.602, 0.673] | 0.391 | 0.498 [0.440, 0.548] | 0.002 [-0.046, 0.050] | 0.814 [0.731, 0.878] | 0.023 | 0.000 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

