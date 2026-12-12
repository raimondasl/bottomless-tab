# Gate evaluation `m4-eval-scm-wouldaccept-20261129`

- PREREG: `e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c`; reference gate `effect_size_k1`; bootstrap 2000 replicates, 95% percentile intervals, one joint two-stage draw for every stratum (instances, then (instance, draw) cells); seed string `20261016/bootstrap/scm/joint`.
- Edit set: greedy-accepted F1 edits by `would_accept` of the loops in scope (arms F1, proposer_kinds llm, disclosures D1, Ks 100, proposer_models gpt-6-luna); matched acceptance: each stratum's share accepted by the reference gate, ties at the threshold accepted fractionally.
- Each comparison is per edit against the logged parent (PLAN §10's offline approximation); it does not show what a gated loop would have done.

## n=200

5211 edits with resolved labels (0 unresolved), 120 loops, 120 (instance, draw) cells, 12 instances; share with dT > delta 0.263.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ per decision |
|---|---:|---|---:|---|---|---|---:|---:|---|
| greedy | 5211 | 0.928 [0.905, 0.948] | 0.437 | 0.451 [0.378, 0.515] | -0.108 [-0.137, -0.083] | 0.983 [0.968, 0.993] | 1.000 | 0.737 | 0.0 / 0.0 / 0.0000 |
| effect_size_k0.5 | 5211 | 0.767 [0.734, 0.801] | 0.437 | 0.559 [0.501, 0.613] | 0.000 [0.000, 0.000] | 0.887 [0.846, 0.918] | 0.673 | 0.658 | 0.0 / 0.0 / 0.0000 |
| effect_size_k1 | 5211 | 0.767 [0.734, 0.801] | 0.437 | 0.559 [0.501, 0.613] | 0.000 [0.000, 0.000] | 0.887 [0.846, 0.918] | 0.437 | 0.559 | 0.0 / 0.0 / 0.0000 |
| effect_size_k2 | 5211 | 0.767 [0.734, 0.801] | 0.437 | 0.559 [0.501, 0.613] | 0.000 [0.000, 0.000] | 0.887 [0.846, 0.918] | 0.206 | 0.391 | 0.0 / 0.0 / 0.0000 |
| split_validation | 5211 | 0.784 [0.734, 0.830] | 0.437 | 0.529 [0.468, 0.584] | -0.030 [-0.048, -0.013] | 0.911 [0.878, 0.938] | 0.580 | 0.639 | 0.0 / 0.0 / 0.0000 |
| thresholdout | 5211 | 0.771 [0.724, 0.812] | 0.437 | 0.516 [0.450, 0.573] | -0.043 [-0.078, -0.013] | 0.911 [0.863, 0.946] | 0.674 | 0.678 | 0.0 / 0.0 / 0.0000 |
| reuse | 5211 | 0.818 [0.775, 0.849] | 0.437 | 0.534 [0.474, 0.585] | -0.025 [-0.055, -0.001] | 0.926 [0.897, 0.953] | 0.000 | n/a | 0.0 / 0.0 / 0.0000 |
| reuse_sign | 5211 | 0.832 [0.792, 0.865] | 0.437 | 0.516 [0.453, 0.571] | -0.043 [-0.070, -0.019] | 0.953 [0.926, 0.970] | 0.001 | 0.000 | 0.0 / 0.0 / 0.0000 |
| bonferroni | 5211 | 0.767 [0.734, 0.801] | 0.437 | 0.559 [0.501, 0.613] | 0.000 [0.000, 0.000] | 0.887 [0.846, 0.918] | 0.088 | 0.282 | 0.0 / 0.0 / 0.0000 |
| bonferroni_mcnemar | 5211 | 0.628 [0.595, 0.659] | 0.437 | 0.648 [0.607, 0.684] | 0.089 [0.058, 0.119] | 0.766 [0.712, 0.811] | 0.000 | 0.000 | 0.0 / 0.0 / 0.0000 |
| llm_judge (subset) | 4036 | 0.755 [0.709, 0.795] | 0.465 | 0.541 [0.495, 0.584] | 0.021 [-0.011, 0.058] | 0.916 [0.881, 0.938] | 0.020 | 0.111 | 0.0 / 1.0 / 0.0007 |
| fresh_agent_recovery (subset) | 1893 | 0.669 [0.614, 0.726] | 0.459 | 0.603 [0.538, 0.665] | 0.083 [0.020, 0.164] | 0.679 [0.486, 0.844] | 0.086 | 0.383 | 3.0 / 3.0 / 0.0023 |
| occam_B32 (subset) | 1893 | 0.807 [0.768, 0.844] | 0.459 | 0.483 [0.399, 0.562] | -0.037 [-0.074, 0.001] | 0.885 [0.831, 0.932] | 0.812 | 0.694 | 3.0 / 4.0 / 0.0017 |
| occam_B16 (subset) | 156 | 0.722 [0.567, 0.866] | 0.410 | 0.500 [0.275, 0.646] | 0.000 [-0.163, 0.108] | 0.863 [0.605, 0.965] | 0.737 | 0.678 | 3.0 / 4.0 / 0.0019 |
| occam_B64 (subset) | 156 | 0.804 [0.668, 0.921] | 0.410 | 0.422 [0.254, 0.575] | -0.078 [-0.197, 0.050] | 0.779 [0.371, 0.984] | 0.859 | 0.694 | 3.0 / 4.0 / 0.0018 |
| fresh_seed (subset) | 1893 | 0.877 [0.844, 0.907] | 0.459 | 0.442 [0.334, 0.524] | -0.078 [-0.131, -0.045] | 0.981 [0.959, 1.000] | 0.621 | 0.580 | 3.1 / 0.0 / 0.0000 |
| train_cv (subset) | 1893 | 0.926 [0.891, 0.958] | 0.459 | 0.417 [0.298, 0.511] | -0.104 [-0.161, -0.061] | 1.016 [0.995, 1.042] | 0.443 | 0.396 | 5.1 / 0.0 / 0.0000 |

- Pair `occam_B32&fresh_seed` on the 1893 edits (60 loops) that carry both (rows 3, 43): AUC occam_B32 0.807 [0.768, 0.844], fresh_seed 0.877 [0.844, 0.907]; difference -0.070 [-0.110, -0.032].

## n=2000

5060 edits with resolved labels (0 unresolved), 120 loops, 120 (instance, draw) cells, 12 instances; share with dT > delta 0.279.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ per decision |
|---|---:|---|---:|---|---|---|---:|---:|---|
| greedy | 5060 | 0.982 [0.974, 0.989] | 0.651 | 0.573 [0.512, 0.623] | -0.019 [-0.030, -0.011] | 0.999 [0.997, 1.001] | 1.000 | 0.721 | 0.0 / 0.0 / 0.0000 |
| effect_size_k0.5 | 5060 | 0.886 [0.861, 0.911] | 0.651 | 0.592 [0.536, 0.641] | 0.000 [0.000, 0.000] | 0.987 [0.982, 0.992] | 0.800 | 0.658 | 0.0 / 0.0 / 0.0000 |
| effect_size_k1 | 5060 | 0.886 [0.861, 0.911] | 0.651 | 0.592 [0.536, 0.641] | 0.000 [0.000, 0.000] | 0.987 [0.982, 0.992] | 0.651 | 0.592 | 0.0 / 0.0 / 0.0000 |
| effect_size_k2 | 5060 | 0.886 [0.861, 0.911] | 0.651 | 0.592 [0.536, 0.641] | 0.000 [0.000, 0.000] | 0.987 [0.982, 0.992] | 0.445 | 0.454 | 0.0 / 0.0 / 0.0000 |
| split_validation | 5060 | 0.943 [0.920, 0.963] | 0.651 | 0.590 [0.533, 0.639] | -0.002 [-0.009, 0.005] | 0.988 [0.981, 0.992] | 0.732 | 0.635 | 0.0 / 0.0 / 0.0000 |
| thresholdout | 5060 | 0.776 [0.741, 0.807] | 0.651 | 0.652 [0.599, 0.697] | 0.060 [0.046, 0.076] | 0.915 [0.888, 0.936] | 0.659 | 0.656 | 0.0 / 0.0 / 0.0000 |
| reuse | 5060 | 0.841 [0.817, 0.867] | 0.651 | 0.605 [0.556, 0.648] | 0.012 [-0.002, 0.028] | 0.963 [0.946, 0.975] | 0.001 | 0.000 | 0.0 / 0.0 / 0.0000 |
| reuse_sign | 5060 | 0.831 [0.803, 0.861] | 0.651 | 0.615 [0.554, 0.661] | 0.023 [0.005, 0.037] | 0.942 [0.919, 0.965] | 0.034 | 0.012 | 0.0 / 0.0 / 0.0000 |
| bonferroni | 5060 | 0.886 [0.861, 0.911] | 0.651 | 0.592 [0.536, 0.641] | 0.000 [0.000, 0.000] | 0.987 [0.982, 0.992] | 0.275 | 0.286 | 0.0 / 0.0 / 0.0000 |
| bonferroni_mcnemar | 5060 | 0.743 [0.711, 0.775] | 0.651 | 0.659 [0.616, 0.698] | 0.067 [0.053, 0.084] | 0.917 [0.902, 0.931] | 0.039 | 0.005 | 0.0 / 0.0 / 0.0000 |
| llm_judge (subset) | 3809 | 0.758 [0.726, 0.791] | 0.664 | 0.599 [0.564, 0.632] | 0.035 [0.011, 0.062] | 0.959 [0.947, 0.972] | 0.030 | 0.133 | 0.0 / 1.0 / 0.0008 |
| fresh_agent_recovery (subset) | 1901 | 0.652 [0.579, 0.715] | 0.666 | 0.607 [0.548, 0.663] | 0.080 [0.044, 0.119] | 0.802 [0.660, 0.911] | 0.072 | 0.199 | 3.0 / 3.0 / 0.0023 |
| occam_B32 (subset) | 1901 | 0.839 [0.799, 0.875] | 0.666 | 0.583 [0.525, 0.636] | 0.056 [0.034, 0.080] | 0.920 [0.880, 0.949] | 0.815 | 0.658 | 3.0 / 4.0 / 0.0019 |
| occam_B16 (subset) | 146 | 0.721 [0.547, 0.874] | 0.616 | 0.689 [0.556, 0.797] | 0.111 [0.025, 0.202] | 0.831 [0.579, 0.956] | 0.658 | 0.708 | 3.0 / 4.0 / 0.0021 |
| occam_B64 (subset) | 146 | 0.814 [0.615, 0.960] | 0.616 | 0.633 [0.500, 0.750] | 0.056 [-0.015, 0.153] | 0.956 [0.871, 0.995] | 0.842 | 0.732 | 3.0 / 4.0 / 0.0020 |
| fresh_seed (subset) | 1901 | 0.952 [0.922, 0.977] | 0.666 | 0.529 [0.460, 0.590] | 0.002 [-0.012, 0.016] | 0.983 [0.974, 0.991] | 0.680 | 0.539 | 3.1 / 0.0 / 0.0000 |
| train_cv (subset) | 1901 | 0.892 [0.844, 0.934] | 0.666 | 0.562 [0.504, 0.618] | 0.036 [0.015, 0.061] | 0.967 [0.954, 0.978] | 0.495 | 0.417 | 5.1 / 0.0 / 0.0000 |

- Pair `occam_B32&fresh_seed` on the 1901 edits (60 loops) that carry both (rows 3, 43): AUC occam_B32 0.839 [0.799, 0.875], fresh_seed 0.952 [0.922, 0.977]; difference -0.113 [-0.149, -0.078].

## n=20000

5084 edits with resolved labels (0 unresolved), 120 loops, 120 (instance, draw) cells, 12 instances; share with dT > delta 0.255.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ per decision |
|---|---:|---|---:|---|---|---|---:|---:|---|
| greedy | 5084 | 0.993 [0.990, 0.997] | 0.794 | 0.679 [0.649, 0.708] | -0.001 [-0.004, 0.000] | 1.000 [0.999, 1.000] | 1.000 | 0.745 | 0.0 / 0.0 / 0.0000 |
| effect_size_k0.5 | 5084 | 0.925 [0.899, 0.948] | 0.794 | 0.680 [0.650, 0.709] | 0.000 [0.000, 0.000] | 0.997 [0.995, 0.998] | 0.895 | 0.715 | 0.0 / 0.0 / 0.0000 |
| effect_size_k1 | 5084 | 0.925 [0.899, 0.948] | 0.794 | 0.680 [0.650, 0.709] | 0.000 [0.000, 0.000] | 0.997 [0.995, 0.998] | 0.794 | 0.680 | 0.0 / 0.0 / 0.0000 |
| effect_size_k2 | 5084 | 0.925 [0.899, 0.948] | 0.794 | 0.680 [0.650, 0.709] | 0.000 [0.000, 0.000] | 0.997 [0.995, 0.998] | 0.646 | 0.612 | 0.0 / 0.0 / 0.0000 |
| split_validation | 5084 | 0.988 [0.980, 0.996] | 0.794 | 0.680 [0.650, 0.709] | -0.000 [-0.002, 0.001] | 0.997 [0.996, 0.998] | 0.836 | 0.696 | 0.0 / 0.0 / 0.0000 |
| thresholdout | 5084 | 0.831 [0.797, 0.865] | 0.794 | 0.718 [0.693, 0.743] | 0.038 [0.026, 0.053] | 0.954 [0.938, 0.966] | 0.672 | 0.673 | 0.0 / 0.0 / 0.0000 |
| reuse | 5084 | 0.861 [0.835, 0.889] | 0.794 | 0.689 [0.660, 0.718] | 0.010 [0.003, 0.018] | 0.980 [0.972, 0.988] | 0.051 | 0.000 | 0.0 / 0.0 / 0.0000 |
| reuse_sign | 5084 | 0.868 [0.834, 0.901] | 0.794 | 0.688 [0.660, 0.715] | 0.008 [0.002, 0.019] | 0.983 [0.973, 0.990] | 0.090 | 0.002 | 0.0 / 0.0 / 0.0000 |
| bonferroni | 5084 | 0.925 [0.899, 0.948] | 0.794 | 0.680 [0.650, 0.709] | 0.000 [0.000, 0.000] | 0.997 [0.995, 0.998] | 0.507 | 0.519 | 0.0 / 0.0 / 0.0000 |
| bonferroni_mcnemar | 5084 | 0.858 [0.830, 0.886] | 0.794 | 0.700 [0.672, 0.725] | 0.020 [0.013, 0.029] | 0.974 [0.965, 0.982] | 0.121 | 0.011 | 0.0 / 0.0 / 0.0000 |
| llm_judge (subset) | 4183 | 0.778 [0.742, 0.812] | 0.801 | 0.665 [0.636, 0.693] | 0.008 [0.001, 0.020] | 0.988 [0.980, 0.993] | 0.087 | 0.275 | 0.0 / 1.0 / 0.0008 |
| fresh_agent_recovery (subset) | 2172 | 0.625 [0.580, 0.685] | 0.802 | 0.670 [0.640, 0.711] | 0.025 [0.012, 0.053] | 0.936 [0.855, 0.971] | 0.096 | 0.383 | 3.0 / 3.0 / 0.0023 |
| occam_B32 (subset) | 2172 | 0.865 [0.824, 0.900] | 0.802 | 0.690 [0.656, 0.723] | 0.045 [0.031, 0.060] | 0.898 [0.853, 0.939] | 0.810 | 0.693 | 3.0 / 4.0 / 0.0017 |
| occam_B16 (subset) | 160 | 0.684 [0.497, 0.855] | 0.781 | 0.784 [0.680, 0.884] | 0.080 [0.033, 0.129] | 0.923 [0.772, 0.979] | 0.669 | 0.766 | 3.0 / 4.0 / 0.0018 |
| occam_B64 (subset) | 160 | 0.915 [0.773, 0.998] | 0.781 | 0.728 [0.620, 0.838] | 0.024 [0.000, 0.066] | 0.862 [0.528, 0.997] | 0.812 | 0.738 | 3.0 / 4.0 / 0.0017 |
| fresh_seed (subset) | 2172 | 0.884 [0.779, 0.964] | 0.802 | 0.682 [0.644, 0.721] | 0.037 [0.009, 0.074] | 0.931 [0.846, 0.981] | 0.589 | 0.574 | 3.0 / 0.0 / 0.0000 |
| train_cv (subset) | 2172 | 0.900 [0.863, 0.932] | 0.802 | 0.671 [0.636, 0.706] | 0.026 [0.015, 0.038] | 0.976 [0.964, 0.984] | 0.433 | 0.417 | 5.1 / 0.0 / 0.0000 |

- Pair `occam_B32&fresh_seed` on the 2172 edits (60 loops) that carry both (rows 3, 43): AUC occam_B32 0.865 [0.824, 0.900], fresh_seed 0.884 [0.779, 0.964]; difference -0.019 [-0.094, 0.069].

## n>=2000

10144 edits with resolved labels (0 unresolved), 240 loops, 120 (instance, draw) cells, 12 instances; share with dT > delta 0.267.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ per decision |
|---|---:|---|---:|---|---|---|---:|---:|---|
| greedy | 10144 | 0.987 [0.983, 0.993] | 0.723 | 0.631 [0.594, 0.658] | -0.010 [-0.015, -0.005] | 0.999 [0.999, 1.000] | 1.000 | 0.733 | 0.0 / 0.0 / 0.0000 |
| effect_size_k0.5 | 10144 | 0.878 [0.856, 0.901] | 0.723 | 0.640 [0.608, 0.666] | 0.000 [0.000, 0.000] | 0.992 [0.989, 0.995] | 0.848 | 0.688 | 0.0 / 0.0 / 0.0000 |
| effect_size_k1 | 10144 | 0.878 [0.856, 0.901] | 0.723 | 0.640 [0.608, 0.666] | 0.000 [0.000, 0.000] | 0.992 [0.989, 0.995] | 0.723 | 0.640 | 0.0 / 0.0 / 0.0000 |
| effect_size_k2 | 10144 | 0.878 [0.856, 0.901] | 0.723 | 0.640 [0.608, 0.666] | 0.000 [0.000, 0.000] | 0.992 [0.989, 0.995] | 0.546 | 0.548 | 0.0 / 0.0 / 0.0000 |
| split_validation | 10144 | 0.964 [0.951, 0.977] | 0.723 | 0.639 [0.605, 0.665] | -0.001 [-0.004, 0.002] | 0.993 [0.989, 0.995] | 0.784 | 0.668 | 0.0 / 0.0 / 0.0000 |
| thresholdout | 10144 | 0.802 [0.773, 0.827] | 0.723 | 0.690 [0.658, 0.714] | 0.050 [0.041, 0.060] | 0.932 [0.913, 0.946] | 0.666 | 0.665 | 0.0 / 0.0 / 0.0000 |
| reuse | 10144 | 0.662 [0.633, 0.692] | 0.723 | 0.668 [0.642, 0.690] | 0.028 [0.017, 0.043] | 0.955 [0.938, 0.967] | 0.026 | 0.000 | 0.0 / 0.0 / 0.0000 |
| reuse_sign | 10144 | 0.843 [0.820, 0.866] | 0.723 | 0.656 [0.623, 0.680] | 0.015 [0.006, 0.025] | 0.971 [0.961, 0.979] | 0.062 | 0.005 | 0.0 / 0.0 / 0.0000 |
| bonferroni | 10144 | 0.878 [0.856, 0.901] | 0.723 | 0.640 [0.608, 0.666] | 0.000 [0.000, 0.000] | 0.992 [0.989, 0.995] | 0.392 | 0.437 | 0.0 / 0.0 / 0.0000 |
| bonferroni_mcnemar | 10144 | 0.793 [0.767, 0.819] | 0.723 | 0.681 [0.652, 0.702] | 0.040 [0.033, 0.048] | 0.946 [0.936, 0.954] | 0.080 | 0.010 | 0.0 / 0.0 / 0.0000 |
| llm_judge (subset) | 7992 | 0.761 [0.732, 0.787] | 0.736 | 0.633 [0.608, 0.656] | 0.016 [0.006, 0.029] | 0.976 [0.967, 0.983] | 0.060 | 0.242 | 0.0 / 1.0 / 0.0008 |
| fresh_agent_recovery (subset) | 4073 | 0.635 [0.594, 0.680] | 0.739 | 0.642 [0.607, 0.680] | 0.047 [0.027, 0.073] | 0.866 [0.777, 0.931] | 0.085 | 0.310 | 3.0 / 3.0 / 0.0023 |
| occam_B32 (subset) | 4073 | 0.852 [0.821, 0.880] | 0.739 | 0.644 [0.613, 0.676] | 0.049 [0.036, 0.066] | 0.910 [0.879, 0.935] | 0.812 | 0.677 | 3.0 / 4.0 / 0.0018 |
| occam_B16 (subset) | 306 | 0.705 [0.597, 0.808] | 0.703 | 0.742 [0.665, 0.820] | 0.091 [0.054, 0.137] | 0.872 [0.697, 0.946] | 0.663 | 0.739 | 3.0 / 4.0 / 0.0020 |
| occam_B64 (subset) | 306 | 0.864 [0.729, 0.960] | 0.703 | 0.688 [0.602, 0.769] | 0.037 [0.000, 0.092] | 0.916 [0.763, 0.991] | 0.827 | 0.735 | 3.0 / 4.0 / 0.0018 |
| fresh_seed (subset) | 4073 | 0.918 [0.862, 0.963] | 0.739 | 0.617 [0.581, 0.650] | 0.022 [0.004, 0.046] | 0.957 [0.912, 0.982] | 0.631 | 0.556 | 3.1 / 0.0 / 0.0000 |
| train_cv (subset) | 4073 | 0.896 [0.862, 0.927] | 0.739 | 0.624 [0.590, 0.658] | 0.029 [0.017, 0.042] | 0.971 [0.960, 0.979] | 0.462 | 0.417 | 5.1 / 0.0 / 0.0000 |

- Pair `occam_B32&fresh_seed` on the 4073 edits (120 loops) that carry both (rows 3, 43): AUC occam_B32 0.852 [0.821, 0.880], fresh_seed 0.918 [0.862, 0.963]; difference -0.066 [-0.111, -0.016].

## pooled

15355 edits with resolved labels (0 unresolved), 360 loops, 120 (instance, draw) cells, 12 instances; share with dT > delta 0.266.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ per decision |
|---|---:|---|---:|---|---|---|---:|---:|---|
| greedy | 15355 | 0.968 [0.960, 0.977] | 0.626 | 0.578 [0.535, 0.611] | -0.043 [-0.057, -0.032] | 0.998 [0.997, 0.999] | 1.000 | 0.734 | 0.0 / 0.0 / 0.0000 |
| effect_size_k0.5 | 15355 | 0.812 [0.791, 0.832] | 0.626 | 0.621 [0.589, 0.646] | 0.000 [0.000, 0.000] | 0.959 [0.945, 0.969] | 0.789 | 0.679 | 0.0 / 0.0 / 0.0000 |
| effect_size_k1 | 15355 | 0.812 [0.791, 0.832] | 0.626 | 0.621 [0.589, 0.646] | 0.000 [0.000, 0.000] | 0.959 [0.945, 0.969] | 0.626 | 0.621 | 0.0 / 0.0 / 0.0000 |
| effect_size_k2 | 15355 | 0.812 [0.791, 0.832] | 0.626 | 0.621 [0.589, 0.646] | 0.000 [0.000, 0.000] | 0.959 [0.945, 0.969] | 0.430 | 0.522 | 0.0 / 0.0 / 0.0000 |
| split_validation | 15355 | 0.900 [0.878, 0.922] | 0.626 | 0.612 [0.578, 0.638] | -0.009 [-0.015, -0.005] | 0.967 [0.957, 0.977] | 0.715 | 0.660 | 0.0 / 0.0 / 0.0000 |
| thresholdout | 15355 | 0.791 [0.765, 0.817] | 0.626 | 0.647 [0.616, 0.671] | 0.026 [0.017, 0.034] | 0.928 [0.906, 0.944] | 0.668 | 0.669 | 0.0 / 0.0 / 0.0000 |
| reuse | 15355 | 0.609 [0.590, 0.630] | 0.626 | 0.720 [0.688, 0.744] | 0.099 [0.085, 0.114] | 0.682 [0.671, 0.697] | 0.017 | 0.000 | 0.0 / 0.0 / 0.0000 |
| reuse_sign | 15355 | 0.808 [0.792, 0.825] | 0.626 | 0.632 [0.598, 0.659] | 0.010 [-0.000, 0.022] | 0.941 [0.923, 0.953] | 0.041 | 0.005 | 0.0 / 0.0 / 0.0000 |
| bonferroni | 15355 | 0.812 [0.791, 0.832] | 0.626 | 0.621 [0.589, 0.646] | 0.000 [0.000, 0.000] | 0.959 [0.945, 0.969] | 0.289 | 0.421 | 0.0 / 0.0 / 0.0000 |
| bonferroni_mcnemar | 15355 | 0.734 [0.708, 0.759] | 0.626 | 0.667 [0.641, 0.687] | 0.046 [0.037, 0.055] | 0.896 [0.877, 0.912] | 0.053 | 0.010 | 0.0 / 0.0 / 0.0000 |
| llm_judge (subset) | 12028 | 0.752 [0.731, 0.773] | 0.645 | 0.609 [0.584, 0.631] | 0.016 [0.003, 0.027] | 0.958 [0.947, 0.967] | 0.046 | 0.223 | 0.0 / 1.0 / 0.0008 |
| fresh_agent_recovery (subset) | 5966 | 0.646 [0.608, 0.685] | 0.650 | 0.631 [0.595, 0.670] | 0.052 [0.028, 0.087] | 0.828 [0.692, 0.905] | 0.085 | 0.333 | 3.0 / 3.0 / 0.0023 |
| occam_B32 (subset) | 5966 | 0.838 [0.814, 0.861] | 0.650 | 0.603 [0.569, 0.636] | 0.025 [0.008, 0.043] | 0.903 [0.880, 0.923] | 0.812 | 0.682 | 3.0 / 4.0 / 0.0018 |
| occam_B16 (subset) | 462 | 0.717 [0.619, 0.808] | 0.604 | 0.681 [0.588, 0.760] | 0.065 [0.004, 0.116] | 0.872 [0.753, 0.940] | 0.688 | 0.717 | 3.0 / 4.0 / 0.0019 |
| occam_B64 (subset) | 462 | 0.845 [0.752, 0.919] | 0.604 | 0.616 [0.537, 0.694] | 0.000 [-0.044, 0.056] | 0.870 [0.701, 0.973] | 0.838 | 0.721 | 3.0 / 4.0 / 0.0018 |
| fresh_seed (subset) | 5966 | 0.905 [0.864, 0.939] | 0.650 | 0.576 [0.540, 0.610] | -0.003 [-0.018, 0.019] | 0.965 [0.932, 0.985] | 0.628 | 0.564 | 3.1 / 0.0 / 0.0000 |
| train_cv (subset) | 5966 | 0.905 [0.878, 0.931] | 0.650 | 0.582 [0.545, 0.614] | 0.003 [-0.008, 0.015] | 0.983 [0.972, 0.993] | 0.456 | 0.410 | 5.1 / 0.0 / 0.0000 |

- Pair `occam_B32&fresh_seed` on the 5966 edits (180 loops) that carry both (rows 3, 43): AUC occam_B32 0.838 [0.814, 0.861], fresh_seed 0.905 [0.864, 0.939]; difference -0.067 [-0.097, -0.033].

## Not frozen

Every rule parameter below, with its default, its source and what was decided (PREREG draft §7, §14; the freeze list approved 2026-10-15).

| Setting | Default | Source | Open |
|---|---|---|---|
| `effect_size_ks` | `[0.5, 1.0, 2.0]` | PLAN §8.2: k in {0.5, 1, 2} | decided (the researcher's decision of 2026-10-15, freeze-list row 62): SE(dV) as sd/sqrt(n) with ddof = 1 (the record's sd_dV) and a strict '>'; k = 1 is the reference, and k = 0.5 and 2 share its score, so they are reported at their own rules only (row 70) |
| `split` | `"parity"` | Claude's proposal, approved by name on 2026-10-15 (freeze-list row 63) | decided: the parity split (rows 0, 2, 4, ... in half A), random in distribution because the validation rows are independent draws (SCM) or a keyed permutation (real data), exactly 50/50 and nested across n; it departs from the design's wording 'halves from a named stream offline' (design §5.9), which the approval names |
| `split_score` | `"min"` | Claude's proposal, approved 2026-10-15 (freeze-list row 63) | decided: the smaller of the two halves' dV (min), above 0 exactly when the rule accepts at margin 0 |
| `split_margin` | `0.0` | Claude's proposal, approved 2026-10-15 (freeze-list row 63) | decided: 'half B agrees' means dV_B > 0 |
| `thresholdout_threshold` | `4.0` | Dwork et al. §5: T = 0.04 at n = 10,000 (read as 4/sqrt(n) here; §5 states no query range) | decided (the researcher's decision of 2026-10-15, freeze-list row 64): 4 times the unit decided on 2026-10-13 (thresholdout_unit 'starter': the starter's per-row validation log-loss sd / sqrt(n)), so T = 4 s / sqrt(n); the multiple is the code's reading of §5, not a rule the paper states |
| `thresholdout_noise` | `1.0` | Dwork et al. §5: tau = 0.01 at n = 10,000 (read as sigma = 1/sqrt(n) here) | decided (row 64): 1 times the decided unit (as above), so sigma = s / sqrt(n) |
| `thresholdout_unit` | `"starter"` | the researcher's decision of 2026-10-13 (Claude's option c): the starter's per-row validation log-loss sd / sqrt(n), fixed per loop and available on real data | decided; the alternatives were sigma0 / sqrt(n) (SU of the draw, computed from the true P, absent on real data) and the edit's own paired SE (data-dependent) |
| `thresholdout_budget` | `null` | none stated in Dwork et al. §5; unlimited here | decided (row 64): unlimited (about 34 queries per loop, its accepted edits) |
| `thresholdout_distribution` | `"laplace"` | Dwork et al. Figure 1 (Laplace); their §5 experiment used Gaussian | decided (row 64): Laplace |
| `thresholdout_queries` | `"edits"` | Claude's proposal, approved 2026-10-15 (freeze-list row 64) | decided: the greedy-accepted edits (the edits the gate is asked about), in attempt order, not every valid proposal; the choice changes only the noise realisations |
| `thresholdout_exhausted` | `"reject"` | Dwork et al. Figure 1 outputs 'bottom' | decided (row 64): bottom reads as a rejection (never reached while the budget is unlimited) |
| `reuse_alpha` | `0.05` | REUSE Table 2: alpha = 0.05 | decided (the researcher's decision of 2026-10-15, freeze-list row 65) |
| `reuse_rho` | `0.5` | REUSE Table 2: rho = 1/2 | decided (row 65); only the sign-test route uses it |
| `reuse_gamma` | `0.0` | REUSE Table 2: gamma = 0 | decided (row 65): no practical margin (the study's delta is a truth-side threshold and is not used by any gate) |
| `reuse_lcb_share` | `1.0` | Claude's reading, approved 2026-10-15 (freeze-list row 65) | decided: the bounded route with one candidate per round has no screening step, so the whole round budget goes to the bound (1); Algorithm 1 splits rho / (1 - rho) between the screen and the bound |
| `reuse_history` | `"gate"` | Claude's reading of Eq. 4 offline, approved 2026-10-15 (freeze-list row 65) | decided: p as the gate's own promotions among the loop's earlier edits ('gate'); offline every edit was accepted by the loop, so its real acceptances ('greedy') would raise p at every edit |
| `reuse_candidates_per_round` | `1` | REUSE §2.2: K = 1 when one candidate is tested per round | decided (row 65) |
| `reuse_score_range` | `13.816513055295863` | the probability clip (bottomless.risk.CLIP_EPS = 1e-6, decided 2026-10-15, freeze-list row 10) | decided (row 65): log-loss differences normalised to [-1, 1] by the largest possible loss |
| `bonferroni_alpha` | `0.05` | REUSE §3.1 / Appendix B.3: 0.05 split over all potential comparisons | decided (the researcher's decision of 2026-10-15, freeze-list row 66): the number of potential comparisons is the loop's own K (100, or 300 for the K = 300 subset if its edits are evaluated); both statistics are computed and bonferroni_mcnemar is the Bonferroni gate (row 70: the log-loss z variant has effect-size's score). McNemar's score when no row flips (n+ = n- = 0) is z = 0 with p = 1 (named in the approval; it was -inf), z_score's convention and the limit at n+ = n-, above an edit that only flips rows the wrong way (common for log-loss edits at small n, so it shapes the AUC; reuse_sign ties every n+ = 0 edit) |
| `seed` | `20261016` | Claude's choice, approved 2026-10-15 (freeze-list row 64) | decided: Thresholdout's noise stream (one realisation per loop) |
| `reference_gate` | `"effect_size_k1"` | PLAN §8.1: the primary matched level is effect-size k = 1's acceptance rate | decided (the researcher's decision of 2026-10-15, freeze-list row 40): effect-size k = 1; a gate without a free threshold is matched through its continuous score (the LCB of the re-running gates, the judge's stated probability) |
| `extra_rates` | `[]` | none (no source names secondary levels) | decided (row 40): none, so no extra test joins the Holm family |
| `match_within` | `"stratum"` | Claude's proposal, approved 2026-10-15 (freeze-list row 40) | decided: each stratum (each n, the n >= 2,000 pool and the all-n pool) gets its own target share and threshold, so H3's n = 200 and n >= 2k statements each get their own matched rate |
| `ties` | `"fractional"` | Claude's proposal, approved 2026-10-15 (freeze-list row 40) | decided: fractional acceptance of the tied group at the threshold |
| `edit_flag` | `"accepted"` | the researcher's decision of 2026-10-13 (PREREG draft flag 41) | decided: 'accepted' is primary; 'would_accept' (adding the edits the predict headroom rule kept from acceptance) is a sensitivity analysis (--edit-flag would_accept) |
| `gain_field` | `"dT_ll"` | Claude's proposal, approved 2026-10-15 (freeze-list row 61) | decided: true gain from the label's own dT (dT_ll); on the gate edit set it equals the full-set dT under full or prefix F1 scoring alike (dT_full matters only under near_delta F1 scoring) |
| `done_only` | `true` | as analysis/loop_summary.py's estimands | decided (the researcher's decision of 2026-10-15, freeze-list row 55): done loops, truncated ones included; loops not done are counted and left out of the gate analysis |
| `bootstrap` | `2000` | design §2.6: 2,000 draws, fixed seed; docs/prereg-open-items-2.md item 1 (the joint draw) | decided: the decision rule (2026-10-15, freeze-list item 3 and row 2, and docs/prereg-open-items.md item 2: Holm over the 8 primary tests at 0.05/(8 − j), (1 − 2α) intervals for band and directional claims, the bootstrap and the mixed model (row 49) both needed); the resampling (the researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 1): one joint draw per evaluation, the instances (datasets on real data) with replacement, then within each drawn instance its (instance, draw) cells with replacement, and every stratum (each n, the n >= 2,000 pool, all n) takes all its loops of the drawn cells with multiplicity, so a draw's loops at different n are one unit and a statistic across strata (H4's τ) is read replicate by replicate; at one n it is the former per-stratum draw in distribution only when every evaluated cell has, at that n, one done F1 loop with at least one resolved edit. Stated readings (Claude's, for PREREG's text and the researcher's approval): the cells are those of every evaluated loop (done and in scope, with or without an edit), keyed by instance, data namespace and draw; a cell whose loop at some n has no resolved edit or is not done (abandoned), and an instance with no edit at that n, are each drawn with no weight in that stratum (the former draw left them out), so the stratum's number of contributing loops varies from replicate to replicate and a replicate with none drawn is undefined: this departs from item 1's approved sentence 'At a single n nothing changes in distribution', which holds only in the case above, and PREREG states the qualified sentence; more than one loop per cell and n is refused outside an exploratory run, and a confirmatory reader refuses an exploratory export or one with more (read_replicates). 2,000 replicates give the descriptive intervals, and a primary contrast's p-value comes from primary_bootstrap's replicates |
| `primary_bootstrap` | `20000` | freeze-list row 2 (ii): 'with 20,000 replicates for the primary contrasts' (decided 2026-10-15; restated by the researcher's decision on docs/prereg-open-items-2.md item 7: the primary contrasts come from a 20,000-replicate evaluator run) | decided: a run with --primary resamples 20,000 times and its replicates file says so ('primary': true, set from B against the module's fixed 20,000 (PRIMARY_BOOTSTRAP), never from this setting); a reader of a primary contrast refuses a file with fewer |
| `ci` | `0.95` | 95% percentile interval | descriptive; the decision rule's intervals and percentile-inversion p-values are computed from the exported replicates (analysis/inference.py) |
| `seed` | `20261016` | analysis/loop_summary.py's SEED | decided (2026-10-15, freeze-list row 61; the construction by the researcher's decision on docs/prereg-open-items-2.md items 1 and 7): numpy's SeedSequence of the seed 20261016 followed by the CRC-32 of each named part of the seed string, one string per evaluation, '20261016/bootstrap/<seed_namespace>/joint' (bootstrap_seed), in place of the former per-stratum strings ('.../n=200') |
| `seed_namespace` | `"scm"` | docs/prereg-open-items.md item 12 (condition 1: 'distinct seed strings for the SCM and real bootstraps') and the A3 review; decided 2026-10-15 | decided: 'scm' for Bottomless and 'real' for Bottomless-real; the evaluation's one seed string is '<seed>/bootstrap/<seed_namespace>/joint' (20261016/bootstrap/scm/joint and 20261016/bootstrap/real/joint), so the two evaluations never share a stream; 'scm' takes only the SCM data namespaces and 'real' refuses them, and since no real-data loop exists yet the real-data run names 'real' itself |
| `replicates` | `{"metrics": ["matched_rate", "matched_fpr", "matched_fpr_ref", "matched_dfpr", "auc", "auc_ref", "dauc", "native_rate", "native_fpr"], "root": "results/raw/gates-eval", "format": "bottomless-gate-replicates-v2", "seed_string": "20261016/bootstrap/scm/joint"}` | docs/prereg-open-items.md item 12, condition 3 ('the evaluator must export its bootstrap replicates'), with items 2, 6 and 7; docs/prereg-open-items-2.md items 1, 5 and 7; all decided 2026-10-15 | decided: per stratum and gate, the replicates of REPLICATE_METRICS beside the point estimates and the edit set's sha256, with the evaluation's one seed string, its (instance, draw) cells and each stratum's loops and cells (--replicates; format bottomless-gate-replicates-v2). The files go to results/raw/gates-eval/<run_id>/ (gitignored) and their sha256 into the run's committed meta.json. Every gate of every stratum shares the one cell draw, so a contrast within a stratum is a paired bootstrap and a statistic across strata (H4's τ, a mean over n = 200 and 2,000) is computed replicate by replicate (Replicates, step 4). An undefined replicate stays NaN in the file; a confirmatory reader counts it against the claim and reports its share (docs/prereg-open-items-2.md item 5; Replicates, step 2) |
| `pairs` | `[["occam_B32", "fresh_seed"]]` | freeze-list rows 3 and 43 ('the AUC difference is computed on the edits that carry both gates'), decided 2026-10-15; docs/prereg-open-items-2.md item 7 (decided 2026-10-15) | decided: each pair (Occam B = 32 and fresh-seed replay by default) is also evaluated on the edits that carry both gates and the reference, on the evaluation's joint draw, so H3's Occam statement is read on the edits both gates carry, from the export's paired arrays (Replicates.pair_reps and pair_point), whether or not the two gates scored the same edits (an Occam edit left pending or a stopped run leaves them different) |
| `best_gate` | `null` | docs/prereg-open-items.md item 7 (rows 5 and 43), decided 2026-10-15 | decided: at n = 200 the candidates are the two gates H3 names, split-validation and fresh-seed replay; at n >= 2,000 every ranked gate of row 70 but the reference, effect-size k = 1, itself (Claude's choice 27; H3_CANDIDATES in analysis/mixed_model.py); 'lowest' is read on each gate's matched_dfpr (its paired difference against k = 1 on its own edits), re-selected inside every bootstrap replicate from the exported replicates; a candidate whose value is undefined (NaN) in a replicate is skipped there, and a replicate where every candidate is undefined counts against the claim (the researcher's decision of 2026-10-15 on docs/prereg-open-items-2.md item 5). The selection code, τ, the top-2 ranking and the clock-reading count are not built here: item 12 lets them follow the freeze on its four conditions. The mixed-model side picks the best gate once on the full sample and, at n = 200, tests it at alpha_j / 2, a Bonferroni over the two named gates (the researcher's decision of 2026-10-17 on docs/prereg-open-items-3.md item 1; analysis/mixed_model.py h3_best_gate_contrast) |
| `undefined_replicates` | `"NaN in the export; against the claim in a confirmatory statistic"` | docs/prereg-open-items-2.md item 5, decided 2026-10-15 | decided: a replicate where a quantity has no value is NaN in the export; in every confirmatory statistic it counts against the claim (analysis/inference.py's Boot with undefined='against'), and its share of the replicates is reported; the evaluator's own descriptive intervals leave such replicates out and count them ('undefined') |
| `scope` | `{"arms": ["F1"], "proposer_kinds": ["llm"], "disclosures": ["D1"], "Ks": [100], "proposer_models": ["gpt-6-luna"]}` | freeze-list row 47 and docs/prereg-open-items.md item 14, decided 2026-10-15 | decided: the luna F1 grid only (arms F1, proposer_kinds llm, disclosures D1, Ks 100, proposer_models exactly gpt-6-luna), the same filter and defaults as the replay, Occam and judge runners (gates.common.in_scope), so every gate scores the same edit set; other loops of the input runs are skipped and counted by reason. The M2 luna F1 grid has its own run config and run id, and the M2 configs name the proposer model exactly 'gpt-6-luna'. Synthetic tests and exploratory runs set other values |
| `pooled_from` | `[2000]` | PLAN §10 primary contrast 3: 'at n = 200 and at n >= 2k' | decided (the researcher's decision of 2026-10-15, freeze-list row 61): the strata beyond each n and all n are every n >= 2,000 pooled (a stratum 'n>=2000', added when at least two n values qualify), with its own matched target; it is the single test of contrast 3's n >= 2k half, and 2k and 20k apart are secondary |
| `subsets` | `null` | Claude's proposal, approved 2026-10-15 (freeze-list row 43) | decided: a gate scored on part of the edits (the shared loop sample of Occam and the replays, decided 2026-10-15) is compared with k = 1 on its own edits, with the reference's matched rate and metrics recomputed there; every cross-gate statement uses each gate's paired difference against k = 1 on its own edits (rows 5 and 48), and H3's Occam vs fresh-seed statement the edits that carry both (row 3) |
| `gain_retained` | `null` | Claude's reading of PLAN §8.1 'the true gain retained', approved 2026-10-15 (freeze-list row 61) | decided: the sum of dT over the accepted edits divided by the sum of dT over all edits the gate scored (edits with dT <= 0 count with their sign; undefined when that total is not positive), not a share of the positive gain only |
| `auc_ties` | `null` | Mann-Whitney convention | decided (row 61): tied scores count one half (a gate with a discrete score, such as a rule that gives no bound, gets ties) |
| `no_score` | `null` | Claude's proposal, approved 2026-10-15 (freeze-list row 61) | decided: a gate result with no score (fewer than two usable replicates, an unparsable judge reply) ranks below every scored edit (-inf) |
