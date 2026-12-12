# Non-grid gate reading `m4-nongrid-gates-20261129` (exploratory)

**Exploratory.** Role: exploratory gate reading on non-grid edits (PREREG.md:1159). A gate reading on edits outside the gate evaluation (PREREG.md:803, :1048); it decides no claim and sits outside Holm and BH.

- Input run: `m2-k300`; 24 loops used, skipped {}, outside the grid by {"K 300": 24}.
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

593 edits with resolved labels (0 unresolved), 8 loops, 8 (instance, draw) cells, 4 instances; share with dT > delta 0.159.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 593 | 0.910 [0.839, 0.975] | 0.329 | 0.585 [0.452, 0.678] | -0.097 [-0.164, -0.038] | 0.971 [0.898, 1.005] | 1.000 | 0.841 |
| effect_size_k0.5 | 593 | 0.759 [0.680, 0.863] | 0.329 | 0.682 [0.565, 0.764] | 0.000 [0.000, 0.000] | 0.899 [0.812, 0.961] | 0.589 | 0.774 |
| effect_size_k1 | 593 | 0.759 [0.680, 0.863] | 0.329 | 0.682 [0.565, 0.764] | 0.000 [0.000, 0.000] | 0.899 [0.812, 0.961] | 0.329 | 0.682 |
| effect_size_k2 | 593 | 0.759 [0.680, 0.863] | 0.329 | 0.682 [0.565, 0.764] | 0.000 [0.000, 0.000] | 0.899 [0.812, 0.961] | 0.113 | 0.507 |
| split_validation | 593 | 0.795 [0.716, 0.909] | 0.329 | 0.626 [0.504, 0.728] | -0.056 [-0.110, 0.010] | 0.914 [0.789, 0.988] | 0.524 | 0.752 |
| thresholdout | 593 | 0.712 [0.578, 0.805] | 0.329 | 0.646 [0.512, 0.785] | -0.036 [-0.112, 0.060] | 0.749 [0.378, 0.956] | 0.626 | 0.806 |
| reuse | 593 | 0.875 [0.820, 0.939] | 0.329 | 0.610 [0.521, 0.714] | -0.072 [-0.120, 0.018] | 0.942 [0.837, 1.006] | 0.000 | n/a |
| reuse_sign | 593 | 0.881 [0.823, 0.943] | 0.329 | 0.595 [0.497, 0.714] | -0.087 [-0.145, 0.009] | 0.950 [0.886, 1.010] | 0.000 | n/a |
| bonferroni | 593 | 0.759 [0.680, 0.863] | 0.329 | 0.682 [0.565, 0.764] | 0.000 [0.000, 0.000] | 0.899 [0.812, 0.961] | 0.017 | 0.000 |
| bonferroni_mcnemar | 593 | 0.570 [0.509, 0.657] | 0.329 | 0.769 [0.687, 0.822] | 0.087 [0.039, 0.144] | 0.690 [0.446, 0.867] | 0.000 | n/a |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## n=2000

635 edits with resolved labels (0 unresolved), 8 loops, 8 (instance, draw) cells, 4 instances; share with dT > delta 0.151.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 635 | 0.980 [0.963, 0.992] | 0.578 | 0.738 [0.591, 0.830] | -0.022 [-0.049, -0.008] | 0.991 [0.961, 1.006] | 1.000 | 0.849 |
| effect_size_k0.5 | 635 | 0.867 [0.830, 0.922] | 0.578 | 0.760 [0.631, 0.849] | 0.000 [0.000, 0.000] | 0.969 [0.932, 0.995] | 0.776 | 0.809 |
| effect_size_k1 | 635 | 0.867 [0.830, 0.922] | 0.578 | 0.760 [0.631, 0.849] | 0.000 [0.000, 0.000] | 0.969 [0.932, 0.995] | 0.578 | 0.760 |
| effect_size_k2 | 635 | 0.867 [0.830, 0.922] | 0.578 | 0.760 [0.631, 0.849] | 0.000 [0.000, 0.000] | 0.969 [0.932, 0.995] | 0.381 | 0.657 |
| split_validation | 635 | 0.929 [0.878, 0.977] | 0.578 | 0.755 [0.621, 0.845] | -0.005 [-0.021, 0.000] | 0.976 [0.932, 0.997] | 0.658 | 0.785 |
| thresholdout | 635 | 0.807 [0.737, 0.878] | 0.578 | 0.777 [0.659, 0.848] | 0.016 [-0.002, 0.040] | 0.939 [0.906, 0.980] | 0.584 | 0.779 |
| reuse | 635 | 0.895 [0.829, 0.938] | 0.578 | 0.760 [0.624, 0.838] | 0.000 [-0.022, 0.025] | 0.965 [0.930, 0.988] | 0.000 | n/a |
| reuse_sign | 635 | 0.871 [0.800, 0.937] | 0.578 | 0.757 [0.636, 0.838] | -0.003 [-0.022, 0.035] | 0.956 [0.896, 0.980] | 0.014 | 0.000 |
| bonferroni | 635 | 0.867 [0.830, 0.922] | 0.578 | 0.760 [0.631, 0.849] | 0.000 [0.000, 0.000] | 0.969 [0.932, 0.995] | 0.202 | 0.492 |
| bonferroni_mcnemar | 635 | 0.760 [0.648, 0.866] | 0.578 | 0.783 [0.650, 0.863] | 0.023 [-0.006, 0.050] | 0.918 [0.862, 0.960] | 0.013 | 0.000 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## n=20000

729 edits with resolved labels (0 unresolved), 8 loops, 8 (instance, draw) cells, 4 instances; share with dT > delta 0.158.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 729 | 0.994 [0.988, 0.999] | 0.789 | 0.800 [0.672, 0.859] | 0.000 [0.000, 0.000] | 1.000 [0.998, 1.000] | 1.000 | 0.842 |
| effect_size_k0.5 | 729 | 0.897 [0.863, 0.972] | 0.789 | 0.800 [0.672, 0.859] | 0.000 [0.000, 0.000] | 0.995 [0.992, 0.998] | 0.871 | 0.819 |
| effect_size_k1 | 729 | 0.897 [0.863, 0.972] | 0.789 | 0.800 [0.672, 0.859] | 0.000 [0.000, 0.000] | 0.995 [0.992, 0.998] | 0.789 | 0.800 |
| effect_size_k2 | 729 | 0.897 [0.863, 0.972] | 0.789 | 0.800 [0.672, 0.859] | 0.000 [0.000, 0.000] | 0.995 [0.992, 0.998] | 0.639 | 0.753 |
| split_validation | 729 | 0.994 [0.988, 0.999] | 0.789 | 0.800 [0.672, 0.859] | 0.000 [0.000, 0.000] | 0.993 [0.989, 0.997] | 0.800 | 0.803 |
| thresholdout | 729 | 0.789 [0.731, 0.844] | 0.789 | 0.828 [0.732, 0.875] | 0.028 [0.013, 0.066] | 0.913 [0.879, 0.942] | 0.679 | 0.806 |
| reuse | 729 | 0.903 [0.860, 0.943] | 0.789 | 0.802 [0.673, 0.861] | 0.002 [0.000, 0.012] | 0.979 [0.957, 0.993] | 0.018 | 0.000 |
| reuse_sign | 729 | 0.902 [0.833, 0.964] | 0.789 | 0.800 [0.680, 0.859] | 0.000 [0.000, 0.029] | 0.984 [0.949, 0.999] | 0.043 | 0.065 |
| bonferroni | 729 | 0.897 [0.863, 0.972] | 0.789 | 0.800 [0.672, 0.859] | 0.000 [0.000, 0.000] | 0.995 [0.992, 0.998] | 0.438 | 0.671 |
| bonferroni_mcnemar | 729 | 0.855 [0.809, 0.922] | 0.789 | 0.810 [0.690, 0.871] | 0.010 [0.005, 0.032] | 0.963 [0.928, 0.985] | 0.060 | 0.023 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## n>=2000

1364 edits with resolved labels (0 unresolved), 16 loops, 8 (instance, draw) cells, 4 instances; share with dT > delta 0.155.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 1364 | 0.987 [0.979, 0.995] | 0.691 | 0.776 [0.685, 0.842] | -0.008 [-0.017, -0.003] | 0.996 [0.984, 1.002] | 1.000 | 0.845 |
| effect_size_k0.5 | 1364 | 0.865 [0.834, 0.922] | 0.691 | 0.785 [0.695, 0.848] | 0.000 [0.000, 0.000] | 0.982 [0.963, 0.995] | 0.827 | 0.815 |
| effect_size_k1 | 1364 | 0.865 [0.834, 0.922] | 0.691 | 0.785 [0.695, 0.848] | 0.000 [0.000, 0.000] | 0.982 [0.963, 0.995] | 0.691 | 0.785 |
| effect_size_k2 | 1364 | 0.865 [0.834, 0.922] | 0.691 | 0.785 [0.695, 0.848] | 0.000 [0.000, 0.000] | 0.982 [0.963, 0.995] | 0.519 | 0.720 |
| split_validation | 1364 | 0.964 [0.941, 0.988] | 0.691 | 0.782 [0.690, 0.848] | -0.002 [-0.007, 0.000] | 0.986 [0.965, 0.996] | 0.734 | 0.795 |
| thresholdout | 1364 | 0.798 [0.750, 0.850] | 0.691 | 0.811 [0.740, 0.857] | 0.027 [0.009, 0.054] | 0.914 [0.881, 0.953] | 0.635 | 0.794 |
| reuse | 1364 | 0.707 [0.616, 0.779] | 0.691 | 0.789 [0.704, 0.852] | 0.004 [-0.003, 0.045] | 0.968 [0.880, 0.981] | 0.010 | 0.000 |
| reuse_sign | 1364 | 0.849 [0.798, 0.909] | 0.691 | 0.793 [0.712, 0.847] | 0.008 [-0.010, 0.026] | 0.947 [0.893, 0.989] | 0.029 | 0.050 |
| bonferroni | 1364 | 0.865 [0.834, 0.922] | 0.691 | 0.785 [0.695, 0.848] | 0.000 [0.000, 0.000] | 0.982 [0.963, 0.995] | 0.328 | 0.620 |
| bonferroni_mcnemar | 1364 | 0.807 [0.732, 0.876] | 0.691 | 0.803 [0.709, 0.863] | 0.018 [0.009, 0.033] | 0.936 [0.889, 0.967] | 0.038 | 0.019 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

## pooled

1957 edits with resolved labels (0 unresolved), 24 loops, 8 (instance, draw) cells, 4 instances; share with dT > delta 0.156.

| Gate | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR |
|---|---:|---|---:|---|---|---|---:|---:|
| greedy | 1957 | 0.966 [0.949, 0.986] | 0.581 | 0.733 [0.654, 0.796] | -0.034 [-0.052, -0.017] | 0.992 [0.978, 0.999] | 1.000 | 0.844 |
| effect_size_k0.5 | 1957 | 0.791 [0.712, 0.879] | 0.581 | 0.767 [0.683, 0.824] | 0.000 [0.000, 0.000] | 0.954 [0.928, 0.977] | 0.755 | 0.805 |
| effect_size_k1 | 1957 | 0.791 [0.712, 0.879] | 0.581 | 0.767 [0.683, 0.824] | 0.000 [0.000, 0.000] | 0.954 [0.928, 0.977] | 0.581 | 0.767 |
| effect_size_k2 | 1957 | 0.791 [0.712, 0.879] | 0.581 | 0.767 [0.683, 0.824] | 0.000 [0.000, 0.000] | 0.954 [0.928, 0.977] | 0.396 | 0.702 |
| split_validation | 1957 | 0.908 [0.859, 0.961] | 0.581 | 0.752 [0.665, 0.812] | -0.015 [-0.030, -0.002] | 0.962 [0.923, 0.992] | 0.670 | 0.785 |
| thresholdout | 1957 | 0.770 [0.707, 0.829] | 0.581 | 0.782 [0.726, 0.826] | 0.015 [-0.014, 0.047] | 0.859 [0.730, 0.950] | 0.632 | 0.798 |
| reuse | 1957 | 0.632 [0.564, 0.719] | 0.581 | 0.817 [0.751, 0.865] | 0.050 [0.027, 0.076] | 0.653 [0.630, 0.668] | 0.007 | 0.000 |
| reuse_sign | 1957 | 0.824 [0.782, 0.871] | 0.581 | 0.770 [0.706, 0.833] | 0.004 [-0.027, 0.042] | 0.927 [0.880, 0.962] | 0.020 | 0.050 |
| bonferroni | 1957 | 0.791 [0.712, 0.879] | 0.581 | 0.767 [0.683, 0.824] | 0.000 [0.000, 0.000] | 0.954 [0.928, 0.977] | 0.234 | 0.606 |
| bonferroni_mcnemar | 1957 | 0.735 [0.670, 0.807] | 0.581 | 0.790 [0.716, 0.839] | 0.024 [0.008, 0.049] | 0.864 [0.777, 0.930] | 0.027 | 0.019 |

- Pair `occam_B32&fresh_seed`: not evaluated; occam_B32, fresh_seed never ran on these edits.

