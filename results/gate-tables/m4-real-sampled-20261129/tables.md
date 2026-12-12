# Gate tables `m4-real-sampled-20261129` (`--select sampled-real`)

**EXPLORATORY; OUTSIDE BH.** R25: the real-data sampled gates on the fixed 50% loop sample (PREREG.md:680, :1669), each a subset gate compared with k = 1 on its own edits (PREREG.md:843).

Each row copies the evaluator's own `summary.json` (gates/evaluate.py): intervals are its percentile intervals over the B replicates of its run.

## `m3-eval-real` (real; B = 20000, 95% intervals)

### n=200

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_seed (subset) | exploratory; outside BH | 1039 | 0.812 [0.734, 0.880] | 0.368 | 0.571 [0.436, 0.700] | -0.099 [-0.168, -0.050] | 0.968 [0.935, 0.998] | 0.526 | 0.694 | 3.1 / 0.0 / 0.0000 / 129.7 |
| train_cv (subset) | exploratory; outside BH | 1039 | 0.854 [0.791, 0.914] | 0.368 | 0.560 [0.381, 0.711] | -0.110 [-0.205, -0.047] | 0.996 [0.973, 1.022] | 0.300 | 0.462 | 5.1 / 0.0 / 0.0000 / 131.9 |
| fresh_agent_recovery (subset) | exploratory; outside BH | 1039 | 0.700 [0.638, 0.785] | 0.368 | 0.681 [0.537, 0.785] | 0.010 [-0.058, 0.069] | 0.786 [0.675, 0.889] | 0.077 | 0.225 | 3.0 / 3.0 / 0.0024 / 18.7 |
| occam_B32 (subset) | exploratory; outside BH | 1039 | 0.742 [0.664, 0.808] | 0.368 | 0.607 [0.487, 0.731] | -0.063 [-0.101, -0.018] | 0.902 [0.852, 0.955] | 0.795 | 0.805 | 3.0 / 4.0 / 0.0021 / 36.5 |

- Pair `occam_B32&fresh_seed` (exploratory; outside BH) on the 1039 edits (30 loops) that carry both: AUC occam_B32 0.742 [0.664, 0.808], fresh_seed 0.812 [0.734, 0.880]; difference -0.070 [-0.164, 0.037].

### n=2000

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_seed (subset) | exploratory; outside BH | 1130 | 0.884 [0.817, 0.947] | 0.581 | 0.651 [0.508, 0.738] | -0.021 [-0.046, -0.007] | 0.978 [0.964, 0.988] | 0.665 | 0.694 | 3.1 / 0.0 / 0.0000 / 122.9 |
| train_cv (subset) | exploratory; outside BH | 1130 | 0.854 [0.783, 0.922] | 0.581 | 0.672 [0.517, 0.758] | 0.000 [-0.048, 0.042] | 0.962 [0.938, 0.978] | 0.391 | 0.525 | 5.1 / 0.0 / 0.0000 / 131.4 |
| fresh_agent_recovery (subset) | exploratory; outside BH | 1130 | 0.712 [0.606, 0.805] | 0.581 | 0.710 [0.594, 0.766] | 0.038 [-0.030, 0.106] | 0.849 [0.753, 0.949] | 0.072 | 0.160 | 3.0 / 3.0 / 0.0025 / 19.2 |
| occam_B32 (subset) | exploratory; outside BH | 1130 | 0.800 [0.749, 0.855] | 0.581 | 0.681 [0.521, 0.771] | 0.009 [-0.039, 0.041] | 0.940 [0.895, 0.969] | 0.786 | 0.762 | 3.0 / 4.0 / 0.0022 / 37.9 |

- Pair `occam_B32&fresh_seed` (exploratory; outside BH) on the 1130 edits (30 loops) that carry both: AUC occam_B32 0.800 [0.749, 0.855], fresh_seed 0.884 [0.817, 0.947]; difference -0.084 [-0.155, -0.013].

### pooled

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_seed (subset) | exploratory; outside BH | 2169 | 0.850 [0.790, 0.908] | 0.479 | 0.619 [0.521, 0.691] | -0.052 [-0.074, -0.031] | 0.974 [0.953, 0.989] | 0.598 | 0.694 | 3.1 / 0.0 / 0.0000 / 126.1 |
| train_cv (subset) | exploratory; outside BH | 2169 | 0.855 [0.799, 0.910] | 0.479 | 0.634 [0.510, 0.716] | -0.038 [-0.079, -0.007] | 0.978 [0.963, 0.993] | 0.348 | 0.499 | 5.1 / 0.0 / 0.0000 / 131.7 |
| fresh_agent_recovery (subset) | exploratory; outside BH | 2169 | 0.709 [0.656, 0.780] | 0.479 | 0.700 [0.596, 0.752] | 0.029 [-0.026, 0.073] | 0.819 [0.743, 0.915] | 0.074 | 0.193 | 3.0 / 3.0 / 0.0024 / 18.9 |
| occam_B32 (subset) | exploratory; outside BH | 2169 | 0.771 [0.715, 0.822] | 0.479 | 0.651 [0.531, 0.732] | -0.020 [-0.058, 0.009] | 0.924 [0.884, 0.957] | 0.790 | 0.783 | 3.0 / 4.0 / 0.0021 / 37.2 |

- Pair `occam_B32&fresh_seed` (exploratory; outside BH) on the 2169 edits (60 loops) that carry both: AUC occam_B32 0.771 [0.715, 0.822], fresh_seed 0.850 [0.790, 0.908]; difference -0.079 [-0.151, -0.006].

