# Gate tables `m4-occam-sweep-20261129` (`--select occam-sweep`)

**EXPLORATORY.** R41: the Occam B sweep, B = 0 (fresh-agent recovery), 16, 32 and 64, each on its own edits with k = 1's matched target recomputed there (PREREG.md:843, :1012, :1041); no B0/B32 comparison restricted to the subsample is computed.

Each row copies the evaluator's own `summary.json` (gates/evaluate.py): intervals are its percentile intervals over the B replicates of its run.

## `m4-eval-scm-all-20261129` (scm; B = 2000, 95% intervals)

### n=200

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_agent_recovery (subset) | exploratory | 1893 | 0.669 [0.614, 0.726] | 0.459 | 0.603 [0.538, 0.665] | 0.083 [0.020, 0.164] | 0.679 [0.486, 0.844] | 0.086 | 0.383 | 3.0 / 3.0 / 0.0023 / 26.3 |
| occam_B16 (subset) | exploratory | 156 | 0.722 [0.567, 0.866] | 0.410 | 0.500 [0.275, 0.646] | 0.000 [-0.163, 0.108] | 0.863 [0.605, 0.965] | 0.737 | 0.678 | 3.0 / 4.0 / 0.0019 / 177.7 |
| occam_B32 (subset) | exploratory | 1893 | 0.807 [0.768, 0.844] | 0.459 | 0.483 [0.399, 0.562] | -0.037 [-0.074, 0.001] | 0.885 [0.831, 0.932] | 0.812 | 0.694 | 3.0 / 4.0 / 0.0017 / 50.3 |
| occam_B64 (subset) | exploratory | 156 | 0.804 [0.668, 0.921] | 0.410 | 0.422 [0.254, 0.575] | -0.078 [-0.197, 0.050] | 0.779 [0.371, 0.984] | 0.859 | 0.694 | 3.0 / 4.0 / 0.0018 / 177.0 |

### n=2000

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_agent_recovery (subset) | exploratory | 1901 | 0.652 [0.579, 0.715] | 0.666 | 0.607 [0.548, 0.663] | 0.080 [0.044, 0.119] | 0.802 [0.660, 0.911] | 0.072 | 0.199 | 3.0 / 3.0 / 0.0023 / 24.0 |
| occam_B16 (subset) | exploratory | 146 | 0.721 [0.547, 0.874] | 0.616 | 0.689 [0.556, 0.797] | 0.111 [0.025, 0.202] | 0.831 [0.579, 0.956] | 0.658 | 0.708 | 3.0 / 4.0 / 0.0021 / 185.3 |
| occam_B32 (subset) | exploratory | 1901 | 0.839 [0.799, 0.875] | 0.666 | 0.583 [0.525, 0.636] | 0.056 [0.034, 0.080] | 0.920 [0.880, 0.949] | 0.815 | 0.658 | 3.0 / 4.0 / 0.0019 / 47.7 |
| occam_B64 (subset) | exploratory | 146 | 0.814 [0.615, 0.960] | 0.616 | 0.633 [0.500, 0.750] | 0.056 [-0.015, 0.153] | 0.956 [0.871, 0.995] | 0.842 | 0.732 | 3.0 / 4.0 / 0.0020 / 188.2 |

### n=20000

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_agent_recovery (subset) | exploratory | 2172 | 0.625 [0.580, 0.685] | 0.802 | 0.670 [0.640, 0.711] | 0.025 [0.012, 0.053] | 0.936 [0.855, 0.971] | 0.096 | 0.383 | 3.0 / 3.0 / 0.0023 / 26.8 |
| occam_B16 (subset) | exploratory | 160 | 0.684 [0.497, 0.855] | 0.781 | 0.784 [0.680, 0.884] | 0.080 [0.033, 0.129] | 0.923 [0.772, 0.979] | 0.669 | 0.766 | 3.0 / 4.0 / 0.0018 / 188.9 |
| occam_B32 (subset) | exploratory | 2172 | 0.865 [0.824, 0.900] | 0.802 | 0.690 [0.656, 0.723] | 0.045 [0.031, 0.060] | 0.898 [0.853, 0.939] | 0.810 | 0.693 | 3.0 / 4.0 / 0.0017 / 51.8 |
| occam_B64 (subset) | exploratory | 160 | 0.915 [0.773, 0.998] | 0.781 | 0.728 [0.620, 0.838] | 0.024 [0.000, 0.066] | 0.862 [0.528, 0.997] | 0.812 | 0.738 | 3.0 / 4.0 / 0.0017 / 189.2 |

### n>=2000

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_agent_recovery (subset) | exploratory | 4073 | 0.635 [0.594, 0.680] | 0.739 | 0.642 [0.607, 0.680] | 0.047 [0.027, 0.073] | 0.866 [0.777, 0.931] | 0.085 | 0.310 | 3.0 / 3.0 / 0.0023 / 25.5 |
| occam_B16 (subset) | exploratory | 306 | 0.705 [0.597, 0.808] | 0.703 | 0.742 [0.665, 0.820] | 0.091 [0.054, 0.137] | 0.872 [0.697, 0.946] | 0.663 | 0.739 | 3.0 / 4.0 / 0.0020 / 187.2 |
| occam_B32 (subset) | exploratory | 4073 | 0.852 [0.821, 0.880] | 0.739 | 0.644 [0.613, 0.676] | 0.049 [0.036, 0.066] | 0.910 [0.879, 0.935] | 0.812 | 0.677 | 3.0 / 4.0 / 0.0018 / 49.8 |
| occam_B64 (subset) | exploratory | 306 | 0.864 [0.729, 0.960] | 0.703 | 0.688 [0.602, 0.769] | 0.037 [0.000, 0.092] | 0.916 [0.763, 0.991] | 0.827 | 0.735 | 3.0 / 4.0 / 0.0018 / 188.7 |

### pooled

| Gate | Label | Edits | AUC | Matched share | FPR at matched | FPR minus reference's | Gain retained | Own-rule share | Own-rule FPR | Extra fits / LLM calls / $ / CPU s per decision |
|---|---|---:|---|---:|---|---|---|---:|---:|---|
| fresh_agent_recovery (subset) | exploratory | 5966 | 0.646 [0.608, 0.685] | 0.650 | 0.631 [0.595, 0.670] | 0.052 [0.028, 0.087] | 0.828 [0.692, 0.905] | 0.085 | 0.333 | 3.0 / 3.0 / 0.0023 / 25.7 |
| occam_B16 (subset) | exploratory | 462 | 0.717 [0.619, 0.808] | 0.604 | 0.681 [0.588, 0.760] | 0.065 [0.004, 0.116] | 0.872 [0.753, 0.940] | 0.688 | 0.717 | 3.0 / 4.0 / 0.0019 / 184.0 |
| occam_B32 (subset) | exploratory | 5966 | 0.838 [0.814, 0.861] | 0.650 | 0.603 [0.569, 0.636] | 0.025 [0.008, 0.043] | 0.903 [0.880, 0.923] | 0.812 | 0.682 | 3.0 / 4.0 / 0.0018 / 50.0 |
| occam_B64 (subset) | exploratory | 462 | 0.845 [0.752, 0.919] | 0.604 | 0.616 [0.537, 0.694] | 0.000 [-0.044, 0.056] | 0.870 [0.701, 0.973] | 0.838 | 0.721 | 3.0 / 4.0 / 0.0018 / 184.8 |

