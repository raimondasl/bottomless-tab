# Replay gates without their time-out edits (exploratory): `m4-timeout-20261129`

**Exploratory, not part of the pre-registered analysis** (analysis/timeout_sensitivity.py's docstring). It sits outside Holm and BH and decides no claim.

- Role: descriptive (no test; not in Holm or BH); exploratory, not part of the pre-registered analysis: defined after the replay failure counts were read, before any gate score, label, decide output or evaluator output (decisions 2026-10-31, the researcher's decision, item 2, approved 2026-11-01); outside Holm and BH.
- All edits: evaluator run `m4-eval-scm-all-20261129`; without: `m4-eval-scm-notimeout-20261129`.
- Statistic: the time-out reading (analysis/timeout_sensitivity.py's docstring, approved 2026-11-01): each replay gate's readings from the run without its time-out edits beside its readings on all edits from a 2,000-replicate run on the same copies, at B9's settings, in every stratum, with the evaluator's 95% intervals, the extra cost and the edits removed per stratum (timeout_sensitivity.timeout_sensitivity); exploratory, not part of the pre-registered analysis.
- the all-edits run is the one named by --all; B9 and the time-out docstring each ask only for 'a 2,000-replicate run on the same inputs', and sharing one all-edits run across readings is Claude's choice.
- no other gate, nor H3's best gate, the top-2 rule or H3's Occam statement, is recomputed.
- Flag list sha256: `8b721fa5e2d3daa3dc0ee1be01022201af8a8e3925cea52aa45e0afed039e140`; edits flagged by both gates: 46; failed units of other kinds: {"fresh_seed": {}, "train_cv": {}}.

## n=200, fresh_seed

Edits removed: 22; edits on all: 1893, without: 1871.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8767 [0.8440, 0.9072] | 0.8824 [0.8490, 0.9147] |
| matched_fpr | 0.4419 [0.3337, 0.5237] | 0.4380 [0.3250, 0.5227] |
| matched_dfpr | -0.0783 [-0.1311, -0.0451] | -0.0811 [-0.1359, -0.0460] |
| matched_gain | 0.9814 [0.9590, 0.9998] | 0.9820 [0.9596, 0.9994] |
| native_rate | 0.6212 [0.5392, 0.7006] | 0.6285 [0.5470, 0.7046] |
| native_fpr | 0.5799 [0.4996, 0.6387] | 0.5799 [0.4996, 0.6387] |
| native_gain | 0.9841 [0.9627, 1.0015] | 0.9847 [0.9637, 1.0016] |

Extra cost per decision: all: extra_fits 3.0534, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 156.4244; without: extra_fits 3.0516, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 147.2914.

## n=200, train_cv

Edits removed: 1; edits on all: 1893, without: 1892.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9258 [0.8915, 0.9584] | 0.9258 [0.8912, 0.9583] |
| matched_fpr | 0.4166 [0.2978, 0.5108] | 0.4166 [0.2978, 0.5108] |
| matched_dfpr | -0.1036 [-0.1614, -0.0612] | -0.1036 [-0.1614, -0.0612] |
| matched_gain | 1.0164 [0.9954, 1.0418] | 1.0164 [0.9953, 1.0418] |
| native_rate | 0.4432 [0.3745, 0.5044] | 0.4434 [0.3745, 0.5045] |
| native_fpr | 0.3957 [0.2976, 0.4889] | 0.3957 [0.2976, 0.4889] |
| native_gain | 1.0166 [0.9957, 1.0428] | 1.0166 [0.9956, 1.0428] |

Extra cost per decision: all: extra_fits 5.0889, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 130.2926; without: extra_fits 5.0876, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 129.1778.

## n=2000, fresh_seed

Edits removed: 1; edits on all: 1901, without: 1900.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9519 [0.9217, 0.9771] | 0.9519 [0.9217, 0.9771] |
| matched_fpr | 0.5292 [0.4603, 0.5901] | 0.5292 [0.4603, 0.5901] |
| matched_dfpr | 0.0024 [-0.0119, 0.0158] | 0.0024 [-0.0119, 0.0158] |
| matched_gain | 0.9828 [0.9738, 0.9908] | 0.9828 [0.9738, 0.9908] |
| native_rate | 0.6796 [0.6098, 0.7515] | 0.6800 [0.6101, 0.7522] |
| native_fpr | 0.5387 [0.4662, 0.6050] | 0.5387 [0.4662, 0.6050] |
| native_gain | 0.9830 [0.9736, 0.9909] | 0.9830 [0.9736, 0.9909] |

Extra cost per decision: all: extra_fits 3.0594, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.8800; without: extra_fits 3.0587, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.2468.

## n=2000, train_cv

Edits removed: 1; edits on all: 1901, without: 1900.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8921 [0.8441, 0.9343] | 0.8920 [0.8437, 0.9343] |
| matched_fpr | 0.5624 [0.5040, 0.6176] | 0.5624 [0.5040, 0.6176] |
| matched_dfpr | 0.0355 [0.0152, 0.0612] | 0.0355 [0.0152, 0.0612] |
| matched_gain | 0.9674 [0.9536, 0.9784] | 0.9674 [0.9536, 0.9784] |
| native_rate | 0.4950 [0.4352, 0.5583] | 0.4953 [0.4356, 0.5583] |
| native_fpr | 0.4166 [0.3349, 0.5019] | 0.4166 [0.3349, 0.5019] |
| native_gain | 0.9632 [0.9481, 0.9756] | 0.9632 [0.9481, 0.9756] |

Extra cost per decision: all: extra_fits 5.0991, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 123.6436; without: extra_fits 5.0978, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 122.6261.

## n=20000, fresh_seed

Edits removed: 329; edits on all: 2172, without: 1843.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8835 [0.7788, 0.9638] | 0.9759 [0.9580, 0.9902] |
| matched_fpr | 0.6822 [0.6437, 0.7210] | 0.6340 [0.5829, 0.6752] |
| matched_dfpr | 0.0373 [0.0095, 0.0740] | 0.0054 [0.0012, 0.0117] |
| matched_gain | 0.9311 [0.8458, 0.9806] | 0.9897 [0.9852, 0.9936] |
| native_rate | 0.5893 [0.4603, 0.6963] | 0.6945 [0.6081, 0.7700] |
| native_fpr | 0.5742 [0.4868, 0.6344] | 0.5742 [0.4868, 0.6344] |
| native_gain | 0.9227 [0.8232, 0.9785] | 0.9887 [0.9835, 0.9930] |

Extra cost per decision: all: extra_fits 3.0465, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 214.6219; without: extra_fits 3.0434, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 170.9602.

## n=20000, train_cv

Edits removed: 45; edits on all: 2172, without: 2127.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8996 [0.8627, 0.9320] | 0.8966 [0.8604, 0.9295] |
| matched_fpr | 0.6707 [0.6355, 0.7058] | 0.6659 [0.6246, 0.7043] |
| matched_dfpr | 0.0258 [0.0152, 0.0377] | 0.0275 [0.0167, 0.0389] |
| matched_gain | 0.9764 [0.9640, 0.9839] | 0.9753 [0.9636, 0.9833] |
| native_rate | 0.4332 [0.3665, 0.4984] | 0.4424 [0.3732, 0.5122] |
| native_fpr | 0.4166 [0.3426, 0.4841] | 0.4166 [0.3426, 0.4841] |
| native_gain | 0.9564 [0.9400, 0.9675] | 0.9572 [0.9408, 0.9686] |

Extra cost per decision: all: extra_fits 5.0775, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 193.5121; without: extra_fits 5.0780, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 165.6317.

## n>=2000, fresh_seed

Edits removed: 330; edits on all: 4073, without: 3743.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9183 [0.8622, 0.9633] | 0.9630 [0.9428, 0.9796] |
| matched_fpr | 0.6168 [0.5813, 0.6500] | 0.5851 [0.5362, 0.6255] |
| matched_dfpr | 0.0216 [0.0044, 0.0465] | 0.0033 [-0.0040, 0.0102] |
| matched_gain | 0.9567 [0.9121, 0.9825] | 0.9860 [0.9805, 0.9910] |
| native_rate | 0.6315 [0.5620, 0.6911] | 0.6871 [0.6338, 0.7355] |
| native_fpr | 0.5564 [0.4957, 0.6061] | 0.5564 [0.4957, 0.6061] |
| native_gain | 0.9531 [0.9020, 0.9816] | 0.9857 [0.9797, 0.9908] |

Extra cost per decision: all: extra_fits 3.0525, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 185.3382; without: extra_fits 3.0512, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 160.9534.

## n>=2000, train_cv

Edits removed: 46; edits on all: 4073, without: 4027.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8959 [0.8618, 0.9267] | 0.8942 [0.8608, 0.9258] |
| matched_fpr | 0.6238 [0.5904, 0.6579] | 0.6206 [0.5839, 0.6557] |
| matched_dfpr | 0.0286 [0.0173, 0.0419] | 0.0296 [0.0176, 0.0432] |
| matched_gain | 0.9710 [0.9596, 0.9794] | 0.9708 [0.9597, 0.9793] |
| native_rate | 0.4621 [0.4170, 0.5081] | 0.4673 [0.4187, 0.5193] |
| native_fpr | 0.4166 [0.3536, 0.4741] | 0.4166 [0.3536, 0.4741] |
| native_gain | 0.9598 [0.9456, 0.9702] | 0.9602 [0.9460, 0.9705] |

Extra cost per decision: all: extra_fits 5.0876, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 160.9022; without: extra_fits 5.0873, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 145.3410.

## pooled, fresh_seed

Edits removed: 352; edits on all: 5966, without: 5614.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9046 [0.8642, 0.9386] | 0.9354 [0.9149, 0.9544] |
| matched_fpr | 0.5756 [0.5400, 0.6098] | 0.5481 [0.4957, 0.5902] |
| matched_dfpr | -0.0028 [-0.0181, 0.0186] | -0.0188 [-0.0339, -0.0073] |
| matched_gain | 0.9649 [0.9319, 0.9846] | 0.9853 [0.9767, 0.9922] |
| native_rate | 0.6282 [0.5729, 0.6754] | 0.6676 [0.6193, 0.7091] |
| native_fpr | 0.5638 [0.5120, 0.6046] | 0.5638 [0.5120, 0.6046] |
| native_gain | 0.9630 [0.9259, 0.9846] | 0.9854 [0.9769, 0.9925] |

Extra cost per decision: all: extra_fits 3.0528, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 176.1639; without: extra_fits 3.0513, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 156.4002.

## pooled, train_cv

Edits removed: 47; edits on all: 5966, without: 5919.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9055 [0.8782, 0.9314] | 0.9044 [0.8775, 0.9304] |
| matched_fpr | 0.5817 [0.5453, 0.6143] | 0.5784 [0.5366, 0.6135] |
| matched_dfpr | 0.0034 [-0.0079, 0.0150] | 0.0034 [-0.0077, 0.0156] |
| matched_gain | 0.9830 [0.9720, 0.9931] | 0.9831 [0.9721, 0.9930] |
| native_rate | 0.4561 [0.4211, 0.4923] | 0.4597 [0.4229, 0.5003] |
| native_fpr | 0.4101 [0.3574, 0.4599] | 0.4101 [0.3574, 0.4599] |
| native_gain | 0.9779 [0.9664, 0.9884] | 0.9782 [0.9668, 0.9886] |

Extra cost per decision: all: extra_fits 5.0880, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.1898; without: extra_fits 5.0874, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 140.1745.

## What this does not show

- It conditions on the replays' own outcome (for training CV, the gate's decision), so it does not estimate the gates under adequate limits, and it cannot separate load from the machines' known train mismatch (PREREG.md:1059; analysis/timeout_sensitivity.py's docstring).
- No other gate, nor H3's best gate, the top-2 rule or H3's Occam statement, is recomputed.
