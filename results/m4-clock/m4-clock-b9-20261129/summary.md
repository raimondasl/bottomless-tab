# Replay gates without the clock-reading edits (R47, B9): `m4-clock-b9-20261129`

- Role: descriptive (no test; not in Holm or BH); pre-specified sensitivity analysis (section 7.4).
- All edits: evaluator run `m4-eval-scm-all-20261129`; without: `m4-eval-scm-noclock-20261129`.
- Statistic: B9 (PREREG.md:1538-1539): fresh-seed replay's and training CV's own readings from the run without the clock-reading edits beside their readings on all edits from a 2,000-replicate run on the same inputs, both at the frozen settings (B = 2,000, the scm seed string), in every stratum, with the evaluator's 95% intervals, the extra cost and the edits removed per stratum (post_freeze.clock_sensitivity); a pre-specified sensitivity analysis outside Holm and BH (section 7.4).
- the all-edits run is the one named by --all; B9 and the time-out docstring each ask only for 'a 2,000-replicate run on the same inputs', and sharing one all-edits run across readings is Claude's choice.
- no other gate, nor H3's best gate, the top-2 rule or H3's Occam statement, is recomputed.

## n=200, fresh_seed

Edits removed: 0; edits on all: 1893, without: 1893.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8767 [0.8440, 0.9072] | 0.8767 [0.8440, 0.9072] |
| matched_fpr | 0.4419 [0.3337, 0.5237] | 0.4419 [0.3337, 0.5237] |
| matched_dfpr | -0.0783 [-0.1311, -0.0451] | -0.0783 [-0.1311, -0.0451] |
| matched_gain | 0.9814 [0.9590, 0.9998] | 0.9814 [0.9590, 0.9998] |
| native_rate | 0.6212 [0.5392, 0.7006] | 0.6212 [0.5392, 0.7006] |
| native_fpr | 0.5799 [0.4996, 0.6387] | 0.5799 [0.4996, 0.6387] |
| native_gain | 0.9841 [0.9627, 1.0015] | 0.9841 [0.9627, 1.0015] |

Extra cost per decision: all: extra_fits 3.0534, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 156.4244; without: extra_fits 3.0534, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 156.4244.

## n=200, train_cv

Edits removed: 0; edits on all: 1893, without: 1893.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9258 [0.8915, 0.9584] | 0.9258 [0.8915, 0.9584] |
| matched_fpr | 0.4166 [0.2978, 0.5108] | 0.4166 [0.2978, 0.5108] |
| matched_dfpr | -0.1036 [-0.1614, -0.0612] | -0.1036 [-0.1614, -0.0612] |
| matched_gain | 1.0164 [0.9954, 1.0418] | 1.0164 [0.9954, 1.0418] |
| native_rate | 0.4432 [0.3745, 0.5044] | 0.4432 [0.3745, 0.5044] |
| native_fpr | 0.3957 [0.2976, 0.4889] | 0.3957 [0.2976, 0.4889] |
| native_gain | 1.0166 [0.9957, 1.0428] | 1.0166 [0.9957, 1.0428] |

Extra cost per decision: all: extra_fits 5.0889, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 130.2926; without: extra_fits 5.0889, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 130.2926.

## n=2000, fresh_seed

Edits removed: 0; edits on all: 1901, without: 1901.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9519 [0.9217, 0.9771] | 0.9519 [0.9217, 0.9771] |
| matched_fpr | 0.5292 [0.4603, 0.5901] | 0.5292 [0.4603, 0.5901] |
| matched_dfpr | 0.0024 [-0.0119, 0.0158] | 0.0024 [-0.0119, 0.0158] |
| matched_gain | 0.9828 [0.9738, 0.9908] | 0.9828 [0.9738, 0.9908] |
| native_rate | 0.6796 [0.6098, 0.7515] | 0.6796 [0.6098, 0.7515] |
| native_fpr | 0.5387 [0.4662, 0.6050] | 0.5387 [0.4662, 0.6050] |
| native_gain | 0.9830 [0.9736, 0.9909] | 0.9830 [0.9736, 0.9909] |

Extra cost per decision: all: extra_fits 3.0594, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.8800; without: extra_fits 3.0594, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.8800.

## n=2000, train_cv

Edits removed: 0; edits on all: 1901, without: 1901.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8921 [0.8441, 0.9343] | 0.8921 [0.8441, 0.9343] |
| matched_fpr | 0.5624 [0.5040, 0.6176] | 0.5624 [0.5040, 0.6176] |
| matched_dfpr | 0.0355 [0.0152, 0.0612] | 0.0355 [0.0152, 0.0612] |
| matched_gain | 0.9674 [0.9536, 0.9784] | 0.9674 [0.9536, 0.9784] |
| native_rate | 0.4950 [0.4352, 0.5583] | 0.4950 [0.4352, 0.5583] |
| native_fpr | 0.4166 [0.3349, 0.5019] | 0.4166 [0.3349, 0.5019] |
| native_gain | 0.9632 [0.9481, 0.9756] | 0.9632 [0.9481, 0.9756] |

Extra cost per decision: all: extra_fits 5.0991, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 123.6436; without: extra_fits 5.0991, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 123.6436.

## n=20000, fresh_seed

Edits removed: 0; edits on all: 2172, without: 2172.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8835 [0.7788, 0.9638] | 0.8835 [0.7788, 0.9638] |
| matched_fpr | 0.6822 [0.6437, 0.7210] | 0.6822 [0.6437, 0.7210] |
| matched_dfpr | 0.0373 [0.0095, 0.0740] | 0.0373 [0.0095, 0.0740] |
| matched_gain | 0.9311 [0.8458, 0.9806] | 0.9311 [0.8458, 0.9806] |
| native_rate | 0.5893 [0.4603, 0.6963] | 0.5893 [0.4603, 0.6963] |
| native_fpr | 0.5742 [0.4868, 0.6344] | 0.5742 [0.4868, 0.6344] |
| native_gain | 0.9227 [0.8232, 0.9785] | 0.9227 [0.8232, 0.9785] |

Extra cost per decision: all: extra_fits 3.0465, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 214.6219; without: extra_fits 3.0465, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 214.6219.

## n=20000, train_cv

Edits removed: 0; edits on all: 2172, without: 2172.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8996 [0.8627, 0.9320] | 0.8996 [0.8627, 0.9320] |
| matched_fpr | 0.6707 [0.6355, 0.7058] | 0.6707 [0.6355, 0.7058] |
| matched_dfpr | 0.0258 [0.0152, 0.0377] | 0.0258 [0.0152, 0.0377] |
| matched_gain | 0.9764 [0.9640, 0.9839] | 0.9764 [0.9640, 0.9839] |
| native_rate | 0.4332 [0.3665, 0.4984] | 0.4332 [0.3665, 0.4984] |
| native_fpr | 0.4166 [0.3426, 0.4841] | 0.4166 [0.3426, 0.4841] |
| native_gain | 0.9564 [0.9400, 0.9675] | 0.9564 [0.9400, 0.9675] |

Extra cost per decision: all: extra_fits 5.0775, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 193.5121; without: extra_fits 5.0775, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 193.5121.

## n>=2000, fresh_seed

Edits removed: 0; edits on all: 4073, without: 4073.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9183 [0.8622, 0.9633] | 0.9183 [0.8622, 0.9633] |
| matched_fpr | 0.6168 [0.5813, 0.6500] | 0.6168 [0.5813, 0.6500] |
| matched_dfpr | 0.0216 [0.0044, 0.0465] | 0.0216 [0.0044, 0.0465] |
| matched_gain | 0.9567 [0.9121, 0.9825] | 0.9567 [0.9121, 0.9825] |
| native_rate | 0.6315 [0.5620, 0.6911] | 0.6315 [0.5620, 0.6911] |
| native_fpr | 0.5564 [0.4957, 0.6061] | 0.5564 [0.4957, 0.6061] |
| native_gain | 0.9531 [0.9020, 0.9816] | 0.9531 [0.9020, 0.9816] |

Extra cost per decision: all: extra_fits 3.0525, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 185.3382; without: extra_fits 3.0525, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 185.3382.

## n>=2000, train_cv

Edits removed: 0; edits on all: 4073, without: 4073.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.8959 [0.8618, 0.9267] | 0.8959 [0.8618, 0.9267] |
| matched_fpr | 0.6238 [0.5904, 0.6579] | 0.6238 [0.5904, 0.6579] |
| matched_dfpr | 0.0286 [0.0173, 0.0419] | 0.0286 [0.0173, 0.0419] |
| matched_gain | 0.9710 [0.9596, 0.9794] | 0.9710 [0.9596, 0.9794] |
| native_rate | 0.4621 [0.4170, 0.5081] | 0.4621 [0.4170, 0.5081] |
| native_fpr | 0.4166 [0.3536, 0.4741] | 0.4166 [0.3536, 0.4741] |
| native_gain | 0.9598 [0.9456, 0.9702] | 0.9598 [0.9456, 0.9702] |

Extra cost per decision: all: extra_fits 5.0876, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 160.9022; without: extra_fits 5.0876, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 160.9022.

## pooled, fresh_seed

Edits removed: 0; edits on all: 5966, without: 5966.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9046 [0.8642, 0.9386] | 0.9046 [0.8642, 0.9386] |
| matched_fpr | 0.5756 [0.5400, 0.6098] | 0.5756 [0.5400, 0.6098] |
| matched_dfpr | -0.0028 [-0.0181, 0.0186] | -0.0028 [-0.0181, 0.0186] |
| matched_gain | 0.9649 [0.9319, 0.9846] | 0.9649 [0.9319, 0.9846] |
| native_rate | 0.6282 [0.5729, 0.6754] | 0.6282 [0.5729, 0.6754] |
| native_fpr | 0.5638 [0.5120, 0.6046] | 0.5638 [0.5120, 0.6046] |
| native_gain | 0.9630 [0.9259, 0.9846] | 0.9630 [0.9259, 0.9846] |

Extra cost per decision: all: extra_fits 3.0528, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 176.1639; without: extra_fits 3.0528, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 176.1639.

## pooled, train_cv

Edits removed: 0; edits on all: 5966, without: 5966.

| Metric | All edits (point [95% interval]) | Without (point [95% interval]) |
|---|---|---|
| auc | 0.9055 [0.8782, 0.9314] | 0.9055 [0.8782, 0.9314] |
| matched_fpr | 0.5817 [0.5453, 0.6143] | 0.5817 [0.5453, 0.6143] |
| matched_dfpr | 0.0034 [-0.0079, 0.0150] | 0.0034 [-0.0079, 0.0150] |
| matched_gain | 0.9830 [0.9720, 0.9931] | 0.9830 [0.9720, 0.9931] |
| native_rate | 0.4561 [0.4211, 0.4923] | 0.4561 [0.4211, 0.4923] |
| native_fpr | 0.4101 [0.3574, 0.4599] | 0.4101 [0.3574, 0.4599] |
| native_gain | 0.9779 [0.9664, 0.9884] | 0.9779 [0.9664, 0.9884] |

Extra cost per decision: all: extra_fits 5.0880, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.1898; without: extra_fits 5.0880, extra_llm_calls 0.0000, extra_usd 0.0000, extra_cpu_seconds 151.1898.

## What this does not show

- The reading without the edits is on a subset chosen by a code feature (the child's or the parent's train.py reads the clock), so it is not H3's claim, which is about all edits (section 7.4); the scan is a lower bound, so some clock-reading edits stay in.
- No other gate, nor H3's best gate, the top-2 rule or H3's Occam statement, is recomputed.
