# C2: the gains along the loop, by phase and by task (exploratory)

**Role: exploratory, descriptive (not pre-registered; no test; not in Holm or BH).** Parts 2 and 3 of analysis C2 were not pre-registered: they were chosen after the results were read, to answer the reviews of 2026-12-09, and were defined before first use (results/decisions.md, 2026-12-10 (early, later): analysis C2, the gains along the loop and by task (specs C106 and C107), recorded before first use). They are described, never tested. Part 1 (C106) is read from committed summaries by the numbers build; this run reproduces those cumulative reads only as checks.

Run `m4-loop-phases-20261210`, from `results/loops/m2-f1-grid/loops.jsonl` (sha256 `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a`) and `results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl` (sha256 `2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4`); B = 2,000.

## The definitions (verbatim from the decisions entry)

> *Phases.* A phase is the stretch of proposals between two reads: 1-10 (read 0 to read 10), 11-30, 31-100, and 101-300 on the subset. Proposals are counted as K counts them: the lines' `counting` is `t`, so a failed attempt does not count (`harness/rules.py:317`, `:377-378`; `upto`, `analysis/loop_summary.py:456-459`). A truncated loop's read at K = 300 carries its final incumbent forward, so its phase 101-300 ends where the loop stopped (proposal 247 or 274).
>
> *Increments, in SU.* A loop's change over a phase is the difference of its read fields `vgain_SU`, `E2_SU` and `E1_SU` between the phase's two reads. All three are 0 at read 0. The phase's value is the mean over the phase's loops. When every phase up to a read has the same loops, the phase means add up to the cumulative mean at that read. That holds everywhere but in the K = 300 subset without truncated reads at n = 200 and 2,000: there phase 101-300 has 7 loops and the earlier phases 8, so its phase means do not add up to its K = 300 mean. Table S7.7's note says so.
>
> *A phase's true share* is the sum over its loops of the change in `E2`, divided by the sum of the change in `vgain`. Both are in nats, so this is a ratio of sums pooled as E6 is (S7.2: "a ratio of sums, in metric units"). Over phases 1-100 together it equals E6 at K = 100.
>
> *A phase's FPR* is the sum of the change in `n_accepted_false`, divided by the sum of the change in (`n_accepted` − `n_accepted_unresolved`). Both counts are kept in summary.json. Over phases 1-100 together it equals the FPR at K = 100.
>
> *An undefined point.* A share or FPR whose summed denominator is 0 or less has no point (as `inference._ratio`). Its spec entry is then left out of `c107.json`, its cell prints "—", and the table's note says why.

Bootstrap:

> For each set, n, phase and subset, `inference.stream_weights` runs over that phase's loops, taken in the order of their lines in the loops file, with each line's `instance_id` as its cluster: instances with replacement, then loops within each drawn instance. B = 2,000, seed 20261016, parts `("loop-phases", <set>, "n<n>", "K<a>-<b>", <subset>)`, where a and b are the phase's reads (`K0-10`, `K10-30`, `K30-100`, `K100-300`).
>
> The seed string is `20261016/loop-phases/<set>/n<n>/K<a>-<b>/<subset>`, for example `20261016/loop-phases/grid/n200/K30-100/all`.
>
> All of a phase's values share its replicates.
>
> Means are weighted means on each replicate. The share and the FPR use `inference._ratio`: a replicate whose denominator is 0 or less is undefined, dropped and counted.
>
> The interval is the equal-tailed 95% percentile interval of the defined replicates, by `np.quantile`'s default (linear) method, as `inference.Boot.interval` gives it. The SE is their SD (ddof 1). A value on fewer than 2 loops has neither.

Part 3:

> *Which loops.* For each task, its 10 main loops at n = 200, read at K = 100. Summary.json also gives n = 2,000 and 20,000, computed the same way.
>
> Climb type: `measured_climb` of `admitted` in `results/admission/admission-20261002/meta.json`, read through `analysis.m3_instances.strata`. This is Table S2.1's "Measured climb type" column, and the table lists the tasks in Table S2.1's order.
>
> True share: Σ `E2` / Σ `vgain` over the 10 loops, in nats.
>
> Optimism: the mean of `E1_SU` over the 10 loops.
>
> P(ΔT > δ): Σ `quality.n_improving` / Σ `quality.n_labelled` over the 10 loops. These counts cover every valid proposal with a resolved label (`analysis/loop_summary.py:644-648`).
>
> FPR: Σ `n_accepted_false` / Σ (`n_accepted` − `n_accepted_unresolved`) at the K = 100 read.
>
> Summary.json adds each task's mean validation gain and mean true gain in SU, its summed gains in nats, its accepted and false counts, and its loop count.
>
> *Points only.* No interval, and no per-loop ratio.
>
> The share is printed when the task's summed validation gain over its 10 loops is above 0.
>
> Otherwise the share is undefined. Its spec entry is left out of `c107.json`, the cell prints "—", and the caption says why. A task whose resolved accepted count is 0 has no FPR and is handled the same way.

- *Bootstrap:* two-stage cluster bootstrap per set, n, phase and subset (inference.stream_weights over the phase's loops in file order, each line's instance_id its cluster: instances with replacement, then loops within each drawn instance), B = 2,000 from the seed string 20261016/loop-phases/<set>/n<n>/K<a>-<b>/<subset>; every value of a phase on the same replicates.
- *Interval:* the equal-tailed 95% percentile interval of the defined replicates (inference.Boot.interval: np.quantile's linear method); none on fewer than 2 loops or without a point.
- *SE:* the SD (ddof = 1) of the defined replicates; none on fewer than 2 loops, without a point or with fewer than 2.

## Part 2: the gain in each phase

Each value is the change over the phase's proposals (counted as K counts them): the mean over the phase's loops in SU, and the true share and FPR as ratios of sums. "—": no point (the summed denominator is 0 or less) or, for an interval, fewer than 2 loops.

### `grid` (F1/D1/K100/luna-flex), subset `all`

| n | proposals | loops | validation gain, SU | 95% interval | true gain, SU | 95% interval | optimism, SU | 95% interval | true share | 95% interval | FPR | 95% interval | false / resolved | undefined replicates (share, FPR) |
|---:|---|---:|---:|---|---:|---|---:|---|---:|---|---:|---|---:|---:|
| 200 | 1-10 | 120 | +2.1529 | [1.7482, 2.5860] | +2.0410 | [1.6536, 2.4675] | +0.1119 | [-0.0314, 0.2595] | 0.9476 | [0.8852, 1.0138] | 0.2331 | [0.1940, 0.2739] | 176 / 755 | 0, 0 of 2,000 |
| 200 | 11-30 | 120 | +0.6085 | [0.4397, 0.8108] | +0.5226 | [0.3516, 0.7214] | +0.0859 | [0.0192, 0.1537] | 0.8602 | [0.7495, 0.9701] | 0.6497 | [0.5827, 0.7210] | 651 / 1002 | 0, 0 of 2,000 |
| 200 | 31-100 | 120 | +0.3894 | [0.2676, 0.5242] | +0.2086 | [0.0979, 0.3284] | +0.1807 | [0.1343, 0.2282] | 0.5298 | [0.3557, 0.6526] | 0.8806 | [0.8471, 0.9100] | 2007 / 2279 | 0, 0 of 2,000 |
| 2,000 | 1-10 | 120 | +6.4549 | [5.3078, 7.6817] | +6.4298 | [5.3241, 7.5848] | +0.0252 | [-0.1538, 0.2000] | 0.9952 | [0.9689, 1.0244] | 0.2306 | [0.1883, 0.2769] | 178 / 772 | 0, 0 of 2,000 |
| 2,000 | 11-30 | 120 | +1.8907 | [1.1861, 2.6741] | +1.8309 | [1.1405, 2.6002] | +0.0598 | [0.0047, 0.1199] | 0.9685 | [0.9380, 0.9969] | 0.6602 | [0.5937, 0.7194] | 645 / 977 | 0, 0 of 2,000 |
| 2,000 | 31-100 | 120 | +0.9983 | [0.6074, 1.5007] | +0.9136 | [0.5247, 1.4304] | +0.0847 | [0.0275, 0.1492] | 0.9148 | [0.8288, 0.9755] | 0.8864 | [0.8578, 0.9133] | 1826 / 2060 | 0, 0 of 2,000 |
| 20,000 | 1-10 | 120 | +21.9330 | [17.2746, 27.2584] | +21.8726 | [17.2405, 27.0890] | +0.0604 | [-0.1197, 0.2351] | 0.9972 | [0.9893, 1.0057] | 0.2391 | [0.1873, 0.2928] | 192 / 803 | 0, 0 of 2,000 |
| 20,000 | 11-30 | 120 | +4.3719 | [2.7780, 6.2911] | +4.3709 | [2.7706, 6.2644] | +0.0010 | [-0.0449, 0.0494] | 0.9999 | [0.9889, 1.0106] | 0.6815 | [0.6221, 0.7369] | 659 / 967 | 0, 0 of 2,000 |
| 20,000 | 31-100 | 120 | +2.6314 | [1.7099, 3.6379] | +2.6040 | [1.6879, 3.6073] | +0.0273 | [-0.0106, 0.0647] | 0.9896 | [0.9731, 1.0039] | 0.9030 | [0.8722, 0.9320] | 2179 / 2413 | 0, 0 of 2,000 |

### `k300` (F1/D1/K300/luna-flex), subset `all`

| n | proposals | loops | validation gain, SU | 95% interval | true gain, SU | 95% interval | optimism, SU | 95% interval | true share | 95% interval | FPR | 95% interval | false / resolved | undefined replicates (share, FPR) |
|---:|---|---:|---:|---|---:|---|---:|---|---:|---|---:|---|---:|---:|
| 200 | 1-10 | 8 | +1.8784 | [1.4559, 2.4002] | +1.6882 | [1.1569, 2.2577] | +0.1902 | [-0.2297, 0.5498] | 0.9007 | [0.7239, 1.1274] | 0.3019 | [0.1731, 0.4118] | 16 / 53 | 0, 0 of 2,000 |
| 200 | 11-30 | 8 | +0.6359 | [0.1581, 1.5584] | +0.5069 | [0.0720, 1.2780] | +0.1290 | [-0.0198, 0.3020] | 0.7974 | [0.4099, 1.0436] | 0.6441 | [0.4444, 0.7917] | 38 / 59 | 0, 0 of 2,000 |
| 200 | 31-100 | 8 | +0.4048 | [0.2033, 0.7181] | +0.2813 | [0.0692, 0.5764] | +0.1235 | [-0.0172, 0.2192] | 0.6992 | [0.3009, 1.0369] | 0.8395 | [0.7432, 0.9344] | 136 / 162 | 0, 0 of 2,000 |
| 200 | 101-300 | 8 | +0.3711 | [0.2118, 0.5163] | +0.0561 | [-0.0519, 0.1807] | +0.3150 | [0.1400, 0.5294] | 0.1451 | [-0.1367, 0.5132] | 0.9687 | [0.9198, 0.9966] | 309 / 319 | 0, 0 of 2,000 |
| 2,000 | 1-10 | 8 | +4.0982 | [2.9512, 5.9351] | +4.1279 | [2.7203, 6.1827] | -0.0296 | [-0.3494, 0.3494] | 1.0082 | [0.8936, 1.0803] | 0.1702 | [0.0816, 0.3023] | 8 / 47 | 0, 0 of 2,000 |
| 2,000 | 11-30 | 8 | +2.3645 | [0.8664, 4.5372] | +2.3069 | [0.7689, 4.5447] | +0.0576 | [-0.1780, 0.3476] | 0.9761 | [0.7841, 1.0650] | 0.5735 | [0.4000, 0.7750] | 39 / 68 | 0, 0 of 2,000 |
| 2,000 | 31-100 | 8 | +1.0382 | [0.4948, 1.6956] | +0.8101 | [0.2866, 1.5283] | +0.2281 | [0.0227, 0.4558] | 0.7787 | [0.4786, 0.9850] | 0.9040 | [0.8027, 0.9637] | 179 / 198 | 0, 0 of 2,000 |
| 2,000 | 101-300 | 8 | +0.3404 | [0.1873, 0.5202] | +0.3402 | [0.1028, 0.6723] | +0.0002 | [-0.2532, 0.1717] | 1.0199 | [0.4749, 1.6884] | 0.9720 | [0.9267, 0.9915] | 313 / 322 | 0, 0 of 2,000 |
| 20,000 | 1-10 | 8 | +12.4425 | [8.7847, 17.2368] | +12.3769 | [8.8159, 16.9837] | +0.0656 | [-0.1992, 0.3754] | 0.9956 | [0.9740, 1.0185] | 0.2414 | [0.1333, 0.3621] | 14 / 58 | 0, 0 of 2,000 |
| 20,000 | 11-30 | 8 | +7.6701 | [2.0718, 16.6406] | +7.6279 | [2.0303, 16.5690] | +0.0423 | [-0.0480, 0.1341] | 0.9947 | [0.9720, 1.0054] | 0.5128 | [0.3553, 0.7392] | 40 / 78 | 0, 0 of 2,000 |
| 20,000 | 31-100 | 8 | +3.1076 | [0.9204, 6.2815] | +3.0777 | [0.8713, 6.2471] | +0.0299 | [-0.0342, 0.0908] | 0.9907 | [0.9443, 1.0101] | 0.8763 | [0.8292, 0.9481] | 170 / 194 | 0, 0 of 2,000 |
| 20,000 | 101-300 | 8 | +2.3125 | [0.8001, 4.2241] | +2.2060 | [0.7028, 4.1032] | +0.1065 | [0.0126, 0.1886] | 0.9554 | [0.8397, 0.9945] | 0.9774 | [0.9361, 0.9933] | 390 / 399 | 0, 0 of 2,000 |

### `k300` (F1/D1/K300/luna-flex), subset `no_truncated_loops`

| n | proposals | loops | validation gain, SU | 95% interval | true gain, SU | 95% interval | optimism, SU | 95% interval | true share | 95% interval | FPR | 95% interval | false / resolved | undefined replicates (share, FPR) |
|---:|---|---:|---:|---|---:|---|---:|---|---:|---|---:|---|---:|---:|
| 200 | 1-10 | 7 | +1.8624 | [1.4254, 2.4575] | +1.7110 | [1.1823, 2.3856] | +0.1514 | [-0.3056, 0.5191] | 0.9205 | [0.7365, 1.1776] | 0.2979 | [0.1702, 0.4400] | 14 / 47 | 0, 0 of 2,000 |
| 200 | 11-30 | 7 | +0.2994 | [0.0682, 0.5511] | +0.2272 | [0.0373, 0.5545] | +0.0722 | [-0.0471, 0.1801] | 0.7597 | [0.3696, 1.1235] | 0.6471 | [0.4198, 0.8462] | 33 / 51 | 0, 0 of 2,000 |
| 200 | 31-100 | 7 | +0.4355 | [0.2187, 0.8412] | +0.3147 | [0.0810, 0.7381] | +0.1208 | [-0.0244, 0.2326] | 0.7263 | [0.3189, 1.0556] | 0.8355 | [0.7110, 0.9328] | 127 / 152 | 0, 0 of 2,000 |
| 200 | 101-300 | 7 | +0.3694 | [0.1785, 0.5257] | +0.0583 | [-0.0666, 0.1818] | +0.3111 | [0.1042, 0.5579] | 0.1508 | [-0.1880, 0.5771] | 0.9671 | [0.9184, 0.9966] | 294 / 304 | 0, 0 of 2,000 |
| 2,000 | 1-10 | 7 | +4.0337 | [2.8978, 6.0450] | +4.0708 | [2.6342, 6.2997] | -0.0371 | [-0.4124, 0.3837] | 1.0103 | [0.8788, 1.1011] | 0.1628 | [0.0588, 0.2979] | 7 / 43 | 0, 0 of 2,000 |
| 2,000 | 11-30 | 7 | +2.0457 | [0.7561, 4.5506] | +1.9144 | [0.6919, 4.4440] | +0.1314 | [-0.0149, 0.3768] | 0.9364 | [0.7564, 1.0061] | 0.5625 | [0.3889, 0.7628] | 36 / 64 | 0, 0 of 2,000 |
| 2,000 | 31-100 | 7 | +1.1489 | [0.5563, 1.8591] | +0.9360 | [0.3806, 1.7230] | +0.2129 | [0.0333, 0.4630] | 0.8127 | [0.5744, 0.9733] | 0.8967 | [0.7874, 0.9609] | 165 / 184 | 0, 0 of 2,000 |
| 2,000 | 101-300 | 7 | +0.3790 | [0.2323, 0.5695] | +0.3860 | [0.1346, 0.8667] | -0.0070 | [-0.3424, 0.1690] | 1.0392 | [0.5259, 1.7565] | 0.9719 | [0.9307, 0.9920] | 311 / 320 | 0, 0 of 2,000 |
| 20,000 | 1-10 | 8 | +12.4425 | [8.7897, 17.2372] | +12.3769 | [8.7736, 16.9725] | +0.0656 | [-0.1786, 0.3909] | 0.9956 | [0.9733, 1.0172] | 0.2414 | [0.1311, 0.3621] | 14 / 58 | 0, 0 of 2,000 |
| 20,000 | 11-30 | 8 | +7.6701 | [2.1239, 15.9179] | +7.6279 | [2.0716, 15.9418] | +0.0423 | [-0.0456, 0.1341] | 0.9947 | [0.9698, 1.0055] | 0.5128 | [0.3478, 0.7273] | 40 / 78 | 0, 0 of 2,000 |
| 20,000 | 31-100 | 8 | +3.1076 | [0.8752, 6.2392] | +3.0777 | [0.8444, 6.2305] | +0.0299 | [-0.0375, 0.0919] | 0.9907 | [0.9433, 1.0109] | 0.8763 | [0.8274, 0.9500] | 170 / 194 | 0, 0 of 2,000 |
| 20,000 | 101-300 | 8 | +2.3125 | [0.8530, 4.2778] | +2.2060 | [0.7199, 4.1791] | +0.1065 | [0.0090, 0.1863] | 0.9554 | [0.8397, 0.9966] | 0.9774 | [0.9315, 0.9933] | 390 / 399 | 0, 0 of 2,000 |

### `k300` (F1/D1/K300/luna-flex), subset `no_truncated_reads`

| n | proposals | loops | validation gain, SU | 95% interval | true gain, SU | 95% interval | optimism, SU | 95% interval | true share | 95% interval | FPR | 95% interval | false / resolved | undefined replicates (share, FPR) |
|---:|---|---:|---:|---|---:|---|---:|---|---:|---|---:|---|---:|---:|
| 200 | 1-10 | 8 | +1.8784 | [1.4256, 2.3812] | +1.6882 | [1.1558, 2.2575] | +0.1902 | [-0.2297, 0.5319] | 0.9007 | [0.7265, 1.1245] | 0.3019 | [0.1833, 0.4186] | 16 / 53 | 0, 0 of 2,000 |
| 200 | 11-30 | 8 | +0.6359 | [0.1321, 1.5918] | +0.5069 | [0.0599, 1.2953] | +0.1290 | [-0.0148, 0.2965] | 0.7974 | [0.4042, 1.0281] | 0.6441 | [0.4482, 0.8077] | 38 / 59 | 0, 0 of 2,000 |
| 200 | 31-100 | 8 | +0.4048 | [0.1997, 0.7217] | +0.2813 | [0.0674, 0.5940] | +0.1235 | [-0.0217, 0.2188] | 0.6992 | [0.2978, 1.0534] | 0.8395 | [0.7389, 0.9359] | 136 / 162 | 0, 0 of 2,000 |
| 200 | 101-300 | 7 | +0.3694 | [0.1794, 0.5189] | +0.0583 | [-0.0639, 0.1910] | +0.3111 | [0.1106, 0.5579] | 0.1508 | [-0.1794, 0.5764] | 0.9671 | [0.9179, 0.9967] | 294 / 304 | 0, 0 of 2,000 |
| 2,000 | 1-10 | 8 | +4.0982 | [2.9243, 5.9064] | +4.1279 | [2.6514, 6.0878] | -0.0296 | [-0.3467, 0.3643] | 1.0082 | [0.8904, 1.0834] | 0.1702 | [0.0811, 0.3000] | 8 / 47 | 0, 0 of 2,000 |
| 2,000 | 11-30 | 8 | +2.3645 | [0.9378, 4.5506] | +2.3069 | [0.8152, 4.5448] | +0.0576 | [-0.1757, 0.3258] | 0.9761 | [0.7649, 1.0651] | 0.5735 | [0.4000, 0.7612] | 39 / 68 | 0, 0 of 2,000 |
| 2,000 | 31-100 | 8 | +1.0382 | [0.4744, 1.6465] | +0.8101 | [0.2798, 1.4811] | +0.2281 | [0.0232, 0.4370] | 0.7787 | [0.4761, 0.9799] | 0.9040 | [0.8000, 0.9634] | 179 / 198 | 0, 0 of 2,000 |
| 2,000 | 101-300 | 7 | +0.3790 | [0.2347, 0.5809] | +0.3860 | [0.1366, 0.8667] | -0.0070 | [-0.3424, 0.1663] | 1.0392 | [0.5263, 1.8226] | 0.9719 | [0.9330, 0.9920] | 311 / 320 | 0, 0 of 2,000 |
| 20,000 | 1-10 | 8 | +12.4425 | [8.7897, 17.2183] | +12.3769 | [8.7827, 16.9395] | +0.0656 | [-0.1999, 0.3822] | 0.9956 | [0.9740, 1.0194] | 0.2414 | [0.1311, 0.3621] | 14 / 58 | 0, 0 of 2,000 |
| 20,000 | 11-30 | 8 | +7.6701 | [2.0718, 15.9179] | +7.6279 | [2.0303, 15.9418] | +0.0423 | [-0.0484, 0.1346] | 0.9947 | [0.9699, 1.0063] | 0.5128 | [0.3563, 0.7275] | 40 / 78 | 0, 0 of 2,000 |
| 20,000 | 31-100 | 8 | +3.1076 | [0.8940, 6.2392] | +3.0777 | [0.8444, 6.2305] | +0.0299 | [-0.0311, 0.0951] | 0.9907 | [0.9380, 1.0106] | 0.8763 | [0.8274, 0.9492] | 170 / 194 | 0, 0 of 2,000 |
| 20,000 | 101-300 | 8 | +2.3125 | [0.8001, 4.2547] | +2.2060 | [0.6885, 4.1760] | +0.1065 | [0.0162, 0.1874] | 0.9554 | [0.8371, 0.9935] | 0.9774 | [0.9365, 0.9930] | 390 / 399 | 0, 0 of 2,000 |

Phase means against the cumulative mean: where the phases do not keep the same loops:

- `k300`, subset `no_truncated_reads`, n = 200: the phases up to K = 300 have 8, 8, 8, 7 loops, so their phase means do not add up to the K = 300 mean.
- `k300`, subset `no_truncated_reads`, n = 2,000: the phases up to K = 300 have 8, 8, 8, 7 loops, so their phase means do not add up to the K = 300 mean.

## Part 3: one row per task (read at K = 100)

Tasks in Table S2.1's order; "flagged" marks the tasks whose pilot rate was below 10%. The rates are at the row's n, while S2.6 and S7.5 pool over n. Points only; "—": undefined (a summed validation gain, or a resolved accepted count, of 0 or less).

### n = 200

| Task | Measured climb type | Pilot-flagged | loops | true share | mean validation gain, SU | optimism, SU | P(ΔT > δ) | FPR | mean true gain, SU | accepted | false / resolved |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pool-000 | two-step |  | 10 | 0.8345 | +4.1521 | +0.6896 | 0.1230 | 0.7469 | +3.4624 | 399 | 298 / 399 |
| pool-002 | two-step |  | 10 | 0.8513 | +4.6156 | +0.6858 | 0.1380 | 0.7147 | +3.9298 | 389 | 278 / 389 |
| pool-004 | two-step | flagged | 10 | 0.9658 | +3.9661 | +0.1391 | 0.1510 | 0.6332 | +3.8270 | 289 | 183 / 289 |
| pool-006 | two-step | flagged | 10 | 0.9075 | +3.4720 | +0.3254 | 0.0900 | 0.7590 | +3.1467 | 278 | 211 / 278 |
| pool-008 | two-step |  | 10 | 0.9432 | +4.8726 | +0.2730 | 0.1210 | 0.7214 | +4.5997 | 323 | 233 / 323 |
| pool-010 | two-step |  | 10 | 0.8932 | +2.9520 | +0.3204 | 0.1380 | 0.6949 | +2.6316 | 354 | 246 / 354 |
| pool-009 | two-step | flagged | 10 | 0.9461 | +2.1197 | +0.1135 | 0.1740 | 0.6538 | +2.0062 | 364 | 238 / 364 |
| pool-003 | one-step | flagged | 10 | 0.8472 | +2.8805 | +0.4473 | 0.1230 | 0.7327 | +2.4332 | 303 | 222 / 303 |
| pool-007 | one-step |  | 10 | 0.6995 | +1.5986 | +0.4772 | 0.1830 | 0.6333 | +1.1214 | 240 | 152 / 240 |
| pool-013 | one-step | flagged | 10 | 0.8115 | +1.6463 | +0.2977 | 0.1481 | 0.7735 | +1.3487 | 340 | 263 / 340 |
| pool-029 | one-step |  | 10 | 0.7841 | +2.6534 | +0.5681 | 0.1650 | 0.6396 | +2.0853 | 308 | 197 / 308 |
| pool-035 | one-step |  | 10 | 0.9271 | +2.8807 | +0.2064 | 0.1850 | 0.6971 | +2.6744 | 449 | 313 / 449 |

Smallest mean validation gain: +1.5986 (pool-007) SU. Smallest and largest share: 0.6995 (pool-007); 0.9658 (pool-004). Shares undefined: none. FPRs undefined: none.

### n = 2,000

| Task | Measured climb type | Pilot-flagged | loops | true share | mean validation gain, SU | optimism, SU | P(ΔT > δ) | FPR | mean true gain, SU | accepted | false / resolved |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pool-000 | two-step |  | 10 | 0.9785 | +12.6005 | +0.2632 | 0.1320 | 0.6687 | +12.3373 | 332 | 222 / 332 |
| pool-002 | two-step |  | 10 | 0.9556 | +13.1246 | +0.5497 | 0.1190 | 0.6326 | +12.5749 | 264 | 167 / 264 |
| pool-004 | two-step | flagged | 10 | 0.9959 | +11.9771 | +0.0517 | 0.1381 | 0.6625 | +11.9254 | 317 | 210 / 317 |
| pool-006 | two-step | flagged | 10 | 0.9913 | +10.1725 | +0.0826 | 0.0950 | 0.7133 | +10.0899 | 300 | 214 / 300 |
| pool-008 | two-step |  | 10 | 0.9630 | +15.2997 | +0.5637 | 0.1190 | 0.7252 | +14.7360 | 353 | 256 / 353 |
| pool-010 | two-step |  | 10 | 0.9536 | +9.4745 | +0.4426 | 0.0940 | 0.6718 | +9.0319 | 262 | 176 / 262 |
| pool-009 | two-step | flagged | 10 | 1.0312 | +6.0924 | -0.2060 | 0.2030 | 0.6458 | +6.2984 | 336 | 217 / 336 |
| pool-003 | one-step | flagged | 10 | 0.9960 | +8.5533 | +0.0266 | 0.0900 | 0.6806 | +8.5267 | 263 | 179 / 263 |
| pool-007 | one-step |  | 10 | 0.8876 | +4.2834 | +0.4792 | 0.1250 | 0.6914 | +3.8042 | 324 | 224 / 324 |
| pool-013 | one-step | flagged | 10 | 1.0053 | +4.8117 | -0.0292 | 0.1090 | 0.7276 | +4.8408 | 323 | 235 / 323 |
| pool-029 | one-step |  | 10 | 0.9780 | +6.6324 | +0.1412 | 0.1220 | 0.7229 | +6.4913 | 332 | 240 / 332 |
| pool-035 | one-step |  | 10 | 1.0341 | +9.1058 | -0.3286 | 0.1040 | 0.7667 | +9.4344 | 403 | 309 / 403 |

Smallest mean validation gain: +4.2834 (pool-007) SU. Smallest and largest share: 0.8876 (pool-007); 1.0341 (pool-035). Shares undefined: none. FPRs undefined: none.

### n = 20,000

| Task | Measured climb type | Pilot-flagged | loops | true share | mean validation gain, SU | optimism, SU | P(ΔT > δ) | FPR | mean true gain, SU | accepted | false / resolved |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pool-000 | two-step |  | 10 | 1.0023 | +33.3156 | -0.0791 | 0.1110 | 0.7556 | +33.3947 | 401 | 303 / 401 |
| pool-002 | two-step |  | 10 | 0.9835 | +42.2356 | +0.6777 | 0.0890 | 0.7123 | +41.5578 | 292 | 208 / 292 |
| pool-004 | two-step | flagged | 10 | 0.9900 | +39.8265 | +0.3929 | 0.1140 | 0.7177 | +39.4336 | 379 | 272 / 379 |
| pool-006 | two-step | flagged | 10 | 1.0135 | +30.8413 | -0.4197 | 0.1160 | 0.7298 | +31.2611 | 359 | 262 / 359 |
| pool-008 | two-step |  | 10 | 1.0009 | +50.1806 | -0.0480 | 0.1150 | 0.7057 | +50.2287 | 316 | 223 / 316 |
| pool-010 | two-step |  | 10 | 0.9896 | +27.7987 | +0.2923 | 0.0790 | 0.7621 | +27.5064 | 290 | 221 / 290 |
| pool-009 | two-step | flagged | 10 | 1.0015 | +21.5117 | -0.0367 | 0.1260 | 0.6429 | +21.5483 | 322 | 207 / 322 |
| pool-003 | one-step | flagged | 10 | 0.9972 | +25.4483 | +0.0752 | 0.0880 | 0.7790 | +25.3731 | 362 | 282 / 362 |
| pool-007 | one-step |  | 10 | 0.9942 | +12.3792 | +0.0753 | 0.0990 | 0.6951 | +12.3039 | 305 | 212 / 305 |
| pool-013 | one-step | flagged | 10 | 0.9873 | +15.3013 | +0.1864 | 0.0900 | 0.7288 | +15.1150 | 306 | 223 / 306 |
| pool-029 | one-step |  | 10 | 0.9864 | +20.6431 | +0.2816 | 0.1330 | 0.7094 | +20.3615 | 413 | 293 / 413 |
| pool-035 | one-step |  | 10 | 1.0118 | +27.7531 | -0.3332 | 0.1390 | 0.7397 | +28.0864 | 438 | 324 / 438 |

Smallest mean validation gain: +12.3792 (pool-007) SU. Smallest and largest share: 0.9835 (pool-002); 1.0135 (pool-006). Shares undefined: none. FPRs undefined: none.

## Checks (each passed; a failed check refuses the run)

- Shapes: `grid` 360 lines (120 per n, 10 per task and n, 12 tasks, no truncation); `k300` 24 lines (8 per n, 2 per task and n, 4 tasks); no loop in both files.
- Every loop and read (384 loops, 1176 reads): E1_SU = vgain_SU − E2_SU and each SU field = its nats field / (σ0_ll / √n) within 1e-09 SU; no count and no validation gain falls.
- The k300 file's truncated loops and reads per n and K equal the boot file's `all` rows: n = 200, K = 10: 1 and 0; n = 200, K = 30: 1 and 0; n = 200, K = 100: 1 and 0; n = 200, K = 300: 1 and 1; n = 2,000, K = 10: 1 and 0; n = 2,000, K = 30: 1 and 0; n = 2,000, K = 100: 1 and 0; n = 2,000, K = 300: 1 and 1; n = 20,000, K = 10: 0 and 0; n = 20,000, K = 30: 0 and 0; n = 20,000, K = 100: 0 and 0; n = 20,000, K = 300: 0 and 0.
- The cumulative reads (45 set, n, subset and read cells): each loop's increments sum to its read; their mean equals the boot file's point within 1e-09 SU; their true share equals the committed E6 and their FPR the boot file's within 1e-12.
- Printed numbers (the main loops at K = 100): n = 200: 2,834 of 4,036 (R23, C17), share 0.8796, optimism 0.3786, true gain +2.77; n = 2,000: 2,649 of 3,809 (R23, C17), share 0.9813, optimism 0.1697, true gain +9.17; n = 20,000: 3,030 of 4,183 (R23, C17), share 0.9969, optimism 0.0887, true gain +28.85.
- Tasks: each rate at n = 200 equals the grid summary's by_n; the counts over the three n equal the grid and f1-controls summaries' (C39's range prints 0.100 to 0.168); the tasks' sums give back the pooled share and FPR counts, and their mean optimism the boot file's point.
- Labels: climb types {'two_step': 7, 'one_step': 5}; flagged pool-003, pool-004, pool-006, pool-009, pool-013 (5); pilot rates from 0.050 (pool-004) to 0.280 (pool-035).

## What this does not show

- It is exploratory and descriptive: Parts 2 and 3 were not pre-registered, were chosen after the results were read, to answer the reviews of 2026-12-09, and no claim was registered for them. No test is made.
- A phase's values say where along these loops the validation gain and the true gain accrued, and how much of it was real. They do not say which later edits a loop could have told apart without the truth, nor how a loop with another budget would behave.
- A share is a ratio of sums. When a phase's or a task's summed validation gain is small, the share is unstable (PREREG.md:703), so no share is read alone: summary.md gives each task's mean validation gain beside its share.
- The per-task rows are points on 10 loops each, with no interval. The five pilot-flagged tasks are marked; they are not compared with the other seven.
- It covers greedy acceptance under full-score feedback (F1) by one proposer (gpt-6-luna, D1) on this design's SCM tasks: 120 loops per n with K = 100, and a subset of 8 loops per n on 4 tasks with K = 300. It says nothing about other arms, proposers or real data.
- Its intervals reflect resampling of this design's instances and loops at B = 2,000, not uncertainty about other instance families; on the K = 300 subset they rest on 4 instances.
- Where a subset's phases do not keep the same loops (summary.json's phases_share_loops false), the phase means do not add up to the cumulative mean at that read.

## Claude's readings

1. Table S2.1's order (Claude's reading): the paper's Table S2.1 lists the two-step tasks by design intent in id order, then pool-009 (admitted in a one-step slot, measured two-step), then the one-step tasks in id order. TASK_ORDER holds that order; the run refuses unless it lists exactly the admission record's admitted tasks and the grid's tasks.
2. Counts (Claude's reading): "no count falls" is checked on n_accepted, n_accepted_false, n_accepted_unresolved and the resolved count n_accepted − n_accepted_unresolved (the phase FPR's denominator). Each read's counts must also be non-negative integers that nest as unresolved ≤ accepted and false ≤ accepted − unresolved, as R23's read_counts requires.
3. The validation gain (Claude's reading): "never falls" is checked exactly, with no tolerance, on both vgain (nats) and vgain_SU, since an unchanged incumbent gives the same V_K. Every read must have an incumbent and finite vgain, E2, E1 and their SU fields.
4. The cumulative reads (Claude's reading): "their mean" is the mean over the subset's loops at K of each loop's increments summed over the phases up to K. The boot file's row must also count the same loops. The grid is checked in the subset all only, the only subset this module reads it in.
5. C39 (Claude's reading): the f1-controls summary, one of the check files, is C39's source. Its luna-flex F1 per-task improving and labelled counts and p_improve must equal those computed here over the three n, as the grid summary's must; the lowest and highest of those rates must print C39's 0.100 and 0.168 at 3 dp.
6. The pilot's extremes (Claude's reading): "the lowest pilot rate is pool-004's" is read as pool-004 alone at the lowest rate, the rates compared exactly as fractions; likewise pool-035 alone at the highest.
7. The n = 200 checks (Claude's reading): the per-task rate against by_n["200"] and the sums over the 12 tasks are checked at n = 200, as the entry states them. The rows at n = 2,000 and 20,000 are computed by the same code.
8. Undefined values (Claude's reading): a value with no point is null in summary.json with no interval or SE, and summary.md prints "—". The task extremes are computed at every n (the paper uses n = 200).
9. The inputs' sha256 (Claude's reading): meta.json records whether each input's sha256 matches the one the decisions entry gives; the refusal is the entry's own, that each input is tracked and unchanged against HEAD.

## Provenance

- git commit `07ebb38b895b2beeb7d4b8b217bec71de20d16e7`, dirty (tracked) False, untracked code False; PREREG.md sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`.
- Input `loops`: `results/loops/m2-f1-grid/loops.jsonl` sha256 `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a` (committed unchanged: True; matches the entry's: True).
- Input `k300_loops`: `results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl` sha256 `2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4` (committed unchanged: True; matches the entry's: True).
- Input `admission`: `results/admission/admission-20261002/meta.json` sha256 `e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b` (committed unchanged: True; matches the entry's: True).
- Input `pilot_summary`: `results/loops/pilot-luna-20261010/summary.json` sha256 `45dcb7dcdeb3c2e84af215832c49f5b596cc6191ae014bbdf934477028069d5f` (committed unchanged: True; matches the entry's: True).
- Input `boot_summary`: `results/m4-estimands/m4-estimands-boot-20261129/main/summary.json` sha256 `534a5cb289a4d9603742af0d17b35f4e02a3f6da3b6c051fd365219d835fdc8a` (committed unchanged: True; matches the entry's: True).
- Input `grid_summary`: `results/loops/m2-f1-grid/summary.json` sha256 `6310a3bdfe82a4393e7f8f5d4a53eb230638cb4d23569972811e85ffbb31ee77` (committed unchanged: True; matches the entry's: True).
- Input `k300_summary`: `results/m4-estimands/m4-estimands-20261129/k300/summary.json` sha256 `cb7594af5f3cb143f0b1a5690f6cf8685c0f3f72d0e4c515f2ed1eabb0346a16` (committed unchanged: True; matches the entry's: True).
- Input `fpr_summary`: `results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json` sha256 `25a8871b51880f34ebcfdb6d70b72dea3a4064c6c011d9a0e4844b941e04a35e` (committed unchanged: True; matches the entry's: True).
- Input `f1_controls_summary`: `results/m4-estimands/m4-estimands-20261129/f1-controls/summary.json` sha256 `26083d9512c9ea5d13ef7b3002eda1de930cc6dca7323e4e2913836251ceaeaf` (committed unchanged: True; matches the entry's: True).
- `analysis/m4_loop_phases.py` sha256 `da0b19685e5622fcf7599cd33cc116ac7d2a0ba3b9ea44eea020de4fd796cec7`.
- `analysis/inference.py` sha256 `a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40`.
- `analysis/loop_summary.py` sha256 `7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac`.
- `analysis/m3_instances.py` sha256 `90f0457333d46d05aa477f43c80e15839579fa31c34f036f7731485b68a46cca`.
- Command (effective: rebuilt from the parsed arguments, defaults filled in): `uv run python -m analysis.m4_loop_phases --run-id m4-loop-phases-20261210 --loops results/loops/m2-f1-grid/loops.jsonl --k300-loops results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl --admission results/admission/admission-20261002/meta.json --pilot-summary results/loops/pilot-luna-20261010/summary.json --boot-summary results/m4-estimands/m4-estimands-boot-20261129/main/summary.json --grid-summary results/loops/m2-f1-grid/summary.json --k300-summary results/m4-estimands/m4-estimands-20261129/k300/summary.json --fpr-summary results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json --f1-controls-summary results/m4-estimands/m4-estimands-20261129/f1-controls/summary.json --out results/m4-loop-phases/m4-loop-phases-20261210`.
