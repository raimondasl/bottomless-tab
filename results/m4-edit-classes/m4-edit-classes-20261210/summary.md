# analysis C1: the classes of accepted edits, and the FPR at other values of δ

**Role: exploratory, descriptive (not pre-registered; no test; not in Holm or BH).** Claude's plan for the two arXiv reviews proposed it (part C), and the researcher approved it on 2026-12-09. The statistic was recorded before it was first computed (results/decisions.md, 2026-12-10 (early, later): analysis C1, the edit classes and δ's sensitivity (spec C105), recorded before first use).

Run `m4-edit-classes-20261210`, from `results/loops/m2-f1-grid/loops.jsonl` (sha256 `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a`) and the raw records of 360 loops (digest `20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8`). The loops, reads and edits are R23's; Z = 1.96; B = 2,000.

## The statistic (verbatim)

> Analysis C1 of the plan for the two arXiv reviews; exploratory: not pre-registered. At each n ∈ {200, 2,000, 20,000}, the loops, reads and accepted edits are those of R23 (`analysis/m4_fpr_slow.py`): the luna F1 grid's loops in `results/loops/m2-f1-grid/loops.jsonl`, up to the read at K = 100. Each accepted edit falls in one of four classes. The class uses the edit's logged full-set ΔT over its parent (`dT_ll`, in nats), its logged δ (`delta`) and its logged paired standard error (`se_dT_ll`). The classes are: truly improving, ΔT > δ; small but clear gain, 1.96 · SE < ΔT ≤ δ; no detectable change, |ΔT| ≤ 1.96 · SE; and clearly worse, ΔT < −1.96 · SE. Each class's share of the accepted edits is a ratio of counts, pooled over the loops. Beside it are the class's count, its summed true gain in SU (each edit's ΔT over its loop's σ0_ll / √n) and its mean true gain per edit. Second, for c ∈ {0, 0.1%, 0.5%, 1%, 2%} of the admission headroom, δ_c = max((c / 1%) × `delta_headroom`, `delta_se`). FPR_c is the share of the same accepted edits with ΔT ≤ δ_c, pooled over the loops as Table 2's FPR is. At c = 1%, δ_c is Table 2's δ. Each share's 95% interval is the percentile interval of the two-stage cluster bootstrap (instances, then loops within each drawn instance) at B = 2,000, seed 20261016. The seed strings are `20261016/edit-classes/n<n>` for the classes and R23's own `20261016/fpr-slow/n<n>` for every threshold, so the threshold rows share Table 2's replicates and the 1% row is Table 2's FPR, interval included. The readings are described, never tested.

- *Classes:* (a) truly improving (improving): ΔT > δ, the logged label; (b) small but clear gain (small): Z × SE < ΔT ≤ δ; (c) no detectable change (zero): −(Z × SE) ≤ ΔT ≤ Z × SE; (d) clearly worse (worse): ΔT < −(Z × SE). Z is the float 1.96, SE the logged se_dT_ll and each bound the float64 product Z × SE; (b), (c) and (d) together are the false promotions. share = Σ_loops #class ÷ Σ_loops #accepted; Σ true gain in SU = fsum over loops of (fsum of the class's dT_ll in the loop) / (σ0_ll / √n); mean per edit = Σ SU / count.
- *Thresholds:* δ_c = max(m_c × delta_headroom, delta_se) from the logged fields, m_c the float literal 0.0, 0.1, 0.5, 1.0 or 2.0 for c = 0, 0.1%, 0.5%, 1% or 2% of the admission headroom; FPR_c = Σ_loops #(ΔT ≤ δ_c) ÷ Σ_loops #accepted, pooled as Table 2 pools it; the SE term binds when delta_se > m_c × delta_headroom (the headroom term on a tie).
- *Interval:* two-stage cluster bootstrap per n (inference.stream_weights: instances with replacement, then loops with replacement within each drawn instance), B replicates; one weight matrix per n from the seed string 20261016/edit-classes/n<n>, shared by the four class shares, and R23's own matrix from 20261016/fpr-slow/n<n>, shared by the five thresholds; each ratio on the replicates by inference._ratio; a replicate whose Σ accepted is ≤ 0 is undefined, dropped and counted; the equal-tailed 95% percentile interval of the defined replicates (inference.Boot.interval).
- *SE:* the SD (ddof = 1) of the defined replicates; none with fewer than 2 defined replicates.

## Reading 1: four classes of accepted edits

| n | class | count | share | 95% interval | SE | undefined | Σ true gain, SU | Σ true gain, nats | mean true gain per edit, SU |
|---:|---|---:|---:|---|---:|---:|---:|---:|---:|
| 200 | (a) truly improving | 1202 | 0.2978 | [0.2656, 0.3336] | 0.0167 | 0 of 2,000 | 332.4838 | 13.014079 | 0.2766 |
| 200 | (b) small but clear gain | 1772 | 0.4390 | [0.3916, 0.4859] | 0.0248 | 0 of 2,000 | 13.0359 | 0.507611 | 0.0074 |
| 200 | (c) no detectable change | 56 | 0.0139 | [0.0084, 0.0204] | 0.0031 | 0 of 2,000 | 0.0007 | 0.000028 | 0.0000 |
| 200 | (d) clearly worse | 1006 | 0.2493 | [0.2113, 0.2862] | 0.0196 | 0 of 2,000 | -12.8567 | -0.505387 | -0.0128 |
| 2,000 | (a) truly improving | 1160 | 0.3045 | [0.2729, 0.3376] | 0.0169 | 0 of 2,000 | 1068.5526 | 13.228427 | 0.9212 |
| 2,000 | (b) small but clear gain | 2042 | 0.5361 | [0.4941, 0.5806] | 0.0221 | 0 of 2,000 | 38.6604 | 0.478197 | 0.0189 |
| 2,000 | (c) no detectable change | 53 | 0.0139 | [0.0091, 0.0192] | 0.0026 | 0 of 2,000 | 0.0033 | 0.000040 | 0.0001 |
| 2,000 | (d) clearly worse | 554 | 0.1454 | [0.1198, 0.1741] | 0.0140 | 0 of 2,000 | -6.3046 | -0.077897 | -0.0114 |
| 20,000 | (a) truly improving | 1153 | 0.2756 | [0.2503, 0.3037] | 0.0137 | 0 of 2,000 | 3320.6271 | 13.006352 | 2.8800 |
| 20,000 | (b) small but clear gain | 2683 | 0.6414 | [0.6087, 0.6709] | 0.0156 | 0 of 2,000 | 144.9297 | 0.566482 | 0.0540 |
| 20,000 | (c) no detectable change | 83 | 0.0198 | [0.0131, 0.0271] | 0.0036 | 0 of 2,000 | 0.0241 | 0.000094 | 0.0003 |
| 20,000 | (d) clearly worse | 264 | 0.0631 | [0.0504, 0.0771] | 0.0068 | 0 of 2,000 | -3.8769 | -0.015379 | -0.0147 |

Accepted edits, false promotions ((b) + (c) + (d)), loops and instances: n = 200: 4036, 2834, 120, 12; n = 2,000: 3809, 2649, 120, 12; n = 20,000: 4183, 3030, 120, 12.
Loops left out: none.

## Reading 2: the FPR with δ's headroom term at other shares of the headroom

| n | c (of the headroom) | multiplier | at or below δ_c | FPR | 95% interval | SE | undefined | SE term binds | share where it binds | seed string |
|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---|
| 200 | 0% | 0.0 | 1104 | 0.2735 | [0.2330, 0.3146] | 0.0210 | 0 of 2,000 | 4036 | 1.0000 | `20261016/fpr-slow/n200` |
| 200 | 0.1% | 0.1 | 1800 | 0.4460 | [0.3907, 0.5036] | 0.0288 | 0 of 2,000 | 712 | 0.1764 | `20261016/fpr-slow/n200` |
| 200 | 0.5% | 0.5 | 2474 | 0.6130 | [0.5728, 0.6517] | 0.0205 | 0 of 2,000 | 132 | 0.0327 | `20261016/fpr-slow/n200` |
| 200 | 1% | 1.0 | 2834 | 0.7022 | [0.6684, 0.7326] | 0.0163 | 0 of 2,000 | 23 | 0.0057 | `20261016/fpr-slow/n200` |
| 200 | 2% | 2.0 | 3157 | 0.7822 | [0.7532, 0.8075] | 0.0138 | 0 of 2,000 | 0 | 0.0000 | `20261016/fpr-slow/n200` |
| 2,000 | 0% | 0.0 | 669 | 0.1756 | [0.1496, 0.2072] | 0.0147 | 0 of 2,000 | 3809 | 1.0000 | `20261016/fpr-slow/n2000` |
| 2,000 | 0.1% | 0.1 | 1595 | 0.4187 | [0.3798, 0.4589] | 0.0204 | 0 of 2,000 | 686 | 0.1801 | `20261016/fpr-slow/n2000` |
| 2,000 | 0.5% | 0.5 | 2345 | 0.6156 | [0.5803, 0.6491] | 0.0181 | 0 of 2,000 | 137 | 0.0360 | `20261016/fpr-slow/n2000` |
| 2,000 | 1% | 1.0 | 2649 | 0.6955 | [0.6638, 0.7253] | 0.0161 | 0 of 2,000 | 25 | 0.0066 | `20261016/fpr-slow/n2000` |
| 2,000 | 2% | 2.0 | 2939 | 0.7716 | [0.7436, 0.7964] | 0.0134 | 0 of 2,000 | 1 | 0.0003 | `20261016/fpr-slow/n2000` |
| 20,000 | 0% | 0.0 | 436 | 0.1042 | [0.0904, 0.1201] | 0.0075 | 0 of 2,000 | 4183 | 1.0000 | `20261016/fpr-slow/n20000` |
| 20,000 | 0.1% | 0.1 | 1786 | 0.4270 | [0.3879, 0.4681] | 0.0207 | 0 of 2,000 | 719 | 0.1719 | `20261016/fpr-slow/n20000` |
| 20,000 | 0.5% | 0.5 | 2666 | 0.6373 | [0.6062, 0.6679] | 0.0163 | 0 of 2,000 | 131 | 0.0313 | `20261016/fpr-slow/n20000` |
| 20,000 | 1% | 1.0 | 3030 | 0.7244 | [0.6970, 0.7483] | 0.0134 | 0 of 2,000 | 22 | 0.0053 | `20261016/fpr-slow/n20000` |
| 20,000 | 2% | 2.0 | 3329 | 0.7958 | [0.7753, 0.8142] | 0.0099 | 0 of 2,000 | 0 | 0.0000 | `20261016/fpr-slow/n20000` |

The c = 1% row is δ as registered: it is Table 2's FPR, interval included (R23's replicates). No difference between two rows is given an interval.

## Cross-checks (each a refusal)

- *The same records:* the raw-record digest over 360 loops is `20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8`; the module's constant and the gain split's committed meta.json hold the same. Agree: yes.
- *Against R23* (`results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json`), n = 200: loops 120 here, 120 there; accepted 4036 here, 4036 resolved and 0 unresolved there; false 2834 here (c = 1%: 2834), 2834 there; FPR 0.7022 [0.6684, 0.7326] SE 0.0163 here, 0.7022 [0.6684, 0.7326] SE 0.0163 there (within 1e-12). Agree: yes.
- *Against R23* (`results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json`), n = 2,000: loops 120 here, 120 there; accepted 3809 here, 3809 resolved and 0 unresolved there; false 2649 here (c = 1%: 2649), 2649 there; FPR 0.6955 [0.6638, 0.7253] SE 0.0161 here, 0.6955 [0.6638, 0.7253] SE 0.0161 there (within 1e-12). Agree: yes.
- *Against R23* (`results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json`), n = 20,000: loops 120 here, 120 there; accepted 4183 here, 4183 resolved and 0 unresolved there; false 3030 here (c = 1%: 3030), 3030 there; FPR 0.7244 [0.6970, 0.7483] SE 0.0134 here, 0.7244 [0.6970, 0.7483] SE 0.0134 there (within 1e-12). Agree: yes.
- *Against the gain split* (`results/m4-gain-split/m4-gain-split-20261204/summary.json`), n = 200: accepted 4036, truly improving 1202, false 2834 here; 4036, 1202, 2834 there; Σ true gain in SU (a) 332.4838 and (b) + (c) + (d) 0.1799 here, 332.4838 and 0.1799 there; in nats 13.014079 and 0.002253 here, 13.014079 and 0.002253 there. Agree: yes.
- *Against the gain split* (`results/m4-gain-split/m4-gain-split-20261204/summary.json`), n = 2,000: accepted 3809, truly improving 1160, false 2649 here; 3809, 1160, 2649 there; Σ true gain in SU (a) 1068.5526 and (b) + (c) + (d) 32.3591 here, 1068.5526 and 32.3591 there; in nats 13.228427 and 0.400341 here, 13.228427 and 0.400341 there. Agree: yes.
- *Against the gain split* (`results/m4-gain-split/m4-gain-split-20261204/summary.json`), n = 20,000: accepted 4183, truly improving 1153, false 3030 here; 4183, 1153, 3030 there; Σ true gain in SU (a) 3320.6271 and (b) + (c) + (d) 141.0769 here, 3320.6271 and 141.0769 there; in nats 13.006352 and 0.551197 here, 13.006352 and 0.551197 there. Agree: yes.
- *The numbers the paper prints*, n = 200: accepted 4036, false promotions 2834, truly improving 1202, FPR at c = 1% 0.7022. Agree: yes.
- *The numbers the paper prints*, n = 2,000: accepted 3809, false promotions 2649, truly improving 1160, FPR at c = 1% 0.6955. Agree: yes.
- *The numbers the paper prints*, n = 20,000: accepted 4183, false promotions 3030, truly improving 1153, FPR at c = 1% 0.7244. Agree: yes.

## What this does not show

- It is no test, and it changes no registered estimand. δ, E4 and Table 2 stand as registered.
- The classes rest on a per-edit 95% band with no correction for multiplicity. Over thousands of edits, an edit with no true change falls in (b) or (d) about 5% of the time.
- "No detectable change" is relative to the scorer's Monte Carlo error over 10⁶ inputs.
- The other thresholds are what-ifs on the same accepted edits. They do not say which δ is right, or what the loops would have done under another δ.
- The threshold rows share R23's replicates, but no difference between two rows is given an interval.
- It covers greedy acceptance under full-score feedback by one proposer (gpt-6-luna, D1, K = 100) on this design's SCM tasks. It says nothing about other arms, proposers or real data.
- Its intervals reflect resampling of these instances and loops at B = 2,000, not uncertainty about other instance families.

## Claude's readings

1. Edits (Claude's reading): the edits are R23's and the gain split's, taken by their own functions (m4_fpr_slow.select and read_counts; m4_gain_split.load_loop and loop_split). So the counts equal Table 2's and the gain split's.
2. Units (Claude's reading): gains are summed in SU, each loop's ΔT over its own σ0_ll / √n, as in the gain split. The nats sums are given beside them.
3. δ never entered an acceptance decision (Claude's reading): greedy acceptance reads only V_ll (harness/rules.py:83-92, :144-145; harness/loopscore.py:197-204). So each threshold row relabels the same accepted edits. The rows do not say what the loops would have done under another δ, since δ also decided which proposals were rescored on the full set at once (harness/loop.py:801-802).
4. What the SE is (Claude's reading): se_dT_ll is the scorer's paired Monte Carlo SE over the 10⁶ private inputs (PREREG.md:341, :355). "No detectable change" means the change is too small to resolve on those inputs, not that it is zero.
5. Unit order (Claude's reading): within each n the loops are sorted as R23 sorts them, by (instance, namespace, draw, loop id), before resampling.

## Provenance

- git commit `07ebb38b895b2beeb7d4b8b217bec71de20d16e7`, dirty (tracked) False, untracked code False; PREREG.md sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`.
- `analysis/m4_edit_classes.py` sha256 `cdf0b6f1b2131e07e4c2ff43d0798d0782078a8a733f0b4e82836926ef7fd346`.
- `analysis/m4_fpr_slow.py` sha256 `0888f6fb9366215ba8ea9bac437579c09040efd2b61a8422f0a5983afe50aa24`.
- `analysis/m4_gain_split.py` sha256 `f58b0d5946d4f46b68afa1daaf5f6c8865f0bb4a3b284a496028f64b20b11e83`.
- `analysis/loop_summary.py` sha256 `7a914ec86004d6d6d9c289e3208bc738fbc260d2e4d0d1a41fc646fbc73164ac`.
- `harness/rules.py` sha256 `a28178c1946ac7c0e527e1875776df24e7334b64e62269d14045b9971f424076`.
- `analysis/inference.py` sha256 `a9924eb831ae98e7fc8db1bbeca19810f7663dcef3e80c94e5ef25144cac8d40`.
- Input `results/loops/m2-f1-grid/loops.jsonl` (loops) sha256 `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a`, committed unchanged: True.
- Input `results/delta/delta-floor-20261004/delta_floor.csv` (delta_floor) sha256 `0f05e76c3258628bcb7b203666c9b99ba14921635fca5f79e362b9e8d808c3b4`, committed unchanged: True.
- Input `results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json` (fpr_summary) sha256 `25a8871b51880f34ebcfdb6d70b72dea3a4064c6c011d9a0e4844b941e04a35e`, committed unchanged: True.
- Input `results/m4-gain-split/m4-gain-split-20261204/summary.json` (gain_split_summary) sha256 `2425bb2dd2f63679bf1e283e28339b6c5418c3930bd65d7542657f601594e098`, committed unchanged: True.
- Input `results/m4-gain-split/m4-gain-split-20261204/meta.json` (gain_split_meta) sha256 `6e877a8a86dd9689ed3234ee94009c0892e4ed583a7a056b57c33c26637c17dc`, committed unchanged: True.
- Command (effective: rebuilt from the parsed arguments, defaults filled in): `uv run python -m analysis.m4_edit_classes --run-id m4-edit-classes-20261210 --loops results/loops/m2-f1-grid/loops.jsonl --raw-root results/raw/loops --out results/m4-edit-classes/m4-edit-classes-20261210 --fpr-summary results/m4-fpr-slow/m4-fpr-slow-20261129/summary.json --gain-split-summary results/m4-gain-split/m4-gain-split-20261204/summary.json`.
