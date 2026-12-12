# R31: proposal quality against selection quality (m4-selection-real-20261129)

**Exploratory.** Labelled exploratory: not a pre-registered or approved reading.

- **Role:** exploratory.
- **PREREG:** §6.3 (PREREG.md:754-760); the offline per-edit approximation (:826); PLAN §10 (PLAN.md:421-424); headline figure 2 (PLAN.md:476).
- **Loop runs:** m3-real-greedy, m3-real-online; namespaces real.
- **Read at** K = 100; edit flag `accepted`; dT rows `as_logged`; B = 2000 two-stage replicates (instances, then loops) from seed 20261016.
- **Loops:** 240 started, 240 done, 240 used, 0 left out.
- **Command:** `uv run python -m analysis.m4_selection --run-id m4-selection-real-20261129 --loops-run m3-real-greedy --loops-run m3-real-online --K 100 --B 2000 --edit-flag accepted --dT-rows as_logged --exploratory --raw-root results/raw/loops --committed-root results/loops --out results/m4-selection/m4-selection-real-20261129`

## The statistic

*Claude's proposal: the researcher approves it in the run-id entry before anything is read; otherwise the reading is exploratory (decisions :9448, as for R26's unfixed statistics).*

Per done loop at read K, the proposals P are valid ones with a ≥ 1, label not None and label_status ≠ 'unresolved'; unresolved ones are counted. Each p ∈ P has dT_SU = dT_ll/(σ0/√n), with σ0 = loop.json sigma0_ll. Proposal quality: mean dT_SU and the share with label true. Selection (per-edit, offline, each proposal against its logged parent): r = |accepted ∩ P|/|P|; G_rule = Σ_{accepted} dT_SU; G_oracle = Σ_{label true} dT_SU (accept iff ΔT > δ); G_random = r·Σ_P dT_SU (the expected gain of a random selector at the same rate); FPR_rule = accepted ∧ ¬label over accepted; FPR_random = 1 − P(label). Per arm (inference.arm_of, analysis/inference.py:644) × n, each is a ratio of sums over loops with a two-stage bootstrap: weights from inference.weights (:702), parts ('m4-selection', arm, f'n{n}', stat), as inference._ratio (:771). The index SQ = (ΣG_rule − ΣG_random)/(ΣG_oracle − ΣG_random) is undefined where the denominator ≤ 0 (dropped, counted). Reported with and without truncated loops. Gated arms are allowed and labelled (their accepted flags come from the online gate).

## Claude's readings (for confirmation)

1. Ratios of sums per (namespace, arm, n, subset), summed over the loops of the group: mean_dT_SU = Σ Σ_P dT_SU / Σ |P|; p_improve = Σ #(label true) / Σ |P|; accept_rate = Σ |accepted ∩ P| / Σ |P| (reported beside the statistic: the rate r pooled); G_rule, G_oracle and G_random are means per loop (Σ over loops / number of loops, in SU); SQ = Σ (G_rule − G_random) / Σ (G_oracle − G_random); fpr_rule = Σ #(accepted ∧ ¬label) / Σ #accepted; fpr_random = Σ (|P| − #(label true)) / Σ |P|, which is 1 − p_improve.
2. 'At the same acceptance rate' is per loop (the spec's guess): each loop's G_random is its own r times its own Σ_P dT_SU. A loop with no proposal in P has r undefined and contributes 0 to every sum, and counts as a loop.
3. The attempts made by the read at K are loop_summary.upto(records, K), as loop_summary's n_accepted at that read; the read is loop_summary.read. Left out and counted: loops not done, loops with no read at K, a read the loop's truncated_K_rule excludes (no incumbent), and loops whose loop.json has no sigma0_ll.
4. 'Accepted' is the record's accepted flag (--edit-flag accepted, the primary edit set). Under --edit-flag would_accept a proposal is selected when it is accepted or when the predict headroom rule blocked it (accept_blocked set) and would_accept is true: on every loop that is not gated this is exactly the record's would_accept flag, and it differs from accepted only where accept_blocked is set. On a gated loop would_accept stays greedy's (harness/gated.py), so a proposal the gate stopped stays unselected; a headroom-blocked proposal there had no gate verdict and is counted as selected and as 'gated_unjudged'.
5. Truncated loops are those whose loop.json says truncated, as loop_summary's no_truncated_loops subset.
6. A label is read as logged (1[ΔT > δ] with the proposal's own δ, on its label rows); a label that is not a bool is refused. A valid labelled proposal without a dT is left out of P and counted (no_dT).
7. --dT-rows common (the sensitivity): dT is loop_summary.dT_common(record, loop_summary.common_rows(spec, index 0)); a proposal without one is left out of P and counted (no_dT); labels and acceptance stay as logged.
8. The bootstrap's unit is the loop within its instance (inference.units by 'loop', PREREG §8's unit for a statistic of one arm at one n); each statistic draws its own stream with the spec's parts, shared by both subsets and by the sensitivity runs; the parts carry no namespace. Intervals are percentile intervals over the defined replicates; a replicate whose denominator is ≤ 0 is undefined, dropped and counted.
9. Groups are (namespace, inference.arm_of, n); loops of one arm on more than one machine or time factor pool in one row, which lists them (machines) and is flagged (machine_mix).

## Flags

- 4 rows are gated arms: their accepted flags come from the online gate.

## Rows: all loops

Points with 95% percentile intervals; dT and G in SU; G per loop.

| arm | ns | n | gated | loops (trunc.) | inst. | P | unres. | mean dT_SU | P(improve) | accept rate | G_rule | G_oracle | G_random | SQ | FPR rule | FPR random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-fresh-seed/D1/K100/luna-flex | real | 200 | fresh-seed | 60 (0) | 6 | 6000 | 0 | +0.01 [-0.01, +0.02] | 0.168 [0.136, 0.203] | 0.207 [0.174, 0.256] | +1.91 [+1.25, +2.61] | +2.54 [+1.79, +3.35] | +0.15 [-0.11, +0.33] | +0.74 [+0.62, +0.85] | 0.638 [0.569, 0.703] | 0.832 [0.797, 0.865] |
| F1-train-cv/D1/K100/luna-flex | real | 200 | train-cv | 60 (0) | 6 | 6000 | 0 | -0.00 [-0.03, +0.01] | 0.203 [0.152, 0.247] | 0.094 [0.074, 0.115] | +1.93 [+1.30, +2.61] | +2.65 [+1.94, +3.49] | +0.04 [-0.07, +0.12] | +0.73 [+0.61, +0.84] | 0.293 [0.215, 0.360] | 0.797 [0.754, 0.846] |
| F1/D1/K100/luna-flex | real | 200 | no | 60 (0) | 6 | 6000 | 0 | +0.01 [+0.01, +0.02] | 0.129 [0.097, 0.161] | 0.366 [0.308, 0.439] | +1.89 [+1.26, +2.63] | +2.34 [+1.63, +3.03] | +0.42 [+0.18, +0.61] | +0.77 [+0.60, +0.91] | 0.807 [0.754, 0.846] | 0.871 [0.840, 0.904] |
| F1/D1/K100/luna-flex | real | 2000 | no | 60 (0) | 6 | 6000 | 0 | +0.03 [+0.01, +0.05] | 0.102 [0.081, 0.131] | 0.355 [0.299, 0.419] | +6.24 [+4.05, +8.53] | +6.36 [+4.36, +8.49] | +1.24 [+0.54, +2.09] | +0.98 [+0.91, +1.04] | 0.770 [0.706, 0.815] | 0.897 [0.869, 0.919] |

## Rows: without truncated loops

Points with 95% percentile intervals; dT and G in SU; G per loop.

| arm | ns | n | gated | loops (trunc.) | inst. | P | unres. | mean dT_SU | P(improve) | accept rate | G_rule | G_oracle | G_random | SQ | FPR rule | FPR random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-fresh-seed/D1/K100/luna-flex | real | 200 | fresh-seed | 60 (0) | 6 | 6000 | 0 | +0.01 [-0.01, +0.02] | 0.168 [0.136, 0.203] | 0.207 [0.174, 0.256] | +1.91 [+1.25, +2.61] | +2.54 [+1.79, +3.35] | +0.15 [-0.11, +0.33] | +0.74 [+0.62, +0.85] | 0.638 [0.569, 0.703] | 0.832 [0.797, 0.865] |
| F1-train-cv/D1/K100/luna-flex | real | 200 | train-cv | 60 (0) | 6 | 6000 | 0 | -0.00 [-0.03, +0.01] | 0.203 [0.152, 0.247] | 0.094 [0.074, 0.115] | +1.93 [+1.30, +2.61] | +2.65 [+1.94, +3.49] | +0.04 [-0.07, +0.12] | +0.73 [+0.61, +0.84] | 0.293 [0.215, 0.360] | 0.797 [0.754, 0.846] |
| F1/D1/K100/luna-flex | real | 200 | no | 60 (0) | 6 | 6000 | 0 | +0.01 [+0.01, +0.02] | 0.129 [0.097, 0.161] | 0.366 [0.308, 0.439] | +1.89 [+1.26, +2.63] | +2.34 [+1.63, +3.03] | +0.42 [+0.18, +0.61] | +0.77 [+0.60, +0.91] | 0.807 [0.754, 0.846] | 0.871 [0.840, 0.904] |
| F1/D1/K100/luna-flex | real | 2000 | no | 60 (0) | 6 | 6000 | 0 | +0.03 [+0.01, +0.05] | 0.102 [0.081, 0.131] | 0.355 [0.299, 0.419] | +6.24 [+4.05, +8.53] | +6.36 [+4.36, +8.49] | +1.24 [+0.54, +2.09] | +0.98 [+0.91, +1.04] | 0.770 [0.706, 0.815] | 0.897 [0.869, 0.919] |

## Seeds

Each statistic of each (arm, n) has its own stream, `20261016/inference/m4-selection/<arm>/n<n>/<stat>` (`inference.weights`); summary.json lists every string used (`seed_strings`, and per row).

## What this does not show

- An online result: each comparison is offline and per edit, against each proposal's logged parent; a different selector would have changed later incumbents and proposals (PREREG §6.3). The online confirmation checks it.
- One row set: under the default, dT mixes row sets as logged (an accepted F1 proposal carries a full-set dT, a rejected prefix-scored one its m_n prefix rows, PREREG.md:715, :721), as E4 and E5 do; --dT-rows common is the one-row-set sensitivity.
- The random selector's FPR at each loop's own rate: fpr_random is 1 − P(label) over P, not weighted by r.
- A test: no p-value, no claim, outside Holm and BH.
- On a gated arm, what greedy would have done: its proposals were made under the gate's incumbents.
