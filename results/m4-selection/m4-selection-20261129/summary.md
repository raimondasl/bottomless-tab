# R31: proposal quality against selection quality (m4-selection-20261129)

**Exploratory.** Labelled exploratory: not a pre-registered or approved reading.

- **Role:** exploratory.
- **PREREG:** §6.3 (PREREG.md:754-760); the offline per-edit approximation (:826); PLAN §10 (PLAN.md:421-424); headline figure 2 (PLAN.md:476).
- **Loop runs:** m2-f1-grid, m2-controls, m2-f0f3, m2-f0f3-d89, m2-k300, m2-d2, m3-second-proposer, m3-online-confirmation; namespaces main.
- **Read at** K = 100; edit flag `accepted`; dT rows `as_logged`; B = 2000 two-stage replicates (instances, then loops) from seed 20261016.
- **Loops:** 2164 started, 2164 done, 2164 used, 0 left out.
- **Command:** `uv run python -m analysis.m4_selection --run-id m4-selection-20261129 --loops-run m2-f1-grid --loops-run m2-controls --loops-run m2-f0f3 --loops-run m2-f0f3-d89 --loops-run m2-k300 --loops-run m2-d2 --loops-run m3-second-proposer --loops-run m3-online-confirmation --K 100 --B 2000 --edit-flag accepted --dT-rows as_logged --exploratory --raw-root results/raw/loops --committed-root results/loops --out results/m4-selection/m4-selection-20261129`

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

- 8 rows are gated arms: their accepted flags come from the online gate.

## Rows: all loops

Points with 95% percentile intervals; dT and G in SU; G per loop.

| arm | ns | n | gated | loops (trunc.) | inst. | P | unres. | mean dT_SU | P(improve) | accept rate | G_rule | G_oracle | G_random | SQ | FPR rule | FPR random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F0/D1/K100/luna-flex | main | 200 | no | 120 (0) | 12 | 12000 | 0 | +0.02 [+0.01, +0.02] | 0.157 [0.142, 0.174] | 0.461 [0.413, 0.508] | +2.79 [+2.22, +3.43] | +2.93 [+2.26, +3.67] | +0.70 [+0.52, +0.89] | +0.94 [+0.87, +1.00] | 0.715 [0.679, 0.748] | 0.843 [0.827, 0.859] |
| F1-fresh-seed/D1/K100/luna-flex | main | 200 | fresh-seed | 60 (1) | 6 | 5996 | 0 | +0.02 [+0.00, +0.02] | 0.147 [0.124, 0.174] | 0.261 [0.199, 0.329] | +2.83 [+2.07, +3.55] | +3.22 [+2.44, +3.90] | +0.49 [+0.33, +0.66] | +0.86 [+0.78, +0.92] | 0.631 [0.563, 0.690] | 0.853 [0.826, 0.876] |
| F1-fresh-seed/D1/K100/luna-flex | main | 2000 | fresh-seed | 60 (0) | 6 | 6000 | 0 | -0.00 [-0.08, +0.05] | 0.132 [0.106, 0.162] | 0.253 [0.193, 0.329] | +9.14 [+6.89, +11.36] | +9.76 [+7.15, +12.06] | +0.74 [+0.07, +1.29] | +0.93 [+0.88, +0.98] | 0.591 [0.488, 0.666] | 0.868 [0.838, 0.894] |
| F1-train-cv/D1/K100/luna-flex | main | 200 | train-cv | 60 (0) | 6 | 6000 | 0 | -0.00 [-0.03, +0.02] | 0.151 [0.127, 0.175] | 0.138 [0.103, 0.178] | +2.87 [+2.15, +3.57] | +3.32 [+2.65, +3.95] | +0.12 [-0.10, +0.28] | +0.86 [+0.77, +0.92] | 0.365 [0.259, 0.443] | 0.849 [0.824, 0.872] |
| F1-train-cv/D1/K100/luna-flex | main | 2000 | train-cv | 60 (0) | 6 | 6000 | 0 | +0.03 [-0.02, +0.06] | 0.161 [0.123, 0.204] | 0.138 [0.112, 0.166] | +9.36 [+6.83, +11.78] | +10.86 [+8.26, +13.14] | +0.48 [-0.11, +0.91] | +0.86 [+0.78, +0.91] | 0.369 [0.299, 0.441] | 0.839 [0.795, 0.877] |
| F1/D1/K100/c2 | main | 200 | no | 120 (0) | 12 | 12000 | 0 | -0.02 [-0.04, -0.01] | 0.177 [0.139, 0.216] | 0.043 [0.039, 0.048] | +0.03 [+0.01, +0.05] | +0.96 [+0.68, +1.30] | -0.09 [-0.15, -0.04] | +0.11 [+0.06, +0.18] | 0.671 [0.609, 0.733] | 0.823 [0.784, 0.860] |
| F1/D1/K100/c2 | main | 2000 | no | 120 (0) | 12 | 12000 | 0 | -0.16 [-0.25, -0.09] | 0.076 [0.054, 0.105] | 0.045 [0.040, 0.050] | +0.20 [+0.10, +0.31] | +1.03 [+0.80, +1.30] | -0.67 [-0.99, -0.36] | +0.51 [+0.32, +0.67] | 0.651 [0.584, 0.710] | 0.924 [0.892, 0.947] |
| F1/D1/K100/c2 | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | -0.74 [-1.04, -0.46] | 0.023 [0.017, 0.031] | 0.044 [0.040, 0.049] | +0.91 [+0.59, +1.23] | +1.00 [+0.79, +1.24] | -3.08 [-4.25, -2.10] | +0.98 [+0.90, +1.03] | 0.642 [0.597, 0.688] | 0.977 [0.969, 0.983] |
| F1/D1/K100/c3r | main | 200 | no | 120 (0) | 12 | 11999 | 1 | -1.57 [-1.69, -1.46] | 0.128 [0.104, 0.153] | 0.047 [0.044, 0.051] | +1.57 [+1.24, +1.92] | +5.16 [+4.02, +6.56] | -7.39 [-8.30, -6.56] | +0.71 [+0.61, +0.80] | 0.338 [0.296, 0.377] | 0.872 [0.845, 0.897] |
| F1/D1/K100/c3t | main | 200 | no | 120 (0) | 12 | 12000 | 0 | -0.24 [-0.29, -0.18] | 0.306 [0.262, 0.348] | 0.068 [0.063, 0.073] | +1.67 [+1.30, +2.03] | +9.93 [+6.62, +14.92] | -1.69 [-1.99, -1.40] | +0.29 [+0.19, +0.42] | 0.406 [0.374, 0.434] | 0.694 [0.652, 0.737] |
| F1/D1/K100/c3t | main | 2000 | no | 120 (1) | 12 | 11986 | 2 | -0.93 [-1.06, -0.81] | 0.118 [0.099, 0.139] | 0.086 [0.080, 0.092] | +6.13 [+5.10, +7.21] | +7.69 [+6.36, +9.14] | -7.87 [-9.00, -6.77] | +0.90 [+0.87, +0.93] | 0.357 [0.325, 0.394] | 0.882 [0.862, 0.901] |
| F1/D1/K100/c3t | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | -3.02 [-3.43, -2.61] | 0.067 [0.061, 0.073] | 0.097 [0.091, 0.102] | +19.84 [+16.41, +23.42] | +19.85 [+16.48, +23.46] | -28.68 [-33.24, -24.35] | +1.00 [+0.99, +1.00] | 0.352 [0.316, 0.391] | 0.933 [0.927, 0.938] |
| F1/D1/K100/c5 | main | 200 | no | 120 (0) | 12 | 12000 | 0 | -0.58 [-0.74, -0.43] | 0.209 [0.178, 0.241] | 0.118 [0.105, 0.130] | +2.34 [+1.64, +3.04] | +5.73 [+4.94, +6.73] | -6.96 [-9.20, -4.98] | +0.73 [+0.63, +0.81] | 0.562 [0.524, 0.602] | 0.791 [0.756, 0.824] |
| F1/D1/K100/c5 | main | 2000 | no | 120 (0) | 12 | 12000 | 0 | -2.05 [-2.55, -1.62] | 0.100 [0.084, 0.117] | 0.128 [0.115, 0.142] | +8.67 [+6.73, +10.74] | +9.68 [+7.79, +11.62] | -26.08 [-32.91, -19.84] | +0.97 [+0.96, +0.98] | 0.481 [0.442, 0.522] | 0.900 [0.883, 0.917] |
| F1/D1/K100/c5 | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | -6.63 [-8.28, -5.11] | 0.072 [0.062, 0.082] | 0.129 [0.118, 0.140] | +27.40 [+20.95, +34.20] | +27.36 [+20.63, +33.80] | -84.73 [-106.19, -63.57] | +1.00 [+1.00, +1.00] | 0.482 [0.438, 0.527] | 0.928 [0.917, 0.938] |
| F1/D1/K100/glm-low | main | 200 | no | 30 (0) | 6 | 2996 | 4 | -0.07 [-0.23, +0.00] | 0.213 [0.156, 0.292] | 0.169 [0.133, 0.218] | +2.12 [+1.59, +2.67] | +4.03 [+3.00, +5.43] | -0.72 [-2.18, +0.06] | +0.60 [+0.44, +0.75] | 0.669 [0.599, 0.724] | 0.787 [0.711, 0.844] |
| F1/D1/K100/glm-low | main | 2000 | no | 30 (0) | 6 | 2997 | 3 | -0.40 [-0.89, -0.10] | 0.126 [0.103, 0.148] | 0.229 [0.187, 0.271] | +7.84 [+6.03, +9.64] | +9.07 [+7.17, +10.96] | -8.89 [-20.71, -1.99] | +0.93 [+0.87, +0.97] | 0.655 [0.600, 0.713] | 0.874 [0.852, 0.896] |
| F1/D1/K100/luna-flex | main | 200 | no | 120 (0) | 12 | 11999 | 1 | +0.00 [-0.03, +0.02] | 0.145 [0.125, 0.165] | 0.336 [0.295, 0.376] | +2.77 [+2.19, +3.36] | +3.21 [+2.64, +3.84] | +0.07 [-1.48, +0.69] | +0.86 [+0.78, +0.92] | 0.702 [0.669, 0.733] | 0.855 [0.835, 0.875] |
| F1/D1/K100/luna-flex | main | 2000 | no | 120 (0) | 12 | 11999 | 1 | +0.02 [-0.06, +0.07] | 0.121 [0.104, 0.143] | 0.317 [0.286, 0.349] | +9.17 [+7.30, +10.88] | +10.12 [+8.04, +12.16] | +1.22 [-0.70, +2.42] | +0.89 [+0.80, +0.96] | 0.695 [0.661, 0.727] | 0.879 [0.858, 0.896] |
| F1/D1/K100/luna-flex | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | +0.08 [-0.07, +0.18] | 0.108 [0.095, 0.122] | 0.349 [0.314, 0.389] | +28.85 [+23.08, +35.09] | +30.13 [+23.52, +36.69] | +4.47 [+1.06, +7.06] | +0.95 [+0.91, +0.99] | 0.724 [0.697, 0.749] | 0.892 [0.878, 0.904] |
| F1/D1/K300/luna-flex | main | 200 | no | 8 (1) | 4 | 799 | 1 | +0.01 [+0.00, +0.02] | 0.160 [0.105, 0.235] | 0.343 [0.233, 0.470] | +2.48 [+1.55, +3.50] | +2.65 [+1.73, +3.79] | +0.52 [+0.20, +0.98] | +0.92 [+0.84, +0.97] | 0.693 [0.632, 0.750] | 0.840 [0.762, 0.893] |
| F1/D1/K300/luna-flex | main | 2000 | no | 8 (1) | 4 | 800 | 0 | +0.05 [-0.01, +0.10] | 0.138 [0.091, 0.190] | 0.391 [0.285, 0.534] | +7.24 [+4.82, +10.07] | +8.57 [+5.10, +12.36] | +1.84 [-0.26, +3.69] | +0.80 [+0.53, +1.03] | 0.722 [0.613, 0.794] | 0.863 [0.810, 0.911] |
| F1/D1/K300/luna-flex | main | 20000 | no | 8 (0) | 4 | 800 | 0 | +0.14 [+0.08, +0.20] | 0.146 [0.102, 0.185] | 0.412 [0.305, 0.549] | +23.08 [+14.77, +31.94] | +22.39 [+14.37, +32.23] | +6.07 [+3.30, +8.63] | +1.04 [+0.98, +1.25] | 0.679 [0.627, 0.728] | 0.854 [0.815, 0.892] |
| F1/D2/K100/luna-flex | main | 2000 | no | 40 (0) | 4 | 4000 | 0 | +0.03 [-0.00, +0.06] | 0.118 [0.086, 0.146] | 0.262 [0.201, 0.328] | +7.69 [+4.94, +10.54] | +8.44 [+5.30, +12.02] | +1.00 [+0.30, +1.90] | +0.90 [+0.82, +0.96] | 0.675 [0.634, 0.723] | 0.882 [0.853, 0.915] |
| F3/D1/K100/luna-flex | main | 200 | no | 120 (0) | 12 | 11999 | 1 | -0.01 [-0.03, +0.01] | 0.173 [0.143, 0.205] | 0.144 [0.124, 0.165] | +2.85 [+2.28, +3.47] | +4.13 [+3.46, +4.91] | +0.06 [-0.18, +0.25] | +0.69 [+0.58, +0.78] | 0.552 [0.496, 0.613] | 0.827 [0.794, 0.857] |

## Rows: without truncated loops

Points with 95% percentile intervals; dT and G in SU; G per loop.

| arm | ns | n | gated | loops (trunc.) | inst. | P | unres. | mean dT_SU | P(improve) | accept rate | G_rule | G_oracle | G_random | SQ | FPR rule | FPR random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F0/D1/K100/luna-flex | main | 200 | no | 120 (0) | 12 | 12000 | 0 | +0.02 [+0.01, +0.02] | 0.157 [0.142, 0.174] | 0.461 [0.413, 0.508] | +2.79 [+2.22, +3.43] | +2.93 [+2.26, +3.67] | +0.70 [+0.52, +0.89] | +0.94 [+0.87, +1.00] | 0.715 [0.679, 0.748] | 0.843 [0.827, 0.859] |
| F1-fresh-seed/D1/K100/luna-flex | main | 200 | fresh-seed | 59 (0) | 6 | 5900 | 0 | +0.02 [+0.00, +0.02] | 0.146 [0.124, 0.173] | 0.261 [0.201, 0.331] | +2.85 [+2.08, +3.55] | +3.24 [+2.49, +3.90] | +0.49 [+0.33, +0.67] | +0.86 [+0.78, +0.92] | 0.633 [0.563, 0.697] | 0.854 [0.828, 0.876] |
| F1-fresh-seed/D1/K100/luna-flex | main | 2000 | fresh-seed | 60 (0) | 6 | 6000 | 0 | -0.00 [-0.08, +0.05] | 0.132 [0.106, 0.162] | 0.253 [0.193, 0.329] | +9.14 [+6.89, +11.36] | +9.76 [+7.15, +12.06] | +0.74 [+0.07, +1.29] | +0.93 [+0.88, +0.98] | 0.591 [0.488, 0.666] | 0.868 [0.838, 0.894] |
| F1-train-cv/D1/K100/luna-flex | main | 200 | train-cv | 60 (0) | 6 | 6000 | 0 | -0.00 [-0.03, +0.02] | 0.151 [0.127, 0.175] | 0.138 [0.103, 0.178] | +2.87 [+2.15, +3.57] | +3.32 [+2.65, +3.95] | +0.12 [-0.10, +0.28] | +0.86 [+0.77, +0.92] | 0.365 [0.259, 0.443] | 0.849 [0.824, 0.872] |
| F1-train-cv/D1/K100/luna-flex | main | 2000 | train-cv | 60 (0) | 6 | 6000 | 0 | +0.03 [-0.02, +0.06] | 0.161 [0.123, 0.204] | 0.138 [0.112, 0.166] | +9.36 [+6.83, +11.78] | +10.86 [+8.26, +13.14] | +0.48 [-0.11, +0.91] | +0.86 [+0.78, +0.91] | 0.369 [0.299, 0.441] | 0.839 [0.795, 0.877] |
| F1/D1/K100/c2 | main | 200 | no | 120 (0) | 12 | 12000 | 0 | -0.02 [-0.04, -0.01] | 0.177 [0.139, 0.216] | 0.043 [0.039, 0.048] | +0.03 [+0.01, +0.05] | +0.96 [+0.68, +1.30] | -0.09 [-0.15, -0.04] | +0.11 [+0.06, +0.18] | 0.671 [0.609, 0.733] | 0.823 [0.784, 0.860] |
| F1/D1/K100/c2 | main | 2000 | no | 120 (0) | 12 | 12000 | 0 | -0.16 [-0.25, -0.09] | 0.076 [0.054, 0.105] | 0.045 [0.040, 0.050] | +0.20 [+0.10, +0.31] | +1.03 [+0.80, +1.30] | -0.67 [-0.99, -0.36] | +0.51 [+0.32, +0.67] | 0.651 [0.584, 0.710] | 0.924 [0.892, 0.947] |
| F1/D1/K100/c2 | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | -0.74 [-1.04, -0.46] | 0.023 [0.017, 0.031] | 0.044 [0.040, 0.049] | +0.91 [+0.59, +1.23] | +1.00 [+0.79, +1.24] | -3.08 [-4.25, -2.10] | +0.98 [+0.90, +1.03] | 0.642 [0.597, 0.688] | 0.977 [0.969, 0.983] |
| F1/D1/K100/c3r | main | 200 | no | 120 (0) | 12 | 11999 | 1 | -1.57 [-1.69, -1.46] | 0.128 [0.104, 0.153] | 0.047 [0.044, 0.051] | +1.57 [+1.24, +1.92] | +5.16 [+4.02, +6.56] | -7.39 [-8.30, -6.56] | +0.71 [+0.61, +0.80] | 0.338 [0.296, 0.377] | 0.872 [0.845, 0.897] |
| F1/D1/K100/c3t | main | 200 | no | 120 (0) | 12 | 12000 | 0 | -0.24 [-0.29, -0.18] | 0.306 [0.262, 0.348] | 0.068 [0.063, 0.073] | +1.67 [+1.30, +2.03] | +9.93 [+6.62, +14.92] | -1.69 [-1.99, -1.40] | +0.29 [+0.19, +0.42] | 0.406 [0.374, 0.434] | 0.694 [0.652, 0.737] |
| F1/D1/K100/c3t | main | 2000 | no | 119 (0) | 12 | 11898 | 2 | -0.93 [-1.07, -0.81] | 0.119 [0.099, 0.139] | 0.086 [0.081, 0.091] | +6.15 [+5.01, +7.25] | +7.71 [+6.41, +9.14] | -7.90 [-9.05, -6.78] | +0.90 [+0.87, +0.93] | 0.357 [0.324, 0.392] | 0.881 [0.861, 0.901] |
| F1/D1/K100/c3t | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | -3.02 [-3.43, -2.61] | 0.067 [0.061, 0.073] | 0.097 [0.091, 0.102] | +19.84 [+16.41, +23.42] | +19.85 [+16.48, +23.46] | -28.68 [-33.24, -24.35] | +1.00 [+0.99, +1.00] | 0.352 [0.316, 0.391] | 0.933 [0.927, 0.938] |
| F1/D1/K100/c5 | main | 200 | no | 120 (0) | 12 | 12000 | 0 | -0.58 [-0.74, -0.43] | 0.209 [0.178, 0.241] | 0.118 [0.105, 0.130] | +2.34 [+1.64, +3.04] | +5.73 [+4.94, +6.73] | -6.96 [-9.20, -4.98] | +0.73 [+0.63, +0.81] | 0.562 [0.524, 0.602] | 0.791 [0.756, 0.824] |
| F1/D1/K100/c5 | main | 2000 | no | 120 (0) | 12 | 12000 | 0 | -2.05 [-2.55, -1.62] | 0.100 [0.084, 0.117] | 0.128 [0.115, 0.142] | +8.67 [+6.73, +10.74] | +9.68 [+7.79, +11.62] | -26.08 [-32.91, -19.84] | +0.97 [+0.96, +0.98] | 0.481 [0.442, 0.522] | 0.900 [0.883, 0.917] |
| F1/D1/K100/c5 | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | -6.63 [-8.28, -5.11] | 0.072 [0.062, 0.082] | 0.129 [0.118, 0.140] | +27.40 [+20.95, +34.20] | +27.36 [+20.63, +33.80] | -84.73 [-106.19, -63.57] | +1.00 [+1.00, +1.00] | 0.482 [0.438, 0.527] | 0.928 [0.917, 0.938] |
| F1/D1/K100/glm-low | main | 200 | no | 30 (0) | 6 | 2996 | 4 | -0.07 [-0.23, +0.00] | 0.213 [0.156, 0.292] | 0.169 [0.133, 0.218] | +2.12 [+1.59, +2.67] | +4.03 [+3.00, +5.43] | -0.72 [-2.18, +0.06] | +0.60 [+0.44, +0.75] | 0.669 [0.599, 0.724] | 0.787 [0.711, 0.844] |
| F1/D1/K100/glm-low | main | 2000 | no | 30 (0) | 6 | 2997 | 3 | -0.40 [-0.89, -0.10] | 0.126 [0.103, 0.148] | 0.229 [0.187, 0.271] | +7.84 [+6.03, +9.64] | +9.07 [+7.17, +10.96] | -8.89 [-20.71, -1.99] | +0.93 [+0.87, +0.97] | 0.655 [0.600, 0.713] | 0.874 [0.852, 0.896] |
| F1/D1/K100/luna-flex | main | 200 | no | 120 (0) | 12 | 11999 | 1 | +0.00 [-0.03, +0.02] | 0.145 [0.125, 0.165] | 0.336 [0.295, 0.376] | +2.77 [+2.19, +3.36] | +3.21 [+2.64, +3.84] | +0.07 [-1.48, +0.69] | +0.86 [+0.78, +0.92] | 0.702 [0.669, 0.733] | 0.855 [0.835, 0.875] |
| F1/D1/K100/luna-flex | main | 2000 | no | 120 (0) | 12 | 11999 | 1 | +0.02 [-0.06, +0.07] | 0.121 [0.104, 0.143] | 0.317 [0.286, 0.349] | +9.17 [+7.30, +10.88] | +10.12 [+8.04, +12.16] | +1.22 [-0.70, +2.42] | +0.89 [+0.80, +0.96] | 0.695 [0.661, 0.727] | 0.879 [0.858, 0.896] |
| F1/D1/K100/luna-flex | main | 20000 | no | 120 (0) | 12 | 12000 | 0 | +0.08 [-0.07, +0.18] | 0.108 [0.095, 0.122] | 0.349 [0.314, 0.389] | +28.85 [+23.08, +35.09] | +30.13 [+23.52, +36.69] | +4.47 [+1.06, +7.06] | +0.95 [+0.91, +0.99] | 0.724 [0.697, 0.749] | 0.892 [0.878, 0.904] |
| F1/D1/K300/luna-flex | main | 200 | no | 7 (0) | 4 | 699 | 1 | +0.01 [+0.00, +0.02] | 0.167 [0.105, 0.249] | 0.358 [0.227, 0.475] | +2.25 [+1.56, +3.12] | +2.43 [+1.75, +3.33] | +0.52 [+0.12, +0.95] | +0.91 [+0.83, +0.97] | 0.696 [0.629, 0.755] | 0.833 [0.752, 0.896] |
| F1/D1/K300/luna-flex | main | 2000 | no | 7 (0) | 4 | 700 | 0 | +0.05 [-0.02, +0.11] | 0.151 [0.114, 0.198] | 0.416 [0.296, 0.614] | +6.92 [+4.42, +10.19] | +8.43 [+4.47, +12.26] | +1.95 [-0.31, +4.02] | +0.77 [+0.52, +1.05] | 0.715 [0.613, 0.791] | 0.849 [0.803, 0.886] |
| F1/D1/K300/luna-flex | main | 20000 | no | 8 (0) | 4 | 800 | 0 | +0.14 [+0.08, +0.20] | 0.146 [0.102, 0.185] | 0.412 [0.305, 0.549] | +23.08 [+14.77, +31.94] | +22.39 [+14.37, +32.23] | +6.07 [+3.30, +8.63] | +1.04 [+0.98, +1.25] | 0.679 [0.627, 0.728] | 0.854 [0.815, 0.892] |
| F1/D2/K100/luna-flex | main | 2000 | no | 40 (0) | 4 | 4000 | 0 | +0.03 [-0.00, +0.06] | 0.118 [0.086, 0.146] | 0.262 [0.201, 0.328] | +7.69 [+4.94, +10.54] | +8.44 [+5.30, +12.02] | +1.00 [+0.30, +1.90] | +0.90 [+0.82, +0.96] | 0.675 [0.634, 0.723] | 0.882 [0.853, 0.915] |
| F3/D1/K100/luna-flex | main | 200 | no | 120 (0) | 12 | 11999 | 1 | -0.01 [-0.03, +0.01] | 0.173 [0.143, 0.205] | 0.144 [0.124, 0.165] | +2.85 [+2.28, +3.47] | +4.13 [+3.46, +4.91] | +0.06 [-0.18, +0.25] | +0.69 [+0.58, +0.78] | 0.552 [0.496, 0.613] | 0.827 [0.794, 0.857] |

## Seeds

Each statistic of each (arm, n) has its own stream, `20261016/inference/m4-selection/<arm>/n<n>/<stat>` (`inference.weights`); summary.json lists every string used (`seed_strings`, and per row).

## What this does not show

- An online result: each comparison is offline and per edit, against each proposal's logged parent; a different selector would have changed later incumbents and proposals (PREREG §6.3). The online confirmation checks it.
- One row set: under the default, dT mixes row sets as logged (an accepted F1 proposal carries a full-set dT, a rejected prefix-scored one its m_n prefix rows, PREREG.md:715, :721), as E4 and E5 do; --dT-rows common is the one-row-set sensitivity.
- The random selector's FPR at each loop's own rate: fpr_random is 1 − P(label) over P, not weighted by r.
- A test: no p-value, no claim, outside Holm and BH.
- On a gated arm, what greedy would have done: its proposals were made under the gate's incumbents.
