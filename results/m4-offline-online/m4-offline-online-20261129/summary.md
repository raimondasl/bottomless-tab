# R26: offline per-edit approximation against the online result (m4-offline-online-20261129)

**Role:** descriptive; outside Holm and BH; no p-value. Read at M4 under its run id; it decides nothing.

**Statistic** (results/decisions.md:9439-9448, the pre-run entry's item 10 (Claude's proposal, approved by the researcher by merging #247)): D = FPR_online − FPR_offline, in probability units. FPR_online = Σ n_false / Σ n_resolved over the gated loops of the comparison's cells. Each loop's counts are taken by the read at K = 100, exactly as members 12-17 count them (interface 8). FPR_offline = Σ acc·(1 − label) / Σ acc over the resolved accepted edits of the greedy partner loops of the same cells. Here acc is the gate's acceptance at its own rule and label is 1[ΔT > δ], both from gates.evaluate.matched_points on the confirmatory export's table: B6's evaluation on the SCM side, A7's on the real side. These are the per-edit points the runner already builds for H3 and H4.

**Cells:** both gates are sampled gates, scored offline only on the shared loop sample (PREREG.md:1394, :1402; B1, :1522). So both sides take only the shared cells whose greedy loop is in that sample. FPR_online over all the shared cells is reported beside it.

**Interval:** a two-stage bootstrap. The first stage draws instances (datasets on the real side), the second (instance, draw) cells within each drawn one (interface 6.2's multiplicities), and the same multiplicities weight both sides' per-cell sums. B = 2,000, with interface 6.1's generator and the parts ("inference", "offline-online", scm or real, fresh-seed or train-cv, "n200" or "n2000"), seed string 20261016/inference/offline-online/<scm|real>/<gate>/n<n>. A replicate with either denominator 0 is undefined, and its share is reported. The 95% percentile interval is taken over the defined replicates.

| Arm | Place | n | D | 95% interval | FPR online | FPR offline | FPR online, all shared cells | Cells used / shared | Resolved accepted online | Offline edits / accepts | Undefined share |
|---|---|---|---|---|---|---|---|---|---|---|---|
| F1-fresh-seed | scm | 200 | 0.0939 | [-0.0456, 0.2591] | 0.6627 | 0.5688 | 0.6311 | 30 / 60 | 919 | 946 / 596 | 0.000 |
| F1-fresh-seed | scm | 2000 | 0.0311 | [-0.1373, 0.1859] | 0.5831 | 0.5520 | 0.5914 | 30 / 60 | 806 | 975 / 663 | 0.000 |
| F1-fresh-seed | real | 200 | -0.0542 | [-0.1793, 0.0715] | 0.6399 | 0.6941 | 0.6379 | 30 / 60 | 636 | 1039 / 546 | 0.000 |
| F1-train-cv | scm | 200 | 0.0349 | [-0.1595, 0.1839] | 0.3958 | 0.3610 | 0.3648 | 30 / 60 | 432 | 946 / 410 | 0.000 |
| F1-train-cv | scm | 2000 | -0.0744 | [-0.2848, 0.0988] | 0.3916 | 0.4660 | 0.3688 | 30 / 60 | 406 | 975 / 515 | 0.000 |
| F1-train-cv | real | 200 | -0.1763 | [-0.3581, -0.0212] | 0.2852 | 0.4615 | 0.2933 | 30 / 60 | 277 | 1039 / 312 | 0.000 |

Seed strings: `20261016/inference/offline-online/scm/fresh-seed/n200`, `20261016/inference/offline-online/scm/fresh-seed/n2000`, `20261016/inference/offline-online/real/fresh-seed/n200`, `20261016/inference/offline-online/scm/train-cv/n200`, `20261016/inference/offline-online/scm/train-cv/n2000`, `20261016/inference/offline-online/real/train-cv/n200`; B = 2000 each.

**Not computed:** not fixed in the pre-run entry (decisions.md:9448), so exploratory if read later, and not computed here: any agreement statistic on true gain (E2), and any pooling across n or arms.

**What this does not show.**
- It is not a test: no p-value, outside Holm and BH, and it decides nothing.
- FPR_offline is the gate applied after the fact to the greedy loops' accepted edits; a gate run online changes the later proposals, so the two sides do not hold the same edits.
- It compares false-promotion rates only, not true gain (E2), and pools neither n nor arms.
- It covers only the cells whose greedy loop is in the shared loop sample (FPR_online over every shared cell is given beside it).
