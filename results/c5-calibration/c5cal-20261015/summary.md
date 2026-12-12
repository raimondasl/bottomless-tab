# C5 calibration: c5cal-20261015

C5's one retune before PREREG (decisions.md 2026-10-15 (later), item 7; docs/prereg-freeze-list.md row 32): C5 with narrower perturbations on the 8 pilot cells at n = 200, judged only on design §6.3's pre-stated calibration targets against luna's. The grid, the cells and the rule were written in `controls/c5_calibrate.py` before any run. No E1, A_K, S_K, O_K, gain, optimism or adaptivity of any scaled C5 was computed. Claude proposes; the researcher decides.

- **Grid:** perturbation scales 0.3, 0.1, 0.03, 0.01, 0.003 (the draft is 1.0), mix "default", K = 100, arm F1, cells pool-000, pool-003, pool-007, pool-029 x pilot draws 0, 1.
- **Units:** 40 of 40 loops done; 14.56 CPU-hours; 1 failed attempts; 0 truncated loops.

**Closest scale, not a match to luna by the pre-stated criterion: 0.003** (label `c5-s0p003`), by the pre-stated rule.

- **Match to luna** (pre-stated): its median sd_dV/σ0 is off luna's by a factor 32.91 (at most 2 allowed), and 1 − its median corr_v_parent by a factor 947.24 (at most 4): not matched.

The retune did not match luna's edits by the pre-stated criterion. Row 32's alternative then applies: the draft mix is kept and A_K(LLM) − A_K(C5) is labelled exploratory, with the mismatch stated, unless the researcher approves a separate proposal (for example this closest scale anyway, or another mix).

## Calibration targets (§6.3; valid edits, pooled over the 8 cells)

| proposer | scale | loops | subset | edits | null | accept rate | corr_v_parent median [IQR] | sd_dV/σ0 median [IQR] | dT per edit (m_n rows) mean / median |
|---|---:|---|---|---:|---:|---|---|---|---|
| luna (reference), pilot-luna-20261010 | — | 8 | all | 800 | 0 | 0.431 | 1.000 [0.999, 1.000] | 0.0096 [0.0024, 0.0309] | +0.00060 / +0.00000 |
| luna (reference), pilot-luna-20261010 | — | 8 | no_null | 800 | 0 | 0.431 | 1.000 [0.999, 1.000] | 0.0096 [0.0024, 0.0309] | +0.00060 / +0.00000 |
| C5 draft, pilot-controls-20261010 | 1 | 8 | all | 800 | 0 | 0.119 | 0.935 [0.842, 0.995] | 0.3912 [0.1099, 0.5741] | -0.01858 / -0.00110 |
| C5 draft, pilot-controls-20261010 | 1 | 8 | no_null | 800 | 0 | 0.119 | 0.935 [0.842, 0.995] | 0.3912 [0.1099, 0.5741] | -0.01858 / -0.00110 |
| c5-s0p3 | 0.3 | 8 of 8 | all | 800 | 0 | 0.154 | 0.951 [0.860, 0.999] | 0.2936 [0.0348, 0.5439] | -0.01645 / -0.00051 |
| c5-s0p3 | 0.3 | 8 of 8 | no_null | 800 | 0 | 0.154 | 0.951 [0.860, 0.999] | 0.2936 [0.0348, 0.5439] | -0.01645 / -0.00051 |
| c5-s0p1 | 0.1 | 8 of 8 | all | 800 | 0 | 0.156 | 0.944 [0.840, 0.999] | 0.3652 [0.0635, 0.6168] | -0.01614 / -0.00036 |
| c5-s0p1 | 0.1 | 8 of 8 | no_null | 800 | 0 | 0.156 | 0.944 [0.840, 0.999] | 0.3652 [0.0635, 0.6168] | -0.01614 / -0.00036 |
| c5-s0p03 | 0.03 | 8 of 8 | all | 800 | 0 | 0.131 | 0.951 [0.834, 0.999] | 0.3381 [0.0565, 0.5807] | -0.01525 / -0.00007 |
| c5-s0p03 | 0.03 | 8 of 8 | no_null | 800 | 0 | 0.131 | 0.951 [0.834, 0.999] | 0.3381 [0.0565, 0.5807] | -0.01525 / -0.00007 |
| c5-s0p01 | 0.01 | 8 of 8 | all | 800 | 1 | 0.144 | 0.953 [0.857, 1.000] | 0.3317 [0.0091, 0.5680] | -0.01466 / -0.00010 |
| c5-s0p01 | 0.01 | 8 of 8 | no_null | 799 | 0 | 0.144 | 0.953 [0.857, 1.000] | 0.3319 [0.0093, 0.5680] | -0.01468 / -0.00011 |
| c5-s0p003 | 0.003 | 8 of 8 | all | 800 | 1 | 0.138 | 0.955 [0.840, 1.000] | 0.3144 [0.0132, 0.5735] | -0.01560 / -0.00007 |
| c5-s0p003 | 0.003 | 8 of 8 | no_null | 799 | 0 | 0.138 | 0.955 [0.838, 1.000] | 0.3147 [0.0138, 0.5735] | -0.01562 / -0.00007 |

## The rule

Distance = abs(ln(median sd_dV/σ0) − ln(0.00955399)) on subset "all". A scale is tied when its distance is at most the smallest + ln 1.25 (its median is off luna's by at most 1.25 times the factor the closest scale's is off by). The tied go to the median corr_v_parent closest to luna's (0.999952), then the larger scale. The pick matches luna if its median sd_dV/σ0 is off luna's by a factor of at most 2 and 1 − its median corr_v_parent is off luna's by a factor of at most 4. The draft's distance is 3.712.

| scale | eligible | median sd_dV/σ0 | distance | tied | median corr_v_parent | from luna's corr | chosen |
|---:|---|---|---|---|---|---|---|
| 0.3 | yes | 0.2936 | 3.425 | yes | 0.95148 | 0.04848 |  |
| 0.1 | yes | 0.3652 | 3.643 | yes | 0.94358 | 0.05637 |  |
| 0.03 | yes | 0.3381 | 3.566 | yes | 0.95107 | 0.04888 |  |
| 0.01 | yes | 0.3317 | 3.547 | yes | 0.95342 | 0.04653 |  |
| 0.003 | yes | 0.3144 | 3.494 | yes | 0.95477 | 0.04518 | **yes** |

## What this does not show

- How well any scaled C5 does: no gain, optimism, adaptivity or E1-E6 of a candidate was computed, and the committed units hold no edit's acceptance beside its dT.
- Any n but 200: the scale is chosen on the 8 pilot cells at n = 200 (row 32), where luna's targets were measured.
- The sensitivity mixes (local, global): only the draft mix was scaled here.
- A match of the acceptance rate or of dT per edit: both are reported and not used by the rule.
- A match beyond the two medians: the IQRs and tails of both distributions may still differ from luna's (the swaps and the 1-step floor of integer edits are not scaled).

## Provenance

- git 7fe8c2fbdb1d (tracked files modified: False); module sha256 aee639aea11b; controls/c5.py d2375c7e16b2, C5 science hash 036430fb62db; config `harness/configs/m1-c5-calibration.json` 26b9a20a4cfc.
- Runner: `results/c5-calibration/loops/c5cal-20261015/meta.json` (evaluator sandbox); raw records `results/raw/c5-calibration/c5cal-20261015`; units `results/c5-calibration/c5cal-20261015/units.jsonl`.
- References: luna matches summary.json; draft matches summary.json.
- Science hashes of the loops: 036430fb62db.
