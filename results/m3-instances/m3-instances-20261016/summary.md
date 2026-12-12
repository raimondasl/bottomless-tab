# The 6 M3 instances: m3-instances-20261016

- Git: 791d3e359f46. Script: `analysis/m3_instances.py`.
- Seed string: `bottomless-m3-instances-v1`.
- Strata: `results/admission/admission-20261002/meta.json` (sha256 e3ed8557dae0), list `admitted`, field `measured_climb`, written by the admission run `admission-20261002` at git 70b6834a2808 (M0, before any loop). PLAN §5.1's rule: two-step if no single family's best member closes more than 0.8 of the headroom.
- Rule (freeze list rows 23 and 34): each id's key is the sha256 of the UTF-8 bytes of the seed string, a vertical bar and the id, with no spaces, as a lowercase hex digest. Within each stratum the ids are put in ascending key order (ties, which do not occur, by id), and the first 3 of each are taken.
  - Worked example: sha256(`bottomless-m3-instances-v1|pool-004`) = `3d9eeeb800da4c03…`, the lowest key in the two-step stratum, so pool-004 is drawn first.
- Inputs: that one file, by construction (`tests/test_m3_instances.py` pins it). No loop record, grid or gate output, `results/raw` or master seed is read.

## The 6 drawn

| Stratum (measured) | Instance | Family | Design intent |
|---|---|---|---|
| two-step | pool-004 | skew_interact | two-step |
| two-step | pool-002 | warp_interact | two-step |
| two-step | pool-006 | warp_interact | two-step |
| one-step | pool-013 | additive | one-step spline |
| one-step | pool-029 | regime | one-step boosting |
| one-step | pool-035 | regime | one-step boosting |

## Each stratum in draw order

### two-step (7 instances)

| Order | Instance | Key (sha256 of `seed\|id`), first 16 hex | Drawn |
|---:|---|---|---|
| 1 | pool-004 | 3d9eeeb800da4c03 | yes |
| 2 | pool-002 | 7ca3eb9de31db726 | yes |
| 3 | pool-006 | 830b783f848a1a26 | yes |
| 4 | pool-008 | 8e3e2e26e4954582 |  |
| 5 | pool-009 | aae30ba47978e0a7 |  |
| 6 | pool-000 | ec4c1a3cb27df7b8 |  |
| 7 | pool-010 | fc208ab34bc693ec |  |

### one-step (5 instances)

| Order | Instance | Key (sha256 of `seed\|id`), first 16 hex | Drawn |
|---:|---|---|---|
| 1 | pool-013 | 273f3f478b2037ed | yes |
| 2 | pool-029 | 95cb9b08930cfed1 | yes |
| 3 | pool-035 | d993783d1c676415 | yes |
| 4 | pool-007 | db0f7714d622f044 |  |
| 5 | pool-003 | edc07859a9df40a6 |  |

## If descoping step 5 is taken (Claude's choice)

PLAN §13's step 5 cuts the second-proposer subset to 40 loops. It then keeps the first 2 of each stratum in the same order: pool-004, pool-002, pool-013, pool-029; 4 instances × n in {200, 2k} × main draws 0-4 = 40 loops. The alternative is 5 instances × 2 n × 4 draws. Step 5 does not cut online confirmation, which keeps the 6.

## What this does not show

- It is a design choice made by a fixed rule, not a result: it says nothing about how the 6 compare with the other 6 in headroom, difficulty or gate behaviour.
- The draw does not select on pilot rates, such as P(dT > δ) at G1 (the alternative in rows 23 and 34, which would have to be declared).

## Descriptive notes, after the draw (they decide nothing)

Written by `analysis/m3_instances_notes.py` after the draw, from committed files the draw does not read. Nothing here changes the draw, the seed string or the step-5 four.

- **The G1 pilot's P(dT > δ)** (`results/loops/pilot-luna-20261010/summary.json`, luna-flex F1, improving / labelled):
  - 3 of the 6 drawn are among the 5 instances below 10%: pool-004 (0.050), pool-013 (0.060), pool-006 (0.070).
  - The 6's mean rate is 0.113. Of all 350 stratified draws, 161 (46%) have a mean at or below it, so it is not favourable: it does not lean towards high pilot rates.
  - If descoping step 5 is taken, the 4's mean rate is 0.082. Of all 210 stratified draws of 2 + 2, 27 (13%) have a mean at or below it, so it leans towards low pilot rates. This is stated as a fact and decides nothing.

  | Stratum (measured) | Instance | Pilot P(dT > δ) | Drawn | Step-5 four |
  |---|---|---:|---|---|
  | two-step | pool-004 | 0.050 (5/100) | yes | yes |
  | two-step | pool-006 | 0.070 (7/100) | yes |  |
  | two-step | pool-009 | 0.070 (7/100) |  |  |
  | two-step | pool-002 | 0.100 (10/100) | yes | yes |
  | two-step | pool-010 | 0.110 (11/100) |  |  |
  | two-step | pool-000 | 0.120 (72/600) |  |  |
  | two-step | pool-008 | 0.130 (13/100) |  |  |
  | one-step | pool-013 | 0.060 (6/100) | yes | yes |
  | one-step | pool-003 | 0.070 (42/600) |  |  |
  | one-step | pool-007 | 0.112 (66/589) |  |  |
  | one-step | pool-029 | 0.117 (70/600) | yes | yes |
  | one-step | pool-035 | 0.280 (28/100) | yes |  |

- **When the seed string was fixed.** The seed string (the module), the code and the expected draw (its tests) were committed together in `5ce728858d8c`. The record cannot show that the seed string was fixed before the draw was seen. That rests on the statement that the string was new (used nowhere else in the repo) and was used once.
- **`pass_multistep` is not the measured climb type.** In `results/admission/admission-20261002/candidates.csv`, admission's `pass_multistep` is true on 6 of the 12 admitted instances, while `measured_climb` is two-step on 7. `pass_multistep` also needs `pass_v3_rule2`; the two differ on pool-009. The strata use `measured_climb`.
