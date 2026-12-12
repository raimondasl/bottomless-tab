# Bottomless-real dataset check: real-check-20261004b

- Milestone: G0 (PLAN §9, §12). real 0.2.0; seed key fingerprint 840f0ad0f94bf49f.
- Per draw: n_train 3,000; validation 2,000 rows (nested [200, 2000]); V' 2,000 rows (nested [200, 2000]); test pool = the rest, >= 35,000. 10 main-namespace draws.
- Pinned versions were checked against the OpenML API on 2026-10-03 (see `real/datasets.py`).
- Records produced by: b118023c5f: covertype, MiniBooNE, higgs, jannis, adult, electricity, bank-marketing.

| Dataset | OpenML id (v) | Target option | Rows raw / task / dedup | Exact dups | Conflicting groups (rows) | Positive share | Numeric / nominal | Missing cells (rows) | Test pool | Fits | Hard checks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| covertype | 1596 (v4) | type2_vs_rest | 581,012 / 581,012 / 581,012 | 0 | 0 (0) | 0.488 | 10 / 44 | 0 (0) | 574,012 | yes | pass |
| MiniBooNE | 41150 (v1) | binary | 130,064 / 130,064 / 129,598 | 466 | 1 (2) | 0.282 | 50 / 0 | 0 (0) | 122,598 | yes | pass |
| higgs | 23512 (v2) | binary | 98,050 / 98,050 / 98,025 | 25 | 0 (0) | 0.529 | 28 / 0 | 9 (1) | 91,025 | yes | pass |
| jannis | 41168 (v1) | majority_vs_rest | 83,733 / 83,733 / 83,733 | 0 | 0 (0) | 0.460 | 54 / 0 | 0 (0) | 76,733 | yes | pass |
| adult | 1590 (v2) | binary | 48,842 / 48,842 / 48,790 | 52 | 5 (10) | 0.239 | 6 / 8 | 6,465 (3,620) | 41,790 | yes | pass |
| electricity | 151 (v1) | binary | 45,312 / 45,312 / 45,312 | 0 | 0 (0) | 0.424 | 7 / 1 | 0 (0) | 38,312 | yes | pass |
| bank-marketing | 1461 (v1) | binary | 45,211 / 45,211 / 45,211 | 0 | 0 (0) | 0.117 | 7 / 9 | 0 (0) | 38,211 | yes | pass |

## Draws (class share ranges over draws; aggregates only)

| Dataset | Class reported | Train | Val 200 | Val 2000 | V' 200 | V' 2000 | Invariants |
|---|---|---|---|---|---|---|---|
| covertype | 2 | 0.478-0.502 | 0.445-0.550 | 0.465-0.504 | 0.460-0.550 | 0.479-0.510 | ok |
| MiniBooNE | True | 0.270-0.290 | 0.195-0.305 | 0.257-0.300 | 0.170-0.305 | 0.269-0.293 | ok |
| higgs | 1 | 0.513-0.544 | 0.460-0.600 | 0.511-0.543 | 0.475-0.580 | 0.512-0.548 | ok |
| jannis | 3 | 0.451-0.469 | 0.410-0.530 | 0.452-0.482 | 0.385-0.500 | 0.436-0.485 | ok |
| adult | >50K | 0.222-0.256 | 0.175-0.285 | 0.220-0.247 | 0.210-0.275 | 0.228-0.275 | ok |
| electricity | UP | 0.406-0.441 | 0.360-0.485 | 0.403-0.439 | 0.365-0.515 | 0.403-0.432 | ok |
| bank-marketing | 2 | 0.107-0.123 | 0.075-0.145 | 0.106-0.129 | 0.085-0.150 | 0.102-0.129 | ok |

## Recommendation (Claude proposes; the researcher decides)

- Primary (6): covertype, MiniBooNE, higgs, jannis, adult, electricity.
- Spare: bank-marketing (11.7% positives: a 200-row validation set holds about 23 positives, so accuracy deltas are coarse; V12 (call duration) is known only after the outcome; smallest dataset).

## Decisions pending

- V': on in this run (default on; `--no-v-prime` turns it off and returns its 2,000 rows to the test pool).
- covertype: used type2_vs_rest; default type2_vs_rest (REUSE comparability, all rows, 49/51 balance); alternatives top2, multiclass.
- jannis: used majority_vs_rest; default majority_vs_rest (same construction as covertype, all rows, 46/54 balance); alternatives top2, top3 (a real 3-class task for definition 1), multiclass.

## Caveats

- covertype: 7 classes in the source; binarised as type 2 vs rest to match REUSE's Covertype protocol; 44 of 54 features are one-hot wilderness/soil indicators.
- MiniBooNE: source file is ordered (all signal rows first), so draws shuffle; 468 rows hold the value -999.
- higgs: PLAN names 'Higgs (OpenML v1)': v1 (id 4532) has the same 98,050 rows but a numeric class column; v2 (id 23512, pinned) is the same data with the class fixed to nominal (OpenML description of 23512); one row has 9 missing values.
- jannis: 4 classes in the source; binarised (default majority vs rest); anonymised features (V1-V54) from the ChaLearn AutoML challenge.
- adult: missing values in workclass, occupation and native-country (6,465 cells in 3,620 rows).
- electricity: ELEC2 is a time series (30-minute periods, May 1996 - Dec 1998) with a normalised date feature; random draws ignore time order; the file is min-max normalised and its missing values were already imputed (Weka Normalize and ReplaceMissingValues, named in its @relation line).
- bank-marketing: 11.7% positives; V12 is the last call's duration, which is only known once the call has happened; minority share 11.7%; 1 rows hold the value -999.

## What this check does not show

- Headroom: nothing here measures how far a starter is from a strong model on these draws, so it does not show that a loop can climb on every dataset.
- Label noise beyond exact feature-duplicates with conflicting labels.
- That a finite test pool equals the population: the truth for real data is the test pool of each draw.
- Gate behaviour of any kind; no model was trained.
