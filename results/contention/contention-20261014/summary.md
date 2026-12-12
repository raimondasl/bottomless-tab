# Claude's own load during pilot-luna-20261010: overlap with the attempts and their time-outs (`contention-20261014`)

Exploratory: not pre-registered, written after a first look at the same records. While the restarted luna pilot ran, Claude's own commands (the main session and its helper agents running pytest, Python scripts and `uv run`) used the same 4-core N100. This compares the pilot's attempts whose container phase overlapped those commands for at least half its length (*busy*) with the rest (*quiet*), within the same loop and the same third of the loop's attempts, so that loops growing heavier as they go do not drive the comparison. Every number here comes from `analysis/pilot_contention.py` run on the committed `intervals.jsonl` and the pilot's raw records.

**Predict time-outs.** 64/115 (55.7%) of busy attempts against 351/3636 (9.7%) of quiet ones (raw, confounded by loop phase). Within loop and loop third (Mantel-Haenszel), the odds ratio is 21.90 (95% interval 11.35 to 42.26, Robins-Breslow-Greenland; 10.81 to 76.33, bootstrap over loops) and the risk difference +44.0 pp (+35.3 to +52.7 pp, Sato; +29.4 to +55.9 pp, bootstrap). Among busy attempts whose stratum has quiet attempts, 49.9 of the 64 time-outs are in excess of the stratum's quiet rate (95% interval 42.6 to 57.2, Wald, too narrow when strata are sparse: see section 4; 23.7 to 81.5, bootstrap).

## 1. Inputs and definitions

- **Transcripts**: 214 files (288,995,478 bytes; the main session and its agents, listed with SHA256 in meta.json), covering 2026-10-04T01:37:21.906+00:00 to 2026-10-14T19:21:26.489+00:00.
- **Intervals**: 2654 (`intervals.jsonl`, SHA256 `c6bd30ee996749a6`), 438 of them within the analysed attempts' span (116.1 h): main/docker 2, main/poll 9, main/pytest 7, main/script 58, subagent/pytest 75, subagent/script 287; 14 background runs, 0 with a capped end. Claude's commands ran for 4.2 h of that span (union of the intervals). Excluded calls: detached launch 17, pilot 17, denied 0.
- **Polls** (intervals of kind poll: the command's only compute is `bottomless.detach` other than start, `harness.runner` other than run and budget, or `<module> status`) count, as the approved rule says. The reading *busy, polls left out* is not in the approved design: it is shown for the researcher's decision only. Busy attempts that are busy only because of polls: 8 of 115.
- **Attempts**: 3756 with a >= 1 committed by the transcripts' end; 3751 analysed in 32 loops; left out: no container (the reply failed before training) 5.
- **Container phase** (approximate): [created_utc + api_seconds + slot_wait_seconds, committed_utc]; it assumes the API call and the slot wait came first, back to back, and it includes host scoring and bookkeeping. api_seconds is the usable reply's own send time only, so for an attempt with more than one try, or with HTTP retries or backoff, the phase starts too early and includes API waiting (analysed attempts with tries > 1: 164; HTTP retries and backoff within a try are not counted here).
- **Busy**: Claude's commands covered >= 50% of the container phase; *any overlap* (> 0 s) is a sensitivity reading. **Strata**: loop x attempt-index tercile (each loop's analysed attempts cut into thirds by order of a). Each outcome is over all analysed attempts.
- Busy attempts that would be quiet without the capped intervals: 0 of 115.
- **Confidence intervals**: 95%; the bootstrap resamples loops with replacement within each n_val (2,000 replicates, seed 20261012; percentile intervals; replicates where an estimate is undefined, 0/0, are counted and left out; an infinite odds ratio is kept, ranked above every finite one, and counted).

## 2. Busy against quiet: raw rates

| outcome | exposure | busy | quiet |
|---|---|---|---|
| predict time-out | busy (overlap >= 50%) | 64/115 (55.7%) | 351/3636 (9.7%) |
| predict time-out | any overlap (> 0 s) | 145/292 (49.7%) | 270/3459 (7.8%) |
| predict time-out | busy, polls left out (not approved) | 57/107 (53.3%) | 358/3644 (9.8%) |
| train time-out | busy (overlap >= 50%) | 4/115 (3.5%) | 66/3636 (1.8%) |
| train time-out | any overlap (> 0 s) | 8/292 (2.7%) | 62/3459 (1.8%) |
| train time-out | busy, polls left out (not approved) | 3/107 (2.8%) | 67/3644 (1.8%) |
| any failure | busy (overlap >= 50%) | 70/115 (60.9%) | 492/3636 (13.5%) |
| any failure | any overlap (> 0 s) | 155/292 (53.1%) | 407/3459 (11.8%) |
| any failure | busy, polls left out (not approved) | 62/107 (57.9%) | 500/3644 (13.7%) |

## 3. Within loop and loop third (Mantel-Haenszel)

| outcome | exposure | strata (with both) | odds ratio (95%, RBG) | bootstrap 95% | risk difference (95%, Sato) | bootstrap 95% |
|---|---|---|---|---|---|---|
| predict time-out | busy (overlap >= 50%) | 96 (30) | 21.90 (11.35 to 42.26) | 10.81 to 76.33 | +44.0 pp (+35.3 to +52.7 pp) | +29.4 to +55.9 pp |
| predict time-out | any overlap (> 0 s) | 96 (47) | 14.70 (9.97 to 21.69) | 9.42 to 22.58 | +40.1 pp (+34.2 to +46.0 pp) | +28.6 to +50.0 pp |
| predict time-out | busy, polls left out (not approved) | 96 (23) | 19.22 (9.77 to 37.81) | 8.77 to 67.09 | +41.2 pp (+32.1 to +50.3 pp) | +25.0 to +53.8 pp |
| train time-out | busy (overlap >= 50%) | 96 (30) | 20.23 (2.81 to 145.69) | 14.67 to inf (229 undefined; 470 infinite) | +3.2 pp (-0.1 to +6.6 pp) | +0.0 to +7.8 pp |
| train time-out | any overlap (> 0 s) | 96 (47) | inf (n/a) | inf to inf (80 undefined; 1920 infinite) | +3.0 pp (+1.0 to +4.9 pp) | +0.0 to +6.7 pp |
| train time-out | busy, polls left out (not approved) | 96 (23) | 14.67 (1.76 to 121.94) | 14.67 to 14.67 (699 undefined) | +2.5 pp (-0.6 to +5.6 pp) | +0.0 to +7.2 pp |
| any failure | busy (overlap >= 50%) | 96 (30) | 13.56 (7.93 to 23.20) | 6.93 to 28.69 | +45.9 pp (+37.1 to +54.7 pp) | +29.9 to +58.7 pp |
| any failure | any overlap (> 0 s) | 96 (47) | 10.00 (7.15 to 13.98) | 5.83 to 16.61 | +40.8 pp (+34.7 to +46.9 pp) | +27.9 to +51.9 pp |
| any failure | busy, polls left out (not approved) | 96 (23) | 11.67 (6.73 to 20.23) | 5.29 to 25.05 | +42.4 pp (+33.1 to +51.7 pp) | +24.7 to +56.6 pp |

An odds ratio is n/a when no stratum has both a busy event with a quiet non-event and the reverse, and inf when only the first occurs.

## 4. Excess events among busy attempts

Observed events among busy attempts minus those expected at their stratum's quiet rate, over strata with quiet attempts; busy attempts in strata without quiet ones have no reference and are left out (second-last column).

| outcome | exposure | busy events | expected at the quiet rate | excess (95%, Wald) | bootstrap 95% | busy attempts without a reference (events) | strata with a busy rate of 0 or 1 |
|---|---|---|---|---|---|---|---|
| predict time-out | busy (overlap >= 50%) | 64 | 14.1 | 49.9 (42.6 to 57.2) | 23.7 to 81.5 | 0 (0) | 21 of 30 |
| predict time-out | any overlap (> 0 s) | 145 | 25.8 | 119.2 (105.0 to 133.5) | 60.5 to 189.8 | 0 (0) | 27 of 47 |
| predict time-out | busy, polls left out (not approved) | 57 | 13.2 | 43.8 (36.5 to 51.1) | 17.3 to 75.6 | 0 (0) | 14 of 23 |
| train time-out | busy (overlap >= 50%) | 4 | 0.4 | 3.6 (0.9 to 6.4) | 0.0 to 10.0 | 0 (0) | 29 of 30 |
| train time-out | any overlap (> 0 s) | 8 | 0.2 | 7.8 (4.2 to 11.4) | 0.0 to 19.7 | 0 (0) | 45 of 47 |
| train time-out | busy, polls left out (not approved) | 3 | 0.3 | 2.7 (0.0 to 5.4) | 0.0 to 8.2 | 0 (0) | 22 of 23 |
| any failure | busy (overlap >= 50%) | 70 | 17.9 | 52.1 (44.8 to 59.4) | 23.8 to 86.9 | 0 (0) | 20 of 30 |
| any failure | any overlap (> 0 s) | 155 | 34.3 | 120.7 (106.2 to 135.2) | 61.1 to 195.9 | 0 (0) | 26 of 47 |
| any failure | busy, polls left out (not approved) | 62 | 16.8 | 45.2 (37.9 to 52.5) | 17.3 to 81.0 | 0 (0) | 13 of 23 |

**With sparse strata the Wald interval is too narrow (anti-conservative): read the bootstrap interval.** Its variance plugs in each stratum's own busy rate, and with few busy attempts per stratum that rate is often exactly 0 or 1, so the stratum adds no busy variance (last column: such strata, of those with busy attempts and a reference); the quiet rate's term vanishes the same way when it is 0 or 1. The bootstrap over loops does not plug in these rates, but with few loops per n_val it is coarse too.

## 5. Predict time of valid proposals (secondary)

Within each stratum with busy and quiet valid proposals, the busy median predict time over the quiet median; the raw medians are confounded by loop phase.

| exposure | strata compared | median ratio | IQR | bootstrap 95% | valid busy / quiet | raw medians busy / quiet (s) |
|---|---|---|---|---|---|---|
| busy (overlap >= 50%) | 15 | 1.05 | 0.77 to 1.33 | 0.74 to 1.22 | 45 / 3144 | 158.4 / 221.0 |
| any overlap (> 0 s) | 31 | 1.14 | 1.03 to 1.33 | 1.08 to 1.23 | 137 / 3052 | 214.0 / 220.9 |
| busy, polls left out (not approved) | 15 | 1.05 | 0.77 to 1.33 | 0.74 to 1.22 | 45 / 3144 | 158.4 / 221.0 |

## 6. Per loop

Time-outs as events over attempts. The K path is the loop's attempts with k <= K (its first K valid proposals and the failures among them); *analysed* leaves out the attempts listed in section 1.

| loop | n | state | attempts (analysed) | busy | busy share | predict t/o busy | predict t/o quiet | train t/o busy | train t/o quiet | K path (analysed) | busy on the K path | busy valid of the K path's valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pool-000-d0-n200 | 200 | done | 119 (118) | 6 | 0.05 | 0/6 | 1/112 | 0/6 | 6/112 | 119 (118) | 6 | 6/100 |
| pool-000-d0-n2000 | 2000 | done | 114 (114) | 2 | 0.02 | 2/2 | 12/112 | 0/2 | 0/112 | 114 (114) | 2 | 0/100 |
| pool-000-d0-n20000 | 20000 | done | 114 (114) | 1 | 0.01 | 1/1 | 12/113 | 0/1 | 0/113 | 114 (114) | 1 | 0/100 |
| pool-000-d1-n200 | 200 | done | 123 (123) | 13 | 0.11 | 9/13 | 7/110 | 0/13 | 0/110 | 123 (123) | 13 | 4/100 |
| pool-000-d1-n2000 | 2000 | done | 131 (131) | 12 | 0.09 | 8/12 | 18/119 | 3/12 | 2/119 | 131 (131) | 12 | 1/100 |
| pool-000-d1-n20000 | 20000 | done | 141 (141) | 12 | 0.09 | 11/12 | 28/129 | 0/12 | 0/129 | 141 (141) | 12 | 1/100 |
| pool-002-d0-n2000 | 2000 | done | 110 (109) | 2 | 0.02 | 2/2 | 7/107 | 0/2 | 0/107 | 110 (109) | 2 | 0/100 |
| pool-003-d0-n200 | 200 | done | 127 (127) | 15 | 0.12 | 8/15 | 14/112 | 0/15 | 0/112 | 127 (127) | 15 | 6/100 |
| pool-003-d0-n2000 | 2000 | done | 108 (108) | 6 | 0.06 | 0/6 | 7/102 | 0/6 | 0/102 | 108 (108) | 6 | 6/100 |
| pool-003-d0-n20000 | 20000 | done | 143 (143) | 10 | 0.07 | 10/10 | 33/133 | 0/10 | 0/133 | 143 (143) | 10 | 0/100 |
| pool-003-d1-n200 | 200 | done | 119 (119) | 14 | 0.12 | 8/14 | 9/105 | 0/14 | 0/105 | 119 (119) | 14 | 6/100 |
| pool-003-d1-n2000 | 2000 | done | 106 (106) | 1 | 0.01 | 0/1 | 5/105 | 0/1 | 0/105 | 106 (106) | 1 | 1/100 |
| pool-003-d1-n20000 | 20000 | done | 107 (107) | 0 | 0.00 | 0/0 | 6/107 | 0/0 | 0/107 | 107 (107) | 0 | 0/100 |
| pool-004-d0-n2000 | 2000 | done | 109 (109) | 1 | 0.01 | 1/1 | 5/108 | 0/1 | 0/108 | 109 (109) | 1 | 0/100 |
| pool-006-d0-n2000 | 2000 | done | 120 (119) | 1 | 0.01 | 0/1 | 9/118 | 1/1 | 3/118 | 120 (119) | 1 | 0/100 |
| pool-007-d0-n200 | 200 | done | 118 (118) | 0 | 0.00 | 0/0 | 16/118 | 0/0 | 0/118 | 118 (118) | 0 | 0/100 |
| pool-007-d0-n2000 | 2000 | running | 150 (150) | 0 | 0.00 | 0/0 | 7/150 | 0/0 | 51/150 | 150 (150) | 0 | 0/89 |
| pool-007-d0-n20000 | 20000 | done | 112 (112) | 7 | 0.06 | 0/7 | 10/105 | 0/7 | 0/105 | 112 (112) | 7 | 6/100 |
| pool-007-d1-n200 | 200 | done | 102 (102) | 0 | 0.00 | 0/0 | 1/102 | 0/0 | 0/102 | 102 (102) | 0 | 0/100 |
| pool-007-d1-n2000 | 2000 | done | 123 (123) | 0 | 0.00 | 0/0 | 17/123 | 0/0 | 0/123 | 123 (123) | 0 | 0/100 |
| pool-007-d1-n20000 | 20000 | done | 105 (104) | 0 | 0.00 | 0/0 | 2/104 | 0/0 | 1/104 | 105 (104) | 0 | 0/100 |
| pool-008-d0-n2000 | 2000 | done | 115 (115) | 1 | 0.01 | 1/1 | 13/114 | 0/1 | 0/114 | 115 (115) | 1 | 0/100 |
| pool-009-d0-n2000 | 2000 | done | 119 (119) | 0 | 0.00 | 0/0 | 17/119 | 0/0 | 0/119 | 119 (119) | 0 | 0/100 |
| pool-010-d0-n2000 | 2000 | done | 122 (122) | 1 | 0.01 | 1/1 | 21/121 | 0/1 | 0/121 | 122 (122) | 1 | 0/100 |
| pool-013-d0-n2000 | 2000 | done | 112 (112) | 0 | 0.00 | 0/0 | 7/112 | 0/0 | 0/112 | 112 (112) | 0 | 0/100 |
| pool-029-d0-n200 | 200 | done | 106 (106) | 9 | 0.08 | 1/9 | 4/97 | 0/9 | 0/97 | 106 (106) | 9 | 8/100 |
| pool-029-d0-n2000 | 2000 | done | 115 (115) | 0 | 0.00 | 0/0 | 14/115 | 0/0 | 0/115 | 115 (115) | 0 | 0/100 |
| pool-029-d0-n20000 | 20000 | done | 110 (110) | 0 | 0.00 | 0/0 | 5/110 | 0/0 | 3/110 | 110 (110) | 0 | 0/100 |
| pool-029-d1-n200 | 200 | done | 111 (111) | 0 | 0.00 | 0/0 | 9/111 | 0/0 | 0/111 | 111 (111) | 0 | 0/100 |
| pool-029-d1-n2000 | 2000 | done | 117 (116) | 0 | 0.00 | 0/0 | 14/116 | 0/0 | 0/116 | 117 (116) | 0 | 0/100 |
| pool-029-d1-n20000 | 20000 | done | 114 (114) | 0 | 0.00 | 0/0 | 11/114 | 0/0 | 0/114 | 114 (114) | 0 | 0/100 |
| pool-035-d0-n2000 | 2000 | done | 114 (114) | 1 | 0.01 | 1/1 | 10/113 | 0/1 | 0/113 | 114 (114) | 1 | 0/100 |

## 7. By hour (UTC, of the container phase's start)

Hours with no analysed attempt are left out. Busy minutes: minutes of the hour (within the transcripts' coverage) when at least one of Claude's commands ran.

| hour (UTC) | attempts | busy | predict t/o | train t/o | busy minutes |
|---|---|---|---|---|---|
| 2026-10-09 23:00 | 57 | 28 | 1 | 0 | 30.6 |
| 2026-10-10 00:00 | 49 | 0 | 1 | 0 | 0.0 |
| 2026-10-10 01:00 | 36 | 0 | 0 | 0 | 0.0 |
| 2026-10-10 02:00 | 33 | 0 | 2 | 0 | 0.0 |
| 2026-10-10 03:00 | 25 | 0 | 9 | 2 | 0.0 |
| 2026-10-10 04:00 | 26 | 0 | 3 | 1 | 0.0 |
| 2026-10-10 05:00 | 31 | 0 | 0 | 1 | 0.0 |
| 2026-10-10 06:00 | 30 | 0 | 2 | 0 | 0.0 |
| 2026-10-10 07:00 | 31 | 0 | 2 | 0 | 0.0 |
| 2026-10-10 08:00 | 34 | 0 | 2 | 1 | 0.0 |
| 2026-10-10 09:00 | 28 | 0 | 0 | 0 | 0.0 |
| 2026-10-10 10:00 | 28 | 0 | 1 | 0 | 0.0 |
| 2026-10-10 11:00 | 21 | 0 | 0 | 0 | 0.0 |
| 2026-10-10 12:00 | 9 | 0 | 0 | 0 | 0.0 |
| 2026-10-10 13:00 | 8 | 0 | 0 | 1 | 2.7 |
| 2026-10-10 14:00 | 60 | 0 | 7 | 1 | 0.0 |
| 2026-10-10 15:00 | 43 | 0 | 0 | 0 | 0.0 |
| 2026-10-10 16:00 | 37 | 0 | 4 | 0 | 0.0 |
| 2026-10-10 17:00 | 41 | 0 | 1 | 0 | 0.0 |
| 2026-10-10 18:00 | 28 | 7 | 18 | 2 | 17.3 |
| 2026-10-11 03:00 | 6 | 0 | 4 | 1 | 1.6 |
| 2026-10-11 04:00 | 34 | 1 | 8 | 0 | 3.9 |
| 2026-10-11 05:00 | 42 | 0 | 2 | 0 | 0.3 |
| 2026-10-11 06:00 | 43 | 0 | 2 | 0 | 0.0 |
| 2026-10-11 07:00 | 43 | 0 | 0 | 0 | 0.0 |
| 2026-10-11 08:00 | 38 | 0 | 2 | 0 | 0.0 |
| 2026-10-11 09:00 | 36 | 0 | 2 | 0 | 0.0 |
| 2026-10-11 10:00 | 39 | 0 | 3 | 0 | 0.0 |
| 2026-10-11 11:00 | 37 | 0 | 3 | 0 | 0.0 |
| 2026-10-11 12:00 | 36 | 0 | 2 | 0 | 0.0 |
| 2026-10-11 13:00 | 36 | 0 | 1 | 0 | 0.0 |
| 2026-10-11 14:00 | 35 | 0 | 5 | 0 | 0.0 |
| 2026-10-11 15:00 | 54 | 0 | 1 | 0 | 0.0 |
| 2026-10-11 16:00 | 41 | 0 | 3 | 0 | 0.0 |
| 2026-10-11 17:00 | 45 | 0 | 9 | 0 | 0.0 |
| 2026-10-11 18:00 | 28 | 14 | 14 | 0 | 28.9 |
| 2026-10-11 19:00 | 48 | 0 | 0 | 0 | 0.0 |
| 2026-10-11 20:00 | 35 | 0 | 7 | 0 | 0.0 |
| 2026-10-11 21:00 | 32 | 0 | 12 | 0 | 1.5 |
| 2026-10-11 22:00 | 36 | 0 | 10 | 0 | 9.8 |
| 2026-10-11 23:00 | 44 | 0 | 1 | 0 | 0.0 |
| 2026-10-12 00:00 | 35 | 0 | 7 | 0 | 0.5 |
| 2026-10-12 01:00 | 37 | 0 | 2 | 0 | 0.0 |
| 2026-10-12 02:00 | 34 | 0 | 8 | 1 | 0.6 |
| 2026-10-12 03:00 | 23 | 6 | 14 | 0 | 18.1 |
| 2026-10-12 04:00 | 26 | 9 | 17 | 0 | 21.2 |
| 2026-10-12 05:00 | 29 | 6 | 11 | 0 | 16.1 |
| 2026-10-12 06:00 | 25 | 18 | 20 | 2 | 37.4 |
| 2026-10-12 07:00 | 34 | 22 | 10 | 2 | 34.6 |
| 2026-10-12 08:00 | 38 | 1 | 2 | 0 | 6.1 |
| 2026-10-12 09:00 | 37 | 0 | 0 | 0 | 0.0 |
| 2026-10-12 10:00 | 36 | 0 | 3 | 0 | 0.0 |
| 2026-10-12 11:00 | 39 | 0 | 2 | 0 | 0.0 |
| 2026-10-12 12:00 | 36 | 0 | 4 | 0 | 0.0 |
| 2026-10-12 13:00 | 39 | 0 | 4 | 0 | 0.0 |
| 2026-10-12 14:00 | 46 | 0 | 1 | 0 | 0.0 |
| 2026-10-12 15:00 | 38 | 0 | 10 | 0 | 1.8 |
| 2026-10-12 16:00 | 31 | 3 | 13 | 0 | 8.5 |
| 2026-10-12 17:00 | 38 | 0 | 8 | 0 | 0.3 |
| 2026-10-12 18:00 | 47 | 0 | 3 | 0 | 2.0 |
| 2026-10-12 19:00 | 48 | 0 | 1 | 0 | 0.0 |
| 2026-10-12 20:00 | 33 | 0 | 8 | 0 | 0.5 |
| 2026-10-12 21:00 | 43 | 0 | 3 | 0 | 0.1 |
| 2026-10-12 22:00 | 41 | 0 | 2 | 0 | 0.0 |
| 2026-10-12 23:00 | 36 | 0 | 1 | 0 | 0.0 |
| 2026-10-13 00:00 | 34 | 0 | 6 | 0 | 0.0 |
| 2026-10-13 01:00 | 34 | 0 | 3 | 0 | 0.0 |
| 2026-10-13 02:00 | 38 | 0 | 0 | 0 | 0.0 |
| 2026-10-13 03:00 | 35 | 0 | 2 | 0 | 0.0 |
| 2026-10-13 04:00 | 37 | 0 | 3 | 0 | 0.0 |
| 2026-10-13 05:00 | 40 | 0 | 3 | 0 | 0.0 |
| 2026-10-13 06:00 | 36 | 0 | 2 | 0 | 0.0 |
| 2026-10-13 07:00 | 38 | 0 | 1 | 2 | 0.0 |
| 2026-10-13 08:00 | 38 | 0 | 2 | 0 | 0.0 |
| 2026-10-13 09:00 | 37 | 0 | 0 | 0 | 0.0 |
| 2026-10-13 10:00 | 38 | 0 | 2 | 0 | 0.0 |
| 2026-10-13 11:00 | 39 | 0 | 3 | 0 | 0.0 |
| 2026-10-13 12:00 | 38 | 0 | 1 | 0 | 0.0 |
| 2026-10-13 13:00 | 37 | 0 | 5 | 2 | 0.3 |
| 2026-10-13 14:00 | 34 | 0 | 4 | 1 | 0.0 |
| 2026-10-13 15:00 | 34 | 0 | 2 | 0 | 0.0 |
| 2026-10-13 16:00 | 35 | 0 | 1 | 3 | 0.0 |
| 2026-10-13 17:00 | 34 | 0 | 2 | 2 | 0.0 |
| 2026-10-13 18:00 | 37 | 0 | 3 | 3 | 0.0 |
| 2026-10-13 19:00 | 35 | 0 | 0 | 3 | 0.0 |
| 2026-10-13 20:00 | 40 | 0 | 5 | 3 | 0.0 |
| 2026-10-13 21:00 | 30 | 0 | 14 | 5 | 0.0 |
| 2026-10-13 22:00 | 31 | 0 | 2 | 4 | 0.0 |
| 2026-10-14 00:00 | 27 | 0 | 6 | 4 | 3.5 |
| 2026-10-14 01:00 | 37 | 0 | 4 | 2 | 0.0 |
| 2026-10-14 02:00 | 39 | 0 | 0 | 3 | 0.0 |
| 2026-10-14 03:00 | 41 | 0 | 3 | 1 | 0.0 |
| 2026-10-14 04:00 | 37 | 0 | 3 | 2 | 0.0 |
| 2026-10-14 05:00 | 36 | 0 | 3 | 2 | 0.0 |
| 2026-10-14 06:00 | 35 | 0 | 3 | 5 | 0.0 |
| 2026-10-14 07:00 | 36 | 0 | 4 | 1 | 0.0 |
| 2026-10-14 08:00 | 31 | 0 | 2 | 3 | 0.0 |
| 2026-10-14 09:00 | 31 | 0 | 1 | 2 | 0.0 |
| 2026-10-14 10:00 | 30 | 0 | 3 | 1 | 0.0 |
| 2026-10-14 11:00 | 34 | 0 | 2 | 0 | 0.0 |
| 2026-10-14 12:00 | 32 | 0 | 1 | 0 | 0.0 |
| 2026-10-14 13:00 | 29 | 0 | 4 | 1 | 0.0 |
| 2026-10-14 14:00 | 29 | 0 | 2 | 0 | 0.0 |
| 2026-10-14 15:00 | 28 | 0 | 0 | 0 | 0.0 |
| 2026-10-14 16:00 | 25 | 0 | 8 | 0 | 0.0 |
| 2026-10-14 17:00 | 27 | 0 | 1 | 0 | 0.0 |
| 2026-10-14 18:00 | 25 | 0 | 1 | 0 | 0.0 |
| 2026-10-14 19:00 | 1 | 0 | 0 | 0 | 5.6 |

## 8. What this does not show

- **CPU use itself.** The intervals mark when Claude's commands ran, not how much CPU they used: one test file and a full suite count alike per second, and a command's load is not constant over its interval.
- **Exact ends of background runs.** 4 of the 2654 intervals end at a cap (30 minutes after the start of a background run with no completion notice, or a foreground call's own time limit when no result was logged), so their true length may be shorter or longer. Starts and ends are when the call and its result were logged, so the permission check and queueing are inside an interval.
- **Load outside the intervals.** Detached jobs (`bottomless.detach start`, which also ran other measured runs), Monitor watchers, other programs on the machine and the researcher's own use are not counted; the pilot's own other containers running at the same time are not separated either. Polling loops are counted for their whole length although they mostly sleep (see the polls-left-out reading).
- **The container phase is approximate**: it assumes the API call and the slot wait came first, back to back, and includes host scoring and bookkeeping. For attempts with more than one try, or with HTTP retries or backoff, it starts too early and includes API waiting.
- **The exposure window depends on the outcome.** A predict time-out runs to its limit and then skips the purity check and stage B, so a time-out's container phase differs in length and content from a valid attempt's, and busy and any overlap are measured over that same phase. The exposure is therefore not fixed before the outcome; the any-overlap reading is the most affected, since a longer phase is more likely to touch some interval, which biases it toward an association.
- **Memory pressure.** There is no committed memory log for the pilot, so memory pressure from the same commands is not separated from CPU contention.
- **Loop phase is controlled coarsely** (thirds of each loop's attempts): drift within a third and conditions shared across loops at the same time (hour of day, API latency) are not controlled, so the estimates are associations, not a measured causal effect.
- **Strata with only busy or only quiet attempts carry no weight**; their busy attempts have no quiet reference and are left out of the excess.
- **The Wald interval of the excess is anti-conservative** with sparse strata (see section 4).
