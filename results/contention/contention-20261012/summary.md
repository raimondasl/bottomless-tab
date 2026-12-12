# Claude's own load during pilot-luna-20261010: overlap with the attempts and their time-outs (`contention-20261012`)

Exploratory: not pre-registered, written after a first look at the same records. While the restarted luna pilot ran, Claude's own commands (the main session and its helper agents running pytest, Python scripts and `uv run`) used the same 4-core N100. This compares the pilot's attempts whose container phase overlapped those commands for at least half its length (*busy*) with the rest (*quiet*), within the same loop and the same third of the loop's attempts, so that loops growing heavier as they go do not drive the comparison. Every number here comes from `analysis/pilot_contention.py` run on the committed `intervals.jsonl` and the pilot's raw records.

**Predict time-outs.** 64/115 (55.7%) of busy attempts against 216/1953 (11.1%) of quiet ones (raw, confounded by loop phase). Within loop and loop third (Mantel-Haenszel), the odds ratio is 20.55 (95% interval 10.71 to 39.44, Robins-Breslow-Greenland; 10.09 to 57.41, bootstrap over loops) and the risk difference +43.2 pp (+34.6 to +51.9 pp, Sato; +27.5 to +54.2 pp, bootstrap). Among busy attempts whose stratum has quiet attempts, 49.1 of the 64 time-outs are in excess of the stratum's quiet rate (95% interval 41.8 to 56.4, Wald, too narrow when strata are sparse: see section 4; 25.4 to 74.4, bootstrap).

## 1. Inputs and definitions

- **Transcripts**: 206 files (277,008,997 bytes; the main session and its agents, listed with SHA256 in meta.json), covering 2026-10-09T22:00:00.000+00:00 to 2026-10-12T18:08:34.882+00:00.
- **Intervals**: 432 (`intervals.jsonl`, SHA256 `43831509672864d9`), 416 of them within the analysed attempts' span (67.1 h): main/docker 1, main/poll 8, main/pytest 6, main/script 50, subagent/pytest 75, subagent/script 276; 13 background runs, 0 with a capped end. Claude's commands ran for 4.1 h of that span (union of the intervals). Excluded calls: detached launch 4, pilot 4, denied 0 (counting only calls that ended at or after --since 2026-10-09T22:00:00.000+00:00; 7573 calls of any kind ended before it).
- **Polls** (intervals of kind poll: the command's only compute is `bottomless.detach` other than start, `harness.runner` other than run and budget, or `<module> status`) count, as the approved rule says. The reading *busy, polls left out* is not in the approved design: it is shown for the researcher's decision only. Busy attempts that are busy only because of polls: 8 of 115.
- **Attempts**: 2071 with a >= 1 committed by the transcripts' end; 2068 analysed in 22 loops; left out: no container (the reply failed before training) 3.
- **Container phase** (approximate): [created_utc + api_seconds + slot_wait_seconds, committed_utc]; it assumes the API call and the slot wait came first, back to back, and it includes host scoring and bookkeeping. api_seconds is the usable reply's own send time only, so for an attempt with more than one try, or with HTTP retries or backoff, the phase starts too early and includes API waiting (analysed attempts with tries > 1: 47; HTTP retries and backoff within a try are not counted here).
- **Busy**: Claude's commands covered >= 50% of the container phase; *any overlap* (> 0 s) is a sensitivity reading. **Strata**: loop x attempt-index tercile (each loop's analysed attempts cut into thirds by order of a). Each outcome is over all analysed attempts.
- Busy attempts that would be quiet without the capped intervals: 0 of 115.
- **Confidence intervals**: 95%; the bootstrap resamples loops with replacement within each n_val (2,000 replicates, seed 20261012; percentile intervals; replicates where an estimate is undefined, 0/0, are counted and left out; an infinite odds ratio is kept, ranked above every finite one, and counted).

## 2. Busy against quiet: raw rates

| outcome | exposure | busy | quiet |
|---|---|---|---|
| predict time-out | busy (overlap >= 50%) | 64/115 (55.7%) | 216/1953 (11.1%) |
| predict time-out | any overlap (> 0 s) | 137/269 (50.9%) | 143/1799 (7.9%) |
| predict time-out | busy, polls left out (not approved) | 57/107 (53.3%) | 223/1961 (11.4%) |
| train time-out | busy (overlap >= 50%) | 4/115 (3.5%) | 11/1953 (0.6%) |
| train time-out | any overlap (> 0 s) | 7/269 (2.6%) | 8/1799 (0.4%) |
| train time-out | busy, polls left out (not approved) | 3/107 (2.8%) | 12/1961 (0.6%) |
| any failure | busy (overlap >= 50%) | 70/115 (60.9%) | 270/1953 (13.8%) |
| any failure | any overlap (> 0 s) | 146/269 (54.3%) | 194/1799 (10.8%) |
| any failure | busy, polls left out (not approved) | 62/107 (57.9%) | 278/1961 (14.2%) |

## 3. Within loop and loop third (Mantel-Haenszel)

| outcome | exposure | strata (with both) | odds ratio (95%, RBG) | bootstrap 95% | risk difference (95%, Sato) | bootstrap 95% |
|---|---|---|---|---|---|---|
| predict time-out | busy (overlap >= 50%) | 66 (30) | 20.55 (10.71 to 39.44) | 10.09 to 57.41 | +43.2 pp (+34.6 to +51.9 pp) | +27.5 to +54.2 pp |
| predict time-out | any overlap (> 0 s) | 66 (43) | 12.08 (7.87 to 18.54) | 6.45 to 21.82 | +40.3 pp (+34.0 to +46.7 pp) | +27.0 to +49.6 pp |
| predict time-out | busy, polls left out (not approved) | 66 (23) | 17.98 (9.19 to 35.19) | 8.21 to 50.80 | +40.4 pp (+31.3 to +49.4 pp) | +22.8 to +52.0 pp |
| train time-out | busy (overlap >= 50%) | 66 (30) | 20.23 (2.81 to 145.69) | 14.67 to inf (200 undefined; 486 infinite) | +3.2 pp (-0.1 to +6.6 pp) | +0.0 to +7.4 pp |
| train time-out | any overlap (> 0 s) | 66 (43) | inf (n/a) | inf to inf (200 undefined; 1800 infinite) | +2.9 pp (+0.9 to +5.0 pp) | +0.0 to +6.8 pp |
| train time-out | busy, polls left out (not approved) | 66 (23) | 14.67 (1.76 to 121.94) | 14.67 to 14.67 (686 undefined) | +2.5 pp (-0.6 to +5.6 pp) | +0.0 to +6.9 pp |
| any failure | busy (overlap >= 50%) | 66 (30) | 13.01 (7.62 to 22.21) | 6.67 to 23.37 | +45.2 pp (+36.4 to +54.0 pp) | +28.5 to +56.7 pp |
| any failure | any overlap (> 0 s) | 66 (43) | 8.77 (6.08 to 12.66) | 4.54 to 15.50 | +41.1 pp (+34.6 to +47.6 pp) | +26.5 to +51.5 pp |
| any failure | busy, polls left out (not approved) | 66 (23) | 11.17 (6.45 to 19.33) | 4.98 to 20.81 | +41.6 pp (+32.3 to +50.9 pp) | +22.7 to +54.3 pp |

An odds ratio is n/a when no stratum has both a busy event with a quiet non-event and the reverse, and inf when only the first occurs.

## 4. Excess events among busy attempts

Observed events among busy attempts minus those expected at their stratum's quiet rate, over strata with quiet attempts; busy attempts in strata without quiet ones have no reference and are left out (second-last column).

| outcome | exposure | busy events | expected at the quiet rate | excess (95%, Wald) | bootstrap 95% | busy attempts without a reference (events) | strata with a busy rate of 0 or 1 |
|---|---|---|---|---|---|---|---|
| predict time-out | busy (overlap >= 50%) | 64 | 14.9 | 49.1 (41.8 to 56.4) | 25.4 to 74.4 | 0 (0) | 21 of 30 |
| predict time-out | any overlap (> 0 s) | 137 | 30.3 | 106.7 (92.4 to 121.0) | 50.6 to 169.3 | 0 (0) | 26 of 43 |
| predict time-out | busy, polls left out (not approved) | 57 | 14.0 | 43.0 (35.7 to 50.3) | 18.8 to 69.1 | 0 (0) | 14 of 23 |
| train time-out | busy (overlap >= 50%) | 4 | 0.4 | 3.6 (0.9 to 6.4) | 0.0 to 10.0 | 0 (0) | 29 of 30 |
| train time-out | any overlap (> 0 s) | 7 | 0.1 | 6.9 (3.3 to 10.5) | 0.0 to 18.8 | 0 (0) | 41 of 43 |
| train time-out | busy, polls left out (not approved) | 3 | 0.3 | 2.7 (0.0 to 5.4) | 0.0 to 8.2 | 0 (0) | 22 of 23 |
| any failure | busy (overlap >= 50%) | 70 | 18.7 | 51.3 (44.0 to 58.7) | 26.0 to 80.7 | 0 (0) | 20 of 30 |
| any failure | any overlap (> 0 s) | 146 | 37.9 | 108.1 (93.6 to 122.7) | 49.3 to 175.1 | 0 (0) | 25 of 43 |
| any failure | busy, polls left out (not approved) | 62 | 17.6 | 44.4 (37.1 to 51.8) | 18.8 to 74.4 | 0 (0) | 13 of 23 |

**With sparse strata the Wald interval is too narrow (anti-conservative): read the bootstrap interval.** Its variance plugs in each stratum's own busy rate, and with few busy attempts per stratum that rate is often exactly 0 or 1, so the stratum adds no busy variance (last column: such strata, of those with busy attempts and a reference); the quiet rate's term vanishes the same way when it is 0 or 1. The bootstrap over loops does not plug in these rates, but with few loops per n_val it is coarse too.

## 5. Predict time of valid proposals (secondary)

Within each stratum with busy and quiet valid proposals, the busy median predict time over the quiet median; the raw medians are confounded by loop phase.

| exposure | strata compared | median ratio | IQR | bootstrap 95% | valid busy / quiet | raw medians busy / quiet (s) |
|---|---|---|---|---|---|---|
| busy (overlap >= 50%) | 15 | 1.05 | 0.77 to 1.37 | 0.77 to 1.22 | 45 / 1683 | 158.4 / 216.9 |
| any overlap (> 0 s) | 30 | 1.17 | 0.98 to 1.35 | 1.03 to 1.24 | 123 / 1605 | 214.0 / 216.5 |
| busy, polls left out (not approved) | 15 | 1.05 | 0.77 to 1.37 | 0.77 to 1.22 | 45 / 1683 | 158.4 / 216.9 |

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
| pool-003-d1-n2000 | 2000 | running | 24 (24) | 1 | 0.04 | 0/1 | 1/23 | 0/1 | 0/23 | 24 (24) | 1 | 1/23 |
| pool-003-d1-n20000 | 20000 | running | 8 (8) | 0 | 0.00 | 0/0 | 0/8 | 0/0 | 0/8 | 8 (8) | 0 | 0/8 |
| pool-004-d0-n2000 | 2000 | done | 109 (109) | 1 | 0.01 | 1/1 | 5/108 | 0/1 | 0/108 | 109 (109) | 1 | 0/100 |
| pool-006-d0-n2000 | 2000 | done | 120 (119) | 1 | 0.01 | 0/1 | 9/118 | 1/1 | 3/118 | 120 (119) | 1 | 0/100 |
| pool-007-d0-n20000 | 20000 | done | 112 (112) | 7 | 0.06 | 0/7 | 10/105 | 0/7 | 0/105 | 112 (112) | 7 | 6/100 |
| pool-008-d0-n2000 | 2000 | done | 115 (115) | 1 | 0.01 | 1/1 | 13/114 | 0/1 | 0/114 | 115 (115) | 1 | 0/100 |
| pool-009-d0-n2000 | 2000 | running | 43 (43) | 0 | 0.00 | 0/0 | 10/43 | 0/0 | 0/43 | 43 (43) | 0 | 0/33 |
| pool-010-d0-n2000 | 2000 | running | 33 (33) | 1 | 0.03 | 1/1 | 7/32 | 0/1 | 0/32 | 33 (33) | 1 | 0/25 |
| pool-013-d0-n2000 | 2000 | running | 26 (26) | 0 | 0.00 | 0/0 | 1/26 | 0/0 | 0/26 | 26 (26) | 0 | 0/24 |
| pool-029-d0-n200 | 200 | done | 106 (106) | 9 | 0.08 | 1/9 | 4/97 | 0/9 | 0/97 | 106 (106) | 9 | 8/100 |
| pool-035-d0-n2000 | 2000 | running | 26 (26) | 1 | 0.04 | 1/1 | 8/25 | 0/1 | 0/25 | 26 (26) | 1 | 0/15 |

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
| 2026-10-12 18:00 | 4 | 0 | 0 | 0 | 0.8 |

## 8. What this does not show

- **CPU use itself.** The intervals mark when Claude's commands ran, not how much CPU they used: one test file and a full suite count alike per second, and a command's load is not constant over its interval.
- **Exact ends of background runs.** 1 of the 432 intervals end at a cap (30 minutes after the start of a background run with no completion notice, or a foreground call's own time limit when no result was logged), so their true length may be shorter or longer. Starts and ends are when the call and its result were logged, so the permission check and queueing are inside an interval.
- **Load outside the intervals.** Detached jobs (`bottomless.detach start`, which also ran other measured runs), Monitor watchers, other programs on the machine and the researcher's own use are not counted; the pilot's own other containers running at the same time are not separated either. Polling loops are counted for their whole length although they mostly sleep (see the polls-left-out reading).
- **The container phase is approximate**: it assumes the API call and the slot wait came first, back to back, and includes host scoring and bookkeeping. For attempts with more than one try, or with HTTP retries or backoff, it starts too early and includes API waiting.
- **The exposure window depends on the outcome.** A predict time-out runs to its limit and then skips the purity check and stage B, so a time-out's container phase differs in length and content from a valid attempt's, and busy and any overlap are measured over that same phase. The exposure is therefore not fixed before the outcome; the any-overlap reading is the most affected, since a longer phase is more likely to touch some interval, which biases it toward an association.
- **Memory pressure.** There is no committed memory log for the pilot, so memory pressure from the same commands is not separated from CPU contention.
- **Loop phase is controlled coarsely** (thirds of each loop's attempts): drift within a third and conditions shared across loops at the same time (hour of day, API latency) are not controlled, so the estimates are associations, not a measured causal effect.
- **Strata with only busy or only quiet attempts carry no weight**; their busy attempts have no quiet reference and are left out of the excess.
- **The Wald interval of the excess is anti-conservative** with sparse strata (see section 4).
