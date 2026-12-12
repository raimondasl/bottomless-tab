# Clock-reading count per arm (R29, B8): `m4-clock-scm-20261129`

- Role: descriptive; B8 (PREREG.md:1537); a lower bound (PREREG.md:496).
- Loop runs: `m2-f1-grid`, `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-f0f3`, `m2-f0f3-d89`, `m2-k300`, `m2-d2`, `m2-c5-f0f3`, `m2-c5-mixes`, `m3-second-proposer`, `m3-online-confirmation`; seed namespaces: `main`.
- Scan (PREREG section 7.4): `\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b` on each attempt's executed train.py.
- a lower bound: names built at run time are missed (PREREG section 5.4).
- Statistic: B8 (PREREG.md:1537): per arm (post_freeze.arm_of_spec) and machine (loop_summary.machine_of), every committed attempt after index 0 whose record holds code, valid or failed, scanned by section 7.4's regular expression on its own executed train.py (a host-evaluated control's on its recorded train.py); the clock-reading attempts and the attempts scanned, each split valid/failed, overall and in done loops only, with the reply failures (no code) and the loops beside them; a lower bound (PREREG.md:496).

| Arm [machine] | Loops | Done | No code | Scanned valid | Scanned failed | Scanned all | Clock valid | Clock failed | Clock all | Done loops: scanned valid / failed / all | Done loops: clock valid / failed / all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| F0/D1/K100/luna-flex [h285] | 120 | 120 | 4 | 12000 | 248 | 12248 | 2 | 0 | 2 | 12000 / 248 / 12248 | 2 / 0 / 2 |
| F1-fresh-seed/D1/K100/luna-flex [h285] | 120 | 120 | 32 | 11996 | 433 | 12429 | 1 | 0 | 1 | 11996 / 433 / 12429 | 1 / 0 / 1 |
| F1-train-cv/D1/K100/luna-flex [h285] | 120 | 120 | 11 | 12000 | 376 | 12376 | 1 | 0 | 1 | 12000 / 376 / 12376 | 1 / 0 / 1 |
| F1/D1/K100/c2 [h285] | 360 | 360 | 0 | 36000 | 0 | 36000 | 0 | 0 | 0 | 36000 / 0 / 36000 | 0 / 0 / 0 |
| F1/D1/K100/c3r [h285] | 360 | 360 | 0 | 36000 | 3294 | 39294 | 0 | 0 | 0 | 36000 / 3294 / 39294 | 0 / 0 / 0 |
| F1/D1/K100/c3t [h285] | 360 | 360 | 0 | 35988 | 1710 | 37698 | 0 | 0 | 0 | 35988 / 1710 / 37698 | 0 / 0 / 0 |
| F1/D1/K100/c5 [h285] | 360 | 360 | 0 | 36000 | 156 | 36156 | 0 | 0 | 0 | 36000 / 156 / 36156 | 0 / 0 / 0 |
| F1/D1/K100/c5-global [h285] | 12 | 12 | 0 | 1200 | 17 | 1217 | 0 | 0 | 0 | 1200 / 17 / 1217 | 0 / 0 / 0 |
| F1/D1/K100/c5-local [h285] | 12 | 12 | 0 | 1200 | 4 | 1204 | 0 | 0 | 0 | 1200 / 4 / 1204 | 0 / 0 / 0 |
| F1/D1/K100/glm-low [h285] | 60 | 60 | 559 | 6000 | 332 | 6332 | 1 | 0 | 1 | 6000 / 332 / 6332 | 1 / 0 / 1 |
| F1/D1/K100/luna-flex [h285] | 360 | 360 | 61 | 36000 | 1239 | 37239 | 5 | 0 | 5 | 36000 / 1239 / 37239 | 5 / 0 / 5 |
| F1/D1/K300/luna-flex [h285] | 24 | 24 | 47 | 7121 | 544 | 7665 | 0 | 0 | 0 | 7121 / 544 / 7665 | 0 / 0 / 0 |
| F1/D2/K100/luna-flex [h285] | 40 | 40 | 9 | 4000 | 174 | 4174 | 0 | 0 | 0 | 4000 / 174 / 4174 | 0 / 0 / 0 |
| F3/D1/K100/c5 [h285] | 120 | 120 | 0 | 12000 | 88 | 12088 | 0 | 0 | 0 | 12000 / 88 / 12088 | 0 / 0 / 0 |
| F3/D1/K100/luna-flex [h285] | 120 | 120 | 24 | 12000 | 428 | 12428 | 2 | 0 | 2 | 12000 / 428 / 12428 | 2 / 0 / 2 |

## Loops started in more than one run

- none

## Notes

- Claude's reading (post_freeze.clock_count): every committed attempt of the runs passed is counted, done loops or not, since B8 names attempts; the done-loops split gives section 9.5's convention beside it.
- the runs counted are the caller's (--loops-run); the M4 map's list is Claude's proposal: the run list's descriptive runs that are loop runs (decisions.md:8634-8638); whether the gated runs count as arms is Claude's reading, since B8 says 'per arm' without a run list.

## What this does not show

- The count is a lower bound: names built at run time are missed, and so are spellings Python reads as the same name (`time . time()`); a name in a comment or a string counts.
- It says how often code read the clock, not whether a result depended on machine speed.
