# Clock-reading count per arm (R29, B8): `m4-clock-real-20261129`

- Role: descriptive; B8 (PREREG.md:1537); a lower bound (PREREG.md:496).
- Loop runs: `m3-real-greedy`, `m3-real-online`; seed namespaces: `real`.
- Scan (PREREG section 7.4): `\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b` on each attempt's executed train.py.
- a lower bound: names built at run time are missed (PREREG section 5.4).
- Statistic: B8 (PREREG.md:1537): per arm (post_freeze.arm_of_spec) and machine (loop_summary.machine_of), every committed attempt after index 0 whose record holds code, valid or failed, scanned by section 7.4's regular expression on its own executed train.py (a host-evaluated control's on its recorded train.py); the clock-reading attempts and the attempts scanned, each split valid/failed, overall and in done loops only, with the reply failures (no code) and the loops beside them; a lower bound (PREREG.md:496).

| Arm [machine] | Loops | Done | No code | Scanned valid | Scanned failed | Scanned all | Clock valid | Clock failed | Clock all | Done loops: scanned valid / failed / all | Done loops: clock valid / failed / all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| F1-fresh-seed/D1/K100/luna-flex [h285] | 60 | 60 | 33 | 6000 | 240 | 6240 | 1 | 0 | 1 | 6000 / 240 / 6240 | 1 / 0 / 1 |
| F1-train-cv/D1/K100/luna-flex [h285] | 60 | 60 | 7 | 6000 | 239 | 6239 | 1 | 0 | 1 | 6000 / 239 / 6239 | 1 / 0 / 1 |
| F1/D1/K100/luna-flex [h285] | 120 | 120 | 44 | 12000 | 376 | 12376 | 2 | 0 | 2 | 12000 / 376 / 12376 | 2 / 0 / 2 |

## Loops started in more than one run

- none

## Notes

- Claude's reading (post_freeze.clock_count): every committed attempt of the runs passed is counted, done loops or not, since B8 names attempts; the done-loops split gives section 9.5's convention beside it.
- the runs counted are the caller's (--loops-run); the M4 map's list is Claude's proposal: the run list's descriptive runs that are loop runs (decisions.md:8634-8638); whether the gated runs count as arms is Claude's reading, since B8 says 'per arm' without a run list.

## What this does not show

- The count is a lower bound: names built at run time are missed, and so are spellings Python reads as the same name (`time . time()`); a name in a comment or a string counts.
- It says how often code read the clock, not whether a result depended on machine speed.
