# CPU of the watchers' `detach status` calls and memory reading on the 285H (`analysis/h285_side_loads.py watcher-cpu`)

Measured 2026-11-01 20:18 UTC in a pause (no detached job alive), at Idle priority, 16 logical CPUs; 12 calls per case (half for 8 records), probe records only. CPU seconds are summed over cores.

Check: a child that burns 2.0 CPU-s counted 2.03 CPU-s in the job object.

| `detach status --name` reporting on | processes started | their CPU-s | machine's extra busy CPU-s | wall s |
|---|---|---|---|---|
| 0 records | 3.0 | 0.15 | 0.31 | 0.19 |
| 1 record | 4.0 | 1.63 | 1.92 | 0.99 |
| 8 records | 11.0 | 12.46 | 13.95 | 6.74 |
| each record more (8 records less 0, over 8) | | 1.54 | 1.70 | 0.82 |

Memory reading (`GlobalMemoryStatusEx`, in the watcher's process): 0.5 CPU-microseconds each.

## Per hour, by watcher (calls per hour at most: each loop's sleep plus its calls' wall time, the loop's other work left out)

| watcher | beside | call | job records at its first / last launch | CPU-s per hour (its processes) | machine's extra busy CPU-s per hour |
|---|---|---|---|---|---|
| `monitor_luna24.py` | the 285H load trial (2026-10-16 to 2026-10-17) | all jobs, every 60 s | 35 / 36 | 2187-2229 | 2430-2476 |
| `monitor_run.py` | the trial loops, M2's pilots and controls session 1 (2026-10-17 to 2026-10-21) | all jobs, every 60 s | 36 / 40 | 2229-2389 | 2476-2653 |
| `monitor_grid.py` | the F1 grid's sessions, F0/F3 session 1 and the start of session 2 (2026-10-22 to 2026-10-27) | all jobs, every 60 s | 41 / 49 | 2427-2710 | 2695-3009 |
| `monitor_gate.py` | the Occam pilot (2026-10-27 to 2026-10-27) | all jobs, every 30 s | 48 / 48 | 3832 | 4255 |
| `monitor_grid_rearm.py` | the rest of F0/F3 session 2 (2026-10-27 to 2026-10-28) | all jobs, every 60 s | 49 / 49 | 2710 | 3009 |
| `monitor_full.py` | judge sessions 1-7 and Occam sessions 1-16 (2026-10-28 to 2026-10-30) | `--name` (one job), every 120 s | 1 | 49 | 58 |
| `monitor_f0f3.py` | F0/F3 sessions 3-4 (2026-10-30 to 2026-10-31) | `--name` (one job), every 60 s | 1 | 96 | 113 |

One core-hour is 3600 CPU-s. The memory reading is in the CPU-s column (it is under 0.01 CPU-s per hour). The job records at a launch are those whose `started_utc` is earlier; a name started again rewrites its record, so a record counts from its last start. Not measured: reading each record's whole log, which `detach status` does to take its last line (the probe records' logs are one line); each watcher's own reads of the run's files every loop; the load trial watcher's `--progress` call; the Monitor pipes on the watchers' output (the leftovers are #153's); and checks by hand. The watchers are scripts in my scratchpad, not in the repository; their cadence is read from their code.
