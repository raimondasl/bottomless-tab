# Tooling carry-overs beside timed N100 runs, 2026-10-04 to the cut-off

*Exploratory, not pre-registered. Written by `analysis/n100_carryovers.py` with the cut-off 2026-11-01 14:00:00 UTC; `meta.json` beside this file has the commit, the script's SHA256 and a hash of the transcripts read. Times are UTC, written mm-dd hh:mm:ss, in 2026. The full report, with task ids and command text, is machine-local (gitignored).*

## In plain language

Claude Code's own tooling on the N100 (Monitor watcher loops, background shell jobs, and jobs stopped with TaskStop) could leave processes running after Claude Code had stopped tracking them. This file reconstructs, from Claude Code's transcripts, which of those processes could have been running beside timed runs, and for how long. The big one is shape A: when a Monitor expired, its watcher loop went on until its own exit condition, so every re-armed Monitor added a loop. Under S1, the most watcher loops alive at once in the counted replay sessions were 48 (sessions 1-4 and 6), 15 (session 5), 49 (session 7), 36 (session 8) and 2 (session 9); there were 10 beside R6, 9 beside the C5 calibration and 3 beside the replay pilot.

The shapes: **A**, a watcher loop still running after its Monitor expired or was stopped; **B**, a background job whose programs ran on after TaskStop; **C**, a background job lost at a Claude Code restart or with no end record; **A+B**, a Monitor stopped with TaskStop whose loop ran on.

## What was scanned

- 473 transcript files under `~/.claude/projects` (main sessions and sub-agents, all projects), each read up to its first record stamped after the cut-off. Transcripts begun after the cut-off, and workflow journal files (which have no timestamps), are not counted.
- From them, tooling records only: 499 Monitor calls that got a task id and 447 background Bash/PowerShell jobs (98 of them moved to the background after a foreground time-out), the TaskStop calls on them, task notifications (kind and time, never the text), Claude Code restart notices, the Claude Code version each record carries, and the process listings and kill calls Claude ran.
- Task output files in Claude Code's temp folder: size, last write and end marker only. 0 were written after the cut-off and were ignored.
- Scratchpad test-suite logs that a wait loop polled, opened only to test the loop's own exit pattern; such a file is never opened when it is an outcome file or lies under a results folder.
- 47 timed-run windows on the N100 from the run files, those that ended on or after 2026-10-11 (session start and finish only; earlier windows, and the 285H's runs, are left out). The transcripts are read from their first record, 10-04 01:37:21. No outcome file was opened: no results, decisions, events, output logs, unit outcomes, scores or labels.

## How the tracked jobs ended (Claude Code's view, all dates)

| Job | How Claude Code saw it end | Count |
|---|---|---:|
| Monitor | ended by itself | 102 |
| Monitor | expired | 367 |
| Monitor | no end record (torn down with its agent?) | 1 |
| Monitor | stopped by TaskStop | 29 |
| bg job | ended by itself | 407 |
| bg job | lost at a Claude Code restart | 2 |
| bg job | no end record | 8 |
| bg job | stopped by TaskStop | 30 |

Watcher script changes read from the transcripts: the watcher scripts got the robust PID test at 10-29 18:41:31, and `monitor-cmd.sh` its own exit at 10-31 13:38:32. Claude Code restarts from their notices (each dated to the second of its first notice record; Claude Code queues a notice and then delivers it, so a restart is shown once even when two notice records follow it): 10-04 03:03:43, 10-11 03:55:59, 10-15 20:03:58, 10-16 23:48:44, 10-23 01:13:09, 10-24 21:43:37, 10-29 13:28:36, 10-31 23:24:26. Claude Code version changes, also taken as restarts (each dated at a session's first record with the new version): 10-07 23:35:42, 10-11 03:56:04, 10-15 20:04:05, 10-22 13:25:29, 10-22 16:01:58, 10-22 17:10:34, 10-23 01:12:35, 10-23 01:13:11, 10-23 04:35:47, 10-29 13:28:36. Machine restarts used: 10-13 22:55:00 (reboot during the luna pilot (decisions 2026-10-14: runner died ~22:55 UTC)); 10-29 14:00:00 (restart ~14:00 UTC (decisions 2026-10-29)); 10-31 23:19:18 (restart; up at 23:19 UTC (decisions 2026-10-31); shutdown time not recorded, boot time used).

## Watcher loops alive at once in each timed window (shape A)

- **S1**: a loop ends only at its own exit condition, the 2026-10-31 sweep, a machine restart, or a process list that shows it gone (MSYS ps -ef at 10-17 12:32:21 listed 4 bash processes, the oldest started 10-17 12:26:36; process list at 11-01 03:23:51: 3 bash processes, the oldest started 11-01 03:04:27).
- **S2**: a Claude Code restart in the loop's session (a restart notice, or a change of Claude Code version between the session's records) also ends it.
- *Most at once* counts the Monitors' watcher loops alive together, at the moment their number peaks. *Stray* counts those of them still running then after their Monitor had expired or been stopped; the rest are Monitors being tracked then. When more loops were stray at some other moment in the window, *most stray* gives that number. *+u* would mark loops whose end could not be dated (not in the peak).
- Background jobs' wait loops are not counted here; those that could have run beside a window are listed with the carry-overs below.

| Timed window | Start | End | Monitors started | S1 most at once | S2 most at once | Loops also running docker ps |
|---|---|---|---:|---:|---:|---:|
| pilot-controls-20261010 session@10-10 18:10:28 | 10-10 18:10:28 | 10-11 03:41:50 | 0 | 2 (stray 2) | 1 (stray 1) | 0 |
| pilot-luna-20261010 session@10-11 03:47:46 | 10-11 03:47:46 | 10-12 03:08:43 | 0 | 2 (stray 2) | 1 (stray 1) | 0 |
| pilot-luna-20261010 session@10-12 03:14:33 | 10-12 03:14:33 | 10-13 22:55:00 | 4 | 3 (stray 3) | 1 (stray 1) | 0 |
| pilot-luna-20261010 session@10-14 00:11:48 | 10-14 00:11:48 | 10-14 19:06:37 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| pilot-c2-20261014 session@10-15 00:57:55 | 10-15 00:57:55 | 10-15 06:07:48 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| c5cal-20261015 session@10-15 18:59:53 | 10-15 18:59:53 | 10-16 03:47:12 | 8 | 9 (stray 7) | 8 (stray 6) | 0 |
| diag-20261020 s0 | 10-20 16:30:00 | 10-20 17:12:07 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| paid smoke/speed checks (10 runs) | 10-20 19:04:49 | 10-21 13:26:34 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| diag-20261021 s0 | 10-21 01:59:38 | 10-21 03:03:13 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| diag-20261021b s0 | 10-21 13:27:43 | 10-21 14:46:40 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| diag-20261021b s1 | 10-21 18:38:58 | 10-21 18:43:40 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| diag-20261021b s2 | 10-21 18:44:49 | 10-22 07:13:48 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| diag-20261021b s3 | 10-22 07:16:11 | 10-22 07:20:01 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| pilot-glmlow-20261022 session@10-22 17:13:14 | 10-22 17:13:14 | 10-23 04:29:55 | 0 | 0 (stray 0) | 0 (stray 0) | 0 |
| replay pilot session 1 (both runs) | 10-24 00:09:29 | 10-24 00:59:05 | 2 | 3 (stray 2) | 3 (stray 2) | 2 |
| replay pilot session 2 (fresh-seed only) | 10-24 02:22:46 | 10-24 02:36:07 | 0 | 1 (stray 0) | 1 (stray 0) | 0 |
| replay session 1 (meta index 0) | 10-24 02:37:25 | 10-25 02:39:23 | 47 | 48 (stray 47) | 38 (stray 38) | 2 |
| replay session 2 (meta index 1) | 10-25 03:02:52 | 10-26 03:04:31 | 47 | 48 (stray 47) | 48 (stray 47) | 0 |
| replay session 3 (meta index 2) | 10-26 03:14:29 | 10-27 03:17:03 | 48 | 48 (stray 47) | 48 (stray 47) | 0 |
| replay session 4 (meta index 3) | 10-27 03:24:10 | 10-28 03:25:08 | 48 | 48 (stray 47) | 48 (stray 47) | 0 |
| replay session 5 (meta index 4) | 10-28 04:25:32 | 10-28 11:27:29 | 15 | 15 (stray 14) | 15 (stray 14) | 0 |
| replay session 6 (meta index 5) | 10-28 11:31:57 | 10-29 11:42:10 | 48 | 48 (stray 47) | 48 (stray 47) | 0 |
| R6 real-ref-20261029 | 10-29 14:20:24 | 10-29 19:05:13 | 10 | 10 (stray 9) | 10 (stray 9) | 0 |
| replay session 7 (meta index 6) | 10-29 19:09:10 | 10-30 19:30:45 | 49 | 49 (stray 48) | 49 (stray 48) | 0 |
| replay session 8 (meta index 7) | 10-30 19:38:12 | 10-31 19:41:47 | 51 | 36 (stray 36) | 36 (stray 36) | 0 |
| replay session 9 (meta index 8) | 10-31 23:47:17 | 11-01 13:33:23 | 34 | 2 (stray 0; most stray 1) | 2 (stray 0; most stray 1) | 0 |

## The 2026-10-31 process list, and a correction

A process list Claude took at 10-31 13:36:29 is the one direct check. The reconstruction has 36 watcher loops alive then (35 stray and 1 still tracked). The list shows 36 top-level watcher-script bash loops (started 10-30 19:39:00 to 10-31 13:21:00) and 13 bash subshells of those loops, 49 watcher-script bash processes in all; the list's other 2 bash.exe processes were Claude Code's own tool shells. Matching start times within 3 minutes, 36 of the 36 reconstructed loops have a listed loop, and 0 listed loops have no reconstructed one.

**Correction to the 2026-10-31 decisions entry.** Its "49" was not 49 loops. It is the kill sweep's count (at 10-31 13:37:08 the sweep found 49 watcher-script bash processes and 29 children, and left 0), and the sweep counted bash processes: the process list just before it shows the same 49 as 36 loops plus 13 bash subshells of those loops. The watcher loops alive then were 36.

## Individual carry-overs beside timed windows

Each row is a job whose programs could have run on after Claude Code stopped tracking it, overlapping a timed window. *Tracking ended* is the expiry, TaskStop or restart time (for a job with no end record, the last record of the transcript that started it); *could run to* is the latest end the evidence allows under S1 (*why* says what sets it), and *at most* is that bound measured from the end of tracking. Expired replay and R6 watchers are not listed one by one: they are in the peaks above.

| Shape | Tool | What it did | Started | Tracking ended | Could run to | At most | S2 end | Why | Beside |
|---|---|---|---|---|---|---:|---|---|---|
| A | Monitor | loop and runner test files: results per file | 10-05 05:43:39 | 10-05 05:53:11 (no end record (torn down with its agent?)) | 10-13 22:55:00 | 209.03 h | 10-07 23:35:42 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| C | Bash | Wait for the full test suite to finish | 10-08 17:05:45 | 10-08 18:16:04 (no end record) | 10-13 22:55:00 | 124.65 h | 10-11 03:55:59 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| A | Monitor | full pytest suite finishing | 10-08 17:06:13 | 10-08 17:36:14 (expired) | 10-13 22:55:00 | 125.31 h | 10-11 03:55:59 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| C | Bash | Block until the full test suite finishes | 10-08 17:06:18 | 10-08 18:16:04 (no end record) | 10-13 22:55:00 | 124.65 h | 10-11 03:55:59 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| C | Bash | Wait for full suite result | 10-08 17:16:45 | 10-08 18:16:04 (no end record) | 10-13 22:55:00 | 124.65 h | 10-11 03:55:59 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| C | Bash | Wait for chunk 4 to end | 10-08 21:54:50 | 10-08 22:42:44 (no end record) | 10-13 22:55:00 | 120.20 h | 10-11 03:55:59 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| C | Bash | Wait for chunk 4 to end | 10-08 22:05:05 | 10-08 22:42:44 (no end record) | 10-13 22:55:00 | 120.20 h | 10-11 03:55:59 | machine restart | pilot-controls-20261010, pilot-luna-20261010 |
| A | Monitor | full test_loop_redteam result | 10-12 06:59:01 | 10-12 07:06:01 (expired) | 10-12 07:10:40 | 0.08 h | 10-12 07:10:40 | exits when the task it waits on finishes | pilot-luna-20261010 |
| A | Monitor | pre-freeze full-suite progress (each branch's exit line) | 10-15 16:43:41 | 10-15 17:13:42 (expired) | 10-17 12:32:21 | 43.31 h | 10-15 20:03:58 | seen gone: MSYS ps -ef at 10-17 12:32:21 listed 4 bash processes, the oldest started 10-17 12:26:36 | c5cal-20261015 |
| A | Monitor | cloud sessions' pushes to the gates, inference and prereg branches | 10-16 00:37:15 | 10-16 01:07:16 (expired) | 10-17 12:32:21 | 35.42 h | 10-16 23:48:44 | seen gone: MSYS ps -ef at 10-17 12:32:21 listed 4 bash processes, the oldest started 10-17 12:26:36; git ls-remote (network) each round | c5cal-20261015 |
| A | Monitor | cloud pushes, and the C5 calibration finishing | 10-16 01:07:21 | 10-16 01:37:22 (expired) | 10-17 12:32:21 | 34.92 h | 10-16 23:48:44 | seen gone: MSYS ps -ef at 10-17 12:32:21 listed 4 bash processes, the oldest started 10-17 12:26:36; git ls-remote (network) each round | c5cal-20261015 |
| A | Monitor | cloud pushes, and the C5 calibration finishing | 10-16 01:37:53 | 10-16 02:07:54 (expired) | 10-16 03:49:12 | 1.69 h | 10-16 03:49:12 | exits when C5 finishes; git ls-remote (network) each round | c5cal-20261015 |
| A | Monitor | cloud pushes, and the C5 calibration finishing | 10-16 02:08:13 | 10-16 02:38:13 (expired) | 10-16 03:49:12 | 1.18 h | 10-16 03:49:12 | exits when C5 finishes; git ls-remote (network) each round | c5cal-20261015 |
| A | Monitor | cloud pushes, and the C5 calibration finishing | 10-16 02:38:43 | 10-16 03:08:43 (expired) | 10-16 03:49:12 | 0.67 h | 10-16 03:49:12 | exits when C5 finishes; git ls-remote (network) each round | c5cal-20261015 |
| A | Monitor | C5 calibration finishing, and code-branch pushes | 10-16 03:09:02 | 10-16 03:39:03 (expired) | 10-16 03:48:12 | 0.15 h | 10-16 03:48:12 | exits when C5 finishes; git ls-remote (network) each round | c5cal-20261015 |
| C | Bash | Watch the pilot (24 min) and tally operational fields (`watch_pilot.sh`) | 10-23 00:59:46 | 10-23 01:13:09 (lost at a Claude Code restart) | 10-23 01:24:46 | 0.19 h | 10-23 01:13:09 | stops itself after 24 min | pilot-glmlow-20261022 |
| A+B | Monitor | Replay pilot: state, liveness and container count (changes only) | 10-24 00:08:56 | 10-24 00:27:41 (stopped by TaskStop) | 10-24 01:00:56 | 0.55 h | 10-24 01:00:56 | exits when the replay-pilot-fresh-seed+replay-pilot-train-cv launcher(s) it watches are gone; calls docker ps each round; loose PID test (a recycled PID could have kept it alive); tasklist each round (opened a console window when orphaned) | m2-replay-pilot-fresh-seed s0, m2-replay-pilot-train-cv s0 |
| A+B | Monitor | Counted replay runs: alerts only (state change, exit, memory, containers) | 10-24 03:08:03 | 10-24 03:24:04 (stopped by TaskStop) | 10-25 02:43:03 | 23.32 h | 10-24 21:43:37 | exits when the fresh-seed+train-cv launcher(s) it watches are gone; calls docker ps each round; loose PID test (a recycled PID could have kept it alive); tasklist each round (opened a console window when orphaned) | m2-fresh-seed s0, m2-train-cv s0 |
| B | Bash | Wait until both runs show a new running session | 10-26 03:13:14 | 10-26 03:13:26 (stopped by TaskStop) | 10-26 03:15:04 | 0.03 h | 10-26 03:15:04 | exits by its own test at the end of the first round begun after both runs' meta.json listed 3 sessions (the last of those sessions started 10-26 03:14:29; their status, which is not read here, is taken to say running then), allowing 10 s for a round's uv/python checks; 40 rounds of sleep 15, to 10-26 03:29:54, is the outer bound only; starts uv/python each round | m2-fresh-seed s2, m2-train-cv s2 |
| B | Bash | Find the approved wording of #135's interim-reading change | 10-27 13:42:34 | 10-27 13:44:41 (stopped by TaskStop) | 10-27 13:53:46 | 0.15 h | 10-27 13:53:46 | its output file was last written then | m2-fresh-seed s3, m2-train-cv s3 |
| B | Bash | Read the full approved answer about interim readings | 10-27 13:45:55 | 10-27 13:48:01 (stopped by TaskStop) | 10-27 13:48:44 | 0.01 h | 10-27 13:48:44 | its output file was last written then | m2-fresh-seed s3, m2-train-cv s3 |
| A+B | Monitor | Counted replay runs: alerts only (state change, exit, memory >85% x3, no heartbeat 90 min, | 10-28 04:25:55 | 10-28 04:41:50 (stopped by TaskStop) | 10-28 11:30:55 | 6.82 h | 10-28 11:30:55 | exits when the fresh-seed+train-cv launcher(s) it watches are gone; loose PID test (a recycled PID could have kept it alive); tasklist each round (opened a console window when orphaned) | m2-fresh-seed s4, m2-train-cv s4 |
| A+B | Monitor | R6 reference pairs: worker exits, failures or needs-decision, stale heartbeat, memory >85% (`monitor-r6.sh`) | 10-29 18:24:06 | 10-29 18:42:16 (stopped by TaskStop) | 10-29 19:06:06 | 0.40 h | 10-29 19:06:06 | exits when all three R6 launchers are gone; loose PID test (worker 2's old PID was held by a sleep.exe at 18:41); tasklist each round (opened a console window when orphaned) | R6 worker 0, R6 worker 1 |
| A+B | Monitor | Counted replay runs, n=20,000 tail: alerts only (state change, exit, memory >85% x2 per R3 (`monitor-cmd.sh`) | 10-31 13:21:26 | 10-31 13:37:06 (stopped by TaskStop) | 10-31 13:37:08 | 0.00 h | 10-31 13:37:08 | killed in the 2026-10-31 sweep; else would have run to 10-31 19:46:26; tasklist each round (opened a console window when orphaned) | m2-fresh-seed s7, m2-train-cv s7 |
| A+B | Monitor | Counted replay runs, n=20,000 tail: alerts only (state change, exit, memory >85% x2 per R3 (`monitor-cmd.sh`) | 11-01 04:46:09 | 11-01 04:48:51 (stopped by TaskStop) | 11-01 04:49:17 | 0.01 h | 11-01 04:49:17 | loop killed by hand; else would have run to 11-01 05:11:09; its sleep.exe child stopped by hand at 11-01 04:49:17 (else to 11-01 04:51:20); tasklist each round (opened a console window when orphaned) | m2-fresh-seed s8, m2-train-cv s8 |

- Expired watcher Monitors whose loops overlapped a timed window, counted in the peaks above: r6-watch expired 8, replay-watch expired 331.
- Stopped one-shot commands whose stop fell inside a timed window, with no evidence they outlived the stop: 3 (Find the hub API endpoints used in the earlier sweep stopped 10-11 18:04:12, beside pilot-luna-20261010; Tag unique arXiv hits as known or new stopped 10-11 18:12:42, beside pilot-luna-20261010; Find recent scratchpad files and a contention spec stopped 10-12 17:54:13, beside pilot-luna-20261010).
- Background jobs with no end record or lost at a Claude Code restart, all dates from the first transcript record (10-04 01:37:21; shape C candidates): 10 (Run the full test suite single-threaded, logging to scratchpad started 10-04 02:57:21, lost at a Claude Code restart, could run to 10-04 04:07:21; Wait for the full test suite to finish started 10-08 17:05:45, no end record; tracking taken to end at its transcript's last record, could run to 10-13 22:55:00; Block until the full test suite finishes started 10-08 17:06:18, no end record; tracking taken to end at its transcript's last record, could run to 10-13 22:55:00; Wait for full suite result started 10-08 17:16:45, no end record; tracking taken to end at its transcript's last record, could run to 10-13 22:55:00; Wait for chunk 4 to end started 10-08 21:54:50, no end record; tracking taken to end at its transcript's last record, could run to 10-13 22:55:00; Wait for chunk 4 to end started 10-08 22:05:05, no end record; tracking taken to end at its transcript's last record, could run to 10-13 22:55:00; Run first test group at idle priority via cmd file started 10-09 17:58:09, no end record; tracking taken to end at its transcript's last record, could run to 10-09 19:08:09; Check raw records unmodified by the rerun started 10-17 03:48:36, no end record, could run to ?; Verify DeepSeek in-loop failure figure started 10-19 19:56:24, no end record, could run to ?; Watch the pilot (24 min) and tally operational fields started 10-23 00:59:46, lost at a Claude Code restart, could run to 10-23 01:24:46).
- Shape B evidence, every background job stopped by TaskStop (all dates), by whether its output file was written after the stop: auto-backgrounded, no output file: 18; auto-backgrounded, written after the stop: 2; run_in_background, no output file: 9; run_in_background, not written after the stop: 1.

## Caveats

- These are reconstructions, not observations. A loop's end is emulated from its exit condition (for a watcher, the watched launchers' session ends in the run files and the loop's check period), capped by the sweep, machine restarts and process lists that show it gone. The process list above is the one direct check, at one moment.
- Whether a Claude Code restart killed the loops is not known, so S1 and S2 are both shown.
- Before 10-29 18:41:31 the watchers' PID test was loose: a recycled process id could have kept a loop alive past its emulated end, so S1 can understate how long those loops ran.
- A stopped one-shot command is counted only when its output file was written after the stop; when it was not, its programs may still have run on, for an unknown time. A Monitor or background loop with no end record is followed from the last record of the transcript that started it (its agent's end; for a Monitor, its own time limit if that came first).
- Both scripts assume that a job a sub-agent left running when it ended (a background job or a Monitor with no end record) kept running after that. The records cannot settle it: none of the 268 jobs that sub-agents started has an end record later than its agent's last record. If an agent's end killed the jobs it left running, 6 rows of the table above drop out: the 5 background jobs of 10-08 and the Monitor of 10-05.
- A wait loop that polls a file ends when its own exit test passes. When that test is a grep of the file, the script tests the loop's pattern against the file as it stood at the cut-off (except for an outcome file or a file under a results folder, which it never opens). When the pattern is there, the loop is taken to exit one check after another job on the same file ended, or else one check after the file's last write. When it is not there, the loop never exits by itself and runs to the next end event. That is the case for the 2026-10-08 waits on two test-suite logs: both writers were killed by their own time-outs, one before it printed its summary line and the other with its end marker appended mid-line, where the loops' pattern does not match.
- An independent second reconstruction (`analysis/n100_carryovers_check.py`) gives the same S1 and S2 peaks, both the total and the most stray, in every window that both scripts cover.
- Machine restart times come from the decisions entries; the 2026-10-31 shutdown time was not recorded, so the boot time is used, which can only lengthen a loop's life. Process start times in the listings are local times converted to UTC.
- The cut-off: jobs whose end came after it show as having no end record, and output files written after it are ignored, so the tallies of how jobs ended for the last hours before it are incomplete. Claude Code's temp clean-up can delete old task output files; a re-run after that loses their evidence.

## What this does not show

- How much CPU or memory the carry-overs took, or whether any timed run's measurements changed because of them.
- Processes that Claude Code's tools did not start, and timed runs on the 285H.
