# Leftover monitor processes on the 285H (`leftover-monitors-20261101`)

Exploratory, operational fields only. Every count here comes from `analysis/leftover_monitors.py count`, run on Claude Code's transcripts of the 285H session and its agents, each read only up to its size at 2026-11-01 15:53 UTC (listed with SHA256 in `meta.json`), so every run reads the same bytes; Claude Code's records of sessions (below) were listed at 2026-11-02 15:57 UTC. The end events and the point's time are inputs, taken from the transcripts and the 285H's restart records. The inputs file (the session windows, and the end events) and the full report (every leftover, the overall count and every window) stay local until B6, because they hold Occam session 16's times. Only the end events, windows and points below are public; there is no count here for the window from the 285H's restart on 2026-10-30 to Claude's on 2026-10-31.

`meta.json`'s `extract` entry was written by `extract` as it stood at `72bf7ce`, before item 1 (ii) on #67: that version read the whole main transcript, and the entry's `transcript_sha256` is the SHA256 of the whole file as it was then. `count` records the SHA256 of each transcript's recorded prefix only (`sha256`, beside `bytes`, in its `transcripts` list), and `extract` as it now stands would write the prefix's SHA256 under that same name, `transcript_sha256`, beside `read_up_to_bytes`.

**What is counted.** A leftover is a Monitor whose command pipes a following `tail` and that was killed (expired, or stopped with TaskStop) and never ended by itself. Each one found is counted from its kill to the next end event below, so the counts may overstate how long each ran. They matched the processes found and stopped on 2026-10-13 (3) and 2026-11-01 (9). Only this session's transcripts and its agents' are counted.

**Other Claude Code sessions in the records checked on the 285H: none** (the N100's question of 2026-11-01). They show only this session, `b28861e9…` (first record 2026-10-10 18:40:52 UTC, last record read 2026-11-01 15:53:35 UTC): its projects folder holds no other session's transcript, no file that no session id names, no session folder without a transcript and no other project's folder; `.claude.json` lists only this folder; `session-env` holds only this session; `file-history` holds only this session; and there is no `history.jsonl`. No settings file read sets `cleanupPeriodDays` or `desktopSessionCleanupPeriodDays` (read: the user's settings, the cached server-managed settings, the managed files under `%ProgramFiles%\ClaudeCode` and each listed folder's project settings; not read: Windows registry policies, settings the desktop app passes in as host, and `--settings`), so the automatic sweep removes transcripts after its default 30 days, and transcripts of sessions started or continued in the desktop app, like this one, are kept at any age unless `desktopSessionCleanupPeriodDays` is set (then until older than both limits) or managed settings set `cleanupPeriodDays` (https://code.claude.com/docs/en/claude-directory). As the settings files read stand now, the sweep could not have removed the transcript of any session active since 2026-10-11. Not covered: a shorter retention set earlier in the period, or one set by a source not read (registry policies, settings the desktop app passes in as host, `--settings`); sessions with another config folder (`CLAUDE_CONFIG_DIR`, WSL or another Windows account), sessions that save no transcript (`--no-session-persistence`, `CLAUDE_CODE_SKIP_PROMPT_HISTORY`), transcripts deleted by hand (`claude purge`), Claude Code's other per-session folders (`debug`, `tasks`, `uploads`, `image-cache`, `jobs` and the like), the earlier copies of `.claude.json` in `backups`, and anything outside Claude Code's config folder, such as the desktop app's chat or what the app keeps in its own data folder (Cowork, say), which this session can't see.

**What is not counted.** Monitors of other shapes (a single command, a bash loop). On Claude Code 2.1.309 they are cleaned up, but older versions can't be tested now, so before 2026-10-31 it can't be ruled out that such a monitor outlived its time limit (the N100's bash loops did, on its own machine).

**End events** (each ends every leftover running then):
- 2026-10-13 19:01:55 UTC: the agents' leftover tail processes stopped by hand
- 2026-10-15 16:55:01 UTC: the 285H restarted (shut down at 16:54, up at 16:56)
- 2026-10-18 02:10:47 UTC: Claude restarted
- 2026-10-23 01:25:06 UTC: Claude restarted
- 2026-10-30 13:35:18 UTC: the 285H restarted (13:35:09-13:35:27)
- 2026-10-31 23:23:27 UTC: Claude restarted for an update (23:19-23:23)
- 2026-11-01 03:32:28 UTC: the leftover tail and grep processes killed by hand

| window | most at once | when the count first reached |
|---|---|---|
| The agents' tail pipes, 2026-10-11 to their kill on 2026-10-13 | 3 | first at 1 or more: 2026-10-11 14:49:25 UTC |
| The calibration's rechecks (2026-10-11) | 0 |  |
| The soak driver's first smoke run (2026-10-11) | 1 |  |
| The soak driver's second smoke run (2026-10-11) | 1 |  |
| Run A's timing suite (2026-10-11) | 1 |  |
| Run B's soak (2026-10-11 to 12) | 1 |  |
| Red-team run redteam-20261012-h285 | 1 |  |
| Red-team run redteam-20261012b-h285 | 1 |  |
| Red-team run redteam-20261013-h285 | 3 |  |
| From the kill on 2026-10-13 to Occam session 9's end (2026-10-29) | 0 |  |
| From Occam session 9's end to the 285H's restart on 2026-10-30 (Occam sessions 10-14) | 28 |  |
| Occam session 14 | 27 | first at 26 or more: 2026-10-30 07:42:02 UTC |
| From Claude's restart on 2026-10-31 to F0/F3 session 4's exit | 8 | first at 1 or more: 2026-10-31 23:54:00 UTC |

**Points in time:**
- At the CPU reading, just before the kill (2026-11-01 03:32:09 UTC): 9 leftovers running.

The CPU and memory of the leftovers found on 2026-11-01 are in `cpu-memory.txt` (`analysis/leftover_monitors.py cpu-memory`).
