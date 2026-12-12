# The two TaskStop carry-overs beside timed runs on the 285H (`analysis/h285_side_loads.py stops`)

Read from the main transcript up to its size at 2026-11-01 15:53 UTC (#153's `meta.json`): tool inputs, the task id each launch's result names, and the lines' Claude Code version. Each stopped job's task output file is read only to check whether it holds Claude Code's stop marker (`\n[killed]\n`) and nothing else. For the Oct 15 loop, the task output file it waited on is read only to check whether it holds STARTED or EXIT, and its last-write time is given. Times are UTC.

## bip4gopsq, stopped 2026-10-15 18:33:21.228 UTC, beside the GLM trial's session 2 (2026-10-15)

- **Tool and shape:** Bash, launched 2026-10-15 18:03:10, explicitly backgrounded (`run_in_background`); Claude Code 2.1.295; a plain loop: no Monitor, pipe or subshell. Command:

  ```
  cd ~/bottomless; until grep -q 'STARTED\|EXIT' ~/AppData/Local/Temp/claude/~-bottomless/b28861e9-ee47-4c78-844e-193f37a57842/tasks/bvs0hbczo.output 2>/dev/null; do sleep 3; done; cat ~/AppData/Local/Temp/claude/~-bottomless/b28861e9-ee47-4c78-844e-193f37a57842/tasks/bvs0hbczo.output
  ```
- **Task output file:** created 2026-10-15 18:03:10.775, last written 2026-10-15 18:33:21.248 (+0.020 s from the stop), 10 bytes; it holds only Claude Code's stop marker.
- **A job that outlived the stop would have written** a `cat` of the file it waited on, once that file held STARTED or EXIT.
- **The file it waited on** (`bvs0hbczo.output`) never held STARTED or EXIT, last written 2026-10-15 18:33:04.
- **The loop shown to have ended at its stop: no** (so a job that outlived the stop would also have written nothing, and the output file can't show that it ended). If it outlived the stop, it could have run until Claude's restart (#153's end events) at 2026-10-18 02:10:47 UTC.

## bry3jw8qe, stopped 2026-10-28 05:30:08.811 UTC, beside judge session 1 (2026-10-28, 05:27:01-05:55:36 UTC, https://github.com/raimondasl/bottomless/issues/67#issuecomment-6461925595)

- **Tool and shape:** Bash, launched 2026-10-28 05:30:04, explicitly backgrounded (`run_in_background`); Claude Code 2.1.308; its loop condition is a pipe, run once per pass, so it is not the plain loop item 3 names (it is not a Monitor or a following `tail`). Command:

  ```
  until uv run python -m bottomless.detach status 2>/dev/null | grep '"name": "loops-gates-judge-s1"' | grep -q '"alive": false'; do sleep 30; done; date -u
  ```
- **Task output file:** created 2026-10-28 05:30:05.560, last written 2026-10-28 05:30:08.842 (+0.032 s from the stop), 10 bytes; it holds only Claude Code's stop marker.
- **A job that outlived the stop would have written** the date (`date -u`) within one poll after judge session 1's job ended (a 30 s sleep and a `detach status` call on every job record; that call's time is in `watcher-cpu.md`).
- **The `detach status` call running at the stop** went on by itself, a job's running programs carrying on after a stop (decisions 2026-11-01). It reported on every job record: 50 by their start times (a name started again counts from its last start). By watcher-cpu's figures (measured 2026-11-01 20:18 UTC, on probe records with one-line logs, in a pause), a call reporting on 50 records takes about 41 s and 77 CPU-s; reading the real records' whole logs, and the load beside the timed run, are not in that.
- **The loop shown to have ended at its stop: yes** (and nothing was written after the stop, so it had ended before 05:55:36 plus one poll; only the stop could have ended it before then).
