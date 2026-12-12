# Changes to the memory measurement's inputs (memprobe-20261104)

Written by `analysis/h1h2_memory/sanitize.py`. The sixteen JSON files that `analysis/h1h2_memory/summarize.py` reads were copied here from the N100's scratchpad (the probe's folder `memprobe/`, subfolder `meas/`); each `result.json` keeps its run folder's name. The approved rule (approval page section 19, item 13 (a), 2026-11-06): only the absolute paths in `command` and `cwd` are made relative or removed; every other field stays.

## Fields changed

Each absolute path below was under the N100 session's scratchpad folder and is now relative to it (it starts with the probe's folder, `memprobe/`). The old values are not written here.

| File | Field | Now |
|---|---|---|
| `check-b20000/result.json` | `command[6]` | `memprobe/wt/results/raw/h1h2/dry-mem-b20000/h1h2.json` |
| `check-b20000/result.json` | `command[8]` | `memprobe/wt/results/raw/h1h2-check/dry-mem-b20000` |
| `check-b20000/result.json` | `command[10]` | `memprobe/wt/results/raw/h1h2-synthetic/dry-mem-b20000/raw` |
| `check-inflated/result.json` | `command[6]` | `memprobe/wt/results/raw/h1h2/dry-mem-b20000/h1h2.json` |
| `check-inflated/result.json` | `command[8]` | `memprobe/wt/results/raw/h1h2-check/inflated-worst` |
| `check-inflated/result.json` | `command[10]` | `memprobe/meas/trees/inflated-worst/raw` |
| `probe-inflated-chain2/result.json` | `command[3]` | `memprobe/meas/loadprobe.py` |
| `probe-inflated-chain2/result.json` | `command[5]` | `memprobe/meas/trees/inflated-worst/raw` |
| `probe-inflated-chain2/result.json` | `command[7]` | `memprobe/meas/trees/inflated-worst/committed` |
| `probe-inflated-chain2/result.json` | `command[12]` | `memprobe/meas/probe-inflated-chain2.json` |

Unchanged: `cwd` in all six `result.json` files (its values: `.`, not absolute); `command` in `dry-b200/result.json`, `dry-b2000/result.json`, `dry-b20000/result.json` (no absolute path). Every other field of every file is unchanged (checked field by field).

## Line endings

These 10 files were written with CRLF line endings and are stored here with LF, as the repository's `.gitattributes` (`* text=auto eol=lf`) stores text; no field changed (each parses to the same JSON as its source): `probe-syn-chain.json`, `probe-inflated-chain2.json`, `load-test-worst-e40.json`, `load-worst-e8.json`, `load-worst-e4.json`, `load-typical-e40.json`, `load-typical-e8.json`, `load-typical-e4.json`, `ledger-worst-e4.json`, `ledger-typical-e4.json`.

## Search of all sixteen outputs

Every string (keys and values) was searched for an absolute path (a drive letter, a UNC path, or `/Users/`, `/home/`, `/tmp/`, `/mnt/`, `/var/`, `/private/`), an e-mail address, and this machine's home folder, user name and machine name (the measuring machine, the N100).

Nothing found.
