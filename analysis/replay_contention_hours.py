"""Compute fields only, for the decisions entry of 2026-10-31 (the stray watcher loops on the N100): do replay unit
times rise with the hours into a session, as the stray loops piled up? For the chosen sessions of each counted replay
run (6 and later by default): each finished unit's stage seconds divided by the median of the same (instance, draw, m,
stage) cell over those sessions, binned by 4 hours since its session's start, with its median and 90th percentile (a
bin with fewer than 10 values shows "few"); failed units counted per bin by kind. Reads only status (failed or not),
failure kind, stage seconds, cell keys and times: no score, loss, label or edit count. Run from the repository root:
``uv run python analysis/replay_contention_hours.py``. The 2026-10-31 entry's figures are sessions 6-8, from before
session 9 existed; the cells' medians pool the chosen sessions, so ``--last-session 8`` reproduces them."""
import argparse
import collections
import json
import statistics as stt
from datetime import datetime

MIN_BIN = 10


def ts(s):
    return datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def main(first_session: int = 6, last_session: int | None = None) -> None:
    for g in ("fresh-seed", "train-cv"):
        d = f"results/raw/gates/m2-{g}"
        sessions = json.load(open(f"{d}/meta.json"))["sessions"]
        picked = [(i + 1, ts(s["started_utc"]), ts(s["finished_utc"]) if s.get("finished_utc") else None)
                  for i, s in enumerate(sessions)
                  if i + 1 >= first_session and (last_session is None or i + 1 <= last_session)]
        rows, fails = [], collections.Counter()
        for line in open(f"{d}/units.jsonl", encoding="utf-8"):
            r = json.loads(line)
            t = ts(r["utc"])
            for k, st, en in picked:
                if t >= st and (en is None or t <= en):
                    hb = int((t - st).total_seconds() // (4 * 3600)) * 4
                    if r.get("status") == "failed":
                        fails[(k, hb, r.get("failure_kind"))] += 1
                    else:
                        for stage, sec in (r.get("seconds") or {}).items():
                            if sec:
                                rows.append((k, hb, (r.get("instance_id"), r.get("draw"), r.get("m"), stage), stage,
                                             float(sec)))
                    break
        cell = collections.defaultdict(list)
        for k, hb, c, stage, sec in rows:
            cell[c].append(sec)
        med = {c: stt.median(v) for c, v in cell.items()}
        out = collections.defaultdict(list)
        for k, hb, c, stage, sec in rows:
            if med[c] > 5:
                out[(k, stage, hb)].append(sec / med[c])
        print(f"== {g}: per session, stage and 4-hour bin since the session's start: median and p90 of time / the "
              f"cell's median")
        for key in sorted(out):
            v = sorted(out[key])
            if len(v) < MIN_BIN:
                print(f"  session {key[0]} {key[1]:<8} h{key[2]:>2}-{key[2] + 4:<2} few")
                continue
            print(f"  session {key[0]} {key[1]:<8} h{key[2]:>2}-{key[2] + 4:<2} median {stt.median(v):.2f}  "
                  f"p90 {v[int(0.9 * (len(v) - 1))]:.2f}")
        print(f"  failed units by session, bin and kind: {dict(sorted(fails.items()))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--first-session", type=int, default=6)
    ap.add_argument("--last-session", type=int, default=None)
    a = ap.parse_args()
    main(a.first_session, a.last_session)
