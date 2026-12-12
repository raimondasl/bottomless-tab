"""How the dry run's synthetic loops compare in size with the real worst case (no record is read, the dry run is not
run): which loops ``h1h2.synthetic_runs`` would generate (its selection rule, re-applied here to the committed configs),
how many records ``dense_loop_factory`` gives each, and the private bytes per synthetic record when loaded as
``load_run`` loads them (``records.read_jsonl``) from files written here in this probe's own scratch folder.

    uv run python <this> <workdir>
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_probe import MiB, mem  # noqa: E402

from analysis import h1h2  # noqa: E402
from harness import config, records  # noqa: E402

work = Path(sys.argv[1]) / "synth"
work.mkdir(parents=True, exist_ok=True)
make = h1h2.dense_loop_factory()
chosen = []
for run in h1h2.INPUT_RUNS:  # synthetic_runs' rule: every side loop, plus one loop of each other (label, n)
    cfg = config.load_config(h1h2.CONFIGS[run])
    other = set()
    for spec in cfg.loops:
        side = h1h2.side_of(spec.to_json())
        if side is None or h1h2.SIDE_RUN[side] != run:
            key = (spec.proposer.label, int(spec.n_val))
            if key in other:
                continue
            other.add(key)
        chosen.append((run, h1h2._pin(spec)))
counts, files = [], []
for j, (run, spec) in enumerate(chosen):
    recs, info, _ = make(spec, h1h2.SYNTHETIC_SEED)
    counts.append(len(recs))
    if j % 6 == 0:  # every sixth loop's records to a file, for the per-record measurement
        p = work / f"{j:04d}.jsonl"
        p.write_text("".join(records.dumps(x, separators=(",", ":")) + "\n" for x in recs), encoding="utf-8")
        files.append(p)
print(json.dumps({"synthetic_loops": len(chosen), "records_total": sum(counts),
                  "records_per_loop_mean": round(sum(counts) / len(counts), 1), "records_per_loop_max": max(counts)}))
gc.collect()
m0 = mem()
kept = [sorted(records.read_jsonl(p), key=lambda r: r["a"]) for p in files]
gc.collect()
m1 = mem()
n = sum(len(k) for k in kept)
fb = sum(p.stat().st_size for p in files)
print(json.dumps({"measured_records": n, "file_bytes_per_record": round(fb / n),
                  "private_bytes_per_record": round((m1["private"] - m0["private"]) / n),
                  "private_MiB_delta": round((m1["private"] - m0["private"]) / MiB, 1)}))
