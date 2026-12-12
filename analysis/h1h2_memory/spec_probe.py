"""Memory probe for the per-loop overhead beside the records (no record is read): every loop spec of the two committed
configs pinned as the runner pins it (``h1h2._pin``'s shape), round-tripped through JSON as spec.json is read, with a
loop.json and ``loop_summary.loop_keys``; meta.json's start block (every spec again); and the per-loop line
(``loop_line(committed(loop_row(...)))``) of loops generated in memory by ``h1h2.dense_loop_factory`` (the generator
function only; nothing is written and the dry run is not run).

    uv run python <this>
"""
from __future__ import annotations

import gc
import json
import sys
import tracemalloc
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from analysis import h1h2  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from harness import config, records  # noqa: E402

specs = []
for run in h1h2.INPUT_RUNS:
    cfg = config.load_config(h1h2.CONFIGS[run])
    specs += [h1h2._pin(s) for s in cfg.loops]
print(json.dumps({"loops_in_configs": len(specs)}))
texts = [json.dumps(s.to_json(), indent=1) for s in specs]
print(json.dumps({"spec_json_bytes_mean": round(sum(map(len, texts)) / len(texts))}))
info_text = json.dumps({"loop_id": "x" * 44, "exit_reason": "done", "exit_detail": None, "done": True,
                        "truncated": False, "K_reached": 100, "attempts": 150, "valid": 100, "accepted": 12,
                        "failures": 50, "final_incumbent": 143, "sigma0_ll": 0.5, "sigma0_err": 0.25, "T_0": 0.5,
                        "tier_mismatches": 0, "sandbox_check": {"status": "complete", "agree": True, "n_checked": 3,
                                                                "evaluator": "sandbox"}}, indent=1)

gc.collect()
tracemalloc.start()
b0 = tracemalloc.get_traced_memory()[0]
kept = [(json.loads(t), json.loads(info_text), ls.loop_keys(json.loads(t))) for t in texts]
b1 = tracemalloc.get_traced_memory()[0]
meta_start = {"loops": {s.loop_id: {**s.to_json(), "experiment_key_id": config.experiment_key_id(s)} for s in specs}}
meta = json.loads(json.dumps({"start": meta_start}))
del meta_start
gc.collect()
b2 = tracemalloc.get_traced_memory()[0]
tracemalloc.stop()
print(json.dumps({"per_loop_spec_info_keys_bytes": round((b1 - b0) / len(texts)),
                  "all_loops_spec_info_keys_MiB": round((b1 - b0) / 2**20, 1),
                  "meta_start_block_MiB": round((b2 - b1) / 2**20, 1)}))

# per-loop lines: dense_loop_factory's records for the luna specs at n = 20,000 and the TPE specs (in memory)
make = h1h2.dense_loop_factory()
sel = [s for s in specs if h1h2.side_of(s.to_json()) in ("luna", "tpe")][:60]
loops = []
for s in sel:
    recs, info, _ = make(s, h1h2.SYNTHETIC_SEED)
    recs = json.loads("[" + ",".join(records.dumps(r) for r in recs) + "]")
    loops.append(ls.LoopLog("synthetic", Path("."), s.to_json(), info, recs, ls.loop_keys(s.to_json())))
run = ls.RunLog("synthetic", Path("."), Path("."), None, None, [], [], loops)
gc.collect()
tracemalloc.start()
b0 = tracemalloc.get_traced_memory()[0]
lines = [ls.loop_line(ls.committed(ls.loop_row(lg, run, {}))) for lg in loops]
b1, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()
print(json.dumps({"lines": len(lines), "records_per_loop_mean": round(sum(len(lg.records) for lg in loops) / len(loops), 1),
                  "line_bytes_retained_mean": round((b1 - b0) / len(lines)),
                  "line_json_bytes_mean": round(sum(len(json.dumps(x)) for x in lines) / len(lines)),
                  "transient_peak_MiB": round((peak - b0) / 2**20, 2)}))
