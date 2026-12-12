"""Memory probe for analysis/h1h2_check.py's shape (no record is read): a fresh interpreter importing it (stdlib
only), 1,560 spec.json-sized objects kept for 480 of them (``scan`` keeps the selected specs), and 480 sequential reads
of a worst-case proposals.jsonl (151 records at the text caps, written by record_probe.py into this probe's scratch
folder) through its own ``read_committed_jsonl``, each loop's records dropped after its values are taken, as
``loop_values`` does.

    uv run python <this> <workdir>
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from record_probe import MiB, mem  # noqa: E402  (ctypes + harness.records: numpy is imported here, not by the check)

print(json.dumps({"before_import": {k: round(v / MiB, 1) for k, v in mem().items()}}))
from analysis import h1h2_check as chk  # noqa: E402

work = Path(sys.argv[1]) / "files"
big = sorted(work.glob("llm_failed_train-*.jsonl"))[:1][0]
spec_text = json.dumps({"k%03d" % i: "v" * 12 for i in range(60)}, indent=1)  # ~1.8 KB, the mean spec.json size
gc.collect()
m0 = mem()
kept_specs = [json.loads(spec_text) for _ in range(1560)][:480]
vals = []
for _ in range(480):
    recs = chk.read_committed_jsonl(big)
    vals.append((recs[0]["V_ll"], recs[-1]["V_ll"], len(recs)))
    del recs
gc.collect()
m1 = mem()
print(json.dumps({"records_per_loop": vals[0][2], "file_MiB": round(big.stat().st_size / MiB, 2),
                  "private_MiB_before": round(m0["private"] / MiB, 1), "private_MiB_after": round(m1["private"] / MiB, 1),
                  "peak_commit_MiB": round(m1["peak_commit"] / MiB, 1), "peak_ws_MiB": round(m1["peak_ws"] / MiB, 1)}))
