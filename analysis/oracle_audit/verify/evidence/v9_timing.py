"""Skeptic re-check of V9: production oracle seconds per row, single-threaded, on chosen admitted cards.
Usage: uv run python v9_timing.py <n_rows> instances/pool-007.json ...
"""

import json
import sys
import time

from threadpoolctl import threadpool_limits

from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

n = int(sys.argv[1])
with threadpool_limits(limits=1):
    for path in sys.argv[2:]:
        inst = Instance.from_card(json.load(open(path)))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "audit", "verify-evidence", "timing", inst.instance_id))
        t0, c0 = time.perf_counter(), time.process_time()
        P, err = Oracle(inst).class_probs(s.X)
        sec, cpu = time.perf_counter() - t0, time.process_time() - c0
        print(json.dumps({"card": path, "family": inst.family, "rows": n, "wall_s": round(sec, 2), "cpu_s": round(cpu, 2),
                          "wall_min_per_1e6": round(sec / n * 1e6 / 60, 1), "cpu_min_per_1e6": round(cpu / n * 1e6 / 60, 1),
                          "err_max": float(err.max())}), flush=True)
