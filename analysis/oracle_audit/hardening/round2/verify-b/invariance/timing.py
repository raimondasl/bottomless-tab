"""CPU timing without instrumentation, one process at a time: r1 (607a198) and r3 (working tree) in ABBA order
(r1, r3, r3, r1, ...) PAIRS times, then r0 (b3782e1) once. Same rows as inv.py (PUBLIC_TEST_KEY, label
"oracle-r2-verify-b"). process_time per run, single-threaded.

usage: uv run python timing.py CARD N PATH PAIRS     appends one JSON line to timing.jsonl
"""
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

from threadpoolctl import threadpool_limits  # noqa: E402

import bottomless.oracle as N  # noqa: E402
import oracle_r0 as R0  # noqa: E402
import oracle_r1 as R1  # noqa: E402
from bottomless.scm import Instance  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng  # noqa: E402


def main():
    card_id, n, path, pairs = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4])
    oracle_path = os.path.join(REPO, "bottomless", "oracle.py")
    h0 = hashlib.sha256(open(oracle_path, "rb").read()).hexdigest()
    inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{card_id}.json"))))
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-r2-verify-b", "invariance", f"n{n}", inst.instance_id))
    X = s.X
    brk = s.Z[:, inst.target][:, None]
    mods = {"r3": N, "r1": R1, "r0": R0}
    seq = ["r1", "r3", "r3", "r1"] * pairs + ["r0"]
    cpu = {"r3": [], "r1": [], "r0": []}
    wall = {"r3": [], "r1": [], "r0": []}
    with threadpool_limits(1):
        for tag in seq:
            t0, w0 = time.process_time(), time.perf_counter()
            if path == "class":
                mods[tag].Oracle(inst).class_probs(X)
            else:
                mods[tag].Oracle(inst).posterior(X, breaks=brk)
            cpu[tag].append(time.process_time() - t0)
            wall[tag].append(time.perf_counter() - w0)
    h1 = hashlib.sha256(open(oracle_path, "rb").read()).hexdigest()
    out = {"card": card_id, "n": n, "path": path, "pairs": pairs, "cpu": cpu, "wall": wall,
           "oracle_sha_start": h0, "oracle_sha_end": h1,
           "min": {k: min(v) for k, v in cpu.items()}, "median": {k: float(np.median(v)) for k, v in cpu.items()},
           "sum": {k: sum(v) for k, v in cpu.items()}}
    line = json.dumps(out)
    print(line, flush=True)
    with open(os.path.join(HERE, os.environ.get("TIMING_OUT", "timing.jsonl")), "a") as fh:
        fh.write(line + "\n")


if __name__ == "__main__":
    main()
