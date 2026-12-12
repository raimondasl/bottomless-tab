"""Single-threaded class_probs CPU time, old (HEAD) vs hardened oracle, 20,000 SCM rows per admitted card.
usage: timing.py reps card ...   (old and new alternate within each rep; min over reps reported)"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))  # round1/: oracle_old
from threadpoolctl import threadpool_limits
import oracle_old as O
import bottomless.oracle as N
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
reps, cards, n = int(sys.argv[1]), sys.argv[2:], 20000
with threadpool_limits(1):
    for iid in cards:
        inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", iid + ".json"))))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-hardening-verify", "invariance", inst.instance_id))
        t = {"old": [], "new": []}
        w = {"old": [], "new": []}
        for r in range(reps):
            for tag, mod in ((("old", O), ("new", N)) if r % 2 == 0 else (("new", N), ("old", O))):
                t0, w0 = time.process_time(), time.perf_counter()
                mod.Oracle(inst).class_probs(s.X)
                t[tag].append(time.process_time() - t0); w[tag].append(time.perf_counter() - w0)
        row = {"instance": iid, "n": n, "reps": reps, "cpu_old": t["old"], "cpu_new": t["new"], "wall_old": w["old"], "wall_new": w["new"],
               "ms_row_old": 1e3 * min(t["old"]) / n, "ms_row_new": 1e3 * min(t["new"]) / n, "ratio_cpu_min": min(t["new"]) / min(t["old"]),
               "ratio_wall_min": min(w["new"]) / min(w["old"])}
        print(json.dumps(row), flush=True)
        with open(os.path.join(HERE, "timing.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
