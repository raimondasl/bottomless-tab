"""Larger independent sample: old vs new class_probs on 100,000 more SCM rows per card (separate seed label), with the
same path instrumentation as compare.py. usage: big.py n card ...  -> big.jsonl"""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from threadpoolctl import threadpool_limits
import compare as C
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
n, cards = int(sys.argv[1]), sys.argv[2:]
C._instrument()
with threadpool_limits(1):
    for iid in cards:
        inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", iid + ".json"))))
        s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-hardening-verify", "invariance-big", iid))
        res = C.run_path(inst, s.X, np.asarray(inst.thresholds))
        st, _ = C.path_stats(res, n)
        Po, Pn = C.probs(res["old"]["post"], n), C.probs(res["new"]["post"], n)
        eo, en = res["old"]["post"].err, res["new"]["post"].err
        row = {"instance": iid, "n_rows": n, "max_abs_dP": float(np.abs(Po - Pn).max()), "max_err_old": float(eo.max()),
               "max_err_new": float(en.max()), "rows_err_above_1e-14_new": int(np.sum(en > 1e-14)),
               "warn_old": res["old"]["warn"], "warn_new": res["new"]["warn"], "sec_old": round(res["old"]["sec"], 2),
               "sec_new": round(res["new"]["sec"], 2), **{k: st[k] for k in ("window_rows_differ", "scan_sequence_identical",
               "extension_rows", "extension_certified", "resolve_rows", "resolve_flagged", "locate_flagged", "kinks",
               "panels_rows_differ", "rows_panels_gt32_old", "rows_panels_gt32_new", "inf_err_rows_new", "max_trunc_rel")}}
        print(json.dumps(row), flush=True)
        with open(os.path.join(HERE, "big.jsonl"), "a") as fh:
            fh.write(json.dumps(row) + "\n")
