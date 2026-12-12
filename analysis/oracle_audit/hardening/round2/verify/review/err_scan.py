"""Largest err (now including the round-off floor) on many public-key SCM rows per admitted card: could the floor push
an extreme SCM row of a large private set over the budget (an OracleError that aborts a T run)?"""
import json, sys, time, warnings, numpy as np
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng
cards = sys.argv[1].split(",")
n = int(sys.argv[2])
for iid in cards:
    inst = Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text()))
    o = Oracle(inst)
    t0 = time.process_time()
    emax, n12, n10, nflag = 0.0, 0, 0, 0
    for k in range(n // 50_000):
        s = inst.sample(50_000, rng(PUBLIC_TEST_KEY, "oracle-r2-verify", "review", "errscan", iid, str(k)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = o.class_probs(s.X)
        emax = max(emax, float(err.max()))
        n12 += int((err > 1e-12).sum()); n10 += int((err > 1e-10).sum()); nflag += int((~(err <= 1e-8)).sum())
    print(f"{iid}: rows {n} max err {emax:.3e} rows>1e-12 {n12} rows>1e-10 {n10} over budget {nflag} cpu {time.process_time()-t0:.1f}s", flush=True)
