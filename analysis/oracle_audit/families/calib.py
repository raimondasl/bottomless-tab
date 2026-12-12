"""Calibration of the oracle against sampled labels on fresh streams (read-only).
Bounded z for sum(y - P) overall and per probability decile, and the label-free check E[1{z<=t}] - P."""
import json, sys
import numpy as np
from bottomless.scm import Instance
from bottomless.oracle import Oracle
from bottomless.seeds import rng, PUBLIC_TEST_KEY

ids = sys.argv[1].split(","); N = int(sys.argv[2]); reps = int(sys.argv[3])
for iid in ids:
    inst = Instance.from_card(json.load(open(f"instances/{iid}.json")))
    zs = []
    allP, ally = [], []
    for r in range(reps):
        s = inst.sample(N, rng(PUBLIC_TEST_KEY, "audit", "families", "calib", iid, str(r)))
        P, err = Oracle(inst).class_probs(s.X)
        p1 = P[:, 1]
        zs.append(float((s.y - p1).sum() / np.sqrt((p1 * (1 - p1)).sum())))
        allP.append(p1); ally.append(s.y)
    p1 = np.concatenate(allP); y = np.concatenate(ally)
    ztot = float((y - p1).sum() / np.sqrt((p1 * (1 - p1)).sum()))
    q = np.quantile(p1, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q, p1, side="right") - 1, 0, 9)
    zdec = [round(float((y[b == k] - p1[b == k]).sum() / np.sqrt((p1[b == k] * (1 - p1[b == k])).sum())), 2) for k in range(10)]
    print(iid, "per-rep z", [round(z, 2) for z in zs], "pooled z %.2f (n=%d)" % (ztot, y.size), "decile z", zdec,
          "label mean %.5f  P mean %.5f" % (y.mean(), p1.mean()), flush=True)
