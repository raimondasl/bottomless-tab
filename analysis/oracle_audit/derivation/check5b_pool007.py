"""Replicate the one |z| > 4 residual-mean statistic (pool-007 node 16, Laplace) with fresh seeds, 4e6 rows."""
import json, os, sys
import numpy as np
from scipy import stats
sys.path.insert(0, os.path.dirname(__file__))
from indep import Card
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
path = "instances/pool-007.json"
inst = Instance.from_card(json.load(open(path)))
C = Card(path)
sums = np.zeros(C.d); sq = np.zeros(C.d); N = 0; e16 = []
for chunk in range(8):
    s = inst.sample(500_000, rng(PUBLIC_TEST_KEY, "audit", "derivation-resid-rep", "pool-007", str(chunk)))
    E = np.stack([s.Z[:, j] - C.mean_of(j, s.Z) for j in range(C.d)], axis=1)
    sums += E.sum(axis=0); sq += (E**2).sum(axis=0); N += E.shape[0]
    e16.append(E[:, 16])
sd = np.array([n["noise"]["sd"] for n in C.nodes])
mz = sums / N / (sd / np.sqrt(N))
e16 = np.concatenate(e16)
print(json.dumps({"N": N, "node16_mean_z": float(mz[16]), "node16_ks_p": float(stats.kstest(e16, C.dists[16].cdf).pvalue),
                  "all_nodes_max_abs_mean_z": float(np.max(np.abs(mz))), "argmax": int(np.argmax(np.abs(mz))),
                  "rms_mean_z": float(np.sqrt(np.mean(mz**2)))}))
