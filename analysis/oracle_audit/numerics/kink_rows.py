import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from err_honesty import *
iid = "pool-013"
R = json.load(open(os.path.join(OUT, "results", f"{iid}.json")))
inst = cards()[iid]
X = np.array(R["X"]); Pb = np.array(R["P_brute"]); cats = np.array(R["cats"])
P0, e0 = run(inst, X, QuadConfig())
P1, e1 = run(inst, X, QuadConfig(), no_kinks=True)
true1 = np.abs(P1 - Pb).max(1); true0 = np.abs(P0 - Pb).max(1)
idx = np.flatnonzero((true1 > 1e-13) & (true1 > e1))
print("rows under-reported with kinks off:", idx.size, "of", len(X))
for i in idx[np.argsort(-true1[idx])][:12]:
    print(i, cats[i], "true(no kinks) %.2e est %.2e | with kinks: true %.2e est %.2e" % (true1[i], e1[i], true0[i], e0[i]), "P", P1[i].round(8), Pb[i].round(8))
tiny = np.flatnonzero((e1 < 1e-20) & (true1 > 1e-13))
print("rows with est < 1e-20 but true > 1e-13:", tiny.size)
for i in tiny[:5]:
    print(i, cats[i], true1[i], e1[i], P1[i], Pb[i])
