import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from err_honesty import *
iid = "pool-013"
R = json.load(open(os.path.join(OUT, "results", f"{iid}.json")))
inst = cards()[iid]
X = np.array(R["X"])[[42]]; Pb = np.array(R["P_brute"])[42]
orc = O.Oracle(inst)
lp = O._LogPost(inst, inst.latents_from_features(X))
lo, hi, m = orc._locate(lp)
k = lp.kinks(lo, hi)
print("hull", lo, hi, "kinks", k[0][~np.isnan(k[0])], "threshold", inst.thresholds)
br = np.broadcast_to(np.asarray(inst.thresholds), (1, 1))
for P in (32, 64, 128, 256, 512, 1024, 2048):
    res = orc._fine(lp, lo, hi, m, br, None, False, P)
    print(P, "cdf", repr(res["cdf"][0, 0]), "err", res["err"][0], "true", abs(res["cdf"][0, 0] - Pb[0]))
# where is the kink relative to the panel grid?
kk = k[0][~np.isnan(k[0])][0]
for P in (32, 2048):
    pos = (kk - lo[0]) / ((hi[0] - lo[0]) / P)
    print(P, "kink at panel coordinate", pos)
