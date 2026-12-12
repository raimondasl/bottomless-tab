import os, sys, json, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from reference_oracle import ReferenceOracle
R = json.load(open(os.path.join(OUT, "results", "pool-007.json")))
inst = cards()["pool-007"]
for k, v in R["ref_exc"].items():
    if "ValueError" in v:
        X = np.array(R["X"])[[int(k)]]
        print("row", k, R["cats"][int(k)], "P_prod", R["P_prod"][int(k)], "P_brute", R["P_brute"][int(k)])
        try:
            ReferenceOracle(inst).quadrature(X)
        except Exception:
            traceback.print_exc(limit=-2)
        break
