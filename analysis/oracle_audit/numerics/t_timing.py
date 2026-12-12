import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from reference_oracle import ReferenceOracle
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000  # the auditor's first run used 20000, the final run 2000
C = cards()
for iid in ["pool-007", "pool-009", "pool-035"]:
    inst = C[iid]
    r = derive_rng(PUBLIC_TEST_KEY, "audit", "timing", iid)
    s = inst.sample(N, r)
    t0 = time.time(); P, err, w = run_production(inst, s.X); t1 = time.time()
    print(iid, f"prod {N} rows", round(t1 - t0, 2), "s; max err", err.max(), w)
    X = s.X[:20]
    Zr = inst.latents_from_features(X)
    t0 = time.time(); ref = ReferenceOracle(inst).quadrature(X); t1 = time.time()
    print("  ref 20 rows", round(t1 - t0, 2), "s")
    t0 = time.time()
    Pb = []
    for i in range(20):
        pb, info = brute_row(inst, Zr[i]); Pb.append(pb)
    t1 = time.time()
    Pb = np.array(Pb)
    print("  brute 20 rows", round(t1 - t0, 2), "s; max|prod-ref|", np.abs(P[:20] - ref["P"]).max(), "max|prod-brute|", np.abs(P[:20] - Pb).max(), "brute_err", info["brute_err"], "width", info["width"])
