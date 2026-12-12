import time, warnings
from vcommon import *
for nm, n in [("pool-007", 5000), ("pool-009", 5000), ("pool-035", 5000), ("pool-000", 5000)]:
    inst = card(nm); s = inst.sample(n, drng(PUBLIC_TEST_KEY, "audit", "verify-n7", nm))
    t0 = time.perf_counter(); P, err = Oracle(inst).class_probs(s.X); dt = time.perf_counter() - t0
    print(f"{nm}: {n} rows in {dt:.2f}s = {1e3*dt/n:.3f} ms/row -> 1e6 rows ~ {dt/n*1e6/60:.1f} min; max err {err.max():.1e}")
