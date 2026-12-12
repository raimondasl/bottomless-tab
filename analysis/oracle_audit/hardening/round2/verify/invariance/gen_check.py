"""Extra: interactions.make_instance (now class_probs(strict=True)) with the public test key gives the same cards
under the round-2 oracle as under round 1 (607a198) patched in."""
import os, sys, time
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..")))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # oracle_r1 (607a198, from git)
from threadpoolctl import threadpool_limits
import bottomless.families.interactions as I
import bottomless.oracle as N
import oracle_r1 as R1
from bottomless.seeds import PUBLIC_TEST_KEY
ids = [f"inv-check-{k:03d}" for k in range(int(sys.argv[1]))]
out = {}
with threadpool_limits(1):
    for tag, cls in (("r2", N.Oracle), ("r1", R1.Oracle)):
        I.Oracle = cls
        t0 = time.process_time()
        for iid in ids:
            try:
                inst = I.make_instance(PUBLIC_TEST_KEY, iid)
                out[(tag, iid)] = (inst.card_hash(), inst.meta["attempt"], inst.meta["stats"]["calib_r2_lin"])
            except Exception as e:  # noqa: BLE001
                out[(tag, iid)] = f"{type(e).__name__}: {e}"
        print(tag, f"{time.process_time() - t0:.1f} s", flush=True)
same = sum(out[("r2", i)] == out[("r1", i)] for i in ids)
for i in ids:
    print(i, out[("r2", i)], "SAME" if out[("r2", i)] == out[("r1", i)] else f"DIFF r1={out[('r1', i)]}")
print(f"{same} of {len(ids)} identical")
