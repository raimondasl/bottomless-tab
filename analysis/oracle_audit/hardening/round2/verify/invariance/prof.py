"""cProfile r1 vs r2 class_probs on one card: where the time goes (cumulative seconds of the oracle's own functions)."""
import cProfile, json, os, pstats, sys, io
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # oracle_r1 (607a198, from git)
from threadpoolctl import threadpool_limits
import bottomless.oracle as N
import oracle_r1 as R1
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
card, n, path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{card}.json"))))
s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-r2-verify", "invariance", f"n{n}", inst.instance_id))
brk = np.asarray(inst.thresholds) if path == "class" else s.Z[:, inst.target][:, None]
with threadpool_limits(1):
    for tag, mod in (("r1", R1), ("r2", N)):
        mod.Oracle(inst).posterior(s.X[:512], breaks=brk if brk.ndim == 1 else brk[:512])  # warm
        pr = cProfile.Profile()
        pr.enable()
        mod.Oracle(inst).posterior(s.X, breaks=brk)
        pr.disable()
        st = pstats.Stats(pr)
        rows = []
        for (f, l, name), (cc, nc, tt, ct, callers) in st.stats.items():
            if "oracle" in f:
                rows.append((ct, tt, name))
        rows.sort(reverse=True)
        print(tag, "total", f"{st.total_tt:.2f}", " ".join(f"{nm}:{ct:.2f}/{tt:.2f}" for ct, tt, nm in rows[:14]))
