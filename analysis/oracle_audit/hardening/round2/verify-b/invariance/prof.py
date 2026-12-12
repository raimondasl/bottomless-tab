"""Where r3's extra time goes on a cheap card: cProfile of r3 and r1 class_probs on the same 20k rows.
usage: uv run python prof.py CARD"""
import cProfile, io, json, os, pstats, sys
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, HERE)
from threadpoolctl import threadpool_limits
import bottomless.oracle as N
import oracle_r1 as R1
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
card = sys.argv[1]
inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{card}.json"))))
X = inst.sample(20000, rng(PUBLIC_TEST_KEY, "oracle-r2-verify-b", "invariance", "n20000", inst.instance_id)).X
with threadpool_limits(1):
    for tag, mod in (("r1", R1), ("r3", N), ("r1", R1), ("r3", N)):
        pr = cProfile.Profile(); pr.enable(); mod.Oracle(inst).class_probs(X); pr.disable()
    for tag, mod in (("r1", R1), ("r3", N)):
        pr = cProfile.Profile(); pr.enable(); mod.Oracle(inst).class_probs(X); pr.disable()
        s = io.StringIO(); pstats.Stats(pr, stream=s).sort_stats("tottime").print_stats(14)
        print(f"===== {tag}"); print("\n".join(l for l in s.getvalue().splitlines() if l.strip())[:3500])
