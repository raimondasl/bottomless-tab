import sys, time, os, importlib.util
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "tests"))
from helpers import GENERATED, make_rng
from bottomless.generator import generate
from bottomless.seeds import PUBLIC_TEST_KEY
from bottomless import oracle as O
from threadpoolctl import threadpool_limits
H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(H)); import gitsrc  # the saved HEAD copy oracle_orig.py was bottomless/oracle.py at b3782e1
mod = gitsrc.load_module("bottomless.oracle_orig", gitsrc.OLD, "bottomless/oracle.py")
n = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
with threadpool_limits(1):
    for name, cfg in GENERATED.items():
        inst = generate(PUBLIC_TEST_KEY, f"test-{name}", cfg)
        s = inst.sample(n, make_rng("calib", name))
        res = {}
        for tag, Orc in (("orig", mod.Oracle), ("new", O.Oracle)):
            t0 = time.process_time()
            if inst.task == "classification":
                P, err = Orc(inst).class_probs(s.X)
            else:
                P = np.column_stack(Orc(inst).moments(s.X)[:2]); err = np.zeros(1)
            res[tag] = (time.process_time() - t0, P, err)
        lp = O._LogPost(inst, inst.latents_from_features(s.X[:512]))
        lo, hi, m, info = O.Oracle(inst)._locate(lp)
        o = O.Oracle(inst)
        # rho distribution
        print(f"{name}: orig {res['orig'][0]:.2f}s new {res['new'][0]:.2f}s  max|dP| {np.abs(res['orig'][1]-res['new'][1]).max():.1e} "
              f"err new {res['new'][2].max():.1e} refined {None if info['refined'] is None else np.sum(np.isfinite(info['refined']).any(1))}", flush=True)
