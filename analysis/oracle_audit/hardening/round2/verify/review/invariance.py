"""Round 2 vs round 1 (607a198) on SCM rows: class_probs and the PIT path, max |dP|, and CPU (min of 2 alternating)."""
import importlib.util, json, os, sys, time, warnings, numpy as np
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, rng
spec = importlib.util.spec_from_file_location("oracle_r1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_r1_mod.py"))
R1 = importlib.util.module_from_spec(spec); sys.modules["oracle_r1"] = R1; spec.loader.exec_module(R1)
n = int(sys.argv[2])
for iid in sys.argv[1].split(","):
    inst = Instance.from_card(json.loads((REPO_ROOT / "instances" / f"{iid}.json").read_text()))
    s = inst.sample(n, rng(PUBLIC_TEST_KEY, "oracle-r2-verify", "review", "inv", iid))
    br = s.Z[:, inst.target][:, None]
    t = {"new": [], "r1": []}
    for rep in range(2):
        for name, cls in (("r1", R1.Oracle), ("new", Oracle)):
            t0 = time.process_time(); P, err = cls(inst).class_probs(s.X); t[name].append(time.process_time() - t0)
            if name == "new": Pn, en = P, err
            else: Po, eo = P, err
    pn = Oracle(inst).posterior(s.X, breaks=br).cdf[:, 0]
    po = R1.Oracle(inst).posterior(s.X, breaks=br).cdf[:, 0]
    print(f"{iid}: max|dP| {np.abs(Pn-Po).max():.2e} identical {np.array_equal(Pn, Po)} PIT max|d| {np.abs(pn-po).max():.2e} "
          f"err new {en.max():.2e} r1 {eo.max():.2e} cpu r1 {min(t['r1']):.2f} new {min(t['new']):.2f}", flush=True)
