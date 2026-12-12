"""Edge-inclusive node check vs a steep Laplace child: the root found to machine precision is a panel edge, and the
residual there is up to slope x ulp(z), which can exceed tiny = 1e-9 b. Does the new check flag correct rows (a
loud false positive)? Compare round 1 (no edges in the check)."""
import importlib.util, os, sys, warnings, numpy as np
from scipy import integrate, stats
from bottomless.components import Mechanism, Noise
from bottomless.oracle import Oracle
from bottomless.scm import Instance, Node
spec = importlib.util.spec_from_file_location("oracle_r1", os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_r1_mod.py"))
R1 = importlib.util.module_from_spec(spec); sys.modules["oracle_r1"] = R1; spec.loader.exec_module(R1)
for w in (1e4, 1e6, 1e8, 1e10):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [1.0], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([1], Mechanism("linear", 1, {"w": [w], "b": 0.0}), Noise("laplace", 1.0))]
    inst = Instance("steep-laplace", "classification", 2, nodes, 1, [0.3], [0, 2])
    g = np.random.default_rng(5)
    z0 = g.uniform(-2, 2, 40)
    X = np.column_stack([g.normal(size=40), w * z0 + g.laplace(0, 0.7, 40)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = Oracle(inst).class_probs(X)
        P1, e1 = R1.Oracle(inst).class_probs(X)
    print(f"w={w:g}: new flagged {int(np.isinf(err).sum())}/40 over budget {int((~(err <= 1e-8)).sum())}; "
          f"round1 flagged {int(np.isinf(e1).sum())}/40; max|P-P1| on rows both finite "
          f"{np.nanmax(np.abs(P - P1)[np.isfinite(err) & np.isfinite(e1)]) if (np.isfinite(err) & np.isfinite(e1)).any() else float('nan'):.2e}")
