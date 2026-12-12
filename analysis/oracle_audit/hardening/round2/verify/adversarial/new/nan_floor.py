"""Round-off floor NaN: _magnitude multiplies a saturated unit's slope (exactly 0) by the size of its pre-activation
terms; when |coparent| x |W| overflows to inf that is 0 x inf = NaN, the row's err becomes NaN and posterior() raises
FloatingPointError for the WHOLE call (it checks np.isnan(err) before flagging). (a) synthetic card, tanh and mlp
children with a coparent; (b) admitted cards with one feature set to +-1.7e308 / 1e308 (finite)."""
import json, os, sys, warnings
import numpy as np
from bottomless.components import Mechanism, Noise
from bottomless.scm import Instance, Node
from bottomless.oracle import Oracle
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", ".."))  # repo root

def run(inst, X, label):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            with np.errstate(all="ignore"):
                P, e = Oracle(inst).class_probs(X)
            return f"{label}: returned, bad row P={P[0]} err={e[0]:.1e}; normal rows err max {e[1:].max():.1e}"
        except Exception as ex:  # noqa
            return f"{label}: RAISED {type(ex).__name__}: {str(ex)[:80]} -> all {X.shape[0]} rows lost"

for kind in ("tanh", "mlp", "threshold"):
    if kind == "mlp":
        mech = Mechanism("mlp", 2, {"W": [[1.0, -0.5], [10.0, 3.0]], "c": [0.1, -0.2], "v": [1.0, 0.7]})
    else:
        mech = Mechanism(kind, 2, {"w": [1.0, 10.0], "b": 0.0})
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.7], "b": 0.0}), Noise("gaussian", 1.0)),
             Node([2, 1], mech, Noise("gaussian", 0.5))]
    inst = Instance(f"adv-nan-{kind}", "classification", 2, nodes, 2, [0.1], [0, 1, 3])
    S = inst.sample(32, np.random.default_rng(2))
    for v in (1e300, 1e307, 1.7e308, -1.7e308):
        X = S.X.copy(); X[0, 1] = v
        print(f"(a) {kind} child, coparent = {v:g}: " + run(inst, X, "batch of 32"), flush=True)
for iid in ("pool-007", "pool-013", "pool-029", "pool-035"):
    inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{iid}.json"))))
    S = inst.sample(32, drng(PUBLIC_TEST_KEY, "r2verify", "nan", iid))
    bad = []
    for k in range(S.X.shape[1]):
        for v in (1.7e308, -1.7e308, 1e308, -1e308):
            X = S.X.copy(); X[0, k] = v
            msg = run(inst, X, f"col {k} = {v:g}")
            if "RAISED" in msg:
                bad.append(msg)
    print(f"(b) {iid}: {len(bad)} of {S.X.shape[1] * 4} single-feature rows kill a batch of 32", flush=True)
    for m in bad[:4]:
        print("    " + m)
