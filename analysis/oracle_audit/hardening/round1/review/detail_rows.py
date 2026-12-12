"""On SCM rows of every admitted card (public test key): how many rows take the cell-by-cell path, max slope ratio rho,
max err, and whether any row is flagged."""
import json, glob
import numpy as np
from bottomless.oracle import Oracle, _LogPost
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng
for f in sorted(glob.glob("instances/*.json")):
    inst = Instance.from_card(json.load(open(f)))
    X = inst.sample(5000, rng(PUBLIC_TEST_KEY, "review-detail", inst.instance_id if hasattr(inst, "instance_id") else f)).X
    o = Oracle(inst)
    calls = {"n": 0, "rows": 0}
    orig = Oracle._resolve
    def spy(self, lp, rows, *a, **k):
        calls["n"] += 1; calls["rows"] += rows.size
        return orig(self, lp, rows, *a, **k)
    Oracle._resolve = spy
    rho_max = 0.0
    orig_sr = Oracle._slope_ratio
    def sr(self, lp, half, step):
        global rho_max
        out = orig_sr(self, lp, half, step); rho_max = max(rho_max, float(out.max(initial=0.0))); return out
    Oracle._slope_ratio = sr
    P, err = o.class_probs(X, strict=True)
    Oracle._resolve, Oracle._slope_ratio = orig, orig_sr
    print(f"{f}: detail rows {calls['rows']} (calls {calls['n']}), rho max {rho_max:.3f}, err max {err.max():.1e}")
