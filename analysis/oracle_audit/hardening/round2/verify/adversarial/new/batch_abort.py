"""Row isolation under huge finite features: for each admitted card, 63 SCM rows plus one row whose feature k is set to
v (|v| up to 1e300, finite), for every feature and v. Records: the call raises (which row kills the batch), normal rows
change vs alone, the bad row's err. Also posterior with breaks (PIT path) and moments."""
import json, os, sys, time, warnings
import numpy as np
from bottomless.oracle import Oracle, OracleError
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..", "..", ".."))  # repo root
ids = sys.argv[1:]
VALS = (1e300, -1e300, 1e200, -1e200, 1e155, 1e100, 1e30, -1e30, 1e15)
for iid in ids:
    inst = Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{iid}.json"))))
    S = inst.sample(64, drng(PUBLIC_TEST_KEY, "r2verify", "abort", iid))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P0, e0 = Oracle(inst).class_probs(S.X[1:])
    n_raise, n_changed, n_flag, n_ok, msgs = 0, 0, 0, 0, {}
    for k in range(S.X.shape[1]):
        for v in VALS:
            X = S.X.copy(); X[0, k] = v
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with np.errstate(all="ignore"):
                        P, e = Oracle(inst).class_probs(X)
            except Exception as ex:  # noqa
                n_raise += 1
                key = f"{type(ex).__name__}: {str(ex)[:70]}"
                msgs.setdefault(key, []).append((k, v))
                continue
            if np.abs(P[1:] - P0).max() > 1e-15 or np.any(np.isnan(P[1:])):
                n_changed += 1
            if not e[0] <= 1e-8:
                n_flag += 1
            else:
                n_ok += 1
    print(f"{iid}: {S.X.shape[1]} features x {len(VALS)} values: batch RAISED {n_raise}, normal rows changed {n_changed}, "
          f"bad row flagged {n_flag}, bad row returned within budget {n_ok}", flush=True)
    for key, where in msgs.items():
        print(f"    {key} -> (feature col, value) {where[:6]}{' ...' if len(where) > 6 else ''}", flush=True)
