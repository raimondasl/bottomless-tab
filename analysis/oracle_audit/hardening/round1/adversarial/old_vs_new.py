"""Pre-hardening oracle (git HEAD) vs hardened on the new silent rows."""
import json, os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # round1/: oracle_old (b3782e1, from git)
import oracle_old
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from step_feature import make
rows = [("step laplace a=0.5 r=0 b=80 c=0.42", make(0.25, 80.0, 0.42, prior_fam="laplace"), [0.0, 0.0], [0.17307769, 0.74158313, 0.08533919]),
        ("step laplace a=0.99 r=4 b=1e6 c=0.3", make(0.495, 1e6, 0.3, prior_fam="laplace"), [0.0, 4.0], [0.00793705, 0.78677063, 0.20529232]),
        ("step gaussian a=0.99 r=1 b=1e6 c=0.4", make(0.495, 1e6, 0.4, prior_fam="gaussian"), [0.0, 1.0], [0.13240901, 0.70146969, 0.1661213])]
rec = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuzz.jsonl")) if json.loads(l)["seed"] == 1996][0]
rows.append(("fuzz seed 1996 row 2", Instance.from_card(rec["card"]), rec["x"], rec["P_brute"]))
for name, inst, x, T in rows:
    X = np.array([x]); T = np.array(T)
    out = []
    for mod in (oracle_old, None):
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            P, err = (mod.Oracle(inst) if mod else Oracle(inst)).class_probs(X)
        out.append(f"|dP|={np.abs(P[0]-T).max():.1e} err={err[0]:.1e} warn={len(wl)}")
    print(f"{name}: before: {out[0]} | after: {out[1]}")
