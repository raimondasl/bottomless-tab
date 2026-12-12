"""Kinks disabled in-process (pool-013, audit rows): for the unflagged rows with true error > 1e-9, where is the
missed root relative to the panel containing it (the node check sees only the 15 Kronrod nodes)?"""
import json, os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics"))
from common import *  # noqa
import bottomless.oracle as O
R = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "numerics", "results", "pool-013.json")))
inst = cards()["pool-013"]; X = np.array(R["X"]); Pb = np.array(R["P_brute"], dtype=float)
orig = O._LogPost.kinks
true_k = {}
lp_all = O._LogPost(inst, inst.latents_from_features(X)); o = O.Oracle(inst)
lo, hi, m, _ = o._locate(lp_all); k_all, _ = lp_all.kinks(lo, hi, o.cfg)
for cfg_name, cfg in (("default", None), ("1panel", QuadConfig(panels=1, max_panels=1))):
    O._LogPost.kinks = lambda self, lo, hi, cfg: (None, np.zeros(lo.shape[0], dtype=bool))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); P, err = O.Oracle(inst, cfg).class_probs(X)
    O._LogPost.kinks = orig
    true = np.abs(P - Pb).max(axis=1)
    sel = np.flatnonzero((true > 1e-9) & np.isfinite(err) & (true > err))
    for i in sel:
        kk = k_all[i][np.isfinite(k_all[i])]
        npan = 32 if cfg is None else 1
        pw = (hi[i] - lo[i]) / npan
        pos = [((x - lo[i]) / pw) % 1.0 for x in kk]
        print(f"{cfg_name}: row {i} true {true[i]:.2e} err {err[i]:.2e} roots {np.round(kk, 6)} position in its uniform panel "
              f"(0..1) {np.round(pos, 5)}; first Kronrod node at {(1 - O._XGK[0]) / 2:.5f} of a panel from each edge")
