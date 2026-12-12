"""Reachability of the three-root kink gap on generated (not admitted) cards: generic-generator configs whose target
children can be multi-unit mlp / quadratic products with Laplace noise. For SCM rows (public test key), count Laplace
child roots in [lo, hi] on a 200,001-point grid (plus brentq) vs the roots production's kink finder returns, and the
rows where the finder misses a root without the node check flagging the row."""
import os
import sys
import warnings

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")))  # repo root
from bottomless.generator import GeneratorConfig, generate  # noqa: E402
from bottomless.oracle import Oracle, _LogPost  # noqa: E402
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng  # noqa: E402

CFGS = {
    "lap_mlp": GeneratorConfig(n_classes=2, noise_weights={"laplace": 1.0},
                               mechanism_weights={"mlp": 1.0}),
    "lap_mix": GeneratorConfig(n_classes=2, target_noise="laplace", noise_weights={"laplace": 1.0, "gaussian": 0.5},
                               mechanism_weights={"mlp": 0.5, "product": 0.5}),
    "heavy": GeneratorConfig(n_classes=2, target_noise="laplace",
                             noise_weights={"gaussian": 1.0, "laplace": 1.0, "student_t": 1.0}, warp_prob=1.0),
}
N = 2000
for name, cfg in CFGS.items():
    for k in range(4):
        try:
            inst = generate(PUBLIC_TEST_KEY, f"adv-reach-{name}-{k}", cfg)
        except Exception as e:  # noqa: BLE001
            print(name, k, "generate failed", type(e).__name__, e); continue
        lap = [c for c in inst.children(inst.target) if inst.nodes[c].noise.family == "laplace"]
        if not lap:
            print(f"{name}-{k}: no laplace children"); continue
        S = inst.sample(N, drng(PUBLIC_TEST_KEY, "adv", "reach", name, str(k)))
        lp = _LogPost(inst, inst.latents_from_features(S.X))
        o = Oracle(inst)
        lo, hi, m, _ = o._locate(lp)
        kinks, flag = lp.kinks(lo, hi, o.cfg)
        found = np.sum(np.isfinite(kinks), axis=1) if kinks is not None else np.zeros(N, int)
        true = np.zeros(N, int)
        maxdens = 0
        for mech, fixed, j, zc, nz in [ch for ch in lp.children if ch[4].family == "laplace"]:
            for s in range(0, N, 50):
                sl = slice(s, s + 50)
                z = lo[sl, None] + (hi - lo)[sl, None] * np.linspace(0, 1, 200_001)[None, :]
                r = zc[sl, None] - mech.varying(fixed[sl], j, z)
                true[sl] += np.sum(np.sign(r[:, :-1]) * np.sign(r[:, 1:]) < 0, axis=1)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            P, err = o.class_probs(S.X)
        miss = true > found
        kinds = [(inst.nodes[c].mechanism.kind, inst.nodes[c].noise.family) for c in lap]
        print(f"{name}-{k}: laplace children {kinds}; rows {N}; max true roots/row {true.max()}; rows with >=2 roots "
              f"{int((true >= 2).sum())}; finder misses a root on {int(miss.sum())} rows, of which flagged "
              f"{int((~np.isfinite(err[miss])).sum())}; finder flag rows {int(flag.sum())}; max finite err {err[np.isfinite(err)].max():.1e}",
              flush=True)
