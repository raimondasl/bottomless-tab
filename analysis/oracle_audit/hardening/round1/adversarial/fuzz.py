"""Random small synthetic cards (pass Instance.validate) + adversarial rows; hardened oracle vs the reference oracle
(QUADPACK, tests/reference_oracle.py) and, where the reference raises, flags or disagrees, the audit's brute force.
Records candidates: |dP| > 1e-9 against every available truth, |dP| > err, err finite, no exception.
Usage: fuzz.py seed0 seed1 out.jsonl"""
import json
import os
import sys
import time
import warnings

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics"))
from common import brute_row  # noqa: E402

sys.path.insert(0, os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "..")), "tests"))  # repo root / tests
from reference_oracle import ReferenceOracle  # noqa: E402

from bottomless.components import Mechanism, Noise  # noqa: E402
from bottomless.oracle import Oracle  # noqa: E402
from bottomless.scm import Instance, Node  # noqa: E402


def rnoise(r):
    fam = str(r.choice(["gaussian", "laplace", "student_t"]))
    sd = float(np.exp(r.uniform(np.log(0.05), np.log(2.0))))
    return Noise(fam, sd, float(r.uniform(3.0, 12.0)) if fam == "student_t" else None)


def rmech(r):
    kind = str(r.choice(["linear", "tanh", "threshold", "mlp", "mlp", "product", "product"]))

    def sgn():
        return float(r.choice([-1.0, 1.0]))

    if kind == "linear":
        return Mechanism("linear", 2, {"w": [sgn() * float(np.exp(r.uniform(-1.5, 2.5))), float(r.normal())],
                                       "b": float(r.normal())})
    if kind in ("tanh", "threshold"):
        k = sgn() * float(np.exp(r.uniform(-1, 3.5)))
        return Mechanism(kind, 2, {"w": [k, float(r.normal())], "b": float(r.normal()) * abs(k) * 0.5}, 0.0,
                         float(np.exp(r.uniform(-1, 1.5))))
    if kind == "mlp":
        H = int(r.integers(2, 5))
        W = np.vstack([np.array([sgn() * float(np.exp(r.uniform(-2, 3.5))) for _ in range(H)]), r.normal(size=H)])
        c = -W[0] * r.normal(scale=1.0, size=H)
        v = np.array([sgn() * float(np.exp(r.uniform(-2, 1.5))) for _ in range(H)])
        return Mechanism("mlp", 2, {"W": W.tolist(), "c": c.tolist(), "v": v.tolist()})
    pairs = [[0, 0, sgn() * float(np.exp(r.uniform(-2, 2)))]]
    if r.uniform() < 0.5:
        pairs.append([0, 1, float(r.normal())])
    return Mechanism("product", 2, {"w": [float(r.normal()) * 2, float(r.normal())], "b": float(r.normal()),
                                    "pairs": pairs})


def rcard(seed):
    r = np.random.default_rng(seed)
    nch = int(r.integers(1, 4))
    tfam = str(r.choice(["gaussian", "laplace"]))
    nodes = [Node([], None, Noise("gaussian", 1.0)), Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [float(r.normal())], "b": 0.0}),
                  Noise(tfam, float(np.exp(r.uniform(np.log(0.2), np.log(2.0))))))]
    for _ in range(nch):
        nodes.append(Node([2, 1], rmech(r), rnoise(r)))
    thr = sorted(r.normal(scale=0.7, size=int(r.integers(1, 3))).tolist())
    inst = Instance(f"fuzz-{seed}", "classification", len(thr) + 1, nodes, 2, thr, [0, 1] + list(range(3, 3 + nch)))
    return inst, r


def fvals(inst, c, z, zrow):
    node = inst.nodes[c]
    M = np.tile(zrow[node.parents], (z.size, 1))
    M[:, 0] = z
    return node.mechanism(M)


def rows_for(inst, r):
    S = inst.sample(8, r)
    Z = [S.Z[i].copy() for i in range(8)]
    kids = inst.children(2)
    for i in range(12):
        z = S.Z[i % 8].copy()
        c = int(r.choice(kids))
        mode = i % 3
        g = np.linspace(-6, 6, 24001)
        f = fvals(inst, c, g, z)
        if mode == 0:  # child consistent with a far z (conflict with the prior)
            z[c] = float(fvals(inst, c, np.array([r.uniform(-8, 8)]), z)[0])
        elif mode == 1:  # child just inside a local extremum of its mechanism (close kink pairs, near-tangent)
            d = np.diff(np.sign(np.diff(f)))
            ext = np.flatnonzero(d != 0) + 1
            if ext.size:
                k = int(r.choice(ext))
                gap = float(np.exp(r.uniform(np.log(1e-6), np.log(1e-2))))
                z[c] = float(f[k]) + (gap if d[k - 1] > 0 else -gap)  # inside the min (d>0) / below the max (d<0)
            else:
                z[c] = float(f[int(r.integers(0, g.size))])
        else:  # beyond the range
            sd = inst.nodes[c].noise.sd
            z[c] = float(f.max() + r.uniform(0.5, 30) * sd) if r.uniform() < 0.5 else float(f.min() - r.uniform(0.5, 30) * sd)
        Z.append(z)
    return inst.observe(np.array(Z))


def main(s0, s1, out):
    fo = open(out, "a")
    stats = dict(cards=0, rows=0, silent=0, flagged=0, raised=0, ref_fail=0, no_truth=0, brute_used=0)
    t0 = time.time()
    for seed in range(s0, s1):
        inst, r = rcard(seed)
        try:
            X = rows_for(inst, r)
        except Exception:  # noqa: BLE001
            continue
        stats["cards"] += 1
        P = np.full((X.shape[0], inst.n_classes), np.nan)
        err = np.full(X.shape[0], np.nan)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                P, err = Oracle(inst).class_probs(X)
        except Exception:  # noqa: BLE001
            for i in range(X.shape[0]):  # find which rows raise
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        p, e2 = Oracle(inst).class_probs(X[i:i + 1])
                    P[i], err[i] = p[0], e2[0]
                except Exception:  # noqa: BLE001
                    stats["raised"] += 1
        ref = ReferenceOracle(inst)
        Zl = inst.latents_from_features(X)
        for i in range(X.shape[0]):
            if not np.all(np.isfinite(P[i])):
                continue
            stats["rows"] += 1
            if not np.isfinite(err[i]):
                stats["flagged"] += 1
                continue
            try:
                q = ref.quadrature(X[i:i + 1])
                Pr = q["P"][0]
                rok = (not q["flags"][0]) and q["rel_err"][0] < 1e-10 and q["tail_bound"][0] < 1e-12
            except Exception:  # noqa: BLE001
                Pr, rok = None, False
                stats["ref_fail"] += 1
            d = np.abs(P[i] - Pr).max() if Pr is not None else np.inf
            if d > 1e-9 or not rok:
                stats["brute_used"] += 1
                try:
                    Pb, info = brute_row(inst, Zl[i], max_scan=4_000_000, max_fine=2_000_000)
                except Exception:  # noqa: BLE001
                    Pb = None
                if Pb is None and Pr is None:
                    stats["no_truth"] += 1
                    continue
                db = np.abs(P[i] - Pb).max() if Pb is not None else np.inf
                dd = min(d, db)
                if dd > 1e-9 and dd > err[i]:
                    stats["silent"] += 1
                    rec = dict(seed=seed, row=i, P=P[i].tolist(), err=float(err[i]),
                               P_ref=None if Pr is None else Pr.tolist(), P_brute=None if Pb is None else Pb.tolist(),
                               d_ref=float(d), d_brute=float(db), card=inst.to_card(), x=X[i].tolist())
                    fo.write(json.dumps(rec) + "\n")
                    fo.flush()
                    kinds = [inst.nodes[c].mechanism.kind + "/" + inst.nodes[c].noise.family for c in inst.children(2)]
                    print(f"CANDIDATE seed {seed} row {i}: P={P[i]} err={err[i]:.1e} ref={Pr} brute={Pb} kinds={kinds}",
                          flush=True)
        if (seed - s0) % 25 == 24:
            print(f"seed {seed}: {stats} {time.time() - t0:.0f}s", flush=True)
    print("DONE", s0, s1, stats, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
