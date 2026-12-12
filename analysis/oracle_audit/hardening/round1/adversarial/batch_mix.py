"""One pathological row inside a batch of normal SCM rows: does it abort the batch, slow it, or change the others?"""
import os, sys, time, warnings, json
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO)
from bottomless.oracle import Oracle, OracleError, _LogPost
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng as drng

def card(iid):
    return Instance.from_card(json.load(open(os.path.join(REPO, "instances", f"{iid}.json"))))

def child_mean(inst, z, c, zt):
    node = inst.nodes[c]; P = z[node.parents].copy(); P[node.parents.index(inst.target)] = zt
    return float(node.mechanism(P[None, :])[0])

def run(inst, X, **kw):
    t0 = time.process_time()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        try:
            P, err = Oracle(inst).class_probs(X, **kw)
        except Exception as e:  # noqa
            return None, None, f"RAISED {type(e).__name__}: {str(e)[:90]}", time.process_time() - t0
    return P, err, f"{len(wl)} warnings", time.process_time() - t0

def report(name, inst, normal, bad, pos=200):
    Pn, en, wn, tn = run(inst, normal)
    X = np.insert(normal, pos, bad, axis=0)
    Pm, em, wm, tm = run(inst, X)
    Pb, eb, wb, tb = run(inst, bad[None, :])
    line = f"{name}: normal alone {tn:.2f}s ({wn}); bad row alone: "
    line += (wb if Pb is None else f"P={Pb[0]} err={eb[0]:.1e} ({wb}, {tb:.2f}s)")
    if Pm is None:
        line += f" | MIXED BATCH {wm} -> {normal.shape[0]} normal rows lost ({tm:.2f}s)"
    else:
        keep = np.delete(np.arange(X.shape[0]), pos)
        line += (f" | mixed {tm:.2f}s ({wm}): normal rows max|dP| vs alone={np.abs(Pm[keep]-Pn).max():.1e}, identical={np.array_equal(Pm[keep], Pn)},"
                 f" normal err max {em[keep].max():.1e}; bad row in batch P={Pm[pos]} err={em[pos]:.1e}")
        _, _, ws, _ = run(inst, X, strict=True)
        line += f" | strict: {ws}"
    print(line, flush=True)

# (a) pool-035, coparent z16 huge: child 24's slope in z_y explodes (bisection depth / refine caps)
inst = card("pool-035"); thr = inst.thresholds[0]
S = inst.sample(511, drng(PUBLIC_TEST_KEY, "adv", "mix", "035"))
for z16 in (1e8, 1e12, 1e17):
    z = S.Z[0].copy(); z[16] = z16; z[24] = child_mean(inst, z, 24, z[inst.target])  # consistent: implied z_y = true z_y
    report(f"pool-035 z16={z16:g}", inst, S.X, inst.observe(z[None, :])[0])
# (b) pool-000: child 12 (linear, gaussian) observed far beyond: the posterior sits ~1e6 prior sds away
inst = card("pool-000"); S = inst.sample(511, drng(PUBLIC_TEST_KEY, "adv", "mix", "000"))
for zt in (30.0, 1e3, 1e5, 1e7):
    z = S.Z[0].copy(); z[12] = child_mean(inst, z, 12, zt); z[14] = child_mean(inst, z, 14, zt)
    report(f"pool-000 children consistent with z_y={zt:g}", inst, S.X, inst.observe(z[None, :])[0])
