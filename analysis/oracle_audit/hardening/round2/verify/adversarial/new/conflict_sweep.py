"""Extreme conflicts on the 12 admitted cards: SCM base rows (PUBLIC_TEST_KEY) with one child, or all children, set
consistent with z_y = mu +- k prior sds (k = 20, 100, 1000, 1e4), and opposite children (half +k, half -k).
Production in one batch per card (strict off), truth = the audit's brute force (Mechanism.__call__ path, rigorous
window, Simpson + Richardson) with the reference oracle as a fallback. Silent: |dP| > 1e-8 and err <= 1e-8."""
import os, sys, time, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", "round1", "adversarial", "numerics"))  # round1/adversarial/numerics: common
from common import *  # noqa
from reference_oracle import ReferenceOracle

C = cards()
ids = sys.argv[1:] or sorted(C)
tot = dict(rows=0, silent=0, flagged=0, no_truth=0, under=0)
for iid in ids:
    inst = C[iid]; t = inst.target; kids = inst.children(t)
    r = derive_rng(PUBLIC_TEST_KEY, "r2verify", "conflict", iid)
    Z, _ = simulate(inst, 3, r)
    sd = inst.nodes[t].noise.sd
    rows, labels = [], []
    for b in range(3):
        z = Z[b]
        mu = float(inst.nodes[t].mechanism(z[inst.nodes[t].parents][None, :])[0])
        for k in (20, 100, 1000, 1e4):
            for sgn in (-1, 1):
                zt = mu + sgn * k * sd
                for c in kids:
                    z2 = z.copy(); z2[c] = child_value(inst, z, c, zt); rows.append(z2); labels.append(f"b{b} child {c} -> {sgn*k:g} sd")
                z2 = z.copy()
                for c in kids:
                    z2[c] = child_value(inst, z, c, zt)
                rows.append(z2); labels.append(f"b{b} all children -> {sgn*k:g} sd")
            if len(kids) > 1:
                z2 = z.copy()
                for i, c in enumerate(kids):
                    z2[c] = child_value(inst, z, c, mu + (1 if i % 2 else -1) * k * sd)
                rows.append(z2); labels.append(f"b{b} opposite children +-{k:g} sd")
    Zr = np.array(rows)
    X = inst.observe(Zr)
    t0 = time.process_time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P, err = Oracle(inst).class_probs(X)
    tp = time.process_time() - t0
    ref = ReferenceOracle(inst)
    Zl = inst.latents_from_features(X)
    n_s = n_f = n_nt = n_u = 0
    for i in range(len(X)):
        fl = not (err[i] <= 1e-8)
        n_f += fl
        if fl:
            continue
        try:
            Pb, info = brute_row(inst, Zl[i], max_scan=4_000_000, max_fine=2_000_000)
        except Exception as e:  # noqa
            Pb, info = None, {"reason": repr(e)[:60]}
        if Pb is None or info.get("brute_err", 1) > 1e-10:
            try:
                q = ref.quadrature(X[i:i + 1])
                Pr = q["P"][0] if (not q["flags"][0] and q["rel_err"][0] < 1e-10) else None
            except Exception:  # noqa
                Pr = None
            if Pr is None:
                n_nt += 1
                print(f"  {iid} {labels[i]}: no truth (brute: {info.get('reason', info.get('brute_err'))}); prod P={P[i]} err={err[i]:.1e}", flush=True)
                continue
            Pb = Pr
        d = float(np.abs(P[i] - Pb).max())
        if d > 1e-8:
            n_s += 1
            print(f"  SILENT {iid} {labels[i]}: P={P[i]} truth={Pb} err={err[i]:.1e} |dP|={d:.2e}", flush=True)
        elif d > 1e-10 and d > 10 * err[i]:
            n_u += 1
            print(f"  under-reported {iid} {labels[i]}: |dP|={d:.1e} err={err[i]:.1e}", flush=True)
    print(f"{iid}: rows={len(X)} flagged={n_f} silent(>1e-8)={n_s} under-reported(>1e-10, >10 err)={n_u} no_truth={n_nt} prod CPU {tp:.2f}s", flush=True)
    tot["rows"] += len(X); tot["silent"] += n_s; tot["flagged"] += n_f; tot["no_truth"] += n_nt; tot["under"] += n_u
print("TOTAL", tot)
