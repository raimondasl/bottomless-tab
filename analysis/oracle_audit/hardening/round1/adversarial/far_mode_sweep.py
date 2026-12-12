"""N1 adversarial: sweep the far mode's weight continuously through the transition (relative mass 1e-15 .. 1) and its
distance, so some rows put a far mode with small but non-negligible mass just beyond what the window would scan.
Truth: the audit's brute force (rigorous tail-bound window, analytic width bound, Simpson + Richardson) and the
(fixed) reference oracle. Pass: |dP| <= max(1e-9, err) or the row is flagged / raises."""
import os, sys, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "numerics"))
from common import *  # noqa
from hidden_mode import set_mu
from reference_oracle import ReferenceOracle
C = cards()
n = silent = flagged = raised = 0; worst = 0.0
for iid, child in (("pool-029", 20), ("pool-035", 23), ("pool-035", 21)):
    inst = C[iid]; ref = ReferenceOracle(inst)
    r = derive_rng(PUBLIC_TEST_KEY, "adv", "farsweep", iid)
    Zpop, _ = simulate(inst, 50, r)
    for k, target_mu in enumerate((-8.0, -12.0, -16.0, 8.0, 12.0, 16.0)):
        base = Zpop[k].copy()
        z1, p = set_mu(inst, base, target_mu)
        if z1 is None:
            continue
        f_lo, f_hi = child_value(inst, base, child, -200.0), child_value(inst, base, child, 200.0)
        far, near = (f_hi, f_lo) if target_mu < 0 else (f_lo, f_hi)
        sgn = np.sign(far - near)
        Xs = []
        for beyond in np.linspace(5.0, 120.0, 47):
            z2 = z1.copy(); z2[child] = far + sgn * beyond
            Xs.append(inst.observe(z2[None, :])[0])
        Xs = np.array(Xs)
        try:
            with warnings.catch_warnings(record=True) as wl:
                warnings.simplefilter("always"); P, err = Oracle(inst).class_probs(Xs)
        except Exception as e:  # noqa
            print(f"{iid} child {child} mu {target_mu}: batch raised {type(e).__name__}: {e}"); raised += len(Xs); continue
        Zr = inst.latents_from_features(Xs)
        for i in range(len(Xs)):
            Pb, info = brute_row(inst, Zr[i])
            try:
                q = ref.quadrature(Xs[i:i + 1]); Pr = q["P"][0]
            except Exception:  # noqa
                Pr = None
            truth = Pb if Pb is not None else Pr
            if truth is None:
                print(f"{iid} mu {target_mu} row {i}: no truth"); continue
            n += 1
            d = float(np.abs(P[i] - truth).max())
            fl = not np.isfinite(err[i])
            flagged += fl
            if d > 1e-9 and d > err[i] and not fl:
                silent += 1
                print(f"SILENT {iid} child {child} mu {target_mu} beyond {np.linspace(5,120,47)[i]:.1f}: P={P[i]} truth={truth} err={err[i]:.1e} modes={info.get('mode_z') if Pb is not None else '-'}")
            if not fl:
                worst = max(worst, d)
            if Pr is not None and Pb is not None and np.abs(Pr - Pb).max() > 1e-9:
                print(f"  note: brute vs reference disagree on {iid} mu {target_mu} row {i}: {Pb} vs {Pr}")
        print(f"{iid} child {child} mu={target_mu}: 47 rows, max|dP| unflagged so far {worst:.2e}, P1 range "
              f"[{P[:,1].min():.3g}, {P[:,1].max():.3g}], flagged={int((~np.isfinite(err)).sum())}, max finite err={err[np.isfinite(err)].max():.1e}", flush=True)
print(f"rows={n} silent={silent} flagged={flagged} raised={raised} worst unflagged |dP|={worst:.2e}")
