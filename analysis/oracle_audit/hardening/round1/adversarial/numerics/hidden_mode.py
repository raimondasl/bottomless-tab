"""Demonstrate (or rule out) a posterior mode outside production's mass window on admitted cards.

Mechanism: production's coarse window is centred on mu(x) and widened only while an EDGE value is within
40 nats of the window max. A saturating child mechanism (mlp/tanh) whose transition lies beyond the window
gives a likelihood that is flat inside the window and rises outside it, so a dominant far mode can sit
beyond the edges without ever triggering a widening. The fine stage only integrates [lo, hi], so its
error estimate cannot see the missing mass.

For pool-029 / pool-035: push one target parent so that mu(x) is far from the mlp child's tanh centre,
then put the mlp child's observed value C units beyond its range (favouring the far side).
Scans (mu, C) and reports production vs brute force vs reference, plus production's err and warnings.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
from bottomless.oracle import _LogPost  # noqa: E402
from reference_oracle import ReferenceOracle  # noqa: E402


def mu_of(inst, z):
    tn = inst.nodes[inst.target]
    return float(tn.mechanism(z[tn.parents][None, :])[0])


def set_mu(inst, z, target_mu):
    """Move one target parent so that mu(x) = target_mu (scan + bisection over each parent in turn)."""
    tn = inst.nodes[inst.target]
    for p in tn.parents:
        vals = np.linspace(-60, 60, 24001)
        Z = np.tile(z, (vals.size, 1))
        Z[:, p] = vals
        m = tn.mechanism(Z[:, tn.parents])
        d = m - target_mu
        idx = np.nonzero(np.sign(d[:-1]) * np.sign(d[1:]) <= 0)[0]
        if idx.size:
            # the crossing with the smallest |parent value|
            i = idx[np.argmin(np.abs(vals[idx]))]
            a, b = vals[i], vals[i + 1]
            for _ in range(80):
                c = 0.5 * (a + b)
                zc = z.copy(); zc[p] = c
                if np.sign(mu_of(inst, zc) - target_mu) == np.sign(d[i]):
                    a = c
                else:
                    b = c
            out = z.copy(); out[p] = 0.5 * (a + b)
            return out, p
    return None, None


def main():
    C = cards()
    ref_cache = {}
    for iid, child in (("pool-029", 20), ("pool-029", 22), ("pool-035", 21), ("pool-035", 23)):
        inst = C[iid]
        t = inst.target
        s = inst.nodes[t].noise.sd
        node = inst.nodes[child]
        r = derive_rng(PUBLIC_TEST_KEY, "audit", "hidden", iid)
        Zpop, _ = simulate(inst, 2000, r)
        sd_par = Zpop.std(0)
        base = Zpop[0].copy()
        ref = ReferenceOracle(inst)
        # which side does the child's value range favour? f(-inf) vs f(+inf)
        f_lo = child_value(inst, base, child, -200.0)
        f_hi = child_value(inst, base, child, 200.0)
        print(f"\n{iid} child {child}: f(-inf)={f_lo:.3f} f(+inf)={f_hi:.3f} noise sd {node.noise.sd:.3f} prior sd {s:.3f}"
              f" threshold {inst.thresholds[0]:.4f}")
        for target_mu in (-5.0, -8.0, -12.0, -20.0, 5.0, 8.0, 12.0, 20.0):
            z1, p = set_mu(inst, base, target_mu)
            if z1 is None:
                print("  cannot reach mu", target_mu)
                continue
            # favour the side opposite to mu: if mu < 0, favour z -> +inf (value beyond f(+inf))
            far_val = f_hi if target_mu < 0 else f_lo
            near_val = f_lo if target_mu < 0 else f_hi
            direction = np.sign(far_val - near_val)
            for Cbeyond in (2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0):
                z2 = z1.copy()
                z2[child] = far_val + direction * Cbeyond
                X = inst.observe(z2[None, :])
                Zr = inst.latents_from_features(X)
                try:
                    Pp, ep, w = run_production(inst, X)
                    prod = f"P1={Pp[0, 1]:.6g} err={ep[0]:.1e} warn={len(w)}"
                    lp = _LogPost(inst, Zr)
                    lo, hi, m = Oracle(inst)._locate(lp)[:3]
                    win = f"[{lo[0]:.2f},{hi[0]:.2f}]"
                except Exception as e:  # noqa: BLE001
                    Pp = None
                    prod = f"EXC {type(e).__name__}: {str(e)[:60]}"
                    win = "-"
                Pb, info = brute_row(inst, Zr[0])
                try:
                    q = ref.quadrature(X)
                    refs = f"{q['P'][0, 1]:.6g}"
                except Exception as e:  # noqa: BLE001
                    refs = f"EXC {type(e).__name__}"
                bs = "-" if Pb is None else f"{Pb[1]:.6g}"
                modes = "" if Pb is None else f"modes(z,rel nats)={[(round(a, 2), round(b, 1)) for a, b in zip(info['mode_z'], info['mode_v'])]}"
                dP = "" if (Pb is None or Pp is None) else f"|dP|={abs(Pp[0, 1] - Pb[1]):.2e}"
                zscore = Cbeyond / node.noise.sd
                print(f"  mu={target_mu:6.1f} (parent {p}={z1[p]:.2f}, {abs(z1[p] - Zpop[:, p].mean()) / sd_par[p]:.1f} sd) child beyond range by {Cbeyond:5.1f} ({zscore:5.1f} noise sd):"
                      f" prod {prod} window {win} | brute P1={bs} | ref P1={refs} {dP} {modes}")


if __name__ == "__main__":
    main()
