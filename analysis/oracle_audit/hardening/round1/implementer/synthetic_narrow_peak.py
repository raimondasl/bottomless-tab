"""Synthetic (NOT admitted) instance: a narrow likelihood peak between coarse-scan points, on top of a
plateau ~20 nats lower. Instance.validate() accepts it; the generator's per-child sharpness floor (0.05)
would reject it (sd/max slope = 0.005). Shows whether the coarse scan + error estimate catch a narrow
dominant peak that is not the grid maximum.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa: E402,F403
from bottomless.components import Mechanism, Noise, Warp  # noqa: E402
from bottomless.scm import Node  # noqa: E402
from reference_oracle import ReferenceOracle  # noqa: E402


def make(b=32.0, centre=0.06, A=1.0, ratio=6.3, s=2.0, thr=0.5):
    sig = A / ratio
    nodes = [
        Node([], None, Noise("gaussian", 1.0)),
        Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", s)),
        Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * centre}, shift=0.0, scale=A), Noise("gaussian", sig)),
    ]
    return Instance("synthetic-narrow", "classification", 2, nodes, 1, [thr], [0, 2])


CENTRES = (0.06, 0.05, 0.03, 0.07, 0.0)
BS = (32.0, 64.0, 128.0)
if len(sys.argv) > 1:
    BS = tuple(float(v) for v in sys.argv[1].split(","))
    CENTRES = tuple(float(v) for v in sys.argv[2].split(","))


def main():
    for centre in CENTRES:
        for b in BS:
            inst = make(b=b, centre=centre)
            # row: root 0, child observed at 0 (likelihood peak at z = centre)
            Z = np.array([[0.0, np.nan, 0.0]])
            X = inst.observe(np.nan_to_num(Z))
            P, err, w = run_production(inst, X)
            Pb, info = brute_row(inst, inst.latents_from_features(X)[0])
            try:
                q = ReferenceOracle(inst).quadrature(X)["P"][0]
            except Exception as e:  # noqa: BLE001
                q = f"EXC {type(e).__name__}"
            floor = (1.0 / 6.3) / b
            print(f"b={b:5.0f} centre={centre:.2f} sharpness sd/slope={floor:.4f}: prod P0={P[0, 0]:.6f} err={err[0]:.1e} warn={len(w)}"
                  f" | brute P0={Pb[0]:.6f} (err {info['brute_err']:.0e}) | ref P0={q if isinstance(q, str) else f'{q[0]:.6f}'}"
                  f" |dP|={abs(P[0, 0] - Pb[0]):.2e}")


if __name__ == "__main__":
    main()
