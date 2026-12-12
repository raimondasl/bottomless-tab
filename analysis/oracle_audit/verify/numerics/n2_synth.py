"""N2: a narrow dominant spike that is not the coarse-grid max. Own synthetic card, own brute force."""
import sys, warnings, math
from vcommon import *
from bottomless.scm import Node
from bottomless.components import Mechanism, Noise, Warp
sys.path.insert(0, os.path.join(REPO, "tests"))
from reference_oracle import ReferenceOracle

def make(b, c, A=6.3, sd_t=2.0, thr=0.5):
    nodes = [Node([], None, Noise("gaussian", 1.0)),
             Node([0], Mechanism("linear", 1, {"w": [0.0], "b": 0.0}), Noise("gaussian", sd_t)),
             Node([1], Mechanism("tanh", 1, {"w": [b], "b": -b * c}, 0.0, A), Noise("gaussian", 1.0))]
    return Instance("synthetic-n2", "classification", 2, nodes, 1, [thr], [0, 2])

def brute(b, c, A=6.3, sd_t=2.0, thr=0.5):
    # log posterior: N(z;0,sd_t) * N(0 - A tanh(b(z-c)); 0, 1); exact pieces with a dense grid around c
    lp = lambda z: -0.5 * (z / sd_t) ** 2 - 0.5 * (A * np.tanh(b * (z - c))) ** 2
    w = 60.0 / b
    edges = sorted({-40.0, c - w, c + w, thr, 40.0})
    tot = {0: [], 1: []}
    for a, e in zip(edges[:-1], edges[1:]):
        n = 2_000_001 if (e - a) <= 2 * w + 1e-12 else 400_001
        g = np.linspace(a, e, n)
        v = lp(g)
        wts = np.full(n, (e - a) / (n - 1)); wts[0] *= .5; wts[-1] *= .5
        k = 0 if e <= thr + 1e-15 else 1
        tot[k].append(logsumexp(v + np.log(wts)))
    L0, L1 = logsumexp(tot[0]), logsumexp(tot[1])
    return math.exp(L0 - logsumexp([L0, L1]))

for b, c in [(8192, 0.06), (2048, 0.01), (2048, 0.03), (512, 0.06), (8192, 0.0137), (2048, 0.031)]:
    inst = make(b, c)
    X = np.array([[0.3, 0.0]])  # node 0 arbitrary (mu=0 regardless), child observed at 0
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        P, err = Oracle(inst).class_probs(X)
    tb = brute(b, c)
    try:
        ref = ReferenceOracle(inst).quadrature(X, cdf_points=np.array([0.5]))
        refP = ref.get("P", ref.get("probs"))
        refs = f"{np.asarray(refP).ravel()[0]:.6f}" if refP is not None else str(list(ref.keys()))
    except Exception as e:
        refs = f"EXC {type(e).__name__}"
    print(f"b={b} c={c} sd/slope={1/(6.3*b):.2e}  prod P0={P[0,0]:.6f} err={err[0]:.1e} warn={len(wl)}  brute P0={tb:.6f}  ref={refs}  |dP|={abs(P[0,0]-tb):.3f}")
