"""Which arrays does _resolve build for the wide-mlp row? Spy on _mlp_hidden sizes, the bisection depth and the
cells that are live."""
import os, sys, warnings, tracemalloc
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mem_wide2 import make  # noqa (runs nothing with no argv)
import bottomless.oracle as O
sizes = []
orig = O._mlp_hidden
def spy(mech, fixed, j, z):
    out = orig(mech, fixed, j, z); sizes.append(out.size); return out
O._mlp_hidden = spy
H = int(sys.argv[1])
base = make(H, 0.0, 1000.0)
S = base.sample(1, np.random.default_rng(11))
inst = make(H, float(S.Z[0, 1]) + 2e-4, 1000.0)
tracemalloc.start()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P, err = O.Oracle(inst).class_probs(S.X)
print("peak MiB", tracemalloc.get_traced_memory()[1] / 2**20, "largest _mlp_hidden array (floats)", max(sizes), "x8B MiB", max(sizes) * 8 / 2**20, "calls", len(sizes))
