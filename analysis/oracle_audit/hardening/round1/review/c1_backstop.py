"""With the hidden-pair bisection reverted (scratch copy), does the node check flag the close-kink rows?"""
import sys, warnings, pathlib
R = pathlib.Path(sys.argv[1]); sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "tests"))
src = (R / "bottomless" / "oracle.py").read_text(encoding="utf-8")
assert "sr, si = np.nonzero(hides(fa, fb, tv))" in src
import bottomless.oracle as bo
import numpy as np
from test_oracle_hardening import two_root_instance, two_root_truth
from helpers import make_rng
mode = sys.argv[2]
if mode == "revert":  # patch the method source in memory: no hidden-pair bisection
    import types, inspect, textwrap
    code = textwrap.dedent(inspect.getsource(bo._LogPost.kinks)).replace("np.nonzero(hides(fa, fb, tv))", "np.nonzero(hides(fa, fb, tv) & False)")
    ns = {}; exec(code, bo.__dict__, ns); bo._LogPost.kinks = ns["kinks"]
n_flag = n_bad_silent = n = 0
for d in (1e-3, 2e-3, 0.05):
    g = make_rng("hardening", "kinks", str(d))
    for c in g.uniform(-0.5, 0.5, 6):
        inst = two_root_instance(c, c + 0.4)
        X = np.array([[0.0, d * d]])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            P, err = bo.Oracle(inst).class_probs(X)
        t = two_root_truth(c, d, c + 0.4)
        n += 1; n_flag += np.isinf(err[0]); n_bad_silent += (abs(P[0, 0] - t) > 1e-10) and err[0] <= 1e-8
print(mode, f"rows {n}, flagged {n_flag}, silently wrong >1e-10: {n_bad_silent}")
