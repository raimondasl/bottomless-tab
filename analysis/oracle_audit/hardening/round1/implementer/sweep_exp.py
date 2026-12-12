import sys, time, os, importlib.util, warnings
import numpy as np
from scipy import integrate, stats
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))  # repo root
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "tests"))
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
from helpers import GENERATED, make_rng
from bottomless.generator import generate
from bottomless.seeds import PUBLIC_TEST_KEY
import importlib.util as _u
_s = _u.spec_from_file_location("oracle_exp", os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_exp.py")); O = _u.module_from_spec(_s); sys.modules["oracle_exp"] = O; _s.loader.exec_module(O)
_argv = sys.argv; sys.argv = sys.argv[:1]
from synthetic_narrow_peak import make
sys.argv = _argv
from threadpoolctl import threadpool_limits
warnings.simplefilter("ignore")
# truth for the narrow-peak card: prior N(0, 2), child tanh(b (z - c)) observed at 0 with sd 1/6.3, threshold 0.5
def truth(b, c):
    s, sig = 2.0, 1 / 6.3
    f = lambda z: stats.norm.pdf(z, 0, s) * np.exp(-0.5 * (np.tanh(b * (z - c)) / sig) ** 2)
    w = 60 / (6.3 * b)
    cuts = sorted([-30, c - w, c, c + w, 0.5, 30])
    parts = [integrate.quad(f, a, e, limit=1000, epsabs=1e-300, epsrel=1e-13)[0] for a, e in zip(cuts[:-1], cuts[1:])]
    below = sum(p for p, e in zip(parts, cuts[1:]) if e <= 0.5)
    return below / sum(parts)
cases = [(b, c) for b in (16, 32, 64, 128, 256, 512, 2048, 8192) for c in (0.06, 0.01, 0.03, 0.0137, 0.2, 0.47, 0.5)]
T = {k: truth(*k) for k in cases}
sharp = generate(PUBLIC_TEST_KEY, "test-sharp", GENERATED["sharp"]); Xs = sharp.sample(2000, make_rng("calib", "sharp")).X
heavy = generate(PUBLIC_TEST_KEY, "test-heavy", GENERATED["heavy"]); Xh = heavy.sample(2000, make_rng("calib", "heavy")).X
Pref_s = O.Oracle(sharp, O.QuadConfig(tol=1e-14, panels=256)).class_probs(Xs)[0]
combos = [tuple(map(float, c.split(":"))) for c in sys.argv[1].split(",")]
with threadpool_limits(1):
    for tvf, ptv in combos:
        cfg = O.QuadConfig(tv_frac=tvf, panel_tv=ptv)
        t0 = time.process_time(); P, e = O.Oracle(sharp, cfg).class_probs(Xs); ts = time.process_time() - t0
        t0 = time.process_time(); O.Oracle(heavy, cfg).class_probs(Xh); th = time.process_time() - t0
        worst, dishonest = 0.0, 0
        for (b, c), tr in T.items():
            inst = make(b=b, centre=c)
            Pn, en = O.Oracle(inst, cfg).class_probs(inst.observe(np.array([[0.0, 0.0, 0.0]])))
            d = abs(Pn[0, 0] - tr); worst = max(worst, d)
            if d > 1e-12 and d > en[0]:
                dishonest += 1
                print(f"    under-reported: b={b} c={c} |dP|={d:.1e} err={en[0]:.1e}")
        print(f"tv_frac={tvf} panel_tv={ptv}: sharp {ts:.2f}s (max|dP| vs refined {np.abs(P - Pref_s).max():.1e}), heavy {th:.2f}s | narrow peaks: max|dP| {worst:.1e}, rows with |dP| > err: {dishonest}", flush=True)
