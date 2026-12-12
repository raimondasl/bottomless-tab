"""The fix trial (oracle_fix_trial.py) on the review's far-mode rows of test_prior_mode_between_kronrod_nodes_is_found:
err of the current code and of the trial, and whether P is unchanged.

Transcribes the review verifier's inline command; its output is fix_trial_farmode_out.txt.
usage: uv run python fix_trial_farmode.py"""
import sys, importlib.util, os, warnings
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "..", "..", "..", "tests"))  # repo root / tests
from test_oracle_hardening import far_modes_instance
from bottomless.oracle import Oracle
spec = importlib.util.spec_from_file_location("oracle_fix_trial", HERE + "/oracle_fix_trial.py")
fx = importlib.util.module_from_spec(spec); sys.modules["oracle_fix_trial"] = fx; spec.loader.exec_module(fx)
for args in [("gaussian", 3000.0, 2836.5057, 6.0), ("gaussian", 3000.0, 2836.5057, 4.0), ("laplace", 3e4, 3e4, 5.0)]:
    inst = far_modes_instance(*args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        P0, e0 = Oracle(inst).class_probs(np.zeros((1, 3)))
        P1, e1 = fx.Oracle(inst).class_probs(np.zeros((1, 3)))
    print(args, "current err %.2e, fix-trial err %.2e, P equal %s" % (e0[0], e1[0], np.array_equal(P0, P1)))
