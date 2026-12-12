"""bottomless/oracle.py at r3 (round 2-b) with the review verifier's fix trial, built from git at import time.

Replaces the verifier's ``oracle_fix_trial.py``: r3 with ``from .scm import Instance`` made absolute and the two
round-off slope lines replaced (a unit's slope taken as min(1, 16 dens / |W|) at every node); the text is the same.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # round2/: gitsrc
import gitsrc  # noqa: E402

gitsrc.exec_into(globals(), "r3", "bottomless/oracle.py", [gitsrc.ABS_IMPORT,
                  ('slope = np.minimum(1.0 - np.tanh(P @ W + c) ** 2, 16.0 * dens[:, None] / np.abs(W[j]))',
                   'slope = np.minimum(1.0, 16.0 * dens[:, None] / np.abs(W[j]))  # FIX TRIAL: any transition in the bulk'),
                  ('out = np.minimum(slope, 16.0 * dens / abs(w[j])) * out + 1.0',
                   "out = np.minimum(1.0 if mech.kind == 'tanh' else 0.25, 16.0 * dens / abs(w[j])) * out + 1.0  # FIX TRIAL")])
