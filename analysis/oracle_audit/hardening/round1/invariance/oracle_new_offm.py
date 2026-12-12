"""bottomless/oracle.py at gitsrc.NEW (607a198, hardened) with the pre-hardening exp offset (off = m), from git.

The invariance verifier made this copy with sed from the working tree, which equalled 607a198: the relative import
made absolute and the N5 offset line replaced. The code run here is that same text.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gitsrc  # noqa: E402

gitsrc.exec_into(globals(), gitsrc.NEW, "bottomless/oracle.py", [
    gitsrc.ABS_IMPORT,
    ("        off = np.maximum(m, vals.max(axis=(1, 2)))  # a node above the grid maximum must not overflow exp",
     "        off = m  # ABLATION: old offset"),
])
