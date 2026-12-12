"""bottomless/oracle.py at r1 (607a198, the round-1 hardening commit), loaded from git at import time.

Replaces the verifier's copy (``git show 607a198:bottomless/oracle.py`` with ``from .scm import Instance`` made
absolute); the code run here is that same text.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))  # round2/: gitsrc
import gitsrc  # noqa: E402

gitsrc.exec_into(globals(), "r1", "bottomless/oracle.py", [gitsrc.ABS_IMPORT])
