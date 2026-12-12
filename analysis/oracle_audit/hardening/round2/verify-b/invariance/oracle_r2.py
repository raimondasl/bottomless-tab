"""bottomless/oracle.py at r2 (the round-2 implementer's code, never committed), rebuilt at import time.

r2 is the round 2-b oracle (r3) with ../r2.patch applied (see gitsrc.py). Replaces the verifier's copy of the
round-2 snapshot (``oracle_r2.py``, with ``from .scm import Instance`` made absolute); the text is the same.
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # round2/: gitsrc
import gitsrc  # noqa: E402

gitsrc.exec_into(globals(), "r2", "bottomless/oracle.py", [gitsrc.ABS_IMPORT])
