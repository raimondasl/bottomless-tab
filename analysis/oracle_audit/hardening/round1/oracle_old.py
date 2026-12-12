"""bottomless/oracle.py at gitsrc.OLD (b3782e1, the pre-hardening oracle), loaded from git at import time.

``import oracle_old`` replaces the verifiers' copy of that file, made by ``git show b3782e1:bottomless/oracle.py`` with
``from .scm import Instance`` made absolute; the code run here is that same text.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gitsrc  # noqa: E402

gitsrc.exec_into(globals(), gitsrc.OLD, "bottomless/oracle.py", [gitsrc.ABS_IMPORT])
