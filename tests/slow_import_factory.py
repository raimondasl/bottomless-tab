"""A host factory whose module takes 4 s to import (tests of the host worker's warm-up, §12 A14).

The import sleeps in every process that imports it: the test process, and each host worker that unpickles the
factory. A worker that imported it inside a trial would spend the trial's deadline on it.
"""

from __future__ import annotations

import time

from loop_fakes import Sleeper

NAME = "test-slow-import"
IMPORT_S = 4.0

time.sleep(IMPORT_S)


def slow_import_factory(params: dict, seed: int):
    return Sleeper(0.0, 0.0)
