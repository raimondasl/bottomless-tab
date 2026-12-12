"""zones() memory scales with rows x sharp units (about 20 edges each) because every edge is built before the
max_refine_points check: one more point of the scaling curve (H = 8000 sharp units, 128 rows), tracemalloc peak."""
import time, tracemalloc, warnings
import numpy as np
from mem_wide_units import card
from bottomless.oracle import Oracle
inst = card(8000, "gaussian", True)
X = np.tile(np.array([[0.0, 0.4, 0.0]]), (128, 1))
tracemalloc.start(); t0 = time.process_time()
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    P, err = Oracle(inst).class_probs(X)
peak = tracemalloc.get_traced_memory()[1] / 2 ** 20
print(f"H=8000 sharp units, 128 rows: flagged {int((~(err <= 1e-8)).sum())}/128; peak traced {peak:.0f} MiB "
      f"({peak * 1024 / (128 * 8000):.2f} KiB per row x unit), {time.process_time() - t0:.1f} s CPU")
