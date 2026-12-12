"""Label convention at the threshold (derivation lens, check (d)): class 0 is (-inf, t], so label(t) = 0 and
label(t + ulp) = 1, matching the oracle's cdf P(z <= t). Transcribed from the auditor's inline command."""
import json

import numpy as np

from bottomless.scm import Instance

inst = Instance.from_card(json.load(open("instances/pool-000.json")))
t = inst.thresholds[0]
print("label at t-ulp, t, t+ulp:", inst.label(np.array([np.nextafter(t, -np.inf), t, np.nextafter(t, np.inf)])).tolist())
