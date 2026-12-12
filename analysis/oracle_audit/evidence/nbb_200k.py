"""PLAN G0 criterion 1, item 4, as written: "models trained on 200k rows do not beat Bayes", on admitted cards.

The test suite's version (tests/test_risk.py::test_no_model_beats_bayes_on_sampled_labels) trains on 50k rows,
uses random-menu instances only, and is deselected by default (pytest addopts -m 'not slow').
Here: HistGradientBoosting trained on 200k rows of an admitted card, scored on 200k fresh rows with sampled labels;
paired per-row difference d = logloss(model) - logloss(oracle P); one-sided check mean(d) > -3 SE.
Usage: uv run python nbb_200k.py <card> [n_train] [n_test]
"""

import json
import sys
import time
import warnings

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from bottomless import risk
from bottomless.oracle import Oracle
from bottomless.scm import Instance
from bottomless.seeds import PUBLIC_TEST_KEY, rng

warnings.filterwarnings("error", message=".*estimated error above.*")
path = sys.argv[1]
n_train = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
n_test = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000
inst = Instance.from_card(json.load(open(path)))
train = inst.sample(n_train, rng(PUBLIC_TEST_KEY, "audit", "evidence", "nbb", inst.instance_id, "train"))
test = inst.sample(n_test, rng(PUBLIC_TEST_KEY, "audit", "evidence", "nbb", inst.instance_id, "test"))
t0 = time.perf_counter()
model = HistGradientBoostingClassifier(max_iter=1000, learning_rate=0.05, max_leaf_nodes=63, early_stopping=True,
                                       validation_fraction=0.1, n_iter_no_change=30, random_state=0)
model.fit(train.X, train.y)
t_fit = time.perf_counter() - t0
F = model.predict_proba(test.X)
P, err = Oracle(inst).class_probs(test.X)
out = {"card": path, "n_train": n_train, "n_test": n_test, "hgb_iters": int(model.n_iter_), "fit_s": round(t_fit, 1)}
for name in ("log_loss", "error", "brier"):
    d = risk.SAMPLED[name](test.y, F) - risk.SAMPLED[name](test.y, P)
    m, se = risk.mean_and_se(d)
    out[name] = {"model_sampled": float(risk.SAMPLED[name](test.y, F).mean()),
                 "bayes_sampled": float(risk.SAMPLED[name](test.y, P).mean()),
                 "diff": m, "se": se, "z": m / se, "beats_bayes_at_3se": bool(m < -3 * se)}
    ex = risk.EXACT[name](P, F) - risk.EXACT[name](P, P)
    out[name]["exact_excess_risk"] = float(ex.mean())
print(json.dumps(out, indent=1))
