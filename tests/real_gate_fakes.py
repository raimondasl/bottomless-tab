"""Synthetic Bottomless-real loop records for the gates' real-data tests (``from real_gate_fakes import ...``).

A small real-shaped table under a pinned dataset's name (adult: 10,000 deduplicated rows, four features with made-up
column names, a 3,000-row test pool), served by ``realdata.RealCardData`` from memory (no download, no master seed:
the public test key), with a δ file of its own. Scripted F1 loops run on it by the loop harness itself on the fake
sandbox, each draw's context built from ``realdata.RealDataSource`` as the runner's ``_prepare_real`` builds it, so the
gates read exactly the records the harness writes for a real loop. The design config lists all 10 draws of each
(dataset, n), as the M3 configs will; only some draws' loops are run.

The harness's named streams (``harness.seeds.draw_rng``) take the real namespace ``real`` beside the SCM ones (#181's
``harness/seeds.py`` change: ``HARNESS_NAMESPACES``, the same formula), so these loops run on the real ``draw_rng``,
with nothing stood in. Nothing here reads results/, the master seed or a network.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from bottomless.seeds import PUBLIC_TEST_KEY

KEY = PUBLIC_TEST_KEY
IID = "adult"  # a pinned dataset's config id (the toy table is served under its name)
N_ROWS, MIN_TEST = 10_000, 1_000
POOL = N_ROWS - 7_000  # V 2,000, V' 2,000, train 3,000, then the test pool
DELTA = 0.001
COLUMNS = ("toycolumn_alpha", "toycolumn_beta", "toycolumn_gamma", "toycolumn_delta")  # the "original" column names
CLASSES = ("lowclass", "highclass")  # the toy's raw labels: the class names
FULL = {"F1": "all", "default": "near_delta"}  # the whole pool is the prefix here (PREREG §5.11), so fully scored
# The covertype case (a pool above m_n): prefix-scored, an accepted edit relabelled on the whole pool (PREREG.md line
# 675). The toy pool is 3,000 rows, so ``small_prefix`` scales m_n's two constants down (m_n = 1,000, below the pool),
# as tests/test_real_datasource.py does to run stage A and stage B through the harness without a 200,000-row table.
PREFIX_SCORED = {"F1": "accepted_or_near_delta", "default": "near_delta"}
SMALL_PREFIX = 1_000


def small_prefix(mp) -> None:
    """realdata's m_n constants scaled down (``mp``: a ``pytest.MonkeyPatch``), so PREREG §5.11's prefix min(pool,
    m_n) is 1,000 of the toy's 3,000 pool rows."""
    from harness import realdata

    mp.setattr(realdata, "PREFIX_FLOOR", SMALL_PREFIX)
    mp.setattr(realdata, "PREFIX_PER_N", 1)


def toy_prep(seed: int = 4):
    """A deduplicated binary task with a nominal column and a few missing cells (as adult has)."""
    from real import draws as rdraws
    from real.datasets import TargetRule
    from real.download import Table

    g = np.random.default_rng(seed)
    X = g.normal(size=(N_ROWS, 4))
    X[:, 2] = g.choice(4, size=N_ROWS, p=[0.1, 0.6, 0.2, 0.1]).astype(float)
    z = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 1.5 * X[:, 0] * X[:, 1] - 0.4 * X[:, 2]
    y = np.where(g.uniform(size=N_ROWS) < 1 / (1 + np.exp(-z)), CLASSES[1], CLASSES[0])
    X[g.choice(N_ROWS, size=N_ROWS // 100, replace=False), 3] = np.nan
    t = Table(IID, X, y, COLUMNS, ("numeric", "numeric", "nominal", "numeric"), (None, None, ("a", "b", "c", "d"), None),
              "md5")
    return rdraws.prepare(t, TargetRule("binary", positive=CLASSES[1]), "binary")


def delta_csv(path: Path, prep, delta: float = DELTA) -> Path:
    from real import delta as rdelta

    row = dict.fromkeys(rdelta.CSV_FIELDS, "") | {"dataset": IID, "data_hash": prep.data_hash,
                                                  "missing": "train_mean_mode", "delta_headroom_term": repr(delta)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rdelta.CSV_FIELDS), lineterminator="\n")
        w.writeheader()
        w.writerow(row)
    return path


def card_data(prep, tmp: Path, delta: float = DELTA):
    from harness import realdata

    return realdata.RealCardData(KEY, tables={IID: prep}, min_test=MIN_TEST,
                                 delta_csv=delta_csv(Path(tmp) / "delta_real.csv", prep, delta))


def real_cfg(K: int = 8, draws=tuple(range(10)), n_val=(200,), **over) -> dict:
    from gate_fakes import GATE_SCRIPT

    base = {"experiment": "m3-gates-test", "namespace": "real", "draws": list(draws), "instances": [IID],
            "n_val": list(n_val), "arms": ["F1"], "K": K, "max_attempts": 3 * K, "prefix_rows": POOL, "shadow_R": 0,
            "full_scoring": FULL, "loops_in_flight": 1,
            "proposer": {"label": "fake", "kind": "scripted", "params": {"script": GATE_SCRIPT}}}
    base.update(over)
    return base


def design_config(path: Path, **over) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(real_cfg(**over)), encoding="utf-8")
    return path


class RealKit:
    """Real-data loops run by the loop harness on the fake sandbox, draw by draw (``run``), under ``roots``."""

    def __init__(self, tmp: Path, data, run_id: str = "real1"):
        from gate_fakes import fixtures
        from harness.slots import SlotPool
        from loop_fakes import roots

        self.tmp, self.data, self.run_id = Path(tmp), data, run_id
        self.roots = roots(self.tmp)
        self.replies = fixtures(self.tmp / "replies")
        self.slots = SlotPool(self.tmp / "LOCAL" / "slots", token="test", runs_dirs=(self.tmp / "runs",),
                              remove_container=lambda name: None)
        self.specs: list = []

    def run(self, draws, n_val=(200,), K: int = 8, **over) -> list:
        from harness import config, runner, streams
        from harness.evaluator import FakeSandboxEvaluator
        from harness.loop import Loop, LoopEnv
        from harness.proposer import ScriptedProposer
        from harness.starter import draw_data, starter_cache

        cfg = config.parse_config(real_cfg(K=K, draws=draws, n_val=n_val, **over))
        specs, _ = runner.pin_specs(list(cfg.loops), self.data)
        ev = FakeSandboxEvaluator("test")
        local = (self.tmp / "LOCAL").resolve()
        for d in sorted({int(s.draw) for s in specs}):
            inst = self.data.instance(IID)
            src = self.data.source(inst, "real", d)
            dd, X_all = draw_data(src, self.data.key, 0)
            stream, _ = streams.open_stream(self.data.key, "real", IID, d, dd.card_hash, dd.inputs_sha256,
                                            lambda X=X_all: X, self.run_id, dd.layout, streams.streams_root(local))
            s0 = next(s for s in specs if int(s.draw) == d)
            starter = starter_cache(dd, stream, self.data.key, ev, self.slots, self.roots.raw / "draws",
                                    limits=s0.limits, predict_time=s0.predict_time, cv_seconds=s0.cv_seconds,
                                    work_root=local / "loops" / "work", ref_root=self.tmp / "no-ref-hpo")
            env = LoopEnv(self.run_id, self.roots.raw / self.run_id, local, dd, stream, starter, self.data.key, ev,
                          self.slots)
            for s in (s for s in specs if int(s.draw) == d):
                info = Loop(s, env, ScriptedProposer({"script": "gates"}, fixtures=self.replies)).run()
                assert info["done"], info
            streams.release(stream, self.run_id, delete=True)
        self.specs += specs
        return specs
