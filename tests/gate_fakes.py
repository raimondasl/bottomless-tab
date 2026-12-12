"""Synthetic loop records for the gate tests (``from gate_fakes import ...``): two scripted F1 loops (n = 200 and 2,000; R = 3 shadow sets, so both fit the small private set)
on one draw of the public test key's generated instance, run by the loop harness itself on the fake sandbox
(``loop_fakes.LoopKit``), so the gates read exactly the records the harness writes, and the run config they came
from as the design grid of the shared loop sample. Nothing touches the real LOCAL, results/, the master seed or a
network; no record of a real loop is read.
"""

from __future__ import annotations

import json
from pathlib import Path

from harness.proposer import FIXTURES

GATE_SCRIPT = "gates"


def logistic(C: float) -> str:
    """A scripted reply: the standardised logistic regression at C (the fake sandbox ignores its seed)."""
    return (f'SUMMARY: logistic regression with C = {C}\n\n```python\n'
            f'# fake-sandbox: {{"model": "logistic", "params": {{"C": {C}}}}}\n'
            'from sklearn.linear_model import LogisticRegression\nfrom sklearn.pipeline import make_pipeline\n'
            'from sklearn.preprocessing import StandardScaler\n\n\ndef fit(X, y, seed):\n'
            f'    return make_pipeline(StandardScaler(), LogisticRegression(C={C}, max_iter=5000)).fit(X, y)\n\n\n'
            'def predict_proba(model, X):\n    return model.predict_proba(X)\n```\n')


# The fake sandbox reads each code block's directive as data (harness.evaluator.FAKE_MODELS); "lgbm" with
# colsample_bytree < 1 depends on the seed, so fresh seeds give different replays. With the replies below the loop
# at n = 200 accepts a chain of three edits (C = 0.3, 0.25, 0.2) and the loop at n = 2,000 a chain of two (C = 0.3,
# 0.35); the first edit (C = 0.3, from the starter) is the same train.py in both loops (checked 2026-10-12).
EXTRA = {
    "logistic_c025.md": logistic(0.25), "logistic_c035.md": logistic(0.35), "logistic_c02.md": logistic(0.2),
    "logistic_c04.md": logistic(0.4), "logistic_c028.md": logistic(0.28), "logistic_c015.md": logistic(0.15),
    "lgbm_col.md": ('SUMMARY: LightGBM with column subsampling\n\n```python\n'
                    '# fake-sandbox: {"model": "lgbm", "params": {"n_estimators": 80, "num_leaves": 7, '
                    '"learning_rate": 0.05, "colsample_bytree": 0.5}}\n'
                    'from lightgbm import LGBMClassifier\n\n\ndef fit(X, y, seed):\n'
                    '    return LGBMClassifier(n_estimators=80, num_leaves=7, learning_rate=0.05, colsample_bytree=0.5,\n'
                    '                          random_state=seed, n_jobs=1, verbose=-1).fit(X, y)\n\n\n'
                    'def predict_proba(model, X):\n    return model.predict_proba(X)\n```\n'),
}
REPLIES = ["valid_logistic_c.md", "logistic_c025.md", "lgbm_col.md", "logistic_c035.md", "syntax_error.md",
           "logistic_c02.md", "logistic_c04.md", "train_error.md", "logistic_c028.md", "logistic_c015.md"]


def fixtures(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name in REPLIES:
        text = EXTRA.get(name) or (FIXTURES / name).read_text(encoding="utf-8")
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
    (folder / f"{GATE_SCRIPT}.json").write_text(json.dumps({"replies": [{"file": f} for f in REPLIES]}),
                                                encoding="utf-8")
    return folder


def spec_over(K: int = 8) -> dict:
    return {"n_val": [200, 2000], "K": K, "max_attempts": 3 * K, "prefix_rows": 2000, "shadow_R": 3}


# The gate runners' loop filter for the fixture's loops (common.in_scope): scripted, K = 8 (D1, as the default), and no
# proposer model. The settings' defaults take the luna F1 grid (D1, K = 100, gpt-6-luna; freeze-list row 47) only.
FIXTURE_SCOPE = {"proposer_kinds": ("scripted",), "Ks": (8,), "proposer_models": None}


def h285_spec(spec, factor: float = 0.303):
    """The spec a loop of the same design pins on the 285H (as runner.pin_specs and config scale it)."""
    from dataclasses import replace

    from harness import machines

    return replace(spec, machine="h285", machine_time_factor=factor,
                   limits=machines.scale_limits(spec.limits, factor),
                   predict_time=machines.scale_predict_time(spec.predict_time, factor),
                   cv_seconds=machines.scale_seconds(spec.cv_seconds, factor))


# The shared loop sample's design grid in these tests: the fixture's config with the pilot namespace's two draws (0
# and 1) at n = 200 and 2,000, of which the fixture runs draw 0. The default seed samples draw 1 at n = 200, so the
# tests pass SAMPLE_SEED (the settings' loop_sample_seed): the first of a fixed list of seed strings under which the
# sample is draw 0 in both cells, i.e. exactly the fixture's two loops. It depends only on the instance id and the n
# values (common.loop_sample), never on a record.
DESIGN_DRAWS = [0, 1]


def _sample_seed() -> str:
    from types import SimpleNamespace

    from gates import common
    from loop_fakes import IID

    grid = [SimpleNamespace(instance_id=IID, n_val=n, draw=d, loop_id=f"n{n}-d{d}") for n in (200, 2000)
            for d in DESIGN_DRAWS]
    return next(s for s in (f"bottomless-gates-test-loop-sample-{i}" for i in range(1000))
                if common.loop_sample(grid, s) == ["n200-d0", "n2000-d0"])


SAMPLE_SEED = _sample_seed()


def design_config(path: Path, K: int = 8, **over) -> Path:
    """The fixture's run config as a file (``loop_fakes.config_dict`` with ``source_run``'s settings and draws 0 and 1,
    unless ``over`` says otherwise; ``proposer=None`` drops the fixture's proposer, for ``proposers``): a design grid
    for the gates' shared loop sample (``--design-config``)."""
    from loop_fakes import config_dict

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {k: v for k, v in config_dict(**{**spec_over(K), "draws": DESIGN_DRAWS, **over}).items()
         if not (k == "proposer" and v is None)}
    path.write_text(json.dumps(d), encoding="utf-8")
    return path


def source_run(tmp: Path, data, K: int = 8):
    """Two done scripted F1 loops (n = 200, 2,000; K = 8) under ``tmp``; returns the LoopKit (its roots, specs), with
    ``design``, the design config whose loop sample under ``SAMPLE_SEED`` is exactly these two loops, and ``sub_p``, an
    Occam subsample probability that puts exactly one of their accepted edits in the subsample."""
    from gates import common, occam
    from harness.proposer import ScriptedProposer
    from loop_fakes import LoopKit

    kit = LoopKit(tmp, data, spec_over=spec_over(K))
    folder = fixtures(Path(tmp) / "replies")
    for spec in kit.specs:
        info = kit.loop(proposer=ScriptedProposer({"script": GATE_SCRIPT}, fixtures=folder), spec=spec).run()
        assert info["done"], info
    kit.design = design_config(Path(tmp) / "design" / "config.json", K)
    edits = common.load_edits(kit.roots.raw, [kit.run_id], edit_set="accepted", kinds=("scripted",))
    fr = sorted(common.subsample_fraction(e, occam.SUBSAMPLE_SEED) for e in edits)
    kit.sub_p = (fr[0] + fr[1]) / 2
    return kit


class CountingEvaluator:
    """A fake-sandbox evaluator that counts the evaluations begun (per job label) and can fail on demand."""

    def __init__(self, inner, crash_after: int | None = None):
        self.inner, self.crash_after = inner, crash_after
        self.name, self.mode = inner.name, inner.mode
        self.begun: list[str] = []
        self.seeds: list[int] = []

    def begin(self, job, slot):
        if self.crash_after is not None and len(self.begun) >= self.crash_after:
            raise Crash(f"simulated kill after {self.crash_after} evaluations")
        self.begun.append(job.label)
        self.seeds.append(job.seed)
        return self.inner.begin(job, slot)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class Crash(BaseException):
    """A simulated hard kill (not an Exception)."""
