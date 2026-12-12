"""C3: random search and TPE over a fixed LightGBM space, through the loop runner (design §6.2; §12 A8, approved
2026-10-04).

- **Space:** ``bottomless.tuning._lightgbm`` (imported, never copied): num_leaves 4-128 log, learning_rate 0.01-0.3
  log, n_estimators 50-1,000 log, min_child_samples 5-100 log, subsample 0.5-1 (subsample_freq 1),
  colsample_bytree 0.5-1, reg_lambda 1e-3-10 log; n_jobs 1; the fit seed follows the loop's ``fit_seed_policy``.
- **Samplers:** ``optuna.samplers.RandomSampler`` ("c3-random") and ``TPESampler`` ("c3-tpe") with Optuna's defaults
  (TPE: 10 start-up trials), seeded with ``draws.seed(key, ns, iid, d, kind)``. One trial per attempt (``ask``),
  from attempt 1; index 0 is the draw's cached logistic starter (the LLM loops' T_0).
- **Told value** (``told_value``): what the LLM would be shown, the record's ``feedback_value`` from
  ``proposer_view``: V at ``feedback_digits`` significant digits under F1 (the CV score under F0; under F3 the bit,
  told as 0 for an improvement and 1 otherwise, since the study minimises). A failed attempt (a time-out under the
  shared limits, §12 A14, or any other failure) is told ``TrialState.FAIL``. Acceptance is the arm's rule at full
  precision in ``harness.rules``, never here.
- **Deterministic** given the seed and the told values: a resumed loop rebuilds the study by asking and telling the
  committed trials again in order (``restore``), never from a pickled sampler; a replayed trial whose train.py does not
  hash to the committed ``proposal_sha256`` raises ``ReplayMismatch``.
- **Host factory** ``"c3-lightgbm"``: the space function on ``optuna.trial.FixedTrial(params)``, so the host model is
  the space's model by construction; ``render`` writes the same model as train.py (run only by sandbox replays).
"""

from __future__ import annotations

import optuna

from bottomless import draws
from bottomless.tuning import _lightgbm
from harness.evaluator import register_factory
from harness.extract import sha256_text
from harness.proposer import ControlProposal, ProposeRequest, ReplayMismatch

FACTORY = "c3-lightgbm"
KINDS = ("c3-random", "c3-tpe")
TEMPLATE = '''import numpy as np
from lightgbm import LGBMClassifier

PARAMS = {params!r}


def fit(X, y, seed):
    return LGBMClassifier(subsample_freq=1, random_state=seed, n_jobs=1, verbose=-1, **PARAMS).fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
'''


def c3_factory(params: dict, seed: int):
    """The space's model for one trial's parameters (``tuning._lightgbm`` on a FixedTrial)."""
    return _lightgbm(optuna.trial.FixedTrial(dict(params)), seed)


register_factory(FACTORY, c3_factory)


def render(params: dict) -> str:
    """The trial as a self-contained train.py: the model ``c3_factory`` builds."""
    return TEMPLATE.format(params=dict(params))


def summary(kind: str, a: int, p: dict) -> str:
    return (f"{kind} trial {a}: leaves {p['num_leaves']} lr {p['learning_rate']:.3g} trees {p['n_estimators']} "
            f"mcs {p['min_child_samples']} sub {p['subsample']:.2f} col {p['colsample_bytree']:.2f} "
            f"l2 {p['reg_lambda']:.3g}")


def told_value(view: dict) -> float | None:
    """What the sampler is told for a committed attempt (``proposer_view``): None for a failed one (FAIL)."""
    if view["status"] != "valid":
        return None
    v = view["feedback_value"]
    if isinstance(v, bool):  # F3's bit; the study minimises
        return 0.0 if v else 1.0
    return float(v)


class C3Proposer:
    needs_prompt = False

    def __init__(self, kind: str, sampler_seed: int):
        if kind not in KINDS:
            raise ValueError(f"C3 kind must be one of {KINDS}, not {kind!r}")
        self.kind, self.sampler_seed = kind, int(sampler_seed)
        self._reset()

    @classmethod
    def for_loop(cls, spec, key: bytes) -> "C3Proposer":
        kind = spec.proposer.kind
        return cls(kind, draws.seed(key, spec.namespace, spec.instance_id, spec.draw, kind))

    def _reset(self) -> None:
        sampler = (optuna.samplers.RandomSampler(seed=self.sampler_seed) if self.kind == "c3-random"
                   else optuna.samplers.TPESampler(seed=self.sampler_seed))
        self.study = optuna.create_study(direction="minimize", sampler=sampler)
        self._asked: dict[int, tuple] = {}  # attempt -> (trial, params), until told
        self.told: list[tuple[int, dict, float | None]] = []  # (attempt, params, told value or None: FAIL)

    def request_parameters(self) -> dict:
        return {"kind": self.kind, "sampler_seed": self.sampler_seed}

    def _ask(self, a: int) -> dict:
        if a not in self._asked:
            trial = self.study.ask()
            _lightgbm(trial, 0)  # the space's suggest calls, in its order; the model built here is not used
            self._asked[a] = (trial, dict(trial.params))
        return self._asked[a][1]

    def propose(self, req: ProposeRequest) -> ControlProposal:
        params = self._ask(req.a)
        return ControlProposal(FACTORY, dict(params), render(params), summary(self.kind, req.a, params))

    def _tell(self, view: dict) -> None:
        a = view["a"]
        params = self._ask(a)  # asked now if this process never proposed it (a resume): the same trial, by determinism
        if sha256_text(render(params)) != view["proposal_sha256"]:
            raise ReplayMismatch(f"{self.kind} trial a{a}: the replayed parameters do not reproduce the committed "
                                 f"train.py")
        trial, _ = self._asked.pop(a)
        value = told_value(view)
        if value is None:
            self.study.tell(trial, state=optuna.trial.TrialState.FAIL)
        else:
            self.study.tell(trial, value)
        self.told.append((a, params, value))

    def restore(self, committed: list[dict]) -> None:
        """Rebuild the study from the committed attempts, in order (index 0, the starter, is not a trial)."""
        self._reset()
        for view in committed:
            if view["a"] > 0:
                self._tell(view)

    def observe(self, record: dict) -> None:
        self._tell(record)
