"""C5: the random-edit chain, a control that never reads a score (design §6.3; definition 8 follow-up; §12 A9,
approved 2026-10-04).

**State:** a config = transform x features x model, with numeric hyperparameters (``PARAMS``):
- transform: ``standard`` (StandardScaler), ``power`` (PowerTransformer: Yeo-Johnson), ``quantile``
  (QuantileTransformer to a normal, 1,000 quantiles);
- features: ``raw``, ``spline`` (SplineTransformer, n_knots, degree 3), ``poly2`` (degree-2 polynomial features),
  ``spline_pairs`` (spline(n_knots) and the pairwise products, side by side);
- model: ``logistic`` (C), ``lightgbm`` (num_leaves, learning_rate, n_estimators, min_child_samples, subsample,
  colsample_bytree), ``extratrees`` (300 trees; min_samples_leaf, max_features), ``mlp`` (width, layers, alpha;
  early stopping).
The ranges are the C3 space's for LightGBM (§6.2) and the reference recipes' (``bottomless.tuning``) for the others.

**Start:** standard + raw + logistic(C = 1), the starter itself; index 0 comes from the draw's starter cache.

**Edit at attempt a** (row a of the uniforms of ``draw_rng(key, ns, iid, d, "c5-edits", mix)``, so the edit sequence
never depends on any score and a failed edit is never repeated; the attempt index, not the counting index, confirmed
by the researcher on 2026-10-05), applied to the incumbent the runner names (``ProposeRequest.incumbent``):
- with the mix's first probability, perturb one numeric hyperparameter of the config, chosen uniformly: a continuous
  one by a factor log-uniform in [1/3, 3] (kept to 6 significant digits), an integer by ±1-3 steps (a step is 1 on a
  linear range, a factor sqrt(2) on a log range, and moves at least 1). A step past a bound is **reflected** back
  into the range, in the space the step is taken in (log space for factors), instead of clipped (the researcher,
  2026-10-05), and an integer that rounds or bounces back to its old value moves one step toward the interior, so
  every integer edit changes the model. A continuous edit leaves the value unchanged only for a factor that rounds to
  1 at 6 significant digits (probability at most about 2.5e-6, for a value whose mantissa is 1, such as the starting
  C = 1.0; less for others); such a **null edit** is still marked (its summary says "null edit" and its
  ``proposal_sha256`` equals its parent's), so the calibration summaries can count or exclude it;
- with the second, swap one component (uniform) for a different option (uniform) at its default parameters;
- with the third, swap two components.
Mixes (``MIXES``): "default" 0.6/0.3/0.1, "local" 0.85/0.12/0.03, "global" 0.3/0.5/0.2.

**The perturbation scale** (``SCALES``; the proposer param ``scale``; C5's one retune before PREREG, decisions.md
2026-10-15 (later), item 7, judged by ``controls.c5_calibrate``): a scale s narrows every perturbation and leaves the
swaps and the mix as they are. A continuous factor is log-uniform in [3^-s, 3^s]; an integer moves by s times its 1-3
steps before rounding, reflected as above, and still moves at least 1, so at a small scale an integer edit is a
change of 1. A loop that names no scale runs the draft's, 1.0, with exactly the draft's arithmetic (its spec, edits
and train.py are unchanged; tested against digests of the draft's edit chains). The scale does not change the edit
stream: a scaled chain reads the same rows of uniforms as the draft under its mix. At a small scale a continuous
factor rounds to 1 more often (a null edit, marked as above; a test bounds the chance below 1e-3 per continuous
perturbation at the smallest scale).

The proposer never receives V, V', T, a status or the accept flag (``proposer.CONTROL_VIEWS``): it reads only the
incumbent's attempt index the runner gives it and each committed attempt's index, ``parent_attempt`` and
``proposal_sha256``, from which it rebuilds every config on resume, checked against the hash (``ReplayMismatch``).

**Host factory** ``"c5"``: the pipeline of ``steps(config)``; ``render`` writes the same pipeline as train.py text
(one table drives both; a unit test runs the text in-process against the factory for every component). The model
classes are imported with this module, so a host worker imports them before a fit starts (the time rule times the fit
only, §12 A14).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import (PolynomialFeatures, PowerTransformer, QuantileTransformer, SplineTransformer,
                                   StandardScaler)

from harness.evaluator import register_factory
from harness.extract import sha256_text
from harness.proposer import ControlProposal, ProposeRequest, ReplayMismatch
from harness.seeds import draw_rng

FACTORY = "c5"
TRANSFORMS = ("standard", "power", "quantile")
FEATURES = ("raw", "spline", "poly2", "spline_pairs")
MODELS = ("logistic", "lightgbm", "extratrees", "mlp")
COMPONENTS = ("transform", "features", "model")
OPTIONS = {"transform": TRANSFORMS, "features": FEATURES, "model": MODELS}
PAIRS = (("transform", "features"), ("transform", "model"), ("features", "model"))
MIXES = {"default": (0.6, 0.3, 0.1), "local": (0.85, 0.12, 0.03), "global": (0.3, 0.5, 0.2)}  # perturb, swap 1, 2
# the perturbation scales a loop may name: the draft (1.0, the default) and controls.c5_calibrate's grid (harness
# config.C5_SCALES holds the same values; a test checks the two agree)
DEFAULT_SCALE = 1.0
SCALES = (DEFAULT_SCALE, 0.3, 0.1, 0.03, 0.01, 0.003)
U_WIDTH = 4  # uniforms per edit: the operation, what it touches, and two values


@dataclass(frozen=True)
class Param:
    default: float
    lo: float
    hi: float
    integer: bool = False
    log: bool = False  # an integer on a log range: steps of a factor sqrt(2)


PARAMS: dict[str, dict[str, Param]] = {
    "raw": {}, "poly2": {},
    "spline": {"n_knots": Param(5, 3, 12, integer=True)},
    "spline_pairs": {"n_knots": Param(5, 4, 10, integer=True)},
    "logistic": {"C": Param(1.0, 1e-3, 100.0)},
    "lightgbm": {"num_leaves": Param(31, 4, 128, True, True), "learning_rate": Param(0.1, 0.01, 0.3),
                 "n_estimators": Param(100, 50, 1000, True, True),
                 "min_child_samples": Param(20, 5, 100, True, True), "subsample": Param(1.0, 0.5, 1.0),
                 "colsample_bytree": Param(1.0, 0.5, 1.0)},
    "extratrees": {"min_samples_leaf": Param(1, 1, 50, True, True), "max_features": Param(0.5, 0.2, 1.0)},
    "mlp": {"width": Param(100, 16, 256, True, True), "layers": Param(1, 1, 2, True), "alpha": Param(1e-4, 1e-5, 0.1)},
}


def defaults(option: str) -> dict:
    return {n: int(p.default) if p.integer else float(p.default) for n, p in PARAMS[option].items()}


START = {"transform": "standard", "features": "raw", "features_params": {}, "model": "logistic",
         "model_params": defaults("logistic")}


def check_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict) or set(cfg) != set(START):
        raise ValueError(f"a C5 config has exactly the keys {sorted(START)}")
    for comp in COMPONENTS:
        if cfg[comp] not in OPTIONS[comp]:
            raise ValueError(f"C5 {comp} must be one of {OPTIONS[comp]}, not {cfg[comp]!r}")
    for comp in ("features", "model"):
        given, table = cfg[f"{comp}_params"], PARAMS[cfg[comp]]
        if not isinstance(given, dict) or set(given) != set(table):
            raise ValueError(f"C5 {cfg[comp]} takes the parameters {sorted(table)}, not {given!r}")
        for n, p in table.items():
            v = given[n]
            ok = isinstance(v, int) if p.integer else isinstance(v, float)
            if isinstance(v, bool) or not ok or not p.lo <= v <= p.hi:
                raise ValueError(f"C5 {cfg[comp]}.{n} = {v!r} is outside {p}")
    return cfg


# edits (§6.3) -------------------------------------------------------------------------------------------------------
def _pick(u: float, n: int) -> int:
    return min(int(u * n), n - 1)


def _reflect(x: float, lo: float, hi: float) -> float:
    """``x`` folded back into [lo, hi], as often as needed: a step past a bound bounces off it (the researcher,
    2026-10-05), so an edit at the edge of a range still changes the parameter."""
    w = hi - lo
    if w <= 0:
        return lo
    y = (x - lo) % (2.0 * w)
    return lo + (y if y <= w else 2.0 * w - y)


def _perturb(v, p: Param, u_size: float, u_sign: float, scale: float = DEFAULT_SCALE):
    """``v`` perturbed at ``scale`` (the module docstring). At scale 1.0 every product with the scale is exact, so the
    draft's values come out bit for bit."""
    if not p.integer:  # a factor log-uniform in [3^-scale, 3^scale], reflected in log space
        lx = _reflect(math.log(v) + (2.0 * u_size - 1.0) * scale * math.log(3.0), math.log(p.lo), math.log(p.hi))
        x = float(f"{math.exp(lx):.6g}")
        return float(min(max(x, float(p.lo)), float(p.hi)))
    s = (1 + _pick(u_size, 3)) * (1 if u_sign < 0.5 else -1)
    if p.log:  # steps of a factor sqrt(2) (times the scale), reflected in log space
        x = round(math.exp(_reflect(math.log(v) + s * scale * math.log(2.0) / 2.0, math.log(p.lo),
                                    math.log(p.hi))))
    else:
        x = round(_reflect(v + s * scale, p.lo, p.hi))
    x = int(min(max(x, int(p.lo)), int(p.hi)))
    if x == v:  # rounded or bounced back to v: one step toward the interior, so an integer edit always changes v
        x = v + (1 if (s > 0 and v < p.hi) or v <= p.lo else -1)
    return int(x)


def _set(cfg: dict, comp: str, option: str) -> None:
    cfg[comp] = option
    if comp != "transform":
        cfg[f"{comp}_params"] = defaults(option)


def edit(cfg: dict, u: np.ndarray, mix: str, scale: float = DEFAULT_SCALE) -> tuple[dict, str]:
    """(the edited config, what changed) for one row of uniforms ``u`` (``U_WIDTH`` values) under ``mix``, its
    perturbations at ``scale``."""
    check_config(cfg)
    p_perturb, p_swap1, _ = MIXES[mix]
    new = copy.deepcopy(cfg)
    if u[0] < p_perturb:
        names = [("features", n) for n in PARAMS[cfg["features"]]] + [("model", n) for n in PARAMS[cfg["model"]]]
        comp, name = names[_pick(u[1], len(names))]
        old = cfg[f"{comp}_params"][name]
        new[f"{comp}_params"][name] = _perturb(old, PARAMS[cfg[comp]][name], u[2], u[3], scale)
        return new, f"{cfg[comp]}.{name} {old:.6g} -> {new[f'{comp}_params'][name]:.6g}"
    comps = (COMPONENTS[_pick(u[1], 3)],) if u[0] < p_perturb + p_swap1 else PAIRS[_pick(u[1], 3)]
    parts = []
    for comp, uu in zip(comps, (u[2], u[3])):
        others = [o for o in OPTIONS[comp] if o != cfg[comp]]
        _set(new, comp, others[_pick(uu, len(others))])
        parts.append(f"{comp} {cfg[comp]} -> {new[comp]}")
    return new, "; ".join(parts)


# the pipeline: one table for the host factory and the rendered train.py ----------------------------------------------
class _SeedArg:
    def __repr__(self) -> str:
        return "seed"


SEED = _SeedArg()  # a constructor argument filled with fit's seed
IMPORTS = {"StandardScaler": "sklearn.preprocessing", "PowerTransformer": "sklearn.preprocessing",
           "QuantileTransformer": "sklearn.preprocessing", "SplineTransformer": "sklearn.preprocessing",
           "PolynomialFeatures": "sklearn.preprocessing", "FeatureUnion": "sklearn.pipeline",
           "make_pipeline": "sklearn.pipeline", "LogisticRegression": "sklearn.linear_model",
           "LGBMClassifier": "lightgbm", "ExtraTreesClassifier": "sklearn.ensemble",
           "MLPClassifier": "sklearn.neural_network"}


def steps(cfg: dict) -> list[tuple]:
    """The pipeline's steps as (class name, kwargs) or ("FeatureUnion", [(name, step), ...]); ``SEED`` marks fit's
    seed."""
    check_config(cfg)
    fp, mp = cfg["features_params"], cfg["model_params"]
    out: list[tuple] = [{"standard": ("StandardScaler", {}), "power": ("PowerTransformer", {}),
                         "quantile": ("QuantileTransformer", {"output_distribution": "normal", "n_quantiles": 1000,
                                                              "random_state": SEED})}[cfg["transform"]]]
    f = cfg["features"]
    if f in ("spline", "spline_pairs"):
        spline = ("SplineTransformer", {"n_knots": fp["n_knots"], "degree": 3})
        out.append(spline if f == "spline" else ("FeatureUnion", [
            ("spline", spline),
            ("pairs", ("PolynomialFeatures", {"degree": 2, "interaction_only": True, "include_bias": False}))]))
    elif f == "poly2":
        out.append(("PolynomialFeatures", {"degree": 2, "include_bias": False}))
    m = cfg["model"]
    if m == "logistic":
        out.append(("LogisticRegression", {"C": mp["C"], "max_iter": 5000}))
    elif m == "lightgbm":
        out.append(("LGBMClassifier", {**mp, "subsample_freq": 1, "random_state": SEED, "n_jobs": 1, "verbose": -1}))
    elif m == "extratrees":
        out.append(("ExtraTreesClassifier", {"n_estimators": 300, "min_samples_leaf": mp["min_samples_leaf"],
                                             "max_features": mp["max_features"], "random_state": SEED,
                                             "n_jobs": 1}))
    else:
        out.append(("MLPClassifier", {"hidden_layer_sizes": (mp["width"],) * mp["layers"], "alpha": mp["alpha"],
                                      "early_stopping": True, "max_iter": 1000, "random_state": SEED}))
    return out


CLASSES = {"StandardScaler": StandardScaler, "PowerTransformer": PowerTransformer,
           "QuantileTransformer": QuantileTransformer, "SplineTransformer": SplineTransformer,
           "PolynomialFeatures": PolynomialFeatures, "FeatureUnion": FeatureUnion, "make_pipeline": make_pipeline,
           "LogisticRegression": LogisticRegression, "LGBMClassifier": LGBMClassifier,
           "ExtraTreesClassifier": ExtraTreesClassifier, "MLPClassifier": MLPClassifier}  # the host twin of IMPORTS


def _build(step: tuple, seed: int, C: dict):
    name, args = step
    if name == "FeatureUnion":
        return C[name]([(n, _build(s, seed, C)) for n, s in args])
    return C[name](**{k: seed if v is SEED else v for k, v in args.items()})


def _text(step: tuple) -> str:
    name, args = step
    if name == "FeatureUnion":
        return f"FeatureUnion([{', '.join(f'({n!r}, {_text(s)})' for n, s in args)}])"
    return f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"


def _names(step: tuple) -> set[str]:
    name, args = step
    return {name} | ({n for _, s in args for n in _names(s)} if name == "FeatureUnion" else set())


def c5_factory(params: dict, seed: int):
    """The config's pipeline, unfitted."""
    return make_pipeline(*[_build(s, int(seed), CLASSES) for s in steps(params)])


register_factory(FACTORY, c5_factory)

TEMPLATE = '''{imports}

CONFIG = {config!r}


def fit(X, y, seed):
    model = make_pipeline(
{steps}
    )
    return model.fit(X, y)


def predict_proba(model, X):
    return model.predict_proba(X)
'''


def render(cfg: dict) -> str:
    """The config as a self-contained train.py: the pipeline ``c5_factory`` builds."""
    st = steps(cfg)
    names = {"make_pipeline"}.union(*(_names(s) for s in st))
    mods: dict[str, list[str]] = {}
    for n in names:
        mods.setdefault(IMPORTS[n], []).append(n)
    imports = "\n".join(f"from {m} import {', '.join(sorted(ns))}" for m, ns in sorted(mods.items()))
    return TEMPLATE.format(imports=imports, config=cfg, steps="\n".join(f"        {_text(s)}," for s in st))


# the proposer ------------------------------------------------------------------------------------------------------
class C5Proposer:
    kind = "c5"
    needs_prompt = False

    def __init__(self, key: bytes, namespace: str, instance_id: str, d: int, mix: str = "default",
                 scale: float = DEFAULT_SCALE):
        if mix not in MIXES:
            raise ValueError(f"C5 mix must be one of {tuple(MIXES)}, not {mix!r}")
        if isinstance(scale, bool) or scale not in SCALES:
            raise ValueError(f"C5 scale must be one of {SCALES}, not {scale!r}")
        self._stream, self.mix, self.scale = (key, namespace, instance_id, int(d)), mix, float(scale)
        self._U = np.empty((0, U_WIDTH))
        self.configs: dict[int, dict] = {0: copy.deepcopy(START)}

    @classmethod
    def for_loop(cls, spec, key: bytes) -> "C5Proposer":
        params = spec.proposer.params
        return cls(key, spec.namespace, spec.instance_id, spec.draw, params.get("mix", "default"),
                   params.get("scale", DEFAULT_SCALE))

    def uniforms(self, a: int) -> np.ndarray:
        """Row a of the edit stream (prefix-stable: drawing more rows never changes the earlier ones). One stream per
        draw and mix, whatever the scale."""
        if a >= len(self._U):
            self._U = draw_rng(*self._stream, "c5-edits", self.mix).random((max(2 * a + 2, 256), U_WIDTH))
        return self._U[a]

    def request_parameters(self) -> dict:
        scaled = {"scale": self.scale} if self.scale != DEFAULT_SCALE else {}  # the draft's request.json as before
        return {"kind": self.kind, "mix": self.mix, **scaled}

    def _edit(self, a: int, parent: int) -> tuple[dict, str]:
        if parent not in self.configs:
            raise ReplayMismatch(f"C5 attempt a{a}: no config for its incumbent a{parent}")
        return edit(self.configs[parent], self.uniforms(a), self.mix, self.scale)

    def propose(self, req: ProposeRequest) -> ControlProposal:
        parent = int(req.incumbent["a"])
        cfg, what = self._edit(req.a, parent)
        self.configs[req.a] = cfg
        null = "null " if cfg == self.configs[parent] else ""  # a factor that rounds to 1 (see the module docstring)
        scaled = f" scale {self.scale:g}" if self.scale != DEFAULT_SCALE else ""
        return ControlProposal(FACTORY, cfg, render(cfg), f"C5 {self.mix}{scaled} {null}edit of #{parent}: {what}")

    def _replay(self, view: dict) -> None:
        cfg, _ = self._edit(view["a"], view["parent_attempt"])
        if sha256_text(render(cfg)) != view["proposal_sha256"]:
            raise ReplayMismatch(f"C5 attempt a{view['a']}: the replayed edit does not reproduce the committed "
                                 f"train.py")
        self.configs[view["a"]] = cfg

    def restore(self, committed: list[dict]) -> None:
        self.configs = {0: copy.deepcopy(START)}
        for view in committed:
            if view["a"] > 0:
                self._replay(view)

    def observe(self, record: dict) -> None:
        if record["a"] not in self.configs:
            self._replay(record)
