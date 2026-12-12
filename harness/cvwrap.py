"""The F0 / training-CV wrapper (design §4.3): one CV container, no image change.

The train container gets ``train.py`` = ``render(folds, n_classes)`` and ``proposal.py`` = the proposal (with the
harness epilogue) through ``Sandbox.train(..., extra_files=...)``. The wrapper's ``fit(X, y, seed)`` loads
``/work/proposal.py`` and, for each fold f, calls ``proposal.fit(X[fold != f], y[fold != f], seed)`` and
``proposal.predict_proba(m, X[fold == f])``; it returns the out-of-fold matrix (a numpy array, so no class of the
proposal is pickled). A predict container then gets the training inputs in their original order in one chunk; the
wrapper's ``predict_proba`` returns the stored matrix after checking its shape against the rows it is given, and
never loads the proposal. The host validates ``pred.npy`` as for any prediction and scores it.

The folds are the draw's stratified assignment (``starter.cv_folds``, the named stream "cv-folds"), embedded as
base64 int8, so every proposal of a draw and the M2 training-CV gate use the same folds.

Known limitation (§12 A11): inside the one container the proposal can read the held-out fold's labels from
``/data/train.npz`` or by walking stack frames to the wrapper's full ``y``; the static screen flags both routes.
"""

from __future__ import annotations

import base64

import numpy as np

TEMPLATE = '''# CV wrapper written by the harness; the proposal is /work/proposal.py
import base64 as _b64
import importlib.util as _ilu

import numpy as _np

_FOLDS = _np.frombuffer(_b64.b64decode("{folds}"), dtype=_np.int8)
_K = {n_classes}


def _proposal():
    spec = _ilu.spec_from_file_location("proposal", "/work/proposal.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("fit", "predict_proba"):
        if not callable(getattr(mod, name, None)):
            raise SystemExit("train.py must define " + name + "()")
    return mod


def fit(X, y, seed):
    if len(X) != len(_FOLDS):
        raise SystemExit("the CV wrapper got " + str(len(X)) + " rows, its folds cover " + str(len(_FOLDS)))
    proposal = _proposal()
    oof = _np.empty((len(X), _K), dtype=_np.float64)
    for f in range(int(_FOLDS.max()) + 1):
        held = _FOLDS == f
        model = proposal.fit(X[~held], y[~held], seed)
        block = _np.asarray(proposal.predict_proba(model, X[held].copy()), dtype=_np.float64)
        if block.shape != (int(held.sum()), _K):
            raise SystemExit("predict_proba returned shape " + str(block.shape))
        oof[held] = block
    return oof


def predict_proba(model, X):
    if not isinstance(model, _np.ndarray) or model.shape != (len(X), _K):
        raise SystemExit("the stored out-of-fold matrix does not match the rows given")
    return _np.array(model, dtype=_np.float64)
'''


def render(folds: np.ndarray, n_classes: int) -> str:
    """The wrapper train.py for one draw's folds (int8, one per training row in original order)."""
    f = np.ascontiguousarray(folds, dtype=np.int8)
    if f.ndim != 1 or f.size == 0 or f.min() < 0:
        raise ValueError("folds must be a non-empty 1-d array of fold indices >= 0")
    if int(n_classes) < 2:
        raise ValueError("n_classes must be at least 2")
    return TEMPLATE.format(folds=base64.b64encode(f.tobytes()).decode("ascii"), n_classes=int(n_classes))
