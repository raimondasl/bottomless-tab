"""Scoring of one prediction stream, outside every sandbox (design §5.4-§5.7).

``score_stream`` takes the predictions a container made, in stream order, for the full stream or for one prefix
stage (stage A, covering the first m private rows). It validates them, un-permutes them and returns the §5.7 score
and paired fields plus the float64 per-row losses:

- V and V' on their first n rows (sampled labels), in-sample training rows, and the exact private risk T on the M
  rows scored (``risk.EXACT`` with the oracle's P), with Monte Carlo SEs;
- on the full set, also T on the private rows a prefix-scored label of this n would use, m_n = max(prefix_rows,
  shadow_R × n) (§5.2), so the prefix-vs-full label comparison (AMB-08) uses those rows at every n (600,000 at
  n = 20,000 with R = 30, not prefix_rows);
- shadow set s = private rows [s·n, (s+1)·n) with labels from one uniform per row (§5.6);
- paired against the parent on the same rows: dV, dV2, dT with SEs, and δ, near-δ and the label (§5.5).

Uses ``bottomless.risk`` only; a test checks it against ``harness.scorer.score_predictions``. Labels, P, shadow
labels and the permutation live only here (host memory); none of them is ever written under LOCAL.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bottomless import risk

from . import rules
from .seeds import draw_rng
from .streams import StreamLayout, stage_positions, unpermute, unpermute_stage

ORACLE_MAX_ERR = 1e-8  # SC-07: the run refuses P whose largest oracle error estimate is above this
PARENT_KEYS = ("v_ll", "v2_ll", "t_ll", "t_err")


class ScoreFailure(Exception):
    """The predictions cannot be scored; ``kind`` is the §3.4 failure kind."""

    def __init__(self, kind: str, detail: str):
        super().__init__(f"{kind}: {detail}")
        self.kind, self.detail = kind, detail


@dataclass(frozen=True)
class ScoringData:
    """Host-side truth for one draw, in original row order. Never mounted, never written under LOCAL."""
    n_classes: int
    val_y: np.ndarray  # the layout's V rows
    val2_y: np.ndarray  # the layout's V' rows
    train_y: np.ndarray
    P: np.ndarray  # exact P(y|x) of the private rows
    oracle_max_err: float
    shadow_y: np.ndarray | None = None  # labels of the first private rows (R x 20,000 in a real run)

    def __post_init__(self) -> None:
        if not self.oracle_max_err <= ORACLE_MAX_ERR:  # NaN fails too
            raise ValueError(f"P has an oracle error estimate of {self.oracle_max_err:.3g}, above {ORACLE_MAX_ERR:g}")
        if self.P.ndim != 2 or self.P.shape[1] != self.n_classes:
            raise ValueError(f"P has shape {self.P.shape}, not (rows, {self.n_classes})")

    def check(self, layout: StreamLayout) -> None:
        for name, y, rows in (("val_y", self.val_y, layout.val), ("val2_y", self.val2_y, layout.val2),
                              ("train_y", self.train_y, layout.train), ("P", self.P, layout.priv)):
            if len(y) != rows:
                raise ValueError(f"{name} has {len(y)} rows, the layout {rows}")


@dataclass
class Scored:
    fields: dict  # §5.7 "scores" and "paired" fields
    rows: dict  # float64 per-row losses: v_ll, v_err, v2_ll, v2_err, tr_ll, tr_err, t_ll, t_err, sh_ll, sh_err


# shadow labels (§5.6) and σ0 (§5.3) ---------------------------------------------------------------------------
def shadow_uniforms(key: bytes, namespace: str, instance_id: str, d: int, rows: int) -> np.ndarray:
    """One uniform per private row, per (namespace, instance, draw): shared by every n, arm and proposer."""
    return draw_rng(key, namespace, instance_id, d, "shadow-u").random(rows)


def shadow_labels(u: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Inverse-CDF labels; the last cumulative sum is forced to 1, so a label never equals k."""
    c = np.cumsum(P, axis=1)
    c[:, -1] = 1.0
    return (np.asarray(u)[:, None] > c).sum(axis=1)


def sigma0(P: np.ndarray, F: np.ndarray) -> dict:
    """σ0 for SU (definition 3): the sd of one row's loss over (x, y), exactly, on the private rows."""
    t_ll, t_err = risk.exact_log_loss_rows(P, F), risk.exact_error_rows(P, F)
    T_ll, T_err = float(t_ll.mean()), float(t_err.mean())
    var_ll = float(risk.exact_log_loss_second_moment_rows(P, F).mean()) - T_ll ** 2
    return {"sigma0_ll": math.sqrt(max(var_ll, 0.0)), "sigma0_err": math.sqrt(T_err * (1.0 - T_err)),
            "T_ll": T_ll, "T_err": T_err}


# paired statistics ----------------------------------------------------------------------------------------------
def _paired(parent: np.ndarray, child: np.ndarray) -> tuple[float, float, float]:
    """(parent mean − child mean, sd of the per-row differences, its SE)."""
    d = parent - child
    sd = float(d.std(ddof=1)) if d.size > 1 else float("nan")
    return float(parent.mean()) - float(child.mean()), sd, sd / math.sqrt(d.size)


def _corr(a: np.ndarray, b: np.ndarray) -> float | None:
    sa, sb = a.std(), b.std()
    if a.size < 2 or sa == 0 or sb == 0:
        return None
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


def score_stream(F: np.ndarray, layout: StreamLayout, perm: np.ndarray, data: ScoringData, n: int, *,
                 m: int | None = None, shadow_R: int = 0, prefix_rows: int | None = None,
                 parent: dict | None = None, delta_headroom: float | None = None) -> Scored:
    """Score one container's predictions. ``m=None``: the full stream; else stage A over the first m private rows.

    ``prefix_rows`` (full stream only) adds the prefix fields on ``layout.m_n(prefix_rows, shadow_R, n)`` rows.

    ``parent``: the incumbent's float64 per-row arrays (``PARENT_KEYS``, private rows on the full set) for the paired
    fields; ``delta_headroom`` adds δ, near-δ and the label. Invalid predictions raise
    ``ScoreFailure("invalid_proba")``.
    """
    data.check(layout)
    k = data.n_classes
    if not 0 < n <= min(layout.val, layout.val2):
        raise ValueError(f"n = {n} does not fit the layout")
    M = layout.priv if m is None else int(m)
    if not 0 < M <= layout.priv:
        raise ValueError(f"m = {m} does not fit the {layout.priv} private rows")
    cut = layout.cut(M)
    rows = layout.n_rows if m is None else cut
    try:
        F = risk.check_proba(F, rows, k)
    except risk.InvalidPrediction as e:
        raise ScoreFailure("invalid_proba", str(e)) from None
    F = unpermute(F, perm) if m is None else unpermute_stage(F, perm, stage_positions(perm, cut)[0], cut)
    F_V, F_V2 = F[:n], F[layout.val2_offset:layout.val2_offset + n]
    F_TR, F_P = F[layout.train_offset:layout.priv_offset], F[layout.priv_offset:layout.priv_offset + M]
    val_y, val2_y, P = data.val_y[:n], data.val2_y[:n], data.P[:M]
    r = {"v_ll": risk.log_loss_rows(val_y, F_V), "v_err": risk.error_rows(val_y, F_V),
         "v2_ll": risk.log_loss_rows(val2_y, F_V2), "v2_err": risk.error_rows(val2_y, F_V2),
         "tr_ll": risk.log_loss_rows(data.train_y, F_TR), "tr_err": risk.error_rows(data.train_y, F_TR),
         "t_ll": risk.exact_log_loss_rows(P, F_P), "t_err": risk.exact_error_rows(P, F_P)}
    f: dict = {"V_ll": float(r["v_ll"].mean()), "V_err": float(r["v_err"].mean()),
               "V2_ll": float(r["v2_ll"].mean()), "V2_err": float(r["v2_err"].mean()),
               "TR_ll": float(r["tr_ll"].mean()), "TR_err": float(r["tr_err"].mean())}
    f["T_ll"], f["T_ll_se"] = risk.mean_and_se(r["t_ll"])
    f["T_err"], f["T_err_se"] = risk.mean_and_se(r["t_err"])
    full = m is None
    pre = layout.m_n(prefix_rows, shadow_R, n) if full and prefix_rows else None  # the rows of a prefix label
    f.update(T_rows=M, T_ll_prefix=float(r["t_ll"][:pre].mean()) if pre else None,
             T_err_prefix=float(r["t_err"][:pre].mean()) if pre else None)
    if shadow_R:
        S = int(shadow_R) * n
        if data.shadow_y is None or len(data.shadow_y) < S or M < S:
            raise ValueError(f"{shadow_R} shadow sets of {n} rows need {S} labelled, scored private rows")
        sy, FS = data.shadow_y[:S], F_P[:S]
        r["sh_ll"] = risk.log_loss_rows(sy, FS).reshape(shadow_R, n)
        r["sh_err"] = risk.error_rows(sy, FS).reshape(shadow_R, n)
        f["shadow_ll"], f["shadow_err"] = r["sh_ll"].mean(axis=1).tolist(), r["sh_err"].mean(axis=1).tolist()
    else:
        f["shadow_ll"] = f["shadow_err"] = None
    f["oracle_max_err"] = float(data.oracle_max_err)
    f.update(_paired_fields(r, parent, n, M, pre, delta_headroom))
    return Scored(f, r)


def _paired_fields(r: dict, parent: dict | None, n: int, M: int, pre: int | None,
                   delta_headroom: float | None) -> dict:
    keys = ("dV", "sd_dV", "corr_v_parent", "dV2", "dT_ll", "se_dT_ll", "dT_err", "se_dT_err", "dT_ll_prefix",
            "se_dT_ll_prefix", "delta_headroom", "delta_se", "delta", "delta_binding", "near_delta", "label",
            "label_rows", "label_status")
    out = dict.fromkeys(keys)
    if parent is None:
        return out
    missing = [k for k in PARENT_KEYS if parent.get(k) is None]
    if missing:
        raise ValueError(f"parent arrays missing {missing}")
    pv, pv2 = np.asarray(parent["v_ll"], np.float64), np.asarray(parent["v2_ll"], np.float64)
    pt, pe = np.asarray(parent["t_ll"], np.float64), np.asarray(parent["t_err"], np.float64)
    if pv.size != n or pv2.size != n or pt.size < M or pe.size < M:
        raise ValueError("parent arrays do not cover the child's rows")
    out["dV"], out["sd_dV"], _ = _paired(pv, r["v_ll"])
    out["corr_v_parent"] = _corr(r["v_ll"], pv)
    out["dV2"] = _paired(pv2, r["v2_ll"])[0]
    out["dT_ll"], _, out["se_dT_ll"] = _paired(pt[:M], r["t_ll"])
    out["dT_err"], _, out["se_dT_err"] = _paired(pe[:M], r["t_err"])
    if pre:
        out["dT_ll_prefix"], _, out["se_dT_ll_prefix"] = _paired(pt[:pre], r["t_ll"][:pre])
    if delta_headroom is not None:
        out.update(rules.delta(delta_headroom, out["se_dT_ll"]))
        out["near_delta"] = rules.near_delta(out["dT_ll"], out["delta"], out["se_dT_ll"])
        out["label"] = rules.label(out["dT_ll"], out["delta"])
        out["label_rows"], out["label_status"] = M, "resolved"
    return out


def summary(scored: Scored | dict, rows: dict | None = None) -> rules.ScoreSummary:
    """What the acceptance rules read of a scored candidate (§4.4)."""
    if isinstance(scored, Scored):
        fields, rows = scored.fields, scored.rows
    else:
        fields = scored
    v_rows = None if rows is None else rows.get("v_ll")
    return rules.ScoreSummary(V_ll=fields.get("V_ll"), v_rows=v_rows, cv_ll=fields.get("cv_ll"))
