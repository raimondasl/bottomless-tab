"""The end-of-loop sandbox check of a control loop's incumbents (design §6, §12(b) 26).

Controls are fitted on the host (``HostEvaluator``); host and sandbox agree for the C2 base model (``c2_replay``) and
the starter (its cache is built in the sandbox). So once a control loop is done, the incumbents at its nested K reads
(``NESTED_K`` = 10, 30, 100 up to K, and K itself; ``rules.read_at_K`` under the loop's ``truncated_K_rule``) are
refitted once each in the sandbox from their committed train.py and fit seed (``SandboxEvaluator``, the full stream,
the predict time rule), and once on the host from their committed factory and parameters (``proposal.json``; a
registered factory, never text, §9.1 item 10), in the same stream order. Logged per incumbent:

- **predictions:** the largest absolute difference of the two probability matrices over every stream row (V, V',
  training and all private rows): ``pred_max_diff``, the agreement §6 asks for;
- **the record:** the sandbox's per-row V, V' and training log-losses (float64) and private log-losses on the record's
  ``T_rows`` rows (float32, as ``arrays.npz`` keeps them) against the committed arrays, and the V, V', training and T
  means against the record (``loss_max_diff``); the same for the host refit (``refit_max_diff``: does the host
  reproduce what it committed);
- **the time rule:** the sandbox's train and predict times against their limits, beside the host's.

``agree`` is the predictions and the record within ``TOL``. The result goes to the loop's raw ``sandbox_check.json``
(written last: the commit point ``pending`` reads) after a summary in its ``loop.json`` (copied into meta.json's
``final`` block); no record and no acceptance changes. An incumbent that is the draw's starter is not refitted (its
cache was built in the sandbox). An infrastructure condition leaves the check ``pending``, so a later session of the
run tries again (the runner ends that session ``checks pending``); an evaluator that cannot run rendered code (the
fake sandbox) records it ``skipped``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from harness import loopscore, records, rules
from harness.evaluator import MAX_INFRA_RETRIES, WAIT_KINDS, Job
from harness.extract import sha256_text
from harness.proposer import ControlProposal, proposal_from_json

NESTED_K = (10, 30, 100)
TOL = 1e-6  # as controls.c2_replay: LightGBM in the Linux container and on the host can differ in the last bits
CHECK = "sandbox_check.json"
DONE_STATUSES = ("complete", "skipped")  # a check in any other state is run again by a later session
MEANS = (("V_ll", "v_ll"), ("V2_ll", "v2_ll"), ("TR_ll", "tr_ll"), ("T_ll", "t_ll"))


def k_reads(K: int, nested: tuple[int, ...] = NESTED_K) -> list[int]:
    return sorted({k for k in nested if k <= K} | {K})


def incumbents_at(recs: list[dict], K: int, truncated_K_rule: str, exit_reason: str | None,
                  nested: tuple[int, ...] = NESTED_K) -> dict[int, list[int]]:
    """{incumbent attempt: the K reads it is the incumbent of}."""
    out: dict[int, list[int]] = {}
    for k in k_reads(K, nested):
        try:
            r = rules.read_at_K(recs, k, truncated_K_rule, exit_reason=exit_reason)
        except rules.LoopIncomplete:
            continue
        if r["incumbent"] is not None:
            out.setdefault(int(r["incumbent"]), []).append(k)
    return out


def pending(loop_dir: Path) -> bool:
    """Whether a done control loop still needs its check (none yet, or one left pending)."""
    try:
        return records.read_json(Path(loop_dir) / CHECK).get("status") not in DONE_STATUSES
    except (OSError, ValueError):
        return True


def _evaluate(ev, job: Job, slots, holder: str):
    """(fit, predict) in one slot, with the loop's infrastructure rule; or (None, the infrastructure result)."""
    for _ in range(MAX_INFRA_RETRIES + 1):
        with slots.acquire(holder=holder) as slot:
            h = ev.begin(job, slot)
            try:
                fit = ev.fit(h)
                pr = ev.predict(h, "full", None) if fit.status == "ok" else None
            finally:
                ev.end(h, keep_artifact=False)
        infra = next((r for r in (fit, pr) if r is not None and r.status == "infra"), None)
        if infra is None:
            return (fit, pr), None
        if infra.kind in WAIT_KINDS:
            break
    return None, infra


def _against_record(pred: np.ndarray, rec: dict, stored: dict, dd, stream, n_val: int) -> tuple[dict, dict]:
    """(per-row and mean differences from the committed record, the means) of one side's stream predictions."""
    sc = loopscore.score_stream(pred, dd.layout, stream.perm, dd.scoring, n_val)
    rows = stored["t_ll"].size
    t = sc.rows["t_ll"][:rows]
    diffs = {f"{k}_max_diff": float(np.max(np.abs(sc.rows[k] - stored[k]))) for k in ("v_ll", "v2_ll", "tr_ll")}
    diffs["t_ll_max_diff"] = float(np.max(np.abs(t.astype(np.float32).astype(np.float64)
                                                 - stored["t_ll"].astype(np.float64))))
    means = {m: float((t if k == "t_ll" else sc.rows[k]).mean()) for m, k in MEANS}
    diffs["mean_max_diff"] = max(abs(means[m] - rec[m]) for m, _ in MEANS)
    return diffs, means


def _check_one(rec: dict, ks: list[int], loop_dir: Path, spec, dd, stream, ev, host, slots, art_dir: Path,
               tol: float) -> dict:
    a = rec["a"]
    out = {"a": a, "K_reads": ks, "proposer_kind": rec["proposer_kind"], "fit_seed": rec["fit_seed"],
           "host_fit_seconds": rec.get("host_fit_seconds"),
           "host_predict_us_per_row": rec.get("host_predict_us_per_row")}
    code = (loop_dir / rec["code_path"]).read_text(encoding="utf-8")
    p = proposal_from_json(records.read_json(loop_dir / "attempts" / f"a{a:04d}" / "proposal.json"))
    if not isinstance(p, ControlProposal) or p.train_py != code or sha256_text(code) != rec["proposal_sha256"]:
        raise ValueError(f"{spec.loop_id} a{a}: proposal.json, train.py and the record's proposal_sha256 disagree")
    base = dict(label=f"{spec.loop_id}/check", a=a, seed=int(rec["fit_seed"]), train=dd.train, n_classes=dd.n_classes,
                stream=stream, limits=spec.limits, predict_time=spec.predict_time, cv_seconds=spec.cv_seconds)
    done, infra = _evaluate(ev, Job(**base, artifact_dir=art_dir / "sandbox", code=code), slots,
                            f"{spec.loop_id}/check-a{a}")
    if infra is not None:
        return {**out, "infra": infra.kind, "detail": str(infra.detail)[-300:]}
    fit, pr = done
    out.update(sandbox_train_seconds=fit.seconds, train_limit_s=fit.timeout_s,
               sandbox_predict_seconds=pr.seconds if pr is not None else None,
               predict_limit_s=pr.timeout_s if pr is not None else None)
    bad = fit if fit.status != "ok" else pr
    out["within_time_rule"] = bad.kind not in ("train_timeout", "predict_timeout")
    if bad.status != "ok":
        return {**out, "sandbox_kind": bad.kind, "sandbox_detail": str(bad.detail)[-300:], "agree": False,
                "max_abs_diff": None}
    out["sandbox_predict_us_per_row"] = 1e6 * pr.seconds / dd.layout.n_rows if pr.seconds is not None else None
    stored = records.read_arrays(loop_dir / rec["arrays_path"])
    try:
        loss, means = _against_record(pr.pred, rec, stored, dd, stream, spec.n_val)
    except loopscore.ScoreFailure as e:
        return {**out, "sandbox_kind": e.kind, "agree": False, "max_abs_diff": None}
    out.update(loss, sandbox=means, host={m: rec[m] for m, _ in MEANS}, T_rows=int(stored["t_ll"].size),
               loss_max_diff=max(loss.values()))
    hdone, infra = _evaluate(host, Job(**base, artifact_dir=art_dir / "host", factory=p.factory, params=p.params),
                             slots, f"{spec.loop_id}/check-a{a}-host")
    if infra is not None:
        return {**out, "infra": infra.kind, "detail": f"host refit: {str(infra.detail)[-300:]}"}
    hfit, hpr = hdone
    hbad = hfit if hfit.status != "ok" else hpr
    out.update(host_refit_fit_seconds=hfit.seconds,
               host_refit_predict_us_per_row=1e6 * hpr.seconds / dd.layout.n_rows
               if hpr is not None and hpr.seconds is not None else None)
    if hbad.status != "ok":
        return {**out, "host_refit_kind": hbad.kind, "host_refit_detail": str(hbad.detail)[-300:], "agree": False,
                "max_abs_diff": None}
    out["pred_max_diff"] = float(np.max(np.abs(pr.pred - hpr.pred)))
    refit, _ = _against_record(hpr.pred, rec, stored, dd, stream, spec.n_val)
    out["refit_max_diff"] = max(refit.values())
    out["max_abs_diff"] = max(out["pred_max_diff"], out["loss_max_diff"])
    out["agree"] = bool(out["max_abs_diff"] <= tol)
    return out


def check_loop(loop_dir: Path, spec, dd, stream, evaluator, slots, art_root: Path, *, host=None,
               nested: tuple[int, ...] = NESTED_K, tol: float = TOL,
               on_event: Callable[[dict], None] = lambda e: None) -> dict:
    """Check a done control loop (see the module docstring) with the ``evaluator`` (the sandbox) and ``host`` (the
    host evaluator of the refits); returns the summary also written into loop.json."""
    loop_dir = Path(loop_dir)
    info = records.read_json(loop_dir / "loop.json")
    if not info.get("done"):
        raise ValueError(f"{spec.loop_id} is not done; the sandbox check runs at the end of the loop")
    base = {"loop_id": spec.loop_id, "K_reads": k_reads(spec.K, nested), "evaluator": evaluator.name, "tol": tol}
    entries: list[dict] = []
    if evaluator.name != "sandbox":
        result = {**base, "status": "skipped", "why": f"the {evaluator.name} evaluator cannot run rendered code"}
    else:
        if host is None or host.mode != "host":
            raise ValueError("the sandbox check compares predictions with a host refit: pass the host evaluator")
        recs = records.read_jsonl(loop_dir / "proposals.jsonl")
        status = "complete"
        for a, ks in sorted(incumbents_at(recs, spec.K, spec.truncated_K_rule, info.get("exit_reason"),
                                          nested).items()):
            if recs[a]["proposer_kind"] == "starter":
                entries.append({"a": a, "K_reads": ks, "skipped": "the starter cache is built in the sandbox"})
                continue
            e = _check_one(recs[a], ks, loop_dir, spec, dd, stream, evaluator, host, slots,
                           Path(art_root) / f"a{a:04d}", tol)
            entries.append(e)
            if "infra" in e:
                status = "pending"
                on_event({"event": "sandbox_check_infra", "loop_id": spec.loop_id, "a": a, "kind": e["infra"]})
                break
        checked = [e for e in entries if "agree" in e]
        result = {**base, "status": status, "attempts": entries, "n_checked": len(checked),
                  "agree": status == "complete" and all(e["agree"] for e in checked),
                  "within_time_rule": all(e["within_time_rule"] for e in checked),
                  "max_abs_diff": max((e["max_abs_diff"] for e in checked if e["max_abs_diff"] is not None),
                                      default=None),
                  "pred_max_diff": max((e["pred_max_diff"] for e in checked if "pred_max_diff" in e), default=None)}
    result["checked_utc"] = records.utc_now()
    summary = {k: result.get(k) for k in ("status", "agree", "within_time_rule", "max_abs_diff", "pred_max_diff",
                                          "n_checked", "K_reads", "evaluator")}
    # loop.json first, the check file last: ``pending`` reads the check file, so a crash between the two writes
    # leaves the check pending and a later session writes both again
    records.write_json(loop_dir / "loop.json", {**info, "sandbox_check": summary}, loop_dir / "tmp")
    records.write_json(loop_dir / CHECK, result, loop_dir / "tmp")
    return summary
