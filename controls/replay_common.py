"""The engine of the C3 and C5 sandbox replays, and the launch, slot and git-state rules every replay shares
(``c2_replay`` too; design §6.1-§6.3, §8.1, §9.2, §10.0).

A short control loop runs in-process on the host with the real proposer adapter and host factory, then every
proposal's rendered train.py is trained and predicted in the sandbox, and the predictions are compared.

- **Data:** a generated instance (public test key; no master seed): the draw's 3,000 training rows, n validation and
  V' rows, and a small private set with exact P, pooled in original order.
- **The loop, in miniature:** index 0 is the logistic starter (fitted on the host); each attempt asks the proposer
  with ``incumbent_view`` and ``proposer_view`` of the records (as the runner does: C3 is told the shown V, C5 sees
  no score, status or accept flag), fits
  the registered factory on the host (single-threaded) with the proposal's seed or the per-draw fit seed, and the
  arm's rule decides on the host's V at full precision.
- **The sandbox** (``replay_sandbox``): ``Sandbox(launch="create_start")`` under MOUNT's work root with the runner's
  ``bll-<token>`` prefix and labels (orphan clean-up applies) and the pre-launch mount check, one container at a time,
  holding one CPU slot for the whole replay (``replay_slots``: a foreground command, refused when no slot is
  eligible; §8.1).
- **Result:** per proposal the largest absolute difference of the predicted probabilities, V, V' and T from both
  sides, and the time rule (sandbox train within its limit and predict within the predict time rule for its rows;
  the host's fit and per-row predict times beside them). ``passed`` is every difference within the tolerance and
  every container within the time rule; the host's own timing on this small set is reported
  (``host_within_time_rule``), not judged: its per-row rate has no overhead term, so a few hundred rows give a limit
  of a fraction of a second. ``comparisons_passed`` is that verdict alone; ``passed`` also needs a clean tree by the
  git-state rule at the start (``harness.gitstate``: no tracked change, no untracked code), so a replay of code that
  was never committed cannot stand as the pilot's precondition (§10.0). It writes
  ``results/<experiment>/<run_id>/meta.json`` (the git state, the image ID, whether the docker CLI was the real one)
  and returns it.

Nothing here starts a container when ``harness.sandbox``'s ``subprocess`` is the tests' fake docker CLI.
"""

from __future__ import annotations

import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np

from bottomless import draws, risk
from bottomless.generator import GeneratorConfig, generate
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT
from harness import config, mounts, records, rules, sandbox, seeds
from harness.evaluator import (FACTORIES, LABEL_CREATED, LABEL_PID, LABEL_RUNNER, LABEL_SLOT, PREDICT_CHUNK,
                               _predict_chunks)
from harness.extract import sha256_text
from harness.gitstate import git_state
from harness.prompt import STARTER_SUMMARY
from harness.proposer import ControlProposal, ProposeRequest, incumbent_view, proposer_view
from harness.slots import SlotPool, slots_root
from harness.starter import STARTER

NAMESPACE, DRAW = "pilot", 0
TOL = 1e-6  # as c2_replay: LightGBM in the Linux container and on the host can differ in the last bits


def instance_id(experiment: str) -> str:
    return f"{experiment}-0"


def _data(key: bytes, iid: str, n: int, n_private: int) -> dict:
    from bottomless.oracle import checked_class_probs

    inst = generate(key, iid, GeneratorConfig(n_classes=2))
    dr = draws.draw(inst, key, NAMESPACE, DRAW)
    priv = draws.private_inputs(inst, key, rows=n_private)
    P, err = checked_class_probs(inst, priv)
    v, v2 = dr.val_at(n), dr.val2_at(n)
    return {"X": dr.train.X, "y": dr.train.y, "X_eval": np.concatenate([v.X, v2.X, priv]), "val_y": v.y,
            "val2_y": v2.y, "P": P, "err": float(err), "n": n, "k": inst.n_classes}


def _scores(d: dict, F: np.ndarray) -> dict:
    n = d["n"]
    v = risk.log_loss_rows(d["val_y"], F[:n])
    return {"V_ll": float(v.mean()), "V2_ll": float(risk.log_loss_rows(d["val2_y"], F[n:2 * n]).mean()),
            "T_ll": float(risk.exact_log_loss_rows(d["P"], F[2 * n:]).mean()), "v_rows": v}


def _host_loop(proposer, kind: str, d: dict, K: int, seed: int, arm: str) -> list[dict]:
    """The proposals of a K-attempt loop with host evaluation, and the host's predictions of each."""
    from threadpoolctl import threadpool_limits

    from bottomless.references import starters

    rule = rules.rule_for(arm, accept_precision="full", f3_eta_mult=1.0, feedback_digits=4)
    with threadpool_limits(1):
        F0 = starters()["logistic"](seed).fit(d["X"], d["y"]).predict_proba(d["X_eval"])
    inc_scores = _scores(d, F0)
    inc = records.new_record(a=0, t=0, k=0, status="valid", proposer_kind="starter", incumbent_after=0,
                             summary=STARTER_SUMMARY, proposal_sha256=sha256_text(STARTER), fit_seed=seed,
                             accepted=True)
    out, t = [], 0
    for a in range(1, K + 1):
        p = proposer.propose(ProposeRequest(f"{kind}-replay", a, t + 1, t, 0, None, incumbent_view(inc, kind)))
        fit_seed = int(p.seed) if p.seed is not None else seed
        entry = {"a": a, "proposal": p, "seed": fit_seed, "parent": inc["a"]}
        try:
            with threadpool_limits(1):
                t0 = time.perf_counter()
                model = FACTORIES[p.factory](p.params, fit_seed).fit(d["X"], d["y"])
                t1 = time.perf_counter()
                F = _predict_chunks(model, d["X_eval"], PREDICT_CHUNK, d["k"])
                entry.update(F=F, host_fit_seconds=t1 - t0, host_predict_seconds=time.perf_counter() - t1)
        except Exception as e:  # a failed trial, told as failed
            entry.update(F=None, host_error=f"{type(e).__name__}: {e}"[:300])
        valid = entry["F"] is not None
        rec = records.new_record(a=a, t=t + 1 if valid else None, k=t + int(valid), proposer_kind=kind,
                                 status="valid" if valid else "failed", parent_attempt=inc["a"],
                                 failure_stage=None if valid else "train",
                                 failure_kind=None if valid else "train_error",
                                 summary=p.summary, proposal_sha256=sha256_text(p.train_py), fit_seed=fit_seed)
        if valid:
            sc = _scores(d, entry["F"])
            fb = rule.feedback(rules.ScoreSummary(V_ll=sc["V_ll"], v_rows=sc["v_rows"]),
                               rules.ScoreSummary(V_ll=inc_scores["V_ll"], v_rows=inc_scores["v_rows"]))
            rec.update(feedback_value=fb.value, feedback_text=fb.text, would_accept=fb.accepted, accepted=fb.accepted)
            entry.update(host={k: sc[k] for k in ("V_ll", "V2_ll", "T_ll")}, accepted=fb.accepted)
            t += 1
        rec["incumbent_after"] = a if rec["accepted"] else inc["a"]
        proposer.observe(proposer_view(rec, kind))
        if rec["accepted"]:
            inc, inc_scores = rec, sc
        out.append(entry)
    return out


def _sandbox(entries: list[dict], d: dict, sb: sandbox.Sandbox, limits: sandbox.Limits, tol: float) -> list[dict]:
    pt = config.DEFAULTS["predict_time"]
    rows = d["X_eval"].shape[0]
    out = []
    for e in entries:
        p: ControlProposal = e["proposal"]
        res = {"a": e.get("a"), "parent": e.get("parent"), "factory": p.factory, "params": p.params, "seed": e["seed"],
               "summary": p.summary, "proposal_sha256": sha256_text(p.train_py), "accepted": e.get("accepted"),
               "host": e.get("host") or ({k: v for k, v in _scores(d, e["F"]).items() if k != "v_rows"}
                                         if e.get("F") is not None else None), "host_error": e.get("host_error"),
               "host_fit_seconds": e.get("host_fit_seconds"), "host_predict_seconds": e.get("host_predict_seconds")}
        limit = rules.predict_timeout_s(rows, **pt)
        wd = sb.new_workdir()
        try:
            tr = sb.train(wd, p.train_py, d["X"], d["y"], e["seed"])
            pr, F = sb.predict(wd, d["X_eval"], d["k"], timeout=limit) if tr.exit_reason == "ok" else (None, None)
        finally:
            sandbox.remove_hard(wd)
        res.update(sandbox_train=tr.exit_reason, sandbox_train_seconds=tr.seconds, train_limit_s=limits.train_seconds,
                   sandbox_predict=pr.exit_reason if pr is not None else None,
                   sandbox_predict_seconds=pr.seconds if pr is not None else None, predict_limit_s=limit,
                   predict_detail=str(pr.extra.get("reason") or "") if pr is not None and pr.exit_reason != "ok"
                   else None, stderr_tail=(tr.stderr_tail if tr.exit_reason != "ok" else "")[-500:])
        host_limit = rules.host_predict_limit_s(rows, **pt)
        res["within_time_rule"] = {
            "sandbox": tr.exit_reason != "timeout" and (pr is None or pr.exit_reason != "timeout"),
            "host": e.get("F") is None or (e["host_fit_seconds"] <= limits.train_seconds
                                           and e["host_predict_seconds"] <= host_limit)}
        if F is not None and e.get("F") is not None:
            res["max_abs_diff"] = float(np.max(np.abs(F - e["F"])))
            res["sandbox_scores"] = {k: v for k, v in _scores(d, F).items() if k != "v_rows"}
        else:
            res["max_abs_diff"] = None
        res["agree"] = res["max_abs_diff"] is not None and res["max_abs_diff"] <= tol
        out.append(res)
    return out


def replay_slots(experiment: str, slots: SlotPool | None, local: Path | None) -> SlotPool:
    """The machine-wide slot pool a replay takes its one slot from (§8.1); refused when no slot is eligible."""
    if not sandbox.docker_healthy():
        raise RuntimeError("Docker is not running; the replay needs the sandbox image")
    slots = slots or SlotPool(slots_root(local), token=f"{experiment}-{secrets.token_hex(3)}")
    if not slots.eligible():
        raise RuntimeError("no eligible CPU slot (the reference workers hold them); run the replay later")
    return slots


def replay_sandbox(slot, limits: sandbox.Limits, local: Path | None, mount: Path | None) -> sandbox.Sandbox:
    """The runner's launch for a replay holding ``slot``: create and start, the ``bll-<token>`` prefix and labels,
    MOUNT's work root (never ref-hpo's ``bl-`` containers or its work root), the pinned image ID."""
    token, ident = secrets.token_hex(4), records.self_identity()
    sb = sandbox.Sandbox(limits, image=config.APPROVED_IMAGE_ID,
                         root=mounts.work_root(mounts.mount_root(mount, local)), name_prefix=f"bll-{token}",
                         launch="create_start", labels={LABEL_RUNNER: token, LABEL_SLOT: str(slot.index),
                                                        LABEL_PID: str(ident["pid"]),
                                                        LABEL_CREATED: str(ident["created"])},
                         on_container=slot.set_container)
    sb.root.mkdir(parents=True, exist_ok=True)
    return sb


def git_fields() -> dict:
    """The git state by the git-state rule, taken at the start (the code a replay runs is what it imported)."""
    git = git_state(REPO_ROOT)
    out = {k: git.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}
    out["clean_tree"] = out["git_dirty_tracked"] is False and out["git_untracked_code"] is False
    return out


def finish(experiment: str, run_id: str, meta: dict, comparisons_passed: bool, out_root: Path | None) -> dict:
    """``passed`` = the comparisons and a clean tree; the image ID and engine; meta.json written and returned."""
    img = sandbox._docker_quiet("image", "inspect", "--format", "{{.Id}}", config.APPROVED_IMAGE_ID)
    meta.update(image=sandbox.IMAGE, image_id=img.stdout.decode(errors="replace").strip()
                if img is not None and img.returncode == 0 else None, real_engine=sandbox.subprocess is subprocess,
                comparisons_passed=bool(comparisons_passed), passed=bool(comparisons_passed and meta["clean_tree"]),
                finished_utc=datetime.now(timezone.utc).isoformat(), exit_reason="completed")
    out = (Path(out_root) if out_root is not None else REPO_ROOT / "results") / experiment / run_id
    out.mkdir(parents=True, exist_ok=True)
    records.write_json(out / "meta.json", meta, out)
    return meta


def run(experiment: str, run_id: str, kind: str, proposer, *, K: int, extra: Iterable[ControlProposal] = (),
        n: int = 200, n_private: int = 5000, tol: float = TOL, arm: str = "F1", key: bytes = PUBLIC_TEST_KEY,
        out_root: Path | None = None, local: Path | None = None, mount: Path | None = None,
        slots: SlotPool | None = None, settings: dict | None = None) -> dict:
    """Replay a K-attempt ``kind`` loop of ``proposer`` (built on ``instance_id(experiment)``, namespace "pilot",
    draw 0) and the ``extra`` proposals in the sandbox; write and return meta.json."""
    git = git_fields()
    slots = replay_slots(experiment, slots, local)
    started = datetime.now(timezone.utc).isoformat()
    iid = instance_id(experiment)
    seed = seeds.fit_seed(key, NAMESPACE, iid, DRAW, "per_draw")
    limits = sandbox.Limits()
    with slots.acquire(holder=f"{experiment}-{run_id}") as slot:
        d = _data(key, iid, n, n_private)
        entries = _host_loop(proposer, kind, d, K, seed, arm)
        for p in extra:
            entries.append({"a": None, "proposal": p, "seed": seed, **_host_fit(p, d, seed)})
        results = _sandbox(entries, d, replay_sandbox(slot, limits, local, mount), limits, tol)
    diffs = [r["max_abs_diff"] for r in results]
    meta = {"experiment": experiment, "run_id": run_id, "kind": kind, "settings": settings or {}, "K": K,
            "n_extra": len(results) - K, "instance_id": iid, "namespace": NAMESPACE, "draw": DRAW, "n_val": n,
            "n_private": n_private, "oracle_max_err": d["err"], "fit_seed_policy": "per_draw", "arm": arm, **git,
            "tolerance": tol, "max_abs_diff": None if any(x is None for x in diffs) else max(diffs, default=0.0),
            "n_disagree": sum(not r["agree"] for r in results),
            "within_time_rule": all(r["within_time_rule"]["sandbox"] for r in results),
            "host_within_time_rule": all(r["within_time_rule"]["host"] for r in results),
            "proposals": results, "started_utc": started}
    return finish(experiment, run_id, meta, all(r["agree"] and r["within_time_rule"]["sandbox"] for r in results),
                  out_root)


def _host_fit(p: ControlProposal, d: dict, seed: int) -> dict:
    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        t0 = time.perf_counter()
        model = FACTORIES[p.factory](p.params, seed).fit(d["X"], d["y"])
        t1 = time.perf_counter()
        F = _predict_chunks(model, d["X_eval"], PREDICT_CHUNK, d["k"])
    return {"F": F, "host_fit_seconds": t1 - t0, "host_predict_seconds": time.perf_counter() - t1}


def summary_line(meta: dict) -> str:
    return (f"passed={meta['passed']} (comparisons {meta['comparisons_passed']}, clean tree {meta['clean_tree']}) "
            f"max_abs_diff={meta['max_abs_diff']} disagree={meta.get('n_disagree')} "
            f"within_time_rule={meta.get('within_time_rule')} "
            f"-> results/{meta['experiment']}/{meta['run_id']}/meta.json")
