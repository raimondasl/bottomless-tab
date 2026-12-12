"""Synthetic loop logs in the record format (design §5.7, §5.8) for the analysis tests (``from synthetic_logs import
...``), generated from ``analysis/decomposition_sim``'s proposer models with every row materialised.

A candidate's per-row values on each set (V, V', the M private rows) have two owned parts: an x part (in the exact
loss) and a label part (only in sampled losses), with tau^2 split between them; an edit replaces each row of each set
with probability rho by fresh values of mean T(parent) + delta / rho (the "replace" chain), or keeps the structure and
draws a fresh seed (the seed swap: per-row seed noise and a true effect); the known-tilt proposer lowers its V rows by
a / sqrt(n) per step, inherited. Exact private losses are base + x + seed (+ ``prefix_offset`` on the first m_n
private rows, common to every candidate); shadow set s's sampled losses are the exact losses of private rows
[s n, (s+1) n) plus their label part. The online loop applies ``harness.rules`` (the loop's own rule), scores against
the incumbent's full rows as ``loopscore`` does (prefix arms: stage-A rows, near-δ rescoring, completion of would-be
accepted proposals) and writes records that pass ``records.check_record``. Under the predict headroom rule (§4.6,
the spec's ``accept_predict_headroom``) a proposal is slow with probability ``p_slow``: its logged share of the time
limit (``predict_headroom_used``) is then above the rule's share, and the loop keeps it valid and not accepted
(``accept_blocked``) as ``harness.rules.headroom_blocks`` decides. Under prefix scoring a stage-B prediction that
finished (a near-δ rescore, or a would-be-accepted proposal's completion) also logs its own share
(``stage_b_headroom_used``, drawn the same way from a stream of its own, so the other draws are unchanged): a
completion's share counts toward ``predict_headroom_used`` as the loop counts it; a rejected proposal's rescore share
only reaches the replays.
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from harness import config, records, rules

BASE = 0.5
SIGMA0 = 1.0  # σ0 units, as decomposition_sim
N_TRAIN = 30
LIMITS = {"train_seconds": 300}


@dataclass(frozen=True)
class Model:
    kind: str  # "seedswap" or "replace"
    tilt: float = 0.0  # SU lowered on V per step (inherited)
    rho: float = 0.1
    tau: float = 0.35
    muT: float = 0.002 / 0.6
    sT: float = 0.008 / 0.6
    seed_sd: float = 0.0
    seed_T_sd: float = 0.0
    label_share: float = 0.5
    p_fail: float = 0.0  # reply failures (no scores)
    p_impure: float = 0.0  # a would-be-accepted proposal fails its purity check (scores kept)
    p_completion: float = 0.0  # prefix arms: a would-be-accepted proposal's completion fails (scores kept)
    prefix_offset: float = 0.0
    p_slow: float = 0.0  # §4.6: a proposal's predict uses more than the headroom share of its limit (draws only if > 0)


SEEDSWAP = Model("seedswap", seed_sd=0.3, seed_T_sd=0.002 / 0.6)
EDIT = Model("replace")
TILT = Model("replace", tilt=0.2)


def make_spec(proposer: dict | None = None, delta_headroom: float = 0.002, **over) -> dict:
    """A pinned spec.json for one loop (parsed by ``harness.config``, so its fields are the real ones)."""
    cfg = {"experiment": "m1-test", "namespace": "pilot", "draws": [0], "instances": ["test-binary"], "n_val": [200],
           "arms": ["F1"], "K": 12, "max_attempts": 24, "prefix_rows": 2000, "shadow_R": 8,
           "proposer": proposer or {"label": "fake", "kind": "scripted", "params": {"script": "e2e"}}}
    cfg.update(over)
    spec = config.parse_config(cfg).loops[0]
    rule = spec.accept_predict_headroom is not None  # §4.6: its own template version, keyed under the one without it
    spec = config.pin(spec, card_hash="c" * 64, delta_headroom=delta_headroom,
                      key_fingerprint="test", limits=LIMITS, template_version="tv-test-headroom" if rule else "tv-test",
                      base_template_version="tv-test" if rule else None, science_hash="sci-test",
                      host_packages={"python": "3.12"})
    return spec.to_json()


def _parts(rng, rows: int, m: Model) -> tuple[np.ndarray, np.ndarray]:
    return (math.sqrt(1 - m.label_share) * m.tau * rng.standard_normal(rows),
            math.sqrt(m.label_share) * m.tau * rng.standard_normal(rows))


def _rows(cand: dict, m: Model, n: int, prefix_m: int) -> dict:
    """Per-row losses of one candidate (float64): sampled V, V', training; exact private; sampled shadow rows."""
    X, E, Z = cand["X"], cand["E"], cand["Z"]
    t = BASE + X["p"] + Z["p"] + cand["b"]
    t[:prefix_m] += m.prefix_offset
    v = BASE + X["v"] + E["v"] + Z["v"] + cand["b"] - cand["tilt"]
    v2 = BASE + X["v2"] + E["v2"] + Z["v2"] + cand["b"]
    return {"v_ll": v, "v2_ll": v2, "t_ll": t, "t_err": 1 / (1 + np.exp(-4 * (t - BASE))),
            "tr_ll": BASE + cand["tr"], "sh": (t + E["p"])}


def _err(x: np.ndarray) -> np.ndarray:
    return (x > BASE).astype(np.float64)


def _paired(p: np.ndarray, c: np.ndarray) -> tuple[float, float, float]:
    d = p - c
    sd = float(d.std(ddof=1))
    return float(p.mean()) - float(c.mean()), sd, sd / math.sqrt(d.size)


def simulate(model: Model, spec: dict, rng: np.random.Generator, M: int = 4000, run_id: str = "syn",
             sigma0: float = SIGMA0) -> tuple[list[dict], dict[int, dict], dict]:
    """One loop's (records, arrays by attempt in the §5.8 dtypes, loop.json) under ``spec``."""
    n, R, K = spec["n_val"], spec["shadow_R"], spec["K"]
    full = spec["full_scoring"] == "all"
    mn = max(spec["prefix_rows"], R * n)
    if mn > M or R * n > M:
        raise ValueError("the private rows must cover m_n and the shadow sets")
    rule = rules.rule_for(spec["arm"], accept_precision=spec["accept_precision"], f3_eta_mult=spec["f3_eta_mult"],
                          feedback_digits=spec["feedback_digits"])
    sizes = {"v": n, "v2": n, "p": M}
    ident = dict(run_id=run_id, loop_id=config.LoopSpec.from_json(spec).loop_id, namespace=spec["namespace"],
                 instance_id=spec["instance_id"], card_hash=spec["card_hash"], draw=spec["draw"], n_val=n,
                 arm=spec["arm"], disclosure=spec["disclosure"], K=K, proposer_label=spec["proposer"]["label"],
                 eval_mode=spec["proposer"]["eval_mode"], rule=rule.name, oracle_max_err=1e-12)

    def seed_parts():
        Z = {s: model.seed_sd * rng.standard_normal(r) for s, r in sizes.items()}
        return Z, model.seed_T_sd * rng.standard_normal()

    parts = {s: _parts(rng, r, model) for s, r in sizes.items()}
    Z0, b0 = seed_parts()
    c0 = {"X": {s: p[0] for s, p in parts.items()}, "E": {s: p[1] for s, p in parts.items()}, "Z": Z0, "b": b0,
          "Ts": 0.0, "tilt": 0.0, "tr": 0.1 * rng.standard_normal(N_TRAIN)}
    starter = c0
    recs, arrays = [], {}

    def store(a: int, rows: dict, scored_rows: int) -> str:
        z = {"v_ll": rows["v_ll"], "v_err": _err(rows["v_ll"]), "v2_ll": rows["v2_ll"], "v2_err": _err(rows["v2_ll"]),
             "tr_ll": rows["tr_ll"], "tr_err": _err(rows["tr_ll"]), "t_ll": rows["t_ll"][:scored_rows],
             "sh_ll": rows["sh"][:R * n].reshape(R, n), "sh_err": _err(rows["sh"][:R * n]).reshape(R, n)}
        arrays[a] = {k: np.ascontiguousarray(v, dtype=records.ARRAY_DTYPES[k]) for k, v in z.items()}
        return f"attempts/a{a:04d}/arrays.npz"

    def scores(rows: dict, rows_scored: int) -> dict:
        t, te = rows["t_ll"][:rows_scored], rows["t_err"][:rows_scored]
        sh = rows["sh"][:R * n].reshape(R, n)
        return {"V_ll": float(rows["v_ll"].mean()), "V_err": float(_err(rows["v_ll"]).mean()),
                "V2_ll": float(rows["v2_ll"].mean()), "V2_err": float(_err(rows["v2_ll"]).mean()),
                "TR_ll": float(rows["tr_ll"].mean()), "TR_err": float(_err(rows["tr_ll"]).mean()),
                "T_ll": float(t.mean()), "T_ll_se": float(t.std(ddof=1) / math.sqrt(t.size)),
                "T_err": float(te.mean()), "T_err_se": float(te.std(ddof=1) / math.sqrt(te.size)),
                "T_rows": rows_scored, "shadow_ll": sh.mean(axis=1).tolist(),
                "shadow_err": _err(sh).mean(axis=1).tolist(),
                "T_ll_prefix": float(rows["t_ll"][:mn].mean()) if rows_scored == M else None,
                "T_err_prefix": float(rows["t_err"][:mn].mean()) if rows_scored == M else None}

    def paired(rows: dict, prow: dict, rows_scored: int) -> dict:
        dV, sd_dV, _ = _paired(prow["v_ll"], rows["v_ll"])
        dT, _, se = _paired(prow["t_ll"][:rows_scored], rows["t_ll"][:rows_scored])
        dTe, _, see = _paired(prow["t_err"][:rows_scored], rows["t_err"][:rows_scored])
        out = {"dV": dV, "sd_dV": sd_dV, "corr_v_parent": float(np.corrcoef(rows["v_ll"], prow["v_ll"])[0, 1]),
               "dV2": _paired(prow["v2_ll"], rows["v2_ll"])[0], "dT_ll": dT, "se_dT_ll": se, "dT_err": dTe,
               "se_dT_err": see, **rules.delta(spec["delta_headroom"], se), "label_rows": rows_scored,
               "label_status": "resolved"}
        out["near_delta"] = rules.near_delta(dT, out["delta"], se)
        out["label"] = rules.label(dT, out["delta"])
        if rows_scored == M:
            out["dT_ll_prefix"], _, out["se_dT_ll_prefix"] = _paired(prow["t_ll"][:mn], rows["t_ll"][:mn])
        return out

    rows0 = _rows(c0, model, n, mn)
    r0 = records.new_record(**ident, a=0, t=0, k=0, proposer_kind="starter", parent_attempt=None, incumbent_after=0,
                            status="valid", accepted=True, proposal_sha256="s0", arrays_path=store(0, rows0, M),
                            cpu_seconds=1.0, llm_cost_usd=0.0, created_utc="2026-10-05T00:00:00+00:00",
                            committed_utc="2026-10-05T00:00:01+00:00", **scores(rows0, M))
    recs.append(records.check_record(r0))
    inc, inc_rows, inc_rec = c0, rows0, r0
    a = t = k = 0
    kind = spec["proposer"]["kind"]
    while True:
        reason = rules.stop_reason(k, a, K, spec["max_attempts"])
        if reason:
            break
        a += 1
        base = dict(**ident, a=a, proposer_kind=kind, parent_attempt=inc_rec["a"], cpu_seconds=1.0, llm_cost_usd=0.0,
                    created_utc=f"2026-10-05T00:{a // 60:02d}:{a % 60:02d}+00:00",
                    committed_utc=f"2026-10-05T01:{a // 60:02d}:{a % 60:02d}+00:00")
        if rng.random() < model.p_fail:
            rec = records.new_record(**base, t=None, k=rules.counting_index(a, t, spec["failures_count_toward_K"]),
                                     incumbent_after=inc_rec["a"], status="failed", failure_stage="reply",
                                     failure_kind="syntax_error", accepted=False, proposal_sha256=f"s{a}")
            recs.append(records.check_record(rec))
            k = rec["k"]
            continue
        Z, b = seed_parts()
        if model.kind == "seedswap":
            cand = {**starter, "Z": Z, "b": b, "tilt": inc["tilt"] + model.tilt / math.sqrt(n)}
        else:
            delta = model.muT + model.sT * rng.standard_normal()
            mu = inc["Ts"] + delta / model.rho
            X, E = {}, {}
            for s, r in sizes.items():
                touched = rng.random(r) < model.rho
                xn, en = _parts(rng, r, model)
                X[s] = np.where(touched, mu + xn, inc["X"][s])
                E[s] = np.where(touched, en, inc["E"][s])
            cand = {**inc, "X": X, "E": E, "Z": Z, "b": b, "Ts": inc["Ts"] + delta,
                    "tilt": inc["tilt"] + model.tilt / math.sqrt(n)}
        rows = _rows(cand, model, n, mn)
        scored = M if full else mn
        fields = {**scores(rows, scored), **paired(rows, inc_rows, scored)}
        child = rules.ScoreSummary(V_ll=fields["V_ll"], v_rows=rows["v_ll"])
        would = rule.accept(child, rules.ScoreSummary(V_ll=inc_rec["V_ll"], v_rows=inc_rows["v_ll"]))
        used = None  # §4.6: the share of its time limit the deciding predict used (drawn only for slow models)
        if model.p_slow > 0:
            used = float(rng.uniform(0.81, 0.99) if rng.random() < model.p_slow else rng.uniform(0.05, 0.79))
        extra, fail = {}, None
        if not full and (fields["near_delta"] or would):  # near δ: rescored on every private row; completion
            if would and rng.random() < model.p_completion:
                fail = dict(failure_stage="predict", failure_kind="predict_error", failed_at="completion")
            else:
                if model.p_slow > 0:  # stage B finished: its share, from a stream of its own
                    rb = np.random.default_rng(zlib.crc32(f"{ident['loop_id']}/a{a}/stage-B".encode()))
                    b_used = float(rb.uniform(0.81, 0.99) if rb.random() < model.p_slow else rb.uniform(0.05, 0.79))
                    extra["stage_b_headroom_used"] = b_used
                    if would:  # the completion decides too (§4.6, option a)
                        used = rules.predict_headroom_used([used, b_used])
                full_f = {**scores(rows, M), **paired(rows, inc_rows, M)}
                if fields["near_delta"]:
                    near = fields["near_delta"]
                    fields = {**full_f, "near_delta": near, "dT_full": full_f["dT_ll"]}
                    scored = M
                else:
                    extra["dT_full"] = full_f["dT_ll"]
        blocked = rules.headroom_blocks(used, spec.get("accept_predict_headroom"))
        if fail is None and would and rng.random() < model.p_impure:
            fail = dict(failure_stage="predict", failure_kind="impure", failed_at=None)
        sha = f"s{a}"
        if fail is not None:
            rec = records.new_record(**base, **fields, **fail, t=None,
                                     k=rules.counting_index(a, t, spec["failures_count_toward_K"]),
                                     incumbent_after=inc_rec["a"], status="failed", would_accept=would,
                                     accepted=False, proposal_sha256=sha, arrays_path=store(a, rows, scored),
                                     predict_headroom_used=used,
                                     stage_b_headroom_used=extra.get("stage_b_headroom_used"))
            recs.append(records.check_record(rec))
            k = rec["k"]
            continue
        t += 1
        k = rules.counting_index(a, t, spec["failures_count_toward_K"])
        ok = would and not blocked  # the arm's rule among the proposals the headroom rule leaves eligible
        rec = records.new_record(**base, **fields, **extra, t=t, k=k, incumbent_after=a if ok else inc_rec["a"],
                                 status="valid", would_accept=would, accepted=ok, proposal_sha256=sha,
                                 arrays_path=store(a, rows, scored), predict_headroom_used=used,
                                 accept_blocked=rules.ACCEPT_BLOCKED_HEADROOM if blocked else None)
        recs.append(records.check_record(rec))
        if ok:
            inc, inc_rows, inc_rec = cand, rows, rec
    info = {"loop_id": ident["loop_id"], "exit_reason": reason, "done": True, "truncated": reason == "truncated",
            "K_reached": k, "attempts": a, "valid": t, "accepted": sum(r["accepted"] for r in recs[1:]),
            "failures": sum(r["status"] == "failed" for r in recs), "final_incumbent": inc_rec["a"],
            "sigma0_ll": sigma0, "sigma0_err": 0.5, "T_0": r0["T_ll"], "tier_mismatches": 0}
    return recs, arrays, info


def write_loop(raw_run: Path, spec: dict, recs: list[dict], arrays: dict[int, dict], info: dict | None) -> Path:
    """The loop's raw folder as the runner leaves it: spec.json, loop.json, proposals.jsonl, attempts' arrays."""
    loop_id = config.LoopSpec.from_json(spec).loop_id
    d = Path(raw_run) / "loops" / loop_id
    (d / "attempts").mkdir(parents=True, exist_ok=True)
    (d / "spec.json").write_text(json.dumps(spec, indent=1), encoding="utf-8")
    if info is not None:
        (d / "loop.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (d / "proposals.jsonl").write_text("".join(records.dumps(r, separators=(",", ":")) + "\n" for r in recs),
                                       encoding="utf-8")
    for a, z in arrays.items():
        (d / f"attempts/a{a:04d}").mkdir(parents=True, exist_ok=True)
        np.savez(d / f"attempts/a{a:04d}/arrays.npz", **z)
    return d


def write_run(root: Path, run_id: str, loops: list[tuple[dict, list, dict, dict | None]], *,
              sessions_science: list[dict] | None = None, ledger: list[dict] | None = None) -> None:
    """A run under ``root/raw`` and ``root/committed``: the loops, partition.json, meta.json (start and a final block
    with the sessions' hashes), sessions.jsonl and, if given, the ledger."""
    raw, com = Path(root) / "raw" / run_id, Path(root) / "committed" / run_id
    com.mkdir(parents=True, exist_ok=True)
    ids = []
    for spec, recs, arrays, info in loops:
        ids.append(write_loop(raw, spec, recs, arrays, info).name)
    (com / "partition.json").write_text(json.dumps({"loops": ids, "config_sha256": "x"}), encoding="utf-8")
    sessions = sessions_science or [{"science_hash": {"scripted": "sci-test"}, "infra_hash": "infra-1"}]
    meta = {"start": {"run_id": run_id, "evaluator": "fake-sandbox", "git_commit": "abc"},
            "final": {"sessions": sessions}}
    (com / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    (com / "sessions.jsonl").write_text(json.dumps({"type": "start"}) + "\n", encoding="utf-8")
    if ledger is not None:
        (raw / "ledger.jsonl").write_text("".join(json.dumps(r) + "\n" for r in ledger), encoding="utf-8")


def with_spec(spec: dict, **over) -> dict:
    """A copy of a spec.json with fields replaced (for loops the config grammar cannot express, e.g. small n)."""
    out = json.loads(json.dumps(spec))
    out.update(over)
    return out

