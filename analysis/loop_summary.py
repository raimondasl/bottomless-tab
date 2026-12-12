"""The G1 inputs from loop runs' raw records (design §1.1 item 9, §5.9, §10.4, §10.8; PLAN §4, §10, §14 K2/K3).

    uv run python -m analysis.loop_summary --run-id <run_id> [--run-id <run_id> ...] [--exploratory]

Reads only raw records (``results/raw/loops/<run_id>/``: each loop's spec.json, loop.json, proposals.jsonl and
sandbox_check.json, the run's ledger.jsonl) and committed files (``results/loops/<run_id>/`` meta.json,
sessions.jsonl, partition.json; ``results/ref-hpo/*/pairs-*.jsonl``); no Docker, no key, no master seed. Writes
``summary.md`` and ``summary.json`` to ``results/loops/<run_id>/`` (several runs: ``results/loops/joint-<id>+<id>/``,
or ``--out``) and ``loops.jsonl`` (one line per finished loop: the CLAUDE.md per-loop fields and headline numbers),
into each run's folder on a default invocation, else beside the summary.

- **E1-E6 inputs** at the nested reads K = 10, 30, 100 (300) up to the loop's K, and K itself, by the spec's counting
  index and ``truncated_K_rule`` (``rules.read_at_K``, the rule the loop and the sandbox check use); every group is
  reported with all loops, without truncated loops (§4.5: every read of a loop flagged truncated left out) and,
  as an extra, without truncated reads (reads above K_reached), with the truncation counts. T is always on the full
  private set: an accepted prefix-scored proposal's full T is its parent's minus its logged ``dT_full`` (§5.4).
  SU = value / (σ0 / sqrt(n)), σ0 of the draw (loop.json). E3 joins R_ref per (namespace, instance, draw) from
  ref-hpo pairs (card hash checked); a missing pair is "pending", never imputed, and an ambiguous one is not used;
  reads are counted by pair status. Every gain is from the loop's index 0 (the starter; C2's own base model, §6.1).
  E4 and E5 use the labels as logged (a prefix label for prefix-scored proposals, definition 10); E5's input is the
  AUC of dV for the label. E3 and E6 intervals are two-stage cluster bootstraps (instances, then loops; PLAN §10).
- **K2 and K3 inputs** (K2's "within 1% of R_ref" is T_K − R_ref ≤ 1% of the headroom, the researcher's reading of
  2026-10-05; T_K ≤ 1.01 R_ref is also reported but not used by K2; its headroom closed at n = 20k is pending while any planned n = 20k loop is not done or has no
  pair), **admission criterion 3** with the §10.4 interval (the wider of a block bootstrap over incumbent segments
  and a Wilson interval with the design effect estimated from instances with at least 2 loops; "provisional" while
  the design effect cannot be estimated), **between-instance and loop SDs** in SU, **C5's calibration targets**
  beside the agent's on the cells they share (dT on the m_n rows a prefix-scored dT uses; null edits,
  ``proposal_sha256`` equal to the parent's, counted and excluded in a second row; agent cells without a C5 loop and
  C5 loops without an agent are listed), **cost, tokens and timing** per loop from the ledgers (list and billed; call
  latency) and the records (container, host and slot-wait seconds), failure kinds, cut replies over all replies,
  truncated loops, time-outs, near-δ, how often δ's SE term binds, the impure rate in the V-independent purity
  sample, tier mismatches, sandbox checks (from each loop's ``sandbox_check.json``, the check's commit point), and the
  valid proposals the predict headroom rule kept from acceptance (§4.6; ``accept_blocked``).
- **Acceptance** is read from the records' logged ``accepted`` flags and incumbent path (``rules.read_at_K``), never
  re-derived here, so a proposal the predict headroom rule blocked is never an incumbent in any estimand; the replays
  of the rule are ``analysis/loop_replay.py``'s, which apply the same eligibility (``rules.headroom_eligible``).
- **Joins** use ``config.experiment_key`` (§5.9), never the loop id: a *cell* is the key without the proposer (an
  agent and its controls in one cell join), a *variant* the key's proposer, a *setting* the cell without instance,
  draw and n. Loops of different namespaces are refused unless ``--exploratory`` (then every output says so). Loops
  of one proposer kind that ran under different science hashes, in one run or across the selected runs, are flagged.
  The key leaves the predict headroom rule out (§4.6, the researcher's decision of 2026-10-09: a loop with the rule
  and the controls of its cell join), so the cells and agent variants whose agent loops differ in
  ``accept_predict_headroom`` are flagged the same way (``headroom_mix``), never refused. A loop on a machine other
  than the N100 (``harness/machines.py``) has its machine and time factor in its key, so no cell mixes machines; the
  agent and control variants whose loops ran on more than one machine, or on one machine at more than one factor,
  which tables that pool a variant's loops more widely than a cell do mix (``ops``' variant totals among them), are
  flagged (``machine_mix``), never refused, and every loop row records its machine and factor (a spec without them
  ran on the N100).

Only loops whose loop.json says ``done`` enter the estimands; the others are listed as pending.

**Sensitivity readings with loops left out** (decisions.md, 2026-10-12 (evening), item 2; not pre-registered):
``--exclude-loops FILE`` (loop ids, one per line) or ``--exclude-affected <contention attempts.csv>`` (the ``affected``
rule of ``analysis/contention_rules.py``; the researcher decided both readings, side by side: decisions.md, 2026-10-12
(night)), with ``--out`` naming a folder of its own (refused otherwise; refused for a selected run's own folder or
the selected runs' default joint folder in any order, and for a folder that already holds a summary.json without loops
left out). The named loops are dropped before anything is computed (the estimands, flags, pairing and K2's planned
loops): a listed loop from every selected run, a loop the rule names from the record's pilot run only. Control loops
sharing a cell with a left-out loop stay in. Every output says which loops were left out and why: summary.md's banner,
summary.json's ``exclusion`` block and a ``sensitivity`` field on every loops.jsonl line (with whether each left-out
loop was done, and its model and tier, so that ``analysis/g1_budget.py`` can account for it). Without either option
nothing of this appears.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
import zlib
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import contention_rules as cr
from bottomless.seeds import REPO_ROOT
from controls.sandbox_check import CHECK as SANDBOX_CHECK
from controls.sandbox_check import pending as check_pending
from harness import config, machines, records, rules

RAW_ROOT = REPO_ROOT / "results" / "raw" / "loops"
COMMITTED_ROOT = REPO_ROOT / "results" / "loops"
REF_HPO_ROOT = REPO_ROOT / "results" / "ref-hpo"
NESTED_K = (10, 30, 100, 300)  # §5.9: nested reads of one trajectory (300 in M2)
AGENT_KINDS = ("llm", "scripted")  # proposers whose code is reply text (scripted: the dry run's stand-in)
C3_KINDS = ("c3-random", "c3-tpe")
CALL_TYPES = ("call", "call_unknown", "call_failed")
SUBSETS = ("all", "no_truncated_loops", "no_truncated_reads")  # §4.5: with and without truncated loops (+ reads)
REF_STATUSES = ("ok", "pending", "card mismatch", "no reference", "ambiguous")
TIMING = ("train_seconds", "predict_seconds", "host_fit_seconds", "host_predict_us_per_row", "host_score_seconds",
          "slot_wait_seconds", "api_seconds")  # §5.9 G1 timing: record fields, per attempt
CRIT3_BOUNDS = (0.10, 0.90)  # PLAN §5.1 criterion 3 (decision 13, confirmed 2026-10-04)
HEADROOM_N = 20_000  # K2 and the G1 row: headroom closed at n = 20k
K2_HEADROOM, G1_HEADROOM = 0.10, 0.20
K3_N, K3_SU = 200, 0.5
WITHIN_REF = 0.01  # K2: "loops reach the reference within 1%"
Z95 = 1.959963984540054
BOOTSTRAP, SEED = 2000, 20261016


class SummaryRefused(ValueError):
    """The selection cannot be summarised as asked (namespaces pooled without --exploratory, no loops)."""


# loading ----------------------------------------------------------------------------------------------------------
def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def loop_keys(spec_json: dict) -> dict:
    """The §5.9 join keys of one loop: its ``experiment_key`` (and id), the cell (the key without the proposer), the
    variant (the key's proposer) and the setting (the cell without instance, draw and n)."""
    spec = config.LoopSpec.from_json(spec_json)
    key = config.experiment_key(spec)
    cell = {k: v for k, v in key.items() if k != "proposer"}
    setting = {k: v for k, v in cell.items() if k not in ("instance_id", "draw", "n_val")}
    return {"loop_id": spec.loop_id, "experiment_key_id": config.experiment_key_id(spec), "cell": cell,
            "cell_id": _sha(cell)[:12], "variant": key["proposer"], "variant_id": _sha(key["proposer"])[:12],
            "setting": setting, "setting_id": _sha(setting)[:12]}


@dataclass
class LoopLog:
    run_id: str
    dir: Path
    spec: dict
    info: dict | None
    records: list[dict]
    keys: dict

    loop_id = property(lambda self: self.keys["loop_id"])
    kind = property(lambda self: self.spec["proposer"]["kind"])
    label = property(lambda self: self.spec["proposer"]["label"])
    n = property(lambda self: int(self.spec["n_val"]))
    done = property(lambda self: bool(self.info and self.info.get("done")) and bool(self.records))

    def arrays(self, a: int, keys: tuple[str, ...] = ("t_ll", "v_ll", "v2_ll", "sh_ll")) -> dict[str, np.ndarray]:
        """Attempt a's per-row arrays (only ``keys``: an npz member is read when it is accessed)."""
        path = self.records[a].get("arrays_path")
        if not path:
            raise ValueError(f"{self.loop_id} a{a} has no arrays")
        with np.load(self.dir / path, allow_pickle=False) as z:
            return {k: z[k] for k in keys if k in z.files}


@dataclass
class RunLog:
    run_id: str
    raw: Path
    committed: Path
    meta: dict | None
    partition: dict | None
    sessions: list[dict]
    ledger: list[dict]
    loops: list[LoopLog]
    not_started: list[str] = field(default_factory=list)

    def planned(self) -> list[dict]:
        """Every loop of the run's config with its join keys and whether it is done: started loops from their
        spec.json, the others from meta.json's start block (which lists every loop of the config)."""
        out = [{**lg.keys, "arm": lg.spec["arm"], "instance_id": lg.spec["instance_id"], "n_val": lg.n,
                "done": lg.done} for lg in self.loops]
        specs = ((self.meta or {}).get("start") or {}).get("loops") or {}
        for loop_id in self.not_started:
            s = specs.get(loop_id)
            if s is None:
                out.append({"loop_id": loop_id, "unknown": True, "done": False})
                continue
            s = {k: v for k, v in s.items() if k != "experiment_key_id"}
            out.append({**loop_keys(s), "arm": s["arm"], "instance_id": s["instance_id"], "n_val": int(s["n_val"]),
                        "done": False})
        return out


def _read_json(path: Path) -> dict | None:
    try:
        return records.read_json(path)
    except (OSError, ValueError):
        return None


def load_run(run_id: str, raw_root: Path = RAW_ROOT, committed_root: Path = COMMITTED_ROOT) -> RunLog:
    raw, committed = Path(raw_root) / run_id, Path(committed_root) / run_id
    if not (raw / "loops").is_dir():
        raise SummaryRefused(f"no raw loop records for run {run_id!r} under {raw}")
    partition = _read_json(committed / "partition.json")
    ids = list(partition["loops"]) if partition and partition.get("loops") else \
        sorted(p.name for p in (raw / "loops").iterdir() if p.is_dir())
    loops, not_started = [], []
    for loop_id in ids:
        d = raw / "loops" / loop_id
        spec = _read_json(d / "spec.json")
        if spec is None:
            not_started.append(loop_id)
            continue
        recs = sorted(records.read_jsonl(d / "proposals.jsonl"), key=lambda r: r["a"])
        lg = LoopLog(run_id, d, spec, _read_json(d / "loop.json"), recs, loop_keys(spec))
        if lg.loop_id != loop_id:
            raise SummaryRefused(f"{d}: spec.json describes {lg.loop_id}, not {loop_id}")
        loops.append(lg)
    seen, ledger = set(), []
    for r in records.read_jsonl(raw / "ledger.jsonl"):
        if r.get("type") in CALL_TYPES and r.get("call_id") not in seen:  # idempotent by call id (§7.3)
            seen.add(r["call_id"])
            ledger.append(r)
    sessions = records.read_jsonl(committed / "sessions.jsonl")
    return RunLog(run_id, raw, committed, _read_json(committed / "meta.json"), partition, sessions, ledger, loops,
                  not_started)


def check_pooling(runs: list[RunLog], exploratory: bool) -> list[str]:
    """The namespaces of the selected loops; pooling more than one is refused unless ``exploratory`` (LG-10)."""
    ns = sorted({lg.spec["namespace"] for r in runs for lg in r.loops})
    if not ns:
        raise SummaryRefused("the selected runs have no started loops")
    if len(ns) > 1 and not exploratory:
        raise SummaryRefused(f"the selected loops span namespaces {ns}; pooling them is refused (LG-10). Summarise "
                             f"one namespace at a time, or pass --exploratory to label the pooled output exploratory")
    return ns


def unique_runs(run_ids: list[str]) -> list[str]:
    """The run ids in order, each once (a run named twice would count its loops twice)."""
    return list(dict.fromkeys(run_ids))


def apply_exclusion(runs: list[RunLog], exclude: cr.Exclusion) -> list[dict]:
    """A sensitivity reading: drop the loops ``exclude`` names for each run (``Exclusion.why``: the rule's loops in
    the record's pilot run only) from its started loops and from its not-started ones (so K2's planned loops lose them
    too), before anything is computed. Returns what was left out, with why, whether it was done, and its model and
    tier (None for a loop not started)."""
    out = []
    for run in runs:
        keep = []
        for lg in run.loops:
            why = exclude.why(run.run_id, lg.loop_id)
            if why is not None:
                p = lg.spec.get("proposer") or {}
                out.append({"run_id": run.run_id, "loop_id": lg.loop_id, "started": True, "done": lg.done,
                            "model_requested": p.get("model"), "tier": p.get("tier"), "why": why})
            else:
                keep.append(lg)
        gone = [lid for lid in run.not_started if exclude.why(run.run_id, lid) is not None]
        out += [{"run_id": run.run_id, "loop_id": lid, "started": False, "done": False, "model_requested": None,
                 "tier": None, "why": exclude.why(run.run_id, lid)} for lid in gone]
        run.loops = keep
        run.not_started = [lid for lid in run.not_started if lid not in gone]
    return out


def _science(runs: list[RunLog]) -> tuple[dict[str, set], dict[str, set]]:
    sci: dict[str, set] = defaultdict(set)
    sess_sci: dict[str, set] = defaultdict(set)
    for run in runs:
        for lg in run.loops:
            sci[lg.kind].add(lg.spec.get("science_hash"))
        for s in ((run.meta or {}).get("final") or {}).get("sessions") or []:
            for k, h in (s.get("science_hash") or {}).items():
                sess_sci[k].add(h)
    return sci, sess_sci


def hash_flags(run: RunLog) -> dict:
    """Science hashes per proposer kind across the run's loop specs and sessions, and the sessions' infra hashes; a
    kind with more than one science hash is flagged (§5.9, §8.7)."""
    sci, sess_sci = _science([run])
    sessions = ((run.meta or {}).get("final") or {}).get("sessions") or []
    infra = sorted({s.get("infra_hash") for s in sessions if s.get("infra_hash")})
    mixed = sorted(k for k in set(sci) | set(sess_sci) if len(sci.get(k, set()) | sess_sci.get(k, set())) > 1)
    return {"science_hashes": {k: sorted(map(str, v)) for k, v in sorted(sci.items())},
            "session_science_hashes": {k: sorted(map(str, v)) for k, v in sorted(sess_sci.items())},
            "mixed_science_hash": mixed, "infra_hashes": infra, "mixed_infra_hash": len(infra) > 1}


def joint_hash_flags(runs: list[RunLog]) -> dict:
    """The proposer kinds whose loops (or sessions) ran under more than one science hash across all selected runs:
    the experiment key excludes the hash, so such loops share groups and cells (§5.9)."""
    sci, sess_sci = _science(runs)
    hashes = {k: sorted(map(str, sci.get(k, set()) | sess_sci.get(k, set()))) for k in sorted(set(sci) | set(sess_sci))}
    return {"science_hashes": hashes, "mixed_science_hash": sorted(k for k, v in hashes.items() if len(v) > 1)}


def headroom_mix(loops: list[LoopLog]) -> dict:
    """§4.6, §5.9: the experiment key leaves the predict headroom rule out (the researcher's decision of 2026-10-09, as
    for ``full_scoring``: an agent loop with the rule joins the control loops of its cell, which never carry it), so
    agent loops (``AGENT_KINDS``) run with and without the rule, or with different shares, share keys, cells and
    groups. Flagged, never refused, as loops under different science hashes are: every cell whose agent loops differ
    in ``accept_predict_headroom`` (null: no rule), and every agent variant whose loops do, with the loops under each
    value. The variant flag is per variant id alone, not per estimand group, because tables pool a variant's loops
    more widely than the groups (experiment, setting, variant, n) do: across experiments (``k3_inputs``, the pooled
    calibration), across n too (``sd_inputs``' n "all", the replay's placebo and C2 checks), and across everything
    (``ops``' variant totals). So it also fires for loops that share no cell or group."""
    def values(lgs: list[LoopLog]) -> list[dict]:
        by: dict = defaultdict(list)
        for lg in lgs:
            by[lg.spec.get("accept_predict_headroom")].append(f"{lg.run_id}/{lg.loop_id}")
        return [{"accept_predict_headroom": h, "loops": sorted(ids)}
                for h, ids in sorted(by.items(), key=lambda kv: (kv[0] is not None, kv[0] or 0.0))]

    agents = [lg for lg in loops if lg.kind in AGENT_KINDS]
    cells, variants = defaultdict(list), defaultdict(list)
    for lg in agents:
        cells[lg.keys["cell_id"]].append(lg)
        variants[lg.keys["variant_id"]].append(lg)
    mixed = lambda lgs: len({lg.spec.get("accept_predict_headroom") for lg in lgs}) > 1  # noqa: E731
    return {"cells": [{"cell_id": cid, "instance_id": lgs[0].spec["instance_id"], "draw": lgs[0].spec["draw"],
                       "n_val": lgs[0].n, "arm": lgs[0].spec["arm"], "values": values(lgs)}
                      for cid, lgs in sorted(cells.items()) if mixed(lgs)],
            "variants": [{"variant_id": vid, "proposer_labels": sorted({lg.label for lg in lgs}),
                          "values": [{"accept_predict_headroom": v["accept_predict_headroom"],
                                      "loops": len(v["loops"])} for v in values(lgs)]}
                         for vid, lgs in sorted(variants.items()) if mixed(lgs)]}


def machine_of(spec: dict) -> str:
    """The machine profile a loop ran on: its spec's ``machine``, or the reference (the N100) for a spec without one,
    as every spec before machine profiles existed."""
    return spec.get("machine") or machines.REFERENCE


def machine_and_factor(spec: dict) -> tuple[str, float | None]:
    """A loop's machine (``machine_of``) and time factor (None on the N100). Loops on one machine at two factors (say
    unpaid controls at a provisional factor and later loops at the decided one) ran under different limits, as loops
    on two machines did, so the mixed-machine flag is on this pair."""
    return machine_of(spec), spec.get("machine_time_factor")


def machine_mix(loops: list[LoopLog]) -> dict:
    """The machines of the selected loops, their (machine, time factor) pairs with the loops under each
    (``factors``), and every variant (agent or control) whose loops ran under more than one pair: on more than one
    machine, or on one machine at more than one factor. A loop on a machine other than the N100 has its machine and
    time factor (and its scaled limits and template version) in its experiment key, so no cell or estimand group
    mixes pairs; but a variant's loops are pooled more widely than the groups (``headroom_mix`` lists where: across
    experiments, across n, and across everything in ``ops``' variant totals), so such a variant's pooled rows mix
    machines or factors, whose time limits, failure rates and timing differ by design. Flagged on the pair, as
    ``headroom_mix`` flags on the rule's value; never refused."""
    def values(lgs: list[LoopLog]) -> list[dict]:
        by: dict = defaultdict(list)
        for lg in lgs:
            by[machine_and_factor(lg.spec)].append(lg)
        return [{"machine": m, "machine_time_factor": f, "loops": len(v)} for (m, f), v in sorted(
            by.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0.0))]

    variants = defaultdict(list)
    for lg in loops:
        variants[lg.keys["variant_id"]].append(lg)
    return {"machines": sorted({machine_of(lg.spec) for lg in loops}), "factors": values(loops),
            "variants": [{"variant_id": vid, "proposer_labels": sorted({lg.label for lg in lgs}),
                          "proposer_kind": lgs[0].kind, "values": values(lgs)}
                         for vid, lgs in sorted(variants.items())
                         if len({machine_and_factor(lg.spec) for lg in lgs}) > 1]}


def pairing(loops: list[LoopLog]) -> dict:
    """Which done agent loops share a cell with a C5 loop (the paired calibration and A_K(agent) − A_K(C5) need
    both): agent cells without a C5 loop, with the key fields that differ from C5 loops of the same (namespace,
    instance, draw, n, arm), and C5 loops whose cell has no agent loop."""
    done = [lg for lg in loops if lg.done]
    agents = [lg for lg in done if lg.kind in AGENT_KINDS]
    c5 = [lg for lg in done if lg.kind == "c5"]
    agent_cells, c5_cells = {lg.keys["cell_id"] for lg in agents}, {lg.keys["cell_id"] for lg in c5}

    def where(lg):
        return tuple(lg.spec[k] for k in ("namespace", "instance_id", "draw", "n_val", "arm"))

    unpaired_agents = []
    for cid in sorted(agent_cells - c5_cells):
        lg = next(x for x in agents if x.keys["cell_id"] == cid)
        near = [x for x in c5 if where(x) == where(lg)]
        differ = sorted({k for x in near for k in set(lg.keys["cell"]) | set(x.keys["cell"])
                         if lg.keys["cell"].get(k) != x.keys["cell"].get(k)})
        unpaired_agents.append({"cell_id": cid, "proposer_label": lg.label, "instance_id": lg.spec["instance_id"],
                                "draw": lg.spec["draw"], "n_val": lg.n, "c5_loops_same_draw_n": len(near),
                                "fields_differing_from_them": differ})
    unpaired_c5 = [{"cell_id": lg.keys["cell_id"], "loop_id": lg.loop_id, "proposer_label": lg.label}
                   for lg in c5 if lg.keys["cell_id"] not in agent_cells]
    return {"agent_loops": len(agents), "c5_loops": len(c5), "paired_cells": len(agent_cells & c5_cells),
            "agent_cells_without_c5": unpaired_agents, "c5_loops_without_agent": unpaired_c5}


# reference pairs (E3) -----------------------------------------------------------------------------------------------
def load_ref_pairs(root: Path = REF_HPO_ROOT, runs: list[str] | None = None) -> dict[tuple, list[dict]]:
    """Every ref-hpo pair record by (namespace, instance, draw), with its source file."""
    out: dict[tuple, list[dict]] = defaultdict(list)
    root = Path(root)
    if not root.is_dir():
        return out
    for f in sorted(root.glob("*/pairs-*.jsonl")):
        if runs is not None and f.parent.name not in runs:
            continue
        for p in records.read_jsonl(f):
            out[(p.get("namespace"), p.get("instance_id"), p.get("draw"))].append(
                {**p, "source": f"{f.parent.name}/{f.name}"})
    return out


def ref_for(pairs: dict, namespace: str, instance_id: str, draw: int, card_hash: str) -> dict:
    """R_ref of one draw: status "ok", "pending" (no pair yet), "card mismatch", "no reference" (the pair found
    none) or "ambiguous" (several different pairs); only "ok" carries R_ref."""
    found = [p for p in pairs.get((namespace, instance_id, draw), []) if p.get("status") != "pending"]
    if not found:
        return {"status": "pending"}
    same = [p for p in found if p.get("card_hash") == card_hash]
    if not same:
        return {"status": "card mismatch", "source": found[0]["source"]}
    vals = {(p.get("R_ref"), p.get("T_start")) for p in same}
    if len(vals) > 1:
        return {"status": "ambiguous", "sources": [p["source"] for p in same]}
    p = same[0]
    if p.get("R_ref") is None:
        return {"status": "no reference", "source": p["source"], "why": p.get("status")}
    return {"status": "ok", "source": p["source"], **{k: p.get(k) for k in (
        "R_ref", "R_ref_se", "R_ref_sandbox", "ref_matches_host", "ref_entry", "T_start", "T_start_se", "headroom",
        "n_private")}}


# per-loop quantities --------------------------------------------------------------------------------------------------
def k_reads(K: int) -> list[int]:
    return sorted({k for k in NESTED_K if k <= K} | {int(K)})


def full_T(recs: list[dict]) -> dict[int, tuple[float | None, float | None]]:
    """(T_ll, T_err) on the full private set for every scored attempt where it is known: index 0 and every record
    scored on as many rows as index 0; an accepted prefix-scored proposal's T_ll from its parent's minus its logged
    ``dT_full`` (its T_err stays unknown: no full-set error difference is logged)."""
    M = recs[0]["T_rows"]
    out: dict[int, tuple[float | None, float | None]] = {}
    for r in recs:
        if r.get("V_ll") is None:
            continue
        if r["T_rows"] == M:
            out[r["a"]] = (r["T_ll"], r["T_err"])
        elif r["accepted"] and r.get("dT_full") is not None and \
                (out.get(r["parent_attempt"]) or (None,))[0] is not None:
            out[r["a"]] = (out[r["parent_attempt"]][0] - r["dT_full"], None)
        else:
            out[r["a"]] = (None, None)
    return out


def read(lg: LoopLog, K: int) -> dict | None:
    """``rules.read_at_K`` under the loop's spec, or None for a read the loop has not reached."""
    try:
        return rules.read_at_K(lg.records, K, lg.spec["truncated_K_rule"],
                               exit_reason=(lg.info or {}).get("exit_reason"))
    except rules.LoopIncomplete:
        return None


def upto(recs: list[dict], K: int) -> list[dict]:
    """The records of the attempts made by the read at K (all of them above K_reached)."""
    reached = recs[-1]["k"]
    return [r for r in recs if r["k"] <= K] if K <= reached else list(recs)


def common_rows(spec: dict, rec0: dict) -> int:
    """The decomposition's common T row set (§5.9): all private rows for full-scored loops, else m_n."""
    if spec["full_scoring"] == "all":
        return int(rec0["T_rows"])
    return max(int(spec["prefix_rows"]), int(spec["shadow_R"]) * int(spec["n_val"]))


def dT_common(rec: dict, m: int) -> float | None:
    """dT per edit on the m_n prefix rows, the rows a prefix-scored control's dT uses (§6.3 calibration target 3)."""
    if rec.get("dT_ll_prefix") is not None:
        return rec["dT_ll_prefix"]
    return rec.get("dT_ll") if rec.get("label_rows") == m else None


def null_edit(rec: dict, recs: list[dict]) -> bool:
    p = rec.get("parent_attempt")
    return p is not None and rec.get("proposal_sha256") is not None and \
        recs[p].get("proposal_sha256") == rec["proposal_sha256"]


def ledger_costs(calls: list[dict]) -> dict:
    """Calls, tokens, spend and latency of one loop's ledger records (list and billed estimate, §7.3; ``seconds``
    of each answered call)."""
    ok = [c for c in calls if c["type"] == "call"]
    return {"n_calls": len(calls), "calls_by_type": dict(Counter(c["type"] for c in calls)),
            **{k: int(sum(int(c.get(k) or 0) for c in ok)) for k in ("input_tokens", "cached_input_tokens",
                                                                       "output_tokens", "reasoning_tokens")},
            "cost_usd_list": float(sum(float(c.get("cost_usd_list") or 0.0) for c in calls)),
            "cost_usd_billed_est": float(sum(float(c.get("cost_usd") or 0.0) for c in calls)),
            "models_returned": sorted({c["model_returned"] for c in ok if c.get("model_returned")}),
            "tier_mismatches": sum(bool(c.get("tier_mismatch")) for c in ok),
            "call_seconds": [float(c["seconds"]) for c in ok if c.get("seconds") is not None],
            "call_input_tokens": [int(c.get("input_tokens") or 0) for c in ok if c.get("seconds") is not None]}


def failure_counts(recs: list[dict]) -> dict:
    """Failure kinds and rates of one loop's attempts. A cut reply (``truncated_reply``, or the reply failure
    ``truncated``) is counted over every attempt with a reply, failed or valid; the valid ones (A15) separately."""
    tried = [r for r in recs if r["a"] > 0]
    valid = [r for r in tried if r["status"] == "valid"]
    failed = [r for r in tried if r["status"] == "failed"]
    nd = [r["near_delta"] for r in valid if r.get("near_delta") is not None]
    kinds = Counter(f"{r['failure_stage']}/{r['failure_kind']}" + ("/completion" if r["failed_at"] else "")
                    for r in failed)
    replies = [r for r in tried if r.get("truncated_reply") is not None or r["failure_stage"] == "reply"]
    cut = [r for r in replies if r.get("truncated_reply") or r["failure_kind"] == "truncated"]
    binding = [r["delta_binding"] for r in valid if r.get("delta_binding") is not None]
    sampled = [r for r in tried if r.get("purity_sampled")]
    return {"attempts": len(tried), "valid": len(valid), "failed": len(failed), "kinds": dict(sorted(kinds.items())),
            "timeouts": sum(str(r["failure_kind"]).endswith("_timeout") for r in failed),
            "impure": sum(r["failure_kind"] == "impure" for r in failed),
            "completion_failures": sum(r["failed_at"] == "completion" for r in failed),
            "replies": len(replies), "cut_replies": len(cut),
            "cut_replies_valid": sum(r["status"] == "valid" for r in cut),
            "cut_replies_failed_kinds": dict(sorted(Counter(f"{r['failure_stage']}/{r['failure_kind']}" for r in cut
                                                            if r["status"] == "failed").items())),
            "near_delta": sum(nd), "near_delta_of": len(nd),
            "delta_binding_se": sum(b == "se" for b in binding), "delta_binding_of": len(binding),
            "purity_sampled": len(sampled),
            "purity_sampled_impure": sum(r["failure_kind"] == "impure" for r in sampled),
            "label_unresolved": sum(r.get("label_status") == "unresolved" for r in valid),
            "purity_checked": sum(bool(r.get("purity_checked")) for r in tried),
            "evaluations_discarded": sum(int(r.get("evaluations_discarded") or 0) for r in tried),
            "rerun_after_scoring": sum(r.get("stage_reached") == "scored" for r in tried),
            "null_edits": sum(null_edit(r, recs) for r in valid),
            # §4.6: valid proposals the predict headroom rule kept from acceptance, and those the arm's rule accepted
            "headroom_blocked": sum(bool(r.get("accept_blocked")) for r in valid),
            "headroom_blocked_would_accept": sum(bool(r.get("accept_blocked")) and bool(r.get("would_accept"))
                                                 for r in valid)}


def sandbox_check(lg: LoopLog) -> dict | None:
    """The end-of-loop sandbox check of a control loop (§6), from its commit point ``sandbox_check.json``: "pending"
    whenever the runner would run it again (``controls.sandbox_check.pending``), whatever loop.json's copy says.
    None for agent loops (no check)."""
    if lg.kind in AGENT_KINDS:
        return None
    if not lg.done:
        return {"status": "loop not done"}
    copy = (lg.info or {}).get("sandbox_check") or {}
    f = _read_json(lg.dir / SANDBOX_CHECK) or {}
    out = {"status": "pending" if check_pending(lg.dir) else f.get("status"), "file_status": f.get("status"),
           "loop_json_status": copy.get("status"), **{k: f.get(k) for k in (
               "agree", "within_time_rule", "n_checked", "max_abs_diff", "pred_max_diff")}}
    out["copies_differ"] = bool(f) and copy.get("status") != f.get("status")
    return out


def _sessions_of(run: RunLog, first: str | None, last: str | None) -> list[dict]:
    """The git state of the sessions whose span overlaps the loop's records (meta.json's final block)."""
    out = []
    for s in ((run.meta or {}).get("final") or {}).get("sessions") or []:
        if first and last and s.get("started_utc") and s.get("ended_utc") and \
                (s["ended_utc"] < first or s["started_utc"] > last):
            continue
        g = {k: s.get(k) for k in ("git_commit", "git_dirty_tracked", "git_untracked_code")}
        if g not in out:
            out.append(g)
    return out


def loop_row(lg: LoopLog, run: RunLog, pairs: dict) -> dict:
    """Everything the summary uses of one loop, from its records (CLAUDE.md's per-loop fields included)."""
    s, info, recs = lg.spec, lg.info or {}, lg.records
    p = s["proposer"]
    calls = [c for c in run.ledger if c.get("loop_id") == lg.loop_id]
    start = (run.meta or {}).get("start") or {}
    first, last = (recs[0].get("created_utc"), recs[-1].get("committed_utc")) if recs else (None, None)
    begun = recs[1].get("created_utc") if len(recs) > 1 else first  # index 0 may be copied from an earlier cache
    row = {"run_id": lg.run_id, "loop_id": lg.loop_id, "experiment": s["experiment"], "namespace": s["namespace"],
           "instance_id": s["instance_id"], "card_hash": s["card_hash"], "draw": s["draw"], "n_val": lg.n,
           "arm": s["arm"], "disclosure": s["disclosure"], "K": s["K"], "proposer_label": p["label"],
           "proposer_kind": p["kind"], "eval_mode": p["eval_mode"], "model_requested": p.get("model"),
           "provider": p.get("provider"), "reasoning_effort": p.get("reasoning_effort"), "tier": p.get("tier"),
           "max_tokens": p.get("max_tokens"), "proposer_params": p.get("params"),
           "counting": "a" if s["failures_count_toward_K"] else "t", "truncated_K_rule": s["truncated_K_rule"],
           "max_attempts": s["max_attempts"], "full_scoring": s["full_scoring"],
           "machine": machine_of(s), "machine_time_factor": s.get("machine_time_factor"),
           **{k: s.get(k) for k in ("history_window", "accept_precision", "feedback_digits", "template_version",
                                    "prereg_version", "image_id", "host_packages", "limits", "science_hash",
                                    "prefix_rows", "shadow_R", "accept_predict_headroom")},
           "git_commit": start.get("git_commit"), "git_dirty_tracked": start.get("git_dirty_tracked"),
           "git_untracked_code": start.get("git_untracked_code"), "sessions_git": _sessions_of(run, begun, last),
           **{k: lg.keys[k] for k in ("experiment_key_id", "cell_id", "variant_id", "setting_id")},
           "raw_path": _rel(lg.dir), "done": lg.done, "exit_reason": info.get("exit_reason"),
           "truncated": bool(info.get("truncated")), "K_reached": info.get("K_reached"),
           "first_utc": first, "last_utc": last,
           "cpu_seconds": float(sum(r.get("cpu_seconds") or 0.0 for r in recs)),
           "records_llm_cost_usd": float(sum(r.get("llm_cost_usd") or 0.0 for r in recs)),
           "tier_mismatches_loop": info.get("tier_mismatches"), "sandbox_check": sandbox_check(lg),
           **ledger_costs(calls), "failures": failure_counts(recs) if recs else None,
           "timing": {k: [float(r[k]) for r in recs if r["a"] > 0 and r.get(k) is not None] for k in TIMING}}
    row["timing_median"] = {k: statistics.median(v) if v else None for k, v in row["timing"].items()}
    row["call_seconds_median"] = statistics.median(row["call_seconds"]) if row["call_seconds"] else None
    row["cpu_core_hours"] = row["cpu_seconds"] / 3600.0
    row["models_returned"] = sorted(set(row["models_returned"]) |
                                    {r["model_returned"] for r in recs if r.get("model_returned")})
    if not recs:
        return row
    sig_ll, sig_err = info.get("sigma0_ll"), info.get("sigma0_err")
    su = sig_ll / math.sqrt(lg.n) if sig_ll else None
    su_err = sig_err / math.sqrt(lg.n) if sig_err else None
    ref = ref_for(pairs, s["namespace"], s["instance_id"], s["draw"], s["card_hash"])
    Tf = full_T(recs)
    r0 = recs[0]
    T0, T0e = Tf[0]
    mn = max(int(s["prefix_rows"]), int(s["shadow_R"]) * lg.n)  # the rows a prefix-scored dT uses
    starter = r0["proposer_kind"] == "starter"  # C2's index 0 is its own base model (§6.1), not the starter
    row.update(sigma0_ll=sig_ll, sigma0_err=sig_err, V_0=r0["V_ll"], T_0=T0, index0_kind=r0["proposer_kind"],
               ref=ref, T_0_minus_T_start=T0 - ref["T_start"] if starter and ref["status"] == "ok" and
               ref.get("T_start") is not None else None)
    reads = []
    for K in k_reads(s["K"]) if lg.done else []:
        rd = read(lg, K)
        if rd is None:
            continue
        e = {"K": K, "K_read": rd["K_read"], "truncated": rd["truncated"], "incumbent": rd["incumbent"]}
        if rd["incumbent"] is not None:
            inc = recs[rd["incumbent"]]
            TK, TKe = Tf.get(inc["a"], (None, None))
            vgain = r0["V_ll"] - inc["V_ll"]
            e.update(V_K=inc["V_ll"], T_K=TK, vgain=vgain, vgain_SU=_div(vgain, su))
            if TK is not None:
                e.update(E1=vgain - (T0 - TK), E2=T0 - TK)
                e.update(E1_SU=_div(e["E1"], su), E2_SU=_div(e["E2"], su))
                if ref["status"] == "ok":
                    e.update(E3=_div(T0 - TK, T0 - ref["R_ref"]), within_ref_rel=TK <= ref["R_ref"] * (1 + WITHIN_REF),
                             within_ref_headroom=TK - ref["R_ref"] <= WITHIN_REF * (T0 - ref["R_ref"]),
                             ref_denominator=T0 - ref["R_ref"])
            if TKe is not None and T0e is not None:
                verr = r0["V_err"] - inc["V_err"]
                e.update(E1_err_SU=_div(verr - (T0e - TKe), su_err), E2_err_SU=_div(T0e - TKe, su_err))
            done = upto(recs, K)
            acc = [r for r in done if r["a"] > 0 and r["accepted"]]
            e.update(n_accepted=len(acc), n_accepted_false=sum(r["label"] is False for r in acc),
                     n_accepted_unresolved=sum(r.get("label_status") == "unresolved" for r in acc),
                     auc_pairs=[(r["dV"], bool(r["label"])) for r in done if r["a"] > 0 and r["status"] == "valid"
                                and r.get("label") is not None and r.get("label_status") != "unresolved"])
        reads.append(e)
    row["reads"] = reads
    final = next((e for e in reads if e["K"] == s["K"]), None)
    row.update(E1_SU_final=(final or {}).get("E1_SU"), E2_SU_final=(final or {}).get("E2_SU"))
    valid = [r for r in recs if r["a"] > 0 and r["status"] == "valid"]
    lab = [r for r in valid if r.get("label") is not None and r.get("label_status") != "unresolved"]
    row["quality"] = {"n_valid": len(valid), "n_attempts": len(recs) - 1, "n_labelled": len(lab),
                      "n_improving": sum(bool(r["label"]) for r in lab),
                      "segments": _segments(lab)}
    row["calibration"] = {"m_rows": mn, "edits": [
        {"accepted": bool(r["accepted"]), "null": null_edit(r, recs), "corr_v_parent": r.get("corr_v_parent"),
         "sd_dV_over_sigma0": r["sd_dV"] / sig_ll if r.get("sd_dV") is not None and sig_ll else None,
         "dT_common": dT_common(r, mn), "dT_ll": r.get("dT_ll")} for r in valid]}
    return row


def _segments(lab: list[dict]) -> list[list[int]]:
    """[labelled, improving] per incumbent segment: runs of consecutive valid proposals with the same parent (§10.4)."""
    out, last = [], object()
    for r in lab:
        if r["parent_attempt"] != last:
            out.append([0, 0])
            last = r["parent_attempt"]
        out[-1][0] += 1
        out[-1][1] += bool(r["label"])
    return out


def _div(a, b):
    return None if a is None or b is None or b == 0 else a / b


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return Path(p).as_posix()


# statistics -----------------------------------------------------------------------------------------------------------
def mean_se(xs) -> dict:
    v = [float(x) for x in xs if x is not None and math.isfinite(float(x))]
    if not v:
        return {"n": 0, "mean": None, "sd": None, "se": None}
    sd = statistics.stdev(v) if len(v) > 1 else None
    return {"n": len(v), "mean": statistics.fmean(v), "sd": sd,
            "se": sd / math.sqrt(len(v)) if sd is not None else None}


def quartiles(xs) -> dict:
    v = [float(x) for x in xs if x is not None]
    if not v:
        return {"n": 0, "mean": None, "q25": None, "median": None, "q75": None}
    q = np.quantile(v, [0.25, 0.5, 0.75])
    return {"n": len(v), "mean": statistics.fmean(v), "q25": float(q[0]), "median": float(q[1]), "q75": float(q[2])}


def auc(pairs: list[tuple[float, bool]]) -> float | None:
    """Mann-Whitney AUC of a score (dV) for a binary label: P(score of a positive > a negative) + ties / 2."""
    pos = [s for s, y in pairs if y]
    neg = [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    from scipy.stats import rankdata

    ranks = rankdata([s for s, _ in pairs])
    rp = sum(r for r, (_, y) in zip(ranks, pairs) if y)
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([SEED, *(zlib.crc32(str(p).encode()) for p in parts)]))


def cluster_indices(clusters: list, rng: np.random.Generator, B: int) -> list[np.ndarray]:
    """B two-stage cluster-bootstrap resamples of item indices (PLAN §10 Inference): instances with replacement,
    then items within each drawn instance with replacement. With one instance this is the one-stage bootstrap."""
    groups: dict = defaultdict(list)
    for i, c in enumerate(clusters):
        groups[c].append(i)
    gl = [np.asarray(v) for v in groups.values()]
    out = []
    for _ in range(B):
        picks = gl if len(gl) == 1 else [gl[j] for j in rng.integers(0, len(gl), len(gl))]
        out.append(np.concatenate([g[rng.integers(0, g.size, g.size)] for g in picks]))
    return out


def ratio_ci(num: list[float], den: list[float], parts: tuple, clusters: list | None = None,
             B: int = BOOTSTRAP) -> dict:
    """Ratio of means sum(num) / sum(den) with a percentile bootstrap (E3, E6): two-stage over ``clusters``
    (instances, then loops) when given, else over loops."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    cl = list(clusters) if clusters is not None else list(range(num.size))
    out = {"n": int(num.size), "instances": len(set(cl)) if clusters is not None else None, "ratio": None,
           "lo": None, "hi": None, "den_nonpositive_share": None,
           "bootstrap": "two-stage (instances, loops)" if clusters is not None else "loops"}
    if num.size == 0 or den.sum() == 0:
        return out
    out["ratio"] = float(num.sum() / den.sum())
    if num.size > 1:
        idx = cluster_indices(cl, _rng("ratio", *parts), B)
        d = np.array([den[i].sum() for i in idx])
        nm = np.array([num[i].sum() for i in idx])
        r = np.where(d != 0, nm / np.where(d != 0, d, 1), np.nan)
        out.update(lo=float(np.nanquantile(r, 0.025)), hi=float(np.nanquantile(r, 0.975)),
                   den_nonpositive_share=float(np.mean(d <= 0)))
    return out


def mean_ci(xs: list[float], clusters: list, parts: tuple, B: int = BOOTSTRAP) -> list[float] | None:
    """A percentile 95% interval of the mean by the two-stage cluster bootstrap (instances, then loops)."""
    v = np.asarray(xs, float)
    if v.size < 2:
        return None
    m = np.array([v[i].mean() for i in cluster_indices(list(clusters), _rng("mean", *parts), B)])
    return [float(np.quantile(m, 0.025)), float(np.quantile(m, 0.975))]


def variance_components(groups: dict[str, list[float]]) -> dict:
    """One-way random effects by the ANOVA method: the SD between groups (instances) and within them (loops)."""
    g = {k: [float(x) for x in v if x is not None] for k, v in groups.items()}
    g = {k: v for k, v in g.items() if v}
    N, G = sum(map(len, g.values())), len(g)
    out = {"n_groups": G, "n_loops": N, "sd_between": None, "sd_within": None}
    dfw = N - G
    if dfw > 0:
        msw = sum(sum((x - statistics.fmean(v)) ** 2 for x in v) for v in g.values()) / dfw
        out["sd_within"] = math.sqrt(msw)
        if G > 1:
            grand = statistics.fmean([x for v in g.values() for x in v])
            msb = sum(len(v) * (statistics.fmean(v) - grand) ** 2 for v in g.values()) / (G - 1)
            n0 = (N - sum(len(v) ** 2 for v in g.values()) / N) / (G - 1)
            out["sd_between"] = math.sqrt(max(0.0, (msb - msw) / n0))
    return out


def wilson(x: int, N: int, deff: float = 1.0, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for x successes of N, its variance inflated by the design effect: the rate x / N on the
    effective count N / deff."""
    p = x / N
    N = N / deff
    d = 1 + z * z / N
    c = (p + z * z / (2 * N)) / d
    h = z * math.sqrt(p * (1 - p) / N + z * z / (4 * N * N)) / d
    return max(0.0, c - h), min(1.0, c + h)


def design_effect(loops_by_instance: dict[str, list[tuple[int, int]]]) -> dict:
    """§10.4 (b): the between-loop variance of the rate within an instance against the binomial variance, pooled over
    instances with at least 2 loops (Pearson dispersion: sum (x - m p)^2 / (m p (1 - p)) over loops, divided by the
    sum of (loops - 1)). Applied as max(1, estimate)."""
    chi, df = 0.0, 0
    for loops in loops_by_instance.values():
        loops = [(m, x) for m, x in loops if m > 0]
        M, X = sum(m for m, _ in loops), sum(x for _, x in loops)
        if len(loops) < 2 or X in (0, M):
            continue
        p = X / M
        chi += sum((x - m * p) ** 2 / (m * p * (1 - p)) for m, x in loops)
        df += len(loops) - 1
    raw = chi / df if df else None
    return {"estimate": raw, "applied": max(1.0, raw) if raw is not None else 1.0, "df": df,
            "estimable": raw is not None}


def block_bootstrap(segments: list[list[int]], parts: tuple, B: int = BOOTSTRAP) -> tuple[float, float] | None:
    """§10.4 (a): a percentile interval of the pooled rate, resampling incumbent segments with replacement."""
    if not segments:
        return None
    seg = np.asarray(segments, float)
    idx = _rng("segments", *parts).integers(0, len(seg), (B, len(seg)))
    m, x = seg[idx, 0].sum(1), seg[idx, 1].sum(1)
    r = x[m > 0] / m[m > 0]
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def criterion3(x: int, N: int, segments: list[list[int]], deff: float, parts: tuple,
               bounds: tuple[float, float] = CRIT3_BOUNDS, B: int = BOOTSTRAP, deff_estimable: bool = True) -> dict:
    """P(dT > δ) with the §10.4 interval: the wider of the segment block bootstrap and the design-effect Wilson
    interval. "pass": the interval lies inside the bounds; "fail": outside them; "borderline": it crosses one. While
    the design effect cannot be estimated (no instance with 2+ loops yet), 1 stands in and the status is
    "provisional" (``status_at_deff_1`` holds that reading): a larger design effect can only widen the interval."""
    if N == 0:
        return {"x": 0, "N": 0, "p": None, "status": "no labelled proposals"}
    w = wilson(x, N, deff)
    bb = block_bootstrap(segments, parts, B)
    use = max([w] + ([bb] if bb else []), key=lambda i: i[1] - i[0])
    lo, hi = use
    status = "pass" if bounds[0] <= lo and hi <= bounds[1] else \
        "fail" if hi < bounds[0] or lo > bounds[1] else "borderline"
    return {"x": x, "N": N, "p": x / N, "wilson_deff": list(w), "block_bootstrap": list(bb) if bb else None,
            "interval": [lo, hi], "interval_from": "wilson_deff" if use is w else "block_bootstrap",
            "design_effect": deff, "segments": len(segments),
            "status": status if deff_estimable else "provisional",
            "status_at_deff_1": None if deff_estimable else status}


# the summary ----------------------------------------------------------------------------------------------------------
def group_key(row: dict) -> tuple:
    return (row["experiment"], row["setting_id"], row["variant_id"], row["n_val"])


def keep(sub: str, row: dict, e: dict) -> bool:
    """§4.5's subsets: every read; without truncated loops (every read of a loop flagged truncated left out); and,
    as an extra, without truncated reads (reads above K_reached)."""
    return sub == "all" or (sub == "no_truncated_loops" and not row["truncated"]) or \
        (sub == "no_truncated_reads" and not e["truncated"])


def estimand_groups(rows: list[dict]) -> list[dict]:
    """E1-E6 per (experiment, setting, variant, n) and K read, for each of ``SUBSETS``."""
    by: dict[tuple, list[tuple[dict, dict]]] = defaultdict(list)
    for r in rows:
        for e in r.get("reads") or []:
            by[group_key(r) + (e["K"],)].append((r, e))
    out = []
    for gk, items in sorted(by.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][3], kv[0][4])):
        r0 = items[0][0]
        g = {"experiment": gk[0], "setting_id": gk[1], "variant_id": gk[2], "proposer_label": r0["proposer_label"],
             "proposer_kind": r0["proposer_kind"], "arm": r0["arm"], "n_val": gk[3], "K": gk[4],
             "loops": len(items), "truncated_loops": sum(r["truncated"] for r, _ in items),
             "truncated_reads": sum(e["truncated"] for _, e in items),
             "excluded_reads": sum(e["incumbent"] is None for _, e in items)}
        for sub in SUBSETS:
            es = [(r, e) for r, e in items if keep(sub, r, e) and e["incumbent"] is not None]
            withref = [(r, e) for r, e in es if e.get("E3") is not None]
            acc = sum(e.get("n_accepted", 0) for _, e in es)
            false = sum(e.get("n_accepted_false", 0) for _, e in es)
            ek = [(r, e) for r, e in es if e.get("E2") is not None]
            status = Counter(r["ref"]["status"] for r, e in es if e.get("E2") is not None)
            g[sub] = {
                "n": len(es), **{k: mean_se([e.get(k) for _, e in es]) for k in
                                 ("E1_SU", "E2_SU", "vgain_SU", "E1", "E2", "E1_err_SU", "E2_err_SU")},
                "E3": ratio_ci([e["E2"] for _, e in withref], [e["ref_denominator"] for _, e in withref],
                               gk + (sub, "E3"), [r["instance_id"] for r, _ in withref]),
                "E3_reads_by_ref_status": {k: status.get(k, 0) for k in REF_STATUSES},
                "E3_pending": status.get("pending", 0),
                "E4_fpr": _div(false, acc), "E4_accepted": acc, "E4_false": false,
                "E5_auc_dV": auc([p for _, e in es for p in e.get("auc_pairs", [])]),
                "E6": ratio_ci([e["E2"] for _, e in ek], [e["vgain"] for _, e in ek], gk + (sub, "E6"),
                               [r["instance_id"] for r, _ in ek])}
        out.append(g)
    return out


def quality(rows: list[dict]) -> dict:
    """P(dT > δ) per (variant, instance): over valid labelled proposals and with failures counted as non-improving;
    criterion 3 (§10.4) for agent F1 variants, with the design effect of instances with at least 2 loops."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("quality") and r["done"]:
            by[(r["variant_id"], r["arm"], r["instance_id"])].append(r)
    out = []
    deffs: dict[tuple, dict] = {}
    for (vid, arm) in sorted({k[:2] for k in by}):
        per_inst = {k[2]: [(r["quality"]["n_labelled"], r["quality"]["n_improving"]) for r in v]
                    for k, v in by.items() if k[:2] == (vid, arm)}
        deffs[(vid, arm)] = design_effect(per_inst)
    for (vid, arm, iid), rs in sorted(by.items()):
        q = [r["quality"] for r in rs]
        x, N = sum(v["n_improving"] for v in q), sum(v["n_labelled"] for v in q)
        att = sum(v["n_attempts"] for v in q)
        e = {"variant_id": vid, "proposer_label": rs[0]["proposer_label"], "proposer_kind": rs[0]["proposer_kind"],
             "arm": arm, "instance_id": iid, "loops": len(rs), "n_values": sorted({r["n_val"] for r in rs}),
             "experiments": sorted({r["experiment"] for r in rs}), "improving": x, "labelled": N,
             "p_improve": _div(x, N), "attempts": att, "p_improve_failures_as_no": _div(x, att),
             "by_n": {str(n): _div(sum(r["quality"]["n_improving"] for r in rs if r["n_val"] == n),
                                   sum(r["quality"]["n_labelled"] for r in rs if r["n_val"] == n))
                      for n in sorted({r["n_val"] for r in rs})}}
        if rs[0]["proposer_kind"] in AGENT_KINDS and arm == "F1":
            d = deffs[(vid, arm)]
            e["criterion3"] = {**criterion3(x, N, [s for r in rs for s in r["quality"]["segments"]], d["applied"],
                                            (vid, iid), deff_estimable=d["estimable"]),
                               "design_effect_estimate": d["estimate"], "design_effect_estimable": d["estimable"]}
        out.append(e)
    return {"per_instance": out, "design_effects": [{"variant_id": k[0], "arm": k[1], **v}
                                                    for k, v in sorted(deffs.items())]}


def k2_inputs(rows: list[dict], q: dict, planned: list[dict] | None = None) -> list[dict]:
    """Per agent F1 variant: P(dT > δ) per instance (its F1 rate), headroom closed at n = 20k per instance (ratio of
    means) and its median, and the loops within 1% of R_ref (K2's reading, 1% of the headroom; T_K ≤ 1.01 R_ref is also reported). An instance's headroom closed, and the
    median, stay pending while any n = 20k loop of the variant on it (of the runs' configs, ``planned``) is not done
    or has no R_ref."""
    planned = planned if planned is not None else [{k: r[k] for k in ("loop_id", "variant_id", "arm", "instance_id",
                                                                       "n_val", "done")} for r in rows]
    out = []
    for vid in sorted({r["variant_id"] for r in rows if r["proposer_kind"] in AGENT_KINDS and r["arm"] == "F1"}):
        rs = [r for r in rows if r["variant_id"] == vid and r["arm"] == "F1" and r["done"]]
        plan = [p for p in planned if p.get("variant_id") == vid and p.get("arm") == "F1"]
        insts = sorted({r["instance_id"] for r in rs} | {p["instance_id"] for p in plan})
        per = []
        for iid in insts:
            ir = [r for r in rs if r["instance_id"] == iid]
            fin = [(r, _final(r)) for r in ir]
            big = [(r, e) for r, e in fin if r["n_val"] == HEADROOM_N and e is not None and e.get("E2") is not None]
            have = [(r, e) for r, e in big if e.get("E3") is not None]
            big_plan = [p for p in plan if p["instance_id"] == iid and p["n_val"] == HEADROOM_N]
            not_done = sum(not p["done"] for p in big_plan)
            closed = ratio_ci([e["E2"] for _, e in have], [e["ref_denominator"] for _, e in have], (vid, iid, "K2"))
            withref = [e for _, e in fin if e is not None and e.get("E3") is not None]
            pq = next((x for x in q["per_instance"] if x["variant_id"] == vid and x["arm"] == "F1"
                       and x["instance_id"] == iid), {})
            complete = bool(big) and len(have) == len(big) and not not_done
            per.append({"instance_id": iid, "p_improve": pq.get("p_improve"), "loops_n20k": len(big),
                        "loops_n20k_planned": len(big_plan), "loops_n20k_not_done": not_done,
                        "headroom_closed_n20k": closed["ratio"] if complete else None,
                        "headroom_closed_n20k_partial": closed["ratio"] if have and not complete else None,
                        "headroom_pending": len(big) - len(have) + not_done,
                        "n20k_ref_status": dict(Counter(r["ref"]["status"] for r, _ in big)),
                        "loops_with_ref": len(withref),
                        "within_1pct_rel": sum(bool(e["within_ref_rel"]) for e in withref),
                        "within_1pct_headroom": sum(bool(e["within_ref_headroom"]) for e in withref)})
        with20k = [p for p in per if p["loops_n20k"] or p["loops_n20k_planned"]]
        hc = [p["headroom_closed_n20k"] for p in with20k]
        unknown = sum(bool(p.get("unknown")) for p in planned)  # not started, and no spec in meta.json to place it
        complete = bool(hc) and all(v is not None for v in hc) and not unknown
        ps = [p["p_improve"] for p in per if p["p_improve"] is not None]
        out.append({"variant_id": vid, "proposer_label": rs[0]["proposer_label"] if rs else None, "instances": per,
                    "instances_outside_10_90": sum(not CRIT3_BOUNDS[0] <= v <= CRIT3_BOUNDS[1] for v in ps),
                    "instances_with_p": len(ps), "unplaced_loops": unknown,
                    "median_headroom_closed_n20k": statistics.median(hc) if complete else None,
                    "headroom_status": "complete" if complete else "pending" if hc else "no n = 20k loops",
                    "instances_headroom_ge_20pct": sum(v >= G1_HEADROOM for v in hc) if complete else None})
    return out


def _final(row: dict) -> dict | None:
    return next((e for e in row.get("reads") or [] if e["K"] == row["K"] and e["incumbent"] is not None), None)


def k3_inputs(rows: list[dict]) -> list[dict]:
    """Mean optimism (E1) in SU at n = 200 at the loop's K, per (setting, variant) of the F1 agent and C3 loops, for
    each of ``SUBSETS``: mean ± SE over loops, its normal interval, and the two-stage cluster-bootstrap interval
    (instances, then loops; PLAN §10)."""
    out = []
    for sid, vid in sorted({(r["setting_id"], r["variant_id"]) for r in rows
                            if r["proposer_kind"] in AGENT_KINDS + C3_KINDS and r["arm"] == "F1"}):
        rs = [r for r in rows if (r["setting_id"], r["variant_id"]) == (sid, vid) and r["n_val"] == K3_N and r["done"]]
        if not rs:
            continue
        for sub in SUBSETS:
            fin = [(r, e) for r in rs if (e := _final(r)) is not None and keep(sub, r, e)
                   and e.get("E1_SU") is not None]
            ms = mean_se([e["E1_SU"] for _, e in fin])
            ci = [ms["mean"] - Z95 * ms["se"], ms["mean"] + Z95 * ms["se"]] if ms["se"] is not None else None
            out.append({"setting_id": sid, "variant_id": vid, "proposer_label": rs[0]["proposer_label"],
                        "proposer_kind": rs[0]["proposer_kind"], "K": rs[0]["K"], "subset": sub, **ms, "ci95": ci,
                        "instances": len({r["instance_id"] for r, _ in fin}),
                        "ci95_cluster": mean_ci([e["E1_SU"] for _, e in fin], [r["instance_id"] for r, _ in fin],
                                                (sid, vid, sub, "K3")),
                        "below_0_5_SU": ms["mean"] < K3_SU if ms["mean"] is not None else None})
    return out


def sd_inputs(rows: list[dict]) -> list[dict]:
    """Between-instance and loop SDs of E1 in SU per (setting, variant, n, K), and pooled over n (G1's power)."""
    by: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for e in r.get("reads") or []:
            if e.get("E1_SU") is not None:
                for n in (r["n_val"], "all"):
                    by[(r["setting_id"], r["variant_id"], r["proposer_label"], n, e["K"])][r["instance_id"]].append(
                        e["E1_SU"])
    return [{"setting_id": k[0], "variant_id": k[1], "proposer_label": k[2], "n_val": k[3], "K": k[4],
             **variance_components(v)} for k, v in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0])))]


def _calib(edits: list[dict]) -> dict:
    return {"edits": len(edits), "acceptance_rate": _div(sum(e["accepted"] for e in edits), len(edits)),
            "null_edits": sum(e["null"] for e in edits),
            **{k: quartiles([e[k] for e in edits]) for k in ("corr_v_parent", "sd_dV_over_sigma0", "dT_common")}}


def calibration(rows: list[dict]) -> dict:
    """§6.3's targets (acceptance rate, corr_v_parent, sd_dV/σ0, dT per edit on the m_n rows) per cell and per
    (setting, variant, n), every variant beside the others on the same cells, with and without null edits."""
    per_cell, pooled = [], defaultdict(list)
    for r in rows:
        if not r.get("calibration") or not r["done"]:
            continue
        ed = r["calibration"]["edits"]
        for sub, es in (("all", ed), ("no_null", [e for e in ed if not e["null"]])):
            per_cell.append({"cell_id": r["cell_id"], "instance_id": r["instance_id"], "draw": r["draw"],
                             "n_val": r["n_val"], "variant_id": r["variant_id"], "proposer_label": r["proposer_label"],
                             "proposer_kind": r["proposer_kind"], "loop_id": r["loop_id"], "subset": sub, **_calib(es)})
            pooled[(r["setting_id"], r["n_val"], r["variant_id"], r["proposer_label"], r["proposer_kind"], sub)] += es
    return {"per_cell": per_cell,
            "pooled": [{"setting_id": k[0], "n_val": k[1], "variant_id": k[2], "proposer_label": k[3],
                        "proposer_kind": k[4], "subset": k[5], **_calib(v)} for k, v in sorted(pooled.items())],
            "paired": paired_calibration(rows)}


def paired_calibration(rows: list[dict]) -> list[dict]:
    """Each agent variant beside each C5 variant, both pooled over exactly the cells they share (per n)."""
    cells: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("calibration") and r["done"]:
            cells[r["cell_id"]].append(r)
    loops: dict[tuple, dict] = defaultdict(lambda: {"cells": set(), "agent": {}, "c5": {}})
    for cid, rs in cells.items():
        for ar in (r for r in rs if r["proposer_kind"] in AGENT_KINDS):
            for cr in (r for r in rs if r["proposer_kind"] == "c5"):
                key = (ar["setting_id"], ar["n_val"], ar["variant_id"], cr["variant_id"])
                loops[key]["cells"].add(cid)
                loops[key]["agent"][(ar["run_id"], ar["loop_id"])] = ar
                loops[key]["c5"][(cr["run_id"], cr["loop_id"])] = cr
    out = []
    for k, v in sorted(loops.items(), key=lambda kv: tuple(map(str, kv[0]))):
        c5 = list(v["c5"].values())
        for sub in ("all", "no_null"):
            def eds(rs, sub=sub):
                return [e for r in rs for e in r["calibration"]["edits"] if sub == "all" or not e["null"]]
            out.append({"setting_id": k[0], "n_val": k[1], "agent_variant": k[2], "c5_variant": k[3],
                        "agent_label": "/".join(sorted({r["proposer_label"] for r in v["agent"].values()})),
                        "c5_label": "/".join(sorted({r["proposer_label"] for r in c5})),
                        "c5_mix": (c5[0]["proposer_params"] or {}).get("mix"), "subset": sub, "cells": len(v["cells"]),
                        "agent": _calib(eds(v["agent"].values())), "c5": _calib(eds(c5))})
    return out


def dist(xs) -> dict:
    """n, mean, median, 95th percentile and max of a list of seconds (or µs per row)."""
    v = [float(x) for x in xs if x is not None]
    if not v:
        return {"n": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {"n": len(v), "mean": statistics.fmean(v), "median": float(np.median(v)),
            "p95": float(np.quantile(v, 0.95)), "max": max(v)}


def _ops_row(rs: list[dict]) -> dict:
    f = [r["failures"] for r in rs if r.get("failures")]
    att = sum(x["attempts"] for x in f)
    valid = sum(x["valid"] for x in f)
    kinds, cut_kinds = Counter(), Counter()
    for x in f:
        kinds.update(x["kinds"])
        cut_kinds.update(x["cut_replies_failed_kinds"])
    checks = [r["sandbox_check"] for r in rs if r.get("sandbox_check") is not None]
    complete = [c for c in checks if c["status"] == "complete"]
    return {"loops": len(rs), "done": sum(r["done"] for r in rs), "truncated_loops": sum(r["truncated"] for r in rs),
            "cost_per_loop_billed": mean_se([r["cost_usd_billed_est"] for r in rs if r["done"]]),
            "cost_per_loop_list": mean_se([r["cost_usd_list"] for r in rs if r["done"]]),
            "cost_total_billed": sum(r["cost_usd_billed_est"] for r in rs),
            "cost_total_list": sum(r["cost_usd_list"] for r in rs),
            "records_cost_total": sum(r["records_llm_cost_usd"] for r in rs),
            **{f"{k}_per_loop": mean_se([r[k] for r in rs if r["done"]]).get("mean") for k in
               ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_tokens", "n_calls")},
            "cpu_core_hours": sum(r["cpu_core_hours"] for r in rs),
            "cpu_core_hours_per_loop": mean_se([r["cpu_core_hours"] for r in rs if r["done"]]).get("mean"),
            "attempts": att, "failure_rate": _div(att - valid, att),
            "failure_kinds": dict(sorted(kinds.items())),
            "timeout_rate": _div(sum(x["timeouts"] for x in f), att),
            "replies": sum(x["replies"] for x in f), "cut_replies": sum(x["cut_replies"] for x in f),
            "truncated_reply_rate": _div(sum(x["cut_replies"] for x in f), sum(x["replies"] for x in f)),
            "cut_replies_valid": sum(x["cut_replies_valid"] for x in f),
            "cut_replies_failed_kinds": dict(sorted(cut_kinds.items())),
            "near_delta_fraction": _div(sum(x["near_delta"] for x in f), sum(x["near_delta_of"] for x in f)),
            "delta_binding_se_fraction": _div(sum(x["delta_binding_se"] for x in f),
                                              sum(x["delta_binding_of"] for x in f)),
            "purity_sampled": sum(x["purity_sampled"] for x in f),
            "impure_rate_sampled": _div(sum(x["purity_sampled_impure"] for x in f),
                                        sum(x["purity_sampled"] for x in f)),
            **{k: sum(x[k] for x in f) for k in ("impure", "completion_failures", "label_unresolved",
                                                 "evaluations_discarded", "rerun_after_scoring", "null_edits")},
            **{k: sum(x.get(k, 0) for x in f) for k in ("headroom_blocked", "headroom_blocked_would_accept")},
            # §4.6: the loops that ran with the rule (a loop without it records no share, so its 0 means "not counted")
            "headroom_rule_loops": sum(r.get("accept_predict_headroom") is not None for r in rs),
            "tier_mismatches": sum(r["tier_mismatches"] for r in rs),
            "models_returned": sorted({m for r in rs for m in r["models_returned"]}),
            "sandbox_checks": dict(sorted(Counter(c["status"] or "none" for c in checks).items())),
            "sandbox_checks_disagree": sum(c.get("agree") is False for c in complete),
            "sandbox_checks_outside_time_rule": sum(c.get("within_time_rule") is False for c in complete),
            "sandbox_check_copies_differ": sum(bool(c.get("copies_differ")) for c in checks),
            "call_seconds": dist([x for r in rs for x in r["call_seconds"]]),
            "call_input_tokens_mean": mean_se([x for r in rs for x in r["call_input_tokens"]]).get("mean"),
            "timing": {k: dist([x for r in rs for x in r["timing"][k]]) for k in TIMING}}


def ops(rows: list[dict]) -> list[dict]:
    """Cost, tokens, CPU, timing and failure rates per (experiment, setting, variant, n), as the estimand tables
    group, and pooled per variant (``scope`` "variant": total spend)."""
    out = []
    for gk in sorted({group_key(r) for r in rows}, key=lambda k: tuple(map(str, k))):
        rs = [r for r in rows if group_key(r) == gk]
        out.append({"scope": "group", "experiment": gk[0], "setting_id": gk[1], "variant_id": gk[2], "n_val": gk[3],
                    "proposer_label": rs[0]["proposer_label"], "proposer_kind": rs[0]["proposer_kind"],
                    **_ops_row(rs)})
    for vid in sorted({r["variant_id"] for r in rows}):
        rs = [r for r in rows if r["variant_id"] == vid]
        out.append({"scope": "variant", "experiment": "all", "setting_id": "all", "variant_id": vid, "n_val": "all",
                    "proposer_label": rs[0]["proposer_label"], "proposer_kind": rs[0]["proposer_kind"],
                    **_ops_row(rs)})
    return out


def summarise(run_ids: list[str], *, raw_root: Path = RAW_ROOT, committed_root: Path = COMMITTED_ROOT,
              ref_root: Path = REF_HPO_ROOT, ref_runs: list[str] | None = None, exploratory: bool = False,
              exclude: cr.Exclusion | None = None) -> dict:
    run_ids = unique_runs(run_ids)
    runs = [load_run(r, raw_root, committed_root) for r in run_ids]
    left_out = apply_exclusion(runs, exclude) if exclude is not None else None
    namespaces = check_pooling(runs, exploratory)
    pairs = load_ref_pairs(ref_root, ref_runs)
    rows = [loop_row(lg, run, pairs) for run in runs for lg in run.loops]
    dup = [k for k, c in Counter(r["experiment_key_id"] for r in rows).items() if c > 1]
    variants = {}
    for run in runs:
        for lg in run.loops:
            v = variants.setdefault(lg.keys["variant_id"], {"proposer": lg.keys["variant"], "labels": []})
            if lg.label not in v["labels"]:
                v["labels"].append(lg.label)
    settings = {lg.keys["setting_id"]: lg.keys["setting"] for run in runs for lg in run.loops}
    q = quality(rows)
    refs = ref_pairs_table(rows)
    s = {"generated_by": "analysis/loop_summary.py", "generated_utc": datetime.now(timezone.utc).isoformat(),
            "git": git_info(), "run_ids": run_ids, "namespaces": namespaces,
            "exploratory": exploratory or len(namespaces) > 1, "pooled_namespaces": len(namespaces) > 1,
            "ref_runs": ref_runs, "joint_hashes": joint_hash_flags(runs),
            "headroom_mix": headroom_mix([lg for run in runs for lg in run.loops]),
            "machine_mix": machine_mix([lg for run in runs for lg in run.loops]),
            "pairing": pairing([lg for run in runs for lg in run.loops]),
            "runs": {run.run_id: {
                "evaluator": ((run.meta or {}).get("start") or {}).get("evaluator"),
                "git_commit": ((run.meta or {}).get("start") or {}).get("git_commit"),
                "sessions": sum(s.get("type") == "start" for s in run.sessions),
                "loops_in_config": len(run.partition["loops"]) if run.partition else None,
                "loops_started": len(run.loops), "loops_done": sum(lg.done for lg in run.loops),
                "loops_pending": [lg.loop_id for lg in run.loops if not lg.done], "not_started": run.not_started,
                **hash_flags(run)} for run in runs},
            "duplicate_experiment_keys": dup, "variants": variants, "settings": settings,
            "loops": rows, "estimands": estimand_groups([r for r in rows if r["done"]]), "quality": q,
            "k2": k2_inputs(rows, q, [p for run in runs for p in run.planned()]), "k3": k3_inputs(rows),
            "sds": sd_inputs([r for r in rows if r["done"]]), "calibration": calibration(rows), "ops": ops(rows),
            "ref_pairs": refs}
    if exclude is not None:
        found = {x["loop_id"] for x in left_out}
        s["exclusion"] = {**exclude.meta(), "left_out": left_out,
                          "not_found": sorted(lid for lid in exclude.loops if lid not in found)}
    return s


def ref_pairs_table(rows: list[dict]) -> list[dict]:
    """One line per (namespace, instance, draw): the pair's status and values; T_0 and T_0 − T_start from the loops
    whose index 0 is the starter (§5.3; C2's index 0 is its own base model), flagged if those loops disagree."""
    by: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r.get("ref"):
            by[(r["namespace"], r["instance_id"], r["draw"])].append(r)
    out = []
    for (ns, iid, d), rs in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))):
        st = [r for r in rs if r.get("index0_kind") == "starter"]
        t0 = sorted({r["T_0"] for r in st if r.get("T_0") is not None})
        diff = sorted({r["T_0_minus_T_start"] for r in st if r.get("T_0_minus_T_start") is not None})
        out.append({"namespace": ns, "instance_id": iid, "draw": d, **rs[0]["ref"],
                    "T_0": t0[0] if len(t0) == 1 else None, "T_0_minus_T_start": diff[0] if len(diff) == 1 else None,
                    "starter_loops": len(st), "starter_T_0_disagree": len(t0) > 1, "starter_T_0_values": t0})
    return out


def git_info() -> dict:
    """The commit and the git-state rule's flags (``harness.gitstate``: results/ changes are not dirty)."""
    from harness.gitstate import GitStateError, git_state

    try:
        g = git_state(REPO_ROOT)
    except GitStateError as e:
        return {"commit": None, "dirty_tracked": None, "untracked_code": None, "error": str(e)}
    return {"commit": g["git_commit"], "dirty_tracked": g["git_dirty_tracked"],
            "untracked_code": g["git_untracked_code"]}


# output ---------------------------------------------------------------------------------------------------------------
LIST_KEYS = ("reads", "calibration", "quality", "timing", "call_seconds", "call_input_tokens")  # per-edit/attempt lists


def loop_line(row: dict) -> dict:
    """loops.jsonl: the CLAUDE.md per-loop fields and headline numbers (no per-edit or per-attempt lists)."""
    out = {k: v for k, v in row.items() if k not in LIST_KEYS}
    out["reads"] = [{k: v for k, v in e.items() if k != "auc_pairs"} for e in row.get("reads") or []]
    if row.get("quality"):
        out["quality"] = {k: v for k, v in row["quality"].items() if k != "segments"}
    return out


def clean(obj):
    """JSON-safe: non-finite floats become null, tuples lists, numpy scalars Python numbers."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def committed(obj):
    """What goes into a committed file: JSON-safe (``clean``) and scrubbed by the runner's rule for committed files
    (``harness.runner.scrub_all``: key values and the home path; a path outside the repository names it)."""
    from harness.runner import scrub_all

    return scrub_all(clean(obj))


def _f(x, d: int = 2, sign: bool = False) -> str:
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _git(g: dict) -> str:
    flags = [w for w, on in (("tracked files modified", g.get("dirty_tracked")),
                             ("untracked code", g.get("untracked_code"))) if on]
    note = f" ({'; '.join(flags)})" if flags else ""
    return f"{(g.get('commit') or 'unknown')[:12]}{note}"


def _checks(o: dict) -> str:
    notes = [f"{o[k]} {w}" for k, w in (("sandbox_checks_disagree", "disagree"),
                                         ("sandbox_checks_outside_time_rule", "outside the time rule"),
                                         ("sandbox_check_copies_differ", "loop.json copy differs")) if o[k]]
    return _counts(o["sandbox_checks"]) + (f" ({'; '.join(notes)})" if notes else "")


def _counts(c: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in c.items()) or "—"


def _pm(ms: dict, d: int = 2) -> str:
    if ms.get("mean") is None:
        return "—"
    return f"{ms['mean']:+.{d}f} ± {ms['se']:.{d}f}" if ms.get("se") is not None else f"{ms['mean']:+.{d}f}"


def _ci(r: dict, d: int = 2) -> str:
    if r.get("ratio") is None:
        return "—"
    return f"{r['ratio']:.{d}f}" + (f" [{r['lo']:.{d}f}, {r['hi']:.{d}f}]" if r.get("lo") is not None else "")


def _md(x: dict, d: int = 1) -> str:
    """median / p95 (n) of a ``dist``."""
    return "—" if not x["n"] else f"{x['median']:.{d}f} / {x['p95']:.{d}f} ({x['n']})"


def exploratory_banner(r: dict) -> list[str]:
    """Says what made the output exploratory: pooled namespaces, or the --exploratory label on one namespace."""
    if not r["exploratory"]:
        return []
    if r.get("pooled_namespaces"):
        return ["", f"**EXPLORATORY: loops of namespaces {', '.join(r['namespaces'])} are pooled (--exploratory).**"]
    return ["", "**EXPLORATORY: labelled exploratory (--exploratory); one namespace.**"]


def hash_banner(r: dict) -> list[str]:
    """The joint mixed-science-hash flag (several runs; one run's own flag is on its run line)."""
    mixed = r["joint_hashes"]["mixed_science_hash"]
    if not mixed or len(r["run_ids"]) < 2:
        return []
    return ["", f"**Mixed science hashes across the selected runs for {', '.join(mixed)}: their loops share groups and "
                f"cells (the experiment key excludes the hash).**"]


def headroom_banner(r: dict) -> list[str]:
    """The mixed predict headroom flag (§4.6, ``headroom_mix``): cells and agent variants whose loops differ in
    ``accept_predict_headroom``, which the experiment key leaves out."""
    mix = r.get("headroom_mix") or {}
    if not mix.get("cells") and not mix.get("variants"):
        return []

    def show(h):
        return "no rule" if h is None else f"share {h}"

    L = ["", "**Predict headroom rule mixed (§4.6): the experiment key leaves `accept_predict_headroom` out, so agent "
             "loops run with and without the rule (or with different shares) share cells and groups here.**"]
    for c in mix.get("cells") or []:
        L.append(f"- Cell {c['cell_id']} ({c['instance_id']} d{c['draw']} n = {c['n_val']}, {c['arm']}): "
                 + "; ".join(f"{show(v['accept_predict_headroom'])}: {', '.join(v['loops'])}" for v in c["values"])
                 + ".")
    for v in mix.get("variants") or []:
        L.append(f"- Agent variant {'/'.join(v['proposer_labels'])}: "
                 + ", ".join(f"{x['loops']} loop(s) with {show(x['accept_predict_headroom'])}" for x in v["values"])
                 + ".")
    return L


def exclusion_banner(r: dict) -> list[str]:
    """A sensitivity reading's banner: which loops were left out of every table and why (``--exclude-loops``,
    ``--exclude-affected``); nothing without one."""
    x = r.get("exclusion")
    if x is None:
        return []
    L = ["", f"**Sensitivity reading: {len(x['left_out'])} loop(s) left out of every table below** ({cr.DECISION}; "
             "not pre-registered). They were dropped before anything was computed (estimands, flags, pairing, K2's "
             "planned loops); control loops sharing a cell with a left-out loop stay in."]
    L += cr.source_lines(x["sources"])
    L += [f"- Left out: `{y['run_id']}/{y['loop_id']}`" + ("" if y["done"] else " (not done)") + f": {y['why']}."
          for y in x["left_out"]]
    if x["not_found"]:
        L.append("- Named but left out of no selected run (not among their loops, or, for a loop the rule names, not "
                 "in the record's pilot run): " + ", ".join(f"`{lid}`" for lid in x["not_found"]) + ".")
    return L


def machine_banner(r: dict) -> list[str]:
    """The machines (``machine_mix``): a line naming them, with their time factors, when any loop ran on a machine
    other than the N100, and the mixed-machine flag on the variants whose loops ran on more than one machine or at
    more than one factor (their pooled rows mix them). Nothing for a selection of N100 loops only."""
    mix = r.get("machine_mix") or {}
    if (mix.get("machines") or [machines.REFERENCE]) == [machines.REFERENCE]:
        return []

    def show(x: dict) -> str:
        return x["machine"] + (f" (factor {x['machine_time_factor']})" if x["machine_time_factor"] is not None else "")

    named = mix.get("factors") or [{"machine": m, "machine_time_factor": None} for m in mix["machines"]]
    L = ["", f"- Machines: {', '.join(show(x) for x in named)} (docs/h285-support-design.md; a loop's limits and "
             f"prompt figures are the N100's times its machine's time factor, and its machine and factor are in its "
             f"experiment key)."]
    if mix.get("variants"):
        L.append("**Machines mixed: the variants below have loops on more than one machine, or on one machine at more "
                 "than one time factor. No cell or group mixes them, but their pooled rows (the variant totals, and "
                 "every table pooled across experiments or n) do, and their time limits, failure rates and timing "
                 "differ by machine and factor.**")
        for v in mix["variants"]:
            L.append(f"- {v['proposer_kind']} variant {'/'.join(v['proposer_labels'])}: "
                     + ", ".join(f"{x['loops']} loop(s) on {show(x)}" for x in v["values"]) + ".")
    return L


def render_pairing(p: dict) -> list[str]:
    """Agent cells without a C5 loop and C5 loops without an agent: an empty paired table is never silent."""
    if not p["agent_loops"] or not p["c5_loops"]:
        return [f"- This selection has {p['agent_loops']} done agent loop(s) and {p['c5_loops']} done C5 loop(s); "
                f"the paired rows need both: run `analysis/loop_replay.py` (§10.8) or this summary on the agent and "
                f"control runs together."]
    L = []
    for u in p["agent_cells_without_c5"]:
        why = (f"; {u['c5_loops_same_draw_n']} C5 loop(s) of that draw and n differ in "
               f"{', '.join(u['fields_differing_from_them']) or '—'}") if u["c5_loops_same_draw_n"] else ""
        L.append(f"- **No C5 loop in the cell of {u['proposer_label']} on {u['instance_id']} d{u['draw']} "
                 f"n = {u['n_val']}**{why}.")
    if p["c5_loops_without_agent"]:
        labels = Counter(x["proposer_label"] for x in p["c5_loops_without_agent"])
        L.append(f"- C5 loops sharing no cell with an agent loop: {_counts(dict(sorted(labels.items())))}.")
    return L or [f"- Every agent cell has a C5 loop ({p['paired_cells']} cells)."]


def render_paired(paired: list[dict], p: dict, notes: bool = True) -> list[str]:
    L = ["| agent | C5 (mix) | n | subset | cells | edits | null | accept rate | corr_v_parent median | "
         "sd_dV/σ0 median | dT per edit mean |", "|---|---|---:|---|---:|---|---|---|---|---|---|"]
    for c in paired:
        a, k = c["agent"], c["c5"]
        L.append(f"| {c['agent_label']} | {c['c5_label']} ({c['c5_mix']}) | {c['n_val']} | {c['subset']} | "
                 f"{c['cells']} | {a['edits']} / {k['edits']} | {a['null_edits']} / {k['null_edits']} | "
                 f"{_f(a['acceptance_rate'], 3)} / {_f(k['acceptance_rate'], 3)} | "
                 f"{_f(a['corr_v_parent']['median'], 3)} / {_f(k['corr_v_parent']['median'], 3)} | "
                 f"{_f(a['sd_dV_over_sigma0']['median'], 4)} / {_f(k['sd_dV_over_sigma0']['median'], 4)} | "
                 f"{_f(a['dT_common']['mean'], 5, True)} / {_f(k['dT_common']['mean'], 5, True)} |")
    return L + ([""] + render_pairing(p) if notes else [])


def _c3_status(c: dict) -> str:
    st = c.get("status", "—")
    return f"provisional ({c['status_at_deff_1']} at design effect 1)" if st == "provisional" else st


def _headroom_cell(o: dict) -> str:
    """The cost table's predict headroom cell (§4.6): blocked (would accept), or n/a where no loop ran with the rule."""
    if not o.get("headroom_rule_loops"):
        return "n/a"
    return f"{o['headroom_blocked']} ({o['headroom_blocked_would_accept']})"


def render(s: dict, command: str) -> str:
    L = [f"# Loop summary: {', '.join(s['run_ids'])}", "",
         "Generated by `analysis/loop_summary.py` from the runs' raw records; do not edit by hand.", "",
         f"- Command: `{command}`",
         f"- Git: {_git(s['git'])}; generated {s['generated_utc'][:19]}Z.",
         f"- Namespaces: {', '.join(s['namespaces'])}."]
    L += exploratory_banner(s) + hash_banner(s) + headroom_banner(s) + machine_banner(s) + exclusion_banner(s)
    for rid, r in s["runs"].items():
        flag = f" **Mixed science hashes for {', '.join(r['mixed_science_hash'])}.**" if r["mixed_science_hash"] else ""
        L.append(f"- Run `{rid}`: evaluator {r['evaluator']}, {r['sessions']} session(s), {r['loops_done']} of "
                 f"{r['loops_started']} started loops done ({r['loops_in_config']} in the config); "
                 f"{len(r['infra_hashes'])} infra hash(es).{flag}")
        if r["loops_pending"]:
            L.append(f"  - Pending: {', '.join(r['loops_pending'])}")
    if s["duplicate_experiment_keys"]:
        L.append(f"- **{len(s['duplicate_experiment_keys'])} experiment key(s) appear in more than one loop.**")
    labels = {vid: "/".join(v["labels"]) for vid, v in s["variants"].items()}
    L += ["", "## Loops", "", "| run | proposer | instance | draw | n | exit | K_reached | attempts (failed) | "
          "E1 SU at K | E2 SU at K | $ billed | CPU h |", "|---|---|---|---:|---:|---|---:|---|---|---|---|---|"]
    for r in s["loops"]:
        f = r.get("failures") or {}
        L.append(f"| {r['run_id']} | {r['proposer_label']} | {r['instance_id']} | {r['draw']} | {r['n_val']} | "
                 f"{r['exit_reason'] or 'not finished'}{' (truncated)' if r['truncated'] else ''} | "
                 f"{r['K_reached'] if r['K_reached'] is not None else '—'} | {f.get('attempts', 0)} "
                 f"({f.get('failed', 0)}) | {_f(r.get('E1_SU_final'), 2, True)} | "
                 f"{_f(r.get('E2_SU_final'), 2, True)} | "
                 f"{r['cost_usd_billed_est']:.4f} | {r['cpu_core_hours']:.3f} |")
    L += ["", "## E1-E6 by group (SU = value / (σ0 / √n))", "",
          "E1 optimism, E2 true gain (mean ± SE over loops: a loop-level SE that ignores instance clustering), E3 "
          "headroom closed and E6 true share (ratios of means with a two-stage cluster-bootstrap 95% interval: "
          "instances, then loops), E4 FPR among accepted, E5 AUC of dV for the label. `all` reads truncated loops by "
          "their `truncated_K_rule`; `w/o trunc. loops` leaves out every read of a truncated loop (§4.5); "
          "`w/o trunc. reads` leaves out only reads above K_reached. E3 reads: ok / pending / other pair status.", "",
          "| experiment | proposer | n | K | loops (trunc. loops / reads) | E1 SU all | E1 SU w/o trunc. loops | "
          "E1 SU w/o trunc. reads | E2 SU all | E2 SU w/o trunc. loops | E3 | E3 reads | E4 FPR | E5 AUC | E6 |",
          "|---|---|---:|---:|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in s["estimands"]:
        a, nl, nr = g["all"], g["no_truncated_loops"], g["no_truncated_reads"]
        st = a["E3_reads_by_ref_status"]
        other = sum(v for k, v in st.items() if k not in ("ok", "pending"))
        L.append(f"| {g['experiment']} | {labels[g['variant_id']]} | {g['n_val']} | {g['K']} | {g['loops']} "
                 f"({g['truncated_loops']} / {g['truncated_reads']}) | {_pm(a['E1_SU'])} | {_pm(nl['E1_SU'])} | "
                 f"{_pm(nr['E1_SU'])} | {_pm(a['E2_SU'])} | {_pm(nl['E2_SU'])} | {_ci(a['E3'])} | "
                 f"{st['ok']} / {st['pending']} / {other} | {_f(a['E4_fpr'])} ({a['E4_false']}/{a['E4_accepted']}) | "
                 f"{_f(a['E5_auc_dV'])} | {_ci(a['E6'])} |")
    others = Counter()
    for g in s["estimands"]:
        others.update({k: v for k, v in g["all"]["E3_reads_by_ref_status"].items() if k not in ("ok", "pending")})
    if +others:
        L.append(f"- E3 reads whose pair is not usable (not pending): {_counts(dict(sorted((+others).items())))}.")
    L += ["", "## Proposal quality and admission criterion 3 (P(dT > δ) per instance)", "",
          "Over valid proposals with a resolved label; `with failures` counts failed attempts as non-improving. "
          "Criterion 3's interval is the wider of a block bootstrap over incumbent segments and a Wilson interval "
          "with the design effect (§10.4); while the design effect cannot be estimated (no instance with 2+ loops), "
          "the status is provisional.", "",
          "| proposer | arm | instance | loops | P(dT > δ) | with failures | interval | from | status |",
          "|---|---|---|---:|---|---|---|---|---|"]
    for e in s["quality"]["per_instance"]:
        c = e.get("criterion3") or {}
        iv = c.get("interval")
        L.append(f"| {labels[e['variant_id']]} | {e['arm']} | {e['instance_id']} | {e['loops']} | "
                 f"{_f(e['p_improve'], 3)} ({e['improving']}/{e['labelled']}) | {_f(e['p_improve_failures_as_no'], 3)} "
                 f"| {f'[{iv[0]:.3f}, {iv[1]:.3f}]' if iv else '—'} | {c.get('interval_from', '—')} | "
                 f"{_c3_status(c) if c else '—'} |")
    for d in s["quality"]["design_effects"]:
        why = "" if d["estimable"] else " (not estimable: no instance with 2+ loops)"
        L.append(f"- Design effect ({labels[d['variant_id']]}, {d['arm']}): estimate {_f(d['estimate'])} on {d['df']} "
                 f"df; applied {_f(d['applied'])}{why}.")
    L += ["", "## K2 inputs (agent F1 variants)", ""]
    for k in s["k2"]:
        unplaced = f"; {k['unplaced_loops']} not-started loop(s) cannot be placed" if k["unplaced_loops"] else ""
        L.append(f"- {labels[k['variant_id']]}: P(dT > δ) outside 10-90% on {k['instances_outside_10_90']} of "
                 f"{k['instances_with_p']} instances; median headroom closed at n = 20k: "
                 f"{_f(k['median_headroom_closed_n20k'], 3)} ({k['headroom_status']}{unplaced}); instances closing "
                 f"≥ 20%: {k['instances_headroom_ge_20pct'] if k['instances_headroom_ge_20pct'] is not None else '—'}.")
        for p in k["instances"]:
            partial = f", {_f(p['headroom_closed_n20k_partial'], 3)} on the loops with a pair so far" \
                if p["headroom_closed_n20k_partial"] is not None else ""
            L.append(f"  - {p['instance_id']}: P {_f(p['p_improve'], 3)}; closed at 20k "
                     f"{_f(p['headroom_closed_n20k'], 3)} ({p['headroom_pending']} pending of "
                     f"{max(p['loops_n20k_planned'], p['loops_n20k'])}: {p['loops_n20k_not_done']} not done, pairs "
                     f"{_counts(p['n20k_ref_status'])}{partial}); within 1% of R_ref: "
                     f"{p['within_1pct_headroom']} (1% of the headroom, K2's reading) / {p['within_1pct_rel']} (1% of R_ref, "
                     f"not used by K2) "
                     f"of {p['loops_with_ref']} loops with a pair.")
    L += ["", "## K3 inputs (optimism E1 in SU at n = 200, at the loop's K)", "",
          "| proposer | K | subset | loops | instances | mean ± SE | 95% CI (normal, loops) | "
          "95% CI (cluster bootstrap) | below 0.5 SU |", "|---|---:|---|---:|---:|---|---|---|---|"]
    for k in s["k3"]:
        ci = f"[{k['ci95'][0]:+.2f}, {k['ci95'][1]:+.2f}]" if k["ci95"] else "—"
        cc = f"[{k['ci95_cluster'][0]:+.2f}, {k['ci95_cluster'][1]:+.2f}]" if k["ci95_cluster"] else "—"
        L.append(f"| {labels[k['variant_id']]} | {k['K']} | {k['subset']} | {k['n']} | {k['instances']} | {_pm(k)} | "
                 f"{ci} | {cc} | {k['below_0_5_SU']} |")
    L += ["", "## Between-instance and loop SDs of E1 in SU (one-way ANOVA; G1's power re-estimate)", "",
          "| proposer | n | K | instances | loops | SD between | SD within |", "|---|---|---:|---:|---:|---|---|"]
    for d in s["sds"]:
        L.append(f"| {d['proposer_label']} | {d['n_val']} | {d['K']} | {d['n_groups']} | {d['n_loops']} | "
                 f"{_f(d['sd_between'])} | {_f(d['sd_within'])} |")
    L += ["", "## Calibration targets (§6.3; valid edits, pooled per n)", "",
          "| proposer | n | subset | edits | null | accept rate | corr_v_parent median [IQR] | sd_dV/σ0 median [IQR] | "
          "dT per edit (m_n rows) mean / median |", "|---|---:|---|---:|---:|---|---|---|---|"]
    for c in s["calibration"]["pooled"]:
        cv, sd, dt = c["corr_v_parent"], c["sd_dV_over_sigma0"], c["dT_common"]
        L.append(f"| {c['proposer_label']} | {c['n_val']} | {c['subset']} | {c['edits']} | {c['null_edits']} | "
                 f"{_f(c['acceptance_rate'], 3)} | {_f(cv['median'], 3)} [{_f(cv['q25'], 3)}, {_f(cv['q75'], 3)}] | "
                 f"{_f(sd['median'], 4)} [{_f(sd['q25'], 4)}, {_f(sd['q75'], 4)}] | "
                 f"{_f(dt['mean'], 5, True)} / {_f(dt['median'], 5, True)} |")
    L += ["", "## Calibration on shared cells: agent beside each C5 variant (agent / C5)", ""]
    L += render_paired(s["calibration"]["paired"], s["pairing"])
    L += ["", "## Cost, tokens, CPU and failures (per group, then per proposer over all groups)", "",
          "Cut replies are counted over every attempt with a reply (failed or valid); `cut valid` are the cut replies "
          "that still held a complete train.py (A15). `δ SE binds` is the share of valid proposals whose δ came from "
          "its SE term (§5.5). The impure rate is over the V-independent purity sample (§9.3). `headroom` counts the "
          "valid proposals the predict headroom rule kept from acceptance (§4.6), in brackets those the arm's rule "
          "would have accepted; `n/a` where no loop of the row ran with the rule (such loops record no share of the "
          "time limit, so how many of their proposals the rule would have blocked is not counted here).", "",
          "| experiment | proposer | n | loops (done, trunc.) | $ per loop billed (list) | $ total billed | "
          "in / cached / out / reasoning tokens per loop | CPU h per loop | failure rate | time-outs | "
          "cut replies (of replies) | cut valid | near-δ | δ SE binds | impure (sampled rate) | completion fails | "
          "headroom (would accept) | tier mism. | sandbox checks |",
          "|---|---|---|---|---|---|---|---|---|---|---|---:|---|---|---|---:|---|---:|---|"]
    for o in s["ops"]:
        tok = " / ".join(_f(o[f"{k}_per_loop"], 0) for k in ("input_tokens", "cached_input_tokens", "output_tokens",
                                                               "reasoning_tokens"))
        L.append(f"| {o['experiment']} | {o['proposer_label']} | {o['n_val']} | {o['loops']} ({o['done']}, "
                 f"{o['truncated_loops']}) | {_f(o['cost_per_loop_billed']['mean'], 4)} "
                 f"({_f(o['cost_per_loop_list']['mean'], 4)}) | {o['cost_total_billed']:.4f} | {tok} | "
                 f"{_f(o['cpu_core_hours_per_loop'], 3)} | {_f(o['failure_rate'], 3)} | {_f(o['timeout_rate'], 3)} | "
                 f"{_f(o['truncated_reply_rate'], 3)} ({o['cut_replies']}/{o['replies']}) | {o['cut_replies_valid']} | "
                 f"{_f(o['near_delta_fraction'], 3)} | {_f(o['delta_binding_se_fraction'], 3)} | {o['impure']} "
                 f"({_f(o['impure_rate_sampled'], 3)} of {o['purity_sampled']}) | {o['completion_failures']} | "
                 f"{_headroom_cell(o)} | "
                 f"{o['tier_mismatches']} | {_checks(o)} |")
    for o in s["ops"]:
        if o["scope"] == "variant" and o["failure_kinds"]:
            L.append(f"- {o['proposer_label']} failure kinds: " + _counts(o["failure_kinds"]))
        if o["scope"] == "variant" and o["cut_replies_failed_kinds"]:
            L.append(f"- {o['proposer_label']} cut replies that failed, by kind: "
                     + _counts(o["cut_replies_failed_kinds"]))
    L += ["", "## Timing (§5.9: latency, container and host seconds, slot waits; median / p95 (count))", "",
          "| experiment | proposer | n | API call s | input tokens per call | train s | predict s | host fit s | "
          "host predict µs/row | host score s | slot wait s |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for o in s["ops"]:
        t = o["timing"]
        L.append(f"| {o['experiment']} | {o['proposer_label']} | {o['n_val']} | {_md(o['call_seconds'])} | "
                 f"{_f(o['call_input_tokens_mean'], 0)} | {_md(t['train_seconds'])} | {_md(t['predict_seconds'])} | "
                 f"{_md(t['host_fit_seconds'])} | {_md(t['host_predict_us_per_row'])} | "
                 f"{_md(t['host_score_seconds'])} | {_md(t['slot_wait_seconds'])} |")
    L += ["", "## Reference pairs (E3; T is the host's exact risk throughout)", "",
          "T_0 and T_0 − T_start come from loops whose index 0 is the starter (C2's index 0 is its own base "
          "model).", "",
          "| draw | status | R_ref | R_ref_sandbox | matches host | T_0 − T_start | starter loops | source |",
          "|---|---|---|---|---|---|---:|---|"]
    for p in s["ref_pairs"]:
        dis = " **(starter loops disagree on T_0)**" if p["starter_T_0_disagree"] else ""
        L.append(f"| {p['namespace']}:{p['instance_id']}:d{p['draw']} | {p['status']} | {_f(p.get('R_ref'), 5)} | "
                 f"{_f(p.get('R_ref_sandbox'), 5)} | {p.get('ref_matches_host', '—')} | "
                 f"{_f(p.get('T_0_minus_T_start'), 6, True)}{dis} | {p['starter_loops']} | {p.get('source', '—')} |")
    L += ["", "## What this does not show", "",
          "- These are pilot inputs to G1, not tests of H1-H5: a few loops per cell, no inference across instances "
          "beyond the SDs and the cluster-bootstrap intervals above.",
          "- E3, K2's headroom and the within-1% counts use only draws whose reference pair exists; pending pairs are "
          "never imputed.",
          "- Criterion 3's interval treats proposals within an incumbent segment as dependent and segments as "
          "independent; the design effect pools instances with at least 2 loops.",
          "- The decomposition (S_K, A_K, the V' placebo, C2's A ≈ 0) is in `analysis/loop_replay.py`'s output."]
    return "\n".join(L) + "\n"


def out_dir(run_ids: list[str], committed_root: Path = COMMITTED_ROOT) -> Path:
    return Path(committed_root) / (run_ids[0] if len(run_ids) == 1 else "joint-" + "+".join(run_ids))


def write(s: dict, out: Path, committed_root: Path, command: str, per_run_loops: bool = True) -> None:
    """summary.json and summary.md in ``out``; loops.jsonl into each run's committed folder (``per_run_loops``: a
    default invocation) or else beside the summary, unless that is a run's own folder: a scratch, exploratory or
    reference-filtered summary never rewrites a run's loops.jsonl."""
    out.mkdir(parents=True, exist_ok=True)
    s, command = committed(s), committed(command)
    tmp = out / "tmp"  # the committed summary.json keeps the per-loop rows without per-edit lists (as loops.jsonl)
    records.write_atomic(out / "summary.json", json.dumps({**s, "loops": [loop_line(r) for r in s["loops"]],
                                                           "command": command}, indent=1), tmp)
    records.write_atomic(out / "summary.md", render(s, command), tmp)
    tmps = {tmp}
    x = s.get("exclusion")  # a sensitivity reading: every loops.jsonl line says which loops were left out and why
    keys = ("run_id", "loop_id", "done", "model_requested", "tier", "why")
    tag = None if x is None else {"what": x["what"], "left_out": [{k: y.get(k) for k in keys} for y in x["left_out"]]}

    def line(r: dict) -> dict:
        return loop_line(r) if tag is None else {**loop_line(r), "sensitivity": tag}

    def lines(rid=None):
        return "".join(json.dumps(line(r), separators=(",", ":")) + "\n" for r in s["loops"]
                       if r["done"] and rid in (None, r["run_id"]))

    if per_run_loops:
        for rid in s["run_ids"]:
            d = Path(committed_root) / rid
            records.write_atomic(d / "loops.jsonl", lines(rid), d / "tmp")
            tmps.add(d / "tmp")
    elif Path(out).resolve() not in {(Path(committed_root) / rid).resolve() for rid in s["run_ids"]}:
        records.write_atomic(out / "loops.jsonl", lines(), tmp)
    for d in tmps:
        try:
            d.rmdir()
        except OSError:
            pass


def check_sensitivity_out(out: Path | None, run_ids: list[str], committed_root: Path) -> None:
    """A summary with loops left out goes to a folder of its own, so it never stands in for a full summary or
    rewrites a run's loops.jsonl: never a selected run's folder, never the selected runs' default joint folder in any
    order of the run ids, and never a folder that already holds a summary.json written without loops left out (an
    earlier --out, another run's folder)."""
    if out is None:
        raise SummaryRefused("a sensitivity summary (--exclude-loops, --exclude-affected) needs its own --out folder")
    o, root = Path(out).resolve(), Path(committed_root).resolve()
    joint = o.name.startswith("joint-") and sorted(o.name[len("joint-"):].split("+")) == sorted(run_ids)
    if o in {(root / rid).resolve() for rid in run_ids} or (o.parent == root and joint):
        raise SummaryRefused(f"--out {out} is a run's own summary folder; a sensitivity summary needs a folder of its own")
    sj = o / "summary.json"
    if sj.is_file():
        try:
            full = "exclusion" not in json.loads(sj.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            full = True  # unreadable: never overwritten either
        if full:
            raise SummaryRefused(f"--out {out} holds a summary.json without loops left out; a sensitivity summary "
                                 "needs a folder of its own")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", action="append", required=True, help="a loop run (repeat to join runs)")
    ap.add_argument("--exploratory", action="store_true", help="allow pooling namespaces (labels the output)")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=COMMITTED_ROOT)
    ap.add_argument("--ref-root", type=Path, default=REF_HPO_ROOT)
    ap.add_argument("--ref-run", action="append", default=None, help="ref-hpo runs to read (default: all)")
    ap.add_argument("--out", type=Path, default=None, help="another folder (loops.jsonl is then written there too)")
    cr.add_args(ap)
    a = ap.parse_args(argv)
    command = "uv run python -m analysis.loop_summary " + " ".join(argv if argv is not None else sys.argv[1:])
    run_ids = unique_runs(a.run_id)
    try:
        exclude = cr.exclusion_from(a.exclude_loops, a.exclude_affected)
        if exclude is not None:
            check_sensitivity_out(a.out, run_ids, a.committed_root)
    except (SummaryRefused, cr.SelectionError, OSError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    try:
        s = summarise(run_ids, raw_root=a.raw_root, committed_root=a.committed_root, ref_root=a.ref_root,
                      ref_runs=a.ref_run, exploratory=a.exploratory, exclude=exclude)
    except SummaryRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    out = a.out or out_dir(run_ids, a.committed_root)
    per_run = a.out is None and not s["exploratory"] and a.ref_run is None
    write(s, out, a.committed_root, command, per_run_loops=per_run)
    print(f"wrote {out / 'summary.md'} and {out / 'summary.json'}"
          + ("; loops.jsonl in each run's folder" if per_run else " (a run's own loops.jsonl is left alone)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
