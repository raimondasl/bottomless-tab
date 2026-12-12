"""R31 (RQ2): proposal quality against selection quality, with an oracle selector and a random one (PREREG §6.3,
``PREREG.md:754-760``; PLAN §10 "Proposal vs selection", ``PLAN.md:421-424``; part of headline figure 2,
``PLAN.md:476``; docs/g3-runbook.md ``:523`` (Gap 14) and ``:1007-1009``). Descriptive: no test, outside Holm and BH.

    uv run python -m analysis.m4_selection --run-id <id> --loops-run <run> [--loops-run <run> ...] [--K 100]
        [--B 2000] [--edit-flag accepted|would_accept] [--dT-rows as_logged|common] [--exploratory]
        [--raw-root DIR] [--committed-root DIR] [--out DIR]

**What it reads.** Each selected loop run's raw records through ``loop_summary.load_run`` (each loop's spec.json,
loop.json and proposals.jsonl; the run's ledger.jsonl and committed partition.json, meta.json and sessions.jsonl):
per proposal ``a``, ``k``, ``status``, ``dT_ll`` (or, under ``--dT-rows common``, ``loop_summary.dT_common``'s dT),
``label``, ``label_status``, ``accepted``, ``would_accept`` and ``accept_blocked``, and each loop's ``sigma0_ll``. It
reads no arrays, no master seed, no key, nothing under ``private/``, and makes no call.

**What it writes** to ``--out`` (default ``results/m4-selection/<run-id>``; refused if it already holds an output):
``loops.jsonl`` (one line per loop used: its counts and sums), ``summary.json`` (format
``bottomless-m4-selection-v1``), ``summary.md`` and ``meta.json``. It prints fixed lines only: the counts of its
inputs, and ``wrote <path> sha256 <hex>`` per file; never an estimate, interval, rate, count of accepted or false
edits, or gain.

**The statistic** is Claude's proposal (``STATISTIC``, recorded verbatim in summary.json), which the researcher
approves in the run-id entry before anything is read; otherwise the reading is exploratory (``--exploratory``), as
decisions ``:9448`` says of R26's unfixed statistics. Where its text leaves a choice open, the code makes one
(``READINGS``, also recorded in summary.json); each is for the main session to confirm.

**Reused as they are** (the frozen files are imported, never changed; PREREG.md ``:1155``, ``:1445``):
``loop_summary.load_run``, ``LoopLog.done``, ``read``, ``upto``, ``common_rows``, ``dT_common``, ``check_pooling``,
``unique_runs``, ``git_info`` and ``committed``; ``inference.arm_of``, ``units``, ``weights`` and ``_ratio`` (the
two-stage bootstrap, instances then loops, from seed 20261016; ``Boot`` with undefined replicates dropped and
counted).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from analysis import inference as inf
from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT
from harness import rules

FORMAT = "bottomless-m4-selection-v1"
EXPERIMENT = "m4-selection"
STREAM = "m4-selection"  # the first seed-string part after "inference" (inference.weights adds "inference")
OUT_ROOT = REPO_ROOT / "results" / "m4-selection"
K_READ = 100
EDIT_FLAGS = ("accepted", "would_accept")  # gates.EDIT_FLAGS: "accepted" primary, "would_accept" a sensitivity
DT_ROWS = ("as_logged", "common")  # dT_ll as logged (the default), or loop_summary.dT_common on one row set
SUBSETS = ("all", "no_truncated_loops")  # PREREG §9.4: with and without truncated loops
QUALITY_STATS = ("mean_dT_SU", "p_improve")
SELECTION_STATS = ("accept_rate", "G_rule", "G_oracle", "G_random", "SQ", "fpr_rule", "fpr_random")
STATS = QUALITY_STATS + SELECTION_STATS
OUTPUTS = ("loops.jsonl", "summary.json", "summary.md", "meta.json")
LF = "\n"
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

# The statistic as the build spec states it (Claude's proposal; recorded verbatim in summary.json)
STATISTIC = (
    "Per done loop at read K, the proposals P are valid ones with a ≥ 1, label not None and label_status ≠ "
    "'unresolved'; unresolved ones are counted. Each p ∈ P has dT_SU = dT_ll/(σ0/√n), with σ0 = loop.json "
    "sigma0_ll. Proposal quality: mean dT_SU and the share with label true. Selection (per-edit, offline, each "
    "proposal against its logged parent): r = |accepted ∩ P|/|P|; G_rule = Σ_{accepted} dT_SU; G_oracle = "
    "Σ_{label true} dT_SU (accept iff ΔT > δ); G_random = r·Σ_P dT_SU (the expected gain of a random selector at the "
    "same rate); FPR_rule = accepted ∧ ¬label over accepted; FPR_random = 1 − P(label). Per arm (inference.arm_of, "
    "analysis/inference.py:644) × n, each is a ratio of sums over loops with a two-stage bootstrap: weights from "
    "inference.weights (:702), parts ('m4-selection', arm, f'n{n}', stat), as inference._ratio (:771). The index SQ "
    "= (ΣG_rule − ΣG_random)/(ΣG_oracle − ΣG_random) is undefined where the denominator ≤ 0 (dropped, counted). "
    "Reported with and without truncated loops. Gated arms are allowed and labelled (their accepted flags come from "
    "the online gate).")
STATISTIC_STATUS = ("Claude's proposal: the researcher approves it in the run-id entry before anything is read; "
                    "otherwise the reading is exploratory (decisions :9448, as for R26's unfixed statistics)")

# Claude's readings where the statistic's text leaves a choice open (recorded in summary.json; for confirmation)
READINGS = (
    "Ratios of sums per (namespace, arm, n, subset), summed over the loops of the group: mean_dT_SU = Σ Σ_P dT_SU / "
    "Σ |P|; p_improve = Σ #(label true) / Σ |P|; accept_rate = Σ |accepted ∩ P| / Σ |P| (reported beside the "
    "statistic: the rate r pooled); G_rule, G_oracle and G_random are means per loop (Σ over loops / number of "
    "loops, in SU); SQ = Σ (G_rule − G_random) / Σ (G_oracle − G_random); fpr_rule = Σ #(accepted ∧ ¬label) / "
    "Σ #accepted; fpr_random = Σ (|P| − #(label true)) / Σ |P|, which is 1 − p_improve.",
    "'At the same acceptance rate' is per loop (the spec's guess): each loop's G_random is its own r times its own "
    "Σ_P dT_SU. A loop with no proposal in P has r undefined and contributes 0 to every sum, and counts as a loop.",
    "The attempts made by the read at K are loop_summary.upto(records, K), as loop_summary's n_accepted at that read; "
    "the read is loop_summary.read. Left out and counted: loops not done, loops with no read at K, a read the loop's "
    "truncated_K_rule excludes (no incumbent), and loops whose loop.json has no sigma0_ll.",
    "'Accepted' is the record's accepted flag (--edit-flag accepted, the primary edit set). Under --edit-flag "
    "would_accept a proposal is selected when it is accepted or when the predict headroom rule blocked it "
    "(accept_blocked set) and would_accept is true: on every loop that is not gated this is exactly the record's "
    "would_accept flag, and it differs from accepted only where accept_blocked is set. On a gated loop would_accept "
    "stays greedy's (harness/gated.py), so a proposal the gate stopped stays unselected; a headroom-blocked "
    "proposal there had no gate verdict and is counted as selected and as 'gated_unjudged'.",
    "Truncated loops are those whose loop.json says truncated, as loop_summary's no_truncated_loops subset.",
    "A label is read as logged (1[ΔT > δ] with the proposal's own δ, on its label rows); a label that is not a "
    "bool is refused. A valid labelled proposal without a dT is left out of P and counted (no_dT).",
    "--dT-rows common (the sensitivity): dT is loop_summary.dT_common(record, loop_summary.common_rows(spec, "
    "index 0)); a proposal without one is left out of P and counted (no_dT); labels and acceptance stay as logged.",
    "The bootstrap's unit is the loop within its instance (inference.units by 'loop', PREREG §8's unit for a "
    "statistic of one arm at one n); each statistic draws its own stream with the spec's parts, shared by both "
    "subsets and by the sensitivity runs; the parts carry no namespace. Intervals are percentile intervals over the "
    "defined replicates; a replicate whose denominator is ≤ 0 is undefined, dropped and counted.",
    "Groups are (namespace, inference.arm_of, n); loops of one arm on more than one machine or time factor pool in "
    "one row, which lists them (machines) and is flagged (machine_mix).",
)
NOT_SHOWN = (
    "An online result: each comparison is offline and per edit, against each proposal's logged parent; a different "
    "selector would have changed later incumbents and proposals (PREREG §6.3). The online confirmation checks it.",
    "One row set: under the default, dT mixes row sets as logged (an accepted F1 proposal carries a full-set dT, a "
    "rejected prefix-scored one its m_n prefix rows, PREREG.md:715, :721), as E4 and E5 do; --dT-rows common is the "
    "one-row-set sensitivity.",
    "The random selector's FPR at each loop's own rate: fpr_random is 1 − P(label) over P, not weighted by r.",
    "A test: no p-value, no claim, outside Holm and BH.",
    "On a gated arm, what greedy would have done: its proposals were made under the gate's incumbents.",
)


class SelectionRefused(ValueError):
    """The reading cannot be made as asked."""


# per loop ------------------------------------------------------------------------------------------------------------
def selected(rec: dict, edit_flag: str = "accepted") -> bool:
    """Whether the loop's rule selected a proposal (READINGS item 4): ``accepted`` true, or under ``would_accept``
    also a headroom-blocked proposal (``accept_blocked`` set) whose ``would_accept`` is true."""
    if edit_flag not in EDIT_FLAGS:
        raise SelectionRefused(f"the edit flag is one of {EDIT_FLAGS}, not {edit_flag!r}")
    if rec.get("accepted") is True:
        return True
    return edit_flag == "would_accept" and rec.get("accept_blocked") is not None and rec.get("would_accept") is True


def loop_counts(lg: ls.LoopLog, K: int = K_READ, edit_flag: str = "accepted",
                dT_rows: str = "as_logged") -> tuple[dict | None, str | None]:
    """One loop's counts and sums at its read at K (the statistic; READINGS), or (None, why) for a loop left out."""
    if dT_rows not in DT_ROWS:
        raise SelectionRefused(f"--dT-rows is one of {DT_ROWS}, not {dT_rows!r}")
    if edit_flag not in EDIT_FLAGS:
        raise SelectionRefused(f"the edit flag is one of {EDIT_FLAGS}, not {edit_flag!r}")
    if not lg.done:
        return None, "not done"
    rd = ls.read(lg, K)
    if rd is None:
        return None, f"no read at K = {K}"
    if rd["incumbent"] is None:
        return None, "read excluded by the loop's truncated_K_rule"
    info, spec = lg.info or {}, lg.spec
    sig = info.get("sigma0_ll")
    if not sig:
        return None, "no sigma0_ll"
    n = lg.n
    su = float(sig) / math.sqrt(n)
    gated = rules.is_gated(spec["arm"])
    m = ls.common_rows(spec, lg.records[0]) if dT_rows == "common" else None
    c = Counter({k: 0 for k in ("valid", "proposals", "true", "selected", "selected_false", "unresolved",
                                "unresolved_selected", "label_status_unresolved", "no_dT", "no_dT_selected",
                                "headroom_added", "gated_unjudged")})
    s = {"dT_SU": 0.0, "G_rule": 0.0, "G_oracle": 0.0}
    for r in ls.upto(lg.records, K):
        if r["a"] < 1 or r["status"] != "valid":
            continue
        c["valid"] += 1
        sel = selected(r, edit_flag)
        added = sel and r.get("accepted") is not True
        lab = r.get("label")
        if lab is None or r.get("label_status") == "unresolved":
            c["unresolved"] += 1
            c["unresolved_selected"] += sel
            c["label_status_unresolved"] += r.get("label_status") == "unresolved"
            continue
        if not isinstance(lab, (bool, np.bool_)):
            raise SelectionRefused(f"{lg.run_id}/{lg.loop_id} a{r['a']}: a label is not a bool")
        dT = r.get("dT_ll") if m is None else ls.dT_common(r, m)
        if dT is None:
            c["no_dT"] += 1
            c["no_dT_selected"] += sel
            continue
        x, lab = float(dT) / su, bool(lab)
        c["proposals"] += 1
        c["true"] += lab
        c["selected"] += sel
        c["selected_false"] += sel and not lab
        c["headroom_added"] += added
        c["gated_unjudged"] += added and gated
        s["dT_SU"] += x
        s["G_rule"] += x if sel else 0.0
        s["G_oracle"] += x if lab else 0.0
    P = c["proposals"]
    rate = c["selected"] / P if P else None
    s["G_random"] = rate * s["dT_SU"] if P else 0.0
    p = spec.get("proposer") or {}
    row = {"run_id": lg.run_id, "loop_id": lg.loop_id, "namespace": spec["namespace"],
           "instance_id": spec["instance_id"], "card_hash": spec.get("card_hash"), "draw": spec["draw"], "n_val": n,
           "spec_arm": spec["arm"], "disclosure": spec.get("disclosure"), "loop_K": spec.get("K"),
           "proposer_label": p.get("label"), "proposer_kind": p.get("kind"), "model_requested": p.get("model"),
           "reasoning_effort": p.get("reasoning_effort"), "gated": gated, "gate": rules.GATED_ARMS.get(spec["arm"]),
           "machine": ls.machine_of(spec), "machine_time_factor": spec.get("machine_time_factor"),
           "truncated": bool(info.get("truncated")), "exit_reason": info.get("exit_reason"), "K": int(K),
           "K_read": rd["K_read"], "K_reached": rd["K_reached"], "read_truncated": bool(rd["truncated"]),
           "sigma0_ll": float(sig), "su": su, "edit_flag": edit_flag, "dT_rows": dT_rows, "common_rows": m,
           "counts": dict(c), "sums": s, "r": rate}
    row["arm"] = inf.arm_of({**row, "arm": spec["arm"]})  # e.g. F1/D1/K100/<proposer label>
    return row, None


# per group -----------------------------------------------------------------------------------------------------------
def seed_string(arm: str, n: int, stat: str) -> str:
    """The documented seed string of one statistic's stream: 20261016/inference/m4-selection/<arm>/n<n>/<stat>."""
    return "/".join(str(x) for x in (inf.SEED, "inference", STREAM, arm, f"n{n}", stat))


def stat_parts(rows: list[dict]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Each statistic's per-loop numerator and denominator (READINGS item 1)."""
    cnt = lambda k: np.array([float(r["counts"][k]) for r in rows], np.float64)  # noqa: E731
    tot = lambda k: np.array([float(r["sums"][k]) for r in rows], np.float64)  # noqa: E731
    P, T, S, SF = cnt("proposals"), cnt("true"), cnt("selected"), cnt("selected_false")
    D, Gr, Go, Gx = tot("dT_SU"), tot("G_rule"), tot("G_oracle"), tot("G_random")
    one = np.ones(len(rows), np.float64)
    return {"mean_dT_SU": (D, P), "p_improve": (T, P), "accept_rate": (S, P), "G_rule": (Gr, one),
            "G_oracle": (Go, one), "G_random": (Gx, one), "SQ": (Gr - Gx, Go - Gx), "fpr_rule": (SF, S),
            "fpr_random": (P - T, P)}


def group_boots(rows: list[dict], arm: str, n: int, B: int = inf.BOOTSTRAP) -> dict[str, inf.Boot]:
    """Every statistic of one (arm, n) group as an ``inference.Boot``: the full-sample ratio of sums and B two-stage
    replicates (instances, then loops; ``inference.weights`` with the parts (STREAM, arm, f"n{n}", stat)), each a
    ratio of the replicate's weighted sums, undefined where its denominator is ≤ 0 (``inference._ratio``)."""
    if not rows:
        raise SelectionRefused("a group needs at least one loop")
    u, inst = inf.units(rows, "loop")
    out = {}
    for stat, (num, den) in stat_parts(rows).items():
        W = inf.weights(inst, B, STREAM, arm, f"n{n}", stat)[:, u]
        out[stat] = inf._ratio(W, num, den)
    return out


def group_rows(loops: list[dict], B: int = inf.BOOTSTRAP) -> list[dict]:
    """The summary's rows: per subset and (namespace, arm, n), the counts, proposal quality and selection."""
    out = []
    for sub in SUBSETS:
        by: dict[tuple, list[dict]] = defaultdict(list)
        for r in loops:
            if sub == "all" or not r["truncated"]:
                by[(r["namespace"], r["arm"], r["n_val"])].append(r)
        for (ns, arm, n), rs in sorted(by.items(), key=lambda kv: (str(kv[0][0]), kv[0][1], kv[0][2])):
            boots = group_boots(rs, arm, n, B)
            cs = {k: sum(r["counts"][k] for r in rs) for k in rs[0]["counts"]}
            mach = sorted({f"{r['machine']}@{r['machine_time_factor']}" for r in rs})
            gated = sorted({bool(r["gated"]) for r in rs})
            out.append({"arm": arm, "namespace": ns, "n_val": n, "subset": sub, "gated": gated == [True],
                        "gate": rs[0]["gate"], "spec_arm": rs[0]["spec_arm"], "loops": len(rs),
                        "truncated_loops": sum(bool(r["truncated"]) for r in rs),
                        "instances": len({r["instance_id"] for r in rs}), "proposals": cs["proposals"],
                        "unresolved": cs["unresolved"], "machines": mach, "machine_mix": len(mach) > 1,
                        "proposal_quality": {k: boots[k].summary() for k in QUALITY_STATS},
                        "selection": {k: boots[k].summary() for k in SELECTION_STATS},
                        "counts": cs, "seed_strings": {k: seed_string(arm, n, k) for k in STATS}})
    return out


def duplicate_cells(loops: list[dict]) -> list[dict]:
    """Loops of one arm sharing a (namespace, instance, draw, n) cell: flagged, never refused (each would count)."""
    by: dict[tuple, list[str]] = defaultdict(list)
    for r in loops:
        by[(r["namespace"], r["arm"], r["instance_id"], r["draw"], r["n_val"])].append(f"{r['run_id']}/{r['loop_id']}")
    return [{"namespace": k[0], "arm": k[1], "instance_id": k[2], "draw": k[3], "n_val": k[4], "loops": sorted(v)}
            for k, v in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))) if len(v) > 1]


# inputs --------------------------------------------------------------------------------------------------------------
def _shown(p: Path, root: Path | None = None, label: str = "root") -> str:
    """A path as outputs show it: relative to the repository root; outside it, relative to ``root`` under a
    placeholder (``<label>/...``), never absolute."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        pass
    if root is not None:
        try:
            return f"<{label}>/" + p.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            pass
    return f"<outside the repository>/{p.name}"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _refusal(e: Exception, *roots: Path) -> str:
    """A refusal as printed: each root's absolute path shown as outputs show it (``_shown``; the longest form
    first; a relative root is left as given), then scrubbed (``loop_summary.committed``: the home path and key
    values), so no absolute or home path reaches stderr. A refusal's text never carries a proposal's outcome."""
    msg = str(e)
    for p in roots:
        p = Path(p)
        forms = {str(p.resolve()), p.resolve().as_posix()} | ({str(p), p.as_posix()} if p.is_absolute() else set())
        for form in sorted(forms, key=len, reverse=True):
            msg = msg.replace(form, _shown(p))
    return ls.committed(msg)


def input_files(runs: list[ls.RunLog], raw_root: Path, committed_root: Path) -> list[dict]:
    """Every file ``load_run`` read, with its sha256: per run the committed partition.json, meta.json and
    sessions.jsonl and the raw ledger.jsonl, where present, and per started loop its spec.json, loop.json and
    proposals.jsonl."""
    out = []

    def add(p: Path, root: Path, label: str) -> None:
        if p.is_file():
            out.append({"path": _shown(p, root, label), "sha256": _sha(p)})

    for run in runs:
        for name in ("partition.json", "meta.json", "sessions.jsonl"):
            add(run.committed / name, committed_root, "committed-root")
        add(run.raw / "ledger.jsonl", raw_root, "raw-root")
        for lg in run.loops:
            for name in ("spec.json", "loop.json", "proposals.jsonl"):
                add(lg.dir / name, raw_root, "raw-root")
    return out


# the reading ---------------------------------------------------------------------------------------------------------
def summarise(run_ids: list[str], *, raw_root: Path = ls.RAW_ROOT, committed_root: Path = ls.COMMITTED_ROOT,
              K: int = K_READ, B: int = inf.BOOTSTRAP, edit_flag: str = "accepted", dT_rows: str = "as_logged",
              exploratory: bool = False, run_id: str = "m4-selection") -> dict:
    """The whole reading in memory: the loops used, the rows, what was left out, the inputs and their hashes."""
    if edit_flag not in EDIT_FLAGS:
        raise SelectionRefused(f"--edit-flag is one of {EDIT_FLAGS}, not {edit_flag!r}")
    if dT_rows not in DT_ROWS:
        raise SelectionRefused(f"--dT-rows is one of {DT_ROWS}, not {dT_rows!r}")
    if int(K) < 1 or int(B) < 1:
        raise SelectionRefused("K and B are positive integers")
    run_ids = ls.unique_runs(list(run_ids))
    if not run_ids:
        raise SelectionRefused("no loop run given")
    runs = [ls.load_run(r, raw_root, committed_root) for r in run_ids]
    namespaces = ls.check_pooling(runs, exploratory)
    loops, skipped = [], []
    for run in runs:
        for lg in run.loops:
            row, why = loop_counts(lg, int(K), edit_flag, dT_rows)
            if row is None:
                skipped.append({"run_id": run.run_id, "loop_id": lg.loop_id, "why": why})
            else:
                loops.append(row)
    rows = group_rows(loops, int(B))
    expl = bool(exploratory or len(namespaces) > 1)
    sens = [x for x, on in ((f"edit flag {edit_flag}", edit_flag != "accepted"),
                            (f"dT rows {dT_rows}", dT_rows != "as_logged")) if on]
    started = sum(len(r.loops) for r in runs)
    summary = {
        "format": FORMAT, "run_id": run_id, "reading": "R31", "exploratory": expl,
        "role": "exploratory" if expl else "descriptive (no test; outside Holm and BH)", "sensitivity": sens,
        "statistic": STATISTIC, "statistic_status": STATISTIC_STATUS, "readings": list(READINGS),
        "not_shown": list(NOT_SHOWN), "K": int(K), "B": int(B), "edit_flag": edit_flag, "dT_rows": dT_rows,
        "seed": inf.SEED, "seed_strings": sorted({s for r in rows for s in r["seed_strings"].values()}),
        "loop_runs": run_ids, "namespaces": namespaces, "pooled_namespaces": len(namespaces) > 1,
        "loop_counts": {"started": started, "done": sum(lg.done for r in runs for lg in r.loops),
                        "not_started": sum(len(r.not_started) for r in runs), "used": len(loops),
                        "left_out": len(skipped)},
        "left_out_by_reason": dict(sorted(Counter(x["why"] for x in skipped).items())), "left_out": skipped,
        "duplicate_cells": duplicate_cells(loops),
        "sq_undefined_rows": sum(r["selection"]["SQ"]["point"] is None for r in rows),
        "gated_rows": sum(bool(r["gated"]) for r in rows), "machine_mix_rows": sum(r["machine_mix"] for r in rows),
        "rows": rows}
    return {"summary": summary, "loops": loops, "runs": runs,
            "inputs": input_files(runs, raw_root, committed_root)}


# summary.md ----------------------------------------------------------------------------------------------------------
def _f(x, d: int = 2, sign: bool = True) -> str:
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def _cell(ev: dict, d: int = 2, sign: bool = True) -> str:
    if ev.get("point") is None:
        return "undefined"
    lo, hi = ev.get("ci95") or (None, None)
    und = f"; {ev['undefined']} undef." if ev.get("undefined") else ""
    return f"{_f(ev['point'], d, sign)} [{_f(lo, d, sign)}, {_f(hi, d, sign)}{und}]"


def render(s: dict, command: str) -> str:
    L = [f"# R31: proposal quality against selection quality ({s['run_id']})", ""]
    if s["exploratory"]:
        L += ["**Exploratory.** " + ("Namespaces pooled. " if s["pooled_namespaces"] else "") +
              "Labelled exploratory: not a pre-registered or approved reading.", ""]
    L += [f"- **Role:** {s['role']}." + (f" Sensitivity: {', '.join(s['sensitivity'])}." if s["sensitivity"] else ""),
          f"- **PREREG:** §6.3 (PREREG.md:754-760); the offline per-edit approximation (:826); PLAN §10 "
          f"(PLAN.md:421-424); headline figure 2 (PLAN.md:476).",
          f"- **Loop runs:** {', '.join(s['loop_runs'])}; namespaces {', '.join(map(str, s['namespaces']))}.",
          f"- **Read at** K = {s['K']}; edit flag `{s['edit_flag']}`; dT rows `{s['dT_rows']}`; B = {s['B']} "
          f"two-stage replicates (instances, then loops) from seed {s['seed']}.",
          f"- **Loops:** {s['loop_counts']['started']} started, {s['loop_counts']['done']} done, "
          f"{s['loop_counts']['used']} used, {s['loop_counts']['left_out']} left out"
          + (f" ({'; '.join(f'{k}: {v}' for k, v in s['left_out_by_reason'].items())})"
             if s["left_out_by_reason"] else "") + ".",
          f"- **Command:** `{command}`", "",
          "## The statistic", "", f"*{s['statistic_status']}.*", "", s["statistic"], "",
          "## Claude's readings (for confirmation)", ""]
    L += [f"{i}. {t}" for i, t in enumerate(s["readings"], 1)] + [""]
    flags = []
    if s["duplicate_cells"]:
        flags.append(f"{len(s['duplicate_cells'])} cells hold more than one loop of one arm (summary.json "
                     f"`duplicate_cells`); each loop counts.")
    if s["machine_mix_rows"]:
        flags.append(f"{s['machine_mix_rows']} rows pool loops of more than one machine or time factor (confounded "
                     f"by machine; `machines`).")
    if s["gated_rows"]:
        flags.append(f"{s['gated_rows']} rows are gated arms: their accepted flags come from the online gate.")
    if s["sq_undefined_rows"]:
        flags.append(f"{s['sq_undefined_rows']} rows have SQ undefined (Σ (G_oracle − G_random) ≤ 0).")
    if flags:
        L += ["## Flags", ""] + [f"- {x}" for x in flags] + [""]
    for sub in SUBSETS:
        rs = [r for r in s["rows"] if r["subset"] == sub]
        L += [f"## Rows: {'all loops' if sub == 'all' else 'without truncated loops'}", "",
              "Points with 95% percentile intervals; dT and G in SU; G per loop.", "",
              "| arm | ns | n | gated | loops (trunc.) | inst. | P | unres. | mean dT_SU | P(improve) | accept rate "
              "| G_rule | G_oracle | G_random | SQ | FPR rule | FPR random |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            q, x = r["proposal_quality"], r["selection"]
            L.append(f"| {r['arm']} | {r['namespace']} | {r['n_val']} | {r['gate'] or 'no'} | {r['loops']} "
                     f"({r['truncated_loops']}) | {r['instances']} | {r['proposals']} | {r['unresolved']} | "
                     f"{_cell(q['mean_dT_SU'])} | {_cell(q['p_improve'], 3, False)} | "
                     f"{_cell(x['accept_rate'], 3, False)} | {_cell(x['G_rule'])} | {_cell(x['G_oracle'])} | "
                     f"{_cell(x['G_random'])} | {_cell(x['SQ'])} | {_cell(x['fpr_rule'], 3, False)} | "
                     f"{_cell(x['fpr_random'], 3, False)} |")
        L.append("")
    L += ["## Seeds", "",
          "Each statistic of each (arm, n) has its own stream, `20261016/inference/m4-selection/<arm>/n<n>/<stat>` "
          "(`inference.weights`); summary.json lists every string used (`seed_strings`, and per row).", "",
          "## What this does not show", ""] + [f"- {t}" for t in s["not_shown"]] + [""]
    return LF.join(L)


# meta.json and the command line ---------------------------------------------------------------------------------------
def _command(a: argparse.Namespace) -> str:
    parts = ["uv run python -m analysis.m4_selection", "--run-id", a.run_id]
    for r in a.loops_run:
        parts += ["--loops-run", r]
    parts += ["--K", str(a.K), "--B", str(a.B), "--edit-flag", a.edit_flag, "--dT-rows", a.dT_rows]
    if a.exploratory:
        parts.append("--exploratory")
    for flag, p in (("--raw-root", a.raw_root), ("--committed-root", a.committed_root), ("--out", a.out)):
        parts += [flag, _shown(p)]
    return " ".join(parts)


def meta_record(a: argparse.Namespace, res: dict, *, command: str, started: str, cpu0: float, wall0: float) -> dict:
    s, loops, runs = res["summary"], res["loops"], res["runs"]
    prereg = REPO_ROOT / "PREREG.md"
    return {"experiment": EXPERIMENT, "reading": "R31", "run_id": a.run_id, "generated_by": "analysis/m4_selection.py",
            "format": FORMAT, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "ok", "git": ls.git_info(),
            "prereg_sha256": _sha(prereg) if prereg.is_file() else None,
            "prereg_version": sorted({str(lg.spec.get("prereg_version")) for r in runs for lg in r.loops
                                      if lg.spec.get("prereg_version")}) or None,
            "loop_runs": s["loop_runs"], "namespaces": s["namespaces"], "exploratory": s["exploratory"],
            "K": s["K"], "B": s["B"], "edit_flag": s["edit_flag"], "dT_rows": s["dT_rows"],
            "seed": s["seed"], "seed_strings": s["seed_strings"],
            "instances": [{"instance_id": i, "card_hash": h} for i, h in sorted({(r["instance_id"], r["card_hash"])
                                                                                for r in loops}, key=str)],
            "n_val": sorted({r["n_val"] for r in loops}), "draws": sorted({r["draw"] for r in loops}),
            "arms": sorted({r["arm"] for r in loops}),
            "models_requested": sorted({str(r["model_requested"]) for r in loops if r["model_requested"]}),
            "reasoning_efforts": sorted({str(r["reasoning_effort"]) for r in loops if r.get("reasoning_effort")}),
            "models_returned": sorted({str(x["model_returned"]) for r in runs for lg in r.loops for x in lg.records
                                       if x.get("model_returned")}),
            "loop_settings": [json.loads(x) for x in sorted({json.dumps({k: lg.spec.get(k) for k in (
                "arm", "K", "history_window", "accept_precision", "feedback_digits", "full_scoring",
                "truncated_K_rule", "accept_predict_headroom", "machine", "machine_time_factor")}, sort_keys=True)
                for r in runs for lg in r.loops})],
            "loop_counts": s["loop_counts"],
            "roots": {"raw": _shown(a.raw_root), "committed": _shown(a.committed_root), "out": _shown(a.out)},
            "raw_logs": [_shown(r.raw, a.raw_root, "raw-root") for r in runs],
            "inputs": res["inputs"],
            "packages": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0,
            "cpu_seconds": time.process_time() - cpu0, "wall_seconds": time.perf_counter() - wall0,
            "command": command}


def _write(path: Path, text: str) -> str:
    path.write_text(text, encoding="utf-8", newline=LF)
    return _sha(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this reading's run id (results/m4-selection/<run_id>)")
    ap.add_argument("--loops-run", action="append", required=True, help="a loop run to read (repeatable)")
    ap.add_argument("--raw-root", type=Path, default=ls.RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=ls.COMMITTED_ROOT)
    ap.add_argument("--K", type=int, default=K_READ)
    ap.add_argument("--B", type=int, default=inf.BOOTSTRAP)
    ap.add_argument("--edit-flag", choices=EDIT_FLAGS, default="accepted")
    ap.add_argument("--dT-rows", dest="dT_rows", choices=DT_ROWS, default="as_logged")
    ap.add_argument("--exploratory", action="store_true",
                    help="label the reading exploratory; allows pooled namespaces")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not SAFE_ID.match(a.run_id):
        print("refused: the run id is letters, digits, '.', '_' and '-' only", file=sys.stderr)
        return 2
    a.out = Path(a.out) if a.out is not None else OUT_ROOT / a.run_id
    if any((a.out / f).exists() for f in OUTPUTS):
        print("refused: the output folder already holds an output; never overwritten", file=sys.stderr)
        return 2
    started, cpu0, wall0 = datetime.now(timezone.utc).isoformat(), time.process_time(), time.perf_counter()
    command = _command(a)
    try:
        res = summarise(a.loops_run, raw_root=a.raw_root, committed_root=a.committed_root, K=a.K, B=a.B,
                        edit_flag=a.edit_flag, dT_rows=a.dT_rows, exploratory=a.exploratory, run_id=a.run_id)
    except (SelectionRefused, ls.SummaryRefused) as e:
        print(f"refused: {_refusal(e, a.raw_root, a.committed_root)}", file=sys.stderr)
        return 2
    s = res["summary"]
    a.out.mkdir(parents=True, exist_ok=True)
    print(f"inputs: {len(s['loop_runs'])} loop runs, {s['loop_counts']['started']} loops started, "
          f"{s['loop_counts']['used']} used, {s['loop_counts']['left_out']} left out, {len(res['inputs'])} files")
    files = {
        "loops.jsonl": "".join(json.dumps(r, separators=(",", ":")) + LF for r in ls.committed(res["loops"])),
        "summary.json": json.dumps(ls.committed(s), indent=1) + LF,
        "summary.md": ls.committed(render(ls.committed(s), command)),
    }
    for name, text in files.items():
        print(f"wrote {_shown(a.out / name, a.out, 'out')} sha256 {_write(a.out / name, text)}")
    meta = meta_record(a, res, command=command, started=started, cpu0=cpu0, wall0=wall0)
    meta["outputs"] = {name: _sha(a.out / name) for name in files}
    print(f"wrote {_shown(a.out / 'meta.json', a.out, 'out')} sha256 "
          f"{_write(a.out / 'meta.json', json.dumps(ls.committed(meta), indent=1) + LF)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
