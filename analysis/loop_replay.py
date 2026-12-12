"""Definition 8's logged replay on real loop logs (PLAN §10; design §5.9): the port of
``analysis/decomposition_sim.run_cell``'s shadow split to the records, with the common T row set.

    uv run python -m analysis.loop_replay --run-id <run_id> [--run-id <run_id> ...] [--exploratory]

Reads only raw records (each loop's spec.json, loop.json, proposals.jsonl and attempt ``arrays.npz``) through
``analysis.loop_summary``'s loaders; writes ``replay.md``, ``replay.json`` and ``replay_loops.jsonl`` beside the
summary (``results/loops/<run_id>/``; several runs ``results/loops/joint-<id>+<id>/``, or ``--out``).

Per done loop and nested read K (the spec's counting index and ``truncated_K_rule``, as the summary reads them):

- the candidates are index 0 and the valid proposals made by the read, in attempt order; the other candidate sets add
  the failed proposals that kept their scores: ``valid+impure`` the impure ones (§9.3), ``valid+completion`` the
  completion failures (§5.4), ``all_scored`` both;
- T(c) is the mean of the stored per-row exact losses ``t_ll`` on one **common row set** for every candidate: private
  rows [0, m_n) for prefix-scored loops, all private rows for full-scored ones (§5.9). e_V(c) = V(c) − T(c);
- **O_K_common** = e_V(c_0) − e_V(c_K) along the real path; **O_K** = (V_0 − V_K) − (T_0 − T_K) on the full set (E1);
- **S_K**: the arm's own acceptance rule (``harness.rules``, the functions the loop used) re-run over the candidates
  on each of the R shadow sets, each candidate compared with the current *shadow* incumbent through its logged shadow
  mean (greedy) or per-row shadow losses (F3); S_K is the mean over sets of e_s(c_0) − e_s(shadow incumbent), with
  e_s(c) = S_s(c) − T_{−s}(c) and the leave-set-out T_{−s}(c) = (M T(c) − n Ē_s(c)) / (M − n), Ē_s(c) c's mean exact
  loss on set s's rows, so the shadow rows are independent of the T they are compared with; **A_K = O_K_common − S_K**;
- **the V' placebo** on the same rows: O'_K = e_V'(c_0) − e_V'(c_K) along the real path, and A'_K = O'_rep − S_K with
  O'_rep the optimism the rule gets when it is replayed on V' (both ≈ 0 when V' is never used for selection);
- **mixed rows** (a diagnostic): T(c) as logged (the full set for c_0 and accepted proposals, the prefix for rejected
  prefix-scored ones) and no leave-set-out; S_K_mixed and A_K_mixed = O_K − S_K_mixed (§13.4: ST-01's offset);
- a check that the rule replayed on V over the valid candidates reproduces the loop's accepted flags.

Under the predict headroom rule (§4.6, the spec's ``accept_predict_headroom``; absent in specs before 2026-10-09: no
rule), a candidate is eligible for acceptance only as ``rules.headroom_eligible`` reads it from its record (never one
the loop blocked, ``accept_blocked``; otherwise by the larger of its logged ``predict_headroom_used`` and
``stage_b_headroom_used``, stage B's share when a stage-B prediction finished), and every replay above
(the real-path check, the shadow and V' replays, the mixed-rows diagnostic) applies the arm's rule among the eligible
candidates only. Under prefix scoring (the reading the researcher decided on 2026-10-12, design §4.6: stage A and, for
a would-be-accepted proposal, its stage-B completion; refused online until then), a candidate the rule rejected on the
real path has only its stage-A share logged: if its stage B never ran, a replay that would accept it treats its
completion as within the share, as it treats the completion as succeeding; if it was near δ, its stage-B rescore ran
and its share was measured but not logged, so a replay ignores a share the online rule would have counted.

Then, per group and over groups: C2's A ≈ 0, the V' placebo, and A_K(agent) − A_K(C5) per cell (joined on
``config.experiment_key`` without the proposer, never on loop ids) and per C5 mix, for every candidate set, with all
loops, without truncated loops (§4.5) and without truncated reads. All values are reported in metric units and in SU
(σ0 / sqrt(n) of the draw). The replay also carries the summary's paired calibration table (agent beside C5 on the
cells they share, §6.3), since it runs on the agent and control runs together (§10.8), and lists agent cells without
a C5 loop, duplicate experiment keys, science hashes mixed across the selected runs, and the cells and agent variants
whose agent loops differ in the predict headroom rule (``loop_summary.headroom_mix``: the experiment key leaves
``accept_predict_headroom`` out, the researcher's decision of 2026-10-09, so a loop with the rule joins the controls
of its cell; flagged, never refused).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from analysis.loop_summary import (AGENT_KINDS, COMMITTED_ROOT, RAW_ROOT, SUBSETS, SummaryRefused, _f, _git, _pm,
                                   check_pooling, committed, common_rows, exploratory_banner, full_T, git_info,
                                   hash_banner, headroom_banner, headroom_mix, joint_hash_flags, k_reads, load_run,
                                   loop_row, mean_se, out_dir, paired_calibration, pairing, render_paired,
                                   render_pairing, unique_runs, upto)
from harness import records, rules

QUANTITIES = ("O_K", "O_K_common", "S_K", "A_K", "S_K_mixed", "A_K_mixed", "Op_K", "Ap_K")
CANDIDATE_SETS = ("valid", "valid+impure", "valid+completion", "all_scored")
CSET_TAGS = {"valid": {"valid"}, "valid+impure": {"valid", "impure"}, "valid+completion": {"valid", "completion"},
             "all_scored": {"valid", "impure", "completion"}}
Z_FLAG = 3.0  # |mean| / SE above which an "≈ 0" check is flagged (the simulation's "≲ 3")


@dataclass
class Cand:
    """What the replay reads of one logged candidate."""
    a: int
    k: int
    tag: str  # "valid", "impure" or "completion"
    V: float
    V2: float
    T: float  # common rows
    T_mixed: float  # as logged
    sh: np.ndarray  # (R,) shadow means from the record (float64)
    T_loo: np.ndarray  # (R,) leave-set-out T
    cv: float | None
    rows: dict | None  # per-row v_ll, v2_ll, sh_ll (the F3 rule reads rows)
    eligible: bool = True  # §4.6: False for a candidate the predict headroom rule keeps from acceptance

    def summary(self, on: str, s: int | None = None) -> rules.ScoreSummary:
        """What the rule reads of this candidate on V, on V' or on shadow set s."""
        if on == "V":
            return rules.ScoreSummary(self.V, None if self.rows is None else self.rows["v_ll"], self.cv)
        if on == "V2":
            return rules.ScoreSummary(self.V2, None if self.rows is None else self.rows["v2_ll"], self.cv)
        return rules.ScoreSummary(float(self.sh[s]), None if self.rows is None else self.rows["sh_ll"][s], self.cv)


def _tag(rec: dict) -> str | None:
    if rec["status"] == "valid":
        return "valid"
    if rec["failure_kind"] == "impure":
        return "impure"
    return "completion" if rec["failed_at"] == "completion" else None


def candidates(recs: list[dict], spec: dict, arrays: Callable[[int], dict], rule) -> dict[int, Cand]:
    """Every scored candidate (index 0, valid proposals, impure and completion failures) by attempt."""
    n, R = int(spec["n_val"]), int(spec["shadow_R"])
    M = common_rows(spec, recs[0])
    if R < 1 or M <= n or R * n > M:
        raise ValueError(f"{R} shadow sets of {n} rows do not fit the {M} common rows")
    Tf = full_T(recs)
    needs_rows = isinstance(rule, rules.Ladder)
    out = {}
    for r in recs:
        tag = _tag(r)
        if tag is None or r.get("V_ll") is None or not r.get("arrays_path"):
            continue
        z = arrays(r["a"])
        if z["t_ll"].size < M:
            raise ValueError(f"a{r['a']} has {z['t_ll'].size} private rows, fewer than the {M} common rows")
        t = z["t_ll"][:M].astype(np.float64)
        T = float(t.mean())
        Eb = t[:R * n].reshape(R, n).mean(axis=1)
        full = Tf.get(r["a"], (None, None))[0]
        out[r["a"]] = Cand(
            a=r["a"], k=r["k"], tag=tag, V=float(r["V_ll"]), V2=float(r["V2_ll"]), T=T,
            T_mixed=float(full if full is not None else r["T_ll"]), sh=np.asarray(r["shadow_ll"], np.float64)[:R],
            T_loo=(M * T - n * Eb) / (M - n), cv=r.get("cv_ll"),
            rows={"v_ll": z["v_ll"], "v2_ll": z["v2_ll"], "sh_ll": z["sh_ll"]} if needs_rows else None,
            eligible=rules.headroom_eligible(r, spec.get("accept_predict_headroom")))
    return out


def _replay(cands: list[Cand], c0: Cand, rule, on: str, s: int | None = None) -> tuple[Cand, int]:
    """The rule over the candidates in order against the current incumbent on one set: (final incumbent, accepts).
    A candidate the predict headroom rule blocks (§4.6) is never accepted; the rule applies among the others."""
    inc, n_acc = c0, 0
    for c in cands:
        if c.eligible and rule.accept(c.summary(on, s), inc.summary(on, s)):
            inc, n_acc = c, n_acc + 1
    return inc, n_acc


def replay_loop(recs: list[dict], spec: dict, info: dict, arrays: Callable[[int], dict],
                csets: tuple[str, ...] = CANDIDATE_SETS) -> dict:
    """Definition 8 on one loop's logs (module docstring); values in metric units and SU at every nested read."""
    rule = rules.rule_for(spec["arm"], accept_precision=spec["accept_precision"],
                          f3_eta_mult=spec["f3_eta_mult"], feedback_digits=spec["feedback_digits"])
    n, R = int(spec["n_val"]), int(spec["shadow_R"])
    su = info["sigma0_ll"] / math.sqrt(n)
    C = candidates(recs, spec, arrays, rule)
    c0 = C[0]
    Tf = full_T(recs)
    real = [r["a"] for r in recs if r["a"] > 0 and r["accepted"]]
    replayed, inc = [], c0  # the online rule on V over the valid candidates must give the logged path
    for c in (C[r["a"]] for r in recs if r["a"] > 0 and r["status"] == "valid"):
        if c.eligible and rule.accept(c.summary("V"), inc.summary("V")):
            replayed.append(c.a)
            inc = c
    out = {"M_common": common_rows(spec, recs[0]), "R": R, "n": n, "su": su, "rule": rule.name,
           "real_path_reproduced": replayed == real,
           "n_impure": sum(c.tag == "impure" for c in C.values()),
           "n_completion": sum(c.tag == "completion" for c in C.values()),
           "accept_predict_headroom": spec.get("accept_predict_headroom"),
           "n_headroom_blocked": sum(not c.eligible for c in C.values()),
           "rerun_after_scoring": sum(r.get("stage_reached") == "scored" for r in recs), "reads": {}}
    for cset in csets:
        reads = []
        for K in k_reads(int(spec["K"])):
            try:
                rd = rules.read_at_K(recs, K, spec["truncated_K_rule"], exit_reason=info.get("exit_reason"))
            except rules.LoopIncomplete:
                continue
            e = {"K": K, "K_read": rd["K_read"], "truncated": rd["truncated"], "incumbent": rd["incumbent"]}
            if rd["incumbent"] is None:
                reads.append(e)
                continue
            made = [r for r in upto(recs, K) if r["a"] > 0 and r["a"] in C]
            cs = [C[r["a"]] for r in made if C[r["a"]].tag in CSET_TAGS[cset]]
            cK = C[rd["incumbent"]]
            TK = Tf.get(cK.a, (None, None))[0]
            O_full = (c0.V - cK.V) - (Tf[0][0] - TK) if TK is not None else None
            O_common = (c0.V - c0.T) - (cK.V - cK.T)
            opt, opt_mixed, nacc = [], [], []
            for s in range(R):
                inc_s, k_s = _replay(cs, c0, rule, "sh", s)
                opt.append((c0.sh[s] - c0.T_loo[s]) - (inc_s.sh[s] - inc_s.T_loo[s]))
                opt_mixed.append((c0.sh[s] - c0.T_mixed) - (inc_s.sh[s] - inc_s.T_mixed))
                nacc.append(k_s)
            inc_p, _ = _replay(cs, c0, rule, "V2")
            S, S_mixed = float(np.mean(opt)), float(np.mean(opt_mixed))
            e.update(n_candidates=len(cs), N_acc=sum(1 for r in made if r["accepted"]),
                     N_acc_shadow=float(np.mean(nacc)),
                     O_K=O_full, O_K_common=O_common, S_K=S, S_K_sd=float(np.std(opt, ddof=1)) if R > 1 else None,
                     A_K=O_common - S, S_K_mixed=S_mixed, A_K_mixed=O_full - S_mixed if O_full is not None else None,
                     Op_K=(c0.V2 - c0.T) - (cK.V2 - cK.T), Ap_K=(c0.V2 - c0.T) - (inc_p.V2 - inc_p.T) - S)
            e.update({f"{q}_SU": (e[q] / su if e[q] is not None else None) for q in QUANTITIES})
            reads.append(e)
        out["reads"][cset] = reads
    return out


# runs -----------------------------------------------------------------------------------------------------------------
def replay_runs(run_ids: list[str], *, raw_root: Path = RAW_ROOT, committed_root: Path = COMMITTED_ROOT,
                exploratory: bool = False) -> dict:
    run_ids = unique_runs(run_ids)
    runs = [load_run(r, raw_root, committed_root) for r in run_ids]
    namespaces = check_pooling(runs, exploratory)
    loops, skipped = [], []
    for run in runs:
        for lg in run.loops:
            if not lg.done:
                continue
            if int(lg.spec["shadow_R"]) < 1:  # real data has no shadow sets (AMB-27)
                skipped.append({"loop_id": lg.loop_id, "why": "no shadow sets"})
                continue
            res = replay_loop(lg.records, lg.spec, lg.info, lg.arrays)
            p = lg.spec["proposer"]
            loops.append({"run_id": lg.run_id, "loop_id": lg.loop_id, "experiment": lg.spec["experiment"],
                          "instance_id": lg.spec["instance_id"], "draw": lg.spec["draw"], "n_val": lg.n,
                          "arm": lg.spec["arm"], "K": lg.spec["K"], "proposer_label": p["label"],
                          "proposer_kind": p["kind"], "c5_mix": (p.get("params") or {}).get("mix"),
                          "full_scoring": lg.spec["full_scoring"], "truncated": bool(lg.info.get("truncated")),
                          **{k: lg.keys[k] for k in ("experiment_key_id", "cell_id", "variant_id", "setting_id")},
                          **res})
    done = [(run, lg) for run in runs for lg in run.loops if lg.done]
    keys = Counter(lg.keys["experiment_key_id"] for _, lg in done)
    return {"generated_by": "analysis/loop_replay.py", "git": git_info(), "run_ids": run_ids,
            "namespaces": namespaces, "exploratory": exploratory or len(namespaces) > 1,
            "pooled_namespaces": len(namespaces) > 1, "joint_hashes": joint_hash_flags(runs),
            "headroom_mix": headroom_mix([lg for run in runs for lg in run.loops]),
            "duplicate_experiment_keys": sorted(k for k, c in keys.items() if c > 1),
            "pending": [lg.loop_id for run in runs for lg in run.loops if not lg.done], "skipped": skipped,
            "loops": loops, "pairing": pairing([lg for _, lg in done]),
            "calibration_paired": paired_calibration([loop_row(lg, run, {}) for run, lg in done]),
            **aggregate(loops)}


def _reads(loop: dict, cset: str, sub: str) -> dict[int, dict]:
    """The loop's reads with an incumbent in one candidate set and subset (§4.5: ``no_truncated_loops`` drops every
    read of a truncated loop, ``no_truncated_reads`` the reads above K_reached)."""
    if sub == "no_truncated_loops" and loop["truncated"]:
        return {}
    return {e["K"]: e for e in loop["reads"][cset]
            if e["incumbent"] is not None and not (sub == "no_truncated_reads" and e["truncated"])}


def _check(xs: list) -> dict:
    ms = mean_se(xs)
    z = ms["mean"] / ms["se"] if ms.get("se") else None
    return {**ms, "z": z, "flag": bool(z is not None and abs(z) > Z_FLAG)}


def aggregate(loops: list[dict]) -> dict:
    """Group means; C2's A ≈ 0; the V' placebo; A_K(agent) − A_K(C5) per cell and per C5 mix."""
    groups = []
    by = defaultdict(list)
    for lp in loops:
        by[(lp["experiment"], lp["setting_id"], lp["variant_id"], lp["n_val"])].append(lp)
    for (exp, sid, vid, n), lps in sorted(by.items()):
        for cset in CANDIDATE_SETS:
            for sub in SUBSETS:
                for K in sorted({K for lp in lps for K in _reads(lp, cset, sub)}):
                    es = [_reads(lp, cset, sub)[K] for lp in lps if K in _reads(lp, cset, sub)]
                    groups.append({"experiment": exp, "setting_id": sid, "variant_id": vid,
                                   "proposer_label": lps[0]["proposer_label"], "proposer_kind": lps[0]["proposer_kind"],
                                   "n_val": n, "K": K, "candidates": cset, "subset": sub, "loops": len(es),
                                   **{q: mean_se([e[f"{q}_SU"] for e in es]) for q in QUANTITIES},
                                   "mixed_minus_common_A": mean_se([e["A_K_mixed_SU"] - e["A_K_SU"] for e in es
                                                                    if e["A_K_mixed_SU"] is not None])})
    def final(lp, cset, sub):
        return _reads(lp, cset, sub).get(lp["K"])

    c2, placebo = [], []
    for sid, vid in sorted({(lp["setting_id"], lp["variant_id"]) for lp in loops}):
        lps = [lp for lp in loops if (lp["setting_id"], lp["variant_id"]) == (sid, vid)]
        for cset in CANDIDATE_SETS:
            for sub in SUBSETS:
                es = [e for lp in lps if (e := final(lp, cset, sub)) is not None]
                base = {"setting_id": sid, "variant_id": vid, "proposer_label": lps[0]["proposer_label"],
                        "proposer_kind": lps[0]["proposer_kind"], "K": lps[0]["K"], "candidates": cset,
                        "subset": sub, "loops": len(es)}
                placebo.append({**base, "Op_K": _check([e["Op_K_SU"] for e in es]),
                                "Ap_K": _check([e["Ap_K_SU"] for e in es])})
                if lps[0]["proposer_kind"] == "c2":
                    c2.append({**base, "A_K": _check([e["A_K_SU"] for e in es]),
                               "A_K_mixed": _check([e["A_K_mixed_SU"] for e in es])})
    return {"groups": groups, "c2_check": c2, "placebo": placebo, "agent_vs_c5": contrasts(loops),
            "real_path_not_reproduced": [lp["loop_id"] for lp in loops if not lp["real_path_reproduced"]]}


def contrasts(loops: list[dict]) -> dict:
    """A_K(agent) − A_K(C5) per cell (the experiment key without the proposer) and per C5 variant (its mix), then the
    mean over cells per (agent variant, C5 variant, n) and pooled over n."""
    cells: dict[str, list[dict]] = defaultdict(list)
    for lp in loops:
        cells[lp["cell_id"]].append(lp)
    per_cell = []
    for cid, lps in sorted(cells.items()):
        agents = sorted({lp["variant_id"] for lp in lps if lp["proposer_kind"] in AGENT_KINDS})
        c5s = sorted({lp["variant_id"] for lp in lps if lp["proposer_kind"] == "c5"})
        for av in agents:
            for cv in c5s:
                A = [lp for lp in lps if lp["variant_id"] == av]
                Cs = [lp for lp in lps if lp["variant_id"] == cv]
                for cset in CANDIDATE_SETS:
                    for sub in SUBSETS:  # the loops a subset leaves out drop out of the cell, not the cell itself
                        ra = [x for lp in A if (x := _reads(lp, cset, sub))]
                        rc = [x for lp in Cs if (x := _reads(lp, cset, sub))]
                        for K in sorted(set.intersection(*map(set, ra + rc))) if ra and rc else []:
                            a = mean_se([x[K]["A_K_SU"] for x in ra])["mean"]
                            c = mean_se([x[K]["A_K_SU"] for x in rc])["mean"]
                            per_cell.append({"cell_id": cid, "setting_id": A[0]["setting_id"],
                                             "instance_id": A[0]["instance_id"], "draw": A[0]["draw"],
                                             "n_val": A[0]["n_val"], "agent_variant": av,
                                             "agent_label": A[0]["proposer_label"], "c5_variant": cv,
                                             "c5_label": Cs[0]["proposer_label"], "c5_mix": Cs[0]["c5_mix"],
                                             "candidates": cset, "subset": sub, "K": K, "A_agent_SU": a,
                                             "A_c5_SU": c, "diff_SU": a - c})
    pooled = defaultdict(list)
    for d in per_cell:
        for n in (d["n_val"], "all"):
            pooled[(d["setting_id"], d["agent_label"], d["agent_variant"], d["c5_label"], d["c5_variant"],
                    d["c5_mix"], n, d["K"], d["candidates"], d["subset"])].append(d["diff_SU"])
    return {"per_cell": per_cell, "pooled": [
        {"setting_id": k[0], "agent_label": k[1], "agent_variant": k[2], "c5_label": k[3], "c5_variant": k[4],
         "c5_mix": k[5], "n_val": k[6], "K": k[7], "candidates": k[8], "subset": k[9], "cells": len(v),
         **mean_se(v)}
        for k, v in sorted(pooled.items(), key=lambda kv: tuple(map(str, kv[0])))]}


# output ---------------------------------------------------------------------------------------------------------------
def _shown(row: dict) -> bool:
    """The md tables' rows: valid candidates in every subset, the other candidate sets with all reads."""
    return row["candidates"] == "valid" or row["subset"] == "all"


def render(r: dict, command: str) -> str:
    L = [f"# Logged replay (definition 8): {', '.join(r['run_ids'])}", "",
         "Generated by `analysis/loop_replay.py` from the runs' raw records; do not edit by hand.", "",
         f"- Command: `{command}`",
         f"- Git: {_git(r['git'])}.",
         f"- Namespaces: {', '.join(r['namespaces'])}; {len(r['loops'])} done loops replayed; "
         f"{len(r['pending'])} pending.",
         "- All values in SU (σ0 / √n of the draw), mean ± SE over loops. O_K is E1 on the full set; O_K_common, "
         "S_K and A_K use the common T row set with leave-set-out T for shadow sets; `mixed` uses T as logged "
         "(diagnostic). Subsets: `all`; `no_truncated_loops` leaves out every read of a truncated loop (§4.5); "
         "`no_truncated_reads` only the reads above K_reached. The tables below show the valid candidates in every "
         "subset and the other candidate sets with all reads; replay.json holds every combination."]
    L += exploratory_banner(r) + hash_banner(r) + headroom_banner(r)
    hr = [lp for lp in r["loops"] if lp.get("accept_predict_headroom") is not None]
    if hr:
        shares = ", ".join(str(x) for x in sorted({lp["accept_predict_headroom"] for lp in hr}))
        L += ["", f"Predict headroom rule (§4.6): {len(hr)} replayed loop(s) ran with it (share {shares}); "
                  f"{sum(lp['n_headroom_blocked'] for lp in hr)} scored candidate(s) were over it and are never "
                  f"accepted in any replay here."]
    if r["duplicate_experiment_keys"]:
        L += ["", f"**{len(r['duplicate_experiment_keys'])} experiment key(s) appear in more than one replayed loop; "
                  f"each such loop counts in every mean below.**"]
    if r["real_path_not_reproduced"]:
        L += ["", f"**The rule replayed on V does not reproduce the logged path for: "
                  f"{', '.join(r['real_path_not_reproduced'])}.**"]
    L += ["", "## Decomposition by group (valid candidates, all reads)", "",
          "| experiment | proposer | n | K | loops | O_K | O_K common | S_K | A_K | A_K mixed | O'_K (V') "
          "| A'_K (V') |",
          "|---|---|---:|---:|---:|---|---|---|---|---|---|---|"]
    for g in r["groups"]:
        if g["candidates"] == "valid" and g["subset"] == "all":
            L.append(f"| {g['experiment']} | {g['proposer_label']} | {g['n_val']} | {g['K']} | {g['loops']} | "
                     + " | ".join(_pm(g[q]) for q in ("O_K", "O_K_common", "S_K", "A_K", "A_K_mixed", "Op_K", "Ap_K"))
                     + " |")
    L += ["", "## A_K without truncated loops (valid candidates, §4.5)", "",
          "| experiment | proposer | n | K | loops | S_K | A_K |", "|---|---|---:|---:|---:|---|---|"]
    for g in r["groups"]:
        if g["candidates"] == "valid" and g["subset"] == "no_truncated_loops":
            L.append(f"| {g['experiment']} | {g['proposer_label']} | {g['n_val']} | {g['K']} | {g['loops']} | "
                     f"{_pm(g['S_K'])} | {_pm(g['A_K'])} |")
    L += ["", "## A_K with scored failures included (all reads): impure candidates (§9.3), completion failures "
              "(§5.4), both", "",
          "| experiment | proposer | n | K | candidates | loops | S_K | A_K |", "|---|---|---:|---:|---|---:|---|---|"]
    for g in r["groups"]:
        if g["candidates"] != "valid" and g["subset"] == "all":
            L.append(f"| {g['experiment']} | {g['proposer_label']} | {g['n_val']} | {g['K']} | {g['candidates']} | "
                     f"{g['loops']} | {_pm(g['S_K'])} | {_pm(g['A_K'])} |")
    L += ["", "## C2 seed swap: A ≈ 0 (at the loop's K)", "",
          "| proposer | K | candidates | subset | loops | A_K | z | A_K mixed | z |",
          "|---|---:|---|---|---:|---|---|---|---|"]
    for c in (c for c in r["c2_check"] if _shown(c)):
        L.append(f"| {c['proposer_label']} | {c['K']} | {c['candidates']} | {c['subset']} | {c['loops']} | "
                 f"{_pm(c['A_K'])} | "
                 f"{_f(c['A_K']['z'], 1, True)}{' **flag**' if c['A_K']['flag'] else ''} | {_pm(c['A_K_mixed'])} | "
                 f"{_f(c['A_K_mixed']['z'], 1, True)} |")
    L += ["", "## V' placebo (at the loop's K; ≈ 0 expected)", "",
          "| proposer | K | candidates | subset | loops | O'_K | z | A'_K | z |",
          "|---|---:|---|---|---:|---|---|---|---|"]
    for p in (p for p in r["placebo"] if _shown(p)):
        L.append(f"| {p['proposer_label']} | {p['K']} | {p['candidates']} | {p['subset']} | {p['loops']} | "
                 f"{_pm(p['Op_K'])} | "
                 f"{_f(p['Op_K']['z'], 1, True)}{' **flag**' if p['Op_K']['flag'] else ''} | {_pm(p['Ap_K'])} | "
                 f"{_f(p['Ap_K']['z'], 1, True)}{' **flag**' if p['Ap_K']['flag'] else ''} |")
    L += ["", "## A_K(agent) − A_K(C5), mean over cells (joined on the experiment key without the proposer)", "",
          "| agent | C5 | mix | n | K | candidates | subset | cells | difference |",
          "|---|---|---|---|---:|---|---|---:|---|"]
    for c in (c for c in r["agent_vs_c5"]["pooled"] if _shown(c)):
        L.append(f"| {c['agent_label']} | {c['c5_label']} | {c['c5_mix']} | {c['n_val']} | {c['K']} | "
                 f"{c['candidates']} | {c['subset']} | {c['cells']} | {_pm(c)} |")
    L += [""] + render_pairing(r["pairing"])  # an empty contrast table is never silent
    L += ["", "## C5 calibration targets on the shared cells: agent beside each C5 variant (agent / C5; §6.3)", ""]
    L += render_paired(r["calibration_paired"], r["pairing"], notes=False)
    L += ["", "## What this does not show", "",
          "- A_K is loop adaptivity, not the proposer's own tailoring: a non-reading edit chain shows A > 0 through "
          "the greedy ratchet (`analysis/decomposition_sim_results.md`); the agent − C5 difference is the tailoring "
          "contrast, fair only if C5's calibration targets match the agent's (the table above).",
          "- The replay re-runs the rule on logged candidates; it cannot say what a proposer would have proposed after "
          "a different decision."]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run-id", action="append", required=True, help="a loop run (repeat to join runs)")
    ap.add_argument("--exploratory", action="store_true", help="allow pooling namespaces (labels the output)")
    ap.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=COMMITTED_ROOT)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    command = committed("uv run python -m analysis.loop_replay " + " ".join(argv if argv is not None else sys.argv[1:]))
    run_ids = unique_runs(a.run_id)
    try:
        r = committed(replay_runs(run_ids, raw_root=a.raw_root, committed_root=a.committed_root,
                                  exploratory=a.exploratory))
    except SummaryRefused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    out = a.out or out_dir(run_ids, a.committed_root)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "tmp"
    records.write_atomic(out / "replay.json", json.dumps({**r, "command": command}, indent=1), tmp)
    records.write_atomic(out / "replay.md", render(r, command), tmp)
    records.write_atomic(out / "replay_loops.jsonl",
                         "".join(json.dumps(lp, separators=(",", ":")) + "\n" for lp in r["loops"]), tmp)
    try:
        tmp.rmdir()
    except OSError:
        pass
    print(f"wrote {out / 'replay.md'} and {out / 'replay.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
