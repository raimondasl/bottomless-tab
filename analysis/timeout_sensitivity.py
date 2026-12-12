"""The reading without time-outs: fresh-seed replay's and training CV's readings without the edits whose replays timed
out, beside their readings on all edits (decisions 2026-10-31, "The researcher's decision", item 2, approved in chat at
about 00:26 UTC on 2026-11-01; PREREG.md:1061: "A reading that drops time-out replays would be a new analysis, for the
researcher to approve").

**Exploratory, not part of the pre-registered analysis.** It was proposed and checked on 2026-10-31 (the adversarial
check of 23:26-23:45 UTC) and is defined by this docstring, written on 2026-11-01: after the replay runs' failure counts
(by session, kind, cell and hour) had been read, and before any gate score, label, decide output or evaluator output on
an M2 record was. Before its first use, a decisions entry records this module's sha256 and the flag list's sha256
(``flag_list_sha256``). It sits outside Holm and BH and decides no claim. It conditions on the replays' own outcome
(for training CV, the gate's decision), so it does not estimate the gates under adequate limits. It cannot separate the
stray watcher loops' load (decisions 2026-10-31) from the machines' known train mismatch (PREREG.md:1059). For
fresh-seed at matched acceptance, the frozen rule's direction is not known in advance: an edit whose three pairs all
failed scores exactly 0 (``gates.common``'s ``on_failure`` "zero"), which can rank above edits with a negative bound.

**What is flagged, for each gate on its own.** An edit (loop_id, a) is a time-out edit of gate G when one of the units
that G's confirmatory ``gates.replay decide`` lists for it (``decisions.jsonl``'s ``units``, child and parent, every
seed) is a failed unit (``gates.common.read_units``) of a time-out kind: ``train_timeout`` or ``predict_timeout`` for
fresh-seed, ``cv_timeout`` for training CV (``TIMEOUT_KINDS``). A failed unit of any other kind flags nothing (in an
edit that keeps its row, it keeps its frozen handling); such units are counted beside the reading, each unit once, by
kind. Only keys, ``n_val``, ``units``, ``status``, ``failure_kind`` and the machine fields are used: no score, gain,
loss or label, though the lines holding them are parsed. A unit's ``first_edit`` is not used.

**The decide is tied to B6's copy.** The run folder's ``results.jsonl`` must have the sha256 of the copy B6 recorded,
and the decisions' edits must be exactly that file's rows of the gate. ``decide`` writes both files together.

**What is removed and run.** From B6's copies, each gate's own row of its time-out edits is removed, and only that row.
A fresh-seed time-out edit keeps its training-CV row, and the reverse. Then one run of the frozen evaluator follows at
B9's settings (B = 2,000, the scm seed string), set beside a 2,000-replicate run on all edits from the same copies.
Both runs compute every gate and the frozen Occam-fresh-seed pair, as B9's do; this reading reads and reports only the
two replay gates' rows, and no statement is recomputed: not H3's best gate, the top-2 rule, member 7, τ, H4's cut or
any Holm/BH test. No ``decide`` is re-run, and nothing is re-scored with ``on_failure`` "exclude".
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from analysis import inference as inf
from analysis import post_freeze as pf

Refused = pf.Refused
GATES = pf.CLOCK_GATES  # fresh_seed and train_cv, by the evaluator's result names
TIMEOUT_KINDS = {"fresh_seed": ("train_timeout", "predict_timeout"), "train_cv": ("cv_timeout",)}
SOURCE_MACHINE, REPLAY_MACHINE = "h285", "n100"  # the split: every replay runs on another machine (PREREG.md:1062)
ROLE = (inf.DESCRIPTIVE + "; exploratory, not part of the pre-registered analysis: defined after the replay failure "
        "counts were read, before any gate score, label, decide output or evaluator output (decisions 2026-10-31, the "
        "researcher's decision, item 2, approved 2026-11-01); outside Holm and BH")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _rows(p: Path) -> list[dict]:
    return [json.loads(line) for line in Path(p).read_bytes().split(b"\n") if line.strip()]


def _check_run(ev: pf.Evaluation, files_sha256: Sequence[str], what: str) -> None:
    """B9's check of one run (the frozen settings, B = 2,000, the scm seed string, exactly the given files), with its
    refusals naming this reading's runs, not B9's."""
    try:
        pf._check_b9_run(ev, files_sha256, what)
    except Refused as e:
        raise Refused(str(e).replace("B9's ", "the time-out reading's ", 1)) from None


def timeout_edits(run_dir: Path, gate: str, *, results_copy_sha256: str) -> dict:
    """The time-out edits of one replay gate's confirmatory decide in ``run_dir`` (``gates.replay``'s run folder:
    ``decisions.jsonl``, ``results.jsonl``, ``units.jsonl``), whose ``results.jsonl`` B6 copied with sha256
    ``results_copy_sha256``. Returns ``flagged`` ({(loop_id, a): {"n", "kinds", "sides"}}), ``scanned`` (every decided
    edit, with its n), ``other_failures`` (the failed units of other kinds that the decided edits list, each unit once,
by kind) and ``units_sha256``.
    Refuses a decide that is not B6's copy's, a unit it lists that is not recorded, a unit not replayed from the 285H
    on the N100 at re-scaled limits, and two decisions of one edit."""
    from gates import common

    if gate not in TIMEOUT_KINDS:
        raise Refused(f"{gate!r} is not a replay gate {sorted(TIMEOUT_KINDS)}")
    run_dir = Path(run_dir)
    res = (run_dir / "results.jsonl").read_bytes()
    if _sha(res) != results_copy_sha256:
        raise Refused(f"{run_dir.name}'s results.jsonl is not B6's copy (its sha256 differs): a later decide?")
    res_keys = sorted((str(r["loop_id"]), int(r["a"])) for r in _rows(run_dir / "results.jsonl") if r.get("gate") == gate)
    units = common.read_units(run_dir)
    flagged, scanned, other = {}, {}, {}
    for d in _rows(run_dir / "decisions.jsonl"):
        if d.get("gate") != gate:
            raise Refused(f"a {d.get('gate')!r} decision in {gate}'s decide")
        k = (str(d["loop_id"]), int(d["a"]))
        if k in scanned:
            raise Refused(f"two decisions of {k}")
        scanned[k] = int(d["n_val"])
        kinds, sides = set(), set()
        for side in ("child", "parent"):
            for uid in (d.get("units") or {}).get(side) or []:
                u = units.get(uid)
                if u is None:
                    raise Refused(f"unit {uid} of {k} is not recorded in {run_dir.name}")
                if (u.get("source_machine"), u.get("machine"), u.get("rescaled")) != (SOURCE_MACHINE, REPLAY_MACHINE,
                                                                                         True):
                    raise Refused(f"unit {uid} of {k} is not a re-scaled replay of a 285H loop on the N100")
                if u.get("status") == "failed":
                    if u.get("failure_kind") in TIMEOUT_KINDS[gate]:
                        kinds.add(u["failure_kind"])
                        sides.add(side)
                    else:
                        other[uid] = str(u.get("failure_kind"))  # a shared unit counts once
        if not (d.get("units") or {}).get("child") or not (d.get("units") or {}).get("parent"):
            raise Refused(f"the decision of {k} lists no child or no parent unit")
        if kinds:
            flagged[k] = {"n": scanned[k], "kinds": sorted(kinds), "sides": sorted(sides)}
    if sorted(scanned) != res_keys:
        raise Refused(f"{gate}'s decisions are not exactly the edits of its results.jsonl")
    return {"gate": gate, "flagged": flagged, "scanned": scanned,
            "other_failures": dict(sorted(Counter(other.values()).items())), "results_sha256": results_copy_sha256,
            "units_sha256": _sha((run_dir / "units.jsonl").read_bytes())}


def flag_list_sha256(timeouts: Mapping[str, Mapping]) -> str:
    """The sha256 of the flagged edits of both gates, sorted (recorded in a decisions entry before the evaluator runs)."""
    flat = sorted((g, k[0], k[1]) for g, t in timeouts.items() for k in t["flagged"])
    return _sha(json.dumps(flat, separators=(",", ":")).encode("utf-8"))


def write_without_timeouts(inputs: Sequence[Path], timeouts: Mapping[str, Mapping], out_dir: Path, *,
                           ns: Sequence[int] = inf.H1_NS, pooled_from: Sequence[int] = (2000,)) -> dict:
    """The reading's inputs: B6's copies with each replay gate's own row of its time-out edits removed (``timeouts``:
    ``timeout_edits`` of both gates). A replay row of an edit its gate did not decide is refused, so no row stays in
    unchecked. A file with a row removed is written to ``out_dir`` with every other line byte for byte, and a file with
    none removed is used as it is. Returns the files the evaluator run reads, each with its sha256 and its source's,
    the edits removed per gate and per stratum (each n of ``ns``; n >= 2,000 pooled; all n), the flag list's sha256
    and the two gates' overlap. A flagged edit at an n outside ``ns`` is refused."""
    if sorted(timeouts) != sorted(GATES):
        raise Refused(f"the reading needs both gates' time-out edits {sorted(GATES)}, not {sorted(timeouts)}")
    for g, t in timeouts.items():
        if t.get("gate") != g:
            raise Refused(f"the time-out edits given for {g} are {t.get('gate')!r}'s")
        bad_n = sorted({int(v["n"]) for v in t["flagged"].values()} - set(ns))
        if bad_n:
            raise Refused(f"{g}: flagged edits at n {bad_n}, outside the grid's {list(ns)}")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise Refused(f"{out_dir} is not empty")
    files, removed = [], Counter()
    for p in inputs:
        p = Path(p)
        keep, dropped = [], 0
        data = p.read_bytes()
        for line in data.split(b"\n"):
            if line.strip():
                row = json.loads(line)
                g = row.get("gate")
                if g in timeouts:
                    if _sha(data) != timeouts[g]["results_sha256"]:
                        raise Refused(f"{p} holds {g} rows but is not the copy its time-out edits were checked on")
                    k = (str(row.get("loop_id")), int(row.get("a")))
                    if k not in timeouts[g]["scanned"]:
                        raise Refused(f"a {g} row of {k}, an edit its decide did not check")
                    if k in timeouts[g]["flagged"]:
                        dropped += 1
                        removed[(g, int(timeouts[g]["flagged"][k]["n"]))] += 1
                        continue
            keep.append(line)
        if dropped:
            out_dir.mkdir(parents=True, exist_ok=True)
            q = out_dir / f"{p.parent.name}__{p.name}"
            if q.exists():
                raise Refused(f"two inputs would be written to {q.name}")
            q.write_bytes(b"\n".join(keep))
            files.append({"path": str(q), "source": str(p), "source_sha256": _sha(data), "sha256": _sha(q.read_bytes()),
                          "rows_removed": dropped})
        else:
            files.append({"path": str(p), "source": str(p), "source_sha256": _sha(data), "sha256": _sha(data),
                          "rows_removed": 0})
    for g, t in timeouts.items():  # every flagged edit's row was found and removed
        if sum(c for (gg, _), c in removed.items() if gg == g) != len(t["flagged"]):
            raise Refused(f"{g}: {len(t['flagged'])} time-out edits, but a different number of rows removed")
    strata = pf._strata_of(ns, pooled_from)
    per = {g: {st: sum(c for (gg, n), c in removed.items() if gg == g and in_st(n)) for st, in_st in strata.items()}
           for g in GATES}
    both = set(timeouts["fresh_seed"]["flagged"]) & set(timeouts["train_cv"]["flagged"])
    return {"files": files, "removed_per_stratum": per, "flag_list_sha256": flag_list_sha256(timeouts),
            "flagged_edits": {g: len(t["flagged"]) for g, t in timeouts.items()}, "flagged_by_both": len(both),
            "other_failures": {g: t["other_failures"] for g, t in timeouts.items()}}


def timeout_sensitivity(ev_all: pf.Evaluation, ev_without: pf.Evaluation, *, copies_sha256: Sequence[str],
                        without: Mapping) -> dict:
    """The reading: each replay gate's readings from the run without its time-out edits (``ev_without``, on
    ``write_without_timeouts``'s files, ``without``) beside its readings on all edits from a 2,000-replicate run on the
    same copies (``ev_all``, on B6's copies, whose sha256 are ``copies_sha256``). Both runs are at the frozen settings
    with the scm seed string (B9's settings) and on the same input runs and PREREG, in every stratum, with the
    evaluator's 95% intervals, the extra cost and the edits removed per stratum. The metrics are B9's: AUC; FPR,
    matched_dfpr and true gain retained at matched acceptance; acceptance share, FPR and gain at the gate's own rule. Each
    gate's edit count without must be its count on all edits less the edits removed there."""
    _check_run(ev_all, copies_sha256, "all-edits")
    sources = sorted(f.get("source_sha256") or "" for f in without["files"])
    if sources != sorted(copies_sha256):
        raise Refused("the without-time-out inputs are not made from exactly B6's copies (each source's sha256 must be "
                      "a recorded copy's, and every copy must be used)")
    _check_run(ev_without, [f["sha256"] for f in without["files"]], "without-time-out")
    for k in ("input_runs", "prereg_sha256"):
        if ev_all.meta.get(k) != ev_without.meta.get(k):
            raise Refused(f"the two runs differ in {k}")
    removed = without["removed_per_stratum"]
    rows = []
    for st in ev_all.summary["strata"]:
        for g in GATES:
            if g not in removed or st not in removed[g]:
                raise Refused(f"no count of the edits removed for {g} in {st}")
            a = (ev_all.summary["strata"][st].get("gates") or {}).get(g)
            w = ((ev_without.summary["strata"].get(st) or {}).get("gates") or {}).get(g)
            na, nw = (None if x is None else x.get("n_edits", 0) for x in (a, w))
            if (na or 0) - (nw or 0) != removed[g][st]:
                raise Refused(f"{g} in {st}: {na} edits on all, {nw} without, but {removed[g][st]} removed")
            row = {"stratum": st, "gate": g, "edits_removed": removed[g][st], "n_edits": {"all": na, "without": nw}}
            for m in pf.B9_METRICS:
                row[m] = {"all": None if a is None else {"point": a.get(m), "ci95": a.get(f"{m}_ci")},
                          "without": None if w is None else {"point": w.get(m), "ci95": w.get(f"{m}_ci")}}
            row["cost"] = {"all": None if a is None else a.get("cost"), "without": None if w is None else w.get("cost")}
            rows.append(row)
    return {"role": ROLE, "rows": rows, "flag_list_sha256": without.get("flag_list_sha256"),
            "flagged_by_both": without.get("flagged_by_both"), "other_failures": without.get("other_failures")}
