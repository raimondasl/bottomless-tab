"""The code PREREG section 1 lets follow the freeze, built to the dated amendments B1-B12 (``results/decisions.md``,
"2026-10-23: the N100 replays, the pre-data amendments B1-B12, ...", approved by the researcher on 2026-10-23 between
13:24 and 13:25 UTC; approval page item R5). Five pieces, and three procedures the amendments add:

1. **H3's best gate** (primary contrast 3; secondary members 5 and 6; PREREG sections 3.1, 7.5 and 8; B3, B4):
   re-selected inside every bootstrap replicate of the confirmatory SCM export (``h3_bootstrap``), and chosen once on
   the full sample for the mixed-model side, whose candidates' points come from the same export (``h3_mixed``, which
   hands them to the frozen ``mixed_model.h3_best_gate_contrast``); member 7 through the frozen reader
   (``occam_member7``).
2. **τ** (H4's Kendall τ-b between the gate rankings on SCM and on real data; sections 3.1, 5.11, 7.5; B1, B2, B4):
   ``tau``, with the membership rule of τ's six gates (``tau_gates``), H4's gate (``h4_gate``) and H4's cut through
   the frozen reader (``h4_cut``).
3. **The top-2 ranking** for G2 (section 7.5; B1, B2, B4, B5, B6): ``top2``, the full order of the ten candidates,
   and the command that writes it (``top2`` below, ``write_top2``).
4. **The clock-reading count** (sections 5.4, 7.4; B8, B9): the scan (``reads_clock``), the count per arm
   (``clock_count``), the edits the sensitivity reading drops (``clock_edits``), the filtered inputs of B9's evaluator
   run (``write_without_clock``) and the reading beside the all-edits one (``clock_sensitivity``).
5. **The Occam projection's scoring** (section 7.2; B10, B11, B12): the confirmatory decide output
   (``load_occam_decide``), the subsample (``projection_subsample``), T(child) − T(projection) per projected edit
   (``projection_scores``, ``projection_t_pair``) and the reading per n with its two-stage bootstrap interval
   (``projection_reading``).
- **B1's completeness check**, sets, not counts: before the evaluator, from the records and the result rows' keys
  (``designed_edit_sets``, ``result_keys``, ``check_inputs_complete``), and again on the export
  (``check_export_complete``). Every confirmatory reader here refuses an export without a passed check covering the
  gates and strata it reads (``Completeness``); for τ and H4's cut, only the gates a dated decision leaves not complete
  (B1's route) may be missing from it, and §3.1's membership rule then applies to them.
- **B7's export-version rule**: every confirmatory reader checks the evaluation's PREREG version against section 11's
  chain and passes ``inference.check_export`` that sha256 and that version's frozen evaluator settings, and checks its
  gate settings against the same freeze record (``check_export_version``, ``PREREG_CHAIN``).
- **B6's one evaluation**: ``copy_inputs`` copies each result file and the Occam decide's decisions.jsonl unchanged
  beside the run's raw outputs and prints each copy's sha256 (the decisions entry that records them is written by the
  session that runs the evaluator); every reader takes the evaluation as one run (``Evaluation``, ``load_evaluation``)
  and records its run id and its export's fingerprint.

**Where this code lives.** PREREG section 8 asks for these pieces "only as new functions" in the hash-frozen analysis
files. Any byte added to ``analysis/inference.py`` makes ``analysis/prereg_freeze_record.py``'s ``compute`` refuse
("an analysis file differs from its bytes at the code commit"), so the committed freeze record no longer recomputes
(``test_the_committed_record_recomputes`` and ``test_main_writes_the_four_files_on_a_clean_state``). Under the rule
the researcher set for this build (stop rather than make a frozen record refuse), the four frozen files are left
byte-identical and the new functions are here, importing only the frozen helpers; this module's commit and sha256 go
in the decisions entry before first use, as section 8 asks for each addition. Nothing under ``gates/`` changes.

**What is read.** A library on the evaluator's outputs and the loop records, run later by the session that holds them;
the tests use synthetic records only. Nothing here reads the master seed, ``private/`` or a key, and nothing calls a
model or starts a container. ``designed_edit_sets`` and ``check_inputs_complete`` use loop states, the accepted flag,
the label status (with whether the label and the true gain are recorded, as the evaluator's "resolved" needs, not
their values), the loop sample and the result rows' keys (gate, loop_id, a) only: no score, label value or outcome is
used (B1), though the lines holding them are parsed.

**Rounding (B4).** In the top-2 rule, H3's best-gate selection and τ, every value compared with another value or with
a claim's threshold is first rounded by ``r12`` (``numpy.round(x, 12)``; NaN stays NaN, None stays None), and ties are
exact equality of the rounded values. The frozen readers (H4's cut, member 7's TOST, the mixed models' Wald tests)
keep the frozen code's comparisons.

**Claude's readings** (stated where the code makes them, and listed in the PR for the researcher, since amendments are
closed now that data may exist): marked "Claude's reading" in the docstrings below.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import re
import shutil
import warnings
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import stats

from analysis import inference as inf
from analysis import mixed_model as mm

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SCRIPT = "analysis/post_freeze.py"

# the frozen PREREG and its evaluator settings (B7) ---------------------------------------------------------------------
FROZEN_PREREG_SHA256 = "e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c"  # decisions 2026-10-18
FREEZE_RECORD = REPO / "results" / "prereg-freeze" / "prereg-freeze-record-20261018"
FREEZE_SETTINGS_SHA256 = "f38a0b632cf53c5f45cc843470bba8f2e24a86a43a4d69daeffb6b044f1dffa6"  # PREREG section 7.2
# the confirmatory Occam run's settings_sha256 (PREREG section 7.2; B12)
OCCAM_SETTINGS_SHA256 = "0b9e75b3205855b7bb6837ce642c532ecf4984615e6b9fe160dfd833a597c809"
# Section 11's chain of PREREG versions, oldest first (B7). Each entry: the version's sha256, the file holding its
# frozen evaluator settings with that file's sha256, and whether the version's amendments change what the evaluator
# computes for an export of each seed namespace (its output, its settings, the edit set or scope, or the
# confirmatory run-id list). A later version is appended by the commit that records its amendment, with the
# amendment's own statement of whether it changes the evaluator's computation (an entry that does not state it for a
# namespace counts as changing it); the amendments of 2026-10-23 (B1-B12) are not a PREREG version and change nothing
# the evaluator computes.
PREREG_CHAIN = (
    {"sha256": FROZEN_PREREG_SHA256, "frozen": "2026-10-18",
     "settings_file": FREEZE_RECORD / "settings.json", "settings_sha256": FREEZE_SETTINGS_SHA256,
     "changes_evaluator": {"scm": False, "real": False}},
    # the before-M3 amendment (PREREG section 11, entries 23-38, adopted 2026-11-16; text approved 2026-11-15): scm
    # unchanged (every entry says so); real changed (entry 33, the gates' real-data path). Its evaluator settings are
    # the freeze record's (entry 33: every command's settings are the freeze record's)
    {"sha256": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d", "frozen": "2026-11-16",
     "settings_file": FREEZE_RECORD / "settings.json", "settings_sha256": FREEZE_SETTINGS_SHA256,
     "changes_evaluator": {"scm": False, "real": True}},
)

# the gates (PREREG section 7.2, freeze list row 70) ---------------------------------------------------------------------
RANKED = mm.H3_RANKED  # the ten ranked gates in section 7.2's order, by the evaluator's result names
REFERENCE = mm.H3_REFERENCE  # effect-size k = 1
# the five score-only ranked gates (computed by the evaluator on every edit; their CPU cost is left null, B5)
SCORE_ONLY = ("effect_size_k1", "split_validation", "thresholdout", "reuse_sign", "bonferroni_mcnemar")
JUDGE = "llm_judge"
EVERY_EDIT = SCORE_ONLY + (JUDGE,)  # scored on every resolved accepted edit (B1); also τ's six gates (section 3.1)
TAU_GATES = EVERY_EDIT
SAMPLED = ("train_cv", inf.REPLAY_GATE, "fresh_agent_recovery", inf.OCCAM_GATE)  # on the shared loop sample (B1)
EXTERNAL = (JUDGE,) + SAMPLED  # ranked gates computed outside the evaluator, joined through --gate-results
PAID = (JUDGE, "fresh_agent_recovery", inf.OCCAM_GATE)  # gates whose online runs make LLM calls (section 7.5)
TWO_STRATA = ("n=200", "n=2000")  # the top-2 rule's and τ's strata
CLOCK_GATES = (inf.REPLAY_GATE, "train_cv")  # the gates B9's reading drops the clock-reading edits from
DECIMALS = 12  # B4


class Refused(ValueError):
    """A reading refuses its inputs (Claude stops and asks)."""


class Incomplete(Refused):
    """B1's check found a ranked gate not read on its whole designed edit set (Claude stops and asks)."""


# B4: rounding ----------------------------------------------------------------------------------------------------------
def r12(x):
    """``numpy.round(x, 12)`` (B4): an array stays an array (NaN stays NaN); a number becomes a float; None (an
    undefined point in the export) stays None."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return np.round(np.asarray(x, np.float64), DECIMALS)
    return float(np.round(float(x), DECIMALS))


def _defined(x) -> bool:
    return x is not None and math.isfinite(x)


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str).encode("utf-8")


def export_fingerprint(rp) -> str:
    """The sha256 of an export's index (canonical JSON): which export a reading or a ``Completeness`` was made on."""
    return hashlib.sha256(_canon(rp.index)).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# the evaluation as one run (B6) -----------------------------------------------------------------------------------------
@dataclass
class Evaluation:
    """One evaluator run as the readers take it: its summary (``summary.json``), its meta (``meta.json``: its run id,
    gate settings, input runs, the result files read and their sha256) and its export (``gates.evaluate.Replicates``),
    read together by ``load_evaluation`` so the three are one run."""
    summary: dict
    meta: dict
    rp: object


def load_evaluation(out_dir: Path, replicates_dir: Path, *, copies: Mapping[str, str] | None = None) -> Evaluation:
    """An evaluator run's summary.json and meta.json (``out_dir``, results/gates/<run_id>/) and its export
    (``replicates_dir``), read with ``gates.evaluate.read_replicates`` against the index sha256 its meta records (so
    the three are one run; confirmatory by default). ``copies`` (B6: each copied result file's sha256, as the
    decisions entry records them): when given, the result files the run read must be exactly those copies."""
    from gates import evaluate as gev

    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    rec = meta.get("replicates") or {}
    if not rec.get("json_sha256"):
        raise Refused(f"{out_dir}: the run's meta records no replicates export")
    try:
        rp = gev.read_replicates(Path(replicates_dir), json_sha256=rec["json_sha256"])
    except gev.EvalRefused as e:
        raise Refused(str(e)) from None
    if rp.index.get("run_id") != meta.get("run_id"):
        raise Refused(f"the export's run id {rp.index.get('run_id')!r} is not the meta's {meta.get('run_id')!r}")
    if copies is not None:
        read = sorted((meta.get("gate_results_sha256") or {}).values())
        if read != sorted(copies.values()):
            raise Refused("the run did not read exactly the recorded copies of the result files (B6): sha256 "
                          f"{read} against {sorted(copies.values())}")
    return Evaluation(summary, meta, rp)


def _evaluation(ev, what: str) -> Evaluation:
    if not isinstance(ev, Evaluation):
        raise Refused(f"{what} takes the evaluation as one run (Evaluation, load_evaluation), not "
                      f"{type(ev).__name__}")
    return ev


def _check_run(ev: Evaluation, run_id: str | None, what: str) -> dict:
    """B6: every reading is of the one confirmatory evaluation; ``run_id`` (the decisions entry's) is checked when
    given, the meta's run id must be the export's, and every result records the run id and the export's
    fingerprint."""
    have = ev.rp.index.get("run_id")
    if ev.meta.get("run_id") not in (None, have):
        raise Refused(f"{what}: the meta's run id {ev.meta.get('run_id')!r} is not the export's {have!r}")
    if run_id is not None and have != run_id:
        raise Refused(f"{what}: the export is of run {have!r}, not the confirmatory evaluation {run_id!r}")
    return {"run_id": have, "export": export_fingerprint(ev.rp)}


# B7: the export's PREREG version --------------------------------------------------------------------------------------
def frozen_command(entry: Mapping, seed_namespace: str) -> dict:
    """A chain entry's frozen ``gates.evaluate`` command for one seed namespace (its ``settings`` and
    ``gate_settings``), read from its committed settings file after checking that file's sha256 (for e15508966955…:
    the freeze record's ``settings.json``, whose sha256 PREREG section 7.2 records)."""
    p = Path(entry["settings_file"])
    if _sha_file(p) != entry["settings_sha256"]:
        raise Refused(f"{p} is not the settings file the PREREG chain records (sha256 {entry['settings_sha256']})")
    key = f"gates.evaluate --seed-namespace {seed_namespace}"
    obj = json.loads(p.read_text(encoding="utf-8"))
    if key not in obj:
        raise Refused(f"{p.name} holds no {key!r} settings")
    return obj[key]


def frozen_settings(entry: Mapping, seed_namespace: str) -> dict:
    """``frozen_command``'s evaluator settings (``EvalSettings.to_json``)."""
    return frozen_command(entry, seed_namespace)["settings"]


def check_export_version(ev: Evaluation, *, seed_namespace: str, primary: bool,
                         chain: Sequence[Mapping] = PREREG_CHAIN) -> dict:
    """B7: accept an evaluation only if the PREREG sha256 its export records is the frozen version or a later version
    in section 11's chain (``chain``), and no amendment after it in the chain changes what the evaluator computed for
    an export of this seed namespace; then ``inference.check_export`` with that sha256 and that version's frozen
    evaluator settings (confirmatory: loop records of one namespace, not an exploratory run, the primary count of
    replicates when ``primary``), and the evaluation's gate settings (its meta's ``gate_settings``) equal to that
    version's frozen ones, the freeze record holding both for each evaluator command. Refused otherwise (Claude stops
    and asks). Returns the version accepted and the settings it was checked against."""
    rp = ev.rp
    v = rp.index.get("prereg_sha256")
    pos = next((i for i, e in enumerate(chain) if e["sha256"] == v), None)
    if pos is None:
        raise Refused(f"the export records PREREG {v!r}, which is not in section 11's chain "
                      f"({[e['sha256'][:12] for e in chain]})")
    later = [e["sha256"] for e in chain[pos + 1:] if e["changes_evaluator"].get(seed_namespace, True)]
    if later:
        raise Refused(f"a later PREREG version changes what the evaluator computed for a {seed_namespace!r} export "
                      f"recorded under {v[:12]}: {[s[:12] for s in later]}")
    cmd = frozen_command(chain[pos], seed_namespace)
    try:
        inf.check_export(rp, seed_namespace=seed_namespace, primary=primary, confirmatory=True,
                         expected_settings=cmd["settings"], prereg_sha256=v)
    except ValueError as e:
        raise Refused(str(e)) from None
    gs = ev.meta.get("gate_settings")
    if gs is None or _canon(gs) != _canon(cmd["gate_settings"]):
        raise Refused(f"the evaluation's gate settings are not the frozen ones of PREREG {v[:12]} "
                      f"({'none recorded' if gs is None else 'they differ'})")
    return {"prereg_sha256": v, "chain_position": pos, "seed_namespace": seed_namespace, "primary": primary,
            "expected_settings": cmd["settings"], "gate_settings": cmd["gate_settings"]}


# B1: the designed edit sets and the inputs' completeness, before the evaluator ------------------------------------------
@dataclass
class LoopState:
    """One loop of the design grid in the confirmatory runs (``designed_edit_sets``). ``state``: "done", "not done"
    (started, not done: pending or abandoned, the decisions' word) or "not started" (pending); ``run_id``: the run
    whose copy is read (the done one, if any); ``runs``: every run it started in, with whether it is done there (an
    abandoned loop and its approved replacement share a loop id)."""
    loop_id: str
    run_id: str | None
    instance_id: str
    namespace: str
    draw: int
    n: int
    in_sample: bool
    state: str
    runs: list = field(default_factory=list)


def _strata_of(ns: Iterable[int], pooled_from: Sequence[int]) -> dict[str, Callable[[int], bool]]:
    """The evaluator's strata (``gates.evaluate.strata_masks``) as predicates on n."""
    ns = sorted(set(ns))
    out: dict[str, Callable[[int], bool]] = {f"n={n}": (lambda m, n=n: m == n) for n in ns}
    for k in pooled_from:
        if sum(n >= k for n in ns) >= 2:
            out[f"n>={k}"] = lambda m, k=k: m >= k
    out["pooled"] = lambda m: True
    return out


def designed_edit_sets(raw_root: Path, run_ids: Sequence[str], design_configs: Sequence[Path], *,
                       settings=None, sample_seed: str | None = None) -> dict:
    """B1's designed sets, from the records of the confirmatory run-id list (``run_ids``, approved replacements
    included; a run named twice is refused, as the evaluator refuses it) and the grid's run configs (the loop sample's
    design grid), as the evaluator will see them: the edits are the accepted F1 edits (``gates.is_edit`` with the
    settings' edit flag) of the done loops the settings' filter takes (``gates.common.in_scope``: the luna F1 grid by
    default), each keyed (loop_id, a), with its n; an edit is resolved as ``gates.evaluate.build_table`` resolves it:
    its record's ``label_status`` is "resolved" and its label and true gain (the settings' gain field) are recorded
    (whether they are, not their values). Per stratum of the evaluator (each n, every n >= 2,000 pooled, all n):
    ``all``, every resolved edit (the score-only gates' and the judge's designed set), and ``sample``, those of loops
    in the shared loop sample (``gates.common.loop_sample`` on the design grid: fresh-seed replay's, training CV's and
    Occam B ∈ {0, 32}'s), each with its ``gates.evaluate.edit_set_sha256`` and its loops. ``edit_keys``: every edit,
    resolved or not (what a result row must match, ``external_rows_unmatched``). ``loops``: every grid loop once
    (``LoopState``), for the decisions entry B6 asks for and B11's frame. ``settings``: the evaluator's
    (``gates.evaluate.EvalSettings``, its defaults by default); ``sample_seed``: the loop sample's seed string (the
    replay and Occam runners' ``loop_sample_seed``, by default the documented ``gates.common.LOOP_SAMPLE_SEED``)."""
    from gates import common, is_edit
    from gates import evaluate as gev
    from harness.config import LoopSpec

    s = settings or gev.EvalSettings()
    if len(set(run_ids)) != len(run_ids):
        raise Refused("a run id is named twice")
    flt = common.loop_filter(s)
    sample = common.sample_record(list(design_configs), sample_seed or common.LOOP_SAMPLE_SEED, Path(raw_root),
                                  list(run_ids), **flt)
    grid, _ = common.design_grid(list(design_configs), **flt)
    grid = list({g.loop_id: g for g in grid}.values())  # one design config per loop, or two naming the same loops
    sampled = set(sample["loops"])
    runs: dict[str, list[tuple[str, bool]]] = {}
    edits: dict[tuple[str, int], dict] = {}
    for run_id in run_ids:
        for d, spec_json, info, recs in common.iter_loops(Path(raw_root), run_id):
            spec = LoopSpec.from_json(spec_json)
            if common.scope_miss(spec, **flt) is not None:
                continue
            done = bool((info or {}).get("done"))
            runs.setdefault(spec.loop_id, []).append((run_id, done))
            if not done:
                continue
            if sum(dn for _, dn in runs[spec.loop_id]) > 1:
                raise Refused(f"loop {spec.loop_id} is done in two runs ({runs[spec.loop_id]}): the evaluator joins "
                              f"on (loop_id, a)")
            gev.check_seed_namespace(s.seed_namespace, spec.namespace, spec.loop_id)
            for r in recs:
                if is_edit(r, spec.arm, s.edit_flag):
                    gain = r.get("dT_ll") if s.gain_field == "dT_ll" else (
                        r.get("dT_full") if r.get("dT_full") is not None else r.get("dT_ll"))
                    resolved = r.get("label_status") == "resolved" and r.get("label") is not None and gain is not None
                    edits[(spec.loop_id, int(r["a"]))] = {"n": int(spec.n_val), "resolved": resolved,
                                                          "sampled": spec.loop_id in sampled}
    loops = []
    for g in sorted(grid, key=lambda g: (str(g.instance_id), g.namespace, int(g.draw), int(g.n_val), g.loop_id)):
        rs = runs.get(g.loop_id, [])
        done_in = [r for r, dn in rs if dn]
        state = "done" if done_in else "not done" if rs else "not started"
        loops.append(LoopState(g.loop_id, done_in[0] if done_in else (rs[-1][0] if rs else None), g.instance_id,
                               g.namespace, int(g.draw), int(g.n_val), g.loop_id in sampled, state,
                               [{"run_id": r, "done": dn} for r, dn in rs]))
    strata = {}
    for name, keep in _strata_of([e["n"] for e in edits.values()], s.pooled_from).items():
        all_ = sorted(k for k, e in edits.items() if e["resolved"] and keep(e["n"]))
        samp = sorted(k for k in all_ if edits[k]["sampled"])
        strata[name] = {"all": all_, "sample": samp, "loops": sorted({k[0] for k in all_}),
                        "all_sha256": gev.edit_set_sha256([k[0] for k in all_], [k[1] for k in all_]),
                        "sample_sha256": gev.edit_set_sha256([k[0] for k in samp], [k[1] for k in samp])}
    return {"run_ids": list(run_ids), "design_sha256": sample["design_sha256"], "loop_sample_seed": sample["seed"],
            "loop_sample": sorted(sampled), "loops": loops, "edit_keys": sorted(edits), "strata": strata,
            "loop_states": dict(Counter(lp.state for lp in loops))}


def result_keys(paths: Sequence[Path]) -> list[tuple[str, str, int]]:
    """The (gate, loop_id, a) of every row of the result files, read as the evaluator reads them
    (``gates.evaluate.read_results``: unknown fields refused; a row named as a score-only gate refused, as
    ``build_table`` refuses it); only the keys are used, no score, decision or cost (B1)."""
    from gates import evaluate as gev
    from gates.scores import GateSettings, gate_names

    try:
        rows = gev.read_results(list(paths))
    except gev.EvalRefused as e:
        raise Refused(str(e)) from None
    own = set(gate_names(GateSettings()))
    out = []
    for r in rows:
        if any(k not in r for k in ("gate", "loop_id", "a")):
            raise Refused("a result row without gate, loop_id and a")
        if str(r["gate"]) in own:
            raise Refused(f"a result row of {r['gate']!r}, the name of a score-only gate")
        out.append((str(r["gate"]), str(r["loop_id"]), int(r["a"])))
    return out


def check_inputs_complete(designed: dict, keys: Sequence[tuple[str, str, int]], *,
                          gates: Sequence[str] = EXTERNAL) -> dict:
    """B1's check before the evaluator: per stratum, every ranked gate the evaluator joins from result files is
    carried by exactly its designed edit set (sets, not counts): the judge by every resolved edit (``all``, so the
    export will show ``edit_set`` "all"), fresh-seed replay, training CV and Occam B ∈ {0, 32} by every resolved edit
    of the done sampled loops (``sample``, so the export's ``edit_set_sha256`` will equal its sha256); and no result
    row is left unmatched (the evaluator's ``external_rows_unmatched`` will be 0) or repeated. The score-only gates
    are computed by the evaluator on every edit (checked on the export). ``keys``: ``result_keys`` of the copies the
    evaluator will read, in every designed stratum (B6: the confirmatory evaluation runs once, when this passes).
    Raises ``Incomplete`` with every mismatch (Claude stops and asks: a unit left pending by an operational stop is
    run first, B1); returns the per-stratum table when it passes."""
    edit_keys = {tuple(k) for k in designed["edit_keys"]}
    dup = [k for k, c in Counter(keys).items() if c > 1]
    unmatched = [k for k in keys if (k[1], k[2]) not in edit_keys]
    carried: dict[str, set] = {g: set() for g in gates}
    for g, lid, a in keys:
        if g in carried:
            carried[g].add((lid, a))
    bad, table = [], {}
    if dup:
        bad.append(f"{len(dup)} result row(s) repeated, e.g. {dup[:3]}")
    if unmatched:
        bad.append(f"{len(unmatched)} result row(s) match no edit of the evaluated loops "
                   f"(external_rows_unmatched would be {len(unmatched)}), e.g. {unmatched[:3]}")
    for st, d in designed["strata"].items():
        table[st] = {}
        for g in gates:
            want = set(map(tuple, d["all"] if g in EVERY_EDIT else d["sample"]))
            have = carried[g] & set(map(tuple, d["all"]))  # the evaluator's set: resolved edits that carry the gate
            missing, extra = sorted(want - have), sorted(have - want)
            table[st][g] = {"designed": "all" if g in EVERY_EDIT else "sample", "designed_edits": len(want),
                            "carried": len(have), "missing": len(missing), "extra": len(extra)}
            if missing or extra:
                bad.append(f"{st} {g}: {len(missing)} designed edit(s) not carried (e.g. {missing[:3]}), {len(extra)} "
                           f"carried outside its designed set (e.g. {extra[:3]})")
    if bad:
        raise Incomplete("B1: the inputs are not complete: " + "; ".join(bad))
    return {"passed": True, "rows": len(keys), "strata": table}


# B1: the export's completeness ----------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Completeness:
    """A passed B1 check on one export (``check_export_complete``): the export it was made on (``export``, its
    ``export_fingerprint``), the gates found complete (``gates``) in the strata checked (``strata``)."""
    export: str
    gates: tuple[str, ...]
    strata: tuple[str, ...]
    table: dict = field(default_factory=dict, compare=False)


def check_export_complete(ev: Evaluation, designed: Mapping, *, gates: Sequence[str] = RANKED,
                          strata: Sequence[str] | None = None) -> Completeness:
    """B1's check on the export of an evaluation (``Evaluation``: its summary and export are one run), against the
    designed sets of ``designed_edit_sets`` on the confirmatory run-id list. The run read that list (its input runs);
    the export holds the designed strata, each on the designed loops; the evaluation's ``external_rows_unmatched`` (its
    summary's ``flags``) is 0; and per stratum of ``strata`` (all by default) every gate of ``gates`` is read on its
    whole designed edit set: a gate scored on every edit (the score-only gates and the judge) shows ``edit_set`` "all"
    and its ``edit_set_sha256`` is the designed set's (``all_sha256``), and a sampled gate's ``edit_set_sha256`` is
    its designed set's (``sample_sha256``); a sampled gate with an empty designed set is absent there. Raises
    ``Incomplete`` with every mismatch (Claude stops and asks); returns the ``Completeness`` the confirmatory readers
    require. Every confirmatory reader, the top 2 included, needs every stratum (B6's single evaluation; reading 2,
    approved 2026-10-29); ``strata`` narrows the check only for a descriptive reading."""
    ev = _evaluation(ev, "B1's check")
    rp, ix = ev.rp, ev.rp.index
    bad, table = [], {}
    flags = ev.summary.get("flags") or {}
    if flags.get("external_rows_unmatched") != 0:
        bad.append(f"external_rows_unmatched is {flags.get('external_rows_unmatched')!r}, not 0")
    if sorted(set(ix.get("input_runs") or [])) != sorted(set(designed["run_ids"])):
        bad.append(f"the evaluation read the runs {ix.get('input_runs')}, not the confirmatory list "
                   f"{designed['run_ids']}")
    want = {st for st, d in designed["strata"].items() if d["all"]}  # the evaluator exports a stratum with an edit
    if set(ix["strata"]) != want:
        bad.append(f"the export's strata {sorted(ix['strata'])} are not the designed {sorted(want)}")
    checked = tuple(designed["strata"]) if strata is None else tuple(strata)
    for st in checked:
        if st not in designed["strata"]:
            bad.append(f"{st}: not a designed stratum")
            continue
        d = designed["strata"][st]
        sx = ix["strata"].get(st) or {}
        if d["all"] and sorted(map(str, sx.get("loops") or [])) != sorted(d["loops"]):
            bad.append(f"{st}: the export's loops are not the designed loops")
        have = sx.get("gates", {})
        table[st] = {}
        for g in gates:
            e = have.get(g)
            if g in EVERY_EDIT:
                ok = not d["all"] if e is None else (e.get("edit_set") == "all"
                                                     and e.get("edit_set_sha256") == d["all_sha256"])
                why = None if ok else ("absent" if e is None else
                                       f"edit_set {e.get('edit_set')!r} on {e.get('n_edits')} edits, not 'all' on the "
                                       f"designed {len(d['all'])}")
            else:
                ok = not d["sample"] if e is None else e.get("edit_set_sha256") == d["sample_sha256"]
                why = None if ok else ("absent" if e is None else "edit_set_sha256 is not the designed set's")
            table[st][g] = {"complete": ok, "n_edits": None if e is None else e.get("n_edits"),
                            "edit_set": None if e is None else e.get("edit_set")}
            if not ok:
                bad.append(f"{st} {g}: {why}")
    if bad:
        raise Incomplete("B1: the export is not complete: " + "; ".join(bad))
    return Completeness(export_fingerprint(rp), tuple(gates), checked, table)


def _require_complete(rp, completeness: Completeness | None, gates: Sequence[str], strata: Sequence[str],
                      what: str) -> None:
    """A confirmatory reading needs B1's passed check on this export, covering the gates and strata it reads."""
    if not isinstance(completeness, Completeness) or completeness.export != export_fingerprint(rp):
        raise Incomplete(f"{what} needs B1's passed check on this export (check_export_complete)")
    missing = [g for g in gates if g not in completeness.gates]
    lacking = [st for st in strata if st not in completeness.strata]
    if missing or lacking:
        raise Incomplete(f"{what} needs every gate it reads complete; B1's check did not cover gates {missing} or "
                         f"strata {lacking}")


def _gate_entry(rp, stratum: str, gate: str, what: str) -> dict:
    """The export's entry for a gate in a stratum; a gate the stratum does not hold is refused, never read as
    undefined (B2, B3)."""
    st = rp.index["strata"].get(stratum)
    if st is None:
        raise Refused(f"{what}: the export holds no stratum {stratum!r}")
    if gate not in st["gates"]:
        raise Refused(f"{what}: {gate} is not in {stratum} of the export (not computed): not undefined, refused "
                      f"(B1's route decides)")
    return st["gates"][gate]


def _reps(rp, stratum: str, gate: str, metric: str = "matched_dfpr") -> np.ndarray:
    """A gate's replicates of a metric (length B; NaN undefined), refused when the export lacks them or holds an
    infinite value (an export writes undefined values as NaN, ``gates.evaluate.Replicates._put``)."""
    try:
        r = np.asarray(rp.reps(stratum, gate, metric), np.float64)
    except KeyError:
        raise Refused(f"the export has no replicates of {gate} {metric} in {stratum}") from None
    if r.shape != (int(rp.index["B"]),) or np.isinf(r).any():
        raise Refused(f"{gate} {metric} in {stratum}: not B finite-or-NaN replicates")
    return r


# 1. H3's best gate ----------------------------------------------------------------------------------------------------
# The bootstrap side's strata: (H3_CANDIDATES key, role, claim, test). Members 5 and 6 re-select among the pooled
# stratum's candidates, every ranked gate but the reference (section 3.1's table).
H3_STRATA = {
    "n=200": ("n=200", inf.PRIMARY, inf.at_least(0.05), "primary contrast 3, n = 200"),
    "n>=2000": ("n>=2000", inf.PRIMARY, inf.at_most(0.05), "primary contrast 3, n >= 2,000"),
    "n=2000": ("n>=2000", inf.SECONDARY, inf.at_most(0.05), "secondary member 5"),
    "n=20000": ("n>=2000", inf.SECONDARY, inf.at_most(0.05), "secondary member 6"),
}


def select_best(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column by column of a (candidates, B) array of rounded matched_dfpr values in the candidates' order: the lowest
    defined value and its candidate's index; a NaN candidate is skipped in that column, a tie goes to the earlier
    candidate (section 7.2's order), and a column with every candidate NaN is undefined (NaN, index -1). An infinite
    value is refused (``_reps`` refuses it before)."""
    v = np.asarray(values, np.float64)
    if np.isinf(v).any():
        raise Refused("an infinite matched_dfpr value")
    filled = np.where(np.isnan(v), np.inf, v)
    idx = np.argmin(filled, axis=0)  # the first minimum: the earlier candidate on a tie
    best = filled[idx, np.arange(v.shape[1])]
    undefined = np.isnan(v).all(axis=0)
    return np.where(undefined, np.nan, best), np.where(undefined, -1, idx)


def h3_bootstrap(ev: Evaluation, stratum: str, *, completeness: Completeness, run_id: str | None = None) -> dict:
    """H3's bootstrap side in one stratum (primary contrast 3 at "n=200" and "n>=2000"; members 5 and 6 at "n=2000"
    and "n=20000"; PREREG sections 3.1, 7.5; B3, B4, B6, B7). On the confirmatory SCM evaluation, after B7's version
    check (with the primary count of replicates, since section 3.1 takes members 5-7 from the 20,000-replicate export
    too) and B1's passed check (every H3 statistic needs all ten ranked gates complete, B1: in every stratum of the
    export, as for the top 2):
    - the candidates are section 3.1's full set (``mixed_model.H3_CANDIDATES``); one the stratum's export does not
      hold is refused (B3), never treated as undefined;
    - each candidate's ``matched_dfpr`` point and replicates (``Replicates.point`` and ``Replicates.reps``) are
      rounded (B4), then in every replicate the candidate with the lowest value is selected, a candidate undefined
      there skipped, a tie to the earlier gate in section 7.2's order, and a replicate where every candidate is
      undefined is undefined (it counts against the claim); the same rule on the points gives the point;
    - the statistic is θ = −matched_dfpr of the selected gate (FPR_k1 − FPR_gate), rounded (B4) in every replicate
      and at the point before the p-value and interval check: at least 0.05 at n = 200, at most 0.05 at n >= 2,000
      and in members 5 and 6 (``inference.Boot``, undefined replicates against the claim).
    The candidates' replicate values are rounded before they are compared within a replicate, under B4's first
    sentence ("every value compared with another value"); rounding is monotone, so this decides only which of two
    candidates within 1e-12 of each other is reported as selected, never θ. ``run_id``: the confirmatory evaluation's
    (B6), checked when given; the result records the export's run id and fingerprint."""
    if stratum not in H3_STRATA:
        raise Refused(f"H3's bootstrap strata are {tuple(H3_STRATA)}, not {stratum!r}")
    key, role, claim, label = H3_STRATA[stratum]
    ev = _evaluation(ev, f"H3 ({label})")
    rp = ev.rp
    run = _check_run(ev, run_id, f"H3 ({label})")
    version = check_export_version(ev, seed_namespace="scm", primary=True)
    _require_complete(rp, completeness, RANKED, list(rp.index["strata"]), f"H3 ({label})")
    cands = mm.H3_CANDIDATES[key]
    for g in cands:
        _gate_entry(rp, stratum, g, f"H3 ({label})")
    B = int(rp.index["B"])
    reps = np.vstack([r12(_reps(rp, stratum, g)) for g in cands])
    pts = np.array([[np.nan if not _defined(p) else r12(p)] for p in
                     (rp.point(stratum, g, "matched_dfpr") for g in cands)], np.float64)
    best_b, idx_b = select_best(reps)
    best_p, idx_p = select_best(pts)
    theta_b = r12(-best_b) + 0.0  # + 0.0: no −0.0
    point = None if np.isnan(best_p[0]) else r12(-best_p[0]) + 0.0
    chosen = None if idx_p[0] < 0 else cands[int(idx_p[0])]
    ties = [] if chosen is None else [g for g, p in zip(cands, pts[:, 0]) if p == pts[int(idx_p[0]), 0]]
    evidence = inf.Boot(point, theta_b, undefined="against")
    picks = Counter(cands[int(i)] for i in idx_b if i >= 0)
    return {"role": role, "test": label, "stratum": stratum, "claim": claim, "evidence": evidence,
            "candidates": list(cands), "points": {g: (None if np.isnan(p) else float(p)) for g, p in
                                                  zip(cands, pts[:, 0])},
            "chosen_at_point": chosen, "ties_at_point": ties,
            "selected_share": {g: picks.get(g, 0) / B for g in cands}, "undefined": int(np.isnan(theta_b).sum()),
            "undefined_share": float(np.isnan(theta_b).mean()), "B": B, "version": version, **run}


def _check_points(rp, stratum: str, gate: str, entry: Mapping, p: Mapping) -> None:
    """The per-edit points are the export's for this gate and stratum: the same edit set (``edit_set_sha256``), edit
    count and loop count, and each edit's loop under the instance and draw the export records for it."""
    if p.get("edit_set_sha256") != entry.get("edit_set_sha256"):
        raise Refused(f"{stratum}: {gate}'s per-edit points are not on the export's edits (edit_set_sha256 "
                      f"{p.get('edit_set_sha256')!r} against {entry.get('edit_set_sha256')!r}): not the same inputs")
    loops = [str(x) for x in p["loop"]]
    if len(loops) != entry.get("n_edits") or len(set(loops)) != entry.get("n_loops"):
        raise Refused(f"{stratum}: {gate}'s per-edit points hold {len(loops)} edits of {len(set(loops))} loops, not "
                      f"the export's {entry.get('n_edits')} of {entry.get('n_loops')}")
    st = rp.index["strata"][stratum]
    cell = {str(lo): (str(i), d) for lo, i, d in zip(st["loops"], st["instances"], st["draws"])}
    for lo, i, d in zip(loops, p["instance"], p["draw"]):
        d = None if d is None else int(d)
        if cell.get(lo) != (str(i), d):
            raise Refused(f"{stratum}: {gate}'s point for loop {lo} is under (instance, draw) ({i}, {d}), not the "
                          f"export's {cell.get(lo)}")


def h3_mixed(ev: Evaluation, stratum: str, points: Mapping[str, dict] | Callable[[str], dict], *,
             completeness: Completeness, reml: bool = True, run_id: str | None = None) -> dict:
    """H3's mixed-model side in one primary stratum ("n=200" or "n>=2000"; B3, B4, B6, B7): the candidates'
    ``matched_dfpr`` points from the same confirmatory export as the bootstrap side (``Replicates.point``; a candidate
    the export does not hold is refused, B3), rounded (B4), handed to the frozen ``mixed_model.h3_best_gate_contrast``
    with the per-edit points of ``gates.evaluate.matched_points`` on the same inputs (``points``; the chosen gate's
    points must be the export's for that gate and stratum, ``_check_points``, else refused). The Wald evidence is
    re-oriented to θ = −(gate − k = 1) with its multiplicity kept (the frozen docstring's
    ``dataclasses.replace(ev, point=-ev.point)``), judged on the same claim as the bootstrap side (at least 0.05 at
    n = 200, at most 0.05 at n >= 2,000); a failed fit (``MixedFailed``) and the not-testable case (``NotTestable``)
    pass through. The Wald test keeps the frozen code's comparisons (B4). Like the bootstrap side, it needs B1's
    passed check in every stratum of the export."""
    if stratum not in mm.H3_CANDIDATES:
        raise Refused(f"H3's mixed-model strata are {tuple(mm.H3_CANDIDATES)}, not {stratum!r}")
    _, role, claim, label = H3_STRATA[stratum]
    ev = _evaluation(ev, f"H3's mixed-model side ({label})")
    rp = ev.rp
    run = _check_run(ev, run_id, f"H3's mixed-model side ({label})")
    version = check_export_version(ev, seed_namespace="scm", primary=True)
    _require_complete(rp, completeness, RANKED, list(rp.index["strata"]), f"H3's mixed-model side ({label})")
    cands = mm.H3_CANDIDATES[stratum]
    entries = {g: _gate_entry(rp, stratum, g, f"H3's mixed-model side ({label})") for g in cands}
    dfpr = {g: (r12(p) if _defined(p) else None) for g, p in
            ((g, rp.point(stratum, g, "matched_dfpr")) for g in cands)}

    def chosen_points(g: str) -> dict:
        p = points(g) if callable(points) else points.get(g)
        if p is None:
            raise Refused(f"{stratum}: no per-edit points for {g}")
        _check_points(rp, stratum, g, entries[g], p)
        return p

    try:
        out = mm.h3_best_gate_contrast(stratum, dfpr, chosen_points, reml=reml)
    except ValueError as e:
        if isinstance(e, Refused):
            raise
        raise Refused(str(e)) from None
    evidence = out["evidence"]
    if isinstance(evidence, inf.Wald):
        evidence = dataclasses.replace(evidence, point=-evidence.point + 0.0)
    return {**out, "role": role, "test": label, "claim": claim, "evidence": evidence, "candidate_points": dfpr,
            "orientation": "theta = -(gate - effect_size_k1) = FPR_k1 - FPR_gate", "version": version, **run}


def occam_member7(ev: Evaluation, *, completeness: Completeness, run_id: str | None = None) -> dict:
    """Member 7 (H3's Occam statement), the frozen ``inference.occam_from_export`` with B7's arguments (the PREREG
    sha256 the export records and that version's frozen settings) after B7's checks and B1's passed check in every
    stratum it reads (member 7 is an H3 statistic, B1). Its TOST keeps the frozen code's comparisons (B4)."""
    ev = _evaluation(ev, "member 7")
    rp = ev.rp
    run = _check_run(ev, run_id, "member 7")
    version = check_export_version(ev, seed_namespace="scm", primary=True)
    _require_complete(rp, completeness, RANKED, [st for st in rp.strata() if st == "pooled" or st.startswith("n=")],
                      "member 7")
    try:
        out = inf.occam_from_export(rp, expected_settings=version["expected_settings"],
                                    prereg_sha256=version["prereg_sha256"])
    except (ValueError, KeyError) as e:
        raise Refused(f"member 7: {e}") from None
    return {**out, "version": version, **run}


# 2. τ and H4's gate ---------------------------------------------------------------------------------------------------
def tau_gates(rp_scm, rp_real, *, not_complete: Sequence[str] = ()) -> dict:
    """Which of τ's six gates (effect-size k = 1, split-validation, Thresholdout, REUSE as reuse_sign, Bonferroni as
    bonferroni_mcnemar, the LLM judge; section 3.1) are τ's gates: those scored on every accepted edit on both sides
    (``edit_set`` "all" in every stratum of both exports; B1, section 3.1, "every accepted edit" of each side's
    grid). A gate absent from a stratum of either export is refused, never read as "not scored on every edit", unless
    it is one of ``not_complete``, the gates a dated decision leaves not complete after B1's stop and ask (B1's route);
    such a gate, absent or scored on part of the edits, is not one of τ's gates."""
    out, why = [], {}
    for g in TAU_GATES:
        short = []
        for side, rp in (("scm", rp_scm), ("real", rp_real)):
            for st in rp.index["strata"]:
                e = rp.index["strata"][st]["gates"].get(g)
                if e is None and g not in not_complete:
                    raise Refused(f"tau: {g} is not in {st} of the {side} export (not computed): refused, unless a "
                                  f"dated decision names it (not_complete)")
                if e is None or e.get("edit_set") != "all":
                    short.append(f"{side} {st}")
        if short:
            why[g] = f"not scored on every accepted edit in {', '.join(short)}"
        else:
            out.append(g)
    return {"gates": out, "left_out": why}


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall's τ-b, ``scipy.stats.kendalltau(x, y, variant='b')`` (B4), NaN where it has no value (a ranking all
    tied); scipy's warning on a constant input is silenced, the NaN is the result."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(stats.kendalltau(x, y, variant="b").statistic)


def tau(ev_scm: Evaluation, ev_real: Evaluation, *, completeness: Mapping[str, Completeness],
        not_complete: Sequence[str] = (), run_ids: Mapping[str, str] | None = None) -> dict:
    """H4's τ (primary contrast 4; sections 3.1, 7.5; B1, B2, B4, B6, B7), judged on the bootstrap alone: Kendall's τ-b
    between the gates' ``matched_dfpr`` on Bottomless and on Bottomless-real, at n = 200 and at n = 2,000, and their
    mean, claim at least 0.5.
    - Both evaluations pass B7's checks (their own seed namespaces, the primary count of replicates) and B1's passed
      check on each side (``completeness["scm"]``, ``completeness["real"]``), covering τ's six gates in every stratum,
      but the gates of ``not_complete``: those a dated decision leaves not complete after B1's stop and ask (B1's
      route), to which section 3.1's rule then applies (``tau_gates``). Replicate b of the SCM export is paired with
      replicate b of the real one, each read on its first B replicates, B the smaller count.
    - If fewer than six are τ's gates, τ is not testable (``inference.NotTestable``, p = 1, section 3.1); likewise when
      any of the six has an undefined point in either stratum on either side ("fewer than 6 with a defined point in
      both strata on both sides"), or when τ-b has no value on the full sample (a ranking all tied: no full-sample
      point, section 3.1's rule for a test that cannot be computed).
    - Each gate's point and replicates are rounded before τ-b (B4); τ-b is ``kendall_tau_b`` on the rounded vectors;
      a replicate is undefined, and counts against the claim, when any of the six is NaN on either side in either
      stratum or τ-b has no value there; τ's per-replicate mean over the two strata and its point are rounded (B4).
    The result records each side's run id and export fingerprint (``h4_gate`` checks the SCM one against the top 2's).
    """
    ev_scm, ev_real = _evaluation(ev_scm, "tau (SCM side)"), _evaluation(ev_real, "tau (real side)")
    rp_scm, rp_real = ev_scm.rp, ev_real.rp
    runs = {side: _check_run(e, (run_ids or {}).get(side), f"tau ({side} side)")
            for side, e in (("scm", ev_scm), ("real", ev_real))}
    v_scm = check_export_version(ev_scm, seed_namespace="scm", primary=True)
    v_real = check_export_version(ev_real, seed_namespace="real", primary=True)
    need = [g for g in TAU_GATES if g not in not_complete]
    for side, rp in (("scm", rp_scm), ("real", rp_real)):
        _require_complete(rp, (completeness or {}).get(side), need, list(rp.index["strata"]), f"tau ({side} side)")
    mem = tau_gates(rp_scm, rp_real, not_complete=not_complete)
    B = min(int(rp_scm.index["B"]), int(rp_real.index["B"]))
    out = {"role": inf.PRIMARY, "test": "H4's tau (bootstrap only)", "claim": inf.at_least(0.5),
           "gates": list(TAU_GATES), "tau_gates": mem["gates"], "left_out": mem["left_out"],
           "not_complete": list(not_complete), "B": B, "version": {"scm": v_scm, "real": v_real},
           "run_id": {s: r["run_id"] for s, r in runs.items()}, "export": {s: r["export"] for s, r in runs.items()},
           "per_stratum": None, "reps": None, "undefined": None, "undefined_share": None}
    if len(mem["gates"]) < len(TAU_GATES):
        why = f"tau has fewer than 6 gates scored on every accepted edit on both sides ({mem['left_out']})"
        return {**out, "evidence": inf.NotTestable(why), "undefined_reason": why}
    pts, reps = {}, {}
    for side, rp in (("scm", rp_scm), ("real", rp_real)):
        for st in TWO_STRATA:
            for g in TAU_GATES:
                _gate_entry(rp, st, g, f"tau ({side} side)")
            pts[side, st] = [rp.point(st, g, "matched_dfpr") for g in TAU_GATES]
            reps[side, st] = np.vstack([r12(_reps(rp, st, g)[:B]) for g in TAU_GATES])
    undefined_pts = [f"{g} ({side} {st})" for (side, st), p in pts.items() for g, x in zip(TAU_GATES, p)
                     if not _defined(x)]
    per_stratum, point = {}, None
    if not undefined_pts:
        per_stratum = {st: kendall_tau_b(r12(np.array(pts["scm", st], np.float64)),
                                         r12(np.array(pts["real", st], np.float64))) for st in TWO_STRATA}
        if all(math.isfinite(t) for t in per_stratum.values()):
            point = r12(sum(per_stratum.values()) / len(TWO_STRATA)) + 0.0
    b_tau = np.full((len(TWO_STRATA), B), np.nan)
    for j, st in enumerate(TWO_STRATA):
        xs, ys = reps["scm", st], reps["real", st]
        ok = ~(np.isnan(xs).any(axis=0) | np.isnan(ys).any(axis=0))
        for b in np.flatnonzero(ok):
            b_tau[j, b] = kendall_tau_b(xs[:, b], ys[:, b])
    theta = r12(b_tau.mean(axis=0)) + 0.0  # NaN propagates: a replicate undefined in either stratum is undefined
    if undefined_pts:
        why = f"fewer than 6 gates with a defined point in both strata on both sides: {undefined_pts}"
        evidence: inf.Evidence = inf.NotTestable(why)
    elif point is None:
        # the side(s) and stratum whose rounded points are all equal (reading 4, approved 2026-10-29: named)
        tied = [f"{side} {st}" for st in TWO_STRATA for side in ("scm", "real")
                if len(set(r12(np.array(pts[side, st], np.float64)).tolist())) == 1]
        why = f"tau-b has no value on the full sample (a ranking all tied in {', '.join(tied)}): {per_stratum}"
        evidence = inf.NotTestable(why)
        out["tied_rankings"] = tied
    else:
        why, evidence = None, inf.Boot(point, theta, undefined="against")
    return {**out, "evidence": evidence, "undefined_reason": why, "per_stratum": per_stratum, "reps": theta,
            "undefined": int(np.isnan(theta).sum()), "undefined_share": float(np.isnan(theta).mean())}


def h4_gate(top2_result: Mapping, tau_result: Mapping) -> dict:
    """H4's gate (section 7.5; B1, B2, B6): taken from the committed top-2 order of the confirmatory SCM evaluation
    (``top2``'s result; the ranking is not recomputed), which must be the export τ's SCM side read, the
    highest-ranked candidate (the lowest rank) among τ's gates (``tau_gates``: scored on every accepted edit on both
    sides). A candidate that is not ranked is never H4's gate (B2). If none of τ's gates is ranked, H4's cut has no
    gate and is not testable (p = 1, section 3.1): ``gate`` None with ``evidence`` ``inference.NotTestable``."""
    if top2_result.get("export") != (tau_result.get("export") or {}).get("scm"):
        raise Refused("the top-2 order and tau's SCM side are not of one export (B6)")
    members = set(tau_result["tau_gates"])
    ranked = [r for r in top2_result["order"] if r.get("rank") is not None and r["gate"] in members]
    if ranked:
        row = min(ranked, key=lambda r: r["rank"])
        return {"gate": row["gate"], "rank": row["rank"], "evidence": None}
    why = "H4's cut has no gate: none of tau's gates is ranked"
    return {"gate": None, "rank": None, "evidence": inf.NotTestable(why), "why": why}


def h4_cut(ev_real: Evaluation, gate: str | None, counts: dict, multiplicities: np.ndarray | None = None, *,
           completeness: Completeness, not_complete: Sequence[str] = (), run_id: str | None = None) -> dict:
    """H4's FPR cut through the frozen ``inference.h4_cut_from_export``, with B7's arguments (the PREREG sha256 the
    real export records and that version's frozen settings) after B7's checks and B1's passed check on the real side
    (τ's six gates, but ``not_complete``, in every stratum; B1); with no H4 gate (``h4_gate``), not testable (p = 1).
    The cut keeps the frozen code's comparisons (B4)."""
    ev_real = _evaluation(ev_real, "H4's cut")
    rp = ev_real.rp
    run = _check_run(ev_real, run_id, "H4's cut")
    version = check_export_version(ev_real, seed_namespace="real", primary=True)
    _require_complete(rp, completeness, [g for g in TAU_GATES if g not in not_complete], list(rp.index["strata"]),
                      "H4's cut")
    if gate is None:
        return {"role": inf.PRIMARY, "claim": inf.H4_CUT, "cut": inf.NotTestable("H4's cut has no gate"),
                "version": version, **run}
    try:
        out = inf.h4_cut_from_export(rp, gate, counts, multiplicities,
                                     expected_settings=version["expected_settings"],
                                     prereg_sha256=version["prereg_sha256"])
    except ValueError as e:
        raise Refused(f"H4's cut: {e}") from None
    return {**out, "version": version, **run}


# 3. the top-2 ranking --------------------------------------------------------------------------------------------------
# The levels of the top-2 rule (section 7.5, Claude's choices there): the rank statistic, then the tie-breaks; each
# (name, the summary's key, lower is better)
TOP2_LEVELS = (("rank_statistic", "matched_dfpr", True), ("auc", "auc", False), ("extra_usd", "extra_usd", True),
               ("extra_cpu_seconds", "extra_cpu_seconds", True))
ORDER_LEVEL = "section 7.2's order"


def _check_summary_matches(rp, summary: Mapping, gates: Sequence[str], strata: Sequence[str]) -> None:
    """The summary and the export are the same evaluator run (B5: the costs come from the summary of the same run as
    the rank statistic): each gate's matched_dfpr and AUC points and its edit count agree exactly, and so does the
    joint draw's seed string."""
    if summary.get("bootstrap_seed") != (rp.index.get("seed") or {}).get("string"):
        raise Refused("the summary's bootstrap seed is not the export's: not the same evaluator run")
    for st in strata:
        sg = ((summary.get("strata") or {}).get(st) or {}).get("gates") or {}
        for g in gates:
            if g not in sg:
                raise Refused(f"the summary has no {g} in {st}: not the export's run")
            for m in ("matched_dfpr", "auc"):
                a, b = rp.point(st, g, m), sg[g].get(m)
                if a != b:
                    raise Refused(f"the summary's {g} {m} in {st} ({b!r}) is not the export's ({a!r}): not the same "
                                  f"evaluator run")
            if sg[g].get("n_edits") != rp.index["strata"][st]["gates"][g].get("n_edits"):
                raise Refused(f"the summary's {g} edit count in {st} is not the export's: not the same evaluator run")


def _top2_order(values: Mapping, ranked: Sequence[str]) -> tuple[list, list]:
    """The ranked gates in order: (gate, the level that separates it from the next) and the levels skipped per group.
    A level's "tied gates" (B2, B5) are the gates still tied when it is reached (Claude's reading under section 11,
    approved 2026-10-29)."""
    pos = {g: i for i, g in enumerate(RANKED)}
    skipped: list[dict] = []

    def order_group(gates: list[str], level: int) -> list[tuple[str, str | None]]:
        if len(gates) == 1:
            return [(gates[0], None)]
        if level == len(TOP2_LEVELS):
            gs = sorted(gates, key=pos.get)
            return [(g, ORDER_LEVEL) for g in gs[:-1]] + [(gs[-1], None)]
        name, _, lower = TOP2_LEVELS[level]
        vals = {g: values[g][name]["mean"] for g in gates}
        if any(v is None for v in vals.values()):
            skipped.append({"gates": list(gates), "level": name, "undefined": [g for g in gates if vals[g] is None]})
            return order_group(gates, level + 1)
        distinct = sorted(set(vals.values()), reverse=not lower)
        out: list[tuple[str, str | None]] = []
        for i, v in enumerate(distinct):
            sub_order = order_group([g for g in gates if vals[g] == v], level + 1)
            if i < len(distinct) - 1:
                sub_order[-1] = (sub_order[-1][0], name)
            out += sub_order
        return out

    seq = order_group(sorted(ranked, key=pos.get), 0) if ranked else []
    return seq, skipped


def top2(ev: Evaluation, *, completeness: Completeness, run_id: str | None = None) -> dict:
    """The top-2 rule (section 7.5; B1, B2, B4, B5, B6, B7), on the confirmatory SCM evaluation (``Evaluation``: its
    export and summary are one run), after B7's checks (the primary count of replicates) and B1's passed check in
    every stratum of the export, n = 20,000 included: the top 2 is read only from B6's single confirmatory evaluation,
    which runs once every stratum is complete (P1 sets the earliest time, not a trigger; reading 2, approved
    2026-10-29). The full order of the ten candidates (the ranked gates; greedy is not one).
    - **Ranked** only when the candidate's ``matched_dfpr`` point is defined in both n = 200 and n = 2,000 (B2); one
      undefined in either is reported as not ranked, with that stratum, after the ranked ones in section 7.2's order,
      and is never rank 1 or 2 or H4's gate. A candidate absent from either stratum's export is refused (B2).
    - **The rank statistic**: the unweighted mean of the two strata's ``matched_dfpr`` points, then rounded (B4); lower
      ranks first.
    - **Ties** (exact equality of rounded values, B4) go, level by level, to the higher mean AUC, the lower mean extra
      dollars per decision, the lower mean extra CPU seconds per decision (each the unweighted mean over the two
      strata, then rounded), then the earlier gate in section 7.2's order. The costs are the per-stratum cost means of
      this run's summary (B5); a score-only gate's null CPU seconds count as 0 (B5). A level at which any of "the tied
      gates" has an undefined value in either stratum does not decide between them, and the next level decides (B2,
      B5). "The tied gates" are the gates still tied when the level is reached (Claude's reading under section 11,
      approved 2026-10-29).
    - **Fewer than 2 ranked**: ``top2`` is None and Claude stops and asks before any online loop (B2).
    - **A paid gate in the top 2** (the judge or Occam, B = 0 or 32): its online cost is not in M3's plan, and a paid
      run that could pass a cap stops and asks (section 7.5): listed in ``paid_in_top2``.
    Returns ``order`` (ten rows: gate, rank or None, the values at each level, why not ranked, and for each ranked gate
    the level that separated it from the next), ``top2`` (ranks 1 and 2, or None), ``stop_and_ask`` (the reasons, or
    None), the levels skipped per tie group, and the evaluation's run id and export fingerprint (``h4_gate`` reads
    them)."""
    ev = _evaluation(ev, "the top 2")
    rp, summary = ev.rp, ev.summary
    run = _check_run(ev, run_id, "the top 2")
    version = check_export_version(ev, seed_namespace="scm", primary=True)
    _require_complete(rp, completeness, RANKED, list(rp.index["strata"]), "the top 2")
    for st in TWO_STRATA:
        for g in RANKED:
            _gate_entry(rp, st, g, "the top 2")
    _check_summary_matches(rp, summary, RANKED, TWO_STRATA)

    def per_stratum(g: str, key: str) -> list[float | None]:
        out = []
        for st in TWO_STRATA:
            if key in ("matched_dfpr", "auc"):
                v = rp.point(st, g, key)
            else:
                v = (summary["strata"][st]["gates"][g].get("cost") or {}).get(key)
                if v is None and key == "extra_cpu_seconds" and g in SCORE_ONLY:
                    v = 0.0  # B5: a score-only gate adds no fit or call
            out.append(v if _defined(v) else None)
        return out

    values = {}
    for g in RANKED:
        values[g] = {}
        for name, key, _ in TOP2_LEVELS:
            vs = per_stratum(g, key)
            values[g][name] = {"per_stratum": dict(zip(TWO_STRATA, vs)),
                               "mean": None if any(v is None for v in vs) else r12(sum(vs) / len(vs))}
    ranked = [g for g in RANKED if values[g]["rank_statistic"]["mean"] is not None]
    seq, skipped = _top2_order(values, ranked)
    order = [{"gate": g, "rank": i + 1, "ranked": True, "separated_from_next_by": by, "not_ranked_strata": [],
              **values[g]} for i, (g, by) in enumerate(seq)]
    for g in RANKED:
        if g not in ranked:
            und = [st for st, v in values[g]["rank_statistic"]["per_stratum"].items() if v is None]
            order.append({"gate": g, "rank": None, "ranked": False, "separated_from_next_by": None,
                          "not_ranked_strata": und, **values[g]})
    stop = []
    if len(ranked) < 2:
        stop.append("fewer than 2 candidates are ranked: Claude stops and asks before any online loop (B2)")
    top = None if stop else [r["gate"] for r in order[:2]]
    return {"order": order, "top2": top, "ranked": len(ranked), "skipped_levels": skipped,
            "stop_and_ask": stop or None, "paid_in_top2": [g for g in (top or []) if g in PAID],
            "strata": list(TWO_STRATA), "version": version, **run}


def _render_top2(res: Mapping, inputs: Mapping) -> str:
    def f(x, d=6):
        return "n/a" if x is None else f"{x:.{d}f}"

    L = ["# The top-2 ranking (G2; PREREG section 7.5, amendments B1-B7)", "",
         f"- Evaluation `{res['run_id']}` (export `{res['export'][:16]}…`), PREREG `{res['version']['prereg_sha256']}`.",
         f"- Top 2: {', '.join(f'`{g}`' for g in res['top2']) if res['top2'] else '**none: stop and ask**'}.",
         *(f"- **Stop and ask:** {s}" for s in res["stop_and_ask"] or []),
         *([f"- Paid gate(s) in the top 2 (section 7.5: a paid run that could pass a cap stops and asks): "
            f"{', '.join(res['paid_in_top2'])}."] if res["paid_in_top2"] else []),
         f"- Inputs: {json.dumps(inputs, sort_keys=True)}.", "",
         "| Rank | Gate | Mean matched_dfpr | Mean AUC | Mean $ / decision | Mean CPU s / decision | Separated from "
         "the next by | Not ranked in |", "|---:|---|---:|---:|---:|---:|---|---|"]
    for r in res["order"]:
        L.append(f"| {r['rank'] if r['rank'] is not None else '-'} | `{r['gate']}` | {f(r['rank_statistic']['mean'])} | "
                 f"{f(r['auc']['mean'], 4)} | {f(r['extra_usd']['mean'], 4)} | {f(r['extra_cpu_seconds']['mean'], 1)} "
                 f"| {r['separated_from_next_by'] or ''} | {', '.join(r['not_ranked_strata'])} |")
    L += ["", "Point estimates decide the ranks (section 7.5). Interim at G2 (section 3.1): this order decides which "
          "gates run online; it decides no claim."]
    return LF.join(L) + LF


def write_top2(out: Path, res: Mapping, *, inputs: Mapping, command: str, started: str) -> dict:
    """``top2.json`` (the full order, B6's committed record), ``summary.md`` and ``meta.json`` in ``out``, which must not
    exist. Nothing in them is a value the readings do not already hold."""
    from gates.common import git_info
    from harness.runner import scrub_all

    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    body = {k: res[k] for k in ("order", "top2", "ranked", "skipped_levels", "stop_and_ask", "paid_in_top2", "strata",
                                "run_id", "export")}
    body["prereg_sha256"] = res["version"]["prereg_sha256"]
    (out / "top2.json").write_text(json.dumps(scrub_all(body), indent=1, sort_keys=True) + LF, encoding="utf-8",
                                   newline=LF)
    (out / "summary.md").write_text(_render_top2(res, scrub_all(dict(inputs))), encoding="utf-8", newline=LF)
    g = git_info()
    meta = {"experiment": "gates-top2", "run_id": out.name, "script": SCRIPT, "command": command,
            "script_sha256": _sha_file(REPO / SCRIPT), "git_commit": g.get("git_commit"),
            "git_dirty": g.get("git_dirty_tracked"), "git_untracked_code": g.get("git_untracked_code"),
            "prereg_version": res["version"]["prereg_sha256"], "inputs": scrub_all(dict(inputs)),
            "evaluation_run_id": res["run_id"], "export_fingerprint": res["export"], "started_utc": started,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "stop and ask" if res["stop_and_ask"] else "done", "tokens": 0, "cost_usd": 0.0,
            "outputs_sha256": {n: _sha_file(out / n) for n in ("top2.json", "summary.md")}}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + LF, encoding="utf-8", newline=LF)
    return meta


# 4. the clock-reading count ---------------------------------------------------------------------------------------------
# PREREG section 7.4's scan (Claude's reading there): a case-sensitive regular expression on the raw text of the
# executed train.py, comments and strings included, no resolution of imports; row 21's five names, no _ns variants.
# Python's default (Unicode) \b (Claude's reading: section 7.4 does not say ASCII or Unicode; on ASCII code the two
# agree). Like row 21's count it is a lower bound: besides names built at run time, it misses spellings Python reads as
# the same name (``time . time()``, a line break inside the name, full-width letters), and it counts the words in
# comments and strings (e.g. "monotonic").
CLOCK_RE = re.compile(r"\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b")


def reads_clock(text: str) -> bool:
    """Whether a train.py's text matches section 7.4's scan (``CLOCK_RE``)."""
    return CLOCK_RE.search(text) is not None


def executed_text(loop_dir: Path, spec: Mapping, rec: Mapping) -> str | None:
    """The text B8's count scans for one attempt: None for a reply failure (status "failed" at stage "reply": the
    harness writes no train.py for it); else its own executed train.py, the recorded train.py with the harness
    epilogue when the spec has one, as the sandbox ran it, checked against the record's ``executed_sha256``
    (``gates.common.CodeRef.executed_text``: the starter's index 0 is its exact text). A host-evaluated control's
    attempt records no executed text, so it is scanned on its recorded train.py, checked against its
    ``proposal_sha256``. Any other record without code, a reply failure with code, or a record without an
    ``executed_sha256`` in a loop that is not host-evaluated, is refused."""
    from gates.common import CodeRef, EditDamaged

    reply_failure = rec.get("status") == "failed" and rec.get("failure_stage") == "reply"
    if not rec.get("code_path"):
        if reply_failure:
            return None
        raise Refused(f"{Path(loop_dir).name} a{rec['a']}: no code, and not a reply failure")
    if reply_failure:
        raise Refused(f"{Path(loop_dir).name} a{rec['a']}: a reply failure that records code")
    path = Path(loop_dir) / rec["code_path"]
    if rec.get("executed_sha256"):
        try:
            return CodeRef(int(rec["a"]), rec["proposer_kind"], path, rec["executed_sha256"], None,
                           None).executed_text(bool(spec["epilogue"]))
        except EditDamaged as e:
            raise Refused(str(e)) from None
    if (spec.get("proposer") or {}).get("eval_mode") != "host":
        raise Refused(f"{Path(loop_dir).name} a{rec['a']}: code without executed_sha256 in a loop that is not "
                      f"host-evaluated")
    text = path.read_text(encoding="utf-8")
    if rec.get("proposal_sha256") and hashlib.sha256(text.encode("utf-8")).hexdigest() != rec["proposal_sha256"]:
        raise Refused(f"{path}: the recorded train.py does not match its record's proposal_sha256")
    return text


def arm_of_spec(spec: Mapping) -> str:
    """A loop's arm as the estimators group it (``inference.arm_of``: arm, disclosure, the loop's K and proposer)."""
    return inf.arm_of({"arm": spec.get("arm"), "disclosure": spec.get("disclosure"), "loop_K": spec.get("K"),
                       "proposer_label": (spec.get("proposer") or {}).get("label")})


def clock_count(raw_root: Path, run_ids: Sequence[str], *, exploratory: bool = False) -> dict:
    """B8's count per arm (``arm_of_spec``) and machine (``loop_summary.machine_of``: the 285H's and the N100's loops
    of one arm are kept apart, PREREG.md:398) over every committed attempt after index 0 of every started loop of the
    runs whose record holds code, valid or failed, each scanned on its own executed train.py (``executed_text``):
    the clock-reading attempts and the attempts scanned, each split into valid and failed, overall (``scanned``,
    ``clock``) and in done loops only (``scanned_done``, ``clock_done``), with the attempts holding no code (reply
    failures) and the loops counted beside them, and the loop ids started in more than one run (an abandoned loop and
    its replacement). A lower bound: the scan misses names built at run time (section 5.4). Claude's reading: every
    committed attempt of the runs passed is counted, done loops or not, since B8 names attempts, not loops; the
    done-loops split gives section 9.5's convention beside it. A run named twice is refused, and so are loops of more
    than one seed namespace unless ``exploratory`` labels the output (section 9.5: summaries refuse to pool
    namespaces, as ``loop_summary.check_pooling`` does; reading 11, approved 2026-10-29)."""
    from analysis import loop_summary as lsum
    from gates import common

    if len(set(run_ids)) != len(run_ids):
        raise Refused("a run id is named twice")
    out: dict[str, dict] = {}
    started: dict[str, list[str]] = {}
    namespaces: set = set()
    for run_id in run_ids:
        for d, spec, info, recs in common.iter_loops(Path(raw_root), run_id):
            namespaces.add(spec.get("namespace"))
            if len(namespaces) > 1 and not exploratory:
                raise Refused(f"the loops span seed namespaces {sorted(map(str, namespaces))}; pooling them is refused "
                              f"(section 9.5). Count one namespace at a time, or pass exploratory to label the output")
            arm, machine = arm_of_spec(spec), lsum.machine_of(spec)
            done = bool((info or {}).get("done"))
            started.setdefault(str(spec.get("loop_id") or d.name), []).append(run_id)
            c = out.setdefault(f"{arm} [{machine}]", {"arm": arm, "machine": machine, "loops": 0, "loops_done": 0,
                                                      "no_code": 0, **{k: {"valid": 0, "failed": 0} for k in (
                                                          "scanned", "clock", "scanned_done", "clock_done")}})
            c["loops"] += 1
            c["loops_done"] += done
            for r in recs:
                if int(r["a"]) == 0:
                    continue
                text = executed_text(d, spec, r)
                if text is None:
                    c["no_code"] += 1
                    continue
                kind = "valid" if r["status"] == "valid" else "failed"
                hit = reads_clock(text)
                c["scanned"][kind] += 1
                c["clock"][kind] += hit
                if done:
                    c["scanned_done"][kind] += 1
                    c["clock_done"][kind] += hit
    for c in out.values():
        for k in ("scanned", "clock", "scanned_done", "clock_done"):
            c[k]["all"] = c[k]["valid"] + c[k]["failed"]
    return {"per_arm": dict(sorted(out.items())), "pattern": CLOCK_RE.pattern,
            "namespaces": sorted(map(str, namespaces)), "exploratory": bool(exploratory),
            "loops_in_several_runs": {k: v for k, v in sorted(started.items()) if len(v) > 1},
            "note": "a lower bound: names built at run time are missed (PREREG section 5.4)"}


def clock_edits(edits: Iterable) -> dict:
    """Section 7.4's child-or-parent rule, which decides only which edits leave B9's sensitivity reading (B8): an edit
    (``gates.common.Edit``, e.g. ``load_edits`` of the confirmatory run-id list) is clock-reading when the scan matches
    the child's or the parent's executed train.py (``CodeRef.executed_text``, checked against each record's
    ``executed_sha256``). Returns ``flagged`` ({(loop_id, a): {"n", "child", "parent"}}) and ``scanned`` (every edit
    scanned, with its n); two edits of one (loop_id, a) are refused."""
    from gates.common import EditDamaged

    flagged, scanned = {}, {}
    for e in edits:
        k = (str(e.loop_id), int(e.a))
        if k in scanned:
            raise Refused(f"two edits of {k} (an abandoned loop and its replacement in one edit list?)")
        try:
            child = reads_clock(e.child.executed_text(e.spec.epilogue))
            parent = reads_clock(e.parent.executed_text(e.spec.epilogue))
        except EditDamaged as err:
            raise Refused(str(err)) from None
        scanned[k] = int(e.spec.n_val)
        if child or parent:
            flagged[k] = {"n": int(e.spec.n_val), "child": child, "parent": parent}
    return {"flagged": flagged, "scanned": scanned}


def write_without_clock(inputs: Sequence[Path], clock: Mapping, out_dir: Path, *,
                        ns: Sequence[int] = inf.H1_NS, pooled_from: Sequence[int] = (2000,)) -> dict:
    """B9's inputs: the result files recorded for the confirmatory SCM evaluation (B6's copies), with the fresh_seed
    and train_cv rows of the edits section 7.4 flags removed (``clock``: ``clock_edits`` on every edit those rows are
    of; a fresh_seed or train_cv row of an edit not scanned is refused, so no row stays in unscanned). A file with a
    row removed is written to ``out_dir`` with every other line byte for byte; a file with none removed is used as it
    is. Returns the files B9's evaluator run reads (``--gate-results``), each with its sha256, and the edits removed
    per gate and per stratum of the evaluator (each n of ``ns``, the grid's; n >= 2,000 pooled; all n), counted over
    the removed rows; a flagged edit at an n outside ``ns`` is refused."""
    flagged, scanned = clock["flagged"], clock["scanned"]
    bad_n = sorted({int(v["n"]) for v in flagged.values()} - set(ns))
    if bad_n:
        raise Refused(f"flagged edits at n {bad_n}, outside the grid's {list(ns)}")
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise Refused(f"{out_dir} is not empty")
    files, removed = [], Counter()
    for p in inputs:
        p = Path(p)
        keep, dropped = [], 0
        data = p.read_bytes()
        source_sha256 = hashlib.sha256(data).hexdigest()  # so B9's reading can tie each input to B6's copies
        for line in data.split(b"\n"):
            if line.strip():
                row = json.loads(line)
                k = (str(row.get("loop_id")), int(row.get("a")))
                if row.get("gate") in CLOCK_GATES:
                    if k not in scanned:
                        raise Refused(f"a {row['gate']} row of {k}, an edit that was not scanned")
                    if k in flagged:
                        dropped += 1
                        removed[(row["gate"], int(flagged[k]["n"]))] += 1
                        continue
            keep.append(line)
        if dropped:
            out_dir.mkdir(parents=True, exist_ok=True)
            q = out_dir / f"{p.parent.name}__{p.name}"
            if q.exists():
                raise Refused(f"two inputs would be written to {q.name}")
            q.write_bytes(b"\n".join(keep))
            files.append({"path": str(q), "source": str(p), "source_sha256": source_sha256, "sha256": _sha_file(q),
                          "rows_removed": dropped})
        else:
            files.append({"path": str(p), "source": str(p), "source_sha256": source_sha256, "sha256": source_sha256,
                          "rows_removed": 0})
    strata = _strata_of(ns, pooled_from)
    per = {g: {st: sum(c for (gg, n), c in removed.items() if gg == g and in_st(n)) for st, in_st in strata.items()}
           for g in CLOCK_GATES}
    return {"files": files, "removed_per_stratum": per, "flagged_edits": len(flagged)}


B9_METRICS = ("auc", "matched_fpr", "matched_dfpr", "matched_gain", "native_rate", "native_fpr", "native_gain")
B9_BOOTSTRAP = 2000


def _check_b9_run(ev: Evaluation, files_sha256: Sequence[str], what: str) -> None:
    """One of B9's two runs: the frozen evaluator at the frozen settings (B = 2,000, the scm namespace's seed string,
    95% intervals), on exactly the given result files."""
    m = ev.meta
    want = frozen_command(PREREG_CHAIN[0], "scm")
    got = m.get("settings") or {}
    diff = sorted(k for k in set(got) | set(want["settings"]) if k != "chunk" and got.get(k) != want["settings"].get(k))
    if diff or got.get("bootstrap") != B9_BOOTSTRAP:
        raise Refused(f"B9's {what} run is not at the frozen settings with B = {B9_BOOTSTRAP}: {diff}")
    if _canon(m.get("gate_settings")) != _canon(want["gate_settings"]):
        raise Refused(f"B9's {what} run is not at the frozen gate settings")
    if m.get("bootstrap_seed") != "20261016/bootstrap/scm/joint":
        raise Refused(f"B9's {what} run's seed string is {m.get('bootstrap_seed')!r}")
    if sorted((m.get("gate_results_sha256") or {}).values()) != sorted(files_sha256):
        raise Refused(f"B9's {what} run did not read exactly the given result files")


def clock_sensitivity(ev_all: Evaluation, ev_without: Evaluation, *, copies_sha256: Sequence[str],
                      without: Mapping) -> dict:
    """B9's reading (reporting only; outside Holm and BH): fresh-seed replay's and training CV's own readings from the
    run without the clock-reading edits (``ev_without``, on ``write_without_clock``'s files, ``without``) beside their
    readings on all edits from a 2,000-replicate run on the same inputs (``ev_all``, on B6's copies, whose sha256 are
    ``copies_sha256``), both at the frozen settings with the scm seed string and on the same input runs and PREREG, in
    every stratum, with the evaluator's 95% intervals, the extra cost, and the edits removed per stratum: AUC; FPR,
    matched_dfpr and true gain retained at matched acceptance; acceptance share, FPR and gain at the gate's own rule.
    Each gate's edit count without must be its count on all edits less the edits removed there. No other gate, nor
    H3's best gate, the top-2 rule or H3's Occam statement, is recomputed without the edits."""
    _check_b9_run(ev_all, copies_sha256, "all-edits")
    # B9: "its inputs are those recorded for the confirmatory SCM evaluation": every without-clock input must come from
    # one of B6's copies, so a rewritten live result file cannot stand in for its copy (the review of 2026-10-28)
    sources = sorted(f.get("source_sha256") or "" for f in without["files"])
    if sources != sorted(copies_sha256):
        raise Refused("B9's without-clock inputs are not made from exactly B6's copies (each source's sha256 must be a "
                      "recorded copy's, and every copy must be used)")
    _check_b9_run(ev_without, [f["sha256"] for f in without["files"]], "without-clock")
    for k in ("input_runs", "prereg_sha256"):
        if ev_all.meta.get(k) != ev_without.meta.get(k):
            raise Refused(f"B9's two runs differ in {k}")
    removed = without["removed_per_stratum"]
    rows = []
    for st in ev_all.summary["strata"]:
        for g in CLOCK_GATES:
            if g not in removed or st not in removed[g]:
                raise Refused(f"no count of the edits removed for {g} in {st}")
            a = (ev_all.summary["strata"][st].get("gates") or {}).get(g)
            w = ((ev_without.summary["strata"].get(st) or {}).get("gates") or {}).get(g)
            na, nw = (None if x is None else x.get("n_edits", 0) for x in (a, w))
            if (na or 0) - (nw or 0) != removed[g][st]:
                raise Refused(f"{g} in {st}: {na} edits on all, {nw} without, but {removed[g][st]} removed")
            row = {"stratum": st, "gate": g, "edits_removed": removed[g][st], "n_edits": {"all": na, "without": nw}}
            for m in B9_METRICS:
                row[m] = {"all": None if a is None else {"point": a.get(m), "ci95": a.get(f"{m}_ci")},
                          "without": None if w is None else {"point": w.get(m), "ci95": w.get(f"{m}_ci")}}
            row["cost"] = {"all": None if a is None else a.get("cost"), "without": None if w is None else w.get("cost")}
            rows.append(row)
    return {"role": inf.DESCRIPTIVE + "; pre-specified sensitivity analysis (section 7.4)", "rows": rows}


# 5. the Occam projection's scoring ------------------------------------------------------------------------------------
PROJECTION_B = 32  # B10: the projection is decide's B = 32 one, the Occam gate's
PROJECTION_BOOTSTRAP = 2000  # B11
PROJECTION_UNIT = ("T(child) - T(projection) in nats of exact log-loss on the label rows; positive when the "
                   "projection is better")


def projection_label(B: int) -> str:
    """B10: B = 32 is the projection's reading (the Occam gate's, section 7.2's ranked gate 10); any other B is
    exploratory, labelled by B, B = 0 as fresh-agent recovery's (its reproducer gets no description); never pooled
    across B."""
    if B == PROJECTION_B:
        return f"the projection (B = {B}, the Occam gate's: section 7.2, ranked gate 10; exploratory, section 7.3)"
    if B == 0:
        return "exploratory: fresh-agent recovery's projection (B = 0; the reproducer gets no description)"
    return f"exploratory: the projection at B = {B}"


def load_occam_decide(runs: Sequence[Mapping], ev: Evaluation | None, *, settings_sha256: str = OCCAM_SETTINGS_SHA256,
                      prereg_sha256: str = FROZEN_PREREG_SHA256) -> list[dict]:
    """B12: the decision rows of the confirmatory Occam run(s), read from B6's copies of the decide output the
    confirmatory SCM evaluation read. Each of ``runs``: {"decisions" and "results": the copies of one decide's
    decisions.jsonl and results.jsonl, "decisions_sha256" and "results_sha256": their sha256 as the decisions entry
    records them, "run_dir": the Occam run's folder (its meta.json, units.jsonl and arrays)}; more than one when an
    approved replacement's loops were reproduced in a run of their own. Each copy must have its recorded sha256; the
    two copies must be one decide's (the same rows: gate, loop_id, a, score and accept); the results copy must be one the evaluation
    ``ev`` read (its meta's ``gate_results_sha256``; ``ev`` None skips this, for tests only); the run folder's own
    decisions of the ranked gates (B = 0 and 32) must be the copy's, row for row (so ``run_dir`` is the copied run,
    and no later decide changed a ranked gate's rows, B6); and the run must be an Occam run whose settings are the
    confirmatory ones (``settings_sha256``, PREREG section 7.2's 0b9e75b3…) and
    whose every session ran under the frozen PREREG. Each row carries its run folder (``_run_dir``); an edit decided
    in two runs is refused."""
    from gates import common, occam
    from harness import records

    def key(x: Mapping) -> tuple:
        return str(x.get("gate")), str(x["loop_id"]), int(x["a"])

    def said(x: Mapping) -> tuple:  # what a decide's two files must agree on
        return (*key(x), x.get("score"), bool(x.get("accept")))

    ranked = {occam.result_gate(0), occam.result_gate(PROJECTION_B)}

    def canon(rs: Iterable[Mapping]) -> list[str]:  # the ranked gates' decision rows, whole
        return sorted(json.dumps(x, sort_keys=True) for x in rs if x.get("gate") in ranked)

    read_by_ev = None if ev is None else set((_evaluation(ev, "B12").meta.get("gate_results_sha256") or {}).values())
    out, seen = [], set()
    for r in runs:
        p, q, d = Path(r["decisions"]), Path(r["results"]), Path(r["run_dir"])
        for path, want in ((p, r["decisions_sha256"]), (q, r["results_sha256"])):
            if _sha_file(path) != want:
                raise Refused(f"{path} is not the recorded copy (sha256 {want})")
        if read_by_ev is not None and r["results_sha256"] not in read_by_ev:
            raise Refused(f"{q}: not one of the result files the confirmatory SCM evaluation read (B12)")
        rows = records.read_jsonl(p)
        if sorted(map(said, rows), key=repr) != sorted(map(said, records.read_jsonl(q)), key=repr):
            raise Refused(f"{p.name} and {q.name} are not the copies of one decide (their rows differ)")
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if meta.get("gate") != "occam":
            raise Refused(f"{d} is not an Occam run")
        s = occam.settings_from_json((meta.get("params") or {}).get("settings"))
        if common.settings_hash(s) != settings_sha256:
            raise Refused(f"{d}: its settings are not the confirmatory Occam run's ({settings_sha256[:12]}…)")
        bad = [x.get("prereg_sha256") for x in meta.get("sessions") or [] if x.get("prereg_sha256") != prereg_sha256]
        if bad or not meta.get("sessions"):
            raise Refused(f"{d}: a session not under the frozen PREREG ({bad})")
        if canon(rows) != canon(records.read_jsonl(d / "decisions.jsonl")):
            raise Refused(f"{d}: its ranked decisions (B = 0 and {PROJECTION_B}) are not the copy's: another run, or a "
                          "later decide changed them (B6: stop and ask)")
        for row in rows:
            k = key(row)
            if k in seen:
                raise Refused(f"{k} is decided in two of the runs")
            seen.add(k)
            out.append({**row, "_run_dir": str(d)})
    return out


def projection_subsample(designed: Mapping, *, seed: str | None = None,
                         probability: float | None = None) -> list[tuple[str, int]]:
    """The subsample edits B12 counts: every edit of a done loop of the shared loop sample (``designed_edit_sets``'
    ``edit_keys``, resolved or not, as Occam's ``select`` takes them) in Occam's subsample, its fixed-probability hash
    (``gates.common.in_subsample``) under the documented seed string and probability (``gates.occam.SUBSAMPLE_SEED``,
    ``gates.common.SUBSAMPLE_PROBABILITY``)."""
    from gates import common, occam

    seed = occam.SUBSAMPLE_SEED if seed is None else seed
    probability = common.SUBSAMPLE_PROBABILITY if probability is None else probability
    sampled = set(designed["loop_sample"])
    return [(lid, a) for lid, a in map(tuple, designed["edit_keys"]) if lid in sampled
            and common.in_subsample(SimpleNamespace(loop_id=lid, a=a), seed, probability)]


def projection_scores(decisions: Sequence[Mapping], subsample: Iterable[tuple[str, int]],
                      t_pair: Callable[[Mapping], tuple[float, float]], *, B: int = PROJECTION_B) -> dict:
    """Per subsample edit (B10, B12): from the confirmatory Occam decide output (``decisions``: ``load_occam_decide``'s
    rows), the rows of this B (``gate`` ``gates.occam.result_gate(B)``) of the subsample edits (``subsample``,
    ``projection_subsample``; the other sampled edits' B = 32 rows are the Occam gate's decisions on the validation
    stage, with no T, and are not read). An edit with a ``projection_unit`` is scored T(child) − T(projection) on the
    label rows (``t_pair(row)`` gives (T(child), T(projection))), positive when the projection is better; one decided
    with no projection (every reproduction failed) is counted; one with no row of this B was pending in that output,
    counted and not scored. A row whose ``in_subsample`` flag disagrees with ``subsample``, or two rows of one edit, is
    refused."""
    from gates.occam import result_gate

    gate = result_gate(B)
    sub = {(str(lid), int(a)) for lid, a in subsample}
    rows = {}
    for r in decisions:
        if r.get("gate") != gate:
            continue
        k = (str(r["loop_id"]), int(r["a"]))
        if bool(r.get("in_subsample")) != (k in sub):
            raise Refused(f"the {gate} decision for {k} has in_subsample {r.get('in_subsample')!r}, against the "
                          f"subsample given")
        if k not in sub:
            continue
        if k in rows:
            raise Refused(f"two {gate} decisions for {k}")
        rows[k] = r
    scored, none, pending = {}, [], []
    for k in sorted(sub):
        r = rows.get(k)
        if r is None:
            pending.append(k)
        elif r.get("projection_unit") is None:
            none.append(k)
        else:
            tc, tp = t_pair(r)
            scored[k] = {"d": float(tc) - float(tp), "T_child": float(tc), "T_projection": float(tp),
                         "n": int(r["n_val"]), "row": r}
    return {"B": B, "label": projection_label(B), "unit": PROJECTION_UNIT, "gate": gate, "scored": scored,
            "no_projection": none, "pending": pending}


def projection_frame(designed: Mapping) -> list[LoopState]:
    """B11's frame from ``designed_edit_sets`` on the confirmatory run-id list: every done loop of the shared loop
    sample (approved replacements in their cells, as that list holds them)."""
    return [lp for lp in designed["loops"] if lp.in_sample and lp.state == "done"]


def projection_reading(scores: Mapping, designed: Mapping, ev: Evaluation, *, replacements: Iterable[str] = (),
                       B_boot: int = PROJECTION_BOOTSTRAP, run_id: str | None = None) -> dict:
    """The projection's reading per n (B10-B12; descriptive, exploratory): the subsample edits, those with a projection,
    those with none and those pending (counted, not scored), and the mean of T(child) − T(projection) over the projected
    edits with a 95% equal-tailed percentile interval from §6.1's two-stage bootstrap (B11): instances, then loops
    within each drawn instance, over the frame (``projection_frame(designed)``: every done loop of the shared loop
    sample, approved replacements in their cells), a loop with no projected edit drawn as an empty unit, the loops
    ordered as the evaluator orders its cells (instance, then draw); each replicate's statistic is the mean over the
    drawn loops' projected edits, each edit weighted by its loop's multiplicity; 2,000 replicates from
    ``inference.weights``' stream with the parts ("occam-projection", "n<n>", "B<B>"), the seed string
    ``20261016/inference/occam-projection/n<n>/B<B>``; a replicate that draws no projected edit is dropped and counted
    (``undefined="drop"``). The frame is that of "the confirmatory SCM evaluation" (``ev``, B6): every frame loop's
    cell is one it evaluated, and at each n the sampled loops it holds are exactly the frame's loops with a resolved
    edit there; the frame is drawn from the run-id list that evaluation read. An edit whose loop is not in the frame
    is refused. With ``replacements`` (run ids of approved replacement loops), the reading is also given without those
    loops' edits and units (B12, as section 9.1 does for the primary analysis). ``run_id``: the confirmatory
    evaluation's (B6), checked when given."""
    ev = _evaluation(ev, "the projection's reading")
    _check_run(ev, run_id, "the projection's reading")
    if sorted(set(ev.rp.index.get("input_runs") or [])) != sorted(set(designed["run_ids"])):
        raise Refused(f"the frame's runs {designed['run_ids']} are not the evaluation's {ev.rp.index.get('input_runs')}")
    B = int(scores["B"])
    loops = [dataclasses.asdict(lp) if isinstance(lp, LoopState) else dict(lp) for lp in projection_frame(designed)]
    by_loop = {lp["loop_id"]: lp for lp in loops}
    if len(by_loop) != len(loops):
        raise Refused("a loop is in the frame twice")
    cells = {(str(c["instance"]), str(c["namespace"]), c["draw"]) for c in ev.rp.index.get("cells") or []}
    out_of = [lp["loop_id"] for lp in loops
              if (str(lp["instance_id"]), str(lp["namespace"]), int(lp["draw"])) not in cells]
    if out_of:
        raise Refused(f"frame loops whose cells the evaluation did not evaluate: {out_of[:5]}")
    sample = set(designed["loop_sample"])
    for n in sorted({int(lp["n"]) for lp in loops}):
        held = {str(x) for x in (ev.rp.index["strata"].get(f"n={n}") or {}).get("loops") or []} & sample
        mine = set((designed["strata"].get(f"n={n}") or {}).get("loops") or []) & sample
        if held != mine or not mine <= set(by_loop):
            raise Refused(f"n = {n}: the evaluation's sampled loops are not the frame's loops with a resolved edit")
    kinds = {"scored": list(scores["scored"]), "no_projection": list(scores["no_projection"]),
             "pending": list(scores["pending"])}
    for k in (k for ks in kinds.values() for k in ks):
        if k[0] not in by_loop:
            raise Refused(f"the edit {k} is not of a loop in the frame (done, in the loop sample, evaluated)")
    repl = set(replacements)

    def per_n(drop_replacements: bool) -> dict:
        out = {}
        keep = [lp for lp in loops if not (drop_replacements and lp.get("run_id") in repl)]
        for n in sorted({int(lp["n"]) for lp in keep}):
            fl = sorted((lp for lp in keep if int(lp["n"]) == n),
                        key=lambda lp: (str(lp["instance_id"]), str(lp["namespace"]), int(lp["draw"])))
            ids = [lp["loop_id"] for lp in fl]
            pos = {lid: j for j, lid in enumerate(ids)}
            S, C = np.zeros(len(ids)), np.zeros(len(ids))
            for k, v in scores["scored"].items():
                if k[0] in pos:
                    S[pos[k[0]]] += v["d"]
                    C[pos[k[0]]] += 1
            count = {g: sum(k[0] in pos for k in ks) for g, ks in kinds.items()}
            W = inf.weights([lp["instance_id"] for lp in fl], B_boot, "occam-projection", f"n{n}", f"B{B}")
            with np.errstate(invalid="ignore", divide="ignore"):
                reps = np.where(W @ C > 0, (W @ S) / np.where(W @ C > 0, W @ C, 1.0), np.nan)
            point = float(S.sum() / C.sum()) if C.sum() > 0 else None
            evidence = inf.replicate_evidence(point, reps, undefined="drop")
            out[n] = {"subsample_edits": count["scored"] + count["no_projection"] + count["pending"],
                      "with_projection": count["scored"], "no_projection": count["no_projection"],
                      "pending": count["pending"], "frame_loops": len(ids),
                      "frame_instances": len({lp["instance_id"] for lp in fl}),
                      "mean": point, "ci95": inf._pair(evidence.interval(0.95)), "replicates": B_boot,
                      "dropped": evidence.n_undefined,
                      "seed_string": f"{inf.SEED}/inference/occam-projection/n{n}/B{B}"}
        return out

    res = {"role": inf.DESCRIPTIVE + "; exploratory (section 7.3)", "B": B, "label": scores["label"],
           "unit": PROJECTION_UNIT, "per_n": per_n(False), "run_id": ev.rp.index.get("run_id")}
    if repl and any(lp.get("run_id") in repl for lp in loops):
        res["without_replacements"] = per_n(True)
    return res


def projection_t_pair(raw_root: Path, occam_dir: Path | None = None) -> Callable[[Mapping], tuple[float, float]]:
    """T(child) and T(projection) on the label rows for one decision row (``projection_scores``' ``t_pair``): the
    child's record's ``label_rows`` (its label's rows, the full private set for an accepted edit), the child's stored
    per-row exact log-losses (its ``arrays.npz`` ``t_ll``) and the projection unit's (the record of
    ``projection_unit`` in the units.jsonl of the row's Occam run, ``_run_dir`` from ``load_occam_decide``, else
    ``occam_dir``: status "ok", a reproduction on the full stream, its ``arrays`` ``t_ll``), each averaged over those
    rows in float64. Claude's reading: both sides from their stored per-row arrays (float32, the same rows and
    precision), not the child record's ``T_ll`` against the projection's array (a difference of float32 rounding,
    below 1e-9 nats on synthetic records)."""
    from gates.common import read_units
    from harness import records

    units: dict[str, dict] = {}
    recs_cache: dict[tuple[str, str], dict] = {}

    def child(row: Mapping) -> tuple[dict, Path]:
        key = (str(row["source_run"]), str(row["loop_id"]))
        d = Path(raw_root) / key[0] / "loops" / key[1]
        if key not in recs_cache:
            recs_cache[key] = {int(r["a"]): r for r in records.read_jsonl(d / "proposals.jsonl")}
        return recs_cache[key][int(row["a"])], d

    def pair(row: Mapping) -> tuple[float, float]:
        run_dir = row.get("_run_dir") or occam_dir
        if run_dir is None:
            raise Refused("a decision row with no Occam run folder (load_occam_decide)")
        if str(run_dir) not in units:
            units[str(run_dir)] = read_units(Path(run_dir))
        rec, d = child(row)
        L = rec.get("label_rows")
        if rec.get("label_status") != "resolved" or not isinstance(L, int) or L < 1:
            raise Refused(f"{row['loop_id']} a{row['a']}: no resolved label rows")
        u = units[str(run_dir)].get(row["projection_unit"])
        if u is None or u.get("status") != "ok" or u.get("stage") != "full" or u.get("kind") != "reproduce":
            raise Refused(f"{row['projection_unit']}: not a finished full-stream reproduction in {run_dir}")
        tc = np.asarray(records.read_arrays(d / rec["arrays_path"])["t_ll"], np.float64)
        tp = np.asarray(records.read_arrays(Path(run_dir) / u["arrays"])["t_ll"], np.float64)
        if tc.size < L or tp.size < L:
            raise Refused(f"{row['loop_id']} a{row['a']}: the stored rows do not cover the {L} label rows")
        return float(tc[:L].mean()), float(tp[:L].mean())

    return pair


# B6: copying the evaluator's inputs -------------------------------------------------------------------------------------
def copy_inputs(run_id: str, files: Sequence[Path], *, dest_root: Path | None = None,
                on_copy: Callable[[dict], None] | None = None) -> list[dict]:
    """B6: copy each result file (every ranked gate's results.jsonl, and the Occam decide's decisions.jsonl, B12)
    unchanged beside the confirmatory evaluation's raw outputs, ``<dest_root>/<run_id>/inputs/<gate run>/<name>``
    (``dest_root``: ``gates.evaluate.REPLICATES_ROOT``, results/raw/gates-eval/, gitignored), so the evaluator reads
    the copies (``--gate-results``). Every destination is checked first: one that exists, or two files of one name from
    one folder, refuses before anything is copied (nothing is overwritten). Each copy's sha256 is checked against its
    source's, before and after; ``on_copy`` gets each copy's row as soon as it is made. Reads no row. Returns each
    copy's source, path, bytes and sha256, for the decisions entry the session running the evaluator writes."""
    if dest_root is None:
        from gates.evaluate import REPLICATES_ROOT as dest_root
    base = Path(dest_root) / run_id / "inputs"
    plan = [(Path(f), base / Path(f).parent.name / Path(f).name) for f in files]
    dests = [d for _, d in plan]
    clash = sorted({str(d) for d in dests if dests.count(d) > 1 or d.exists()})
    if clash:
        raise Refused(f"{clash} exist already or are named twice: nothing is copied or overwritten")
    out = []
    for f, dest in plan:
        before = _sha_file(f)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, dest)
        if _sha_file(f) != before or _sha_file(dest) != before:
            raise Refused(f"{f}: changed while it was copied, or the copy differs")
        row = {"source": str(f), "copy": str(dest), "bytes": dest.stat().st_size, "sha256": before}
        out.append(row)
        if on_copy is not None:
            on_copy(row)
    return out


# the command line: B6's copy helper and the top-2 record ------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    """``copy-inputs``: B6's copies, each printed with its sha256 for the decisions entry as it is made.
    ``top2``: the G2 top-2 record, the full order of the ten candidates (B6), from the confirmatory SCM evaluation
    after B1's check on its export, written to results/gates-top2/<run_id>/ (top2.json, summary.md, meta.json)::

        uv run python -m analysis.post_freeze copy-inputs --run-id <evaluation run id> --file <results.jsonl> ...
        uv run python -m analysis.post_freeze top2 --run-id <record id> --eval-out results/gates/<evaluation run id>
            --replicates-dir results/raw/gates-eval/<evaluation run id> --input-run <grid run> ...
            --design-config harness/configs/m2-f1-grid.json --expected-eval-run-id <id>
            --copy-sha256 <sha256> ... [--raw-root DIR]"""
    import argparse
    import sys

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("copy-inputs", help="B6: copy the result files and decisions.jsonl beside the evaluation")
    c.add_argument("--run-id", required=True)
    c.add_argument("--file", action="append", type=Path, required=True)
    c.add_argument("--dest-root", type=Path, default=None)
    t = sub.add_parser("top2", help="the G2 top-2 record (B1's check on the export, then the top-2 rule)")
    t.add_argument("--run-id", required=True)
    t.add_argument("--eval-out", type=Path, required=True)
    t.add_argument("--replicates-dir", type=Path, required=True)
    t.add_argument("--input-run", action="append", required=True, help="the confirmatory run-id list (repeatable)")
    t.add_argument("--design-config", action="append", type=Path, required=True)
    t.add_argument("--raw-root", type=Path, default=None)
    t.add_argument("--expected-eval-run-id", required=True, help="the confirmatory evaluation's run id (B6)")
    t.add_argument("--copy-sha256", action="append", required=True,
                   help="each result file copy's sha256 (the gates' results.jsonl copies the evaluation read, not "
                        "the Occam decisions.jsonl copy) as the decisions entry records it (B6; repeatable)")
    t.add_argument("--out-root", type=Path, default=REPO / "results" / "gates-top2")
    a = ap.parse_args(argv)
    if a.cmd == "copy-inputs":
        try:
            rows = copy_inputs(a.run_id, a.file, dest_root=a.dest_root, on_copy=lambda r: sys.stdout.write(
                f"{r['sha256']}  {r['bytes']:>12}  {r['copy']}  (from {r['source']}){LF}"))
        except (Refused, OSError) as e:
            sys.stderr.write(f"refused: {e}{LF}")
            return 2
        results = [r["copy"] for r in rows if Path(r["copy"]).name == "results.jsonl"]
        sys.stdout.write(LF + "gates.evaluate reads the copies: " + " ".join(f"--gate-results {p}" for p in results)
                         + LF)
        return 0
    from gates import common

    started = datetime.now(timezone.utc).isoformat()
    out = Path(a.out_root) / a.run_id
    try:
        if out.exists():
            raise Refused(f"{out} exists already")
        from gates.evaluate import RAW_ROOT

        ev = load_evaluation(a.eval_out, a.replicates_dir,
                             copies={str(i): h for i, h in enumerate(a.copy_sha256)})
        designed = designed_edit_sets(a.raw_root or RAW_ROOT, a.input_run, a.design_config)
        comp = check_export_complete(ev, designed)  # every stratum (reading 2)
        res = top2(ev, completeness=comp, run_id=a.expected_eval_run_id)
        inputs = {"evaluation_out": str(a.eval_out), "replicates_dir": str(a.replicates_dir),
                  "copies_sha256": sorted(a.copy_sha256),
                  "replicates_json_sha256": ev.meta["replicates"]["json_sha256"], "input_runs": list(a.input_run),
                  "design_sha256": designed["design_sha256"], "loop_states": designed["loop_states"]}
        write_top2(out, res, inputs=inputs, command="uv run python -m analysis.post_freeze " +
                   " ".join(argv if argv is not None else sys.argv[1:]), started=started)
    except (ValueError, OSError, common.Refused) as e:  # this module's Refused, the evaluator's and the gates' refusals
        sys.stderr.write(f"refused: {e}{LF}")
        return 2
    sys.stdout.write(f"wrote {out}: top 2 {res['top2']}" + (f"; STOP AND ASK: {res['stop_and_ask']}"
                                                            if res["stop_and_ask"] else "") + LF)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
