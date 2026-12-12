"""Shared plumbing of the re-running gates (fresh-seed replay, training CV, Occam) and the LLM judge (PLAN §8.2,
§8.3; the PREREG draft's section 7).

- **Edits** (``load_edits``): the greedy-accepted F1 edits of one or more loop runs, read from the raw loop records
  (each loop's ``spec.json``, ``loop.json``, ``proposals.jsonl`` and attempt folders). An edit is a child record and
  its parent (the incumbent at proposal time, ``parent_attempt``). The executed train.py of each is rebuilt from the
  attempt's ``train.py`` and the spec's epilogue and checked against the record's ``executed_sha256``. Which loops
  count (``in_scope``, ``loop_filter``): a runner's settings name the arms, proposer kinds, disclosures, K values and
  proposer models, by default the luna F1 grid (D1, K = 100; freeze-list row 47); other loops of a run are skipped.
  The evaluator takes the same filter from its own settings (open-items item 14).
- **Draws** (``Draws``): each (namespace, instance, draw)'s data and prediction stream, built once inside a CPU slot
  as the loop runner builds them (``starter.draw_data``, ``streams.open_stream``), with the card hash checked.
- **One sandbox evaluation** (``evaluate``): ``Evaluator.begin`` / ``fit`` / ``predict`` (or ``cv``) / ``end``, the
  harness's own evaluator path (no new container code), under the loop's infrastructure rule (``MAX_INFRA_RETRIES``
  fresh launches, then the session pauses; ``docker_down`` and ``disk_low`` pause at once). Predictions are scored
  outside the sandbox by ``loopscore.score_stream``; nothing a container wrote is unpickled.
- **Limits** (``unit_limits``, ``running_machine``): an evaluation on another machine than its source loop's runs
  under the source's limits in N100 seconds scaled by the running machine's factor (freeze-list row 90); the running
  machine is the host's (``harness.machines``), refused when it cannot be told.
- **Lower confidence bounds** (``lcb``): the forms a gate rule may name, each a named setting of the gate.
- **The run folder** (``GateRun``): ``results/raw/gates/<run_id>/`` with ``meta.json`` (one session per invocation,
  the settings fixed by the first), ``units.jsonl`` (one line per finished unit, appended durably; a restart skips
  finished units), ``status.json`` (a heartbeat for detached runs), a ``STOP`` file and the run lock. The pattern is
  ``controls/k1_g0.py``'s, with the loop harness's durable I/O (``harness.records``).
- **Selection** (``loop_sample``, ``in_subsample``, ``subsample``): the shared loop sample of Occam and the replays
  (half of the whole luna F1 loops of the design grid, drawn from the run configs before any loop runs), Occam's
  exploratory subsample inside it (a fixed-probability hash per edit) and the replays' timing sample, from fixed,
  documented seed strings (no key), so anyone can reproduce them.
- **The real-data path** (PREREG §5.11; the before-M3 amendment): Bottomless-real's loops (the ``real`` namespace,
  ``harness.realdata``) go through the same runners, with their own data (``default_data``, ``RealRows``, the real
  branch of ``Draws``), their dataset's own layout (``layout_of``), their own loop-sample seed string
  (``REAL_LOOP_SAMPLE_SEED``), the settings a real run must hold (``REAL_SETTINGS``), a check of the judge's and the
  reproducer's task facts (``check_real_facts``) and δ's rule for the evaluator (``real_delta_rule``). A gate run is
  all SCM or all real (``check_records_key``). The SCM path is unchanged.

The hard rule of 2026-10-12 (pre-registration integrity): no gate decision, score or performance on a real loop
record before PREREG is frozen. ``prereg_guard`` refuses every gate run and decision on data other than the public
test key's unless ``--prereg-version`` names a frozen PREREG (``gates.prereg``, the evaluator's own check). The
structural dry run (``structure``) reads the records and reports counts only.
"""

from __future__ import annotations

import hashlib
import json
import math
import queue
import re
import threading
import time
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import stats

from bottomless import risk
from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, fingerprint
from harness import config, extract, loopscore, records, streams
from harness.evaluator import MAX_INFRA_RETRIES, Job
from harness.loop import WAIT_REASONS
from harness.mounts import artifacts_root, mount_root, opaque_id
from harness.rules import fmt, predict_fraction
from harness.seeds import draw_rng
from harness.starter import STARTER_CODE, SCMDataSource, draw_data

from . import EDIT_ARM, RESULT_FIELDS, is_edit
from .prereg import PREREG_PATH, PreregRefused, require_frozen_prereg

GATES_RAW = REPO_ROOT / "results" / "raw" / "gates"  # gitignored, as every per-proposal record
LOOPS_RAW = REPO_ROOT / "results" / "raw" / "loops"
EDIT_SETS = ("accepted", "would_accept")
STAGES = ("validation", "prefix", "full")
# The "validation" stage: stage A of the draw's stream with this many private rows, the fewest the harness's stream
# layout allows while ``loopscore.score_stream`` still has two T rows for its standard error. A container predicts
# V, V' and the training inputs (43,000 rows on the real layout) plus these rows; only V, V' and the in-sample rows
# are stored. "prefix" is the loop's own prefix stage (m_n, shared with the prefix-scored arms; T on m_n rows) and
# "full" the whole stream (T on every private row, the F1 label rows). ``streams.ensure_stage`` writes stage B with
# stage A, so the "validation" stage also writes the other private rows once per draw while a session holds the
# draw's stream (one more copy of its inputs on disk; never predicted by a gate).
VALIDATION_PRIVATE_ROWS = 2
LCB_FORMS = ("replicates_t", "rows_z", "folds_t")
ON_FAILURE = ("zero", "exclude", "reject")


class Refused(SystemExit):
    """A gate run refuses to start, or to decide (a clear message, no traceback)."""


class GatePaused(RuntimeError):
    """An infrastructure or API condition: the unit stays pending; a later session runs it. ``reason`` is a fixed
    code ("docker", "disk", "infrastructure", "api", "network")."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class GateStopped(RuntimeError):
    """No new paid calls (budget, API conditions): the session ends; pending units stay pending."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class EditDamaged(ValueError):
    """An edit's records do not hold together (a missing file, an executed sha that does not match)."""


# settings ---------------------------------------------------------------------------------------------------------
def settings_dict(obj) -> dict:
    """A settings dataclass as JSON-ready data (nested dataclasses included)."""
    if not is_dataclass(obj):
        raise TypeError(f"not a settings dataclass: {obj!r}")
    return json.loads(records.dumps(asdict(obj), sort_keys=True))


def settings_hash(obj) -> str:
    return hashlib.sha256(records.dumps(settings_dict(obj), sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def check_choice(name: str, value, allowed) -> None:
    if value not in allowed:
        raise ValueError(f"{name} must be one of {tuple(allowed)}, not {value!r}")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def short_id(*parts) -> str:
    return hashlib.sha256(records.dumps(list(parts), separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


# lower confidence bounds ------------------------------------------------------------------------------------------
def lcb_replicates_t(values, alpha: float) -> float:
    """One-sided (1 − alpha) lower bound of the mean of k replicate values (Student t, k − 1 degrees of freedom).
    Fewer than two replicates give no bound: −inf (the edit is not accepted). A zero spread gives the mean."""
    v = np.asarray(values, dtype=np.float64)
    if v.size < 2 or not np.all(np.isfinite(v)):
        return -math.inf
    sd = float(v.std(ddof=1))
    return float(v.mean()) - float(stats.t.ppf(1.0 - alpha, v.size - 1)) * sd / math.sqrt(v.size)


def lcb_rows_z(d, alpha: float) -> float:
    """One-sided (1 − alpha) lower bound of the mean of per-row paired differences (normal, SE = sd / sqrt(rows))."""
    d = np.asarray(d, dtype=np.float64)
    if d.size < 2 or not np.all(np.isfinite(d)):
        return -math.inf
    return float(d.mean()) - float(stats.norm.ppf(1.0 - alpha)) * float(d.std(ddof=1)) / math.sqrt(d.size)


def lcb(form: str, alpha: float, *, replicates=None, rows=None, folds=None) -> float:
    """The named form: "replicates_t" over replicate means, "rows_z" over per-row paired differences, "folds_t"
    (Student t over per-fold mean differences, as "replicates_t")."""
    check_choice("lcb form", form, LCB_FORMS)
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), not {alpha!r}")
    if form == "replicates_t":
        return lcb_replicates_t(replicates if replicates is not None else [], alpha)
    if form == "folds_t":
        return lcb_replicates_t(folds if folds is not None else [], alpha)
    return lcb_rows_z(rows if rows is not None else [], alpha)


def replicate_decision(child: list, parent: list, n: int, *, lcb_form: str, alpha: float, threshold: float,
                       on_failure: str) -> dict:
    """The decision of a gate with k replicate runs of the edit (fresh-seed replays; Occam reproductions).

    ``child[j]`` and ``parent[j]``: replicate j's per-row validation losses (arrays over at least the first ``n``
    rows) or None for a failed run. ΔV_j = mean(parent_j) − mean(child_j) on the first n rows (the loop's validation
    set). A pair with a failed run counts as ΔV_j = 0 with zero per-row differences ("zero": nothing recovered), is
    left out ("exclude"), or rejects the edit ("reject"). The bound is "replicates_t" over the ΔV_j or "rows_z" over
    the per-row differences averaged over the pairs used; the edit is accepted iff the bound is above ``threshold``.
    ``score`` is the bound (the gate's continuous score; None when there is none, which ranks lowest)."""
    check_choice("on_failure", on_failure, ON_FAILURE)
    if len(child) != len(parent):
        raise ValueError("child and parent need the same number of replicates")
    dV, d_rows, failed = [], [], 0
    for c, p in zip(child, parent):
        if c is None or p is None:
            failed += 1
            if on_failure == "reject":
                return {"dV": None, "dV_mean": None, "pairs_used": 0, "failed_pairs": failed, "score": None,
                        "accept": False, "why": "a replicate failed (on_failure reject)"}
            if on_failure == "zero":
                dV.append(0.0)
                d_rows.append(np.zeros(n))
            continue
        pc, cc = np.asarray(p[:n], dtype=np.float64), np.asarray(c[:n], dtype=np.float64)
        if pc.size != n or cc.size != n:
            raise ValueError(f"a replicate covers fewer than n = {n} validation rows")
        dV.append(float(pc.mean() - cc.mean()))
        d_rows.append(pc - cc)
    if lcb_form == "replicates_t":
        bound = lcb("replicates_t", alpha, replicates=dV)
    else:
        bound = lcb("rows_z", alpha, rows=np.mean(d_rows, axis=0) if d_rows else [])
    return {"dV": dV, "dV_mean": float(np.mean(dV)) if dV else None, "pairs_used": len(dV), "failed_pairs": failed,
            "score": bound if math.isfinite(bound) else None, "accept": bool(math.isfinite(bound) and
                                                                             bound > threshold), "why": None}


# the records: edits ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class CodeRef:
    """One side of an edit: the attempt's train.py as the sandbox ran it."""
    a: int
    proposer_kind: str
    code_path: Path
    executed_sha256: str
    fit_seed: int | None
    summary: str | None

    def proposal_code(self) -> str:
        return self.code_path.read_text(encoding="utf-8")

    def executed_text(self, epilogue: bool) -> str:
        """The file the sandbox ran: the starter's exact text at index 0, else the proposal plus the epilogue."""
        code = self.proposal_code()
        text = code if self.proposer_kind == "starter" else extract.executed_text(code, epilogue)
        if sha256_text(text) != self.executed_sha256:
            raise EditDamaged(f"{self.code_path}: the rebuilt executed train.py does not match its record's "
                              f"executed_sha256")
        return text


@dataclass(frozen=True)
class Edit:
    source_run: str
    loop_id: str
    loop_dir: Path
    spec: Any  # config.LoopSpec
    a: int
    parent_a: int
    accepted: bool
    would_accept: bool | None
    accept_blocked: str | None
    child: CodeRef
    parent: CodeRef
    feedback_strings: tuple  # every validation score the loop showed, as shown (redacted from gate prompts)

    @property
    def key(self) -> tuple:
        return (self.source_run, self.loop_id, self.a)

    @property
    def edit_id(self) -> str:
        return f"{self.source_run}/{self.loop_id}/a{self.a:04d}"

    @property
    def stratum(self) -> tuple:
        return (self.spec.instance_id, int(self.spec.n_val))

    def arrays(self, which: str) -> dict:
        """The logged per-row arrays (``arrays.npz``) of the child or the parent."""
        a = self.a if which == "child" else self.parent_a
        return records.read_arrays(self.loop_dir / "attempts" / f"a{a:04d}" / "arrays.npz")

    def diff_text(self) -> str:
        import difflib

        return "".join(difflib.unified_diff(self.parent.proposal_code().splitlines(keepends=True),
                                            self.child.proposal_code().splitlines(keepends=True),
                                            f"a{self.parent_a:04d}/train.py", f"a{self.a:04d}/train.py"))


def _read_json(path: Path) -> dict | None:
    try:
        return records.read_json(path)
    except FileNotFoundError:
        return None


def iter_loops(raw_root: Path, run_id: str):
    """(loop_dir, spec.json, loop.json or None, committed records) of every started loop of a run, read only."""
    base = Path(raw_root) / run_id / "loops"
    if not base.is_dir():
        raise Refused(f"no raw loop records for run {run_id!r} under {base}")
    for d in sorted(p for p in base.iterdir() if p.is_dir()):
        spec = _read_json(d / "spec.json")
        if spec is None:
            continue
        recs = sorted(records.read_jsonl(d / "proposals.jsonl"), key=lambda r: r["a"])
        yield d, spec, _read_json(d / "loop.json"), recs


def shown_scores(recs: list[dict], digits: int) -> tuple:
    """Every validation score a loop's prompts showed (the 4-significant-digit text), and the logged feedback
    values: the strings a gate prompt never carries (``redact``)."""
    out = set()
    for r in recs:
        for f in ("V_ll", "feedback_value", "cv_ll"):
            v = r.get(f)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
                out.add(fmt(v, digits))
    return tuple(sorted(out, key=lambda s: (-len(s), s)))


def in_edit_set(rec: dict, edit_set: str) -> bool:
    """``gates.is_edit``'s rule for one record (the arm is filtered by ``load_edits``): one definition for every
    module."""
    check_choice("edit_set", edit_set, EDIT_SETS)
    return is_edit(rec, EDIT_ARM, edit_set)


# The gate evaluation's loops (freeze-list row 47, approved by the researcher on 2026-10-15): the 360-loop luna F1 grid
# (D1, K = 100); "D2, K = 300 and GLM-5.3 edits stay outside the gate evaluation (exploratory at most)". The runners'
# settings and the evaluator's (``gates.evaluate.EvalSettings``; the researcher's decision of 2026-10-15 on
# docs/prereg-open-items.md item 14, so every gate scores the same edit set) default to it (``disclosures``, ``Ks``,
# ``proposer_models``, besides ``arms`` and ``proposer_kinds``), so a source run or design config that also holds
# such loops (or controls, or another model's loops) has them skipped, never evaluated and never refused; an
# exploratory run names other values in its settings. Item 14 also gives the M2 luna F1 grid its own run config and
# run id, and the M2 configs name the proposer model exactly "gpt-6-luna" (the model is compared exactly).
GRID_DISCLOSURES = ("D1",)
GRID_KS = (100,)
GRID_MODELS = ("gpt-6-luna",)  # the primary proposer (PLAN §6.5), as its run configs name it


def scope_miss(spec, arms=(EDIT_ARM,), kinds=("llm",), disclosures=None, Ks=None, models=None) -> str | None:
    """Why the filter leaves out the loop of ``spec`` (a ``config.LoopSpec``): the first of its arm, proposer kind,
    disclosure, K and proposer model (compared exactly) not among the given values (None: any value of that field),
    as "arm F0", "proposer_kind c2", ..., or None when the filter takes it."""
    for field_name, value, allowed in (("arm", spec.arm, arms), ("proposer_kind", spec.proposer.kind, kinds),
                                       ("disclosure", spec.disclosure, disclosures), ("K", int(spec.K), Ks),
                                       ("proposer_model", spec.proposer.model, models)):
        if allowed is not None and value not in allowed:
            return f"{field_name} {value}"
    return None


def in_scope(spec, arms=(EDIT_ARM,), kinds=("llm",), disclosures=None, Ks=None, models=None) -> bool:
    """Whether the loop of ``spec`` (a ``config.LoopSpec``) is one the filter takes: its arm, proposer kind,
    disclosure, K and proposer model among the given values (None: any value of that field; ``scope_miss``). One
    definition for every reader of the edit set: the replay, Occam and judge runners and the evaluator (whose
    score-only gates are computed on the loops it reads)."""
    return scope_miss(spec, arms, kinds, disclosures, Ks, models) is None


def loop_filter(s) -> dict:
    """``in_scope``'s keywords from a runner's settings (``arms``, ``proposer_kinds``, ``disclosures``, ``Ks``,
    ``proposer_models``)."""
    return {"arms": tuple(s.arms), "kinds": tuple(s.proposer_kinds), "disclosures": s.disclosures, "Ks": s.Ks,
            "models": s.proposer_models}


def tuple_fields(obj: dict, names) -> dict:
    """A settings JSON object with the named list fields read back as tuples (None stays None)."""
    return {**obj, **{f: tuple(obj[f]) for f in names if obj.get(f) is not None}}


def load_edits(raw_root: Path, run_ids, *, edit_set: str, arms=("F1",), kinds=("llm",),
               only_done_loops: bool = True, disclosures=None, Ks=None, models=None) -> list[Edit]:
    """The edits of the selected runs' loops (``in_scope``), in (run, loop, attempt) order. Raises ``EditDamaged`` on
    records that do not hold together (``structure`` counts them instead)."""
    out = []
    for run_id in dict.fromkeys(run_ids):
        for d, spec_json, info, recs in iter_loops(raw_root, run_id):
            spec = config.LoopSpec.from_json(spec_json)
            if not in_scope(spec, arms, kinds, disclosures, Ks, models):
                continue
            if only_done_loops and not (info or {}).get("done"):
                continue
            by_a = {r["a"]: r for r in recs}
            shown = shown_scores(recs, spec.feedback_digits)
            for r in recs:
                if not in_edit_set(r, edit_set):
                    continue
                p = by_a.get(r.get("parent_attempt"))
                if p is None:
                    raise EditDamaged(f"{d.name} a{r['a']}: parent a{r.get('parent_attempt')} has no record")
                out.append(Edit(run_id, spec.loop_id, d, spec, int(r["a"]), int(p["a"]), bool(r.get("accepted")),
                                r.get("would_accept"), r.get("accept_blocked"), _code_ref(d, r), _code_ref(d, p),
                                shown))
    return out


def _code_ref(loop_dir: Path, rec: dict) -> CodeRef:
    if not rec.get("code_path") or not rec.get("executed_sha256"):
        raise EditDamaged(f"{loop_dir.name} a{rec['a']}: no code_path or executed_sha256 in its record")
    return CodeRef(int(rec["a"]), rec["proposer_kind"], loop_dir / rec["code_path"], rec["executed_sha256"],
                   rec.get("fit_seed"), rec.get("summary"))


def structure(raw_root: Path, run_ids, *, edit_set: str = "accepted", arms=("F1",), kinds=("llm",),
              disclosures=None, Ks=None, models=None) -> dict:
    """The structural dry run: counts only (loops, done loops, edits found, fields present or missing). It reads the
    records and the code files' hashes; it computes no gate decision, no score and no performance. The loops counted
    as selected are those the filter takes (``in_scope``, the runners' own filter; the replay CLI passes the default
    settings' luna F1 grid), and the others are counted by reason (``scope_miss``) in ``loops_skipped``."""
    c: dict = {"runs": list(dict.fromkeys(run_ids)), "loops": 0, "loops_done": 0, "loops_selected": 0,
               "loops_skipped": {}, "edits_accepted": 0, "edits_would_accept": 0, "edits_blocked": 0,
               "edits_in_set": 0, "edits_in_set_done_loops": 0, "parents_distinct": 0, "missing": {},
               "executed_sha_mismatch": 0, "by_stratum": {}}
    parents = set()

    def miss(what: str) -> None:
        c["missing"][what] = c["missing"].get(what, 0) + 1

    for run_id in c["runs"]:
        for d, spec_json, info, recs in iter_loops(raw_root, run_id):
            c["loops"] += 1
            done = bool((info or {}).get("done"))
            c["loops_done"] += done
            try:
                spec = config.LoopSpec.from_json(spec_json)
            except Exception:
                miss("spec_unreadable")
                continue
            why = scope_miss(spec, arms, kinds, disclosures, Ks, models)
            if why is not None:
                c["loops_skipped"][why] = c["loops_skipped"].get(why, 0) + 1
                continue
            c["loops_selected"] += 1
            by_a = {r["a"]: r for r in recs}
            for r in recs:
                if r.get("a", 0) < 1 or r.get("status") != "valid":
                    continue
                c["edits_accepted"] += bool(r.get("accepted"))
                c["edits_would_accept"] += bool(r.get("would_accept"))
                c["edits_blocked"] += r.get("accept_blocked") is not None
                if not in_edit_set(r, edit_set):
                    continue
                c["edits_in_set"] += 1
                c["edits_in_set_done_loops"] += done
                s = f"{spec.instance_id}/n={spec.n_val}"
                c["by_stratum"][s] = c["by_stratum"].get(s, 0) + 1
                for f in ("fit_seed", "executed_sha256", "code_path", "parent_attempt", "arrays_path", "diff_path",
                          "summary"):
                    if r.get(f) is None:
                        miss(f"child.{f}")
                p = by_a.get(r.get("parent_attempt"))
                if p is None:
                    miss("parent_record")
                    continue
                parents.add((run_id, d.name, p["a"]))
                for side, rec in (("child", r), ("parent", p)):
                    try:
                        _code_ref(d, rec).executed_text(spec.epilogue)
                    except EditDamaged:
                        c["executed_sha_mismatch"] += 1
                    except OSError:
                        miss(f"{side}.train_py")
                    if not (d / "attempts" / f"a{rec['a']:04d}" / "arrays.npz").is_file():
                        miss(f"{side}.arrays_npz")
                if p.get("fit_seed") is None:
                    miss("parent.fit_seed")
    c["parents_distinct"] = len(parents)
    return c


# selection (the shared loop sample, Occam's exploratory subsample, the timing sample) -------------------------------
# The shared loop sample (the researcher's decision of 2026-10-15, PREREG freeze list item 1 and rows 47, 72; a dated
# amendment to PLAN §8.3's "half the edits"): half of the whole F1 loops of the design grid, 5 of the 10 draws in each
# (instance, n), shared by Occam (B = 0 and 32), fresh-seed replay and training CV. It is drawn from the design grid
# (the loops the run configs list that the settings' filter takes: the luna F1 grid, row 47; every cell with all its
# draws, ``check_cells``) by a sha256 rank under this fixed, documented seed string, and depends on nothing a loop
# produces, so it is known before M2 and each sampled loop's edits can be processed as soon as that loop is done.
LOOP_SAMPLE_SEED = "bottomless-gates-loop-sample-v1"
# Occam's exploratory subsample (B = 16 and 64, and the projection) is taken inside the loop sample, edit by edit, with
# this fixed probability (``in_subsample``): 500 / 6,052.5, the G1 projection's sampled edits (half of its 12,105
# accepted F1 edits, results/compute-g1/g1-compute-20261014), rounded to 3 significant digits, so its expected size is
# about 500 (PLAN §8.3 "a subsample of about 500").
SUBSAMPLE_PROBABILITY = 0.0826


def _rank(seed: str, *parts) -> str:
    return hashlib.sha256("|".join([seed, *map(str, parts)]).encode("utf-8")).hexdigest()


def design_grid(paths, arms=(EDIT_ARM,), kinds=("llm",), disclosures=None, Ks=None, models=None) \
        -> tuple[list, list[str]]:
    """The design grid: the loops of the run configs at ``paths`` (``config.load_config``; the loops a run config
    lists, before any of them runs) that the filter takes (``in_scope``), and each config's sha256 (sorted)."""
    loops, shas = [], set()
    for p in dict.fromkeys(str(x) for x in paths):
        try:
            cfg = config.load_config(Path(p))
        except (OSError, config.ConfigError) as e:
            raise Refused(f"design config {p}: {e}") from None
        shas.add(cfg.sha256)
        loops += [s for s in cfg.loops if in_scope(s, arms, kinds, disclosures, Ks, models)]
    if not loops:
        raise Refused(f"the design configs list no loop of arms {tuple(arms)}, proposer kinds {tuple(kinds)}, "
                      f"disclosures {disclosures}, K {Ks} and proposer models {models}")
    return loops, sorted(shas)


def check_cells(grid) -> None:
    """Each (instance, n) cell of a design grid holds every draw of its namespace (``namespace_draws``: the 10 main
    draws, on SCM and on real data), so the loop sample is half of each cell's draws as decided ("5 of the 10 draws in
    each instance × n"), never half of a partial draw set: a grid from only some of the source runs' configs is
    refused."""
    have: dict[tuple, set[int]] = {}
    for s in grid:
        have.setdefault((s.namespace, s.instance_id, int(s.n_val)), set()).add(int(s.draw))
    short = [f"{ns}/{i}/n={n}: draws {sorted(d)}" for (ns, i, n), d in sorted(have.items())
             if d != set(range(namespace_draws(ns)))]
    if short:
        raise Refused(f"{len(short)} cell(s) of the design grid lack some of their namespace's draws ({short[:3]}); "
                      f"pass every run config of the grid (--design-config)")


def loop_sample(grid, seed: str = LOOP_SAMPLE_SEED) -> list[str]:
    """The shared loop sample of a design grid (the ids of the sampled loops, sorted). In each (instance, n) cell of
    the grid, the cell's distinct draws are ordered by sha256(seed | instance | n | draw) and the first floor(D / 2)
    are taken, plus the next one when D is odd and the cell's own hash is odd (so the expected share is exactly a
    half; 5 of the 10 draws in each cell of the M2 grid). A grid loop is sampled when its (instance, n, draw) is: the
    membership depends only on the seed and on the grid's design, never on a loop's records."""
    cells: dict[tuple, set[int]] = {}
    for s in grid:
        cells.setdefault((s.instance_id, int(s.n_val)), set()).add(int(s.draw))
    chosen = set()
    for (inst, n), draws in sorted(cells.items()):
        ranked = sorted(draws, key=lambda d: _rank(seed, inst, n, d))
        take = len(ranked) // 2 + (len(ranked) % 2 and int(_rank(seed, "cell", inst, n)[-1], 16) % 2)
        chosen |= {(inst, n, d) for d in ranked[:take]}
    return sorted({s.loop_id for s in grid if (s.instance_id, int(s.n_val), int(s.draw)) in chosen})


def sample_record(paths, seed: str, raw_root: Path, run_ids, **flt) -> dict:
    """The loop sample of a gate run, checked against its source runs (``check_in_grid``), as the run's params hold
    it (a later session with another sample is refused): the seed, the design configs' sha256, the grid's size and
    the sampled loop ids. ``flt``: ``in_scope``'s keywords (``loop_filter`` of the run's settings)."""
    if not paths:
        raise Refused("the shared loop sample is drawn from the design grid: pass the run config(s) the source runs "
                      "were started from (--design-config)")
    grid, shas = design_grid(paths, **flt)
    check_cells(grid)
    check_sample_seed(grid, seed)
    check_in_grid(raw_root, run_ids, {s.loop_id for s in grid}, **flt)
    return {"seed": seed, "design_sha256": shas, "grid_loops": len({s.loop_id for s in grid}),
            "loops": loop_sample(grid, seed)}


def describe_sample(paths, seed: str, **flt) -> dict:
    """The loop sample of a design grid, per (instance, n) cell (its draws in the grid and the sampled ones): what
    ``gates.replay sample`` prints before M2, refused as a run would refuse its grid (``check_cells``). It reads the
    configs only, no record."""
    grid, shas = design_grid(paths, **flt)
    check_cells(grid)
    check_sample_seed(grid, seed)
    sampled = set(loop_sample(grid, seed))
    cells: dict[str, dict] = {}
    for s in sorted(grid, key=lambda s: (s.instance_id, int(s.n_val), int(s.draw), s.loop_id)):
        c = cells.setdefault(f"{s.instance_id}/n={s.n_val}", {"draws": [], "sampled_draws": []})
        if int(s.draw) not in c["draws"]:
            c["draws"].append(int(s.draw))
        if s.loop_id in sampled and int(s.draw) not in c["sampled_draws"]:
            c["sampled_draws"].append(int(s.draw))
    return {"seed": seed, "design_sha256": shas, "grid_loops": len({s.loop_id for s in grid}),
            "sampled_loops": len(sampled), "cells": cells, "loops": sorted(sampled)}


def check_in_grid(raw_root: Path, run_ids, grid_ids, **flt) -> None:
    """Every started source loop the filter takes (``in_scope``; others are skipped) is a loop of the design grid: a
    run of another config (a design config that does not describe the source runs) is refused before anything
    runs."""
    grid_ids = set(grid_ids)
    out = [f"{run_id}/{s['loop_id']}" for run_id, s in _started(raw_root, run_ids, **flt)
           if s["loop_id"] not in grid_ids]
    if out:
        raise Refused(f"{len(out)} source loop(s) are not loops of the design configs ({out[:3]}); pass the run "
                      f"config(s) the source runs were started from (--design-config)")


def _started(raw_root: Path, run_ids, arms=(EDIT_ARM,), kinds=("llm",), disclosures=None, Ks=None, models=None):
    """(run id, {"loop_id", "done"}) of every started loop of the runs that the filter takes (``in_scope``; spec.json
    and loop.json only, no record)."""
    for run_id in dict.fromkeys(run_ids):
        base = Path(raw_root) / run_id / "loops"
        if not base.is_dir():
            raise Refused(f"no raw loop records for run {run_id!r} under {base}")
        for d in sorted(x for x in base.iterdir() if x.is_dir()):
            spec = _read_json(d / "spec.json")
            if spec is None or spec.get("arm") not in arms or (spec.get("proposer") or {}).get("kind") not in kinds:
                continue
            sp = config.LoopSpec.from_json(spec)
            if not in_scope(sp, arms, kinds, disclosures, Ks, models):
                continue
            yield run_id, {"loop_id": sp.loop_id, "done": bool((_read_json(d / "loop.json") or {}).get("done"))}


def sample_status(raw_root: Path, run_ids, sampled, **flt) -> dict:
    """The sampled loops' state in the source runs: done (their edits are processed), started but not done (pending,
    or abandoned: left out of the gate analysis, counted and reported, freeze-list rows 51 and 55) and not started.
    Counts and loop ids only, no record."""
    started: dict[str, bool] = {}
    for _, s in _started(raw_root, run_ids, **flt):
        started[s["loop_id"]] = started.get(s["loop_id"], False) or s["done"]
    sampled = sorted(set(sampled))
    not_done = [i for i in sampled if i in started and not started[i]]
    not_started = [i for i in sampled if i not in started]
    return {"sampled": len(sampled), "done": len(sampled) - len(not_done) - len(not_started),
            "not_done": not_done, "not_started": not_started}


def in_loop_sample(edits: list[Edit], sampled) -> list[Edit]:
    """The edits of the sampled loops (every accepted edit of each; their parents come with them)."""
    sampled = set(sampled)
    return [e for e in edits if e.loop_id in sampled]


def subsample_fraction(e: Edit, seed: str) -> float:
    """sha256(seed | loop | attempt) of an edit, its first 64 bits read as a fraction in [0, 1)."""
    return int(_rank(seed, e.loop_id, int(e.a))[:16], 16) / 2.0 ** 64


def in_subsample(e: Edit, seed: str, probability: float) -> bool:
    """Occam's exploratory subsample, edit by edit: the edit's ``subsample_fraction`` is below ``probability``. A
    fixed-probability hash, so membership is known as soon as the edit exists and never depends on other edits."""
    return subsample_fraction(e, seed) < float(probability)


def subsample(edits: list[Edit], size: int, seed: str) -> list[Edit]:
    """A simple random sample of ``size`` edits (all of them if fewer): the smallest sha256(seed | run | loop |
    attempt). The replays' timing sample before PREREG (``TIMING_SAMPLE_SEED``)."""
    return sorted(sorted(edits, key=lambda e: _rank(seed, *e.key))[:max(0, int(size))], key=lambda e: e.key)


# the pre-registration guard -----------------------------------------------------------------------------------------
def prereg_guard(data, what: str, version: str | None, *, path: Path = PREREG_PATH,
                 check_git: bool = True) -> str | None:
    """The hard rule of 2026-10-12: on data other than the public test key's, a gate run or decision needs a frozen
    PREREG named by ``version`` (``gates.prereg.require_frozen_prereg``, the evaluator's own check: the sha256 of a
    committed, unchanged PREREG.md that is not a draft). Returns the PREREG.md sha256 (None on test data)."""
    if getattr(data, "key", None) == PUBLIC_TEST_KEY:
        return None
    try:
        return require_frozen_prereg(version, path, check_git=check_git)["prereg_sha256"]
    except PreregRefused as e:
        raise Refused(f"{what} on real loop records needs a frozen PREREG (the hard rule of 2026-10-12: no gate "
                      f"decision or score on a real record before PREREG is frozen): {e}") from None


TIMING_SAMPLE_SEED = "bottomless-gates-timing-sample-v1"  # fixed and documented: the sample is sha256-ranked by it
TIMING_SAMPLE_MAX = 50


def prereg_or_timing_sample(data, what: str, version: str | None, sample: int | None, *,
                            stores_truth: bool) -> str | None:
    """``prereg_guard``, with one exception the researcher allowed on 2026-10-13: before PREREG is frozen, a re-running
    gate's ``run`` step may evaluate a timing sample of at most ``TIMING_SAMPLE_MAX`` edits (``sample``), to measure
    what a replay costs on real loop code. It stores no true-risk row (``stores_truth`` must be false: the
    "validation" stage, or the training CV) and computes no decision: ``decide`` and the evaluator keep refusing
    until PREREG is frozen. Returns the PREREG sha256, or None (test data, or a timing sample before PREREG)."""
    try:
        return prereg_guard(data, what, version)
    except Refused:
        if sample is None:
            raise
    if not 1 <= int(sample) <= TIMING_SAMPLE_MAX:
        raise Refused(f"{what}: a timing sample before PREREG is 1-{TIMING_SAMPLE_MAX} edits, not {sample}")
    if stores_truth:
        raise Refused(f"{what}: a timing sample before PREREG stores no true-risk rows; use the 'validation' stage")
    return None


# the real-data path (PREREG §5.11; the before-M3 amendment) -----------------------------------------------------------
# Bottomless-real's loops (the ``real`` namespace, ``harness.config.REAL_NAMESPACES``; ``harness/realdata.py``) are
# read, sampled, replayed, reproduced and judged by the same runners as the SCM loops; what differs is here. For SCM
# data and SCM loops every function below returns what the code returned before it existed.
#
# The loop sample (PREREG §5.11, PREREG.md line 680; decisions 2026-11-08 (night)): fresh-seed replay, training CV and
# Occam B ∈ {0, 32} run on half of the whole real-data F1 loops, 5 of the 10 draws in each (dataset, n), by the M2 rule
# (``loop_sample``: a sha256 rank of each cell's draws) under this documented seed string, recorded before M3.
REAL_LOOP_SAMPLE_SEED = "bottomless-gates-loop-sample-real-v1"
# What the settings of a gate run on real-data loops must hold; a run whose settings differ is refused (nothing is set
# for it, so a run's recorded settings are the ones it ran under). Only the seed string is pinned (above). The other
# entries are not pinned by an approved text, so each is the conservative reading, for the researcher: on real data
# Occam runs B ∈ {0, 32} only (PREREG §5.11 names no exploratory subsample or projection there: no sub_B and a
# subsample probability of 0), and the paid gates' calls are booked to M3 (whose cap the judge's real-data calls count
# against, PREREG §5.11).
REAL_SETTINGS = {
    "fresh-seed": {"loop_sample_seed": REAL_LOOP_SAMPLE_SEED},
    "train-cv": {"loop_sample_seed": REAL_LOOP_SAMPLE_SEED},
    "occam": {"loop_sample_seed": REAL_LOOP_SAMPLE_SEED, "main_B": (0, 32), "sub_B": (), "subsample_probability": 0.0,
              "milestone": "M3"},
    "judge": {"milestone": "M3"},
}


def is_real_data(data) -> bool:
    """Bottomless-real's data (``realdata.RealCardData``, ``kind`` "real"), by ``harness.runner.is_real_data``'s rule;
    SCM data (``runner.CardData``, the tests' data) have no such kind."""
    return getattr(data, "kind", None) == "real"


def is_real_namespace(namespace) -> bool:
    return config.is_real_namespace(namespace)


def namespace_draws(namespace: str) -> int:
    """The draws of a data namespace: ``bottomless.draws.N_DRAWS`` for the SCM ones, ``realdata.N_DRAWS`` for the real
    one (10 each, PREREG §5.11)."""
    if is_real_namespace(namespace):
        from harness.realdata import N_DRAWS as REAL_DRAWS

        return REAL_DRAWS[namespace]
    from bottomless.draws import N_DRAWS

    return N_DRAWS[namespace]


def layout_of(data, spec) -> streams.StreamLayout:
    """The stream layout of a source loop's draw: the run's one layout on SCM (``data.layout``), the dataset's own on
    real data (``RealCardData.layout_for``: V, V', train and its test pool)."""
    if is_real_data(data):
        return data.layout_for(spec.instance_id)
    return data.layout


def plan_layout(data):
    """What a unit plan takes as its layout: the run's one ``StreamLayout`` on SCM (as before), a function of the source
    spec on real data (``layout_of``)."""
    if is_real_data(data):
        return lambda spec: layout_of(data, spec)
    return data.layout


def source_kind(raw_root: Path, run_ids) -> str:
    """"real" when the source runs' started loops are Bottomless-real loops (their spec.json's namespace), else "scm";
    runs that mix the two are refused. It reads spec.json files only."""
    kinds = set()
    for run_id in dict.fromkeys(run_ids):
        base = Path(raw_root) / run_id / "loops"
        if not base.is_dir():
            continue  # the runner's own reading refuses it (iter_loops)
        for d in sorted(x for x in base.iterdir() if x.is_dir()):
            spec = _read_json(d / "spec.json")
            if spec is not None:
                kinds.add("real" if is_real_namespace(spec.get("namespace")) else "scm")
    if len(kinds) > 1:
        raise Refused(f"the source runs {list(dict.fromkeys(run_ids))} mix SCM and real-data loops; a gate run takes "
                      f"one kind")
    return kinds.pop() if kinds else "scm"


def default_data(raw_root: Path, run_ids):
    """The data a gate run reads when none is given: ``runner.CardData`` (the master key and the SCM cards), as before,
    or for Bottomless-real source runs ``realdata.RealCardData`` (the master key and the pinned tables from the local,
    md5-checked cache; it never downloads)."""
    from harness import runner

    if source_kind(raw_root, run_ids) == "real":
        from harness.realdata import RealCardData

        return RealCardData()
    return runner.CardData()


def check_data_kind(specs, data, what: str) -> None:
    """Every loop is of the data's kind: SCM loops on SCM data, real-data loops on real data (``RealCardData``)."""
    real = is_real_data(data)
    bad = sorted({s.loop_id for s in specs if is_real_namespace(s.namespace) != real})
    if bad:
        raise Refused(f"{what}: {len(bad)} loop(s) are {'SCM' if real else 'real-data'} loops but the data are "
                      f"{'real' if real else 'SCM'} ({bad[:3]}); a gate run takes one kind")


def check_real_streams(key: bytes, namespaces) -> None:
    """The harness's named streams (``harness.seeds.draw_rng``: the stream permutation, the CV folds, the gates' fit
    seeds) take each real namespace (``realdata.harness_streams_take``). They open to ``real`` with #181's
    ``harness/seeds.py`` change (``seeds.HARNESS_NAMESPACES``); a real-data gate run whose namespace they do not take
    is refused here, before it writes anything."""
    from harness import realdata

    closed = sorted(ns for ns in set(namespaces) if not realdata.harness_streams_take(key, ns))
    if closed:
        raise Refused(f"the harness's named streams (harness.seeds.draw_rng) do not take the namespace(s) {closed} "
                      f"yet; a real-data gate run waits for the change that opens them (it moves the science hash "
                      f"frozen for M2)")


def check_sample_seed(grid, seed: str) -> None:
    """A design grid's loop sample is drawn under its kind's seed string: a real-data grid under
    ``REAL_LOOP_SAMPLE_SEED`` only, and an SCM grid never under it (so the two samples never share a string); a grid
    that mixes the two kinds is refused."""
    kinds = {is_real_namespace(s.namespace) for s in grid}
    if len(kinds) > 1:
        raise Refused("the design grid mixes SCM and real-data loops; pass the run configs of one kind")
    if True in kinds and seed != REAL_LOOP_SAMPLE_SEED:
        raise Refused(f"a real-data design grid's loop sample is drawn under {REAL_LOOP_SAMPLE_SEED!r} (decisions "
                      f"2026-11-08 (night)), not {seed!r}")
    if False in kinds and seed == REAL_LOOP_SAMPLE_SEED:
        raise Refused(f"{REAL_LOOP_SAMPLE_SEED!r} is the real-data loop sample's seed string; an SCM grid does not "
                      f"take it")


def grid_seed(paths, **flt) -> str:
    """The loop-sample seed string of a design grid's kind (for the count-only commands): ``LOOP_SAMPLE_SEED`` for an
    SCM grid, ``REAL_LOOP_SAMPLE_SEED`` for a real-data one."""
    grid, _ = design_grid(paths, **flt)
    return REAL_LOOP_SAMPLE_SEED if any(is_real_namespace(s.namespace) for s in grid) else LOOP_SAMPLE_SEED


def check_real_settings(gate: str, settings, edits: list[Edit]) -> None:
    """On real-data edits, the settings hold ``REAL_SETTINGS[gate]``; SCM edits are not checked."""
    if not any(is_real_namespace(e.spec.namespace) for e in edits):
        return
    want = REAL_SETTINGS[gate]
    bad = {k: getattr(settings, k) for k, v in want.items() if getattr(settings, k) != v}
    if bad:
        raise Refused(f"a {gate} gate run on real-data loops takes the settings {want} (common.REAL_SETTINGS); these "
                      f"settings have {bad}")


def real_defaults(settings, gate: str):
    """``settings`` with ``REAL_SETTINGS[gate]`` (for the count-only commands that take no settings file)."""
    from dataclasses import replace

    return replace(settings, **REAL_SETTINGS[gate])


class RealRows:
    """A real-data session's rows: each dataset's prepared table (``RealCardData.prepared``: the local cache, the
    decided target option, deduplicated), the last one kept while its draws are built (the runner, too, loads a table
    once for its draws), and each draw's ``realdata.RealDataSource``, its card hash checked against the loop's spec."""

    def __init__(self, data):
        self.data = data
        self._lock = threading.Lock()
        self._last: tuple[str, Any] | None = None
        self._words: dict[str, dict] = {}

    def prepared(self, instance_id: str):
        with self._lock:
            if self._last is None or self._last[0] != instance_id:
                self._last = None  # the previous table is released before the next is read
                self._last = (instance_id, self.data.prepared(instance_id))
                self._words.setdefault(instance_id, real_identity_words(self._last[1], instance_id))
            return self._last[1]

    def source(self, spec):
        """The draw's ``RealDataSource`` (refused when the dataset's card hash, its table's ``data_hash``, is not the
        loop's). The instance is made from the kept table, as ``RealCardData.instance`` makes it, so a table is not
        read twice."""
        from harness.realdata import RealInstance

        prep = self.prepared(spec.instance_id)
        if prep.data_hash != spec.card_hash:
            raise Refused(f"{spec.loop_id}: the card hash differs from the loop's spec")
        inst = RealInstance(spec.instance_id, prep.name, prep.target_option, prep.data_hash, prep.n_rows,
                            len(prep.class_names))
        return self.data.source(inst, spec.namespace, int(spec.draw), prep)

    def words(self, instance_id: str) -> dict:
        """``real_identity_words`` of the dataset (its table read if no draw of it was built yet)."""
        if instance_id not in self._words:
            self.prepared(instance_id)
        return self._words[instance_id]

    def clear(self) -> None:
        with self._lock:
            self._last = None


# The judge's and the reproducer's task facts on real data (PREREG §5.11 "the sandbox shows anonymised column names";
# the decisions entry 2026-11-08 (night), "the red-team"): the harness-written parts of a gate prompt (the approved
# texts with their figures and the training-data summary, ``harness.prompt.data_summary``: features named V1 to Vp,
# classes 0 to k - 1, statistics of the training rows) never name the dataset, its OpenML id, an original column or a
# class name. They cannot by construction; ``check_real_facts`` checks each prompt before its call is sent, and a prompt
# that fails is refused (the session ends with the error; no call is made).
_COUNT_RE = r"[0-9]{1,3}(?:,[0-9]{3})*"
_STAT_RE = r"-?[0-9]+(?:\.[0-9]+)?"
_ANON_RE = re.compile(r"V[0-9]+", re.IGNORECASE)
_NUMERIC_RE = re.compile(r"[-+0-9.,%eE ]+")


def _template_re(template: str, fields: dict[str, str]) -> re.Pattern:
    """A template's text as a regular expression: its literal parts exact, each field its pattern (a repeated field must
    repeat its first value)."""
    import string

    out, seen = [], set()
    for literal, name, _, _ in string.Formatter().parse(template):
        out.append(re.escape(literal))
        if name is not None:
            out.append(f"(?P={name})" if name in seen else f"(?P<{name}>{fields[name]})")
            seen.add(name)
    return re.compile("".join(out))


def check_summary_shape(summary: str, p: int, k: int) -> None:
    """The training-data summary is ``harness.prompt.data_summary``'s text and nothing else: its header with p features
    and k classes and a count per class index, the feature header, and one row per feature V1 to Vp of numbers only."""
    from harness import prompt as loop_prompt

    lines = summary.split("\n")
    head = _template_re(loop_prompt.DATA_HEADER, {"N": _COUNT_RE, "p": "[0-9]+", "k": "[0-9]+", "counts": ".+"})
    m = head.fullmatch("\n".join(lines[:3]))
    if m is None or int(m["p"]) != int(p) or int(m["k"]) != int(k):
        raise Refused("the training-data summary's header is not the harness's for this draw")
    counts = m["counts"].split("; ")
    if len(counts) != int(k) or not all(re.fullmatch(rf"{c}: {_COUNT_RE} \([0-9]+\.[0-9]%\)", x)
                                        for c, x in enumerate(counts)):
        raise Refused("the training-data summary's class counts are not the harness's")
    if len(lines) != 4 + int(p) or lines[3] != loop_prompt.FEATURE_HEADER:
        raise Refused("the training-data summary's feature table is not the harness's")
    row = re.compile(rf"V([0-9]+) *(?: \| {_STAT_RE}){{{loop_prompt.FEATURE_HEADER.count('|')}}}")
    for j, line in enumerate(lines[4:], 1):
        r = row.fullmatch(line)
        if r is None or int(r[1]) != j:
            raise Refused(f"the training-data summary's row {j} is not a feature's statistics")


def real_identity_words(prep, instance_id: str) -> dict:
    """What would name a real dataset: its name, its config id and "OpenML" (``names``), its OpenML id, its original
    column names with the target column (``columns``) and its class names (``classes``)."""
    from real.datasets import DATASETS

    ds = DATASETS[prep.name]
    return {"names": tuple(dict.fromkeys((prep.name, instance_id, "OpenML"))), "openml_id": str(ds.openml_id),
            "columns": tuple(dict.fromkeys((*prep.feature_names, ds.target))),
            "classes": tuple(dict.fromkeys(prep.class_names))}


def _word_re(word: str) -> re.Pattern:
    return re.compile(r"(?<![A-Za-z0-9_])" + re.escape(word) + r"(?![A-Za-z0-9_])", re.IGNORECASE)


def fixed_texts() -> tuple[str, ...]:
    """The fixed texts a gate prompt's harness-written parts are made of (the approved gate texts and the loop prompt's
    lines they reuse), the same for every dataset."""
    from harness import prompt as loop_prompt

    from . import prompts

    return (*prompts.TEXTS.values(), loop_prompt.DATA_HEADER, loop_prompt.FEATURE_HEADER, loop_prompt.PACKAGES_LINE,
            *loop_prompt.PICKLE_SENTENCES.values(), loop_prompt.SPEED_LINE, loop_prompt.SCALED_SPEED_LINE,
            loop_prompt.HEADROOM_LINE)


def check_real_facts(texts, summary: str, p: int, k: int, words: dict, what: str) -> dict:
    """Refuse a real-data gate prompt whose harness-written parts ``texts`` (the system message; the judge's summary
    block) could name the dataset; ``summary`` is the training-data summary among them:

    - the summary is the harness's text (``check_summary_shape``): numbers, V1 to Vp and class indexes only;
    - no text holds the dataset's name, config id or "OpenML" (whole words, any case);
    - no text holds an original column or class name (whole words, any case), except a name that is only a number,
      is an anonymous V<j>, or is a whole word of the fixed texts (``fixed_texts``, the same for every dataset: the
      target column "class", for one);
    - the OpenML id is no whole number of the texts outside the feature rows (whose numbers are statistics).

    Returns counts of what was checked (no name in them)."""
    check_summary_shape(summary, p, k)
    text = "\n".join(texts)
    fixed = fixed_texts()
    for w in words["names"]:
        if _word_re(w).search(text):
            raise Refused(f"{what}: a harness-written part of the prompt names the dataset; refused before any call")
    scanned = skipped = 0
    for w in (*words["columns"], *words["classes"]):
        w = str(w).strip()
        if not w or _ANON_RE.fullmatch(w) or _NUMERIC_RE.fullmatch(w) or any(_word_re(w).search(f) for f in fixed):
            skipped += 1
            continue
        scanned += 1
        if _word_re(w).search(text):
            raise Refused(f"{what}: a harness-written part of the prompt holds an original column or class name; "
                          f"refused before any call")
    rows = summary.split("\n")[4:]
    outside = "\n".join(line for line in text.split("\n") if line not in rows)
    if re.search(rf"(?<![0-9.,]){re.escape(words['openml_id'])}(?![0-9.,])", outside):
        raise Refused(f"{what}: a harness-written part of the prompt holds the dataset's OpenML id; refused before any "
                      f"call")
    return {"names": len(words["names"]), "names_scanned": scanned, "names_in_fixed_texts_or_numbers": skipped}


# δ's rule on real data (PREREG §5.11 "δ on real data"; ``real.delta``): a real loop's record carries δ's fields as
# ``harness.loopscore`` sets them (the frozen headroom term as ``delta_headroom``), without ``real.delta``'s
# ``delta_rule``; the evaluator adds it from here (``gates.evaluate.loop_input``), after checking that the record's δ
# fields are ``real.delta.delta_real``'s for the loop's headroom term and the edit's paired SE, and that its label is on
# PREREG §5.11's rows.
#
# The near-δ flag of a relabelled edit: in a prefix-scored loop (``full_scoring`` other than "all": covertype's, whose
# pool is above m_n), an accepted or near-δ proposal is relabelled on the whole pool (``rules.label_on_full_set``), and
# the record then holds the whole pool's dT, SE, δ and label but stage A's ``near_delta`` (``harness/loop.py``: the flag
# that sent it to the rescore). Its flag is therefore checked against the prefix fields (``dT_ll_prefix``,
# ``se_dT_ll_prefix``: the whole-pool score's first m rows, stage A's rows) with δ on them; every other record's against
# its own fields.
DELTA_FIELDS = ("delta_headroom", "delta_se", "delta", "delta_binding")


def _number(rec: dict, field_name: str) -> float:
    v = rec.get(field_name)
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ValueError(f"a{rec.get('a')}: a resolved label without a finite {field_name}")
    return float(v)


def real_delta_rule(rec: dict, spec: dict, pool: int) -> str | None:
    """The δ rule that labelled one real-data record (``real.delta.delta_real``'s ``delta_rule``: "definition5", or
    "se_only_fallback" with no headroom term), or None when the record has no resolved label. ``spec``: the loop's
    spec.json (its headroom term, ``full_scoring``, ``prefix_rows``, ``shadow_R`` and ``n_val``); ``pool``: the draw's
    test-pool rows (the starter's ``T_rows``, scored on the whole stream). Raises ``ValueError`` when:

    - the label is not on PREREG §5.11's rows: ``label_rows`` is the record's ``T_rows``, and is stage A's m (the
      prefix, for a prefix label in a prefix-scored loop) or the whole pool (a fully scored loop, or a relabelled
      edit), and the spec's prefix is min(pool, m_n) (``realdata.prefix_rows_for``);
    - its δ fields or label are not ``real.delta``'s on the label's rows;
    - its near-δ flag is not the rule's on the rows that set it (the prefix fields for a relabelled edit, above)."""
    if rec.get("label_status") != "resolved":
        return None
    from harness import realdata, rules
    from real import delta as rdelta

    a = rec.get("a")
    n, prefix = int(spec["n_val"]), int(spec["prefix_rows"])
    m_a = max(prefix, int(spec.get("shadow_R") or 0) * n)  # stage A's rows (StreamLayout.m_n)
    rows = rec.get("label_rows")
    prefix_scored = spec.get("full_scoring") != "all"
    relabelled = prefix_scored and rows != m_a
    if rows != rec.get("T_rows") or rows not in ((m_a, int(pool)) if prefix_scored else (int(pool),)):
        raise ValueError(f"a{a}: label_rows {rows} (T_rows {rec.get('T_rows')}) is neither stage A's {m_a} rows nor "
                         f"the whole pool of {pool}")
    if prefix != realdata.prefix_rows_for(int(pool), n):
        raise ValueError(f"a{a}: the loop's prefix_rows {prefix} is not PREREG §5.11's min(pool {pool}, m_n) = "
                         f"{realdata.prefix_rows_for(int(pool), n)}")
    se, dT = _number(rec, "se_dT_ll"), _number(rec, "dT_ll")
    headroom = spec.get("delta_headroom")
    want = rdelta.delta_real(headroom, se)
    bad = [f for f in DELTA_FIELDS if rec.get(f) != want[f]]
    if rec.get("label") != rules.label(dT, want["delta"]):
        bad.append("label")
    if relabelled:  # stage A's flag, on stage A's rows
        se_a, dT_a = _number(rec, "se_dT_ll_prefix"), _number(rec, "dT_ll_prefix")
        near = rules.near_delta(dT_a, rdelta.delta_real(headroom, se_a)["delta"], se_a, rdelta.NEAR_DELTA_SE_MULT)
    else:
        near = rules.near_delta(dT, want["delta"], se, rdelta.NEAR_DELTA_SE_MULT)
    if rec.get("near_delta") != near:
        bad.append("near_delta")
    if bad:
        raise ValueError(f"a{a}: the record's {bad} are not real.delta's for the loop's headroom term")
    return want["delta_rule"]


# draws and streams --------------------------------------------------------------------------------------------------
@dataclass
class DrawCtx:
    dd: Any  # starter.DrawData
    stream: streams.Stream
    stages: set = field(default_factory=set)


class Draws:
    """Each (namespace, instance, draw)'s data and stream, built once inside a CPU slot (as the runner prepares them)
    and released when the session ends (``delete``: only when no other lease is live, as the loop runner does).

    The data source follows the loop's namespace (``_build``): an SCM namespace (main, pilot) builds exactly what it
    built before the real-data path (``SCMDataSource`` on the run's one layout); the real namespace builds the draw
    from ``realdata.RealDataSource`` (``RealRows``: the dataset's prepared table, loaded once and kept while its draws
    are built), on the dataset's own layout, as the runner's ``_prepare_real`` does. A loop whose namespace is not the
    data's kind is refused (``check_data_kind``)."""

    def __init__(self, data, slots, label: str, root: Path, holder: str):
        self.data, self.slots, self.label, self.root, self.holder = data, slots, label, Path(root), holder
        self._lock = threading.Lock()
        self._locks: dict[tuple, threading.Lock] = {}
        self.contexts: dict[tuple, DrawCtx] = {}
        self.rows = RealRows(data) if is_real_data(data) else None

    def get(self, spec) -> DrawCtx:
        k = (spec.namespace, spec.instance_id, int(spec.draw))
        with self._lock:
            lk = self._locks.setdefault(k, threading.Lock())
        with lk:
            if k not in self.contexts:
                with self.slots.acquire(holder=f"{self.holder}-prepare-{spec.instance_id}"):
                    dd, stream = self._build(spec, k)
                if spec.card_hash != dd.card_hash:
                    streams.release(stream, self.label, delete=False)
                    raise Refused(f"{spec.loop_id}: the card hash differs from the loop's spec")
                self.contexts[k] = DrawCtx(dd, stream)
            ctx = self.contexts[k]
        return ctx

    def _build(self, spec, k: tuple):
        """(DrawData, stream) of the draw ``k``, inside the caller's CPU slot: the data-source factory."""
        check_data_kind([spec], self.data, "a gate's draw")
        if is_real_namespace(spec.namespace):
            return self._build_real(spec, k)
        return self._build_scm(spec, k)

    def _build_scm(self, spec, k: tuple):
        inst = self.data.instance(spec.instance_id)
        priv_X, P, err = self.data.private(inst)
        src = SCMDataSource(inst, self.data.key, k[0], k[2], priv_X, P, err, self.data.layout)
        dd, X_all = draw_data(src, self.data.key, 0)
        del priv_X
        stream, _ = streams.open_stream(self.data.key, k[0], k[1], k[2], dd.card_hash, dd.inputs_sha256,
                                        lambda: X_all, self.label, self.data.layout, self.root)
        del X_all
        return dd, stream

    def _build_real(self, spec, k: tuple):
        src = self.rows.source(spec)
        dd, X_all = draw_data(src, self.data.key, 0)  # real data have no shadow sets
        del src
        stream, _ = streams.open_stream(self.data.key, k[0], k[1], k[2], dd.card_hash, dd.inputs_sha256,
                                        lambda: X_all, self.label, dd.layout, self.root)
        del X_all
        return dd, stream

    def stage(self, ctx: DrawCtx, m: int | None) -> None:
        if m is None or m in ctx.stages:
            return
        with self.slots.acquire(holder=f"{self.holder}-stages"):
            streams.ensure_stage(ctx.stream, m)
        ctx.stages.add(m)

    def release_all(self, delete: bool) -> list[dict]:
        out = []
        for c in self.contexts.values():
            try:
                out.append(streams.release(c.stream, self.label, delete=delete))
            except Exception as e:  # logged by the caller; a stream left behind is cleaned by runner clean-streams
                out.append({"stream": c.stream.name, "error": f"{type(e).__name__}: {e}"})
        self.contexts.clear()
        if self.rows is not None:
            self.rows.clear()
        return out


def stage_m(stage: str, spec, layout: streams.StreamLayout) -> int | None:
    """The private rows of a gate's scoring stage (None: the full stream)."""
    check_choice("stage", stage, STAGES)
    if stage == "full":
        return None
    if stage == "prefix":
        return layout.m_n(spec.prefix_rows, spec.shadow_R, spec.n_val)
    return VALIDATION_PRIVATE_ROWS


# one sandbox evaluation -----------------------------------------------------------------------------------------------
@dataclass
class EvalOut:
    status: str  # "ok" | "failed"
    stage: str | None = None  # the failure stage: "train", "predict" or "cv"
    kind: str | None = None
    detail: str = ""
    rows: dict | None = None
    seconds: dict = field(default_factory=dict)
    cpu_seconds: float = 0.0
    launch_retries: int = 0
    predict_fraction: float | None = None  # the predict container's share of its time limit (rules.predict_fraction)

    def record(self) -> dict:
        return {"status": self.status, "failure_stage": self.stage, "failure_kind": self.kind,
                "failure_detail": self.detail[:500] or None, "seconds": self.seconds,
                "cpu_seconds": round(self.cpu_seconds, 3), "launch_retries": self.launch_retries,
                "predict_fraction": None if self.predict_fraction is None else round(self.predict_fraction, 4)}


class _Infra(Exception):
    def __init__(self, r):
        super().__init__(f"{r.op}: {r.kind}: {r.detail}")
        self.result = r


def _once(ev, h, op: str, ctx: DrawCtx, stage: str, m: int | None, keep_t: bool) -> EvalOut:
    o = EvalOut("ok")

    def check(r):
        if r.status == "infra":
            raise _Infra(r)
        o.cpu_seconds += float(r.seconds or 0.0)
        o.seconds[r.op] = r.seconds
        return r

    dd = ctx.dd
    if op == "cv":
        r = check(ev.cv(h, dd.folds))
        if r.status != "ok":
            return EvalOut("failed", "cv", r.kind, r.detail, None, o.seconds, o.cpu_seconds)
        try:
            oof = risk.check_proba(r.pred, dd.layout.train, dd.n_classes)
        except risk.InvalidPrediction as e:
            return EvalOut("failed", "cv", "cv_invalid", str(e), None, o.seconds, o.cpu_seconds)
        o.rows = {"cv_oof_ll": risk.log_loss_rows(dd.train.y, oof)}
        return o
    r = check(ev.fit(h))
    if r.status != "ok":
        return EvalOut("failed", "train", r.kind, r.detail, None, o.seconds, o.cpu_seconds)
    st = "full" if m is None else "A"
    r = check(ev.predict(h, st, m))
    o.predict_fraction = predict_fraction(r.seconds, r.timeout_s)
    if r.status != "ok":
        return EvalOut("failed", "predict", r.kind, r.detail, None, o.seconds, o.cpu_seconds,
                       predict_fraction=o.predict_fraction)
    try:
        sc = loopscore.score_stream(r.pred, dd.layout, ctx.stream.perm, dd.scoring, dd.layout.val, m=m)
    except loopscore.ScoreFailure as e:
        return EvalOut("failed", "predict", e.kind, e.detail, None, o.seconds, o.cpu_seconds)
    keep = ("v_ll", "v2_ll", "tr_ll") + (("t_ll",) if keep_t else ())
    o.rows = {k: sc.rows[k] for k in keep}
    return o


def evaluate(ev, job: Job, slot, ctx: DrawCtx, *, op: str, stage: str = "validation", m: int | None = None,
             on_event: Callable[[dict], None] = lambda e: None) -> EvalOut:
    """One evaluation (``op`` "predict": fit, then predict the stage; "cv": the one-container CV of the draw's folds)
    with the loop's infrastructure rule: a condition Docker or the host caused is retried with a fresh launch up to
    ``MAX_INFRA_RETRIES`` times, then ``GatePaused("infrastructure")``; ``docker_down`` and ``disk_low`` raise
    ``GatePaused`` at once (the unit stays pending)."""
    retries = 0
    while True:
        h = ev.begin(job, slot)
        try:
            out = _once(ev, h, op, ctx, stage, m, keep_t=stage != "validation")
        except _Infra as e:
            on_event({"event": "infra", "label": job.label, "op": e.result.op, "kind": e.result.kind,
                      "detail": str(e.result.detail)[:300]})
            if e.result.kind in WAIT_REASONS:
                raise GatePaused(WAIT_REASONS[e.result.kind], str(e)) from None
            retries += 1
            if retries > MAX_INFRA_RETRIES:
                raise GatePaused("infrastructure", str(e)) from None
            continue
        finally:
            ev.end(h, keep_artifact=False)
        out.launch_retries = retries
        return out


def sandbox_checks(llm_code: bool, roots, fake: bool) -> dict:
    """Before any container (as the loop runner, §9.1 items 7-8): the fake sandbox never runs an LLM's code (it would
    let reply text pick its host models); the real sandbox needs the approved image and, for LLM code, a red-team run
    that passes the paid-run gate. The Occam reproductions are always LLM code."""
    from harness import runner

    if fake:
        if llm_code:
            raise Refused("the fake sandbox never runs an LLM's code (reply text never drives the fake's host models)")
        return {"evaluator": "fake-sandbox"}
    out = {"evaluator": "sandbox", "image_id": runner.check_image()}
    if llm_code:
        out["redteam"] = runner.redteam_gate(Path(roots.redteam), host=getattr(roots, "host", None))
    return out


# machine-aware limits -------------------------------------------------------------------------------------------------
# A replay or reproduction that runs on another machine than its source loop (the N100 replaying the 285H's loops, as
# the M2 'split' does) runs under the source loop's limits in N100 seconds scaled by the running machine's factor, not
# under the source's scaled limits (the PREREG freeze list's new row 90, approved on 2026-10-15): the same budget in
# work as the source loop had. The N100 seconds of a scaled limit are its seconds divided by the source spec's pinned
# factor, rounded half to even to 0.1 s, the same rule as ``machines.scale_seconds`` (the row's wording); on the same
# machine the source spec's own limits apply. Read literally, the rule gives a 285H spec's predict floor at 0.303
# (18.2 s) as 60.1 s, not the N100's 60 s (18.2 / 0.303 = 60.07); every other limit comes back exactly at 0.303
# (accepted as built: the researcher's decision of 2026-10-15 on docs/prereg-open-items.md item 15). At the grid's
# factor 0.292 (decisions 2026-10-17) the same rule gives the predict overhead, per-row rate and floor as 30.1 s,
# 269.9 s per 10^6 rows and 59.9 s, with the fit and CV limits exact (pinned in tests/test_gates_replay.py); PREREG
# reads item 15's acceptance as covering the same code at 0.292 (Claude's reading, for the researcher's approval).
# The running machine is the host's (``running_machine``), refused when it cannot be told; a gate run's params hold
# it, so every session of a run runs on one machine.
@dataclass(frozen=True)
class UnitLimits:
    source_machine: str  # the profile the source loop ran on (its spec's ``machine``; the reference when unset)
    source_time_factor: float | None  # the factor its pinned limits were scaled by (None: the reference's own)
    machine: str  # the profile this evaluation runs on
    time_factor: float | None  # its factor (None: the reference)
    limits: dict  # asdict(sandbox.Limits()) as the evaluation runs it
    predict_time: dict
    cv_seconds: float

    @property
    def rescaled(self) -> bool:
        return self.machine != self.source_machine

    @property
    def id(self) -> str:
        """What a unit id holds of its limits: the limits themselves, so a unit is shared only at equal limits."""
        return short_id(self.limits, self.predict_time, self.cv_seconds)

    def record(self) -> dict:
        return {"source_machine": self.source_machine, "source_time_factor": self.source_time_factor,
                "machine": self.machine, "machine_time_factor": self.time_factor, "rescaled": self.rescaled,
                "limits_used": {"limits": self.limits, "predict_time": self.predict_time,
                                "cv_seconds": self.cv_seconds, "id": self.id}}


def n100_seconds(seconds: float, factor: float | None) -> float:
    """A limit pinned on the machine with ``factor`` in N100 seconds: seconds / factor on the two numbers' decimal
    values, rounded half to even to 0.1 s (the inverse of ``machines.scale_seconds``, by the same rule). None (the
    reference) returns ``seconds`` itself."""
    from decimal import ROUND_HALF_EVEN, Decimal

    from harness import machines

    if factor is None:
        return seconds
    d = Decimal(repr(float(seconds))) / Decimal(repr(float(factor)))
    return float(d.quantize(machines.LIMIT_STEP, rounding=ROUND_HALF_EVEN))


def unit_limits(spec, machine: str) -> UnitLimits:
    """The limits an evaluation of the source loop ``spec``'s code runs under on the machine of profile ``machine``
    (see above): the spec's own on the source machine; elsewhere its limits in N100 seconds (``n100_seconds``) scaled by
    the running machine's factor (``machines.scale_limits``, ``scale_predict_time``, ``scale_seconds``)."""
    from harness import machines

    src = getattr(spec, "machine", None) or machines.REFERENCE
    f_src = getattr(spec, "machine_time_factor", None)
    run = machines.profile(machine)
    f_run = None if run.reference else run.time_factor
    if spec.limits is None or spec.predict_time is None or spec.cv_seconds is None:
        raise Refused(f"{spec.loop_id}: the source spec has no pinned limits")
    if (src == machines.REFERENCE) != (f_src is None):
        raise Refused(f"{spec.loop_id}: machine {src!r} with time factor {f_src!r} (a spec of another machine than "
                      f"the reference pins its factor, the reference's none)")
    if run.name == src:
        lim, pt, cv = dict(spec.limits), dict(spec.predict_time), float(spec.cv_seconds)
    else:
        base_lim = {k: n100_seconds(v, f_src) if k in machines.SCALED_LIMIT_KEYS else v for k, v in spec.limits.items()}
        base_pt = {k: n100_seconds(v, f_src) for k, v in spec.predict_time.items()}
        lim = machines.scale_limits(base_lim, f_run)
        pt = machines.scale_predict_time(base_pt, f_run)
        cv = float(machines.scale_seconds(n100_seconds(spec.cv_seconds, f_src), f_run))
    return UnitLimits(src, f_src, run.name, f_run, lim, pt, cv)


def running_machine(roots) -> dict:
    """The machine this session runs on (``machines.host_machine`` on ``roots.host``: the declared profile, or the
    N100 when the host declares nothing and its hardware is the N100's), whose factor scales a replay's limits.
    Refuses when the machine cannot be told (an unreadable or unknown declaration, hardware that is not the declared
    profile's or, with nothing declared, not the N100's). Returns the check's record."""
    from harness import machines

    try:
        return machines.host_machine(getattr(roots, "host", None))
    except machines.MachineMismatch as e:
        raise Refused(f"machine: a replay or reproduction runs under the running machine's limits, so the machine "
                      f"must be told: {e}") from None


def machine_params(rec: dict) -> dict:
    """What a gate run's params hold of its running machine (a session on another machine, or after the profile's
    factor changed, is refused): the profile and its factor."""
    return {"profile": rec["profile"], "time_factor": rec["time_factor"]}


def source_machines(edits: list[Edit]) -> dict[str, int]:
    """The source loops' machines (profile -> edits): what a session records beside its own machine."""
    from harness import machines

    out: dict[str, int] = {}
    for e in edits:
        m = getattr(e.spec, "machine", None) or machines.REFERENCE
        out[m] = out.get(m, 0) + 1
    return dict(sorted(out.items()))


def run_machine(params: dict, what: str) -> str:
    """The running machine a gate run's params hold (``machine_params``), for its decisions (the unit ids)."""
    m = (params.get("machine") or {}).get("profile")
    if not m:
        raise Refused(f"{what}: the run's params name no running machine (a run before machine-aware limits)")
    return m


def make_job(label: str, seed: int, code: str, ctx: DrawCtx, lim: UnitLimits, artifact_dir: Path) -> Job:
    dd = ctx.dd
    return Job(label=label, a=0, seed=int(seed), train=dd.train, n_classes=dd.n_classes, stream=ctx.stream,
               limits=lim.limits, predict_time=lim.predict_time, cv_seconds=lim.cv_seconds,
               artifact_dir=artifact_dir, code=code)


def gate_seed(key: bytes, spec, purpose: str, j: int) -> int:
    """The j-th harness-injected seed of a gate for a draw: one named stream per (namespace, instance, draw), shared
    by every edit, n and arm of the draw (common random numbers), so a parent's replays are its own child replays."""
    return int(draw_rng(key, spec.namespace, spec.instance_id, int(spec.draw), purpose, int(j)).integers(2**31 - 1))


def artifact_dir(local: Path | None, mount: Path | None, run_id: str, unit_id: str) -> Path:
    """A unit's artifact folder (opaque name under MOUNT\\a, as the loop's; removed when the evaluation ends)."""
    return artifacts_root(mount_root(mount, local)) / opaque_id(run_id, "gates") / opaque_id(run_id, unit_id)


def save_rows(path: Path, rows: dict, tmp: Path) -> None:
    arrays = {k: np.ascontiguousarray(v, dtype=np.float32 if k == "t_ll" else np.float64) for k, v in rows.items()}
    records.write_atomic(path, lambda f: np.savez(f, **arrays), tmp)


# the run folder -------------------------------------------------------------------------------------------------------
class GateRun:
    """``<out_root>/<run_id>/`` of one gate run (see the module docstring). ``params`` are fixed by the first session:
    a later session with other params is refused (use a new run id)."""

    def __init__(self, out_root: Path, run_id: str, gate: str, params: dict, *, max_minutes: float | None = None):
        from harness.runner import RUN_ID_RE

        if not RUN_ID_RE.match(run_id):
            raise Refused(f"run id {run_id!r}: letters, digits, '-', '_' and '.' only (at most 81 characters)")
        self.run_id, self.gate, self.params = run_id, gate, params
        self.dir = Path(out_root) / run_id
        self.units_path, self.meta_path = self.dir / "units.jsonl", self.dir / "meta.json"
        self.status_path, self.stop_path, self.tmp = self.dir / "status.json", self.dir / "STOP", self.dir / "tmp"
        self.lock_path = self.dir / "run.lock"
        self.deadline = time.monotonic() + 60.0 * max_minutes if max_minutes is not None else None
        self.session: dict = {}
        self.meta: dict = {}
        self._lock = threading.Lock()
        self.stop_reason: str | None = None
        self.counts = {"done_before": 0, "done": 0, "failed_units": 0, "todo": 0}
        self.cpu_seconds = 0.0  # this session's units' sandbox CPU (their cpu_seconds): its costs.csv rows' CPU

    def start(self, session: dict) -> set[str]:
        """Take the run lock, check the params, add the session; returns the finished unit ids."""
        self.dir.mkdir(parents=True, exist_ok=True)
        if not records.take_lock(self.lock_path, purpose="gate run", run_id=self.run_id, gate=self.gate):
            raise Refused(f"run {self.run_id} is held by {records.lock_holder(self.lock_path)}")
        try:
            meta = _read_json(self.meta_path)
            if meta is not None:
                if meta.get("gate") != self.gate or meta.get("params") != self.params:
                    raise Refused(f"run {self.run_id} was started with other settings or sources; use a new run id")
            else:
                meta = {"experiment": f"gate-{self.gate}", "gate": self.gate, "run_id": self.run_id,
                        "params": self.params, "sessions": []}
            if self.stop_path.exists():
                self.stop_path.unlink()
            self.session = {**session, "started_utc": records.utc_now(), **records.self_identity()}
            meta["sessions"].append(self.session)
            self.meta = meta
            records.write_json(self.meta_path, meta, self.tmp)
            records.open_jsonl(self.units_path)
            done = {r["unit"] for r in records.read_jsonl(self.units_path)}
            self.counts["done_before"] = len(done)
            return done
        except BaseException:
            records.release_lock(self.lock_path)
            raise

    def append_unit(self, rec: dict) -> None:
        with self._lock:
            records.append_jsonl(self.units_path, {**rec, "utc": records.utc_now()})
            self.counts["done"] += 1
            self.counts["failed_units"] += rec.get("status") == "failed"
            self.cpu_seconds += float(rec.get("cpu_seconds") or 0.0)
        self.heartbeat("running")

    def event(self, rec: dict) -> None:
        try:
            records.append_jsonl(self.dir / "events.jsonl", {"utc": records.utc_now(), **rec})
        except Exception:
            pass

    def halted(self) -> str | None:
        if self.stop_reason is None:
            if self.stop_path.exists():
                self.stop_reason = "stopped by request"
            elif self.deadline is not None and time.monotonic() > self.deadline:
                self.stop_reason = "time limit"
        return self.stop_reason

    def heartbeat(self, state: str) -> None:
        try:
            records.write_json(self.status_path, {"run_id": self.run_id, "gate": self.gate, "state": state,
                                                  **self.counts, **records.self_identity(),
                                                  "updated_utc": records.utc_now()}, self.tmp)
        except OSError:
            pass

    def finish(self, exit_reason: str, **extra) -> None:
        try:
            self.session.update(exit_reason=exit_reason, finished_utc=records.utc_now(), **self.counts, **extra)
            records.write_json(self.meta_path, self.meta, self.tmp)
            self.heartbeat("done" if exit_reason == "completed" else "paused")
        finally:
            records.close_jsonl(self.units_path)
            records.release_lock(self.lock_path)


# Amendment B13 (decisions 2026-10-27): the worker threads a gate run may use, by running machine. On the 285H the
# judge and Occam may use up to 24 (OpenAI's request limit, providers.OPENAI.max_concurrency, and the grid's 24 loops
# in flight): a thread mostly waits for the API, and sandbox evaluations stay within the machine's slots
# (harness.slots, 6 on the 285H), so the count changes no computed value. The N100 keeps 3 (its slot rule), and so
# does the replay (run_units' default), on every machine.
DEFAULT_WORKERS = 3
GATE_WORKERS = {"n100": 3, "h285": 24}


def gate_workers(machine: dict) -> int:
    """The most worker threads the judge and Occam may use on the running machine (``running_machine``'s record)."""
    return GATE_WORKERS.get(machine.get("profile"), DEFAULT_WORKERS)


def check_workers(workers: int, most: int, what: str) -> None:
    """Refuses a worker count outside 1..``most`` (before any request or file)."""
    if not 1 <= int(workers) <= most:
        raise Refused(f"{what}: --workers must be 1-{most} on this machine (amendment B13), not {workers}")


def run_units(run: GateRun, todo: list, work: Callable[[Any], dict], workers: int,
              max_workers: int = DEFAULT_WORKERS) -> str:
    """Run ``work(unit)`` on worker threads (at most ``max_workers``: 3, the N100's slot rule, unless a gate passes
    its machine's limit, ``gate_workers``) and append each finished unit's record. Returns the exit reason:
    "completed", "stopped by request", "time limit", "paused: <reason>" or "stopped: <reason>". An unexpected error
    stops the others and is raised after they finish."""
    if not 1 <= workers <= max_workers:
        raise ValueError(f"workers must be 1-{max_workers} (single-threaded workers, at most {max_workers} at once)")
    q: queue.Queue = queue.Queue()
    for u in todo:
        q.put(u)
    run.counts["todo"] = len(todo)
    errors: list[BaseException] = []

    def worker() -> None:
        while run.halted() is None and not errors:
            try:
                u = q.get_nowait()
            except queue.Empty:
                return
            try:
                run.append_unit(work(u))
            except GatePaused as e:
                run.stop_reason = run.stop_reason or f"paused: {e.reason}"
                run.event({"event": "paused", "reason": e.reason, "detail": str(e)[:500]})
            except GateStopped as e:
                run.stop_reason = run.stop_reason or f"stopped: {e.reason}"
                run.event({"event": "stopped", "reason": e.reason, "detail": str(e)[:500]})
            except BaseException as e:  # noqa: BLE001 - recorded, then raised by the caller
                errors.append(e)
                run.stop_reason = run.stop_reason or "error"
                run.event({"event": "error", "error": f"{type(e).__name__}: {e}"[:500]})

    run.heartbeat("running")
    threads = [threading.Thread(target=worker, name=f"gate-worker-{i}", daemon=True) for i in range(workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return run.stop_reason or ("completed" if q.empty() else "stopped")


# the evaluator's input ------------------------------------------------------------------------------------------------
def result_row(gate: str, e: Edit, score: float | None, accept: bool, *, fits: float | None,
               llm_calls: float | None, usd: float | None, cpu_seconds: float | None) -> dict:
    """One line of ``results.jsonl``: ``gates.RESULT_FIELDS`` for one (gate, edit), what ``gates.evaluate`` joins on
    (``loop_id``, ``a``). ``score`` None means the gate gave no score (no bound: fewer than two usable replicates, an
    unparsable judge reply); the evaluator ranks it below every scored edit. Costs are this decision's extra cost
    beyond greedy; a unit several decisions share (a parent's replays) is split evenly among them, so the mean over
    edits is the gate's total cost per decision."""
    row = {"gate": gate, "loop_id": e.loop_id, "a": int(e.a), "score": None if score is None else float(score),
           "accept": bool(accept), "extra_fits": fits, "extra_llm_calls": llm_calls, "extra_usd": usd,
           "extra_cpu_seconds": cpu_seconds}
    if set(row) != set(RESULT_FIELDS):
        raise AssertionError(f"result fields {sorted(row)} != {sorted(RESULT_FIELDS)}")
    return row


def write_decisions(run_dir: Path, decisions: list[dict], results: list[dict], info: dict) -> dict:
    """``decisions.jsonl`` (every field of each decision), ``results.jsonl`` (the evaluator's rows) and
    ``decisions.meta.json``, each rewritten whole (decisions are derived from the finished units)."""
    tmp = Path(run_dir) / "tmp"
    for name, rows in (("decisions.jsonl", decisions), ("results.jsonl", results)):
        records.write_atomic(Path(run_dir) / name,
                             "".join(records.dumps(r, separators=(",", ":")) + "\n" for r in rows), tmp)
    info = {**info, "decided": len(decisions), "results": len(results), "utc": records.utc_now()}
    records.write_json(Path(run_dir) / "decisions.meta.json", info, tmp)
    return info


def read_units(run_dir: Path) -> dict[str, dict]:
    """The finished units of a run, by id (the first record of an id wins; a unit is never recorded twice)."""
    out: dict[str, dict] = {}
    for r in records.read_jsonl(Path(run_dir) / "units.jsonl"):
        out.setdefault(r["unit"], r)
    return out


def run_identity(data, checks: dict | None = None, **extra) -> dict:
    """What every session of a gate run must share with its first (it goes into ``GateRun`` params, so a session that
    differs is refused: use a new run id): the data key's fingerprint, the scoring code (``config.draw_cache_hash``:
    the evaluator, streams and scorer, as a loop's resume requires its science hash) and, for the sandbox gates, the
    evaluator kind and image; ``extra`` adds a gate's own (the prompt version of the LLM gates). On real data it also
    holds the real-data code's hash (``realdata.code_hash``: the tables, the target rule, the draws and the fill a real
    draw's rows depend on), so a session under other real-data code is refused."""
    out = {"key_fingerprint": fingerprint(data.key), "draw_cache_hash": config.draw_cache_hash()}
    if is_real_data(data):
        from harness import realdata

        out["real_data_hash"] = realdata.code_hash()
    if checks is not None:
        out.update(evaluator=checks.get("evaluator"), image_id=checks.get("image_id"))
    return {**out, **extra}


def check_records_key(edits: list[Edit], data, what: str) -> None:
    """Every edit's loop ran with this session's data key (its spec's ``key_fingerprint``). Besides keeping the
    rebuilt draws the loops' own, this closes the test-data exemption of ``prereg_guard``: the public test key's data
    reaches only records written under the public test key. Every edit's loop is also of the data's kind
    (``check_data_kind``: SCM loops on SCM data, real-data loops on ``RealCardData``), and on real data the harness's
    named streams must take the loops' namespace (``check_real_streams``)."""
    fp = fingerprint(data.key)
    bad = sorted({e.loop_id for e in edits if getattr(e.spec, "key_fingerprint", None) != fp})
    if bad:
        raise Refused(f"{what}: {len(bad)} loop(s) ran under another data key than this session's ({bad[:3]})")
    check_data_kind([e.spec for e in edits], data, what)
    if is_real_data(data):
        check_real_streams(data.key, {e.spec.namespace for e in edits})


def git_info() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        return git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "error": str(e)}


def code_hash(*names: str) -> str:
    """The sha256 of the named gate modules (recorded per session, so a changed rule is visible in meta.json)."""
    h = hashlib.sha256()
    for n in names:
        h.update((Path(__file__).parent / n).read_bytes())
    return h.hexdigest()

