"""G3's first step: B6's stop conditions as one check (runbook section 3, gap 4; R49 on the SCM side;
``docs/g3-interface.md`` section 5.4; ``PREREG.md:1532``).

B6 (amendment of 2026-10-23): "Claude stops and asks before any H3 or τ statistic is read if, after the run, the
confirmatory run-id list changes (e.g. an approved replacement finishing later), a pending loop becomes done, or a
later decide changes a ranked gate's result rows (rows of the exploratory Occam B ∈ {16, 64} do not count)." The G3
runner (``analysis/g3_runner.py``) runs this check twice: alone at A3 (``g3_runner b6-check``) and as the single run's
first step, refusing on any false line. Three true-or-false lines, each from the interface's text:

1. ``run_id_list_unchanged``: the SCM export's ``input_runs`` and the run-id list's ``b6.input_runs`` both equal B6's
   recorded list, ``["m2-f1-grid"]`` (``B6_INPUT_RUNS``; decisions ``:5034``, "No replacement exists"), and the run-id
   list holds no replacement in a grid cell (a replacement whose replaced loop is in one of B6's input runs, or whose
   replaced loop id is a loop of the design grid).
2. ``no_pending_loop_became_done``: each grid loop's state now, built as ``post_freeze.designed_edit_sets`` builds it
   on ``b6.input_runs`` and ``b6.design_config`` (the evaluator's default settings and loop-sample seed, as B6's
   evaluation ran), written as one canonical JSON object per loop (sorted keys, no spaces, LF; the fields
   ``STATE_FIELDS``), sorted by ``loop_id``, has the sha256 ``b6.loop_list_sha256``. The form is
   ``analysis/b1_check.py``'s state list (``STATE_FIELDS``, ``observed_states`` and ``state_lines``, lines 320 and
   654-668), rebuilt here, not imported or run: ``b1_check``'s re-runs belong to a checkout at ``626bd5a``
   (``PREREG.md:1676``).
3. ``ranked_rows_unchanged``: for each run of ``b6.gate_runs``, the multiset of the rows of ranked gates
   (``post_freeze.RANKED``: the ten of PREREG section 7.2, so the exploratory Occam B ∈ {16, 64} rows, whose gates are
   ``occam_B16`` and ``occam_B64``, are left out) in its current ``results.jsonl`` (the file ``--current`` names for
   that run), each row as canonical JSON, equals that of its B6 copy, and the copy's own sha256 is
   ``b6.copies["<run>/results.jsonl"]``.

A library: it reads loop states (``designed_edit_sets``: spec.json, loop.json's done flag, the accepted flag, label
status and the rows' keys) and the result files' rows; it prints nothing. ``check`` returns the three booleans with a
detail list for ``errors.txt``; the caller prints only the fixed lines (``LINES``).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

LF = "\n"
REPO = Path(__file__).resolve().parent.parent
# B6's recorded input runs (interface 5.4 condition 1; decisions :5030-5040, :5034 "No replacement exists")
B6_INPUT_RUNS = ("m2-f1-grid",)
# analysis/b1_check.py:320: the per-loop state list's fields
STATE_FIELDS = ("loop_id", "run_id", "instance_id", "namespace", "draw", "n", "in_sample", "state")
CONDITIONS = ("run_id_list_unchanged", "no_pending_loop_became_done", "ranked_rows_unchanged")
# the console's three fixed lines (Claude's choice for their words), in CONDITIONS' order
LINES = {"run_id_list_unchanged": "b6 run-id list unchanged",
         "no_pending_loop_became_done": "b6 no pending loop became done",
         "ranked_rows_unchanged": "b6 ranked gates' result rows unchanged"}
RESULTS_FILE = "results.jsonl"


class B6Refused(ValueError):
    """The check cannot be made as asked (a --current run missing or extra, a design config that does not load):
    the caller refuses or stops and asks; the message names what."""


@dataclass
class B6Result:
    """The three conditions (``CONDITIONS``), the designed sets they were built on (``designed_edit_sets``' result, for
    the runner's H3 readings, which take B1's check on the same designed sets) and the detail behind each false line
    (for ``errors.txt`` only)."""
    lines: dict
    designed: dict | None
    loop_list_sha256: str | None
    detail: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(self.lines.get(c) is True for c in CONDITIONS)


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canon(obj) -> str:
    """Canonical JSON (sorted keys, no spaces), as ``analysis/b1_check.py``'s ``state_lines`` writes a row."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def resolve_config(path: str | Path, *, roots: Sequence[Path] = ()) -> Path:
    """A design config named in the run-id list: an absolute path as it is; a relative one under the first of
    ``roots`` that holds it (the dry run passes its synthetic root), else under the repository."""
    p = Path(path)
    if p.is_absolute():
        return p
    for r in roots:
        if (Path(r) / p).is_file():
            return Path(r) / p
    return REPO / p


# condition 2: the per-loop state list ------------------------------------------------------------------------------------
def designed_sets(raw_root: Path, input_runs: Sequence[str], design_config: Path) -> dict:
    """``post_freeze.designed_edit_sets`` on B6's input runs and design config, with the evaluator's defaults (the
    SCM evaluation's settings and ``gates.common.LOOP_SAMPLE_SEED``), as B6's evaluation and its entry built them."""
    from analysis import post_freeze as pf

    return pf.designed_edit_sets(Path(raw_root), list(input_runs), [Path(design_config)])


def state_rows(designed: Mapping) -> list[dict]:
    """Each grid loop's state as ``STATE_FIELDS`` rows, sorted by loop_id (``b1_check.observed_states``' form)."""
    return sorted(({f: getattr(lp, f) for f in STATE_FIELDS} for lp in designed["loops"]), key=lambda r: r["loop_id"])


def state_lines(rows: Sequence[Mapping]) -> bytes:
    """One canonical JSON object per row, in the given order, UTF-8, LF (``b1_check.state_lines``' form)."""
    return b"".join((canon(dict(r)) + LF).encode("utf-8") for r in rows)


def loop_list_sha256(designed: Mapping) -> str:
    return _sha_bytes(state_lines(state_rows(designed)))


# condition 3: the ranked gates' rows -------------------------------------------------------------------------------------
def ranked_rows(path: Path) -> Counter:
    """The multiset of a result file's rows of ranked gates (``post_freeze.RANKED``), each as canonical JSON. A row
    without a gate, or a line that is not a JSON object, raises (the caller stops and asks)."""
    from analysis import post_freeze as pf

    out: Counter = Counter()
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or "gate" not in row:
            raise ValueError(f"{Path(path).name} line {i + 1}: not a result row with a gate")
        if str(row["gate"]) in pf.RANKED:
            out[canon(row)] += 1
    return out


def copy_key(run: str) -> str:
    """The run-id list's ``b6.copies`` key of a gate run's result file."""
    return f"{run}/{RESULTS_FILE}"


def check_current(gate_runs: Mapping[str, str], current: Mapping[str, Path]) -> None:
    """``--current RUN=FILE``: once for each run of ``b6.gate_runs`` and for no other (interface 5.1); refused
    otherwise."""
    want, have = set(gate_runs), set(current)
    if want != have:
        raise B6Refused(f"--current names runs {sorted(have)}, not b6.gate_runs {sorted(want)} (missing "
                        f"{sorted(want - have)}, extra {sorted(have - want)})")


# the check ----------------------------------------------------------------------------------------------------------------
def check(b6: Mapping, replacements: Sequence[Mapping], *, export_input_runs: Sequence[str] | None, raw_root: Path,
          current: Mapping[str, Path], copies_root: Path, config_roots: Sequence[Path] = ()) -> B6Result:
    """The three conditions (module docstring). ``b6``: the run-id list's ``b6`` block; ``replacements``: its
    ``replacements``; ``export_input_runs``: the SCM export's ``input_runs`` (its index's); ``current``: each gate run's
    current results.jsonl; ``copies_root``: the folder holding B6's copies under their ``b6.copies`` keys. A
    ``--current`` set that is not ``b6.gate_runs`` raises ``B6Refused``; an error building the designed sets
    propagates (the caller stops and asks). Each condition is computed whatever the others give."""
    check_current(b6["gate_runs"], current)
    detail: list[str] = []
    design_config = resolve_config(b6["design_config"], roots=config_roots)
    designed = designed_sets(raw_root, b6["input_runs"], design_config)
    grid_ids = {lp.loop_id for lp in designed["loops"]}

    # 1. the run-id list
    want = list(B6_INPUT_RUNS)
    c1 = True
    if list(export_input_runs or []) != want:
        c1 = False
        detail.append(f"condition 1: the SCM export's input_runs are {list(export_input_runs or [])}, not {want}")
    if list(b6.get("input_runs") or []) != want:
        c1 = False
        detail.append(f"condition 1: the run-id list's b6.input_runs are {b6.get('input_runs')}, not {want}")
    for rep in replacements or []:
        run, _, loop = str(rep.get("replaces", "")).partition("/")
        if run in want or loop in grid_ids or str(rep.get("loop_id")) in grid_ids:
            c1 = False
            detail.append(f"condition 1: a replacement in a grid cell: {dict(rep)}")

    # 2. the per-loop state list
    sha = loop_list_sha256(designed)
    c2 = sha == b6.get("loop_list_sha256")
    if not c2:
        detail.append(f"condition 2: the per-loop state list's sha256 is {sha}, not b6.loop_list_sha256 "
                      f"{b6.get('loop_list_sha256')} (states now: {dict(designed['loop_states'])})")

    # 3. the ranked gates' rows
    c3 = True
    for run in sorted(b6["gate_runs"]):
        key = copy_key(run)
        rec = (b6.get("copies") or {}).get(key)
        copy = Path(copies_root) / key
        if rec is None:
            c3 = False
            detail.append(f"condition 3: b6.copies records no {key}")
            continue
        if not copy.is_file() or sha_file(copy) != rec:
            c3 = False
            detail.append(f"condition 3: the copy {key} is missing or its sha256 is not b6.copies[{key!r}]")
            continue
        now, then = ranked_rows(Path(current[run])), ranked_rows(copy)
        if now != then:
            c3 = False
            detail.append(f"condition 3: {run}: the ranked gates' rows differ from the B6 copy ("
                          f"{sum((now - then).values())} row(s) not in the copy, {sum((then - now).values())} row(s) "
                          f"of the copy not in the current file)")
    return B6Result({"run_id_list_unchanged": c1, "no_pending_loop_became_done": c2, "ranked_rows_unchanged": c3},
                    designed, sha, detail)


def lines(result: B6Result) -> list[str]:
    """The three fixed console lines."""
    return [f"{LINES[c]}: {'true' if result.lines.get(c) is True else 'false'}" for c in CONDITIONS]
