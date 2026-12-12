"""Selections from a contention record for G1's sensitivity readings (exploratory: not pre-registered).

The record is ``analysis/pilot_contention.py summarise``'s ``results/contention/<run_id>/attempts.csv`` (one row per
pilot attempt: loop, a, outcome, overlap with Claude's own commands, busy flags, exclusion reason). The researcher
decided on 2026-10-12 (decisions.md, 2026-10-12 (evening), item 2) that G1 part 2 reports the G1 metrics with and
without the most affected loops, and re-estimates cost and failure rates for the compute and budget plans from quiet
attempts only. This module holds the rules both readings use, so every script applies them the same way; it reads
only the CSV (and the meta.json beside it, when present) and a loop-list file. stdlib only.

- **The affected-loops rule** (``affected``): proposed by Claude on 2026-10-12 and decided by the researcher the same
  night as one of two readings reported side by side (decisions.md, 2026-10-12 (night), decision 1: option (c), the
  rule's loops beside the 8 listed ones). It was written after reading the record's per-loop table (its summary.md
  section 6) and before the pilot ended, so before any G1 metric on the full pilot or with loops left out. A loop is
  affected if it has at least 5 predict time-outs among its busy attempts. Busy is the CSV's ``busy`` column (Claude's
  commands covered >= 50% of the attempt's container phase; ``read_record`` refuses a record whose meta.json states
  another threshold); a predict time-out is ``outcome`` ``predict_timeout``. Attempts
  the record left out of its analysis (``excluded`` set) are never busy. ``affected_loops`` applies it in code; no
  list is typed by hand. On contention-20261012 it names 6 loops, while the 2026-10-12 (evening) entry, whose item 2
  the researcher decided, lists 8 as the most affected (the 6 plus pool-007-d0-n20000 and pool-029-d0-n200); those 8
  can be left out with a loop-list file. The rule's loops are loops of the record's pilot run (its meta.json's
  ``pilot_run``, which ``--exclude-affected`` requires): they are left out of that run only, never of another run
  that shares their ids.
- **A loop-list file** (``--exclude-loops``): one loop id per line; ``#`` starts a comment, and a comment on a loop's
  line is that loop's reason; blank lines are skipped. Its loops are left out of every selected run.
- **Exposure classes** of an attempt, by (loop_id, a):
  - ``quiet``: in the record's analysis with no overlap at all (``any_overlap`` 0, so overlap share 0), or left out of
    it because it had no container phase (a reply that failed before training: there was nothing to overlap, so its
    exposure is zero). The second part adds to "overlap share 0" (such an attempt has no share at all); the researcher
    decided it in decisions.md, 2026-10-12 (night), decision 2: option (a) (3 attempts in contention-20261012);
  - ``low``: some overlap, share below 0.5 (``any_overlap`` 1, ``busy`` 0);
  - ``busy``: share >= 0.5 (``busy`` 1);
  - ``unknown``: left out of the record's analysis for another reason (no timestamps, an empty container phase, a
    phase that starts before the transcripts' coverage).
  An attempt not in the CSV (committed after the record's coverage ended) has no class.
- **Readings** of quiet attempts: ``quiet`` (the class quiet: overlap share 0) and, as a sensitivity, ``not_busy``
  (quiet or low: overlap share below 0.5).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DECISION = "decisions.md, 2026-10-12 (evening), item 2"
DECIDED = "decisions.md, 2026-10-12 (night)"  # the researcher's decisions on the two readings and the quiet class
AFFECTED_MIN = 5  # predict time-outs among a loop's busy attempts
BUSY_SHARE = 0.5  # the share of the container phase the record's busy column means (pilot_contention.BUSY_SHARE)
AFFECTED_RULE = (f"affected: at least {AFFECTED_MIN} predict time-outs among the loop's busy attempts (busy: Claude's "
                 "commands covered >= 50% of the container phase), counted from the contention record's attempts.csv; "
                 f"one of the two readings the researcher decided on 2026-10-12 ({DECIDED}, decision 1, beside the 8 "
                 "listed loops), the rule written by Claude after reading the record's per-loop table")
QUIET_DECIDED = f"counting these as quiet is the researcher's decision ({DECIDED}, decision 2)"
ZERO_EXPOSURE = ("no container (the reply failed before training)",)  # the record's reasons for no container phase
REQUIRED = ("loop_id", "n_val", "a", "status", "outcome", "any_overlap", "busy", "excluded")
CLASSES = ("quiet", "low", "busy", "unknown")
READINGS = (("quiet", "quiet: no overlap (overlap share 0)"),
            ("not_busy", "not busy: overlap share below 0.5 (sensitivity)"))
READING_CLASSES = {"quiet": ("quiet",), "not_busy": ("quiet", "low")}


class SelectionError(ValueError):
    """A contention record or a loop list cannot be read as one."""


def rel(p: Path) -> str:
    """A path for committed outputs: repository-relative, else absolute with the home folder written as ~."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        s, home = p.as_posix(), Path.home().resolve().as_posix()
        return "~" + s[len(home):] if s.lower().startswith(home.lower()) else s


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


# the record -----------------------------------------------------------------------------------------------------------
def _flag(v: str, label: str, line: int, col: str) -> bool:
    if v not in ("0", "1"):
        raise SelectionError(f"{label}: line {line}: {col} = {v!r} (0 or 1 expected for an analysed attempt)")
    return v == "1"


def parse_rows(text: str, label: str = "attempts.csv") -> list[dict]:
    """The rows of an attempts.csv, typed: loop_id, n_val, a, status, outcome, busy and any_overlap (None for an
    attempt the record left out of its analysis), excluded (its reason, or None)."""
    rd = csv.DictReader(io.StringIO(text))
    missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
    if missing:
        raise SelectionError(f"{label}: not a contention attempts.csv (no column {', '.join(missing)})")
    out, seen = [], set()
    for i, r in enumerate(rd, start=2):
        try:
            a = int(r["a"])
            n = int(r["n_val"]) if r["n_val"] else None
        except ValueError:
            raise SelectionError(f"{label}: line {i}: a = {r['a']!r}, n_val = {r['n_val']!r}") from None
        key = (r["loop_id"], a)
        if not r["loop_id"] or key in seen:
            raise SelectionError(f"{label}: line {i}: attempt {key} is empty or repeated")
        seen.add(key)
        ex = r["excluded"] or None
        busy = anyo = None
        if ex is None:
            busy, anyo = _flag(r["busy"], label, i, "busy"), _flag(r["any_overlap"], label, i, "any_overlap")
            if busy and not anyo:
                raise SelectionError(f"{label}: line {i}: busy without any overlap")
        out.append({"loop_id": r["loop_id"], "n_val": n, "a": a, "status": r["status"], "outcome": r["outcome"],
                    "busy": busy, "any_overlap": anyo, "excluded": ex})
    return out


@dataclass
class Record:
    path: Path
    sha256: str
    rows: list[dict]
    meta: dict = field(default_factory=dict)  # from the meta.json beside the CSV, when present

    @property
    def name(self) -> str:
        return self.meta.get("run_id") or rel(self.path)


def read_record(path: Path, data: bytes | None = None) -> Record:
    """attempts.csv (``data``: its bytes, when the caller has read them) and, from the meta.json beside it when
    present, the record's run id, pilot run, coverage end, busy threshold and whether the CSV's SHA256 is the one it
    recorded. Refused when that meta.json states a busy threshold other than BUSY_SHARE: the rule and the readings
    here mean busy as a share >= 0.5, and the CSV's busy column carries whatever threshold the record used."""
    path = Path(path)
    b = data if data is not None else path.read_bytes()
    h = sha256(b)
    rows = parse_rows(b.decode("utf-8"), rel(path))
    meta = {}
    mp = path.parent / "meta.json"
    if mp.is_file():
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except ValueError as e:
            raise SelectionError(f"{rel(mp)}: not JSON ({e})") from None
        s, rc = m.get("summarise") or {}, m.get("record") or {}
        thr = s.get("busy_share_threshold")
        if thr is not None and thr != BUSY_SHARE:
            raise SelectionError(f"{rel(mp)}: the record's busy threshold is {thr!r}, not {BUSY_SHARE} (the share "
                                 "the affected rule and the quiet readings mean by busy)")
        want = s.get("attempts_csv_sha256")
        meta = {"run_id": m.get("run_id"), "pilot_run": s.get("pilot_run"),
                "coverage_end_utc": rc.get("coverage_end_utc"), "busy_share_threshold": thr,
                "csv_matches_meta": None if want is None else want == h}
    return Record(path, h, rows, meta)


def exposure_class(r: dict) -> str:
    if r["excluded"] is not None:
        return "quiet" if r["excluded"] in ZERO_EXPOSURE else "unknown"
    if r["busy"]:
        return "busy"
    return "low" if r["any_overlap"] else "quiet"


def classes(rows: list[dict]) -> dict[tuple[str, int], str]:
    """(loop_id, a) -> exposure class (module docstring)."""
    return {(r["loop_id"], r["a"]): exposure_class(r) for r in rows}


def zero_exposure_keys(rows: list[dict]) -> set[tuple[str, int]]:
    """The attempts that are quiet because they had no container phase."""
    return {(r["loop_id"], r["a"]) for r in rows if r["excluded"] in ZERO_EXPOSURE}


def in_reading(cls: str | None, reading: str) -> bool:
    return cls in READING_CLASSES[reading]


# the affected-loops rule ----------------------------------------------------------------------------------------------
def affected_loops(rows: list[dict], min_timeouts: int = AFFECTED_MIN) -> dict[str, dict]:
    """The loops the ``affected`` rule names, in loop-id order, each with its attempts, busy attempts and predict
    time-outs among them."""
    by: dict[str, dict] = {}
    for r in rows:
        d = by.setdefault(r["loop_id"], {"attempts": 0, "busy": 0, "busy_predict_timeouts": 0})
        d["attempts"] += 1
        if r["busy"]:
            d["busy"] += 1
            d["busy_predict_timeouts"] += r["outcome"] == "predict_timeout"
    return {lid: d for lid, d in sorted(by.items()) if d["busy_predict_timeouts"] >= min_timeouts}


def read_loop_list(text: str, label: str) -> dict[str, str]:
    """loop_id -> reason from a loop-list file (module docstring); refused when it names no loop."""
    out: dict[str, str] = {}
    for i, line in enumerate(text.splitlines(), start=1):
        body, _, note = line.partition("#")
        lid = body.strip()
        if not lid:
            continue
        if len(lid.split()) > 1:
            raise SelectionError(f"{label}: line {i}: one loop id per line")
        out.setdefault(lid, note.strip() or f"listed in {label}")
    if not out:
        raise SelectionError(f"{label}: names no loop")
    return out


@dataclass
class Exclusion:
    """The loops a sensitivity reading leaves out, each with why, and where the list came from. A loop in
    ``only_run`` is left out of that run alone (the rule's loops: the contention record's pilot run); any other loop
    is left out of every selected run (a loop-list file's, including one the rule names too)."""
    loops: dict[str, str]  # loop_id -> why
    sources: list[dict]
    only_run: dict[str, str] = field(default_factory=dict)  # loop_id -> the one run it is left out of

    def why(self, run_id: str, loop_id: str) -> str | None:
        """Why ``loop_id`` of run ``run_id`` is left out, or None when it is not."""
        w = self.loops.get(loop_id)
        if w is None or self.only_run.get(loop_id, run_id) != run_id:
            return None
        return w

    def meta(self) -> dict:
        return {"what": f"a sensitivity reading with loops left out ({DECISION}; not pre-registered)",
                "loops": [{"loop_id": k, "why": v, "only_run": self.only_run.get(k)} for k, v in self.loops.items()],
                "sources": self.sources}


def exclusion_from(loops_file: Path | None = None, affected_csv: Path | None = None) -> Exclusion | None:
    """The exclusion the options ask for (None without either): the ``affected`` rule resolved through a contention
    record's attempts.csv (refused unless its meta.json names the pilot run, since the rule's loops are loops of that
    run), a loop-list file, or both (their union; a loop named by both keeps both reasons and, being listed, is left
    out of every run)."""
    if loops_file is None and affected_csv is None:
        return None
    loops: dict[str, str] = {}
    only: dict[str, str] = {}
    sources = []
    if affected_csv is not None:
        rec = read_record(affected_csv)
        run = rec.meta.get("pilot_run")
        if not run:
            raise SelectionError(f"{rel(rec.path)}: no meta.json beside it names the record's pilot run; the affected "
                                 "rule's loops are loops of that run, so it cannot be applied without it")
        aff = affected_loops(rec.rows)
        for lid, d in aff.items():
            loops[lid] = (f"affected: {d['busy_predict_timeouts']} predict time-outs among its {d['busy']} busy "
                          f"attempts (the rule: at least {AFFECTED_MIN}), contention record {rec.name}")
            only[lid] = run
        sources.append({"kind": "rule", "rule": AFFECTED_RULE, "path": rel(rec.path), "sha256": rec.sha256,
                        "record": rec.meta, "loops": sorted(aff)})
    if loops_file is not None:
        b = Path(loops_file).read_bytes()
        listed = read_loop_list(b.decode("utf-8"), rel(loops_file))
        for lid, why in listed.items():
            loops[lid] = f"{loops[lid]}; {why}" if lid in loops else why
            only.pop(lid, None)
        sources.append({"kind": "file", "path": rel(loops_file), "sha256": sha256(b), "loops": sorted(listed)})
    return Exclusion(dict(sorted(loops.items())), sources, dict(sorted(only.items())))


def source_lines(sources: list[dict]) -> list[str]:
    """One markdown bullet per source of an exclusion."""
    out = []
    for s in sources:
        if s["kind"] == "rule":
            rc = s.get("record") or {}
            cov = f", coverage to {rc['coverage_end_utc']}" if rc.get("coverage_end_utc") else ""
            bad = "; **its SHA256 differs from the one the record's meta.json holds**" \
                if rc.get("csv_matches_meta") is False else ""
            run = f"; loops of `{rc['pilot_run']}` only" if rc.get("pilot_run") else ""
            out.append(f"- By the rule *{s['rule']}*: record `{s['path']}` (SHA256 {s['sha256'][:12]}{cov}){bad}; "
                       f"{len(s['loops'])} loop(s){run}.")
        else:
            out.append(f"- Listed in `{s['path']}` (SHA256 {s['sha256'][:12]}): {len(s['loops'])} loop(s), left out "
                       "of every selected run.")
    return out


def upstream_tags(rows: list[dict]) -> list[dict]:
    """The distinct ``sensitivity`` tags of loops.jsonl lines: files that ``analysis/loop_summary.py`` wrote with
    loops left out (each tag names them, with why)."""
    out = []
    for r in rows:
        t = r.get("sensitivity")
        if t is not None and t not in out:
            out.append(t)
    return out


def add_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--exclude-loops", type=Path, default=None, metavar="FILE",
                    help="sensitivity reading: leave out the loop ids listed in FILE (one per line; # comments; a "
                         "comment on a loop's line is its reason)")
    ap.add_argument("--exclude-affected", type=Path, default=None, metavar="ATTEMPTS_CSV",
                    help="sensitivity reading: leave out the loops the 'affected' rule names in a contention "
                         f"record's attempts.csv (at least {AFFECTED_MIN} predict time-outs among a loop's busy "
                         f"attempts; {DECIDED}), from the record's pilot run only")


def command_args(a: argparse.Namespace) -> str:
    """The exclusion options as given, for an output's command line ('' without them)."""
    return "".join(f" {flag} {rel(p)}" for flag, p in (("--exclude-loops", a.exclude_loops),
                                                         ("--exclude-affected", a.exclude_affected)) if p is not None)
