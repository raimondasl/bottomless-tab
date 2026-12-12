"""The recorded API spend, the paid rows' CPU and two budget caps (tokens C102, C89), re-derived blind.

Written from its sheet, ``docs/rederive/spend.md``, alone (results/decisions.md, 2026-12-05 (later)). Accounting, not
an estimate: no interval, no test, no seed.

- C102 (class E): sums over the rows of ``results/costs.csv`` (pinned bytes; section 4.1), each row's spend the larger
  of its list cost and its billed estimate (4.2): the total (4.3), milestones M3 and M4 (4.4), the strategy tagger's
  (``M2``, ``gate-strategy-tag``) group (4.5), and the CPU core-hours rounded half to even (4.6).
- C89 (class T): M3's hard cap and the MVP's overall cap as ``PLAN.md`` section 13's "Per phase" table states them
  (4.7), with cross-checks against the plan at the original run's commit, ``harness.budget.MILESTONE_CAPS``,
  ``PREREG.md`` and ``CLAUDE.md``.

Outputs (``--out DIR``): ``values.json``, ``groups.json`` (4.8) and ``meta.json`` (section 8). The console prints only
counts, the pin result, cross-check results (yes or no) and the outputs' paths and sha256s: never a spend, a CPU figure,
a cap, a cell, a group's sum or a group's row count.

Exit codes: 0 when every token is computed; 2 when any is in ``not_computed`` (one stderr line per refusal); 3 on any
other error (only the exception's type is printed; nothing is written).

Usage::

    uv run python -m analysis.rederive.spend --out DIR [--raw-root results/raw] [--costs results/costs.csv]
        [--costs-rev REV] [--costs-sha256 SHA] [--plan PLAN.md] [--plan-rev REV] [--prereg PREREG.md]
        [--claude-md CLAUDE.md] [--self-test]
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")  # single-threaded (nothing here is BLAS-heavy; set for the shared interface)

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import platform
import re
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
UNIT = "spend"

C102_IDS = ("C102.total", "C102.m3", "C102.m4", "C102.tagger", "C102.cpu_h")
C89_IDS = ("C89.m3_cap", "C89.mvp_cap")
TOKEN_IDS = C102_IDS + C89_IDS
TOKEN_CLASS = {**{t: "E" for t in C102_IDS}, **{t: "T" for t in C89_IDS}}

REQUIRED_COLUMNS = ("milestone", "experiment", "cost_usd_list", "cost_usd_billed_est", "cpu_core_hours", "n_calls")
FLOAT_COLUMNS = ("cost_usd_list", "cost_usd_billed_est", "cpu_core_hours")

DEFAULT_COSTS = "results/costs.csv"
COSTS_GIT_PATH = "results/costs.csv"  # the path read at --costs-rev (section 4.1 step 1)
DEFAULT_COSTS_REV = "cfbc39bc7dcadd29c6e9f1f8f8ebe9407390c254"
DEFAULT_COSTS_SHA256 = "c9804c4435c3e41fbb9c49a8428b13bda6512d09668ce7c1137ac29afe5d9ea8"
DEFAULT_PLAN = "PLAN.md"
PLAN_GIT_PATH = "PLAN.md"
DEFAULT_PLAN_REV = "b6dfbfa357ee6670ae7d6eb3d84e10e1a970d6df"
DEFAULT_PREREG = "PREREG.md"
DEFAULT_CLAUDE_MD = "CLAUDE.md"
DEFAULT_RAW_ROOT = "results/raw"
PREREG_PIN_SHA256 = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"  # section 3.5

OUTPUT_NAMES = ("values.json", "groups.json", "meta.json")
LIBRARY_TOL_USD = 1e-9  # sections 4.3 and 4.4

# Section 3.3 / 4.7: the "Per phase" table's header row, by its cells.
PER_PHASE_HEADER = ["Phase", "Items", "Expected", "Hard cap"]
CAP_COLUMN = "Hard cap"
SECTION13_RE = re.compile(r"^## 13\.(\s|$)")
STRUCK_RE = re.compile(r"~~.*?~~", re.DOTALL)
# The first "$" immediately followed by digits, with optional thousands commas and an optional decimal part.
DOLLAR_RE = re.compile(r"\$(\d+(?:,\d{3})*(?:\.\d+)?)")
NUMBER = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
PREREG_M3_RE = re.compile(r"above its \$" + NUMBER + r" cap")
PREREG_MVP_RE = re.compile(r"within the \$" + NUMBER + r" total")
PREREG_K6_RE = re.compile(r"Projected MVP spend > \$" + NUMBER + r" after descoping")
CLAUDE_MVP_RE = re.compile(r"overall cap of \$" + NUMBER + r" binds first")
PREREG_BUDGET_LINE = 520  # PREREG.md:520, section 5.5's budget rule (1-based)
PREREG_K6_LINE = 1232  # PREREG.md:1232, the K6 row (1-based)


class Refusal(Exception):
    """A refusal of a token group: ``cls`` is a short class name (no line content, no figure)."""

    def __init__(self, cls: str, reason: str):
        super().__init__(f"{cls}: {reason}")
        self.cls = cls
        self.reason = reason


# --------------------------------------------------------------------------------------------------------------------
# small helpers


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read_bytes_or_none(path: Path) -> bytes | None:
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def git_show(rev: str, repo_path: str) -> bytes | None:
    """The blob's bytes at ``rev`` (``git show --no-textconv <rev>:<path>``), or None if git cannot give them."""
    try:
        proc = subprocess.run(["git", "show", "--no-textconv", f"{rev}:{repo_path}"], cwd=REPO_ROOT,
                              capture_output=True, check=False)
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


def git_head() -> tuple[str | None, bool | None]:
    """The checked-out commit and whether tracked files differ from it."""
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, check=False)
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO_ROOT,
                                capture_output=True, check=False)
    except OSError:
        return None, None
    commit = head.stdout.decode("ascii", "replace").strip() if head.returncode == 0 else None
    dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
    return commit, dirty


def repo_rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def dump_json_bytes(obj) -> bytes:
    return (json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


# --------------------------------------------------------------------------------------------------------------------
# section 4.1: the costs bytes and their rows


def select_costs_bytes(working: bytes | None, git_bytes_fn, pin: str) -> tuple[bytes | None, str | None, dict]:
    """Section 4.1 step 1: the working bytes if they match the pin, else the bytes at --costs-rev if those match."""
    info = {"pin_sha256": pin, "working_sha256": None, "working_match": False, "git_sha256": None,
            "git_match": False, "used": None, "match": False}
    if working is not None:
        info["working_sha256"] = sha256_bytes(working)
        info["working_match"] = info["working_sha256"] == pin
        if info["working_match"]:
            info["used"] = "working"
            info["match"] = True
            return working, "working", info
    from_git = git_bytes_fn()
    if from_git is not None:
        info["git_sha256"] = sha256_bytes(from_git)
        info["git_match"] = info["git_sha256"] == pin
        if info["git_match"]:
            info["used"] = "git"
            info["match"] = True
            return from_git, "git", info
    return None, None, info


def parse_float_cell(cell: str) -> float:
    """Section 4.1 steps 4-5: blank or whitespace-only reads as 0; otherwise a finite, non-negative Python float."""
    if cell.strip() == "":
        return 0.0
    try:
        value = float(cell)
    except ValueError:
        raise Refusal("non_numeric", "a numeric cell does not parse as a number") from None
    if math.isnan(value):
        raise Refusal("nan", "a numeric cell parses as NaN")
    if math.isinf(value):
        raise Refusal("infinite", "a numeric cell parses as infinite")
    if value < 0:
        raise Refusal("negative", "a numeric cell is negative")
    return value


def parse_int_cell(cell: str) -> int:
    """``n_calls`` as an integer (section 4.1 step 5); blank reads as 0."""
    if cell.strip() == "":
        return 0
    try:
        value = int(cell)
    except ValueError:
        raise Refusal("non_numeric", "an n_calls cell does not parse as an integer") from None
    if value < 0:
        raise Refusal("negative", "an n_calls cell is negative")
    return value


def parse_costs(data: bytes) -> tuple[list[dict], dict]:
    """Section 4.1 steps 2-5: every data record of the decoded text (a final record without LF is kept).

    Returns the parsed rows (file order) and an info dict (counts only). Raises ``Refusal``."""
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeDecodeError:
        raise Refusal("decode", "the costs bytes are not valid UTF-8") from None
    reader = csv.DictReader(io.StringIO(text, newline=""))
    header = reader.fieldnames
    if not header:
        raise Refusal("no_header", "the costs file has no header line")
    missing = [c for c in REQUIRED_COLUMNS if c not in header]
    if missing:
        raise Refusal("missing_column", "a required column is missing from the header")
    rows: list[dict] = []
    for rec in reader:
        if None in rec or any(v is None for v in rec.values()):
            raise Refusal("field_count", "a record's field count differs from the header's")
        milestone = rec["milestone"]
        experiment = rec["experiment"]
        if milestone.strip() == "":
            raise Refusal("empty_milestone", "a record's milestone cell is empty")
        if experiment.strip() == "":
            raise Refusal("empty_experiment", "a record's experiment cell is empty")
        parsed = {c: parse_float_cell(rec[c]) for c in FLOAT_COLUMNS}
        rows.append({
            "milestone": milestone,  # compared as stored (sections 4.4, 4.5)
            "experiment": experiment,
            "run_id": rec.get("run_id", ""),
            "cost_usd_list": parsed["cost_usd_list"],
            "cost_usd_billed_est": parsed["cost_usd_billed_est"],
            "cpu_core_hours": parsed["cpu_core_hours"],
            "n_calls": parse_int_cell(rec["n_calls"]),
        })
    if not rows:
        raise Refusal("no_data_row", "the costs file has no data row")
    return rows, {"n_columns": len(header)}


def row_spend(row: dict) -> float:
    """Section 4.2: the larger of the list cost and the billed estimate."""
    return max(row["cost_usd_list"], row["cost_usd_billed_est"])


# --------------------------------------------------------------------------------------------------------------------
# sections 4.3-4.6 and 4.8: the sums


def _new_group() -> dict:
    return {"rows": 0, "n_calls": 0, "usd": 0.0, "cpu_core_hours": 0.0, "_run_ids": set()}


def _add(group: dict, row: dict, spend: float) -> None:
    group["rows"] += 1
    group["n_calls"] += row["n_calls"]
    group["usd"] += spend  # file order, from 0.0, one addition per row
    group["cpu_core_hours"] += row["cpu_core_hours"]
    group["_run_ids"].add(row["run_id"])


def accumulate(rows: list[dict]) -> dict:
    """Every group's sums in one pass over the rows in file order (sections 4.3-4.6, 4.8)."""
    total = _new_group()
    by_milestone: dict[str, dict] = {}
    by_experiment: dict[tuple[str, str], dict] = {}
    for row in rows:
        spend = row_spend(row)
        _add(total, row, spend)
        _add(by_milestone.setdefault(row["milestone"], _new_group()), row, spend)
        _add(by_experiment.setdefault((row["milestone"], row["experiment"]), _new_group()), row, spend)
    return {"total": total, "by_milestone": by_milestone, "by_experiment": by_experiment}


def round_half_even(x: float) -> int:
    """Section 4.6 step 2: Python's ``round`` on a float (an exact half goes to the even integer)."""
    return round(x)


def _public_group(group: dict) -> dict:
    return {"rows": group["rows"], "n_calls": group["n_calls"], "usd": group["usd"],
            "cpu_core_hours": group["cpu_core_hours"], "n_run_ids": len(group["_run_ids"])}


def groups_document(acc: dict) -> dict:
    """Section 4.8: total, per milestone and per (milestone, experiment), sorted by the key strings."""
    total = _public_group(acc["total"])
    total["cpu_core_hours_whole"] = round_half_even(acc["total"]["cpu_core_hours"])
    return {
        "unit": UNIT,
        "total": total,
        "by_milestone": [{"milestone": m, **_public_group(g)} for m, g in sorted(acc["by_milestone"].items())],
        "by_experiment": [{"milestone": m, "experiment": e, **_public_group(g)}
                          for (m, e), g in sorted(acc["by_experiment"].items())],
    }


def c102_values(acc: dict) -> tuple[dict, dict]:
    """The five C102 tokens from the accumulated groups: (values, not_computed)."""
    values: dict = {}
    not_computed: dict = {}
    values["C102.total"] = acc["total"]["usd"]
    for token, milestone in (("C102.m3", "M3"), ("C102.m4", "M4")):
        group = acc["by_milestone"].get(milestone)
        if group is None:
            not_computed[token] = f"no costs.csv row has the milestone cell {milestone}"
        else:
            values[token] = group["usd"]
    tagger = acc["by_experiment"].get(("M2", "gate-strategy-tag"))
    if tagger is None:
        not_computed["C102.tagger"] = "no costs.csv row has milestone M2 and experiment gate-strategy-tag"
    else:
        values["C102.tagger"] = tagger["usd"]
    values["C102.cpu_h"] = round_half_even(acc["total"]["cpu_core_hours"])
    return values, not_computed


def library_crosscheck(data: bytes) -> dict:
    """Sections 4.1 step 3, 4.3 and 4.4: harness.llm's csv_rows and spent_usd on a temporary file of the same bytes."""
    from harness import llm  # cross-checks only

    out = {"csv_rows": None, "total": None, "M3": None, "M4": None, "error": None}
    with tempfile.TemporaryDirectory(prefix="rederive-spend-") as tmp:
        path = Path(tmp) / "costs.csv"
        path.write_bytes(data)
        try:
            out["csv_rows"] = len(llm.csv_rows(path))
            out["total"] = llm.spent_usd(path)
            out["M3"] = llm.spent_usd(path, "M3")
            out["M4"] = llm.spent_usd(path, "M4")
        except Exception as exc:  # noqa: BLE001 - recorded as a failed cross-check, by type only
            out["error"] = type(exc).__name__
    return out


def compute_c102(working: bytes | None, git_bytes_fn, pin: str) -> dict:
    """Everything for the C102 tokens. Never raises a Refusal: refusals land in ``not_computed``."""
    # every cross-check is recorded; one not evaluated (a refusal before it) is recorded false
    res = {"values": {}, "not_computed": {}, "refusals": [], "groups": None, "pin": None, "source": None,
           "bytes": None, "rows_info": None, "library": None, "n_rows": 0,
           "crosschecks": {"library_spent_usd_total": False, "library_spent_usd_M3": False,
                           "library_spent_usd_M4": False}}
    data, source, pin_info = select_costs_bytes(working, git_bytes_fn, pin)
    res["pin"] = pin_info
    res["source"] = source
    res["bytes"] = data

    def refuse(cls: str, reason: str) -> dict:
        res["refusals"].append(cls)
        for t in C102_IDS:
            res["values"].pop(t, None)
            res["not_computed"][t] = reason
        return res

    if data is None:
        return refuse("pin_mismatch", "the input pin does not match: neither the working costs.csv nor its bytes "
                                      "at --costs-rev have the pinned sha256")
    lib = library_crosscheck(data)
    res["library"] = {"csv_rows": lib["csv_rows"], "error": lib["error"]}
    res["rows_info"] = {"ends_in_lf": data.endswith(b"\n"), "n_rows_all_records": None,
                        "n_rows_library_csv_rows": lib["csv_rows"], "equal": False}
    try:
        rows, _ = parse_costs(data)
    except Refusal as r:
        return refuse(r.cls, f"refused on reading costs.csv ({r.cls}): {r.reason}")
    res["rows_info"]["n_rows_all_records"] = len(rows)
    res["rows_info"]["equal"] = lib["csv_rows"] is not None and lib["csv_rows"] == len(rows)

    acc = accumulate(rows)
    res["groups"] = groups_document(acc)
    values, not_computed = c102_values(acc)
    res["values"].update(values)
    res["not_computed"].update(not_computed)
    res["n_rows"] = len(rows)

    def agree(lib_value, own_value) -> bool:
        return lib_value is not None and own_value is not None and abs(lib_value - own_value) <= LIBRARY_TOL_USD

    m3_own = acc["by_milestone"]["M3"]["usd"] if "M3" in acc["by_milestone"] else 0.0
    m4_own = acc["by_milestone"]["M4"]["usd"] if "M4" in acc["by_milestone"] else 0.0
    res["crosschecks"] = {
        "library_spent_usd_total": agree(lib["total"], acc["total"]["usd"]),
        "library_spent_usd_M3": agree(lib["M3"], m3_own),
        "library_spent_usd_M4": agree(lib["M4"], m4_own),
    }
    if not res["crosschecks"]["library_spent_usd_total"]:
        return refuse("library_sum_differs", "the total differs from harness.llm.spent_usd on the same bytes by more "
                                             "than 1e-9 dollars (or the library could not sum them)")
    return res


# --------------------------------------------------------------------------------------------------------------------
# section 4.7: the two caps


def table_cells(line: str) -> list[str]:
    """A markdown table row's cells: split on ``|`` with the outer pipes removed, each cell trimmed."""
    s = line.strip()
    s = s.removeprefix("|")
    s = s.removesuffix("|")
    return [c.strip() for c in s.split("|")]


def _is_separator(cells: list[str]) -> bool:
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def parse_dollar(text: str) -> float | None:
    m = DOLLAR_RE.search(text)
    return None if m is None else float(m.group(1).replace(",", ""))


def extract_caps(text: str) -> dict:
    """Section 4.7 steps 1-4: {token: {"value": float|None, "reason": str|None}}."""
    out = {t: {"value": None, "reason": None} for t in C89_IDS}

    def fail_all(reason: str) -> dict:
        for t in C89_IDS:
            out[t]["reason"] = reason
        return out

    lines = text.splitlines()
    starts = [i for i, line in enumerate(lines) if SECTION13_RE.match(line)]
    if not starts:
        return fail_all("PLAN.md section 13 (heading '## 13.') not found")
    if len(starts) > 1:
        return fail_all("PLAN.md has more than one '## 13.' heading")
    start = starts[0]
    end = next((j for j in range(start + 1, len(lines)) if lines[j].startswith("## ")), len(lines))
    section = lines[start + 1:end]
    headers = [k for k, line in enumerate(section)
               if line.lstrip().startswith("|") and table_cells(line) == PER_PHASE_HEADER]
    if not headers:
        return fail_all("the 'Per phase' table's header row not found in section 13")
    if len(headers) > 1:
        return fail_all("the 'Per phase' table's header row occurs more than once in section 13")
    header_cells = table_cells(section[headers[0]])
    cap_col = header_cells.index(CAP_COLUMN)
    body: list[list[str]] = []
    for line in section[headers[0] + 1:]:
        if not line.lstrip().startswith("|"):
            break
        cells = table_cells(line)
        if _is_separator(cells):
            continue
        body.append(cells)

    matchers = {
        "C89.m3_cap": ("M3", lambda first: first == "M3"),
        "C89.mvp_cap": ("MVP total", lambda first: first.replace("**", "") == "MVP total"),
    }
    for token, (label, match) in matchers.items():
        hits = [cells for cells in body if cells and match(cells[0])]
        if not hits:
            out[token]["reason"] = f"the '{label}' row not found in the 'Per phase' table"
            continue
        if len(hits) > 1:
            out[token]["reason"] = f"the '{label}' row label occurs more than once in the 'Per phase' table"
            continue
        cells = hits[0]
        if len(cells) <= cap_col:
            out[token]["reason"] = f"the '{label}' row has no '{CAP_COLUMN}' cell"
            continue
        value = parse_dollar(STRUCK_RE.sub("", cells[cap_col]))
        if value is None:
            out[token]["reason"] = f"no dollar figure in the '{label}' row's '{CAP_COLUMN}' cell"
            continue
        out[token]["value"] = value
    return out


def phrase_values(text: str, regex: re.Pattern, line_no: int | None) -> list[float]:
    """The figures a phrase states: on the named line if it holds the phrase, else anywhere in the text."""
    lines = text.splitlines()
    if line_no is not None and 1 <= line_no <= len(lines):
        found = [float(m.group(1).replace(",", "")) for m in regex.finditer(lines[line_no - 1])]
        if found:
            return found
    return [float(m.group(1).replace(",", "")) for m in regex.finditer(text)]


def _states(values: list[float], target: float | None) -> bool:
    return target is not None and bool(values) and all(v == target for v in values)


def compute_c89(plan_text: str | None, plan_rev_text: str | None, prereg_text: str | None,
                claude_text: str | None) -> dict:
    """The two C89 tokens and their cross-checks."""
    res = {"values": {}, "not_computed": {}, "refusals": [], "crosschecks": {}, "notes": {}}
    if plan_text is None:
        caps = {t: {"value": None, "reason": "--plan could not be read as UTF-8 text"} for t in C89_IDS}
    else:
        caps = extract_caps(plan_text)
    for t in C89_IDS:
        if caps[t]["value"] is None:
            res["not_computed"][t] = caps[t]["reason"]
            res["refusals"].append((t, "not_found"))
        else:
            res["values"][t] = caps[t]["value"]
    m3 = caps["C89.m3_cap"]["value"]
    mvp = caps["C89.mvp_cap"]["value"]

    if plan_rev_text is None:
        rev_caps = {t: {"value": None} for t in C89_IDS}
    else:
        rev_caps = extract_caps(plan_rev_text)
    try:
        from harness import budget  # cross-check only
        lib_m3 = float(budget.MILESTONE_CAPS["M3"])
    except Exception:  # noqa: BLE001 - recorded as a failed cross-check
        lib_m3 = None
    pre = prereg_text if prereg_text is not None else ""
    cla = claude_text if claude_text is not None else ""
    xc = {
        "plan_rev_m3_same": m3 is not None and rev_caps["C89.m3_cap"]["value"] == m3,
        "plan_rev_mvp_same": mvp is not None and rev_caps["C89.mvp_cap"]["value"] == mvp,
        "milestone_caps_m3_same": m3 is not None and lib_m3 is not None and lib_m3 == m3,
        "prereg_520_m3_same": _states(phrase_values(pre, PREREG_M3_RE, PREREG_BUDGET_LINE), m3),
        "prereg_520_mvp_same": _states(phrase_values(pre, PREREG_MVP_RE, PREREG_BUDGET_LINE), mvp),
        "prereg_1232_mvp_same": _states(phrase_values(pre, PREREG_K6_RE, PREREG_K6_LINE), mvp),
        "claude_md_mvp_same": _states(phrase_values(cla, CLAUDE_MVP_RE, None), mvp),
    }
    res["crosschecks"] = xc
    labels = {
        "plan_rev_m3_same": "PLAN.md at --plan-rev",
        "plan_rev_mvp_same": "PLAN.md at --plan-rev",
        "milestone_caps_m3_same": "harness.budget.MILESTONE_CAPS['M3']",
        "prereg_520_m3_same": "PREREG.md:520 ('above its $... cap')",
        "prereg_520_mvp_same": "PREREG.md:520 ('within the $... total')",
        "prereg_1232_mvp_same": "PREREG.md:1232 (K6 row)",
        "claude_md_mvp_same": "CLAUDE.md 'Paid runs' ('overall cap of $... binds first')",
    }
    per_token = {"C89.m3_cap": ("plan_rev_m3_same", "milestone_caps_m3_same", "prereg_520_m3_same"),
                 "C89.mvp_cap": ("plan_rev_mvp_same", "prereg_520_mvp_same", "prereg_1232_mvp_same",
                                 "claude_md_mvp_same")}
    for t, keys in per_token.items():
        false = [labels[k] for k in keys if not xc[k]]
        base = "value as PLAN.md section 13's 'Per phase' table states it (Hard cap column, struck spans removed)"
        if false:
            res["notes"][t] = base + "; cross-check false: " + "; ".join(false)
        else:
            res["notes"][t] = base + "; every cross-check states the same figure"
    return res


# --------------------------------------------------------------------------------------------------------------------
# the run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m analysis.rederive.spend",
                                description="Re-derive C102 (recorded spend, paid rows' CPU) and C89 (two caps).")
    p.add_argument("--out", help="output folder (required unless --self-test)")
    p.add_argument("--raw-root", default=DEFAULT_RAW_ROOT, help="accepted for the shared interface; never read")
    p.add_argument("--costs", default=DEFAULT_COSTS)
    p.add_argument("--costs-rev", default=DEFAULT_COSTS_REV)
    p.add_argument("--costs-sha256", default=DEFAULT_COSTS_SHA256)
    p.add_argument("--plan", default=DEFAULT_PLAN)
    p.add_argument("--plan-rev", default=DEFAULT_PLAN_REV)
    p.add_argument("--prereg", default=DEFAULT_PREREG)
    p.add_argument("--claude-md", default=DEFAULT_CLAUDE_MD)
    p.add_argument("--self-test", action="store_true", help="synthetic checks in a temporary folder (never official)")
    return p


def _decode_or_none(data: bytes | None) -> str | None:
    if data is None:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def run(args: argparse.Namespace) -> int:
    """The official computation. Returns the exit code (0 or 2); raises on any other error (nothing written)."""
    t0_wall = datetime.now(UTC)
    t0_cpu = time.process_time()
    out_dir = Path(args.out)
    existing = [n for n in OUTPUT_NAMES if (out_dir / n).exists()]
    if existing:
        raise FileExistsError("the output folder already holds an output")

    costs_path = Path(args.costs)
    working_costs = read_bytes_or_none(costs_path)
    c102 = compute_c102(working_costs, lambda: git_show(args.costs_rev, COSTS_GIT_PATH), args.costs_sha256)

    plan_bytes = read_bytes_or_none(Path(args.plan))
    plan_rev_bytes = git_show(args.plan_rev, PLAN_GIT_PATH)
    prereg_bytes = read_bytes_or_none(Path(args.prereg))
    claude_bytes = read_bytes_or_none(Path(args.claude_md))
    c89 = compute_c89(_decode_or_none(plan_bytes), _decode_or_none(plan_rev_bytes), _decode_or_none(prereg_bytes),
                      _decode_or_none(claude_bytes))

    # values.json
    values: dict = {}
    not_computed: dict = {}
    notes: dict = {}
    if c102["source"] == "working":
        src_note = f"costs bytes: the working file {args.costs} (sha256 matches the pin)"
    elif c102["source"] == "git":
        src_note = (f"costs bytes: {COSTS_GIT_PATH} at --costs-rev {args.costs_rev} from git (the working file "
                    f"does not match the pin)")
    else:
        src_note = "costs bytes: none matched the pin"
    for t in C102_IDS:
        if t in c102["values"]:
            values[t] = c102["values"][t]
        else:
            not_computed[t] = c102["not_computed"][t]
        note = src_note
        xc = c102["crosschecks"]
        if c102["groups"] is None:
            note += "; refused before the sums (cross-checks not evaluated)"
        else:
            if t == "C102.total" and not xc["library_spent_usd_total"]:
                note += "; cross-check false: harness.llm.spent_usd total"
            if t == "C102.m3" and not xc["library_spent_usd_M3"]:
                note += "; cross-check false: harness.llm.spent_usd(path, 'M3')"
            if t == "C102.m4" and not xc["library_spent_usd_M4"]:
                note += "; cross-check false: harness.llm.spent_usd(path, 'M4')"
            if not c102["rows_info"]["equal"]:
                note += "; the all-records row count differs from harness.llm.csv_rows' count"
        notes[t] = note
    for t in C89_IDS:
        if t in c89["values"]:
            values[t] = c89["values"][t]
        else:
            not_computed[t] = c89["not_computed"][t]
        notes[t] = c89["notes"][t]
    values_doc = {"unit": UNIT, "values": {t: values[t] for t in TOKEN_IDS if t in values},
                  "notes": {t: notes[t] for t in TOKEN_IDS if t in notes},
                  "not_computed": {t: not_computed[t] for t in TOKEN_IDS if t in not_computed}}
    assert sorted(list(values_doc["values"]) + list(values_doc["not_computed"])) == sorted(TOKEN_IDS)

    groups_doc = c102["groups"] if c102["groups"] is not None else {
        "unit": UNIT, "refused": "; ".join(sorted(set(c102["refusals"]))) or "not computed",
        "total": None, "by_milestone": [], "by_experiment": []}

    # meta.json
    commit, dirty = git_head()
    from harness import budget as _budget  # for their files' sha256
    from harness import llm as _llm

    def input_entry(role: str, path: str, source: str, data: bytes | None) -> dict:
        return {"role": role, "path": path, "source": source, "sha256": None if data is None else sha256_bytes(data)}

    inputs = [
        input_entry("costs bytes used", COSTS_GIT_PATH if c102["source"] == "git" else str(args.costs),
                    (f"git show {args.costs_rev}:{COSTS_GIT_PATH}" if c102["source"] == "git"
                     else "working file" if c102["source"] == "working" else "none (pin mismatch)"), c102["bytes"]),
        input_entry("costs working file", str(args.costs), "working file", working_costs),
        input_entry("plan", str(args.plan), "working file", plan_bytes),
        input_entry("plan at --plan-rev", PLAN_GIT_PATH, f"git show {args.plan_rev}:{PLAN_GIT_PATH}", plan_rev_bytes),
        input_entry("prereg", str(args.prereg), "working file", prereg_bytes),
        input_entry("claude-md", str(args.claude_md), "working file", claude_bytes),
        input_entry("harness.llm", repo_rel(Path(_llm.__file__)), "working file",
                    read_bytes_or_none(Path(_llm.__file__))),
        input_entry("harness.budget", repo_rel(Path(_budget.__file__)), "working file",
                    read_bytes_or_none(Path(_budget.__file__))),
    ]
    prereg_sha = None if prereg_bytes is None else sha256_bytes(prereg_bytes)
    exit_code = 0 if not not_computed else 2

    values_bytes = dump_json_bytes(values_doc)
    groups_bytes = dump_json_bytes(groups_doc)
    t1_wall = datetime.now(UTC)
    meta = {
        "unit": UNIT,
        "command": list(getattr(sys, "orig_argv", sys.argv)),
        "git": {"commit": commit, "dirty_tracked": dirty},
        "started_utc": t0_wall.isoformat(),
        "ended_utc": t1_wall.isoformat(),
        "cpu_seconds": time.process_time() - t0_cpu,
        "python": sys.version,
        "platform": platform.platform(),
        "single_threaded": True,
        "options": {"out": str(args.out), "raw_root": str(args.raw_root), "raw_root_read": False,
                    "costs": str(args.costs), "costs_rev": args.costs_rev, "costs_sha256": args.costs_sha256,
                    "plan": str(args.plan), "plan_rev": args.plan_rev, "prereg": str(args.prereg),
                    "claude_md": str(args.claude_md)},
        "inputs": inputs,
        "costs_pin": c102["pin"],
        "costs_source": c102["source"],
        "prereg_pin": {"pin_sha256": PREREG_PIN_SHA256, "sha256": prereg_sha, "match": prereg_sha == PREREG_PIN_SHA256},
        "rows": c102["rows_info"],
        "library_error": None if c102["library"] is None else c102["library"]["error"],
        "crosschecks": {**c102["crosschecks"], **c89["crosschecks"]},
        "refusals": {"C102": sorted(set(c102["refusals"])), "C89": [f"{t} {cls}" for t, cls in c89["refusals"]]},
        "tokens": {"computed": len(values_doc["values"]), "not_computed": len(values_doc["not_computed"])},
        "exit_code": exit_code,
        "outputs": {"values.json": sha256_bytes(values_bytes), "groups.json": sha256_bytes(groups_bytes)},
    }
    meta_bytes = dump_json_bytes(meta)

    # write everything at the end; on a failed write, remove what was written
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    try:
        for name, data in (("values.json", values_bytes), ("groups.json", groups_bytes), ("meta.json", meta_bytes)):
            path = out_dir / name
            with open(path, "xb") as fh:
                written.append(path)
                fh.write(data)
    except BaseException:
        for path in written:
            with contextlib.suppress(OSError):
                path.unlink()
        raise

    # console: counts, pin, cross-checks (yes or no), token counts, outputs' paths and sha256s
    def yn(b) -> str:
        return "yes" if b else "no"

    print(f"rows read: {c102['n_rows']}")
    print(f"costs pin match: {yn(c102['pin']['match'])} (source: {c102['source'] or 'none'})")
    if c102["rows_info"] is not None:
        ri = c102["rows_info"]
        print(f"ends in LF: {yn(ri['ends_in_lf'])}; row counts equal (all records vs csv_rows): {yn(ri['equal'])}")
    print(f"PREREG.md pin match: {yn(meta['prereg_pin']['match'])}")
    for k, v in meta["crosschecks"].items():
        print(f"cross-check {k}: {yn(v)}")
    print(f"tokens computed: {len(values_doc['values'])}; not computed: {len(values_doc['not_computed'])}")
    for name, data in (("values.json", values_bytes), ("groups.json", groups_bytes), ("meta.json", meta_bytes)):
        print(f"wrote {out_dir / name} sha256 {sha256_bytes(data)}")
    for cls in sorted(set(c102["refusals"])):
        print(f"refused: C102 {cls}", file=sys.stderr)
    if not c102["refusals"]:
        for t in C102_IDS:
            if t in not_computed:
                print(f"refused: {t} not_found", file=sys.stderr)
    for t, cls in c89["refusals"]:
        print(f"refused: {t} {cls}", file=sys.stderr)
    return exit_code


# --------------------------------------------------------------------------------------------------------------------
# --self-test (never official)


def _csv_bytes(header: list[str], rows: list[dict], end_lf: bool = True) -> bytes:
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    for r in rows:
        w.writerow([r.get(c, "") for c in header])
    text = buf.getvalue()
    if not end_lf:
        text = text.rstrip("\n")
    return text.encode("utf-8")


def _synthetic_rows() -> tuple[list[dict], dict]:
    """Rows with dyadic figures (exact float sums) and their expected sums."""
    def r(ms, ex, run, lst, bil, cpu, n, notes=""):
        return {"timestamp_utc": "2026-01-01T00:00:00Z", "run_id": run, "milestone": ms, "experiment": ex,
                "cost_usd_list": lst, "cost_usd_billed_est": bil, "cpu_core_hours": cpu, "n_calls": n,
                "notes": notes}

    rows = [
        r("M0", "llm-smoke", "r0", "0.25", "", "", "2"),                            # blank billed
        r("M1", "pilot", "r1", "", "0.5", "0.5", "3", "a, b, \"c\", d"),            # blank list; quoted notes
        r("M2", "gate-strategy-tag", "t1", "1.5", "1.25", "1", "10"),             # list above billed
        r("M2", "gate-strategy-tag", "t2", "0.75", "1.0", "", "4"),               # billed above list; blank CPU
        r("M2", "gate-strategy-tag-x", "t3", "2", "2", "0", "1"),                 # look-alike
        r("M3", "gate-strategy-audit", "a1", "4", "3", "0.5", "5"),               # look-alike for the tagger; M3
        r("M3 ", "m3-real-greedy", "g1", "8", "", "0.5", "6"),                    # trailing space: not M3
        r("m3", "m3-real-greedy", "g2", "16", "", "", "7"),                       # lower case: not M3
        r("M3", "m3-real-greedy", "g3", "32", "33", " ", "8"),                    # whitespace-only CPU
        r("M4", "m4-sonnet", "s1", "64", "", "", "9"),
        r("M3", "gate-strategy-tag", "t4", "0.125", "", "", "1"),                 # tagger label, wrong milestone
    ]
    expected = {
        "C102.total": 0.25 + 0.5 + 1.5 + 1.0 + 2 + 4 + 8 + 16 + 33 + 64 + 0.125,
        "C102.m3": 4 + 33 + 0.125,
        "C102.m4": 64.0,
        "C102.tagger": 1.5 + 1.0,
        "cpu_sum": 0.5 + 1 + 0.5 + 0.5,  # 2.5: an exact half with an even integer part
        "C102.cpu_h": 2,
        "tagger_rows": 2,
        "tagger_run_ids": 2,
    }
    return rows, expected


def _synthetic_plan(m3_cap: str, mvp_cap: str, *, drop_m3: bool = False, dup_m3: bool = False) -> str:
    rows = ["| M0 | smoke | $0-10 | $15 |",
            "| M2 | grid | $93-183 | $320 |"]
    if not drop_m3:
        rows.append(f"| M3 | loops, $45.67 for 480 | $226-276 | ~~$200~~ ${m3_cap} (raised; was ~~$180~~) |")
    if dup_m3:
        rows.append("| M3 | again | $1 | $999 |")
    rows.append("| M4 | demo | — | ~~$40~~ ~~$120~~ $270 |")
    rows.append(f"| **MVP total** | Sum of the rows above | **$220** to **$610** | **${mvp_cap} overall; binds "
                f"before the per-phase caps.** Then $1,234.50 |")
    return "\n".join([
        "# Plan", "", "## 12. Milestones", "", "| Phase | Items | Expected | Hard cap |", "|---|---|---|---|",
        "| M3 | outside section 13 | $1 | $1 |", "",
        "## 13. Budget", "", "Some text with $5 and | pipes |.", "",
        "| Model | Share | Price | Cap | Cost |", "|---|---|---|---|---|", "| M3 | 1% | $0.001 | $7 | $0.16 |", "",
        "**Per phase** (typical-heavy).", "",
        "| Phase | Items | Expected | Hard cap |", "|---|---|---|---|", *rows,
        "| Phase 2 LM | GPU | $100-240 | $300 (separate approval) |",
        "", "The researcher's cash budget.", "",
        "## 14. Kill criteria", "", "| Phase | Items | Expected | Hard cap |", "|---|---|---|---|",
        "| M3 | after section 13 | $2 | $2 |", ""])


def self_test() -> int:
    from harness import budget, llm

    results: list[tuple[str, bool]] = []

    def check(name: str, ok) -> None:
        results.append((name, bool(ok)))
        print(f"{'pass' if ok else 'FAIL'}: {name}")

    header = list(llm.COLUMNS)
    rows, exp = _synthetic_rows()
    data = _csv_bytes(header, rows)
    pin = sha256_bytes(data)

    # 4.1-4.6 on the synthetic file
    res = compute_c102(data, lambda: None, pin)
    v = res["values"]
    check("synthetic file parses with no refusal", not res["refusals"] and not res["not_computed"])
    check("quoted notes cell with commas kept as one cell (row count)", res.get("n_rows") == len(rows))
    check("C102.total equals the expected sum (blank cells as 0; larger of list and billed)",
          v.get("C102.total") == exp["C102.total"])
    check("C102.m3 counts only milestone cell 'M3' as stored ('M3 ', 'm3' excluded; gate runs included)",
          v.get("C102.m3") == exp["C102.m3"])
    check("C102.m4 equals the expected sum", v.get("C102.m4") == exp["C102.m4"])
    check("C102.tagger counts (M2, gate-strategy-tag) under both run ids, no look-alikes",
          v.get("C102.tagger") == exp["C102.tagger"])
    tag_entry = next((e for e in res["groups"]["by_experiment"]
                      if e["milestone"] == "M2" and e["experiment"] == "gate-strategy-tag"), None)
    check("groups.json tagger group: 2 rows, 2 distinct run ids",
          tag_entry is not None and tag_entry["rows"] == exp["tagger_rows"]
          and tag_entry["n_run_ids"] == exp["tagger_run_ids"])
    check("groups.json total keeps the unrounded CPU sum (exact half, even integer part)",
          res["groups"]["total"]["cpu_core_hours"] == exp["cpu_sum"])
    check("C102.cpu_h: an exact half with an even integer part rounds down to the even integer",
          v.get("C102.cpu_h") == exp["C102.cpu_h"] and type(v.get("C102.cpu_h")) is int)
    check("agreement with harness.llm.spent_usd (total, M3, M4)",
          all(res["crosschecks"].get(k) for k in ("library_spent_usd_total", "library_spent_usd_M3",
                                                    "library_spent_usd_M4")))
    with tempfile.TemporaryDirectory(prefix="rederive-spend-selftest-") as tmp:
        p = Path(tmp) / "costs.csv"
        p.write_bytes(data)
        check("library spent_usd equals the expected total exactly on dyadic figures",
              llm.spent_usd(p) == exp["C102.total"] and llm.spent_usd(p, "M3") == exp["C102.m3"])
    check("groups.json sorted by key strings",
          [e["milestone"] for e in res["groups"]["by_milestone"]]
          == sorted(e["milestone"] for e in res["groups"]["by_milestone"])
          and [(e["milestone"], e["experiment"]) for e in res["groups"]["by_experiment"]]
          == sorted((e["milestone"], e["experiment"]) for e in res["groups"]["by_experiment"]))

    odd_rows = rows + [{"run_id": "z", "milestone": "M1", "experiment": "pilot", "cost_usd_list": "0",
                        "cost_usd_billed_est": "0", "cpu_core_hours": "1", "n_calls": "0"}]
    odd = _csv_bytes(header, odd_rows)
    res_odd = compute_c102(odd, lambda: None, sha256_bytes(odd))
    check("C102.cpu_h: an exact half with an odd integer part rounds up to the even integer",
          res_odd["values"].get("C102.cpu_h") == 4 and res_odd["groups"]["total"]["cpu_core_hours"] == 3.5)

    # torn last line: the original's rule keeps it, the library drops it; recorded, not refused
    torn = _csv_bytes(header, rows, end_lf=False)
    res_torn = compute_c102(torn, lambda: None, sha256_bytes(torn))
    check("no final LF: every record kept; csv_rows' count differs and is recorded",
          res_torn.get("n_rows") == len(rows) and res_torn["rows_info"]["ends_in_lf"] is False
          and res_torn["rows_info"]["n_rows_library_csv_rows"] == len(rows) - 1
          and res_torn["rows_info"]["equal"] is False)

    # refusals
    def refusal_of(rows_, header_=header) -> tuple[set, dict]:
        b = _csv_bytes(header_, rows_)
        rr = compute_c102(b, lambda: None, sha256_bytes(b))
        return set(rr["refusals"]), rr["not_computed"]

    def all_refused(nc: dict) -> bool:
        return sorted(nc) == sorted(C102_IDS)

    hdr_missing = [c for c in header if c != "cpu_core_hours"]
    cls, nc = refusal_of(rows, hdr_missing)
    check("refusal: missing column", cls == {"missing_column"} and all_refused(nc))
    bad = [dict(rows[0], milestone="  ")] + rows[1:]
    cls, nc = refusal_of(bad)
    check("refusal: empty milestone (whitespace only)", cls == {"empty_milestone"} and all_refused(nc))
    bad = rows[:3] + [dict(rows[3], cost_usd_billed_est="-0.5")] + rows[4:]
    cls, nc = refusal_of(bad)
    check("refusal: negative cell", cls == {"negative"} and all_refused(nc))
    bad = rows[:3] + [dict(rows[3], cpu_core_hours="1.0x")] + rows[4:]
    cls, nc = refusal_of(bad)
    check("refusal: non-numeric cell", cls == {"non_numeric"} and all_refused(nc))
    bad = rows[:3] + [dict(rows[3], cost_usd_list="NaN")] + rows[4:]
    cls, nc = refusal_of(bad)
    check("refusal: NaN cell", cls == {"nan"} and all_refused(nc))
    cls, nc = refusal_of([])
    check("refusal: no data row", cls == {"no_data_row"} and all_refused(nc))
    rr = compute_c102(data, lambda: b"other bytes\n", "0" * 64)
    check("refusal: pin mismatch (working and --costs-rev bytes both differ)",
          rr["refusals"] == ["pin_mismatch"] and all_refused(rr["not_computed"]) and rr["pin"]["match"] is False)
    rr = compute_c102(b"stale working bytes\n", lambda: data, pin)
    check("pin fallback: working bytes differ, the bytes at --costs-rev match and are used",
          rr["source"] == "git" and rr["pin"]["match"] is True and rr["values"].get("C102.total") == exp["C102.total"])

    # 4.7 on a synthetic plan
    lib_m3 = float(budget.MILESTONE_CAPS["M3"])
    m3_text = f"{lib_m3:,.0f}" if lib_m3 == int(lib_m3) else f"{lib_m3:,}"
    caps = extract_caps(_synthetic_plan(m3_text, "1,500"))
    check("plan: M3 cap read from the Hard cap cell with struck figures removed",
          caps["C89.m3_cap"]["value"] == lib_m3)
    check("plan: MVP cap read as the first dollar figure of the MVP total row's Hard cap cell (commas removed)",
          caps["C89.mvp_cap"]["value"] == 1500.0)
    caps = extract_caps(_synthetic_plan("250", "500", drop_m3=True))
    check("plan refusal: missing M3 row (the MVP row still read)",
          caps["C89.m3_cap"]["value"] is None and caps["C89.m3_cap"]["reason"] and caps["C89.mvp_cap"]["value"] == 500)
    caps = extract_caps(_synthetic_plan("250", "500", dup_m3=True))
    check("plan refusal: duplicated M3 row", caps["C89.m3_cap"]["value"] is None and caps["C89.m3_cap"]["reason"])
    caps = extract_caps("# Plan\n\n## 12. X\n\n## 14. Y\n")
    check("plan refusal: no section 13", all(caps[t]["value"] is None for t in C89_IDS))
    plan_ok = _synthetic_plan(m3_text, "1,500")
    prereg_ok = "\n".join(["x"] * (PREREG_BUDGET_LINE - 1) + [
        f"projects M3 above its ${m3_text} cap ... a cap change within the $1,500 total"]
        + ["x"] * (PREREG_K6_LINE - PREREG_BUDGET_LINE - 1)
        + ["| K6 | any time | Projected MVP spend > $1,500 after descoping | Stop |"]) + "\n"
    claude_ok = "The MVP's overall cap of $1,500 binds first.\n"
    c89 = compute_c89(plan_ok, plan_ok, prereg_ok, claude_ok)
    check("plan cross-checks all true on consistent texts", all(c89["crosschecks"].values()))
    c89 = compute_c89(plan_ok, None, prereg_ok, claude_ok.replace("1,500", "1,600"))
    check("plan cross-checks false recorded and noted (no plan at rev; CLAUDE.md differs), values kept",
          not c89["crosschecks"]["plan_rev_m3_same"] and not c89["crosschecks"]["claude_md_mvp_same"]
          and "cross-check false" in c89["notes"]["C89.mvp_cap"] and c89["values"].get("C89.mvp_cap") == 1500.0)

    # end to end: outputs, exit codes, refusal to overwrite
    with tempfile.TemporaryDirectory(prefix="rederive-spend-selftest-") as tmp:
        t = Path(tmp)
        (t / "costs.csv").write_bytes(data)
        (t / "PLAN.md").write_bytes(plan_ok.encode("utf-8"))
        (t / "PREREG.md").write_bytes(prereg_ok.encode("utf-8"))
        (t / "CLAUDE.md").write_bytes(claude_ok.encode("utf-8"))
        base = ["--costs", str(t / "costs.csv"), "--costs-sha256", pin, "--plan", str(t / "PLAN.md"),
                "--plan-rev", "no-such-rev-selftest", "--costs-rev", "no-such-rev-selftest",
                "--prereg", str(t / "PREREG.md"), "--claude-md", str(t / "CLAUDE.md")]
        sink = io.StringIO()
        with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
            code_ok = main(["--out", str(t / "out1")] + base)
            code_again = main(["--out", str(t / "out1")] + base)
            base_bad = list(base)
            base_bad[base_bad.index("--costs-sha256") + 1] = "f" * 64
            code_bad = main(["--out", str(t / "out2")] + base_bad)
        vals = json.loads((t / "out1" / "values.json").read_text(encoding="utf-8"))
        meta = json.loads((t / "out1" / "meta.json").read_text(encoding="utf-8"))
        grp = json.loads((t / "out1" / "groups.json").read_text(encoding="utf-8"))
        every_once = sorted(list(vals["values"]) + list(vals["not_computed"])) == sorted(TOKEN_IDS)
        check("end to end: exit 0, every token once, cpu_h an integer, unrounded sums",
              code_ok == 0 and every_once and type(vals["values"].get("C102.cpu_h")) is int
              and vals["values"].get("C102.total") == exp["C102.total"]
              and set(vals) == {"unit", "values", "notes", "not_computed"})
        check("end to end: meta records outputs' sha256 and the costs pin; groups.json has total and groups",
              meta["outputs"]["values.json"] == sha256_bytes((t / "out1" / "values.json").read_bytes())
              and meta["costs_pin"]["match"] is True and grp["total"]["cpu_core_hours_whole"] == 2
              and not meta["crosschecks"]["plan_rev_m3_same"])
        check("end to end: LF line endings only", b"\r" not in (t / "out1" / "meta.json").read_bytes())
        check("end to end: refuses an output folder that already holds outputs (exit 3)", code_again == 3)
        vals2 = json.loads((t / "out2" / "values.json").read_text(encoding="utf-8"))
        check("end to end: pin mismatch gives exit 2 with the five C102 tokens not computed, C89 computed",
              code_bad == 2 and sorted(vals2["not_computed"]) == sorted(C102_IDS)
              and sorted(vals2["values"]) == sorted(C89_IDS))

    n_fail = sum(1 for _, ok in results if not ok)
    print(f"self-test: {len(results) - n_fail} passed, {n_fail} failed")
    return 0 if n_fail == 0 else 1


# --------------------------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.out:
        parser.error("--out is required (except with --self-test)")
    try:
        return run(args)
    except Exception as exc:  # noqa: BLE001 - exit 3 prints only the exception's type
        print(f"error: {type(exc).__name__}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
