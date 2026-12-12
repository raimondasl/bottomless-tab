"""Paper numbers: every number in the preprint draft, copied from a committed result file by a committed spec entry.

    uv run python -m analysis.paper_numbers check [--spec-dir analysis/paper_numbers_spec] [--only FILE ...]
    uv run python -m analysis.paper_numbers build --run-id ID [--spec-dir DIR] [--out results/paper-numbers/<ID>]
    uv run python -m analysis.paper_numbers fill --numbers numbers.json --in DRAFT.md --out FILLED.md [--list-unused]

**Why.** CLAUDE.md: "Every figure and number in a doc must come from a committed script run on these files." The
preprint is drafted in Markdown under ``drafts/preprint/`` (gitignored), converted to Word with pandoc and to PDF with
Word. Every number in the draft is written as a token ``{{ID}}``. A spec entry (``analysis/paper_numbers_spec/*.json``,
one file per section of the outline's claims ledger; the format is in that folder's README.md) names the committed
file that holds the number, where in the file it is (a JSON path, a CSV row and column, or a Markdown line and regex
pinned by the line's sha256), and how it is printed. This script copies and formats; it computes nothing.

**Commands.**
- ``check``: load every spec file (or only those ``--only`` names), resolve and format every entry, and print one line
  per entry, ``<id>\\t<text>\\tok`` or ``<id>\\t<text>\\tMISMATCH expected <expect>`` (an entry that cannot be resolved
  prints ``<id>\\t\\tREFUSED <reason>``). Exit 0 only if every entry resolves and matches its ``expect``. Reads only
  the source files the entries name. It does not need a clean tree (for development).
- ``build``: as ``check`` over every spec file, but refused unless every spec file and every source file is tracked by
  git and its working bytes are HEAD's blob (``git hash-object`` of the bytes read against ``git rev-parse
  HEAD:<path>``), unless every entry matches its ``expect``, and unless ``--out`` does not exist. Writes
  ``numbers.json``, ``numbers.md`` and ``meta.json`` there. ``meta.json`` records the command as parsed, every path
  repository-relative (or only its last name, outside the repository). git is run with ``--no-optional-locks``, so
  ``git status`` does not rewrite the index.
- ``fill``: replace every ``{{ID}}`` in a draft with its text from a ``numbers.json``. Refused for an unknown id, an
  existing ``--out``, an ``--out`` inside the repository that git does not ignore, or a ``{{`` or ``}}`` left after
  filling.

**Formats** (``fmt``): ``raw`` (a JSON number as Python's repr, a string as stored), ``fixed:N`` (``format(x, '.Nf')``,
round half-even on the stored binary value), ``signed:N`` (``fixed:N`` with ``+`` for a value above zero after
rounding), ``fixed_commas:N`` (``fixed:N`` with thousands commas), ``int``, ``int_commas``, ``pct:N`` (x*100, N decimals
and ``%``) and ``usd:N`` (``$`` then ``fixed:N``).
Every format but ``raw`` writes a negative number with the Unicode minus sign U+2212; a value that rounds to zero is
printed without a sign. A string value (a CSV cell, a Markdown capture, a JSON string) is read as a number for the
numeric formats: a leading ``+``, ``-`` or U+2212, and thousands commas in groups of three, are accepted.

Standard library only. A refusal prints one line ``refused: <reason>`` to stderr and exits 2; any other exception
prints ``refused: internal error (<ExceptionType>)`` and exits 2. No traceback is printed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = Path(__file__).resolve()
MODULE = "analysis.paper_numbers"
SPEC_FORMAT = "bottomless-paper-numbers-spec-v1"
NUMBERS_FORMAT = "bottomless-paper-numbers-v1"
SPEC_DIR = "analysis/paper_numbers_spec"  # relative to the repository root
OUT_ROOT = "results/paper-numbers"
OUTPUTS = ("numbers.json", "numbers.md", "meta.json")
LF = "\n"
MINUS = "\u2212"

ID_RE = re.compile(r"[A-Za-z0-9_.-]+")
RUN_ID_RE = re.compile(r"[a-z0-9][a-z0-9-]*")
TOKEN_RE = re.compile(r"\{\{([A-Za-z0-9_.-]+)\}\}")
SHA256_RE = re.compile(r"[0-9a-f]{64}")
FMT_RE = re.compile(r"(?P<plain>raw|int|int_commas)|(?P<kind>fixed|fixed_commas|signed|pct|usd):(?P<n>10|[0-9])")
MAX_DECIMALS = 10

SPEC_KEYS = {"format", "section", "entries"}
ENTRY_KEYS = {"id", "file", "json", "csv", "md", "fmt", "expect", "note"}
LOCATORS = ("json", "csv", "md")
MD_KEYS = {"line", "regex", "line_sha256"}
CSV_KEYS = {"row", "column"}
# Never a source, even for check (CLAUDE.md: the master seed lives in private/; results/raw/ holds the raw logs).
NEVER_READ = ("private/", "results/raw/")

_NUM_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_INT_RE = re.compile(r"[+-]?[0-9]+")
_COMMAS_RE = re.compile(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?")


class Refused(ValueError):
    """The request cannot be met as asked; the message is one line for stderr."""


class _DuplicateKey(Exception):
    pass


# spec files -----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Entry:
    id: str
    file: str  # repository-relative, POSIX slashes
    kind: str  # "json", "csv" or "md"
    locator: object  # the locator's value as the spec gives it
    fmt: str
    expect: str | None
    note: str | None
    spec: str  # the spec file's name, for messages

    def locator_obj(self) -> dict:
        return {self.kind: self.locator}


@dataclass(frozen=True)
class SpecFile:
    path: Path
    data: bytes  # the bytes parsed (build checks these against HEAD)
    section: str
    entries: tuple[Entry, ...]


def _pairs(pairs: list) -> dict:
    out: dict = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKey(k)
        out[k] = v
    return out


def _no_constant(name: str):
    raise Refused(f"{name} is not JSON")


def parse_fmt(fmt: object) -> tuple[str, int | None]:
    """("fixed", 2) for "fixed:2"; ("int", None) for "int". Refused for anything else."""
    m = FMT_RE.fullmatch(fmt) if isinstance(fmt, str) else None
    if m is None:
        raise Refused(f"fmt {fmt!r} is not one of raw, int, int_commas, fixed:N, fixed_commas:N, signed:N, pct:N, "
                      f"usd:N "
                      f"(N 0 to {MAX_DECIMALS})")
    if m.group("plain"):
        return m.group("plain"), None
    n = int(m.group("n"))
    if n > MAX_DECIMALS:
        raise Refused(f"fmt {fmt!r}: N must be 0 to {MAX_DECIMALS}")
    return m.group("kind"), n


def check_rel(rel: object, what: str) -> str:
    """A repository-relative POSIX path with no '.', '..' or empty part, outside private/ and results/raw/."""
    if not isinstance(rel, str) or not rel:
        raise Refused(f"{what}: a repository-relative path is required")
    if rel.startswith("/") or "\\" in rel or ":" in rel:
        raise Refused(f"{what} {rel!r}: not a repository-relative POSIX path")
    parts = rel.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise Refused(f"{what} {rel!r}: no empty, '.' or '..' part is allowed")
    if any(p != p.rstrip(". ") for p in parts):  # Windows drops a trailing dot or space: "raw." opens "raw"
        raise Refused(f"{what} {rel!r}: no part may end in a dot or a space")
    low = rel.lower()
    if any(low.startswith(p) for p in NEVER_READ):
        raise Refused(f"{what} {rel!r}: files under {' and '.join(NEVER_READ)} are never read")
    return rel


def _check_json_locator(steps: object, where: str) -> list:
    if not isinstance(steps, list):
        raise Refused(f"{where}: json must be a list of path steps")
    for i, s in enumerate(steps, 1):
        if isinstance(s, bool):
            raise Refused(f"{where}: json step {i} is a boolean")
        if isinstance(s, str):
            continue
        if isinstance(s, int):
            if s < 0:
                raise Refused(f"{where}: json step {i} is a negative index")
            continue
        if isinstance(s, dict) and set(s) == {"where"} and isinstance(s["where"], dict) and s["where"]:
            continue
        raise Refused(f"{where}: json step {i} must be a key, an index or {{\"where\": {{field: value, ...}}}}")
    return steps


def _check_csv_locator(loc: object, where: str) -> dict:
    if not isinstance(loc, dict) or set(loc) != CSV_KEYS:
        raise Refused(f"{where}: csv must be {{\"row\": {{column: value, ...}}, \"column\": name}}")
    row, col = loc["row"], loc["column"]
    if not isinstance(row, dict) or not row or not all(isinstance(k, str) and isinstance(v, str)
                                                         for k, v in row.items()):
        raise Refused(f"{where}: csv row must be a non-empty object of column names to string values")
    if not isinstance(col, str) or not col:
        raise Refused(f"{where}: csv column must be a column name")
    return loc


def _check_md_locator(loc: object, where: str) -> dict:
    if not isinstance(loc, dict) or set(loc) != MD_KEYS:
        raise Refused(f"{where}: md must be {{\"line\": n, \"regex\": pattern, \"line_sha256\": hex}}")
    line, rx, sha = loc["line"], loc["regex"], loc["line_sha256"]
    if isinstance(line, bool) or not isinstance(line, int) or line < 1:
        raise Refused(f"{where}: md line must be a 1-based line number")
    if not isinstance(rx, str):
        raise Refused(f"{where}: md regex must be a string")
    try:
        groups = re.compile(rx).groups
    except re.error as e:
        raise Refused(f"{where}: md regex does not compile ({e})") from None
    if groups != 1:
        raise Refused(f"{where}: md regex must have exactly one capture group (it has {groups})")
    if not isinstance(sha, str) or not SHA256_RE.fullmatch(sha):
        raise Refused(f"{where}: md line_sha256 must be 64 lowercase hex digits")
    return loc


def _entry(obj: object, i: int, spec: str) -> Entry:
    where = f"spec {spec} entry {i}"
    if not isinstance(obj, dict):
        raise Refused(f"{where}: an entry must be an object")
    eid = obj.get("id")
    if not isinstance(eid, str) or not ID_RE.fullmatch(eid):
        raise Refused(f"{where}: id must match [A-Za-z0-9_.-]+")
    where = f"spec {spec} entry {eid}"
    unknown = sorted(set(obj) - ENTRY_KEYS)
    if unknown:
        raise Refused(f"{where}: unknown key(s) {', '.join(unknown)}")
    rel = check_rel(obj.get("file"), f"{where}: file")
    kinds = [k for k in LOCATORS if k in obj]
    if len(kinds) != 1:
        raise Refused(f"{where}: exactly one locator (json, csv or md) is required; it has {len(kinds)}")
    kind = kinds[0]
    loc = {"json": _check_json_locator, "csv": _check_csv_locator, "md": _check_md_locator}[kind](obj[kind], where)
    try:
        parse_fmt(obj.get("fmt"))
    except Refused as e:
        raise Refused(f"{where}: {e}") from None
    for k in ("expect", "note"):
        if k in obj and not isinstance(obj[k], str):
            raise Refused(f"{where}: {k} must be a string")
    return Entry(id=eid, file=rel, kind=kind, locator=loc, fmt=obj["fmt"], expect=obj.get("expect"),
                 note=obj.get("note"), spec=spec)


def load_spec_file(path: Path) -> SpecFile:
    path = Path(path)
    name = path.name
    try:
        data = path.read_bytes()
    except OSError as e:
        raise Refused(f"spec {name} cannot be read ({type(e).__name__})") from None
    try:
        doc = json.loads(data.decode("utf-8-sig"), object_pairs_hook=_pairs, parse_constant=_no_constant)
    except UnicodeDecodeError:
        raise Refused(f"spec {name} is not UTF-8") from None
    except json.JSONDecodeError as e:
        raise Refused(f"spec {name} is not JSON ({e.msg}, line {e.lineno})") from None
    except _DuplicateKey as e:
        raise Refused(f"spec {name} repeats the key {e.args[0]!r} in one object") from None
    except Refused as e:
        raise Refused(f"spec {name}: {e}") from None
    if not isinstance(doc, dict):
        raise Refused(f"spec {name} must be a JSON object")
    unknown = sorted(set(doc) - SPEC_KEYS)
    if unknown:
        raise Refused(f"spec {name}: unknown key(s) {', '.join(unknown)}")
    if doc.get("format") != SPEC_FORMAT:
        raise Refused(f"spec {name}: format must be {SPEC_FORMAT!r}")
    section = doc.get("section")
    if not isinstance(section, str) or not section:
        raise Refused(f"spec {name}: section must be a non-empty string")
    entries = doc.get("entries")
    if not isinstance(entries, list):
        raise Refused(f"spec {name}: entries must be a list")
    return SpecFile(path=path, data=data, section=section,
                    entries=tuple(_entry(e, i, name) for i, e in enumerate(entries, 1)))


def spec_paths(spec_dir: Path, only: list[str] | None = None) -> list[Path]:
    """The spec files: every *.json in spec_dir (by name), or the --only names (a path, or a name in spec_dir)."""
    spec_dir = Path(spec_dir)
    if not spec_dir.is_dir():
        raise Refused(f"spec folder {spec_dir.name or spec_dir} does not exist")
    if not only:
        paths = sorted((p for p in spec_dir.iterdir() if p.is_file() and p.suffix == ".json"), key=lambda p: p.name)
        if not paths:
            raise Refused(f"no spec files (*.json) in {spec_dir.name or spec_dir}")
        return paths
    out: list[Path] = []
    for v in only:
        p = spec_dir / v if len(Path(v).parts) == 1 else Path(v)  # a bare name is always the spec folder's file
        if not p.is_file():
            raise Refused(f"--only: no spec file {v}")
        if p.resolve() not in {q.resolve() for q in out}:
            out.append(p)
    return out


def load_specs(spec_dir: Path, only: list[str] | None = None) -> list[SpecFile]:
    """Every spec file's entries; an id in two entries (in one file or two) is refused."""
    specs = [load_spec_file(p) for p in spec_paths(spec_dir, only)]
    seen: dict[str, str] = {}
    for s in specs:
        for e in s.entries:
            if e.id in seen:
                raise Refused(f"duplicate id {e.id} (in {seen[e.id]} and {e.spec})")
            seen[e.id] = e.spec
    return specs


# source files ---------------------------------------------------------------------------------------------------------
class Sources:
    """The source files, read once each from under the repository root (only the ones the entries name)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self._bytes: dict[str, bytes] = {}
        self._parsed: dict[tuple[str, str], object] = {}

    def data(self, rel: str) -> bytes:
        if rel not in self._bytes:
            check_rel(rel, "file")
            p = self.root.joinpath(*rel.split("/"))
            real = _inside(self.root, p)
            if real is None:
                raise Refused(f"{rel}: resolves outside the repository")
            # The never-read rule holds for the resolved path too (a symlink, a junction or an 8.3 short name).
            check_rel(real, f"file {rel!r} resolves to")
            if not p.is_file():
                raise Refused(f"{rel}: no such file")
            try:
                self._bytes[rel] = p.read_bytes()
            except OSError as e:
                raise Refused(f"{rel}: cannot be read ({type(e).__name__})") from None
        return self._bytes[rel]

    def text(self, rel: str) -> str:
        try:
            return self.data(rel).decode("utf-8-sig")
        except UnicodeDecodeError:
            raise Refused(f"{rel}: not UTF-8") from None

    def json(self, rel: str) -> object:
        key = ("json", rel)
        if key not in self._parsed:
            try:
                self._parsed[key] = json.loads(self.text(rel))
            except json.JSONDecodeError as e:
                raise Refused(f"{rel}: not JSON ({e.msg}, line {e.lineno})") from None
        return self._parsed[key]

    def csv(self, rel: str) -> tuple[list[str], list[list[str]]]:
        key = ("csv", rel)
        if key not in self._parsed:
            try:
                rows = [r for r in csv.reader(io.StringIO(self.text(rel), newline="")) if r]
            except csv.Error as e:
                raise Refused(f"{rel}: not CSV ({e})") from None
            if not rows:
                raise Refused(f"{rel}: an empty CSV")
            header, body = rows[0], rows[1:]
            if len(set(header)) != len(header):
                raise Refused(f"{rel}: the header repeats a column name")
            for r in body:
                if len(r) != len(header):
                    raise Refused(f"{rel}: a row has {len(r)} fields, the header {len(header)}")
            self._parsed[key] = (header, body)
        return self._parsed[key]  # type: ignore[return-value]

    def lines(self, rel: str) -> list[str]:
        key = ("md", rel)
        if key not in self._parsed:
            parts = self.text(rel).split("\n")
            if parts and parts[-1] == "":
                parts.pop()  # the final line ending is not a line
            self._parsed[key] = [p[:-1] if p.endswith("\r") else p for p in parts]
        return self._parsed[key]  # type: ignore[return-value]


def _same(a: object, b: object) -> bool:
    """JSON equality that keeps booleans apart from numbers (Python's True == 1)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)  # type: ignore[union-attr,index]
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))  # type: ignore[arg-type]
    return a == b


def walk_json(doc: object, steps: list) -> object:
    cur = doc
    for i, s in enumerate(steps, 1):
        if isinstance(s, str):
            if not isinstance(cur, dict):
                raise Refused(f"json step {i} {s!r}: the value there is a {_kind(cur)}, not an object")
            if s not in cur:
                raise Refused(f"json step {i}: no key {s!r}")
            cur = cur[s]
        elif isinstance(s, int) and not isinstance(s, bool):
            if not isinstance(cur, list):
                hint = f" (an object's keys are strings: use \"{s}\")" if isinstance(cur, dict) else ""
                raise Refused(f"json step {i} {s}: the value there is a {_kind(cur)}, not a list{hint}")
            if not 0 <= s < len(cur):
                raise Refused(f"json step {i}: index {s} is out of range ({len(cur)} elements)")
            cur = cur[s]
        else:
            cond = s["where"]
            if not isinstance(cur, list):
                raise Refused(f"json step {i} where: the value there is a {_kind(cur)}, not a list")
            hits = [x for x in cur if isinstance(x, dict) and all(k in x and _same(x[k], v) for k, v in cond.items())]
            if len(hits) != 1:
                raise Refused(f"json step {i} where {json.dumps(cond, ensure_ascii=False)}: {len(hits)} matches, "
                              "exactly 1 is required")
            cur = hits[0]
    return cur


def csv_cell(table: tuple[list[str], list[list[str]]], loc: dict) -> str:
    header, rows = table
    crit, col = loc["row"], loc["column"]
    missing = [c for c in [*crit, col] if c not in header]
    if missing:
        raise Refused(f"csv: no column(s) {', '.join(repr(c) for c in missing)}")
    idx = {h: i for i, h in enumerate(header)}
    hits = [r for r in rows if all(r[idx[c]] == v for c, v in crit.items())]
    if len(hits) != 1:
        raise Refused(f"csv row {json.dumps(crit, ensure_ascii=False)}: {len(hits)} matches, exactly 1 is required")
    return hits[0][idx[col]]


def line_sha256(text: str) -> str:
    """The sha256 an md locator pins: of the line's text (UTF-8) without its line ending."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def md_value(lines: list[str], loc: dict) -> str:
    n = loc["line"]
    if n > len(lines):
        raise Refused(f"md line {n} is past the end ({len(lines)} lines)")
    text = lines[n - 1]
    got = line_sha256(text)
    if got != loc["line_sha256"]:
        raise Refused(f"md line {n}'s sha256 is {got[:12]}..., the spec pins {loc['line_sha256'][:12]}... "
                      "(the file changed or the line moved)")
    found = list(re.finditer(loc["regex"], text))
    if len(found) != 1:
        raise Refused(f"md regex matches line {n} {len(found)} times, exactly 1 is required")
    v = found[0].group(1)
    if v is None:
        raise Refused(f"md regex's capture group took no part in the match on line {n}")
    return v


def locate(e: Entry, src: Sources) -> object:
    """The entry's value as stored: a JSON value, a CSV cell (a string) or a Markdown capture (a string)."""
    if e.kind == "json":
        return walk_json(src.json(e.file), e.locator)  # type: ignore[arg-type]
    if e.kind == "csv":
        return csv_cell(src.csv(e.file), e.locator)  # type: ignore[arg-type]
    return md_value(src.lines(e.file), e.locator)  # type: ignore[arg-type]


# formats --------------------------------------------------------------------------------------------------------------
def _kind(v: object) -> str:
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    return {dict: "object", list: "list", str: "string", int: "number", float: "number"}.get(type(v), type(v).__name__)


def to_number(value: object) -> int | float:
    """A JSON number, or a string read as one (leading +, - or U+2212; thousands commas in groups of three)."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise Refused(f"a {_kind(value)} is not a number")
    if isinstance(value, str):
        s = value.strip()
        if s.startswith(MINUS):
            s = "-" + s[len(MINUS):]
        if _COMMAS_RE.fullmatch(s):
            s = s.replace(",", "")
        if _INT_RE.fullmatch(s):
            return int(s)
        if not _NUM_RE.fullmatch(s):
            raise Refused(f"the string {value!r} is not a number")
        value = float(s)
    if isinstance(value, float) and not math.isfinite(value):
        raise Refused(f"{value!r} is not a finite number")
    return value


def _fixed(x: int | float, n: int, sep: str = "") -> str:
    mag = format(abs(x), f"{sep}.{n}f")
    if x < 0 and any(c in "123456789" for c in mag):
        return MINUS + mag
    return mag  # a value that rounds to zero is printed without a sign


def format_value(value: object, fmt: str) -> str:
    kind, n = parse_fmt(fmt)
    if kind == "raw":
        if isinstance(value, str):
            return value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise Refused(f"raw: a {_kind(value)} is neither a number nor a string")
        if isinstance(value, float) and not math.isfinite(value):
            raise Refused(f"raw: {value!r} is not a finite number")
        return repr(value)
    x = to_number(value)
    if kind in ("int", "int_commas"):
        if isinstance(x, float):
            if not x.is_integer():
                raise Refused(f"{kind}: {value!r} is not an integer")
            x = int(x)
        mag = format(abs(x), "," if kind == "int_commas" else "d")
        return MINUS + mag if x < 0 else mag
    assert n is not None
    if kind == "fixed":
        return _fixed(x, n)
    if kind == "fixed_commas":
        return _fixed(x, n, ",")
    if kind == "signed":
        out = _fixed(x, n)
        return "+" + out if x > 0 and any(c in "123456789" for c in out) else out
    if kind == "pct":
        return _fixed(x * 100, n) + "%"
    return "$" + _fixed(x, n)  # usd


def resolve(e: Entry, src: Sources) -> tuple[object, str]:
    v = locate(e, src)
    return v, format_value(v, e.fmt)


# git and paths --------------------------------------------------------------------------------------------------------
def _inside(root: Path, p: Path) -> str | None:
    """p relative to the repository root (POSIX), or None if p lies outside it."""
    try:
        return Path(p).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return None


def _show(root: Path, p: Path) -> str:
    r = _inside(root, p)
    return r if r is not None else str(p)


def _git(root: Path, *args: str, data: bytes | None = None, ok: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
    # --no-optional-locks: git status would otherwise refresh and rewrite .git/index; these calls only read.
    cmd = ["git", "--no-optional-locks", "-C", str(root), *args]
    try:
        if data is None:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, timeout=120)
        else:
            p = subprocess.run(cmd, input=data, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise Refused(f"git {args[0]} failed ({type(e).__name__})") from None
    if p.returncode not in ok:
        msg = p.stderr.decode("utf-8", errors="replace").strip().splitlines()
        raise Refused(f"git {args[0]} exited {p.returncode}" + (f": {msg[0][:200]}" if msg else ""))
    return p


def _split_z(out: bytes) -> list[str]:
    return [x for x in out.decode("utf-8", errors="surrogateescape").split("\0") if x]


def require_committed(root: Path, files: dict[str, bytes]) -> None:
    """Every path is tracked by git and the bytes read are HEAD's blob (git hash-object against rev-parse)."""
    tracked = set(_split_z(_git(root, "ls-files", "-z").stdout))
    for rel, data in files.items():
        if rel not in tracked:
            raise Refused(f"{rel} is not tracked by git")
        head = _git(root, "rev-parse", "--verify", "--quiet", f"HEAD:./{rel}", ok=(0, 1, 128))
        if head.returncode != 0:
            raise Refused(f"{rel} is not in HEAD (commit it first)")
        work = _git(root, "hash-object", "--stdin", f"--path={rel}", data=data)
        if work.stdout.strip() != head.stdout.strip():
            raise Refused(f"{rel}: the working file differs from HEAD's (commit it first)")


def git_state(root: Path) -> dict:
    """The commit and the dirty flag: git status --porcelain --untracked-files=no lists a path outside results/."""
    commit = _git(root, "rev-parse", "HEAD").stdout.decode().strip()
    fields = _split_z(_git(root, "status", "--porcelain", "-z", "--untracked-files=no").stdout)
    paths, i = [], 0
    while i < len(fields):
        xy, path = fields[i][:2], fields[i][3:]
        paths.append(path)
        i += 1
        if ("R" in xy or "C" in xy) and i < len(fields):
            paths.append(fields[i])  # the other side of a rename or copy
            i += 1
    dirty = sorted({p for p in paths if not p.startswith("results/")})
    return {"commit": commit, "dirty_tracked": bool(dirty), "dirty_tracked_paths": dirty,
            "rule": "git status --porcelain --untracked-files=no lists a path outside results/"}


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _write_new(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    with open(path, "xb") as f:  # never overwrites
        f.write(data)
    return _sha(data)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _shown_path(p: Path, root: Path) -> str:
    """A path for meta.json: repository-relative, or only its last name when it lies outside (no home folder)."""
    r = _inside(root, p)
    return r if r is not None else (Path(p).resolve().name or "<outside the repository>")


def command_line(cmd: str, opts: list[tuple[str, object]], root: Path) -> str:
    """The command as parsed, not as typed: options spelled out in full, every path repository-relative (or its last
    name only, when it lies outside), so that no relative '../' path or home folder reaches meta.json."""
    toks = [cmd]
    for k, v in opts:
        if v is not None:
            toks += [k, _shown_path(v, root) if isinstance(v, Path) else str(v)]
    return f"uv run python -m {MODULE} " + " ".join(shlex.quote(t) for t in toks)


# commands -------------------------------------------------------------------------------------------------------------
def run_check(*, spec_dir: Path, only: list[str] | None, root: Path) -> int:
    specs = load_specs(spec_dir, only)
    src = Sources(root)
    bad: list[tuple[str, str]] = []
    mismatched: list[str] = []
    n = 0
    for s in specs:
        for e in s.entries:
            n += 1
            try:
                _, text = resolve(e, src)
            except Refused as x:
                print(f"{e.id}\t\tREFUSED {x}")
                bad.append((e.id, str(x)))
                continue
            if e.expect is not None and text != e.expect:
                print(f"{e.id}\t{text}\tMISMATCH expected {e.expect}")
                mismatched.append(e.id)
            else:
                print(f"{e.id}\t{text}\tok")
    if bad or mismatched:
        first = f"{bad[0][0]}: {bad[0][1]}" if bad else mismatched[0]
        raise Refused(f"{len(bad)} of {n} entries did not resolve and {len(mismatched)} do not match their expect "
                      f"(first: {first})")
    return 0


def render_md(run_id: str, numbers: dict, spec_dir_rel: str) -> str:
    def cell(s: str) -> str:
        return s.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
    L = [f"# Paper numbers ({run_id})", "",
         f"Generated by `analysis/paper_numbers.py build` from the spec files in `{spec_dir_rel}`; do not edit by "
         "hand. Each text is copied from the committed file beside it and formatted; nothing is recomputed.", "",
         f"Entries: {len(numbers)}.", "", "| id | text | file |", "|---|---|---|"]
    L += [f"| {i} | {cell(r['text'])} | `{r['file']}` |" for i, r in numbers.items()]
    return LF.join(L) + LF


def run_build(*, run_id: str, spec_dir: Path | None, out: Path | None, root: Path) -> int:
    started = _now()
    root = Path(root)
    if not isinstance(run_id, str) or not RUN_ID_RE.fullmatch(run_id):
        raise Refused(f"run id {run_id!r} must match [a-z0-9][a-z0-9-]*")
    command = command_line("build", [("--run-id", run_id), ("--spec-dir", None if spec_dir is None else Path(spec_dir)),
                                     ("--out", None if out is None else Path(out))], root)
    spec_dir = Path(spec_dir) if spec_dir is not None else root.joinpath(*SPEC_DIR.split("/"))
    out = Path(out) if out is not None else root.joinpath(*OUT_ROOT.split("/"), run_id)
    if out.exists() or out.is_symlink():
        raise Refused(f"{_show(root, out)} already exists; a build never writes into an existing folder")
    spec_dir_rel = _inside(root, spec_dir)
    if spec_dir_rel is None:
        raise Refused("the spec folder is outside the repository")
    specs = load_specs(spec_dir)
    entries = [e for s in specs for e in s.entries]
    if not entries:
        raise Refused("the spec files hold no entries")
    files: dict[str, bytes] = {}
    spec_rows = []
    for s in specs:
        rel = _inside(root, s.path)
        if rel is None:
            raise Refused(f"spec {s.path.name} is outside the repository")
        files[rel] = s.data
        spec_rows.append({"path": rel, "sha256": _sha(s.data), "section": s.section, "entries": len(s.entries)})
    src = Sources(root)
    source_rels = list(dict.fromkeys(e.file for e in entries))
    for rel in source_rels:
        if rel in files and src.data(rel) != files[rel]:
            raise Refused(f"{rel} changed while it was read")
        files.setdefault(rel, src.data(rel))
    require_committed(root, files)
    numbers: dict[str, dict] = {}
    for e in entries:
        try:
            value, text = resolve(e, src)
        except Refused as x:
            raise Refused(f"entry {e.id} ({e.file}): {x}") from None
        if e.expect is not None and text != e.expect:
            raise Refused(f"entry {e.id}: {text!r} does not match its expect {e.expect!r}")
        numbers[e.id] = {"value": value, "text": text, "file": e.file, "file_sha256": _sha(src.data(e.file)),
                         "locator": e.locator_obj(), "fmt": e.fmt}
    git = git_state(root)
    doc = {"format": NUMBERS_FORMAT, "run_id": run_id, "numbers": numbers}
    out.mkdir(parents=True)
    shas = {"numbers.json": _write_new(out / "numbers.json",
                                       json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + LF),
            "numbers.md": _write_new(out / "numbers.md", render_md(run_id, numbers, spec_dir_rel))}
    meta = {"experiment": "paper-numbers", "run_id": run_id, "generated_by": "analysis/paper_numbers.py",
            "script_sha256": _sha(SCRIPT.read_bytes()), "git": git, "spec_dir": spec_dir_rel,
            "spec_files": spec_rows,
            "source_files": [{"path": r, "sha256": _sha(src.data(r))} for r in source_rels],
            "entries": len(entries), "outputs": dict(shas), "command": command,
            "python": platform.python_version(), "paid_calls": 0, "cost_usd": 0.0,
            "started_utc": started, "finished_utc": _now(), "exit_reason": "done"}
    shas["meta.json"] = _write_new(out / "meta.json", json.dumps(meta, indent=1, ensure_ascii=False) + LF)
    for name in OUTPUTS:
        print(f"wrote {_show(root, out / name)} sha256 {shas[name]}")
    print(f"entries: {len(entries)}")
    return 0


def read_numbers(path: Path) -> dict[str, str]:
    """id -> text from a numbers.json (format bottomless-paper-numbers-v1)."""
    path = Path(path)
    try:
        doc = json.loads(path.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        raise Refused(f"--numbers {path.name}: no such file") from None
    except OSError as e:
        raise Refused(f"--numbers {path.name}: cannot be read ({type(e).__name__})") from None
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise Refused(f"--numbers {path.name}: not a UTF-8 JSON file") from None
    if not isinstance(doc, dict) or doc.get("format") != NUMBERS_FORMAT or not isinstance(doc.get("numbers"), dict):
        raise Refused(f"--numbers {path.name}: not a {NUMBERS_FORMAT} file")
    texts: dict[str, str] = {}
    for k, r in doc["numbers"].items():
        if not ID_RE.fullmatch(k) or not isinstance(r, dict) or not isinstance(r.get("text"), str):
            raise Refused(f"--numbers {path.name}: entry {k!r} has no text")
        texts[k] = r["text"]
    return texts


def run_fill(*, numbers: Path, draft: Path, out: Path, root: Path, list_unused: bool) -> int:
    root, out, draft = Path(root), Path(out), Path(draft)
    texts = read_numbers(numbers)
    if out.exists() or out.is_symlink():
        raise Refused(f"--out {_show(root, out)} already exists")
    rel = _inside(root, out)
    if rel is not None:
        ignored = _git(root, "check-ignore", "-q", "--", rel, ok=(0, 1))
        if ignored.returncode != 0:
            raise Refused(f"--out {rel} is inside the repository and not gitignored")
    if not out.parent.is_dir():
        raise Refused(f"--out: the folder {_show(root, out.parent)} does not exist")
    try:
        text = draft.read_bytes().decode("utf-8")
    except FileNotFoundError:
        raise Refused(f"--in {draft.name}: no such file") from None
    except OSError as e:
        raise Refused(f"--in {draft.name}: cannot be read ({type(e).__name__})") from None
    except UnicodeDecodeError:
        raise Refused(f"--in {draft.name}: not UTF-8") from None
    used = TOKEN_RE.findall(text)
    unknown = sorted(set(used) - texts.keys())
    if unknown:
        more = f" and {len(unknown) - 10} more" if len(unknown) > 10 else ""
        raise Refused(f"unknown id(s) in the draft: {', '.join(unknown[:10])}{more}")
    filled = TOKEN_RE.sub(lambda m: texts[m.group(1)], text)
    left = [(filled.find(b), b) for b in ("{{", "}}") if b in filled]
    if left:
        pos, b = min(left)
        raise Refused(f"'{b}' remains after filling (line {filled.count(LF, 0, pos) + 1} of the filled text)")
    sha = _write_new(out, filled)
    distinct = set(used)
    unused = [k for k in texts if k not in distinct]
    print(f"filled {len(used)} tokens ({len(distinct)} distinct); unused ids: {len(unused)}")
    if list_unused:
        for k in unused:
            print(k)
    print(f"wrote {_show(root, out)} sha256 {sha}")
    return 0


# command line ---------------------------------------------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    def error(self, message: str):  # one "refused:" line instead of usage and a message
        raise Refused(message)


def build_parser(root: Path) -> argparse.ArgumentParser:
    ap = _Parser(prog=f"uv run python -m {MODULE}", description=__doc__.split(LF)[0])
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="{check,build,fill}")
    default_spec = root.joinpath(*SPEC_DIR.split("/"))
    c = sub.add_parser("check", help="resolve and format every entry; compare with its expect")
    c.add_argument("--spec-dir", type=Path, default=default_spec, help=f"spec folder (default {SPEC_DIR})")
    c.add_argument("--only", nargs="+", action="extend", metavar="FILE",
                   help="only these spec files (a path, or a file name in the spec folder)")
    b = sub.add_parser("build", help="write numbers.json, numbers.md and meta.json from committed files")
    b.add_argument("--run-id", required=True, help="the run id ([a-z0-9][a-z0-9-]*)")
    b.add_argument("--spec-dir", type=Path, default=None, help=f"spec folder (default {SPEC_DIR})")
    b.add_argument("--out", type=Path, default=None, help=f"output folder (default {OUT_ROOT}/<run id>; must not "
                                                          "exist)")
    f = sub.add_parser("fill", help="replace every {{ID}} in a draft with its text")
    f.add_argument("--numbers", type=Path, required=True, help="a build's numbers.json")
    f.add_argument("--in", dest="draft", type=Path, required=True, help="the draft (Markdown with {{ID}} tokens)")
    f.add_argument("--out", type=Path, required=True, help="the filled file (must not exist; gitignored or outside "
                                                           "the repository)")
    f.add_argument("--list-unused", action="store_true", help="also print the unused ids, one per line")
    return ap


def _utf8_streams() -> None:
    """Print U+2212 on a Windows pipe too (its default code page has no minus sign)."""
    for s in (sys.stdout, sys.stderr):
        enc = (getattr(s, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if enc != "utf8" and hasattr(s, "reconfigure"):
            try:
                s.reconfigure(encoding="utf-8")
            except Exception:  # noqa: BLE001 - a stream that cannot be reconfigured keeps its encoding
                pass


def main(argv: list[str] | None = None, *, root: Path | None = None) -> int:
    root = Path(root) if root is not None else REPO_ROOT
    argv = list(sys.argv[1:] if argv is None else argv)
    _utf8_streams()
    try:
        a = build_parser(root).parse_args(argv)
        if a.cmd == "check":
            return run_check(spec_dir=a.spec_dir, only=a.only, root=root)
        if a.cmd == "build":
            return run_build(run_id=a.run_id, spec_dir=a.spec_dir, out=a.out, root=root)
        return run_fill(numbers=a.numbers, draft=a.draft, out=a.out, root=root, list_unused=a.list_unused)
    except Refused as e:
        print(f"refused: {' '.join(str(e).split())}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - never a traceback
        print(f"refused: internal error ({type(e).__name__})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
