r"""G3's privacy screen (docs/g3-runbook.md section 1, item 7; section 3, Gap 6; section 6.3, B1): whether the held
cost rows, the run records and any other text files given hold an absolute path, a user name, an e-mail address or a
string shaped like a key or token, printed as true or false only.

    uv run python analysis/g3_screen.py [--held-costs] [--run-folder DIR ...] [--file FILE ...] [--tree DIR ...]
        [--terms-file FILE] --err FILE

Run from this checkout's root folder, ``REPO``, and refused otherwise; at least one of ``--held-costs``,
``--run-folder``, ``--file`` and ``--tree`` (else a usage refusal).

**The approved texts.**
- Section 1, item 7: "Commit them in Phase B's unopened PR, after a true-or-false screen for paths, user names, e-mail
  addresses and key-shaped strings." ("them": the held decide outputs, cost rows and run records.) And: "*The screen:*
  a committed script checks the cost rows and run records for absolute paths, user names, e-mail addresses and strings
  shaped like keys or tokens, and prints true or false only (Gap 6). It finds only what it is told to look for; any
  closer screen would mean opening the files. A false line stops and asks."
- Gap 6: "a committed script that checks the held cost rows and run records for absolute paths, user names, e-mail
  addresses and key-shaped strings, and prints true or false only. It runs on the 285H. *By:* Phase B's unopened PR
  (6.3, B1)."
- 6.3, B1: "First, the screen (section 1, item 7; Gap 6) runs on the 285H over the held cost rows and run records, and
  prints true or false only. A false line stops and asks."
- CLAUDE.md, "Secrets": "Never print, log or commit a key value."

**The inputs, in three groups** (the four kinds are approved; every rule below is Claude's choice).
- *held cost rows* (``--held-costs``): the bytes this checkout's working ``results/costs.csv`` appends to ``git
  cat-file blob HEAD:results/costs.csv``, under ``analysis/g3_cost_check.py``'s rules (``held_part``: the working copy
  ends in a line feed, HEAD's bytes are its prefix, the appended part holds a row; refused otherwise). Scanned as text
  and field by field (``csv``).
- *run records* (``--run-folder DIR``, repeatable): a folder ``results/loops/<id>`` of ``REPO`` (``<id>`` a run id,
  ``b1_check.SAFE_ID``) holding exactly ``meta.json``, ``partition.json`` and ``sessions.jsonl``, each a regular file:
  no other file, no subfolder, no symlink or junction, so the set committed is the set screened.
- *other files* (``--file FILE``, ``--tree DIR``, repeatable, together): text files of ``REPO``, or every file under a
  folder of ``REPO``, recursively. Only ``.json``, ``.jsonl``, ``.csv``, ``.md`` and ``.txt`` files and files named
  ``SHA256SUMS``; any other file refuses (a binary such as ``.npz`` cannot be screened as text), as does a symlink or
  junction anywhere on a path under ``REPO`` or in a tree. A missing ``--file`` or ``--tree`` refuses, and so does a
  ``--tree`` folder that holds no file (empty, or holding only empty subfolders), so that nothing passes having read
  nothing (Claude's choice). Phase B's line passes the six run folders and
  ``--held-costs``; which other files go through ``--tree`` is the main session's proposal, not decided here.

Every file is read as bytes and decoded as strict UTF-8 (else refused). A ``.json`` file, and each non-blank line of a
``.jsonl`` file, must parse (else refused); every key and string value it decodes to is scanned too (duplicate keys
kept), so an escape such as ``\u0040`` or ``\\`` is seen decoded. For ``.json`` and ``.jsonl`` files the path rules
apply to the decoded strings only, not the raw text (whose escaped backslashes would look like UNC paths); the other
kinds apply to both.

**The four kinds.**
1. *Absolute paths*: a Windows drive path (``(?<![A-Za-z0-9])[A-Za-z]:[\\/]``, which also finds ``C:\\…`` and
   ``file:///C:/…``); a UNC or device path (two backslashes not after a letter, digit, ``.``, ``_``, ``~``, ``-`` or
   backslash, then a host name, ``?`` or ``.``, then a backslash); a POSIX root from a fixed list (``/home/``,
   ``/Users/``, ``/root/``, ``/mnt/``, ``/media/``, ``/tmp/``, ``/var/``, ``/etc/``, ``/opt/``, ``/srv/``, ``/usr/``,
   ``/run/``, ``/proc/``, ``/private/``, ``/Volumes/``, ``/cygdrive/`` and Git Bash's ``/c/`` form, a single letter),
   not after a letter, digit, ``.``, ``_``, ``~``, ``:`` or ``-``. ``~/…`` and ``~\…`` (the runner's scrubbed home)
   and relative paths are not absolute.
2. *User names*: each term, case-insensitive, between non-alphanumeric boundaries. The terms: ``getpass.getuser()``;
   the variables ``USERNAME``, ``USER`` and ``LOGNAME``; ``Path.home().name``; ``git config user.name`` in ``REPO``
   (whole, and each word of at least 3 characters) and ``git config user.email`` (whole, and its local part); the
   owner in ``git remote get-url origin``, when it parses as a GitHub URL; and ``--terms-file``'s non-blank lines (a
   gitignored file, else refused; for example another machine's account name, if the researcher supplies one). An
   empty source is skipped; a term shorter than 3 characters, or no term at all, refuses. The terms are never printed.
3. *E-mail addresses*: ``(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}``. No
   address is exempt.
4. *Key- or token-shaped strings*, as two lines (the second is the likeliest false alarm, so the two can be told apart
   without opening anything):
   - *known formats and this machine's key values*: the exact value of every variable ``harness.runner.key_names()``
     names, from the environment and from ``REPO``/.env (the file ``runner.Roots.env_file`` names, read as
     ``llm.api_key`` reads it), each of at least 12 characters (a shorter value is not used); after a non-alphanumeric
     boundary, ``sk-`` (OpenAI, Anthropic's ``sk-ant-``, OpenRouter's ``sk-or-``) and 16 or more of
     ``[A-Za-z0-9_-]``, ``hf_`` and ``ghp_``/``gho_``/``ghs_``/``ghu_``/``ghr_`` and 16 or more letters or digits,
     ``github_pat_`` and 16 or more of ``[A-Za-z0-9_]``, ``AKIA``/``ASIA`` and 16 capitals or digits, ``AIza`` and 35
     of ``[A-Za-z0-9_-]``, ``xox[abprs]-`` and 16 or more of ``[A-Za-z0-9-]``; ``-----BEGIN … PRIVATE KEY-----``; a
     JWT (``eyJ….eyJ….``); ``Bearer`` and a token of 16 or more characters; an assignment such as ``api_key=``,
     ``secret:``, ``token=`` or ``password=`` whose value has 12 or more characters (not ``[REDACTED]``, the runner's
     placeholder);
   - *long random-looking strings*: a run of 32 or more of ``[A-Za-z0-9]`` between non-alphanumeric boundaries,
     holding a capital, a lower-case letter and a digit. Lower-case hex (sha256s, commits) and loop ids such as
     ``main-pool-000-d0-n200-F1-D1-K100-c2`` do not match.

It finds only what it is told to look for (the approved text's own limit).

**What it prints** (stdout, exactly; true or false only). For each group given, in this order, five lines, then one
summary line:

    held cost rows: no absolute paths: true|false
    held cost rows: no user names: true|false
    held cost rows: no e-mail addresses: true|false
    held cost rows: no known key or token formats: true|false
    held cost rows: no long random-looking strings: true|false
    run records: ... (the same five)
    other files: ... (the same five, for --file and --tree together)
    screen: true|false

A false line names only its group and kind: never the matched text, its file, line or position, any count, any file
size or sha256, a term, a key value or a field of a row or record. To locate a match without opening anything, the
screen can be run again on one input at a time (Claude's choice; whether any file may then be opened is the
researcher's decision).

**Exit codes.** 0 on ``screen: true``, 1 on ``screen: false``, 2 when refused: one fixed stderr line, ``refused:
<reason>``, before any line is printed, naming no path and echoing no value. An unexpected error refuses with a fixed
line too; only its type name and a fixed stage label go to ``--err``. Nothing else is written.

**The shared house rules** (``analysis/b1_real.py``'s form, ``analysis/b1_check.py``'s helpers unchanged, and
``analysis/g3_cost_check.py``'s stage rule): this checkout first on ``sys.path``; refused unless the working folder is
``REPO`` and the library modules it uses come from ``REPO``; ``--err`` through ``b1_check.private_files`` (a new file
in a gitignored folder that holds no tracked file, no reserved Windows name, none of the inputs), removed at the end
if empty, everything made removed on a refusal; every computation quiet (``b1_check._quiet``).
"""
from __future__ import annotations

import argparse
import csv
import getpass
import io
import json
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(REPO)]:
    sys.path.insert(0, str(REPO))  # this checkout first, before analysis or harness is imported

from analysis import b1_check as b1c  # noqa: E402 - after this checkout is first on sys.path
from analysis import g3_cost_check as gcc  # noqa: E402

Refusal = b1c.Refusal
LF = "\n"
GROUPS = {"held": "held cost rows", "runs": "run records", "other": "other files"}  # in printing order
KINDS = ("no absolute paths", "no user names", "no e-mail addresses", "no known key or token formats",
         "no long random-looking strings")
RUN_FILES = ("meta.json", "partition.json", "sessions.jsonl")
TEXT_SUFFIXES = (".json", ".jsonl", ".csv", ".md", ".txt")
SUMS_NAME = "SHA256SUMS"
USER_VARS = ("USERNAME", "USER", "LOGNAME")
MIN_TERM, MIN_KEY = 3, 12

# 1. absolute paths
DRIVE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]:[\\/]")
UNC = re.compile(r"(?<![A-Za-z0-9._~\\-])\\\\(?:[A-Za-z0-9][A-Za-z0-9._$-]*|[?.])\\")
POSIX = re.compile(r"(?<![A-Za-z0-9._~:-])/(?:home|Users|root|mnt|media|tmp|var|etc|opt|srv|usr|run|proc|private|"
                   r"Volumes|cygdrive|[A-Za-z])/")
PATH_RES = (DRIVE, UNC, POSIX)
# 3. e-mail addresses
EMAIL = re.compile(r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
# 4. known key and token formats
KEY_RES = (
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])hf_[A-Za-z0-9]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{16,}"),
    re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}"),
    re.compile(r"(?<![A-Za-z0-9])AIza[A-Za-z0-9_-]{35}"),
    re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{16,}"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"(?<![A-Za-z0-9_-])eyJ[A-Za-z0-9_-]+\.eyJ[A-Za-z0-9_-]+\."),
    re.compile(r"(?<![A-Za-z0-9])bearer\s+[A-Za-z0-9._~+/=-]{16,}", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])(?:api[_-]?key|secret|token|password|passwd)[\"']?\s*[:=]\s*[\"']?"
               r"(?!\[REDACTED\])[^\s\"',;\]}]{12,}", re.IGNORECASE),
)
# 5. long random-looking strings
LONG_RUN = re.compile(r"(?<![A-Za-z0-9])[A-Za-z0-9]{32,}(?![A-Za-z0-9])")
# a GitHub remote's owner: https://[user@]github.com/<owner>/..., ssh://git@github.com/<owner>/...,
# git@github.com:<owner>/...
GITHUB_URL = re.compile(r"^(?:(?:https?|ssh|git)://(?:[^@/]+@)?github\.com(?::\d+)?/|[^@/:\s]+@github\.com:)"
                        r"([A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)/", re.IGNORECASE)

RUN_FOLDER = ("a --run-folder is not results/loops/<id> holding exactly meta.json, partition.json and sessions.jsonl, "
              "each a regular file (no other file, subfolder, symlink or junction); nothing printed")
FILE_TYPE = ("a --file or --tree entry is missing or is not a .json, .jsonl, .csv, .md or .txt file or a file named "
             "SHA256SUMS; nothing printed")
LINK = ("a --run-folder, --file or --tree path passes through a symlink or junction, or a tree holds one; nothing "
        "printed")
EMPTY_TREE = "a --tree folder holds no file; nothing printed"
OUTSIDE = "a --run-folder, --file or --tree path is outside this checkout; nothing printed"
NOT_UTF8 = "a screened file or the --terms-file is not UTF-8; nothing printed"
BAD_JSON = "a .json file or a .jsonl line does not parse as JSON; nothing printed"
TERMS = "a user-name term is shorter than 3 characters, or there is no term; nothing printed"
TERMS_FILE = "the --terms-file is missing or is not a gitignored file; nothing printed"
NOT_MINE = ("analysis.b1_check, analysis.g3_cost_check, harness.runner, harness.llm or bottomless.seeds is not this "
            "checkout's code; nothing ran")


# the shared house rules ------------------------------------------------------------------------------------------
def _own_folder() -> None:
    """Refuses unless the working folder is this checkout's root, ``REPO`` (normcase)."""
    if os.path.normcase(str(Path.cwd().resolve())) != os.path.normcase(str(REPO)):
        raise Refusal(gcc.NOT_HERE)


def _own_code() -> None:
    """Refuses unless the library modules this script uses come from this checkout."""
    try:
        with b1c._quiet():
            import bottomless.seeds as seeds
            from harness import llm, runner
        mine = all(Path(m.__file__).resolve().is_relative_to(REPO) for m in (b1c, gcc, runner, llm, seeds))
    except BaseException:  # noqa: BLE001 - an import error's text is not printed
        mine = False
    if not mine:
        raise Refusal(NOT_MINE)


def _tf(v: bool) -> str:
    return "true" if v else "false"


# the inputs: paths (checked before anything is made) ---------------------------------------------------------------
def _link(p: Path) -> bool:
    return p.is_symlink() or os.path.isjunction(p)


def _inside(p: Path) -> Path:
    """``p`` (relative to ``REPO``) as an absolute path of ``REPO``, with no symlink or junction from ``REPO`` down to
    it; refused otherwise."""
    p = Path(p)
    a = Path(os.path.abspath(p if p.is_absolute() else REPO / p))
    root = os.path.normcase(str(REPO)).rstrip("\\/")
    here = os.path.normcase(str(a))
    if here != root and not here.startswith(root + os.sep):
        raise Refusal(OUTSIDE)
    cur = REPO
    for part in a.parts[len(REPO.parts):]:
        cur = cur / part
        if _link(cur):
            raise Refusal(LINK)
    return a


def _screened(name: str) -> bool:
    return Path(name).suffix.lower() in TEXT_SUFFIXES or name == SUMS_NAME


def run_folder_files(d: Path) -> list[Path]:
    """A run folder's three files (the module docstring); refused unless it is exactly that."""
    a = _inside(d)
    loops = REPO / "results" / "loops"
    if os.path.normcase(str(a.parent)) != os.path.normcase(str(loops)) or not b1c.SAFE_ID.match(a.name):
        raise Refusal(RUN_FOLDER)
    if not a.is_dir():
        raise Refusal(RUN_FOLDER)
    names = set()
    with os.scandir(a) as it:
        for e in it:
            if e.is_symlink() or e.is_junction() or not e.is_file(follow_symlinks=False):
                raise Refusal(RUN_FOLDER)
            names.add(e.name)
    if names != set(RUN_FILES):
        raise Refusal(RUN_FOLDER)
    return [a / n for n in RUN_FILES]


def file_path(f: Path) -> Path:
    """A ``--file``: an existing regular file of a screened type under ``REPO``, reached through no link."""
    a = _inside(f)
    if not a.is_file() or not _screened(a.name):
        raise Refusal(FILE_TYPE)
    return a


def tree_files(d: Path) -> list[Path]:
    """Every file under a ``--tree`` folder of ``REPO``, recursively, never following a link; refused on a link, a
    file of another type, anything that is neither a file nor a folder, or no file at all (an empty folder, or one
    holding only empty subfolders: nothing passes having read nothing)."""
    a = _inside(d)
    if not a.is_dir():
        raise Refusal(FILE_TYPE)
    out, todo = [], [a]
    while todo:
        folder = todo.pop()
        with os.scandir(folder) as it:
            for e in sorted(it, key=lambda x: x.name):
                if e.is_symlink() or e.is_junction():
                    raise Refusal(LINK)
                if e.is_dir(follow_symlinks=False):
                    todo.append(Path(e.path))
                elif e.is_file(follow_symlinks=False) and _screened(e.name):
                    out.append(Path(e.path))
                else:
                    raise Refusal(FILE_TYPE)
    if not out:
        raise Refusal(EMPTY_TREE)
    return sorted(out)


def terms_file(p: Path | None) -> Path | None:
    """The ``--terms-file``: an existing regular file that git ignores (``b1_check.ignored``)."""
    if p is None:
        return None
    p = Path(p)
    p = p if p.is_absolute() else REPO / p
    if not p.is_file() or _link(p) or not b1c.ignored(p, folder=False):
        raise Refusal(TERMS_FILE)
    return p


# the inputs: contents ----------------------------------------------------------------------------------------------
def read_text(p: Path) -> str:
    try:
        return Path(p).read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise Refusal(NOT_UTF8) from None


def json_docs(text: str, lines: bool) -> list:
    """The parsed documents of a ``.json`` file (one) or a ``.jsonl`` file (one per non-blank line), objects as lists
    of (key, value) pairs so that a repeated key keeps every value; refused if one does not parse."""
    body = text[1:] if text.startswith("\ufeff") else text
    try:
        if lines:
            return [json.loads(line, object_pairs_hook=list) for line in body.split("\n") if line.strip()]
        return [json.loads(body, object_pairs_hook=list)]
    except json.JSONDecodeError:
        raise Refusal(BAD_JSON) from None


def strings_of(docs: Iterable) -> list[str]:
    """Every key and string value in the parsed documents."""
    out, todo = [], list(docs)
    while todo:
        x = todo.pop()
        if isinstance(x, str):
            out.append(x)
        elif isinstance(x, (list, tuple)):
            todo.extend(x)
    return out


def file_pieces(p: Path) -> list[tuple[str, bool]]:
    """(text, whether the path rules apply) for one file: its raw text, and for ``.json``/``.jsonl`` its decoded
    strings, the path rules on those only."""
    text = read_text(p)
    suffix = Path(p).suffix.lower()
    if suffix in (".json", ".jsonl"):
        return [(text, False)] + [(s, True) for s in strings_of(json_docs(text, suffix == ".jsonl"))]
    return [(text, True)]


def held_pieces() -> list[tuple[str, bool]]:
    """The held cost rows (``g3_cost_check.held_part``): the appended text, and each of its csv fields."""
    _, appended = gcc.held_part(REPO)
    try:
        text = appended.decode("utf-8")
    except UnicodeDecodeError:
        raise Refusal(NOT_UTF8) from None
    fields = [f for row in csv.reader(io.StringIO(text, newline="")) for f in row]
    return [(text, True)] + [(f, True) for f in fields]


# the terms and key values ------------------------------------------------------------------------------------------
def _git_config(key: str) -> str | None:
    p = subprocess.run(["git", "-C", str(REPO), "config", "--get", key], capture_output=True, timeout=60)
    if p.returncode == 1:
        return None  # not set
    if p.returncode != 0:
        raise RuntimeError("git config failed")
    return p.stdout.decode("utf-8").strip() or None


def _git_origin() -> str | None:
    p = subprocess.run(["git", "-C", str(REPO), "remote", "get-url", "origin"], capture_output=True, timeout=60)
    return p.stdout.decode("utf-8").strip() if p.returncode == 0 else None


def github_owner(url: str | None) -> str | None:
    m = GITHUB_URL.match(url or "")
    return m.group(1) if m else None


def user_terms(tf: Path | None) -> list[str]:
    """The user-name terms (the module docstring); refused if one is shorter than 3 characters or there is none."""
    found: list[str] = []
    try:
        found.append(getpass.getuser())
    except Exception:  # noqa: BLE001 - no account name from it: that source is empty
        pass
    found += [os.environ.get(v) or "" for v in USER_VARS]
    try:
        found.append(Path.home().name)
    except Exception:  # noqa: BLE001 - no home folder: that source is empty
        pass
    name = _git_config("user.name")
    if name:
        found += [name, *(w for w in re.findall(r"[^\W_]+", name) if len(w) >= MIN_TERM)]
    email = _git_config("user.email")
    if email:
        found += [email, email.split("@", 1)[0]]
    owner = github_owner(_git_origin())
    if owner:
        found.append(owner)
    if tf is not None:
        text = read_text(tf)
        found += (text[1:] if text.startswith("\ufeff") else text).splitlines()
    terms = [t.strip() for t in found if t and t.strip()]
    if not terms or any(len(t) < MIN_TERM for t in terms):
        raise Refusal(TERMS)
    return sorted({t.casefold(): t for t in terms}.values(), key=lambda t: (-len(t), t))


def terms_pattern(terms: list[str]) -> re.Pattern:
    """Any term, case-insensitive, between non-alphanumeric boundaries (letters and digits in any script)."""
    return re.compile(r"(?<![^\W_])(?:" + "|".join(re.escape(t) for t in terms) + r")(?![^\W_])", re.IGNORECASE)


def key_values() -> tuple[str, ...]:
    """The values of every variable ``harness.runner.key_names()`` names, from the environment and from ``REPO``/.env
    (read as ``llm.api_key`` reads it: UTF-8 with or without a BOM, an optional ``export``, ``NAME=value``, the value
    through ``llm._env_value``; every assignment kept), each of at least 12 characters."""
    from harness import llm, runner

    names = set(runner.key_names())
    vals = [(os.environ.get(n) or "").strip() for n in names]
    env_file = REPO / ".env"  # runner.Roots.env_file when REPO is the library's REPO_ROOT (_own_code)
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("export "):
                line = line[len("export "):].lstrip()
            var, sep, value = line.partition("=")
            if sep and var.strip() in names:
                vals.append(llm._env_value(value))
    return tuple(sorted({v for v in vals if len(v) >= MIN_KEY}))


# the scan ---------------------------------------------------------------------------------------------------------
def _mixed(s: str) -> bool:
    return any(c.isupper() for c in s) and any(c.islower() for c in s) and any(c.isdigit() for c in s)


class Screen:
    """The four kinds (five lines) over pieces of text; holds the terms and key values, never prints them."""

    def __init__(self, terms: list[str], keys: tuple[str, ...]):
        self._terms = terms_pattern(terms)
        self._keys = keys

    def found(self, text: str, paths: bool) -> list[bool]:
        """For each line, whether ``text`` holds a match (the path rules only when ``paths``)."""
        return [paths and any(r.search(text) for r in PATH_RES),
                self._terms.search(text) is not None,
                EMAIL.search(text) is not None,
                any(r.search(text) for r in KEY_RES) or any(k in text for k in self._keys),
                any(_mixed(m.group(0)) for m in LONG_RUN.finditer(text))]

    def group(self, pieces: list[tuple[str, bool]]) -> list[bool]:
        out = [False] * len(KINDS)
        for text, paths in pieces:
            out = [a or b for a, b in zip(out, self.found(text, paths))]
        return out


def run(a, made: list[Path]) -> int:
    paths: dict[str, list[Path]] = {}
    if a.run_folder:
        paths["runs"] = [f for d in a.run_folder for f in run_folder_files(d)]
    if a.file or a.tree:
        paths["other"] = [*(file_path(f) for f in a.file or []), *(p for d in a.tree or [] for p in tree_files(d))]
    tf = terms_file(a.terms_file)
    inputs = [p for ps in paths.values() for p in ps] + ([REPO / gcc.COSTS] if a.held_costs else [])
    err, = b1c.private_files([(a.err, False)], inputs=inputs + ([tf] if tf else []), made=made)
    with gcc.stage(err, "the user-name terms"):
        terms = user_terms(tf)
    with gcc.stage(err, "the key values"):
        keys = key_values()
    pieces: dict[str, list[tuple[str, bool]]] = {}
    with gcc.stage(err, "reading the inputs"):
        if a.held_costs:
            pieces["held"] = held_pieces()
        for g, ps in paths.items():
            pieces[g] = [pc for p in ps for pc in file_pieces(p)]
    with gcc.stage(err, "the scan"):
        screen = Screen(terms, keys)
        found = {g: screen.group(pieces[g]) for g in GROUPS if g in pieces}
    lines = [f"{GROUPS[g]}: {kind}: {_tf(not hit)}" for g in found for kind, hit in zip(KINDS, found[g])]
    ok = not any(any(v) for v in found.values())
    b1c._drop_if_empty(err)
    b1c._say(lines + [f"screen: {_tf(ok)}"])
    return 0 if ok else 1


# the command line -------------------------------------------------------------------------------------------------
def parser() -> argparse.ArgumentParser:
    ap = b1c._Parser(prog="g3_screen.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("--held-costs", action="store_true", help="the rows results/costs.csv appends to HEAD's")
    ap.add_argument("--run-folder", action="append", type=Path, help="results/loops/<id> (repeatable)")
    ap.add_argument("--file", action="append", type=Path, help="a text file of this checkout (repeatable)")
    ap.add_argument("--tree", action="append", type=Path, help="every file under a folder, recursively (repeatable)")
    ap.add_argument("--terms-file", type=Path, default=None, help="extra user-name terms, one a line (gitignored)")
    ap.add_argument("--err", type=Path, required=True, help="a new file in a gitignored folder")
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = parser()
    a = ap.parse_args(argv)
    if not (a.held_costs or a.run_folder or a.file or a.tree):
        ap.error("no input")  # the fixed usage line, exit 2
    made: list[Path] = []
    try:
        _own_folder()
        _own_code()
        return run(a, made)
    except Refusal as e:
        reason = str(e)  # fixed text
    except BaseException:  # noqa: BLE001 - an unexpected error's text may hold what must not print
        reason = gcc.UNEXPECTED
    try:
        b1c._unmake(made)
    except BaseException:  # noqa: BLE001
        pass
    try:
        sys.stderr.write(f"refused: {reason}{LF}")
    except BaseException:  # noqa: BLE001
        pass
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
