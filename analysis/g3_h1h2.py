"""G3's H1/H2 module (the G3 runbook, section 1 item 2 and S7; ``docs/g3-interface.md`` sections 3.1, 4.1-4.4, 6, 9
and 12.1)::

    uv run python -m analysis.g3_h1h2 run --run-id <G3 run id> --prereg-version <64-hex> --commit <40-hex> \\
        --g2-dir <G2's held folder> --g2-h1h2-sha256 <64-hex> \\
        [--statement <committed file> --statement-sha256 <64-hex>] [--raw-root DIR] [--committed-root DIR]
    uv run python -m analysis.g3_h1h2 run --run-id dry-<id> --raw-root DIR [--committed-root DIR] \\
        [--g2-dir DIR --g2-h1h2-sha256 <64-hex>] [--bootstrap B]

**What it does** (interface 4.1). It recomputes H1's slope, H2's optimism share and luna against C3-TPE at B = 20,000
with G2's seed parts, and the three mixed fits, on G2's loops, through G2's own code: ``analysis.h1h2``'s ``design``,
``item_d``, ``check_structure``, ``select``, ``lines_of``, ``check_lines``, ``primary_rows``, ``six_calls``,
``boot_block``, ``mixed_block``, ``tests_block`` and ``replicate_hashes``, as they are, so the recomputation is G2's by
construction. It adds only: the version check, checks 2 and 3 against G2's held folder, the reading without truncated
loops, and its output file. It computes no statistic of its own: every estimate, interval, row and read is a frozen
function's. It never computes a p-value, a pass flag or a Holm level (the G3 runner does, from this module's file).
The G3 runner reads this module's output file and never imports this module (runbook S7).

**The version check** (interface 4.2). ``--prereg-version`` is the frozen PREREG's sha256 (``FROZEN_PREREG``), or the
amended one (``AMENDED_PREREG``) only with ``--statement`` and ``--statement-sha256``: the pre-run entry's statement
that no amendment after the freeze changes H1/H2's computation or inputs, committed as a file. The module checks that
file's sha256 and that it is committed unchanged at HEAD; it does not read its words. Any other version is refused, and
a statement given with the frozen version is refused too (Claude's choice: it has no meaning there). PREREG.md itself
must pass ``gates.prereg.require_frozen_prereg`` with its sha256 exactly the version given.

**Before any loop record is read**, each a refusal (exit 2, "refused: <code>", nothing computed): the command line
(``_check_arguments``); the output folder, made new right after it so that a later refusal's detail goes to its
``errors.txt``; then the version check, the clean checkout at ``--commit`` and the four frozen files (G2's
``check_tree`` and ``check_frozen_files``; none of these for a dry run); the designed loop sets (G2's ``design``); G2's
held folder (``check_g2_folder``: ``h1h2.json``'s sha256 equal to ``--g2-h1h2-sha256`` and to its ``meta.json``'s
``outputs_sha256["h1h2.json"]``); and no live ``run.lock`` (G2's ``check_locks``). Then G2's item D (its four lines and
the loop list's sha256, printed as G2 prints them) and item 3's stops (exit 3), as G2's run makes them.

**Checks 2 and 3** (interface 4.3), when ``--g2-dir`` is given (a real run must give it): check 2, the recomputed
replicate hashes (``h1h2.replicate_hashes``) equal G2's ``meta.json`` ``bootstrap.replicates_sha256.primary`` key by
key, exactly, over ``REPLICATE_KEYS``; check 3, the recomputed ``tests`` block (``h1h2.tests_block``, through G2's own
JSON writer) equals G2's held ``h1h2.json`` ``tests`` block as canonical JSON. Each prints a true-or-false line. A false
line still writes the output file (held, unread) and its ``meta.json``, prints the file's sha256, and ends in "stop and
ask: g2-mismatch" (exit 3). The G2 folder's two files are read once, before any loop record, and compared from those
bytes (Claude's choice: so the files hashed are the files compared).

**The reading without truncated loops** (interface 12.1): the same six calls, with every loop whose line has
``truncated`` true left out before ``inference.reads``, on both sides; a paired cell left without its partner drops out
(``inference.shared_cells``); a frozen function refusing its input there is ``{"computed": false, "refused": "<type>"}``
(G2's ``six_calls(guard=True)``), its text in ``errors.txt``, not a stop. The primary reading is "without approved
replacements" (interface 4.1: G2's selection, fixed by its configs).

**Outputs**, in ``results/raw/g3-h1h2/<run_id>/`` (gitignored), never overwritten: ``h1h2_g3.json`` (format
``bottomless-g3-h1h2-v1``, interface 4.4: every replicate array in full, NaN as ``null``, each with the sha256 of its
float64 little-endian C-order bytes), ``meta.json`` (G2's fields, with the version route, the statement's sha256, G2's
folder's sha256s and, for a dry run, the checks it skipped) and ``errors.txt``. The file's ``synthetic`` is true exactly
when the run id starts with "dry-" (interface 15.4 item 1), and its ``B``, each test's ``B`` and the length of each
replicate array are the run's B: 20,000 in a real run, the ``--bootstrap B`` a dry run is given (interface 15.4 item
2: A11 passes the module the same B as ``g3_synth`` and the runner, and the runner stops unless they are equal).
Before the file is written, every replicate array is rebuilt from the JSON text (``null`` as NaN) and must give its
recorded sha256, and every B and length must be the run's ("stop and ask: round-trip" otherwise; Claude's choice, so
the file's arrays always reproduce their hashes). JSON is written as G2 writes it (``h1h2._json_text``:
``loop_summary.committed``, indent 1, sorted keys, LF).

**The console** carries fixed lines only, in this order: item D's four lines and the loop list's sha256 (as G2 prints
them); ``g2 replicate hashes match: true|false`` and ``g2 points and mixed fits match: true|false`` (when ``--g2-dir``
is given); ``h1h2_g3.json sha256: <64-hex>``; then ``done``, ``refused: <code>`` or ``stop and ask: <code>``. Exit 0
done, 2 refused (before any loop record is read), 3 stop and ask (after). stderr stays empty: every exception, warning
and stray library text goes to ``errors.txt`` (run as ``python -m``, stdout and stderr are redirected before the
imports, as G2's runner does). One thread for the numeric libraries, set before numpy loads and by
``threadpool_limits``, recorded in ``meta.json``.

**The dry run** (a run id starting "dry-", interface 4.2): it takes ``--raw-root`` (required) and refuses
``--prereg-version``, ``--commit``, ``--statement`` and ``--statement-sha256`` when given at all, an empty value
included (G2's rule for ``--synthetic``). It skips the PREREG, statement, commit, tree and frozen-file checks, as G2's
``--synthetic`` does, keeps every other check, and records the skipped ones in ``meta.json``. Claude's choices: it
keeps G2's dry-run guard, so every loaded loop must be one of G2's generated loops (``h1h2.SYNTHETIC_FINGERPRINT``;
"stop and ask: synthetic-guard" otherwise); without ``--committed-root`` it reads the ``committed`` folder beside
``--raw-root`` (the layout ``h1h2.synthetic_runs`` and the fixture check's ``generate`` write), never the real
committed root; with ``--g2-dir`` the G2 folder must be a dry run's (its ``meta.json`` says synthetic), and in a real
run it must be G2's real run (``G2_RUN_ID``, not synthetic). A dry run takes ``--bootstrap B``, any B of at least 1
(20,000 when not given), and uses it for every bootstrap; a real run refuses any B but 20,000.

**Under the approved fallback** (runbook section 1 item 2: the fixture check printed false) the same ``run`` form runs
from a checkout of this module's branch head under ``ee37851``'s ``uv.lock``, with the frozen ``--prereg-version`` and
no statement; its file then has ``prereg_route`` "frozen" and that head as ``commit``.

**Authorship** (runbook section 3): written by a fresh session started from ``ee37851`` under the blind-authorship rule,
which read no gate value.
"""

from __future__ import annotations

import os
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")  # analysis.h1h2.THREAD_ENV (a test checks they agree)
# run as a script: one thread, set before numpy loads; stdout and stderr redirected before the imports, so any
# import-time text is captured (main() writes it to errors.txt) and only main()'s fixed lines reach the console
if __name__ == "__main__":
    import io as _io

    for _v in THREAD_ENV:
        os.environ[_v] = "1"
    _EARLY_CONSOLE = sys.stdout
    sys.stdout, sys.stderr = _EARLY_STDOUT, _EARLY_STDERR = _io.StringIO(), _io.StringIO()

    def _early_failure(*_exc):  # an import that fails before main(): a fixed line, no traceback, exit 2
        _EARLY_CONSOLE.write("refused: error\n")
        _EARLY_CONSOLE.flush()
        os._exit(2)

    sys.excepthook = _early_failure

import dataclasses  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from analysis import h1h2 as H  # noqa: E402
from analysis import inference as inf  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402

REPO = H.REPO
LF = "\n"
SCRIPT = "analysis/g3_h1h2.py"
EXPERIMENT = "g3-h1h2"
FORMAT = "bottomless-g3-h1h2-v1"

# the version check (interface 4.2) ------------------------------------------------------------------------------------
FROZEN_PREREG = pf.FROZEN_PREREG_SHA256  # e15508966955fb8e... (the freeze, decisions 2026-10-18)
AMENDED_PREREG = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
ROUTE_FROZEN, ROUTE_AMENDED = "frozen", "amended-with-statement"
PREREG_PATH = REPO / "PREREG.md"
PREREG_CHECK_GIT = True  # gates.prereg.require_frozen_prereg's git check on PREREG.md
CHECKOUT = REPO  # the checkout a statement file must be committed in (its relative path is taken from here)
STATEMENT_CHECK_GIT = True  # the statement file committed unchanged at HEAD

# the run --------------------------------------------------------------------------------------------------------------
PRIMARY_B = int(inf.PRIMARY_BOOTSTRAP)  # 20,000
DRY_PREFIX = H.DRY_PREFIX  # "dry-"
HEX64 = re.compile(r"[0-9a-f]{64}")  # fullmatch only (``$`` would let a trailing newline through)
HEX40 = re.compile(r"[0-9a-f]{40}")
G2_RUN_ID = "m2-h1h2-interim"  # analysis.h1h2_launch.INTERIM_RUN_ID (a test checks they agree)
OUT_ROOT = REPO / "results" / "raw" / "g3-h1h2"
RESULT_FILE, META_FILE, ERRORS_FILE = "h1h2_g3.json", "meta.json", "errors.txt"
UNIT = {"h1_slope": "cell", "h2_share": "loop", "tpe_contrast": "cell"}  # interface section 9
REPLICATE_KEYS = ("h1_slope.slope", "h2_share.contrast", "h2_share.ratio", "tpe_contrast.contrast",
                  "tpe_contrast._W")  # check 2's keys (interface 4.3), as h1h2.replicate_hashes names them
READINGS = ("primary", "without_truncated_loops")
DRY_SKIPPED = ("prereg", "statement", "commit", "tree", "frozen-files")  # recorded in a dry run's meta.json
CHECK_REPLICATES = "g2 replicate hashes match: {}"
CHECK_POINTS = "g2 points and mixed fits match: {}"
SHA_LINE = RESULT_FILE + " sha256: {}"

REFUSALS = {"arguments": "the command line does not parse, or an option is given an empty value",
            "run-id": "--run-id is not a run id (harness.runner.RUN_ID_RE, matched whole)",
            "dry-arguments": "a dry run takes --raw-root and no --prereg-version, --commit, --statement or "
                             "--statement-sha256, not even an empty one",
            "g2-arguments": "--g2-dir and --g2-h1h2-sha256 (64-hex) are not given together, or a real run lacks them",
            "bootstrap": "B is not 20,000 (a dry run: below 1)",
            "prereg": "--prereg-version is neither the frozen nor the amended PREREG's full sha256, or PREREG.md is "
                      "not that committed, unchanged, frozen file",
            "statement": "the amended version without --statement and --statement-sha256, a statement with the frozen "
                         "version, or a statement file that is not inside the checkout, of that sha256, committed "
                         "unchanged at HEAD",
            "commit": "--commit is not a 40-hex commit, or the checkout is not at it",
            "output-exists": "the output folder exists already",
            "output-folder": "the output folder could not be made",
            "dirty-tree": "the checkout has tracked edits (harness.gitstate)",
            "untracked-code": "the checkout has untracked code (harness.gitstate)",
            "git": "git could not report the checkout's state",
            "frozen-files": "the four frozen analysis files are not the freeze record's, or not PREREG.md's line 1155",
            "design": "the committed configs do not give 360 luna, 120 C3-TPE and 120 C2 loops",
            "g2-folder": "G2's held folder: h1h2.json's sha256 is not --g2-h1h2-sha256 or its meta.json's, a file is "
                         "missing or unreadable, or it is not the run this one compares with",
            "lock": "a run's run.lock has a live (or unreadable) holder",
            "error": "an error before any loop record was read (errors.txt)"}
STOPS = {**H.STOPS,
         "synthetic-guard": "the dry run loaded a loop that is not one of G2's generated loops",
         "round-trip": "a replicate array rebuilt from the file's JSON does not give its recorded sha256",
         "g2-mismatch": "check 2 or check 3 printed false (the output file is written, held unread)"}
ERRORS_NOT_WRITTEN = H.ERRORS_NOT_WRITTEN


# small helpers --------------------------------------------------------------------------------------------------------
def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _canonical(obj) -> str:
    """Canonical JSON for an exact comparison (interface 4.3)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _tf(v: bool) -> str:
    return "true" if v else "false"


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(CHECKOUT), *args], capture_output=True, timeout=60)


def replicates_array(values: Sequence) -> np.ndarray:
    """A replicate array rebuilt from its JSON list (interface section 1): ``null`` is NaN; float64."""
    return np.array([np.nan if v is None else float(v) for v in values], dtype="<f8")


def _diff_paths(a, b, path: str = "", out: list | None = None, limit: int = 50) -> list[str]:
    """The JSON paths where a and b differ (names only, never a value), for errors.txt."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}.{k} (on one side only)")
            else:
                _diff_paths(a[k], b[k], f"{path}.{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            _diff_paths(x, y, f"{path}[{i}]", out, limit)
    elif _canonical(a) != _canonical(b):
        out.append(path or "(top)")
    return out


# the version check (interface 4.2) ------------------------------------------------------------------------------------
def committed_unchanged(rel: str) -> bool:
    """A file of this checkout tracked by git and unchanged from HEAD (working tree and index), as
    ``gates.prereg.require_frozen_prereg`` checks PREREG.md."""
    try:
        tracked = _git("ls-files", "--error-unmatch", "--", rel)
        clean = _git("diff", "--quiet", "HEAD", "--", rel)
    except (OSError, subprocess.SubprocessError) as e:
        raise H.Refused("git", detail=f"{type(e).__name__}: {e}") from None
    return tracked.returncode == 0 and clean.returncode == 0


def check_statement(path_text: str, want_sha256: str) -> dict:
    """The pre-run entry's statement file: inside this checkout (a relative path is taken from the checkout's root),
    its sha256 ``want_sha256``, committed unchanged at HEAD. Its words are not read. Returns its path (relative to
    the checkout) and sha256."""
    p = Path(path_text)
    p = p if p.is_absolute() else Path(CHECKOUT) / p
    try:
        rp = p.resolve(strict=True)
        rel = rp.relative_to(Path(CHECKOUT).resolve()).as_posix()
    except (OSError, ValueError):
        raise H.Refused("statement", detail="the statement is not a file inside this checkout") from None
    if not rp.is_file():
        raise H.Refused("statement", detail="the statement is not a file")
    got = pf._sha_file(rp)
    if got != want_sha256:
        raise H.Refused("statement", detail="the statement file's sha256 is not --statement-sha256")
    if STATEMENT_CHECK_GIT and not committed_unchanged(rel):
        raise H.Refused("statement", detail="the statement file is not committed unchanged at HEAD")
    return {"path": rel, "sha256": got}


def check_version(version: str, statement: str | None, statement_sha256: str | None) -> dict:
    """Interface 4.2: the frozen PREREG, or the amended one only with the statement; PREREG.md passes
    ``require_frozen_prereg`` with its sha256 exactly ``version``. Refused otherwise."""
    from gates.prereg import PreregRefused, require_frozen_prereg

    if version == FROZEN_PREREG:
        route = ROUTE_FROZEN
        if statement is not None or statement_sha256 is not None:
            raise H.Refused("statement", detail="a statement is given with the frozen version")
    elif version == AMENDED_PREREG:
        route = ROUTE_AMENDED
        if statement is None or statement_sha256 is None:
            raise H.Refused("statement", detail="the amended version needs --statement and --statement-sha256")
    else:
        raise H.Refused("prereg", detail="--prereg-version is neither the frozen nor the amended PREREG's sha256")
    try:
        got = require_frozen_prereg(version, PREREG_PATH, check_git=PREREG_CHECK_GIT)
    except PreregRefused as e:
        raise H.Refused("prereg", detail=str(e)) from None
    if got["prereg_sha256"] != version:
        raise H.Refused("prereg", detail="PREREG.md's sha256 is not --prereg-version")
    st = check_statement(statement, statement_sha256) if route == ROUTE_AMENDED else None
    return {"prereg_version": version, "prereg_sha256": got["prereg_sha256"], "route": route, "statement": st}


# G2's held folder (interface 4.3) -------------------------------------------------------------------------------------
@dataclasses.dataclass
class G2Folder:
    """G2's held folder, read once before any loop record: its two files' bytes and sha256s, and its run id."""
    path: Path
    run_id: str
    h1h2_bytes: bytes
    meta_bytes: bytes
    h1h2_sha256: str
    meta_sha256: str


def check_g2_folder(g2_dir: Path, want_sha256: str, dry: bool) -> G2Folder:
    """Before G2's folder is read: ``h1h2.json``'s sha256 is ``want_sha256`` and its ``meta.json``'s
    ``outputs_sha256["h1h2.json"]``; and (Claude's choice) the folder is the run this one compares with: a real run's
    is G2's real run (``G2_RUN_ID``, not synthetic), a dry run's is a dry run's (synthetic). Refused otherwise."""
    d = Path(g2_dir)
    try:
        hb, mb = (d / H.PRIMARY_FILE).read_bytes(), (d / H.META_FILE).read_bytes()
        meta = json.loads(mb.decode("utf-8"))
    except (OSError, ValueError) as e:
        raise H.Refused("g2-folder", detail=f"G2's folder could not be read: {type(e).__name__}") from None
    meta = meta if isinstance(meta, dict) else {}
    outs = meta.get("outputs_sha256")
    bad = []
    if _sha_bytes(hb) != want_sha256:
        bad.append("h1h2.json's sha256 is not --g2-h1h2-sha256")
    if not isinstance(outs, dict) or outs.get(H.PRIMARY_FILE) != want_sha256:
        bad.append("meta.json's outputs_sha256 does not give h1h2.json that sha256")
    if meta.get("synthetic") is not dry:
        bad.append(f"G2's folder is {'not ' if dry else ''}a dry run's, and this run is {'' if dry else 'not '}one")
    if not dry and meta.get("run_id") != G2_RUN_ID:
        bad.append("G2's folder is not G2's real run")
    if bad:
        raise H.Refused("g2-folder", detail="; ".join(bad))
    return G2Folder(d, str(meta.get("run_id")), hb, mb, _sha_bytes(hb), _sha_bytes(mb))


def compare_g2(g2: G2Folder, results: Mapping, errors: list) -> dict:
    """Checks 2 and 3 (interface 4.3) on the primary reading's six results: each true or false; a failure to read a
    field is false, its text in ``errors``. The paths that differ (never a value) go to ``errors``."""
    checks = {"replicates_match_g2": False, "points_match_g2": False}
    try:
        theirs = json.loads(g2.meta_bytes.decode("utf-8"))["bootstrap"]["replicates_sha256"]["primary"]
        mine = json.loads(H._json_text(H.replicate_hashes(results)))
        keys = set(REPLICATE_KEYS)
        ok = isinstance(theirs, dict) and set(theirs) == keys and set(mine) == keys and \
            all(_canonical(theirs[k]) == _canonical(mine[k]) for k in REPLICATE_KEYS)
        checks["replicates_match_g2"] = bool(ok)
        if not ok:
            errors.append(f"check 2 false: keys differing {_diff_paths(theirs, mine)}")
    except Exception as e:  # noqa: BLE001 - a field that cannot be read makes the check false
        errors.append(f"check 2 could not be made (false):{LF}{''.join(traceback.format_exception(e))}")
    try:
        held = json.loads(g2.h1h2_bytes.decode("utf-8"))["tests"]
        mine = json.loads(H._json_text(H.tests_block(results)))
        ok = _canonical(held) == _canonical(mine)
        checks["points_match_g2"] = bool(ok)
        if not ok:
            errors.append(f"check 3 false: paths differing {_diff_paths(held, mine)}")
    except Exception as e:  # noqa: BLE001
        errors.append(f"check 3 could not be made (false):{LF}{''.join(traceback.format_exception(e))}")
    return checks


# the file's test blocks (interface 4.4) -------------------------------------------------------------------------------
def boot_out(test: str, res: Mapping) -> dict:
    """A bootstrap result in the file's form: the evidence's point, B, rule, unit and seed parts, its replicate array
    in full (NaN as None) with its sha256, its summary without a claim, and G2's ``boot_block`` fields."""
    if "refused" in res:
        return {"computed": False, "refused": res["refused"]}
    blk = H.boot_block(test, res)  # G2's block: the keys checked, the fields built
    ev = res[H.BOOT_FIELDS[test][0]]
    reps = np.asarray(ev.reps, dtype="<f8")
    return {"computed": True, "point": ev.point, "B": int(ev.B), "undefined_rule": ev.undefined,
            "unit": UNIT[test], "seed_parts": list(H.BOOT[test]["seed_parts"]),
            "replicates": [None if v != v else float(v) for v in reps.tolist()],
            "replicates_sha256": H._array_sha(reps)["sha256"],
            "summary": ev.summary(), "fields": blk["fields"]}


def mixed_out(test: str, res: Mapping) -> dict:
    """A mixed-model result in the file's form, from G2's ``mixed_block``: status, the Wald point, se and df (None
    when the fit failed; Claude's choice for df, which ``fields`` holds anyway), why it failed, G2's fields and the
    fit's diagnostics (None when it failed)."""
    if "refused" in res:
        return {"computed": False, "refused": res["refused"]}
    blk = H.mixed_block(test, res)
    failed = blk["status"] == H.MIXED_STATUS[1]
    ev = None if failed else res[H.MIXED_FIELDS[test][0]]
    return {"computed": True, "status": blk["status"],
            "point": None if failed else ev.point, "se": None if failed else ev.se, "df": None if failed else ev.df,
            "why": blk["why"] if failed else None, "fields": blk["fields"],
            "diagnostics": None if failed else blk["diagnostics"]}


def tests_out(results: Mapping) -> dict:
    return {t: {"bootstrap": boot_out(t, results[t]["bootstrap"]), "mixed": mixed_out(t, results[t]["mixed"])}
            for t in H.TESTS}


def check_round_trip(text: str, readings: Mapping[str, Mapping], B: int) -> None:
    """Every replicate array rebuilt from the file's text (``null`` as NaN) gives its recorded sha256, which is the
    evidence's own array's (G2's ``_array_sha``); the file's ``B``, each test's ``B`` and each array's length are the
    run's B (interface 15.4 item 2: the runner stops otherwise); "stop and ask: round-trip" otherwise."""
    back = json.loads(text)
    bad = [] if back.get("B") == B else ["B"]
    for name, results in readings.items():
        for t in H.TESTS:
            blk = back["readings"][name]["tests"][t]["bootstrap"]
            if not blk.get("computed"):
                continue
            ev = results[t]["bootstrap"][H.BOOT_FIELDS[t][0]]
            arr = replicates_array(blk["replicates"])
            if not (H._array_sha(arr) == H._array_sha(ev.reps) and blk["replicates_sha256"] ==
                    H._array_sha(ev.reps)["sha256"] and blk["B"] == B and arr.shape == (B,)):
                bad.append(f"{name}.{t}")
    if bad:
        raise H.StopAndAsk("round-trip", detail=f"{bad}")


# the reading without truncated loops (interface 12.1) -----------------------------------------------------------------
def without_truncated_loops(lines: Mapping[str, Sequence[dict]], B: int, errors: list) -> tuple[dict, dict, dict, dict]:
    """The same six calls with every loop whose line has ``truncated`` true left out before ``inference.reads``, on
    both sides; (the results, the loops left out per side, the n = 200 cells left unpaired, the rows). A frozen
    function refusing its input gives ``{"refused": <type>}`` there (G2's ``six_calls(guard=True)``). Every kept loop
    gave a row in the primary reading, so a loop ``reads`` skips here is a stop and ask ("no-row")."""
    kept = {s: [ln for ln in lines[s] if not ln.get("truncated")] for s in H.COMPUTED}
    left = {s: sorted(({"run_id": ln.get("run_id"), "loop_id": ln.get("loop_id")}
                       for ln in lines[s] if ln.get("truncated")), key=lambda x: (str(x["run_id"]), str(x["loop_id"])))
            for s in H.COMPUTED}
    rows = {}
    for s in H.COMPUTED:
        rows[s], skipped = H.rows_of(kept[s])
        if skipped:
            raise H.StopAndAsk("no-row", detail=f"without truncated loops, {s}: skipped {skipped}")
    results = H.six_calls(rows["luna"], rows["tpe"], B, guard=True, errors=errors)
    _, _, only_luna, only_tpe = inf.shared_cells([r for r in rows["luna"] if r["n_val"] == H.N200], rows["tpe"])
    return results, left, {"luna_only": int(only_luna), "tpe_only": int(only_tpe)}, rows


# the command line -----------------------------------------------------------------------------------------------------
def _parser() -> H._Parser:
    ap = H._Parser(prog="analysis.g3_h1h2", allow_abbrev=False, add_help=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=H._Parser)
    r = sub.add_parser("run", allow_abbrev=False, add_help=False)
    r.add_argument("--run-id", required=True)  # the output folder's name under results/raw/g3-h1h2/
    r.add_argument("--prereg-version", default=None)
    r.add_argument("--commit", default=None)
    r.add_argument("--statement", default=None)
    r.add_argument("--statement-sha256", default=None)
    r.add_argument("--g2-dir", default=None)
    r.add_argument("--g2-h1h2-sha256", default=None)
    r.add_argument("--raw-root", default=None)
    r.add_argument("--committed-root", default=None)
    r.add_argument("--bootstrap", type=int, default=None)
    return ap


@dataclasses.dataclass
class Args:
    """The command line, checked (``_check_arguments``)."""
    run_id: str
    dry: bool
    B: int
    out: Path
    raw_root: Path
    committed_root: Path
    prereg_version: str | None
    commit: str | None
    statement: str | None
    statement_sha256: str | None
    g2_dir: Path | None
    g2_sha256: str | None


def _check_arguments(a) -> Args:
    """The checks on the command line alone, before any folder is made or anything is read (exit 2)."""
    if not H.RUN_ID_RE.fullmatch(a.run_id or ""):  # fullmatch: a trailing newline is refused too
        raise H.Refused("run-id", detail=f"{a.run_id!r}")
    dry = a.run_id.startswith(DRY_PREFIX)
    if dry:  # presence, not truthiness: an empty value is given too
        given = [n for n, v in (("--prereg-version", a.prereg_version), ("--commit", a.commit),
                                ("--statement", a.statement), ("--statement-sha256", a.statement_sha256))
                 if v is not None]
        if given or a.raw_root is None:
            raise H.Refused("dry-arguments", detail=f"given {given}; --raw-root missing: {a.raw_root is None}")
    empty = [n for n, v in (("--prereg-version", a.prereg_version), ("--commit", a.commit),
                            ("--statement", a.statement), ("--statement-sha256", a.statement_sha256),
                            ("--g2-dir", a.g2_dir), ("--g2-h1h2-sha256", a.g2_h1h2_sha256),
                            ("--raw-root", a.raw_root), ("--committed-root", a.committed_root)) if v == ""]
    if empty:
        raise H.Refused("arguments", detail=f"empty values: {empty}")
    if (a.g2_dir is None) != (a.g2_h1h2_sha256 is None) or (not dry and a.g2_dir is None) or \
            (a.g2_h1h2_sha256 is not None and not HEX64.fullmatch(a.g2_h1h2_sha256)):
        raise H.Refused("g2-arguments", detail="--g2-dir and --g2-h1h2-sha256 (64-hex) go together; a real run "
                                               "needs them")
    B = PRIMARY_B if a.bootstrap is None else int(a.bootstrap)
    if (dry and B < 1) or (not dry and B != PRIMARY_B):
        raise H.Refused("bootstrap", detail=f"B = {B}")
    if not dry:
        if not (isinstance(a.prereg_version, str) and HEX64.fullmatch(a.prereg_version)
                and a.prereg_version in (FROZEN_PREREG, AMENDED_PREREG)):
            raise H.Refused("prereg", detail="--prereg-version is neither the frozen nor the amended PREREG's sha256")
        if not (isinstance(a.commit, str) and HEX40.fullmatch(a.commit)):
            raise H.Refused("commit", detail="--commit is not a 40-hex commit")
        if a.prereg_version == AMENDED_PREREG and not (a.statement is not None and a.statement_sha256 is not None
                                                       and HEX64.fullmatch(a.statement_sha256)):
            raise H.Refused("statement", detail="the amended version needs --statement and --statement-sha256 (64-hex)")
        if a.prereg_version == FROZEN_PREREG and (a.statement is not None or a.statement_sha256 is not None):
            raise H.Refused("statement", detail="a statement is given with the frozen version")
    out = Path(OUT_ROOT) / a.run_id
    if out.exists():
        raise H.Refused("output-exists", detail=str(out))
    if dry:
        raw = Path(a.raw_root)
        com = Path(a.committed_root) if a.committed_root is not None else raw.parent / "committed"
    else:
        raw = Path(a.raw_root) if a.raw_root is not None else ls.RAW_ROOT
        com = Path(a.committed_root) if a.committed_root is not None else ls.COMMITTED_ROOT
    return Args(a.run_id, dry, B, out, raw, com, a.prereg_version, a.commit, a.statement, a.statement_sha256,
                None if a.g2_dir is None else Path(a.g2_dir), a.g2_h1h2_sha256)


@dataclasses.dataclass
class Checked:
    """What the checks before any loop record is read give (``before_records``)."""
    args: Args
    version: dict | None
    tree: dict | None
    frozen: dict
    dz: H.Design
    g2: G2Folder | None
    locks: dict


def before_records(a, run: H._Run) -> Checked:
    """Every check made before a loop record is read, in order, each a refusal (exit 2): the command line; the new
    output folder (made right after it, so that a later refusal's detail goes to its errors.txt); then the version
    check, a clean tree at ``--commit`` and the frozen files (none of these three for a dry run); the designed loop
    sets; G2's held folder; and no live run.lock holder."""
    args = _check_arguments(a)
    try:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.mkdir(exist_ok=False)
    except OSError as e:
        raise H.Refused("output-folder", detail=f"{type(e).__name__}") from None
    run.out_dir, run.phase = args.out, "checks"
    if args.dry:
        version, tree, frozen = None, None, {"files": H.frozen_files(), "freeze_record": None}
    else:
        version = check_version(args.prereg_version, args.statement, args.statement_sha256)
        tree = H.check_tree(args.commit)
        frozen = H.check_frozen_files()
    dz = H.design()
    g2 = None if args.g2_dir is None else check_g2_folder(args.g2_dir, args.g2_sha256, args.dry)
    locks = H.check_locks(args.raw_root)
    return Checked(args, version, tree, frozen, dz, g2, locks)


def run_g3(a, argv: Sequence[str], run: H._Run) -> int:
    """The run (module docstring), printing through ``run.say``; returns the exit code or raises Refused or
    StopAndAsk."""
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    command = "uv run python -m analysis.g3_h1h2 " + " ".join(argv)

    # checks before any loop record is read, then G2's item D (its four lines and the loop list's sha256)
    c = before_records(a, run)
    args, dz = c.args, c.dz
    states, list_sha = H.item_d(args.raw_root, dz, run)

    # G2's item 3 and item 2's chain, in memory
    H.check_structure(args.raw_root, dz)
    runs = [ls.load_run(r, args.raw_root, args.committed_root) for r in H.INPUT_RUNS]
    if args.dry:
        alien = [f"{lg.run_id}/{lg.loop_id}" for r in runs for lg in r.loops
                 if lg.spec.get("key_fingerprint") != H.SYNTHETIC_FINGERPRINT]
        if alien:
            raise H.StopAndAsk("synthetic-guard", detail=f"{alien}")
    kept, sel_runs = H.select(runs, dz)
    ls.check_pooling(sel_runs, exploratory=False)
    lines = H.lines_of(kept)
    models = H.check_lines(lines, states)
    rows = H.primary_rows(lines)

    # the six calls (G2's), then the reading without truncated loops
    try:
        results = H.six_calls(rows["luna"], rows["tpe"], args.B)
    except ValueError as e:
        raise H.StopAndAsk("frozen-refused", detail=f"{type(e).__name__}") from e
    wt_results, left, unpaired, wt_rows = without_truncated_loops(lines, args.B, run.errors)

    # checks 2 and 3
    checks = {"replicates_match_g2": None, "points_match_g2": None}
    if c.g2 is not None:
        checks = compare_g2(c.g2, results, run.errors)

    # the output file, its round trip, and meta.json
    try:
        git = c.tree if c.tree is not None else H._git_state()
    except Exception as e:  # noqa: BLE001 - the dry run only records the state
        git = {"error": f"{type(e).__name__}"}
    ver = c.version
    body = {"format": FORMAT, "run_id": args.out.name, "synthetic": args.dry,
            "prereg_sha256": None if ver is None else ver["prereg_sha256"],
            "prereg_route": None if ver is None else ver["route"],
            "statement": None if ver is None else ver["statement"],
            "commit": args.commit if not args.dry else git.get("git_commit"),
            "input_runs": list(H.INPUT_RUNS), "read_K": H.READ_K, "B": args.B,
            "loop_list_sha256": list_sha,
            "g2": None if c.g2 is None else {"run_id": c.g2.run_id, "h1h2_sha256": c.g2.h1h2_sha256,
                                              "meta_sha256": c.g2.meta_sha256},
            "checks": checks,
            "readings": {"primary": {"tests": tests_out(results)},
                         "without_truncated_loops": {"tests": tests_out(wt_results), "left_out": left,
                                                     "unpaired_cells_n200": unpaired}}}
    text = H._json_text(body)
    check_round_trip(text, {"primary": results, "without_truncated_loops": wt_results}, args.B)
    out = args.out
    (out / RESULT_FILE).write_text(text, encoding="utf-8", newline=LF)
    sha = pf._sha_file(out / RESULT_FILE)
    mismatch = c.g2 is not None and not all(checks.values())

    used = {s: sorted(r["loop_id"] for r in rows[s]) for s in H.COMPUTED}
    sel_lgs = [lg for r in sel_runs for lg in r.loops]
    specs = [lg.spec for lg in sel_lgs]
    meta = {"experiment": EXPERIMENT, "format": FORMAT, "run_id": out.name, "script": SCRIPT, "command": command,
            "script_sha256": pf._sha_file(REPO / SCRIPT), "g2_script": H.SCRIPT,
            "g2_script_sha256": pf._sha_file(REPO / H.SCRIPT), "synthetic": args.dry,
            "prereg_version": None if ver is None else ver["prereg_version"],
            "prereg_sha256": None if ver is None else ver["prereg_sha256"],
            "prereg_route": None if ver is None else ver["route"],
            "statement": None if ver is None else ver["statement"],
            "checks_skipped": list(DRY_SKIPPED) if args.dry else [],
            "commit": args.commit, "git_commit": git.get("git_commit"), "git_dirty": git.get("git_dirty_tracked"),
            "git_untracked_code": git.get("git_untracked_code"), "git_checked": not args.dry,
            "frozen_files_sha256": c.frozen["files"], "freeze_record": c.frozen["freeze_record"],
            "configs": dz.configs, "input_runs": list(H.INPUT_RUNS), "raw_root": H._rel(args.raw_root),
            "committed_root": H._rel(args.committed_root),
            "raw_logs": [H._rel(Path(args.raw_root) / r) for r in H.INPUT_RUNS],
            "locks": c.locks, "loop_list_sha256": list_sha,
            "design": {s: len(dz.loops[s]) for s in H.SIDES},
            "sides": {s: {"run_id": H.SIDE_RUN[s], "designed": len(dz.loops[s]), "used_primary": len(used[s]),
                          "used_without_truncated_loops": len(wt_rows[s]), "loops_used": used[s],
                          "left_out": {"primary": [], "without_truncated_loops": left[s]}} for s in H.COMPUTED},
            "c2": {"run_id": H.CONTROLS_RUN, "designed": len(dz.loops["c2"]),
                   "done": sum(st["done"] for st in states if st["side"] == "c2"),
                   "use": "item D's done flags only; no value computed"},
            "not_selected": H.NOT_SELECTED,
            "instances": {i: sorted({str(sp.get("card_hash")) for sp in specs if sp.get("instance_id") == i})
                          for i in sorted({sp.get("instance_id") for sp in specs})},
            "n_val": sorted({int(sp["n_val"]) for sp in specs}), "draws": sorted({int(sp["draw"]) for sp in specs}),
            "arms": {s: sorted({inf.arm_of(r) for r in rows[s]}) for s in H.COMPUTED},
            "models_requested": {s: sorted({(lg.spec.get("proposer") or {}).get("model") for lg, _ in kept[s]},
                                           key=str) for s in H.COMPUTED},
            "models_returned": models,
            "reasoning_effort": {s: sorted({(lg.spec.get("proposer") or {}).get("reasoning_effort")
                                            for lg, _ in kept[s]}, key=str) for s in H.COMPUTED},
            "image_ids": sorted({str(sp.get("image_id")) for sp in specs}),
            "K": sorted({int(sp["K"]) for sp in specs}), "read_K": H.READ_K,
            "truncated_K_rule": sorted({str(sp.get("truncated_K_rule")) for sp in specs}),
            "history_window": sorted({json.dumps(sp.get("history_window"), sort_keys=True) for sp in specs}),
            "accept_precision": sorted({str(sp.get("accept_precision")) for sp in specs}),
            "flags": {"science_hashes": ls.joint_hash_flags(sel_runs), "headroom_mix": ls.headroom_mix(sel_lgs),
                      "machine_mix": ls.machine_mix(sel_lgs)},
            "bootstrap": {"B": args.B, "seed": inf.SEED,
                          "scheme": "two-stage cluster: instances, then units within each drawn instance "
                                    "(loop_summary.cluster_indices)",
                          "tests": {t: {"unit": UNIT[t], "seed_parts": list(H.BOOT[t]["seed_parts"])} for t in H.TESTS},
                          "row_order": f"rows sorted by {H.ROW_ORDER} before the frozen functions see them",
                          "replicates_sha256": {"primary": H.replicate_hashes(results),
                                                "without_truncated_loops": H.replicate_hashes(wt_results)}},
            "mixed": "mixed_model.h1_mixed (log-link, residual in SU), h2_share and tpe_contrast (linear, intercept "
                     "only), each under the failure rule with a t reference on instances - 1 df, no refit",
            "without_truncated_loops": "the same six calls with every loop whose line has truncated true left out "
                                       "before inference.reads, on both sides (interface 12.1)",
            "g2": None if c.g2 is None else {"dir": H._rel(c.g2.path), "run_id": c.g2.run_id,
                                              "h1h2_sha256": c.g2.h1h2_sha256, "meta_sha256": c.g2.meta_sha256},
            "checks": checks,
            "threads": H._threads(), "packages": H._packages(),
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "exit_reason": "stop and ask: g2-mismatch" if mismatch else "done",
            "cpu_seconds": time.process_time() - cpu0, "tokens": 0, "cost_usd": 0.0, "paid_calls": 0,
            "containers": 0, "outputs_sha256": {RESULT_FILE: sha}}
    H._write_json(out / META_FILE, meta)

    if c.g2 is not None:
        run.say(CHECK_REPLICATES.format(_tf(checks["replicates_match_g2"])))
        run.say(CHECK_POINTS.format(_tf(checks["points_match_g2"])))
    run.say(SHA_LINE.format(sha))
    if mismatch:
        raise H.StopAndAsk("g2-mismatch", detail=f"checks {checks}")
    run.say("done")
    return 0


def dispatch(argv: Sequence[str], run: H._Run) -> int:
    a = _parser().parse_args(list(argv))
    return run_g3(a, argv, run)


# main: G2's console discipline (analysis/h1h2.py main) ----------------------------------------------------------------
def _format(e: BaseException) -> str:
    return "".join(traceback.format_exception(e))


def _flush_errors(run: H._Run) -> bool:
    """Append the collected errors and warnings to errors.txt in the output folder, and forget them once written;
    False if that failed (or there is no folder while something is collected)."""
    if not run.errors:
        return True
    if run.out_dir is None:
        return False
    try:
        with open(Path(run.out_dir) / ERRORS_FILE, "a", encoding="utf-8", newline=LF) as f:
            f.write((LF + "-" * 80 + LF).join(run.errors) + LF)
        run.errors.clear()
        return True
    except BaseException:  # noqa: BLE001 - a failed write prints a fixed line only
        return False


def _collect_text(run: H._Run, buffers: Sequence[tuple[str, io.StringIO | None]]) -> None:
    for what, buf in buffers:
        text = buf.getvalue() if buf is not None else ""
        if text:
            run.errors.append(f"text written to {what}:{LF}{text}")
            buf.seek(0)
            buf.truncate()


def _cleanup_failed(run: H._Run, e: BaseException, say, buffers, prev: tuple) -> int:
    """An exception or interruption in main's own clean-up: the console restored, the text to errors.txt, one fixed
    line and its exit code, no traceback."""
    interrupted = isinstance(e, KeyboardInterrupt)
    code = 3 if interrupted or run.phase == "reading" else 2
    written = False
    try:
        sys.stdout, sys.stderr = prev
        run.errors.append(f"{'interrupted' if interrupted else 'error'} in main's clean-up: {_format(e)}")
        _collect_text(run, buffers)
    except BaseException:  # noqa: BLE001 - the fixed line below still prints
        pass
    try:
        written = _flush_errors(run)
    except BaseException:  # noqa: BLE001
        pass
    try:
        say("stop and ask: interrupted" if interrupted else "stop and ask: error" if code == 3 else "refused: error")
        if not written and run.out_dir is not None:
            say(ERRORS_NOT_WRITTEN)
    except BaseException:  # noqa: BLE001 - nothing more reaches the console
        pass
    return code


def main(argv: Sequence[str] | None = None) -> int:
    """The command (module docstring). Prints fixed lines only; exit 0 done, 2 refused, 3 stop and ask."""
    from threadpoolctl import threadpool_limits

    argv = list(sys.argv[1:] if argv is None else argv)
    console = globals().get("_EARLY_CONSOLE") or sys.stdout  # run as a script, sys.stdout is already redirected
    prev = (sys.stdout, sys.stderr)
    cap_out, cap_err = io.StringIO(), io.StringIO()
    buffers = (("stdout during the run", cap_out), ("stderr during the run", cap_err),
               ("stdout before main", globals().get("_EARLY_STDOUT")),
               ("stderr before main", globals().get("_EARLY_STDERR")))

    def say(line: str) -> None:
        console.write(line + LF)
        console.flush()

    run = H._Run(say=say)
    code = 3
    try:
        try:
            sys.stdout, sys.stderr = cap_out, cap_err
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    with threadpool_limits(limits=1):
                        code = dispatch(argv, run)
                except H.Refused as e:
                    code = 2
                    run.errors.append(f"refused: {_format(e)}")
                    for c in e.codes:
                        say(f"refused: {c}")
                except H.StopAndAsk as e:
                    code = 3
                    run.errors.append(f"stop and ask: {_format(e)}")
                    for c in e.codes:
                        say(f"stop and ask: {c}")
                except KeyboardInterrupt as e:
                    code = 3
                    run.errors.append(f"interrupted: {_format(e)}")
                    say("stop and ask: interrupted")
                except BaseException as e:  # noqa: BLE001 - every exception goes to errors.txt
                    run.errors.append(f"error in phase {run.phase}: {_format(e)}")
                    if run.phase == "reading":
                        code = 3
                        say("stop and ask: error")
                    else:
                        code = 2
                        say("refused: error")
                for w in caught:
                    run.errors.append(
                        f"warning: {warnings.formatwarning(w.message, w.category, w.filename, w.lineno)}")
        finally:
            sys.stdout, sys.stderr = prev
        _collect_text(run, buffers)
        if not _flush_errors(run) and run.out_dir is not None:
            say(ERRORS_NOT_WRITTEN)
    except BaseException as e:  # noqa: BLE001 - main's own clean-up failed: a fixed line and code
        code = _cleanup_failed(run, e, say, buffers, prev)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
