"""The fixture check: check 1 of the G3 runbook (section 1 item 2; A2, A11; ``docs/g3-interface.md`` section 4.5)::

    uv run python -m analysis.g3_fixture_check generate --out DIR --err FILE
    uv run python -m analysis.g3_fixture_check rows --raw-root DIR --committed-root DIR --out FILE --err FILE
    uv run python -m analysis.g3_fixture_check compare --checkout-a DIR --checkout-b DIR --synthetic DIR --err FILE

It shows, before the go, whether the H1/H2 module's loop rows and a bootstrap on them come out the same from G2's commit
``ee37851`` and from the G3 commit, each under its own ``uv.lock``: entry 34's harness changes, or a package change,
would show up here as a false line.

- ``generate``, run once, in the ``ee37851`` side's checkout (this module's branch head under ``ee37851``'s
  ``uv.lock``): G2's committed synthetic loops (``analysis.h1h2.synthetic_runs``, deterministic, from the checkout's
  committed run configs) into the new folder DIR (its ``raw/`` and ``committed/``), and ``DIR/SHA256SUMS``: the sha256
  of every file under ``raw/`` and ``committed/`` with its path relative to DIR (``/``-separated), one line
  ``<sha256>  <path>`` per file, sorted by path, LF endings.
- ``rows``: from that folder, the loop rows built by G2's chain in the checkout it runs in (``h1h2.design``,
  ``loop_states`` for item D's done flags, ``loop_summary.load_run``, ``select``, ``lines_of``, ``check_lines``,
  ``primary_rows``), written to FILE (new) with the sha256 of their canonical JSON (sorted keys, no spaces); then the
  three bootstrap calls on those rows at B = 20,000 (``inference.h1_slope``, ``h2_share`` and ``tpe_contrast``, as G2's
  ``six_calls`` makes them) and their replicate hashes (``h1h2.replicate_hashes``' five keys); and the path of the
  ``analysis`` package it imported. It reads the folder and writes FILE only.
- ``compare``: first checks the folder against ``DIR/SHA256SUMS`` (a changed, missing or extra file, under ``raw/`` and
  ``committed/`` or beside them, makes both lines false); then runs ``rows`` on that same folder in each checkout under
  the checkout's own environment (``uv run --directory <checkout> --locked ...``, so each uses its own ``uv.lock``
  unchanged), by subprocess, never by importing code from a path; checks the folder again (Claude's choice: so a
  ``rows`` run that wrote into it is seen); checks that each FILE names its own checkout's ``analysis`` package; and
  prints exactly ``loop rows equal under both checkouts: true|false`` and
  ``synthetic bootstrap replicate hashes equal under both locks: true|false``, nothing else. Exit 0 when both lines
  are true, 3 otherwise.

Both checkouts read the same generated records, so the check compares two readers of G2-format records, not two
generators. The two runs are made on one machine, so the check does not compare machines.

**Console** (Claude's choice for ``generate`` and ``rows``): ``generate`` and ``rows`` print ``done`` (exit 0) or
``error`` (exit 3); ``compare`` prints its two lines only, both false on any error (exit 3). Exception text, warnings,
stray library output and each ``rows`` run's own error text and stderr go to ``--err`` (appended); stderr stays empty.
Each FILE that ``compare`` makes lives in a temporary folder removed after the check (Claude's choice). One thread for
the numeric libraries, set before numpy loads. No ``exec``, ``eval``, ``importlib`` loader or ``runpy``.
"""

from __future__ import annotations

import os
import sys

THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "NUMEXPR_NUM_THREADS")  # analysis.h1h2.THREAD_ENV (a test checks they agree)
LINE_ROWS = "loop rows equal under both checkouts: {}"
LINE_HASHES = "synthetic bootstrap replicate hashes equal under both locks: {}"
# run as a script: one thread, set before numpy loads; stdout and stderr redirected before the imports
if __name__ == "__main__":
    import io as _io

    for _v in THREAD_ENV:
        os.environ[_v] = "1"
    _EARLY_CONSOLE = sys.stdout
    sys.stdout, sys.stderr = _EARLY_STDOUT, _EARLY_STDERR = _io.StringIO(), _io.StringIO()

    def _early_failure(*_exc):  # an import that fails before main(): the fixed lines, no traceback, exit 3
        if len(sys.argv) > 1 and sys.argv[1] == "compare":
            _EARLY_CONSOLE.write(LINE_ROWS.format("false") + "\n" + LINE_HASHES.format("false") + "\n")
        else:
            _EARLY_CONSOLE.write("error\n")
        _EARLY_CONSOLE.flush()
        os._exit(3)

    sys.excepthook = _early_failure

import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import traceback  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

from analysis import h1h2 as H  # noqa: E402
from analysis import inference as inf  # noqa: E402
from analysis import loop_summary as ls  # noqa: E402
from analysis import mixed_model as mm  # noqa: E402
from analysis import post_freeze as pf  # noqa: E402

LF = "\n"
SUMS = "SHA256SUMS"
TOPS = ("raw", "committed")
FORMAT = "bottomless-g3-fixture-rows-v1"
FIXTURE_B = int(inf.PRIMARY_BOOTSTRAP)  # 20,000
REPLICATE_KEYS = ("h1_slope.slope", "h2_share.contrast", "h2_share.ratio", "tpe_contrast.contrast",
                  "tpe_contrast._W")  # h1h2.replicate_hashes' keys
ROWS_TIMEOUT = 3600  # seconds for one checkout's ``rows`` run (uv's sync included)
# environment variables that would make ``uv run --directory`` use another environment than the checkout's own, or
# let it skip syncing that environment to the checkout's uv.lock, or put another package first on the import path
DROP_ENV = ("VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT", "UV_NO_SYNC", "UV_FROZEN", "PYTHONPATH", "PYTHONHOME")


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(obj) -> str:
    """Canonical JSON: sorted keys, no spaces, floats by ``repr``; NaN and infinities refused."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


# generate -------------------------------------------------------------------------------------------------------------
def files_under(base: Path) -> list[Path]:
    """Every file under ``base/raw`` and ``base/committed``, sorted by its ``/``-separated path relative to base."""
    out = []
    for top in TOPS:
        d = Path(base) / top
        if d.is_dir():
            out.extend(p for p in d.rglob("*") if p.is_file())
    return sorted(out, key=lambda p: p.relative_to(base).as_posix())


def sums_text(base: Path) -> str:
    return "".join(f"{pf._sha_file(p)}  {p.relative_to(base).as_posix()}{LF}" for p in files_under(base))


def generate(out: Path) -> None:
    """G2's synthetic loops into the new folder ``out`` (``h1h2.synthetic_runs``: it refuses an existing folder), then
    its SHA256SUMS."""
    base = Path(out)
    H.synthetic_runs(base)
    (base / SUMS).write_bytes(sums_text(base).encode("utf-8"))


def folder_ok(base: Path) -> bool:
    """The generated folder is as its SHA256SUMS says: the same files under raw/ and committed/ with the same
    sha256s, and no other file beside them but SHA256SUMS."""
    base = Path(base)
    sums = base / SUMS
    if not sums.is_file():
        return False
    others = [p for p in base.rglob("*") if p.is_file() and p != sums and p.relative_to(base).parts[0] not in TOPS]
    return not others and sums.read_bytes() == sums_text(base).encode("utf-8")


# rows -----------------------------------------------------------------------------------------------------------------
def build_rows(raw_root: Path, committed_root: Path, B: int) -> tuple[dict, dict]:
    """G2's chain on the folder, as the H1/H2 module runs it: (the primary reading's rows per side, the three bootstrap
    calls' replicate hashes at B). Item D must be all true, as the module stops otherwise."""
    dz = H.design()
    flags, states = H.loop_states(raw_root, dz)
    if not all(flags):
        raise RuntimeError("item D: a line is false on the generated folder")
    runs = [ls.load_run(r, raw_root, committed_root) for r in H.INPUT_RUNS]
    kept, _ = H.select(runs, dz)
    lines = H.lines_of(kept)
    H.check_lines(lines, states)
    rows = H.primary_rows(lines)
    luna200 = [r for r in rows["luna"] if r["n_val"] == H.N200]
    boot = {"h1_slope": {"bootstrap": inf.h1_slope(rows["luna"], B=B)},  # h1h2.six_calls' bootstrap calls
            "h2_share": {"bootstrap": inf.h2_share(luna200, B=B)},
            "tpe_contrast": {"bootstrap": inf.tpe_contrast(luna200, rows["tpe"], B=B)}}
    return rows, H.replicate_hashes(boot)


def analysis_package() -> Path:
    """The folder of the ``analysis`` package this process imported (one folder for every module the rows use)."""
    dirs = {Path(m.__file__).resolve().parent for m in (H, inf, ls, mm, pf)}
    if len(dirs) != 1:
        raise RuntimeError("the analysis modules come from more than one folder")
    return dirs.pop()


def rows_file(raw_root: Path, committed_root: Path, out: Path, B: int | None = None) -> dict:
    """``rows``: the rows, their canonical sha256, B, the replicate hashes and the package folder, written to the new
    file ``out`` (JSON, indent 1, sorted keys, LF). Returns what it wrote."""
    B = FIXTURE_B if B is None else B
    rows, hashes = build_rows(Path(raw_root), Path(committed_root), B)
    obj = {"format": FORMAT, "rows": rows, "rows_sha256": _sha_bytes(canonical(rows).encode("utf-8")), "B": B,
           "replicate_hashes": hashes, "analysis_package": str(analysis_package())}
    with open(out, "x", encoding="utf-8", newline=LF) as f:
        f.write(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + LF)
    return obj


# compare --------------------------------------------------------------------------------------------------------------
def _run_rows(checkout: Path, synthetic: Path, out: Path, err: Path) -> tuple[int, str, str]:
    """One checkout's ``rows`` on the folder, under that checkout's own environment and uv.lock, by subprocess:
    (exit code, stdout, stderr)."""
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is not on PATH")
    env = {k: v for k, v in os.environ.items() if k not in DROP_ENV}
    env.update({v: "1" for v in THREAD_ENV})
    cmd = [uv, "run", "--directory", str(checkout), "--locked", "python", "-m", "analysis.g3_fixture_check", "rows",
           "--raw-root", str(Path(synthetic) / "raw"), "--committed-root", str(Path(synthetic) / "committed"),
           "--out", str(out), "--err", str(err)]
    p = subprocess.run(cmd, cwd=str(checkout), env=env, capture_output=True, encoding="utf-8", errors="replace",
                       timeout=ROWS_TIMEOUT)
    return p.returncode, p.stdout, p.stderr


def _same_folder(a: Path, b: Path) -> bool:
    return os.path.normcase(str(Path(a).resolve())) == os.path.normcase(str(Path(b).resolve()))


def _file_ok(f: Mapping) -> bool:
    """A rows FILE whose rows give their recorded sha256, at B = ``FIXTURE_B``, with the five replicate keys."""
    return (isinstance(f, dict) and f.get("format") == FORMAT and isinstance(f.get("rows"), dict)
            and _sha_bytes(canonical(f["rows"]).encode("utf-8")) == f.get("rows_sha256")
            and f.get("B") == FIXTURE_B and isinstance(f.get("replicate_hashes"), dict)
            and set(f["replicate_hashes"]) == set(REPLICATE_KEYS))


def compare(checkout_a: Path, checkout_b: Path, synthetic: Path, errors: list) -> tuple[bool, bool]:
    """``compare`` (module docstring): (loop rows equal, replicate hashes equal). Its reasons (never a value) go to
    ``errors``."""
    syn = Path(synthetic).resolve()
    if not folder_ok(syn):
        errors.append("the generated folder does not match its SHA256SUMS (a changed, missing or extra file)")
        return False, False
    files = {}
    with tempfile.TemporaryDirectory(prefix="g3-fixture-rows-") as tmp:
        for side, checkout in (("a", checkout_a), ("b", checkout_b)):
            out, err = Path(tmp) / f"rows-{side}.json", Path(tmp) / f"rows-{side}.err"
            code, stdout, stderr = _run_rows(Path(checkout).resolve(), syn, out, err)
            if err.is_file():
                errors.append(f"checkout {side}: rows' own error text:{LF}{err.read_text(encoding='utf-8')}")
            if stderr:
                errors.append(f"checkout {side}: rows' stderr:{LF}{stderr}")
            if code != 0 or stdout != "done" + LF or not out.is_file():
                errors.append(f"checkout {side}: rows did not finish (exit {code})")
                return False, False
            files[side] = json.loads(out.read_text(encoding="utf-8"))
    if not folder_ok(syn):
        errors.append("the generated folder changed during the rows runs")
        return False, False
    for side, checkout in (("a", checkout_a), ("b", checkout_b)):
        pkg = files[side].get("analysis_package") if isinstance(files[side], dict) else None
        if not (isinstance(pkg, str) and _same_folder(pkg, Path(checkout) / "analysis")):
            errors.append(f"checkout {side}: its rows file does not name that checkout's analysis package")
            return False, False
    ok = {side: _file_ok(f) for side, f in files.items()}
    for side, good in ok.items():
        if not good:
            errors.append(f"checkout {side}: its rows file is malformed, at another B, or its rows do not give "
                          "their sha256")
    rows_eq = all(ok.values()) and files["a"]["rows_sha256"] == files["b"]["rows_sha256"]
    hashes_eq = all(ok.values()) and canonical(files["a"]["replicate_hashes"]) == \
        canonical(files["b"]["replicate_hashes"])
    if all(ok.values()) and not rows_eq:
        errors.append("the two checkouts' loop rows differ")
    if all(ok.values()) and not hashes_eq:
        differ = [k for k in REPLICATE_KEYS
                  if canonical(files["a"]["replicate_hashes"][k]) != canonical(files["b"]["replicate_hashes"][k])]
        errors.append(f"the two checkouts' replicate hashes differ at {differ}")
    return rows_eq, hashes_eq


# the command line -----------------------------------------------------------------------------------------------------
def _parser() -> H._Parser:
    ap = H._Parser(prog="analysis.g3_fixture_check", allow_abbrev=False, add_help=False)
    sub = ap.add_subparsers(dest="cmd", required=True, parser_class=H._Parser)
    g = sub.add_parser("generate", allow_abbrev=False, add_help=False)
    g.add_argument("--out", required=True)
    g.add_argument("--err", required=True)
    r = sub.add_parser("rows", allow_abbrev=False, add_help=False)
    r.add_argument("--raw-root", required=True)
    r.add_argument("--committed-root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--err", required=True)
    c = sub.add_parser("compare", allow_abbrev=False, add_help=False)
    c.add_argument("--checkout-a", required=True)
    c.add_argument("--checkout-b", required=True)
    c.add_argument("--synthetic", required=True)
    c.add_argument("--err", required=True)
    return ap


def _err_arg(argv: Sequence[str]) -> str | None:
    """--err's value read from the raw command line, so a parse error's text still has a place to go."""
    for i, x in enumerate(argv):
        if x == "--err" and i + 1 < len(argv):
            return argv[i + 1]
    return None


def _format(e: BaseException) -> str:
    return "".join(traceback.format_exception(e))


def main(argv: Sequence[str] | None = None) -> int:
    """The command (module docstring): fixed lines only, exception text to --err, stderr empty."""
    from threadpoolctl import threadpool_limits

    argv = list(sys.argv[1:] if argv is None else argv)
    console = globals().get("_EARLY_CONSOLE") or sys.stdout
    prev = (sys.stdout, sys.stderr)
    cap_out, cap_err = io.StringIO(), io.StringIO()
    buffers = (("stdout during the run", cap_out), ("stderr during the run", cap_err),
               ("stdout before main", globals().get("_EARLY_STDOUT")),
               ("stderr before main", globals().get("_EARLY_STDERR")))
    is_compare = bool(argv) and argv[0] == "compare"
    errors: list[str] = []
    result = None
    try:
        sys.stdout, sys.stderr = cap_out, cap_err
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                with threadpool_limits(limits=1):
                    a = _parser().parse_args(argv)
                    if a.cmd == "generate":
                        generate(Path(a.out))
                        result = "done"
                    elif a.cmd == "rows":
                        rows_file(Path(a.raw_root), Path(a.committed_root), Path(a.out))
                        result = "done"
                    else:
                        result = compare(Path(a.checkout_a), Path(a.checkout_b), Path(a.synthetic), errors)
            except BaseException as e:  # noqa: BLE001 - every exception goes to --err; the console stays fixed
                errors.append(f"error: {_format(e)}")
                result = None
            for w in caught:
                errors.append(f"warning: {warnings.formatwarning(w.message, w.category, w.filename, w.lineno)}")
    finally:
        sys.stdout, sys.stderr = prev
    for what, buf in buffers:
        text = buf.getvalue() if buf is not None else ""
        if text:
            errors.append(f"text written to {what}:{LF}{text}")
    err = _err_arg(argv)
    if errors and err:
        try:
            with open(err, "a", encoding="utf-8", newline=LF) as f:
                f.write((LF + "-" * 80 + LF).join(errors) + LF)
        except BaseException:  # noqa: BLE001 - a failed write changes nothing on the console
            pass

    def say(line: str) -> None:
        console.write(line + LF)
        console.flush()

    if is_compare:
        rows_eq, hashes_eq = result if isinstance(result, tuple) and len(result) == 2 else (False, False)
        say(LINE_ROWS.format("true" if rows_eq else "false"))
        say(LINE_HASHES.format("true" if hashes_eq else "false"))
        return 0 if rows_eq and hashes_eq else 3
    say("done" if result == "done" else "error")
    return 0 if result == "done" else 3


if __name__ == "__main__":
    raise SystemExit(main())
