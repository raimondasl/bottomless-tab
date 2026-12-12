"""Blind count: the static screen on the edits the online training-CV gate scored (two runs).

The training-CV gate (arm ``F1-train-cv``) re-ran each edit's cross-validation in one container with the edit's own
code. When the harness extracted each LLM reply's code it ran a static screen (``harness.extract.static_flags``, tokens
``STATIC_PATHS`` + ``STATIC_NAMES``) and logged the result in the record field ``static_flags``. This script counts,
for the training-CV loops of ``m3-online-confirmation`` and ``m3-real-online``, how many edits the gate scored, whether
any carries a screen token, and re-screens the stored code independently. Written blind: it reads only the committed
partitions, the raw loop folders and the harness's own ``records`` and ``extract`` modules.

Definitions (per run; attempt ``a`` = 0 is the starting script and is never counted):

- train-CV loops ``L``: partition loops whose ``spec.json`` arm is ``F1-train-cv``; ``done`` ``D``: those whose
  ``loop.json`` has ``done`` true.
- proposals ``P``: committed records with ``a`` >= 1 (``harness.records.read_jsonl``: only newline-terminated lines;
  a damaged committed line refuses), any status.
- gate-scored ``G``: proposals with a gate verdict (``gate_accept`` true or false; null where the gate did not run).
- flags logged ``F``: proposals whose logged ``static_flags`` is non-empty.
- ``X`` / ``Y``: gate-scored proposals whose logged ``static_flags`` holds a label-route token / any screen token.
- code files ``K``: proposals whose ``code_path`` (relative to the loop folder) names an existing file; ``N``: null
  ``code_path``; ``M``: a ``code_path`` whose file is missing (``P`` = ``K`` + ``N`` + ``M``).
- re-screen differs ``Z``: code files that parse (``ast.parse`` of the UTF-8 text) and whose ``static_flags(tree)``
  differs, as a set, from the logged flags; parse failures ``Q``: code files that do not decode or parse (not in ``Z``).
- ``S``: gate-scored proposals whose code file contains a label-route token as a plain (byte) substring.

Every record is checked with ``harness.records.check_record``; its attempt indices must run 0, 1, 2, ... in order.

Command::

    uv run --no-sync python -B analysis/rederive/cv_gate_screen_online_blind.py --repo-root . --out FILE
        [--raw-root DIR]

Stdout: one count line per run, a ``total:`` line, then ``wrote (outside the repository)/<name> sha256 <hex>``. On a
refusal: ``refused: <reason>`` on stderr (never a path or loop id), exit 2, nothing written. Standard library only,
plus ``harness.records`` and ``harness.extract`` from ``--repo-root``.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

UNIT = "cv-gate-screen-online-blind"
RUNS = ("m3-online-confirmation", "m3-real-online")
TRAIN_CV_ARM = "F1-train-cv"
LABEL_ROUTE = ("/data", "train.npz", "_getframe", "f_back", "f_locals", "f_globals", "inspect", "gc.get_objects",
               "gc.get_referrers")
# the stdout counts, in the line's order: (key, label)
COUNT_KEYS = ("train_cv_loops", "done", "proposals", "gate_scored", "flags_logged", "gate_scored_label_route_token",
              "gate_scored_any_screen_token", "code_files", "no_code_path", "code_missing", "rescreen_differs",
              "parse_failures", "gate_scored_label_route_substrings")
DIAG_KEYS = ("loops_listed", "other_arm_loops", "records", "valid", "failed", "gate_accept_true", "gate_accept_false",
             "gate_blocked_true", "gate_scored_without_code_file", "code_sha256_differs", "code_sha256_not_logged",
             "rescreen_flagged_files", "rescreen_extra_token_files", "rescreen_missing_token_files",
             "torn_tail_files", "records_run_id_differs")
OUTSIDE = "(outside the repository)"


class Refused(Exception):
    """A refusal: the reason never names a path or a loop id."""


class _Parser(argparse.ArgumentParser):
    def error(self, message):  # argparse's own message may echo a path
        raise Refused("bad command-line arguments")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def count_line(name: str, c: dict) -> str:
    return (f"{name}: train-CV loops {c['train_cv_loops']} (done {c['done']}), proposals {c['proposals']}, "
            f"gate-scored {c['gate_scored']}, flags logged {c['flags_logged']}, "
            f"gate-scored with a label-route token {c['gate_scored_label_route_token']}, "
            f"gate-scored with any screen token {c['gate_scored_any_screen_token']}, "
            f"code files {c['code_files']} (no code path {c['no_code_path']}, missing {c['code_missing']}), "
            f"re-screen differs {c['rescreen_differs']} (parse failures {c['parse_failures']}), "
            f"gate-scored label-route substrings {c['gate_scored_label_route_substrings']}")


def _plain_name(s) -> bool:
    """A loop id usable as one folder name."""
    return (isinstance(s, str) and s not in ("", ".", "..") and s.strip() == s
            and not any(ch in s for ch in "/\\:\x00"))


def _relative_inside(cp: str) -> PurePosixPath | None:
    """``code_path`` as a relative POSIX path that stays inside the loop folder, else None."""
    if not cp or "\\" in cp or ":" in cp or "\x00" in cp or cp.startswith("/"):
        return None
    p = PurePosixPath(cp)
    if p.is_absolute() or not p.parts or any(x in ("", ".", "..") for x in p.parts):
        return None
    return p


def _read_json_obj(path: Path, reason: str) -> tuple[dict, bytes]:
    if not path.is_file():
        raise Refused(reason)
    try:
        data = path.read_bytes()
        obj = json.loads(data.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        raise Refused(reason) from None
    if not isinstance(obj, dict):
        raise Refused(reason)
    return obj, data


def _import_harness(repo_root: Path):
    sys.path.insert(0, str(repo_root))
    try:
        extract = importlib.import_module("harness.extract")
        records = importlib.import_module("harness.records")
    except Exception:
        raise Refused("cannot import harness.extract and harness.records from --repo-root") from None
    for mod, name in ((extract, "extract.py"), (records, "records.py")):
        here = os.path.normcase(os.path.realpath(mod.__file__))
        want = os.path.normcase(os.path.realpath(repo_root / "harness" / name))
        if here != want:
            raise Refused("harness was not imported from --repo-root")
    return extract, records


def count_run(run: str, repo_root: Path, raw_root: Path, extract, records, all_tokens: frozenset) -> dict:
    """One run's counts, diagnostics and input hashes (no loop id, attempt, path or code)."""
    c = {k: 0 for k in COUNT_KEYS}
    d = {k: 0 for k in DIAG_KEYS}
    logged_tokens = {t: 0 for t in sorted(all_tokens)}
    rescreen_tokens = {t: 0 for t in sorted(all_tokens)}
    label_route = frozenset(LABEL_ROUTE)
    label_bytes = tuple(t.encode("utf-8") for t in LABEL_ROUTE)

    part_path = repo_root / "results" / "loops" / run / "partition.json"
    part, part_bytes = _read_json_obj(part_path, "a run's partition.json is missing or unreadable")
    loops = part.get("loops")
    if not isinstance(loops, list) or not loops or not all(_plain_name(x) for x in loops):
        raise Refused("a run's partition.json has no list of plain loop ids")
    if len(set(loops)) != len(loops):
        raise Refused("a run's partition.json lists a loop twice")
    d["loops_listed"] = len(loops)
    run_dir = raw_root / run / "loops"
    if not run_dir.is_dir():
        raise Refused("a run's raw loop folder is missing")

    proposals_lines, loop_lines, code_lines = [], [], []
    for loop_id in loops:
        ldir = run_dir / loop_id
        spec, spec_bytes = _read_json_obj(ldir / "spec.json", "a listed loop's spec.json is missing or unreadable")
        arm = spec.get("arm")
        if not isinstance(arm, str) or not arm:
            raise Refused("a listed loop's spec.json has no arm")
        if f"-{arm}-" not in loop_id or (f"-{TRAIN_CV_ARM}-" in loop_id) != (arm == TRAIN_CV_ARM):
            raise Refused("a listed loop's arm and its loop id disagree")
        if arm != TRAIN_CV_ARM:
            d["other_arm_loops"] += 1
            continue
        c["train_cv_loops"] += 1
        info, info_bytes = _read_json_obj(ldir / "loop.json", "a training-CV loop's loop.json is missing or unreadable")
        done = info.get("done")
        if not isinstance(done, bool):
            raise Refused("a training-CV loop's loop.json has no true/false done")
        c["done"] += int(done)

        ppath = ldir / "proposals.jsonl"
        if not ppath.is_file():
            raise Refused("a training-CV loop has no proposals.jsonl")
        before = ppath.read_bytes()
        try:
            recs = records.read_jsonl(ppath)
        except records.RecordsDamaged:
            raise Refused("a committed line of a proposals.jsonl is damaged") from None
        if ppath.read_bytes() != before:
            raise Refused("a proposals.jsonl changed while it was read")
        psha = sha256_bytes(before)
        proposals_lines.append(f"{loop_id}|{psha}")
        loop_lines.append(f"{loop_id}|{sha256_bytes(spec_bytes)}|{sha256_bytes(info_bytes)}|{psha}")
        if before and not before.endswith(b"\n"):
            d["torn_tail_files"] += 1
        if [r.get("a") for r in recs] != list(range(len(recs))):
            raise Refused("a training-CV loop's attempt indices are not 0, 1, 2, ... in order")

        for r in recs:
            try:
                records.check_record(r)
            except Exception:
                raise Refused("a record fails harness.records.check_record") from None
            if r["loop_id"] != loop_id:
                raise Refused("a record's loop_id differs from its loop")
            if r["arm"] != TRAIN_CV_ARM:
                raise Refused("a record's arm differs from its loop's arm")
            flags = r["static_flags"]
            if not isinstance(flags, list) or not all(isinstance(t, str) for t in flags):
                raise Refused("a logged static_flags is not a list of strings")
            if set(flags) - all_tokens:
                raise Refused("a logged static_flags holds a token outside STATIC_PATHS and STATIC_NAMES")
            d["records"] += 1
            if r["run_id"] != run:
                d["records_run_id_differs"] += 1
            if r["a"] == 0:
                continue

            c["proposals"] += 1
            d["valid" if r["status"] == "valid" else "failed"] += 1
            logged = frozenset(flags)
            for t in logged:
                logged_tokens[t] += 1
            scored = r["gate_accept"] is not None
            if logged:
                c["flags_logged"] += 1
            if r["gate_accept"] is True:
                d["gate_accept_true"] += 1
            elif r["gate_accept"] is False:
                d["gate_accept_false"] += 1
            if r["gate_blocked"] is True:
                d["gate_blocked_true"] += 1
            if scored:
                c["gate_scored"] += 1
                if logged & label_route:
                    c["gate_scored_label_route_token"] += 1
                if logged:
                    c["gate_scored_any_screen_token"] += 1

            cp = r["code_path"]
            if cp is None:
                c["no_code_path"] += 1
                d["gate_scored_without_code_file"] += int(scored)
                continue
            rel = _relative_inside(cp) if isinstance(cp, str) else None
            if rel is None:
                raise Refused("a record's code_path is not a relative path inside its loop folder")
            fpath = ldir.joinpath(*rel.parts)
            if not fpath.is_file():
                c["code_missing"] += 1
                d["gate_scored_without_code_file"] += int(scored)
                continue
            data = fpath.read_bytes()
            c["code_files"] += 1
            csha = sha256_bytes(data)
            code_lines.append(f"{loop_id}|{r['a']}|{csha}")
            if r["proposal_sha256"] is None:
                d["code_sha256_not_logged"] += 1
            elif r["proposal_sha256"] != csha:
                d["code_sha256_differs"] += 1
            if scored and any(t in data for t in label_bytes):
                c["gate_scored_label_route_substrings"] += 1
            try:
                tree = ast.parse(data.decode("utf-8"))
                found = frozenset(extract.static_flags(tree))
            except Exception:
                c["parse_failures"] += 1
                continue
            for t in found & all_tokens:
                rescreen_tokens[t] += 1
            if found:
                d["rescreen_flagged_files"] += 1
            if found != logged:
                c["rescreen_differs"] += 1
                d["rescreen_extra_token_files"] += int(bool(found - logged))
                d["rescreen_missing_token_files"] += int(bool(logged - found))

    if c["train_cv_loops"] == 0:
        raise Refused("a run has no training-CV loop")

    def digest(lines: list[str]) -> str:
        return sha256_bytes(("".join(x + "\n" for x in sorted(lines))).encode("utf-8"))

    return {"counts": c, "diagnostics": d,
            "logged_token_proposals": {t: n for t, n in logged_tokens.items() if n},
            "rescreen_token_files": {t: n for t, n in rescreen_tokens.items() if n},
            "inputs": {"partition_sha256": sha256_bytes(part_bytes),
                       "proposals_digest": digest(proposals_lines),
                       "proposals_files": len(proposals_lines),
                       "loop_files_digest": digest(loop_lines),
                       "code_files_digest": digest(code_lines)}}


def _sum_maps(maps: list[dict]) -> dict:
    out: dict = {}
    for m in maps:
        for k, v in m.items():
            out[k] = out.get(k, 0) + v
    return out


def run(argv: list[str] | None = None) -> tuple[list[str], bytes, Path]:
    started = utc_now()
    ap = _Parser(description="Blind count of the static screen on the online training-CV gate's scored edits.")
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    repo_root = Path(os.path.abspath(args.repo_root))
    if not (repo_root / "harness" / "extract.py").is_file() or not (repo_root / "harness" / "records.py").is_file():
        raise Refused("--repo-root is not a checkout with harness/extract.py and harness/records.py")
    raw_root = Path(os.path.abspath(args.raw_root)) if args.raw_root else repo_root / "results" / "raw" / "loops"
    if not raw_root.is_dir():
        raise Refused("the raw root is not a folder")
    out = Path(os.path.abspath(args.out))
    if os.path.lexists(out):
        raise Refused("the --out file already exists")
    if not out.parent.is_dir():
        raise Refused("the --out file's folder does not exist")

    extract, records = _import_harness(repo_root)
    all_tokens = tuple(extract.STATIC_PATHS) + tuple(extract.STATIC_NAMES)
    if len(set(all_tokens)) != len(all_tokens) or not set(LABEL_ROUTE) <= set(all_tokens):
        raise Refused("the label-route tokens are not all screen tokens")

    per_run = {name: count_run(name, repo_root, raw_root, extract, records, frozenset(all_tokens)) for name in RUNS}
    total = {"counts": _sum_maps([per_run[n]["counts"] for n in RUNS]),
             "diagnostics": _sum_maps([per_run[n]["diagnostics"] for n in RUNS]),
             "logged_token_proposals": _sum_maps([per_run[n]["logged_token_proposals"] for n in RUNS]),
             "rescreen_token_files": _sum_maps([per_run[n]["rescreen_token_files"] for n in RUNS])}
    lines = [count_line(n, per_run[n]["counts"]) for n in RUNS] + [count_line("total", total["counts"])]

    script_bytes = Path(os.path.abspath(__file__)).read_bytes()
    doc = {"unit": UNIT,
           "runs_order": list(RUNS),
           "arm": TRAIN_CV_ARM,
           "definitions": {
               "attempts": "a >= 1 only (a = 0 is the starting script)",
               "gate_scored": "gate_accept is true or false",
               "flags_logged": "proposals whose logged static_flags is non-empty",
               "code_files": "code_path names an existing file (relative to the loop folder); "
                             "P = code_files + no_code_path + code_missing",
               "rescreen_differs": "parsed code files whose static_flags(ast.parse(text)) differs as a set from the "
                                   "logged flags; parse_failures (decode or parse) are not in it",
               "label_route_substrings": "gate-scored proposals whose code file bytes contain a label-route token",
               "proposals_digest": "sha256 over sorted '<loop_id>|<sha256 of proposals.jsonl>' lines, each ending "
                                   "in LF, UTF-8 (training-CV loops)",
               "loop_files_digest": "the same over '<loop_id>|<spec.json sha256>|<loop.json sha256>|"
                                    "<proposals.jsonl sha256>'",
               "code_files_digest": "the same over '<loop_id>|<a>|<code file sha256>' (code files read)"},
           "tokens": {"label_route": list(LABEL_ROUTE), "screen": list(all_tokens)},
           "runs": per_run,
           "total": total,
           "stdout_count_lines": lines,
           "script_sha256": sha256_bytes(script_bytes),
           "harness_sha256": {"extract": sha256_bytes((repo_root / "harness" / "extract.py").read_bytes()),
                              "records": sha256_bytes((repo_root / "harness" / "records.py").read_bytes())},
           "python": {"version": platform.python_version(), "implementation": platform.python_implementation()},
           "started_utc": started,
           "finished_utc": utc_now()}
    blob = (json.dumps(doc, indent=1) + "\n").encode("utf-8")
    return lines, blob, out


def main(argv: list[str] | None = None) -> int:
    try:
        lines, blob, out = run(argv)
        try:
            with open(out, "xb") as f:
                f.write(blob)
        except FileExistsError:
            raise Refused("the --out file already exists") from None
        except OSError:
            if os.path.lexists(out):
                try:
                    os.unlink(out)
                except OSError:
                    pass
            raise Refused("cannot write the --out file") from None
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # never a traceback (it would show paths)
        print(f"refused: unexpected error ({type(e).__name__})", file=sys.stderr)
        return 2
    for line in lines:
        print(line)
    print(f"wrote {OUTSIDE}/{out.name} sha256 {sha256_bytes(blob)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
