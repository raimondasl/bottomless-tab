"""Copy the 2026-11-04 memory measurement's inputs (the sixteen JSON files ``summarize.py`` reads) from the N100's
scratchpad into results/h1h2-memory/memprobe-20261104/, each ``result.json`` under its run folder's name, as approved
(approval page section 19, item 13 (a), 2026-11-06): only the absolute paths in each ``result.json``'s ``command``
and ``cwd`` are made relative (to ``--base``, the folder that holds the probe's folder) or removed; every other field
stays. Writes there ``changes.md`` (every changed field, and a search of all sixteen outputs for any other absolute
path, the home folder, the user name, the machine name or an e-mail address) and ``meta.json``.

    uv run --no-project python -I analysis/h1h2_memory/sanitize.py --src <the probe's meas folder> [--base DIR]

Run from the checkout's root. ``--base`` defaults to the folder above the probe's folder (``--src``'s grandparent).
If the search finds anything, that field alone is scrubbed by the project's rule for committed files
(``analysis.loop_summary.committed``: the home path to ``~``), listed in changes.md as beyond ``command`` and ``cwd``,
and the run then needs the project's environment (``uv run python``).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import re
import socket
import sys
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "h1h2-memory" / "memprobe-20261104"
RESULT_RUNS = ("dry-b200", "dry-b2000", "dry-b20000", "check-b20000", "check-inflated", "probe-inflated-chain2")
PHASE_FILES = ("probe-syn-chain.json", "probe-inflated-chain2.json", "load-test-worst-e40.json", "load-worst-e8.json",
               "load-worst-e4.json", "load-typical-e40.json", "load-typical-e8.json", "load-typical-e4.json",
               "ledger-worst-e4.json", "ledger-typical-e4.json")
PATH_FIELDS = ("command", "cwd")
SCRIPTS = ("record_probe.py", "spec_probe.py", "compute_probe.py", "check_probe.py", "synth_scale_probe.py",
           "linearity_probe.py", "jobrun.py", "loadprobe.py", "realshape.py", "inflate.py", "summarize.py", "toy.py")
ABS = re.compile(r"(?i)(?<![a-z0-9])[a-z]:[\\/]|\\\\|(?<![\w.])/(?:users|home|tmp|mnt|var|private)/")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
REMOVED = "<an absolute path outside the base folder, removed>"


def is_abs(s: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", s)) or s.startswith(("/", "\\"))


def relative(s: str, base: PureWindowsPath) -> str:
    """An absolute path made relative to ``base`` (POSIX separators), or REMOVED if it is outside it."""
    try:
        return PureWindowsPath(s).relative_to(base).as_posix()
    except ValueError:
        return REMOVED


def fix_paths(v, base: PureWindowsPath):
    if isinstance(v, str):
        return relative(v, base) if is_abs(v) else v
    if isinstance(v, list):
        return [fix_paths(x, base) for x in v]
    return v


def diff(a, b, path: str = "") -> list[tuple[str, object]]:
    """Every leaf where ``b`` differs from ``a``, as (field path, new value)."""
    if isinstance(a, dict) and isinstance(b, dict) and list(a) == list(b):
        return [d for k in a for d in diff(a[k], b[k], f"{path}.{k}" if path else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in diff(x, y, f"{path}[{i}]")]
    return [] if (type(a) is type(b) and a == b) else [(path, b)]


def identifiers() -> dict[str, list[str]]:
    """The strings this machine would identify itself or its user by (searched for, never written)."""
    home = str(Path.home())
    names = {"the home folder": [home, home.replace("\\", "/")],
             "the user name": [Path.home().name, os.environ.get("USERNAME", ""), os.environ.get("USER", "")],
             "the machine name": [platform.node(), socket.gethostname(), os.environ.get("COMPUTERNAME", "")]}
    return {k: sorted({x.lower() for x in v if x and len(x) >= 3}) for k, v in names.items()}


def strings(v, path: str = ""):
    """Every string of a JSON value (keys and values), with its field path."""
    if isinstance(v, str):
        yield path, v
    elif isinstance(v, dict):
        for k, x in v.items():
            p = f"{path}.{k}" if path else k
            yield p + " (key)", k
            yield from strings(x, p)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            yield from strings(x, f"{path}[{i}]")


def search(v, ids: dict[str, list[str]]) -> list[tuple[str, str]]:
    hits = []
    for path, s in strings(v):
        kinds = []
        if ABS.search(s):
            kinds.append("an absolute path")
        if EMAIL.search(s):
            kinds.append("an e-mail address")
        kinds += [k for k, xs in ids.items() if any(x in s.lower() for x in xs)]
        hits += [(path, k) for k in kinds]
    return hits


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    src = a.src.resolve()
    base = PureWindowsPath((a.base or src.parent.parent).resolve())
    a.out.mkdir(parents=True, exist_ok=True)
    ids = identifiers()
    files = [(f"{r}/result.json", True) for r in RESULT_RUNS] + [(f, False) for f in PHASE_FILES]
    changed: list[tuple[str, str, object]] = []
    eol: list[str] = []
    beyond: list[tuple[str, str, str]] = []
    inputs, runs = [], {}
    for rel, is_result in files:
        raw = (src / rel).read_bytes()
        text = raw.decode("utf-8")
        obj = json.loads(text)
        if is_result:
            if json.dumps(obj, indent=1) != text:  # jobrun.py's own serialisation, so no other field is reformatted
                raise SystemExit(f"{rel}: json.dumps(indent=1) does not reproduce the file")
            new = copy.deepcopy(obj)
            for k in PATH_FIELDS:
                new[k] = fix_paths(new[k], base)
            out_text = json.dumps(new, indent=1)
        else:
            new = obj
            out_text = text.replace("\r\n", "\n")
            if json.loads(out_text) != obj:
                raise SystemExit(f"{rel}: the line-ending change altered the JSON")
            if out_text != text:
                eol.append(rel)
        hits = search(new, ids)
        if hits:  # beyond command and cwd: the project's rule for committed files, on that field only
            sys.path.insert(0, str(ROOT))
            from analysis.loop_summary import committed

            for path, kind in hits:
                beyond.append((rel, path, kind))
                top = path.split(".")[0].split("[")[0].replace(" (key)", "")
                if isinstance(new, dict):
                    new[top] = committed(new[top])
                else:
                    raise SystemExit(f"{rel}: {path} holds {kind}; not scrubbed (stop and ask)")
            if search(new, ids):
                raise SystemExit(f"{rel}: still holds a flagged string after the scrub (stop and ask)")
            out_text = json.dumps(new, indent=1)
        changed += [(rel, p, v) for p, v in diff(obj, new)]
        dst = a.out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(out_text, encoding="utf-8", newline="\n")
        inputs.append({"path": rel, "source": f"{src.parent.name}/{src.name}/{rel}", "source_sha256": sha(raw),
                       "committed_sha256": sha(dst.read_bytes()), "written_by": "jobrun.py" if is_result
                       else "loadprobe.py (--out)"})
        if is_result:
            runs[rel.split("/")[0]] = {"started_utc": obj["started_utc"], "finished_utc": obj["finished_utc"],
                                       "exit_code": obj["exit_code"], "wall_s": obj["wall_s"],
                                       "cpu_s": round(obj["job_accounting"]["total_user_s"]
                                                      + obj["job_accounting"]["total_kernel_s"], 3)}
    lines = ["# Changes to the memory measurement's inputs (memprobe-20261104)", "",
             "Written by `analysis/h1h2_memory/sanitize.py`. The sixteen JSON files that "
             "`analysis/h1h2_memory/summarize.py` reads were copied here from the N100's scratchpad (the probe's "
             f"folder `{src.parent.name}/`, subfolder `{src.name}/`); each `result.json` keeps its run folder's name. "
             "The approved rule (approval page section 19, item 13 (a), 2026-11-06): only the absolute paths in "
             "`command` and `cwd` are made relative or removed; every other field stays.", "",
             "## Fields changed", "",
             f"Each absolute path below was under the N100 session's scratchpad folder and is now relative to it (it "
             f"starts with the probe's folder, `{src.parent.name}/`). The old values are not written here.", "",
             "| File | Field | Now |", "|---|---|---|"]
    lines += [f"| `{f}` | `{p}` | `{v}` |" for f, p, v in changed] or ["| (none) | | |"]
    same = [r for r in RESULT_RUNS if not any(f == f"{r}/result.json" for f, _, _ in changed)]
    cwds = sorted({json.loads((a.out / r / "result.json").read_text(encoding="utf-8"))["cwd"] for r in RESULT_RUNS})
    lines += ["", f"Unchanged: `cwd` in all six `result.json` files (its values: {', '.join(f'`{c}`' for c in cwds)}, "
              f"not absolute); `command` in {', '.join(f'`{r}/result.json`' for r in same) or 'none'} (no absolute "
              "path). Every other field of every file is unchanged (checked field by field).", "",
              "## Line endings", ""]
    lines += ([f"These {len(eol)} files were written with CRLF line endings and are stored here with LF, as the "
               "repository's `.gitattributes` (`* text=auto eol=lf`) stores text; no field changed (each parses to "
               "the same JSON as its source): " + ", ".join(f"`{f}`" for f in eol) + "."] if eol else ["None changed."])
    lines += ["", "## Search of all sixteen outputs", "",
              "Every string (keys and values) was searched for an absolute path (a drive letter, a UNC path, or "
              "`/Users/`, `/home/`, `/tmp/`, `/mnt/`, `/var/`, `/private/`), an e-mail address, and this machine's "
              "home folder, user name and machine name (the measuring machine, the N100)."]
    lines += (["", "Found, beyond `command` and `cwd`, and scrubbed by `analysis.loop_summary.committed` "
               "(the home path to `~`) in that field only:", ""]
              + [f"- `{f}`, `{p}`: {k}" for f, p, k in beyond]) if beyond else ["", "Nothing found."]
    (a.out / "changes.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    cpu_s = round(sum(r["cpu_s"] for r in runs.values()), 3)
    meta = {
        "experiment": "h1h2-memory", "run_id": "memprobe-20261104",
        "what": "The H1/H2 run's memory estimate of 2026-11-04 (results/decisions.md, 2026-11-04): the measuring "
                "agent's runs of the runner's dry run, its check and real-shaped load probes, under a Windows job "
                "object; committed under approval page section 19, item 13 (a), 2026-11-06, with nothing re-measured.",
        "machine": "N100", "measured_date_utc": "2026-11-04",
        "data": "synthetic only: the runner's --synthetic dry run and loop trees generated from the two committed "
                "configs and the harness's record schema; no real record was read",
        "git_commit_measured_at": "a2c9e9c", "git_dirty_measured": "not recorded by the measurement",
        "prereg_version": "not applicable (an operations measurement, not a hypothesis test)",
        "instance_id": "not applicable", "instance_card_hash": "not applicable",
        "n_val": "not applicable", "draw": "not applicable", "arm": "not applicable",
        "model_requested": "not applicable (no model call)", "model_returned": "not applicable (no model call)",
        "reasoning_effort": "not applicable",
        "docker_image_digest": "not applicable (no container ran)",
        "package_versions": "not recorded by the measurement (its commands are uv run in a checkout at a2c9e9c)",
        "K": "not applicable", "history_window": "not applicable", "precision": "not applicable",
        "runs": runs, "exit_reason": "each job's exit_code is under runs (the job ran to its end)",
        "tokens": 0, "cost_usd": 0.0,
        "cpu_core_hours": round(cpu_s / 3600, 4),
        "cpu_note": "user plus kernel seconds of the six jobs above (their job_accounting); the probes behind the "
                    "ten phase files are not in these inputs",
        "raw_log": "not committed: each job's stdout.txt, stderr.txt and samples.csv stay in the N100's scratchpad",
        "scripts": [f"analysis/h1h2_memory/{s}" for s in SCRIPTS],
        "scripts_note": "copied from the N100's scratchpad (12 files: 6 tracing, 6 measuring) with LF line endings; "
                        "unchanged except as approved (approval page section 19, item 13 (a)): three docstrings name "
                        "the checkout's root, the invented model_returned string is labelled synthetic in "
                        "record_probe.py and realshape.py, and summarize.py takes its counts from the configs and "
                        "named caps, computes the B difference from two runs' B values, drops an unused ratio, "
                        "reads this folder and writes summary.md",
        "packaged_by": "analysis/h1h2_memory/sanitize.py", "summary_by": "analysis/h1h2_memory/summarize.py",
        "configs": ["harness/configs/m2-f1-grid.json", "harness/configs/m2-controls.json"],
        "inputs": inputs,
    }
    (a.out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"files": len(inputs), "fields_changed": len(changed), "line_endings_changed": len(eol),
                      "beyond_command_cwd": len(beyond)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
