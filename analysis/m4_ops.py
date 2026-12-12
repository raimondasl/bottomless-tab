"""M4 reading R54 (descriptive): the operational and validity counts, tabulated from committed loop summaries, with the
per-loop predict headroom counts and, from raw records, the base rate by label rows.

    uv run python -m analysis.m4_ops --run-id <id> --summary <summary.json> [--summary ...]
        [--loops-run <run> ...] [--raw-root DIR] [--committed-root DIR] [--out DIR]

**From the summaries** (``analysis/loop_summary.py`` summary.json files, each path and sha256 recorded; no raw record):
- each summary's ``ops`` rows, scope "group" and "variant", copied as they are (``analysis/loop_summary.py:1071-1134``:
  failure kinds and rate, ``timeout_rate``, ``impure`` and ``impure_rate_sampled``, ``label_unresolved``,
  ``headroom_blocked`` and ``headroom_blocked_would_accept``, sandbox checks, tier mismatches, cut replies, cost, CPU
  and timing), with its ``headroom_mix``, ``machine_mix`` and ``joint_hashes`` (``:1159-1162``): one table per input
  summary, all in this run's one summary.json;
- per loop (per LLM cell, PREREG.md:571): every done agent loop (``loop_summary.AGENT_KINDS``) that ran with the predict
  headroom rule (``accept_predict_headroom`` set; a loop without it records no share, so its 0 would mean "not
  counted"), from the summary's ``loops`` block (the lines loop_summary writes to loops.jsonl, which holds the done
  ones): its valid proposals, ``headroom_blocked`` and ``headroom_blocked_would_accept``, and both as shares of its
  valid proposals. A loop in several summaries must have the same row there (refused otherwise) and is listed once.

**From raw records** (only with ``--loops-run``; run where the records are, the 285H): the runs are loaded with the
frozen ``loop_summary.load_run`` (one namespace per call, ``loop_summary.check_pooling``; PREREG.md:1213), and over each
done loop's valid proposals (index 0 left out):
- *base rates by label rows* (PREREG.md:228, :1187; ``loop_summary.quality`` does not split them): per ops group
  (experiment, setting, variant, n_val; ``loop_summary.group_key``) and label rows class, the labelled proposals (a
  label, not ``unresolved``), the improving ones, the unresolved ones (counted, left out of the rate: PREREG.md:1209)
  and P(label) = improving / labelled. A proposal's class is ``full`` when its ``label_rows`` equals its loop's full
  private rows (index 0's ``T_rows``: 10^6 for an SCM draw, the whole pool for a real one) and ``prefix`` otherwise
  (the m_n prefix); each class lists the label-rows values seen;
- *the share of would-accept proposals the rule blocked* (PREREG.md:571): for each per-loop headroom row of a loop in
  these runs, its valid proposals with ``would_accept`` true and ``headroom_blocked_would_accept`` over them.

The statistics' text is in summary.json's ``statistics``; the per-loop shares and the label-rows split are Claude's
proposal of what PREREG.md:571 and :1187 report. Descriptive throughout; an input summary that pools namespaces
(``exploratory``) makes this output exploratory, and says so. A loop_summary sensitivity summary (an ``exclusion``
block) is refused (Claude's choice).

**Outputs** (``--out``, default ``results/m4-ops/<run_id>``; an existing folder is refused): ``summary.json`` (format
``bottomless-m4-ops-v1``), ``summary.md`` and ``meta.json``, every path relative to the repository root (a file under a
root outside it as ``<raw-root>/...``, else by its name only). The console prints the input counts (summaries, raw
loop runs) and each file written with its sha256, never an outcome count or rate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from analysis import loop_summary as ls
from bottomless.seeds import REPO_ROOT

FORMAT = "bottomless-m4-ops-v1"
OUT_ROOT = REPO_ROOT / "results" / "m4-ops"
OUTPUTS = ("summary.json", "summary.md", "meta.json")
HEADROOM_KEYS = ("run_id", "loop_id", "proposer_label", "proposer_kind", "variant_id", "cell_id", "experiment",
                 "instance_id", "draw", "n_val", "arm", "machine", "machine_time_factor", "accept_predict_headroom")
LOOP_FILES = ("spec.json", "loop.json", "proposals.jsonl")
RUN_FILES = (("committed", "meta.json"), ("committed", "partition.json"), ("committed", "sessions.jsonl"),
             ("raw", "ledger.jsonl"))
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
LF = "\n"

STATISTICS = {
    "status": "descriptive; the per-loop headroom shares and the label-rows split are Claude's proposal of what "
              "PREREG.md:571 and :1187 report",
    "ops": "each input summary's ops rows (scope group and variant), headroom_mix, machine_mix and joint_hashes, "
           "copied unchanged from analysis/loop_summary.py's summary.json",
    "per_loop_headroom": "every done agent loop (loop_summary.AGENT_KINDS) with accept_predict_headroom set: its valid "
                         "proposals (failures.valid), headroom_blocked (valid proposals the predict headroom rule kept "
                         "from acceptance) and headroom_blocked_would_accept (those the arm's rule would have "
                         "accepted), each also over its valid proposals",
    "would_accept_share": "with --loops-run: the loop's valid proposals with would_accept true (raw records), and "
                          "headroom_blocked_would_accept / that count (null when it is 0)",
    "label_rows": "with --loops-run: over done loops' valid proposals (index 0 out), per (experiment, setting, "
                  "variant, n_val) as the ops groups (loop_summary.group_key) and label rows class: labelled = label "
                  "set and label_status not 'unresolved'; improving = label true; "
                  "unresolved counted apart; p_label = improving / labelled (null when 0). Class 'full' when "
                  "label_rows equals the loop's index-0 T_rows (its full private set), else 'prefix'",
}


class Refused(ValueError):
    """The inputs cannot be tabulated as asked (module docstring)."""


# paths and hashes ---------------------------------------------------------------------------------------------------
def _rel(p: Path | str, roots: dict[str, Path] | None = None) -> str:
    """Relative to the repository root; else to a named root (``<raw-root>/...``); else the name alone."""
    p = Path(p).resolve()
    try:
        return p.relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        pass
    for label, root in (roots or {}).items():
        try:
            rest = p.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
        return f"<{label}>" if rest == "." else f"<{label}>/{rest}"
    return p.name


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _command(argv: list[str], roots: dict[str, Path] | None = None) -> str:
    def one(x: str) -> str:
        flag, eq, val = x.partition("=")
        if eq and flag.startswith("--") and Path(val).is_absolute():
            return f"{flag}={_rel(val, roots)}"
        return _rel(x, roots) if Path(x).is_absolute() else x
    return "uv run python -m analysis.m4_ops " + " ".join(one(x) for x in argv)


def _div(a, b):
    return None if not b else a / b


def _clean(msg: str, roots: dict[str, Path]) -> str:
    """A refusal message with every root's absolute path written as its label (the console names no home path)."""
    for label, root in roots.items():
        forms = {str(Path(root).resolve()), Path(root).resolve().as_posix()}
        if Path(root).is_absolute():
            forms |= {str(Path(root)), Path(root).as_posix()}
        for form in sorted(forms, key=len, reverse=True):
            msg = msg.replace(form, f"<{label}>")
    return msg


# the summaries ------------------------------------------------------------------------------------------------------
def read_summary(path: Path) -> tuple[dict, dict]:
    try:
        raw = Path(path).read_bytes()
        s = json.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, ValueError) as e:
        raise Refused(f"{_rel(path)} cannot be read as JSON ({type(e).__name__})") from None
    if not isinstance(s, dict) or s.get("generated_by") != "analysis/loop_summary.py" or \
            not isinstance(s.get("ops"), list) or not isinstance(s.get("loops"), list):
        raise Refused(f"{_rel(path)} is not an analysis/loop_summary.py summary.json")
    if "exclusion" in s:
        raise Refused(f"{_rel(path)} is a sensitivity summary (loops left out); pass the full summaries")
    return s, {"path": _rel(path), "sha256": _sha_bytes(raw)}


def tables(summaries: list[tuple[dict, dict]]) -> list[dict]:
    """One table per input summary: its ops rows and its mixed-settings flags, as loop_summary wrote them."""
    return [{"path": ident["path"], "sha256": ident["sha256"], "run_ids": list(s.get("run_ids") or []),
             "namespaces": list(s.get("namespaces") or []), "exploratory": bool(s.get("exploratory")),
             "ops": s["ops"], "headroom_mix": s.get("headroom_mix"), "machine_mix": s.get("machine_mix"),
             "joint_hashes": s.get("joint_hashes")} for s, ident in summaries]


def headroom_rows(summaries: list[tuple[dict, dict]]) -> tuple[list[dict], int]:
    """The per-loop headroom rows (``STATISTICS``), each loop once, and the done agent loops without the rule."""
    out: dict[tuple, dict] = {}
    without = set()
    for s, ident in summaries:
        for r in s["loops"]:
            if not r.get("done") or r.get("proposer_kind") not in ls.AGENT_KINDS:
                continue
            key = (r["run_id"], r["loop_id"])
            if r.get("accept_predict_headroom") is None:
                without.add(key)
                continue
            f = r.get("failures") or {}
            valid = int(f.get("valid") or 0)
            row = {**{k: r.get(k) for k in HEADROOM_KEYS}, "valid": valid,
                   "headroom_blocked": int(f.get("headroom_blocked") or 0),
                   "headroom_blocked_would_accept": int(f.get("headroom_blocked_would_accept") or 0)}
            row["headroom_blocked_share_of_valid"] = _div(row["headroom_blocked"], valid)
            row["headroom_blocked_would_accept_share_of_valid"] = _div(row["headroom_blocked_would_accept"], valid)
            if key in out and out[key] != row:
                raise Refused(f"loop {key[0]}/{key[1]} differs between two summaries ({ident['path']})")
            out[key] = row
    return [out[k] for k in sorted(out)], len(without)


# the raw records (--loops-run) --------------------------------------------------------------------------------------
def label_rows_split(run_ids: list[str], raw_root: Path, committed_root: Path) -> tuple[dict, dict]:
    """The base rate by label rows over the runs' done loops (``STATISTICS``), and each loop's valid would-accept count
    by (run_id, loop_id)."""
    for rid in run_ids:
        if not SAFE_ID.match(rid):
            raise Refused(f"{rid!r} is not a run id")
        if not (Path(raw_root) / rid / "loops").is_dir():
            raise Refused(f"no raw loop records for run {rid!r}")
    roots = {"raw-root": Path(raw_root), "committed-root": Path(committed_root)}
    try:
        runs = [ls.load_run(r, raw_root, committed_root) for r in run_ids]
        namespaces = ls.check_pooling(runs, exploratory=False)
    except ls.SummaryRefused as e:
        raise Refused(_clean(str(e), roots)) from None
    groups: dict[tuple, dict] = {}
    would: dict[tuple, int] = {}
    loops = []
    for run in runs:
        for lg in run.loops:
            if not lg.done:
                continue
            loops.append(lg)
            full = int(lg.records[0]["T_rows"])
            valid = [r for r in lg.records if r["a"] > 0 and r["status"] == "valid"]
            would[(run.run_id, lg.loop_id)] = sum(r.get("would_accept") is True for r in valid)
            for r in valid:
                rows = r.get("label_rows")
                cls = "full" if rows is not None and int(rows) == full else "prefix"
                key = (lg.spec["experiment"], lg.keys["setting_id"], lg.keys["variant_id"], lg.n, cls)
                g = groups.setdefault(key, {"experiment": key[0], "setting_id": key[1], "variant_id": key[2],
                                            "proposer_label": lg.label, "proposer_kind": lg.kind,
                                            "arm": lg.spec["arm"], "disclosure": lg.spec.get("disclosure"),
                                            "K": lg.spec.get("K"), "n_val": key[3], "label_rows_class": cls,
                                            "label_rows_values": set(), "loops": set(), "instances": set(),
                                            "valid": 0, "labelled": 0, "improving": 0, "unresolved": 0})
                g["valid"] += 1
                g["loops"].add((run.run_id, lg.loop_id))
                g["instances"].add(lg.spec["instance_id"])
                if rows is not None:
                    g["label_rows_values"].add(int(rows))
                if r.get("label_status") == "unresolved":
                    g["unresolved"] += 1
                elif r.get("label") is not None:
                    g["labelled"] += 1
                    g["improving"] += bool(r["label"])
    rows = []
    for key in sorted(groups):
        g = groups[key]
        rows.append({**{k: v for k, v in g.items() if k not in ("label_rows_values", "loops", "instances")},
                     "label_rows_values": sorted(g["label_rows_values"]), "loops": len(g["loops"]),
                     "instances": len(g["instances"]), "p_label": _div(g["improving"], g["labelled"])})
    files = []
    for run in runs:
        for where, name in RUN_FILES:
            p = (run.committed if where == "committed" else run.raw) / name
            if p.is_file():
                files.append({"path": _rel(p, roots), "sha256": _sha_bytes(p.read_bytes())})
        for lg in sorted(run.loops, key=lambda x: x.loop_id):
            for name in LOOP_FILES:
                p = lg.dir / name
                if p.is_file():
                    files.append({"path": _rel(p, roots), "sha256": _sha_bytes(p.read_bytes())})
    return {"loops_runs": run_ids, "namespaces": namespaces, "done_loops": len(loops), "groups": rows,
            "_files": files}, would


def tabulate(summary_paths: list[Path], *, run_id: str, loops_runs: list[str] | None = None,
             raw_root: Path = ls.RAW_ROOT, committed_root: Path = ls.COMMITTED_ROOT) -> dict:
    if not SAFE_ID.match(run_id):
        raise Refused(f"{run_id!r} is not a run id")
    summaries = [read_summary(Path(p)) for p in summary_paths]
    if len({i["sha256"] for _, i in summaries}) < len(summaries):
        raise Refused("the same summary is given twice")
    hr, without = headroom_rows(summaries)
    label = None
    if loops_runs:
        label, would = label_rows_split(ls.unique_runs(loops_runs), Path(raw_root), Path(committed_root))
        for r in hr:
            w = would.get((r["run_id"], r["loop_id"]))
            if w is not None:
                r["would_accept"] = w
                r["headroom_blocked_would_accept_share_of_would_accept"] = _div(r["headroom_blocked_would_accept"], w)
    exploratory = any(bool(s.get("exploratory")) for s, _ in summaries)
    return {"format": FORMAT, "run_id": run_id, "reading": "R54", "role": "descriptive", "exploratory": exploratory,
            "summaries": tables(summaries), "per_loop_headroom": hr, "agent_loops_without_headroom_rule": without,
            "label_rows": None if label is None else {k: v for k, v in label.items() if not k.startswith("_")},
            "statistics": STATISTICS, "_files": [] if label is None else label["_files"]}


# output ---------------------------------------------------------------------------------------------------------------
def _f(x, d: int = 3) -> str:
    return "—" if x is None else f"{x:.{d}f}"


def _counts(c: dict | None) -> str:
    return ", ".join(f"{k} {v}" for k, v in (c or {}).items()) or "—"


def render(s: dict, command: str) -> str:
    L = [f"# Operational and validity counts: {s['run_id']}", "",
         "Generated by `analysis/m4_ops.py` from committed `analysis/loop_summary.py` summaries (and, where named, the "
         "loops' raw records); do not edit by hand. Descriptive (R54).", ""]
    if s["exploratory"]:
        L += ["**EXPLORATORY: at least one input summary pools namespaces (loop_summary --exploratory).**", ""]
    for t in s["summaries"]:
        L += [f"## `{t['path']}`", "", f"Runs: {', '.join(t['run_ids'])}; namespaces {', '.join(t['namespaces'])}"
              + (" (exploratory)." if t["exploratory"] else "."), "",
              "| scope | experiment | setting | proposer | n | loops (done, trunc.) | failure rate | time-outs | "
              "impure (sampled rate) | label unresolved | headroom (would accept) | headroom loops | sandbox checks | "
              "tier mism. | cut replies (of replies) |",
              "|---|---|---|---|---|---|---|---|---|---:|---|---:|---|---:|---|"]
        for o in t["ops"]:
            L.append(f"| {o.get('scope')} | {o.get('experiment')} | {o.get('setting_id')} | "
                     f"{o.get('proposer_label')} | {o.get('n_val')} | "
                     f"{o.get('loops')} ({o.get('done')}, {o.get('truncated_loops')}) | {_f(o.get('failure_rate'))} | "
                     f"{_f(o.get('timeout_rate'))} | {o.get('impure')} ({_f(o.get('impure_rate_sampled'))} of "
                     f"{o.get('purity_sampled')}) | {o.get('label_unresolved')} | {o.get('headroom_blocked')} "
                     f"({o.get('headroom_blocked_would_accept')}) | {o.get('headroom_rule_loops')} | "
                     f"{_counts(o.get('sandbox_checks'))} | {o.get('tier_mismatches')} | {o.get('cut_replies')}/"
                     f"{o.get('replies')} |")
        for o in t["ops"]:
            if o.get("scope") == "variant" and o.get("failure_kinds"):
                L.append(f"- {o.get('proposer_label')} failure kinds: {_counts(o['failure_kinds'])}")
        hm, mm, jh = t["headroom_mix"] or {}, t["machine_mix"] or {}, t["joint_hashes"] or {}
        L += ["", f"- Headroom rule mixed: {len(hm.get('cells') or [])} cell(s), {len(hm.get('variants') or [])} "
                  f"agent variant(s).",
              f"- Machines: {', '.join(mm.get('machines') or []) or '—'}; variants on more than one "
              f"(machine, factor): {len(mm.get('variants') or [])}.",
              "- Mixed science hashes across the summary's runs: "
              f"{', '.join(jh.get('mixed_science_hash') or []) or 'none'}.", ""]
    L += ["## Predict headroom rule per loop (PREREG.md:571)", "",
          f"Done agent loops that ran with the rule; {s['agent_loops_without_headroom_rule']} done agent loop(s) ran "
          "without it and are not counted.", ""]
    if s["label_rows"] is None:
        L += ["The share of would-accept proposals the rule blocked (PREREG.md:571's statistic, "
              "`headroom_blocked_would_accept_share_of_would_accept`) needs `--loops-run` (raw records) and is not "
              "computed here; the shares below are over valid proposals.", ""]
    L += ["| run | loop | n | share | valid | blocked | blocked, would accept | blocked / valid | "
          "blocked would-accept / valid | would accept | blocked would-accept / would accept |",
          "|---|---|---:|---:|---:|---:|---:|---|---|---:|---|"]
    for r in s["per_loop_headroom"]:
        L.append(f"| {r['run_id']} | {r['loop_id']} | {r['n_val']} | {r['accept_predict_headroom']} | {r['valid']} | "
                 f"{r['headroom_blocked']} | {r['headroom_blocked_would_accept']} | "
                 f"{_f(r['headroom_blocked_share_of_valid'])} | "
                 f"{_f(r['headroom_blocked_would_accept_share_of_valid'])} | {r.get('would_accept', '—')} | "
                 f"{_f(r.get('headroom_blocked_would_accept_share_of_would_accept'))} |")
    L += ["", "## Base rate by label rows (PREREG.md:228, :1187)", ""]
    lr = s["label_rows"]
    if lr is None:
        L.append("- Not computed: no `--loops-run` given (it reads raw records).")
    else:
        L += [f"Runs {', '.join(lr['loops_runs'])} (namespace {', '.join(lr['namespaces'])}), {lr['done_loops']} done "
              "loop(s); valid proposals, index 0 left out.", "",
              "| experiment | setting | proposer | arm | disclosure | K | n | label rows | values | loops | valid | "
              "labelled | improving | unresolved | P(label) |",
              "|---|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---|"]
        for g in lr["groups"]:
            L.append(f"| {g['experiment']} | {g['setting_id']} | {g['proposer_label']} | {g['arm']} | "
                     f"{g['disclosure']} | {g['K']} | "
                     f"{g['n_val']} | {g['label_rows_class']} | "
                     f"{', '.join(map(str, g['label_rows_values'])) or '—'} | {g['loops']} | {g['valid']} | "
                     f"{g['labelled']} | {g['improving']} | {g['unresolved']} | {_f(g['p_label'])} |")
    L += ["", "## What this does not show", "",
          "- Counts and shares only, with no interval: nothing here tests a hypothesis.",
          "- The ops rows are loop_summary's, unchanged; a variant's pooled row mixes machines or factors where "
          "`machine_mix` says so.",
          "- Loops without the headroom rule record no share of their time limit, so how many of their proposals the "
          "rule would have blocked is unknown.",
          "- Prefix and full labels use different δ's, so their base rates are not comparable as one rate.",
          "- The label-rows base rates are per ops group (experiment, setting, variant, n; `loop_summary.group_key`) "
          "and label-rows class, pooled over instances, so they do not line up one to one with "
          "`loop_summary.quality()`'s per-instance P(label).", "",
          f"Command: `{command}`", ""]
    return LF.join(L)


def meta_of(s: dict, *, command: str, started: str, raw_root: Path, committed_root: Path) -> dict:
    prereg = REPO_ROOT / "PREREG.md"
    return {"experiment": "m4-ops", "run_id": s["run_id"], "generated_by": "analysis/m4_ops.py",
            "reading": s["reading"], "role": s["role"], "exploratory": s["exploratory"],
            "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(), "exit_reason": "done",
            "git": ls.git_info(),
            "prereg_sha256": _sha_bytes(prereg.read_bytes()) if prereg.is_file() else None,
            "code_sha256": {"analysis/m4_ops.py": _sha_bytes(Path(__file__).read_bytes())},
            "inputs": [{"path": t["path"], "sha256": t["sha256"]} for t in s["summaries"]] + s["_files"],
            "loop_runs_in_summaries": sorted({r for t in s["summaries"] for r in t["run_ids"]}),
            "loops_runs": None if s["label_rows"] is None else s["label_rows"]["loops_runs"],
            "raw_root": _rel(raw_root) if s["label_rows"] is not None else None,
            "committed_root": _rel(committed_root) if s["label_rows"] is not None else None,
            "packages": {"python": platform.python_version(), "numpy": np.__version__},
            "paid_calls": 0, "cost_usd": 0.0, "containers": 0, "command": command}


def _write(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    path.write_bytes(data)
    return _sha_bytes(data)


def write(s: dict, out: Path, *, command: str, started: str, raw_root: Path, committed_root: Path) -> dict[str, str]:
    out = Path(out)
    if out.exists():
        raise Refused(f"{_rel(out)} exists; a run never writes into an existing folder")
    out.mkdir(parents=True)
    body = ls.committed({k: v for k, v in s.items() if not k.startswith("_")})
    shas = {"summary.json": _write(out / "summary.json", json.dumps(body, indent=1) + LF),
            "summary.md": _write(out / "summary.md", ls.committed(render(body, command)))}
    meta = meta_of(s, command=command, started=started, raw_root=raw_root, committed_root=committed_root)
    shas["meta.json"] = _write(out / "meta.json", json.dumps(ls.committed(meta), indent=1) + LF)
    return shas


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    ap.add_argument("--run-id", required=True, help="this reading's run id")
    ap.add_argument("--summary", action="append", type=Path, required=True,
                    help="an analysis/loop_summary.py summary.json (repeatable)")
    ap.add_argument("--loops-run", action="append", default=None,
                    help="a loop run whose raw records give the label-rows split (repeatable; one namespace)")
    ap.add_argument("--raw-root", type=Path, default=ls.RAW_ROOT)
    ap.add_argument("--committed-root", type=Path, default=ls.COMMITTED_ROOT)
    ap.add_argument("--out", type=Path, default=None, help="a new folder (default results/m4-ops/<run_id>)")
    argv = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    command = _command(argv, {"raw-root": a.raw_root, "committed-root": a.committed_root})
    out = a.out or OUT_ROOT / a.run_id
    try:
        if out.exists():
            raise Refused(f"{_rel(out)} exists; a run never writes into an existing folder")
        s = tabulate(a.summary, run_id=a.run_id, loops_runs=a.loops_run, raw_root=a.raw_root,
                     committed_root=a.committed_root)
        shas = write(s, out, command=command, started=started, raw_root=a.raw_root, committed_root=a.committed_root)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    n_runs = len(s["label_rows"]["loops_runs"]) if s["label_rows"] else 0
    print(f"inputs: {len(s['summaries'])} summaries, {n_runs} raw loop runs")
    for name in OUTPUTS:
        print(f"wrote {_rel(out / name)} sha256 {shas[name]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
