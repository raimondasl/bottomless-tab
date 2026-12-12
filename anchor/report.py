"""R33: the TabICL family-fit anchor's report, combined across both machines (PREREG section 5.1, L308-321).

Criterion 4's quantity, (R_ref - T_anchor) / (T_start - R_ref), per admitted instance on main draw 0, from the lines
``anchor/run_anchor.py`` wrote on each machine. **Descriptive; decides nothing** (PREREG.md:309-310, :320): it admits,
drops or re-references no instance. Two steps, both in the main environment (tabicl and torch are never imported; no
seed, no paid call, no network):

    uv run python anchor/report.py export --run-id <anchor run id> [--run-id <another> ...] --machine n100|h285 \
        --out results/raw/m4-anchor/part-<machine>.jsonl --err results/raw/m4-anchor/export-<machine>.err
    uv run python anchor/report.py combine --run-id m4-anchor-tabicl-20261129 \
        --part results/raw/m4-anchor/part-n100.jsonl=<sha256> --part <copied>/part-h285.jsonl=<sha256> \
        --out results/anchor-tabicl/m4-anchor-tabicl-20261129 --err results/raw/m4-anchor/combine.err

**export** reads ``results/anchor-tabicl/<run_id>/`` (``instances.jsonl``, ``meta.json``, ``sessions.jsonl``) for each
``--run-id`` given (a machine may have run several), and refuses unless every line's instance is one of PREREG's 12
admitted instances (``run_anchor.ADMITTED``), appears once across the run ids, carries the card hash of its
canonical card (``run_anchor.load_instances``), and is on main draw 0 (``run_anchor.NAMESPACE``, ``run_anchor.DRAW``;
PREREG.md:320). It writes one redacted line per instance, sorted, as canonical JSON
with LF: only ``KEEP``, plus ``params`` with ``model_path`` replaced by the checkpoint's sha256 (it is an absolute path
under ``private/``: fit_predict.py:150-155, :214) and ``random_state`` replaced (it is the TabICL seed), plus
``machine`` and ``source_run_id``. ``seed`` is dropped: it is derived from the master seed (run_anchor.py:132, :207).
``ref_source`` and ``ref_entry`` are kept when relative, relativised when absolute under this checkout, and dropped
otherwise. ``environment`` keeps the probe's fields in ``ENV_KEEP`` only. A line that still holds an absolute path
(the privacy screen's patterns, ``analysis.g3_screen.PATH_RES``) or its seed's digits is refused.

**combine** checks each ``--part``'s sha256, then refuses unless every line is on main draw 0, each part is from one
machine and no two parts are from the same machine, the parts' union is exactly the 12 admitted instances, each once,
with their cards' hashes; ``criterion4_quantity`` (which must be ``run_anchor.QUANTITY``, the quantity ``render()``
states), the checkpoint's sha256 and the environment's tabicl and torch versions are equal on every line (the versions
as exact strings), the checkpoint's sha256 is PREREG's (``fit_predict.CHECKPOINT_SHA256``) and the versions pass
``fit_predict.pins_ok`` on every line; and ``run_anchor.criterion4(R_ref, T_anchor, T_start)`` recomputed is within
``RECOMPUTE_TOL`` of the stored value (both undefined, or neither). It writes, into a new ``--out`` folder (an existing
one is refused): ``instances.jsonl`` (sorted, canonical JSON with LF), ``summary.md`` (``run_anchor.render()``
unchanged, followed by a descriptive table with each instance's measured climb type from its card, PREREG section 5.1's
strata, and what that column does not show), ``summary.json`` and ``meta.json``.

The console prints fixed lines only: ``wrote <path>``, ``part sha256: <hex>`` (export), ``instances: <k>`` and
``done``; on a refusal one fixed stderr line and exit 2, the exception's text going to ``--err`` only (the runbook's
pattern, docs/g3-runbook.md:457). Paths written into outputs or printed are relative to this checkout's root; a file
outside it is written and printed as ``<outside the checkout>/<file name>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from analysis import b1_check as b1c
from analysis import g3_screen as gs
from analysis import loop_summary as ls
from analysis import post_freeze as pf
from anchor import fit_predict as fp
from anchor import run_anchor as ra
from bottomless.seeds import REPO_ROOT

GENERATED_BY = "anchor/report.py"
READING = "R33"
MACHINES = ("n100", "h285")
# the fields of run_anchor.finish's line kept by export, as they are
KEEP = ("instance_id", "card_hash", "namespace", "draw", "n_train", "n_private", "metric", "T_anchor", "T_anchor_se",
        "R_ref", "R_ref_se", "T_start", "T_start_se", "headroom", "anchor_minus_ref", "criterion4",
        "criterion4_quantity", "criterion4_undefined", "seed_purpose", "chunk_rows", "train_X_sha256",
        "train_y_sha256", "private_X_sha256", "proba_sha256", "pcache_err_max", "sessions", "probe_max_diff",
        "fit_seconds", "predict_seconds", "cpu_seconds_model_side", "finished_utc", "environment")
REF_KEYS = ("ref_source", "ref_entry")  # kept when relative; relativised or dropped when absolute
ADDED = ("params", "machine", "source_run_id")
DROPPED = ("seed",)  # derived from the master seed (run_anchor.py:132, :207)
REQUIRED = (*KEEP, *ADDED)
ALLOWED = frozenset((*REQUIRED, *REF_KEYS))
# fit_predict.probe's fields kept in ``environment`` (an import error's text, or any field not listed, is dropped)
ENV_KEEP = ("versions", "pin_problems", "platform", "checkpoint", "checkpoint_ok", "tabicl_kwargs_missing",
            "torch_threads", "torch_cuda_build", "ok")
MODEL_PATH = f"<checkpoint sha256 {fp.CHECKPOINT_SHA256}>"  # fit_predict.tabicl_factory checks it before any fit
RANDOM_STATE = "<the TabICL seed: dropped, derived from the master seed (run_anchor.py:132)>"
RECOMPUTE_TOL = 1e-12
OUTSIDE = "<outside the checkout>"
CLIMB = {"two_step": "two-step", "one_step": "one-step"}  # the cards' meta.admission.measured_climb
SHA256 = re.compile(r"^[0-9a-f]{64}$")
REFUSED = "refused: the reason is in the --err file; nothing else was written"
LF = "\n"
_DROP = object()


class ReportError(RuntimeError):
    """A refused input or output: nothing is written."""


# small helpers ------------------------------------------------------------------------------------------------------
def canonical_line(rec: dict) -> bytes:
    """Canonical JSON (keys sorted, separators ',' and ':', UTF-8, no NaN) and one LF."""
    return (json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
            + LF).encode("utf-8")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rel(p: Path | str) -> str:
    """A path as written into outputs or printed: relative to this checkout's root, or
    ``<outside the checkout>/<name>``."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return f"{OUTSIDE}/{Path(p).name}"


def _strings(obj, where: str = "") -> Iterable[tuple[str, str]]:
    """Every key and string value in ``obj``, with the field it sits in."""
    if isinstance(obj, str):
        yield where, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{where}.{k}" if where else str(k)
            yield here, str(k)
            yield from _strings(v, here)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from _strings(v, f"{where}[{i}]")


def absolute(s: str) -> bool:
    """Whether ``s`` holds an absolute path by the privacy screen's patterns (``analysis.g3_screen.PATH_RES``)."""
    return any(r.search(s) for r in gs.PATH_RES)


def _no_paths(rec: dict, what: str) -> None:
    hit = sorted({k for k, s in _strings(rec) if absolute(s)})
    if hit:
        raise ReportError(f"{what}: the fields {hit} hold an absolute path; nothing written")


def _ref_field(v):
    if not isinstance(v, str) or not absolute(v):
        return v
    try:
        return Path(v).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except (ValueError, OSError):
        return _DROP


def on_main_draw0(line: dict) -> bool:
    """Whether a line is on PREREG's scope for criterion 4, main draw 0 (``run_anchor.NAMESPACE``, ``.DRAW``)."""
    d = line.get("draw")
    return (line.get("namespace") == ra.NAMESPACE and isinstance(d, int) and not isinstance(d, bool)
            and d == ra.DRAW)


def _read_json(path: Path, what: str) -> dict:
    if not Path(path).is_file():
        raise ReportError(f"{what}: no {Path(path).name}")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cards() -> dict[str, object]:
    return {i.instance_id: i for i in ra.load_instances(ra.ADMITTED)}


def climb_types(cards: dict | None = None) -> dict[str, str]:
    """Each admitted instance's measured climb type, from its canonical card (PREREG section 5.1, "Strata")."""
    cards = cards or _cards()
    out = {}
    for iid, inst in cards.items():
        c = ((inst.meta or {}).get("admission") or {}).get("measured_climb")
        if c not in CLIMB:
            raise ReportError(f"{iid}: the card's meta.admission.measured_climb is not two_step or one_step")
        out[iid] = CLIMB[c]
    return out


# export -------------------------------------------------------------------------------------------------------------
def redact(line: dict, machine: str, source_run_id: str) -> dict:
    """One line of ``run_anchor.finish`` as export writes it (module docstring)."""
    iid = line.get("instance_id")
    missing = [k for k in (*KEEP, "params") if k not in line]
    if missing:
        raise ReportError(f"{iid}: the line lacks {missing}")
    out = {k: line[k] for k in KEEP}
    env = line["environment"]
    if env is not None and not isinstance(env, dict):
        raise ReportError(f"{iid}: environment is not an object")
    out["environment"] = None if env is None else {k: env[k] for k in ENV_KEEP if k in env}
    params = line["params"]
    if params is not None and not isinstance(params, dict):
        raise ReportError(f"{iid}: params is not an object")
    if params is not None:
        params = dict(params)
        if "model_path" in params:
            params["model_path"] = MODEL_PATH
        if "random_state" in params:
            params["random_state"] = RANDOM_STATE
    out["params"] = params
    for k in REF_KEYS:
        if k in line:
            v = _ref_field(line[k])
            if v is not _DROP:
                out[k] = v
    out["machine"], out["source_run_id"] = machine, source_run_id
    _no_paths(out, f"{iid}")
    seed = line.get("seed")
    if isinstance(seed, int) and not isinstance(seed, bool):
        if re.search(rf"(?<![0-9]){seed}(?![0-9])", canonical_line(out).decode("utf-8")):
            raise ReportError(f"{iid}: the redacted line still holds its seed's digits; nothing written")
    return out


def export_lines(run_ids: Sequence[str], machine: str, root: Path = ra.OUT_ROOT) -> list[dict]:
    """The redacted, sorted lines of one machine's anchor runs (module docstring); refused on any failed check."""
    if machine not in MACHINES:
        raise ReportError(f"--machine must be one of {list(MACHINES)}")
    if not run_ids:
        raise ReportError("no --run-id given")
    if len(set(run_ids)) != len(run_ids):
        raise ReportError("a --run-id is given twice")
    bad = [r for r in run_ids if not b1c.SAFE_ID.match(r)]
    if bad:
        raise ReportError(f"not run ids: {bad}")
    cards = {iid: inst.card_hash() for iid, inst in _cards().items()}
    seen: dict[str, str] = {}
    out = []
    for rid in run_ids:
        d = Path(root) / rid
        if not d.is_dir():
            raise ReportError(f"{rid}: no anchor run folder")
        meta = _read_json(d / "meta.json", rid)
        if meta.get("experiment") != ra.EXPERIMENT or meta.get("run_id") != rid:
            raise ReportError(f"{rid}: meta.json is not this anchor run's (experiment, run_id)")
        if meta.get("prereg_version") != pf.FROZEN_PREREG_SHA256:
            raise ReportError(f"{rid}: meta.json's prereg_version is not the frozen PREREG's")
        if not ra.read_jsonl(d / "sessions.jsonl"):
            raise ReportError(f"{rid}: no session in sessions.jsonl")
        lines = ra.read_jsonl(d / "instances.jsonl")
        if not lines:
            raise ReportError(f"{rid}: no finished instance in instances.jsonl")
        for line in lines:
            iid = line.get("instance_id")
            if iid not in ra.ADMITTED:
                raise ReportError(f"{rid}: {iid!r} is not among PREREG section 5.1's 12 admitted instances")
            if iid in seen:
                raise ReportError(f"{iid} appears twice ({seen[iid]}, {rid})")
            if line.get("card_hash") != cards[iid]:
                raise ReportError(f"{rid}: {iid}'s card_hash is not its canonical card's")
            if not on_main_draw0(line):
                raise ReportError(f"{rid}: {iid}'s line is not on main draw 0 (PREREG.md:320)")
            seen[iid] = rid
            out.append(redact(line, machine, rid))
    return sorted(out, key=lambda r: r["instance_id"])


def export(run_ids: Sequence[str], machine: str, out: Path, root: Path = ra.OUT_ROOT) -> dict:
    """Write the part file; returns its sha256 and the number of instances."""
    out = Path(out)
    if out.exists():
        raise ReportError("--out exists already; nothing written")
    lines = export_lines(run_ids, machine, root)
    data = b"".join(canonical_line(r) for r in lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    fp._write_atomic(out, data)
    return {"path": out, "sha256": sha256_bytes(data), "instances": len(lines)}


# combine ------------------------------------------------------------------------------------------------------------
def _check_part_line(line: dict, what: str) -> None:
    iid = line.get("instance_id") if isinstance(line, dict) else None
    if not isinstance(line, dict):
        raise ReportError(f"{what}: a line is not an object")
    missing = [k for k in REQUIRED if k not in line]
    extra = sorted(set(line) - ALLOWED)
    if missing or extra:
        raise ReportError(f"{what}: {iid}'s line is not an export line (lacks {missing}, holds {extra})")
    params = line["params"]
    if params is not None:
        if not isinstance(params, dict):
            raise ReportError(f"{what}: {iid}'s params is not an object")
        if params.get("model_path", MODEL_PATH) != MODEL_PATH or params.get("random_state",
                                                                            RANDOM_STATE) != RANDOM_STATE:
            raise ReportError(f"{what}: {iid}'s params are not redacted")
    env = line["environment"]
    if env is not None and (not isinstance(env, dict) or set(env) - set(ENV_KEEP)):
        raise ReportError(f"{what}: {iid}'s environment holds fields export does not keep")
    if line["machine"] not in MACHINES or not isinstance(line["source_run_id"], str):
        raise ReportError(f"{what}: {iid}'s machine or source_run_id is not an export's")
    if not on_main_draw0(line):
        raise ReportError(f"{what}: {iid}'s line is not on main draw 0 (PREREG.md:320)")
    _no_paths(line, f"{what}: {iid}")


def parse_part(spec: str) -> tuple[Path, str]:
    """``--part PATH=SHA256``."""
    path, sep, sha = str(spec).rpartition("=")
    sha = sha.strip().lower()
    if not sep or not path or not SHA256.match(sha):
        raise ReportError("a --part is not PATH=SHA256 (64 hex digits)")
    return Path(path), sha


def read_part(path: Path, want: str) -> tuple[list[dict], dict]:
    """One part's lines, after its sha256 is checked, and its entry in meta.json's ``parts``."""
    path = Path(path)
    if not path.is_file():
        raise ReportError(f"no part file {rel(path)}")
    data = path.read_bytes()
    got = sha256_bytes(data)
    if got != want:
        raise ReportError(f"{rel(path)}: its sha256 is not the one given")
    lines = [json.loads(x) for x in data.decode("utf-8").split(LF) if x.strip()]
    if not lines:
        raise ReportError(f"{rel(path)}: no line")
    for line in lines:
        _check_part_line(line, rel(path))
    machines = sorted({x["machine"] for x in lines})
    if len(machines) != 1:
        raise ReportError(f"{rel(path)}: lines from several machines {machines}")
    entry = {"machine": machines[0], "source_run_id": sorted({x["source_run_id"] for x in lines}),
             "path": rel(path), "sha256": got, "instances": sorted(x["instance_id"] for x in lines)}
    return lines, entry


def _single(lines: list[dict], get, what: str):
    vals = {json.dumps(get(x), sort_keys=True) for x in lines}
    if len(vals) != 1:
        raise ReportError(f"{what} differs between the lines")
    return get(lines[0])


def _recompute(line: dict) -> None:
    iid, stored = line["instance_id"], line["criterion4"]
    again = ra.criterion4(line["R_ref"], line["T_anchor"], line["T_start"])
    if again is None or stored is None:
        if again is not stored:
            raise ReportError(f"{iid}: criterion4 recomputed is {'undefined' if again is None else 'defined'}, "
                              f"stored {'undefined' if stored is None else 'defined'}")
        return
    if isinstance(stored, bool) or not isinstance(stored, (int, float)) or not abs(stored - again) <= RECOMPUTE_TOL:
        raise ReportError(f"{iid}: criterion4 recomputed differs from the stored value by more than {RECOMPUTE_TOL}")


def check_union(lines: list[dict], cards: dict) -> None:
    ids = [x["instance_id"] for x in lines]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    extra = sorted(set(ids) - set(ra.ADMITTED))
    missing = sorted(set(ra.ADMITTED) - set(ids))
    if dup or extra or missing:
        raise ReportError(f"the parts are not the 12 admitted instances once each (twice: {dup}; not admitted: "
                          f"{extra}; missing: {missing})")
    wrong = sorted(x["instance_id"] for x in lines if x["card_hash"] != cards[x["instance_id"]].card_hash())
    if wrong:
        raise ReportError(f"card_hash is not the canonical card's for {wrong}")


def _env(x: dict) -> dict:
    return x["environment"] or {}


CLIMB_LIMITS = (
    "No test, interval or pooled value is computed, within a stratum or between the strata: one anchor, one draw "
    "per instance, and 7 two-step and 5 one-step instances.",
    "The strata are the cards' measured climb types (PREREG section 5.1); pool-009 was admitted in a one-step slot by "
    "design intent and is measured two-step.",
    "The machine column says where each instance was fitted; the anchor's pins and checkpoint are checked equal "
    "across the machines, but their hardware differs.",
    "Nothing here admits, drops, re-stratifies or re-references an instance.",
)
NOT_SHOWN = (
    "One pretrained model at its package defaults on one draw per instance; another anchor, setting or draw could "
    "differ.",
    "The quantity has no interval: T_anchor's Monte Carlo SE is given, and R_ref's and T_start's are in the lines; "
    "they are not paired.",
    "It decides nothing: no instance is admitted, dropped or re-referenced on it (PREREG section 5.1).",
    *CLIMB_LIMITS[:2],
)
SUMMARY_FIELDS = ("T_anchor", "T_anchor_se", "R_ref", "R_ref_se", "T_start", "T_start_se", "headroom",
                  "anchor_minus_ref", "criterion4", "criterion4_undefined")


def render_combined(run_id: str, lines: list[dict], meta: dict, climb: dict[str, str]) -> str:
    """``run_anchor.render()`` unchanged, followed by the climb-type table (descriptive) and its limits."""
    parts = ", ".join(f"{p['machine']} ({len(p['instances'])} instances)" for p in meta["parts"])
    n2 = sum(1 for x in lines if climb[x["instance_id"]] == "two-step")
    L = ["", "## Measured climb type (descriptive)", "",
         f"Combined by `{GENERATED_BY} combine` from {len(meta['parts'])} parts: {parts}. The table above is "
         "`anchor/run_anchor.py`'s render() of the combined lines, unchanged. Below, the same quantity beside each "
         "instance's measured climb type, PREREG section 5.1's analysis strata (the canonical card's "
         "`meta.admission.measured_climb`: a task is two-step if no single family's best member closes more than 0.8 "
         f"of the headroom): {n2} two-step and {len(lines) - n2} one-step instances. **Descriptive; decides "
         "nothing.**", "",
         "| instance | measured climb type | machine | criterion 4's quantity |", "|---|---|---|---:|"]
    for x in sorted(lines, key=lambda r: r["instance_id"]):
        q = "undefined" if x["criterion4"] is None else f"{x['criterion4']:+.3f}"
        L.append(f"| {x['instance_id']} | {climb[x['instance_id']]} | {x['machine']} | {q} |")
    L += ["", "### What the climb-type column does not show", "",
          *[f"- {s}" for s in CLIMB_LIMITS], ""]
    return ra.render(run_id, lines, meta) + LF.join(L)


def build(run_id: str, parts: Sequence[tuple[Path, str]], command: str = "") -> dict[str, bytes | dict]:
    """Every check of combine, then the output files' bytes (``instances.jsonl``, ``summary.md``, ``summary.json``,
    ``meta.json``); nothing is written."""
    started = datetime.now(timezone.utc).isoformat()
    if not b1c.SAFE_ID.match(str(run_id)):
        raise ReportError("--run-id is not a run id")
    if not parts:
        raise ReportError("no --part given")
    cards = _cards()
    lines, entries, returned = [], [], []
    for path, want in parts:
        got, entry = read_part(path, want)
        lines += got
        entries.append(entry)
        envs = sorted({json.dumps(x["environment"], sort_keys=True) for x in got})
        returned.append({"machine": entry["machine"], "environments": [json.loads(s) for s in envs]})
    check_union(lines, cards)
    machines = [e["machine"] for e in entries]
    if len(set(machines)) != len(machines):
        raise ReportError(f"two parts are from the same machine ({machines})")
    quantity = _single(lines, lambda x: x["criterion4_quantity"], "criterion4_quantity")
    if quantity != ra.QUANTITY:
        raise ReportError("criterion4_quantity is not run_anchor.QUANTITY, the quantity render() states")
    checkpoint = _single(lines, lambda x: _env(x).get("checkpoint"), "the checkpoint's sha256")
    versions = {k: _single(lines, lambda x, k=k: (_env(x).get("versions") or {}).get(k), f"environment's {k} version")
                for k in ("tabicl", "torch")}
    for x in lines:
        if _env(x).get("checkpoint") != fp.CHECKPOINT_SHA256:
            raise ReportError(f"{x['instance_id']}: the environment's checkpoint sha256 is not PREREG's "
                              "(fit_predict.CHECKPOINT_SHA256)")
        why = fp.pins_ok(_env(x).get("versions") or {})
        if why:
            raise ReportError(f"{x['instance_id']}: the environment's versions are not PREREG's pins: {why}")
        _recompute(x)
    lines = sorted(lines, key=lambda r: r["instance_id"])
    climb = climb_types(cards)
    prereg = REPO_ROOT / "PREREG.md"
    card_inputs = [{"path": rel(REPO_ROOT / "instances" / f"{i}.json"),
                    "sha256": fp.sha256_file(REPO_ROOT / "instances" / f"{i}.json")} for i in sorted(ra.ADMITTED)]
    meta = {"experiment": ra.EXPERIMENT, "run_id": run_id, "generated_by": GENERATED_BY, "reading": READING,
            "role": "descriptive", "descriptive": True, "exploratory": False, "decides_nothing": True,
            "prereg": "PREREG section 5.1, 'Admission criterion 4 is not enforced' and 'The anchor is TabICL' "
                      "(PREREG.md:308-321)",
            "prereg_version": pf.FROZEN_PREREG_SHA256, "prereg_sha256": fp.sha256_file(prereg),
            "git": ls.git_info(), "parts": entries,
            "inputs": [{"path": e["path"], "sha256": e["sha256"]} for e in entries] + card_inputs,
            "instances": [{"instance_id": i, "card_hash": cards[i].card_hash()} for i in sorted(ra.ADMITTED)],
            "instances_finished": len(lines), "namespace": ra.NAMESPACE, "draw": ra.DRAW, "n_val": None,
            "n_val_note": "the anchor has no n (PREREG 5.1)", "arm": ra.EXPERIMENT,
            "criterion4_quantity": quantity, "criterion4_recompute_tol": RECOMPUTE_TOL,
            "checkpoint_sha256": checkpoint, "environment_versions": versions,
            "model_requested": {"tabicl": fp.TABICL_VERSION, "torch": fp.TORCH_VERSION,
                                "huggingface-hub": fp.HF_HUB_VERSION, "checkpoint": fp.CHECKPOINT_NAME,
                                "checkpoint_repo": fp.CHECKPOINT_REPO, "checkpoint_revision": fp.CHECKPOINT_REVISION,
                                "checkpoint_sha256": fp.CHECKPOINT_SHA256},
            "model_returned": returned,
            "model_returned_note": "per part, the distinct environment probes its lines carry (as export keeps them)",
            "cpu_seconds_model_side_finished": round(sum(x["cpu_seconds_model_side"] for x in lines), 1),
            "redaction": {"kept": list(KEEP), "dropped": list(DROPPED), "environment_kept": list(ENV_KEEP),
                          "params": {"model_path": MODEL_PATH, "random_state": RANDOM_STATE},
                          "ref_fields": "kept when relative, relativised when absolute under the checkout, else "
                                        "dropped"},
            "climb_type_source": "instances/<id>.json, meta.admission.measured_climb (PREREG section 5.1, 'Strata')",
            "reasoning_effort": None, "docker_image": None, "host_only": True, "K": None, "history_window": None,
            "precision": None, "paid_calls": 0, "tokens": 0, "cost_usd": 0.0,
            "packages_main_env": {"python": platform.python_version(),
                                  **{p: version(p) for p in ("numpy", "scipy", "scikit-learn")}},
            "raw_log": [e["path"] for e in entries], "exit_reason": "done", "command": command,
            "started_utc": started}
    rows = [{"instance_id": x["instance_id"], "climb_type": climb[x["instance_id"]], "machine": x["machine"],
             **{k: x[k] for k in SUMMARY_FIELDS}} for x in lines]
    summary = {"reading": READING, "run_id": run_id, "role": "descriptive", "descriptive": True,
               "exploratory": False, "decides_nothing": True, "prereg": meta["prereg"],
               "criterion4_quantity": quantity,
               "statistics": {
                   "criterion4": f"{ra.QUANTITY}, per admitted instance on main draw 0 (PREREG section 5.1); "
                                 "undefined where the headroom T_start - R_ref is not positive",
                   "climb_type": "each instance's measured climb type from its canonical card, shown beside it "
                                 "(PREREG section 5.1, 'Strata'); nothing is pooled or tested"},
               "strata": {s: sorted(i for i in ra.ADMITTED if climb[i] == s) for s in ("two-step", "one-step")},
               "instances": rows, "what_this_does_not_show": list(NOT_SHOWN)}
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return {"instances.jsonl": b"".join(canonical_line(x) for x in lines),
            "summary.md": render_combined(run_id, lines, meta, climb).encode("utf-8"),
            "summary.json": (json.dumps(summary, indent=1, ensure_ascii=False, allow_nan=False) + LF).encode("utf-8"),
            "meta.json": (json.dumps(meta, indent=1, ensure_ascii=False, allow_nan=False) + LF).encode("utf-8"),
            "_meta": meta}


OUT_FILES = ("instances.jsonl", "summary.md", "summary.json", "meta.json")


def combine(run_id: str, parts: Sequence[tuple[Path, str]], out: Path, command: str = "") -> dict:
    """Check, then write the four files into a new ``out`` folder; returns their paths and the instances' count."""
    out = Path(out)
    if out.exists():
        raise ReportError("--out exists already; nothing written")
    files = build(run_id, parts, command)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.mkdir()
    for name in OUT_FILES:
        fp._write_atomic(out / name, files[name])
    return {"files": [out / n for n in OUT_FILES], "instances": files["_meta"]["instances_finished"],
            "instances_sha256": sha256_bytes(files["instances.jsonl"])}


# command line -------------------------------------------------------------------------------------------------------
def _note(err: Path, e: BaseException) -> None:
    try:
        Path(err).parent.mkdir(parents=True, exist_ok=True)
        with open(err, "a", encoding="utf-8", newline=LF) as f:
            f.write(f"{type(e).__name__}: {e}{LF}")
    except BaseException:  # noqa: BLE001 - nothing of a failure may print
        pass


def combine_command(run_id: str, parts: Sequence[tuple[Path, str]], out: Path, err: Path) -> str:
    """The command as recorded in meta.json: every path relative to the checkout (``rel``)."""
    return " ".join(["uv run python anchor/report.py combine --run-id", run_id,
                     *[f"--part {rel(p)}={s}" for p, s in parts], "--out", rel(out), "--err", rel(err)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="one machine's redacted part file")
    e.add_argument("--run-id", action="append", required=True, help="an anchor run id (repeatable)")
    e.add_argument("--machine", required=True, choices=MACHINES)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--err", type=Path, required=True)
    e.add_argument("--anchor-root", type=Path, default=ra.OUT_ROOT, help="default: results/anchor-tabicl")
    c = sub.add_parser("combine", help="both machines' parts into the report")
    c.add_argument("--run-id", required=True)
    c.add_argument("--part", action="append", required=True, help="PATH=SHA256 (repeatable)")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--err", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "export":
            r = export(a.run_id, a.machine, a.out, a.anchor_root)
            lines = [f"wrote {rel(r['path'])}", f"part sha256: {r['sha256']}", f"instances: {r['instances']}"]
        else:
            parts = [parse_part(p) for p in a.part]
            r = combine(a.run_id, parts, a.out, combine_command(a.run_id, parts, a.out, a.err))
            lines = [*[f"wrote {rel(f)}" for f in r["files"]], f"instances.jsonl sha256: {r['instances_sha256']}",
                     f"instances: {r['instances']}"]
    except Exception as ex:  # noqa: BLE001 - the text goes to --err only
        _note(a.err, ex)
        print(REFUSED, file=sys.stderr)
        return 2
    sys.stdout.write("".join(x + LF for x in [*lines, "done"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
