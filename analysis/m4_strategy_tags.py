"""The strategy tags' shares (PREREG section 6.4, exploratory): option A, the researcher's choice of 2026-12-04.

    uv run python -m analysis.m4_strategy_tags read --run-id m4-strategy-tags-YYYYMMDD --manifest <pack manifest>
        [--manifest <pack manifest> ...] [--accepted-file <file> ...] [--tag-run m2-strategy-tag] [--out <folder>]
    uv run python -m analysis.m4_strategy_tags extract-accepted --manifest <pack manifest> --out <file>

**What option A reads** (``READING``, verbatim from the decisions entry recorded before first use): for each source run
the tagger tagged (the luna F1 grid, ``m2-f1-grid``, and the family-disclosing prompt's loops, ``m2-d2``), the share
of each of the twelve primary tags among all tagged attempts, and among the accepted edits. Descriptive only: no
interval and no test, outside Holm and BH.

**The attempts.** A source run's attempts are the ones its tagger pack lists (``analysis/strategy_tag.py``, ``pack``):
every attempt with extracted code, valid or failed. The pack's manifest is read for its loop ids, attempt numbers, n
and its count of reply failures left out; its sha256 must be the one the tag run's ``meta.json`` records for that
source run, so these are the packs that were tagged. Each listed attempt must have a unit in the tag run's
``units.jsonl`` (else refused). A unit whose reply parsed has one primary tag, 1-12; a unit whose reply did not parse
has none and is counted apart. Shares are over the attempts whose reply parsed.

**The accepted edits** are the records with ``a > 0`` and ``accepted``, up to the read at K = 100
(``loop_summary.upto``), as ``analysis/loop_summary.py`` counts them (Table 2's edits). They come from the source run's
raw loop records where this machine holds them (``runner.Roots().raw / <run> / loops / <loop id>``), or from an
``--accepted-file`` that ``extract-accepted`` wrote on the machine that does. Every accepted edit must be an attempt
the pack lists (an accepted edit has code). For a source run with neither, the accepted-edit shares are not computed
and the summary says so. Each loop's count is checked against a committed loops file (``n_accepted`` at the K = 100
read, R23's ``read_counts``): ``results/loops/m2-f1-grid/loops.jsonl`` for the luna grid, and for D2 the 40 lines of
``results/m4-estimands/m4-estimands-20261129/d2/loops.jsonl``. A manifest must be given for every source run the tag
run tagged, so no summary is partial in its runs.

**extract-accepted** reads the raw records of the loops a pack lists and writes, per loop, the accepted attempt numbers
up to the read at K = 100, with the pack manifest's sha256: accept flags only, no score, label, diff or tag. It prints
counts and the file's sha256.

**What is printed:** counts, paths relative to the repository and sha256s. Never a tag, a tag count or share, an
accept flag, a score or a label; the shares are written to the output files only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from analysis import loop_summary as ls
from analysis import m4_fpr_slow as fs
from analysis import strategy_tag as st
from gates import common
from harness import records, runner

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "m4-strategy-tags"
FORMAT = "bottomless-m4-strategy-tags-v1"
ROLE = "exploratory, descriptive (PREREG section 6.4; no interval, no test; not in Holm or BH)"
READING_SOURCE = "results/decisions.md, 2026-12-04 (late): the strategy tags' shares, option A, recorded before first use"
READING = ("For each source run the tagger tagged (the luna F1 grid, m2-f1-grid, and the family-disclosing prompt's "
           "loops, m2-d2), the share of each of the twelve primary tags among all tagged attempts whose reply parsed, "
           "and among the accepted edits whose reply parsed (records with a > 0 and accepted, up to the read at "
           "K = 100, as analysis/loop_summary.py counts them). Descriptive only: no interval and no test.")
TAG_RUN = "m2-strategy-tag"
K_READ = 100
GRID = "m2-f1-grid"
GRID_LOOPS = REPO_ROOT / "results" / "loops" / GRID / "loops.jsonl"
D2 = "m2-d2"
# D2's committed per-loop lines (the 40 loops, each with its K = 100 read; window 1, R30's input, commit 2cab00d)
D2_LOOPS = REPO_ROOT / "results" / "m4-estimands" / "m4-estimands-20261129" / "d2" / "loops.jsonl"
OUT_ROOT = REPO_ROOT / "results" / "m4-strategy-tags"
PREREG_PATH = REPO_ROOT / "PREREG.md"
ACCEPTED_FORMAT = "bottomless-m4-accepted-attempts-v1"
LF = "\n"
OUTPUTS = ("summary.json", "summary.md", "meta.json")
DOES_NOT_SHOW = (
    "whether a tag is right for any one attempt: the tagger is Claude Haiku 5.5, and the researcher's spot-read of "
    "500 attempts is its only check",
    "which strategies truly improve the model: the shares carry no true gain or label",
    "a test or interval: the shares are descriptive",
)


class Refused(ValueError):
    """The inputs cannot be read as the fixed statistic."""


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _rel(p: Path) -> str:
    return fs._rel(p)


def read_manifest(path: Path) -> tuple[dict, str]:
    try:
        raw = Path(path).read_bytes()
        m = json.loads(raw.decode("utf-8"))
        loops = m["loops"]
        src = str(m["source_run"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused(f"{Path(path).name}: not a readable pack manifest ({type(e).__name__})") from None
    if not isinstance(loops, list) or not loops:
        raise Refused(f"{Path(path).name}: the manifest lists no loop")
    seen = set()
    for e in loops:
        try:
            lid, atts, rf, n = str(e["loop_id"]), [int(a) for a in e["attempts"]], int(e["reply_failures"]), int(e["n_val"])
        except (KeyError, TypeError, ValueError):
            raise Refused(f"{src}: a manifest loop entry lacks loop_id, attempts, reply_failures or n_val") from None
        if lid in seen or any(a <= 0 for a in atts) or len(set(atts)) != len(atts) or rf < 0 or n <= 0:
            raise Refused(f"{src}: manifest entry {lid} is not a pack entry (repeated id, attempt <= 0, repeats)")
        seen.add(lid)
    return m, _sha(raw)


def tagged_identity(tag_root: Path, tag_run: str) -> dict:
    """The manifest sha256 the tag run recorded for each source run (its meta.json's params.packs)."""
    meta = common._read_json(Path(tag_root) / tag_run / "meta.json")
    if meta is None:
        raise Refused(f"{tag_run}: no strategy tagging run of that id here")
    packs = (meta.get("params") or {}).get("packs") or []
    out = {str(p["source_run"]): str(p["manifest_sha256"]) for p in packs}
    if len(out) != len(packs):
        raise Refused(f"{tag_run}: its meta.json lists a source run twice")
    return out


def accepted_from_records(recs: list[dict], K: int = K_READ) -> list[int]:
    """loop_summary's accepted edits: a > 0 and accepted, among the attempts made by the read at K."""
    try:
        recs = sorted(recs, key=lambda r: int(r["a"]))
        return [int(r["a"]) for r in ls.upto(recs, K) if int(r["a"]) > 0 and r["accepted"] is True]
    except (KeyError, TypeError, ValueError, IndexError):
        raise Refused("a loop's records lack a, k or accepted") from None


def raw_accepted(raw_root: Path, source_run: str, loop_ids: list[str], K: int = K_READ) -> dict[str, list[int]] | None:
    """The accepted attempts of every listed loop from this machine's raw records, or None if the run's loop folder
    is not here at all. A run whose folder is here but lacks a listed loop is refused."""
    base = Path(raw_root) / source_run / "loops"
    if not base.is_dir():
        return None
    out = {}
    for lid in loop_ids:
        p = base / lid / "proposals.jsonl"
        if not p.is_file():
            raise Refused(f"{source_run}: loop {lid} has no raw proposals.jsonl here")
        try:
            recs = records.read_jsonl(p)
        except records.RecordsDamaged:
            raise Refused(f"{source_run}: loop {lid}'s raw proposals.jsonl is damaged") from None
        out[lid] = accepted_from_records(recs, K)
    return out


def read_accepted_file(path: Path) -> tuple[dict, str]:
    try:
        raw = Path(path).read_bytes()
        d = json.loads(raw.decode("utf-8"))
        ok = d["format"] == ACCEPTED_FORMAT and isinstance(d["loops"], dict) and int(d["K"]) == K_READ
        loops = {str(k): [int(a) for a in v] for k, v in d["loops"].items()}
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused(f"{Path(path).name}: not an accepted-attempts file ({type(e).__name__})") from None
    if not ok:
        raise Refused(f"{Path(path).name}: not an accepted-attempts file of K = {K_READ}")
    d["loops"] = loops
    return d, _sha(raw)


def grid_counts(path: Path = GRID_LOOPS, K: int = K_READ) -> dict[str, int]:
    """n_accepted at the K = 100 read per grid loop, from the committed loops.jsonl, as R23 reads it."""
    lines = fs.select(fs.parse_lines(Path(path).read_bytes()))
    out = {}
    for line in lines:
        counts, why = fs.read_counts(line, K)
        if why is not None:
            raise Refused(f"grid loop {line['loop_id']}: its K = {K} read cannot be counted ({why})")
        out[str(line["loop_id"])] = int(counts["accepted"])
    return out


def committed_counts(path: Path, source_run: str, K: int = K_READ) -> dict[str, int]:
    """n_accepted at the K = 100 read per loop, from a committed loops file whose lines are all of ``source_run``."""
    try:
        lines = fs.parse_lines(Path(path).read_bytes())
    except OSError as e:
        raise Refused(f"{source_run}: its committed loops file cannot be read ({type(e).__name__})") from None
    out = {}
    for line in lines:
        if line.get("run_id") != source_run:
            raise Refused(f"{source_run}: its committed loops file holds a line of another run")
        counts, why = fs.read_counts(line, K)
        if why is not None:
            raise Refused(f"{source_run} loop {line.get('loop_id')}: its K = {K} read cannot be counted ({why})")
        lid = str(line["loop_id"])
        if lid in out:
            raise Refused(f"{source_run}: loop {lid} is on two lines of its committed loops file")
        out[lid] = int(counts["accepted"])
    return out


def shares(counter: Counter, total: int) -> dict:
    return {"counts": {str(t): int(counter.get(t, 0)) for t in range(1, len(st.TAGS) + 1)},
            "shares": {str(t): (counter.get(t, 0) / total if total else None) for t in range(1, len(st.TAGS) + 1)}}


def run_block(man: dict, units: dict, accepted: dict | None, accepted_source: str | None,
              check_counts: dict | None) -> dict:
    src = str(man["source_run"])
    tagged, prim, prim_acc = 0, Counter(), Counter()
    parse_fail = acc_edits = acc_parse_fail = 0
    by_n = Counter()
    for e in man["loops"]:
        lid, atts = str(e["loop_id"]), [int(a) for a in e["attempts"]]
        by_n[int(e["n_val"])] += 1
        prims = {}
        for a in atts:
            u = units.get(f"t/{src}/{lid}/a{a:04d}")
            if u is None:
                raise Refused(f"{src}: attempt {a} of loop {lid} has no unit in the tag run")
            tagged += 1
            if u.get("parse") == "ok":
                p = u.get("primary")
                if not isinstance(p, int) or isinstance(p, bool) or not 1 <= p <= len(st.TAGS):
                    raise Refused(f"{src}: a parsed unit of loop {lid} has no primary tag in 1-{len(st.TAGS)}")
                prim[p] += 1
                prims[a] = p
            else:
                parse_fail += 1
                prims[a] = None
        if accepted is not None:
            if lid not in accepted:
                raise Refused(f"{src}: loop {lid} has no accepted list")
            acc = accepted[lid]
            if len(set(acc)) != len(acc) or any(a not in prims for a in acc):
                raise Refused(f"{src}: loop {lid} has an accepted edit that the pack does not list")
            if check_counts is not None and check_counts.get(lid) != len(acc):
                raise Refused(f"{src}: loop {lid}'s accepted count differs from the committed loops.jsonl")
            for a in acc:
                acc_edits += 1
                if prims[a] is None:
                    acc_parse_fail += 1
                else:
                    prim_acc[prims[a]] += 1
    if accepted is not None and set(accepted) != {str(e["loop_id"]) for e in man["loops"]}:
        raise Refused(f"{src}: the accepted lists name other loops than the pack")
    if check_counts is not None and set(check_counts) != {str(e["loop_id"]) for e in man["loops"]}:
        raise Refused(f"{src}: the committed loops.jsonl lists other loops than the pack")
    parsed = tagged - parse_fail
    out = {"source_run": src, "loops": len(man["loops"]), "loops_by_n": {str(k): v for k, v in sorted(by_n.items())},
           "attempts_tagged": tagged, "parsed": parsed, "parse_failures": parse_fail,
           "reply_failures_left_out": sum(int(e["reply_failures"]) for e in man["loops"]),
           "all_attempts": shares(prim, parsed), "accepted_source": accepted_source}
    if accepted is None:
        out["accepted"] = None
    else:
        acc_parsed = acc_edits - acc_parse_fail
        out["accepted"] = {"edits": acc_edits, "parsed": acc_parsed, "parse_failures": acc_parse_fail,
                           "cross_checked_with_loops_jsonl": check_counts is not None, **shares(prim_acc, acc_parsed)}
    return out


def render(summary: dict, meta: dict) -> str:
    out = [f"# Strategy tags' shares: {meta['run_id']}", "",
           f"Generated by `analysis/m4_strategy_tags.py` (`{meta['command']}`); do not edit by hand. Role: {ROLE}.", "",
           f"The reading ({READING_SOURCE}): {READING}", "", "Tags: " + "; ".join(f"{i}. {t}" for i, t in
                                                                                  enumerate(st.TAGS, 1)) + ".", ""]
    for b in summary["runs"]:
        a = b["accepted"]
        out += [f"## {b['source_run']}", "",
                f"- Loops {b['loops']} (by n: {', '.join(f'{k}: {v}' for k, v in b['loops_by_n'].items())}); attempts "
                f"tagged {b['attempts_tagged']:,}, of which {b['parse_failures']} did not parse; reply failures left "
                f"out {b['reply_failures_left_out']:,}.",
                "- Accepted edits: " + ("not computed on this machine (no loop records and no accepted file)"
                                        if a is None else f"{a['edits']:,} ({a['parse_failures']} did not parse), "
                                        f"from {b['accepted_source']}"), "",
                "| primary tag | all attempts (n) | share | accepted edits (n) | share |", "|---|---:|---:|---:|---:|"]
        for t in range(1, len(st.TAGS) + 1):
            k = str(t)
            aa = b["all_attempts"]
            cell = "– | –" if a is None else f"{a['counts'][k]:,} | {a['shares'][k]:.4f}" if a["shares"][k] is not None \
                else f"{a['counts'][k]:,} | –"
            out.append(f"| {t}. {st.TAGS[t - 1]} | {aa['counts'][k]:,} | {aa['shares'][k]:.4f} | {cell} |")
        out.append("")
    out += ["## What it does not show", ""] + [f"- {x}." for x in DOES_NOT_SHOW]
    return LF.join(out) + LF


def _write(out: Path, sj: bytes, md: bytes, mj: bytes) -> list:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, b in zip(OUTPUTS, (sj, md, mj)):
        (out / name).write_bytes(b)
        written.append((_rel(out / name), _sha(b)))
    return written


def read(run_id: str, manifests: list[Path], *, accepted_files: list[Path] = (), tag_run: str = TAG_RUN,
         tag_root: Path = st.TAG_RAW, raw_root: Path | None = None, grid_loops: Path = GRID_LOOPS,
         d2_loops: Path = D2_LOOPS, out: Path | None = None, argv: list[str] | None = None) -> dict:
    started, cpu0 = datetime.now(timezone.utc).isoformat(), time.process_time()
    if not isinstance(run_id, str) or not fs.SAFE_ID.match(run_id):
        raise Refused("the run id is not a safe id ([A-Za-z0-9][A-Za-z0-9._-]{0,80})")
    out = Path(out) if out is not None else OUT_ROOT / run_id
    if any((out / f).exists() for f in OUTPUTS):
        raise Refused("the out folder already holds an output; choose a new run id or --out")
    raw_root = Path(raw_root) if raw_root is not None else Path(runner.Roots().raw)
    tagged = tagged_identity(tag_root, tag_run)
    units = common.read_units(Path(tag_root) / tag_run)
    acc_files = {}
    for f in accepted_files:
        d, sha = read_accepted_file(f)
        if str(d.get("source_run")) in acc_files:
            raise Refused("two accepted files for one source run")
        acc_files[str(d["source_run"])] = (d, sha, f)
    blocks, inputs, seen = [], [], set()
    for mp in manifests:
        man, msha = read_manifest(mp)
        src = str(man["source_run"])
        if src in seen:
            raise Refused(f"{src}: two manifests for one source run")
        seen.add(src)
        if tagged.get(src) != msha:
            raise Refused(f"{src}: this manifest is not the one tag run {tag_run} tagged")
        inputs.append({"role": "pack manifest", "source_run": src, "name": Path(mp).name, "sha256": msha})
        lids = [str(e["loop_id"]) for e in man["loops"]]
        accepted, source, check = raw_accepted(raw_root, src, lids), None, None
        if accepted is not None:
            source = "this machine's raw loop records"
            if src in acc_files:
                raise Refused(f"{src}: raw records are here, so no accepted file is read for it")
        elif src in acc_files:
            d, asha, f = acc_files[src]
            if d.get("manifest_sha256") != msha:
                raise Refused(f"{src}: the accepted file was made from another pack manifest")
            accepted, source = d["loops"], f"accepted file {Path(f).name} (sha256 {asha})"
            inputs.append({"role": "accepted file", "source_run": src, "name": Path(f).name, "sha256": asha})
        if accepted is not None and src in (GRID, D2):
            cpath = grid_loops if src == GRID else d2_loops
            check = grid_counts(cpath) if src == GRID else committed_counts(cpath, src)
            inputs.append({"role": "committed loops.jsonl (cross-check)", "source_run": src, "path": _rel(cpath),
                           "sha256": _sha(Path(cpath).read_bytes()),
                           "committed_unchanged": fs._committed_unchanged(cpath)})
        blocks.append(run_block(man, units, accepted, source, check))
    untagged = sorted(set(tagged) - seen)
    if untagged:
        raise Refused(f"no manifest given for the tagged source runs {untagged}")
    unused = sorted(set(acc_files) - seen)
    if unused:
        raise Refused(f"accepted files for runs with no manifest given: {unused}")
    summary = {"format": FORMAT, "experiment": EXPERIMENT, "run_id": run_id, "role": ROLE, "exploratory": True,
               "reading": READING, "reading_source": READING_SOURCE, "tags": list(st.TAGS), "tag_run": tag_run,
               "K": K_READ, "runs": sorted(blocks, key=lambda b: b["source_run"]), "does_not_show": list(DOES_NOT_SHOW)}
    command = (f"uv run python -m analysis.m4_strategy_tags read --run-id {run_id} "
               + " ".join(f"--manifest {_rel(Path(m))}" for m in manifests)
               + "".join(f" --accepted-file {_rel(Path(f))}" for f in accepted_files)
               + ("" if tag_run == TAG_RUN else f" --tag-run {tag_run}")
               + ("" if out.resolve() == (OUT_ROOT / run_id).resolve() else f" --out {_rel(out)}"))
    meta = {"experiment": EXPERIMENT, "run_id": run_id, "format": FORMAT, "generated_by": "analysis/m4_strategy_tags.py",
            "role": ROLE, "exploratory": True, "git": fs.git_record(),
            "prereg": {"path": "PREREG.md", "sha256": _sha(PREREG_PATH.read_bytes())},
            "code_sha256": {p: _sha((REPO_ROOT / p).read_bytes()) for p in
                            ("analysis/m4_strategy_tags.py", "analysis/strategy_tag.py")},
            "command": command, "argv": None if argv is None else fs.typed_args(argv, tuple(manifests) + tuple(accepted_files)),
            "packages": fs._packages(), "inputs": inputs,
            "tag_run": {"run_id": tag_run, "root": _rel(Path(tag_root)), "units": len(units),
                        "units_sha256": _sha((Path(tag_root) / tag_run / "units.jsonl").read_bytes())},
            "out": _rel(out), "started_utc": started}
    sj = (json.dumps(ls.clean(summary), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    meta["cpu_seconds"] = time.process_time() - cpu0
    meta["exit_reason"] = "completed"
    md = render(ls.clean(summary), ls.clean(meta)).encode("utf-8")
    meta["outputs_sha256"] = {"summary.json": _sha(sj), "summary.md": _sha(md)}
    mj = (json.dumps(ls.clean(meta), indent=1, ensure_ascii=False) + LF).encode("utf-8")
    written = _write(out, sj, md, mj)
    return {"runs": [(b["source_run"], b["loops"], b["attempts_tagged"], b["accepted"] is not None) for b in blocks],
            "written": written}


def extract_accepted(manifest: Path, out: Path, *, raw_root: Path | None = None) -> dict:
    man, msha = read_manifest(manifest)
    src = str(man["source_run"])
    out = Path(out)
    if out.exists():
        raise Refused("the out file exists; choose another")
    raw_root = Path(raw_root) if raw_root is not None else Path(runner.Roots().raw)
    lids = [str(e["loop_id"]) for e in man["loops"]]
    acc = raw_accepted(raw_root, src, lids)
    if acc is None:
        raise Refused(f"{src}: its raw loop folder is not on this machine")
    for e in man["loops"]:
        if any(a not in set(int(x) for x in e["attempts"]) for a in acc[str(e["loop_id"])]):
            raise Refused(f"{src}: loop {e['loop_id']} has an accepted edit that the pack does not list")
    body = {"format": ACCEPTED_FORMAT, "source_run": src, "manifest_sha256": msha, "K": K_READ,
            "what": "per loop, the accepted attempt numbers up to the read at K = 100 (a > 0 and accepted, as "
                    "analysis/loop_summary.py counts them); accept flags only: no score, label, diff or tag",
            "generated_by": "analysis/m4_strategy_tags.py extract-accepted",
            "code_sha256": _sha((REPO_ROOT / "analysis/m4_strategy_tags.py").read_bytes()),
            "git": fs.git_record(), "created_utc": datetime.now(timezone.utc).isoformat(),
            "loops": {k: acc[k] for k in sorted(acc)}}
    b = (json.dumps(body, indent=1, ensure_ascii=False) + LF).encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b)
    return {"source_run": src, "loops": len(acc), "edits": sum(len(v) for v in acc.values()), "sha256": _sha(b),
            "out": _rel(out)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split(LF)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("--run-id", required=True)
    r.add_argument("--manifest", type=Path, action="append", required=True)
    r.add_argument("--accepted-file", type=Path, action="append", default=[])
    r.add_argument("--tag-run", default=TAG_RUN)
    r.add_argument("--out", type=Path, default=None)
    x = sub.add_parser("extract-accepted")
    x.add_argument("--manifest", type=Path, required=True)
    x.add_argument("--out", type=Path, required=True)
    typed = list(sys.argv[1:] if argv is None else argv)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "read":
            res = read(a.run_id, a.manifest, accepted_files=a.accepted_file, tag_run=a.tag_run, out=a.out, argv=typed)
            for src, loops, tagged, acc in res["runs"]:
                print(f"{src}: {loops} loops, {tagged} attempts tagged, accepted edits "
                      f"{'read' if acc else 'not computed'}")
            for path, sha in res["written"]:
                print(f"wrote {path} sha256 {sha}")
        else:
            res = extract_accepted(a.manifest, a.out)
            print(f"{res['source_run']}: {res['loops']} loops, {res['edits']} accepted edits")
            print(f"wrote {res['out']} sha256 {res['sha256']}")
    except (Refused, fs.Refused, st.Refused) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - print only the type, never a value
        print(f"failed: {type(e).__name__}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
