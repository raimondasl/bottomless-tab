"""The 6 M3 instances: a seeded draw, stratified by measured climb type (freeze list rows 23 and 34).

The second-proposer subset (GLM-5.3, PREREG §5.5) and online confirmation (§5.10) run on the same 6 instances,
"drawn by a seeded rule fixed in PREREG before any M2 loop: 3 of the 7 measured two-step and 3 of the 5 one-step
instances", never from grid or gate results (`docs/prereg-freeze-list.md`, rows 23 and 34).

**The strata.** Each admitted instance's measured climb type as the admission run recorded it on 2026-10-02 (M0),
before any loop: `results/admission/admission-20261002/meta.json`, list `admitted`, field `measured_climb`. It is
PLAN §5.1's rule, two-step if no single family's best member closes more than 0.8 of the headroom
(`bottomless/admit.py`), and the canonical cards carry the same field (`instances/pool-*.json`,
`meta.admission.measured_climb`; PREREG §5.1's table). pool-009 was admitted in a one-step (poly2) slot by design
intent but measures two-step (largest single-family closure 0.621), so the strata are 7 two-step and 5 one-step.

**The draw.** Each instance id is hashed: the sha256 of the UTF-8 bytes of the seed string `SEED`, a vertical bar
and the id, with no spaces (`bottomless-m3-instances-v1|pool-004`), as a lowercase hex digest. Within each stratum
the ids are put in ascending digest order (ties, which do not occur, by id), and the first 3 of each are taken. The
draw reads that one file and nothing else: no loop record, no grid or gate output, no `results/raw`, and not the
master seed.

**If descoping step 5 is taken** (PLAN §13: the second-proposer subset cut to 40 loops), the subset keeps the first 2
of each stratum in the same order: 4 instances × n in {200, 2k} × main draws 0-4 = 40 loops (Claude's choice; the
alternative is 5 instances × 2 n × 4 draws). Step 5 does not cut online confirmation, which keeps the 6.

A run id is drawn once: an existing run folder is refused.

    uv run python analysis/m3_instances.py --run-id m3-instances-<date>

Writes `results/m3-instances/<run_id>/summary.md` and `meta.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SEED = "bottomless-m3-instances-v1"
SOURCE = REPO / "results" / "admission" / "admission-20261002" / "meta.json"
OUT = REPO / "results" / "m3-instances"
STRATA = ("two_step", "one_step")
PER_STRATUM = 3
DESCOPE_PER_STRATUM = 2  # descoping step 5: 2 + 2 instances × 2 n × 5 draws = 40 loops
RULE = ('sha256 of the UTF-8 bytes of seed + "|" + id (no spaces), lowercase hex digest; within each measured climb '
        "type, ids in ascending digest order (ties by id); the first 3 of each")
EXPECTED_SIZES = {"two_step": 7, "one_step": 5}  # the freeze list's "3 of the 7 ... and 3 of the 5"


class Refused(SystemExit):
    """The draw refuses (a clear message, no traceback)."""


def rank(seed: str, instance_id: str) -> str:
    return hashlib.sha256("|".join([seed, instance_id]).encode("utf-8")).hexdigest()


def strata(admission: dict) -> dict[str, list[str]]:
    """The admitted instance ids in each measured climb type (sorted), from the admission record's ``admitted``."""
    out: dict[str, list[str]] = {s: [] for s in STRATA}
    seen = set()
    for a in admission.get("admitted") or []:
        iid, climb = a.get("id"), a.get("measured_climb")
        if not iid or climb not in out:
            raise Refused(f"admitted entry {a!r}: needs an id and a measured_climb in {STRATA}")
        if iid in seen:
            raise Refused(f"admitted instance {iid} is listed twice")
        seen.add(iid)
        out[climb].append(iid)
    if not seen:
        raise Refused("the admission record lists no admitted instance")
    return {s: sorted(ids) for s, ids in out.items()}


def draw(by_stratum: dict[str, list[str]], seed: str = SEED, k: int = PER_STRATUM) -> dict[str, list[str]]:
    """The first ``k`` ids of each stratum in ascending ``rank`` order (sha256 of seed + "|" + id). A stratum with
    fewer than ``k`` is refused."""
    out = {}
    for s, ids in by_stratum.items():
        if len(set(ids)) < k:
            raise Refused(f"stratum {s} has {len(set(ids))} instances, fewer than the {k} to draw")
        out[s] = sorted(set(ids), key=lambda i: (rank(seed, i), i))[:k]
    return out


def _rel(path) -> str:
    p = Path(path)
    return p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else str(p)


def render(run_id: str, git: dict, admission: dict, by_stratum: dict, drawn: dict, descoped: dict,
           source_sha256: str) -> str:
    info = {a["id"]: a for a in admission["admitted"]}
    chosen = {i for ids in drawn.values() for i in ids}
    first = drawn[STRATA[0]][0]
    L = [f"# The 6 M3 instances: {run_id}", "",
         f"- Git: {git['git_commit'][:12]}{' (dirty)' if git['git_dirty'] else ''}. Script: `analysis/m3_instances.py`.",
         f"- Seed string: `{SEED}`.",
         f"- Strata: `{_rel(SOURCE)}` (sha256 {source_sha256[:12]}), list `admitted`, field "
         f"`measured_climb`, written by the admission run `{admission.get('run_id')}` at git "
         f"{str(admission.get('git_commit'))[:12]} (M0, before any loop). PLAN §5.1's rule: two-step if no single "
         "family's best member closes more than 0.8 of the headroom.",
         "- Rule (freeze list rows 23 and 34): each id's key is the sha256 of the UTF-8 bytes of the seed string, a "
         "vertical bar and the id, with no spaces, as a lowercase hex digest. Within each stratum the ids are put in "
         f"ascending key order (ties, which do not occur, by id), and the first {PER_STRATUM} of each are taken.",
         f"  - Worked example: sha256(`{SEED}|{first}`) = `{rank(SEED, first)[:16]}…`, the lowest key in the "
         f"{STRATA[0].replace('_', '-')} stratum, so {first} is drawn first.",
         "- Inputs: that one file, by construction (`tests/test_m3_instances.py` pins it). No loop record, grid or "
         "gate output, `results/raw` or master seed is read.", "",
         "## The 6 drawn", "",
         "| Stratum (measured) | Instance | Family | Design intent |",
         "|---|---|---|---|"]
    for s in STRATA:
        for i in drawn[s]:
            intent = info[i]["climb_type"].replace("_", "-", 1).replace("_", " ")  # one_step_poly2 -> one-step poly2
            L.append(f"| {s.replace('_', '-')} | {i} | {info[i]['family']} | {intent} |")
    L += ["", "## Each stratum in draw order", ""]
    for s in STRATA:
        L += [f"### {s.replace('_', '-')} ({len(by_stratum[s])} instances)", "",
              "| Order | Instance | Key (sha256 of `seed\\|id`), first 16 hex | Drawn |", "|---:|---|---|---|"]
        ordered = sorted(by_stratum[s], key=lambda i: (rank(SEED, i), i))
        L += [f"| {j} | {i} | {rank(SEED, i)[:16]} | {'yes' if i in chosen else ''} |"
              for j, i in enumerate(ordered, 1)]
        L.append("")
    n4 = sum(len(v) for v in descoped.values())
    L += ["## If descoping step 5 is taken (Claude's choice)", "",
          f"PLAN §13's step 5 cuts the second-proposer subset to 40 loops. It then keeps the first {DESCOPE_PER_STRATUM} "
          f"of each stratum in the same order: {', '.join(i for s in STRATA for i in descoped[s])}; {n4} instances "
          f"× n in {{200, 2k}} × main draws 0-4 = {n4 * 2 * 5} loops. The alternative is 5 instances × 2 n × 4 draws. "
          "Step 5 does not cut online confirmation, which keeps the 6.", ""]
    L += ["## What this does not show", "",
          "- It is a design choice made by a fixed rule, not a result: it says nothing about how the 6 compare with "
          "the other 6 in headroom, difficulty or gate behaviour.",
          "- The draw does not select on pilot rates, such as P(dT > δ) at G1 (the alternative in rows 23 and 34, "
          "which would have to be declared).", ""]
    return LF.join(L)


def _git() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], cwd=REPO, capture_output=True, text=True).stdout.strip()
    return {"git_commit": run("rev-parse", "HEAD"),
            "git_dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    started = datetime.now(timezone.utc).isoformat()
    git = _git()
    raw = Path(SOURCE).read_bytes()
    admission = json.loads(raw.decode("utf-8"))
    by_stratum = strata(admission)
    sizes = {s: len(ids) for s, ids in by_stratum.items()}
    if sizes != EXPECTED_SIZES:
        raise Refused(f"the strata are {sizes}, not the freeze list's {EXPECTED_SIZES}")
    drawn = draw(by_stratum)
    chosen = [i for s in STRATA for i in drawn[s]]
    source_sha256 = hashlib.sha256(raw).hexdigest()
    descoped = draw(by_stratum, k=DESCOPE_PER_STRATUM)
    out = Path(OUT) / a.run_id
    if out.exists():
        raise Refused(f"{out} exists; the draw is made once per run id (use a new run id)")
    out.mkdir(parents=True)
    (out / "summary.md").write_text(render(a.run_id, git, admission, by_stratum, drawn, descoped, source_sha256),
                                    encoding="utf-8", newline=LF)
    meta = {"experiment": "m3-instances", "run_id": a.run_id, "script": "analysis/m3_instances.py", **git,
            "prereg_version": None, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
            "seed_string": SEED, "rule": RULE,
            "worked_example": {"preimage": f"{SEED}|{chosen[0]}", "sha256": rank(SEED, chosen[0])},
            "source": _rel(SOURCE), "source_sha256": source_sha256,
            "source_run_id": admission.get("run_id"), "source_git_commit": admission.get("git_commit"),
            "strata": by_stratum, "drawn": drawn, "instances": chosen,
            "card_hashes": {e["id"]: e.get("card_hash") for e in admission["admitted"] if e["id"] in chosen},
            "if_descoping_step_5": {"per_stratum": DESCOPE_PER_STRATUM, "drawn": descoped,
                                    "instances": [i for s in STRATA for i in descoped[s]],
                                    "loops": sum(len(v) for v in descoped.values()) * 2 * 5},
            "inputs": [_rel(SOURCE)], "inputs_note": "by construction: the draw reads only `source` (pinned by "
            "tests/test_m3_instances.py); it never reads the master seed"}
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + LF, encoding="utf-8", newline=LF)
    print(out / "summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
