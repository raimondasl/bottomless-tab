"""The strategy tagger (PREREG section 6.4, exploratory): Claude Haiku 5.5 tags the strategy of every proposal of the
luna F1 grid and of D2, so luna does not tag its own edits.

    uv run python -m analysis.strategy_tag prompt
    uv run python -m analysis.strategy_tag pack --source-run <loop run> --design-config <run config> --out <folder>
    uv run python -m analysis.strategy_tag place --manifest <copied manifest> --manifest-sha256 <hex>
        --design-config <run config> [--dest <folder>]
    uv run python -m analysis.strategy_tag smoke --run-id <id> --paid --approved-prompt <hex> --prereg-version <hex>
        --max-usd X [--workers 1-3]
    uv run python -m analysis.strategy_tag run --run-id <id> --pack <manifest> --pack <manifest> --smoke-run <id>
        --paid --approved-prompt <hex> --prereg-version <hex> --max-usd X [--max-units N] [--max-minutes M]
        [--sessions S] [--workers 1-3]
    uv run python -m analysis.strategy_tag status --run-id <id> [--pack <manifest> ...] [--record]
    uv run python -m analysis.strategy_tag spotread --run-id <id> --pack <manifest> --pack <manifest>
    uv run python -m analysis.strategy_tag spotcount --run-id <id> --pack <manifest> --pack <manifest>
        [--verdicts <csv>]

**What PREREG section 6.4 pins, and where it is implemented.**

- *Model:* ``claude-haiku-5-5`` at effort medium, "pinned as for the judge": ``gates.paid.HAIKU``, the judge's own
  setting (tier default, max_tokens 8,000, no temperature), through the registry entry pinned for it
  (``harness/providers.py``).
- *Scope:* every attempt with extracted code, valid or failed (``has_code``: a record after index 0 that names a
  train.py), of every loop of the luna F1 grid (run ``m2-f1-grid``) and of D2 (run ``m2-d2``): ``SCOPE_RUNS``. Every
  reply-stage failure (no code block, a syntax error, a reply too long or cut off: status "failed" at stage "reply")
  has no train.py on disk, the harness writes none, so it is left out, and counted (``reply_failures``).
- *Input:* the unified diff and the summary line, scores redacted (``loop_items``): the diff of the parent's train.py
  (the incumbent at proposal time) and the attempt's, by the judge's own call (``gates.common.Edit.diff_text``: difflib,
  3 lines of context), the record's summary line, and in both every validation score the loop showed, replaced as the
  judge's gate replaces it (``common.shown_scores``, ``gates.prompts.redact``). Never V, T or a label: the tagger's
  prompt holds nothing else (``messages``).
- *Tags:* ``TAGS``, the twelve, verbatim; several per attempt, one primary (``parse_tags``).
- *Before any tagging:* the researcher's approval of the prompt and the cost smoke on pilot proposals (``smoke``).
  Paid ``smoke`` and ``run`` refuse unless the texts as sent (``PROMPT_VERSION``, the sha256 of the templates and of
  their rendered text) are the committed ``APPROVED_PROMPT_VERSION``, which only a PR the researcher merges sets, and
  ``--approved-prompt`` names the same version. ``run`` on the grid and D2 also names its smoke (``--smoke-run``,
  ``check_smoke``): one that tagged the whole fixed pilot sample with the same texts and settings, in a session that
  completed. The run stops, to ask, before a try that could take its own recorded spend past ``run_cap_usd`` (below).
- *The spot-read* (``spotread``, ``spotcount``): about 50 trajectories, for the researcher. As the researcher
  approved it on 2026-11-29 (approval page section 21, item 2): 50 loops drawn under ``SPOT_SEED`` and, in each, 10
  attempts with code drawn under ``SPOT_ATTEMPT_SEED`` (``spot_rows``: about 500 rows), each with a stable row id;
  the researcher writes ``agree`` or ``disagree`` and an optional note per row in a verdict file in the gitignored
  ``drafts/`` folder, which only the researcher opens; ``spotcount`` reads it in code and prints and writes counts
  only. No tag-based figure is made until the researcher is satisfied. The run tags the 50 drawn loops first
  (``ordered``), so the file is ready early.

**The pack** (``pack``, ``place``). The loop records hold scores and accept flags, so they are read once, where they
are, and what leaves them is only what the tagger is given: per attempt its number, the redacted diff, the redacted
summary line and how many scores were redacted. The scores are used for the redaction and for nothing else, and none is
stored or printed. The diff's two file names are ``old/train.py`` and ``new/train.py``: the logged ones hold the
parent's attempt number, which would show which earlier attempts were accepted. A pack is two files,
``strategy-tag-<run>.zip`` (one JSONL file per loop) and ``strategy-tag-<run>.manifest.json`` (each loop's design
fields, attempt numbers, count of reply failures left out and sha256, and the zip's). The loops are the design
config's, never what a folder happens to hold: a loop that is missing, unreadable (a dangling archive-drive link
included, ``analysis.disk_links``) or not done is refused, not skipped. Each train.py is checked against its record's
``proposal_sha256``; a missing one, a record without code that is no reply failure, or a reply failure that records
code, is refused. Only ``spec.json``, ``loop.json``, ``proposals.jsonl`` and the attempts' ``train.py`` are read, the
four text kinds of route T2 (results/decisions.md, 2026-10-23), so a pack can be made wherever a run's text copy is.

**The run.** ``gates.common.GateRun``'s folder (``results/raw/strategy-tag/<run id>/``: ``meta.json`` with one entry per
session, ``units.jsonl`` with one line per finished attempt, ``status.json``, a ``STOP`` file, the run lock) and
``gates.paid``'s paid path, both as the gates use them: no call without ``--paid``, a clean tree, the paid lock, the
planning reservation, the hard guard before every try, request and response stored before anything parses them, a stored
response never paid for twice, one costs.csv batch per session (experiment ``gate-strategy-tag``). ``--max-usd`` caps
the total recorded spend the runner sees, as the gates' does, not this run's own; ``run_cap_usd`` in the settings caps
this run's own spend, checked before every try (``RunCap``). Units are ``t/<source run>/<loop>/a<attempt>``, whole
loops in a fixed order (``ordered``): the spot-read's 50 drawn loops first, in the draw's order, then every other loop
in a fixed pseudo-random order (``ORDER_SEED``), so a stop at any point leaves finished a set of loops that depends on
no record. A reply that does not parse has no tags and is not asked again (one call per attempt, as the
judge). A session ends after ``--max-minutes`` between units; a unit in flight finishes. Long runs go detached
(``bottomless.detach``), ``--sessions`` back to back; a STOP file between two sessions ends the series and stays.

**What is printed:** counts of files, calls, parse failures and reply failures left out, tokens, cost, hashes, exit
reasons; ``spotcount`` prints the spot-read's row count and its counts of ``agree``, ``disagree`` and blank verdicts.
Never a score, a label, an accept flag, a diff, a tag, a tag count or a verdict's note.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import difflib
import hashlib
import html
import io
import json
import os
import re
import shutil
import sys
import threading
import time
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from bottomless.seeds import PUBLIC_TEST_KEY, REPO_ROOT, fingerprint
from gates import common, paid, prompts
from gates.common import EditDamaged, GateRun, GateStopped, Refused
from gates.paid import ModelSetting
from harness import budget, config, records, runner
from harness import prompt as loop_prompt

TAGGER = "strategy-tag"
# costs.csv's experiment; its "gate-" prefix makes the ledger batch it per session (budget.is_gate_loop)
EXPERIMENT = f"gate-{TAGGER}"
ROLE = "strategy-tagger"  # costs.csv's arm
TAG_RAW = REPO_ROOT / "results" / "raw" / TAGGER  # gitignored: unit records and call folders
PACKS = REPO_ROOT / "results" / "raw" / "transfer" / TAGGER  # gitignored: the packs and their receipts
COMMITTED = REPO_ROOT / "results" / TAGGER  # the operational record (``status --record``)
DRAFTS = REPO_ROOT / "drafts"  # gitignored: the spot-read file
SETTINGS_FILE = Path(__file__).with_name("strategy_tag_settings.json")
SCOPE_RUNS = ("m2-f1-grid", "m2-d2")  # PREREG section 6.4: the luna F1 grid, plus D2
CONFIGS = REPO_ROOT / "harness" / "configs"
SMOKE_RUN = "pilot-luna-20261010"  # the luna pilot under the grid's predict headroom rule (the pilot namespace)
SMOKE_CONFIG = CONFIGS / "m1-pilot-luna-h80.json"
SMOKE_LOOPS = CONFIGS / "m1-pilot-luna-h80-stage1.txt"  # one loop per pilot instance
SMOKE_PER_LOOP = 10  # 4 loops x 10 attempts = 40 calls
SMOKE_SEED = "bottomless-strategy-tag-smoke-v1"
ORDER_SEED = "bottomless-strategy-tag-order-v1"
SPOT_SEED = "bottomless-strategy-tag-spotread-v1"
SPOT_TRAJECTORIES = 50  # PREREG section 6.4: "about 50 trajectories"
# the researcher's approval of 2026-11-29 (approval page section 21, item 2): 10 attempts of each drawn loop
SPOT_ATTEMPT_SEED = "bottomless-strategy-tag-spotread-attempts-v1"
SPOT_ATTEMPTS = 10
SPOTCOUNT_FORMAT = "bottomless-strategy-tag-spotcount-v1"
VERDICT_HEADER = ("row_id", "run", "loop_id", "attempt", "verdict", "note")
VERDICTS = ("agree", "disagree")  # or empty (blank)
PREREG_FILE = REPO_ROOT / "PREREG.md"
DEFAULT_MAX_MINUTES = 24.0  # a session stops taking units after this (CLAUDE.md: chunks of under about 25 minutes)
PACK_VERSION = 2  # 2: each loop's entry counts its reply failures
ITEM_KEYS = ("a", "diff", "summary", "redactions")  # a pack line's fields, and no other
OK_EXITS = ("completed", "stopped by request", "time limit")

# the twelve tags, verbatim from PREREG section 6.4, in its order; a reply names them by number (1 to 12)
TAGS = (
    "seed or randomness only",
    "hyperparameters within a model class",
    "model-class change",
    "ensembling or stacking",
    "feature engineering",
    "feature selection or removal",
    "preprocessing, scaling or encoding",
    "regularisation or early stopping",
    "threshold, probability post-processing or calibration",
    "family identification (code encoding a hypothesis about the data-generating structure)",
    "bug fix or speed change",
    "other",
)

# the prompt (the researcher approves it before any call; ``PROMPT_VERSION``) ------------------------------------------
SYSTEM = """\
You label one change to a machine-learning training script with strategy tags. The script, train.py, fits a
model for a tabular classification task; the metric is log-loss (lower is better). A program proposed the
change. Do not judge whether the change is good, and do not guess whether it worked.

You see the unified diff between the old train.py and the new one, and the one-line summary its author
wrote. Go by the diff: the summary may be incomplete or wrong. Where a number was taken out you see
"{redacted}"; ignore it.

TAGS
{tags}

Give every tag that applies, and choose one of them as the primary tag: the one that best describes the
main part of the change. Use tag {other} when no other tag applies, and for an empty diff.

REPLY FORMAT
First line: PRIMARY: <the number of the primary tag>
Second line: TAGS: <the numbers of all the tags that apply, the primary tag included, separated by commas>
Nothing else."""

USER = """\
THE CHANGE (its author's one-line summary: {summary})
```diff
{diff}
```

Reply in the format above."""

EMPTY_DIFF = "(the diff is empty: the new train.py is the same as the old one)"


def system_text() -> str:
    return SYSTEM.format(redacted=prompts.REDACTED_SCORE, other=len(TAGS),
                         tags="\n".join(f"{i}. {t}" for i, t in enumerate(TAGS, 1)))


def messages(diff: str, summary: str) -> list[dict]:
    """The tagger's whole prompt: the fixed text, the (redacted) diff and the (redacted) summary line."""
    body = diff.rstrip("\n") if diff.strip() else EMPTY_DIFF
    return [{"role": "system", "content": system_text()},
            {"role": "user", "content": USER.format(summary=summary, diff=body)}]


# a fixed sample, so that the version pins the text as sent (the numbering, the fills, the empty-diff line), not only
# the templates
SAMPLE_DIFF = "--- old/train.py\n+++ new/train.py\n@@ -1 +1 @@\n-C = 1.0\n+C = 0.5\n"
SAMPLE_SUMMARY = "a smaller C"


def prompt_version(texts: dict) -> str:
    return hashlib.sha256("\n\x00".join(f"{k}\n{v}" for k, v in sorted(texts.items())).encode("utf-8")).hexdigest()


TEXTS = {"SYSTEM": SYSTEM, "USER": USER, "EMPTY_DIFF": EMPTY_DIFF, "TAGS": "\n".join(TAGS),
         "REDACTED_SCORE": prompts.REDACTED_SCORE, "SENT_SYSTEM": system_text(),
         "SENT_USER": messages(SAMPLE_DIFF, SAMPLE_SUMMARY)[1]["content"],
         "SENT_USER_EMPTY_DIFF": messages("", SAMPLE_SUMMARY)[1]["content"]}
PROMPT_VERSION = prompt_version(TEXTS)
# The researcher's approval (the gates' rule, gates/prompts.py APPROVED_VERSION): the PROMPT_VERSION of the texts the
# researcher approved, set only by a PR the researcher merges. Paid smoke and run refuse while it is not this version.
# Approved on 2026-11-29, 01:56 UTC (approval page section 21, item 1: the prompt as written).
APPROVED_PROMPT_VERSION: str | None = "44afcc06aac5a3ad20f9f20b984283872aee9d0e44e67691f151d4e616a3bad9"


# the reply ------------------------------------------------------------------------------------------------------------
PRIMARY_RE = re.compile(r"^[\s*_#>`-]*PRIMARY(?:\s+TAG)?[\s*_`]*:(.*)$", re.IGNORECASE | re.MULTILINE)
TAGS_RE = re.compile(r"^[\s*_#>`-]*TAGS[\s*_`]*:(.*)$", re.IGNORECASE | re.MULTILINE)
PARSE_FAILURES = ("no primary", "several primaries", "no tags", "unknown tag")


@dataclass(frozen=True)
class Parsed:
    """A reply's tags (numbers 1 to 12, sorted; ``primary`` among them), or why it has none (``parse``)."""
    parse: str  # "ok" or one of PARSE_FAILURES
    primary: int | None = None
    tags: tuple = ()
    primary_added: bool = False  # the TAGS line did not repeat the primary tag


def parse_tags(text: str | None) -> Parsed:
    """The reply's PRIMARY and TAGS lines (the first of each), read by number: no tag's text holds a digit, so a tag
    written out beside its number changes nothing. No primary line or number, two different primaries, no tags line or
    number, or a number that is no tag: no tags at all (counted, not asked again). A primary missing from the TAGS line
    is added to it, since it is one of the tags that apply."""
    text = text or ""
    m = PRIMARY_RE.search(text)
    prim = sorted({int(x) for x in re.findall(r"\d+", m.group(1))}) if m else []
    if not prim:
        return Parsed("no primary")
    if len(prim) > 1:
        return Parsed("several primaries")
    t = TAGS_RE.search(text)
    tags = {int(x) for x in re.findall(r"\d+", t.group(1))} if t else set()
    if not tags:
        return Parsed("no tags")
    if not all(1 <= x <= len(TAGS) for x in (*prim, *tags)):
        return Parsed("unknown tag")
    return Parsed("ok", prim[0], tuple(sorted(tags | set(prim))), prim[0] not in tags)


# the settings ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TagSettings:
    """PREREG section 6.4's settings (the defaults, and ``strategy_tag_settings.json``). Tests on the public test key
    may change them; on any other records another value is refused (``check_pinned``)."""
    model: ModelSetting | None = paid.HAIKU  # "pinned as for the judge"
    score_strings: str = "redact"
    milestone: str = "M2"  # PLAN §13's M2 line; decisions 2026-11-11
    run_cap_usd: float = 33.02  # the committed upper bound of the whole tagging (results/m3-budget/m3-budget-20261111c)
    arms: tuple = ("F1",)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = ("D1", "D2")
    Ks: tuple | None = common.GRID_KS
    proposer_models: tuple | None = common.GRID_MODELS

    def __post_init__(self) -> None:
        common.check_choice("score_strings", self.score_strings, ("redact",))
        if not self.run_cap_usd > 0:
            raise ValueError("run_cap_usd is a positive amount")


PINNED = TagSettings()


def settings_from_json(obj: dict | None) -> TagSettings:
    obj = common.tuple_fields(dict(obj or {}), ("arms", "proposer_kinds", "disclosures", "Ks", "proposer_models"))
    if "model" in obj:
        obj["model"] = ModelSetting.from_json(obj["model"])
    unknown = sorted(set(obj) - set(TagSettings.__dataclass_fields__))
    if unknown:
        raise Refused(f"strategy tagger settings: unknown keys {unknown}")
    return TagSettings(**obj)


def read_settings(path: Path = SETTINGS_FILE) -> TagSettings:
    return settings_from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def check_pinned(s: TagSettings, what: str) -> None:
    off = sorted(f for f in TagSettings.__dataclass_fields__ if getattr(s, f) != getattr(PINNED, f))
    if off:
        raise Refused(f"{what}: PREREG section 6.4 pins the tagger's settings; these differ: {off}")


def check_approved(approved: str | None, what: str) -> None:
    """The researcher's approval: the committed ``APPROVED_PROMPT_VERSION`` is these texts' version, and
    ``--approved-prompt`` names it too (a second check, as --prereg-version names PREREG.md)."""
    if APPROVED_PROMPT_VERSION is None or PROMPT_VERSION != APPROVED_PROMPT_VERSION:
        raise Refused(f"{what}: the tagger's prompt is not approved (analysis/strategy_tag.py APPROVED_PROMPT_VERSION "
                      f"is {str(APPROVED_PROMPT_VERSION)[:12]}, these texts are version {PROMPT_VERSION[:12]}): the "
                      f"researcher approves the texts, and a PR the researcher merges sets the constant, before any "
                      f"paid call")
    v = (approved or "").strip().lower()
    if len(v) < 12 or not PROMPT_VERSION.startswith(v):
        raise Refused(f"{what}: --approved-prompt must be the version of the prompt the researcher approved (the "
                      f"sha256 'prompt' prints, or a 12+ digit prefix); these texts are version {PROMPT_VERSION[:12]}")


def is_test(fp: str | None) -> bool:
    return fp == fingerprint(PUBLIC_TEST_KEY)


def _rank(seed: str, *parts) -> str:
    return hashlib.sha256("|".join([seed, *map(str, parts)]).encode("utf-8")).hexdigest()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _rel(p: Path) -> str:
    """A path as a record names it: repository-relative, or its name alone."""
    try:
        return Path(p).resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(p).name


# the loops' text ------------------------------------------------------------------------------------------------------
def has_code(rec: dict) -> bool:
    """An attempt with extracted code, valid or failed: its record names the train.py that was extracted. Index 0 (the
    starter) is no attempt. Every reply-stage failure (``is_reply_failure``: no code block, a syntax error, a reply too
    long or cut off) has no ``code_path``: the harness writes no train.py for it
    (``analysis.post_freeze.executed_text``), even where a code block was found and then rejected, so it is left out."""
    return int(rec["a"]) > 0 and bool(rec.get("code_path"))


def is_reply_failure(rec: dict) -> bool:
    return rec.get("status") == "failed" and rec.get("failure_stage") == "reply"


def _code(loop_dir: Path, rec: dict) -> str:
    try:
        raw = (loop_dir / rec["code_path"]).read_bytes()
    except OSError:
        raise EditDamaged(f"{loop_dir.name} a{rec['a']}: its train.py is missing or unreadable") from None
    if _sha_bytes(raw) != rec.get("proposal_sha256"):
        raise EditDamaged(f"{loop_dir.name} a{rec['a']}: its train.py is not the one its record names")
    return raw.decode("utf-8")


def unified_diff(old: str, new: str) -> str:
    """``common.Edit.diff_text``'s call, with file names that carry no attempt number."""
    return "".join(difflib.unified_diff(old.splitlines(keepends=True), new.splitlines(keepends=True),
                                        "old/train.py", "new/train.py"))


def loop_items(loop_dir: Path, spec, recs: list[dict]) -> list[dict]:
    """One loop's pack lines, in attempt order (``ITEM_KEYS``): the diff and the summary line of every attempt with
    extracted code, the loop's shown scores redacted as the judge's inputs are (``gates.judge.Session.messages``). An
    attempt without code must be a reply failure, and a reply failure must have no code (``post_freeze``'s rule)."""
    recs = sorted(recs, key=lambda r: r["a"])
    if [r["a"] for r in recs] != list(range(len(recs))):
        raise EditDamaged(f"{loop_dir.name}: its attempts are not 0, 1, 2, ...")
    for r in recs[1:]:
        if bool(r.get("code_path")) == is_reply_failure(r):
            raise EditDamaged(f"{loop_dir.name} a{r['a']}: " + ("a reply failure that records code" if r.get(
                "code_path") else "no train.py, and not a reply failure"))
    shown = common.shown_scores(recs, spec.feedback_digits)
    code: dict[int, str] = {}

    def text_of(a) -> str:
        if a not in code:
            rec = recs[a] if isinstance(a, int) and 0 <= a < len(recs) else {}
            if not rec.get("code_path"):
                raise EditDamaged(f"{loop_dir.name}: a parent attempt has no train.py")
            code[a] = _code(loop_dir, rec)
        return code[a]

    out = []
    for r in recs:
        if not has_code(r):
            continue
        if r.get("proposer_kind") != spec.proposer.kind:
            raise EditDamaged(f"{loop_dir.name} a{r['a']}: its proposer is not the loop's")
        diff, n1 = prompts.redact(unified_diff(text_of(r.get("parent_attempt")), text_of(int(r["a"]))), shown)
        summary, n2 = prompts.redact(loop_prompt.clean_summary(r.get("summary"))[0], shown)
        out.append({"a": int(r["a"]), "diff": diff, "summary": summary, "redactions": n1 + n2})
        for a in [a for a in code if a not in (r["a"], r.get("parent_attempt"))]:
            del code[a]  # only the last incumbent's text is needed again
    return out


# the pack -------------------------------------------------------------------------------------------------------------
def design_loops(design_config: Path, s: TagSettings, only_file: Path | None = None):
    """The design config's in-scope loops (``common.in_scope`` on the settings' filter; before any of them ran) and the
    config's sha256."""
    try:
        cfg = config.load_config(Path(design_config))
        loops = cfg.select(config.read_selection(only_file) if only_file is not None else None)
    except (OSError, config.ConfigError) as e:
        raise Refused(f"design config {design_config}: {e}") from None
    if cfg.has_real_data():
        raise Refused(f"design config {design_config}: the tagger reads SCM loops (PREREG section 6.4)")
    loops = [x for x in loops if common.in_scope(x, **common.loop_filter(s))]
    if not loops:
        raise Refused(f"design config {design_config} lists no loop in the tagger's scope")
    return loops, cfg.sha256


def _done_spec(loop_dir: Path):
    """The loop's stored spec, or None unless it is there, readable and done (a dangling link reads as not there)."""
    try:
        spec = records.read_json(loop_dir / "spec.json")
        info = records.read_json(loop_dir / "loop.json")
        if not (loop_dir / "proposals.jsonl").is_file():
            return None
    except (OSError, ValueError):
        return None
    return config.LoopSpec.from_json(spec) if info.get("done") is True else None


def pack_names(source_run: str) -> tuple[str, str]:
    return f"strategy-tag-{source_run}.zip", f"strategy-tag-{source_run}.manifest.json"


def pack(source_run: str, design_config: Path, out: Path, settings: TagSettings | None = None, *, roots=None,
         only_file: Path | None = None, git: dict | None = None) -> dict:
    """Write a run's pack into ``out``; returns its file count, bytes and hashes (what the CLI prints)."""
    s, roots, out = settings or PINNED, roots or runner.Roots(), Path(out)
    if not runner.RUN_ID_RE.match(source_run):
        raise Refused(f"run id {source_run!r}")
    loops, cfg_sha = design_loops(design_config, s, only_file)
    base = Path(roots.raw) / source_run / "loops"
    specs = {x.loop_id: _done_spec(base / x.loop_id) for x in loops}
    bad = sorted(i for i, sp in specs.items() if sp is None)
    if bad:
        raise Refused(f"{source_run}: {len(bad)} of the design config's {len(loops)} loops are missing, unreadable or "
                      f"not done (first: {bad[0]}); nothing was written")
    odd = sorted(i for i, sp in specs.items()
                 if sp.loop_id != i or not common.in_scope(sp, **common.loop_filter(s)))
    fps = {sp.key_fingerprint for sp in specs.values()}
    if odd or len(fps) != 1 or None in fps:
        raise Refused(f"{source_run}: the stored specs are not the design config's ({len(odd)} loops), or hold "
                      f"{len(fps)} data keys")
    zname, mname = pack_names(source_run)
    if (out / mname).exists():  # written last: a zip without it is a pack that was cut off, and is written again
        raise Refused(f"{out}: a pack of {source_run} is already there; use another folder")
    entries: list[dict] = []

    def write(f) -> None:
        with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
            for x in sorted(loops, key=lambda x: x.loop_id):
                sp, d = specs[x.loop_id], base / x.loop_id
                recs = records.read_jsonl(d / "proposals.jsonl")
                items = loop_items(d, sp, recs)
                body = "".join(records.dumps(i, separators=(",", ":")) + "\n" for i in items).encode("utf-8")
                zi = zipfile.ZipInfo(f"{x.loop_id}.jsonl", (1980, 1, 1, 0, 0, 0))
                zi.compress_type = zipfile.ZIP_DEFLATED
                z.writestr(zi, body)
                entries.append({"loop_id": x.loop_id, "file": zi.filename, "sha256": _sha_bytes(body),
                                "bytes": len(body), "attempts": [i["a"] for i in items],
                                "reply_failures": sum(int(r["a"]) > 0 and is_reply_failure(r) for r in recs),
                                "namespace": sp.namespace,
                                "instance_id": sp.instance_id, "draw": int(sp.draw), "n_val": int(sp.n_val),
                                "disclosure": sp.disclosure})

    tmp = out / "tmp"
    records.write_atomic(out / zname, write, tmp)
    g = git if git is not None else common.git_info()
    man = {"what": "the strategy tagger's input (PREREG section 6.4; analysis/strategy_tag.py): per attempt with "
                   "extracted code the redacted diff and the redacted summary line; no score, label or accept flag",
           "version": PACK_VERSION, "source_run": source_run, "key_fingerprint": fps.pop(),
           "design_config": {"path": _rel(design_config), "sha256": cfg_sha},
           "only_file": None if only_file is None else {"path": _rel(only_file), "sha256": _sha_file(only_file)},
           "zip": {"name": zname, "sha256": _sha_file(out / zname), "bytes": (out / zname).stat().st_size},
           "code_sha256": _module_sha256(), "gates_code_sha256": common.code_hash("common.py", "prompts.py"),
           "git_commit": g.get("git_commit"), "git_dirty_tracked": g.get("git_dirty_tracked"),
           "created_utc": records.utc_now(), "loops": entries}
    records.write_json(out / mname, man, tmp)
    with contextlib.suppress(OSError):
        tmp.rmdir()
    return {"source_run": source_run, "files": len(entries), "bytes": man["zip"]["bytes"],
            "zip_sha256": man["zip"]["sha256"], "manifest_sha256": _sha_file(out / mname)}


@dataclass(frozen=True)
class Item:
    """One attempt to tag (its text stays in the pack until its call)."""
    pack: "Pack"
    loop: dict  # the manifest's loop entry
    a: int

    @property
    def unit(self) -> str:
        return f"t/{self.pack.source_run}/{self.loop['loop_id']}/a{self.a:04d}"


class Pack:
    """A pack on disk, its zip checked against its manifest when opened and each loop's file when read."""

    def __init__(self, manifest: Path):
        self.path = Path(manifest)
        try:
            raw = self.path.read_bytes()
            self.manifest = json.loads(raw.decode("utf-8"))
            self.source_run, self.loops = self.manifest["source_run"], list(self.manifest["loops"])
            self.key_fingerprint, z = self.manifest["key_fingerprint"], self.manifest["zip"]
            ok = (self.manifest["version"] == PACK_VERSION and z["name"] == pack_names(self.source_run)[0]
                  and self.path.name == pack_names(self.source_run)[1])
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise Refused(f"{self.path.name}: not a readable pack manifest ({type(e).__name__})") from None
        if not ok:
            raise Refused(f"{self.path.name}: the manifest's version or names are not a pack's")
        self.manifest_sha256, self.zip_path = _sha_bytes(raw), self.path.with_name(z["name"])
        if not self.zip_path.is_file() or _sha_file(self.zip_path) != z["sha256"]:
            raise Refused(f"{self.path.name}: its zip is missing or is not the one the manifest names")
        self._lock, self._cache = threading.Lock(), {}

    def identity(self) -> dict:
        """What a run's params hold of the pack (a session with other packs is refused)."""
        return {"source_run": self.source_run, "zip_sha256": self.manifest["zip"]["sha256"],
                "manifest_sha256": self.manifest_sha256, "design_sha256": self.manifest["design_config"]["sha256"],
                "only_file": self.manifest.get("only_file"), "loops": len(self.loops),
                "key_fingerprint": self.key_fingerprint}

    def items(self) -> list[Item]:
        return [Item(self, e, int(a)) for e in self.loops for a in e["attempts"]]

    def lines(self, e: dict) -> dict[int, dict]:
        with zipfile.ZipFile(self.zip_path) as z:
            body = z.read(e["file"])
        if _sha_bytes(body) != e["sha256"]:
            raise Refused(f"{self.source_run}/{e['loop_id']}: the pack's file is not the one the manifest names")
        out = {int(r["a"]): r for r in (json.loads(x) for x in body.decode("utf-8").splitlines())}
        if list(out) != [int(a) for a in e["attempts"]] or any(tuple(r) != ITEM_KEYS for r in out.values()):
            raise Refused(f"{self.source_run}/{e['loop_id']}: the pack's lines are not the manifest's")
        return out

    def text(self, it: Item) -> dict:
        """One attempt's line (the last few loops' lines are kept)."""
        with self._lock:
            k = it.loop["loop_id"]
            if k not in self._cache:
                while len(self._cache) >= 4:
                    self._cache.pop(next(iter(self._cache)))
                self._cache[k] = self.lines(it.loop)
            return self._cache[k][it.a]


def check_design(p: Pack, design_config: Path, s: TagSettings, only_file: Path | None = None) -> None:
    """The pack is of every in-scope loop of ``design_config`` (of those ``only_file`` selects, if given), and was made
    from these two files."""
    loops, sha = design_loops(design_config, s, only_file)
    got = p.manifest.get("only_file")
    if p.manifest["design_config"]["sha256"] != sha or \
            (None if got is None else got.get("sha256")) != (None if only_file is None else _sha_file(only_file)) or \
            sorted(e["loop_id"] for e in p.loops) != sorted(x.loop_id for x in loops):
        raise Refused(f"{p.path.name}: it is not the pack of every loop of {Path(design_config).name}"
                      + (f" that {Path(only_file).name} selects" if only_file is not None else ""))


def place(manifest: Path, manifest_sha256: str, design_config: Path, dest: Path = PACKS,
          settings: TagSettings | None = None) -> dict:
    """Check a copied pack against its manifest (and the manifest against the sha256 the packing machine posted), every
    loop's file included, copy the two files into ``dest`` (unless they are there) and write a receipt. Returns what the
    CLI prints."""
    s, manifest, dest = settings or PINNED, Path(manifest), Path(dest)
    if not manifest.is_file() or _sha_file(manifest) != manifest_sha256.strip().lower():
        raise Refused(f"{manifest.name}: missing, or its sha256 is not the one given")
    p = Pack(manifest)
    check_design(p, design_config, s)
    for e in p.loops:
        p.lines(e)
    if manifest.parent.resolve() != dest.resolve():
        dest.mkdir(parents=True, exist_ok=True)
        if (dest / p.path.name).exists():
            raise Refused(f"{p.path.name} is already in the packs' folder; nothing was copied")
        for src in (p.zip_path, p.path):  # the manifest last
            part = dest / (src.name + ".part")
            shutil.copyfile(src, part)
            os.replace(part, dest / src.name)
        q = Pack(dest / p.path.name)  # the copy is read back and checked again
        if q.manifest_sha256 != p.manifest_sha256:
            raise Refused(f"{p.path.name}: the copy differs from what was checked")
        for e in q.loops:
            q.lines(e)
    out = {"source_run": p.source_run, "check": "ok", "files": len(p.loops), "bytes": p.manifest["zip"]["bytes"],
           "zip_sha256": p.manifest["zip"]["sha256"], "manifest_sha256": p.manifest_sha256}
    tmp = dest / "tmp"
    records.write_json(dest / f"strategy-tag-{p.source_run}.receipt.json", {**out, "utc": records.utc_now()}, tmp)
    with contextlib.suppress(OSError):
        tmp.rmdir()
    return out


# the run --------------------------------------------------------------------------------------------------------------
def call_spec(it: Item, proposer) -> paid.CallSpec:
    e = it.loop
    return paid.CallSpec(f"{EXPERIMENT}/{it.pack.source_run}/{e['loop_id']}", proposer, EXPERIMENT, ROLE,
                         e["instance_id"], int(e["n_val"]), e["namespace"], int(e["draw"]))


def call_dir(run_dir: Path, it: Item) -> Path:
    return Path(run_dir) / "calls" / it.pack.source_run / it.loop["loop_id"] / f"a{it.a:04d}"


def ordered(packs: list[Pack]) -> list[Item]:
    """Every attempt of the packs, whole loops, each loop's attempts in order. First the spot-read's drawn loops
    (``spot_loops`` of the same packs: ``SPOT_TRAJECTORIES`` loops under ``SPOT_SEED``), in the draw's order, so that
    the researcher's file is ready early in the run (the researcher's approval of 2026-11-29); then every other loop,
    in the fixed order of sha256(``ORDER_SEED`` | run | loop). The order depends on the design only, never on a record
    or a tag."""
    first = {(p.source_run, e["loop_id"]): j for j, (p, e) in enumerate(spot_loops(packs))}

    def key(it: Item) -> tuple:
        k = (it.pack.source_run, it.loop["loop_id"])
        return (0, first[k], it.unit) if k in first else (1, _rank(ORDER_SEED, *k), it.unit)

    return sorted((it for p in packs for it in p.items()), key=key)


def smoke_sample(items: list[Item], per_loop: int = SMOKE_PER_LOOP, seed: str = SMOKE_SEED) -> list[Item]:
    """The smoke's fixed set: in each loop the ``per_loop`` attempts with the smallest sha256(seed | run | loop | a)."""
    by: dict[tuple, list[Item]] = {}
    for it in items:
        by.setdefault((it.pack.source_run, it.loop["loop_id"]), []).append(it)
    out = [it for k, v in by.items() for it in sorted(v, key=lambda it: _rank(seed, *k, it.a))[:per_loop]]
    return sorted(out, key=lambda it: it.unit)


class RunCap:
    """This run's own spend limit (``run_cap_usd``), checked before every try, in front of the gates' hard guard
    (``budget.Budget.before_call``, which the session's tries call): the run's recorded spend (its ledger: every try of
    every session, worst cases included), the bounds of the tries in flight (the guard's own register) and this try's
    bound stay within the cap, or the session stops (and the researcher is asked). The check and the guard's register
    are one step, so two workers cannot both pass on the same room."""

    def __init__(self, cap: float, b: budget.Budget):
        self.cap, self.b, self._lock = float(cap), b, threading.Lock()
        self._guard = b.before_call
        b.before_call = self.before_call  # every try of this session passes here first

    def spent(self) -> float:
        return float(sum(budget.cost(r) for r in self.b.ledger.all_calls()))

    def before_call(self, spec, a: int, i: int, prompt_bytes: int) -> float:
        bound = budget.guard_bound_usd(spec.proposer, prompt_bytes)
        with self._lock:
            spent, inflight = self.spent(), self.b.in_flight()
            if spent + inflight + bound > self.cap:
                raise GateStopped("run cap", f"this run's recorded spend ${spent:.4f} + in flight ${inflight:.4f} + "
                                             f"the try's bound ${bound:.4f} would pass run_cap_usd ${self.cap:.2f}")
            return self._guard(spec, a, i, prompt_bytes)


class Session:
    def __init__(self, gr: GateRun, ps: paid.PaidSession):
        self.gr, self.ps = gr, ps

    def tag(self, it: Item) -> dict:
        text = it.pack.text(it)
        msgs = messages(text["diff"], text["summary"])
        out = self.ps.call(ROLE, call_spec(it, self.ps.specs[ROLE]), it.a, call_dir(self.gr.dir, it), msgs)
        r = parse_tags(out.result.content)
        return {"unit": it.unit, "kind": "tag", "source_run": it.pack.source_run, "loop_id": it.loop["loop_id"],
                "a": it.a, "status": "ok", "parse": r.parse, "primary": r.primary, "tags": list(r.tags),
                "primary_added": r.primary_added, "empty_diff": not text["diff"].strip(),
                "redactions": int(text["redactions"]), "tag_prompt_version": PROMPT_VERSION, **paid.call_fields(out)}


def _module_sha256() -> str:
    return _sha_bytes(Path(__file__).read_bytes())


REAL_RUNS = (*SCOPE_RUNS, SMOKE_RUN)


def check_packs(packs: list[Pack], want: tuple, what: str) -> bool:
    """The packs are of one data key and of different runs, and (unless they are test data) of exactly the runs
    ``want``. Returns whether they are test data: the public test key's, by the manifests, and neither a run the
    tagger reads for real (``REAL_RUNS``) nor any loop of the main namespace, so that a manifest's claim alone cannot
    exempt real records."""
    runs = [p.source_run for p in packs]
    fps = {p.key_fingerprint for p in packs}
    if not packs or len(set(runs)) != len(runs) or len(fps) != 1:
        raise Refused(f"{what}: one pack per source run, all of one data key")
    if is_test(next(iter(fps))) and not set(runs) & set(REAL_RUNS) and \
            all(e.get("namespace") != "main" for p in packs for e in p.loops):
        return True
    if sorted(runs) != sorted(want):
        raise Refused(f"{what}: PREREG section 6.4 fixes what is read: the packs of {list(want)}, not {sorted(runs)}")
    return False


def check_smoke(smoke_run: str | None, s: TagSettings, key_fingerprint: str, what: str, *, out_root: Path = TAG_RAW,
                source_run: str = SMOKE_RUN, design_config: Path = SMOKE_CONFIG, only_file: Path | None = SMOKE_LOOPS,
                per_loop: int = SMOKE_PER_LOOP) -> dict:
    """PREREG section 6.4: the cost smoke comes before any tagging. The run names its smoke (``--smoke-run``): a run of
    this tagger on the fixed sample (``smoke_sample``, ``per_loop`` attempts of each loop) of the pack of
    ``source_run`` made from ``design_config`` and ``only_file``, under the same data key, with these texts
    (``PROMPT_VERSION``) and these settings, of which a session completed and every unit of the sample is done.
    Returns what the run's session record holds of it. It reads the smoke's meta.json and its unit records' prompt
    version, never a tag."""
    if not smoke_run or not runner.RUN_ID_RE.match(smoke_run):
        raise Refused(f"{what}: name the finished cost smoke with --smoke-run (PREREG section 6.4: the smoke comes "
                      f"before any tagging)")
    d = Path(out_root) / smoke_run
    meta = common._read_json(d / "meta.json") or {}
    params = meta.get("params") or {}
    pks = params.get("packs") or []
    pk = pks[0] if len(pks) == 1 else {}
    only = None if only_file is None else _sha_file(only_file)
    same = (meta.get("gate") == TAGGER and params.get("smoke") == {"seed": SMOKE_SEED, "per_loop": per_loop}
            and params.get("prompt_version") == PROMPT_VERSION and params.get("settings") == common.settings_dict(s)
            and pk.get("source_run") == source_run and pk.get("key_fingerprint") == key_fingerprint
            and pk.get("design_sha256") == config.load_config(Path(design_config)).sha256
            and (pk.get("only_file") or {}).get("sha256") == only)
    if not same:
        raise Refused(f"{what}: {smoke_run} is not this tagger's cost smoke of these texts (version "
                      f"{PROMPT_VERSION[:12]}) and settings on the fixed pilot sample under this data key")
    done = [x for x in meta.get("sessions") or [] if x.get("exit_reason") == "completed"
            and x.get("prompt_version") == PROMPT_VERSION and x.get("settings_sha256") == common.settings_hash(s)]
    want = int(pk.get("loops") or 0) * int(per_loop)
    units = common.read_units(d)
    if not done or not want or len(units) != want or any(x.get("units") != want for x in done) or \
            any(u.get("tag_prompt_version") != PROMPT_VERSION for u in units.values()):
        raise Refused(f"{what}: the cost smoke {smoke_run} has not finished: {len(units)} of the fixed sample's {want} "
                      f"attempts are tagged, and {len(done)} of its sessions completed")
    return {"run_id": smoke_run, "units": len(units)}


def run(run_id: str, packs: list[Pack], settings: TagSettings | None = None, *, roots=None, out_root: Path = TAG_RAW,
        workers: int = 1, max_minutes: float | None = DEFAULT_MAX_MINUTES, max_units: int | None = None,
        max_usd: float | None = None, allow_paid: bool = False, approved_prompt: str | None = None,
        prereg_version: str | None = None, smoke_per_loop: int | None = None, smoke_run: str | None = None,
        git: dict | None = None, sleep=time.sleep) -> dict:
    """One session (``gates.judge.run``'s order: every refusal before any file of the run folder). ``smoke_per_loop``:
    the cost smoke's fixed sample of the pilot pack; None: every attempt of the packs, which on real records needs the
    finished smoke ``smoke_run`` (``check_smoke``)."""
    s, roots = settings or read_settings(), roots or runner.Roots()
    smoke = smoke_per_loop is not None
    what = "the strategy tagger's cost smoke" if smoke else "a strategy tagging run"
    packs = sorted(packs, key=lambda p: p.source_run)  # the order they are named in changes nothing
    test = check_packs(packs, (SMOKE_RUN,) if smoke else SCOPE_RUNS, what)
    if not test:
        check_pinned(s, what)
    smoke_rec = None
    if not test and not smoke:  # every loop of each run's config, whose file name is its run id; the smoke first
        for p in packs:
            check_design(p, CONFIGS / f"{p.source_run}.json", s)
        smoke_rec = check_smoke(smoke_run, s, packs[0].key_fingerprint, what, out_root=out_root)
    if smoke and any(e["namespace"] != "pilot" for p in packs for e in p.loops):
        raise Refused(f"{what} reads pilot proposals only (PREREG section 6.4)")
    check_approved(approved_prompt, what)
    prereg = None if test else common.prereg_guard(None, what, prereg_version)
    host = common.running_machine(roots)
    most = common.gate_workers(host)
    common.check_workers(workers, most, what)
    items = ordered(packs)
    if smoke:
        items = smoke_sample(items, smoke_per_loop)
    git = git if git is not None else common.git_info()
    gr = GateRun(out_root, run_id, TAGGER, {
        "tagger": TAGGER, "settings": common.settings_dict(s), "packs": [p.identity() for p in packs],
        "prompt_version": PROMPT_VERSION,
        "smoke": None if not smoke else {"seed": SMOKE_SEED, "per_loop": smoke_per_loop}}, max_minutes=max_minutes)
    finished = common.read_units(gr.dir) if gr.dir.exists() else {}
    unfinished = [it for it in items if it.unit not in finished]
    pending = unfinished if max_units is None else unfinished[:max(0, int(max_units))]
    ps = paid.PaidSession(run_id, roots, TAGGER, {ROLE: s.model}, milestone=s.milestone, max_usd=max_usd,
                          allow_paid=allow_paid, git=git, tmp=gr.tmp, sleep=sleep)
    ps.check()  # the role's spec, for the start-up reconciliation of the unfinished units' call folders
    budget_rec = ps.start({ROLE: len(pending)}, [(call_spec(it, ps.specs[ROLE]), call_dir(gr.dir, it))
                                                 for it in unfinished])
    exit_reason, rows = "error", []
    try:
        cap = RunCap(s.run_cap_usd, ps.budget)
        done = gr.start({"git_commit": git.get("git_commit"), "git_dirty_tracked": git.get("git_dirty_tracked"),
                         "git_untracked_code": git.get("git_untracked_code"), "prereg_sha256": prereg,
                         "code_sha256": _module_sha256(),
                         "gates_code_sha256": common.code_hash("common.py", "paid.py", "prompts.py"),
                         "prompt_version": PROMPT_VERSION, "approved_prompt": approved_prompt,
                         "approved_prompt_version": APPROVED_PROMPT_VERSION, "smoke_run": smoke_rec,
                         "settings_sha256": common.settings_hash(s), "units": len(items),
                         "session_units": len(pending), "workers": workers, "max_minutes": max_minutes,
                         "machine_check": host, "run_spent_usd": round(cap.spent(), 6), "budget": budget_rec})
        sess = Session(gr, ps)
        exit_reason = common.run_units(gr, [it for it in pending if it.unit not in done], sess.tag, workers,
                                       max_workers=most)
    finally:
        rows = ps.close({})  # the tagger runs no sandbox
        if gr.session:
            gr.finish(exit_reason, costs_rows=len(rows))
    return {"exit_reason": exit_reason, "units": len(items), "session_units": len(pending), "done": gr.counts["done"],
            "left": len(unfinished) - gr.counts["done"], "costs_rows": len(rows)}


def run_sessions(n: int, run_id: str, packs: list[Pack], settings: TagSettings | None = None, **kw) -> list[dict]:
    """Up to ``n`` sessions back to back, each a whole session of its own (its budget check, its costs.csv batch, its
    time limit). It stops after any other exit than "completed" or "time limit", and when nothing is left. Before each
    later session it also stops on a STOP file in the run's folder (``GateRun.start`` would delete it, so it is left
    for the next start to remove) and on that session's refusal (its planning guard's included): the series then ends
    with an entry for it ("stopped by request", or "refused" with the refusal's text), and the earlier sessions'
    results are returned, not lost. A refusal of the first session is raised, as ``run``'s is."""
    out: list[dict] = []
    stop = Path(kw.get("out_root", TAG_RAW)) / run_id / "STOP"
    for j in range(max(1, int(n))):
        if j:
            idle = {"units": out[-1]["units"], "session_units": 0, "done": 0, "left": out[-1]["left"], "costs_rows": 0}
            if stop.exists():
                out.append({"exit_reason": "stopped by request", **idle})
                break
            try:
                out.append(run(run_id, packs, settings, **kw))
            except Refused as e:
                out.append({"exit_reason": "refused", **idle, "detail": str(e)})
                break
        else:
            out.append(run(run_id, packs, settings, **kw))
        if out[-1]["exit_reason"] not in ("completed", "time limit") or out[-1]["left"] == 0:
            break
    return out


# the operational figures ----------------------------------------------------------------------------------------------
def operational(run_id: str, *, roots=None, out_root: Path = TAG_RAW, packs: list[Pack] | None = None) -> dict:
    """A run's operational fields only: calls, tokens, cost, parse failures, models returned, session exits; with the
    packs, what is left. No tag, no tag count, no text."""
    roots = roots or runner.Roots()
    run_dir = Path(out_root) / run_id
    units = common.read_units(run_dir)
    led = budget.Ledger(Path(roots.raw) / run_id / budget.LEDGER, owner=False).all_calls()
    calls = [r for r in led if r["type"] == "call"]
    meta = common._read_json(run_dir / "meta.json") or {}
    st = common._read_json(run_dir / "status.json") or {}
    bad = Counter(u.get("parse") for u in units.values() if u.get("parse") != "ok")
    out = {"run_id": run_id, "state": st.get("state"), "updated_utc": st.get("updated_utc"),
           "sessions": len(meta.get("sessions") or []),
           "exit_reasons": [x.get("exit_reason") for x in meta.get("sessions") or []],
           "units_done": len(units), "calls": len(led),
           "calls_unknown_cost": sum(r["type"] == "call_unknown" for r in led),
           "calls_failed_unbilled": sum(r["type"] == "call_failed" for r in led),
           **{k: sum(int(r.get(k) or 0) for r in calls) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
           "cost_usd": round(sum(budget.cost(r) for r in led), 6),
           "usd_per_unit": round(sum(budget.cost(r) for r in led) / len(units), 8) if units else None,
           "parse_failures": sum(bad.values()), "parse_failure_kinds": {k: bad[k] for k in PARSE_FAILURES if bad[k]},
           "models_returned": sorted({r["model_returned"] for r in calls if r.get("model_returned")}),
           "tier_mismatches": sum(bool(r.get("tier_mismatch")) for r in calls), "prompt_version": PROMPT_VERSION}
    if packs:
        total = sum(len(e["attempts"]) for p in packs for e in p.loops)
        spec = PINNED.model.proposer(ROLE)
        out.update(files=sum(len(p.loops) for p in packs), units=total, units_left=total - len(units),
                   reply_failures_left_out=sum(int(e["reply_failures"]) for p in packs for e in p.loops),
                   reservation_usd_per_call=round(budget.worst_call_usd(spec) * budget.RESERVE_FACTOR, 8),
                   run_cap_usd=PINNED.run_cap_usd)
    return out


def write_record(run_id: str, *, roots=None, out_root: Path = TAG_RAW, committed: Path = COMMITTED,
                 git: dict | None = None) -> Path:
    """The committed operational record: ``<committed>/<run id>/meta.json`` (CLAUDE.md "Results files")."""
    meta = records.read_json(Path(out_root) / run_id / "meta.json")
    g = git if git is not None else common.git_info()
    keep = ("git_commit", "git_dirty_tracked", "git_untracked_code", "prereg_sha256", "code_sha256",
            "gates_code_sha256", "prompt_version", "approved_prompt", "settings_sha256", "workers", "max_minutes",
            "started_utc", "finished_utc", "exit_reason", "costs_rows")
    rec = {"experiment": TAGGER, "run_id": run_id, "role": "exploratory (PREREG section 6.4)",
           "git_commit": g.get("git_commit"), "git_dirty_tracked": g.get("git_dirty_tracked"), "params": meta["params"],
           "sessions": [{k: x.get(k) for k in keep} for x in meta["sessions"]],
           "operational": operational(run_id, roots=roots, out_root=out_root),
           "tags": list(TAGS), "versions": {"python": sys.version.split()[0]},
           "raw_path": _rel(Path(out_root) / run_id), "utc": records.utc_now()}
    out = Path(committed) / run_id / "meta.json"
    tmp = out.parent / "tmp"
    records.write_json(out, rec, tmp)
    with contextlib.suppress(OSError):
        tmp.rmdir()
    return out


# the spot-read --------------------------------------------------------------------------------------------------------
def spot_loops(packs: list[Pack], size: int = SPOT_TRAJECTORIES, seed: str = SPOT_SEED) -> list[tuple[Pack, dict]]:
    """The spot-read's trajectories: the ``size`` loops of the packs with the smallest sha256(seed | run | loop). The
    draw depends on the seed and the design only, never on a record or a tag."""
    every = [(p, e) for p in packs for e in p.loops]
    return sorted(every, key=lambda x: _rank(seed, x[0].source_run, x[1]["loop_id"]))[:size]


def spot_attempts(p: Pack, e: dict, per_loop: int = SPOT_ATTEMPTS, seed: str = SPOT_ATTEMPT_SEED) -> list[int]:
    """The attempts a drawn loop shows (the researcher's approval of 2026-11-29): of its attempts with code, the
    ``per_loop`` with the smallest sha256(seed | run | loop | attempt), as ``smoke_sample`` draws, listed in attempt
    order; all of them in a loop with fewer. The draw depends on the seed and the design only."""
    k = (p.source_run, e["loop_id"])
    return sorted(sorted((int(a) for a in e["attempts"]), key=lambda a: _rank(seed, *k, a))[:max(0, int(per_loop))])


def spot_rows(packs: list[Pack], size: int = SPOT_TRAJECTORIES,
              per_loop: int = SPOT_ATTEMPTS) -> list[tuple[Pack, dict, int]]:
    """The spot-read's rows, (pack, loop entry, attempt): the drawn loops in the draw's order (``spot_loops``), each
    loop's drawn attempts in attempt order (``spot_attempts``)."""
    return [(p, e, a) for p, e in spot_loops(packs, size) for a in spot_attempts(p, e, per_loop)]


def row_id(p: Pack, e: dict, a: int) -> str:
    """A spot-read row's stable id: ``<run>/<loop_id>/a<attempt, 4 digits>``."""
    return f"{p.source_run}/{e['loop_id']}/a{int(a):04d}"


def verdicts_path(run_id: str, drafts: Path = DRAFTS) -> Path:
    return Path(drafts) / f"strategy-tag-spotread-{run_id}.verdicts.csv"


def _tagged_packs(run_id: str, packs: list[Pack], out_root: Path) -> list[Pack]:
    """The packs, sorted, after checking that run ``run_id`` tagged exactly these (its meta.json's params; no unit
    record and no tag is read here)."""
    if not runner.RUN_ID_RE.match(run_id):
        raise Refused(f"run id {run_id!r}")
    meta = common._read_json(Path(out_root) / run_id / "meta.json")
    if meta is None:
        raise Refused(f"{run_id}: no strategy tagging run of that id here")
    packs = sorted(packs, key=lambda p: p.source_run)
    if (meta.get("params") or {}).get("packs") != [p.identity() for p in packs]:
        raise Refused(f"{run_id}: it tagged other packs than these")
    return packs


SPOT_HEAD = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Strategy tags: spot-read</title>
<style>body{{font-family:sans-serif;margin:1.5em;max-width:80em}}table{{border-collapse:collapse;width:100%}}
td,th{{border:1px solid #bbb;padding:.3em .5em;text-align:left;vertical-align:top}}pre{{white-space:pre-wrap}}</style>
</head><body><h1>Strategy tags: spot-read ({n} trajectories, {rows} rows, run {run_id})</h1>
<p>For the researcher only (PREREG section 6.4). Each row is one attempt with extracted code, valid or failed, in
attempt order: its row id, its author's summary line, the tagger's primary tag and its other tags, and the diff the
tagger saw (scores removed). No score, outcome or accept flag is shown. The trajectories are drawn by sha256 under the
seed string {seed}, and in each the {per_loop} attempts with code with the smallest sha256 under the seed string
{attempt_seed} (all of them in a trajectory with fewer).</p>
<p><b>Your verdicts</b> go in the verdict file {verdicts}, one line per row id. In its column <code>verdict</code>
write <code>agree</code> or <code>disagree</code> (with the row's tags); in its column <code>note</code> a free-text
note is optional. A row left empty counts as blank. Only you open that file: <code>spotcount</code> reads it in code and
prints only the counts of rows, <code>agree</code>, <code>disagree</code> and blank.</p>
<p>The twelve tags: {tags}.</p>
"""


def _write_verdict_file(out: Path, rows: list[tuple[Pack, dict, int]]) -> bool:
    """The verdict file for the researcher (UTF-8, LF): ``VERDICT_HEADER`` and one line per row, the verdict and the
    note left empty. Never overwritten: if one is there it is left as is, and False is returned."""
    if out.exists():
        return False
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(VERDICT_HEADER)
    for p, e, a in rows:
        w.writerow([row_id(p, e, a), p.source_run, e["loop_id"], int(a), "", ""])
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_bytes(buf.getvalue().encode("utf-8"))
    os.replace(part, out)
    return True


def spotread(run_id: str, packs: list[Pack], *, out_root: Path = TAG_RAW, drafts: Path = DRAFTS,
             size: int = SPOT_TRAJECTORIES, per_loop: int = SPOT_ATTEMPTS) -> dict:
    """Write the researcher's reading file into ``drafts``, and the verdict file beside it unless one is there (it is
    never overwritten); returns what the CLI prints: paths and counts only. Refused while any drawn attempt
    (``spot_rows``) is untagged; the drawn loops' other attempts need not be tagged."""
    packs = _tagged_packs(run_id, packs, out_root)
    units, drawn = common.read_units(Path(out_root) / run_id), spot_loops(packs, size)
    rows = spot_rows(packs, size, per_loop)
    missing = sum(Item(p, e, a).unit not in units for p, e, a in rows)
    if missing:
        raise Refused(f"{run_id}: {missing} of the spot-read's {len(rows)} drawn attempts are not tagged yet")
    vpath = verdicts_path(run_id, drafts)
    parts = [SPOT_HEAD.format(n=len(drawn), rows=len(rows), run_id=html.escape(run_id), seed=html.escape(SPOT_SEED),
                              per_loop=int(per_loop), attempt_seed=html.escape(SPOT_ATTEMPT_SEED),
                              verdicts=f"<code>{html.escape(_rel(vpath))}</code>",
                              tags="; ".join(f"{i}. {html.escape(t)}" for i, t in enumerate(TAGS, 1)))]
    for j, (p, e) in enumerate(drawn, 1):
        parts.append(f"<h2>{j}. {html.escape(p.source_run)} / {html.escape(e['loop_id'])}</h2>\n<table><tr>"
                     "<th>row id</th><th>summary line</th><th>primary tag</th><th>other tags</th></tr>\n")
        lines = p.lines(e)
        for a in spot_attempts(p, e, per_loop):
            u, x, rid = units[Item(p, e, a).unit], lines[a], html.escape(row_id(p, e, a))
            if u["parse"] == "ok":
                prim = f"{u['primary']}. {TAGS[u['primary'] - 1]}"
                rest = "; ".join(f"{t}. {TAGS[t - 1]}" for t in u["tags"] if t != u["primary"])
            else:
                prim, rest = f"(no tags: the reply did not parse: {u['parse']})", ""
            parts.append(f"<tr id=\"{rid}\"><td>{rid}</td><td>{html.escape(x['summary'])}</td>"
                         f"<td>{html.escape(prim)}</td><td>{html.escape(rest)}</td></tr>\n<tr><td></td>"
                         f"<td colspan=\"3\"><details><summary>diff</summary><pre>"
                         f"{html.escape(x['diff'] or EMPTY_DIFF)}</pre></details></td></tr>\n")
        parts.append("</table>\n")
    parts.append("</body></html>\n")
    out = Path(drafts) / f"strategy-tag-spotread-{run_id}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    part.write_text("".join(parts), encoding="utf-8", newline="\n")
    os.replace(part, out)
    wrote = _write_verdict_file(vpath, rows)
    return {"file": _rel(out), "trajectories": len(drawn), "attempts": len(rows), "verdicts": _rel(vpath),
            "verdicts_file": "written" if wrote else "kept (it was there; left as is)"}


def count_verdicts(path: Path, want: list[str]) -> dict[str, int]:
    """The verdict file read in code (never shown): per drawn row id (``want``) its verdict, ``agree``, ``disagree``
    or empty (blank), case-insensitive and trimmed. The columns are found by the header's names (``row_id`` and
    ``verdict``, once each); a line whose every field is empty is no row. Refused, naming counts, line numbers and the
    first missing row id only (never a note, a verdict's text or a row's content), on a drawn row id missing, a row id that is not drawn, a
    duplicate row, or any other verdict. Returns the counts of ``agree``, ``disagree`` and ``blank``."""
    rel = _rel(path)
    try:
        text = Path(path).read_bytes().decode("utf-8-sig")
    except OSError:
        raise Refused(f"the verdict file {rel} is missing or unreadable") from None
    except UnicodeDecodeError:
        raise Refused(f"the verdict file {rel} is not UTF-8 text") from None
    rdr = csv.reader(io.StringIO(text, newline=""))
    want_set, seen, counts = set(want), set(), Counter()
    unknown, dup, bad = [], [], []
    try:
        head = [h.strip().lower() for h in next(rdr, [])]
        if head.count("row_id") != 1 or head.count("verdict") != 1:
            raise Refused(f"the verdict file {rel}: its header names no single row_id and verdict column")
        i_id, i_v = head.index("row_id"), head.index("verdict")
        for row in rdr:
            if not any(c.strip() for c in row):
                continue
            rid = row[i_id].strip() if i_id < len(row) else ""
            v = row[i_v].strip().lower() if i_v < len(row) else ""
            if rid not in want_set:
                unknown.append(rdr.line_num)
            elif rid in seen:
                dup.append(rdr.line_num)
            else:
                seen.add(rid)
                if v in (*VERDICTS, ""):
                    counts[v or "blank"] += 1
                else:
                    bad.append(rdr.line_num)
    except csv.Error:
        raise Refused(f"the verdict file {rel}: line {rdr.line_num} is not CSV") from None
    missing = [r for r in want if r not in seen]
    problems = [f"{len(missing)} drawn row id(s) missing (first: {missing[0]})"] if missing else []
    problems += [f"{len(x)} {what} (first at line {x[0]})" for x, what in (
        (unknown, "row id(s) that are not drawn"), (dup, "duplicate row(s)"),
        (bad, "verdict(s) other than agree, disagree or empty")) if x]
    if problems:
        raise Refused(f"the verdict file {rel}: " + "; ".join(problems) + "; nothing was written")
    return {"agree": counts["agree"], "disagree": counts["disagree"], "blank": counts["blank"]}


def spotcount(run_id: str, packs: list[Pack], *, verdicts: Path | None = None, out_root: Path = TAG_RAW,
              drafts: Path = DRAFTS, committed: Path = COMMITTED, size: int = SPOT_TRAJECTORIES,
              per_loop: int = SPOT_ATTEMPTS, git: dict | None = None, command: str | None = None) -> dict:
    """The spot-read's counts: the rows drawn again (``spot_rows``), the verdict file (``verdicts``, by default the
    one ``spotread`` wrote) counted in code (``count_verdicts``), and ``<committed>/<run id>/spotread_counts.json``
    written. Returns the row count and the counts of ``agree``, ``disagree`` and blank (what the CLI prints), and the
    file written. No note, tag or row content goes into the output, and no unit record is read."""
    packs = _tagged_packs(run_id, packs, out_root)
    run_meta = Path(out_root) / run_id / "meta.json"  # read by _tagged_packs to check the packs
    want = [row_id(p, e, a) for p, e, a in spot_rows(packs, size, per_loop)]
    path = Path(verdicts) if verdicts is not None else verdicts_path(run_id, drafts)
    counts = count_verdicts(path, want)
    g = git if git is not None else common.git_info()
    rec = {"format": SPOTCOUNT_FORMAT, "experiment": TAGGER, "role": "exploratory (PREREG section 6.4)",
           "what": "the researcher's spot-read of the strategy tags, counted: no note, tag or row content",
           "run_id": run_id, "spot_seed": SPOT_SEED, "spot_attempt_seed": SPOT_ATTEMPT_SEED,
           "spot_trajectories": int(size), "spot_attempts": int(per_loop), "rows": len(want), **counts,
           "verdicts_sha256": _sha_file(path), "verdicts_path": _rel(path),
           "run_meta_sha256": _sha_file(run_meta), "run_meta_path": _rel(run_meta),
           "git_commit": g.get("git_commit"), "git_dirty_tracked": g.get("git_dirty_tracked"),
           "prereg_sha256": _sha_file(PREREG_FILE), "code_sha256": _module_sha256(),
           "packs": [{"manifest": _rel(p.path), **p.identity()} for p in packs],
           "command": command, "versions": {"python": sys.version.split()[0]}, "utc": records.utc_now()}
    out = Path(committed) / run_id / "spotread_counts.json"
    tmp = out.parent / "tmp"
    records.write_json(out, rec, tmp)
    with contextlib.suppress(OSError):
        tmp.rmdir()
    return {"rows": len(want), **counts, "file": _rel(out)}


# the CLI --------------------------------------------------------------------------------------------------------------
def smoke(run_id: str, settings: TagSettings | None = None, *, source_run: str = SMOKE_RUN,
          design_config: Path = SMOKE_CONFIG, only_file: Path | None = SMOKE_LOOPS, per_loop: int = SMOKE_PER_LOOP,
          roots=None, out_root: Path = TAG_RAW, pack_root: Path | None = None, git: dict | None = None, **kw) -> dict:
    """The cost smoke: the fixed pilot proposals' pack (made once, beside the packs; one already there must be of
    ``design_config`` and ``only_file``) and one session on them. Returns the exit reason, calls, tokens, cost and
    parse failures."""
    s = settings or read_settings()
    folder = Path(pack_root) if pack_root is not None else PACKS / "smoke"
    man = folder / pack_names(source_run)[1]
    if not man.exists():
        check_approved(kw.get("approved_prompt"), "the strategy tagger's cost smoke")  # before anything is written
        if not kw.get("allow_paid"):
            raise Refused("the cost smoke makes paid LLM calls; refusing without --paid")
        pack(source_run, design_config, folder, s, roots=roots, only_file=only_file, git=git)
    p = Pack(man)
    check_design(p, design_config, s, only_file)  # the fixed sample is drawn from these loops only
    res = run(run_id, [p], s, roots=roots, out_root=out_root, smoke_per_loop=per_loop, git=git, **kw)
    op = operational(run_id, roots=roots, out_root=out_root)
    return {"exit_reason": res["exit_reason"], "units": res["units"],
            **{k: op[k] for k in ("units_done", "calls", "calls_unknown_cost", "calls_failed_unbilled", "input_tokens",
                                  "output_tokens", "reasoning_tokens", "cost_usd", "usd_per_unit", "parse_failures",
                                  "parse_failure_kinds", "models_returned")}}


def _paid_args(p) -> None:
    p.add_argument("--run-id", required=True)
    p.add_argument("--settings", type=Path, default=SETTINGS_FILE)
    p.add_argument("--paid", action="store_true", help="allow paid LLM calls (after the budget check)")
    p.add_argument("--approved-prompt", default=None, help="the sha256 of the approved prompt ('prompt' prints it)")
    p.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
    p.add_argument("--max-usd", type=float, default=None, help="cap on the total recorded spend, as the gates'")
    p.add_argument("--workers", type=int, default=1, help="1-3 on the N100 (amendment B13)")
    p.add_argument("--max-minutes", type=float, default=DEFAULT_MAX_MINUTES)


def main(argv: list[str] | None = None, *, roots=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prompt", help="print the prompt's texts and version (no record is read)")
    pk = sub.add_parser("pack")
    pk.add_argument("--source-run", required=True)
    pk.add_argument("--design-config", type=Path, required=True)
    pk.add_argument("--out", type=Path, default=PACKS)
    pl = sub.add_parser("place")
    pl.add_argument("--manifest", type=Path, required=True)
    pl.add_argument("--manifest-sha256", required=True, help="the manifest's sha256 as the packing machine printed it")
    pl.add_argument("--design-config", type=Path, required=True)
    pl.add_argument("--dest", type=Path, default=PACKS)
    _paid_args(sub.add_parser("smoke"))
    r = sub.add_parser("run")
    _paid_args(r)
    r.add_argument("--pack", action="append", required=True, type=Path, help="a pack's manifest (one per source run)")
    r.add_argument("--smoke-run", default=None, help="the run id of the finished cost smoke (PREREG section 6.4)")
    r.add_argument("--max-units", type=int, default=None, help="at most this many attempts in a session")
    r.add_argument("--sessions", type=int, default=1, help="sessions back to back in this process")
    st = sub.add_parser("status")
    st.add_argument("--run-id", required=True)
    st.add_argument("--pack", action="append", type=Path, default=None)
    st.add_argument("--record", action="store_true", help="also write results/strategy-tag/<run id>/meta.json")
    sp = sub.add_parser("spotread")
    sp.add_argument("--run-id", required=True)
    sp.add_argument("--pack", action="append", required=True, type=Path)
    sc = sub.add_parser("spotcount", help="count the researcher's spot-read verdicts (prints counts only)")
    sc.add_argument("--run-id", required=True)
    sc.add_argument("--pack", action="append", required=True, type=Path)
    sc.add_argument("--verdicts", type=Path, default=None,
                    help="the verdict file (default: drafts/strategy-tag-spotread-<run id>.verdicts.csv)")
    a = ap.parse_args(argv)
    if a.cmd == "prompt":
        print(f"prompt version {PROMPT_VERSION}\n\n--- system ---\n{system_text()}\n\n--- user ---\n{USER}\n\n"
              f"--- in place of an empty diff ---\n{EMPTY_DIFF}")
        return 0
    if a.cmd == "pack":
        print(json.dumps(pack(a.source_run, a.design_config, a.out, read_settings(), roots=roots), indent=1))
        return 0
    if a.cmd == "place":
        print(json.dumps(place(a.manifest, a.manifest_sha256, a.design_config, a.dest, read_settings()), indent=1))
        return 0
    if a.cmd == "status":
        packs = [Pack(p) for p in a.pack or []]
        print(json.dumps(operational(a.run_id, roots=roots, out_root=TAG_RAW, packs=packs), indent=1))
        if a.record:
            print(json.dumps({"record": _rel(write_record(a.run_id, roots=roots, out_root=TAG_RAW))}))
        return 0
    if a.cmd == "spotread":
        print(json.dumps(spotread(a.run_id, [Pack(p) for p in a.pack], out_root=TAG_RAW, drafts=DRAFTS), indent=1))
        return 0
    if a.cmd == "spotcount":
        cmd = " ".join(["spotcount", "--run-id", a.run_id, *(x for p in a.pack for x in ("--pack", _rel(p))),
                        *(("--verdicts", _rel(a.verdicts)) if a.verdicts is not None else ())])
        res = spotcount(a.run_id, [Pack(p) for p in a.pack], verdicts=a.verdicts, out_root=TAG_RAW, drafts=DRAFTS,
                        committed=COMMITTED, command=cmd)
        print("\n".join(f"{k}: {res[k]}" for k in ("rows", "agree", "disagree", "blank")))
        return 0
    kw = dict(roots=roots, out_root=TAG_RAW, workers=a.workers, max_minutes=a.max_minutes, max_usd=a.max_usd,
              allow_paid=a.paid, approved_prompt=a.approved_prompt, prereg_version=a.prereg_version)
    s = read_settings(a.settings)
    if a.cmd == "smoke":
        res = smoke(a.run_id, s, **kw)
        print(json.dumps(res, indent=1))
        return 0 if res["exit_reason"] == "completed" else 1
    res = run_sessions(a.sessions, a.run_id, [Pack(p) for p in a.pack], s, max_units=a.max_units,
                       smoke_run=a.smoke_run, **kw)
    print(json.dumps(res, indent=1))
    return 0 if res[-1]["exit_reason"] in OK_EXITS else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Refused, EditDamaged) as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)
