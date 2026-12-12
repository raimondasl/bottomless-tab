"""Proposer diagnostic (EXPLORATORY; approved by the researcher on 2026-10-06): recorded pilot prompts are sent
again, unchanged or with a small change, to several proposer settings, every reply goes through the loop's own
extraction, sandbox and scoring path, and failure rates by cause are compared, paired on the same prompts. It
separates "the model" from "the prompt and environment" behind the pilot's failure rate.

    uv run python -m harness.diag run --run-id diag-YYYYMMDD [--source-run pilot-f1-20261006] [--source-root DIR]
        [--per-loop 10] [--variants v0,v1,...] [--frontier-prompts 20] [--calls-in-flight 4] [--dry-run]
    uv run python -m harness.diag run --run-id diag-YYYYMMDDx --sample-from diag-YYYYMMDD --variants v9s
        [--prompts N] [--calls-in-flight 4] [--dry-run]
    uv run python -m harness.diag summary --run-id diag-YYYYMMDD
    uv run python -m harness.diag reconcile (--run-id diag-YYYYMMDD | --all)
    uv run python -m harness.diag recheck --run-id diag-YYYYMMDD [--variants v4,v5,v7,v8] [--predict-factor 2.0]
        [--workers 3] [--dry-run]

A run takes hours; start it detached (the ``loops-`` prefix keeps the CPU slot pool from counting it as a ref-hpo
worker) and run the same command again to resume it:

    uv run python -m bottomless.detach start --name loops-diag -- uv run python -m harness.diag run --run-id ...

A ``STOP`` file in results/raw/diag/<run_id>/ ends it after the units in progress. Run ids start with ``diag-``. A
recheck is started the same way (``--name loops-diag-recheck``); its ``STOP`` file is in
results/raw/diag/<run_id>/recheck-<factor>/.

- **Sample** (``build_sample``, frozen in sample.json at the first run): from each loop of the source run, the
  committed attempts a >= 1 with a stored request.json, ``--per-loop`` of them at the midpoints of equal strata of the
  attempt index (no selection on outcome), with each prompt's original outcome. In sample order (``sample_order``)
  the first ``--frontier-prompts`` prompts (v4's) come first: shared round-robin over the loops, and spread over each
  loop's own sampled prompts (every other one at the defaults), so v4's subset spans the attempt index too.
- **Variants** (``VARIANTS``; messages exactly as recorded, except v1's): v0 the pilot's own request parameters
  (read from request.json), v1 v0 with the two (B) lines inserted into the system message (``insert_b``; a prompt
  without both anchors is refused for v1, never changed elsewhere), v2 v0 at reasoning effort high, v3
  gpt-oss-120b, v4 gpt-6.1-sol on the flex tier (first ``--frontier-prompts`` prompts only). Round 2 (approved by
  the researcher on 2026-10-07), every prompt: v5 DeepSeek-V4.1-Flash at effort "high", v6 MiMo-V2.6-Pro with no
  effort sent (its default thinking), v7 GLM-5.3 at "high", v8 gpt-6-luna on the flex tier at "medium"; v5i
  (DeepSeek-V4.1-Flash at the integer effort 100, the form DeepInfra's blog documents for it) is available but not in
  the default set. An integer effort passes unchanged into the request body (``llm_wire``'s builders copy the value)
  and is recorded as given (costs.csv: its string form). Calls go through ``llm.chat_with_retries`` with the
  registry's entries; these entries need not be pinned for an exploratory run, so no returned model is refused: one
  that differs from the requested model is flagged in the summary. An effort the model's provider would run as
  another one (``Provider.efforts``) is refused before any call. Round 3 (approved by the researcher on 2026-10-07,
  not in the default set): v4s, v5s, v7s and v8s are v4, v5, v7 and v8 with the speed line, (B) line 2 alone
  (``insert_speed``, at the same anchor as v1's line 2; a prompt without that anchor is refused for them, never
  changed elsewhere), v4s on v4's prompts only. The summary pairs each with its base variant on the same prompts.
- **The Haiku 5.5 test** (approved by the researcher on 2026-10-08): v9s is claude-haiku-5-5 on Anthropic's Messages
  API (provider ``anthropic``) at effort "medium" (its default, sent), max_tokens 16,000, the default tier, with the
  speed line, on every prompt; not in the default set. Adding Anthropic's request format changed the llm science
  hash, so it runs as a new run on diag-20261007's frozen sample (``--sample-from``).
- **A new run on another run's frozen sample** (``--sample-from SRC``, with ``--variants``): its sample.json holds
  SRC's prompts and specs as stored, and its prompt copies SRC's messages, each checked byte-identical against the
  prompt's hash (``load_sample_from``: a missing or differing copy refuses the run before anything is written); its
  arguments are SRC's (a different --source-run, --per-loop or --frontier-prompts is refused), and meta.json and
  sample.json record ``sample_from`` (SRC and its sample.json's sha256, which a later session must still match).
  ``--prompts N`` keeps the first N prompts in sample order (a probe, under its own run id). Otherwise it is a normal
  run (its own units.jsonl, ledger, costs.csv rows, guards, API conditions and resume). Its summary adds paired
  comparisons against SRC's ``CROSS_REFS`` (v8s, v7s, v4s, v0), read from SRC's committed units.jsonl and labelled
  cross-run with each side's run times and timing, and, for v9s, the switching rule of results/decisions.md
  (2026-10-08) against SRC's v8s: real improvements (valid, dT above the instance's delta headroom term in
  delta_floor.csv) with an exact McNemar test, the projected cost per K = 100 loop (the formula of
  analysis/diag_proposers.py, whose constants are kept equal as ``LOOP_K`` and ``LOOP_MAX_ATTEMPTS``, checked by a
  test) and the failure rates, and the verdict "switch" or "luna stays".
- **Variants added later**: a run's sample is frozen at its first session, and ``--variants`` (default: the first
  session's set; for a new run every round-1 and round-2 variant but v5i) may name other variants in a later session
  on the same run id (same source run, ``--per-loop`` and ``--frontier-prompts``). Their settings join meta.json's
  ``variants``; finished units of any variant are never called or written again, and sample.json is not rewritten.
- **Evaluation** mirrors ``Loop._attempt``: ``extract.extract`` with the loop's code cap and truncation rule, then the
  loop's own ``Loop._evaluate`` (fit, predict over the draw's full stream under the same limits and predict-time
  rule, scoring by ``loopscore``, the acceptance rule's ``would_accept``, and the purity check exactly as the loop
  samples it) on a probe ``Loop`` built from the source loop's spec, whose incumbent is the prompt's. Only F1 and F0
  loops with full scoring are supported (F3 and prefix scoring need the incumbent's per-row arrays, which the
  source records do not keep in full precision). The fit seed is the source record's (checked against the key).
  dV and dT are against the prompt's incumbent (its recorded V and T: parent minus child, as ``loopscore``).
  Prediction arrays live only in memory and are dropped after scoring.
- **The machine** (``harness/machines.py``, docs/h285-support-design.md): every reply is evaluated under the source
  loops' pinned limits (``spec.limits``, ``predict_time``, ``cv_seconds``), which are their machine's (a 285H loop's
  are the N100's times its time factor). So a paid run and a recheck refuse, before anything is written, unless this
  host is the source loops' machine (``check_machine``: ``machines.check_host`` on the one machine of the specs); the
  dry runs print the check. ``Roots.host`` stands in for this host in tests.
- **Paid-run discipline** (as ``llm_smoke``): a clean tree by the git-state rule, the red-team paid-run gate and the
  approved image before any call, the machine's one paid.lock (also refused while a live process holds the source
  root's), and the whole remaining batch's worst case within the approved piece and the M1 cap. Spend is kept in the
  budget's own format (``Accounts``): a ledger at ``budget.RAW_ROOT``/<run_id>/ledger.jsonl, which every paid
  runner's spend guard counts. Each try is a worst-case ``call_unknown`` record before it is sent (a kill during the
  call leaves it counted); when the try ends, its costs.csv row (experiment ``proposer-diagnostic``, arm = the
  variant's name, the source loop's instance, n and draw; priced from the usage, the worst case for a possibly
  billed error or a response without usage, none for an unbilled error) is committed two-phase as
  ``budget.Budget.batch`` does, so no row is written twice. A per-try guard keeps retries within the room left at
  start, each try held at the dearest model its reply could be recorded at (``try_bound``: a reply that returns
  another model the provider prices is priced at the dearer of the two; the try's worst-case record stays at the
  requested model's ``unit_bound``), and the loop's API conditions apply (``budget.ApiState``: more than 5 possibly
  billed failed tries of one variant, or 30 in a session, end the run as "api errors"). A model whose smoke calls
  have not verified that max tokens bounds its reasoning tokens is bounded at twice max tokens.
- **Resume**: a unit is (variant, prompt). A 200 body is stored (fsync) before anything parses it; a finished unit is
  appended to units.jsonl. Every paid start first reconciles every diagnostic run's ledger (``reconcile`` does it
  without a run; ``harness.runner reconcile`` settles these ledgers too, at the worst case): a pending batch is
  committed with whichever row costs.csv lacks, and a try left in flight gets its row, priced from its stored
  response if there is one, else at the worst case. On restart, finished units are skipped and a stored usable reply
  is evaluated without a call (never paid twice); a resume is refused if the science code changed since the first
  session. Tries that run out on errors that may have been billed make an ``api_error`` unit (never asked again,
  left out of the failure rates); rate limits leave the unit for a later session; a config error, a network outage,
  the budget guard, the API conditions, or infrastructure the loop would pause on end the run (Docker down and low
  disk are waited out for up to 30 minutes first).
- **Outputs**: raw replies, extracted code and error output under results/raw/diag/<run_id>/ (gitignored);
  committed results/diag/<run_id>/: meta.json, sample.json, units.jsonl (one line per unit, no reply text) and
  summary.md (``summarise``).
- **Offline recheck** (``recheck``; round 3, no API call, no key, no paid.lock): every stored reply of the named
  variants (default ``RECHECK_VARIANTS``) whose unit failed on predict_timeout is evaluated again through the same
  path (the same reply, extraction and fit seed; train, then predict over the draw's full stream, scoring, the purity
  check and the acceptance rule) with only the predict container's time limit multiplied by ``--predict-factor``:
  ``_ScaledPredict`` scales the spec's predict-time settings (``rules.predict_timeout_s``) for that one call, in
  memory; the train, purity and CV limits and every stored spec stay as they are. It takes CPU slots as a run does,
  under its own lock (results/raw/diag/<run_id>/recheck-<factor>/recheck.lock), and refuses a run whose science code
  changed since its first session, or a set of variants with no predict time-out. Each item is appended to the
  committed results/diag/<run_id>/recheck-<factor>.jsonl (resumable: finished items are skipped; a reply that fails
  before predict here, its train timed out under the recheck's load say, gets no line, so a later session evaluates it
  again), with its sessions in recheck-<factor>-meta.json; it never writes units.jsonl, costs.csv or a ledger.
  summary.md gains a section per factor ("Timed-out replies at <factor>x the predict limit").
- **The second-proposer diagnostic** (approved by the researcher on 2026-10-20, results/decisions.md D1-D9;
  ``--setup second-proposer``, ``SETUPS``): a fresh sample of 64 prompts from luna's N100 pilot
  ``pilot-luna-20261010`` (2 per loop at the midpoints of two equal strata of each loop's attempts, ``spread``; no
  selection on outcome). Its prompts already carry today's speed and 80% headroom lines (a paid session refuses a
  prompt without exactly one of each), so no variant inserts a line. Variants: v8 (R0, luna Flex medium), v7 (R1,
  GLM-5.3 high, the reference), v10 (C1, GLM-5.3 low), v11 (C2, GLM-5.3-Flash high), v5 (C3, DeepSeek-V4.1-Flash
  high), v3 (C4, gpt-oss-120b medium) and v12 (C5, Haiku 5.5 medium), and v11l, GLM-5.3-Flash low on the 8 probe
  prompts only. The setup fixes its arguments (a different value given is refused) and lets a later session run a
  subset of its variants, never another one; v10, v11, v11l, v11p and v12 run only in it.
  - **The effort probe** (D4): the first 8 prompts in sample order (``--frontier-prompts`` 8) are the probe prompts.
    ``--probe`` limits a session to v7, v10, v11 and v11l on them. Each probed candidate is paired with the same
    model at another effort (C1, GLM-5.3 low, with R1 at high; C2, GLM-5.3-Flash high, with v11l at low). Its setting
    takes effect when, on the probe prompts where both sides have a priced call, the lower-effort call has fewer
    reasoning tokens than the higher-effort one (output tokens if any call of the pair reports no reasoning count), by
    an exact one-sided sign test at p < 0.05, ties counting against (``probe_check``: 7 of 8, 6 of 6 or 5 of 5). So
    the probe shows that DeepInfra honours the effort field; for C2 it no longer catches "high" run as max (Flash's
    fallback): the twin at max, v11p, did, but its replies ran into the client time-out and tripped the API breaker
    in diag-20261020 and diag-20261021, and the researcher replaced it with the twin at low on 2026-10-21. A paid
    session that includes a probed candidate refuses until its probe says so, and the choice rule leaves out a
    candidate whose probe does not. D4 names the probe but not its rule: this rule is the implementer's, written
    before any reply exists and approved with the code.
  - **Per-run milestone and cap** (D2, D8): ``--milestone`` (default M1, every run before 2026-10-20) is stored in
    the ledger's header, meta.json and the run's frozen arguments; each ledger's own header milestone is used when
    its rows are written or settled, so another run's milestone never refuses an older ledger. ``--max-usd`` is a
    hard per-run cap ($20 in the setup): a paid start refuses unless this run's recorded spend (its costs.csv rows and
    its unbatched ledger calls) plus the remaining units' worst case fits it, and the per-try guard's room is at most
    what it leaves.
  - **The API breaker counts per unit** (the researcher's decision of 2026-10-21, after diag-20261021b's probe
    stopped on R1's time-outs): in the setup, the loop's API conditions (``budget.ApiState``) count a unit's own
    possibly billed failed tries, which its tries already bound (``providers.RetryPolicy.max_tries``), so no
    variant's or session's count ends the run; a unit whose tries all fail is an ``api_error`` unit, which D5 counts
    as a failure. What still ends a session: a config error (other 4xx), a network outage, the per-try guard and the
    per-run cap ($20), and infrastructure the loop would pause on; rate limits stay unbilled and pending. What no
    longer does: a provider failing broadly (many units' tries failing) runs on until those bounds stop it, so the
    run is watched. Every other diagnostic run keeps the loop's per-variant breaker (``api_state``).
  - **Operational only** (D5): an ``--operational-only`` run commits no outcome field. Its sample.json leaves out
    each prompt's incumbent and the source attempt's outcome, kept in results/raw/diag/<run_id>/sample-outcomes.json;
    each unit's committed units.jsonl line holds ``OPERATIONAL_KEYS`` only, and the rest of its evaluation (V, T,
    dV, dT, would-accept, the source outcome) is appended first to results/raw/diag/<run_id>/outcomes.jsonl. Its
    summary.md (``summarise_operational``) prints failure rates and kinds, API errors and client time-outs, cut
    replies, tokens, cost and call seconds, and, for the setup, the effort probe, pairs against R1, and the choice
    rule (D5, D6, D7; a candidate takes part only with a unit for every prompt and, for C1 and C2, a probe that shows
    its setting takes effect). It takes no --sample-from and no recheck, and analysis/diag_proposers.py refuses it.
- **Each try's end** (every run from 2026-10-20): the ledger's record of a try holds how it ended (the error kind,
  its seconds, and whether it ran into the client's time-out), so units.jsonl's ``try_log`` keeps it across sessions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import secrets
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bottomless.detach import RUNS
from bottomless.seeds import REPO_ROOT, fingerprint

from . import (budget, config, extract, llm, llm_smoke, machines, mounts, prompt, providers, records, rules, runner,
               streams)
from .config import LoopSpec
from .evaluator import Job, stage_rows
from .loop import WAIT_REASONS, Loop, LoopEnv, LoopPaused
from .proposer import reply_from_result
from .providers import CallParams
from .sandbox import POLL_S
from .seeds import fit_seed
from .slots import N_SLOTS, SlotPool, docker_rm, slots_root
from .starter import SCMDataSource, draw_data

EXPERIMENT = "proposer-diagnostic"
DEFAULT_MILESTONE = "M1"  # a new run's milestone unless --milestone says otherwise (every run before 2026-10-20)
SOURCE_RUN = "pilot-f1-20261006"
BOOT_SEED, BOOT_REPS, Z95 = 20261006, 10_000, 1.959963984540054
INFRA_WAIT_S, INFRA_MAX_S = 30.0, 1800.0  # docker_down / disk_low: probe every 30 s for up to 30 minutes
SUPPORTED_ARMS = ("F1", "F0")


@dataclass(frozen=True)
class Variant:
    id: str
    name: str  # costs.csv arm
    provider: str | None = None  # None: the pilot's own request parameters (request.json)
    model: str | None = None
    tier: str | None = None
    effort: str | int | None = None  # overrides the pilot's effort when set; None for a set provider: none sent
    max_tokens: int = 16000
    b_lines: bool = False
    frontier: bool = False  # only the first --frontier-prompts prompts
    round2: bool = False  # approved 2026-10-07: also paired against v4 in the summary
    default: bool = True  # in a new run's default --variants
    speed_line: bool = False  # round 3: (B) line 2 alone inserted (``insert_speed``)
    base: str | None = None  # round 3: the variant it repeats with the speed line (paired with it in the summary)

    @property
    def vs_frontier(self) -> bool:
        """Paired against v4 on its prompts in the summary: the round-2 variants and round 3's on every prompt."""
        return self.round2 or (self.speed_line and not self.frontier)


VARIANTS = {v.id: v for v in (
    Variant("v0", "ds-medium"), Variant("v1", "ds-medium-B", b_lines=True), Variant("v2", "ds-high", effort="high"),
    Variant("v3", "oss-medium", "deepinfra", providers.GPT_OSS, "default", "medium"),
    Variant("v4", "sol-flex", "openai", providers.GPT_SOL, "flex", "medium", frontier=True),
    Variant("v5", "ds41-high", "deepinfra", providers.DEEPSEEK41, "default", "high", round2=True),
    Variant("v5i", "ds41-100", "deepinfra", providers.DEEPSEEK41, "default", 100, round2=True, default=False),
    Variant("v6", "mimo", "deepinfra", providers.MIMO, "default", None, round2=True),
    Variant("v7", "glm-high", "deepinfra", providers.GLM, "default", "high", round2=True),
    Variant("v8", "luna-flex", "openai", providers.GPT_LUNA, "flex", "medium", round2=True),
    # round 3 (approved by the researcher on 2026-10-07): the same settings with the speed line alone
    Variant("v4s", "sol-flex-S", "openai", providers.GPT_SOL, "flex", "medium", frontier=True, default=False,
            speed_line=True, base="v4"),
    Variant("v5s", "ds41-high-S", "deepinfra", providers.DEEPSEEK41, "default", "high", default=False,
            speed_line=True, base="v5"),
    Variant("v7s", "glm-high-S", "deepinfra", providers.GLM, "default", "high", default=False, speed_line=True,
            base="v7"),
    Variant("v8s", "luna-flex-S", "openai", providers.GPT_LUNA, "flex", "medium", default=False, speed_line=True,
            base="v8"),
    # the Haiku 5.5 test (approved by the researcher on 2026-10-08): a new run on diag-20261007's frozen sample
    # (--sample-from), with the speed line, paired cross-run against that run's v8s by the switching rule
    Variant("v9s", "haiku-medium-S", "anthropic", providers.HAIKU, "default", "medium", default=False,
            speed_line=True),
    # the second-proposer diagnostic (approved by the researcher on 2026-10-20, results/decisions.md D4): C1, C2 and
    # C5 (C3 and C4 are v5 and v3; the references R0 and R1 are v8 and v7), and v11l, C2's twin at "low" for the
    # effort probe, on the probe prompts only (``frontier``). No line is inserted: the prompts carry the speed line.
    # v11p, the twin at "max", was the probe's until 2026-10-21 (diag-20261020, diag-20261021; kept so their records
    # keep their meaning); the researcher replaced it with v11l after its replies ran into the client time-out
    Variant("v10", "glm-low", "deepinfra", providers.GLM, "default", "low", default=False),
    Variant("v11", "glmflash-high", "deepinfra", providers.GLM_FLASH, "default", "high", default=False),
    Variant("v11p", "glmflash-max", "deepinfra", providers.GLM_FLASH, "default", "max", frontier=True,
            default=False),
    Variant("v11l", "glmflash-low", "deepinfra", providers.GLM_FLASH, "default", "low", frontier=True,
            default=False),
    Variant("v12", "haiku-medium", "anthropic", providers.HAIKU, "default", "medium", default=False))}
DEFAULT_VARIANTS = [v for v, x in VARIANTS.items() if x.default]
FRONTIER_REF = "v4"  # the round-2 variants (and round 3's on every prompt) are paired against it on its prompts
RECHECK_VARIANTS = ("v4", "v5", "v7", "v8")  # round 3's recheck: sol and the round-2 models kept (MiMo dropped)
RECHECK_EDGES = (1.0, 1.25, 1.5, 2.0, 3.0, 5.0)  # the recheck summary's bins of time needed (x the original limit)
SAME_EFFORT_REF = {"v5": "v2"}  # the earlier DeepSeek model at the same effort string ("high")
# the summary's note per round-2 variant: (weights and licence, the effort sent and what it means); sources in
# harness/providers.py (checked 2026-10-07)
MODEL_NOTES = {
    "v5": ("MIT licence", "\"high\" sent as a string; DeepInfra's blog documents reasoning_effort for this model as an "
                          "integer 1-100 (DeepSeek's benchmarks use 100) and its generic docs the strings none, low, "
                          "medium and high, so how \"high\" maps for this model is not verified (the integer form is "
                          "v5i, not in the default set)"),
    "v5i": ("MIT licence", "the integer 100, the form DeepInfra's blog documents for this model"),
    "v6": ("MIT licence", "none sent: no effort levels are documented, so the model runs at its default thinking"),
    "v7": ("the custom \"GLM-5.3 License\"", "\"high\" sent; the accepted values are low, high and max, and any other "
                                            "value, or none, runs at max"),
    "v8": ("closed weights", "\"medium\" sent, the default of none, low, medium, high, xhigh and max"),
    "v9s": ("closed weights", "\"medium\" sent, the default of low, medium, high, xhigh and max, with adaptive "
                              "thinking (on by default, sent explicitly); temperature, top_p and top_k never sent")}
# the summary's caveat on licences, as PLAN §6.5 stands since the researcher's decision of 2026-10-08 (until then it
# said primary arms use open-weight models)
LICENCE_NOTE = ("Licences differ (the round-2 models block): a model's licence, and whether its weights are "
                "published, bear on who can rerun its loops (PLAN §6.5: since 2026-10-08 the primary proposer is the "
                "closed-weight gpt-6-luna, and the second proposer, the open-weight GLM-5.3, keeps an arm others can "
                "rerun); nothing here chooses an arm.")
# the Haiku 5.5 test (2026-10-08): a --sample-from run's variants are paired cross-run against these variants of the
# source run, and the switching rule (results/decisions.md, 2026-10-08) reads v9s against the source's v8s
CROSS_REFS = ("v8s", "v7s", "v4s", "v0")
SWITCH_NEW, SWITCH_REF = "v9s", "v8s"
# the switching rule's cost formula: analysis/diag_proposers.py's (K = 100, failures do not count, at most 150
# attempts). Its constants are kept here, so diag.py's recorded hash covers them, and tests/test_diag.py checks that
# they equal that file's K and MAX_ATTEMPTS
LOOP_FORMULA_SRC = "analysis/diag_proposers.py"
LOOP_K, LOOP_MAX_ATTEMPTS = 100, 150
SWITCH_COST_X, SWITCH_FAIL_POINTS, SWITCH_P = 3, 10, 0.05  # the rule's thresholds

# the second-proposer diagnostic (approved by the researcher on 2026-10-20, results/decisions.md D1-D9) --------------
SP_SETUP = "second-proposer"
SETUPS = {SP_SETUP: {"source_run": "pilot-luna-20261010", "per_loop": 2, "frontier_prompts": 8,
                     "variants": ["v3", "v5", "v7", "v8", "v10", "v11", "v11l", "v12"],
                     "milestone": "M1", "max_usd": 20.0, "operational_only": True}}
SETUP_ONLY = ("v10", "v11", "v11p", "v11l", "v12")  # these variants run only in the second-proposer setup
# a run's frozen settings beside its sample arguments, and their values for a run that predates them
RUN_SETTINGS = {"setup": None, "milestone": DEFAULT_MILESTONE, "max_usd": None, "operational_only": False}
ROLES = {"v8": "R0", "v7": "R1", "v10": "C1", "v11": "C2", "v5": "C3", "v3": "C4", "v12": "C5",
         "v11l": "C2's probe twin", "v11p": "C2's former probe twin (max)"}
CANDIDATE_ROLES = ("C1", "C2", "C3", "C4", "C5")
CANDIDATES = ("v10", "v11", "v5", "v3", "v12")  # C1-C5
SP_REF, SP_PRIMARY, SP_CLOSED = "v7", "v8", "v12"  # R1 (the frozen setting), R0, and the closed-weight candidate
# D4's licences (prices and sources in harness/providers.py): open weights rank before closed ones (D5)
LICENCES = {"v8": ("closed weights", False), "v7": ("the custom \"GLM-5.3 License\"", True),
            "v10": ("the custom \"GLM-5.3 License\"", True), "v11": ("MIT", True), "v11p": ("MIT", True),
            "v11l": ("MIT", True),
            "v5": ("MIT", True), "v3": ("Apache-2.0", True), "v12": ("closed weights", False)}
# D5's last tie-break, nearness to the frozen setting (GLM-5.3 high): the same model, the same family, another family
NEARNESS = {"v10": 0, "v11": 1, "v5": 2, "v3": 2, "v12": 2}
# the effort probe (D4): each probed candidate's pair, (lower effort, higher effort) of one model: C1 with R1 at
# high; C2 with its twin at low (v11l; until 2026-10-21 v11p at max, ``("v11", "v11p")``)
PROBED = {"v10": ("v10", "v7"), "v11": ("v11l", "v11")}
PROBE_TWINS = ("v11l", "v11p")  # the C2 twins, current and former: probe prompts only, never a candidate
PROBE_VARIANTS = ("v7", "v10", "v11", "v11l")
PROBE_P = 0.05
# D5's choice rule (approved 2026-10-20, before any reply exists): GLM-5.3's measured in-loop cost per loop at list on
# its two 285H
# trial loops (results/decisions.md 2026-10-20, "Why"), bar 1's projected cost per loop as D5 states it (at most $2.89:
# 60 loops fit M3's $250; at most $4.33: 40 loops only), and bars 2-4
GLM_LOOP_USD = 6.85
FIT60_USD, FIT40_USD = 2.89, 4.33
BAR_FAIL, BAR_CUT = 0.25, 0.05  # at most 25% of prompts failed (cut replies and API errors included); 5% of replies cut
BAR_MEDIAN_S, BAR_TIMEOUTS = 300.0, 1  # a median call of at most 300 s, at most one call at the client's time-out
HAIKU_P = 0.05  # D6: "clear benefit" by a paired exact McNemar test on failures
TIMEOUT_SLACK_S = 5.0  # a transport error at least the client's time-out less this is a call at the time-out
# the setup's API breaker (2026-10-21): per unit, at the most tries any provider gives a call, so a unit's own tries
# never trip it and no variant or session count does
UNIT_BREAKER_TRIES = max(prov.retry.max_tries for prov in providers.REGISTRY.values())

# the (B) lines (v1), inserted verbatim after the bullets that end at these anchors
B_ANCHOR_1, B_ANCHOR_2 = "xgboost 3.4.1 (CPU).\n", "The pickled model may be at most 256 MB.\n"
B_LINE_1_APPROVED = ("- Library APIs (these versions differ from many older examples): in xgboost 3.x, "
                     "early_stopping_rounds and\n  eval_metric are constructor arguments of XGBClassifier, and fit() "
                     "accepts neither them nor callbacks; in\n  lightgbm 4.x, early stopping is the callback "
                     "lightgbm.early_stopping(n), passed as callbacks=[...] together\n  with an eval_set, and "
                     "lightgbm.train() and lightgbm.cv() no longer accept early_stopping_rounds.")
B_LINE_1 = ("- Library APIs (these versions differ from many older examples): in xgboost 3.x, "
            "early_stopping_rounds and\n  eval_metric are constructor arguments of XGBClassifier, and fit() accepts "
            "neither them nor callbacks; in\n  lightgbm 4.x, early stopping is the callback "
            "lightgbm.early_stopping(n), passed as callbacks=[...] together\n  with validation data (eval_X and "
            "eval_y in LGBMClassifier.fit(); valid_sets in lightgbm.train()), and\n  lightgbm.train() and "
            "lightgbm.cv() no longer accept early_stopping_rounds.")
B_LINE_2 = ("- For scale: on this machine, one LightGBM model with 1,000 trees of 31 leaves takes about 6 seconds per\n"
            "  20,000 rows in predict_proba, already over the budget above; an ensemble multiplies that.")
B_BULLETS = ((B_ANCHOR_1, "- Installed packages", B_LINE_1), (B_ANCHOR_2, "- fit has ", B_LINE_2))
SPEED_BULLETS = B_BULLETS[1:]  # round 3's speed line: (B) line 2 alone, at its own anchor
# line 1's claims, checked in one container of the approved image (docker run --rm -i --network none --entrypoint
# python bottomless-sandbox:dev -, a script on stdin); recorded in meta.json. The approved "together with an
# eval_set" is corrected: lightgbm.train() rejects eval_set and LGBMClassifier.fit() deprecates it.
B_CHECK = {
    "utc_date": "2026-10-06", "image_id": config.APPROVED_IMAGE_ID, "xgboost": "3.4.1", "lightgbm": "4.7.0",
    "results": {
        "XGBModel.__init__ takes early_stopping_rounds, eval_metric and callbacks": "yes",
        "XGBClassifier.fit takes early_stopping_rounds / eval_metric / callbacks": "no: TypeError for each",
        "XGBClassifier(early_stopping_rounds=5, eval_metric='logloss').fit(eval_set=[...])": "ok",
        "XGBClassifier(early_stopping_rounds=5).fit without eval_set":
            "ValueError: Must have at least 1 validation dataset for early stopping.",
        "lightgbm.early_stopping": "(stopping_rounds, first_metric_only=False, verbose=True, min_delta=0.0)",
        "LGBMClassifier.fit(eval_X=, eval_y=, callbacks=[lightgbm.early_stopping(5)])": "ok, no warning",
        "LGBMClassifier.fit(eval_set=[...], callbacks=[...])":
            "ok, with \"The argument 'eval_set' is deprecated, use 'eval_X' and 'eval_y' instead.\"",
        "lightgbm.train(valid_sets=[...], callbacks=[...])": "ok",
        "lightgbm.train(eval_set=...) / lightgbm.train(early_stopping_rounds=...)": "TypeError / TypeError",
        "lightgbm.cv(early_stopping_rounds=...) / lightgbm.cv(callbacks=[...])": "TypeError / ok"},
    "change": "line 1: 'together with an eval_set' -> 'together with validation data (eval_X and eval_y in "
              "LGBMClassifier.fit(); valid_sets in lightgbm.train())'"}

# failure causes (exploratory tags; the loop's stage and kind stay the classification): an old or misremembered
# xgboost/lightgbm API, by message (the last error lines) or as an unexpected keyword argument raised inside the
# libraries (the innermost traceback frame)
LIB_API_RE = re.compile(r"unexpected keyword argument '(early_stopping_rounds|eval_metric|callbacks|verbose_eval|"
                        r"evals_result|early_stopping)'|cannot import name '\w+' from '(xgboost|lightgbm)|"
                        r"module '(xgboost|lightgbm)[\w.]*' has no attribute|"
                        r"Must have at least \d+ validation dataset for early stopping|"
                        r"You must specify eval_X and eval_y")
LIB_FRAME_RE = re.compile(r'File "[^"]*site-packages/(xgboost|lightgbm)/')
LIB_KWARG_RE = re.compile(r"unexpected keyword argument '\w+'")
CAUSES = ("reply", "library_api", "train_error_other", "train_timeout", "predict_timeout", "predict_other",
          "cv_other")
SCORES = ("V_ll", "V_err", "T_ll", "T_err", "T_ll_se", "V2_ll", "TR_ll", "cv_ll")
EXEC_FIELDS = ("train_seconds", "predict_seconds", "predict_timeout_s", "train_rc", "predict_rc", "oom_killed",
               "launch_retries", "slot_wait_seconds", "host_score_seconds", "purity_sampled", "purity_checked",
               "purity_ok")
# an operational-only run's committed units.jsonl line (D5: failure kinds, cut replies, tokens, cost and call times):
# every other field of a unit (the scores, dV, dT, would-accept, the source attempt's outcome) goes to the raw
# outcomes file only. An allow-list, so a field added to the evaluation later stays raw until it is listed here. Left
# out too, as they can betray an outcome: purity_checked and purity_ok (every proposal the rule would accept is
# checked, ``rules.purity_plan``), failed_at (a failure at completion follows an acceptance under prefix scoring), and
# the CPU and host-scoring seconds (a purity check adds a container to an accepted proposal); meta.json's CPU total is
# summed from the raw file
OPERATIONAL_EXEC = ("train_seconds", "predict_seconds", "predict_timeout_s", "train_rc", "predict_rc", "oom_killed",
                    "launch_retries", "slot_wait_seconds")
OPERATIONAL_KEYS = frozenset(("unit", "variant", "variant_name", "prompt", "loop_id", "a", "instance_id", "n_val",
                              "draw", "calls", "tries", "cost_usd", "cost_usd_provider", "worst_case_rows", "try_log",
                              "call", "status", "failure_stage", "failure_kind", "cause", "lib_error",
                              "truncated_reply", "summary_source", "static_flags", *OPERATIONAL_EXEC,
                              "committed_utc"))
# outcome fields that never reach a committed file of an operational-only run (the tests check every committed file)
OUTCOME_KEYS = frozenset((*SCORES, "dV", "dT_ll", "would_accept", "orig", "parent", "purity_checked", "purity_ok",
                          "failed_at", "cpu_seconds", "host_score_seconds"))
SAMPLE_OUTCOMES, RAW_OUTCOMES = "sample-outcomes.json", "outcomes.jsonl"  # an operational-only run's raw-only files


class Refused(SystemExit):
    """The diagnostic refuses to start (a clear message, no traceback)."""


class Stop(Exception):
    """The run ends after the units in progress (``reason`` is meta.json's exit reason)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason


class BRefused(ValueError):
    """A system message without exactly one of a (B) anchor in its bullet: never inserted elsewhere."""


def insert_b(system: str) -> str:
    """The system message with the (B) lines after their bullets (v1)."""
    return _insert(system, B_BULLETS)


def insert_speed(system: str) -> str:
    """The system message with the speed line ((B) line 2 alone) after the time-and-size bullet (round 3's
    variants); refused (``BRefused``) where its anchor is missing, repeated or not the end of that bullet."""
    return _insert(system, SPEED_BULLETS)


def speed_refusal(messages: list[dict]) -> str | None:
    """Why a prompt cannot take the speed line (None: it can), as ``_prompt`` records the (B) lines' refusal."""
    try:
        return None if messages[0]["role"] == "system" and insert_speed(messages[0]["content"]) else \
            "no system message"
    except BRefused as e:
        return str(e)


NOT_CHECKED = "not checked"


def s_refused(p: dict) -> str | None:
    """A sampled prompt's refusal for the speed line: the sample's own (samples frozen from round 3 on), else what its
    frozen (B) check implies: both anchors found, so line 2's too (none); otherwise not known until its stored copy is
    checked (``speed_refusals``), and left out meanwhile (``NOT_CHECKED``)."""
    if "s_refused" in p:
        return p["s_refused"]
    return None if p["b_refused"] is None else f"{NOT_CHECKED} ({p['b_refused']})"


def speed_unchecked(p: dict) -> bool:
    """A prompt left out of the speed-line variants without a check of its anchor: a sample frozen before round 3,
    its (B) check failed and no stored prompt copy matches it (counted apart from the refusals)."""
    r = s_refused(p)
    return bool(r) and r.startswith(NOT_CHECKED)


def speed_refusals(sample: list[dict], raw: Path) -> None:
    """A frozen sample's speed-line refusals where its (B) check failed, from the stored prompt copies under ``raw``
    (in memory only: sample.json is never rewritten)."""
    for p in sample:
        f = Path(raw) / "prompts" / p["loop_id"] / f"a{p['a']:04d}.json"
        if "s_refused" in p or p["b_refused"] is None or not f.is_file():
            continue
        msgs = records.read_json(f)["messages"]
        if prompt.prompt_sha256(msgs) == p["prompt_sha256"]:
            p["s_refused"] = speed_refusal(msgs)


def frozen_sample(out: Path, raw: Path, outcomes: bool = False) -> dict:
    """A run's sample.json as every command reads it: a sample frozen before round 3 gets its speed-line refusals
    from the stored prompt copies under ``raw`` (``speed_refusals``, in memory), so every writer of summary.md counts
    them alike. With ``outcomes`` (a session that evaluates), an operational-only run's prompts get their incumbents
    and source outcomes back from the raw ``SAMPLE_OUTCOMES`` (in memory; refused if any is missing)."""
    frozen = records.read_json(Path(out) / "sample.json")
    speed_refusals(frozen["prompts"], raw)
    if outcomes and (frozen.get("args") or {}).get("operational_only"):
        f = Path(raw) / SAMPLE_OUTCOMES
        held = (records.read_json(f).get("prompts") or {}) if f.is_file() else {}
        lacking = [x["id"] for x in frozen["prompts"] if x["id"] not in held]
        if lacking:
            raise Refused(f"{_rel(f)} lacks the incumbents of {len(lacking)} prompts (an operational-only run keeps "
                          f"them raw only): {', '.join(lacking[:3])}{' ...' if len(lacking) > 3 else ''}")
        for x in frozen["prompts"]:
            x.update(held[x["id"]])
    return frozen


def _insert(system: str, bullets) -> str:
    for anchor, lead, line in bullets:
        if system.count(anchor) != 1:
            raise BRefused(f"anchor {anchor.strip()!r} occurs {system.count(anchor)} times")
        end = system.index(anchor) + len(anchor)
        start = system.rfind("\n- ", 0, end - 1) + 1
        env = system.find("\nENVIRONMENT\n")
        if not system.startswith(lead, start) or env < 0 or start < env:
            raise BRefused(f"anchor {anchor.strip()!r} is not the end of the ENVIRONMENT bullet {lead!r}")
        system = system[:end] + line + "\n" + system[end:]
    return system


def lib_frame(stderr: str) -> bool:
    """Whether the error output's innermost traceback frame is inside xgboost or lightgbm."""
    frames = [x for x in (stderr or "").splitlines() if x.lstrip().startswith('File "')]
    return bool(frames) and LIB_FRAME_RE.search(frames[-1]) is not None


def cause(stage: str | None, kind: str | None, stderr: str = "") -> str | None:
    """An exploratory cause tag of a failure: reply-stage failures, an old xgboost/lightgbm API (``LIB_API_RE`` in the
    error output's last lines, or an unexpected keyword argument raised inside the libraries), time-outs, and the
    rest by stage. Predict-stage errors are never ``library_api``: the loop keeps no error output for them."""
    if stage is None:
        return None
    if stage == "reply":
        return "reply"
    if kind in ("train_timeout", "predict_timeout"):
        return kind
    if stage in ("train", "cv") and kind in ("train_error", "cv_error"):
        lines = [x for x in (stderr or "").splitlines() if x.strip()]
        if LIB_API_RE.search("\n".join(lines[-5:])) or (lib_frame(stderr) and LIB_KWARG_RE.search(lines[-1])):
            return "library_api"
    return {"train": "train_error_other", "predict": "predict_other"}.get(stage, "cv_other")


def lib_error(stage: str | None, kind: str | None, stderr: str = "") -> bool:
    """A train or cv error raised inside xgboost or lightgbm (the summary counts those the tag leaves untagged)."""
    return stage in ("train", "cv") and kind in ("train_error", "cv_error") and lib_frame(stderr)


# statistics -----------------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float] | None:
    """The Wilson score interval of k successes in n."""
    if n <= 0:
        return None
    p, z2 = k / n, z * z
    centre, half = (p + z2 / (2 * n)) / (1 + z2 / n), z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value on the discordant counts (a binomial test of b against b + c at 1/2)."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired_diff(x, y, reps: int = BOOT_REPS, seed: int = BOOT_SEED) -> tuple[float, float, float] | None:
    """mean(x - y) and its 95% percentile interval from a paired bootstrap over the pairs (fixed seed)."""
    d = np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    if d.size == 0:
        return None
    means = d[np.random.default_rng(seed).integers(0, d.size, size=(reps, d.size))].mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(d.mean()), float(lo), float(hi)


# the sample -----------------------------------------------------------------------------------------------------
def spread(n: int, k: int) -> list[int]:
    """k of range(n) at the midpoints of k equal strata (all of them if k >= n)."""
    return list(range(n)) if k >= n else [(2 * i + 1) * n // (2 * k) for i in range(k)]


def interleave(groups: list[list]) -> list:
    """Round-robin over the groups by rank: any prefix covers the groups evenly."""
    return [g[r] for r in range(max(map(len, groups), default=0)) for g in groups if r < len(g)]


def sample_order(per: list[list], first: int) -> list:
    """Each loop's prompts (in attempt order) in sample order: ``first`` of them shared round-robin over the loops,
    each loop's share spread over its own prompts (``spread``), then the rest; each part round-robin over the loops.
    So the first ``first`` prompts (v4's) span the attempt index of every loop, not its early part."""
    share = [0] * len(per)
    for j in interleave([[j] * len(g) for j, g in enumerate(per)])[:first]:
        share[j] += 1
    picks = [set(spread(len(g), k)) for g, k in zip(per, share)]
    return (interleave([[x for i, x in enumerate(g) if i in s] for g, s in zip(per, picks)])
            + interleave([[x for i, x in enumerate(g) if i not in s] for g, s in zip(per, picks)]))


def build_sample(source: Path, run: str, per_loop: int, frontier: int = 0) -> tuple[list[dict], dict[str, list],
                                                                                    dict[str, dict]]:
    """(prompts in sample order, the first ``frontier`` of them v4's; their recorded messages by id; the source loops'
    specs by loop id)."""
    loops = Path(source) / run / "loops"
    if not loops.is_dir():
        raise Refused(f"no source run at {loops}")
    per, msgs, specs = [], {}, {}
    for d in sorted(p for p in loops.iterdir() if (p / "spec.json").is_file()):
        spec_json = records.read_json(d / "spec.json")
        spec = LoopSpec.from_json(spec_json)
        recs = {r["a"]: r for r in records.read_jsonl(d / "proposals.jsonl")}
        cands = [a for a in sorted(recs) if a >= 1 and (d / "attempts" / f"a{a:04d}" / "request.json").is_file()]
        rows = []
        for a in (cands[i] for i in spread(len(cands), per_loop)):
            p, m = _prompt(d / "attempts" / f"a{a:04d}", spec, recs, a)
            rows.append(p)
            msgs[p["id"]] = m
        per.append(rows)
        specs[spec.loop_id] = spec_json
    order = sample_order(per, frontier)
    for i, p in enumerate(order):
        p["rank"] = i
    return order, msgs, specs


def _prompt(ad: Path, spec: LoopSpec, recs: dict, a: int) -> tuple[dict, list]:
    req, rec = records.read_json(ad / "request.json"), recs[a]
    pid = f"{spec.loop_id}/a{a:04d}"
    call = (req.get("parameters") or {}).get("call")
    if not isinstance(call, dict) or not call.get("model"):
        raise Refused(f"{pid}: request.json has no llm call parameters")
    msgs = req["messages"]
    if prompt.prompt_sha256(msgs) != req.get("prompt_sha256"):
        raise Refused(f"{pid}: request.json's messages do not match its prompt_sha256")
    par = recs[rec["parent_attempt"]]
    stderr = (ad / "stderr.txt").read_text(encoding="utf-8", errors="replace") if (ad / "stderr.txt").is_file() else ""
    try:
        b = None if msgs[0]["role"] == "system" and insert_b(msgs[0]["content"]) else "no system message"
    except BRefused as e:
        b = str(e)
    return {"id": pid, "loop_id": spec.loop_id, "a": a, "namespace": spec.namespace, "instance_id": spec.instance_id,
            "draw": spec.draw, "n_val": spec.n_val, "arm": spec.arm, "t_next": req.get("t_next"),
            "prompt_sha256": req["prompt_sha256"], "prompt_bytes": _nbytes(msgs), "fit_seed": rec["fit_seed"],
            "params": {k: call.get(k) for k in ("provider", "model", "tier", "reasoning_effort", "max_tokens",
                                                 "temperature")},
            "parent": {k: par.get(k) for k in ("a", "V_ll", "T_ll", "cv_ll")},
            "orig": {"status": rec["status"], "failure_stage": rec.get("failure_stage"),
                     "failure_kind": rec.get("failure_kind"),
                     "cause": cause(rec.get("failure_stage"), rec.get("failure_kind"), stderr),
                     "lib_error": lib_error(rec.get("failure_stage"), rec.get("failure_kind"), stderr),
                     "V_ll": rec.get("V_ll"), "T_ll": rec.get("T_ll"), "accepted": rec.get("accepted")},
            "b_refused": b, "s_refused": speed_refusal(msgs)}, msgs


def _nbytes(messages: list[dict]) -> int:
    return sum(len(m["content"].encode("utf-8")) for m in messages)


@dataclass(frozen=True)
class Unit:
    v: Variant
    p: dict  # the sample's prompt

    @property
    def key(self) -> str:
        return f"{self.v.id}/{self.p['id']}"


def units_of(sample: list[dict], variants: list[str], frontier_prompts: int, prompts: int | None = None) -> list[Unit]:
    """Every (variant, prompt) the run makes, prompt-major; v1 skips prompts refused for the (B) lines, the speed-line
    variants those refused for the speed line (``s_refused``); with ``prompts`` (a --sample-from probe), only the
    first ``prompts`` prompts in sample order."""
    return [Unit(VARIANTS[v], p) for p in run_sample(sample, prompts) for v in variants
            if not (VARIANTS[v].frontier and p["rank"] >= frontier_prompts)
            and not (VARIANTS[v].b_lines and p["b_refused"])
            and not (VARIANTS[v].speed_line and s_refused(p))]


def run_sample(sample: list[dict], prompts: int | None) -> list[dict]:
    """The prompts a run uses: every one, or (``prompts``, a --sample-from probe) the first ``prompts`` in sample
    order."""
    return list(sample) if prompts is None else [p for p in sample if p["rank"] < prompts]


def call_for(u: Unit) -> tuple[providers.Provider, CallParams]:
    v, c = u.v, u.p["params"]
    if v.provider is None:
        return providers.get(c["provider"]), CallParams(c["model"], int(c["max_tokens"]),
                                                        v.effort or c.get("reasoning_effort"), c.get("tier"),
                                                        c.get("temperature"))
    return providers.get(v.provider), CallParams(v.model, v.max_tokens, v.effort, v.tier)


def variant_setting(v: str, sample: list[dict]) -> dict:
    """meta.json's record of a variant's request settings (the pilot's own parameters from the first prompt's)."""
    vv = VARIANTS[v]
    if vv.provider is None:
        c = sample[0]["params"]
        s = {"name": vv.name, "provider": c["provider"], "model": c["model"], "tier": c.get("tier"),
             "reasoning_effort": vv.effort or c.get("reasoning_effort"), "max_tokens": c["max_tokens"],
             "b_lines": vv.b_lines}
    else:
        s = {"name": vv.name, "provider": vv.provider, "model": vv.model, "tier": vv.tier,
             "reasoning_effort": vv.effort, "max_tokens": vv.max_tokens, "b_lines": False}
    if vv.speed_line:
        s["speed_line"] = True
    e = s["reasoning_effort"]
    effort = "effort unset" if e is None else f"{e} (integer)" if isinstance(e, int) else e
    s["setting"] = (f"{s['model']} {s['tier'] or 'default'} {effort}{' + (B) lines' * vv.b_lines}"
                    f"{' + speed line' * vv.speed_line}")
    return s


def reasoning_reported(usage: dict) -> bool:
    """Whether a response's usage carried a reasoning-token count (Chat Completions' or the Responses API's field, or
    the Messages API's ``output_tokens_details.thinking_tokens``), by the parser's own rule (``llm_wire._int``): a
    value that reads as an integer ("600", 600.0 and 0 included)."""
    for k, name in (("completion_tokens_details", "reasoning_tokens"), ("output_tokens_details", "reasoning_tokens"),
                    ("output_tokens_details", "thinking_tokens")):
        d = usage.get(k) if isinstance(usage, dict) else None
        x = d.get(name) if isinstance(d, dict) else None
        if x is None:
            continue
        try:
            int(x)
        except (TypeError, ValueError, OverflowError):
            continue
        return True
    return False


def unit_bound(u: Unit, nbytes: int) -> float:
    """One call's most: every prompt byte a token (plus the template allowance) at the dearest input rate, and max
    tokens of output (twice that for a model whose reasoning tokens are not verified to count within it)."""
    prov, p = call_for(u)
    out = p.max_tokens * (1 if prov.reasoning_in_completion.get(p.model) is True else 2)
    return llm.worst_case_usd(p.model, 1, nbytes + budget.TEMPLATE_TOKENS, out, prov)


def try_bound(u: Unit, nbytes: int) -> float:
    """What the per-try guard holds in flight for one call: the most its reply can be recorded at, a reply that returns
    another model the provider prices included (``llm.reply_bound_usd``; at least ``unit_bound``)."""
    prov, p = call_for(u)
    return llm.reply_bound_usd(p.model, nbytes + budget.TEMPLATE_TOKENS, p.max_tokens, prov)


def unit_bytes(u: Unit) -> int:
    extra = B_LINE_1 + "\n" + B_LINE_2 + "\n" if u.v.b_lines else B_LINE_2 + "\n" if u.v.speed_line else ""
    return u.p["prompt_bytes"] + len(extra.encode("utf-8"))


# the second-proposer setup ----------------------------------------------------------------------------------------
def public_prompt(p: dict) -> dict:
    """A sampled prompt as an operational-only run's sample.json holds it: without its incumbent's scores and the source
    attempt's outcome (raw only, in ``SAMPLE_OUTCOMES``)."""
    return {k: v for k, v in p.items() if k not in ("parent", "orig")}


def missing_lines(msgs: dict[str, list]) -> dict[str, list[str]]:
    """The prompts whose system message does not carry exactly one speed line (``prompt.SPEED_LINE``, the N100's) and
    exactly one 80% headroom line (``prompt.HEADROOM_LINE``): the second-proposer setup's prompts must carry both, as
    no variant inserts a line (D4)."""
    speed, head = prompt.SPEED_LINE, prompt.HEADROOM_LINE.format(pct=80)
    out: dict[str, list[str]] = {"speed": [], "headroom": []}
    for pid, m in msgs.items():
        system = m[0]["content"] if m and m[0].get("role") == "system" else ""
        if system.count(speed) != 1:
            out["speed"].append(pid)
        if system.count(head) != 1:
            out["headroom"].append(pid)
    return out


def sign_p(k: int, n: int) -> float:
    """The exact one-sided sign test: P(at least k of n) at 1/2 (1.0 for n = 0)."""
    return sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n if n else 1.0


def priced_call(u: dict | None) -> dict | None:
    """A unit's call if it reported its usage (None otherwise)."""
    c = (u or {}).get("call")
    return c if c and llm.USAGE_MISSING not in (c.get("flags") or []) else None


def probe_check(sample: list[dict], units: list[dict], frontier: int) -> dict[str, dict]:
    """The effort probe (D4), per probed candidate (``PROBED``): on the probe prompts (rank < ``frontier``) where both
    sides of its pair have a priced call, how often the lower-effort call has fewer reasoning tokens than the
    higher-effort one (output tokens if any of these calls reports no reasoning count), and the verdict: "takes
    effect" (the exact one-sided sign test at p < ``PROBE_P``, ties counting against), "not shown", "incomplete" (some
    probe prompt lacks a committed unit of either side) or "not run" (no probe prompt has both). ``low`` and ``high``
    are the pair's counts per prompt (the lower effort's, then the higher's)."""
    probe = [p["id"] for p in sample if p["rank"] < frontier]
    ev = {(u["variant"], u["prompt"]): u for u in units}
    out = {}
    for cand, (lo, hi) in PROBED.items():
        have = [(ev.get((lo, s)), ev.get((hi, s))) for s in probe]
        missing = sum(x is None or y is None for x, y in have)
        pairs = [(x, y) for x, y in ((priced_call(x), priced_call(y)) for x, y in have) if x and y]
        counted = bool(pairs) and all(c.get("reasoning_reported") is True for pr in pairs for c in pr)
        key = "reasoning_tokens" if counted else "output_tokens"
        lower = sum((x.get(key) or 0) < (y.get(key) or 0) for x, y in pairs)
        p = sign_p(lower, len(pairs))
        verdict = ("not run" if probe and missing == len(probe) else "incomplete" if missing
                   else "takes effect" if p < PROBE_P else "not shown")
        out[cand] = {"pair": (lo, hi), "prompts": len(probe), "missing": missing, "pairs": len(pairs),
                     "lower": lower, "measure": key, "p": p, "verdict": verdict,
                     "low": [x.get(key) for x, _ in pairs], "high": [y.get(key) for _, y in pairs]}
    return out


# paths ----------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Roots:
    """Where a diagnostic reads and writes (tests override it)."""
    out: Path = REPO_ROOT / "results" / "diag"
    raw: Path = REPO_ROOT / "results" / "raw" / "diag"
    source: Path = budget.RAW_ROOT  # --source-root's default
    loops_raw: Path = budget.RAW_ROOT  # paid.lock and every paid run's ledger
    costs_csv: Path = llm.COSTS_CSV
    env_file: Path = REPO_ROOT / ".env"
    redteam: Path = runner.REDTEAM_ROOT
    local: Path | None = None
    mount: Path | None = None
    runs_dirs: tuple = (RUNS,)
    disk_floor_gb: float = runner.DISK_FLOOR_GB
    delta_csv: Path = rules.DELTA_FLOOR_CSV  # the frozen delta headroom terms (the switching rule's real improvements)
    host: dict | None = None  # the host the machine check sees (``runner.Roots.host``); None: this machine


def _git_state() -> dict:
    from .gitstate import GitStateError, git_state

    try:
        return git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "error": str(e)}


def _rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return runner.scrub(str(p))


# spend ----------------------------------------------------------------------------------------------------------
def ledger_path(roots: Roots, run_id: str) -> Path:
    return Path(roots.loops_raw) / run_id / budget.LEDGER


def run_spend(roots: Roots, run_id: str) -> float:
    """This run's recorded spend by ``harness.budget``'s rule (the per-run cap's measure): its costs.csv rows (each the
    larger of list and billed) and its ledger's billed calls not in a committed batch whose rows costs.csv holds."""
    csv_path = Path(roots.costs_csv)
    total = sum(budget.row_spend(r) for r in llm.csv_rows(csv_path) if r.get("run_id") == run_id)
    path = ledger_path(roots, run_id)
    if path.is_file():
        led = budget.Ledger(path, owner=False)
        lost = set(led.lost_batches(budget.csv_tokens(csv_path)))
        total += sum(budget.cost(c) for c in led.unbatched(for_spend=True, lost=lost))
    return total


def diag_ledgers(roots: Roots) -> dict[str, budget.Ledger]:
    """Every diagnostic run's ledger under the paid runs' ledger root (read only), by run id."""
    out = {}
    for p in budget.ledger_paths(roots.loops_raw):
        led = budget.Ledger(p, owner=False)
        if (led.header or {}).get("experiment") == EXPERIMENT:
            out[p.parent.name] = led
    return out


def api_state(settings: dict) -> tuple[budget.ApiState, str]:
    """A session's API conditions (``budget.ApiState``) and how they count: the second-proposer setup's per unit
    (``UNIT_BREAKER_TRIES`` per unit, no session limit: a unit whose tries all fail becomes an ``api_error`` unit and
    the run goes on); every other run's per variant, as the loop counts per loop (more than 5 possibly billed failed
    tries of a variant, or 30 in a session, end the run as "api errors")."""
    if settings.get("setup") == SP_SETUP:
        return budget.ApiState(max_loop_failures=UNIT_BREAKER_TRIES, max_session_failures=math.inf), "per-unit"
    return budget.ApiState(), "per-variant"


class Accounts:
    """A diagnostic run's spend in the budget's own format (owned under paid.lock): its ledger is counted by every
    paid runner's spend guard (``budget.spend_summary``). A try is a worst-case ``call_unknown`` record before it is
    sent; ``settle`` commits its costs.csv row two-phase (``batch_pending`` with the row, the row appended,
    ``batch_committed``; the pending record also holds the try's outcome and how it ended), so a row reaches costs.csv
    once. The ledger's header holds the run's milestone and its per-run cap (``max_usd``; absent: none); a new ledger
    takes ``milestone`` (required) and ``max_usd``, an existing one keeps its header's, and refuses different ones
    given (``None``: whatever the header holds, as every other run's reconciliation reads it)."""

    def __init__(self, path: Path, run_id: str, costs_csv: Path, milestone: str | None = None,
                 max_usd: float | None = None):
        self.path, self.run_id, self.costs_csv = Path(path), run_id, Path(costs_csv)
        self.lock = threading.Lock()
        self.ledger = budget.Ledger(self.path)
        h = self.ledger.header
        if h is None:
            if milestone is None:
                raise Refused(f"{_rel(self.path)} has no header, and no milestone was given for it")
            self.ledger.append({"type": "run", "run_id": run_id, "milestone": milestone, "experiment": EXPERIMENT,
                                "utc": records.utc_now(), **({"max_usd": max_usd} if max_usd is not None else {})})
        elif h.get("experiment") != EXPERIMENT or not h.get("milestone"):
            raise Refused(f"{_rel(self.path)} is not a {EXPERIMENT} ledger with a milestone")
        elif milestone is not None and (h.get("milestone"), h.get("max_usd")) != (milestone, max_usd):
            raise Refused(f"{_rel(self.path)} is milestone {h.get('milestone')} with run cap {h.get('max_usd')}, not "
                          f"{milestone} with {max_usd}")
        self.milestone, self.max_usd = self.ledger.header["milestone"], self.ledger.header.get("max_usd")
        self.git = llm.git_commit()
        self.outcomes = self._outcomes()

    def _outcomes(self) -> dict:
        """(unit, try) -> the committed try's kind, spend and end (``settle``'s ``end``; absent before 2026-10-20 and
        for a try settled by reconciliation); a batch made by ``harness.runner reconcile`` (no unit fields) holds
        worst cases."""
        led, out = self.ledger, {}
        for bid in led.committed:
            b = led.pending.get(bid)
            if b is None:
                continue
            if "unit" in b:
                out[(b["unit"], b["try"])] = {k: b.get(k) for k in ("kind", "cost_usd", "cost_usd_provider", "end")}
                continue
            for c in (led.calls[cid] for cid in b["call_ids"]):
                out[(c["unit"], c["try"])] = {"kind": "unknown" if c["type"] == "call_unknown" else "call",
                                              "cost_usd": budget.cost(c),
                                              "cost_usd_provider": c.get("cost_usd_provider")}
        return out

    def tries(self, loop_id: str, a: int) -> list[int]:
        return [r["try"] for r in self.ledger.attempt(loop_id, a)]

    def unit_tries(self, key: str) -> list[dict]:
        with self.lock:
            return [o for (k, _), o in sorted(self.outcomes.items()) if k == key]

    def try_log(self, key: str) -> list[dict]:
        """units.jsonl's record of each settled try of a unit, in order: its kind (call, unbilled, unknown) and how it
        ended (``settle``'s ``end``: none for a try settled by reconciliation or before 2026-10-20)."""
        with self.lock:
            return [{"try": t, "kind": o["kind"], **(o.get("end") or {})}
                    for (k, t), o in sorted(self.outcomes.items()) if k == key]

    def settle(self, rec: dict, result: llm.CallResult | None = None, error: llm.LLMError | None = None,
               fault=None, end: dict | None = None) -> dict:
        """Commit one try's row: priced from the result's usage; none for an unbilled error; else the worst case (a
        possibly billed error, a response without usage, a try with neither: a kill during the call). ``end`` (how the
        try ended: its error kind, seconds and whether it ran into the client's time-out) is kept in the pending
        record."""
        if result is not None and llm.USAGE_MISSING not in result.flags:
            r = result
            row = {**rec, "type": "call", "model_returned": r.model_returned, "service_tier": r.service_tier,
                   "reasoning_effort": r.reasoning_effort, "input_tokens": r.input_tokens,
                   "cached_input_tokens": r.cached_input_tokens, "output_tokens": r.output_tokens,
                   "reasoning_tokens": r.reasoning_tokens, "cost_usd_list": r.cost_usd_list,
                   "cost_usd_provider": r.cost_usd_provider,
                   "cost_usd": max(r.cost_usd_list, r.cost_usd_provider or 0.0),
                   "problem": r.problem, "flags": list(r.flags), "tier_mismatch": bool(r.tier_mismatch)}
            kind = "call"
        elif error is not None and not error.maybe_billed:
            row, kind = None, "unbilled"
        else:
            row = {**rec, "problem": result.problem if result is not None else None,
                   "flags": list(result.flags) if result is not None else []}
            kind = "unknown"
        with self.lock:
            bid = "b" + uuid.uuid4().hex[:12]
            rows = budget.batch_rows([row], self.run_id, self.milestone, bid, 0.0, self.git) if row else []
            out = {"kind": kind, "cost_usd": sum(budget.row_spend(x) for x in rows),
                   "cost_usd_provider": row.get("cost_usd_provider") if row else None,
                   **({"end": end} if end is not None else {})}
            self.ledger.append({"type": "batch_pending", "batch_id": bid, "loop_id": rec["loop_id"],
                                "call_ids": [rec["call_id"]], "rows": rows, "unit": rec["unit"], "try": rec["try"],
                                **out, "utc": records.utc_now()})
            if rows:
                budget.append_rows(self.costs_csv, rows)
            if fault is not None:
                fault("after_row", rec["unit"])
            self.ledger.append({"type": "batch_committed", "batch_id": bid, "utc": records.utc_now()})
            self.outcomes[(rec["unit"], rec["try"])] = out
        return out

    def reconcile(self, raw: Path, fault=None) -> int:
        """What a stopped session left: each pending batch committed after appending whichever of its rows costs.csv
        lacks; each try left in flight settled, priced from its stored response (under ``raw``) if there is one.
        Returns the tries settled."""
        n = 0
        with self.lock:
            for bid, b in self.ledger.open_batches():
                have, rows = budget.rows_present(self.costs_csv, bid), b["rows"]
                missing = [x for j, x in enumerate(rows, 1) if budget.row_token(bid, j, len(rows)) not in have]
                if missing:
                    budget.append_rows(self.costs_csv, missing)
                self.ledger.append({"type": "batch_committed", "batch_id": bid, "utc": records.utc_now(),
                                    "source": "reconciled", "rows_appended": len(missing)})
                n += 1
            self.outcomes = self._outcomes()
        for rec in self.ledger.unbatched():
            f = Path(raw) / rec["response"]
            try:
                result = llm.result_from_stored(records.read_json(f)) if f.is_file() else None
            except Exception:  # an unreadable stored response: the worst case
                result = None
            self.settle(rec, result=result, fault=fault)
            n += 1
        return n


def reconcile_runs(roots: Roots, run_ids: list[str]) -> dict:
    """Settle diagnostic runs' ledgers (the caller holds paid.lock), each under its run.lock; a run held by a live
    process is skipped."""
    out = {}
    for rid in run_ids:
        path, lock = ledger_path(roots, rid), Path(roots.raw) / rid / "run.lock"
        if not path.is_file():
            out[rid] = "no ledger"
            continue
        lock.parent.mkdir(parents=True, exist_ok=True)
        if not records.take_lock(lock, purpose="diag reconcile", run_id=rid):
            out[rid] = f"skipped: held by {records.lock_holder(lock)}"
            continue
        try:
            out[rid] = Accounts(path, rid, roots.costs_csv).reconcile(Path(roots.raw) / rid)
        finally:
            records.close_jsonl(path)
            records.release_lock(lock)
    return out


class _NoProposer:
    """The probe loop's proposer: the diagnostic proposes, the loop only evaluates."""
    kind, needs_prompt = "diag", False


@dataclass
class _Draw:
    dd: object
    stream: streams.Stream


def try_end(error: llm.LLMError, seconds: float, timeout_s: float) -> dict:
    """How a failed try ended (``Accounts.settle``'s ``end``): its error kind and HTTP status, its seconds from just
    before the request was sent, and whether it ran into the client's time-out: a transport error (after sending) at
    least the provider's HTTP time-out for the tier less ``TIMEOUT_SLACK_S``, or one that names a time-out."""
    text = str(error).lower()
    hit = error.kind == "transport" and (seconds >= timeout_s - TIMEOUT_SLACK_S or "timed out" in text
                                         or "timeouterror" in text)
    return {"error_kind": error.kind, "status": error.status, "seconds": round(seconds, 3), "client_timeout": hit,
            "timeout_s": timeout_s}


class _Tries(llm.TryHooks):
    """One unit's tries, as the loop's commit protocol (§8.3): the API conditions and the spend guard, then the try's
    worst-case ledger record; the 200 body stored (fsync) before anything parses it; the costs.csv row as soon as
    the try ends."""

    def __init__(self, run: "Run", u: Unit, prov: providers.Provider, p: CallParams, nbytes: int):
        self.run, self.u, self.prov, self.p, self.nbytes = run, u, prov, p, nbytes
        # held by the guard: the dearest model a reply could be recorded at; the try's worst-case record (a kill, a
        # possibly billed error, no usage): the requested model's bound
        self.bound, self.worst = try_bound(u, nbytes), unit_bound(u, nbytes)
        self.held, self.ud, self.recs, self.t0 = set(), run.udir(u), {}, {}

    def before_try(self, i: int) -> None:
        reason = self.run.api.stop_reason()
        if reason:
            raise budget.SoftStop(reason)
        self.run.guard(self.bound)
        self.held.add(i)
        self.recs[i] = self.run.mark_try(self.u, i, self.prov, self.p, self.worst)
        self.run.fault("after_request", self.u.key)
        self.t0[i] = time.monotonic()

    def on_body(self, i: int, body: dict, seconds: float) -> None:
        records.write_json(self.ud / f"response-{i}.json",
                           llm.stored_response(i, body, seconds, self.p, self.prov, None, self.nbytes), self.run.tmp)
        self.run.fault("after_response", self.u.key)

    def on_result(self, i: int, result) -> None:
        if result.problem == "bad_response":
            self.run.api.failure(self.run.breaker_key(self.u))
        self.run.settle(self.recs[i], result=result,
                        end={"error_kind": None, "seconds": round(result.seconds, 3), "client_timeout": False,
                             "problem": result.problem, "finish_reason": result.finish_reason})

    def on_error(self, i: int, error) -> None:
        if error.maybe_billed:
            self.run.api.failure(self.run.breaker_key(self.u))
        seconds = time.monotonic() - self.t0.get(i, time.monotonic())
        self.run.settle(self.recs[i], error=error, end=try_end(error, seconds, self.prov.timeout(self.p.tier)))

    def end_try(self, i: int) -> None:
        if i in self.held:
            self.held.discard(i)
            self.run.release(self.bound)


class _Probe:
    """Evaluating stored replies as the loop does, shared by a diagnostic run's session and the offline recheck: the
    draws' data and streams, the CPU slots, a probe loop per variant, infrastructure waits and the STOP file. ``raw``
    holds the events, the extracted code and error output, and the probe loops; ``env_id`` names a variant's probe
    loop environment; ``holder`` prefixes the slot holders."""

    def __init__(self, run_id: str, roots: Roots, raw: Path, specs: dict, data, evaluator, *, label: str,
                 env_id: str, holder: str, fault=None, sleep=time.sleep):
        self.run_id, self.roots, self.raw, self.label = run_id, roots, Path(raw), label
        self.env_id, self.holder = env_id, holder
        self.data, self.evaluator = data, evaluator
        self.specs = {k: LoopSpec.from_json(v) for k, v in specs.items()}
        self._fault, self.sleep = fault, sleep
        self.tmp = self.raw / "tmp"
        self.local = config.local_root(roots.local)
        self.mount = mounts.mount_root(roots.mount, roots.local)
        self.token = secrets.token_hex(4)
        fake = getattr(evaluator, "name", "") == "fake-sandbox"
        self.slots = SlotPool(slots_root(roots.local), token=self.token, runs_dirs=roots.runs_dirs,
                              remove_container=runner.remove_fake_container if fake else docker_rm,
                              on_event=self.event)
        self._lock, self._ctx_lock = threading.Lock(), threading.Lock()
        self.contexts: dict[tuple, _Draw] = {}
        self.stop_reason: str | None = None

    # logs -------------------------------------------------------------------------------------------------------
    def fault(self, point: str, key: str) -> None:
        if self._fault is not None:
            self._fault(point, key)

    def event(self, rec: dict) -> None:
        try:
            records.append_jsonl(self.raw / "events.jsonl", {"utc": records.utc_now(), **rec})
        except Exception as e:  # best effort: never raises into a worker
            print(f"warning: event not logged ({type(e).__name__})", file=sys.stderr)

    def udir(self, u: Unit) -> Path:
        return self.raw / "u" / u.v.id / u.p["loop_id"] / f"a{u.p['a']:04d}"

    # draws ------------------------------------------------------------------------------------------------------
    def context(self, p: dict) -> _Draw:
        """The draw's data and stream (as the runner prepares them; built once, inside a CPU slot)."""
        k = (p["namespace"], p["instance_id"], p["draw"])
        with self._ctx_lock:
            if k not in self.contexts:
                specs = [s for s in self.specs.values() if (s.namespace, s.instance_id, s.draw) == k]
                with self.slots.acquire(holder=f"{self.holder}-prepare-{k[1]}"):
                    inst = self.data.instance(k[1])
                    priv_X, P, err = self.data.private(inst)
                    src = SCMDataSource(inst, self.data.key, k[0], k[2], priv_X, P, err, self.data.layout)
                    dd, X_all = draw_data(src, self.data.key, max(s.shadow_R * s.n_val for s in specs))
                    del priv_X
                    stream, rebuilt = streams.open_stream(self.data.key, k[0], k[1], k[2], dd.card_hash,
                                                          dd.inputs_sha256, lambda: X_all, self.label,
                                                          self.data.layout, streams.streams_root(self.roots.local,
                                                                                                 self.roots.mount))
                    del X_all
                bad = [s.loop_id for s in specs if s.card_hash != dd.card_hash]
                if bad:
                    raise Stop("error", f"the card hash differs from the source specs of {bad}")
                self.event({"event": "stream", "stream": stream.name, "rebuilt": rebuilt})
                self.contexts[k] = _Draw(dd, stream)
            return self.contexts[k]

    def release_streams(self) -> None:
        for c in self.contexts.values():
            try:  # kept: the source run may still predict from it
                streams.release(c.stream, self.label, delete=False)
            except Exception as e:
                self.event({"event": "stream_release_failed", "error": f"{type(e).__name__}: {e}"})

    # evaluation -------------------------------------------------------------------------------------------------
    def evaluate(self, u: Unit, r: llm.CallResult, i: int) -> dict:
        """Loop._attempt's path for the reply: extraction, then the probe loop's evaluation (reply-stage failures
        need no container)."""
        spec, p = self.specs[u.p["loop_id"]], u.p
        reply = reply_from_result(r, i)
        ex = extract.extract(reply.content, reply.finish_reason, spec.code_max_bytes, spec.truncated_reply_valid)
        out = {"truncated_reply": ex.truncated_reply, "summary_source": ex.summary_source,
               "static_flags": ex.static_flags}
        if not ex.ok:
            return {**out, "status": "failed", "failure_stage": "reply", "failure_kind": ex.kind, "cause": "reply"}
        ud = self.udir(u)
        records.write_atomic(ud / "train.py", ex.code, self.tmp)
        ctx = self.context(p)
        env = LoopEnv(f"{self.env_id}.{u.v.id}", self.raw / "probe" / u.v.id, self.local, ctx.dd, ctx.stream, None,
                      self.data.key, self.evaluator, self.slots, on_event=self.event, mount=self.mount)
        lp = Loop(spec, env, _NoProposer())
        lp.inc_rec, lp.inc_rows = dict(p["parent"]), None  # the prompt's incumbent (its recorded V; no row arrays)
        a = p["a"]
        job = Job(label=spec.loop_id, a=a, seed=int(p["fit_seed"]), train=ctx.dd.train, n_classes=ctx.dd.n_classes,
                  stream=ctx.stream, limits=spec.limits, predict_time=spec.predict_time, cv_seconds=spec.cv_seconds,
                  artifact_dir=lp.art_root / lp.art_name(a), code=extract.executed_text(ex.code, spec.epilogue))
        while True:
            try:
                with self.slots.acquire(holder=f"{self.holder}/{u.key}") as slot:
                    o = lp._evaluate(job, slot, a)
                    o.x["slot_wait_seconds"] = slot.wait_seconds
                    self.evaluator.end(o.handle, keep_artifact=False)
                break
            except LoopPaused as e:
                if e.reason not in WAIT_REASONS.values():
                    raise Stop(f"paused: {e.reason}", str(e)) from None
                self.infra_wait(e.reason, str(e))
        if o.stderr:
            records.write_atomic(ud / "stderr.txt", o.stderr, self.tmp)  # raw only
        f, x = o.fields, o.x
        out.update(status=o.status, failure_stage=o.stage, failure_kind=o.kind, failed_at=o.failed_at,
                   cause=cause(o.stage, o.kind, o.stderr), lib_error=lib_error(o.stage, o.kind, o.stderr),
                   would_accept=o.would_accept,
                   cpu_seconds=(x.get("cpu") or 0.0) + (x.get("host_score_seconds") or 0.0),
                   **{k: f.get(k) for k in SCORES}, **{k: x.get(k) for k in EXEC_FIELDS})
        if f.get("V_ll") is not None and p["parent"].get("V_ll") is not None:
            out.update(dV=p["parent"]["V_ll"] - f["V_ll"], dT_ll=p["parent"]["T_ll"] - f["T_ll"])
        return out  # o (its predictions and per-row arrays) is dropped here

    def infra_wait(self, reason: str, detail: str) -> None:
        """docker_down or disk_low: wait, probing, for up to INFRA_MAX_S, then end the run (the reply stays stored)."""
        ev, deadline = self.evaluator, time.monotonic() + INFRA_MAX_S
        self.event({"event": "infra_wait", "reason": reason, "detail": runner.scrub(detail)[:300]})
        while time.monotonic() < deadline:
            if self.halted():
                raise Stop(self.stop_reason or "stopped by request")
            self.sleep(INFRA_WAIT_S)
            if reason == "docker" and getattr(ev, "probe", lambda: True)():
                getattr(ev, "recover", lambda: None)()
                return
            if reason == "disk" and getattr(ev, "disk_short", lambda: None)() is None:
                return
        raise Stop("docker unavailable" if reason == "docker" else "disk low", detail)

    def halted(self) -> bool:
        if self.stop_reason is None and (self.raw / "STOP").exists():
            self.stop_reason = "stopped by request"
        return self.stop_reason is not None


class Run(_Probe):
    """One session of a diagnostic run (paid.lock and run.lock held by ``main``)."""

    def __init__(self, a, roots: Roots, sample: list[dict], specs: dict, units: list[Unit], data, evaluator,
                 keys: dict, git: dict, fault=None, sleep=time.sleep, settings: dict | None = None):
        super().__init__(a.run_id, roots, Path(roots.raw) / a.run_id, specs, data, evaluator, label=f"diag-{a.run_id}",
                         env_id=a.run_id, holder="diag", fault=fault, sleep=sleep)
        self.a, self.sample, self.units = a, sample, units
        self.keys, self.git = keys, git
        self.settings = {**RUN_SETTINGS, **(settings or {})}
        self.out = Path(roots.out) / a.run_id
        self.calls = threading.BoundedSemaphore(a.calls_in_flight)
        self.spent = self.in_flight = 0.0
        self.room = 0.0
        self.api, self.breaker = api_state(self.settings)  # the loop's API conditions (§7.2): per variant or unit
        self.acct = Accounts(ledger_path(roots, a.run_id), a.run_id, roots.costs_csv, self.settings["milestone"],
                             self.settings["max_usd"])
        self.done = {r["unit"] for r in records.read_jsonl(self.out / "units.jsonl")}

    # spend ------------------------------------------------------------------------------------------------------
    def guard(self, bound: float) -> None:
        """The hard guard before each try: this session's settled spend, the bounds in flight and this try's bound
        within the room the approved piece, the run's milestone cap and its per-run cap left at start."""
        with self._lock:
            if self.spent + self.in_flight + bound > self.room:
                raise llm.BudgetExceeded(f"this session's spend ${self.spent:.4f} + in flight ${self.in_flight:.4f} + "
                                         f"${bound:.4f} would pass the room ${self.room:.4f} left at start")
            self.in_flight += bound

    def release(self, bound: float) -> None:
        with self._lock:
            self.in_flight = max(self.in_flight - bound, 0.0)

    def breaker_key(self, u: Unit) -> str:
        """What a possibly billed failure counts against: the unit (the setup's per-unit breaker) or its variant."""
        return u.key if self.breaker == "per-unit" else u.v.id

    @staticmethod
    def ledger_loop(u: Unit) -> str:
        """The unit's loop id in the ledger (call ids ``<variant>.<source loop>/a<a>/<try>``)."""
        return f"{u.v.id}.{u.p['loop_id']}"

    def mark_try(self, u: Unit, i: int, prov: providers.Provider, p: CallParams, bound: float) -> dict:
        """Try i's worst-case ledger record, before it is sent (``budget.Budget.record_unknown``'s fields, so
        ``harness.runner reconcile`` can batch it too)."""
        q, lid = u.p, self.ledger_loop(u)
        rec = {"call_id": budget.call_id(lid, q["a"], i), "type": "call_unknown", "source": "in_flight",
               "run_id": self.a.run_id, "loop_id": lid, "a": q["a"], "try": i, "unit": u.key,
               "milestone": self.acct.milestone,
               "experiment": EXPERIMENT, "arm": u.v.name, "instance_id": q["instance_id"], "n_val": q["n_val"],
               "draw": f"{q['namespace']}:{q['draw']}", "provider": prov.name, "model_requested": p.model,
               "tier_requested": p.tier, "reasoning_effort": p.reasoning_effort or "unset", "max_tokens": p.max_tokens,
               "price_source_date": prov.price_date(p.model, p.tier), "model_returned": "", "cost_usd_list": bound,
               "service_tier": budget.dearest_tier(SimpleNamespace(provider=prov.name, model=p.model,
                                                                   max_tokens=p.max_tokens, tier=p.tier)),
               "cost_usd_provider": None, "cost_usd": bound, "flags": [],
               "response": (self.udir(u) / f"response-{i}.json").relative_to(self.raw).as_posix(),
               "utc": records.utc_now()}
        self.acct.ledger.add_call(rec)
        return rec

    def settle(self, rec: dict, result: llm.CallResult | None = None, error: llm.LLMError | None = None,
               end: dict | None = None) -> None:
        out = self.acct.settle(rec, result=result, error=error, fault=self.fault, end=end)
        with self._lock:
            self.spent += out["cost_usd"]

    def reconcile(self) -> int:
        """What a stopped session of this run left (``Accounts.reconcile``); returns the tries settled."""
        return self.acct.reconcile(self.raw, fault=self.fault)

    # one unit ---------------------------------------------------------------------------------------------------
    def messages(self, u: Unit) -> list[dict]:
        msgs = records.read_json(self.raw / "prompts" / u.p["loop_id"] / f"a{u.p['a']:04d}.json")["messages"]
        if prompt.prompt_sha256(msgs) != u.p["prompt_sha256"]:
            raise Stop("error", f"{u.p['id']}: the stored prompt copy changed")
        insert = insert_b if u.v.b_lines else insert_speed if u.v.speed_line else None
        if insert is not None:
            try:
                msgs = [{**msgs[0], "content": insert(msgs[0]["content"])}, *msgs[1:]]
            except BRefused as e:  # units_of leaves refused prompts out: never sent changed elsewhere
                raise Stop("error", f"{u.key}: {e}") from None
        return msgs

    def stored(self, u: Unit) -> tuple[llm.CallResult, int] | None:
        """The unit's stored usable reply (the last try that has one), or None."""
        for f in sorted(self.udir(u).glob("response-*.json"), key=lambda f: -int(f.stem.split("-")[1])):
            r = llm.result_from_stored(records.read_json(f))
            if r.problem is None:
                return r, int(f.stem.split("-")[1])
        return None

    def call(self, u: Unit) -> tuple[llm.CallResult, int] | None:
        """Ask for the unit's reply (the next try index after every one in the ledger); None: the tries ran out on
        errors that may have been billed (an api_error unit, never asked again)."""
        prov, p = call_for(u)
        msgs = self.messages(u)
        ud = self.udir(u)
        ud.mkdir(parents=True, exist_ok=True)
        first = max(self.acct.tries(self.ledger_loop(u), u.p["a"]) + [-1]) + 1
        hooks = _Tries(self, u, prov, p, _nbytes(msgs))
        with self.calls:
            try:
                _, i = llm.chat_with_retries(msgs, p.model, max_tokens=p.max_tokens,
                                             reasoning_effort=p.reasoning_effort, service_tier=p.tier,
                                             temperature=p.temperature, provider=prov, key=self.keys[prov.name],
                                             first_try=first, hooks=hooks, sleep=self.sleep)
            except llm.BudgetExceeded as e:
                raise Stop("budget", str(e)) from None
            except budget.SoftStop as e:  # the API conditions (per variant: more than 5 of a variant, 30 in all)
                raise Stop(e.reason, str(e)) from None
            except llm.LLMError as e:
                if e.kind == "config":
                    raise Stop("api config", str(e)) from None
                if e.kind == "network_down":
                    raise Stop("network unavailable", str(e)) from None
                if e.kind == "rate_limited":  # unbilled: left pending for a later session
                    self.event({"event": "rate_limited", "unit": u.key})
                    return "pending"
                self.event({"event": "api_error", "unit": u.key, "kind": e.kind, "detail": runner.scrub(str(e))[:300]})
                return None
        r = llm.result_from_stored(records.read_json(ud / f"response-{i}.json"))  # what a resume reads back
        return r, i

    def unit(self, u: Unit) -> str:
        """One unit to its units.jsonl line: the stored reply, else a call; then the evaluation."""
        if self.halted():
            return "skipped"
        got = self.stored(u) if self.udir(u).is_dir() else None
        if got is None:
            got = self.call(u)
            if got == "pending":
                return "pending"
        self.fault("after_reply", u.key)
        ev = {"status": "api_error"} if got is None else self.evaluate(u, *got)
        self.fault("after_eval", u.key)
        self.commit(u, got, ev)
        return ev["status"]

    def commit(self, u: Unit, got, ev: dict) -> None:
        p = u.p
        tries = self.acct.unit_tries(u.key)
        rec = {"unit": u.key, "variant": u.v.id, "variant_name": u.v.name, "prompt": p["id"], "loop_id": p["loop_id"],
               "a": p["a"], "instance_id": p["instance_id"], "n_val": p["n_val"], "draw": p["draw"],
               "calls": sum(r["kind"] != "unbilled" for r in tries), "tries": len(tries),
               "cost_usd": sum(r["cost_usd"] for r in tries),
               "cost_usd_provider": sum(r["cost_usd_provider"] or 0.0 for r in tries)
               if any(r["cost_usd_provider"] is not None for r in tries) else None,
               "worst_case_rows": sum(r["kind"] == "unknown" for r in tries), "try_log": self.acct.try_log(u.key)}
        if got is not None:
            r, i = got
            rec["call"] = {"try": i, "provider": r.provider, "model_requested": r.model_requested,
                           "model_returned": r.model_returned, "tier_requested": r.tier_requested,
                           "served_tier": r.served_tier, "priced_tier": r.service_tier,
                           "reasoning_effort": r.reasoning_effort, "max_tokens": r.max_tokens,
                           "finish_reason": r.finish_reason, "input_tokens": r.input_tokens,
                           "cached_input_tokens": r.cached_input_tokens, "output_tokens": r.output_tokens,
                           "reasoning_tokens": r.reasoning_tokens, "reasoning_reported": reasoning_reported(r.usage),
                           "reasoning_chars": len(r.reasoning_content or ""), "cost_usd_list": r.cost_usd_list,
                           "cost_usd_provider": r.cost_usd_provider, "seconds": round(r.seconds, 3),
                           "flags": list(r.flags)}
        rec.update(ev, orig=p.get("orig"), committed_utc=records.utc_now())
        if self.settings["operational_only"]:  # the outcome fields first, to the raw file; then the operational line
            hidden = {k: v for k, v in rec.items() if k not in OPERATIONAL_KEYS}
            records.append_jsonl(self.raw / RAW_OUTCOMES, {"unit": u.key, "committed_utc": rec["committed_utc"],
                                                           **hidden})
            self.fault("after_outcomes", u.key)
            rec = {k: v for k, v in rec.items() if k in OPERATIONAL_KEYS}
        records.append_jsonl(self.out / "units.jsonl", rec)
        with self._lock:
            self.done.add(u.key)

    def _work(self, u: Unit) -> str:
        """A worker's unit; a stop condition or an error ends the run for every worker at its next unit."""
        try:
            return self.unit(u)
        except Stop as e:
            with self._lock:
                self.stop_reason = self.stop_reason or e.reason
            self.event({"event": "stop", "unit": u.key, "reason": e.reason, "detail": runner.scrub(str(e))[:500]})
            return "stopped"
        except BaseException:
            with self._lock:
                self.stop_reason = self.stop_reason or "error"
            raise

    def run(self) -> str:
        todo = [u for u in self.units if u.key not in self.done]
        self.event({"event": "session_start", "todo": len(todo), "token": self.token})
        crash = None
        with ThreadPoolExecutor(max_workers=self.a.calls_in_flight, thread_name_prefix="diag") as pool:
            for f in [pool.submit(self._work, u) for u in todo]:
                try:
                    f.result()
                except BaseException as e:  # a bug or a kill: raised once every worker has stopped
                    crash = crash or e
        if crash is not None:
            raise crash
        if self.stop_reason:
            return self.stop_reason
        left = [u for u in self.units if u.key not in self.done]
        return "completed" if not left else f"incomplete: {len(left)} units pending"


# the offline recheck --------------------------------------------------------------------------------------------
class _ScaledPredict:
    """The recheck's evaluator: every call goes to the run's evaluator unchanged, except that the predict container's
    time limit is ``factor`` times the spec's predict-time rule (``rules.predict_timeout_s``: overhead + rate x rows,
    at least the floor, so scaling the three settings scales the limit). The job is scaled for that one call, in
    memory; the train, purity and CV limits come from the job as built. The predict result of the attempt in progress
    is kept per thread (``last``) for the recheck's record."""

    def __init__(self, inner, factor: float):
        self.inner, self.factor = inner, float(factor)
        self._local = threading.local()

    def __getattr__(self, name: str):
        return getattr(self.inner, name)

    @property
    def last(self) -> dict | None:
        return getattr(self._local, "predict", None)

    def reset(self) -> None:
        """Before each item: an earlier item's predict (in this thread) is never this one's."""
        self._local.predict = None

    def begin(self, job: Job, slot):
        self._local.predict = None  # a discarded attempt's predict is not this one's
        return self.inner.begin(job, slot)

    def predict(self, h, stage: str, m: int | None):
        job = h.job
        h.job = replace(job, predict_time={k: float(x) * self.factor for k, x in job.predict_time.items()})
        try:
            r = self.inner.predict(h, stage, m)
        finally:
            h.job = job
        self._local.predict = {"stage": stage, "status": r.status, "kind": r.kind, "seconds": r.seconds,
                               "timeout_s": r.timeout_s}
        return r


def recheck_path(roots: Roots, run_id: str, factor: float) -> Path:
    return Path(roots.out) / run_id / f"recheck-{recheck_tag(factor)}.jsonl"


def stored_reply(raw: Path, rec: dict) -> Path:
    """A unit's stored reply (the try its units.jsonl line used) under the run's raw folder."""
    ud = Path(raw) / "u" / rec["variant"] / rec["loop_id"] / f"a{rec['a']:04d}"
    return ud / f"response-{rec['call']['try']}.json"


def recheck_items(units: list[dict], variants: list[str]) -> list[dict]:
    """The units a recheck evaluates again: those of ``variants`` that failed on predict_timeout (units.jsonl order)."""
    return [u for u in units if u["variant"] in variants and u["status"] == "failed" and u.get("call")
            and (u.get("failure_stage"), u.get("failure_kind")) == ("predict", "predict_timeout")]


def predict_outcome(pr: dict | None) -> str:
    """The recheck's predict: finished, timed out again, failed otherwise, or not reached (train failed: no line)."""
    if pr is None:
        return "not_reached"
    return "finished" if pr["status"] == "ok" else "timed_out" if pr["kind"] == "predict_timeout" else "error"


class Recheck(_Probe):
    """One session of an offline recheck (its lock held by ``cmd_recheck``): each timed-out unit's stored reply
    evaluated again with the predict limit scaled (``_ScaledPredict``), one line per item appended to
    recheck-<factor>.jsonl. No call, no ledger, no costs.csv row, no units.jsonl line."""

    def __init__(self, a, roots: Roots, sample: list[dict], specs: dict, data, evaluator, science: dict, fault=None,
                 sleep=time.sleep):
        tag = recheck_tag(a.predict_factor)
        super().__init__(a.run_id, roots, Path(roots.raw) / a.run_id / f"recheck-{tag}", specs, data,
                         _ScaledPredict(evaluator, a.predict_factor), label=f"diag-{a.run_id}-recheck-{tag}",
                         env_id=f"{a.run_id}.recheck-{tag}", holder="diag-recheck", fault=fault, sleep=sleep)
        self.a, self.factor, self.science = a, float(a.predict_factor), science
        self.src = Path(roots.raw) / a.run_id  # the run's stored replies (read only)
        self.path = recheck_path(roots, a.run_id, self.factor)
        self.prompts = {p["id"]: p for p in sample}
        self.done = {r["unit"] for r in records.read_jsonl(self.path)}
        self.not_reached: dict[str, str] = {}  # unit -> the stage/kind it failed at before predict in this session

    def item(self, rec: dict) -> str:
        """One timed-out unit to its recheck line: its stored reply evaluated as the run did, with the scaled limit. A
        reply that fails before predict here (its train timed out under this session's load, say) answers nothing: it
        gets no line, so a later session evaluates it again (``not_reached``, in the session's meta record)."""
        if self.halted():
            return "skipped"
        p = self.prompts[rec["prompt"]]
        u, i, f = Unit(VARIANTS[rec["variant"]], p), int(rec["call"]["try"]), stored_reply(self.src, rec)
        r = llm.result_from_stored(records.read_json(f))
        if r.problem is not None:
            raise Stop("error", f"{u.key}: the stored reply {f.name} is not usable ({r.problem})")
        self.evaluator.reset()
        ev = self.evaluate(u, r, i)
        pr = self.evaluator.last
        self.fault("after_eval", u.key)
        if pr is None:
            why = f"{ev.get('failure_stage')}/{ev.get('failure_kind')}"
            self.event({"event": "recheck_not_reached", "unit": rec["unit"], "failed": why,
                        "train_seconds": ev.get("train_seconds")})
            with self._lock:
                self.not_reached[rec["unit"]] = why
            return "not_reached"
        spec = self.specs[p["loop_id"]]
        limit = rules.predict_timeout_s(stage_rows(self.context(p).stream, "full", None), **spec.predict_time)
        seen, outcome = rec.get("predict_timeout_s"), predict_outcome(pr)
        x = pr["seconds"] / limit if pr["seconds"] is not None and limit > 0 else None
        out = {"unit": rec["unit"], "variant": u.v.id, "variant_name": u.v.name, "prompt": p["id"],
               "loop_id": p["loop_id"], "a": p["a"], "instance_id": p["instance_id"], "n_val": p["n_val"],
               "draw": p["draw"], "factor": self.factor, "try": i,
               "orig": {k: rec.get(k) for k in ("status", "failure_stage", "failure_kind", "train_seconds",
                                                "predict_seconds", "predict_timeout_s")},
               "predict_limit_s": limit, "predict_limit_scaled_s": pr["timeout_s"],
               "limit_as_recorded": seen is not None and math.isclose(seen, limit, rel_tol=1e-9, abs_tol=1e-6),
               "predict": outcome,
               # the predict container's seconds over the original limit: the time needed only where predict finished;
               # a reply that timed out again is censored at the scaled limit (it needed more)
               "predict_seconds_x": x, "censored": outcome == "timed_out",
               "time_needed_x": x if outcome == "finished" else None,
               **ev, "science_hash": self.science, "committed_utc": records.utc_now()}
        records.append_jsonl(self.path, out)
        with self._lock:
            self.done.add(rec["unit"])
        return out["predict"]

    def _work(self, rec: dict) -> str:
        """A worker's item; a stop condition or an error ends the session for every worker at its next item."""
        try:
            return self.item(rec)
        except Stop as e:
            with self._lock:
                self.stop_reason = self.stop_reason or e.reason
            self.event({"event": "stop", "unit": rec["unit"], "reason": e.reason,
                        "detail": runner.scrub(str(e))[:500]})
            return "stopped"
        except BaseException:
            with self._lock:
                self.stop_reason = self.stop_reason or "error"
            raise

    def run(self, items: list[dict], workers: int) -> str:
        todo = [r for r in items if r["unit"] not in self.done]
        self.event({"event": "recheck_start", "todo": len(todo), "factor": self.factor, "token": self.token})
        crash = None
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="diag-recheck") as pool:
            for f in [pool.submit(self._work, r) for r in todo]:
                try:
                    f.result()
                except BaseException as e:  # a bug or a kill: raised once every worker has stopped
                    crash = crash or e
        if crash is not None:
            raise crash
        if self.stop_reason:
            return self.stop_reason
        left = [r for r in items if r["unit"] not in self.done]
        why = f" ({len(self.not_reached)} failed before predict in this session; a later session tries them again)" \
            if self.not_reached else ""
        return "completed" if not left else f"incomplete: {len(left)} items pending{why}"


# the summary ----------------------------------------------------------------------------------------------------
def _f(x, d: int = 4) -> str:
    return "" if x is None else f"{x:.{d}f}"


def _rate(k: int, n: int) -> str:
    ci = wilson(k, n)
    return f"{k}/{n} = {k / n:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if n else "0/0"


def _mean(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _paired_row(label: str, x: list, y: list) -> str:
    """x, y: per shared prompt, 1 if the event happened (variant, reference)."""
    n = len(x)
    if not n:
        return f"| {label} | 0 | | | | | | |"
    d = paired_diff(x, y)
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    return (f"| {label} | {n} | {sum(x) / n:.2f} | {sum(y) / n:.2f} | {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}] | {b} | "
            f"{c} | {mcnemar_exact(b, c):.3g} |")


def _rate_row(label: str, setting: str, e: list[dict], units: str = "", api: str = "") -> str:
    """A failure-rate row of ``e`` (evaluated units, or the pilot's outcomes)."""
    nf = sum(u["status"] == "failed" for u in e)
    return f"| {label} | {setting} | {units} | {api} | {len(e)} | {len(e) - nf} | {_rate(nf, len(e))} |"


def _paired_quality(evd: dict, sample: list[dict], v: str, ref: str) -> str:
    """V and T of the variant minus the reference's, on the prompts where both made a valid proposal."""
    both = [(evd[(v, p["id"])], evd[(ref, p["id"])]) for p in sample
            if evd.get((v, p["id"]), {}).get("status") == evd.get((ref, p["id"]), {}).get("status") == "valid"]
    return (f"| {v} | {len(both)} | {_f(_mean([x['V_ll'] - y['V_ll'] for x, y in both]))} | "
            f"{_f(_mean([x['T_ll'] - y['T_ll'] for x, y in both]))} |")


def _median(xs) -> float | None:
    xs = sorted(x for x in xs if x is not None)
    n = len(xs)
    return None if not n else xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


# the token-accounting note's extra sentence, only when some call's usage carried no reasoning count
UNREPORTED_NOTE = (" A call whose usage carried no reasoning count (recorded as not reported, e.g. a Messages API "
                   "reply without output_tokens_details.thinking_tokens) is recorded with 0 reasoning tokens: the "
                   "mean reasoning tokens says \"not reported\" (or how many calls were), and such calls are left "
                   "out of the < 1% visible output and most reasoning tokens columns (\"without a count\"); their "
                   "cost is unaffected, since output tokens include the reasoning.")


def _reasoning_mean(priced: list[dict]) -> str:
    """The cost table's mean reasoning tokens: over the calls whose usage carried a count (recorded True, or not
    recorded before round 2); "not reported" when none did, so a plain 0 never stands for a missing count."""
    counted = [c["reasoning_tokens"] for c in priced if c.get("reasoning_reported") is not False]
    missing = len(priced) - len(counted)
    if not missing:
        return _f(_mean(counted), 0)
    return "not reported" if not counted else f"{_f(_mean(counted), 0)} ({missing} not reported)"


def _share(cs: list[dict], key: str, test) -> str:
    """k/n of the calls whose record has ``key`` and passes ``test``; "not recorded" if none has it."""
    has = [c for c in cs if key in c]
    return f"{sum(bool(test(c[key])) for c in has)}/{len(has)}" if has else "not recorded"


def _diff_ci(x: list, y: list, d: int = 4) -> str:
    """mean(x - y) [95% paired bootstrap], or "" without pairs."""
    m = paired_diff(x, y)
    return "" if m is None else f"{m[0]:+.{d}f} [{m[1]:+.{d}f}, {m[2]:+.{d}f}]"


def _speed_quality(evd: dict, sample: list[dict], v: str, base: str) -> str:
    """A speed-line variant's valid proposals against its base's on the prompts both evaluated: each one's count,
    mean dV and dT and would-be acceptances, and the paired differences where both made a valid proposal."""
    shared = [p["id"] for p in sample if (v, p["id"]) in evd and (base, p["id"]) in evd]
    ok = {x: [evd[(x, s)] for s in shared if evd[(x, s)]["status"] == "valid"] for x in (v, base)}
    both = [(evd[(v, s)], evd[(base, s)]) for s in shared
            if evd[(v, s)]["status"] == evd[(base, s)]["status"] == "valid"
            and evd[(v, s)].get("dV") is not None and evd[(base, s)].get("dV") is not None]
    acc = {x: sum(bool(u.get("would_accept")) for u in ok[x]) for x in (v, base)}
    dv, dt = ([[x[k] for x, _ in both], [y[k] for _, y in both]] for k in ("dV", "dT_ll"))
    return (f"| {v} vs {base} | {len(shared)} | {len(ok[v])} | {len(ok[base])} | "
            f"{_f(_mean([u.get('dV') for u in ok[v]]))} | {_f(_mean([u.get('dV') for u in ok[base]]))} | "
            f"{_f(_mean([u.get('dT_ll') for u in ok[v]]))} | {_f(_mean([u.get('dT_ll') for u in ok[base]]))} | "
            f"{acc[v]} | {acc[base]} | {len(both)} | {_diff_ci(*dv)} | {_diff_ci(*dt)} |")


def recheck_tag(factor: float) -> str:
    """The factor in the recheck's file names (``recheck-<tag>.jsonl``): 2.0 -> "2", 1.25 -> "1.25"."""
    return f"{factor:g}"


RECHECK_FILE_RE = re.compile(r"recheck-(\d+(?:\.\d+)?)\.jsonl")


def read_rechecks(out: Path) -> dict[float, dict]:
    """Every recheck of a run, by factor: its records (results/diag/<run_id>/recheck-<factor>.jsonl) and its meta file
    (recheck-<factor>-meta.json: the variants asked for and the sessions; None if absent). A records file with no
    line and no meta file is skipped."""
    got = {}
    for f in sorted(Path(out).glob("recheck-*.jsonl")):
        m = RECHECK_FILE_RE.fullmatch(f.name)
        if not m:
            continue
        recs, mp = records.read_jsonl(f), f.with_name(f"recheck-{m.group(1)}-meta.json")
        meta = records.read_json(mp) if mp.is_file() else None
        if recs or meta:
            got[float(m.group(1))] = {"records": recs, "meta": meta}
    return dict(sorted(got.items()))


def _bins(factor: float) -> list[tuple[str, float, float]]:
    """The recheck summary's bins of time needed: (label, low, high], up to the factor (``_binned``: the last bin is
    open at the top)."""
    edges = [0.0] + [e for e in RECHECK_EDGES if e < factor] + [factor]
    return [(f"up to {hi:g}x" if lo == 0 else f"{lo:g}-{hi:g}x", lo, hi) for lo, hi in zip(edges, edges[1:])]


def _binned(xs: list[float], bins: list[tuple[str, float, float]]) -> list[int]:
    """Counts of ``xs`` per bin; the last bin also holds a reply that finished a little past the scaled limit (the
    sandbox reads the clock every ``POLL_S`` seconds, so a container that exits between two reads is not killed)."""
    last = len(bins) - 1
    return [sum(lo < x and (x <= hi or j == last) for x in xs) for j, (_, lo, hi) in enumerate(bins)]


def _span(start: str | None, end: str | None) -> str:
    """Two UTC timestamps (ISO, as records.utc_now) as one span to the minute."""
    if not start:
        return "not recorded"
    a = f"{start[:10]} {start[11:16]}"
    if not end:
        return f"{a}, not ended"
    return f"{a}-{end[11:16]}" if end[:10] == start[:10] else f"{a} to {end[:10]} {end[11:16]}"


def _ran(units: list[dict], v: str) -> str:
    """When a variant's units were committed (units.jsonl's committed_utc, first to last, UTC)."""
    ts = sorted(u["committed_utc"] for u in units if u["variant"] == v and u.get("committed_utc"))
    return _span(ts[0], ts[-1]) if ts else "not recorded"


def _recheck_lines(factor: float, rc: dict, units: list[dict]) -> list[str]:
    """summary.md's section of one recheck (``cmd_recheck``; ``rc``: ``read_rechecks``' records and meta): per variant
    asked for, how many timed-out replies finish predict at ``factor`` times the limit, how much time they needed,
    and the outcome of those that finish."""
    recs, rm = rc["records"], rc.get("meta") or {}
    asked, sessions = set(rm.get("variants") or []), rm.get("sessions") or []
    vs = [v for v in VARIANTS if v in asked or any(r["variant"] == v for r in recs)]
    bins, tag = _bins(factor), recheck_tag(factor)
    done = {r["unit"] for r in recs}
    tried = {k for s in sessions for k in s.get("not_reached") or {}}  # failed before predict in a session
    groups = [(v, [v]) for v in vs] + [("all", vs)] * (len(vs) > 1)
    L = [f"## Timed-out replies at {tag}x the predict limit (offline recheck)", "",
         "Evidence about the current limit, not a proposed change: loosening it would be a separate design proposal.",
         "",
         f"The stored reply of every unit of {', '.join(vs)} that failed on predict_timeout, evaluated again without "
         "an API call: the same reply, extraction and fit seed, then train, predict over the draw's full stream, "
         "scoring, the purity check and the acceptance rule as the loop runs them, with only the predict container's "
         f"time limit multiplied by {tag} (the spec's predict-time rule scaled in memory; the train, purity and CV "
         "limits unchanged). Time needed: the predict container's wall-clock seconds over the original limit (the "
         "rule's overhead + rate x rows, at least its floor), for the replies whose predict finished; a reply that "
         f"timed out again needed more than {tag}x (its record's `predict_seconds_x` is censored at the scaled limit). "
         f"The last bin also holds a reply that finished a fraction of a second past the scaled limit (the sandbox "
         f"reads the clock every {POLL_S:g} s). Not rechecked yet: timed-out units without a record (a session not "
         "run or stopped, or, in brackets, a reply that failed before predict in a recheck session, its train timed "
         f"out under that session's load, say; a later session evaluates it again). From `recheck-{tag}.jsonl`.", ""]
    if sessions:
        L += ["Recheck sessions (UTC): " + "; ".join(f"{_span(s.get('started_utc'), s.get('ended_utc'))}, "
                                                    f"{s.get('workers')} at once" for s in sessions)
              + f". The run's own evaluations ran at other times (the timing table's last column), on the same CPU "
                f"slots (at most {N_SLOTS} containers at once, shared with any other runs): a different load can move "
                "the time needed in either direction.", ""]
        last = sessions[-1].get("exit_reason")
        if last != "completed":
            L += [f"**Not complete**: the last session's exit was {last or 'not recorded (running, or killed)'}.", ""]
    L += ["| variant | timed-out units | rechecked | not rechecked yet | predict finished | timed out again | failed "
          "in predict (not a time-out) | " + " | ".join(b[0] for b in bins) + " | median time needed (finished) | "
          "most |",
          "|---|---:|---:|---:|---:|---:|---:|" + "---:|" * len(bins) + "---:|---:|"]
    for name, ws in groups:
        rs, items = [r for r in recs if r["variant"] in ws], recheck_items(units, ws)
        pend = [u["unit"] for u in items if u["unit"] not in done]
        n_tried = sum(k in tried for k in pend)
        fin = [r for r in rs if r["predict"] == "finished"]
        xs = [r["time_needed_x"] for r in fin if r["time_needed_x"] is not None]
        other = [r for r in rs if r["predict"] not in ("finished", "timed_out")]
        kinds = ", ".join(f"{k} {n}" for k, n in sorted(_count(f"{r['failure_stage']}/{r['failure_kind']}"
                                                             for r in other).items()))
        L.append(f"| {name} | {len(items)} | {len(rs)} | {len(pend)}"
                 f"{f' ({n_tried} failed before predict)' if n_tried else ''} | {len(fin)} | "
                 f"{sum(r['predict'] == 'timed_out' for r in rs)} | {len(other)}{f' ({kinds})' if kinds else ''} | "
                 + " | ".join(str(n) for n in _binned(xs, bins))
                 + f" | {_f(_median(xs), 2)} | {_f(max(xs, default=None), 2)} |")
    L += ["", f"Replies that finished predict at {tag}x: their outcome (the loop's own checks after predict; dV, dT: "
              "incumbent minus proposal, positive is better).", "",
          "| variant | predict finished | valid | failed after predict | mean V | mean T | mean dV | mean dT | "
          "would be accepted |", "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for name, ws in groups:
        rs = [r for r in recs if r["variant"] in ws]
        fin = [r for r in rs if r["predict"] == "finished"]
        ok = [r for r in fin if r["status"] == "valid"]
        bad = _count(f"{r['failure_stage']}/{r['failure_kind']}" for r in fin if r["status"] != "valid")
        L.append(f"| {name} | {len(fin)} | {len(ok)} | {sum(bad.values())}"
                 f"{' (' + ', '.join(f'{k} {n}' for k, n in sorted(bad.items())) + ')' if bad else ''} | "
                 f"{_f(_mean([r['V_ll'] for r in ok]))} | {_f(_mean([r['T_ll'] for r in ok]))} | "
                 f"{_f(_mean([r.get('dV') for r in ok]))} | {_f(_mean([r.get('dT_ll') for r in ok]))} | "
                 f"{sum(bool(r.get('would_accept')) for r in ok)} |")
    within = sum(r["predict"] == "finished" and r["time_needed_x"] is not None and r["time_needed_x"] <= 1.0
                 for r in recs)
    same = sum(r.get("limit_as_recorded") is True for r in recs)
    L += ["", f"A reply that finished within 1x timed out in the run but not here ({within} of {len(recs)}): the "
              "machine's load or the reply's own variation, not the limit, decided its original outcome. One "
              "evaluation per reply on a machine other runs may share, so a reply near a bin edge can fall on either "
              "side of it in another evaluation.", "",
          f"The original limit, recomputed from the spec's rule, equals the one the run recorded for {same} of "
          f"{len(recs)} records" + ("." if same == len(recs) else
                                    f": **{len(recs) - same} differ, so their time needed is not against the limit "
                                    "they timed out at.**"), ""]
    return L


def _count(xs) -> dict:
    got: dict = {}
    for x in xs:
        got[x] = got.get(x, 0) + 1
    return got


def _timing_row(label: str, us: list[dict], ran: str) -> str:
    ts = [u for u in us if u.get("train_seconds") is not None]
    return (f"| {label} | {len(ts)} | {_f(_median([u['train_seconds'] for u in ts]), 1)} | "
            f"{_f(_median([u.get('predict_seconds') for u in us]), 1)} | "
            f"{_f(_median([u.get('predict_timeout_s') for u in us]), 1)} | {ran} |")


def _cross_lines(meta: dict, sample: list[dict], units: list[dict], cross: dict) -> list[str]:
    """A --sample-from run's paired comparisons against the source run's variants (``CROSS_REFS``) on the prompts
    both evaluated, labelled cross-run, with each side's run times; then the switching rule (``_switch_lines``)."""
    src = cross["run_id"]
    same = {p["id"] for p in sample if cross["prompts"].get(p["id"]) == p["prompt_sha256"]}
    differ = [p["id"] for p in sample if p["id"] not in same]
    sunits = [u for u in cross["units"] if u["prompt"] in same]
    evd = {(u["variant"], u["prompt"]): u for u in units if u["status"] in ("valid", "failed") and u["prompt"] in same}
    evd.update({(f"{src}:{u['variant']}", u["prompt"]): u for u in sunits if u["status"] in ("valid", "failed")})
    mine = [v for v in VARIANTS if any(u["variant"] == v for u in units)]
    refs = [r for r in CROSS_REFS if any(u["variant"] == r for u in sunits)]
    missing = [r for r in CROSS_REFS if r not in refs]
    rec, now = cross.get("recorded_sha256"), cross.get("sample_sha256")
    sci_here = meta.get("science_hash_now") or {}
    L = [f"## Cross-run: paired against {src}'s variants", "",
         f"**Cross-run comparisons.** This run's sample is {src}'s frozen sample (its sample.json sha256 "
         f"`{(rec or 'not recorded')[:16]}` when this run copied it; now "
         + ("the same" if rec is not None and rec == now else f"**`{(now or 'missing')[:16]}`: it changed**")
         + "), and every prompt copy was checked byte-identical, but each side ran in its own session: the providers' "
           "serving, the machine's load and the code around the call may have changed in between (the llm science "
           f"hash: this run `{str(sci_here.get('llm'))[:16]}`, {src} `{str(cross['science'].get('llm'))[:16]}`), and "
           "time-outs are wall-clock limits, so compare the median predict seconds below before reading a "
           f"predict_timeout difference. {src}'s units are read from its committed units.jsonl. Paired on the prompts "
           "both evaluated (valid or failed; API-error units left out). b: this run's variant had the event and the "
           f"reference did not; c: the reverse. Bootstrap over prompts, {BOOT_REPS} resamples, seed {BOOT_SEED}; the "
           "p-values are exact McNemar, two-sided, not adjusted for the many rows.", ""]
    if differ:
        L += [f"**{len(differ)} prompts differ from the source sample's** (left out of every cross-run pair): "
              f"{', '.join(differ[:5])}{' ...' if len(differ) > 5 else ''}.", ""]
    settings = cross.get("settings") or {}
    L += ["When each ran (units committed, UTC): " + "; ".join(f"{v} {_ran(units, v)}" for v in mine)
          + (f"; {src}: " + ", ".join(f"{r} {_ran(cross['units'], r)}" for r in refs) if refs else ""), "",
          f"{src}'s variants: " + ("; ".join(f"{r} {(settings.get(r) or {}).get('setting') or variant_setting(r, sample)['setting']}"
                                             for r in refs) or "none of " + ", ".join(CROSS_REFS))
          + (f" ({', '.join(missing)} not in {src})" if missing and refs else "") + ".", ""]
    head = ["| comparison | shared prompts | rate | reference rate | difference [95% paired bootstrap] | b | c | "
            "McNemar exact p |", "|---|---:|---:|---:|---|---:|---:|---:|"]
    events = (("any failure", lambda u: u["status"] == "failed"),
              *((c, lambda u, c=c: u.get("cause") == c) for c in ("library_api", "predict_timeout", "reply")))
    L += head
    for v in mine:
        for r in refs:
            ref = f"{src}:{r}"
            shared = [p["id"] for p in sample if (v, p["id"]) in evd and (ref, p["id"]) in evd]
            L += [_paired_row(f"{v} vs {ref}: {name}", [int(fn(evd[(v, s)])) for s in shared],
                              [int(fn(evd[(ref, s)])) for s in shared]) for name, fn in events]
    L += ["", "Valid proposals on the same prompts (cross-run): each one's valid count, mean dV and dT (incumbent "
              "minus proposal, positive is better) and would-be acceptances over its own valid proposals on the shared "
              "prompts, then this run's dV and dT minus the reference's where both made a valid proposal (95% paired "
              "bootstrap).", "",
          "| pair | shared prompts | valid | reference valid | mean dV | reference mean dV | mean dT | reference mean dT | "
          "would be accepted | reference would be accepted | valid in both | dV minus reference's | "
          "dT minus reference's |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    L += [_speed_quality(evd, sample, v, f"{src}:{r}") for v in mine for r in refs]
    L += ["", "Timing (wall clock) of each side on the shared prompts:", "",
          "| variant | evaluated with a train time | median train s | median predict s | median predict limit s | "
          "ran (units committed, UTC) |", "|---|---:|---:|---:|---:|---|"]
    L += [_timing_row(v, [u for (x, _), u in evd.items() if x == v], _ran(units, v)) for v in mine]
    L += [_timing_row(f"{src}:{r}", [u for (x, _), u in evd.items() if x == f"{src}:{r}"], _ran(cross["units"], r))
          for r in refs]
    L += [""]
    if SWITCH_NEW in mine:
        L += _switch_lines(sample, units, cross, same)
    return L


def _switch_side(us: list[dict], delta: dict) -> dict:
    """One side of the switching rule on the paired prompts: failures, real improvements (valid, dT above the
    instance's delta headroom term), refusals, and the billed estimate per call (summary.md's cost-table definition: the
    call each unit used, without the calls that reported no usage; the provider's own cost where it reports one, else
    list)."""
    calls = [u["call"] for u in us if u.get("call") and llm.USAGE_MISSING not in (u["call"].get("flags") or [])]
    billed = [c["cost_usd_provider"] if c.get("cost_usd_provider") is not None else c["cost_usd_list"] for c in calls]
    n, k = len(us), sum(u["status"] == "failed" for u in us)
    real = [int(u["status"] == "valid" and u.get("dT_ll") is not None and u["dT_ll"] > delta[u["instance_id"]])
            for u in us]
    per_call = _mean(billed)
    raw_att = LOOP_K / (1 - k / n) if n and k < n else math.inf
    att = min(raw_att, LOOP_MAX_ATTEMPTS)
    return {"n": n, "failed": k, "real": real, "calls": len(calls), "per_call": per_call,
            "provider": sum(c.get("cost_usd_provider") is not None for c in calls), "raw_attempts": raw_att,
            "attempts": att, "per_loop": None if per_call is None else att * per_call,
            "per_loop_raw": None if per_call is None or raw_att == math.inf else raw_att * per_call,
            "refusals": sum((u.get("call") or {}).get("finish_reason") == "content_filter" for u in us)}


def _switch_lines(sample: list[dict], units: list[dict], cross: dict, same: set) -> list[str]:
    """The switching rule written before any Haiku reply was seen (results/decisions.md, 2026-10-08): v9s becomes
    the pilot proposer only if, against the source run's v8s on the same prompts, (1) it makes more real improvements
    with an exact two-sided McNemar p < 0.05, (2) its projected cost per K = 100 loop is at most 3 times v8s's, and
    (3) its failure rate is at most 10 points above v8s's; otherwise luna stays."""
    src, new, ref = cross["run_id"], SWITCH_NEW, f"{cross['run_id']}:{SWITCH_REF}"
    ev = {(u["variant"], u["prompt"]): u for u in units if u["status"] in ("valid", "failed")}
    ev.update({(f"{src}:{u['variant']}", u["prompt"]): u for u in cross["units"] if u["status"] in ("valid", "failed")})
    shared = [p["id"] for p in sample if p["id"] in same and (new, p["id"]) in ev and (ref, p["id"]) in ev]
    total = cross.get("source_prompts") or len(cross["prompts"])
    L = ["## Switching rule (results/decisions.md, 2026-10-08)", "",
         f"Written before any Haiku reply was seen: the pilot proposer becomes Claude Haiku 5.5 ({new}) only if all "
         f"three hold against luna with the speed line ({ref}) on the same prompts; otherwise luna stays. Paired on "
         f"the prompts both evaluated (valid or failed): {len(shared)} of the source sample's {total}.", ""]
    why_not = []
    if not any(u["variant"] == SWITCH_REF for u in cross["units"]):
        why_not.append(f"{src} has no {SWITCH_REF} units")
    if not shared:
        why_not.append("no prompt both evaluated")
    lacking = sorted({ev[(x, s)]["instance_id"] for s in shared for x in (new, ref)} - set(cross["delta"]))
    if lacking:
        why_not.append(f"no delta headroom term for {', '.join(lacking)} ({'; '.join(cross['delta_problems']) or 'none read'})")
    if why_not:
        return L + [f"**Verdict: not evaluated** ({'; '.join(why_not)}).", ""]
    a, b = (_switch_side([ev[(x, s)] for s in shared], cross["delta"]) for x in (new, ref))
    n = len(shared)
    # (1) real improvements: discordant pairs and the exact McNemar test, with Haiku ahead
    bb = sum(1 for x, y in zip(a["real"], b["real"]) if x and not y)
    cc = sum(1 for x, y in zip(a["real"], b["real"]) if y and not x)
    p = mcnemar_exact(bb, cc)
    c1 = p < SWITCH_P and bb > cc
    # (2) projected cost per K = 100 loop, the formula of LOOP_FORMULA_SRC
    c2 = a["per_loop"] is not None and b["per_loop"] is not None and a["per_loop"] <= SWITCH_COST_X * b["per_loop"]
    c2_raw = a["per_loop_raw"] is not None and b["per_loop_raw"] is not None and \
        a["per_loop_raw"] <= SWITCH_COST_X * b["per_loop_raw"]
    ratio = a["per_loop"] / b["per_loop"] if a["per_loop"] is not None and b["per_loop"] else None
    why1 = [w for w, bad in (("p >= 0.05", p >= SWITCH_P), (f"{new} not ahead", bb <= cc)) if bad]
    # (3) failure rates: at most 10 points above (integer arithmetic on the same n)
    c3 = 100 * (a["failed"] - b["failed"]) <= SWITCH_FAIL_POINTS * n

    def yes(x: bool) -> str:
        return "**holds**" if x else "**does not hold**"

    def src_of(s: dict) -> str:
        return "provider's cost" if s["provider"] == s["calls"] and s["calls"] else \
            "list" if not s["provider"] else "mixed"

    L += [f"**1. More real improvements**, significant: a valid proposal whose dT (incumbent minus proposal, exact "
          "risk; positive is better) is above the instance's delta headroom term (`delta_headroom_term` in "
          "results/delta/delta-floor-20261004/delta_floor.csv); exact two-sided McNemar p < 0.05 with "
          f"{new} ahead.", "",
          f"| | {new} | {ref} |", "|---|---:|---:|",
          f"| real improvements | {_rate(sum(a['real']), n)} | {_rate(sum(b['real']), n)} |",
          f"| failures | {_rate(a['failed'], n)} | {_rate(b['failed'], n)} |", "",
          f"Discordant pairs: b = {bb} (only {new} a real improvement), c = {cc} (only {ref}); exact McNemar p = "
          f"{p:.4g}. Condition 1 {yes(c1)}" + (f" ({'; '.join(why1)})" if why1 else "") + ".", "",
          f"**2. Projected cost per K = {LOOP_K} loop at most {SWITCH_COST_X} times luna's**, by the formula of "
          f"{LOOP_FORMULA_SRC}: attempts per loop = {LOOP_K} / (1 - failure rate), at most "
          f"{LOOP_MAX_ATTEMPTS} (failures do not count toward K; a loop stops at the cap); $ per loop = attempts x the "
          "mean billed estimate per call (the call each unit used, without calls that reported no usage; the "
          "provider's own cost where it reports one, else the list cost).", "",
          f"| | {new} | {ref} |", "|---|---:|---:|",
          f"| priced calls | {a['calls']} | {b['calls']} |",
          f"| billed estimate $/call (source) | {_f(a['per_call'], 6)} ({src_of(a)}) | "
          f"{_f(b['per_call'], 6)} ({src_of(b)}) |",
          f"| failure rate | {a['failed'] / n:.3f} | {b['failed'] / n:.3f} |",
          f"| attempts per loop | {_f(a['attempts'], 1)}{' (capped)' if a['raw_attempts'] > LOOP_MAX_ATTEMPTS else ''} "
          f"| {_f(b['attempts'], 1)}{' (capped)' if b['raw_attempts'] > LOOP_MAX_ATTEMPTS else ''} |",
          f"| $ per loop | {_f(a['per_loop'], 4)} | {_f(b['per_loop'], 4)} |", "",
          f"{new} / {ref} per loop: {_f(ratio, 2) if ratio is not None else 'not computable'}. Condition 2 {yes(c2)}. "
          f"Without the {LOOP_MAX_ATTEMPTS}-attempt cap ({LOOP_K} / (1 - failure rate) alone) it "
          + ("holds too" if c2_raw else "does not hold") + (" (the same reading)." if c2_raw == c2 else
                                                            " (**the readings differ**).")
          + (" Neither side's provider reports its own cost, so both are list costs, each call at the list price of "
             "the tier it was served at (luna's v8s asked for Flex)." if not a["provider"] and not b["provider"]
             else ""), "",
          f"**3. Failure rate at most {SWITCH_FAIL_POINTS} points above luna's**: {new} {a['failed']}/{n} = "
          f"{100 * a['failed'] / n:.1f}%, {ref} {b['failed']}/{n} = {100 * b['failed'] / n:.1f}%, difference "
          f"{100 * (a['failed'] - b['failed']) / n:+.1f} points. Condition 3 {yes(c3)}.", "",
          f"Replies that ended in a refusal (finish_reason content_filter; an empty reply, a reply failure): {new} "
          f"{a['refusals']}, {ref} {b['refusals']}.", ""]
    verdict = "switch" if c1 and c2 and c3 else "luna stays"
    failed = [str(i) for i, c in ((1, c1), (2, c2), (3, c3)) if not c]
    L += [f"**Verdict: {verdict}**" + (f" (condition{'s' * (len(failed) > 1)} {', '.join(failed)} "
                                       f"{'do' if len(failed) > 1 else 'does'} not hold)" if failed else
                                       " (all three conditions hold)")
          + (f"; provisional: {n} of the {total} pairs (the rule reads all of them)." if n < total else "."), "",
          "Exploratory: not pre-registered and not a gate. The in-loop rates will differ: these are one-step replies to "
          "prompts taken from DeepSeek-V4-Flash-0731 loops (each model answers a history another model built), and "
          "the projection assumes every attempt of a loop fails at the one-step rate and costs the mean $ per call. "
          "Cross-run: the two sides ran in different sessions (above). The researcher decides.", ""]
    return L


def pin_status(vs: list[str]) -> tuple[str, bool]:
    """The variants' pin status in the registry as it is now (``Provider.expected_returned_model`` and
    ``reasoning_in_completion``), one entry per (provider, model), and whether any part of one is not pinned. It is
    what the registry holds when the summary is written, not what it held when the calls ran."""
    groups: dict[tuple[str, str], list[str]] = {}
    for v in vs:
        x = VARIANTS[v]
        if x.provider is not None:  # None: the pilot's own parameters (v0-v2, never round-2 variants)
            groups.setdefault((x.provider, x.model), []).append(v)
    out, unpinned = [], False
    for (name, model), g in groups.items():
        prov = providers.get(name)
        back, tok = prov.expected_returned_model.get(model), prov.reasoning_in_completion.get(model) is True
        unpinned |= not back or not tok
        ret = f"pinned ({', '.join(f'`{m}`' for m in sorted(back))})" if back else "not pinned"
        out.append(f"{', '.join(g)} (`{model}` on {name}): returned model {ret}, token convention "
                   f"{'pinned' if tok else 'not pinned'}")
    return "; ".join(out), unpinned


def _returned_lines(units: list[dict], variants: list[str]) -> tuple[list[str], list[str]]:
    """summary.md's table of returned models and served tiers (redirects and other tiers flagged), and the redirects."""
    L = ["## Returned models and served tiers", "", "| variant | requested | returned | served tier | flags |",
         "|---|---|---|---|---|"]
    redirects = []
    for v in variants:
        cs = [u["call"] for u in units if u["variant"] == v and u.get("call")]

        def counts(key):
            got: dict = {}
            for c in cs:
                got[str(c.get(key))] = got.get(str(c.get(key)), 0) + 1
            return ", ".join(f"`{k}` x{n}" for k, n in sorted(got.items()))
        differ: dict = {}
        for c in cs:
            if c["model_returned"] != c["model_requested"]:
                k = (c["model_requested"], c["model_returned"])
                differ[k] = differ.get(k, 0) + 1
        redirects += [f"{v}: `{q}` -> `{r or '(none)'}` x{n}" for (q, r), n in sorted(differ.items())]
        other_tier = sum(c.get("served_tier") is not None and c.get("tier_requested") is not None
                         and c["served_tier"] != c["tier_requested"] for c in cs)
        flags = [f"**{sum(differ.values())} returned model(s) differ from the requested (redirect)**"] * bool(differ)
        flags += [f"**{other_tier} served at a tier other than the requested**"] * bool(other_tier)
        L.append(f"| {v} | {counts('model_requested')} | {counts('model_returned')} | {counts('served_tier')} | "
                 f"{'; '.join(flags)} |")
    return L, redirects


def summarise(meta: dict, sample: list[dict], units: list[dict], rechecks: dict | None = None,
              cross: dict | None = None) -> str:
    """summary.md (EXPLORATORY): the round-2 models' licences and effort settings; failure rates by variant and
    cause, paired against v0, the pilot's own outcomes, (the variants from round 2 on) v4 on its prompts, (v5) v2 at
    the same effort string, and (round 3) each speed-line variant against its base; for a --sample-from run
    (``cross``: ``cross_inputs``), cross-run pairs against the source run's variants and the switching rule; cost,
    tokens, the token convention and signs of a reasoning ceiling; wall-clock timing; scores of valid proposals
    (paired with v0 and v4); the offline rechecks of timed-out replies (``rechecks``: ``read_rechecks``' records and
    meta by factor); returned models (redirects flagged) and tiers."""
    ev = [u for u in units if u["status"] in ("valid", "failed")]
    variants = [v for v in VARIANTS if any(u["variant"] == v for u in units)]
    by = {v: [u for u in ev if u["variant"] == v] for v in variants}
    evd = {(u["variant"], u["prompt"]): u for u in ev}
    orig = [p["orig"] for p in sample]
    # v4's prompts once: a speed-line variant on them (v4s) is shown beside its base
    subsets = {v: {u["prompt"] for u in by[v]} for v in variants
               if VARIANTS[v].frontier and VARIANTS[v].base not in variants}
    ref, r2 = FRONTIER_REF, [v for v in variants if VARIANTS[v].vs_frontier]
    pairs = [(v, VARIANTS[v].base) for v in variants if VARIANTS[v].base in variants]
    speed = [v for v in variants if VARIANTS[v].speed_line]
    settings = meta.get("variants") or {}

    def setting(v: str) -> str:
        return (settings.get(v) or {}).get("setting") or variant_setting(v, sample)["setting"]

    first = list(meta["args"].get("variants") or [])
    added = [v for v in settings if v not in first] if first else []
    of = f" of {meta['units_total']}" if meta.get("units_total") else ""  # every unit of the run's variants
    unchecked = sum(speed_unchecked(p) for p in sample)
    probe, sf = meta["args"].get("prompts"), meta.get("sample_from") or {}
    spread = (f"the first {probe} in sample order of {sf.get('run_id')}'s frozen sample of {sf.get('prompts')}: a "
              "probe" if probe else f"{meta['args']['per_loop']} per loop, spread over the attempt index")
    L = [f"# Proposer diagnostic {meta['run_id']} (EXPLORATORY)", "",
         "Generated by `harness/diag.py`; do not edit by hand. Exploratory: not pre-registered, not a gate input.", "",
         f"Source run `{meta['source_run']}`: {len(sample)} prompts ({spread}), {len(units)}{of} units finished. "
         f"Exit: {meta.get('exit_reason', 'running')}. Purity checks ran as the loop runs them (same attempt index "
         f"and incumbent). v1 refused (anchor missing): {sum(1 for p in sample if p['b_refused'])} prompts."
         + (f" The speed line ({', '.join(speed)}) refused (anchor missing): "
            f"{sum(1 for p in sample if s_refused(p) and not speed_unchecked(p))} prompts"
            + (f"; not checked (a sample frozen before round 3, with no matching stored prompt copy), left out too: "
               f"{unchecked} prompts" if unchecked else "") + "." if speed else ""), ""]
    if added:
        L += [f"Variants of the first session: {', '.join(first)}; added in later sessions on the same frozen sample: "
              f"{', '.join(added)} (meta.json's sessions say when).", ""]
    if meta.get("science_code_changed"):
        L += ["**The science code differs from the source run's** (science hash); failure kinds may not be comparable "
              "with the pilot's own outcomes.", ""]
    note = {v: MODEL_NOTES.get(v) or (MODEL_NOTES.get(VARIANTS[v].base) if VARIANTS[v].base not in variants
                                      else None) for v in r2}  # a speed-line variant: its base's, unless shown
    notes = [v for v in r2 if note[v]]
    if notes:
        L += ["## Round-2 models: licence and effort setting", "",
              *(f"- {v} ({setting(v)}): {note[v][0]}; effort: {note[v][1]}." for v in notes), "",
              "Effort levels are not matched across models: each is a point on its provider's own scale, so a "
              "difference between variants is the model and its effort setting together.", ""]
    L += ["## Failure rate by variant", "",
          "| variant | setting | units | API errors | evaluated | valid | failure rate [Wilson 95%] |",
          "|---|---|---:|---:|---:|---:|---|"]
    for v in variants:
        us = [u for u in units if u["variant"] == v]
        L.append(_rate_row(v, setting(v), by[v], str(len(us)), str(sum(u["status"] == "api_error" for u in us))))
    L.append(_rate_row("pilot", "the sampled prompts' own outcomes", orig, str(len(orig))))
    for v, ids in subsets.items():
        if "v0" in variants:
            L.append(_rate_row(f"v0 on {v}'s prompts", setting("v0"), [u for u in by["v0"] if u["prompt"] in ids]))
        L.append(_rate_row(f"pilot on {v}'s prompts", "", [p["orig"] for p in sample if p["id"] in ids]))
        for x in r2:  # the round-2 variants ran on every prompt: their rates on the same prompts
            L.append(_rate_row(f"{x} on {v}'s prompts", setting(x), [u for u in by[x] if u["prompt"] in ids]))
    if subsets:
        also = [v for v, b in pairs if b in subsets]
        L += ["", f"{', '.join(subsets)} ran on the first {meta['args']['frontier_prompts']} prompts in sample order "
                  "(spread over each loop's sampled attempts)"
                  + (f", and {', '.join(also)} on the same prompts" if also else "")
                  + ": compare with the rows on the same prompts, or through the paired rows."]
    cols = variants + ["pilot"]
    L += ["", "## Failures by cause (exploratory tag) and by stage/kind", "",
          "Counts among the evaluated units (k/n; the pilot: the sampled prompts' own outcomes).", "",
          "| cause | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    groups = [by[v] for v in variants] + [orig]
    for c in CAUSES:
        L.append(f"| {c} | " + " | ".join(f"{sum(u.get('cause') == c for u in g)}/{len(g)}" for g in groups) + " |")
    kinds = sorted({(u["failure_stage"], u["failure_kind"]) for u in ev if u["status"] == "failed"}
                   | {(o["failure_stage"], o["failure_kind"]) for o in orig if o["status"] == "failed"})
    L += ["", "| stage / kind | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for st, k in kinds:
        L.append(f"| {st} / {k} | " + " | ".join(
            f"{sum(u['failure_stage'] == st and u['failure_kind'] == k for u in g)}/{len(g)}" for g in groups) + " |")
    untagged = ", ".join(f"{n} {sum(bool(u.get('lib_error')) and u.get('cause') != 'library_api' for u in g)}"
                         for n, g in zip(cols, groups))
    L += ["", "`library_api`: a train or cv error whose last error lines name an old xgboost/lightgbm argument, "
              "import or early-stopping requirement (`LIB_API_RE`), or an unexpected keyword argument raised inside "
              "xgboost/lightgbm; a heuristic tag, not a loop failure kind. Predict-stage errors are never tagged: the "
              f"loop keeps no error output for them. Train or cv errors raised inside xgboost/lightgbm but not tagged: "
              f"{untagged}.", ""]
    head = ["| comparison | shared prompts | rate | reference rate | difference [95% paired bootstrap] | b | c | "
            "McNemar exact p |", "|---|---:|---:|---:|---|---:|---:|---:|"]
    events = (("any failure", lambda u: u["status"] == "failed"),
              *((c, lambda u, c=c: u.get("cause") == c) for c in ("library_api", "predict_timeout", "reply")))

    def paired(v: str, r: str, evs=events) -> list[str]:
        shared = [p["id"] for p in sample if (v, p["id"]) in evd and (r, p["id"]) in evd]
        return [_paired_row(f"{v} vs {r}: {name}", [int(fn(evd[(v, s)])) for s in shared],
                            [int(fn(evd[(r, s)])) for s in shared]) for name, fn in evs]

    if "v0" in variants:
        L += ["## Paired against v0 on shared prompts", "",
              "b: the variant had the event and v0 did not; c: the reverse. Bootstrap over prompts, "
              f"{BOOT_REPS} resamples, seed {BOOT_SEED}. The p-values are not adjusted for the many rows.", ""] + head
        for v in [x for x in variants if x != "v0"]:
            L += paired(v, "v0")
        shared = [p for p in sample if ("v0", p["id"]) in evd]
        L += ["", "## Test-retest: v0 against the pilot's own outcome of the same prompt", ""] + head
        for name, fn in events:
            L.append(_paired_row(f"v0 vs pilot: {name}", [int(fn(evd[("v0", p["id"])])) for p in shared],
                                 [int(fn(p["orig"])) for p in shared]))
        same = sum(evd[("v0", p["id"])]["failure_kind"] == p["orig"]["failure_kind"] for p in shared)
        L += ["", f"Same outcome kind (valid, or the same failure kind) on {same} of {len(shared)} prompts.", ""]
    if ref in variants and r2:
        L += [f"## Paired against {ref} ({setting(ref)}) on its prompts", "",
              f"The variants from round 2 on against {ref} on the prompts both evaluated ({ref} ran on the first "
              f"{meta['args']['frontier_prompts']} prompts in sample order); b, c, the bootstrap and the p-values as "
              f"above (b: the variant had the event and {ref} did not).", ""] + head
        for v in r2:
            L += paired(v, ref)
        L += [""]
    same_ref = [(v, r) for v, r in SAME_EFFORT_REF.items() if v in variants and r in variants]
    if same_ref:
        L += ["## The same effort string on the earlier model", "",
              f"{', '.join(f'{v} against {r}' for v, r in same_ref)}: v5 against v0 changes both the model "
              "(DeepSeek-V4-Flash-0731 to DeepSeek-V4.1-Flash) and the effort (medium to high); v2 is the earlier "
              "model at the same effort string (\"high\"), so this pairing changes the model only, as far as \"high\" "
              "means the same to both (not verified). b, c, the bootstrap and the p-values as above.", ""] + head
        for v, r in same_ref:
            L += paired(v, r)
        L += [""]
    if pairs:
        every = (events[0], *((c, lambda u, c=c: u.get("cause") == c) for c in CAUSES))
        L += ["## The speed line against the same setting without it", "",
              f"Round 3: {'; '.join(f'{v} is {b} ({setting(b)}) with the speed line' for v, b in pairs)}. The speed "
              "line is (B) line 2 alone, at its place in the system message (the (B) lines section below); the API "
              "line is not added. Paired on the prompts both evaluated (v4s: v4's prompts), by failure and by each "
              "cause tag; b, c, the bootstrap and the p-values as above (b: the speed-line variant had the event and "
              "its base did not).", "",
              "When each ran (units committed, UTC): "
              + "; ".join(f"{v} {_ran(units, v)}, {b} {_ran(units, b)}" for v, b in pairs)
              + ". A pair that ran at different times differs in the session as well as in the line: the providers' "
                "serving and the machine's load may have changed in between, and time-outs are wall-clock limits, so "
                "compare the two variants' median predict seconds (the timing table) before reading a predict_timeout "
                "difference as the line's effect.", ""] + head
        for v, b in pairs:
            L += paired(v, b, every)
        L += ["", "Valid proposals on the same prompts: each one's valid count, mean dV and dT (incumbent minus "
                  "proposal, positive is better) and would-be acceptances over its own valid proposals on the shared "
                  "prompts, then the speed-line variant's dV and dT minus its base's on the prompts where both made a "
                  "valid proposal (95% paired bootstrap; positive: the speed-line variant's proposal is better).", "",
              "| pair | shared prompts | valid | base valid | mean dV | base mean dV | mean dT | base mean dT | "
              "would be accepted | base would be accepted | valid in both | dV minus base's | dT minus base's |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        L += [_speed_quality(evd, sample, v, b) for v, b in pairs]
        L += [""]
    if cross is not None:
        L += _cross_lines(meta, sample, units, cross)
    L += ["## Cost, tokens and latency per call", "",
          "| variant | calls | worst-case rows | usage missing | mean list $/call | mean provider $/call | "
          "mean output tokens | mean reasoning tokens | mean latency s | total $ |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in variants:
        us = [u for u in units if u["variant"] == v]
        cs = [u["call"] for u in us if u.get("call")]
        priced = [c for c in cs if llm.USAGE_MISSING not in (c.get("flags") or [])]
        prov = [c["cost_usd_provider"] for c in priced if c["cost_usd_provider"] is not None]
        L.append(f"| {v} | {sum(u['calls'] for u in us)} | {sum(u['worst_case_rows'] for u in us)} | "
                 f"{len(cs) - len(priced)} | {_f(_mean([c['cost_usd_list'] for c in priced]), 5)} | "
                 f"{_f(_mean(prov), 5)} | {_f(_mean([c['output_tokens'] for c in priced]), 0)} | "
                 f"{_reasoning_mean(priced)} | "
                 f"{_f(_mean([c['seconds'] for c in cs]), 1)} | {_f(sum(u['cost_usd'] for u in us), 4)} |")
    L += ["", "Per-call means are over the call each unit used, leaving out calls that reported no usage (usage "
              "missing: recorded at their worst case, which the total includes); the total counts every try. List "
              "cost is at the registry's undiscounted list prices; the provider's own cost (where it reports one) is "
              "what it says it billed, so DeepInfra's promotions show as provider cost below list.", "",
          "## Token accounting", "",
          "| variant | calls | mean input tokens | mean cached input tokens | reasoning count in usage | "
          "reasoning tokens > 0 | reasoning text returned | token bound broken | cut at max tokens | "
          "reply failures with < 1% visible output | most reasoning tokens (calls within 1% of it) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    unreported = 0
    for v in variants:
        us = [u for u in units if u["variant"] == v]
        cs = [u["call"] for u in us if u.get("call")]
        priced = [c for c in cs if llm.USAGE_MISSING not in (c.get("flags") or [])]
        broken = sum(any(f.startswith(llm.BOUND_BROKEN) for f in c.get("flags") or []) for c in priced)
        rf = [u["call"] for u in us if u.get("failure_stage") == "reply" and u.get("call")]
        # a call whose usage carried no reasoning count (recorded False; absent before round 2) cannot show hidden
        # output or a ceiling: counted apart, so a plain 0 never stands for "not reported"
        rf_counted = [c for c in rf if c.get("reasoning_reported") is not False]
        hidden = sum((c.get("output_tokens") or 0) > 0
                     and (c["output_tokens"] - (c.get("reasoning_tokens") or 0)) < 0.01 * c["output_tokens"]
                     for c in rf_counted)
        no_count = len(rf) - len(rf_counted)
        unreported += sum(c.get("reasoning_reported") is False for c in priced) + no_count
        rs = [c.get("reasoning_tokens") or 0 for c in priced if c.get("reasoning_reported") is not False]
        top = max(rs, default=0)
        L.append(f"| {v} | {len(priced)} | {_f(_mean([c.get('input_tokens') for c in priced]), 0)} | "
                 f"{_f(_mean([c.get('cached_input_tokens') for c in priced]), 0)} | "
                 f"{_share(priced, 'reasoning_reported', bool)} | "
                 f"{sum((c.get('reasoning_tokens') or 0) > 0 for c in priced)}/{len(priced)} | "
                 f"{_share(priced, 'reasoning_chars', lambda n: n > 0)} | {broken}/{len(priced)} | "
                 f"{sum(c.get('finish_reason') == 'length' for c in cs)}/{len(cs)} | {hidden}/{len(rf_counted)}"
                 f"{f' ({no_count} without a count)' if no_count else ''} | "
                 f"{f'{top} ({sum(r >= 0.99 * top for r in rs)}/{len(rs)})' if top > 0 else ''} |")
    L += ["", "Over the calls that reported usage (cut at max tokens and reply failures: over every call). Reasoning "
              "count in usage: the response's usage had a reasoning-token field; reasoning text returned: the reply "
              "carried reasoning text (both recorded from round 2 on; \"not recorded\" for earlier units). Token bound "
              "broken: reasoning tokens above completion tokens or completion tokens above max tokens (B4), i.e. "
              "evidence that the model's completion tokens leave its reasoning out; such a call is priced on both. A "
              "model whose token convention is not verified is bounded at twice max tokens in the worst case. Cut at "
              "max tokens counts only finish_reason \"length\": a provider can end a reply at its own reasoning "
              "ceiling and report \"stop\". Reply failures with < 1% visible output: reply-stage failures whose output "
              "tokens are nearly all reasoning tokens. Most reasoning tokens: the largest reasoning count, and how "
              "many calls came within 1% of it; many calls stopping at the same count point to a ceiling, not to the "
              "model's own choice." + (UNREPORTED_NOTE if unreported else ""), "",
          "## Timing (wall clock)", "",
          "| variant | evaluated with a train time | median train s | median predict s | median predict limit s | "
          "ran (units committed, UTC) |",
          "|---|---:|---:|---:|---:|---|"]
    for v in variants:
        ts = [u for u in by[v] if u.get("train_seconds") is not None]
        L.append(f"| {v} | {len(ts)} | {_f(_median([u['train_seconds'] for u in ts]), 1)} | "
                 f"{_f(_median([u.get('predict_seconds') for u in by[v]]), 1)} | "
                 f"{_f(_median([u.get('predict_timeout_s') for u in by[v]]), 1)} | {_ran(units, v)} |")
    L += ["", "Time-outs are wall-clock limits on a machine that other runs share: these medians show whether the "
              "conditions differed between variants or sessions (the last column: when each variant's units were "
              "committed, first to last).", "",
          "## Valid proposals: scores against the prompt's incumbent", "",
          "dV, dT: incumbent minus proposal (positive is better), on the loop's rows (V: the first n validation rows; "
          "T: exact risk on the private rows). Mean V and T pool instances and n over each variant's own valid "
          "proposals: compare variants through dV and dT, or the paired tables below.", "",
          "| variant | valid | mean V | mean T | mean dV | mean dT | would be accepted |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for v in variants:
        ok = [u for u in by[v] if u["status"] == "valid"]
        L.append(f"| {v} | {len(ok)} | {_f(_mean([u['V_ll'] for u in ok]))} | {_f(_mean([u['T_ll'] for u in ok]))} | "
                 f"{_f(_mean([u.get('dV') for u in ok]))} | {_f(_mean([u.get('dT_ll') for u in ok]))} | "
                 f"{sum(bool(u.get('would_accept')) for u in ok)} |")
    ov = [p for p in sample if p["orig"]["status"] == "valid"]
    L.append(f"| pilot | {len(ov)} | {_f(_mean([p['orig']['V_ll'] for p in ov]))} | "
             f"{_f(_mean([p['orig']['T_ll'] for p in ov]))} | "
             f"{_f(_mean([p['parent']['V_ll'] - p['orig']['V_ll'] for p in ov]))} | "
             f"{_f(_mean([p['parent']['T_ll'] - p['orig']['T_ll'] for p in ov]))} | "
             f"{sum(bool(p['orig']['accepted']) for p in ov)} (accepted) |")
    if "v0" in variants:
        L += ["", "Paired on the prompts where both the variant and v0 made a valid proposal (same prompt, instance "
                  "and n; lower is better: a negative difference is a lower log loss than v0's, the opposite sign of "
                  "dV and dT):", "", "| variant | valid with v0 | mean V minus v0's | mean T minus v0's |",
              "|---|---:|---:|---:|"]
        L += [_paired_quality(evd, sample, v, "v0") for v in variants if v != "v0"]
    if ref in variants and r2:
        L += ["", f"Paired on the prompts where both the later variant and {ref} made a valid proposal (lower is "
                  f"better: a negative difference is a lower log loss than {ref}'s):", "",
              f"| variant | valid with {ref} | mean V minus {ref}'s | mean T minus {ref}'s |", "|---|---:|---:|---:|"]
        L += [_paired_quality(evd, sample, v, ref) for v in r2]
    L += [""]
    for factor, rc in sorted((rechecks or {}).items()):
        L += _recheck_lines(factor, rc, units)
    returned, redirects = _returned_lines(units, variants)
    L += returned
    L += ["", f"Redirects (returned model differs from the requested): {'; '.join(redirects) or 'none'}.", "",
          "## The (B) lines (v1)", "",
          "Inserted after the package bullet and after the time-and-size bullet of the system message's ENVIRONMENT "
          "block:", "", "```", *meta.get("b_lines", [B_LINE_1, B_LINE_2]), "```", ""]
    if speed:
        L += [f"The speed line ({', '.join(speed)}; round 3) is the second of these lines alone, after the "
              "time-and-size bullet.", ""]
    L += ["## What this does not show", "",
          "- One step per prompt, not whole loops: a setting's failure rate on these prompts says nothing about how "
          "its own history would unfold, or about its loops' final T.",
          "- Every prompt's history (the window, the incumbent, its error output) comes from DeepSeek loops; the "
          "other models answer a conversation another model built.",
          f"- Small n: {len(sample)} prompts from {len({p['loop_id'] for p in sample})} loops"
          + "".join(f" ({v} on {len(ids)} of them)" for v, ids in subsets.items())
          + "; intervals are wide, prompts within a loop are not independent, and the cause tags are heuristic.",
          "- Many comparisons: the p-values and intervals are unadjusted and exploratory, not tests of a hypothesis.",
          "- Mean V and T pool instances and n (200 to 20,000 validation rows) over each variant's own valid "
          "proposals, so they move with which prompts a variant got right.",
          "- A single reply per (variant, prompt): replies vary between calls (the test-retest rows estimate how "
          "much)."]
    if added:
        L.append(f"- The variants did not all run in one session ({', '.join(first)} in the first, {', '.join(added)} "
                 "later; the timing table's last column gives when each variant's units ran): the same prompts and "
                 "science code, but the providers' serving and the machine's load may have changed between sessions, "
                 "and time-outs are wall-clock limits, so a paired row between variants that ran at different times "
                 "mixes them with any such drift (the timing table shows each variant's medians; no variant is "
                 "re-measured in a later session).")
    if r2:
        status, unpinned = pin_status(r2)
        L += [f"- Registry pin status when this summary was written (harness/providers.py; a pin may postdate these "
              f"calls): {status}. The diagnostic refuses no returned model either way (redirects are flagged above)"
              + (", and what is not pinned (returned model strings, token conventions) is only what these calls show"
                 if unpinned else "") + ". Each model ran at one effort setting, and the settings are not matched "
              "across models (each provider's own scale; see the round-2 models block).",
              "- Reply-stage failures at a high effort may be the provider's, not the model's: the shared 16,000-token "
              "max and any reasoning ceiling the provider applies end a reply after its reasoning, and such a cut can "
              "come back as finish_reason \"stop\". A variant with many calls at its most reasoning tokens, or reply "
              "failures with < 1% visible output (token accounting), needs that check before its reply failures are "
              "read as the model's.",
              f"- {LICENCE_NOTE}",
              "- The models' training cut-offs differ and are not recorded here: a model whose training data predates "
              "xgboost 3.x and lightgbm 4.x may fail more often on `library_api` for that reason alone."]
        if any(v in r2 for v in ("v5", "v5i", "v5s")):
            L.append("- Every prompt's history was written by DeepSeek-V4-Flash-0731 loops; v5 (DeepSeek-V4.1-Flash) "
                     "is of the same family, so its comparisons with v4 and the other round-2 models may favour it.")
    if pairs:
        L += ["- The speed-line pairs differ in the system message's line and, where they ran at different times, in "
              "the session (the speed-line section gives when each ran): time-outs are wall-clock limits, so compare "
              "the two variants' median predict seconds (the timing table) before reading a predict_timeout "
              "difference as the line's effect. Each variant has one reply per prompt, so part of any difference is "
              "reply-to-reply variation (the test-retest rows show how much for v0), and a line that names a timing "
              "can change which models are proposed, not only how fast they predict: compare dV and dT as well as "
              "the failure rates.",
              "- The speed line is one wording of a hint (verbatim in the (B) lines section): its effect, or its lack "
              "of one, holds for this wording and this timing figure; another phrasing, figure or place may act "
              "differently, so this is not a test of speed hints in general."]
    if rechecks:
        L.append("- The rechecks time each reply once, at another time than the run's own evaluation and on a machine "
                 "other runs may share (each recheck section gives its sessions and how many evaluations ran at "
                 "once): a different load can move the time needed in either direction. The train and purity limits "
                 "are unchanged. How many replies finish at a looser limit is evidence for or against loosening it, "
                 "not a decision: a looser limit raises the compute per proposal, and the reference was checked under "
                 "today's limit, so loosening it is a separate design proposal.")
    if cross is not None:
        L.append(f"- The cross-run pairs set this run's units against {cross['run_id']}'s, made in other sessions on "
                 "the same prompts: serving, load and the code around the call can differ between the two sides (the "
                 "cross-run section gives when each ran and its timing), so part of any difference is the session, "
                 "not the model; and each side has one reply per prompt.")
    L += ["- Not pre-registered and not a gate: no decision follows from it without the researcher.", ""]
    return "\n".join(L)


# the operational summary (the second-proposer diagnostic) ---------------------------------------------------------
def choice_rule_constants() -> dict:
    """D5-D7's constants, as meta.json records them."""
    return {"source": "results/decisions.md, 2026-10-20, D5-D7", "glm_loop_usd": GLM_LOOP_USD,
            "fit60_usd": FIT60_USD, "fit40_usd": FIT40_USD, "max_failure_rate": BAR_FAIL, "max_cut_rate": BAR_CUT,
            "max_median_call_s": BAR_MEDIAN_S, "max_client_timeouts": BAR_TIMEOUTS, "loop_k": LOOP_K,
            "loop_max_attempts": LOOP_MAX_ATTEMPTS, "haiku_p": HAIKU_P, "reference": SP_REF,
            "candidates": list(CANDIDATES), "probe_p": PROBE_P}


def _p90(xs: list[float]) -> float | None:
    """The 90th percentile by nearest rank (the ceil(0.9 n)-th smallest)."""
    xs = sorted(x for x in xs if x is not None)
    return xs[math.ceil(0.9 * len(xs)) - 1] if xs else None


def failed_or_api(u: dict) -> bool:
    """D5's failure: a failed proposal (a cut reply included) or an API-error unit."""
    return u["status"] in ("failed", "api_error")


def op_metrics(us: list[dict]) -> dict:
    """One variant's operational figures over its committed units: failures (API errors included), cut replies,
    priced calls, tokens, cost per call, call seconds, the tries' ends, and D5's attempts and one-step cost per
    K = 100 loop (``LOOP_K`` / (1 - f), at most ``LOOP_MAX_ATTEMPTS``, times the mean list cost per call: the call
    each unit used, without calls that reported no usage)."""
    n = len(us)
    failed = sum(u["status"] == "failed" for u in us)
    api = sum(u["status"] == "api_error" for u in us)
    calls = [u["call"] for u in us if u.get("call")]
    priced = [c for c in calls if llm.USAGE_MISSING not in (c.get("flags") or [])]
    cut = sum(c.get("finish_reason") == "length" for c in calls)
    secs = [c.get("seconds") for c in calls]
    tries = [t for u in us for t in (u.get("try_log") or [])]
    reported = [c for c in priced if c.get("reasoning_reported") is True]
    f = (failed + api) / n if n else None
    att = None if f is None else float(LOOP_MAX_ATTEMPTS) if f >= 1 else min(LOOP_K / (1 - f), LOOP_MAX_ATTEMPTS)
    per_call = _mean([c["cost_usd_list"] for c in priced])
    prov = [c["cost_usd_provider"] for c in priced if c.get("cost_usd_provider") is not None]
    return {"n": n, "valid": sum(u["status"] == "valid" for u in us), "failed": failed, "api": api,
            "fail_k": failed + api, "f": f, "replies": len(calls), "cut": cut,
            "cut_rate": cut / len(calls) if calls else None, "priced": len(priced),
            "usage_missing": len(calls) - len(priced), "list_per_call": per_call,
            "provider_per_call": _mean(prov), "provider_calls": len(prov),
            "input": _mean([c.get("input_tokens") for c in priced]),
            "cached": _mean([c.get("cached_input_tokens") for c in priced]),
            "output": _mean([c.get("output_tokens") for c in priced]),
            "reasoning": _mean([c.get("reasoning_tokens") for c in reported]),
            "reasoning_unreported": len(priced) - len(reported),
            "median_s": _median(secs), "p90_s": _p90(secs), "max_s": max((x for x in secs if x is not None),
                                                                        default=None),
            "tries": len(tries), "timeouts": sum(t.get("client_timeout") is True for t in tries),
            "error_kinds": _count(t["error_kind"] for t in tries if t.get("error_kind")),
            "tries_unrecorded": sum("seconds" not in t for t in tries),
            "worst_case_rows": sum(u.get("worst_case_rows") or 0 for u in us),
            "total_usd": sum(u.get("cost_usd") or 0.0 for u in us),
            "attempts": att, "one_step": None if att is None or per_call is None else att * per_call}


def choice_rule(units: list[dict], prompts: list[str], probe: dict) -> dict:
    """D5-D7, approved before any reply exists, on operational fields only. s = ``GLM_LOOP_USD`` over R1's one-step
    cost per loop; a variant's projected cost per loop is its one-step cost times s. A candidate takes part only with a
    committed unit for every prompt of the run (``prompts``) and, if probed, the probe's verdict "takes effect"
    (``probe``: ``probe_check``'s); otherwise it is left out, with the reason. The reading is final once R1 and every
    candidate have every prompt, or a candidate is left out by a finished probe ("not shown"). A candidate that takes
    part is eligible if it meets the four bars: (1) projected cost at most ``FIT40_USD`` (a 60-loop fit at most
    ``FIT60_USD``); (2) at most
    ``BAR_FAIL`` of its prompts failed, cut replies and API errors included; (3) at most ``BAR_CUT`` of its replies
    cut at max tokens; (4) a median call of at most ``BAR_MEDIAN_S`` and at most ``BAR_TIMEOUTS`` call at the client's
    time-out. The eligible are ranked by a 60-loop fit, open weights, fewer failures, lower cost, fewer cut replies,
    speed (median call) and nearness to the frozen setting, each breaking an exact tie of those before it (a tie on
    all seven is flagged; the candidates' list order then decides). Haiku 5.5 (D6) is the pick only if it is eligible
    and shows a clear benefit over the best eligible open-weight candidate: significantly fewer failures (paired exact
    McNemar on the prompts both have, p < ``HAIKU_P``) or a 60-loop fit where that candidate fits only 40; or if no
    open-weight candidate is eligible. No eligible candidate: stop and ask (D7)."""
    vs = [v for v in VARIANTS if any(u["variant"] == v for u in units)]
    m = {v: op_metrics([u for u in units if u["variant"] == v]) for v in vs}
    ref = m.get(SP_REF)
    s = GLM_LOOP_USD / ref["one_step"] if ref and ref["one_step"] else None
    every = set(prompts)
    verdict = {c: (probe.get(c) or {}).get("verdict") or "not run" for c in PROBED}
    rows = {}
    for v in vs:
        x = m[v]
        proj = x["one_step"] * s if s is not None and x["one_step"] is not None else None
        fit = "60" if proj is not None and proj <= FIT60_USD else "40" if proj is not None and proj <= FIT40_USD \
            else "none"
        bars = [fit != "none", x["n"] > 0 and x["fail_k"] <= BAR_FAIL * x["n"],
                x["replies"] > 0 and x["cut"] <= BAR_CUT * x["replies"],
                x["median_s"] is not None and x["median_s"] <= BAR_MEDIAN_S and x["timeouts"] <= BAR_TIMEOUTS]
        have = {u["prompt"] for u in units if u["variant"] == v} & every
        out = []
        if v in CANDIDATES and have != every:
            out.append(f"incomplete: {len(have)} of {len(every)} prompts")
        if v in CANDIDATES and v in PROBED and verdict[v] != "takes effect":
            out.append(f"effort probe {verdict[v]}")
        rows[v] = {**x, "projected": proj, "fit": fit, "bars": bars, "complete": have == every, "left_out": out,
                   "eligible": v in CANDIDATES and not out and all(bars)}
    eligible = [v for v in CANDIDATES if v in rows and rows[v]["eligible"]]
    final = bool(every) and SP_REF in rows and rows[SP_REF]["complete"] and all(
        (c in rows and rows[c]["complete"]) or verdict.get(c) == "not shown" for c in CANDIDATES)

    def key(v: str) -> tuple:
        r = rows[v]
        return (r["fit"] != "60", not LICENCES[v][1], r["f"], r["projected"], r["cut_rate"], r["median_s"],
                NEARNESS[v])

    ranked = sorted(eligible, key=lambda v: (key(v), CANDIDATES.index(v)))
    ties = [(a, b) for a, b in zip(ranked, ranked[1:]) if key(a) == key(b)]
    best_open = next((v for v in ranked if LICENCES[v][1]), None)
    haiku = None
    if SP_CLOSED in eligible and best_open is not None:
        mine = {u["prompt"]: u for u in units if u["variant"] == SP_CLOSED}
        theirs = {u["prompt"]: u for u in units if u["variant"] == best_open}
        shared = [k for k in mine if k in theirs]
        b = sum(failed_or_api(mine[k]) and not failed_or_api(theirs[k]) for k in shared)
        c = sum(failed_or_api(theirs[k]) and not failed_or_api(mine[k]) for k in shared)
        p = mcnemar_exact(b, c)
        fewer = p < HAIKU_P and c > b
        fit = rows[SP_CLOSED]["fit"] == "60" and rows[best_open]["fit"] == "40"
        haiku = {"against": best_open, "shared": len(shared), "b": b, "c": c, "p": p, "fewer_failures": fewer,
                 "fit": fit, "clear": fewer or fit}
    if not eligible:
        pick, why = None, "no candidate is eligible: stop and ask (D7)"
    elif SP_CLOSED in eligible and best_open is None:
        pick, why = SP_CLOSED, "the only eligible candidates are closed-weight: Haiku 5.5, with no open-weight " \
                               "candidate to compare (D6); the researcher gives a separate yes"
    elif haiku is not None and haiku["clear"]:
        pick, why = SP_CLOSED, "Haiku 5.5 shows D6's clear benefit; the researcher gives a separate yes"
    else:
        pick, why = best_open, "the best eligible open-weight candidate by D5's ranking"
    return {"s": s, "rows": rows, "eligible": eligible, "ranked": ranked, "ties": ties, "best_open": best_open,
            "haiku": haiku, "pick": pick, "why": why, "final": final}


def _usd(x, d: int = 4) -> str:
    return "" if x is None else f"${x:.{d}f}"


def _rule_lines(sample: list[dict], units: list[dict], order: list[str], rule: dict, setting, role) -> list[str]:
    """The second-proposer setup's summary sections: every variant paired against R1, and the choice rule's table,
    ranking, D6 test and reading (``choice_rule``)."""
    L: list[str] = [""]
    rows = rule["rows"]
    evd = {(u["variant"], u["prompt"]): u for u in units}
    events = (("failure (API errors included)", failed_or_api),
              ("cut at max tokens", lambda u: (u.get("call") or {}).get("finish_reason") == "length"),
              ("reply-stage failure", lambda u: u.get("failure_stage") == "reply"),
              ("train or predict time-out", lambda u: u.get("failure_kind") in ("train_timeout", "predict_timeout")),
              ("API error", lambda u: u["status"] == "api_error"))
    L += [f"## Paired against R1 ({SP_REF}, {setting(SP_REF) if SP_REF in order else 'GLM-5.3 high'})", "",
          "Each variant against R1 on the prompts both have a committed unit for. b: the variant had the event and R1 "
          f"did not; c: the reverse. Bootstrap over prompts, {BOOT_REPS} resamples, seed {BOOT_SEED}; exact McNemar, "
          "two-sided, not adjusted for the many rows.", "",
          "| comparison | shared prompts | rate | R1 rate | difference [95% paired bootstrap] | b | c | "
          "McNemar exact p |",
          "|---|---:|---:|---:|---|---:|---:|---:|"]
    for v in [x for x in order if x != SP_REF]:
        shared = [p["id"] for p in sample if (v, p["id"]) in evd and (SP_REF, p["id"]) in evd]
        L += [_paired_row(f"{v} vs {SP_REF}: {name}", [int(fn(evd[(v, s)])) for s in shared],
                          [int(fn(evd[(SP_REF, s)])) for s in shared]) for name, fn in events]
    # the choice rule
    s = rule["s"]
    L += ["", "## The choice rule (D5-D7, approved on 2026-10-20 before any reply)", "",
          f"Projected cost per K = {LOOP_K} loop = min({LOOP_MAX_ATTEMPTS}, {LOOP_K} / (1 - f)) x the mean list cost "
          f"per call x s, where f is the failure rate above (API errors included) and s = ${GLM_LOOP_USD:.2f} "
          f"(GLM-5.3's measured in-loop cost per loop at list) over R1's one-step cost per loop on these prompts: "
          + (f"s = {s:.4f}." if s is not None else "**s is not computable** (R1 has no priced call), so no "
                                                    "projection is: stop and ask.") + " Bars: (1) projected at most "
          f"${FIT40_USD:.2f} per loop (60 loops fit M3's $250 at most ${FIT60_USD:.2f}); (2) failures at most "
          f"{BAR_FAIL:.0%}; (3) cut replies at most {BAR_CUT:.0%}; (4) a median call of at most {BAR_MEDIAN_S:g} s and "
          f"at most {BAR_TIMEOUTS} call at the client's time-out. R0 and R1 are references, not candidates. A "
          "candidate takes part only with a unit for every prompt and, for C1 and C2, an effort probe that shows its "
          "setting takes effect; otherwise it is left out, and the eligible column says why.", "",
          "| variant | role | f | attempts per loop | mean list $/call | one-step $/loop | projected $/loop | fit | "
          "bar 1 | bar 2 | bar 3 | bar 4 | eligible |", "|---|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|"]

    def yn(b: bool) -> str:
        return "yes" if b else "**no**"

    for v in order:
        r = rows.get(v)
        if r is None:
            L.append(f"| {v} | {role(v)} | | | | | | | | | | | no units |")
            continue
        L.append(f"| {v} | {role(v)} | {_f(r['f'], 3)} | {_f(r['attempts'], 1)}"
                 f"{' (capped)' if r['attempts'] is not None and r['attempts'] >= LOOP_MAX_ATTEMPTS else ''} | "
                 f"{_f(r['list_per_call'], 6)} | {_f(r['one_step'], 4)} | {_f(r['projected'], 2)} | "
                 f"{'60 loops' if r['fit'] == '60' else '40 loops only' if r['fit'] == '40' else 'none'} | "
                 + " | ".join(yn(b) for b in r["bars"])
                 + " | " + ("yes" if r["eligible"] else "probe twin" if v in PROBE_TWINS else "reference"
                            if v not in CANDIDATES else "no (left out: " + "; ".join(r["left_out"]) + ")"
                            if r["left_out"] else "no") + " |")
    r1 = rows.get(SP_REF)
    if r1 is not None:
        L += ["", f"R1's failure rate (f = {_f(r1['f'], 3)}, which sets s) is made up of {r1['failed']} failed "
                  f"proposals and {r1['api']} API-error units (a unit whose tries all failed) of its {r1['n']} units; "
                  f"{r1['timeouts']} of R1's {r1['tries']} tries ran into the client time-out."]
    rk = rule["ranked"]
    L += ["", "Eligible candidates, ranked by a 60-loop fit, open weights, fewer failures, lower projected cost, fewer "
              "cut replies, a faster median call and nearness to the frozen setting (each criterion breaks an exact "
              "tie of those before it): " + (", ".join(f"{i}. {v} ({role(v)})" for i, v in enumerate(rk, 1)) or "none")
          + "." + (f" **Exact ties on every criterion**: {rule['ties']} (the candidates' list order decides)."
                   if rule["ties"] else ""), ""]
    h = rule["haiku"]
    if h is not None:
        L += [f"D6, Haiku 5.5 ({SP_CLOSED}) against the best eligible open-weight candidate {h['against']} "
              f"({role(h['against'])}) on {h['shared']} shared prompts: b = {h['b']} (only Haiku failed), c = "
              f"{h['c']} (only {h['against']} failed), exact McNemar p = {h['p']:.4g}; significantly fewer failures: "
              f"{'yes' if h['fewer_failures'] else 'no'}; a 60-loop fit where {h['against']} fits only 40: "
              f"{'yes' if h['fit'] else 'no'}. Clear benefit: **{'yes' if h['clear'] else 'no'}**.", ""]
    head = "**The rule's reading" + ("" if rule["final"] else " (provisional: R1 or a candidate still lacks units, "
                                                              "or the effort probe is not finished)") + "**: "
    L += [head + (f"{rule['pick']} ({role(rule['pick'])}, {setting(rule['pick'])}): {rule['why']}."
                  if rule["pick"] else f"{rule['why']}. The default to propose then is GLM-5.3 high at about 24 "
                                       "loops, as a dated amendment; the alternative is dropping the subset."), "",
          "The winner then runs a pilot of at most 4 loops (D9), which re-checks cost and cut replies in real loops "
          "before a dated PREREG amendment; the researcher decides.", ""]
    return L


def summarise_operational(meta: dict, sample: list[dict], units: list[dict]) -> str:
    """An operational-only run's summary.md (EXPLORATORY): no V, T, dV, dT, would-accept, real-improvement count or
    source score; failures (Wilson 95%) and their kinds, API errors and client time-outs, cut replies, tokens, cost
    per call, call seconds, and, for the second-proposer setup, the effort probe, pairs against R1 and the choice rule
    (``choice_rule``)."""
    args = meta.get("args") or {}
    is_setup = (meta.get("setup") or args.get("setup")) == SP_SETUP
    order = [v for v in VARIANTS if v in set(args.get("variants") or []) | {u["variant"] for u in units}]
    by = {v: [u for u in units if u["variant"] == v] for v in order}
    settings = meta.get("variants") or {}

    def setting(v: str) -> str:
        return (settings.get(v) or {}).get("setting") or variant_setting(v, sample)["setting"]

    def role(v: str) -> str:
        return ROLES.get(v, "") if is_setup else ""

    frontier, total = int(args.get("frontier_prompts") or 0), meta.get("units_total")
    probe = probe_check(sample, units, frontier) if is_setup else {}
    rule = choice_rule(units, [p["id"] for p in sample], probe)
    rows = rule["rows"]
    raw = meta.get("raw_only") or ["results/raw/diag/<run_id>/" + SAMPLE_OUTCOMES,
                                   "results/raw/diag/<run_id>/" + RAW_OUTCOMES]
    L = [f"# {'Second-proposer' if is_setup else 'Proposer'} diagnostic {meta['run_id']} (EXPLORATORY; operational "
         "fields only)", "",
         "Generated by `harness/diag.py`; do not edit by hand. Exploratory: not pre-registered, not a gate input."
         + (" Approved by the researcher on 2026-10-20 (results/decisions.md, D1-D9)." if is_setup else ""), "",
         "**Operational fields only** (D5): failure kinds, cut replies, API errors, tokens, cost and call times. No V, "
         "T, dV, dT, would-accept, real-improvement count or score of the source attempts is read or printed here; "
         f"they stay in raw files ({', '.join(f'`{x}`' for x in raw)}), unread until after the PREREG amendment.", "",
         f"Source run `{meta['source_run']}`: {_composition(sample)}. "
         + ("Every prompt carries the speed line and the 80% headroom line (checked before any call); no variant "
            "inserts a line. " if is_setup else "")
         + f"{len(units)}{f' of {total}' if total else ''} units committed; exit: "
         f"{meta.get('exit_reason', 'running')}. Milestone {meta.get('milestone')}, run cap "
         f"{_usd(meta.get('run_cap_usd'), 2) or 'none'}.", ""]
    L += ["## Variants", "", "| variant | role | setting | licence |", "|---|---|---|---|"]
    L += [f"| {v} | {role(v)} | {setting(v)} | {LICENCES.get(v, ('', None))[0]} |" for v in order]
    L += ["", "Effort levels are each provider's own scale, so a difference between models is the model and its "
              "effort together."
          + (" v11l (GLM-5.3-Flash at low) runs on the probe prompts only." if is_setup else ""), ""]
    if is_setup:  # the effort probe
        L += [f"## The effort probe (D4; the first {frontier} prompts in sample order)", "",
              "Each probed candidate is paired with the same model at another effort: C1 (v10, GLM-5.3 low) with R1 "
              "(v7, high), and C2 (v11, GLM-5.3-Flash high) with v11l (GLM-5.3-Flash low). The setting takes effect "
              "when the lower-effort call has fewer reasoning tokens (output tokens if a call of the pair reports no "
              "reasoning count) on enough of the priced pairs for an exact one-sided sign test at p < "
              f"{PROBE_P} (ties count against). This shows that DeepInfra honours the effort field; for C2 it does "
              "not catch \"high\" run as max (the model's fallback), which the former twin at max did until its "
              "replies ran into the client time-out (the researcher's change of 2026-10-21). D4 names the probe but "
              "not this rule, which the researcher approved with the code. A paid session refuses a probed candidate, "
              "and the choice rule leaves it out, until its probe says it takes effect.", "",
              "| candidate | pair (lower, higher effort) | priced pairs | lower below higher | measure | one-sided p | "
              "verdict |",
              "|---|---|---:|---:|---|---:|---|"]
        for c, r in probe.items():
            L.append(f"| {c} ({role(c)}) | {r['pair'][0]} vs {r['pair'][1]} | {r['pairs']} of {r['prompts']} | "
                     f"{r['lower']} | {r['measure'].replace('_', ' ')} | {r['p']:.4g} | {r['verdict']} |")
        L += [""] + [f"- {c}: {r['pair'][0]} {r['low']}; {r['pair'][1]} {r['high']} "
                     f"({r['measure'].replace('_', ' ')}, per probe prompt)" for c, r in probe.items() if r["pairs"]]
        L += [""]
    # failures
    L += ["## Failures", "",
          "Failures count failed proposals (a reply cut at max tokens fails at the reply stage) and API-error units "
          "(tries ran out on errors that may have been billed), over every committed unit (D5, bar 2). Cut: replies "
          "whose finish reason is \"length\", over the units with a reply (bar 3).", "",
          "| variant | role | units | valid | failed | API errors | failure rate [Wilson 95%] | cut at max tokens "
          "[Wilson 95%] |", "|---|---|---:|---:|---:|---:|---|---|"]
    for v in order:
        x = rows.get(v) or op_metrics([])
        L.append(f"| {v} | {role(v)} | {x['n']} | {x['valid']} | {x['failed']} | {x['api']} | "
                 f"{_rate(x['fail_k'], x['n'])} | {_rate(x['cut'], x['replies'])} |")
    kinds = sorted({(u["failure_stage"], u["failure_kind"]) for u in units if u["status"] == "failed"})
    L += ["", "By stage / kind (counts over each variant's units):", "",
          "| stage / kind | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    for st, k in kinds:
        L.append(f"| {st} / {k} | " + " | ".join(
            str(sum(u["status"] == "failed" and (u["failure_stage"], u["failure_kind"]) == (st, k) for u in by[v]))
            for v in order) + " |")
    L.append("| API error | " + " | ".join(str(sum(u["status"] == "api_error" for u in by[v])) for v in order) + " |")
    L += ["", "By cause tag (exploratory heuristic tags of the failures, as the other diagnostics):", "",
          "| cause | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    for c in CAUSES:
        L.append(f"| {c} | " + " | ".join(str(sum(u.get("cause") == c for u in by[v])) for v in order) + " |")
    # API errors and time-outs
    L += ["", "## API errors and client time-outs", "",
          "Every settled try of each variant (units.jsonl's try log): the failed tries by error kind, the tries that "
          "ran into the client's HTTP time-out (600 s for DeepInfra and Anthropic, 900 s for OpenAI's Flex; bar 4 "
          f"allows at most {BAR_TIMEOUTS}), and the tries whose end was not recorded (settled by a later session's "
          "reconciliation)."
          + (" In this setup the API breaker counts per unit (from 2026-10-21): a unit whose tries all fail is an "
             "API-error unit, and no variant's or session's count ends the run." if is_setup else ""), "",
          "| variant | tries | failed tries by error kind | client time-outs | worst-case rows | end not recorded |",
          "|---|---:|---|---:|---:|---:|"]
    for v in order:
        x = rows.get(v) or op_metrics([])
        kinds_text = ", ".join(f"{k} {n}" for k, n in sorted(x["error_kinds"].items())) or "none"
        L.append(f"| {v} | {x['tries']} | {kinds_text} | {x['timeouts']} | {x['worst_case_rows']} | "
                 f"{x['tries_unrecorded']} |")
    # tokens, cost and call seconds
    L += ["", "## Tokens and cost per call", "",
          "Over the call each unit used, leaving out calls that reported no usage. List cost: the registry's "
          "undiscounted list prices; provider cost: what the provider's response says it billed (DeepInfra reports "
          "it; its promotions show as provider cost below list). Total: every try, worst cases included.", "",
          "| variant | priced calls | usage missing | mean input tokens | mean cached input tokens | "
          "mean output tokens | mean reasoning tokens | mean list $/call | mean provider $/call | total $ |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for v in order:
        x = rows.get(v) or op_metrics([])
        rs = _f(x["reasoning"], 0) + (f" ({x['reasoning_unreported']} not reported)" if x["reasoning_unreported"]
                                       else "")
        L.append(f"| {v} | {x['priced']} | {x['usage_missing']} | {_f(x['input'], 0)} | {_f(x['cached'], 0)} | "
                 f"{_f(x['output'], 0)} | {rs or 'not reported'} | {_f(x['list_per_call'], 6)} | "
                 f"{_f(x['provider_per_call'], 6)} | {_f(x['total_usd'], 4)} |")
    L += ["", "## Call seconds", "",
          "Wall clock of the call each unit used (request to parsed reply), from its stored response; p90 by nearest "
          "rank.", "", "| variant | calls | median s | p90 s | max s | ran (units committed, UTC) |",
          "|---|---:|---:|---:|---:|---|"]
    for v in order:
        x = rows.get(v) or op_metrics([])
        L.append(f"| {v} | {x['replies']} | {_f(x['median_s'], 1)} | {_f(x['p90_s'], 1)} | {_f(x['max_s'], 1)} | "
                 f"{_ran(units, v)} |")
    if is_setup:  # pairs against R1 and the choice rule
        L += _rule_lines(sample, units, order, rule, setting, role)
    returned, redirects = _returned_lines(units, order)
    L += returned + ["", f"Redirects (returned model differs from the requested): {'; '.join(redirects) or 'none'}.",
                     ""]
    status, _ = pin_status(order)
    L += ["## What this does not show", ""]
    if is_setup:
        L += ["- One step per prompt, not whole loops: one-step tests understated real-loop cost 1.4-2.5 times and saw "
              "none of GLM-5.3's in-loop cut replies (D9), so the winner's pilot re-checks both.",
              "- Every prompt's history was built by luna's loops: each other model answers a conversation another "
              "model built.",
              f"- The probe prompts are the first {frontier} in sample order, round-robin over the loops in folder "
              "order: " + _composition([p for p in sample if p["rank"] < frontier]) + "."]
    else:
        L += ["- One step per prompt, not whole loops."]
    L += [f"- Small n: {len(sample)} prompts from {len({p['loop_id'] for p in sample})} loops, not independent "
          "within a loop; one reply per (variant, prompt); intervals are wide and the p-values unadjusted.",
          "- Costs are at the registry's undiscounted list prices; providers' promotions (GLM-5.3-Flash's 50% ends on "
          "2026-10-20) make the billed cost lower while they last.",
          f"- Registry pin status when this summary was written (harness/providers.py): {status}. No returned model is "
          "refused here (redirects are flagged above).",
          "- Operational fields only, by design: nothing here says which model proposes better models; that reading "
          "waits until after the amendment.",
          "- Not pre-registered and not a gate: the rule's reading is a proposal, and the researcher decides.", ""]
    return "\n".join(L)


# the commands ---------------------------------------------------------------------------------------------------
def _variants(text: str) -> list[str]:
    vs = [v.strip() for v in text.split(",") if v.strip()]
    bad = [v for v in vs if v not in VARIANTS]
    if bad or not vs or len(set(vs)) != len(vs):
        raise Refused(f"--variants must be distinct ids among {sorted(VARIANTS)}, not {text!r}")
    return [v for v in VARIANTS if v in vs]


def _lock_state(path: Path) -> str:
    rec = records.lock_holder(path)
    if rec is None:
        return "held (unreadable)" if path.exists() else "free"
    return (f"held by pid {rec.get('pid')} ({rec.get('run_id') or rec.get('purpose_detail') or rec.get('purpose')})"
            if records.holder_alive(rec) else "stale (dead holder)")


def _check(fn) -> str:
    try:
        out = fn()
        return f"ok{f' ({out})' if isinstance(out, str) else ''}"
    except SystemExit as e:
        return f"REFUSED: {e}"
    except Exception as e:
        return f"REFUSED: {type(e).__name__}: {e}"


def _check_specs(specs: dict, sample: list[dict], key: bytes | None) -> None:
    """What the diagnostic can evaluate as the source loop did: refused before any call."""
    for lid, sj in specs.items():
        s = LoopSpec.from_json(sj)
        bad = [why for why, ok in (
            (f"arm {s.arm} (supported: {SUPPORTED_ARMS})", s.arm in SUPPORTED_ARMS),
            (f"full_scoring {s.full_scoring!r} (supported: 'all')", s.full_scoring == "all"),
            ("another sandbox image", s.image_id == config.APPROVED_IMAGE_ID),
            ("not pinned", s.is_pinned()), (f"not implemented: {s.not_implemented()}", not s.not_implemented()),
            ("another key", key is None or fingerprint(key) == s.key_fingerprint)) if not ok]
        if bad:
            raise Refused(f"{lid}: {'; '.join(bad)}")
    if key is not None:
        for p in sample:
            s = LoopSpec.from_json(specs[p["loop_id"]])
            if fit_seed(key, s.namespace, s.instance_id, s.draw, s.fit_seed_policy, t=p["t_next"],
                        loop_id=s.loop_id) != p["fit_seed"]:
                raise Refused(f"{p['id']}: its recorded fit seed does not follow from this key")


def check_machine(specs: dict, host: dict | None = None) -> str:
    """This host is the machine the source loops ran on (``machines.check_host``: it declares that profile and its
    hardware is the profile's): their pinned limits, predict time rule and CV seconds are that machine's, so a reply
    evaluated on another machine would be timed against another machine's budget. Refuses otherwise, and refuses
    source loops of more than one machine. Returns the machine's profile name."""
    names = sorted({sj.get("machine") or machines.REFERENCE for sj in specs.values()})
    if len(names) != 1:
        raise Refused(f"machine: the source loops ran on more than one machine ({names}); a diagnostic evaluates "
                      f"replies under one machine's limits")
    try:
        return machines.check_host(names[0], host)["profile"]
    except machines.MachineMismatch as e:
        raise Refused(f"machine: {e} (the source loops' limits are the {names[0]}'s)") from None


def _check_run_id(run_id: str, roots: Roots) -> None:
    """A diagnostic run id (``diag-...``) whose ledger directory under the paid runs' root is not a loop run's."""
    if not runner.RUN_ID_RE.match(run_id) or not run_id.startswith("diag-"):
        raise Refused("--run-id must start with 'diag-' and be letters, digits, '.', '_' or '-' (no paths)")
    d = ledger_path(roots, run_id).parent
    header = budget.Ledger(d / budget.LEDGER, owner=False).header if (d / budget.LEDGER).is_file() else None
    if (d / "loops").exists() or (header is not None and header.get("experiment") != EXPERIMENT):
        raise Refused(f"{_rel(d)} belongs to a loop run; use another run id")


def load_sample_from(roots: Roots, src: str, run_id: str) -> tuple[dict, dict[str, list], str]:
    """A source diagnostic run's frozen sample as stored (its sample.json), every prompt's messages from the source's
    stored prompt copy, and the sha256 of its sample.json bytes. Refused (before anything is written) unless every
    prompt has a stored copy whose id and recorded hash are the prompt's and whose messages hash to the prompt's
    ``prompt_sha256`` (``prompt.prompt_sha256``: canonical JSON, so the messages are byte-identical)."""
    if not runner.RUN_ID_RE.match(src) or not src.startswith("diag-"):
        raise Refused("--sample-from must be a diagnostic run id (diag-...; letters, digits, '.', '_' or '-')")
    if src == run_id:
        raise Refused("--sample-from names this run; give the run whose frozen sample this run reuses")
    f, raw = Path(roots.out) / src / "sample.json", Path(roots.raw) / src
    if not f.is_file():
        raise Refused(f"no frozen sample at {_rel(f)}")
    data = f.read_bytes()
    frozen = json.loads(data.decode("utf-8"))
    msgs, bad = {}, []
    for p in frozen["prompts"]:
        c = raw / "prompts" / p["loop_id"] / f"a{p['a']:04d}.json"
        if not c.is_file():
            bad.append(f"{p['id']}: no stored prompt copy under {_rel(raw)}")
            continue
        try:  # a copy that is not JSON, or not an object, is refused like one that differs, never a traceback
            obj = records.read_json(c)
        except (OSError, ValueError, RecursionError):
            obj = None
        if not isinstance(obj, dict):
            bad.append(f"{p['id']}: its stored copy is unreadable (not a JSON object)")
            continue
        m = obj.get("messages")
        try:
            ok = (obj.get("id") == p["id"] and obj.get("prompt_sha256") == p["prompt_sha256"]
                  and isinstance(m, list) and prompt.prompt_sha256(m) == p["prompt_sha256"])
        except (TypeError, ValueError, RecursionError):
            ok = False
        if not ok:
            bad.append(f"{p['id']}: its stored copy differs from the frozen sample's prompt")
            continue
        msgs[p["id"]] = m
    if bad:
        raise Refused(f"{src}'s frozen sample cannot be reused: {len(bad)} of {len(frozen['prompts'])} prompts: "
                      + "; ".join(bad[:5]) + (" ..." if len(bad) > 5 else ""))
    return frozen, msgs, hashlib.sha256(data).hexdigest()


def delta_terms(specs: dict, path: Path) -> tuple[dict[str, float], list[str]]:
    """The frozen delta headroom term of each sampled instance (``rules.load_delta_headroom``: the instance's row of
    delta_floor.csv, refused on a card-hash mismatch), and why any could not be read."""
    out, problems = {}, []
    for s in specs.values():
        iid = s["instance_id"]
        if iid in out:
            continue
        try:
            out[iid] = rules.load_delta_headroom(iid, s["card_hash"], Path(path))
        except (OSError, ValueError, KeyError) as e:
            problems.append(f"{iid}: {e}")
    return out, sorted(set(problems))


def cross_inputs(meta: dict, specs: dict, roots: Roots) -> dict | None:
    """What a --sample-from run's summary pairs against (None for any other run): the source run's committed
    units.jsonl and variant settings, its sample.json hash now and at this run's first session, its prompts' hashes,
    its llm science hash, and the delta headroom terms."""
    sf = meta.get("sample_from")
    if not sf:
        return None
    so = Path(roots.out) / sf["run_id"]
    f = so / "sample.json"
    data = f.read_bytes() if f.is_file() else None
    smeta = records.read_json(so / "meta.json") if (so / "meta.json").is_file() else {}
    delta, problems = delta_terms(specs, roots.delta_csv)
    return {"run_id": sf["run_id"], "units": records.read_jsonl(so / "units.jsonl"),
            "settings": smeta.get("variants") or {}, "science": smeta.get("science_hash_now") or {},
            "recorded_sha256": sf.get("sample_sha256"),
            "sample_sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
            "prompts": {p["id"]: p["prompt_sha256"] for p in json.loads(data.decode("utf-8"))["prompts"]}
            if data is not None else {}, "source_prompts": sf.get("prompts"), "delta": delta,
            "delta_problems": problems}


def summary_text(meta: dict, sample: list[dict], units: list[dict], specs: dict, roots: Roots) -> str:
    """summary.md as every writer makes it: the run's prompts (``run_sample``), its rechecks and, for a --sample-from
    run, the cross-run pairs and the switching rule (``cross_inputs``); an operational-only run's operational summary
    (``summarise_operational``: no outcome field)."""
    out = Path(roots.out) / meta["run_id"]
    if (meta.get("args") or {}).get("operational_only"):
        return summarise_operational(meta, sample, units)
    return summarise(meta, run_sample(sample, (meta.get("args") or {}).get("prompts")), units, read_rechecks(out),
                     cross_inputs(meta, specs, roots))


def _unsettled(roots: Roots) -> dict[str, int]:
    """Diagnostic runs whose ledger holds tries without a committed row (counted in recorded spend at their worst
    case until a paid start or ``reconcile`` settles them)."""
    out = {}
    for rid, led in diag_ledgers(roots).items():
        n = len(led.unbatched()) + len(led.open_batches())
        if n:
            out[rid] = n
    return out


SAMPLE_ARGS = {"source_run": SOURCE_RUN, "per_loop": 10, "frontier_prompts": 20}  # a fresh sample's defaults


def _resolve(a, roots: Roots):
    """The run's sample arguments: a fresh sample's from the command line (``SAMPLE_ARGS`` when not given); a
    --sample-from run's from the source's frozen sample (a different value given is refused), loaded and checked
    (``load_sample_from``). Returns (arguments, the source's sample.json, its messages, its hash), the last three
    None without --sample-from."""
    given = {k: getattr(a, k) for k in SAMPLE_ARGS}
    if a.sample_from is None:
        if a.prompts is not None:
            raise Refused("--prompts applies to a --sample-from run only (a fresh sample takes --per-loop)")
        return argparse.Namespace(**{**vars(a), **{k: SAMPLE_ARGS[k] if v is None else v
                                                   for k, v in given.items()}}), None, None, None
    if a.prompts is not None and a.prompts < 1:
        raise Refused("--prompts must be at least 1")
    if a.operational_only:
        raise Refused("an --operational-only run draws its own sample; it takes no --sample-from")
    src, msgs, digest = load_sample_from(roots, a.sample_from, a.run_id)
    if (src.get("args") or {}).get("operational_only"):
        raise Refused(f"{a.sample_from} is an operational-only run: its sample keeps its incumbents raw only, and a "
                      f"--sample-from run's cross-run pairs read outcomes")
    for k, v in given.items():
        if v is not None and v != src["args"].get(k):
            raise Refused(f"--{k.replace('_', '-')} {v!r} differs from {a.sample_from}'s frozen sample "
                          f"({src['args'].get(k)!r}); leave it out with --sample-from")
    return argparse.Namespace(**{**vars(a), **{k: src["args"][k] for k in SAMPLE_ARGS}}), src, msgs, digest


def _apply_setup(a) -> None:
    """--setup fills the run's arguments and settings with the setup's (``SETUPS``); a different value given is
    refused. --variants may name a subset of the setup's variants (this session's), and --probe (the setup's effort
    probe) takes none."""
    if a.setup is None:
        if a.probe:
            raise Refused(f"--probe is the {SP_SETUP} setup's effort probe (--setup {SP_SETUP})")
        return
    st = SETUPS[a.setup]
    if a.sample_from is not None or a.prompts is not None:
        raise Refused(f"--setup {a.setup} draws its own sample; it takes no --sample-from or --prompts")
    for k in ("source_run", "per_loop", "frontier_prompts", "milestone", "max_usd", "operational_only"):
        given = getattr(a, k)
        if given is not None and given != st[k]:
            raise Refused(f"--{k.replace('_', '-')} {given!r} differs from the {a.setup} setup's {st[k]!r}; leave it "
                          f"out with --setup")
        setattr(a, k, st[k])
    if a.probe and a.variants is not None:
        raise Refused("--probe runs the effort probe's own variants (v7, v10, v11, v11l); leave --variants out")


def _settings(a, frozen_args: dict | None) -> dict:
    """The run's setup, milestone, per-run cap and operational-only flag (``RUN_SETTINGS``): an existing run's frozen
    ones (a run that predates them: the defaults), a different value given refused; a new run's as given, else the
    defaults."""
    given = {k: getattr(a, k) for k in RUN_SETTINGS}
    if frozen_args is None:
        out = {k: RUN_SETTINGS[k] if v is None else v for k, v in given.items()}
    else:
        out = {k: frozen_args.get(k, RUN_SETTINGS[k]) for k in RUN_SETTINGS}
        bad = [k for k, v in given.items() if v is not None and v != out[k]]
        if bad:
            raise Refused(f"run {a.run_id} was started with " + ", ".join(f"{k} {out[k]!r}" for k in bad)
                          + "; leave them out or use a new run id")
    if out["milestone"] not in budget.MILESTONE_CAPS:
        raise Refused(f"--milestone must be one of {sorted(budget.MILESTONE_CAPS)} (PLAN §13's caps)")
    if out["max_usd"] is not None and not 0 < out["max_usd"] < math.inf:
        raise Refused("--max-usd must be a positive number of dollars")
    return out


def _non_default(settings: dict) -> dict:
    """The settings a run's frozen arguments record: those that differ from ``RUN_SETTINGS`` (a run without them reads
    as before 2026-10-20)."""
    return {k: v for k, v in settings.items() if v != RUN_SETTINGS[k]}


def _check_variants(variants: list[str], args: dict, settings: dict) -> None:
    """A setup run's sessions run its own variants and nothing else; the setup's own variants run nowhere else; and no
    variant of a setup run inserts a line (its prompts carry them)."""
    if settings["setup"]:
        bad = [v for v in variants if v not in args["variants"]]
        if bad:
            raise Refused(f"{', '.join(bad)} not among the {settings['setup']} setup's variants {args['variants']}")
        lines = [v for v in args["variants"] if VARIANTS[v].b_lines or VARIANTS[v].speed_line]
        if lines:
            raise Refused(f"{', '.join(lines)} would insert a line the setup's prompts already carry")
    else:
        bad = [v for v in variants if v in SETUP_ONLY]
        if bad:
            raise Refused(f"{', '.join(bad)} run only in the {SP_SETUP} setup (--setup {SP_SETUP})")


def _stored_msgs(raw: Path, sample: list[dict]) -> dict[str, list]:
    """A frozen sample's stored prompt copies (the messages its units are sent), by prompt id; a missing copy is
    absent."""
    out = {}
    for p in sample:
        f = Path(raw) / "prompts" / p["loop_id"] / f"a{p['a']:04d}.json"
        if f.is_file():
            out[p["id"]] = records.read_json(f)["messages"]
    return out


def _composition(sample: list[dict]) -> str:
    """The sample's prompts by validation size and by instance (D3 discloses it)."""
    by_n, by_i = _count(p["n_val"] for p in sample), _count(p["instance_id"] for p in sample)
    return (f"{len(sample)} prompts from {len({p['loop_id'] for p in sample})} loops; by n: "
            + ", ".join(f"{n:,} {k}" for n, k in sorted(by_n.items())) + "; by instance: "
            + ", ".join(f"{i} {k}" for i, k in sorted(by_i.items())))


def _probe_line(probe: dict) -> str:
    """The effort probe's state, one clause per probed candidate (``probe_check``)."""
    parts = []
    for c, r in probe.items():
        lack = f"; {r['missing']} of {r['prompts']} probe prompts lack a unit of the pair" if r["missing"] else ""
        parts.append(f"{c} ({ROLES[c]}) {r['verdict']}: {r['pair'][0]} below {r['pair'][1]} on {r['lower']} of "
                     f"{r['pairs']} priced pairs ({r['measure'].replace('_', ' ')}; one-sided sign test p = "
                     f"{r['p']:.4g}{lack})")
    return "; ".join(parts)


def cmd_run(a, roots: Roots, git_state, data, evaluator_factory, fault, sleep) -> int:
    _check_run_id(a.run_id, roots)
    if not 1 <= a.calls_in_flight <= 8:
        raise Refused("--calls-in-flight is between 1 and 8")
    _apply_setup(a)
    a, src, src_msgs, src_hash = _resolve(a, roots)
    if a.per_loop < 1 or a.frontier_prompts < 0:
        raise Refused("--per-loop must be at least 1 and --frontier-prompts at least 0")
    source = Path(a.source_root) if a.source_root else Path(roots.source)
    out, raw = Path(roots.out) / a.run_id, Path(roots.raw) / a.run_id
    fixed = {"source_run": a.source_run, "per_loop": a.per_loop, "frontier_prompts": a.frontier_prompts}
    reused = {"sample_from": a.sample_from, "prompts": a.prompts}  # absent from any other run's arguments
    seed = None  # a --sample-from run's first session: the sample.json it writes (the source's prompts, as stored)
    if (out / "sample.json").is_file():  # an existing run: its sample, and its first session's variants by default
        # a sample frozen before round 3: speed-line refusals from its prompt copies; an operational-only run's
        # incumbents from its raw file (a paid session needs them)
        frozen = frozen_sample(out, raw, outcomes=not a.dry_run)
        if {k: frozen["args"].get(k) for k in fixed} != fixed or \
                {k: frozen["args"].get(k) for k in reused} != reused:
            raise Refused(f"run {a.run_id} was started with {frozen['args']}; use a new run id (the old run's calls "
                          f"stay counted in recorded spend; the next paid start, or `harness.diag reconcile --run-id "
                          f"{a.run_id}`, settles any it left in flight)")
        if src is not None and (frozen.get("sample_from") or {}).get("sample_sha256") != src_hash:
            raise Refused(f"{a.sample_from}'s sample.json changed since run {a.run_id} copied it (sha256 now "
                          f"{src_hash[:16]}); its cross-run pairs would not hold")
        settings = _settings(a, frozen["args"])
        variants = _variants(a.variants) if a.variants is not None else list(frozen["args"]["variants"])
        args, sample, specs, msgs = frozen["args"], frozen["prompts"], frozen["specs"], None
        sfrom = frozen.get("sample_from")
    elif src is not None:  # a new run on another run's frozen sample: its prompts, specs and arguments
        settings = _settings(a, None)
        if a.variants is None:
            raise Refused("a --sample-from run needs --variants (the default set would repeat the source's rounds)")
        variants = _variants(a.variants)
        args = {"source_run": a.source_run, "per_loop": a.per_loop, "variants": variants,
                "frontier_prompts": a.frontier_prompts, "sample_from": a.sample_from,
                **({"prompts": a.prompts} if a.prompts is not None else {}), **_non_default(settings)}
        sfrom = {"run_id": a.sample_from, "sample_sha256": src_hash, "prompts": len(src["prompts"]),
                 "prompts_used": a.prompts}
        seed = {"args": args, "prompts": src["prompts"], "specs": src["specs"], "source_root": src.get("source_root"),
                "sample_from": sfrom}
        sample, msgs, specs = copy.deepcopy(src["prompts"]), src_msgs, src["specs"]
        speed_refusals(sample, Path(roots.raw) / a.sample_from)  # as the source's own summary counts them (memory)
    else:
        settings = _settings(a, None)
        if settings["setup"]:  # the setup's variants are the run's; a session may run a subset
            every = list(SETUPS[settings["setup"]]["variants"])
            variants = _variants(a.variants) if a.variants is not None else every
        else:
            every = variants = _variants(a.variants) if a.variants is not None else list(DEFAULT_VARIANTS)
        args = {"source_run": a.source_run, "per_loop": a.per_loop, "variants": every,
                "frontier_prompts": a.frontier_prompts, **_non_default(settings)}
        sample, msgs, specs = build_sample(source, a.source_run, a.per_loop, a.frontier_prompts)
        sfrom = None
    _check_variants(variants, args, settings)
    if a.probe:  # the effort probe: its variants on the probe prompts only
        variants = [v for v in args["variants"] if v in PROBE_VARIANTS]
    units = units_of(sample, variants, a.frontier_prompts, args.get("prompts"))
    if a.probe:
        units = [u for u in units if u.p["rank"] < a.frontier_prompts]
    for u in units:  # an effort the provider would run as another one: refused before anything (llm refuses it too)
        prov, p = call_for(u)
        try:
            prov.check_effort(p.model, p.reasoning_effort)
        except providers.ProviderError as e:
            raise Refused(f"{u.v.id}: {e}") from None
    done_recs = records.read_jsonl(out / "units.jsonl")
    done = {r["unit"] for r in done_recs}
    left = [u for u in units if u.key not in done]
    others, this = {}, {u.key for u in units}
    for k in done - this:  # finished units of variants this session leaves alone
        others[k.split("/", 1)[0]] = others.get(k.split("/", 1)[0], 0) + 1
    worst = {v: sum(unit_bound(u, unit_bytes(u)) for u in left if u.v.id == v) for v in variants}
    total = sum(worst.values())
    ms, run_cap = settings["milestone"], settings["max_usd"]
    # the setup's checks: its prompts carry the speed and headroom lines; its probed candidates wait for the probe
    probe = probe_check(sample, done_recs, a.frontier_prompts) if settings["setup"] else {}
    gated = [] if a.probe else [v for v in variants if v in probe and probe[v]["verdict"] != "takes effect"
                                and any(u.v.id == v for u in left)]
    lines, copies = None, None
    if settings["setup"]:
        copies = msgs if msgs is not None else _stored_msgs(raw, sample)
        lines = missing_lines(copies)
        lines["no stored copy"] = [p["id"] for p in sample if p["id"] not in copies]
    git = git_state()
    clean = git.get("git_dirty_tracked") is False and git.get("git_untracked_code") is False
    src_lock = Path(source) / budget.PAID_LOCK
    print(f"source {_rel(source / a.source_run)}: {len(sample)} prompts from {len(specs)} loops")
    print(f"run settings: setup {settings['setup'] or 'none'}; milestone {ms} (cap ${budget.milestone_cap(ms):.2f}); "
          f"run cap {'none' if run_cap is None else f'${run_cap:.2f}'}; operational only: "
          f"{'yes (outcome fields raw only)' if settings['operational_only'] else 'no'}"
          + (f"; this session: the effort probe ({', '.join(variants)} on the first {a.frontier_prompts} prompts)"
             if a.probe else ""))
    if sfrom is not None:
        print(f"sample: {sfrom['run_id']}'s frozen sample (its sample.json sha256 {sfrom['sample_sha256']}); every "
              f"stored prompt copy checked against it: byte-identical"
              + (f"; this run uses the first {args['prompts']} prompts in sample order" if args.get("prompts")
                 else ""))
    for lid in specs:
        print(f"  {lid}: a = {[p['a'] for p in sample if p['loop_id'] == lid]}"
              f"; {'the probe' if settings['setup'] else 'v4'}'s: "
              f"{[p['a'] for p in sample if p['loop_id'] == lid and p['rank'] < a.frontier_prompts]}")
    if settings["setup"]:
        print(f"composition: {_composition(sample)}")
        print(f"lines the prompts must carry (none inserted): speed line missing or repeated in "
              f"{len(lines['speed'])}, 80% headroom line in {len(lines['headroom'])}, no stored copy "
              f"{len(lines['no stored copy'])}, of {len(sample)} prompts"
              + (" (a new run's copies are written by its first paid session)" if msgs is not None else ""))
        print(f"effort probe: {_probe_line(probe)}")
        if gated:
            print(f"probe gate: {', '.join(gated)} cannot run until the probe shows its effort setting takes effect "
                  f"(a paid session refuses)")
    print(f"variants: this session {variants}; the run's {'setup' if settings['setup'] else 'first session'} "
          f"{args['variants']}")
    print(f"units: {len(units)} ({len(left)} to do): " + ", ".join(
        f"{v} {VARIANTS[v].name} {sum(u.v.id == v for u in units)} ({sum(u.v.id == v for u in left)} to do, "
        f"${worst[v]:.4f} worst case)" for v in variants))
    print(f"finished units of other variants (never called or written again): "
          f"{', '.join(f'{v} {n}' for v, n in sorted(others.items())) or 'none'}")
    if not settings["setup"]:
        print(f"v1 refused (anchor missing): {[p['id'] for p in sample if p['b_refused']]}")
    if any(VARIANTS[v].speed_line for v in variants):
        unchecked = [p["id"] for p in sample if speed_unchecked(p)]
        refused = [p["id"] for p in sample if s_refused(p) and p["id"] not in unchecked]
        print(f"speed line refused (anchor missing): {refused}; not checked (no matching stored prompt copy; left out "
              f"too): {unchecked}")
    if a.dry_run:
        meta_path = out / "meta.json"
        if meta_path.is_file():
            first = records.read_json(meta_path).get("science_hash_now")
            now = {k: config.science_hash(k) for k in sorted({s["proposer"]["kind"] for s in specs.values()})}
            same = "same as the first session" if first == now else \
                "CHANGED since the first session (a paid session refuses this run id)"
            print(f"science hash: {same} {now}")
        spend = budget.spend_summary(Path(roots.loops_raw), ms, Path(roots.costs_csv))
        cap = budget.milestone_cap(ms)
        fits = spend.total + total <= llm.APPROVED_USD and spend.milestone + total <= cap and not spend.lost_batches
        print(f"worst case ${total:.4f}; recorded spend ${spend.total:.4f} ({ms} ${spend.milestone:.4f}; "
              f"costs.csv {_rel(roots.costs_csv)}, ledgers under {_rel(roots.loops_raw)}); approved "
              f"${llm.APPROVED_USD:.2f}, {ms} cap ${cap:.2f}: {'fits' if fits else 'DOES NOT FIT'}")
        if run_cap is not None:
            mine = run_spend(roots, a.run_id)
            print(f"run cap ${run_cap:.2f}: this run's recorded spend ${mine:.4f} + this session's worst case "
                  f"${total:.4f} = ${mine + total:.4f}: {'fits' if mine + total <= run_cap else 'DOES NOT FIT'}")
        if spend.lost_batches:
            print(f"REFUSED: {budget.lost_message(list(spend.lost_batches))}")
        print(f"diagnostic tries without a committed row (counted at their worst case; the next paid start settles "
              f"them): {_unsettled(roots) or 'none'}")
        why = git.get("dirty_reasons") or git.get("untracked_code") or git.get("error")
        print(f"tree: {'clean' if clean else f'NOT CLEAN ({why})'}")
        print(f"machine: {_check(lambda: check_machine(specs, roots.host))}")
        print("red-team gate: "
              f"{_check(lambda: runner.redteam_gate(Path(roots.redteam), host=roots.host)['redteam_run_id'])}")
        print(f"sandbox image: {_check(runner.check_image)}")
        print(f"paid.lock ({_rel(roots.loops_raw)}): {_lock_state(Path(roots.loops_raw) / budget.PAID_LOCK)}")
        if src_lock.resolve() != (Path(roots.loops_raw) / budget.PAID_LOCK).resolve():
            print(f"paid.lock under the source root ({_rel(source)}): {_lock_state(src_lock)}")
        print(f"source specs: {_check(lambda: _check_specs(specs, sample, None))} (key and fit seeds are checked by "
              f"a real run)")
        return 0
    # the paid path: every refusal before anything is written
    if not clean:
        why = git.get("dirty_reasons") or git.get("untracked_code") or git.get("error")
        raise Refused(f"a paid run needs a clean tree by the git-state rule (the costs.csv rows record the commit): "
                      f"{why}")
    if lines is not None and any(lines.values()):
        raise Refused("the setup's prompts must each carry one speed line and one 80% headroom line, with a stored "
                      "copy (no variant inserts a line): " + "; ".join(f"{k}: {', '.join(v[:3])}"
                                                                        f"{' ...' if len(v) > 3 else ''}"
                                                                        for k, v in lines.items() if v))
    if gated:
        raise Refused(f"the effort probe has not shown that {', '.join(gated)}'s effort setting takes effect "
                      f"({_probe_line({v: probe[v] for v in gated})}): run the probe first (--probe), or stop and ask "
                      f"the researcher (D4), or leave {', '.join(gated)} out with --variants")
    led = ledger_path(roots, a.run_id)
    header = (budget.Ledger(led, owner=False).header or {}) if led.is_file() else None
    if header is not None and (header.get("milestone"), header.get("max_usd")) != (ms, run_cap):
        raise Refused(f"{_rel(led)} is milestone {header.get('milestone')} with run cap {header.get('max_usd')}, not "
                      f"{ms} with {run_cap}; use a new run id")
    check_machine(specs, roots.host)  # the source loops' limits are their machine's
    redteam = runner.redteam_gate(Path(roots.redteam), host=roots.host)
    if evaluator_factory is None:
        runner.check_image()
    if src_lock.resolve() != (Path(roots.loops_raw) / budget.PAID_LOCK).resolve() and \
            _lock_state(src_lock).startswith("held"):
        raise Refused(f"the source root's paid.lock is {_lock_state(src_lock)}")
    try:
        lock = budget.take_paid_lock(Path(roots.loops_raw), purpose_detail="proposer-diagnostic", run_id=a.run_id)
    except budget.PaidLockHeld as e:
        raise Refused(str(e)) from None
    run_lock = raw / "run.lock"
    try:
        raw.mkdir(parents=True, exist_ok=True)
        if not records.take_lock(run_lock, purpose="diag", run_id=a.run_id):
            raise Refused(f"run {a.run_id} is held by {records.lock_holder(run_lock)}")
        try:
            return _paid(a, roots, raw, out, args, variants, sample, msgs, specs, units, git, redteam, data,
                         evaluator_factory, fault, sleep, seed=seed, sfrom=sfrom, settings=settings)
        finally:
            records.close_jsonl()
            records.release_lock(run_lock)
    finally:
        budget.release_paid_lock(lock)


def _science(specs: dict) -> dict:
    """The science hash now, per proposer kind of the source specs (meta.json's ``science_hash_now``)."""
    return {k: config.science_hash(k) for k in sorted({s["proposer"]["kind"] for s in specs.values()})}


def _check_data(specs: dict, sample: list[dict], data):
    """The key and the instance cards the source loops were run with (their fingerprint, fit seeds and card
    hashes), checked before anything is evaluated; returns the data (``runner.CardData`` by default)."""
    data = data if data is not None else runner.CardData()
    _check_specs(specs, sample, data.key)
    for iid in sorted({p["instance_id"] for p in sample}):
        hashes = {s["card_hash"] for s in specs.values() if s["instance_id"] == iid}
        if {data.instance(iid).card_hash()} != hashes:
            raise Refused(f"{iid}: the card hash differs from the source specs'")
    return data


def _evaluator(roots: Roots, evaluator_factory, token: str):
    """The sandbox evaluator (after removing dead runners' orphans), or the tests' factory."""
    if evaluator_factory is not None:
        return evaluator_factory(token)
    from .evaluator import SandboxEvaluator, remove_orphans

    work = mounts.work_root(mounts.mount_root(roots.mount, roots.local))
    remove_orphans(work)
    return SandboxEvaluator(token, work, disk_floor_gb=roots.disk_floor_gb)


def _paid(a, roots, raw, out, args, variants, sample, msgs, specs, units, git, redteam, data, evaluator_factory,
          fault, sleep, seed: dict | None = None, sfrom: dict | None = None, settings: dict | None = None) -> int:
    """The paid session under paid.lock and run.lock: the key, data, science-code and budget checks before anything
    is written (``settings``: the run's milestone, per-run cap and operational-only flag); then every diagnostic run's
    reconciliation, the frozen sample (``seed``: a --sample-from run's, the source's prompts as stored; an
    operational-only run's without its incumbents and source outcomes, which go to the raw ``SAMPLE_OUTCOMES`` first),
    meta.json (``sfrom``: the source run and its sample's hash) and the units."""
    settings = {**RUN_SETTINGS, **(settings or {})}
    ms, run_cap, operational = settings["milestone"], settings["max_usd"], settings["operational_only"]
    data = _check_data(specs, sample, data)
    meta_path = out / "meta.json"
    science = _science(specs)
    if meta_path.is_file() and records.read_json(meta_path).get("science_hash_now") != science:
        raise Refused(f"run {a.run_id}'s science code changed since its first session (the units would not be "
                      f"comparable); use a new run id")
    keys = {}
    for name in sorted({call_for(u)[0].name for u in units}):
        try:
            keys[name] = llm.api_key(Path(roots.env_file), providers.get(name))
        except llm.LLMError as e:
            raise Refused(str(e)) from None
        runner.register_secret(keys[name])

    def spend_check(left: list[Unit]):
        """The batch's worst case within the approved piece and the milestone's cap, and within the per-run cap with
        this run's recorded spend; returns (the spend summary, this run's recorded spend)."""
        worst_left = sum(unit_bound(u, unit_bytes(u)) for u in left)
        try:
            got = llm_smoke.check_spend(worst_left, ms, roots)
        except llm.BudgetExceeded as e:
            raise Refused(str(e)) from None
        mine = run_spend(roots, a.run_id)
        if run_cap is not None and mine + worst_left > run_cap:
            raise Refused(f"this run's recorded spend ${mine:.4f} + the remaining units' worst case ${worst_left:.4f} "
                          f"would pass its cap ${run_cap:.2f} (--max-usd); ask the researcher before going on")
        return got, mine

    done = {r["unit"] for r in records.read_jsonl(out / "units.jsonl")}
    spend_check([u for u in units if u.key not in done])
    token = secrets.token_hex(4)
    evaluator = _evaluator(roots, evaluator_factory, token)
    others = reconcile_runs(roots, sorted(set(diag_ledgers(roots)) - {a.run_id}))
    for log in (raw / "events.jsonl", out / "units.jsonl", *([raw / RAW_OUTCOMES] if operational else [])):
        records.open_jsonl(log)  # this process owns the logs: a torn tail is cut
    r = Run(a, roots, sample, specs, units, data, evaluator, keys, git, fault=fault, sleep=sleep, settings=settings)
    evaluator.on_event = r.event
    reconciled = r.reconcile()
    left = [u for u in units if u.key not in r.done]
    spend, mine = spend_check(left)  # with the reconciled rows
    worst = sum(unit_bound(u, unit_bytes(u)) for u in left)
    r.spent, r.room = 0.0, min(llm.APPROVED_USD - spend.total, budget.milestone_cap(ms) - spend.milestone,
                               math.inf if run_cap is None else run_cap - mine)
    if msgs is not None:  # the first session freezes the sample and copies its prompts
        for p in sample:
            records.write_json(raw / "prompts" / p["loop_id"] / f"a{p['a']:04d}.json",
                               {"id": p["id"], "messages": msgs[p["id"]], "prompt_sha256": p["prompt_sha256"]}, r.tmp)
        doc = seed if seed is not None else {"args": args, "prompts": sample, "specs": specs,
                                             "source_root": _rel(Path(a.source_root or roots.source))}
        if operational:  # the incumbents and source outcomes stay raw (written first: sample.json implies them)
            records.write_json(raw / SAMPLE_OUTCOMES, {"run_id": a.run_id, "prompts": {
                p["id"]: {k: p[k] for k in ("parent", "orig")} for p in sample}}, r.tmp)
            doc = {**doc, "prompts": [public_prompt(p) for p in sample]}
        records.write_json(out / "sample.json", doc, r.tmp)
    meta = records.read_json(meta_path) if meta_path.is_file() else \
        _meta_start(a, args, sample, specs, git, redteam, data, raw, roots, sfrom, settings)
    for v in variants:  # a variant added in a later session joins the run's settings
        meta["variants"].setdefault(v, variant_setting(v, sample))
    session = {"started_utc": records.utc_now(), "git_commit": git.get("git_commit"),
               "git_dirty_tracked": git.get("git_dirty_tracked"), "git_untracked_code": git.get("git_untracked_code"),
               "redteam_run_id": redteam.get("redteam_run_id"), "science_hash": science,
               "diag_sha256": config.files_hash(["harness/diag.py"]), "spent_before_usd": spend.total,
               "run_spent_before_usd": mine, "worst_case_usd": worst, "tries_reconciled": reconciled,
               "other_runs_reconciled": others, "token": token, "variants": variants, "probe": bool(a.probe),
               "api_breaker": r.breaker,
               **({"speed_line": B_LINE_2} if any(VARIANTS[v].speed_line for v in variants) else {})}
    meta.setdefault("sessions", []).append(session)
    records.write_json(meta_path, runner.scrub_all(meta), r.tmp)
    print(f"recorded spend ${spend.total:.4f} ({ms} ${spend.milestone:.4f}; this run ${mine:.4f}); the remaining "
          f"units' worst case ${worst:.4f}; approved ${llm.APPROVED_USD:.2f}, {ms} cap ${budget.milestone_cap(ms):.2f}"
          + (f", run cap ${run_cap:.2f}" if run_cap is not None else ""))
    exit_reason = "error"
    try:
        exit_reason = r.run()
    finally:
        r.release_streams()
        try:
            evaluator.close()
        except Exception as e:
            r.event({"event": "evaluator_close_failed", "error": type(e).__name__})
        after = budget.spend_summary(Path(roots.loops_raw), ms, Path(roots.costs_csv))
        unit_recs = records.read_jsonl(out / "units.jsonl")
        session.update(ended_utc=records.utc_now(), exit_reason=exit_reason, spent_after_usd=after.total,
                       run_spent_after_usd=run_spend(roots, a.run_id))
        every = units_of(sample, list(meta["variants"]), args["frontier_prompts"], args.get("prompts"))  # all
        finished = {x["unit"] for x in unit_recs}
        pending = sum(u.key not in finished for u in every)
        # the run's exit: a session that finished its own variants leaves the run incomplete while others are pending
        run_exit = exit_reason if exit_reason != "completed" or not pending else \
            f"incomplete: {pending} units of the run's other variants pending (this session completed)"
        meta.update(exit_reason=run_exit, units_done=len(unit_recs), units_total=len(every),
                    totals=_totals(unit_recs, records.read_jsonl(raw / RAW_OUTCOMES) if operational else None),
                    last_utc=records.utc_now())
        records.write_json(meta_path, runner.scrub_all(meta), r.tmp)
        (out / "summary.md").write_text(summary_text(meta, sample, unit_recs, specs, roots), encoding="utf-8",
                                        newline="\n")
    print(f"exit: {exit_reason}; {sum(u.key in r.done for u in units)} of this session's {len(units)} units done; "
          f"summary {_rel(out / 'summary.md')}")
    return 0 if exit_reason in ("completed", "stopped by request") else 1


def _totals(units: list[dict], raw_outcomes: list[dict] | None = None) -> dict:
    """meta.json's totals; an operational-only run's CPU seconds are summed from its raw outcomes file (the last line
    of each committed unit), since its committed lines leave them out."""
    cs = [u["call"] for u in units if u.get("call")]
    if raw_outcomes is None:
        cpu = sum(u.get("cpu_seconds") or 0.0 for u in units)
    else:
        last = {r["unit"]: r for r in raw_outcomes}
        cpu = sum((last.get(u["unit"]) or {}).get("cpu_seconds") or 0.0 for u in units)
    return {"calls": sum(u["calls"] for u in units), "cost_usd": sum(u["cost_usd"] for u in units),
            **{k: sum(c[k] for c in cs) for k in ("input_tokens", "cached_input_tokens", "output_tokens",
                                                  "reasoning_tokens")},
            "cpu_core_hours": cpu / 3600.0, "models_returned": sorted({c["model_returned"] for c in cs})}


def _meta_start(a, args, sample, specs, git, redteam, data, raw: Path, roots: Roots, sfrom: dict | None = None,
                settings: dict | None = None) -> dict:
    """The CLAUDE.md run fields that apply to a diagnostic (written once, at the first session); a --sample-from run
    also records the source run and its sample.json's sha256 (``sample_from``). The run's milestone, per-run cap and
    operational-only flag (``settings``) are recorded; the second-proposer setup's roles and choice rule too."""
    settings = {**RUN_SETTINGS, **(settings or {})}
    ms = settings["milestone"]
    loops = {lid: {k: s[k] for k in ("instance_id", "card_hash", "draw", "n_val", "arm", "disclosure", "K",
                                     "history_window", "feedback_digits", "template_version", "science_hash",
                                     "limits", "predict_time")} for lid, s in specs.items()}
    now = {k: config.science_hash(k) for k in sorted({s["proposer"]["kind"] for s in specs.values()})}
    setting = {v: variant_setting(v, sample) for v in args["variants"]}
    return {"experiment": EXPERIMENT, "exploratory": True, "run_id": a.run_id, "source_run": a.source_run,
            "args": args, "prereg_version": None, "git_commit": git.get("git_commit"),
            "git_dirty_tracked": git.get("git_dirty_tracked"), "git_untracked_code": git.get("git_untracked_code"),
            "redteam_run_id": redteam.get("redteam_run_id"), "image_id": config.APPROVED_IMAGE_ID,
            "host_packages": config.host_package_versions(), "sandbox_packages": prompt.sandbox_packages(),
            "python": sys.version.split()[0], "key_fingerprint": fingerprint(data.key),
            "science_hash_now": now, "science_hash_source": sorted({s["science_hash"] for s in specs.values()}),
            "science_code_changed": any(s["science_hash"] != now[s["proposer"]["kind"]] for s in specs.values()),
            "b_lines": [B_LINE_1, B_LINE_2], "b_lines_check": {**B_CHECK, "approved_line_1": B_LINE_1_APPROVED},
            # the prompts this run uses (a --prompts probe: the first N of the source sample's, which sample_from
            # records)
            "variants": setting, "loops": loops, "prompts": len(run_sample(sample, args.get("prompts"))),
            "milestone": ms, "approved_usd": llm.APPROVED_USD, "milestone_cap_usd": budget.milestone_cap(ms),
            "run_cap_usd": settings["max_usd"], "operational_only": settings["operational_only"],
            "setup": settings["setup"], "raw_log": _rel(raw), "ledger": _rel(ledger_path(roots, a.run_id)),
            "created_utc": records.utc_now(), **({"sample_from": dict(sfrom)} if sfrom else {}),
            **({"raw_only": [_rel(raw / SAMPLE_OUTCOMES), _rel(raw / RAW_OUTCOMES)]} if settings["operational_only"]
               else {}),
            **({"roles": {v: ROLES[v] for v in args["variants"]}, "choice_rule": choice_rule_constants(),
                "prompts_carry": ["speed line", "80% headroom line"]} if settings["setup"] else {})}


def cmd_summary(a, roots: Roots) -> int:
    out = Path(roots.out) / a.run_id
    meta, frozen = records.read_json(out / "meta.json"), frozen_sample(out, Path(roots.raw) / a.run_id)
    text = summary_text(meta, frozen["prompts"], records.read_jsonl(out / "units.jsonl"), frozen["specs"], roots)
    (out / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    print(text)
    return 0


def cmd_reconcile(a, roots: Roots) -> int:
    """Settle diagnostic runs that will not be resumed (``--all``: every one under the paid runs' root), under
    paid.lock: their tries left in flight get their costs.csv rows."""
    if a.run_id is not None:
        _check_run_id(a.run_id, roots)
    ids = [a.run_id] if a.run_id else sorted(diag_ledgers(roots))
    try:
        lock = budget.take_paid_lock(Path(roots.loops_raw), purpose_detail="diag reconcile")
    except budget.PaidLockHeld as e:
        raise Refused(str(e)) from None
    try:
        if budget.spend_summary(Path(roots.loops_raw), DEFAULT_MILESTONE, Path(roots.costs_csv)).lost_batches:
            raise Refused("costs.csv lacks committed rows; restore them before reconciling")
        print(json.dumps(reconcile_runs(roots, ids), indent=1))
    finally:
        records.close_jsonl()
        budget.release_paid_lock(lock)
    return 0


def cmd_recheck(a, roots: Roots, git_state, data, evaluator_factory, fault, sleep) -> int:
    """The offline recheck of a run's predict time-outs (the module docstring): no API call, no key, no paid.lock;
    never writes units.jsonl, costs.csv or a ledger. Every refusal comes before anything is written."""
    _check_run_id(a.run_id, roots)
    f = float(a.predict_factor)
    if not 1.0 < f <= 10.0 or round(f, 2) != f:
        raise Refused("--predict-factor is above 1 and at most 10, in hundredths (2.0, 1.25, ...)")
    if not 1 <= a.workers <= N_SLOTS:
        raise Refused(f"--workers is between 1 and {N_SLOTS} (the machine's CPU slots)")
    out, raw = Path(roots.out) / a.run_id, Path(roots.raw) / a.run_id
    if not all((out / n).is_file() for n in ("sample.json", "meta.json", "units.jsonl")):
        raise Refused(f"no diagnostic run {a.run_id} with finished units under {_rel(out)}")
    frozen, meta = frozen_sample(out, raw), records.read_json(out / "meta.json")
    if (frozen.get("args") or {}).get("operational_only"):
        raise Refused(f"run {a.run_id} is operational-only: a recheck's committed records hold scores, which stay raw "
                      f"until after the amendment (D5)")
    sample, specs = frozen["prompts"], frozen["specs"]
    variants = _variants(a.variants) if a.variants is not None else list(RECHECK_VARIANTS)
    tag, path = recheck_tag(f), recheck_path(roots, a.run_id, f)
    rraw = raw / f"recheck-{tag}"
    units = records.read_jsonl(out / "units.jsonl")
    items = recheck_items(units, variants)
    done = {r["unit"] for r in records.read_jsonl(path)}
    left = [u for u in items if u["unit"] not in done]
    missing = [u["unit"] for u in left if not stored_reply(raw, u).is_file()]  # a recorded item needs none
    science = _science(specs)
    same = meta.get("science_hash_now") == science
    lspecs = {lid: LoopSpec.from_json(s) for lid, s in specs.items()}

    def bound_s(u: dict) -> float:
        """An item's most container time: its train limit, the scaled predict limit and a purity check."""
        s = lspecs[u["loop_id"]]
        return (float(s.limits["train_seconds"]) + f * float(u.get("predict_timeout_s") or 0.0)
                + rules.predict_timeout_s(int(s.purity["rows"]), **s.predict_time))

    print(f"run {a.run_id}: predict time-outs evaluated again at {tag}x the predict limit -> {_rel(path)} "
          f"(raw {_rel(rraw)})")
    print(f"variants: {variants}")
    for v in variants:
        vs = [u for u in items if u["variant"] == v]
        print(f"  {v} {VARIANTS[v].name}: {len(vs)} timed out ({sum(u['unit'] not in done for u in vs)} to do)")
        for u in vs:
            lim = float(u.get("predict_timeout_s") or 0.0)
            print(f"    {u['prompt']}: predict limit {lim:.1f} s -> {f * lim:.1f} s; train "
                  f"{u.get('train_seconds') or 0:.1f} s in the run{' (done)' if u['unit'] in done else ''}")
    hours = sum(bound_s(u) for u in left) / 3600.0
    print(f"items: {len(items)} ({len(left)} to do); at most {hours:.2f} container-hours if every one ran to its "
          f"limits (about {hours / a.workers:.2f} h of wall clock at {a.workers} at once)")
    if not items:
        print(f"nothing to recheck: no unit of {', '.join(variants)} failed on predict_timeout (a recheck refuses)")
    print(f"stored replies missing (items to do): {missing or 'none'}")
    print(f"science hash: {'same as' if same else 'CHANGED since (a recheck refuses)'} the run's first session "
          f"{science}")
    print("writes: recheck files only (never units.jsonl, costs.csv or a ledger); no API call, no key, no paid.lock")
    lock = rraw / "recheck.lock"
    if a.dry_run:
        print(f"machine: {_check(lambda: check_machine(specs, roots.host))}")
        print("red-team gate: "
              f"{_check(lambda: runner.redteam_gate(Path(roots.redteam), host=roots.host)['redteam_run_id'])}")
        print(f"sandbox image: {_check(runner.check_image)}")
        print(f"recheck lock ({_rel(lock)}): {_lock_state(lock)}")
        print(f"source specs: {_check(lambda: _check_specs(specs, sample, None))} (the key, fit seeds and cards are "
              f"checked by a real recheck)")
        return 0
    if not items:
        raise Refused(f"no unit of {', '.join(variants)} in run {a.run_id} failed on predict_timeout: nothing to "
                      f"recheck")
    if not same:
        raise Refused(f"run {a.run_id}'s science code changed since its first session: a recheck would not evaluate "
                      f"its replies as the run did")
    if missing:
        raise Refused(f"stored replies missing for {missing}")
    check_machine(specs, roots.host)  # the source loops' limits are their machine's
    data = _check_data(specs, sample, data)
    redteam = runner.redteam_gate(Path(roots.redteam), host=roots.host)
    if evaluator_factory is None:
        runner.check_image()
    git = git_state()
    rraw.mkdir(parents=True, exist_ok=True)
    if not records.take_lock(lock, purpose="diag recheck", run_id=a.run_id):
        raise Refused(f"the {tag}x recheck of {a.run_id} is held by {records.lock_holder(lock)}")
    try:
        return _recheck(a, roots, out, rraw, path, variants, sample, specs, items, left, science, git, redteam, data,
                        evaluator_factory, fault, sleep)
    finally:
        records.close_jsonl()
        records.release_lock(lock)


def _recheck(a, roots, out, rraw, path, variants, sample, specs, items, left, science, git, redteam, data,
             evaluator_factory, fault, sleep) -> int:
    """The recheck session under its lock: its records, its meta file and the run's summary."""
    tag = recheck_tag(a.predict_factor)
    evaluator = _evaluator(roots, evaluator_factory, secrets.token_hex(4))
    for log in (rraw / "events.jsonl", path):
        records.open_jsonl(log)  # this process owns the logs: a torn tail is cut
    rc = Recheck(a, roots, sample, specs, data, evaluator, science, fault=fault, sleep=sleep)
    evaluator.on_event = rc.event
    meta_path = out / f"recheck-{tag}-meta.json"
    meta = records.read_json(meta_path) if meta_path.is_file() else {
        "experiment": EXPERIMENT, "exploratory": True, "kind": "offline predict-limit recheck", "run_id": a.run_id,
        "factor": float(a.predict_factor), "variants": [], "prereg_version": None,
        "predict_time": {lid: s["predict_time"] for lid, s in specs.items()},
        "limits": {lid: s["limits"] for lid, s in specs.items()}, "image_id": config.APPROVED_IMAGE_ID,
        "host_packages": config.host_package_versions(), "sandbox_packages": prompt.sandbox_packages(),
        "python": sys.version.split()[0], "key_fingerprint": fingerprint(data.key), "science_hash_now": science,
        "records": _rel(path), "raw_log": _rel(rraw), "created_utc": records.utc_now(), "sessions": []}
    meta["variants"] = [v for v in VARIANTS if v in set(meta["variants"]) | set(variants)]
    session = {"started_utc": records.utc_now(), "git_commit": git.get("git_commit"),
               "git_dirty_tracked": git.get("git_dirty_tracked"), "git_untracked_code": git.get("git_untracked_code"),
               "redteam_run_id": redteam.get("redteam_run_id"), "science_hash": science,
               "diag_sha256": config.files_hash(["harness/diag.py"]), "variants": variants, "workers": a.workers,
               "items": len(items), "todo": len(left), "token": rc.token}
    meta["sessions"].append(session)
    records.write_json(meta_path, runner.scrub_all(meta), rc.tmp)
    exit_reason = "error"
    try:
        exit_reason = rc.run(items, a.workers)
    finally:
        rc.release_streams()
        try:
            evaluator.close()
        except Exception as e:
            rc.event({"event": "evaluator_close_failed", "error": type(e).__name__})
        recs, mine = records.read_jsonl(path), {u["unit"] for u in items}
        session.update(ended_utc=records.utc_now(), exit_reason=exit_reason, done=sum(r["unit"] in mine for r in recs),
                       not_reached=dict(sorted(rc.not_reached.items())))
        meta.update(exit_reason=exit_reason, items_done=len(recs), last_utc=records.utc_now())
        records.write_json(meta_path, runner.scrub_all(meta), rc.tmp)
        # the sample as cmd_summary reads it (frozen_sample: the speed-line refusals worked out alike)
        text = summary_text(records.read_json(out / "meta.json"), sample, records.read_jsonl(out / "units.jsonl"),
                            specs, roots)
        (out / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    print(f"exit: {exit_reason}; {session['done']} of this session's {len(items)} items done; records "
          f"{_rel(path)}; summary {_rel(out / 'summary.md')}")
    return 0 if exit_reason in ("completed", "stopped by request") else 1


def main(argv: list[str] | None = None, *, roots: Roots = Roots(), git_state=_git_state, data=None,
         evaluator_factory=None, fault=None, sleep=time.sleep) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--run-id", required=True)
    p.add_argument("--source-run", help=f"default {SAMPLE_ARGS['source_run']} (with --sample-from: the source's)")
    p.add_argument("--source-root", help=f"default {_rel(roots.source)}")
    p.add_argument("--per-loop", type=int, help=f"default {SAMPLE_ARGS['per_loop']} (with --sample-from: the source's)")
    p.add_argument("--variants", help=f"comma-separated, among {list(VARIANTS)}; default: an existing run's first "
                                      f"session's, else {','.join(DEFAULT_VARIANTS)} (a --sample-from run needs it)")
    p.add_argument("--frontier-prompts", type=int,
                   help=f"default {SAMPLE_ARGS['frontier_prompts']} (with --sample-from: the source's)")
    p.add_argument("--sample-from", help="a new run on this diagnostic run's frozen sample (its prompts byte-identical, "
                                         "checked); the summary pairs it cross-run against that run's units")
    p.add_argument("--prompts", type=int, help="with --sample-from: only the first N prompts in sample order (a probe)")
    p.add_argument("--calls-in-flight", type=int, default=4)
    p.add_argument("--setup", choices=sorted(SETUPS), help="a named set of run arguments and settings (SETUPS: the "
                                                            "second-proposer diagnostic of 2026-10-20)")
    p.add_argument("--milestone", choices=sorted(budget.MILESTONE_CAPS),
                   help=f"the run's milestone (ledger header, costs.csv rows, meta.json); default {DEFAULT_MILESTONE}")
    p.add_argument("--max-usd", type=float, help="a hard per-run cap: this run's recorded spend plus the remaining "
                                                 "units' worst case (default: none)")
    p.add_argument("--operational-only", action="store_const", const=True,
                   help="commit operational fields only; scores and outcomes stay in raw files")
    p.add_argument("--probe", action="store_true", help="with --setup second-proposer: this session runs only the "
                                                        "effort probe (v7, v10, v11, v11l on the probe prompts)")
    p.add_argument("--dry-run", action="store_true", help="print the sample, the worst case and the checks; no calls")
    sub.add_parser("summary").add_argument("--run-id", required=True)
    rec = sub.add_parser("reconcile").add_mutually_exclusive_group(required=True)
    rec.add_argument("--run-id")
    rec.add_argument("--all", action="store_true")
    q = sub.add_parser("recheck", help="evaluate the stored replies that timed out again at a scaled predict limit")
    q.add_argument("--run-id", required=True)
    q.add_argument("--variants", help=f"comma-separated, among {list(VARIANTS)}; default {','.join(RECHECK_VARIANTS)}")
    q.add_argument("--predict-factor", type=float, default=2.0)
    q.add_argument("--workers", type=int, default=N_SLOTS, help="evaluations at once (each takes a CPU slot)")
    q.add_argument("--dry-run", action="store_true", help="list the items and the checks; no container runs")
    a = ap.parse_args(argv)
    if a.cmd == "summary":
        return cmd_summary(a, roots)
    if a.cmd == "reconcile":
        return cmd_reconcile(a, roots)
    if a.cmd == "recheck":
        return cmd_recheck(a, roots, git_state, data, evaluator_factory, fault, sleep)
    return cmd_run(a, roots, git_state, data, evaluator_factory, fault, sleep)


if __name__ == "__main__":
    sys.exit(main())
