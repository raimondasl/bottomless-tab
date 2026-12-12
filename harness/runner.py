"""The loop runner (design §8): ``prepare | run | status | stop | budget | reconcile``.

    uv run python -m harness.runner prepare --config harness/configs/<file>.json [--fake-sandbox]
    uv run python -m harness.runner run --config <file> --run-id <id> [--only a,b] [--only-file f]
        [--loops-in-flight N] [--max-minutes M] [--keep-streams] [--fake-sandbox] [--prereg-version <sha256>]
    uv run python -m harness.runner status --run-id <id>
    uv run python -m harness.runner stop --run-id <id>
    uv run python -m harness.runner budget --config <file> [--only a,b] [--only-file f] [--run-id <id>]
    uv run python -m harness.runner reconcile --run-id <id> | --all

One runner process per run (``run.lock``), with ``loops_in_flight`` loop threads, the machine-wide CPU slot pool
(``slots``), and a heartbeat thread rewriting ``status.json`` (and re-checking free disk) every 15 s for the whole
session, draw preparation included. A session: checks ``partition.json`` (a restart under another config is
refused), pins every loop's spec, makes every start-up check that can refuse it, and only then removes ``STOP`` (and
records it) and writes partition.json and the meta start block (once, at the first session that runs; it records
every loop of the config, not only the first session's selection), prepares each draw (stream
lease and starter cache, inside CPU slots), runs the loops, and at exit closes the evaluators, releases the stream
leases (deleting a stream only once every loop of the run is done and no live lease remains, unless
``--keep-streams``; a paused, stopped or staged session keeps it for the next one), rewrites the meta ``final``
block and appends the session's exit to ``sessions.jsonl``. The runner owns its logs: after a failed append it
repairs the log (``records.open_jsonl``) and tries once more; an event that still cannot be written is reported on
stderr and never raises into a loop thread.

The paid path (§7.2, §7.3, §8.7, §9.1 item 8): a session with llm loops first requires a clean tree (the git-state
rule) and a red-team run that passes the paid-run gate (``redteam_gate``: ``results/redteam/<id>/meta.json`` with
``passed``, a clean tree by the same rule, the approved image, the current ``redteam_hash``, the expected attack
names in every mode and this host's machine; the newest such run is recorded), checks every llm proposer's registry
entry (priced, returned model and token convention pinned), takes the machine's one ``paid.lock``, reads the
providers' keys (``llm.api_key``; never written anywhere; scrubbed from every log), refuses if costs.csv lacks rows of
a committed batch, runs start-up reconciliation (``budget.Budget.reconcile``) and refuses unless the planning guard
fits. Every refusal (these, a restart under another config, no eligible slot in the foreground, too little disk)
comes before partition.json and the meta start block are written, so a refused session never fixes a run's
provenance. ``pin_specs`` fills an llm proposer's ``expected_returned_model`` from the registry when the config
leaves it unset, so spec.json, the resume check and the experiment key carry the set the loop accepts. The hard
per-call guard and the ledger run inside every call. Each loop's calls are batched to costs.csv when the loop ends,
and every unbatched call at session exit. API conditions soft-stop the session through the gate (``"api config"``,
``"api errors"``, ``"model mismatch"``; a response served at another tier is counted, never a stop: status.json and
the meta ``final`` block carry ``tier_mismatches``, B1); pre-send network errors make the gate probe the providers' hosts every 60 s
for up to 60 minutes per outage (one session-wide deadline, whichever loop thread probes; the session's time limit
ends the wait early), then end the session (``"network unavailable"``). ``budget`` prints recorded spend, unbatched
ledger spend and the selection's reservation against the piece and the milestone cap (exit 1 if it does not fit);
``reconcile`` runs start-up reconciliation for a run that will not be restarted (``--all``: every run under
results/raw/loops/).

The sandbox (§8.5, §9.1 item 7): a session without ``--fake-sandbox`` evaluates in ``evaluator.SandboxEvaluator``
(the starter caches too). Before anything is written it resolves the image tag and refuses unless it is
``config.APPROVED_IMAGE_ID`` (``check_image``); once every start-up check has passed it removes dead runners'
``bll-`` containers and work folders (``evaluator.remove_orphans``). While the evaluator's circuit breaker holds
``docker_down`` the session's gate starts no new attempt and probes the engine every 30 s for up to 30 minutes per
outage (one session-wide deadline; a re-trip within 30 minutes of clearing continues the outage), then ends the
session (``"docker unavailable"``); loops that met the condition mid-attempt wait at the same gate and run the
attempt again. ``disk_low`` uses the sandbox evaluator's own before-container check (``disk_short``) besides the
floor on the raw records' volume, and a container refused for disk sets it at once, so the gate holds exactly while
containers would be refused. A starter build that infrastructure stops (``starter.StarterPaused``) ends the session
with its exit reason.

The machine (``harness/machines.py``, docs/h285-support-design.md): a config names the machine profile it is for
(``machine``; absent: the N100). A real-sandbox session or ``prepare`` refuses to start unless this host declares that
profile (``private/machine_id`` or ``BLL_MACHINE``) and its processor is the profile's (``check_machine``): in a
session, before the paid start-up (paid.lock, the key), the image check, and partition.json and the meta start block;
like every other refusal, after the session has made its run folders, taken run.lock and opened its logs, and a
resumed run's meta.json then gets a "refused" session in its final block. ``prepare`` checks before it builds
anything. The record goes to sessions.jsonl and the meta start block. A paid run on a provisional profile is refused
(``refuse_unsupported``). Fake-sandbox sessions are not checked (their record says so).

``--fake-sandbox`` (``evaluator.FakeSandboxEvaluator``) is for tests and dry runs only, never a reported run, and is
recorded as such in partition.json and meta.json; it is allowed for scripted and control kinds and refused
permanently for LLM proposers (reply text never drives the fake's host models).

Controls (C2, C3, C5; design §6, step 5) run on the host evaluator with the draw's shared stream and starter cache;
their proposers get the loop spec and the master key (their named streams). When a control loop is done, the
session runs its end-of-loop sandbox check (``controls.sandbox_check``: the incumbents at the nested K reads refitted
once in the sandbox and once on the host, and their predictions compared), and a later session runs any check left
pending (an infrastructure condition, or an error) for loops already done; on the fake sandbox the check is recorded
as skipped. A session whose loops are all done but whose checks are not ends ``"checks pending"`` (exit code 1), and
the run is not complete (its streams are kept) until every control loop's check is.

Paths: raw records ``results/raw/loops/<run_id>/`` (gitignored), committed ``results/loops/<run_id>/`` (meta.json,
sessions.jsonl, partition.json), slots under LOCAL; streams (``s/``), attempt work folders (``w/``) and artifacts
(``a/``) under MOUNT with opaque names (``mounts``, B2). ``Roots`` overrides them for tests. An experiment of
``SEPARATE_ROOTS`` (C5's retune, ``m1-c5-calibration``) runs only under its own roots, which its tool passes: a ``run``
of its config under any others is refused before the master key is read or any folder is made
(``refuse_shared_roots``), so its records never sit where the loop analyses and the gate runners find runs by id.

Bottomless-real (PREREG §5.11; ``harness/realdata.py``): a config whose loops name the real namespace (``real``;
never mixed with SCM ones) runs on ``realdata.RealCardData`` (``default_data``) in place of the SCM
cards: each dataset's table is loaded from the local cache, its card hash is its ``data_hash`` and its δ term the
frozen headroom term (``real.delta``); ``pin_specs`` refuses a real loop the harness cannot score as configured
(``realdata.check_specs``) and pins its science hash with the real-data files; each draw is prepared on its own layout
(V, V', train, test pool; no shadow labels), its starter cache under a folder named by the real-data code's hash.

The PREREG version (PREREG section 12, freeze list row 59, design §8.2): ``run --prereg-version`` takes the sha256 of
the frozen PREREG.md, or a prefix of at least 12 hex digits, and checks it as the gate commands do
(``gates.prereg.require_frozen_prereg``: a committed, unchanged file that is not a draft); a session refuses any other
before it makes a folder (``check_prereg``). Every loop's spec pins the full sha256 as ``prereg_version``, and the meta
start block records it. Without the flag the field is null ("pre-PREREG"), as in every run before the freeze. A loop
keeps the version it started under: resuming it under another (or under none) is a ``SpecMismatch``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import sys
import threading
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from bottomless.detach import RUNS
from bottomless.seeds import REPO_ROOT, fingerprint
from gates.prereg import PREREG_PATH, PreregRefused, require_frozen_prereg

from . import budget, config, llm, machines, mounts, prompt, providers, records, rules, sandbox, streams
from .config import ConfigError, LoopSpec, RunConfig
from .evaluator import FakeSandboxEvaluator, HostEvaluator, SandboxEvaluator, remove_fake_container, remove_orphans
from .loop import Loop, LoopEnv, stores_predictions
from .proposer import make_proposer
from .slots import SlotPool, docker_rm, slots_root
from .starter import SCMDataSource, StarterPaused, draw_data, starter_cache

RAW_ROOT = budget.RAW_ROOT
COMMITTED_ROOT = REPO_ROOT / "results" / "loops"
REDTEAM_ROOT = REPO_ROOT / "results" / "redteam"
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
HEARTBEAT_S = 15.0
DISK_FLOOR_GB = 30.0
CONTROL_KINDS = config.CONTROL_KINDS
NETWORK_PROBE_S, NETWORK_MAX_S = 60.0, 3600.0  # §7.2: probe every 60 s for up to 60 minutes
DOCKER_PROBE_S, DOCKER_MAX_S = 30.0, 1800.0  # §8.5: poll every 30 s for up to 30 minutes
# a session's exit reasons in the order they are reported when loops ended differently
EXIT_PRIORITY = ("stopped by request", "time limit", "api config", "api errors", "model mismatch",
                 "network unavailable", "docker unavailable", "budget")
# experiments whose records stay apart from RAW_ROOT and COMMITTED_ROOT (``refuse_shared_roots``): C5's retune
# (controls/c5_calibrate.py; decisions.md 2026-10-15 (later), item 7), whose candidates' A_K and E1 are never computed
SEPARATE_ROOTS = {"m1-c5-calibration": (REPO_ROOT / "results" / "raw" / "c5-calibration",
                                         REPO_ROOT / "results" / "c5-calibration" / "loops")}


class RunRefused(SystemExit):
    """The runner refuses to start (a clear message, no traceback)."""


@dataclass(frozen=True)
class Roots:
    raw: Path = RAW_ROOT
    committed: Path = COMMITTED_ROOT
    local: Path | None = None  # LOCAL (default %LOCALAPPDATA%\bottomless)
    mount: Path | None = None  # MOUNT, every mounted folder (default %ProgramData%\bll; with a LOCAL override <LOCAL>/mnt)
    runs_dirs: tuple = (RUNS,)  # detach launch records (the slot rule counts live ref-hpo workers)
    disk_floor_gb: float = DISK_FLOOR_GB
    costs_csv: Path = llm.COSTS_CSV
    env_file: Path = REPO_ROOT / ".env"  # where llm.api_key looks when the key variable is not set
    redteam: Path = REDTEAM_ROOT  # results/redteam/<id>/meta.json (the paid-run gate)
    # the host the machine check sees ({"declared", "declared_from", "hardware"}); None: this machine
    # (machines.this_host). Tests pass a stand-in, as they do for every other root.
    host: dict | None = None
    prereg: Path = PREREG_PATH  # the PREREG.md that ``--prereg-version`` names (``check_prereg``)


@dataclass
class Options:
    only: list[str] | None = None
    loops_in_flight: int | None = None
    max_minutes: float | None = None
    keep_streams: bool = False
    fake_sandbox: bool = False
    foreground: bool = False  # refuse to start without an eligible slot (a detached runner waits)
    prereg_version: str | None = None  # --prereg-version as given (``check_prereg``); None: pre-PREREG


class CardData:
    """The real data: the master key, the committed cards (card hash checked against the admission record), the
    sealed P cache and the frozen δ floor."""

    def __init__(self, key: bytes | None = None, layout: streams.StreamLayout = streams.FULL_LAYOUT):
        from bottomless.seeds import load_master_key

        self.key = key if key is not None else load_master_key()
        self.layout = layout

    def instance(self, instance_id: str):
        from bottomless.scm import Instance

        card = json.loads((REPO_ROOT / "instances" / f"{instance_id}.json").read_text(encoding="utf-8"))
        inst = Instance.from_card(card)
        if inst.card_hash() != card["meta"]["admission"]["card_hash"]:
            raise RunRefused(f"{instance_id}: card hash does not match its admission record")
        return inst

    def private(self, inst):
        from bottomless import pcache

        return pcache.load(inst, self.key, "private")

    def delta_headroom(self, instance_id: str, card_hash: str) -> float:
        from .rules import load_delta_headroom

        return load_delta_headroom(instance_id, card_hash)


def is_real_data(data) -> bool:
    """Bottomless-real's data (``realdata.RealCardData``, ``kind`` "real") rather than the SCM cards; a config's loops
    are all of one kind (``config.parse_config``), and ``main`` picks the data to match."""
    return getattr(data, "kind", None) == "real"


def default_data(cfg: RunConfig):
    """The data a run reads when none is given: the SCM cards, or for a Bottomless-real config the real data."""
    if cfg.has_real_data():
        from .realdata import RealCardData

        return RealCardData()
    return CardData()


_SECRETS: set[str] = set()  # key values read this process (from .env too), scrubbed like the environment's


def register_secret(value: str) -> None:
    if value:
        _SECRETS.add(value)


def key_names() -> tuple[str, ...]:
    """The environment variables whose values are scrubbed: the fixed list, then every registered provider's key
    (ANTHROPIC_API_KEY among them), so a provider added later is covered without an edit here."""
    fixed = ("DEEPINFRA_API_KEY", "OPENROUTER_API_KEY", "TOGETHER_API_KEY", "OPENAI_API_KEY", "HF_TOKEN")
    return tuple(dict.fromkeys(fixed + tuple(p.key_env for p in providers.REGISTRY.values())))


def scrub_keys(text: str) -> str:
    """API key values (the environment's and those read this process) replaced by a placeholder: every log."""
    for name in key_names():
        v = os.environ.get(name)
        if v:
            text = text.replace(v, "[REDACTED]")
    for v in list(_SECRETS):
        text = text.replace(v, "[REDACTED]")
    return text


def scrub(text: str) -> str:
    """A committed message: API key values and the home path replaced by placeholders."""
    home = str(Path.home())
    return scrub_keys(text).replace(home, "~").replace(home.replace("\\", "/"), "~")


def scrub_all(obj):
    """``scrub`` applied to every string in a JSON-like object (what goes into a committed file)."""
    if isinstance(obj, str):
        return scrub(obj)
    if isinstance(obj, dict):
        return {k: scrub_all(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub_all(v) for v in obj]
    return obj


def refuse_unsupported(loops: list[LoopSpec], fake_sandbox: bool) -> None:
    """What this harness version cannot run yet; and, permanently, the fake sandbox for LLM proposers (reply text
    never drives host models, §9.1 item 10)."""
    for s in loops:
        if s.proposer.kind == "llm" and fake_sandbox:
            raise RunRefused(f"{s.loop_id}: --fake-sandbox is for scripted replies only; an llm proposer's replies "
                             f"run only in the real sandbox")
        prof = machines.profile(s.machine)
        if s.proposer.kind == "llm" and prof.provisional:
            raise RunRefused(f"{s.loop_id}: the machine profile {prof.name!r} is provisional (its time factor "
                             f"{prof.time_factor} and its {prof.slots} slots are the researcher's decisions at G1; "
                             f"docs/h285-support-design.md): no paid run uses it until they are decided")
        bad = s.not_implemented()
        if bad:
            raise RunRefused(f"{s.loop_id}: not implemented in this harness version: {', '.join(bad)}")


def refuse_shared_roots(loops: list[LoopSpec], roots: Roots) -> None:
    """An experiment of ``SEPARATE_ROOTS`` runs only under its own roots (raw, committed), which its tool passes: never
    under results/raw/loops or results/loops, where the loop analyses and the gate runners find runs by id. Checked
    before a session makes any folder."""
    got = (Path(roots.raw).resolve(), Path(roots.committed).resolve())
    for s in loops:
        want = SEPARATE_ROOTS.get(s.experiment)
        if want is not None and got != tuple(Path(p).resolve() for p in want):
            raise RunRefused(f"{s.loop_id}: experiment {s.experiment!r} runs only under its own roots "
                             f"({', '.join(Path(p).relative_to(REPO_ROOT).as_posix() for p in want)}), through its "
                             f"tool (controls/c5_calibrate.py), never as a plain runner run")


def check_prereg(version: str | None, path: Path = PREREG_PATH) -> str | None:
    """What a session's loops record as ``prereg_version`` (PREREG section 12): None without ``--prereg-version``
    (null, "pre-PREREG"); else the full sha256 of the frozen PREREG.md that ``version`` names, checked as the gate
    commands check it (``gates.prereg.require_frozen_prereg``: the sha256 or a 12+ digit prefix of a committed,
    unchanged file that is not a draft). Refuses any other version, an empty one included."""
    if version is None:
        return None
    try:
        return require_frozen_prereg(version, path)["prereg_sha256"]
    except PreregRefused as e:
        raise RunRefused(f"prereg: {e}") from None


def check_machine(cfg: RunConfig, roots: Roots, fake_sandbox: bool = False) -> dict:
    """The host is the machine the config is for (``machines.check_host``: it declares the config's profile, in
    ``private/machine_id`` or ``BLL_MACHINE``, and its processor and logical processor count are the profile's);
    refuses otherwise. A fake-sandbox session (tests and dry runs, never a reported run: its evaluator holds no
    proposal to a machine's time) is not checked, and its record says so. Returns the record the session logs."""
    p = machines.profile(cfg.machine)
    if fake_sandbox:
        return {"profile": p.name, "time_factor": p.time_factor, "slots": p.slots, "provisional": p.provisional,
                "check": "skipped (fake sandbox)"}
    try:
        return {**machines.check_host(cfg.machine, roots.host), "check": "passed"}
    except machines.MachineMismatch as e:
        raise RunRefused(f"machine: {e}") from None


def check_image() -> str:
    """§9.1 item 7: the sandbox image tag resolves to ``config.APPROVED_IMAGE_ID`` (the ID is what every container
    runs); refuses otherwise. No container is started."""
    p = sandbox._docker_quiet("image", "inspect", "--format", "{{.Id}}", sandbox.IMAGE)
    got = p.stdout.decode(errors="replace").strip() if p is not None and p.returncode == 0 else None
    if got != config.APPROVED_IMAGE_ID:
        raise RunRefused(f"the sandbox image {sandbox.IMAGE} resolves to {got or 'nothing (missing, or Docker is not '
                                                                              'running)'}, not the approved "
                         f"{config.APPROVED_IMAGE_ID}")
    return got


def redteam_gate(root: Path = REDTEAM_ROOT, repo: Path = REPO_ROOT, host: dict | None = None) -> dict:
    """§9.1 item 8, the paid-run gate: the newest red-team run under ``root`` of this host's machine whose meta.json
    says ``passed``, a clean tree (``git_dirty_tracked`` and ``git_untracked_code`` false, by ``harness.gitstate``),
    the approved image, the current ``config.redteam_hash()`` and exactly the expected attack names in every mode
    (``harness.redteam.attacks.EXPECTED``). Refuses, naming the machine and why each of its candidates fails, if there
    is none, and refuses outright while the red-team does not declare its expected attack set per mode (fail closed).

    The machine (docs/h285-support-design.md option 9): a record's ``machine`` must be this host's
    (``machines.host_machine``: the declared profile, or the N100 when nothing is declared, its hardware checked); a
    record written before the red-team recorded its machine counts as the N100's. A host whose machine cannot be told
    is refused. ``host`` is what the machine check sees (``Roots.host``; None: this machine)."""
    from .redteam import attacks

    EXPECTED = getattr(attacks, "EXPECTED", None)
    if not isinstance(EXPECTED, dict) or not EXPECTED:
        raise RunRefused("the red-team declares no expected attack set per mode (harness.redteam.attacks.EXPECTED); "
                         "the §9.2 modes are not in place, so no paid run can pass the paid-run gate (§9.1 item 8)")
    try:
        machine = machines.host_machine(host)["profile"]
    except machines.MachineMismatch as e:
        raise RunRefused(f"the paid-run gate needs this host's machine, since a red-team record gates only its own "
                         f"machine (§9.1 item 8): {e}") from None
    want_hash = config.redteam_hash(repo)
    want_names = {m: sorted(v) for m, v in EXPECTED.items()}
    metas = sorted(Path(root).glob("*/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True) \
        if Path(root).is_dir() else []
    why_not, others = [], {}
    for path in metas:
        try:
            meta = records.read_json(path)
        except (OSError, ValueError) as e:
            why_not.append(f"{path.parent.name}: unreadable ({type(e).__name__})")
            continue
        if not isinstance(meta, dict):
            why_not.append(f"{path.parent.name}: not a JSON object")
            continue
        got = meta["machine"] if "machine" in meta else machines.REFERENCE  # older records: the N100's
        if got != machine:
            others[str(got)] = others.get(str(got), 0) + 1
            continue
        bad = [k for k, ok in (
            ("not passed", meta.get("passed") is True),
            ("a fake docker engine", meta.get("real_engine") is True),
            ("tracked changes", meta.get("git_dirty_tracked") is False),
            ("untracked code", meta.get("git_untracked_code") is False),
            ("another image", meta.get("image_id") == config.APPROVED_IMAGE_ID),
            ("an older red-team scope (redteam_hash)", meta.get("redteam_hash") == want_hash),
            ("another attack set", {m: sorted(v) for m, v in (meta.get("attacks_by_mode") or {}).items()} == want_names),
        ) if not ok]
        if not bad:
            return {"redteam_run_id": meta.get("run_id", path.parent.name), "redteam_hash": want_hash,
                    "redteam_git_commit": meta.get("git_commit"), "redteam_machine": machine}
        why_not.append(f"{path.parent.name}: {', '.join(bad)}")
    elsewhere = (" (not considered, of another machine: "
                 + ", ".join(f"{m} {n}" for m, n in sorted(others.items())) + ")") if others else ""
    raise RunRefused(f"no red-team run of this machine ({machine}) passes the paid-run gate (§9.1 item 8; run "
                     f"`uv run python -m harness.redteam.run --run-id redteam-YYYYMMDD-loops` on the {machine}, on a "
                     f"clean tree): " + ("; ".join(why_not[:5]) if why_not else f"no record of the {machine} under {root}")
                     + elsewhere)


def with_expected_models(p: config.ProposerSpec) -> config.ProposerSpec:
    """An llm proposer whose ``expected_returned_model`` the config leaves unset gets the registry's pinned set
    (§7.1, §8.2), so its spec, the resume check and the experiment key carry the set the loop accepts: a registry
    edit between sessions is then a SpecMismatch, not a silent change. An unknown or unpinned entry is left unset (a
    paid loop refuses it)."""
    if p.kind != "llm" or p.expected_returned_model is not None:
        return p
    try:
        pinned = providers.get(p.provider).expected_returned_model.get(p.model)
    except providers.ProviderError:
        return p
    return replace(p, expected_returned_model=tuple(sorted(pinned))) if pinned else p


def pin_specs(loops: list[LoopSpec], data, prereg_version: str | None = None) -> tuple[list[LoopSpec], dict]:
    """Every loop's spec with the prepare-time fields filled in (and ``with_expected_models``); also the card hashes
    by instance. On a machine other than the N100 the pinned limits' seconds are the N100's times the spec's factor
    (``machines.scale_limits``) and the template versions are the scaled ones; on the N100 both are as before.
    ``prereg_version`` is the session's checked version (``check_prereg``; None: pre-PREREG)."""
    from .sandbox import Limits

    real = is_real_data(data)
    if real != any(config.is_real_namespace(s.namespace) for s in loops):
        raise RunRefused("the run's data and its loops' namespaces differ: Bottomless-real loops (namespaces "
                         f"{config.REAL_NAMESPACES}) run on real data, SCM loops on card data")
    cards, deltas, insts = {}, {}, {}
    try:
        for s in loops:
            if s.instance_id not in cards:
                inst = data.instance(s.instance_id)
                insts[s.instance_id] = inst
                cards[s.instance_id] = inst.card_hash()
                deltas[s.instance_id] = data.delta_headroom(s.instance_id, cards[s.instance_id])
        if real:
            from .realdata import check_specs

            check_specs(loops, insts, data.key)
    except ValueError as e:
        if real:
            from .realdata import RealDataRefused

            if isinstance(e, RealDataRefused):
                raise RunRefused(f"real data: {e}") from None
        raise
    host, limits, key_fp = config.host_package_versions(), asdict(Limits()), fingerprint(data.key)
    pinned = [config.pin(replace(s, proposer=with_expected_models(s.proposer)), card_hash=cards[s.instance_id],
                         delta_headroom=deltas[s.instance_id], key_fingerprint=key_fp,
                         limits=machines.scale_limits(limits, s.machine_time_factor),
                         template_version=prompt.spec_template_version(s.accept_predict_headroom,
                                                                       s.machine_time_factor),
                         base_template_version=config.base_template_version(s.accept_predict_headroom,
                                                                            s.machine_time_factor),
                         science_hash=config.science_hash(s.proposer.kind),
                         host_packages=host, prereg_version=prereg_version) for s in loops]
    if real:  # a real loop's science hash also holds the real-data code (config.REAL_SCIENCE_FILES)
        pinned = [config.pin(s, science_hash=config.science_hash(s.proposer.kind, namespace=s.namespace))
                  for s in pinned]
    # a gated arm's science hash also holds the gate code (config.GATED_SCIENCE_FILES; PREREG §7.5)
    pinned = [config.pin(s, science_hash=config.science_hash(s.proposer.kind, namespace=s.namespace, gated=True))
              if rules.is_gated(s.arm) else s for s in pinned]
    return pinned, {"cards": cards, "instances": insts}


def projected_bytes(spec: LoopSpec, attempts_left: int, valid_left: int, layout: streams.StreamLayout,
                    n_classes: int) -> int:
    """Rough disk need of a loop's remaining attempts (§5.8): arrays and shadow rows for every attempt left (a
    failed attempt can keep scores), and pred.npy only for the valid proposals left (at most K − t) of a loop that
    stores predictions (``loop.stores_predictions``: under "llm", not the controls)."""
    n, R = spec.n_val, spec.shadow_R
    t_rows = layout.priv if spec.full_scoring == "all" else layout.m_n(spec.prefix_rows, R, n)
    per = 8 * (4 * n + 2 * layout.train) + 4 * t_rows + 5 * R * n + 40_000
    pred = 8 * layout.n_rows * n_classes if stores_predictions(spec) else 0
    return int(attempts_left * per + min(valid_left, attempts_left) * pred)


def free_disk_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


@dataclass
class DrawContext:
    dd: object
    stream: streams.Stream
    starter: object = None


class Session:
    def __init__(self, cfg: RunConfig, run_id: str, opts: Options, roots: Roots = Roots(), data=None,
                 fault: Callable[[str, int], None] | None = None,
                 proposer_factory: Callable[[LoopSpec], object] | None = None,
                 network_probe: Callable[[], bool] | None = None):
        if not RUN_ID_RE.match(run_id):
            raise RunRefused(f"bad run id {run_id!r}")
        self.cfg, self.run_id, self.opts, self.roots = cfg, run_id, opts, roots
        self.data, self.fault = data, fault
        self.proposer_factory = proposer_factory or self._make_proposer
        self.budget: budget.Budget | None = None  # the paid path (llm loops only)
        self.keys: dict[str, str] = {}
        self.paid_lock: Path | None = None
        self.network_probe = network_probe or self._probe_hosts
        self.network_probe_s, self.network_max_s = NETWORK_PROBE_S, NETWORK_MAX_S
        self._net_lock = threading.Lock()
        self._net_deadline: float | None = None  # the current outage's end of probing (session-wide)
        self.network_failed = False
        self.docker_probe_s, self.docker_max_s = DOCKER_PROBE_S, DOCKER_MAX_S
        self._docker_lock = threading.Lock()
        self._docker_deadline: float | None = None
        self._docker_cleared: float | None = None  # when the last outage cleared (a quick re-trip continues it)
        self.docker_failed = False
        self.redteam: dict = {}  # the red-team run behind the paid-run gate
        self.machine: dict = {}  # check_machine's record: the run's machine profile and this host's check
        self.prereg_version: str | None = None  # check_prereg's full sha256 (None: pre-PREREG)
        self.raw, self.committed = Path(roots.raw) / run_id, Path(roots.committed) / run_id
        self.local = config.local_root(roots.local)
        self.mount = mounts.mount_root(roots.mount, roots.local)  # B2: streams, work folders, artifacts
        self.work_root = mounts.work_root(self.mount)
        self.token = secrets.token_hex(4)
        self.states: dict[str, dict] = {}
        self._lock = threading.Lock()
        self._ev_lock = threading.Lock()  # the loop threads create the shared evaluators on first use
        self.deadline = time.monotonic() + 60 * opts.max_minutes if opts.max_minutes is not None else None
        self.disk_low = False
        self.disk_poll_s = min(HEARTBEAT_S, 5.0)
        self.contexts: dict[tuple, DrawContext] = {}
        self.evaluators: dict[str, object] = {}
        self.results: dict[str, dict] = {}
        self.n_classes: dict[str, int] = {}
        self.git: dict = {}
        self._before: dict = {}  # run totals at session start (CPU, spend)
        self.started_utc = records.utc_now()
        self._status_lock = threading.Lock()

    # logs (this runner owns them) ---------------------------------------------------------------------------
    @staticmethod
    def _append(path: Path, rec: dict) -> None:
        """Append; after a failed append the owner repairs the log (a torn tail) and tries once more."""
        try:
            records.append_jsonl(path, rec)
        except Exception:
            records.open_jsonl(path)
            records.append_jsonl(path, rec)

    def event(self, rec: dict) -> None:
        """Every loop's ``on_event``: best effort, never raises into a loop thread or a ``finally``."""
        try:
            self._append(self.raw / "events.jsonl", {"utc": records.utc_now(), **rec})
        except Exception as e:
            print(f"warning: event not logged ({type(e).__name__}): {scrub(records.dumps(rec))[:300]}",
                  file=sys.stderr)

    def session_log(self, rec: dict) -> None:
        self._append(self.committed / "sessions.jsonl", {"utc": records.utc_now(), "run_id": self.run_id, **rec})

    def error(self, where: str, exc: BaseException) -> None:
        """Full traceback to raw errors.jsonl, a scrubbed one-liner to sessions.jsonl; never raises (it runs in
        exception handlers)."""
        try:
            self._append(self.raw / "errors.jsonl", {"utc": records.utc_now(), "where": where, "traceback":
                                                     scrub_keys("".join(traceback.format_exception(exc)))})
            self.session_log({"type": "error", "where": where, "error": type(exc).__name__,
                              "message": scrub(str(exc))[:500]})
        except Exception as e:
            print(f"warning: error not logged ({type(e).__name__}); {where}: {type(exc).__name__}", file=sys.stderr)

    def on_state(self, loop_id: str, state: dict) -> None:
        with self._lock:
            self.states[loop_id] = state

    def gate(self) -> str | None:
        """An exit reason before a loop's next attempt, or None; waits while free disk is below the floor, while the
        network is down (probing it) and while Docker is down (probing it)."""
        while True:
            if (self.raw / "STOP").exists():
                return "stopped by request"
            if self.deadline is not None and time.monotonic() > self.deadline:
                return "time limit"
            if self.budget is not None:
                reason = self.budget.api.stop_reason() or self._network_wait()
                if reason:
                    return reason
            reason = self._docker_wait()
            if reason:
                return reason
            if not self.disk_low:
                return None
            time.sleep(self.disk_poll_s)
            self._disk_low_now()

    def _docker_wait(self) -> str | None:
        """§8.5 docker_down: no new containers; wait ``docker_probe_s``, then probe the engine, for up to
        ``docker_max_s`` per outage (one session-wide deadline, as for the network); the breaker is cleared when the
        engine answers. A breaker that trips again within ``docker_max_s`` of clearing continues the same outage and
        its deadline (``docker info`` stays healthy through persistent launch failures, so a probe alone would clear
        it every time and the session would never end). The session's STOP file and time limit end the wait early."""
        ev = self.evaluators.get("sandbox")
        if self.docker_failed:
            return "docker unavailable"
        if ev is None or not getattr(ev, "docker_down", False):
            return None
        with self._docker_lock:
            if self.docker_failed:
                return "docker unavailable"
            now = time.monotonic()
            if self._docker_deadline is None or (self._docker_cleared is not None
                                                 and now - self._docker_cleared > self.docker_max_s):
                self._docker_deadline = now + self.docker_max_s  # a new outage
            while ev.docker_down:
                if (self.raw / "STOP").exists():
                    return "stopped by request"
                if self.deadline is not None and time.monotonic() > self.deadline:
                    return "time limit"
                now = time.monotonic()
                if now >= self._docker_deadline:
                    self.docker_failed = True
                    return "docker unavailable"
                until = min([self._docker_deadline] + ([self.deadline] if self.deadline is not None else []))
                time.sleep(max(0.0, min(self.docker_probe_s, until - now)))
                if ev.probe():
                    ev.recover()
                    break
            self._docker_cleared = time.monotonic()  # the deadline stays for a re-trip within docker_max_s
            return None

    def _probe_hosts(self) -> bool:
        """A TCP connection to every paid provider's host (no request is sent, nothing is billed)."""
        import socket

        hosts = {providers.get(s.proposer.provider).host for s in self.cfg.loops if s.proposer.kind == "llm"}
        try:
            for h in hosts:
                socket.create_connection((h, 443), timeout=10).close()
            return True
        except OSError:
            return False

    def _network_wait(self) -> str | None:
        """§7.2 network_down: no new calls; probe every ``network_probe_s`` for up to ``network_max_s`` per outage.
        The deadline is the session's, not a thread's: loop threads queued on the lock re-check the outcome and share
        one deadline. The session's STOP file and time limit end the wait early."""
        if self.network_failed:
            return "network unavailable"
        if not self.budget.api.network_down:
            return None
        with self._net_lock:
            if self.network_failed:  # another thread's wait ran out while this one queued for the lock
                return "network unavailable"
            if self._net_deadline is None:
                self._net_deadline = time.monotonic() + self.network_max_s
            while self.budget.api.network_down:
                if (self.raw / "STOP").exists():
                    return "stopped by request"
                if self.deadline is not None and time.monotonic() > self.deadline:
                    return "time limit"
                if self.network_probe():
                    self.budget.api.set_network(False)
                    self.event({"event": "network_up"})
                    break
                now = time.monotonic()
                if now >= self._net_deadline:
                    self.network_failed = True
                    return "network unavailable"
                until = min([self._net_deadline] + ([self.deadline] if self.deadline is not None else []))
                time.sleep(max(0.0, min(self.network_probe_s, until - now)))
            self._net_deadline = None
            return None

    # start-up ---------------------------------------------------------------------------------------------
    def _partition(self, git: dict, write: bool = True) -> None:
        """Refuse a restart under another config; write partition.json at the first session (``write``)."""
        path = self.committed / "partition.json"
        want = {"config_sha256": self.cfg.sha256, "loops": self.cfg.loop_ids(),
                "evaluator": "fake-sandbox" if self.opts.fake_sandbox else "sandbox"}
        if path.exists():
            have = records.read_json(path)
            diff = [k for k in want if have.get(k) != want[k]]
            if diff:
                raise RunRefused(f"run {self.run_id} was started with another config ({', '.join(diff)} differ); "
                                 f"use a new run id")
        elif write:
            records.write_json(path, {**want, "created_utc": records.utc_now(), "git_commit": git.get("git_commit")},
                               self.raw / "tmp")

    def _git(self) -> dict:
        from .gitstate import GitStateError, git_state

        try:
            return git_state(REPO_ROOT, self.cfg.run_inputs)
        except GitStateError as e:
            return {"git_commit": None, "error": str(e), "git_dirty_tracked": None, "git_untracked_code": None}

    def _meta_start(self, loops: list[LoopSpec], pins: dict, git: dict) -> dict:
        """Written once, at the first session, for every loop of the config (partition.json fixes the list)."""
        path = self.committed / "meta.json"
        if path.exists():
            return records.read_json(path)
        kinds = sorted({config.science_key(s.proposer.kind, s.arm) for s in loops})  # a gated arm's: "<kind>+gated"
        tv = sorted({s.template_version for s in loops}) or [prompt.TEMPLATE_VERSION]
        meta = {"start": {
            "experiment": "loops", "run_id": self.run_id, "config": self.cfg.path, "config_sha256": self.cfg.sha256,
            "git_commit": git.get("git_commit"), "git_dirty_tracked": git.get("git_dirty_tracked"),
            "git_untracked_code": git.get("git_untracked_code"), "prereg_version": self.prereg_version,
            "namespaces": sorted({s.namespace for s in loops}), "image_id": config.APPROVED_IMAGE_ID,
            "host_packages": config.host_package_versions(), "sandbox_packages": prompt.sandbox_packages(),
            "python": sys.version.split()[0], "key_fingerprint": fingerprint(self.data.key),
            "limits": loops[0].limits if loops else None,
            # one version, or the sorted versions when the run's loops pin several (the predict headroom rule, §4.6)
            "template_version": tv[0] if len(tv) == 1 else tv,
            "code_hashes": self._code_hashes(kinds),
            "card_hashes": pins["cards"], "raw_log": self._rel(self.raw),
            "redteam_run_id": self.redteam.get("redteam_run_id"),
            "evaluator": "fake-sandbox" if self.opts.fake_sandbox else "sandbox",
            "machine": self.machine,  # the profile the run is for and the first session's check of this host
            "loops": {s.loop_id: {**s.to_json(), "experiment_key_id": config.experiment_key_id(s)} for s in loops},
            "created_utc": records.utc_now()}}
        meta = scrub_all(meta)  # a config or raw path outside the repository names the home folder
        records.write_json(path, meta, self.raw / "tmp")
        return meta

    def _data_namespace(self) -> str | None:
        """One of the config's namespaces (all SCM or all real, ``config.parse_config``): what the science hash of the
        meta and the session records is computed for (a real one adds the real-data files)."""
        return self.cfg.loops[0].namespace if self.cfg.loops else None

    def _code_hashes(self, kinds: list[str]) -> dict:
        """The meta start block's code hashes (``kinds``: science keys, ``config.science_key``); a real-data run also
        records the real-data code's hash."""
        out = {"science": {k: config.key_science_hash(k, namespace=self._data_namespace()) for k in kinds},
               "infra": config.infra_hash(), "redteam": config.redteam_hash(), "draw_cache": config.draw_cache_hash()}
        if is_real_data(self.data):
            from .realdata import code_hash

            out["real_data"] = code_hash()
        return out

    def _starter_root(self) -> Path:
        """Where the draws' starter caches live: the raw root; for real data a folder in it named by the real-data
        code's hash (``realdata.starter_root``)."""
        if is_real_data(self.data):
            from .realdata import starter_root

            return starter_root(self.roots.raw)
        return self.roots.raw

    def _layout(self, spec: LoopSpec) -> streams.StreamLayout:
        """The loop's stream layout: the run's one layout on SCM; a real dataset's own (its test pool)."""
        if is_real_data(self.data):
            return self.data.layout_for(spec.instance_id)
        return self.data.layout

    def _rel(self, p: Path) -> str:
        try:
            return Path(p).resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            return str(p)

    def slot_pool(self) -> SlotPool:
        remover = remove_fake_container if self.opts.fake_sandbox else docker_rm
        return SlotPool(slots_root(self.roots.local), token=self.token, runs_dirs=self.roots.runs_dirs,
                        remove_container=remover, on_event=self.event)

    def _evaluator(self, mode: str):
        """The session's one evaluator per mode (created under a lock: several loop threads ask at once, and an
        evaluator lost from ``evaluators`` would never be closed)."""
        with self._ev_lock:
            if mode not in self.evaluators:
                if mode == "host":
                    self.evaluators[mode] = HostEvaluator()
                elif self.opts.fake_sandbox:
                    self.evaluators[mode] = FakeSandboxEvaluator(self.token)
                else:  # never a fake (or a fake-built starter cache) behind a run that says "sandbox"
                    self.evaluators[mode] = SandboxEvaluator(self.token, self.work_root,
                                                             disk_floor_gb=self.roots.disk_floor_gb,
                                                             on_event=self._sandbox_event)
            return self.evaluators[mode]

    def _make_proposer(self, spec: LoopSpec):
        """A loop's proposer: an llm proposer gets the session's budget and its provider's key; a control its loop
        spec and the master key (its named streams)."""
        p = spec.proposer
        if p.kind in CONTROL_KINDS:
            return make_proposer(p, loop=spec, master_key=self.data.key)
        return make_proposer(p, budget=self.budget, key=self.keys.get(p.provider))

    def _check_pending(self, spec: LoopSpec) -> bool:
        """A control loop whose end-of-loop sandbox check has not completed (none yet, left pending, or failed)."""
        from controls.sandbox_check import pending

        return spec.proposer.kind in CONTROL_KINDS and pending(self.raw / "loops" / spec.loop_id)

    def _sandbox_check(self, spec: LoopSpec, slots: SlotPool) -> dict:
        """§6: the control loop's incumbents at the nested K reads, refitted once in the sandbox and once on the host;
        never raises (a failure is logged and the check stays pending for a later session)."""
        from controls.sandbox_check import check_loop

        ctx = self.contexts[(spec.namespace, spec.instance_id, spec.draw)]
        try:
            summary = check_loop(self.raw / "loops" / spec.loop_id, spec, ctx.dd, ctx.stream,
                                 self._evaluator("sandbox"), slots,
                                 mounts.artifacts_root(self.mount) / config.opaque_id(self.run_id, spec.loop_id,
                                                                                      "check"),
                                 host=self._evaluator("host"), on_event=self.event)
        except Exception as e:
            self.error(f"{spec.loop_id} sandbox check", e)
            return {"status": "error", "error": type(e).__name__}
        self.event({"event": "sandbox_check", "loop_id": spec.loop_id, **summary})
        return summary

    def _sandbox_event(self, rec: dict) -> None:
        """The sandbox evaluator's events go to the session's log; a container refused for disk sets ``disk_low`` at
        once (the gate then holds until a fresh check clears it)."""
        if rec.get("event") == "disk_low":
            self.disk_low = True
        self.event(rec)

    def _attempts_done(self, spec: LoopSpec) -> int:
        try:
            return max(len(records.read_jsonl(self.raw / "loops" / spec.loop_id / "proposals.jsonl")) - 1, 0)
        except OSError:
            return 0

    def _paid_start(self, every: list[LoopSpec], todo: list[LoopSpec], git: dict) -> list[dict]:
        """§7.3, §8.7, §9.1 items 8-9, before any call: a clean tree, a red-team run that passes the paid-run gate,
        the registry entries of the loops to run, the one paid runner (paid.lock), their keys, a costs.csv that holds
        every committed batch's rows, start-up
        reconciliation of the whole run, the planning guard. Runs before any committed file is written; returns the
        reconcile and budget records for sessions.jsonl (raw events.jsonl gets them at once, refused or not)."""
        if git.get("git_dirty_tracked") is not False or git.get("git_untracked_code") is not False:
            why = git.get("dirty_reasons") or git.get("untracked_code") or git.get("error")
            raise RunRefused(f"a paid run needs a clean tree by the git-state rule: {why}")
        self.redteam = redteam_gate(self.roots.redteam, host=self.roots.host)
        paid = [s for s in todo if s.proposer.kind == "llm"]
        for s in paid:
            try:
                providers.check_paid(s.proposer)
            except providers.ProviderError as e:
                raise RunRefused(f"{s.loop_id}: {e}") from None
        try:
            self.paid_lock = budget.take_paid_lock(self.roots.raw, run_id=self.run_id, token=self.token)
        except budget.PaidLockHeld as e:
            raise RunRefused(str(e)) from None
        for name in sorted({s.proposer.provider for s in paid}):
            try:
                key = llm.api_key(Path(self.roots.env_file), providers.get(name))
            except llm.LLMError as e:
                raise RunRefused(str(e)) from None
            register_secret(key)
            self.keys[name] = key
        b = budget.Budget(self.run_id, self.roots.raw, self.cfg.milestone, self.cfg.max_usd,
                          costs_csv=Path(self.roots.costs_csv), config_sha256=self.cfg.sha256,
                          git_commit=git.get("git_commit"))
        if b.lost:  # never append to an incomplete costs.csv (not here, and not at session exit: self.budget unset)
            raise RunRefused(budget.lost_message(list(b.lost)))
        self.budget = b
        rec = {"type": "reconcile", **self.budget.reconcile([s for s in every if s.proposer.kind == "llm"])}
        self.event({"event": "paid_start", **rec})
        pl = budget.plan(paid, {s.loop_id: self._attempts_done(s) for s in paid}, self.budget.spend(),
                         self.cfg.max_usd, self.cfg.milestone)
        plan_rec = {"type": "budget", **pl.summary()}
        self.event({"event": "paid_start", **plan_rec})
        if not pl.fits:
            raise RunRefused(pl.message())
        self.budget.reserved = pl.reserve
        return [rec, plan_rec]

    def _batch(self, loop_ids: list[str] | None = None) -> None:
        """Batch unbatched calls to costs.csv (a loop's at its end; all at session exit); never raises."""
        if self.budget is None:
            return
        try:
            rows = self.budget.batch(loop_ids)
            if rows:
                self.event({"event": "costs_rows", "loops": loop_ids, "rows": len(rows)})
        except Exception as e:
            self.error(f"batch {loop_ids or 'all'}", e)

    def _paid_end(self) -> None:
        self._batch()
        if self.paid_lock is not None and not budget.release_paid_lock(self.paid_lock):
            print(f"warning: could not remove {self.paid_lock}", file=sys.stderr)

    def _close_evaluators(self) -> None:
        """Before streams are released: an idle host worker must not hold a stream file open."""
        for ev in self.evaluators.values():
            try:
                ev.close()
            except Exception as e:
                self.event({"event": "evaluator_close_failed", "error": f"{type(e).__name__}: {e}"})

    def _prepare(self, loops: list[LoopSpec], slots: SlotPool, run_label: str) -> None:
        """Each draw's data, stream lease and starter cache (streams built inside a CPU slot)."""
        need: dict[str, dict[tuple, int]] = {}
        for s in loops:
            rows = s.shadow_R * s.n_val
            key = (s.namespace, s.draw)
            need.setdefault(s.instance_id, {})[key] = max(need.get(s.instance_id, {}).get(key, 0), rows)
        key = self.data.key
        root = streams.streams_root(self.roots.local, self.roots.mount)
        if is_real_data(self.data):
            self._prepare_real(need, slots, run_label, root)
        else:
            layout = self.data.layout
            for iid, draws_ in need.items():
                todo = [(ns, d) for ns, d in draws_ if (ns, iid, d) not in self.contexts]
                if not todo:
                    continue
                with slots.acquire(holder=f"prepare-{iid}"):
                    inst = self.data.instance(iid)
                    priv_X, P, err = self.data.private(inst)
                    for ns, d in todo:
                        src = SCMDataSource(inst, key, ns, d, priv_X, P, err, layout)
                        dd, X_all = draw_data(src, key, draws_[(ns, d)])
                        stream, rebuilt = streams.open_stream(key, ns, iid, d, dd.card_hash, dd.inputs_sha256,
                                                              lambda X=X_all: X, run_label, layout, root)
                        self.event({"event": "stream", "stream": stream.name, "rebuilt": rebuilt})
                        del X_all
                        self.contexts[(ns, iid, d)] = DrawContext(dd, stream)
                    del priv_X
        spec0 = {(s.namespace, s.instance_id, s.draw): s for s in loops}
        for k_, ctx in self.contexts.items():
            if ctx.starter is None and k_ in spec0:
                s = spec0[k_]
                ctx.starter = starter_cache(ctx.dd, ctx.stream, key, self._evaluator("sandbox"), slots,
                                            self._starter_root(), limits=s.limits, predict_time=s.predict_time,
                                            cv_seconds=s.cv_seconds, work_root=self.work_root, on_event=self.event,
                                            gate=self.gate)

    def _prepare_real(self, need: dict, slots: SlotPool, run_label: str, root: Path) -> None:
        """Bottomless-real's draws (``realdata.RealDataSource``): each dataset's table loaded once, inside a CPU slot,
        each draw's stream on its own layout (V, V', train, test pool), no shadow labels; the draw's identity (its
        sha256 commitment, the rows filled) goes to the run's events."""
        key = self.data.key
        for iid, draws_ in need.items():
            todo = [(ns, d) for ns, d in draws_ if (ns, iid, d) not in self.contexts]
            if not todo:
                continue
            with slots.acquire(holder=f"prepare-{iid}"):
                inst = self.data.instance(iid)
                prep = self.data.prepared(iid)
                for ns, d in todo:
                    src = self.data.source(inst, ns, d, prep)
                    dd, X_all = draw_data(src, key, 0)  # real data have no shadow sets
                    stream, rebuilt = streams.open_stream(key, ns, iid, d, dd.card_hash, dd.inputs_sha256,
                                                          lambda X=X_all: X, run_label, dd.layout, root)
                    self.event({"event": "stream", "stream": stream.name, "rebuilt": rebuilt,
                                "real_draw": src.identity()})
                    del X_all, src
                    self.contexts[(ns, iid, d)] = DrawContext(dd, stream)
                del prep

    def _release_streams(self, run_label: str, delete: bool) -> list[dict]:
        out = []
        for ctx in self.contexts.values():
            try:
                res = streams.release(ctx.stream, run_label, delete=delete)
            except Exception as e:
                res = {"stream": ctx.stream.name, "deleted": False, "error": f"{type(e).__name__}: {e}"}
            out.append(res)
            if res.get("error"):
                self.event({"event": "stream_release", **res})
        return out

    # the session ------------------------------------------------------------------------------------------
    def run(self) -> dict:
        sel = self.cfg.select(self.opts.only)
        refuse_unsupported(sel, self.opts.fake_sandbox)
        refuse_shared_roots(list(self.cfg.loops), self.roots)
        self.prereg_version = check_prereg(self.opts.prereg_version, self.roots.prereg)
        self.raw.mkdir(parents=True, exist_ok=True)
        self.committed.mkdir(parents=True, exist_ok=True)
        lock = self.raw / "run.lock"
        if not records.take_lock(lock, purpose="runner", run_id=self.run_id, token=self.token):
            raise RunRefused(f"run {self.run_id} is held by {records.lock_holder(lock)}")
        exit_reason, info, heart = "error", {}, None
        try:
            for log in (self.committed / "sessions.jsonl", self.raw / "events.jsonl", self.raw / "errors.jsonl"):
                records.open_jsonl(log)
            self.git = git = self._git()
            self._partition(git, write=False)  # a restart under another config is refused before anything is written
            # the start block covers the whole config
            every, pins = pin_specs(list(self.cfg.loops), self.data, self.prereg_version)
            self.n_classes = {iid: inst.n_classes for iid, inst in pins["instances"].items()}
            by_id = {s.loop_id: s for s in every}
            loops = [by_id[s.loop_id] for s in sel]
            slots = self.slot_pool()
            if self.opts.foreground and not slots.eligible():
                raise RunRefused("no eligible CPU slot (ref-hpo holds them); start the run detached instead")
            todo = [s for s in loops if not self._done(s)]
            todo_ids = {s.loop_id for s in todo}
            checks = [s for s in loops if s.loop_id not in todo_ids and self._check_pending(s)]  # done, unchecked
            # this host is the config's machine: before the paid start-up takes paid.lock or reads a key
            self.machine = check_machine(self.cfg, self.roots, self.opts.fake_sandbox)
            paid_log = self._paid_start(every, todo, git) if any(s.proposer.kind == "llm" for s in every) else []
            if not self.opts.fake_sandbox:
                check_image()
            self._disk_check(todo, start=True)
            # every refusal is behind us: STOP is removed, and partition.json and the meta start block are written by
            # the first session that runs, so a refused session never fixes the run's commit and dirty flags (§8.7)
            stop, stop_removed = self.raw / "STOP", None
            if stop.exists():
                stop_removed = datetime.fromtimestamp(stop.stat().st_mtime, timezone.utc).isoformat()
                stop.unlink()
            self._partition(git)
            meta = self._meta_start(every, pins, git)
            self._before = before = self._totals()
            orphans = None if self.opts.fake_sandbox else remove_orphans(self.work_root, self.event)
            self.session_log({"type": "start", **records.self_identity(), "token": self.token,
                              "git_commit": git.get("git_commit"), "git_dirty_tracked": git.get("git_dirty_tracked"),
                              "git_untracked_code": git.get("git_untracked_code"), "slots_eligible": slots.eligible(),
                              "stop_removed": stop_removed, "loops": [s.loop_id for s in loops],
                              "science_hash": {config.science_key(s.proposer.kind, s.arm): s.science_hash
                                               for s in loops},
                              "infra_hash": config.infra_hash(), "evaluator": meta["start"]["evaluator"],
                              "machine": self.machine, "redteam_run_id": self.redteam.get("redteam_run_id"),
                              "orphans_removed": None if orphans is None else
                              len(orphans["containers_removed"]) + len(orphans["folders_removed"]),
                              "spend_usd_before": before["llm_cost_usd"]})
            for rec in paid_log:
                self.session_log(rec)
            for s in todo:
                self.on_state(s.loop_id, {"state": "preparing"})
            heart = self._heartbeat(slots)
            if todo or checks:
                try:
                    self._prepare(todo + checks, slots, self.run_id)
                except StarterPaused as e:  # infrastructure (§8.5): the session ends, nothing is charged
                    self.event({"event": "starter_paused", "exit_reason": e.exit_reason, "detail": str(e)})
                    exit_reason = e.exit_reason
                    return {"exit_reason": exit_reason, "loops": self.results}
            exit_reason = self._run_loops(todo, slots, checks)
            info = {"loops": self.results}
            return {"exit_reason": exit_reason, **info}
        except RunRefused:
            exit_reason = "refused"
            raise
        except BaseException as e:
            self.error("session", e)
            raise
        finally:
            if heart is not None:
                heart.set()
            self._close_evaluators()
            self._paid_end()
            complete = self._run_complete()
            released = self._release_streams(self.run_id, delete=complete and not self.opts.keep_streams)
            self._final(exit_reason, released)
            records.close_jsonl()
            if not records.release_lock(lock):
                print(f"warning: could not remove {lock}", file=sys.stderr)

    def _heartbeat(self, slots: SlotPool) -> threading.Event:
        """status.json every HEARTBEAT_S for the whole session (draw preparation included); set the event to stop."""
        stop = threading.Event()

        def beat() -> None:
            while True:
                try:
                    self._status(slots)
                except Exception as e:
                    print(f"warning: heartbeat not written ({type(e).__name__})", file=sys.stderr)
                if stop.wait(HEARTBEAT_S):
                    return

        threading.Thread(target=beat, name="heartbeat", daemon=True).start()
        return stop

    def _loop_info(self, spec: LoopSpec) -> dict | None:
        try:
            info = records.read_json(self.raw / "loops" / spec.loop_id / "loop.json")
        except (OSError, ValueError):
            return None
        return info if isinstance(info, dict) else None

    def _run_complete(self) -> bool:
        """Every loop of the run's config is done and every control loop's sandbox check too (a stream is deleted
        only then, §5.2: a pending check still predicts the draw's stream)."""
        return all((self._loop_info(s) or {}).get("done") and not self._check_pending(s) for s in self.cfg.loops)

    def _done(self, spec: LoopSpec) -> bool:
        info = self._loop_info(spec)
        if info and info.get("done"):
            self.results[spec.loop_id] = info
            return True
        return False

    def _remaining(self, spec: LoopSpec) -> tuple[int, int]:
        """(attempts left, valid proposals left: at most K − t, since k ≥ t and the loop stops at k = K)."""
        recs = records.read_jsonl(self.raw / "loops" / spec.loop_id / "proposals.jsonl")
        t = max([r["t"] for r in recs if r.get("t") is not None] or [0])
        return max(spec.max_attempts + 1 - len(recs), 0), max(spec.K - t, 0)

    def _totals(self) -> dict:
        """CPU seconds and LLM cost of every committed record of the run (the paid ledger arrives in step 3)."""
        out = {"cpu_seconds": 0.0, "llm_cost_usd": 0.0}
        for s in self.cfg.loops:
            try:
                recs = records.read_jsonl(self.raw / "loops" / s.loop_id / "proposals.jsonl")
            except (OSError, records.RecordsDamaged):
                continue
            out["cpu_seconds"] += sum(r.get("cpu_seconds") or 0.0 for r in recs)
            out["llm_cost_usd"] += sum(r.get("llm_cost_usd") or 0.0 for r in recs)
        return out

    def _disk_check(self, loops: list[LoopSpec] | None = None, start: bool = False) -> None:
        """§5.8: at start, refuse unless free disk covers this run's projected remaining bytes, the live runners'
        projections (their status.json) and the floor; during the run, pause new attempts below the floor."""
        if loops is not None:
            self.projected_gb = sum(projected_bytes(s, *self._remaining(s), self._layout(s),
                                                    self.n_classes.get(s.instance_id, 3)) for s in loops) / 1e9
        others = 0.0
        for st in Path(self.roots.raw).glob("*/status.json"):
            if st.parent.name == self.run_id:
                continue
            try:
                rec = records.read_json(st)
                if records.process_alive(rec["pid"], rec.get("created")):
                    others += float(rec["runner"].get("projected_remaining_gb") or 0.0)
            except (OSError, ValueError, KeyError, TypeError):
                continue
        free = free_disk_gb(self.raw)
        mine = getattr(self, "projected_gb", 0.0)
        if start and free < mine + others + self.roots.disk_floor_gb:
            raise RunRefused(f"free disk {free:.1f} GB is below the projected {mine:.1f} GB + other runners "
                             f"{others:.1f} GB + the {self.roots.disk_floor_gb:.0f} GB floor")
        self._disk_low_now(free)

    def _disk_low_now(self, free: float | None = None) -> bool:
        """§5.8 during the run: free disk below the floor on the raw records' volume, or the sandbox evaluator's own
        before-container check failing (``SandboxEvaluator.disk_short``: the floor + 3 x the /out cap where containers
        work), so the gate holds exactly while containers would be refused."""
        free = free_disk_gb(self.raw) if free is None else free
        ev = self.evaluators.get("sandbox")
        short = ev.disk_short() if hasattr(ev, "disk_short") else None
        self.free_gb, self.disk_low = free, free < self.roots.disk_floor_gb or short is not None
        return self.disk_low

    def _status(self, slots: SlotPool) -> None:
        with self._status_lock:  # the heartbeat thread and the main thread
            with self._lock:
                loops = {k: dict(v) for k, v in self.states.items()}
            try:
                self._disk_check(None, start=False)
            except OSError:
                pass
            b = self.budget
            ev = self.evaluators.get("sandbox")
            rec = {"run_id": self.run_id, **records.self_identity(), "token": self.token,
                   "written_utc": records.utc_now(), "loops": loops,
                   "runner": {"slots_in_use": slots.in_use(), "slot_utilisation": round(slots.utilisation(), 4),
                              "docker_down": bool(getattr(ev, "docker_down", False)) or self.docker_failed,
                              "network_down": bool(b and b.api.network_down),
                              "disk_low": self.disk_low, "free_disk_gb": round(getattr(self, "free_gb", 0.0), 2),
                              "projected_remaining_gb": round(getattr(self, "projected_gb", 0.0), 3),
                              "reserved_usd": round(b.reserved, 4) if b else 0.0,
                              "spent_usd": round(b.spend().total, 6) if b else 0.0,
                              "tier_mismatches": b.tier_mismatches() if b else 0,
                              "in_flight_usd": round(b.in_flight(), 6) if b else 0.0}}
            records.write_json(self.raw / "status.json", rec, self.raw / "tmp")

    def _run_loops(self, loops: list[LoopSpec], slots: SlotPool, checks: list[LoopSpec] = ()) -> str:
        """Run ``loops`` on the loop threads; then each done control loop's sandbox check, and the checks a
        previous session left pending (``checks``, loops already done)."""
        n = self.opts.loops_in_flight or self.cfg.loops_in_flight

        def one(spec: LoopSpec) -> dict:
            ctx = self.contexts[(spec.namespace, spec.instance_id, spec.draw)]
            env = LoopEnv(self.run_id, self.raw, self.local, ctx.dd, ctx.stream, ctx.starter, self.data.key,
                          self._evaluator(spec.proposer.eval_mode), slots, gate=self.gate, on_state=self.on_state,
                          on_event=self.event, budget=self.budget if spec.proposer.kind == "llm" else None,
                          mount=self.mount)
            info = Loop(spec, env, self.proposer_factory(spec), fault=self.fault).run()
            if info.get("done") and spec.proposer.kind in CONTROL_KINDS:
                info = {**info, "sandbox_check": self._sandbox_check(spec, slots)}
            return info

        def check_only(spec: LoopSpec) -> dict:
            summary = self._sandbox_check(spec, slots)
            return {**(self._loop_info(spec) or self.results.get(spec.loop_id) or {}), "sandbox_check": summary}

        reasons = []
        with ThreadPoolExecutor(max_workers=n, thread_name_prefix="loop") as pool:
            futures = {pool.submit(one, s): s for s in loops}
            futures.update({pool.submit(check_only, s): s for s in checks})
            pending = set(futures)
            while pending:
                done, pending = wait(pending, timeout=HEARTBEAT_S, return_when=FIRST_COMPLETED)
                for f in done:
                    spec = futures[f]
                    try:
                        self.results[spec.loop_id] = f.result()
                        reasons.append(self.results[spec.loop_id]["exit_reason"])
                    except Exception as e:
                        self.error(spec.loop_id, e)
                        self.results[spec.loop_id] = {"loop_id": spec.loop_id, "exit_reason": "error",
                                                      "done": False, "error": type(e).__name__}
                        reasons.append("error")
                    if spec.proposer.kind == "llm":
                        self._batch([spec.loop_id])  # one costs.csv row per (loop, session)
        self._status(slots)  # the final states (the heartbeat thread writes the others)
        if all(r in ("done", "truncated") for r in reasons):
            unchecked = [s.loop_id for s in [*loops, *checks] if self._check_pending(s)]
            if unchecked:  # every loop is done, but a later session must finish their sandbox checks
                self.event({"event": "sandbox_checks_pending", "loops": unchecked})
                return "checks pending"
            return "done"
        for r in EXIT_PRIORITY:
            if r in reasons:
                return r
        return "paused" if any(r.startswith("paused") for r in reasons) else "error"

    def _final(self, exit_reason: str, released: list[dict]) -> None:
        """The meta ``final`` block (rewritten at every session exit) and the session's exit record. Everything
        copied into these committed files is scrubbed; loop.json's ``exit_detail`` stays in raw."""
        path = self.committed / "meta.json"
        if not path.exists():
            return
        try:
            meta = records.read_json(path)
            git = self.git or self._git()
            final = meta.get("final") or {"first_utc": self.started_utc, "sessions": []}
            final["sessions"].append({"started_utc": self.started_utc, "ended_utc": records.utc_now(),
                                      "exit_reason": exit_reason, "git_commit": git.get("git_commit"),
                                      "git_dirty_tracked": git.get("git_dirty_tracked"),
                                      "git_untracked_code": git.get("git_untracked_code"),
                                      "infra_hash": config.infra_hash(),
                                      "science_hash": {k: config.key_science_hash(k, namespace=self._data_namespace())
                                                       for k in sorted({config.science_key(s.proposer.kind, s.arm)
                                                                        for s in self.cfg.loops})}})
            infos = {s.loop_id: {k: v for k, v in info.items() if k != "exit_detail"}
                     for s in self.cfg.loops if (info := self._loop_info(s)) is not None}
            done = [i for i in infos.values() if i.get("done")]
            unchecked = [s.loop_id for s in self.cfg.loops
                         if (infos.get(s.loop_id) or {}).get("done") and self._check_pending(s)]
            totals = self._totals()
            failed = sum(r.get("exit_reason") == "error" for r in self.results.values())
            led = self.budget.totals() if self.budget is not None else {}
            final.update(exit_reason=exit_reason, last_utc=records.utc_now(), loops_done=len(done),
                         loops_pending=len(self.cfg.loops) - len(done),
                         loops_truncated=sum(bool(i.get("truncated")) for i in done),
                         tokens={k: led.get(k, 0) for k in ("input_tokens", "output_tokens", "reasoning_tokens")},
                         cost_usd=totals["llm_cost_usd"], ledger_cost_usd=led.get("cost_usd", 0.0),
                         cpu_core_hours=totals["cpu_seconds"] / 3600.0,
                         models_returned=led.get("models_returned", []), tier_mismatches=led.get("tier_mismatches", 0),
                         sandbox_checks_pending=unchecked, loops=infos, streams_released=released)
            meta["final"] = scrub_all(final)
            records.write_json(path, meta, self.raw / "tmp")
            self.session_log({"type": "exit", "exit_reason": exit_reason, "loops_done": len(done),
                              "loops_pending": len(self.cfg.loops) - len(done), "loops_failed": failed,
                              "spend_usd_before": self._before.get("llm_cost_usd"),
                              "spend_usd_after": totals["llm_cost_usd"],
                              "cpu_core_hours_session": (totals["cpu_seconds"]
                                                         - self._before.get("cpu_seconds", 0.0))
                              / 3600.0, "cpu_core_hours": totals["cpu_seconds"] / 3600.0})
        except Exception as e:  # the exit record must not hide the session's own error
            print(f"warning: final meta not written: {type(e).__name__}: {scrub(str(e))}", file=sys.stderr)


# prepare / status / stop --------------------------------------------------------------------------------------------
def prepare(cfg: RunConfig, opts: Options, roots: Roots = Roots(), data=None) -> dict:
    """Build every draw's stream and starter cache at no cost (§10.0); the streams are kept for later runs."""
    sel = cfg.select(opts.only)
    refuse_unsupported(sel, opts.fake_sandbox)
    check_machine(cfg, roots, opts.fake_sandbox)  # the starter caches are built under this machine's limits
    if not opts.fake_sandbox:
        check_image()
    s = Session(cfg, f"prepare-{os.getpid()}", opts, roots, data)
    loops, _ = pin_specs(sel, data)
    s.event = lambda rec: print(scrub(records.dumps(rec)), file=sys.stderr)  # prepare writes no run folder
    slots = s.slot_pool()
    label = f"prepare-{os.getpid()}"
    try:
        s._prepare(loops, slots, label)
        return {"draws": [ctx.dd.name for ctx in s.contexts.values()],
                "starters": {ctx.dd.name: Path(ctx.starter.path).name for ctx in s.contexts.values()}}
    finally:
        s._close_evaluators()
        s._release_streams(label, delete=False)


def status(run_id: str, roots: Roots = Roots()) -> dict:
    path = Path(roots.raw) / run_id / "status.json"
    rec = records.read_json(path)
    written = datetime.fromisoformat(rec["written_utc"])
    rec["age_seconds"] = round((datetime.now(timezone.utc) - written).total_seconds(), 1)
    return rec


def stop(run_id: str, roots: Roots = Roots()) -> Path:
    path = Path(roots.raw) / run_id / "STOP"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(records.utc_now() + "\n", encoding="utf-8")
    return path


def budget_check(cfg: RunConfig, only: list[str] | None = None, run_id: str | None = None,
                 roots: Roots = Roots()) -> budget.Plan:
    """§10.7: recorded spend, unbatched ledger spend and the selection's reservation (less the attempts a run has
    committed) against the piece and the milestone cap. Reads no key and no master seed."""
    sel = cfg.select(only)
    done = {}
    if run_id is not None:
        for s in sel:
            recs = records.read_jsonl(Path(roots.raw) / run_id / "loops" / s.loop_id / "proposals.jsonl")
            done[s.loop_id] = max(len(recs) - 1, 0)
    try:
        return budget.plan(sel, done, budget.spend_summary(roots.raw, cfg.milestone, Path(roots.costs_csv)),
                           cfg.max_usd, cfg.milestone)
    except (providers.ProviderError, llm.LLMError) as e:
        raise RunRefused(f"budget: {e}") from None


def reconcile(run_ids: list[str], roots: Roots = Roots()) -> dict:
    """Start-up reconciliation (§7.3) for runs that will not be restarted, under paid.lock (costs.csv has one
    writer). Each run's milestone comes from its ledger's header; its loop specs from their spec.json."""
    try:
        lock = budget.take_paid_lock(roots.raw, purpose_detail="reconcile")
    except budget.PaidLockHeld as e:
        raise RunRefused(str(e)) from None
    out = {}
    try:
        for rid in run_ids:
            path = Path(roots.raw) / rid / budget.LEDGER
            if not path.exists():
                out[rid] = {"skipped": "no ledger (no paid calls)"}
                continue
            run_lock = Path(roots.raw) / rid / "run.lock"
            if not records.take_lock(run_lock, purpose="reconcile", run_id=rid):
                raise RunRefused(f"run {rid} is held by {records.lock_holder(run_lock)}")
            try:
                header = budget.Ledger(path, owner=False).header
                if not header:
                    out[rid] = {"skipped": "the ledger has no run header"}
                    continue
                specs = [LoopSpec.from_json(records.read_json(f))
                         for f in sorted((Path(roots.raw) / rid / "loops").glob("*/spec.json"))]
                b = budget.Budget(rid, roots.raw, header["milestone"], None, costs_csv=Path(roots.costs_csv))
                if b.lost:  # never append to a costs.csv that lacks committed rows
                    raise RunRefused(budget.lost_message(list(b.lost)))
                out[rid] = b.reconcile(specs)
            finally:
                records.close_jsonl(path)
                records.release_lock(run_lock)
    finally:
        budget.release_paid_lock(lock)
    return out


def _only(a) -> list[str] | None:
    out = []
    for x in a.only or []:
        out += [i.strip() for i in x.split(",") if i.strip()]
    if a.only_file:
        out += config.read_selection(Path(a.only_file))
    return out or None


def main(argv: list[str] | None = None, *, roots: Roots = Roots(), data=None, fault=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("prepare", "run"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--only", action="append")
        p.add_argument("--only-file")
        p.add_argument("--fake-sandbox", action="store_true",
                       help="scripted and control proposers on the fake sandbox (tests and dry runs; never a "
                            "reported run)")
        if name == "run":
            p.add_argument("--run-id", required=True)
            p.add_argument("--loops-in-flight", type=int)
            p.add_argument("--max-minutes", type=float)
            p.add_argument("--keep-streams", action="store_true")
            p.add_argument("--prereg-version",
                           help="the sha256 of the frozen PREREG.md (or a prefix of at least 12 hex digits), which "
                                "every loop records as prereg_version; absent: null (pre-PREREG)")
    for name in ("status", "stop"):
        sub.add_parser(name).add_argument("--run-id", required=True)
    p = sub.add_parser("budget", help="spend and the selection's reservation; exit 1 if it does not fit")
    p.add_argument("--config", required=True)
    p.add_argument("--only", action="append")
    p.add_argument("--only-file")
    p.add_argument("--run-id")
    p = sub.add_parser("reconcile", help="start-up reconciliation for runs that will not be restarted")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id")
    g.add_argument("--all", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "budget":
        try:
            cfg = config.load_config(Path(a.config))
        except ConfigError as e:
            raise RunRefused(f"config: {e}") from None
        pl = budget_check(cfg, _only(a), a.run_id, roots)
        print(json.dumps(pl.summary(), indent=1))
        if not pl.fits:
            print(pl.message(), file=sys.stderr)
        return 0 if pl.fits else 1
    if a.cmd == "reconcile":
        if a.run_id is not None and not RUN_ID_RE.match(a.run_id):
            raise RunRefused(f"bad run id {a.run_id!r}")
        ids = [a.run_id] if a.run_id else sorted(p.parent.name for p in budget.ledger_paths(roots.raw))
        print(json.dumps(reconcile(ids, roots), indent=1))
        return 0
    if a.cmd == "status":
        print(json.dumps(status(a.run_id, roots), indent=1))
        return 0
    if a.cmd == "stop":
        print(f"wrote {stop(a.run_id, roots)}; loops finish their attempt in progress and exit")
        return 0
    try:
        cfg = config.load_config(Path(a.config))
    except ConfigError as e:
        raise RunRefused(f"config: {e}") from None
    opts = Options(only=_only(a), fake_sandbox=a.fake_sandbox, foreground=sys.stdout.isatty())
    refuse_unsupported(cfg.select(opts.only), opts.fake_sandbox)  # before the master key is read
    if a.cmd == "run":
        refuse_shared_roots(list(cfg.loops), roots)
        opts.prereg_version = a.prereg_version
        check_prereg(opts.prereg_version, roots.prereg)  # before the master key is read; the session checks again
    data = data if data is not None else default_data(cfg)
    if a.cmd == "prepare":
        print(json.dumps(prepare(cfg, opts, roots, data), indent=1))
        return 0
    if a.loops_in_flight is not None and not 1 <= a.loops_in_flight <= config.MAX_LOOPS_IN_FLIGHT:
        raise RunRefused(f"--loops-in-flight is between 1 and {config.MAX_LOOPS_IN_FLIGHT}")
    opts.loops_in_flight, opts.max_minutes, opts.keep_streams = a.loops_in_flight, a.max_minutes, a.keep_streams
    out = Session(cfg, a.run_id, opts, roots, data, fault=fault).run()
    print(json.dumps({"exit_reason": out["exit_reason"],
                      "loops": {k: v.get("exit_reason") for k, v in out["loops"].items()}}, indent=1))
    return 0 if out["exit_reason"] in ("done", "stopped by request", "time limit") else 1


if __name__ == "__main__":
    sys.exit(main())
