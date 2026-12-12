"""Run configs, loop specs, loop ids and code hashes of the loop harness (design §4.5, §8.2, §9.1 items 7 and 10).

A run config is JSON (UTF-8, a byte-order mark allowed). Top-level keys are shared; ``groups`` (optional) is a list
of objects, each overriding any group-level key for its own grid, with its own costs.csv ``experiment``. The
object-valued settings ``predict_time``, ``purity`` and ``history_window`` merge key by key (defaults, then the top
level, then the group); ``full_scoring`` is always given whole. Run-level keys (``RUN_KEYS``) cannot be overridden
by a group. Unknown keys are refused, so a misspelt parameter never falls back to its default silently. The run-level
``machine`` names the machine profile the run is for (``harness/machines.py``; absent: the reference machine, the
N100): on another machine every loop's predict time rule and CV seconds (and, at pinning, its train limit) are the
config's values, which are N100 seconds, times the profile's time factor, and its spec records the profile.

Every §4.5 parameter and every §12(a) choice is a config value with a provisional default (``DEFAULTS``); none is
decided here, and the runner refuses a value it does not implement yet. ``full_scoring`` maps arms, ``"controls"``
and ``"default"`` to a scoring mode: controls are prefix-scored (§6), so they read ``"controls"``, else
``"default"``, never an arm's entry; every other proposer reads its arm's entry, else ``"default"``.

A group may name the Bottomless-real namespace (``REAL_NAMESPACES``: ``real``; PREREG §5.11) with pinned
datasets as its instances (``REAL_PROPOSER_KINDS``' comment); such a config holds no SCM loop, and its loops' science
hash adds ``REAL_SCIENCE_FILES``. An SCM config parses, pins and hashes as before.

``LoopSpec`` is the full per-loop spec stored in spec.json; resuming under any difference raises ``SpecMismatch``.
Fields pinned at prepare time (card hash, δ term, key fingerprint, limits, template version, science hash, and under
the predict headroom rule the base template version) start as None and are filled with ``pin``; the image ID starts
as ``APPROVED_IMAGE_ID``.

``LOCAL`` (``local_root()``) is ``%LOCALAPPDATA%\\bottomless``: machine-wide, outside the repository and outside
%TEMP%. Every function that uses it takes an override. Folders that containers mount live under ``MOUNT``
(``mount_root()``, ``%ProgramData%\\bll``), named by ``opaque_id`` (B2): a container sees its mount sources' host paths,
and LOCAL's path names the user and the study.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import platform
import re
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Iterable

from bottomless.draws import N_DRAWS, NAMESPACES, PRIVATE_ROWS, VAL_SIZES
from bottomless.seeds import REPO_ROOT

from . import machines, prompt
from .rules import ACCEPT_PRECISIONS, ALL_ARMS, DELTA_FLOOR_CSV, is_gated
from .seeds import FIT_SEED_POLICIES

APPROVED_IMAGE_ID = "sha256:e18dbe7d7c6501be4ee2631862084c66ab950fe788ed0351f2a53c0f9e961478"
DISCLOSURES = ("D1", "D0", "D2")
PROPOSER_KINDS = ("llm", "scripted", "c2", "c3-random", "c3-tpe", "c5")
EVAL_MODES = ("sandbox", "host")
SANDBOX_ONLY_KINDS = ("llm", "scripted")  # §9.1 item 10: reply text runs only in a sandbox container
ID_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")  # labels, instance ids, experiments: no "/", safe in paths
MAX_ATTEMPTS_FACTOR = 1.5  # §4.5: max_attempts defaults to 1.5 K (150 at K = 100)
MAX_COUNT = 10 ** prompt.ATTEMPT_DIGITS  # K and max_attempts stay below it (the prompt's byte bound assumes so)
MAX_FEEDBACK_DIGITS = 17

# Provisional defaults (§4.5 and §12(a)); PREREG or the researcher may change any of them.
DEFAULTS: dict = {
    "failures_count_toward_K": False,  # A13: k = t (false) or k = a (true)
    "max_attempts": None,  # A13: None means ceil(1.5 K)
    "truncated_K_rule": "carry_forward",  # A13
    "timeout_policy": "fail",  # A13
    "predict_time": {"overhead_s": 30.0, "per_million_rows_s": 270.0, "floor_s": 60.0},  # A14
    "f3_eta_mult": 1.0,
    "cv_seconds": 1500.0,  # A11
    "prefix_rows": 200_000,
    "shadow_R": 30,
    "full_scoring": {"F1": "all", "default": "near_delta"},
    "purity": {"accepted": True, "sample_rate": 0.1, "rows": 500, "tol": 1e-5, "chunk_rows": 137,
               "on_fail": "fail"},  # A6
    "history_window": {"valid": 10, "failed_lines_max": 10, "failure_details_max": 5},  # A4
    "feedback_digits": 4,
    "code_max_bytes": 50_000,  # A15 (2)
    "code_size_policy": "fail",  # A15 (2): "fail" (code_too_large) or "flag" (flag only, unbounded prompts)
    "cv_layout": "one_container",  # A11: one CV container, or "per_fold" containers
    "truncated_reply_valid": True,  # A15 (1)
    "accept_precision": "full",  # A5
    "fit_seed_policy": "per_draw",  # A1
    "epilogue": True,  # A2
    "failure_display": "lines_and_details",  # A4
    "store_predictions": "llm",
    # §4.6, the researcher's decision of 2026-10-09 (option A): a valid proposal is accepted only if its deciding
    # predict containers used at most this share of their time limits; null: no such rule (as before 2026-10-09)
    "accept_predict_headroom": None,
}
# Settings a config may leave out: absent means null, the behaviour before the setting existed, so the configs and
# runs written before it keep their meaning (and spec.json, the experiment key and the config file stay as they were)
OPTIONAL_SETTINGS = ("accept_predict_headroom",)
# Pinned fields left out of spec.json when null, as the optional settings are: ``base_template_version`` is pinned
# only for a spec with the predict headroom rule (§4.6), so every spec without the rule stays byte for byte as before
OPTIONAL_PINNED = ("base_template_version",)
# The machine a loop runs on (harness/machines.py, docs/h285-support-design.md): set from the run config's ``machine``
# (a run-level key; absent means the reference machine, the N100). Left out of spec.json when null, as the optional
# settings are, so an N100 spec is byte for byte the spec before profiles existed; unlike them, keyed when set, so loops
# on different machines never share a cell (an N100 spec's key is its key before profiles existed).
MACHINE_FIELDS = ("machine", "machine_time_factor")
CHOICES = {
    "truncated_K_rule": ("carry_forward", "exclude", "read_at_t_max"),
    "timeout_policy": ("fail",),
    "accept_precision": ACCEPT_PRECISIONS,
    "fit_seed_policy": FIT_SEED_POLICIES,
    "failure_display": ("lines_and_details", "kind_only", "omit", "take_slots"),
    "store_predictions": ("llm", "none", "all"),
    "code_size_policy": ("fail", "flag"),
    "cv_layout": ("one_container", "per_fold"),
}
DICT_SETTINGS = ("predict_time", "purity", "history_window")  # merged key by key across levels
FULL_SCORING = ("all", "near_delta", "accepted_or_near_delta")
CONTROL_KINDS = ("c2", "c3-random", "c3-tpe", "c5")
# the parameters each control accepts and their allowed values (design §6; refused otherwise, so a misspelt mix never
# falls back to the default silently). C5's edit mixes (§6.3, §12 A9): the draft mix "default" and the two
# sensitivity mixes; their probabilities are controls.c5.MIXES (a test checks the two agree).
C5_MIXES = ("default", "local", "global")
# C5's perturbation scales (§6.3; its one retune before PREREG, decisions.md 2026-10-15 (later), item 7): the draft's
# 1.0 and controls.c5_calibrate's grid, as controls.c5.SCALES (a test checks the two agree). A loop that names no
# scale runs the draft's, and its spec is the one it had before the parameter existed.
C5_SCALES = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003)
CONTROL_PARAMS: dict[str, dict[str, tuple]] = {"c2": {}, "c3-random": {}, "c3-tpe": {},
                                               "c5": {"mix": C5_MIXES, "scale": C5_SCALES}}
GRID_KEYS = ("experiment", "namespace", "instances", "draws", "n_val", "arms", "disclosure", "K", "proposer",
             "proposers")
RUN_KEYS = ("milestone", "loops_in_flight", "max_usd", "run_inputs", "groups", "comment", "machine")
# loop threads per run: 8 on the N100 (design §8.1, about 3 (L + C) / C at its 3 slots); 12 since 2026-10-15 for the
# 285H at 6 slots (compute_g1: about 11.6 keep them busy; the researcher's decision of 2026-10-15, issue #67); 24
# since 2026-10-16 for the 285H's load trial (the researcher's decision of 2026-10-16, "option (a) for the factor",
# issue #67). The 12-loop trial's 4.2 busy slots were held by the OpenAI provider's limit of 4 requests at once
# (providers.OPENAI.max_concurrency, raised with this); about 12 loops keep 6 slots busy once that limit is lifted
# (compute_g1), and 24 give about 2x margin
MAX_LOOPS_IN_FLIGHT = 24
PINNED = ("card_hash", "delta_headroom", "key_fingerprint", "image_id", "limits", "template_version",
          "base_template_version", "science_hash", "host_packages", "prereg_version")
# §8.2: the host packages that score, fit host controls and draw every random stream (``rng`` is pinned to numpy's
# streams), and the Python version that runs them. Pinned in the spec, so a resume after a uv.lock or interpreter
# change is refused. A package that is not installed is recorded as None (pandas is in the sandbox image, not on the
# host).
HOST_PACKAGES = ("numpy", "scipy", "scikit-learn", "lightgbm", "optuna", "pandas")
# §5.9: the analysis join key is the full LoopSpec minus an explicit exclusion list, so a new setting joins the key
# by default. Excluded: the settings that differ by proposer kind by design (recorded and reported, not keyed, so
# the LLM and its controls in one cell join), the predict headroom rule (``HEADROOM_KEY_EXCLUDED``), the per-run
# pinned fields other than the template version, the costs.csv experiment label, and ids (the proposer label; the
# loop id is not a field).
KIND_SETTINGS = ("full_scoring", "purity", "store_predictions", "eval_mode")
# §4.6, the researcher's decision of 2026-10-09: the predict headroom rule is left out of the key, as full_scoring
# is, so a loop with the rule and the control loops of its cell (which never carry it) join. Neither the setting nor
# the template version that its prompt line gives a spec splits a cell: the key holds the spec's
# ``base_template_version`` (the template version without the rule's two texts) in place of its pinned
# ``template_version`` (``experiment_key``). A loop with the rule and the same loop without it therefore share a key;
# analysis/loop_summary.py and loop_replay.py flag a cell whose agent loops differ in the setting (``headroom_mix``).
HEADROOM_KEY_EXCLUDED = ("accept_predict_headroom", "base_template_version")
KEY_EXCLUDED = ("experiment", "full_scoring", "purity", "store_predictions", "card_hash", "delta_headroom",
                "key_fingerprint", "image_id", "limits", "science_hash", "host_packages", "prereg_version",
                *HEADROOM_KEY_EXCLUDED)
PROPOSER_KEY_EXCLUDED = ("label", "eval_mode")
# Choice values the harness does not implement yet (the runner refuses them; config parsing accepts them so that a
# spec can name them)
NOT_IMPLEMENTED = {"code_size_policy": ("flag",), "cv_layout": ("per_fold",)}
# Bottomless-real (PREREG §5.11; harness/realdata.py): a group whose namespace is a real one (``REAL_NAMESPACES``: the
# seed label of real.draws' main draws, which realdata checks; M3's pilots are the first loops of each main block, the
# researcher's decision of 2026-11-08, so no loop uses real.draws' pilot label) names pinned datasets as its instances
# (``realdata.INSTANCE_IDS``), its own draws (``realdata.N_DRAWS``) and n_val in {200, 2,000}, sets ``shadow_R`` to 0
# (real data have no shadow sets) and never D2 (whose text describes an SCM). Only LLM and scripted proposers run there:
# the controls' named streams and draws are SCM-only (``bottomless.draws.seed``). A run config names SCM namespaces or
# real ones, never both (the runner holds one kind of data).
REAL_NAMESPACES = ("real",)
REAL_PROPOSER_KINDS = ("llm", "scripted")
# M3's online gated arms (PREREG §7.5; ``rules.GATED_ARMS``; harness/gated.py): the gate refits the proposal's code in
# the sandbox (PREREG §7.2, "Refits run in the sandbox"), so only proposers whose code is reply text, evaluated in the
# sandbox, run under them; host-evaluated controls are refused. A gated arm reads its own ``full_scoring`` entry, else
# F1's (``GATED_FULL_SCORING_FALLBACK``: the greedy partner's scoring, so its completion and labels are the partner
# loops'; Claude's choice, not pinned), else "default".
GATED_PROPOSER_KINDS = ("llm", "scripted")
GATED_FULL_SCORING_FALLBACK = "F1"


def is_real_namespace(namespace: str) -> bool:
    return namespace in REAL_NAMESPACES


# §4.6: the predict headroom rule runs under every full_scoring value. Under full scoring one predict container decides
# (the researcher's decision of 2026-10-09). Under prefix scoring, the researcher's decision of 2026-10-12 (option a):
# stage A and, for a proposal the arm's rule would accept, its stage-B completion decide, each against its own limit,
# and the larger share is the one compared with the setting (``loop._headroom_used``, ``rules.predict_headroom_used``);
# not counted are a near-δ rescore of a proposal the rule rejects, the purity container and the CV containers. Until
# 2026-10-12 the runner and the loop refused the rule under prefix scoring. It stays refused on host-evaluated controls
# (``LoopSpec.not_implemented``; the decision of 2026-10-09). Whether F1 itself is prefix-scored in M2 is left to G1.
# §4.6: the most decimals the rule's percentage may have in the prompt (``prompt.headroom_percent``); at two ("99.99")
# the rule's line stays within TEXT_WIDTH and a blocked proposal's window line within LINE_MAX_BYTES (tested)
HEADROOM_MAX_DECIMALS = 2


class ConfigError(ValueError):
    pass


class SpecMismatch(RuntimeError):
    """A loop's saved spec differs from this run's: refuse to resume under different settings."""


def local_root(override: Path | None = None) -> Path:
    """LOCAL: ``%LOCALAPPDATA%\\bottomless`` (elsewhere ``~/.local/share/bottomless``), or ``override``."""
    if override is not None:
        root = Path(override)
    elif os.environ.get("LOCALAPPDATA"):
        root = Path(os.environ["LOCALAPPDATA"]) / "bottomless"
    else:
        root = Path.home() / ".local" / "share" / "bottomless"
    root = root.resolve()
    if root == REPO_ROOT or REPO_ROOT in root.parents:
        raise ConfigError(f"LOCAL must be outside the repository, not {root}")
    return root


# B2 (step 4b): every mounted folder lives under MOUNT with an opaque name; the code is in harness/mounts.py, which
# the red-team hash covers (re-exported here for existing callers)
from .mounts import MOUNT_DIRNAME, MountError, mount_root, opaque_id, path_leaks  # noqa: E402,F401


# proposers ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ProposerSpec:
    label: str
    kind: str
    eval_mode: str
    provider: str | None = None
    model: str | None = None
    expected_returned_model: tuple[str, ...] | None = None
    reasoning_effort: str | None = None
    max_tokens: int | None = None
    tier: str | None = None
    temperature: float | None = None
    params: dict = field(default_factory=dict, hash=False)  # control settings (C5 mix, scripted replies, ...)

    @classmethod
    def from_json(cls, obj: dict) -> "ProposerSpec":
        if not isinstance(obj, dict):
            raise ConfigError(f"a proposer is an object, not {obj!r}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(obj) - known)
        if unknown:
            raise ConfigError(f"proposer {obj.get('label')!r}: unknown keys {unknown}")
        kind = obj.get("kind")
        if kind not in PROPOSER_KINDS:
            raise ConfigError(f"proposer kind must be one of {PROPOSER_KINDS}, not {kind!r}")
        o = dict(obj)
        o.setdefault("eval_mode", "sandbox" if kind in SANDBOX_ONLY_KINDS else "host")
        erm = o.get("expected_returned_model")
        if erm is not None:
            if not isinstance(erm, (list, tuple)):  # a bare string would become a tuple of its characters
                raise ConfigError(f"proposer {obj.get('label')!r}: expected_returned_model must be a list of model "
                                  f"strings, not {erm!r}")
            o["expected_returned_model"] = tuple(erm)
        o["params"] = dict(o.get("params") or {})
        spec = cls(**o)
        spec.validate()
        return spec

    def validate(self) -> None:
        if not isinstance(self.label, str) or not ID_RE.match(self.label) or len(self.label) > 24:
            raise ConfigError(f"proposer label must be short lowercase words joined by '-', not {self.label!r}")
        if self.eval_mode not in EVAL_MODES:
            raise ConfigError(f"{self.label}: eval_mode must be one of {EVAL_MODES}, not {self.eval_mode!r}")
        if self.kind in SANDBOX_ONLY_KINDS and self.eval_mode != "sandbox":
            raise ConfigError(f"{self.label}: {self.kind} proposers must use eval_mode 'sandbox' (§9.1 item 10)")
        if self.kind in CONTROL_KINDS and self.eval_mode != "host":  # their proposals are factories, not text (§6)
            raise ConfigError(f"{self.label}: {self.kind} controls run on the host (eval_mode 'host'); a sandbox "
                              f"control path is not built")
        llm_fields = ("provider", "model", "expected_returned_model", "reasoning_effort", "max_tokens", "tier",
                      "temperature")
        if self.kind == "llm":
            for name in ("provider", "model", "tier"):
                if not isinstance(getattr(self, name), str) or not getattr(self, name):
                    raise ConfigError(f"{self.label}: an llm proposer needs {name}")
            if not isinstance(self.max_tokens, int) or isinstance(self.max_tokens, bool) or self.max_tokens <= 0:
                raise ConfigError(f"{self.label}: max_tokens must be a positive integer")
            erm = self.expected_returned_model
            if erm is not None and (not isinstance(erm, tuple) or not erm or
                                    not all(isinstance(m, str) and m for m in erm)):
                raise ConfigError(f"{self.label}: expected_returned_model must be a non-empty list of model strings")
        elif any(getattr(self, name) is not None for name in llm_fields):
            raise ConfigError(f"{self.label}: {', '.join(llm_fields)} apply to llm proposers only")
        if self.kind in CONTROL_PARAMS:
            allowed = CONTROL_PARAMS[self.kind]
            unknown = sorted(set(self.params) - set(allowed))
            if unknown:
                raise ConfigError(f"{self.label}: unknown {self.kind} params {unknown} (allowed: {sorted(allowed)})")
            for k, v in self.params.items():
                if isinstance(v, bool) or v not in allowed[k]:  # true == 1 == 1.0, never a scale
                    raise ConfigError(f"{self.label}: {self.kind} param {k} must be one of {allowed[k]}, not {v!r}")


# loop specs ---------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LoopSpec:
    experiment: str
    namespace: str
    instance_id: str
    draw: int
    n_val: int
    arm: str
    disclosure: str
    K: int
    proposer: ProposerSpec
    failures_count_toward_K: bool
    max_attempts: int
    truncated_K_rule: str
    timeout_policy: str
    predict_time: dict = field(hash=False)
    f3_eta_mult: float
    cv_seconds: float
    prefix_rows: int
    shadow_R: int
    full_scoring: str  # resolved for this loop's arm
    purity: dict = field(hash=False)
    history_window: dict = field(hash=False)
    feedback_digits: int
    code_max_bytes: int
    code_size_policy: str
    cv_layout: str
    truncated_reply_valid: bool
    accept_precision: str
    fit_seed_policy: str
    epilogue: bool
    failure_display: str
    store_predictions: str
    accept_predict_headroom: float | None = None  # §4.6; None (left out of spec.json and the key): no such rule
    # the machine profile (``MACHINE_FIELDS``); None for the reference machine (left out of spec.json and the key).
    # When set, predict_time, cv_seconds and the pinned limits are the N100's times the factor (``machines``)
    machine: str | None = None
    machine_time_factor: float | None = None
    card_hash: str | None = None
    delta_headroom: float | None = None
    key_fingerprint: str | None = None
    image_id: str = APPROVED_IMAGE_ID
    limits: dict | None = field(default=None, hash=False)
    template_version: str | None = None
    # §4.6: only with the predict headroom rule, the template version of the same templates without the rule's two
    # texts (``base_template_version``), which the experiment key holds in place of ``template_version``; else None,
    # left out of spec.json
    base_template_version: str | None = None
    science_hash: str | None = None
    host_packages: dict | None = field(default=None, hash=False)
    prereg_version: str | None = None  # null: pre-PREREG

    @property
    def loop_id(self) -> str:
        return (f"{self.namespace}-{self.instance_id}-d{self.draw}-n{self.n_val}-{self.arm}-{self.disclosure}"
                f"-K{self.K}-{self.proposer.label}")

    @property
    def counting(self) -> str:
        """The counting index: ``"a"`` (attempts) when failures count toward K, else ``"t"`` (valid proposals)."""
        return "a" if self.failures_count_toward_K else "t"

    def design_factors(self) -> dict:
        """What analysis joins on (never the loop id string, §5.9)."""
        p = self.proposer
        return {"namespace": self.namespace, "instance_id": self.instance_id, "draw": self.draw, "n_val": self.n_val,
                "arm": self.arm, "disclosure": self.disclosure, "K": self.K, "proposer_kind": p.kind,
                "provider": p.provider, "model": p.model, "reasoning_effort": p.reasoning_effort, "tier": p.tier,
                "max_tokens": p.max_tokens, "proposer_params": p.params}

    def is_pinned(self) -> bool:
        """Every prepare-time field is filled (``prereg_version`` may stay null before PREREG), and
        ``base_template_version`` exactly when the predict headroom rule is set (§4.6)."""
        if (self.base_template_version is None) != (self.accept_predict_headroom is None):
            return False
        return all(getattr(self, k) is not None for k in PINNED if k not in ("prereg_version", *OPTIONAL_PINNED))

    def not_implemented(self) -> list[str]:
        """Choice values this harness version refuses to run (``NOT_IMPLEMENTED``), and the predict headroom rule
        (§4.6) on a host-evaluated control (its predicts run in a host worker under a per-row limit without the
        container's overhead, not in the predict container the rule was decided for; the researcher's decision of
        2026-10-09 keeps the controls' host evaluation unchanged and joins them with the loops under the rule through
        the experiment key instead). The rule runs under full and prefix scoring alike: under prefix scoring stage A
        and a would-be-accepted proposal's stage-B completion decide (the researcher's decision of 2026-10-12, option
        a; until then the rule was refused there)."""
        out = [f"{k}={getattr(self, k)!r}" for k, bad in NOT_IMPLEMENTED.items() if getattr(self, k) in bad]
        if self.accept_predict_headroom is not None and self.proposer.eval_mode == "host":
            out.append(f"accept_predict_headroom={self.accept_predict_headroom!r} on a host-evaluated control")
        if is_gated(self.arm) and (self.proposer.kind not in GATED_PROPOSER_KINDS or
                                   self.proposer.eval_mode != "sandbox"):
            out.append(f"arm={self.arm!r} for a {self.proposer.kind} proposer evaluated on the {self.proposer.eval_mode}"
                       f" (the gate refits in the sandbox)")
        return out

    def to_json(self) -> dict:
        """spec.json (tuples become lists). An optional setting, pinned field or machine field that is null
        (``OPTIONAL_SETTINGS``, ``OPTIONAL_PINNED``, ``MACHINE_FIELDS``) is left out, so a spec without it is byte for
        byte the spec written before it existed."""
        out = json.loads(json.dumps(asdict(self)))
        for k in (*OPTIONAL_SETTINGS, *OPTIONAL_PINNED, *MACHINE_FIELDS):
            if out.get(k) is None:
                out.pop(k, None)
        return out

    @classmethod
    def from_json(cls, obj: dict) -> "LoopSpec":
        o = dict(obj)
        o["proposer"] = ProposerSpec.from_json(o["proposer"])
        return cls(**o)


def pin(spec: LoopSpec, **values) -> LoopSpec:
    """Fill the fields fixed at prepare time; nothing else may change this way."""
    bad = sorted(set(values) - set(PINNED))
    if bad:
        raise ConfigError(f"only {PINNED} can be pinned, not {bad}")
    return replace(spec, **values)


def spec_differences(stored: dict, current: LoopSpec) -> list[str]:
    now = current.to_json()
    return sorted(k for k in set(stored) | set(now) if stored.get(k, "<absent>") != now.get(k, "<absent>"))


def check_resume(stored: dict, current: LoopSpec) -> None:
    diff = spec_differences(stored, current)
    if diff:
        raise SpecMismatch(f"{current.loop_id}: the saved spec differs in {diff}; refusing to resume")


def host_package_versions() -> dict[str, str | None]:
    """The installed versions of ``HOST_PACKAGES`` (None if not installed) and of Python (``"python"``), for
    ``LoopSpec.host_packages``."""
    from importlib import metadata

    out: dict[str, str | None] = {"python": platform.python_version()}
    for name in HOST_PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def base_template_version(accept_predict_headroom: float | None,
                          machine_time_factor: float | None = None) -> str | None:
    """What a spec pins as ``base_template_version`` (§4.6): None without the predict headroom rule; with it, the
    template version the same spec without the rule pins (``prompt.spec_template_version(None, factor)``, the hash of
    the same templates without the rule's two texts, on the same machine). The spec's own ``template_version`` stays
    the one its prompts have."""
    return None if accept_predict_headroom is None else prompt.spec_template_version(None, machine_time_factor)


def experiment_key(spec: LoopSpec) -> dict:
    """What every analysis join across runs keys on (§5.9), never the loop id string: every LoopSpec field except
    ``KEY_EXCLUDED``, and every proposer field except ``PROPOSER_KEY_EXCLUDED``. Needs a pinned template version.

    A spec with the predict headroom rule (§4.6) is keyed under its ``base_template_version`` in place of its
    ``template_version`` (the researcher's decision of 2026-10-09: the rule's prompt line does not split a cell), so
    its key is the key of the same spec without the rule; a spec without the rule is keyed as before 2026-10-09.

    A spec for a machine other than the N100 holds ``machine`` and ``machine_time_factor`` in its key (and its scaled
    predict_time and cv_seconds, and its scaled template version), so it never shares a cell with an N100 loop; an
    N100 spec has neither field and is keyed as before machine profiles existed."""
    if spec.template_version is None:
        raise ConfigError(f"{spec.loop_id}: the experiment key needs the pinned template_version")
    if (spec.machine is None) != (spec.machine_time_factor is None) or spec.machine == machines.REFERENCE:
        raise ConfigError(f"{spec.loop_id}: machine and machine_time_factor are set together, and only for a machine "
                          f"other than the reference ({machines.REFERENCE}), not {spec.machine!r} with "
                          f"{spec.machine_time_factor!r}")
    if (spec.base_template_version is None) != (spec.accept_predict_headroom is None):
        raise ConfigError(f"{spec.loop_id}: base_template_version is pinned exactly when accept_predict_headroom is "
                          f"set (§4.6), not {spec.base_template_version!r} with {spec.accept_predict_headroom!r}")
    key = {k: v for k, v in spec.to_json().items() if k not in KEY_EXCLUDED}
    if spec.base_template_version is not None:
        key["template_version"] = spec.base_template_version
    key["proposer"] = {k: v for k, v in key["proposer"].items() if k not in PROPOSER_KEY_EXCLUDED}
    return key


def experiment_key_id(spec: LoopSpec) -> str:
    """sha256 of the canonical JSON of ``experiment_key``: one string per cell for joins."""
    return hashlib.sha256(json.dumps(experiment_key(spec), sort_keys=True, separators=(",", ":"))
                          .encode()).hexdigest()


# run configs --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RunConfig:
    milestone: str
    loops_in_flight: int
    max_usd: float | None
    run_inputs: tuple[str, ...]  # files the run reads (the git-state rule treats any change to them as dirty)
    experiments: tuple[str, ...]
    loops: tuple[LoopSpec, ...]
    sha256: str | None = None
    path: str | None = None
    machine: str = machines.REFERENCE  # the machine profile the run is for (the runner refuses another host)

    def loop_ids(self) -> list[str]:
        return [s.loop_id for s in self.loops]

    def proposers(self) -> dict[str, ProposerSpec]:
        return {s.proposer.label: s.proposer for s in self.loops}

    def has_paid_calls(self) -> bool:
        return any(s.proposer.kind == "llm" for s in self.loops)

    def has_real_data(self) -> bool:
        """Bottomless-real loops (a real namespace); a config never mixes them with SCM loops (``parse_config``)."""
        return any(is_real_namespace(s.namespace) for s in self.loops)

    def select(self, only: Iterable[str] | None = None) -> list[LoopSpec]:
        """The loops named by ``--only`` / ``--only-file`` (all if None); unknown ids are refused."""
        if only is None:
            return list(self.loops)
        want = list(dict.fromkeys(only))
        by_id = {s.loop_id: s for s in self.loops}
        unknown = [i for i in want if i not in by_id]
        if unknown:
            raise ConfigError(f"not loops of this config: {unknown}")
        return [by_id[i] for i in want]


def read_selection(path: Path) -> list[str]:
    """A stage selection file (UTF-8, a byte-order mark allowed): one loop id per line; blank lines and lines
    starting with '#' are skipped."""
    try:
        lines = Path(path).read_bytes().decode("utf-8-sig").splitlines()
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path}: not UTF-8 ({e.reason}); save it as UTF-8") from None
    return [x.strip() for x in lines if x.strip() and not x.strip().startswith("#")]


def _as_list(v, name: str) -> list:
    out = v if isinstance(v, list) else [v]
    if not out:
        raise ConfigError(f"{name} is empty")
    return out


def _int(v, name: str, lo: int | None = None) -> int:
    if not isinstance(v, int) or isinstance(v, bool) or (lo is not None and v < lo):
        raise ConfigError(f"{name} must be an integer{f' >= {lo}' if lo is not None else ''}, not {v!r}")
    return v


def _num(v, name: str, lo: float = 0.0, strict: bool = False) -> float:
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < lo or (strict and v <= lo):
        raise ConfigError(f"{name} must be a finite number {'>' if strict else '>='} {lo}, not {v!r}")
    return float(v)


def _subdict(v, default: dict, name: str) -> dict:
    if not isinstance(v, dict):
        raise ConfigError(f"{name} must be an object")
    unknown = sorted(set(v) - set(default))
    if unknown:
        raise ConfigError(f"{name}: unknown keys {unknown}")
    return {**default, **v}


def _settings(g: dict) -> dict:
    """Validated settings of one group (everything but the grid), with defaults filled in."""
    s = {k: copy.deepcopy(g[k]) if k in g else copy.deepcopy(v) for k, v in DEFAULTS.items()}
    for k, allowed in CHOICES.items():
        if s[k] not in allowed:
            raise ConfigError(f"{k} must be one of {allowed}, not {s[k]!r}")
    for k in ("failures_count_toward_K", "truncated_reply_valid", "epilogue"):
        if not isinstance(s[k], bool):
            raise ConfigError(f"{k} must be true or false")
    pt = _subdict(s["predict_time"], DEFAULTS["predict_time"], "predict_time")
    s["predict_time"] = {k: _num(v, f"predict_time.{k}", strict=k == "per_million_rows_s") for k, v in pt.items()}
    pu = _subdict(s["purity"], DEFAULTS["purity"], "purity")
    if not isinstance(pu["accepted"], bool) or pu["on_fail"] not in ("fail", "flag"):
        raise ConfigError("purity.accepted must be true or false and purity.on_fail 'fail' or 'flag'")
    if not 0.0 <= _num(pu["sample_rate"], "purity.sample_rate") <= 1.0:
        raise ConfigError("purity.sample_rate must be in [0, 1]")
    pu.update(sample_rate=float(pu["sample_rate"]), rows=_int(pu["rows"], "purity.rows", 1),
              tol=_num(pu["tol"], "purity.tol", strict=True), chunk_rows=_int(pu["chunk_rows"], "purity.chunk_rows", 1))
    s["purity"] = pu
    hw = _subdict(s["history_window"], DEFAULTS["history_window"], "history_window")
    s["history_window"] = {k: _int(v, f"history_window.{k}", 0) for k, v in hw.items()}
    if s["history_window"]["valid"] < 1:
        raise ConfigError("history_window.valid must be at least 1")
    fs = s["full_scoring"]
    if not isinstance(fs, dict) or "default" not in fs or set(fs) - {*ALL_ARMS, "controls", "default"} or \
            any(v not in FULL_SCORING for v in fs.values()):
        raise ConfigError(f"full_scoring maps arms, 'controls' or 'default' to one of {FULL_SCORING}, "
                          f"with a 'default'")
    s["f3_eta_mult"] = _num(s["f3_eta_mult"], "f3_eta_mult", strict=True)
    s["cv_seconds"] = _num(s["cv_seconds"], "cv_seconds", strict=True)
    if s["accept_predict_headroom"] is not None:  # §4.6: a share of the time limit, strictly between 0 and 1
        h = _num(s["accept_predict_headroom"], "accept_predict_headroom", strict=True)
        if not h < 1.0:
            raise ConfigError(f"accept_predict_headroom must be null or a share of the time limit below 1, not {h!r}")
        pct = prompt.headroom_percent(h)  # what the prompt shows: at most HEADROOM_MAX_DECIMALS decimals
        if len(pct.partition(".")[2]) > HEADROOM_MAX_DECIMALS:
            raise ConfigError(f"accept_predict_headroom must be a share whose percentage has at most "
                              f"{HEADROOM_MAX_DECIMALS} decimals (0.8 is 80%), not {h!r} ({pct}%)")
        s["accept_predict_headroom"] = h
    for k, lo in (("prefix_rows", 1), ("shadow_R", 0), ("feedback_digits", 1), ("code_max_bytes", 1)):
        _int(s[k], k, lo)
    if s["feedback_digits"] > MAX_FEEDBACK_DIGITS:
        raise ConfigError(f"feedback_digits is at most {MAX_FEEDBACK_DIGITS} (a float64 has no more)")
    if s["prefix_rows"] > PRIVATE_ROWS:
        raise ConfigError(f"prefix_rows cannot exceed the {PRIVATE_ROWS} private rows")
    if s["max_attempts"] is not None:
        _int(s["max_attempts"], "max_attempts", 1)
        if s["max_attempts"] >= MAX_COUNT:
            raise ConfigError(f"max_attempts must be below {MAX_COUNT}")
    bound = prompt.max_prompt_bytes(s["code_max_bytes"], s["history_window"], s["feedback_digits"])
    if bound > prompt.PROMPT_MAX_BYTES:  # §3.2: the prompt cap holds by construction
        raise ConfigError(f"code_max_bytes and history_window allow a prompt of {bound} bytes, above the "
                          f"{prompt.PROMPT_MAX_BYTES}-byte cap")
    return s


def _machine_settings(s: dict, mfields: dict, where: str) -> dict:
    """A group's settings on the run's machine: on the reference, ``s`` itself (unchanged); on another machine, the
    predict time rule and the CV seconds scaled by its factor (``machines``), refused if a scaled rate rounds to
    nothing or the prompt's scaled figures would make the speed line false (``prompt.check_figures``)."""
    f = mfields["machine_time_factor"]
    if f is None:
        return s
    out = {**s, "predict_time": machines.scale_predict_time(s["predict_time"], f),
           "cv_seconds": machines.scale_seconds(s["cv_seconds"], f)}
    if not out["predict_time"]["per_million_rows_s"] > 0 or not out["cv_seconds"] > 0:
        raise ConfigError(f"{where}: on machine {mfields['machine']!r} (factor {f}) a scaled limit rounds to 0 s: "
                          f"{out['predict_time']}, cv_seconds {out['cv_seconds']}")
    try:
        prompt.check_figures({"pred_budget": prompt.budget_figure(out["predict_time"]), "speed": prompt.speed_figure(f)})
    except ValueError as e:
        raise ConfigError(f"{where}: on machine {mfields['machine']!r}: {e}") from None
    return out


def _group_loops(g: dict, gi: int, mfields: dict | None = None) -> list[LoopSpec]:
    where = f"group {gi} ({g.get('experiment')!r})"
    mfields = mfields if mfields is not None else machines.spec_fields(None)
    exp = g.get("experiment")
    if not isinstance(exp, str) or not ID_RE.match(exp):
        raise ConfigError(f"{where}: experiment must be a lowercase id such as 'm1-pilot'")
    ns = g.get("namespace")
    real = ns in REAL_NAMESPACES
    if ns not in NAMESPACES and not real:
        raise ConfigError(f"{where}: namespace must be one of {NAMESPACES + REAL_NAMESPACES}, not {ns!r}")
    instances = _as_list(g.get("instances"), "instances")
    if not all(isinstance(i, str) and ID_RE.match(i) for i in instances):
        raise ConfigError(f"{where}: instance ids must be lowercase ids such as 'pool-000'")
    n_draws, val_sizes = N_DRAWS, VAL_SIZES
    if real:
        from . import realdata

        n_draws, val_sizes = realdata.N_DRAWS, realdata.VAL_SIZES
        unknown = [i for i in instances if i not in realdata.INSTANCE_IDS]
        if unknown:
            raise ConfigError(f"{where}: {unknown} are not pinned real datasets; namespace {ns!r} takes "
                              f"{sorted(realdata.INSTANCE_IDS)}")
    draw_list = [_int(d, "draws", 0) for d in _as_list(g.get("draws"), "draws")]
    if any(d >= n_draws[ns] for d in draw_list):
        raise ConfigError(f"{where}: namespace {ns!r} has draws 0-{n_draws[ns] - 1}")
    ns_val = [_int(n, "n_val") for n in _as_list(g.get("n_val"), "n_val")]
    if any(n not in val_sizes for n in ns_val):
        raise ConfigError(f"{where}: n_val must be in {val_sizes}")
    arms = _as_list(g.get("arms"), "arms")
    if any(a not in ALL_ARMS for a in arms):
        raise ConfigError(f"{where}: arms must be in {ALL_ARMS}")
    discl = _as_list(g.get("disclosure", "D1"), "disclosure")
    if any(x not in DISCLOSURES for x in discl):
        raise ConfigError(f"{where}: disclosure must be in {DISCLOSURES}")
    Ks = [_int(k, "K", 1) for k in _as_list(g.get("K"), "K")]
    if any(K >= MAX_COUNT for K in Ks):
        raise ConfigError(f"{where}: K must be below {MAX_COUNT}")
    if ("proposer" in g) == ("proposers" in g):
        raise ConfigError(f"{where}: give exactly one of 'proposer' or 'proposers'")
    props = [ProposerSpec.from_json(p) for p in _as_list(g.get("proposer") or g.get("proposers"), "proposers")]
    gated = [a for a in arms if is_gated(a)]
    bad = sorted({p.label for p in props if p.kind not in GATED_PROPOSER_KINDS or p.eval_mode != "sandbox"})
    if gated and bad:  # GATED_PROPOSER_KINDS' comment
        raise ConfigError(f"{where}: the gated arms {gated} run {GATED_PROPOSER_KINDS} proposers in the sandbox, not "
                          f"{bad}")
    s = _machine_settings(_settings(g), mfields, where)
    if s["shadow_R"] * max(ns_val) > PRIVATE_ROWS:
        raise ConfigError(f"{where}: shadow_R x n = {s['shadow_R'] * max(ns_val)} exceeds the private rows")
    if real:  # REAL_PROPOSER_KINDS' comment
        if s["shadow_R"] != 0:
            raise ConfigError(f"{where}: namespace {ns!r} needs shadow_R 0 (real data have no shadow sets), not "
                              f"{s['shadow_R']}")
        if "D2" in discl:
            raise ConfigError(f"{where}: D2 describes an SCM; namespace {ns!r} takes {DISCLOSURES[:2]}")
        bad = sorted({p.kind for p in props} - set(REAL_PROPOSER_KINDS))
        if bad:
            raise ConfigError(f"{where}: namespace {ns!r} runs {REAL_PROPOSER_KINDS} proposers, not {bad}")
    shared = {k: v for k, v in s.items() if k not in ("full_scoring", "max_attempts")}
    out = []
    for iid, d, n, arm, disc, K, p in itertools.product(instances, draw_list, ns_val, arms, discl, Ks, props):
        ma = s["max_attempts"] if s["max_attempts"] is not None else math.ceil(MAX_ATTEMPTS_FACTOR * K)
        if ma < K:
            raise ConfigError(f"{where}: max_attempts {ma} is below K = {K}")
        out.append(LoopSpec(experiment=exp, namespace=ns, instance_id=iid, draw=d, n_val=n, arm=arm, disclosure=disc,
                            K=K, proposer=p, max_attempts=ma,
                            full_scoring=resolve_full_scoring(s["full_scoring"], arm, p.kind),
                            **copy.deepcopy(shared), **mfields))
    return out


def resolve_full_scoring(fs: dict, arm: str, proposer_kind: str) -> str:
    """Controls are prefix-scored (§6, §3.1 step 6): they read 'controls', else 'default', never an arm's entry
    (``{"F1": "all"}`` is the LLM's per-edit rule, definition 10). Other proposers read their arm, else 'default'; a
    gated arm reads its own entry, else F1's (``GATED_FULL_SCORING_FALLBACK``), else 'default'."""
    if proposer_kind in CONTROL_KINDS:
        return fs.get("controls", fs["default"])
    if is_gated(arm) and arm not in fs:
        return fs.get(GATED_FULL_SCORING_FALLBACK, fs["default"])
    return fs.get(arm, fs["default"])


def parse_config(obj: dict, sha256: str | None = None, path: str | None = None) -> RunConfig:
    if not isinstance(obj, dict):
        raise ConfigError("a run config is a JSON object")
    allowed = set(RUN_KEYS) | set(GRID_KEYS) | set(DEFAULTS)
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise ConfigError(f"unknown keys {unknown}")
    shared = {k: v for k, v in obj.items() if k not in RUN_KEYS}
    groups = obj.get("groups")
    if groups is None:
        merged = [shared]
    else:
        if not isinstance(groups, list) or not groups:
            raise ConfigError("groups must be a non-empty list")
        merged = []
        for gi, g in enumerate(groups):
            if not isinstance(g, dict):
                raise ConfigError(f"group {gi} must be an object")
            bad = sorted(set(g) - set(GRID_KEYS) - set(DEFAULTS) - {"comment"})
            if bad:
                raise ConfigError(f"group {gi}: keys {bad} are unknown or run-level")
            m = {**shared, **{k: v for k, v in g.items() if k != "comment"}}
            for k in DICT_SETTINGS:  # a group's partial object keeps the top level's other values
                if isinstance(shared.get(k), dict) and isinstance(g.get(k), dict):
                    m[k] = {**shared[k], **g[k]}
            if "proposer" in g:
                m.pop("proposers", None)
            if "proposers" in g:
                m.pop("proposer", None)
            merged.append(m)
    machine = obj.get("machine", machines.REFERENCE)
    if not isinstance(machine, str) or machine not in machines.PROFILES:
        raise ConfigError(f"machine must be one of {sorted(machines.PROFILES)}, not {machine!r}")
    mfields = machines.spec_fields(machine)
    loops = [spec for gi, g in enumerate(merged) for spec in _group_loops(g, gi, mfields)]
    seen: dict[str, LoopSpec] = {}
    labels: dict[str, ProposerSpec] = {}
    for spec in loops:
        if spec.loop_id in seen:
            raise ConfigError(f"loop {spec.loop_id} appears twice")
        seen[spec.loop_id] = spec
        prev = labels.setdefault(spec.proposer.label, spec.proposer)
        if prev != spec.proposer:
            raise ConfigError(f"two different proposer specs share the label {spec.proposer.label!r}")
    milestone = obj.get("milestone", "M1")
    if not isinstance(milestone, str) or not re.match(r"^M\d$", milestone):
        raise ConfigError(f"milestone must look like 'M1', not {milestone!r}")
    lif = _int(obj.get("loops_in_flight", 6), "loops_in_flight", 1)
    if lif > MAX_LOOPS_IN_FLIGHT:
        raise ConfigError(f"loops_in_flight is at most {MAX_LOOPS_IN_FLIGHT}")
    max_usd = obj.get("max_usd")
    if max_usd is not None:
        max_usd = _num(max_usd, "max_usd")
    if max_usd is None and any(s.proposer.kind == "llm" for s in loops):
        raise ConfigError("a config with an llm proposer must set max_usd")
    inputs = obj.get("run_inputs", [])
    if not isinstance(inputs, list) or not all(isinstance(x, str) and x for x in inputs):
        raise ConfigError("run_inputs must be a list of paths")
    real = {is_real_namespace(s.namespace) for s in loops}
    if real == {True, False}:
        raise ConfigError(f"a run config names SCM namespaces {NAMESPACES} or real-data ones {REAL_NAMESPACES}, not "
                          f"both")
    delta_csv = _real_delta_csv() if real == {True} else DELTA_FLOOR_CSV.relative_to(REPO_ROOT).as_posix()
    run_inputs = tuple(dict.fromkeys([delta_csv, *inputs]))
    return RunConfig(milestone=milestone, loops_in_flight=lif, max_usd=max_usd, run_inputs=run_inputs,
                     experiments=tuple(dict.fromkeys(s.experiment for s in loops)), loops=tuple(loops),
                     sha256=sha256, path=path, machine=machine)


def _real_delta_csv() -> str:
    """A real-data run's δ input: the frozen headroom terms (``real.delta.DELTA_REAL_CSV``), in place of the SCM floor."""
    from real.delta import DELTA_REAL_CSV

    if DELTA_REAL_CSV is None:
        raise ConfigError("the real-data headroom terms are not frozen (real.delta.DELTA_REAL_CSV is None)")
    return Path(DELTA_REAL_CSV).relative_to(REPO_ROOT).as_posix()


def load_config(path: Path) -> RunConfig:
    raw = Path(path).read_bytes()
    try:
        obj = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, ValueError) as e:
        raise ConfigError(f"{path}: not valid JSON ({e})") from None
    return parse_config(obj, hashlib.sha256(raw).hexdigest(), str(path))


# code hashes (§8.2) -------------------------------------------------------------------------------------------
def _harness(*names: str) -> tuple[str, ...]:
    return tuple(f"harness/{n}.py" for n in names)


# §8.2's list: everything that decides what a prompt contains, what is scored or what is accepted, including the
# loop's sequencing (loop.py decides what is scored when: full or prefix, completion, purity, the counting index),
# the starter's train.py text (starter.STARTER) and its host twin (references.starters), and the code behind every
# named stream and every sampled row (seeds, scm, components). The llm kind adds the wire format of its requests and
# replies (llm_wire: what the model is sent and what is read back; step-3 decision B2); the registry and prices stay
# infra (providers). One prompt input is not listed: the package line's versions, which prompt.py reads from
# harness/sandbox-requirements.txt. Its rendered text is hashed into prompt.TEMPLATE_VERSION, which the spec pins
# (resume requires equality) and the experiment key holds, and the file is in REDTEAM_FILES (2026-10-06).
SCIENCE_FILES = _harness("prompt", "extract", "rules", "loopscore", "streams", "evaluator", "cvwrap", "starter",
                         "seeds", "sandbox", "entry", "proposer", "loop") + tuple(
    f"bottomless/{n}.py" for n in ("draws", "risk", "seeds", "scm", "components", "references"))
# C3's space is bottomless.tuning._lightgbm (imported, step 5), so tuning.py is in C3's science hash too (reading a
# file into a hash changes nothing in ref-hpo's own code hash)
PROPOSER_FILES = {"llm": ("harness/llm_wire.py",), "scripted": (), "c2": ("controls/c2.py", "controls/c2_proposer.py"),
                  "c3-random": ("controls/c3.py", "bottomless/tuning.py"),
                  "c3-tpe": ("controls/c3.py", "bottomless/tuning.py"), "c5": ("controls/c5.py",)}
SCRIPTED_FIXTURES = "harness/fixtures/fake_replies"  # every file in it is part of the scripted kind's science hash
# controls/sandbox_check.py: the end-of-loop sandbox check of control incumbents (§6), reported, never scored
INFRA_FILES = _harness("runner", "budget", "records", "slots", "config", "gitstate", "llm", "providers",
                       "mounts", "machines") + ("controls/sandbox_check.py",)
# machines: the machine profiles (time factor, slots, identity); every value they decide for a loop is pinned in its
# spec (machine, factor, predict_time, cv_seconds, limits, template version), so a change to one is a SpecMismatch
# mounts: where every mounted folder lives and how it is named (B2), which decides what a container can read of its
# host paths (the mount_paths probe)
# gated: the online gated arms' gate step (PREREG §7.5), which decides what its containers of LLM code get (the code,
# the training rows, the stream stage, the limits, the artifact folder)
REDTEAM_FILES = _harness("sandbox", "entry", "evaluator", "cvwrap", "streams", "extract", "prompt", "loop", "rules",
                         "records", "mounts", "gated") + ("harness/redteam/attacks.py", "harness/redteam/run.py",
                                                          "harness/Dockerfile", "harness/sandbox-requirements.txt")
# Bottomless-real (PREREG §5.11): what decides a real loop's rows and scores beyond the SCIENCE_FILES: its data source
# (harness/realdata.py) and the real-data code it reads (the pinned datasets and their parser, the target rule, dedup
# and draws, the missing-value fill and the frozen headroom terms' loader). Only a real-namespace loop's science hash
# holds them (``science_files``), so no SCM loop's hash reads them
REAL_SCIENCE_FILES = ("harness/realdata.py", "real/__init__.py", "real/datasets.py", "real/download.py",
                      "real/draws.py", "real/reference.py", "real/delta.py")
# M3's online gated arms (PREREG §7.5): what decides a gated loop's acceptance beyond the SCIENCE_FILES: the loop's gate
# step (harness/gated.py) and the frozen gate code it calls unchanged (gates/replay.py's settings and decision
# functions; gates/common.py's bounds, unit evaluation, limits, seeds and jobs; gates/__init__.py, which both import).
# Only a gated arm's science hash holds them (``science_files(..., gated=True)``), so no other loop's hash reads them;
# gates/ itself stays frozen by its tree hash
GATED_SCIENCE_FILES = ("harness/gated.py", "gates/__init__.py", "gates/common.py", "gates/replay.py")


def code_manifest(files: Iterable[str], repo: Path = REPO_ROOT) -> dict[str, str | None]:
    """sha256 of each listed file, None for a file that does not exist (yet)."""
    out = {}
    for rel in sorted(set(files)):
        p = Path(repo) / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
    return out


def files_hash(files: Iterable[str], repo: Path = REPO_ROOT) -> str:
    """One sha256 over the listed paths and their contents. A missing file is listed with a marker, so the hash
    changes once it appears."""
    h = hashlib.sha256()
    for rel, digest in code_manifest(files, repo).items():
        h.update(f"{rel}\0{digest or 'missing'}\n".encode())
    return h.hexdigest()


def science_files(proposer_kind: str, repo: Path = REPO_ROOT, namespace: str | None = None,
                  gated: bool = False) -> tuple[str, ...]:
    """The files of ``proposer_kind``'s science hash; a real-data namespace adds ``REAL_SCIENCE_FILES`` (an SCM
    namespace, or none, adds nothing), and a gated arm (``gated``) ``GATED_SCIENCE_FILES``."""
    if proposer_kind not in PROPOSER_FILES:
        raise ConfigError(f"proposer kind must be one of {tuple(PROPOSER_FILES)}, not {proposer_kind!r}")
    extra = PROPOSER_FILES[proposer_kind]
    if proposer_kind == "scripted":  # the scripted proposer's replies are its fixture files
        folder = Path(repo) / SCRIPTED_FIXTURES
        extra = tuple(sorted(p.relative_to(repo).as_posix() for p in folder.iterdir() if p.is_file())) \
            if folder.is_dir() else (SCRIPTED_FIXTURES,)
    if namespace is not None and is_real_namespace(namespace):
        extra = extra + REAL_SCIENCE_FILES
    if gated:
        extra = extra + GATED_SCIENCE_FILES
    return SCIENCE_FILES + extra


def science_hash(proposer_kind: str, repo: Path = REPO_ROOT, namespace: str | None = None,
                 gated: bool = False) -> str:
    """In the spec; resume requires equality. Everything that decides a prompt, a score or an acceptance, except the
    package line's versions (in ``template_version`` instead; see ``SCIENCE_FILES``). ``namespace``: the loop's; a
    real-data one adds the real-data files (``REAL_SCIENCE_FILES``), an SCM one leaves the hash as it is without it.
    ``gated``: the loop's arm is a gated one (``rules.is_gated``), which adds the gate code (``GATED_SCIENCE_FILES``)."""
    return files_hash(science_files(proposer_kind, repo, namespace, gated), repo)


def science_key(proposer_kind: str, arm: str | None = None) -> str:
    """What a run's records name a science hash by (meta.json, sessions.jsonl): the proposer kind, and for a gated
    arm the kind with "+gated" (that hash also holds ``GATED_SCIENCE_FILES``), so a run's records never give one kind
    two hashes. Every run without a gated arm names its hashes exactly as before."""
    return f"{proposer_kind}+gated" if arm is not None and is_gated(arm) else proposer_kind


def key_science_hash(key: str, repo: Path = REPO_ROOT, namespace: str | None = None) -> str:
    """``science_hash`` of a ``science_key``."""
    kind, plus, rest = key.partition("+")
    if plus and rest != "gated":
        raise ConfigError(f"a science key is a proposer kind, or one with '+gated', not {key!r}")
    return science_hash(kind, repo, namespace, gated=bool(plus))


def draw_cache_hash(repo: Path = REPO_ROOT) -> str:
    """The proposer-independent part of the science hash: keys the per-draw caches that every proposer of a draw
    shares (the starter cache, §5.3), which a per-proposer science hash would split."""
    return files_hash(SCIENCE_FILES, repo)


def infra_hash(repo: Path = REPO_ROOT) -> str:
    """Recorded per session, not in the spec, so an operational fix leaves loops resumable."""
    return files_hash(INFRA_FILES, repo)


def redteam_hash(repo: Path = REPO_ROOT) -> str:
    """The paid-run gate: any change to these files needs a new red-team run."""
    return files_hash(REDTEAM_FILES, repo)
