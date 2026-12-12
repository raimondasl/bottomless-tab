"""Everything a prompt can contain (design §3.2, §3.4, §9.1 items 4-5): templates D1/D0/D2, arm and failure
sentences, the contract and environment block, the training-data summary, the history window, the text shown for
every attempt (``shown_text``: the stderr filter and fencing), the leak screen and the byte caps.

The red-team gate covers this one module. The template strings are hashed into ``TEMPLATE_VERSION``, recorded in
every spec. Numbers go through ``rules.fmt`` (exactly ``feedback_digits`` significant digits, trailing zeros kept).
The package line names the versions pinned in ``harness/sandbox-requirements.txt`` (the sandbox image is built from
it), read at import; its rendered text is hashed too, so a version change is a new template version. The speed
line (``SPEED_LINE``, researcher's decision 2026-10-08) is the ENVIRONMENT block's bullet after the time-and-size
bullet, the proposer diagnostic's speed line verbatim. The predict headroom rule (§4.6, researcher's decision
2026-10-09) adds one fixed bullet after it (``HEADROOM_LINE``) and one fixed outcome text (``BLOCKED_TEXT``), both
only for a spec that sets ``accept_predict_headroom``; such a spec pins ``HEADROOM_TEMPLATE_VERSION``, every other
spec ``TEMPLATE_VERSION`` as before (``spec_template_version``). A spec for a machine other than the N100 (its
``machine_time_factor`` set; ``harness/machines.py``, docs/h285-support-design.md) shows its own scaled limits and the
speed line's figure scaled (``SCALED_SPEED_LINE``), all by one figure rule (``machine_figure``), and pins the scaled
template versions; a spec without the factor renders exactly as before, so its template version is unchanged.

A prompt is a pure function of the loop's spec, the training rows and the committed records (each record's
``summary`` and ``shown_text``, the incumbent's scores and code), so a resumed loop rebuilds it byte-identically.
Nothing a predict container wrote, and no timing field, ever reaches a prompt: a predict-stage failure is shown by
its kind text only.

``shown_text`` of a committed record is ``{"line": "#a | summary | RESULT", "details": block or None}``: exactly the
window line and the failure-details block later prompts show for that attempt.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from pathlib import Path

import numpy as np

from bottomless.seeds import REPO_ROOT

from . import rules

PROMPT_MAX_BYTES = 72_500  # §3.2: bounds the budget guard (§7.3); holds by construction (``max_prompt_bytes``)
SYSTEM_MAX_BYTES = 8_000
SUMMARY_MAX_CHARS, SUMMARY_MAX_BYTES = 100, 200
LINE_MAX_BYTES = 300
DETAILS_MAX_BYTES = 1_500  # one failure-details block, its label included
ATTEMPT_DIGITS = 7  # attempt indices, K and the budget count are below 10^7 (config refuses more)
STARTER_SUMMARY = "starting model: standardised logistic regression"
NO_SUMMARY = "(no summary)"
TEXT_WIDTH = 106  # the templates' prose lines are wrapped by hand at most this wide; the package line is filled to it

# The package line (researcher's decision 2026-10-06): the allowlist (sandbox-requirements.in) in its order, each
# package with the version the requirements file pins, shown as (pin name, text)
REQUIREMENTS = REPO_ROOT / "harness" / "sandbox-requirements.txt"
PACKAGES_LEAD = "- Installed packages (nothing else is available, and nothing can be installed):"
PACKAGES_SHOWN = (("numpy", "numpy {}"), ("scipy", "scipy {}"), ("scikit-learn", "scikit-learn {}"),
                  ("pandas", "pandas {}"), ("lightgbm", "lightgbm {}"), ("xgboost-cpu", "xgboost {} (CPU)"))

SYSTEM_TEMPLATE = """\
You are improving a machine-learning model for a tabular classification task.

TASK
- Predict the class (one of {k} classes, labelled 0 to {k_max}) from {p} numeric features.
- The metric is log-loss (lower is better). Accuracy is also recorded.
- You will make up to K = {K} proposals. Each proposal is one complete train.py. The harness trains it on
  the training data and evaluates it on a validation set of n = {n_val} rows.
- {arm_sentence}
- {failure_sentence}
- fit receives an integer seed. Use it for all randomness (for example random_state=seed), so that running
  a proposal again gives the same model.
{d2_block}
CONTRACT
train.py must define two functions:
    def fit(X, y, seed):            # X: float64 array [rows, {p}]; y: int64 labels 0..{k_max}; returns a model
    def predict_proba(model, X):    # returns an array [len(X), {k}] of class probabilities; rows sum to 1
- fit's model is pickled and loaded in a separate process that runs predict_proba. {pickle_sentence}
- predict_proba must compute each row's probabilities from that row alone. It is called on chunks of rows
  in an arbitrary order and chunk size; output that depends on the other rows in the call is an error.
- train.py is the only file you can change, and it must be self-contained, at most {code_max_bytes} bytes.

ENVIRONMENT
- Python 3.12 on Linux, 1 CPU core, 3 GB of memory, no network, no access to files other than the data
  the harness passes to your functions.
{packages_line}
- fit has {train_seconds} seconds in total. predict_proba must be fast: about {pred_budget} seconds per
  20,000 rows, everything included. The pickled model may be at most 256 MB.
{speed_line}
- A proposal that exceeds a limit, raises an error or returns invalid probabilities fails and is not
  accepted.

{data_summary}

REPLY FORMAT
First line: SUMMARY: <one line of at most 100 characters saying what this proposal changes>
Then exactly one ```python code block containing the complete new train.py. Nothing else is needed."""

# The speed line (researcher's decision 2026-10-08): the proposer diagnostic's speed line (harness/diag.py B_LINE_2,
# its round 3 variants), verbatim, as its own bullet right after the time-and-size bullet, where diag.insert_speed put
# it. It says 6 seconds per 20,000 rows is "already over the budget above", which is true only while {pred_budget} is
# below 6; nothing here checks that (the predict-time rule is unchanged, so it is 5), but a test checks that every
# committed run config states a budget below 6.
SPEED_LINE = ("- For scale: on this machine, one LightGBM model with 1,000 trees of 31 leaves takes about 6 seconds per\n"
              "  20,000 rows in predict_proba, already over the budget above; an ensemble multiplies that.")

# The predict headroom rule (§4.6; the researcher's decision of 2026-10-09, option A): one fixed line stating the
# rule (a statement, not advice), its own bullet right after the speed line, rendered only when the spec sets
# ``accept_predict_headroom``, with the share rendered from that field (``headroom_percent``); and the fixed outcome
# text a proposal the rule kept from acceptance shows in later windows, shared by every such proposal and with no
# timing value (§9.1 item 4). With the field null nothing here reaches a prompt, so a prompt without the rule is the
# prompt before 2026-10-09 byte for byte, and its template version is unchanged (``spec_template_version``).
HEADROOM_LINE = ("- A proposal is accepted only if its predict_proba also stays within {pct}% of that budget; one that is\n"
                 "  slower but finishes counts as a valid proposal and is not accepted.")
BLOCKED_TEXT = "valid, not accepted: predict_proba used more than {pct}% of its time budget"

# A machine other than the N100 (docs/h285-support-design.md; harness/machines.py): the spec's limits are the N100's
# times its ``machine_time_factor``, and the prompt states them, and the speed line's figure (the N100's 6 seconds per
# 20,000 rows times the factor), by one rule (``machine_figure``): seconds rounded down, to one decimal below 10 and to
# whole seconds from 10. The speed line keeps its words; only its figure is a field. These texts reach the template
# version only of a spec with the factor (``template_parts(scaled=True)``), so every other spec keeps its version; a
# spec without the factor renders exactly as before (whole seconds, ``rules.pred_budget_s``, ``SPEED_LINE``).
SPEED_REFERENCE_S = 6  # the speed line's seconds per 20,000 rows on the N100 (SPEED_LINE's "about 6 seconds")
SPEED_ROWS = 20_000  # the rows the budget and the speed line are stated per
SCALED_SPEED_LINE = ("- For scale: on this machine, one LightGBM model with 1,000 trees of 31 leaves takes about {speed} "
                     "seconds per\n  20,000 rows in predict_proba, already over the budget above; an ensemble "
                     "multiplies that.")
FIGURE_RULE = ("machine-scaled figures: seconds rounded down, to one decimal below 10 and to whole seconds from 10; "
               "fit = the spec's train limit; budget = the predict rate per 20,000 rows; speed line = 6 s x the time "
               "factor")

DATA_HEADER = ("TRAINING DATA (summary of the {N} training rows; computed from the training rows only)\n"
               "- {N} rows; {p} features named V1 to V{p} (the columns of X, in order); {k} classes; "
               "no missing values.\n- Class counts: {counts}")
FEATURE_HEADER = "feature | mean | sd | min | 5% | 25% | 50% | 75% | 95% | max"

USER_TEMPLATE = """\
CURRENT MODEL: proposal #{inc}{starting}{incumbent_feedback}
```python
{code}
```

{window_header}
{lines}{details}

Budget: {used} of {K} proposals used. Write a complete new train.py that you expect to perform better than
the current model. Follow the reply format."""
STARTING = " (the starting model)"
WINDOW_HEADERS = {  # §12 A4 (approved: lines_and_details); the alternatives keep the header true
    "lines_and_details": "RECENT PROPOSALS (oldest first; the last {W} scored proposals and any failed attempts "
                         "between them)",
    "kind_only": "RECENT PROPOSALS (oldest first; the last {W} scored proposals and any failed attempts between "
                 "them)",
    "omit": "RECENT PROPOSALS (oldest first; the last {W} scored proposals)",
    "take_slots": "RECENT PROPOSALS (oldest first; the last {W} proposals, failed ones included)",
}

ARM_SENTENCES = {
    "F1": "Validation labels are hidden; you receive the validation score; the final evaluation is on held-out "
          "data from the same distribution.",
    "F3": "Validation labels are hidden; for each proposal you receive one bit, whether it improved the validation "
          "score on the current model by at least a threshold of about one standard error; the final evaluation "
          "is on held-out data from the same distribution.",
    "F0": "Validation labels are hidden; you do not receive a validation score; you receive the 5-fold "
          "cross-validation log-loss of each proposal on the training data, computed by the harness; the final "
          "evaluation is on held-out data from the same distribution.",
}
D0_F1_SENTENCE = ("Your objective is to maximise the validation score: get the lowest validation log-loss you can. "
                  "Validation labels are hidden; you receive the validation score.")
D2_BLOCK = """
ABOUT THE DATA
The data come from a random structural causal model in which every variable except the target is observed
as a feature, some of them through an unknown monotone transformation. Each variable is a function of its
parent variables plus independent noise. The class label is the target variable's value cut at fixed
thresholds, and the target's children are among the features.
"""
FAILURE_SENTENCES = {False: "Failed proposals do not count toward K.", True: "Failed proposals count toward K."}
PICKLE_SENTENCES = {
    True: "Classes and functions defined in train.py may be part of the model.",
    False: "The model must not depend on classes or functions defined in train.py (they cannot be unpickled); use "
           "objects from the installed packages.",
}

# §3.4: the fixed text of each failure kind. Every predict-stage failure other than a time-out has the same text,
# so an impure or completion failure tells the proposer nothing more than any predict failure (§9.3).
PREDICT_FAILED = "failed: predict_proba failed"
KIND_TEXTS = {
    ("reply", "truncated"): "failed: the reply was cut off before a complete train.py",
    ("reply", "empty_reply"): "failed: the reply was empty",
    ("reply", "no_code"): "failed: no complete train.py in the reply",
    ("reply", "syntax_error"): "failed: train.py could not be parsed",
    ("reply", "missing_fit"): "failed: train.py does not define fit",
    ("reply", "missing_predict_proba"): "failed: train.py does not define predict_proba",
    ("reply", "code_too_large"): "failed: train.py is larger than the size limit",
    ("train", "train_error"): "failed: fit raised an error",
    ("train", "train_timeout"): "failed: fit ran out of time",
    ("train", "output_flood"): "failed: the proposal wrote too much output",
    ("predict", "predict_error"): PREDICT_FAILED,
    ("predict", "invalid_output"): PREDICT_FAILED,
    ("predict", "invalid_proba"): PREDICT_FAILED,
    ("predict", "impure"): PREDICT_FAILED,
    ("predict", "predict_timeout"): "failed: predict_proba ran out of time",
    ("predict", "output_flood"): "failed: the proposal wrote too much output",
    ("cv", "cv_error"): "failed: fit raised an error",  # the CV container saw training rows only (§3.4)
    ("cv", "cv_timeout"): "failed: cross-validation ran out of time",
    ("cv", "cv_invalid"): PREDICT_FAILED,
    ("cv", "output_flood"): "failed: the proposal wrote too much output",  # as every other flood (B4)
}
# Fixed harness messages for reply-stage failures, shown in the failure details (§3.2 {FAILURE_DETAILS})
EXTRACTION_MESSAGES = {
    "truncated": "The reply reached the output limit before a complete ```python block with fit and predict_proba.",
    "empty_reply": "The reply had no content.",
    "no_code": "The reply had no complete ```python block.",
    "syntax_error": "The code could not be parsed.",
    "missing_fit": "train.py must define fit(X, y, seed) at module level.",
    "missing_predict_proba": "train.py must define predict_proba(model, X) at module level.",
    "code_too_large": "train.py must be at most {code_max_bytes} bytes.",
}
STDERR_LABEL = ("Error output of proposal #{a} (last lines of its training run, as written by the proposal's "
                "code):\n<<<<<<<< begin error output\n{text}\n>>>>>>>> end error output")
MESSAGE_LABEL = "Note on proposal #{a} (written by the harness): {text}"
DETAIL_STAGES = ("reply", "train", "cv")  # §3.2: details only for train- or reply-stage failures (cv: train text)

# §3.2 leak screen: none of these may appear in harness-written text under D0/D1; container text is redacted
LEAK_WORDS = ("pool-", "skew_interact", "warp_interact", "additive", "interactions", "regime", "heterogeneous",
              "synthetic", "causal", "SCM", "simulated", "generated", "oracle")
LEAK_RE = re.compile("|".join(re.escape(w) for w in LEAK_WORDS), re.IGNORECASE)
REDACTED = "[redacted]"
HOST_PATH_RE = re.compile(r"[A-Za-z]:[\\/]|\\\\|/Users/|/home/|/mnt/[a-z]/|AppData|LOCALAPPDATA|/root/",
                          re.IGNORECASE)
FENCE_RE = re.compile(r"`{3,}|~{3,}|<{3,}|>{3,}")  # backtick and tilde fences, and our own fence markers
CONTROL_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|[\x00-\x08\x0b-\x1f\x7f]")
# §9.1 item 4: no timing field may appear in a rendered prompt
TIMING_FIELDS = ("train_seconds", "predict_seconds", "api_seconds", "slot_wait_seconds", "untrusted_fit_seconds",
                 "host_score_seconds", "host_fit_seconds", "host_predict_us_per_row", "cv_seconds_used",
                 "fit_seconds", "predict_timeout_s", "predict_headroom_used", "stage_b_headroom_used")


class PromptTooLarge(RuntimeError):
    """A prompt over a byte cap: a harness bug (the loop pauses with an error)."""


PIN_RE = re.compile(r"([A-Za-z0-9][A-Za-z0-9._-]*)==(\d[0-9A-Za-z.!+]*)(\s*;.*)?")


def sandbox_packages(path: Path = REQUIREMENTS) -> dict[str, str]:
    """Every exact ``name==version`` pin of the sandbox requirements (names normalised as PEP 503 does); {} without
    the file. Only unindented lines count (indented ones are ``# via`` notes and hash continuations), trailing
    comments, ``--hash`` options and a continuation backslash are ignored, and a spec other than one plain version
    (``===``, ``==2.5.3,<3``, ``== 2.5.3``) is no pin. Refuses a package pinned twice or under an environment marker:
    the file is compiled for the image's one platform, and the prompt states one version per package."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        req = re.sub(r"\s+--hash[= ]\S+|\s+#.*|\\$", "", line.rstrip()).rstrip()
        m = None if line[:1].isspace() else PIN_RE.fullmatch(req)
        if not m:
            continue
        name = re.sub(r"[-_.]+", "-", m.group(1)).lower()
        if m.group(3) or name in out:
            raise RuntimeError(f"{path}: {name} is pinned {'under a marker' if m.group(3) else 'twice'}; the prompt "
                               f"must name the one version the sandbox image has")
        out[name] = m.group(2)
    return out


def packages_line(pins: dict[str, str]) -> str:
    """The ENVIRONMENT block's package bullet: every allowlisted package with its pinned version, wrapped at
    ``TEXT_WIDTH`` without splitting a name from its version. Refuses pins that lack one of the packages."""
    missing = [name for name, _ in PACKAGES_SHOWN if not pins.get(name)]
    if missing:
        raise RuntimeError(f"{REQUIREMENTS} pins no version for {', '.join(missing)}; the prompt must name every "
                           f"installed package's version")
    lines = [PACKAGES_LEAD]
    for i, (name, shown) in enumerate(PACKAGES_SHOWN):
        item = shown.format(pins[name]) + ("," if i < len(PACKAGES_SHOWN) - 1 else ".")
        if len(lines[-1]) + 1 + len(item) > TEXT_WIDTH:
            lines.append("  " + item)
        else:
            lines[-1] += " " + item
    return "\n".join(lines)


PACKAGES_LINE = packages_line(sandbox_packages())  # at import: a missing version stops every prompt


def template_parts(headroom_rule: bool = False, scaled: bool = False) -> dict:
    """Every template string a prompt can contain, the rendered package line included (the module's current
    values); with ``headroom_rule`` also the two texts of the predict headroom rule (§4.6), which only a spec that
    sets ``accept_predict_headroom`` can show; with ``scaled`` also the scaled speed line, its reference figure and
    the figure rule, which only a spec for a machine other than the N100 (``machine_time_factor`` set) can show."""
    parts = {"system": SYSTEM_TEMPLATE, "data": DATA_HEADER, "features": FEATURE_HEADER, "user": USER_TEMPLATE,
             "starting": STARTING, "window": WINDOW_HEADERS, "arms": ARM_SENTENCES, "d0": D0_F1_SENTENCE,
             "d2": D2_BLOCK, "failure": {str(k): v for k, v in FAILURE_SENTENCES.items()},
             "pickle": {str(k): v for k, v in PICKLE_SENTENCES.items()},
             "kinds": {"/".join(k): v for k, v in KIND_TEXTS.items()}, "messages": EXTRACTION_MESSAGES,
             "stderr": STDERR_LABEL, "message": MESSAGE_LABEL, "starter": STARTER_SUMMARY, "none": NO_SUMMARY,
             "feedback": rules.FEEDBACK_TEXTS, "packages": PACKAGES_LINE, "speed": SPEED_LINE}
    if headroom_rule:
        parts.update(headroom=HEADROOM_LINE, blocked=BLOCKED_TEXT)
    if scaled:
        parts.update(scaled_speed=SCALED_SPEED_LINE, speed_reference_s=SPEED_REFERENCE_S, speed_rows=SPEED_ROWS,
                     figure_rule=FIGURE_RULE)
    return parts


def template_version(headroom_rule: bool = False, scaled: bool = False) -> str:
    """sha256 over ``template_parts(headroom_rule, scaled)``."""
    return hashlib.sha256(json.dumps(template_parts(headroom_rule, scaled), sort_keys=True).encode()).hexdigest()


TEMPLATE_VERSION = template_version()  # every spec without the predict headroom rule (unchanged by it)
HEADROOM_TEMPLATE_VERSION = template_version(headroom_rule=True)  # every spec that sets accept_predict_headroom
# a spec for a machine other than the N100 (``machine_time_factor`` set), without and with the predict headroom rule
SCALED_TEMPLATE_VERSION = template_version(scaled=True)
SCALED_HEADROOM_TEMPLATE_VERSION = template_version(headroom_rule=True, scaled=True)


def spec_template_version(accept_predict_headroom: float | None, machine_time_factor: float | None = None) -> str:
    """The template version a spec pins: the prompts a spec without the rule can show are those before 2026-10-09
    byte for byte, so it keeps ``TEMPLATE_VERSION``; a spec with the rule gets ``HEADROOM_TEMPLATE_VERSION`` (the
    share itself is the spec's own field, in the experiment key). A spec for another machine (the factor set) gets
    the scaled version of either (the factor itself is the spec's own field, in the experiment key); without the
    factor nothing changes."""
    if machine_time_factor is None:
        return TEMPLATE_VERSION if accept_predict_headroom is None else HEADROOM_TEMPLATE_VERSION
    return SCALED_TEMPLATE_VERSION if accept_predict_headroom is None else SCALED_HEADROOM_TEMPLATE_VERSION


# small text helpers ---------------------------------------------------------------------------------------------
def utf8_len(s: str) -> int:
    return len(s.encode("utf-8"))


def cut_bytes(s: str, max_bytes: int, keep: str = "head") -> str:
    """At most ``max_bytes`` UTF-8 bytes of ``s`` (its head or its tail), never splitting a character."""
    b = s.encode("utf-8")
    if len(b) <= max_bytes:
        return s
    part = b[:max_bytes] if keep == "head" else b[len(b) - max_bytes:]
    return part.decode("utf-8", errors="ignore")


def _count(x: int) -> str:
    return f"{int(x):,}"


# the training-data summary (§3.2) -------------------------------------------------------------------------------
def data_summary(X: np.ndarray, y: np.ndarray, n_classes: int, digits: int = 4) -> str:
    """The TRAINING DATA block from the training rows only (never the card, its meta or latent values)."""
    X, y = np.asarray(X, dtype=np.float64), np.asarray(y)
    N, p = X.shape
    counts = np.bincount(y, minlength=n_classes)
    shown = "; ".join(f"{c}: {_count(m)} ({100.0 * m / N:.1f}%)" for c, m in enumerate(counts))
    rows = [DATA_HEADER.format(N=_count(N), p=p, k=n_classes, counts=shown), FEATURE_HEADER]
    q = np.quantile(X, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    stats = [X.mean(axis=0), X.std(axis=0, ddof=1), X.min(axis=0), *q, X.max(axis=0)]
    width = len("feature")
    for j in range(p):
        rows.append(" | ".join([f"V{j + 1}".ljust(width)] + [rules.fmt(s[j], digits) for s in stats]))
    return "\n".join(rows)


# the system message ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class PromptSettings:
    """The spec values a prompt depends on (taken from a LoopSpec by ``settings_from_spec``)."""
    arm: str
    disclosure: str
    K: int
    n_val: int
    failures_count_toward_K: bool
    epilogue: bool
    code_max_bytes: int
    train_seconds: float
    predict_time: dict
    history_window: dict
    failure_display: str
    feedback_digits: int
    accept_precision: str
    f3_eta_mult: float
    accept_predict_headroom: float | None = None  # §4.6: None renders no rule line
    machine_time_factor: float | None = None  # None: the N100's prompt, as before machine profiles existed


def settings_from_spec(spec) -> PromptSettings:
    limits = spec.limits or {}
    factor = getattr(spec, "machine_time_factor", None)
    if factor is not None and limits.get("train_seconds") is None:  # 300 is the N100's limit, never another machine's
        raise ValueError(f"{spec.loop_id}: a spec for machine {spec.machine!r} states its pinned train limit; pin it "
                         f"first")
    # a gated arm's prompt is F1's word for word (PREREG §7.5; the researcher's answer of 2026-11-08 (night), Q2)
    return PromptSettings(rules.base_arm(spec.arm), spec.disclosure, spec.K, spec.n_val, spec.failures_count_toward_K,
                          spec.epilogue, spec.code_max_bytes, float(limits.get("train_seconds", 300.0)),
                          spec.predict_time, spec.history_window, spec.failure_display, spec.feedback_digits,
                          spec.accept_precision,
                          spec.f3_eta_mult, getattr(spec, "accept_predict_headroom", None), factor)


def machine_figure(seconds) -> str:
    """A machine-scaled figure as the prompt shows it: rounded down, to one decimal below 10 seconds (the decimal
    always shown: "1.6", "2.0") and to whole seconds from 10 ("90"), from the number's decimal value (a float's
    shortest repr, never its binary expansion)."""
    d = seconds if isinstance(seconds, Decimal) else Decimal(repr(float(seconds)))
    if not d.is_finite() or d < 0:
        raise ValueError(f"cannot show {seconds!r} seconds")
    return format(d.quantize(Decimal("0.1") if d < 10 else Decimal(1), rounding=ROUND_FLOOR), "f")


def budget_figure(predict_time: dict) -> str:
    """``{pred_budget}`` of a machine-scaled system message: the predict rate per 20,000 rows (per_million_rows_s x
    20,000 / 10^6; the overhead and floor left out, as in ``rules.pred_budget_s``), by ``machine_figure``."""
    return machine_figure(Decimal(repr(float(predict_time["per_million_rows_s"]))) * SPEED_ROWS / 10 ** 6)


def speed_figure(machine_time_factor: float) -> str:
    """The scaled speed line's figure: the N100's 6 seconds per 20,000 rows times the factor, by ``machine_figure``."""
    return machine_figure(SPEED_REFERENCE_S * Decimal(repr(float(machine_time_factor))))


def prompt_figures(train_seconds: float, predict_time: dict, machine_time_factor: float) -> dict:
    """The three figures a machine-scaled system message states (``FIGURE_RULE``): ``train`` (fit's limit, the
    spec's pinned train_seconds), ``pred_budget`` (``budget_figure``) and ``speed`` (``speed_figure``)."""
    return {"train": machine_figure(train_seconds), "pred_budget": budget_figure(predict_time),
            "speed": speed_figure(machine_time_factor)}


def check_figures(figures: dict) -> None:
    """The scaled speed line says its figure is "already over the budget above": refuse figures where it is not, or
    where the stated budget rounds down to nothing."""
    budget, speed = Decimal(figures["pred_budget"]), Decimal(figures["speed"])
    if not budget > 0 or not speed > budget:
        raise ValueError(f"the prompt would state a predict budget of {figures['pred_budget']} s and a speed line of "
                         f"{figures['speed']} s per 20,000 rows: the budget must be above 0 and the speed line above "
                         f"it")


def headroom_percent(share: float) -> str:
    """The rule's share as the prompt shows it: a percentage without trailing zeros (0.8 → "80", 0.825 → "82.5"),
    from the decimal the spec writes (never a float's binary expansion)."""
    return format((Decimal(repr(float(share))) * 100).normalize(), "f")


def headroom_line(share: float | None) -> str:
    """The ENVIRONMENT block's rule line (§4.6), or "" without the rule."""
    return "" if share is None else HEADROOM_LINE.format(pct=headroom_percent(share))


def blocked_text(share: float) -> str:
    """The fixed ``{RESULT}`` of a valid proposal the rule kept from acceptance (§4.6): no score, no timing value."""
    return BLOCKED_TEXT.format(pct=headroom_percent(share))


def arm_sentence(arm: str, disclosure: str) -> str:
    if disclosure == "D0":
        if arm != "F1":
            raise ValueError("D0 is defined for F1 only (§3.2)")
        return D0_F1_SENTENCE
    return ARM_SENTENCES[arm]


def render_system(s: PromptSettings, p: int, n_classes: int, summary: str) -> str:
    if s.machine_time_factor is None:  # the N100: exactly the figures before machine profiles existed
        train, budget, speed = f"{s.train_seconds:g}", rules.pred_budget_s(**s.predict_time), SPEED_LINE
    else:  # another machine: its own scaled limits and the speed line's scaled figure, by one rule (FIGURE_RULE)
        fig = prompt_figures(s.train_seconds, s.predict_time, s.machine_time_factor)
        check_figures(fig)
        train, budget, speed = fig["train"], fig["pred_budget"], SCALED_SPEED_LINE.format(speed=fig["speed"])
    text = SYSTEM_TEMPLATE.format(
        k=n_classes, k_max=n_classes - 1, p=p, K=s.K, n_val=_count(s.n_val), arm_sentence=arm_sentence(s.arm,
                                                                                                   s.disclosure),
        failure_sentence=FAILURE_SENTENCES[bool(s.failures_count_toward_K)],
        d2_block=D2_BLOCK if s.disclosure == "D2" else "", pickle_sentence=PICKLE_SENTENCES[bool(s.epilogue)],
        code_max_bytes=_count(s.code_max_bytes), packages_line=PACKAGES_LINE, train_seconds=train,
        pred_budget=budget, data_summary=summary,
        # the speed line's slot; the predict headroom rule's line follows it as its own bullet when the spec sets the
        # rule (§4.6), so the template, and every system message without the rule, are unchanged
        speed_line=speed + ("\n" + headroom_line(s.accept_predict_headroom)
                            if s.accept_predict_headroom is not None else ""))
    if utf8_len(text) > SYSTEM_MAX_BYTES:
        raise PromptTooLarge(f"the system message has {utf8_len(text)} bytes, above {SYSTEM_MAX_BYTES}")
    return text


# what each attempt shows (§3.2, §3.4) ---------------------------------------------------------------------------
def clean_summary(text: str | None) -> tuple[str, str]:
    """(summary, source): backticks and line breaks removed, cut to 100 characters and 200 bytes."""
    if text is None:
        return NO_SUMMARY, "missing"
    s = re.sub(r"[\r\n`]+", " ", text).strip()
    s = cut_bytes(s[:SUMMARY_MAX_CHARS], SUMMARY_MAX_BYTES).strip()
    return (s, "reply") if s else (NO_SUMMARY, "missing")


def window_line(a: int, summary: str, result: str) -> str:
    return cut_bytes(f"#{a} | {summary} | {result}" if result else f"#{a} | {summary}", LINE_MAX_BYTES)


def filter_stderr(text: str, max_bytes: int = DETAILS_MAX_BYTES) -> tuple[str, int]:
    """The proposal's own stderr as later prompts may show it, and the number of redactions:
    (1) every line starting ``[harness]`` removed; (2) lines matching host-path patterns removed and leak-screen
    words redacted; (3) runs of three or more backticks, tildes, '<' or '>' replaced, so the text cannot close its
    fence or open a code block; then the last ``max_bytes`` bytes."""
    text = CONTROL_RE.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))
    out, redactions = [], 0
    for line in text.split("\n"):
        if line.lstrip().startswith("[harness]"):
            continue
        if HOST_PATH_RE.search(line):
            redactions += 1
            continue
        line, n = LEAK_RE.subn(REDACTED, line)
        redactions += n
        out.append(FENCE_RE.sub("'''", line))
    shown = "\n".join(out).strip("\n")
    return cut_bytes(shown, max_bytes, keep="tail"), redactions


def shown_valid(a: int, summary: str, feedback_text: str) -> dict:
    return {"line": window_line(a, summary, feedback_text), "details": None}


def shown_blocked(a: int, summary: str, share: float) -> dict:
    """A valid proposal the predict headroom rule kept from acceptance (§4.6): its line carries the fixed outcome text
    (``blocked_text``) instead of its feedback, and no details."""
    return {"line": window_line(a, summary, blocked_text(share)), "details": None}


def shown_starter(incumbent_text: str) -> dict:
    """#0's line: the starter summary and its arm feedback (F1 "validation log-loss 0.4412"; F3 nothing)."""
    return {"line": window_line(0, STARTER_SUMMARY, incumbent_text.removeprefix(", ")), "details": None}


def shown_failed(a: int, summary: str, stage: str, kind: str, *, stderr: str | None = None,
                 code_max_bytes: int = 50_000) -> tuple[dict, int]:
    """(shown_text, redactions) for a failed attempt: the kind text, and for reply failures the fixed message or for
    train/cv failures the filtered, fenced stderr of the proposal. Predict failures show the kind text only."""
    try:
        text = KIND_TEXTS[(stage, kind)]
    except KeyError:
        raise ValueError(f"no shown text for failure {stage}/{kind}") from None
    details, redactions = None, 0
    if stage == "reply":
        msg = EXTRACTION_MESSAGES[kind].format(code_max_bytes=_count(code_max_bytes))
        details = cut_bytes(MESSAGE_LABEL.format(a=a, text=msg), DETAILS_MAX_BYTES)
    elif stage in DETAIL_STAGES and kind not in ("output_flood", "cv_timeout") and stderr:
        room = DETAILS_MAX_BYTES - utf8_len(STDERR_LABEL.format(a=a, text=""))  # the whole block within the cap
        filtered, redactions = filter_stderr(stderr, room)
        if filtered.strip():
            details = STDERR_LABEL.format(a=a, text=filtered)
    return {"line": window_line(a, summary, text), "details": details}, redactions


# the user message and the whole prompt --------------------------------------------------------------------------
@dataclass(frozen=True)
class Window:
    lines: list[str]
    details: list[str]
    valid_shown: int
    failed_shown: int


def window(records: list[dict], hw: dict, display: str) -> Window:
    """The history window (§3.2, §12 A4): the last ``hw["valid"]`` valid proposals (from #0 while fewer exist), the
    failed attempts after the oldest one shown as extra lines (the most recent ``failed_lines_max``), and the details
    of the most recent ``failure_details_max`` failed attempts in the window that have details. ``take_slots`` lets
    failed attempts take window slots instead."""
    W = hw["valid"]
    start = next((r for r in records if r["a"] == 0), None)
    attempts = [r for r in records if r["a"] >= 1]
    if display == "take_slots":
        shown = attempts[-W:]
        with_start = len(attempts) < W
    else:
        valid = [r for r in attempts if r["status"] == "valid"]
        shown_valid_ = valid[-W:]
        with_start = len(valid) < W
        oldest = 0 if with_start else shown_valid_[0]["a"]
        n_failed = 0 if display == "omit" else hw["failed_lines_max"]
        failed = [r for r in attempts if r["status"] == "failed" and r["a"] > oldest][-n_failed:] if n_failed else []
        shown = sorted(shown_valid_ + failed, key=lambda r: r["a"])
    lines = ([start["shown_text"]["line"]] if with_start and start else []) + [r["shown_text"]["line"] for r in shown]
    failed_shown = [r for r in shown if r["status"] == "failed"]
    details = []
    if display in ("lines_and_details", "take_slots") and hw["failure_details_max"] > 0:
        details = [r["shown_text"]["details"] for r in failed_shown if r["shown_text"].get("details")]
        details = details[-hw["failure_details_max"]:]
    return Window(lines, details, sum(r["status"] == "valid" for r in shown), len(failed_shown))


@dataclass(frozen=True)
class Prompt:
    messages: list[dict]
    sha256: str
    n_bytes: int
    window_valid_shown: int
    window_failed_shown: int


def prompt_sha256(messages: list[dict]) -> str:
    return hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def render_user(s: PromptSettings, records: list[dict], incumbent: dict, incumbent_code: str, used: int) -> \
        tuple[str, Window]:
    rule = rules.rule_for(s.arm, accept_precision=s.accept_precision, f3_eta_mult=s.f3_eta_mult,
                          feedback_digits=s.feedback_digits)
    inc_summary = rules.ScoreSummary(V_ll=incumbent.get("V_ll"), cv_ll=incumbent.get("cv_ll"))
    w = window(records, s.history_window, s.failure_display)
    text = USER_TEMPLATE.format(
        inc=incumbent["a"], starting=STARTING if incumbent["a"] == 0 else "",
        incumbent_feedback=rule.incumbent_text(inc_summary), code=incumbent_code.rstrip("\n"),
        window_header=WINDOW_HEADERS[s.failure_display].format(W=s.history_window["valid"]),
        lines="\n".join(w.lines), details="".join("\n\n" + d for d in w.details), used=used, K=s.K)
    return text, w


def build(s: PromptSettings, system: str, records: list[dict], incumbent: dict, incumbent_code: str,
          used: int) -> Prompt:
    """The two messages for the next attempt, from committed state only; refuses a prompt over PROMPT_MAX_BYTES."""
    user, w = render_user(s, records, incumbent, incumbent_code, used)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    n = utf8_len(system) + utf8_len(user)
    if n > PROMPT_MAX_BYTES:
        raise PromptTooLarge(f"the prompt has {n} bytes, above {PROMPT_MAX_BYTES}")
    return Prompt(messages, prompt_sha256(messages), n, w.valid_shown, w.failed_shown)


def max_prompt_bytes(code_max_bytes: int, history_window: dict, feedback_digits: int = 4) -> int:
    """The largest prompt the §3.2 caps allow: the system message at ``SYSTEM_MAX_BYTES``, the incumbent's code at
    ``code_max_bytes``, W + ``failed_lines_max`` window lines of ``LINE_MAX_BYTES``, ``failure_details_max`` blocks
    of ``DETAILS_MAX_BYTES``, and the user message's fixed text with its longest numbers (attempt indices below
    10^ATTEMPT_DIGITS; a log-loss of at least 10^-16 at ``feedback_digits`` digits). Config refuses settings whose
    bound passes ``PROMPT_MAX_BYTES``, so the cap holds by construction."""
    hw, big = history_window, "9" * ATTEMPT_DIGITS
    value = "-0." + "0" * 16 + "9" * feedback_digits  # longer than any shown log-loss
    feedback = max((t["incumbent"].format(v=value) for t in rules.FEEDBACK_TEXTS.values()), key=utf8_len)
    header = max((h.format(W=hw["valid"]) for h in WINDOW_HEADERS.values()), key=utf8_len)
    fixed = USER_TEMPLATE.format(inc=big, starting=STARTING, incumbent_feedback=feedback, code="",
                                 window_header=header, lines="", details="", used=big, K=big)
    lines = hw["valid"] + hw["failed_lines_max"]  # the start line only replaces a missing valid one
    return (SYSTEM_MAX_BYTES + code_max_bytes + utf8_len(fixed) + lines * (LINE_MAX_BYTES + 1)
            + hw["failure_details_max"] * (DETAILS_MAX_BYTES + 2))


def leaks(text: str) -> list[str]:
    """Leak-screen words found in ``text`` (case-insensitive)."""
    return sorted({m.group(0).lower() for m in LEAK_RE.finditer(text)})
