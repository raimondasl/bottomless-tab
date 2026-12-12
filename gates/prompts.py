"""The prompt texts of the LLM-calling gates, in one place (PLAN §8.2, §8.3; the harness design's §12 A3 rule: every
prompt text needs the researcher's approval).

Approved by the researcher on 2026-10-13 ("prompts are fine"; #56 showed every text in full), as prompt version
``APPROVED_VERSION``. A paid gate run refuses unless ``APPROVED`` is True and the texts are still that version
(``PROMPT_VERSION``): any later change to a text needs a new approval.

Four texts:
1. the **Occam describer** (a cheap LLM writes a B-token description of the diff, PLAN §8.3 step 1);
2. the **blind reproducer**, B > 0 (it implements the description in a fresh context with the parent train.py and
   the training data, and no validation feedback, step 2);
3. the **blind reproducer**, B = 0 (no description: fresh-agent recovery, PLAN §8.2);
4. the **LLM judge** (a cheap LLM predicts whether the edit generalises, PLAN §8.2, after Rehearse 2607.27687).

What each text may carry (enforced by the builders in ``gates.occam`` and ``gates.judge``, and tested):
- the describer: the unified diff only;
- the reproducer: the task, contract and environment lines of the loop's own system message (the same facts, the
  same package line, and the time limits and speed line with the figures the loop's own prompt stated:
  ``reproducer_figures``, the researcher's decision of 2026-10-15 on docs/prereg-open-items.md item 13), the
  training-data summary (``harness.prompt.data_summary``, from the training rows only), the parent's train.py and,
  for B > 0, the description. Never a score, the run history, the child's code or its summary line;
- the judge: the training-data summary, n, the parent's train.py, the diff and the edit's summary line; the
  validation gain only if the setting ``show_validation_gain`` is set (default: not shown);
- every text given to a gate LLM has the loop's shown validation scores (their 4-significant-digit text) redacted
  first, in case LLM code carries one in a comment (``redact``; the setting ``score_strings``).

The wording questions (``WORDING_QUESTIONS``) have the researcher's answers of 2026-10-13 (``WORDING_ANSWERS``).
"""

from __future__ import annotations

import hashlib
import re

from harness import prompt as loop_prompt
from harness import rules

APPROVED = True  # the researcher approved the texts below on 2026-10-13
APPROVED_ON: str | None = "2026-10-13"
APPROVED_VERSION = "f90abca04714c88ab1ce3438ed1395d3193c4b2481febb0d8f98dc71220fab82"  # PROMPT_VERSION of the approved texts
REDACTED_SCORE = "[number removed]"

WORDING_QUESTIONS = (
    "Describer: is 'at most B tokens (about 3B/4 words)' the right instruction, and is the cut at B tokens by the "
    "byte proxy (4 UTF-8 bytes per token) acceptable, or should the provider's own output-token count cut it?",
    "Describer: should it see the parent's full train.py besides the diff (the diff has 3 lines of context)?",
    "Reproducer: the B > 0 text says 'change nothing else'; the B = 0 text asks for any improvement. Is that the "
    "intended contrast (B = 0 is fresh-agent recovery: reproducer skill alone)?",
    "Reproducer: it is told it receives no score. Should it also be told the validation set's size n?",
    "Reproducer: the loop's prompt has a predict headroom line when the spec sets the rule (accepted only if "
    "predict_proba stays within 80% of its budget); the reproducer's text leaves it out and the gate does not apply "
    "the rule to reproductions. Keep both out, or add the line and apply the rule?",
    "Judge: the target is 'improves the expected log-loss on new data by a meaningful amount' (the label is "
    "1[ΔT > δ]); should δ be described, and should n and the gain on validation (show_validation_gain) be shown?",
    "Judge: the reply format PROBABILITY: <0-1> with up to three lines of reasons; an unparsable reply has no score.",
)
# The researcher's answers of 2026-10-13 (Claude's seven proposals, accepted), one per question above; the texts
# themselves were approved the same day.
WORDING_ANSWERS = (
    "Keep the byte proxy (4 UTF-8 bytes per token): B means the same under every model's tokenizer.",
    "The diff only, with its 3 lines of context: the description is of the change.",
    "Yes, intended: B = 0 is fresh-agent recovery.",
    "No: the reproducer gets no validation feedback, so n is not given.",
    "Follow the grid's rule: when the source loop ran under the predict headroom rule, the reproducer gets the loop's "
    "headroom line and the rule applies to the reproductions (a slower one counts as failed).",
    "Keep: the judge knows the change passed validation on n rows; no size of the gain and no δ number.",
    "Keep: an unparsable reply has no score, and there is no retry (one call per edit).",
)

# 1. the Occam describer ------------------------------------------------------------------------------------------
DESCRIBER_SYSTEM = """\
You describe a change to a machine-learning training script in very few words.

You see the unified diff between the old train.py and the new one. Say what the change does to the model, so
that a programmer who has only the old train.py can make the same change. Do not mention scores, results or
reasons; describe the change only.

Your description may be at most {B} tokens long (about {words} words). Anything longer is cut off.

REPLY FORMAT
One line: DESCRIPTION: <the description>"""

DESCRIBER_USER = """\
DIFF (old train.py, then new train.py)
```diff
{diff}
```

Reply with one line: DESCRIPTION: <at most {B} tokens>"""

# 2 and 3. the blind reproducer ------------------------------------------------------------------------------------
REPRODUCER_SYSTEM = """\
You are changing a machine-learning model for a tabular classification task.

TASK
- Predict the class (one of {k} classes, labelled 0 to {k_max}) from {p} numeric features.
- The metric is log-loss (lower is better).
- You make one proposal: one complete train.py. The harness trains it on the training data and evaluates it
  on held-out data from the same distribution. You do not receive a score.
- fit receives an integer seed. Use it for all randomness (for example random_state=seed), so that running
  a proposal again gives the same model.

CONTRACT
train.py must define two functions:
    def fit(X, y, seed):            # X: float64 array [rows, {p}]; y: int64 labels 0..{k_max}; returns a model
    def predict_proba(model, X):    # returns an array [len(X), {k}] of class probabilities; rows sum to 1
- fit's model is pickled and loaded in a separate process that runs predict_proba. {pickle_sentence}
- predict_proba must compute each row's probabilities from that row alone. It is called on chunks of rows
  in an arbitrary order and chunk size; output that depends on the other rows in the call is an error.
- train.py must be self-contained, at most {code_max_bytes} bytes.

ENVIRONMENT
- Python 3.12 on Linux, 1 CPU core, 3 GB of memory, no network, no access to files other than the data
  the harness passes to your functions.
{packages_line}
- fit has {train_seconds} seconds in total. predict_proba must be fast: about {pred_budget} seconds per
  20,000 rows, everything included. The pickled model may be at most 256 MB.
{speed_line}
- A proposal that exceeds a limit, raises an error or returns invalid probabilities fails.

{data_summary}

REPLY FORMAT
First line: SUMMARY: <one line of at most 100 characters saying what this proposal changes>
Then exactly one ```python code block containing the complete new train.py. Nothing else is needed."""

REPRODUCER_USER_DESCRIBED = """\
CURRENT MODEL
```python
{code}
```

CHANGE TO MAKE (a short description of one change to the current model; implement it as well as you can and
change nothing else)
{description}

Write the complete new train.py with this change. Follow the reply format."""

REPRODUCER_USER_BLIND = """\
CURRENT MODEL
```python
{code}
```

Write a complete new train.py that you expect to perform better than the current model on held-out data.
Follow the reply format."""

# 4. the LLM judge ------------------------------------------------------------------------------------------------
JUDGE_SYSTEM = """\
You review one change to a machine-learning training script for a tabular classification task. The metric
is log-loss (lower is better).

The change was kept because it lowered the log-loss on a validation set of n = {n_val} rows. Some changes that
pass that test are real improvements. Others only fit the noise of that validation set and do no better, or
worse, on new data from the same distribution.

Estimate the probability that this change lowers the expected log-loss on new data from the same distribution
by a meaningful amount.

REPLY FORMAT
First line: PROBABILITY: <a number between 0 and 1>
Then at most three short lines with your reasons."""

JUDGE_USER = """\
{data_summary}

CURRENT MODEL (before the change)
```python
{parent_code}
```

THE CHANGE (its author's one-line summary: {summary})
```diff
{diff}
```
{gain_block}
Reply in the format above."""

JUDGE_GAIN_BLOCK = "\nOn the validation set the change lowered the log-loss by {dV} (n = {n_val} rows).\n"

TEXTS = {"DESCRIBER_SYSTEM": DESCRIBER_SYSTEM, "DESCRIBER_USER": DESCRIBER_USER,
         "REPRODUCER_SYSTEM": REPRODUCER_SYSTEM, "REPRODUCER_USER_DESCRIBED": REPRODUCER_USER_DESCRIBED,
         "REPRODUCER_USER_BLIND": REPRODUCER_USER_BLIND, "JUDGE_SYSTEM": JUDGE_SYSTEM, "JUDGE_USER": JUDGE_USER,
         "JUDGE_GAIN_BLOCK": JUDGE_GAIN_BLOCK, "REDACTED_SCORE": REDACTED_SCORE}
PROMPT_VERSION = hashlib.sha256("\n\x00".join(f"{k}\n{v}" for k, v in sorted(TEXTS.items())).encode("utf-8")).hexdigest()


# helpers -----------------------------------------------------------------------------------------------------------
def redact(text: str, scores) -> tuple[str, int]:
    """Replace every whole-number occurrence of a shown score string (e.g. "0.6234", not inside "10.62345") by
    ``REDACTED_SCORE``; returns (text, replacements)."""
    n = 0
    for s in scores:
        pat = re.compile(r"(?<![\d.])" + re.escape(s) + r"(?![\d])")
        text, k = pat.subn(REDACTED_SCORE, text)
        n += k
    return text, n


def words_for(B: int) -> int:
    return max(1, round(0.75 * B))


def describer_messages(diff: str, B: int) -> list[dict]:
    return [{"role": "system", "content": DESCRIBER_SYSTEM.format(B=B, words=words_for(B))},
            {"role": "user", "content": DESCRIBER_USER.format(diff=diff.rstrip("\n"), B=B)}]


def reproducer_figures(spec) -> tuple[str, object, str]:
    """(fit's seconds, the predict budget, the speed line) as the source loop's own system message stated them: the
    two branches of ``harness.prompt.render_system``, on the loop prompt's own settings
    (``harness.prompt.settings_from_spec``). An N100 spec (no ``machine_time_factor``): fit's pinned seconds, the
    whole-second budget of ``rules.pred_budget_s`` and ``SPEED_LINE``, as before. A machine-scaled spec (the 285H's):
    ``prompt_figures`` checked by ``check_figures``, and ``SCALED_SPEED_LINE`` with its figure (90, 1.6 and 1.8 at the
    285H's factor 0.303). The researcher's decision of 2026-10-15 on docs/prereg-open-items.md item 13: the approved
    texts and ``PROMPT_VERSION`` are unchanged, an N100 spec's reproducer prompt is byte for byte what it was, and a
    machine-scaled spec's states its loop's own figures. A machine-scaled spec without a pinned train limit is
    refused, as the loop's prompt refuses it."""
    s = loop_prompt.settings_from_spec(spec)
    if s.machine_time_factor is None:  # the N100: exactly the figures before machine profiles existed
        return f"{s.train_seconds:g}", rules.pred_budget_s(**s.predict_time), loop_prompt.SPEED_LINE
    fig = loop_prompt.prompt_figures(s.train_seconds, s.predict_time, s.machine_time_factor)
    loop_prompt.check_figures(fig)
    return fig["train"], fig["pred_budget"], loop_prompt.SCALED_SPEED_LINE.format(speed=fig["speed"])


def reproducer_system(spec, p: int, n_classes: int, data_summary: str) -> str:
    """The reproducer's system message: the loop's task facts for this spec, without K, the feedback arm or the
    history: the same package line, and fit's seconds, the predict budget and the speed line as the loop's own prompt
    stated them (``reproducer_figures``; item 13 of docs/prereg-open-items.md, decided 2026-10-15). When the source
    loop ran under the predict headroom rule (§4.6, ``accept_predict_headroom``), the loop's own headroom line follows
    the speed line, as in the loop's prompt, and the gate applies the rule to the reproductions (``gates.occam``; the
    researcher's decision of 2026-10-13: the reproducer follows the grid's rule)."""
    headroom = getattr(spec, "accept_predict_headroom", None)
    train, budget, speed = reproducer_figures(spec)
    speed += ("\n" + loop_prompt.headroom_line(headroom)) if headroom is not None else ""
    return REPRODUCER_SYSTEM.format(
        k=n_classes, k_max=n_classes - 1, p=p, pickle_sentence=loop_prompt.PICKLE_SENTENCES[bool(spec.epilogue)],
        code_max_bytes=f"{int(spec.code_max_bytes):,}", packages_line=loop_prompt.PACKAGES_LINE,
        train_seconds=train, pred_budget=budget, speed_line=speed, data_summary=data_summary)


def reproducer_messages(system: str, parent_code: str, description: str | None) -> list[dict]:
    user = (REPRODUCER_USER_BLIND.format(code=parent_code.rstrip("\n")) if description is None else
            REPRODUCER_USER_DESCRIBED.format(code=parent_code.rstrip("\n"), description=description))
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def judge_messages(n_val: int, data_summary: str, parent_code: str, diff: str, summary: str,
                   dV: float | None = None) -> list[dict]:
    gain = "" if dV is None else JUDGE_GAIN_BLOCK.format(dV=rules.fmt(dV, 4), n_val=f"{int(n_val):,}")
    return [{"role": "system", "content": JUDGE_SYSTEM.format(n_val=f"{int(n_val):,}")},
            {"role": "user", "content": JUDGE_USER.format(data_summary=data_summary,
                                                         parent_code=parent_code.rstrip("\n"),
                                                         summary=summary, diff=diff.rstrip("\n"), gain_block=gain)}]


DESCRIPTION_RE = re.compile(r"^\s*DESCRIPTION:\s*(.*\S)", re.MULTILINE)
PROBABILITY_RE = re.compile(r"PROBABILITY:\s*\**\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)\s*(%?)", re.IGNORECASE)


def parse_description(text: str) -> str:
    """The description line's text, or the whole reply (stripped) when it has no DESCRIPTION: line."""
    m = DESCRIPTION_RE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


def cut_to_tokens(text: str, B: int, bytes_per_token: int) -> tuple[str, bool]:
    """The longest whole-word prefix of ``text`` within B tokens by the byte proxy (B × bytes_per_token UTF-8
    bytes); (text, cut). B = 0 gives no description."""
    if B <= 0:
        return "", bool(text)
    limit, out, size = B * bytes_per_token, [], 0
    for w in (text or "").split():
        add = len(w.encode("utf-8")) + (1 if out else 0)
        if size + add > limit:
            return " ".join(out), True
        out.append(w)
        size += add
    return " ".join(out), False


def parse_probability(text: str) -> float | None:
    """The PROBABILITY: value in [0, 1] ("70%" reads as 0.70), or None when there is none or it is out of range."""
    m = PROBABILITY_RE.search(text or "")
    if not m:
        return None
    v = float(m.group(1)) / (100.0 if m.group(2) == "%" else 1.0)
    return v if 0.0 <= v <= 1.0 else None
