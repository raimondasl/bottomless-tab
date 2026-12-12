"""Every gate rule and evaluator choice not yet frozen, in one list for PREREG (PREREG draft §7 and §14).

    uv run python -m gates.unfrozen            # Markdown on stdout (UTF-8)

It collects ``gates.scores.SETTING_NOTES`` and ``gates.evaluate.EVAL_NOTES`` (each setting with its default and
source), the ``NOT_FROZEN`` lists of ``gates.replay``, ``gates.occam`` and ``gates.judge``, and the open wording
questions of the draft prompts (``gates.prompts.WORDING_QUESTIONS``). It reads no record. The notes hold characters a
Windows console's code page cannot encode (δ, ≥, −), so stdout is written as UTF-8 whatever the console's encoding.
"""

from __future__ import annotations

import json
import sys


def sections() -> list[tuple[str, list[str]]]:
    from gates import evaluate, judge, occam, prompts, replay

    rows = [f"`{u['setting']}` (default `{json.dumps(u['default'])}`; {u['where']}): {u['source']}. "
            f"Open: {u['open'] or 'nothing beyond freezing it'}" for u in evaluate.unfrozen()]
    return [("Score-only gates and the evaluator", rows),
            ("Fresh-seed replay and training CV (gates/replay.py)", list(replay.NOT_FROZEN)),
            ("Occam and fresh-agent recovery (gates/occam.py)", list(occam.NOT_FROZEN)),
            ("LLM judge (gates/judge.py)", list(judge.NOT_FROZEN)),
            ("Prompt wording (gates/prompts.py; the texts approved 2026-10-13)",
             [f"{q} Answered 2026-10-13: {ans}" for q, ans in zip(prompts.WORDING_QUESTIONS, prompts.WORDING_ANSWERS)])]


def render() -> str:
    out = ["# Gate rules not yet frozen", ""]
    for title, items in sections():
        out += [f"## {title}", ""] + [f"- {x}" for x in items] + [""]
    return "\n".join(out)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):  # a cp1252 console would raise UnicodeEncodeError on δ (module docstring)
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(render())
    return 0


if __name__ == "__main__":
    sys.exit(main())
