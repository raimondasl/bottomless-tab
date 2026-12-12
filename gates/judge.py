"""The LLM judge gate (PLAN §8.2: "A cheap LLM predicts whether the edit generalises", after Rehearse 2607.27687; the
PREREG draft's section 7.2): one call per accepted edit of the luna F1 grid (D1, K = 100: the settings' filter,
``common.in_scope``; freeze-list row 47); its score is the probability the judge states.

    uv run python -m gates.judge run --run-id <gate run> --source-run <loop run> ... --settings <json> --paid
        [--max-edits N] [--max-usd X] [--workers 1-24] [--max-minutes 25]
    uv run python -m gates.judge decide --run-id <gate run>

``--workers``: at most the running machine's gate limit (amendment B13, ``common.gate_workers``): 24 on the 285H, 3 on
the N100. A worker mostly waits for the API; the provider's own request limit still applies.

The judge sees the training-data summary (``harness.prompt.data_summary`` of the training rows), n, the parent's
train.py, the diff and the edit's summary line, with the loop's shown scores redacted (``score_strings``); the
validation gain only when ``show_validation_gain`` is set (default not). It replies ``PROBABILITY: <0-1>``
(``prompts.parse_probability``); an unparsable reply has no score (None) and is not accepted. Decision: accept iff
the probability is above ``threshold``. Units (resumable): ``j/<edit>``, one call each, through ``gates.paid`` (no
call without ``--paid``, approved prompts, a chosen model and the budget check). No sandbox. Refused on real records
until PREREG is frozen (``common.prereg_guard`` with ``--prereg-version``; the score is the judge's reply itself).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from bottomless import draws as bdraws
from harness import prompt as loop_prompt, records, runner

from . import common, paid, prompts
from .common import Edit, GateRun, Refused, check_choice
from .paid import ModelSetting

GATE = "judge"
ROLE = "llm-judge"
RESULT_GATE = "llm_judge"  # the gate's name in the evaluator's table

NOT_FROZEN = (
    "the judge's model (decided, the researcher's decision of 2026-10-13): Claude Haiku 5.5 at effort medium "
    "(gates.paid.HAIKU; max_tokens 8,000, Claude's proposal, decided 2026-10-15, freeze-list row 69; a reply cut at "
    "max_tokens is unparsable, so it has no score), pinned in harness/providers.py (#57)",
    "the prompt wording (approved by the researcher on 2026-10-13), including what the judge is told the target is",
    "show_validation_gain (decided, the researcher's answer of 2026-10-13 to wording question 6): not shown; the "
    "judge knows the change passed validation on n rows, and is told no size of the gain and no δ number",
    "score_strings (decided, the researcher's decision of 2026-10-15, freeze-list row 69): the loop's shown scores "
    "are redacted from the parent code, the diff and the summary line the judge is given ('redact'; 'keep' was the "
    "alternative); answer 6 (no size of the gain) needs the redaction",
    "threshold (decided, row 69): accept iff the stated probability is above 0.5, at the gate's own rule only; the "
    "matched-acceptance comparison uses the probability as the score (gates/evaluate.py)",
    "an unparsable reply (decided, the researcher's answer of 2026-10-13 to wording question 7): no score and not "
    "accepted, with no retry (one call per edit, PLAN §8.2)",
    "scope (decided, the researcher's decision of 2026-10-15, freeze-list item 1 and row 47): every accepted edit "
    "of the 360-loop luna F1 grid (arms F1, proposer_kinds llm, disclosures D1, Ks 100, proposer_models gpt-6-luna), "
    "not the loop sample that Occam and the replays use; other loops of the source runs (D2, K = 300, GLM-5.3, "
    "controls) are skipped. The evaluator, and so the score-only gates, read the same set by the same filter and "
    "defaults (gates.evaluate.EvalSettings' scope; the researcher's decision of 2026-10-15 on "
    "docs/prereg-open-items.md item 14); the M2 luna F1 grid has its own run config and run id, and its configs name "
    "the model exactly 'gpt-6-luna'",
    "edit_set (decided, the researcher's decision of 2026-10-13): the logged accepted flag is primary; would_accept is a sensitivity analysis",
)


@dataclass(frozen=True)
class JudgeSettings:
    model: ModelSetting | None = paid.HAIKU  # the researcher's choice, 2026-10-13
    threshold: float = 0.5
    show_validation_gain: bool = False
    score_strings: str = "redact"
    milestone: str = "M2"
    edit_set: str = "accepted"
    arms: tuple = ("F1",)
    proposer_kinds: tuple = ("llm",)
    disclosures: tuple | None = common.GRID_DISCLOSURES  # with Ks and proposer_models: the luna F1 grid (row 47)
    Ks: tuple | None = common.GRID_KS
    proposer_models: tuple | None = common.GRID_MODELS
    only_done_loops: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold < 1.0:
            raise ValueError("threshold must be in [0, 1)")
        check_choice("score_strings", self.score_strings, ("redact", "keep"))
        check_choice("edit_set", self.edit_set, common.EDIT_SETS)


def settings_from_json(obj: dict | None) -> JudgeSettings:
    obj = common.tuple_fields(dict(obj or {}), ("arms", "proposer_kinds", "disclosures", "Ks", "proposer_models"))
    if "model" in obj:
        obj["model"] = ModelSetting.from_json(obj["model"])
    unknown = sorted(set(obj) - set(JudgeSettings.__dataclass_fields__))
    if unknown:
        raise Refused(f"judge settings: unknown keys {unknown}")
    return JudgeSettings(**obj)


def unit_id(e: Edit) -> str:
    return f"j/{e.edit_id}"


def call_spec(e: Edit, proposer) -> paid.CallSpec:
    sp = e.spec
    return paid.CallSpec(f"gate-{GATE}/{e.source_run}/{e.loop_id}", proposer, f"gate-{GATE}", ROLE, sp.instance_id,
                         int(sp.n_val), sp.namespace, int(sp.draw))


def call_dir(run_dir: Path, e: Edit) -> Path:
    return Path(run_dir) / "calls" / GATE / e.source_run / e.loop_id / f"a{e.a}"


class Session:
    def __init__(self, gr: GateRun, s: JudgeSettings, ps: paid.PaidSession, data):
        self.gr, self.s, self.ps, self.data = gr, s, ps, data
        self._summaries: dict[tuple, str] = {}
        self._lock = threading.Lock()
        self.rows = common.RealRows(data) if common.is_real_data(data) else None
        self._shapes: dict[tuple, tuple[int, int]] = {}  # a real draw's summary: (p, k), for check_real_facts

    def data_summary(self, e: Edit) -> str:
        """The training-data summary the loop's prompt showed: from the draw's training rows only (no private set).
        A real-data draw's are its ``RealDataSource``'s training rows (after the train_mean_mode fill, as the loop's
        prompt showed them)."""
        sp = e.spec
        k = (sp.namespace, sp.instance_id, int(sp.draw), sp.feedback_digits)
        if common.is_real_namespace(sp.namespace):
            return self._real_summary(e, k)
        with self._lock:
            if k not in self._summaries:
                inst = self.data.instance(sp.instance_id)
                if inst.card_hash() != sp.card_hash:
                    raise Refused(f"{sp.loop_id}: the card hash differs from the loop's spec")
                tr = bdraws.draw(inst, self.data.key, sp.namespace, int(sp.draw)).train
                n = self.data.layout.train
                self._summaries[k] = loop_prompt.data_summary(tr.X[:n], tr.y[:n], inst.n_classes, sp.feedback_digits)
        return self._summaries[k]

    def _real_summary(self, e: Edit, k: tuple) -> str:
        common.check_data_kind([e.spec], self.data, "an LLM-judge gate run")
        with self._lock:
            if k not in self._summaries:
                src = self.rows.source(e.spec)
                tr = src.train()
                self._summaries[k] = loop_prompt.data_summary(tr.X, tr.y, src.n_classes, e.spec.feedback_digits)
                self._shapes[k] = (int(tr.X.shape[1]), int(src.n_classes))
                del src
        return self._summaries[k]

    def check_facts(self, e: Edit, msgs: list[dict]) -> None:
        """A real-data edit's prompt: its harness-written parts (the system message and the summary block) name no
        dataset, column or class (``common.check_real_facts``), before the call is sent."""
        sp = e.spec
        k = (sp.namespace, sp.instance_id, int(sp.draw), sp.feedback_digits)
        summary = self.data_summary(e)
        p, n_classes = self._shapes[k]
        common.check_real_facts([msgs[0]["content"], summary], summary, p, n_classes,
                                self.rows.words(sp.instance_id), f"{unit_id(e)}: the judge's prompt")

    def messages(self, e: Edit) -> tuple[list[dict], int]:
        parent, diff = e.parent.proposal_code(), e.diff_text()
        summary = loop_prompt.clean_summary(e.child.summary)[0]
        n = 0
        if self.s.score_strings == "redact":
            parent, n1 = prompts.redact(parent, e.feedback_strings)
            diff, n2 = prompts.redact(diff, e.feedback_strings)
            summary, n3 = prompts.redact(summary, e.feedback_strings)
            n = n1 + n2 + n3
        dV = None
        if self.s.show_validation_gain:
            dV = float(e.arrays("parent")["v_ll"].mean() - e.arrays("child")["v_ll"].mean())
        return prompts.judge_messages(int(e.spec.n_val), self.data_summary(e), parent, diff, summary, dV), n

    def judge(self, e: Edit) -> dict:
        msgs, red = self.messages(e)
        if common.is_real_namespace(e.spec.namespace):
            self.check_facts(e, msgs)
        out = self.ps.call(ROLE, call_spec(e, self.ps.specs[ROLE]), e.a, call_dir(self.gr.dir, e), msgs)
        p = prompts.parse_probability(out.result.content)
        return {"unit": unit_id(e), "kind": "judge", "edit": e.edit_id, "status": "ok",
                "parse": "ok" if p is not None else "unparsable", "probability": p, "redactions": red,
                "show_validation_gain": self.s.show_validation_gain, **paid.call_fields(out)}


def run(run_id: str, source_runs: list[str], settings: JudgeSettings | None = None, *, roots=None, data=None,
        out_root: Path = common.GATES_RAW, workers: int = 1, max_minutes: float | None = None,
        max_edits: int | None = None, max_usd: float | None = None, allow_paid: bool = False,
        git: dict | None = None, sleep=time.sleep, prereg_version: str | None = None) -> dict:
    s = settings or JudgeSettings()
    roots = roots or runner.Roots()
    data = data if data is not None else common.default_data(Path(roots.raw), source_runs)
    prereg = common.prereg_guard(data, "an LLM-judge gate run", prereg_version)
    host = common.running_machine(roots)
    most = common.gate_workers(host)  # B13: the running machine's limit
    common.check_workers(workers, most, "an LLM-judge gate run")
    edits = common.load_edits(Path(roots.raw), source_runs, edit_set=s.edit_set, only_done_loops=s.only_done_loops,
                              **common.loop_filter(s))  # the luna F1 grid by default (row 47); other loops skipped
    common.check_records_key(edits, data, "an LLM-judge gate run")
    common.check_real_settings("judge", s, edits)
    git = git if git is not None else common.git_info()
    gr = GateRun(out_root, run_id, GATE, {"gate": GATE, "settings": common.settings_dict(s),
                                          "source_runs": list(dict.fromkeys(source_runs)),
                                          "source_root": str(Path(roots.raw)),
                                          **common.run_identity(data, prompt_version=prompts.PROMPT_VERSION)},
                 max_minutes=max_minutes)
    finished = common.read_units(gr.dir) if gr.dir.exists() else {}
    pending = [e for e in edits if unit_id(e) not in finished]
    if max_edits is not None:
        pending = pending[:max(0, int(max_edits))]
    ps = paid.PaidSession(run_id, roots, GATE, {ROLE: s.model}, milestone=s.milestone, max_usd=max_usd,
                          allow_paid=allow_paid, git=git, tmp=gr.tmp, sleep=sleep)
    ps.check()  # the role's spec, for the start-up reconciliation of the unfinished units' call folders
    budget_rec = ps.start({ROLE: len(pending)}, [(call_spec(e, ps.specs[ROLE]), call_dir(gr.dir, e)) for e in edits
                                                 if unit_id(e) not in finished])
    exit_reason, rows = "error", []
    try:
        done = gr.start({"git_commit": git.get("git_commit"), "git_dirty_tracked": git.get("git_dirty_tracked"),
                         "git_untracked_code": git.get("git_untracked_code"), "prereg_sha256": prereg,
                         "code_sha256": common.code_hash("common.py", "judge.py", "paid.py", "prompts.py"),
                         "prompt_version": prompts.PROMPT_VERSION, "prompts_approved_on": prompts.APPROVED_ON,
                         "settings_sha256": common.settings_hash(s), "edits": len(edits),
                         "session_units": len(pending), "workers": workers, "machine_check": host,
                         "budget": budget_rec})
        sess = Session(gr, s, ps, data)
        exit_reason = common.run_units(gr, [e for e in pending if unit_id(e) not in done], sess.judge, workers,
                                       max_workers=most)
    finally:
        rows = ps.close({})  # the judge runs no sandbox
        if gr.session:
            gr.finish(exit_reason, costs_rows=len(rows))
    return {"exit_reason": exit_reason, "edits": len(edits), "session_units": len(pending), "done": gr.counts["done"],
            "costs_rows": len(rows), "run_dir": str(gr.dir)}


def decide(run_id: str, *, data=None, out_root: Path = common.GATES_RAW, prereg_version: str | None = None) -> dict:
    run_dir = Path(out_root) / run_id
    if data is None:  # the source runs' kind (SCM or Bottomless-real), from the run's own params
        params = records.read_json(run_dir / "meta.json")["params"]
        data = common.default_data(Path(params["source_root"]), params["source_runs"])
    prereg = common.prereg_guard(data, "LLM-judge decisions", prereg_version)
    meta = records.read_json(run_dir / "meta.json")
    s = settings_from_json(meta["params"]["settings"])
    edits = common.load_edits(Path(meta["params"]["source_root"]), meta["params"]["source_runs"], edit_set=s.edit_set,
                              only_done_loops=s.only_done_loops, **common.loop_filter(s))
    common.check_records_key(edits, data, "LLM-judge decisions")
    done = common.read_units(run_dir)
    out, results, pending = [], [], 0
    for e in edits:
        u = done.get(unit_id(e))
        if u is None:
            pending += 1
            continue
        p, sp = u.get("probability"), e.spec
        accept = bool(p is not None and p > s.threshold)
        out.append({"edit": e.edit_id, "source_run": e.source_run, "loop_id": e.loop_id, "a": e.a,
                    "parent_a": e.parent_a, "namespace": sp.namespace, "instance_id": sp.instance_id,
                    "draw": int(sp.draw), "n_val": int(sp.n_val), "gate": RESULT_GATE, "unit": unit_id(e),
                    "score": p, "accept": accept, "why": None if p is not None else "unparsable reply"})
        results.append(common.result_row(RESULT_GATE, e, p, accept, fits=0.0, llm_calls=1.0,
                                         usd=float(u.get("llm_cost_usd") or 0.0), cpu_seconds=0.0))
    return common.write_decisions(run_dir, out, results, {
        "gate": GATE, "run_id": run_id, "pending": pending, "prereg_sha256": prereg,
        "settings_sha256": common.settings_hash(s)})


def main(argv: list[str] | None = None, *, roots=None, data=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--run-id", required=True)
    r.add_argument("--source-run", action="append", required=True)
    r.add_argument("--settings", type=Path, required=True, help="JSON settings; the judge's model is needed")
    r.add_argument("--paid", action="store_true", help="allow paid LLM calls (after the budget check)")
    r.add_argument("--max-edits", type=int, default=None)
    r.add_argument("--max-usd", type=float, default=None)
    r.add_argument("--workers", type=int, default=1, help="1-24 on the 285H, 1-3 on the N100 (amendment B13)")
    r.add_argument("--max-minutes", type=float, default=None)
    r.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md (real records)")
    dcd = sub.add_parser("decide")
    dcd.add_argument("--run-id", required=True)
    dcd.add_argument("--prereg-version", default=None, help="sha256 of the frozen, committed PREREG.md")
    a = ap.parse_args(argv)
    if a.cmd == "decide":
        print(json.dumps(decide(a.run_id, data=data, prereg_version=a.prereg_version), indent=1))
        return 0
    s = settings_from_json(json.loads(a.settings.read_text(encoding="utf-8")))
    res = run(a.run_id, a.source_run, s, roots=roots, data=data, workers=a.workers, max_minutes=a.max_minutes,
              max_edits=a.max_edits, max_usd=a.max_usd, allow_paid=a.paid, prereg_version=a.prereg_version)
    print(json.dumps(res, indent=1))
    return 0 if res["exit_reason"] in ("completed", "stopped by request", "time limit") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        sys.exit(2)
