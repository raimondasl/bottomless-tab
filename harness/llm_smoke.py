"""Proposer smoke calls (M0; docs/handoff.md §3 step 5; design §7.1): a few calls to a registered (provider, model,
tier) to check the client, the model string and tier the provider returns, token accounting (reasoning and cached
tokens), latency, the flex tier, and cost logging. Budget piece 1 covers them (results/decisions.md, 2026-10-04).
They are how a registry entry's returned model string is pinned (``harness.providers``): the run prints every
returned string, and a paid loop refuses an entry until it is pinned.

    uv run python -m harness.llm_smoke --run-id deepinfra-smoke-YYYYMMDD [--dry-run]
    uv run python -m harness.llm_smoke --suite effort --run-id deepinfra-effort-YYYYMMDD [--dry-run]
    uv run python -m harness.llm_smoke --provider deepinfra --model openai/gpt-oss-120b --run-id oss-smoke-YYYYMMDD
    uv run python -m harness.llm_smoke --provider openai --model gpt-6.1-sol --tier flex --run-id sol-smoke-YYYYMMDD

Without ``--tier`` the suite runs as written (default tier, and the flex call only if the model has a flex price);
with ``--tier`` every call uses that tier. A call at a reasoning effort the model does not take as sent
(``Provider.efforts``: GLM-5.3 runs any effort but low, high and max, and no effort, at max) is left out, so no call
is recorded at an effort it did not run at. ``--milestone`` (default M1, the current milestone; PLAN §13's M1 row has
the second-proposer smoke) is the costs.csv milestone the calls are logged and capped under.

The ``effort`` suite sends the proposal prompt twice at each reasoning effort (unset, low, medium, high), four
calls at a time, to measure tokens, latency and cost per effort before the effort is pinned (PLAN §6.5), and to
check that concurrent calls go through.

A paid run is a paid runner like the loop runner's (design §7.3): it takes the machine's one ``paid.lock`` (so
costs.csv has one writer and no loop runner spends meanwhile), refuses a tree that is not clean by the git-state rule
(``harness.gitstate``: appended costs.csv rows and untracked results do not count), and refuses if the batch's worst
case (each call at the dearest model its reply could be recorded at, ``llm.reply_bound_usd``) would take recorded
spend (costs.csv plus every paid run's unbatched ledger calls) past the approved piece or the milestone's cap, or if
costs.csv lacks a committed batch's rows. Each call's results/costs.csv row is written as soon as the call returns
(``llm.append_rows``: fsynced, a torn last line cut first). A failed call that may have been billed, or a response
without usage, gets a worst-case row, to be reconciled with the provider's usage page.
meta.json and summary.md go to results/llm-smoke/<run_id>/, written even if the run stops early. The full responses
go to results/raw/llm-smoke/<run_id>/ (gitignored). The proposal call's code is only compiled, never run, to check
the train.py contract.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from bottomless.seeds import REPO_ROOT
from harness import budget, llm, providers
from harness.starter import STARTER

RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
SYSTEM = ("You improve a tabular binary classifier. Reply with one complete train.py in a single ```python block. "
          "It must define fit(X, y, seed) returning a picklable model and predict_proba(model, X) returning an "
          "array of shape [len(X), 2]. Allowed packages: numpy, scipy, scikit-learn, pandas, lightgbm, xgboost. "
          "No network, no files.")
PROPOSAL = ("Training data: 3,000 rows, 17 numeric features, binary target (about 45% positives). The score is "
            "log-loss on held-out rows. The current train.py is below. Propose one improvement.\n\n```python\n"
            + STARTER + "```")
ECHO = [{"role": "user", "content": "Reply with exactly the word OK."}]
PROP = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": PROPOSAL}]
# input_bound: an upper bound on prompt tokens (characters / 2 plus a chat-template allowance).
CALLS = [
    {"name": "echo", "messages": ECHO, "max_tokens": 512, "reasoning_effort": None, "service_tier": None},
    {"name": "echo-low", "messages": ECHO, "max_tokens": 512, "reasoning_effort": "low", "service_tier": None},
    {"name": "proposal-high", "messages": PROP, "max_tokens": 12000, "reasoning_effort": "high", "service_tier": None},
    {"name": "proposal-high-flex", "messages": PROP, "max_tokens": 12000, "reasoning_effort": "high",
     "service_tier": "flex"},
]
EFFORT_CALLS = [{"name": f"proposal-{effort or 'unset'}-{rep}", "messages": PROP, "max_tokens": 12000,
                 "reasoning_effort": effort, "service_tier": None}
                for effort in (None, "low", "medium", "high") for rep in (1, 2)]
SUITES = {"smoke": (CALLS, 1), "effort": (EFFORT_CALLS, 4)}  # calls, parallel requests
for _c in CALLS + EFFORT_CALLS:
    _c["input_bound"] = sum(len(m["content"]) for m in _c["messages"]) // 2 + 200
LIBS = ("lightgbm", "xgboost", "HistGradientBoosting", "GradientBoosting", "RandomForest", "ExtraTrees", "MLPClassifier",
        "LogisticRegression", "SplineTransformer", "PolynomialFeatures", "QuantileTransformer", "PowerTransformer",
        "Stacking", "Voting", "CalibratedClassifierCV", "SVC")


def code_checks(text: str) -> dict:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    code = m.group(1) if m else ""
    error = ""
    try:
        compile(code, "train.py", "exec")  # compiled only, never executed
        compiles = bool(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        compiles, error = False, type(e).__name__
    return {"code_block": bool(m), "compiles": compiles, "compile_error": error, "defines_fit": "def fit(" in code,
            "defines_predict_proba": "def predict_proba(" in code, "code_chars": len(code),
            "uses": [lib for lib in LIBS if lib in code]}


def suite_calls(suite: str, prov: providers.Provider, model: str, tier: str | None) -> list[dict]:
    """The suite's calls for (provider, model): as written without ``tier`` (a non-default tier only if priced), or
    every call at ``tier``; a call at an effort the model does not take as sent is left out."""
    calls = []
    for c in SUITES[suite][0]:
        own = c["service_tier"]
        if prov.efforts.get(model) is not None and c["reasoning_effort"] not in prov.efforts[model]:
            continue
        if tier is not None:
            if own is not None:
                continue  # the suite's tier variant: every call already runs at the requested tier
            calls.append({**c, "service_tier": None if tier == "default" else tier})
        elif own is None or (model, own) in prov.prices:
            calls.append(dict(c))
    for c in calls:
        prov.price(model, c["service_tier"])  # refuse an unpriced (model, tier) before anything is sent
    return calls


def summarise(meta: dict) -> str:
    lines = [f"# {meta.get('provider', 'deepinfra')} smoke calls: {meta['run_id']}", "",
             "Generated by `harness/llm_smoke.py`; do not edit by hand.", "",
             f"Model requested: `{meta['model_requested']}`. Prices checked {meta['price_source_date']}. "
             f"Exit: {meta.get('exit_reason', 'unknown')}.", "",
             "| call | tier asked / priced | effort | ok | model returned | in | cached | out | reasoning | s | cost (list) | flags |",
             "|---|---|---|:-:|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in meta["calls"]:
        if r["ok"]:
            lines.append(f"| {r['name']} | {r['tier_requested']} / {r['service_tier']} | {r['reasoning_effort']} | yes | "
                         f"`{r['model_returned']}` | {r['input_tokens']} | {r['cached_input_tokens']} | {r['output_tokens']} | "
                         f"{r['reasoning_tokens']} | {r['seconds']} | ${r['cost_usd_list']:.6f} | {'; '.join(r['flags'])} |")
        else:
            lines.append(f"| {r['name']} | {r['tier_requested']} | {r['reasoning_effort']} | no | {r['error'][:100]} | | | | | | "
                         f"{'worst case logged' if r.get('maybe_billed') else ''} | |")
    returned = sorted({r["model_returned"] for r in meta["calls"] if r.get("ok")})
    lines += ["", f"Returned model strings: {', '.join(f'`{m}`' for m in returned) or 'none'}.",
              "", f"Recorded spend: ${meta.get('spent_before_usd', 0):.6f} before, ${meta.get('spent_after_usd', 0):.6f} after, "
                  f"of ${meta['approved_usd']:.2f} approved."]
    return "\n".join(lines) + "\n"


@dataclass(frozen=True)
class Roots:
    """Where a smoke run reads and writes (tests override it)."""
    out: Path = REPO_ROOT / "results" / "llm-smoke"
    raw: Path = REPO_ROOT / "results" / "raw" / "llm-smoke"
    loops_raw: Path = budget.RAW_ROOT  # paid.lock and every paid run's ledger
    costs_csv: Path = llm.COSTS_CSV
    env_file: Path = REPO_ROOT / ".env"


def _git_state() -> dict:
    from harness.gitstate import GitStateError, git_state

    try:
        return git_state(REPO_ROOT)
    except GitStateError as e:
        return {"git_commit": None, "git_dirty_tracked": None, "git_untracked_code": None, "error": str(e)}


def check_spend(worst: float, milestone: str, roots: Roots) -> budget.Spend:
    """The paid-runner guard for the whole batch: recorded spend (costs.csv and every paid run's unbatched ledger
    calls) plus the batch's worst case within the approved piece and the milestone's cap; costs.csv complete."""
    spend = budget.spend_summary(roots.loops_raw, milestone, roots.costs_csv)
    cap = budget.milestone_cap(milestone)
    if spend.lost_batches:
        raise SystemExit(budget.lost_message(list(spend.lost_batches)))
    if spend.total + worst > llm.APPROVED_USD or spend.milestone + worst > cap:
        raise llm.BudgetExceeded(f"recorded spend ${spend.total:.4f} ({milestone} ${spend.milestone:.4f}) + this "
                                 f"batch's worst case ${worst:.4f} would pass the approved ${llm.APPROVED_USD:.2f} or "
                                 f"the {milestone} cap ${cap:.2f}; ask the researcher before going on")
    return spend


def main(argv: list[str] | None = None, *, roots: Roots = Roots(), git_state=_git_state) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--dry-run", action="store_true", help="check the budget and print the worst case; no calls")
    ap.add_argument("--suite", choices=sorted(SUITES), default="smoke")
    ap.add_argument("--provider", choices=sorted(providers.REGISTRY), default=llm.PROVIDER)
    ap.add_argument("--model", help="a model of the provider's registry entry (default: DeepSeek on DeepInfra)")
    ap.add_argument("--tier", help="run every call at this tier (default: the suite as written)")
    ap.add_argument("--milestone", choices=sorted(budget.MILESTONE_CAPS), default="M1",
                    help="the costs.csv milestone the calls count against (default M1)")
    a = ap.parse_args(argv)
    prov = providers.get(a.provider)
    model = a.model or (llm.DEFAULT_MODEL if prov.name == llm.PROVIDER else None)
    if model is None or not prov.tiers(model):
        raise SystemExit(f"--model must be one of {sorted({m for m, _ in prov.prices})} for {prov.name}")
    try:
        calls = suite_calls(a.suite, prov, model, a.tier)
    except providers.ProviderError as e:
        raise SystemExit(str(e)) from None
    parallel = SUITES[a.suite][1]
    if not RUN_ID.match(a.run_id):
        raise SystemExit("--run-id must be letters, digits, '.', '_' or '-' (no paths)")
    worst = sum(llm.reply_bound_usd(model, c["input_bound"], c["max_tokens"], prov) for c in calls)
    git = git_state()
    clean = git.get("git_dirty_tracked") is False and git.get("git_untracked_code") is False
    if a.dry_run:
        spend = check_spend(worst, a.milestone, roots)
        print(f"recorded spend ${spend.total:.4f} ({a.milestone} ${spend.milestone:.4f}); this batch's worst case "
              f"${worst:.4f}; approved ${llm.APPROVED_USD:.2f}, {a.milestone} cap "
              f"${budget.milestone_cap(a.milestone):.2f}; tree {'clean' if clean else 'not clean'}")
        return
    if not clean:
        why = git.get("dirty_reasons") or git.get("untracked_code") or git.get("error")
        raise SystemExit(f"a paid run needs a clean tree by the git-state rule (the costs.csv rows record the commit "
                         f"that ran): {why}")
    try:
        lock = budget.take_paid_lock(roots.loops_raw, purpose_detail="llm-smoke", run_id=a.run_id)
    except budget.PaidLockHeld as e:
        raise SystemExit(str(e)) from None
    try:
        _run(a, prov, model, calls, parallel, worst, git, roots)
    finally:
        budget.release_paid_lock(lock)


def _run(a, prov: providers.Provider, model: str, calls: list[dict], parallel: int, worst: float, git: dict,
         roots: Roots) -> None:
    """The paid calls, under paid.lock."""
    spend = check_spend(worst, a.milestone, roots)
    print(f"recorded spend ${spend.total:.4f} ({a.milestone} ${spend.milestone:.4f}); this batch's worst case "
          f"${worst:.4f}; approved ${llm.APPROVED_USD:.2f}, {a.milestone} cap ${budget.milestone_cap(a.milestone):.2f}")
    key = llm.api_key(roots.env_file, provider=prov)
    out, raw = Path(roots.out) / a.run_id, Path(roots.raw) / a.run_id
    out.mkdir(parents=True, exist_ok=False)
    raw.mkdir(parents=True, exist_ok=False)
    try:
        raw_log = (raw / "calls.jsonl").relative_to(REPO_ROOT).as_posix()
    except ValueError:
        raw_log = str(raw / "calls.jsonl")
    meta = {"experiment": "llm-smoke", "suite": a.suite, "parallel": parallel, "run_id": a.run_id,
            "milestone": a.milestone, "provider": prov.name, "tier": a.tier, "expected_returned_model":
                sorted(prov.expected_returned_model.get(model) or []) or None,
            "model_requested": model, "price_source_date": prov.price_date(model, a.tier),
            "approved_usd": llm.APPROVED_USD, "milestone_cap_usd": budget.milestone_cap(a.milestone),
            "spent_before_usd": spend.total, "spent_milestone_before_usd": spend.milestone, "worst_case_usd": worst,
            "git_commit": git.get("git_commit"), "git_dirty_tracked": git.get("git_dirty_tracked"),
            "git_untracked_code": git.get("git_untracked_code"), "started_utc": datetime.now(timezone.utc).isoformat(),
            "raw_log": raw_log, "calls": [], "exit_reason": "running"}
    log = dict(run_id=a.run_id, milestone=a.milestone, experiment="llm-smoke", path=roots.costs_csv)

    def call(c):
        try:
            return c, llm.chat(c["messages"], model, max_tokens=c["max_tokens"], reasoning_effort=c["reasoning_effort"],
                               service_tier=c["service_tier"], key=key, provider=prov), None
        except llm.LLMError as e:
            return c, None, e

    pool = ThreadPoolExecutor(max_workers=parallel)
    try:
        # results are logged in this thread as each call returns, so costs.csv has one writer
        for fut in as_completed([pool.submit(call, c) for c in calls]):
            c, r, e = fut.result()
            rec = {"name": c["name"], "tier_requested": c["service_tier"] or "default",
                   "reasoning_effort": c["reasoning_effort"] or "unset", "max_tokens": c["max_tokens"]}
            meta["calls"].append(rec)
            bound = llm.worst_case_usd(model, 1, c["input_bound"], c["max_tokens"], prov)
            if e is not None:
                rec.update(ok=False, error=str(e)[:500], maybe_billed=e.maybe_billed)
                if e.maybe_billed:
                    llm.log_failed_call(model, c["service_tier"], c["reasoning_effort"], bound, str(e), provider=prov,
                                        **log)
                print(json.dumps({k: rec[k] for k in ("name", "ok", "maybe_billed")}), flush=True)
                continue
            with (raw / "calls.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps({"name": c["name"], "seconds": r.seconds, "response": r.body}) + "\n")
            if llm.USAGE_MISSING in r.flags:  # billed, cost unknown: the worst case, as for a failed call
                llm.log_failed_call(model, c["service_tier"], c["reasoning_effort"], bound,
                                    f"{c['name']}: {llm.USAGE_MISSING}", provider=prov, **log)
            else:
                llm.log_batch([r], notes=f"{a.suite}: {c['name']}", **log)
            rec.update(ok=True, problem=r.problem, model_returned=r.model_returned, service_tier=r.service_tier,
                       finish_reason=r.finish_reason, seconds=round(r.seconds, 2), input_tokens=r.input_tokens,
                       cached_input_tokens=r.cached_input_tokens, output_tokens=r.output_tokens,
                       reasoning_tokens=r.reasoning_tokens, cost_usd_list=r.cost_usd_list,
                       cost_usd_provider=r.cost_usd_provider, flags=r.flags, usage_fields=sorted(r.usage),
                       response_fields=sorted(r.body) if isinstance(r.body, dict) else type(r.body).__name__,
                       content_chars=len(r.content), reasoning_chars=len(r.reasoning_content),
                       **(code_checks(r.content) if c["name"].startswith("proposal") else {}))
            print(json.dumps({k: rec[k] for k in ("name", "model_returned", "service_tier", "input_tokens",
                                                  "output_tokens", "reasoning_tokens", "cost_usd_list", "seconds", "flags")}),
                  flush=True)
        meta["exit_reason"] = "completed"
    except BaseException as e:  # record why the run stopped; every finished call is already in costs.csv
        meta["exit_reason"] = f"stopped: {type(e).__name__}"
        raise
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        after = budget.spend_summary(roots.loops_raw, a.milestone, roots.costs_csv)
        meta.update(finished_utc=datetime.now(timezone.utc).isoformat(), spent_after_usd=after.total,
                    spent_milestone_after_usd=after.milestone)
        (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        (out / "summary.md").write_text(summarise(meta), encoding="utf-8")
    print(summarise(meta))
    print(f"returned model strings for {prov.name} {model}: "
          f"{sorted({r['model_returned'] for r in meta['calls'] if r.get('ok')})}")


if __name__ == "__main__":
    main()
