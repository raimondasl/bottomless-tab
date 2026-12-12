# The strategy tagger: notes for the PR (PREREG section 6.4)

Material for the PR body, written by the helper session that built the tagger. The main session reviews the code and
writes the PR. Updated on 2026-11-26 for the main session's review (10 points, all fixed; see the last section), and
on 2026-11-29 for the researcher's approvals (approval page section 21, items 1-5, 01:56:07-01:56:45 UTC): the prompt
approved, and the spot-read built as approved (choices 13 and 14, commands 4, 8 and 9, the open questions answered).

## In plain words

- **What it does.** Claude Haiku 5.5 reads each luna proposal and labels its strategy with the twelve tags that PREREG
  section 6.4 froze, several per proposal and one primary. It covers every attempt with extracted code, valid or failed,
  in the luna F1 grid (`m2-f1-grid`, 360 loops) and in D2 (`m2-d2`, 40 loops). This is exploratory, so luna does not tag
  its own edits.
- **What the tagger sees.** Each proposal's diff against the code it changed, and its one-line summary. Every score the
  loop showed is removed first, as the LLM judge's inputs are. It never sees V, T, a label or whether the proposal was
  accepted.
- **What is left out.** A proposal whose reply failed (no code block, a syntax error, a reply too long or cut off) has no
  code on disk, so it is not tagged. `status` prints how many there are. The researcher kept them out on 2026-11-29
  (item 3).
- **How the records move.** The loop records hold scores and accept flags, so they are read only where they already
  are. A pack keeps only what the tagger is given: the cleaned diff and summary line per attempt. The N100 already holds
  the text files of all 360 grid loops, placed for the strategy audit (decisions 2026-11-16). So the grid's pack can be
  made on the N100, and **only D2's 40 loops need to come off the 285H**: two files.
- **What it costs.** About $30-33 is expected (decisions 2026-11-11, E1, at the M2 judge's measured $0.0008 per Haiku
  call). The committed upper bound is $33.02 (`results/m3-budget/m3-budget-20261111c`, "every luna call of the grid and
  D2", at most 41,503 calls). The run stops itself, to ask, before any try that could take its own spend past $33.02.
  Helper sessions have not counted the real attempts. The researcher confirmed the spend on 2026-11-29 (item 5): at
  most $33.02 for the tagging plus the smoke's $0.55, with the caps as built.
- **What comes first** (PREREG), and the code enforces the order:
  1. The researcher approves the prompt below. A small PR then sets its version in the code; until then every paid
     smoke or run refuses. *Done:* approved on 2026-11-29 (item 1), and the spot-read build sets the constant.
  2. The cost smoke runs on 40 pilot proposals.
  3. The tagging run names that finished smoke, and refuses unless it tagged all 40 with the same prompt and settings.
     It tags the spot-read's 50 loops first, so the spot-read file is ready early in the run.
  4. The researcher spot-reads 50 trajectories, 10 attempts of each (about 500 rows), and writes `agree` or
     `disagree` for each row in a verdict file only the researcher opens. A committed command prints only the counts.
     No tag-based figure is made until the researcher is satisfied (item 2).

## The prompt, approved by the researcher (2026-11-29)

Prompt version (the sha256 that `uv run python -m analysis.strategy_tag prompt` prints):
`44afcc06aac5a3ad20f9f20b984283872aee9d0e44e67691f151d4e616a3bad9`.

**The approval is given.** The researcher approved this prompt, version `44afcc06…` as written, on 2026-11-29 at
01:56 UTC (approval page section 21, item 1). The spot-read build sets `APPROVED_PROMPT_VERSION` to the full value, so
paid `smoke` and `run` accept these texts once the researcher merges that PR. A test checks that `PROMPT_VERSION`
equals the constant and the literal value, so any change to the wording, the numbering or the fills fails loudly.
The templates, the tag list, the redaction, the rendering and `analysis/strategy_tag_settings.json` are unchanged.

The version covers the text as it is sent, not only the templates: it hashes the templates, the tag list, the
redaction marker, the rendered system message, and the rendered user message for a fixed sample diff, with and without
a diff. So any change to the wording, the numbering or the way a message is filled in changes it.

Paid `smoke` and `run` refuse unless both hold:
- the committed constant `APPROVED_PROMPT_VERSION` in `analysis/strategy_tag.py` is this version (set to it by the
  spot-read build, after the approval; it was `None` before);
- `--approved-prompt` names the same version (a second check, recorded in every session's `meta.json`).

System message:

```
You label one change to a machine-learning training script with strategy tags. The script, train.py, fits a
model for a tabular classification task; the metric is log-loss (lower is better). A program proposed the
change. Do not judge whether the change is good, and do not guess whether it worked.

You see the unified diff between the old train.py and the new one, and the one-line summary its author
wrote. Go by the diff: the summary may be incomplete or wrong. Where a number was taken out you see
"[number removed]"; ignore it.

TAGS
1. seed or randomness only
2. hyperparameters within a model class
3. model-class change
4. ensembling or stacking
5. feature engineering
6. feature selection or removal
7. preprocessing, scaling or encoding
8. regularisation or early stopping
9. threshold, probability post-processing or calibration
10. family identification (code encoding a hypothesis about the data-generating structure)
11. bug fix or speed change
12. other

Give every tag that applies, and choose one of them as the primary tag: the one that best describes the
main part of the change. Use tag 12 when no other tag applies, and for an empty diff.

REPLY FORMAT
First line: PRIMARY: <the number of the primary tag>
Second line: TAGS: <the numbers of all the tags that apply, the primary tag included, separated by commas>
Nothing else.
```

User message (`{summary}` and `{diff}` filled in; an empty diff is replaced by the line below it):

````
THE CHANGE (its author's one-line summary: {summary})
```diff
{diff}
```

Reply in the format above.
````

`(the diff is empty: the new train.py is the same as the old one)`

The twelve tags are PREREG section 6.4's, verbatim and in its order. A test checks them against `PREREG.md`. The
wording is unchanged by the review; only the version's coverage changed, which is why the version differs from the
first draft's `dd657bcc…`.

## The model and settings

- `claude-haiku-5-5`, effort medium, tier default, max_tokens 8,000, no temperature: exactly the judge's
  (`gates.paid.HAIKU`; a test compares them with `m3-real-judge-settings.json`).
- The settings are in `analysis/strategy_tag_settings.json`, in canonical JSON. Their file sha256 is `1ebb7613…`, and
  their settings hash (`gates.common.settings_hash`) is
  `e4775c7034e05ac0ae2e8671497cd47ccf3a1b5e393eaf258624f666325c175b`. On real records any other settings are
  refused. The review changed neither.

## Cost and size

- **Expected:** about $30-33 (above). The cost smoke measures the real cost per call before the run.
- **The run's own cap:** `run_cap_usd` $33.02, checked before every try, a retry included. A try is sent only if the
  run's recorded spend (its ledger: every try of every session, worst-case bookings included), plus the bounds of the
  tries in flight, plus this try's bound, stays within $33.02. Otherwise the session ends with `stopped: run cap` and
  the series of sessions ends. So the run's own spend cannot pass $33.02.
- **The planning reservation** (the gates' rule, `budget.worst_call_usd` × 1.1): $0.013674 per call, the judge's
  $0.0124 × 1.1. A session of 2,000 attempts reserves $27.35, and the smoke's 40 calls $0.55.
- **Time:** the M2 judge pilot ran about 2,550 calls an hour at 3 workers (decisions 2026-10-27). So a session of 2,000
  takes about 47 minutes, and at most 41,503 calls take about 16 hours. That is an estimate from another prompt.
- **`--max-usd`** caps the total recorded spend that the runner sees, as the gates' does, not the run's own spend.
  - *Smoke:* the recorded total before it + $0.55, rounded up: recorded + $1.
  - *Run:* the recorded total before it + `run_cap_usd` ($33.02) + one session's reservation ($27.35), rounded up:
    recorded + $61. Then every later session's planning guard has room, whatever the earlier sessions spent, and the
    run's own cap stops it first.
  - The approved piece and the M2 cap must also have that much room, or the first session is refused.

## The commands (from the main checkout)

1. **The 285H, D2's pack**, with nothing timed running. It prints only the file count, bytes and two sha256s, for #67:
   ```
   uv run python -m analysis.strategy_tag pack --source-run m2-d2 --design-config harness/configs/m2-d2.json
   ```
   It writes `results/raw/transfer/strategy-tag/strategy-tag-m2-d2.zip` and `.manifest.json`. A loop of the config
   that is missing, unreadable or not done is refused, never skipped. The researcher copies the two files to the N100.
2. **The N100, placing D2's pack.** It checks the posted manifest sha256, the zip and every loop's file, then copies the
   files into `results/raw/transfer/strategy-tag/` and writes a receipt:
   ```
   uv run python -m analysis.strategy_tag place --manifest <copied folder>/strategy-tag-m2-d2.manifest.json --manifest-sha256 <the 285H's value> --design-config harness/configs/m2-d2.json
   ```
3. **The N100, the grid's pack**, from the 360 loops already there:
   ```
   uv run python -m analysis.strategy_tag pack --source-run m2-f1-grid --design-config harness/configs/m2-f1-grid.json
   ```
   It refuses cleanly (`REFUSED: ...`) if any attempt's `train.py` is missing from the N100's copy.
4. **The prompt's version:** `uv run python -m analysis.strategy_tag prompt`. It reads no record and makes no call, and
   prints `prompt version 44afcc06aac5a3ad20f9f20b984283872aee9d0e44e67691f151d4e616a3bad9`, the version the researcher
   approved on 2026-11-29 (item 1). The spot-read build sets `APPROVED_PROMPT_VERSION` to that full value in
   `analysis/strategy_tag.py`.
5. **The cost smoke**, once that PR is merged. The sample is `pilot-luna-20261010`'s 4 stage-1 loops, 10 attempts each
   (40 calls), and its pack is made once:
   ```
   uv run python -m bottomless.detach start --name loops-strategy-tag-smoke -- uv run python -m analysis.strategy_tag smoke --run-id m2-strategy-tag-smoke --paid --approved-prompt 44afcc06aac5a3ad20f9f20b984283872aee9d0e44e67691f151d4e616a3bad9 --prereg-version df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d --workers 3 --max-usd <recorded + 1>
   ```
   It prints only the calls, tokens, cost, cost per call, parse failures and models returned. A smoke pack already in
   `results/raw/transfer/strategy-tag/smoke/` is used only if it was made from the smoke's config and loop list.
6. **The run**, after the smoke is read. It names the smoke, and refuses unless that smoke tagged all 40 with this
   prompt and these settings. Sessions run back to back, each with its own budget check and costs.csv row:
   ```
   uv run python -m bottomless.detach start --name loops-strategy-tag -- uv run python -m analysis.strategy_tag run --run-id m2-strategy-tag --pack results/raw/transfer/strategy-tag/strategy-tag-m2-d2.manifest.json --pack results/raw/transfer/strategy-tag/strategy-tag-m2-f1-grid.manifest.json --smoke-run m2-strategy-tag-smoke --paid --approved-prompt 44afcc06aac5a3ad20f9f20b984283872aee9d0e44e67691f151d4e616a3bad9 --prereg-version df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d --workers 3 --max-units 2000 --max-minutes 60 --sessions 25 --max-usd <recorded + 61>
   ```
   - A `STOP` file in `results/raw/strategy-tag/m2-strategy-tag/` stops it: between calls within a session, and
     between sessions. The file stays; the next start removes it.
   - If a later session is refused (for example by the planning guard), the series ends with a `refused` entry and
     the refusal's text, after printing the earlier sessions' results.
   - The same line resumes it: finished attempts are skipped, and a stored reply is never paid for twice.
   - The detach names start with `loops-`, so they take no CPU slot (`harness/slots.py`).
7. **Status**, operational fields only (no tag, no tag count). With the packs, it also prints the attempts left and the
   reply failures left out:
   ```
   uv run python -m analysis.strategy_tag status --run-id m2-strategy-tag --pack <d2 manifest> --pack <grid manifest>
   ```
   With `--record`, it also writes the committed record `results/strategy-tag/m2-strategy-tag/meta.json`.
8. **The researcher's spot-read file**, once the drawn attempts are tagged. The run tags the 50 drawn loops first, so
   this is early in the run. It refuses only while one of the about 500 drawn attempts is untagged, not while the
   drawn loops' other attempts are. It writes, in the gitignored `drafts/` folder:
   - `strategy-tag-spotread-m2-strategy-tag.html`, the reading file, with a stable row id per row
     (`<run>/<loop_id>/a<attempt, 4 digits>`) and, in its intro, how to fill in the verdict file;
   - `strategy-tag-spotread-m2-strategy-tag.verdicts.csv` (UTF-8, LF), the verdict file: the header
     `row_id,run,loop_id,attempt,verdict,note` and one line per drawn row, with `verdict` and `note` empty. It is
     never overwritten: if one is there, it is left as is, and the command says it kept it.

   It prints only the two paths, two counts and whether the verdict file was written or kept. Only the researcher
   opens either file; Claude never does:
   ```
   uv run python -m analysis.strategy_tag spotread --run-id m2-strategy-tag --pack <d2 manifest> --pack <grid manifest>
   ```
   The researcher writes `agree` or `disagree` in `verdict` for each row, and a free-text note if they like.
9. **The spot-read's counts** (`spotcount`), whenever the researcher wants them. It draws the rows again from the
   packs, reads the verdict file in code (by default the one `spotread` wrote; `--verdicts <path>` names another), and
   prints only four fixed lines: `rows: N`, `agree: N`, `disagree: N`, `blank: N`.
   ```
   uv run python -m analysis.strategy_tag spotcount --run-id m2-strategy-tag --pack <d2 manifest> --pack <grid manifest>
   ```
   - It refuses on a drawn row id missing from the file, a row id that is not drawn, a duplicate row, or a verdict
     other than `agree`, `disagree` or empty (case-insensitive, trimmed). A refusal names counts, line numbers and
     at most the first missing row id, and writes nothing.
   - It writes `results/strategy-tag/m2-strategy-tag/spotread_counts.json`: the format
     `bottomless-strategy-tag-spotcount-v1`, the run id, the two seeds, 50 and 10, the row count, the three counts,
     the verdict file's sha256 and repo-relative path, and the git commit, plus the dirty flag, the PREREG.md and
     module sha256s, the tagging run's `meta.json` (its repo-relative path and sha256), the packs' identities, the
     command, the Python version and the time.
   - It never prints or writes a note's text, a tag, or any row's content, and reads no unit record.
   - *A known limit:* a row id (`<source run>/<loop>/a<NNNN>`) does not name the tagging run, so a `--verdicts` file
     written by `spotread` for another tagging run over the same packs would be accepted and counted under this run
     id. Only one tagging run is planned, and the default path carries the run id; with `--verdicts`, name the
     file of this run.

## Claude's choices (each for the researcher's approval)

1. **Where it lives:** `analysis/strategy_tag.py`, outside `gates/`, whose tree hash is pinned. It imports the gate
   functions unchanged. The settings file is `analysis/strategy_tag_settings.json`, not under `harness/configs/gates/`,
   because `tests/test_prereg_freeze_record.py` pins that folder's exact list.
2. **"Every attempt with extracted code, valid or failed"** is read as every attempt whose code was written to disk as
   a `train.py`: a record after index 0 that names one (`code_path`). This narrows PREREG's words in one way. Every
   reply-stage failure has no `train.py` on disk, because the harness writes none for it, so all of them are left out.
   That includes replies whose code block was found and then rejected: a syntax error, a reply too long, a reply cut off
   at the output limit, as well as no code block at all. An attempt that failed later (in training, prediction or CV) is
   tagged.
   - `status` prints the count left out (`reply_failures_left_out`), from the packs' manifests.
   - The pack refuses a loop where a record has no code and is not a reply failure, or is a reply failure that records
     code (`analysis/post_freeze.py`'s rule), so the count is exactly the reply failures.
   - Only done loops are read, and every loop of each run's config must be there: a missing or unfinished loop is
     refused, never skipped.
   - *The alternative,* if the researcher wants those attempts in scope: tag them from the code block in the stored
     reply. That needs the reply text, which the N100's text copy does not hold.
3. **D2** is run `m2-d2`, config `harness/configs/m2-d2.json`, 40 loops. On real records a run must name exactly the
   grid's and D2's packs, so the whole scope sits under one run id and one cap.
4. **The diff** is taken against the parent, the incumbent when the attempt was proposed (`parent_attempt`). It is
   recomputed from the two `train.py` files by the judge's own call (difflib, 3 lines of context). The logged
   `diff.patch` is not read, because the N100's text copies don't hold it; a test checks the two agree. The file
   names in its header are `old/train.py` and `new/train.py`, not the logged `a0003/train.py`, because the attempt
   numbers would show which earlier attempts were accepted. That header is the only difference from the logged diff.
5. **The redaction** is done once, when the pack is made, by the judge's rule (`common.shown_scores`: every
   `V_ll`, `feedback_value` and `cv_ll` the loop showed, at its `feedback_digits`; `gates.prompts.redact`). The pack holds
   no score. The summary line is cleaned as the judge's is (`harness.prompt.clean_summary`).
6. **No cut:** a long diff is sent whole.
7. **The prompt's wording is Claude's draft.** The tags are numbered 1-12 and replies name them by number. "Use tag 12
   when no other tag applies, and for an empty diff" is added. No reasons are asked for, which keeps calls cheap. The
   spot-read shows the diff instead. The tagger is not told n, the data, D2's disclosure, or anything about the
   outcome.
8. **The reply rule:** the first `PRIMARY:` line and the first `TAGS:` line, read by number (no tag's text holds a
   digit). A reply has no tags (counted as a parse failure) in four cases:
   - no primary number;
   - two different primaries;
   - no tags line or number;
   - a number that is not 1-12.

   A primary missing from the TAGS line is added to it, and the record flags it. There is no retry, one call per
   attempt, as for the judge.
9. **Milestone M2.** PLAN §13's M2 line budgets the tagger, and decisions 2026-11-11 count it among "M2's remaining
   paid items" (also the m3-budget record's "approved M2 items still to spend"). The researcher may prefer M3.
10. **The run's own cap** is `run_cap_usd` $33.02, the committed upper bound kept back for the tagging (decisions
    `:7614`). It sits beside `--max-usd`, which keeps the gates' meaning. It is checked before every try, in front of
    the gates' hard guard: the tagger wraps the session's `Budget.before_call`, which every try calls, so that
    `gates/` stays unchanged. It reads the run's spend from the ledger, so every try counts, a unit that paused
    included. The check and the guard's register of tries in flight are one step under a lock, so two workers cannot
    both pass on the same room.
11. **The approval is a committed constant plus a flag** (the gates' rule, after the review). `APPROVED_PROMPT_VERSION`
    in `analysis/strategy_tag.py` was `None` until the researcher approved the texts (2026-11-29, item 1); the
    spot-read build's PR, which the researcher merges, sets it to `44afcc06…`. `--approved-prompt` must name the
    same version as a second check, and both are recorded in every session's `meta.json`. The gate prompts' own
    approval flag is untouched. *A known wart:* the call folders' `request.json` are written by `gates/paid.py`
    unchanged, so their `prompt_version` field holds the gate prompts' version. The tagger's version is in the run's
    params and in every unit record (`tag_prompt_version`).
12. **The smoke's fixed set:** run `pilot-luna-20261010` (the luna pilot under the grid's predict-headroom rule, pilot
    namespace), the 4 loops of `harness/configs/m1-pilot-luna-h80-stage1.txt` (one per pilot instance), and the 10
    attempts per loop with the smallest sha256 under `bottomless-strategy-tag-smoke-v1`: 40 calls. Its pack goes in
    `results/raw/transfer/strategy-tag/smoke/`. A smoke refuses anything but pilot-namespace loops, and a pack already
    there unless it was made from that config and loop list.
13. **The order of work** (`ordered`; changed for the researcher's approval of 2026-11-29, item 2: "the run tags those
    50 loops first, so the file is ready early in the run"): whole loops, each loop's attempts in order.
    - First the spot-read's 50 drawn loops (`spot_loops` of the same packs, under
      `bottomless-strategy-tag-spotread-v1`), in the draw's order.
    - Then every other loop, in sha256 order under `bottomless-strategy-tag-order-v1`, as before.
    - The order depends on the design only, never on a record or a tag. A stop at any point still leaves finished a
      set of loops that depends on no record.
    - The smoke's fixed sample (`smoke_sample`) is unchanged: it is drawn per loop and listed by unit, whatever the
      order of the loops. A test checks it against the old order and by hand.
14. **The spot-read** (as the researcher approved it on 2026-11-29, item 2): a "trajectory" is a loop.
    - **The loops:** the 50 loops with the smallest sha256 under `bottomless-strategy-tag-spotread-v1`, drawn from all
      400 (`SPOT_TRAJECTORIES`, `spot_loops`).
    - **The attempts:** in each drawn loop, the 10 attempts with code with the smallest
      sha256(`bottomless-strategy-tag-spotread-attempts-v1` | run | loop | attempt), listed in attempt order
      (`SPOT_ATTEMPTS`, `SPOT_ATTEMPT_SEED`, `spot_attempts`, drawn as `smoke_sample` draws). A loop with fewer than 10
      shows all of them. That is about 500 rows.
    - Neither draw depends on anything in a record.
    - **Each row** has a stable row id, `<run>/<loop_id>/a<attempt, 4 digits>`, its summary line, the primary tag, the
      other tags, and the diff (folded). It shows no score, outcome or accept flag.
    - **The verdicts:** for each row, `agree` or `disagree` and an optional note, in a verdict file in the gitignored
      `drafts/` folder that only the researcher opens (command 8). `spotcount` reads it in code and prints only the
      counts (command 9). No tag-based figure is made until the researcher is satisfied.
    - **Claude's details** (not in the approval): `spotcount` finds the file's columns by the header's names
      (`row_id` and `verdict`, once each, else it refuses), reads a byte-order mark or CRLF line ends as a spreadsheet
      program may save them, and skips a line whose every field is empty. It also checks that the run tagged these
      packs, as `spotread` does, and its output file carries the metadata fields that apply (command 9).
15. **Workers:** at most 3 on the N100 (amendment B13's gate limit). Anthropic's own limit is 4.
16. **Sessions:** `--max-minutes` (default 24) is checked between calls, and `--sessions N` runs sessions back to back
    in one detached process. Each session has its own budget check and costs.csv row. Before each later session, a
    STOP file ends the series (`stopped by request`; the file is left, since the next session's start would delete it),
    and a refusal of that session ends it with a `refused` entry and the refusal's text. The review suggested
    `stopped: budget` for a planning refusal; Claude used one `refused` entry for any refusal, because a refusal's
    cause can also be the paid lock or the run lock, and its text says which.
17. **The pack format:** one zip of per-loop JSONL files plus a JSON manifest (each loop's sha256, attempt numbers and
    reply failures left out, and the zip's), not T2's tar and CSV manifest. The zip's bytes hold no time stamp, so the
    same records give the same zip. The format is version 2 (the reply-failure count was added); no real pack exists
    yet.
18. **`status --record`** writes the committed operational record `results/strategy-tag/<run id>/meta.json`.
19. **The PREREG guard:** both the smoke and the run on real records need `--prereg-version` naming the frozen,
    committed PREREG.md.
20. **The smoke before the run** (`check_smoke`, after the review). A run on real records needs `--smoke-run <id>`, and
    refuses unless that run folder holds this tagger's smoke with:
    - the same prompt version and settings;
    - the pack of `pilot-luna-20261010` made from the smoke's config and loop list, under the run's data key;
    - a session that completed;
    - all 40 attempts of the fixed sample tagged.

    It reads the smoke's `meta.json` and its unit records' prompt version, never a tag.
21. **What counts as test data** (after the review). The checks for real records are skipped only if the manifest names
    the public test key, no pack is of `m2-f1-grid`, `m2-d2` or `pilot-luna-20261010`, and no loop is in the main
    namespace. *A deviation from the review:* it asked to exclude the pilot namespace too, but every SCM loop is in
    `main` or `pilot` (`bottomless.draws.NAMESPACES`), the tests' own included, so that rule would leave no test data.
    The pilot run the tagger reads for real is excluded by name instead.

## Open questions for the researcher: all answered (2026-11-29)

The researcher answered on the approval page, section 21, on 2026-11-29 between 01:56:07 and 01:56:45 UTC; questions 2
and 4 were not on the page and are recorded as Claude's choices (decisions log, 2026-11-29).

1. **Approve the prompt** (version `44afcc06…`), or say what to change. *Answered (page section 21, item 1):* approved
   as written. The spot-read build sets `APPROVED_PROMPT_VERSION`.
2. **M2 or M3** for the costs.csv milestone (choice 9). *Claude's choice (2026-11-29):* M2, as PLAN §13 and the
   committed settings give it.
3. **The spot-read has no pass rule in PREREG.** Claude's reading was: the researcher reads the 50 trajectories and
   notes the tags they disagree with, and no tag-based figure is made until the researcher is satisfied; the researcher
   might want a rule, a record of the verdicts, or fewer attempts per trajectory (50 loops come to about 5,000 or more
   rows). *Answered (page section 21, item 2):* 50 loops drawn by a fixed seed, but only 10 attempts of each, also
   drawn by a fixed seed (about 500 rows); for each row, agree or disagree with a note, in a verdict file in `drafts/`
   that only the researcher opens; a committed command that prints only the counts; no tag-based figure until the
   researcher is satisfied; the run tags those 50 loops first. Built as choices 13 and 14 and commands 8 and 9. There
   is still no pass rule: the researcher decides when they are satisfied.
4. **Whether the grid's pack is made on the N100** from the copy already there (Claude's proposal). The alternative is a
   pack on the 285H as well, and a larger copy. *Claude's choice (2026-11-29):* the N100's copy, placed for the
   strategy audit (command 3).
5. **Reply failures left out** (choice 2): keep them out, or tag them from the stored replies' code blocks.
   *Answered (page section 21, item 3):* they stay out, as built; no change.

The page's item 4 (matplotlib for the figures) is not this tool's; item 5 confirmed the spend (above), with no code
change.

## The review's 10 points (main session, 2026-11-26), and what changed

1. `run` on real records requires a finished smoke (`--smoke-run`, choice 20).
2. A committed `APPROVED_PROMPT_VERSION = None`; paid smoke and run refuse unless it matches (choice 11).
3. The `--max-usd` recipe is corrected (recorded + run cap + one session's reservation), sessions are 2,000 attempts,
   and a later session's refusal ends the series cleanly with the earlier results printed.
4. A STOP file between sessions ends the series and is left in place.
5. Choice 2 is rewritten: every reply-stage failure is left out, and `status` counts them.
6. The run cap reads the ledger (every try) and is checked before every try (choice 10); the wording above is exact.
7. `PROMPT_VERSION` hashes the rendered system and user text as well as the templates.
8. The test-data exemption refuses the real runs by name and main-namespace loops (choice 21, with its deviation).
9. `smoke` checks an existing pack against the smoke's config and loop list.
10. A missing `train.py` raises a clean `EditDamaged` (`REFUSED: ...` on the command line).

## What the tests cover, and what they could not

`tests/test_strategy_tag.py` (48 tests, synthetic records only: two scripted F1 loops on the public test key, the fake
sandbox, a scripted urlopen, no key, the repository's costs.csv never written; and, for the spot-read build, packs and
run folders written by hand with made-up lines and tags):
- the approval: `PROMPT_VERSION` equals the committed `APPROVED_PROMPT_VERSION` and the literal `44afcc06…`, and the
  settings file's sha256 is unchanged;
- the spot-read build, on 70 hand-made loops in two runs: the run tags the 50 drawn loops first in the draw's order
  and the other 20 in their old relative order, each loop's attempts in order, whatever the packs' order or the lines'
  content; the smoke's fixed sample is unchanged (against the old order and by hand); 10 drawn attempts per loop in
  attempt order, all of them in a loop with fewer; the row ids; `spotread` refuses while a drawn attempt is untagged
  but not for the drawn loops' other attempts; the verdict file's exact bytes, and a filled-in one kept, never
  overwritten; `spotcount`'s counts (case, spaces, a byte-order mark, CRLF, notes with commas, quotes and a line
  break), its output's fields, and no note, tag, row id or row content in it; each refusal (a missing, unknown or
  duplicate row, another verdict, several at once, no such header, not UTF-8, no file, other packs, a bad run id),
  with no note or verdict text in the message and nothing written; both commands through the CLI, `spotcount`
  printing exactly four lines;
- the twelve tags against `PREREG.md`; the settings against the judge's and the canonical file; the pinned-settings
  refusal; the grid's, D2's and the smoke's configs give 360, 40 and 4 loops in scope;
- the input: exactly the attempts with code (valid and failed, the reply failures left out and counted); each diff
  equal to the harness's own `diff.patch` with neutral names; a planted score redacted in code and summary (whole numbers
  only); no shown score anywhere in a pack or manifest;
- the messages, the prompt version (its coverage of the text as sent), and 16 reply cases (valid, markdown,
  unparsable, several primaries, no tags, unknown tag, primary added);
- the pack: the pack and place round trip; byte-identical repacks; a tampered zip, manifest or loop file; a
  missing, unfinished, gapped or changed loop; a missing `train.py`; a record without code that is no reply failure,
  and a reply failure that records code; a loop behind a junction, and the same junction dangling; a 285H spec;
- the run: every refusal before any request or run folder (no `--paid`, no or a wrong approval, a dirty tree, no or an
  unpinned model, too many workers, a loop run's id, two packs of one run, the planning guard, the paid lock, no key);
  the committed approval (unset or another version refuses the run and the smoke); what counts as test data (the real
  runs by name, main loops); real-records refusals (wrong runs, unpinned settings, no PREREG, the grid's and D2's
  configs, no or a wrong `--smoke-run`); the smoke check (the finished smoke passes; other settings, key, sample size,
  run, config, loop list or texts, an unfinished smoke and a tagging run are refused); a hard kill after a stored
  response and the resume without a second payment; an unparsable reply counted and not asked again; the run's own cap,
  also across sessions, and before every try in front of the guard; back-to-back sessions, the time limit, a STOP file
  between sessions, a later session's refusal and a first session's; costs.csv rows per session with nothing per loop;
  the key in no written file; Haiku on Anthropic's Messages API with the judge's payload and prices;
- the output: the status fields are a fixed list with no tag or text; the CLI (run and status); the smoke's fixed
  sample, rebuilt by hand, and a stale smoke pack refused; the spot-read draw, its refusal while untagged, and no score
  in its page.

They could not cover:
- real records (the pilot's, the grid's, D2's) and the archive drive's own junctions;
- the real API and Haiku's real replies to this prompt, its cost per call, and the throughput;
- the frozen PREREG's acceptance on a real run, and a real smoke passing `check_smoke` (only the refusals on real
  records are tested);
- two workers racing at the run cap (the lock is reasoned, not tested).

**Results:**
- *First version* (the N100, 2026-11-26, after the anchor ended; single-threaded): `tests/test_strategy_tag.py` 37
  passed (61 s); the directly affected existing tests, run together, 70 passed in 272 s (`test_m3_gate_settings.py` 5,
  `test_prereg_freeze_record.py` 13, `test_strategy_audit.py` 23, `test_gates_llm.py` 29).
- *After the review's fixes* (the N100, 2026-11-26; single-threaded): `tests/test_strategy_tag.py` 40 passed (97 s),
  after one fix to a new test's own setup (it read the proposals file while an earlier step's gap was still in it);
  the same four existing files, run together, 70 passed in 311 s.
- No existing file was changed. The full suite was not run.
- *The spot-read build* (the N100, 2026-11-29, in a helper's worktree; single-threaded): `tests/test_strategy_tag.py`
  48 passed (52 s). Only that file was run. The build changed `analysis/strategy_tag.py`, this file and the tests
  only; `analysis/strategy_tag_settings.json` and the prompt's texts are byte-identical.
