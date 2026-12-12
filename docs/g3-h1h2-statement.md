# The H1/H2 version statement (G3)

*Claude's statement under `docs/g3-runbook.md` section 1 item 2, committed with G3's pre-run entry (2026-11-27). `analysis.g3_h1h2 run` takes this file as `--statement` and its sha256 as `--statement-sha256`; it checks the sha256 and that the file is committed unchanged, and does not interpret its words (`docs/g3-interface.md` 4.2). `<C>` below is `c0d78393d17212f23bffcb8986386eb8e1f34926`, the commit at which both independent checks ran: the first covered every claim [C1]-[C18], the second re-checked the revised parts, and the last cell-wording corrections had no third check. The pre-run entry records both checks, and links `<C>` to the run's commit by item 1's code line from `3402297` together with the empty diff from `3402297` to `c0d7839` over `analysis`, `harness`, `gates`, `bottomless`, `controls`, `real`, `tests`, `pyproject.toml`, `uv.lock` and `PREREG.md`. "decisions `:N`" is a line of `results/decisions.md`. It states no H1/H2 value and reads no record.*

## The statement

**No amendment after the freeze, entries 23-38 of `PREREG.md` section 11 (version
`df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`, which replaces the frozen
`e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c`; `PREREG.md:1484`; decisions `:7436`), changes H1/H2's
computation or inputs.** G3 reads H1/H2 from the same loop records as G2's run, through the same loop-reading code and
the same frozen estimators, with the same seeds, under rules unchanged for H1/H2, on the same machine. The harness
changes of entry 34 (#186), and every other code change merged since G2's run commit `ee37851`, do not reach that computation or those
inputs, for the reasons below.

**Words.** *H1/H2* is the three primary tests `h1_slope`, `h2_share` and `tpe_contrast` (interface 4.1 `:234-240`,
7.1-7.3 `:620-653`). *Computation* is the code from the loop records to those tests' evidence: the loop-reading chain,
the frozen estimators and the mixed fits. *Inputs* are G2's selected loops' records (and the C2 loops G2's item D reads
for its done line), and the run configs that define the designed loop sets.

---

## A. What G2 ran, and what G3 runs

- **[C1] G2's run.** H1/H2 Part B ran on the 285H at `ee3785157d99a31d8dc832b15e0769e15a4e1722` on 2026-11-09, from
  about 03:11 to 03:22 UTC, under the frozen PREREG (decisions `:7061`; its launch, decisions `:5893`; the child's command, `:5898`; `states`, `:5875`). Its `states`
  repeat (run id `m2-h1h2-interim-2`, decisions `:6421`; the run kept `m2-h1h2-interim`, `:6422`) printed item D's four lines true, and its loop list's sha256 was the pinned `d966609f…` (decisions `:7065`;
  the lines in full, decisions `:5879-5883`). Its held results are `h1h2.json` `6313ce10…` and `sensitivity.json`
  `618e69ee…` (decisions `:7064`).
  - *Check:* read decisions `:5869-5886` and `:7057-7065`. True if they say so.
- **[C2] G3's run.** The G3 H1/H2 module (`analysis/g3_h1h2.py`) takes G2's selection exactly: `m2-f1-grid` at
  n ∈ {200, 2,000, 20,000} (namespace main, F1, D1, K = 100, proposer `luna-flex`, requested model exactly
  `gpt-6-luna`: 360 loops) and `m2-controls`' C3-TPE loops at n = 200 (120 loops); it reads no run-id list (interface
  4.1 `:234-240`; decisions `:4315-4327`). It builds the loop rows by G2's chain (interface 4.5 `:355-358`; 3.1
  `:187-194`) and recomputes the three tests at B = 20,000 with G2's seed parts and the three mixed fits (runbook
  `:136-137`). It runs on the 285H, where G2's ran (decisions `:8470`: the main session's answer "that G3 runs on the
  285H as G2 did").
  - *Check:* the module's selection constants and seed parts against interface 4.1 and 9 `:783-785` (reading
    `analysis/g3_h1h2.py` is allowed to the checker: the blind-authorship rule binds changes, not reads, decisions
    `:5990-5994`). True if they match.

## B. The inputs

- **[C3] Every selected loop was done before any of entry 34's code was on `main`.** The `states` repeat of
  2026-11-09 printed all 360 grid loops and all 120 C3-TPE and 120 C2 loops at n = 200 done (decisions `:7065`). #186,
  which brought entry 34's four changes, merged on 2026-11-16 at 00:12:23 UTC as `aedeeba` (decisions `:7449`; git gives the commit time 00:12:22 UTC;
  `PREREG.md:1682-1690`). So no selected loop ran a step under entry 34's harness, and their specs keep the science
  hashes pinned at the freeze (`PREREG.md:1712`; entry 32: "the greedy partners pin `943dfceb…`", `PREREG.md:1645`).
  - *Check:* the two decisions lines and `git log -1 --format=%cI aedeeba`; and, in `harness/runner.py`, that a loop
    whose `loop.json` says done is skipped on a resume and its records are not rewritten. True if the done line
    predates the merge and the runner skips done loops.
- **[C4] The chain reads records; it recomputes none, and reads no score array.** Of each loop it reads `spec.json`,
  `loop.json`, `proposals.jsonl` and `sandbox_check.json`, and of each run `ledger.jsonl` and the committed
  `meta.json`, `partition.json` and `sessions.jsonl` (`analysis/loop_summary.py:5-7`, `load_run` `:188-214`,
  `sandbox_check` `:533-547`). The per-row arrays reader `LoopLog.arrays` (`:143-149`) is called nowhere in
  `loop_summary.py`, and the chain passes no reference pairs (`loop_row(..., {})`, interface 3.1 `:192`), so no
  `results/ref-hpo/` file is read. So the move of the 285H's prediction files to the archive drive (a "Not
  amendments" bullet, `PREREG.md:1479`: "no science file or analysis changes") does not reach the inputs.
  - *Check:* grep `\.arrays(` and `arrays_path` in `analysis/loop_summary.py`, `analysis/inference.py`,
    `analysis/h1h2.py` and `analysis/g3_h1h2.py`; and confirm `controls/sandbox_check.py`'s `pending` reads only the
    check's own files. True if no function of the chain reads a score-array or prediction file.
- **[C5] Records added to the same runs after G2's run are not selected.** `m2-controls` ran further control
  sessions after 2026-11-09 and ended on 2026-11-14 (decisions `:7374`, heading), before #186. Their loops are of
  other kinds or n, which G2's selection leaves out by spec fields before any value is computed (decisions
  `:4309-4310`, `:4325`). The run's committed `meta.json` and `sessions.jsonl` grew, and so may its `partition.json` and raw ledger, neither of
  which feeds a value of H1/H2 (`partition.json` only decides which loop folders are opened; the ledger feeds cost
  fields and the models stop check). The chain copies into a row only three git-state fields, a commit string and two
  booleans, all from `meta.json` (its start block and `final.sessions`; `loop_summary.py:550-560`, `:583-584`), which `inference.reads` does not use
  (interface 3.2 `:207-221`). This is not an amendment; it is stated so that no input change goes unnamed. Check 3
  (the recomputed `tests` block equal to G2's, interface 4.3 `:283-287`) would show any effect after the go.
  - *Check:* the decisions lines; `loop_summary.py:563-653` for which fields of `meta.json` and `sessions.jsonl` enter a
    row; `inference.reads` (`analysis/inference.py:608-641`) for which row fields it reads. True if none of those
    fields feeds a value of H1/H2.
- **[C6] The run configs that define G2's designed loop sets are unchanged:** `harness/configs/m2-f1-grid.json` and
  `harness/configs/m2-controls.json` (decisions `:4325`; interface 4.1 `:238`).
  - *Check:* `git diff --quiet ee37851 <C> -- harness/configs/m2-f1-grid.json harness/configs/m2-controls.json`, with
    `<C>` the run's commit. True if empty.

## C. The computation

- **[C7] The frozen estimators are byte-identical to the freeze.** `analysis/inference.py`, `mixed_model.py`,
  `loop_summary.py` and `loop_replay.py` equal `PREREG.md:1155`'s sha256s: A2's `register` line, A6's `pre-eval` line
  (the A5+A6 entry, "the four frozen analysis files equal PREREG's sha256: true"), and A8's `post-eval` line (#67
  7212909714, step 8; the A7+A8 entry). G2's
  runner `analysis/h1h2.py` is unchanged since `ee37851` (it is pinned there, runbook `:386`; any change to it needs a
  fresh blind session, decisions `:5990-5994`).
  - *Check:* `git diff --quiet ee37851 <C> -- analysis/h1h2.py analysis/inference.py analysis/mixed_model.py
    analysis/loop_summary.py analysis/loop_replay.py`. True if empty.
- **[C8] The module is the one the blind author wrote.** `analysis/g3_h1h2.py` and `analysis/g3_fixture_check.py` (and
  their tests) on `main` equal the `g3/h1h2-module` head `87f0170` (FACTS of the brief; decisions `:8480`, `:8500`).
  - *Check:* `git diff --quiet 87f0170 <C> -- <the module's four files>`. True if empty.
- **[C9] The chain's import closure is known.** Measured at `<C>` by building the loop rows of A11's generated fixture
  (`results/raw/g3-a11/fixture`) through the module's chain, then listing the repository files in `sys.modules`:
  - **Loaded on importing `analysis.g3_h1h2`:**
    - `analysis/`: `contention_rules`, `g3_h1h2`, `h1h2`, `inference`, `loop_summary`, `mixed_model`, `post_freeze`;
    - `bottomless/`: `__init__`, `components`, `detach`, `draws`, `risk`, `scm`, `seeds`;
    - `controls/`: `__init__`, `sandbox_check`;
    - `harness/`: `__init__`, `config`, `cvwrap`, `evaluator`, `extract`, `loopscore`, `machines`, `mounts`, `prompt`,
      `proposer`, `records`, `rules`, `sandbox`, `seeds`, `slots`, `streams`.
  - **Added by `harness.runner`** (`loop_summary.committed` imports it lazily, `loop_summary.py:1244`): `gates/__init__`,
    `gates/prereg`, `harness/budget`, `llm`, `llm_wire`, `loop`, `providers`, `runner`, `starter`. The module's
    clean-tree check adds `harness/gitstate`. The six statistical calls add nothing.
  - **Repository functions the chain calls while building rows** (outside the four frozen files and `h1h2.py`, which C7
    covers):
    - `harness/config.py`: `LoopSpec.from_json`, `to_json`, `loop_id`; `ProposerSpec.from_json`, `validate`;
      `experiment_key`, `experiment_key_id`; and, through G2's design check (`h1h2.design` → `load_config`),
      `load_config`, `parse_config`, `_settings`, `_group_loops`, `_machine_settings`, `resolve_full_scoring`,
      `is_real_namespace`, `_as_list`, `_int`, `_num`, `_subdict`;
    - `harness/machines.py`: `profile`, `spec_fields`, `scale_seconds`, `scale_predict_time`, `Profile.reference`;
    - `harness/prompt.py`: `check_figures`, `budget_figure`, `machine_figure`, `speed_figure`, `headroom_percent`,
      `max_prompt_bytes`, `utf8_len` (through `load_config`);
    - `harness/records.py`: `read_json`, `read_jsonl`, `lock_holder`, `_read_lock`;
    - `harness/rules.py`: `read_at_K`, `is_gated` (the latter through config parsing; it returns False for F1, F0, F3);
    - `harness/runner.py`: `key_names`, `scrub_keys`, `scrub`, `scrub_all`;
    - `controls/sandbox_check.py`: `pending`;
    - `analysis/post_freeze.py`: `FROZEN_PREREG_SHA256`, `FREEZE_RECORD`, `_sha_file` (constants and a hash helper).
  - Every other file listed is imported only: no function of it is called by the chain. No `LoopLog.arrays` call, no
    `harness/realdata.py` or `harness/gated.py` import, and no `gates/` file but `__init__` and `prereg`.
  - *Check:* the measurement above, repeated at the commit the entry is written on, or a `git diff --quiet` from
    `<C>` to that commit over the files listed here. True if the closure is as listed.
- **[C10] No function in C9's closure changed behaviour between `ee37851` and `<C>`.** The changes expected there are
  entry 34's (section D), #180's real-data hunks in `harness/config.py` and `harness/runner.py` (row D7), the
  spend-cap constant of M3 day (`harness/llm.py:90`, `APPROVED_USD`; decisions `:7565`), and `analysis/post_freeze.py`'s
  `PREREG_CHAIN` entry for `df9d9b61…` (#213; the H1/H2 path reads only `FROZEN_PREREG_SHA256`, `FREEZE_RECORD` and
  `_sha_file`; the file's sha256 is `6586f922…`, decisions `:7467` and A2's registration). The new
  `analysis/g3_h1h2.py` is on the computation's path too; C2 and C8 cover it.
  - *Check:* `git diff ee37851 <C> -- <every file of C9's closure>`; for each hunk, name the function it is in. True if
    no hunk is inside a function the chain calls (C9), or the hunk changes nothing those functions return for a spec,
    record or line written before 2026-11-16, with the reason stated. Attach the hunk list.
- **[C11] A spec written before #186 parses, and keys, the same.** `LoopSpec.from_json` is `cls(**o)`
  (`config.py:403-406`); `to_json` leaves out a null optional, pinned or machine field, "so a spec without it is byte
  for byte the spec written before it existed" (`:392-400`); "An SCM config parses, pins and hashes as before"
  (`:17-19`). `inference.reads` keys a loop's cell on (namespace, instance_id, draw) (interface 3.2 `:221`), not on the
  experiment key.
  - *Check:* in `config.py`'s diff, every field added to `LoopSpec` or `ProposerSpec` has a default and is left out of
    `to_json` when null; none is removed or renamed; `KEY_EXCLUDED` and `PROPOSER_KEY_EXCLUDED` are unchanged. True if
    so.
- **[C12] `scrub_all` changes strings only.** It replaces key values and the home path inside strings and passes
  numbers through (`runner.py:240-265`); every value H1/H2 reads is a number, apart from the id and key strings rows are keyed on and the booleans `done` and
  `truncated`, which `scrub_all` passes through unchanged (interface 3.2 `:207-221`). The home path is
  the 285H's in both runs (C2).
  - *Check:* the diff of `scrub_keys`, `scrub`, `scrub_all` and `key_names` (`runner.py:233-265`). True if every change
    acts on strings only.
- **[C13] The packages.** Not an amendment. Check 1 of runbook item 2 (the fixture check, interface 4.5 `:343-367`)
  printed `loop rows equal under both checkouts: true` and `synthetic bootstrap replicate hashes equal under both
  locks: true` at A2, with `ee37851`'s `uv.lock` on one side and the G3 code's on the other (git log `fa2211d`; the A2
  entry). After the go, checks 2 and 3 compare the recomputed replicate hashes and `tests` block with G2's held files
  exactly (interface 4.3 `:279-287`).
  - *Check:* `git diff --stat ee37851 <C> -- uv.lock pyproject.toml`, naming any version change of numpy, scipy or
    threadpoolctl; and the A2 entry's two lines and its two checkouts' commits. True if A2's lines are true and its
    checkout-b has `<C>`'s code tree for H1/H2's path (`git diff --quiet <A2's checkout-b> <C> -- <C9's closure>
    pyproject.toml uv.lock`; any file merged since A2 outside that closure, for example Gap 6's
    `analysis/g3_cost_check.py` and `analysis/g3_screen.py` once merged, is named and set aside).
- **[C14] The seeds.** H1/H2's streams are `("inference", "h1-slope")`, `("inference", "h2-share")` and
  `("inference", "paired", "O_SU", 1.0, "h2-tpe")` after the base 20261016, at B = 20,000 (interface 9 `:783-785`,
  6.1 `:496-503`), in the frozen `inference.py` (C7). Entry 34's seed change, #181's opening of
  `harness.seeds.draw_rng` to the namespace `real` (`PREREG.md:1683`), acts when a new loop's draws are made, not when
  records are read; G2's loops are in namespace `main`, and their draws were made before (C3).
  - *Check:* the checker runs no `analysis.g3_h1h2` command. The main session gives it one generated file as the one
    allowed `results/raw` read: `results/raw/g3-h1h2/dry-g3a11-1/h1h2_g3.json`, from A11's dry run on generated
    loops, and its `seed_parts` (interface 4.4 `:318`). Also `harness/seeds.py`'s diff. True if the parts equal
    interface 9's and the diff touches no function C9 names.

## D. Entry 34's harness changes, one by one (`PREREG.md:1682-1714`)

Entry 34 "is a record, and it changes no rule" (`PREREG.md:1682`). Its changes, with whether they reach H1/H2:

| # | Change (`PREREG.md`) | Files | Reaches H1/H2's computation? | Reaches its inputs? |
|---|---|---|---|---|
| D1 | #181: `harness.seeds.draw_rng` opened to namespace `real`; the real-data leak words; 7 red-team probes (`:1683`) | `harness/seeds.py`, `harness/mounts.py` (`:1704`: `mounts.py:27, 39`), `harness/redteam/`, `harness/realdata.py` | No: the chain calls no draw or mount function; `seeds.py` and `mounts.py` load as imports only, through `config.py`, `rules.py`, `loopscore.py`, `evaluator.py`, `streams.py`, and through `harness.runner` `starter.py` and `loop.py` (C9) | No: no G2 loop drew data after #186 (C3) |
| D2 | #183: the gated arms, with `harness/gated.py` and a `gated_path` probe (`:1684`); entry 32's split (`:1638`: `GatedGreedy`, `gate_verdict`, `replay_accepts`, `rules.py:207-316`; `config.py:174-178`); the `+gated` science hash (`:1645`; `config.py:848`, `:871-900`); `prompt.py`'s `settings_from_spec` only (`:1700`) | `harness/rules.py`, `harness/gated.py`, `harness/config.py`, `harness/prompt.py`, `harness/records.py`, `harness/runner.py`, `harness/loop.py` (its science hash moved with `seeds.py`, `prompt.py` and `rules.py`, `:1692`), `harness/redteam/attacks.py` and `run.py` (the `gated_path` probe), `analysis/gated_summary.py` (new) | No (C10, C11): of the functions the chain calls (C9), #183 changed `_settings` (`ARMS` → `ALL_ARMS`), `_group_loops` (`ALL_ARMS` and the gated-proposer check) and `resolve_full_scoring` (the gated fallback) in `config.py`, and added `rules.is_gated`. For G2's configs, both naming arm F1 only, each returns as before; the rest of the gated-arm code is new classes, constants and branches a G2 spec never takes | No: gated loops are other runs (`m3-online-confirmation`, `m3-real-online`), out of G2's selection by arm (`:1643`) |
| D3 | #184: the gates' real-data path, entry 33 (`:1685`, `:1648-1680`) | `gates/common.py`, `replay.py`, `occam.py`, `judge.py`, `evaluate.py` | No: the H1/H2 chain imports no `gates/` file but `gates/__init__.py` (unchanged) and `gates/prereg.py`, for the PREREG check only (C9), neither among entry 33's files (`:1656`) | No |
| D4 | #209: the git-state check lists the repository root without walking every ignored folder, "by the same rule" (`:1686`) | `harness/gitstate.py` (infra hash only) | No: it decides the clean-checkout check's flags, not a row | No |
| D5 | The hashes that move (`:1690-1698`): draw-cache, every kind's science hash (among them `llm` `943dfceb…` → `4395d93eb58229df35437bda8421411bd8b94839558d261eaecf43b636e7c059`, `:1693`; G2's loops keep `943dfceb…`, `:1712`), red-team, `gates/` tree, infra | — | No: each is a hash over a file set, recorded for new loops; G2's loops keep their pinned hashes (`:1712`) | No |
| D7 | #180, the Bottomless-real data source, merged after `ee37851` and before G2's run on 2026-11-09 (with entry 35's `check_specs`) | `harness/config.py`, `harness/runner.py`, `harness/realdata.py`, `real/delta.py` | No: its `config.py` hunks sit in `_group_loops` and `parse_config`, which the design check calls, and add `is_real_namespace`, which `parse_config` calls; for G2's namespace-main configs the real-namespace branches are not taken and `is_real_namespace` returns False (C10). Its other hunks (`has_real_data`, `_real_delta_csv`, the science-file lists, `runner.py`'s real-data functions) are not called; `realdata.py` and `real/delta.py` are not imported (C9) | No: real-namespace loops only |
| D6 | The re-pinned tests (`:1708-1714`) | `tests/test_m2_configs.py`, `tests/test_prereg_freeze_record.py`, `tests/test_post_freeze.py`, `tests/test_b1_check.py`, `tests/test_spotcheck.py` | No: tests | No |

- **[C15] D1-D7 are as stated.**
  - *Check:* `git log --first-parent ee37851..<C> -- harness/` and the diff per file; true if every harness change is
    one of D1-D7 or the spend lines of C10, or one of these: new files under `harness/configs/` that no G2 loop's spec
    names (the M3 configs and gate settings, the bars file of #205); `harness/realdata.py` (entry 35, the real namespace
    only); any other hunk, each named and judged under C10. And D2's hunks in `rules.py` and `config.py` meet C10 and
    C11.

## E. Entries 23-38, one by one

Each entry states its effect on the evaluator (B7); none states one on H1/H2, so each is read here.

| Entry | What it changes (`PREREG.md`) | H1/H2's computation | H1/H2's inputs |
|---|---|---|---|
| 23 | M1's cap, $70 then $110 (`:1486-1492`) | no | no |
| 24 | M2 started before the OSF confirmation was on record (`:1494-1499`) | no | no |
| 25 | GLM-5.3 at effort low (`:1501-1512`) | no | no: GLM-5.3 loops stay out of H1/H2 (`:1127`) |
| 26 | B1-B12, the gate-evaluation and reporting texts (`:1514-1545`): "None changes a hypothesis, an estimand or the Holm/BH rule" (`:1517`). B4's rounding covers the top-2 rule, H3 and τ only (`:1528`). B7 makes the rules in force at the read those of `df9d9b61…` (`:1535`), hence section F | no | no |
| 27 | the shared loop sample printed late (`:1547-1551`) | no | no |
| 28 | B13 and C: gate workers and per-session gate cost rows (`:1553-1567`); merged as #145 (`c5e218d`) before `ee37851`, so G2's run had it; "science `943dfceb…` and red-team `eae5b62f…` unchanged" (`:1560`) | no | no |
| 29 | the descoping time trigger retired; C5 under F0 dropped (`:1569-1593`) | no | no: no H1/H2 loop is dropped |
| 30 | M3's pilots folded into the blocks; the rerun rule (`:1608-1628`) | no | no: M3 loops only |
| 31 | online, a gate failure is a gate rejection (`:1630-1635`) | no | no: gated arms only |
| 32 | the online gated arms as built (`:1637-1646`) | see D2 | no: "Their arm names keep them out of every reader that takes arm F1" (`:1643`) |
| 33 | the gates' real-data path (`:1648-1680`) | no (D3) | no: real-data loops only |
| 34 | M3's code hashes, the red-team re-run, the re-pinned tests (`:1682-1714`) | see D1-D7 | no (C3) |
| 35 | real-data scoring where the prefix is the whole pool (`:1716-1722`); `harness/realdata.py`'s `check_specs` | no: `realdata.py` is a real-namespace science file (`config.py:841-842`), not in C9's closure | no: real loops only |
| 36 | the budget rule's input (`:1724-1729`) | no | no |
| 37 | K = 300's first 4 loops inspected in flight (`:1731-1737`) | no | no: K = 300 loops stay out of H1/H2 (`:1127`) |
| 38 | the real-data V′ placebo's estimator, `analysis/vprime_real.py` (`:1739-1761`): "No harness file, no `gates/` file and none of section 8's four hash-frozen analysis files changes" (`:1759`) | no | no |

- **[C16] The table is right.**
  - *Check:* read each entry. True for a row if the entry names no H1/H2 rule (section F's lines), no loop of C2's
    selection, and no file of C9's closure other than as section D states.

## F. The rules in force at G3's read

- **[C17] PREREG's text for H1/H2 is unchanged by the amendment.** Under B7, the rules applied when a claim is read
  are those of the version then in force (`PREREG.md:1535`), so G3 reads H1/H2 under `df9d9b61…`. H1/H2's rules are in
  §3 (`:90-97`), §3.1 (`:123-124`, the decision rule `:129-146`), §6.1 (`:703-711`), §8 (`:1127-1132`, `:1144-1148`)
  and §9.4 (`:1198-1201`), and in the approved choices and deviations of section 11 that existed at the freeze (for
  example items 12, 13, 18-20, `:1403-1411`). Besides section 11's new block, the before-M3 amendment edited 11 lines in
  place and appended 4 "Not amendments" bullets (decisions `:7496-7498`; the bullets are `PREREG.md:1479-1482`).
  - *Check:* `git diff <the freeze commit> 58754c0 -- PREREG.md`, the freeze commit being the one whose `PREREG.md`
    hashes to `e15508966955…` (decisions 2026-10-18), and `58754c0` the commit holding `df9d9b61…` (decisions
    `:7466`). List every changed line outside the new block (entries 23-38). True if none lies in, or changes the
    meaning of, the lines above.

## G. The runbook's list: config, machines, records, rules, loop, seeds, prompt

| File | Read by the chain? | Changed since `ee37851`? | Why H1/H2 is untouched |
|---|---|---|---|
| `harness/config.py` | yes (C9), including the design check's `load_config` route | yes (D2, D7) | C10, C11: for G2's two unchanged configs (namespace main, arm F1 only) every changed function returns as before |
| `harness/machines.py` | yes: `profile`, `spec_fields`, `scale_seconds`, `scale_predict_time`, `Profile.reference` (C9) | no | unchanged |
| `harness/records.py` | yes: `read_json`, `read_jsonl`, `lock_holder`, `_read_lock` (C9) | yes (#183: `GATE_FIELDS`, `gate_counts`, `record_fields`, `new_record`, `check_record`) | none of the changed names is called (C10) |
| `harness/rules.py` | yes: `read_at_K`, `is_gated` (C9) | yes (D2) | `read_at_K` and `LoopIncomplete` are untouched; the new `is_gated` returns False for G2's arms (C10) |
| `harness/loop.py` | imported through `harness.runner` (C9), no function called by the chain | yes (D2, science hash) | not on the reading path; G2's loops ran under the frozen file (C3) |
| `harness/seeds.py` | loaded by `config.py:51`, `rules.py:38`, `loopscore.py:29` and `streams.py:49`, and through `harness.runner` by `starter.py:42` and `loop.py:99` (C9); the chain uses only the `FIT_SEED_POLICIES` constant (`config.py:107`), and calls no function | yes (D1) | C14 |
| `harness/prompt.py` | yes, through `load_config`: `check_figures`, `budget_figure`, `machine_figure`, `speed_figure`, `headroom_percent`, `max_prompt_bytes`, `utf8_len` (C9) | yes (D2: `settings_from_spec` only, `PREREG.md:1700`) | the called functions are unchanged; `settings_from_spec` is not called |

- **[C18] Section G is right.**
  - *Check:* C9's closure and C10's hunk list. True if each row holds.

## H. What this statement does not show

- It shows that the code and the rules are unchanged for H1/H2, and that the inputs are the same records. It does not
  show that the recomputed values equal G2's: checks 2 and 3, in the single run after the go, show that (runbook item 2
  `:150-154`). If either prints false, the work stops and asks before anything is read (`:160`).
- It does not cover the rest of the G3 runner, the evaluator's exports, or any test but H1/H2's three.
- It rests on git reads and code reads by one agent; it is not a re-derivation of any number (that is runbook
  section 7).
