# Sheet `spend`: the recorded API spend, the paid rows' CPU, and two budget caps (C102, C89)

For the independent re-derivation recorded in `results/decisions.md:12042-12129`. A blind writer implements
`analysis/rederive/spend.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field
names, paths, settings and file pins.

Pointers into `harness/`, `bottomless/`, `docs/`, `PLAN.md`, `PREREG.md`, `CLAUDE.md` and the named decisions lines are
for the writer. Pointers into `analysis/` (other than `analysis/rederive/`) are for the main session and for a miss
investigator only; the writer never opens them (section 9). "**[from the original's code]**" marks a choice that no
approved text settles and that this sheet restates from the original's code. A match on such a point shows only that
the original computes what its own choice says.

## 1. What it re-derives

Accounting, not an estimate: no interval, no test, no seed.
- From `results/costs.csv` (one row per paid call batch): the study's total recorded API spend; the spend booked to
  milestone M3 and to milestone M4; the strategy tagger's spend (milestone M2, experiment `gate-strategy-tag`); and the
  CPU core-hours recorded on the paid rows, rounded to whole hours (tokens C102).
- Two budget settings as the plan states them: M3's hard cap and the MVP's overall cap (tokens C89, class T).

Each row's spend is the larger of its list cost and its billed estimate; the sums run over rows.

## 2. Where it runs

**Official machine: the N100**, as the plan's table says (`results/decisions.md:12074`). No split. Reasons:
- Every input is a committed file present on both machines: `results/costs.csv`, `PLAN.md`, `PREREG.md`, `CLAUDE.md`
  and the library under `harness/`. Nothing under `results/raw/` is read.
- Both original runs were made on the N100 (`m4-spend-20261204`; `m3-budget-20261128`, whose `meta.json` records the
  N100's disk under `inputs.n100_disk.host`).

**What the N100 holds** (`ls`, names only; none of it is read by this program):
- `results/raw/`: `c5-calibration`, `diag`, `g2-n100`, `g3`, `g3-a11`, `g3-a2`, `g3-h1h2`, `g3-n100`, `g3-rederive`,
  `g3-synth`, `gates`, `llm-smoke`, `loops`, `m4`, `m4-anchor`, `m4-n100`, `m4-sonnet-readings`, `memlog`, `real-ref`,
  `ref-hpo`, `runs`, `runs-retired`, `strategy-audit`, `strategy-tag`, `transfer`.
- `results/raw/loops/`: `dryrun-20261006`, `m2-f1-grid`, `m2-strategy-tag`, `m2-strategy-tag-smoke`,
  `m3-real-greedy`, `m3-strategy-audit`, `m3-strategy-audit-pilot`, `pilot-c2-20261014`, `pilot-controls-20261010`,
  `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`, `pilot-luna-20261010`, `shakedown-20261006`,
  plus `diag-*` and `draws`.
- Pilot loops with full attempts and `arrays.npz`: `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006`. Not needed here.

**Trying the program.** The official input is itself on the N100, so a try is a run on it. The writer may run the
program but must not open its output files (`values.json`, `groups.json`) or print any sum; it checks only the console
(counts, pin and cross-check results, paths, sha256s). Format and logic are tested with `--self-test` on synthetic
files (section 8).

The shared first-stage programs (`docs/rederive/loops.md`, `edits.md`, `replay.md`) are **not used**: no token here
needs a per-loop, per-edit or replay quantity.

## 3. Inputs and formats

### 3.1 Command-line options with defaults

- `--costs`, default `results/costs.csv`: the cost ledger's committed summary file.
- `--costs-rev`, default `cfbc39bc7dcadd29c6e9f1f8f8ebe9407390c254`: the commit at which the original `m4-spend` run
  read `results/costs.csv` (its `meta.json`, `git.commit`). Used only as a fallback source of the pinned bytes
  (section 4.1).
- `--costs-sha256`, default `c9804c4435c3e41fbb9c49a8428b13bda6512d09668ce7c1137ac29afe5d9ea8` (section 3.5).
- `--plan`, default `PLAN.md`: the named source text for the C89 tokens.
- `--plan-rev`, default `b6dfbfa357ee6670ae7d6eb3d84e10e1a970d6df`: the commit of the original `m3-budget` run (its
  `meta.json`, `git_commit`), for one cross-check (section 4.7).
- `--prereg`, default `PREREG.md`; `--claude-md`, default `CLAUDE.md`: cross-check texts (section 4.7).
- `--raw-root`, default `results/raw`: accepted for the shared interface and recorded in `meta.json`; never read.

### 3.2 `results/costs.csv`

What it is: the append-only, committed file with one row per paid call batch (`CLAUDE.md`, "Paid runs"). The harness
writes it (`harness/budget.py:1-33`): a batch is one (loop, session), or for a gate run one session, and its rows are
split by (provider, model, priced tier, effort), and for gate runs by role as well.

Format: UTF-8 text, CSV with standard double-quote quoting (the `notes` column can hold commas inside quotes), LF line
ends, one header line. The columns, in order, are those of `harness/llm.py:94-97` (`COLUMNS`) and of `CLAUDE.md`
"Paid runs". Every record is one physical line in the pinned file (no quoted newline), and the pinned file ends with
LF.

Fields used:

| Field | Type | Units | Meaning |
|---|---|---|---|
| `milestone` | str | | the phase the batch is booked to, `M0` to `M4` (`PLAN.md` section 12, 13); grouping key |
| `experiment` | str | | the experiment label, e.g. a run's config name (`m3-real-greedy`) or a gate's label (`gate-strategy-tag`, `gate-judge`, `gate-occam`, `gate-strategy-audit`), or `llm-smoke`; grouping key |
| `cost_usd_list` | decimal str, may be blank | US dollars | the row's calls at list prices |
| `cost_usd_billed_est` | decimal str, may be blank | US dollars | the row's billed estimate: the sum of its ledger records' `cost_usd`, each the larger of the list cost and the provider's reported cost (`harness/budget.py:8-13`) |
| `cpu_core_hours` | decimal str, may be blank | CPU core-hours | the CPU of the committed attempts whose calls the batch holds, recorded on the batch's first row only (`harness/budget.py:13-14`); for a gate run, the CPU the gate passes for that role (`harness/budget.py:18-19`) |
| `n_calls` | int str | calls | the row's call count; only in `groups.json` |
| `run_id` | str | | only in `groups.json` notes (count of distinct run ids per group); never selects rows |

Calls of unknown cost (possibly billed, no usage reported) are already in these columns at their worst-case price
(`harness/budget.py:5-9`, `:32-33`); nothing here reconciles them.

Keys: there is no join. Rows are grouped by the `milestone` cell, and by the pair (`milestone`, `experiment`).

### 3.3 `PLAN.md` section 13 (named source text of the C89 tokens)

- Section 13 starts at the heading `## 13. Budget` (`PLAN.md:552`) and ends before the next `## ` heading
  (`## 14.`, `PLAN.md:614`).
- In it, the "Per phase" table (`PLAN.md:589-598`) has the header row `| Phase | Items | Expected | Hard cap |`
  (`PLAN.md:591`). Its row whose first cell is `M3` (`PLAN.md:596`) holds M3's hard cap in the `Hard cap` column. Its
  row whose first cell is `**MVP total**` (`PLAN.md:598`) holds the MVP's overall cap in the `Hard cap` column, as the
  first dollar figure of that cell ("… overall; binds before the per-phase caps").
- A cell may carry superseded figures struck through with `~~…~~` (the M4 row does); a struck figure is not the cap.

### 3.4 Cross-check texts and library (read, never a token's source)

- `PREREG.md:520` (section 5.5's budget rule): states M3's cap in the phrase "projects M3 above its $… cap" and the
  MVP cap in "a cap change within the $… total".
- `PREREG.md:1232` (the K6 row): "Projected MVP spend > $… after descoping".
- `CLAUDE.md`, "Paid runs": "The MVP's overall cap of $… binds first."
- `harness/budget.py:72-85`: `MILESTONE_CAPS`, the per-phase hard caps the paid path enforces, commented "PLAN §13";
  key `"M3"`.
- `harness/llm.py:500-507` (`csv_rows`: the complete rows; a torn last line without LF is not a row) and `:510-514`
  (`spent_usd(path, milestone=None)`: per row the larger of list and billed, a blank cell read as 0, summed over all
  rows or over one milestone's rows).

### 3.5 Pins

| File | sha256 | Recorded in |
|---|---|---|
| `results/costs.csv` as the original `m4-spend` run read it | `c9804c4435c3e41fbb9c49a8428b13bda6512d09668ce7c1137ac29afe5d9ea8` | `results/m4-spend/m4-spend-20261204/meta.json`, `inputs[0].sha256` (with `committed_unchanged: true`, at commit `cfbc39b…`) |
| `PREREG.md` | `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d` | both original runs' `meta.json` (`prereg.sha256`; `prereg_version`) |

When this sheet was written (HEAD `62f5a28`), the working `results/costs.csv` and its blob at `cfbc39b…` both had the
pinned sha256. `PLAN.md` has no pin in either original `meta.json`; its sha256 then was
`d1da8af15e55b4ddc3cc3a5ffc603699995a7493765a226c541c3d525854c46f` (informational: the program records the sha256 of the
bytes it reads). The `m3-budget` run also read `results/costs.csv` at `b6dfbfa…` (sha256
`7cce8020aa01edff1c477251a7d0036ad575cfdd39666c86c2a1121a7a97f62f`) for its own projection; no token here uses it.

## 4. Definitions

### 4.1 Reading `results/costs.csv`

1. Read the bytes of `--costs`. If their sha256 equals `--costs-sha256`, use them. Otherwise read the bytes of
   `results/costs.csv` at `--costs-rev` from git (`git show <rev>:results/costs.csv`); if those match the pin, use
   them and note it. If neither matches, put all five C102 tokens in `not_computed` (reason: the input pin does not
   match) and go on to the C89 tokens.
2. Decode as UTF-8 (strict). Parse with the standard CSV reader over the decoded text (no newline translation), the
   first line as the header. Refuse (C102 tokens to `not_computed`) if any of `milestone`, `experiment`,
   `cost_usd_list`, `cost_usd_billed_est`, `cpu_core_hours`, `n_calls` is missing from the header, or if there is no
   data row.
3. **Which rows count:** every data record **[from the original's code]**. The original keeps a final partial record
   when the file does not end in LF, while the library's `csv_rows` drops it (`results/decisions.md:11972`). On the
   pinned bytes the two agree, since they end in LF. Record in `meta.json`: whether the bytes end in LF, the row count
   by each reading, and whether they are equal.
4. **Refusals per row [from the original's code]:** a row whose `milestone` or `experiment` cell is empty after
   trimming whitespace is refused. A numeric cell that is blank or whitespace only reads as 0 (the same as the library's
   rule, `harness/llm.py:513`); a numeric cell that does not parse as a number, or parses as NaN, infinite or negative,
   is refused. Any refusal puts all five C102 tokens in `not_computed` with the refusal's class (no line content).
5. Numbers are parsed as IEEE double (Python `float`) from the cell text; `n_calls` as an integer.

### 4.2 A row's spend

The larger of `cost_usd_list` and `cost_usd_billed_est`, after 4.1's parsing. This is the rule the caps count
(`PLAN.md:589`: "each costs.csv row at the larger of list and billed"), the rule the reading was recorded with
(`results/decisions.md:11956`), and the library's (`harness/llm.py:510-514`). No row is reconciled or repriced
(section 3.2, last paragraph).

### 4.3 The total recorded spend (`C102.total`)

The sum of every row's spend (4.2) over every row of 4.1. Summed in file order, starting from 0.0, one addition per
row **[from the original's code]**; any other order agrees within the E rule's boundary tolerance.

Cross-check (no token): call `harness.llm.spent_usd` on a temporary file holding exactly the bytes used and compare.
The original refused if the two differed by more than 1e-9 dollars (`results/decisions.md:11956`). Here: if they differ
by more than 1e-9, put all five C102 tokens in `not_computed` (reason: differs from the library's sum). Record the
result (agree true or false) in `meta.json`.

### 4.4 A milestone's spend (`C102.m3`, `C102.m4`)

The sum of the spend (4.2) of the rows whose `milestone` cell equals `M3` (resp. `M4`). The cell is compared as stored,
with no trimming or case folding **[from the original's code]** (it groups on the cell's text; the library's
`spent_usd(path, milestone)` compares the same way). In the pinned file every data row's `milestone` cell is `M`
followed by one digit. The sum is over every experiment booked to the milestone: for M3 that includes its paid gate
runs, not only its loop blocks (section 10, point 3). Same order rule as 4.3.

Cross-check (no token): `harness.llm.spent_usd(path, "M3")` and `(path, "M4")` on the same temporary file, within
1e-9; record agree true or false (a disagreement is recorded and noted on the token, not a refusal).

### 4.5 The strategy tagger's spend (`C102.tagger`)

The sum of the spend (4.2) of the rows whose `milestone` cell equals `M2` and whose `experiment` cell equals
`gate-strategy-tag`, both compared as stored **[from the original's code]**. Every such row counts, whatever its
`run_id`: the tagger's cost smoke carries the same two labels, so it is included, as the paper says ("its cost smoke
included"). Rows of other experiments whose names merely contain "strategy" (for example `gate-strategy-audit`, booked
to M3) are not included. Same order rule as 4.3. In `groups.json`, record this group's row count and its number of
distinct `run_id` values.

### 4.6 The CPU core-hours on the paid rows (`C102.cpu_h`)

1. Sum `cpu_core_hours` (blank as 0, 4.1) over every row of 4.1, in file order from 0.0.
2. Round to the nearest whole hour; an exact half goes to the even integer **[from the original's code]** (Python's
   `round` on a float). Output the result as a JSON integer (the format `int_commas` refuses a non-integer).
3. Record the unrounded sum in `groups.json` (`total.cpu_core_hours`), not in the console.

What it covers (`results/decisions.md:11956`): only runs that made paid calls. The scripted controls, the reference
fits and the offline replays made no paid call, so they have no row and are not in this total.

### 4.7 The two caps (`C89.m3_cap`, `C89.mvp_cap`), class T

The value each named source text states (the plan's rule T, `results/decisions.md:12113`):
1. Read `--plan` as UTF-8. Locate section 13 and the "Per phase" table as in section 3.3, by heading and by header
   row, not by line number. Split each table row on `|` (no cell in these rows contains `|`), trim each cell, and find
   the `Hard cap` column by its header.
2. `C89.m3_cap`: the row whose first cell is exactly `M3`. `C89.mvp_cap`: the row whose first cell, with `**` removed,
   is exactly `MVP total`.
3. In the `Hard cap` cell, delete every struck-through span `~~…~~`, then take the first `$` immediately followed by
   digits (with optional thousands commas and an optional decimal part); remove the commas and parse it as a number.
   That number is the token's value (a JSON number; format `usd:0`).
4. If section 13, the table, the row, the column or a dollar figure is not found, or a row label occurs twice in the
   table, the token goes to `not_computed` with the reason.

Cross-checks (no token; each recorded true or false in `meta.json`, and any false is a note on its token):
- the same extraction on `PLAN.md` at `--plan-rev` (`git show <rev>:PLAN.md`), the text the original `m3-budget` run
  had at its commit, gives the same two values;
- `harness.budget.MILESTONE_CAPS["M3"]` equals the M3 value (the paid path's enforced cap);
- `PREREG.md:520` states the same M3 value ("above its $… cap") and the same MVP value ("within the $… total");
- `PREREG.md:1232` (K6 row) and `CLAUDE.md` "Paid runs" ("overall cap of $… binds first") state the same MVP value.

For the main session: the original's `params.m3_cap_usd` is `harness/budget.py`'s `MILESTONE_CAPS["M3"]`, and its
`params.mvp_cap_usd` is a constant in `analysis/m3_budget.py:164` commented "PLAN section 13"
(`analysis/m3_budget.py:1083-1085`).

### 4.8 `groups.json` (for a miss investigator; no token)

The same accumulation as 4.3-4.6 for every group, with no filtering beyond the grouping: `total`, one entry per
`milestone` value, and one per (`milestone`, `experiment`) pair, each with `rows`, `n_calls`, `usd` (spend sum),
`cpu_core_hours` (unrounded sum); `total` also with `cpu_core_hours_whole` (4.6 step 2). Sorted by the key strings.

## 5. Tokens

Source files and locators (for the main session; the writer may not open them): C102 tokens from
`results/m4-spend/m4-spend-20261204/summary.json`; C89 tokens from `results/m3-budget/m3-budget-20261128/meta.json`.
The paper prints C102 in its Statements and Supplement S11.5, and C89 where it states the caps.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C102.total` | the study's recorded API spend: every row of `costs.csv`, each at the larger of list and billed (locator `total.usd`) | 4.1, 4.2, 4.3 | `usd:2` | E | cross-check with `harness.llm.spent_usd` (4.3) |
| `C102.m3` | the spend booked to milestone M3 (locator `by_milestone`, the entry with `milestone` = `M3`, `usd`) | 4.1, 4.2, 4.4 | `usd:2` | E | includes M3's paid gate runs; wording point, section 10 item 3 |
| `C102.m4` | the spend booked to milestone M4: the Sonnet 5.5 arm's smoke, pilot and block (locator `by_milestone`, `milestone` = `M4`, `usd`) | 4.1, 4.2, 4.4 | `usd:2` | E | M4's rows are its `llm-smoke` and `m4-sonnet` experiments |
| `C102.tagger` | the strategy tagger's spend, its cost smoke included (locator `by_experiment`, the entry with `milestone` = `M2` and `experiment` = `gate-strategy-tag`, `usd`) | 4.1, 4.2, 4.5 | `usd:2` | E | no run-id filter |
| `C102.cpu_h` | CPU core-hours recorded on the paid rows, rounded to whole hours (locator `total.cpu_core_hours_whole`) | 4.1, 4.6 | `int_commas` | E | a JSON integer; half to even; unrounded sum in `groups.json` |
| `C89.m3_cap` | M3's hard cap, as `PLAN.md` section 13's "Per phase" table states it (locator `params.m3_cap_usd`) | 4.7 | `usd:0` | T | cross-checks 4.7 |
| `C89.mvp_cap` | the MVP's overall cap, as the same table's "MVP total" row states it (locator `params.mvp_cap_usd`) | 4.7 | `usd:0` | T | cross-checks 4.7 |

## 6. Resampling and seeds

None. Every token is a deterministic sum over the rows of one pinned file, or a figure read from a text. There is no
bootstrap, no B, no seed and no interval; `values.json` carries no `seed_scheme` and no `se`. The only numeric
sensitivity is float summation order (4.3), within the E rule's boundary tolerance, and the half-to-even rounding of
4.6.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The paid API calls, their pricing from usage, and the ledgers' batching into rows | paid calls; the harness did it at run time | `results/costs.csv` (pinned, section 3.5) |
| Reconciling calls of unknown cost against provider usage pages | never done by design: unknown-cost calls stay at their worst-case price | the rows' `cost_usd_list` and `cost_usd_billed_est` as recorded |
| What each provider finally billed | not in the repository | the larger of list and billed estimate per row (4.2) |
| The CPU of runs with no paid call (scripted controls, reference fits, offline replays and scoring) | not recorded in `costs.csv` | none: outside the token's definition (4.6) |
| Setting the caps | researcher decisions, recorded in the plan | `PLAN.md` section 13's table (4.7) |
| The `m3-budget` run's projection, rooms and session plans | not used by any token here | none |

## 8. The program's contract

- **Module:** `analysis/rederive/spend.py`.
- **Command:**
  `uv run python -m analysis.rederive.spend --out DIR [--raw-root results/raw] [--costs results/costs.csv]
  [--costs-rev cfbc39bc7dcadd29c6e9f1f8f8ebe9407390c254]
  [--costs-sha256 c9804c4435c3e41fbb9c49a8428b13bda6512d09668ce7c1137ac29afe5d9ea8] [--plan PLAN.md]
  [--plan-rev b6dfbfa357ee6670ae7d6eb3d84e10e1a970d6df] [--prereg PREREG.md] [--claude-md CLAUDE.md] [--self-test]`.
  `--out` is required (except with `--self-test`); the run refuses if DIR already holds an output named below. In the
  plan's layout DIR is `results/rederive/<run_id>/spend/`. Run time: seconds.
- **Outputs:**
  - `DIR/values.json`: `{"unit": "spend", "values": {<token id>: <number>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears exactly once, in `values` or in
    `not_computed`. The C102 spend tokens are unrounded floats; `C102.cpu_h` is a JSON integer; the C89 tokens are
    numbers as parsed from the text. Notes say which costs bytes were used (working file or git at `--costs-rev`) and
    any false cross-check; no figure.
  - `DIR/groups.json`: section 4.8.
  - `DIR/meta.json`: `unit: "spend"`; the command as typed; the git commit and dirty flag (tracked files); start and
    end UTC; CPU seconds; Python version and platform; the options; inputs, each with path, source (working file or
    `git show <rev>`) and sha256: the costs bytes used, the working `results/costs.csv`, `PLAN.md` (working and at
    `--plan-rev`), `PREREG.md` (and whether it equals the pin of section 3.5), `CLAUDE.md`, `harness/llm.py`,
    `harness/budget.py`; the costs pin result (match true or false); 4.1 step 3's LF and row-count agreement; every
    cross-check of 4.3, 4.4 and 4.7 (true or false); the sha256 of every output file.
- **Exit codes:** 0 when every token is in `values`; 2 when any is in `not_computed` (one stderr line
  `refused: <token group> <class>` per refusal, no value or line content); 3 on any other error, printing only the
  exception's type, nothing written.
- **`--self-test`** (never official): builds, in a temporary folder, a synthetic costs file with the full header and
  rows covering: blank list or billed cells; list above billed and billed above list; a quoted `notes` cell with
  commas; rows labelled `M2`/`gate-strategy-tag` under two run ids, and look-alikes that must not count
  (`gate-strategy-tag-x`, `gate-strategy-audit`, milestone `M3 ` with a trailing space, `m3`); CPU cells summing to an
  exact half with an even and with an odd integer part; a blank CPU cell. It checks the expected sums and rounding it
  set up, the agreement with `harness.llm.spent_usd` on that file, and each refusal (missing column, empty milestone,
  negative cell, non-numeric cell, NaN cell, pin mismatch). It also builds a synthetic plan text with a section 13
  table whose M3 cap cell carries a struck-through earlier figure, and checks 4.7's extraction and its refusals
  (missing row, duplicated row). Prints pass or fail per case.
- **Console:** only the count of rows read, the pin result (match yes or no), the cross-check results (yes or no), the
  counts of tokens computed and not computed, and each output's path and sha256. It never prints a spend, a CPU figure,
  a cap, a row's cell, a group's sum or a group's row count.
- **Single-threaded**, standard library only (`csv`, `io`, `json`, `hashlib`, `math`, `re`, `subprocess` for git,
  `tempfile`), plus `harness.llm` (`spent_usd`, `csv_rows`, `COLUMNS`) and `harness.budget` (`MILESTONE_CAPS`) for the
  cross-checks only. Nothing from `analysis/` outside `analysis/rederive/`. It reads `results/costs.csv` only through
  code.
- **Files written** with LF line endings (open with `newline=""` or write bytes).

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts:** `analysis/m4_spend.py` (it imports `analysis/loop_summary.py` and
  `analysis/m4_fpr_slow.py`) and `analysis/m3_budget.py` (it imports `gates/common.py`, `gates/occam.py`,
  `gates/replay.py`). In fact every file under `analysis/` except `analysis/rederive/` (the plan's rule), including
  the other budget and cost scripts (`analysis/g1_budget.py`, `analysis/g3_cost_check.py`,
  `analysis/m1_budget_order.py`, `analysis/proposer_costs.py`).
- `gates/`, `controls/`, `anchor/`, `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_m4_spend.py` and `tests/test_m3_budget.py`.
  `tests/reference_replay.py` is not used by this unit.
- **The target result folders:** `results/m4-spend/` and `results/m3-budget/` (both runs, every file, `meta.json`
  included; section 3.5 gives the pins the program needs).
- **Other folders that print spend sums:** `results/g1-budget/`, `results/m1-budget-order/`,
  `results/proposer-costs/`, the cost fields of any `results/loops/<run>/loops.jsonl`, and every other group's result
  folder. The writer reads no result file but `results/costs.csv`, and that one only through code, printing only field
  names, label names and the row count, never a cost or CPU figure.
- **`results/decisions.md`** except lines `:11952`, `:11956`, `:11972`, `:12074` and the plan `:12042-12129`. In
  particular not `:12130` and not any entry's closing "Spend to date" line, nor `:10270-10280` or `:11966-11973`: they
  print this group's values.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.
- Outputs of other groups' programs under `results/rederive/`.

## 10. Open points (for the main session)

1. **The plan's own last line.** `results/decisions.md:12130`, the plan entry's "Spend to date" line, prints the
   recorded total (C102.total's text), as do the closing lines of most entries. This writer must be given the plan as
   `:12042-12129` only. The sheet names only lines without a dollar figure.
2. **The T tokens' named source.** The sheet names `PLAN.md` section 13's table as the source text of both caps. The
   original took M3's cap from `harness/budget.py`'s `MILESTONE_CAPS` and the MVP cap from a constant in
   `analysis/m3_budget.py` that cites PLAN section 13 (4.7, last paragraph). The program records whether the library,
   `PREREG.md:520`, `:1232`, `CLAUDE.md` and `PLAN.md` at the original run's commit all state the same figures.
3. **Wording of C102.m3.** The token's note describes M3's spend as "the online, real-data and second-proposer runs".
   The milestone's rows also include its paid gate runs booked to M3 (experiments `gate-strategy-audit`, `gate-judge`
   and `gate-occam`). The number is the milestone sum, as recorded before first use (`results/decisions.md:11956`, "by
   milestone"). Whether the paper's description should name the gate runs is a text matter for the main session, not
   a re-derivation miss.
4. **C102.tagger and its smoke.** The token is the (`M2`, `gate-strategy-tag`) group sum; the smoke is in it because its
   rows carry the same labels (checked by label only, when this sheet was written). No run-id filter is defined by an
   approved text, so none is applied.
5. **Rounding of C102.cpu_h.** Half to even comes from the original's code. An exact half is practically impossible
   with these sums; `groups.json` keeps the unrounded figure for an investigator.
6. **The pinned costs bytes.** If any paid run appends rows before the official run, the working file no longer
   matches the pin and the program reads the pinned bytes from git at `cfbc39b…` (4.1 step 1). The plan says no paid
   work, so this should not arise.
7. **The torn-line rule** differs between the original and the library only for a file not ending in LF (4.1 step 3);
   the pinned bytes end in LF, and the program records it.
