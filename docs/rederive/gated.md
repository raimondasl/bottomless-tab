# Sheet `gated`: the gated arms' own counts and the offline-online agreement (R32, R26)

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/gated.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field names,
paths, settings and file pins. Pointers into `analysis/` and `gates/` are for the main session and for a miss
investigator only; the writer never opens them (section 9). "**[from the original's code]**" marks a choice that no
approved text settles and that this sheet restates from the original's code; on such a point a match shows only that
the original computes what its own choice says.

## 1. What it re-derives

Two descriptive readings about M3's online gated arms, `F1-fresh-seed` and `F1-train-cv` (F1's greedy rule with
fresh-seed replay or training CV run on top, online):
- **R32, the gated arms' own counts.** Per gated arm and n, over the gated loops' own records: how many proposals the
  gate judged (those greedy would have accepted), how many it accepted, and how many had a failed gate unit. The
  tokens are the pooled shares "gate accepted / judged" and "with a failed unit / judged", and one such count.
- **R26, the offline-online agreement.** Per gated arm at SCM n = 200, SCM n = 2,000 and real n = 200:
  D = FPR_online − FPR_offline. FPR_online is the share of the gated loops' resolved accepted edits that are false
  promotions. FPR_offline is the share the same gate's stored offline verdicts give on the greedy partner loops'
  accepted edits. Both are taken on the shared cells whose greedy loop is in the shared loop sample. Each D has a
  two-stage cluster-bootstrap 95% interval, and one comparison also gives its counts of cells used and shared cells.

Everything starts from the loop reader's lines, the edit table's rows and loop sample, and the gated loops' raw
proposal records.

## 2. Where it runs

**Official machine: the 285H**, as the plan's table of groups gives it (row `gated`). No split. Reasons:
- the gated loops' records (`<raw-root>/m3-online-confirmation/` and `<raw-root>/m3-real-online/`) exist only there.
  `ls results/raw/loops/` on the N100 shows neither run, and no loop folder of any run on the N100 has a gated arm in
  its name;
- the real greedy partner loops are complete only there (the N100 holds part of `m3-real-greedy`), and the edit
  program's official `scm` and `real` tables are built there (`docs/rederive/edits.md` section 2);
- nothing needs an N100-only file.

It runs in the same 285H window as the loop reader and the edit program, and after them: after the loop reader's
comparison has passed, and after the edit program has written its tables `scm` and `real`.

**What the N100 holds for trying the program** (from `ls`; never compared):
- *Loop records without arrays:* `results/raw/loops/m2-f1-grid/loops/` (the main grid, which holds the SCM greedy
  partners) and `results/raw/loops/m3-real-greedy/loops/` (part of the real greedy loops). Each loop folder holds
  `spec.json`, `loop.json`, `proposals.jsonl` and `attempts/aNNNN/train.py`.
- *Stored replay and CV results:* `results/raw/gates/m2-fresh-seed/results.jsonl`, `m2-train-cv/results.jsonl`,
  `m3-real-fresh-seed/results.jsonl` and `m3-real-train-cv/results.jsonl`. They are byte-identical to the 285H copies
  (`docs/rederive/edits.md` section 3.2). `results/raw/gates-eval/` is absent on the N100.
- *Committed run records of the gated runs:* `results/loops/m3-online-confirmation/` and `results/loops/m3-real-online/`
  (`partition.json`, `meta.json`, `sessions.jsonl`). This unit only hashes them (section 3.6).
- *Pilot loops with full attempts and `arrays.npz`:* `results/raw/loops/pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. This unit reads no arrays. These loops serve only as
  extra records for the per-loop online-count code (D6) in a try.
- *Committed inputs on both machines:* `results/g3-runlist/g3-runlist-20261127/runlist.json`,
  `results/g3-runlist/g3-real-eval-20261127/real_eval.json`, `harness/configs/m2-f1-grid.json` and
  `harness/configs/m3-real-greedy.json`.

**What a try on the N100 can check** (`--try`, section 8):
- the SCM offline side end to end: the loop reader on `m2-f1-grid`, then the edit program's records-only `scm` table,
  with `--results` pointing at the N100's two SCM files, and its `sample.json`;
- the selection, row, shared-cell and bootstrap code, through `--try-online-from-partner` (section 8);
- the gate-count code (D1-D3), only on a hand-made fixture (`--try-gated-root`, section 8), since no gated record
  exists on the N100.

## 3. Inputs and formats

### 3.1 Paths (command-line options with defaults)

- `--loops-out DIR_L`, default the folder `loops` beside DIR (DIR's parent joined with `loops`): the loop reader's
  output (`docs/rederive/loops.md` section 8).
- `--edits-out DIR_E`, default the folder `edits` beside DIR: the edit program's output (`docs/rederive/edits.md`
  section 8), tables `scm` and `real`.
- `--raw-root`, default `results/raw/loops`: `<raw-root>/<run_id>/loops/<loop_id>/proposals.jsonl` of the gated runs
  (D2, D6), and the files the `--pins` name.
- `--committed-root`, default `results/loops`: hashed only (section 3.6), never parsed.
- `--runlist`, default `results/g3-runlist/g3-runlist-20261127/runlist.json`.
- `--real-eval`, default `results/g3-runlist/g3-real-eval-20261127/real_eval.json`.
- `--B`, default 2000. An official run refuses any other value.
- `--pins PATH` (repeatable, optional; section 3.6).

### 3.2 Loop lines (`DIR_L/loops.jsonl`; one JSON object per line; an absent key reads as null)

One line per started loop of every run the loop reader read, done or not (`docs/rederive/loops.md` sections 4.2, 5.1).

| Field | Type, units | Meaning | Used for |
|---|---|---|---|
| `run_id`, `loop_id` | str | the loop's key | everything; joins to `proposals.jsonl` |
| `namespace` | str | `main` (SCM) or `real` | selection, cell, namespace checks |
| `instance_id` | str | SCM instance (`pool-NNN`) or real dataset name | selection, cell, first-stage cluster |
| `draw` | int | draw index | selection, cell |
| `n_val` | int, rows | validation size n | selection, R32's group, comparison's n |
| `arm` | str | `F1`, `F1-fresh-seed`, `F1-train-cv`, ... | selection, gated loops, R32's group |
| `disclosure` | str | `D1`, ... | selection, arm key |
| `K` | int | the loop's own budget | selection, arm key |
| `proposer_label`, `proposer_kind`, `model_requested` | str | the spec's proposer `label`, `kind`, `model` | selection, arm key |
| `done` | bool | the loop finished (truncated loops included) | selection; R32's done count (details only) |
| `sigma0_ll` | float, nats, or null | σ0 of the draw | the row check (D5) |
| `reads[]` | list | one entry per read point | the row check (D5) |
| `reads[].K` | int | the read point | which entry |
| `reads[].T_K` | float or null | the read's incumbent's full-set T | the row check (D5) |

`DIR_L/runs.jsonl` (`docs/rederive/loops.md` section 5.2): `run_id` and `not_started` (the configured loops without a
`spec.json`), for the selection count (D4).

### 3.3 Edit rows, loop sample and table summary (`DIR_E/<table>/`, table `scm` or `real`)

From `docs/rederive/edits.md` sections 5.1-5.4. The table `scm` is built from `m2-f1-grid` with B6's stored results;
the table `real` from `m3-real-greedy` with A7's stored results. Both have the edit flag `accepted` and the grid scope.

`edits.jsonl` (one line per edit: every accepted proposal after index 0 of a done in-scope F1 loop):

| Field | Type | Meaning |
|---|---|---|
| `table`, `loop_id`, `a` | str, str, int | the edit's key |
| `n`, `namespace`, `instance_id`, `draw` | int, str, str, int | the edit's loop's design fields |
| `resolved` | bool | label resolved: `label_status` "resolved", label and `dT_ll` recorded (edits.md D4) |
| `label` | bool or null | 1[ΔT > δ] as logged |
| `accepts` | object: gate name → bool | each gate's decision at its own rule; a stored gate's key is present exactly when a stored result row was joined to the edit (edits.md D11; `docs/rederive/g3.md` section 3.3) |
| `scores` | object: gate name → float, ±∞ or null | used only for key presence: the same keys as `accepts` |
| `in_loop_sample` | bool or null | the edit's loop is in the shared loop sample (edits.md D12) |

`sample.json` (grid tables; edits.md 5.4): `seed` (the loop-sample seed string) and `loops` (the sorted sampled loop
ids of the design grid).

`table.json` (edits.md 5.3): `settings` (its stored files, each with path, sha256 and pinned sha256; its design config
with path and sha256; its seed strings); `strata."n=<n>".gates.<g>.edit_set_sha256`; `not_read` and `not_computed`
(try modes only).

### 3.4 The gated loops' proposal records (raw)

`<raw-root>/<run_id>/loops/<loop_id>/proposals.jsonl` for the runs `m3-online-confirmation` and `m3-real-online`, and,
in a try, for the partner loops (section 8). The reading rules are the record library's (`harness/records.py:307-323`):
- each complete line (ending in LF) is one JSON object;
- a last line without a final LF is a torn write and is ignored;
- a complete line that does not parse as a JSON object stops the run;
- a missing file reads as no records;
- sort the records by `a`; the first must have `a` = 0.

An absent key reads as null. The gated loops' records carry the gate fields as well as F1's (`harness/records.py:471-484`,
`harness/gated.py:32-39`).

| Field | Type | Meaning |
|---|---|---|
| `a` | int | attempt index; 0 is the starting incumbent |
| `k` | int | counting index after this attempt |
| `status` | str | `valid` or `failed` |
| `accepted` | bool | the loop accepted it (in a gated loop: greedy and the gate both accepted it) |
| `would_accept` | bool or null | greedy's rule on the scores alone |
| `accept_blocked` | str or null | `predict_headroom` when the headroom rule kept a would-accept proposal out |
| `label` | bool or null | 1[ΔT > δ] as logged |
| `label_status` | str or null | `resolved` or `unresolved` |
| `gate_accept` | bool or null | the gate's verdict at its frozen rule; null where the gate did not run (index 0, a failure, greedy rejected it, or the headroom rule blocked it) |
| `gate_blocked` | bool | the gate kept a proposal greedy would accept out (valid, counted toward K, not accepted) |
| `gate_failures` | object or null | failed sandbox units per side: keys `child` and `parent`, values counts |
| `gate_cpu_seconds`, `gate_fits` | float, int, or null | the container seconds and fits of the units this attempt first ran (details only) |

### 3.5 The run-id list and the real-evaluation file

- `runlist.json` (format `bottomless-g3-runlist-v1`; `docs/g3-interface.md:60-124`). Fields used:
  - `selections`: the six used here are `luna`, `online_rank1`, `online_rank2`, `real_greedy`, `real_online_rank1` and
    `real_online_rank2`. Each has `runs`, `namespace`, `arm`, `disclosure`, `K`, `proposer`, `n`, `instances`,
    `draws`, `spec_fields`, `expected_loops`, `partner` and `not_done`;
  - `excluded`, `replacements` and `gated_arms`;
  - `b6.copies`: the four `*/results.jsonl` keys only.

  This file holds no outcome, and the writer may open it.
- `real_eval.json` (format `bottomless-g3-real-eval-v1`; `docs/g3-interface.md:126-147`): `copies`, `input_runs`,
  `design_config`, `gate_results` and `not_complete`. The writer may open it.

### 3.6 Pins

The program checks each pin and records the result in `meta.json` (expected, found, match). In an official run a
mismatch refuses (section 8). The original runs were made at commit `64463eac4b76cb493c2d0899ac2612e42febc691`, all
three, with `PREREG.md` `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`, Python 3.12.15, numpy 2.5.3
and scipy 1.18.1, one thread (their `meta.json`).

**Committed inputs** (pinned in `results/m4-offline-online/m4-offline-online-20261129/meta.json`):

| File | sha256 |
|---|---|
| `results/g3-runlist/g3-runlist-20261127/runlist.json` | `2ac47b1f5860922ecd9fb8a373dd4e46dff48bcf0f720754918b52da162e48db` |
| `results/g3-runlist/g3-real-eval-20261127/real_eval.json` | `20f2a8d6bad7dbb310c80690178c96627271b3b7dd3694379af1fcda54e1c3bf` |
| `harness/configs/m2-f1-grid.json` (the SCM design config) | `046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353` |
| `harness/configs/m3-real-greedy.json` (the real design config) | `e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9` |

**Stored offline verdicts**, checked through `DIR_E/<table>/table.json`'s `settings`: the stored file the table read
for each gate must have this sha256. These are also `runlist.json`'s `b6.copies` and `real_eval.json`'s `copies`.

| Table | Stored file (under `results/raw/gates-eval/`) | sha256 |
|---|---|---|
| `scm` | `m2-eval-scm/inputs/m2-fresh-seed/results.jsonl` | `95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66` |
| `scm` | `m2-eval-scm/inputs/m2-train-cv/results.jsonl` | `7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c` |
| `real` | `m3-eval-real/inputs/m3-real-fresh-seed/results.jsonl` | `4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba` |
| `real` | `m3-eval-real/inputs/m3-real-train-cv/results.jsonl` | `02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61` |

The table's design config must be the SCM or real config above. Its `sample.json` `seed` must be
`bottomless-gates-loop-sample-v1` (table `scm`) or `bottomless-gates-loop-sample-real-v1` (table `real`), as the
original's `meta.json` records them (`inputs.loop_sample_seeds`).

**The selections' loop keys** (pinned in the same `meta.json`, `inputs.selections.<name>.keys_sha256`). The pin is the
sha256 of the UTF-8 text made of the selection's done loops' keys `<run_id>/<loop_id>`, sorted by (`run_id`, `loop_id`)
as strings and joined with LF, with no final LF **[from the original's code]**. The done loops are those that D4
keeps.

| Selection | keys_sha256 |
|---|---|
| `luna` | `0d16df83236f0703cd9121a0bff1e23f2d42dc0c39817ab1b1cfcf5834139fc2` |
| `online_rank1` | `aa1ef6f25daf86996a3cd5094226ea57f2f119eecbe4c6c63f5906e302edec85` |
| `online_rank2` | `09ca3a8057c92b8004767a39771b03f6b9c4165e31a1a978f978a7cca97563ae` |
| `real_greedy` | `728747c9c1ac61c7ac0b0e7041bf68eeb5d93b32bdd0bd24ef91e699bf8ce547` |
| `real_online_rank1` | `5780d5aa25b52d4efcc920c5df3783e06c19dd49ca40091197a02c2d84758346` |
| `real_online_rank2` | `4c8c6d92ac2f7be69dde739793861ee6e0f110ecdd50e32aa8cbacddafa20974` |

The same `meta.json` records `lines_sha256` per selection too. That hash depends on the original's line format, so it
is not used.

**The gated runs' committed records** (pinned in the two `results/gated-counts/*/meta.json`; hashed, never parsed):

| File | sha256 |
|---|---|
| `results/loops/m3-online-confirmation/meta.json` | `7f3e8e909512e8d16e6787bb8b0e520e9d4e5d9100eff18413405b602676dbe5` |
| `results/loops/m3-online-confirmation/partition.json` | `66f7434e945aad7d2f48f06f88755edafa4f33765ef858025371fe480e7dadc1` |
| `results/loops/m3-online-confirmation/sessions.jsonl` | `929c684d05361ad8aa984632a396b75c4db8e9bc77a1708b1c156694f9ac6032` |
| `results/loops/m3-real-online/meta.json` | `cd0fd41802ed52c9c77655ca89459a1319053c5b783432da016f5db6baa6d98f` |
| `results/loops/m3-real-online/partition.json` | `340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e` |
| `results/loops/m3-real-online/sessions.jsonl` | `d1e87d5b257b2f0b6db31a18ad54e0d2edb52b921a79e32d19abdc58ee80a177` |

The original's loader also read the runs' ledgers (`m3-online-confirmation/ledger.jsonl`
`7684553aa42b9b6c53e9e8bb4139540f878d3363c3e0f528fd2b8c9c65b37a77`, `m3-real-online/ledger.jsonl`
`5c7b103b21d1d19d17861edce86d1b2bc6c54f6e3593f22fc60cc3b8f959be31`). No count here depends on a ledger, so this program
need not read them; it may hash them as a check.

**Per-loop raw files** (`--pins`; optional, passed by the main session at run time; the writer does not open these
files). The pin files are JSON whose `inputs` is a list of objects with `path` and `sha256`. A `path` is relative to the
repository root (forward slashes), or starts with `<raw-root>/` or `<committed-root>/`, meaning relative to that root.
For every pinned path the program hashes the file, whether or not it parses it, and compares. The main session passes
`results/gated-counts/m4-gated-counts-scm-20261129/meta.json` and `results/gated-counts/m4-gated-counts-real-20261129/meta.json`.
Their `inputs` list every gated loop's `spec.json`, `loop.json` and `proposals.jsonl`, the committed run records above
and the ledgers. The program reads only `inputs[].path` and `inputs[].sha256` from them, never any other key.

### 3.7 How records link

- A loop is (`run_id`, `loop_id`). Its line in `DIR_L/loops.jsonl` joins its `proposals.jsonl` by both.
- An edit row joins its greedy loop by `loop_id` alone. Each edit table has one input run, so a loop id is unique
  there.
- A loop's cell is (`namespace`, `instance_id`, `draw`). The two sides of a comparison pair on (`namespace`,
  `instance_id`, `draw`, `n_val`).
- A greedy loop is in the shared loop sample when its `loop_id` is in its table's `sample.json` `loops`.

## 4. Definitions

Approved texts, cited throughout. The writer may read all of these:
- `PREREG.md`:
  - :754-760 (section 6.3: the per-edit selection reading is "an offline, per-edit approximation ... The online
    confirmation checks it");
  - :1073-1094 (section 7.5: the online arms, and at :1093 the agreement reading, "descriptive");
  - :1637-1648 (amendment 32: the gated arms as built; :1644, "The gated arms' counts are read by
    `analysis/gated_summary.py`");
  - :1010-1015 and :1049 (the shared loop sample); :680 and :1394 (its real-data form); :1402 (replay and CV on the
    sample); :1522 (B1's designed edit sets).
- `results/decisions.md`:
  - :9439-9448 (item 10, R26's statistic, proposed by Claude and approved by the researcher's merge of #247);
  - :10522 (R32's run ids);
  - :10677 (the R32 module's sha256, recorded before first use);
  - :10720 (R32 goes through the new wrapper module).
- `docs/g3-interface.md`:
  - :103-124 (selections) and :205-228 (rows and row order);
  - :496-525 (the generator, the two-stage multiplicities and the units);
  - :527-540 (percentile intervals);
  - :766-777 (members 12-17's per-loop counts and shared cells, which R26's FPR_online reuses).
- `docs/g3-runbook.md`: :983-985 (R26), :1010-1014 (R32) and :534-535 (Gap 22: the counts' reader has no `--out`).
- `harness/gated.py:1-43` and `harness/records.py:471-484`, `:577-590` (what a gated record holds, and its invariants).
- The shared sheets `docs/rederive/loops.md` and `docs/rederive/edits.md` (the input files).

### D1. The gated loops (R32; amendment 32, `PREREG.md:1637-1645`)

The gated runs are `m3-online-confirmation` (SCM, namespace `main`) and `m3-real-online` (real, namespace `real`). A
gated loop is a line of `DIR_L/loops.jsonl` whose `run_id` is one of them and whose `arm` is a gated arm. That means
every started gated loop, done or not. The gated arms and their gates are `F1-fresh-seed` → `fresh-seed` and
`F1-train-cv` → `train-cv` (`harness/rules.py:44`, `GATED_ARMS`, in that order).

### D2. Per-loop gate counts (`harness/records.py:471-484`; `harness/gated.py:32-39`, `:155-162`)

Over all of a gated loop's records (D1; index 0 included):
- **judged**: the records whose `gate_accept` is true or false (not null, not absent). These are the proposals greedy
  would accept that the headroom rule let through, the ones the gate judged.
- **greedy_accepted** = the number judged. It counts the verdicts, not the `would_accept` flags
  **[from the original's code]**.
- **gate_accepted** = the judged records whose `gate_accept` is true.
- **gate_blocked** = the records (any) whose `gate_blocked` is exactly true.
- **with_failed_units** = the judged records whose `gate_failures` is an object with at least one nonzero value (a side
  with at least one failed unit). A null or absent `gate_failures` means none.
- (Details only, not tokens: `gate_cpu_seconds` and `gate_fits` summed over all records, null as 0.)

**Record invariants** (`harness/records.py:577-590`), counted per run and written to `meta.json`, never a refusal. The
original checks none of them **[from the original's code]**:
1. `gate_blocked` is true exactly when `gate_accept` is false;
2. a non-null `gate_accept` appears only on a record with `a` > 0, `status` `valid`, `would_accept` true and
   `accept_blocked` null, and there `accepted` equals `gate_accept`;
3. every such record has a non-null `gate_accept`.

### D3. R32's groups and shares (`docs/g3-runbook.md:1010-1014`; decisions `:10720`)

Amendment 32 names the reader but fixes no aggregate. Everything in this item is **[from the original's code]**, Claude's
proposal recorded with the module's sha256 before first use (decisions `:10677`).
- **Group** = (`run_id`, `arm`, gate, `n_val`) of the gated loops. Sums run over every gated loop of the group, done or
  not.
- **sums** = the group's sums of D2's per-loop counts.
- **shares**, each a pooled ratio of the group's sums with no rounding, null when the sum of greedy_accepted is 0:
  - `gate_accepted_of_greedy_accepted` = Σ gate_accepted / Σ greedy_accepted;
  - `with_failed_units_of_greedy_accepted` = Σ with_failed_units / Σ greedy_accepted;
  - (details only) `gate_blocked_of_greedy_accepted` = Σ gate_blocked / Σ greedy_accepted.
- **One namespace per run.** A run whose gated loops span more than one data namespace stops the run (`namespace`;
  `PREREG.md:1213`'s pooling rule).
- The original also gives each group's sums and shares over its done loops alone. No token reads them; the program
  may write them to `details.json`.

### D4. Selections (`docs/g3-interface.md:103-124`; the same rule as `docs/rederive/g3.md` D1)

For each of the six selections of section 3.5:
1. **Candidates.** The candidate loops are the lines of `DIR_L/loops.jsonl` whose `run_id` is in the selection's
   `runs`, in file order. A loop whose `<run_id>/<loop_id>` is in `excluded` is dropped first.
2. **Matching.** A line matches when every key of the selection holds:
   - `namespace`, `arm`, `disclosure` and `K` equal the line's fields of the same names;
   - `n`, `instances` and `draws` are sets that the line's `n_val`, `instance_id` and `draw` must be in;
   - each non-null key of `proposer` equals the line's field (`label` → `proposer_label`, `kind` → `proposer_kind`,
     `model` → `model_requested`);
   - a null or absent key constrains nothing.
3. **Spec fields.** The six selections have empty `spec_fields`; a non-empty one stops the run (`spec-fields`). This
   sheet does not cover it.
4. **Count.** The number of matched lines, plus the selection's `not_done` loops that never started (those in
   `runs.jsonl`'s `not_started`), must equal `expected_loops`, else stop (`selection-count`).
5. **Done.** A matched done line enters. A matched line that is not done is left out if `not_done` lists it, and stops
   the run (`unlisted-not-done`) if not. A `not_done` loop that is done, or that is not among the counted loops, stops
   the run (`not-done-list`).
6. **Replacements.** A non-empty `replacements` stops the run (`replacements`); the pinned file's list is empty.

Then the selection's `keys_sha256` (section 3.6) is computed from the done lines that entered, and checked.

### D5. Rows at K = 100 (`docs/g3-interface.md:205-228`; decisions `:9443`, "by the read at K = 100")

Each done line of a selection gives one row, read at K = 100. The line must have:
- a `reads[]` entry with `K` = 100;
- that entry's `T_K` not null;
- `sigma0_ll` neither null nor 0.

If any of these fails, stop (`no-row`): the original takes rows exactly as members 12-17 do. A row holds the line's
`run_id`, `loop_id`, `namespace`, `instance_id`, `draw`, `n_val`, `arm`, `disclosure`, `K` and `proposer_label`. No gain
is used here. Truncated loops are done loops and stay in; there is no reading without them.

### D6. Per-loop online counts (`docs/g3-interface.md:766-772`; decisions `:9443`)

For a loop's records (section 3.4), sorted by `a`, the first being `a` = 0:
- **the attempts made by the read at K = 100** are the records whose `k` ≤ 100 when 100 ≤ the last record's `k`, and
  all records otherwise (stated by interface 8, `docs/g3-interface.md:767-769`; the same rule as
  `docs/rederive/loops.md` 4.11);
- **its accepted edits** are those of them with `a` > 0, `status` `valid` and `accepted` exactly true;
- **n_accepted** = their number;
- **n_resolved** = those whose `label_status` is `resolved` and whose `label` is a boolean. A resolved edit whose
  `label` is a non-null non-boolean stops the run;
- **n_false** = the resolved ones whose `label` is false (ΔT ≤ δ).

These are interface 8's counts. The loop reader's per-read counts (`reads[].n_accepted_false`, `.n_accepted_unresolved`,
`docs/rederive/loops.md` 4.11) are defined differently (a false label of any status; a status exactly `unresolved`).
They are not used here: this program reads `proposals.jsonl` itself.

### D7. The six comparisons and their shared cells (decisions `:9441`; `docs/g3-interface.md:773`)

**The comparisons.** For each gated arm in D1's order (`F1-fresh-seed`, then `F1-train-cv`), there are three places:
- `scm` at n = 200;
- `scm` at n = 2,000;
- `real` at n = 200.

For each:
- **The online selection** is the one among `online_rank1` and `online_rank2` (`scm`), or `real_online_rank1` and
  `real_online_rank2` (`real`), whose `arm` is that gated arm. If not exactly one selection matches, stop
  (`gated-arms`). `runlist.json`'s `gated_arms` must hold exactly the two gated arms, else stop.
- **The partner** is `luna` for `scm` and `real_greedy` for `real` (`docs/g3-interface.md:123`).
- **The place** is also the seed namespace. The comparison's **evaluator gate** is `fresh_seed` or `train_cv` (the name
  of the stored results). Its **seed gate** is the harness gate name, `fresh-seed` or `train-cv`.

**The two sides.** The gated side is the online selection's rows (D5) whose `n_val` is the comparison's n; the greedy
side is the partner's rows at that n.

**Checks on each side.** Stop on any failure (`comparison`):
- all rows have one arm key (`<arm>/<disclosure>/K<K>/<proposer_label>`);
- no two rows share a (`namespace`, `instance_id`, `draw`, `n_val`) cell;
- the data namespaces fit the place: `scm` takes only the SCM namespaces `main` and `pilot` (`bottomless.draws`
  `NAMESPACES`), and `real` takes only `real`;
- every gated row's D6 counts satisfy 0 ≤ n_false ≤ n_resolved ≤ n_accepted.

**Shared cells.** These are the (`namespace`, `instance_id`, `draw`, `n_val`) cells that both sides hold. Each carries
its gated loop's n_false and n_resolved (D6) and its greedy loop's `loop_id`.
- `only_gated` and `only_greedy` count the cells of one side only, which are left out.
- **shared_cells** = the number of shared cells.

### D8. Cells used: the shared loop sample (decisions `:9445`; `PREREG.md:1010-1015`, `:1049`, `:680`, `:1394`, `:1402`, `:1522`)

Both gates are sampled gates, scored offline only on the shared loop sample, so both sides take only the shared cells
whose greedy loop is in that sample.
- A shared cell is **used** when its greedy loop's `loop_id` is in `DIR_E/<table>/sample.json`'s `loops`, with
  table `scm` for the place `scm` and `real` for `real`. That sample is the edit program's rebuild of the sample
  (`docs/rederive/edits.md` D12).
- **cells_used** = the number of used cells.
- The used cells are ordered by (`instance_id` as text, `namespace` as text, `draw`) **[from the original's code]**, the
  order `docs/g3-interface.md:773` gives the online FPR contrast. Every later step takes them in this order.

### D9. The offline per-edit points (decisions `:9444`; `PREREG.md:754-760`; `docs/rederive/edits.md` D1, D4, D11, D13)

**The points.** For the comparison's table (D8) and n, the points are the rows of `DIR_E/<table>/edits.jsonl` with:
- `n` equal to the comparison's n (the evaluator's stratum `n=<n>`);
- `resolved` true;
- the evaluator gate as a key of `accepts` (the edit carries the gate);
- `effect_size_k1` as a key of `accepts` (the reference gate). It is always present in a complete table; an edit
  without it stops the run (`points`).

These are exactly the edits whose verdicts the evaluator's per-edit points (`matched_points`) take. Per point:
- **acc** = 1 when `accepts[<evaluator gate>]` is true, else 0. This is the gate's acceptance at its own rule.
- **y** = 1 when `label` is true, else 0.

**Checks** (stop on failure):
- every point's `loop_id` is in the sample's `loops` and its `in_loop_sample` is true (`points`);
- the points' data namespaces fit the place (`comparison`);
- the edit-set sha256 of the points equals `DIR_E/<table>/table.json`'s `strata."n=<n>".gates.<evaluator gate>.edit_set_sha256`
  (`edit-set`). The edit-set sha256 is defined in edits.md D13: the lines `"<loop_id>\t<a>"` (a as a decimal
  integer), sorted as strings, each followed by LF, concatenated, UTF-8, lowercase hex. If the table has no entry for
  the gate in that stratum, the check passes only when there are no points.

**Per greedy loop.** Over its points: **acc_false** = Σ acc·(1 − y), **acc** = Σ acc, and the number of points. A
greedy loop with no point gets 0, 0 and 0. Each used cell takes its greedy loop's acc_false and acc. Points of greedy
loops outside the used cells enter nothing.

### D10. The statistic D (decisions `:9442-9445`)

Over the used cells:
- **FPR_online** = Σ n_false / Σ n_resolved, the sums over the cells' gated loops. None when Σ n_resolved = 0.
- **FPR_offline** = Σ acc_false / Σ acc, the sums over the cells' greedy loops. None when Σ acc = 0.
- **D** = FPR_online − FPR_offline, in probability units. None when either is none.

Details only: FPR_online over every shared cell, in sample or not (decisions `:9445`); Σ n_resolved over the used
cells and over all shared cells; the number of points and Σ acc over the used cells; the distinct `instance_id`s among
the used cells.

### D11. The interval (decisions `:9446`; `docs/g3-interface.md:496-540`)

**Multiplicities.** The units are the used cells, in D8's order, each with its `instance_id` as its first-stage label
(on the real side the label is the dataset). W is the (B, U) multiplicity matrix of `docs/g3-interface.md:505-515`:
1. group the units by label, the groups in order of the label's first appearance (I groups);
2. for each replicate in turn: if I = 1, take the one group; otherwise draw `G.integers(0, I, I)` and take the groups
   in the drawn order;
3. then for each taken group in turn, of size s, draw `G.integers(0, s, s)` and add 1 to each drawn unit's
   multiplicity.

The generator G is section 6's.

**Replicates.** With the per-cell vectors f_on (n_false), r_on (n_resolved), f_off (acc_false) and a_off (acc), replicate
b is:

D_b = (W_b·f_on)/(W_b·r_on) − (W_b·f_off)/(W_b·a_off)

where · is the dot product. D_b is undefined (NaN) when W_b·r_on = 0 or W_b·a_off = 0. With no used cell, every
replicate is undefined.

**Interval.** The 95% percentile interval is taken over the defined replicates, with undefined replicates dropped
(the rule "drop" of `docs/rederive/g3.md` D4):
- with L = 0.95, the ends are the (1 − L)/2 and 1 − (1 − L)/2 quantiles of the defined replicates;
- each quantile is numpy's default linear one: on the sorted values s_0 … s_{N−1}, h = (N − 1)q, i = ⌊h⌋, and the
  result is s_i + (h − i)(s_{i+1} − s_i), or s_i when h = i;
- with no defined replicate the interval is (−∞, +∞), and both ends are reported null.

The undefined count and share (undefined / B) go to `details.json`.

### D12. Stops and recorded checks, in one list

**Stops** (official run): every pin of section 3.6; D4's selection checks; D5's `no-row`; D7's `gated-arms` and
`comparison`; D9's `points` and `edit-set`; D3's `namespace`. Also a stop: a stored file in `DIR_E/<table>/table.json`
that is missing, or listed under `not_read`, or a gate of D9 listed under `not_computed`.

**Recorded, never a stop:** D2's invariant counts; how many used cells' greedy loops are not among
`DIR_E/<table>/loops.jsonl`'s evaluated loops (expected none).

## 5. Tokens

Every id of `docs/rederive/tokens/gated.json` once. Classes: **E** exact; **B** resampling (rule E when the seed scheme
and B are reproduced, section 6). Value types: `int` tokens are integers. Every other token is the unrounded number;
the comparator formats it with the spec's format. "R26 (arm, place, n)" names the comparison of D7. "R32 (arm, run, n)"
names the group of D3.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| C64.cv_real200 | R26 D for `F1-train-cv`, real, n = 200 | D10 | fixed:4 | E | summary.json `comparisons[]` (arm, place, n) → `D` |
| C64.cv_real200_hi | its 95% interval, upper end | D11 | fixed:4 | B | `ci95[1]` |
| C64.cv_real200_lo | its 95% interval, lower end | D11 | fixed:4 | B | `ci95[0]` |
| C64.cv_scm200 | R26 D for `F1-train-cv`, scm, n = 200 | D10 | fixed:4 | E | |
| C64.cv_scm2000 | R26 D for `F1-train-cv`, scm, n = 2,000 | D10 | fixed:4 | E | |
| C64.cv_scm2000_hi | its 95% interval, upper end | D11 | fixed:4 | B | |
| C64.cv_scm2000_lo | its 95% interval, lower end | D11 | fixed:4 | B | |
| C64.cv_scm200_hi | `F1-train-cv`, scm, n = 200: 95% interval, upper end | D11 | fixed:4 | B | |
| C64.cv_scm200_lo | the same, lower end | D11 | fixed:4 | B | |
| C64.fs_real200 | R26 D for `F1-fresh-seed`, real, n = 200 | D10 | fixed:4 | E | |
| C64.fs_real200_hi | its 95% interval, upper end | D11 | fixed:4 | B | |
| C64.fs_real200_lo | its 95% interval, lower end | D11 | fixed:4 | B | |
| C64.fs_scm200 | R26 D for `F1-fresh-seed`, scm, n = 200 | D10 | fixed:4 | E | |
| C64.fs_scm2000 | R26 D for `F1-fresh-seed`, scm, n = 2,000 | D10 | fixed:4 | E | |
| C64.fs_scm2000_hi | its 95% interval, upper end | D11 | fixed:4 | B | |
| C64.fs_scm2000_lo | its 95% interval, lower end | D11 | fixed:4 | B | |
| C64.fs_scm200_cells | cells used in `F1-fresh-seed`, scm, n = 200 | D8, cells_used | int | E | `counts.cells_used` |
| C64.fs_scm200_hi | `F1-fresh-seed`, scm, n = 200: 95% interval, upper end | D11 | fixed:4 | B | |
| C64.fs_scm200_lo | the same, lower end | D11 | fixed:4 | B | |
| C64.fs_scm200_shared | shared cells in `F1-fresh-seed`, scm, n = 200 | D7, shared_cells | int | E | `counts.shared_cells` |
| C65.cv_real200 | R32 gate accepted / greedy accepted, `F1-train-cv`, `m3-real-online`, n = 200 | D2, D3, `gate_accepted_of_greedy_accepted` | fixed:3 | E | all loops of the group, done or not |
| C65.fail_fs_real200 | R32 with failed units / greedy accepted, `F1-fresh-seed`, `m3-real-online`, n = 200 | D2, D3, `with_failed_units_of_greedy_accepted` | fixed:3 | E | all loops |
| C65.failed_edits_fs_real200 | R32 count of judged proposals with a failed gate unit, `F1-fresh-seed`, `m3-real-online`, n = 200 | D2, D3, Σ with_failed_units | int | E | `sums.with_failed_units` |
| C65.fs_real200 | R32 gate accepted / greedy accepted, `F1-fresh-seed`, `m3-real-online`, n = 200 | D3 | fixed:3 | E | all loops |
| C65.cv_scm200 | the same share, `F1-train-cv`, `m3-online-confirmation`, n = 200 | D3 | fixed:3 | E | all loops |
| C65.cv_scm2000 | the same share, `F1-train-cv`, `m3-online-confirmation`, n = 2,000 | D3 | fixed:3 | E | all loops |
| C65.fs_scm200 | the same share, `F1-fresh-seed`, `m3-online-confirmation`, n = 200 | D3 | fixed:3 | E | all loops |
| C65.fs_scm2000 | the same share, `F1-fresh-seed`, `m3-online-confirmation`, n = 2,000 | D3 | fixed:3 | E | all loops |

A token whose quantity is none (a zero denominator, or an unbounded interval end) goes to `not_computed`, with the
reason.

## 6. Resampling and seeds

Only the R26 intervals resample. R32 has no resampling.

| Use | Unit (first-stage cluster) | Parts after 20261016 | B | Undefined replicates |
|---|---|---|---|---|
| each of the six R26 comparisons | a used cell (D8), in D8's order; clustered by `instance_id` (dataset on the real side) | `inference`, `offline-online`, `<scm or real>`, `<fresh-seed or train-cv>`, `n<n>` | 2000 (decisions `:9446`) | dropped, share reported |

- **The generator** (`docs/g3-interface.md:496-503`):
  `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), …, crc32(p_5)]))`, with crc32 `zlib.crc32`
  of each part's UTF-8 text and the parts in the table's order.
  - The fifth part is `"n200"` or `"n2000"`.
  - The fourth is the harness gate name, with a hyphen.
  - The seed strings are therefore `20261016/inference/offline-online/scm/fresh-seed/n200`,
    `.../scm/fresh-seed/n2000`, `.../real/fresh-seed/n200`, `.../scm/train-cv/n200`, `.../scm/train-cv/n2000` and
    `.../real/train-cv/n200`, as the original's `meta.json` `seed_strings` records them.
  - Each comparison has its own stream, so the order in which the comparisons run does not matter.
- **The draws.** Each draw is `Generator.integers(0, high, size)` with its default dtype, in D11's order: per
  replicate, the group draw when there is more than one group, then one draw per taken group.
- **The interval:** D11's percentile interval over the defined replicates (numpy's default linear quantile), at 95%.
- **Exact reproduction: yes.** Two conditions:
  - the written scheme gives the original's W exactly, given numpy's `SeedSequence`, `default_rng` and
    `Generator.integers` streams as in numpy 2.5.3 (the original's; the program records its own version), the used
    cells in D8's order and B = 2000;
  - every per-cell quantity is an integer count and every multiplicity an integer, so each replicate is a ratio of
    exactly represented integers, the same whatever the summation order.

  So the B-class tokens are compared by rule E. The plan's fallback for B (its own seed, at least the original's B)
  applies only if the program cannot reproduce the stream.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The gated loops: LLM calls, sandbox fits, the online gate's units and verdicts, the oracle's labels on private rows | model, sandbox and oracle runs | the gated runs' `proposals.jsonl` (gate fields, `accepted`, `label`, `label_status`) |
| The greedy loops' records and their labels | the same | through the loop reader (`DIR_L/loops.jsonl`) and the edit table (`DIR_E/<table>/edits.jsonl`) |
| Fresh-seed replay and training CV, offline (k = 3 new seeds; 5-fold CV) | sandbox runs | B6's and A7's copies of their `results.jsonl` (section 3.6), joined by the edit program |
| The shared loop sample | rebuilt by the edit program (edits.md D12), not here | `DIR_E/<table>/sample.json` |
| The confirmatory exports (B6's `m2-eval-scm`, A7's `m3-eval-real`) and the original's export, version and completeness checks on them | guards on the original's inputs; the export holds no per-edit verdict | not read. The pins of section 3.6 and D9's edit-set check stand in; edits.md 5.3 compares the edit sets with the exports |
| The ledgers | no token needs a cost | not read (they may be hashed) |

## 8. The program's contract

- **Module** `analysis/rederive/gated.py`, run as
  ```
  uv run python -m analysis.rederive.gated --out DIR [--loops-out DIR_L] [--edits-out DIR_E]
      [--raw-root results/raw/loops] [--committed-root results/loops]
      [--runlist results/g3-runlist/g3-runlist-20261127/runlist.json]
      [--real-eval results/g3-runlist/g3-real-eval-20261127/real_eval.json]
      [--B 2000] [--pins PATH ...] [--try] [--try-online-from-partner] [--try-gated-root DIR]
  ```
  with section 3.1's defaults. `--out` is required. The run refuses if DIR already holds any output named below.
- **`DIR/values.json`**: `{"unit": "gated", "values": {<token id>: <unrounded number>}, "notes": {<token id>: <text>},
  "not_computed": {<token id>: <reason>}}`.
  - Every token id of `docs/rederive/tokens/gated.json` is in exactly one of `values` and `not_computed`.
  - Integers are written as JSON integers; floats at full precision (Python's `repr`).
  - Notes, for R26 tokens: the seed string, B and the undefined count; for R32 tokens: the group's loop count and
    done count.
- **`DIR/details.json`** (for a miss investigation; not compared):
  - per R32 group (D3): loops, loops done, every sum and share, and the done-only sums and shares;
  - per R26 comparison: D, FPR_online, FPR_offline, FPR_online over all shared cells, `ci95`, B, the undefined count
    and share, the seed string, cells used, shared cells, `only_gated`, `only_greedy`, the distinct instances among
    the used cells, Σ n_resolved over the used and over all shared cells, the number of points and Σ acc over the used
    cells, the points' edit-set sha256;
  - per R26 comparison, the per-cell table in D8's order: `instance_id`, `namespace`, `draw`, the gated and greedy
    loop ids, n_false, n_resolved, acc_false, acc, in sample.
- **`DIR/meta.json`**:
  - `unit` `"gated"`; the git commit and dirty flag; the command; start and end UTC; CPU seconds; Python and numpy
    versions; B;
  - every input file read, with its path and sha256. The `proposals.jsonl` files may be recorded as one sha256 of their
    sorted `"<path> <sha256>"` lines plus their count;
  - each pin check of section 3.6 (expected, found, match), the selection `keys_sha256` included;
  - per selection, the counts of matched, done and left-out loops;
  - D2's invariant counts per run;
  - D9's edit-set check per comparison (computed, table's, equal);
  - D12's recorded checks;
  - the output files' sha256s.
- **Refusals and stops** (official run): any condition of D12's stop list. The program writes one line
  `refused: <code>` on stderr, naming no value, count or loop id, and exits with code 2. It writes `meta.json` and no
  `values.json`.
- **`--try`** (N100 only, never compared):
  - no pin is enforced except those of the committed files;
  - selection counts are recorded, not enforced;
  - a missing run, table or gate makes the tokens that need it `not_computed`, with the reason;
  - `values.json` and `details.json` carry `"try": true`.
- **`--try-online-from-partner`** (with `--try`): each comparison's gated side is replaced by its partner's own rows
  and records, so the greedy loops are read as if gated. Every cell is then shared. This is a format test of D5-D11 on
  the N100's `m2-f1-grid` and `m3-real-greedy` loops.
- **`--try-gated-root DIR`** (with `--try`): R32 reads gated loops from `DIR/<run>/loops/<loop_id>/` (`spec.json` for
  `arm`, `n_val` and `namespace`; `loop.json` for `done`; `proposals.jsonl`) instead of the loop reader's lines.
  - The fixture is hand-made by the writer, outside `results/`, as a few records that follow `harness/records.py`'s
    `GATE_FIELDS` and the invariants of `:577-590`.
  - No gated record exists on the N100 to copy.
- **Console**: only counts (loops, edits, files read), paths and sha256s, never a value, share, interval or count of
  edits.
- **Single-threaded**: set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads.
- **Reads raw records only through code.**
- **Libraries.** It may import `harness/` and `bottomless/` (for example `harness.records.read_jsonl` and the
  `harness.rules.GATED_ARMS` constant), numpy and the standard library. It does not import `harness.gated` or
  `harness.runner`, which import `gates/`. It does not call `harness.records.gate_counts` or `harness.rules.read_at_K`:
  write the counts and the read rule from D2 and D6.
- **Run time** is short (the original's runs took minutes at most), so no chunking is needed. If a call is
  interrupted, rerun it into a new DIR.

## 9. Off limits for the writer

The writer may not open the following, as files or by import:
- **The producing scripts and their imports:**
  - `analysis/m4_gated_counts.py`, `analysis/gated_summary.py` and `analysis/offline_online.py`;
  - what they import: `analysis/loop_summary.py`, `analysis/g3_runner.py`, `analysis/inference.py`,
    `analysis/online_fpr.py`, `analysis/post_freeze.py`, `analysis/g3_b6.py`, `analysis/b1_real.py`,
    `analysis/mixed_model.py` and `analysis/contention_rules.py`;
  - everything else under `analysis/` except `analysis/rederive/`;
  - all of `gates/` (in particular `evaluate.py`, `replay.py`, `common.py`), `controls/`, `anchor/` and `real/`.
- **Tests:** all of `tests/`, for example `tests/test_m4_gated_counts.py`, `tests/test_m4_offline_online.py` and
  `tests/test_gated_arms.py`. No replay is used here, so `tests/reference_replay.py` is not needed.
- **Target and upstream result folders:**
  - `results/gated-counts/` and `results/m4-offline-online/`. The program may read the two
    `results/gated-counts/*/meta.json` only as `--pins` files, passed by the main session, for path and sha256 pairs
    (section 3.6);
  - `results/gates/`, `results/raw/gates-eval/`, `results/loop-sample/`, `results/g3/` and `results/raw/g3*/`;
  - `results/loops/` (hashed by the program, never opened by the writer) and `results/m4-estimands/`;
  - every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.
- **Decisions lines:** the writer may read only these parts of `results/decisions.md`:
  - the plan entry (from line 12042 to the end of the file);
  - `:9439-9448` (R26's statistic);
  - `:10522`, `:10677` and `:10720`.

  The G3 and M4 entries around them print the original's values and are closed.

## 10. Open points (for the main session)

1. **R32's aggregate has no approved text.** Amendment 32 names the reader and fixes no aggregate. The group key, the
   pooling over every loop done or not, and the ratio of sums come from the original's module, recorded by sha256
   before first use (decisions `:10677`). A match shows only that the original computes its own choice. No other
   reading was ever written down, so a miss here can only be the second program's fault or the original's.
2. **"Carries a gate" depends on the edit program's representation.** D9 reads "the edit carries the gate" as the
   gate's key being present in `accepts`. That holds when the edit program writes the key only for a joined stored row
   (edits.md D11; g3.md 3.3 states it). If edits.md is changed to write absent gates as null keys, D9 must follow.
3. **Online counts are read from raw, not from the loop reader.** The loop reader's per-read counts differ from
   interface 8's (D6), so this program reads the gated loops' `proposals.jsonl` itself. If the main session prefers
   one source, the loops sheet could gain `n_resolved` and `n_false` per read with interface 8's definitions.
4. **No gated record on the N100.** The try covers R32's code only on a hand-made fixture, and R26's online side only
   through the partner substitution. The first real run of both paths is the 285H window.
5. **The original's export checks are not redone.** The original compared the offline points' edit set with each
   export's, and checked the exports' version and completeness. This program checks its edit set against the edit
   program's `table.json` instead. The edit program's own comparison with the 285H `replicates.json` edit-set sha256s
   (edits.md 5.3) closes the link to the exports.
6. **Record invariants.** D2 counts violations of `harness/records.py:577-590` and does not refuse, since the original
   checks none. A nonzero count means the original's counts (verdict-based) and a would-accept-based count differ.
   Whether a nonzero count should stop the run is the main session's call.
7. **Per-loop pins.** The gated loops' per-file pins come only through `--pins` from the two `results/gated-counts`
   `meta.json` files. Without them, the run checks only the run-level pins and the selection key hashes.
