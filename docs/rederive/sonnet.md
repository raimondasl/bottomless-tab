# Re-derivation sheet: `sonnet` (group sheet)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers,
recorded before first use" (line 12042 to the end). A blind writer implements `analysis/rederive/sonnet.py` from this
sheet alone. The sheet holds no result value: only meanings, rules, field names, paths, settings, seed parts and file
pins.

Pointers of the form `PREREG.md:NNN`, `docs/...:NNN` and `results/decisions.md:NNN` are to approved texts the writer
may read (only the decisions lines named in section 9). Pointers into `analysis/` are for the main session and for a
miss investigator only; the writer never opens them (section 9). "**[from the original's code]**" marks a choice that
no approved text settles and that this sheet restates from the original's code; a match on such a point shows only that
the original computes what its own choice says.

---

## 1. What it re-derives

The exploratory Sonnet 5.5 arm's numbers (M4 reading R1, "Exploratory, not part of the pre-registered analysis,
outside Holm and BH"), all on the cells that the Sonnet arm, gpt-6-luna and GLM-5.3 share:
- the shared-cell selection itself: planned and complete units, the balanced set's cells, and the cells whose Sonnet and
  luna loops differ in a setting (C99);
- per arm, at n = 200 and n = 2000, read K = 100: the mean validation gain, optimism E1 and true gain E2 in SU, the
  false-promotion rate E4 and headroom closed E3 (host R_ref), each with PREREG's percentile two-stage cluster
  bootstrap interval, and the Sonnet row's loop count (C95);
- the paired per-cell differences Sonnet minus luna and Sonnet minus GLM-5.3 of the same five quantities, resampled
  jointly by cell, and the paired cell count (C96);
- per arm, the logged-replay decomposition's S_K and A_K in SU with intervals (C97);
- per arm, pooled over n: attempts, failed attempts, the failure share, replies, cut replies, and the list-price cost
  per loop and in total (C98).

## 2. Where it runs

**Official machine: the 285H**, as the plan's table gives it (`results/decisions.md:12063`). Reasons:
- The selection needs the loop reader's views of `m4-sonnet-pilot-20261130`, `m4-sonnet-opt2-20261130` and
  `m3-second-proposer`, whose loop records only the 285H holds (`docs/rederive/loops.md` section 2).
- C98's cost tokens need the run ledgers (`ledger.jsonl`) of those runs and of `m2-f1-grid`, which only the 285H holds.
- C97 needs the replay program's output, which reads every scored attempt's `arrays.npz`; those exist only on the 285H
  for these runs (`docs/rederive/replay.md` section 2).

It runs in one 285H window after the loop reader (`docs/rederive/loops.md`) and the replay program
(`docs/rederive/replay.md`) have run there and their comparisons have passed for the fields this unit reads (section
3.2 and 3.3). No split: every input of the official run is on the 285H.

**What the N100 holds** (`ls results/raw/loops/`): `diag-20261007`, `diag-20261007-probe`, `diag-20261007-probe2`,
`diag-20261007-probe3`, `diag-20261008h`, `diag-20261008h-probe`, `diag-20261020`, `diag-20261021`,
`diag-20261021b`, `draws`, `dryrun-20261006`, `m2-f1-grid`, `m2-strategy-tag`, `m2-strategy-tag-smoke`,
`m3-real-greedy`, `m3-strategy-audit`, `m3-strategy-audit-pilot`, `pilot-c2-20261014`, `pilot-controls-20261010`,
`pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`, `pilot-luna-20261010`, `shakedown-20261006`.
- `m3-second-proposer`, `m4-sonnet-pilot-20261130` and `m4-sonnet-opt2-20261130` are absent, so the official selection
  cannot run on the N100 from raw. `m2-f1-grid` is there without its ledger and without arrays.
- *Pilot loops with full attempts and `arrays.npz`:* `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. This unit reads no array itself; the replay
  program's N100 trial reads them (`docs/rederive/replay.md` section 2).
- *Ledgers on the N100:* `pilot-luna-20261010` has one; `pilot-controls-20261010` and `pilot-c2-20261014` have none
  (control runs make no paid call).

**The N100 try** (format and logic only; its values are compared with nothing). Three pilot runs share eight cells
in namespace `pilot` (instances `pool-000`, `pool-003`, `pool-007`, `pool-029`; n = 200; draws 0 and 1; F1, D1,
K = 100), so they can stand in for the three arms through `--try FILE` (section 8):
- the "sonnet" role: view and replay `pilot-controls-20261010`, proposer label `c5`, model null (its `c3r` and `c3t`
  lines are dropped and counted as another proposer's, as the original drops them);
- the "luna" role: view and replay `pilot-luna-20261010`, label `luna-flex`, model `gpt-6-luna`;
- the "glm" role: view and replay `pilot-c2-20261014`, label `c2`, model null.

The try needs the loop reader's pilot views and the replay program's pilot replays, both of which run on the N100. It
exercises the selection, the per-arm rows, the paired rows, the decomposition and the operations at n = 200; every
n = 2000 token is then "not computed: row has no loops". If a stand-in loop is not done, the selection refuses ("a
missing cell"); the try then uses another pairing of the pilot runs.

## 3. Inputs and formats

### 3.1 Paths (command-line options with defaults)

- `--loops-out DIR_L`, default: the folder `loops` beside DIR (DIR's parent joined with `loops`, as
  `results/rederive/<run_id>/loops/` sits beside `results/rederive/<run_id>/sonnet/`). The program reads:
  - `DIR_L/views/sonnet-joint.jsonl` (the Sonnet arm), `DIR_L/views/m2-f1-grid.jsonl` (luna) and
    `DIR_L/views/glm.jsonl` (GLM-5.3): the loop reader's views (`docs/rederive/loops.md` sections 3.2 and 8);
  - `DIR_L/meta.json`, only to record the loop reader's git commit and to check each view's sha256 against the output
    sha256 recorded there. A view whose sha256 differs refuses the run; a view the meta does not list is recorded as
    "unlisted" and read.
- `--replay-out DIR_R`, default: the folder `replay` beside DIR. The program reads:
  - `DIR_R/sonnet-joint/replay_loops.jsonl`, `DIR_R/f1-controls/replay_loops.jsonl` (luna's lines are among them) and
    `DIR_R/glm/replay_loops.jsonl`: the replay program's line files (`docs/rederive/replay.md` sections 5A-5B and 8);
  - `DIR_R/meta.json`, with the same sha256 check of each file against the output sha256 recorded there.
- The two Sonnet configs, `harness/configs/m4-sonnet-pilot.json` and `harness/configs/m4-sonnet-opt2.json`, to check the
  planned cells (4.2).
- `--B`, default 2000 (`PREREG.md:717`; the original's `B` in every one of its `meta.json` files).
- `--try FILE` (N100 try only; section 8) and, for the main session only, `--view-file ARM=PATH` and
  `--replay-file ARM=PATH` (open point 4).

The program takes no `--raw-root`: it opens no raw record (open point 6).

### 3.2 The view lines (one JSON object per line; `docs/rederive/loops.md` section 5.1)

A view holds the done loops of its runs, one line per loop, in run order and then in each run's loop-list order. A field
absent from a line reads as null. Fields used:

| Field | Type | Units | Meaning | Used for |
|---|---|---|---|---|
| `run_id`, `loop_id` | string | | the loop's key | duplicates; joins to the replay lines; diagnostics |
| `proposer_label`, `model_requested` | string or null | | the proposer variant and the model string requested | arm membership (4.2) |
| `namespace`, `instance_id` | string | | where the loop ran | cell; cluster |
| `draw` | int | | training draw index | cell |
| `n_val` | int | rows | validation size n | cell; su; rows; seed parts |
| `arm`, `disclosure` | string | | feedback arm and disclosure as the spec writes them | cell; arm key |
| `K` | int | proposals | the loop's own budget | cell; arm key |
| `done` | bool | | loop finished (exit done or truncated) | eligibility |
| `machine` | string | | machine profile | the mixed-machines refusal (4.2) |
| `truncated` | bool | | the loop stopped at its attempt cap below K | diagnostics only |
| the 21 flag fields of 4.3 | any JSON | | per-loop settings and pins | mixed-settings flag (C99) |
| `sigma0_ll` | number or null | nats | σ0, the exact SD of the starter's per-row log-loss on the draw | su |
| `V_0`, `T_0` | number | nats | index 0's validation log-loss and full-set true log-loss | gains; E3 |
| `reads[].K` | int | | the read point | which read |
| `reads[].V_K`, `reads[].T_K` | number; number or null | nats | the read's incumbent V and full-set T (T null when unknown) | gains; eligibility |
| `reads[].truncated` | bool | | the read is above the loop's K_reached | diagnostics only |
| `reads[].n_accepted`, `.n_accepted_false`, `.n_accepted_unresolved` | int | edits | accepted edits made by the read; those whose logged label is false; those whose label is unresolved | E4 |
| `ref.status`, `ref.R_ref` | string; number | nats | the joined reference pair's status and host R_ref | E3 |
| `failures.attempts`, `.valid`, `.replies`, `.cut_replies` | int | attempts | tried attempts; valid ones; attempts with a reply; cut replies (`docs/rederive/loops.md` section 4, "Failure counts") | C98 |
| `cost_usd_list` | number | USD | the sum of `cost_usd_list` over the loop's ledger calls (`docs/rederive/loops.md` section 4, "Calls, tokens and cost from the ledger") | C98 |

Recorded but not used in any value: `setting_id`, `variant_id`, `experiment`, `ref.R_ref_sandbox`,
`cost_usd_billed_est` (written to the diagnostics files only).

### 3.3 The replay lines (one JSON object per line; `docs/rederive/replay.md` sections 5A-5B)

| Field | Type | Units | Meaning | Used for |
|---|---|---|---|---|
| `run_id`, `loop_id` | string | | the loop's key | the join to the view line |
| `proposer_label` | string | | proposer variant | arm membership |
| `instance_id`, `draw`, `n_val`, `arm`, `K` | string, int, int, string, int | | the design factors a replay line carries | checked against the joined view line |
| `experiment` | string | | the spec's experiment | the arm label (4.7) |
| `truncated` | bool | | the loop's truncated flag | refusal if absent (4.7) |
| `real_path_reproduced` | bool | | the replay's own check | diagnostics only |
| `reads.valid[]` | list | | the reads in the `valid` candidate set, one per read point | C97 |
| `reads.valid[].K`, `.truncated`, `.incumbent` | int, bool, int or null | | the read | which read; the null-incumbent filter |
| `reads.valid[].A_K_SU`, `.S_K_SU` | number or null | SU | loop adaptivity and selection on noise, per loop, in SU (`docs/rederive/replay.md` 4J) | C97 |

A replay line carries no namespace and no disclosure. Its namespace is its joined view line's (4.7).

### 3.4 Keys and links

- A loop is (`run_id`, `loop_id`), unique across the three arms' views; a key in two lines (within or across the
  views) refuses the run **[from the original's code]**.
- A **cell** is the seven design factors (`namespace`, `instance_id`, `draw`, `n_val`, `arm`, `disclosure`, `K`), the
  experiment key's design factors without the proposer (`PREREG.md:713`; the seven-field form is **[from the original's
  code]**). The three arms' loops of one cell form one paired cell.
- A replay line joins its view line by (`run_id`, `loop_id`).
- The reference pair is already joined into each view line by the loop reader. The program joins nothing else.

### 3.5 Pins

The program checks:
- each view and replay file against its first-stage `meta.json` (3.1);
- the two Sonnet configs against their current hashes (a mismatch is recorded, not a refusal):

  | File | sha256 |
  |---|---|
  | `harness/configs/m4-sonnet-pilot.json` | `82d4205167c18df06ae7aae9b8fb81fba0eb269d2b4c67add2e9e0907718f23d` |
  | `harness/configs/m4-sonnet-opt2.json` | `cbbf64f4d3aa6f9e8d043f966ac71097fde1de2c7495e20b214d671127a827b8` |

The original's inputs, for the record (the program never opens them; it writes them into its `meta.json` beside the
sha256 of the first-stage file it read in their place; the first-stage comparisons check each against its stand-in):

| Arm | Original input (subcommands `filter`, `paired`, `decomp`) | sha256 | Stand-in here |
|---|---|---|---|
| sonnet | `results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130/loops.jsonl` | `6b2fe86eb84b5bddbf0ca9cd337bd7a36572c5b87a7fe4584c9bcc987b25f501` | view `sonnet-joint` |
| luna | `results/loops/m2-f1-grid/loops.jsonl` | `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a` | view `m2-f1-grid` |
| glm | `results/m4-estimands/m4-estimands-20261129/glm/loops.jsonl` | `6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27` | view `glm` |
| sonnet | `results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130/replay_loops.jsonl` (`decomp` only) | `b6d7342b8fdb651bff052682f40517fb1f37c8849b279ab85d0b4a14e78d6879` | replay `sonnet-joint` |
| luna | `results/m4-decomp/m4-decomp-20261129/f1-controls/replay_loops.jsonl` (`decomp` only) | `f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636` | replay `f1-controls` |
| glm | `results/m4-decomp/m4-decomp-20261129/glm/replay_loops.jsonl` (`decomp` only) | `dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193` | replay `glm` |

The original's `m4-sonnet-estimands-20261130` run read the filter's three `balanced-<arm>.jsonl` files, whose pins are
in the filter's `meta.json` (`outputs_sha256`); the main session holds them. Further record: the `filter`, `paired` and
`decomp` subcommands ran at git commit `820308dbfaf0c66ddba7238399c9fc917aefbd65`, the estimands run at
`19900adbc0a6622390da3406fbd1dbd2feee8592`, all with `PREREG.md` sha256
`df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d` (today's `PREREG.md` has the same hash) and numpy
2.5.3. The decomposition reused `analysis/m4_decomposition.py` at sha256
`fe579c6d9bbfe08fb26bd2fae89ced589c81201e90e60b150c55905c265741ac`.

## 4. Definitions

Approved texts, cited throughout:
- the arm and its fixed reading: `results/decisions.md:11246-11253` (what runs: the GLM-5.3 block's setup, experiment
  `m4-sonnet`, label `sonnet-medium`) and `:11281-11289` (the reading: "for each arm, on the ... shared cells: vgain and
  E1-E4 ... with PREREG's two-stage cluster bootstrap"; "the logged-replay decomposition (O_K, S_K, A_K)";
  "the paired per-cell differences, Sonnet − luna and Sonnet − GLM-5.3, resampled jointly by cell"; "cost per loop, the
  failure share and cut replies"; "Truncated loops carry forward. Cells with mixed settings are flagged, never
  refused");
- the unit rule, written before any block outcome: `results/decisions.md:11546-11550` ("The readings use completed loops
  only"; "A unit is the six instances at one n and one draw"; the completed loops of an incomplete unit are reported
  separately), and the run ids `:11551-11554`;
- the decomposition and operations on the shared cells: `results/decisions.md:11661-11669` (the `valid` set, K = 10,
  30 and 100, per n and pooled, `m4_decomposition`'s own seed strings; "cost per loop, failure share and cut-reply
  share on the shared cells, from the `loops.jsonl` fields, with `loop_summary`'s own formulas");
- `PREREG.md` 6.1 (`:692-703` the estimands; `:712-719` the descriptive defaults: the join `:713`, the reads `:714`, E3
  from "ok" pairs with the host R_ref `:716`, the percentile two-stage cluster bootstrap `:717`, the candidate sets
  `:719`); 6.2 (`:723-735`, definition 8 and A_K = O_K_common − S_K); `:1123-1124` (the bootstrap and its unit: the loop
  for one arm at one n, the cell for a statistic that combines arms); `:1184` (cut replies); `:1198-1201` (carry
  forward); `:1207` (done loops); `:1212` (mixed settings flagged, never refused);
- the design doc's defaults as built, which `PREREG.md:712` adopts: `docs/m1-harness-design.md:139-142`, `:147`,
  `:149` (cut replies over every attempt with a reply; the cost and failure table);
- the shared statistics: `docs/g3-interface.md` section 6.1-6.4 (`:496-540`);
- the per-loop and per-read quantities: `docs/rederive/loops.md` section 4 and `docs/rederive/replay.md` section 4J,
  already computed in the first-stage outputs.

The per-arm rows (4.5) are the `estimands` group's estimator (`docs/rederive/estimands.md` 4.2-4.8 and section 6) on a
different call; the decomposition readings (4.7) are the `decomp` group's boot readings (`docs/rederive/decomp.md`
4.2-4.6 and section 6) on different lines. Both are restated here in full.

### 4.1 The arms

| Role | Official view | Official replay | `proposer_label` | `model_requested` | Arm key (4.5) | Arm label (4.7) |
|---|---|---|---|---|---|---|
| sonnet (S) | `sonnet-joint` | `sonnet-joint` | `sonnet-medium` | `claude-sonnet-5-5` | `F1/D1/K100/sonnet-medium` | `F1/m4-sonnet/K100/sonnet-medium` |
| luna (L) | `m2-f1-grid` | `f1-controls` | `luna-flex` | `gpt-6-luna` | `F1/D1/K100/luna-flex` | `F1/m2-f1-grid/K100/luna-flex` |
| glm (G) | `glm` | `glm` | `glm-low` | `zai-org/GLM-5.3` | `F1/D1/K100/glm-low` | `F1/m3-second-proposer/K100/glm-low` |

Labels and models: `results/decisions.md:11248-11249` and the configs (`harness/configs/m4-sonnet-*.json`,
`m2-f1-grid.json`, `m3-second-proposer.json`). The arm keys and labels are computed from the lines (4.5, 4.7); the
table gives what they must come out as in the official run. A try (section 8) replaces the first five columns.

### 4.2 The selection (C99; `results/decisions.md:11546-11550`)

1. **Reading.** Each arm's view, its lines in file order; blank lines skipped. A line with another `proposer_label` is
   dropped and counted. A line with the arm's label and another `model_requested` refuses the run
   **[from the original's code]**.
2. **Cells.** Each kept line's cell (3.4). A line lacking a design factor, or lacking `done` or `machine`, refuses the
   run. Two lines of one arm in one cell refuse the run ("a cell named twice") **[from the original's code]**.
3. **Completed Sonnet loops:** Sonnet's lines whose `done` is exactly true (a truncated loop is completed:
   `results/decisions.md:11547`; `PREREG.md:1207`). None at all refuses the run.
4. **Planned cells:** namespace `main`, arm `F1`, disclosure `D1`, K = 100, n in {200, 2000}, draws 0 to 4, and the six
   instances in the fixed order `pool-002`, `pool-004`, `pool-006`, `pool-013`, `pool-029`, `pool-035` (the order the
   opt2 config's `comment` gives each unit's instances; the cells are the two configs' `groups`;
   `results/decisions.md:11548` for the unit). The program builds them as stated here and checks that they equal the
   union, over both Sonnet configs, of every group's instances × `n_val` × `draws` with the config's `namespace`,
   `arms`, `disclosure` and `K`; a difference refuses the run. A completed Sonnet loop outside the planned cells refuses
   the run **[from the original's code]**.
5. **Units** (`results/decisions.md:11548`): for each n in ascending order and, within it, each draw in ascending order,
   the unit is the six planned cells at that (n, draw). A unit is **complete** when each of its six cells has a
   completed Sonnet loop.
6. **Sets.** The **balanced** set is every cell of the complete units. The **other** set is the cells of the incomplete
   units that hold a completed Sonnet loop. **Cell order** within a set: n, then draw, then the instance's position in
   the fixed order **[from the original's code]**.
7. **The other arms.** For every cell of either set, luna and GLM-5.3 must each have a line in that cell whose `done`
   is true; otherwise the run is refused ("a missing cell"). The three loops' `machine` values must be equal; otherwise
   the run is refused ("mixed machines") **[from the original's code]**.
8. **Kept lines** of a set and arm: that arm's lines in the set's cells, **in the arm's view order** (not cell order)
   **[from the original's code]**. These are the lines every later section reads.

Counts (C99):
- **planned_units**: the number of units (distinct (n, draw) pairs of the planned cells).
- **complete_units**: the number of complete units.
- **balanced_cells**: the number of cells in the balanced set.

Only the balanced set enters any token. The other set is computed for the diagnostics file and the mixed-settings
count (4.3).

### 4.3 Mixed settings, flagged (C99.luna_mixed_cells; `PREREG.md:1212`; `results/decisions.md:11287`)

For each cell of both sets, and for each other arm (luna, GLM-5.3), the cell's **mixed settings** with that arm are the
fields of this list, in this order, whose values differ between Sonnet's line and that arm's line:
`machine_time_factor`, `accept_predict_headroom`, `science_hash`, `template_version`, `prereg_version`, `setting_id`,
`history_window`, `accept_precision`, `feedback_digits`, `counting`, `truncated_K_rule`, `max_attempts`,
`full_scoring`, `prefix_rows`, `shadow_R`, `eval_mode`, `max_tokens`, `card_hash`, `image_id`, `limits`,
`host_packages` **[from the original's code: the list]**.

Two values are compared as their canonical JSON texts: `json.dumps(value, sort_keys=True, separators=(",", ":"))`
with ASCII escaping (Python's default), an absent field read as null **[from the original's code]**. (The original
compares the text itself when it is at most 80 characters long and otherwise the first 16 hex characters of its
sha256; this equals comparing the texts, barring a 64-bit hash collision.)

**cells_with_mixed_settings[arm]** = the number of cells, over both sets, whose mixed-settings list with that arm is
not empty. The token is luna's. A difference is flagged, never refused.

### 4.4 Per-loop values at a read K (`PREREG.md:694-703`, `:714`; `docs/g3-interface.md:211-220`)

A kept line is **eligible at K** when, checked in this order: `done` is true; it has a `reads` entry whose `K` equals
K; that entry's `T_K` is not null; `sigma0_ll` is neither null nor zero **[from the original's code: the last two
conditions and the order]**. For an eligible line, with e its read at K, as doubles:
- n = `n_val`; **su** = `sigma0_ll` / √n (`PREREG.md:207`, `:220`);
- **vgain** = `V_0` − e.`V_K`; **tgain** = `T_0` − e.`T_K` (E2 in nats);
- **O_SU** = (vgain − tgain) / su (E1 in SU); **tgain_SU** = tgain / su (E2 in SU); **vgain_SU** = vgain / su.

Use exactly this order of operations (the loop reader's arithmetic for `reads[].E1_SU`). The program does not read the
view's own `E1_SU` and `E2_SU` for its values; it counts in `meta.json` the eligible lines where its O_SU or tgain_SU
differs from the view's `E1_SU` or `E2_SU` by more than 1e-12 × max(1, |value|), as a consistency check.

All tokens use K = 100. Every planned loop's own budget is K = 100, so its read at K = 100 is its final read; a
truncated loop's read there carries forward (`PREREG.md:1200`).

### 4.5 The per-arm rows (C95; `results/decisions.md:11282`; `PREREG.md:692-703`, `:716-717`)

- **The call:** the balanced set's kept lines of the three arms, concatenated in the order sonnet, luna, glm (the
  original's `--loops` order), each arm's lines in its kept order.
- **The arm key** of a line: its `arm`, its `disclosure`, the letter K followed by its own `K`, and its
  `proposer_label`, joined by "/" (for example `F1/D1/K100/luna-flex`) **[from the original's code]**.
- **A row** is (namespace, arm key, n) at read K = 100, subset "all". Its loops are the call's lines eligible at K = 100
  with that key and n, **in call order**. A row with no loop does not exist; its tokens are "not computed: row has no
  loops". Two loops of one row in one (namespace, instance, draw) cell refuse the run **[from the original's code]**.
- **loops** = the number of the row's loops (C95.loops_n200 is the Sonnet row's at n = 200).
- **E1_SU, E2_SU, vgain_SU points:** the arithmetic mean over the row's loops of O_SU, tgain_SU and vgain_SU
  respectively (`PREREG.md:717`; the original uses numpy's mean).
- **E4_fpr point** (`PREREG.md:701`; labels as logged, `PREREG.md:348-357`): per loop, from its read at K = 100,
  f = `n_accepted_false` and d = `n_accepted` − `n_accepted_unresolved`; the point is Σ f / Σ d over the row's loops,
  none when Σ d ≤ 0. A read without the three counts refuses the run **[from the original's code]**. An accepted edit
  with an unresolved label leaves the denominator but, when its logged label is false, still counts in f, since
  `n_accepted_false` is not split by status **[from the original's code]**.
- **E3_host point** (`PREREG.md:700`, `:716`; ratio of means): take the row's loops, in row order, whose `ref.status` is
  `"ok"` and whose `ref.R_ref` is not null; leave out a loop whose `T_0` − `R_ref` is exactly zero (counted as
  `zero_denominator`) **[from the original's code]**; the point is Σ tgain / Σ (`T_0` − `R_ref`) over the loops kept,
  none when none are kept or that sum is ≤ 0. Its **own loop count** is the number kept.
- **Intervals** (section 6, streams a and r): an estimate has an interval only when its own loop count is at least 2
  and it has a point **[from the original's code]**. For E1, E2, vgain and E4 the count is the row's loops; for E3 the
  kept loops.

### 4.6 The paired rows (C96; `results/decisions.md:11284`; `PREREG.md:1124`)

For the balanced set, each other arm X (luna, GLM-5.3), and each n among the Sonnet kept lines' `n_val` values (in
ascending order), at K = 100:
1. **Sides.** Side a: Sonnet's kept lines at n; side b: X's kept lines at n. Each side's eligible lines at K = 100
   (4.4) with their per-loop values.
2. **Pairs.** Key each eligible line by (namespace, `instance_id`, `draw`, `n_val`). The pairs are the keys present on
   both sides; `only_a` and `only_b` count the keys of one side only. **Pair order:** n, then draw, then the instance's
   position in the fixed instance order of 4.2 **[from the original's code]**. A row with no pair does not exist.
3. **cells** = the number of pairs (C96.cells_n200 is the Sonnet minus luna row's at n = 200).
4. **E1, E2, vgain (means of differences):** per pair, d = a's value − 1.0 × b's value, for O_SU (E1), tgain_SU (E2)
   and vgain_SU. The point is the arithmetic mean of d over the pairs.
5. **E4 (difference of ratios of sums):** per pair, f and d as in 4.5 from each side's line (its read at K = 100). The
   point is (Σ f_a / Σ d_a) − (Σ f_b / Σ d_b) over all pairs; none when either side's Σ d ≤ 0
   **[from the original's code]**.
6. **E3_host (difference of ratios of sums):** keep the pairs where **both** lines' `ref.status` is `"ok"` and both
   `ref.R_ref` are not null (count the others as `no_ok_ref`); then, with den_a = a's `T_0` − a's `R_ref` and den_b
   likewise, leave out a pair where either den is exactly zero (count `zero_denominator`). The point is
   (Σ tgain_a / Σ den_a) − (Σ tgain_b / Σ den_b) over the kept pairs, none when either sum of dens is ≤ 0. Its own
   count is the number of kept pairs **[from the original's code: the two-sided "ok" rule and the zero rule]**.
7. **Intervals** (section 6, stream p): only when the estimate's count (pairs, or E3's kept pairs) is at least 2 and it
   has a point **[from the original's code]**.

Each side's own value on the paired cells (the original's `point_a`, `point_b`) goes to the diagnostics file; it is no
token.

### 4.7 The decomposition readings (C97; `results/decisions.md:11283`, `:11664-11667`; `PREREG.md:723-735`)

1. **The replay lines of an arm:** for each of the arm's kept lines (both sets; only the balanced set's enter a
   reading), its replay line from the arm's replay file, joined by (`run_id`, `loop_id`), among the replay lines whose
   `proposer_label` is the arm's (others dropped and counted). **[from the original's code, the checks]:**
   - a kept loop without a replay line refuses the decomposition ("a missing cell in <arm>'s replay");
   - the joined line's `instance_id`, `draw`, `n_val`, `arm` and `K` must equal the view line's, or it refuses;
   - a Sonnet replay line outside the planned cells, or whose loop is not among Sonnet's view lines, refuses;
   - a luna or GLM-5.3 replay line whose loop is not among that arm's view lines but whose design factors equal a
     selected cell's refuses ("a cell named twice"); other unjoined replay lines are dropped and counted;
   - each joined line must have `reads.valid` as a list, an `experiment`, and a boolean `truncated`; each of its
     `reads.valid` entries must have an integer `K`, a boolean `truncated` and an `incumbent` key; otherwise it
     refuses.

   Each joined line takes its view line's `namespace`.
2. **The arm label** of a joined line: its `arm`, its `experiment`, the letter K followed by its own `K`, and its
   `proposer_label`, joined by "/". The experiment stands in for the disclosure, which replay lines do not carry
   **[from the original's code]**. An arm's joined lines with more than one label refuse the decomposition.
3. **Boot rows:** for each joined line and each `reads.valid` entry whose `incumbent` is not null and whose `K` is one of
   10, 30, 100, 300, one row with: namespace, `instance_id`, `draw`, `n_val`, `run_id`, `loop_id`, the read K, and the
   values `A_K_SU` and `S_K_SU` (null when absent, null or not finite). This is the subset "all": truncated loops and
   truncated reads included (`PREREG.md:1200-1201`).
4. **Row order:** sorted by (namespace as text, `instance_id` as text, `draw` as an integer, `n_val` as an integer,
   `run_id` as text, `loop_id` as text), ascending, plain codepoint comparison of the texts
   **[from the original's code]**. This order, not the files' line order, sets the units' order (section 6).
5. **A reading** for quantity Q (`A_K_SU` or `S_K_SU`) at (arm, n, K = 100): the rows of that arm at read K = 100 and
   that `n_val`, in row order, whose Q is not null. **Point** = the arithmetic mean of Q over them (numpy's mean in the
   original). With no row: no reading.
6. **SE and interval** **[from the original's code, the whole item]:** SE = the sample SD (ddof 1) of the defined
   replicates (section 6, stream d). It exists only when the reading has at least 2 units, at least 2 defined
   replicates, and the SD is above 1e-12 × max(1, s), where s is the largest |Q| over the reading's rows. The interval
   is written only when the SE exists; otherwise the `_lo` and `_hi` tokens are "not computed: no interval".

The candidate set is `valid` only (`results/decisions.md:11664`; `PREREG.md:719`, `:751`). The pooled-over-n readings
and the other quantities (O_K, O_K_common, O'_K, A'_K) are no tokens of this group; computing them is optional and
changes no token (each reading has its own stream).

### 4.8 Operations (C98; `results/decisions.md:11285`, `:11668`; `docs/m1-harness-design.md:149`; `PREREG.md:1184`)

Per arm, over all of the arm's balanced kept lines (both n pooled; the original's `n_val` "all"), in kept order:
- **attempts** = Σ `failures.attempts`; **valid** = Σ `failures.valid`; **failed** = attempts − valid
  **[from the original's code: failed is attempts minus valid, not a count of failed statuses]**;
- **failure_share** = failed / attempts, none when attempts is 0;
- **replies** = Σ `failures.replies`; **cut_replies** = Σ `failures.cut_replies` (cut replies over every attempt with a
  reply, `docs/m1-harness-design.md:149`);
- **cost_per_loop_list** = the arithmetic mean over the lines of `cost_usd_list` (the original uses Python's
  `statistics.fmean`); **cost_total_list** = the sum of `cost_usd_list` over the lines, added left to right in kept
  order (Python's built-in `sum`) **[from the original's code: the list-price column, the mean and the sum]**.

Each count is the integer nearest its sum **[from the original's code]**. If any line lacks a field these read (absent
or null), every number built on that field is "not available" for the arm, with the count of lines lacking it; it is
never computed from another source **[from the original's code]**. A field that is not a number (or is a boolean)
refuses the run.

### 4.9 Writing values

Nothing is rounded: points, interval ends, shares and costs are written unrounded as JSON numbers at full double
precision; counts as integers **[from the original's code: no rounding before the summary file]**. Formatting to the
printed text is the comparator's job. An interval end that is infinite is written as null with a note.

## 5. Tokens

Notation:
- **A(X, n)**: the per-arm row (4.5) of arm X ∈ {S, L, G} (4.1) at n, read K = 100, subset all. Original file
  `results/m4-estimands/m4-sonnet-estimands-20261130/balanced/summary.json`, `rows[]` where namespace `main`, arm = X's
  arm key, `n_val` n, `K` 100, subset `all`; fields `E1_SU`, `E2_SU`, `vgain_SU`, `E4_fpr`, `E3_host`, each with
  `point` and `ci95` [low, high], and `loops`.
- **P(X, n)**: the paired row (4.6) "Sonnet minus X", X ∈ {L, G}, balanced set, at n, K = 100, subset all. Original file
  `results/m4-sonnet-cells/m4-sonnet-cells-20261130/paired/summary.json`, `rows[]` where set `balanced`, comparison
  `sonnet-minus-luna` or `sonnet-minus-glm`, `n_val` n, `K` 100, subset `all`; fields `values.<V>.point` and
  `values.<V>.ci95`, and `cells`.
- **D(X, n)**: the decomposition reading (4.7) of arm X, balanced set, at n, K = 100, candidates `valid`, subset all.
  Original file `results/m4-sonnet-cells/m4-sonnet-cells-20261130/decomp/summary.json`, `decomposition[]` where set
  `balanced`, `arm_key` sonnet, luna or glm, `n_val` n, `K` 100, candidates `valid`, subset `all`; fields
  `A_K_SU` and `S_K_SU`, each with `point` and `ci95`.
- **O(X)**: the operations of arm X (4.8). Original file: the same decomp `summary.json`, `operations[]` where set
  `balanced`, `arm_key` X, `n_val` "all".
- **The selection's counts** (4.2, 4.3). Original file: the paired `summary.json`, `selection.counts`.
- "pt", "hi", "lo": the point and the high and low ends of the 95 per cent interval.
- Streams (section 6.3): **a(X, n, V)** per-arm mean, **r(X, n, V)** per-arm ratio, **p(n, F)** paired,
  **d(X, n, Q)** decomposition.

Classes follow the plan's match rules (`results/decisions.md:12102-12113`): E for points, counts, shares and costs;
B for interval ends, which fall under rule E when the program reproduces the seed scheme and B (section 6.6).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| C95.glm_e1_n200 | E1 optimism in SU, GLM-5.3, shared cells, n = 200 | E1_SU pt of A(G, 200) (4.5) | signed:2 | E | `E1_SU.point` |
| C95.glm_e1_n2000 | the same at n = 2000 | E1_SU pt of A(G, 2000) (4.5) | signed:2 | E | `E1_SU.point` |
| C95.glm_e1_n2000_hi | upper end of C95.glm_e1_n2000's interval | E1_SU hi of A(G, 2000) (4.5, 6) | signed:2 | B | stream a(G, 2000, E1_SU); `ci95[1]` |
| C95.glm_e1_n2000_lo | lower end of the same interval | E1_SU lo of A(G, 2000) | signed:2 | B | same stream; `ci95[0]` |
| C95.glm_e1_n200_hi | upper end of C95.glm_e1_n200's interval | E1_SU hi of A(G, 200) | signed:2 | B | stream a(G, 200, E1_SU) |
| C95.glm_e1_n200_lo | lower end of the same interval | E1_SU lo of A(G, 200) | signed:2 | B | same stream |
| C95.glm_e2_n200 | E2 true gain in SU, GLM-5.3, n = 200 | E2_SU pt of A(G, 200) (4.5) | signed:2 | E | `E2_SU.point` |
| C95.glm_e2_n2000 | the same at n = 2000 | E2_SU pt of A(G, 2000) | signed:2 | E | `E2_SU.point` |
| C95.glm_e2_n2000_hi | upper end of C95.glm_e2_n2000's interval | E2_SU hi of A(G, 2000) | signed:2 | B | stream a(G, 2000, E2_SU) |
| C95.glm_e2_n2000_lo | lower end of the same interval | E2_SU lo of A(G, 2000) | signed:2 | B | same stream |
| C95.glm_e2_n200_hi | upper end of C95.glm_e2_n200's interval | E2_SU hi of A(G, 200) | signed:2 | B | stream a(G, 200, E2_SU) |
| C95.glm_e2_n200_lo | lower end of the same interval | E2_SU lo of A(G, 200) | signed:2 | B | same stream |
| C95.glm_e3_n200 | E3 headroom closed, host R_ref, GLM-5.3, n = 200 | E3_host pt of A(G, 200) (4.5) | fixed:2 | E | `E3_host.point`; note its own loop count and `zero_denominator` |
| C95.glm_e3_n2000 | the same at n = 2000 | E3_host pt of A(G, 2000) | fixed:2 | E | `E3_host.point` |
| C95.glm_e3_n2000_hi | upper end of C95.glm_e3_n2000's interval | E3_host hi of A(G, 2000) | fixed:2 | B | stream r(G, 2000, E3_host); write the unrounded end |
| C95.glm_e3_n2000_lo | lower end of the same interval | E3_host lo of A(G, 2000) | fixed:2 | B | same stream |
| C95.glm_e3_n200_hi | upper end of C95.glm_e3_n200's interval | E3_host hi of A(G, 200) | fixed:2 | B | stream r(G, 200, E3_host) |
| C95.glm_e3_n200_lo | lower end of the same interval | E3_host lo of A(G, 200) | fixed:2 | B | same stream |
| C95.glm_e4_n200 | E4 false-promotion rate, GLM-5.3, n = 200 | E4_fpr pt of A(G, 200) (4.5) | fixed:2 | E | `E4_fpr.point` |
| C95.glm_e4_n2000 | the same at n = 2000 | E4_fpr pt of A(G, 2000) | fixed:2 | E | `E4_fpr.point`; write the unrounded value |
| C95.glm_e4_n2000_hi | upper end of C95.glm_e4_n2000's interval | E4_fpr hi of A(G, 2000) | fixed:2 | B | stream r(G, 2000, E4_fpr) |
| C95.glm_e4_n2000_lo | lower end of the same interval | E4_fpr lo of A(G, 2000) | fixed:2 | B | same stream |
| C95.glm_e4_n200_hi | upper end of C95.glm_e4_n200's interval | E4_fpr hi of A(G, 200) | fixed:2 | B | stream r(G, 200, E4_fpr) |
| C95.glm_e4_n200_lo | lower end of the same interval | E4_fpr lo of A(G, 200) | fixed:2 | B | same stream |
| C95.glm_vg_n200 | validation gain in SU, GLM-5.3, n = 200 | vgain_SU pt of A(G, 200) (4.5) | signed:2 | E | `vgain_SU.point` |
| C95.glm_vg_n2000 | the same at n = 2000 | vgain_SU pt of A(G, 2000) | signed:2 | E | `vgain_SU.point` |
| C95.glm_vg_n2000_hi | upper end of C95.glm_vg_n2000's interval | vgain_SU hi of A(G, 2000) | signed:2 | B | stream a(G, 2000, vgain_SU) |
| C95.glm_vg_n2000_lo | lower end of the same interval | vgain_SU lo of A(G, 2000) | signed:2 | B | same stream |
| C95.glm_vg_n200_hi | upper end of C95.glm_vg_n200's interval | vgain_SU hi of A(G, 200) | signed:2 | B | stream a(G, 200, vgain_SU) |
| C95.glm_vg_n200_lo | lower end of the same interval | vgain_SU lo of A(G, 200) | signed:2 | B | same stream |
| C95.loops_n200 | loops in the Sonnet 5.5 per-arm row at n = 200 | loops of A(S, 200) (4.5) | int | E | `loops` |
| C95.luna_e1_n200 | E1 optimism in SU, gpt-6-luna, shared cells, n = 200 | E1_SU pt of A(L, 200) (4.5) | signed:2 | E | `E1_SU.point` |
| C95.luna_e1_n2000 | the same at n = 2000 | E1_SU pt of A(L, 2000) | signed:2 | E | `E1_SU.point` |
| C95.luna_e1_n2000_hi | upper end of C95.luna_e1_n2000's interval | E1_SU hi of A(L, 2000) | signed:2 | B | stream a(L, 2000, E1_SU) |
| C95.luna_e1_n2000_lo | lower end of the same interval | E1_SU lo of A(L, 2000) | signed:2 | B | same stream |
| C95.luna_e1_n200_hi | upper end of C95.luna_e1_n200's interval | E1_SU hi of A(L, 200) | signed:2 | B | stream a(L, 200, E1_SU) |
| C95.luna_e1_n200_lo | lower end of the same interval | E1_SU lo of A(L, 200) | signed:2 | B | same stream |
| C95.luna_e2_n200 | E2 true gain in SU, gpt-6-luna, n = 200 | E2_SU pt of A(L, 200) | signed:2 | E | `E2_SU.point` |
| C95.luna_e2_n2000 | the same at n = 2000 | E2_SU pt of A(L, 2000) | signed:2 | E | `E2_SU.point` |
| C95.luna_e2_n2000_hi | upper end of C95.luna_e2_n2000's interval | E2_SU hi of A(L, 2000) | signed:2 | B | stream a(L, 2000, E2_SU) |
| C95.luna_e2_n2000_lo | lower end of the same interval | E2_SU lo of A(L, 2000) | signed:2 | B | same stream |
| C95.luna_e2_n200_hi | upper end of C95.luna_e2_n200's interval | E2_SU hi of A(L, 200) | signed:2 | B | stream a(L, 200, E2_SU) |
| C95.luna_e2_n200_lo | lower end of the same interval | E2_SU lo of A(L, 200) | signed:2 | B | same stream |
| C95.luna_e3_n200 | E3 headroom closed, host R_ref, gpt-6-luna, n = 200 | E3_host pt of A(L, 200) | fixed:2 | E | `E3_host.point` |
| C95.luna_e3_n2000 | the same at n = 2000 | E3_host pt of A(L, 2000) | fixed:2 | E | `E3_host.point` |
| C95.luna_e3_n2000_hi | upper end of C95.luna_e3_n2000's interval | E3_host hi of A(L, 2000) | fixed:2 | B | stream r(L, 2000, E3_host) |
| C95.luna_e3_n2000_lo | lower end of the same interval | E3_host lo of A(L, 2000) | fixed:2 | B | same stream |
| C95.luna_e3_n200_hi | upper end of C95.luna_e3_n200's interval | E3_host hi of A(L, 200) | fixed:2 | B | stream r(L, 200, E3_host) |
| C95.luna_e3_n200_lo | lower end of the same interval | E3_host lo of A(L, 200) | fixed:2 | B | same stream |
| C95.luna_e4_n200 | E4 false-promotion rate, gpt-6-luna, n = 200 | E4_fpr pt of A(L, 200) | fixed:2 | E | `E4_fpr.point` |
| C95.luna_e4_n2000 | the same at n = 2000 | E4_fpr pt of A(L, 2000) | fixed:2 | E | `E4_fpr.point` |
| C95.luna_e4_n2000_hi | upper end of C95.luna_e4_n2000's interval | E4_fpr hi of A(L, 2000) | fixed:2 | B | stream r(L, 2000, E4_fpr) |
| C95.luna_e4_n2000_lo | lower end of the same interval | E4_fpr lo of A(L, 2000) | fixed:2 | B | same stream |
| C95.luna_e4_n200_hi | upper end of C95.luna_e4_n200's interval | E4_fpr hi of A(L, 200) | fixed:2 | B | stream r(L, 200, E4_fpr) |
| C95.luna_e4_n200_lo | lower end of the same interval | E4_fpr lo of A(L, 200) | fixed:2 | B | same stream |
| C95.luna_vg_n200 | validation gain in SU, gpt-6-luna, n = 200 | vgain_SU pt of A(L, 200) | signed:2 | E | `vgain_SU.point` |
| C95.luna_vg_n2000 | the same at n = 2000 | vgain_SU pt of A(L, 2000) | signed:2 | E | `vgain_SU.point` |
| C95.luna_vg_n2000_hi | upper end of C95.luna_vg_n2000's interval | vgain_SU hi of A(L, 2000) | signed:2 | B | stream a(L, 2000, vgain_SU) |
| C95.luna_vg_n2000_lo | lower end of the same interval | vgain_SU lo of A(L, 2000) | signed:2 | B | same stream |
| C95.luna_vg_n200_hi | upper end of C95.luna_vg_n200's interval | vgain_SU hi of A(L, 200) | signed:2 | B | stream a(L, 200, vgain_SU) |
| C95.luna_vg_n200_lo | lower end of the same interval | vgain_SU lo of A(L, 200) | signed:2 | B | same stream |
| C95.sonnet_e1_n200 | E1 optimism in SU, Sonnet 5.5, n = 200 | E1_SU pt of A(S, 200) | signed:2 | E | `E1_SU.point` |
| C95.sonnet_e1_n2000 | the same at n = 2000 | E1_SU pt of A(S, 2000) | signed:2 | E | `E1_SU.point` |
| C95.sonnet_e1_n2000_hi | upper end of C95.sonnet_e1_n2000's interval | E1_SU hi of A(S, 2000) | signed:2 | B | stream a(S, 2000, E1_SU) |
| C95.sonnet_e1_n2000_lo | lower end of the same interval | E1_SU lo of A(S, 2000) | signed:2 | B | same stream |
| C95.sonnet_e1_n200_hi | upper end of C95.sonnet_e1_n200's interval | E1_SU hi of A(S, 200) | signed:2 | B | stream a(S, 200, E1_SU) |
| C95.sonnet_e1_n200_lo | lower end of the same interval | E1_SU lo of A(S, 200) | signed:2 | B | same stream |
| C95.sonnet_e2_n200 | E2 true gain in SU, Sonnet 5.5, n = 200 | E2_SU pt of A(S, 200) | signed:2 | E | `E2_SU.point` |
| C95.sonnet_e2_n2000 | the same at n = 2000 | E2_SU pt of A(S, 2000) | signed:2 | E | `E2_SU.point` |
| C95.sonnet_e2_n2000_hi | upper end of C95.sonnet_e2_n2000's interval | E2_SU hi of A(S, 2000) | signed:2 | B | stream a(S, 2000, E2_SU) |
| C95.sonnet_e2_n2000_lo | lower end of the same interval | E2_SU lo of A(S, 2000) | signed:2 | B | same stream |
| C95.sonnet_e2_n200_hi | upper end of C95.sonnet_e2_n200's interval | E2_SU hi of A(S, 200) | signed:2 | B | stream a(S, 200, E2_SU) |
| C95.sonnet_e2_n200_lo | lower end of the same interval | E2_SU lo of A(S, 200) | signed:2 | B | same stream |
| C95.sonnet_e3_n200 | E3 headroom closed, host R_ref, Sonnet 5.5, n = 200 | E3_host pt of A(S, 200) | fixed:2 | E | `E3_host.point` |
| C95.sonnet_e3_n2000 | the same at n = 2000 | E3_host pt of A(S, 2000) | fixed:2 | E | `E3_host.point` |
| C95.sonnet_e3_n2000_hi | upper end of C95.sonnet_e3_n2000's interval | E3_host hi of A(S, 2000) | fixed:2 | B | stream r(S, 2000, E3_host) |
| C95.sonnet_e3_n2000_lo | lower end of the same interval | E3_host lo of A(S, 2000) | fixed:2 | B | same stream |
| C95.sonnet_e3_n200_hi | upper end of C95.sonnet_e3_n200's interval | E3_host hi of A(S, 200) | fixed:2 | B | stream r(S, 200, E3_host) |
| C95.sonnet_e3_n200_lo | lower end of the same interval | E3_host lo of A(S, 200) | fixed:2 | B | same stream |
| C95.sonnet_e4_n200 | E4 false-promotion rate, Sonnet 5.5, n = 200 | E4_fpr pt of A(S, 200) | fixed:2 | E | `E4_fpr.point` |
| C95.sonnet_e4_n2000 | the same at n = 2000 | E4_fpr pt of A(S, 2000) | fixed:2 | E | `E4_fpr.point` |
| C95.sonnet_e4_n2000_hi | upper end of C95.sonnet_e4_n2000's interval | E4_fpr hi of A(S, 2000) | fixed:2 | B | stream r(S, 2000, E4_fpr) |
| C95.sonnet_e4_n2000_lo | lower end of the same interval | E4_fpr lo of A(S, 2000) | fixed:2 | B | same stream |
| C95.sonnet_e4_n200_hi | upper end of C95.sonnet_e4_n200's interval | E4_fpr hi of A(S, 200) | fixed:2 | B | stream r(S, 200, E4_fpr) |
| C95.sonnet_e4_n200_lo | lower end of the same interval | E4_fpr lo of A(S, 200) | fixed:2 | B | same stream |
| C95.sonnet_vg_n200 | validation gain in SU, Sonnet 5.5, n = 200 | vgain_SU pt of A(S, 200) | signed:2 | E | `vgain_SU.point` |
| C95.sonnet_vg_n2000 | the same at n = 2000 | vgain_SU pt of A(S, 2000) | signed:2 | E | `vgain_SU.point` |
| C95.sonnet_vg_n2000_hi | upper end of C95.sonnet_vg_n2000's interval | vgain_SU hi of A(S, 2000) | signed:2 | B | stream a(S, 2000, vgain_SU) |
| C95.sonnet_vg_n2000_lo | lower end of the same interval | vgain_SU lo of A(S, 2000) | signed:2 | B | same stream |
| C95.sonnet_vg_n200_hi | upper end of C95.sonnet_vg_n200's interval | vgain_SU hi of A(S, 200) | signed:2 | B | stream a(S, 200, vgain_SU) |
| C95.sonnet_vg_n200_lo | lower end of the same interval | vgain_SU lo of A(S, 200) | signed:2 | B | same stream |
| C96.cells_n200 | paired cells, Sonnet minus luna, n = 200 | cells of P(L, 200) (4.6 step 3) | int | E | `cells` |
| C96.s_glm_e1_n200 | Sonnet minus GLM-5.3, mean per-cell difference in E1 (SU), n = 200 | E1 pt of P(G, 200) (4.6 step 4) | signed:2 | E | `values.E1_SU.point` |
| C96.s_glm_e1_n2000 | the same at n = 2000 | E1 pt of P(G, 2000) | signed:2 | E | `values.E1_SU.point` |
| C96.s_glm_e1_n2000_hi | upper end of C96.s_glm_e1_n2000's interval | E1 hi of P(G, 2000) (4.6, 6) | signed:2 | B | stream p(2000, O_SU); `values.E1_SU.ci95[1]` |
| C96.s_glm_e1_n2000_lo | lower end of the same interval | E1 lo of P(G, 2000) | signed:2 | B | same stream |
| C96.s_glm_e1_n200_hi | upper end of C96.s_glm_e1_n200's interval | E1 hi of P(G, 200) | signed:2 | B | stream p(200, O_SU) |
| C96.s_glm_e1_n200_lo | lower end of the same interval | E1 lo of P(G, 200) | signed:2 | B | same stream |
| C96.s_glm_e2_n200 | Sonnet minus GLM-5.3, mean per-cell difference in E2 (SU), n = 200 | E2 pt of P(G, 200) (4.6 step 4) | signed:2 | E | `values.E2_SU.point` |
| C96.s_glm_e2_n2000 | the same at n = 2000 | E2 pt of P(G, 2000) | signed:2 | E | `values.E2_SU.point` |
| C96.s_glm_e2_n2000_hi | upper end of C96.s_glm_e2_n2000's interval | E2 hi of P(G, 2000) | signed:2 | B | stream p(2000, tgain_SU) |
| C96.s_glm_e2_n2000_lo | lower end of the same interval | E2 lo of P(G, 2000) | signed:2 | B | same stream |
| C96.s_glm_e2_n200_hi | upper end of C96.s_glm_e2_n200's interval | E2 hi of P(G, 200) | signed:2 | B | stream p(200, tgain_SU) |
| C96.s_glm_e2_n200_lo | lower end of the same interval | E2 lo of P(G, 200) | signed:2 | B | same stream |
| C96.s_glm_e3_n200 | Sonnet minus GLM-5.3, difference of E3 host ratios of sums, n = 200 | E3_host pt of P(G, 200) (4.6 step 6) | signed:2 | E | `values.E3_host.point`; note kept pairs, `no_ok_ref`, `zero_denominator` |
| C96.s_glm_e3_n2000 | the same at n = 2000 | E3_host pt of P(G, 2000) | signed:2 | E | `values.E3_host.point` |
| C96.s_glm_e3_n2000_hi | upper end of C96.s_glm_e3_n2000's interval | E3_host hi of P(G, 2000) | signed:2 | B | stream p(2000, E3_host) |
| C96.s_glm_e3_n2000_lo | lower end of the same interval | E3_host lo of P(G, 2000) | signed:2 | B | same stream |
| C96.s_glm_e3_n200_hi | upper end of C96.s_glm_e3_n200's interval | E3_host hi of P(G, 200) | signed:2 | B | stream p(200, E3_host) |
| C96.s_glm_e3_n200_lo | lower end of the same interval | E3_host lo of P(G, 200) | signed:2 | B | same stream |
| C96.s_glm_e4_n200 | Sonnet minus GLM-5.3, difference of E4 ratios of sums, n = 200 | E4_fpr pt of P(G, 200) (4.6 step 5) | signed:2 | E | `values.E4_fpr.point` |
| C96.s_glm_e4_n2000 | the same at n = 2000 | E4_fpr pt of P(G, 2000) | signed:2 | E | `values.E4_fpr.point` |
| C96.s_glm_e4_n2000_hi | upper end of C96.s_glm_e4_n2000's interval | E4_fpr hi of P(G, 2000) | signed:2 | B | stream p(2000, E4_fpr) |
| C96.s_glm_e4_n2000_lo | lower end of the same interval | E4_fpr lo of P(G, 2000) | signed:2 | B | same stream |
| C96.s_glm_e4_n200_hi | upper end of C96.s_glm_e4_n200's interval | E4_fpr hi of P(G, 200) | signed:2 | B | stream p(200, E4_fpr) |
| C96.s_glm_e4_n200_lo | lower end of the same interval | E4_fpr lo of P(G, 200) | signed:2 | B | same stream |
| C96.s_glm_vg_n200 | Sonnet minus GLM-5.3, mean per-cell difference in validation gain (SU), n = 200 | vgain pt of P(G, 200) (4.6 step 4) | signed:2 | E | `values.vgain_SU.point` |
| C96.s_glm_vg_n2000 | the same at n = 2000 | vgain pt of P(G, 2000) | signed:2 | E | `values.vgain_SU.point` |
| C96.s_glm_vg_n2000_hi | upper end of C96.s_glm_vg_n2000's interval | vgain hi of P(G, 2000) | signed:2 | B | stream p(2000, vgain_SU) |
| C96.s_glm_vg_n2000_lo | lower end of the same interval | vgain lo of P(G, 2000) | signed:2 | B | same stream |
| C96.s_glm_vg_n200_hi | upper end of C96.s_glm_vg_n200's interval | vgain hi of P(G, 200) | signed:2 | B | stream p(200, vgain_SU) |
| C96.s_glm_vg_n200_lo | lower end of the same interval | vgain lo of P(G, 200) | signed:2 | B | same stream |
| C96.s_luna_e1_n200 | Sonnet minus luna, mean per-cell difference in E1 (SU), n = 200 | E1 pt of P(L, 200) (4.6 step 4) | signed:2 | E | `values.E1_SU.point` |
| C96.s_luna_e1_n2000 | the same at n = 2000 | E1 pt of P(L, 2000) | signed:2 | E | `values.E1_SU.point` |
| C96.s_luna_e1_n2000_hi | upper end of C96.s_luna_e1_n2000's interval | E1 hi of P(L, 2000) | signed:2 | B | stream p(2000, O_SU), the same stream and cells as C96.s_glm_e1_n2000's |
| C96.s_luna_e1_n2000_lo | lower end of the same interval | E1 lo of P(L, 2000) | signed:2 | B | same stream |
| C96.s_luna_e1_n200_hi | upper end of C96.s_luna_e1_n200's interval | E1 hi of P(L, 200) | signed:2 | B | stream p(200, O_SU) |
| C96.s_luna_e1_n200_lo | lower end of the same interval | E1 lo of P(L, 200) | signed:2 | B | same stream |
| C96.s_luna_e2_n200 | Sonnet minus luna, mean per-cell difference in E2 (SU), n = 200 | E2 pt of P(L, 200) | signed:2 | E | `values.E2_SU.point` |
| C96.s_luna_e2_n2000 | the same at n = 2000 | E2 pt of P(L, 2000) | signed:2 | E | `values.E2_SU.point` |
| C96.s_luna_e2_n2000_hi | upper end of C96.s_luna_e2_n2000's interval | E2 hi of P(L, 2000) | signed:2 | B | stream p(2000, tgain_SU) |
| C96.s_luna_e2_n2000_lo | lower end of the same interval | E2 lo of P(L, 2000) | signed:2 | B | same stream |
| C96.s_luna_e2_n200_hi | upper end of C96.s_luna_e2_n200's interval | E2 hi of P(L, 200) | signed:2 | B | stream p(200, tgain_SU) |
| C96.s_luna_e2_n200_lo | lower end of the same interval | E2 lo of P(L, 200) | signed:2 | B | same stream |
| C96.s_luna_e3_n200 | Sonnet minus luna, difference of E3 host ratios of sums, n = 200 | E3_host pt of P(L, 200) (4.6 step 6) | signed:2 | E | `values.E3_host.point` |
| C96.s_luna_e3_n2000 | the same at n = 2000 | E3_host pt of P(L, 2000) | signed:2 | E | `values.E3_host.point` |
| C96.s_luna_e3_n2000_hi | upper end of C96.s_luna_e3_n2000's interval | E3_host hi of P(L, 2000) | signed:2 | B | stream p(2000, E3_host) |
| C96.s_luna_e3_n2000_lo | lower end of the same interval | E3_host lo of P(L, 2000) | signed:2 | B | same stream |
| C96.s_luna_e3_n200_hi | upper end of C96.s_luna_e3_n200's interval | E3_host hi of P(L, 200) | signed:2 | B | stream p(200, E3_host) |
| C96.s_luna_e3_n200_lo | lower end of the same interval | E3_host lo of P(L, 200) | signed:2 | B | same stream |
| C96.s_luna_e4_n200 | Sonnet minus luna, difference of E4 ratios of sums, n = 200 | E4_fpr pt of P(L, 200) (4.6 step 5) | signed:2 | E | `values.E4_fpr.point` |
| C96.s_luna_e4_n2000 | the same at n = 2000 | E4_fpr pt of P(L, 2000) | signed:2 | E | `values.E4_fpr.point` |
| C96.s_luna_e4_n2000_hi | upper end of C96.s_luna_e4_n2000's interval | E4_fpr hi of P(L, 2000) | signed:2 | B | stream p(2000, E4_fpr) |
| C96.s_luna_e4_n2000_lo | lower end of the same interval | E4_fpr lo of P(L, 2000) | signed:2 | B | same stream |
| C96.s_luna_e4_n200_hi | upper end of C96.s_luna_e4_n200's interval | E4_fpr hi of P(L, 200) | signed:2 | B | stream p(200, E4_fpr) |
| C96.s_luna_e4_n200_lo | lower end of the same interval | E4_fpr lo of P(L, 200) | signed:2 | B | same stream |
| C96.s_luna_vg_n200 | Sonnet minus luna, mean per-cell difference in validation gain (SU), n = 200 | vgain pt of P(L, 200) | signed:2 | E | `values.vgain_SU.point` |
| C96.s_luna_vg_n2000 | the same at n = 2000 | vgain pt of P(L, 2000) | signed:2 | E | `values.vgain_SU.point` |
| C96.s_luna_vg_n2000_hi | upper end of C96.s_luna_vg_n2000's interval | vgain hi of P(L, 2000) | signed:2 | B | stream p(2000, vgain_SU) |
| C96.s_luna_vg_n2000_lo | lower end of the same interval | vgain lo of P(L, 2000) | signed:2 | B | same stream |
| C96.s_luna_vg_n200_hi | upper end of C96.s_luna_vg_n200's interval | vgain hi of P(L, 200) | signed:2 | B | stream p(200, vgain_SU) |
| C96.s_luna_vg_n200_lo | lower end of the same interval | vgain lo of P(L, 200) | signed:2 | B | same stream |
| C99.cells_balanced | cells in the balanced set | balanced_cells (4.2) | int | E | `selection.counts.balanced_cells` |
| C99.luna_mixed_cells | cells whose Sonnet and luna loops differ in a setting (flagged, never refused) | cells_with_mixed_settings for luna (4.3) | int | E | `selection.counts.cells_with_mixed_settings.luna` |
| C99.units_complete | complete units (six instances at one n and draw, each with a completed Sonnet loop) | complete_units (4.2) | int | E | `selection.counts.complete_units` |
| C99.units_planned | planned units | planned_units (4.2) | int | E | `selection.counts.planned_units`; a design count, from the planned cells |
| C97.glm_a_n200 | A_K loop adaptivity in SU, GLM-5.3, shared cells, n = 200, K = 100 | A_K_SU pt of D(G, 200) (4.7) | signed:2 | E | `A_K_SU.point` |
| C97.glm_a_n2000 | the same at n = 2000 | A_K_SU pt of D(G, 2000) | signed:2 | E | `A_K_SU.point` |
| C97.glm_a_n2000_hi | upper end of C97.glm_a_n2000's interval | A_K_SU hi of D(G, 2000) (4.7, 6) | signed:2 | B | stream d(G, 2000, A_K_SU) |
| C97.glm_a_n2000_lo | lower end of the same interval | A_K_SU lo of D(G, 2000) | signed:2 | B | same stream |
| C97.glm_a_n200_hi | upper end of C97.glm_a_n200's interval | A_K_SU hi of D(G, 200) | signed:2 | B | stream d(G, 200, A_K_SU) |
| C97.glm_a_n200_lo | lower end of the same interval | A_K_SU lo of D(G, 200) | signed:2 | B | same stream |
| C97.glm_s_n200 | S_K selection on noise in SU, GLM-5.3, n = 200, K = 100 | S_K_SU pt of D(G, 200) | signed:2 | E | `S_K_SU.point` |
| C97.glm_s_n2000 | the same at n = 2000 | S_K_SU pt of D(G, 2000) | signed:2 | E | `S_K_SU.point` |
| C97.glm_s_n2000_hi | upper end of C97.glm_s_n2000's interval | S_K_SU hi of D(G, 2000) | signed:2 | B | stream d(G, 2000, S_K_SU) |
| C97.glm_s_n2000_lo | lower end of the same interval | S_K_SU lo of D(G, 2000) | signed:2 | B | same stream |
| C97.glm_s_n200_hi | upper end of C97.glm_s_n200's interval | S_K_SU hi of D(G, 200) | signed:2 | B | stream d(G, 200, S_K_SU) |
| C97.glm_s_n200_lo | lower end of the same interval | S_K_SU lo of D(G, 200) | signed:2 | B | same stream |
| C97.luna_a_n200 | A_K in SU, gpt-6-luna, shared cells, n = 200, K = 100 | A_K_SU pt of D(L, 200) | signed:2 | E | `A_K_SU.point` |
| C97.luna_a_n2000 | the same at n = 2000 | A_K_SU pt of D(L, 2000) | signed:2 | E | `A_K_SU.point` |
| C97.luna_a_n2000_hi | upper end of C97.luna_a_n2000's interval | A_K_SU hi of D(L, 2000) | signed:2 | B | stream d(L, 2000, A_K_SU) |
| C97.luna_a_n2000_lo | lower end of the same interval | A_K_SU lo of D(L, 2000) | signed:2 | B | same stream |
| C97.luna_a_n200_hi | upper end of C97.luna_a_n200's interval | A_K_SU hi of D(L, 200) | signed:2 | B | stream d(L, 200, A_K_SU) |
| C97.luna_a_n200_lo | lower end of the same interval | A_K_SU lo of D(L, 200) | signed:2 | B | same stream |
| C97.luna_s_n200 | S_K in SU, gpt-6-luna, n = 200, K = 100 | S_K_SU pt of D(L, 200) | signed:2 | E | `S_K_SU.point` |
| C97.luna_s_n2000 | the same at n = 2000 | S_K_SU pt of D(L, 2000) | signed:2 | E | `S_K_SU.point` |
| C97.luna_s_n2000_hi | upper end of C97.luna_s_n2000's interval | S_K_SU hi of D(L, 2000) | signed:2 | B | stream d(L, 2000, S_K_SU) |
| C97.luna_s_n2000_lo | lower end of the same interval | S_K_SU lo of D(L, 2000) | signed:2 | B | same stream |
| C97.luna_s_n200_hi | upper end of C97.luna_s_n200's interval | S_K_SU hi of D(L, 200) | signed:2 | B | stream d(L, 200, S_K_SU) |
| C97.luna_s_n200_lo | lower end of the same interval | S_K_SU lo of D(L, 200) | signed:2 | B | same stream |
| C97.sonnet_a_n200 | A_K in SU, Sonnet 5.5, n = 200, K = 100 | A_K_SU pt of D(S, 200) | signed:2 | E | `A_K_SU.point` |
| C97.sonnet_a_n2000 | the same at n = 2000 | A_K_SU pt of D(S, 2000) | signed:2 | E | `A_K_SU.point` |
| C97.sonnet_a_n2000_hi | upper end of C97.sonnet_a_n2000's interval | A_K_SU hi of D(S, 2000) | signed:2 | B | stream d(S, 2000, A_K_SU) |
| C97.sonnet_a_n2000_lo | lower end of the same interval | A_K_SU lo of D(S, 2000) | signed:2 | B | same stream |
| C97.sonnet_a_n200_hi | upper end of C97.sonnet_a_n200's interval | A_K_SU hi of D(S, 200) | signed:2 | B | stream d(S, 200, A_K_SU) |
| C97.sonnet_a_n200_lo | lower end of the same interval | A_K_SU lo of D(S, 200) | signed:2 | B | same stream |
| C97.sonnet_s_n200 | S_K in SU, Sonnet 5.5, n = 200, K = 100 | S_K_SU pt of D(S, 200) | signed:2 | E | `S_K_SU.point` |
| C97.sonnet_s_n2000 | the same at n = 2000 | S_K_SU pt of D(S, 2000) | signed:2 | E | `S_K_SU.point` |
| C97.sonnet_s_n2000_hi | upper end of C97.sonnet_s_n2000's interval | S_K_SU hi of D(S, 2000) | signed:2 | B | stream d(S, 2000, S_K_SU) |
| C97.sonnet_s_n2000_lo | lower end of the same interval | S_K_SU lo of D(S, 2000) | signed:2 | B | same stream |
| C97.sonnet_s_n200_hi | upper end of C97.sonnet_s_n200's interval | S_K_SU hi of D(S, 200) | signed:2 | B | stream d(S, 200, S_K_SU) |
| C97.sonnet_s_n200_lo | lower end of the same interval | S_K_SU lo of D(S, 200) | signed:2 | B | same stream |
| C98.glm_attempts | GLM-5.3 proposer attempts on the shared cells, pooled over n | attempts of O(G) (4.8) | int_commas | E | `attempts` |
| C98.glm_cost_nall | GLM-5.3 mean cost per loop at list prices (USD), pooled over n | cost_per_loop_list of O(G) (4.8) | usd:2 | E | `cost_per_loop_list.mean` |
| C98.glm_cut | GLM-5.3 cut replies, pooled over n | cut_replies of O(G) | int | E | `cut_replies` |
| C98.glm_fail_nall | GLM-5.3 failure share (failed / attempts), pooled over n | failure_share of O(G) | pct:1 | E | `failure_share`; write the fraction |
| C98.glm_failed | GLM-5.3 failed attempts, pooled over n | failed of O(G) | int_commas | E | `failed` |
| C98.glm_replies | GLM-5.3 attempts with a reply, pooled over n | replies of O(G) | int_commas | E | `replies` |
| C98.glm_total | GLM-5.3 total cost at list prices (USD) over its shared-cell loops | cost_total_list of O(G) | usd:2 | E | `cost_total_list` |
| C98.luna_attempts | gpt-6-luna proposer attempts, pooled over n | attempts of O(L) | int_commas | E | `attempts` |
| C98.luna_cost_nall | gpt-6-luna mean cost per loop at list prices (USD) | cost_per_loop_list of O(L) | usd:2 | E | `cost_per_loop_list.mean` |
| C98.luna_cut | gpt-6-luna cut replies | cut_replies of O(L) | int | E | `cut_replies` |
| C98.luna_fail_nall | gpt-6-luna failure share | failure_share of O(L) | pct:1 | E | `failure_share`; write the fraction |
| C98.luna_failed | gpt-6-luna failed attempts | failed of O(L) | int_commas | E | `failed` |
| C98.luna_replies | gpt-6-luna attempts with a reply | replies of O(L) | int_commas | E | `replies` |
| C98.luna_total | gpt-6-luna total cost at list prices (USD) | cost_total_list of O(L) | usd:2 | E | `cost_total_list` |
| C98.sonnet_attempts | Sonnet 5.5 proposer attempts, pooled over n | attempts of O(S) | int_commas | E | `attempts` |
| C98.sonnet_cost_nall | Sonnet 5.5 mean cost per loop at list prices (USD) | cost_per_loop_list of O(S) | usd:2 | E | `cost_per_loop_list.mean` |
| C98.sonnet_cut | Sonnet 5.5 cut replies | cut_replies of O(S) | int | E | `cut_replies` |
| C98.sonnet_fail_nall | Sonnet 5.5 failure share | failure_share of O(S) | pct:1 | E | `failure_share`; write the fraction |
| C98.sonnet_failed | Sonnet 5.5 failed attempts | failed of O(S) | int_commas | E | `failed` |
| C98.sonnet_replies | Sonnet 5.5 attempts with a reply | replies of O(S) | int_commas | E | `replies` |
| C98.sonnet_total | Sonnet 5.5 total cost at list prices (USD) | cost_total_list of O(S) | usd:2 | E | `cost_total_list` |

## 6. Resampling and seeds

The approved scheme is a percentile two-stage cluster bootstrap with a fixed seed (`PREREG.md:717`, `:1098`, `:1123`),
B = 2000 (the original's `B` in each `meta.json`), with the arms of a paired statistic "resampled jointly by cell"
(`results/decisions.md:11284`; `PREREG.md:1124`). The generator, the draw order and the quantile convention are
`docs/g3-interface.md` section 6 (`:496-540`). Choices only the original settles are marked.

### 6.1 Units, clusters and their order

The cluster is always `instance_id`. No strata: each estimate is resampled on its own, with one fresh generator.

| Estimate | Unit | Unit order |
|---|---|---|
| per-arm E1, E2, vgain, E4 (4.5) | the loop | the row's loops in call order (4.5) |
| per-arm E3 (4.5) | the loop | the kept loops, in call order, numbered on that subset **[from the original's code]** |
| paired means and E4 (4.6) | the (namespace, `instance_id`, `draw`) cell, one per pair | pair order (4.6 step 2) |
| paired E3 (4.6) | the cell | the kept pairs, in pair order, numbered on that subset **[from the original's code]** |
| decomposition (4.7) | the loop (one row per loop at K = 100 and one n) | the reading's rows in the sort order of 4.7 step 4, after the null filter **[from the original's code]** |

**Instance groups:** the units grouped by `instance_id`, the groups numbered in order of the label's first appearance
among the estimate's units (`docs/g3-interface.md:511`). Note that in 4.5 the Sonnet row's first instance is that of
the first line of the `sonnet-joint` view, not the first of the fixed instance order.

### 6.2 Draws (`docs/g3-interface.md:505-515`)

For an estimate with U units in I instance groups, the generator G gives B replicates, in order b = 1 ... B:
1. if I = 1, the drawn groups are the one group; otherwise draw `G.integers(0, I, I)` and take the groups in that drawn
   order;
2. for each drawn group in turn, of size s, draw `G.integers(0, s, s)` (positions within the group, in the group's unit
   order) and add 1 to the multiplicity of each drawn unit;
3. replicate b's multiplicities w_1 ... w_U form row b of W. Each loop, pair or row takes its unit's multiplicity.

### 6.3 Generator and seed parts (`docs/g3-interface.md:498-503`)

The generator for a part list p_1 ... p_m is
`numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), ..., crc32(p_m)]))`, with crc32 =
`zlib.crc32` of the part's text (`str` of the part) encoded as UTF-8. The seed string, recorded per estimate, is
`"/".join(["20261016", p_1, ..., p_m])`; parts hold slashes, so always build the generator from the part list, never by
splitting the string. The four streams **[from the original's code: every part list]**:

| Stream | Parts | Notes |
|---|---|---|
| a(X, n, V) | `inference`, `mean`, `m4-estimands`, X's arm key (one part), `n<n>`, `K100`, V | V is the literal `E1_SU`, `E2_SU` or `vgain_SU`, the value's name (not the per-loop field's) |
| r(X, n, V) | `inference`, `ratio`, `m4-estimands`, X's arm key, `n<n>`, `K100`, V | V is `E4_fpr` or `E3_host` |
| p(n, F) | `inference`, `paired`, F, `1.0`, `m4-sonnet-cells`, `balanced`, `n<n>`, `K100` | F is the per-loop field for the means (`O_SU` for E1, `tgain_SU` for E2, `vgain_SU`) and the literal `E4_fpr` or `E3_host` for the ratios; `1.0` is the text of the float coefficient of b's side |
| d(X, n, Q) | `m4-decomp`, X's arm label (one part), `n<n>`, `K100`, Q | no `inference` prefix; Q is `A_K_SU` or `S_K_SU` |

Here n is written as an integer (`n200`, `n2000`); the arm keys and labels are those of 4.1 as computed from the lines.
Consequences, all **[from the original's code]**:
- neither the namespace, nor the set, nor the run is a part of a or r: the luna and GLM-5.3 per-arm rows use the same
  streams as the `estimands` group's rows of the same arm key, n and K, each on its own loops;
- the comparison is not a part of p: Sonnet minus luna and Sonnet minus GLM-5.3 at one n draw the same cell
  multiplicities for each F;
- d's parts are the `decomp` group's own: a luna or GLM-5.3 reading here shares its stream with that group's reading of
  the same arm label, n and K, each on its own rows.

### 6.4 Replicates

- **Per-arm means (4.5):** replicate b = Σ_u w_bu v_u / Σ_u w_bu over the row's loops, v the loop's O_SU, tgain_SU or
  vgain_SU; undefined when Σ w = 0 (cannot happen under 6.2).
- **Per-arm ratios (4.5):** replicate b = Σ_u w_bu num_u / Σ_u w_bu den_u when the denominator sum is > 0, else
  undefined; (num, den) = (f, d) for E4 and (tgain, `T_0` − `R_ref`) for E3.
- **Paired means (4.6):** replicate b = Σ w_b d / Σ w_b over the pairs, d the per-pair difference.
- **Paired ratio differences (4.6):** with one W for both sides, replicate b = ratio_a,b − ratio_b,b, each side's
  ratio = Σ w num / Σ w den over the pairs (kept pairs for E3); undefined when either side's denominator sum is ≤ 0
  **[from the original's code]**.
- **Decomposition (4.7):** replicate b = Σ w_b Q / Σ w_b over the reading's rows; undefined when Σ w = 0.

### 6.5 The interval, the quantile convention and undefined replicates

- An equal-tailed percentile interval at the 95 per cent level: with L the double nearest to ninety-five hundredths,
  q = (1.0 − L) / 2.0, computed in double precision in that order; the low end is the q-quantile and the high end the
  (1.0 − q)-quantile of the replicates **[from the original's code: the order of operations]**.
- The quantile is numpy's default (linear) method on the sorted values (`docs/g3-interface.md:533-537`): h = (N − 1)q,
  i = ⌊h⌋, f = h − i, giving s_i + f(s_{i+1} − s_i), or s_i when f = 0 or the neighbours are equal; with an infinite
  neighbour, that neighbour. `numpy.quantile` with its default method may be used on finite values.
- **Undefined replicates** **[from the original's code, per estimate]:**
  - per-arm means and paired means: rule "against" (`docs/g3-interface.md:529-537`): an undefined replicate is −∞ for
    the low end and +∞ for the high end, N = B. None is expected;
  - per-arm ratios, paired ratio differences and the decomposition: rule "drop": undefined replicates are left out, N
    is the number of defined ones, and their count is written in the token's note (`undefined`). With none defined,
    there is no interval.
- An infinite end is written as null with a note. When an interval is written: 4.5 and 4.6 (count ≥ 2 and a point),
  4.7 step 6 (the SE rule).
- **SE** (diagnostic, no token): the SD with ddof 1 of the defined replicates (4.5, 4.6: when the interval exists and at
  least 2 are defined; 4.7: step 6).

### 6.6 Exact reproduction

The written scheme lets the writer reproduce the original's replicates exactly, given:
- the same units in the same order. For 4.6 and 4.7 the order depends only on the cells and the sort key, not on file
  order. For 4.5 it depends on the views' line order, which the loop reader's comparison checks line for line against
  the original's inputs (`docs/rederive/loops.md` 5.3);
- the parts of 6.3 and B;
- numpy's `Generator` integer stream (PCG64 via `default_rng`); the original ran numpy 2.5.3 (its `meta.json`
  `packages`), which `uv.lock` pins;
- per-unit values equal to the original's within the first-stage comparisons' E tolerance (a last-bit difference moves a
  replicate only by rounding, which the E rule's note covers, `results/decisions.md:12103`).

So every B token is checked by rule E (`results/decisions.md:12104`). The program writes "seed scheme reproduced" and
the seed string in each B token's note, and B and the Python and numpy versions in `meta.json`. If a first-stage
comparison fails on a field this unit reads for an arm, the intervals built on that arm fall to the B rule's own-seed
tolerance, with at least the original's B.

## 7. Not redone

The program starts from these stored or first-stage outputs:
- **The per-loop quantities** (index 0's V and T, σ0, the reads at K with the full-set T, the accepted-edit counts, the
  reference join, the failure counts, the ledger costs): computed from raw by the loop reader
  (`docs/rederive/loops.md` section 4) and read here from its views. Not again here.
- **The logged replay** (definition 8 per loop: S_K over the shadow sets with leave-set-out T, A_K = O_K_common − S_K,
  in SU): computed from raw by the replay program (`docs/rederive/replay.md` sections 4A-4K) and read here from its
  `replay_loops.jsonl` files. Not again here.
- **Behind the first stage,** as those sheets say: the loops themselves (the LLM calls of Sonnet 5.5, gpt-6-luna and
  GLM-5.3, sandbox and host fits and predictions, the online acceptance path), the oracle's exact scoring on private
  rows and the shadow sets' sampled labels (stored in `proposals.jsonl` and `arrays.npz`), σ0 (`loop.json`), the
  paid-call accounting (the runs' `ledger.jsonl`), and the reference tuning (`results/ref-hpo/ref-hpo-20261004/pairs-*.jsonl`,
  `R_ref`).
- **The design**: the planned cells come from the two Sonnet configs and the decisions entries; nothing is re-planned.

## 8. The program's contract

- **Module:** `analysis/rederive/sonnet.py`.
- **Command:**

  ```
  uv run python -m analysis.rederive.sonnet --out DIR [--loops-out DIR_L] [--replay-out DIR_R] [--B 2000]
      [--try FILE] [--view-file ARM=PATH ...] [--replay-file ARM=PATH ...]
  ```

  `--out` is required. The run refuses if DIR already holds any output named below. Defaults are those of 3.1; the
  official run uses them.
- **`--try FILE`** (the N100 try only): a JSON object
  `{"arms": {"sonnet": {...}, "luna": {...}, "glm": {...}}, "planned": {...}}`. Each arm object holds `view` and
  `replay` (names of the loop reader's view and the replay program's replay), `proposer_label` and `model_requested`
  (null allowed). `planned` holds `namespace`, `arm`, `disclosure`, `K`, `instances` (in the units' instance order),
  `n_val` and `draws`. Under `--try` the config check of 4.2 step 4 is skipped, the planned cells are the try's, and
  `meta.json` says `"try": true`; everything else is unchanged. Section 2 gives the stand-ins.
- **`--view-file ARM=PATH` / `--replay-file ARM=PATH`**: read that arm's lines from PATH instead of the first-stage
  output, recording the path and sha256. For the main session's optional mid-chain check only (open point 4); the
  writer never points them at a committed or target file.
- **Outputs:**
  - `DIR/values.json`:
    `{"unit": "sonnet", "values": {<token id>: <unrounded number>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears in exactly one of `values` and
    `not_computed`.
    - Counts are integers; points, interval ends, shares and costs are floats.
    - Notes: for every B token, its seed string and "seed scheme reproduced"; for every E3 token, the estimate's own
      count and its `zero_denominator` (and, for C96, `no_ok_ref`); for every ratio interval, the number of undefined
      replicates; for C98 tokens, the arm's line count.
    - Reasons for "not computed": "view <v> missing", "replay <r> missing", "decomposition refused: <reason>", "row has
      no loops", "no point", "fewer than 2 loops" (or "pairs"), "no interval (fewer than 2 units or replicates that do
      not vary)", "interval end infinite", "not available: <field> missing on <k> lines".
    - The program knows the token-to-estimate map from section 5 (hard-coded). It does not read
      `docs/rederive/tokens/sonnet.json` (section 9).
  - Diagnostics for a miss investigator (the comparator does not read them):
    - `DIR/cells.jsonl`: one line per cell of both sets, in set and cell order: set, the seven design factors, the
      three loops' (`run_id`, `loop_id`), `machine`, and the mixed-settings lists with luna and GLM-5.3. The main
      session can compare it with the original filter's `selection.balanced` list.
    - `DIR/rows.jsonl`: one line per per-arm row (4.5) at K = 100 (K = 10 and 30 may be added), with `loops`,
      `instances`, the count of truncated loops, and for each of E1_SU, E2_SU, vgain_SU, E4_fpr, E3_host: `point`,
      `ci95`, `se`, `B`, `undefined`, the count, `seed_string` (and `zero_denominator` for E3).
    - `DIR/paired.jsonl`: one line per paired row (4.6): comparison, n, `cells`, `instances`, `only_a`, `only_b`, and
      per value `point`, `ci95`, `se`, `undefined`, the count, `seed_string`, and each side's own value.
    - `DIR/decomp.jsonl`: one line per (arm, n) reading at K = 100: the arm label, loops, units, and for `A_K_SU` and
      `S_K_SU` `point`, `ci95`, `se`, `undefined`, rows, `seed_string`; and per arm the counts of replay lines kept,
      dropped and not reproducing their logged path (`real_path_reproduced` not true).
    - `DIR/ops.jsonl`: per arm, pooled and per n: loops, attempts, valid, failed, failure_share, replies,
      cut_replies, both cost means and totals, and `not_available`.
  - `DIR/meta.json`:
    - `unit: "sonnet"`; `try`; the git commit and dirty flag; the command; the start and end UTC; the CPU seconds;
    - the loop reader's and the replay program's output folders, their `meta.json` sha256 and git commits;
    - every input file read (views, replay files, configs) with path, sha256, line count and the check against its
      first-stage meta; the original's pins of 3.5 beside them;
    - the selection's counts (4.2: lines read and dropped per arm, units, cells per set, cells with mixed settings per
      arm) and the decomposition's join counts;
    - the consistency count of 4.4;
    - B, the base seed, and the seed string of every estimate behind a token;
    - the `PREREG.md` sha256; the Python and numpy versions;
    - each output file's sha256.
- **Refusals:** a selection refusal (4.2 steps 1-7, 3.4's duplicate key, a view failing its sha256 check) stops the run:
  one stderr line `refused: <reason>`, naming no value, exit code 2, nothing written. A decomposition refusal (4.7
  step 1-2) leaves every C97 token "not computed" with the reason, and the rest of the run goes on.
- **Console:** only counts (lines, cells, units, rows, tokens computed and not computed), paths and sha256s, never a
  value.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It opens no raw record: its data are the first-stage outputs, read
  through code. By default it opens no committed `loops.jsonl`, `replay*`, summary or result file.
- **Libraries:** numpy and the standard library (`zlib`, `json`, `hashlib`, `math`, `statistics`). Nothing is imported
  from `analysis/` outside `analysis/rederive/`, and nothing from `gates/`, `controls/`, `anchor/`, `real/` or `tests/`.
  It may reuse functions of `analysis/rederive/estimands.py` and `analysis/rederive/decomp.py` if those exist, since
  they implement the same estimators from their own sheets.
- **Run time:** minutes on either machine.

## 9. Off limits for the writer

The writer may read: this sheet; `PREREG.md` and `PLAN.md`; `docs/` (with the seed scheme in `docs/g3-interface.md`
section 6, and the first-stage sheets `docs/rederive/loops.md` and `docs/rederive/replay.md`), except the token file
below; `results/decisions.md` lines `:11246-11253`, `:11281-11289`, `:11546-11554`, `:11661-11669` and
`:12042-12130` only; `harness/` (with `harness/configs/`), `bottomless/` and `instances/`.

The writer may not open, as files or by import:
- **The producing scripts and their imports:** `analysis/m4_sonnet_cells.py`, `analysis/m4_estimands.py`,
  `analysis/m4_decomposition.py`; what they import from `analysis/`: `analysis/inference.py`,
  `analysis/loop_summary.py`, `analysis/loop_replay.py`, `analysis/vprime_placebo.py`, `analysis/paper_numbers.py`,
  and what those import from `analysis/` (`analysis/contention_rules.py`, `analysis/g1_power.py`); every other file
  under `analysis/` except `analysis/rederive/`. Also `controls/` (`analysis/loop_summary.py` imports from it),
  `gates/`, `anchor/` and `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_m4_sonnet_cells.py`, `tests/test_m4_estimands.py`,
  `tests/test_m4_decomposition.py`, `tests/test_inference.py` and `tests/test_m4_sonnet_configs.py`.
  `tests/reference_replay.py` is not used by this unit.
- **The target result folders:**
  - `results/m4-sonnet-cells/` (all of `m4-sonnet-cells-20261130`: `filter/`, `paired/`, `decomp/`);
  - `results/m4-estimands/` (`m4-sonnet-estimands-20261130` and every other run there);
  - `results/loops/` (every committed `loops.jsonl`, `summary.*` and `replay*`, the joint Sonnet folder included);
  - `results/m4-decomp/` (the committed replay copies), `results/m4-figures/`, `results/gate-figures/`;
  - on the 285H, `results/raw/m4-decomp/`;
  - every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.
- **The token file** `docs/rederive/tokens/sonnet.json`: many of its `note` fields quote printed numbers. Section 5
  carries every id and locator the writer needs (open point 1).
- **`results/decisions.md`** beyond the lines named above. Later entries quote readings of this unit.

## 10. Open points (for the main session)

1. **The token file's notes quote printed numbers** (most C95, C96, C97 and C98 notes give the neighbouring interval
   ends or counts). `docs/` is open to writers under the plan (`results/decisions.md:12088`), so this sheet closes the
   token file to the writer (section 9) and carries the whole token-to-estimate map itself. The main session may instead
   strip those notes before any writer starts.
2. **Dependence on the first stage.** Every value comes from the loop reader's views `sonnet-joint`, `m2-f1-grid` and
   `glm` and the replay program's `sonnet-joint`, `f1-controls` and `glm` replays. Their comparisons must pass, before
   this unit's official run, on the fields of 3.2 (line order of the three views included, for 6.6) and 3.3. A miss in
   one of them is resolved first. The cost fields (`cost_usd_list`) need the ledgers of `m2-f1-grid`,
   `m3-second-proposer` and both Sonnet runs on the 285H; `docs/rederive/loops.md` 3.7 pins the first two, and records
   no pin for the Sonnet ledgers.
3. **The official machine.** The split assumes the 285H holds the loop records, ledgers and scored attempts' arrays of
   `m2-f1-grid`, `m2-controls`, `m2-c5-mixes` (the `f1-controls` replay reads them all), `m3-second-proposer` and both
   Sonnet runs, as the original first-stage runs there imply.
4. **An optional mid-chain check on the N100** (the main session decides; not part of the approved route). The six
   original first-stage files of 3.5 are committed. Pointed at with `--view-file` and `--replay-file`, the program
   computes every token from them on the N100, as the original did (`results/decisions.md:11680-11682`). This would
   separate a second-stage miss from a first-stage miss early. The researcher's choice was the full route
   (`results/decisions.md:12046`), so this could only sit beside the official run.
5. **Free cross-checks** (no values needed). If the balanced GLM-5.3 kept lines are the whole `glm` view in its order,
   the GLM-5.3 per-arm rows (4.5) must equal the `estimands` group's GLM-5.3 rows of the same n and K (same loops, same
   order, same streams), and the GLM-5.3 decomposition readings (4.7) must equal the `decomp` group's per-n readings
   of the arm label `F1/m3-second-proposer/K100/glm-low` (`results/decisions.md:11667`). The program records in
   `meta.json` whether its balanced GLM-5.3 line list equals the `glm` view's; the main session may compare the
   outputs.
6. **No `--raw-root`.** The plan's command form names `--raw-root`. This unit opens no raw record, so it takes
   `--loops-out` and `--replay-out` instead; its raw roots are the first stage's.
7. **Dropped checks.** The original refused any input that was not a committed git blob equal to HEAD's
   (`require_committed`). The re-derivation reads uncommitted first-stage outputs, checked by sha256 against their own
   `meta.json` instead. The `--try` mode and the two file overrides are additions to the plan's command form.
8. **What is not covered.** The other set (empty or not), the subsets "no truncated loops" and "no truncated reads", the
   reads at K = 10 and 30, E3 with the sandbox R_ref, the per-n operations rows, the billed-estimate costs, the
   pooled-over-n decomposition readings and the quantities O_K, O_K_common, O'_K and A'_K are no tokens of this group.
   The diagnostics files carry some of them for a miss investigator.
9. **The leak scan.** The sheet states settings the scan may hit: B (2000), the base seed, K = 100, n = 200 and 2000,
   the tolerances 1e-12 and 1e-9, the seed part `1.0`, line pointers and sha256 pins. Such hits are settings, not
   values.
10. **Instance order in the per-arm Sonnet row.** The Sonnet row's unit order (6.1) follows the `sonnet-joint` view,
    whose pilot run comes first. This matters only for the B tokens and is fixed by the view order, which the loop
    reader's comparison checks.
