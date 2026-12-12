# Sheet `climb`: optimism and the decomposition by measured climb type (group sheet)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers,
recorded before first use" (`:12042` to the end of the file). A blind writer implements `analysis/rederive/climb.py`
from this sheet alone. The sheet holds no result value: only meanings, rules, field names, paths, settings, seed parts
and file pins.

Pointers of the form `PREREG.md:NNN`, `PLAN.md:NNN`, `docs/...:NNN` and `results/decisions.md:NNN` are to approved
texts the writer may read (only the decisions lines named in section 9). Pointers into `analysis/` are for the main
session and a miss investigator; the writer never opens them. "**[from the original's code]**" marks a choice that no
approved text settles and that this sheet restates from the original's code; a match on such a point shows only that
the original computes what its own choice says.

---

## 1. What it re-derives

R39, the climb-type strata, an exploratory reading (`PREREG.md:764`, `:1159`; `PLAN.md:453`). The admitted SCM
instances fall into a two-step and a one-step stratum by their measured climb type (`PREREG.md:280-298`). For the luna
grid arm (F1, D1, K = 100), the program gives each stratum's plain mean over loops of optimism E1 and true gain E2 in
standard-error units (SU) at read K = 100, for n = 200, 2,000 and 20,000, and of selection on noise S_K and loop
adaptivity A_K (definition 8) at n = 200 and read K = 100. The tokens are the two-step minus one-step differences of
these means, with 95% percentile intervals from independent two-stage cluster bootstraps of the two strata, and the
two strata's loop counts behind S_K. Every per-loop input comes from the shared loop reader's and replay program's
outputs, so the chain runs from the raw loop records.

## 2. Where it runs

**Official machine: the 285H**, as the plan's table gives it (`results/decisions.md:12068`). No split (but see open
point 1). Reasons:
- The decomposition part reads the shared replay program's output (`docs/rederive/replay.md`) for the six replays
  `f1-controls`, `c3r-2k-20k`, `f0f3`, `k300`, `d2` and `glm`. That program reads every scored attempt's `arrays.npz`
  of their runs, which exist only on the 285H (`results/decisions.md:12044`; `docs/rederive/replay.md` section 2).
- The optimism part reads, by default, the shared loop reader's five views `f1-controls`, `f0f3`, `k300`, `d2` and
  `glm` (`docs/rederive/loops.md` section 3.2), the original's five inputs. Every run in them except `m2-f1-grid` has
  its loop records only on the 285H (`docs/rederive/loops.md` section 2).
- So both parts run in one 285H window, after the loop reader's and the replay program's official runs and after their
  comparisons have passed (open point 2). The computation takes minutes on either machine.

The original ran in two places: the optimism part on the N100 from the committed views (`results/decisions.md:10863`),
the decomposition part on the 285H (`:10821`).

**What the N100 holds** (`ls results/raw/loops/`):
- *Run folders with loop records* (`<run>/loops/<loop_id>/`): `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`,
  `pilot-c2-20261014`, `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `shakedown-20261006`. Not loop inputs: `diag-*`, `draws/`, `m2-strategy-tag*`,
  `m3-strategy-audit*`. There is no `results/raw/m4-decomp/` on the N100.
- *`m2-f1-grid`* holds a loop folder for every loop its `results/loops/m2-f1-grid/partition.json` lists, each with
  `spec.json`, `loop.json`, `proposals.jsonl` and `attempts/` (`train.py` only in each attempt folder, no
  `arrays.npz`). So the loop reader can write its complete `m2-f1-grid` view on the N100; the ledger fields it cannot
  fill there are not used by this unit.
- *Pilot loops with full attempts and `arrays.npz`*: `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. Each loop folder holds `spec.json`, `loop.json`,
  `proposals.jsonl`, `attempts/a<4 digits>/` (with `arrays.npz` beside `train.py`), `incumbent-a<4 digits>.npz`,
  `tmp/` and, in control loops, `sandbox_check.json`. This unit reads no array; they feed the replay program's N100
  trial, whose output this unit can then read.

**What a try on the N100 can check:**
1. First the loop reader on `m2-f1-grid` and the pilot runs, and the replay program's N100 trial on the pilot replays
   (`docs/rederive/replay.md` section 2).
2. `--loops-views m2-f1-grid --replays pilot-luna-20261010,pilot-controls-20261010,pilot-c2-20261014,dryrun-20261006`.
   This computes every C80 token from the rows the official run uses, if the expectation of open point 1 holds, and
   runs the decomposition path on pilot rows. The C92 tokens are then "not computed: no such group" (the pilot
   replays' arm labels name pilot experiments). **The writer never opens this try's `values.json`, `readings.jsonl`
   or `meta.json`**: they hold main-record values and counts. The console's counts (tokens computed and not
   computed, rows, groups) are enough to check the path; the main session reads the files.
3. `--loops-views pilot-luna-20261010,pilot-controls-20261010,pilot-c2-20261014 --replays none` runs the optimism path
   in the pilot namespace (the four pilot instances fall in both strata). Pilot values are not comparable with any
   token and are not reported; the try prints only counts, paths and sha256s, as every run does (section 8).
4. **Never mix pilot and main inputs in one call.** The group key holds no namespace (4.5), so pilot rows would pool
   with main rows under the same arm label.

## 3. Inputs and formats

### 3.1 Options (command line, with defaults)

- `--out DIR`, required. The run refuses if DIR already holds any output named in section 8.
- `--loops-out DIR_L`, default: the folder `loops` beside DIR (DIR's parent joined with `loops`, as
  `results/rederive/<run_id>/loops/` sits beside `results/rederive/<run_id>/climb/`). This is the loop reader's `--out`
  (`docs/rederive/loops.md` section 8). The program reads `DIR_L/views/<view>.jsonl` and `DIR_L/meta.json`.
- `--replay-out DIR_R`, default: the folder `replay` beside DIR. This is the replay program's `--out`
  (`docs/rederive/replay.md` section 8). The program reads `DIR_R/<replay>/replay_loops.jsonl`,
  `DIR_R/<replay>/replay_summary.json` and `DIR_R/meta.json`.
- `--loops-views NAME[,NAME...]`, default `f1-controls,f0f3,k300,d2,glm` (the original's five `--loops` files, in its
  command's order). The value `none` skips the optimism part.
- `--replays NAME[,NAME...]`, default `f1-controls,c3r-2k-20k,f0f3,k300,d2,glm` (the original's six `--replay`
  folders, in its command's order; `results/decisions.md:10821`). The value `none` skips the decomposition part.
- `--admission FILE`, default `results/admission/admission-20261002/meta.json` (pinned, 3.5).
- `--instances-dir DIR`, default `instances`.
- `--B`, default 2000 (`PREREG.md:717`; the original's `meta.json` `bootstrap.B`). Below 2 is refused.
- **For the main session only** (open point 5; never used in the writer's tries):
  - `--loops-file VIEW=PATH` (repeatable): read view VIEW from the file PATH instead of `DIR_L/views/VIEW.jsonl`, with
    no check against `DIR_L/meta.json`; its sha256 is recorded and compared with the pins of 3.5.
  - `--replay-dir NAME=PATH` (repeatable): read replay NAME from the folder PATH instead of `DIR_R/NAME`.
  - `--assume-namespace NS`: the namespace of a replay folder that holds `replay_loops.jsonl` but no
    `replay_summary.json`. Without it, a missing summary refuses the part.

The program takes no `--raw-root` (open point 4): it opens no raw record.

### 3.2 The loop reader's view lines (optimism part)

`DIR_L/views/<view>.jsonl`: one JSON object per line, done loops only, in the loop reader's order
(`docs/rederive/loops.md` sections 3.2, 4.2 and 5.1). A field absent from a line reads as null. Fields used:

| Field | Type | Units | Meaning | Used for |
|---|---|---|---|---|
| `run_id`, `loop_id` | string | | the loop's key | duplicates check; sort key |
| `namespace` | string | | data namespace (`main` for the M2 runs) | left-out rule (4.2); sort key; cell |
| `instance_id` | string | | SCM pool instance | stratum (4.1); cluster; cell; sort key |
| `draw` | int | | training draw index | cell; sort key |
| `n_val` | int | rows | validation size n | group; SU; seed part |
| `arm` | string | | feedback arm (`F0`, `F1`, `F3`, ...) | arm label |
| `disclosure` | string | | `D1` or `D2` | arm label |
| `K` | int | proposals | the loop's own budget | arm label |
| `proposer_label` | string | | variant label (`luna-flex`, `c2`, `c3r`, `glm-low`, ...) | arm label |
| `done` | bool | | loop done (views hold done lines only) | skip rule (4.3) |
| `sigma0_ll` | number or null | nats per row | σ0, the oracle's SD of the draw's starter's per-row log-loss | SU (4.3) |
| `V_0`, `T_0` | number | nats per row | index 0's validation log-loss and full-set true log-loss | gains (4.3) |
| `reads[].K` | int | proposals | the read point | read K |
| `reads[].V_K`, `reads[].T_K` | number or null | nats per row | the incumbent's validation log-loss and full-set true log-loss | gains (4.3) |
| `reads[].truncated` | bool | | the read is above the loop's K_reached | diagnostics |
| `reads[].E1_SU`, `reads[].E2_SU` | number or null | SU | the loop reader's E1 and E2 in SU | cross-check only (4.3) |

**Checks on the view files.** For each named view, the program reads `DIR_L/meta.json` and looks for the sha256 that
it lists for that output file (matched by the file's path or name). A file whose sha256 differs refuses the part. A
file the meta does not list is recorded as "unlisted" and read. A named view that does not exist refuses the part (the
loop reader writes a view only when every run of it was read, `docs/rederive/loops.md` section 8).

### 3.3 The replay program's output (decomposition part)

**`DIR_R/<replay>/replay_loops.jsonl`**: one JSON object per replayed loop (`docs/rederive/replay.md` sections 4K and
5A-5B). A field absent from a line reads as null. Fields used:

| Field | Type | Units | Meaning | Used for |
|---|---|---|---|---|
| `run_id`, `loop_id` | string | | the loop's key | duplicates check; sort key |
| `experiment` | string | | the spec's experiment name (for example `m2-f1-grid`, `m2-controls`, `m2-k300`) | arm label (4.5) |
| `instance_id` | string | | SCM pool instance | stratum; cluster; cell; sort key |
| `draw` | int | | training draw index | cell; sort key |
| `n_val` | int | rows | validation size n | group; seed part |
| `arm` | string | | `F1`, `F0` or `F3` (a gated arm is refused) | arm label; refusal |
| `K` | int | proposals | the loop's own budget | arm label |
| `proposer_label` | string | | variant label | arm label |
| `disclosure` | string | | not written by the replay program; read only if present (4.5) | arm label |
| `reads.valid[].K` | int | proposals | the read point | read K |
| `reads.valid[].incumbent` | int or null | | the read's incumbent attempt; null means no read | which reads count |
| `reads.valid[].truncated` | bool | | truncated read | diagnostics |
| `reads.valid[].S_K_SU` | number or null | SU | selection on noise S_K over σ0/√n | tokens |
| `reads.valid[].A_K_SU` | number or null | SU | loop adaptivity A_K = O_K_common − S_K over σ0/√n | tokens |

**`DIR_R/<replay>/replay_summary.json`** (`docs/rederive/replay.md` sections 4L and 5C): `namespaces` (list of
strings; must hold exactly one, given to every line of that replay) and `run_ids` (list of strings; gated-run
refusal).

**`DIR_R/meta.json`**: used only to record the replay program's git commit, to check that each named replay is marked
complete, and to check each read file's sha256 against the output sha256 it lists (matched by path or name). An
incomplete replay or a differing sha256 refuses the part; an unlisted file is recorded as "unlisted" and read.

### 3.4 The strata's sources

- **The admission record** (`--admission`): a JSON object. Fields used: the list `admitted`, and in each entry `id`
  (instance id, string) and `measured_climb` (`two_step` or `one_step`). Do **not** use `climb_type`, which is the
  design intent: pool-009's design intent is one-step but its measured type is two-step (`PREREG.md:298`). No other
  key of this file is read.
- **The instance cards** (`--instances-dir`): for each admitted id, `<instances-dir>/<id>.json`, the field
  `meta.admission.measured_climb` (`PREREG.md:295`). Used only as a cross-check (4.1).

### 3.5 Pins

- **Checked (refuse on mismatch):** `results/admission/admission-20261002/meta.json`, sha256
  `e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b`, the input the original recorded in both parts'
  `meta.json`.
- **The original's other inputs** (recorded in its `meta.json` `inputs`). The program never opens them by default. It
  writes them into its own `meta.json` beside the sha256 of the file it read in their place, for the record, and
  compares them only for a file the main session names with `--loops-file` or `--replay-dir`:

  | Original input | sha256 |
  |---|---|
  | `results/m4-estimands/m4-estimands-20261129/f1-controls/loops.jsonl` | `e74e5b9a38bf76bd57d977d8d83e72634903d7e7903588ffc14b1eaad1c14307` |
  | `results/m4-estimands/m4-estimands-20261129/f0f3/loops.jsonl` | `d883a9637bd381d4e7a7a953df711fef8ec66d8c08bfe456e93d6888dbb5b6df` |
  | `results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl` | `2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4` |
  | `results/m4-estimands/m4-estimands-20261129/d2/loops.jsonl` | `3a25a8ef6805c754da6a7173b7457ce49474cc979622da71cc77af918236a881` |
  | `results/m4-estimands/m4-estimands-20261129/glm/loops.jsonl` | `6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27` |
  | replay `f1-controls`: `replay_loops.jsonl` / `replay.json` | `f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636` / `9870ccba8a6612903fe990a289e1d633c7b7a3c5af4976b124d9cc21ed78dc9b` |
  | replay `c3r-2k-20k` | `46fb5dbc737fce077550b8b3056b7b6619976b1b69bd0eb2f2129abb982cc8dc` / `a7611fb48af29e49db72b70cad66a9f611909ec0b3242cc05fc8da38945c773d` |
  | replay `f0f3` | `5d99737d2b1b3301cdce3abdd54cadf3a34054c3f586edd349405e0104abd2da` / `711a5e563ffaff909027f51b3247dd6f09dedc46c388b9e6041de95861a85ca6` |
  | replay `k300` | `9f2e56985eb2f2244acb43851b1f403434f75c12408404ce8e349860cbd2721a` / `02f4c2cf614f04876ca2fc89c1caee38b87d80e36c5b3694721328308b997e44` |
  | replay `d2` | `3dd44c6848f51063f52e2631780736758d284cfc7d4146d0288547a4c5945e86` / `36f4787500e00734f9505a4460ef156f5a5d50ab858f085cc342f330a34fcc2e` |
  | replay `glm` | `dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193` / `3aeac2197b1bd7052b6aac35d3ccfb308095c7d49fff8c1cd90bdc3f64acda97` |

  The replays' originals are on the 285H under `results/raw/m4-decomp/m4-decomp-20261129/<replay>/`. Committed copies
  of the `f1-controls` and `glm` line files, with the same sha256s, are in
  `results/m4-decomp/m4-decomp-20261129/<replay>/` on both machines (open point 5).
- **Further record:** both original parts ran at git commit `64463eac4b76cb493c2d0899ac2612e42febc691` with
  `PREREG.md` sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`, Python 3.12.15, numpy 2.5.3 and
  scipy 1.18.1, one thread. The original module was recorded before first use with sha256
  `6ab1398bcf24fa308a96efa5a79a8b5d227135e936e70832ea4160de0afe4eaf` (`results/decisions.md:10670`). The program
  records the sha256 of the `PREREG.md` it runs beside.

### 3.6 Keys and links

- A loop is (`run_id`, `loop_id`). Within a part it must be unique across all the part's inputs (two views, or two
  replays, holding the same loop refuse the part).
- A view or replay named twice in one option counts once, at its first place **[from the original's code]**.
- A loop's stratum is its `instance_id`'s stratum (4.1).
- A replay line's namespace is its replay's single namespace (3.3).
- A cell, for the one-loop-per-cell check (4.7), is (arm label, `namespace`, `instance_id`, `draw`, `n_val`).
- This unit reads nothing from `docs/rederive/edits.md`'s output.

## 4. Definitions

Approved texts, cited throughout:
- `PREREG.md:764` (optimism, decomposition and gate rankings are reported stratified by climb type, exploratory),
  `:1159` (the exploratory label), `PLAN.md:453`;
- `PREREG.md:280-298` (the admitted instances and their measured climb type; the strata, with their sizes at `:297`
  and pool-009 at `:298`), `PLAN.md:123`;
- `PREREG.md:692-699` (the unit is the loop; E1 optimism and E2 true gain), `:205-207` (SU: metric units over σ0/√n);
- `PREREG.md:712-719` (the descriptive defaults: reads at K = 10, 30, 100, 300 up to K plus K itself; T on the full
  set; "a percentile two-stage cluster bootstrap (2,000 draws, fixed seed)"; "valid" the main candidate set);
- `PREREG.md:723-735` (definition 8: S_K, and A_K = O_K_common − S_K on the common rows), `:751` (the candidate sets),
  `:1644` (no gated run goes to the replay), `:1198-1201` (truncation);
- `PREREG.md:1123-1124` (the bootstrap resamples instances, then loops within each drawn instance; the unit is the loop
  for a statistic of one arm at one n);
- `docs/g3-interface.md` section 3 (`:196-228`: the per-loop recipe in words, the skip kinds, why row order matters)
  and section 6.1-6.4 (`:496-540`: the generator, the multiplicities, the units, the intervals);
- `docs/m1-harness-design.md:139-142` and `:147` (design §2.6 as built, which `PREREG.md:712` adopts);
- the M4 decisions: `results/decisions.md:10498-10501` (a post-processor gives the two-stage intervals the replay's
  mean ± SE lacks), `:10524` and `:10531-10548` (the run ids, the views' and the replays' groups), `:10744-10746`
  (the climb piece's choices, recorded before first use), `:10757-10759` (the strata's sizes are `PREREG.md:297`'s),
  `:10821` (the decomposition part reads all six replays), `:10863` (the optimism part);
- the per-loop quantities: `docs/rederive/loops.md` sections 4.6-4.9 and `docs/rederive/replay.md` section 4J, already
  computed in the first-stage outputs.

### 4.1 The strata

- Read the admission record's `admitted` list. Each entry needs a non-empty `id` and a `measured_climb` of `two_step`
  or `one_step`; an entry without them, an id listed twice, or an empty list refuses the run.
- **two_step** is the ascending list (plain string order) of the ids whose `measured_climb` is `two_step`; **one_step**
  likewise. The strata are named, and ordered, `two_step` then `one_step`, with the underscore (these exact texts are
  seed parts, section 6).
- The two sizes must equal the ones `PREREG.md:297` states; otherwise refuse the run (`results/decisions.md:10759`).
- Cross-check (this sheet's addition; the original reads only the admission record): each id's card field
  `meta.admission.measured_climb` must equal the admission entry's, and the strata must agree with the "Measured climb
  type" column of the table at `PREREG.md:280-293`. A mismatch refuses the run.
- The rule behind the measured type (two-step when no single family's best member closes more than the share of the
  headroom `PREREG.md:296` states) is not recomputed (section 7).

### 4.2 Which loops enter

In each part, every input loop (a view line or a replay line) is:
- left out and counted as "real dataset" when its namespace is a real-data namespace (`harness.config.REAL_NAMESPACES`,
  `harness/config.py:170`, `:181`): real datasets have no climb type;
- else left out, counted and named when its `instance_id` is in neither stratum (`results/decisions.md:10746`: "loops of
  instances outside the admission record are left out and named");
- else kept, with its stratum.

Both counts, and the named instances, go to `meta.json` and the diagnostics file. They are bookkeeping, not tokens.

### 4.3 Optimism rows (the optimism part)

From the kept view lines (views in the order named, lines in file order):
- **The read points** are the distinct integer values of `reads[].K` over all kept lines, in ascending order
  **[from the original's code: every read K any kept line has]**.
- For each read point K and each kept line, take the line's first `reads` entry whose `K` equals K. Leave the line out
  at this K, and count the reason per (K, reason), in this order of tests **[from the original's code;
  `docs/g3-interface.md:196-203` names the same kinds]**:
  1. `done` is not true: "not done";
  2. no entry at K: "no read at K";
  3. the entry's `T_K` is null: "T_K unknown";
  4. `sigma0_ll` is null or zero: "no sigma0".
- Otherwise the line gives one **row** with: `run_id`, `loop_id`, `namespace`, `instance_id`, `draw` (int), `n_val`
  (int), `arm`, `disclosure`, the loop's own `K`, `proposer_label`, the read K, `truncated` (the entry's flag, as a
  bool), and (`PREREG.md:694-699`, `:207`; `docs/g3-interface.md:215-220`):
  - su = `sigma0_ll` / √`n_val`;
  - vgain = `V_0` − `V_K` and tgain = `T_0` − `T_K`, with `V_K` and `T_K` the entry's (T_K is on the full private set,
    `PREREG.md:715`);
  - **O_SU** = (vgain − tgain) / su: E1, the optimism, in SU;
  - **tgain_SU** = tgain / su: E2, the true gain, in SU.

  Compute in this order of operations, in double precision.
- Truncated reads are kept: the reading is the subset "all" (`PREREG.md:714`, `:1198-1201`).
- **A cross-check, not a value:** O_SU and tgain_SU should equal the entry's `E1_SU` and `E2_SU` within
  1e-12 × max(1, |value|). Count the disagreements in `meta.json`; a disagreement refuses nothing.

### 4.4 Decomposition rows (the decomposition part)

From the kept replay lines (replays in the order named, lines in file order):
- Each line takes its replay's namespace (3.3).
- For each entry of the line's `reads.valid` whose `incumbent` is not null, one **row** with: `run_id`, `loop_id`, the
  namespace, `instance_id`, `draw` (int), `n_val` (int), `arm`, `experiment`, the loop's own `K`, `proposer_label`,
  the read K (the entry's `K`, as an int), `truncated` (as a bool), and the entry's **S_K_SU** and **A_K_SU** (null
  when absent).
- **Every read the replay holds counts** (its reads are at 10, 30, 100, 300 up to the loop's K, plus K itself,
  `docs/rederive/replay.md` section 4I), truncated reads included (the subset "all")
  **[from the original's code: every read K, not only 10, 30, 100 and 300; for the grid, K = 100, the two sets are the
  same]**.
- **Only the candidate set `valid`** is read, the main one (`PREREG.md:719`, `:751`) **[from the original's code: the
  choice of the main set for this reading]**.
- Meanings (`PREREG.md:725-735`; `docs/rederive/replay.md` section 4J): S_K is the mean optimism the arm's own rule
  obtains on the shadow validation sets (selection on noise); A_K = O_K_common − S_K is loop adaptivity, which
  includes the greedy ratchet (`PREREG.md:727`). Both are already divided by su = σ0/√n in the replay's lines.

### 4.5 Arm labels and groups

- **The optimism label** of a row joins, with "/", its `arm`, its `disclosure`, the letter K followed by the loop's own
  `K`, and its `proposer_label`: for example `F1/D1/K100/luna-flex`.
- **The decomposition label** joins its `arm`, its `disclosure` if the line has a non-empty one and otherwise its
  `experiment`, "K" followed by the loop's own `K`, and its `proposer_label`: for example
  `F1/m2-f1-grid/K100/luna-flex`. The replay program's lines carry no `disclosure`, so the experiment stands in for it
  **[from the original's code; the same label as `docs/rederive/decomp.md` section 4.2]**. The two parts' labels
  therefore differ for the same loops, by design.
- A null middle part (the disclosure or experiment, or the K) is left out of the label with its slash; a null `arm` or
  `proposer_label` is written as the text `None` **[from the original's code]**. Neither is expected.
- **A group** is (label, `n_val`, read K). The namespace is **not** part of the group: rows of two namespaces under one
  label pool **[from the original's code]** (section 2, try item 4).
- For the diagnostics file, groups are taken in ascending order of (label as text, `n_val`, read K).

### 4.6 Row order

All rows of a part are sorted, stably, in ascending order of the key (namespace as text, `instance_id` as text, `draw`
as an integer, `n_val` as an integer, `run_id` as text, `loop_id` as text), comparing texts by code point; a null
namespace or run id is the text `None` **[from the original's code: so that the bootstrap's units do not depend on the
order of the input files]**. Every list below keeps this order. It decides the unit order, and so the bootstrap draws
(section 6; `docs/g3-interface.md:223-228`).

### 4.7 One stratum's reading

For a group g, a stratum s and a quantity q (O_SU and tgain_SU in the optimism part; S_K_SU and A_K_SU in the
decomposition part):
1. **Rows:** g's rows whose instance is in s, in row order, keeping those whose q is not null and is finite. With none,
   s has no reading of (g, q).
2. **One loop per cell:** two kept rows with the same cell (label, namespace, `instance_id`, `draw`, `n_val`) refuse
   the part: a cell would count twice **[from the original's code]**.
3. **Point** = the arithmetic mean of q over the kept rows, each loop once (the plain mean over loops; `PREREG.md:717`).
4. **Replicates** (section 6): the units are the kept rows (the loop is the unit for one arm at one n,
   `PREREG.md:1124`), each with its `instance_id` as its cluster. Replicate b = Σ_r w_b,r q_r / Σ_r w_b,r over the kept
   rows r, with w_b,r the multiplicity of row r in replicate b. A replicate whose weight sum is zero is undefined; under
   section 6.3 this cannot happen when there is at least one row.
5. **Interval:** section 6.4, with the undefined rule "against".
6. **Recorded beside it** (diagnostics and notes, never a token here except as section 5 says): `loops` = the number
   of kept rows; `instances` = the number of distinct `instance_id` among them; `namespaces` = their sorted distinct
   namespaces; `truncated_reads` = the kept rows whose `truncated` is true; the seed string.

There is no minimum number of units and no SE condition: the interval is written whenever the reading exists
**[from the original's code]**. (This differs from `docs/rederive/decomp.md` section 4.6, which has an SE rule.)

### 4.8 The difference, two-step minus one-step

For each (g, q) where both strata have a reading:
- **point** = point(two_step) − point(one_step);
- **replicate b** = replicate b of two_step minus replicate b of one_step, undefined when either is undefined;
- **interval:** section 6.4, with the undefined rule "against" (an undefined replicate counts against, at both ends).

The two strata's replicates come from independent streams, because their seed parts differ in the stratum part
(section 6.2); so this is the difference of two independent stratum bootstraps. When either stratum has no reading of
(g, q), there is no difference. The whole definition is **[from the original's code]** (a choice of the original's
build spec, stated in no approved text).

### 4.9 Refusals

Each refusal stops its part. That part's tokens are "not computed" with the reason, the other part still runs, the
outputs are written, and the exit code is 2. A refusal of the strata (4.1) stops both parts. **[from the original's
code]**, except where a text is cited:
- **Strata:** the admission record missing or not matching its pin (3.5; this sheet's addition); the cases of 4.1.
- **Either part:** the same (`run_id`, `loop_id`) in two of the part's inputs; 4.7 step 2.
- **Optimism:** a named view missing, or whose sha256 differs from the loop reader's `meta.json` (3.2).
- **Decomposition:** a named replay missing, marked incomplete, or with a file whose sha256 differs from the replay
  program's `meta.json` (3.3); a replay whose `run_ids` include `m3-online-confirmation` or `m3-real-online`
  (`PREREG.md:1644`); a line whose `arm` is a gated arm, `F1-fresh-seed` or `F1-train-cv` (`harness/rules.py:44`;
  `PREREG.md:1644`); a line without `reads.valid`; a replay whose `namespaces` does not hold exactly one entry.

**Writing values.** Values are written unrounded, as JSON numbers at full double precision; the two loop counts are
integers. A value that is null or not finite is not written: its token goes to `not_computed` with the reason.

## 5. Tokens

Every token id of `docs/rederive/tokens/climb.json` appears once. "Optimism row" means the optimism part's group
(label `F1/D1/K100/luna-flex`, the stated n, read K = 100); "decomposition row" means the decomposition part's group
(label `F1/m2-f1-grid/K100/luna-flex`, n = 200, read K = 100). "Difference" is 4.8 on that row's quantity. The
original's locator is given in the notes as `<summary list>[label, n, K].quantities.<q>.<field>`, the `optimism`
list of `optimism/summary.json` or the `decomposition` list of `replay/summary.json`. Format `signed:2` is a sign and
two decimals; `int` is a whole number. The program writes unrounded values; the comparator formats them.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C80.e1_n200` | E1 (optimism, SU), two-step minus one-step, luna grid, n = 200, K = 100: point | 4.3, 4.7, 4.8 on q = O_SU, optimism row n = 200 | signed:2 | E | `optimism[F1/D1/K100/luna-flex, 200, 100].quantities.O_SU.two_step_minus_one_step.point` |
| `C80.e1_n200_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `....O_SU.two_step_minus_one_step.ci95[0]` |
| `C80.e1_n200_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `....O_SU.two_step_minus_one_step.ci95[1]` |
| `C80.e1_n2000` | E1 difference, n = 2,000, K = 100: point | as `C80.e1_n200`, optimism row n = 2000 | signed:2 | E | `optimism[F1/D1/K100/luna-flex, 2000, 100].quantities.O_SU.two_step_minus_one_step.point` |
| `C80.e1_n2000_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `ci95[0]` of that row |
| `C80.e1_n2000_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `ci95[1]` of that row |
| `C80.e1_n20000` | E1 difference, n = 20,000, K = 100: point | as `C80.e1_n200`, optimism row n = 20000 | signed:2 | E | `optimism[F1/D1/K100/luna-flex, 20000, 100].quantities.O_SU.two_step_minus_one_step.point` |
| `C80.e1_n20000_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `ci95[0]` of that row |
| `C80.e1_n20000_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `ci95[1]` of that row |
| `C80.e2_n200` | E2 (true gain, SU), two-step minus one-step, luna grid, n = 200, K = 100: point | 4.3, 4.7, 4.8 on q = tgain_SU, optimism row n = 200 | signed:2 | E | `optimism[F1/D1/K100/luna-flex, 200, 100].quantities.tgain_SU.two_step_minus_one_step.point` |
| `C80.e2_n200_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `....tgain_SU.two_step_minus_one_step.ci95[0]` |
| `C80.e2_n200_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `....tgain_SU.two_step_minus_one_step.ci95[1]` |
| `C80.e2_n2000` | E2 difference, n = 2,000, K = 100: point | as `C80.e2_n200`, optimism row n = 2000 | signed:2 | E | `optimism[F1/D1/K100/luna-flex, 2000, 100].quantities.tgain_SU.two_step_minus_one_step.point` |
| `C80.e2_n2000_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `ci95[0]` of that row |
| `C80.e2_n2000_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `ci95[1]` of that row |
| `C80.e2_n20000` | E2 difference, n = 20,000, K = 100: point | as `C80.e2_n200`, optimism row n = 20000 | signed:2 | E | `optimism[F1/D1/K100/luna-flex, 20000, 100].quantities.tgain_SU.two_step_minus_one_step.point` |
| `C80.e2_n20000_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `ci95[0]` of that row |
| `C80.e2_n20000_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `ci95[1]` of that row |
| `C92.s` | S_K (selection on noise, SU), two-step minus one-step, luna grid, n = 200, K = 100: point | 4.4, 4.7, 4.8 on q = S_K_SU, decomposition row | signed:2 | E | `decomposition[F1/m2-f1-grid/K100/luna-flex, 200, 100].quantities.S_K_SU.two_step_minus_one_step.point` |
| `C92.s_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `....S_K_SU.two_step_minus_one_step.ci95[0]` |
| `C92.s_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `....S_K_SU.two_step_minus_one_step.ci95[1]` |
| `C92.a` | A_K (loop adaptivity, SU), two-step minus one-step, same row: point | 4.4, 4.7, 4.8 on q = A_K_SU, decomposition row | signed:2 | E | `decomposition[F1/m2-f1-grid/K100/luna-flex, 200, 100].quantities.A_K_SU.two_step_minus_one_step.point` |
| `C92.a_lo` | its 95% interval, low end | 4.8, 6.4 | signed:2 | B | `....A_K_SU.two_step_minus_one_step.ci95[0]` |
| `C92.a_hi` | its 95% interval, high end | 4.8, 6.4 | signed:2 | B | `....A_K_SU.two_step_minus_one_step.ci95[1]` |
| `C92.loops_one` | the number of loops behind the one-step stratum's S_K reading in the decomposition row | 4.7 step 6, `loops` of the one_step reading of (decomposition row, S_K_SU) | int | E | `decomposition[...].quantities.S_K_SU.one_step.loops` |
| `C92.loops_two` | the number of loops behind the two-step stratum's S_K reading in the same row | 4.7 step 6, `loops` of the two_step reading of (decomposition row, S_K_SU) | int | E | `decomposition[...].quantities.S_K_SU.two_step.loops` |

The C80 tokens come from the optimism part; the C92 tokens from the decomposition part. The gate readings by climb type
(`m4-climb-gates-20261129`) are the `gates` group's (`docs/rederive/gates.md`), not this unit's.

## 6. Resampling and seeds

The approved scheme is a percentile two-stage cluster bootstrap with a fixed seed (`PREREG.md:717`, `:1123`), here at
B = 2000 (the original's `meta.json` `bootstrap.B`): instances, then loops within each drawn instance; the unit is the
loop, since each reading is of one arm at one n (`PREREG.md:1124`). The generator, the draw order and the quantile
convention are `docs/g3-interface.md` section 6.1-6.4 (`:496-540`). The choices below that only the original settles
are marked.

### 6.1 Units, clusters and their order

- **Unit:** a kept row of the reading (4.7 step 1), one loop. Units are numbered in row order (4.6), redone for each
  reading on its own kept rows.
- **Cluster:** the unit's `instance_id`, as text alone, without the namespace **[from the original's code]**.
  Clusters are taken in order of first appearance among the units (`docs/g3-interface.md:511`).
- No further strata inside a reading: each (group, stratum, quantity) is resampled on its own.

### 6.2 Generator and seed parts (`docs/g3-interface.md:498-503`)

- **The generator** for parts p_1 ... p_m is
  `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), ..., crc32(p_m)]))`, with crc32 =
  `zlib.crc32` of the part's text encoded as UTF-8. One fresh generator per reading.
- **The parts** of a reading are [`inference`, `mean`, `m4-climb`, STRATUM, LABEL, NPART, KPART]
  **[from the original's code; the rule is recorded in the original's `meta.json` `bootstrap.seed_parts_rule`]**:
  - STRATUM is `two_step` or `one_step`;
  - LABEL is the group's label (4.5) as **one** part, slashes included;
  - NPART is `n` followed by `n_val` (`n200`, `n2000`, `n20000`); KPART is `K` followed by the read K (`K100`).
- **Not parts:** the quantity, the namespace and the part's name. So O_SU and tgain_SU of one (stratum, label, n, K)
  use the same seed, as do S_K_SU and A_K_SU, and they draw the same multiplicities whenever their kept rows are the
  same **[from the original's code]**.
- **The seed string,** recorded per reading, is `"/".join(["20261016", *parts])`. Because labels hold slashes, the
  string cannot be split back into parts: always build the generator from the part list.
- **The token readings' seed strings:**
  - C80 (O_SU and tgain_SU alike), for each n in 200, 2000 and 20000:
    `20261016/inference/mean/m4-climb/two_step/F1/D1/K100/luna-flex/n<n>/K100` and
    `20261016/inference/mean/m4-climb/one_step/F1/D1/K100/luna-flex/n<n>/K100`;
  - C92 (S_K_SU and A_K_SU alike): `20261016/inference/mean/m4-climb/two_step/F1/m2-f1-grid/K100/luna-flex/n200/K100`
    and `20261016/inference/mean/m4-climb/one_step/F1/m2-f1-grid/K100/luna-flex/n200/K100`.

### 6.3 Draws (`docs/g3-interface.md:505-515`)

For a reading with U units in I clusters, the generator G gives B replicates, in order b = 1 ... B:
1. if I = 1, the drawn clusters are the one cluster, with no draw; otherwise draw `G.integers(0, I, I)` (one call) and
   take the clusters in that drawn order;
2. for each drawn cluster in turn, of size s, draw `G.integers(0, s, s)` (one call; positions within the cluster's
   units, in unit order) and add 1 to the multiplicity of each drawn unit;
3. replicate b's multiplicities form row b of the (B, U) matrix W; each kept row takes its unit's multiplicity.

### 6.4 Replicates, intervals and the quantile convention

- **Replicates:** 4.7 step 4 (a stratum's weighted mean) and 4.8 (the difference).
- **Interval:** an equal-tailed percentile interval at level L, where L is the double nearest to 95/100 for the tokens
  (and to 90/100 for the diagnostics' second interval). q = (1 − L) / 2, computed in double precision in that order of
  operations; the low end is the q-quantile, the high end the (1 − q)-quantile, with 1 − q also computed in double
  **[from the original's code: the order of operations]**.
- **Undefined replicates, rule "against"** (`docs/g3-interface.md:529-537`) for every reading here
  **[from the original's code: the rule for these descriptive readings]**: every replicate is kept (N = B); for the low
  end an undefined replicate is set to −∞, for the high end to +∞. Under 6.3 a stratum's replicate is never undefined,
  so none is expected in a difference either. The count of undefined replicates is recorded.
- **The quantile** is numpy's default (linear) method on the sorted values s_0 ... s_{N−1}: h = (N − 1)q, i = ⌊h⌋,
  f = h − i; the result is s_i when f = 0 or s_i = s_{i+1}; s_i when s_i is infinite; s_{i+1} when s_{i+1} is
  infinite; else s_i + f(s_{i+1} − s_i) (`docs/g3-interface.md:533-537`). With every replicate finite,
  `numpy.quantile` with its default method may be used.
- **An infinite end** is not a value: its token is "not computed: interval end infinite".

### 6.5 Exact reproduction

The written scheme lets the writer reproduce the original's replicates exactly, given four things:
- the same kept rows with the same keys, so the same units in the same order. The order depends only on the sort key
  of 4.6, not on the input files' line order. So it holds when the first-stage outputs carry the same loops, with the
  same `namespace`, `instance_id`, `draw`, `n_val`, read K, label fields and null pattern, as the original's inputs
  (checked by the first-stage comparisons, open point 2);
- the parts of 6.2 and B;
- numpy's `Generator` integer stream (PCG64 via `default_rng`). The original ran numpy 2.5.3, recorded in its
  `meta.json` `packages`; the repository's `uv.lock` pins numpy;
- values equal to the original's within the first-stage comparisons' E tolerance. With the same multiplicities, the
  replicates then differ by rounding only, so an interval end can move only across a rounding boundary, which the E
  rule's note covers (`results/decisions.md:12103`).

So every B token is checked by rule E (`results/decisions.md:12104`). The program records, in the notes of every B
token and in `meta.json`, both seed strings, B, the Python and numpy versions, and "seed scheme reproduced: yes" or
"no" with the reason. If a first-stage comparison failed on a field of the first point for an input this unit reads,
or numpy's stream differs, the B tokens built from it fall to the B rule's own-seed tolerance
(`results/decisions.md:12105-12107`), with at least the original's B.

## 7. Not redone

The program starts from these stored or first-stage outputs:
- **The loops themselves, and E1 and E2's inputs:** the LLM calls, the sandbox and host fits and predictions, the
  online acceptance path, the oracle's exact scoring on private rows, and σ0 from the oracle on the draw's starter.
  The loop reader computes each loop's V_0, T_0, V_K, the full-set T_K and σ0 from the raw records
  (`docs/rederive/loops.md` sections 4.6-4.9, 7); this unit reads its view lines.
- **The logged replay (definition 8 per loop):** the shadow sets' sampled labels and per-row losses, the common-row T,
  the leave-set-out T, S_K and A_K in SU. The replay program computes them from each scored attempt's `arrays.npz` and
  `proposals.jsonl` (`docs/rederive/replay.md` sections 4A-4J, 7); this unit reads its `replay_loops.jsonl`.
- **The admission run's family fits** (M0), which measured each instance's climb type. Stored files:
  `results/admission/admission-20261002/meta.json` (`admitted[].measured_climb`) and `instances/pool-*.json`
  (`meta.admission.measured_climb`).
- **The original's own inputs** (the committed `m4-estimands-20261129` views and the `m4-decomp-20261129` replays) are
  not read, except by the main session's optional check (open point 5).

## 8. The program's contract

- **Module:** `analysis/rederive/climb.py`.
- **Command:**

  ```
  uv run python -m analysis.rederive.climb --out DIR [--loops-out DIR_L] [--replay-out DIR_R]
      [--loops-views NAME[,NAME...]|none] [--replays NAME[,NAME...]|none]
      [--admission results/admission/admission-20261002/meta.json] [--instances-dir instances] [--B 2000]
      [--loops-file VIEW=PATH ...] [--replay-dir NAME=PATH ...] [--assume-namespace NS]
  ```

  `--out` is required. The official run uses the defaults (section 3.1). A try names its views and replays (section 2).
- **Outputs:**
  - `DIR/values.json`:
    `{"unit": "climb", "values": {<token id>: <unrounded number>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears in exactly one of `values` and
    `not_computed`. `C92.loops_one` and `C92.loops_two` are integers; the rest are floats.
    - **Notes**, per token: its part, the views or replays that part read, the reading's label, n and read K, both
      strata's `loops`, `instances` and `namespaces`; for each B token, also both seed strings, B and "seed scheme
      reproduced: yes|no (<reason>)".
    - **Reasons for "not computed":** "part <optimism|decomposition> not run (none named)", "part <name> refused:
      <reason>", "strata refused: <reason>", "no such group (<label>, n <n>, K <K>)", "no reading in <stratum>",
      "interval end infinite", "value not finite".
    - The program knows the token-to-reading map from section 5 (hard-coded). It does not read
      `docs/rederive/tokens/climb.json` (section 9).
  - `DIR/readings.jsonl` (diagnostics for a miss investigator; the comparator does not read it): one line per (part,
    group, quantity) of every group either part forms, the optimism part first, groups in 4.5's order, quantities in the
    order O_SU, tgain_SU (optimism) and S_K_SU, A_K_SU (decomposition). Each line holds `part`, `label`, `n_val`, `K`,
    `quantity`, then for `two_step` and `one_step` either null or {`point`, `ci95`, `ci90`, `B`, `undefined`, `loops`,
    `instances`, `namespaces`, `truncated_reads`, `seed_string`}, and `two_step_minus_one_step` either null or
    {`point`, `ci95`, `ci90`, `B`, `undefined`}. An interval is a list [low, high], an infinite end written as null.
  - `DIR/meta.json`:
    - `unit: "climb"`; the git commit and dirty flag; the command; the start and end UTC; the CPU seconds; the Python
      and numpy versions; the sha256 of `PREREG.md`;
    - `inputs`: every file read, with path and sha256: the admission record (and its pin check), every instance card
      read, every view, every replay's `replay_loops.jsonl` and `replay_summary.json`, and the two first-stage
      `meta.json` files; each view's and replay file's check against its first-stage meta (match, differs or
      unlisted); the first-stage programs' git commits;
    - the original's pins of 3.5 beside the files read in their place;
    - the strata (both id lists) and the card cross-check result;
    - per part: whether it ran or was refused (with the reason); the number of input lines and kept lines; the
      left-out counts and named instances (4.2); for the optimism part, the read points, the skip counts per (K,
      reason) and the E1_SU/E2_SU disagreement count (4.3); the number of rows and groups;
    - B, the base seed, the seed parts rule, and the seed strings of the token readings;
    - each output file's sha256.
- **Console:** it prints only counts (parts, inputs, lines, rows, groups, tokens computed and not computed), paths and
  sha256s, never a value. A refusal is one stderr line `refused: <reason>`, naming no value. The exit code is 2 when
  any part or the strata were refused, else 0.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads.
- **Data:** it opens no raw record. Its only data are the first-stage outputs, the admission record and the instance
  cards, read through code. By default it opens no committed `loops.jsonl`, replay, summary or result file; only
  `--loops-file` and `--replay-dir` can point it at one (open point 5).
- **Libraries:** numpy and the standard library (`zlib`, `json`, `hashlib`, `math`), and `harness.config` for
  `REAL_NAMESPACES`. Nothing is imported from `analysis/` outside `analysis/rederive/`, and nothing from `gates/`,
  `controls/`, `anchor/`, `real/` or `tests/`.
- **Run time:** minutes on either machine.

## 9. Off limits for the writer

The writer may read: this sheet; `PREREG.md` and `PLAN.md`; `docs/`, with the seed scheme in `docs/g3-interface.md`
section 6 and the shared sheets `docs/rederive/loops.md` and `docs/rederive/replay.md`, except the token files below;
`results/decisions.md` lines `:10498-10501`, `:10506-10548`, `:10670`, `:10744-10746`, `:10757-10760`, `:10821`,
`:10863` and `:12042-12130` only; `harness/`, `bottomless/`, `instances/` and `harness/configs/`; and, through code only, the
admission record's keys of 3.4.

The writer may not open, as files or by import:
- **The producing script and what it imports:** `analysis/m4_climb.py`; from `analysis/`: `analysis/inference.py`,
  `analysis/loop_replay.py`, `analysis/loop_summary.py`, `analysis/m3_instances.py`, and what those import
  (`analysis/contention_rules.py`); the modules its `gates` subcommand imports (`analysis/post_freeze.py`,
  `analysis/g3_runner.py`, `analysis/b1_check.py`); every other file under `analysis/` except `analysis/rederive/`.
  Also `gates/` (`gates/common.py`, `gates/evaluate.py`), `controls/`, `anchor/` and `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_m4_climb.py`, `tests/test_inference.py` and
  `tests/test_loop_replay.py`. `tests/reference_replay.py` is not used by this unit.
- **The target result folders:**
  - `results/m4-climb/` (both `m4-climb-20261129` and `m4-climb-gates-20261129`);
  - `results/m4-estimands/` (the original's optimism inputs) and `results/m4-decomp/` (the committed replay copies),
    which only the main session may point the program at (open point 5);
  - on the 285H, `results/raw/m4-decomp/`;
  - `results/loops/` (every committed `loops.jsonl`, `replay*` and `summary.*`);
  - in `results/admission/admission-20261002/`, everything but the keys of 3.4 (in particular `candidates.csv`, a
    source of another group's tokens);
  - every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.
- **The token files** `docs/rederive/tokens/*.json`: some `note` fields of `climb.json` quote printed counts. Section 5
  carries every id and locator the writer needs (open point 3).
- **`results/decisions.md`** beyond the lines named above: later entries quote readings of this unit.

## 10. Open points (for the main session)

1. **A possible split.** Every input of the 18 C80 tokens is on the N100: their rows are the `m2-f1-grid` loops' lines
   (the label `F1/D1/K100/luna-flex` occurs in no other run of the five default views: `m2-f0f3`, `m2-f0f3-d89` and
   `m2-c5-f0f3` are F0/F3 or C5 arms, `m2-d2` is D2, `m2-k300` is K = 300, `m3-second-proposer` is `glm-low`, and the
   controls runs carry control labels; checked on the configs under `harness/configs/`, not on any result). The loop
   reader can write a complete `m2-f1-grid` view on the N100 (section 2), so try item 2 already computes them. The
   sheet keeps one official run on the 285H, as the plan's table does, because the original read the four-run
   `f1-controls` view and because one run on one machine needs no transfer. The main session may instead make the
   N100's C80 values official, or use them as a cross-check of the 285H's; if the two differ, the expectation above is
   wrong and is investigated.
2. **Dependence on the first-stage comparisons.** Every value here comes from the loop reader's and the replay
   program's outputs. Their comparisons (`docs/rederive/loops.md` section 5.3; `docs/rederive/replay.md` section 5D)
   must pass, before this program's official run, on the fields this unit reads: for the five views, the keys,
   `namespace`, `instance_id`, `draw`, `n_val`, `arm`, `disclosure`, `K`, `proposer_label`, `done`, `sigma0_ll`,
   `V_0`, `T_0` and `reads[].K`, `V_K`, `T_K`; for the six replays, the keys, `experiment`, `instance_id`, `draw`,
   `n_val`, `arm`, `K`, `proposer_label`, `reads.valid[].K`, `incumbent`, `S_K_SU`, `A_K_SU`, and the summary's
   `namespaces` and `run_ids`. A failure there is resolved first.
3. **The token file's notes quote printed counts** (the two loop counts). `docs/` is open to writers under the plan
   (`results/decisions.md:12088`), so this sheet closes the token files to the writer (section 9) and carries the whole
   token map itself. The main session may instead strip those notes before any writer starts.
4. **No `--raw-root`.** The plan's command form names `--raw-root`. This unit opens no raw record, so it takes
   `--loops-out` and `--replay-out` instead; its raw root is the first-stage programs'.
5. **An optional mid-chain check on the N100** (the main session decides; not part of the approved route, which the
   researcher chose as the full one; it could only sit beside the official run). The committed originals are on the
   N100 byte for byte (3.5): the five `m4-estimands-20261129` views and the `f1-controls` replay's line file. With
   `--loops-file f1-controls=results/m4-estimands/m4-estimands-20261129/f1-controls/loops.jsonl` (and the other four
   views likewise) and `--replay-dir f1-controls=results/m4-decomp/m4-decomp-20261129/f1-controls
   --assume-namespace main --replays f1-controls`, the program computes every token from the original's own inputs.
   That would separate a bootstrap miss from a first-stage miss early. The C92 rows draw only on the `f1-controls`
   replay's `m2-f1-grid` loops, so reading that one replay alone leaves them unchanged.
6. **numpy on the 285H.** Exact reproduction of the B tokens needs numpy 2.5.3's integer stream. If the 285H's numpy
   differs, the program records it, and the B tokens are judged by the own-seed tolerance unless the replicates are
   shown to be identical.
7. **The admission record** sits in `results/admission/admission-20261002/`, a folder another group (`early`) reads
   for its `candidates.csv` tokens; no token list names its `meta.json`. This sheet lets the program read only the keys
   of 3.4 there, as the original did, and adds the card cross-check. The same strata are in `PREREG.md:280-293`, which
   writers may read. If the main session prefers, the program can take the strata from the cards alone.
8. **What is not covered.** The original's other readings (other labels, n, read K and quantities; the 90% intervals;
   the strata's own points and intervals; the left-out counts; the truncation counts) are no tokens and are not
   compared. The diagnostics file carries them for a miss investigator, who may compare it with the original's
   `summary.json` files.
