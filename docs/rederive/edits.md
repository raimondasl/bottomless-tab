# Re-derivation sheet: `edits` (shared first-stage program: the edit table)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers, recorded
before first use" (line 12042 to the end). This is a shared sheet: it has no token list of its own. It defines the
program's output files, what each column means, and the committed or 285H-held file each column is compared with.
It holds no result value. Settings, seed strings and sha256 pins are given where the program needs them.

Pointers of the form `PREREG.md:NNN` are to the approved texts, which the writer may read. Pointers into `gates/` or
`analysis/` are for the main session and for a miss investigator only; the writer never opens them (section 9).
"**[from the original's code]**" marks a choice that no approved text settles and that this sheet restates from the
original's code; a match on such a point shows only that the original computes what its own choice says.

---

## 1. What it re-derives

For each gate evaluation the paper reads, one row per edit the gate analyses score: every accepted proposal
(after index 0) of a done F1 loop in the evaluation's scope, set against its logged parent. Each row carries the
edit's exact label (dT above δ) and resolved flag, its dV and sd_dV from the record, the row-level gate inputs
rebuilt from the attempts' `arrays.npz` (the parity halves' dV, the 0/1 error flips, the training-row difference),
the score and own-rule decision of every score-only gate, and the stored score, decision and extra cost of the gates
computed elsewhere (fresh-seed replay, training CV, the LLM judge, Occam), joined by (loop_id, a). Beside the rows: one
line per evaluated loop, the loop sample and Occam subsample memberships, and per stratum and gate the edit counts and
edit-set sha256s that the evaluator's summaries and exports record. The groups `gates`, `g3`, `gated`, `climb`,
`occam-projection`, `fpr` (gain split) and `failures` (clock edits) build their statistics on these rows.

## 2. Where it runs

**Official machine: the 285H** (one run, all tables). Reason: every `arrays.npz` of the main grid and of the real
greedy loops, the B6 and A7 copies of the judge's and Occam's `results.jsonl` (under `results/raw/gates-eval/`), the
raw loop records of the three non-grid runs (`m2-d2`, `m2-k300`, `m3-second-proposer`) and the real greedy loops the
N100 lacks are on the 285H only. No split: nothing here needs an N100-only file (the N100's fresh-seed and training-CV
result files are byte-identical to the 285H copies, section 3.2).

**Trying the program on the N100** (format and logic only; never compared):

- Loop records without arrays (records-only mode, section 8): `results/raw/loops/m2-f1-grid/loops/<loop>/` holds
  `spec.json`, `loop.json`, `proposals.jsonl` and `attempts/aNNNN/train.py`, no `arrays.npz`;
  `results/raw/loops/m3-real-greedy/loops/<loop>/` the same for part of the real greedy loops (as `ls` shows).
- Stored gate decisions on the N100: `results/raw/gates/m2-fresh-seed/`, `m2-train-cv/`, `m3-real-fresh-seed/`,
  `m3-real-train-cv/`, each with `results.jsonl`, `decisions.jsonl`, `decisions.meta.json`, `meta.json`,
  `units.jsonl`, `status.json` and `arrays/`; `results/raw/gates/g2-decide-20261101/` with
  `m2-fresh-seed.results.jsonl`, `m2-train-cv.results.jsonl` and their `.decisions.jsonl`. The judge's and Occam's
  result files are not on the N100.
- Pilot loops with full attempts and `arrays.npz` (format tests of every array-derived column):
  `results/raw/loops/pilot-luna-20261010` (luna F1 D1 K = 100 loops, data namespace `pilot`),
  `pilot-controls-20261010` (C3 and C5 host proposers), `pilot-c2-20261014` (C2), `dryrun-20261006` (K = 12 controls
  and a fake proposer), `shakedown-20261006` (K = 5). Only `pilot-luna-20261010` passes the grid's scope filter; the
  others need the try mode's relaxed filter (section 8).
- Committed files the program may read on either machine: `harness/configs/m2-f1-grid.json`,
  `harness/configs/m3-real-greedy.json`, `bottomless/risk.py`.

## 3. Inputs and formats

### 3.1 Raw loop records (`--raw-root`, default `results/raw/loops`)

One folder per started loop: `<raw-root>/<run_id>/loops/<loop_id>/`. Loop folders are read in ascending order of
their names (plain string order). A folder without `spec.json` is a loop not started. Formats: the record writer
`harness/records.py` (`read_jsonl`, `read_json`, `read_arrays`), described in `docs/m1-harness-design.md:536-566`.

**`spec.json`** (one object; `harness.config.LoopSpec.from_json` reads it):

| Field | Type | Meaning |
|---|---|---|
| `namespace` | str | data namespace: `main` or `pilot` (SCM, `bottomless/draws.py` `NAMESPACES`), `real` (`harness/config.py` `REAL_NAMESPACES`) |
| `instance_id` | str | SCM instance (`pool-NNN`) or real dataset name |
| `draw` | int | draw index within the namespace |
| `n_val` | int | n, the validation rows |
| `arm` | str | feedback arm (`F1` for every edit set here) |
| `disclosure` | str | `D1`, `D2`, ... |
| `K` | int | the loop's budget of valid proposals |
| `proposer` | object | `kind` (`llm`, `starter`, `c2`, `c3-random`, `c3-tpe`, `c5`, `scripted`), `model` (str, compared exactly), `label`, `eval_mode` (`sandbox` or `host`) |
| `epilogue` | bool | whether the harness epilogue is appended to proposal code (for the executed text, D14) |
| `full_scoring` | str | `accepted_or_near_delta` or `all` (real-data δ checks, D5) |
| `prefix_rows`, `shadow_R` | int | the prefix stage's rows: m_A = max(`prefix_rows`, `shadow_R` × n) (D5) |
| `delta_headroom` | float or null | δ's headroom term in nats (null on a real loop means the SE-only fallback, D5) |

**`loop.json`** (one object, may be absent): `done` (bool; absent file or false = not done), `sigma0_ll` (float, nats;
σ0 of the draw), `truncated` (bool), `K_reached` (int), `exit_reason` (str).

**`proposals.jsonl`** (one object per committed attempt; sort by `a`; the first must be `a` = 0, the starter):

| Field | Type, units | Meaning |
|---|---|---|
| `loop_id` | str | must equal the folder name (else refuse) |
| `a` | int | attempt index (the key within a loop) |
| `t` | int or null | valid-proposal index (0 for the starter; every edit has t ≥ 1) |
| `k` | int | counting index (t when failures do not count toward K) |
| `status` | str | `valid` or `failed` |
| `accepted` | bool | the loop's own accept flag (after the predict headroom rule) |
| `would_accept` | bool or null | the arm's rule on the scores alone (absent or null in old records) |
| `accept_blocked` | str or null | `predict_headroom` when the headroom rule kept a would-accept proposal out |
| `parent_attempt` | int or null | the incumbent at proposal time (the edit's parent); null at `a` = 0 |
| `proposer_kind` | str | `starter` at `a` = 0 |
| `code_path` | str | train.py, relative to the loop folder |
| `executed_sha256` | hex | sha256 of the file the sandbox ran (D14) |
| `dV` | float, nats | V(parent) − V(child), mean over the n validation rows |
| `sd_dV` | float or null, nats | sd (ddof = 1) of the per-row validation log-loss differences |
| `dT_ll` | float or null, nats | T(parent) − T(child), exact log-loss on the label rows |
| `se_dT_ll` | float or null, nats | its paired SE |
| `dT_full` | float or null, nats | full-set dT when a prefix-scored proposal was completed |
| `delta`, `delta_headroom`, `delta_se` | float (headroom may be null), nats | δ and its two terms |
| `delta_binding` | str | `headroom` or `se` |
| `near_delta` | bool | the near-δ flag |
| `label` | bool or null | 1[dT_ll > δ] as logged |
| `label_status` | str or null | `resolved` or `unresolved` |
| `label_rows`, `T_rows` | int | private rows of the label, and of T for this attempt |
| `dT_ll_prefix`, `se_dT_ll_prefix` | float or null | the same on the prefix rows (real-data check, D5) |
| `arrays_path` | str | the attempt's `arrays.npz`, relative to the loop folder |

**`attempts/aNNNN/arrays.npz`** (uncompressed npz, read with `allow_pickle=False`; read only these keys, each as
float64): `v_ll` (n per-row validation log-losses, nats), `v_err` (n per-row 0/1 validation errors), `tr_ll` (per-row
in-sample log-loss on every training row). Other keys (`t_ll`, `v2_*`, `sh_*`, ...) are not read.

**`attempts/aNNNN/train.py`** (the file `code_path` names): read as UTF-8 text with Python's default newline handling,
for the clock flags only (D14).

Keys: a loop is keyed by `loop_id` (unique within a table; a loop id met twice in one table refuses); an edit by
(`loop_id`, `a`); its parent row is the record with `a` = `parent_attempt` in the same loop (missing: refuse). A cell
is (`instance_id`, `namespace`, `draw`).

### 3.2 Stored gate results (`--gates-eval-root`, default `results/raw/gates-eval`)

One JSON object per line; blank lines skipped. Fields exactly `gate` (str), `loop_id` (str), `a` (int), `score`
(float or null: null means "no score", e.g. fewer than two usable replicates or an unparsable judge reply), `accept`
(bool, the gate's own rule), `extra_fits`, `extra_llm_calls`, `extra_usd`, `extra_cpu_seconds` (float or null: this
decision's extra cost beyond greedy). A row with any other field, or missing one of `gate`, `loop_id`, `a`, `score`,
`accept`, refuses. A repeated (`gate`, `loop_id`, `a`) refuses; so does a `gate` that is the name of a score-only
gate (D9). Gate names met: `llm_judge`; `fresh_agent_recovery` (Occam B = 0), `occam_B16`, `occam_B32`,
`occam_B64`; `fresh_seed`; `train_cv`.

Files, in this read order, with the sha256 the evaluator runs recorded (`gate_results_sha256` in
`results/gates/m4-eval-scm-all-20261129/meta.json`, `-scm-wouldaccept-20261129/meta.json` and
`m4-eval-real-all-20261129/meta.json`; also `b6.copies` in `results/g3-runlist/g3-runlist-20261127/runlist.json` and
`copies` in `results/g3-runlist/g3-real-eval-20261127/real_eval.json`). The program checks each before use and
refuses a mismatch:

| Table | File (under the root) | sha256 |
|---|---|---|
| SCM | `m2-eval-scm/inputs/m2-judge/results.jsonl` | `c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2` |
| SCM | `m2-eval-scm/inputs/m2-occam/results.jsonl` | `80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb` |
| SCM | `m2-eval-scm/inputs/m2-fresh-seed/results.jsonl` | `95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66` |
| SCM | `m2-eval-scm/inputs/m2-train-cv/results.jsonl` | `7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c` |
| real | `m3-eval-real/inputs/m3-real-judge/results.jsonl` | `b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758` |
| real | `m3-eval-real/inputs/m3-real-occam/results.jsonl` | `41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71` |
| real | `m3-eval-real/inputs/m3-real-fresh-seed/results.jsonl` | `4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba` |
| real | `m3-eval-real/inputs/m3-real-train-cv/results.jsonl` | `02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61` |

`m2-eval-scm/inputs/m2-occam/decisions.jsonl` (`10bae738dc5af98bcee221388caeacc24886d86ff41b80dbbda850814d7475bd`) is
Occam's per-edit decision file (the projection's input); this program does not read it.

On the N100, `results/raw/gates/m2-fresh-seed/results.jsonl`, `m2-train-cv/results.jsonl`,
`m3-real-fresh-seed/results.jsonl` and `m3-real-train-cv/results.jsonl` have exactly the four replay and CV sha256s
above (checked with `sha256sum` on 2026-12-05), so `--results` may point there for a try.

Optional (`--decisions`): a replay run's `decisions.jsonl` (one object per decided edit: `loop_id`, `a`, `gate`, and
for `fresh_seed` `pairs_used` (int), `failed_pairs` (int), `dV_mean` (float or null), `why` (str or null); for
`train_cv` `gain` (float or null), `why` (str or null)). Joined by (`loop_id`, `a`); used only to copy these fields.

### 3.3 Design configs and seed strings (for the loop sample, D12)

| Table | Design config | sha256 (pinned in `results/m4-offline-online/m4-offline-online-20261129/meta.json`, `inputs.design_configs`) | Loop-sample seed string |
|---|---|---|---|
| SCM | `harness/configs/m2-f1-grid.json` | `046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353` | `bottomless-gates-loop-sample-v1` |
| real | `harness/configs/m3-real-greedy.json` | `e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9` | `bottomless-gates-loop-sample-real-v1` |

Read with `harness.config.load_config` (its `loops`: `LoopSpec` objects with `loop_id`, `namespace`, `instance_id`,
`n_val`, `draw`). Occam's subsample seed string: `bottomless-occam-subsample-v1`, probability 0.0826 (SCM only; 0 on
real data, so no subsample there) (`PREREG.md:1012`, `:680`).

### 3.4 File pins for the loop records (`--pins`, repeatable; optional)

JSON files whose `inputs` give (path, sha256) pairs, in one of two shapes: (a) `inputs` is a list of objects with
`path` (relative to the repository root, forward slashes) and `sha256`; (b) `inputs.loops` is a list of objects with
`path` (a loop folder relative to the repository root) and `files` (an object from a name relative to that folder,
e.g. `proposals.jsonl` or `attempts/a0004/arrays.npz`, to its sha256). Entries whose path starts with
`<outside the repository>` are ignored. For every file the program reads whose repository-relative path a pin names,
the sha256 must match (else refuse). The main session passes these at run time; the writer does not open them:

- `results/m4-selection/m4-selection-20261129/meta.json` (shape a: `spec.json`, `loop.json`, `proposals.jsonl` of the
  loops of `m2-f1-grid`, `m2-k300`, `m2-d2`, `m3-second-proposer` and others);
- `results/m4-nongrid-gates/m4-nongrid-gates-20261129/<run>/meta.json` for `m2-d2`, `m2-k300`, `m3-second-proposer`
  (shape b: every file read, the `arrays.npz` of index 0, each edit and each parent included);
- `results/m4-occam-projection/m4-occam-projection-20261129/meta.json` (shape a: some grid `proposals.jsonl` and the
  `arrays.npz` of the projection's children).

Most `arrays.npz` of the grid and real loops are pinned nowhere; the program records every file's sha256 (section 8).

### 3.5 Library constants (committed, the writer may read)

`bottomless/risk.py`: `CLIP_EPS`, `ROW_SUM_TOL`. `harness/rules.py`: `delta`, `near_delta`, `label`,
`DELTA_SE_MULT` (5), `NEAR_DELTA_SE_MULT` (3), `is_gated`. `harness/realdata.py`: `prefix_rows_for`. `harness/extract.py`:
`executed_text`, `EPILOGUE`. `harness/config.py`: `LoopSpec`, `load_config`, `is_real_namespace`.

## 4. Definitions

**D0. The tables.** One table per evaluation the groups read. Each has input runs, an edit flag, a scope rule, a data
kind, stored result files (section 3.2, in that order), and a design config.

| Table id | Input runs | Edit flag | Scope rule | Data kind | Stored results | Loop sample |
|---|---|---|---|---|---|---|
| `scm` | `m2-f1-grid` | `accepted` | grid (D2) | SCM | the four SCM files | SCM config, with subsample |
| `scm-would-accept` | `m2-f1-grid` | `would_accept` | grid | SCM | the four SCM files | as `scm` |
| `real` | `m3-real-greedy` | `accepted` | grid | real | the four real files | real config, no subsample |
| `nongrid-m2-d2` | `m2-d2` | `accepted` | non-grid (D2) | SCM | none | none |
| `nongrid-m2-k300` | `m2-k300` | `accepted` | non-grid | SCM | none | none |
| `nongrid-m3-second-proposer` | `m3-second-proposer` | `accepted` | non-grid | SCM | none | none |

Sources: the M4 run table (`results/decisions.md:10474-10525`), `PREREG.md:803-806` (input runs, done loops),
`PREREG.md:836-840` (`accepted` primary, `would_accept` the sensitivity), `PREREG.md:1159` and
`results/decisions.md:10747-10750` (non-grid readings: exploratory, controls refused, a stray loop refuses).

**D1. The edit set** (`PREREG.md:836-840`; `docs/prereg-freeze-list.md:166`, row 41). An edit is a record with
`a` > 0, `status` `valid` and the table's edit flag exactly true, in a loop whose arm is F1. The edit's parent is its
logged `parent_attempt` (`PREREG.md:230-232`): every comparison is child against that parent, the per-edit offline
approximation (`PREREG.md:826`). Every accepted edit counts; there is no cut by K read (the grid's loops stop at
their K). Unresolved edits stay in the table (counted) but leave every gate statistic (D13).

**D2. Which loops** (`PREREG.md:803-806`, `:1206-1208`; `docs/prereg-freeze-list.md:88`, row 47).
- *Grid rule* (tables `scm`, `scm-would-accept`, `real`): a started loop is evaluated when its arm is `F1`, proposer
  kind `llm`, disclosure `D1`, K = 100 and proposer model exactly `gpt-6-luna`, and its `loop.json` says done
  (truncated loops included). Every other started loop is skipped and counted by the first failing field, in the order
  arm, proposer kind, disclosure, K, proposer model, as the reason text `"<field> <value>"` with the field names `arm`,
  `proposer_kind`, `disclosure`, `K`, `proposer_model` (e.g. `"K 300"`); a scope-passing loop not done is counted as
  `"not done"`, a folder without `spec.json` as `"not started"`. **[from the original's code]** for the reason texts
  and their order (they are compared with the evaluator meta's `loops.skipped`).
- *Data kind*: an SCM table takes only loops of the SCM namespaces (`main`, `pilot`) and a real table only the `real`
  namespace; a loop of the other kind refuses. Two data namespaces in one SCM table refuse (`PREREG.md:1213`).
- *Non-grid rule* (`results/decisions.md:10747-10750`; **[from the original's code]** for the checks and their
  order): every started loop of the input run is checked first, and the whole table refuses if a loop is of a gated
  arm (`harness.rules.is_gated`), of an arm other than F1, of a proposer kind other than `llm`, or passes the grid
  rule's scope fields (a grid loop). For each other loop the grid rule's first failing field is recorded
  (`outside_grid` counts, e.g. `"K 300"`). Then done loops only, as above; SCM namespaces only.
- More than one evaluated loop in one (cell, n) is allowed but its most is recorded (D13).

**D3. Record checks per evaluated loop** **[from the original's code]**: the records start with `a` = 0; the
records' `loop_id` equals the folder name; each edit's parent record exists.

**D4. Label, resolved flag and true gain** (`PREREG.md:210`, `:224-227`, `:802`, `:840`, `:847`;
`docs/m1-harness-design.md:521-527`). The label is the record's `label` (1[ΔT > δ], δ in nats); the true gain is the
record's `dT_ll` (nats; `gain_field` "dT_ll", which on the gate edit set equals the full-set dT). An edit is
*resolved* when its `label_status` is `resolved`, its `label` is not null and its `dT_ll` is not null **[from the
original's code]**; otherwise its label is read as false and its dT as missing, and it enters no gate statistic.
- *SCM label check* (this program's own check; the original evaluator makes none on SCM): for a resolved edit, δ must
  equal max(`delta_headroom`, 5 × `se_dT_ll`) (the harness's `rules.delta` with multiplier 5) and the label must equal
  `dT_ll > delta` (strict). Mismatches are counted per table and reported, never refused; the record's label is used.

**D5. δ on real data** (`PREREG.md:675`, `:682-684`). δ_real = max(the loop's headroom term, 5 × the edit's paired SE
on the label rows), or the SE term alone when the loop's `delta_headroom` is null. Each resolved real edit gets a
`delta_rule`: `definition5` when the headroom term exists, `se_only_fallback` when it is null; unresolved edits get
none. **[from the original's code]** the evaluator checks every resolved real edit as follows, and refuses the table on
any failure: (i) `label_rows` equals the record's `T_rows`; (ii) with pool = index 0's `T_rows` and m_A =
max(`prefix_rows`, `shadow_R` × n): if the loop is prefix-scored (`full_scoring` ≠ `all`) `label_rows` is m_A or
pool, else it is pool; (iii) the spec's `prefix_rows` equals `harness.realdata.prefix_rows_for(pool, n)`; (iv) the
record's `delta_headroom`, `delta_se`, `delta`, `delta_binding` equal (exact float equality) those δ_real gives from
the spec's `delta_headroom` and the record's `se_dT_ll` (with the headroom term: `rules.delta(term, se, 5)`; without:
`delta_headroom` null, `delta_se` = 5 × se, `delta` = that, binding `se`), and `label` equals `dT_ll > delta`;
(v) `near_delta` equals `rules.near_delta` (multiplier 3) on the rows that set it: when the loop is prefix-scored
and `label_rows` ≠ m_A ("relabelled"), on `dT_ll_prefix` and `se_dT_ll_prefix` with δ_real recomputed from the
prefix SE; otherwise on `dT_ll`, the δ_real above and `se_dT_ll`.

**D6. SU** (`PREREG.md:207`, `:216-220`). SU = `sigma0_ll` / √n, from the loop's `loop.json`; an edit's dT in SU is
`dT_ll` / SU (null when either is missing).

**D7. Within the read at K** (`PREREG.md:233-237`, `:1200`). For the read K given by `--read-k` (default 100), an
attempt is within the read when its counting index `k` ≤ K, or every attempt is when K is above the loop's last
record's `k` **[from the original's code]** (`analysis/loop_summary.py:456-459`). The gate tables use every edit
(D1); this flag serves the gain split, which reads edits up to the read at K = 100.

**D8. Per-row differences from the arrays** (`PREREG.md:230-231`; `docs/m1-harness-design.md:553-566`). For an edit
with child c and parent p (each read from its record's `arrays_path`):
- d = p.`v_ll` − c.`v_ll` (n values). Refuse unless d has exactly n values and |mean(d) − `dV`| ≤
  1e-9 × max(1, |`dV`|) **[from the original's code]**. Output `dV_rows` = mean(d), `sd_rows` = sd(d, ddof = 1).
- e = p.`v_err` − c.`v_err`, rounded to the nearest integer **[from the original's code]**; n+ = rows with e > 0
  (the child right, the parent wrong), n− = rows with e < 0.
- dTR = mean over every training row of p.`tr_ll` − c.`tr_ll` (the in-sample improvement).
- Halves (`PREREG.md:916`): A = rows 0, 2, 4, ... (0-based), B = rows 1, 3, 5, ...; dV_A = mean of d over A,
  dV_B over B.
- Per loop, `starter_sd` = sd (ddof = 1) of index 0's `v_ll` (its first n values); null when it has fewer than n
  values or n ≤ 1 **[from the original's code]**.
Arrays are read once per attempt and loop (an attempt is often the parent of the next edit).

**D9. The score-only gates** (`PREREG.md:895-951`; `docs/prereg-freeze-list.md:137-146`, rows 61-70). Each gives a
continuous score (larger = more likely a true improvement) and a decision at its own rule. Signs are parent minus
child. SE = sd_dV / √n with sd_dV the record's `sd_dV`, or `sd_rows` when the record's is null or not finite
**[from the original's code]**. z(dV, SE) = dV / SE when SE > 0; else +∞ if dV > 0, −∞ if dV < 0, 0 if dV = 0.
Names and rules (the evaluator's gate list order is this one, then the stored gates in the order their first joined
row is met, reading the result files in section 3.2's order **[from the original's code]**):
1. `greedy`: score dV (the record's); accept iff dV > 0 (`PREREG.md:911`).
2. `effect_size_k0.5`, `effect_size_k1`, `effect_size_k2`: score z(dV, SE) for all three; accept iff
   dV > k × SE, strict (`PREREG.md:912-914`). `effect_size_k1` is the reference gate.
3. `split_validation`: accept iff dV_A > 0 and dV_B > 0; score min(dV_A, dV_B) (`PREREG.md:915-920`).
4. `thresholdout` (`PREREG.md:921-932`; D10).
5. `reuse` and 6. `reuse_sign` (`PREREG.md:933-944`): per loop, over its edits in ascending `a`, each edit one round
   with round index t = the record's `t` (t ≥ 1; else refuse) and p = the number of this route's own acceptances
   among the loop's earlier edits in the table (each route keeps its own count). ln δ_{t,p} = ln 0.05 − ln t −
   ln(t + 1) − ln(p + 1) − ln(p + 2) − ln C(t − 1, p) (one candidate per round, so the K^(p+1) factor is 1).
   - `reuse` (bounded route): R = the score range, the clip's largest per-row loss,
     −ln(`CLIP_EPS`) + ln(1 + `ROW_SUM_TOL` + 3 × `CLIP_EPS`), recorded by the original as
     `reuse_score_range` = 13.816513055295863 (meta `gate_settings`); the program computes it and refuses if it
     differs from that by more than 1e-12. Refuse if any |d_i| > R. Z = d / R; L = ln 2 − ln δ_{t,p} (the bound
     takes the whole round budget, share 1); m2 = mean(Z²) clipped to [0, 1]; s+ = the largest q in [m2, 1] with
     n × kl(m2 ‖ q) ≤ L, kl the Bernoulli divergence (a ln(a/b) + (1 − a) ln((1 − a)/(1 − b)), a term taken as 0
     at a = 0 or a = 1; s+ = 1 when m2 ≥ 1); ε = c + √(c² + 2 s+ L / n) with c = 2L/(3n); score = (mean(Z) − ε) × R
     (nats); accept iff the score > 0 (γ = 0). **[from the original's code]**: s+ is found by bisection on [m2, 1]
     keeping the upper end, at most 200 halvings or until the midpoint equals an end; any root-finder that returns
     the supremum to machine precision is acceptable.
   - `reuse_sign`: M = n+ + n−; ln π = ln P(Bin(M, 1/2) ≥ n+), exactly in log space (0 when M = 0 or n+ = 0; else the
     log-sum-exp over j = n+ ... M of ln C(M, j) − M ln 2, capped at 0); level = ln(1/2) + ln δ_{t,p}; accept iff
     ln π ≤ level; score = level − ln π.
7. `bonferroni`: score z(dV, SE); accept iff the upper normal tail of z, 1 − Φ(z), is ≤ 0.05 / K, K the loop's
   spec `K` (`PREREG.md:945-948`).
8. `bonferroni_mcnemar`: if n+ + n− = 0, score 0 and not accepted; else z = (n+ − n−) / √(n+ + n−), score z, accept
   iff 1 − Φ(z) ≤ 0.05 / K (`PREREG.md:947-951`).
Extra costs of every score-only gate: fits 0, LLM calls 0, dollars 0, CPU seconds null (not logged)
**[from the original's code]**. A NaN score of a score-only gate refuses.

**D10. Thresholdout's sequence** (`PREREG.md:921-932`; freeze-list row 64, `docs/prereg-freeze-list.md:140`). Per
loop, the queries are the table's edits in ascending `a` (all of them, resolved or not). Unit u = `starter_sd` / √n
(refuse when `starter_sd` is null or ≤ 0); σ = 1 × u; T = 4 × u. E_t = dTR, E_h = the record's `dV`. Budget
unlimited. **[from the original's code]** for the generator and the draw order: the generator is
`numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(loop_id), crc32("thresholdout")]))`, crc32
being `zlib.crc32` of the UTF-8 text (the convention of `docs/g3-interface.md:496-503`, with these two parts);
each draw is one scalar `generator.laplace(0.0, scale)`. First γ = laplace(scale 2). Then for each query in order:
η = laplace(scale 4) × σ; if |E_h − E_t| > T + γ × σ + η, the answer is E_h + laplace(scale 1) × σ, the holdout was
used, and then γ is redrawn as laplace(scale 2); otherwise the answer is E_t. Score = the answer (nats); accept iff the
answer > 0. Output also whether the holdout was used. Because the queries are the table's own edits, the
`scm-would-accept` table's realisations differ from the `scm` table's for the same edit; so do REUSE's p counts.

**D11. The stored gates, joined** (`PREREG.md:813`, `:850`, `:952-979`, `:1017-1039`; `gates/__init__.py` names
the row fields). Each stored result row is joined to the table's edit with the same (`loop_id`, `a`); the run id is
not part of the key **[from the original's code]**. A row with no such edit is counted as unmatched (per file and in
total, `external_rows_unmatched`) and dropped. A joined row gives the edit that gate's `score` (null kept as null; the
second stage ranks it below every scored edit), `accept`, and the four extra-cost fields. An edit with no row for a
gate does not carry that gate. The definitions behind the stored rows (replays, CV, the judge, Occam) are not redone
(section 7).

**D12. The loop sample and Occam's subsample** (`PREREG.md:1010-1015`, `:1049`, `:680`; freeze-list rows 47, 72).
- *Design grid*: the loops of the table's design config that pass the grid rule's scope fields (D2; not the done
  check). Each (namespace, instance, n) cell must hold every draw of its namespace (`bottomless.draws.N_DRAWS` for
  SCM, `harness.realdata.N_DRAWS` for real), else refuse. An SCM grid takes only the SCM seed string and a real grid
  only the real one (section 3.3).
- *Sample* **[from the original's code]** for the construction: for each (instance, n) cell of the grid, with D its
  distinct draws, order the draws by the hex text of sha256 of `"<seed>|<instance_id>|<n>|<draw>"` (UTF-8, parts
  joined by `|`, n and draw as decimal integers), ascending as strings; take the first floor(D / 2), plus one more
  when D is odd and the last hex digit of sha256 of `"<seed>|cell|<instance_id>|<n>"` is odd. A loop is in the sample
  when its (instance, n, draw) was taken. The approved text names the rule as a sha256 rank of each cell's draws
  under the seed string, half of the draws.
- *Occam subsample* **[from the original's code]** for the construction: an edit of a sampled loop is in it when the
  first 16 hex digits of sha256 of `"bottomless-occam-subsample-v1|<loop_id>|<a>"` (a as a decimal integer), read as
  an integer and divided by 2^64, is below 0.0826. Output the fraction for every edit of a sampled loop. Real tables
  have no subsample.
- *Designed edit sets* (`PREREG.md:1522`): per stratum, `all` = every resolved edit (the score-only gates' and the
  judge's), `sample` = every resolved edit of a sampled loop (fresh-seed replay's, training CV's, Occam B = 0 and 32),
  and on SCM `subsample` = the resolved edits of `sample` inside Occam's subsample (Occam B = 16 and 64, exploratory).
  They are the edit sets those gates should carry when complete.
- *Loop states* (the B6 form; `results/g3-runlist/g3-runlist-20261127/runlist.json`, `b6.loop_list_sha256`;
  **[from the original's code]**, `analysis/g3_b6.py:105-124` and `analysis/post_freeze.py:305-363`): for every grid
  loop of the design config, one object with the keys `loop_id`, `run_id`, `instance_id`, `namespace`, `draw`, `n`,
  `in_sample` (bool) and `state`: `done` if the loop is done in an input run (its `run_id` that run), `not done` if it
  started but is done nowhere (`run_id` the last run it started in), `not started` (`run_id` null). A loop done in two
  runs refuses. Rows sorted by `loop_id`; each written as JSON with sorted keys and separators `,` and `:` (no
  spaces, Python's default ASCII escaping) plus LF; the sha256 of the concatenated UTF-8 bytes.

**D13. Strata, edit counts and edit-set sha256s** (`PREREG.md:807-812`, `:841-845`, `:1522`; freeze-list rows 43,
61). Strata over the table's rows: `n=<n>` for each n present (ascending), then `n>=2000` when at least two distinct
n ≥ 2000 are present, then `pooled` (all rows). In each stratum: `n_edits` (rows), `n_resolved`, `n_unresolved`; over
the resolved rows: `n_loops` (distinct loops), `n_instances` (distinct instances of those loops), `n_cells` (distinct
cells of those loops), `positive_share` (share of label true). For each gate g: its edits are the stratum's resolved
rows that carry g and the reference `effect_size_k1` (always present); `n_edits`, `n_loops`, `edit_set` = `all` when
g's count equals the stratum's resolved count else `subset`, `edit_set_sha256`, `positive_share` (share of label true
among g's edits) and `native_rate` (share of g's edits that g accepts at its own rule). For the pair
(`occam_B32`, `fresh_seed`): the resolved rows carrying both and the reference, with `n_edits`, `n_loops`,
`edit_set_sha256`; when a gate of the pair is absent from the table, `n_edits` 0 and the missing gate names.
Table level: `table_edit_set_sha256` over every row (resolved or not), `n_cells` (distinct cells of every evaluated
loop, edits or not), `max_loops_per_cell_and_n` (the most evaluated loops sharing one (cell, n)).
**[from the original's code]** the edit-set sha256: lines `"<loop_id>\t<a>"` (a as a decimal integer, no padding),
sorted as strings, each followed by LF, concatenated, UTF-8, sha256 in lowercase hex.

**D14. Clock-reading flags** (`PREREG.md:1062-1066`). An edit is clock-reading when the case-sensitive regular
expression `\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b` matches the child's or the parent's
executed train.py. The executed text **[from the original's code]**: at index 0 (proposer kind `starter`) the
train.py text as it is; otherwise the proposal's train.py with `harness.extract.EPILOGUE` appended when the spec's
`epilogue` is true (`harness.extract.executed_text`); its sha256 (UTF-8) must equal the record's `executed_sha256`,
else refuse. A record without `code_path` or `executed_sha256` (host-evaluated controls, try mode only) gets null
flags.

## 5. Output fields

All files are per table under `DIR/<table>/` (section 8). Format: JSON numbers as Python's `repr` of the float
(round-trips exactly); ±∞ written as Python's `json` writes them (`Infinity`, `-Infinity`); missing values `null`;
never NaN. Class: every field is class **E** (exact): integers, booleans, strings and sha256s must be equal; floats
equal within 1e-9 × max(1, |value|), the rounding clause of rule E. "Target" names the file each field is compared
with; "285H" marks a gitignored file held there; "none" means no stored per-edit target exists (section 10, item 1).

### 5.1 `edits.jsonl`: one line per edit, key (`table`, `loop_id`, `a`), sorted by input run order, loop id, a

| Field | Meaning | How computed | Format | Class | Target, notes |
|---|---|---|---|---|---|
| `table`, `run`, `loop_id`, `a`, `parent_a` | keys | D0, D1 | str, int | E | none |
| `instance_id`, `namespace`, `draw`, `n`, `K`, `arm`, `disclosure`, `proposer_kind`, `proposer_model` | the loop's design fields | spec.json | str, int | E | none |
| `t`, `k` | valid and counting indices | record | int | E | none |
| `accepted`, `would_accept`, `accept_blocked` | acceptance flags | record | bool, bool/null, str/null | E | none |
| `in_read_k` | within the read at `--read-k` | D7 | bool | E | gain split's edit set (group `fpr`) |
| `label_status`, `resolved`, `label` | truth | D4 | str/null, bool, bool/null | E | stratum `positive_share` and gate `positive_share` in the evaluator summaries (5.3) |
| `dT`, `dT_full`, `se_dT_ll`, `delta`, `delta_headroom`, `delta_se`, `delta_binding`, `near_delta`, `label_rows`, `T_rows` | record fields, nats | record | float/null, str, bool, int | E | none |
| `label_check` | SCM label rule holds | D4 | bool/null | E | count in `table.json` |
| `delta_rule` | real δ rule | D5 | str/null | E | `loops.delta_rules` counts in `results/gates/m4-eval-real-all-20261129/meta.json` |
| `su`, `dT_su` | SU and dT in SU | D6 | float/null | E | none |
| `dV`, `sd_dV` | record scalars, nats | record | float, float/null | E | none |
| `dV_rows`, `sd_rows`, `dV_A`, `dV_B`, `n_plus`, `n_minus`, `dTR` | row-level gate inputs | D8 | float, int | E | none; null in records-only mode |
| `scores` | object: gate name → score | D9, D10, D11 | float/±∞/null | E | none per edit; `native_rate` and the edit sets in 5.3 |
| `accepts` | object: gate name → own-rule decision | D9-D11 | bool | E | gate `native_rate` (5.3) |
| `info` | `thresholdout_holdout` (bool), `reuse_p`, `reuse_sign_p` (int), `reuse_log_delta`, `reuse_sign_log_delta` (float) | D9, D10 | as stated | E | none |
| `costs` | object: stored gate → its four extra-cost fields | D11 | float/null | E | gate `cost` means in the summaries (second stage) |
| `in_loop_sample` | the edit's loop is sampled | D12 | bool/null (null: no sample) | E | `results/loop-sample/*/sample.json`; the designed sets (5.3) |
| `subsample_fraction`, `in_occam_subsample` | Occam's subsample | D12 | float/null, bool/null | E | `occam_B16`/`occam_B64` edit sets (5.3) |
| `child_reads_clock`, `parent_reads_clock` | clock flags | D14 | bool/null | E | B9's removed rows (group `failures`) |
| `decision` | optional copies from `decisions.jsonl` | section 3.2 | object/absent | E | none |

### 5.2 `loops.jsonl`: one line per evaluated loop, key (`table`, `loop_id`)

Fields: `table`, `run`, `loop_id`, `instance_id`, `namespace`, `draw`, `n`, `K`, `arm`, `disclosure`,
`proposer_kind`, `proposer_model`, `proposer_label`, `done`, `truncated`, `K_reached`, `exit_reason`, `sigma0_ll`,
`su`, `starter_sd`, `k_last` (the last record's `k`), `in_loop_sample`, `n_edits`, `n_resolved`, `edits` (the list of
the loop's edit attempts `a`). Class E. Targets: the evaluator summaries' `n_cells` and stratum `n_loops`
(through 5.3); the B6 loop states (5.3); in the `nongrid-*` tables, the attempts set {0} ∪ edits ∪ parents equals the
`attempts/aNNNN/arrays.npz` names in `inputs.loops[].files` of `results/m4-nongrid-gates/m4-nongrid-gates-20261129/<run>/meta.json`.

### 5.3 `table.json`: one object per table

| Field | Meaning | Target (key) |
|---|---|---|
| `settings` | input runs, edit flag, scope rule, data kind, stored files (path, sha256, pinned sha256), design config (path, sha256), seed strings, subsample probability, `read_k` | evaluator meta `settings`, `gate_results_sha256` |
| `loops` | `evaluated`, `skipped` (reason → count, D2), `outside_grid` (non-grid tables) | evaluator meta `loops.loops`, `loops.skipped`; non-grid meta `loops.used`, `loops.skipped`, `loops.outside_grid` and non-grid summary `loops_used` (loop ids), `loops_skipped`, `outside_grid` |
| `delta_rules` | rule → count of resolved real edits | `results/gates/m4-eval-real-all-20261129/meta.json` `loops.delta_rules` |
| `label_check_failures` | count (D4) | none (expected 0; reported) |
| `external` | per stored file: rows read, rows unmatched; `external_rows_unmatched` (total) | summary `flags.external_rows_unmatched`; `results/m4-climb/m4-climb-gates-20261129/meta.json` `table_flags` (table `scm`) |
| `gates` | the gate names, in evaluator order (D9) | summary `gates` |
| `table_edit_set_sha256` | D13 | `results/m4-climb/m4-climb-gates-20261129/meta.json` `table_edit_set_sha256` (table `scm`) |
| `n_cells`, `max_loops_per_cell_and_n` | D13 | summary top-level `n_cells`; 285H `replicates.json` `max_loops_per_cell_and_n`; non-grid summary `max_loops_per_cell_and_n` |
| `strata.<s>.{n_edits, n_resolved, n_unresolved, n_loops, n_instances, n_cells, positive_share}` | D13 | summary `strata.<s>.*` |
| `strata.<s>.gates.<g>.{n_edits, n_loops, edit_set, positive_share, native_rate}` | D13 | summary `strata.<s>.gates.<g>.*` |
| `strata.<s>.gates.<g>.edit_set_sha256` | D13 | 285H `replicates.json` `strata.<s>.gates.<g>.edit_set_sha256` |
| `strata.<s>.pairs."occam_B32&fresh_seed".{n_edits, n_loops, edit_set_sha256}` | D13 | summary `strata.<s>.pairs.*` (counts); 285H `replicates.json` `strata.<s>.pairs.*.edit_set_sha256` |
| `strata.<s>.designed.{all, sample, subsample}.{n_edits, edit_set_sha256}` | D12 | equal to the matching gates' `edit_set_sha256` when those gates are complete (`PREREG.md:1522`) |
| `loop_states_sha256` | D12 (grid tables) | `b6.loop_list_sha256` in `results/g3-runlist/g3-runlist-20261127/runlist.json` (`cd1c55f8d4775f6823132af7b5627309560b63415bfcdb3ea9a845d55580b4b4`, table `scm`) |

Summary and export per table (the stored files are compared by the comparator, never read by the program):

| Table | Summary (committed) | Export index (285H, sha256 from the meta's `replicates.json_sha256`) |
|---|---|---|
| `scm` | `results/gates/m4-eval-scm-all-20261129/summary.json`; also `results/gates/m2-eval-scm/summary.json` (B6) | `results/raw/gates-eval/m4-eval-scm-all-20261129/replicates.json` (`79a6472165996dd49a85a894e9657e4175f387436d85a760acedac64e7a3b84c`); `results/raw/gates-eval/m2-eval-scm/replicates.json` (`464af49bb6d63fa1b6f78571b3ed2aebfcdcb5360c0d75ee9d06d275244c423b`) |
| `scm-would-accept` | `results/gates/m4-eval-scm-wouldaccept-20261129/summary.json` | `results/raw/gates-eval/m4-eval-scm-wouldaccept-20261129/replicates.json` (its meta's pin) |
| `real` | `results/gates/m4-eval-real-all-20261129/summary.json`; also `results/gates/m3-eval-real/summary.json` (A7) | `results/raw/gates-eval/m4-eval-real-all-20261129/replicates.json` (`93583f1a836295e89fe4143f149c9c8bd8c493d659ef4ee8694c98f861f65002`); `results/raw/gates-eval/m3-eval-real/replicates.json` (`5d2d46e89709ac2b8ded86cbd2fe86f52cf07523d386ccaa7af8fcccb5e6c724`) |
| `nongrid-<run>` | `results/m4-nongrid-gates/m4-nongrid-gates-20261129/<run>/summary.json` | none (its meta pins the inputs) |

### 5.4 `sample.json` (grid tables only)

The loop sample in the form of the committed design records: `seed`, `design_sha256` (list), `grid_loops`,
`sampled_loops`, `cells` (`"<instance_id>/n=<n>"` → `draws`, `sampled_draws`, each sorted), `loops` (sorted sampled
loop ids). Class E, compared as parsed JSON with `results/loop-sample/m2-f1-grid-20261023/sample.json` (sha256
`61f4d181c63f06fb9b4d5bb25751b89784c5cf35ea3675cef489a2d07aec3523`) for `scm` and
`results/loop-sample/m3-real-greedy-20261117/sample.json` (`da0511f9b265ed88fd4ade113df0d3b9bfaaf2b1528ddb6f00daf1fbd0117f00`)
for `real`, and with the `params.loop_sample.loops` lists the replay runs recorded in their raw run folders on the
N100 (`results/raw/gates/m2-fresh-seed/meta.json`, `m2-train-cv/meta.json`, `m3-real-fresh-seed/meta.json`,
`m3-real-train-cv/meta.json`; the runner's params, as `gates/replay.py:441-445` reads them).

## 6. Resampling and seeds

No resampling: the edit table has no bootstrap, no B and no interval. The joint two-stage cluster draw, the matched
acceptance and every interval are second-stage work of the groups (the `gates` sheet and others), on these rows.

Two deterministic constructions and one seeded stream:
- The loop sample and Occam's subsample are sha256 ranks and fractions under fixed seed strings (D12); no random
  generator; exactly reproducible.
- Thresholdout's noise: one numpy generator per loop from `SeedSequence([20261016, crc32(loop_id),
  crc32("thresholdout")])`, Laplace draws in the order D10 gives. The written scheme lets the writer reproduce the
  noise exactly at the repository's locked numpy (its `uv.lock`; the original runs recorded numpy 2.5.3), so
  Thresholdout's scores are class E. A different numpy that changed `Generator.laplace` would break this; the
  program records its numpy version.
- No undefined replicates arise here.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The sandbox fits and predictions of every attempt | model and sandbox runs | `arrays.npz` (per-row losses) and the record's `dV`, `sd_dV` |
| The exact labels: T on private rows, dT, its SE, δ's terms, σ0 | oracle scoring on private rows | the record's `dT_ll`, `se_dT_ll`, `delta*`, `label`, `label_status`; `loop.json` `sigma0_ll` (D4-D6 check only the recorded numbers' consistency) |
| Fresh-seed replay (k = 3 new seeds) and training 5-fold CV | sandbox runs | `m2-fresh-seed`, `m2-train-cv`, `m3-real-fresh-seed`, `m3-real-train-cv` `results.jsonl` (section 3.2) |
| The LLM judge's verdicts | LLM calls | `m2-judge`, `m3-real-judge` `results.jsonl` |
| Occam's descriptions, reproductions and their runs (B = 0, 16, 32, 64) | LLM calls and sandbox runs | `m2-occam`, `m3-real-occam` `results.jsonl` (and, for the projection, `m2-occam/decisions.jsonl`, not read here) |
| The real-data headroom term | reference fits | the spec's `delta_headroom` |

## 8. The program's contract

Module `analysis/rederive/edits.py`, run as

```
uv run python -m analysis.rederive.edits --out DIR [--raw-root results/raw/loops]
    [--gates-eval-root results/raw/gates-eval] [--table ID ...] [--results TABLE:GATE_RUN=PATH ...]
    [--decisions TABLE:GATE_RUN=PATH ...] [--pins PATH ...] [--read-k 100] [--records-only]
    [--try-run RUN_ID ...] [--no-clock]
```

- `--table`: one or more of D0's ids (default: all six). Each table's stored files default to
  `<gates-eval-root>/m2-eval-scm/inputs/{m2-judge,m2-occam,m2-fresh-seed,m2-train-cv}/results.jsonl` (SCM tables) and
  `<gates-eval-root>/m3-eval-real/inputs/{m3-real-judge,m3-real-occam,m3-real-fresh-seed,m3-real-train-cv}/results.jsonl`
  (real); `--results` replaces one (e.g. the N100's `results/raw/gates/m2-fresh-seed/results.jsonl`); the sha256 must
  still be the pinned one. A missing stored file is a refusal in an official run; in records-only mode or a try it is
  left out and listed in `table.json` under `not_read`.
- `--records-only` (N100 tries): no `arrays.npz` is read; D8's columns, `split_validation`, `thresholdout`, `reuse`,
  `reuse_sign`, `bonferroni_mcnemar` are null and listed under `not_computed` with the reason "records-only". Never
  official.
- `--try-run RUN_ID` (format tests on pilot loops): builds a table `try-<run>` from that run with the edit flag
  `accepted`, the scope relaxed to "arm F1, any proposer kind, model, K and disclosure", any SCM namespace, no stored
  results, no loop sample. Labelled `try` everywhere; never compared.
- Outputs per table, in `DIR/<table>/`: `edits.jsonl`, `loops.jsonl`, `table.json`, `sample.json` (grid tables),
  `inputs.jsonl` (one line per file read: path relative to the repository root, or relative to the raw root when
  outside it, and its sha256). A table is written into a temporary folder and renamed when complete; a rerun skips a
  table whose folder exists, so calls of under 25 minutes can be chained table by table.
- `DIR/meta.json`: git commit and dirty flag; the command; the raw roots; per table the digest of its `inputs.jsonl`
  and the pinned files checked (count) and matched; the stored files with sha256; the design configs with sha256;
  numpy, scipy and Python versions; start and end UTC; CPU seconds.
- Refusals: one stderr line `refused: <reason>` (naming no value, count of edits or rate), exit code 2, nothing
  written for the table being built.
- It prints only counts (loops, edits, files read), paths and sha256s, never a score, label, share or gain.
- Single-threaded: set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It reads raw records only through code. It may import from
  `harness/` and `bottomless/`, but not `harness.gated` or `harness.runner` (they import from `gates/`).

## 9. Off limits for the writer

- Producing code and its imports: everything under `gates/` (`__init__.py`, `common.py`, `evaluate.py`, `scores.py`,
  `replay.py`, `occam.py`, `judge.py`, `paid.py`, `prereg.py`, `prompts.py`, `unfrozen.py`); under `analysis/` (except
  `analysis/rederive/`), in particular `g3_runner.py`, `g3_b6.py`, `b1_check.py`, `post_freeze.py`, `inference.py`,
  `mixed_model.py`, `loop_summary.py`, `m4_nongrid_gates.py`, `m4_climb.py`, `offline_online.py`,
  `occam_projection.py`, `m4_gain_split.py`, `m4_fpr_slow.py`, `m4_filtered.py`, `gate_figures.py`; `real/`
  (`delta.py`, `draws.py`); `controls/`; `anchor/`; `tests/` (no replay is used here).
- Target result folders: `results/gates/`, `results/m4-nongrid-gates/`, `results/m4-climb/`, `results/m4-offline-online/`,
  `results/m4-occam-projection/`, `results/m4-selection/`, `results/gated-counts/`, `results/gate-figures/`,
  `results/gate-tables/`, `results/m4-clock/`, `results/m4-gain-split/`, `results/m4-fpr-slow/`, `results/g3/`,
  `results/loop-sample/`, and the exports `results/raw/gates-eval/*/replicates.*`. The program reads none of them
  (`--pins` files are passed by the main session and read only for path/sha256 pairs).
- `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.

## 10. Open points

1. **No per-edit target for the computed gate scores.** No committed or 285H file stores the original's per-edit
   score-only gate scores: the evaluator exports aggregates' replicates and edit-set sha256s only. This sheet's checks
   are the edit sets (sha256 per stratum and gate), the counts, `positive_share` and `native_rate`, which test the
   rows, the labels and every gate's own-rule decision, but not each continuous score (only the groups' AUCs and
   matched readings do, downstream). Proposal for the main session: a one-off dump, on the 285H, of the original's
   table (the evaluator library's `build_table` on the same inputs), one line per (table, loop_id, a) with every
   gate's score and decision, written outside the writer's reach as the field-by-field target.
2. **SCM label check** (D4): the original evaluator checks nothing on SCM labels; this sheet counts mismatches and
   never refuses. Confirm that a nonzero count should stop the run rather than be reported.
3. **The would-accept table's sampled gates**: stored rows exist only for accepted edits, so in `scm-would-accept`
   the replay, CV and Occam gates are subsets by construction and the designed-set check (`PREREG.md:1522`) does not
   apply there.
4. **The optional `decisions.jsonl` join**: the N100 holds the replay and CV decision files under
   `results/raw/gates/`; whether the 285H holds copies, and whether any group needs `failed_pairs` or `why` from this
   table rather than reading them itself, is open.
5. **The clock flags** are included for the `failures` group's B9 reading (edits removed per stratum and gate); the
   `failures` sheet should say whether it reads them from here.
6. **Code versions behind the evaluator runs**: the SCM runs record the frozen `gates/` file hashes; the real run
   records later `gates/common.py` and `gates/evaluate.py` hashes (the real-data path, amendment 33). The rules this
   sheet restates are the same for both; if a real-table comparison misses, check D5 first.
7. **Arrays not pinned**: most grid and real `arrays.npz` have no committed sha256; the program's `inputs.jsonl`
   records them for later reruns, but the first run cannot check them except through D8's dV check.
