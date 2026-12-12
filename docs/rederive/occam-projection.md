# Re-derivation sheet: `occam-projection` (group sheet, 12 tokens)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers, recorded
before first use" (line 12042 to the end). This sheet holds no result value. Settings, seed strings, sha256 pins and
column names are given where the program needs them.

Pointers of the form `PREREG.md:NNN` and `results/decisions.md:NNN` are to the approved texts, which the writer may
read. Pointers into `gates/` or `analysis/` are for the main session and a miss investigator only; the writer never
opens them (section 9). "**[from the original's code]**" marks a choice that no approved text settles and that this
sheet restates from the original's code; a match on such a point shows only that the original computes what its own
choice says.

---

## 1. What it re-derives

Occam's "projection" deploys, for an accepted edit of the luna F1 grid, the best of the blind reproductions Occam made
of it instead of the original child. This group re-derives, at each n (200, 2,000, 20,000) and for the B = 32
reproductions (the Occam gate's), how much better the projection's exact log-loss on the label rows is than the
child's: T(child) − T(projection) in nats, positive when the projection is better. Per n it gives the mean over the
subsample edits that have a projection, its 95% two-stage bootstrap interval (instances, then loops), and the number of
edits with a projection. It is exploratory and descriptive (no test).

## 2. Where it runs

**Official machine: the 285H** (as in the plan's table, `results/decisions.md:12071`). No split. Reason: every input
the values depend on is on the 285H only:
- the confirmatory Occam run folder `results/raw/gates/m2-occam/` (its `meta.json`, `units.jsonl`, `decisions.jsonl`
  and the reproductions' `arrays/*.npz`);
- B6's copies of the Occam decide output under `results/raw/gates-eval/m2-eval-scm/inputs/m2-occam/`;
- the grid children's `attempts/aNNNN/arrays.npz` under `results/raw/loops/m2-f1-grid/`.

It runs after the shared `edits` program has run on the 285H (its table `scm`) and that output has passed its own
comparison (`docs/rederive/edits.md` section 5), since the frame and the subsample come from it (section 3.1).

**Trying the program on the N100** (format and logic only; never compared). What the N100 holds (from `ls`):
- `results/raw/loops/m2-f1-grid/loops/<loop_id>/`: `spec.json`, `loop.json`, `proposals.jsonl`,
  `attempts/aNNNN/train.py`; no `arrays.npz`. With the `edits` program's records-only output for table `scm`, the
  frame, the subsample and the loop-sample checks (P1, P2) can be run, but nothing after them: the Occam decide output
  is not on the N100.
- `results/raw/gates/` holds only replay and CV runs (`m2-fresh-seed`, `m2-train-cv`, `m3-real-fresh-seed`,
  `m3-real-train-cv`, `m2-replay-pilot-*`, `m3-real-replay-pilot-*`, `g2-decide-20261101`); no Occam run folder.
  `results/raw/gates/m2-fresh-seed/` shows the same folder layout an Occam run has (`meta.json`, `units.jsonl`,
  `decisions.jsonl`, `decisions.meta.json`, `results.jsonl`, `status.json`, `arrays/`), useful as a layout example only
  (its unit and decision fields are the replay's, not Occam's). `results/raw/gates-eval/` does not exist on the N100.
- Pilot loops with full attempts and `arrays.npz` (each attempt folder holds `arrays.npz`, `diff.patch`,
  `proposal.json`, `request.json`, `response-0.json`, `train.py`, some also `pred.npy`):
  `results/raw/loops/pilot-luna-20261010`, `pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006`,
  `shakedown-20261006`. Only `pilot-luna-20261010` passes the grid's scope filter (the `edits` program's try table
  `try-pilot-luna-20261010`).
- For a try, the writer builds a small synthetic Occam folder of their own from a pilot loop's arrays (section 8, try
  mode): for a few edits, three fake reproduction units whose `.npz` hold `v_ll` and `t_ll` arrays (for example copies
  of the child's or the parent's), a `units.jsonl`, and `decisions.jsonl`/`results.jsonl` rows in the formats of
  section 3.3. This exercises every code path; its outputs are labelled `try` and never compared.

## 3. Inputs and formats

All paths are relative to the repository root unless stated. Formats of the loop records: `harness/records.py`
(`read_jsonl`, `read_json`, `read_arrays`) and `docs/m1-harness-design.md:536-566`. JSONL: one JSON object per line;
the writer may use `harness.records.read_jsonl` (a torn last line is skipped).

### 3.1 The `edits` program's output (`--edits DIR`, required; the `edits` program's `--out` folder)

Read from `DIR/scm/` (table `scm`: input run `m2-f1-grid`, edit flag `accepted`, the grid scope rule, SCM data; see
`docs/rederive/edits.md` D0-D2, D12, section 5):

- `edits.jsonl`, one line per edit, key (`table`, `loop_id`, `a`). Fields used: `run` (str, the input run, must be
  `m2-f1-grid`), `loop_id` (str), `a` (int), `instance_id` (str), `namespace` (str), `draw` (int), `n` (int, the
  loop's n), `label_status` (str or null), `resolved` (bool), `label_rows` (int), `in_loop_sample` (bool),
  `subsample_fraction` (float or null), `in_occam_subsample` (bool or null). Every accepted edit is a row, resolved or
  not.
- `loops.jsonl`, one line per evaluated loop (a done loop that passes the grid rule, with or without edits), key
  (`table`, `loop_id`). Fields used: `run`, `loop_id`, `instance_id`, `namespace`, `draw`, `n`, `done`,
  `in_loop_sample`, `edits` (list of the loop's edit attempts `a`).
- `table.json`. Fields used: `settings` (the design config's path and sha256; the loop-sample seed string, which must
  be `bottomless-gates-loop-sample-v1`; Occam's subsample seed string, which must be `bottomless-occam-subsample-v1`;
  the subsample probability, which must be 0.0826; the stored files with sha256, where the Occam results file must have
  the pin of section 3.3), `loop_states_sha256`.
- `sample.json`: `loops` (the sorted sampled loop ids of the design grid, done or not).

### 3.2 Raw loop records (`--raw-root`, default `results/raw/loops`)

`<raw-root>/<source_run>/loops/<loop_id>/`, with `<source_run>` the decision row's `source_run` (`m2-f1-grid`).
- `loop.json`: `done` (bool; absent file or false means not done). Used only for the frame check (P2).
- `proposals.jsonl`: one record per committed attempt. Fields used: `a` (int, the key within the loop), `loop_id`
  (must equal the folder name), `label_status` (str: `resolved` or `unresolved`), `label_rows` (int, the number of
  private rows the edit's label was computed on: for an accepted edit the full private set), `arrays_path` (str, the
  attempt's `arrays.npz`, relative to the loop folder).
- `attempts/aNNNN/arrays.npz` (uncompressed npz; read with `allow_pickle=False`, e.g. `harness.records.read_arrays`):
  only the key `t_ll`, the attempt's per-row exact log-loss (nats) on the private rows, stored as float32
  (`docs/m1-harness-design.md:556-562`), cast to float64 before any arithmetic. Its first `label_rows` values are the
  label rows.

### 3.3 B6's copies of the Occam decide output (`--copies-root`, default `results/raw/gates-eval/m2-eval-scm/inputs`)

The confirmatory Occam decide output, copied before the confirmatory SCM evaluation (B12). Pinned in
`results/g3-runlist/g3-runlist-20261127/runlist.json` (`b6.copies`) and in the original run's meta. The program checks
each sha256 before use and refuses a mismatch:

| File (under the copies root) | sha256 |
|---|---|
| `m2-occam/decisions.jsonl` | `10bae738dc5af98bcee221388caeacc24886d86ff41b80dbbda850814d7475bd` |
| `m2-occam/results.jsonl` | `80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb` |

The other three copies of the same folder (`m2-judge`, `m2-fresh-seed`, `m2-train-cv` `results.jsonl`) are not read
for any value; if present, their sha256 are checked against the pins in `docs/rederive/edits.md` section 3.2 and the
result is recorded in `meta.json` (not a refusal).

**`decisions.jsonl` row** (compact JSON, one per decided (gate, edit); written by `gates/occam.py:528-533` with the
fields of `gates/common.py` `replicate_decision`):

| Field | Type | Meaning |
|---|---|---|
| `gate` | str | `fresh_agent_recovery` (B = 0), `occam_B16`, `occam_B32`, `occam_B64` |
| `B` | int | the description budget (0, 16, 32 or 64) |
| `source_run` | str | the loop's run (`m2-f1-grid`) |
| `loop_id`, `a` | str, int | the edit's key |
| `parent_a`, `namespace`, `instance_id`, `draw`, `n_val` | int, str, str, int, int | the edit's parent and loop design fields |
| `edit` | str | the edit's id (text) |
| `exploratory` | bool | true for B = 16 and 64 |
| `in_subsample` | bool | whether the edit is in Occam's subsample (as the Occam run computed it) |
| `units` | list of str | the unit ids used: the description unit `d/<edit>/B<B>` first when B > 0, then the three reproduction units `r/<edit>/B<B>/<j>/L<hex>` for j = 0, 1, 2 in that order |
| `projection_unit` | str or null | the reproduction unit the decide step chose as the projection; null when no reproduction ran |
| `projection_j` | int or null | its index j |
| `score`, `accept` | float or null, bool | the gate's bound and decision (not used here except in the two-file check, P3) |
| `dV`, `dV_mean`, `pairs_used`, `failed_pairs`, `why` | | the decision's details (not used) |

**`results.jsonl` row**: exactly `gate`, `loop_id`, `a`, `score`, `accept`, `extra_fits`, `extra_llm_calls`,
`extra_usd`, `extra_cpu_seconds` (`docs/rederive/edits.md` section 3.2). Used only in the two-file check (P3).

### 3.4 The confirmatory Occam run folder (`--occam-run-dir`, default `results/raw/gates/m2-occam`)

| File | Use | sha256 pin (from the original run's meta `inputs`) |
|---|---|---|
| `meta.json` | checks only (P3): `gate` must be `occam`; `sessions` must be a non-empty list whose every element's `prereg_sha256` is `e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c` (the frozen PREREG export, B12) | `8b86a6eef7a0f3113aad349af546c15c989f2250043aedb28832a3d878828592` |
| `units.jsonl` | the reproduction units | `7f132be0df68bdd19519d35c4105ff974268fab83edc8983b2cbf065333bb8cc` |
| `decisions.jsonl` | the run's own decide output, checked against the copy (P3) | the copy's sha256 (section 3.3) |
| `arrays/<name>.npz` | a reproduction's per-row losses | pinned through `--pins` (section 3.6) |

**`units.jsonl` record** (one per finished unit; `gates/occam.py:329-372`): `unit` (str, the unit id), `kind`
(`describe` or `reproduce`), `edit` (str), `B` (int), `j` (int, reproductions only), `stage` (`validation` for the main
set, `full` for the subsample), `status` (`ok` or `failed`), `failure_stage`, `failure_kind` (failed units),
`arrays` (str, path of the unit's `.npz` relative to the run folder; present when rows were stored, which can include a
unit failed by the predict headroom rule), plus seed, code and cost fields not used here. When a unit id appears on
more than one line, the first line wins **[from the original's code]**.

**A reproduction's `.npz`** (read with `allow_pickle=False`): `v_ll` (float64, per-row validation log-loss, the loop's
n validation rows first) and `t_ll` (float32, per-row exact log-loss on the private rows of the full stream). Other
keys are not read.

### 3.5 Design config (`--design-config`, default `harness/configs/m2-f1-grid.json`)

Its sha256 must equal the pin for the SCM design config in `docs/rederive/edits.md` section 3.3 (also pinned in the
original run's meta). Read with `harness.config.load_config`; only its `loops` (`LoopSpec`: `loop_id`, `namespace`,
`instance_id`, `n_val`, `draw`) are used, for the frame check (P2).

### 3.6 File pins (`--pins`, repeatable; optional)

A JSON file whose top-level `inputs` and `loop_files` are lists of objects `{"path": ..., "sha256": ...}`, paths
relative to the repository root with forward slashes. The main session passes the original run's meta.json
(`results/m4-occam-projection/m4-occam-projection-20261129/meta.json`) at run time; the writer never opens it and the
program reads only these two lists from it. `loop_files` pins every file the original read for the scored rows: each
scored loop's `proposals.jsonl`, each child's `arrays.npz` and each projection unit's `.npz`. For every file the
program reads whose path a pin names, the sha256 must match, else refuse. Path mapping: a pinned path starting
`results/raw/loops/` is checked at `<raw-root>/<rest>`; `results/raw/gates/m2-occam/` at `<occam-run-dir>/<rest>`;
`results/raw/gates-eval/m2-eval-scm/inputs/` at `<copies-root>/<rest>`; any other path at the repository root. Pinned
files the program does not read (the evaluation's summary, meta and export, the run-id list) are ignored and never
opened. The program counts pins checked and matched and records them in `meta.json`.

### 3.7 How records link

- An edit is keyed (`loop_id`, `a`); a loop by `loop_id`; an edits-table row and a decision row link on (`loop_id`,
  `a`); the run id is not part of the key (there is one input run).
- A decision row links to its child's record by (`source_run`, `loop_id`, `a`) under the raw root, and to its
  projection unit by `projection_unit` = the `unit` of a `units.jsonl` record in the Occam run folder; that record's
  `arrays` names the `.npz` under the run folder.
- A child's `arrays_path` is relative to its loop folder.

## 4. Definitions

**P0. Approved texts.**
- PREREG.md:877: the projection's scoring, "per subsample edit, T(child) − T(projection) on the label rows, positive
  when the projection is better, reported descriptively per n as its mean with the two-stage bootstrap interval"; an
  edit whose reproductions all failed has no projection and is counted.
- PREREG.md:1012: the subsample (the sha256 hash rule under `bottomless-occam-subsample-v1`, probability 0.0826).
- PREREG.md:1017-1022 and :1039, with `docs/prereg-freeze-list.md:92` (row 72): the gate as built; the subsample's
  reproductions are scored on the full stream so the projection has T on the label rows; the projection is the
  reproduction with the lowest V among those that ran.
- PREREG.md:690-717 (section 6.1, the percentile two-stage cluster bootstrap) and PREREG.md:1522 (B1: the designed
  edit sets).
- B10, B11, B12: PREREG.md section 11, amendment 26 (heading at PREREG.md:1514), sub-items 26.B10-26.B12, the same
  texts as `results/decisions.md:3293-3298` (2026-10-23, recorded before any decide ran).
- `docs/g3-interface.md` section 6 (lines 494-540): the generator, the two-stage multiplicities, the quantile.
- The scoring library was recorded before first use at `results/decisions.md:3662-3666`; the M4 run and its wrapper's
  choices at `results/decisions.md:10520` and `:10729-10732`.

**P1. The subsample edits** (PREREG.md:1012; B12; `docs/rederive/edits.md` D12). Every row of the edits table `scm`
with `in_loop_sample` true and `in_occam_subsample` true, resolved or not. These are the accepted F1 edits of done,
sampled grid loops whose subsample fraction (the first 16 hex digits of sha256 of
`"bottomless-occam-subsample-v1|<loop_id>|<a>"`, as an integer divided by 2^64) is below 0.0826. The edits program
computes the flag; this program uses it as given and checks `table.json`'s seed string and probability (section 3.1).
Unresolved edits are included **[from the original's code]** (the original takes every edit of the designed set,
resolved or not, as Occam's selection does).

**P2. The frame** (B11: "every done loop of the shared loop sample at that n that the confirmatory SCM evaluation
evaluates, approved replacements in their cells; a loop with no projected edit is drawn as an empty unit").
- The frame is every row of the edits table's `loops.jsonl` with `in_loop_sample` true (each is done and in scope),
  including loops with no edit and loops with no subsample edit.
- Checks (refuse on failure): every frame loop's `run` is `m2-f1-grid`, `done` is true, and its `loop_id` is a loop of
  the design config (section 3.5); no loop id appears twice; the set of frame loop ids equals the loops of
  `sample.json` whose raw `loop.json` says done (section 3.2); every subsample edit's loop is in the frame.
- Per n, the frame loops at n are ordered by (`instance_id`, `namespace`, `draw`), compared as (string, string,
  integer) (B11: "ordered as the evaluator orders its cells (instance, then draw)"; the exact key **[from the
  original's code]**). This order fixes the bootstrap units (P7).
- Approved replacements: none. The confirmatory run-id list's `replacements` list is empty and the original run
  recorded none, so there is no reading without replacements. The program assumes none and refuses if any frame loop's
  run is not `m2-f1-grid`.
- The edits table's `loop_states_sha256` is compared with the run-id list's `b6.loop_list_sha256`,
  `cd1c55f8d4775f6823132af7b5627309560b63415bfcdb3ea9a845d55580b4b4`; a mismatch is recorded in `meta.json` and
  the notes, not refused (`results/decisions.md:10730`).

**P3. The decide output and its checks** (B12: "read once, from the gates.occam decide output of the confirmatory
Occam run (settings_sha256 0b9e75b3…) that the confirmatory SCM evaluation reads"; the two files are B6's copies). In
order, each failure a refusal:
1. The two copies have their pinned sha256 (section 3.3).
2. The two copies are one decide's: the multiset of (`gate`, `loop_id`, `a`, `score`, `accept`) over the decisions
   copy's rows equals that over the results copy's rows, compared exactly (null equals null) **[from the original's
   code]**.
3. The run folder's `meta.json` and `units.jsonl` have their pinned sha256; `meta.json`'s `gate` is `occam` and every
   session's `prereg_sha256` is the frozen export's (section 3.4). (The original also recomputes the run's settings
   hash from `meta.json`'s settings and requires `0b9e75b3205855b7bb6837ce642c532ecf4984615e6b9fe160dfd833a597c809`;
   that hash needs code the writer may not read, so the meta.json pin stands in for it.)
4. The run folder's own `decisions.jsonl` is the copy: if its sha256 equals the copy's, pass. Otherwise its rows of
   the gates `fresh_agent_recovery` and `occam_B32`, each written as JSON with sorted keys and sorted as strings, must
   equal the copy's rows of those gates written the same way **[from the original's code]** (a later decide may have
   rewritten only the exploratory gates' rows).
The values below read only the decisions copy and the run folder's `units.jsonl` and arrays.

**P4. The rows of one B and the edits' status** (B10, B12). For a budget B (32 for every token; 0, 16 and 64 for the
exploratory detail, section 8), let g be its gate name (`fresh_agent_recovery` for 0, else `occam_B<B>`). Over the
decisions copy's rows with `gate` = g:
- a row whose `in_subsample` (read as a boolean) differs from whether its (`loop_id`, `a`) is a subsample edit (P1):
  refuse **[from the original's code]**;
- rows of edits outside the subsample are skipped (for B = 32 these are the main set's validation-stage decisions);
- two rows of one subsample edit: refuse.
Then each subsample edit is exactly one of:
- *pending*: no row of gate g (B12: "counted and not scored");
- *no projection*: its row's `projection_unit` is null (every reproduction failed; PREREG.md:877, B12);
- *with a projection* (scored): its row's `projection_unit` is a unit id.
Also checked (this sheet's own, refuse on failure): the row's `n_val` equals the edit's `n`; its `source_run` is
`m2-f1-grid`; a non-null `projection_unit` is one of the row's `units`.

**P5. The scored difference** (PREREG.md:877; B10 "scored the same way" for every B). For a scored edit:
- L = the child record's `label_rows` (section 3.2). Refuse unless the record's `label_status` is `resolved` and L is
  an integer ≥ 1.
- The projection unit: the `units.jsonl` record whose `unit` equals `projection_unit`. Refuse unless it exists, its
  `status` is `ok`, its `stage` is `full` and its `kind` is `reproduce`.
- T(child) = the mean of the first L values of the child's `arrays.npz` `t_ll`, as float64; T(projection) = the mean
  of the first L values of the projection unit's `.npz` `t_ll`, as float64. Refuse if either array has fewer than L
  values. Both sides come from the stored float32 per-row arrays, averaged in float64 over the same first L rows, not
  from the child record's scalar `T_ll` **[from the original's code]** (the library's docstring calls this its
  reading; the two differ only by float32 rounding).
- d = T(child) − T(projection), nats; positive when the projection is better.

**P6. Per-n counts and the mean** (PREREG.md:877; B12's counts). For each n in the frame (ascending; 200, 2,000,
20,000), over the subsample edits whose loop is a frame loop at n:
- `subsample_edits` = their number; `with_projection` = the number scored (P4); `no_projection`; `pending`;
  `frame_loops` = the number of frame loops at n; `frame_instances` = their distinct `instance_id`s.
- Per frame loop i at n (in P2's order): S_i = the sum of d over its scored edits, taken in ascending `a`; C_i = their
  number (0 for a loop with none) **[from the original's code]** for the summation order.
- The mean = (Σ_i S_i) / (Σ_i C_i), the sum over the frame-ordered vector; none when Σ_i C_i = 0. This is the plain
  mean of d over the scored edits at n.

**P7. The interval** (B11; PREREG.md:717; `docs/g3-interface.md:496-540`). Per n and B separately:
- Units: the frame loops at n in P2's order; each unit's instance label is its `instance_id`.
- Multiplicities: W, a (2000 × U) matrix from `docs/g3-interface.md` section 6.2's two-stage draw (instances, then
  loops within each drawn instance), with the generator of section 6.1 on the parts (`inference`,
  `occam-projection`, `n<n>`, `B<B>`), i.e. `numpy.random.default_rng(numpy.random.SeedSequence([20261016,
  crc32("inference"), crc32("occam-projection"), crc32("n<n>"), crc32("B<B>")]))`, each crc32 being `zlib.crc32` of
  the part's UTF-8 bytes, with n and B written as decimal integers (e.g. `n2000`, `B32`). The seed string is
  `20261016/inference/occam-projection/n<n>/B<B>`. A fresh generator per (n, B).
- Replicate b's statistic: (Σ_i W_bi S_i) / (Σ_i W_bi C_i), the mean of d over the drawn loops' scored edits with each
  edit weighted by its loop's multiplicity (B11). When Σ_i W_bi C_i = 0 the replicate is undefined: it is dropped and
  counted (`dropped`; B11, "the rule analysis/inference.py applies to descriptive readings").
- The 95% equal-tailed percentile interval: the 0.025 and 0.975 quantiles of the defined replicates only, by numpy's
  default (linear) method as `docs/g3-interface.md:533-536` writes it (with no infinite values here: on the sorted
  defined values s_0 … s_{m−1}, h = (m − 1)q, i = ⌊h⌋, f = h − i, the result s_i + f(s_{i+1} − s_i), or s_i when
  f = 0) **[from the original's code]** for the quantile method and for computing it on the defined replicates only.
  With no defined replicate, both ends are null.

**P8. The projection's choice, re-checked** (this sheet's own check; PREREG.md:1022 and :1039, "the reproduction with
the lowest V among those that ran"). For each decision row read in P4 (any B, subsample edits only): among the row's
reproduction units (ids starting `r/`, in the row's order, j = 0, 1, 2) whose `units.jsonl` record has `status` `ok`,
compute the mean of the first `n_val` values of the unit's `.npz` `v_ll`; the expected projection is the unit with the
smallest mean, ties to the lowest j **[from the original's code]**; with none `ok`, the expected projection is null.
Count rows whose `projection_unit` differs from the expected one, per B. The count goes to `detail.json` and the notes;
it never changes a value or refuses (B12 makes the decide output the record).

**P9. Labels and roles** (B10; text only, written to `detail.json`, not compared): B = 32 is "the projection" (the
Occam gate's, ranked gate 10), exploratory (PREREG section 7.3); B = 0 is "fresh-agent recovery's projection (the
reproducer gets no description)", B = 16 and 64 are "the projection at B = 16 / 64", each exploratory and never pooled
with another B; role "descriptive (no test; not in Holm or BH)". Unit text: "T(child) − T(projection) in nats of exact
log-loss on the label rows; positive when the projection is better".

## 5. Tokens

Every token reads B = 32 (B10). Formats are the spec's; the comparator formats the unrounded value.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C55.d_n200` | mean of T(child) − T(projection) over the B = 32 subsample edits with a projection, n = 200 (nats) | P5, P6 at n = 200 | signed:6 | E | a mean; null (not_computed) if no edit is scored |
| `C55.d_n200_lo` | lower end of the 95% two-stage bootstrap interval of `C55.d_n200` | P7 at n = 200, B = 32 | signed:6 | B | rule E when the seed scheme is reproduced (section 6) |
| `C55.d_n200_hi` | upper end of that interval | P7 at n = 200, B = 32 | signed:6 | B | as above |
| `C55.edits_n200` | number of B = 32 subsample edits at n = 200 with a projection | P4, P6 (`with_projection`) at n = 200 | int | E | pending and no-projection edits are not counted here |
| `C55.d_n2000` | the mean, n = 2,000 | P5, P6 at n = 2,000 | signed:6 | E | |
| `C55.d_n2000_lo` | lower end of its 95% interval | P7 at n = 2,000, B = 32 | signed:6 | B | |
| `C55.d_n2000_hi` | upper end of its 95% interval | P7 at n = 2,000, B = 32 | signed:6 | B | |
| `C55.edits_n2000` | edits with a projection, n = 2,000 | P4, P6 at n = 2,000 | int | E | |
| `C55.d_n20000` | the mean, n = 20,000 | P5, P6 at n = 20,000 | signed:6 | E | |
| `C55.d_n20000_lo` | lower end of its 95% interval | P7 at n = 20,000, B = 32 | signed:6 | B | |
| `C55.d_n20000_hi` | upper end of its 95% interval | P7 at n = 20,000, B = 32 | signed:6 | B | |
| `C55.edits_n20000` | edits with a projection, n = 20,000 | P4, P6 at n = 20,000 | int | E | |

## 6. Resampling and seeds

- **Unit and strata.** Per n (never pooled over n) and per B (never pooled over B): two-stage resampling of the frame
  loops at n, instances with replacement, then loops with replacement within each drawn instance (B11; PREREG section
  6.1). Loops without a scored edit are units (they carry S = C = 0). No other stratification.
- **B** = 2,000 replicates (B11).
- **Seed parts**: (`inference`, `occam-projection`, `n<n>`, `B<B>`) after the base 20261016, as `docs/g3-interface.md`
  section 6.1 builds the stream; seed strings `20261016/inference/occam-projection/n200/B32`,
  `.../n2000/B32`, `.../n20000/B32` for the tokens (and `.../B0`, `.../B16`, `.../B64` for the detail readings).
- **Draw order**: `docs/g3-interface.md` section 6.2: group the unit indices by instance label in order of first
  appearance (with P2's order, ascending instance id); per replicate, if there is more than one group draw
  `G.integers(0, I, I)` and take the groups in that drawn order, then for each drawn group of size s draw
  `G.integers(0, s, s)` and add 1 to the multiplicity of each drawn unit (positions index the group's units in
  ascending unit order). Row b of W is replicate b's counts.
- **Interval**: 95% equal-tailed percentile, numpy's default linear quantile on the defined replicates (P7).
- **Undefined replicates**: a replicate that draws no scored edit is dropped and counted (`undefined="drop"`, the
  descriptive rule), not counted against anything.
- **Exact reproduction.** Yes: the written scheme (frame order, instance labels, generator, parts, draw order, B,
  quantile) lets the writer reproduce the original's replicates exactly, given the same d values (which come from
  stored arrays) and a numpy whose `Generator.integers` gives the same stream (the original recorded numpy 2.5.3; use
  the repository's `uv.lock`). Then the interval ends fall under rule E (the plan's rule B, first clause). If the
  frame order, the instance labels or the generator differ, the ends fall under rule B's tolerance (own seed, at least
  2,000 replicates).

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| Occam's descriptions (B > 0) and the three blind reproductions per edit and B | LLM calls | the confirmatory Occam run's `units.jsonl` (section 3.4) |
| Running each reproduction in the sandbox at the child's fit seed, on the full stream for the subsample | sandbox runs | each unit's `status`, `stage` and `.npz` (`v_ll`, `t_ll`) |
| The exact per-row log-loss on the private rows (child and reproduction) | oracle scoring on private rows | the child's `arrays.npz` `t_ll` and the record's `label_rows`, `label_status`; the unit's `t_ll` |
| The decide step's choice of the projection | read once from the decide output by B12 | B6's copy of `m2-occam/decisions.jsonl` (`projection_unit`); re-checked from the stored `v_ll` (P8), never replaced |
| The loop sample and Occam's subsample memberships, the edit set and the loop states | computed by the shared `edits` program | its table `scm` output (section 3.1) |
| The original's consistency checks against the confirmatory SCM evaluation (its export's input runs, cells and per-n loop lists; that the Occam results copy is one the evaluation read; B7's export-version check) | they read the evaluation's export, which the writer may not open, and change no value | the copies' sha256 pins (section 3.3) and the edits program's own comparison with the evaluation's summaries |
| The Occam run's settings hash (`0b9e75b3…`) | needs the gate code | the run folder's `meta.json` sha256 pin (P3) |

## 8. The program's contract

Module `analysis/rederive/occam_projection.py`, run as

```
uv run python -m analysis.rederive.occam_projection --out DIR --edits EDITS_DIR
    [--raw-root results/raw/loops]
    [--copies-root results/raw/gates-eval/m2-eval-scm/inputs]
    [--occam-run-dir results/raw/gates/m2-occam]
    [--design-config harness/configs/m2-f1-grid.json]
    [--pins PATH ...] [--also-B 0,16,64]
    [--try-table TABLE --decisions FILE --results FILE]
```

- `--edits`: the `edits` program's `--out` folder; the program reads `EDITS_DIR/scm/` (section 3.1).
- `--also-B` (default `0,16,64`; empty to skip): the exploratory readings, computed exactly as B = 32's (P4-P8) with
  their own seed parts, written only to `detail.json`.
- **Try mode** (N100 format tests only; never official, never compared): `--try-table` names an `edits` try table
  (e.g. `try-pilot-luna-20261010`); its loops are the frame (whatever their `in_loop_sample`) and its edits the
  subsample (all of them); `--decisions` and `--results` name the synthetic decide files in place of the copies, and
  `--occam-run-dir` the synthetic run folder; sha256 pins, the `meta.json` session check, the design-config and
  `sample.json` checks and the `run` = `m2-f1-grid` check are skipped and listed in `meta.json` as skipped. Every
  output is labelled `try`.
- **`DIR/values.json`**: `{"unit": "occam-projection", "values": {<token id>: <unrounded number>}, "notes": {<token
  id>: <text>}, "not_computed": {<token id>: <reason>}}`. Means and interval ends as Python floats (JSON written with
  `repr`-exact floats), counts as integers. A mean with no scored edit, or an interval end that is undefined, goes to
  `not_computed` with the reason. Notes per B-class token: the seed string, the replicate count, the dropped count
  and "seed scheme reproduced as written"; per count token: the n's pending and no-projection counts are in
  `detail.json`; for every token, whether the loop-list sha256 matched (P2).
- **`DIR/detail.json`**: per B (32 first, then each `--also-B`) and per n: `label`, `role`, `unit` (P9),
  `subsample_edits`, `with_projection`, `no_projection`, `pending`, `frame_loops`, `frame_instances`, `mean`, `ci95`
  (two ends or nulls), `replicates`, `dropped`, `seed_string`, `projection_choice_mismatches` (P8). Not compared by the
  comparator; for a miss investigation.
- **`DIR/inputs.jsonl`**: one line per file read, its path (relative to the repository root, or to the root option it
  was found under) and sha256.
- **`DIR/meta.json`**: git commit and dirty flag; the command; the roots and options; every input file with sha256
  (the copies, the run folder's `meta.json`, `units.jsonl` and `decisions.jsonl`, the design config, the `edits`
  output files, and a digest of `inputs.jsonl` for the many loop and unit files); the P3 check outcomes; the pins
  checked and matched (counts); the loop-list comparison (P2); numpy, scipy and Python versions; start and end UTC;
  CPU seconds.
- **Console**: only the number of files read and pins checked, the output paths and their sha256. Never a mean, an
  interval end, a count of edits of any kind, a drop count or a mismatch count.
- **Refusals**: one stderr line `refused: <reason>` (naming no value or edit count), exit code 2, and no `values.json`
  written.
- Single-threaded: set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It reads raw records only through code. It may import from `harness/`
  and `bottomless/` (not `harness.gated` or `harness.runner`, which import from `gates/`). The original took about a
  minute and a half of wall time on the 285H; no chunking is needed.

## 9. Off limits for the writer

- The producing script and its imports: `analysis/occam_projection.py` (sha256 `a33229755871b5c58ffa73360a9b3b67ac72667155e7b28b16a5e309e83e6dd0`),
  `analysis/post_freeze.py` (`6586f9226d9d304a57bf7d6431f26f97b591a5958fbdceff465384b377094835`),
  `analysis/inference.py`, `analysis/loop_summary.py`, `analysis/mixed_model.py`, `analysis/b1_check.py`,
  `analysis/g3_b6.py`, `analysis/g3_runner.py`, and everything else under `analysis/` except `analysis/rederive/`;
  everything under `gates/` (`__init__.py`, `common.py`, `occam.py`, `evaluate.py`, `scores.py`, `prompts.py`,
  `unfrozen.py` and the rest); `controls/`, `anchor/`, `real/`.
- `tests/` (no replay is used here), in particular `tests/test_m4_occam_projection.py` and `tests/test_post_freeze.py`.
- The target result folder `results/m4-occam-projection/` (the main session passes its `meta.json` to `--pins`; the
  program reads only the `inputs` and `loop_files` lists), the evaluation the original read (`results/gates/m2-eval-scm/`
  and `results/raw/gates-eval/m2-eval-scm/replicates.*`), and the other groups' target folders.
- `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.

## 10. Open points

1. **No Occam inputs on the N100.** The decide output, the units and the reproduction arrays are on the 285H only, so
   the N100 try runs on a synthetic Occam folder the writer builds (section 2). The first contact with the real files
   is the 285H window; a format surprise there costs a window. The main session may want a records-free dry run on the
   285H (P1-P4 only, counts written to a file the main session reads, nothing posted) before the full run.
2. **Pins for `loop_files`.** `docs/rederive/edits.md` section 3.4 lists this run's meta.json as a shape-(a) pins file
   (`inputs` only), but the child arrays and the projection arrays are pinned under `loop_files`, not `inputs`. This
   sheet reads both lists; the `edits` program would check none of the child arrays from this file unless it also
   reads `loop_files`.
3. **Frame source.** The frame comes from the `edits` program's `loops.jsonl`; this sheet requires it to hold every
   evaluated loop, including loops with no edit (P2 checks the set against `sample.json` and the raw `loop.json`).
   If the `edits` writer drops edit-less loops, P2 refuses; the fix belongs in the `edits` program.
4. **Checks this sheet adds** (not in the original): P4's `n_val`, `source_run` and `units` checks refuse; P8's
   projection-choice re-check only counts. Confirm that a nonzero P8 count should be reported, not stop the run.
5. **Evaluation cross-checks not redone** (section 7): the original also required the Occam results copy's sha256 to
   be among the evaluation meta's `gate_results_sha256` and the per-n sampled loops to match the evaluation's export.
   If the main session wants these, it can check the pin `80c2e896…` against `results/gates/m2-eval-scm/meta.json`
   itself, outside the writer's reach.
6. **Summation order** (P6): the means are plain means over the scored edits; a different summation order changes
   only the last bits, which rule E's rounding clause covers.
