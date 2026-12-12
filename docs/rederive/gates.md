# Re-derivation sheet: `gates` (group sheet)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers, recorded
before first use" (`results/decisions.md:12042` to the end of the file; "the plan entry" below). A blind writer
implements `analysis/rederive/gates.py` from this sheet alone. The sheet holds no result value: only meanings, rules,
field names, paths, settings, seed parts and file pins.

Pointers of the form `PREREG.md:NNN`, `docs/...:NNN` and `results/decisions.md:NNN` are to approved texts the writer
may read (the decisions lines the writer may read are listed in section 9). Pointers into `gates/` or `analysis/` are
for the main session and for a miss investigator only; the writer never opens them. "**[from the original's code]**"
marks a choice that no approved text settles and that this sheet restates from the original's code; a match on such
a point shows only that the original computes what its own choice says.

This group is the **second stage** of the gate evaluation. The per-edit table (every accepted edit, its label, every
gate's score, own-rule decision and extra cost) is the shared edit program's output (`docs/rederive/edits.md`); this
program reads that output and never rebuilds a score. It does not read the loop reader's or the replay's outputs
(`docs/rederive/loops.md`, `docs/rederive/replay.md`): no token of this group needs them.

---

## 1. What it re-derives

The gate-evaluation numbers the drafts print: per stratum and gate, the AUC for the exact label, the share and FPR
at matched acceptance and the FPR difference against effect-size k = 1 (`matched_dfpr`), each with the evaluator's
95% percentile interval from its joint two-stage cluster bootstrap, the Occam-against-fresh-seed AUC difference, edit
counts, the share of edits above δ, and the judge's and Occam's extra dollars per decision. They come from the SCM
evaluation (all accepted edits, and the would-accept sensitivity), the real-data evaluation, the Occam B sweep (a copy
of the SCM pooled rows), figure 4's per-stratum Kendall τ-b, the climb-type ranking statistic, and the three
exploratory non-grid readings (D2, K = 300, GLM-5.3).

## 2. Where it runs

**Official machine: the 285H**, as the plan entry's table gives it (row `gates`, `results/decisions.md:12064`). No
split. Reasons: the scores of `split_validation`, `thresholdout`, `reuse_sign` and `bonferroni_mcnemar` need every
attempt's `arrays.npz`, held only there; the judge's and Occam's result copies (`results/raw/gates-eval/`) are only
there; the loop records of `m2-d2`, `m2-k300`, `m3-second-proposer` and the real greedy loops the N100 lacks are only
there (`docs/rederive/edits.md` section 2). It runs in the same 285H window as, and after, the edit program's six
tables (section 3.1), once their own comparison has passed. Every source run took minutes at most; this program's
cost is dominated by 2,000 weighted replicates per stratum and gate (a few minutes single-threaded).

**What the N100 holds for trying the program** (record names from `ls`; tries are never official):
- *Loop records without arrays:* `results/raw/loops/m2-f1-grid/loops/<loop>/` (the whole main grid: `spec.json`,
  `loop.json`, `proposals.jsonl`, `attempts/aNNNN/train.py`); `results/raw/loops/m3-real-greedy/loops/<loop>/` (part
  of the real greedy loops, same files). No `m2-d2`, `m2-k300` or `m3-second-proposer` folder exists on the N100.
- *Stored gate results:* `results/raw/gates/m2-fresh-seed/results.jsonl`, `results/raw/gates/m2-train-cv/results.jsonl`,
  `results/raw/gates/m3-real-fresh-seed/results.jsonl`, `results/raw/gates/m3-real-train-cv/results.jsonl` (each folder
  also holds `decisions.jsonl`, `decisions.meta.json`, `meta.json`, `units.jsonl`, `status.json`, `arrays/`, `tmp/`).
  The judge's and Occam's result files are not on the N100; `results/raw/gates-eval/` is empty there.
- *Pilot loops with full attempts and `arrays.npz`* (format tests of every array-derived score, through the edit
  program's `--try-run`): `results/raw/loops/pilot-luna-20261010`, `pilot-controls-20261010`, `pilot-c2-20261014`,
  `dryrun-20261006`, `shakedown-20261006` (each attempt folder `attempts/aNNNN/` holds `arrays.npz` and `train.py`).

The try chain on the N100: the edit program in records-only mode on table `scm` (with `--results` pointing at the
N100's fresh-seed and training-CV files) and on table `real` (partial), and in `--try-run` mode on
`pilot-luna-20261010`; then this program with `--try` (section 8). A records-only `scm` table carries
`effect_size_k1` (from the record's `sd_dV`), `fresh_seed` and `train_cv`, so, provided no edit's record `sd_dV` is
null, a try computes the SCM tokens that need only those gates in full (C43, C47.*, C48.fseed*, C48.tcv*,
C48.subset_edits, C49.fseed*, C49.tcv*, C51.*, T6.auc.*.effect_size_k1/fresh_seed/train_cv, T6.ref_*, C93.*). The main
session may run the comparator on those as an early logic check; the official values are the 285H run's.

## 3. Inputs and formats

### 3.1 The edit program's output (`--edits-out DIR_E`, default the folder `edits` beside DIR, i.e. DIR's parent joined with `edits`)

Written by `analysis/rederive/edits.py` (`docs/rederive/edits.md` sections 5 and 8). Tables read, by their ids:

| Table id | Source evaluation(s) here (section 4, D0) |
|---|---|
| `scm` | GS, OS, FIG4 (SCM side), CG |
| `scm-would-accept` | GW |
| `real` | GR, FIG4 (real side) |
| `nongrid-m2-d2` | NG-d2 |
| `nongrid-m2-k300` | NG-k300 |
| `nongrid-m3-second-proposer` | NG-glm |

Per table `T`, three files:

**`DIR_E/T/edits.jsonl`**: one JSON object per edit (resolved or not), key (`table`, `loop_id`, `a`); file order is
the table's row order. Fields used:

| Field | Type, units | Meaning |
|---|---|---|
| `table`, `run` | str | table id; input run id |
| `loop_id`, `a` | str, int | the edit's loop and attempt index (the edit's key) |
| `instance_id` | str | SCM instance (`pool-NNN`) or real dataset name |
| `namespace` | str | data namespace (`main`, `pilot` or `real`) |
| `draw` | int | draw index within the namespace |
| `n` | int, rows | validation size n of the edit's loop |
| `resolved` | bool | the label is resolved (only resolved rows enter any statistic) |
| `label` | bool or null | 1[ΔT > δ] as logged (read as false when not resolved) |
| `scores` | object: gate name → float, `Infinity`, `-Infinity` or null | each gate's continuous score, larger = more likely a true improvement. A key absent: the edit does not carry that gate. A stored gate's null: "no score" (D3) |
| `accepts` | object: gate name → bool | each gate's decision at its own rule |
| `costs` | object: stored gate name → {`extra_fits`, `extra_llm_calls`, `extra_usd`, `extra_cpu_seconds`}, each float or null | the stored gate's logged extra cost of this decision (dollars in `extra_usd`) |

**`DIR_E/T/loops.jsonl`**: one line per evaluated loop (done, in the table's scope, with or without an edit). Fields
used: `loop_id`, `instance_id`, `namespace`, `draw`, `n`. These loops define the joint draw's cells (D7).

**`DIR_E/T/table.json`**: one object. Fields used: `gates` (gate names); `settings` (its stored result files with
their sha256s); `not_computed` (gate names left out in records-only mode; absent means none); `not_read` (stored
files left out in a try; absent means none); `table_edit_set_sha256`; and, for the cross-check of D4,
`strata.<s>.{n_edits, n_resolved, n_instances, positive_share}` and `strata.<s>.gates.<g>.n_edits`.

**`DIR_E/meta.json`**: read only for its own sha256 and the edit program's git commit (recorded in this program's
meta).

Keys: an edit is (`loop_id`, `a`) within a table; a loop is `loop_id` within a table; a **cell** is
(`instance_id`, `namespace`, `draw`). Every edit's loop must appear in that table's `loops.jsonl` (else refuse), and
an edit's `instance_id`, `namespace`, `draw`, `n` must equal its loop line's (else refuse).

### 3.2 The climb-type strata (CG only)

- `--admission`, default `results/admission/admission-20261002/meta.json`, sha256
  `e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b` (the input the climb run recorded; check it,
  refuse on mismatch). Read by code: its list `admitted`, each entry's `id` (instance id) and `measured_climb`
  (`two_step` or `one_step`). An entry without both, or an id listed twice, refuses.
- `--instances-dir`, default `instances`: for each admitted id, `instances/<id>.json`, field
  `meta.admission.measured_climb`, which must equal the admission entry's (else refuse). The same strata are the
  table at `PREREG.md:280-293` (column "Measured climb type"), with the sizes `PREREG.md:297` states; refuse if the
  sizes differ.

### 3.3 File pins and settings recorded by the original runs (checked, never a value)

Stored gate results behind each table (the edit program checks them; this program checks that `table.json`'s
`settings` lists exactly these files, in this order, with these sha256s, for the official run). From
`gate_results_sha256` in the evaluator metas (`results/gates/m4-eval-scm-all-20261129/meta.json`,
`-scm-wouldaccept-20261129/meta.json`, `m4-eval-real-all-20261129/meta.json`):

| Tables | File under `results/raw/gates-eval/` | sha256 |
|---|---|---|
| `scm`, `scm-would-accept` | `m2-eval-scm/inputs/m2-judge/results.jsonl` | `c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2` |
| `scm`, `scm-would-accept` | `m2-eval-scm/inputs/m2-occam/results.jsonl` | `80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb` |
| `scm`, `scm-would-accept` | `m2-eval-scm/inputs/m2-fresh-seed/results.jsonl` | `95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66` |
| `scm`, `scm-would-accept` | `m2-eval-scm/inputs/m2-train-cv/results.jsonl` | `7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c` |
| `real` | `m3-eval-real/inputs/m3-real-judge/results.jsonl` | `b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758` |
| `real` | `m3-eval-real/inputs/m3-real-occam/results.jsonl` | `41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71` |
| `real` | `m3-eval-real/inputs/m3-real-fresh-seed/results.jsonl` | `4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba` |
| `real` | `m3-eval-real/inputs/m3-real-train-cv/results.jsonl` | `02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61` |
| `nongrid-*` | none (score-only gates only) | |

The climb run's record of the whole `scm` table's edit-set sha256 (every row, resolved or not):
`489bf928ae4b25ac16e5f46cb79ec2d7c7cf6cc92fa0d06d67f42a413653a8bf` (`table_edit_set_sha256` in
`results/m4-climb/m4-climb-gates-20261129/meta.json`). The program recomputes it from `DIR_E/scm/edits.jsonl` (lines
`"<loop_id>\t<a>"`, a as a decimal integer, sorted as strings, each followed by LF, UTF-8, sha256 lowercase hex;
`docs/rederive/edits.md` D13) and records in its meta whether it equals this pin and `table.json`'s. A mismatch is
recorded, not refused (the edit program's comparison owns it).

The settings each source run recorded (from the run metas; all equal to the frozen ones, `PREREG.md:828-851`):
reference gate `effect_size_k1`; `match_within` "stratum"; `ties` "fractional"; `gain_field` "dT_ll"; `done_only`
true; `pooled_from` [2000]; `pairs` [[`occam_B32`, `fresh_seed`]]; bootstrap B = 2000; `ci` 0.95; seed 20261016;
seed strings `20261016/bootstrap/scm/joint` (GS, GW, the three NG runs and CG) and `20261016/bootstrap/real/joint`
(GR); edit flag `accepted` (GS, GR, NG, CG) or `would_accept` (GW). `chunk` 100 only splits the replicate
computation into blocks and changes no value.

### 3.4 Targets (never read by the program; listed for the comparator and a miss investigator)

`results/gates/m4-eval-scm-all-20261129/summary.json`, `results/gates/m4-eval-scm-wouldaccept-20261129/summary.json`,
`results/gates/m4-eval-real-all-20261129/summary.json`, `results/gate-tables/m4-occam-sweep-20261129/summary.json`,
`results/gate-figures/m4-fig4-20261129/figure4.json`, `results/m4-climb/m4-climb-gates-20261129/summary.json`,
`results/m4-nongrid-gates/m4-nongrid-gates-20261129/{m2-d2,m2-k300,m3-second-proposer}/summary.json`.

## 4. Definitions

**D0. The source evaluations.** Each token comes from one evaluation; each evaluation is a table of section 3.1 with
its settings (section 3.3):

| Code | Original run | Table | Seed namespace | Strata read |
|---|---|---|---|---|
| GS | `results/gates/m4-eval-scm-all-20261129` (`gates.evaluate`, all accepted edits of the luna F1 grid) | `scm` | `scm` | `n=200`, `n>=2000`, `n=2000` (FIG4), `pooled` (OS) |
| GW | `results/gates/m4-eval-scm-wouldaccept-20261129` (the `would_accept` sensitivity, `PREREG.md:838`) | `scm-would-accept` | `scm` | `n=200` |
| GR | `results/gates/m4-eval-real-all-20261129` (real-data greedy loops) | `real` | `real` | `n=200`, `n=2000`, `pooled` |
| OS | `results/gate-tables/m4-occam-sweep-20261129` (rows copied from GS's `pooled` stratum) | `scm` | `scm` | `pooled` |
| FIG4 | `results/gate-figures/m4-fig4-20261129` (τ-b from GS's and GR's points) | `scm`, `real` | none (points only) | `n=200`, `n=2000` |
| CG | `results/m4-climb/m4-climb-gates-20261129` (climb-type strata) | `scm` | `scm` | climb stratum × {`n=200`, `n=2000`} |
| NG-d2, NG-k300, NG-glm | `results/m4-nongrid-gates/m4-nongrid-gates-20261129/{m2-d2,m2-k300,m3-second-proposer}` | `nongrid-m2-d2`, `nongrid-m2-k300`, `nongrid-m3-second-proposer` | `scm` (the grid's string reused, disclosed in the originals) | `n=2000` (d2); `n=200`, `pooled` (glm); `pooled` (k300) |

Approved texts: `PREREG.md:801-806` (what is evaluated, input runs, done loops), `:836-840` (the edit set,
`accepted` primary, `would_accept` the sensitivity), `:1159` (exploratory labels: the Occam B ∈ {16, 64} sweep,
climb-type strata, any reading on D2, K = 300 or GLM-5.3 edits), `:803`, `:1048` (non-grid edits outside the gate
evaluation); `results/decisions.md:10474-10483` (one shared 2,000-replicate all-edits SCM run serving R27's tables,
R41's rows and figure 4's SCM points; the would-accept run separate; the reported intervals are the 2,000-replicate
runs' 95% intervals), `:10506-10529` (the run ids), `:10644-10645` (figure 4's run id; one subfolder per non-grid
input run), `:10744-10755` (the climb and non-grid builders' choices: loops outside the admission record left out;
non-LLM loops refused; the frozen `scm` seed string reused for non-grid readings).

**D1. Rows used.** Within a table, only rows with `resolved` true enter any statistic except the stratum edit count
(D4). The label y of a row is 1 when `label` is true, else 0 (`PREREG.md:802`, `:791`).

**D2. Strata** (`PREREG.md:807`; `docs/prereg-freeze-list.md:137`, row 61). Over a table's rows: `n=<n>` for each
distinct n present, ascending; then `n>=2000`, the rows with n ≥ 2,000, present only when at least two distinct
n ≥ 2,000 occur in the table **[from the original's code: the "at least two" condition]**; then `pooled`, every row.
Each stratum gets its own matched target (`PREREG.md:831`).

**D3. A gate's edits in a stratum** (`PREREG.md:841-845`, `:850`; `docs/prereg-freeze-list.md:86`, row 43). For gate
g in stratum s: the resolved rows of s whose `scores` object has key g and key `effect_size_k1` (the reference), in
table row order. A gate listed in `table.json`'s `not_computed` is treated as absent from every row (its keys are
ignored). On those edits, g's score vector takes each row's `scores[g]`, with a stored gate's null read as −∞ ("no
score ranks below every scored edit", `PREREG.md:850`); ±∞ are kept as they are; a NaN refuses. A gate scored on
part of the edits (fresh-seed replay, training CV, Occam on the loop sample or subsample) is compared with the
reference on its own edits, with the target recomputed there (`PREREG.md:843`). A token whose gate has no key in any
resolved row of its stratum refuses in an official run (absence is not "undefined", `PREREG.md:1524`, `:1526`); in a
try it goes to `not_computed`.

**D4. Stratum counts** (`PREREG.md:802`, `:807`).
- `n_edits` (stratum): the number of the table's rows in the stratum, resolved or not **[from the original's code:
  unresolved rows are counted here]**.
- `positive_share`: among the stratum's resolved rows, the share with label true (the count of true labels divided by
  the count of resolved rows).
- `n_instances`: the number of distinct `instance_id` among the stratum's resolved rows.
- `n_edits` (gate): the size of D3's set.

Cross-check: each of these must equal the corresponding field of `table.json` (`strata.<s>.n_edits`,
`n_instances`, `positive_share` within 1e-12, `strata.<s>.gates.<g>.n_edits`); a mismatch refuses ("edit table
inconsistent").

**D5. A gate's quantities under weights** (`PREREG.md:808-812`, `:828-834`, `:849`; `docs/prereg-freeze-list.md:126`,
row 40). On gate g's edits E in stratum s (D3), with a non-negative weight w_i per edit (all 1 at the point; D7's
multiplicities in a replicate), y_i the label, a_i = `accepts["effect_size_k1"]` (the reference's own-rule decision,
z > 1 strict), s_i the score vector in use:
- *Total and target:* tot = Σ w_i; m = Σ w_i·a_i, the reference's acceptance weight on E (the target, recomputed in
  every replicate, `PREREG.md:814`).
- *`matched_rate`* = m / tot, undefined when tot is not above 0.
- *FPR at matched acceptance for a score vector s* ("accept the highest scores up to weight m, the tied group at the
  threshold fractionally", `PREREG.md:832-833`): group E by distinct value of s (exact equality), ordered from the
  highest value to the lowest. For group k: W_k = Σ w over the group, F_k = Σ w·(1 − y). Cumulative C_k = W_1 + … +
  W_k and G_k = F_1 + … + F_k. Let M = min(m, C_last) and tol = 1e-9 × max(1, C_last). j = the first group with
  C_j ≥ M − tol. f = (M − (C_j − W_j)) / W_j clipped to [0, 1] when W_j > 0, else 0. The false-positive weight is
  fp = (G_j − F_j) + f·F_j, computed in that order (first G_j − F_j, then add f·F_j), and fp = 0 when M ≤ tol. FPR =
  fp / M, undefined when M is not above 0. **[from the original's code: the tolerance, the clip, the zero case, the
  cap M = min(m, C_last) and the order of operations]**
- *`matched_fpr`* = that FPR with g's scores; *`matched_fpr_ref`* = the same with the reference's own scores
  (`scores["effect_size_k1"]`) on the same edits and the same m; *`matched_dfpr`* = `matched_fpr` −
  `matched_fpr_ref`, undefined when either is (`PREREG.md:810`).
- *`auc`* (Mann-Whitney, ties one half, `PREREG.md:809`, `:849`): group E by distinct value of s from the lowest to
  the highest; P_k = Σ w·y, N_k = Σ w·(1 − y) over group k; below_k = (N_1 + … + N_k) − N_k; auc =
  [Σ_k P_k·(below_k + 0.5·N_k)] / [(Σ_k P_k)·(Σ_k N_k)], undefined when that denominator is not above 0.
  **[from the original's code: the form of the sum]**
- *Extra dollars per decision* (`PREREG.md:812`; point only): the arithmetic mean over E of `costs[g].extra_usd`; null
  when any edit of E has a null `extra_usd` (or no `costs[g]` entry) **[from the original's code: null when any is
  missing]**.
- A point that is not finite is undefined and written as null.

All weights are integers and every y and a is 0 or 1, so every group sum, cumulative sum and count above is an exact
integer (or half-integer in the AUC numerator) in float64; following the stated order of operations makes the points
and replicates bit-identical to the original's, whatever the row order.

**D6. The Occam pair** (`PREREG.md:845`, `:185`; `docs/prereg-freeze-list.md:79`, `:86`, rows 3 and 43). In stratum
s: the resolved rows carrying `occam_B32`, `fresh_seed` and `effect_size_k1` (D3's rule for all three). On that set,
each gate's `auc` (D5, its own scores). `auc_diff` = auc(`occam_B32`) − auc(`fresh_seed`), undefined when either is;
in each replicate the same difference of the two replicate AUCs on that set.

**D7. The joint draw and the replicates** (`PREREG.md:814-820`; `docs/prereg-open-items-2.md:24-34`, item 1;
`docs/g3-interface.md:496-525`, sections 6.1-6.3). One draw per evaluation, shared by every stratum and gate of it:
- *Cells:* the distinct (`instance_id`, `namespace`, `draw`) of every line of the table's `loops.jsonl` (every
  evaluated loop, with or without an edit), sorted by `instance_id` as text, then `namespace` as text, then `draw` as
  an integer **[from the original's code: the sort]**. A cell's cluster is its `instance_id`. A loop line without an
  integer `draw` refuses (every evaluated loop here has one).
- *Multiplicities:* `docs/g3-interface.md` section 6.2 on the cells in that order, with B replicates and the generator
  of section 6.1 with parts (`"bootstrap"`, `<seed namespace>`, `"joint"`): instances grouped in order of first
  appearance; for each replicate in turn, when there is more than one instance draw `G.integers(0, I, I)` (one call,
  default dtype) and take the groups in that drawn order, then for each drawn group of size u draw
  `G.integers(0, u, u)` and add 1 to each drawn cell (repeats add). Row b of the (B, cells) matrix W is replicate b.
- *Edit weights:* in replicate b every edit's weight is W[b, its loop's cell]. Every stratum and gate of the
  evaluation uses the same W (a contrast within a stratum is paired; strata share the resample).
- *Replicate quantities:* every quantity of D5 and D6 recomputed with those weights, the target m included.
  A replicate in which a quantity's denominator is not above 0 gives NaN for it.
- GS and GW have the same cells (the same evaluated loops) and the same seed string, so the same W. The three NG
  tables each have their own cells under the `scm` parts, so their W differ from GS's.

**D8. Intervals** (`PREREG.md:814`, `:1123`; `results/decisions.md:10483`). For a quantity with replicates x_1 … x_B:
keep only the finite values (NaN, undefined, replicates are left out and counted) **[from the original's code; the
evaluator's printed setting notes state it as "the evaluator's own descriptive intervals leave such replicates out
and count them"]**; with q = (1 − ci)/2 computed in float64 at ci = 0.95, the low end is `numpy.quantile(kept, q)`
and the high end `numpy.quantile(kept, 1 − q)`, numpy's default method (linear) **[from the original's code: the
quantile call]**; both null when nothing is kept. These are descriptive intervals: no p-value, no "against" rule.

**D9. OS: the Occam B sweep** (`PREREG.md:1012`, `:1041`, `:1159`; `results/decisions.md:10477`, `:10529`,
`:10731`). The sweep's rows are GS's `pooled` stratum entries of the four gates `fresh_agent_recovery` (B = 0),
`occam_B16`, `occam_B32`, `occam_B64`, copied without change: per gate its `matched_dfpr` point (D5), its interval
ends (D8; the copy names them `matched_dfpr_ci_lo` and `matched_dfpr_ci_hi`) and its edit count `n_edits` (D4, gate).
Each gate is on its own edits; B = 16 and 64 are on the Occam subsample, B = 0 and 32 on the loop sample.

**D10. FIG4: Kendall τ-b per stratum** (`PREREG.md:188-190`, `:1528`; `docs/prereg-freeze-list.md:104`, row 8;
`results/decisions.md:10478`, `:10644`). τ's six gates in this order: `effect_size_k1`, `split_validation`,
`thresholdout`, `reuse_sign`, `bonferroni_mcnemar`, `llm_judge`. In stratum `n=200`, and separately in `n=2000`:
x = the six GS `matched_dfpr` points (D5, table `scm`), y = the six GR points (table `real`), each rounded with
`numpy.round(v, 12)` (B4, `PREREG.md:1528`; `docs/g3-interface.md:589-594`); τ-b =
`scipy.stats.kendalltau(x, y, variant="b").statistic`. If any of the twelve points is undefined, refuse in an
official run (the original cannot form the vectors) and write `not_computed` in a try. A τ-b with no value (a ranking
all tied) is written as null with a note.

**D11. CG: the climb-type ranking statistic** (`PREREG.md:764`, `:1159`, `:296-298`, `:1081-1082`, `:1528`;
`docs/prereg-freeze-list.md:89`, row 48).
- *Climb strata* (section 3.2): `two_step` and `one_step`, each a set of instance ids. Every `instance_id` of the
  `scm` table (rows and `loops.jsonl`) must be in one of them, else refuse.
- *Climb n-strata:* for climb stratum c and n-stratum t ∈ {`n=200`, `n=2000`}: the `scm` rows with that n whose
  `instance_id` is in c. On those rows, D3 and D5 exactly as in a stratum: resolved rows only, the gate's edits, the
  target m recomputed there (the matched share is that subset's own reference acceptance share).
- *Rank statistic* of gate g in c: with p_200 and p_2000 its unrounded `matched_dfpr` points (D5) in c's two
  n-strata, the value is `numpy.round((p_200 + p_2000) / 2, 12)` (the plain two-term mean in float64, then B4's
  rounding, which `PREREG.md:1528` places "after the mean over the two strata"; the rank statistic is
  `PREREG.md:1081`'s "unweighted mean of its point estimates in the single-n strata `n=200` and `n=2000`"). Null when
  either point is undefined or the gate has no edit there.
- The original also built intervals for these readings on GS's joint draw over all instances; no token here needs
  them (C93's tokens are points), so they are not computed.

**D12. NG: the non-grid readings** (`PREREG.md:803`, `:1048`, `:1159`; `results/decisions.md:10744-10750`). Each
`nongrid-*` table carries the score-only gates only (no stored results). Strata (D2), points (D5), joint draw (D7)
with parts (`"bootstrap"`, `"scm"`, `"joint"`) on that table's own cells, B = 2000, intervals (D8), exactly as for GS.
The reference is `effect_size_k1`; the gate read is `split_validation`.

**D13. Undefined and absent.** Undefined points are null in `values` with a note; a token whose inputs are absent
(a table not given, a gate absent) is `not_computed` in a try and a refusal in an official run (D3).

## 5. Tokens

Every id of `docs/rederive/tokens/gates.json`, once. "Q(T, s, g)" names quantity Q of gate g in stratum s of
evaluation T (D0, D5); "lo"/"hi" are D8's ends of Q's replicates (D7). Classes: E exact; B resampling (rule E when the
seed scheme of section 6 is reproduced, as expected).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| C43.instances | distinct instances with a resolved edit, SCM pooled n ≥ 2,000 stratum | D4 `n_instances`, GS, `n>=2000` | int | E | the paper's instance-count wording limit |
| C47.auc | reference gate's AUC at n = 200 (SCM) | D5 `auc`(GS, `n=200`, `effect_size_k1`) | fixed:3 | E | |
| C47.auc_hi | its 95% interval, upper | D8 hi of the same | fixed:3 | B | |
| C47.auc_lo | its 95% interval, lower | D8 lo of the same | fixed:3 | B | |
| C47.fpr | reference gate's FPR at matched acceptance, n = 200 | D5 `matched_fpr`(GS, `n=200`, `effect_size_k1`) | fixed:3 | E | |
| C47.fpr_hi | its 95% interval, upper | D8 hi | fixed:3 | B | |
| C47.fpr_lo | its 95% interval, lower | D8 lo | fixed:3 | B | |
| C47.share | matched acceptance share at n = 200 | D5 `matched_rate`(GS, `n=200`, `effect_size_k1`) | fixed:3 | E | the reference's own acceptance share |
| C48.bmcn | Bonferroni (McNemar) FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `bonferroni_mcnemar`) | fixed:3 | E | |
| C48.bmcn_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.bmcn_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.far | fresh-agent recovery (Occam B = 0) FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `fresh_agent_recovery`) | fixed:3 | E | subset gate (loop sample) |
| C48.far_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.far_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.fseed | fresh-seed replay FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `fresh_seed`) | fixed:3 | E | subset gate |
| C48.fseed_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.fseed_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.judge | LLM judge FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `llm_judge`) | fixed:3 | E | |
| C48.judge_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.judge_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.occam | Occam B = 32 FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `occam_B32`) | fixed:3 | E | subset gate |
| C48.occam_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.occam_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.rsign | REUSE (sign route) FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `reuse_sign`) | fixed:3 | E | |
| C48.rsign_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.rsign_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.split | split-validation FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `split_validation`) | fixed:3 | E | |
| C48.split_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.split_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.subset_edits | edits the sampled gates carry at n = 200 (SCM) | D4 gate `n_edits`(GS, `n=200`, `fresh_seed`) | int_commas | E | read at `fresh_seed`; note the other three sampled gates' counts (section 8) |
| C48.tcv | training-CV FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `train_cv`) | fixed:3 | E | subset gate |
| C48.tcv_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.tcv_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C48.tout | Thresholdout FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GS, `n=200`, `thresholdout`) | fixed:3 | E | |
| C48.tout_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C48.tout_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.bmcn | Bonferroni (McNemar) FPR minus the reference's, pooled n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `bonferroni_mcnemar`) | fixed:3 | E | |
| C49.bmcn_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.bmcn_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.far | fresh-agent recovery, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `fresh_agent_recovery`) | fixed:3 | E | subset gate |
| C49.far_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.far_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.fseed | fresh-seed replay, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `fresh_seed`) | fixed:3 | E | subset gate |
| C49.fseed_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.fseed_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.judge | LLM judge, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `llm_judge`) | fixed:3 | E | |
| C49.judge_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.judge_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.occam | Occam B = 32, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `occam_B32`) | fixed:3 | E | subset gate |
| C49.occam_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.occam_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.rsign | REUSE (sign route), n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `reuse_sign`) | fixed:3 | E | |
| C49.rsign_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.rsign_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.split | split-validation, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `split_validation`) | fixed:3 | E | |
| C49.split_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.split_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.tcv | training CV, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `train_cv`) | fixed:3 | E | subset gate |
| C49.tcv_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.tcv_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C49.tout | Thresholdout, n ≥ 2,000 | D5 `matched_dfpr`(GS, `n>=2000`, `thresholdout`) | fixed:3 | E | |
| C49.tout_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C49.tout_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C50.d_n200 | AUC of Occam B = 32 minus fresh-seed replay's, on the edits both carry, n = 200 | D6 `auc_diff`(GS, `n=200`) | fixed:3 | E | |
| C50.d_n2000p | the same, pooled n ≥ 2,000 | D6 `auc_diff`(GS, `n>=2000`) | fixed:3 | E | |
| C50.d_n2000p_hi | 95% interval, upper | D8 hi of D6's replicate differences (GS, `n>=2000`) | fixed:3 | B | |
| C50.d_n2000p_lo | 95% interval, lower | D8 lo, same | fixed:3 | B | |
| C50.d_n200_hi | 95% interval, upper | D8 hi of D6's replicate differences (GS, `n=200`) | fixed:3 | B | |
| C50.d_n200_lo | 95% interval, lower | D8 lo, same | fixed:3 | B | |
| C51.share_n200 | share of accepted (resolved) edits with ΔT > δ, n = 200 | D4 `positive_share`(GS, `n=200`) | fixed:3 | E | |
| C51.share_n2000p | the same, pooled n ≥ 2,000 | D4 `positive_share`(GS, `n>=2000`) | fixed:3 | E | |
| C52.bmcn_all | Bonferroni (McNemar) at n = 200 on the accepted edit set (comparison value for the would-accept set) | as C48.bmcn | fixed:3 | E | the same computed value as C48.bmcn |
| C52.split_all | split-validation at n = 200 on the accepted edit set | as C48.split | fixed:3 | E | the same computed value as C48.split |
| C57.far | fresh-agent recovery's extra dollars per decision, n = 200 | D5 extra dollars (GS, `n=200`, `fresh_agent_recovery`) | usd:4 | E | stored costs, not redone (section 7) |
| C57.judge | LLM judge's extra dollars per decision, n = 200 | D5 extra dollars (GS, `n=200`, `llm_judge`) | usd:4 | E | |
| C57.occam | Occam B = 32's extra dollars per decision, n = 200 | D5 extra dollars (GS, `n=200`, `occam_B32`) | usd:4 | E | |
| T6.auc.n200.bonferroni_mcnemar | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `bonferroni_mcnemar`) | fixed:3 | E | Table 6 |
| T6.auc.n200.fresh_agent_recovery | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `fresh_agent_recovery`) | fixed:3 | E | on its own edits |
| T6.auc.n200.fresh_seed | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `fresh_seed`) | fixed:3 | E | on its own edits |
| T6.auc.n200.llm_judge | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `llm_judge`) | fixed:3 | E | |
| T6.auc.n200.occam_B32 | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `occam_B32`) | fixed:3 | E | on its own edits (not the pair set) |
| T6.auc.n200.reuse_sign | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `reuse_sign`) | fixed:3 | E | |
| T6.auc.n200.split_validation | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `split_validation`) | fixed:3 | E | |
| T6.auc.n200.thresholdout | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `thresholdout`) | fixed:3 | E | |
| T6.auc.n200.train_cv | gate AUC, n = 200 | D5 `auc`(GS, `n=200`, `train_cv`) | fixed:3 | E | on its own edits |
| T6.auc.n2000p.bonferroni_mcnemar | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `bonferroni_mcnemar`) | fixed:3 | E | |
| T6.auc.n2000p.effect_size_k1 | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `effect_size_k1`) | fixed:3 | E | the reference |
| T6.auc.n2000p.fresh_agent_recovery | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `fresh_agent_recovery`) | fixed:3 | E | |
| T6.auc.n2000p.fresh_seed | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `fresh_seed`) | fixed:3 | E | |
| T6.auc.n2000p.llm_judge | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `llm_judge`) | fixed:3 | E | |
| T6.auc.n2000p.occam_B32 | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `occam_B32`) | fixed:3 | E | |
| T6.auc.n2000p.reuse_sign | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `reuse_sign`) | fixed:3 | E | |
| T6.auc.n2000p.split_validation | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `split_validation`) | fixed:3 | E | |
| T6.auc.n2000p.thresholdout | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `thresholdout`) | fixed:3 | E | |
| T6.auc.n2000p.train_cv | gate AUC, pooled n ≥ 2,000 | D5 `auc`(GS, `n>=2000`, `train_cv`) | fixed:3 | E | |
| T6.ref_fpr_n2000p | reference gate's FPR at matched acceptance, pooled n ≥ 2,000 | D5 `matched_fpr`(GS, `n>=2000`, `effect_size_k1`) | fixed:3 | E | |
| T6.ref_fpr_n2000p_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| T6.ref_fpr_n2000p_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| T6.ref_share_n2000p | matched acceptance share, pooled n ≥ 2,000 | D5 `matched_rate`(GS, `n>=2000`, `effect_size_k1`) | fixed:3 | E | |
| C52.bmcn | Bonferroni (McNemar) FPR minus the reference's, n = 200, would-accept edit set | D5 `matched_dfpr`(GW, `n=200`, `bonferroni_mcnemar`) | fixed:3 | E | sensitivity edit set (`PREREG.md:838`) |
| C52.split | split-validation, n = 200, would-accept edit set | D5 `matched_dfpr`(GW, `n=200`, `split_validation`) | fixed:3 | E | |
| C52.split_hi | 95% interval, upper | D8 hi (GW's W, D7) | fixed:3 | B | |
| C52.split_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C53.b0 | Occam sweep B = 0 (fresh-agent recovery), pooled, FPR minus the reference's | D9: D5 `matched_dfpr`(GS, `pooled`, `fresh_agent_recovery`) | fixed:3 | E | exploratory sweep |
| C53.b0_edits | its edits | D9: D4 gate `n_edits`(GS, `pooled`, `fresh_agent_recovery`) | int_commas | E | |
| C53.b0_hi | 95% interval, upper | D9: D8 hi | fixed:3 | B | |
| C53.b0_lo | 95% interval, lower | D9: D8 lo | fixed:3 | B | |
| C53.b16 | Occam B = 16, pooled | D9: D5 `matched_dfpr`(GS, `pooled`, `occam_B16`) | fixed:3 | E | Occam subsample only |
| C53.b16_edits | its edits | D9: D4 gate `n_edits`(GS, `pooled`, `occam_B16`) | int_commas | E | |
| C53.b16_hi | 95% interval, upper | D9: D8 hi | fixed:3 | B | |
| C53.b16_lo | 95% interval, lower | D9: D8 lo | fixed:3 | B | |
| C53.b32 | Occam B = 32, pooled | D9: D5 `matched_dfpr`(GS, `pooled`, `occam_B32`) | fixed:3 | E | |
| C53.b32_edits | its edits | D9: D4 gate `n_edits`(GS, `pooled`, `occam_B32`) | int_commas | E | |
| C53.b32_hi | 95% interval, upper | D9: D8 hi | fixed:3 | B | |
| C53.b32_lo | 95% interval, lower | D9: D8 lo | fixed:3 | B | |
| C53.b64 | Occam B = 64, pooled | D9: D5 `matched_dfpr`(GS, `pooled`, `occam_B64`) | fixed:3 | E | Occam subsample only |
| C53.b64_edits | its edits | D9: D4 gate `n_edits`(GS, `pooled`, `occam_B64`) | int_commas | E | |
| C53.b64_hi | 95% interval, upper | D9: D8 hi | fixed:3 | B | |
| C53.b64_lo | 95% interval, lower | D9: D8 lo | fixed:3 | B | |
| C66.tau_n200 | Kendall τ-b between SCM and real `matched_dfpr` of τ's six gates, n = 200 | D10, stratum `n=200` | fixed:4 | E | points only, after B4's rounding |
| C66.tau_n2000 | the same, n = 2,000 | D10, stratum `n=2000` | fixed:4 | E | |
| C72.bmcn | real data: Bonferroni (McNemar) FPR minus the reference's, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `bonferroni_mcnemar`) | fixed:3 | E | real seed string (D7) |
| C72.bmcn_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.bmcn_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.far | real: fresh-agent recovery, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `fresh_agent_recovery`) | fixed:3 | E | subset gate |
| C72.far_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.far_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.fseed | real: fresh-seed replay, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `fresh_seed`) | fixed:3 | E | subset gate |
| C72.fseed_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.fseed_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.judge | real: LLM judge, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `llm_judge`) | fixed:3 | E | |
| C72.judge_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.judge_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.occam | real: Occam B = 32, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `occam_B32`) | fixed:3 | E | subset gate |
| C72.occam_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.occam_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.rsign | real: REUSE (sign route), n = 200 | D5 `matched_dfpr`(GR, `n=200`, `reuse_sign`) | fixed:3 | E | |
| C72.rsign_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.rsign_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.split | real: split-validation, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `split_validation`) | fixed:3 | E | |
| C72.split_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.split_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.subset_edits | real: edits the sampled gates carry at n = 200 | D4 gate `n_edits`(GR, `n=200`, `fresh_seed`) | int_commas | E | read at `fresh_seed`; note the other sampled gates' counts |
| C72.tcv | real: training CV, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `train_cv`) | fixed:3 | E | subset gate |
| C72.tcv_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.tcv_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C72.tout | real: Thresholdout, n = 200 | D5 `matched_dfpr`(GR, `n=200`, `thresholdout`) | fixed:3 | E | |
| C72.tout_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C72.tout_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C73.n200 | real: share of accepted (resolved) edits with ΔT > δ, n = 200 | D4 `positive_share`(GR, `n=200`) | fixed:3 | E | |
| C73.n2000 | the same, n = 2,000 | D4 `positive_share`(GR, `n=2000`) | fixed:3 | E | |
| C73.pooled | the same, pooled over n | D4 `positive_share`(GR, `pooled`) | fixed:3 | E | |
| C74.auc_diff | real: AUC of Occam B = 32 minus fresh-seed replay's on the edits both carry, pooled | D6 `auc_diff`(GR, `pooled`) | fixed:3 | E | |
| C74.auc_diff_hi | 95% interval, upper | D8 hi of D6's replicate differences (GR, `pooled`) | fixed:3 | B | |
| C74.auc_diff_lo | 95% interval, lower | D8 lo, same | fixed:3 | B | |
| C74.far | real: fresh-agent recovery, pooled, FPR minus the reference's | D5 `matched_dfpr`(GR, `pooled`, `fresh_agent_recovery`) | fixed:3 | E | |
| C74.far_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C74.far_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C74.fseed | real: fresh-seed replay, pooled | D5 `matched_dfpr`(GR, `pooled`, `fresh_seed`) | fixed:3 | E | |
| C74.fseed_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C74.fseed_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C74.occam | real: Occam B = 32, pooled | D5 `matched_dfpr`(GR, `pooled`, `occam_B32`) | fixed:3 | E | |
| C74.occam_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C74.occam_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| C74.tcv | real: training CV, pooled | D5 `matched_dfpr`(GR, `pooled`, `train_cv`) | fixed:3 | E | |
| C74.tcv_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| C74.tcv_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| R27.edits_n200 | real: edits in the n = 200 stratum | D4 stratum `n_edits`(GR, `n=200`) | int_commas | E | counts unresolved rows too (D4) |
| R27.ref_fpr_n200 | real: reference gate's FPR at matched acceptance, n = 200 | D5 `matched_fpr`(GR, `n=200`, `effect_size_k1`) | fixed:3 | E | |
| R27.ref_fpr_n200_hi | 95% interval, upper | D8 hi | fixed:3 | B | |
| R27.ref_fpr_n200_lo | 95% interval, lower | D8 lo | fixed:3 | B | |
| R27.ref_share_n200 | real: matched acceptance share, n = 200 | D5 `matched_rate`(GR, `n=200`, `effect_size_k1`) | fixed:3 | E | |
| C93.one_cv | one-step climb stratum: training CV's rank statistic (mean of its n = 200 and n = 2,000 `matched_dfpr`) | D11, c = `one_step`, g = `train_cv` | fixed:6 | E | exploratory; points only |
| C93.one_fresh | one-step: fresh-seed replay's rank statistic | D11, c = `one_step`, g = `fresh_seed` | fixed:6 | E | |
| C93.two_cv | two-step: training CV's rank statistic | D11, c = `two_step`, g = `train_cv` | fixed:6 | E | |
| C93.two_fresh | two-step: fresh-seed replay's rank statistic | D11, c = `two_step`, g = `fresh_seed` | fixed:6 | E | |
| C94.d2 | D2 disclosure loops: split-validation FPR minus the reference's, n = 2,000 | D12: D5 `matched_dfpr`(NG-d2, `n=2000`, `split_validation`) | signed:3 | E | exploratory |
| C94.d2_hi | 95% interval, upper | D12: D8 hi | fixed:3 | B | |
| C94.d2_lo | 95% interval, lower | D12: D8 lo | fixed:3 | B | |
| C94.glm_n200 | GLM-5.3 loops: split-validation, n = 200 | D12: D5 `matched_dfpr`(NG-glm, `n=200`, `split_validation`) | signed:3 | E | exploratory |
| C94.glm_n200_hi | 95% interval, upper | D12: D8 hi | fixed:3 | B | |
| C94.glm_n200_lo | 95% interval, lower | D12: D8 lo | fixed:3 | B | |
| C94.glm_pooled | GLM-5.3 loops: split-validation, pooled | D12: D5 `matched_dfpr`(NG-glm, `pooled`, `split_validation`) | signed:3 | E | |
| C94.glm_pooled_hi | 95% interval, upper | D12: D8 hi | fixed:3 | B | |
| C94.glm_pooled_lo | 95% interval, lower | D12: D8 lo | fixed:3 | B | |
| C94.k300 | K = 300 loops: split-validation, pooled | D12: D5 `matched_dfpr`(NG-k300, `pooled`, `split_validation`) | signed:3 | E | exploratory; edits run to K = 300 |
| C94.k300_hi | 95% interval, upper | D12: D8 hi | fixed:3 | B | |
| C94.k300_lo | 95% interval, lower | D12: D8 lo | fixed:3 | B | |

## 6. Resampling and seeds

- **Unit and strata.** Two-stage cluster bootstrap (`PREREG.md:814-817`, `:1123`): clusters are instances (datasets
  on real data); units within a drawn instance are the (`instance_id`, `namespace`, `draw`) cells of every evaluated
  loop of the table (D7). Every edit takes its loop's cell multiplicity; one draw serves every stratum and gate of an
  evaluation.
- **B.** 2,000 for every evaluation here (GS, GW, GR, the three NG; each run's meta `settings.bootstrap`). CG's tokens
  need no replicates.
- **Seed parts** (`docs/g3-interface.md:496-503`, section 6.1; `PREREG.md:820`): generator
  `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32("bootstrap"), crc32(<ns>), crc32("joint")]))`,
  crc32 being `zlib.crc32` of the UTF-8 text; `<ns>` = `scm` for GS, GW and the three NG tables, `real` for GR. Seed
  strings `20261016/bootstrap/scm/joint` and `20261016/bootstrap/real/joint`. A fresh generator per evaluation (per
  table), used only for that table's W.
- **Draw order:** `docs/g3-interface.md` section 6.2, on the cells sorted as D7 says.
- **Interval method:** D8 (percentile, numpy default linear quantile at q = (1 − 0.95)/2 and 1 − q, finite replicates
  only).
- **Undefined replicates:** NaN, left out of the interval and counted; the count goes in the token's note (D8).
- **Exact reproduction.** The written scheme determines W exactly at the locked numpy (the original runs recorded
  numpy 2.5.3, scipy 1.18.1, Python 3.12.15; the program records its versions), and D5's quantities are exact sums of
  integers, so the replicates, and the interval ends, are expected to equal the original's: B-class tokens are then
  judged by rule E. If W cannot be reproduced (e.g. a numpy whose `Generator.integers` differs), the program still
  uses the written parts with B = 2,000, and the comparator applies rule B's tolerances.
- **Optional array-level check** (`--exports`, section 8): the program's replicate arrays in the original export's
  key form, so the main session can compare them with the 285H's `results/raw/gates-eval/m4-eval-scm-all-20261129/`
  and `m4-eval-real-all-20261129/` exports without the writer opening them.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The edit table: edit set, labels, resolved flags, every score-only gate's score and decision, the stored gates' join | the shared first stage | `DIR_E/<table>/edits.jsonl`, `loops.jsonl`, `table.json` (`docs/rederive/edits.md`) |
| The sandbox fits behind every attempt's per-row losses | model and sandbox runs | the attempts' `arrays.npz` and the records' `dV`, `sd_dV`, through the edit table |
| The exact labels (T on private rows, δ) | oracle scoring on private rows | the records' `label`, `label_status`, `dT_ll`, through the edit table |
| Fresh-seed replay and training 5-fold CV | sandbox runs | the `fresh_seed` and `train_cv` rows of the replay and CV `results.jsonl` (section 3.3) |
| The LLM judge's verdicts and their dollars | LLM calls | the judge's `results.jsonl` (`score`, `accept`, `extra_usd`) |
| Occam's descriptions, reproductions and runs, B = 0, 16, 32, 64, and their dollars | LLM calls and sandbox runs | Occam's `results.jsonl` (`fresh_agent_recovery`, `occam_B16`, `occam_B32`, `occam_B64` rows) |
| The climb types of the instances | admission fits (M0) | the admission record's `measured_climb` and the cards' `meta.admission.measured_climb` |

## 8. The program's contract

Module `analysis/rederive/gates.py`, run as

```
uv run python -m analysis.rederive.gates --out DIR [--raw-root results/raw/loops] [--edits-out DIR_E]
    [--admission results/admission/admission-20261002/meta.json] [--instances-dir instances] [--B 2000]
    [--exports] [--try] [--table-map TABLE=OTHER ...]
```

- `--raw-root`: accepted for the common interface and recorded in meta.json; this program reads no raw loop record
  itself (every row input comes through the edit table).
- `--edits-out`: section 3.1; default the folder `edits` beside DIR.
- `--B`: default 2000; an official run refuses any other value.
- `--try`: N100 tries. Allows records-only tables (gates in `not_computed` read as absent), tables or stored files
  missing (`not_read`), other B, and `--table-map` (e.g. `scm=try-pilot-luna-20261010`, reading another
  edit-program table in place of a table of section 3.1 for a format test; the seed parts stay those D0 gives the
  replaced table). Tokens whose inputs are absent go to `not_computed` with the reason. meta.json records `"try": true`; a try is never
  compared as official.
- Official run (no `--try`): refuses when a table of section 3.1 is missing, has a non-empty `not_computed` or
  `not_read`, or lists stored files other than section 3.3's; when a needed gate is absent from a stratum (D3); on any
  check of sections 3.1-3.2 or D4.
- **`DIR/values.json`**: `{"unit": "gates", "values": {<token id>: <unrounded number or null>}, "notes": {<token id>:
  <text>}, "not_computed": {<token id>: <reason>}}`, every token id of `docs/rederive/tokens/gates.json` in exactly one
  of `values` and `not_computed`. Integers as JSON integers; floats as Python's `repr` (exact round trip); never NaN or
  infinity (undefined is null with a note). Notes: for each B-class token, the count of undefined replicates left out;
  for C48.subset_edits and C72.subset_edits, the `n_edits` of `train_cv`, `fresh_agent_recovery` and `occam_B32` in
  the same stratum; for C66.*, the twelve rounded points used are **not** written (they are other tokens' values) but
  whether all were defined; for C93.*, both unrounded per-stratum points are not written either, only whether both
  were defined.
- **`DIR/meta.json`**: git commit and dirty flag; the command; the inputs read, each with its path (relative to the
  repository root) and sha256 (every `edits.jsonl`, `loops.jsonl`, `table.json`, `DIR_E/meta.json`, the admission
  record, the cards read); the edit program's git commit from `DIR_E/meta.json`; per table the seed string, B and the
  number of cells; the check results (stored-file pins matched; `scm` table edit-set sha256 against the pin of
  section 3.3; D4 cross-checks passed; climb strata from the admission record equal the cards'); `try`; numpy, scipy
  and Python versions; start and end UTC; CPU seconds.
- **`DIR/exports/`** (only with `--exports`): per table `<table>.npz` with one float64 array of length B per key
  `"<stratum>/<gate>/<metric>"` for metric in `matched_rate`, `matched_fpr`, `matched_fpr_ref`, `matched_dfpr`, `auc`,
  and `"<stratum>/occam_B32&fresh_seed/<gate>/auc"` for the pair (NaN where undefined), and `<table>.json` with the
  seed string, B and the cells in order. For the main session's array check only; the program never reads them back.
- **Console:** only fixed lines: the number of tables read, of token values written and of tokens not computed, and
  for each file written `wrote <path>` and `sha256 <hex> <path>`. Never a token value, an edit count, a share, an
  interval end, an AUC or a rank. A refusal prints one line `refused: <reason>` on stderr (naming no value or edit
  count) and exits with code 2, writing nothing.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It may use numpy and scipy, and import from `harness/` and
  `bottomless/` (not `harness.runner` or `harness.gated`, which import `gates/`), and from `analysis/rederive/`.

## 9. Off limits for the writer

- The producing scripts and every module they import from `analysis/`, `gates/`, `controls/`, `anchor/`, `real/`:
  `gates/evaluate.py` and all of `gates/` (`__init__.py`, `common.py`, `scores.py`, `replay.py`, `occam.py`,
  `judge.py`, `paid.py`, `prereg.py`, `prompts.py`, `unfrozen.py`); `analysis/gate_figures.py`, `analysis/m4_climb.py`,
  `analysis/m4_nongrid_gates.py`; their imports `analysis/post_freeze.py`, `analysis/g3_runner.py`,
  `analysis/g3_b6.py`, `analysis/g3_rederive.py`, `analysis/b1_check.py`, `analysis/m3_instances.py`,
  `analysis/inference.py`, `analysis/mixed_model.py`, `analysis/loop_summary.py`, `analysis/loop_replay.py`,
  `analysis/online_fpr.py`; and everything else under `analysis/` but `analysis/rederive/`; `controls/`, `anchor/`,
  `real/`; `tests/` (no replay is used here).
- The target result folders: `results/gates/`, `results/gate-tables/`, `results/gate-figures/`, `results/m4-climb/`,
  `results/m4-nongrid-gates/`, `results/g3/`, and the evaluator exports `results/raw/gates-eval/*/replicates.*`
  (the program reads none of them).
- `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.
- The writer may read: this sheet; `PREREG.md`; `PLAN.md`; `docs/` (in particular `docs/rederive/edits.md`,
  `docs/g3-interface.md` sections 6.1-6.3 and 6.9, `docs/prereg-freeze-list.md`, `docs/prereg-open-items-2.md`);
  `results/decisions.md:10468-10530`, `:10640-10755` and `:12042` to the end; `harness/`,
  `bottomless/`, `instances/`, `harness/configs/`. Its scripts may read the edit program's outputs and the admission
  record, printing only counts of files, tables and tokens, field names, paths and sha256s.

## 10. Open points

1. **The descriptive intervals drop undefined replicates.** D8 follows the original (finite replicates only, counted),
   which its printed setting notes state; `PREREG.md:814` says only "the evaluator's own 95% percentile intervals".
   This is the original's choice; a match confirms only that the program computes the same thing.
2. **Last-bit differences in scores.** D5's ordering uses exact equality of scores. If the edit program's score-only
   gate scores differ from the original's in the last bit (e.g. a mean summed in another order), a tie group could
   split or merge and change a matched FPR beyond rule E's rounding clause. Exact ties between edits normally come from
   identical per-row arrays, which any deterministic computation keeps tied. If a matched-acceptance miss appears,
   check the tie groups at the threshold first.
3. **The would-accept evaluation shares GS's W** (same cells, same seed); the NG readings reuse the `scm` string with
   their own cells, as their originals disclose. Neither is an approved-text choice beyond `results/decisions.md:10750`.
4. **C52.bmcn_all and C52.split_all** are the same quantities as C48.bmcn and C48.split; the program computes them once
   and writes both ids.
5. **FIG4 depends on twelve points** of GS and GR; a miss in C66 should be read together with any miss in those points
   (which this group does not print as tokens beyond C48/C49/C72; the n = 2,000 single-stratum points have no token of
   their own here).
6. **The subset edit counts** (C48.subset_edits, C72.subset_edits) are read at `fresh_seed`, as the token notes say;
   if the four sampled gates' counts differ in a stratum, the paper's single wording value is `fresh_seed`'s. The notes
   record the others.
7. **Code versions.** The SCM runs used `gates/evaluate.py` sha256 `fa248ae4…` and the real and NG runs `a29db78f…`;
   the sheet author checked with `git diff` that the second-stage code this sheet restates (weighted AUC, matched
   acceptance, the cells and the multiplicities, the interval, the stratum and gate entries, the strata) is the same in
   both. A miss investigator should still confirm this before blaming either program.
8. **N100 try as an early check** (section 2): whether the main session runs the comparator on a records-only try's
   SCM tokens before the 285H window is its choice; those values are not official.
9. **Climb strata source.** The original read the admission record; the cards carry the same field. The program checks
   both agree; if they did not, the admission record (the original's input) would decide, and the main session should
   be told.
