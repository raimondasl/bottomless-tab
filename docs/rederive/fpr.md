# Sheet `fpr`: R23's false-promotion rate per n (C17, C70) and comment 94's gain split (C100)

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/fpr.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field names,
paths, settings, seed strings and file pins.

Pointers of the form `PREREG.md:NNN`, `results/decisions.md:NNN` and `docs/...` are to approved texts the writer may
read. Of `results/decisions.md` the writer reads only the lines this sheet names (section 9). "**[from the original's
code]**" marks a choice that no approved text settles and that this sheet restates from the original programs
(`analysis/m4_fpr_slow.py` and `analysis/m4_gain_split.py`, which the writer never opens). On such a point a match
shows only that the original computes what its own choice says.

## 1. What it re-derives

Two descriptive readings of the luna F1 grid (`m2-f1-grid`: arm F1, disclosure D1, K = 100, proposer `luna-flex`,
namespace `main`), each at n = 200, 2,000 and 20,000, both up to each loop's read at K = 100:
- **R23 (tokens C17, C70):** E4, greedy's false-promotion rate: the share of the accepted edits, pooled over the loops,
  whose full-set ΔT ≤ δ, with the counts of resolved accepted edits and of false ones, and the rate's 95% two-stage
  cluster-bootstrap interval. It is the statistic of H2's "falls only slowly with n"; it is described, never tested.
- **The gain split (tokens C100; exploratory):** on the same loops and edits, the share of the accepted edits' summed
  true gain (in SU) carried by the truly improving edits, with its interval, the count of truly improving edits, and
  each class's mean true gain per edit.

## 2. Where it runs

**Official machine: the N100**, as the plan's table says (`results/decisions.md:12070`). Reasons:
- Every raw record this unit needs is there: the grid's `spec.json`, `loop.json` and `proposals.jsonl` for every loop.
  These are the very files the original gain split read on the N100 (its `meta.json` pins their digest, section 3.4),
  and the committed `loops.jsonl` the original R23 read was built from them.
- No field this unit reads depends on `arrays.npz` or on a ledger, the two things only the 285H holds.

The unit's per-loop and per-edit inputs come from the two shared first-stage programs, run **on the N100 into the same
re-derivation run folder** before this program (section 8):
- the loop reader (`docs/rederive/loops.md`), run with `--runs m2-f1-grid`, which writes the view
  `views/m2-f1-grid.jsonl`;
- the edit table (`docs/rederive/edits.md`), run with `--table scm --records-only --read-k 100`. Records-only mode nulls
  only the array-derived columns and five score-only gates (edits sheet section 8); this unit reads none of them.

Both sheets name the 285H as their own official machine. Using their N100 output here is open point 1.

**What the N100 holds** (`ls results/raw/loops/`):
- `m2-f1-grid/loops/<loop_id>/` for every grid loop, with `spec.json`, `loop.json`, `proposals.jsonl` and
  `attempts/a<4 digits>/train.py` (no `arrays.npz`). Loop ids have the form
  `main-pool-<3 digits>-d<draw>-n<n>-F1-D1-K100-luna-flex`. The run folder holds `loops/` only (no ledger).
- *Pilot loops with full attempts and `arrays.npz`* (format tests only; this unit reads no arrays):
  `pilot-luna-20261010`, `pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006`.
  Only `pilot-luna-20261010` is of this unit's setting (`F1/D1/K100/luna-flex`, data namespace `pilot`, loops at all
  three n). It is the natural try input (try mode, section 8). The other four have other proposer labels (and the
  dry run and shakedown other K), so the setting check refuses them, which tests the refusal path.
- Other folders under `results/raw/loops/` (`diag-*`, `draws`, `m2-strategy-tag*`, `m3-strategy-audit*`,
  `m3-real-greedy`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`) are not inputs.

## 3. Inputs and formats

### 3.1 The loop reader's view (`--loops-view`, default `<parent of DIR>/loops/views/m2-f1-grid.jsonl`)

One JSON object per line, the done loops of run `m2-f1-grid` (`docs/rederive/loops.md` sections 3.2, 5.1, 8). Before this
unit uses it, the main session's loop comparison (`docs/rederive/loops.md` section 5.3) must have found the fields
below equal to the committed `results/loops/m2-f1-grid/loops.jsonl` (sha256
`11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a`), the file the original R23 and gain split read.
This program never opens that committed file.

| Field | Type, units | Meaning |
|---|---|---|
| `run_id` | str | the run folder name (`m2-f1-grid`); with `loop_id`, the raw folder |
| `loop_id` | str | the loop (key) |
| `namespace`, `instance_id` | str | data namespace and SCM instance (`pool-NNN`) |
| `draw`, `n_val` | int | training draw; n, the validation rows |
| `arm`, `disclosure`, `proposer_label` | str | feedback arm, disclosure, proposer label |
| `K` | int | the loop's own budget |
| `done` | bool | the loop is done (truncated loops included) |
| `sigma0_ll` | float, nats | σ0 of the draw's starter (from `loop.json`) |
| `reads` | list of objects | one per read point; this unit uses the entry whose `K` is 100 |
| `reads[].K`, `.K_read` | int, int or null | the read point; the counting index read (null for an excluded truncated read) |
| `reads[].truncated` | bool | the read fell above the loop's reached index |
| `reads[].incumbent` | int or null | the incumbent's attempt index at the read |
| `reads[].n_accepted`, `.n_accepted_false`, `.n_accepted_unresolved` | int | E4's inputs (`docs/rederive/loops.md` section 4.11); absent or null when the incumbent is null |
| `reads[].E2`, `.E2_SU` | float, nats and SU | T_0 − T_K on the full private set, and that over SU; absent when T_K is unknown |

`proposer_kind` and `model_requested` may be recorded in `meta.json` (the proposers seen); nothing depends on them.
Absent and null are read alike (`docs/rederive/loops.md` section 4.18).

### 3.2 The edit table (`--edits-dir`, default `<parent of DIR>/edits/scm`)

Three files of the edit program's `scm` table (`docs/rederive/edits.md` sections 5.1-5.3, 8):
- **`edits.jsonl`**, one object per edit (an accepted valid attempt after index 0 of a done grid loop; edits sheet D1,
  D2). Fields used:

  | Field | Type, units | Meaning |
  |---|---|---|
  | `table` | str | must be `scm` |
  | `run`, `loop_id`, `a` | str, str, int | run, loop and attempt index; key (`loop_id`, `a`) |
  | `parent_a` | int | the edit's logged parent attempt |
  | `n`, `instance_id`, `namespace`, `draw` | int, str, str, int | the loop's design fields |
  | `accepted` | bool | the loop's own accept flag (true on every row of this table) |
  | `in_read_k` | bool | the attempt was made by the read at K = 100 (edits sheet D7) |
  | `label_status`, `resolved`, `label` | str or null, bool, bool or null | the logged label (edits sheet D4) |
  | `dT` | float or null, nats | the record's `dT_ll`: parent − child exact mean log loss on the label rows |
  | `dT_full` | float or null, nats | the full-set ΔT logged when a prefix-scored proposal was completed |
  | `delta` | float, nats | δ as logged |
  | `label_rows` | int | private rows the label used |

- **`loops.jsonl`**, one object per evaluated loop. Fields used: `loop_id` and `sigma0_ll` (float, nats, from
  `loop.json`).
- **`table.json`**. Fields used: `settings.read_k` (must be 100) and `settings`' input runs (must be `m2-f1-grid` only).

### 3.3 Raw loop records (`--raw-root`, default `results/raw/loops`)

For each kept loop (section 4.2), its folder `<raw-root>/<run_id>/loops/<loop_id>/`:
- `spec.json`, `loop.json`, `proposals.jsonl`: their bytes, for the digest pin (section 3.4);
- `proposals.jsonl`: the record whose `a` is 0 (index 0, the starter), field `T_rows` (int), the full private row count
  M of the loop. Neither first-stage output carries it, and check (c) of section 4.8 needs it. Read the file with
  `harness.records.read_jsonl` (complete lines in order; a torn last line is ignored), and take the record with `a` = 0.

### 3.4 Pins

| What | Pin | Recorded in |
|---|---|---|
| Raw records digest over the kept loops (form below) | `20e6e2cecf94a0341c168cb051214f2825d094d49a6209e547d586e9e5610ef8` | `results/m4-gain-split/m4-gain-split-20261204/meta.json` `raw_records.digest` |
| The committed `loops.jsonl` the originals read | `11bd3411b8d3b2154f114657af804060402c3552289995a89606944968ee905a` | both runs' `meta.json` `inputs` (checked by the loop comparison, not by this program) |

**The digest form** **[from the original's code]** (the meta's `digest_form` names it; the exact bytes are these):
1. Per kept loop, start a sha256 hash. For each name in the order `spec.json`, `loop.json`, `proposals.jsonl`, feed it
   the name's ASCII bytes, then one zero byte, then the 32-byte binary sha256 digest of that file's bytes. Its lowercase
   hex digest is the loop's hash.
2. Form one text line `<loop_id> <loop hash>` (one space) per kept loop, over all three n.
3. Sort the lines as strings, join them with LF, add one final LF, encode as UTF-8, and take the sha256 lowercase hex.

A mismatch does not stop the run. It is recorded in `meta.json`, and every C100 token gets the note "raw digest
mismatch". The digest covers exactly the kept loops of section 4.2 (left-out loops are not hashed).

### 3.5 How records link

- A loop is its `loop_id`, unique in the view (two lines with one id refuse). The view line, the edit table's
  `loops.jsonl` line, its `edits.jsonl` rows and its raw folder (`<run_id>/loops/<loop_id>`) are joined by `loop_id`.
- An edit is (`loop_id`, `a`); its parent is `parent_a` in the same loop.
- A cell is (`namespace`, `instance_id`, `draw`); the bootstrap cluster is `instance_id`.

## 4. Definitions

Approved texts:
- `PREREG.md:99` (H2: "The false-promotion rate falls only slowly with n"), `:124` (that statement is descriptive),
  `:701` (E4: FPR = P(ΔT ≤ δ | accepted)), `:703` (E6, the true share, pooled as a ratio), `:205-211` (SU and δ),
  `:224-227` (δ's SE term and the label 1[ΔT_ll > δ]), `:712-717` (descriptive summaries: percentile two-stage cluster
  bootstrap, 2,000 draws, fixed seed) and `:1098` (instances, then loops within instances).
- `results/decisions.md:5998`: R23's statistic (E4 at each n over that n's luna F1 loops, accepted edits up to the read
  at K = 100 pooled over the loops, full-set ΔT ≤ δ, the count beside it, the percentile interval of the two-stage
  cluster bootstrap at B = 2,000, seed 20261016, seed string `20261016/fpr-slow/n<n>`).
- `results/decisions.md:10707` (E4 as built: an unresolved accepted edit leaves the denominator, but a logged false
  label still counts in the numerator) and `:10725` (a line of another setting or namespace refuses the whole file).
- `results/decisions.md:11923` (the gain split's statistic) and `:11927` (its checks).
- `docs/g3-interface.md` sections 6.1-6.4 (`:494-540`): the generator, the two-stage multiplicities, the quantile.
- The shared sheets: `docs/rederive/loops.md` sections 4.8 and 4.11 (the read at K, the accepted-edit counts) and
  `docs/rederive/edits.md` D1, D4, D7 (the edit set, the label, the read flag).
- `harness/rules.py:354-358`: under F1's `full_scoring` `accepted_or_near_delta` an accepted edit is labelled on the
  full private set. `harness/loop.py:819-823`: a would-be-accepted proposal whose completion fails is a failed
  proposal, so an accepted edit is never left unresolved.

### 4.1 The settings

- Setting string of a line **[from the original's code, the form]**: `arm`, then `disclosure`, then `K<K>` (the line's
  own `K`), then `proposer_label`, joined by `/`. A field that is null is left out. The unit's setting is
  `F1/D1/K100/luna-flex`.
- Namespace `main`. n values: 200, 2,000, 20,000. The read: K = 100. B = 2,000. Seed 20261016.

### 4.2 Which loops (R23's selection; `results/decisions.md:5998`, `:10725`)

The whole view is checked first. **[from the original's code]** for the checks and their order. Each failure refuses
the whole run (no token is written):
1. every line has the fields `run_id`, `loop_id`, `namespace`, `instance_id`, `draw`, `n_val`, `arm`, `disclosure`, `K`,
   `proposer_label` and `done`, with `draw` and `n_val` integers (not booleans);
2. the set of setting strings over the lines is exactly {`F1/D1/K100/luna-flex`};
3. the set of namespaces is exactly {`main`};
4. every `n_val` is one of the three n values, and each of the three has at least one line;
5. no `loop_id` appears on two lines;
6. no two lines share (setting, namespace, instance_id, draw, n_val).

Then, at each n, each line of that n is **kept** or **left out**, and the left-out ones are counted by reason
**[from the original's code: the reasons, their order and their texts]**:
- `done` is not true: `"not done"`;
- no entry of `reads` has `K` equal to 100: `"no read at K = 100"`;
- that entry's `incumbent` is null, or its `K_read` is null: `"excluded truncated read"` when its `truncated` is true,
  else `"no incumbent at K = 100"` (the truncated-K rule `exclude` leaves no incumbent and no counts);
- otherwise the loop is kept. It must then carry `n_accepted`, `n_accepted_false` and `n_accepted_unresolved`, each a
  non-negative integer, with unresolved ≤ accepted and false ≤ accepted − unresolved. Otherwise the run refuses.

Truncated reads with an incumbent are kept (the statistic names no exclusion). On the grid's records no line is
expected to be left out; the counts by reason go to `rows.json` and `meta.json`, not to any token.

### 4.3 The unit order (both statistics) **[from the original's code]**

Within each n, the kept loops are sorted by the key (`instance_id` as text, `namespace` as text, `draw` as integer,
`loop_id` as text), ascending, comparing the key's parts in that order. This order fixes the bootstrap's units and
cluster order (section 6), so it is part of the seed scheme.

### 4.4 R23's counts and E4 (C17, C70)

For a kept loop, from its read at K = 100 (the counts count the attempts made by the read, `a` > 0, accepted, with the
labels as logged; `docs/rederive/loops.md` section 4.11):
- resolved_i = `n_accepted` − `n_accepted_unresolved`;
- false_i = `n_accepted_false` (accepted edits whose logged label is exactly false: full-set ΔT ≤ δ);
- unresolved_i = `n_accepted_unresolved`.

At each n, over the kept loops:
- **accepted_resolved** = Σ resolved_i;
- **false** = Σ false_i;
- **E4, FPR_n** = Σ false_i / Σ resolved_i, a ratio of sums pooled over the loops (not a mean of per-loop shares). It is
  undefined (not computed) when there is no kept loop or Σ resolved_i is 0.

The denominator leaving out unresolved accepted edits while the numerator keeps any logged false label is the as-built
reading (`results/decisions.md:10707`) **[from the original's code]**. By `harness/loop.py:819-823` an accepted edit is
never unresolved, so the case does not arise on harness records. The total of unresolved_i goes to `rows.json`.

No cross-n statistic is computed (`results/decisions.md:5998` states none).

### 4.5 The gain split's edits (C100; `results/decisions.md:11923`)

The loops are exactly section 4.2's kept loops, in section 4.3's order. A kept loop's **accepted edits in the read** are
the rows of `edits.jsonl` with its `loop_id` and `in_read_k` true (every row of the `scm` table is an accepted valid
attempt with `a` > 0). Sort them by `a`.

- **Class:** an edit is *truly improving* when its `label` is true (ΔT > δ), a *false promotion* when its `label` is
  false.
- **SU of the loop:** su = `sigma0_ll` / √`n_val`, from the view line (`PREREG.md:207`): one square root, then one
  division, in double precision.
- **The loop's sums** **[from the original's code: the summation, then one division]**:
  - g_imp = (the exact sum of `dT` over the loop's truly improving edits) / su;
  - g_fal = (the exact sum of `dT` over its false promotions) / su.
  "Exact sum" is a correctly rounded sum of the float values, as Python's `math.fsum` gives. An empty sum is 0.
  The same sums in nats (before the division) go to `rows.json`.
- **The loop's counts:** improving_i, false_i (the class counts) and accepted_i = improving_i + false_i.

### 4.6 The gain split per n (C100)

Over the kept loops at n:
- **improving** = Σ improving_i; **false** = Σ false_i; **accepted** = improving + false.
- **G_imp** = the exact sum (as above) over the loops of g_imp; **G_fal** likewise of g_fal; G_all = G_imp + G_fal.
- **Mean true gain per truly improving edit** = G_imp / improving (SU); not computed when improving is 0.
- **Mean true gain per false promotion** = G_fal / false (SU); not computed when false is 0.
- **The share carried by the truly improving edits** = Σ_i num_i / Σ_i den_i, with num_i = g_imp and
  den_i = g_imp + g_fal (one float addition per loop), summed over the loops in unit order. Not computed when there is
  no loop or Σ den_i ≤ 0. Sums of the per-loop values in another order or by another exact method differ only in the
  last bits, which rule E's rounding clause covers.
- Also for `rows.json` (no token): the mean true gain per loop, G_all / (number of kept loops), and the nats sums.

The share is a ratio of sums in SU, as the true share E6 is pooled (`PREREG.md:703`; `results/decisions.md:11923`).
A false promotion's ΔT can be negative (ΔT ≤ δ), so G_fal, the mean per false promotion and the share (and its
replicates) are not bounded to [0, 1] or to one sign by definition; write them as computed, with no clipping.

### 4.7 The internal cross-check (reported, not a refusal)

At each n, the gain split's **accepted** must equal R23's **accepted_resolved**, and its **false** must equal R23's
**false**. The originals made this check between their two files; here both sides come from this program. A difference
is written to `meta.json` (`cross_check`: per n, agree true or false) and as a note on the C100 and C17 tokens of that
n. It names no count.

### 4.8 The per-loop checks (each a refusal; `results/decisions.md:11927`)

For each kept loop. A failure stops the run with one stderr line naming the loop id and the check (never a value).
None of these changes a value; they confirm that the edits are R23's and that the split is of the loop's true gain.
**[from the original's code]** for the exact form of each check and its tolerance:
- (a) The loop's `loop_id` is in the edit table's `loops.jsonl`, and that line's `sigma0_ll` equals the view's exactly.
  σ0 is finite and > 0. The edit rows' `n` equals the view's `n_val`.
- (b) **One chain.** Starting from parent 0: each accepted edit in the read, in ascending `a`, has `parent_a` equal to
  the parent so far, which then becomes its `a`. After the last edit, the parent so far equals the view read's
  `incumbent` (with no edit, the incumbent must be 0).
- (c) **Full-set labels.** Each edit has `label_status` `"resolved"`, a boolean `label`, finite `dT` and `delta`, and
  `label_rows` equal to M (record 0's `T_rows`, section 3.3). Its `label` equals (`dT` > `delta`), strictly. Its `dT_full`
  is null or exactly equal to `dT`.
- (d) **Telescoping.** |exact sum of the loop's `dT` − the view read's `E2`| ≤ 1e-9 nats. (Greedy keeps each edit on top
  of the last, so the edits' ΔT sum to T_0 − T_K. The original compared with T_0 − T_K from the records, and the line's
  E2 with that within 1e-12; the view's E2 is T_0 − T_K from the records, checked against the committed line by the
  loop comparison.)
- (e) **Counts.** The view read's (`n_accepted`, `n_accepted_false`, `n_accepted_unresolved`) equals (the number of the
  loop's accepted edits in the read, the number of them with label false, 0).
- (f) **True gain in SU.** The view read's `E2_SU` is finite and |`E2_SU` − (g_imp + g_fal)| ≤ 1e-9 SU.

The original also recomputed the read at K = 100 from the records and checked it against the line's `incumbent` and
`K_read`. Here the view's read is computed from the records by the loop reader, and the loop comparison checks it
against the committed line, so this program does not repeat it.

### 4.9 The raw digest

Section 3.4, over the kept loops of all three n.

## 5. Tokens

Every id of `docs/rederive/tokens/fpr.json`, once. "§" refers to this sheet's section 4. Values are written in the
units of the source field: counts as integers, rates and shares as fractions (the comparator applies `pct:1`, which
multiplies by 100), means in SU. Class **B** rows are interval ends; their partner is the other end of the same
interval, which the main session enters in `docs/rederive/classes.json` (`"interval": <partner id>`).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C100.imp_n200` | gain split, n = 200: truly improving accepted edits | §4.6 improving | int_commas | E | |
| `C100.mean_false_n200` | gain split, n = 200: mean true gain per false promotion, SU | §4.6 G_fal / false | fixed:4 | E | |
| `C100.mean_false_n2000` | the same at n = 2,000 | §4.6 | fixed:4 | E | |
| `C100.mean_false_n20000` | the same at n = 20,000 | §4.6 | fixed:4 | E | |
| `C100.mean_imp_n200` | gain split, n = 200: mean true gain per truly improving edit, SU | §4.6 G_imp / improving | fixed:2 | E | |
| `C100.mean_imp_n2000` | the same at n = 2,000 | §4.6 | fixed:2 | E | |
| `C100.mean_imp_n20000` | the same at n = 20,000 | §4.6 | fixed:2 | E | |
| `C100.share_n200` | gain split, n = 200: share of the accepted edits' summed true gain (SU) carried by the truly improving edits, point | §4.6 share | pct:1 | E | |
| `C100.share_n2000` | the same at n = 2,000 | §4.6 | pct:1 | E | |
| `C100.share_n20000` | the same at n = 20,000 | §4.6 | pct:1 | E | |
| `C100.share_n20000_hi` | that share's 95% interval at n = 20,000, upper end | §6, stream `gain-split`, `n20000` | pct:1 | B | partner `C100.share_n20000_lo` |
| `C100.share_n20000_lo` | the same, lower end | §6 | pct:1 | B | partner `C100.share_n20000_hi` |
| `C100.share_n2000_hi` | that share's 95% interval at n = 2,000, upper end | §6, stream `gain-split`, `n2000` | pct:1 | B | partner `C100.share_n2000_lo` |
| `C100.share_n2000_lo` | the same, lower end | §6 | pct:1 | B | partner `C100.share_n2000_hi` |
| `C100.share_n200_hi` | that share's 95% interval at n = 200, upper end | §6, stream `gain-split`, `n200` | pct:1 | B | partner `C100.share_n200_lo` |
| `C100.share_n200_lo` | the same, lower end | §6 | pct:1 | B | partner `C100.share_n200_hi` |
| `C17.acc_n200` | R23, n = 200: resolved accepted edits up to the read at K = 100 | §4.4 accepted_resolved | int_commas | E | Table 2's FPR denominator |
| `C17.acc_n2000` | the same at n = 2,000 | §4.4 | int_commas | E | |
| `C17.acc_n20000` | the same at n = 20,000 | §4.4 | int_commas | E | |
| `C17.e4_n200` | R23, n = 200: E4, the false-promotion rate | §4.4 FPR_n | fixed:4 | E | |
| `C17.e4_n2000` | the same at n = 2,000 | §4.4 | fixed:4 | E | |
| `C17.e4_n20000` | the same at n = 20,000 | §4.4 | fixed:4 | E | |
| `C17.e4_n20000_hi` | E4's 95% interval at n = 20,000, upper end | §6, stream `fpr-slow`, `n20000` | fixed:4 | B | partner `C17.e4_n20000_lo` |
| `C17.e4_n20000_lo` | the same, lower end | §6 | fixed:4 | B | partner `C17.e4_n20000_hi` |
| `C17.e4_n2000_hi` | E4's 95% interval at n = 2,000, upper end | §6, stream `fpr-slow`, `n2000` | fixed:4 | B | partner `C17.e4_n2000_lo` |
| `C17.e4_n2000_lo` | the same, lower end | §6 | fixed:4 | B | partner `C17.e4_n2000_hi` |
| `C17.e4_n200_hi` | E4's 95% interval at n = 200, upper end | §6, stream `fpr-slow`, `n200` | fixed:4 | B | partner `C17.e4_n200_lo` |
| `C17.e4_n200_lo` | the same, lower end | §6 | fixed:4 | B | partner `C17.e4_n200_hi` |
| `C17.false_n200` | R23, n = 200: false accepted edits (full-set ΔT ≤ δ) | §4.4 false | int_commas | E | Table 2's FPR numerator |
| `C17.false_n2000` | the same at n = 2,000 | §4.4 | int_commas | E | |
| `C17.false_n20000` | the same at n = 20,000 | §4.4 | int_commas | E | |
| `C70.scm_e4_n200` | a draft sentence's SCM-grid E4 at n = 200 | the value of `C17.e4_n200` | fixed:4 | E | the same source field as `C17.e4_n200` |
| `C70.scm_e4_n2000` | a draft sentence's SCM-grid E4 at n = 2,000 | the value of `C17.e4_n2000` | fixed:4 | E | the same source field as `C17.e4_n2000` |

A token whose value is not computed (section 4: no kept loop, a zero denominator, or an interval with no defined
replicate) goes to `not_computed` with the reason.

## 6. Resampling and seeds

**Approved texts.** `results/decisions.md:5998` (R23) and `:11923` (gain split): the percentile interval of the
two-stage cluster bootstrap (instances, then loops within each drawn instance; `PREREG.md:1098`) at B = 2,000, seed
20261016, seed strings `20261016/fpr-slow/n<n>` and `20261016/gain-split/n<n>`. The generator, draw order and quantile
are `docs/g3-interface.md` sections 6.1-6.4. The run folders' `meta.json` record the same seed and seed strings
(`settings.seed_strings`). The descriptive "drop" rule for undefined replicates (counted, left out of the interval) is
**[from the original's code]** (the statistic texts do not say; it is the descriptive readings' rule).

### 6.1 Unit, strata and B

- **Unit:** the loop. One bootstrap per statistic per n, over that n's kept loops in section 4.3's order, numbered
  0, 1, 2, …
- **Clusters:** each unit's `instance_id`, numbered in order of first appearance among the ordered units (with the
  sort of section 4.3, ascending instance id).
- **B = 2,000** replicates.

### 6.2 The generator

- **Parts** (no `"inference"` prefix): R23 at n: (`"fpr-slow"`, `"n<n>"`); the gain split at n: (`"gain-split"`,
  `"n<n>"`). `<n>` is the decimal integer without commas: `n200`, `n2000`, `n20000`.
- **Generator:** `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), crc32(p_2)]))`, crc32 being
  `zlib.crc32` of the part's UTF-8 bytes (`docs/g3-interface.md:496-503`).
- **Seed strings** (for `meta.json`): `20261016/fpr-slow/n200`, `20261016/fpr-slow/n2000`, `20261016/fpr-slow/n20000`,
  `20261016/gain-split/n200`, `20261016/gain-split/n2000`, `20261016/gain-split/n20000`.
- Each of the six (statistic, n) pairs has its own generator, created fresh. The two statistics at one n use the same
  units and clusters but different streams, so their replicates differ.

### 6.3 The multiplicities (`docs/g3-interface.md:505-515`)

With U units, I clusters (lists of unit indices, in first-appearance order) and generator G, for each replicate
b = 1 … B in order:
1. If I = 1, the drawn clusters are the one cluster and no instance-stage draw is made. Otherwise draw
   `G.integers(0, I, I)` (default integer type) and take the clusters in that drawn order.
2. For each drawn cluster in turn, of size s, draw `G.integers(0, s, s)` and add 1 to the multiplicity of each drawn
   unit.
3. Row b of the (B, U) matrix W is replicate b's multiplicities.

### 6.4 A replicate's value

- R23: m_b = Σ_i W[b, i] · false_i and d_b = Σ_i W[b, i] · resolved_i (§4.4), as floats.
- Gain split: m_b = Σ_i W[b, i] · num_i and d_b = Σ_i W[b, i] · den_i (§4.6).
- The replicate is m_b / d_b when d_b > 0. Otherwise it is **undefined**.

### 6.5 The interval and the quantile

- Drop the undefined replicates and count them (`rows.json`, `meta.json`; no token).
- With L the float 0.95 and q = (1 − L)/2 computed in floating point **[from the original's code: q computed, and the
  upper level taken as 1 − q]**: lo = the q-quantile and hi = the (1 − q)-quantile of the defined replicates.
- The quantile is numpy's default (linear) method: on the sorted values s_0 … s_{N−1}, h = (N − 1)·q, i = ⌊h⌋,
  f = h − i, the result is s_i + f·(s_{i+1} − s_i), or s_i when f = 0. `numpy.quantile(x, q)` with its default method
  computes this.
- With no defined replicate, both ends are infinite: not computed. The interval does not read the point.
- The bootstrap SE (the SD with ddof 1 of the defined replicates; none with fewer than two) goes to `rows.json` only.

### 6.6 Can the writer reproduce the replicates exactly?

**Yes.** The unit order, the clusters, the parts, the generator, the draw order, B and the replicate's value are all
written above. `default_rng` (PCG64 through `SeedSequence`) and `Generator.integers` are deterministic for a given
numpy. The original runs recorded numpy 2.5.3 (Python 3.12.15), the version `uv.lock` pins. The matrix sums may
differ from the original's in summation order by rounding only, far inside rule E's clause. So the plan's B rule takes
its first branch: the interval ends are judged by rule E, and `values.json` says `"seed_scheme": "reproduced"`. A
program that cannot follow the scheme writes `"seed_scheme": "own"`, uses B ≥ 2,000 with its own seed, and says so in
`meta.json`.

## 7. Not redone

The program starts from stored outputs of these steps:
- **The loops.** The LLM calls, the sandbox fits and predictions, and the oracle scoring on private rows are not redone.
  They produced each record's `dT_ll`, `dT_full`, `delta`, `label`, `label_status`, `label_rows`, `T_rows`, `k`,
  `accepted` and `parent_attempt`, and each loop's `incumbent_after` path. Stored file: `proposals.jsonl`, read through
  the edit table (section 3.2), the loop reader's view (section 3.1) and, for M, directly (section 3.3).
- **σ0** (the oracle's σ0 of the draw's starter): stored in `loop.json` `sigma0_ll`, read through both first-stage
  outputs.
- **Done, truncated and the read at K = 100** with its counts and E2: from the loop reader's view, which the loop
  comparison checks against the committed `loops.jsonl` before this unit uses it.
- **The originals' file cross-checks** are not redone against those files: R23's check of each point against greedy's
  `native_fpr` in `results/gates/m2-eval-scm/summary.json`, and the gain split's check of its counts against R23's
  `summary.json`. Both files carry the target numbers (section 9). Section 4.7's internal check replaces the second;
  no token depends on either.

Nothing here makes a paid call, uses Docker, the master seed or a key, or reads `arrays.npz`. The shadow-split replay
(`docs/rederive/replay.md`) is not used.

## 8. The program's contract

- **Module:** `analysis/rederive/fpr.py`.
- **Command:**
  `uv run python -m analysis.rederive.fpr --out DIR [--raw-root results/raw/loops]
  [--loops-view <parent of DIR>/loops/views/m2-f1-grid.jsonl] [--edits-dir <parent of DIR>/edits/scm] [--try]
  [--B 2000]`.
  `--out` is required, and the run refuses if DIR already holds an output named below. In the plan's layout DIR is
  `results/rederive/<run_id>/fpr/`, beside the first-stage outputs `results/rederive/<run_id>/loops/` and
  `results/rederive/<run_id>/edits/`.
- **Order of runs on the N100** (same `<run_id>`):
  1. `uv run python -m analysis.rederive.loops --out results/rederive/<run_id>/loops --runs m2-f1-grid`;
  2. `uv run python -m analysis.rederive.edits --out results/rederive/<run_id>/edits --table scm --records-only
     --read-k 100` (with `--results` pointing the fresh-seed and training-CV files at `results/raw/gates/...` if
     wanted; this unit reads no gate column);
  3. the main session's loop comparison for the view (`docs/rederive/loops.md` section 5.3);
  4. this program.
- **`--try`** (format tests, never official): accepts a view and an edit table of another run of the same setting in one
  SCM namespace (for example `pilot-luna-20261010`, with the loop reader's view `views/pilot-luna-20261010.jsonl` and
  the edit program's `--try-run pilot-luna-20261010` table `try-pilot-luna-20261010`). An n with no line is allowed
  (its tokens go to `not_computed`), the digest pin is not checked, `--B` may be smaller, and every token gets the
  note "try". Without `--try`, B must be 2,000 and every check of section 4.2 applies.
- **Outputs:**
  - `DIR/values.json`:
    `{"unit": "fpr", "values": {<token id>: <unrounded number>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}, "seed_scheme": "reproduced"}`. Every token id of section 5 appears exactly
    once, in `values` or in `not_computed`. Counts are JSON integers. Floats are written unrounded (Python's `repr`,
    which round-trips). Notes carry the digest mismatch (3.4), a cross-check difference (4.7) and "try".
  - `DIR/rows.json`, for a miss investigator (named as the originals' summaries name them, so the rows can be set
    side by side): `{"fpr_slow": [...], "gain_split": [...]}`, one object per n.
    - `fpr_slow`: `n_val`, `loops`, `instances`, `accepted_resolved`, `false`, `accepted_unresolved`, `left_out`
      (reason → count), `fpr` {`point`, `ci95` [lo, hi], `se`, `undefined`}, `seed_string`.
    - `gain_split`: `n_val`, `loops`, `instances`, `accepted`, `improving`, `false`, `gain_su` {`improving`, `false`,
      `all`}, `gain_nats` {`improving`, `false`}, `mean_gain_su_per_loop`, `mean_gain_su_per_edit` {`improving`,
      `false`}, `share_improving` {`point`, `ci95`, `se`, `undefined`}, `left_out`, `seed_string`.
    - Undefined values are null.
  - `DIR/fpr_loops.jsonl`: one line per kept loop, in n then unit order: `loop_id`, `instance_id`, `namespace`, `draw`,
    `n_val`, `resolved`, `false_r23`, `unresolved`, `improving`, `false_split`, `su`, `gain_su_improving`,
    `gain_su_false`, `gain_nats_improving`, `gain_nats_false`, `loop_hash` (section 3.4 step 1).
  - `DIR/meta.json`: `unit: "fpr"`; the command; the git commit and dirty flag; start and end UTC; CPU seconds; numpy,
    Python and the platform; K, B, the seed and the six seed strings; `seed_scheme_reproduced`; `inputs`: every file
    read with its path and sha256 (the view, the three edit-table files, and every raw `spec.json`, `loop.json` and
    `proposals.jsonl` hashed); the raw digest computed, the pin and whether they match; the internal cross-check
    (4.7); per n the kept and left-out loop counts by reason; edit-table loops absent from the view (count); each
    output file's sha256.
- **Console:** it prints only the number of view lines and edit rows read, the number of raw loop folders hashed, the
  digest match (yes or no), the counts of tokens computed and not computed, and each output's path and sha256. It never
  prints an edit count, a rate, a share, a gain, a mean or an interval end.
- **Refusals:** one stderr line `refused: <reason>` naming no value or edit count, exit code 2, nothing written. Any
  other error prints only its type, exit code 3.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before importing numpy. It reads raw records only through code.
- **Libraries:** numpy, the standard library (`zlib`, `hashlib`, `math`, `json`), and `harness.records`
  (`read_jsonl`, `read_json`). Nothing from `analysis/` outside `analysis/rederive/`, and not `harness.rules.read_at_K`.
- **Files written** with LF line endings (open with `newline=""` or write bytes).
- **Run time:** seconds (the originals took seconds).

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts:** `analysis/m4_fpr_slow.py` and `analysis/m4_gain_split.py`.
- **What they import from `analysis/`:** `analysis/inference.py`, `analysis/loop_summary.py`, and what those import
  from `analysis/` (`analysis/contention_rules.py`). In fact every file under `analysis/` except `analysis/rederive/`
  (the plan's rule).
- `gates/`, `controls/`, `anchor/`, `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_m4_fpr_slow.py` and `tests/test_m4_gain_split.py`.
  `tests/reference_replay.py` is not used by this unit.
- **The target result folders:** `results/m4-fpr-slow/` and `results/m4-gain-split/` (every file, `meta.json`
  included; this sheet gives the pins it needs).
- **Files that carry the same numbers:**
  - `results/gates/` (greedy's `native_fpr` and edit counts per stratum equal R23's), `results/g3/`,
    `results/gate-figures/`, `results/gate-tables/`;
  - `results/m4-estimands/` (E4 per arm), `results/m4-figures/`;
  - in `results/loops/m2-f1-grid/`, every file (`loops.jsonl` and `summary.json` hold the per-loop counts and E4);
  - every other group's result folder.
- **`results/decisions.md`** except the lines this sheet names: `:5998`, `:10707`, `:10725`, `:11923`, `:11927`, `:12070`
  and the plan `:12042-12130`. In particular not the rest of the 2026-12-04 (evening) entry, nor any later entry that
  reports R23 or the gain split.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.
- Outputs of other groups' programs under `results/rederive/` other than the `loops` and `edits` folders named in
  section 8.

`docs/rederive/tokens/fpr.json` holds ids, locators, formats and notes and no printed value; the writer may read it,
but section 5 gives all it needs.

## 10. Open points (for the main session)

1. **First-stage outputs from the N100.** This sheet keeps the plan's N100 for the official run and feeds it from N100
   runs of the loop reader (`--runs m2-f1-grid`) and the edit table (`--table scm --records-only`). The loops sheet
   names the 285H as the official machine for `m2-f1-grid`'s lines, and the edits sheet says records-only mode is
   "never official". Every field this unit reads is a record field, identical in both modes and on both machines
   (records-only nulls only array columns; ledger fields are unused). The main session confirms this, or moves the
   official run to the 285H to read the official `scm` table and view there (same command, same fields), keeping the
   N100 run as an early check. A digest match (section 3.4) shows the N100 run read the same raw records as the
   original gain split.
2. **M from raw.** Check (c) needs record 0's `T_rows`, which neither first-stage output carries, so the program reads
   it from the raw `proposals.jsonl`. If the main session prefers, the edits sheet's per-loop file could carry it
   instead.
3. **Standing alone.** If the main session wants this unit independent of the first-stage programs, the same fields
   come from the raw records: the read at K = 100 and its counts follow `docs/rederive/loops.md` sections 4.7, 4.8,
   4.9 and 4.11; the edits follow `docs/rederive/edits.md` D1, D4, D6 and D7 on the record fields `a`, `parent_attempt`,
   `k`, `accepted`, `status`, `label_status`, `label`, `dT_ll`, `dT_full`, `delta` and `label_rows`.
4. **Readings only the original's code fixes** (marked in sections 3.4, 4 and 6), for the S6 paragraph: the setting
   string's form and the whole-file refusals; the left-out reasons and their order; the unit sort key; the denominator
   leaving out unresolved edits while the numerator keeps a logged false label (recorded as built at
   `results/decisions.md:10707`); summing nats per loop and then dividing by SU; the share's per-loop denominator as
   g_imp + g_fal; the "drop" rule for undefined replicates; q computed as (1 − L)/2 with the upper level 1 − q; the
   digest form; the checks' exact forms and tolerances.
5. **Seed parts.** `results/decisions.md:5998` calls the seed string `20261016/fpr-slow/n<n>` "Claude's choice". The
   string fixes the parts (`fpr-slow`, `n<n>`) without the `"inference"` prefix the library's own streams use
   (`docs/g3-interface.md:502`); the runs' `meta.json` confirm it. The same holds for `gain-split`.
6. **Not tokens.** The SEs, the undefined-replicate counts, the loop and instance counts per n, the mean gain per loop
   and the nats sums are computed for `rows.json` only. Of the gain split's improving counts only n = 200 is a token.
7. **Original's identity, for a miss investigator.** `analysis/m4_fpr_slow.py` sha256
   `0888f6fb9366215ba8ea9bac437579c09040efd2b61a8422f0a5983afe50aa24`, run `m4-fpr-slow-20261129` at commit
   `64463eac4b76cb493c2d0899ac2612e42febc691`, clean. `analysis/m4_gain_split.py` sha256
   `f58b0d5946d4f46b68afa1daaf5f6c8865f0bb4a3b284a496028f64b20b11e83`, run `m4-gain-split-20261204` at commit
   `7b57b162e514ac520b0c5941a70962a3576353e5`, clean. Both under `PREREG.md` sha256
   `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`, numpy 2.5.3, Python 3.12.15.
8. **An earlier second implementation** of the gain split exists (`results/decisions.md`, the 2026-12-04 evening
   entry's checks paragraph). It used the shared `inference.stream_weights` for its interval, so its intervals were
   not independent of the original's resampling code. This sheet's program writes its own resampling.
