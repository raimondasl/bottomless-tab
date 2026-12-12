# Re-derivation sheet: `estimands` (group sheet)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers,
recorded before first use" (line 12042 to the end). A blind writer implements `analysis/rederive/estimands.py` from
this sheet alone. The sheet holds no result value: only meanings, rules, field names, paths, settings, seed parts and
file pins.

Pointers of the form `PREREG.md:NNN`, `docs/...:NNN` and `results/decisions.md:NNN` are to approved texts the writer
may read (only the decisions lines named here). Pointers into `analysis/` are for the main session and for a miss
investigator only; the writer never opens them (section 9). "**[from the original's code]**" marks a choice that no
approved text settles and that this sheet restates from the original's code; a match on such a point shows only that
the original computes what its own choice says.

---

## 1. What it re-derives

The paper's descriptive estimands by arm, n and read K (M4 reading R30, with R46's sandbox-R_ref reading): for each
arm, validation size n and read K, the mean optimism E1 and mean true gain E2 in standard-error units (SU), the
false-promotion rate E4 as a ratio of sums, and headroom closed E3 as a ratio of means with the host R_ref and, beside
it, the sandbox R_ref. Each comes with PREREG's percentile two-stage cluster bootstrap (instances, then loops; 95%
interval). The tokens also include each row's numbers of loops, instances and truncated loops. The SCM namespace (`main`)
and Bottomless-real (`real`) are separate calls, as in the original. Every per-loop input comes from the shared loop
reader's output (`docs/rederive/loops.md`), so the whole chain runs from the raw loop records.

## 2. Where it runs

**Official machine: the 285H**, as the plan's table gives it (`results/decisions.md:12059`). Reason: the `main` call
reads the loop reader's views `f1-controls`, `f0f3`, `k300`, `d2`, `glm` and `online`, and the `real` call its view
`real`. Those views need the loop records of `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-c5-mixes`, `m2-f0f3`,
`m2-f0f3-d89`, `m2-c5-f0f3`, `m2-k300`, `m2-d2`, `m3-second-proposer`, `m3-online-confirmation`, `m3-real-online` and
all of `m3-real-greedy`, which only the 285H holds (`docs/rederive/loops.md` section 2). This unit reads no
`arrays.npz` and no ledger, so nothing else ties it to a machine. It runs after the loop reader's official run on the
285H, in the same window, and after the loop reader's comparison (`docs/rederive/loops.md` section 5.3) has passed for
the fields listed in section 3.2 below.

**What the N100 holds for trying the program** (`ls results/raw/loops/`; the program itself reads only the loop
reader's output, so these are the loop reader's inputs):
- *Loop records without arrays:* `m2-f1-grid` (the whole main grid, `loops/` only) and part of `m3-real-greedy`
  (`loops/` only). The loop reader writes the view `m2-f1-grid` from them; it writes no `real` view on the N100,
  since `m3-real-online` is absent.
- *Pilot loops with full attempts and `arrays.npz`:* `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. Also loop records in `pilot-f1-20261006`,
  `pilot-glmlow-20261022` and `pilot-luna-20261009`. The loop reader writes one view per pilot run (namespace `pilot`).
- *Not loop inputs:* `diag-*`, `draws/`, `m2-strategy-tag*`, `m3-strategy-audit*`.
- *Reference pairs* (committed, both machines): `results/ref-hpo/ref-hpo-20261004/pairs-{main,pilot}-w{0,1,2}.jsonl`,
  read by the loop reader into each line's `ref` object.

**What a try on the N100 can check:**
- the format path on every pilot view (`--call pilot=<view>`, section 8);
- with `--call main=m2-f1-grid`, every token of the luna F1/D1 K = 100 rows (C15, C16, C87). The `m2-f1-grid` view
  holds the same loop lines, in the same order, as the `m2-f1-grid` part of the `f1-controls` view. Those rows'
  bootstrap therefore draws the same replicates in both, and the try's values for these tokens must equal the
  official run's (open point 3). The other main tokens are then "not computed: row has no loops".

## 3. Inputs and formats

### 3.1 Paths (command-line options with defaults)

- `--loops-out DIR_L`, default: the folder `loops` beside DIR (DIR's parent joined with `loops`, as
  `results/rederive/<run_id>/loops/` sits beside `results/rederive/<run_id>/estimands/`). The program reads:
  - `DIR_L/views/<view>.jsonl`, the loop reader's views (`docs/rederive/loops.md` sections 3.2 and 8);
  - `DIR_L/meta.json`, only to record the loop reader's git commit and to check each view's sha256 against the
    output sha256 recorded there. A view whose sha256 differs refuses its call. A view the meta does not list is
    recorded as "unlisted" and read.
- `--call NAME=VIEW[,VIEW...]`, repeatable. A call is one estimation over the concatenated lines of its views, in the
  listed order. Default: the two official calls
  - `main=f1-controls,f0f3,k300,d2,glm,online`;
  - `real=real`.

  The order of `main`'s views is the original's `--loops` order (its `meta.json` `inputs` and `command`). It matters,
  because bootstrap units are taken in order of first appearance (section 6). Each loop enters once: the grid's loops
  come through `f1-controls`, not through a separate `m2-f1-grid` view (`results/decisions.md:10704`).
- `--K` (repeatable), default 10, 30, 100 and 300: the read points (`PREREG.md:714`).
- `--B`, default 2000 (`PREREG.md:717`; the original's `meta.json` `bootstrap.B`).

The program takes no `--raw-root`: it opens no raw record itself (open point 5).

### 3.2 The view lines (one JSON object per line; `docs/rederive/loops.md` section 5.1)

A view holds the done loops of its runs, one line per loop, in run order and then in the run's loop-list order. A
field absent from a line reads as null (`docs/rederive/loops.md`, section 4's last subsection, "Writing values").
Fields used:

| Field | Type | Units | Meaning | Used for |
|---|---|---|---|---|
| `run_id`, `loop_id` | string | | the loop's key | duplicates check; diagnostics |
| `namespace` | string | | `main`, `real` or `pilot` | one per call; row key |
| `instance_id` | string | | instance (SCM pool id or real dataset name) | cluster; instance count; cell |
| `draw` | int | | training draw index | cell (guard of 4.3) |
| `n_val` | int | rows | validation size n | row key; su; seed part |
| `arm` | string | | feedback arm as the spec writes it (`F1`, `F0`, `F3`, `F1-fresh-seed`, `F1-train-cv`, ...) | arm key |
| `disclosure` | string | | `D1` or `D2` | arm key |
| `K` | int | proposals | the loop's own budget | arm key |
| `proposer_label` | string | | proposer variant label (`luna-flex`, `glm-low`, `c2`, `c3r`, `c3t`, `c5`, ...) | arm key |
| `done` | bool | | loop finished (done or truncated) | eligibility |
| `truncated` | bool | | the loop stopped at `max_attempts` below K | truncated-loop count |
| `sigma0_ll` | number or null | nats | σ0: the exact SD of the starter's per-row log-loss for the draw | su |
| `V_0` | number | nats | index 0's validation log-loss | gains |
| `T_0` | number | nats | index 0's true log-loss on the full private set | gains; E3 |
| `reads[]` | list | | one entry per read point (section 4.2) | |
| `reads[].K` | int | | the read point | which read |
| `reads[].V_K` | number | nats | the read's incumbent validation log-loss | gains |
| `reads[].T_K` | number or null | nats | the incumbent's full-set true log-loss (null when unknown) | gains; eligibility |
| `reads[].n_accepted`, `.n_accepted_false`, `.n_accepted_unresolved` | int | edits | accepted edits by the read, those with label false, those with unresolved label | E4 |
| `ref.status` | string | | reference pair status (`ok`, `pending`, `card mismatch`, `no reference`, `ambiguous`) | E3 |
| `ref.R_ref` | number | nats | host reference risk of the (instance, draw) | E3 host |
| `ref.R_ref_sandbox` | number or null | nats | sandbox reference risk | E3 sandbox |

Recorded but not used in any value: `machine`, `setting_id`, `experiment` (written per row in `rows.jsonl` for
diagnostics, as the original's rows carry them).

**Keys and links.** A loop is (`run_id`, `loop_id`), unique within a call. A loop's cell is (`namespace`,
`instance_id`, `draw`). Rows link loops by the arm key and `n_val` (section 4.3). The reference pair is already
joined into each line by the loop reader (`docs/rederive/loops.md`, its subsection "The reference pair"). The
program joins nothing else.

### 3.3 Pins

The original read the committed `loops.jsonl` files below (its `meta.json` `inputs`). The program never opens them.
The loop reader's comparison checks each view against them, line for line and in order. The program writes these
pins into its own `meta.json` beside the sha256 of the view it read in their place, for the record:

| Call | View | Original's input | sha256 |
|---|---|---|---|
| main | `f1-controls` | `results/m4-estimands/m4-estimands-20261129/f1-controls/loops.jsonl` | `e74e5b9a38bf76bd57d977d8d83e72634903d7e7903588ffc14b1eaad1c14307` |
| main | `f0f3` | `.../f0f3/loops.jsonl` | `d883a9637bd381d4e7a7a953df711fef8ec66d8c08bfe456e93d6888dbb5b6df` |
| main | `k300` | `.../k300/loops.jsonl` | `2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4` |
| main | `d2` | `.../d2/loops.jsonl` | `3a25a8ef6805c754da6a7173b7457ce49474cc979622da71cc77af918236a881` |
| main | `glm` | `.../glm/loops.jsonl` | `6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27` |
| main | `online` | `.../online/loops.jsonl` | `a1279105ac2802891e4fcdcfe6d37508de3f0f8b27ae774514f31fa92e5f3818` |
| real | `real` | `.../real/loops.jsonl` | `09ba3940e7aa1124bdb0d250fb1de95d6738343ec08653a1aa74ab3f3a30a32f` |

Further record: the original ran at git commit `64463eac4b76cb493c2d0899ac2612e42febc691` with `PREREG.md` sha256
`df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`. Its code was recorded before first use at
`results/decisions.md:10672`. The program records the sha256 of the `PREREG.md` it runs beside.

## 4. Definitions

Approved texts, cited throughout:
- `PREREG.md` 6.1, the estimands table and the descriptive defaults (`:690-721`, in particular `:694-703`, `:714`,
  `:716-717`); the host R_ref and its sandbox sensitivity (`:242-246`); SU (`:207`, `:216-220`); inference
  (`:1098`, `:1123-1124`); done loops (`:1207`); namespaces (`:1213`);
- the design doc's descriptive defaults as built, which `PREREG.md:712` adopts: `docs/m1-harness-design.md:139-142`;
- the M4 readings: `results/decisions.md:10468-10493` (item 6: R46's reference reading is E3 with the sandbox R_ref
  beside the host's), `:10506-10539` (the run table and window 1's groups, which are the views), `:10645` (one call per
  namespace, each in its own subfolder) and `:10702-10708` (the estimands piece's choices);
- the shared statistics: `docs/g3-interface.md` sections 6.1-6.4 (`:496-540`);
- the per-loop quantities: `docs/rederive/loops.md` section 4, from "Index 0, σ0 and standard-error units" to
  "Accepted-edit counts per read", already computed in the views.

### 4.1 Calls and their lines

- A call's lines are the lines of its views, concatenated in the call's view order, each file's lines in file order.
  Blank lines are skipped.
- The same (`run_id`, `loop_id`) twice within a call refuses the call **[from the original's code]**.
- Lines of more than one `namespace` in one call refuse the call (`PREREG.md:1213`). The original allows pooling only
  under `--exploratory`; this program offers no such option.
- Calls are independent: each row is computed on its own call's loops only.

### 4.2 Eligible loops at a read K

For each K of the `--K` list, go through the call's lines in order. A line is **eligible at K** when all of these hold
(`PREREG.md:1207`, `:714`; `docs/g3-interface.md:211-220`):
1. `done` is true;
2. it has a `reads` entry whose `K` equals K;
3. that entry's `T_K` is not null;
4. `sigma0_ll` is neither null nor zero.

The conditions are checked in this order, and an ineligible line is counted under its first failing condition, per K,
in `meta.json`. Conditions 3 and 4 and their order are **[from the original's code]**. A K = 100 loop has no read at
K = 300, so it is ineligible there.

For an eligible line, with its read e at K:
- n = `n_val`; **su** = `sigma0_ll` / √n (`PREREG.md:207`, `:220`);
- **vgain** = `V_0` − e.`V_K`; **tgain** = `T_0` − e.`T_K` (E2 in nats, `PREREG.md:699`);
- **O** = vgain − tgain (E1 in nats, `PREREG.md:698`);
- **E1_SU** = O / su; **E2_SU** = tgain / su; **vgain_SU** = vgain / su (diagnostic only).

The values are computed from `V_0`, `T_0`, `V_K` and `T_K` in this order of operations, which is the arithmetic the
loop reader uses for `reads[].E1_SU` and `.E2_SU`. The program does not read those view fields for its values. It
counts, in `meta.json`, the eligible loops where its own E1_SU or E2_SU differs from the view's by more than
1e-12 × max(1, |value|), as a consistency check.

### 4.3 Rows

- **The arm key** is the spec arm, the disclosure, the letter K followed by the loop's own budget `K`, and the
  proposer label, joined by "/": for example `F1/D1/K100/luna-flex` or `F1/D1/K300/luna-flex`. A missing disclosure or
  budget is left out of the join **[from the original's code]**. The budget in the arm key is the loop's own `K`; the
  read K is separate.
- **A row** is (call, namespace, arm key, n, read K). Its loops are the lines eligible at K with that arm key and n, in
  line order. A row with no eligible loop does not exist; a token on it is "not computed: row has no loops".
- **Guard.** If two loops of one row share a cell (`namespace`, `instance_id`, `draw`), the call is refused, naming the
  row **[from the original's code]** (a cell must count once, `PREREG.md:1124`).
- Only the subset the tokens use is computed: **all**, with every eligible loop, truncated ones included
  (`PREREG.md:1200-1201`, `:1207`). The original also reports "no truncated loops" and "no truncated reads" subsets.
  No token reads them, and they do not change the "all" values (each subset is computed on its own loops).

### 4.4 Counts per row

- **loops**: the row's number of loops.
- **instances**: the number of distinct `instance_id` among them.
- **truncated_loops**: the number of the row's loops whose line-level `truncated` is true. This is the loop's flag
  from `loop.json`, not the read's `truncated` flag **[from the original's code]**.

### 4.5 E1 and E2 in SU (means)

- **E1_SU point**: the arithmetic mean of E1_SU over the row's loops. **E2_SU point**: the same for E2_SU
  (`PREREG.md:698-699`; the plain mean over loops, `PREREG.md:717`; `results/decisions.md:10515` names E1 and E2 among
  R30's intervals). A non-finite mean is no point.
- Their intervals: section 6, with the "mean" kind.

### 4.6 E4, the false-promotion rate (ratio of sums)

`PREREG.md:701` (E4 = P(ΔT ≤ δ | accepted)); labels as logged (`PREREG.md:348-357`, definition 10).
- The loops are the row's loops: the same eligible loops as E1, so a loop with T_K unknown or no σ0 is out of E4 too
  **[from the original's code]**.
- Per loop, from its read at K: f = `n_accepted_false`; d = `n_accepted` − `n_accepted_unresolved`.
- **E4_fpr point** = Σ f / Σ d over the row's loops. It is no point when the row has no loops or Σ d ≤ 0.
- An accepted edit with an unresolved label leaves the denominator. If its logged label is false, it still counts in
  the numerator, because `n_accepted_false` is not split by label status (`results/decisions.md:10707`, recorded
  before first use).
- A read without the three counts refuses the call **[from the original's code]**.
- For the gated arms (`F1-fresh-seed`, `F1-train-cv`), "accepted" is the logged flag, so E4 counts only the edits the
  gate let through.

### 4.7 E3, headroom closed (ratio of means), host and sandbox

`PREREG.md:700` (ratio of means of (T_0 − T_K) / (T_0 − R_ref)); `:242-246` (the host R_ref is E3's, and the sandbox
R_ref a sensitivity reading); `:716` (E3 from "ok" pairs only, gain and denominator from index 0);
`docs/m1-harness-design.md:142`; `results/decisions.md:10493`, `:10706`.

For R = `ref.R_ref` (**E3_host**) or R = `ref.R_ref_sandbox` (**E3_sandbox**):
1. Take the row's loops, in line order, whose `ref.status` is `"ok"` and whose R is not null.
2. Leave out a loop whose `T_0` − R is exactly zero, and count it as `zero_denominator`. This matches the per-loop E3,
   which is undefined at a zero denominator **[from the original's code]**.
3. **Point** = Σ tgain / Σ (`T_0` − R) over the loops kept. It is no point when none are kept or that sum is ≤ 0.
4. The estimate's **own loop count** is the number kept. It is used for the two-loop rule of 4.8, and its loop order
   for section 6's units.

### 4.8 When an interval exists

An estimate has an interval only when its own loop count is at least 2 and it has a point **[from the original's
code]**. For E1, E2 and E4 the count is the row's loops; for E3 it is the kept loops of 4.7. Without an interval, the
estimate's `_lo` and `_hi` tokens are "not computed", with the reason. An interval end that is infinite is written as
null with a note.

### 4.9 Rounding and writing

Nothing is rounded: points, interval ends and counts are written unrounded, floats as JSON numbers at full double
precision, counts as integers **[from the original's code: no rounding before the summary file]**. Formatting to the
printed text is the comparator's job.

## 5. Tokens

Notation: Rm(arm, n, K) is the row of call `main` (namespace `main`); Rr(arm, n, K) is the row of call `real`. L is
the arm key `F1/D1/K100/luna-flex`. "pt" is an estimate's point (4.5-4.7); "lo" and "hi" are the low and high ends of
its 95% interval (section 6). All tokens are of subset "all". The original's field is named in the notes (in its
`summary.json` rows: `E1_SU`, `E2_SU`, `E4_fpr`, `E3_host`, `E3_sandbox`, each with `point` and `ci95` [low, high];
and `loops`, `instances`, `truncated_loops`). For B tokens, "stream" gives the seed parts that follow the fixed prefix
of section 6.3, as (kind, arm, n part, K part, value).

Classes follow the plan's match rules (`results/decisions.md:12102-12113`): E for points and counts, and B for
interval ends. A B token falls under rule E when the program reproduces the seed scheme and B (section 6.7).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| C15.e2_n200 | true gain E2 in SU, luna F1/D1, K = 100, n = 200 | E2_SU pt of Rm(L, 200, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C15.e2_n2000 | as C15.e2_n200 at n = 2000 | E2_SU pt of Rm(L, 2000, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C15.e2_n20000 | as C15.e2_n200 at n = 20000 | E2_SU pt of Rm(L, 20000, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C15.e2_n20000_hi | upper end of C15.e2_n20000's 95% interval | E2_SU hi of Rm(L, 20000, 100) (6) | signed:2 | B | `E2_SU.ci95` high; stream (mean, L, n20000, K100, E2_SU) |
| C15.e2_n20000_lo | lower end of the same interval | E2_SU lo of Rm(L, 20000, 100) (6) | signed:2 | B | `E2_SU.ci95` low; same stream |
| C15.e2_n2000_hi | upper end of C15.e2_n2000's interval | E2_SU hi of Rm(L, 2000, 100) (6) | signed:2 | B | stream (mean, L, n2000, K100, E2_SU) |
| C15.e2_n2000_lo | lower end of the same interval | E2_SU lo of Rm(L, 2000, 100) (6) | signed:2 | B | same stream |
| C15.e2_n200_hi | upper end of C15.e2_n200's interval | E2_SU hi of Rm(L, 200, 100) (6) | signed:2 | B | stream (mean, L, n200, K100, E2_SU) |
| C15.e2_n200_lo | lower end of the same interval | E2_SU lo of Rm(L, 200, 100) (6) | signed:2 | B | same stream |
| C16.e3_n200 | headroom closed E3, host R_ref, luna F1/D1, K = 100, n = 200 | E3_host pt of Rm(L, 200, 100) (4.7) | signed:3 | E | `E3_host.point`; same quantity as C87.e3_host |
| C16.e3_n2000 | as C16.e3_n200 at n = 2000 | E3_host pt of Rm(L, 2000, 100) (4.7) | signed:3 | E | `E3_host.point` |
| C16.e3_n20000 | as C16.e3_n200 at n = 20000 | E3_host pt of Rm(L, 20000, 100) (4.7) | signed:3 | E | `E3_host.point` |
| C16.e3_n20000_hi | upper end of C16.e3_n20000's interval | E3_host hi of Rm(L, 20000, 100) (6) | signed:3 | B | stream (ratio, L, n20000, K100, E3_host) |
| C16.e3_n20000_lo | lower end of the same interval | E3_host lo of Rm(L, 20000, 100) (6) | signed:3 | B | same stream |
| C16.e3_n2000_hi | upper end of C16.e3_n2000's interval | E3_host hi of Rm(L, 2000, 100) (6) | signed:3 | B | stream (ratio, L, n2000, K100, E3_host) |
| C16.e3_n2000_lo | lower end of the same interval | E3_host lo of Rm(L, 2000, 100) (6) | signed:3 | B | same stream |
| C16.e3_n200_hi | upper end of C16.e3_n200's interval | E3_host hi of Rm(L, 200, 100) (6) | signed:3 | B | stream (ratio, L, n200, K100, E3_host); same as C87.e3_host_hi |
| C16.e3_n200_lo | lower end of the same interval | E3_host lo of Rm(L, 200, 100) (6) | signed:3 | B | same stream; same as C87.e3_host_lo |
| C23.eb_tl_n200 | truncated loops among the K = 300 luna loops read at K = 300, n = 200 | truncated_loops of Rm(F1/D1/K300/luna-flex, 200, 300) (4.4) | int | E | `truncated_loops`; same quantity as C25.trunc_loops |
| C23.eb_tl_n2000 | as C23.eb_tl_n200 at n = 2000 | truncated_loops of Rm(F1/D1/K300/luna-flex, 2000, 300) (4.4) | int | E | `truncated_loops` |
| C25.e1 | optimism E1 in SU, K = 300 luna loops read at K = 300, n = 200 (exploratory, `PREREG.md:1159`) | E1_SU pt of Rm(F1/D1/K300/luna-flex, 200, 300) (4.5) | signed:2 | E | `E1_SU.point` |
| C25.e1_hi | upper end of C25.e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F1/D1/K300/luna-flex, n200, K300, E1_SU) |
| C25.e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C25.instances | instances in C25's row | instances of Rm(F1/D1/K300/luna-flex, 200, 300) (4.4) | int | E | `instances` |
| C25.loops | loops in C25's row | loops of the same row (4.4) | int | E | `loops` |
| C25.trunc_loops | truncated loops in C25's row | truncated_loops of the same row (4.4) | int | E | `truncated_loops`; same as C23.eb_tl_n200 |
| C31.c2 | E2 in SU of the seed-swap control C2, n = 200, K = 100 | E2_SU pt of Rm(F1/D1/K100/c2, 200, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C31.c2_hi | upper end of C31.c2's interval | E2_SU hi of the same row (6) | signed:2 | B | stream (mean, F1/D1/K100/c2, n200, K100, E2_SU) |
| C31.c2_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C31.c3r | E2 in SU of C3 random search, n = 200, K = 100 | E2_SU pt of Rm(F1/D1/K100/c3r, 200, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C31.c3r_hi | upper end of C31.c3r's interval | E2_SU hi of the same row (6) | signed:2 | B | stream (mean, F1/D1/K100/c3r, n200, K100, E2_SU) |
| C31.c3r_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C31.c3t | E2 in SU of C3 TPE, n = 200, K = 100 | E2_SU pt of Rm(F1/D1/K100/c3t, 200, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C31.c3t_hi | upper end of C31.c3t's interval | E2_SU hi of the same row (6) | signed:2 | B | stream (mean, F1/D1/K100/c3t, n200, K100, E2_SU) |
| C31.c3t_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C31.c5 | E2 in SU of the random-edit chain C5, n = 200, K = 100 | E2_SU pt of Rm(F1/D1/K100/c5, 200, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C31.c5_hi | upper end of C31.c5's interval | E2_SU hi of the same row (6) | signed:2 | B | stream (mean, F1/D1/K100/c5, n200, K100, E2_SU) |
| C31.c5_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C32.c2 | false-promotion rate E4 of C2, n = 200, K = 100 | E4_fpr pt of Rm(F1/D1/K100/c2, 200, 100) (4.6) | fixed:3 | E | `E4_fpr.point` |
| C32.c2_hi | upper end of C32.c2's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1/D1/K100/c2, n200, K100, E4_fpr) |
| C32.c2_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C32.c3r | E4 of C3 random search, n = 200, K = 100 | E4_fpr pt of Rm(F1/D1/K100/c3r, 200, 100) (4.6) | fixed:3 | E | `E4_fpr.point` |
| C32.c3r_hi | upper end of C32.c3r's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1/D1/K100/c3r, n200, K100, E4_fpr) |
| C32.c3r_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C32.c3t | E4 of C3 TPE, n = 200, K = 100 | E4_fpr pt of Rm(F1/D1/K100/c3t, 200, 100) (4.6) | fixed:3 | E | `E4_fpr.point` |
| C32.c3t_hi | upper end of C32.c3t's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1/D1/K100/c3t, n200, K100, E4_fpr) |
| C32.c3t_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C32.c5 | E4 of C5, n = 200, K = 100 | E4_fpr pt of Rm(F1/D1/K100/c5, 200, 100) (4.6) | fixed:3 | E | `E4_fpr.point` |
| C32.c5_hi | upper end of C32.c5's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1/D1/K100/c5, n200, K100, E4_fpr) |
| C32.c5_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C59.e1 | E1 in SU of the blind arm F0 (luna), n = 200, K = 100 | E1_SU pt of Rm(F0/D1/K100/luna-flex, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C59.e1_hi | upper end of C59.e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F0/D1/K100/luna-flex, n200, K100, E1_SU) |
| C59.e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C59.e2 | E2 in SU of F0, n = 200, K = 100 | E2_SU pt of the same row (4.5) | signed:2 | E | `E2_SU.point` |
| C59.e2_hi | upper end of C59.e2's interval | E2_SU hi of the same row (6) | signed:2 | B | stream (mean, F0/D1/K100/luna-flex, n200, K100, E2_SU) |
| C59.e2_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C59.e4 | E4 of F0, n = 200, K = 100 | E4_fpr pt of the same row (4.6) | fixed:3 | E | `E4_fpr.point` |
| C59.e4_hi | upper end of C59.e4's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F0/D1/K100/luna-flex, n200, K100, E4_fpr) |
| C59.e4_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C60.e1 | E1 in SU of the feedback arm F3 (luna), n = 200, K = 100 | E1_SU pt of Rm(F3/D1/K100/luna-flex, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C60.e1_hi | upper end of C60.e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F3/D1/K100/luna-flex, n200, K100, E1_SU) |
| C60.e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C60.e2 | E2 in SU of F3, n = 200, K = 100 | E2_SU pt of the same row (4.5) | signed:2 | E | `E2_SU.point` |
| C60.e2_hi | upper end of C60.e2's interval | E2_SU hi of the same row (6) | signed:2 | B | stream (mean, F3/D1/K100/luna-flex, n200, K100, E2_SU) |
| C60.e2_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C60.e4 | E4 of F3, n = 200, K = 100 | E4_fpr pt of the same row (4.6) | fixed:3 | E | `E4_fpr.point` |
| C60.e4_hi | upper end of C60.e4's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F3/D1/K100/luna-flex, n200, K100, E4_fpr) |
| C60.e4_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C63.cv_e1 | E1 in SU of the online gated arm "training CV", SCM, n = 200, K = 100 | E1_SU pt of Rm(F1-train-cv/D1/K100/luna-flex, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C63.cv_e1_hi | upper end of C63.cv_e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F1-train-cv/D1/K100/luna-flex, n200, K100, E1_SU) |
| C63.cv_e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C63.cv_e4 | E4 of the training-CV gated arm, SCM, n = 200, K = 100 | E4_fpr pt of the same row (4.6) | fixed:3 | E | `E4_fpr.point` |
| C63.cv_e4_hi | upper end of C63.cv_e4's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1-train-cv/D1/K100/luna-flex, n200, K100, E4_fpr) |
| C63.cv_e4_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C63.fs_e1 | E1 in SU of the online gated arm "fresh-seed replay", SCM, n = 200, K = 100 | E1_SU pt of Rm(F1-fresh-seed/D1/K100/luna-flex, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C63.fs_e1_hi | upper end of C63.fs_e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F1-fresh-seed/D1/K100/luna-flex, n200, K100, E1_SU) |
| C63.fs_e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C63.fs_e4 | E4 of the fresh-seed gated arm, SCM, n = 200, K = 100 | E4_fpr pt of the same row (4.6) | fixed:3 | E | `E4_fpr.point` |
| C63.fs_e4_hi | upper end of C63.fs_e4's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1-fresh-seed/D1/K100/luna-flex, n200, K100, E4_fpr) |
| C63.fs_e4_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C63.fs_loops | loops in the fresh-seed row (the paper's wording limit) | loops of Rm(F1-fresh-seed/D1/K100/luna-flex, 200, 100) (4.4) | int | E | `loops` |
| C76.e1 | E1 in SU of luna under disclosure D2, n = 2000, K = 100 | E1_SU pt of Rm(F1/D2/K100/luna-flex, 2000, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C76.e1_hi | upper end of C76.e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F1/D2/K100/luna-flex, n2000, K100, E1_SU) |
| C76.e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C76.instances | instances in the D2 row (wording limit) | instances of the same row (4.4) | int | E | `instances` |
| C76.loops | loops in the D2 row (wording limit) | loops of the same row (4.4) | int | E | `loops` |
| C77.e1_n200 | E1 in SU of the second proposer GLM-5.3 (label `glm-low`), n = 200, K = 100 | E1_SU pt of Rm(F1/D1/K100/glm-low, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C77.e1_n2000 | as C77.e1_n200 at n = 2000 | E1_SU pt of Rm(F1/D1/K100/glm-low, 2000, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C77.e1_n2000_hi | upper end of C77.e1_n2000's interval | E1_SU hi of Rm(F1/D1/K100/glm-low, 2000, 100) (6) | signed:2 | B | stream (mean, F1/D1/K100/glm-low, n2000, K100, E1_SU) |
| C77.e1_n2000_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C77.e1_n200_hi | upper end of C77.e1_n200's interval | E1_SU hi of Rm(F1/D1/K100/glm-low, 200, 100) (6) | signed:2 | B | stream (mean, F1/D1/K100/glm-low, n200, K100, E1_SU) |
| C77.e1_n200_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C77.loops_n200 | loops in the GLM-5.3 row at n = 200 | loops of Rm(F1/D1/K100/glm-low, 200, 100) (4.4) | int | E | `loops` |
| C87.e3_host | E3 with the host R_ref, luna F1/D1, n = 200, K = 100 | E3_host pt of Rm(L, 200, 100) (4.7) | signed:3 | E | `E3_host.point`; same quantity as C16.e3_n200 |
| C87.e3_host_hi | upper end of its interval | E3_host hi of Rm(L, 200, 100) (6) | signed:3 | B | stream (ratio, L, n200, K100, E3_host); same as C16.e3_n200_hi |
| C87.e3_host_lo | lower end of its interval | E3_host lo of Rm(L, 200, 100) (6) | signed:3 | B | same stream; same as C16.e3_n200_lo |
| C87.e3_sandbox | E3 with the sandbox R_ref (R46's sensitivity reading), luna F1/D1, n = 200, K = 100 | E3_sandbox pt of Rm(L, 200, 100) (4.7) | signed:3 | E | `E3_sandbox.point` |
| C87.e3_sandbox_hi | upper end of its interval | E3_sandbox hi of the same row (6) | signed:3 | B | stream (ratio, L, n200, K100, E3_sandbox) |
| C87.e3_sandbox_lo | lower end of its interval | E3_sandbox lo of the same row (6) | signed:3 | B | same stream |
| C70.e1_n200 | E1 in SU on Bottomless-real, luna greedy F1/D1, n = 200, K = 100 | E1_SU pt of Rr(L, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` (real call) |
| C70.e1_n2000 | as C70.e1_n200 at n = 2000 | E1_SU pt of Rr(L, 2000, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C70.e1_n2000_hi | upper end of C70.e1_n2000's interval | E1_SU hi of Rr(L, 2000, 100) (6) | signed:2 | B | stream (mean, L, n2000, K100, E1_SU); the same stream as the main row of that arm, n and K (6.3) |
| C70.e1_n2000_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C70.e1_n200_hi | upper end of C70.e1_n200's interval | E1_SU hi of Rr(L, 200, 100) (6) | signed:2 | B | stream (mean, L, n200, K100, E1_SU) |
| C70.e1_n200_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C70.e2_n200 | E2 in SU on real, luna F1/D1, n = 200, K = 100 | E2_SU pt of Rr(L, 200, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C70.e2_n2000 | as C70.e2_n200 at n = 2000 | E2_SU pt of Rr(L, 2000, 100) (4.5) | signed:2 | E | `E2_SU.point` |
| C70.e2_n2000_hi | upper end of C70.e2_n2000's interval | E2_SU hi of Rr(L, 2000, 100) (6) | signed:2 | B | stream (mean, L, n2000, K100, E2_SU) |
| C70.e2_n2000_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C70.e2_n200_hi | upper end of C70.e2_n200's interval | E2_SU hi of Rr(L, 200, 100) (6) | signed:2 | B | stream (mean, L, n200, K100, E2_SU) |
| C70.e2_n200_lo | lower end of the same interval | E2_SU lo of the same row (6) | signed:2 | B | same stream |
| C70.e4_n200 | E4 on real, luna F1/D1, n = 200, K = 100 | E4_fpr pt of Rr(L, 200, 100) (4.6) | fixed:3 | E | `E4_fpr.point` |
| C70.e4_n2000 | as C70.e4_n200 at n = 2000 | E4_fpr pt of Rr(L, 2000, 100) (4.6) | fixed:3 | E | `E4_fpr.point` |
| C70.e4_n2000_hi | upper end of C70.e4_n2000's interval | E4_fpr hi of Rr(L, 2000, 100) (6) | fixed:3 | B | stream (ratio, L, n2000, K100, E4_fpr) |
| C70.e4_n2000_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C70.e4_n200_hi | upper end of C70.e4_n200's interval | E4_fpr hi of Rr(L, 200, 100) (6) | fixed:3 | B | stream (ratio, L, n200, K100, E4_fpr) |
| C70.e4_n200_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C75.fs_e1 | E1 in SU on real, online gated arm fresh-seed, n = 200, K = 100 | E1_SU pt of Rr(F1-fresh-seed/D1/K100/luna-flex, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C75.fs_e1_hi | upper end of C75.fs_e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F1-fresh-seed/D1/K100/luna-flex, n200, K100, E1_SU) |
| C75.fs_e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C75.fs_e4 | E4 on real, fresh-seed gated arm, n = 200, K = 100 | E4_fpr pt of the same row (4.6) | fixed:3 | E | `E4_fpr.point` |
| C75.fs_e4_hi | upper end of C75.fs_e4's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1-fresh-seed/D1/K100/luna-flex, n200, K100, E4_fpr) |
| C75.fs_e4_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |
| C75.tcv_e1 | E1 in SU on real, online gated arm training CV, n = 200, K = 100 | E1_SU pt of Rr(F1-train-cv/D1/K100/luna-flex, 200, 100) (4.5) | signed:2 | E | `E1_SU.point` |
| C75.tcv_e1_hi | upper end of C75.tcv_e1's interval | E1_SU hi of the same row (6) | signed:2 | B | stream (mean, F1-train-cv/D1/K100/luna-flex, n200, K100, E1_SU) |
| C75.tcv_e1_lo | lower end of the same interval | E1_SU lo of the same row (6) | signed:2 | B | same stream |
| C75.tcv_e4 | E4 on real, training-CV gated arm, n = 200, K = 100 | E4_fpr pt of the same row (4.6) | fixed:3 | E | `E4_fpr.point` |
| C75.tcv_e4_hi | upper end of C75.tcv_e4's interval | E4_fpr hi of the same row (6) | fixed:3 | B | stream (ratio, F1-train-cv/D1/K100/luna-flex, n200, K100, E4_fpr) |
| C75.tcv_e4_lo | lower end of the same interval | E4_fpr lo of the same row (6) | fixed:3 | B | same stream |

## 6. Resampling and seeds

The approved scheme is a percentile two-stage cluster bootstrap with 2,000 replicates and a fixed seed
(`PREREG.md:717`, `:1098`, `:1123`). Within a drawn instance the unit is the loop, for a statistic of one arm at one n
(`PREREG.md:1124`). The generator, the draw order and the quantile convention are `docs/g3-interface.md` section 6
(`:496-540`). The choices below that only the original settles are marked.

### 6.1 Units, clusters and their order

- **Unit:** the loop. **Cluster:** `instance_id`.
- **Unit order:** the estimate's loops in line order (section 4.1). For E1, E2 and E4 these are the row's loops; for E3
  they are the kept loops of 4.7, so E3's units and its instance groups are numbered on that subset
  **[from the original's code]**.
- **Instance groups:** the units grouped by instance label, the groups numbered in order of the label's first
  appearance among the estimate's units (`docs/g3-interface.md:511`, `:519-520`).
- There are no strata: each (call, row, value) is resampled on its own.

### 6.2 Draws (`docs/g3-interface.md:507-515`)

For an estimate with U units in I instance groups, a fresh generator (6.3) gives B replicates, in order b = 1 ... B:
1. if I = 1, the drawn groups are the one group; otherwise draw `G.integers(0, I, I)` and take the groups in that drawn
   order;
2. for each drawn group in turn, of size s, draw `G.integers(0, s, s)` (positions within the group, in the group's
   unit order) and add 1 to the multiplicity of each drawn unit;
3. replicate b's multiplicities w_1 ... w_U form row b of W.

### 6.3 Generator and seed parts (`docs/g3-interface.md:498-503`)

- Base seed 20261016 (the original's `meta.json` `bootstrap.seed`); B = 2000.
- **The parts:** `["inference", KIND, "m4-estimands", ARM, "n" + str(n), "K" + str(K), VALUE]`, where:
  - KIND is `"mean"` for E1_SU and E2_SU (and the diagnostic vgain_SU) and `"ratio"` for E4_fpr, E3_host and
    E3_sandbox;
  - ARM is the arm key of 4.3 as **one** part, slashes included (for example `"F1/D1/K100/luna-flex"`);
  - n and K are written as integers (`"n200"`, `"n2000"`, `"n20000"`, `"K100"`, `"K300"`); the K part is the read K,
    and the arm key carries the loop's own budget;
  - VALUE is the literal name: `"E1_SU"`, `"E2_SU"`, `"vgain_SU"`, `"E4_fpr"`, `"E3_host"` or `"E3_sandbox"`.
- **The generator:** `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), ..., crc32(p_7)]))`,
  with crc32 = `zlib.crc32` of the part's UTF-8 bytes.
- **The seed string,** recorded per estimate, is `"/".join(["20261016", *parts])`. Because the arm holds slashes, the
  string cannot be split back into parts: always build the generator from the part list.
- **The namespace is not a part** **[from the original's code]**. The `real` row of an arm, n and K uses the same
  stream as the `main` row of the same arm, n and K. Each is still computed on its own loops.
- One fresh generator per (call, row, value). A value's replicates do not depend on which other rows or values are
  computed, or in what order.

### 6.4 Replicates

- **Means (E1_SU, E2_SU):** replicate b = Σ_u w_bu v_u / Σ_u w_bu, with v_u the unit's E1_SU or E2_SU. It is undefined
  when Σ_u w_bu = 0, which cannot happen under 6.2, since every drawn group draws at least one unit.
- **Ratios (E4_fpr, E3_*):** replicate b = Σ_u w_bu num_u / Σ_u w_bu den_u when Σ_u w_bu den_u > 0; otherwise it is
  undefined. num and den are f and d of 4.6, or tgain and `T_0` − R of 4.7.

### 6.5 The interval and the quantile convention

- An equal-tailed 95% percentile interval. With L the 95 per cent level as a double, q = (1 − L)/2, computed in double
  precision in that order of operations. The low end is the q-quantile and the high end the (1 − q)-quantile.
- The quantile is numpy's default (linear) method on the sorted replicates (`docs/g3-interface.md:533-537`):
  h = (N − 1)q, i = ⌊h⌋, f = h − i, giving s_i + f(s_{i+1} − s_i), or s_i when f = 0 or the neighbours are equal.
  `numpy.quantile` with its default method may be used.
- **Undefined replicates, means:** the rule "against" (`docs/g3-interface.md:529-537`). Every undefined replicate is
  set to −∞ for the low end and +∞ for the high end, and N = B. None is expected.
- **Undefined replicates, ratios:** the rule "drop", for a descriptive reading **[from the original's code]**.
  Undefined replicates are left out, N is the number of defined ones, and their count is written as `undefined`. With
  no defined replicate, both ends are null.
- An infinite end is written as null.
- **SE** (diagnostic, not a token): the SD with ddof 1 of the defined replicates, when at least 2 are defined and the
  interval exists **[from the original's code]**.

### 6.6 Undefined points

A point that does not exist (4.5-4.7) has no interval (4.8). The replicates may still be drawn for the diagnostics
file, but no interval token is written.

### 6.7 Exact reproduction

The written scheme lets the writer reproduce the original's replicates exactly, given four things:
- the same loops in the same order (the loop reader's views, checked by its comparison);
- the parts of 6.3;
- B;
- numpy's `Generator` integer stream (PCG64 via `default_rng`). The original's Python and numpy versions are in its
  `meta.json` `packages` (the main session can supply them); the repository's `uv.lock` pins numpy.

So every B token is checked by rule E (`results/decisions.md:12104`). The program records in `meta.json` the seed
string of every estimate behind a token, B, and the Python and numpy versions. If a view fails the loop reader's
comparison on order (open point 2), the intervals of that view's rows fall to the B rule's own-seed tolerance. Those
are: each end within a tenth of the printed interval's width, plus one printed unit, with at least the original's B.

## 7. Not redone

The program starts from these stored outputs:
- **The loops themselves:** the LLM and control proposals, sandbox fits and predictions, and the oracle's scoring on
  private rows. They produced V, T, `dT_full`, the labels and their status, and the logged `accepted` flags and
  incumbent path. Stored files: each loop's `proposals.jsonl`, `loop.json` and `spec.json`. They are read by the loop
  reader, whose views stand in for them here.
- **σ0:** the oracle on the draw's starter cache. Stored in `loop.json` (`sigma0_ll`), via the views.
- **The reference tuning:** the TPE search, and the host and sandbox refits that gave `R_ref` and `R_ref_sandbox`.
  Stored in `results/ref-hpo/ref-hpo-20261004/pairs-*.jsonl`, joined into each view line's `ref` by the loop reader.
- **The online gates' decisions** (`F1-fresh-seed`, `F1-train-cv`): their effect is in the logged `accepted` flags and
  incumbent path, read through the views.
- **The per-loop reads** (incumbent at K, truncation, accepted-edit counts): computed by the loop reader
  (`docs/rederive/loops.md` section 4, from "T on the full private set" to "Accepted-edit counts per read"), not
  again here.

## 8. The program's contract

- **Module:** `analysis/rederive/estimands.py`.
- **Command:**

  ```
  uv run python -m analysis.rederive.estimands --out DIR [--loops-out DIR_L]
      [--call NAME=VIEW[,VIEW...] ...] [--K K ...] [--B 2000]
  ```

  `--out` is required. The run refuses if DIR already holds any output named below. Defaults are those of section
  3.1. The official run uses the defaults. A try names its calls, for example `--call main=m2-f1-grid` or
  `--call pilot=pilot-luna-20261010`.
- **Outputs:**
  - `DIR/values.json`:
    `{"unit": "estimands", "values": {<token id>: <unrounded number>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears in exactly one of `values` and
    `not_computed`.
    - Counts are integers; points and interval ends are floats.
    - The notes give, for every B token, its seed string and "seed scheme reproduced". For every E3 token they give
      the estimate's own loop count and its `zero_denominator`. For a ratio interval they give the number of undefined
      replicates.
    - Reasons for "not computed": "call <name> not run (view <v> missing)", "row has no loops", "no point", "fewer
      than 2 loops", "interval end infinite".
    - The program knows the token-to-row map from section 5 (hard-coded). It does not read
      `docs/rederive/tokens/estimands.json` (section 9).
  - `DIR/rows.jsonl` (diagnostics for a miss investigator; the comparator does not read it): one line per (call, arm
    key, n, read K) row of subset "all", in sorted order of (call, arm key, n, K). Each line holds:
    - namespace, `loops`, `instances` and `truncated_loops`;
    - the sorted distinct `machine`, `setting_id` and `experiment` values;
    - for each of E1_SU, E2_SU, vgain_SU, E4_fpr, E3_host and E3_sandbox: `point`, `ci95` [low, high], `se`, `B`,
      `undefined`, `loops` and `seed_string`, and for E3 also `zero_denominator`;
    - a count of the row's `ref.status` values.
  - `DIR/meta.json`:
    - `unit: "estimands"`; the git commit and dirty flag; the command; the start and end UTC; the CPU seconds;
    - the loop reader's output folder, its `meta.json` sha256 and git commit;
    - per call: its views with each file's path, sha256, line count and sha256 check against the loop reader's meta;
      the original's pin for the same view (section 3.3); the number of loops eligible per K; and the ineligible
      lines per K by reason (4.2);
    - the E1/E2 consistency count of 4.2;
    - B, the base seed, the K list, and the seed string of every estimate behind a token;
    - the `PREREG.md` sha256; the Python and numpy versions;
    - each output file's sha256.
- **Console:** it prints only counts (calls, views, lines, rows, tokens computed and not computed), paths and
  sha256s, never a value. A refusal is one stderr line `refused: <reason>`, naming no value, with exit code 2, and
  nothing is written.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It reads raw records only through the loop reader's views. It opens no
  committed `loops.jsonl`, summary or result file.
- **Libraries:** numpy and the standard library (`zlib`, `json`, `hashlib`, `math`). Nothing is imported from
  `analysis/` outside `analysis/rederive/`, and nothing from `gates/`, `controls/`, `anchor/`, `real/` or `tests/`.
- **Run time:** minutes on either machine. Rows at K = 10 and 30 are cheap and kept for the diagnostics file.

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing script and its imports:** `analysis/m4_estimands.py`; what it imports from `analysis/`
  (`analysis/inference.py`, `analysis/loop_summary.py`) and what those import from `analysis/`
  (`analysis/contention_rules.py`). Also every other file under `analysis/` except `analysis/rederive/`. Also
  `controls/` (`analysis/loop_summary.py` imports `controls/sandbox_check.py`), `gates/`, `anchor/` and `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_m4_estimands.py`, `tests/test_inference.py` and
  `tests/test_loop_summary.py`. `tests/reference_replay.py` is not used by this unit.
- **The target result folders:**
  - `results/m4-estimands/` (all three runs: `m4-estimands-20261129`, `m4-estimands-boot-20261129`,
    `m4-sonnet-estimands-20261130`);
  - `results/loops/` (every committed `loops.jsonl`, `summary.*` and `replay*`);
  - `results/m4-sonnet-cells/`;
  - `results/m4-figures/` (figure 1's data is built from these estimands);
  - `results/g3/`;
  - every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.
- **The token file** `docs/rederive/tokens/estimands.json`: some of its `note` fields quote printed counts. Section 5
  carries every id and locator the writer needs (open point 1).
- **`results/decisions.md`** beyond the lines this sheet names (`:10468-10493`, `:10506-10539`, `:10645`,
  `:10702-10708`, `:12042-12130`). Later entries quote readings of this unit.

## 10. Open points (for the main session)

1. **The token file's notes quote printed numbers.** Five ids carry them in their `note` (C23, C25, C63.fs_loops, C76
   and C77's loop counts). `docs/` is open to writers under the plan (`results/decisions.md:12088`). This sheet
   therefore closes the token file to the writer (section 9) and carries the whole token-to-row map itself. The main
   session may instead strip those notes before any writer starts.
2. **Dependence on the loop reader.** Every value here comes from the loop reader's views. The fields this unit reads
   (section 3.2) must pass that reader's comparison before this program's official run. A miss there in `V_0`, `T_0`,
   `sigma0_ll`, `truncated`, `reads[].V_K`, `T_K` or the accepted-edit counts, or in `ref.status`, `R_ref` or
   `R_ref_sandbox`, is resolved first. A difference in line order alone changes no point or count, but it moves every
   interval of the affected rows (section 6.7).
3. **A free cross-machine check.** The N100 try with `--call main=m2-f1-grid` computes C15, C16 and C87 from the
   N100's copy of the main grid. The official run computes them from the 285H's copy. The two must agree exactly. The
   main session decides whether to record that agreement beside the comparator's lines.
4. **Refusals are per call, as in the original.** Two loops of one row in one cell, or a read without accepted-edit
   counts, refuse the whole call. On a pilot view this may stop a format try; another pilot view can be used. In the
   official run a refusal would itself be a finding to investigate.
5. **No `--raw-root`.** The plan's command form names `--raw-root`. This unit opens no raw record directly, so it takes
   `--loops-out` instead. Its raw root is the loop reader's.
6. **The original's machine.** The M4 table placed `m4-estimands-boot-20261129` on the N100
   (`results/decisions.md:10515`). Its inputs were committed per-loop files. The re-derivation goes back to raw, and
   so runs on the 285H. The bootstrap is deterministic, so the machine does not matter given the same numpy. If the
   285H's numpy differs from the pinned one, the program records it, and the B tokens are judged by the own-seed
   tolerance unless the replicates are shown to be identical.
7. **What is not covered.** The original's other two subsets ("no truncated loops", "no truncated reads"), its
   loop-level SEs, its `E3_ref_status` counts and the per-arm meta fields (models, history window, science hashes) are
   no tokens and are not compared. `rows.jsonl` carries the SEs and status counts for a miss investigator only.
