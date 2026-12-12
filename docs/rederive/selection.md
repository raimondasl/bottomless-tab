# Sheet `selection`: R31, proposal quality against selection quality (C41)

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/selection.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field
names, paths, settings, seed strings and file pins.

Pointers of the form `PREREG.md:NNN`, `PLAN.md:NNN`, `results/decisions.md:NNN` and `docs/...` are to approved texts the
writer may read. "**[from the original's code]**" marks a choice that no approved text settles and that this sheet
restates from the original program (`analysis/m4_selection.py`, which the writer never opens). On such a point a match
shows only that the original computes what its own choice says.

## 1. What it re-derives

R31 compares, per arm and validation size n, how good the logged proposals were (proposal quality) with how well the
loop's acceptance rule picked among them (selection quality). Each valid, labelled proposal of a loop is scored against
its logged parent, in standard-error units. The rule's captured true gain (G_rule) is set against an oracle selector that
accepts exactly the truly improving proposals (G_oracle) and a random selector at the loop's own acceptance rate
(G_random). The index SQ = (ΣG_rule − ΣG_random) / (ΣG_oracle − ΣG_random) and the random selector's false-promotion
rate are the printed tokens, each with a two-stage cluster bootstrap interval (B = 2,000). The reading is exploratory.

## 2. Where it runs

**Official machine: the 285H** (one run, all 32 tokens), as the plan's table says (`results/decisions.md:12066`).
Reason: two of the four token groups read records the N100 does not hold. The gated arms' loops
(`m3-online-confirmation`) are on the 285H only, and the N100 holds only part of `m3-real-greedy`'s loops (its
`partition.json` lists more loops than the N100 has folders). The 285H holds every run's loop records. The program needs
the shared loop reader's output (`docs/rederive/loops.md`), whose official run is also on the 285H, so this program runs
in the same window, after that output has passed its comparison.

**What the N100 holds for trying the program** (`ls results/raw/loops/`):
- *Run folders with loop records* (`<run>/loops/<loop_id>/`, each with `spec.json`, `loop.json`, `proposals.jsonl` and
  `attempts/`): `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`, `pilot-c2-20261014`, `pilot-controls-20261010`,
  `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`, `pilot-luna-20261010`, `shakedown-20261006`.
  - `m2-f1-grid` is complete on the N100: every loop its committed `partition.json` lists has a folder.
  - `m3-real-greedy` is partial: only some of its listed loops have folders.
- *Not on the N100:* `m2-controls`, `m2-f0f3`, `m2-f0f3-d89`, `m2-k300`, `m2-d2`, `m3-second-proposer`,
  `m3-online-confirmation`, `m3-real-online`.
- *Not inputs:* `diag-*`, `draws/`, `m2-strategy-tag*`, `m3-strategy-audit*`.
- *Pilot loops with full attempts and `arrays.npz`:* `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006`. This unit reads no arrays and no `train.py`. The pilot
  runs (namespace `pilot`) serve only as format examples: pass them with `--scm-runs` to exercise the code; no token is
  in the `pilot` namespace, so every token is then `not_computed`, and `groups.json` (section 8) shows the mechanics.
- *The loop reader's output* must exist first on the N100 too: run `analysis.rederive.loops` with `--runs` naming the
  runs to try.

**What an N100 try can and cannot show.** The luna F1 SCM group's loops all come from `m2-f1-grid` (section 3.2), which
is complete on the N100, so a try computes the `C41.sq_*`, `C41.fprr_*` and `C41.range_*` tokens on the full group
(open point 2). The gated-arm tokens (`C41.fresh_*`, `C41.traincv_*`) cannot be computed there, and the real tokens
(`C41.real_*`) only on a partial group (written only under `--trial`, section 8).

## 3. Inputs and formats

Of the shared first-stage programs, this unit reads only the loop reader's output (section 3.4). It does not use the edit
table (`docs/rederive/edits.md`), which holds accepted edits only, while P holds every valid labelled proposal. Nor does
it use the shadow-split replay (`docs/rederive/replay.md`). The per-proposal fields come from the raw
`proposals.jsonl` (section 3.5).

### 3.1 Roots and options (command-line options with defaults)

- `--raw-root`, default `results/raw/loops`: `<raw-root>/<run>/loops/<loop_id>/proposals.jsonl`.
- `--committed-root`, default `results/loops`: `<committed-root>/<run>/partition.json`.
- `--loops-file`, default `<parent of --out>/loops/loops.jsonl`: the shared loop reader's `loops.jsonl`
  (`docs/rederive/loops.md` section 8), in the plan's layout `results/rederive/<run_id>/<group>/`.
- `--scm-runs`, default the SCM list of section 3.2; `--real-runs`, default the real list. Each is a comma-separated list
  of run ids, read in the given order, a run named twice read once (first occurrence kept).
- `--K`, default 100 (the read K); `--B`, default 2000.
- `--pins FILE`, repeatable, optional (section 3.6).
- `--trial`, a flag (section 8).

### 3.2 The run lists, and which runs hold each token's loops

The original ran twice, one namespace per call (`results/decisions.md:10714-10719`, `:10820`; the commands are in the
runs' `meta.json`, which the writer does not open):
- **SCM call** (namespace `main`), runs in this order: `m2-f1-grid`, `m2-controls`, `m2-f0f3`, `m2-f0f3-d89`,
  `m2-k300`, `m2-d2`, `m3-second-proposer`, `m3-online-confirmation`. The last was added to the spec's list at
  `results/decisions.md:10820`, since the approved statistic allows gated arms and labels them.
- **Real call** (namespace `real`): `m3-real-greedy`, `m3-real-online`.

Both calls used K = 100, B = 2,000, the edit flag `accepted` and dT rows `as_logged` (the defaults of sections 4-6).
The program makes both calls in one run; groups are keyed by namespace, and each group's statistics depend only on its
own loops and its own seed streams (section 6), so one run gives what the two calls gave.

**The token groups and the runs that hold their loops.** This comes from the file list the original run recorded as
read (input paths only, no values). It lets a try on a partial copy decide whether a group is complete:

| Group (namespace, arm string, n) | Runs holding its loops |
|---|---|
| (`main`, `F1/D1/K100/luna-flex`, 200 / 2000 / 20000) | `m2-f1-grid` only |
| (`main`, `F1-fresh-seed/D1/K100/luna-flex`, 200) | `m3-online-confirmation` only |
| (`main`, `F1-train-cv/D1/K100/luna-flex`, 200) | `m3-online-confirmation` only |
| (`real`, `F1/D1/K100/luna-flex`, 200 / 2000) | `m3-real-greedy` only (`m3-real-online` holds only the gated arms) |

The program still reads every present run of both lists and groups all loops it reads. If a loop of a token's group
turns up in a run the table does not name, the program includes it, as the original did, and writes a note on that
token (the table would then be wrong; report it).

### 3.3 `partition.json` (committed, per run, under `--committed-root`)

One JSON object. Only `loops` is read: the ordered list of the run's configured loop ids. The order matters: it is the
order of the loops within the run, and so the bootstrap's unit order (section 6). If the file or the list is absent, the
order is the sorted names of the folders under `<raw-root>/<run>/loops/` **[from the original's code]**.

### 3.4 The loop reader's `loops.jsonl` (one JSON object per started loop; `docs/rederive/loops.md` sections 4-5)

The per-loop quantities come from this file, not from `spec.json` or `loop.json` again. Fields used:

| Field | Type | Meaning (loops sheet section) |
|---|---|---|
| `run_id`, `loop_id` | str | the key (this sheet's 3.6) |
| `namespace` | str | `main` or `real` (or `pilot` in a try) (4.3) |
| `instance_id` | str | SCM instance `pool-NNN` or real dataset name; the bootstrap's cluster (4.3) |
| `draw` | int | training draw (4.3); bookkeeping only |
| `n_val` | int | n, the validation rows (4.3) |
| `arm` | str | the spec's feedback arm: `F1`, `F0`, `F3`, `F1-fresh-seed`, `F1-train-cv`, ... (4.3) |
| `disclosure` | str or null | `D1`, `D2` (4.3) |
| `K` | int or null | the loop's own budget (4.3) |
| `proposer_label` | str | e.g. `luna-flex` (4.3) |
| `done` | bool | `loop.json` says done and the loop has at least one record (4.2) |
| `truncated` | bool | `loop.json`'s `truncated`, false without the file (5.1) |
| `sigma0_ll` | float or null, nats | σ0 of the draw's starter (4.6) |
| `reads[]` | list | the reads at the nested K's (4.8); the entry whose `K` equals the read K is used: its `incumbent` (int or null), `K_read` and `truncated` |
| `machine`, `machine_time_factor` | str; number or null | bookkeeping only (`groups.json`) |

A not-done loop's line has an empty `reads` list. A key absent from a line reads as null. The loop reader writes a
read at each of ten, thirty, one hundred and three hundred that does not exceed the loop's own K, plus K itself. Every
loop of the listed runs has its own K at least the read K, so a done loop that reached the read K has its entry. A done
loop whose own K is below the read K refuses the run: the loop reader writes no read there, and the original would
still have read it.

### 3.5 `proposals.jsonl` (raw, per loop, under `<raw-root>/<run>/loops/<loop_id>/`)

One JSON object per committed attempt (design `docs/m1-harness-design.md:536-551`; `harness/records.py`). Read it as
`harness.records.read_jsonl` does (`harness/records.py:308-323`, which the writer may import): complete lines in order, a
torn last line without a final newline ignored, a damaged complete line stopping the run. Sort the records by `a`.
Fields used:

| Field | Type, units | Meaning |
|---|---|---|
| `a` | int | attempt index; `a` = 0 is the starting incumbent (starter, or C2's base) |
| `k` | int | the counting index after this attempt (it already follows the spec's counting) |
| `status` | str | `valid` or `failed` |
| `accepted` | bool | the loop's own final accept flag: after the predict headroom rule, and on a gated arm after the online gate (`harness/gated.py:1-40`, "What is recorded") |
| `label` | bool or null | 1[dT_ll > δ] as logged, with the proposal's own δ on its own label rows (design `:521-527`; `PREREG.md:224-229`) |
| `label_status` | str or null | `resolved` or `unresolved` (an unresolved label is a prefix label whose near-δ rescore failed; design `:355`) |
| `dT_ll` | float or null, nats | T(parent) − T(child), the exact log-loss difference on the label rows against the logged parent (design `:509`, `:546`); positive is an improvement |

Not read: `would_accept`, `accept_blocked` (they matter only under the `would_accept` edit flag, which no token uses),
`dT_ll_prefix`, `label_rows` (only under the `common` dT-rows sensitivity, which no token uses), arrays, code.

### 3.6 Keys, and the pins

**Keys.**
- A loop is (`run_id`, `loop_id`). A loop reader line links to its raw folder `<raw-root>/<run_id>/loops/<loop_id>/`,
  and to its run's `partition.json` by `run_id`.
- A proposal is (`run_id`, `loop_id`, `a`).
- A group is (`namespace`, arm string, `n_val`), the arm string as section 4.6 builds it.
- A (`run_id`, `loop_id`) met twice in `--loops-file` refuses the run. So does a loop reader line of a listed run whose
  `loop_id` the run's `partition.json` does not list, or lines of one run whose order differs from the partition's
  order.

**Pins of the committed `partition.json` files** (the original runs recorded these sha256s; the current files match,
checked with `sha256sum` when this sheet was written). The program checks each before use and refuses a mismatch:

| Run | `partition.json` sha256 |
|---|---|
| `m2-f1-grid` | `55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79` |
| `m2-controls` | `e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f` |
| `m2-f0f3` | `252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23` |
| `m2-f0f3-d89` | `65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c` |
| `m2-k300` | `fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73` |
| `m2-d2` | `d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8` |
| `m3-second-proposer` | `84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3` |
| `m3-online-confirmation` | `66f7434e945aad7d2f48f06f88755edafa4f33765ef858025371fe480e7dadc1` |
| `m3-real-greedy` | `49349b10750af44fcca9c2837e0d1416f4ce7d1176a6ccd5f333c1dff1a927cf` |
| `m3-real-online` | `340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e` |

A run outside these lists (a pilot in a try) has no pin; its hash is recorded.

**Per-loop pins (`--pins FILE`, optional, repeatable).** The original runs recorded the sha256 of every `spec.json`,
`loop.json` and `proposals.jsonl` they read, in their `meta.json` `inputs`. The writer never opens those files. The main
session passes them at run time: `results/m4-selection/m4-selection-20261129/meta.json` and
`results/m4-selection/m4-selection-real-20261129/meta.json`. Shape: a JSON object whose `inputs` is a list of objects
with `path` (repository-relative, forward slashes, e.g. `results/raw/loops/<run>/loops/<loop_id>/proposals.jsonl`, or
starting `<raw-root>/` when the original's raw root lay outside the repository) and `sha256`. Match a pin to a file
this program reads by the part of the path after `results/raw/loops/` (or after `<raw-root>/`), against
`<run>/loops/<loop_id>/<file name>`; committed paths by the part after `results/loops/`. Pins for files this program does
not read (`spec.json`, `loop.json`, ledgers, committed `meta.json` and `sessions.jsonl`) are ignored here: the loop
reader's own `meta.json` records their hashes. A mismatch on a `proposals.jsonl` does not stop the run. It is counted,
listed in `meta.json`, printed as a count, and noted on every token whose group read that file.

## 4. Definitions

**Approved texts.**
- `PREREG.md:754-760` (section 6.3, quoting PLAN §10, `PLAN.md:421-424`): proposal quality is the exact E[ΔT] and
  P(ΔT > δ) per proposal. Selection quality is the true gain the acceptance rule captures on the logged proposals,
  compared with an oracle selector (accept iff ΔT > δ) and a random selector at the same acceptance rate. It is an
  offline, per-edit approximation (`PREREG.md:758`, `:826`). It is part of headline figure 2 (`PLAN.md:476`).
- **R31's statistic, approved:** `results/decisions.md:10484-10491` (the M4 entry's item 4, approved with #252's merge).
- **The build's choices:** `results/decisions.md:10714-10719`. The module's statistic text is "the precise form of"
  item 4. Its further readings are "as built": G per loop as a mean, r per loop, the random selector's FPR pooled. Its
  seed parts carry no namespace or subset part.
- **The run lists:** `results/decisions.md:10820`.
- **The approval and the files' header line:** `results/decisions.md:11025`.
- **Units and labels:** SU, `PREREG.md:207`, `:216-220`. The label and δ, `PREREG.md:210`, `:224-229`, and design
  `docs/m1-harness-design.md:521-527`.
- **Truncated loops:** `PREREG.md:1198-1201`. The primary reading uses done loops, truncated ones included
  (`PREREG.md:1207`).
- **The bootstrap:** the two-stage cluster bootstrap (`PREREG.md:1098`). Its generator, draw order and units are in
  `docs/g3-interface.md:494-525`, and its quantile in `:533-536`.
- **The read at K:** `docs/rederive/loops.md` section 4.8 (`PREREG.md:714`, `:1198-1201`).

### 4.1 Which loops, and in what order

1. For each call (SCM, then real), take the call's runs in list order. A run is **present** when
   `<raw-root>/<run>/loops/` exists; an absent run is listed in `meta.json`. For each present run, take its loop ids in
   `partition.json` order (section 3.3).
2. A listed loop with a line in `--loops-file` is **started**. A listed loop without one is **not started** when its
   folder has no `spec.json` (test the file's existence only; do not read it). It is counted per run and otherwise
   skipped. A listed loop without a line whose folder does have `spec.json` refuses the run: the loops file does not
   cover this raw copy.
3. Every started loop is either **used** or **left out** (section 4.2). The used loops, in this order (call order, run
   order, partition order), are "the loop list". Every group keeps the loop list's order (section 6 depends on it).

### 4.2 Loops left out (counted per reason, never in any group)

In this order of checks, each **[from the original's code]**. The first two follow `PREREG.md:1207`, and the third
`PREREG.md:1199-1201` with the loops sheet's 4.8:
- **"not done"**: the line's `done` is not true.
- **"no read at K"**: the line's `reads` has no entry whose `K` equals the read K (100). The loop is not done that far
  and was not stopped by `max_attempts`.
- **"read excluded by the loop's truncated_K_rule"**: that entry's `incumbent` is null (the `exclude` rule on a
  truncated loop).
- **"no sigma0_ll"**: `sigma0_ll` is null, absent or exactly 0.

### 4.3 The proposals P of a used loop (`results/decisions.md:10484`; **[from the original's code]** for the details)

1. **The attempts made by the read at K.** Sort the loop's records by `a`. Let reached = the last record's `k`. If
   K ≤ reached, take the records with `k` ≤ K. Otherwise (a truncated loop read by carry-forward or at t_max), take every
   record. **[from the original's code]**: the same set as the loop reader's E4 counts (`docs/rederive/loops.md`
   section 4.11, "the records made by the read").
2. Among them, a **valid attempt** has `a` ≥ 1 and `status` equal to `valid`. Index 0 is never a proposal.
3. A valid attempt whose `label` is null, or whose `label_status` is `unresolved`, is **unresolved**. It is counted
   (`unresolved`, and `label_status_unresolved` when its `label_status` is `unresolved`) and left out of P.
   Decisions `:10484`: "over valid labelled proposals (unresolved labels are counted beside it)".
4. A remaining attempt whose `label` is not a JSON boolean refuses the run, with an error naming run, loop and `a`
   only **[from the original's code]**.
5. A remaining attempt whose `dT_ll` is null is counted (`no_dT`) and left out of P **[from the original's code]**.
6. Every other valid attempt is a **proposal in P**. Its label and `dT_ll` are read as logged. A prefix-scored,
   unaccepted proposal carries a prefix-row dT and label, and an accepted or near-δ one carries full-set ones
   (`PREREG.md:348-357`). The rows are mixed as logged; no row set is made common (dT rows `as_logged`).

### 4.4 Each proposal's dT in SU

- **su** = `sigma0_ll` / √`n_val`, with n_val as an integer (`PREREG.md:207`, `:216-220`).
- **dT_SU(p)** = p's `dT_ll` / su. Divide each proposal's dT by su first, then sum; the summation order is the record
  order **[from the original's code]**. Any order agrees within the E rule's tolerance.

### 4.5 Per-loop counts and sums (one used loop)

Over the proposals p in P:
- **P_count** (`proposals`): the number of proposals in P.
- **true** (`true`): the number with `label` true.
- **selected** (`selected`): the number with `accepted` exactly true. A value that is not the JSON literal `true`
  counts as not selected **[from the original's code]**. "Accepted" is the record's own flag, the primary edit set
  (decisions `:10484`, "the acceptance share"; `PREREG.md:838`, "`accepted` is the primary edit set"). On a gated arm
  it is the online gate's final flag (section 4.9).
- **selected_false** (`selected_false`): the number selected whose label is false.
- **valid** (`valid`): the valid attempts of 4.3 step 2, including the unresolved and no-dT ones. Bookkeeping only.
- **S_dT** (`dT_SU`): the sum of dT_SU over P.
- **G_rule**: the sum of dT_SU over the selected proposals in P. Decisions `:10485`: "Σ ΔT_SU over accepted proposals".
- **G_oracle**: the sum of dT_SU over the proposals in P whose label is true. Decisions `:10486`; this is the oracle that
  accepts iff ΔT > δ, `PREREG.md:757`.
- **r**: selected / P_count when P_count > 0; undefined (null) when P is empty. Decisions `:10487` ("r the acceptance
  share"); r per loop, `:10716`.
- **G_random** = r × S_dT when P_count > 0, else 0. Decisions `:10487`. It is the expected gain of a random selector that
  accepts the same share of P as the rule did, in this loop (`:10716`: "r per loop").
- A used loop with P empty contributes 0 to every count and sum, and still counts as a loop: it adds 1 to the number of
  loops in G_rule's, G_oracle's and G_random's denominators **[from the original's code]**.

The quantities in parentheses are the original's per-loop field names, kept in `selection_loops.jsonl` (section 8).

### 4.6 Groups

- **The arm string** of a loop is its `arm`, `disclosure`, `"K"` followed by its own `K`, and its `proposer_label`,
  joined by `/`. A null `disclosure` or `K` is left out of the join; a null `arm` or `proposer_label` is written as
  the text `None` **[from the original's code]**. Examples: `F1/D1/K100/luna-flex`, `F1-fresh-seed/D1/K100/luna-flex`.
- **A group** is the used loops sharing (`namespace`, arm string, `n_val`), in loop-list order. Decisions `:10484`:
  "per arm and n". The token rows are the subset **all**: every used loop, truncated loops included. Decisions
  `:10490` also asks for a "without truncated loops" reading; no token reads it, so it is not computed (open point 6).
- Loops of one group run on different machines or time factors are pooled in one group **[from the original's code]**
  (decisions `:10718`). It does not arise in the token groups and changes no value.

### 4.7 The group statistics (ratios of sums over the group's loops)

Each statistic is Σ num / Σ den over the group's loops, with a per-loop numerator and denominator. Decisions `:10488`
gives the ratio of sums for SQ. For the other statistics the per-loop parts below are **[from the original's code]**,
and `:10716` records the "means per loop" and "pooled" choices.

| Statistic | Per-loop numerator | Per-loop denominator | Token use |
|---|---|---|---|
| `mean_dT_SU` | S_dT | P_count | none |
| `p_improve` | true | P_count | none |
| `accept_rate` | selected | P_count | none |
| `G_rule` | G_rule | 1 | none |
| `G_oracle` | G_oracle | 1 | none |
| `G_random` | G_random | 1 | none |
| **`SQ`** | G_rule − G_random | G_oracle − G_random | `C41.sq_*`, `C41.fresh_sq*`, `C41.traincv_sq*`, `C41.real_sq_*`, `C41.range_*` |
| `fpr_rule` | selected_false | selected | none |
| **`fpr_random`** | P_count − true | P_count | `C41.fprr_*` |

- **The point** of a statistic is Σ num / Σ den, both summed over the group's loops as double-precision floats, when
  Σ den is above 0. Otherwise it is **undefined**: no value, and the token goes to `not_computed` with the reason
  "undefined: Σ den ≤ 0" (decisions `:10488` for SQ; the same rule for every statistic **[from the original's code]**).
- **SQ** = Σ(G_rule − G_random) / Σ(G_oracle − G_random). It is 1 when the rule captures what the oracle captures, and
  0 when it does no better than the random selector at its own rate. It can lie outside [0, 1].
- **fpr_random**, the random selector's false-promotion rate, is the pooled share of proposals in P whose label is not
  true: Σ(P_count − true) / Σ P_count, that is 1 − `p_improve`. Decisions `:10489` gives "the false-promotion rates of
  the rule and of a random selector … beside it". It is pooled over P and not weighted by each loop's r
  (`:10716`, "the random selector's FPR pooled"), since a random selector promotes a false proposal with the
  proposals' own false share.
- Only `SQ` and `fpr_random` are tokens. The other seven are listed so that `groups.json` can carry them for a miss
  investigator; the program may compute them all.

### 4.8 The intervals

Each token's 95 per cent interval is the percentile interval of the statistic's B two-stage bootstrap replicates over
the group's loops (decisions `:10490`; `PREREG.md:1098`). Section 6 gives the replicates and the quantile exactly.

### 4.9 Gated arms

The gated arms are exactly the spec arms `F1-fresh-seed` and `F1-train-cv` (`harness/rules.py:44`, `GATED_ARMS`; the
writer may read it). Their loops are read like any other. Their `accepted` flags come from the online gate, which ran
after F1's chain (`harness/gated.py:1-40`), so for them "the rule" is greedy followed by the gate. The original allows
them and labels their rows (decisions `:10820`). The program writes a note on each gated-arm token: "gated arm:
accepted flags from the online gate".

### 4.10 Writing values

- Every value is written unrounded, as a JSON number at full double precision. The comparator formats it.
- A point that is undefined, or an interval end that is infinite (no defined replicate), is not written in `values`.
  It goes to `not_computed` with its reason.
- `C41.range_lo` and `C41.range_hi` are the same numbers as `C41.sq_n200` and `C41.sq_n20000`. The spec prints them
  unsigned.

## 5. Tokens

Group abbreviations, each subset "all" (section 4.6):
- **L(n)** = (`main`, `F1/D1/K100/luna-flex`, n): the luna F1 SCM grid.
- **FS** = (`main`, `F1-fresh-seed/D1/K100/luna-flex`, 200): the fresh-seed gated arm.
- **TC** = (`main`, `F1-train-cv/D1/K100/luna-flex`, 200): the training-CV gated arm.
- **R(n)** = (`real`, `F1/D1/K100/luna-flex`, n): luna F1 on the real datasets.

"Point" is section 4.7's point. "Lo" and "hi" are section 6's interval ends at level 95 per cent.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C41.fprr_n200` | random selector's FPR, luna F1 SCM, n = 200 | `fpr_random` point of L(200), 4.7 | fixed:3 | E | |
| `C41.fprr_n2000` | the same, n = 2,000 | `fpr_random` point of L(2000), 4.7 | fixed:3 | E | |
| `C41.fprr_n20000` | the same, n = 20,000 | `fpr_random` point of L(20000), 4.7 | fixed:3 | E | |
| `C41.fprr_n20000_hi` | its 95% interval, upper end, n = 20,000 | `fpr_random` hi of L(20000), section 6 | fixed:3 | B | seed scheme reproduced, so rule E |
| `C41.fprr_n20000_lo` | its 95% interval, lower end, n = 20,000 | `fpr_random` lo of L(20000), section 6 | fixed:3 | B | as above |
| `C41.fprr_n2000_hi` | upper end, n = 2,000 | `fpr_random` hi of L(2000), section 6 | fixed:3 | B | as above |
| `C41.fprr_n2000_lo` | lower end, n = 2,000 | `fpr_random` lo of L(2000), section 6 | fixed:3 | B | as above |
| `C41.fprr_n200_hi` | upper end, n = 200 | `fpr_random` hi of L(200), section 6 | fixed:3 | B | as above |
| `C41.fprr_n200_lo` | lower end, n = 200 | `fpr_random` lo of L(200), section 6 | fixed:3 | B | as above |
| `C41.fresh_sq` | SQ of the fresh-seed gated arm, SCM, n = 200 | `SQ` point of FS, 4.7 | signed:2 | E | gated arm (4.9) |
| `C41.fresh_sq_hi` | its 95% interval, upper end | `SQ` hi of FS, section 6 | signed:2 | B | gated arm; seed scheme reproduced, so rule E |
| `C41.fresh_sq_lo` | its 95% interval, lower end | `SQ` lo of FS, section 6 | signed:2 | B | as above |
| `C41.range_hi` | the upper end of the draft's "SQ across n" range: SQ at n = 20,000, luna F1 SCM | `SQ` point of L(20000), 4.7 | fixed:2 | E | same number as `C41.sq_n20000`, printed unsigned |
| `C41.range_lo` | the lower end of that range: SQ at n = 200, luna F1 SCM | `SQ` point of L(200), 4.7 | fixed:2 | E | same number as `C41.sq_n200`, printed unsigned |
| `C41.sq_n200` | SQ, luna F1 SCM, n = 200 | `SQ` point of L(200), 4.7 | signed:2 | E | |
| `C41.sq_n2000` | SQ, luna F1 SCM, n = 2,000 | `SQ` point of L(2000), 4.7 | signed:2 | E | |
| `C41.sq_n20000` | SQ, luna F1 SCM, n = 20,000 | `SQ` point of L(20000), 4.7 | signed:2 | E | |
| `C41.sq_n20000_hi` | its 95% interval, upper end, n = 20,000 | `SQ` hi of L(20000), section 6 | signed:2 | B | seed scheme reproduced, so rule E |
| `C41.sq_n20000_lo` | its 95% interval, lower end, n = 20,000 | `SQ` lo of L(20000), section 6 | signed:2 | B | as above |
| `C41.sq_n2000_hi` | upper end, n = 2,000 | `SQ` hi of L(2000), section 6 | signed:2 | B | as above |
| `C41.sq_n2000_lo` | lower end, n = 2,000 | `SQ` lo of L(2000), section 6 | signed:2 | B | as above |
| `C41.sq_n200_hi` | upper end, n = 200 | `SQ` hi of L(200), section 6 | signed:2 | B | as above |
| `C41.sq_n200_lo` | lower end, n = 200 | `SQ` lo of L(200), section 6 | signed:2 | B | as above |
| `C41.traincv_sq` | SQ of the training-CV gated arm, SCM, n = 200 | `SQ` point of TC, 4.7 | signed:2 | E | gated arm (4.9) |
| `C41.traincv_sq_hi` | its 95% interval, upper end | `SQ` hi of TC, section 6 | signed:2 | B | gated arm; seed scheme reproduced, so rule E |
| `C41.traincv_sq_lo` | its 95% interval, lower end | `SQ` lo of TC, section 6 | signed:2 | B | as above |
| `C41.real_sq_n200` | SQ, luna F1 on real data, n = 200 | `SQ` point of R(200), 4.7 | signed:2 | E | real namespace |
| `C41.real_sq_n2000` | SQ, luna F1 on real data, n = 2,000 | `SQ` point of R(2000), 4.7 | signed:2 | E | real namespace |
| `C41.real_sq_n2000_hi` | its 95% interval, upper end, n = 2,000 | `SQ` hi of R(2000), section 6 | signed:2 | B | same seed strings as the SCM group of the same arm and n (6.2) |
| `C41.real_sq_n2000_lo` | its 95% interval, lower end, n = 2,000 | `SQ` lo of R(2000), section 6 | signed:2 | B | as above |
| `C41.real_sq_n200_hi` | upper end, n = 200 | `SQ` hi of R(200), section 6 | signed:2 | B | as above |
| `C41.real_sq_n200_lo` | lower end, n = 200 | `SQ` lo of R(200), section 6 | signed:2 | B | as above |

Each source is `results/m4-selection/m4-selection-20261129/summary.json` (the `main` tokens) or
`results/m4-selection/m4-selection-real-20261129/summary.json` (the `C41.real_*` tokens), at `rows[]` with
`subset` "all", under `selection.SQ` or `selection.fpr_random`, `point` or `ci95` [0] (lo) and [1] (hi). The writer
never opens them.

## 6. Resampling and seeds

**Approved texts.** Decisions `:10490` sets the two-stage cluster bootstrap of `PREREG.md:1098` with B = 2,000, and
`:10488` makes a replicate whose denominator is ≤ 0 undefined, dropped and counted. The generator and draw order are in
`docs/g3-interface.md` sections 6.1-6.3 (`:494-525`), and the quantile in section 6.4 (`:533-536`). Decisions
`:10717` says the seed parts carry no namespace or subset part. The exact parts below are **[from the original's
code]**, as the original runs' `meta.json` recorded them (`seed`, `seed_strings`).

### 6.1 Unit, strata and B

- **Unit:** the loop (each loop of the group is its own unit), as for a statistic of one arm at one n. Units are
  numbered 0, 1, 2, … in the group's loop-list order (section 4.1). That order is part of the scheme.
- **Strata (clusters):** each unit's `instance_id`. The clusters are numbered in order of first appearance among the
  units.
- **B = 2,000** replicates per statistic per group.

### 6.2 The generator for one (group, statistic)

- **Parts:** (`"inference"`, `"m4-selection"`, arm string, `"n"` followed by n_val, statistic name). For example, the
  stream of `C41.sq_n200` has the parts `inference`, `m4-selection`, `F1/D1/K100/luna-flex`, `n200` and `SQ`. The arm
  string is **one** part, slashes included.
- **Seed string** (for the record): `20261016/inference/m4-selection/<arm string>/n<n>/<stat>`, for example
  `20261016/inference/m4-selection/F1/D1/K100/luna-flex/n200/SQ` and
  `20261016/inference/m4-selection/F1/D1/K100/luna-flex/n20000/fpr_random`.
- **Generator:** `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), …, crc32(p_5)]))`, where
  crc32 is `zlib.crc32` of the part's text encoded as UTF-8 (`docs/g3-interface.md:498-503`).
- Each statistic has its own stream, so `SQ` and `fpr_random` of one group are drawn independently.
- No namespace part: R(200)'s `SQ` stream has the same seed string as L(200)'s. The units differ, so the replicates
  differ. This is the original's disclosed choice (decisions `:10717`) and is reproduced as is.
- No subset part.

### 6.3 The multiplicities (`docs/g3-interface.md:505-515`)

With U units, cluster labels u_0 … u_{U−1} and I distinct clusters (groups of unit indices, in first-appearance order):
for each replicate b = 1 … B in order:
1. If I = 1, the drawn clusters are the one cluster, and no instance-stage draw is made. Otherwise draw
   `G.integers(0, I, I)` and take the clusters in that drawn order.
2. For each drawn cluster in turn, of size s, draw `G.integers(0, s, s)` and add 1 to the multiplicity of each drawn
   unit.
3. Row b of the (B, U) matrix W is replicate b's multiplicities.

### 6.4 A replicate's value

d_b = Σ_i W[b, i] · den_i and m_b = Σ_i W[b, i] · num_i, with section 4.7's per-loop parts. The replicate is m_b / d_b
when d_b > 0, and **undefined** otherwise.

### 6.5 The interval and the quantile convention (`docs/g3-interface.md:533-536`; descriptive "drop" rule)

- Drop the undefined replicates. Count them, and write the count in `groups.json` and `meta.json`.
- With L the level as the float 95/100 and q = (1 − L)/2 computed in floating point: lo = the q-quantile and hi = the
  (1 − q)-quantile of the defined replicates.
- The quantile is numpy's default (linear) method: on the sorted values s_0 … s_{N−1}, h = (N − 1)·q, i = ⌊h⌋,
  f = h − i, and the result is s_i + f·(s_{i+1} − s_i), or s_i when f = 0. `numpy.quantile(x, q)` with its default
  method computes this.
- If no replicate is defined, both ends are infinite, so not computed.
- The point (section 4.7) is not used by the interval.

### 6.6 Can the writer reproduce the replicates exactly?

**Yes.** The generator, the parts, the draw order, the unit order and B are all written above. numpy's `default_rng`
(PCG64 through `SeedSequence`) and `Generator.integers` are deterministic for a given numpy. The original ran on the
numpy version that `uv.lock` pins (the original runs' `meta.json` `packages` record the same version). So the plan's
B rule takes its first branch: the interval tokens are judged by rule E. The matrix-vector sums may differ from the
original's in summation order by rounding only, well inside the E rule's 1e-9 relative tolerance. If the program
cannot reproduce the scheme, it must say so in `meta.json` (`seed_scheme_reproduced: false`) and use at least
B = 2,000, so that the plan's second B branch applies.

## 7. Not redone

The program starts from stored outputs of these steps:
- **The loops themselves.** The LLM calls, the sandbox fits and predictions, and the oracle scoring on private rows are
  not redone. They produced each record's `dT_ll`, `label`, `label_status`, `status` and `k`, and the loop's
  `accepted` flags. Stored file: `proposals.jsonl`.
- **The online gates' verdicts on the gated arms** (fresh-seed replay and training CV in the sandbox) are not redone.
  They are folded into those loops' `accepted` flags in `proposals.jsonl` (`harness/gated.py`).
- **σ0** (the oracle's σ0 of the draw's starter; on real data, as the real loops logged it) is not recomputed. Stored
  in `loop.json` `sigma0_ll`, read through the loop reader's `loops.jsonl`.
- **Done, truncated and the read at K** come from the loop reader's output (`docs/rederive/loops.md`). That output is
  compared field by field with the committed per-loop files before this unit uses it (decisions `:12093`).

Nothing here makes a paid call, uses Docker, the master seed or a key, or reads arrays.

## 8. The program's contract

- **Module:** `analysis/rederive/selection.py`.
- **Command:**
  `uv run python -m analysis.rederive.selection --out DIR [--raw-root results/raw/loops] [--committed-root results/loops]
  [--loops-file <parent of DIR>/loops/loops.jsonl] [--scm-runs RUN,...] [--real-runs RUN,...] [--K 100] [--B 2000]
  [--pins FILE ...] [--trial]`.
  `--out` is required. The run refuses if DIR already holds any output named below.
- **A token is complete** when every run the section 3.2 table names for its group was read, and that run has no
  listed loop that is not started. A complete token with a defined value goes to `values`. An incomplete token goes to
  `not_computed` with the reason (which run is absent, or that loops are missing), unless `--trial` is given: it then
  goes to `values` with the note "trial: incomplete inputs (…)". A run of the namespace's list that is absent but is
  not named for the token's group adds a note on that token: "runs absent (they hold none of this group's loops, per
  the sheet): …". The official run is made without `--trial`.
- **Outputs:**
  - `DIR/values.json`:
    `{"unit": "selection", "values": {<token id>: <unrounded number>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears exactly once, in `values` or in
    `not_computed`. Notes include the gated-arm note (4.9), pin mismatches (3.6), a loop found in a run the 3.2 table
    does not name, and the absent-run note.
  - `DIR/selection_loops.jsonl`: one line per used loop, in loop-list order, for a miss investigator. Fields:
    `run_id`, `loop_id`, `namespace`, `instance_id`, `draw`, `n_val`, `arm` (the arm string), `spec_arm`, `truncated`,
    `sigma0_ll`, `su`, `counts` {`valid`, `proposals`, `true`, `selected`, `selected_false`, `unresolved`,
    `label_status_unresolved`, `no_dT`}, `sums` {`dT_SU`, `G_rule`, `G_oracle`, `G_random`}, and `r`. These keys match
    the original's per-loop file of the same runs, so an investigator can compare them by (`run_id`, `loop_id`).
  - `DIR/groups.json`: one object per group of the loop list. Fields: `namespace`, `arm`, `n_val`, `subset` ("all"),
    `loops`, `truncated_loops`, `instances`, `machines` (the sorted distinct `<machine>@<machine_time_factor>` texts of
    its loops), the summed counts, and for each of the nine statistics of 4.7 its `point`, `ci95` [lo, hi], `B` and
    `undefined` (the count of undefined replicates). Undefined values are null.
  - `DIR/meta.json`:
    - `unit: "selection"`, the command, and the git commit and dirty flag;
    - start and end UTC, and CPU seconds;
    - K, B, the edit flag (`accepted`) and the dT rows (`as_logged`);
    - the seed (20261016) and every seed string used, per token;
    - `seed_scheme_reproduced` (true when section 6 is implemented as written);
    - the numpy version;
    - the runs read and the runs absent;
    - per run: loops listed, started, done, used, and left out by reason (4.2), and the not-started ids;
    - per group: loops and instances;
    - `inputs`: every file read with its path and sha256 (the loops file, each `partition.json`, each
      `proposals.jsonl`, each pin file);
    - the pin check: per pinned file, expected, found and match; the partition pins of 3.6; the count of mismatches;
    - each output file's sha256.
- **Console:** it prints only counts (runs, loops, files, tokens computed and not computed, pin mismatches), paths and
  sha256s. It never prints a value, a point, an interval end or a per-loop count of proposals, labels or acceptances.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1 before importing numpy.
  It reads raw records only through code.
- **Libraries:** numpy, the standard library, and `harness.records` (`read_jsonl`, `read_json`). `harness.rules`'
  `GATED_ARMS` may be imported for the gated-arm note. It does not import `harness.rules.read_at_K`, and nothing from
  `analysis/` outside `analysis/rederive/`.
- **Run time:** minutes; the original took a few minutes for both calls together.

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing script:** `analysis/m4_selection.py`.
- **What it imports from `analysis/`:** `analysis/inference.py` and `analysis/loop_summary.py`, and what those import
  from `analysis/` (`analysis/contention_rules.py`). In fact every file under `analysis/`
  except `analysis/rederive/` (the plan's rule), including `analysis/gated_summary.py`, `analysis/m4_estimands.py`,
  `analysis/m4_fig1.py` and the figure code under `analysis/figures/`.
- `gates/`, `controls/`, `anchor/`, `real/`.
- **Tests:** all of `tests/`, for example `tests/test_m4_selection.py`. `tests/reference_replay.py` is not used by this
  unit.
- **The target result folders:** `results/m4-selection/` (both run folders: `summary.json`, `summary.md`,
  `loops.jsonl`, `meta.json`). The `meta.json` files are passed to the program by the main session as `--pins`; the
  writer does not open them.
- **Files that carry the same numbers:**
  - `results/m4-estimands/` (R31's proposal quality is in its loop summaries);
  - `results/m4-figures/` and `results/gate-figures/` (figure 2's selection panel and its renders);
  - every other group's result folder;
  - in `results/loops/<run>/`, every file except `partition.json`.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.
- **`docs/rederive/tokens/`** (this group's token list included): two of its notes quote printed text (open point 1).
  This sheet's section 5 gives every token id, format and locator the writer needs.

## 10. Open points (for the main session)

1. **A leak in the token list.** In `docs/rederive/tokens/selection.json`, the notes of `C41.range_hi` and
   `C41.range_lo` each quote the printed text of the other end of the draft's range sentence. Those are the printed
   values of `C41.range_lo` and `C41.range_hi`, the same numbers as `C41.sq_n200` and `C41.sq_n20000`. This sheet bars
   the writer from `docs/rederive/tokens/` (section 9). The main session may scrub the two notes before any writer
   starts, and should check whether the sheet-scan script also scans the token files' notes.
2. **An N100 check of the luna SCM tokens.** The luna F1 SCM group's only run, `m2-f1-grid`, is complete on the N100.
   So a try there computes the luna SCM tokens (`C41.sq_*`, `C41.fprr_*`, `C41.range_*`) on the same loops, in the
   same order, with the same streams as the official run. With `--pins`, the try also checks every `proposals.jsonl`
   against the original's hashes. The main session may use that output as an early comparison, or make the N100 the
   official machine for those tokens (a split). This sheet keeps one official run on the 285H.
3. **Dependence on the loop reader.** Done, truncated, σ0 and the read at K come from `docs/rederive/loops.md`'s output,
   as the brief asks. If the main session wants this unit to stand alone, those four fields follow the loops sheet's
   sections 4.2, 4.6 and 4.8 from `spec.json` and `loop.json`.
4. **The header line of the committed selection files** says the statistic is "not a pre-registered or approved
   reading". Decisions `:11025` records that the statistic was approved with #252's merge and that the paper cites that
   entry. The role is exploratory either way. No computation depends on it.
5. **Readings that only the original's code fixes** (marked in section 4) are listed here for the S6 paragraph. They
   are the left-out reasons and their order, the strict `accepted` test, the refusal of a non-boolean label, the no-dT
   rule, the empty-P loop counting as a loop, the per-loop parts of the statistics other than SQ, and the exact seed
   parts. Decisions `:10716` names three of them (G per loop as a mean, r per loop, the random FPR pooled) as "as built".
6. **The "without truncated loops" subset** (decisions `:10490`, `PREREG.md:1201`) is not computed, since no token reads
   it. The original uses the same seed streams for both subsets.
7. **The interval level's float.** q is computed as (1 − L)/2 in floating point, L being the float nearest 95/100, as in
   the original. Writing q as the decimal literal differs by about one unit in the last place. The effect on an
   interval end is far below the E tolerance, but the sheet fixes the computed form.
8. **Original's identity, for a miss investigator:** module `analysis/m4_selection.py`, sha256
   `dd703c5e67fd13b07c2ded0fb45c69d79768928a135da06a94f59462c5e5e154` (decisions `:10680`). Both runs were made at
   commit `64463eac4b76cb493c2d0899ac2612e42febc691`, clean, under `PREREG.md` sha256
   `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`.
