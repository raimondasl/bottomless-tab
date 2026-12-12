# Sheet `loop-aggregates`: run, variant and group aggregates of the loop lines

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/loop_aggregates.py` from this sheet alone. The sheet holds no result value: only meanings, rules,
field names, paths, settings and file pins. Every token id of `docs/rederive/tokens/loop-aggregates.json` appears once
in section 5.

## 1. What it re-derives

The group's tokens are aggregates of per-loop quantities, all taken from the shared loop reader's output
(`docs/rederive/loops.md`):
- the main grid's true share E6 (point and 95% interval), its instance count and its mean true gain E2 in nats, per n;
- operational counts per proposer variant: loops, truncated loops, failure and time-out rates, one failure kind, the
  purity sample and impure counts, the predict headroom rule's blocks, and CPU per loop;
- P(ΔT > δ) per instance and the design effect of the criterion-3 rule;
- run-level bookkeeping: sessions, infra hashes, configured, not-started and not-done loops, and truncated loops by n;
- one reference pair's stored host and sandbox R_ref.

## 2. Where it runs

**Official run: the 285H, no split** (the plan's table, `results/decisions.md:12060`). Every token reads lines of the
shared loop reader (`docs/rederive/loops.md`), whose official lines for the M2-M4 runs are made on the 285H
(`loops.md` section 2). The N100 lacks the loop records of `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-c5-mixes`,
`m2-f0f3`, `m2-f0f3-d89`, `m2-c5-f0f3`, `m2-k300`, `m2-d2`, `m3-second-proposer`, `m3-online-confirmation` and
`m3-real-online`, and holds only part of `m3-real-greedy`'s. The program runs in the same 285H window as, and after, the
loop reader, and only after the loop reader's field comparison (`loops.md` section 5.3) has passed for the runs below.

The tokens of the set `grid` (section 4.1: `C10.*`, `C11.*`, `C12.*`, `C15.*`, `C90.*`, `F1S.*`) need only
`m2-f1-grid`'s lines and committed run records, and use no ledger field, so a try on the N100 computes them in full.
The 285H's values for them should be identical; a difference means the two machines' `m2-f1-grid` records differ (open
point 2).

**What the N100 holds for trying the program.** This unit reads no raw record itself; it reads the N100 loop reader's
output, which was made from these (`ls results/raw/loops/`):
- run folders with loop records (`<run>/loops/<loop_id>/` with `spec.json`, `loop.json`, `proposals.jsonl`,
  `attempts/`): `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy` (part), `pilot-c2-20261014`,
  `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `shakedown-20261006`;
- in `m2-f1-grid` and `m3-real-greedy` a loop folder holds only `spec.json`, `loop.json`, `proposals.jsonl` and
  `attempts/` (each attempt folder `train.py` only);
- not inputs: `diag-*`, `m2-strategy-tag*`, `m3-strategy-audit*`, `draws/`;
- the committed run records `results/loops/<run>/{partition.json, meta.json, sessions.jsonl}` of every run (in git,
  so on both machines).

**Pilot loops with full attempts and `arrays.npz`** (complete-format examples): `pilot-luna-20261010`,
`pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. This unit reads no array.
The pilot runs exercise code paths the grid lacks (failed and timed-out attempts, failure kinds, truncated or not-done
loops, controls), through the `--set` trial option of section 8.

## 3. Inputs and formats

### 3.1 The loop reader's output (the only data input)

The folder `--loops-dir` (default: the sibling `loops` of `--out`, that is `<parent of DIR>/loops`, so
`results/rederive/<run_id>/loops/` for an official run) holds, per `loops.md` section 8:
- `loops.jsonl`: one JSON object per **started** loop (done or not) of every run the loop reader read, in its order:
  runs in the loop reader's run order (`loops.md` section 3.2), and within a run in `partition.json` order
  (`loops.md` section 4.2).
- `runs.jsonl`: one JSON object per run read.
- `meta.json`: the runs read and skipped, each output file's sha256, the pin check, the command.

The program reads only these three files. It refuses when the sha256 of `loops.jsonl` or `runs.jsonl` differs from the
one the loop reader's `meta.json` records for it.

**Fields used from each `loops.jsonl` line** (meanings and derivations in `loops.md` sections 4-5; absent and null are
the same):

| Field | Type | Units / values | Meaning |
|---|---|---|---|
| `run_id`, `loop_id` | string | | the line's key |
| `experiment` | string | | the spec's costs.csv experiment label |
| `namespace`, `instance_id` | string | | where the loop ran |
| `draw`, `n_val` | int | | training draw, validation size |
| `arm` | string | `F1`, `F0`, ... | feedback arm |
| `proposer_label`, `proposer_kind` | string | | the spec's proposer label and kind |
| `setting_id`, `variant_id` | string | 12 hex | join ids (`loops.md` 4.4) |
| `done`, `truncated` | bool | | loop state from `loop.json` (`loops.md` 4.2, 5.1) |
| `cpu_core_hours` | number | core-hours | sum of the records' `cpu_seconds` / seconds per hour |
| `failures` | object or null | counts | `loops.md` 4.13; null for a loop with no records |
| `failures.attempts`, `.valid`, `.timeouts`, `.impure` | int | attempts | tried attempts (a > 0); valid ones; failed with a kind ending `_timeout`; failed with kind `impure` |
| `failures.purity_sampled`, `.purity_sampled_impure` | int | attempts | the V-independent purity sample, and its impure members |
| `failures.headroom_blocked`, `.headroom_blocked_would_accept` | int | attempts | valid attempts with `accept_blocked`; of those, `would_accept` true |
| `failures.kinds` | object | key → count | failed attempts per `"<failure_stage>/<failure_kind>"`, `"/completion"` appended when `failed_at` is set |
| `reads` | list | | one entry per read point; empty for a not-done loop (`loops.md` 4.8-4.9) |
| `reads[].K` | int | | the read point (10, 30, 100, 300 up to the loop's K, plus K) |
| `reads[].incumbent` | int or null | | the incumbent's attempt index |
| `reads[].E2` | number or absent | nats | true gain T_0 − T_K on the full private set; absent when T_K is unknown |
| `reads[].vgain` | number | nats | validation gain V_0 − V_K |
| `quality` | object or absent | | absent for a loop with no records |
| `quality.n_labelled`, `.n_improving` | int | proposals | valid proposals with a resolved label; of those, label true |
| `ref` | object or absent | | the reference pair joined by (namespace, instance_id, draw), then card hash (`loops.md` 4.10) |
| `ref.status` | string | `ok`, `pending`, `card mismatch`, `no reference`, `ambiguous` | |
| `ref.R_ref`, `ref.R_ref_sandbox` | number | nats | host and sandbox R_ref of an "ok" pair |

**Fields used from each `runs.jsonl` line** (`loops.md` 4.17): `run_id`; `sessions` (int, `sessions.jsonl` lines of
type `start`); `infra_hashes` (sorted list of the distinct non-empty `infra_hash` values of `meta.json`'s
`final.sessions`); `loops_in_config` (int or null, the length of `partition.json`'s `loops`); `loops_started`,
`loops_done` (int); `loops_pending` (list of ids, started and not done); `not_started` (list of ids, configured without
a `spec.json`).

**How records link.** A line belongs to a set (section 4.1) by its `run_id`. A run's `runs.jsonl` entry links by
`run_id`. Groups, variants and instances are fields of the line. Nothing joins across lines except by these fields.

### 3.2 Pins

- The loop reader's output files carry no fixed pin. The program records their sha256 and checks them against the loop
  reader's `meta.json` (section 3.1). The raw and committed inputs behind them are pinned in `loops.md` section 3.7.
- **Targets, for the main session only** (the program never opens them; sha256 from `sha256sum` now and, where noted,
  from the original runs' `meta.json` inputs):

  | File | sha256 |
  |---|---|
  | `results/loops/m2-f1-grid/summary.json` | `6310a3bdfe82a4393e7f8f5d4a53eb230638cb4d23569972811e85ffbb31ee77` |
  | `results/loops/m2-f1-grid/summary.md` | `72c8aa725298696fc3a54c8b6eb3df86c80e7434013e32f37311b901243ff6d1` |
  | `results/m4-estimands/m4-estimands-20261129/f1-controls/summary.json` (also in m4-ops' meta) | `26083d9512c9ea5d13ef7b3002eda1de930cc6dca7323e4e2913836251ceaeaf` |
  | `results/m4-estimands/m4-estimands-20261129/k300/summary.json` (also in m4-ops' meta) | `cb7594af5f3cb143f0b1a5690f6cf8685c0f3f72d0e4c515f2ed1eabb0346a16` |
  | `results/m4-estimands/m4-estimands-20261129/glm/summary.json` (m4-ops' meta) | `0e349de6836326af901f776067a3d2d94889059fb0ca14c7653fc9effc839df4` |
  | `results/m4-estimands/m4-estimands-20261129/real/summary.json` (m4-ops' meta) | `d0e0a873851493666e3f23178c945e5e4b8381e1f7308c9183f42dec61f9470e` |
  | `results/m4-ops/m4-ops-20261129/summary.json` | `e4a53260d7c50f6701cc1703178597c4864479ff41dc4f452e135f94b8ad295f` |
  | `results/m4-sensitivity/m4-sensitivity-20261129/summary.json` | `da27e52a8ecfbd46ef53297dc6e6b8a960e876b592627fe92dcfeaae070f10cc` |

- **The originals.** `m2-f1-grid`'s summary was written by `analysis/loop_summary.py` at commit `b6dfbfa`; the M4
  estimand summaries by the same script at `b056ff8`; `m4-ops-20261129` and `m4-sensitivity-20261129` (which only copy
  or count from those summaries) at `64463ea`. `git log b6dfbfa..HEAD -- analysis/loop_summary.py` lists no commit, so
  one definition covers every token.

## 4. Definitions

**Approved texts**, cited throughout:
- `PREREG.md`: SU and units `:203-212`; base rates `:228`, `:1187`, `:1211`; which R_ref `:242-245`; the estimands
  `:692-703` (E2 `:699`, E6 `:703`); ratios descriptive `:708`; the descriptive summaries' defaults `:712-720`
  (groups `:713`, reads `:714`, full-set T `:715`, bootstrap `:717`); the predict headroom rule's reporting `:571`;
  failure classes and cut replies `:1181-1184`; time-outs `:1191-1195`; truncated loops `:1198-1201`; which loops enter
  and not-done loops `:1206-1209`; replacements `:1177`.
- The design doc `docs/m1-harness-design.md` §2.6 (`:135-150`): groups and only-done loops `:139`; reads and
  truncation `:140`; E3/E6 bootstrap `:142`; criterion 3 and the design effect `:144`; the ops table (failure kinds,
  time-outs, the impure rate in the purity sample, the headroom rule's blocks, CPU, per group with a pooled row per
  variant) `:149`; §10.4's design effect `:976`.
- `results/decisions.md`: the criterion-3 rule `:792-799`; R45's order `:10494-10497`; the M4 run table `:10523`
  (`m4-sensitivity-20261129`, `m4-ops-20261129`); window 1's `loop_summary` groups `:10531-10539`.
- `docs/g3-interface.md` section 6.1-6.2 (`:496-515`): the generator, the seed string, the two-stage draw order.
- `docs/g3-runbook.md`: R45 `:1021-1029`; R54 `:1035-1038`.
- `PLAN.md:427`: the two-stage cluster bootstrap (instances, then loops within instances).

Choices that only the original's code settles are marked **[from the original's code]**.

### 4.1 Sets: which runs each source reading pooled

Each source file summarised one set of runs. The sets come from the source runs' commands (window 1's groups,
`results/decisions.md:10531-10539`, and the per-run summary of design `:137`):

| Set | Runs, in order | Source of its tokens |
|---|---|---|
| `grid` | `m2-f1-grid` | `results/loops/m2-f1-grid/summary.json` and `summary.md` |
| `f1-controls` | `m2-f1-grid`, `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-c5-mixes` | `m4-estimands-20261129/f1-controls`, and m4-ops' copy of it |
| `k300` | `m2-k300` | `m4-estimands-20261129/k300`, and m4-ops' copy |
| `glm` | `m3-second-proposer` | m4-ops' copy of `m4-estimands-20261129/glm` |
| `real` | `m3-real-greedy`, `m3-real-online` | m4-ops' copy of `m4-estimands-20261129/real` |
| `sens` | the union of window 1's seven groups: `m2-f1-grid`, `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-c5-mixes`, `m2-f0f3`, `m2-f0f3-d89`, `m2-c5-f0f3`, `m2-k300`, `m2-d2`, `m3-second-proposer`, `m3-online-confirmation`, `m3-real-greedy`, `m3-real-online` | `m4-sensitivity-20261129` |

- **L(set)**: the `loops.jsonl` lines whose `run_id` is in the set, in file order (every started loop, done or not).
- **D(set)**: the lines of L(set) whose `done` is true, same order.
- A set is **complete** when the loop reader's `meta.json` lists every run of the set as read. A token of an incomplete
  set is not computed (section 8), unless `--partial` is given.

### 4.2 Variant rows and group selection

- A **variant row** of a set pools the lines of L(set) with one `variant_id` (the experiment key's proposer entry,
  `PREREG.md:713`; design `:139`, `:149`: "a pooled row per variant"). Its label is the `proposer_label` of its first
  line in L(set) order **[from the original's code]**.
- A token names its variant row by label (for example `luna-flex`). The program finds the variant rows of the set
  whose label equals it, and refuses that token (not computed, with the reason) unless there is exactly one.
- An **estimand group** of a set is the reads, over D(set), sharing (experiment, setting_id, variant_id, n_val) and the
  read point `reads[].K` (`PREREG.md:713-714`; design `:139-140`). Its label and arm are those of the first line, in
  D(set) order, that has a read at that point (before section 4.3's filter) **[from the original's code]**. A token names it by experiment, label, arm, n_val and read point; exactly one group
  must match.

### 4.3 E2 and E6 of an estimand group (`C10`-`C12`, `C15`)

Approved texts: E2 = T_0 − T_K and E6 = E[T_0 − T_K] / E[V_0 − V_K], a ratio of means with a bootstrap interval
(`PREREG.md:699`, `:703`); ratios descriptive (`:708`); a percentile two-stage cluster bootstrap with 2,000 draws and a
fixed seed (`:717`; design `:142`; `PLAN.md:427`).

For the group G(n) = set `grid`, experiment `m2-f1-grid`, label `luna-flex`, arm `F1`, n_val n, read point K = 100:
1. **The units** are G(n)'s reads in D(grid) line order (one read per loop), keeping those whose `incumbent` is not
   null and whose `E2` is present and not null. Truncated loops and truncated reads stay in: the reading "all" of
   `PREREG.md:1201` **[from the original's code: the "all" reading, and dropping reads with E2 unknown]**.
2. **E2 mean** (`C15.*`): the arithmetic mean of the units' `E2`, in nats. Null with no unit.
3. **E6 point** (`C10-C12.e6_4dp`, `C10.e6_pct`): Σ E2 / Σ vgain over the units (the ratio of means, equal to the ratio
   of sums), both in nats. Null when there is no unit or Σ vgain = 0 exactly.
4. **instances** (`C10.instances`): the number of distinct `instance_id` values among the units.
5. **E6 interval ends** (`C10-C12.e6_lo_4dp`, `.e6_hi_4dp`): section 6. Not computed (null) with fewer than two units
   **[from the original's code]**.

### 4.4 Operational counts of a variant row (`C23`, `C78`, `C86`, `C88`, `C90`)

Approved texts: the ops table per (experiment, setting, variant, n) with a pooled row per variant, holding failure
kinds and rates, time-outs, the impure rate in the V-independent purity sample, truncated loops, the headroom rule's
blocks, cost and CPU (design `:149`; R54, `docs/g3-runbook.md:1035-1038`); failure classes (`PREREG.md:1181-1184`);
time-outs (`:1191-1195`); the headroom rule's blocked would-accept proposals (`:571`). PREREG gives no formula for the
rates; the ones below are **[from the original's code]**.

Over the variant row's lines (L(set), every started loop, done or not **[from the original's code]**):
- **loops**: the number of lines.
- **truncated_loops**: the number of lines whose `truncated` is true.
- Over the lines whose `failures` is not null, with Σ the sum over them:
  - **attempts** = Σ `failures.attempts`;
  - **failure_rate** = (attempts − Σ `failures.valid`) / attempts **[from the original's code]**;
  - **timeout_rate** = Σ `failures.timeouts` / attempts **[from the original's code: over all attempts]**;
  - **failure_kinds**: the key-wise sum of the `failures.kinds` maps; a key absent from every line counts 0;
  - **impure** = Σ `failures.impure`;
  - **purity_sampled** = Σ `failures.purity_sampled`;
  - **impure_rate_sampled** = Σ `failures.purity_sampled_impure` / purity_sampled;
  - **headroom_blocked** = Σ `failures.headroom_blocked`; **headroom_blocked_would_accept** = Σ
    `failures.headroom_blocked_would_accept`.
- **cpu_core_hours_per_loop**: the arithmetic mean of `cpu_core_hours` over the row's **done** lines
  **[from the original's code: done lines only]**.
- A rate with denominator 0 is null.

### 4.5 P(ΔT > δ) per instance and the design effect (`C39`, `C40`)

Approved texts: P(ΔT > δ) over valid proposals with resolved labels, pooled over every n, draw and run of the variant
on the instance; unresolved labels counted and left out (`PREREG.md:228`, `:1187`, `:1211`; decisions `:792`;
design `:144`). The design effect: the dispersion of the per-loop rates against the binomial, pooled over instances with
at least 2 loops, and floored at 1 when applied (decisions `:795`; design `:144`, `:976`).

Over D(f1-controls) lines that have a `quality` block:
- **Per (variant_id, arm, instance_id)**: its label is its first line's `proposer_label` **[from the original's code]**;
  **loops** = the number of its lines; **p_improve** = Σ `quality.n_improving` / Σ `quality.n_labelled`, null when the
  denominator is 0.
- **Design effect per (variant_id, arm)** (`C40`), Pearson dispersion. For each instance of that variant and arm, take
  its lines' pairs (m, x) = (`n_labelled`, `n_improving`) and drop the pairs with m = 0. Skip the instance when fewer
  than 2 pairs remain, or when X = Σx equals 0 or M = Σm. Otherwise p = X / M; the instance adds Σ (x − m·p)² / (m·p·(1 −
  p)) over its pairs to the chi-square sum and (its number of pairs − 1) to **df**. The **estimate** is chi-square /
  df, null when df = 0. It is reported raw, not floored at 1. The dropping, the skipping and the raw report are
  **[from the original's code]**.

### 4.6 Run-level counts (`F1S`, `C85`, `T2`)

Approved texts: only done loops enter the estimands; not-done loops are listed (`PREREG.md:1207`; design `:139`);
truncated loops are reported with their counts (`:1198-1201`); R45's check (`docs/g3-runbook.md:1021-1029`;
decisions `:10494-10497`); the run record's sessions and infra hashes (design `:149`, §5.9).
- **sessions** (`F1S.sessions`): `runs.jsonl`'s `sessions` for `m2-f1-grid`.
- **infra hashes** (`F1S.infra_hashes`): the length of `runs.jsonl`'s `infra_hashes` for `m2-f1-grid` (distinct
  non-empty values).
- **config** (`C85.c5f0f3_config`): `runs.jsonl`'s `loops_in_config` for `m2-c5-f0f3`.
- **not done** (`C85.not_done`): over the runs of set `sens`, the number of started lines whose `done` is false. A
  configured loop that never started is not a not-done loop; it is counted apart **[from the original's code]**.
  Cross-check: it equals Σ len(`loops_pending`) of those runs' `runs.jsonl` entries; record the check in `notes`.
- **not started** (`C85.not_started`): Σ len(`not_started`) over the runs of set `sens`.
- **truncated by n** (`T2.*`): for one run, the number of its started lines (done or not) with `n_val` = n and
  `truncated` true **[from the original's code: among started loops, by the line's n_val]**. A run with no line at
  that n has no value (null).

### 4.7 The stored reference pair (`C87`)

Approved texts: each pair records the host and the sandbox R_ref; E3 uses the host's, and the sandbox's is a
sensitivity reading (`PREREG.md:242-245`; design `:142`).

Over L(k300) in order, take the **first** line whose (`namespace`, `instance_id`, `draw`) is (`main`, `pool-003`, 0)
and that has a `ref` block **[from the original's code: the first line's pair stands for the draw]**. Its
`ref.R_ref` (host) and `ref.R_ref_sandbox` are the two values, in nats. If that `ref.status` is not `"ok"`, both are
null and the reason goes to `not_computed`.

### 4.8 Writing values

- Counts are JSON integers; rates, means and ratios are JSON floats, unrounded. A rate is a fraction (the `pct`
  format multiplies by 100 itself).
- Sums of floats use plain float64 accumulation in line order; the comparison's E rule tolerates differences in the
  last bits.

## 5. Tokens

Class rules are the plan's (`results/decisions.md:12102-12113`). "G(n)" is section 4.3's group; "row(set, label)" is
section 4.2's variant row.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C10.e6_4dp` | E6, the true share, of the luna-flex F1 grid at n = 200, read K = 100 | 4.3 step 3 on G(200) | fixed:4 | E | |
| `C10.e6_hi_4dp` | upper end of that E6's 95% interval | 4.3 step 5, section 6, on G(200) | fixed:4 | B | interval partner `C10.e6_lo_4dp` |
| `C10.e6_lo_4dp` | lower end of that interval | as above | fixed:4 | B | interval partner `C10.e6_hi_4dp` |
| `C10.e6_pct` | the same E6 point, printed as a percentage | 4.3 step 3 on G(200); write the fraction | pct:0 | E | same value as `C10.e6_4dp` |
| `C10.instances` | instances in G(200)'s E6 units | 4.3 step 4 | int | E | |
| `C11.e6_4dp` | E6 at n = 2,000 | 4.3 step 3 on G(2000) | fixed:4 | E | |
| `C11.e6_hi_4dp` | upper end of its 95% interval | 4.3 step 5, section 6, on G(2000) | fixed:4 | B | partner `C11.e6_lo_4dp` |
| `C11.e6_lo_4dp` | lower end | as above | fixed:4 | B | partner `C11.e6_hi_4dp` |
| `C12.e6_4dp` | E6 at n = 20,000 | 4.3 step 3 on G(20000) | fixed:4 | E | |
| `C12.e6_hi_4dp` | upper end of its 95% interval | 4.3 step 5, section 6, on G(20000) | fixed:4 | B | partner `C12.e6_lo_4dp` |
| `C12.e6_lo_4dp` | lower end | as above | fixed:4 | B | partner `C12.e6_hi_4dp` |
| `C15.e2_nats_n200_4dp` | mean true gain E2 in nats at n = 200, read K = 100 | 4.3 step 2 on G(200) | fixed:4 | E | |
| `C15.e2_nats_n2000_4dp` | the same at n = 2,000 | 4.3 step 2 on G(2000) | fixed:4 | E | |
| `C15.e2_nats_n20000_4dp` | the same at n = 20,000 | 4.3 step 2 on G(20000) | fixed:4 | E | |
| `C90.cpu_h_per_loop` | CPU core-hours per done loop of the luna grid | 4.4 cpu_core_hours_per_loop of row(grid, `luna-flex`) | fixed:3 | E | |
| `F1S.sessions` | sessions `m2-f1-grid` took | 4.6 sessions | int | E | |
| `F1S.infra_hashes` | distinct infra hashes of `m2-f1-grid`'s sessions | 4.6 infra hashes | int | E | source is a summary.md line; the count only |
| `C23.loops` | started loops of the K = 300 run | 4.4 loops of row(k300, `luna-flex`) | int | E | |
| `C23.trunc` | truncated loops of the K = 300 run | 4.4 truncated_loops of row(k300, `luna-flex`) | int | E | same quantity as `C86.k300_trunc` |
| `C86.k300_trunc` | the same truncated-loop count | as `C23.trunc` | int | E | cross-check: Σ over n of 4.6's truncated-by-n for `m2-k300` equals it when every `m2-k300` line has that variant; record in `notes` |
| `C78.glm_fail` | failure rate of GLM-5.3 (glm-low) | 4.4 failure_rate of row(glm, `glm-low`) | fixed:3 | E | |
| `C78.glm_no_code` | glm-low failed attempts of kind `reply/no_code` | 4.4 failure_kinds[`"reply/no_code"`] of row(glm, `glm-low`) | int | E | 0 with a note when the key is absent |
| `C78.glm_timeout` | glm-low time-out rate | 4.4 timeout_rate of row(glm, `glm-low`) | fixed:3 | E | |
| `C78.luna_grid_fail` | luna's failure rate on the grid's set | 4.4 failure_rate of row(f1-controls, `luna-flex`) | fixed:3 | E | |
| `C78.luna_grid_timeout` | luna's time-out rate there | 4.4 timeout_rate of row(f1-controls, `luna-flex`) | fixed:3 | E | |
| `C78.real_fail` | luna's failure rate on real data (greedy and online) | 4.4 failure_rate of row(real, `luna-flex`) | fixed:3 | E | |
| `C78.real_loops` | started luna loops on real data | 4.4 loops of row(real, `luna-flex`) | int | E | |
| `C78.real_timeout` | luna's time-out rate on real data | 4.4 timeout_rate of row(real, `luna-flex`) | fixed:3 | E | |
| `C88.headroom_grid` | valid luna proposals the predict headroom rule kept from acceptance | 4.4 headroom_blocked of row(f1-controls, `luna-flex`) | int_commas | E | |
| `C88.headroom_wa_grid` | of those, the ones the arm's rule would have accepted | 4.4 headroom_blocked_would_accept of the same row | int_commas | E | |
| `C88.impure_grid` | impure failed attempts of luna on the grid's set | 4.4 impure of row(f1-controls, `luna-flex`) | int | E | |
| `C88.impure_rate_grid` | impure rate in that row's purity sample | 4.4 impure_rate_sampled of the same row | fixed:3 | E | |
| `C88.impure_rate_real` | impure rate in real data's purity sample | 4.4 impure_rate_sampled of row(real, `luna-flex`) | fixed:3 | E | |
| `C88.impure_real` | impure failed attempts of luna on real data | 4.4 impure of row(real, `luna-flex`) | int | E | |
| `C88.sampled_grid` | size of the grid set's purity sample | 4.4 purity_sampled of row(f1-controls, `luna-flex`) | int_commas | E | |
| `C88.sampled_real` | size of real data's purity sample | 4.4 purity_sampled of row(real, `luna-flex`) | int_commas | E | |
| `C39.loops` | done loops of luna-flex F1 on `pool-009` | 4.5 loops of (luna-flex, F1, `pool-009`) over D(f1-controls) | int | E | |
| `C39.p_pool003` | P(ΔT > δ) of luna-flex F1 on `pool-003` | 4.5 p_improve of (luna-flex, F1, `pool-003`) | fixed:3 | E | |
| `C39.p_pool006` | the same on `pool-006` | 4.5 p_improve of (luna-flex, F1, `pool-006`) | fixed:3 | E | |
| `C39.p_pool009` | the same on `pool-009` | 4.5 p_improve of (luna-flex, F1, `pool-009`) | fixed:3 | E | |
| `C40.deff` | design effect estimate of luna-flex F1 | 4.5 estimate for (variant_id `013b33a89bb6`, arm `F1`) over D(f1-controls) | fixed:2 | E | raw, not floored |
| `C40.deff_df` | its degrees of freedom | 4.5 df for the same | int | E | |
| `C85.c5f0f3_config` | configured loops of `m2-c5-f0f3` | 4.6 config | int | E | |
| `C85.not_done` | started loops not done, over the M2-M3 runs | 4.6 not done over set `sens` | int | E | |
| `C85.not_started` | configured loops never started, over the same runs | 4.6 not started over set `sens` | int | E | |
| `T2.controls_trunc_2000` | truncated loops of `m2-controls` at n = 2,000 | 4.6 truncated by n, run `m2-controls`, n = 2000 | int | E | needs only `m2-controls` |
| `T2.online_trunc_200` | truncated loops of `m3-online-confirmation` at n = 200 | 4.6 truncated by n, run `m3-online-confirmation`, n = 200 | int | E | needs only that run |
| `C87.k300_ref_host` | host R_ref of the pair joined to `main:pool-003:d0`, set k300 | 4.7, `ref.R_ref` | fixed:5 | E | a stored ref-hpo output (section 7) |
| `C87.k300_ref_sandbox` | sandbox R_ref of the same pair | 4.7, `ref.R_ref_sandbox` | fixed:5 | E | a stored ref-hpo output (section 7) |

Classes: the six E6 interval ends are B; every other token is E.

## 6. Resampling and seeds

Only the six E6 interval ends (`C10-C12.e6_lo_4dp`, `.e6_hi_4dp`) resample. Each group G(n) has its own generator,
so the three can be computed independently.

- **Unit and clusters.** A unit is one loop's read of G(n) (section 4.3 step 1), in D(grid) line order: `m2-f1-grid`'s
  `partition.json` order, which the loop reader keeps. The cluster of a unit is its `instance_id`. There are no
  strata beyond the group. The unit order is the file order, not `docs/g3-interface.md` section 3.3's sorted order
  **[from the original's code]**.
- **B** = 2,000 (`PREREG.md:717`; design `:142`).
- **Generator** (`docs/g3-interface.md:496-503`): `numpy.random.default_rng(numpy.random.SeedSequence([20261016,
  crc32(str(p_1).encode("utf-8")), ...]))`, crc32 being `zlib.crc32`, over the parts, in this order **[from the
  original's code: the parts]**:
  `"ratio"`, the group's `experiment` (`m2-f1-grid`), its `setting_id`, its `variant_id`, n_val as a Python int,
  the read point as a Python int (100), `"all"`, `"E6"`.
  The seed string is therefore `20261016/ratio/m2-f1-grid/<setting_id>/<variant_id>/<n>/100/all/E6`. Cast n_val and
  K to int before `str` (a float would give `"200.0"`).
- **Draws** (`docs/g3-interface.md:505-515`, section 6.2, which states this procedure): group the unit indices by
  cluster, the groups in order of first appearance (I groups). For each replicate b = 1 ... B in order: if I > 1 draw
  `G.integers(0, I, I)` and take the groups in that drawn order, else take the one group; then for each taken group in
  turn, of size s, draw `G.integers(0, s, s)` and take those members. The replicate's units are the taken members,
  in draw order, with repeats.
- **Replicate value**: Σ E2 / Σ vgain over the replicate's units (each sum over the gathered values in draw order,
  float64). Undefined (NaN) when Σ vgain is exactly 0 **[from the original's code]**.
- **Interval**: the percentile interval, the 2.5% and 97.5% quantiles of the defined replicates by numpy's default
  (linear) quantile, with undefined replicates **dropped** (as `numpy.nanquantile`); all undefined gives null **[from
  the original's code: dropping, not the ±∞ rule of `docs/g3-interface.md` section 6.4]**.
- **Exact reproduction.** The written scheme lets the writer reproduce the replicates exactly, given the unit order
  above. The program then writes `"seed_scheme": "reproduced"` in `values.json`, and the B tokens are judged by rule E.
  If the writer cannot follow it, it uses its own seed with B ≥ 2,000 and writes `"seed_scheme": "own"`.

## 7. Not redone

The program starts from stored outputs:
- **The loops themselves** (LLM calls, sandbox and host fits, predictions, oracle scoring on private rows): every V, T,
  label, failure kind, purity verdict, `accept_blocked` and `would_accept`, and the `done` and `truncated` flags.
  Stored files: each loop's `proposals.jsonl` and `loop.json`, read through the loop reader's `loops.jsonl`.
- **CPU seconds** per attempt, as the runner measured them (`proposals.jsonl`'s `cpu_seconds`).
- **The reference tuning** (`C87`): the TPE search and the host and sandbox refits on private rows that give R_ref and
  R_ref_sandbox. Stored files: `results/ref-hpo/ref-hpo-20261004/pairs-*.jsonl`, joined by the loop reader.
- **The sessions' records** (`F1S`, `C85`): `results/loops/<run>/sessions.jsonl`, `meta.json` (`final.sessions`) and
  `partition.json`, read through `runs.jsonl`.
- **The per-loop reading itself** is the loop reader's (`docs/rederive/loops.md`); this unit does not re-read raw records.

## 8. The program's contract

- **Module:** `analysis/rederive/loop_aggregates.py`.
- **Command:**
  `uv run python -m analysis.rederive.loop_aggregates --out DIR [--loops-dir DIR/../loops]
  [--raw-root results/raw/loops] [--partial] [--set NAME=RUN[,RUN...] ...]`
  - `--out` is required; the run refuses if DIR already holds `values.json` or `meta.json`.
  - `--loops-dir`: the loop reader's output folder (section 3.1).
  - `--raw-root`: not read by this program. It is recorded in `meta.json` beside the raw root the loop reader's own
    `meta.json` names, and a mismatch is printed as a count.
  - `--partial`: compute a token of an incomplete set from the runs present, with a note naming the missing runs.
  - `--set NAME=RUN[,RUN...]` (trial only): replace a set's runs, for example `grid=pilot-luna-20261010` on the N100 to
    exercise section 6's code on a run with arrays and failures. It marks `values.json` and `meta.json` with
    `"trial": true`, and such a folder is never passed to the comparator. A token whose selector matches nothing goes
    to `not_computed`.
- **Outputs:**
  - `DIR/values.json`: `{"unit": "loop-aggregates", "values": {<token id>: <unrounded number>}, "notes": {<token id>:
    <text>}, "not_computed": {<token id>: <reason>}, "seed_scheme": "reproduced" | "own"}`. Every id of section 5
    is in exactly one of `values` and `not_computed`. Notes carry the cross-checks of sections 4.6 and 5, any
    `--partial` gap, and any pin mismatch the loop reader reported for a run the token uses.
  - `DIR/meta.json`: `unit`; the git commit and dirty flag; the command; start and end UTC; CPU seconds; `inputs`: the
    loop reader's `loops.jsonl`, `runs.jsonl` and `meta.json`, each with path and sha256; the loop reader's run id and
    git commit from its `meta.json`; each set's runs and whether it was complete; the trial and partial flags; the seed
    scheme with B; the sha256 of `values.json`.
- **Console:** only counts (lines read, runs per set, tokens computed and not computed), paths and sha256s, never a
  value.
- **Single-threaded**, numpy and the standard library only. It reads raw records only through the loop reader's
  output, and opens no file of section 9.

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts and their imports:** `analysis/loop_summary.py`, `analysis/m4_ops.py`,
  `analysis/m4_sensitivity.py`, `analysis/contention_rules.py`, `controls/` (`controls/sandbox_check.py` is imported by
  the original), and every other file under `analysis/` except `analysis/rederive/`; `gates/`, `anchor/`, `real/`.
- **Tests:** all of `tests/` (for example `tests/test_loop_summary.py`, `tests/test_m4_ops.py`,
  `tests/test_m4_sensitivity.py`). `tests/reference_replay.py` is not used by this unit.
- **The target result folders:** `results/loops/m2-f1-grid/` (`summary.json`, `summary.md`, `loops.jsonl`; the loop
  reader, not this program, reads its `partition.json`, `meta.json` and `sessions.jsonl`), every
  `results/loops/<run>/` summary or `loops.jsonl`, `results/m4-estimands/`, `results/m4-ops/`,
  `results/m4-sensitivity/`, and every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`, and
  `docs/rederive/tokens/` (its notes quote printed text; section 5 lists every id).

## 10. Open points

1. **The token list's notes quote printed values.** Several notes in `docs/rederive/tokens/loop-aggregates.json` give
   the printed number in words (for example the configured, session and instance counts). Section 9 closes that folder
   to the writer; the main session may prefer to strip the notes before any writer starts.
2. **Two machines' `m2-f1-grid` records.** The N100 try computes the `grid` tokens in full. Whether its `m2-f1-grid`
   records are byte-identical to the 285H's was not checked here. Comparing the two loop readers' `meta.json` input
   hashes for that run would settle it; if they match, the N100 values are a second check of the 285H's.
3. **E6's undefined replicates.** The approved texts say only "percentile" (`PREREG.md:717`; design `:142`). The
   original drops replicates with Σ vgain = 0; `docs/g3-interface.md` section 6.4, written for G3, sets them to ±∞.
   This sheet follows the original. If any replicate is undefined, the two readings differ; a miss there would be the
   plan's third outcome (both readings allowed).
4. **The ops formulas** (failure rate as (attempts − valid) / attempts, time-outs over all attempts, counts over every
   started loop, CPU per loop over done loops only) have no approved formula beyond design `:149`'s list. They are
   marked as the original's choices.
5. **The variant and group labels** are the first line's label. The label is not part of the experiment key
   (`harness/config.py:159`), so two labels could share a variant id. The program refuses a token when its selector
   matches more than one row; the source files' locators each matched exactly one.
6. **`C87`** checks only the join and the copy: R_ref_sandbox cannot be re-derived without a container refit on
   private rows (section 7).
7. **Run order.** The loop reader must keep `m2-f1-grid`'s `partition.json` order (`loops.md` section 4.2); otherwise
   the E6 replicates cannot be reproduced exactly, and the B tokens fall back to the B rule.
