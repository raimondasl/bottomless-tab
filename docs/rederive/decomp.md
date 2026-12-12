# Re-derivation sheet: `decomp` (group sheet)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers,
recorded before first use" (line 12042 to the end). A blind writer implements `analysis/rederive/decomp.py` from this
sheet alone. The sheet holds no result value: only meanings, rules, field names, paths, settings, seed parts and file
pins.

Pointers of the form `PREREG.md:NNN`, `docs/...:NNN` and `results/decisions.md:NNN` are to approved texts the writer
may read (only the decisions lines named in section 9). Pointers into `analysis/` are for the main session and for a
miss investigator only; the writer never opens them. "**[from the original's code]**" marks a choice that no approved
text settles and that this sheet restates from the original's code; a match on such a point shows only that the
original computes what its own choice says.

---

## 1. What it re-derives

H5's decomposition of optimism (M4 reading R37) and the LLM's own tailoring (R38), both exploratory. For the luna
grid arm, the K = 300 luna arm and the seed-swap control C2, it gives the mean over loops, in standard-error units
(SU), of the common-rows optimism O_K_common, the selection on noise S_K and the loop adaptivity A_K, per n and pooled
over n, at several read points K, each with a percentile two-stage cluster-bootstrap 95% interval. It gives H5's two
derived readings (S_K − A_K at K = 10 and 30; the adaptive share ΣA_K / ΣO_K_common with its undefined replicates),
C2's loop-level "A ≈ 0" check, the paired tailoring contrast A_K(luna) − A_K(C5) on shared cells with its bootstrap
interval and pair counts, and the C5-to-agent ratio of median edit sizes beside it. Every per-loop input comes from the
shared replay program's output (`docs/rederive/replay.md`), so the chain runs from the raw loop records.

## 2. Where it runs

**Official machine: the 285H**, as the plan's table gives it (`results/decisions.md:12062`). Reason: this unit reads
only the output of the shared replay program (`docs/rederive/replay.md`) for six replays (`f1-controls`,
`c3r-2k-20k`, `f0f3`, `k300`, `d2`, `glm`). That program reads every scored attempt's `arrays.npz` of the runs
`m2-f1-grid`, `m2-controls`, `m2-c5-mixes`, `m2-controls-c3r-2k-20k`, `m2-f0f3`, `m2-f0f3-d89`, `m2-c5-f0f3`,
`m2-k300`, `m2-d2` and `m3-second-proposer`, which exist only on the 285H (`results/decisions.md:12044`;
`docs/rederive/replay.md` section 2). This unit runs after the replay program's official run, in the same window, and
after the replay comparison (`docs/rederive/replay.md` section 5D) has passed for the fields listed in section 3.2. It
reads no `arrays.npz`, no raw record and no ledger itself; the computation takes minutes on either machine. No split.

**What the N100 holds for trying the program** (`ls results/raw/loops/`; these are the replay program's inputs, not
this program's):
- *Run folders with loop records:* `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`, `pilot-c2-20261014`,
  `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `shakedown-20261006`. Not loop inputs: `diag-*`, `draws/`, `m2-strategy-tag*`,
  `m3-strategy-audit*`. There is no `results/raw/m4-decomp/` on the N100.
- *Pilot loops with full attempts and `arrays.npz`*, which the replay program can replay on the N100:
  `pilot-luna-20261010` (F1 luna loops), `pilot-controls-20261010` (C3 random, C3 TPE and C5 loops),
  `pilot-c2-20261014` (C2 loops), `dryrun-20261006` (K = 12 controls and the scripted stand-in) and
  `shakedown-20261006` (K = 5 LLM loops, format only).
- `m2-f1-grid` and `m3-real-greedy` hold `train.py` only in each attempt folder, so the replay program refuses
  `m2-f1-grid` and skips the real loops (no shadow sets) on the N100.

**What a try on the N100 can check.** Run the replay program's N100 trial on the five pilot runs (each its own replay,
as in `docs/rederive/replay.md` section 3B), then this program with, for example,
`--boot-replays pilot-luna-20261010,pilot-controls-20261010,pilot-c2-20261014,dryrun-20261006,shakedown-20261006` and
`--tailoring-replays pilot-luna-20261010,pilot-controls-20261010` (the two may or may not share settings), or
`--tailoring-replays dryrun-20261006`, whose loop folders, by their names, hold a stand-in agent loop (`fake`) and a C5
loop of one cell, both at K = 12. With `--c2-replay pilot-c2-20261014` this exercises every path: rows, cell
units, the share, the pairing, the calibration ratio and the C2 check. The C34-C36 tokens and C37's A_K tokens are
then "not computed: row has no loops" or "no matching entry" (their labels and selectors name M2 experiments and
replays); `C35.B` and the C37.check tokens are computed, from pilot records seen before PREREG (`PREREG.md:749`).
Open points 6 and 7 name two further N100 checks the main session may choose.

## 3. Inputs and formats

### 3.1 Paths (command-line options with defaults)

- `--replay-out DIR_R`, default: the folder `replay` beside DIR (DIR's parent joined with `replay`, as
  `results/rederive/<run_id>/replay/` sits beside `results/rederive/<run_id>/decomp/`). This is the replay program's
  `--out` (`docs/rederive/replay.md` section 8). The program reads:
  - `DIR_R/<replay>/replay_loops.jsonl`: one JSON object per replayed loop;
  - `DIR_R/<replay>/replay_summary.json`: the replay-level object;
  - `DIR_R/meta.json`: only to record the replay program's git commit, to check that each replay is marked complete,
    and to check each input file's sha256 against the output sha256 recorded there. A file whose sha256 differs, or a
    replay marked incomplete, refuses every call that names that replay. A file the meta does not list is recorded as
    "unlisted" and read.
- `--boot-replays NAME[,NAME...]`, default `f1-controls,c3r-2k-20k,f0f3,k300,d2,glm` (the original boot command's
  `--replay` list, in `results/m4-decomp/m4-decomp-boot-20261129/meta.json` `command`; the writer does not open that
  folder, and the list is given here in full).
- `--tailoring-replays NAME[,NAME...]`, default `f1-controls,f0f3` (the original tailoring command's list).
- `--c2-replay NAME`, default `f1-controls`: the boot replay whose C2 check the C37.check tokens read (4.7). A try
  names a pilot replay, for example `pilot-c2-20261014`.
- `--replay-dir NAME=PATH` (repeatable, optional): read replay NAME from folder PATH instead of `DIR_R/NAME`. Used
  only by the optional checks of open point 6.
- `--assume-namespace NS` (optional, no default): only for a replay folder that holds `replay_loops.jsonl` but no
  `replay_summary.json` (open point 6). Without it, a missing summary refuses the call.
- `--B`, default 2000 (`PREREG.md:717`; the original's `meta.json` `bootstrap.B`). Below 2 is refused.
- `--candidates`, default `valid` and the only value the tokens use (`PREREG.md:751`).

The program takes no `--raw-root` (open point 5): it opens no raw record; its raw root is the replay program's.

### 3.2 Fields read from the replay program's output

**`replay_loops.jsonl` lines** (`docs/rederive/replay.md` sections 4K and 5A-5B). A field absent from a line reads as
null.

| Field | Type | Units | Meaning | Used for |
|---|---|---|---|---|
| `run_id`, `loop_id` | string | | the loop's key | sort key; duplicates check |
| `experiment` | string | | the spec's experiment name (for example `m2-f1-grid`, `m2-controls`, `m2-k300`) | arm label (4.2) |
| `instance_id` | string | | SCM pool instance | cluster; cell; sort key |
| `draw` | int | | training draw index | cell; sort key |
| `n_val` | int | rows | validation size n | row key; seed part |
| `arm` | string | | feedback arm (`F1`, `F0`, `F3`; a gated arm is refused) | arm label; tailoring label |
| `K` | int | proposals | the loop's own budget | arm label; tailoring label |
| `proposer_label` | string | | variant label (`luna-flex`, `c2`, `c3r`, `c3t`, `c5`, `c5-global`, `c5-local`, `glm-low`, ...) | arm label; tailoring label |
| `proposer_kind` | string | | `llm`, `scripted`, `c2`, `c3-random`, `c3-tpe`, `c5` | tailoring side; C2 check |
| `setting_id`, `variant_id` | string | | the join ids (twelve hex characters) | tailoring pairing; diagnostics; C2 check |
| `c5_mix` | string or null | | C5 sensitivity mix | diagnostics |
| `reads` | object | | one list per candidate set; this unit reads `reads.valid` | |
| `reads.valid[].K` | int | | the read point | read K |
| `reads.valid[].incumbent` | int or null | | the read's incumbent attempt; null means no read | which reads count |
| `reads.valid[].A_K_SU` | number or null | SU | loop adaptivity A_K = O_K_common − S_K over σ0/√n | tokens |
| `reads.valid[].S_K_SU` | number or null | SU | selection on noise S_K over σ0/√n | tokens |
| `reads.valid[].O_K_common_SU` | number or null | SU | optimism on the common T rows over σ0/√n | tokens |

**`replay_summary.json`** (`docs/rederive/replay.md` sections 4L-4N and 5C):

| Field | Type | Meaning | Used for |
|---|---|---|---|
| `run_ids` | list of strings | the replay's runs | gated-run refusal |
| `namespaces` | list of strings | the namespaces of the replay's loops | each loop's namespace (4.1) |
| `c2_check[]` | list of objects | C2's "≈ 0" check: `setting_id`, `variant_id`, `proposer_label`, `proposer_kind`, `K`, `candidates`, `subset`, `loops`, `A_K` {`n`, `mean`, `sd`, `se`, `z`, `flag`} | C37 checks (4.7) |
| `calibration_paired[]` | list of objects | paired calibration: `setting_id`, `n_val`, `agent_variant`, `c5_variant`, `agent_label`, `c5_label`, `c5_mix`, `subset`, `cells`, and `agent` and `c5`, each with `edits`, `null_edits`, `acceptance_rate` and per-quantity summaries {`n`, `mean`, `q25`, `median`, `q75`} of `sd_dV_over_sigma0`, `corr_v_parent`, `dT_common` | C36 ratios (4.10) |

**Keys and links.** A loop is (`run_id`, `loop_id`), unique within a call (4.1). A loop's namespace is its replay's
single namespace. A loop's cell is (namespace, `instance_id`, `draw`); a cell-n is (namespace, `instance_id`, `draw`,
`n_val`). Tailoring pairs link agent and C5 loops of one `setting_id` on a shared cell-n (4.8). Calibration entries
are selected by (`setting_id` or replay name, `c5_label`, `n_val`, `subset`) (4.10). This unit reads nothing from
`docs/rederive/loops.md`'s or `docs/rederive/edits.md`'s outputs.

### 3.3 Pins

The original read the replay files below (its `meta.json` `inputs`; the tailoring run read the `f1-controls` and
`f0f3` pairs only). The program never opens them. The replay comparison (`docs/rederive/replay.md` section 5D) checks
the replay program's output against them. The program writes these pins into its own `meta.json` beside the sha256
of the file it read in their place, for the record:

| Replay | Original `replay_loops.jsonl` sha256 | Original `replay.json` sha256 |
|---|---|---|
| `f1-controls` | `f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636` | `9870ccba8a6612903fe990a289e1d633c7b7a3c5af4976b124d9cc21ed78dc9b` |
| `c3r-2k-20k` | `46fb5dbc737fce077550b8b3056b7b6619976b1b69bd0eb2f2129abb982cc8dc` | `a7611fb48af29e49db72b70cad66a9f611909ec0b3242cc05fc8da38945c773d` |
| `f0f3` | `5d99737d2b1b3301cdce3abdd54cadf3a34054c3f586edd349405e0104abd2da` | `711a5e563ffaff909027f51b3247dd6f09dedc46c388b9e6041de95861a85ca6` |
| `k300` | `9f2e56985eb2f2244acb43851b1f403434f75c12408404ce8e349860cbd2721a` | `02f4c2cf614f04876ca2fc89c1caee38b87d80e36c5b3694721328308b997e44` |
| `d2` | `3dd44c6848f51063f52e2631780736758d284cfc7d4146d0288547a4c5945e86` | `36f4787500e00734f9505a4460ef156f5a5d50ab858f085cc342f330a34fcc2e` |
| `glm` | `dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193` | `3aeac2197b1bd7052b6aac35d3ccfb308095c7d49fff8c1cd90bdc3f64acda97` |

The original files are on the 285H under `results/raw/m4-decomp/m4-decomp-20261129/<replay>/`. Committed copies of the
`f1-controls` and `glm` line files, with the same sha256s, are in `results/m4-decomp/m4-decomp-20261129/<replay>/` on
both machines (open point 6).

Further record: the originals (`m4-decomp-boot-20261129` and `m4-tailoring-20261129`) ran at git commit
`64463eac4b76cb493c2d0899ac2612e42febc691` with `PREREG.md` sha256
`df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`, Python 3.12.15, numpy 2.5.3 and scipy 1.18.1. Their
module was recorded before first use with sha256 `fe579c6d9bbfe08fb26bd2fae89ced589c81201e90e60b150c55905c265741ac`
(`results/decisions.md:10671`). The program records the sha256 of the `PREREG.md` it runs beside.

## 4. Definitions

Approved texts, cited throughout:
- `PREREG.md` §3: H5 (`:108`) and its exploratory reading, "S_K and A_K are reported against K as curves with
  cluster-bootstrap intervals, outside the Holm family", with the tailoring contrast exploratory (`:199`);
- `PREREG.md` §6.2, definition 8 and its details (`:723-752`): A_K = O_K_common − S_K on the common T rows (`:735`),
  the "≈ 0" flag |mean / SE| > 3 (`:736`), C2's A ≈ 0 (`:749`), the candidate sets with "valid" the main one
  (`:751`); the tailoring contrast exploratory with C5's mismatch stated (`:634-636`), under different acceptance rules
  (`:570`);
- `PREREG.md` §6.1's descriptive defaults (`:712-719`): the join (`:713`: a cell is the experiment key without the
  proposer, a variant the key's proposer, a setting the cell without instance, draw and n), the reads at K = 10, 30,
  100, 300 up to K (`:714`), the percentile two-stage cluster bootstrap with a fixed seed (`:717`), the calibration
  of C5 against the LLM (`:718`);
- `PREREG.md` §8's bootstrap (`:1123-1124`): instances, then units within each drawn instance; the unit is the loop for
  a statistic of one arm at one n, and the cell for a statistic that combines arms or n;
- `PREREG.md:1644`: no gated run goes to the replay;
- the design doc's defaults as built, which `PREREG.md:712` adopts: `docs/m1-harness-design.md:139` (joins; kinds
  `llm` and `scripted` are the agent), `:140` (reads and subsets), `:146` (the paired calibration table), `:147` (the
  replay and its "≈ 0" checks);
- the M4 readings: `results/decisions.md:10498-10501` (R37 and R38: the replay's mean ± SE is not the two-stage
  bootstrap, so a post-processor gives the intervals), `:10511` and `:10516` (the run ids), `:10542-10548` (the replay
  groups) and `:10709-10713` (the builders' choices: C5 paired with its agent inside one setting, as `PREREG.md:713`'s
  join; pooled-over-n rows kept for every arm; the gated runs refused);
- the runbook: `docs/g3-runbook.md:217-224` (only the gated arms are left out) and `:1042-1050` (R37, R38);
- the shared statistics: `docs/g3-interface.md` section 6.1-6.4 (`:496-540`);
- the per-loop quantities: `docs/rederive/replay.md` section 4J, already computed in the replay program's lines.

### 4.1 Calls and their loops

- There are two calls: **boot** (sections 4.2-4.7) over the `--boot-replays`, and **tailoring** (4.8-4.10) over the
  `--tailoring-replays`. Each call's loops are the lines of its replays, each file in file order. A replay named twice
  in one call counts once. Blank lines are skipped; a damaged line refuses the call.
- **Namespace.** Each replay's `replay_summary.json` `namespaces` must hold exactly one value; every line of that replay
  takes it as its namespace. More or fewer refuse the call **[from the original's code]** (the lines carry no
  namespace, so a pooled replay's loops cannot be placed in cells). Under `--assume-namespace NS`, a replay without a
  summary takes NS. A replay named twice in one call counts once **[from the original's code]**.
- **Refusals** (each refuses the call; reasons named, no value printed) **[from the original's code, except the
  gated-arm rule, which is `PREREG.md:1644`]**:
  - a replay whose summary's `run_ids` include `m3-online-confirmation` or `m3-real-online`;
  - a line whose `arm` is a gated arm, `F1-fresh-seed` or `F1-train-cv` (`PREREG.md:1644`; `docs/g3-runbook.md:217`);
  - a line without `reads.valid` (the chosen candidate set);
  - the same (`run_id`, `loop_id`) in two replays of one call.
- Calls are independent. A token whose call was refused or not run is "not computed", with the reason.

### 4.2 The boot rows

- **The arm label** of a loop is its `arm`, its `experiment`, the letter K followed by its own budget `K`, and its
  `proposer_label`, joined by "/": for example `F1/m2-f1-grid/K100/luna-flex`, `F1/m2-k300/K300/luna-flex`,
  `F1/m2-controls/K100/c2`. The experiment stands in for the disclosure because the replay's lines carry none
  **[from the original's code]**. Use the experiment even if a line happens to carry a `disclosure` field: the token
  labels name experiments.
- **A boot row** is one (loop, read K): for each `reads.valid` entry whose `incumbent` is not null and whose `K` is one
  of 10, 30, 100, 300 **[from the original's code: reads at other K, such as a loop's own K of 12, are left out]**.
  The subset is "all": every such read, truncated loops and truncated reads included (`PREREG.md:714`;
  `docs/m1-harness-design.md:140`). The tokens use only this subset; the original's other two subsets change no "all"
  value, since they draw from the same streams on fewer rows.
- Each row carries the arm label, read K, namespace, `instance_id`, `draw`, `n_val`, `run_id`, `loop_id`,
  `setting_id`, `variant_id`, and the three values `A_K_SU`, `S_K_SU`, `O_K_common_SU`. A value that is absent, null
  or not finite is null **[from the original's code]**.
- **Row order:** all boot rows of the call sorted by the key (namespace as text, `instance_id` as text, `draw` as an
  integer, `n_val` as an integer, `run_id` as text, `loop_id` as text), in ascending order with plain codepoint
  comparison of the texts **[from the original's code]**. Every later list keeps this order. It decides the unit
  order and so the bootstrap draws (section 6).

### 4.3 Boot groups and units

- **A boot group** is (arm label, read K, n), where n is each distinct `n_val` of the arm label's rows at that read K,
  and also n = **all** (pooled over n), which is kept for every arm label (`results/decisions.md:10711`).
- Its rows: the boot rows with that arm label and read K, and, unless n is all, that `n_val`, in row order.
- **Unit** (`PREREG.md:1124`; `docs/g3-interface.md:517-525`): per n, every row is its own unit; for n = all, the unit
  is the cell (namespace, `instance_id`, `draw`), so the loops of one draw at different n stay together. Units are
  numbered in order of first appearance among the rows used (after the null filter of 4.4), and each unit's instance is
  its `instance_id`.
- An arm label may cover loops of more than one (setting, variant); they are pooled under the label
  **[from the original's code]**. The token rows' labels name the experiments `m2-f1-grid`, `m2-k300` and
  `m2-controls`.

### 4.4 Mean readings: A_K, S_K, O_K_common, and H5 (i)

For a boot group and a per-row value v:
1. Keep the rows whose v is not null, in row order. With none, there is no reading (no point, no interval).
2. **Point** = the arithmetic mean of v over the kept rows (each loop once; `PREREG.md:199`, `:717`). The pooled row's
   point is the plain mean over its loops too; only its bootstrap uses cells **[from the original's code]**.
3. **Replicates:** section 6, with the units of 4.3 numbered on the kept rows. Replicate b = Σ_r w_b,unit(r) v_r /
   Σ_r w_b,unit(r) over the kept rows r.
4. **SE and interval:** 4.6.

The values: for the C34 and C37 tokens, v is `A_K_SU`, `S_K_SU` or `O_K_common_SU` (quantity parts `A_K_SU`, `S_K_SU`,
`O_K_common_SU`). For **H5 (i)**, at read K = 10 and K = 30 only, v = `S_K_SU` − `A_K_SU` of the row, null when either
is null (quantity part `S_minus_A`). A positive value means selection on noise is the larger part of
O_K_common = S_K + A_K (`PREREG.md:108`: "At K ≤ 30, selection on noise is the larger part of optimism"). The per-loop
difference, the two K and the part names are **[from the original's code]**.

### 4.5 H5 (ii): the adaptive share

For a boot group (the tokens use n = all, read K = 10, 30, 100):
1. Keep the rows where both `A_K_SU` and `O_K_common_SU` are not null, in row order.
2. **Point** = Σ `A_K_SU` / Σ `O_K_common_SU` over the kept rows (a ratio of sums, equal to mean(A_K) / mean(O_K_common));
   no point when there are no kept rows or the denominator sum is ≤ 0.
3. **Replicates** (section 6, quantity part `adaptive_share`, units as in 4.3 on the kept rows): replicate b =
   Σ w num / Σ w den with the same multiplicities in both sums; **undefined** when Σ w den ≤ 0. Undefined replicates
   are dropped and counted (`undefined`, out of B).
4. **SE and interval:** 4.6, on the defined replicates, with the scale of 4.6.

`PREREG.md:108` says only that "the adaptive part's share grows with K"; the share's form, the ratio of sums on the same
replicates, the undefined rule and the drop are **[from the original's code]**.

### 4.6 SE, and when an interval exists

**[from the original's code, the whole subsection]**
- **SE** = the sample SD (ddof 1) of the defined replicates. It exists only when the reading has at least 2 units, at
  least 2 defined replicates, and the SD is above 1e-12 × max(1, scale). The scale is: for a mean reading, the largest
  |v| over the kept rows; for the share, the larger of |point| (when there is a point) and the largest |replicate| over
  the defined replicates (zero when neither exists); for the paired difference (4.9), the largest |d| over the pairs.
- **The interval** (section 6.4's percentile ends) is written only when the SE exists. Without it, the `_lo` and `_hi`
  tokens are "not computed: no interval". An infinite end is written as null with a note.
- The SE itself is no token; it goes to the diagnostics file.

### 4.7 C2's "≈ 0" check (C37.check_*)

`PREREG.md:736`, `:749`; `docs/m1-harness-design.md:147`. The original copied this check from the replay's own output
**[from the original's code]**. So does the program:
- From the `--c2-replay` replay's `replay_summary.json` (default `f1-controls`, the replay of that name in the boot
  call; without it, the four tokens are "not computed: replay <name> not in the boot call"), take the `c2_check`
  entries with
  `proposer_label` `c2`, `K` 100, `candidates` `valid` and `subset` `all`. Exactly one must match; with none or
  several, the four C37.check tokens are "not computed", naming the count.
- `C37.check_mean`, `C37.check_se`, `C37.check_z` are its `A_K.mean`, `A_K.se`, `A_K.z` as numbers.
- `C37.check_flag` is the text the original's summary prints for `A_K.flag`: the word `yes` when the flag is true and
  `no` when it is false **[from the original's code]**.
- **Cross-check** (recorded in `meta.json`, never printed as a value): the program recomputes the same entry from the
  replay's lines by `docs/rederive/replay.md` section 4M, restated here. Group the lines by (`setting_id`,
  `variant_id`); a group counts only when its first line (file order) has `proposer_kind` `c2`. In such a group, each
  loop contributes the `A_K_SU` of its `reads.valid` entry whose `K` equals the loop's own `K` and whose `incumbent` is
  not null, if any; drop null and non-finite values. With m values: mean (arithmetic), sd (ddof 1; null below 2
  values), se = sd / √m, z = mean / se (null when se is null or zero), flag = z not null and |z| > 3. The program
  records whether each of the four agrees with the copied entry (floats within 1e-9 × max(1, |value|), exactly for the
  flag). Under `--assume-namespace` (no summary), the recomputed entry stands in, and each of the four tokens carries
  the note "recomputed from lines; no replay summary".

### 4.8 The tailoring rows and pairings (R38)

`PREREG.md:727` (the LLM's own tailoring is A_K(LLM) − A_K(C5)), `:634-636`, `:570`; `results/decisions.md:10710`
(pairing inside one setting, `PREREG.md:713`'s join); `docs/m1-harness-design.md:139` (kinds `llm` and `scripted` are
the agent).
- **Sides.** A loop is on the **agent** side when its `proposer_kind` is `llm` or `scripted`, on the **c5** side when
  it is `c5`, and on neither otherwise.
- **A tailoring row** is one (loop, read K) of a side's loop: every `reads.valid` entry with a non-null `incumbent`, at
  any read K (not limited to 10, 30, 100, 300), whose `A_K_SU` is not null and finite
  **[from the original's code: the K and the null rule]**. It carries namespace, `instance_id`, `draw`, `n_val`,
  `arm`, `proposer_label`, the loop's own `K` (loop K), the read K, side, `setting_id`, `variant_id`, `c5_mix`,
  `run_id`, `loop_id` and `A_K_SU`. Rows are sorted by the key of 4.2.
- **The tailoring label** of a row is its `arm`, the letter K followed by its loop K, and its `proposer_label`, joined
  by "/": for example `F1/K100/luna-flex`, `F1/K100/c5`, `F1/K100/c5-global`, `F3/K100/c5`. It holds neither the
  disclosure nor the experiment **[from the original's code]**.
- **Refusals** (each refuses the tailoring call) **[from the original's code]**:
  - two different loops with the same (`setting_id`, `variant_id`, namespace, `instance_id`, `draw`, `n_val`);
  - a (setting, variant) whose rows carry more than one tailoring label;
  - one (agent label, C5 label) pair arising from two different (setting, agent variant, C5 variant) pairings, since
    the seed parts name the labels and not the setting (section 6.2).
- **Pairings:** for each `setting_id` in sorted text order, its agent variants (distinct `variant_id` of agent rows,
  sorted) and its C5 variants (likewise). Every agent variant is paired with every C5 variant of the same setting.
  Variants of a setting that has no partner on the other side are listed in the diagnostics only (no C5 ran under F0).
- **Tailoring rows of a pairing:** for each read K in the sorted union of both sides' read K, for each n in the sorted
  union of both sides' `n_val` at that K, and then n = **all**: the agent rows of the agent variant at that K (and that
  n unless all), and the C5 rows of the C5 variant likewise, each in row order.

### 4.9 The paired difference A_K(agent) − A_K(C5)

For one pairing, read K and n:
1. Index each side's rows by cell-n (namespace, `instance_id`, `draw`, `n_val`); two rows of one side in one cell-n
   refuse the call.
2. **Shared cell-ns:** the agent side's cell-ns, in the agent rows' order, that the C5 side also has
   **[from the original's code: the order]**. `only_agent` and `only_c5` count each side's cell-ns the other lacks
   (diagnostics only).
3. **pairs** = the number of shared cell-ns. For each, d = `A_K_SU`(agent) − 1.0 × `A_K_SU`(C5).
4. **Point** = the arithmetic mean of d over the pairs; no point when there are no pairs.
5. **Replicates** (section 6, the paired parts): the unit is the cell (namespace, `instance_id`, `draw`) of each pair,
   numbered in order of first appearance among the pairs (`PREREG.md:1124`: a paired contrast is resampled by cell).
   Per n each pair is its own cell; for n = all a cell brings its pairs at every n. Replicate b = Σ w d / Σ w over the
   pairs. A replicate with Σ w = 0 would be undefined and counted against the interval (rule "against",
   `docs/g3-interface.md:529-537`); it cannot happen, since every drawn instance draws at least one unit
   **[from the original's code: the rule]**.
6. **SE and interval:** 4.6, where "units" is the number of distinct cells among the pairs and the scale is max |d|.

### 4.10 The calibration ratio beside it (C36.sd_ratio_*)

`PREREG.md:636` states C5's mismatch with luna's edits; `PREREG.md:718` and `docs/m1-harness-design.md:146` define the
paired calibration table, which the replay program computes (`docs/rederive/replay.md` section 4N) and this unit reads.
For each tailoring replay, for each `calibration_paired` entry:
- a = the entry's `agent.sd_dV_over_sigma0.median`; c = its `c5.sd_dV_over_sigma0.median` (null when the summary or
  the key is absent or the value is not finite);
- **sd_dV_ratio_c5_over_agent** = c / a, null when either is null or a ≤ 0 **[from the original's code]**.

A token's entry is selected among all tailoring replays' entries by the conditions in section 5 (`setting_id` or the
replay's name, `c5_label`, `n_val`, `subset` `all`). A replay's name is its name in the call (`f1-controls`, `f0f3`),
which stands for the original's replay path `results/raw/m4-decomp/m4-decomp-20261129/<name>`. Exactly one entry must match; with none or several the token is
"not computed", naming the count. A null ratio is "not computed: ratio undefined".

### 4.11 B, and writing values

- **B** is the `--B` the program ran with (default 2000). `C35.B` is that integer.
- Nothing is rounded: points, interval ends and the C2 check's numbers are written unrounded as JSON numbers at full
  double precision; `pairs` and undefined counts as integers; `C37.check_flag` as the string of 4.7
  **[from the original's code: no rounding before the summary file]**. Formatting to the printed text is the
  comparator's job.

## 5. Tokens

Notation:
- **L** = `F1/m2-f1-grid/K100/luna-flex`; **L3** = `F1/m2-k300/K300/luna-flex`; **LC** = `F1/m2-controls/K100/c2`
  (boot arm labels, 4.2).
- **D(label, n, K)** = the boot group of 4.3 in the boot call, subset "all", with n one of 200, 2000, 20000 or all.
  "Q pt", "Q lo", "Q hi" are a reading's point and the low and high ends of its 95% interval (4.4-4.6, section 6).
- **AG** = `F1/K100/luna-flex`, **AG3** = `F3/K100/luna-flex`, **CD** = `F1/K100/c5`, **C5g** = `F1/K100/c5-global`,
  **C5l** = `F1/K100/c5-local`, **C53** = `F3/K100/c5` (tailoring labels, 4.8).
- **P(agent, c5, n)** = the tailoring row of 4.9 for that label pair at read K = 100 and n, in the tailoring call.
- **Cal(selector, c5 label, n)** = the calibration entry of 4.10 whose `c5_label`, `n_val` and `subset` `all` match,
  and whose `setting_id` (or replay name) matches the selector.
- "stream" gives a B token's seed parts after the base seed (section 6.2): boot streams as
  (`m4-decomp`, label, n part, K part, quantity); paired streams as (`inference`, `paired`, `A_K_SU`, `1.0`,
  `m4-tailoring`, agent label, C5 label, n part, K part).
- "Original field" names the original's `summary.json` locator, for the comparator and a miss investigator.

Classes follow the plan's match rules (`results/decisions.md:12102-12113`): E for points, counts, the C2 check, the
ratios and B; B for interval ends and the counts of undefined replicates. A B token falls under rule E when the program
reproduces the seed scheme and B (section 6.6).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| C34.a_k300 | A_K in SU, K = 300 luna loops read at K = 300, n = 200 | A_K_SU pt of D(L3, 200, 300) (4.4) | signed:2 | E | `rows[].A_K_SU.point` |
| C34.a_k300_hi | upper end of C34.a_k300's interval | A_K_SU hi of D(L3, 200, 300) (4.6, 6) | signed:2 | B | stream (m4-decomp, L3, n200, K300, A_K_SU) |
| C34.a_k300_lo | lower end of the same interval | A_K_SU lo of D(L3, 200, 300) | signed:2 | B | same stream |
| C34.a_n200 | A_K in SU, luna grid, n = 200, read K = 100 | A_K_SU pt of D(L, 200, 100) (4.4) | signed:2 | E | `rows[].A_K_SU.point` |
| C34.a_n2000 | as C34.a_n200 at n = 2000 | A_K_SU pt of D(L, 2000, 100) | signed:2 | E | `rows[].A_K_SU.point` |
| C34.a_n20000 | as C34.a_n200 at n = 20000 | A_K_SU pt of D(L, 20000, 100) | signed:2 | E | `rows[].A_K_SU.point` |
| C34.a_n20000_hi | upper end of C34.a_n20000's interval | A_K_SU hi of D(L, 20000, 100) | signed:2 | B | stream (m4-decomp, L, n20000, K100, A_K_SU) |
| C34.a_n20000_lo | lower end of the same interval | A_K_SU lo of D(L, 20000, 100) | signed:2 | B | same stream |
| C34.a_n2000_hi | upper end of C34.a_n2000's interval | A_K_SU hi of D(L, 2000, 100) | signed:2 | B | stream (m4-decomp, L, n2000, K100, A_K_SU) |
| C34.a_n2000_lo | lower end of the same interval | A_K_SU lo of D(L, 2000, 100) | signed:2 | B | same stream |
| C34.a_n200_hi | upper end of C34.a_n200's interval | A_K_SU hi of D(L, 200, 100) | signed:2 | B | stream (m4-decomp, L, n200, K100, A_K_SU) |
| C34.a_n200_k10 | A_K in SU, luna grid, n = 200, read K = 10 | A_K_SU pt of D(L, 200, 10) | signed:2 | E | `rows[].A_K_SU.point` |
| C34.a_n200_k10_hi | upper end of C34.a_n200_k10's interval | A_K_SU hi of D(L, 200, 10) | signed:2 | B | stream (m4-decomp, L, n200, K10, A_K_SU) |
| C34.a_n200_k10_lo | lower end of the same interval | A_K_SU lo of D(L, 200, 10) | signed:2 | B | same stream |
| C34.a_n200_k30 | A_K in SU, luna grid, n = 200, read K = 30 | A_K_SU pt of D(L, 200, 30) | signed:2 | E | `rows[].A_K_SU.point` |
| C34.a_n200_k30_hi | upper end of C34.a_n200_k30's interval | A_K_SU hi of D(L, 200, 30) | signed:2 | B | stream (m4-decomp, L, n200, K30, A_K_SU) |
| C34.a_n200_k30_lo | lower end of the same interval | A_K_SU lo of D(L, 200, 30) | signed:2 | B | same stream |
| C34.a_n200_lo | lower end of C34.a_n200's interval | A_K_SU lo of D(L, 200, 100) | signed:2 | B | stream (m4-decomp, L, n200, K100, A_K_SU) |
| C34.a_pooled | A_K in SU, luna grid, pooled over n, read K = 100 | A_K_SU pt of D(L, all, 100) (4.3-4.4; cell units) | signed:2 | E | `rows[].A_K_SU.point` (n_val "all") |
| C34.a_pooled_hi | upper end of C34.a_pooled's interval | A_K_SU hi of D(L, all, 100) | signed:2 | B | stream (m4-decomp, L, nall, K100, A_K_SU) |
| C34.a_pooled_lo | lower end of the same interval | A_K_SU lo of D(L, all, 100) | signed:2 | B | same stream |
| C34.ocom_k300 | O_K_common in SU, K = 300 luna loops read at K = 300, n = 200 | O_K_common_SU pt of D(L3, 200, 300) | signed:2 | E | `rows[].O_K_common_SU.point` |
| C34.ocom_k300_hi | upper end of C34.ocom_k300's interval | O_K_common_SU hi of D(L3, 200, 300) | signed:2 | B | stream (m4-decomp, L3, n200, K300, O_K_common_SU) |
| C34.ocom_k300_lo | lower end of the same interval | O_K_common_SU lo of D(L3, 200, 300) | signed:2 | B | same stream |
| C34.ocom_n200 | O_K_common in SU, luna grid, n = 200, read K = 100 | O_K_common_SU pt of D(L, 200, 100) | signed:2 | E | `rows[].O_K_common_SU.point` |
| C34.ocom_n2000 | as C34.ocom_n200 at n = 2000 | O_K_common_SU pt of D(L, 2000, 100) | signed:2 | E | `rows[].O_K_common_SU.point` |
| C34.ocom_n20000 | as C34.ocom_n200 at n = 20000 | O_K_common_SU pt of D(L, 20000, 100) | signed:2 | E | `rows[].O_K_common_SU.point` |
| C34.ocom_n20000_hi | upper end of C34.ocom_n20000's interval | O_K_common_SU hi of D(L, 20000, 100) | signed:2 | B | stream (m4-decomp, L, n20000, K100, O_K_common_SU) |
| C34.ocom_n20000_lo | lower end of the same interval | O_K_common_SU lo of D(L, 20000, 100) | signed:2 | B | same stream |
| C34.ocom_n2000_hi | upper end of C34.ocom_n2000's interval | O_K_common_SU hi of D(L, 2000, 100) | signed:2 | B | stream (m4-decomp, L, n2000, K100, O_K_common_SU) |
| C34.ocom_n2000_lo | lower end of the same interval | O_K_common_SU lo of D(L, 2000, 100) | signed:2 | B | same stream |
| C34.ocom_n200_hi | upper end of C34.ocom_n200's interval | O_K_common_SU hi of D(L, 200, 100) | signed:2 | B | stream (m4-decomp, L, n200, K100, O_K_common_SU) |
| C34.ocom_n200_k10 | O_K_common in SU, luna grid, n = 200, read K = 10 | O_K_common_SU pt of D(L, 200, 10) | signed:2 | E | `rows[].O_K_common_SU.point` |
| C34.ocom_n200_k10_hi | upper end of C34.ocom_n200_k10's interval | O_K_common_SU hi of D(L, 200, 10) | signed:2 | B | stream (m4-decomp, L, n200, K10, O_K_common_SU) |
| C34.ocom_n200_k10_lo | lower end of the same interval | O_K_common_SU lo of D(L, 200, 10) | signed:2 | B | same stream |
| C34.ocom_n200_k30 | O_K_common in SU, luna grid, n = 200, read K = 30 | O_K_common_SU pt of D(L, 200, 30) | signed:2 | E | `rows[].O_K_common_SU.point` |
| C34.ocom_n200_k30_hi | upper end of C34.ocom_n200_k30's interval | O_K_common_SU hi of D(L, 200, 30) | signed:2 | B | stream (m4-decomp, L, n200, K30, O_K_common_SU) |
| C34.ocom_n200_k30_lo | lower end of the same interval | O_K_common_SU lo of D(L, 200, 30) | signed:2 | B | same stream |
| C34.ocom_n200_lo | lower end of C34.ocom_n200's interval | O_K_common_SU lo of D(L, 200, 100) | signed:2 | B | stream (m4-decomp, L, n200, K100, O_K_common_SU) |
| C34.ocom_pooled | O_K_common in SU, luna grid, pooled over n, read K = 100 | O_K_common_SU pt of D(L, all, 100) | signed:2 | E | `rows[].O_K_common_SU.point` (n_val "all") |
| C34.ocom_pooled_hi | upper end of C34.ocom_pooled's interval | O_K_common_SU hi of D(L, all, 100) | signed:2 | B | stream (m4-decomp, L, nall, K100, O_K_common_SU) |
| C34.ocom_pooled_lo | lower end of the same interval | O_K_common_SU lo of D(L, all, 100) | signed:2 | B | same stream |
| C34.s_k300 | S_K in SU, K = 300 luna loops read at K = 300, n = 200 | S_K_SU pt of D(L3, 200, 300) | signed:2 | E | `rows[].S_K_SU.point` |
| C34.s_k300_hi | upper end of C34.s_k300's interval | S_K_SU hi of D(L3, 200, 300) | signed:2 | B | stream (m4-decomp, L3, n200, K300, S_K_SU) |
| C34.s_k300_lo | lower end of the same interval | S_K_SU lo of D(L3, 200, 300) | signed:2 | B | same stream |
| C34.s_n200 | S_K in SU, luna grid, n = 200, read K = 100 | S_K_SU pt of D(L, 200, 100) | signed:2 | E | `rows[].S_K_SU.point` |
| C34.s_n2000 | as C34.s_n200 at n = 2000 | S_K_SU pt of D(L, 2000, 100) | signed:2 | E | `rows[].S_K_SU.point` |
| C34.s_n20000 | as C34.s_n200 at n = 20000 | S_K_SU pt of D(L, 20000, 100) | signed:2 | E | `rows[].S_K_SU.point` |
| C34.s_n20000_hi | upper end of C34.s_n20000's interval | S_K_SU hi of D(L, 20000, 100) | signed:2 | B | stream (m4-decomp, L, n20000, K100, S_K_SU) |
| C34.s_n20000_lo | lower end of the same interval | S_K_SU lo of D(L, 20000, 100) | signed:2 | B | same stream |
| C34.s_n2000_hi | upper end of C34.s_n2000's interval | S_K_SU hi of D(L, 2000, 100) | signed:2 | B | stream (m4-decomp, L, n2000, K100, S_K_SU) |
| C34.s_n2000_lo | lower end of the same interval | S_K_SU lo of D(L, 2000, 100) | signed:2 | B | same stream |
| C34.s_n200_hi | upper end of C34.s_n200's interval | S_K_SU hi of D(L, 200, 100) | signed:2 | B | stream (m4-decomp, L, n200, K100, S_K_SU) |
| C34.s_n200_k10 | S_K in SU, luna grid, n = 200, read K = 10 | S_K_SU pt of D(L, 200, 10) | signed:2 | E | `rows[].S_K_SU.point` |
| C34.s_n200_k10_hi | upper end of C34.s_n200_k10's interval | S_K_SU hi of D(L, 200, 10) | signed:2 | B | stream (m4-decomp, L, n200, K10, S_K_SU) |
| C34.s_n200_k10_lo | lower end of the same interval | S_K_SU lo of D(L, 200, 10) | signed:2 | B | same stream |
| C34.s_n200_k30 | S_K in SU, luna grid, n = 200, read K = 30 | S_K_SU pt of D(L, 200, 30) | signed:2 | E | `rows[].S_K_SU.point` |
| C34.s_n200_k30_hi | upper end of C34.s_n200_k30's interval | S_K_SU hi of D(L, 200, 30) | signed:2 | B | stream (m4-decomp, L, n200, K30, S_K_SU) |
| C34.s_n200_k30_lo | lower end of the same interval | S_K_SU lo of D(L, 200, 30) | signed:2 | B | same stream |
| C34.s_n200_lo | lower end of C34.s_n200's interval | S_K_SU lo of D(L, 200, 100) | signed:2 | B | stream (m4-decomp, L, n200, K100, S_K_SU) |
| C34.s_pooled | S_K in SU, luna grid, pooled over n, read K = 100 | S_K_SU pt of D(L, all, 100) | signed:2 | E | `rows[].S_K_SU.point` (n_val "all") |
| C34.s_pooled_hi | upper end of C34.s_pooled's interval | S_K_SU hi of D(L, all, 100) | signed:2 | B | stream (m4-decomp, L, nall, K100, S_K_SU) |
| C34.s_pooled_lo | lower end of the same interval | S_K_SU lo of D(L, all, 100) | signed:2 | B | same stream |
| C35.B | bootstrap replicates behind every interval and undefined count of this unit | B (4.11) | int_commas | E | top-level `B`; also the setting `PREREG.md:717` names |
| C35.share_k10 | adaptive share ΣA_K / ΣO_K_common, luna grid, pooled over n, read K = 10 | share pt of D(L, all, 10) (4.5) | signed:2 | E | `h5.adaptive_share_by_K[].adaptive_share.point` |
| C35.share_k100 | as C35.share_k10 at read K = 100 | share pt of D(L, all, 100) (4.5) | signed:2 | E | same locator, K = 100 |
| C35.share_k100_hi | upper end of C35.share_k100's interval | share hi of D(L, all, 100) (4.5-4.6, 6) | signed:2 | B | stream (m4-decomp, L, nall, K100, adaptive_share) |
| C35.share_k100_lo | lower end of the same interval | share lo of D(L, all, 100) | signed:2 | B | same stream |
| C35.share_k100_undef | undefined replicates of C35.share_k100's bootstrap (out of B) | undefined count of 4.5 step 3 | int | B | `...adaptive_share.undefined`; same stream |
| C35.share_k10_hi | upper end of C35.share_k10's interval | share hi of D(L, all, 10) | signed:2 | B | stream (m4-decomp, L, nall, K10, adaptive_share) |
| C35.share_k10_lo | lower end of the same interval | share lo of D(L, all, 10) | signed:2 | B | same stream |
| C35.share_k10_undef | undefined replicates of C35.share_k10's bootstrap | undefined count of 4.5 step 3 | int | B | `...adaptive_share.undefined`; same stream |
| C35.share_k30 | as C35.share_k10 at read K = 30 | share pt of D(L, all, 30) (4.5) | signed:2 | E | same locator, K = 30 |
| C35.share_k30_hi | upper end of C35.share_k30's interval | share hi of D(L, all, 30) | signed:2 | B | stream (m4-decomp, L, nall, K30, adaptive_share) |
| C35.share_k30_lo | lower end of the same interval | share lo of D(L, all, 30) | signed:2 | B | same stream |
| C35.share_k30_undef | undefined replicates of C35.share_k30's bootstrap | undefined count of 4.5 step 3 | int | B | `...adaptive_share.undefined`; same stream |
| C35.sma_k10_n200 | H5 (i): mean of S_K − A_K in SU at read K = 10, luna grid, n = 200 | S_minus_A pt of D(L, 200, 10) (4.4) | signed:2 | E | `h5.S_minus_A_K10[].S_minus_A_SU.point` |
| C35.sma_k10_n2000 | as C35.sma_k10_n200 at n = 2000 | S_minus_A pt of D(L, 2000, 10) | signed:2 | E | same locator |
| C35.sma_k10_n20000 | as C35.sma_k10_n200 at n = 20000 | S_minus_A pt of D(L, 20000, 10) | signed:2 | E | same locator |
| C35.sma_k10_n20000_hi | upper end of C35.sma_k10_n20000's interval | S_minus_A hi of D(L, 20000, 10) | signed:2 | B | stream (m4-decomp, L, n20000, K10, S_minus_A) |
| C35.sma_k10_n20000_lo | lower end of the same interval | S_minus_A lo of D(L, 20000, 10) | signed:2 | B | same stream |
| C35.sma_k10_n2000_hi | upper end of C35.sma_k10_n2000's interval | S_minus_A hi of D(L, 2000, 10) | signed:2 | B | stream (m4-decomp, L, n2000, K10, S_minus_A) |
| C35.sma_k10_n2000_lo | lower end of the same interval | S_minus_A lo of D(L, 2000, 10) | signed:2 | B | same stream |
| C35.sma_k10_n200_hi | upper end of C35.sma_k10_n200's interval | S_minus_A hi of D(L, 200, 10) | signed:2 | B | stream (m4-decomp, L, n200, K10, S_minus_A) |
| C35.sma_k10_n200_lo | lower end of the same interval | S_minus_A lo of D(L, 200, 10) | signed:2 | B | same stream |
| C35.sma_k10_pooled | as C35.sma_k10_n200, pooled over n | S_minus_A pt of D(L, all, 10) | signed:2 | E | same locator, n_val "all" |
| C35.sma_k10_pooled_hi | upper end of C35.sma_k10_pooled's interval | S_minus_A hi of D(L, all, 10) | signed:2 | B | stream (m4-decomp, L, nall, K10, S_minus_A) |
| C35.sma_k10_pooled_lo | lower end of the same interval | S_minus_A lo of D(L, all, 10) | signed:2 | B | same stream |
| C35.sma_k30_n200 | H5 (i): mean of S_K − A_K in SU at read K = 30, luna grid, n = 200 | S_minus_A pt of D(L, 200, 30) (4.4) | signed:2 | E | `h5.S_minus_A_K30[].S_minus_A_SU.point` |
| C35.sma_k30_n2000 | as C35.sma_k30_n200 at n = 2000 | S_minus_A pt of D(L, 2000, 30) | signed:2 | E | same locator |
| C35.sma_k30_n20000 | as C35.sma_k30_n200 at n = 20000 | S_minus_A pt of D(L, 20000, 30) | signed:2 | E | same locator |
| C35.sma_k30_n20000_hi | upper end of C35.sma_k30_n20000's interval | S_minus_A hi of D(L, 20000, 30) | signed:2 | B | stream (m4-decomp, L, n20000, K30, S_minus_A) |
| C35.sma_k30_n20000_lo | lower end of the same interval | S_minus_A lo of D(L, 20000, 30) | signed:2 | B | same stream |
| C35.sma_k30_n2000_hi | upper end of C35.sma_k30_n2000's interval | S_minus_A hi of D(L, 2000, 30) | signed:2 | B | stream (m4-decomp, L, n2000, K30, S_minus_A) |
| C35.sma_k30_n2000_lo | lower end of the same interval | S_minus_A lo of D(L, 2000, 30) | signed:2 | B | same stream |
| C35.sma_k30_n200_hi | upper end of C35.sma_k30_n200's interval | S_minus_A hi of D(L, 200, 30) | signed:2 | B | stream (m4-decomp, L, n200, K30, S_minus_A) |
| C35.sma_k30_n200_lo | lower end of the same interval | S_minus_A lo of D(L, 200, 30) | signed:2 | B | same stream |
| C35.sma_k30_pooled | as C35.sma_k30_n200, pooled over n | S_minus_A pt of D(L, all, 30) | signed:2 | E | same locator, n_val "all" |
| C35.sma_k30_pooled_hi | upper end of C35.sma_k30_pooled's interval | S_minus_A hi of D(L, all, 30) | signed:2 | B | stream (m4-decomp, L, nall, K30, S_minus_A) |
| C35.sma_k30_pooled_lo | lower end of the same interval | S_minus_A lo of D(L, all, 30) | signed:2 | B | same stream |
| C37.a_n200 | A_K in SU of the seed-swap control C2, n = 200, read K = 100 | A_K_SU pt of D(LC, 200, 100) (4.4) | signed:2 | E | `rows[].A_K_SU.point` |
| C37.a_n2000 | as C37.a_n200 at n = 2000 | A_K_SU pt of D(LC, 2000, 100) | signed:2 | E | `rows[].A_K_SU.point` |
| C37.a_n20000 | as C37.a_n200 at n = 20000 | A_K_SU pt of D(LC, 20000, 100) | signed:2 | E | `rows[].A_K_SU.point` |
| C37.a_n20000_hi | upper end of C37.a_n20000's interval | A_K_SU hi of D(LC, 20000, 100) | signed:2 | B | stream (m4-decomp, LC, n20000, K100, A_K_SU) |
| C37.a_n20000_lo | lower end of the same interval | A_K_SU lo of D(LC, 20000, 100) | signed:2 | B | same stream |
| C37.a_n2000_hi | upper end of C37.a_n2000's interval | A_K_SU hi of D(LC, 2000, 100) | signed:2 | B | stream (m4-decomp, LC, n2000, K100, A_K_SU) |
| C37.a_n2000_lo | lower end of the same interval | A_K_SU lo of D(LC, 2000, 100) | signed:2 | B | same stream |
| C37.a_n200_hi | upper end of C37.a_n200's interval | A_K_SU hi of D(LC, 200, 100) | signed:2 | B | stream (m4-decomp, LC, n200, K100, A_K_SU) |
| C37.a_n200_lo | lower end of the same interval | A_K_SU lo of D(LC, 200, 100) | signed:2 | B | same stream |
| C37.a_pooled | A_K in SU of C2, pooled over n, read K = 100 | A_K_SU pt of D(LC, all, 100) | signed:2 | E | `rows[].A_K_SU.point` (n_val "all") |
| C37.a_pooled_hi | upper end of C37.a_pooled's interval | A_K_SU hi of D(LC, all, 100) | signed:2 | B | stream (m4-decomp, LC, nall, K100, A_K_SU) |
| C37.a_pooled_lo | lower end of the same interval | A_K_SU lo of D(LC, all, 100) | signed:2 | B | same stream |
| C37.check_mean | the replay's own C2 "≈ 0" check: loop-level mean of A_K_SU over the C2 loops at their own K = 100 | `A_K.mean` of the selected `c2_check` entry (4.7) | signed:2 | E | `replay_checks[f1-controls].c2_check[c2, K 100, valid, all].A_K.mean` |
| C37.check_se | its loop-level SE (sd / √m) | `A_K.se` of the same entry (4.7) | fixed:2 | E | `...A_K.se` |
| C37.check_z | its z = mean / SE | `A_K.z` of the same entry (4.7) | fixed:1 | E | `...A_K.z` |
| C36.d_n200 | A_K(luna) − A_K(C5), the default C5, F1, n = 200, K = 100 | diff pt of P(AG, CD, 200) (4.9) | signed:2 | E | `rows[].diff_SU.point` (tailoring summary) |
| C36.d_n2000 | as C36.d_n200 at n = 2000 | diff pt of P(AG, CD, 2000) | signed:2 | E | `rows[].diff_SU.point` |
| C36.d_n20000 | as C36.d_n200 at n = 20000 | diff pt of P(AG, CD, 20000) | signed:2 | E | `rows[].diff_SU.point` |
| C36.d_n20000_hi | upper end of C36.d_n20000's interval | diff hi of P(AG, CD, 20000) (4.6, 6) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG, CD, n20000, K100) |
| C36.d_n20000_lo | lower end of the same interval | diff lo of P(AG, CD, 20000) | signed:2 | B | same stream |
| C36.d_n2000_hi | upper end of C36.d_n2000's interval | diff hi of P(AG, CD, 2000) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG, CD, n2000, K100) |
| C36.d_n2000_lo | lower end of the same interval | diff lo of P(AG, CD, 2000) | signed:2 | B | same stream |
| C36.d_n200_hi | upper end of C36.d_n200's interval | diff hi of P(AG, CD, 200) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG, CD, n200, K100) |
| C36.d_n200_lo | lower end of the same interval | diff lo of P(AG, CD, 200) | signed:2 | B | same stream |
| C36.d_n200_pairs | shared cell-ns behind C36.d_n200 | pairs of P(AG, CD, 200) (4.9 step 3) | int | E | `rows[].pairs` |
| C36.d_pooled | as C36.d_n200, pooled over n | diff pt of P(AG, CD, all) | signed:2 | E | `rows[].diff_SU.point` (n_val "all") |
| C36.d_pooled_hi | upper end of C36.d_pooled's interval | diff hi of P(AG, CD, all) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG, CD, nall, K100) |
| C36.d_pooled_lo | lower end of the same interval | diff lo of P(AG, CD, all) | signed:2 | B | same stream |
| C36.d_pooled_pairs | shared cell-ns behind C36.d_pooled (all n) | pairs of P(AG, CD, all) | int | E | `rows[].pairs` |
| C36.f3 | A_K(luna) − A_K(C5) under the feedback arm F3, default C5, n = 200, K = 100 | diff pt of P(AG3, C53, 200) | signed:2 | E | `rows[].diff_SU.point` |
| C36.f3_hi | upper end of C36.f3's interval | diff hi of P(AG3, C53, 200) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG3, C53, n200, K100) |
| C36.f3_lo | lower end of the same interval | diff lo of P(AG3, C53, 200) | signed:2 | B | same stream |
| C36.global | A_K(luna) − A_K(C5 sensitivity mix "global"), F1, n = 200, K = 100 | diff pt of P(AG, C5g, 200) | signed:2 | E | `rows[].diff_SU.point` |
| C36.global_hi | upper end of C36.global's interval | diff hi of P(AG, C5g, 200) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG, C5g, n200, K100) |
| C36.global_lo | lower end of the same interval | diff lo of P(AG, C5g, 200) | signed:2 | B | same stream |
| C36.global_pairs | shared cell-ns behind C36.global | pairs of P(AG, C5g, 200) | int | E | `rows[].pairs` |
| C36.local | A_K(luna) − A_K(C5 sensitivity mix "local"), F1, n = 200, K = 100 | diff pt of P(AG, C5l, 200) | signed:2 | E | `rows[].diff_SU.point` |
| C36.local_hi | upper end of C36.local's interval | diff hi of P(AG, C5l, 200) | signed:2 | B | stream (inference, paired, A_K_SU, 1.0, m4-tailoring, AG, C5l, n200, K100) |
| C36.local_lo | lower end of the same interval | diff lo of P(AG, C5l, 200) | signed:2 | B | same stream |
| C36.sd_ratio_f3 | median sd_dV/σ0 of the default C5's edits over the agent's, F3 setting, n = 200, edit subset all | ratio of Cal(setting `f4a9600b933f`, `c5`, 200) (4.10) | fixed:1 | E | `calibration[].sd_dV_ratio_c5_over_agent` |
| C36.sd_ratio_global | the same ratio for the C5 mix "global", F1 setting, n = 200 | ratio of Cal(setting `d9c37ff70ec8`, `c5-global`, 200) | fixed:1 | E | same locator |
| C36.sd_ratio_hi | the same ratio for the default C5 on the F1 grid at n = 200 (one end of the paper's range wording) | ratio of Cal(replay `f1-controls`, `c5`, 200) | fixed:1 | E | same locator; the original selects by the replay path `results/raw/m4-decomp/m4-decomp-20261129/f1-controls` |
| C36.sd_ratio_lo | the same ratio for the default C5 on the F1 grid at n = 2000 (the other end of the range wording) | ratio of Cal(replay `f1-controls`, `c5`, 2000) | fixed:1 | E | same locator and replay selector |
| C36.sd_ratio_local | the same ratio for the C5 mix "local", F1 setting, n = 200 | ratio of Cal(setting `d9c37ff70ec8`, `c5-local`, 200) | fixed:1 | E | same locator |
| C37.check_flag | the C2 check's "≈ 0" flag (|z| > 3) as the summary prints it | the word of 4.7 for the selected entry's `A_K.flag` | raw | E | read by the original's spec from `summary.md` (the replay-checks table, flag column), since `summary.json` holds a boolean |

## 6. Resampling and seeds

The approved scheme is a percentile two-stage cluster bootstrap with a fixed seed (`PREREG.md:717`, `:1098`,
`:1123`), here at B = 2000 (the original's `meta.json` `bootstrap.B`). The unit within a drawn instance is the loop for
one arm at one n, and the cell when n are pooled or arms are paired (`PREREG.md:1124`). The generator, the draw order
and the quantile convention are `docs/g3-interface.md` section 6 (`:496-540`). The choices below that only the
original settles are marked.

### 6.1 Units, clusters and their order

- **Cluster:** `instance_id`. **Unit:** the loop (boot, per n), or the (namespace, `instance_id`, `draw`) cell (boot,
  n = all; and every paired reading).
- **Unit order:** first appearance among the reading's kept rows (4.4 step 1, 4.5 step 1) or pairs (4.9 step 2), which
  follow the row order of 4.2 **[from the original's code]**. Numbering is redone for each reading on its own kept
  rows.
- **Instance groups:** the units grouped by instance label, the groups in order of the label's first appearance among
  the units (`docs/g3-interface.md:511`). No strata: each reading is resampled on its own.

### 6.2 Generator and seed parts (`docs/g3-interface.md:498-503`)

- **The generator** for a part list p_1 ... p_m:
  `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), ..., crc32(p_m)]))`, with crc32 =
  `zlib.crc32` of the part's text (`str` of the part) encoded as UTF-8.
- **Boot readings** (4.4, 4.5): parts = [`m4-decomp`, ARM, NPART, KPART, QUANTITY], **without** the `inference` prefix
  **[from the original's code; the parts rule itself is recorded in the original's `meta.json` `bootstrap.parts`]**:
  - ARM is the arm label of 4.2 as **one** part, slashes included (for example `F1/m2-f1-grid/K100/luna-flex`);
  - NPART is `n200`, `n2000`, `n20000` or `nall`; KPART is `K` plus the read K (`K10`, `K30`, `K100`, `K300`);
  - QUANTITY is the literal `A_K_SU`, `S_K_SU`, `O_K_common_SU`, `S_minus_A` or `adaptive_share`
    **[from the original's code: the texts]**.
- **Paired readings** (4.9): parts = [`inference`, `paired`, `A_K_SU`, `1.0`, `m4-tailoring`, AGENT, C5, NPART,
  KPART], where AGENT and C5 are the tailoring labels of 4.8 (one part each), and `1.0` is the text of the float
  coefficient 1.0 **[from the original's code; the rule is recorded in the original's `meta.json` `bootstrap.parts`]**.
- **The seed string,** recorded per reading, is `"/".join(["20261016", *parts])`. Because labels hold slashes, the
  string cannot be split back into parts: always build the generator from the part list.
- **Neither the namespace, nor the candidate set, nor the subset is a part** **[from the original's code]**. One fresh
  generator per reading; a reading's replicates do not depend on which other readings are computed or in what order.

### 6.3 Draws (`docs/g3-interface.md:505-515`)

For a reading with U units in I instance groups, the generator gives B replicates, in order b = 1 ... B:
1. if I = 1, the drawn groups are the one group; otherwise draw `G.integers(0, I, I)` and take the groups in that drawn
   order;
2. for each drawn group in turn, of size s, draw `G.integers(0, s, s)` (positions within the group, in the group's
   unit order) and add 1 to the multiplicity of each drawn unit;
3. replicate b's multiplicities form row b of W. Each kept row or pair takes its unit's multiplicity.

### 6.4 Replicates, intervals and the quantile convention

- **Means (4.4, 4.9):** replicate b = Σ_r w_b,r v_r / Σ_r w_b,r over the kept rows (or pairs). Undefined when
  Σ w = 0, which cannot happen under 6.3.
- **The share (4.5):** replicate b = Σ_r w_b,r num_r / Σ_r w_b,r den_r, undefined when Σ_r w_b,r den_r ≤ 0.
- **Interval:** an equal-tailed 95% percentile interval. With the level 0.95 as a double, q = (1 − 0.95) / 2, computed
  in double precision in that order of operations; the low end is the q-quantile, the high end the (1 − q)-quantile
  **[from the original's code: the order of operations]**.
- **The quantile** is numpy's default (linear) method on the sorted values (`docs/g3-interface.md:533-537`):
  h = (N − 1)q, i = ⌊h⌋, f = h − i, giving s_i + f(s_{i+1} − s_i), or s_i when f = 0 or the neighbours are equal.
  `numpy.quantile` with its default method may be used on finite values.
- **Undefined replicates:**
  - boot mean readings and the share: rule **"drop"** **[from the original's code]**: undefined replicates are left
    out, N is the number of defined ones, and their count is written (`undefined`; the C35.share_*_undef tokens).
    With no defined replicate there is no interval.
  - paired readings: rule **"against"** (`docs/g3-interface.md:529-537`) **[from the original's code]**: an undefined
    replicate is set to −∞ for the low end and +∞ for the high end, with N = B. None is expected.
- An infinite end is written as null. The interval is written only when 4.6's SE exists.

### 6.5 What resampling does not touch

The points (4.4, 4.5, 4.9) use no replicate. The C2 check (4.7) is loop-level (mean ± SE), with no bootstrap
(`results/decisions.md:10501`). The calibration ratios (4.10) are medians of stored per-edit summaries, with no
bootstrap.

### 6.6 Exact reproduction

The written scheme lets the writer reproduce the original's replicates exactly, given four things:
- the same rows with the same keys, so the same units in the same order. The order depends only on the sort key of
  4.2, not on the replay files' line order, so it holds when the replay program's lines carry the same loops,
  `instance_id`, `draw`, `n_val`, read K and null pattern as the original's (checked by the replay comparison);
- the parts of 6.2 and B;
- numpy's `Generator` integer stream (PCG64 via `default_rng`; the original ran numpy 2.5.3, recorded in its
  `meta.json` `packages`; the repository's `uv.lock` pins numpy);
- values equal to the original's within the replay comparison's E tolerance. The replay program's values may differ
  from the original's in the last bits (`docs/rederive/replay.md` open point 5). With the same multiplicities, the
  replicates then differ by rounding only, so an interval end can move only across a rounding boundary, which the E
  rule's note covers (`results/decisions.md:12103`).

So every B token is checked by rule E (`results/decisions.md:12104`). The program records in `meta.json`, for every
reading behind a token, its seed string, B, and the Python and numpy versions. If the replay comparison fails on any
of the fields of the first point for a replay, the intervals of the rows built from that replay fall to the B rule's
own-seed tolerance (each end within a tenth of the printed interval's width plus one printed unit; an undefined count
as a share of B within 4.5 × √(2p(1 − p)/B) plus one printed unit), with at least the original's B.

## 7. Not redone

The program starts from these stored or first-stage outputs:
- **The logged replay itself** (definition 8 per loop: O_K_common, S_K over the shadow sets with leave-set-out T, A_K,
  in SU): computed from raw by the replay program (`docs/rederive/replay.md` sections 4A-4K) and read here from
  `replay_loops.jsonl`. Not again here.
- **The replay's C2 check and paired calibration table** (`docs/rederive/replay.md` sections 4M-4N): read here from
  `replay_summary.json`. The C2 check is recomputed from the lines as a consistency check only (4.7); the per-edit
  calibration summaries are not recomputed.
- **Behind the replay program,** as its sheet says (`docs/rederive/replay.md` section 7): the loops themselves (LLM and
  control proposals, sandbox and host fits, the online acceptance path), the oracle's exact per-row T losses on private
  rows, the shadow sets' sampled labels and their per-row and per-set losses, V and V′ scoring, and σ0. Stored files:
  each loop's `spec.json`, `loop.json`, `proposals.jsonl` and attempts' `arrays.npz`.
- **C5's calibration run and its retune decision** (`PREREG.md:625-636`): text the tokens do not use; not redone.

## 8. The program's contract

- **Module:** `analysis/rederive/decomp.py`.
- **Command:**

  ```
  uv run python -m analysis.rederive.decomp --out DIR [--replay-out DIR_R]
      [--boot-replays NAME[,NAME...]] [--tailoring-replays NAME[,NAME...]] [--c2-replay NAME]
      [--replay-dir NAME=PATH ...] [--assume-namespace NS] [--B 2000] [--candidates valid]
  ```

  `--out` is required. The run refuses if DIR already holds any output named below. Defaults are those of section
  3.1. The official run uses the defaults. A try names its replays (section 2).
- **Outputs:**
  - `DIR/values.json`:
    `{"unit": "decomp", "values": {<token id>: <unrounded number or string>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears in exactly one of `values` and
    `not_computed`.
    - `pairs`, undefined counts and `C35.B` are integers; `C37.check_flag` is a string; everything else is a float.
    - The notes give, for every B token, its seed string and "seed scheme reproduced"; for each share token, the
      undefined count; for each C37.check token, whether the recomputation of 4.7 agrees; for each sd_ratio token, the
      selected entry's replay, setting, labels and `cells`.
    - Reasons for "not computed": "call <name> not run (replay <r> missing, incomplete or refused)", "row has no
      loops", "no point", "no interval (fewer than 2 units or replicates that do not vary)", "interval end infinite",
      "no matching entry", "<k> matching entries", "ratio undefined".
    - The program knows the token-to-row map from section 5 (hard-coded). It does not read
      `docs/rederive/tokens/decomp.json` (section 9).
  - Diagnostics for a miss investigator (the comparator does not read them):
    - `DIR/boot_rows.jsonl`: one line per boot group of subset "all" (arm label, n, read K), sorted by (arm label, n with
      the integers first and `all` last, K), with `loops`, `instances`, `cells`, the unit kind, the sorted
      `setting_id` and `variant_id` lists, and for each of `A_K_SU`, `S_K_SU`, `O_K_common_SU`, `S_minus_A` (K = 10
      and 30 only) and `adaptive_share`: `point`, `ci95` [low, high], `se`, `undefined`, the kept-row count, `units`,
      `seed_string`.
    - `DIR/tailoring_rows.jsonl`: one line per (setting, agent label, C5 label, n, read K) of subset "all", with the
      variants, `pairs`, `instances`, `cells`, `only_agent`, `only_c5`, and the difference's `point`, `ci95`, `se`,
      `seed_string`; and one line per unpaired variant.
    - `DIR/calibration.jsonl`: one line per `calibration_paired` entry read, with its selector fields, both medians of
      `sd_dV_over_sigma0` and `corr_v_parent`, both edit counts and the ratio.
  - `DIR/meta.json`:
    - `unit: "decomp"`; the git commit and dirty flag; the command; the start and end UTC; the CPU seconds;
    - the replay program's output folder, its `meta.json` sha256 and git commit;
    - per call: its replays, with each input file's path, sha256, line count and check against the replay program's
      meta; the original's pins of section 3.3 beside them; the number of loops, boot rows and tailoring rows;
    - the C2 check's selection count and recomputation agreement (4.7);
    - B, the base seed, the candidate set, and the seed string of every reading behind a token;
    - the `PREREG.md` sha256; the Python and numpy versions;
    - each output file's sha256.
- **Console:** it prints only counts (calls, replays, loops, rows, readings, tokens computed and not computed), paths
  and sha256s, never a value. A refusal is one stderr line `refused: <reason>`, naming no value, with exit code 2; a
  refused call's tokens are "not computed" and the other call still runs.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It opens no raw record: its only data are the replay program's
  outputs, read through code. By default it opens no committed `replay*`, summary or result file; only
  `--replay-dir` can point it at a committed replay copy (open point 6).
- **Libraries:** numpy and the standard library (`zlib`, `json`, `hashlib`, `math`). Nothing is imported from
  `analysis/` outside `analysis/rederive/`, and nothing from `gates/`, `controls/`, `anchor/`, `real/` or `tests/`.
- **Run time:** minutes on either machine.

## 9. Off limits for the writer

The writer may read: this sheet; `PREREG.md` and `PLAN.md`; `docs/` (with the seed scheme in `docs/g3-interface.md`
section 6, the replay's sheet `docs/rederive/replay.md` and `docs/m1-harness-design.md`), except the token file below;
`results/decisions.md` lines `:10498-10501`, `:10511`, `:10516`, `:10542-10548`, `:10709-10713` and `:12042-12130`
only; `harness/`, `bottomless/`, `instances/` and `harness/configs/`.

The writer may not open, as files or by import:
- **The producing script and its imports:** `analysis/m4_decomposition.py`; what it imports from `analysis/`:
  `analysis/inference.py`, `analysis/loop_replay.py`, `analysis/loop_summary.py`, `analysis/vprime_placebo.py`, and what
  those import from `analysis/` (`analysis/contention_rules.py`, `analysis/mixed_model.py`); the module that reuses its
  readings, `analysis/m4_sonnet_cells.py`; every other file under `analysis/` except `analysis/rederive/`. Also
  `controls/` (`analysis/loop_summary.py` imports from it), `gates/`, `anchor/` and `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_m4_decomposition.py`, `tests/test_inference.py`,
  `tests/test_loop_replay.py` and `tests/reference_replay.py` (this unit does not use the replay's reference).
- **The target result folders:**
  - `results/m4-decomp/` (the targets `m4-decomp-boot-20261129` and the candidate-set runs `m4-decomp-cands-20261129`,
    and the committed replay copies in `m4-decomp-20261129/`, which only the main session may point the program at,
    open point 6);
  - `results/m4-tailoring/`;
  - `results/m4-sonnet-cells/` (its `decomp` reading shares this unit's seed strings), `results/m4-climb/`,
    `results/m4-figures/` and `results/gate-figures/` (figure 2 is drawn from this unit's target);
  - `results/loops/` (every committed `replay*`, `loops.jsonl` and `summary.*`);
  - on the 285H, `results/raw/m4-decomp/`;
  - every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.
- **The token file** `docs/rederive/tokens/decomp.json`: some of its `note` fields quote printed numbers. Section 5
  carries every id and locator the writer needs (open point 1).
- **`results/decisions.md`** beyond the lines named above. Later entries quote readings of this unit.

## 10. Open points (for the main session)

1. **The token file's notes quote printed numbers** (the sd-ratio range wording and two formatting remarks). `docs/` is open to writers under the plan (`results/decisions.md:12088`), so this sheet closes the token
   file to the writer (section 9) and carries the whole token-to-row map itself. The main session may instead strip
   those notes before any writer starts.
2. **Dependence on the replay program.** Every value here comes from the replay program's output. Its comparison
   (`docs/rederive/replay.md` section 5D) must pass, for the six replays, on the line fields of section 3.2 (keys,
   `experiment`, `instance_id`, `draw`, `n_val`, `arm`, `K`, `proposer_label`, `proposer_kind`, `setting_id`,
   `variant_id`, and under `reads.valid` the K, incumbent and the three SU values) and on `replay_summary.json`'s
   `namespaces`, `c2_check` and `calibration_paired`, before this program's official run. A failure there is resolved
   first.
3. **Unique selections.** The C2 check entry (4.7) and each calibration entry (4.10) are selected by the original
   spec's where-conditions. The sheet requires exactly one match and otherwise writes "not computed". If the replay
   program writes more entries than the original (for example a second C2 group), the main session decides.
4. **`C35.B` is a setting.** Its value is the run's B, which the sheet states as the default (written without a
   thousands separator). If the leak scan flags the sheet's statements of B, it is the setting the task allows, not a
   result. The same may hold for integer tokens whose printed digits occur inside sha256 pins or line pointers; such
   hits are not values.
5. **No `--raw-root`.** The plan's command form names `--raw-root`. This unit opens no raw record, so it takes
   `--replay-out` instead; its raw root is the replay program's.
6. **An optional mid-chain check on the N100** (the main session decides; not part of the approved route). The
   committed copies `results/m4-decomp/m4-decomp-20261129/f1-controls/replay_loops.jsonl` and `.../glm/...` carry the
   original's line files byte for byte (sha256 `f0666adc...` and `dd469e63...`). Pointed at with
   `--replay-dir f1-controls=<that folder> --assume-namespace main --boot-replays f1-controls --tailoring-replays
   f1-controls`, the program computes every C34 token but the K = 300 ones, every C35 token, the C37 A_K tokens, the
   C37 check from the lines, and the F1 tailoring tokens (C36.d_*, global, local) from the original's own lines.
   The F1 tailoring rows draw only on the F1 setting's loops, so their values do not depend on the `f0f3` replay. This
   would separate a bootstrap miss from a replay miss early. The calibration ratios and C36.f3 still need the 285H.
   The plan's researcher choice was the full route, so this check could only sit beside the official run, never
   replace it.
7. **A test oracle for the program's format path** (the main session, not the writer): the original's
   `analysis.m4_decomposition boot` and `tailoring` can be run on the committed pilot replays
   (`results/loops/pilot-luna-20261010/`, `pilot-controls-20261010/`, `pilot-c2-20261014/`, `dryrun-20261006/`, which
   hold `replay.json` and `replay_loops.jsonl`) into a scratch folder, and compared row by row with this program's try
   on the replay program's pilot output. Pilot readings were all seen before PREREG (`PREREG.md:199`), so this reads
   nothing new. The rows would differ only if the replay program's pilot lines differ from the committed ones.
8. **numpy on the 285H.** Exact reproduction of the B tokens needs the same integer stream as numpy 2.5.3. If the
   285H's numpy differs, the program records it, and the B tokens are judged by the own-seed tolerance unless the
   replicates are shown to be identical.
9. **What is not covered.** The original's other quantities (`O_K_SU`, `Op_K_SU`, `Ap_K_SU`), its other subsets
   ("no truncated loops", "no truncated reads"), its other arm labels and pairings, its SEs, its corr_v_parent medians,
   `real_path_not_reproduced` and the unpaired list are no tokens and are not compared; the diagnostics files carry
   most of them for a miss investigator. R46's other candidate sets (`m4-decomp-cands-20261129`) are no tokens of this
   group.
10. **The `sonnet` group** reads the same post-processor's readings on other replays (`results/decisions.md:11664`).
    Its sheet may reuse this program's functions; since the seed parts carry no namespace or run name, its rows of an
    arm label shared with this unit draw the same streams.
