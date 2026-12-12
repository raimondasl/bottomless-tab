# Sheet `vprime`: the SCM and real-data V′ placebos

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/vprime.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field names,
paths, settings and file pins. Subsections of section 4 are referred to as "4.x".

## 1. What it re-derives

The V′ placebo of the paper's luna greedy arm (arm label `F1/D1/K100/luna-flex`), on SCM and on real data. Per loop,
O′_K is the optimism the loop would show on the second validation set V′, which never steers selection, so its
expectation is zero. Per V′ set (instance or dataset, draw, n) the arm has one value; per n the program gives the mean
over the arm's V′ sets, a two-stage bootstrap SE, a percentile 95% interval and the MDD at that SE. On real data it also
gives the reading pooled over n (one value per (dataset, draw) cell) with its SE, and the number of datasets that
reading covers. The original runs are `vprime-placebo-20261128` (SCM, `analysis/vprime_placebo.py`) and
`vprime-real-20261128` (real, `analysis/vprime_real.py`), both at commit `b6dfbfa357ee6670ae7d6eb3d84e10e1a970d6df`.

## 2. Where it runs

**Official run: the 285H, both halves.** This follows the plan's table (`results/decisions.md:12069`).
- *SCM (C07):* O′_K needs each loop's index-0 and incumbent `t_ll` arrays. The program takes O′_K from the shared replay
  unit's output for replay `f1-controls`, whose input runs' `arrays.npz` exist only on the 285H
  (`docs/rederive/replay.md` section 2).
- *Real (C08):* the program reads `t_ll` from `arrays.npz` of every `m3-real-greedy` loop. Those arrays exist only on
  the 285H. The N100 holds part of the run's loop folders and no arrays (`results/decisions.md:12044`).
- *Order on the 285H:* the loop reader (`docs/rederive/loops.md`) and the replay (`docs/rederive/replay.md`) run first,
  and their outputs pass their own comparisons. Only then does this program run.

**What the N100 holds for trying the program** (`ls results/raw/loops/`):
- *Run folders with loop records* (`<run>/loops/<loop_id>/`): `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`,
  `pilot-c2-20261014`, `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`,
  `pilot-luna-20261009`, `pilot-luna-20261010`, `shakedown-20261006`.
  - Not inputs: `diag-*`, `m2-strategy-tag*`, `m3-strategy-audit*` and `draws/`.
- *`m2-f1-grid` and `m3-real-greedy`:* each loop folder holds `spec.json`, `loop.json`, `proposals.jsonl` and
  `attempts/`. Each attempt folder holds `train.py` only, with no `arrays.npz`. `m3-real-greedy` holds only part of the
  run's configured loops.
- *Pilot loops with full attempts and `arrays.npz`* (each scored attempt's folder holds `arrays.npz` beside
  `train.py`): `pilot-luna-20261010`, `pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006` and
  `shakedown-20261006`. These are SCM loops in namespace `pilot` or older test namespaces. No real-data loop with arrays
  exists on the N100.

**What a try on the N100 can check:**
- *The C07 path, end to end, in trial mode* (`--trial-pilot`, section 8). Run the loop reader's and the replay's N100
  trials on the pilot runs first. The program then reads the replay output for `pilot-luna-20261010` and the loop
  reader's lines for that run, takes the luna arm in namespace `pilot`, and writes `trial_pilot.json`. The main
  session, not the writer, can compare it with the G1 record `results/vprime-placebo/vprime-placebo-g1-20261016`. That
  record was made by the same `analysis/vprime_placebo.py` (last changed at `b4ec9f6`) over `pilot-luna-20261010`,
  `pilot-controls-20261010` and `pilot-c2-20261014`; see open point 4.
- *The C08 path, up to the arrays.* On `m3-real-greedy` the program runs the selection, the identity and row checks
  (4.4-4.5) and the coverage count. It then finds the arrays missing and puts every C08 token in `not_computed`
  (section 8). The arithmetic of 4.4 (mean of the first M entries of `t_ll`) can be unit-tested on the pilot loops'
  arrays by calling the per-loop function with the real-data checks switched off in a test.

## 3. Inputs and formats

### 3.1 Command-line inputs (with defaults)

| Option | Default | What |
|---|---|---|
| `--out DIR` | required | output folder, normally `results/rederive/<run_id>/vprime` |
| `--loops-file` | `DIR/../loops/loops.jsonl` | the loop reader's output (`docs/rederive/loops.md` section 8) |
| `--replay-root` | `DIR/../replay` | the replay's output folder (`docs/rederive/replay.md` section 8); the program reads `<replay-root>/f1-controls/replay_loops.jsonl` |
| `--raw-root` | `results/raw/loops` | raw loop records (real path only) |
| `--committed-root` | `results/loops` | committed `partition.json` and `meta.json` (pins and the loop-id checks only) |
| `--exclude-loops` | `results/g3-runlist/g3-runlist-20261127/vprime_real_exclusions.txt` | the real path's exclusion list |
| `--trial-pilot` | off | N100 trial mode (section 8) |

### 3.2 The loop reader's `loops.jsonl` (first stage; one JSON object per started loop)

Key: (`run_id`, `loop_id`). Fields used (meanings in `docs/rederive/loops.md` sections 4.3-4.8):
- *Identity:* `run_id`, `loop_id`, `namespace` (string), `instance_id` (string), `draw` (int), `n_val` (int, n),
  `arm` (string), `disclosure` (string), `K` (int, the loop's own budget), `proposer_label` (string).
- *State and settings:* `done` (bool), `truncated` (bool), `shadow_R` (int), `prefix_rows` (int), `full_scoring`
  (string), `machine` (string), `science_hash` (string or null).
- *σ0:* `sigma0_ll` (float, nats per row; null when unknown).
- *The reads:* `reads[]`, each with `K` (the read point), `K_read`, `truncated` (bool) and `incumbent` (int attempt
  index, or null). The read at the loop's own K is the entry whose `K` equals the line's `K`.

### 3.3 The replay's `replay_loops.jsonl` for replay `f1-controls` (first stage; one JSON object per replayed loop)

Key: (`run_id`, `loop_id`). The replay's runs are `m2-f1-grid`, `m2-controls` and `m2-c5-mixes`
(`docs/rederive/replay.md` 3B). Fields used (meanings in that sheet's 4B, 4I-4K):
- *Identity, for the join check:* `run_id`, `loop_id`, `instance_id`, `draw`, `n_val`, `arm`, `K`, `proposer_label`.
- `su` (float): σ0 / √n for the loop.
- `reads.valid[]`, the main candidate set's reads. In the entry whose `K` equals the line's `K`, the program uses
  `incumbent` (int or null), `K_read`, `truncated` (bool), `Op_K` (nats) and `Op_K_SU` (SU).

### 3.4 Raw records (real path only; per loop, under `<raw-root>/m3-real-greedy/loops/<loop_id>/`)

The format is the design's (`docs/m1-harness-design.md` §5.7-5.8; `harness/records.py`). See also
`docs/rederive/replay.md` 3D.
- **`proposals.jsonl`**: one record per committed attempt, sorted by `a` (0, 1, 2, ... with no gaps). Index 0 is the
  starter. Fields used:
  - `a` (int, attempt index);
  - `V2_ll` (float, mean sampled log-loss on the n V′ rows, nats per row; may be null);
  - `T_ll` (float, mean log-loss on the `T_rows` test-pool rows scored);
  - `T_rows` (int; index 0's equals the whole test pool);
  - `arrays_path` (string, relative to the loop folder, for example `attempts/a0003/arrays.npz`; null or empty when no
    scores were kept).

  Read an absent key as null. A last line without a final newline is a torn write and is ignored. A damaged complete
  line stops the run.
- **`attempts/a<4 digits>/arrays.npz`** (uncompressed npz, read with pickling off): only the member `t_ll` is needed,
  float32, one entry per test-pool row scored, in pool order.

The read at K and the identity come from the loop reader's line (3.2), not from `spec.json` or `loop.json`.

### 3.5 Committed files (pins and loop-id checks)

The original runs' `meta.json` (`inputs`) recorded these sha256s. The program hashes each file, records expected, found
and match in its `meta.json`, and prints the number of mismatches. A mismatch does not stop the run.

| Run | `partition.json` | `meta.json` |
|---|---|---|
| `m2-f1-grid` | `55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79` | `5d608700b5c0160fc5d43aab172c5fbddde5a9eb42f8fbf9056e5bc39bd41037` |
| `m2-controls` | `e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f` | `9a30a6c8f64a99e4c7e5e98c20a95903f189a738883759c49852336a4f135af8` |
| `m2-controls-c3r-2k-20k` | `9d715d92a5fb6b0b3249babb3bfa623d8f20a94b0da8053953d4d7e4a39a888f` | `24ebc552deafa5239ec861105050e182ff4c27ad06e26b09127ab80cac6cdbbf` |
| `m2-f0f3` | `252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23` | `2cf7ff063c25a815e4ef804953d55978fa43f1cf6c435b52521e6ed83383a147` |
| `m2-f0f3-d89` | `65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c` | `dc2ea84a7ef11665f7bc164d41d51cac234f217468e05adbb07bd22af64b8257` |
| `m2-k300` | `fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73` | `03a53eced60a81d04357b43b1ca131b59ff936cb2fa7af4c57acc83e70cf8683` |
| `m2-d2` | `d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8` | `e7d3970572b85617780a007d20cb4e2e6096fb2ba1349c3499ce6dd80ac7ee24` |
| `m2-c5-f0f3` | `9ac8a69dc9628af130f7b4602ea0f130c57699ce2da2969c07a587fcadc84184` | `60236491732bb249c8621233b3f256a6e62218de745b1098aebdc6fea0ce10b8` |
| `m2-c5-mixes` | `a3ef2de7a00a5fe442311e9211e8c2c024a42e0b36b3c48011cdfea93f9d4b77` | `87c75c4497194fae0371fe588b73ace411d8f91427e473401de7ff1c7c4780ab` |
| `m3-second-proposer` | `84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3` | `8fa6cc3990e6ea2af8a423479182c0467a0dc4aafee4c87d61a10d086216f923` |
| `m3-real-greedy` | `49349b10750af44fcca9c2837e0d1416f4ce7d1176a6ccd5f333c1dff1a927cf` | `d24a48415547fe6513cb43a4860838547795ea659296310abde5a0726f47dcf7` |

The first ten are the SCM original's input runs (`results/decisions.md:9456`), the last is the real original's
(`:9457`). Further pins:
- The real exclusion list `results/g3-runlist/g3-runlist-20261127/vprime_real_exclusions.txt`:
  `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`. That is the sha256 of an empty file. No rerun
  replaced a loop (`results/decisions.md:8623-8626`).
- `results/loops/m3-real-online/partition.json`: `340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e`
  (current hash). It is read only for the check in 4.5.
- *Science hash (a check only):* the real original recorded one science hash for the arm,
  `ed252fc7bc96fde6f2774e7bc0d388b8dc78d5a698edc558711cb61a997fdb53`. The program lists the distinct `science_hash`
  values of the real loops it reads in its `meta.json`.

`partition.json`'s key `loops` is the ordered list of the run's configured loop ids. A loop id is
`<namespace>-<instance_id>-d<draw>-n<n_val>-<arm>-<disclosure>-K<K>-<proposer label>` (`harness/config.py:350-353`).
So the ids of the luna greedy arm end in `-F1-D1-K100-luna-flex`. A gated arm's ids end in
`-F1-fresh-seed-D1-K100-luna-flex` or `-F1-train-cv-D1-K100-luna-flex`, and do not match.

### 3.6 How records link

- A loop is (run id, loop id). That pair joins the loop reader's line, the replay's line and the raw loop folder.
- A record's arrays are at `<loop folder>/<arrays_path>`. The incumbent's record is the one whose `a` equals the read's
  `incumbent`.
- A V′ set is (namespace, instance_id, draw, n_val) (4.6). A real pooled cell is (namespace, instance_id, draw) (4.8).

## 4. Definitions

**Approved texts:**
- `PREREG.md`:
  - §4.1-4.2, the SU unit and σ0 (`:205-222`);
  - §5.11, the real design (`:662-676`);
  - §6.2: definition 8 and the placebo's meaning (`:725-730`), the common T row set (`:735`), the "≈ 0" flag (`:736`),
    and the placebo per V′ set "as coded" (`:737-746`);
  - §9.4, truncated loops (`:1198-1201`);
  - amendment 38, the real-data estimator (`:1739-1748`).
- `docs/prereg-freeze-list.md` rows 37, 38 and 78 (lines 123, 124 and 176).
- `docs/m1-harness-design.md` `:147` (the replay and the V′ placebo along the real path) and `:586-605` (the common
  T row set, which "applies to the V′ placebo").
- `docs/g3-interface.md` §6.1-6.4 (`:494-540`): the generator, the two-stage multiplicities, units and the quantile
  rule.
- `results/decisions.md`:
  - `:2183`, G1 decision 4;
  - `:6890`, E2: the real-data placebo is kept;
  - `:8623-8626`, the empty exclusion list;
  - `:9456-9457`, the two original commands and their input runs;
  - `:12042-12130`, this plan.

Choices that only the original's code settles are marked **[from the original's code]**.

### 4.1 Units and symbols

- n is the loop's `n_val`, and K the loop's own budget (`K`; the luna arm's is one hundred).
- **su** = σ0 / √n, the loop's standard-error unit, with σ0 = `sigma0_ll`, the oracle's (SCM) or the whole test pool's
  (real) per-row log-loss SD of the draw's starter (`PREREG.md:207`, `:1740`). Every value below is in SU unless
  stated.
- For a candidate c (an attempt's model): **V′(c)** = its record's `V2_ll`. **T(c)** = its mean log-loss on the loop's
  common rows: the mean of the first M entries of its `t_ll`, as float64 (M in 4.2 and 4.4).
- **e_V′(c)** = V′(c) − T(c). **O′_K** = e_V′(c_0) − e_V′(c_K), where c_0 is index 0 and c_K the incumbent of the
  read at the loop's own K along its real (logged) path (`PREREG.md:730`, `:740`, `:1740`). **O′_K in SU** =
  O′_K / su.

### 4.2 One SCM loop's O′_K (from the replay's output)

- The replay unit computes exactly 4.1's O′_K as `Op_K`, and `Op_K_SU` = `Op_K` / `su`, at every read point and for
  every candidate set (`docs/rederive/replay.md` 4J). Its T(c) is on the common rows: M = index 0's `T_rows` when
  `full_scoring` is `"all"`, else max(`prefix_rows`, `shadow_R` × n) (replay sheet 4B; `PREREG.md:735`; design
  `:601`). Its incumbent at K is the logged path's (replay sheet 4I, the same rule as `PREREG.md:714`, `:1198-1201`).
- The loop's value is `Op_K_SU` of the `reads.valid` entry whose `K` equals the loop's `K`. The candidate set does not
  change O′_K: it reads only c_0 and the logged incumbent. "valid" is the set the original's consistency check names
  **[from the original's code]**.
- *A loop with no value* (left out and listed with its reason, as the original does **[from the original's code]**):
  - no `reads.valid` entry at K: "no read at K";
  - the entry's `incumbent` is null (a truncated loop under the `exclude` rule): "no read at K";
  - `Op_K_SU` is null: "no value".
- *Truncated loops* stay in with their carried-forward read (`PREREG.md:1199`, `carry_forward`). The tokens are the
  readings on all loops, not the "without truncated loops" readings.
- The original computed T(c) as a numpy float64 mean, and the replay's reference with an exact sum. The two agree far
  inside the E tolerance (replay sheet 4D).

### 4.3 Which SCM loops

- *Candidates:* the loop reader's lines with `run_id` `m2-f1-grid`, `done` true, `arm` `"F1"`, `disclosure` `"D1"`,
  `K` one hundred and `proposer_label` `"luna-flex"`.
- *Namespace:* every candidate's `namespace` must be `"main"`; refuse otherwise (`"pilot"` in trial mode).
- *Real-data loops:* a candidate whose `shadow_R` is below one is left out ("no shadow sets"). On real data the real
  path applies.
- *σ0:* a candidate whose `sigma0_ll` is null, not finite or not positive is left out ("no sigma0").
- *Only `m2-f1-grid`:* the original read ten runs (3.5) and grouped every loop by arm label (4.6). The luna arm's
  readings use only its own V′ sets (4.7), so only the luna arm's loops matter. The program checks this from the ten
  `partition.json` files: no run other than `m2-f1-grid` lists a loop id ending in `-F1-D1-K100-luna-flex`. If one
  does, refuse with a message naming the run, because its replay output would be needed too.
- *The join:* each candidate must have exactly one line in the `f1-controls` replay output. Its identity fields
  (`instance_id`, `draw`, `n_val`, `arm`, `K`, `proposer_label`) must equal the loop reader's. A missing line or a
  mismatch puts every C07 token in `not_computed`, with the count. The replay's own `su` is used.

### 4.4 One real loop's O′_K (from raw; `PREREG.md:1740`, `:1743`)

For a loop of 4.5, with record 0 = index 0 and n = `n_val`:
- **pool** = record 0's `T_rows`.
- **M**, the common row count = pool when `full_scoring` is `"all"`, else max(`prefix_rows`, `shadow_R` × n), which is
  `prefix_rows` since `shadow_R` is zero (`PREREG.md:1740`; the same rule as 4.2).
- **Row checks.** Refuse, naming the loop, when any of these fails (`PREREG.md:1743`):
  - `shadow_R` is zero;
  - `prefix_rows` equals min(pool, max(200,000, 30 × n)) (§5.11's prefix, `PREREG.md:675`);
  - M ≤ pool, and M < pool when `full_scoring` is not `"all"`;
  - M is at least 35,000 (the pool's floor).

  These checks run on every done F1 loop that is not excluded, before σ0 and the read are looked at
  **[from the original's code]**.
- **The read:** the loop reader's read entry at the loop's K. Left out ("no read at K") when there is no such entry, or
  its `incumbent` is null. Left out ("no sigma0") when `sigma0_ll` is null, not finite or not positive. Left out
  ("index 0 has no V′ or T") when record 0's `V2_ll` or `T_ll` is null. Refuse when the incumbent's record has a null
  `V2_ll` **[from the original's code]**.
- **T_0** = the mean, as float64, of the first M entries of record 0's `t_ll`. **T_K** = the same for the incumbent's
  record, or T_0 when the incumbent is index 0. Refuse when a needed record has no `arrays_path`, when its file cannot
  be read, or when its `t_ll` has fewer than M entries.
- **O′_K** = (V2_0 − T_0) − (V2_K − T_K), with V2_0 and V2_K the two records' `V2_ll`. **O′_K in SU** = O′_K / su,
  su = `sigma0_ll` / √n.
- The per-loop file also gets **n_over_M** = n / M (a check field; no token).

### 4.5 Which real loops (`PREREG.md:1741-1742`)

- *Input run:* `m3-real-greedy` only. Amendment 38's "every M3 run in namespace `real` that holds arm-F1 loops" is that
  run alone: `m3-real-online` holds the gated arms only (`results/decisions.md:9457`). The program checks this from
  `results/loops/m3-real-online/partition.json`: no loop id there ends in `-F1-D1-K100-luna-flex`. If one does, put
  every C08 token in `not_computed` with the reason.
- *The loops:* the loop reader's lines with `run_id` `m3-real-greedy`, in that file's order.
  - **Namespace:** every such line's `namespace` must be `"real"` (`harness/config.py:170`'s `REAL_NAMESPACES`); refuse
    otherwise.
  - **Exclusions:** read the exclusion list as one `run_id/loop_id` per line. Text after `#` is a comment. Blank lines
    are skipped. A line with other than exactly one `/` is refused. A listed loop that is not among the run's started
    loops is refused. A listed loop is left out ("on the exclusion list") **[from the original's code: the format]**.
    The pinned list is empty.
  - **State and arm:** a loop that is not `done` is left out ("not done"). A loop whose `arm` is not exactly `"F1"` is
    left out.
- *One loop per set:* two loops of one arm label (4.6) on one V′ set are refused (`PREREG.md:1742`).
- *Coverage (a note, not a refusal):* count the arm's V′ sets per (dataset, n) against the design. The design is
  PREREG §5.11's primary datasets (`PREREG.md:664`, by their lowercase ids), draws 0 to 9, and n in {200, 2,000}. List
  every design cell with no set in `notes`. The tokens are computed regardless, as the original does.

### 4.6 The V′ set, the arm label and the per-set value (`PREREG.md:738`, `:740`, `:1742`)

- **Arm label** = `arm`, `disclosure`, `K<K>` and `proposer_label`, joined by `/`. For the luna greedy arm it is
  `F1/D1/K100/luna-flex` **[from the original's code: the label's form]**.
- **V′ set** = (namespace, instance_id, draw, n). On real data the instance is the dataset.
- **Per-set value** of the arm = the arithmetic mean of O′_K in SU over the arm's loops on that set (`PREREG.md:740`:
  "an arm's value on a V′ set is the mean of its loops there, and a set counts once"). On real data there is one loop
  per set (4.5). In the luna SCM arm one is expected; average if there are more.
- **Set order** (used by the bootstrap) **[from the original's code]**: sort the arm's sets at n by namespace (as
  text), then instance_id (as text), then draw (as an integer).

### 4.7 The per-n reading: mean, SE, interval, MDD here (`PREREG.md:741-744`, `:1744`)

For the arm at one n, with v_1 … v_U its per-set values in 4.6's set order and u_1 … u_U their instance ids:
- **mean** = the arithmetic mean of v_1 … v_U.
- **Replicates:** W = the (B, U) multiplicity matrix of section 6, B = 2,000. The seed parts are
  (`"vprime-placebo"`, `"n<n>"`) on SCM and (`"vprime-real"`, `"n<n>"`) on real data. Replicate b = Σ_j W[b, j] v_j /
  Σ_j W[b, j], undefined (NaN) when that sum is zero.
- **Which draw** **[from the original's code]**: an arm that covers every V′ set present at n uses the draw over every
  set. Otherwise it uses its own draw, from the same stream, over its own sets. In both cases the instance list is the
  arm's own sets' instances in 4.6's order, so the replicates depend only on the arm's own sets. The writer needs no
  other arm.
- **SE** = the sample SD, ddof one, of the defined (non-NaN) replicates **[from the original's code: ddof; dropping
  undefined replicates]** (`PREREG.md:742`: "SE is the replicates' SD"). There is **no SE** **[from the original's
  code]** when:
  - U is below two (`PREREG.md:742`);
  - fewer than two replicates are defined;
  - the SD is at most 1e-12 × max(1, max_j |v_j|), so the replicates do not vary.
- **ci95** = [lo, hi]: the 0.025- and 0.975-quantiles of the defined replicates, by numpy's default linear rule
  (`docs/g3-interface.md` §6.4, `:533-536`). Undefined replicates are dropped, not counted against the claim (the
  original's "drop" rule for descriptive readings) **[from the original's code]**. With no SE there is no interval
  **[from the original's code]**.
- **mdd_here** = (z_0.975 + z_0.80) × SE (`PREREG.md:744`, `:1744`: "2.80 × SE", two-sided 5%, 80% power). The
  constants are the original's own, z_0.975 = 1.959963984540054 and z_0.80 = 0.8416212335729143, summed
  **[from the original's code: the constants as written]**. With no SE there is no MDD.
- Nothing is rounded before these values are written **[from the original's code]**.

### 4.8 The real reading pooled over n, and its dataset count (`PREREG.md:1747`)

- **Cells:** the arm's (namespace, instance_id, draw) cells that have at least one V′ set at any n. They are sorted by
  namespace (as text), instance_id (as text), then draw (as an integer) **[from the original's code]**.
- **Cell value** = the arithmetic mean of the cell's per-set values (4.6) over the n the cell has.
- **pool mean** = the arithmetic mean of the cell values.
- **pool SE:** as 4.7's SE, with the cells as units (their instance ids in the cell order), B = 2,000, seed parts
  (`"vprime-real"`, `"pooled"`), and the same no-SE rules (scale: max |cell value|).
- **datasets** = the number of distinct instance_id values among the cells.

### 4.9 Not computed here (no token reads them)

x′ and the reading adjusted for it, the per-dataset means, the one-stage SE, the MDD at the design size, the flag z, the
"without truncated loops" readings, C2's A per V′ set and every arm other than the luna greedy arm.

## 5. Tokens

Every id of `docs/rederive/tokens/vprime.json` appears once. "SCM" values come from 4.2-4.3, "real" from 4.4-4.5, all
through 4.6. The source files are `results/vprime-placebo/vprime-placebo-20261128/summary.json` (C07) and
`results/vprime-real/vprime-real-20261128/summary.json` (C08); the writer does not open them.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C07.e_200` | SCM placebo of `F1/D1/K100/luna-flex` at n = 200: mean over its V′ sets (SU) | 4.7 mean | signed:2 | E | |
| `C07.e_200_se` | its two-stage bootstrap SE (SU) | 4.7 SE; parts (`vprime-placebo`, `n200`) | fixed:2 | B | rule E if the replicates are reproduced (section 6); open point 1 |
| `C07.e_200_lo` | lower end of its percentile 95% interval (SU) | 4.7 ci95, first end | signed:2 | B | 0.025-quantile |
| `C07.e_200_hi` | upper end of that interval (SU) | 4.7 ci95, second end | signed:2 | B | 0.975-quantile |
| `C07.mdd_200` | MDD at the bootstrap SE (SU) | 4.7 mdd_here | fixed:2 | B | a fixed multiple of the SE at the same n; open point 1 |
| `C07.e_2000` | the same arm's SCM placebo at n = 2,000: mean (SU) | 4.7 mean | signed:2 | E | |
| `C07.e_2000_se` | its bootstrap SE | 4.7 SE; parts (`vprime-placebo`, `n2000`) | fixed:2 | B | as the n = 200 SE |
| `C07.e_2000_lo` | lower interval end | 4.7 ci95 | signed:2 | B | |
| `C07.e_2000_hi` | upper interval end | 4.7 ci95 | signed:2 | B | |
| `C07.mdd_2000` | MDD here | 4.7 mdd_here | fixed:2 | B | |
| `C07.e_20000` | the same arm's SCM placebo at n = 20,000: mean (SU) | 4.7 mean | signed:2 | E | |
| `C07.e_20000_se` | its bootstrap SE | 4.7 SE; parts (`vprime-placebo`, `n20000`) | fixed:2 | B | |
| `C07.e_20000_lo` | lower interval end | 4.7 ci95 | signed:2 | B | |
| `C07.e_20000_hi` | upper interval end | 4.7 ci95 | signed:2 | B | |
| `C07.mdd_20000` | MDD here | 4.7 mdd_here | fixed:2 | B | |
| `C08.e_200` | real-data placebo of `F1/D1/K100/luna-flex` at n = 200: mean over its V′ sets (SU) | 4.7 mean on real units | signed:2 | E | |
| `C08.e_200_se` | its two-stage bootstrap SE (datasets, then V′ sets) | 4.7 SE; parts (`vprime-real`, `n200`) | fixed:2 | B | |
| `C08.e_200_lo` | lower interval end | 4.7 ci95 | signed:2 | B | |
| `C08.e_200_hi` | upper interval end | 4.7 ci95 | signed:2 | B | |
| `C08.mdd_200` | MDD here | 4.7 mdd_here | fixed:2 | B | |
| `C08.e_2000` | real-data placebo at n = 2,000: mean (SU) | 4.7 mean on real units | signed:2 | E | |
| `C08.e_2000_se` | its bootstrap SE | 4.7 SE; parts (`vprime-real`, `n2000`) | fixed:2 | B | |
| `C08.e_2000_lo` | lower interval end | 4.7 ci95 | signed:2 | B | |
| `C08.e_2000_hi` | upper interval end | 4.7 ci95 | signed:2 | B | |
| `C08.mdd_2000` | MDD here | 4.7 mdd_here | fixed:2 | B | |
| `C08.pool` | real-data placebo pooled over n: mean over (dataset, draw) cells (SU) | 4.8 pool mean | signed:2 | E | |
| `C08.pool_se` | its two-stage bootstrap SE (datasets, then cells) | 4.8 pool SE; parts (`vprime-real`, `pooled`) | fixed:2 | B | |
| `C08.datasets` | number of datasets the pooled reading covers | 4.8 datasets | int | E | a count from the data, not the design |

## 6. Resampling and seeds

- **Unit and strata.** Per n, the unit is the arm's V′ set (4.6). For the pooled real reading, it is the (dataset,
  draw) cell (4.8). The bootstrap has two stages: instances (SCM) or datasets (real) with replacement, then units with
  replacement within each drawn instance (`PREREG.md:738`, `:741`, `:1744`, `:1747`).
- **B** = 2,000 (`PREREG.md:741`, `:1744`; freeze-list row 37).
- **The generator** (`docs/g3-interface.md` §6.1): for parts p_1, p_2, numpy's
  `default_rng(SeedSequence([20261016, crc32(p_1 as UTF-8), crc32(p_2 as UTF-8)]))`, with crc32 being `zlib.crc32`. These
  streams take **no** `"inference"` prefix. The parts and seed strings are:

  | Reading | Parts after 20261016 | Seed string |
  |---|---|---|
  | SCM, n | `vprime-placebo`, `n<n>` | `20261016/vprime-placebo/n<n>` |
  | real, n | `vprime-real`, `n<n>` | `20261016/vprime-real/n<n>` |
  | real, pooled | `vprime-real`, `pooled` | `20261016/vprime-real/pooled` |

  These seed strings are recorded in the originals' `meta.json` (`bootstrap.seed_strings`, `pooled_seed_string`) and in
  `PREREG.md:741`, `:1744` and `:1747`.
- **The multiplicities** (`docs/g3-interface.md` §6.2). Take the units in 4.6's or 4.8's order. Group the unit indices
  by instance id, the groups in order of first appearance (which is sorted order here). Then for each of the B
  replicates, in turn:
  - when there is more than one group, draw `integers(0, I, I)` (I groups) and take the groups in that drawn order;
    with one group, take it as it is;
  - for each taken group of size s, draw `integers(0, s, s)` and add one to each drawn unit's multiplicity.

  Row b of W holds replicate b's multiplicities.
- **Interval and quantile:** 4.7's percentile interval, numpy's default linear quantile of the defined replicates.
- **Undefined replicates:** a replicate whose weights sum to zero is NaN. It is dropped from the SD and the quantiles,
  and the drop is counted **[from the original's code]**. Every replicate draws at least one unit, so none occurs here.
- **Exact reproduction:** the scheme as written lets the writer reproduce the original's replicates exactly. This needs
  the same units in the same order, the same generator and draw order, and the repository's locked numpy (the
  originals ran Python 3.12.15 and numpy 2.5.3). The weighted means may differ from the original's matrix product in the
  last bits only, far inside the E tolerance. The B-class tokens are then judged by rule E.

## 7. Not redone

The program starts from the stored outputs of these steps:
- **The loops themselves:** the LLM calls, the sandbox and host fits and predictions, and the logged acceptance path
  (`accepted`, `incumbent_after`). Stored file: `proposals.jsonl`, read through the loop reader's reads (3.2).
- **The oracle's scoring of private rows (SCM) and the host's scoring of the test pool (real):** each attempt's per-row
  `t_ll` and the means `T_ll`, `T_rows`. Stored files: `arrays.npz` and `proposals.jsonl`.
- **V′ scoring:** each attempt's `V2_ll`. Stored file: `proposals.jsonl`.
- **σ0:** the oracle (SCM) or the host (real) on the draw's starter. Stored file: `loop.json` (`sigma0_ll`), through the
  loop reader and the replay's `su`.
- **The real draws:** the random split of rows into training, V, V′ and the test pool (`real/draws.py`). It is fixed in
  the stored scores.
- **The SCM O′_K arithmetic:** done once, by the replay unit (`docs/rederive/replay.md`, from `tests/reference_replay.py`).
  This program reads its `Op_K_SU`.
- **The original's two consistency checks**, which only refuse or compare and feed no token:
  - starter loops sharing a V′ set must agree on V′_0 and T_0 within 1e-6 SU;
  - O′_K is compared with a committed `replay_loops.jsonl`. None existed for the original's input runs.

## 8. The program's contract

- **Module:** `analysis/rederive/vprime.py`.
- **Command:** `uv run python -m analysis.rederive.vprime --out DIR [--loops-file FILE] [--replay-root DIR2]
  [--raw-root results/raw/loops] [--committed-root results/loops]
  [--exclude-loops results/g3-runlist/g3-runlist-20261127/vprime_real_exclusions.txt] [--trial-pilot]`
  (defaults in 3.1). It refuses if DIR already holds `values.json`.
- **`DIR/values.json`:** `{"unit": "vprime", "values": {<token id>: <unrounded number or integer>}, "notes":
  {<token id>: <text>}, "not_computed": {<token id>: <reason>}}`. Every one of the 28 token ids appears in `values` or
  in `not_computed`.
  - A value with no SE (4.7) goes to `not_computed` with the reason.
  - If the C07 inputs are incomplete (a missing replay output, a missing or mismatched join, 4.3), all C07 tokens go to
    `not_computed`. Likewise all C08 tokens, if any selected real loop's arrays are missing or unreadable, or 4.5's
    `m3-real-online` check fails. The program never computes a reading on a subset of its loops.
  - Notes give, per reading: the number of units, loops, instances and truncated reads; the loops left out with their
    reasons; and (real) the design cells with no set.
- **`DIR/loops.jsonl`:** one compact JSON object per loop used, followed by an LF. SCM lines first, in the loop reader's
  order, then the real lines.
  - *Fields:* `run_id`, `loop_id`, `namespace`, `instance_id`, `draw`, `n_val`, `arm`, `disclosure`, `loop_K` (the
    loop's K), `proposer_label`, `su`, `K_read`, `truncated`, `incumbent` and `Op_SU` (O′_K in SU).
  - *Real lines also have:* `pool_rows`, `M_common`, `n_over_M`, `T0_common`, `TK_common`, `V2_0`, `V2_K` and `Op` (O′_K
    in nats).
  - These names match the original's own `loops.jsonl` in the two target folders. The main session may compare them by
    (`run_id`, `loop_id`) by the E rule. The writer never opens those files.
- **`DIR/trial_pilot.json`** (only with `--trial-pilot`):
  - *Inputs:* the loop reader's lines of `pilot-luna-20261010` and `<replay-root>/pilot-luna-20261010/replay_loops.jsonl`.
  - *Selection:* 4.3's rules with namespace `"pilot"`. The partition check covers `pilot-luna-20261010`,
    `pilot-controls-20261010` and `pilot-c2-20261014`.
  - *Output:* `{"by_n": {"<n>": {"sets", "instances", "loops", "mean", "se", "ci95": [lo, hi], "mdd_here"}}}`, by 4.7
    with the SCM seed parts. In trial mode, `values.json` lists every token under `not_computed` ("trial mode").
- **`DIR/meta.json`:**
  - `unit: "vprime"`;
  - the git commit and dirty flag; the command; the start and end UTC; the CPU seconds (process time); the Python and
    numpy versions;
  - `inputs`: path and sha256 of the loops file, each replay output read, the exclusion list, and every raw
    `proposals.jsonl` and `arrays.npz` read; and 3.5's pin check (expected, found, match);
  - the distinct real `science_hash` values;
  - the counts of loops selected, used and left out per path;
  - the sha256 of each output file.
- **Console:** only counts, paths and sha256s, never a value from a record or an output.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to one before numpy loads. It reads raw records only through code.
- **Libraries:** numpy and the standard library. It does not import `harness.rules` (the original's read rule) or
  `harness.realdata` (which imports `real/`). This sheet gives every constant it needs: 200,000, 30, 35,000, the real
  namespace `"real"` and the two z constants.
- **Runtime:** the C07 path reads two JSONL files. The C08 path opens two `t_ll` arrays per real loop. Both take
  minutes at most.

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts:** `analysis/vprime_placebo.py` and `analysis/vprime_real.py`.
- **What they import from `analysis/`:** `analysis/g1_power.py`, `analysis/inference.py`, `analysis/loop_replay.py` and
  `analysis/loop_summary.py` (with its import `analysis/contention_rules.py`).
- **Every other file under `analysis/`** except `analysis/rederive/`.
- `gates/`, `controls/`, `anchor/` and `real/` (the real original imports `real/draws.py`).
- **Tests:** all of `tests/`, among them `tests/test_vprime_placebo.py` and `tests/test_vprime_real.py`. This unit does
  not use `tests/reference_replay.py` directly: it reads the replay unit's output.
- **The target result folders:**
  - all of `results/vprime-placebo/` (both run folders, the G1 record included) and `results/vprime-real/`;
  - in `results/loops/<run>/`, every file except `partition.json` and `meta.json` (hashed for 3.5 and, for
    `partition.json`, read for the loop-id checks);
  - in `results/g3-runlist/`, everything except the one exclusion file of 3.1;
  - every other group's result folder.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.

The writer may read this sheet, `PREREG.md`, `PLAN.md`, `docs/` (notably `docs/rederive/loops.md`,
`docs/rederive/replay.md` and `docs/g3-interface.md` section 6), `harness/`, `bottomless/`, `instances/`,
`harness/configs/`, and the decisions lines named in section 4.

## 10. Open points (for the main session)

1. **SE and MDD under the B fallback.** The plan's B rule gives fallback tolerances for interval ends and replicate
   shares only (`results/decisions.md:12104-12107`). The SE tokens and the MDD tokens (a fixed multiple of the SE) are
   neither. If the program reproduces the replicates exactly (section 6), rule E applies and nothing is open. If it
   cannot, a tolerance for SE and MDD must be fixed before the comparison, never after a miss.
2. **The SCM O′_K comes from the replay unit.** C07 depends on `docs/rederive/replay.md`'s `Op_K_SU` having passed that
   unit's comparison for replay `f1-controls`. If the main session wants this unit independent of the replay, the
   program can compute 4.1's O′_K itself from the two `t_ll` arrays per loop. That needs M = 4.2's common rows,
   `V2_ll` from `proposals.jsonl` and `su` = `sigma0_ll` / √n, exactly as 4.4 does with the SCM M rule. It changes no
   definition.
3. **Inputs narrower than the original's.** The SCM original read ten runs. This sheet reads only `m2-f1-grid` (the
   partition check of 4.3 guards it), relying on 4.7's "which draw" rule. That rule is read from the original's code;
   the approved text (`PREREG.md:741`, freeze-list row 78) says only "per arm and n". The main session may run the
   comparison as a check of that reading.
4. **The N100 trial's comparison target.** `results/vprime-placebo/vprime-placebo-g1-20261016` was made at `b4ec9f6`.
   That is the last commit to touch `analysis/vprime_placebo.py`, but `analysis/inference.py` and `harness/rules.py`
   changed between it and the target commit `b6dfbfa`. Whether that record is a fair target for `trial_pilot.json` (its
   `by_n.<n>.arms["F1/D1/K100/luna-flex"]` fields `mean`, `se`, `ci95`, `mdd_here`) is the main session's call. The
   replay sheet's open point 4 (older pilot targets) applies too.
5. **The C08 path cannot run end to end on the N100** (no real-data arrays there). Its first full run is the 285H
   window. A refusal there (for example a row check of 4.4) would cost a window, so the N100 try should exercise every
   check up to the arrays.
6. **Coverage on the 285H.** The real readings are computed even if a design cell has no set, as the original does
   (amendment 38: "the coverage ... is the check"). A missing cell on the 285H would most likely mean the loop reader
   did not see a loop folder. The main session should read the coverage note before trusting C08.
