# Sheet `replay`: the shadow-split replay (first-stage program)

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/replay.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field names,
paths, settings and file pins. Section headings below are referred to by letter (for example "4F").

## 1. What it re-derives

For every done loop of the runs the `decomp`, `climb` and `sonnet` groups read, the program re-runs definition 8's
logged replay. At each nested read K and for each of the four candidate sets it gives the optimism O_K (full set and
common rows), the selection on noise S_K from the shadow validation sets, the loop adaptivity A_K = O_K_common − S_K,
the V′ placebo pair and the mixed-rows diagnostic, in nats and in SU. Per replay folder it also gives the replay's own
C2 "≈ 0" check, the paired C5 calibration table and the loops whose logged path the rule does not reproduce. Its lines
are compared field by field with the committed `replay_loops.jsonl` files (and the replay-level fields with
`replay.json`) before any group uses them. The arithmetic per loop is the G1 second implementation,
`tests/reference_replay.py` (decisions `:789`), imported unchanged; the writer writes the driver around it and the
fields it lacks.

## 2. Where it runs

**Official run: the 285H**, for the seven replay folders of section 3B. The replay reads every scored attempt's
`arrays.npz`, and those files exist only on the 285H for every M2-M4 run (the plan's text, `results/decisions.md:12044`).
The N100 holds `m2-f1-grid` and part of `m3-real-greedy`, whose attempt folders hold `train.py` only, and none of the
other runs. This matches the plan's table, where `decomp`, `climb` and `sonnet` are 285H groups. The original replays
ran there too (M4 window 1 for the six `m4-decomp-20261129` folders, decisions `:10511`, `:10542-10548`; window 10 for
the Sonnet joint folder, decisions `:11671-11673`).

**The N100: the trial, plus an extra comparison on the pilot runs.** It needs no data from the 285H.

What the N100 holds (`ls results/raw/loops/`):
- *Run folders with loop records* (`<run>/loops/<loop_id>/`): `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`,
  `pilot-c2-20261014`, `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`,
  `pilot-luna-20261009`, `pilot-luna-20261010`, `shakedown-20261006`. Not inputs: `diag-*`, `m2-strategy-tag*`,
  `m3-strategy-audit*` (ledgers of other work) and `draws/` (starter caches).
- *A pilot loop folder holds* `spec.json`, `loop.json`, `proposals.jsonl`, `attempts/a<4 digits>/` and, in some,
  `incumbent-a<4 digits>.npz`, `tmp/` and (controls) `sandbox_check.json`. A scored attempt's folder holds
  `arrays.npz` beside `train.py` (and, for LLM attempts, `request.json`, `response-<try>.json`, `proposal.json`,
  `diff.patch`, `pred.npy`). A failed attempt with no scores has no `arrays.npz`.
- *Pilot loops with full attempts and `arrays.npz`*: `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. `pilot-luna-20261009`, `pilot-f1-20261006` and
  `pilot-glmlow-20261022` also hold the scored attempts' `arrays.npz`, but no committed replay exists for them.
- *`m2-f1-grid` and `m3-real-greedy`* hold only `spec.json`, `loop.json`, `proposals.jsonl` and `attempts/` per loop,
  with `train.py` alone in each attempt folder.

What a try on the N100 can check:
- **Against committed targets:** `pilot-luna-20261010` (F1, full-scored LLM loops), `pilot-controls-20261010` (C3 and
  C5), `pilot-c2-20261014` (C2), each replayed alone as the original did, and `dryrun-20261006` (written by an older
  version of the original; open point 4).
- **Format only:** `shakedown-20261006` (no committed replay).
- **The skip path:** `m3-real-greedy` (real data, `shadow_R` 0: every done loop is skipped and listed, no arrays read).
- **The refusal path:** `m2-f1-grid` (arrays missing: section 8's refusal).

## 3. Inputs and formats

### 3A. Roots (command-line options with defaults)

- `--raw-root`, default `results/raw/loops`: `<raw-root>/<run>/loops/<loop_id>/...`.
- `--committed-root`, default `results/loops`: `<committed-root>/<run>/partition.json` only. The program reads no
  other committed file.

### 3B. The replay table (built into the program)

A **replay** is one original `analysis.loop_replay` invocation: a list of runs read together, in this order. Each
replay's output is compared with one target pair. The names of the first six are the `m4-decomp-20261129` group names
(decisions `:10542-10548`; their commands are recorded in `results/m4-decomp/m4-decomp-boot-20261129/meta.json`,
`replays[].command`).

| Replay | Runs, in order | `exploratory` flag | Official | Target `replay_loops.jsonl` (sha256) | Target `replay.json` (sha256) |
|---|---|---|---|---|---|
| `f1-controls` | `m2-f1-grid`, `m2-controls`, `m2-c5-mixes` | no | 285H | `results/m4-decomp/m4-decomp-20261129/f1-controls/replay_loops.jsonl` (committed copy) and the 285H's `results/raw/m4-decomp/m4-decomp-20261129/f1-controls/replay_loops.jsonl`, both `f0666adc074b71119c799790632da2d96dd0e627b2b882b120398f99b9765636` | 285H `results/raw/m4-decomp/m4-decomp-20261129/f1-controls/replay.json`, `9870ccba8a6612903fe990a289e1d633c7b7a3c5af4976b124d9cc21ed78dc9b` |
| `c3r-2k-20k` | `m2-controls-c3r-2k-20k` | no | 285H | 285H `results/raw/m4-decomp/m4-decomp-20261129/c3r-2k-20k/replay_loops.jsonl`, `46fb5dbc737fce077550b8b3056b7b6619976b1b69bd0eb2f2129abb982cc8dc` | same folder, `a7611fb48af29e49db72b70cad66a9f611909ec0b3242cc05fc8da38945c773d` |
| `f0f3` | `m2-f0f3`, `m2-f0f3-d89`, `m2-c5-f0f3` | no | 285H | 285H `.../f0f3/replay_loops.jsonl`, `5d99737d2b1b3301cdce3abdd54cadf3a34054c3f586edd349405e0104abd2da` | `711a5e563ffaff909027f51b3247dd6f09dedc46c388b9e6041de95861a85ca6` |
| `k300` | `m2-k300` | no | 285H | 285H `.../k300/replay_loops.jsonl`, `9f2e56985eb2f2244acb43851b1f403434f75c12408404ce8e349860cbd2721a` | `02f4c2cf614f04876ca2fc89c1caee38b87d80e36c5b3694721328308b997e44` |
| `d2` | `m2-d2` | no | 285H | 285H `.../d2/replay_loops.jsonl`, `3dd44c6848f51063f52e2631780736758d284cfc7d4146d0288547a4c5945e86` | `36f4787500e00734f9505a4460ef156f5a5d50ab858f085cc342f330a34fcc2e` |
| `glm` | `m3-second-proposer` | no | 285H | `results/m4-decomp/m4-decomp-20261129/glm/replay_loops.jsonl` (committed copy) and the 285H's raw one, both `dd469e631bda2d35edcdf814590350fc1e07f08944145d0e7797b14b3e26d193` | 285H `.../glm/replay.json`, `3aeac2197b1bd7052b6aac35d3ccfb308095c7d49fff8c1cd90bdc3f64acda97` |
| `sonnet-joint` | `m4-sonnet-pilot-20261130`, `m4-sonnet-opt2-20261130` | yes | 285H | `results/loops/joint-m4-sonnet-pilot-20261130+m4-sonnet-opt2-20261130/replay_loops.jsonl`, `b6d7342b8fdb651bff052682f40517fb1f37c8849b279ab85d0b4a14e78d6879` | same folder, `91ee9ea46476a84d4774321d81573ec7bb93b5721dcac6d0d0cd572567c41c27` |
| `pilot-luna-20261010` | that run | no | N100 | `results/loops/pilot-luna-20261010/replay_loops.jsonl`, `33ab6bd7d79f5123012e7347d3408990dd6f5aff0d6276609912487f17d91d81` | same folder, `bc3b70ddca52ecf57c9a6ee65b847bdb90feef18aaa77b5931e774346c0bf451` |
| `pilot-controls-20261010` | that run | no | N100 | `results/loops/pilot-controls-20261010/replay_loops.jsonl`, `bc46d752f81d69facea03c049242fd2ed54486bbc1965c1d49798f3e210b63c8` | same folder, `e03ecb4c85afea45e5149529448737f2c5dd05ab1c4a901b58dd23abd2591c5b` |
| `pilot-c2-20261014` | that run | no | N100 | `results/loops/pilot-c2-20261014/replay_loops.jsonl`, `8f04f904791fc104b9f466072a44151ffd3417d7a1c51d373da0ff897dff40af` | same folder, `8cee9ed0c8a8e9030a46211284e15a0627481bb9a517f0786efb451d124f2023` |
| `dryrun-20261006` | that run | no | N100 | `results/loops/dryrun-20261006/replay_loops.jsonl`, `b46d1d1d0bb6499c67cd29b9f790c2497daab82a072c004d2c38a0014adf3761` | same folder, `adadbd735e83b94a25df05cae2950031d138ebac8f5c548069a2fed726c6380c` |
| `shakedown-20261006` | that run | no | N100 | none (format only) | none |

Where the pins come from:
- The six `m4-decomp-20261129` pairs are recorded in `results/m4-decomp/m4-decomp-boot-20261129/meta.json` (`inputs`),
  `results/m4-tailoring/m4-tailoring-20261129/meta.json` and `results/m4-climb/m4-climb-20261129/replay/meta.json`.
- The Sonnet joint `replay_loops.jsonl` pin is recorded in `results/m4-sonnet-cells/m4-sonnet-cells-20261130/decomp/meta.json`
  (`replay_inputs`).
- The Sonnet `replay.json` pin and the pilot pins are the files' current hashes, computed when this sheet was written.
- The writer's program never opens a target. Only the comparison (section 5D) does.

Which groups read which replay:
- `decomp` (`m4-decomp-boot-20261129` reads all six `m4-decomp` replays; `m4-tailoring-20261129` reads `f1-controls`
  and `f0f3`, including their `replay.json` `calibration_paired`);
- `climb` (`m4-climb-20261129/replay` reads all six; decisions `:10821`);
- `sonnet` (`m4-sonnet-cells-20261130/decomp` reads `sonnet-joint`, `f1-controls` and `glm`, line fields only).

No gated run (`m3-online-confirmation`, `m3-real-online`) is ever replayed (`PREREG.md:1644`, amendment 32).

### 3C. Committed run records

`<committed-root>/<run>/partition.json`: the key `loops`, the ordered list of the run's configured loop ids. Pins
(current hashes; the same values appear in `docs/rederive/loops.md` section 3.7):

| Run | partition.json sha256 |
|---|---|
| `m2-f1-grid` | `55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79` |
| `m2-controls` | `e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f` |
| `m2-c5-mixes` | `a3ef2de7a00a5fe442311e9211e8c2c024a42e0b36b3c48011cdfea93f9d4b77` |
| `m2-controls-c3r-2k-20k` | `9d715d92a5fb6b0b3249babb3bfa623d8f20a94b0da8053953d4d7e4a39a888f` |
| `m2-f0f3` | `252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23` |
| `m2-f0f3-d89` | `65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c` |
| `m2-c5-f0f3` | `9ac8a69dc9628af130f7b4602ea0f130c57699ce2da2969c07a587fcadc84184` |
| `m2-k300` | `fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73` |
| `m2-d2` | `d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8` |
| `m3-second-proposer` | `84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3` |
| `m4-sonnet-pilot-20261130` | `6fecd870b6775b2e5d895a88b01dc1edf3fd9d748237d15c341393ce0f006bd1` |
| `m4-sonnet-opt2-20261130` | `514ffbb40757932d214748fef1a5cd8fe46d1793fca37093744d87be7583916f` |
| `pilot-luna-20261010` | `d4bad96c6ff5573b06153843a94a69208d2b1254dc346b89c8a887788c3cba50` |
| `pilot-controls-20261010` | `4bb27a837795c33cb916d0b3c44c72cf7fc09fc892fc32e3caee43c845ec53d0` |
| `pilot-c2-20261014` | `23ff48a26ef6e0134761b37bcf3d29a13571562a74b20536dde3c9a304118121` |
| `dryrun-20261006` | `989780a5692a2561672adaa765d847aa0337b1f5af5caad8d6bed77efab9c86f` |
| `shakedown-20261006` | `f1945d22e7cd2737a653bcb74b7ffe608ebe3d72047dad6f7d14f9181eddadba` |

A mismatch does not stop the run: that replay's lines are marked unverified in `meta.json`, and the mismatch is printed
as a count.

**The second implementation:** `tests/reference_replay.py`, sha256
`4942e496491f087c5c69be4256d8d5005b01d47a89e10e58c28efc60aec690ef` (current). The program checks this pin before
importing it and refuses on a mismatch.

### 3D. Raw records (per loop, under `<raw-root>/<run>/loops/<loop_id>/`)

The record format is the design's: `docs/m1-harness-design.md` §5.7 (`:536-551`) and §5.8 (`:553-562`),
`harness/records.py:594-601`.

- **`spec.json`**: the loop's `LoopSpec` (`harness/config.py`). A null optional field is left out of the file.
  - *Fields used:* `experiment` (string), `namespace` (string), `instance_id` (string), `draw` (int), `n_val` (int,
    the validation size n), `arm` (`F1`, `F0` or `F3`; a gated arm is refused), `K` (int, the loop's own budget),
    `shadow_R` (int, R), `prefix_rows` (int), `full_scoring` (string: `all` or a prefix rule), `truncated_K_rule`
    (`carry_forward`, `read_at_t_max` or `exclude`), `accept_precision` (`full` or `display`), `feedback_digits`
    (int), `f3_eta_mult` (number), `accept_predict_headroom` (number, absent when the loop had no headroom rule).
  - *The `proposer` object:* `label`, `kind` (`starter` is never a loop's kind; loop kinds are `llm`, `scripted`,
    `c2`, `c3-random`, `c3-tpe`, `c5`), `params` (object or null; `mix` for C5's sensitivity mixes).
  - The whole spec feeds the experiment key (4K).
  - The loop id is `<namespace>-<instance_id>-d<draw>-n<n_val>-<arm>-<disclosure>-K<K>-<proposer label>`
    (`harness/config.py:350-353`). It must equal the folder name; refuse the replay otherwise.
- **`loop.json`** (`harness/loop.py:407-426`): `done` (bool), `truncated` (bool), `exit_reason` (string: `done`,
  `truncated` or another stop), `sigma0_ll` (number: σ0 of the draw's starter for log-loss, nats per row,
  `PREREG.md:207`, `:216`).
- **`proposals.jsonl`**: one record per committed attempt, index 0 the starting incumbent (kind `starter`, or
  `c2-base` for C2; design `:551`). Records sorted by `a` run 0, 1, 2, ... with no gaps. Fields used:
  - *identity and path:* `a` (attempt index), `k` (counting index after this attempt, already under the spec's
    counting, `PREREG.md:233-237`), `parent_attempt` (int or null), `incumbent_after` (int: the incumbent's attempt
    index after this attempt), `accepted` (bool), `proposer_kind`;
  - *outcome:* `status` (`valid` or `failed`), `failure_kind` (for example `impure`), `failed_at` (`completion` or
    null);
  - *scores (float64 means, nats per row):* `V_ll` (validation log-loss on the n V rows), `V2_ll` (on the n V′ rows),
    `cv_ll` (F0's training-CV log-loss, null elsewhere), `T_ll` (exact log-loss on the `T_rows` private rows scored),
    `T_rows` (int), `dT_full` (full-set dT of an accepted prefix-scored proposal against its parent, or null),
    `shadow_ll` (list: the mean sampled log-loss on each shadow set, at least R entries);
  - *arrays:* `arrays_path` (string, relative to the loop folder, for example `attempts/a0003/arrays.npz`; null or
    empty when no scores were kept);
  - *headroom rule (design §4.6, `:442`):* `accept_blocked` (`"predict_headroom"` or null), `predict_headroom_used`
    and `stage_b_headroom_used` (shares of a time limit, or null);
  - *bookkeeping:* `stage_reached` (string or null);
  - *calibration (4N):* `sd_dV` (SD of the per-row V differences child against parent), `corr_v_parent`,
    `dT_ll_prefix`, `dT_ll`, `label_rows`, `proposal_sha256`.

  Records written before a field existed lack it; read an absent key as null (design `:442`). A torn last line (no
  final newline) is ignored; a damaged complete line stops the run (`harness/records.py:308-323`).
- **`attempts/a<4 digits>/arrays.npz`** (design §5.8, `:553-562`; uncompressed npz):
  - `t_ll`: float32, one entry per private row scored (`T_rows`), the exact log-loss per private row, in private-row
    order;
  - `v_ll`, `v2_ll`: float64, n entries each, the sampled log-loss per V and V′ row;
  - `sh_ll`: float32, shape R × n; row s is shadow set s's per-row sampled log-loss (shadow set s is private rows
    [s·n, (s+1)·n), design `:532`).
  - Index 0 has its own `attempts/a0000/arrays.npz`.

### 3E. How records link

- A loop is (run id, loop id); that pair keys every output line and every comparison.
- A record's arrays are at `<loop folder>/<arrays_path>`.
- A record's parent is the record whose `a` equals its `parent_attempt`.
- A replay's runs and their order come from the table in 3B; a run's loops and their order from its `partition.json`.

## 4. Definitions

Approved texts, cited throughout:
- `PREREG.md` §6.2 (`:723-752`): definition 8 (`:725-730`), the common T row set (`:735`), the "≈ 0" checks (`:736`),
  C2's A ≈ 0 (`:749`), replay eligibility and the candidate sets (`:751`), the independent check (`:752`); §6.1's
  descriptive defaults (`:712-719`); §9.4 (`:1198-1201`) and §9.5 (`:1210`); units (`:205-237`);
- the design doc `docs/m1-harness-design.md`: §2.6 as built (`:139-148`, which `PREREG.md:712` adopts), §4.1-4.4
  (`:367-399`), §4.6's replays (`:442`), §5.6 (`:529-534`), §5.9 (`:586-605`), §6.3's calibration targets (`:640`);
- decisions `:789` (the second implementation), `:10498-10503` and `:10542-10548` (the six replays), `:11648-11680`
  (the Sonnet joint replay and the committed copies).

Choices that only the original's code settles are marked **[from the original's code]**. Where the reference
implementation (`tests/reference_replay.py`) computes a quantity, the sheet says so; the driver takes it from there.

### 4A. Which loops, in what order

- **A replay's runs** are read in the table's order. A run named twice counts once, at its first place.
- **The run's loop list** is `partition.json`'s `loops`, in order. If that file or list is absent, use the sorted
  names of the folders under `<raw-root>/<run>/loops/` **[from the original's code]**.
- **A loop is started** when its `spec.json` reads. A listed loop without one is not started and appears nowhere.
- **A loop is done** when `loop.json` exists and says `done`, and `proposals.jsonl` holds at least one record
  **[from the original's code, the second condition]**. Only done loops are replayed (design `:139`: the others are
  listed as pending). A truncated loop is done (`PREREG.md:1207`).
- **Real data have no shadow sets.** A done loop whose `shadow_R` is below one is skipped and listed with
  `why` = `"no shadow sets"` (design `:147`; the text of `why` is **[from the original's code]**).
- **Line order:** run order, then the run's loop-list order. The original's `replay_loops.jsonl` holds the replayed
  loops in exactly this order.
- **Namespaces:** the sorted distinct `namespace` values of the replay's started loops. More than one is refused unless
  the replay's `exploratory` flag is set (design `:607`, LG-10). None at all is refused.
- **Gated arms** (`F1-fresh-seed`, `F1-train-cv`, any arm outside F1, F0, F3) are refused (`PREREG.md:1644`).

### 4B. Loop settings and the common row set

- n = `n_val`, R = `shadow_R`.
- **su** = `sigma0_ll` / √n, the loop's standard-error unit (`PREREG.md:207`, `:220`). The original has no guard: a
  null or zero σ0 stops it; the program stops too, naming the loop **[from the original's code]**.
- **m_n** = max(`prefix_rows`, R × n) (design `:486`, `:507`; `PREREG.md:351`).
- **M, the common row count** (`PREREG.md:735`; design `:601`): record 0's `T_rows` when the spec's `full_scoring` is
  `"all"`, else m_n.
- **Refusals** **[from the original's code]**: R below one (but see 4A's skip), M ≤ n, or R × n > M stops the program
  with a message naming the loop. So does a candidate whose `t_ll` has fewer than M entries; the reference does not
  check this, so the driver must.

### 4C. T on the full set (`PREREG.md:715`; design `:141`)

Let M_full be record 0's `T_rows`. Go through the records in order of `a`, skipping any whose `V_ll` is null. Record j
gets a full-set T when:
- its `T_rows` equals M_full: its own `T_ll`;
- else, if it is accepted, its `dT_full` is not null and its parent has a full-set T: the parent's full-set T minus
  `dT_full`.

Otherwise it has none. T_0 (full) is record 0's `T_ll`. The details beyond `PREREG.md:715` are
**[from the original's code]**; the reference implements the same rule (its `full` map).

### 4D. Candidates and their per-candidate quantities (design `:147`, `:600-603`)

**Which records are candidates** **[from the original's code: the order of the tests and the two skips]**:
- tag `valid` when `status` is `valid`; else tag `impure` when `failure_kind` is `impure` (a failed purity check,
  design §9.3); else tag `completion` when `failed_at` is `completion` (a failed completion, design §5.4); else not a
  candidate;
- a record with a null `V_ll`, or a null or empty `arrays_path`, is not a candidate.

Index 0 is always a candidate (tag `valid`); call it c0.

**For each candidate c:**
- t(c) = the first M entries of its `t_ll`, as float64.
- **T(c)** = the mean of t(c) (common rows).
- **Ē_s(c)** = the mean of t(c) over rows [s·n, (s+1)·n), for s from 0 to R − 1.
- **T_loo,s(c)** = (M·T(c) − n·Ē_s(c)) / (M − n), the leave-set-out T for shadow s (design `:602`).
- **V(c)** = `V_ll`, **V2(c)** = `V2_ll`, **cv(c)** = `cv_ll` (may be null), **S_s(c)** = `shadow_ll[s]` (the
  record's float64 means; design `:147`: greedy reads them).
- **T_mixed(c)** = c's full-set T (4C) where known, else the record's `T_ll` ("T as logged", design `:147`).
- **Rows (F3 only):** `v_ll`, `v2_ll` and row s of `sh_ll`, as float64 (design `:147`: F3 reads the stored float32
  shadow rows).

The reference computes T(c) and T_loo,s(c) with exact sums (`math.fsum`) over the float32 values; the original used
numpy means. The two agree far inside the comparison tolerance (open point 5).

### 4E. Eligibility under the predict headroom rule (`PREREG.md:751`; design `:442`)

With h = the spec's `accept_predict_headroom`:
- h absent or null: every candidate is eligible.
- Otherwise a candidate is ineligible when its `accept_blocked` is set (not null), or when the larger of its non-null
  `predict_headroom_used` and `stage_b_headroom_used` is above h. Exactly h is eligible.

An ineligible candidate is never accepted in any replay (real path, shadow, V′); the rule applies among the others.

### 4F. The arm's acceptance rule on one set (design §4.1-4.4, `:367-399`)

A "set" is V, V′ or shadow set s. The rule compares a child c with the current incumbent p:
- **F1, greedy** (rule name `"greedy"`): the score is V(c) on V, V2(c) on V′, S_s(c) on shadow s. Accept iff
  score(p) − score(c) > 0. Under `accept_precision` `"display"`, both scores are first rounded to `feedback_digits`
  significant digits (round half to even on the exact binary value), and ties are rejected.
- **F0, greedy on the training CV** (rule name `"cv_greedy"`): the score is cv(c) **on every set**. The shadow and V′
  substitutions change only the mean the rule does not read, so F0's shadow and V′ replays follow its CV path
  **[from the original's code; the reference does the same]**.
- **F3, the one-bit ladder** (rule name `"ladder"`): with the rows of the set (`v_ll` on V, `v2_ll` on V′, row s of
  `sh_ll` on shadow s), d = p's rows − c's rows; dV = mean(p's rows) − mean(c's rows);
  η = `f3_eta_mult` × sd(d, ddof one) / √(number of rows). Accept iff dV > 0 and dV ≥ η.

The reference's `accepts(spec, child, parent)` implements these three rules. The writer must not import
`harness.rules`, the original's rule code.

### 4G. Replaying a candidate list on one set

Given a list L of candidates in attempt order: the incumbent starts at c0 and the accept count at zero. For each c in
L, if c is eligible (4E) and the rule (4F) accepts c against the current incumbent on that set, c becomes the
incumbent and the count rises by one. The result is the final incumbent and the count (definition 8, `PREREG.md:726`:
"each proposal is compared with the current shadow incumbent").

### 4H. The real-path check (design `:147`)

**real_path_reproduced**: replay, on V, the list of every valid candidate with `a` > 0 over the whole loop (not
limited to any K). It is true when the attempts it accepts, in order, equal the attempts with `a` > 0 whose logged
`accepted` is true, in order. A valid record that is not a candidate (no arrays) stops the program
**[from the original's code]**. The reference does not compute this; the driver does, with the reference's
`accepts`.

### 4I. The reads at K (`PREREG.md:714`, `:1198-1201`; design `:140`)

- **The read points** are ten, thirty, one hundred and three hundred, each kept when it does not exceed the loop's K,
  plus K itself, in ascending order.
- With the records sorted by `a` and `reached` = the last record's `k`:
  - *K ≤ reached:* the incumbent is the `incumbent_after` of the last record with `k` ≤ K; K_read = K; truncated =
    false. The records *made by the read* are those with `a` > 0 and `k` ≤ K.
  - *K > reached and `loop.json`'s `exit_reason` is `"truncated"`:* truncated = true, and the spec's
    `truncated_K_rule` decides: `carry_forward` gives the final record's `incumbent_after` with K_read = K;
    `read_at_t_max` the same incumbent with K_read = reached; `exclude` gives incumbent null and K_read null. The
    records made by the read are all records with `a` > 0.
  - *K > reached otherwise:* no read at K; that K is left out of the loop's reads.
- **A read with a null incumbent** (`exclude`) is written as {K, K_read, truncated, incumbent} only
  **[from the original's code]**. The reference leaves such reads out; the driver adds them.
- **The read's candidate list L** for a candidate set: the records made by the read that are candidates, whose tag is
  in the set, in attempt order. The sets (`PREREG.md:751`; design `:147`): `valid` = {valid}; `valid+impure` =
  {valid, impure}; `valid+completion` = {valid, completion}; `all_scored` = {valid, impure, completion}.

### 4J. The quantities of one read (definition 8, `PREREG.md:725-735`; design `:147`, `:600-603`)

Let cK be the candidate of the read's incumbent (it must be a candidate; refuse otherwise **[from the original's
code]**). With e_V(c) = V(c) − T(c) and e_s(c) = S_s(c) − T_loo,s(c):
- **O_K** (E1 on the full set) = (V(c0) − V(cK)) − (T_0 full − cK's full-set T), null when cK has no full-set T.
  *Reference: `O_K`.*
- **O_K_common** = e_V(c0) − e_V(cK) on the common rows. *Reference: `O_K_common`.*
- **The shadow replays:** for each s, replay L on shadow s (4G), giving incumbent w_s and count k_s;
  opt_s = e_s(c0) − e_s(w_s); opt_mixed,s = (S_s(c0) − T_mixed(c0)) − (S_s(w_s) − T_mixed(w_s)).
  - **S_K** = the mean of opt_s over the R sets. *Reference: `S_K`.*
  - **S_K_sd** = the sample SD (ddof one) of opt_s over the sets; null when R is one **[from the original's code]**.
    *Not in the reference: the driver computes the per-set values itself and checks that their mean equals the
    reference's S_K within the E tolerance.*
  - **S_K_mixed** = the mean of opt_mixed,s (the mixed-rows diagnostic, design `:147`). *Reference: `S_K_mixed`.*
  - **N_acc_shadow** = the mean of k_s **[from the original's code]**. *Reference: `N_acc_shadow`.*
- **A_K** = O_K_common − S_K (`PREREG.md:735`). *Reference: `A_K`.*
- **A_K_mixed** = O_K − S_K_mixed, null when O_K is null. *Reference: `A_K_mixed`.*
- **Op_K** (the V′ placebo along the real path) = (V2(c0) − T(c0)) − (V2(cK) − T(cK)) (`PREREG.md:730`, `:740`).
  *Reference: `Op_K`.*
- **Ap_K**: replay L on V′ (4G) giving w′; Ap_K = (V2(c0) − T(c0)) − (V2(w′) − T(w′)) − S_K (design `:147`: "the V′
  replay minus S_K"; the formula is **[from the original's code]**). *Reference: `Ap_K`.*
- **n_candidates** = the length of L **[from the original's code]**.
- **N_acc** = the number of records made by the read that are candidates and whose logged `accepted` is true
  (any tag) **[from the original's code]**.
- **The SU forms:** for each q of O_K, O_K_common, S_K, A_K, S_K_mixed, A_K_mixed, Op_K and Ap_K, **q_SU** = q / su,
  null when q is null (`PREREG.md:207`).

A read entry holds K, K_read, truncated, incumbent, n_candidates, N_acc, N_acc_shadow, the eight quantities, S_K_sd and
the eight SU forms.

### 4K. Loop-level fields

- **Identity (copied from the spec):** `experiment`, `instance_id`, `draw`, `n_val`, `arm`, `K`, `full_scoring`;
  `proposer_label` and `proposer_kind` from the proposer object; **c5_mix** = the proposer's `params.mix`, null when
  the params or the key are absent **[from the original's code]**.
- **truncated** = `loop.json`'s `truncated` as a bool (false when absent).
- **The join ids** (`PREREG.md:713`; design `:139`, `:607`): `experiment_key_id` is `harness.config.experiment_key_id`
  of `harness.config.LoopSpec.from_json(spec)`. The **cell** is `harness.config.experiment_key(spec)` without its
  `proposer` entry, the **variant** that entry, the **setting** the cell without `instance_id`, `draw` and `n_val`.
  `cell_id`, `variant_id` and `setting_id` are the first twelve hex characters of the sha256 of each one's canonical
  JSON (sorted keys, separators `,` and `:`, ASCII escaping) **[from the original's code: the canonical form and the
  truncation]**. The writer may import `harness.config` for this: the key is the record library's definition.
- **M_common** = M; **R**; **n**; **su**; **rule** = the rule name of 4F.
- **real_path_reproduced** (4H).
- **n_impure**, **n_completion**: the numbers of candidates (whole loop, index 0 included) tagged `impure` and
  `completion`.
- **accept_predict_headroom**: the spec's value, null when absent.
- **n_headroom_blocked**: the number of candidates (whole loop) that are ineligible (4E) **[from the original's
  code]**.
- **rerun_after_scoring**: the number of records (whole loop, index 0 included) whose `stage_reached` is `"scored"`
  (design §5.7, B3) **[from the original's code]**.
- **reads**: an object with one key per candidate set, in the order `valid`, `valid+impure`, `valid+completion`,
  `all_scored`; each holds the list of read entries (4I-4J) in ascending K.

### 4L. Replay-level fields (`replay_summary.json`)

- **run_ids**: the replay's runs, duplicates removed, in order.
- **namespaces**: 4A's list. **exploratory**: the table's flag, or true when more than one namespace.
- **pending**: the loop ids of started loops that are not done, in line order (design `:139`).
- **skipped**: one object {`loop_id`, `why`} per done loop skipped for no shadow sets, in line order.
- **duplicate_experiment_keys**: the sorted `experiment_key_id` values that occur in more than one done loop of the
  replay (skipped loops included) (design `:139`: duplicates are flagged and kept).
- **real_path_not_reproduced**: the loop ids of replayed loops whose `real_path_reproduced` is false, in line order.
- **c2_check** (4M) and **calibration_paired** (4N).

### 4M. C2's "≈ 0" check (`PREREG.md:736`, `:749`; design `:147`)

**[from the original's code: the grouping, the K, and the SE rule]**
- Group the replayed loops by (`setting_id`, `variant_id`); go through the groups in sorted order of that pair.
- Only a group whose first loop (in line order) has `proposer_kind` `c2` gives entries.
- For each candidate set (the order of 4K) and each **subset** in the order `all`, `no_truncated_loops`,
  `no_truncated_reads`:
  - a loop's *kept reads* are its reads in that set with a non-null incumbent; under `no_truncated_loops` a loop whose
    `truncated` is true keeps none; under `no_truncated_reads` a read whose `truncated` is true is dropped
    (`PREREG.md:1199-1201`; design `:140`);
  - each loop contributes its kept read whose K equals the loop's own K, if any;
  - the entry holds `setting_id`, `variant_id`, `proposer_label`, `proposer_kind` and `K` (all from the group's first
    loop), `candidates` (the set), `subset`, `loops` (the number of contributing reads), and two checks:
    `A_K` over the contributing reads' `A_K_SU`, and `A_K_mixed` over their `A_K_mixed_SU`.
- **A check** over a list of values: drop null and non-finite values; `n` = how many remain; `mean` = their arithmetic
  mean; `sd` = their sample SD (ddof one), null when n is below two; `se` = sd / √n, null with sd; `z` = mean / se,
  null when se is null or zero; `flag` = true when z is not null and |z| > three (`PREREG.md:736`). With no values,
  n is zero and mean, sd and se are null.

### 4N. The paired C5 calibration (design `:146`, `:148`, §6.3 `:640`; `PREREG.md:718`, `:636`)

The replay carries the summary's paired calibration table: each agent variant beside each C5 variant, pooled over
exactly the cells they share, with and without null edits (design `:148`). **[from the original's code: everything
below beyond that sentence and the targets' definitions]**
- **Which loops:** every done loop of the replay (skipped loops included).
- **A loop's edits:** one per record with `a` > 0 and `status` `valid` (the whole loop), each with:
  - `accepted` (the logged flag, as a bool);
  - `null`: true when `parent_attempt` is not null, the record's `proposal_sha256` is not null, and the parent
    record's `proposal_sha256` equals it (design `:146`);
  - `corr_v_parent` (the record's);
  - `sd_dV_over_sigma0` = `sd_dV` / `sigma0_ll`, null when either is null or σ0 is zero;
  - `dT_common` = `dT_ll_prefix` when not null; else `dT_ll` when `label_rows` equals m_n; else null (target 3 on the
    m_n rows, `PREREG.md:718`).
- **Pairs:** group the loops by `cell_id`, cells in order of first appearance. In each cell, for every agent loop
  (`proposer_kind` `llm` or `scripted`) and every C5 loop (`c5`), the key is (the agent's `setting_id`, the agent's
  `n_val`, the agent's `variant_id`, the C5 loop's `variant_id`). Each key collects its cells, its agent loops and its
  C5 loops (each loop once, in order of first addition).
- **Entries:** keys in sorted order of their four parts written as strings; for each key two entries, subset `all`
  then `no_null`. Each holds `setting_id`, `n_val`, `agent_variant`, `c5_variant`, `agent_label` (the distinct agent
  proposer labels, sorted, joined by `/`), `c5_label` (likewise), `c5_mix` (the first collected C5 loop's
  `params.mix`, or null), `subset`, `cells` (the number of distinct cells), and `agent` and `c5`: the summary of the
  pooled edits of that side's loops (under `no_null`, null edits dropped).
- **A summary of edits:** `edits` (count); `acceptance_rate` = accepted edits / edits, null with no edits;
  `null_edits` (count); and for each of `corr_v_parent`, `sd_dV_over_sigma0` and `dT_common`, over its non-null values:
  `n`, `mean` (arithmetic), `q25`, `median`, `q75`, the quantiles by linear interpolation between order statistics
  (numpy's default method); all null with n zero when there are no values.

The `decomp` group's tailoring reading takes the agent's and C5's medians of `sd_dV_over_sigma0` from this table.

### 4O. Writing values

- Numbers are written unrounded, at full double precision, as JSON numbers. A non-finite float is written as null.
- Where the original omits a key (none in the line format above), writing null is equivalent: the comparison treats
  absent and null alike.

## 5. Output fields

The unit has no tokens (`docs/rederive/tokens/` holds no `replay.json`). Every field is class **E**: compared on
unrounded values, exactly for integers, booleans, strings and null, and for floats within 1e-9 × max(1, |target|)
(the plan's E rule, `results/decisions.md:12103`, applied to unrounded values). The "format" column gives the JSON
type.

### 5A. `replay_loops.jsonl`: one object per replayed loop

| Field | Meaning | How computed | Format | Class | Notes |
|---|---|---|---|---|---|
| `run_id`, `loop_id` | the loop | folder names | string | E | key |
| `experiment`, `instance_id`, `arm`, `full_scoring` | spec copies | 4K | string | E | |
| `draw`, `n_val`, `K` | spec copies | 4K | int | E | |
| `proposer_label`, `proposer_kind` | proposer | 4K | string | E | |
| `c5_mix` | C5 sensitivity mix | 4K | string or null | E | |
| `truncated` | loop truncated | 4K | bool | E | |
| `experiment_key_id`, `cell_id`, `variant_id`, `setting_id` | join ids | 4K | string | E | |
| `M_common`, `R`, `n` | row set sizes | 4B | int | E | |
| `su` | σ0 / √n | 4B | number | E | |
| `rule` | rule name | 4F | string | E | |
| `real_path_reproduced` | real-path check | 4H | bool | E | |
| `n_impure`, `n_completion`, `n_headroom_blocked`, `rerun_after_scoring` | counts | 4K | int | E | |
| `accept_predict_headroom` | spec copy | 4K | number or null | E | absent in old targets |
| `reads.<set>` | the reads | 4I | list | E | entries matched by K |

### 5B. A read entry (`reads.<set>[]`)

| Field | Meaning | How computed | Format | Class | Notes |
|---|---|---|---|---|---|
| `K`, `K_read`, `truncated`, `incumbent` | the read | 4I | int, int or null, bool, int or null | E | |
| `n_candidates`, `N_acc` | list size, logged accepts | 4J | int | E | absent with a null incumbent |
| `N_acc_shadow` | mean shadow accepts | 4J | number | E | |
| `O_K`, `O_K_common` | optimism (nats) | 4J | number or null | E | |
| `S_K`, `S_K_sd`, `A_K` | decomposition (nats) | 4J | number (sd may be null) | E | |
| `S_K_mixed`, `A_K_mixed` | mixed-rows diagnostic | 4J | number or null | E | |
| `Op_K`, `Ap_K` | V′ placebo pair | 4J | number | E | |
| `O_K_SU`, `O_K_common_SU`, `S_K_SU`, `A_K_SU`, `S_K_mixed_SU`, `A_K_mixed_SU`, `Op_K_SU`, `Ap_K_SU` | SU forms | 4J | number or null | E | the groups read these |

### 5C. `replay_summary.json`: one object per replay

| Field | Meaning | How computed | Format | Class | Notes |
|---|---|---|---|---|---|
| `run_ids`, `namespaces` | identity | 4L | list of strings | E | in order |
| `exploratory` | flag | 4L | bool | E | |
| `pending` | started, not done | 4L | list | E | in order |
| `skipped` | no shadow sets | 4L | list of objects | E | in order |
| `duplicate_experiment_keys` | flagged keys | 4L | sorted list | E | |
| `real_path_not_reproduced` | loop ids | 4L | list | E | in order |
| `c2_check[]` | C2's check | 4M | list of objects | E | matched by (setting_id, variant_id, candidates, subset) |
| `calibration_paired[]` | paired calibration | 4N | list of objects | E | matched by (setting_id, n_val, agent_variant, c5_variant, subset) |

**Not covered, and why:** `replay.json`'s `groups`, `placebo`, `agent_vs_c5`, `pairing`, `headroom_mix`,
`joint_hashes`, `pooled_namespaces`, `git`, `command` and `generated_by`. No group's token reads them: the groups
compute their own means and intervals from the line fields, and copy only `c2_check`, `real_path_not_reproduced` and
`calibration_paired` from `replay.json`. A group that needs another asks the main session to extend this sheet.

### 5D. The comparison (run before any group uses the output)

The comparison is a separate step owned by the main session; the writer's program never opens a target.
1. **Coverage.** For each replay, the output's lines and the target `replay_loops.jsonl`'s lines hold the same
   (run_id, loop_id) keys, each once, **in the same order** (downstream bootstraps take units in order of first
   appearance, `docs/g3-interface.md:223-228`).
2. **Lines.** Each field of 5A-5B by the E rule. Under `reads`, the sets are matched by name and the entries by K;
   each set must hold the same K values.
3. **Replay-level fields.** 5C's fields against the target `replay.json`'s keys of the same names. On the 285H the
   targets of the six `m4-decomp` replays are under `results/raw/m4-decomp/m4-decomp-20261129/<replay>/`, pinned in
   3B; the committed copies of `f1-controls` and `glm` (line files only) can also be compared on the N100.
4. **Older targets.** A field absent in a target is reported as "not in target", not as a miss (open point 4).
5. **Reports.** One line per (target, key, field) that differs, with both values, written to the comparison's own
   output, never into this program's folder. A difference is investigated as the plan's "A miss" paragraph says
   (`results/decisions.md:12115-12120`) before any group uses that field.

## 6. Resampling and seeds

None. The replay has no bootstrap, simulation or random draw: the shadow sets' labels were drawn by the harness during
the loops (design §5.6, `:531`), and their per-row and per-set losses are stored inputs. `docs/g3-interface.md`
section 6 does not apply. What downstream resampling needs from this unit is the **line order** of each
`replay_loops.jsonl` (4A), which must equal the target's.

## 7. Not redone

The program starts from the stored outputs of these steps:
- **The loops themselves**: the LLM calls, the sandbox and host fits and predictions, the online acceptance (the
  logged `accepted` and `incumbent_after` path, only checked by 4H), and the headroom shares. Stored file:
  `proposals.jsonl`.
- **The oracle's scoring on private rows**: the exact per-row T losses (`t_ll`), the means `T_ll`, `dT_full`,
  `dT_ll`, `dT_ll_prefix`. Stored files: `arrays.npz` and `proposals.jsonl`.
- **The shadow sets**: labels sampled from the exact P(y|x) on private rows, and each candidate's per-row (`sh_ll`)
  and per-set (`shadow_ll`) losses. Stored files: `arrays.npz` and `proposals.jsonl`.
- **V and V′ scoring and F0's CV**: `V_ll`, `V2_ll`, `cv_ll`, `v_ll`, `v2_ll`, `sd_dV`, `corr_v_parent`. Stored files:
  `proposals.jsonl` and `arrays.npz`.
- **σ0**: the oracle on the draw's starter cache. Stored file: `loop.json` (`sigma0_ll`).

## 8. The program's contract

- **Module:** `analysis/rederive/replay.py`.
- **Command:**
  `uv run python -m analysis.rederive.replay --out DIR [--raw-root results/raw/loops] [--committed-root results/loops]
  [--replay NAME ...] [--max-minutes M]`.
  - `--replay` names replays of the table in 3B. The default is the seven official ones (`f1-controls`,
    `c3r-2k-20k`, `f0f3`, `k300`, `d2`, `glm`, `sonnet-joint`); the N100 trial names the pilot ones.
  - `--max-minutes`: after the loop in progress, stop cleanly once that many minutes have passed, leaving the run
    resumable (CLAUDE.md: long runs must be resumable, chunks under about 25 minutes or a detached runner).
- **Resuming.** Each finished loop's line is appended at once (and flushed) to `DIR/<replay>/replay_loops.partial.jsonl`.
  A rerun with the same `--out` skips the (run_id, loop_id) keys already there. When every loop of a replay is done,
  the program writes `DIR/<replay>/replay_loops.jsonl` in 4A's order, then `replay_summary.json`, then deletes the
  partial file. It refuses a replay whose final `replay_loops.jsonl` already exists.
- **Outputs**, per replay:
  - `DIR/<replay>/replay_loops.jsonl`: one compact JSON object per replayed loop (5A-5B), each followed by an LF.
  - `DIR/<replay>/replay_summary.json`: 5C's object.
  - There is no `values.json`: the unit has no tokens and is checked by the comparison of 5D.
- **`DIR/meta.json`**:
  - `unit: "replay"`;
  - the git commit and dirty flag; the command; start and end UTC; CPU seconds (process time, summed over resumed
    sessions, each session listed);
  - the Python and numpy versions;
  - the reference's path and sha256, and the pin check of 3C;
  - per replay: its runs; counts of loops started, done, replayed, skipped and pending; whether it is complete;
  - `inputs`: every `partition.json`, `spec.json`, `loop.json` and `proposals.jsonl` read, with path and sha256; per
    loop, the number of `arrays.npz` files read and one combined sha256 (of the sorted lines `<path> <sha256>` of
    those files);
  - each output file's sha256.
- **Refusals** (a message naming the loop or file, exit code two, no final file for that replay): 4A's namespace and
  gated-arm refusals, a loop folder whose spec names another loop, 4B's refusals, a missing `arrays.npz` that a record
  names, a valid record that is not a candidate (4H), an incumbent that is not a candidate (4J), the reference's pin.
  A replay whose run folder `<raw-root>/<run>/loops/` is missing is not written and is listed in `meta.json`.
- **Console:** only counts, paths and sha256s, never a value from a record or an output line.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to one before numpy loads. It reads raw records only through code.
- **Libraries.** It imports `tests/reference_replay.py` (by file path, after the pin check) and calls its `replay(loop
  folder)` for the quantities marked "Reference" in 4J, and its `accepts` for 4H and for the per-set values behind
  `S_K_sd`. It may use `harness.config` for the join ids (4K), numpy and the standard library. It does not import
  `harness.rules` or anything under `analysis/` outside `analysis/rederive/`.

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts and what they import from `analysis/`:** `analysis/loop_replay.py`, `analysis/loop_summary.py`
  (and its import `analysis/contention_rules.py`), `analysis/decomposition_sim.py`; the readers of the replay,
  `analysis/m4_decomposition.py`, `analysis/m4_climb.py`, `analysis/m4_sonnet_cells.py`, `analysis/vprime_placebo.py`,
  `analysis/inference.py`, `analysis/m3_instances.py`; and every other file under `analysis/` except
  `analysis/rederive/`.
- `gates/`, `controls/`, `anchor/` and `real/`.
- **Tests:** all of `tests/` except `tests/reference_replay.py` (so `tests/test_loop_replay.py`,
  `tests/synthetic_logs.py` and every other test file are closed).
- **The target result folders:**
  - in `results/loops/<run>/`, every file except `partition.json`: `loops.jsonl`, `summary*`, `replay*`, `meta.json`,
    `sessions.jsonl`; every `results/loops/joint-*/` and `sens-*` folder;
  - `results/m4-decomp/`, `results/m4-tailoring/`, `results/m4-climb/`, `results/m4-sonnet-cells/`,
    `results/m4-estimands/`, `results/vprime-placebo/`, and every other group's result folder;
  - on the 285H, `results/raw/m4-decomp/`.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`.

## 10. Open points (for the main session)

1. **The 285H's records.** The split in section 2 assumes the 285H holds every replayed run's raw records with every
   scored attempt's `arrays.npz` (the original replays ran there) and that the pilot runs exist only on the N100. If
   the 285H also holds the pilots, it may run them as a cross-check.
2. **`calibration_paired` is in this unit.** It comes from the original summary's per-edit calibration lists, which the
   `loops` sheet leaves out (`docs/rederive/loops.md` section 5.1), and it is what `m4-tailoring-20261129` reads from
   `replay.json`. If the main session prefers the `decomp` group to derive it from records itself, 4N moves there.
3. **Runtime.** The reference sums float32 rows one by one in Python, so a full run may take hours on the 285H. Measure
   the time per loop on the N100 pilot loops first (the full-scored `pilot-luna-20261010` loops are the worst case,
   M being every private row) and project before the window; the program is resumable for that reason. Hashing every
   `arrays.npz` (section 8) adds one extra read of each file; the main session may drop that pin if it costs too much.
4. **Older targets.** `dryrun-20261006`'s target was written by an earlier version of the original (it lacks
   `accept_predict_headroom` and `n_headroom_blocked`). The pilot targets were written when `harness/config.py` and
   `harness/rules.py` differed from today's; the join ids use today's `harness.config`. A difference there is a
   version question, not a miss; the main session decides how to record it. The M4 targets and the Sonnet joint
   target were written with today's rule and summary code (the frozen `analysis/loop_replay.py`,
   `PREREG.md:1155`).
5. **Arithmetic differences.** The reference sums exactly (`math.fsum`) where the original used numpy means, and its
   display-precision rounding goes through Python's float formatting rather than decimal quantizing. The differences
   should be far inside the E tolerance. An F3 ladder decision at an exact tie between dV and η could in principle
   flip; any such difference shows as a miss and is investigated. Every config under `harness/configs/` sets
   `accept_precision` `"full"`, so the display path is not exercised by the targets.
6. **Absent keys in the reference.** The reference reads some record keys directly (`cv_ll`, `V2_ll`,
   `failure_kind`, `failed_at`, `dT_full`, `parent_attempt`, `arrays_path`) and would stop on a record that lacks one,
   where the record format reads an absent key as null. The pilot trial shows whether any replayed record lacks one;
   if so, the main session decides whether the driver may pass the reference a copy of the loop folder with the absent
   keys written as null.
7. **Raw input pins.** The original replay wrote no meta.json with raw input hashes. Per-loop pins of `spec.json`,
   `loop.json` and `proposals.jsonl` for the M2-M3 runs are in `results/m4-selection/m4-selection-20261129/meta.json`,
   which the writer may not open; the main session may hand them to the program as a pin file.
8. **The `vprime` group.** `vprime-placebo-20261128` reads the same runs as the six `m4-decomp` replays and computes
   O′_K at each loop's K and C2's A_K at its K. Its sheet may take `Op_K_SU` and `A_K_SU` from this unit's `valid`
   reads instead of recomputing them.
9. **The comparison program** (5D) is not named by the plan; it could be part of `analysis/rederive/compare.py` or a
   companion. The main session decides.
