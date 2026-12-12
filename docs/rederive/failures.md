# Re-derivation sheet: `failures` (group sheet)

Plan: `results/decisions.md`, entry "2026-12-05 (later): the independent re-derivation of the paper's numbers, recorded
before first use" (from that heading to the end of the file; "the plan entry" below). A blind writer
implements `analysis/rederive/failures.py` from this sheet alone. The sheet holds no result value: only meanings,
rules, field names, paths, settings, seed parts and file pins.

Pointers of the form `PREREG.md:NNN`, `docs/...:NNN` and `results/decisions.md:NNN` are to approved texts the writer
may read (the decisions lines the writer may read are listed in section 9). Pointers into `gates/` or `analysis/` are
for the main session and for a miss investigator only; the writer never opens them. "**[from the original's code]**"
marks a choice that no approved text settles and that this sheet restates from the original's code; a match on such
a point shows only that the original computes what its own choice says.

The group has four source readings, each re-derived here from raw records or from the shared edit program's output:

| Code | Original run (target, never read by the program) | Reading | Role |
|---|---|---|---|
| R28 | `results/m4-failures/m4-failures-20261129/summary.json` (a combine of `m4-failures-n100-20261129` and `m4-failures-h285-20261129`) | the gates' failure and time-out accounting | descriptive |
| R29 | `results/m4-clock/m4-clock-scm-20261129/summary.json`, `results/m4-clock/m4-clock-real-20261129/summary.json` | the clock-reading count per arm (B8) | descriptive |
| R47 | `results/m4-clock/m4-clock-b9-20261129/summary.json` and its `meta.json` | B9: the replay gates without the clock-reading edits | pre-specified sensitivity |
| TO | `results/m4-timeout/m4-timeout-20261129/reading/summary.json` | the reading without time-outs | exploratory |

---

## 1. What it re-derives

- **R28:** for the fresh-seed replay, training-CV, LLM-judge and Occam gate runs on SCM (M2) and real data (M3), the
  units each run's decisions list, how many failed, the failed share, the time-outs by kind for one machine pair, the
  n = 20,000 split, the judge's edits judged and unparsable replies, and Occam's reproductions at B = 0 and B = 32
  (units, failed, failed share, time-outs) with one failure stage/kind count.
- **R29:** the attempts whose executed train.py reads the clock (all, and valid ones) and the attempts scanned, for the
  luna F1 D1 K = 100 arm on the 285H, on SCM and on real data.
- **R47:** the edits B9 removes from fresh-seed replay and training CV (pooled), and the short sha256 of B9's
  without-clock evaluator summary.
- **TO:** fresh-seed replay's and training CV's AUC and matched ΔFPR (points and 95% intervals) with and without their
  own time-out edits, per stratum, the gate's edit count and the edits removed.

## 2. Where it runs

**Official run: split, then final on the 285H.** The plan entry's table gives `failures` as "both"
(`results/decisions.md:12067`). The inputs are split between the machines:

| Tokens | Machine | Why |
|---|---|---|
| R28's fresh-seed and training-CV tokens (`C54.fs_*`, `C54.tcv_*`, `C54.real_fs_*`, `C54.real_tcv_*`) | N100 | The four replay and CV gate runs ran on the N100; their run folders (`units.jsonl`, `decisions.jsonl`) are there, and the original's N100 part read them there (`results/m4-failures/m4-failures-n100-20261129/meta.json`). Their sha256s were checked on the N100 on 2026-12-05 against section 3.7. |
| The time-out flag list (an intermediate output, no token of its own) | N100 | It is built from the same two SCM run folders' `units.jsonl` and `decisions.jsonl` (`results/decisions.md:10883`, "On the N100, ... read the two replay gates' own run folders"). |
| R28's judge and Occam tokens (`C54.judge_*`, `C54.occ*`, `C54.real_judge_*`, `C54.real_occ*`) | 285H | Their run folders (`results/raw/gates/m2-judge`, `m2-occam`, `m3-real-judge`, `m3-real-occam`) are on the 285H only; the original's 285H part read them there. |
| R29 (`C56.clk_*`, `C56.clkr_*`) | 285H | The SCM count reads every run of section 3.3's SCM list and the real count both real runs; the N100 holds only `m2-f1-grid` and part of `m3-real-greedy`. |
| R47 (`C56.b9_removed_*`) and TO (`TO.*`) | 285H | They read the shared edit program's `scm` table, whose official run is on the 285H (`docs/rederive/edits.md` section 2). TO also needs the N100's flag list, carried over as below. |
| `C56.sha256` | 285H (either machine works) | A hash of a committed file present on both machines. |

The N100 part writes a small part file (section 8). The main session carries it to the 285H through the OneDrive
transfer folder and gives its sha256 on the 285H run's command line, as the plan entry says ("the N100's small result
files go to the 285H through the OneDrive transfer folder, checked by sha256", `results/decisions.md:12100`). The 285H
run writes the final `values.json` with every token.

**What the N100 holds for trying the program** (record names from `ls`; tries are never official):
- *Gate run folders* under `results/raw/gates/`: `m2-fresh-seed`, `m2-train-cv`, `m3-real-fresh-seed`,
  `m3-real-train-cv`, each with `meta.json`, `units.jsonl`, `decisions.jsonl`, `results.jsonl`,
  `decisions.meta.json`, `status.json`, `arrays/`, `tmp/` (all five read files match section 3.7's pins). The folders
  `m2-replay-pilot-fresh-seed`, `m2-replay-pilot-train-cv`, `m3-real-replay-pilot-fresh-seed`,
  `m3-real-replay-pilot-train-cv` hold `meta.json`, `units.jsonl`, `status.json`, `arrays/`, `tmp/` and no decisions:
  they are not inputs. No judge or Occam run folder is on the N100, and `results/raw/gates-eval/` does not exist there.
- *Loop records without arrays:* `results/raw/loops/m2-f1-grid/loops/<loop>/` (`spec.json`, `loop.json`,
  `proposals.jsonl`, `attempts/aNNNN/train.py`); `results/raw/loops/m3-real-greedy/loops/<loop>/` (part of the real
  greedy loops, same files). None of the other loop runs of section 3.3 is on the N100.
- *Pilot loops with full attempts and `arrays.npz`* (format tests of the clock scan, and of the edit program's
  `--try-run`): `results/raw/loops/pilot-luna-20261010`, `pilot-controls-20261010` (host-evaluated controls: tests
  the host branch of F5), `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006`.

**The try chain on the N100:** the part `n100` official run (section 8); then, as a try, the edit program in
records-only mode on table `scm` with `--results` pointing at the N100's fresh-seed and training-CV files
(`docs/rederive/edits.md` section 8), and this program's `--part h285 --try` on it, with the clock count on
`m2-f1-grid` alone and on each pilot run. A records-only `scm` table carries `effect_size_k1` (from the record's
`sd_dV`), `fresh_seed`, `train_cv` and the clock flags, so, provided no edit's record `sd_dV` is null, a try computes
every R47 and TO token; the main session may compare those as an early logic check. The official values are the 285H
run's.

## 3. Inputs and formats

### 3.1 Roots (command-line options with defaults)

- `--raw-root`, default `results/raw`. The gate run folders are under `--gates-root` (default `<raw-root>/gates`) and
  the loop runs under `--loops-root` (default `<raw-root>/loops`). The original R28 runs used `--raw-root results/raw`;
  the clock counts used `results/raw/loops`.
- `--edits-out DIR_E`, default the folder `edits` beside DIR (DIR's parent joined with `edits`): the edit program's
  output (section 3.4).
- `--n100-part FILE` and `--n100-part-sha256 HEX` (part `h285` only): section 3.5.
- `--repo-root`, default the repository root: for the two committed files of section 3.6.

All JSON-lines files are UTF-8, one JSON object per line, LF line ends. `harness/records.py` is the record writer and
reader (`read_jsonl`: committed records in order, a torn last line, i.e. bytes after the last LF, skipped, a damaged
complete line raises; `read_json`); the writer may import it.

### 3.2 Gate run folders (R28 and the flag list): `<gates-root>/<run>/`

Runs: SCM `m2-fresh-seed`, `m2-train-cv`, `m2-judge`, `m2-occam`; real `m3-real-fresh-seed`, `m3-real-train-cv`,
`m3-real-judge`, `m3-real-occam`. Five files per run are read.

**`meta.json`** (one object): `gate` (str: `fresh-seed`, `train-cv`, `occam` or `judge`), `run_id` (str, equals the
folder name).

**`decisions.meta.json`** (one object): `gate`, `run_id` (both must equal `meta.json`'s), `pending` (int, edits the
decide left pending; not used by a token).

**`results.jsonl`** (the evaluator's rows of this gate run): fields used `gate` (str), `loop_id` (str), `a` (int). Only
the keys and the file's sha256 are used.

**`units.jsonl`** (one object per finished unit; one unit is one sandbox run, one LLM call or one reproduction):

| Field | Type | Meaning |
|---|---|---|
| `unit` | str | the unit id (the key; the first record of an id wins, later records of the same id are ignored) |
| `status` | str | `ok` or `failed` (any other value is neither) |
| `failure_stage` | str or null | where a failed unit failed: `train`, `predict`, `cv`, `reply`, ... |
| `failure_kind` | str or null | why: e.g. `train_timeout`, `predict_timeout`, `cv_timeout`, `train_error`, `predict_headroom` (the headroom block), ... |
| `source_machine` | str or null | the machine profile of the source loop's spec (`h285`, `n100`); null for units that run no sandbox (the judge's, Occam's describe units) |
| `machine` | str or null | the machine profile the unit ran on; null as above |
| `rescaled` | bool | the unit ran at limits re-scaled from the source machine |
| `kind` | str | Occam: `describe` or `reproduce`; judge: `judge` |
| `B` | int | Occam: the description budget of the unit |
| `parse` | str | judge: `ok` or `unparsable` |

No loss, score, probability, description, seed, code hash or detail field is used.

**`decisions.jsonl`** (one object per decided edit; read every non-blank line, split on LF, as JSON):

| Field | Type | Meaning |
|---|---|---|
| `gate` | str | the evaluator's gate name: `fresh_seed`, `train_cv`, `llm_judge`, or for Occam `fresh_agent_recovery` (B = 0) and `occam_B<B>` (B > 0) |
| `loop_id`, `a` | str, int | the edit's key |
| `n_val` | int | the edit's loop's n |
| `namespace` | str | the loop's data namespace (`main`, `real`) |
| `units` | replay gates: object with `child` and `parent`, each a list of unit ids; Occam: a list of unit ids (the describe unit, when B > 0, then the reproductions) | the units the decision used |
| `unit` | str | judge: its one unit id |
| `B` | int | Occam: the decision's budget |
| `why` | str or null | training CV: `a CV failed (on_failure reject)` when a CV failed (not used by a token) |

Keys: a decision is (`gate`, `loop_id`, `a`) within a run; it links to its units by the ids it lists, and to
`results.jsonl` by the same key.

### 3.3 Loop records (R29): `<loops-root>/<run>/loops/<loop_id>/`

Runs, in this order (the original commands' `--loops-run` order, `results/m4-clock/*/meta.json` `command`):
- *SCM call:* `m2-f1-grid`, `m2-controls`, `m2-controls-c3r-2k-20k`, `m2-f0f3`, `m2-f0f3-d89`, `m2-k300`, `m2-d2`,
  `m2-c5-f0f3`, `m2-c5-mixes`, `m3-second-proposer`, `m3-online-confirmation`.
- *Real call:* `m3-real-greedy`, `m3-real-online`.

These are the run list's descriptive loop runs (`results/decisions.md:8634`; which runs to count is the original's
choice, recorded in its notes **[from the original's code]**).

Per loop folder:
- **`spec.json`** (one object): `loop_id`, `namespace`, `arm` (e.g. `F1`, `F0`, `F1-fresh-seed`), `disclosure`
  (e.g. `D1`, may be null), `K` (int, may be null), `proposer` (object: `label`, e.g. `luna-flex`, `c2`, `glm-low`;
  `eval_mode`, `sandbox` or `host`), `machine` (str, may be absent or null), `epilogue` (bool).
- **`loop.json`** (may be absent): `done` (bool). Not used by a token (the done split is optional output).
- **`proposals.jsonl`** (one object per committed attempt; may be absent): `a` (int), `status` (`valid` or `failed`),
  `failure_stage` (str or null; `reply` for a reply failure), `code_path` (str: the attempt's train.py relative to
  the loop folder; absent or empty for a reply failure), `executed_sha256` (hex: sha256 of the file the sandbox ran;
  absent for host-evaluated controls), `proposal_sha256` (hex, may be absent), `proposer_kind` (`starter` at index 0;
  `llm`, `c2`, ... otherwise).
- **`attempts/aNNNN/train.py`**: the file `code_path` names, read as UTF-8 text in Python's default text mode
  (universal newlines, as `pathlib.Path.read_text(encoding="utf-8")` reads it).

Library the writer may use: `harness.extract.executed_text(code, epilogue)` and `harness.extract.EPILOGUE`;
`harness.machines.PROFILES` (the known machine profiles) and `harness.machines.REFERENCE` (`n100`).

### 3.4 The edit program's output (R47 and TO): `DIR_E/scm/`

Written by `analysis/rederive/edits.py` (`docs/rederive/edits.md` sections 5 and 8), table `scm` (input run
`m2-f1-grid`, edit flag `accepted`, grid scope, the four SCM stored result files), built **without** `--no-clock` (the
clock flags are needed). This program never rebuilds a score or a flag.

**`DIR_E/scm/edits.jsonl`**: one object per edit (resolved or not), key (`loop_id`, `a`). Fields used:

| Field | Type, units | Meaning |
|---|---|---|
| `table`, `loop_id`, `a` | str, str, int | table id (`scm`) and the edit's key |
| `instance_id`, `namespace`, `draw`, `n` | str, str, int, int (rows) | the edit's loop's cell and validation size |
| `resolved` | bool | the label is resolved (only resolved rows enter a statistic) |
| `label` | bool or null | 1[ΔT > δ] as logged (read as false when not resolved) |
| `scores` | object: gate name → float, `Infinity`, `-Infinity` or null | `effect_size_k1` (the reference), `fresh_seed`, `train_cv` used here. A key absent: the edit carries no row of that gate; a stored gate's null: "no score" |
| `accepts` | object: gate name → bool | `accepts["effect_size_k1"]`: the reference's own-rule decision (z > 1, strict) |
| `child_reads_clock`, `parent_reads_clock` | bool or null | the clock flags (`docs/rederive/edits.md` D14) |

**`DIR_E/scm/loops.jsonl`**: one line per evaluated loop. Fields used: `loop_id`, `instance_id`, `namespace`,
`draw`, `n`. These define the bootstrap cells (F11).

**`DIR_E/scm/table.json`**: fields used: `settings` (its stored result files with their sha256s), `not_computed`
(absent means none), `not_read` (absent means none), `external` (per stored file, rows unmatched), `strata.<s>.gates.<g>.n_edits`
(cross-check of F10's counts), `table_edit_set_sha256` (recorded in meta).

**`DIR_E/meta.json`**: read only for its own sha256 and the edit program's git commit.

Every edit's loop must appear in `loops.jsonl` with the same `instance_id`, `namespace`, `draw`, `n` (else refuse).

### 3.5 The N100 part file (input of the `h285` part): `--n100-part FILE`

Written by this program's part `n100` (section 8): `DIR/n100-part.json`. Its sha256 must equal `--n100-part-sha256`
(else refuse). Fields: `unit` (`failures`), `part` (`n100`), `try` (bool; an official 285H run refuses a try part),
`git_commit`, `values` and `notes` (the N100 tokens), `not_computed`, and `timeout_flags`:
`{"fresh_seed": {...}, "train_cv": {...}}`, each with `flagged` (sorted list of `[loop_id, a, n, kinds, sides]`,
kinds and sides sorted lists of strings), `scanned` (sorted list of `[loop_id, a, n]`), `other_failures` (kind →
count), `results_sha256`, `units_sha256`; and `flag_list_sha256` with `flag_list_pin_match` (bool).

### 3.6 Committed files hashed for `C56.sha256` (bytes only; never parsed)

- `results/gates/m4-eval-scm-noclock-20261129/summary.json` (B9's without-clock evaluator run; the token's file);
- `results/gates/m4-eval-scm-all-20261129/summary.json` (the shared all-edits run, for the note).

The repository keeps LF line ends in the working tree on every OS (`.gitattributes`: `* text=auto eol=lf`), so the
bytes are the same on both machines. The program reads them as bytes, hashes them and never decodes or prints them.

### 3.7 Pins (checked; never a value)

**Gate run files**, from the original parts' `meta.json` `inputs` (`results/m4-failures/m4-failures-n100-20261129/meta.json`,
`results/m4-failures/m4-failures-h285-20261129/meta.json`). In an official run every file read must match (else
refuse); the `results.jsonl` pins are also the recorded copies the original required (B6's copies for M2; the real
side's, `results/decisions.md:8761-8764`).

| Run | `meta.json` | `units.jsonl` | `decisions.jsonl` | `results.jsonl` | `decisions.meta.json` |
|---|---|---|---|---|---|
| `m2-fresh-seed` | `b60bfbb874aeb4bbddd5e20ab11bdbd18dfadfab9626c5a0bd6050349172210b` | `60a79e1bd30fafbf1d18d5e71497dd18f4fd7f76caef42bb71de0146558f4482` | `5ede7c26ee5e957a9bee1575913be63ef03284ca26919549d9d7ea0b7da2b7ff` | `95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66` | `4d7938b566ee8f7dda04262eaf22429550bcc38737232e2d6a93169cdf0287b2` |
| `m2-train-cv` | `05b72a3652a8c7e2bbb6c102a7fd5c40adf250c474a2299953a392c41f27b990` | `a085ba31d57c8e3a3efe1fc3bd71f5c06ccba02c3677b2a7cc1481cf5c6e5af0` | `8e2558161b0ca260dfdd240a18a8375d4b1cff720e8527fe60c9d1da71b2110d` | `7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c` | `752b4f3b2768eb8e0ab0bc4a39277b8eb53219647c06b61ef6e98fe5f5efce45` |
| `m3-real-fresh-seed` | `2ffebd0cdaa99f2403a122cd22041b1aa255e834eba4b3301d8ec2ba50c3473f` | `f85c9d7babc820a65a66b723e5e0bd764113c6e37b18570d4131311d5f5629d0` | `b8de99a0304930ce603524fc54a929d581a5468301f488831260c0d4bbb19183` | `4eb719fde624cc33082fb71573c7d7b1e04a2f01cc873fe3c87047e60d2c9cba` | `0f7876c26e4c15c034b014c2450576fba420800755b1bd4399338c75c2a54be2` |
| `m3-real-train-cv` | `7e1cd858418f0adcf7b416bfda53122fba148c0e3405d2bf5cb15b3cbb6259b0` | `58f446957a3287193383afd7ac4901e35856d83babf2d08e4bf9dd45e1ede951` | `806c0a67f80383e0968b80134948d2da27a65a4433c949a83991187265e89983` | `02160cdc45ddf02242dc2c62d52f2563bd8b0ab2624a98a88944786a1514ab61` | `b23a6f7520bf8d1c09e5b6ca278a4f5427b7220db3d3ba910dc8044d3194fc66` |
| `m2-judge` | `608f12746421b11dc4ceab20d8e346f1f567bcdd6d70db62267349437b82b263` | `8ef5c37a7e692a7bbcb17d18ade3bb791d274c718f022ce9007aedf636dd047c` | `5e2f3977e50c5767d3436509826b83f2052767b19f04a63da54f77560410389c` | `c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2` | `fe71f78ebf8fa6139f784cad30451dcf8d44cbc1d0d9bd3dc6d1c3b09dd2d286` |
| `m2-occam` | `8b86a6eef7a0f3113aad349af546c15c989f2250043aedb28832a3d878828592` | `7f132be0df68bdd19519d35c4105ff974268fab83edc8983b2cbf065333bb8cc` | `10bae738dc5af98bcee221388caeacc24886d86ff41b80dbbda850814d7475bd` | `80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb` | `09450674b2d61a89434e323d650a77ca863a7be8ae68e4b4fb2253508a98a462` |
| `m3-real-judge` | `7f8eb9927a51e6859608c77297841d3f8aa8d1f10db3adc0dbf687abb917071b` | `1c77dab14756172b01d4850c762523020f172fbeb7b410d05fdcd2bc7d74b9f8` | `b3e8f3520dea249cd1159bbc939fd18e4fd4855fee08df0668866f3251a92d8e` | `b3ddbec6fead21caabc85e6eaa037582f5e0ffd60dca8b906d56e136161b8758` | `aed5befe6060deee6dada34210894f81d787febeeffb091e97b9bffde5e72cc8` |
| `m3-real-occam` | `96532c45d9df075678ecce484be57b3ad325637a818d41e39211fbacdb8f2d49` | `812ee2f3dbd072afe217cba5640fda16dc2ab415e51190c3f9fd953a4b4964da` | `3021cb47ef6331723376810f70fe0d8dfffb1281cdc28f0280cc83e1a2b3228a` | `41a28918be2e4d22c78e2c54ebb1aa61a3f83f73a2fb5008082f168a351dfc71` | `43be3fab102e497ff7e231d6349f000158b0fb4c0674f07d0846ccfc45ade433` |

**Loop runs** (R29), from `inputs[].records_sha256` in `results/m4-clock/m4-clock-scm-20261129/meta.json` and
`results/m4-clock/m4-clock-real-20261129/meta.json`. The digest of a run **[from the original's code]**: for every
subfolder of `<loops-root>/<run>/loops/` in ascending name order that holds a `spec.json` file, the list
`[folder name, sha256 of spec.json, sha256 of loop.json or null when absent, sha256 of proposals.jsonl or null when
absent]` (lowercase hex of the file bytes); the list of these lists, written as JSON with separators `,` and `:` (no
spaces, Python's default ASCII escaping), encoded UTF-8, then sha256. Each record's `executed_sha256` pins the
train.py the scan reads, so this pins the scan's input too. An official run refuses a mismatch; a try records it.

| Run | records_sha256 |
|---|---|
| `m2-f1-grid` | `1b14010a131bdf8319aac75b3efb6130ec2eeb88c0d86137a0eb3fca62b809da` |
| `m2-controls` | `efd4e76555ccaa2c86e5303b775436756094697ea4724ac3197335acb88befa9` |
| `m2-controls-c3r-2k-20k` | `3e0e657fd5cbff1ac8ae20997e4428638701ca7c24fa5febb36a0cbc645208e6` |
| `m2-f0f3` | `9484a596aa385194dd3e7161e1cdd853801153a8f2088f3762c5f1f9e08e6f77` |
| `m2-f0f3-d89` | `8175962b521f1f5cee6ed3bd10a44b7a36e1ca05e7703547933eee9e86c6da90` |
| `m2-k300` | `c8d53cc2ee360dd960c641bbce704e797a078821e29f4421f30f25eef9418481` |
| `m2-d2` | `e30a93ad9c93f4c5630424239ba958a935f5747b29e140d849526e2f8817d699` |
| `m2-c5-f0f3` | `2d900183622d99b9d9df5c1185103318c3a86de9288a78dd379b1038463c22da` |
| `m2-c5-mixes` | `d232d79ab4e9a6fcf7e366eb5eb75f7350ad775cce57e0b17d4c0a42d87bb8e8` |
| `m3-second-proposer` | `7ef9239acbcad4029cef5184e5972349e2f5e310fec583ccdc91ed108c15a975` |
| `m3-online-confirmation` | `813233d371050e4b2d894eefb7a2f08c05e660d0525a48632c31ff2f52dee09a` |
| `m3-real-greedy` | `8eae2575670776f1d1d5787e9472f71a95bc171bd1d5e74940d1c09196818424` |
| `m3-real-online` | `9da0409be1c16a18b4ee23fb356407c78dd442c33b28128d1fe5a6115607c621` |

**The edit table's stored files** (`table.json` `settings`), from `docs/rederive/edits.md` section 3.2: the four SCM
files `m2-eval-scm/inputs/{m2-judge,m2-occam,m2-fresh-seed,m2-train-cv}/results.jsonl` with the `results.jsonl` pins of
the table above (the fresh-seed and training-CV copies are byte-identical to the N100's decide folders' files). An
official run refuses a table whose `settings` lists other files or other sha256s, or whose `not_computed` or
`not_read` is non-empty.

**The time-out flag list**: `flag_list_sha256` `8b721fa5e2d3daa3dc0ee1be01022201af8a8e3925cea52aa45e0afed039e140`,
recorded before the reading's evaluator ran (`results/decisions.md:5325`, `:10886`). A mismatch is recorded in meta
and in the TO tokens' notes, not refused (a miss investigator reads it).

### 3.8 Targets (never read by the program; listed for the comparator and a miss investigator)

`results/m4-failures/m4-failures-20261129/summary.json` (and its two parts), `results/m4-clock/m4-clock-scm-20261129/summary.json`,
`results/m4-clock/m4-clock-real-20261129/summary.json`, `results/m4-clock/m4-clock-b9-20261129/summary.json` and
`meta.json`, `results/m4-timeout/m4-timeout-20261129/reading/summary.json` (and `flags.json` beside it).

## 4. Definitions

Approved texts, by reading:
- *R28:* `PREREG.md:1061` ("Reported beside the gates' readings, descriptive (Claude's choice, section 11): each
  replay gate's and Occam's failure and time-out shares, by n and by (source machine, replay machine)"); `PREREG.md:180`
  (the same, beside H3); `PREREG.md:968` (a parent whose CV fails rejects every edit built on it, "and that count is
  reported"); `PREREG.md:978` ("The unparsable rate is reported"); `PREREG.md:957`, `:966`, `:1034` (how failures
  enter the gates); `results/decisions.md:10492` (counts per n and per machine pair allowed now); `docs/g3-runbook.md:923-928`.
  The counting rules below are the original's, written into its summary's statistics; no approved text fixes them
  beyond "by n and by (source machine, replay machine)", so each is marked.
- *R29:* B8, `PREREG.md:1536-1537`; the scan, `PREREG.md:1066` (§7.4); "a lower bound", `PREREG.md:496` (§5.4);
  `docs/g3-runbook.md:992-995`.
- *R47:* B9, `PREREG.md:1538-1539`; the child-or-parent rule, `PREREG.md:1065`; `results/decisions.md:10474-10481`
  (one shared all-edits run).
- *TO:* the researcher's decision of 2026-10-31, item 2 (`results/decisions.md:3867-3876`) with the adversarial
  check's corrections on its label and grain (`:3862-3863`); its definition is the docstring of
  `analysis/timeout_sensitivity.py`, which the writer may not open, so F8-F10 restate it; its inputs recorded before
  first use (`:5323-5327`, `:10883-10887`); `PREREG.md:1061`'s last sentence ("A reading that drops time-out replays
  would be a new analysis, for the researcher to approve"). Exploratory, outside Holm and BH.

**F1. Reading one gate run folder** (R28; also the flag list's two runs). **[from the original's code]** for every
check:
- The five files of section 3.2 must exist. `meta.json`'s `gate` must be one of the four gate names and its `run_id`
  the folder's name; `decisions.meta.json`'s `gate` and `run_id` must equal them.
- `results.jsonl`: its sha256 must be the run's pin (section 3.7). Each non-blank line is an object with `gate` a
  string, `loop_id` a string and `a` an integer (not a boolean).
- `units.jsonl`: `harness.records.read_jsonl`; every record must have `unit`; the first record of an id wins.
- `decisions.jsonl`: every non-blank line, in file order. Each decision must have a non-empty string `loop_id`, an
  integer `a`, a positive integer `n_val` and a `namespace` (a value that is not a string matching
  `^[A-Za-z0-9_.-]{1,64}$` is read as the text `unrecognised`; absent refuses). Its listed units, by gate:
  - `fresh-seed`, `train-cv`: `units.child` and `units.parent`, each a non-empty list of strings (else refuse); the
    decision's `gate` must be `fresh_seed` or `train_cv` respectively.
  - `judge`: `unit`, a non-empty string; one side, "any"; `gate` must be `llm_judge`.
  - `occam`: `B` an integer and `units` a non-empty list of strings; one side, "any"; `gate` must be
    `fresh_agent_recovery` when B = 0, else `occam_B<B>`; every listed unit's `B` must equal the decision's.
  - Every listed id must be a recorded unit (else refuse).
- No key (`gate`, `loop_id`, `a`) twice; the sorted list of decision keys must equal the sorted list of
  `results.jsonl` keys (else refuse).
- A refusal names the run and the line number of `decisions.jsonl`, never a loop id, attempt or unit id.

**F2. Unit classes** **[from the original's code]**:
- *failed*: `status` is `failed`. *time-out*: failed and `failure_kind` is one of `train_timeout`, `predict_timeout`,
  `cv_timeout` (the time-out kinds).
- *kind column* of a failed unit: its `failure_kind` when it is a time-out kind, else `other`.
- *pair*: (profile(`source_machine`), profile(`machine`)), where profile(v) is null when v is null or absent, v when v
  is a key of `harness.machines.PROFILES`, else the text `unrecognised`.
- *stage/kind label* of a failed unit: `"<stage>/<kind>"`, each part the field's value when it is a string matching
  `^[A-Za-z0-9_.-]{1,64}$`, `unrecognised` when present but not matching, `none` when null or absent.

**F3. Counts over a set E of decided edits** (one run's whole decision list, or one stratum of it)
**[from the original's code]**:
- *listed units*: the set of distinct unit ids listed by any decision of E, over every side. `units` = its size.
- `failed` = the listed units that are failed; `failed_share` = failed / units (undefined when units = 0).
- `by_pair`: the listed units grouped by pair; per pair, `units`, `failed`, `timeouts` and `failed_by_kind`
  (`train_timeout`, `predict_timeout`, `cv_timeout`, `other`: the failed units of the pair by kind column).
- `edits` = the number of decisions in E.
- Judge: `unparsable` = the decisions of E whose one unit's `parse` is `unparsable`.
- *By n*: the decisions grouped by (`namespace`, `n_val`); the stratum's key is the decimal n (e.g. `20000`) when the
  run's decisions carry at most one distinct namespace, else `<namespace>/n=<n>`. A unit listed by decisions at
  several n counts once in each n (the original's stated choice), and once in the run totals.
- *Run totals*: E = every decision of the run. Also `failure_kinds`: the listed units (each once) that are failed,
  counted by stage/kind label.

**F4. Occam by B** (R28) **[from the original's code]**: for the decisions with budget B, in turn, for each unit id in
the decision's list in order (a repeated listing counts again; no de-duplication across decisions): when the unit's
`kind` is `reproduce`, add 1 to `reproduce.units`; when it is also failed, add 1 to `reproduce.failed`; when it is also
a time-out, add 1 to `reproduce.timeouts`. `reproduce.failed_share` = failed / units (undefined at 0 units). Units of
kind `describe` are counted the same way under `describe` (no token); units of another kind are counted aside. A
failed reproduction includes reply failures (stage `reply`) and headroom blocks (kind `predict_headroom`). B = 0 is
fresh-agent recovery (no describe unit); B = 32 is the Occam gate.

**F5. The clock scan per attempt** (R29; B8, `PREREG.md:1537`; the scan, `PREREG.md:1066`). One call per list of
section 3.3 (SCM, real):
- *Loops:* for each run in the list's order, each subfolder of `<loops-root>/<run>/loops/` in ascending name order
  that holds `spec.json` (a started loop); others skipped. Every started loop counts, done or not
  **[from the original's code: B8 names attempts, not loops]**. A run named twice refuses.
- *Namespace:* the specs' `namespace` over every loop of the call must be one value, else refuse (summaries never
  pool namespaces, `PREREG.md` §9.5).
- *Arm key* **[from the original's code]**: arm text = the parts `arm`, `disclosure`, `"K" + K` and `proposer.label`
  joined by `/`, with `disclosure` left out when null and the K part left out when `K` is null (`arm` and `label`
  written as Python `str`, so a missing one is `None`); machine = the spec's `machine` when non-empty, else `n100`.
  Key = `"<arm text> [<machine>]"`, e.g. `F1/D1/K100/luna-flex [h285]`.
- *Attempts:* every record of `proposals.jsonl`, sorted by `a`, except `a` = 0. For each:
  - A *reply failure* is `status` `failed` with `failure_stage` `reply`.
  - No `code_path` (absent or empty): a reply failure counts as "no code" and is not scanned; any other record
    refuses. A reply failure that has a `code_path` refuses.
  - With `executed_sha256` (non-empty): read the train.py (section 3.3). If `proposer_kind` is `starter` the text is
    that file as read; otherwise it is `harness.extract.executed_text(code, bool(spec["epilogue"]))` (the code, a LF
    added when it does not end with one, then `harness.extract.EPILOGUE`, when the spec's epilogue is true). The
    sha256 of the text in UTF-8 must equal `executed_sha256`, else refuse. This is B8's "own executed train.py ...
    checked against executed_sha256".
  - Without `executed_sha256`: the loop's `proposer.eval_mode` must be `host` (else refuse); the text is the recorded
    train.py as read; when the record has a non-empty `proposal_sha256`, the text's UTF-8 sha256 must equal it (else
    refuse). This is B8's host-evaluated control.
  - *Class:* `valid` when `status` is `valid`, else `failed` **[from the original's code: any other status counts as
    failed]**.
  - *Hit:* Python `re.search` of the pattern `\b(time\.time|perf_counter|monotonic|process_time|datetime\.now)\b`
    (a `str` pattern with default flags: case-sensitive, Unicode word boundaries) anywhere in the text, comments and
    strings included, no import resolution (`PREREG.md:1066`).
  - `scanned[class]` += 1 and `clock[class]` += hit; `all` = valid + failed for each.
- Tokens read the key `F1/D1/K100/luna-flex [h285]` in each call. The program may also write the done-loop split and
  the other arms' counts as optional output (no token).

**F6. B9's removed edits** (R47; B9, `PREREG.md:1539`; the child-or-parent rule, `PREREG.md:1065`). B9's filtered
inputs are B6's copies with the `fresh_seed` and `train_cv` result rows of the clock-reading edits removed. In the edit
table: an edit of table `scm` (resolved or not) is *clock-reading* when `child_reads_clock` or `parent_reads_clock` is
true. For g in (`fresh_seed`, `train_cv`), the removed edits are the clock-reading edits whose `scores` object has key
g (the edit carries g's stored row). Per stratum s (F9's strata), `edits_removed`(g, s) = those with n in s. The tokens
read s = `pooled`. Checks **[from the original's code]**: a clock flag that is null refuses in an official run (the
original refuses a record without code); a clock-reading edit at an n outside {200, 2,000, 20,000} refuses;
`table.json`'s unmatched-row counts for the `m2-fresh-seed` and `m2-train-cv` files must be zero (the original refused
a row of an edit it had not scanned). The program writes the other strata's counts as notes.

**F7. The without-clock summary's short sha256** (`C56.sha256`). The sha256 (lowercase hex) of the bytes of
`results/gates/m4-eval-scm-noclock-20261129/summary.json`; the token is its first 8 hex digits, written as a string
(the printed form is "sha256 <8 digits>..."). The note gives the full hash and whether it equals the sha256 of
`results/gates/m4-eval-scm-all-20261129/summary.json` (the identity the outline's sentence rests on). The program
never parses either file.

**F8. The time-out flag list** (TO; the approved definition restated; checks **[from the original's code]**). For
each replay gate g, on its SCM decide's run folder (g = `fresh_seed`: `m2-fresh-seed`; g = `train_cv`: `m2-train-cv`):
- The folder's `results.jsonl` must have B6's copy's sha256 (section 3.7), so the decide is the one B6 copied.
- `units.jsonl` as in F1. `decisions.jsonl`: every non-blank line; each decision's `gate` must be g (else refuse); a key
  (`loop_id`, `a`) twice refuses; the edit's n is `n_val`.
- For side `child`, then `parent`, for each unit id the decision lists: the unit must be recorded (else refuse); its
  (`source_machine`, `machine`, `rescaled`) must be (`h285`, `n100`, true) (else refuse: every replay here is a
  re-scaled replay of a 285H loop on the N100, `PREREG.md:1062`); when it is failed, a `failure_kind` among g's
  time-out kinds records that kind and side, and any other failure kind is counted aside by kind, each unit once.
  g's time-out kinds: `train_timeout` and `predict_timeout` for `fresh_seed`; `cv_timeout` for `train_cv`.
- A decision that lists no child or no parent unit refuses.
- An edit is a *time-out edit of g* when at least one kind was recorded ("a gate's row of an edit is removed when
  any of its units for the edit (child or parent, any seed) timed out", `results/decisions.md:3863`). Only keys,
  `n_val`, `units`, `status`, `failure_kind` and the machine fields are used; never a score, gain, loss or label.
- The sorted decision keys must equal the sorted keys of the folder's `results.jsonl` rows of gate g (else refuse).
- *flag_list_sha256*: the sha256 (lowercase hex) of the UTF-8 bytes of the JSON text, separators `,` and `:` (no
  spaces, Python's default ASCII escaping), of the sorted list of `[g, loop_id, a]` over both gates' time-out edits
  (g the evaluator name, a an integer). Compared with the pin (section 3.7).
- A time-out edit whose n is outside {200, 2,000, 20,000} refuses.

**F9. Strata and edits removed** (TO). The strata are the evaluator's for the grid's n values 200, 2,000 and 20,000:
`n=200`, `n=2000`, `n=20000`, `n>=2000` (n ≥ 2,000) and `pooled` (all n). `edits_removed`(g, s) = the number of g's
time-out edits (F8) whose n is in s. For each g and s, F10's cross-check must hold.

**F10. The two readings on table `scm`** (TO; the frozen evaluator's statistics exactly as `docs/rederive/gates.md`
D1-D8 restate them, at the frozen settings, B = 2,000, the `scm` seed string). Each gate on its own:
- *All edits:* gate g's edits in stratum s are the resolved rows of s whose `scores` has key g and key
  `effect_size_k1`, in table row order (`docs/rederive/gates.md` D3). Strata over the table's rows: `n=<n>` for each
  n present, ascending; `n>=2000` when at least two distinct n ≥ 2,000 are present; `pooled` (D2). They must equal F9's
  strata (else refuse).
- *Without:* the same set less g's time-out edits (F8), and only g's: a fresh-seed time-out edit keeps its
  training-CV row, and the reverse; the reference keeps every score; no other gate changes (the docstring: "each
  gate's own row of its time-out edits is removed, and only that row"). This equals the original's way, removing g's
  row of those edits from B6's copy and re-running the evaluator, because an edit with no row of g does not carry g
  (`docs/rederive/edits.md` D11).
- *n_edits*(g, s) = the size of the set. Cross-check **[from the original's code]**: n_edits on all minus n_edits
  without must equal `edits_removed`(g, s) of F9 in every stratum, else refuse ("Each gate's edit count without must be
  its count on all edits less the edits removed there"). n_edits on all must equal `table.json`'s
  `strata.<s>.gates.<g>.n_edits` (else refuse: edit table inconsistent).
- *Quantities* on a set E with weights w (all 1 at the point), labels y (1 when `label` is true), the reference's
  decisions a_i = `accepts["effect_size_k1"]` (`docs/rederive/gates.md` D5):
  - the target m = Σ w·a over E, recomputed on E (so on the remaining edits in the without reading; B9: "k = 1's
    matched target is recomputed on the remaining edits");
  - `matched_fpr` of a score vector: FPR at matched acceptance, the highest scores taken up to weight m, the tied group
    at the threshold fractionally, with D5's tolerance, clip, zero case, cap and order of operations;
  - `matched_dfpr` = `matched_fpr` with g's scores minus `matched_fpr` with `scores["effect_size_k1"]` on the same E
    and m; undefined when either is;
  - `auc`: weighted Mann-Whitney with ties one half, g's own scores (D5's form of the sum);
  - a stored gate's null score is −∞; ±∞ kept; a NaN refuses (D3).
- *Replicates and intervals:* F11 and F12.

**F11. The joint draw** (`docs/rederive/gates.md` D7; `docs/g3-interface.md` sections 6.1-6.3). Cells: the distinct
(`instance_id`, `namespace`, `draw`) of every line of `DIR_E/scm/loops.jsonl`, sorted by `instance_id` as text, then
`namespace` as text, then `draw` as an integer **[from the original's code: the sort]**; a cell's cluster is its
instance. Multiplicities per `docs/g3-interface.md` 6.2 with B = 2,000 and the generator of 6.1 with parts
(`"bootstrap"`, `"scm"`, `"joint"`). An edit's weight in replicate b is W[b, its loop's cell]. **One W serves both
readings, both gates and every stratum**: the cells come from the evaluated loops, not from the result rows, so
removing rows leaves them unchanged (the original's two runs had the same input run, seed string and B). Every
quantity of F10 is recomputed in each replicate with those weights, the target m included; a replicate whose
denominator is not above 0 gives NaN.

**F12. Intervals** (`docs/rederive/gates.md` D8). Keep the finite replicates only (NaN left out and counted)
**[from the original's code]**; with q = (1 − 0.95)/2 in float64, lo = `numpy.quantile(kept, q)`, hi =
`numpy.quantile(kept, 1 − q)`, numpy's default (linear) method **[from the original's code]**; both null when
nothing is kept. Descriptive intervals: no p-value.

**F13. Undefined and absent.** An undefined point (a share at 0 units, a matched quantity with no target, a
non-finite value) is written as null with a note. A token whose input is absent (a run folder or table not present,
a key missing) is `not_computed` with the reason in a try, and a refusal in an official run.

## 5. Tokens

Every id of `docs/rederive/tokens/failures.json`, once. "Run X" names a gate run of section 3.2; "Q(s, g, all|wo)"
names F10's quantity Q in stratum s for gate g on all edits or without g's time-out edits; "lo"/"hi" are F12's ends
of Q's replicates (F11). Classes: E exact; B resampling (rule E when the seed scheme of section 6 is reproduced, as
expected).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| C54.fs_failed | SCM fresh-seed replay: failed units, all n | F1, F3 run totals `failed`, run `m2-fresh-seed` | int | E | N100 part |
| C54.fs_n20000_failed | SCM fresh-seed: failed units at n = 20,000 | F3 by n, key `20000`, `failed`, run `m2-fresh-seed` | int | E | N100 part |
| C54.fs_n20000_share | SCM fresh-seed: failed share at n = 20,000 | F3 by n `20000`, `failed_share` | fixed:4 | E | N100 part |
| C54.fs_n20000_units | SCM fresh-seed: units at n = 20,000 | F3 by n `20000`, `units` | int_commas | E | N100 part |
| C54.fs_predict_to | SCM fresh-seed: predict time-outs, source machine h285, replay machine n100 | F3 run totals, `by_pair` row (`h285`, `n100`), `failed_by_kind.predict_timeout` | int | E | N100 part; note the other pairs present, if any (names only) |
| C54.fs_share | SCM fresh-seed: failed share, all n | F3 run totals `failed_share` | fixed:4 | E | N100 part |
| C54.fs_train_to | SCM fresh-seed: train time-outs, pair (h285, n100) | F3 run totals, `by_pair` row (`h285`, `n100`), `failed_by_kind.train_timeout` | int | E | N100 part |
| C54.fs_units | SCM fresh-seed: units, all n | F3 run totals `units` | int_commas | E | N100 part |
| C54.judge_edits | SCM judge: edits judged, all n | F3 run totals `edits`, run `m2-judge` | int_commas | E | 285H part |
| C54.judge_unparsable | SCM judge: unparsable replies, all n | F3 run totals `unparsable`, run `m2-judge` | int | E | 285H part |
| C54.occ0_failed | SCM Occam B = 0: failed reproductions, all n | F4, B = 0, `reproduce.failed`, run totals of `m2-occam` | int | E | 285H part |
| C54.occ0_share | SCM Occam B = 0: failed share of reproductions | F4, B = 0, `reproduce.failed_share` | fixed:4 | E | 285H part |
| C54.occ0_timeouts | SCM Occam B = 0: time-out reproductions | F4, B = 0, `reproduce.timeouts` | int | E | 285H part |
| C54.occ0_units | SCM Occam B = 0: reproductions | F4, B = 0, `reproduce.units` | int_commas | E | 285H part |
| C54.occ32_failed | SCM Occam B = 32: failed reproductions | F4, B = 32, `reproduce.failed`, `m2-occam` | int | E | 285H part |
| C54.occ32_share | SCM Occam B = 32: failed share of reproductions | F4, B = 32, `reproduce.failed_share` | fixed:4 | E | 285H part |
| C54.occ32_timeouts | SCM Occam B = 32: time-out reproductions | F4, B = 32, `reproduce.timeouts` | int | E | 285H part |
| C54.occ32_units | SCM Occam B = 32: reproductions | F4, B = 32, `reproduce.units` | int_commas | E | 285H part |
| C54.occ_train_error | SCM Occam: failed listed units of stage/kind `train/train_error`, each unit once, every B | F3 run totals `failure_kinds["train/train_error"]`, `m2-occam` | int | E | 285H part; pools every B, the exploratory B = 16 and 64 included (as the original's run totals do) |
| C54.real_fs_failed | real fresh-seed replay: failed units | F3 run totals `failed`, `m3-real-fresh-seed` | int | E | N100 part |
| C54.real_fs_units | real fresh-seed: units | F3 run totals `units`, `m3-real-fresh-seed` | int_commas | E | N100 part |
| C54.real_judge_edits | real judge: edits judged | F3 run totals `edits`, `m3-real-judge` | int_commas | E | 285H part |
| C54.real_judge_unparsable | real judge: unparsable replies | F3 run totals `unparsable`, `m3-real-judge` | int | E | 285H part |
| C54.real_occ0_failed | real Occam B = 0: failed reproductions | F4, B = 0, `m3-real-occam` | int | E | 285H part |
| C54.real_occ0_share | real Occam B = 0: failed share | F4, B = 0, `reproduce.failed_share` | fixed:4 | E | 285H part |
| C54.real_occ0_units | real Occam B = 0: reproductions | F4, B = 0, `reproduce.units` | int_commas | E | 285H part |
| C54.real_occ32_failed | real Occam B = 32: failed reproductions | F4, B = 32, `m3-real-occam` | int | E | 285H part |
| C54.real_occ32_share | real Occam B = 32: failed share | F4, B = 32, `reproduce.failed_share` | fixed:4 | E | 285H part |
| C54.real_occ32_units | real Occam B = 32: reproductions | F4, B = 32, `reproduce.units` | int_commas | E | 285H part |
| C54.real_tcv_failed | real training CV: failed units | F3 run totals `failed`, `m3-real-train-cv` | int | E | N100 part |
| C54.real_tcv_units | real training CV: units | F3 run totals `units`, `m3-real-train-cv` | int_commas | E | N100 part |
| C54.tcv_failed | SCM training CV: failed units, all n | F3 run totals `failed`, `m2-train-cv` | int | E | N100 part |
| C54.tcv_share | SCM training CV: failed share | F3 run totals `failed_share`, `m2-train-cv` | fixed:4 | E | N100 part |
| C54.tcv_units | SCM training CV: units | F3 run totals `units`, `m2-train-cv` | int_commas | E | N100 part |
| C56.b9_removed_pooled_fs | B9: fresh-seed edits removed for reading the clock, pooled | F6, g = `fresh_seed`, s = `pooled` | int | E | 285H part; notes: the other strata's counts |
| C56.b9_removed_pooled_tcv | B9: training-CV edits removed, pooled | F6, g = `train_cv`, s = `pooled` | int | E | 285H part; notes as above |
| C56.clk_attempts | SCM: clock-reading attempts, arm `F1/D1/K100/luna-flex [h285]` | F5, SCM call, `clock.all` of that key | int | E | 285H part |
| C56.clk_scanned | SCM: attempts scanned, same arm | F5, SCM call, `scanned.all` | int_commas | E | 285H part |
| C56.clk_valid | SCM: clock-reading attempts that were valid, same arm | F5, SCM call, `clock.valid` | int | E | 285H part |
| C56.clkr_attempts | real: clock-reading attempts, arm `F1/D1/K100/luna-flex [h285]` | F5, real call, `clock.all` | int | E | 285H part |
| C56.clkr_scanned | real: attempts scanned, same arm | F5, real call, `scanned.all` | int_commas | E | 285H part |
| C56.sha256 | the first 8 hex digits of the sha256 of B9's without-clock evaluator summary | F7 | raw | E | a string; note the full hash and whether it equals the all-edits summary's |
| TO.fs_n20000_auc_all | fresh-seed AUC, n = 20,000, all edits | F10 `auc`(`n=20000`, `fresh_seed`, all) | fixed:4 | E | exploratory |
| TO.fs_n20000_auc_all_hi | its 95% interval, upper | F12 hi of the same | fixed:4 | B | note undefined replicates left out |
| TO.fs_n20000_auc_all_lo | its 95% interval, lower | F12 lo | fixed:4 | B | |
| TO.fs_n20000_auc_wo | fresh-seed AUC, n = 20,000, without its time-out edits | F10 `auc`(`n=20000`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n20000_auc_wo_hi | its 95% interval, upper | F12 hi | fixed:4 | B | |
| TO.fs_n20000_auc_wo_lo | its 95% interval, lower | F12 lo | fixed:4 | B | |
| TO.fs_n20000_dfpr_all | fresh-seed matched ΔFPR, n = 20,000, all edits | F10 `matched_dfpr`(`n=20000`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n20000_dfpr_all_hi | its 95% interval, upper | F12 hi | fixed:4 | B | |
| TO.fs_n20000_dfpr_all_lo | its 95% interval, lower | F12 lo | fixed:4 | B | |
| TO.fs_n20000_dfpr_wo | fresh-seed matched ΔFPR, n = 20,000, without | F10 `matched_dfpr`(`n=20000`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n20000_dfpr_wo_hi | its 95% interval, upper | F12 hi | fixed:4 | B | |
| TO.fs_n20000_dfpr_wo_lo | its 95% interval, lower | F12 lo | fixed:4 | B | |
| TO.fs_n20000_edits | fresh-seed's edits, n = 20,000, all edits | F10 `n_edits`(`n=20000`, `fresh_seed`, all) | int_commas | E | |
| TO.fs_n20000_removed | fresh-seed time-out edits removed, n = 20,000 | F9 `edits_removed`(`fresh_seed`, `n=20000`) | int | E | note the F10 cross-check passed |
| TO.fs_n2000_auc_all | fresh-seed AUC, n = 2,000, all | F10 `auc`(`n=2000`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n2000_auc_wo | the same, without | F10 `auc`(`n=2000`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n2000_dfpr_all | fresh-seed matched ΔFPR, n = 2,000, all | F10 `matched_dfpr`(`n=2000`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n2000_dfpr_wo | the same, without | F10 `matched_dfpr`(`n=2000`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n2000_edits | fresh-seed's edits, n = 2,000, all | F10 `n_edits`(`n=2000`, `fresh_seed`, all) | int_commas | E | |
| TO.fs_n2000_removed | fresh-seed edits removed, n = 2,000 | F9 (`fresh_seed`, `n=2000`) | int | E | |
| TO.fs_n2000p_auc_all | fresh-seed AUC, n ≥ 2,000 pooled, all | F10 `auc`(`n>=2000`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n2000p_auc_wo | the same, without | F10 `auc`(`n>=2000`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n2000p_dfpr_all | fresh-seed matched ΔFPR, n ≥ 2,000, all | F10 `matched_dfpr`(`n>=2000`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n2000p_dfpr_wo | the same, without | F10 `matched_dfpr`(`n>=2000`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n2000p_edits | fresh-seed's edits, n ≥ 2,000, all | F10 `n_edits`(`n>=2000`, `fresh_seed`, all) | int_commas | E | |
| TO.fs_n2000p_removed | fresh-seed edits removed, n ≥ 2,000 | F9 (`fresh_seed`, `n>=2000`) | int | E | |
| TO.fs_n200_auc_all | fresh-seed AUC, n = 200, all | F10 `auc`(`n=200`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n200_auc_wo | the same, without | F10 `auc`(`n=200`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n200_dfpr_all | fresh-seed matched ΔFPR, n = 200, all | F10 `matched_dfpr`(`n=200`, `fresh_seed`, all) | fixed:4 | E | |
| TO.fs_n200_dfpr_wo | the same, without | F10 `matched_dfpr`(`n=200`, `fresh_seed`, wo) | fixed:4 | E | |
| TO.fs_n200_removed | fresh-seed edits removed, n = 200 | F9 (`fresh_seed`, `n=200`) | int | E | |
| TO.fs_pooled_removed | fresh-seed edits removed, pooled | F9 (`fresh_seed`, `pooled`) | int | E | |
| TO.tcv_n20000_auc_all | training-CV AUC, n = 20,000, all | F10 `auc`(`n=20000`, `train_cv`, all) | fixed:4 | E | |
| TO.tcv_n20000_auc_wo | the same, without | F10 `auc`(`n=20000`, `train_cv`, wo) | fixed:4 | E | |
| TO.tcv_n20000_dfpr_all | training-CV matched ΔFPR, n = 20,000, all | F10 `matched_dfpr`(`n=20000`, `train_cv`, all) | fixed:4 | E | |
| TO.tcv_n20000_dfpr_wo | the same, without | F10 `matched_dfpr`(`n=20000`, `train_cv`, wo) | fixed:4 | E | |
| TO.tcv_n20000_edits | training-CV's edits, n = 20,000, all | F10 `n_edits`(`n=20000`, `train_cv`, all) | int_commas | E | |
| TO.tcv_n20000_removed | training-CV time-out edits removed, n = 20,000 | F9 (`train_cv`, `n=20000`) | int | E | |
| TO.tcv_n2000_removed | training-CV edits removed, n = 2,000 | F9 (`train_cv`, `n=2000`) | int | E | |
| TO.tcv_n200_removed | training-CV edits removed, n = 200 | F9 (`train_cv`, `n=200`) | int | E | |
| TO.tcv_pooled_edits | training-CV's edits, pooled, all | F10 `n_edits`(`pooled`, `train_cv`, all) | int_commas | E | |
| TO.tcv_pooled_removed | training-CV edits removed, pooled | F9 (`train_cv`, `pooled`) | int | E | |

## 6. Resampling and seeds

Only the TO interval tokens (class B) use replicates.
- **Unit and strata.** The evaluator's joint two-stage cluster bootstrap (`PREREG.md:814-817`, `:1123`): clusters are
  SCM instances; units within a drawn instance are the (`instance_id`, `namespace`, `draw`) cells of every evaluated
  loop of table `scm` (F11). Every edit takes its loop's cell multiplicity; one draw serves both gates, both readings
  and every stratum.
- **B** = 2,000 (B9's and the reading's setting, `PREREG.md:1539`; "one frozen-evaluator run at B9's settings, beside
  a 2,000-replicate all-edits run", `results/decisions.md:3873`).
- **Seed parts** (`docs/g3-interface.md:496-503`, section 6.1): generator
  `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32("bootstrap"), crc32("scm"), crc32("joint")]))`,
  crc32 being `zlib.crc32` of the UTF-8 text; seed string `20261016/bootstrap/scm/joint` (the string both original
  runs had to record, checked by the original). A fresh generator, used only for this W.
- **Draw order:** `docs/g3-interface.md` section 6.2 on the cells sorted as F11 says: instances grouped in order of
  first appearance; per replicate, when there is more than one instance one call `G.integers(0, I, I)` and the groups
  in that drawn order, then for each drawn group of size u one call `G.integers(0, u, u)`, adding 1 per drawn cell.
- **Interval method:** F12 (percentile; numpy's default linear quantile at q = 0.025 and 0.975 computed as
  (1 − 0.95)/2 and its complement; finite replicates only).
- **Undefined replicates:** NaN, left out of the interval and counted; the count goes in each B token's note.
- **Exact reproduction.** The written scheme fixes W exactly at the locked numpy (the original runs recorded numpy
  2.5.3, scipy 1.18.1, Python 3.12.15; the program records its versions), and the F10 quantities are sums of integer
  weights with 0/1 labels, so the replicates and the interval ends are expected to equal the original's: the B tokens
  are then judged by rule E. If W cannot be reproduced (a numpy whose `Generator.integers` differs), the program still
  uses the written parts with B = 2,000, and the comparator applies rule B's tolerances.
- **Consistency with the `gates` group.** The all-edits points and intervals for `fresh_seed` and `train_cv` are the
  same quantities the `gates` group computes from the same table and W (its C48/C49 fresh-seed and training-CV tokens
  at 3 decimals); a disagreement between the two programs points at one of them.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| Fresh-seed replays and training 5-fold CV runs (each unit's fit, prediction, time-out or error) | sandbox runs | the units' `status`, `failure_stage`, `failure_kind` and machine fields in `m2-fresh-seed`, `m2-train-cv`, `m3-real-fresh-seed`, `m3-real-train-cv` `units.jsonl`; the decides' `decisions.jsonl` |
| The LLM judge's calls and their parsing | LLM calls | `m2-judge`, `m3-real-judge` `units.jsonl` (`parse`) and `decisions.jsonl` |
| Occam's descriptions and reproductions, and their sandbox runs | LLM calls and sandbox runs | `m2-occam`, `m3-real-occam` `units.jsonl` (`kind`, `B`, status and failure fields) and `decisions.jsonl` |
| The proposals' code | LLM and control proposers | each attempt's `train.py` and its record's `executed_sha256`/`proposal_sha256` |
| The edit table: edit set, labels, resolved flags, the reference's score and decision, the stored gates' join, the clock flags | the shared first stage | `DIR_E/scm/edits.jsonl`, `loops.jsonl`, `table.json` (`docs/rederive/edits.md`) |
| The exact labels (T on private rows, δ) | oracle scoring on private rows | the records' `label`, `label_status`, `dT_ll`, through the edit table |
| B9's without-clock evaluator run (only its summary's hash is a token) | an evaluator run whose output file is the token's object | the committed `results/gates/m4-eval-scm-noclock-20261129/summary.json`, hashed as bytes (F7) |

## 8. The program's contract

Module `analysis/rederive/failures.py`, run as

```
uv run python -m analysis.rederive.failures --out DIR --part n100|h285
    [--raw-root results/raw] [--gates-root RAW/gates] [--loops-root RAW/loops] [--edits-out DIR_E]
    [--n100-part FILE --n100-part-sha256 HEX] [--clock-runs-scm RUN ...] [--clock-runs-real RUN ...]
    [--repo-root .] [--B 2000] [--try]
```

- **`--part n100`** (the N100, official for its tokens): computes F1-F3 on the four replay and CV runs (the N100
  tokens of section 5) and F8's flag list. Writes:
  - `DIR/n100-part.json` (section 3.5): written as JSON with sorted keys, indent 1, LF line ends; the console prints
    its sha256 for the transfer;
  - `DIR/values.json` with the N100 tokens in `values` and every other token in `not_computed` (reason "computed in
    the h285 part"), for an early comparison of those tokens on the N100;
  - `DIR/meta.json`.
- **`--part h285`** (the 285H, the final official run): requires `--n100-part` and `--n100-part-sha256` (refuses a
  mismatch, or a part file whose `try` is true in an official run). Computes F1-F4 on the judge and Occam runs, F5 on
  the two clock lists (defaults: section 3.3's lists), F6 and F10-F12 on `DIR_E/scm`, F7, and F9 from the part file's
  flag list. Copies the N100 tokens' values and notes from the part file (each note prefixed with the part's git
  commit). Writes `DIR/values.json` with every token, and `DIR/meta.json`.
- **`--B`**: default 2000; an official run refuses any other value.
- **`--try`**: N100 tries. Allows missing runs (the clock lists may name only the runs present, e.g. `m2-f1-grid`, or
  one pilot run per call), a records-only edit table (`not_computed` gates read as absent; tokens needing them go to
  `not_computed`), pin mismatches (recorded, not refused), other B, and, in part `h285`, computing the flag list
  locally from `--gates-root` when `--n100-part` is not given. Every output records `"try": true`; a try is never
  compared as official.
- **Official runs** refuse: a missing input; any pin mismatch of section 3.7 (except the flag list's, which is
  recorded); a table with a non-empty `not_computed` or `not_read`; any F1, F5, F6, F8 or F10 check; a token whose
  input is absent.
- **`DIR/values.json`**: `{"unit": "failures", "values": {<token id>: <unrounded number or string or null>}, "notes":
  {<token id>: <text>}, "not_computed": {<token id>: <reason>}}`, every token id of
  `docs/rederive/tokens/failures.json` in exactly one of `values` and `not_computed`. Integers as JSON integers; floats
  as Python's `repr` (exact round trip); `C56.sha256` as a string; never NaN or infinity (undefined is null with a
  note). Notes: for each B token, the count of undefined replicates left out; for each TO `removed` token, that F10's
  cross-check passed; for `C56.b9_removed_*`, the other strata's counts; for `C56.sha256`, the full hash and whether it
  equals the all-edits summary's; for the TO tokens, whether the flag list matched its pin; for `C54.fs_predict_to`
  and `C54.fs_train_to`, the names of the run's other machine pairs, if any.
- **`DIR/meta.json`**: git commit and dirty flag; the command; the part; `try`; every input file read, each with its
  path (relative to the repository root, or to the raw root when outside it) and sha256 (the gate run files; for the
  clock runs the F5-section digest per run beside its pin, not every train.py; `DIR_E/scm/edits.jsonl`,
  `loops.jsonl`, `table.json`, `DIR_E/meta.json`; the part file; the two hashed summaries); the edit program's git
  commit; the pin checks (expected, found, match); the flag list's sha256 and its pin check; the seed string, B and the
  number of cells; numpy, scipy and Python versions; start and end UTC; CPU seconds; each output file's sha256.
- **Optional output** (never compared, never read back): `DIR/clock.json` with every arm's F5 counts (with the
  done-loop split) per call; `DIR/exports/scm-timeout.npz` with one float64 array of length B per key
  `"<stratum>/<gate>/<all|without>/<metric>"` for `auc`, `matched_fpr`, `matched_fpr_ref`, `matched_dfpr`, for the
  main session's array check.
- **Console:** only fixed lines: the number of gate runs, loop runs, tables and token values written and of tokens
  not computed, and for each file written `wrote <path>` and `sha256 <hex> <path>`. Never a token value, a unit,
  failure, attempt or edit count, a share, an interval end or an AUC. A refusal prints one line `refused: <reason>` on
  stderr (naming no value, count, loop id, attempt or unit id) and exits with code 2, writing nothing.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`,
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads. It reads raw records only through code. It may use numpy and the
  standard library, and import from `harness/` and `bottomless/` (not `harness.runner` or `harness.gated`, which import
  `gates/`), and from `analysis/rederive/`.
- **Run time:** the clock scan reads every train.py of the SCM runs once (minutes); the replicates are 2,000 per
  stratum, gate and reading on one table (minutes). Each part fits in one call of under 25 minutes.

## 9. Off limits for the writer

- **The producing scripts and every module they import** from `analysis/`, `gates/`, `controls/`, `anchor/`, `real/`:
  `analysis/m4_failures.py`, `analysis/m4_filtered.py`, `analysis/timeout_sensitivity.py`, `analysis/post_freeze.py`,
  `analysis/replay_ops.py`, `analysis/b1_check.py`, `analysis/inference.py`, `analysis/loop_summary.py`,
  `analysis/mixed_model.py`, and everything else under `analysis/` but `analysis/rederive/`; all of `gates/`
  (`__init__.py`, `common.py`, `evaluate.py`, `replay.py`, `occam.py`, `judge.py`, `scores.py`, `paid.py`,
  `prereg.py`, `prompts.py`, `unfrozen.py`); `controls/`, `anchor/`, `real/`.
- **Tests:** all of `tests/` (among them `tests/test_timeout_sensitivity.py`; no replay is used here).
- **The target result folders:** `results/m4-failures/`, `results/m4-clock/`, `results/m4-timeout/` (its
  `flags.json` included); `results/gates/` (the program hashes the two files of section 3.6 as bytes; the writer never
  opens them); `results/raw/m4/` (the original's filtered inputs and `without.json`); `results/raw/gates-eval/`
  (copies and replicate exports); `results/raw/gates/g2-decide-20261101/` (it holds the original's flag list).
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.
- **The writer may read:** this sheet; `PREREG.md`; `PLAN.md`; `docs/` (in particular `docs/rederive/gates.md`
  sections 4 and 6, `docs/rederive/edits.md`, `docs/g3-interface.md` sections 6.1-6.3, `docs/g3-runbook.md`);
  `results/decisions.md` lines `3862-3863`, `3867-3876`, `5323-5327`, `8634-8638`, `10468-10530`, `10883-10887`, and
  the plan entry (its heading to the end of the file); `harness/`, `bottomless/`, `instances/`, `harness/configs/`. Its scripts may read the raw records
  of sections 3.2-3.3, the edit program's output and the part file, printing only counts of files, runs and tokens,
  field names, paths and sha256s.

## 10. Open points

1. **The split's assumptions.** The sheet assumes the 285H still holds `results/raw/gates/{m2-judge,m2-occam,m3-real-judge,m3-real-occam}`
   with the pinned files (the original 285H part read them there) and does not hold the replay runs' `units.jsonl`
   (the original built R28's replay part and the flag list on the N100). If the 285H also holds the four replay run
   folders with the pinned files, the whole group could run there in one call; the part file would then be a
   cross-check only.
2. **The clock arm's runs.** The token's key `F1/D1/K100/luna-flex [h285]` probably draws only on `m2-f1-grid` (SCM)
   and `m3-real-greedy` (real), but the sheet author could not confirm it without opening specs; the official count
   therefore reads every run of the original's lists on the 285H. An N100 try on `m2-f1-grid` alone is a logic check,
   not a match.
3. **`C56.sha256` is a file identity, not a statistic.** The program hashes the committed summary of B9's evaluator
   run; it does not re-run the evaluator. The substance behind the outline's sentence (the without-clock run equals
   the all-edits run) rests on F6's removed counts in every stratum, which the program notes; if any were non-zero,
   the identity of the two summaries could not hold and the main session should be told.
4. **Choices only the original's code settles** (marked in section 4): the F1 checks; counting a unit once per n it is
   listed at (stated in the original's summary as Claude's choice); Occam's per-decision counting in F4 (no
   de-duplication); the clock scan's class rule (any status other than `valid` counts as failed) and its counting of
   loops not done; the time-out flag list's machine refusal (only re-scaled 285H-to-N100 replays); the interval's
   finite-replicates rule and quantile method (as in the `gates` sheet's open point 1).
5. **The without reading in-table.** F10 drops g's key from its time-out edits instead of rewriting B6's copy and
   re-running an evaluator, which is equivalent under the edit program's join (`docs/rederive/edits.md` D11) and the
   unchanged cells. If a TO "without" token misses while its "all" twin matches, check the flag list (its sha256
   against the pin) before the statistic.
6. **Time-out edits outside the scm table.** The original required every removed row to be one of the evaluated
   edits (its count check would fail otherwise); F10's cross-check refuses in the same case. A refusal there means the
   flag list and the edit table disagree about the edit set, not a statistic.
7. **The N100 tries of R47 and TO** depend on every edit's record `sd_dV` being non-null (records-only
   `effect_size_k1`); otherwise the reference cannot be scored without arrays and those tokens stay `not_computed` in a
   try.
8. **The leak scan and the pins.** Section 3.7's sha256 pins are hex digests copied from the original runs' metas;
   some contain runs of three or more decimal digits, so a substring scan of this sheet for printed texts can match
   inside a digest. Such a match is a hex substring of a pin, not a value; the sheet states no result value.
