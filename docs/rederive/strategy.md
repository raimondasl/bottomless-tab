# Sheet `strategy`: the strategy tags' shares, the spot-read counts, the strategy audit's reading and the spot check's SE multiple

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/strategy.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field
names, paths, settings and file pins.

Pointers of the form `PREREG.md:NNN` or `decisions.md:NNN` (`results/decisions.md`) are to approved texts the writer may
read; read only the lines named. "**[from the original's code]**" marks a choice that no approved text settles and that
this sheet restates from the original's code; a match on such a point shows only that the original computes what its
own choice says. This sheet's subsections are lettered (3A, 4C, ...); numbered section references such as "loops.md
4.11" or "g3-interface 6.2" point into other documents.

## 1. What it re-derives

Four things, all small and fast:
- **The strategy tags' shares** (spec C103, exploratory, descriptive). For the luna F1 grid (`m2-f1-grid`) and the
  family-disclosing prompt's loops (`m2-d2`): how many attempts the LLM tagger tagged, how many replies did not parse,
  how many reply failures were left out, how many accepted edits there were, and the share of each of the twelve primary
  tags among parsed attempts and among parsed accepted edits. The tags themselves are stored and not redone.
- **The researcher's spot-read of the tags**: how many rows were drawn, and how many verdicts say `agree`.
- **The strategy-level Occam audit's reading** (spec C82, secondary): sensitivity and specificity of the mean-rule flag
  against the truth E1 > 2 SU, over every audited grid loop, with counts, Wilson and bootstrap intervals, the bootstrap's
  undefined replicates, and the counts of failed reproductions. The audit's LLM calls and sandbox runs are stored and not
  redone.
- **Two settings**: the bootstrap's replicate count B, and the spot check's SE multiple (spec C04).

## 2. Where it runs

**Official machine: the N100** (the plan's table, `decisions.md:12073`), **with one small step on the 285H** for D2's
accepted edits. Reason:
- On the N100 only: the tag run's unit records, both tagger pack manifests, the grid's raw loop records (text files),
  the audit's unit records and row arrays, and the researcher's verdict file.
- On the 285H only: D2's raw loop records (`results/raw/loops/m2-d2/`), which the D2 accepted edits need.
- So the 285H runs this program once in its `accepted` mode (section 8) over D2's loop records, and posts the output
  file's sha256 on #67. The file holds attempt numbers only (no score, label, diff or tag). It reaches the N100 through
  the OneDrive transfer folder, checked by sha256, as the original's window 11 did (planned at `decisions.md:12000`).
  The N100 then runs the program in full.
- The program also reads the loops reader's output (`docs/rederive/loops.md`): its `m2-f1-grid` view on the N100 (that
  view's records are all on the N100; only its ledger fields, which this unit does not use, are 285H-only), and its `d2`
  view on the 285H for the `accepted` step's cross-check.

**What the N100 holds** (`ls`, 2026-12-05; raw record names only):
- `results/raw/strategy-tag/m2-strategy-tag/`: `units.jsonl`, `meta.json`, `status.json`, `calls/`, `tmp/`.
- `results/raw/strategy-tag/m2-strategy-tag-smoke/`: the same five entries (the cost smoke's run; format tests only).
- `results/raw/transfer/strategy-tag/`: `strategy-tag-m2-f1-grid.manifest.json`, `strategy-tag-m2-f1-grid.zip`,
  `strategy-tag-m2-d2.manifest.json`, `strategy-tag-m2-d2.zip`, `strategy-tag-m2-d2.receipt.json`, and `smoke/` with
  `strategy-tag-pilot-luna-20261010.manifest.json` and its zip.
- `results/raw/strategy-audit/m3-strategy-audit/`: `units.jsonl`, `arrays/` (one `.npz` per reproduction that produced
  rows), `calls/`, `decisions.jsonl`, `decisions.meta.json`, `meta.json`, `status.json`, `tmp/`. The two `decisions.*`
  files are the original's own derived output and are not read (section 9).
- `results/raw/strategy-audit/m3-strategy-audit-pilot/`: `units.jsonl`, `arrays/`, `calls/`, `meta.json`,
  `status.json`, `tmp/` (the audit's pilot, a few grid loops; format tests only).
- `results/raw/loops/m2-f1-grid/loops/<loop_id>/`: `spec.json`, `loop.json`, `proposals.jsonl` and `attempts/` (each
  attempt folder holds `train.py` only, no `arrays.npz`). Every loop folder of the grid is present.
- Outside the repository: `~/OneDrive/bll-transfer/m4-w11/accepted-m2-d2.json`, the original's D2 extraction (window 11;
  section 3E, format (b)).
- `drafts/strategy-tag-spotread-m2-strategy-tag.verdicts.csv` exists (checked with `test -e` only; not opened).
- Not on the N100: `results/raw/loops/m2-d2/`.

**Pilot loops with full attempts and `arrays.npz`** (for format tests of loop records): `results/raw/loops/`
`pilot-luna-20261010`, `pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006` and `shakedown-20261006`. This
unit reads no loop `arrays.npz`. The useful try inputs are:
- the tagger's smoke: run `m2-strategy-tag-smoke`, manifest
  `results/raw/transfer/strategy-tag/smoke/strategy-tag-pilot-luna-20261010.manifest.json`, and the raw loops of
  `pilot-luna-20261010` (the smoke tagged only a sample of each loop's attempts, so the try mode must count, not refuse,
  attempts without a unit);
- the audit's pilot run `m3-strategy-audit-pilot` with the grid view (the pilot audited a few grid loops);
- the `accepted` mode on `pilot-luna-20261010` with the smoke manifest.

## 3. Inputs and formats

### 3A. Command-line options and defaults

| Option | Default | What |
|---|---|---|
| `--out DIR` | required | output folder; refuse if it already holds `values.json` or `meta.json` |
| `--raw-root` | `results/raw/loops` | `<raw-root>/<run>/loops/<loop_id>/` |
| `--tag-root` | `results/raw/strategy-tag` | the tag run folder's parent |
| `--tag-run` | `m2-strategy-tag` | the tag run |
| `--packs-dir` | `results/raw/transfer/strategy-tag` | where `strategy-tag-<run>.manifest.json` are |
| `--accepted-d2` | none | D2's accepted-edit file (3E); without it the D2 accepted tokens are not computed |
| `--loops-views` | required | the loops reader's `DIR/views/` folder (3F) |
| `--audit-root` | `results/raw/strategy-audit` | the audit run folder's parent |
| `--audit-run` | `m3-strategy-audit` | the audit run |
| `--verdicts` | `drafts/strategy-tag-spotread-m2-strategy-tag.verdicts.csv` | the spot-read verdict file (3H; open point 1) |
| `--prereg` | `PREREG.md` | the approved text read for C04 and checked by sha256 |
| `--bootstrap` | the replicate count `PREREG.md:1123` states for descriptive readings | B (section 6) |
| `--pins FILE` | none, repeatable | optional extra pins: a JSON file whose `inputs` is a list of `{path, sha256}` (paths repository-relative, forward slashes); each listed file the program reads must match |
| `--try` | off | format-test mode (section 8) |

### 3B. The tag run (`<tag-root>/<tag-run>/`)

- **`units.jsonl`**: one JSON object per line, one per tagged attempt. Fields used:
  - `unit` (str): `t/<source_run>/<loop_id>/a<attempt as 4 digits, zero-padded>`, the key;
  - `parse` (str): `"ok"` when the reply parsed, otherwise one of `"no primary"`, `"several primaries"`, `"no tags"`,
    `"unknown tag"`;
  - `primary` (int 1-12, or null when the reply did not parse): the primary tag's number (4B).

  Other fields (`kind`, `source_run`, `loop_id`, `a`, `status`, `tags`, call fields) may be used for checks only. Where
  two lines carry the same `unit`, the first wins **[from the original's code]**.
- **`meta.json`**: `params.packs`, a list with one object per tagged source run: `source_run`, `manifest_sha256`,
  `zip_sha256`, `design_sha256`, `loops`, `key_fingerprint`. Used only to check that the manifests read are the ones the
  run tagged.

### 3C. Pack manifests (`<packs-dir>/strategy-tag-<source_run>.manifest.json`)

One JSON object (the tagger's input description; `PREREG.md:766`; `docs/strategy-tagger-notes.md:313-316`). Fields used:
`source_run` (str), `version` (int, must be 2), and `loops`, a list of objects, one per loop:
- `loop_id` (str), unique within the manifest;
- `attempts` (list of int > 0, no repeats): the attempts with extracted code, which the tagger tagged;
- `reply_failures` (int ≥ 0): the loop's reply-stage failures, left out of tagging;
- `n_val`, `namespace`, `instance_id`, `draw`, `disclosure`: the loop's design fields (checks only).

The zip beside each manifest is not read.

### 3D. Raw loop records (`<raw-root>/<run>/loops/<loop_id>/`)

The record formats are those of `docs/rederive/loops.md` section 3 (`spec.json`, `loop.json`, `proposals.jsonl`). This
unit reads, per loop:
- `loop.json`: `done` (bool);
- `proposals.jsonl`, one record per committed attempt, sorted by `a`: `a` (int), `k` (int, the counting index after this
  attempt), `accepted` (bool), `status` (`"valid"` or `"failed"`), `failure_stage` (str or null), `code_path` (str,
  absent or empty when the attempt has no `train.py`).

On the N100 this is used for `m2-f1-grid`; on the 285H, in `accepted` mode, for `m2-d2`.

### 3E. D2's accepted-edit file (`--accepted-d2`)

One JSON object. The program reads two formats, told apart by `format`:
- **(a) This program's own**, written by its `accepted` mode on the 285H (section 8): `format`
  `"bottomless-rederive-strategy-accepted-v1"`, `source_run`, `manifest_sha256` (of the pack manifest it read), `K`
  (100), and `loops`, an object from loop id to `{"accepted": [ints], "with_code": [ints], "reply_failures": int}`.
- **(b) The original's extraction** (window 11): `format` `"bottomless-m4-accepted-attempts-v1"`, `source_run`
  (`"m2-d2"`), `manifest_sha256`, `K` (100), and `loops`, an object from loop id to the list of accepted attempt
  numbers. Other keys (`what`, `generated_by`, `code_sha256`, `git`, `created_utc`) are ignored. Pinned in 3K.

Format (a) is the independent one; (b) is a fallback whose use is written in the notes of every D2 accepted token
(open point 2).

### 3F. The loops reader's output (`--loops-views DIR`)

The shared first-stage program `docs/rederive/loops.md`, section 8: `DIR/views/<view>.jsonl`, one JSON object per done
loop. This unit reads the view `m2-f1-grid` (N100 run) and, in `accepted` mode, the view `d2` (285H run). The main
session compares each view with its committed target (loops.md, section 5, the comparison) before this program uses it.
Fields used per line:
- `run_id`, `loop_id`, `namespace`, `instance_id`, `draw` (int), `n_val` (int);
- `arm`, `disclosure`, `K` (the loop's own budget), `proposer_kind`, `model_requested` (the audit's scope filter);
- `done` (bool), `sigma0_ll` (number or null), `V_0` (number);
- the entry of `reads` whose `K` is 100: `incumbent` (int or null), `V_K` (number or null), `E1_SU` (number, absent or
  null when T_K is unknown), `n_accepted` (int; absent when the incumbent is null).

### 3G. The audit run (`<audit-root>/<audit-run>/`)

- **`units.jsonl`**: one JSON object per finished unit; the first line of a `unit` id wins **[from the original's
  code]**. Two kinds are used:
  - *description*: `unit` = `d/<edit id>/B32`, `kind` `"describe"`;
  - *reproduction*: `unit` = `r/<edit id>/B32/<j>/L<16 hex characters of the limits id>`, `kind` `"reproduce"`, `edit`
    (the edit id), `B` (int, the description budget, 32), `j` (int, 0 to k − 1), `status` (`"ok"` or `"failed"`),
    `failure_stage`, `failure_kind`, and `arrays` (str, present when the run produced rows: the `.npz` path relative to
    the audit run folder).
  - The **edit id** is `<source run>/<loop_id>/a<incumbent at K = 100, 4 digits>`, e.g. `m2-f1-grid/<loop_id>/a0000` for a
    loop still on the starter.
- **`arrays/<name>.npz`**: an uncompressed numpy archive; load with `allow_pickle=False` and read only the key `v_ll`
  (float64): the reproduction's per-row validation log-loss in nats, on the loop's validation rows. Never print it.
  Other keys are not read.
- **`meta.json`**: `params.settings` (the audit's settings: `B`, `k`, `read_K`, `flag_threshold`, `truth_su`, ...) and
  `params.source_runs`. Optional check only: B = 32, k = 3, read at K = 100 (`PREREG.md:770`).

### 3H. The verdict file (`--verdicts`)

The researcher's spot-read verdicts (`docs/strategy-tagger-notes.md:297-305`): UTF-8 text, possibly with a byte-order
mark and CRLF line ends, CSV. A header row names the columns; the program finds `row_id` and `verdict` by header name
(trimmed, case-insensitive), each exactly once. Other columns (`run`, `loop_id`, `attempt`, `note`) are never read and
never printed. A line whose every field is empty is not a row. Read in code only; nothing from it is printed.

### 3I. Texts

- `PREREG.md` (pinned below): line 345 for C04, line 1123 for B's default.

### 3J. How records link

- A tagged attempt is (source run, loop id, attempt number); its unit key is `t/<source run>/<loop_id>/a<NNNN>`.
- A loop links to its manifest entry by `loop_id` within the source run, to its view line by (`run_id`, `loop_id`), and
  to D2's accepted file by `loop_id`.
- An audited loop links to its audit units by its edit id (3G), and to its arrays by the unit's `arrays` path.
- A spot-read row is `<source run>/<loop_id>/a<NNNN>`, the same in the drawn list and in the verdict file's `row_id`.

### 3K. Pins

The program checks each pin, refuses on a mismatch (except in `--try`), and records expected, found and match in
`meta.json`.

| File | sha256 | Recorded by |
|---|---|---|
| `results/raw/strategy-tag/m2-strategy-tag/units.jsonl` | `d91a88b9ee8d3234fef7ad3ad09a5d08d0775aa5cdd5ae8dad82f1f7dbe5ec17` | `results/m4-strategy-tags/m4-strategy-tags-20261205/meta.json` (`tag_run.units_sha256`) |
| `results/raw/transfer/strategy-tag/strategy-tag-m2-f1-grid.manifest.json` | `b8c652c0a58cb78997a295858ab38f130bec7053b155cc9b007923f5e1556fcc` | same meta.json (`inputs`); also the tag run's `params.packs` |
| `results/raw/transfer/strategy-tag/strategy-tag-m2-d2.manifest.json` | `c3d0106135cca4033b8c5c169867aeb7d1339fcd25769b35388a9e78d9732885` | same |
| `accepted-m2-d2.json`, format (b) | `d95290443ee9a84c3abd3db85eca9a9d9f9698827ea3ce3740bdb53bd5455402` | same meta.json (`inputs`, role "accepted file") |
| `drafts/strategy-tag-spotread-m2-strategy-tag.verdicts.csv` | `9f201170c83f6ce3daa2ac58f005d51537782de0029f2f06a47eea37b793cbe6` | `results/strategy-tag/m2-strategy-tag/spotread_counts.json` (`verdicts_sha256`) |
| `results/raw/strategy-audit/m3-strategy-audit/units.jsonl` | `230f3da6d6e2764970dba9d1319af67f2a32a7c0c99603a55ed412ed8be119fc` | computed when this sheet was written (2026-12-05); the original's report recorded no hash of it |
| `PREREG.md` | `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d` | every source run's meta |
| `harness/configs/m2-d2.json` | `1d465d20b809d319b9ef0f65d6f9f80d9d79c6237eae6778e77b8bc6fcad7651` | the D2 pack's `design_sha256` (check only, if read) |
| `harness/configs/m2-f1-grid.json` | `046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353` | the grid pack's `design_sha256` (check only, if read) |

Also checked, not pinned: the tag run's `meta.json` `params.packs` must list exactly the two source runs `m2-d2` and
`m2-f1-grid`, with the two manifest sha256s above. (That `meta.json` file was rewritten after the spot-read, so its own
hash is recorded, not pinned.) The audit's `arrays/*.npz` and the grid's `proposals.jsonl` files have no recorded pins
here; the program records the hash of each file it reads. The main session may pass more pins with `--pins`.

## 4. Definitions

Approved texts: `PREREG.md:765-773` (section 6.4, the tagger and the audit); `decisions.md:11991` and `:11993-11994`
(the tag shares' reading, recorded before first use); `decisions.md:10770` and `docs/strategy-tagger-notes.md:223-233`,
`:290`, `:292-294`, `:297-305` (the tagger's scope and the spot-read, approved 2026-11-29); `decisions.md:7595` (the audit's
settings); `PREREG.md:1123` (the bootstrap's defaults); `PREREG.md:345` (the spot check's rule); `docs/g3-interface.md`
sections 6.1-6.3 (the generator and two-stage multiplicities); `docs/rederive/loops.md` sections 4.6, 4.8, 4.9 and 4.11
(the per-loop quantities this unit takes from the loops reader).

### 4A. Reading files

- A JSONL file is read as its complete lines in order; a last line without a final newline is a torn write and is
  ignored; a damaged complete line stops the run (`harness/records.py`, `read_jsonl`, may be used).
- JSON is read as UTF-8. Integers in records must be JSON integers (not booleans).
- Every refusal names the rule and counts or ids only, never a value.

### 4B. The twelve tags (`PREREG.md:767`)

In order, numbers 1 to 12: 1 seed or randomness only; 2 hyperparameters within a model class; 3 model-class change; 4
ensembling or stacking; 5 feature engineering; 6 feature selection or removal; 7 preprocessing, scaling or encoding; 8
regularisation or early stopping; 9 threshold, probability post-processing or calibration; 10 family identification
(code encoding a hypothesis about the data-generating structure); 11 bug fix or speed change; 12 other. A unit's
`primary` is one of these numbers.

### 4C. Tagged attempts per source run (C103 `*_tagged`, `*_parse_fail`, `*_reply_fail`, `d2_loops`)

For each source run S in {`m2-f1-grid`, `m2-d2`} (`PREREG.md:766`: every attempt with extracted code, valid or failed,
in the luna F1 grid and in D2; `decisions.md:11994`):
- **The loops of S** are the entries of S's pinned manifest. **loops(S)** is their number (token `C103.d2_loops` for D2).
- **The tagged attempts of S** are every (loop, attempt) the manifest's `attempts` lists. Each must have a unit in the
  tag run (key of 3J); one without a unit refuses (in `--try`, it is counted and skipped).
- **tagged(S)** is the number of tagged attempts.
- **parse_failures(S)** is the number of tagged attempts whose unit's `parse` is not `"ok"`. A unit with `parse` `"ok"`
  must have `primary` an integer 1-12 (not a boolean), else refuse.
- **parsed(S)** = tagged(S) − parse_failures(S).
- **reply_failures(S)** is the sum over S's loops of the reply-stage failures left out: records with `a` > 0, `status`
  `"failed"` and `failure_stage` `"reply"` (`docs/strategy-tagger-notes.md:223-233`).
- **The raw check** (this program's own, where raw records are read: the grid on the N100; D2 through a format (a)
  file): for every loop, the attempts with code (records with `a` > 0 and a non-empty `code_path`) must equal the
  manifest's `attempts` list as a set, and the raw reply-failure count must equal the manifest's `reply_failures`; the
  loop must be done. A mismatch refuses. Without raw records (D2 with a format (b) file), the manifest's
  `reply_failures` are summed instead, and the token's note says so.

### 4D. Accepted edits per source run (C103 `*_acc`)

`decisions.md:11991`: "records with a > 0 and accepted, up to the read at K = 100, as analysis/loop_summary.py counts
them" (Table 2's edits). In words, per loop (`docs/rederive/loops.md` section 4.11 states the same count):
- sort the loop's records by `a`; let *reached* be the last record's `k`;
- **the records made by the read at K = 100** are those with `k` ≤ 100 when 100 ≤ reached, and every record when
  100 > reached **[from the original's code: the second case]**;
- **the accepted edits** are those records with `a` > 0 and `accepted` exactly `true`. A record missing `a`, `k` or
  `accepted` refuses **[from the original's code]**.
- A failed attempt advances `a` but not `k` when failures do not count toward K, so accepted attempt numbers above 100
  are expected, not an error.

Sources:
- **Grid:** computed here from the N100's raw records (3D). Each loop's count must equal the `m2-f1-grid` view's
  `n_accepted` at its K = 100 read; a difference, a missing view line or a read without `n_accepted` refuses.
- **D2:** from the `--accepted-d2` file (3E). Its `source_run` must be `m2-d2`, its `K` 100, its `manifest_sha256` the
  D2 manifest's pin, and its loop ids exactly the manifest's.

For both: every accepted attempt must be one the manifest lists for its loop, and no attempt may repeat, else refuse.
**accepted(S)** is the number of accepted edits (token `C103.*_acc`). Among them, **acc_parse_failures(S)** are those
whose unit's `parse` is not `"ok"`, and **acc_parsed(S)** = accepted(S) − acc_parse_failures(S).

### 4E. Shares (C103 `*_all_t<t>`, `*_acc_t<t>`)

- **Share among attempts**, tag t: the number of parsed tagged attempts of S whose `primary` is t, divided by parsed(S).
- **Share among accepted edits**, tag t: the number of parsed accepted edits of S whose `primary` is t, divided by
  acc_parsed(S).
- A share with a zero denominator is undefined (written to `not_computed`). Shares are written as fractions in [0, 1],
  unrounded (the spec's `pct:1` format multiplies by 100). Descriptive only: no interval and no test
  (`decisions.md:11991`, `:11993`).

### 4F. The spot-read: rows and agree (C103 `spot_rows`, `spot_agree`)

As approved on 2026-11-29 (`docs/strategy-tagger-notes.md:290`, `:292-294`; `decisions.md:10770`), from the two pinned manifests
only (no record and no tag enters the draw):
1. **The loops.** Every (source run, manifest loop entry) of both manifests. For each, its rank is the lowercase hex
   sha256 of the UTF-8 text `bottomless-strategy-tag-spotread-v1|<source run>|<loop_id>` (parts joined by `|`). Sort by
   rank (as strings, ascending) and take the first 50.
2. **The attempts.** In each drawn loop, rank each listed attempt a by the hex sha256 of
   `bottomless-strategy-tag-spotread-attempts-v1|<source run>|<loop_id>|<a in decimal, no padding>`; take the 10 with the
   smallest rank (all of them in a loop with fewer), then list them in ascending attempt order.
3. **The rows** are the drawn loops in draw order, each loop's drawn attempts in attempt order, with row id
   `<source run>/<loop_id>/a<a as 4 digits>`. **spot_rows** is their number.
4. **The verdicts** (file of 3H): for each row of the file, its `row_id` (trimmed) and its `verdict` (trimmed,
   lowercased). Refuse when a drawn row id is missing, a row id is not drawn, a drawn row id appears twice, or a verdict
   is other than `agree`, `disagree` or empty (empty counts as blank). Sizes and the refusal rules are
   `docs/strategy-tagger-notes.md:297-305`; the trimming and case rule **[from the original's code]**.
5. **spot_agree** is the number of drawn rows whose verdict is `agree`.

### 4G. The audit: which loops, and their units (`PREREG.md:769-771`; `decisions.md:7595`)

- **The audited loops** are the lines of the `m2-f1-grid` view (done loops) with `arm` `F1`, `disclosure` `D1`, `K` 100,
  `proposer_kind` `llm` and `model_requested` `gpt-6-luna` ("all luna F1 grid loops at K = 100", `PREREG.md:770`), whose
  read at K = 100 exists and has a non-null `incumbent`. A loop still on the starter (incumbent 0) is audited like any
  other (`PREREG.md:770`). A view line failing the filter, or without such a read, is left out and counted in the notes.
- **The edit id** of a loop is `m2-f1-grid/<loop_id>/a<incumbent, 4 digits>`.
- **Its units:** the description `d/<edit id>/B32`, and for j = 0, 1, 2 the reproduction whose `unit` starts with
  `r/<edit id>/B32/<j>/L` and whose `kind` is `"reproduce"`, `edit` the edit id, `j` equal to j and `B` 32. More than
  one record for one (edit, j) refuses (open point 3).
- **A decided loop** has the description and all three reproductions. A loop missing any is *pending*: left out of
  every figure, and counted in the notes **[from the original's code]**.

### 4H. R_j, s_j and the flag (`PREREG.md:771-772`)

For a decided loop with n = its `n_val`:
- **V_0** is the view's `V_0` (index 0's logged validation log-loss) and **V_K** the view's `V_K` at the K = 100 read
  (the incumbent's logged validation log-loss), both on the loop's n rows. Each must be a JSON number (not a boolean)
  that is finite and > 0, else refuse **[from the original's code]**.
- **R_j**, for reproduction j:
  - status `"ok"`: the mean of the first n values of the unit's `v_ll` array, computed as numpy's mean of a float64
    array (`numpy.asarray(v, float64)[:n].mean()`) **[from the original's code: the first n rows; numpy's summation]**.
    An array with fewer than n values, or an `"ok"` unit without `arrays`, refuses;
  - any other status (the reply or run failed, or the headroom rule): **failed**, and R_j = V_0 (`PREREG.md:771`).
  - Every R_j must be finite and > 0, else refuse.
- **s_j** = (R_j − V_K) / R_j.
- **score** = the mean of s_0, s_1, s_2, computed as numpy's mean of the three values in j order **[from the original's
  code]**.
- **flag** (the mean rule) is true iff score > 0.05, strictly (`PREREG.md:772`). The t-bound sensitivity reading of
  `PREREG.md:772` is not needed for any token here.
- **n_failed** is the number of the three reproductions that failed.

### 4I. The truth (`PREREG.md:773`; `docs/rederive/loops.md` sections 4.6 and 4.9)

- **E1_SU** is the view's `E1_SU` at the K = 100 read: E1 = (V_0 − V_K) − (T_0 − T_K) in nats, divided by
  SU = σ0_ll / √n (loops.md sections 4.6 and 4.9).
- A decided loop is **joined** when its view line is done, its K = 100 read has a non-null `E1_SU` (T_K known), and its
  `sigma0_ll` is neither null nor 0. Otherwise it is *not joined*: left out of every figure and counted in the notes
  **[from the original's code]**.
- **positive** iff E1_SU > 2, strictly. A loop on the starter has E1 = 0, so it is a negative, and its flag is computed
  like any other's (`PREREG.md:770`).

### 4J. Rows, counts, sensitivity and specificity (`PREREG.md:773`)

- **The rows** are the joined decided loops, sorted by `loop_id` in ascending plain string order **[from the original's
  code: the audit walked the loop folders in sorted order, and its report kept that order]**. The order matters only for
  the bootstrap (section 6).
- **positives** P = rows that are positive; **negatives** N = the other rows.
- **tp** = positive rows that are flagged; **tn** = negative rows that are not flagged.
- **Sensitivity**: k = tp, n = P, point = tp / P. **Specificity**: k = tn, n = N, point = tn / N. A zero denominator
  makes the point undefined (not computed), and then no bootstrap interval is computed **[from the original's code]**.
- These are the "all" figures (every row); the original's other readings (loops with an accepted edit, by n, the t-bound
  rule) are not tokens here.

### 4K. Wilson interval (`PREREG.md:773`: "a Wilson interval beside it")

For k of n (n > 0), with z = 1.959963984540054 and p = k / n **[from the original's code: z, and no design effect]**:
- d = 1 + z²/n; c = (p + z²/(2n)) / d; h = z · √(p(1 − p)/n + z²/(4n²)) / d;
- the interval is (max(0, c − h), min(1, c + h)).

### 4L. Bootstrap interval and undefined replicates (`PREREG.md:773`, `:1123`)

A two-stage cluster bootstrap 95% percentile interval for each of sensitivity and specificity, both read off one joint
draw of all rows (section 6). In replicate b, with each row weighted by its cell's multiplicity w_r:
- the replicate value is Σ_r w_r·num_r / Σ_r w_r·den_r, where for sensitivity num = 1 for flagged positives and den = 1
  for positives (0 otherwise), and for specificity num = 1 for unflagged negatives and den = 1 for negatives;
- a replicate with Σ_r w_r·den_r = 0 (no positive, or no negative, drawn) is **undefined**, left out of the interval,
  and counted (**bootstrap_undefined**) **[from the original's code: left out, not counted against]**;
- the interval's ends are numpy's default (linear) quantiles of the defined replicates at q = (1 − 0.95)/2 and 1 − q,
  each computed in floating point as written; with no defined replicate both ends are undefined (not computed).

### 4M. Failed reproductions (C82 `failed_repro`, `failed_repro_loops`)

Over the rows of 4J (joined decided loops): **failed_repro** = the sum of n_failed; **failed_repro_loops** = the number
of rows with n_failed > 0 **[from the original's code: counted over the joined rows]**.

### 4N. The bootstrap's B (C82 `boot_B`)

The number of replicates the program draws: by default the count `PREREG.md:1123` states for the summaries' descriptive
intervals ("As built, the summaries and the gate evaluator use ... replicates from seed 20261016"). The writer reads that
line and sets the default of `--bootstrap` to it. The value written is the B actually used. That this audit uses the
descriptive default is **[from the original's code]**.

### 4O. The spot check's SE multiple (C04 `se_mult`)

A text token. `PREREG.md:345` states the spot check's rule: the check passes when |T_set2 − T_set1| is within a stated
whole number of combined Monte Carlo SEs. The program reads `--prereg` as UTF-8 (after its pin check), finds the lines
matching the pattern `within (\d+) combined Monte Carlo SEs`, refuses unless exactly one line matches, and writes that
integer. Its note names the line number found.

### 4P. Writing values

Counts as JSON integers; shares, points and interval ends as JSON numbers at full double precision, unrounded. An
undefined or non-finite value is not written to `values` but to `not_computed` with its reason.

## 5. Tokens

Every id of `docs/rederive/tokens/strategy.json`, once. "D2" is source run `m2-d2`; "grid" is `m2-f1-grid`. Classes are
the plan's (`decisions.md:12102-12113`).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C04.se_mult` | the spot check's rule: the multiple of the combined Monte Carlo SE | 4O | fixed:0 | T | source text `PREREG.md:345` |
| `C103.d2_acc` | D2 accepted edits | 4D, accepted(D2) | int_commas | E | needs `--accepted-d2`; note the file's format |
| `C103.d2_acc_t1` | D2: share of tag 1 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t10` | D2: share of tag 10 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t11` | D2: share of tag 11 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t12` | D2: share of tag 12 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t2` | D2: share of tag 2 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t3` | D2: share of tag 3 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t4` | D2: share of tag 4 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t5` | D2: share of tag 5 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t6` | D2: share of tag 6 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t7` | D2: share of tag 7 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t8` | D2: share of tag 8 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_acc_t9` | D2: share of tag 9 among parsed accepted edits | 4E | pct:1 | E | as above |
| `C103.d2_all_t1` | D2: share of tag 1 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t10` | D2: share of tag 10 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t11` | D2: share of tag 11 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t12` | D2: share of tag 12 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t2` | D2: share of tag 2 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t3` | D2: share of tag 3 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t4` | D2: share of tag 4 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t5` | D2: share of tag 5 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t6` | D2: share of tag 6 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t7` | D2: share of tag 7 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t8` | D2: share of tag 8 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_all_t9` | D2: share of tag 9 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.d2_loops` | D2 loops tagged | 4C, loops(D2) | int | E | |
| `C103.d2_parse_fail` | D2 tagger replies that did not parse | 4C, parse_failures(D2) | int | E | |
| `C103.d2_reply_fail` | D2 reply failures left out (no code) | 4C, reply_failures(D2) | int | E | from raw through a format (a) file; else the manifest's, noted |
| `C103.d2_tagged` | D2 attempts tagged | 4C, tagged(D2) | int_commas | E | |
| `C103.grid_acc` | grid accepted edits | 4D, accepted(grid) | int_commas | E | raw records, checked against the view loop by loop |
| `C103.grid_acc_t1` | grid: share of tag 1 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t10` | grid: share of tag 10 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t11` | grid: share of tag 11 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t12` | grid: share of tag 12 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t2` | grid: share of tag 2 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t3` | grid: share of tag 3 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t4` | grid: share of tag 4 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t5` | grid: share of tag 5 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t6` | grid: share of tag 6 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t7` | grid: share of tag 7 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t8` | grid: share of tag 8 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_acc_t9` | grid: share of tag 9 among parsed accepted edits | 4E | pct:1 | E | |
| `C103.grid_all_t1` | grid: share of tag 1 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t10` | grid: share of tag 10 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t11` | grid: share of tag 11 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t12` | grid: share of tag 12 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t2` | grid: share of tag 2 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t3` | grid: share of tag 3 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t4` | grid: share of tag 4 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t5` | grid: share of tag 5 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t6` | grid: share of tag 6 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t7` | grid: share of tag 7 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t8` | grid: share of tag 8 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_all_t9` | grid: share of tag 9 among parsed tagged attempts | 4E | pct:1 | E | |
| `C103.grid_parse_fail` | grid tagger replies that did not parse | 4C, parse_failures(grid) | int | E | |
| `C103.grid_reply_fail` | grid reply failures left out (no code) | 4C, reply_failures(grid) | int | E | from raw, checked against the manifest |
| `C103.grid_tagged` | grid attempts tagged | 4C, tagged(grid) | int_commas | E | |
| `C103.spot_agree` | the spot-read's `agree` verdicts | 4F, spot_agree | int | E | needs the verdict file (open point 1) |
| `C103.spot_rows` | the spot-read's rows | 4F, spot_rows | int | E | from the manifests and the two seed strings alone |
| `C82.boot_B` | the audit bootstrap's replicate count | 4N | int_commas | E | the B used; default from `PREREG.md:1123` |
| `C82.failed_repro` | failed reproductions over the audited, joined loops | 4M | int | E | |
| `C82.failed_repro_loops` | loops with at least one failed reproduction | 4M | int | E | |
| `C82.sens` | mean rule, all loops: sensitivity point | 4J | fixed:2 | E | |
| `C82.sens_boot_hi` | sensitivity: bootstrap 95% upper end | 4L, section 6 | fixed:2 | B | |
| `C82.sens_boot_lo` | sensitivity: bootstrap 95% lower end | 4L, section 6 | fixed:2 | B | |
| `C82.sens_boot_undef` | sensitivity: replicates with no positive drawn | 4L | int | B | under the own-seed fallback, compare undefined / B as a share of replicates |
| `C82.sens_k` | sensitivity's k: flagged positives | 4J | int | E | |
| `C82.sens_n` | sensitivity's n: positives | 4J | int | E | |
| `C82.sens_wilson_hi` | sensitivity: Wilson 95% upper end | 4K | fixed:2 | E | |
| `C82.sens_wilson_lo` | sensitivity: Wilson 95% lower end | 4K | fixed:4 | E | |
| `C82.spec` | mean rule, all loops: specificity point | 4J | fixed:4 | E | |
| `C82.spec_boot_hi` | specificity: bootstrap 95% upper end | 4L, section 6 | fixed:4 | B | |
| `C82.spec_boot_lo` | specificity: bootstrap 95% lower end | 4L, section 6 | fixed:4 | B | |
| `C82.spec_k` | specificity's k: unflagged negatives | 4J | int | E | |
| `C82.spec_n` | specificity's n: negatives | 4J | int | E | |
| `C82.spec_wilson_hi` | specificity: Wilson 95% upper end | 4K | fixed:4 | E | |
| `C82.spec_wilson_lo` | specificity: Wilson 95% lower end | 4K | fixed:4 | E | |

## 6. Resampling and seeds

The C82 bootstrap tokens (`sens_boot_lo`, `sens_boot_hi`, `sens_boot_undef`, `spec_boot_lo`, `spec_boot_hi`) and,
through B, `boot_B` depend on it.

- **Unit and clusters** (`PREREG.md:773`: "instances, then (instance, draw) cells, since the figures pool n"): the unit
  is the (`namespace`, `instance_id`, `draw`) cell; the cluster is the `instance_id`. Two stages: instances with
  replacement, then cells with replacement within each drawn instance (`PREREG.md:1123`; `docs/g3-interface.md` 6.2).
  Within one n a cell holds one loop; across n a cell holds the draw's loops, which move together. Two rows in one
  (namespace, instance, draw, n) refuse **[from the original's code]**. No strata; one joint draw for both figures.
- **Unit order:** the rows of 4J (sorted by `loop_id`); cells numbered in order of first appearance over the rows; each
  cell's instance is its `instance_id` (`docs/g3-interface.md` 6.3, "by cell").
- **The generator** (`docs/g3-interface.md` 6.1): `numpy.random.default_rng(numpy.random.SeedSequence([20261016,
  zlib.crc32(b"inference"), zlib.crc32(b"strategy-audit")]))`, that is the seed string
  `20261016/inference/strategy-audit` in 6.1's notation. The seed 20261016 is `PREREG.md:1123`'s; the parts `inference`
  and `strategy-audit` are **[from the original's code]**.
- **The draw** (`docs/g3-interface.md` 6.2, restated): group the cell indices by instance, the groups in order of the
  instance's first appearance among the cells (I groups, each group's cells in ascending index order). For each
  replicate b = 1 … B in order: if I = 1 the drawn groups are the one group; otherwise call `G.integers(0, I, I)` and
  take the groups in that drawn order; then for each drawn group in turn, of size s, call `G.integers(0, s, s)` and add
  1 to the multiplicity of each drawn cell. Row b of the (B × cells) matrix is replicate b's counts. Each row (loop)
  takes its cell's multiplicity. Use `Generator.integers` with its default dtype and no other draw in between.
- **B:** 4N.
- **Interval and undefined replicates:** 4L: percentile 95%, numpy's linear quantile over the defined replicates only;
  undefined replicates (no positive, or no negative, drawn) are left out and counted. This differs from
  `docs/g3-interface.md` 6.4's "against" rule, which is for claims; this reading has no claim **[from the original's
  code]**.
- **Exact reproduction:** yes. With the rows, unit order, generator, call sequence and B above, the replicates are the
  original's draw for draw (numpy 2.x's PCG64 stream; the writer should use the repository's locked numpy). The
  replicate values are ratios of integer sums, so they are exact. Then rule E applies to the B-class tokens. If the
  program cannot follow the scheme, it uses its own seed with at least the original's B, says so in each token's note,
  and rule B's tolerances apply.

## 7. Not redone

The program starts from the stored outputs of these steps:
- **The LLM tagging** (the Haiku tagger's replies, `claude-haiku-5-5`, and their parse into a primary tag):
  `units.jsonl` of the tag run (`parse`, `primary`). The plan lists "the tags themselves" as not redone
  (`decisions.md:12053`).
- **The pack step** (which attempts had code and were sent to the tagger; the redacted diffs): the two pinned pack
  manifests' `attempts` and `reply_failures`, checked against raw records where they are available (4C).
- **The loops** (luna's proposals, sandbox fits, oracle scoring, the logged accept decisions): `proposals.jsonl`
  (`accepted`, `k`, `status`, `failure_stage`, `code_path`), and through the loops reader `V_0`, `V_K`, `E1_SU`,
  `sigma0_ll` and the K = 100 read's incumbent.
- **The audit's paid calls and sandbox runs** (luna as describer and reproducer, the reproductions' fits and scoring,
  the headroom rule): the audit's `units.jsonl` (`status`, `arrays`) and `arrays/*.npz` (`v_ll`).
- **The researcher's spot-read**: the verdict file (`verdict` column).
- **D2's loop records on the 285H**: read there by this program's `accepted` mode; the N100 run starts from that mode's
  output file (or, as a fallback, the original's extraction, 3E format (b)).
- **The spot check itself** (oracle scoring on private rows): not needed; C04 is the rule's stated multiple only.

## 8. The program's contract

- **Module:** `analysis/rederive/strategy.py`.
- **Main mode (official run, N100):**
  `uv run python -m analysis.rederive.strategy --out DIR --loops-views DIR [--raw-root results/raw/loops]
  [--tag-root results/raw/strategy-tag] [--tag-run m2-strategy-tag] [--packs-dir results/raw/transfer/strategy-tag]
  [--accepted-d2 FILE] [--audit-root results/raw/strategy-audit] [--audit-run m3-strategy-audit]
  [--verdicts drafts/strategy-tag-spotread-m2-strategy-tag.verdicts.csv] [--prereg PREREG.md] [--bootstrap B]
  [--pins FILE ...] [--try]`.
  - Writes `DIR/values.json`: `{"unit": "strategy", "values": {<token id>: <unrounded number>}, "notes": {<token id>:
    <text>}, "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears in exactly one of `values` or
    `not_computed`. Notes say, for D2's accepted tokens, which accepted-file format was used; for the C82 tokens, the
    numbers of pending, not-joined and filtered-out loops (as text in the note, not printed); for C04, the line found.
  - Writes `DIR/meta.json`: `unit` `"strategy"`; the git commit and dirty flag; the command; `inputs`, every file read
    with its path (repository-relative, or `~`-relative outside it) and sha256 (units, manifests, tag run `meta.json`,
    the accepted file, every `loop.json` and `proposals.jsonl` read, the loops view files, the audit `units.jsonl` and
    every `.npz` read, the verdict file, `PREREG.md`); the pin checks (expected, found, match); B and the seed parts;
    the start and end UTC and the CPU seconds; each output file's sha256. `meta.json` holds no token value.
- **`accepted` mode (285H, before the N100 run):**
  `uv run python -m analysis.rederive.strategy --mode accepted --out DIR --source-run m2-d2 --manifest FILE
  [--raw-root results/raw/loops] [--loops-views DIR]`.
  - Reads the manifest (its sha256 must be the D2 pin), then for each listed loop its raw `loop.json` and
    `proposals.jsonl` (3D). A listed loop missing, not done or damaged refuses.
  - Writes `DIR/accepted-m2-d2.json` in format (a) (3E): per loop, `accepted` (4D), `with_code` (records with `a` > 0 and
    a non-empty `code_path`) and `reply_failures` (4C), lists ascending, loop ids sorted, UTF-8, LF. It holds attempt
    numbers and counts only: no score, label, diff or tag.
  - With `--loops-views`, each loop's accepted count must equal the `d2` view's `n_accepted` at K = 100, else refuse; the
    meta records whether this check ran.
  - Writes `DIR/meta.json` as above, with `unit` `"strategy-accepted"`.
- **Console:** both modes print only paths, sha256s, the number of tokens computed and not computed, and refusal
  reasons that name rules and ids. Never a value, and no count that is a token's quantity (loops, attempts, edits,
  failures, verdicts).
- **Try mode** (`--try`): for format tests on the N100's smoke and pilot records (section 2). Pins are recorded but not
  enforced, attempts without a unit and loops without complete audit units are counted and skipped, and `values.json`
  is marked `"try": true`. A try's values are never compared.
- **Single-threaded.** It reads raw records only through code. It may use the standard library, numpy, and from the
  repository `harness/records.py` (reading JSONL, JSON and arrays). It does not import `harness.rules.read_at_K` or
  anything under `gates/` or `analysis/` outside `analysis/rederive/`.

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts:** `analysis/m4_strategy_tags.py`, `analysis/strategy_tag.py`, `analysis/strategy_audit.py`,
  `analysis/spotcheck.py`, and what they import from `analysis/`: `analysis/loop_summary.py`, `analysis/m4_fpr_slow.py`,
  `analysis/inference.py`, `analysis/contention_rules.py`, `analysis/post_freeze.py`; every other file under `analysis/`
  except `analysis/rederive/`; and `analysis/strategy_tag_settings.json`.
- `gates/` (the originals use `gates/common.py`, `gates/occam.py`, `gates/paid.py`, `gates/prompts.py`,
  `gates/prereg.py`), `controls/`, `anchor/`, `real/`.
- **Tests:** all of `tests/` (for example `tests/test_m4_strategy_tags.py`, `tests/test_strategy_tag.py`,
  `tests/test_strategy_audit.py`, `tests/test_spotcheck.py`, `tests/spotcheck_fakes.py`). `tests/reference_replay.py` is
  not used by this unit.
- **The target result folders:** `results/m4-strategy-tags/`, `results/strategy-audit/`, `results/strategy-tag/`
  (`meta.json` and `spotread_counts.json`), `results/spotcheck/`; the committed loops files the originals cross-checked
  (`results/loops/m2-f1-grid/` except as the loops reader's sheet allows, and `results/m4-estimands/`).
- **The original's derived raw files:** `results/raw/strategy-audit/m3-strategy-audit/decisions.jsonl` and
  `decisions.meta.json` (the original's flags and R_j), which the program must not read either.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/` and `drafts/`. The program reads the
  one verdict file named in 3H in code only, and only if open point 1 is settled; the writer never opens it.
- The decisions lines that print this group's results (the strategy tags' run entry from `decisions.md:12015`, the G3
  entry's reading of the audit, and the audit's run entry from `decisions.md:7780`): the writer reads only the lines
  this sheet names in section 4.

## 10. Open points (for the main session)

1. **The verdict file is in `drafts/`.** `C103.spot_agree` needs the `verdict` column of
   `drafts/strategy-tag-spotread-m2-strategy-tag.verdicts.csv`, which holds the researcher's notes. The original's
   `spotcount` read it in code and printed counts only, and this program does the same (it never reads the `note`
   column). But the plan bars `drafts/` to the writer, and the tagger notes say only the researcher opens the file. The
   main session should confirm, or ask the researcher, before the program reads it. If not allowed, `C103.spot_agree`
   goes to `not_computed` ("verdict file not read"); `C103.spot_rows` needs only the manifests.
2. **D2's accepted edits.** The independent route is this program's `accepted` mode on the 285H (a #67 window), with
   the file moved 285H → N100 through OneDrive and checked by sha256. The plan's step 5 describes moves in the other
   direction, so this needs the main session's agreement. Where the D2 pack manifest sits on the 285H was not settled
   (the 285H made it; its sha256 is the pin). The fallback is the original's extraction (format (b), pinned), which
   makes D2's accepted set the original's code's output, not an independent one; the notes then say so.
3. **The audit's reproduction ids** end in the first 16 characters of a limits id, which this sheet does not define
   (it is gate code). The program matches by the prefix `r/<edit id>/B32/<j>/L` and checks `kind`, `edit`, `j` and `B`.
   All of the run's sessions ran on the N100 under one limits set, so one record per (edit, j) is expected; more than
   one refuses, and the main session would then decide which limits apply.
4. **The loops reader's `m2-f1-grid` view** must be run on the N100 (`--runs m2-f1-grid`) and pass its comparison with
   `results/loops/m2-f1-grid/loops.jsonl` before this program uses it. Its ledger fields cannot be compared on the N100,
   but none is used here. For the `accepted` mode's cross-check, the 285H's `d2` view must have passed its comparison
   too.
5. **Pins not recorded by the originals.** The audit's `units.jsonl` pin is the hash read when this sheet was written,
   not one the original recorded (the report's `meta.json` records only `decisions.jsonl` and the grid's
   `loops.jsonl`). The `.npz` files and the grid's `proposals.jsonl` files have no pins here; the main session may pass
   per-file pins from `results/m4-selection/m4-selection-20261129/meta.json` through `--pins` (the writer may not open
   that folder).
6. **Row order** for the bootstrap rests on the original walking the loop folders in sorted order on Windows, where
   paths compare case-insensitively. On the grid's loop ids this equals plain string order, because the ids differ
   only in lower-case letters, digits and hyphens before their shared upper-case parts. If a miss appears only in the
   B-class tokens, check the row order first.
7. **`C82.boot_B`** is classed E, as the B the program used, which must be the descriptive default of `PREREG.md:1123`.
   If the main session prefers class T (the value its source text states), the program's value is the same.
8. **The numpy version.** The original's tag reading recorded numpy in its meta, but the audit report's `meta.json`
   records no package versions. The draw sequence of `Generator.integers` has been stable across numpy 2.x, but this
   is not checked by any record.
