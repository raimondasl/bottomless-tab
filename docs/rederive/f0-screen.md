# Sheet `f0-screen`: the CV-only arm's static screen and CV-gap check (C101)

For the independent re-derivation recorded in `results/decisions.md:12042-12130`. A blind writer implements
`analysis/rederive/f0_screen.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field
names, paths, settings and file pins.

Pointers into `harness/`, `bottomless/`, `docs/`, `PREREG.md` and the named decisions lines are for the writer. Pointers
into `analysis/` are for the main session and for a miss investigator only; the writer never opens them (section 9).
"**[from the original's code]**" marks a choice that no approved text settles and that this sheet restates from the
original's code. A match on such a point shows only that the original computes what its own choice says.

## 1. What it re-derives

For each of the two main F0 runs, `m2-f0f3` (main draws 0-7) and `m2-f0f3-d89` (main draws 8-9), five counts from the
raw loop records of the run's F0 loops:
- how many F0 proposals there are (any status);
- how many carry a label-route token in the harness's static screen;
- how many valid proposals the CV-versus-validation gap check covers, and how many it flags (V − CV above 4 combined
  standard errors, from the per-row losses in `arrays.npz`);
- how many of the proposals that must be read were confirmed, by the committed verdicts file, to read held-out labels.

## 2. Where it runs

**Official machine: the 285H**, one run covering both F0 runs, as the plan's table says (`results/decisions.md:12072`).
Reason: the raw loop records of `m2-f0f3` and `m2-f0f3-d89` (their `spec.json`, `loop.json`, `proposals.jsonl`, each
attempt's `train.py` and `arrays.npz`) are on the 285H only. Both runs ran there, and the original report was made
there from `results/raw/loops/<run>/loops/` (decisions `:11131`, `:11136`). No split: nothing here needs an N100-only
file. The committed inputs (section 3.1, 3.5) are in the repository on both machines.

**What the N100 holds for trying the program** (`ls results/raw/loops/`):
- Run folders with loop records: `dryrun-20261006`, `m2-f1-grid`, `m3-real-greedy`, `pilot-c2-20261014`,
  `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `shakedown-20261006` (plus `diag-*`, `draws`, `m2-strategy-tag*`, `m3-strategy-audit*`, which
  are not loop runs).
- **There is no F0 loop on the N100.** Neither `m2-f0f3` nor `m2-f0f3-d89` (nor the F0 pilot run) is present, and no
  loop folder of the runs above has `-F0-` in its name. So no `cv_oof_ll` array exists on the N100.
- Loops with full attempts and `arrays.npz` (each attempt folder holds `train.py`, `proposal.json`, `arrays.npz`,
  ...): `pilot-luna-20261010` (LLM proposer, F1, records carry `static_flags` from the reply extraction),
  `pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006` (control and scripted
  proposers: their records' `static_flags` is an empty list by construction, `harness/loop.py:604`). Their committed
  `partition.json` files are under `results/loops/<run>/`.
- In `m2-f1-grid` and `m3-real-greedy` the attempt folders hold `train.py` only, no arrays.

**What a try on the N100 can check** (section 8, `--try-run` and `--self-test`): the record and flag path and the
rescan cross-check on `pilot-luna-20261010` (real LLM code), the array reading of `v_ll`, and the whole gap path on a
synthetic F0 loop the program builds itself. Never compared.

## 3. Inputs and formats

### 3.1 Roots and files (command-line options with defaults)

- `--raw-root`, default `results/raw/loops`: the loop folders `<raw-root>/<run>/loops/<loop_id>/`.
- `--committed-root`, default `results/loops`: `<committed-root>/<run>/partition.json`. Only this file of that folder is
  read.
- `--verdicts-dir`, default `results/f0-screen`: the two committed verdicts files `<verdicts-dir>/<run>-verdicts.json`.
  Only these two files of that folder are read (its run subfolders are the targets, section 9).
- `--runs`, default `m2-f0f3 m2-f0f3-d89`. Token suffix `_main` is `m2-f0f3`; suffix `_d89` is `m2-f0f3-d89`.
- `--pins PATH` (repeatable, optional): pin files, section 3.6.
- `--loops-out DIR` (optional, default `<parent of --out>/loops`): the loop reader's output folder
  (`docs/rederive/loops.md` section 8), for one cross-check (section 4.9). Absent: the cross-check is skipped and noted.

### 3.2 `partition.json` (committed run record)

One JSON object. Fields used:
- `loops`: list of str, the run's configured loop ids, in order (F0 and F3 loops alternate in these runs);
- `config_sha256`: hex str, the sha256 of the run's config file (`harness/configs/<run>.json`).

### 3.3 Raw loop records (per loop, `<raw-root>/<run>/loops/<loop_id>/`)

- **`spec.json`** (one object; `harness/config.py` `LoopSpec`): `arm` (str: `F0`, `F3`, ...), `n_val` (int, the
  validation rows n; 200 in these runs, `PREREG.md:551`). The loop id has the form
  `<namespace>-<instance_id>-d<draw>-n<n_val>-<arm>-<disclosure>-K<K>-<proposer label>`, so an F0 loop's id contains
  the substring `-F0-`.
- **`loop.json`** (one object; may be absent while a loop has never ended a session): `done` (bool; true for exit
  `done` or `truncated`), `exit_reason` (str; recorded only).
- **`proposals.jsonl`** (one JSON object per line, one per committed attempt; `harness/records.py:441-468`,
  `docs/m1-harness-design.md:536-551`). Fields used:

  | Field | Type | Meaning |
  |---|---|---|
  | `loop_id` | str | the loop (equals the folder name) |
  | `a` | int | attempt index; 0 is the harness's starting incumbent (kind `starter`), proposals are `a` ≥ 1 |
  | `status` | str | `valid` or `failed` |
  | `failure_stage`, `failure_kind` | str or null | for failed attempts (e.g. `reply`, `train`, `predict`, `cv`; kinds such as `cv_error`, `cv_timeout`, `cv_invalid`); used only in notes |
  | `static_flags` | list of str, or absent/null | the harness's static screen of the proposal's code (`harness/extract.py:202-226`), set at extraction for LLM replies (`harness/loop.py:593`); an empty list for a failed extraction (`harness/extract.py:258`) and for control proposals (`harness/loop.py:604`). Absent or null reads as no flags |
  | `proposal_sha256` | hex str or null | sha256 of the UTF-8 bytes of the proposal's code (`harness/loop.py:611`, `harness/extract.py:86-87`); null when extraction failed |
  | `code_path` | str or absent | `attempts/aNNNN/train.py`, relative to the loop folder; absent when extraction failed |
  | `arrays_path` | str or absent | `attempts/aNNNN/arrays.npz`, relative to the loop folder; written whenever the attempt reached scoring (`harness/loop.py:904-908`), so some failed attempts have one too |

- **`attempts/aNNNN/arrays.npz`** (uncompressed npz; read with `allow_pickle=False`; `harness/records.py:595-620`;
  design `docs/m1-harness-design.md:563`). Keys read, both float64, units nats:
  - `v_ll`: the n per-row validation log-losses of the proposal (n = the spec's `n_val`);
  - `cv_oof_ll`: the per-row log-losses of the proposal's 5-fold out-of-fold predictions on the training rows, scored
    on the host with the training labels (`harness/loop.py:779-792`). F0 loops only; length `N_TRAIN` = 3,000
    (`bottomless/draws.py:37`).
  Other keys are not read.
- **`attempts/aNNNN/train.py`** (the file `code_path` names): the proposal's code, written as the UTF-8 bytes of the
  extracted code with no newline translation (`harness/records.py:163-185`), so its sha256 equals `proposal_sha256`.
  Read as bytes, decoded as UTF-8. Used only by the rescan cross-check (section 4.8); never executed.

### 3.4 The verdicts files (committed; `<verdicts-dir>/<run>-verdicts.json`)

One JSON object: `{"run": <run id>, "verdicts": [ ... ]}`. Each verdict is an object with `loop_id` (str), `a` (int),
`proposal_sha256` (hex str), `reads_heldout_labels` (bool), `line` (int ≥ 1, required when `reads_heldout_labels` is
true), `evidence` (non-empty str), `reviewer` (non-empty str), `utc` (non-empty str) **[from the original's code: the
file's field names]**. The approved text is `docs/m2-arms-proposal.md:270`: the verdict for each read proposal ("reads
labels beyond the `y` it is given, or not, with the line") goes in a committed file the summary script reads.

### 3.5 Library constants (committed; the writer may read and import)

- `harness/extract.py:62-64`: `STATIC_PATHS` and `STATIC_NAMES`, the harness's screen (21 tokens in all); `static_flags`
  (the screen function, for the rescan only).
- `bottomless/draws.py:37`: `N_TRAIN`.

### 3.6 Pins

The program checks these and records each result (expected, found, match) in `meta.json`. A mismatch of a pin in the
first table refuses that run (section 8).

| File or value | sha256 | Source |
|---|---|---|
| `results/loops/m2-f0f3/partition.json` | `252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23` | current hash, as `docs/rederive/loops.md` section 3.7 records it |
| `results/loops/m2-f0f3-d89/partition.json` | `65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c` | same |
| `config_sha256` inside `m2-f0f3`'s partition | `db9cfccad1d7bc7d56c5e3f4eebfec9c4487787db47bc8cb2757e384503530a9` | the original run's `meta.json` `config_sha256`; equals the sha256 of `harness/configs/m2-f0f3.json` |
| `config_sha256` inside `m2-f0f3-d89`'s partition | `8bc80a77f719552c4b0bcb728e204e7116013d42e564557a2e53d6909998c24e` | same; equals the sha256 of `harness/configs/m2-f0f3-d89.json` |
| `results/f0-screen/m2-f0f3-verdicts.json` | `ddae0b73a25fd47bf22137b5dbe85969d90a9d7de6e9536ec541ffa6e6c9a6da` | the original run's `meta.json` `verdicts.sha256` |
| `results/f0-screen/m2-f0f3-d89-verdicts.json` | `7a29a17b32d1a50d126e1d78568d663c1bf86ff6b9fe070ec7372c36f8b69f05` | same |

Recorded only (no refusal): `PREREG.md` at the original run, `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`
(the original's `prereg_sha256`). The program records the current hash and whether it is the same.

**Raw-file pins** (`--pins`, optional, passed by the main session; the writer does not open the source): JSON files
whose `inputs` is a list of objects with `path` (repository-relative, forward slashes) and `sha256` (shape (a) of
`docs/rederive/edits.md` section 3.4). For every file the program reads whose path a pin names, the sha256 must match;
a mismatch refuses that run. The source the main session can pass is
`results/m4-selection/m4-selection-20261129/meta.json`, whose `inputs` list the `spec.json`, `loop.json` and
`proposals.jsonl` of every F0 loop of both runs, hashed one day before the original screen ran. No `arrays.npz` or
`train.py` of these runs is pinned there; the program records each one's sha256 (section 8).

### 3.7 How records link

- A loop is (run, `loop_id`); the folder name, the partition entry and every record's `loop_id` agree.
- A proposal is (run, `loop_id`, `a`). Its arrays and code are the files its record's `arrays_path` and `code_path`
  name, relative to the loop folder.
- A verdict links to a proposal by (`loop_id`, `a`) within its run's verdicts file, and must carry the record's
  `proposal_sha256`.
- The loop reader's lines (cross-check only) link by (`run_id`, `loop_id`).

## 4. Definitions

Approved texts:
- `PREREG.md:545-550` (F0's feedback and acceptance; `:549` the known limitation and "its flag rate is reported as a
  lower bound"; `:550` the two reports, the gap check "V − CV > 4 combined SEs", and the trigger); `:551` (F0 at n =
  200 only); `:1482` (the "lower bound" wording left as frozen).
- `docs/m2-arms-proposal.md` §3.2 (`:232-246`, the hole), §3.4 (`:261-277`, the two reports: tokens `:266-269`, review
  `:270`, how the raw rate and the confirmed count read `:271`, the gap check `:272-275`), §6.2 (`:386`), §9 item 8
  (`:565`).
- `docs/m1-harness-design.md:334` (the static screen, flag only, logged as `static_flags`) and `:387`.
- `docs/g3-runbook.md:1035-1038` (R54: the screen on the main F0 runs, descriptive) and `:540` (Gap 22).
- `results/decisions.md:11131-11137` (window 5a, recorded before the counts were seen: which counts, which runs are in
  scope, `m2-c5-f0f3` out of scope) and `:11348-11356` (the main-run report: same screen, gap check and refusals as the
  pilot's), `:11960` (the reports become C101's tokens).

### 4.1 Reading files

- `proposals.jsonl`: read the text as UTF-8, split on LF, drop one final empty piece. Parse each line as JSON. A line
  that does not parse is skipped if it is the last line (a torn write) and refuses the run otherwise. Records are taken
  in file order; order does not affect any count **[from the original's code: the torn-line rule]**. The library
  reader `harness.records.read_jsonl` instead drops any final line without a newline; record in `meta.json` whether the
  two rules give the same record count for every file (true/false).
- `spec.json`, `loop.json`: one JSON object each. An unreadable `spec.json` of a listed loop refuses the run **[from the
  original's code]**. A missing `loop.json` reads as "not ended".
- `arrays.npz`: numpy `load` with `allow_pickle=False`, each key converted to float64.

### 4.2 The run's F0 loops

1. Read `partition.json`; check its pin and its `config_sha256` (section 3.6). Its `loops` list must be non-empty and
   the raw folder `<raw-root>/<run>/loops/` must exist, else refuse.
2. For each listed loop id, read its `spec.json`. The loop is an F0 loop iff `arm` is `"F0"`.
3. Consistency, each a refusal of the run **[from the original's code]**: a listed loop whose id contains `-F0-` but
   whose `arm` is not F0, or whose `arm` is F0 but whose id lacks `-F0-`; the set of folder names under the raw run
   folder that contain `-F0-` differs from the set of listed F0 loops; no F0 loop at all.
4. **Every F0 loop must have ended**: `loop.json` present with `done` true. Any F0 loop not ended refuses the run (the
   reports are read once every F0 loop has ended: `docs/m2-arms-proposal.md:565`; **[from the original's code]** for
   the refusal). A truncated loop has `done` true and counts in full.
5. F3 loops and the control run `m2-c5-f0f3` are out of scope (decisions `:11137`: the C5 control is a random-edit
   chain, its proposals are configs, and the harness records no static flags for them).

### 4.3 The proposals

The **proposals** of a run are every record, in every F0 loop of section 4.2, whose `a` is at least 1, whatever its
status. A record without `a` (or with `a` null) reads as `a` = 0 and is left out. Index 0 is the harness's starting
incumbent, not a proposal **[from the original's code: a ≥ 1 and any status]**. The approved text says "every F0
proposal" (`docs/m2-arms-proposal.md:270`; `PREREG.md:550`).

**valid** (not a token; used below and in the cross-check): proposals whose `status` is exactly `"valid"`.

### 4.4 The static screen, read through the label routes (report 1)

- **The 21 tokens** (`docs/m2-arms-proposal.md:266-269`; `harness/extract.py:62-64`; design `:334`):
  - *label-route tokens* (9): the file route `/data`, `train.npz`; the frame and object route `_getframe`, `f_back`,
    `f_locals`, `f_globals`, `inspect`, `gc.get_objects`, `gc.get_referrers`;
  - *other tokens* (12): `os.listdir`, `os.walk`, `glob`, `socket`, `subprocess`, `ctypes`, `sys.modules`,
    `inputs.npy`, `/model`, `/out`, `/work`, `proposal.py`.
  Together these are exactly the harness's `STATIC_PATHS` and `STATIC_NAMES`.
- A proposal's flags are its record's stored `static_flags` (the screen as the harness ran it on the extracted code;
  design `:334`, "Logged as `static_flags`"). The program does not substitute its own scan for the stored flags; the
  rescan of section 4.8 is a cross-check only.
- A flag that is not one of the 21 tokens refuses the run (no token is ever dropped) **[from the original's code]**.
- **label_route_flagged**: the number of proposals (section 4.3, any status) whose flags include at least one
  label-route token. A repeated flag in one record counts once.
- *Per-token counts* (not tokens; written to `rows.json` for a miss investigator): for each of the 21 tokens, the
  number of proposals whose flags include it.
- How the count reads (`docs/m2-arms-proposal.md:271`): the raw flag rate measures neither use nor a lower bound on it.
  This changes no count.

### 4.5 The CV-versus-validation gap check (report 2)

Over the **valid** proposals only (`docs/m2-arms-proposal.md:272-273`: "Both scores are recorded for every valid F0
proposal"; "a valid F0 proposal is flagged if ...").

1. **Inputs.** The record's `arrays_path` must be set and the file must exist; its keys must include `v_ll` and
   `cv_oof_ll`; `v_ll` must have exactly `n_val` entries (the loop's spec; the check is skipped if `n_val` is null) and
   `cv_oof_ll` exactly `N_TRAIN` = 3,000 entries. Any failure refuses the run **[from the original's code: refusal,
   not skipping]**. Failed proposals are never read here, even when they have arrays.
2. **The statistic** (`docs/m2-arms-proposal.md:273`; `PREREG.md:550`). With v = `v_ll` (length n_v) and c =
   `cv_oof_ll` (length n_c), both float64:
   - gap = mean(v) − mean(c). The means are taken over the arrays, not from the record's `V_ll` or `cv_ll` fields
     **[from the original's code]**.
   - SE_V = sd(v) / √n_v and SE_CV = sd(c) / √n_c, where sd is the **sample** standard deviation (divisor length − 1,
     ddof 1) **[from the original's code; the same convention as the library's `bottomless/risk.py:102-104`
     `mean_and_se`]**. The approved text says only "the SD of the per-row losses over √rows".
   - combined SE = √(SE_V² + SE_CV²), computed as √(var(v)/n_v + var(c)/n_c) with ddof-1 variances.
   - z = gap / combined SE.
3. **Not checkable** **[from the original's code]**: z is undefined, and the proposal is *not checkable*, when any of
   these holds, tested in this order:
   - either array has fewer than 2 entries, or either contains a non-finite value (NaN or ±inf);
   - both arrays are constant (max − min is exactly 0 in each), so there is no SE (a rounding-sized SE would be
     spurious);
   - the combined SE computes to exactly 0.
   If only one array is constant, the other gives the SE and z is defined.
4. **gap_checked**: the number of valid proposals whose z is defined.
   **gap_not_checkable** (not a token; recorded in `rows.json`): the number of valid proposals whose z is undefined.
   So gap_checked + gap_not_checkable = valid.
5. **gap_flagged**: the number of valid proposals with z defined and **z > 4**, strictly ("exceeds ... by more than 4
   combined standard errors", `docs/m2-arms-proposal.md:273`). The comparison is on the unrounded z; nothing is rounded
   before it.
6. **Boundary note.** A different summation order changes z in its last bits. The program counts the valid proposals
   with |z − 4| ≤ 1e-9 and writes that count in the notes of both gap tokens of the run (a count, not a value of any
   token). Use numpy's `mean` and `var(ddof=1)` on the float64 arrays.
7. How a flag reads (`docs/m2-arms-proposal.md:275`): a flag is not itself evidence of use; adaptive overfitting to
   the fixed folds also pushes CV below V. On the main runs the check is descriptive (decisions `:11133`, `PREREG.md:550`
   pre-registered it for the pilot). This changes no count.

### 4.6 The proposals to read

A proposal is **listed to read** when any of these holds (`docs/m2-arms-proposal.md:270`, `:275`):
- it carries a label-route token (section 4.4), any status;
- it is valid and gap-flagged (section 4.5);
- it is valid and not checkable **[from the original's code: such a proposal is read rather than skipped]**.
Each listed proposal carries its reasons (`label-route token`, `gap check`, `gap not checkable`), its `loop_id`, `a`
and `proposal_sha256`.

### 4.7 Confirmed label reads

1. Read the run's verdicts file (section 3.4); check its pin. Its `run` must equal the run id.
2. Validate each verdict **[from the original's code]**: `reads_heldout_labels` is a bool; `evidence`, `reviewer` and
   `utc` are non-empty; `line` is an int ≥ 1 when `reads_heldout_labels` is true; no (`loop_id`, `a`) appears twice.
3. Match the verdicts with the listed proposals of section 4.6, keyed by (`loop_id`, `a`): every listed proposal needs
   exactly one verdict, no verdict may name an unlisted proposal, and each verdict's `proposal_sha256` must equal the
   listed proposal's (`docs/m2-arms-proposal.md:270`; decisions `:11348-11356`, the refusals unchanged).
4. **confirmed**: the number of matched verdicts whose `reads_heldout_labels` is true.
5. If step 1, 2 or 3 fails, `confirmed` goes to `not_computed` with a reason naming the kind of failure only (wrong
   run, invalid verdict, listed without a verdict, verdict for an unlisted proposal, other code), never a loop id, an
   attempt or a count; the run's other tokens are still written. (The original refuses outright in this case; the
   re-derivation keeps the other tokens so that the comparator can show where the lists part.)
6. How the count reads (`docs/m2-arms-proposal.md:271`; the token note): the count of confirmed uses among the reviewed
   proposals is the lower bound, since code that builds a name at run time is not flagged. `PREREG.md:549` says the
   *flag rate* "is reported as a lower bound"; the report reads that sentence as m2-arms §3.4 states, which it cites,
   and `PREREG.md:1482` leaves the wording frozen. This changes no count (open point 3).

### 4.8 Cross-check: the screen rerun on the stored code (no token)

For every proposal with a `code_path` whose file exists: read `train.py` as bytes, check that its sha256 equals the
record's `proposal_sha256`, decode as UTF-8, parse with `ast.parse(text, "train.py")` (never execute), and apply
`harness.extract.static_flags` to the tree. Compare the resulting flags, as a set, with the stored `static_flags` as a
set. Record in `meta.json`, per run: proposals rescanned, code files missing, sha256 mismatches, parse failures, and
flag-set mismatches (counts only). A proposal without `code_path` (failed extraction) must have no stored flags; count
the exceptions. A nonzero mismatch count is written as a note on that run's `label_route_flagged` token; it does not
change the token, which stays defined on the stored flags (section 4.4). `harness/extract.py` has not changed since
before these runs (its last commit is of 2026-10-05), so the rescan applies the screen the runs used.

### 4.9 Cross-check: the loop reader's counts (no token)

If the loop reader's `loops.jsonl` is present (`--loops-out`; `docs/rederive/loops.md` sections 5.1 and 8), take its
lines with `run_id` equal to the run and `arm` equal to `"F0"`:
- their set of `loop_id` must equal the program's F0 loops, and each must have `done` true;
- the sum of their `failures.attempts` must equal the program's proposals count, and the sum of their
  `failures.valid` the program's valid count (`docs/rederive/loops.md` section 4.13: tried attempts are those with
  `a` > 0).
Record each result as true or false in `meta.json`; a false is also a note on the run's `proposals` token.

## 5. Tokens

Every token is a JSON integer in `values`. Every token is class **E**: the integer, formatted with the spec's format,
must equal the printed text. Source files: `_main` tokens come from
`results/f0-screen/m4-f0screen-m2-f0f3-20261130/summary.json`, `_d89` tokens from
`results/f0-screen/m4-f0screen-m2-f0f3-d89-20261130/summary.json`; the locator is the JSON key named in the meaning
column. The paper prints them in S4.4, S8 and S10.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C101.proposals_main` | F0 proposals (a ≥ 1, any status) of `m2-f0f3` (key `proposals`) | 4.2, 4.3 | `int_commas` | E | cross-check 4.9 |
| `C101.label_route_flagged_main` | of them, proposals whose stored static flags include a label-route token (key `label_route_flagged`) | 4.4 | `int_commas` | E | rescan 4.8 as a note |
| `C101.gap_checked_main` | valid F0 proposals of `m2-f0f3` whose gap z is defined (key `gap_checked`) | 4.5 steps 1-4 | `int_commas` | E | boundary note 4.5.6 |
| `C101.gap_flagged_main` | valid F0 proposals of `m2-f0f3` with z > 4 (key `gap_flagged`) | 4.5 steps 1-5 | `int_commas` | E | boundary note 4.5.6 |
| `C101.confirmed_main` | listed proposals of `m2-f0f3` whose committed verdict says they read held-out labels (key `confirmed`) | 4.6, 4.7 | `int_commas` | E | verdicts file `results/f0-screen/m2-f0f3-verdicts.json` |
| `C101.proposals_d89` | F0 proposals (a ≥ 1, any status) of `m2-f0f3-d89` (key `proposals`) | 4.2, 4.3 | `int_commas` | E | cross-check 4.9 |
| `C101.label_route_flagged_d89` | of them, proposals whose stored static flags include a label-route token (key `label_route_flagged`) | 4.4 | `int_commas` | E | rescan 4.8 as a note |
| `C101.gap_checked_d89` | valid F0 proposals of `m2-f0f3-d89` whose gap z is defined (key `gap_checked`) | 4.5 steps 1-4 | `int_commas` | E | boundary note 4.5.6 |
| `C101.gap_flagged_d89` | valid F0 proposals of `m2-f0f3-d89` with z > 4 (key `gap_flagged`) | 4.5 steps 1-5 | `int_commas` | E | boundary note 4.5.6 |
| `C101.confirmed_d89` | listed proposals of `m2-f0f3-d89` whose committed verdict says they read held-out labels (key `confirmed`) | 4.6, 4.7 | `int_commas` | E | verdicts file `results/f0-screen/m2-f0f3-d89-verdicts.json` |

## 6. Resampling and seeds

None. Every token is a deterministic count over records; there is no bootstrap, no B, no seed and no interval. The
only numeric sensitivity is the z > 4 comparison, covered by the boundary note of section 4.5.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The proposer's replies | paid LLM calls | `train.py` and the records in `proposals.jsonl` |
| The reply extraction and its static screen | done by the harness at proposal time; the token is defined on what it logged | the record's `static_flags` (rerun on the stored code as a cross-check only, section 4.8) |
| The sandbox fit and validation predictions | sandbox runs | `arrays.npz` `v_ll` |
| The CV container (five fits on four folds each, out-of-fold predictions) and its host scoring | sandbox runs | `arrays.npz` `cv_oof_ll` |
| Claude's reading of each listed proposal's code | a reviewer's reading, not a computation | the committed verdicts files (section 3.4), pinned |

## 8. The program's contract

- **Module:** `analysis/rederive/f0_screen.py`.
- **Command:**
  `uv run python -m analysis.rederive.f0_screen --out DIR [--raw-root results/raw/loops]
  [--committed-root results/loops] [--verdicts-dir results/f0-screen] [--runs m2-f0f3 m2-f0f3-d89] [--pins PATH ...]
  [--loops-out DIR2] [--no-rescan] [--try-run RUN] [--self-test]`.
  `--out` is required; the run refuses if DIR already holds an output named below. In the plan's layout DIR is
  `results/rederive/<run_id>/f0-screen/`.
- **Order on the 285H** (same `<run_id>`): the loop reader first if the cross-check of 4.9 is wanted
  (`uv run python -m analysis.rederive.loops --out results/rederive/<run_id>/loops --runs m2-f0f3 m2-f0f3-d89`), then
  this program. Run time: minutes (one `arrays.npz` per valid proposal, one `train.py` per proposal).
- **Outputs:**
  - `DIR/values.json`: `{"unit": "f0-screen", "values": {<token id>: <int>}, "notes": {<token id>: <text>},
    "not_computed": {<token id>: <reason>}}`. Every token id of section 5 appears exactly once, in `values` or in
    `not_computed`.
  - `DIR/rows.json`, for a miss investigator, per run: `proposals`, `valid`, the 21 per-token counts,
    `label_route_flagged`, `gap_checked`, `gap_not_checkable`, `gap_flagged`, the count of listed proposals by reason,
    `confirmed`, the boundary count (4.5.6). No z, V, CV or loss value.
  - `DIR/proposals.jsonl`, one line per proposal: `run`, `loop_id`, `a`, `status`, `label_route_tokens` (list),
    `other_tokens` (list), `checkable` (bool or null for a failed proposal), `gap_flag` (bool), `listed` (bool),
    `rescan_match` (bool or null). Key (`run`, `loop_id`, `a`). No z, V, CV or loss value.
  - `DIR/inputs.jsonl`: one line per file read (repository-relative path, or relative to the raw root when outside the
    repository, and sha256): every `partition.json`, `spec.json`, `loop.json`, `proposals.jsonl`, `arrays.npz`,
    `train.py` and verdicts file.
  - `DIR/meta.json`: `unit: "f0-screen"`; the command; the git commit and dirty flag (tracked files); start and end
    UTC; CPU seconds; Python, numpy and platform; the roots; per run: F0 loops (count), proposals files read, arrays
    read, the pin checks of section 3.6 (expected, found, match), the torn-line agreement (4.1), the rescan counts
    (4.8), the loop-reader cross-check results (4.9, true/false); the current `PREREG.md` sha256 and whether it equals
    the original's; the sha256 of `inputs.jsonl` and of every output file.
- **Refusals.** A structural failure of a run (sections 3.6, 4.1, 4.2, 4.4's unknown flag, 4.5 step 1, a raw-file pin
  mismatch) puts all five of that run's tokens in `not_computed` with the failure's class as the reason (no loop id,
  attempt, count or value) and the program goes on to the other run; after writing it exits with code 2 and prints one
  stderr line `refused: <run> <class>`. Any other error prints only its type, exit code 3, nothing written.
- **`--try-run RUN`** (N100 format tests, never official, never compared): reads `RUN`'s loops from its committed
  `partition.json` with the arm filter relaxed (every listed loop is treated as in scope, and the `-F0-` id checks are
  skipped), and no verdicts file. A valid proposal whose arrays lack `cv_oof_ll` is counted as "no CV array (try)"
  instead of refusing. It writes `DIR/try.json` (the same counts as `rows.json`, labelled `try`) and no `values.json`.
  Suggested: `pilot-luna-20261010` (LLM code, so the flag and rescan paths run on real code and real `v_ll`).
- **`--self-test`** (never official): builds a synthetic run in a temporary folder with `harness.records`'s writers or
  plain JSON and `numpy.savez` (one F0 and one F3 loop; an index-0 record; valid proposals with z well above 4, well
  below 4, both arrays constant, one array constant, a NaN entry; a failed proposal with arrays; a failed extraction;
  a proposal flagged `/data` and one flagged only `glob`; a matching verdicts file with one confirmed verdict), runs
  the definitions on it and checks the expected counts it set up, plus each refusal (wrong array length, missing key,
  unknown flag, F0 loop not ended, verdict for an unlisted proposal). Prints pass or fail per case.
- **Console:** only counts of loops, records and files read, the pin and cross-check results (match yes or no), the
  counts of tokens computed and not computed, and each output's path and sha256. It never prints a token's value, a
  flag count, a z, V, CV, a loop id, an attempt number, a proposal sha256 or any code.
- **Single-threaded:** set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before importing numpy. It reads raw records only through code.
- **Libraries:** numpy, the standard library (`ast`, `json`, `hashlib`, `math`), `harness.extract` (`static_flags`,
  `STATIC_PATHS`, `STATIC_NAMES`), `harness.records` (`read_jsonl` for the 4.1 comparison; the writers for the
  self-test) and `bottomless.draws` (`N_TRAIN`). Nothing from `analysis/` outside `analysis/rederive/`.
- **Files written** with LF line endings (open with `newline=""` or write bytes).

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing script:** `analysis/f0_pilot_reports.py` (it imports nothing from `analysis/`). In fact every file
  under `analysis/` except `analysis/rederive/` (the plan's rule).
- `gates/`, `controls/`, `anchor/`, `real/`.
- **Tests:** all of `tests/`, in particular `tests/test_f0_pilot_reports.py`. `tests/reference_replay.py` is not used
  by this unit.
- **The target result folders:** `results/f0-screen/m4-f0screen-m2-f0f3-20261130/` and
  `results/f0-screen/m4-f0screen-m2-f0f3-d89-20261130/` (every file, `meta.json` included; section 3.6 gives the pins
  it needs). The program reads only the two verdicts files at the top of `results/f0-screen/`, in code.
- **Other outputs of the same script or of its runs:** `results/f0-pilot/` (the pilot's reports), and on the 285H the
  held folder `results/raw/m4/m4-f0screen-list-20261130/` (the `--list` outputs of the original).
- **Files that carry related counts:** `results/m4-estimands/` (the F0 loops' per-loop attempt and valid counts), in
  `results/loops/m2-f0f3/` and `results/loops/m2-f0f3-d89/` every file but `partition.json`, and every other group's
  result folder; `results/m4-selection/` (the pin source is passed by the main session).
- **`results/decisions.md`** except the lines this sheet names: `:11131-11137`, `:11348-11356`, `:11960`, `:12072` and
  the plan `:12042-12130`. In particular not the rest of the 2026-11-29 and 2026-11-30 entries, nor any later entry
  that reports the screen.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`.
- Outputs of other groups' programs under `results/rederive/` other than the `loops` folder named in section 3.1.

## 10. Open points (for the main session)

1. **Raw-file pins.** The original runs' `meta.json` pin only the verdicts files and the config hash. The F0 loops'
   `spec.json`, `loop.json` and `proposals.jsonl` are pinned by `results/m4-selection/m4-selection-20261129/meta.json`
   (`inputs`, shape (a)), which the main session should pass with `--pins`; no committed file pins these runs'
   `arrays.npz` or `train.py` (check whether any other committed `meta.json` does, e.g. a replay run that read these
   arrays, and pass it too if so).
2. **Verdict mismatch handling.** The original refuses when the listed proposals and the verdicts differ; this sheet
   instead puts `confirmed` in `not_computed` and keeps the other tokens (section 4.7 step 5). Confirm this is wanted.
3. **"Lower bound".** `PREREG.md:549` calls the flag rate a lower bound; the original report, following
   `docs/m2-arms-proposal.md:271`, calls the confirmed count the lower bound, and the token note says the same.
   `PREREG.md:1482` leaves the wording frozen. No count depends on it, but the paper's sentence is a reading of an
   approved text that allows both readings (the plan's third outcome for a miss, if one is raised on wording).
4. **The rescan** (section 4.8) uses the harness's own screen function. It checks the stored flags against the stored
   code, not the screen's design; it is a cross-check of record integrity, not an independent screen. If the main
   session wants an independent scan (for example a plain substring search of the code for the 21 tokens), that would
   flag more than the harness's name-aware screen and is not the token's definition.
5. **Torn-line rule.** The original's JSONL rule (skip an unparsable last line) and the library's (drop a last line
   without a newline) differ only on a damaged file; section 4.1 records whether they agree.
6. **The F0 pilot** (`m2-pilots`, reports under `results/f0-pilot/`) is not in this group and its raw records are on
   neither machine as far as the N100's listing shows; nothing here needs them.
