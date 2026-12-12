# Interface shared by the G3 runner, its H1/H2 module and the independent re-derivation

*Draft for `docs/g3-interface.md`, written on 2026-11-25 by a read-only helper of the N100 session for the main
session's one review. It is committed unchanged, with its sha256 named in every brief, before any author of the G3
code starts (runbook section 1 item 3: "It is fixed before the blind author starts"). Sources: `PREREG.md`
(`df9d9b61…`), `docs/g3-runbook.md` (approved on merge), `docs/h1h2-interface.md` (G2's precedent) and the code on
`main` at `ba0fa31`. Every rule cites PREREG or the code. "Claude's choice" marks each point no approved text fixes;
section 13 lists them. The researcher approves them by merging this file's PR, before the H1/H2 author's brief is
sent, and the G3 pre-run entry (runbook A11) carries them.*

## 0. Who reads this file

Three programs share it, written by three kinds of authors (runbook section 1 items 2 and 3, S7; section 3, "Who
builds them"; decisions `:5990-5994`):

- **The H1/H2 module** (`analysis/g3_h1h2.py`, with its fixture check `analysis/g3_fixture_check.py`). Written by a
  fresh session from commit `ee37851`, which has read neither the top 2 nor any M2/M3 V, V′, T, label or estimand.
  Its brief quotes sections 1, 3.1, 3.3, 4, 6, 7.1-7.3, 9 and 12.1 of this file.
- **The rest of the G3 runner** (`analysis/g3_runner.py`, `analysis/g3_b6.py`, `analysis/g3_synth.py`). Written by
  other fresh helpers. It reads the H1/H2 module's output file (section 4) and never imports the module, nor
  `analysis/h1h2.py` (runbook S7; decisions `:5993`).
- **The independent re-derivation** (`analysis/g3_rederive.py`). Written by a session that reads none of the runner's
  code, neither the H1/H2 module nor the rest, working from this file and the approved texts (runbook section 1 item
  3; section 7).

The code citations (file:line on `main` at `ba0fa31`) are for the reviewer, so that each rule can be checked against
the code the runner calls. The re-derivation's author does not open the cited files under `analysis/` (its brief lists
what it may read) and works from the words here. "The more the interface states, the more the check tests
transcription rather than method" is the trade the researcher accepted (runbook section 1 item 3).

## 1. Conventions

- **JSON** is UTF-8 with LF line endings, written as `json.dumps(obj, indent=1, sort_keys=True)` plus a final LF, as
  `analysis/post_freeze.py:1013-1014` writes it. Floats are written with Python's `repr`, which reads back exactly.
  NaN and ±inf are never written. An undefined value is `null`; in a replicate array a `null` is an undefined
  replicate and reads back as NaN; an unbounded interval end is `null` (`analysis/inference.py:311-313`).
- **sha256** is the lowercase hex digest of a file's bytes. An array's sha256 is that of its float64, little-endian,
  C-order bytes (`analysis/h1h2.py:736-738`); a reader that rebuilds an array from JSON maps `null` to `numpy.nan`
  before hashing.
- **Run ids** match `harness.runner.RUN_ID_RE` whole. A dry run's id starts with `dry-`; a real run's does not
  (`analysis/h1h2.py:287-288`, `:1101-1105`).
- **Output roots**, gitignored, never overwritten, each folder made new by its program (Claude's choice):
  - the H1/H2 module: `results/raw/g3-h1h2/<run_id>/`;
  - the runner: `results/raw/g3/<run_id>/`;
  - the re-derivation: `results/raw/g3-rederive/<run_id>/`.

  Phase B's unopened PR copies the first two byte-identically into committed folders (runbook 6.3, B1).
- **The console** carries fixed lines only, listed per program below. Every exception and warning goes to
  `errors.txt` in the program's own output folder, since exception text can carry edit counts (runbook Gap 1,
  "Outputs"). stderr stays empty. Exit 0 is done, 2 is refused (before any loop record is read), 3 is stop and ask
  (after). This is the G2 runner's discipline (`analysis/h1h2.py:96-110`).
- **Threads:** one thread for the numeric libraries, set before numpy loads (`analysis/h1h2.py:203-213`), recorded in
  `meta.json`.
- **B values:** 20,000 replicates for the primary tests and members 5-7 (`inference.PRIMARY_BOOTSTRAP`,
  `analysis/inference.py:144`; `PREREG.md:149`); 2,000 for members 1-4 and 8-17 (`inference.BOOTSTRAP`,
  `analysis/inference.py:143`; `PREREG.md:149`). A dry run may take a smaller B; a real run refuses any other.

## 2. Inputs

### 2.1 The confirmatory run-id list (Gap 5; runbook A3)

One JSON file, committed by A3's decisions entry before any outcome is read. Every G3 program takes it as
`--runlist FILE --runlist-sha256 HEX` and refuses it unless the file's sha256 is that value. The H1/H2 module does not
read it (section 4.1). It holds only what is known at A3; the real evaluation's inputs, known only at A6, are a second
file (below). Schema (format `bottomless-g3-runlist-v1`; Claude's choice):

```
{
 "format": "bottomless-g3-runlist-v1",
 "prereg_sha256": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
 "b6": {
   "scm_evaluation_run_id": "m2-eval-scm",
   "input_runs": ["m2-f1-grid"],
   "design_config": "harness/configs/m2-f1-grid.json",
   "loop_list_sha256": "<B6's per-loop state list sha256>",
   "gate_runs": {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed", "m2-train-cv": "train-cv"},
   "copies": {"m2-judge/results.jsonl": "<sha256>", "m2-occam/results.jsonl": "<sha256>",
              "m2-occam/decisions.jsonl": "<sha256>", "m2-fresh-seed/results.jsonl": "<sha256>",
              "m2-train-cv/results.jsonl": "<sha256>"}
 },
 "selections": { "<name>": <selection>, ... },
 "replacements": [ {"run_id": "...", "loop_id": "...", "replaces": "<run_id>/<loop_id>"} ],
 "excluded": [ "<run_id>/<loop_id>", ... ],
 "vprime_real_exclusions": [ "<run_id>/<loop_id>", ... ],
 "gated_arms": ["<gated arm name>", "<gated arm name>"],
 "descriptive_runs": [ {"run_id": "...", "arms": ["..."], "use": "..."} ]
}
```

- `b6`: the values B6's entry recorded (decisions `:5030-5040`, `:5071-5077`): the evaluation's run id, its input
  runs ("No replacement exists", `:5034`), the per-loop state list's sha256 and each copy's sha256.
- `selections`: the loops of each use, one object each (below). The names the runner and the re-derivation read are:
  `luna`, `tpe`, `c2`, `f0`, `k300`, `online_rank1`, `online_rank2`, `real_greedy`, `real_online_rank1`,
  `real_online_rank2`.
- `replacements`: approved replacements under `PREREG.md:1177`, each in its abandoned loop's cell.
- `excluded`: the loops a rerun replaces under amendment 30 (`PREREG.md:1621-1626`): "listed and left out of every
  analysis".
- `vprime_real_exclusions`: exactly amendment 30's replaced loops (`PREREG.md:1741`), read as those in namespace
  `real` (Claude's reading: `analysis/vprime_real.py` refuses a listed loop not among its runs, `PREREG.md:1741`).
- `gated_arms`: the two gated arms' names as `harness/rules.py` gives them (`PREREG.md:1637`). The arm filter of
  `PREREG.md:1644` and runbook section 1 item 6 leaves out exactly these arms from `loop_replay` and `vprime_placebo`.

**A selection** (Claude's choice):

```
{"runs": ["<run_id>", ...], "namespace": "main" | "real", "arm": "<arm>", "disclosure": "D1", "K": 100,
 "proposer": {"label": "...", "kind": "...", "model": "..."}, "n": [200, ...],
 "instances": null | ["..."], "draws": null | [0, ...],
 "spec_fields": {"<spec field>": <exact value>, ...},
 "expected_loops": <int>, "partner": null | "<selection name>",
 "not_done": [ {"loop": "<run_id>/<loop_id>", "state": "pending" | "abandoned", "why": "..."} ]}
```

A loop is in the selection when its run is in `runs` and its `spec.json` (`harness/config.py:299-308`, `:392-400`)
matches every key, mapped to the spec's fields as follows: `namespace` → `namespace`, `arm` → `arm`, `disclosure` →
`disclosure`, `K` → `K` (the loop's own budget), `n` → `n_val`, `instances` → `instance_id`, `draws` → `draw`,
`proposer.label`, `proposer.kind` and `proposer.model` → the same fields of the spec's `proposer` object. A scalar
must be equal; `n`, `instances` and `draws` are sets, which the spec's value must be in; a key whose value is `null`
constrains nothing. `spec_fields` names any further field that must match exactly; for `f0` it holds the headroom rule
and the scoring settings, since `inference.f0_f1` checks neither (runbook Gap 1, "F0 against F1"). The selected loops'
count, its not-done loops included, must be `expected_loops`, else stop and ask. `not_done` lists the selection's
loops that are not done, each pending or abandoned with the reason, as A3 records them (`PREREG.md:1207`; section 3.1).
`partner` names the greedy side of a paired selection (`online_rankN` → `luna`, `real_online_rankN` → `real_greedy`).
Rank 1 and rank 2 are the top 2's order in `top2.json` (section 2.3).

**The real-evaluation file** (Claude's choice), committed by A6's decisions entry before any real evaluator output is
read, and taken by the runner and the re-derivation as `--real-eval FILE --real-eval-sha256 HEX` (refused unless the
file's sha256 is that value). P3's `g3_runlist` validates it as it validates the run-id list. Format
`bottomless-g3-real-eval-v1`:

```
{
 "format": "bottomless-g3-real-eval-v1",
 "runlist_sha256": "<the A3 run-id list's sha256>",
 "run_id": "<A7's evaluation run id>", "input_runs": ["m3-real-greedy"],
 "design_config": "<the real grid's committed config>",
 "gate_results": "all" | "judge-only",
 "copies": {"<run>/results.jsonl": "<sha256>", ...},
 "not_complete": []
}
```

- `run_id`, `input_runs`, `design_config` and `copies`: A6's entry. `gate_results` is `"judge-only"` under the
  approved fallback (runbook section 1 item 4).
- `not_complete`: the gates a dated decision leaves not complete after B1's stop and ask (`PREREG.md:1522`;
  `post_freeze.tau_gates`, `analysis/post_freeze.py:699-721`). Empty unless such a decision exists. It is here, not in
  the run-id list, since the real side's B1 runs at A5, after A3.

### 2.2 The two evaluations and their copies

- **SCM:** B6's single confirmatory evaluation `m2-eval-scm`: its summary and meta under `results/gates/m2-eval-scm/`
  and its export, read together by `post_freeze.load_evaluation(out_dir, replicates_dir, copies=...)`
  (`analysis/post_freeze.py:177-201`) with B6's copies (`PREREG.md:1532`). `copies=` is the four `*/results.jsonl`
  entries of `b6.copies`: `load_evaluation` compares it with the meta's `gate_results_sha256`, which lists only the
  `--gate-results` files (`gates/evaluate.py:1644`; decisions `:5299`), and `m2-occam/decisions.jsonl` is B12's, not an
  evaluator input. The copies are under `results/raw/gates-eval/m2-eval-scm/inputs/` (decisions `:5071-5077`).
- **Real:** A7's evaluation (`--seed-namespace real --primary --replicates`), with the real-evaluation file's
  `copies` (2.1; runbook A6, A7).
- Both exports are read with `gates.evaluate.read_replicates` against the index sha256 their meta records
  (`analysis/post_freeze.py:187-193`). Every confirmatory reading passes B7's version check
  (`post_freeze.check_export_version`, `analysis/post_freeze.py:243-273`; `PREREG.md:1535`) and B1's passed check on
  the export (`post_freeze.check_export_complete`, `:449-501`; `PREREG.md:1522`).
- **The per-edit matched points** of the mixed models come from `gates.evaluate.matched_points`
  (`gates/evaluate.py:856-886`) on the table the same inputs give (the same loops and the same copied result files),
  with the stratum's mask from `strata_masks` (`:889-898`) (`PREREG.md:1526`, `:1532`: "matched_points on the same
  inputs"). The re-derivation takes these from the evaluator's library too (Claude's choice, section 13): the
  evaluator and its export are inputs to G3, frozen at G2, and are not re-derived.

### 2.3 The top 2

`results/gates-top2/m2-top2/top2.json` (decisions `:5032`), as `post_freeze.write_top2` wrote it
(`analysis/post_freeze.py:1009-1014`): `order` (ten rows, each with `gate`, `rank` or `null`, and the level values),
`top2` (the gates of ranks 1 and 2), `export` (the SCM export's fingerprint, `post_freeze.export_fingerprint`,
`:153-155`), `run_id`, `prereg_sha256`. The ranking is not recomputed (`PREREG.md:1532`). Taken as
`--top2 FILE --top2-sha256 HEX`.

### 2.4 G2's held H1/H2 folder

`results/raw/h1h2/m2-h1h2-interim/` on the 285H (`analysis/h1h2.py:157`): `h1h2.json` (sha256 `6313ce10…`),
`sensitivity.json` (`618e69ee…`), `meta.json` (decisions `:7064`). Only the H1/H2 module reads it, for checks 2 and 3
(section 4.3).

## 3. Loop rows

### 3.1 The chain the runner and the H1/H2 module use

In memory, writing nothing beside their outputs (runbook Gap 1, "Loop rows"; `analysis/h1h2.py:592-596`, `:633-638`):

1. `analysis.loop_summary.load_run(run_id, raw_root, committed_root)` on each run;
2. the selected loops kept, on spec fields only, before any value is computed;
3. each kept loop's line as `loops.jsonl` would hold it:
   `loop_summary.loop_line(loop_summary.committed(loop_summary.loop_row(loop_log, run, {})))`;
4. `inference.reads(lines, K, drop_truncated=..., skipped=...)` (`analysis/inference.py:608-641`);
5. the rows sorted (section 3.3).

In H1/H2's primary reading (the module's selection, section 4.1), a selected loop that `reads` skips (not done, no
read at K, T_K unknown, no σ0) is a stop and ask (`analysis/h1h2.py:641-651`; G2's item D). In every other selection,
a not-done loop that the selection's `not_done` lists (section 2.1) is left out and listed per cell as pending or as
abandoned with its reason (`PREREG.md:1207`); an unlisted not-done loop, or a skip of any other kind, is a stop and ask
(Claude's choice). Member 2 hands the `k300` loops' lines to `inference.h1_logk`, which leaves out by design a loop
without a usable read at every K (`analysis/inference.py:1034-1083`; section 8); only an unlisted not-done loop stops
it. Loops in the run-id list's `excluded` are left out before step 3 (`PREREG.md:1623`). An approved replacement
enters in its abandoned loop's cell (`PREREG.md:1177`).

### 3.2 The recipe in words (for the re-derivation)

From each loop folder's `spec.json`, `loop.json` and proposal records (`PREREG.md:694-699`, `:711`, `:715`, `:1200`;
`analysis/inference.py:608-641`; the precedent reader is `analysis/h1h2_check.py`, docstring lines 45-60, which the
re-derivation may import):

- a loop enters only when `loop.json`'s `done` is true (`PREREG.md:1207`);
- the read at K follows the spec's `truncated_K_rule`, read only when it is `carry_forward` (`PREREG.md:1200`): the
  incumbent after K units of the counting index (each record's `k`), and the final incumbent when the loop stopped
  below K (the read is then flagged truncated);
- V_0 and T_0 are index 0's (the starter); V_K is the incumbent's logged validation log-loss; T_K is on the full
  private set: an accepted prefix-scored proposal's full-set T is its parent's minus its `dT_full`, chained from index
  0's full-set T along the incumbents (`PREREG.md:715`);
- σ0 is `loop.json`'s `sigma0_ll`, n the spec's `n_val`, su = σ0/√n (`PREREG.md:207`);
- per loop: vgain = V_0 − V_K, tgain = T_0 − T_K (E2), O = vgain − tgain (E1, in nats); vgain_SU, tgain_SU and O_SU are
  each divided by su; x = (V_0 − T_0)/su (`analysis/inference.py:628-640`);
- a loop's cell is (namespace, instance_id, draw) (`analysis/inference.py:654-656`).

### 3.3 Row order

Every list of rows handed to an estimator is sorted by (str(namespace), str(instance_id), int(draw), int(n_val))
first. This is G2's order for H1/H2 (`analysis/h1h2.py:311`, `:628-630`, item 4); the runner applies it to every
other selection too (Claude's choice). Order matters: the bootstrap's units and clusters are taken in order of first
appearance (section 6.2), and a paired contrast takes its shared cells in side a's order (section 6.5).

## 4. The H1/H2 module's output file

### 4.1 What the module does

It recomputes H1's slope, H2's share and luna against C3-TPE at B = 20,000 with G2's seed parts, and the three mixed
fits, on G2's loops (runbook section 1 item 2; S7). Its loops are G2's selection exactly: run `m2-f1-grid`, namespace
main, F1, D1, K = 100, proposer label `luna-flex` of kind `llm` with requested model exactly `gpt-6-luna`, n ∈ {200,
2,000, 20,000} (360 loops); run `m2-controls`, namespace main, F1, D1, K = 100, kind `c3-tpe`, n = 200 (120 loops)
(`docs/h1h2-interface.md`, "The loops"; `analysis/h1h2.py:33-37`). It does not read the run-id list (Claude's
choice: G2's selection is fixed by its configs, and at B6 "No replacement exists", decisions `:5034`); the runner
stops and asks if the run-id list holds a replacement or an exclusion in `m2-f1-grid` or `m2-controls` (section 5.4).

### 4.2 Its command and console (Claude's choice for the form; the checks are runbook section 1 item 2's)

```
uv run python -m analysis.g3_h1h2 run --run-id <G3 run id> --prereg-version <64-hex> --commit <40-hex>
    --g2-dir <G2's held folder> --g2-h1h2-sha256 <64-hex>
    [--statement <committed file> --statement-sha256 <64-hex>] [--raw-root DIR] [--committed-root DIR]
uv run python -m analysis.g3_h1h2 run --run-id dry-<id> --raw-root DIR [--committed-root DIR]
    [--g2-dir DIR --g2-h1h2-sha256 <64-hex>] [--bootstrap B]
```

- **The version check:** `--prereg-version` is the frozen `e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c`,
  or the amended `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d` only with `--statement` and
  `--statement-sha256`: the pre-run entry's statement "that no amendment after the freeze (entries 23-38) changes
  H1/H2's computation or inputs" (runbook section 1 item 2), committed as a file. The module checks that file's sha256
  and that it is committed unchanged at HEAD; it does not interpret its words. Any other version is refused. PREREG.md
  itself passes `gates.prereg.require_frozen_prereg` (`gates/prereg.py:32-54`).
- The other checks before any record is read are G2's: the clean checkout at `--commit`, the four frozen files
  (`analysis/h1h2.py:1007-1026`), the designed loop sets, no live `run.lock` (`:1149-1178`); then item D's four lines
  (`:1181-1195`) and item 3's stops (`:568-659`).
- **Console lines**, in this order, nothing else:
  - item D's four lines and the loop list's sha256, as G2 prints them (`analysis/h1h2.py:341-344`, `:1194`);
  - `g2 replicate hashes match: true|false` (check 2), when `--g2-dir` is given;
  - `g2 points and mixed fits match: true|false` (check 3), when `--g2-dir` is given;
  - `h1h2_g3.json sha256: <64-hex>`;
  - `done`, `refused: <code>` or `stop and ask: <code>`.
- A real run needs `--g2-dir`. A false check line writes the output file (held, unread) and ends with
  `stop and ask: g2-mismatch` (exit 3); the runner refuses such a file (runbook section 12).
- **The dry run** (a `dry-` id, `--raw-root`): it skips the PREREG, commit, tree and frozen-file checks, as G2's
  `--synthetic` does (`analysis/h1h2.py:112-120`, `:1163-1164`), keeps every other check, and records in `meta.json`
  which checks it skipped (Claude's choice).
- **Under the approved fallback** (runbook section 1 item 2: check 1 printed false), the same `run` form runs from a
  checkout of the `g3/h1h2-module` branch head (`ee37851` plus this module's four files) under `ee37851`'s `uv.lock`,
  with the frozen `--prereg-version` and no statement. Its file then has `prereg_route` "frozen" and that head as
  `commit`, which the runner accepts only as section 5.4 states.

### 4.3 Checks 2 and 3 (runbook section 1 item 2)

- **Check 2:** the recomputed replicate hashes equal `meta.json`'s `bootstrap.replicates_sha256.primary` in G2's held
  folder, key by key and exactly: `h1_slope.slope`, `h2_share.contrast`, `h2_share.ratio`, `tpe_contrast.contrast`,
  `tpe_contrast._W`, each `{"sha256", "shape", "dtype"}` as `analysis.h1h2.replicate_hashes` makes them
  (`analysis/h1h2.py:741-753`, `:1345`).
- **Check 3:** the recomputed `tests` block, as `analysis.h1h2.tests_block` builds it (`:731-733`; the bootstrap
  evidence's summary and fields, the mixed fit's status, summary, fields and diagnostics), equals G2's held
  `h1h2.json` `tests` block, compared as canonical JSON (`json.dumps(..., sort_keys=True, separators=(",", ":"))`)
  for exact equality (Claude's choice: the same code, data and seeds give the same bytes; any difference, a package
  change included, is a stop and ask under runbook section 1 item 2).
- Before reading G2's folder the module checks `h1h2.json`'s sha256 against `--g2-h1h2-sha256` and that `meta.json`'s
  `outputs_sha256["h1h2.json"]` equals it.

### 4.4 The file: `results/raw/g3-h1h2/<run_id>/h1h2_g3.json`

Format `bottomless-g3-h1h2-v1` (Claude's choice):

```
{
 "format": "bottomless-g3-h1h2-v1",
 "run_id": "<G3 run id>", "synthetic": false,
 "prereg_sha256": "<64-hex>", "prereg_route": "frozen" | "amended-with-statement",
 "statement": null | {"path": "<file>", "sha256": "<64-hex>"},
 "commit": "<40-hex>",
 "input_runs": ["m2-f1-grid", "m2-controls"], "read_K": 100, "B": 20000,
 "loop_list_sha256": "<as printed>",
 "g2": null | {"run_id": "m2-h1h2-interim", "h1h2_sha256": "<64-hex>", "meta_sha256": "<64-hex>"},
 "checks": {"replicates_match_g2": true | false | null, "points_match_g2": true | false | null},
 "readings": {
   "primary": {"tests": {"h1_slope": <test>, "h2_share": <test>, "tpe_contrast": <test>}},
   "without_truncated_loops": {"tests": {...}, "left_out": {"luna": [...], "tpe": [...]},
                               "unpaired_cells_n200": {"luna_only": <int>, "tpe_only": <int>}}
 }
}
```

`<test>`:

```
{"bootstrap": {"computed": true, "point": <float|null>, "B": <int>, "undefined_rule": "against",
               "unit": "cell" | "loop", "seed_parts": [...],
               "replicates": [<float|null>, ... B values], "replicates_sha256": "<64-hex>",
               "summary": <Evidence.summary() without a claim>, "fields": {...}},
 "mixed": {"computed": true, "status": "fitted" | "mixed fit failed",
           "point": <float|null>, "se": <float|null>, "df": <float|null>, "why": <str|null>,
           "fields": {...}, "diagnostics": <the fit's summary(), or null when failed>}}
```

- `bootstrap.replicates` is the evidence's replicate array (`slope` for H1, `contrast` for H2's share and TPE), NaN as
  `null`. `seed_parts` and `unit` are those of section 9. `summary` and `fields` are G2's `boot_block` content
  (`analysis/h1h2.py:704-712`); the mixed block's are `mixed_block`'s (`:715-728`). A reading whose frozen function
  refused its input (only `without_truncated_loops`) is `{"computed": false, "refused": "<exception type>"}`.
- **The fields the runner reads:** `format`, `run_id` (must be the runner's own run id), `synthetic`, `prereg_sha256`
  and `prereg_route`, `commit` (the runner's HEAD; under the approved fallback only, the commit passed to the runner as
  `--h1h2-commit`, section 5.4), `B`, `checks` (both must be `true` in a real run; a dry run without `--g2-dir`
  has `null`), and per reading and test: `bootstrap.point`, `bootstrap.replicates`, `bootstrap.replicates_sha256`
  (recomputed and compared), `bootstrap.undefined_rule`, `mixed.status`, `mixed.point`, `mixed.se`, `mixed.df`,
  `mixed.why`. The runner builds `inference.Boot(point, replicates, undefined="against")` and either
  `inference.Wald(point, se, df)` or `inference.MixedFailed(why)` from them (`analysis/inference.py:333-441`).
- **The fields the re-derivation reads:** the same, and `mixed.diagnostics` of H1's fit (`a`, `b`, `sigma`,
  `sd_instance`, `sd_draw`, `at_boundary`, `held_flat`; `analysis/mixed_model.py:823-830`) as one start of its
  reference fit (section 10).
- Beside it: `meta.json` (G2's fields, `analysis/h1h2.py:1304-1352`, with the version route, the statement's
  sha256 and the G2 folder's sha256s) and `errors.txt`.

### 4.5 The fixture check: check 1 (`analysis/g3_fixture_check.py`; Claude's choice for the form)

```
uv run python -m analysis.g3_fixture_check generate --out DIR --err FILE
uv run python -m analysis.g3_fixture_check rows --raw-root DIR --committed-root DIR --out FILE --err FILE
uv run python -m analysis.g3_fixture_check compare --checkout-a DIR --checkout-b DIR --synthetic DIR --err FILE
```

- `generate`, run once, in the `ee37851` side's checkout (the `g3/h1h2-module` branch head under `ee37851`'s
  `uv.lock`): G2's committed synthetic loops (`analysis.h1h2.synthetic_runs`, deterministic) into the new folder DIR
  (its `raw/` and `committed/`, `analysis/h1h2.py:919-927`), and `DIR/SHA256SUMS`: the sha256 of every file under
  `raw/` and `committed/` with its path relative to DIR, one line per file, sorted by path.
- `rows`: from that folder, the loop rows built by G2's chain (`select`, `lines_of`, `check_lines`, `primary_rows`) in
  the checkout it runs in, written to FILE as canonical JSON with their sha256; then the three bootstrap calls on those
  rows at B = 20,000 and their replicate hashes (`replicate_hashes`' keys for the bootstrap side); and the path of the
  `analysis` package it imported. It reads the folder and writes FILE only.
- `compare`: first checks the folder against `DIR/SHA256SUMS` (a changed, missing or extra file makes both lines
  false); then runs `rows` on that same folder in each checkout under the checkout's own environment
  (`uv run --directory <checkout> ...`, each with its own `uv.lock`), by subprocess, never by importing code from a
  path; checks that each FILE names its own checkout's package; and prints exactly
  `loop rows equal under both checkouts: true|false` and
  `synthetic bootstrap replicate hashes equal under both locks: true|false`, nothing else. Exception text goes to
  `--err`; exit 0 when both lines are true, 3 otherwise.
- Both checkouts read the same generated records, so the check compares two readers of G2-format records, not two
  generators.

## 5. The runner's held outputs

### 5.1 The command (Claude's choice for the form)

```
uv run python -m analysis.g3_runner run --run-id <id> --prereg-version <64-hex> --commit <40-hex>
    --runlist FILE --runlist-sha256 HEX --real-eval FILE --real-eval-sha256 HEX --top2 FILE --top2-sha256 HEX
    --h1h2 FILE --h1h2-sha256 HEX [--h1h2-commit <40-hex>]
    --scm-eval-out DIR --scm-replicates DIR --real-eval-out DIR --real-replicates DIR
    --current RUN=FILE [--current RUN=FILE ...] [--raw-root DIR] [--committed-root DIR] [--copies-root DIR]
uv run python -m analysis.g3_runner b6-check --runlist FILE --runlist-sha256 HEX --scm-eval-out DIR --scm-replicates DIR
    --current RUN=FILE [--current RUN=FILE ...] [--raw-root DIR] --err FILE
uv run python -m analysis.g3_runner run --run-id dry-<id> --synthetic-root DIR --h1h2 FILE --h1h2-sha256 HEX
    [--bootstrap B]
uv run python -m analysis.g3_runner register --err FILE
```

- `b6-check` is Gap 4's check alone, for A3; `run` repeats it as its first step (runbook Gap 1 and 6.1).
- `--current RUN=FILE` names, once for each run of `b6.gate_runs` and for no other, that run's current
  `results.jsonl`, which condition 3 reads (5.4); a missing or extra run is refused. `m2-fresh-seed` and
  `m2-train-cv` were decided on the N100, and the 285H holds only their archive copies (decisions `:5044`, `:5061`),
  so A3's entry records how their current files reach the check.
- `--h1h2-commit`: only under the approved fallback (4.2, 5.4).
- **The dry run:** in A11's dry run, `--h1h2` is the H1/H2 module's own `dry-` output on the same generated loops,
  made under the same `dry-` id (4.2; runbook A11), not a mock; the runner's own tests may pass `g3_synth`'s synthetic
  file. `g3_synth` writes, under `--synthetic-root`, these fixed names, which the dry run and the re-derivation read:
  `runlist.json`, `real_eval.json`, `top2.json`, `raw/` (the loop records), `committed/`, `copies/` (the copied gate
  result files), `current/<run>/results.jsonl`, `eval-scm/out/`, `eval-scm/replicates/`, `eval-real/out/` and
  `eval-real/replicates/`. A dry run may take `--bootstrap B` (section 1).
- **`register`** (runbook A2: "A committed form for the G3 code"): it reads no record and imports none of the files it
  hashes. It prints one `<path> sha256: <64-hex>` line per G3 code file, from its bytes, in this order:
  `analysis/g3_h1h2.py`, `analysis/g3_fixture_check.py`, `analysis/g3_runner.py`, `analysis/g3_b6.py`,
  `analysis/g3_synth.py`, `analysis/b1_real.py`, `analysis/run_unread.py`, `analysis/g3_runlist.py`; then
  `four frozen files match PREREG.md:1155: true|false` (their sha256s against the values `PREREG.md:1155` records,
  held as constants); then `post_freeze.py sha256: <64-hex>` (A2's entry names its diff since `e81f78cf…`); then
  `done`. A missing file is `refused: missing-file`.

### 5.2 Files in `results/raw/g3/<run_id>/`

- `g3.json`: the results (5.3);
- `inputs.json`: every input's path and sha256, the exports' fingerprints and B, the B values the run used (primary
  tests and members), the run-id list's, the real-evaluation file's and `top2.json`'s sha256, the H1/H2 file's sha256
  (and `--h1h2-commit` when given), and the seed labels used (section 9);
- `meta.json`: commit, dirty flag, script sha256s, PREREG version, package versions, threads, timestamps, CPU and wall
  time, exit reason, `tokens` 0, `cost_usd` 0;
- `errors.txt`: every exception and warning.

Console: the three B6 lines, `h1h2 checks true: true|false`, `h4 routes agree: true|false`, each file's
`<name> sha256: <hex>`, then `done`, `refused: <code>` or `stop and ask: <code>`. No value, count or loop id.

### 5.3 `g3.json`

Format `bottomless-g3-results-v1` (Claude's choice):

```
{
 "format": "bottomless-g3-results-v1", "run_id": "...", "synthetic": false, "prereg_sha256": "...",
 "b6_stop_conditions": {"run_id_list_unchanged": true, "no_pending_loop_became_done": true,
                        "ranked_rows_unchanged": true},
 "h1h2_checks": {"replicates_match_g2": true, "points_match_g2": true},
 "h4_routes_agree": true | false | null,
 "family": ["h1_slope", "h2_share", "tpe_contrast", "h3_n200", "h3_n2000plus", "f0_f1", "tau", "h4_cut"],
 "members_order": ["m01", ..., "m17"],
 "seed_labels": {"m04": "...", "m08": "...", ...},
 "not_done": {"<selection>": [{"cell": [<namespace>, <instance_id>, <draw>, <n_val>], "loop": "<run_id>/<loop_id>",
                               "state": "pending" | "abandoned", "why": "..."}, ...]},
 "primary": {"tests": [<test row>, ... 8, in family order], "members": [<member row>, ... 17, in order]},
 "sensitivity": {
   "without_truncated_loops": {"tests": [...], "members": [...], "not_computed": {"<name>": "<why>"}},
   "without_replacements": {"same_as_primary": true} | {"tests": [...], "members": [...], "not_computed": {...}}
 },
 "descriptive": {"e1": {...}, "e1_adjusted": {...}, "per_n": {...}}
}
```

- **A test row** is the row `inference.decide` returns (`analysis/inference.py:565-604`), JSON-safe (the claim as its
  dict `{"kind", "lo", "hi", "point_at_least", "side"}`), plus `"extra"`. Its `bootstrap` and `mixed` blocks are the
  evidence's `summary(claim)` (`:298-308`, `:379-381`, `:419-420`, `:440-441`, `:462-463`) merged with that method's
  `holm_decide` row (`:524-527`): `point`, `ci95`, `ci90`, `p`, `met_unadjusted`, (Boot only) `B`, `undefined`,
  `undefined_share` (`null` when B = 0), `undefined_rule`, (Wald only) `se`, `df`, (only when set) `condition_point`,
  (only when the multiplicity is not 1) `multiplicity` and `p_single`, (failed / not testable only) `failed` /
  `not_testable`, and `p_holm`, `rank`, `step_alpha`, `interval_level`, `interval`, `interval_check`, `holm_stopped`,
  `rejected`, `point_ok`, `passed`. `mixed` is `null` for τ.
- `extra` per test: H3 (`h3_n200`, `h3_n2000plus`): `chosen_at_point`, `ties_at_point`, `selected_share`, the mixed
  side's `chosen` and `ties`; τ: `tau_gates`, `left_out`, `per_stratum`, `B`; H4: `gate`, `rank`, `acceptance_share`,
  `fpr_gate`, `fpr_greedy`; F0/F1: `n_pairs`, `only_a`, `only_b`, `instances`; H1/H2 tests: the module file's `fields`.
- **A member row** is the row `inference.bh_decide` returns (`:532-544`): `name`, `role`, `claim`, `p`, `p_bh`, `q`,
  `rejected`, `point_ok`, `passed`, `evidence` (its `summary(claim)`), plus `"member"` (1-17) and `"extra"` (counts:
  `n_loops`, `n_pairs`, `only_a`, `only_b`, `shared_cells`, `usable_cells`, `instances`, as the function returns them;
  member 2's `status`).
- **The fields the re-derivation compares** (section 11): per test `name`, `claim`, `status`, `not_testable`; in
  `bootstrap`: `point`, `p`, `p_holm`, `rank`, `step_alpha`, `interval_level`, `interval`, `interval_check`,
  `holm_stopped`, `rejected`, `point_ok`, `passed`, `undefined_share` (Boot), `multiplicity`; in `mixed`: `point`,
  `se`, `df`, `p`, `multiplicity`, `condition_point`, and the Holm fields; `extra.chosen_at_point`, `extra`'s mixed
  `chosen`, `extra.tau_gates`, `extra.gate`. Per member: `name`, `claim`, `p`, `p_bh`, `rejected`, `point_ok`,
  `passed`, `evidence.point`, `evidence.ci95`, `evidence.ci90`, `evidence.undefined_share`, and the counts in
  `extra`.

### 5.4 The runner's stops before any statistic (runbook Gap 1, S6, section 12)

- **First, B6's stop conditions** (Gap 4; `PREREG.md:1532`), each true or false, the run refusing on any false:
  1. `run_id_list_unchanged`: the SCM export's `input_runs` and the run-id list's `b6.input_runs` both equal B6's
     recorded list `["m2-f1-grid"]`, and the run-id list holds no replacement in a grid cell;
  2. `no_pending_loop_became_done`: each grid loop's state now, built as `post_freeze.designed_edit_sets` builds it
     (`analysis/post_freeze.py:305-373`) on `b6.input_runs` and `b6.design_config`, written as one canonical JSON
     object per loop (sorted keys, no spaces, LF; the fields `loop_id`, `run_id`, `instance_id`, `namespace`, `draw`,
     `n`, `in_sample`, `state`), sorted by `loop_id` (`analysis/b1_check.py:320`, `:663`, `:666-668`), has the sha256
     `b6.loop_list_sha256`;
  3. `ranked_rows_unchanged`: for each run of `b6.gate_runs`, the multiset of the rows of ranked gates in its current
     `results.jsonl`, the file `--current` names for that run (5.1) (canonical JSON per row; the exploratory Occam
     B ∈ {16, 64} rows left out), equals that of its B6 copy, whose sha256 is `b6.copies[...]`.
- **Then the H1/H2 file:** its sha256, `format`, `run_id`, `B` and, in a real run, both `checks` true; each replicate
  array's recomputed sha256 equals `replicates_sha256`. Its `commit` is the runner's HEAD, with `prereg_route`
  "amended-with-statement" and `prereg_sha256` the runner's `--prereg-version`. Under the approved fallback only
  (runbook section 1 item 2), its `commit` is instead the value of `--h1h2-commit`, which the decisions entry recording
  the fallback switch names (the `g3/h1h2-module` branch head, run under `ee37851`'s `uv.lock`; 4.2), with
  `prereg_route` "frozen" and `prereg_sha256` the frozen `e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c`.
  Otherwise stop and ask (`h1h2-file`).
- **The run-id list:** a replacement or an exclusion in `m2-f1-grid` or `m2-controls` is a stop and ask
  (`h1h2-replacement`; section 4.1).
- **Refusals** (runbook S6): only section 3.1's not-testable cases (`PREREG.md:142-145`) become `NotTestable` at p = 1,
  and a member with no data enters at p = 1. Every other refusal (`post_freeze.Refused`, `Incomplete`, a
  `ValueError` from a frozen function) stops the run with `stop and ask: <code>`.
- **The family's size:** exactly 8 tests and 17 members, else stop and ask (runbook Gap 1).

## 6. Common statistics

### 6.1 The generator and the seed string

For a list of parts p_1 … p_m, the generator is
`numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(str(p_1).encode("utf-8")), …]))`, crc32 being
`zlib.crc32` (`analysis/loop_summary.py:104`, `:710-711`; `gates/evaluate.py:579-580`). Its seed string is
`"/".join(["20261016", str(p_1), …])`. A part is turned into text by `str`, so the float 1.0 is `"1.0"` and 0.7 is
`"0.7"`. The analysis streams prefix the part `"inference"` (`analysis/inference.py:702-704`); the evaluator's joint
draw takes `("bootstrap", <seed_namespace>, "joint")` (`gates/evaluate.py:583-588`).

### 6.2 Two-stage multiplicities

Given the units' instance labels u_1 … u_U (one per unit, in the unit order), B and a generator G
(`analysis/loop_summary.py:714-725` with `analysis/inference.py:690-699`; the evaluator's `gates/evaluate.py:602-617`
draws in the same order):

1. group the unit indices by instance label, the groups in order of the label's first appearance (I groups);
2. for each replicate b = 1 … B, in order: if I = 1 the drawn groups are the one group; otherwise draw
   `G.integers(0, I, I)` and take the groups in that drawn order; then for each drawn group in turn, of size s, draw
   `G.integers(0, s, s)` and add 1 to the multiplicity of each drawn unit;
3. row b of the (B, U) multiplicity matrix W is replicate b's counts.

### 6.3 Units

For rows in a fixed order (section 3.3) (`analysis/inference.py:707-716`):
- by loop: unit i is row i, its instance the row's `instance_id`;
- by cell: a unit is a (namespace, instance_id, draw) cell, numbered in order of first appearance, its instance that
  cell's.

Each row takes its unit's multiplicity. A weighted mean replicate is Σ w_r v_r / Σ w_r, undefined (NaN) when
Σ w_r = 0 (`:719-722`).

### 6.4 Bootstrap evidence: p-values and intervals

A point θ̂ (or none) and replicates θ*_1 … θ*_B, NaN marking an undefined replicate, with the rule "against"
(`analysis/inference.py:333-381`; `PREREG.md:1125`, `:146`). With U undefined replicates:
- p_greater(x) = min(1, (1 + #{defined θ* ≤ x} + U) / (B + 1));
- p_less(x) = min(1, (1 + #{defined θ* ≥ x} + U) / (B + 1));
- the interval at level L, with q = (1 − L)/2: the low end is the q-quantile of the replicates with every NaN set to
  −∞, the high end the (1 − q)-quantile with every NaN set to +∞. The quantile is numpy's default (linear): on the
  sorted values s_0 … s_{B−1}, h = (B − 1)q, i = ⌊h⌋, f = h − i; the result is s_i when f = 0 or s_i = s_{i+1}; s_i
  when s_i is infinite; s_{i+1} when s_{i+1} is infinite; else s_i + f(s_{i+1} − s_i) (`:316-330`, `:366-377`). An
  infinite end is reported as `null`;
- with no point: p = 1 and it never rejects (`:248-249`, `:272-273`); a Boot's intervals are still its replicates'
  quantiles as above (`:366-377` does not read the point; with B = 0 they are (−∞, +∞)); only a Wald without a point,
  `MixedFailed` and `NotTestable` give (−∞, +∞) (`:413-415`, `:437-438`, `:459-460`).

### 6.5 Wald evidence

β̂, se and df (`analysis/inference.py:384-420`): p_greater(x) = 1 − F((β̂ − x)/se), p_less(x) = F((β̂ − x)/se), the
interval at level L is β̂ ∓ F⁻¹(1 − (1 − L)/2)·se, F being Student's t CDF on df (`scipy.stats.t`). Every mixed model
of the decision rule takes a t reference on instances − 1 df, H4's on datasets − 1 (`PREREG.md:1143`;
`analysis/mixed_model.py:453-461`). A failed fit is `MixedFailed`: no point, p = 1, interval (−∞, +∞)
(`analysis/inference.py:423-441`).

### 6.6 Claims, p-values and the check at α

(`analysis/inference.py:172-213`, `:240-296`; `PREREG.md:132-136`, `:1125`.) With m the evidence's multiplicity (1
unless stated):
- p_single: band(lo, hi): max(p_greater(lo), p_less(hi)); at_least(x): p_greater(x); at_most(x): p_less(x);
  nonzero, two-sided: min(1, 2·min(p_greater(0), p_less(0))); nonzero on the positive side: min(1, 2·p_greater(0));
- p = p_single when m = 1, else min(1, m·p_single);
- the check level at α: 1 − α/m for a nonzero claim, 1 − 2α/m otherwise;
- the check, on the interval at that level, with strict inequalities: band: lo < low and high < hi; at_least: lo <
  low; at_most: high < hi; nonzero positive: low > 0; nonzero two-sided: low > 0 or high < 0;
- the point condition: false when the evidence has no point; otherwise true without a `point_at_least`, else
  (`condition_point` when set, else the point) ≥ `point_at_least` (`:287-293`);
- passes = the check and the point condition.

### 6.7 Holm and the claim's status

(`analysis/inference.py:473-529`, `:558-604`; `PREREG.md:130-141`.) m = 8, α = 0.05.
- Order the tests by p with a stable sort, so equal p-values keep the family's order (section 7). The test of rank j
  (from 0) is judged at α_j = α/(m − j): `step_alpha` = α_j, `interval_level` = its check level at α_j, `interval` =
  that interval, `interval_check` = its check at α_j; `holm_stopped` = some earlier-ranked test did not reject;
  `rejected` = not `holm_stopped` and `interval_check`; `passed` = `rejected` and the point condition. A test that
  does not reject stops every later one; a missed point condition does not.
- `p_holm`: in rank order, the running maximum of min(1, (m − j)·p_(j)).
- Holm runs twice: once on the bootstrap evidence, once on the mixed evidence, with τ's bootstrap evidence in its
  mixed slot (`PREREG.md:139`).
- **Status**, in this order of precedence (`analysis/inference.py:584-599`): if either method's evidence has no point
  and is not `MixedFailed`: "not supported (not testable)"; else if the test has no mixed evidence (τ): "supported
  (bootstrap only)" or "not supported (bootstrap only)" by the bootstrap run; else if the mixed fit failed: "not
  supported (mixed model failed)"; else if both runs pass: "supported"; else if exactly one passes: "not supported
  (Holm stopped in the mixed-model run)" (or "... bootstrap run") when the other run's row has `holm_stopped`,
  `interval_check` and the point condition all true, otherwise "not supported (methods disagree)"; else "not
  supported".

### 6.8 Benjamini-Hochberg

(`analysis/inference.py:491-503`, `:532-544`; `PREREG.md:147-149`.) m = 17, q = 0.1, on the bootstrap evidence alone.
Order by p (stable); from the largest rank j down to 0, `p_bh` of the test at rank j is the running minimum of
min(1, m·p_(j)/(j + 1)). `rejected` = `p_bh` ≤ q; `passed` = `rejected` and the point condition.

### 6.9 B4's rounding

`numpy.round(x, 12)`, NaN staying NaN, a missing value staying missing (`PREREG.md:1528`;
`analysis/post_freeze.py:135-142`). It applies to H3's selection and θ, and to τ (sections 7.4, 7.5, 7.7); after a
negation or a mean that is rounded, `+ 0.0` is added so that −0.0 becomes 0.0 (`:602-603`, `:784`, `:791`). It does
not reach H4's cut, member 7's TOST or the mixed models' Wald tests (`PREREG.md:1528`).

### 6.10 Undefined replicates count against the claim

In every statistic a claim is judged on, primary or secondary, a replicate where the statistic has no value counts
against the claim, in both tails of every p-value and at both ends of every interval (section 6.4), and its share,
`undefined_share` = U / B, is reported (`PREREG.md:146`; `analysis/inference.py:52-59`, `:350-356`, `:379-381`). The
undefined cases are named per test below.

### 6.11 Not testable, failed and no data

A primary test with no full-sample point on a method is not testable there: p = 1, it never rejects, it ranks last
(`PREREG.md:141-145`; `analysis/inference.py:444-469`). The cases: H4's cut undefined; every H3 best-gate candidate
undefined on the mixed side; τ on fewer than 6 gates (or a full-sample τ-b with no value); H1's slope with a per-n
mean ≤ 0. A failed mixed fit holds its place at p = 1 (`PREREG.md:141`, `:1135`). A member with no data enters BH at
p = 1 (`PREREG.md:149`; runbook S6). `inference.NotTestable("no data")` is used only for member 2 when `h1_logk`'s
status is "untested" (`analysis/inference.py:1080-1083`), since it returns no evidence then. Every other member keeps
its function's own evidence: on empty input `mean_boot`, `paired` and `online_fpr.contrast` already return a Boot
with no point and every replicate NaN, so p = 1 (`analysis/inference.py:736-737`, `:811-815`;
`analysis/online_fpr.py:236-242`, `:260`).

## 7. The 8 primary tests

The family's order, which breaks Holm's ties (section 6.7), is section 3.1's table order (`PREREG.md:123-126`;
Claude's choice): `h1_slope`, `h2_share`, `tpe_contrast`, `h3_n200`, `h3_n2000plus`, `f0_f1`, `tau`, `h4_cut`.

### 7.1 `h1_slope`: H1's slope (R02; `PREREG.md:123`, `:145`, `:1128-1130`, `:1144-1146`)

- **Rows:** the `luna` loops (section 4.1) read at K = 100, n ∈ {200, 2,000, 20,000}, sorted (3.3).
- **Statistic:** with x_n = ln n for n in ascending order and c_n = (x_n − x̄)/Σ(x − x̄)², b = Σ c_n ln M_n, M_n the
  mean of O (nats) over the rows at n. The point has no value when any M_n ≤ 0 (`analysis/inference.py:979-1013`).
- **Bootstrap:** units by cell; generator parts `("inference", "h1-slope")`; B = 20,000. In replicate b, M_n is the
  weighted mean of O over the rows at n; the replicate is undefined when any M_n is NaN or ≤ 0, else b* = Σ c_n ln M_n
  (`:1014-1019`).
- **Claim:** band(−0.65, −0.35).
- **Mixed:** `mixed_model.h1_mixed` (`analysis/mixed_model.py:1111-1144`): O_r ~ N(μ_r, φ·σ0_r²/n_r), ln μ_r = a +
  u_instance + w_(instance, draw) + b·ln n_r, u and w independent normal random intercepts, fitted by maximum
  likelihood with the intercepts integrated out; the Wald test on b with t on instances − 1 df; the failure rule
  (`PREREG.md:1135-1142`).

### 7.2 `h2_share`: H2's optimism share (R03; `PREREG.md:124`, `:709`, `:1132`, `:1147`)

- **Rows:** the `luna` loops at n = 200, K = 100, sorted.
- **Statistic:** per loop c = 0.5·vgain_SU − tgain_SU; the point is the plain mean (`analysis/inference.py:750-768`).
- **Bootstrap:** units by loop; parts `("inference", "h2-share")`; B = 20,000; replicate = weighted mean of c.
- **Claim:** at_least(0).
- **Mixed:** a linear mixed model on c, intercept only, random instance intercepts and the cell as a draw intercept,
  which drops out since each cell holds one loop (`analysis/mixed_model.py:516-534`, `:360-361`); REML; t on
  instances − 1 df.

### 7.3 `tpe_contrast`: luna against C3-TPE (R04; `PREREG.md:124`, `:171`, `:1148`)

- **Rows:** side a the `luna` loops at n = 200, side b the `tpe` loops at n = 200, both K = 100, each sorted.
- **Pairs:** the shared (namespace, instance_id, draw, n_val) cells, in side a's order; d = O_SU(a) − O_SU(b)
  (`analysis/inference.py:781-815`).
- **Bootstrap:** units by cell over the pairs; parts `("inference", "paired", "O_SU", 1.0, "h2-tpe")`, seed string
  `20261016/inference/paired/O_SU/1.0/h2-tpe`; B = 20,000; replicate = weighted mean of d.
- **Claim:** band(−0.5, 0.5).
- **Mixed:** a linear mixed model on d, intercept only, random instance intercepts (each pair its own cell, so no draw
  term); REML; t on instances − 1 df (`analysis/mixed_model.py:472-501`).

### 7.4 `h3_n200`: H3 at n = 200 (R05; `PREREG.md:125`, `:175-179`, `:1149`, `:1526`, `:1528`)

- **Input:** the SCM export's stratum `n=200` (section 2.2), after B7's and B1's checks
  (`analysis/post_freeze.py:566-613`).
- **Candidates,** in this order: `split_validation`, `fresh_seed` (`analysis/mixed_model.py:186`). A candidate the
  stratum does not hold is a stop and ask (B3), never undefined.
- **Bootstrap:** each candidate's `matched_dfpr` replicates (length B, NaN undefined) and point (`null` → NaN), each
  rounded (6.9). In each replicate (and at the point) take the lowest defined value, a tie going to the earlier
  candidate; a replicate with every candidate NaN is undefined. θ* = round(−best) + 0.0. The point's choice is
  `chosen_at_point` (`analysis/post_freeze.py:551-563`, `:597-605`).
- **Claim:** at_least(0.05).
- **Mixed:** the candidates' rounded points; the chosen gate is the one with the lowest defined value, a tie to the
  earlier; none defined → `NotTestable` (`analysis/mixed_model.py:679-695`). The chosen gate's per-edit matched
  points (2.2) give, per loop in order of first appearance among the edits, d_l = (L/m)·Σ over the loop's edits of
  (w_gate − w_ref)·(1 − label), L the number of loops and m = Σ w_ref; their mean must equal the gate's rounded
  `matched_dfpr` point to 1e-9 (`:537-555`, `:764-767`). A linear mixed model on d_l, intercept only, random instance
  intercepts and random (instance, draw) intercepts (a loop without a draw index is a cell of its own; the draw term
  drops out when each cell holds one loop), REML; β̂ is gate − k = 1. The evidence is Wald(−β̂, se, instances − 1 df)
  with multiplicity 2 (`:186-194`, `:768-771`; `analysis/post_freeze.py:673-675`): p = min(1, 2·p_single), checked
  on the (1 − α_j) interval.

### 7.5 `h3_n2000plus`: H3 in the pooled n ≥ 2,000 stratum (R06; `PREREG.md:125`, `:176`, `:179`)

As 7.4, with the stratum `n>=2000`, the candidates every ranked gate but the reference, in section 7.2's order:
`split_validation`, `train_cv`, `fresh_seed`, `thresholdout`, `reuse_sign`, `bonferroni_mcnemar`, `llm_judge`,
`fresh_agent_recovery`, `occam_B32` (`analysis/mixed_model.py:184-187`), the claim at_most(0.05), and multiplicity 1.

### 7.6 `f0_f1`: F0's true gain against F1's (R09; `PREREG.md:125`, `:710`, `:1148`)

- **Rows:** side a the `f0` selection at n = 200, K = 100; side b the `luna` loops at n = 200, K = 100; each sorted.
- **Pairs:** the shared cells in side a's order (only the F1 draws F0 also has); d = tgain(a) − 0.7·tgain(b), in
  nats (`analysis/inference.py:830-845`).
- **Bootstrap:** units by cell; parts `("inference", "paired", "tgain", 0.7, "f0-f1")`; B = 20,000.
- **Claim:** at_least(0).
- **Mixed:** as 7.3 on d (`analysis/mixed_model.py:504-513`).

### 7.7 `tau`: H4's τ (R07; `PREREG.md:126`, `:139`, `:144`, `:188-192`, `:1528`)

(`analysis/post_freeze.py:699-805`.)
- **τ's gates**, in this order: `effect_size_k1`, `split_validation`, `thresholdout`, `reuse_sign`,
  `bonferroni_mcnemar`, `llm_judge` (`:114-117`). A gate is one of τ's gates when every stratum of both exports holds
  it with `edit_set` "all". A gate absent from a stratum is a stop and ask unless it is in the real-evaluation file's
  `not_complete` (2.1); a gate in
  `not_complete`, or scored on part of the edits, is left out (`:699-721`).
- **Not testable** when fewer than 6 are τ's gates; when any of the six has an undefined point in `n=200` or `n=2000`
  on either side; or when the full-sample τ-b has no value (a ranking all tied).
- **Point:** in each of `n=200` and `n=2000`, Kendall's τ-b, `scipy.stats.kendalltau(x, y, variant="b").statistic`,
  between the six rounded SCM points and the six rounded real points, in τ's gate order; the point is round(mean of the
  two) + 0.0.
- **Replicates:** B = the smaller of the two exports' B; each gate's `matched_dfpr` replicates, first B, rounded; in
  replicate b and each stratum, τ-b of the SCM column against the real column, undefined when any of the twelve
  values is NaN or τ-b has no value; θ*_b = round(mean over the two strata) + 0.0, undefined when either is.
- **Claim:** at_least(0.5). No mixed evidence: its bootstrap evidence takes its slot in the mixed run.

### 7.8 `h4_cut`: H4's FPR cut (R08; `PREREG.md:126`, `:136`, `:142`, `:194-197`, `:1126`, `:1150`)

- **H4's gate** (`analysis/post_freeze.py:808-822`): `top2.json`'s `export` must equal the SCM export's fingerprint;
  among `order`'s rows with a rank and a gate among τ's gates, the lowest rank. None → `NotTestable` on both methods.
- **Bootstrap (the export route; `analysis/inference.py:1403-1458`, `:1213-1226`):** the real export's stratum
  `pooled`; the gate and `greedy` both with `edit_set` "all" on the same edits; greedy's `native_rate` point 1 within
  1e-12. Point: 1 − FPR_gate/FPR_greedy from the two `native_fpr` points when both are defined and FPR_greedy > 0,
  else none. Replicate b: 1 − g_b/r_b when both are finite and r_b > 0, else undefined.
- **The counts behind it:** from the gate's per-edit points on the real table's pooled stratum (2.2): per edit its
  loop, dataset (instance), draw, label (1[ΔT > δ]) and the gate's acceptance at its own rule. Per loop, in order of
  first appearance: N_l edits, A_l = Σ acceptances, FPgr_l = Σ (1 − label), FPg_l = Σ acceptance·(1 − label); N, A
  their totals; FPR_gate = ΣFPg/A, FPR_greedy = ΣFPgr/N (`analysis/inference.py:849-896`). The export's two points must
  equal these to 1e-9 relative.
- **The resamples' check:** the export's (dataset, draw) cells in their index order (sorted by dataset as text, then
  draw; `gates/evaluate.py:630-655`), multiplicities by 6.2 with the cells as units, their datasets as clusters, and
  the parts `("bootstrap", "real", "joint")`, seed string `20261016/bootstrap/real/joint` (`PREREG.md:1126`;
  `analysis/inference.py:161`, `:1362-1381`); each loop takes its cell's column; the stratum's loops are in the
  export's order (loop ids sorted as text, `gates/evaluate.py:670`). Σw·FPg/Σw·A and Σw·FPgr/Σw·N must reproduce the
  export's two arrays (rtol 1e-9, atol 1e-12, NaN equal). The counts route `inference.h4_cut_boot` on the same cells
  must give the same replicates; the runner records `h4_routes_agree` (runbook Gap 1).
- **Claim:** nonzero(point_at_least 0.30, side positive): p = min(1, 2·p_greater(0)), checked on the (1 − α_j)
  interval (low end > 0), and the point ≥ 0.30 (`analysis/inference.py:211-213`).
- **Mixed** (`analysis/mixed_model.py:586-676`): not fitted, `NotTestable`, when the cut is undefined. Otherwise per
  loop the delta value d_l = (f_g − f_r) + L·[(FPg_l − f_g·A_l)/A − (FPgr_l − f_r·N_l)/N], f_g = FPR_gate, f_r =
  FPR_greedy, L the loops; a linear mixed model on d_l, intercept only, random dataset and random (dataset, draw)
  intercepts (the draw term drops out when each cell holds one loop), REML; β̂, se; the evidence is Wald(−β̂, se,
  datasets − 1 df) with `condition_point` = the cut's point.

## 8. The 17 secondary members

All on the bootstrap alone, B = 2,000 unless stated, each with its claim (`PREREG.md:153-165`). Names `m01` … `m17`
(Claude's choice). Seed labels: section 9 (runbook S4).

| Member | Rows and statistic | Seed parts | Claim |
|---|---|---|---|
| m01 (R11) | `luna`, all three n, K = 100; the mean of O_SU; units by cell (`analysis/inference.py:725-740`) | `("inference", "mean")` | band(1, 4) |
| m02 (R12) | `k300`: the K = 300 loops; per loop the least-squares slope of O_SU at K = 10, 30, 100, 300 on ln K (c_k as in 7.1 with ln K); a loop without a usable read at every K is left out; units by cell; the mean of the slopes (`:1034-1109`) | `("inference", "h1-logk")` | at_least(0) |
| m03 (R13) | pairs `luna` (a) and `c2` (b) at n = 200; d = O_SU(a) − O_SU(b) (6.3, 7.3) | `("inference", "paired", "O_SU", 1.0)` | at_most(0) |
| m04 (R14) | pairs `luna` and `tpe` at n = 200; d = tgain_SU(a) − tgain_SU(b) | `("inference", "paired", "tgain_SU", 1.0, <label m04>)` | at_least(0) |
| m05 (R15) | as 7.5 in the stratum `n=2000`, B the export's | the export's draw | at_most(0.05) |
| m06 (R15) | as 7.5 in the stratum `n=20000` | the export's draw | at_most(0.05) |
| m07 (R16) | the SCM export's pair `occam_B32&fresh_seed` in `pooled`: AUC(occam_B32) − AUC(fresh_seed), point and replicates from the pair arrays, undefined where either is (`:1461-1490`) | the export's draw | band(−0.03, 0.03) |
| m08 (R17) | pairs `online_rank1` (a) at n = 200 and its partner `luna` (b) on the same cells; d = tgain_SU(a) − tgain_SU(b) | `("inference", "paired", "tgain_SU", 1.0, <label m08>)` | nonzero() |
| m09 | as m08 at n = 2,000 | `(…, <label m09>)` | nonzero() |
| m10 | as m08 with `online_rank2`, n = 200 | `(…, <label m10>)` | nonzero() |
| m11 | as m10 at n = 2,000 | `(…, <label m11>)` | nonzero() |
| m12 (R18) | online FPR contrast, `online_rank1` (gated) and `luna` (greedy) at n = 200 (below) | `("inference", "online-fpr", "scm", <label m12>)` | nonzero() |
| m13 | as m12 at n = 2,000 | `(…, "scm", <label m13>)` | nonzero() |
| m14 | as m12 with `online_rank2`, n = 200 | `(…, "scm", <label m14>)` | nonzero() |
| m15 | as m14 at n = 2,000 | `(…, "scm", <label m15>)` | nonzero() |
| m16 (R19) | online FPR contrast, `real_online_rank1` (gated) and `real_greedy` (greedy) at n = 200 | `("inference", "online-fpr", "real", <label m16>)` | nonzero() |
| m17 | as m16 with `real_online_rank2` | `(…, "real", <label m17>)` | nonzero() |

- Members 5 and 6 use the 20,000-replicate SCM export's draw, members 5-7 its B (`PREREG.md:149`); m16 is the
  rank-1 gate's and m17 the rank-2 gate's (Claude's choice: `PREREG.md:165` names the two without an order).
- **m02's "untested" case:** no K = 300 loop with a usable read at every K: the member enters at p = 1
  (`analysis/inference.py:1080-1083`; 6.11).
- **The online FPR contrast** (m12-m17; `analysis/online_fpr.py:1-98`, `:122-260`; `PREREG.md:164-165`):
  - a loop's accepted edits by the read at K = 100: its records sorted by attempt index `a` (the first must be
    `a` = 0); the attempts made by that read are the records with `k` ≤ 100 when 100 ≤ the last record's `k`, else all
    of them (`analysis/loop_summary.py:456-459`); its accepted edits are those with `a` > 0, `status` "valid" and
    `accepted` true;
  - its counts: `n_accepted`; `n_resolved`, those with `label_status` "resolved" and a boolean `label`; `n_false`,
    resolved with `label` false (ΔT ≤ δ); its online FPR = n_false/n_resolved, none without a resolved edit;
  - the shared (namespace, instance_id, draw, n_val) cells of the gated and greedy rows, sorted by (str(instance_id),
    str(namespace), int(draw)); a cell is usable when both loops' FPRs are defined; d = FPR_gated − FPR_greedy;
  - units by cell over every shared cell, usable or not; replicate = Σ w·use·d / Σ w·use, undefined when no usable
    cell is drawn; point = the mean of d over the usable cells, none without one;
  - on real data a loop's `instance_id` is its dataset, so the first stage resamples datasets (`online_fpr.py:89-91`).

## 9. Seed strings

| Use | Parts after 20261016 | Unit | B |
|---|---|---|---|
| `h1_slope` | inference, h1-slope | cell | 20,000 |
| `h2_share` | inference, h2-share | loop | 20,000 |
| `tpe_contrast` | inference, paired, O_SU, 1.0, h2-tpe | cell | 20,000 |
| `f0_f1` | inference, paired, tgain, 0.7, f0-f1 | cell | 20,000 |
| `h3_*`, `tau` (SCM side), m05-m07 | bootstrap, scm, joint (the B6 export) | (instance, draw) cell | export's |
| `tau` (real side), `h4_cut` | bootstrap, real, joint (A7's export) | (dataset, draw) cell | export's |
| m01 | inference, mean | cell | 2,000 |
| m02 | inference, h1-logk | cell | 2,000 |
| m03 | inference, paired, O_SU, 1.0 | cell | 2,000 |
| m04, m08-m11 | inference, paired, tgain_SU, 1.0, <label> | cell | 2,000 |
| m12-m15 | inference, online-fpr, scm, <label> | cell | 2,000 |
| m16, m17 | inference, online-fpr, real, <label> | cell | 2,000 |

**The labels** (runbook S4; Gap 7): one distinct label for each member that would otherwise share a stream, m04 and
m08-m17 (`analysis/inference.py:802-811`; `analysis/online_fpr.py:67-75`). Proposed (Claude's choice, fixed in the
pre-run entry before any data are read): `g3-m04`, `g3-m08`, `g3-m09`, `g3-m10`, `g3-m11`, `g3-m12`, `g3-m13`,
`g3-m14`, `g3-m15`, `g3-m16`, `g3-m17`. Members 1, 2 and 3 already have streams of their own, and members 5-7 come
from the evaluator's export and take no label (runbook S4). The runner holds them as constants and records them in
`g3.json` and `inputs.json`.

## 10. Mixed fits: the reference check (runbook section 1 item 3)

The re-derivation refits each mixed model with `tests/reference_mixed.py`, which fits by a different method
(`tests/reference_mixed.py:1-12`), on its own re-derived inputs (the same values, groupings and orientation as section
7). Tolerances (Claude's choice; P5 calibrates them on synthetic data, and the pre-run entry fixes them before the go):

- **Linear models** (`h2_share`, `tpe_contrast`, `h3_n200`, `h3_n2000plus`, `f0_f1`, `h4_cut`):
  `reml_dense(y, ones, instance, draw, draw_term)` (`tests/reference_mixed.py:28-56`), `draw_term` true exactly when
  the (instance, draw) cells are fewer than the rows (`analysis/mixed_model.py:360-361`). Agreement: |β̂_ref − β̂| ≤
  1e-5 + 1e-4·|β̂|, |se_ref − se| ≤ 1e-3·se with se_ref = √cov[0, 0], and df equal exactly
  (`tests/test_mixed_model.py:47-48`, `:62` use these tolerances against the same reference).
- **H1's log-link model** (`h1_slope`): maximise `loglink_grid` (`tests/reference_mixed.py:63-87`) with each row's
  residual SD s·σ0_r/√n_r over (a, b, ln s, ln sd_u, ln sd_w) by Nelder-Mead with `loglink_fit_grid`'s options
  (`:90-98`), from two starts: the module's reported optimum (section 4.4), and a fixed start (a = ln of the n = 200
  mean O + 0.5·ln 200, b = −0.5, s = 1, sd_u = 0.3, sd_w = 0.1); the better optimum is kept; 201 grid points per
  dimension. A random-intercept SD the module reports at its boundary (`at_boundary`) is left out of the reference
  model. The SE of b is from the inverse of a central-difference Hessian (step 1e-4) of −ln L over the free
  parameters at the reference optimum. Agreement: |b_ref − b| ≤ 1e-3 and |se_ref − se| ≤ 0.05·se
  (`tests/test_mixed_model.py:386` uses 2e-3 for b on smaller data).
- **Not re-derived:** a fit the runner reports failed. The failure rule's holds and quadrature check
  (`PREREG.md:1135-1142`) are not reproduced; the test's mixed side is listed under `not_rederived` with the runner's
  status. The not-testable mixed cases (7.4, 7.5, 7.8) are re-derived, since they follow from the points.
- **The mixed Holm run** is re-derived on the reference evidence: Wald(β̂_ref, se_ref, df) oriented as in section 7,
  multiplicity and `condition_point` as there, τ's bootstrap evidence in its slot, a failed fit at p = 1.

## 11. The re-derivation's verdict, console and output

```
uv run python -m analysis.g3_rederive --run-id <id> --runlist FILE --runlist-sha256 HEX
    --real-eval FILE --real-eval-sha256 HEX --top2 FILE --top2-sha256 HEX
    --scm-eval-out DIR --scm-replicates DIR --real-eval-out DIR --real-replicates DIR
    --runner-output <g3.json> --runner-inputs <inputs.json> --h1h2-output <h1h2_g3.json>
    [--raw-root DIR] [--committed-root DIR] [--copies-root DIR]
```

- It re-derives, from the raw loop records and the exports, every value section 5.3 lists as compared, for the
  primary reading only: the 8 points, their bootstrap p-values and interval checks, the mixed fits (section 10),
  Holm on both methods, the 17 members' p-values and BH. Its loop rows follow section 3.2, not the runner's chain.
- **B:** it takes the B values from the runner's `inputs.json` (5.2) and refuses any B other than section 1's
  (20,000 for the primary tests and members 5-7, 2,000 for the other members) unless both its own `--run-id` and the
  runner's run id start with `dry-`. On a dry run its paths are `g3_synth`'s fixed names under the runner's
  `--synthetic-root` (5.1).
- **Agreement:** two numbers agree when both are `null` or both finite with |a − b| ≤ 1e-9 (approved: "to 1e-9");
  booleans, ranks, strings and counts agree when equal. A field absent from both sides agrees; a field absent from one
  side is false (the runner writes `condition_point`, `multiplicity` and `p_single` only when set, and `B`,
  `undefined` and `undefined_share` only for Boot evidence: 5.3). Anything else is false: one side null, an
  unreadable file, an exception.
- **The mixed run** (Claude's choice): a refitted model's β̂ and se agree by section 10's tolerances, and its df
  exactly. The mixed Holm run's `p`, `p_holm` and `interval` ends, which follow from the reference fits, are not
  compared numerically; its booleans (`interval_check`, `holm_stopped`, `rejected`, `point_ok`, `passed`), its ranks
  and the tests' `status` strings must be equal, and its other values (`step_alpha`, `interval_level`,
  `multiplicity`, `condition_point`) agree as above.
- **Same inputs:** every input's sha256 equals the runner's `inputs.json`.
- **Console** (fixed lines only, nothing on stderr):
  - `same inputs as the runner: true|false`;
  - one line per test in family order, `<name>: true|false`, with ` (mixed not re-derived)` appended where 10 says
    so;
  - `holm bootstrap: true|false`, `holm mixed: true|false`;
  - one line per member, `<mNN>: true|false`;
  - `bh: true|false`;
  - `all agree: true|false`.
- Exit 0 when the last line is true, 3 otherwise. Its `report.json` holds each sub-check's result and a fixed reason
  code per false; exception text goes to `errors.txt` (the G2 check's form, `analysis/h1h2_check.py:7-24`).
- **Not re-derived here** (the G3 entry says so; runbook section 7): the sensitivity readings, E1 and E1 adjusted, the
  per-n readings, `h4_routes_agree`, a failed mixed fit, the evaluator's own export and per-edit matched points.

## 12. Sensitivity readings (runner and H1/H2 module; not re-derived)

### 12.1 H1/H2 (the module)

"Without truncated loops" (`PREREG.md:1201`; runbook section 1 item 5): the same calls, with every loop whose line
has `truncated` true left out before `inference.reads`, on both sides (Claude's choice; G2 gave "without truncated
reads", `analysis/h1h2.py:304-310`). A paired cell left without its partner drops out (`shared_cells`). A frozen
function refusing its input there is `{"computed": false, "refused": "<type>"}`, not a stop. "Without approved
replacements" is the primary reading (section 4.1).

### 12.2 The runner

- **Without truncated loops:** `f0_f1` and every member built from loop rows (m01-m04, m08-m17) are recomputed with
  truncated loops left out on both sides before the call (for m12-m17, `analysis/online_fpr.py:59-64`, reading 6);
  the H1/H2 tests take the module's reading. The export-based tests (`h3_*`, `tau`, `h4_cut`, m05-m07) cannot be
  recomputed from the confirmatory exports. Whether their reading is owed (computed at M4) or read at G3 from a
  non-confirmatory evaluator run named before the go is the researcher's open decision (14.3). Until it is answered,
  they are `not_computed` with that reason, and this reading's Holm runs only over a full family of 8, or not at all
  (BH likewise only over all 17 members; Claude's extension of the same rule). With any of them not computed, no Holm
  or BH run is made: each recomputed test and member is reported with its claim and its evidence's `summary(claim)`
  alone (point, intervals, p, `undefined_share`), labelled as a sensitivity reading that decides nothing. If the
  researcher chooses the run at G3, taking its export here is a change to this file and to the runner, made before
  the go.
- **Without approved replacements:** `{"same_as_primary": true}` when the run-id list holds none; otherwise as above,
  with the replacement loops left out.
- **With not-done loops at their last nested K** (`PREREG.md:1207`): not computed; the G3 entry says it is owed
  (runbook section 1 item 5).

## 13. Claude's choices in this file

1. The output roots, file names and formats (sections 1, 4.4, 5.2-5.3), and the command forms (4.2, 4.5, 5.1, 11),
   among them `--current`, `--h1h2-commit`, `register` and `g3_synth`'s fixed names (5.1).
2. The run-id list's schema, its selection rule and key mapping and its `not_done` lists, and the real-evaluation
   file as a second file committed at A6 (2.1).
3. Row order: G2's (namespace, instance, draw, n) sort for every selection (3.3).
4. Outside H1/H2, a not-done loop the run-id list names is left out and listed, and an unlisted not-done loop or any
   other skip of `reads` is a stop and ask (3.1).
5. The H1/H2 module reads no run-id list; the runner stops if one touches its runs (4.1, 5.4).
6. The version statement as a committed file checked by sha256 (4.2).
7. Check 3 as exact canonical-JSON equality of G2's `tests` block (4.3).
8. The family's order for Holm's ties (7).
9. Member names, and m16 the rank-1 gate's, m17 the rank-2 gate's (8).
10. The seed labels `g3-m04` … `g3-m17` (9), fixed in the pre-run entry.
11. The reference fits' starts, grid size and tolerances (10), calibrated and fixed before the go.
12. The re-derivation takes the evaluator's export and per-edit matched points as given inputs (2.2, 11).
13. "Without truncated loops" read on the loop's `truncated` flag (12.1); until the researcher answers 14.3, the
    export-based tests `not_computed` in that reading, and its Holm and BH runs made only over full families (12.2).
14. `vprime_real_exclusions` read as amendment 30's replaced loops in namespace `real` (2.1).
15. The H1/H2 module's dry run skips the PREREG, commit, tree and frozen-file checks (4.2), and the fixture check's
    form: one folder generated once at the `ee37851` side, with its SHA256SUMS, read by both checkouts (4.5).
16. In the re-derivation's mixed Holm run, `p`, `p_holm` and the interval ends are not compared numerically (11).

## 14. Open points

1. *For the main session:* whether the re-derivation runs on the 285H (where every record is) or on the N100 after a
   copy (runbook section 11 estimates 1-2 GB more on the N100).
2. *For the main session:* the real grid's committed design config name and the real gate runs' committed settings
   sha256s, for the real-evaluation file (2.1).
3. *For the researcher:* "The 8 tests again without truncated loops" for the export-based tests (12.2). Claude's
   recommendation: the G3 entry reports these readings as owed, and they are computed at M4 by a non-confirmatory
   evaluator run (which B6 allows) on copies without the truncated loops' edits, as B9's filtered run is made
   (`PREREG.md:1539`). The alternative: that run is named before the go and read at G3. Until it is answered, 12.2's
   rule holds.
4. *For the main session:* how the N100's current `m2-fresh-seed` and `m2-train-cv` result files reach condition 3
   (5.1, 5.4), recorded in A3's entry.

## 15. Clarifications (2026-11-26)

*Added after the re-derivation's author listed 17 points where sections 2-11 did not give enough to code from
(items 1-17 below keep that list's numbers), and after the runner core's code was read for its choices that touch a
compared field (items 18-22). Every point is Claude's choice: section 13's list gains it as item 17, "section 15's
points". "The runner's form" means that the runner core already does this and need not change. "Runner must change"
marks the four points where it must (15.3). Nothing here changes a test, a claim, a seed, a B or a rule that an
approved text fixes. None of the sections the H1/H2 module's brief quotes (1, 3.1, 3.3, 4, 6, 7.1-7.3, 9, 12.1) is
changed. The items that cite 1, 3.1 and 6 bind only the runner and the re-derivation; none changes what the module
computes or writes. 15.4 lists what the module's brief would need. Code citations are to `main` at `ba0fa31`, as in
the rest of this file.*

### 15.1 The re-derivation's points

**1. `inputs.json`** (5.2, 11). It is one JSON object in section 1's form, with exactly these keys:
- `experiment` (`"g3"`), `run_id`, `synthetic` (true exactly in a dry run), and `prereg_version` (the runner's: the
  amended `df9d9b61…`, in a dry run too);
- `runlist`, `real_eval` and `top2`, each `{"path", "sha256"}`; `h1h2`, `{"path", "sha256", "h1h2_commit"}`, where
  `h1h2_commit` is null unless it was given;
- `exports`, `{"scm": E, "real": E}`. E is `{"run_id", "out_dir", "replicates_dir", "meta_sha256",
  "summary_sha256", "replicates_json_sha256", "fingerprint", "B", "prereg_sha256", "input_runs", "copies"}`:
  - the export index's run id;
  - the two folders;
  - the sha256 of `out_dir/meta.json`, of `out_dir/summary.json` and of `replicates_dir/replicates.json`;
  - the fingerprint (item 10);
  - the index's `B` (an integer), `prereg_sha256` and `input_runs`;
  - `copies`, `{"<key>": {"path", "sha256"}}`, for each `*/results.jsonl` key of that evaluation's copies map
    (2.2).

  The arrays file needs no entry of its own: the index records its sha256, and the reader checks it
  (`gates/evaluate.py:1128`, `:1150-1152`);
- `design_configs`, `{"scm", "real"}`, each `{"path", "sha256"}`;
- `b6_loop_list_sha256`; `current`, `{"<run>": {"path", "sha256"}}`; `raw_root` and `committed_root`;
- `B`, `{"primary_tests", "members_1_4_8_17", "members_5_7", "tau", "h3_h4": {"scm", "real"}}`, all integers: the
  runner's B, its members' B, the SCM export's B, the smaller of the two exports' B, and each export's B;
- `seed_labels`: section 9's eleven labels.

A path under the repository is written relative to it, with forward slashes; any other path is written as given.
Each `sha256` that sits beside a `path` (`h1h2`'s and each copy's included), and `meta_sha256`, `summary_sha256` and
`replicates_json_sha256`, is the sha256 of the file's bytes (section 1). E's `prereg_sha256` is the value the index
records, `fingerprint` is item 10's, and `b6_loop_list_sha256` is condition 2's.

*"Same inputs" (11) compares these, exactly:*
- the sha256 of the four files (`h1h2` against the re-derivation's `--h1h2-output`);
- for each export, every key of E except `out_dir` and `replicates_dir`, with `copies` compared as the same set of
  keys and, for each key, its `sha256` only (not its `path`);
- both design configs' sha256;
- `prereg_version`, `B` (item 2) and `seed_labels`.

Paths, `raw_root`, `committed_root`, `current` and `b6_loop_list_sha256` are not compared, since B6 is not re-derived
(11). A compared key that one side lacks is false. Loop records have no sha256 here: the comparison of values covers
them. *The runner's form, except for a copy's sha256 (15.3 item 1).*

**2. B** (1, 11). The B values come from `inputs.json`'s `B`:
- `primary_tests` is used for `f0_f1`. The H1/H2 file's `B`, and the length of each of its replicate arrays, must
  equal it;
- `members_1_4_8_17` is used for members 1-4 and 8-17;
- H3, τ, H4 and members 5-7 use the exports' own B, which must equal `exports.<side>.B` and the `members_5_7`, `tau`
  and `h3_h4` entries.

A real run refuses unless `primary_tests` is 20,000, `members_1_4_8_17` is 2,000 and each export's B is 20,000.

In A11's dry run:
- one B is passed to `g3_synth`, to the H1/H2 module's dry run and to the runner;
- the members take the smaller of B and 2,000;
- B is also the primary count of replicates that B7's check requires. This is the runner's listed dry-run
  replacement, the one `tests/test_post_freeze.py` uses, so the runner's B and the exports' B must be the same.

*The runner's form, except for the exports' B in a real run (15.3 item 3).*

**3. A claim** (5.3, 6.6). A claim is written as an object with exactly the keys `kind`, `lo`, `hi`,
`point_at_least` and `side`, a key it does not use being null:
- band(lo, hi): `kind` `"band"`, with `lo` and `hi`;
- at_least(x): `kind` `"at_least"`, with `lo` = x;
- at_most(x): `kind` `"at_most"`, with `hi` = x;
- nonzero: `kind` `"nonzero"`, with `lo` and `hi` null.

Only `h4_cut` sets `point_at_least` (0.3) and `side` (`"positive"`). Members m08-m17 have both null, so they are
two-sided. No other spelling is used. A claim is compared as its five values, numbers to 1e-9
(`analysis/inference.py:171-213`, `:542`, `:600`). *The runner's form.*

**4. Ranks** (6.7). `rank` counts from 0, after a stable sort by p. Equal p values keep the family's order in Holm
and the order m01 … m17 in BH (`analysis/inference.py:473-503`, `:524`). BH's rows carry no rank. *The runner's
form.*

**5. A test row's `not_testable`** (5.3, 6.7). It is a list of method names, in the order `"bootstrap"`, `"mixed"`:
the methods whose evidence has no point and is not a failed fit. It is empty otherwise, and τ's can name only
`"bootstrap"`. The lists are compared as lists. Inside a method's block, `not_testable` (where present) is the
reason's text, and it is not compared (`analysis/inference.py:462-469`, `:585`, `:600-601`). *The runner's form.*

**6. H3's chosen gates** (5.3, 7.4).
- The mixed side: `extra.mixed.chosen` holds its chosen gate (null when the side is not testable), and
  `extra.mixed.ties` (a list) sits beside it.
- The bootstrap side: `extra.chosen_at_point` (null when every point is undefined), `extra.ties_at_point` and
  `extra.selected_share` (`{gate: share}`).

No other key holds them (`analysis/post_freeze.py:604-612`; `analysis/mixed_model.py:738-742`, `:753`, `:772`).
*The runner's form.*

**7. Each member's counts** (5.3). A member's `extra` holds exactly these compared keys, as integers unless stated:

| Member | Keys |
|---|---|
| m01 | `n_loops` (its rows: `luna` at all three n) and `instances` (the distinct `instance_id`s among them) |
| m02 | `n_loops` (the loops `h1_logk` keeps, item 15), `instances` (the distinct `instance_id`s among them; null when untested) and `status` (`"tested"` or `"untested"`) |
| m03, m04, m08-m11 | `n_pairs` (the shared cells), `only_a` and `only_b` (side a's and side b's cells without a partner), and `instances` (the distinct `instance_id`s among the shared cells; 0 when there are none) |
| m12-m17 | `shared_cells`, `usable_cells`, `instances` (as above, over the shared cells), `only_a` (gated cells without a partner) and `only_b` (greedy cells without a partner) |
| m05-m07 | none |

(`analysis/inference.py:802-815`, `:1080-1109`; `analysis/online_fpr.py:245-260`.) The runner also writes other keys
there (m05's and m06's `B`, and m07's per-stratum `same_edits`); they are recorded and not compared.

A test's `extra` is as 5.3 lists it:
- `f0_f1`: `n_pairs`, `only_a`, `only_b` and `instances`;
- τ: `tau_gates` (in 7.7's order), `left_out` (`{gate: reason}`), `per_stratum` (τ-b per stratum, when computed)
  and `B`;
- `h4_cut`: `gate`, `rank`, `acceptance_share`, `fpr_gate` and `fpr_greedy`, all null when there is no gate.

Only the four names 5.3 lists are compared. *The runner's form.*

**8. A Boot without a point** (6.4, 6.6). Its p is 1 for every claim, and `interval_check`, `rejected`,
`point_ok`, `passed` and `met_unadjusted` are false. Its intervals are still the quantiles of its replicates
(`analysis/inference.py:248-249`, `:272-273`, `:290-291`, `:366-377`). *The runner's form.*

**9. Intervals** (1, 5.3). `interval`, `ci95` and `ci90` are each a list `[low, high]`, with an unbounded end null.
An interval is never written as an object (`analysis/inference.py:299`, `:311-313`, `:525`). *The runner's form.*

**10. `export_fingerprint`** (2.3, 7.8). It is the sha256 of an export's index, written as canonical JSON. The index
is the export's `replicates.json`, read as JSON and left unchanged. The canonical form is Python's `json.dumps` with
the keys sorted at every level, the separators `,` and `:` (no spaces) and `ensure_ascii` false, encoded as UTF-8
(`analysis/post_freeze.py:149-155`). So non-ASCII characters are kept as they are, floats are written by `repr`,
integers stay integers, and strings are escaped as that function escapes them. This is 4.3's canonical form, except
that 4.3 leaves `ensure_ascii` at its default.
- `top2.json`'s `export` is one such 64-hex string. It must equal the SCM export's fingerprint, and `top2.json`'s
  `run_id` must equal the run-id list's `b6.scm_evaluation_run_id`; otherwise the run stops and asks
  (`top2-export`).
- H4's gate is then the one 7.8 gives: among `order`'s rows that have a `rank` and whose gate is one of τ's gates,
  the row with the lowest rank (`:808-822`).

*The runner's form.*

**11. How `g3_synth` makes its exports, and how the table is rebuilt** (2.2, 5.1, 7.4, 7.8).

*The exports.* `g3_synth` never uses the evaluator's mode for generated edits. It writes harness-shaped loop records
under `raw/` and `committed/` and the gate result files under `copies/<run>/results.jsonl`. It then runs
`gates.evaluate` twice, each time as an ordinary run on records (`synthetic` false):
- the SCM run on `m2-f1-grid`, in the seed namespace `scm`;
- the real run on `m3-real-greedy`, in the seed namespace `real`.

Each run:
- takes its four gate runs' copies as `--gate-results`;
- runs under the amended PREREG `df9d9b61…`, with the git check of the PREREG guard turned off;
- uses that namespace's default settings with `bootstrap` = `primary_bootstrap` = B. These are checked equal to the
  frozen settings on every field except `bootstrap`, `primary_bootstrap`, `ci` and `chunk`;
- runs with the primary count set to B (`gates/evaluate.py:1600-1652`).

So each index records `synthetic` false, `exploratory` false, one loop namespace, its `input_runs`, and
`prereg_sha256` `df9d9b61…`. `top2.json` is `post_freeze.top2` on the SCM evaluation, written as `write_top2` writes
its body. A11 uses the `full` profile, which takes the committed configs and names them by their repository paths.
The `small` profile, used by the tests, writes subset configs under `configs/` and names them relative to the
synthetic root.

*The rebuild.* It is the same for a dry export and a real one:
1. `gates.evaluate.load_loops` runs on the evaluation's input runs, under the raw root:
   - on the SCM side, `b6.input_runs`, which condition 1 makes the export's;
   - on the real side, the real-evaluation file's `input_runs`, which must be the export's (15.3 item 2).
2. Its `prereg_version` is the amended `df9d9b61…`. That is the PREREG.md that the guard checks; the version an
   export records is never used here. The PREREG path is the repository's PREREG.md.
3. The git check is on in a real run and off in a dry run.
4. The evaluator settings are the frozen settings of the export's recorded PREREG version for its seed namespace:
   B7's expected settings (`analysis/post_freeze.py:262`, `:272-273`). They equal the index's `settings` on every
   field except `bootstrap`, `primary_bootstrap`, `ci` and `chunk`, and none of those four enters the table
   (`analysis/inference.py:1251`).
5. The gate settings are the defaults, which must equal that version's frozen gate settings; otherwise the run stops
   and asks (`gate-settings`).
6. `build_table` runs with that evaluation's `*/results.jsonl` copies, in the order its copies map lists them; then
   `strata_masks` and `matched_points` (`gates/evaluate.py:435-458`, `:856-898`, `:1253-1260`, `:1379-1389`).

*The runner's form.*

**12. Where the copies are** (2.2, 5.1, 11). With `--copies-root DIR`, both evaluations' copies are at `DIR/<key>`.
Without it, each evaluation's copies are at `results/raw/gates-eval/<its run_id>/inputs/<key>`. `b6-check` always
takes the default. A11 passes `--copies-root <synthetic root>/copies` (item 18). *The runner's form.*

**13. H1's diagnostics, as section 10 reads them** (4.4, 10). The diagnostics are the fit's summary
(`analysis/mixed_model.py:823-830`):
- `sigma` is a list. With `residual` `"su"` (the decided model) it holds one value, s = √φ: the residual SD in units
  of σ0/√n. Row r's SD is therefore s·σ0_r/√n_r, in nats (`:943-946`, `:1069`).
- `a` is the intercept of ln μ in nats, with ln n not centred: ln μ = a + b·ln n + u + w (`:1070`). This is the form
  `loglink_grid` takes.
- `sd_instance` and `sd_draw` are SDs. Each is 0.0 at its boundary, and `sd_draw` is null when there is no draw term
  (`:1072-1073`).
- `at_boundary` and `held_flat` are lists of the names `"log_sd_instance"` and `"log_sd_draw"` (`:1050`,
  `:1059-1062`).

The start taken from the module is (a, b, ln s, ln sd_u, ln sd_w), over the SDs that are not at their boundary. A
name in `at_boundary` drops that intercept from the reference model (10).

No change to section 4 is needed.

**14. Which loops a selection counts** (2.1, 3.1).
1. For each run of `runs`, the run's loops are those its committed `partition.json` lists, or its raw loop folders
   when it has no partition. A loop with a `spec.json` is matched by 2.1's mapping.
2. A loop whose `<run_id>/<loop_id>` is in `excluded` is dropped first.
3. A matched loop whose `spec_fields` differ (item 19) is a stop and ask (`spec-fields`), never a silent leave-out.
4. The count is the matched loops, whatever their state, plus the loops of those runs that `not_done` lists and that
   never started (no `spec.json`); both are counted after `excluded`. It must equal `expected_loops`, else the run
   stops and asks (`selection-count`).
5. A matched loop that is done enters. A matched loop that is not done is left out if `not_done` lists it, and is a
   stop and ask (`unlisted-not-done`) if it does not.
6. A loop that `not_done` lists is a stop and ask (`not-done-list`) when it is done, or when it is not one of step
   4's counted loops (matched, or never started, both counted after `excluded`). This follows B6, which stops when a
   pending loop becomes done (`PREREG.md:1532`).
7. A replacement loop gets no special treatment: it enters when its run is in `runs` and its spec matches
   (`PREREG.md:1177`; the never-started loops, `analysis/loop_summary.py:192-200`).

*The runner's form. It replaces the re-derivation's reading, which counted before replacements and read a listed
loop that is done.*

**15. Member 2's usable read** (3.1, 8). The `k300` selection's loops enter as item 14 says, the done ones only.
Their lines are sorted by 3.3's key and handed to `h1_logk`. It leaves out, and never stops on, a loop that at any K
of 10, 30, 100 and 300 has no read, has an unknown T_K, or has a σ0 that is missing, null or zero. Truncated reads
are kept (`analysis/inference.py:621-623`, `:1058-1076`).

Two cases are refused there, and the run stops and asks (`member`, `:1084-1085`):
- two loops in one (namespace, instance, draw, n) cell;
- loops of two settings.

A loop whose records cannot be read into a line stops the run earlier, when its selection is read, before any member
is computed.

*The runner's form.*

**16. Index 0** (3.2). Its record's `proposer_kind` is `"starter"` or `"c2-base"` (C2's base model), the harness's
two index-0 kinds (`harness/records.py:498-499`, `:536`). V_0 and T_0 are read from it either way
(`analysis/loop_summary.py:609-610`). *The runner's form.*

**17. The multiplicity of an H3 mixed side that is not testable** (7.4). It is 1, so its block has no
`multiplicity` and no `p_single`. Only a fitted Wald estimate at n = 200 carries 2; a failed fit there has 1
(`analysis/mixed_model.py:753`, `:770-771`; `analysis/inference.py:302-307`). *The runner's form.*

### 15.2 Further points where the two programs could differ

**18. A11's paths** (5.1, 11). The re-derivation is given every path, `<root>` being the runner's
`--synthetic-root`:
- `--runlist <root>/runlist.json`, `--real-eval <root>/real_eval.json` and `--top2 <root>/top2.json`;
- `--scm-eval-out <root>/eval-scm/out` and `--scm-replicates <root>/eval-scm/replicates`;
- `--real-eval-out <root>/eval-real/out` and `--real-replicates <root>/eval-real/replicates`;
- `--raw-root <root>/raw`, `--committed-root <root>/committed` and `--copies-root <root>/copies`;
- `--h1h2-output`: the file the runner took as `--h1h2`. In A11 that is the module's own dry output,
  `results/raw/g3-h1h2/<dry id>/h1h2_g3.json`, never `<root>/h1h2_g3.json` (the synthetic file `g3_synth` writes with
  `--h1h2-run-id`, for the runner's own tests);
- `--runner-output` and `--runner-inputs`: `results/raw/g3/<dry id>/g3.json` and `inputs.json`.

Each `-sha256` argument is the sha256 of its file. A relative design config resolves under the folder that holds
`--runlist` first, then under the repository, in a dry run; in a real run it resolves under the repository only.
*The runner's form.*

**19. A selection's other keys** (2.1).
- `proposer` is null, or an object that holds any of `label`, `kind` and `model`. A key that is absent or null
  constrains nothing: the generated `tpe` and `c2` selections give `kind` alone.
- A `spec_fields` value is equal to the spec's when the key is in `spec.json` and the two values are the same
  canonical JSON (item 10's form).

*The runner's form.*

**20. H4's two points** (7.8).
- The bootstrap's point is 1 − FPR_gate/FPR_greedy from the export's two `native_fpr` points.
- The mixed side's `condition_point` is the same ratio from the counts (`analysis/inference.py:892`, `:1224-1225`;
  `analysis/mixed_model.py:668`).

The two agree only to about 1e-9 relative (`analysis/inference.py:1437-1439`), so each is computed by its own route.
The mixed side's df is datasets − 1, counted over the counts' loops, which are those with at least one edit among the
per-edit points of `pooled` (`analysis/mixed_model.py:649`; `analysis/inference.py:896`). *The runner's form.*

**21. Keys that are absent by design** (5.3, 11).
- τ's row has `mixed` null. Its place in the mixed Holm run is not reported, so it is not compared.
- Member 2's untested evidence, like any `NotTestable`, has `point` null, `ci95` and `ci90` `[null, null]`, `p` 1 and
  `not_testable`. It has no `B`, `undefined`, `undefined_share` or `undefined_rule`, so those keys are absent on both
  sides (`analysis/inference.py:379-381`, `:462-463`).

*The runner's form.*

**22. `not_done` in `g3.json`** (5.3). A loop that never started has a null `cell`. The entries are sorted with the
null cells last, then by the cell's values as text, then by loop. It is not compared. *The runner's form.*

### 15.3 Runner must change

1. **A copy's sha256** (5.2). `inputs.json` records the sha256 of each copy's bytes as the runner read them, not the
   value that the run-id list or the real-evaluation file records. A real copy whose bytes differ from the recorded
   value is a stop and ask (`real-evaluation`). The SCM copies already pass B6's condition 3 on their bytes.
2. **The real table's input runs** (2.1, 2.2). The real-evaluation file's `input_runs` must equal the real export's
   index `input_runs`, else the run stops and asks (`real-eval`). The readers already check the file's `run_id`
   against the export.
3. **An export's B in a real run** (1). Each export's B must be 20,000, else the run stops and asks
   (`scm-evaluation` or `real-evaluation`). B7's check alone accepts any B of at least 20,000
   (`analysis/inference.py:1304-1308`).
4. **A refused sensitivity reading** (4.4). The runner also accepts `readings.without_truncated_loops` as
   `{"computed": false, "refused": …}`, with all three tests counted as refused in that reading. Today it accepts that
   form only in place of one test's block, or of one method's block within it, and stops on a whole reading written
   so (`h1h2-file`), although 4.4 writes a refused reading in just that form.

None of these changes a statistic. Items 1-3 make the runner refuse an input that the re-derivation would refuse.
Item 4 makes it accept 4.4's form, in a reading the re-derivation does not re-derive (11).

### 15.4 Needs the H1/H2 sections (not written here)

1. **4.4, `synthetic`.** The runner requires it to be true exactly when the run id starts with `dry-`. 4.4 shows only
   the real run's `false`.
2. **4.2, the dry run's B.** A11 passes the module the same `--bootstrap B` as `g3_synth` and the runner (item 2). The
   runner stops unless the file's `B`, and the length of each of its replicate arrays, equal that B. 4.2's form
   allows this; the module's brief should say it.

The main session adds 15.4's points to the H1/H2 module's brief before it is sent, or to that PR's review if the brief
has already been sent.

### 15.5 For the researcher

Nothing. These points clarify approved texts.

## 16. Clarification (2026-11-27): members 12-17's replicates are rounded before their p-values and intervals

*Added after A11's dry run (`dry-g3a11-1`, on generated data only), in which the re-derivation and the runner
disagreed on the p-values of members m15, m16 and m17 (and so on BH), while their points, intervals, seed labels and
counts agreed. The researcher chose this route on 2026-11-27: members 12-17's point and replicates are rounded, as Claude's reading
of `PREREG.md:1125` and not a PREREG amendment (the decisions entry of 2026-11-27 that records A11). It is Claude's
reading, not an amendment: `PREREG.md:1518` and decisions `:3270` make an ambiguity found while coding after the first gate unit
"Claude's reading", and `PREREG.md` is unchanged. Section 13's list gains it as item 18. Nothing else in sections 1-15
changes. No real value of members 12-17 had been computed when it was written.*

**The cause.** Members 12-17 are the online FPR contrasts (section 8; `PREREG.md:164-165`), each a two-sided
`nonzero()` claim at B = 2,000. Their per-cell differences are small fractions of counts, such as ±2/3, ±1/2 or 0, so
many replicates (section 8: Σ w·use·d / Σ w·use) are exactly 0 in exact arithmetic. In floating point the adding
order, which the weight matrix's memory layout and the BLAS kernel decide, leaves some of them at ±1e-17 instead of 0.
`PREREG.md:1125`'s p counts the replicates with θ* ≤ θ0, so an exact tie at 0 counts in both tails (section 6.4). A
replicate pushed off 0 drops out of one tail, so the computed p can fall below the rule's value but never above it: by
2/(B + 1) for each such replicate that leaves the smaller tail, and not at all when it leaves the larger one. Two
correct programs that add in different orders can therefore get different p-values. This is the gap B4 closed
for H3's selection and θ and for τ (`PREREG.md:1527-1528`, section 6.9).

**The rule.** For members m12, m13, m14, m15, m16 and m17 only, the full-sample point and every bootstrap replicate
are rounded with section 6.9's rounding, `numpy.round(x, 12) + 0.0` (NaN stays NaN, a missing value stays missing),
before anything is computed from them: the p-value (sections 6.4 and 6.6), the 90% and 95% intervals, the undefined
count and share, and BH (section 6.8). Ties are exact equality of the rounded values. With this rule, both programs' tests check each
member's p against the p computed in exact rational arithmetic from the same weights, and A11's re-run of the dry
run with the committed code shows the two programs agreeing on every line (the decisions entry that records A11).
The rounding moves an interval end by at most half a unit in the twelfth decimal.

**Where it applies.**
- **The runner:** in its online FPR members (`fpr_online`), after `analysis/online_fpr.py`'s contrast returns, the
  evidence is rebuilt from the rounded point and replicates, with the same undefined rule ("against"). The frozen
  files and `analysis/online_fpr.py` do not change.
- **The re-derivation:** the same rounding of its own point and replicate arrays for members 12-17, before its p-value
  and intervals.
- **The comparison** (section 11) is unchanged: 1e-9.

**Where it does not apply.** Every other test and member keeps sections 6-8 as written:
- **H4's cut** keeps the frozen code's comparisons (`PREREG.md:1528`). Its FPRs are exact ratios of integer sums, so
  equal FPRs come out bit-equal.
- **Member 2** stays unrounded, though it is exposed in principle: a loop whose O_SU is flat from K = 10 to 300 has
  slope 0 in exact arithmetic but about ±1e-16 in floating point, so a replicate that draws only such loops is a tie
  at 0 that the two programs can break differently. The dry run had no flat loop. A member-2 disagreement in the real
  comparison is to be read with this cause first.
- **H3 and τ** already have B4's rounding.

The main session's diagnostic scripts on the dry run's generated data (not committed; the decisions entry that
records A11 describes them) found no other test's or member's p moved by the same rounding.

**Tests.** Each program gains a test on a hand-built online FPR fixture whose cells' d include ±2/3, ±1/2 and 0. The
test asserts the member's p equals the p computed in exact rational arithmetic, and is unchanged when the weight
matrix is given in the other memory layout.
