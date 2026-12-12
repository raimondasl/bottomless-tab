# Sheet `early`: the instrument checks and the early runs (K1, the proposer diagnostics, the pre-screen and admission, the real-data checks, the TabICL anchor, the PIT checks, the red-team image, the loop sample)

For the independent re-derivation recorded in `results/decisions.md:12042-12129`. A blind writer implements
`analysis/rederive/early.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field
names, paths, settings and file pins.

Pointers into `harness/` (other than the files section 9 names), `bottomless/` (same), `docs/`, `PLAN.md`,
`PREREG.md`, `instances/` and the named decisions lines are for the writer. Pointers into `analysis/`, `controls/`,
`anchor/`, `real/`, `gates/` and the off-limits harness and bottomless files are for the main session and a miss
investigator only; the writer never opens them (section 9). "**[from the original's code]**" marks a choice that no
approved text settles and that this sheet restates from the original's code. A match on such a point shows only that
the original computes what its own choice says.

## 1. What it re-derives

Fourteen small, unrelated readings from the months before the main grid, all printed in the instrument and design
sections and Supplement A3/A4:
- **K1 (C06):** the inverse-variance pool over instances of the stored per-cell C1-acc optimism, per n, with its SE;
  the range of the cell means; a fresh simulation of the identical attack (own seeds) for the simulation's mean and
  SE per n; and the runs per cell (a setting, class T).
- **The proposer diagnostics (A4, D6, C79):** failure and prompt counts from the committed unit records of three
  diagnostic runs, and D6's two-sided exact McNemar p (Haiku 5.5 against GLM-5.3 at effort low).
- **The pre-screen and admission (S3, T1):** the round-A pre-screen's candidate count and admission share for the
  plain logistic starter; each admitted card's largest single-family closure, and the fewest and most nodes among the
  admitted cards (from the public cards).
- **Real data (T11):** raw rows and test-pool rows of the seven pinned OpenML datasets, from the ARFF files; δ's
  headroom term of the six primary datasets, from the real reference pairs.
- **The anchor (R33):** criterion 4's quantity for four instances, from the stored T_anchor and the ref-hpo pairs.
- **The PIT checks (S3):** the smallest stored G0 PIT KS p, and the exploratory re-check's pooled rows and KS p,
  regenerated from the public test key with the library's oracle.
- **Two texts and a share:** the red-team record's full image digest (C05, class T) and the shared loop sample's share
  (C48, computed from the design config).

## 2. Where it runs

**Official machine: the N100**, as the plan's table says (`results/decisions.md:12075`). No split. Reasons:
- Every input is on the N100: committed result records read through code (unit records, K1 and G0 cells, candidate
  tables, reference pairs, the red-team record), the instance cards, the design config, the OpenML ARFF cache in
  `data/real/` (gitignored, md5-pinned), the N100 anchor part in `results/raw/m4-anchor/`, and the 285H anchor part,
  which the researcher copied to `~/bll-transfer/m4-w2/part-h285.jsonl` on the N100, outside the checkout
  (`results/decisions.md:10989-10995`; its sha256 matches the anchor run's pin, section 3.12).
- The PIT re-check needs only the public test key and the library (`bottomless/`), no master seed.
- No `arrays.npz` and no loop record is read.

**What the N100 holds** (`ls`, names only):
- `results/raw/`: `c5-calibration`, `diag`, `g2-n100`, `g3`, `g3-a11`, `g3-a2`, `g3-h1h2`, `g3-n100`, `g3-rederive`,
  `g3-synth`, `gates`, `llm-smoke`, `loops`, `m4`, `m4-anchor`, `m4-n100`, `m4-sonnet-readings`, `memlog`, `real-ref`,
  `ref-hpo`, `runs`, `runs-retired`, `strategy-audit`, `strategy-tag`, `transfer`. There is no `results/raw/k1` and no
  raw folder for `oracle-g0`: their stored cells are the lowest stored output.
- `results/raw/m4-anchor/`: `part-n100.jsonl` (read), `combine.stdout`, `combine.stderr`, `export-n100.stdout`,
  `export-n100.stderr` (never read).
- `results/raw/diag/`: `diag-20261007` (`events.jsonl`, `prompts`, `recheck-2`, `tmp`, `u`), `diag-20261008h`
  (`events.jsonl`, `prompts`, `tmp`, `u`), `diag-20261021b` (`events.jsonl`, `outcomes.jsonl`, `prompts`,
  `sample-outcomes.json`, `tmp`, `u`), plus probe runs. **None is read**: the committed `units.jsonl` files are the
  runs' unit records, and `outcomes.jsonl` and `sample-outcomes.json` must never be opened (D5's operational-only rule,
  `results/decisions.md:3048`).
- `results/raw/ref-hpo/ref-hpo-20261004/` and `results/raw/real-ref/real-ref-20261029/` (per-pair folders with
  `pair.json`, `rows.npz`, `spec.json`, `trials-*.jsonl`, `units.jsonl`): not read; the committed pair files stand in.
- `data/real/`: `openml-<id>-v<version>-<name>.arff` for the seven datasets (read), and the original's parsed caches
  `*.parsed.npz`, `*.parsed.json`, `*.provenance.json` (never read: they are the original parser's output).
- Pilot loops with full attempts and `arrays.npz` (`results/raw/loops/pilot-luna-20261010`,
  `pilot-controls-20261010`, `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006`): not needed by this unit.

**Trying the program.** The official inputs are on the N100, so a try is a run. The writer may run the program but
must not open its output files (`values.json`, the side files) or print any value; it checks only the console
(counts, pin and cross-check results, paths, sha256s). Logic and formats are tested with `--self-test` on synthetic
files (section 8). The PIT stage takes CPU for tens of minutes: run it only when no timing-sensitive run is live on
the N100.

**The shared first-stage programs** (`docs/rederive/loops.md`, `edits.md`, `replay.md`) are **not inputs**: no token
needs a per-loop, per-edit or replay quantity, and their official runs are on the 285H. Two of their small rules are
reused and implemented here directly:
- the reference-pair lookup of `loops.md` section 4.10 (steps 1-5), applied to the key (`main`, instance, draw 0)
  for R33 (section 4.8);
- the loop-sample rule of `edits.md` D12 ("Sample"), applied to the design config for C48 (section 4.7). If an
  `edits` output `scm/sample.json` is passed (`--edits-sample`), its sampled loop ids are compared with this
  program's (a cross-check, recorded true or false).

## 3. Inputs and formats

### 3.1 Command-line options with defaults

| Option | Default | What |
|---|---|---|
| `--out` | required | output folder (section 8) |
| `--raw-root` | `results/raw` | accepted for the shared interface; only `m4-anchor/part-n100.jsonl` is read under it |
| `--diag-root` | `results/diag` | the diagnostics' committed run folders; only `<run>/units.jsonl` is read |
| `--k1-run` | `results/k1/k1-g0-20261002` | only `cells.jsonl` and `meta.json` are read |
| `--sim-runs` | `600` | runs per n of the C1-acc simulation (section 4.4) |
| `--design-config` | `harness/configs/m2-f1-grid.json` | the luna F1 grid's run config (C48) |
| `--edits-sample` | none | optional `edits` output `scm/sample.json` (cross-check only) |
| `--anchor-part` | repeatable; default the two parts of section 3.6 | anchor part files |
| `--ref-root` | `results/ref-hpo` | ref-hpo pair files `<run>/pairs-*.jsonl` |
| `--instances-dir` | `instances` | the admitted cards `pool-*.json` |
| `--oracle-g0-run` | `results/oracle-g0/oracle-g0-20261003` | only `cells.jsonl` and `meta.json` are read |
| `--pit-instance` | `pool-003` | the PIT re-check's card |
| `--pit-sets` | `7` | independent fresh sets (the original's default) |
| `--pit-rows` | `200000` | rows per set (the original's default) |
| `--skip-pit` | off | puts the two re-check tokens in `not_computed` (tries only) |
| `--prescreen-csv` | `results/prescreen/prescreen-20261001-a/candidates.csv` | pre-screen round A |
| `--admission-csv` | `results/admission/admission-20261002/candidates.csv` | master-key admission |
| `--admission-meta` | `results/admission/admission-20261002/meta.json` | its admitted list (cross-check) |
| `--real-cache` | `data/real` | the pinned ARFF files |
| `--real-check-meta` | `results/real-check/real-check-20261004b/meta.json` | settings cross-check only |
| `--real-ref-run` | `results/real-ref/real-ref-20261029` | real reference pairs `pairs-w*.jsonl` |
| `--redteam-meta` | `results/redteam/redteam-20261004/meta.json` | the red-team run's record |
| `--docker-inspect` | off | also ask the local Docker for the image id (cross-check only) |
| `--max-minutes` | `20` | time budget per invocation; stages resume (section 8) |
| `--self-test` | off | synthetic checks, never official |

### 3.2 The diagnostics' unit records

Files: `<diag-root>/diag-20261021b/units.jsonl` (the second-proposer diagnostic), `<diag-root>/diag-20261008h/units.jsonl`
(the Haiku 5.5 test), `<diag-root>/diag-20261007/units.jsonl` (rounds 1-3). JSON Lines, UTF-8, one object per
committed unit, written by `harness/diag.py` (off limits; the format is stated here). Fields used:

| Field | Type | Meaning |
|---|---|---|
| `unit` | str | the unit key, `<variant>/<loop_id>/a<4 digits>` |
| `variant` | str | the setting id, e.g. `v10`, `v12`, `v8s`, `v9s` |
| `prompt` | str | the prompt id, `<loop_id>/a<4 digits>`: a recorded attempt of the source pilot, shared across variants |
| `status` | str | `valid`, `failed` or `api_error` (below) |

Status meanings (`results/decisions.md:999-1006`, `:3029-3048`, `:3088-3096`): `valid`, the reply went through the
loop's own extraction, sandbox and scoring path and gave a valid proposal; `failed`, it failed at some stage (reply,
train, predict, CV), a reply cut at max tokens included; `api_error`, a unit whose tries all failed on errors that may
have been billed (in the second-proposer setup, the per-unit breaker of 2026-10-21, which counts such a unit as a
failure). Other fields (scores, `dT_ll`, `would_accept`, `orig`, ...) exist in the two older files and must never be
read or printed.

Keys: (`variant`, `prompt`) is unique within a run (refuse otherwise); `unit` equals `variant` + `/` + `prompt`.
Settings by variant (`results/decisions.md:3019-3026`, `:1209`): in `diag-20261021b`, `v10` is C1 (GLM-5.3 at effort
low), `v12` is C5 (claude-haiku-5-5 at effort medium); in `diag-20261007`, `v8s` is gpt-6-luna on OpenAI's Flex tier
at effort medium with the speed line; in `diag-20261008h`, `v9s` is claude-haiku-5-5 at effort medium with the speed
line, on `diag-20261007`'s frozen prompts.

### 3.3 K1

`<k1-run>/cells.jsonl`: JSON Lines, one object per (instance, n) cell, written by the K1 runner. Fields used:
`instance` (str), `n` (int, the validation size), `acc_mean` (float, SU: the mean over the cell's runs of the C1-acc
vote's optimism, stored rounded to 3 decimals **[from the original's code]**), `acc_se` (float, SU: its standard
error, sample SD with ddof 1 over √runs, stored rounded to 3 decimals **[from the original's code]**). The cell's SU
is the vote's validation accuracy minus its true accuracy on 10^6 private rows, over √(T_acc(1 − T_acc)/n)
**[from the original's code]**; it is stored, not recomputed. Other fields are not read.

`<k1-run>/meta.json`: `params.instances` (list of ids), `params.ns` (list of ints), `params.runs_per_cell` (int),
`params.K`, `params.feedback_digits`, `complete` (bool), `sessions[].exit_reason`, `sessions[].git_dirty`.

### 3.4 The design config (C48)

`harness/configs/m2-f1-grid.json`, read with `harness.config.load_config(path)` (allowed): its `loops` are
`LoopSpec`s with `loop_id`, `namespace`, `instance_id`, `n_val`, `draw`, `arm`, `proposer.kind`; `RunConfig.sha256`
is the sha256 of the file's bytes. Seed string: `bottomless-gates-loop-sample-v1` (`PREREG.md:1010`).

### 3.5 Instance cards

`<instances-dir>/pool-*.json`, JSON. Fields used: `nodes` (list, one entry per SCM node, the target included),
`target` (int index), `meta.admission.card_hash` (str), `instance_id`. `bottomless.scm.Instance.from_card(card)` builds
the instance (allowed); `Instance.card_hash()` must equal `meta.admission.card_hash`.

### 3.6 The anchor parts and the ref-hpo pairs (R33)

Parts (JSON Lines, one canonical-JSON object per instance, LF): `<raw-root>/m4-anchor/part-n100.jsonl` and
`~/bll-transfer/m4-w2/part-h285.jsonl` (expand `~` to the user's home). Fields used: `instance_id`, `card_hash`,
`namespace` (`main`), `draw` (0), `T_anchor` (float, nats: TabICL's exact log-loss against the oracle's P on the
instance's 10^6 private rows, `PREREG.md:308-321`), and `R_ref`, `T_start` (copied by the original from the pair;
cross-check only). Each instance appears in exactly one part.

Pairs: `<ref-root>/ref-hpo-20261004/pairs-*.jsonl`, the format of `loops.md` section 3.5. Fields used: `namespace`,
`instance_id`, `draw`, `card_hash`, `status`, `R_ref` (host), `T_start`.

### 3.7 The G0 oracle cells (S3.pit_min_p)

`<oracle-g0-run>/cells.jsonl`: one object per admitted instance. Fields used: `instance` (str), `pit_n` (int, rows of
the PIT sample), `pit_ks_stat` (float, the one-sample KS distance D of the latent PIT values against U(0, 1)),
`pit_ks_p` (float, its two-sided p). `<oracle-g0-run>/meta.json`: `params.n_pit`, `params.instances`, `complete`.

### 3.8 The pre-screen table (S3.prescreen)

`--prescreen-csv`: CSV with a header line, standard quoting. One row per (candidate, metric, starter). Columns used:
`candidate_id` (str), `metric` (`log_loss` or `error`), `starter` (`logistic` or `logistic_c0.01`), `headroom` (float,
nats: T_start − R_ref on 20,000 exact-scored test inputs), `h_over_se_paired` (float or `inf`: headroom over the paired
SE at n_val = 2,000), `max_closure` (float or `nan`: the largest one-shot closure), and for cross-checks
`se2000_paired`, `closure_hgb_default`, `closure_rf_default`, `closure_mlp_default`. Missing numbers are written as
`nan` or an empty cell; read both as missing.

### 3.9 The admission table (T1)

`--admission-csv`: CSV with a header line; the `closures_json` cell is a quoted JSON object. One row per candidate
built. Columns used: `candidate_id`, `status`, `attempt`, `card_hash`, `admitted` (`True`/`False`), `n_nodes` (int,
cross-check), `max_single_family_closure` (float, cross-check), `fam_boosting`, `fam_bagging`, `fam_mlp`, `fam_spline`,
`fam_poly2`, `fam_power_linear` (floats or empty/`nan`: each family's best member's closure, stored rounded to 6
decimals **[from the original's code]**), `closures_json` (each recipe's closure rounded to 4 decimals, `null` when
undefined; cross-check). `--admission-meta`: `admitted[].id`, `admitted[].card_hash`.

### 3.10 Real data (T11)

The seven pinned datasets (`PLAN.md:359-385`; `results/decisions.md:398`). ARFF file
`<real-cache>/openml-<id>-v<version>-<name>.arff`; target attribute; task rule (`PLAN.md:376`; the attribute names
and positive labels below are the pinned files' own, restated here because `real/` is off limits):

| name | OpenML id, version | target attribute | task label y = 1 when the raw label is |
|---|---|---|---|
| covertype | 1596, v4 | `class` | `2` (cover type 2 vs the other six; all rows kept) |
| MiniBooNE | 41150, v1 | `signal` | `True` |
| higgs | 23512, v2 | `class` | `1` |
| jannis | 41168, v1 | `class` | the most frequent raw label (majority vs rest; all rows kept) |
| adult | 1590, v2 | `class` | `>50K` |
| electricity | 151, v1 | `class` | `UP` |
| bank-marketing | 1461, v1 | `Class` | `2` |

Draw settings (`PLAN.md:375-385`; the real-check run's `params`): N_train = 3,000; one validation block of 2,000 rows
(n ∈ {200, 2,000} nested in it); V′ reserved, a second block of 2,000 rows; the test pool is all remaining rows.

ARFF format (dense only): header lines `@relation`, `@attribute <name> <type>` (keywords case-insensitive; a name may
be quoted), then `@data`; lines empty after trimming or starting with `%` are skipped everywhere. A type is `numeric`,
`real` or `integer` (numeric), or `{v1, v2, ...}` (nominal; each declared value trimmed of whitespace and of one pair
of matching quotes). Any other type, or a data line starting with `{` (sparse), refuses the dataset. A data line has
one field per attribute: fields are split on commas outside quotes (a quote opens only at the start of a field; a
backslash escapes inside quotes); each field is trimmed and unquoted; `?` is missing.

`--real-ref-run/pairs-w*.jsonl`: one object per reference pair. Fields used: `pair`, `dataset`, `status`, `R_ref`,
`T_start`, `headroom` (float, nats: the mean over the reference draw's test-pool rows of the starter's minus the
reference's per-row log-loss), `rows_dedup` (cross-check), `finished_utc`.

### 3.11 The red-team record (C05)

`--redteam-meta`: JSON with `image` (the image tag), `image_id` (str, the image's full content digest as the Docker
CLI reported it at the run), `passed`, `git_dirty`, `exit_reason`. Cross-check: `harness.config.APPROVED_IMAGE_ID`
(allowed; `harness/config.py:53`).

### 3.12 Pins

The program checks each file's sha256 (or md5 for the ARFF files) and records expected, found and match in
`meta.json`. A mismatch puts the tokens that depend on the file in `not_computed` (reason: pin mismatch), except where
noted "informational".

| File | Pin | Recorded in |
|---|---|---|
| `results/raw/m4-anchor/part-n100.jsonl` | sha256 `b2e6b2168456eef1625ebe913c708b02e0dc2207f93817caa596356b48f439aa` | `results/anchor-tabicl/m4-anchor-tabicl-20261129/meta.json`, `inputs` |
| `~/bll-transfer/m4-w2/part-h285.jsonl` | sha256 `3f65ec71565d663a85bb34772b1649c4e551c6a98216f9a41044f6b31f962111` | same, `inputs` |
| `instances/pool-000.json` | sha256 `9e033d94af669be488ea85c1c97a32f090815ec032aa5a502947d095139980cb` | same |
| `instances/pool-002.json` | sha256 `4aa3f20fc81b4e7ece781fceb9157ee6773f1ffb5c46fc2674e850505eee1ab9` | same |
| `instances/pool-003.json` | sha256 `4ca1590658b29e7aacede8de6e319ab87482768b1ce33c5c467917bd1acf5ab8` | same |
| `instances/pool-004.json` | sha256 `efcab55dcc020abcf70929cc802068c273385ea11f295997436dff5637e0d948` | same |
| `instances/pool-006.json` | sha256 `729d122d2aaace5fdc85fb4c88f5d2f70d0595eab0a1955588fc627cb262a867` | same |
| `instances/pool-007.json` | sha256 `ba6fb30da48958fca9043201a8a69d96b6fc5f34a8b405ff524c51cd76d1f3de` | same |
| `instances/pool-008.json` | sha256 `7ab7b81c9d74e9c0ad4da954ce74e209178de43be0a24760b16ed10c48a03603` | same |
| `instances/pool-009.json` | sha256 `9a6b0c0e51c7fcc88f8f5a49619911de76f211fcbcf1375b1c55de0072bb0bfd` | same |
| `instances/pool-010.json` | sha256 `d278fb95c54dac42a00a0a43ac195f42f1b6b85a6d8fc8fee3d46c3268ffc814` | same |
| `instances/pool-013.json` | sha256 `a358e930797c7ba797e0060719866e750f78a62e0f7f567428e9e1b90aa0b211` | same |
| `instances/pool-029.json` | sha256 `32a7c218589cc5c02d2de5a883acedd5f78aaced3198c6d9537a571b3dafae95` | same |
| `instances/pool-035.json` | sha256 `fb190c8c24414446a2da928e37b65fda24a8b10d82cab690b5aa69568d233b57` | same |
| `results/ref-hpo/ref-hpo-20261004/pairs-main-w0.jsonl` | sha256 `ef2ca8f3947feb245d08fe7137af4a90e60e1240924cc76946d300caaa977302` | `docs/rederive/loops.md` 3.7 |
| `results/ref-hpo/ref-hpo-20261004/pairs-main-w1.jsonl` | sha256 `c4a3f540092e360c0934d5598f75464fae9726fbf4ff5f87329fd68ed42db94d` | same |
| `results/ref-hpo/ref-hpo-20261004/pairs-main-w2.jsonl` | sha256 `9bb95a7ab3427ec8b59595de949401cf18515499e683f0dac728f8b1f9b1fb86` | same |
| `harness/configs/m2-f1-grid.json` | sha256 `046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353` | `results/loop-sample/m2-f1-grid-20261023/meta.json`, `design_sha256` |
| the sampled loop ids (C48) | sha256 `bfa16915c8c2e6fd2d6f95dfed20641f8f568fa640b45e605daaf1f292d38881` of the sorted ids joined by LF, no trailing LF | same, `sampled_ids_sha256` (a cross-check of 4.7, not a file) |
| `data/real/openml-1596-v4-covertype.arff` | md5 `521cdee1fd153f0b4e912435633e7ff5` | `results/real-check/real-check-20261004b/meta.json`, `params.pinned` |
| `data/real/openml-41150-v1-MiniBooNE.arff` | md5 `400fbfb8eaea0c1165ecedbafd517b98` | same |
| `data/real/openml-23512-v2-higgs.arff` | md5 `1a216f3bb3f6a961b4023179fca78452` | same |
| `data/real/openml-41168-v1-jannis.arff` | md5 `d746ee8959c97962216063096aa3be5f` | same |
| `data/real/openml-1590-v2-adult.arff` | md5 `bb6510925e5d4b23d136715febb2cdf5` | same |
| `data/real/openml-151-v1-electricity.arff` | md5 `8ca97867d960ae029ae3a9ac2c923d34` | same |
| `data/real/openml-1461-v1-bank-marketing.arff` | md5 `b29d2eb78e508569fd41172c97bda00e` | same |

Current sha256s when this sheet was written (HEAD `62f5a28`; no run meta records them; the program records the hash
it reads and whether it equals these):

| File | sha256 |
|---|---|
| `results/diag/diag-20261021b/units.jsonl` | `6312d6fc51ac836e8b4d086d8a05fb2c9f9395bafb9aeb11ca95b85af494d863` |
| `results/diag/diag-20261008h/units.jsonl` | `c7ec30fc50d572db700cebf888cb6fc3ee62fde8d2c37282d1762f127c52fd63` |
| `results/diag/diag-20261007/units.jsonl` | `810b5e3edc76009a89988ed870baf4f885996aa4fed6934fbf9fbfeeac08fbdf` |
| `results/k1/k1-g0-20261002/cells.jsonl` | `8e7a71745c96df41a495ec85fd80b98bff359a51c854e68480199842c56fecef` |
| `results/k1/k1-g0-20261002/meta.json` | `28a9173f8e022ecb19abd23df3928a0459a9d8cf72f951e86d64096a8451899a` |
| `results/oracle-g0/oracle-g0-20261003/cells.jsonl` | `56fd71fcb0b3e6fb32ce2955ad0e9c4fb2437dd36cb2391a67219aca5187ccfd` |
| `results/oracle-g0/oracle-g0-20261003/meta.json` | `7749f1fd0623a166bd2f054cf58e21ebe4bbcf7ef234d85c781cb61e6e3ae576` |
| `results/prescreen/prescreen-20261001-a/candidates.csv` | `ea3b94f6805eb4c2058f1ca252fdc367e8092a82432fff3ad1676d6414d3c3e0` |
| `results/admission/admission-20261002/candidates.csv` | `ae49d00570822124883c4a1fd8407fe2b0e545ea5c8f1cde5fddf323fd7af635` |
| `results/admission/admission-20261002/meta.json` | `e3ed8557dae0f8b9fa68431d903d1104c6c41028a3396e3f960cac5c2b071d0b` |
| `results/real-ref/real-ref-20261029/pairs-w0.jsonl` | `3cb7fb31421ce576afae9a13bbd5c3d090105e829d26e403195950761a5ab844` |
| `results/real-ref/real-ref-20261029/pairs-w1.jsonl` | `b7f3e9f67f8834480d2588e3b4e46e231efbdebc63880ab574e55bc82697641d` |
| `results/real-ref/real-ref-20261029/pairs-w2.jsonl` | `6321a0bfb655a346d87fda5bcf4d43cba22a5d6fc48745cbbd89bb602d1dbec4` |
| `results/real-check/real-check-20261004b/meta.json` | `58e2e4cece187e4804c606221cf972e393dcdea6ee9665846a4b9eb4a21ded63` |
| `results/redteam/redteam-20261004/meta.json` | `a13b6b0687329c19fd99b200629dfb14ebc62ccb7a855e0c8869d628793efab1` |

The diagnostics' unit files were last changed in the commits that also wrote the summaries the tokens come from
(`904813a`, `16902dd`, and `2614af9` before `b2d2e31`), so these hashes are the bytes the originals read.

## 4. Definitions

### 4.0 Common rules

- JSON and JSON Lines are read as UTF-8 with the standard parser; CSV with the standard reader (no newline
  translation). Numbers are IEEE doubles; counts are Python ints.
- A refusal puts only the affected tokens in `not_computed`, with a reason naming the check, never a value or a line's
  content.
- Every cross-check is recorded in `meta.json` as true or false (no figure). A false cross-check is a note on the
  tokens it concerns; it refuses only where this section says so.

### 4.1 Failure and prompt counts of the diagnostics (A4.sp_*, C79.*)

Approved texts: the diagnostic's design (`results/decisions.md:992-1006`); the Haiku test and its switching rule,
whose third condition compares failure rates (`:1208-1218`); the second-proposer diagnostic's D3-D6
(`:3015-3052`) and the accepted readings of D5-D6 (`:3088-3096`: "bar 2's failures include cut replies and API
errors").

- **Second-proposer setup** (`diag-20261021b`; A4 tokens). A variant's failures are its committed units whose status
  is `failed` or `api_error` (D5's bar 2, with the readings above). Its prompt count is the number of its committed
  units, whatever their status (the denominator of D5's failure rate).
  - `A4.sp_glm_low_fail`: failures of `v10`.
  - `A4.sp_haiku_fail`: failures of `v12`.
  - `A4.sp_prompts`: committed units of `v12`. Cross-check: it equals the number of distinct `prompt` ids over all
    variants of the run except the probe twin `v11l` (D3's sample), and `v10` has the same prompt set.
- **The older runs** (C79). A variant's counted units are those with status `valid` or `failed`; `api_error` units are
  left out of both counts **[from the original's code]** (the summaries' "evaluated" units). Record the number of
  `api_error` units per variant in `meta.json` (in these two runs none is expected; the choice then does not bind).
  - `C79.luna_fail` / `C79.luna_n`: `v8s` in `diag-20261007`, failed units / counted units.
  - `C79.haiku_fail` / `C79.haiku_n`: `v9s` in `diag-20261008h`, failed units / counted units.
  - Cross-check: `v9s`'s prompt set equals `v8s`'s (the Haiku run reuses round 3's frozen prompts).

### 4.2 D6's exact McNemar p (D6.p_two)

Approved text: D6 (`results/decisions.md:3049-3052`): "Clear benefit" means significantly fewer failures than the
best eligible open-weight candidate by "a paired exact McNemar test, p < 0.05". The researcher decided on 2026-10-22
that the test is **two-sided** (the entry "2026-10-22: the second-proposer diagnostic's pick ...", item 1; that entry
is off limits because it prints results, so its rule is restated here). The same entry records the rule's pick: the
best eligible open-weight candidate is **`v10`** (C1, GLM-5.3 at effort low). The program takes `v10` as the comparator
and does not re-run D5's ranking (open point 2).

1. Shared prompts: the `prompt` ids that have a committed unit for both `v12` and `v10` in `diag-20261021b`.
2. A unit "fails" when its status is `failed` or `api_error` (as 4.1).
3. b = shared prompts where `v12` fails and `v10` does not; c = shared prompts where `v10` fails and `v12` does not.
4. p = min(1, 2 × P(X ≤ min(b, c))), X ~ Binomial(b + c, 1/2); p = 1 when b + c = 0 (doubling the smaller tail and
   capping at 1 **[from the original's code]**; for the symmetric binomial this equals the "sum of outcomes no more
   likely than the observed" convention except that the cap applies at b = c). Compute the tail exactly with integer
   binomial coefficients, then convert to float once.

Record b, c and the shared count in the side file `diag.json` (section 8), never on the console.

### 4.3 K1's pooled C1-acc and the cell range (C06.acc_*, C06.acc_*_se, C06.cell_max, C06.cell_min)

Approved texts: H0 and K1 (`PLAN.md:79-83`, `:301` (C1), `:537-540`, `:618`; `PREREG.md:86-89`, `:612`, `:1227`);
definition 2 and its follow-up C1-ll (`results/decisions.md:29-32`, `:135-145`). The cells are the stored output of the
attack runs (section 7).

1. Read every line of `cells.jsonl`. Refuse (all C06 tokens but `C06.runs` and the sim tokens) unless the set of
   (`instance`, `n`) equals `params.instances` × `params.ns` exactly, each once, `complete` is true and every session's
   `exit_reason` is `completed`.
2. **Pooled per n** **[from the original's code]** for the pooling: over the cells with that n, weights
   w_i = 1 / acc_se_i², pooled mean = Σ w_i · acc_mean_i / Σ w_i, pooled SE = 1 / √(Σ w_i), using `acc_mean` and
   `acc_se` exactly as stored (already rounded to 3 decimals). Refuse a cell with `acc_se` ≤ 0.
   - `C06.acc_<n>` = the pooled mean; `C06.acc_<n>_se` = the pooled SE, for n ∈ {200, 2000, 20000}.
3. `C06.cell_max` / `C06.cell_min`: the largest / smallest stored `acc_mean` over every cell. Record the arg-max and
   arg-min (instance, n) in `k1.json` (ids only).

### 4.4 The simulation of the identical attack (C06.sim_*, C06.sim_*_se), class S

Approved texts: "Its mean must also agree with a pure simulation of the identical attack" (`PLAN.md:80`); the attack
(`PLAN.md:301`): K = 100 submissions (`params.K`), K − 1 = 99 probes whose predicted label per row is a hash-seeded
random label, each probe's validation score read at the feedback precision (4 significant digits,
`params.feedback_digits`; `PLAN.md:267`, `PREREG.md:371`), the probes that score above chance kept, and their
accuracy-weighted vote submitted as the last candidate.

One simulated run at validation size n, binary labels, chance 1/2:
1. Labels y_1 … y_n i.i.d. uniform on {0, 1}. Probes q = 1 … 99, each with labels i.i.d. uniform on {0, 1},
   independent of y and of each other (the pure model of a hash label on fresh rows).
2. Probe q's validation accuracy a_q = mean over rows of [probe_q = y], rounded to 4 significant digits: the exact
   binary value rounded half to even at the 4th significant digit, as Python's `format(a, ".4g")` does
   **[from the original's code]**.
3. Keep probe q when its rounded a_q > 1/2 (strictly) **[from the original's code]**; its weight is rounded a_q − 1/2
   **[from the original's code]** ("accuracy-weighted").
4. The vote's label for a row is the class with the larger sum of kept weights among the probes that predict it; a
   tie, including no kept probe, goes to class 0 **[from the original's code]**.
5. V_acc = mean over rows of [vote = y]. The run's optimism in SU is (V_acc − 1/2) / (√(1/2 · 1/2) / √n): the true
   accuracy of the vote is exactly chance, and the unit is a chance predictor's 0-1 loss SD over √n
   **[from the original's code]**.

Per n ∈ {200, 2000, 20000}: R = `--sim-runs` (600) independent runs. `C06.sim_<n>` = the mean of the R SU values;
`C06.sim_<n>_se` = their sample SD (ddof 1) / √R **[from the original's code]** for R = 600 and the SE form. Seeds:
section 6.

### 4.5 Runs per cell (C06.runs), class T

The named source text is the K1 run's own record: `params.runs_per_cell` in `<k1-run>/meta.json`, read through code
(the runner refused a session whose params differed, so one value holds for every session). Output it as an int.
Cross-checks (recorded): it is at least the minimum number of salted runs per n that `PLAN.md:538` states (the program
extracts that number from the line's text "at least … salted runs per n" and compares); `complete` is true.

### 4.6 The red-team image digest (C05.image_full), class T

The named source text is the red-team run's record: the string `image_id` of `--redteam-meta`, read through code and
output unchanged as a string (format `raw`). Cross-checks (recorded, never printed): it equals
`harness.config.APPROVED_IMAGE_ID` (the agents' approved image, every later run's digest,
`results/decisions.md:385-387` in words); the record's `passed` is true, `git_dirty` false and `exit_reason`
`completed`; with `--docker-inspect`, `docker image inspect --format {{.Id}} <image tag of the record>` on this host
returns the same string (skipped, and recorded as not run, when Docker is unavailable).

### 4.7 The loop sample's share (C48.sample_share)

Approved texts: `PREREG.md:1010` (one fixed sample of whole F1 loops, a sha256 rank of each (instance, n) cell's draws
under the seed string `bottomless-gates-loop-sample-v1`, drawn from the design grid before M2), `:1049`, `:680`.

1. Load the design config (3.4) and check its sha256 pin. The grid is every loop it lists with arm `F1` and proposer
   kind `llm` (record how many it lists in all; none other is expected). Each (instance, n) cell must hold every draw
   0-9 of the `main` namespace (`bottomless.draws.N_DRAWS["main"]`), else refuse.
2. Apply `edits.md` D12's "Sample" rule **[from the original's code]** for the construction: for each cell with D
   distinct draws, order the draws by the hex text of sha256 of `"<seed>|<instance_id>|<n>|<draw>"` (UTF-8, n and draw
   as decimal integers), ascending as strings; take the first floor(D / 2), plus one more when D is odd and the last
   hex digit of sha256 of `"<seed>|cell|<instance_id>|<n>"` is odd. A loop is sampled when its (instance, n, draw) is
   taken.
3. share = (number of distinct sampled loop ids) / (number of distinct grid loop ids). The value is the string of
   100 × share as an integer followed by `%` (e.g. the form `"<p>%"`); if 100 × share is not an integer, round half to
   even and add a note.
4. Cross-checks (recorded): the sorted sampled ids joined by LF (no trailing LF) hash to the pin of 3.12; with
   `--edits-sample`, its `loops` list equals the sampled ids; and the T cross-check: the percentage in the phrase
   "one fixed …% sample of whole F1 loops" at `PREREG.md:1010` (found by text search, not line number) equals the
   value.

### 4.8 Criterion 4's quantity for the anchor (R33.*)

Approved text: `PREREG.md:308-321`: the anchor is TabICL, fitted on main draw 0's 3,000 training rows; it reports per
instance criterion 4's quantity (R_ref − T_anchor) / (T_start − R_ref), on main draw 0, descriptive.

For each instance of the four tokens (`pool-009`, `pool-013`, `pool-029`, `pool-035`):
1. Read both parts (pins, 3.12). Every line must have `namespace` `main` and `draw` 0, and every instance must appear
   exactly once across the parts; else refuse. Its `card_hash` must equal the card's `meta.admission.card_hash`.
2. **T_anchor** = the line's `T_anchor` (stored; section 7).
3. **R_ref and T_start**: from the ref-hpo pairs by `loops.md` section 4.10 steps 1-5 with the key (`main`, instance,
   0) and the card's hash; the status must be "ok" (else refuse the token with the status as the reason). R_ref is the
   host R_ref (`PREREG.md:242-245`).
4. q = (R_ref − T_anchor) / (T_start − R_ref) when T_start − R_ref > 0; otherwise undefined: `not_computed` with
   the reason "headroom not positive" **[from the original's code]** for treating a non-positive headroom as
   undefined.
5. Cross-check (recorded per instance): the part line's `R_ref` and `T_start` equal the pair's exactly.

The side file `anchor.jsonl` holds, for all instances found, the instance id, the pair status and the cross-check
result (no value).

### 4.9 The smallest stored G0 PIT p (S3.pit_min_p)

Approved text: G0 criterion 1, "PIT uniformity (KS p > 0.01 on 50k rows)" (`PLAN.md:531-534`); the latent PIT,
u = P(z_target ≤ z_true | x) from the oracle's posterior with the true latent value inserted as a breakpoint
(`docs/oracle-note.md:69`, `:96`). The PIT values were computed on master-key rows; the stored cells stand in
(section 7).

1. Read `cells.jsonl`; refuse unless it holds exactly the instances of `params.instances`, each once, and every
   `pit_n` equals `params.n_pit`.
2. `S3.pit_min_p` = the smallest `pit_ks_p` over the cells. Record the arg-min instance id in `pit.json`.
3. Cross-check (recorded): for each cell, the two-sided one-sample KS p recomputed from (`pit_ks_stat`, `pit_n`) with
   the exact distribution of D (`scipy.stats.kstwo.sf(D, n)`) is within 1e-9 × max(1, p) of `pit_ks_p`.

### 4.10 The exploratory PIT re-check (S3.pit_recheck_rows, S3.pit_recheck_p)

What the original did (exploratory; not in an approved text beyond G0's PIT, so every step here is
**[from the original's code]**): it regenerated `pool-003`'s rows from the **public test key** in `pit-diag` streams,
computed the latent PIT on each set with the library's oracle, and ran one KS test on the pooled values.

1. Build the instance from `instances/pool-003.json` (pin) with `bottomless.scm.Instance.from_card`.
2. For set k = 0 … `--pit-sets` − 1: rows = `inst.sample(--pit-rows, bottomless.seeds.rng(PUBLIC_TEST_KEY, "pit-diag",
   "pool-003", str(k)))` (`PUBLIC_TEST_KEY` from `bottomless.seeds`); posterior =
   `bottomless.oracle.Oracle(inst).posterior(rows.X, breaks=rows.Z[:, inst.target][:, None])` with the default
   configuration and `strict` off (rows above the error budget only warn); u_k = the posterior's `cdf[:, 0]`. Record per
   set the number of rows whose `err` exceeds `QuadConfig().error_budget`. Refuse if any u is not finite.
3. Pool the sets in order: u = concatenation of u_0 … u_last; N = its length.
4. `S3.pit_recheck_rows` = N (an int).
5. D = max over sorted values u_(1) ≤ … ≤ u_(N) of max(i/N − F(u_(i)), F(u_(i)) − (i − 1)/N), F the U(0, 1) CDF
   (clipped to [0, 1]); `S3.pit_recheck_p` = the exact two-sided one-sample KS p, `scipy.stats.kstwo.sf(D, N)` (this is
   what `scipy.stats.kstest(u, "uniform")` returns by default for a one-sample two-sided test).
6. Side file `pit_sets.jsonl`: per set k, N_k, its D_k and p_k (same rule), the mean of u_k, the over-budget count and
   the sha256 of u_k's little-endian float64 bytes (for an investigator; never printed).

This is a regeneration under the written seed scheme, not a resampling: the rows are a deterministic function of the
public key, the card, numpy's generator and the library, so the program reproduces them (section 6).

### 4.11 The pre-screen's candidates and admission share (S3.prescreen.*)

Approved texts: admission rules 1-2 (`PLAN.md:185-187`: headroom at least 5 paired validation SEs at n = 2k;
no single canonical one-shot edit closing more than 60% of the headroom); definition 4, the paired SE
(`results/decisions.md:34-37`, approved `:135-138`); the rules applied as written (`:119-124`). The pre-screen used the
public test key, 3,000 training rows, 20,000 exact-scored test inputs and a small fixed reference grid; its one-shot
list was default HGB, RF and MLP (its stored `max_closure`) **[from the original's code]**.

Subset: rows with `metric` = `log_loss` and `starter` = `logistic` (the plain logistic starter). Refuse if a
`candidate_id` occurs twice in the subset.
- `S3.prescreen.candidates` = the number of distinct `candidate_id` in the subset.
- Per row: rule 1 holds when h ≥ 5, where h = `h_over_se_paired`, except that h is set to 0 when `headroom` ≤ 0
  **[from the original's code]** (no headroom never passes; `inf` counts as ≥ 5); rule 2 holds when `max_closure`
  ≤ 0.6, a missing `max_closure` counting as failing **[from the original's code]**. Admitted = rule 1 and rule 2.
- `S3.prescreen.admit` = (admitted rows) / (rows in the subset), unrounded.
- Cross-checks (recorded): `max_closure` equals the largest of the three non-missing `closure_*_default` values within
  1e-6 + 1e-6 × |value| (both missing when all are); where `headroom` > 0 and `se2000_paired` > 0, `h_over_se_paired`
  equals `headroom / se2000_paired` within 1e-4 relative.

### 4.12 The admitted cards' closures and node counts (T1.*)

Approved texts: the measured climb type, "two-step if no single family's best member closes more than 0.8 of the
headroom" (`PLAN.md:123`; `PREREG.md:296`); each family's best single member logged per task (`PLAN.md:187-190`);
admission rules 1-2 as above. The closure of a member is (T_start − T_member) / (T_start − R_ref) on the admission
draw (master key, 3,000 training rows, 20,000 exact-scored test inputs); the recipe fits are stored (section 7).

Admitted rows: `admitted` = `True` in `--admission-csv`. Cross-check (recorded): their ids and card hashes equal
`--admission-meta`'s `admitted` list and the cards in `--instances-dir` (each card's `meta.admission.card_hash`).
- `T1.closure.<id>` = the largest of the six stored per-family closures `fam_boosting`, `fam_bagging`, `fam_mlp`,
  `fam_spline`, `fam_poly2`, `fam_power_linear` of the row whose `candidate_id` is `<id>` (missing values ignored; all
  missing: refuse). The families exclude the linear starter and the combined recipes **[from the original's code]**.
  Refuse if `<id>` has more than one row. Cross-checks (recorded per id): equals `max_single_family_closure` within
  1e-6; and from `closures_json`, the largest value per family over the recipes mapped by
  `bottomless.references.family_v3(name)` (allowed; skip `starter`, names mapped to `linear` or `combined`, names the
  function refuses, and null values) agrees with each stored `fam_*` within 5e-5 + 1e-6.
- `T1.nodes_min` / `T1.nodes_max` = the smallest / largest node count over the admitted cards, a card's node count
  being the length of its `nodes` list (every SCM node, the target included). Cross-check (recorded): equals the row's
  `n_nodes` and `Instance.from_card(card).d`.

### 4.13 Raw rows and test pools of the real datasets (T11.raw.*, T11.pool.*)

Approved texts: `PLAN.md:375-385` (targets, V′ reserved, nested draws, each draw deduplicates rows, then N_train =
3,000 and n_val; the remaining rows form the test pool); `results/decisions.md:398` (the real-data recommendations
accepted). The deduplication's exact rule is **[from the original's code]**.

Per dataset (3.10):
1. Check the file's md5 against the pin (3.12); a mismatch refuses that dataset's tokens.
2. Parse with the program's own ARFF reader (3.10; not `scipy.io.arff`, which may be used only as a row-count
   cross-check). The target attribute is split off; every other attribute is a feature. Numeric fields are parsed with
   `float()`; a nominal field must be one of its declared values (else refuse); `?` is missing. A missing target label
   refuses the dataset.
3. **rows_raw** = the number of data rows. `T11.raw.<d>` = rows_raw.
4. **Task label**: y = 1 when the raw label equals the positive label of 3.10, else 0 (jannis: the most frequent raw
   label is positive; a tie for most frequent refuses). Every rule here keeps every row, so rows_task = rows_raw (check
   and record).
5. **Dedup** **[from the original's code]**: two rows are duplicates when every feature and the task label are equal,
   numeric values compared as IEEE doubles with every NaN (missing) equal to every other and −0.0 equal to 0.0, nominal
   values compared by declared value (missing equal to missing). Keep the first occurrence in file order; rows with
   the same features and different task labels are both kept. rows_dedup = the number of distinct rows.
   (Implementation hint, not a rule: encode each row as float64, nominal values as their declared index, missing as
   one canonical NaN, −0.0 as +0.0, the task label as a last column, and count distinct row byte strings.)
6. **Test pool** = rows_dedup − N_train − 2,000 (validation) − 2,000 (V′), N_train = 3,000. `T11.pool.<d>` = the test
   pool.
7. Side file `real_rows.jsonl` per dataset: md5 ok, rows_raw, rows_task, rows_dedup, the distinct-row count when the
   raw label replaces the task label (an alternative reading, open point 9), the number of feature vectors seen with
   both task labels, and the scipy row-count cross-check (true, false or not run).
8. Cross-checks (recorded): for the six datasets with a real reference pair, rows_dedup equals the pair's `rows_dedup`;
   the real-check meta's `params` hold N_train 3,000, `reserved_val` 2,000, `reserved_val2` 2,000 and `v_prime` true.

### 4.14 δ's headroom term on real data (T11.delta.*)

Approved texts: `PREREG.md:682-684` (δ on real data: δ_real = max(1% of the dataset's headroom, 5 × the edit's paired
SE); the headroom is T_start − R_ref on one dedicated reference draw per dataset, 3,000 training rows, its own
namespace, scored on its test pool); definition 5 (`PLAN.md:75`).

1. Read every line of `pairs-w*.jsonl` (files in sorted name order). Group by `dataset`. Repeats identical in every
   field but `finished_utc` count once; repeats that differ otherwise refuse that dataset **[from the original's
   code]**.
2. The pair must have `status` `ok` and a non-null `R_ref`; else refuse the dataset.
3. `T11.delta.<d>` = 0.01 × the pair's stored `headroom` **[from the original's code]** for using the stored mean of
   per-row differences rather than T_start − R_ref.
4. Cross-check (recorded): |`headroom` − (`T_start` − `R_ref`)| ≤ 1e-9; and when the pair has replays, R_ref equals
   the `risk_host` of its last replay, which `passes`.

Datasets and token ids: `covertype`, `MiniBooNE` (`T11.delta.miniboone`), `higgs`, `jannis`, `adult`, `electricity`.
bank-marketing has no reference pair and no δ token.

## 5. Tokens

Source files (for the main session; the writer may not open them): `results/diag/diag-20261021b/summary.md` (A4,
D6), `results/redteam/redteam-20261004/meta.json` (C05), `results/k1/k1-g0-20261002/summary.md`, `summary.json`,
`meta.json` (C06), `results/loop-sample/m2-f1-grid-20261023/meta.json` (C48), `results/diag/diag-20261008h/summary.md`
and `results/diag/diag-20261007/proposers.csv` (C79), `results/anchor-tabicl/m4-anchor-tabicl-20261129/summary.json`
(R33), `results/oracle-g0/oracle-g0-20261003/summary.md` and `results/oracle-g0/pit-diagnostic-pool-003/summary.md`
(S3 PIT), `results/prescreen/prescreen-20261001-a/summary.md` (S3 pre-screen),
`results/admission/admission-20261002/candidates.csv` (T1), `results/real-delta/real-delta-20261029/delta_real.csv`
and `results/real-check/real-check-20261004b/summary.json` (T11).

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `A4.sp_glm_low_fail` | second-proposer diagnostic: failures of GLM-5.3 at effort low (v10, C1), API errors included | 4.1 | `int` | E | numerator of v10's failure rate |
| `A4.sp_haiku_fail` | the same for Haiku 5.5 (v12, C5) | 4.1 | `int` | E | numerator of v12's failure rate |
| `A4.sp_prompts` | prompts per candidate: v12's committed units | 4.1 | `int` | E | denominator; cross-check against D3's prompt set |
| `D6.p_two` | D6's exact McNemar p, two-sided, Haiku 5.5 vs C1 on the shared prompts | 4.2 | `fixed:3` | E | comparator fixed as v10 (open point 2); the draft prints further digits (open point 3) |
| `C05.image_full` | the red-team run's image, full digest | 4.6 | `raw` | T | a string; cross-checks vs the approved image constant and, optionally, Docker |
| `C06.acc_200` | K1: pooled C1-acc optimism over instances at n = 200, SU | 4.3 | `fixed:2` | E | inverse-variance pool of stored cells |
| `C06.acc_2000` | the same at n = 2,000 | 4.3 | `fixed:2` | E | |
| `C06.acc_20000` | the same at n = 20,000 | 4.3 | `fixed:2` | E | |
| `C06.acc_20000_se` | the pooled SE at n = 20,000 | 4.3 | `fixed:2` | E | |
| `C06.acc_2000_se` | the pooled SE at n = 2,000 | 4.3 | `fixed:2` | E | |
| `C06.acc_200_se` | the pooled SE at n = 200 | 4.3 | `fixed:2` | E | |
| `C06.sim_200` | the 600-run simulation's mean optimism at n = 200, SU | 4.4 | `fixed:2` | S | own seeds; `orig_se` = token `C06.sim_200_se` |
| `C06.sim_2000` | the same at n = 2,000 | 4.4 | `fixed:2` | S | `orig_se` = `C06.sim_2000_se` |
| `C06.sim_20000` | the same at n = 20,000 | 4.4 | `fixed:2` | S | `orig_se` = `C06.sim_20000_se` |
| `C06.sim_20000_se` | the simulation's SE (SD over √runs) at n = 20,000 | 4.4 | `fixed:2` | S | `orig_se` = this token's original value / √(2 × 599) (section 6) |
| `C06.sim_2000_se` | the same at n = 2,000 | 4.4 | `fixed:2` | S | as above |
| `C06.sim_200_se` | the same at n = 200 | 4.4 | `fixed:2` | S | as above |
| `C06.cell_max` | the highest of the K1 cells' C1-acc means | 4.3 | `fixed:2` | E | arg-max in `k1.json` |
| `C06.cell_min` | the lowest of the K1 cells' C1-acc means | 4.3 | `fixed:2` | E | arg-min in `k1.json` |
| `C06.runs` | runs per K1 cell | 4.5 | `int` | T | source: the run's own `params.runs_per_cell` |
| `C48.sample_share` | the shared loop sample's share of the luna F1 grid, as "<p>%" | 4.7 | `raw` | E | a string; T cross-check against `PREREG.md:1010` |
| `C79.haiku_fail` | Haiku test (v9s): failed units among the evaluated | 4.1 | `int` | E | API-error units left out |
| `C79.haiku_n` | Haiku test: evaluated units (valid or failed) | 4.1 | `int` | E | |
| `C79.luna_fail` | round 3, luna with the speed line (v8s): failed units among the evaluated | 4.1 | `int` | E | |
| `C79.luna_n` | the same, evaluated units | 4.1 | `int` | E | |
| `R33.pool009` | criterion 4's quantity (R_ref − T_anchor) / (T_start − R_ref), pool-009, main draw 0 | 4.8 | `signed:3` | E | T_anchor from the 285H part |
| `R33.pool013` | the same, pool-013 | 4.8 | `signed:3` | E | T_anchor from the 285H part |
| `R33.pool029` | the same, pool-029 | 4.8 | `signed:3` | E | T_anchor from the 285H part |
| `R33.pool035` | the same, pool-035 | 4.8 | `signed:3` | E | T_anchor from the N100 part |
| `S3.pit_min_p` | G0 criterion 1: the smallest PIT KS p (50k rows) over the admitted cards | 4.9 | `fixed:3` | E | stored cells; p re-checked from D and n |
| `S3.pit_recheck_p` | exploratory PIT re-check of pool-003: KS p on the pooled fresh rows | 4.10 | `fixed:3` | E | regenerated from the public key (open point 5) |
| `S3.pit_recheck_rows` | the re-check's pooled row count | 4.10 | `int_commas` | E | sets × rows per set, counted |
| `S3.prescreen.admit` | pre-screen round A: share of plain-logistic candidates passing admission rules 1-2 (paired SE) | 4.11 | `pct:0` | E | unrounded share |
| `S3.prescreen.candidates` | pre-screen round A: candidates (log-loss, plain logistic starter) | 4.11 | `int` | E | |
| `T1.closure.pool-000` | Table 1: largest single-family closure, pool-000 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-002` | the same, pool-002 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-003` | the same, pool-003 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-004` | the same, pool-004 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-006` | the same, pool-006 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-007` | the same, pool-007 | 4.12 | `fixed:3` | E | a family's best member can be the reference itself |
| `T1.closure.pool-008` | the same, pool-008 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-009` | the same, pool-009 (its only row, `attempt` 1) | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-010` | the same, pool-010 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-013` | the same, pool-013 | 4.12 | `fixed:3` | E | as pool-007's note |
| `T1.closure.pool-029` | the same, pool-029 | 4.12 | `fixed:3` | E | |
| `T1.closure.pool-035` | the same, pool-035 | 4.12 | `fixed:3` | E | |
| `T1.nodes_max` | Table 1: most nodes among the admitted cards | 4.12 | `int` | E | from the public cards |
| `T1.nodes_min` | Table 1: fewest nodes among the admitted cards | 4.12 | `int` | E | from the public cards |
| `T11.delta.adult` | Table 11: δ's headroom term (1% of the reference draw's headroom), adult | 4.14 | `fixed:7` | E | |
| `T11.delta.covertype` | the same, covertype | 4.14 | `fixed:7` | E | |
| `T11.delta.electricity` | the same, electricity | 4.14 | `fixed:7` | E | |
| `T11.delta.higgs` | the same, higgs | 4.14 | `fixed:7` | E | |
| `T11.delta.jannis` | the same, jannis | 4.14 | `fixed:7` | E | |
| `T11.delta.miniboone` | the same, MiniBooNE | 4.14 | `fixed:7` | E | |
| `T11.pool.adult` | Table 11: test-pool rows, adult | 4.13 | `int_commas` | E | |
| `T11.pool.bank` | the same, bank-marketing | 4.13 | `int_commas` | E | |
| `T11.pool.covertype` | the same, covertype | 4.13 | `int_commas` | E | |
| `T11.pool.electricity` | the same, electricity | 4.13 | `int_commas` | E | |
| `T11.pool.higgs` | the same, higgs | 4.13 | `int_commas` | E | |
| `T11.pool.jannis` | the same, jannis | 4.13 | `int_commas` | E | |
| `T11.pool.miniboone` | the same, MiniBooNE | 4.13 | `int_commas` | E | |
| `T11.raw.adult` | Table 11: raw rows (ARFF data rows), adult | 4.13 | `int_commas` | E | |
| `T11.raw.bank` | the same, bank-marketing | 4.13 | `int_commas` | E | |
| `T11.raw.covertype` | the same, covertype | 4.13 | `int_commas` | E | |
| `T11.raw.electricity` | the same, electricity | 4.13 | `int_commas` | E | |
| `T11.raw.higgs` | the same, higgs | 4.13 | `int_commas` | E | |
| `T11.raw.jannis` | the same, jannis | 4.13 | `int_commas` | E | |
| `T11.raw.miniboone` | the same, MiniBooNE | 4.13 | `int_commas` | E | |

## 6. Resampling and seeds

No bootstrap and no interval anywhere in this unit; `values.json` carries no `seed_scheme`.

**The C1-acc simulation (the six `C06.sim_*` tokens, class S).**
- Unit: one simulated attack run; strata: n ∈ {200, 2000, 20000}, simulated separately; R = 600 runs per n (the
  original's run count; the SE tokens are defined at that R).
- Seeds: the program's own, in the form of `docs/g3-interface.md` section 6.1: per n,
  `numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32("rederive"), crc32("early"),
  crc32("c1acc-sim"), crc32(str(n))]))`, seed string `20261016/rederive/early/c1acc-sim/<n>`, all runs of one n drawn in
  sequence from that one generator. The original seeded numpy's default generator with an integer derived from n
  (for an investigator: 7000 + n), and this sheet does not give its draw order, so **the written scheme does not let
  the writer reproduce the replicates exactly**: the tokens are compared under rule S.
- Every run is defined (no undefined replicate).
- Monte Carlo SEs, written to `values.json` `se`: for `C06.sim_<n>`, the run SD (ddof 1) / √R; for
  `C06.sim_<n>_se`, the value / √(2 (R − 1)) (normal approximation to the SE of an SD).
- For the main session's `classes.json`: `C06.sim_<n>` takes `orig_se` = the token id `C06.sim_<n>_se`;
  `C06.sim_<n>_se` takes `orig_se` = its original value / √(2 × 599), a number the main session fills in.

**The PIT re-check (4.10)** is not resampling: it regenerates the original's rows from the public test key under the
written stream names (`"pit-diag"`, instance id, set index), so its tokens are class E. The prescreen and admission
tables were also drawn from seeded streams, but this unit does not regenerate them.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The K1 attack runs (C1-acc, null, V′, C1-ll) and their scoring on 10^6 private rows | master seed; the oracle on private rows (the plan's list names "the K1 attack's scoring") | `results/k1/k1-g0-20261002/cells.jsonl` (`acc_mean`, `acc_se`) |
| The proposer diagnostics' LLM calls, extraction, sandbox fits, predictions and scoring | paid calls and the sandbox | each run's committed `units.jsonl` (`status`) |
| D5's choice rule (costs, the effort probe, the ranking) | not a token; needs the cost and probe fields | the recorded pick, `v10` (4.2) |
| The G0 PIT on 50,000 master-key rows per card | master seed; the oracle on private rows | `results/oracle-g0/oracle-g0-20261003/cells.jsonl` (`pit_ks_stat`, `pit_ks_p`, `pit_n`) |
| The pre-screen's fits and exact scoring | model fits and the oracle (public key, about 1 core-hour; not needed for the tokens) | `results/prescreen/prescreen-20261001-a/candidates.csv` |
| The admission's recipe fits and exact scoring | master seed; "the admission's recipe fits" (the plan's list) | `results/admission/admission-20261002/candidates.csv` (`fam_*`) |
| TabICL's fit and T_anchor's exact scoring | a model fit and the oracle on private rows | the two anchor parts (`T_anchor`) |
| The ref-hpo and real reference tuning, refits and sandbox replays (R_ref, T_start, headroom) | model fits, the sandbox, private rows | `results/ref-hpo/ref-hpo-20261004/pairs-main-w*.jsonl`; `results/real-ref/real-ref-20261029/pairs-w*.jsonl` |
| The OpenML downloads | network; the files are pinned | `data/real/*.arff` (md5-checked) |
| The red-team checklist and the image build | the sandbox | the red-team record (`image_id`); `--docker-inspect` reads the local image only |
| The original loop-sample printout | recomputed here from the design config (4.7) | none needed |

## 8. The program's contract

- **Module:** `analysis/rederive/early.py`.
- **Command:**
  `uv run python -m analysis.rederive.early --out DIR [--raw-root results/raw] [other options of 3.1]`. `--out` is
  required (except with `--self-test`). In the plan's layout DIR is `results/rederive/<run_id>/early/`.
- **Stages and resume.** The work is split into stages: `diag`, `k1`, `sim`, `sample`, `anchor`, `pit-g0`,
  `pit-recheck` (one sub-stage per set), `prescreen`, `admission`, `real-<dataset>` (one per dataset), `delta`,
  `redteam`. Each finished stage writes `DIR/work/<stage>.json` (its unrounded results, cross-checks and input hashes;
  the PIT sets also `DIR/work/pit-set-<k>.npy`), atomically. A rerun with the same options skips finished stages. An
  invocation stops starting new stages after `--max-minutes` and exits with code 4 ("incomplete: rerun"). When every
  stage is finished, the program writes the outputs below; it refuses if DIR already holds `values.json`. Expected
  CPU: seconds to minutes per stage, except the PIT sets (several minutes each on the N100) and the covertype parse.
- **Outputs:**
  - `DIR/values.json`: `{"unit": "early", "values": {<token id>: <unrounded number or string>}, "notes": {<token id>:
    <text>}, "not_computed": {<token id>: <reason>}, "se": {<C06.sim_* id>: <Monte Carlo SE>}}`. Every token id of
    section 5 appears exactly once, in `values` or in `not_computed`, and no other id. Counts are JSON integers;
    `C05.image_full` and `C48.sample_share` are strings; the rest are floats. Notes name which inputs and cross-checks
    applied, with no figure.
  - Side files (for an investigator; never printed): `DIR/diag.json` (per run and variant: counted units by status;
    D6's b, c and shared count), `DIR/k1.json` (arg-max and arg-min cells), `DIR/sim.json` (per n: R, mean, SD, the
    seed string), `DIR/anchor.jsonl`, `DIR/pit.json`, `DIR/pit_sets.jsonl`, `DIR/real_rows.jsonl`.
  - `DIR/meta.json`: `unit: "early"`; the command as typed; git commit and dirty flag (tracked files); start and end
    UTC; CPU seconds (summed over invocations); Python, numpy and scipy versions; the options; `inputs`: every file
    read with path (relative to the repository root, or `<home>/…` for the 285H part) and sha256 (md5 too for ARFF
    files); every pin of 3.12 with expected, found, match; every cross-check of section 4 (true, false or not run);
    the sha256 of every output file.
- **Exit codes:** 0 when every token is in `values`; 2 when any is in `not_computed` (one stderr line
  `refused: <token group> <check>` per refusal, no value or line content); 3 on any other error, printing only the
  exception's type, nothing written outside `DIR/work/`; 4 incomplete.
- **Console:** only counts (records read, tokens computed and not computed, stages done), pin and cross-check results
  (yes or no), paths and sha256s. It never prints a token's value, a count of failures, units, rows or candidates, a
  p, a share, a closure, a digest or a record's field.
- **`--self-test`** (never official), on synthetic files in a temporary folder: unit records with all three statuses,
  a duplicated (variant, prompt) (refused) and variants with different prompt sets; McNemar p for small (b, c) pairs
  against binomial tails summed independently with `fractions.Fraction`, including b + c = 0 and b = c; a K1 cell file
  with a missing cell (refused) and a known pooled mean and SE; the simulation at a tiny n against brute-force
  enumeration of the rounding and tie rules on hand-made probe matrices; the loop-sample rule on a synthetic grid with
  an odd D; criterion 4 with a non-positive headroom and a card-hash mismatch; a CSV with `nan`, `inf` and empty cells
  for rules 1-2; an admission CSV with a missing family and a quoted `closures_json`; tiny ARFF files with quoted
  nominal values, comments, `?`, a NaN-vs-NaN duplicate, a −0.0 vs 0.0 duplicate, a conflicting-label pair, a sparse
  row (refused) and a field-count error (refused); a real pair file with an identical repeat and a differing repeat
  (refused); a KS D and p on a small sample against a direct computation. Prints pass or fail per case.
- **Single-threaded.** Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` and
  `NUMEXPR_NUM_THREADS` to 1 before numpy loads, and run the oracle under `threadpoolctl.threadpool_limits(1)`.
- **Libraries.** numpy, scipy (`stats.kstwo`, optionally `io.arff` for the row-count cross-check), the standard
  library, `harness.config` (`load_config`, `APPROVED_IMAGE_ID`), `bottomless.scm`, `bottomless.seeds`,
  `bottomless.oracle`, `bottomless.draws` (`N_DRAWS`) and `bottomless.references` (`family_v3`). Nothing from
  `analysis/` outside `analysis/rederive/`, and none of the files of section 9.
- **Reading discipline.** Result records are read only through code. Of each run folder the program opens only the
  files section 3 names (never `summary.md`, `summary.json`, `proposers.*`, `sample.json`, `instances.jsonl` or
  `delta_real.csv`), and never `results/raw/diag/*/outcomes.jsonl` or `sample-outcomes.json`.
- **Files written** with LF line endings (open with `newline=""` or write bytes).

## 9. Off limits for the writer

The writer may not open, as files or by import:
- **The producing scripts and their imports:** `analysis/k1_g0_summary.py`, `analysis/oracle_g0.py`,
  `analysis/pit_diagnostic.py`, `analysis/prescreen_summary.py`, `analysis/real_delta.py` and
  `analysis/refhpo_summary.py`, `analysis/diag_proposers.py`; in fact every file under `analysis/` except
  `analysis/rederive/` (the plan's rule). `controls/` (in particular `controls/k1_g0.py`, `controls/c1.py`),
  `anchor/` (`anchor/report.py`, `anchor/run_anchor.py`, `anchor/fit_predict.py`), `real/` (`real/check.py`,
  `real/draws.py`, `real/download.py`, `real/datasets.py`, `real/reference.py`), `gates/` (`gates/common.py`'s loop
  sample, `gates/replay.py`).
- **Producing files in the allowed folders:** `harness/diag.py` (it wrote the diagnostics' summaries and unit
  records), `harness/redteam/run.py` (it wrote the red-team record), `bottomless/admit.py` and
  `bottomless/admission.py` (they wrote both candidate tables and the stored closures). The format facts the program
  needs are in section 3.
- **Tests:** all of `tests/` (`tests/reference_replay.py` is not used by this unit).
- **The target result folders,** every file, `meta.json` included (the program reads the files section 3 names only
  through code): `results/diag/diag-20261021b/`, `results/diag/diag-20261008h/`, `results/diag/diag-20261007/`,
  `results/k1/k1-g0-20261002/`, `results/loop-sample/m2-f1-grid-20261023/`,
  `results/anchor-tabicl/m4-anchor-tabicl-20261129/`, `results/oracle-g0/oracle-g0-20261003/`,
  `results/oracle-g0/pit-diagnostic-pool-003/`, `results/prescreen/prescreen-20261001-a/`,
  `results/admission/admission-20261002/`, `results/real-delta/real-delta-20261029/`,
  `results/real-check/real-check-20261004b/`, `results/redteam/redteam-20261004/`; also
  `results/raw/m4-anchor/combine.*` and `export-*`, the parsed caches in `data/real/`, and `results/raw/diag/`.
- **Git history of those folders:** no `git log` or `git show` of commit messages touching them (some messages print
  results); `git show <rev>:<path>` only for files this sheet names.
- **`results/decisions.md`** except the lines this sheet names: `:29-37`, `:119-124`, `:128-133`, `:135-145`,
  `:385-387`, `:398`, `:992-1006`, `:1208-1218`, `:2987-3069`, `:3088-3096`, `:10989-10995` and the plan
  `:12042-12129`. In particular not `:58-81`, `:154-169`, `:213-262`, `:461-512`, `:1036-1146`, `:1220-1276`,
  `:1366-1390`, `:3145-3205`, nor any later entry quoting these runs: they print this group's values.
- **Numbers and drafts:** `results/paper-numbers/`, `analysis/paper_numbers_spec/`, `drafts/`; the token list's
  `note` fields (`docs/rederive/tokens/early.json` carries printed texts in its notes); the inventory files of the
  earlier read-only pass.
- Outputs of other groups' programs under `results/rederive/`.

## 10. Open points (for the main session)

1. **Blindness limits in texts the writer may read.** The plan lets the writer read `PLAN.md`, `PREREG.md` and
   `docs/`, and several of them print this group's values or close forms: `PREREG.md:122` and `:640` (the K1 cell
   range: `C06.cell_min`, `C06.cell_max`); `PLAN.md:82` and `:301` (the approximate C1-acc range); `PLAN.md:120` (the
   pre-screen share); `PLAN.md:363-371` (the raw rows, `T11.raw.*`); `PREREG.md:298` (pool-009's closure);
   `PREREG.md:675` (covertype's pool and the range of the others); `docs/oracle-note.md:134` (the PIT p range);
   `harness/config.py:53` (the image digest, a T token anyway); `PREREG.md:680`, `:1010`, `:1049` (the sample share,
   which is 4.7's T cross-check source anyway); `results/decisions.md:3015`, `:993` and `:1209` (the diagnostics'
   prompt counts, design settings that equal `A4.sp_prompts` and the C79 denominators when no unit is an API error). Either
   hand the writer redacted copies, or disclose in S6 that these tokens' second values were computed by a writer who
   could have seen the printed numbers (the programs still recount from the records).
2. **D6's comparator** is fixed as `v10` from the recorded pick, not re-derived: D5's ranking needs the cost, probe
   and timing fields, and no token depends on them. A re-derivation of the pick would be a separate small program.
3. **D6's printed digits.** The draft prints the p with more digits than the token's `fixed:3`; the extra digits are
   literal draft text. `values.json` holds the unrounded p, so the main session can check them.
4. **C79's treatment of API-error units** (left out) is the original's; the program records how many such units
   exist (none expected), so the choice cannot change these tokens.
5. **The PIT re-check's regeneration** uses today's library oracle; the original ran on 2026-10-03, before the oracle
   hardening rounds (`607a198`, `3f58d66`). numpy and scipy are at the same versions (`uv.lock` at `f5cd62d` and at
   HEAD) and the card is unchanged, so the rows are the same; u can differ only at the oracle's error level, which
   should not move a 3-decimal p. A miss there is investigated against the per-set side file, not closed by a wider
   rule. The stage costs tens of CPU minutes on the N100.
6. **S3.pit_min_p** is a re-read of the stored p with a recomputation from the stored D: the master-key PIT rows are
   not regenerated (the plan's rule for the oracle on private rows). A deeper check would need the master key on the
   host.
7. **T1 closures** come from the stored per-family closures; the recipe fits are not redone (the plan's list). The
   cross-check against `closures_json` is at its 4-decimal precision only.
8. **C05.image_full and C06.runs** are T tokens whose only named source is the run's own record; the program's
   cross-checks (the approved-image constant, Docker, the PLAN minimum) are recorded, not used as the value.
9. **The dedup rule** (features plus the *task* label; NaN equal; −0.0 equal; conflicting labels kept) is the
   original's code. On covertype and jannis, deduplicating on the raw label instead could give a different count; the
   side file records that alternative, so a miss can be traced to the reading.
10. **T11.delta's R_ref** depends on the stored sandbox-replay outcome (which candidate passed); the program re-derives
    the arithmetic and the consistency checks only.
11. **The 285H anchor part** is read from the N100's copy outside the checkout; its sha256 must match the anchor run's
    pin, else the three 285H tokens go to `not_computed`.
12. **`C48.sample_share` is class E** here (computed by the D12 rule from the design config), with PREREG's stated
    share as a T cross-check. The main session may prefer class T; both should agree.
