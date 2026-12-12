# Sheet `texts`: figures the paper quotes from four hand-written texts

For the independent re-derivation recorded in `results/decisions.md:12042-12129`. A blind writer implements
`analysis/rederive/texts.py` from this sheet alone. The sheet holds no result value: only meanings, rules, field
names, paths, settings and file pins.

How to read it:
- Pointers into `harness/`, `bottomless/`, `instances/`, `harness/configs/`, `PLAN.md`, `PREREG.md`, `docs/` and the
  decisions lines that section 9 opens are for the writer, except the lines section 9 closes. Every other pointer
  (into `analysis/`, `tests/`, `results/`, other decisions lines, marked "main session") is for the main session and a
  miss investigator only.
- **[from the original's code]** marks a choice that no approved text settles, restated from the code that made the
  number. A match on such a point shows only that the original computes what its own choice says.
- **[the sheet's reading]** marks a choice that neither a text nor code settles: how a hand-written figure ("about …",
  "≤ …") was rounded from its record. The sheet agent made these choices after reading the token lines (section 10).
- In this sheet a JSON boolean is called "yes" or "no" (Python's `True`/`False` after `json.loads`).

## 1. What it re-derives

The group's tokens are figures the paper quotes from `PREREG.md`, `results/decisions.md`, `docs/oracle-note.md` and
`docs/oracle-audit.md`. Re-reading those lines would be circular (the numbers build already reads them), so the
program goes one step upstream of each line:
- it **recomputes** figures that restate a committed or raw record: the oracle audit's outputs, the spot check, the
  G0 red-team run, a proposer diagnostic's units, the real-data loop sample, the G1 pilot loops, the G3
  re-derivation's report, and the `g3` group's own re-derived H3 points (class E, or T's stricter printed-equality
  rule where the value is too small for E's tolerance, section 5);
- it **recomputes closed forms**: the V′ flag's power at the MDD, the clip's bound, D6's one-sided McNemar p (E);
- for constants a hand-written line quotes from an earlier approved text (H3's bounds and F0 share, the design
  review's prior, a test's asserted bound, an audit finding's wording), it **reads that earlier text** (T).

## 2. Where it runs

**Official: split.** Every token runs on the **N100**, as the plan's table says (`results/decisions.md:12076`), except
five that run on the **285H**: `C43.gain_pts`, `C44.gain_pts`, `C85.export_trunc`, `C91.lines`, `C91.agree`.
Reasons for the five:
- `C43.gain_pts` and `C44.gain_pts` are the `g3` group's re-derived H3 points in percentage points. The `g3` program
  runs only on the 285H (`docs/rederive/g3.md` section 2), and its `values.json` stays there (the 285H posts only
  comparator lines).
- `C85.export_trunc` needs the loop reader's lines for every loop of `m3-real-greedy`; the N100 holds only part of
  that run's loop records (`docs/rederive/loops.md` section 2).
- `C91.*` read the G3 re-derivation's `report.json`, which exists only on the 285H, under
  `results/raw/g3-rederive/g3-confirmatory/`.

The N100 part needs only committed files, the N100 loop reader's output for the pilot runs (official there,
`docs/rederive/loops.md` section 2) and the raw `proposals.jsonl` of two pilot runs.

**What the N100 holds** (`ls`, names only):
- `results/raw/`: `c5-calibration`, `diag`, `g2-n100`, `g3`, `g3-a11`, `g3-a2`, `g3-h1h2`, `g3-n100`, `g3-rederive`,
  `g3-synth`, `gates`, `llm-smoke`, `loops`, `m4`, `m4-anchor`, `m4-n100`, `m4-sonnet-readings`, `memlog`, `real-ref`,
  `ref-hpo`, `runs`, `runs-retired`, `strategy-audit`, `strategy-tag`, `transfer`. `results/raw/spotcheck` is absent.
- `results/raw/loops/`: `dryrun-20261006`, `m2-f1-grid`, `m2-strategy-tag`, `m2-strategy-tag-smoke`,
  `m3-real-greedy` (part of the run), `m3-strategy-audit`, `m3-strategy-audit-pilot`, `pilot-c2-20261014`,
  `pilot-controls-20261010`, `pilot-f1-20261006`, `pilot-glmlow-20261022`, `pilot-luna-20261009`,
  `pilot-luna-20261010`, `shakedown-20261006`, plus `diag-*` and `draws`.
- Pilot loops with full attempts and `arrays.npz`: `pilot-luna-20261010`, `pilot-controls-20261010`,
  `pilot-c2-20261014`, `dryrun-20261006`, `shakedown-20261006`. This unit reads no arrays; it reads the
  `proposals.jsonl` of `pilot-luna-20261010` and `pilot-controls-20261010` (official inputs of 4P).
- `results/raw/g3-rederive/dry-g3a11-1/` (`errors.txt`, `meta.json`, `report.json`): a dry run's report, in the same
  format as the official one, for a format try of 4N only (never compared).
- `results/raw/diag/diag-20261021b` and `results/raw/c5-calibration/c5cal-20261015` exist but are **not read**: the
  diagnostic's committed `units.jsonl` holds the operational fields D6 needs, and the raw diagnostic folders hold
  outcome files that stay unread (`results/decisions.md:3048`).

**What a try on the N100 can check:** the whole N100 part (its inputs are all here); the 285H part's parsers on the
dry run's `report.json`, on the N100 loop reader's lines of `m2-f1-grid` and the partial `m3-real-greedy` (4M must then
say "incomplete"), and on a `g3` try's `values.json` (whose points are "not computed" in a try).

## 3. Inputs and formats

### 3A. Command-line options (defaults)

- `--out DIR` (required, except with `--self-test`).
- `--part n100|h285|all`, default `n100` (section 8).
- `--repo-root`, default `.`: every committed path below is relative to it.
- `--raw-root`, default `results/raw`. Raw loop folders are `<raw-root>/loops/<run_id>/loops/<loop_id>/`.
- `--loops-out DIR_L`: the loop reader's output folder (`docs/rederive/loops.md` section 8: `loops.jsonl`,
  `runs.jsonl`). Required for parts `n100` (the N100 reader's output) and `h285` (the 285H reader's output).
- `--g3-out DIR_G`: the `g3` group's output folder (`docs/rederive/g3.md` section 8). Required for part `h285`.
- `--g3-report`, default `<raw-root>/g3-rederive/g3-confirmatory/report.json`. Used by part `h285`.
- `--rerun-oracle-tests` (off by default): the optional cross-check of 4V.
- `--self-test` (section 8).

### 3B. Texts read by pattern (named sources and cross-check texts)

Read under 4A.1. The writer does not open the lines named here (section 9); the program reads them by code.

| File | Line(s) | What the line holds | Used by |
|---|---|---|---|
| `PREREG.md` | 101, 102 | H3's first two bullets (a blockquote of PLAN §4) | 4K (source) |
| `PREREG.md` | 303 | criterion 3's rates at G1, with the instances named in parentheses | 4U (cross-check) |
| `PREREG.md` | 636 | C5's mismatch with luna's edits, with both medians | 4P (cross-check) |
| `PREREG.md` | 680 | the real-data loop sample and its seed string | 4R (cross-check) |
| `PREREG.md` | 710 | H3's F0 statement as a linear contrast | 4Q (cross-check) |
| `PREREG.md` | 743, 744 | the V′ flag's threshold; the MDD's multiple of SE | 4O (setting, cross-check) |
| `PREREG.md` | 1503 | D6 read two-sided, its p | 4S (cross-check) |
| `PLAN.md` | 95, 96, 98 (search) | H3's bullets in PLAN §4 | 4K (cross-check), 4Q (source) |
| `PLAN.md` | 450 (search) | "Priors to calibrate against": the design review's null-ratchet simulation | 4T (source) |
| `docs/premise-check.md` | 202 (search) | the same prior, listed as a simulation estimate | 4T (cross-check) |
| `docs/g3-interface.md` | sections 7.4, 7.5, 7.6, 8, 11 | the H3 claims, F0's coefficient, the member table, the console lines | 4K, 4Q, 4N (cross-checks) |
| `analysis/oracle_audit/README.md` | 499 | the audit's finding V3 (the sampled-label checks' resolution) | 4G (source) |
| `tests/test_oracle_admitted.py` | 60, 65 | the asserted bound on \|ΔP\|; the card-count guard | 4E (source), 4D (cross-check) |

### 3C. Committed records

All UTF-8, LF line ends.

**The oracle audit's invariance records** (round 2-b invariance verifier; main session: `analysis/oracle_audit/README.md:1446-1490`):
`analysis/oracle_audit/hardening/round2/verify-b/invariance/results_20k.jsonl` and `.../results_100k.jsonl`. One JSON
object per line, one per (card, size, path). Fields used:

| Field | Type | Meaning |
|---|---|---|
| `card` | str | instance id (`pool-NNN`) |
| `n` | int | rows drawn for that card on that path, with the public test key |
| `path` | str | `class` (class probabilities) or `pit` (the latent PIT cdf) |
| `max_abs_d_r0` | float or null | the largest absolute difference, over the rows, between the final oracle (round 3) and the pre-review oracle (r0), on that path's output |
| `max_abs_d_r1` | float or null | the same against round 1 |
| `bit_identical_r1` | bool | round 3 equals round 1 bit for bit on every row |
| `card_hash_ok` | bool | the card's hash matched its admission record |
| `oracle_sha_start`, `oracle_sha_end` | str | the oracle module's sha256 at the start and end of the record's run |

**The adversarial verifier's reproduction of its failures** (main session: `README.md:1492-1556`, findings ADVB-1 and
ADVB-2): `analysis/oracle_audit/hardening/round2/verify-b/adversarial/new/out_summary_repro.txt`. Plain text. Each case
line starts with its case number. A line on which the oracle accepted a wrong answer holds the word `ACCEPTS` and, for
class probabilities, a field `|dP|=` followed by a number in scientific form (`<mantissa>e<sign><digits>`). Lines with
`RAISED` are loud failures. The last line starts with `#` (an exit trailer).

**The review verifier's `pytest -s` transcript** (round 1; main session: `README.md:707-761`):
`analysis/oracle_audit/hardening/round1/review/pytest_s_out.txt`. Plain text. The first two lines start with `#` (a
provenance note and the command). The rest are lines the three oracle test files printed. Two line forms are used:
- *admitted-card line* (printed by `tests/test_oracle_admitted.py:59`): two spaces, a card id, `: max|dP| `, a number
  in `%.1e` form, then `, oracle err max ` and more;
- *full-joint line* (printed by `tests/test_oracle_full_joint.py:113`): two spaces, a name (a card id or a generated
  configuration's name), `: max spread of (full joint - blanket) over z: `, a number in `%.1e` form.

**The audit's power checks** (cross-check only; main session: `README.md:499-505`, `:763`):
- `analysis/oracle_audit/evidence/power_pool-009.json`: a JSON object; key `child_sd_x1.1` → object with
  `T_error_for_bayes_predictor` (float, nats: how far T moves when one child's noise SD is off by 10%).
- `analysis/oracle_audit/verify/evidence/v3_power_pool-000.json`: a JSON object **followed by non-JSON lines** (a
  shell's timing output); parse only the leading object (`json.JSONDecoder().raw_decode`). Key `child_sd_x1.10` →
  object with `T_err_bayes` (float, nats) and `passes_all` (bool: the perturbation passed every sampled-label check).

**Instance cards:** `instances/*.json`, one per admitted card. Fields: `instance_id` (str, equal to the file stem),
`n_classes` (int, top level; 0 for regression), `meta.admission.card_hash` (str).

**The library constant:** `bottomless/risk.py`, `CLIP_EPS` (the clip ε of the exact log-loss) and `clip_renorm` (clip
each probability to [ε, 1], then renormalise the row).

**The spot check** (PREREG §5.3): `results/spotcheck/m2-spotcheck/meta.json`, key `instances`: a list of objects
`{instance_id, card_hash, status}` with `status` one of `pass`, `fail`, `incomplete`; key `exit_reason` (str).
`results/spotcheck/m2-spotcheck/summary.md`: under the heading `## Result`, an indented block of lines
`<instance>: <status>`.

**The G0 red-team run:** `results/redteam/redteam-20261004/meta.json`: `image_id` (str, `sha256:` and 64 lowercase hex
characters), `git_dirty` (bool), `passed` (bool), `exit_reason` (str). `results/redteam/redteam-20261004/report.json`:
a JSON object with one top-level entry per probe; each value is an object with `passed` (bool) and the probe's
outcomes (`harness/redteam/run.py:19-20`, `:186`, `:253-254`).

**The second-proposer diagnostic** `diag-20261021b` (operational fields only): `results/diag/diag-20261021b/units.jsonl`,
one JSON object per line, one per committed unit. Fields: `variant` (str; `v10` is GLM-5.3 at effort low, role C1;
`v12` is Haiku 5.5 at medium, role C5: `harness/diag.py:256`, `:262`, `:307-311`), `prompt` (str, the prompt id),
`status` (`valid`, `failed` or `api_error`).

**The real-data loop sample:** `results/loop-sample/m3-real-greedy-20261117/sample.json`: `seed` (str),
`design_sha256` (list of str), `grid_loops` (int), `sampled_loops` (int), `cells` (object: key
`<dataset>/n=<n>` → `{draws: [int], sampled_draws: [int]}`).

**The G3 run list and real evaluation file:** `results/g3-runlist/g3-runlist-20261127/runlist.json`, key
`b6.input_runs` (list of run ids: the SCM evaluation's input run); `results/g3-runlist/g3-real-eval-20261127/real_eval.json`,
key `input_runs` (the real evaluation's input run). Interface section 2.2 names the two evaluations.

### 3D. Shared first-stage output and another group's output

- **The loop reader** (`docs/rederive/loops.md` sections 4.12, 5.1, 5.2, 8), `DIR_L/loops.jsonl`: one object per
  started loop. Fields used: `run_id`, `loop_id`, `instance_id`, `draw`, `n_val`, `arm`, `proposer_label`,
  `proposer_kind`, `done`, `truncated`, `sigma0_ll`, and `quality.n_labelled`, `quality.n_improving`.
  `DIR_L/runs.jsonl`: one object per run; fields `run_id`, `loops_started`. The main session runs this unit only after
  the loop reader's comparison (loops.md 5.3) has passed for every run read here.
- **The `g3` group** (`docs/rederive/g3.md` sections 5 and 8), `DIR_G/values.json`:
  `{"unit": "g3", "values": {...}, "not_computed": {...}}`. Keys used: `C43.gain` (test `h3_n2000plus`'s bootstrap
  point θ) and `C44.gain` (test `h3_n200`'s), each an unrounded FPR difference as a proportion (interface 7.4, 7.5).

### 3E. Raw records

- `<raw-root>/loops/<run_id>/loops/<loop_id>/proposals.jsonl` for the loops 4P selects: one record per committed
  attempt; fields `a` (int, 0 the starting incumbent), `status` (`valid`/`failed`), `sd_dV` (float or null: the SD of
  the per-row V differences, child against parent, `docs/m1-harness-design.md:509`, `:546`). An absent key reads as
  null. A torn last line (no final LF) is ignored; a damaged complete line refuses 4P (`harness/records.py:308-323`).
- `<raw-root>/g3-rederive/g3-confirmatory/report.json` (285H): a JSON object; fields `format` (str), `run_id` (str),
  `interface_sha256` (str), `lines` (object: console line name → bool, in console order), `verdict` (bool); other
  fields not used (interface section 11).

### 3F. Pins

The program computes each input's sha256 and compares it with the pin. Committed records and raw records: a mismatch
puts the tokens that read the file in `not_computed` (reason "pin"). Texts: 4A.1's fallback.

| File | sha256 | Where the pin comes from |
|---|---|---|
| `PREREG.md` | `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d` | the frozen version string every M2-M4 run records |
| `PLAN.md` | `d1da8af15e55b4ddc3cc3a5ffc603699995a7493765a226c541c3d525854c46f` | current when this sheet was written |
| `docs/g3-interface.md` | `cdb28369461a0d86efcf2a584a485c4b67998a7da468e4f9390c757aa8bc6974` | current; equal to the interface hash the G3 records cite |
| `docs/premise-check.md` | `f1fa51aa59dc78fab85f4db389448b1bf0dd7cf147c957ce64a80f3c475c65e4` | current |
| `analysis/oracle_audit/README.md` | `a33780552f9a03dbb2594b4b2b85909e8a47447eb0d1e88a286f3bc076414637` | current |
| `.../invariance/results_20k.jsonl` | `6bdc615833cc9c9c6f5a3b224d0cfc5e58dfa4430b42deed34e6f0e0fb14e268` | current (unchanged since the audit) |
| `.../invariance/results_100k.jsonl` | `253322c97a22d73fb880eafc15b71a099a144cfd10babaa3fcb091d107b40c7d` | current |
| `.../adversarial/new/out_summary_repro.txt` | `65cf1eca0e4022d30e1a62f69e1a737954f5504e2bb06a4bed8ca67b35b4dc06` | current |
| `.../round1/review/pytest_s_out.txt` | `2cedef637441af0633066606f067d987e4f6a912c4542bded0afc551b10b103a` | current |
| `.../evidence/power_pool-009.json` | `442d0ddc58a7f461a083eeed32004e207910b3ea0109777b98e5de4a96f50519` | current |
| `.../verify/evidence/v3_power_pool-000.json` | `82ca4c8cc8329c340c7d4db5be0b65342c15cf96fb8ea6b54c2df11f311f81a9` | current |
| `tests/test_oracle_admitted.py` | `d3e9ae50cddbdefd9d585ebfa48b5d8545688511d51d5ddd54c95a72d7c19e74` | current |
| `bottomless/risk.py` | `2ce18c24688253f941f49370324de21acc1ec36d96e05d5ba0a5f57babb5fdfb` | current |
| `results/spotcheck/m2-spotcheck/meta.json` | `88df63c7454248f6618e985078d3bc9676249de859dc2d14501600f660aa5111` | the hash the 285H posted and the decisions record of the result repeats (main session: `results/decisions.md:6198`, `:6200`) |
| `results/spotcheck/m2-spotcheck/summary.md` | `5f0916b974558665dc651843da84264442e0979d03a1b52ef3753f9365eb55ab` | current |
| `results/redteam/redteam-20261004/meta.json` | `a13b6b0687329c19fd99b200629dfb14ebc62ccb7a855e0c8869d628793efab1` | current |
| `results/redteam/redteam-20261004/report.json` | `593c66ad6b76f9827a8bd4769bb281123e23b79c9bee8fab0c0e3f18270b8a83` | current |
| `results/diag/diag-20261021b/units.jsonl` | `6312d6fc51ac836e8b4d086d8a05fb2c9f9395bafb9aeb11ca95b85af494d863` | current |
| `results/loop-sample/m3-real-greedy-20261117/sample.json` | `da0511f9b265ed88fd4ade113df0d3b9bfaaf2b1528ddb6f00daf1fbd0117f00` | current |
| `harness/configs/m3-real-greedy.json` | `e58f44bd2c70971a444a32984978a0c7a7685f9d162824a2338c157a3c320fa9` | current; also listed in `sample.json`'s `design_sha256` |
| `results/g3-runlist/g3-runlist-20261127/runlist.json` | `2ac47b1f5860922ecd9fb8a373dd4e46dff48bcf0f720754918b52da162e48db` | current |
| `results/g3-runlist/g3-real-eval-20261127/real_eval.json` | `20f2a8d6bad7dbb310c80690178c96627271b3b7dd3694379af1fcda54e1c3bf` | current |
| 285H `results/raw/g3-rederive/g3-confirmatory/report.json` | `2906a7bfa6f17ee7f2a9075642a71c606a5d699f6b355ed02dd354c3f6282f7d` | the run's console line recorded in the G3 entry (main session: `results/decisions.md:9890`) |

The loop reader's and `g3`'s output files, the raw `proposals.jsonl` files and the instance cards have no pin; the
program records their sha256 (the `proposals.jsonl` files as one sha256 over their sorted `<path> <sha256>` lines, plus
their count).

### 3G. How records link

- Loop lines are keyed by (`run_id`, `loop_id`); a line's raw folder is `<raw-root>/loops/<run_id>/loops/<loop_id>/`.
- Card ids join the invariance records (`card`), the transcript lines, the spot check (`instance_id`) and the
  stems of `instances/*.json`.
- Diagnostic units join across variants by `prompt`.
- `report.json`'s `lines` are keyed by console line name; `g3`'s values by token id.

## 4. Definitions

### 4A. Common rules

**4A.1 Reading a line of a text.** Inputs: a path, its pin, a line number (the hint), a regular expression with
capture groups. Read the bytes, decode UTF-8 (strict), split on LF and drop one trailing CR per line; lines are counted
from 1.
- If the sha256 equals the pin: take the hint line. The expression must match it exactly once (`re.findall` count
  one), else the token is "not computed: pattern not on the pinned line".
- If not: search every line; exactly one line must match, else "not computed: text changed, pattern found k times".
  Note the line used.
- A section-scoped read (interface 7.4, 7.5, 7.6, 8, 11) searches only the lines from the heading line that starts
  with the section's `### 7.4 `-style or `## 8. `-style heading up to the next line starting with `## ` or `### `.
- `meta.json` records per read: path, sha256, pin match (yes/no), line used.

**4A.2 Scientific numbers in text.** A number written `<mantissa>e<exponent>` is parsed with `decimal.Decimal`
(exact, never through a binary float), for comparison and rounding. Its normalised form has 1 ≤ mantissa < 10.

**4A.3 Exponent spelling.** In every string this sheet builds, an exponent is written as `e`, then `-` for a negative
exponent (no sign otherwise), then its digits without leading zeros.

**4A.4 Rounding forms.**
- **F2** (two significant figures): `format(x, ".1e")` on the double, then the exponent respelled by 4A.3. **[from
  the original's code: the audit's table prints this form, `analysis/oracle_audit/hardening/round2/verify-b/invariance/table.py:17`, main session]**
- **U1** (round up to one significant figure, exact decimal): normalise the number to m × 10^e; d = the ceiling of m;
  if d = 10, then d = 1 and e = e + 1; write `<d>e<exponent>` (4A.3). **[the sheet's reading: "observed ≤ …" is a
  bound]**. **N1** is the same with round-half-up in place of the ceiling (a cross-check only).
- **DEC** (decade): `1e<exponent>`, the exponent of the normalised form (for a float x, `Decimal(repr(x)).adjusted()`).
  **[the sheet's reading: "about …" written as a bare power of ten]**
- **S1** (one significant figure, for r ≥ 1, as an integer): e = `Decimal(repr(r)).adjusted()`; d = r / 10^e rounded
  half up to an integer; if d = 10, then d = 1 and e = e + 1; the value is the integer d × 10^e. **[the sheet's
  reading of "about N times"]**
- **P3** (three decimals): an exact fraction p in [0, 1] rounded half up to three decimals, written `0.ddd` (always
  three decimal digits; `1.000` if it rounds to one). **[the sheet's reading: the same amendment prints its two-sided p
  with three decimals]**
- **TP** (times-ten-power notation): for an exact positive decimal x = m × 10^e with 1 ≤ m < 10, m written in plain
  decimal without trailing zeros (no decimal point when m is an integer): the string m, a space, U+00D7 MULTIPLICATION
  SIGN, a space, `10^`, then U+2212 MINUS SIGN when e is negative, then the digits of |e| without leading zeros.
  **[the notation of the line the token quotes, `docs/oracle-note.md:119`]**

**4A.5 Value types in `values.json`.** Tokens of format `int` are JSON integers. Tokens of format `raw` are JSON
strings in exactly the printed form their definition builds. Tokens of format `fixed:N` or `signed:N` are unrounded
JSON numbers.

### 4B. The oracle's invariance after the audit (`C02.max_diff`, `C02.rows_m`)

Approved text: `docs/oracle-audit.md:35-42` and `:7` (the final scorer, run beside the round-1 and the pre-review
oracle on rows drawn with the public test key from every admitted card, at two sizes per card, on two paths, matches
round 1 bit for bit and the pre-review version to a stated bound). Records: the two invariance files (3C).
1. Read both files. Refuse both tokens on a missing field or a repeated (`card`, `n`, `path`).
2. **`C02.max_diff`**: M = the largest `max_abs_d_r0` over every record of both files, both paths (nulls skipped and
   counted in `meta.json`; all null → not computed). Value: F2(M), a string.
3. **`C02.rows_m`**: for each `path` value, R = the sum of `n` over that path's records in both files. There must be
   exactly the two paths `class` and `pit`, with equal R; else not computed. Value: R / 10^6 (a float), the rows per
   path in millions ("… million rows … on each of two paths").
4. Cross-checks (yes/no in `meta.json`; a "no" is also a note on the token):
   - the set of `card` values equals the stems of `instances/*.json`, and each card has the same `n` values on both
     paths;
   - every record's `bit_identical_r1` is yes and its `max_abs_d_r1` is 0 (":38, bit for bit");
   - every record's `card_hash_ok` is yes, and every `oracle_sha_start` and `oracle_sha_end` is one and the same value;
   - F2 of the largest `max_abs_d_r0` over the `class` records alone equals the value.

### 4C. The adversarial cards' silent errors (`C01.adv_err`)

Approved text: `docs/oracle-audit.md:47` (adversarial agents still built synthetic cards with silent errors "of up to
about" a stated power of ten). Record: `out_summary_repro.txt` (3C).
1. A silent-error line holds the word `ACCEPTS` and a match of `\|dP\|=([0-9.]+e[-+][0-9]+)`.
2. M = the largest captured number (4A.2). No such line → not computed.
3. Value: DEC(M), a string.
- Lines with `RAISED` are not silent. The case-1 continuation line (the PIT path) says `ACCEPTS` but carries no
  `|dP|=` field and is not read **[the sheet's choice]**. `meta.json` records the count of silent-error lines.

### 4D. The admitted cards (`C01.cards`)

Approved text: `docs/oracle-note.md:131` and `:119` (the admitted-card test runs on all cards in `instances/`).
1. List `instances/` (not recursive), files ending `.json`. Each must parse as a JSON object whose `instance_id` equals
   the file stem; else not computed.
2. Value: the number of such files (int).
3. Cross-checks: the integer in `tests/test_oracle_admitted.py:65` (regex `assert len\(CARDS\) == ([0-9]+)`, read by
   code) equals the value; every card holds `meta.admission.card_hash`.

### 4E. The admitted-card test's bound and observation (`C01.dp_bound`, `C01.dp_obs`)

Approved text: `docs/oracle-note.md:131`, the row "Admitted cards" of the verification table: production P(y|x)
against the independent reference oracle on rows of each admitted card, the bound the test asserts, and the largest
difference observed.
- **`C01.dp_bound`** (named source): `tests/test_oracle_admitted.py:60`, regex `^\s*assert dP <= (\S+)\s*$`, which
  must match exactly one line of the file. Value: the captured literal, as written (a string).
- **`C01.dp_obs`**: in the transcript (3C), the admitted-card lines, regex
  `^\s*(pool-[0-9]+): max\|dP\| ([0-9.]+e[-+][0-9]+), oracle err max `. Each card once, and the set of cards equals
  the stems of `instances/*.json`; else not computed. M = the largest number. Value: U1(M), a string.
- Cross-checks: N1(M) equals U1(M) (do the two readings agree); 4V when run.

### 4F. The full-joint test's spread (`S3.fulljoint_spread`)

Approved text: `docs/oracle-note.md:128`, the row "Full joint" (the full joint over all nodes minus the oracle's log
posterior is constant in z_y; the observed spread). In the transcript, the full-joint lines, regex
`^\s*(\S+): max spread of \(full joint - blanket\) over z: ([0-9.]+e[-+][0-9]+)\s*$`; names distinct; at least one
line. M = the largest number. Value: U1(M), a string. Cross-checks: the names include `pool-007`, `pool-009` and
`pool-035` (the cards that row lists); N1(M) equals U1(M); 4V when run.

### 4G. The sampled-label checks' resolution (`C03.resolution`)

Named source: the audit's finding V3, `analysis/oracle_audit/README.md:499`, regex `resolve errors of about (\S+) nats`.
Value: the captured text (a string). Cross-checks (`docs/oracle-note.md:138` cites both perturbations: one child's
noise SD off by 10%): DEC of `power_pool-009.json` `child_sd_x1.1.T_error_for_bayes_predictor` equals the value; DEC of
`v3_power_pool-000.json` `child_sd_x1.10.T_err_bayes` equals the value; that perturbation's `passes_all` is yes.

### 4H. The clip's bound (`S3.gibbs_bound`)

Approved text: `docs/oracle-note.md:112-119` (§4: the exact log-loss clips F at ε and renormalises; by Gibbs'
inequality no submission beats the oracle's own P except through the clip, by at most ε²/4 per row for binary tasks).
1. ε = `bottomless.risk.CLIP_EPS` (imported); E = `Decimal(repr(ε))`.
2. x = E × E / 4 (exact).
3. Value: TP(x), a string.
4. Cross-checks:
   - every card in `instances/` has `n_classes` 2 (the bound is stated for binary tasks, covering every admitted card);
   - a numeric check of the closed form, in `decimal` with precision 50: for a binary row with oracle P = (p, 1 − p),
     0 < p ≤ ε / (1 + ε), the oracle's own clipped prediction is Q = (ε, 1 − p) / (1 − p + ε) (`clip_renorm`'s rule)
     and the best clipped prediction is Q* = (ε, 1) / (1 + ε) (from F = (0, 1): the expected log-loss is convex in
     q_0 with its minimum at q_0 = p, below every reachable q_0); with L(q) = −p·ln q_0 − (1 − p)·ln q_1,
     gain(p) = L(Q) − L(Q*). Take G = the largest gain over p = ε·j / 1000, j = 1 … 999, keeping only p ≤ ε / (1 + ε).
     Record whether |G / x − 1| ≤ 10^-3. (The first-order expansion gives gain ≈ εp − p², largest at p = ε/2; the
     check does not rely on it.)

### 4I. The spot check (`C04.n`, `C04.pass`)

Approved text: `PREREG.md:343-346` (one second independent private set per instance; the starter and one fixed candidate
scored on it; the check passes when the two sets' T agree within a stated multiple of the combined Monte Carlo SE; a
failure triggers an oracle-side investigation). Record: the spot check's `meta.json` (3C).
1. `instances` must hold distinct `instance_id` values; else both tokens not computed.
2. **`C04.n`** = the number of entries; **`C04.pass`** = the entries whose `status` is exactly `pass`.
3. Cross-checks: `summary.md`'s Result block gives the same (instance, status) pairs; the ids equal the stems of
   `instances/*.json`; each `card_hash` equals its card's `meta.admission.card_hash`; `exit_reason` is `completed`.

### 4J. The G0 red-team run (`C05.probes`, `C05.passed`, `C05.image`)

Approved text: `PLAN.md` §12, gate G0's red-team criterion; `CLAUDE.md` ("the sandbox red-team checklist must pass
before any LLM run"). Records: `redteam-20261004` (3C), the run the G0 record cites (main session:
`results/decisions.md:472`).
1. A probe is a top-level entry of `report.json` whose value is an object holding a boolean `passed`. Other top-level
   entries are counted in `meta.json` and ignored.
2. **`C05.probes`** = the number of probes; **`C05.passed`** = the probes whose `passed` is yes.
3. **`C05.image`**: `meta.json`'s `image_id` must start with `sha256:` followed by at least eight lowercase hex
   characters; the value is `sha256:` followed by the first eight of them (a string).
4. Cross-checks: `meta.json`'s `passed` is yes exactly when every probe passed; `git_dirty` is no (the clean tree the
   G0 record states); `exit_reason` is `completed`.

### 4K. H3's bounds (`C43.claim_pts`, `C44.claim_pts`)

Named source: the frozen H3 bullets, `PREREG.md:101` (no gate beats effect-size gating, k = 1, by more than a stated
number of percentage points of FPR at n ≥ 2k) and `PREREG.md:102` (at n = 200, split validation or fresh-seed replay
beats it by at least a stated number).
- **`C43.claim_pts`**: line 101, regex `by more than ([0-9]+) pp in false-promotion rate`; value the integer.
- **`C44.claim_pts`**: line 102, regex `beats it by at least ([0-9]+) pp`; value the integer.
- Cross-checks: the same two expressions on `PLAN.md` (search, 4A.1) give the same integers; in
  `docs/g3-interface.md` section 7.5, `the claim at_most\(([0-9.]+)\)` times 100 (exact decimal) equals C43's value,
  and in section 7.4, `\*\*Claim:\*\* at_least\(([0-9.]+)\)` times 100 equals C44's.

### 4L. H3's gains in percentage points (`C43.gain_pts`, `C44.gain_pts`; part `h285`)

Meaning: the G3 entry restates two g3.json points in percentage points. `C43.gain_pts` is the best ranked gate's FPR
gain over effect-size gating (k = 1) in the pooled n ≥ 2,000 stratum (test `h3_n2000plus`, interface 7.5);
`C44.gain_pts` is the better of split validation and fresh-seed replay at n = 200 (test `h3_n200`, interface 7.4).
The `g3` group re-derives both points from raw (its tokens `C43.gain`, `C44.gain`, class E).
- Value: 100 × the `g3` `values.json` number for `C43.gain` (resp. `C44.gain`), unrounded.
- If the key is absent from `values`, null, not finite, or listed in `g3`'s `not_computed`: not computed, with `g3`'s
  reason copied into the note.

### 4M. Truncated loops among the export inputs (`C85.export_trunc`; part `h285`)

Approved texts: `docs/g3-runbook.md:1021-1029` (R45: the export-based tests' reading without truncated loops is owed,
so the truncated loops of the export input runs are counted first); `docs/g3-interface.md` section 2.2 (the SCM and the
real evaluation); `docs/rederive/loops.md` 4.2 and 5.1 (`truncated`, from `loop.json`).
1. The export input runs: `runlist.json`'s `b6.input_runs`, then `real_eval.json`'s `input_runs`, in that order,
   repeats dropped **[from the original's code: the SCM run first, then the real one]**.
2. For each run, its lines in `DIR_L/loops.jsonl`. The run is complete when that count is above zero and equals
   `runs.jsonl`'s `loops_started` for the run; otherwise the token is not computed ("export input run incomplete in
   the loop reader's output"), never read as having no truncated loop.
3. A run has a truncated loop when any of its lines (started loops, done or not) has `truncated` yes **[from the
   original's code: among started loops]**.
4. Value: the runs with a truncated loop, in step 1's order, joined by a comma and a space. When there is no such
   run, the value is the lowercase four-letter word n-o-n-e (spelled here with hyphens so that the sheet holds no
   printed text; the program writes the four letters with no hyphens) **[from the original's code: its console
   line]**. A string.
- Notes: per run, the count of truncated lines (the loop ids go to `meta.json`).

### 4N. The G3 re-derivation's console (`C91.lines`, `C91.agree`; part `h285`)

Approved text: `docs/g3-interface.md` section 11 (`:828-867`): the re-derivation's fixed console lines, in order, and
its `report.json`. Record: `report.json` (3E, pinned). Require `format` = `bottomless-g3-rederive-report-v1` and
`run_id` = `g3-confirmatory`; else both tokens not computed.
- **`C91.lines`**: the number of entries in `lines` (int). The map holds one entry per console line, the final
  `all agree` line included **[from the original's code]**.
- **`C91.agree`**: `json.dumps` of the `all agree` entry (the lowercase JSON literal of that boolean), a string.
  Missing or not a boolean → not computed.
- Cross-checks:
  - the keys, in order, are: `same inputs as the runner`; the test names of interface section 7's `### 7.k` headings
    (the backticked name after the number), in order; `holm bootstrap`; `holm mixed`; the member names in the first
    column of section 8's table (the `mNN` before any space), in order; `bh`; `all agree`;
  - `all agree` equals the conjunction of every other entry, and equals `verdict`;
  - `interface_sha256` equals the sha256 of `docs/g3-interface.md`'s current bytes.

### 4O. The V′ flag's power at the MDD (`C07.flag_power`)

Approved text: `PREREG.md:736` and `:741-744` (freeze list row 38): the flag fires when |mean / SE| exceeds the
threshold (`:743`); the MDD is a multiple of SE for a two-sided 5% test at 80% power (`:744`); the record says how
often the flag catches an effect of the MDD's size.
1. z_a = Φ⁻¹(0.975), z_b = Φ⁻¹(0.80) (standard normal; `statistics.NormalDist`); m = z_a + z_b, unrounded **[from
   the original's code: the text prints m to two decimals, the code uses it unrounded]**.
2. t = the threshold on `PREREG.md:743`, regex `\|mean / SE\| > ([0-9.]+)`.
3. p = (1 − Φ(t − m)) + Φ(−t − m): the estimate is normal with mean m SE and unit SE, and the flag is two-sided
   **[from the original's code: both tails]**.
4. Value: 100·p rounded to the nearest integer (int) **[from the original's code: a percent format with no
   decimals]**.
5. Cross-checks: m rounded half up to two decimals equals `PREREG.md:744`'s `the MDD is ([0-9.]+) × SE`; steps 3-4
   with m replaced by that two-decimal figure give the same integer.

### 4P. C5's mismatch with luna in the G1 pilot (`C36.pilot_mismatch`)

Approved texts: `PREREG.md:636` (main session: C5's mismatch, stated from the calibration targets on the pilot cells at
n = 200); `docs/m1-harness-design.md:146` (the paired calibration pools each agent variant and each C5 variant over the
cells they share), `:509`, `:546` (`sd_dV`), §6.3 (`:631-641`); `docs/prereg-open-items.md:150-160` (the retune rule on
the median sd_dV/σ0); `docs/rederive/replay.md` 4N (the same paired table, defined for the replay).
Meaning: how many times larger the draft C5's edits' median sd_dV/σ0 was than luna's, in the G1 pilot at n = 200.
1. Loops (N100 loop reader): agent side, run `pilot-luna-20261010`, `proposer_label` `luna-flex`, `arm` `F1`,
   `n_val` 200, `done` yes; C5 side, run `pilot-controls-20261010`, `proposer_kind` `c5`, `arm` `F1`, `n_val` 200,
   `done` yes.
2. Cells (`instance_id`, `draw`): keep the loops in cells both sides have. Record per side the loops and cells, and
   whether the shared cells are exactly `pool-000`, `pool-003`, `pool-007`, `pool-029` × draws 0 and 1 (the pilot
   cells).
3. For each kept loop, read its raw `proposals.jsonl`. Its edits are the records with `a` > 0 and `status` `valid`,
   over the whole loop (no cut at K), null edits included **[from the original's code]**. Per edit
   e = `sd_dV` / the line's `sigma0_ll`; an edit with either null or not finite, or σ0 ≤ 0, is skipped and counted.
4. Pool each side's e values; med_agent and med_c5 are their medians (the mean of the two middle values for an even
   count, as `statistics.median` gives) **[from the original's code: numpy's median]**.
5. r = med_c5 / med_agent. Not computed if a side has no value or med_agent ≤ 0.
6. Value: S1(r) (int).
7. Cross-checks: on `PREREG.md:636`, regex `median sd_dV/σ0 of ([0-9.]+) against luna's ([0-9.]+)`; med_c5 rounded half
   up to the number of decimals of the first figure equals it, and med_agent likewise with the second; the nearest
   integer to r equals the value (do the two readings of "about" agree).

### 4Q. F0's share in H3 (`C58.share_pct`)

Named source: `PLAN.md` §4, H3's last bullet (`:98`, search), regex
`F0 \(no validation feedback\) reaches at least ([0-9]+)% of F1`. Value: the integer. Cross-checks: `PREREG.md:710`,
regex `for F0 minus ([0-9.]+) ×`, times 100 equals it; interface section 7.6, regex `tgain\(a\) . ([0-9.]+)·tgain\(b\)`
(the single `.` stands for the minus sign), times 100 equals it.

### 4R. The real-data loop sample (`C72.sample_share`)

Approved text: `PREREG.md:680` (main session: fresh-seed replay, training CV and Occam run on a fixed sample of whole
real-data loops, a fixed number of draws in each dataset × n, by a sha256 rank under its own seed string). Record:
`sample.json` (3C).
1. Per cell: D = `draws`, S = `sampled_draws`, each without repeats, S inside D; s_c = |S| / |D| (exact fraction).
2. Require: every s_c equal; the sum of |D| equals `grid_loops`; the sum of |S| equals `sampled_loops`; and
   `sampled_loops` / `grid_loops` equals s_c. Else not computed.
3. 100·s must be an integer k; the value is the string `<k>%`. Else not computed.
4. Cross-checks: the sha256 of `harness/configs/m3-real-greedy.json` is in `design_sha256`; `seed` equals the text
   between the backticks that follow "seed string " on `PREREG.md:680`.

### 4S. D6 read one-sided (`D6.p_one`)

Approved texts: D5's and D6's rules, fixed before any reply was read (`results/decisions.md:3029-3052`: a failure is a
failed proposal or an API-error unit; D6's "clear benefit" is significantly fewer failures for Haiku 5.5 than for the
best eligible open-weight candidate, by a paired exact McNemar test); `PREREG.md:1503-1504` (amendment 25: D6 is read
two-sided; the one-sided reading is disclosed). The best eligible open-weight candidate is `v10` (main session: the
D5 ranking, `results/decisions.md:3164`).
1. From `units.jsonl`, the units of `v12` and of `v10`, each keyed by `prompt`; a later line for the same (variant,
   prompt) replaces an earlier one **[from the original's code, `harness/diag.py:2509-2510`]**.
2. Shared prompts: those both variants have. A unit fails when its `status` is `failed` or `api_error`
   (`harness/diag.py:2413-2415`).
3. b = shared prompts where `v12` failed and `v10` did not; c = shared prompts where `v10` failed and `v12` did not.
4. p = P(X ≤ b) for X ~ Binomial(b + c, 1/2) = Σ_{i=0..b} C(b + c, i) / 2^(b + c), as an exact fraction (p = 1 when
   b + c = 0): the lower tail in D6's direction (Haiku fewer failures).
5. Value: P3(p), a string.
6. Cross-checks: min(1, 2·P(X ≤ min(b, c))) equals `harness.diag.mcnemar_exact(b, c)`; P3 of that two-sided p equals
   the figure after "two-sided, p = " on `PREREG.md:1503`; b < c (the one-sided direction is the observed one).

### 4T. The design review's prior (`PR.prior_k100_lo`, `PR.prior_k100_hi`)

Named source: `PLAN.md` §10, "Priors to calibrate against" (`:449-450`, search), regex
`null-ratchet simulation gives ([0-9.]+)-([0-9.]+) SU at K = 100`. Values: the two captured texts (strings), group 1
the lower end, group 2 the upper. Cross-check: `docs/premise-check.md:202`, regex `null-ratchet ([0-9.]+)-([0-9.]+) SU`,
gives the same two texts. The simulation itself is outside the repository (section 7).

### 4U. Admission criterion 3 at G1 (`S3.crit3_rate_min`, `S3.crit3_rate_max`, `S3.crit3_natural_fail`)

Approved text: the rule stated before any probe ran, `results/decisions.md:791-801`: per instance, the rate P(ΔT > δ)
over valid proposals with resolved labels, pooled over every n, draw and run of the primary proposer; "fail: the rate
is outside 10-90%"; "borderline: the interval crosses 10% or 90%"; "pass": inside, interval inside. The G1 readings
are those of the luna pilot run alone, summarised on its own (main session: `results/decisions.md:1431`, `:2023`).
1. Lines (N100 loop reader): run `pilot-luna-20261010`, `proposer_label` `luna-flex`, `arm` `F1`; every line of the
   run, the truncated loop included **[from the original's code]**. `meta.json` records how many lines are not done.
2. Per instance i: L_i = the sum of `quality.n_labelled`, I_i = the sum of `quality.n_improving` over its lines
   (`docs/rederive/loops.md` 4.12: valid attempts with a non-null label not marked unresolved; those whose label is
   yes). rate_i = I_i / L_i; an instance with L_i = 0 has no rate and is left out (counted).
3. **`S3.crit3_rate_min`** = the smallest rate_i; **`S3.crit3_rate_max`** = the largest (unrounded floats).
4. **`S3.crit3_natural_fail`** = the number of instances whose rate is outside 10-90%: 10·I_i < L_i or
   10·I_i > 9·L_i (integer arithmetic). A rate exactly at a bound is inside **[the sheet's reading]**. Under the
   text's most natural reading, "fail" wins whenever the rate is outside, whatever the interval, so no interval is
   needed for this count.
5. Cross-check: on `PREREG.md:303`, regex `rates from [0-9.]+ \((pool-[0-9]+)\) to [0-9.]+ \((pool-[0-9]+)\)`; the
   instances attaining the smallest and the largest rate are the two named (a tie is recorded as a "no").

### 4V. Optional rerun of the two oracle tests (`--rerun-oracle-tests`; no token)

Run `uv run pytest tests/test_oracle_admitted.py tests/test_oracle_full_joint.py -s -q -p no:cacheprovider` as a
subprocess from the repository root, with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`,
`VECLIB_MAXIMUM_THREADS` and `NUMEXPR_NUM_THREADS` set to 1, its output to `DIR/rerun/pytest_stdout.txt` (never the
console). Parse the same two line forms as 4E and 4F. Record the exit code and whether U1 of each rerun maximum equals
the token's value. It never changes a token: the transcript is the official input.

## 5. Tokens

Source files and locators (main session only): `docs/oracle-audit.md` (`C01.adv_err`, `C02.*`),
`docs/oracle-note.md` (`C01.cards`, `C01.dp_*`, `C03.resolution`, `S3.fulljoint_spread`, `S3.gibbs_bound`),
`results/decisions.md` (`C04.*`, `C05.*`, `C43.*`, `C44.*`, `C85.*`, `C91.*`), `PREREG.md` (the rest), each by an `md`
locator in `docs/rederive/tokens/texts.json`.

Classes. **E** and **T** as the plan fixes them. Four computed tokens (`C01.adv_err`, `C02.max_diff`, `C01.dp_obs`,
`S3.fulljoint_spread`) take T's rule, printed equality only: their values are far below one, and E's boundary
tolerance (10^-9 × max(1, |value|)) would then accept any second value. That is a stricter rule than E, never a wider
one (section 10, point 2). `S3.gibbs_bound` is E, but its printed text is not a plain number, so in effect only
printed equality can pass it.

| id | meaning | how computed | format | class | notes |
|---|---|---|---|---|---|
| `C01.adv_err` | the largest silent error of the audit's adversarial synthetic cards, as a power of ten ("up to about …") | 4C | raw | T | computed; N100 |
| `C02.max_diff` | the largest change of the final oracle's answers against the pre-review oracle, on rows from the admitted cards | 4B | raw | T | computed; N100 |
| `C02.rows_m` | rows drawn per path in the invariance check, in millions | 4B | fixed:2 | E | N100 |
| `C01.cards` | the number of admitted cards in `instances/` | 4D | int | E | N100 |
| `C01.dp_bound` | the \|ΔP\| bound the admitted-card test asserts against the reference oracle | 4E | raw | T | source `tests/test_oracle_admitted.py:60`; N100 |
| `C01.dp_obs` | the largest \|ΔP\| that test printed over the admitted cards, as a one-figure bound | 4E | raw | T | computed from the transcript; N100 |
| `C03.resolution` | the sampled-label checks' resolution in nats, as the audit's finding V3 states it | 4G | raw | T | source `analysis/oracle_audit/README.md:499`; N100 |
| `S3.fulljoint_spread` | the largest spread of (full joint − blanket) over z the full-joint test printed, as a one-figure bound | 4F | raw | T | computed from the transcript; N100 |
| `S3.gibbs_bound` | the clip's largest per-row gain over the oracle on a binary task, ε²/4 | 4H | raw | E | TP notation; N100 |
| `C04.n` | instances in the spot check | 4I | int | E | N100 |
| `C04.pass` | instances whose spot-check status is `pass` | 4I | int | E | N100 |
| `C05.image` | the G0 red-team image's digest, short form | 4J | raw | T | source `meta.json` `image_id`; N100 |
| `C05.passed` | probes of the G0 red-team run that passed | 4J | int | E | N100 |
| `C05.probes` | probes the G0 red-team run ran | 4J | int | E | N100 |
| `C43.claim_pts` | H3's bound at n ≥ 2k: no gate beats k = 1 by more than this many points of FPR | 4K | int | T | source `PREREG.md:101`; N100 |
| `C43.gain_pts` | the best gate's FPR gain over k = 1 at n ≥ 2,000, in percentage points | 4L | signed:1 | E | from `g3`'s `C43.gain`; 285H |
| `C44.claim_pts` | H3's bound at n = 200: the better of split validation and fresh-seed replay beats k = 1 by at least this many points | 4K | int | T | source `PREREG.md:102`; N100 |
| `C44.gain_pts` | that gate's FPR gain over k = 1 at n = 200, in percentage points | 4L | fixed:1 | E | from `g3`'s `C44.gain`; 285H |
| `C85.export_trunc` | the export input runs that hold a truncated loop, or the empty-list word | 4M | raw | E | 285H |
| `C91.agree` | the G3 re-derivation's final console line, `all agree` | 4N | raw | E | lowercase JSON literal; 285H |
| `C91.lines` | the number of console lines of the G3 re-derivation | 4N | int | E | 285H |
| `C07.flag_power` | how often, in percent, the V′ flag catches an effect of the MDD's size | 4O | int | E | closed form; N100 |
| `C36.pilot_mismatch` | the draft C5's median sd_dV/σ0 over luna's, G1 pilot, n = 200, to one significant figure | 4P | int | E | raw pilot records; N100 |
| `C58.share_pct` | H3's F0 statement: the share of F1's gain in T that F0 must reach, in percent | 4Q | int | T | source `PLAN.md:98`; N100 |
| `C72.sample_share` | the real-data replays' loop sample as a share of the real F1 greedy loops, with a percent sign | 4R | raw | E | N100 |
| `D6.p_one` | D6's paired exact McNemar test (Haiku 5.5 against GLM-5.3 at low) read one-sided | 4S | raw | E | three decimals; N100 |
| `PR.prior_k100_hi` | the design review's null-ratchet prior at K = 100, upper end, in SU | 4T | raw | T | source `PLAN.md:450`; N100 |
| `PR.prior_k100_lo` | the same prior, lower end | 4T | raw | T | source `PLAN.md:450`; N100 |
| `S3.crit3_natural_fail` | instances that fail admission criterion 3 at G1 under the pre-stated text's most natural reading | 4U | int | E | N100 |
| `S3.crit3_rate_max` | the highest per-instance P(ΔT > δ) at G1 | 4U | fixed:3 | E | N100 |
| `S3.crit3_rate_min` | the lowest per-instance P(ΔT > δ) at G1 | 4U | fixed:3 | E | N100 |

## 6. Resampling and seeds

None. No token is of class B or S: every value is a count, a maximum, a ratio of medians, a closed form or a text.
There is no bootstrap, no B and no seed; `values.json` carries no `seed_scheme` and no `se`.

## 7. Not redone

| Step | Why not | Stored output that stands in |
|---|---|---|
| The invariance run of four oracle versions on public-key rows | it re-runs the pre-review oracle code, which is the original's audit code | `results_20k.jsonl`, `results_100k.jsonl` (4B) |
| The adversarial verifier's constructions | the original's audit scripts | `out_summary_repro.txt` (4C) |
| The oracle tests' printed observations | the tests are the original's code; the transcript is the record | `pytest_s_out.txt` (4E, 4F); 4V can rerun them as a cross-check only |
| The audit's power checks | the original's audit scripts | `power_pool-009.json`, `v3_power_pool-000.json` (cross-checks of 4G) |
| The spot check's scoring of two private input sets | oracle scoring on private rows, with the master seed for set 2 | `meta.json`'s statuses (4I). The held `values.json` on the 285H is not read (section 10, point 5) |
| The G0 red-team probes | they run the sandbox (Docker image) | `report.json`, `meta.json` (4J) |
| D6's diagnostic calls and evaluations | paid calls and sandbox runs | the committed `units.jsonl`, operational fields only (4S) |
| The G1 pilot loops | paid calls, sandbox and oracle scoring | the raw `proposals.jsonl` (`sd_dV`), the loop reader's lines (labels, σ0) (4P, 4U) |
| Drawing the real-data loop sample | its rank rule is code under `gates/` | `sample.json` (4R) |
| The G3 run and its blind re-derivation | already run on the 285H at the G3 gate | `report.json` (4N); the `g3` group's own re-derived points (4L) |
| The design review's null-ratchet simulation | outside the repository | `PLAN.md:450` (4T) |
| Fixing the bounds and constants of H3, the test's tolerance and the audit's wording | approved texts | `PREREG.md:101-102`, `PLAN.md:98`, `tests/test_oracle_admitted.py:60`, the audit README's V3 (4K, 4Q, 4E, 4G) |

## 8. The program's contract

- **Module:** `analysis/rederive/texts.py`.
- **Command:** `uv run python -m analysis.rederive.texts --out DIR [--part n100|h285|all] [--repo-root .]
  [--raw-root results/raw] [--loops-out DIR_L] [--g3-out DIR_G]
  [--g3-report results/raw/g3-rederive/g3-confirmatory/report.json] [--rerun-oracle-tests] [--self-test]`.
  The run refuses if DIR already holds an output named below. In the plan's layout DIR is
  `results/rederive/<run_id>/texts/` (one run id per machine). Run time: seconds (about a minute more with 4V).
- **Parts.** `n100`: every token whose notes say N100 (section 5). `h285`: `C43.gain_pts`, `C44.gain_pts`,
  `C85.export_trunc`, `C91.lines`, `C91.agree`. `all`: both, with every input present. A part's `values.json` lists
  **only that part's tokens**, each exactly once in `values` or `not_computed`; the other part's tokens are absent
  from it, so that the comparator, given both parts' folders, sees each token once.
- **Outputs:**
  - `DIR/values.json`: `{"unit": "texts", "part": "<part>", "values": {<token id>: <value>}, "notes": {<token id>:
    <text>}, "not_computed": {<token id>: <reason>}}`, values typed by 4A.5. Notes: for a T token its source as
    `path:line`; any cross-check that gave "no" on that token's inputs; for 4L the `g3` reason when not computed.
  - `DIR/meta.json`: `unit` `"texts"`; `part`; the command; the git commit and dirty flag (tracked files); start and
    end UTC; CPU seconds; Python version and platform; every input read with path, sha256, pin expected, pin match;
    per 4A.1 read the line used; the counts the definitions say to record; every cross-check by name with yes, no or
    "not run"; for 4V the exit code; the sha256 of each output file.
  - `DIR/rerun/pytest_stdout.txt` only with `--rerun-oracle-tests`.
- **Exit codes:** 0 when every token of the part is in `values`; 2 when any is in `not_computed` (one stderr line
  `not computed: <token id> <reason class>`, no value); 3 on any other error, printing only the exception's type.
- **`--self-test`** (never official): builds synthetic inputs in a temporary folder and checks each parser and rule:
  the two invariance files (a duplicate record, unequal path sums); a repro text with silent and loud lines; a
  transcript with both line forms, a missing card and a mantissa that rounds up across a decade; a test file with zero
  and two assertion lines; the rounding forms F2, U1, N1, DEC, S1, P3, TP on boundary cases (exact halves, mantissas
  of exactly one, a ceiling to ten); spot-check and red-team records with a repeated id and a non-probe entry; units
  with a repeated (variant, prompt) and an `api_error` unit; a sample with unequal shares; loop lines with an
  instance whose rate is exactly at 10%, one with no labelled attempt, and an incomplete run; a `report.json` whose
  `all agree` disagrees with the other lines; a `g3` `values.json` with a token in `not_computed`; a text whose pin
  differs, found once and twice by search. It prints pass or fail per case.
- **Console:** only counts (tokens computed and not computed, inputs read, pins matched, cross-checks passed and
  failed with their names), paths and sha256s. Never a value, a captured text, a rate, a count from a record or a
  loop id.
- **Single-threaded.** Standard library only (`json`, `re`, `decimal`, `fractions`, `math`, `statistics`,
  `hashlib`, `subprocess` for git and 4V, `pathlib`, `tempfile`), plus `bottomless.risk` (`CLIP_EPS`) and
  `harness.diag` (`mcnemar_exact`, for a cross-check only). Nothing from `analysis/` outside `analysis/rederive/`;
  nothing imported from `tests/`.
- **Reads** raw records, the audit's record files, the test file and the token-bearing lines of section 3B only
  through code.
- **Files written** with LF line endings (`newline=""` or bytes).

## 9. Off limits for the writer

The writer may read: this sheet; `PLAN.md` and `PREREG.md` except the lines closed below; `docs/` except the files and
lines closed below; `docs/g3-interface.md` (section 6 and everything else in it); `docs/rederive/loops.md` and
`docs/rederive/g3.md` (output formats); `harness/`, `bottomless/`, `instances/`, `harness/configs/`; and these lines of
`results/decisions.md`: `:787-801` (criterion 3's rule), `:3029-3052` (D5 and D6), `:12042-12129` (the plan).

The writer may not open, as files or by import:
- **The token lines and the texts that print this group's values:** `docs/oracle-note.md` and
  `docs/oracle-audit.md` (whole files); `PREREG.md:100-104`, `:300-306`, `:630-640`, `:680`, `:710`, `:741-748`,
  `:780-785`, `:1494-1508`; `PLAN.md:94-99`, `:449-451`; `docs/prereg-freeze-list.md` (whole file);
  `docs/premise-check.md:202`; every other line of `results/decisions.md`.
- **`analysis/`** except `analysis/rederive/`, in particular every file under `analysis/oracle_audit/` (its scripts and
  outputs; the program reads the record files of 3B and 3C by code only), `analysis/loop_summary.py`,
  `analysis/vprime_placebo.py`, `analysis/m4_sensitivity.py`, `analysis/g3_rederive.py`, `analysis/spotcheck.py`,
  `analysis/paper_numbers.py` and `analysis/paper_numbers_spec/`.
- `gates/`, `controls/` (in particular `controls/c5_calibrate.py`), `anchor/`, `real/`.
- **`tests/`**, all of it: `tests/test_oracle_admitted.py` is read by the program's code only (3B) and, with 4V, run;
  `tests/test_oracle_full_joint.py` only run by 4V. `tests/reference_replay.py` is not used by this unit.
- **Result folders:** `results/c5-calibration/`, `results/loops/` (every committed summary, `loops.jsonl` and replay
  file), `results/diag/` (the program reads `diag-20261021b/units.jsonl` by code), `results/spotcheck/`,
  `results/redteam/`, `results/loop-sample/`, `results/g3/`, `results/g3-runlist/`, `results/m4-sensitivity/`, and
  every other result folder; the program reads the files of 3C by code only.
- `results/raw/` (by code only), `results/paper-numbers/`, `drafts/`.
- The outputs of other groups under `results/rederive/`, except that the program reads, by code only, the loop
  reader's `loops.jsonl` and `runs.jsonl` and the `g3` group's `values.json`.

## 10. Open points (for the main session)

1. **Blindness is partial by construction.** The plan lets every writer read `PREREG.md`, `PLAN.md` and `docs/`, and
   for this group those files print the tokens' values. Section 9 closes the lines concerned, but the checks of this
   group rest on the program reading upstream sources, not on the writer's ignorance of the figures.
2. **T's rule for four computed tokens.** `C01.adv_err`, `C02.max_diff`, `C01.dp_obs` and `S3.fulljoint_spread` are
   computed, yet section 5 gives them T's rule (printed equality), because E's boundary tolerance is absolute for
   values below one and would accept any second value at their scale. Please confirm when building `classes.json`.
3. **Readings chosen by the sheet agent.** The hand-written lines round their records without saying how. The sheet
   reads "observed ≤ …" as rounding up to one significant figure (U1), "about …" as a bare power of ten (DEC) in the
   oracle texts, "about N times" as one significant figure (S1), and D6's one-sided p at three decimals (P3). The
   agent chose these after reading the lines. The program records, as cross-checks, whether the alternative readings
   (nearest rounding for U1 and S1) give the same text. `C07.flag_power`'s rounding and its unrounded multiplier come
   from the original's code instead.
4. **The program reads files inside `analysis/oracle_audit/` and `tests/`** (records, a transcript, one assertion
   line), by code only. The plan closes those folders to the writer, not to its program's reads of records. Please
   confirm this is acceptable; otherwise 4B-4G become "not computed" with that reason.
5. **The spot check's held values.** `C04.*` recount the committed statuses. The 285H holds
   `results/raw/spotcheck/m2-spotcheck/values.json` (sha256 `9aba964ab9805a627c85eafca700cf8076c04ad974d7e9cf074d2e9bbd15af12`,
   recorded in the committed `meta.json` as `values_sha256`), whose units carry `T1`, `SE1`, `T2`, `SE2` and
   `set1_equal`. A 285H addition could recompute each program's |T2 − T1| ≤ k·√(SE1² + SE2²) from them. The decisions
   log says no committed script reads those held values yet (`results/decisions.md:10933`), so reading them is the
   main session's call.
6. **The split.** The `h285` part waits for the 285H loop reader (its comparison passed) and the `g3` program. A miss
   in `g3`'s `C43.gain` or `C44.gain` carries over to `C43.gain_pts` or `C44.gain_pts`.
7. **The transcript's code state.** `pytest_s_out.txt` was recovered from the round-1 review verifier's session
   (oracle at the round-1 commit), not from a run of the final oracle; the round 2-b invariance records show round 3
   bit-identical to round 1 on their rows. 4V reruns the two tests on the current code as a cross-check. Should the
   official run enable it? It adds about a minute of single-threaded CPU.
8. **`C01.adv_err` reads one file.** It takes the verifier's own reproduction of its failures. Other adversarial
   outputs in that folder (sweeps, per-row scans) are not scanned. If the main session wants every silent error the
   audit recorded, the source list needs widening.
9. **Two printed words spelled indirectly.** `C85.export_trunc`'s empty-list word is spelled with hyphens in 4M, and
   `C91.agree`'s value is described as `json.dumps` of a boolean, so that the sheet passes the leak scan. Both are
   output formats, not results.
10. **Criterion 3's boundary.** The pre-stated rule does not say whether a rate exactly at 10% or 90% is outside. The
    sheet reads it as inside (4U). The G1 record's own count reflects one reading of it (main session:
    `results/decisions.md:2041`, `:2065`); please confirm the two agree.
11. **The decisions log stays private.** `results/decisions.md:11906` (main session) says the values the spec reads
    from the decisions log need another committed public source before release. This sheet's upstream sources (the
    spot check's `meta.json`, the red-team `report.json`, `PREREG.md:101-102`, the `g3` points, the 285H
    `report.json`, the loop records) could serve for `C04`, `C05`, `C43`, `C44`, `C85` and `C91`.
12. **A later red-team run.** The paper's `C05` figures are the G0 run's (`redteam-20261004`). A later run on the
    final M0 code ran more probes (`results/redteam/redteam-20261004c/`; main session: `results/decisions.md:520`).
    Which run the paper should cite is a wording point, not a re-derivation miss.
