# Oracle audit evidence

This folder holds the scripts and outputs behind the four-lens audit of the exact oracle (`bottomless/oracle.py`, explained in `docs/oracle-note.md`), run on 2026-10-02/03. Each lens had one auditor; a separate verifier then re-checked every finding with its own scripts.

| Folder | Lens | Question |
|---|---|---|
| `derivation/` | Derivation | Is p(z_y given x) derived correctly from the SCM, and does the code compute it? |
| `families/` | Family exactness conditions | Do the six generator families, and the 12 admitted cards, meet the conditions in oracle-note section 2? |
| `numerics/` | Numerics and error control | Can the quadrature be wrong without the error estimate noticing? |
| `evidence/` | Verification evidence | Does the committed evidence support "T is exact up to Monte Carlo over x"? |
| `verify/<lens>/` | Verifier for that lens | Re-checks of each finding, written separately from the auditor's scripts |
| `hardening/round1/` | Hardening round 1 | Did the round-1 fixes work, and what gaps remain? See "Hardening round 1" below |
| `hardening/round2/` | Hardening round 2 | Did the round-2 and round 2-b fixes work, and what gaps remain? See "Hardening round 2" below |

Every finding's ID, claim, script, command, output and verdict is listed below. The verdicts come from the workflow journal of the audit (one `result` record per auditor and verifier).

## Code state

- The auditors read `oracle.py`, `components.py`, `scm.py`, `risk.py`, `admission.py`, `generator.py`, `families/`, `instances/`, `tests/reference_oracle.py`, `tests/helpers.py` and `tests/test_oracle_independent.py` at commit 5beb164. None of these files changed between 5beb164 and b3782e1, the commit this package was built on (`git diff --stat 5beb164 b3782e1 -- <those paths>` is empty).
- The scripts import `bottomless/` and parts of `tests/` (`reference_oracle.py`, `helpers.py`, `test_oracle_independent.py`). Once the fixes for N1 to N6 land, the repro scripts for N1, N2, N3, N5 and N6 should stop showing the failure; that is the expected effect of a fix. To reproduce the recorded outputs exactly, check out b3782e1 (or any commit from 5beb164 on) first.

## How to run

Run everything from the repo root in bash (Git Bash on Windows), single-threaded:

```bash
A=analysis/oracle_audit
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
```

- The scripts expect the repo root as the working directory. They read `instances/*.json`, and some put `tests/` on `sys.path`.
- Some scripts write their JSON next to themselves (`os.path.dirname(__file__)`). Others take an output path as an argument; the logs were captured with `tee` or `>`. A rerun overwrites the committed output, so `git diff` shows whether it reproduced.
- Timings and the `seconds` fields depend on machine load. Every other number is deterministic given the code state: all streams come from `bottomless.seeds.rng(PUBLIC_TEST_KEY, ...)`, or from `np.random.default_rng(<small int>)` for row selection.
- Approximate runtimes are given where the logs record them. Keep runs under about 10 minutes, or split them; `check2_probs.py` and `check3_labels.py` accept `CARDS=<glob>` for this.

## Secrets check

I read every copied file:

- No script reads `private/master_seed`, calls `load_master_key`, or opens `.env`. A search for `master_seed`, `load_master_key`, `private/`, `.env`, `api_key`, token names and 64-hex strings across the folder finds nothing.
- Every key-derived stream uses `PUBLIC_TEST_KEY`. Instances come from the public cards in `instances/*.json` or from `make_instance(PUBLIC_TEST_KEY, ...)` (family scans only).
- No script used the master key, so nothing was withheld for that reason.
- Some recorded logs contain tracebacks or warnings with the auditor machine's absolute paths (for example `check3_labels_a.log`, `numerics/ref_*_out.txt`, `verify/numerics/n5_fpe_out.txt`). They are left verbatim as recorded evidence and contain no secrets.

## What changed while packaging

The scripts are the auditors' final versions, copied unchanged except for the following:

1. **Absolute paths replaced with script-relative ones; computations unchanged.**
   - `numerics/common.py` and `verify/numerics/vcommon.py`: `REPO` is now the repo root, computed from `__file__`.
   - `verify/families/{brute,cards,diag,f5,overflow,overflow_all,pit_retry,slopes,struct009,varying}.py`: `ROOT = Path(__file__).resolve().parents[4]`.
   - `verify/families/regime05.py`: the `tests/` path is computed the same way.
   - `verify/families/famscan.py` and `numerics/t_timing.py`: these had put the auditor's scratchpad folder on `sys.path`. They now use their own folder.
2. **`families/pit.py`.** The auditor's `sys.exit(0)` line, added after the first run to skip the noise section on reruns, now applies only without `--noise`. With `--noise` the script runs the section as in the auditor's first run.
3. **`numerics/t_timing.py`.** Takes an optional row count (default 2000, as in the final run; the first run used 20000). The print label now says `prod <N> rows`.
4. **Two new files that transcribe inline `python -c` commands the auditors ran.** Both reproduce the recorded output exactly.
   - `numerics/window_tail_bound.py`: the analytic truncation bound, plus the Markov line quoted in the finding.
   - `derivation/label_boundary.py`: the label at t - ulp, t and t + ulp.
5. **Recovered stdout.** Some scripts only printed to the terminal. Their output was copied from the auditors' session transcripts into the files below; each starts with two `#` lines that name the source and the command.
   - `families/{pit_out,pit_noise_out_partial,tail_overflow_out,calib_out,slopes_out,warps_out}.txt`
   - `numerics/{t_timing_out,t_timing_out_first_run_20k,kink_rows_out,kink_row42_out,ref_overflow_out,ref_valueerror_out,fpe_diag_out,window_tail_bound_out}.txt`
   - `derivation/label_boundary_out.txt`
   - `evidence/cards_summary_out.txt`
   - `verify/families/{cards_out,struct009_out,slopes_out}.txt`

The auditors also edited some scripts between runs. The packaged versions are the final ones, which produced the final logs:

- `check5_power.py` residual chunk 500k to 250k rows;
- the brentq `rtol` changed from 4e-16 to 1e-15 in `families/brute.py`, `numerics/common.py`, `check2_probs.py` and `verify/derivation/v1b_quad_rows.py`;
- the `CARDS` variable in `check2_probs.py`;
- the arguments of `synthetic_narrow_peak.py`;
- `e2e_check.py`'s warning filter.

### Skipped files

| File(s) | Size | Reason |
|---|---|---|
| `families/diag_pool-*.npz` (12 files) | 5.3 to 8.8 MB each, about 85 MB in total | Binary dumps from `oracle_diag.py`. No other script reads them, and `*.npz` is gitignored. |
| `evidence/e2e_pool-003.done` | 16 B | Completion marker ("pool-003 exit=0") |

Everything else was copied. `numerics/results/*.json` (12 files, 0.33 to 0.56 MB each, 5.4 MB in total) are the per-row outputs of `audit_card.py`. `summarize.py`, `modes_summary.py`, `err_honesty.py`, `kink_rows.py`, `kink_row42.py` and `ref_valueerror.py` read them. They can be regenerated in about 30 minutes in total.

---

## Derivation lens

**Summary.** The auditor found no defect that could make T wrong. The production unnormalised log posterior equals the full joint log density (all nodes plus warp Jacobians) up to a constant in z_y. Independent integration of that joint matches `Oracle.class_probs` to 1.3e-15.

### Commands

```bash
uv run python $A/derivation/check1_joint.py | tee $A/derivation/check1_joint.log          # + check1_joint.json
uv run python $A/derivation/check2_probs.py | tee $A/derivation/check2_probs.log          # + check2_probs.json; ~11 min (split with CARDS=...)
CARDS="instances/pool-00[0-4].json"        TAG=a uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_a.log      # ~2 min
CARDS="instances/pool-0[0-3][6-9]*.json"   TAG=b uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_b.log      # ~5.5 min
CARDS="instances/pool-0[13][035].json"     TAG=c uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_c.log      # ~3 min
CARDS="instances/pool-00[0-3].json"   TAG=rep1 SEEDTAG=-rep N=200000 uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_rep1.log
CARDS="instances/pool-00[4-7].json"   TAG=rep2 SEEDTAG=-rep N=200000 uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_rep2.log
CARDS="instances/pool-0[01][089].json" TAG=rep3 SEEDTAG=-rep N=200000 uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_rep3.log
CARDS="instances/pool-0[123][359].json" TAG=rep4 SEEDTAG=-rep N=200000 uv run python $A/derivation/check3_labels.py | tee $A/derivation/check3_labels_rep4.log
uv run python $A/derivation/summarise3.py      | tee $A/derivation/summarise3.log          # combines check3_labels_*.json
uv run python $A/derivation/check4_risk_warps.py | tee $A/derivation/check4_risk_warps.log
uv run python $A/derivation/check5_power.py    | tee $A/derivation/check5_power.log        # + check5_power.json; ~4 min
uv run python $A/derivation/check5b_pool007.py | tee $A/derivation/check5b_pool007.log
uv run python $A/derivation/check6_clip_gibbs.py | tee $A/derivation/check6_clip_gibbs.log
uv run python $A/derivation/check7_varying.py  | tee $A/derivation/check7_varying.log
uv run python $A/derivation/label_boundary.py
```

Each `check3_labels.py` run writes `check3_labels_<TAG>.json`. The globs pick the 12 admitted ids; `rep3` repeats pool-000 with the same seed and gives the same result. `indep.py` is the auditor's own card parser (mechanisms, scipy densities, warp inverses and Jacobians), which the other scripts import.

Verifier:

```bash
uv run python $A/verify/derivation/v1_joint.py      | tee $A/verify/derivation/v1_joint.log       # + v1_joint.json; ~2.5 min
uv run python $A/verify/derivation/v1b_quad_rows.py | tee $A/verify/derivation/v1b_quad_rows.log
uv run python $A/verify/derivation/v2_clip.py       | tee $A/verify/derivation/v2_clip.log        # uses mpshim.py (decimal stand-in for mpmath)
uv run python $A/verify/derivation/v2b_upperclip.py | tee $A/verify/derivation/v2b_upperclip.log
TAG=v3 N=100000 uv run python $A/verify/derivation/v3_labels.py | tee $A/verify/derivation/v3_labels_v3.log   # + v3_labels_v3.json; ~5 min
CARDS=instances/pool-004.json TAG=rerun004 SEEDTAG= N=100000 uv run python $A/verify/derivation/check3_labels_copy.py | cut -c1-400 | tee $A/verify/derivation/check3_rerun_pool004.log   # + check3_labels_rerun004.json
uv run python $A/verify/derivation/v3b_pool004_closed.py | tee $A/verify/derivation/v3b_pool004_closed.log
uv run python $A/verify/derivation/v4_sharp.py      | tee $A/verify/derivation/v4_sharp.log       # + v4_sharp.json
```

`check3_labels_copy.py` is a byte-identical copy of `derivation/check3_labels.py`. The verifier reran it on the primary seed. `v1_helpers.py` holds the verifier's full-joint helpers, which `v1b_quad_rows.py` imports.

### Findings

**DER-1 (minor).** The test suite never checks the Markov-blanket step (oracle-note section 2) against the full joint density. The maths is right; the test is missing.
- Script: `derivation/check1_joint.py` (with `indep.py`).
- Command: `uv run python $A/derivation/check1_joint.py | tee $A/derivation/check1_joint.log`.
- Output: `derivation/check1_joint.log` and `.json`. The spread of (full joint minus `_LogPost`) is at most 1.28e-13 absolute. The negative controls move by 0.9 to 22 nats.
- Verifier: **confirmed, minor**.
  - `verify/derivation/v1_joint.py` gives `v1_joint.log`/`.json`: spread at most 1.14e-13; child sets match; scipy quad on the full joint matches `class_probs` to at most 6.7e-16.
  - `v1b_quad_rows.py` gives `v1b_quad_rows.log`: at most 4.0e-16 on the 4 Laplace cards with exact kink roots.

**DER-2 (note).** The clipped log-loss means F = P is not the exact minimiser, so the claim that no submission can beat Bayes holds only up to a tiny amount per row.
- Script: `derivation/check6_clip_gibbs.py`.
- Command: `uv run python $A/derivation/check6_clip_gibbs.py | tee $A/derivation/check6_clip_gibbs.log`.
- Output: `derivation/check6_clip_gibbs.log`. The gain is 2.49999688e-13 at P1 = 5e-7; the float64 gain is 2.5004e-13. With the row-sum tolerance it is up to 9.97e-10.
- Verifier: **confirmed, note, with a correction**.
  - The ~1e-9 tolerance case does not apply to binary tasks. `clip_renorm` also clips F at 1, so for binary cards the bound is eps^2/4 = 2.5e-13 per row; ~1e-9 needs K >= 3.
  - `verify/derivation/v2_clip.py` gives `v2_clip.log`: gains per P2; on the admitted cards the largest mean gain is 2.9e-15 to 9.1e-15 per card.
  - `v2b_upperclip.py` gives `v2b_upperclip.log`: `clip_renorm([[1.000999, 0]])` equals `clip_renorm([[1, 0]])`; the K = 3 gain is 9.98e-10.

**DER-3 (note).** A borderline calibration statistic in the first label sample did not replicate: combined error z = -3.12 at 100k rows per card. A |z| near 3 should be confirmed on a fresh seed before acting on it.
- Scripts: `check3_labels.py` (7 runs), `summarise3.py`, `check5_power.py`, `check5b_pool007.py`.
- Commands: see the block above.
- Output: `summarise3.log`, `check3_labels_*.log`/`.json`, `check5_power.log`/`.json`, `check5b_pool007.log`.
  - Primary sample error z -3.12; replicate sample z -0.65.
  - pool-004 closed form on 4M rows: residual mean z = 0.001.
  - pool-007 node 16: +0.81 at 4M rows.
- Verifier: **confirmed, note**.
  - The rerun on the primary seed reproduces pit_mean_z = -3.0606 and KS p = 0.0028 (`verify/derivation/check3_rerun_pool004.log`, `check3_labels_rerun004.json`).
  - A third fresh sample (`v3_labels.py`, giving `v3_labels_v3.log`/`.json`) has Stouffer err_z +0.15, ll_z -0.25, pit_z +1.36, calib_z -0.00.
  - `v3b_pool004_closed.py` (giving `v3b_pool004_closed.log`): mean z -0.010, var 1.00121, KS p 0.833 on 4M rows; closed form vs `Oracle.moments` 2.5e-15.

**DER-4 (note).** The note overstates the sharpness floor. It is a pilot-sample estimate, made at generation only and never re-checked when a card loads.
- Script: `derivation/check2_probs.py` (smallest posterior sd, oracle error).
- Command: `uv run python $A/derivation/check2_probs.py | tee $A/derivation/check2_probs.log`.
- Output: `derivation/check2_probs.log` and `.json`. The minimum posterior sd per card is 0.195 (pool-007) to 0.383. The oracle error is at most 2.1e-15.
- Verifier: **confirmed, note**.
  - `verify/derivation/v4_sharp.py` gives `v4_sharp.log`/`.json`: floor ratios 0.478 to 2.51 on 200k fresh rows; the minimum posterior sd is 0.197 to 0.383.
  - pool-035 child 24 is unbounded in principle; its ratio on the sampled rows is 0.72 to 0.79.

### Passed checks

| Check (one line) | Script | Output | Verifier |
|---|---|---|---|
| Full joint minus `_LogPost` is constant in z_y on all 12 cards (at most 1.28e-13) | `check1_joint.py` | `check1_joint.log`/`.json` | Reproduced by `verify/derivation/v1_joint.py` (DER-1) |
| The set of factors that depend on z_y equals `inst.children(target)` | `check1_joint.py` (`children_match`) | `check1_joint.json` | Reproduced by `v1_joint.py` (`children_match`) |
| `Mechanism.varying` equals direct evaluation for every kind and pair case (at most 8.9e-15) | `check7_varying.py` | `check7_varying.log` | Not re-run. On the admitted children, `verify/families/varying.py` agrees (F4) |
| Warp inverses, domains and boundaries; the oracle raises on non-finite inputs | `check1_joint.py`, `check4_risk_warps.py` | `check1_joint.json`, `check4_risk_warps.log` | Not re-run by a verifier |
| Features equal the warped latents exactly; 0 label mismatches out of 2.4M; label(t) = 0, label(t + ulp) = 1 | `check1_joint.py`, `label_boundary.py` | `check1_joint.json`, `label_boundary_out.txt` | Not re-run by a verifier |
| `sample()` noise matches the card's families and sds (241 node tests) | `check5_power.py`, `check5b_pool007.py` | `check5_power.log`/`.json`, `check5b_pool007.log` | Related: `verify/families/f5.py` checks sampler vs logpdf (F5) |
| Independent integration of the full joint vs `class_probs`: at most 1.33e-15 over 1200 rows | `check2_probs.py` | `check2_probs.log`/`.json` | Reproduced end to end by `v1_joint.py` (quad, at most 6.7e-16) |
| pool-004 closed-form posterior: mean and variance match to 1.8e-15; residual on 4M rows has z = 0.001 | `check5_power.py` | `check5_power.log`/`.json` | Reproduced by `v3b_pool004_closed.py` |
| `risk.py` exact formulas are the label expectations of the sampled ones (at most 6.7e-16) | `check4_risk_warps.py` | `check4_risk_warps.log` | Not re-run by a verifier |
| Labels from `sample()` follow the oracle's P: PIT, calibration and V - T z across two samples | `check3_labels.py`, `summarise3.py` | `check3_labels_*.log`/`.json`, `summarise3.log` | Third sample in `v3_labels.py` (DER-3) |

---

## Families lens

**Summary.** No critical or major defect. On all 12 admitted cards, an independent brute-force posterior matches the oracle to at most 3.7e-15. Every condition in oracle-note section 2 holds in every family module.

### Commands

```bash
uv run python $A/families/summarise_cards.py $A/families/cards_summary.json
uv run python $A/families/slopes.py 1000000 $A/families/slopes.json | tee $A/families/slopes_out.txt     # ~2 min
uv run python $A/families/warps.py 1000000 $A/families/warps.json   | tee $A/families/warps_out.txt
uv run python $A/families/oracle_diag.py 20000 <dir>    # writes <dir>/oracle_diag.json (kept here) and 12 diag_<id>.npz (not kept)
uv run python $A/families/calib.py pool-004,pool-008,pool-009 100000 4 | tee $A/families/calib_out.txt
uv run python $A/families/brute.py pool-003 200000 10 $A/families/brute_test.json
uv run python $A/families/brute.py pool-000,pool-002,pool-003,pool-004,pool-006,pool-007,pool-008,pool-009,pool-010,pool-013,pool-029,pool-035 1000000 30 $A/families/brute_all.json
uv run python $A/families/tail_overflow.py 20000 | tee $A/families/tail_overflow_out.txt
uv run python $A/families/pit.py 40000 | tee $A/families/pit_out.txt
uv run python $A/families/pit.py 40000 --noise        # PIT, then the noise section (see pit_noise_out_partial.txt)
for f in regime additive skew_interact warp_interact heterogeneous interactions; do
  uv run python $A/families/family_scan.py $f 10 200000 > $A/families/scan_$f.txt 2>&1   # 1 to 10 min per family
done
```

If `<dir>` is `$A/families`, the `.npz` files land there but are gitignored.

Verifier:

```bash
uv run python $A/verify/families/cards.py | tee $A/verify/families/cards_out.txt
uv run python $A/verify/families/struct009.py pool-009 && uv run python $A/verify/families/struct009.py pool-035   # struct009_out.txt
uv run python $A/verify/families/brute.py pool-013 300 5 $A/verify/families/brute_test.json
uv run python $A/verify/families/brute.py all 2000 40 $A/verify/families/brute_all.json > $A/verify/families/brute_all.log 2>&1
uv run python $A/verify/families/slopes.py 1000000 $A/verify/families/slopes.json | tee $A/verify/families/slopes_out.txt   # ~1 min
uv run python $A/verify/families/diag.py 20000 $A/verify/families/diag.json > $A/verify/families/diag.log 2>&1
uv run python $A/verify/families/overflow.py pool-009 1 20000 | tee $A/verify/families/overflow_009.log
uv run python $A/verify/families/overflow_all.py 4000 | tee $A/verify/families/overflow_all.log
uv run python $A/verify/families/varying.py | tee $A/verify/families/varying.log
uv run python $A/verify/families/famscan.py 4 > $A/verify/families/famscan.log 2>&1
uv run python $A/verify/families/f5.py | tee $A/verify/families/f5.log
uv run python $A/verify/families/pit_retry.py pool-006 50000 3 | tee $A/verify/families/pit_retry_006.log
uv run python $A/verify/families/regime05.py | tee $A/verify/families/regime05.log
```

### Findings

**F1 (minor).** No committed check covers the 12 admitted cards, yet note section 5 attributes public-key test results to "the instances actually admitted".
- Scripts: `families/brute.py`, `pit.py`, `slopes.py` (the missing checks, run here).
- Commands: `brute.py <12 ids> 1000000 30 $A/families/brute_all.json`; `pit.py 40000`; `slopes.py 1000000 $A/families/slopes.json`.
- Output: `brute_all.json` (brute vs oracle at most 3.7e-15), `pit_out.txt` (KS p 0.126 to 0.966), `slopes.json`/`slopes_out.txt` (minimum sd/slope 0.478).
- Verifier: **confirmed, minor, with a correction**.
  - `analysis/oracle_g0.py` (committed in f8ef685) does load the admitted cards and record oracle error and PIT. No committed code checks the sharpness floor or agreement with the reference on them.
  - `verify/families/brute.py` (giving `brute_all.log`/`.json`): brute at most 3.8e-15; reference at most 1.3e-15.
  - `diag.py` (giving `diag.log`/`.json`): PIT p > 0.19 on 11 of 12 cards. pool-006's p = 0.0037 does not recur in `pit_retry.py` (giving `pit_retry_006.log`: 0.36, 0.35, 0.78).

**F2 (minor).** The sharpness floor is a pilot-sample statistic measured against sd, not a bound, and `Instance.validate` does not check it.
- Scripts: `families/slopes.py`, `family_scan.py`.
- Commands: `slopes.py 1000000 $A/families/slopes.json`; the `family_scan.py` loop.
- Output:
  - `slopes.json`/`slopes_out.txt`: pool-035 child 24 slope range [0, 1.1703]; ratio 0.716; admitted minimum 0.478.
  - `scan_*.txt`: the minimum over 60 public-key instances is 0.280 (additive).
- Verifier: **confirmed, minor**.
  - `verify/families/slopes.py` (giving `slopes.json`/`slopes_out.txt`) reproduces 0.4781; pool-035 child 24 max 1.1348 vs 1.1225 on the first 50k rows.
  - `varying.py` (giving `varying.log`): G range and slope sign changes for child 24.
  - `famscan.py` (giving `famscan.log`): minimum 0.287 on 24 public-key instances.

**F3 (minor).** On pool-009, heavy-tailed Student-t roots feeding quadratic target terms cause rare warp overflow. The oracle raises on it (loud, not silent).
- Scripts: `families/tail_overflow.py`, `warps.py`.
- Commands: `tail_overflow.py 20000`; `warps.py 1000000 $A/families/warps.json`.
- Output: `tail_overflow_out.txt` (non-finite fractions per tail band) and `warps.json`/`warps_out.txt` (pool-009 max |z| 48.07, max |a z| 24.25). The auditor summed the bands to about 5e-10 per row.
- Verifier: **confirmed, minor, with a correction**.
  - The probability is about 1.5e-10 per row (1.5e-4 per 1e6-row set), not 5e-10. Also, `warp_interact` draws nu of at least 6; only `interactions` goes down to 5.
  - `verify/families/overflow.py` (giving `overflow_009.log`): P = 1.46e-10; the oracle raises ValueError; huge-but-finite rows match the reference exactly.
  - `overflow_all.py` (giving `overflow_all.log`): pool-009 node 1 1.51e-10; all other channels at most 7e-16.
  - `struct009_out.txt`: the structure behind it.

**F4 (note).** The regime "mod" child is gated evidence (a z + q z G). The oracle handles it exactly; the finding is recorded because the lens asks about parent-dependent evidence.
- Scripts: `families/slopes.py`, `brute.py`, `pit.py`.
- Output: `slopes.json` (varying vs `__call__` 5.3e-16 on pool-035), `brute_all.json` (3.0e-15 on pool-035), `pit_out.txt` (pool-035 KS p 0.181).
- Verifier: **confirmed, note**. `verify/families/varying.py` (giving `varying.log`): at most 4.2e-16 over every child; brute 4.4e-16 (`brute_all.log`); PIT p 0.198 (`diag.log`).

**F5 (note).** The frozen helpers in `families/_common.py` are verbatim copies of `generator.py`'s, but the DGP's meaning still depends on the live `components.py`.
- Script: `families/pit.py` (noise section).
- Command: `uv run python $A/families/pit.py 40000 --noise`.
- Output: `pit_noise_out_partial.txt`, which holds only the last 80 lines of the auditor's run. Every density integrates to 1.000000000000, and the largest quantile z in the kept lines is 3.27.
- Verifier: **confirmed, note**, with one overstatement noted. A change in `Noise.scale` or `Noise.sample` would be caught by the `verify_cards` regeneration and by the golden tests, so it would not be fully silent.
  - `verify/families/f5.py` (giving `f5.log`): all three helpers are identical; 150 distinct noises; max |int p - 1| = 8.9e-16; max quantile z 3.02; max |logpdf - scipy| 2.8e-14.

**F6 (note).** The sharpness floor is far from binding; posterior resolution is carried by the scan.
- Scripts: `families/oracle_diag.py`, `family_scan.py`.
- Commands: `oracle_diag.py 20000 <dir>`; the `family_scan.py` loop.
- Output:
  - `oracle_diag.json`: minimum posterior sd 0.197; err at most 1.33e-15; all rows at 32 panels.
  - `scan_*.txt`: minimum posterior sd 0.181; max err 2.2e-12 on regime instances with a Laplace target.
- Verifier: **confirmed, note**.
  - `verify/families/diag.py` (giving `diag.log`/`.json`) and `famscan.py` (giving `famscan.log`).
  - `regime05.py` (giving `regime05.log`): err estimate 4.3e-12, while the true error against the reference is 3.5e-16.

### Passed checks

| Check (one line) | Script | Output | Verifier |
|---|---|---|---|
| Independent brute force vs oracle on 878 adversarial and random rows: at most 3.7e-15 | `brute.py` | `brute_all.json`, `brute_test.json` | Reproduced by `verify/families/brute.py` (F1) |
| Latent PIT uniform on all 12 cards (KS p 0.126 to 0.966; 40k rows) | `pit.py` | `pit_out.txt` | Reproduced by `verify/families/diag.py` and `pit_retry.py` (F1) |
| Calibration against sampled labels (pool-004/008/009 at 400k rows: z -0.57, 0.32, -0.14) | `oracle_diag.py`, `calib.py` | `oracle_diag.json`, `calib_out.txt` | Not re-run. Consistent with `verify/derivation/v3_labels.py` |
| Sharpness floor on admitted cards, using an independent slope estimate (minimum 0.478) | `slopes.py` | `slopes.json`, `slopes_out.txt` | Reproduced by `verify/families/slopes.py` (F2) |
| `varying`/`raw_varying` equal `__call__` (at most 8.3e-16) | `slopes.py` | `slopes.json` | Reproduced by `verify/families/varying.py` (F4) |
| Warp inversion error at most 1.78e-15; max \|a z\| 24.25; no underflow | `warps.py` | `warps.json`, `warps_out.txt` | Not re-run by a verifier |
| Warp overflow tail: only pool-009 matters | `tail_overflow.py` | `tail_overflow_out.txt` | Mechanism confirmed, magnitude corrected (F3) |
| No heteroscedastic or non-additive noise; mechanisms use only parent latents | code reading | none | Verifier code reading (F4) |
| No hidden nodes; target noise Gaussian or Laplace; all parameters finite; nu at least 5.06 | `summarise_cards.py` | `cards_summary.json` | `verify/families/cards.py` (`cards_out.txt`) |
| Only y's own factor and its children's factors involve z_y | code reading | none | `verify/derivation/v1_joint.py` (DER-1) |
| Every child is monotone in z_y (at most 1 Laplace kink) | code reading | none | `verify/numerics/admitted_children.py` (`admitted_children_out.txt`) |
| Oracle diagnostics: no warnings; err at most 1.33e-15; all rows at 32 panels | `oracle_diag.py` | `oracle_diag.json` | Reproduced by `verify/families/diag.py` (F6) |
| Family scan of 60 public-key instances (minimum ratio 0.280; max err 2.2e-12) | `family_scan.py` | `scan_*.txt` | Reproduced by `verify/families/famscan.py` (F2, F6) |
| Noise sampler matches its logpdf for every noise in the cards | `pit.py --noise` | `pit_noise_out_partial.txt` | Reproduced by `verify/families/f5.py` (F5) |
| Frozen copies in `_common.py` are identical to `generator.py`'s | code reading | none | `verify/families/f5.py` (`inspect.getsource`) |
| Audited files unchanged while HEAD moved | `git diff --stat 5beb164 HEAD -- bottomless instances tests docs/oracle-note.md` | none | none |

---

## Numerics lens

**Summary.** On SCM rows and on 6,568 adversarial rows across the 12 admitted cards, production matches an independent brute force and the reference to at most 9.6e-15. The search found two silent failure paths that SCM-sampled rows cannot reach (N1, N2), and showed that the error estimate is not a bound when a kink is missed (N3).

### Commands

```bash
for c in pool-000 pool-002 pool-003 pool-004 pool-006 pool-007 pool-008 pool-009 pool-010 pool-013 pool-029 pool-035; do
  uv run python $A/numerics/audit_card.py $c > $A/numerics/log_$c.txt 2>&1     # writes numerics/results/<id>.json; 1 to 6 min per card
done
uv run python -W ignore $A/numerics/summarize.py     > $A/numerics/summary_all.txt
uv run python -W ignore $A/numerics/modes_summary.py > $A/numerics/modes_summary_out.txt
uv run python $A/numerics/bulk_scm.py 3000 pool-000 pool-002 pool-003 pool-004 | tee $A/numerics/bulk_a.txt
uv run python $A/numerics/bulk_scm.py 3000 pool-006 pool-013 pool-008          | tee $A/numerics/bulk_b.txt
uv run python $A/numerics/bulk_scm.py 3000 pool-009 pool-010 pool-029 pool-035 | tee $A/numerics/bulk_c.txt
uv run python $A/numerics/err_honesty.py pool-000 pool-002 pool-013 | tee $A/numerics/err_honesty_a.txt
uv run python $A/numerics/err_honesty.py pool-003 pool-004          | tee $A/numerics/err_honesty_b.txt
uv run python $A/numerics/err_honesty.py pool-009 pool-007          | tee $A/numerics/err_honesty_c.txt
uv run python $A/numerics/kink_rows.py  | tee $A/numerics/kink_rows_out.txt
uv run python $A/numerics/kink_row42.py | tee $A/numerics/kink_row42_out.txt
uv run python $A/numerics/hidden_mode.py       | tee $A/numerics/hidden_mode_out.txt
uv run python $A/numerics/hidden_mode_repro.py | tee $A/numerics/hidden_mode_repro_out.txt
uv run python $A/numerics/synthetic_narrow_peak.py | tee $A/numerics/synthetic_narrow_peak_out.txt
uv run python $A/numerics/synthetic_narrow_peak.py 512,2048,8192 0.06,0.0137,0.031 | tee $A/numerics/synthetic_narrow_peak_out2.txt
uv run python $A/numerics/ref_overflow.py 2>&1   | tail -15     # ref_overflow_out.txt
uv run python $A/numerics/ref_valueerror.py 2>&1 | tail -12     # ref_valueerror_out.txt
uv run python $A/numerics/fpe_diag.py                           # fpe_diag_out.txt
uv run python $A/numerics/stuck_path.py      | tee $A/numerics/stuck_path_out.txt
uv run python $A/numerics/sharp_threshold.py | tee $A/numerics/sharp_threshold_out.txt
uv run python $A/numerics/t_timing.py        # t_timing_out.txt; pass 20000 for the first run (t_timing_out_first_run_20k.txt)
uv run python $A/numerics/window_tail_bound.py
```

Notes on these commands:
- `common.py` holds the auditor's brute force (`Mechanism.__call__`, scipy densities, a rigorous tail-bound window, Simpson integration split at thresholds and kinks) and the row builders.
- `log_pool-013.txt` was not kept, because the auditor ran pool-013 to the terminal; `results/pool-013.json` exists.
- In `synthetic_narrow_peak_out2.txt` the centres are printed to 2 decimals, so 0.0137 and 0.031 appear as 0.01 and 0.03.
- `hidden_mode_repro.py`'s docstring says "node 13", but the run moves node 6, as its output shows.

Verifier:

```bash
uv run python $A/verify/numerics/n1_repro.py          | tee $A/verify/numerics/n1_repro_out.txt
uv run python $A/verify/numerics/n1_more.py           | tee $A/verify/numerics/n1_more_out.txt
uv run python $A/verify/numerics/n2_synth.py          | tee $A/verify/numerics/n2_synth_out.txt
uv run python $A/verify/numerics/admitted_children.py | tee $A/verify/numerics/admitted_children_out.txt
uv run python $A/verify/numerics/n3_kinks.py          | tee $A/verify/numerics/n3_kinks_out.txt
uv run python $A/verify/numerics/n3_row675.py         | tee $A/verify/numerics/n3_row675_out.txt
uv run python $A/verify/numerics/n3_tworoots.py       | tee $A/verify/numerics/n3_tworoots_out.txt
uv run python $A/verify/numerics/n5_fpe.py            | tee $A/verify/numerics/n5_fpe_out.txt
uv run python $A/verify/numerics/n5_exact.py          | tee $A/verify/numerics/n5_exact_out.txt
uv run python $A/verify/numerics/n6_ref.py            | tee $A/verify/numerics/n6_ref_out.txt
uv run python $A/numerics/ref_valueerror.py 2>&1 | tail -15 | tee $A/verify/numerics/n6_valueerror_rerun_out.txt
uv run python $A/verify/numerics/n7_timing.py         | tee $A/verify/numerics/n7_timing_out.txt
```

`vcommon.py` holds the verifier's own helpers (densities, full-`__call__` log posterior, trapezoid brute force), written without `numerics/common.py`.

### Findings

**N1 (major).** A dominant posterior mode outside the scanned window is missed silently: |dP| = 1, err = 0, no warning, on admitted cards pool-029 and pool-035. SCM-sampled rows cannot reach it.
- Scripts: `numerics/hidden_mode_repro.py`, `hidden_mode.py`.
- Command: `uv run python $A/numerics/hidden_mode_repro.py | tee $A/numerics/hidden_mode_repro_out.txt`.
- Output:
  - `hidden_mode_repro_out.txt`: production P = [1, 2.2e-16], err 0; brute force P = [0, 1], with the mode at z = 4.018.
  - `hidden_mode_out.txt`: 14 failing rows with |dP| of 0.98 to 1.
- Verifier: **confirmed, major**.
  - `verify/numerics/n1_repro.py` (giving `n1_repro_out.txt`): production [1, 0] with err 2.2e-16; brute [1.5e-136, 1]; log_norm off by 567 nats.
  - `n1_more.py` (giving `n1_more_out.txt`): 1 MISS in 20 rows.
- The analytic bound showing the failure is unreachable on SCM rows: `window_tail_bound.py` (giving `window_tail_bound_out.txt`).

**N2 (major).** A narrow dominant peak that is not the coarse-grid maximum is never densified, and both K15 and G7 can miss it. The generator's sharpness floor prevents this, but it is not enforced when a card loads.
- Script: `numerics/synthetic_narrow_peak.py` (a synthetic card, not an admitted one).
- Command: `uv run python $A/numerics/synthetic_narrow_peak.py 512,2048,8192 0.06,0.0137,0.031 | tee $A/numerics/synthetic_narrow_peak_out2.txt`.
- Output: `synthetic_narrow_peak_out2.txt` (b = 8192, centre 0.06: production P0 0.598706, err 1.1e-16; truth 0.999903) and `synthetic_narrow_peak_out.txt` (milder peaks, handled correctly or warned).
- Verifier: **confirmed, major**.
  - `verify/numerics/n2_synth.py` (giving `n2_synth_out.txt`): 4 of 6 configurations silently wrong by 0.40.
  - `admitted_children.py` (giving `admitted_children_out.txt`): the global sd/slope is at least 0.478 on the admitted cards, and every child is monotone.

**N3 (minor; the verifier raised it to major).** The Kronrod-Gauss estimate is not a bound at an unresolved kink, so oracle-note section 6's "the error estimate then stays honest" is false.
- Scripts: `numerics/err_honesty.py` (kink insertion switched off in-process), `kink_rows.py`, `kink_row42.py`.
- Commands: the three `err_honesty.py` runs, plus `kink_rows.py` and `kink_row42.py`.
- Output:
  - `err_honesty_c.txt`: pool-009 true error 2.85e-7 against an estimate of 5.6e-17.
  - `err_honesty_a.txt` and `kink_rows_out.txt`: pool-013 has 67 of 456 rows under-reported.
  - `kink_row42_out.txt`: at 256 panels err = 0 while the true error is 1.8e-9.
- Verifier: **confirmed, raised to major**. With production unmodified, two Laplace roots in one kink-grid cell give a true error of 1.53e-8 (above the 1e-8 budget) with err 2.2e-16 and no warning, on a card that passes validation.
  - `verify/numerics/n3_tworoots.py` (giving `n3_tworoots_out.txt`): that unmodified-production case.
  - `n3_kinks.py` (giving `n3_kinks_out.txt`): with kinks off, up to 5.9e-6 silent.
  - `n3_row675.py` (giving `n3_row675_out.txt`): the worst row checked against a brute force.

**N4 (minor).** An overrun of the error budget only warns, several callers discard err, and err cannot see truncation errors (N1, N2) in any case.
- Script: none (code reading). The supporting numbers come from `summary_all.txt` (max production err 9.5e-15 over 6,568 rows) and `bulk_*.txt` (7.8e-16 over 36,000 SCM rows).
- Verifier: **confirmed, minor** (code reading). `verify/numerics/n7_timing_out.txt` shows max err at most 6.7e-16 on the verifier's SCM rows.

**N5 (minor).** Very sharp, strongly conflicting rows crash the whole batch with a FloatingPointError from the exp(vals - m) offset. The failure is loud, and SCM rows cannot reach it.
- Scripts: `numerics/fpe_diag.py`, `stuck_path.py`, `sharp_threshold.py`; the G rows in `audit_card.py` (pool-035).
- Commands: `fpe_diag.py`; `stuck_path.py | tee ...`; `sharp_threshold.py | tee ...`.
- Output:
  - `fpe_diag_out.txt`: the coarse maximum is 344,531 nats below the true maximum.
  - `stuck_path_out.txt` and `sharp_threshold_out.txt`: exact (at most 6.6e-14) where the run does not raise.
  - `summary_all.txt` (pool-035): 6 production exceptions.
- Verifier: **confirmed, minor**.
  - `verify/numerics/n5_fpe.py` (giving `n5_fpe_out.txt`): raised, with a gap of 6119.93 nats; a batch with 2 normal rows also raised.
  - `n5_exact.py` (giving `n5_exact_out.txt`): the rows that did not raise match to at most 1.4e-11.

**N6 (minor).** The independent reference oracle fails on about 1.6% of the adversarial rows (102 of 6,568), including every row where production fails (N1).
- Scripts: `numerics/ref_overflow.py`, `ref_valueerror.py`, and the reference exception counts from `audit_card.py`/`summarize.py`.
- Output:
  - `ref_overflow_out.txt`: OverflowError at `reference_oracle.py:513`.
  - `ref_valueerror_out.txt`: ValueError at `:458`.
  - `summary_all.txt`: "ref exc" lines per card.
  - `hidden_mode_out.txt`: "EXC OverflowError" on all 14 N1 rows.
- Verifier: **confirmed, minor**. The verifier did not recount the 102 of 6,568 tally.
  - `verify/numerics/n6_ref.py` (giving `n6_ref_out.txt`): 2 of 3 rows raise OverflowError at line 513.
  - `n6_valueerror_rerun_out.txt`: ValueError at line 458.

**N7 (note).** Production takes about 0.4 to 1.3 ms per row single-threaded, so 1e6 private rows take up to about 22 minutes per instance.
- Script: `numerics/t_timing.py`.
- Command: `uv run python $A/numerics/t_timing.py 20000`.
- Output: `t_timing_out_first_run_20k.txt` (pool-007: 25.94 s for 20k rows; the script then crashed in the brute step on a scipy `rtol` that has since been fixed) and `t_timing_out.txt` (final run on 2k rows: pool-009 0.45 s, pool-035 0.95 s).
- Verifier: **confirmed, note**. `verify/numerics/n7_timing.py` (giving `n7_timing_out.txt`): 0.30 to 2.16 ms per row, measured while another job was running.

### Passed checks

| Check (one line) | Script | Output | Verifier |
|---|---|---|---|
| Adversarial rows on all 12 cards, production vs brute force: max \|dP\| per card at most 9.6e-15 (pool-007) | `audit_card.py`, `summarize.py` | `results/*.json`, `summary_all.txt`, `log_pool-*.txt` | Not re-run in full by a verifier |
| Production vs reference QUADPACK on the same rows: at most 4.8e-15 wherever the reference returns | `audit_card.py`, `summarize.py` | `summary_all.txt` | Not re-run (see N6) |
| Bulk SCM rows (36,000) vs reference: at most 1.44e-15; minimum posterior sd 0.248 against a coarse step of at most 0.049 | `bulk_scm.py` | `bulk_a.txt`, `bulk_b.txt`, `bulk_c.txt` | Not re-run by a verifier |
| With kinks inserted, the error estimate never under-reports a true error above 1e-13 (worst true/est 0.42) | `err_honesty.py` | `err_honesty_a/b/c.txt` | Reproduced: `verify/numerics/n3_kinks.py` "with kinks" at most 2.4e-15 |
| Bimodal posteriors with both modes inside the window are exact (at most 7.3e-16) | `hidden_mode.py` | `hidden_mode_out.txt` | Reproduced: `verify/numerics/n1_more.py` (19 of 20 rows correct, window doubling works) |
| Sharp posteriors with mass at the threshold: at most 6.6e-14 | `sharp_threshold.py` | `sharp_threshold_out.txt`, `summary_all.txt` (H and B rows) | Related: `verify/numerics/n5_exact.py` |
| Coarse-scan "stuck" path, extreme sharpness without conflict: at most 1.1e-16 | `stuck_path.py` | `stuck_path_out.txt` | Not re-run by a verifier |
| Chunking and batch independence: max deviation 1.2e-15 | `audit_card.py` (`batch_dev`) | `summary_all.txt`, `log_pool-*.txt` | Not re-run by a verifier |
| Analytic bound on window truncation for SCM rows: 3.6e-33 (Gaussian), 3.8e-19 (Laplace) | `window_tail_bound.py` | `window_tail_bound_out.txt` | The N1 verifier checked the argument and found it sound |
| Kink insertion is complete on the admitted cards (at most 1 root per Laplace child) | code inspection | none | Reproduced: `verify/numerics/admitted_children.py` |
| No two modes within 40 nats on any audit row; minimum width bound 0.056 | `modes_summary.py` | `modes_summary_out.txt` | Not re-run by a verifier |

---

## Evidence lens

**Summary.** In the auditor's judgement, "T is exact up to Monte Carlo over x" on the 12 admitted cards holds up, but the committed evidence did not show it on its own. The auditor closed the gaps with the scripts here, and every check passed.

### Commands

```bash
uv run python $A/evidence/cards_summary.py      # cards_summary_out.txt
uv run pytest tests/test_oracle.py tests/test_oracle_independent.py tests/test_families.py tests/test_risk.py -s -q -p no:cacheprovider --durations=15 > $A/evidence/pytest_oracle_suite.txt 2>&1   # ~3 min
uv run pytest tests/test_risk.py -m slow -q -p no:cacheprovider --durations=3 > $A/evidence/pytest_slow.txt 2>&1          # ~1.5 min
for c in pool-009 pool-007 pool-006 pool-003; do
  uv run python $A/evidence/e2e_check.py instances/$c.json 200000 > $A/evidence/e2e_$c.json    # 2 to 9 min each
done
uv run python $A/evidence/show_e2e.py $A/evidence/e2e_pool-00*.json   # readable summary of the e2e JSON
uv run python $A/evidence/admitted_crosscheck.py instances/pool-00{0,2,3,4,6,7}.json > $A/evidence/crosscheck_A.txt 2>&1      # ~1 min
uv run python $A/evidence/admitted_crosscheck.py instances/pool-0{08,09,10,13,29,35}.json > $A/evidence/crosscheck_B.txt 2>&1  # ~1 min
uv run python $A/evidence/lg_mc.py 200000 > $A/evidence/lg_mc_200k.json
uv run python $A/evidence/nbb_200k.py instances/pool-009.json > $A/evidence/nbb_pool-009.json
uv run python $A/evidence/nbb_200k.py instances/pool-006.json > $A/evidence/nbb_pool-006.json
uv run python $A/evidence/power_check.py instances/pool-009.json 100000 > $A/evidence/power_pool-009.json                     # ~9 min
```

The auditor appended `exit=<code>` lines to some outputs. The pytest outputs depend on `tests/` at the audited commit.

Verifier:

```bash
uv run python $A/verify/evidence/v1_admitted.py instances/*.json > $A/verify/evidence/v1_admitted.txt 2>&1    # imports tests/test_oracle_independent.adversarial_latents
uv run python $A/verify/evidence/v3_power.py instances/pool-000.json 200000 50000 > $A/verify/evidence/v3_power_pool-000.json 2>&1   # ~5 min
uv run python $A/verify/evidence/v9_timing.py 20000 instances/pool-007.json instances/pool-013.json instances/pool-000.json instances/pool-003.json | tee $A/verify/evidence/v9_timing.txt
uv run pytest tests/test_oracle_independent.py tests/test_oracle.py tests/test_families.py -k "not one_full_cycle" -s -q -p no:cacheprovider > $A/verify/evidence/pytest_v4.txt 2>&1   # ~4 min
uv run pytest tests/test_risk.py -m slow -q -p no:cacheprovider --durations=2 2>&1 | tail -6 | tee $A/verify/evidence/pytest_slow.txt
```

### Findings

**V1 (major; the verifier lowered it to minor).** No test exercises the 12 admitted cards, yet the note claims that the pool-family tests cover "the instances actually admitted".
- Script: `evidence/admitted_crosscheck.py`.
- Command: the two `admitted_crosscheck.py` runs.
- Output: `crosscheck_A.txt` and `crosscheck_B.txt`. Production vs the WIDE configuration is at most 1.11e-15; production vs the reference on 40 rows per card is at most 7.2e-16.
- Verifier: **confirmed, lowered to minor**. It is a gap in what is committed, not an exactness defect.
  - `verify/evidence/v1_admitted.py` (giving `v1_admitted.txt`): reference at most 1.33e-15; importance sampling max z 3.94; a refined configuration (which also changes the kink grid) at most 8.9e-16.

**V2 (major; the verifier lowered it to minor).** G0 criterion 1 as PLAN section 12 words it is not what the tests check, yet `decisions.md` marks it met.
- Scripts: `evidence/lg_mc.py`, `e2e_check.py`, `nbb_200k.py`, and the slow pytest run.
- Commands: `lg_mc.py 200000`; the `e2e_check.py` loop; `nbb_200k.py` (×2); `pytest tests/test_risk.py -m slow`.
- Output:
  - `lg_mc_200k.json`: all |z| at most 1.42.
  - `e2e_pool-*.json`: PIT KS p at 50k of 0.77, 0.34, 0.45, 0.12.
  - `nbb_pool-009.json`/`nbb_pool-006.json`: HGB +0.0162 and +0.0158 nats.
  - `pytest_slow.txt`: the slow test passes.
- Verifier: **confirmed, lowered to minor**.
  - `verify/evidence/pytest_slow.txt`: 1 passed in 54.7 s.
  - The verifier reviewed `lg_mc.py` without re-running it.
  - The verifier also cited the cells of `results/oracle-g0/oracle-g0-20261003/cells.jsonl`. They were untracked and covered 7 cards at the time; they are now committed in b3782e1. Those numbers come from `analysis/oracle_g0.py`, not from this folder.

**V3 (minor).** The sampled-label checks resolve errors of about 1e-3 nats, so exactness at 1e-6 rests on the derivation plus the agreement between two implementations.
- Script: `evidence/power_check.py`.
- Command: `uv run python $A/evidence/power_check.py instances/pool-009.json 100000 > $A/evidence/power_pool-009.json`.
- Output: `power_pool-009.json` (child sd ×1.10 passes every check while the T error is 1.3e-3) and `nbb_pool-009.json` (HGB is 0.0162 above Bayes).
- Verifier: **confirmed, minor; the gap is wider than stated**.
  - `verify/evidence/v3_power.py` (giving `v3_power_pool-000.json`): a dropped child factor passes PIT, calibration and the entropy match (max|dP| 0.41, T error 1.46e-2).
  - Target sd ×1.03 is detected on pool-000, unlike pool-009.

**V4 (minor).** The numbers in note section 5 are overstated or attributed to the wrong evidence.
- Script: the pytest suite run with `-s`.
- Command: the `pytest_oracle_suite.txt` command above.
- Output: `pytest_oracle_suite.txt`. The printed values are max|dF| 4.82e-14, max|dlogZ| 1.03e-13 and dvar/var 7.68e-14, while the tests assert only 1e-7.
- Verifier: **confirmed, minor**.
  - `verify/evidence/pytest_v4.txt`: 62 passed; same values.
  - `v1_admitted.txt`: max|dP| on the admitted cards is 1.33e-15.

**V5 (minor).** Oracle error estimates only warn, and the T pipeline neither records nor enforces them.
- Script: none (code reading). The recorded maxima come from `results/admission/admission-20261002/candidates.csv` and `results/k1/k1-g0-20261002/`.
- Verifier: **confirmed, minor** (code reading and grep; the same files re-read).

**V6 (note).** The closed-form test in `test_oracle.py` shares the oracle's warp inversion and child-mean code.
- Script: code reading. The mitigation figure (analytic posterior variance 0.112791990264798, matching the oracle) is in `lg_mc_200k.json`.
- Verifier: **confirmed, note**. `verify/evidence/pytest_v4.txt` shows the linear-Gaussian line: reference dP 3.3e-16, oracle dP 4.4e-16.

**V7 (note).** The reference oracle's independence is real for the numerics but not for the model formula.
- Script: code reading of `tests/reference_oracle.py`.
- Verifier: **confirmed, note**.
  - `verify/evidence/v1_admitted.txt` adds importance sampling on all 12 cards (max z 3.94).
  - `v3_power_pool-000.json` shows that a dropped factor passes the calibration-type checks.

**V8 (note).** The adversarial review and its brute-force reference cited by note row 7 were never committed.
- Script: `git show --stat f7bd0ac` and `git ls-files`.
- Verifier: **confirmed, note**. This folder now commits the audit's brute-force references, though not the earlier review that note row 7 cites:
  - `families/brute.py`
  - `numerics/common.py`
  - `derivation/check2_probs.py`
  - `verify/families/brute.py`
  - `verify/numerics/vcommon.py`

**V9 (note).** The oracle is slower on the additive family than PLAN assumes.
- Script: `evidence/e2e_check.py` (timing field).
- Output: `e2e_pool-007.json` (`seconds.class_probs` = 254.3 for 200k rows).
- Verifier: **confirmed, note; the magnitude is smaller**. `verify/evidence/v9_timing.py` (giving `v9_timing.txt`): pool-007 takes 12.8 CPU-min per 1e6 rows when run alone; pool-013 4.1, pool-003 4.2, pool-000 1.3.

### Passed checks

| Check (one line) | Script | Output | Verifier |
|---|---|---|---|
| Oracle-related test files pass single-threaded (72 passed) and print the observed bounds | pytest suite | `pytest_oracle_suite.txt` | Reproduced: `verify/evidence/pytest_v4.txt` (V4) |
| The deselected slow no-beat-Bayes test passes | pytest `-m slow` | `pytest_slow.txt` | Reproduced: `verify/evidence/pytest_slow.txt` (V2) |
| Production vs a much finer and wider configuration on all 12 cards: at most 1.11e-15 | `admitted_crosscheck.py` | `crosscheck_A.txt`, `crosscheck_B.txt` | Reproduced: `v1_admitted.py` (at most 8.9e-16) |
| Production vs the QUADPACK reference on all 12 cards: at most 7.2e-16 | `admitted_crosscheck.py` | `crosscheck_A.txt`, `crosscheck_B.txt` | Reproduced: `v1_admitted.py` (at most 1.33e-15) |
| End-to-end calibration on 4 admitted cards at 200k rows | `e2e_check.py`, `show_e2e.py` | `e2e_pool-003/006/007/009.json` | Not re-run by a verifier |
| PLAN item "MC matches analytic risk within 3 SE on linear-Gaussian instances" (all \|z\| at most 1.42) | `lg_mc.py` | `lg_mc_200k.json` | Reviewed, not re-run (V2) |
| PLAN item "models trained on 200k rows do not beat Bayes" (pool-009, pool-006) | `nbb_200k.py` | `nbb_pool-009.json`, `nbb_pool-006.json` | Not re-run by a verifier |
| Power of the sampled-label checks (they fail for target sd ×1.10) | `power_check.py` | `power_pool-009.json` | Extended: `v3_power.py` (V3) |
| The oracle error recorded in committed results is 4.4e-16 to 7.8e-16 | reading `results/admission/...` and `results/k1/...` | none | Re-read by the verifier (V5) |
| Test docstrings and note rows match the assertions (mismatches go to V1, V2, V4) | code reading | none | none |
| Label and threshold semantics agree across sampler, oracle and reference | code reading | none | Re-derived by the verifier (V7); see also `derivation/label_boundary.py` |

---

## Numbers in the findings that no script prints

These numbers are hand arithmetic on script outputs, values read from a card, or figures from repo files outside this folder:

| Finding | Number | Source |
|---|---|---|
| DER-3 | Predicted per-card mean z -1.27 vs observed -0.19 ± 0.29 (3.7σ) | Arithmetic on `summarise3.log` (-3.12·√2/√12 vs -0.65/√12) |
| DER-3 (verifier) | Combined error z -0.44 for the two follow-up samples; about -1.9 pooled | Arithmetic on `summarise3.log` and `v3_labels_v3.log` |
| DER-4 (verifier) | pool-035 child 24 slope 0.30·(-1.06 - 1.30·z_16); the floor breaks at \|z_16\| ≈ 42 | Card parameters in `instances/pool-035.json` |
| F2 | Student-t core width ≈ 0.77·sd at nu = 5 | √(3/5) |
| F3 | ≈ 5e-10 per row (auditor) | Sum of overlapping bands in `tail_overflow_out.txt`; the verifier's `overflow.py` gives 1.46e-10 |
| F3 (verifier) | sinh overflow once \|z18\| > ~1407; z_y ~ 0.16·z1² | 710/0.505; card terms in `struct009_out.txt` |
| N1 | e^17 = 2.4e7 width ratio | Arithmetic |
| N6 | 102 of 6,568 reference failures | Sum of the "ref exc" counts per card in `summary_all.txt` |
| N7 | Up to about 22 min per 1e6 rows | 25.94 s per 20k rows ×50 (`t_timing_out_first_run_20k.txt`) |
| V2 | D thresholds 0.0175 vs 0.0073 (ratio 2.4) | √(-ln(5e-6)/40000) and 1.628/√50000 |
| V2 | Var of E[z given x], z ≈ -1.9 | Arithmetic on `lg_mc_200k.json` |
| V9 | ≈ 21 min per 1e6 rows | 254.3 s per 200k rows (`e2e_pool-007.json`) |
| F1, V2, V3 (verifiers) | oracle_g0 PIT p 0.011 to 0.67; reference recipe 0.0011 to 0.0071 nats above Bayes; pool-003 pooled PIT p 0.825; SE ≈ 9e-4 | `results/oracle-g0/` (7 cards at the time) and `analysis/pit_diagnostic.py`, outside this folder |
| V5 | Recorded oracle_max_err 4.44e-16 to 7.77e-16 | `results/admission/admission-20261002/candidates.csv`, `results/k1/k1-g0-20261002/` |

---

## Hardening round 1: verification evidence

Round 1 hardened the oracle against the audit findings (commit 607a198). Three verifiers then checked the hardened code, each with its own scripts:

- **Invariance:** on SCM rows of the 12 admitted cards, does the hardened oracle give the same answers as before, at similar speed? Verdict: pass (1 minor, 5 notes).
- **Adversarial:** rerun the audit's repros, then attack the new safeguards. Verdict: fail (2 major, 4 minor, 2 notes).
- **Review:** code review, revert-one-fix tests and the full suite. Verdict: fail (1 major, 2 minor, 4 notes).

The verdicts and problems come from the round-1 workflow journal (one `result` record per verifier, with `pass`, `summary` and `problems`). The implementer's scratch scripts are packaged too, because its report cites numbers from them. Problem IDs (RV-, INV-, ADV-) follow the order of each verifier's problem list.

| Path in `hardening/round1/` | Contents |
|---|---|
| `invariance/` | Old (b3782e1) vs hardened oracle on 120,000 SCM rows per admitted card: answers, code paths, timing, and the effect on the recorded summaries |
| `adversarial/` | The audit's repros rerun on the hardened oracle, and the attacks: fuzzer, three-root kinks, sub-`tv_frac` steps, batch effects. `numerics/` and `vnumerics/` hold the verifier's copies of audit scripts |
| `review/` | Revert-one-fix tests, the three-root counterexample, cell-by-cell path counts on admitted cards, the full suite |
| `implementer/` | Before/after timing on the admitted cards, generated-config timing, the `tv_frac`/`panel_tv` sweep, pre-fix diagnostics |
| `gitsrc.py`, `oracle_old.py` | Load older or patched code from git at run time |

### Code state

- The hardened code is 607a198. The verifiers ran on the working tree just before that commit. The review verifier's scratch copy of `bottomless/`, `controls/`, `harness/`, `instances/`, `tests/` and `pyproject.toml`, taken during verification, matches 607a198 file for file (69 files).
- The old code is b3782e1, loaded from git at run time. The verifiers had copied it into their folders. The text `gitsrc.py` loads equals those copies byte for byte (after CRLF to LF); this was checked while packaging. The same holds for the two patched variants of 607a198 (`invariance/oracle_new_offm.py`, `implementer/oracle_exp.py`).
- The hardened side is whatever `bottomless/` and `tests/` are checked out. Later rounds change them, so hardened-side outputs reproduce exactly only on 607a198's code. This recipe runs the scripts on an unpacked copy of 607a198 plus this folder, with the repo's environment:

```bash
S=<an empty scratch folder>; REPO=$(pwd)
git archive 607a198 | tar -x -C $S && cp -r analysis/oracle_audit/hardening $S/analysis/oracle_audit/
cd $S && export PYTHONPATH=$S GIT_DIR=$REPO/.git    # the copy's packages win over the editable install; gitsrc finds the commits
uv run --project $REPO --no-sync python analysis/oracle_audit/hardening/round1/<folder>/<script>.py ...
```

  While packaging, 19 scripts were rerun this way after the working tree had moved on from 607a198. Each reproduced its recorded output exactly, apart from timings: `adversarial/{old_vs_new,batch_mix,comb_truth,fuzz_diag,kinks_fix_admitted,n3_nodecheck_detail,n6_rerun,three_roots,three_roots_verify}.py`, `adversarial/numerics/{hidden_mode_repro,fpe_diag}.py`, `adversarial/vnumerics/n3_tworoots.py`, `review/{detail_rows,targets,g0_cells}.py`, `implementer/{diag,gen_diag}.py`, and `implementer/{sweep,sweep_exp}.py` with the single setting `1:2`. From the repo itself, `review/c1_backstop.py` (on a `gitsrc.py snapshot`), `review/revert_driver.py` (same verdicts) and `invariance/ablate_kinkwidth.py 20000` also reproduced, as did the transcribed scripts in item 5 below.

- `implementer/diag_out.txt` ran on b3782e1, before any edit; `diag.py` now gets that oracle through `oracle_old`. The implementer's other packaged outputs ran on the final round-1 code. Its runs on intermediate code states are not packaged (see Skipped files).

### How to run

From the repo root, in bash, single-threaded:

```bash
R=analysis/oracle_audit/hardening/round1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
```

- The scripts find the repo from their own location. They write outputs next to themselves, or wherever the command redirects them.
- `invariance/compare.py`, `big.py` and `timing.py` append to their `*.jsonl`. `adversarial/fuzz.py` appends to the file named on its command line. Delete the old file before a rerun.
- Some intermediates are gitignored and must be regenerated first:
  - `invariance/arrays_<id>.npz`: `compare.py` writes them and `deltas.py` reads them.
  - `adversarial/three_roots_rows.npy`: `three_roots.py` writes it and `three_roots_verify.py` reads it.
  - `implementer/out_<tag>.npz`: `timing.py` writes them and `timing_compare.py` reads them.
  - `adversarial/fuzz_diag_<seed>_<row>.npz`: `fuzz_diag.py` writes them; nothing reads them.
- Timings and the `sec`, `cpu` and `wall` fields depend on machine load. Every other number is deterministic: the streams come from `bottomless.seeds.rng(PUBLIC_TEST_KEY, ...)` or `np.random.default_rng(<small int>)`, and the synthetic cards are written out in the scripts.
- `adversarial/comb_row.py` peaks at about 12 GB of memory; that is its finding (ADV-4). Run it only on a machine with room to spare.

### Secrets check

I read every copied file:

- No script reads `private/master_seed`, calls `load_master_key`, or opens `.env`. A search for these names, `api_key`, token variable names and 64-hex strings across `hardening/` finds nothing.
- Every key-derived stream uses `PUBLIC_TEST_KEY`. Instances come from `instances/*.json`, from `generate(PUBLIC_TEST_KEY, ...)`, or from synthetic cards built in the scripts.
- No script used the master key, so nothing was withheld for that reason. INV-1 notes that the master-key rows were not rerun; that is the researcher's call.
- Three recorded outputs contain the verifiers' scratch paths in warnings or pytest lines: `adversarial/out_n2_adversarial.txt`, `adversarial/out_fuzz_diag2.txt` and `review/revert_driver_out.txt`. They are left verbatim and contain no secrets.

### What changed while packaging

The scripts are the round-1 final versions, copied unchanged except for the following. No computation changed.

1. **Absolute paths replaced with script-relative ones.** `REPO` and the `tests/` and `instances/` paths are computed from `__file__` in:
   - `adversarial/{batch_mix,comb_row,debug_z16,fuzz,fuzz_diag,kink_reach,kinks_fix_admitted,n2_adversarial,step_feature,step_verify,three_roots,three_roots_verify}.py`, `adversarial/numerics/common.py`, `adversarial/vnumerics/vcommon.py`;
   - `invariance/{compare,big,timing,ablate,ablate_kinkwidth,deltas,table}.py`;
   - `review/three_roots_check.py`;
   - `implementer/{timing,gen_diag,sweep,sweep_exp,diag,common}.py`.

   `three_roots.py` now saves its `.npy` next to itself.
2. **The audit's rows.** `adversarial/{n3_err_honesty_new,n3_nodecheck_detail,n6_rerun}.py` read `analysis/oracle_audit/numerics/results/` directly. The verifier's copies of those 12 JSON files were byte-identical to the committed ones.
3. **Old and patched code from git** (`gitsrc.py`):
   - `oracle_old.py`: b3782e1 with `from .scm` made absolute, as in the verifiers' copies. It serves `invariance/{compare,big,timing,ablate,ablate_kinkwidth}.py`, `adversarial/{old_vs_new,three_roots_verify}.py` and `implementer/diag.py`, which now also put `round1/` on `sys.path`.
   - `invariance/oracle_new_offm.py`: 607a198 with the N5 offset reverted (`off = m`), for the two ablation scripts.
   - `implementer/oracle_exp.py`: 607a198 with the implementer's three-line `_resolve` experiment, for `sweep_exp.py`.
   - `implementer/{timing,gen_diag}.py` load b3782e1 as `bottomless.oracle_orig` with `gitsrc.load_module`, the name under which they had loaded the saved copy.
4. **`review/revert_driver.py`** builds its scratch copy of 607a198 with `git archive` in a temporary folder and removes it at the end. In round 1 the copy was a `cp -r` of the working tree. `c1_backstop.py` still takes the copy's path as an argument; `uv run python $R/gitsrc.py snapshot 607a198 <dir>` makes one.
5. **New files that transcribe inline commands.** Each reproduces the recorded terminal output exactly; this was checked while packaging.
   - `invariance/{timing_summary,big_table,summary_table,admission_margins}.py`
   - `adversarial/hidden_mode_compare.py`
   - `review/g0_cells.py`
   - `implementer/timing_compare.py`. Its npz part needs the gitignored npz files; the committed output was made with the implementer's.

   Their `*_out.txt` outputs were made by running them. `invariance/table_out.txt` was made by running `table.py` and equals the verifier's terminal output.
6. **Recovered stdout.** These scripts printed only to the terminal. Their output was copied from the session transcripts, and each file starts with two `#` lines that name the source and the command.
   - `review/{revert_driver,c1_backstop,detail_rows,targets,pytest_s}_out.txt`
   - `implementer/{diag,gen_diag,synthetic_narrow_peak,sweep_exp}_out.txt`, `implementer/sweep_out.txt`, `implementer/sweep_out_first.txt`

Some scripts changed between runs, or import scripts that run on import. The packaged versions are the final ones. These outputs differ from what a rerun prints:

- `adversarial/out_step_debug.txt` was made before two edits to `step_feature.py`: the `__main__` guard, and the wider truth window for Laplace priors (±60 sd instead of ±14 sd). So its first 82 lines are `step_feature.py`'s own scan, run by the import, and that scan counts 487 silent rows where the final `out_step_feature.txt` counts 469. A rerun of `step_debug.py` prints only its own lines, with the final truth.
- `adversarial/out_batch_mix2.txt` starts with `batch_mix.py`'s output, because `batch_mix2.py` imports `batch_mix`. A rerun does the same.
- `review/three_roots_check_out.txt` starts with `three_roots.py`'s scan minus its δ = 1e-3 rows, for the same reason. A rerun does the same.
- `implementer/sweep_out_first.txt` came from an earlier `sweep.py`. Its last column counted rows with |dP| > max(err, 1e-14) and |dP| > 1e-13, and it printed no `under-reported` lines. The timing and max|dP| columns are computed as now.
- `adversarial/out_kink_reach.txt` covers 2 of the 12 configured instances, because the run hit its 580 s timeout.
- `three_roots.py`, `step_floor.py` and `fuzz.py` were edited between runs. Their recorded outputs come from the final versions.

### Skipped files

| File(s) | Size | Reason |
|---|---|---|
| `invariance/arrays_pool-*.npz` (12) | 2.9 to 3.2 MB each, 35 MB in total | Gitignored; `compare.py` regenerates them |
| `invariance/oracle_old.py`, `adversarial/oracle_old.py`, `harden/oracle_orig.py` | 16.5 KB each | Copies of b3782e1's `oracle.py`; loaded from git instead |
| `adversarial/reference_old.py`, `harden/reference_oracle_orig.py` | 37 KB each | Copies of b3782e1's `tests/reference_oracle.py` that no packaged script imports; `gitsrc.show(gitsrc.OLD, "tests/reference_oracle.py")` gives the text |
| `invariance/oracle_new_offm.py`, `harden/oracle_exp.py` | 37 KB each | Replaced by loaders that apply the same edits to 607a198 |
| `adversarial/numerics/results/*.json` (12) | 5.4 MB in total | Byte-identical to `analysis/oracle_audit/numerics/results/` |
| `adversarial/three_roots_rows.npy` | 42 KB | Gitignored; `three_roots.py` rewrites it |
| `adversarial/fuzz_diag_*.npz` (2) | 321 KB each | Gitignored; nothing reads them |
| `adversarial/fuzz_test.jsonl` | 0 B | Empty output of a 10-seed trial run of `fuzz.py` |
| `adversarial/numerics/{audit_card,bulk_scm,kink_row42}.py`, `adversarial/vnumerics/{n1_repro,n3_row675,n5_fpe}.py` | 1 to 10 KB | Adapted to the hardened API (`_locate(...)[:3]`, `kinks(lo, hi, QuadConfig())[0]`) but never run in round 1 |
| The other 16 scripts in `adversarial/numerics/` and `adversarial/vnumerics/` | 1 to 10 KB | Copies of audit scripts as the auditors left them. Round 1 did not run them, or ran them to the terminal with no output kept or cited (`ref_overflow`, `ref_valueerror`, `n6_ref`) |
| `review/repo/` (69 files) | 0.5 MB | The scratch copy of 607a198; `revert_driver.py` rebuilds it |
| `harden/out_*.npz` (7) | 1.4 MB each | Gitignored; `timing.py` writes them |
| `harden/prof.py`, `prof_orig.py`, `prof_gen.py`, `prof.out` | 0.6 to 21 KB | Profiling helpers and a binary cProfile dump; no number cites them |
| `harden/patch_callers.py` | 6.8 KB | One-off patch of `harness/`, `controls/` and `admission.py`, already in 607a198; its asserts fail on the patched files |
| `harden/{hidden_mode,n3_tworoots,n5_fpe,n5_exact,vcommon}.py`, `harden/hidden_mode_new.txt` | 1.5 to 48 KB | API-adapted audit repros, run on intermediate code states. `hidden_mode_new.txt` is byte-identical to `adversarial/out_hidden_mode.txt`, and the adversarial verifier reran the N3 and N5 repros on the final code |

Everything else was copied. The package is 132 files (64 scripts), 0.46 MB in total.

### Review verifier

**Verdict: fail.** The full suite gave 218 passed, 1 deselected (`review/full_suite.log`).

```bash
W=$R/review
uv run pytest -q -p no:cacheprovider > $W/full_suite.log 2>&1; echo "exit=$?" >> $W/full_suite.log   # ~5.5 min
uv run python $W/revert_driver.py                                    # revert_driver_out.txt; ~30 s
uv run python $R/gitsrc.py snapshot 607a198 <dir>
for m in current revert; do uv run python $W/c1_backstop.py <dir> $m; done   # c1_backstop_out.txt
uv run python $W/three_roots.py 2>&1 | tee $W/three_roots_out.txt
uv run python $W/three_roots_check.py 2>&1 | grep -v "^sd_l=.*delta=1e-03" | tee $W/three_roots_check_out.txt
uv run python $W/detail_rows.py                                      # detail_rows_out.txt
uv run python $W/targets.py                                          # targets_out.txt
uv run pytest tests/test_oracle_independent.py tests/test_oracle_admitted.py tests/test_oracle_full_joint.py -s -q -p no:cacheprovider 2>&1 | grep -E "max\||spread|passed|failed"   # pytest_s_out.txt
uv run python $W/g0_cells.py > $W/g0_cells_out.txt
```

`detail_rows.py` and `targets.py` read `instances/` relative to the working directory, so run them from the repo root.

**RV-1 (major).** The kink finder misses roots in a cell that has a sign change. With three roots in one cell, one is found and two are missed, the node check does not fire, and the result is a silent error above the 1e-8 budget. `hides()` (oracle.py:257-263 at 607a198) only examines cells without a sign change. Admitted cards are not affected.
- Scripts: `review/three_roots.py` (the card: a Laplace mlp child f = (1/ε) tanh(εz) − 2δ tanh((z − z0)/δ), observed at f(z0)) and `three_roots_check.py`.
- Output:
  - `three_roots_check_out.txt`: the worst row is sd 0.2, δ = 5e-5, z0 = −0.30, with |dP| = 3.60e-8 and production err 1.9e-13. At δ = 3e-5, z0 = −0.377, |dP| = 1.34e-8 with err 1.0e-14, and a dense Simpson brute force agrees with the quad truth to 1.1e-16.
  - `three_roots_out.txt`: the scan over sd_l, δ and z0. Rows marked `SILENT` with 1 of 3 roots found have no kink flag and no warning (the silent row with 3 of 3 roots found is RV-5).
- Backstop: `c1_backstop.py` (giving `c1_backstop_out.txt`). With the hidden-pair bisection reverted, the node check flags 5 of the 18 two-root rows and leaves 5 silently wrong.
- Admitted cards: `detail_rows.py` (giving `detail_rows_out.txt`) finds 0 cell-by-cell rows on 5,000 SCM rows per card, rho at most 0.063 and err at most 7.8e-16. `targets.py` (giving `targets_out.txt`) lists each card's target noise and its children's noise and mechanisms.

**RV-2 (minor).** `test_sharp_conflicting_row_does_not_overflow` does not guard the N5 change.
- Script: `review/revert_driver.py`, variant `E_old_offset`.
- Output: `revert_driver_out.txt`. `E_old_offset` exits 0 with 1 passed; every other variant (A1, A2, B, C1, C2, D, F) makes its test fail.

**RV-3 (minor).** oracle-note §3.5 says every path that produces T or a Bayes risk calls `checked_class_probs`. `analysis/oracle_g0.py` does not, and `bottomless/families/interactions.py:242` discards err.
- Script: none (code reading).
- Command: `git show 607a198:analysis/oracle_g0.py | sed -n 64,76p`; `git show 607a198:bottomless/families/interactions.py | sed -n 242p`.

**RV-4 (note).** Enforcement in the scorer depends on the caller (`ScoringSets.priv_P_err` defaults to None). In admission, `oracle_within_budget` can only be True.
- Script: none (code reading).
- Command: `git show 607a198:harness/scorer.py | sed -n 37,42p`; `git show 607a198:bottomless/admission.py | sed -n '282p;316,317p'`.

**RV-5 (note).** With every kink inserted, K15 − G7 can still under-report. The case found is below the budget.
- Output: `three_roots_out.txt`, row sd_l = 0.2, δ = 1e-4, z0 = 0: roots 3 of 3, err 6.0e-13, |dP| 1.2e-9, no warning.

**RV-6 (note).** `_solve` pads every row of a 512-row chunk with its worst row's refinement edges. One row near `max_refine_points` would need about 1.2 GB per array.
- Script: none (code reading). Command: `git show 607a198:bottomless/oracle.py | sed -n '362,365p;604,618p'`. ADV-4 measures the effect.

**RV-7 (note).** More than `max_doublings` window doublings raise RuntimeError for the whole batch.
- Script: none (code reading). Command: `git show 607a198:bottomless/oracle.py | sed -n 496,498p`. ADV-3 measures it.

Other numbers in the review summary:

| Claim | Script | Output |
|---|---|---|
| Each reverted fix makes its regression test fail (except the N5 offset, RV-2) | `revert_driver.py`, `c1_backstop.py` | `revert_driver_out.txt`, `c1_backstop_out.txt` |
| Doc numbers: tri-heavy 4.70e-14 and 1.03e-13; admitted cards at most 6.7e-16; full-joint spread at most 1.8e-13 | pytest with `-s` | `pytest_s_out.txt` |
| Doc numbers: oracle-G0 KS p 0.011 to 0.900; closest model 0.0011 to 0.0135 nats above Bayes | `g0_cells.py` | `g0_cells_out.txt` |
| Doc numbers: 1.3e-3 and 1.9e-3 | the audit's power checks | `evidence/power_pool-009.json` (`child_sd_x1.1`), `verify/evidence/v3_power_pool-000.json` (`T_err_bayes`) |

### Invariance verifier

**Verdict: pass.** On every admitted card the hardened oracle matches b3782e1 to round-off: max |dP| 1.2e-15 against the 1e-12 criterion. Total CPU fell by 17%; the worst card (pool-009) is 3.5% slower.

```bash
V=$R/invariance
rm -f $V/compare.jsonl $V/big.jsonl $V/timing.jsonl                 # the scripts append
uv run python $V/compare.py 20000 pool-000 pool-002 pool-003 pool-004 pool-006 pool-008 > $V/log_a.txt 2>&1   # ~1 min; + compare.jsonl, arrays_<id>.npz
uv run python $V/compare.py 20000 pool-007 pool-009 pool-010 pool-013 pool-029 pool-035 > $V/log_b.txt 2>&1   # ~2.5 min
uv run python $V/table.py > $V/table_out.txt
uv run python $V/big.py 100000 pool-000 pool-002 pool-004 pool-006 pool-008 pool-009 pool-010 > $V/big_a.txt 2>&1   # ~2.5 min; + big.jsonl
uv run python $V/big.py 100000 pool-007 pool-003 > $V/big_b.txt 2>&1                    # ~3 min
uv run python $V/big.py 100000 pool-013 pool-029 pool-035 > $V/big_c.txt 2>&1           # ~3.5 min
uv run python $V/big_table.py > $V/big_table_out.txt
uv run python $V/timing.py 3 pool-000 pool-002 pool-003 pool-004 pool-006 pool-008 pool-010   # ~1.5 min; + timing.jsonl
uv run python $V/timing.py 3 pool-007 pool-009 pool-013 pool-029 pool-035                     # ~3 min
uv run python $V/timing_summary.py > $V/timing_summary_out.txt
uv run python $V/summary_table.py > $V/summary_table_out.txt
uv run python $V/ablate.py 20000 2>&1 | tee $V/ablate.txt                     # ~3 min
uv run python $V/ablate_kinkwidth.py 20000 2>&1 | tee $V/ablate_kinkwidth.txt # ~1 min
uv run python $V/deltas.py 2>&1 | tee $V/deltas.txt                           # reads arrays_<id>.npz
uv run python $V/admission_margins.py > $V/admission_margins_out.txt
```

**INV-1 (minor).** All of the evidence comes from public-key rows. The recorded runs used master-key rows, which were not rerun. None of the 120,000 rows per card took a different code path, which puts a 95% upper bound of about 2.5e-5 per row on the rate of rows the new checks handle differently.
- Scripts: `invariance/compare.py`, `big.py`.
- Output: `compare.jsonl` and `big.jsonl`, shown by `table_out.txt` and `big_table_out.txt`. Over 120,000 rows per card, 0 rows have a different window, resolution path, kink set, panel count, flag or infinite err.

**INV-2 (note).** The round-off-level error estimates recorded as `oracle_max_err` would read differently on a rerun, because the exp offset changed and err now includes the certified tail term.
- Scripts: `compare.py`, `big.py`, `ablate.py`.
- Output:
  - `summary_table_out.txt`: max err old → new, e.g. pool-000 5.6e-16 → 6.7e-16, pool-009 1.4e-15 → 1.8e-15, pool-007 6.7e-16 → 7.8e-16.
  - `ablate.txt` (hardened oracle with the old offset, against b3782e1): on the 9 cards without Laplace children, err differs on 7,090 to 9,548 of 20,000 rows and is never lower, while P is bit-identical. `table_out.txt` (`trunc` column, class path): the certified tail is at most 5.2e-19 relative.

**INV-3 (note).** Full-precision floats in the recorded JSON files would change in their last digits.
- Script: `invariance/deltas.py`.
- Output: `deltas.txt`. The Bayes sampled log-loss mean moves by at most 2.2e-16, sampled minus exact by 1.9e-16, model minus Bayes by 1.8e-16, the KS statistic by 1.7e-16 and the KS p by 2.6e-14.

**INV-4 (note).** Five candidates that were not admitted (pool-001, -005, -011, -017, -023) have no public card, so they could not be checked.
- Script: `invariance/admission_margins.py`.
- Output: `admission_margins_out.txt`: 17 candidates, 12 admitted; the smallest margins are 0.2836 (h/se to 5), 0.0182 (plan closure to 0.6) and 0.0081 (v3 closure to 0.6). The per-candidate lines show pool-023's closure margin of 0.018 and pool-001 at h/se 4.14.

**INV-5 (note).** Both sources of the P differences are round-off: the N5 exp offset, and the width of the kink array.
- Scripts: `invariance/ablate.py`, `ablate_kinkwidth.py`.
- Output: `ablate.txt` (with the old offset, P and the PIT cdf are bit-identical on the 9 cards without Laplace children) and `ablate_kinkwidth.txt` (bit-identical on pool-003, -007 and -013 once the old kink output is trimmed to the new width).

**INV-6 (note).** pool-009 sends almost every SCM row through the new extension band, and every one is certified with the window unchanged. It costs a steady 3.5% CPU on that card.
- Scripts: `compare.py`, `big.py`, `timing.py`.
- Output: `table_out.txt` (19,806 of 20,000 rows) and `big_table_out.txt` (98,945 of 100,000), all certified; 0 cell-by-cell rows on any card. `timing_summary_out.txt`: pool-009 CPU old 2.69, 2.72, 2.75 s and new 2.78, 2.86, 2.83 s.

Other numbers in the invariance summary:

| Claim | Script | Output |
|---|---|---|
| Per-card table: max \|dP\| on 20k and 100k rows, PIT max \|dcdf\|, max err, ms per row | `summary_table.py` | `summary_table_out.txt` |
| Total CPU 48.5 s → 40.1 s (ratio 0.827) | `timing_summary.py` | `timing_summary_out.txt` |
| Same window, scan sequence, panels and kinks on every row; roots agree to 1.7e-21; no flags or warnings | `compare.py`, `big.py` | `table_out.txt`, `big_table_out.txt` |
| All 12 card hashes match their admission records; argmax never flips | `compare.py` | `table_out.txt` (`hash ok all`, `flip` column) |
| Effect on the printed K1, oracle-G0 and admission statistics (e.g. K1 SU 3e-14, G0 calibration z 4e-15) | `deltas.py` | `deltas.txt` |

### Adversarial verifier

**Verdict: fail.** Every audit repro is now correct, but two remaining gaps (ADV-1, ADV-2) give silently wrong rows on synthetic cards that pass `Instance.validate`. Both gaps also exist in the old oracle, and neither is reachable on the admitted cards.

```bash
A=$R/adversarial
F='Warning\|parts = \|the requested\|underestimated\|integration interval'
uv run python $A/numerics/hidden_mode_repro.py 2>&1 | tee $A/out_hidden_mode_repro.txt
uv run python $A/numerics/hidden_mode.py > $A/out_hidden_mode.txt 2>&1
uv run python $A/hidden_mode_compare.py > $A/hidden_mode_compare_out.txt
uv run python $A/numerics/synthetic_narrow_peak.py 512,2048,8192 0.06,0.0137,0.031 2>&1 | tee $A/out_synthetic_narrow_peak.txt
uv run python $A/n3_err_honesty_new.py pool-003 pool-007 pool-009 pool-013 2>&1 | tee $A/out_n3_err_honesty_new.txt
uv run python $A/vnumerics/n3_tworoots.py 2>&1 | tee $A/out_n3_tworoots.txt
uv run python $A/vnumerics/n5_new.py 2>&1 | tee $A/out_n5_new.txt
uv run python $A/numerics/fpe_diag.py 2>&1 | tee $A/out_fpe_diag.txt
uv run python $A/n6_rerun.py 2>&1 | tee $A/out_n6_rerun.txt
uv run python $A/three_roots.py 2>&1 | tee $A/out_three_roots.txt                # + three_roots_rows.npy
uv run python $A/three_roots_verify.py 2>&1 | tee $A/out_three_roots_verify.txt  # reads three_roots_rows.npy
uv run python $A/three_roots_scan.py 2>&1 | tee $A/out_three_roots_scan.txt
uv run python $A/far_mode_sweep.py > $A/out_far_mode_sweep.txt 2>&1
uv run python $A/batch_mix.py 2>&1 | tee $A/out_batch_mix.txt
uv run python $A/batch_mix2.py 2>&1 | tee $A/out_batch_mix2.txt
rm -f $A/fuzz.jsonl $A/out_fuzz.txt
for s in 0 1000 2000; do uv run python $A/fuzz.py $s $((s+1000)) $A/fuzz.jsonl >> $A/out_fuzz.txt 2>&1; done   # 4.5 to 7.5 min each
uv run python $A/vnumerics/n5_precise.py 2>&1 | tee $A/out_n5_precise.txt
uv run python $A/n2_adversarial.py 2>&1 | tee $A/out_n2_adversarial.txt
timeout 580 uv run python $A/kink_reach.py 2>&1 | tee $A/out_kink_reach.txt     # the recorded run stopped here after 2 instances
uv run python $A/kinks_fix_trial.py 2>&1 | tee $A/out_kinks_fix_trial.txt
uv run python $A/kinks_fix_admitted.py 2>&1 | grep -v "^PATCHED\|^production" | tee $A/out_kinks_fix_admitted.txt
uv run python $A/n3_nodecheck_detail.py 2>&1 | tee $A/out_n3_nodecheck_detail.txt
uv run python $A/comb_row.py 2>&1 | tee $A/out_comb_row.txt                     # ~5 min, ~12 GB peak memory
uv run python $A/comb_truth.py 2>&1 | tee $A/out_comb_truth.txt
uv run python $A/fuzz_diag.py 2>&1 | tee $A/out_fuzz_diag.txt                   # reads fuzz.jsonl
uv run python $A/fuzz_diag2.py 2>&1 | tee $A/out_fuzz_diag2.txt
uv run python $A/step_feature.py 2>&1 | grep -v "$F" > $A/out_step_feature.txt  # ~1 min
uv run python $A/step_debug.py 2>&1 | grep -v "$F\|T = \|Tp = " | tee $A/out_step_debug.txt
uv run python $A/step_floor.py 2>&1 | tee $A/out_step_floor.txt                 # ~3 min
uv run python $A/step_verify.py 2>&1 | grep -v "$F" | tee $A/out_step_verify.txt
uv run python $A/old_vs_new.py 2>&1 | tee $A/out_old_vs_new.txt
```

`debug_z16.py` is the verifier's debugging script for the z16 rows of `batch_mix.py`; its output was not kept.

**ADV-1 (major).** The kink finder misses roots in cells that show a sign change (the same gap as RV-1, found independently). A Laplace child's residual can have 3 roots in one cell of the 129-point kink grid; bisection finds one, and the `hides` test never looks at the other two. The node check catches some of these rows but misses a narrow dip between Kronrod nodes. Not a regression, and not reachable on admitted cards.
- Scripts: `three_roots.py`, `three_roots_scan.py`, `three_roots_verify.py`, `kinks_fix_trial.py`, `kinks_fix_admitted.py`, `kink_reach.py`.
- Output:
  - `out_kinks_fix_trial.txt`: 64 silent rows of 2,904 with the production finder (worst |dP| 7.3e-8). With the trial fix (bisect a sign-change cell whenever its TV bound exceeds |r(a)| + |r(b)|): 0 silent, 0 flagged, worst 7.8e-12.
  - `out_three_roots_scan.txt`: per-setting counts; the worst row is sd_c = 3, A = 0.05, w = 0.01, δ = 2e-4, with err 1.2e-11.
  - `out_three_roots_verify.txt`: the silent rows are off by 1.1e-8 to 2.1e-8, with err 3e-12 to 2.3e-11 and no warning, and `checked_class_probs` accepts them. Quad and Gauss-Legendre truths agree to at most 3.3e-16, and the reference agrees with them to at most 4.6e-15. Production with all 3 roots inserted is exact (at most 4.4e-16), and the pre-hardening oracle gives the same wrong P.
  - `out_kinks_fix_admitted.txt`: the trial fix leaves kinks and P bit-identical on pool-003, -007 and -013.
  - `out_kink_reach.txt`: 0 missed roots on 4,000 SCM rows of 2 generated cards with multi-unit Laplace mlp children.

**ADV-2 (major).** The N2 resolution rule bounds how far a residual moves per cell, not how wide a feature is. A sharp step whose residual change stays below `tv_frac` noise scales is never bisected and gets no panel edge, and K15 − G7 does not see it.
- Scripts: `step_feature.py`, `step_verify.py`, `step_debug.py`, `step_floor.py`; for the fuzzer case `fuzz.py`, `fuzz_diag2.py`, `old_vs_new.py`.
- Output:
  - `out_step_feature.txt`: 469 of 2,320 rows silent; the worst is a Laplace target with a = 0.99, r = 4, b = 1e6, c = 0.3: |dP| = 3.4e-4 with err 1.1e-16.
  - `out_step_debug.txt` (last 15 lines): that row's step panel has K = G exactly while its mass is off by 3.6e-3 relative.
  - `out_step_floor.txt` and `out_step_verify.txt`: at exactly the generator's 0.05 sharpness floor (Laplace target, a = 0.5, r = 0, b = 80, c = 0.42), |dP| = 5.4e-5 with err 3.6e-12; `checked_class_probs` accepts it. The Gauss-Legendre truth agrees with the reference to 1.1e-16, and production with `panels=512` is right to 7.5e-12.
  - `out_fuzz.txt`, `out_fuzz_diag.txt` and `out_fuzz_diag2.txt`: fuzz seed 1996 row 2 is off by 1.23e-9 against err 8.4e-11 (Gauss-Legendre truth; the reference agrees with it to 4.4e-16). The error sits in one fine panel that holds an unresolved tanh transition.
  - `out_old_vs_new.txt`: that fuzz row is a regression (old oracle 3.8e-15, new 1.2e-9). The step rows were wrong in the old oracle too.

**ADV-3 (minor).** One row that raises still aborts the whole batch: rows whose window certificate fails after 12 doublings (RuntimeError) and sub-ulp-sharp rows (FloatingPointError).
- Scripts: `batch_mix.py`, `batch_mix2.py`.
- Output: `out_batch_mix.txt` (pool-000 with children consistent with z_y = 1e5 raises RuntimeError; 511 normal rows lost) and `out_batch_mix2.txt` (pool-035 at z16 = 1e17 raises FloatingPointError; at z16 = 1e12 the row is flagged with err = inf and the normal rows stay within 3.3e-16).

**ADV-4 (minor).** One cap-hitting row inflates the cost of its whole chunk, since every row inherits its extra panel edges.
- Scripts: `comb_row.py`, `comb_truth.py`.
- Output: `out_comb_row.txt` (31 normal rows alone: 0.33 s and 114 MiB; with the bad row: 63 s and 11,701 MiB; 127 normal rows plus the bad row: 223 s and 12,188 MiB; normal rows unchanged to 2.2e-16) and `out_comb_truth.txt` (the bad row matches a closed form to 1.3e-14).

**ADV-5 (minor).** The Kronrod-node backstop is blind to a missed root that lies between a panel edge and the first Kronrod node.
- Scripts: `n3_err_honesty_new.py` (kink insertion switched off in-process on the audit rows), `n3_nodecheck_detail.py`.
- Output: `out_n3_nodecheck_detail.txt` (pool-013 row 451: root at 0.99928 of its panel, first node at 0.00427 from each edge; true error 6.8e-9, err 2.2e-16, not flagged) and `out_n3_err_honesty_new.txt` (flagged: 391 of 456 rows on pool-013, 555 of 576 on pool-007, 400 of 546 on pool-003).

**ADV-6 (minor).** The reference oracle, used as truth in the new tests, is still not robust.
- Scripts: `n6_rerun.py`, `fuzz_diag.py`, `step_verify.py`, `numerics/synthetic_narrow_peak.py`.
- Output:
  - `out_n6_rerun.txt`: of the 102 audit rows where the old reference raised, the 92 OverflowError rows now return (agreeing with production to 1.1e-14). 10 still raise: 2 former ValueError rows now raise AssertionError, and 2 AssertionError and 6 RuntimeError rows remain.
  - `out_fuzz_diag.txt`: on fuzz seed 1535 row 10 the reference is off by 6.5e-9 with rel_err 1.8e-11 and no flags, while production is exact.
  - `out_step_verify.txt`: on two step rows the reference is off by 1.0e-6 and 4.7e-7 with rel_err about 1e-14.
  - `out_synthetic_narrow_peak.txt`: at b = 8192, centre 0.0137, the reference gives 0.999806 against a truth of 0.999903.

**ADV-7 (note).** Rows far from the prior mean hit a precision floor: the log prior is evaluated as logpdf(z − mu), and err slightly under-reports the resulting error while staying within budget.
- Script: `vnumerics/n5_precise.py`.
- Output: `out_n5_precise.txt`. pool-035 with z16 = 1e6 and mu − thr = −20,000 gives |dP| = 4.4e-9 against err 2.6e-9 and no warning. With mu − thr = 1e5 the row raises RuntimeError.

**ADV-8 (note).** All of the requested audit repros are fixed: they are now correct or raise. The "before" numbers come from the audit's committed outputs (`numerics/hidden_mode_out.txt`, `numerics/synthetic_narrow_peak_out2.txt`, `verify/numerics/n3_tworoots_out.txt`, `numerics/fpe_diag_out.txt`).
- N1: `out_hidden_mode.txt` and `hidden_mode_compare_out.txt` (224 rows, 0 with |dP| > 1e-9 against 14 before, max 8.55e-15; 0 reference exceptions against 128 before); `out_hidden_mode_repro.txt` (P = [0, 1], err 5.9e-19); `out_far_mode_sweep.txt` (846 rows, 0 silent, worst 1.06e-13).
- N2: `out_synthetic_narrow_peak.txt` (9 of 9 correct to at most 1.3e-15) and `out_n2_adversarial.txt` (71 of 71 ok, spikes up to b = 1e17).
- N3: `out_n3_tworoots.txt` (0 of 160 rows miss a root, against 34 before).
- N5: `out_n5_new.txt` (10 sharp conflicting rows all return; normal rows in the same batch change by at most 1.4e-17) and `out_fpe_diag.txt` (finite P with err 2.6e-13). The largest gap to that file's brute force, 6.9e-9 at z16 = 1e6 and mu − thr = 20,000, is above err (5.5e-9), but the naive brute force carries rounding noise there; against the precise truth in `out_n5_precise.txt` the row is off by 6.9e-10, within err (ADV-7).
- N6: `out_n6_rerun.txt` (see ADV-6).
- Fuzzer: `out_fuzz.txt` (3,000 cards, 60,000 rows, 2 candidates; `fuzz.jsonl` holds them), analysed in ADV-2 and ADV-6.

### Implementer

The implementer's report cites these numbers:

```bash
I=$R/implementer
uv run python $I/diag.py 5000                                   # diag_out.txt (b3782e1 oracle)
REPS=5 uv run python $I/timing.py before_final orig > $I/t_before.txt   # + out_before_final.npz
REPS=5 uv run python $I/timing.py after_final > $I/t_after.txt          # + out_after_final.npz
uv run python $I/timing_compare.py > $I/timing_compare_out.txt
uv run python $I/gen_diag.py 2000                               # gen_diag_out.txt
uv run python $I/synthetic_narrow_peak.py 32,64,128,256,512,2048,8192 0.06,0.01,0.03,0.0137 2>&1 | awk '{print $1,$2,$3,$7,$8,$NF}'   # synthetic_narrow_peak_out.txt
uv run python $I/sweep.py 1:2,1:4,2:2,2:4,2:8,0.5:2             # sweep_out_first.txt (earlier sweep.py)
uv run python $I/sweep.py 1:2,2:2,2:4,2:8,1:8                   # sweep_out.txt
uv run python $I/sweep_exp.py 1:2,2:2,1:4                       # sweep_exp_out.txt
uv run pytest -q -p no:cacheprovider --durations=40 > $I/suite1.txt 2>&1   # an earlier run, before the last test edits: 207 passed
uv run pytest -q -p no:cacheprovider > $I/suite2.txt 2>&1                  # final: 218 passed
```

| Claim | Script | Output |
|---|---|---|
| CPU seconds per card on 5,000 SCM rows, before → after (e.g. pool-007 3.375 → 2.188 s); P differs by at most 1.0e-15; max err 6.7e-16 | `timing.py`, `timing_compare.py` | `t_before.txt`, `t_after.txt`, `timing_compare_out.txt` |
| Generated configs: binary, three_class and regression unchanged; sharp 0.88 → 4.06 s; heavy 1.52 → 1.45 s | `gen_diag.py` | `gen_diag_out.txt` |
| `tv_frac` = 0.5 costs about 8.7× the old time on sharp, against 4.5× at 1.0 | `sweep.py`, `gen_diag.py` | `sweep_out_first.txt` (7.66 s and 4.00 s), `gen_diag_out.txt` (0.88 s) |
| With the defaults, no narrow-peak row under-reports above 1e-12 (56 cases); with `panel_tv` 4 or 8, one row under-reports at 1.4e-10 to 3.7e-10 | `sweep.py` | `sweep_out.txt` |
| Narrow-peak card on the final code: exact to at most 1.7e-12 for b up to 8192 (sharper spikes, up to b = 1e17, are in ADV-8) | `synthetic_narrow_peak.py` | `synthetic_narrow_peak_out.txt` |
| Full suite: 218 passed, 1 deselected; the two sharp-config tests take 46 to 49 s each | pytest | `suite2.txt`, `suite1.txt` (durations) |
| Admitted-card window slack and per-child slope ratios before the fix | `diag.py` | `diag_out.txt` |
| Audit repros on the new code (224 hidden-mode rows at most 8.6e-15; 0 of 160 two-root rows miss a root; the audit's N5 rows (z16 up to 1e4) within 1e-11; admitted cards vs the reference at most 6.7e-16) | the verifiers' reruns | ADV-8 outputs, `review/pytest_s_out.txt` |

### Numbers in round 1 that no script prints

| Source | Number | How it was obtained |
|---|---|---|
| RV-1 | 15 of 21 z0 values silent at δ = 5e-5, with \|dP\| from 2.5e-8 to 3.6e-8 | Count over the δ = 5e-5 rows of `three_roots_check_out.txt`: 15 rows have finite err and \|dP\| > max(err, 1e-10). 13 of them lie in 2.5e-8 to 3.6e-8; the other two are 8.4e-9 and 3.0e-10, so the stated range covers 13 of the 15 |
| RV-1 | sd/max\|f'\| = 0.2 | f' = sech²(εz) − 2 sech²((z − z0)/δ) lies in [−1, 1], with sd 0.2 |
| RV-6 | About 1.2 GB per array | 512 × 20,000 × 15 × 8 bytes |
| INV-1 | 95% upper bound of about 2.5e-5 per row | 3/120,000 (rule of three, 0 events) |
| INV-1 | A total \|dP\| of about 18 to move a K1 SU at n = 20,000 by 0.005 | Verifier's arithmetic |
| Invariance summary | SU moves by at most about 700·δ ≈ 1e-12 (C1-acc) and 0.41·δ (C1-ll); KS p by about 3e-13; closures and h/se by about 1e-11; worst-case 1.2e-9 per row in log Q[y]; a printed digit flips with chance about 1e-9 | Verifier's bounds with δ = 1.22e-15; the measured values are in `deltas.txt` |
| Invariance summary | 17% less CPU in total; worst card 3.5% slower | 1 − 0.827 and pool-009's ratio 1.035 in `timing_summary_out.txt` |
| INV-4 | The smallest margin among the non-admitted candidates is about 1e9 times the measured P perturbation | 0.018 against the bound of about 1e-11 on closure changes |
| ADV-2 | A 0.025-wide bump inside a 3.5-wide uniform panel | Step width ≈ 2/b with b = 80; panel width from the row's hull |
| ADV-2 | The step sits 2.3e-3 inside a panel edge, before the first Kronrod node | From the step panel and node offsets printed in `out_step_debug.txt` |
| ADV-2 | The fuzz row's tanh transition is 22 times narrower than its panel | Verifier's arithmetic on the child parameters and panel printed in `out_fuzz_diag2.txt` |
| ADV-7 | z − mu rounds to multiples of ulp(2e4) ≈ 3.6e-12, about 3e-7 nats of noise | Arithmetic, stated in the docstring of `vnumerics/n5_precise.py` |

---

## Hardening round 2: verification evidence

Round 2 hardened the oracle against the round-1 verifiers' findings, in two steps, and each step was checked by three verifiers with their own scripts:

- **Round 2** (the implementer's code, called r2 below) was checked by the verifiers in `verify/`:
  - **Invariance:** on SCM rows of the 12 admitted cards, are the answers unchanged against round 1, at similar speed? Verdict: pass (3 notes).
  - **Adversarial:** rerun every round-1 breaker and audit repro, then attack the new rules. Verdict: fail (3 major, 2 minor, 3 notes).
  - **Review:** re-derive the bounds, check the strict paths, revert one rule at a time, run the full suite. Verdict: fail (1 major, 2 minor, 1 note).
- **Round 2-b** (the fixes for those findings, called r3 below) was checked by the verifiers in `verify-b/`, with the same three briefs:
  - **Invariance:** pass (1 minor, 3 notes).
  - **Adversarial:** fail (2 major, 2 minor, 2 notes).
  - **Review:** fail (1 major, 2 minor, 3 notes).

The verdicts and problems come from the round-2 workflow journal (one `result` record per verifier, with `pass`, `summary` and `problems`). Problem IDs follow the order of each verifier's problem list: RV2-, INV2- and ADV2- for `verify/`, RVB-, INVB- and ADVB- for `verify-b/`. The implementers' own scratch scripts (round 2 and round 2-b) are not part of this package.

| Path in `hardening/round2/` | Contents |
|---|---|
| `verify/invariance/` | r2 against r1 (607a198) and r0 (b3782e1) on 120,000 SCM rows per admitted card and path: answers, code paths, err, timing, profiles, generated cards |
| `verify/adversarial/` | Round-1 breakers and audit repros rerun on r2, and new attacks (`new/`): block size 0, hidden bump from many children, precision floor, NaN floor, memory, sharp-unit fuzzer |
| `verify/review/` | The hidden prior mode, revert-one-rule tests, cap checks, steep Laplace children, err on 200,000 rows per card, the full suite |
| `verify-b/invariance/` | r3 against r1, r0 and r2 on 120,000 SCM rows per card and path, fast-path margins, timing, a profile |
| `verify-b/adversarial/` | Round-1 breakers (`r1/`) and round-2 breakers (`r2/`) rerun on r3, and new attacks (`new/`): plateau beside spikes, minority components, zone overflow, memory |
| `verify-b/review/` | The tanh offset round-off probe, a fix trial, revert-one-rule tests, strict paths, the full suite |
| `gitsrc.py`, `r2.patch` | Rebuild any of the four code states at run time |

### Code states

| State | Code | Where the package gets it |
|---|---|---|
| r0 | b3782e1, the audited oracle | `git show` |
| r1 | 607a198, round 1 | `git show` |
| r2 | Round 2: the implementer's code, never committed | r3 with `r2.patch` applied |
| r3 | Round 2-b: the working tree this folder was packaged with | git blob ids in `gitsrc.R3_BLOBS` |

- **r2 and r3 differ in four files:** `bottomless/oracle.py`, `tests/test_oracle.py`, `tests/test_oracle_hardening.py` and `docs/oracle-note.md`. `r2.patch` (83 KB) is the unified diff from r3 to r2 for those four. It was made from the round-2 review verifier's `git diff 607a198`, taken when that verifier started.
- **r3 differs from 607a198 in nine files** (`analysis/oracle_g0.py`, `bottomless/families/interactions.py`, `bottomless/oracle.py`, `docs/oracle-note.md`, `harness/scorer.py`, and four test files). `gitsrc.py` reads them from the git object store once that code is committed. Until then it reads the working-tree file, if the file is still that blob.
- **Checked while packaging, byte for byte after CRLF to LF:**
  - r2's oracle equals both verifiers' snapshots (`oracle_r2_snapshot.py`; `round3/oracle_r2.py` with the absolute import);
  - r3's oracle equals `oracle_r3_snapshot.py`;
  - r0 and r1 equal every copy the verifiers made;
  - `gitsrc.snapshot("r2")` and `gitsrc.snapshot("r3")` match the two review verifiers' scratch trees file for file (62 files each).
- **Which outputs ran on which state:** everything in `verify/` ran on r2, and everything in `verify-b/` ran on r3. Scripts that import `bottomless` get whatever is checked out, so `verify/` outputs reproduce exactly only on r2's code. This recipe runs the scripts on a snapshot plus this folder, with the repo's environment:

```bash
S=<an empty scratch folder>; REPO=$(pwd)
uv run python analysis/oracle_audit/hardening/round2/gitsrc.py snapshot r2 $S    # r2 is rebuilt from r3, so run this in the repo
mkdir -p $S/analysis && cp -r analysis/oracle_audit $S/analysis/
cd $S && export PYTHONPATH=$S GIT_DIR=$REPO/.git    # the copy's packages win over the editable install; git finds the commits
uv run --project $REPO --no-sync python analysis/oracle_audit/hardening/round2/verify/<folder>/<script>.py ...
```

  Inside such a snapshot, the r0 and r1 loaders work, but the r2 and r3 loaders work only once r3 is committed (they need r3's text). No `verify/` script loads r2 or r3 that way. `verify/review/revert_driver.py` builds its own r2 snapshot, so run it from the repo.

### How to run

From the repo root, in bash, single-threaded:

```bash
R=analysis/oracle_audit/hardening/round2
R1A=analysis/oracle_audit/hardening/round1/adversarial
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONIOENCODING=utf-8
```

- **Paths.** The scripts find the repo from their own location. They write outputs next to themselves, or wherever the command redirects them.
- **Wrappers.** `verify/adversarial/run.sh <script> <out> [args]` runs a script single-threaded from the repo root and appends `EXIT <rc> after <s> s`. `verify-b/adversarial/run.sh` does the same and appends `# exit=<rc> wall=<s>s`. Paths are relative to the repo root.
- **Round-1 scripts.** Both adversarial verifiers reran most of round 1's breakers unchanged, so those commands point at `round1/adversarial/`. Those packaged scripts differ from the copies the verifiers ran only in the round-1 path edits.
- **Appending scripts.** Some scripts append to their output: `inv.py` (`INV_OUT`, default `results.jsonl`), `timing.py` (`TIMING_OUT`), `margins.py` (`margins.jsonl`), and `fuzz.py` (the `.jsonl` named on its command line). Delete the old file before a rerun.
- **Gitignored intermediates.** Some intermediates are gitignored, so they must be regenerated first:
  - `verify/invariance/arrays/` and `verify-b/invariance/arrays/`: `inv.py` writes `<card>_<n>_<path>.npz` there. Run `mkdir -p` first: the scripts do not create the folder. `err_quantiles.py`, `pool009_top_err.py` and `err_tail.py` read these files.
  - `round1/adversarial/three_roots_rows.npy`: round 1's `three_roots.py` writes it, on 607a198's code (round 1's recipe). `verify-b/adversarial/r1/three_roots_verify.py` reads it: these are round 1's silent rows.
  - `verify-b/adversarial/r1/three_roots_rows_new.npy` (written by the adapted `three_roots.py`; nothing reads it) and `verify/adversarial/fuzz_diag_*.npz` (nothing reads them).
- **Determinism.** Timings and the `cpu`, `wall`, `sec` and `peak` fields depend on machine load. Every other number is deterministic: the streams come from `bottomless.seeds.rng(PUBLIC_TEST_KEY, ...)` or `np.random.default_rng(<small int>)`, and the synthetic cards are written out in the scripts.
- **Memory.** A few runs use a lot of memory, and that is what they measure:
  - `verify/adversarial/new/mem_many.py 512` peaks at about 1.9 GB;
  - `verify-b/adversarial/new/mem_zone_rows.py` peaks at about 1 GB;
  - `verify-b/adversarial/new/zone_inf.py` peaks at about 1 GB on its `W = 3e6` row.

### Secrets check

Every packaged file was searched, and the scripts' imports and file reads were checked:

- **Secrets.** No script reads `private/master_seed`, calls `load_master_key`, or opens `.env`. A search across `round2/` finds nothing for these names, `api_key`, the provider token variable names, or `private/`.
- **64-hex strings.** The only ones are sha256 file hashes of `bottomless/oracle.py`, `scm.py`, `components.py` and `tests/reference_oracle.py`, in `verify-b/adversarial/hashes_start.txt` and the round 2-b invariance records.
- **Key-derived streams.** Every one uses `PUBLIC_TEST_KEY`. Instances come from `instances/*.json`, from `make_instance(PUBLIC_TEST_KEY, ...)` (`verify/invariance/gen_check.py`), or from synthetic cards built in the scripts.
- **Master key.** No script used it, so nothing was withheld for that reason. INV2-3 notes that the generation path under the master seed was not rerun; that is the researcher's call.
- **Scratch paths in outputs.** Some recorded outputs contain the verifiers' scratch paths in warnings, tracebacks or profiles. They are left as recorded and contain no secrets:
  - `verify/adversarial/out_{kink_cap,n2_adversarial,precision_floor,sfuzz_diag2_203,sfuzz_diag3_203,sfuzz_diag3_497,step_verify}.txt`;
  - `verify/review/steep_laplace2_out.txt`;
  - `verify-b/adversarial/r2/out_kink_cap.txt`;
  - `verify-b/invariance/prof_out.txt`.

### What changed while packaging

The scripts are the verifiers' final versions, copied unchanged except for the following. No computation changed.

1. **Absolute paths replaced with script-relative ones.** The repo root, `tests/`, `instances/` and round 1's `numerics/` folder are now computed from `__file__`, adding `import os` where needed. This applies to:
   - `verify/invariance/{inv,timing,gen_check,prof,sanity,sanity2}.py`;
   - `verify/review/{caps_check,hidden_prior_mode,hpm_confirm,hpm_diag,hpm_fix_trial,hpm_laplace,hpm_sweep,hpm_tune,invariance,steep_laplace}.py`;
   - `verify/adversarial/new/{batch_abort,comb_mixed,comb_why,conflict_sweep,mem_many,mem_wide,mem_wide2,mem_wide3,n3_backstop,nan_floor,nan_floor_r1,sfuzz_diag2,sfuzz_diag3}.py`;
   - `verify-b/invariance/{inv,timing,margins,prof}.py`;
   - `verify-b/review/{fix_trial_check,unit_shift_sweep}.py`;
   - `verify-b/adversarial/new/wide_block_boundary.py`, which now imports `pieces_skip` from `verify/adversarial/new/`.
   - `comb_mixed.py` and `comb_why.py` now read `round1/adversarial/comb_row.py`. They execute its first part, whose repo-root line is then computed from their own location; that line is harmless, because `bottomless` is installed in the project environment.
2. **Old and patched code from git** (`gitsrc.py`). The verifiers' copies are replaced by loader modules of the same name, in the same place:
   - `verify/invariance/oracle_r{0,1}.py`, `verify/review/oracle_{b3,r1}_mod.py` and `verify/adversarial/old/oracle_r1.py`;
   - `verify-b/invariance/oracle_r{0,1,2}.py` and `verify-b/review/oracle_r2.py`. These are r0, r1 and r2, with `from .scm import Instance` made absolute as in the copies. `verify-b/invariance/inv.py --r2` and `verify-b/review/unit_shift_sweep.py` load the r2 snapshot from their own folder instead of the implementer's `round3/` folder.
   - `verify-b/review/oracle_fix_trial.py`: r3 with the review verifier's two-line fix trial.
3. **Revert drivers.** `verify/review/revert_driver.py` and `verify-b/review/revert_driver.py` build their scratch repo with `gitsrc.snapshot` (r2 and r3 respectively) in a temporary folder and remove it at the end. In the original runs the copy was a `cp -r` of the working tree, which matches the snapshot file for file. The round 2-b outputs end with a `done` line, which the verifier's shell added.
4. **Round 2-b's adapted round-1 scripts** (`verify-b/adversarial/r1/`). These are the verifier's versions: `compat.py` adapts round 1's `kinks()` calls to the new signature. In addition:
   - `three_roots.py` saves `three_roots_rows_new.npy` next to itself.
   - `three_roots_verify.py` reads round 1's rows from `round1/adversarial/three_roots_rows.npy`; the verifier had copied that file into its folder. It gets `oracle_old` (b3782e1) from `round1/`.
   - `step_verify.py` imports `step_feature` from `round1/adversarial/`.
5. **Round 1's scripts are not copied.** The round-2 adversarial verifier ran its `r1/` folder, a `cp -r` of the round-1 verifier's folder that is byte-identical to the originals. The round 2-b verifier did the same for the unchanged scripts, and its `r2/` copies of the round-2 scripts differ from `verify/adversarial/new/` only in absolute paths. The commands below therefore point at `round1/adversarial/` and `verify/adversarial/new/`. There are two exceptions:
   - `verify/adversarial/fuzz_diag.py` is round 1's packaged `fuzz_diag.py`, with the repo path one level deeper, so that it reads round 2's `fuzz.jsonl` next to it. The verifier had swapped that file into its copy.
   - `verify/adversarial/r1/vnumerics/n3_tworoots_r2.py` is the verifier's port of round 1's `n3_tworoots.py`. It imports `vcommon` from `round1/adversarial/vnumerics/`.
6. **Transcribed inline commands.** These are new files.
   - `verify/invariance/paths_summary.py` and `verify/adversarial/hidden_mode_count.py`: their outputs were made by running them, and equal the verifiers' terminal output.
   - `verify/invariance/{err_quantiles,pool009_top_err}.py` and `verify-b/invariance/err_tail.py`: these need the gitignored arrays, and `pool009_top_err.py` also needs r2's internals. Their outputs are recovered (item 7). `err_quantiles.py` and `err_tail.py` reproduce them on the verifiers' arrays.
   - `verify-b/review/{strict_check,fix_trial_farmode}.py`: the verifier had saved their outputs with `tee`, and a rerun on r3 reproduces them.
7. **Recovered stdout.** These scripts printed only to the terminal. Their output was copied from the session transcripts, and each file starts with two `#` lines that name the source and the command.
   - `verify/invariance/{sanity,sanity2,prof,err_quantiles,pool009_top_err}_out.txt`
   - `verify/review/hpm_diag_out.txt`
   - `verify/adversarial/{out_comb_why,out_mem_wide3,out_test_oracle_hardening}.txt`
   - `verify-b/invariance/{err_tail,prof}_out.txt`
8. **Tables made by running the packaged scripts** on the packaged records: `verify/invariance/{table,ttable,final}_out.txt`. `final_out.txt` equals the verifier's last terminal output. `verify-b/invariance/table.py` reproduces `table_all.txt`.
9. **`verify/adversarial/out_rev_three_roots.txt`** has had 1,640 repeated four-line scipy `IntegrationWarning` blocks removed. That takes it from 756 KB to 5 KB; no other line changed. The same filter on a fresh run is `grep -v -e IntegrationWarning -e 'the requested tolerance from being achieved' -e '^  underestimated\.$' -e '^  parts = \[integrate\.quad'`.
10. **Drivers.**
    - The `uv run --project` path in `verify/invariance/{driver,driver2,tdriver,tdriver2}.sh` and `verify-b/invariance/driver.sh` is now `$(git rev-parse --show-toplevel)`.
    - Both `run.sh` wrappers take repo-relative paths.
    - `verify-b/adversarial/r2_driver.sh` now runs the scripts in `verify/adversarial/new/`.
11. **Line endings.** All copied files are LF.

Some scripts changed between runs, or a run was cut short. The packaged scripts are the final versions. These outputs differ from what a rerun prints:

- **`verify/adversarial/new/sharp_fuzz.py` had three versions.** Only the card generation is shared between them.
  - **First truth:** a ±40 sd window, a 40,001-point root grid, and edges at unit centres ± 2^k/|W| for k ≥ −3. It made `sfuzz_old/out_sharp_fuzz_{5,85,165,265,365}.txt`, plus `out_sfuzz_diag_{189,203}.txt`, `out_sfuzz_diag2_{189,203}.txt` and `out_sfuzz_diag3_203.txt`, which import it.
  - **Second truth:** the window doubled up to 640 sd until the certified tail is negligible, a 400,001-point grid, and k ≥ −6. It made `sfuzz_old/out_sharp_fuzz_{465,545}.txt`, `out_sfuzz_diag_{189b,203b,497}.txt`, `out_sfuzz_diag3_497.txt` and `out_sfuzz_product_497.txt`.
  - **Final truth:** adds graded edges around linear and product children's residual roots and vertex. It made `out_sharp_fuzz_{0,...,500}.txt` and `out_sfuzz_diag_c_*.txt`.
- **Cut short by `timeout`.** Several runs stopped before their last progress line:
  - `verify/adversarial/out_fuzz_{0,1000,2000}.txt` stopped at the 595 s timeout. The later runs `out_fuzz_{500,750,1675,2750}.txt` filled most of the gap (see ADV2 below).
  - `verify/adversarial/out_sharp_fuzz_*.txt` likewise stopped at the timeout after 20 or 40 cards each.
- **`verify/adversarial/out_step_verify.txt`** is round 1's `step_verify.py` on r2. Its third case crashes because no silent position is left; round 2-b's adapted copy prints a message instead.
- **`verify/adversarial/out_batch_mix2.txt` and `verify-b/adversarial/r1/out_batch_mix2.txt`** start with `batch_mix.py`'s output, because `batch_mix2.py` imports it. A rerun does the same.
- **`verify/invariance/`'s first 100k drivers were stopped** (by the verifier) after five cards (`log_100k_class.txt`, `log_100k_pit.txt`). `driver2.sh` then ran pool-006 to pool-035 (`log_100k_*_b.txt`, `log_100k_*_c.txt`), so `results.jsonl` holds pool-006 at 100k twice, with identical values.
- **`verify-b/adversarial/new/out_minority_natural.txt`** came from a version with z0 = 1e-3 written into the script. The final script takes z0 as an argument, defaulting to 0, so `minority_natural.py 1e-3` reproduces that file, and `out_minority_natural_z0_*.txt` come from the final script. `out_minority_natural_diag.txt` ran on the earlier version as well.
- **`verify-b/adversarial/new/minority_product_gauss.py`** was given a `__main__` guard after its run, so that `summary_repro.py` can import it. A rerun prints the same output (checked while packaging).

### Skipped files

| File(s) | Size | Reason |
|---|---|---|
| `verify/invariance/arrays/*.npz` (50), `verify-b/invariance/arrays/*.npz` (48) | 0.09 to 11 MB each, about 565 MB in total | Gitignored per-row arrays; `inv.py` rewrites them |
| `verify/invariance/oracle_r{0,1}.py`, `oracle_r2_snapshot.py`; `verify-b/invariance/oracle_r{0,1}.py`, `oracle_r3_snapshot.py`; `verify/review/oracle_r1.py`, `oracle_r1_mod.py`, `oracle_b3_mod.py`; `verify/adversarial/old/oracle_r1.py`; `verify-b/adversarial/r2/oracle_r1.py` | 16.5 to 66 KB each | Copies of r0 to r3; loaded through `gitsrc.py` instead |
| `verify-b/review/oracle_fix_trial.py` | 66 KB | r3 plus two edited lines; the loader applies the same edits |
| `verify/review/copy/` (103 files), `verify-b/review/repo/` (64 files, including 2 `__pycache__` files) | 1.3 MB and 0.8 MB | The review verifiers' scratch trees. `gitsrc.snapshot` rebuilds them; the parts it does not cover (`real/`, `results/`, `controls/` in the round-2 copy) equal the repo's files |
| `verify/review/diff.patch` | 182 KB | `git diff 607a198` of the r2 working tree. `r2.patch` carries the same code state; rebuilding r2 from it was checked against the verifier's copy |
| `verify/review/r1_verifiers.txt`, `verify-b/review/journal_r2.txt` | 30 and 32 KB | Verifier reports printed from the workflow journals: the verifiers' inputs, not their outputs |
| `verify/adversarial/r1/` (107 files) | 6.7 MB | A `cp -r` of the round-1 verifier's folder, packaged in `round1/`. That includes round 1's outputs and the audit's `numerics/results/*.json`, which are byte-identical to `analysis/oracle_audit/numerics/results/`. Three files in it are new: `fuzz.jsonl.r2` equals the packaged `verify/adversarial/fuzz.jsonl`, `fuzz.jsonl.r1orig` is round 1's `fuzz.jsonl`, and the one new script, `vnumerics/n3_tworoots_r2.py`, is packaged |
| `verify-b/adversarial/r1/` except `compat.py`, `three_roots.py`, `three_roots_verify.py`, `step_verify.py` and the outputs | 6.0 MB | Unchanged copies of round 1's scripts, their audit results and `three_roots_rows.npy` (round 1's rows, gitignored); `three_roots_rows_new.npy` (gitignored output); `fuzz_{0,1980,3000}.jsonl` (empty: no candidates) |
| `verify-b/adversarial/r1/{kink_reach,kinks_fix_admitted}.py`, `r1/numerics/{kink_row42,compat}.py` | 1 to 3 KB | Adapted to the new `kinks()` signature but never run |
| The other 31 scripts in `verify-b/adversarial/r2/` | 0.2 MB | Copies of `verify/adversarial/new/` that differ only in absolute paths (checked); the commands use the packaged originals |
| `verify-b/adversarial/r2/ALLDONE`, `verify-b/adversarial/audit/` (empty) | 8 B | Completion marker, empty folder |
| `verify/invariance/smoke.jsonl` | 5.8 KB | Two 1,000-row smoke runs made before the main runs; nothing cites them |

Everything else was copied. The package is 317 files (106 Python and 8 shell scripts), 1.29 MB in total; the largest file is `verify/invariance/results.jsonl` (146 KB).

### Round 2: review verifier (`verify/review/`)

**Verdict: fail** (1 major, 2 minor, 1 note). The full suite gave 237 passed and 1 deselected in 414.6 s (`full_suite.log`).

```bash
W=$R/verify/review
(time uv run pytest -q -p no:cacheprovider > $W/full_suite.log 2>&1) 2>> $W/full_suite.log   # ~7 min
uv run python $W/hidden_prior_mode.py 2>&1 | tee $W/hidden_prior_mode_out.txt
uv run python $W/hpm_diag.py                                        # hpm_diag_out.txt (recovered)
uv run python $W/hpm_tune.py 2>&1 | tee $W/hpm_tune_out.txt
uv run python -W ignore $W/hpm_confirm.py 2>&1 | tee $W/hpm_confirm_out.txt
uv run python $W/revert_driver.py K1_bracket_once K2_mlp_mono_vacuous K3_product_no_vertex K4_kink_cap_unflagged N1_node_check_no_edges Z1_no_zones Z2_zone_cap_unflagged R1_variation_tv_only R3_fast_path_R0 R4_fast_path_always R5_depth_cap_unflagged > $W/revert_out_a.txt 2>&1
uv run python $W/hpm_laplace.py 2>&1 | tee $W/hpm_laplace_out.txt
uv run python $W/hpm_sweep.py 2>&1 | tee $W/hpm_sweep_out.txt
uv run python $W/err_scan.py pool-009,pool-035,pool-029,pool-007,pool-000,pool-002,pool-003,pool-004,pool-006,pool-008,pool-010,pool-013 200000 > $W/err_scan_out.txt 2>&1   # ~17 min: split the cards to stay under 10
uv run python $W/caps_check.py 2>&1 | tee $W/caps_check_out.txt
uv run python $W/steep_laplace.py 2>&1 | tee $W/steep_laplace_out.txt
uv run python $W/steep_laplace2.py 2>&1 | tail -30 | tee $W/steep_laplace2_out.txt
uv run python $W/revert_driver.py R2_no_prior_rise R6_refine_cap_unflagged I1_no_row_groups I2_no_work_cap I3_doublings_raise I4_eval_raises F1_no_round_off O1_offset_m S1_strict_ignored S2_scorer_optional > $W/revert_out_b.txt 2>&1
uv run python $W/large_r_rule.py 2>&1 | tee $W/large_r_rule_out.txt
uv run python $W/invariance.py pool-000,pool-002,pool-003,pool-004,pool-006,pool-007,pool-008,pool-009,pool-010,pool-013,pool-029,pool-035 20000 > $W/invariance_out.txt 2>&1
uv run python $W/hpm_fix_trial.py 2>&1 | tee $W/hpm_fix_trial_out.txt
```

**RV2-1 (major).** The fine stage never resolves the Gaussian prior's own scale, so the prior's mode can fall between Kronrod nodes and be lost silently. Far modes stretch the 40-nat hull, so the 32 uniform panels are about 180 prior SDs wide, and the mode at μ sits in the gap before a panel's first node. Not a regression: round 1 gives the same wrong P, and b3782e1 gives P = [1, 0]. Not reachable on SCM rows. Round 2-b fixed it (the prior walk and run edges; `test_prior_mode_between_kronrod_nodes_is_found`).
- Scripts: `hidden_prior_mode.py` (the card: N(0, 1) target and two Gaussian children with tanh mechanisms whose far modes sit near ±3000), `hpm_tune.py`, `hpm_confirm.py`, `hpm_diag.py`, `hpm_sweep.py`, `hpm_laplace.py`, `hpm_fix_trial.py`.
- Output:
  - `hpm_tune_out.txt`: D1 = 3000, D2 = 2836.5057, δ = 6 gives P = [0.514, 0.486] against truth [0.848, 0.152], err 5.69e-9, no warning. The panel is 182.45 wide, with μ at normalised position 0.1039.
  - `hpm_confirm_out.txt`: masses 2.5066 / 0.5878 / 0.5558 and truth P0 = 0.847746. `checked_class_probs` and `posterior(strict=True)` accept the row. Round 1 gives the same P (err 1.8e-11), and b3782e1 gives P = [1, 0].
  - `hpm_diag_out.txt`: for two tuning rows (D2 = 2000 and 2300), the panel holding 0 is 137.6 and 146.9 wide, with μ at normalised positions 0.092 and 0.319, and the output shows how err changes as that panel is split.
  - `hpm_sweep_out.txt`: 39 rows; 3 silent and 36 ok (`{'ok': 36, 'SILENT': 3}`).
  - `hpm_laplace_out.txt`: in the Laplace variant `checked_class_probs` raises on every row (err 2.2e-3 to 5.0e-2), so it is flagged, not silent.
  - `hpm_fix_trial_out.txt`: with edges at μ ± k·sd, P0 = 0.8477457608, exact.

**RV2-2 (minor).** Several load-bearing rules had no regression test: the |r| term of the Gaussian 1-nat rule, the prior-rise check, and the flags of four caps.
- Scripts: `revert_driver.py` (runs on an r2 snapshot), `large_r_rule.py`, `caps_check.py`.
- Output:
  - `revert_out_a.txt` and `revert_out_b.txt`: these 7 variants exit 0, so no test fails when the rule is reverted: `K4_kink_cap_unflagged`, `Z2_zone_cap_unflagged`, `R1_variation_tv_only`, `R3_fast_path_R0`, `R5_depth_cap_unflagged`, `R2_no_prior_rise`, `R6_refine_cap_unflagged`. The other 14 variants exit 1.
  - `large_r_rule_out.txt`: with the variation at T/s, P0 = 0.9999997 against truth 5.7e-11, with err 1.3e-11 and no warning.
  - `caps_check_out.txt`: each cap, when tight, sets err = inf with a warning.
  - Round 2-b added `test_gaussian_cell_rule_tightens_with_the_residual` and `test_caps_flag_the_row`. RVB-2 checks what they pin.

**RV2-3 (minor).** The edge-inclusive node check flags correct rows when a Laplace child is steep. This is a coverage loss, not a silent error. Round 2-b left it open.
- Scripts: `steep_laplace.py`, `steep_laplace2.py`.
- Output:
  - `steep_laplace_out.txt`: 21 of 40 rows are flagged at w = 1e8 and 25 of 40 at w = 1e10; round 1 flags none.
  - `steep_laplace2_out.txt`: per row, err with and without the edge terms, and P against a quad truth. The flagged rows are right to 2.2e-16.

**RV2-4 (note).** Two wording points in docs/oracle-note.md. The panel walk can leave up to about 3 noise scales per panel, not 2. The "e^17 times wider" sentence ignores the interior rise of up to 1 nat per factor. Round 2-b corrected both.
- Script: none (code reading). Commands: `uv run python -c "import sys; sys.path.insert(0, '$R'); import gitsrc; print(gitsrc.text('r2', 'bottomless/oracle.py'))" | sed -n 924,935p`, and the same with `docs/oracle-note.md`.

Other numbers in the review summary:

| Claim | Script | Output |
|---|---|---|
| class_probs and the PIT cdf bit-identical to round 1 on 20k rows per card; err 1.2e-14 to 3.2e-13 | `invariance.py` | `invariance_out.txt` |
| Largest err on 200,000 SCM rows per card is 1.45e-13 (pool-009); no row above 1e-12 or over budget | `err_scan.py` | `err_scan_out.txt` |
| 14 of the 21 reverts make a test fail | `revert_driver.py` | `revert_out_a.txt`, `revert_out_b.txt` |

### Round 2: invariance verifier (`verify/invariance/`)

**Verdict: pass** (3 notes). On every admitted card, r2's P and PIT cdf are bit-identical to r1 on 120,000 SCM rows per path. No row left the fast path or was flagged. Total CPU is 2.1% above r1 and 18% below r0.

```bash
V=$R/verify/invariance
mkdir -p $V/arrays; rm -f $V/results.jsonl $V/timing.jsonl          # inv.py and timing.py append
$V/driver.sh 20000 "class pit" 3 $V/log_20k.txt                       # inv.py per card and path, instrumented
$V/driver.sh 100000 class 2 $V/log_100k_class.txt                     # the verifier stopped these two after pool-006 ...
$V/driver.sh 100000 pit 2 $V/log_100k_pit.txt
$V/driver2.sh 100000 class 1 $V/log_100k_class_b.txt pool-006 pool-007 pool-008 pool-009   # ... and ran the rest so
$V/driver2.sh 100000 class 1 $V/log_100k_class_c.txt pool-010 pool-013 pool-029 pool-035
$V/driver2.sh 100000 pit 1 $V/log_100k_pit_b.txt pool-006 pool-007 pool-008 pool-009
$V/driver2.sh 100000 pit 1 $V/log_100k_pit_c.txt pool-010 pool-013 pool-029 pool-035
uv run python $V/sanity.py 2>&1 | tail -20                            # sanity_out.txt (recovered)
uv run python $V/sanity2.py 2>&1 | tail -3                            # sanity2_out.txt (recovered)
uv run python $V/gen_check.py 20 > $V/gen_check.txt 2>&1              # ~5 min
$V/tdriver.sh 20000 "class pit" 2 $V/tlog_20k.txt                     # timing.py, uninstrumented, ABBA
$V/tdriver2.sh 100000 class 1 $V/tlog_100k_a.txt pool-000 pool-002 pool-003 pool-004 pool-006 pool-007
$V/tdriver2.sh 100000 class 1 $V/tlog_100k_b.txt pool-008 pool-009 pool-010 pool-013 pool-029 pool-035
uv run python $V/prof.py pool-007 20000 class; uv run python $V/prof.py pool-000 20000 class   # prof_out.txt (recovered)
for k in 1 2; do uv run python $V/prof.py pool-003 20000 class; done
uv run python $V/table.py > $V/table_out.txt
uv run python $V/ttable.py > $V/ttable_out.txt
uv run python $V/final.py > $V/final_out.txt
uv run python $V/paths_summary.py > $V/paths_summary_out.txt
uv run python $V/err_quantiles.py                                     # err_quantiles_out.txt (recovered; reads arrays/)
uv run python $V/pool009_top_err.py                                   # pool009_top_err_out.txt (recovered; needs r2's code and arrays/)
```

`inv.py` wraps r2, r1 and r0 in pass-through instrumentation that records each row's code path. `sanity.py` and `sanity2.py` check that every counter fires on crafted rows from the test suite: three roots give 342 kink cells, the step row gives zone edges, the narrow peak takes the cell path, the window-cap row is marked dead, `tol = 0` refines, and the comb row forms a group.

**INV2-1 (note).** err now comes almost entirely from the round-off floor estimate. Its tail on 100k rows is larger than the implementer's 20k numbers: on pool-009, max err 2.8e-13, with 4 rows above 1e-13. P is unchanged.
- Scripts: `inv.py`, `err_quantiles.py`, `pool009_top_err.py`.
- Output:
  - `err_quantiles_out.txt`: pool-009 median 5.5e-15, q99.9 2.8e-14, max 2.8e-13, 4 rows above 1e-13.
  - `pool009_top_err_out.txt`: the 4 rows have P = [0, 1] and z_true from 43 to 69, and the prior's term (8.3e-14 to 1.3e-13) dominates.
  - `paths_summary_out.txt` (`floor dom`): the floor equals the final err on 98.9 to 100% of rows.

**INV2-2 (note).** Per-card timing ratios are noisy because the machine was shared. Only the totals and the profiles support "within 10%".
- Scripts: `timing.py`, `prof.py`.
- Output:
  - `final_out.txt`: per-card ratios 0.89 to 1.15. Totals: r1 332.5 s, r2 339.3 s, r0 414.1 s, so r2/r1 = 1.021 and r2/r0 = 0.819.
  - `prof_out.txt`: pool-000 4.61 s against 4.60 s. pool-007 20.35 s against 20.02 s, mainly `kinks` (1.29 s against 1.03 s). pool-003 5.35 and 5.07 s against 5.36 and 4.90 s.

**INV2-3 (note).** These checks cannot see a change in the generation path under the master seed. `bayes_logit_r2_lin` is now strict, and the admitted cards cannot be regenerated without `private/master_seed`.
- Script: `gen_check.py` (`interactions.make_instance` under r2 and under r1 patched in).
- Output: `gen_check.txt`: 20 of 20 public-key ids give identical cards (hash, attempt and calib_r2_lin).

Other numbers in the invariance summary:

| Claim | Script | Output |
|---|---|---|
| Per-card table: max \|dP\| and \|dcdf\| against r1 (all 0), against r0 (at most 1.1e-15), max err r2 (r1), slow or flagged rows (0), µs per row | `final.py` | `final_out.txt` |
| Same scan sequence, (lo, hi, m), panels (32) and log_norm on every row; extension band only on pool-009 (19,754 of 20k and 98,875 of 100k rows, all certified); kink roots identical to r1 and within 1.7e-21 of r0 | `inv.py` | `paths_summary_out.txt`, `table_out.txt` |
| CPU per card, ABBA, 20k class and PIT and 100k class | `timing.py` | `ttable_out.txt`, `timing.jsonl` |
| Every card hash matches its admission record | `inv.py` | `results.jsonl` (`card_hash_ok`) |

### Round 2: adversarial verifier (`verify/adversarial/`)

**Verdict: fail** (3 major, 2 minor, 3 notes). Every round-1 breaker and audit repro is now correct or flagged. Three new attacks give silently wrong rows on cards that pass `Instance.validate`; none can reach the admitted cards. `tests/test_oracle_hardening.py` passed 54 of 54 (`out_test_oracle_hardening.txt`).

```bash
A=$R/verify/adversarial; run=$A/run.sh
# round-1 breakers and audit repros (round 1's scripts)
$run $R1A/three_roots_scan.py $A/out_three_roots_scan.txt
$run $R1A/step_feature.py $A/out_step_feature.txt
$run $R1A/step_floor.py $A/out_step_floor.txt                       # ~3 min
$run $R1A/batch_mix.py $A/out_batch_mix.txt
$run $R1A/batch_mix2.py $A/out_batch_mix2.txt
$run $R1A/numerics/hidden_mode.py $A/out_hidden_mode.txt
$run $R1A/numerics/hidden_mode_repro.py $A/out_hidden_mode_repro.txt
$run $R1A/numerics/fpe_diag.py $A/out_fpe_diag.txt
$run $R1A/numerics/synthetic_narrow_peak.py $A/out_synthetic_narrow_peak.txt 512,2048,8192 0.06,0.0137,0.031
$run $R1A/numerics/synthetic_narrow_peak.py $A/out_synthetic_narrow_peak_default.txt
$run $R1A/far_mode_sweep.py $A/out_far_mode_sweep.txt               # ~4.5 min
$run $R1A/n2_adversarial.py $A/out_n2_adversarial.txt
$run $R1A/comb_row.py $A/out_comb_row.txt
$run $R1A/comb_truth.py $A/out_comb_truth.txt
$run $R1A/step_verify.py $A/out_step_verify.txt
$run $R1A/vnumerics/n5_precise.py $A/out_n5_precise.txt
$run $A/r1/vnumerics/n3_tworoots_r2.py $A/out_n3_tworoots.txt
rm -f $A/fuzz.jsonl
for r in "0 1000" "1000 2000" "2000 3000" "500 750" "750 1000" "1675 2000" "2750 3000"; do set -- $r
  timeout 595 $run $R1A/fuzz.py $A/out_fuzz_$1.txt $1 $2 $A/fuzz.jsonl; done   # the first three stop at the timeout
$run $A/fuzz_diag.py $A/out_fuzz_diag.txt                            # reads $A/fuzz.jsonl
uv run python $A/hidden_mode_count.py > $A/hidden_mode_count_out.txt
uv run pytest -q tests/test_oracle_hardening.py -p no:cacheprovider 2>&1 | tail -3   # out_test_oracle_hardening.txt (recovered)
# new attacks
$run $A/new/rev_three_roots.py <raw>                                 # ~4 min; out_rev_three_roots.txt is <raw> without the scipy warnings
$run $A/new/n3_backstop.py $A/out_n3_backstop.txt pool-003 pool-007 pool-013
uv run python $A/new/hidden_bump.py 2>&1 | tee $A/out_hidden_bump.txt
uv run python $A/new/hidden_bump_verify.py 2>&1 | tee $A/out_hidden_bump_verify.txt
uv run python $A/new/hidden_bump_why.py 2>&1 | tee $A/out_hidden_bump_why.txt
$run $A/new/bump_scan.py $A/out_bump_scan.txt                        # ~4.5 min
uv run python $A/new/hidden_bump_r1.py 2>&1 | tee $A/out_r1_compare.txt
uv run python $A/new/precision_floor.py 2>&1 | tee $A/out_precision_floor.txt
uv run python $A/new/precision_floor2.py 2>&1 | tee $A/out_precision_floor2.txt
uv run python $A/new/precision_floor_pit.py 2>&1 | tee $A/out_precision_floor_pit.txt
uv run python $A/new/pieces_skip.py 2>&1 | tee $A/out_pieces_skip.txt
$run $A/new/pieces_skip2.py $A/out_pieces_skip2.txt
uv run python $A/new/pieces_skip_r1.py 2>&1 | tee $A/out_pieces_skip_r1.txt
uv run python $A/new/nan_floor.py 2>&1 | tee $A/out_nan_floor.txt
uv run python $A/new/nan_floor_r1.py 2>&1 | tee $A/out_nan_floor_r1.txt
$run $A/new/mem_many.py $A/out_mem_many.txt 4 16 64
$run $A/new/mem_many.py $A/out_mem_many_512.txt 512                  # ~1.9 GB peak
$run $A/new/mem_wide.py $A/out_mem_wide.txt 100 300 1000
$run $A/new/mem_wide2.py $A/out_mem_wide2.txt 100 1000
uv run python $A/new/mem_wide3.py 1000                              # out_mem_wide3.txt (recovered)
$run $A/new/conflict_sweep.py $A/out_conflict_a.txt pool-000 pool-002 pool-003 pool-004 pool-006 pool-007   # ~6 min
$run $A/new/conflict_sweep.py $A/out_conflict_b.txt pool-008 pool-009 pool-010 pool-013 pool-029 pool-035
$run $A/new/batch_abort.py $A/out_batch_abort_a.txt pool-000 pool-002 pool-003 pool-004 pool-006 pool-007
$run $A/new/batch_abort.py $A/out_batch_abort_b.txt pool-008 pool-009 pool-010 pool-013 pool-029 pool-035
$run $A/new/comb_mixed.py $A/out_comb_mixed.txt                      # ~2.5 min
uv run python $A/new/comb_why.py 2>&1 | tail -4                      # out_comb_why.txt (recovered)
uv run python $A/new/moments_floor.py 2>&1 | tee $A/out_moments_floor.txt
$run $A/new/kink_cap.py $A/out_kink_cap.txt                          # ~6 min
for r in "0 100" "100 200" "200 300" "300 400" "400 500" "500 600"; do set -- $r
  timeout 595 $run $A/new/sharp_fuzz.py $A/out_sharp_fuzz_$1.txt $1 $2; done
$run $A/new/sfuzz_diag.py $A/out_sfuzz_diag_c_189.txt 189 10       # likewise _c_203 (203 9), _c_497 (497 1)
$run $A/new/sfuzz_diag2.py $A/out_sfuzz_diag2_189.txt 189 10       # likewise 203 9; sfuzz_diag3.py 203 9 and 497 1
$run $A/new/sfuzz_product.py $A/out_sfuzz_product_497.txt 497 1
```

**ADV2-1 (major).** A round-2 regression: some rows skip the cell-by-cell resolution entirely. `_pieces(n, 0)` yields only empty slices, and `_resolve` scans rows in blocks of `point_budget // (g · units)`, which is 0 once g × units > 2e6. Round 2-b fixed it (`_pieces` clamps the block size, and a wide row is scanned in column blocks).
- Scripts: `new/pieces_skip.py` (prior N(0, 1); a linear child with slope 1000; an mlp child with H units that adds nothing; a 7e-8-wide spike 28 nats above the mode), `new/pieces_skip2.py`, `new/pieces_skip_r1.py`.
- Output:
  - `out_pieces_skip.txt`: H = 77 matches the truth to 2.2e-18. H = 78 and 100 give P = [1.0, 9.8e-10] against [1.77e-8, 1.0], |dP| = 1.00 with err 7.0e-14, and `checked_class_probs` accepts.
  - `out_pieces_skip2.txt`: 312 units on the 6416-point grid, |dP| = 1.00 with err 6.6e-14; 311 units are exact to 2.3e-15.
  - `out_pieces_skip_r1.txt`: round 1 is right for H = 78 and 100 (6.5e-19).

**ADV2-2 (major).** The 1-nat cell rule bounds each child's change, not their sum, and the mass interval came only from grid values. With enough children, a dominant bump between two grid points just outside the hull is dropped. Not a regression. Round 2-b fixed it (the sum rule on the fast path, and a hull over the live final cells).
- Scripts: `new/hidden_bump.py` (N up-children and N down-children, sharp tanh steps W = 1e12, in the scan cell [9.0, 9.06]), `new/hidden_bump_verify.py`, `new/hidden_bump_why.py`, `new/bump_scan.py`, `new/hidden_bump_r1.py`.
- Output:
  - `out_hidden_bump.txt`: silent at 27, 35, 40 and 48 pairs. At 48 pairs (96 children), P = [0.691, 0.309] against [0.040, 0.960], so |dP| = 0.65 with err 1.3e-11, and `checked_class_probs` accepts.
  - `out_hidden_bump_verify.txt`: quad on the card's own densities agrees with the closed form to 5e-14 or better.
  - `out_hidden_bump_why.txt`: the bump cell's `cell_ub` is 6.96 nats above m; the largest child variation is 0.99 nat and the sum is 95 nats.
  - `out_bump_scan.txt`: no silent row up to 26 pairs (52 children).
  - `out_r1_compare.txt`: round 1 gives the same |dP| = 0.65.

**ADV2-3 (major).** The round-off floor term under-reports, so prior-dominated rows far from zero are silently wrong. The estimate takes each factor's slope at the single node zmax, where a Gaussian prior's slope vanishes, while every node is rounded to ulp(|z|). Not a regression (round 1 err 4.7e-33). Round 2-b fixed it: the estimate is now taken at the 1% and 99% quantile nodes.
- Scripts: `new/precision_floor.py` (the card: target bias MU, sd S, child uninformative; truth from exact fractions), `new/precision_floor2.py`, `new/precision_floor_pit.py`.
- Output:
  - `out_precision_floor2.txt`:
    - MU = 1e8, S = 1e-6: 8 of 8 rows silent in three of the four threshold sets, up to 1.3e-5 with err 3.1e-15.
    - MU = 1e11, S = 1e-3: up to 1.7e-5 with err 1.6e-15.
    - MU = 1e14, S = 1: 4.6e-6 to 1.4e-5 with err about 4e-16.
  - `out_precision_floor_pit.txt`: PIT path, 63 of 64 SCM rows silent, up to 2.0e-5 with err 1.4e-15.
  - `out_r1_compare.txt`: round 1 gives 8.4e-6 and 4.6e-6 with err 4.7e-33.

**ADV2-4 (minor).** A round-2 regression: one row with a huge finite feature aborts the whole call, because a saturated unit's slope 0 times |P|·|W| = inf gives a NaN err. Round 2-b flags such rows (`test_huge_finite_feature_does_not_abort_the_batch`).
- Scripts: `new/nan_floor.py`, `new/nan_floor_r1.py`.
- Output: `out_nan_floor.txt` (the batches killed per card and the synthetic cards) and `out_nan_floor_r1.txt` (round 1 returns P = [1, 0] with err 9.5e-32 on the pool-035 rows).

**ADV2-5 (minor).** Fine-stage memory is not bounded by `point_budget`. Round 2-b documented this and left it open.
- Script: `new/mem_many.py` (a Student-t child with slope 400 and residual 1e7, about 6,200 refined edges per row).
- Output: `out_mem_many.txt` (64 rows: 232 MiB) and `out_mem_many_512.txt` (512 rows: 1,855 MiB, 18.7 s, all rows correct to 2.2e-16).

**ADV2-6 (note).** Coverage losses against round 1: rows that are now flagged although they are correct.
- Scripts: `round1/adversarial/comb_truth.py`, `new/comb_mixed.py`, `new/comb_why.py`, `new/kink_cap.py`.
- Output:
  - `out_comb_truth.txt`: 2 of 3 rows have err = inf, although they are exact to 1.3e-14.
  - `out_comb_mixed.txt`: 23 of 61 rows flagged, 0 silent.
  - `out_comb_why.txt`: the locate stage flags them (refine caps on 1e-15-wide transitions).
  - `out_kink_cap.txt`: Laplace mlp children with near-tangent residuals are flagged; 141 of 330 rows.
  - `out_fpe_diag.txt`: the audit's sharp conflicting row is warned at err 1.7e-8.

**ADV2-7 (note).** Row independence holds up to round-off, not bit for bit. On pool-035, ordinary rows change by 1.1e-16 when a flagged row shares their chunk.
- Scripts: `round1/adversarial/batch_mix.py`, `batch_mix2.py`.
- Output: `out_batch_mix.txt`, `out_batch_mix2.txt`.

**ADV2-8 (note).** The reference oracle (tests only) is still silently wrong on some rows.
- Scripts: `fuzz_diag.py`, `round1/adversarial/numerics/synthetic_narrow_peak.py`, `round1/adversarial/step_verify.py`.
- Output:
  - `out_fuzz_diag.txt`: on fuzz seed 1535 row 10, the reference is off by 6.5e-9 with rel_err 1.8e-11, while production is within 3.8e-16 of the GL truth.
  - `out_synthetic_narrow_peak.txt`: at b = 8192, c = 0.0137 (printed as `centre=0.01`), the reference gives 0.999806 against 0.999903.
  - `out_step_verify.txt`: the Laplace step row, off by 1.0e-6.

Other numbers in the adversarial summary:

| Claim | Script | Output |
|---|---|---|
| three_roots_scan: 0 silent, 0 flagged | `round1/.../three_roots_scan.py` | `out_three_roots_scan.txt` |
| Review three-root card, widened: 4,920 rows, 0 silent, max \|dP\| 5.6e-16 | `new/rev_three_roots.py` | `out_rev_three_roots.txt` |
| step_feature 2,320 rows and step_floor 5,808 rows: 0 silent, 0 flagged | round 1's scripts | `out_step_feature.txt`, `out_step_floor.txt` |
| comb_row: 128 rows in 8.2 s, 46 MiB peak, bad row err 1.7e-15 | `round1/.../comb_row.py` | `out_comb_row.txt` |
| n3 with kinks off: 0 silent; 401, 556 and 395 rows flagged | `new/n3_backstop.py` | `out_n3_backstop.txt` |
| n3_tworoots: 160 rows, max 4.4e-16 | `r1/vnumerics/n3_tworoots_r2.py` | `out_n3_tworoots.txt` |
| far_mode_sweep 846 rows, 0 silent; n2_adversarial 71 of 71 | round 1's scripts | `out_far_mode_sweep.txt`, `out_n2_adversarial.txt` |
| hidden_mode: 224 rows, max 6.6e-15; hidden_mode_repro equals brute force; synthetic_narrow_peak max 7.8e-16 | round 1's numerics scripts | `out_hidden_mode.txt` (`hidden_mode_count_out.txt`), `out_hidden_mode_repro.txt`, `out_synthetic_narrow_peak*.txt` |
| The n5 row that round 1 under-reported is now flagged | `round1/.../vnumerics/n5_precise.py` | `out_n5_precise.txt` |
| Fuzzer: 0 silent in production; the one candidate (seed 1535, row 10) is a reference error | `round1/.../fuzz.py`, `fuzz_diag.py` | `out_fuzz_*.txt`, `fuzz.jsonl`, `out_fuzz_diag.txt` |
| Conflicts out to 1e4 prior sds: 1,344 rows, 0 silent, 159 flagged | `new/conflict_sweep.py` | `out_conflict_a.txt`, `out_conflict_b.txt` |
| Huge finite features: 2,061 batches, 0 raised, normal rows unchanged | `new/batch_abort.py` | `out_batch_abort_a.txt`, `out_batch_abort_b.txt` |
| comb_mixed: 61 rows, 0 silent, batch and alone agree to 2.2e-16, 119 MiB | `new/comb_mixed.py` | `out_comb_mixed.txt` |
| kink_cap: 330 rows, 0 silent, 141 flagged | `new/kink_cap.py` | `out_kink_cap.txt` |
| Sharp-feature fuzzer: 0 silent with the final truth; the first pass's 3 candidates are truth artifacts | `new/sharp_fuzz.py`, `new/sfuzz_*.py` | `out_sharp_fuzz_*.txt`, `sfuzz_old/`, `out_sfuzz_*.txt` |
| Moments path on the precision-floor card | `new/moments_floor.py` | `out_moments_floor.txt` |
| Wide-mlp rows: memory of `_resolve` (not cited in the report) | `new/mem_wide*.py` | `out_mem_wide.txt`, `out_mem_wide2.txt`, `out_mem_wide3.txt` |

Corrections to the summary's counts:
- **Fuzzer.** "60,000 rows on 3,000 cards": three of the seven runs stopped at the timeout after 475, 650 and 725 cards. So the outputs record 2,925 cards (58,500 rows), with seeds 475-499, 1650-1674 and 2725-2749 not covered. Up to 24 cards per stopped run may have run after its last progress line.
- **Sharp fuzzer.** "200 cards: 3,098 rows checked": the last progress lines of `out_sharp_fuzz_*.txt` add up to 200 cards and 3,120 checked rows. The first pass's "560 more cards (8,724 rows checked)" matches `sfuzz_old/`.

### Round 2-b: review verifier (`verify-b/review/`)

**Verdict: fail** (1 major, 2 minor, 3 notes). The full suite gave 259 passed and 1 deselected in 396.9 s (`full_suite.log`).

```bash
W=$R/verify-b/review
uv run pytest -q > $W/full_suite.log 2>&1; echo exit $? >> $W/full_suite.log   # ~7 min
for w in 100 1000 10; do uv run python -W ignore $W/unit_shift.py $w 64; done 2>&1 | tee $W/unit_shift_out.txt
(uv run python -W ignore $W/unit_shift_check.py 100 8,0; uv run python -W ignore $W/unit_shift_check.py 1000 0,1,3,7) 2>&1 | tee $W/unit_shift_check_out.txt
(uv run python -W ignore $W/unit_shift_gen.py 100 8,0; uv run python -W ignore $W/unit_shift_gen.py 1000 0,1) 2>&1 | tee $W/unit_shift_gen_out.txt
uv run python $W/revert_driver.py A_old_pieces B_old_pieces_no_column_blocks B2_no_column_blocks_only C_no_live_cells_in_hull D_no_sum_rule E_no_prior_in_walk F_round_off_at_max_node > $W/revert_out_1.txt 2>&1
uv run python $W/revert_driver.py F2_round_off_at_median G_cap_by_width H_no_run_edges EH_no_prior_walk_no_run_edges I_walk_max_not_rss M_no_cell_pieces J_nan_floor_not_flagged K_gaussian_rule_T_over_s > $W/revert_out_2.txt 2>&1
uv run python $W/revert_driver.py N_fast_no_prior_in_rss N2_fast_max_not_rss P_dens_cap_removed Q_zone_blocks_single > $W/revert_out_3.txt 2>&1
uv run python -W ignore $W/unit_shift_sweep.py 400 30,100,300,1000,3000 2>&1 | tee $W/unit_shift_sweep_out.txt   # r3 against the r2 snapshot
uv run python -W ignore $W/fix_trial_check.py 2>&1 | tee $W/fix_trial_out.txt
uv run python $W/strict_check.py 2>&1 | tee $W/strict_check_out.txt
uv run python $W/fix_trial_farmode.py 2>&1 | tee $W/fix_trial_farmode_out.txt
```

**RVB-1 (major).** The round-off estimate misses a sharp tanh unit whose transition lies inside the bulk of the mass. `_magnitude` weights a unit's terms by sech²(pre) at the 1% and 99% quantile nodes, and a sharp unit is saturated there, so the round-off in its offset (about eps·terms/|W| of transition shift) is ignored. SCM rows of a card that passes validate are then off by up to 6.7e-6 with err 5e-12, and `checked_class_probs` accepts them. Not a regression: round 2 is silent on these rows too. The admitted cards cannot reach it. Open.
- Scripts: `unit_shift.py` (the card: target N(0, 1); a coparent 1e13 + N(0, 10); a child tanh(W·y + 0.1·x2 − 1e12) + N(0, 0.3)), `unit_shift_check.py`, `unit_shift_gen.py`, `unit_shift_sweep.py`, `strict_check.py`; the fix trial is `oracle_fix_trial.py`, `fix_trial_check.py` and `fix_trial_farmode.py`.
- Output:
  - `unit_shift_out.txt`: per row and W, P against the exact-offset truth, err, and the offset's round-off.
  - `unit_shift_check_out.txt`: for W = 100, row 8, P0 0.3896048500834 with err 4.91e-12. The exact-offset truth is 0.3895981692490 (graded GL, 8 and 16 panels agree), so |dP| = 6.7e-6. A truth built on the oracle's own rounded offset agrees to 3.9e-16. At the quantile nodes, sech² = 0.0 while dens = 47.7.
  - `unit_shift_gen_out.txt`: the float generator's own likelihood gives 0.389602288947, so |dP| = 2.6e-6 against that truth too.
  - `strict_check_out.txt`: `checked_class_probs` accepts row 8.
  - `unit_shift_sweep_out.txt`: 400 rows per W, r3 against r2. Silent rows: W = 30, 1 against 1; W = 100, 1 against 2; W = 300, 1 against 6; W = 1000, 88 against 38; W = 3000, 43 against 29.
  - `fix_trial_out.txt`: with the unit slope taken as min(1, 16·dens/|W|) at every node, every row of this card is flagged, and on 512 SCM rows per admitted card max err is at most 1.3e-13 with P bit-identical.
  - `fix_trial_farmode_out.txt`: but the trial also flags the review's far-mode rows, err 1.2e-5 and 1.1e-6 against 7.4e-9 to 8.2e-9 now.

**RVB-2 (minor).** Two fast-path rules are pinned by no test, and the implementer's list of unpinned rules omits them: the prior's term in the fast path's root-sum-square, and the root-sum-square itself. The |r| part of the Gaussian rule is caught only incidentally.
- Script: `revert_driver.py` (an r3 snapshot; `tests/test_oracle_hardening.py`, plus `tests/test_oracle_admitted.py` for the fast-path reverts).
- Output:
  - `revert_out_3.txt`: `N_fast_no_prior_in_rss` and `N2_fast_max_not_rss` exit 0.
  - `revert_out_2.txt`: `K_gaussian_rule_T_over_s` fails only `test_fast_path_bounds_the_children_together`.
  - Caught (exit 1): A, B, C, D, E, F, F2, EH, M, J and K. Not caught and disclosed by the implementer: H (run edges), I (root-sum-square in the walk), G and P (the dens cap). Not caught and expected: B2 (column blocks alone) and Q (zone row blocks).

**RVB-3 (minor).** Provenance: docs/oracle-note.md and the new test docstrings quote numbers that existed only in the round-2 verifiers' scratch outputs. This package is the answer. The table "Numbers quoted in docs/oracle-note.md and tests/test_oracle_hardening.py" below maps each quote to its output.

**RVB-4 (note).** The target bias in docs §5 (Audit row) and in `test_round_off_floor_covers_rows_at_the_prior_mean` should read 1e10 to 1e14 prior sds, not 1e8 to 1e14. The parametrised cases are (1e14, 1.0), (1e10, 1.0) and (1e8, 1e-6), and the last is 1e14 sds.
- Script: none (code reading). Commands: `sed -n 132p docs/oracle-note.md`; `sed -n 774,776p tests/test_oracle_hardening.py` (r3's line numbers).

**RVB-5 (note).** The margin is fragile: the review's far-mode rows sit at err 7.4e-9 to 8.2e-9 against a budget of 1e-8. So a slightly more conservative round-off rule, including a fix for RVB-1, would flip `test_prior_mode_between_kronrod_nodes_is_found`.
- Script: `fix_trial_farmode.py`. Output: `fix_trial_farmode_out.txt` (current err 7.78e-9, 8.23e-9 and 7.44e-9).

**RVB-6 (note).** A few evaluation arrays can slightly exceed `point_budget` with very many hidden units: the kink grid of one row (129 × units), `_eval`'s column blocks (at least 15 nodes × units) and `_resolve`'s column blocks (at least 2 × units).
- Script: none (code reading). Command: `sed -n '405p;421p;652,654p;910p' bottomless/oracle.py` on r3.

The summary's other checks (re-derived bounds, strict paths) are code reading. `strict_check_out.txt` shows the NaN-floor row raising `OracleError(rows=[7])` under `strict=True` and in `checked_class_probs`.

### Round 2-b: invariance verifier (`verify-b/invariance/`)

**Verdict: pass** (1 minor, 3 notes). On every card, size and path, r3 is bit-identical to r1. It is also bit-identical to r2 at 20k, and within 1.2e-15 of r0. No row left the fast path or was flagged. CPU is about 5% above r1.

```bash
V=$R/verify-b/invariance
mkdir -p $V/arrays; rm -f $V/results_*.jsonl $V/timing_*.jsonl $V/margins.jsonl
INV_OUT=results_20k.jsonl $V/driver.sh inv.py 20000 "class pit" "--r2" $V/log_inv_20k.txt    # r3 against r1, r0 and the r2 snapshot
INV_OUT=results_100k.jsonl $V/driver.sh inv.py 100000 class "" $V/log_inv_100k_class.txt
INV_OUT=results_100k.jsonl $V/driver.sh inv.py 100000 pit "" $V/log_inv_100k_pit.txt
uv run python $V/margins.py 20000 pool-000 pool-002 pool-003 pool-004 pool-006 pool-007 pool-008 pool-009 pool-010 pool-013 pool-029 pool-035 > /dev/null 2> $V/margins_err.txt
for g in "pool-000 pool-002 pool-003 pool-004 pool-006 pool-007" "pool-008 pool-009 pool-010 pool-013 pool-029 pool-035"; do
  uv run python $V/margins.py 100000 $g > /dev/null 2>> $V/margins_err.txt; echo exit $? >> $V/margins_err.txt; done
TIMING_OUT=timing_20k.jsonl $V/driver.sh timing.py 20000 "class pit" 2 $V/log_timing_20k.txt
TIMING_OUT=timing_100k.jsonl $V/driver.sh timing.py 100000 class 1 $V/log_timing_100k_class.txt
TIMING_OUT=timing_100k.jsonl $V/driver.sh timing.py 100000 pit 1 $V/log_timing_100k_pit.txt
uv run python $V/table.py > $V/table_all.txt                          # table_inv.txt is the same table before the timing runs
uv run python $V/err_tail.py                                          # err_tail_out.txt (recovered; reads arrays/)
uv run python $V/prof.py pool-008                                     # prof_out.txt (recovered)
```

**INVB-1 (minor).** The implementer's err claims are slightly low for pool-009. Fresh rows give 2.65e-13 at 100k (6 rows above 1e-13) and 1.86e-13 at 20k. That is still far below 1e-12 and the budget.
- Scripts: `inv.py`, `err_tail.py`. Output: `err_tail_out.txt` (per card, size and path), `results_100k.jsonl`, `table_all.txt`.

**INVB-2 (note).** Total CPU rises about 5% over r1, not the 3% the implementer measured against r2. The overhead is a fixed ~5 µs per row, so the cheapest cards see +10 to 12%.
- Scripts: `timing.py`, `prof.py`.
- Output:
  - `table_all.txt` (timing section): r3/r1 is 1.054 for 20k class, 1.056 for 20k PIT, 1.051 for 100k class and 1.047 for 100k PIT. Per card, pool-008 is 1.103 (class) and 1.121 (PIT).
  - `prof_out.txt`: pool-008, `_fine` 0.238 s tottime against 0.205 s, and `cumsum` 0.034 s against 0.004 s.

**INVB-3 (note).** The prior term added to the fast path's panel condition is now the binding fast-path condition on 9 of the 12 cards. A tail row of a large private set would cross it first, and would then take the cell path: correct, but slower.
- Script: `margins.py`. Output: `margins.jsonl`. On 100k rows per card, the largest panel ratio is 0.743 on pool-009, against 0.292 without the prior term. Elsewhere the cell condition binds at up to 0.689 (pool-007), and the sum condition stays at or below 0.335. The recomputed fast-path flag matched the oracle's on every row. `margins_err.txt` holds the run's stderr: nothing but the exit codes.

**INVB-4 (note).** r3's err is now entirely the round-off floor estimate, about 100× the err of rounds 0 and 1; P is unchanged.
- Output: `results_*.jsonl` (`rows_floor_is_err` equals n everywhere), `err_tail_out.txt` (`floor==err True` throughout).

Other numbers in the invariance summary:

| Claim | Script | Output |
|---|---|---|
| r3 against r1 bit-identical, against r2 bit-identical (20k), against r0 at most 1.2e-15 (pool-007, 100k class), PIT cdf at most 7.8e-16; 0 argmax flips; log_norm identical to r1 | `inv.py` | `table_all.txt`, `results_*.jsonl` |
| Scan sequence, (lo, hi, m) and panels match r1; Laplace kink roots identical on pool-003/007/013, within 8.5e-22 of r0; every slow-path and flag counter 0; pool-009's extension band on 19,784 of 20k rows, as in r1 | `inv.py` | `results_*.jsonl`, `table_all.txt` |
| Max err 2.6e-14 to 8.2e-14 on 11 cards; 0 rows above 1e-12 | `err_tail.py` | `err_tail_out.txt` |
| A strict-mode class_probs pass over 100k rows per card raised nothing | `margins.py` | `margins_err.txt` (exit codes 0) |
| CPU totals r1, r3, r0 and per-card µs per row | `timing.py` | `table_all.txt`, `timing_*.jsonl` |

### Round 2-b: adversarial verifier (`verify-b/adversarial/`)

**Verdict: fail** (2 major, 2 minor, 2 notes). Every earlier breaker passes on r3. Two new constructions give silent errors above the budget on cards that pass validate, and a third makes `zones()` raise for the whole batch. None reaches the admitted cards: the constructions need features 1e-11 to 1e-15 wide, while the admitted cards' sharpness is at least 0.478.

```bash
B=$R/verify-b/adversarial; runb=$B/run.sh
# round-1 breakers (round 1's scripts, or the adapted copies in r1/), outputs in r1/
$runb $B/r1/three_roots.py $B/r1/out_three_roots.txt
$runb $R1A/three_roots_scan.py $B/r1/out_three_roots_scan.txt
$runb $R1A/step_feature.py $B/r1/out_step_feature.txt
$runb $R1A/batch_mix.py $B/r1/out_batch_mix.txt
$runb $R1A/numerics/hidden_mode.py $B/r1/out_hidden_mode.txt
$runb $R1A/numerics/hidden_mode_repro.py $B/r1/out_hidden_mode_repro.txt
$runb $R1A/numerics/synthetic_narrow_peak.py $B/r1/out_synthetic_narrow_peak.txt
$runb $R1A/numerics/fpe_diag.py $B/r1/out_fpe_diag.txt
$runb $B/r1/three_roots_verify.py $B/r1/out_three_roots_verify.txt   # needs round1/adversarial/three_roots_rows.npy
$runb $B/r1/step_verify.py $B/r1/out_step_verify.txt
$runb $R1A/step_floor.py $B/r1/out_step_floor.txt
$runb $R1A/batch_mix2.py $B/r1/out_batch_mix2.txt
$runb $R1A/comb_row.py $B/r1/out_comb_row.txt
for s in 0 1980 3000; do $runb $R1A/fuzz.py $B/r1/out_fuzz_$s.txt $s $((s+250)) $B/r1/fuzz_$s.jsonl; done
# round-2 breakers (the round-2 verifier's scripts), outputs in r2/
$runb $R/verify/adversarial/new/n3_backstop.py $B/r2/out_n3_backstop.txt pool-003 pool-007 pool-013
$B/r2_driver.sh                                                     # 16 runs, 4 at a time, ~15 min
# new attacks, outputs in new/
$runb $B/new/plateau_spikes.py $B/new/out_plateau_spikes.txt
$runb $B/new/plateau_verify.py $B/new/out_plateau_verify.txt
$runb $B/new/plateau_more.py $B/new/out_plateau_more.txt
$runb $B/new/minority_roundoff.py $B/new/out_minority_roundoff.txt
$runb $B/new/minority_diag.py $B/new/out_minority_diag.txt
$runb $B/new/minority_conv.py $B/new/out_minority_conv.txt
$runb $B/new/zone_inf.py $B/new/out_zone_inf.txt                   # ~1 GB peak
$runb $B/new/mem_wide_units.py $B/new/out_mem_wide_units.txt
$runb $B/new/wide_block_boundary.py $B/new/out_wide_block_boundary.txt   # ~4.5 min
$runb $B/new/minority_sweep.py $B/new/out_minority_sweep.txt
$runb $B/new/minority_natural.py $B/new/out_minority_natural.txt 1e-3   # the recorded run had z0 = 1e-3 written in
$runb $B/new/minority_natural_diag.py $B/new/out_minority_natural_diag.txt
for z0 in 0 1e-12 1e-9; do $runb $B/new/minority_natural.py $B/new/out_minority_natural_z0_$z0.txt $z0; done
$runb $B/new/minority_shift.py $B/new/out_minority_shift.txt
$runb $B/new/mem_zone_rows.py $B/new/out_mem_zone_rows.txt         # ~1 GB peak
$runb $B/new/minority_product.py $B/new/out_minority_product.txt
$runb $B/new/minority_product_gauss.py $B/new/out_minority_product_gauss.txt
$runb $B/new/minority_product_shift.py $B/new/out_minority_product_shift.txt
$runb $B/new/summary_repro.py $B/new/out_summary_repro.txt         # all four failures in 2 s
```

**ADVB-1 (major).** The mass interval silently drops in-window mass that lies just below `drop_nats`. When the scan maximum sits on narrow spikes, a plateau 40 to 45 nats lower that is about 1e12 times wider than the spikes carries a share far above the budget. The docs argue this exposure away only for the fast path. Open. The verifier's suggested fix is to certify the excluded in-window mass and add it to err.
- Scripts: `new/plateau_spikes.py` (the card: prior N(0, 1); one Gaussian child, sd 1, with a 5-unit mlp square wave whose spikes sit on scan points −0.12 to 0.12), `new/plateau_verify.py`, `new/plateau_more.py`, `new/summary_repro.py`.
- Output:
  - `out_summary_repro.txt` (case 1): `checked_class_probs` accepts P1 = 6.7e-16 with err_max 3.1e-14; the truth is 8.493811e-6, so |dP| = 8.5e-6. On the PIT path, `posterior(strict=True)` accepts cdf 0 against 4.37e-6 at z = −1.
  - `out_plateau_spikes.txt`: the scan over κ, W and the thresholds. At κ = 40.3 there are silent and accepted rows.
  - `out_plateau_verify.txt`: quad and an independent graded GL agree; with `drop_nats = 60` the error disappears; the PIT rows; the same row inside a 512-row batch.
  - `out_plateau_more.txt`: more spike widths, all flagged.

**ADVB-2 (major).** The round-off floor misses minority components. It is taken only at the 1% and 99% quantile nodes, so a separate mode holding less than 1% on one side is never estimated, and K15 and G7 share the rounded nodes. Open. The suggested fix is to weight the estimate by each node's Kronrod mass.
- Scripts: `new/minority_product_gauss.py` (one Gaussian child, sd 1e-3, f = 1e11·z(z − 1.7); prior N(−2.8, 1)), `new/minority_product_shift.py`, `new/minority_natural.py` (a two-spike mlp child), `new/minority_shift.py`, `new/minority_sweep.py`, `new/minority_roundoff.py`, `new/minority_diag.py`, `new/minority_conv.py`, `new/minority_product.py`.
- Output:
  - **Product card.** `out_summary_repro.txt` (case 2): accepted with P1 = 1.998669e-3 and err_max 4.8e-15, against 2.015239e-3, so |dP| = 1.66e-5. `out_minority_product_shift.txt`: quad and GL agree to 1e-17; the 4× finer configuration gives the same |dP|; the translated control is flagged.
  - **mlp card.** `out_summary_repro.txt` (case 3): |dP| = 8.82e-6 with err 2.0e-14. `out_minority_natural_z0_0.txt`: 34 of 72 rows silent. `out_minority_shift.txt`: the translated control (B rows) is off by 9e-11.
  - **Sweep.** `out_minority_sweep.txt`: the grid-aligned variant, 10 of 108 rows silent, the worst 1.38e-6.
  - **Laplace-product variants.** `out_minority_product.txt`: all flagged.

**ADVB-3 (minor).** `zones()` crashes the whole batch, or allocates memory without bound, when `reach` overflows. That happens when a unit's amplitude exceeds about 7e153 noise scales. Open.
- Scripts: `new/zone_inf.py`, `new/summary_repro.py` (case 4).
- Output: `out_zone_inf.txt`:
  - W = 1e20: one row raises ValueError ("negative dimensions are not allowed"), and a batch of 64 raises "repeats may not contain negative values".
  - W = 1e16: MemoryError, 452 PiB.
  - W = 3e6: the row peaks at 1,019 MiB traced and is then flagged although P is exact.
  - The control card (sd 1e-100) is exact.

**ADVB-4 (minor).** Memory is not bounded by `point_budget` beyond the two exceptions the docs name: the kink search's first grid (129 × H per row) and `zones()` edges per chunk. Open.
- Scripts: `new/mem_wide_units.py`, `new/mem_zone_rows.py`.
- Output:
  - `out_mem_wide_units.txt`: a Laplace mlp child with H = 1e5 on one row peaks at 392 MiB and takes 60 s CPU, against 31 MiB with a Gaussian child; with sharp units, 256 rows × 2,000 units peak at 478 MiB.
  - `out_mem_zone_rows.txt`: 128 rows × 8,000 sharp units peak at 955 MiB (0.96 KiB per row and unit).

**ADVB-5 (note).** Coverage losses: correct rows that are flagged.
- Output:
  - `new/out_wide_block_boundary.txt`: 21 wide-row cases are exact to 1e-16 with err about 1.1e-8.
  - `r1/out_fpe_diag.txt`: the audit's sharp row is flagged at err 1.72e-8; brute force cannot check it.
  - `new/out_minority_product.txt`: the Laplace-product variants are flagged.
  - `new/out_minority_shift.txt` and `new/out_minority_product_shift.txt`: the translated controls are flagged at 1e-3 to 1e-1, although their true error is at most 2e-9.

**ADVB-6 (note).** All earlier breakers pass on r3.
- Output: `r1/out_*.txt` and `r2/out_*.txt`. In particular:
  - three_roots: 486 rows, 0 silent.
  - three_roots_verify: exact to 3e-16 on round 1's silent rows, which b3782e1 had wrong by 1.1 to 2.1e-8.
  - step_feature: 2,320 rows, 0 silent.
  - step_verify: no silent position left.
  - comb_row: 47 MiB.
  - fuzzer: 15,000 rows, 0 candidates, 27 flagged, 0 raised, 34 without truth.
  - hidden_mode: at most 5.8e-15.
  - conflict_sweep: 1,344 rows, 0 silent.
  - kink_cap: 0 silent.
  - precision_floor2 and precision_floor_pit: worst silent 0.
  - sharp_fuzz: 640 rows, 0 silent.
  - mem_many: 272 MiB for 64 rows.

### Numbers quoted in docs/oracle-note.md and tests/test_oracle_hardening.py

RVB-3 asked for these to be backed by committed outputs. Line numbers are r3's.

| Quote | Where | Output |
|---|---|---|
| 48 pairs of children, each changing by 0.99 nat, one scan cell 47 nats above its ends; P off by 0.65 with err 1e-11 | docs §3 step 2 (line 63); test docstring line 276 ("30 to 47 nats", "1.3e-11 at 48 pairs") | `verify/adversarial/out_hidden_bump.txt` (N = 48: N·g = 47.46 nats, \|dP\| 0.65, err 1.3e-11; N = 30: N·g = 29.7 nats), `out_hidden_bump_why.txt` |
| 78 or more hidden units: P = [1, 1e-9] against [1.8e-8, 1] with err 7e-14 | docs line 65; test docstring line 723 | `verify/adversarial/out_pieces_skip.txt` (H = 78) |
| 15,504 or more hidden units skip the kink search | docs line 65; test docstring line 736 | Arithmetic: the kink grid has 129 points, and 2e6 // (129 · H) = 0 from H = 15,504 |
| A uniform panel about 180 prior sds wide; P0 0.514 against 0.848 with err 5.7e-9, accepted by `checked_class_probs` | docs §3 step 4 (line 78); test docstring lines 329-331 | `verify/review/hpm_tune_out.txt` (width 182.45, err 5.69e-9), `hpm_confirm_out.txt` (truth 0.847746, accepted) |
| Target bias 1e14 prior sds: err 4e-16, P off by 1.4e-5 | docs §3 step 5 (line 90) | `verify/adversarial/out_precision_floor2.txt` (S = 1, MU = 1e14: \|dP\| 1.43e-5, err 4.1e-16) |
| P or the PIT cdf off by up to 2e-5 with err ~4e-16 | test docstring line 777 | `out_precision_floor_pit.txt` (2.0e-5, err 1.4e-15) and `out_precision_floor2.txt` (err 4.1e-16 to 4.9e-16) |
| With the rule at T / s: P0 = 0.9999997 against 5.7e-11 | test docstring lines 213-214 | `verify/review/large_r_rule_out.txt` |
| A coparent of 1.7e308: 0 × inf = NaN and posterior() raised for the batch | test docstring lines 617-619 | `verify/adversarial/out_nan_floor.txt` |
| Four caps had no test | test docstring line 234 | `verify/review/revert_out_a.txt`, `revert_out_b.txt`, `caps_check_out.txt` |

### Numbers in round 2 that no script prints

| Source | Number | How it was obtained |
|---|---|---|
| ADV2-1 | 78, 312, 1,247 and 4,988 units on the 25,664-, 6,416-, 1,604- and 401-point grids | The smallest H with 2e6 // (g · H) = 0 for each grid size g |
| RV2-1 | An SCM row's hull is at most about 25 prior sds, so a uniform panel is at most about 0.8 sd; the attack needs D of at least about 2,400 prior sds and a row likelihood of about e^-4.5e6 | Verifier's arithmetic |
| RV2-4 | The walk can leave up to about 3 noise scales per panel | Verifier's argument: a panel's demand is below 1 + d_i with d_i ≤ 0.5 |
| ADV2-2 | The 40-nat margin holds for fewer than about 50 children | 40 nats / 0.99 nat per child, and `out_bump_scan.txt` (0 silent up to 52 children) |
| ADV2-3 | Admitted cards are not affected | Their target biases are within a few prior sds |
| RVB-1 | The offset's round-off moves the transition by about eps·terms/\|W\|, which shifts P by up to that distance × dens | Verifier's arithmetic, confirmed per row in `unit_shift_check_out.txt` |
| ADVB-1 | The plateau is about 1e12 times wider than the spikes | Spike width about 1/W with W = 1e12; plateau width of order 1 |
| ADVB-3 | `reach` overflows above about 7e153 noise scales of amplitude | 2aK overflows float64 when a·K exceeds about 9e307 |
| ADVB-4 | A 512-row chunk with 20,000 sharp units would need about 9.6 GiB | 0.96 KiB per row and unit (`out_mem_zone_rows.txt`), extrapolated |
| INVB-2 | The overhead is about 5 µs per row | The per-card µs per row in `table_all.txt` |

### Reruns while packaging

The packaged scripts were rerun from this folder. They reproduced the recorded outputs exactly, apart from timings, paths in warnings, and the `EXIT` and `# exit` trailers:

- **On an r2 snapshot (the recipe in Code states):**
  - `verify/adversarial/new/{pieces_skip,pieces_skip_r1,hidden_bump_r1,nan_floor,n3_backstop,comb_why,precision_floor_pit}.py`, `verify/adversarial/r1/vnumerics/n3_tworoots_r2.py`, `verify/adversarial/fuzz_diag.py` and round 1's `batch_mix.py`;
  - `verify/review/{hpm_confirm,hidden_prior_mode,caps_check,steep_laplace,hpm_diag}.py`;
  - `verify/invariance/sanity.py`, plus `gen_check.py 3` (equal to the first 3 lines of `gen_check.txt`);
  - an `inv.py pool-004 1000 class 1` smoke run, which reports r2's oracle sha256 as 7b1fa2e…, the hash the round-2 invariance verifier recorded.
- **From the repo on r3:**
  - `verify-b/adversarial/new/{summary_repro,plateau_spikes,minority_product_gauss,wide_block_boundary}.py`;
  - `verify-b/adversarial/r1/{step_verify,three_roots,three_roots_verify}.py` (the last with round 1's rows put in place) and round 1's `batch_mix.py`, `hidden_mode_repro.py` and `fpe_diag.py`;
  - `verify/adversarial/new/{pieces_skip,hidden_bump,precision_floor_pit,nan_floor,n3_backstop,moments_floor}.py`, compared against `verify-b/adversarial/r2/`;
  - `verify-b/review/{fix_trial_check,strict_check,fix_trial_farmode}.py`, `unit_shift.py 100 64` (the first block of `unit_shift_out.txt`) and `unit_shift_sweep.py 400 30` (its r2 column runs the r2 loader);
  - both revert drivers on two variants each;
  - `verify-b/invariance/inv.py pool-004 20000 class --r2`, which loads r0, r1 and the r2 snapshot and matches every non-timing field of its line in `results_20k.jsonl`.
- **Transcribed scripts.** `err_quantiles.py` and `err_tail.py` reproduced their recovered outputs on the verifiers' arrays, and `paths_summary.py` and `hidden_mode_count.py` equal the verifiers' terminal output.
