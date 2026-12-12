# Independent review of the exact oracle (G0)

*2026-10-03. This report is the maths review at gate G0, made by AI review agents (PLAN §12; decisions.md, 2026-10-03). The author reviewed the maths on 2026-12-10. The technical description is in `docs/oracle-note.md`. Every number below comes from a committed script or result, indexed in `analysis/oracle_audit/README.md`.*

## In short

The oracle is the scorer that computes each model's true error exactly. It was checked in three independent ways, and on the 12 tasks the study uses it gives the right answers to about 1e-13 or better. The review found two serious weaknesses. Neither could be triggered by data drawn from these tasks; it took deliberately built "adversarial" rows. Both are fixed, along with several smaller issues, in two further rounds. **On rows from the 12 tasks, the scorer's answers did not change in any digit that matters (at most 1.2e-15), so the K1, admission and G0 results recorded earlier stand.** Some contrived synthetic cases can still fool it. They need features a trillion times sharper than anything in the 12 tasks, and they are listed as limits.

## What was checked

| Check | How | Result |
|---|---|---|
| The maths (the posterior derivation) | One agent re-derived it from scratch and evaluated the full joint density over every node of each task, without the shortcut the oracle uses | Matches on all 12 tasks: the difference is constant to 1.3e-13 (`analysis/oracle_audit/derivation/check1_joint.log`). Deliberately wrong versions are caught, off by 0.9 to 22 nats. Now a permanent test (`tests/test_oracle_full_joint.py`) |
| The task designs | One agent checked every exactness condition in each task family and each admitted card | All conditions hold. One rare known risk: pool-009 can produce an infinite feature value about once per 2,000-7,000 private sets of 10^6 rows. If it happens, it is flagged, never silently wrong |
| The numerics | One agent tried to break the integration with adversarial rows on all 12 cards, against two independent brute-force calculations | Ordinary rows: exact to about 1e-14. Found the two serious weaknesses below |
| The evidence | One agent checked that the tests test what the documentation claims | Found that no test used the 12 admitted cards, and that G0 criterion 1 had not been run as worded. Both fixed (next row) |
| G0 criterion 1 as worded, on the 12 tasks | `analysis/oracle_g0.py`: PIT on 50k rows, no model trained on 200k rows beats the oracle, calibration | **All 12 pass** (`results/oracle-g0/oracle-g0-20261003/summary.md`). One PIT p-value was 0.011, just above the 0.01 bar; a re-check on 1.4M fresh rows gave p = 0.83 (`results/oracle-g0/pit-diagnostic-pool-003/summary.md`) |

A separate verifier agent re-checked each reviewer's findings and tried to refute them. Every finding reported here was confirmed.

## What was found and fixed

1. **A far-away answer could be missed** (serious). The oracle searched a window around where the answer usually is. A row built so that the true answer lies far outside it, behind a deep valley, got a confidently wrong result. Fix: the oracle now proves that nothing outside its window can matter, and widens the window until that holds.
2. **A very narrow peak could fall between grid points** (serious). Fix: the grid spacing is now set from each row's own maths, so no peak can hide.
3. **Smaller issues:**
   - a missed root of a function with several crossings;
   - one bad row crashing a whole batch;
   - memory blow-up on pathological rows;
   - error estimates that were only warnings;
   - the second, independent scorer overflowing on some rows;
   - documentation that claimed more than the tests showed.

Each was fixed with a regression test that fails if the fix is undone. Every path that produces a true error now refuses to continue if the oracle's own error estimate exceeds 1e-8. The test suite has grown from 137 to 259 tests.

## Why the earlier results still stand

On 1.44 million rows drawn from the 12 tasks (120,000 per task, on each of two paths), the final scorer:
- matches the round-1 version **bit for bit**, and the pre-review version to 1.2e-15;
- never takes a slow or flagged path;
- uses about 5% more CPU than round 1, and less than the pre-review version.

Source: `analysis/oracle_audit/hardening/round2/verify-b/invariance/`. The recorded results print 2-4 significant figures, so none of them can change.

## What this does not show

- **Not a formal proof.** The integration rules are argued and heavily tested, not proved. The error estimate is an estimate, not a bound.
- **Not correct on every conceivable task.** Adversarial agents still built a few synthetic cards with silent errors of up to about 1e-5. Each needs features 1e-11 to 1e-15 wide or numbers above 1e150. The generator's limits keep the real tasks far from these cases. Any new task family needs its own adversarial check before use.
- **The tests built on sampled labels are coarse.** They see errors of about 1e-3. Exactness at 1e-6 rests on the derivation check, two independent implementations, and the refinement tests.
- **A human expert has not read it.** Before the preprint, a statistician could read `docs/oracle-note.md` (optional).

## The decision

Claude proposes that this review, together with the G0 criterion-1 run, replaces "the researcher checks the oracle maths" at G0. If you agree, PLAN §12 and §16 are amended to say so.
