# Spot check m2-spotcheck

PREREG section 5.3 (freeze list row 89), by the rules approved on 2026-11-02 (results/decisions.md, 2026-11-01, section 11, S1-S3). Per instance, the starter and the final incumbent of the loop `main-<instance>-d0-n2000-F1-D1-K100-luna-flex` (run m2-f1-grid) are each scored from one model on the draw's own private inputs (set 1) and on a second, independent input set of the same size (set 2), in the predict sandbox.

## Result

    pool-000: pass
    pool-002: pass
    pool-003: pass
    pool-004: pass
    pool-006: pass
    pool-007: pass
    pool-008: pass
    pool-009: pass
    pool-010: pass
    pool-013: pass
    pool-029: pass
    pool-035: pass

## The rule

- A program passes when |T2 − T1| <= 3 × sqrt(SE1² + SE2²): T is the exact log-loss on a set's private rows (the oracle's P in place of labels), SE its Monte Carlo SE (`risk.mean_and_se`). Its set-1 T must also equal the T its record holds, exactly (float64). Error rate is computed and held, outside pass or fail.
- An instance passes when both its programs pass and its loop's records hold together (found under the run-id list, done, not held by a live process, its final incumbent cross-checked against its records, its kept model and train.py the recorded ones, its pinned fields the current ones).
- "incomplete": a unit did not finish (a container's time-out, error or invalid output, infrastructure after the usual retries, a pause or the session's time limit); a later session runs it again.
- A failure triggers an oracle-side investigation, never an exclusion. This script only reports; stop and ask is the operator's rule.

## False alarms

With a correct oracle, one check fails with probability 2Φ(−3) = 0.27%. Across the 24 checks here (12 instances × 2 programs), the chance of at least one false alarm is 1 − (1 − 2Φ(−3))^24 = 6.3%, up to about 6%, if the checks were independent with normal errors; it is higher if the LLM models' per-row log-losses are heavy-tailed.

## What this does not show

- It cannot catch an oracle error that both sets share (the same instance, the same oracle code): G0's tests checked the oracle itself.
- It checks two programs per instance, on one draw at one n; it shows nothing directly about other loops, draws or n values, or about any gate.
- A pass is agreement within Monte Carlo error at this size, not exact agreement.
- The values, unit times and CPU totals are held (`results/raw/spotcheck/m2-spotcheck`, gitignored) until after the readings; no start or end time is posted.
