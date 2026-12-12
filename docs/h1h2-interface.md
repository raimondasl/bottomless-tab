# Interface shared by the H1/H2 runner and item 9's independent check

Both programs are written separately. The check's author never sees the runner's code. Only this file is shared between them.

## The runner's primary output file
Path: `results/raw/h1h2/<run_id>/h1h2.json`. It is UTF-8 JSON, written with LF line endings.

The check reads exactly three numbers from it:
- `tests.h1_slope.bootstrap.point`: H1's slope point estimate, as the frozen `inference.h1_slope` reports it (the bootstrap point). It may be JSON `null` when PREREG's rule makes the statistic undefined (a full-sample per-n mean ≤ 0).
- `tests.h2_share.bootstrap.point`: H2's share contrast point estimate, as `inference.h2_share` reports it.
- `tests.tpe_contrast.bootstrap.point`: luna minus TPE at n = 200, as `inference.tpe_contrast` reports it.

The check reads no other field of `h1h2.json`, and no other file the runner writes.

## The check's verdict rule
- The three pairs agree when, for every pair, either both values are `null` / undefined, or both are finite and `abs(runner - check) <= 1e-9`.
- Anything else is false: one side undefined, a non-finite value, a missing field, an unreadable file, or an exception.

## The check's console
It prints exactly one line, and nothing to stderr:

```
all three points agree to 1e-9: true
```

or the same line ending in `false`.

- **Exit codes:** 0 for true, 3 for false.
- **On any exception:** the text goes to `errors.txt` in the check's own output folder (gitignored, under `results/raw/`), and the false line prints. If that write fails, only the false line prints, with no traceback.
- **Never printed:** a value, a count or a loop id.

## The loops (section 13, item 3)
- **Luna side:** run `m2-f1-grid`, namespace `main`, arm F1, disclosure D1, K = 100, proposer label `luna-flex` (kind `llm`), with each loop spec's requested model exactly `gpt-6-luna`. That is 360 loops at n ∈ {200, 2000, 20000}.
- **TPE side:** run `m2-controls`, namespace `main`, F1, D1, K = 100, proposer kind `c3-tpe`, at n = 200: 120 loops.
- **Reads:** K = 100, with PREREG's carry-forward rule.
