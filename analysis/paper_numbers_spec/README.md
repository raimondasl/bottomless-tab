# Paper-number spec files

Each `*.json` file in this folder is one section of the preprint outline's claims ledger (for example `C10-C25`). Every
entry names one number: the committed file it is copied from, where it is in that file, and how it is printed.
`analysis/paper_numbers.py` reads these files; `check` resolves them, `build` writes `results/paper-numbers/<run id>/`,
and `fill` puts the texts into the draft's `{{ID}}` tokens. The script copies and formats; it computes nothing.

## File

```json
{"format": "bottomless-paper-numbers-spec-v1", "section": "C10-C25", "entries": [ ... ]}
```

No other top-level key is allowed. Files are read in name order; this README is not a spec file.

## Entry

| key | required | meaning |
|---|---|---|
| `id` | yes | The token id, `[A-Za-z0-9_.-]+` (for example `C13.e1`, `C13.lo`, `C13.hi`). Unique across all spec files. |
| `file` | yes | A repository-relative POSIX path to a committed file. No `.`, `..` or empty part, and no part ending in a dot or a space; never under `private/` or `results/raw/`, also after links are resolved. |
| `json`, `csv` or `md` | exactly one | The locator (below). |
| `fmt` | yes | The format (below). |
| `expect` | no | The formatted text the outline prints. `check` and `build` refuse a mismatch. |
| `note` | no | Free text (role, ledger row). |

No other key is allowed.

## Locators

- **`json`**: a list of path steps into the parsed file. A step is a string (an object key), a non-negative integer
  (a list index), or `{"where": {"field": value, ...}}`, which selects the one list element (an object) whose fields
  equal those values. Zero or several matches are refused. Booleans never equal numbers. An object's keys are
  strings, so a key such as `200` is written `"200"`.
  Example: `["primary", "tests", {"where": {"name": "h2_share"}}, "bootstrap", "point"]`.
- **`csv`**: `{"row": {"column": "value", ...}, "column": "name"}` for a CSV with a header row. Values are compared
  as strings, exactly. The row match must be unique.
- **`md`**: `{"line": n, "regex": "...", "line_sha256": "..."}`. `line` is 1-based. `regex` is a Python regex with
  exactly one capture group, and must match the line exactly once; the value is the captured text. `line_sha256`
  is the sha256 (lowercase hex) of the line's UTF-8 text without its line ending; a different hash means the file
  changed or the line moved, and is refused. Use `md` only when no JSON or CSV file holds the value. The hash of
  line `n` of a file can be printed with
  `uv run --no-sync python -c "import sys, hashlib; l = open(sys.argv[1], encoding='utf-8-sig', newline='').read().split('\n')[int(sys.argv[2]) - 1].removesuffix('\r'); print(hashlib.sha256(l.encode()).hexdigest())" FILE n`.

Files are read as UTF-8 (a leading byte-order mark is dropped).

## Formats

| `fmt` | prints | example |
|---|---|---|
| `raw` | the value as stored: a JSON number as Python's repr, a string as it is | `0.8796`, `-0.05`, `12 of 12` |
| `fixed:N` | `format(x, '.Nf')`, round half-even on the stored value (N 0-10) | `0.125` → `0.12` |
| `signed:N` | as `fixed:N`, with `+` for a value above zero after rounding | `+0.38`, `−0.20`, `0.00` |
| `int` | an integer; a non-integral value is refused | `2834` |
| `int_commas` | an integer with thousands commas | `12,028` |
| `pct:N` | x*100 with N decimals and `%` | `0.7022` → `70.2%` (pct:1) |
| `usd:N` | `$` then `fixed:N` | `$3.50` |

- Every format but `raw` writes a negative number with the Unicode minus sign U+2212 (`−`). A value that rounds to
  zero is printed without a sign (`0.00`).
- For the numeric formats, a string value (a CSV cell, an `md` capture, a JSON string) is read as a number: a leading
  `+`, `-` or `−`, and thousands commas in groups of three, are accepted; anything else is refused.
- Booleans, nulls, objects, lists and non-finite numbers are refused in every format.
