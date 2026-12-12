# The decisions log's lines that state a number the paper prints

The decisions log, `results/decisions.md`, stays private. `analysis/paper_numbers.py` reads every number the paper
prints from committed files, and these are the log's lines it needs, copied byte for byte by
`analysis/paper_numbers_extract.py`. Before each line, a comment gives its line number in the log and its sha256.

<!-- results/decisions.md line 472 sha256 4de06a01c7aee41204d7a78d701aa470122d5e5211b0ef388b6d407388ee6242 -->
| 4. Red-team | **met** | 16/16 on the N100 image `sha256:e18dbe7d`, clean tree (`results/redteam/redteam-20261004/`) |

<!-- results/decisions.md line 6174 sha256 f44573af0d3640d6ffd441855dc6bdb3c762a3ed9af7fb0b2a75073191d8f78f -->
## 2026-11-07: the spot check's result: 12 of 12 pass (S1)

<!-- results/decisions.md line 9994 sha256 f551121e3c3f76581f20cfc6eb30919e40567f26d230f6ac0e7ba02dd3714a4f -->
  - **From n = 2,000, no gate beats effect-size gating by more than 5 percentage points of false-promotion rate (supported).**

<!-- results/decisions.md line 9995 sha256 640abbfa910367edf3c4789941b85454d6c10efb41bbf90f2dcf8c7d5b123f90 -->
    - The best gate, split validation, gains +0.1 points, with [−0.3, +0.6] at 98.75% on the bootstrap and [−3.3, +3.5] at 98.6% on the mixed model.

<!-- results/decisions.md line 9996 sha256 54cfa662d076996ffaf4800a01e7f5bac8ec679e7442c5d700c6a4dd32996371 -->
    - At n = 200, fresh-seed replay's point gain is 7.8 points, but neither method shows the claimed 5. The mixed model's interval, [−4.2, +19.8] at 97.5%, includes 0.

<!-- results/decisions.md line 10017 sha256 47c42868232cb6a2b223e347c60da9eb472bd460eb44e931d854bdce5ff0173c -->
- **Re-derived alongside:** `all agree: true`, all 30 lines.

<!-- results/decisions.md line 10279 sha256 4b2049b8d3a3fdf2ec33973486099a0a21e747872eb2eb7bae2976cc7ced74a7 -->
- **The projection after descoping** is $305.73 of the MVP's $500, by A9's rule: recorded spend plus the strategy tagging's $33.02, with no descoping step left (`analysis/g3_cost_check.py`'s docstring; the pre-run entry, item 12). It is not `m3_budget`'s own projection or rooms, which count M3 twice (and would keep a residual for K = 300, $0.00 here, since its recorded rows, $8.09, exceed it).

<!-- results/decisions.md line 10293 sha256 4d854536ebaa584a8ddf6e913d18c5995e1faa0a441fa8d5e8ceb904e01c12b6 -->
  - two of the eight claims are supported under both methods (H3 at n ≥ 2,000; F0 against F1);

<!-- results/decisions.md line 10386 sha256 5a1ba9b94a8da4df6ef7f4c169b3c233c7cb684410b0ee3a9e2f4f14d457a86b -->
  - "about 93%" under R21, Claude's arithmetic (329 of 353).

<!-- results/decisions.md line 10846 sha256 d8cb0ad7085873055d84019544ce9f4b406f950704030ce86a6ac8e40d2e66f8 -->
  - The cost was $0.0117692, $0.000294 a call. Its costs.csv row is in this PR. Recorded spend is now $272.72 (M2: $109.32).

<!-- results/decisions.md line 10866 sha256 7122f18adc092e35643db50bfda61193a756d759f145aab37a003531f595e22f -->
- **R45's check settles the owed sensitivity reading.** Its console printed "export input runs with a truncated loop: none" and "loops not done: 0".
