# The top-2 ranking (G2; PREREG section 7.5, amendments B1-B7)

- Evaluation `m2-eval-scm` (export `980018331071d90b…`), PREREG `e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c`.
- Top 2: `fresh_seed`, `train_cv`.
- Inputs: {"copies_sha256": ["7f1fd8d18e5976563940d76463b3779760b6056263976a8c61d5cb4a71aaad4c", "80c2e896dbf4b8e02271e0a281b11575c8bf6d13712f4492aaae3ea46c3e8afb", "95fb6f622b8a3a22b7b2fc0cf2203cfef76b47b645833645fbf184bed3653f66", "c7d5f1e69bfbbfe10a03b92d719771ef2d47e7255c23a6e57f1cabb98c84a3e2"], "design_sha256": ["046922206098e99538fad6161571ced54b9bbf104504bae17d81116395615353"], "evaluation_out": "results\\gates\\m2-eval-scm", "input_runs": ["m2-f1-grid"], "loop_states": {"done": 360}, "replicates_dir": "results\\raw\\gates-eval\\m2-eval-scm", "replicates_json_sha256": "464af49bb6d63fa1b6f78571b3ed2aebfcdcb5360c0d75ee9d06d275244c423b"}.

| Rank | Gate | Mean matched_dfpr | Mean AUC | Mean $ / decision | Mean CPU s / decision | Separated from the next by | Not ranked in |
|---:|---|---:|---:|---:|---:|---|---|
| 1 | `fresh_seed` | -0.037941 | 0.9143 | 0.0000 | 154.2 | rank_statistic |  |
| 2 | `train_cv` | -0.034011 | 0.9090 | 0.0000 | 127.0 | rank_statistic |  |
| 3 | `split_validation` | -0.016903 | 0.8700 | 0.0000 | 0.0 | rank_statistic |  |
| 4 | `reuse_sign` | -0.013391 | 0.8370 | 0.0000 | 0.0 | rank_statistic |  |
| 5 | `effect_size_k1` | 0.000000 | 0.8319 | 0.0000 | 0.0 | rank_statistic |  |
| 6 | `thresholdout` | 0.007970 | 0.7843 | 0.0000 | 0.0 | rank_statistic |  |
| 7 | `occam_B32` | 0.009629 | 0.8229 | 0.0018 | 49.0 | rank_statistic |  |
| 8 | `llm_judge` | 0.027988 | 0.7562 | 0.0008 | 0.0 | rank_statistic |  |
| 9 | `fresh_agent_recovery` | 0.081316 | 0.6602 | 0.0023 | 25.1 | rank_statistic |  |
| 10 | `bonferroni_mcnemar` | 0.083839 | 0.6877 | 0.0000 | 0.0 |  |  |

Point estimates decide the ranks (section 7.5). Interim at G2 (section 3.1): this order decides which gates run online; it decides no claim.
