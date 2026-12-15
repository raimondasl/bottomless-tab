# Bottomless

This repository holds the code, task cards, result summaries and supplement for the preprint *How Much of the Validation Gain of an LLM Machine-Learning Loop Is Real? Evidence from Known Data-Generating Processes* by Raimondas Lencevicius. The preprint is on arXiv: [arXiv:2612.20287](https://arxiv.org/abs/2612.20287).

## What this is

Bottomless builds tabular machine-learning tasks from hidden, fully known data-generating processes. Because each process is known, the exact probability of each label is known for every input, so the true risk of any model trained on a task is computed from these exact class probabilities, not from sampled test labels. Apart from a per-row quadrature error estimated below 1e-8, the one approximation is an average over up to a million private inputs. The study uses this to measure how much of an LLM research loop's validation gain is real. It also compares the acceptance gates used in such loops against true risk computed from exact class probabilities, at equal acceptance rates.

## What is in this repository

| Path | Contents |
|---|---|
| `bottomless/` | The library: the task generator, the exactness checks, the oracle that computes the exact class probabilities, the true-risk functions, and admission |
| `harness/` | The loop harness: the prompt, the feedback arms, the sandbox, the scorer and the run configurations |
| `controls/` | The scripted controls (the seed-swap proposer, random search and TPE, and the random-edit chain) and the boosting attack that checks the instrument |
| `gates/` | The acceptance gates and their offline evaluator |
| `real/` | The six real datasets: download, deduplication and per-draw subsampling |
| `anchor/` | The family-fit anchor, run in its own environment |
| `analysis/` | The analyses, the paper's numbers (`analysis/paper_numbers.py` and its spec), the oracle audit and the re-derivation programs |
| `instances/` | The 12 public task cards |
| `results/` | The committed result summaries and run metadata |
| `tests/` | The test suite |
| `docs/` | The oracle note and audit, design notes, and the re-derivation records |
| `paper/` | The paper's supplement |
| `PREREG.md` | The pre-registration as amended on 2026-11-16, sha256 `df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d`. The frozen file registered on OSF on 2026-10-18 has sha256 `e15508966955fb8ef08b2086d384ef60479112be2425d2e75ba047da5d30b99c`; the amended text and its sha256 were posted to the registration as an update on 2026-11-16. Both are at https://osf.io/6jnq8 |

## What is not here

- **The per-proposal dataset and the master seed.** The dataset of every proposal and the master seed follow in a later release. Before that release, the author will review it and check that the model providers' terms allow redistributing their models' outputs.
- **The private test inputs.** Each task card holds its task's structure and parameters, but not the private inputs the study scored on. Those inputs come from the master seed.
- **The project's decisions log and plan.** Both stay private. Code comments and documents cite them by line, for example `results/decisions.md:1234`. The log's lines that state a number the paper prints are copied in `results/paper-numbers/decisions-extract.md`.
- **The development history.** This repository is a single snapshot of the private development repository, so commit hashes cited in the paper and in run metadata do not resolve here. Tag `v1` is the snapshot that matches the preprint. Some internal process documents are left out. In file paths, the Windows user name is replaced by `USER`, except in six files kept byte-identical because committed run records store their sha256.

## Checking the paper's numbers

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
uv run python -m analysis.paper_numbers check
uv run pytest
```

`analysis.paper_numbers check` reads every number that the paper fills in from a result file, from the committed files, and formats it again. `uv run pytest` runs about 4,700 tests and leaves out the slow ones by default. On a four-core mini PC it takes two to three hours. Some tests skip in a fresh clone, for example those that need Docker and the sandbox image, the master seed, the private decisions log, or commits of the private development history. Re-running loops needs Docker, API keys for the model providers, and the master seed, which is not yet released.

## License

MIT. See `LICENSE`.
