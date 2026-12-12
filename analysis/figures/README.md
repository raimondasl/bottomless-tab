# The headline figures (matplotlib)

PLAN §11's four headline figures, drawn by `render.py` from the committed files the M4 modules write. This folder is
its own small uv project with its own lock (matplotlib 3.11.2; the researcher's approval of 2026-11-29, approval page
section 21 item 4). The main project's `pyproject.toml` and `uv.lock` do not change, and the main project gains no
plotting dependency. `render.py` imports no project code and reads JSON and CSV only; `figdata.py` (standard library
only) does the reading and checking, and `tests/test_m4_figures.py` tests it in the main environment.

## Build the environment

The environment lives **outside the checkout**, at the absolute path `UV_PROJECT_ENVIRONMENT` names (Claude's choice
of 2026-11-29, below). Set it on each figures command, never with `export`: uv applies it to whichever project it runs,
so a main-project `uv run` in a shell where it is exported would sync the main lock into the figures environment. From
the repository root, in Git Bash, on the N100 (the uv junction workaround: the exact Python patch version first):

```
uv venv -q --python 3.12.15 "$HOME/bll-figures-venv"
UV_PROJECT_ENVIRONMENT="$HOME/bll-figures-venv" uv --directory analysis/figures sync --frozen
```

Elsewhere the second line alone is enough. The download is about 20 MB from PyPI (contourpy, cycler, fonttools, kiwisolver, matplotlib, pillow, pyparsing, python-dateutil, tzdata). numpy 2.5.3 and
packaging 26.3 are the main lock's versions, so uv reuses their cached wheels. `exclude-newer = 2026-11-14` keeps
every version at least two weeks old.

**Never make the environment inside the checkout** (no `analysis/figures/.venv`). Why:
- `harness/gitstate.py` lists ignored importable files under `analysis/` as untracked code, so such a `.venv` would
  make `git_untracked_code` true. `harness/runner.py` would then refuse to start or resume a loop run, and every
  `meta.json` would record it (render.py's own too, as `git.untracked_code`).
- `tests/test_loop_noexec.py` scans every `*.py` under `analysis/` and would fail on matplotlib's files.

So `UV_PROJECT_ENVIRONMENT` puts it outside. The project, its lock and its scripts stay in `analysis/figures/`, as
approved.

## Draw a figure

From the repository root, each command prefixed with `UV_PROJECT_ENVIRONMENT="$HOME/bll-figures-venv"` as above. Each
`--in` is a file, or a folder holding the figure's files. Each figure needs its own
`--out` folder: every figure writes `summary.json`, `summary.md` and `meta.json`, and an existing output is refused.
The run id recorded in `meta.json` and `summary.json` is the `--out` folder's name.

```
uv run --project analysis/figures python analysis/figures/render.py fig1 --in results/m4-figures/<fig1 run> --out <dir>
uv run --project analysis/figures python analysis/figures/render.py fig2 --in results/m4-decomp/<boot run> [--in results/m4-selection/<run>] --out <dir>
uv run --project analysis/figures python analysis/figures/render.py fig3 --in <gate_figures figure3 folder> [--in <roc folder> ...] --out <dir>
uv run --project analysis/figures python analysis/figures/render.py fig4 --in <gate_figures figure4 folder> [--in results/g3/g3-confirmatory] --out <dir>
```

| Figure | Inputs (format string) | What is drawn |
|---|---|---|
| `fig1` | `analysis/m4_fig1.py`'s `fig1_data.csv` and its `summary.json` (`bottomless-m4-fig1-v1`) | optimism in SU against n (log axis) for luna, C2, C3-TPE, C3-random and C1-acc, with 95% intervals, the module's note and caption |
| `fig2` | `analysis/m4_decomposition.py boot`'s `summary.json` (`bottomless-m4-decomposition-v1`); optionally `analysis/m4_selection.py`'s `summary.json` (`bottomless-m4-selection-v1`) | S_K and A_K at K = 10, 30, 100 for the luna grid at each n, the K = 300 subset's point at K = 300 where present (hollow), with intervals; with the selection summary, R31's SQ by arm and n. Exploratory |
| `fig3` | `analysis/gate_figures.py figure3`'s `figure3.json` (`bottomless-gate-figure3-v1`); optionally the `roc` step's `roc.json` of either side (`bottomless-gate-roc-v1`) | gate ROC curves per stratum and each gate's matched_dfpr with its 95% interval; with a side's `roc.json`, that side's curves from every vertex |
| `fig4` | `analysis/gate_figures.py figure4`'s `figure4.json` (`bottomless-gate-figure4-v1`); optionally `analysis/g3_runner.py`'s `g3.json` (`bottomless-g3-results-v1`), the one `figure4.json` was drawn from | τ's six gates' matched_dfpr, SCM against real, per stratum, with intervals, ranks and τ-b; with `g3.json`, the subtitle also quotes τ's Holm-level interval beside its 95% bootstrap interval |

Each run writes `<fig>.pdf` (TrueType fonts embedded, `pdf.fonttype` 42, no creation date, so the same inputs give
the same bytes), `<fig>.png` (200 dpi), `summary.json`, `summary.md` and `meta.json`. It prints only the count of
inputs and `wrote <path> sha256 <hex>` per file. An input of another format, inconsistent inputs and an `--out` that
already holds an output are refused (`refused: <reason>`, exit 2, nothing written); any other failure prints
`refused: internal error (<exception type>)`, exits 2 and writes nothing.

`fig4` reads an optional `g3.json` (approval page section 22, item 9): its primary test row `tau` gives τ's Holm-level interval, the bootstrap reading's `interval` at its `interval_level` (the row's Holm step), quoted in the subtitle and in `summary.json` (`tau_holm`), never computed here. The `g3.json` must be the one `figure4.json` was drawn from: its sha256 is the one `figure4.json`'s `g3` record names, and the row's bootstrap `point` and `ci95`, its per-stratum τ-b and its B (each where both files carry one) are `figure4.json`'s `tau_mean`, `tau_ci95`, per-stratum `tau_b` and `B`; any difference is refused. A dry run's `g3.json` (`synthetic` true) is marked SYNTHETIC in `summary.md`. Without `g3.json`, figure 4 is drawn exactly as before.

`fig3` reads an optional `roc.json` in the form `gate_figures.py roc` writes it (per-curve `fpr` and `tpr` lists).
Whether `roc.json` is committed as built or as counts is still open; if its committed form changes, `figdata.py`'s
`roc.json` reading must follow.

## The paper's form (`--paper`)

`--paper` (results/decisions.md, 2026-12-04, after the researcher's review comments on in-image titles, notes and
readability) draws a figure as the paper prints it: 6.5 in wide, so a point is a printed point, and the PNG at
300 dpi. Nothing but the drawing is inside the image: no figure title, subtitle, note, footer, run id, PREREG
reference or role label. Series, gates and arms carry the paper's names (`figdata.PAPER_*`: the draft's Table 1,
§3.2, Supplement S4 and S7.5), axes read "optimism (SU)", "validation size n" and so on. Every text is at least 9 pt,
and a render whose texts overlap or reach past the page is refused. `summary.json` gains a `paper` record: the part,
the page, the PNG's size, every text drawn, the names used and the default render's notes (`caption_notes`, which the
caption carries as it needs).

```
... render.py fig1 --paper --in results/m4-figures/<fig1 run> --out <dir>
... render.py fig2 --paper [--part decomposition|sq] --in <boot run> [--in <selection run>] --out <dir>
... render.py fig3 --paper --part dfpr|full --in <figure3 folder> [--in <roc.json> ...] --out <dir>
... render.py fig4 --paper --in <figure4 folder> [--in results/g3/g3-confirmatory] --out <dir>
```

- `fig2`: `decomposition` (the default) draws the S_K and A_K panels in one row, even when a selection summary is
  given; `sq` draws the selection-quality panel alone (the Supplement's), and needs the selection summary.
- `fig3`: `dfpr` draws the matched-FPR-difference panels, one per stratum, without greedy's row (the main text's);
  `full` draws the ROC panels and the matched-FPR-difference panels with greedy's row (the Supplement's).
- A dry run's `g3.json` is refused under `--paper`. Without `--paper`, every figure is drawn byte for byte as before.

## The schematic

`schematic.py` draws the paper's Figure 1, a schematic that reads no data (copied from the draft's tools on
2026-12-04, without its "Schematic; no data" text and panel (b)'s "exploratory" bracket). It writes `schematic.png`
(300 dpi), `schematic.svg` and `meta.json` to an `--out` folder that must not exist yet, after checking that no two
texts overlap and no text touches a box or a line:

```
UV_PROJECT_ENVIRONMENT="$HOME/bll-figures-venv" uv run --project analysis/figures --locked python analysis/figures/schematic.py --out <dir>
```

## Test

In the main environment, with `UV_PROJECT_ENVIRONMENT` unset:
`BLL_FIGURES_ENV="$HOME/bll-figures-venv" uv run pytest -q tests/test_m4_figures.py`. Its render smoke check runs
`render.py` through `uv run --project analysis/figures --locked`, with `UV_PROJECT_ENVIRONMENT` set to the absolute path
of the environment `BLL_FIGURES_ENV` names, and is skipped unless `BLL_FIGURES_ENV` names an existing folder outside
the checkout.
