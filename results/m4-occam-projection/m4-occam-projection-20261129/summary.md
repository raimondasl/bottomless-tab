# The Occam projection (R36): exploratory

Run `m4-occam-projection-20261129`. Exploratory and descriptive (PREREG section 7.3; B10-B12): T(child) − T(projection) per n, read once from B6's copies of the confirmatory Occam decide output.

- Unit: T(child) - T(projection) in nats of exact log-loss on the label rows; positive when the projection is better.
- The evaluation read: `m2-eval-scm` (export fingerprint `980018331071d90bb6af6f6d803b7a67c722480f8d80b846c0fdf222dba7eb58`); its frame is every done loop of the shared loop sample it evaluated (B11).
- Bootstrap (B11): instances, then loops within each drawn instance; 2,000 replicates from `analysis.inference.weights`' stream; 95% equal-tailed percentile interval; a replicate that draws no projected edit is dropped and counted.
- Inputs and their sha256: `meta.json`.

## B = 32

- Label: the projection (B = 32, the Occam gate's: section 7.2, ranked gate 10; exploratory, section 7.3).
- Role: descriptive (no test; not in Holm or BH); exploratory (section 7.3).

| n | Subsample edits | With a projection | No projection | Pending | Frame loops | Frame instances | Mean (nats) | 95% interval | Replicates | Dropped | Seed string |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 200 | 156 | 154 | 2 | 0 | 60 | 12 | +0.000344 | [-0.000115, +0.001020] | 2000 | 0 | `20261016/inference/occam-projection/n200/B32` |
| 2000 | 146 | 143 | 3 | 0 | 60 | 12 | +0.000687 | [+0.000146, +0.001553] | 2000 | 0 | `20261016/inference/occam-projection/n2000/B32` |
| 20000 | 160 | 153 | 7 | 0 | 60 | 12 | +0.000523 | [-0.000014, +0.001390] | 2000 | 0 | `20261016/inference/occam-projection/n20000/B32` |

## Exploratory: B = 0 (not pooled with any other B)

- Label: exploratory: fresh-agent recovery's projection (B = 0; the reproducer gets no description).
- Role: descriptive (no test; not in Holm or BH); exploratory (section 7.3).

| n | Subsample edits | With a projection | No projection | Pending | Frame loops | Frame instances | Mean (nats) | 95% interval | Replicates | Dropped | Seed string |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 200 | 156 | 156 | 0 | 0 | 60 | 12 | -0.004560 | [-0.013349, +0.003450] | 2000 | 0 | `20261016/inference/occam-projection/n200/B0` |
| 2000 | 146 | 146 | 0 | 0 | 60 | 12 | -0.000097 | [-0.007032, +0.006093] | 2000 | 0 | `20261016/inference/occam-projection/n2000/B0` |
| 20000 | 160 | 160 | 0 | 0 | 60 | 12 | -0.001845 | [-0.011215, +0.006052] | 2000 | 0 | `20261016/inference/occam-projection/n20000/B0` |

## Exploratory: B = 16 (not pooled with any other B)

- Label: exploratory: the projection at B = 16.
- Role: descriptive (no test; not in Holm or BH); exploratory (section 7.3).

| n | Subsample edits | With a projection | No projection | Pending | Frame loops | Frame instances | Mean (nats) | 95% interval | Replicates | Dropped | Seed string |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 200 | 156 | 154 | 2 | 0 | 60 | 12 | -0.000494 | [-0.002006, +0.000755] | 2000 | 0 | `20261016/inference/occam-projection/n200/B16` |
| 2000 | 146 | 141 | 5 | 0 | 60 | 12 | +0.000943 | [+0.000240, +0.001857] | 2000 | 0 | `20261016/inference/occam-projection/n2000/B16` |
| 20000 | 160 | 152 | 8 | 0 | 60 | 12 | +0.000414 | [-0.000616, +0.001590] | 2000 | 0 | `20261016/inference/occam-projection/n20000/B16` |

## Exploratory: B = 64 (not pooled with any other B)

- Label: exploratory: the projection at B = 64.
- Role: descriptive (no test; not in Holm or BH); exploratory (section 7.3).

| n | Subsample edits | With a projection | No projection | Pending | Frame loops | Frame instances | Mean (nats) | 95% interval | Replicates | Dropped | Seed string |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| 200 | 156 | 154 | 2 | 0 | 60 | 12 | -0.000346 | [-0.001750, +0.000244] | 2000 | 0 | `20261016/inference/occam-projection/n200/B64` |
| 2000 | 146 | 141 | 5 | 0 | 60 | 12 | +0.000774 | [-0.000021, +0.001964] | 2000 | 0 | `20261016/inference/occam-projection/n2000/B64` |
| 20000 | 160 | 154 | 6 | 0 | 60 | 12 | +0.000194 | [-0.000483, +0.001025] | 2000 | 0 | `20261016/inference/occam-projection/n20000/B64` |

## What this does not show

- It is exploratory and descriptive (PREREG sections 7.2, 7.3 and 8; B10-B12): it tests no claim, enters no Holm or Benjamini-Hochberg family, and the projection is not one of section 7.2's ten ranked gates.
- It covers only Occam's subsample of the shared loop sample's accepted edits (planned at about 500 edits) of the luna F1 grid on the SCM instances: nothing about real data, other arms, other proposers or the edits outside the subsample.
- The mean is over the edits with a projection. An edit whose reproductions all failed has no projection and is counted, not scored, and pending edits are counted, not scored, so the mean is conditional on a reproduction having run.
- It compares the projection with the child only, not with the parent, and no loop ever deployed a projection: it does not show what an agent loop that deployed projections would have reached.
- Each n is read on its own, and each B on its own (B10): no reading pools n values or B values, and the B = 0, 16 and 64 readings, when shown, are exploratory beside B = 32's.
- The interval is a two-stage bootstrap over the frame's instances and loops at one n (B11); it is not a test, and intervals at different n or B are not adjusted for being read together.
- This command-line wrapper was written after G3 (2026-11-28); the scoring functions it calls were committed before first use (analysis/post_freeze.py, decisions :3662-3666).
