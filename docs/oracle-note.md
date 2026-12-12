# The exact oracle: maths note for the G0 review

*For the researcher's oracle-maths check at gate G0 (PLAN §12). This note covers what the oracle computes, why it is exact, how the numerical integration is controlled, and what verifies it. Code: `bottomless/scm.py`, `bottomless/oracle.py`, `bottomless/risk.py`. Tests: `tests/`. Revised on 2026-10-03 after a four-lens audit of the oracle (derivation, pool families, numerics, evidence); its scripts and outputs are in `analysis/oracle_audit/`. Revised again the same day after the round-1 verification of that hardening, which found three gaps: kink cells with three roots, sharp features below one noise scale, and single rows that aborted or padded a whole batch (§3, §6). Revised a third time after the round-2 verification, which found four more on cards that pass `Instance.validate` but that no pool family generates: rows with many hidden units that skipped the cell-by-cell check, a bump built from many children inside one grid cell, the prior's own mode falling between Kronrod nodes, and a round-off estimate that vanished at the prior mean (§3, §6).*

## 1. The model

An instance is a structural causal model on nodes 0..d−1 in topological order. Each node has a latent value

  z_j = f_j(z_pa(j)) + ε_j,

where ε_j has a known density p_j and is independent of the parents and of every other node's noise. Root nodes have f_j = 0.

**Observed features.** Every node except the target y is observed, through a strictly monotone warp: x_j = g_j(z_j), with g_j being identity, affine, exp or sinh.

**The label.** For classification, the label is k when t_{k−1} < z_y ≤ t_k. The thresholds sit at quantiles of z_y's marginal, so the classes are balanced. Children of y consume the continuous z_y, never the label.

## 2. The posterior of z_y given x

Every non-target node is observed and every warp is invertible, so the latents z_{−y} = g^{−1}(x) are known exactly. The joint density of (z_y, z_{−y}) factorises over nodes.

**Which factors depend on z_y.** Every factor that does not involve z_y is a constant. Only two kinds involve it:
- y's own factor, p_y(z_y − f_y(z_pa(y)));
- each child c's factor, p_c(z_c − f_c(z_pa(c))), whose parents include y.

Grandchildren and later nodes depend on z_y only through observed values, so they drop out.

**The warp Jacobians.** They are |dg_j^{−1}/dx_j|, which depend on x only, so they cancel in the normalisation.

**Result.** Hence

  p(z | x) ∝ p_y(z − μ(x)) · Π_{c ∈ ch(y)} p_c(z_c − f_c(z_pa(c)) with z_y = z),  where μ(x) = f_y(z_pa(y)).

**Bayes probabilities.** P(y = k | x) is the posterior mass of (t_{k−1}, t_k]. This is a one-dimensional integral per row and exact in principle.

**Conditions the code enforces** (`Instance.validate` and the generator):
- additive noise with a known, non-degenerate density (Gaussian, Laplace or Student-t);
- no hidden nodes;
- monotone observational warps;
- the label is a threshold of z_y alone;
- target noise is Gaussian or Laplace, so its tails are light;
- finite parameters.

**The sharpness floor is a design aid, not a condition.** Each pool family requires sd(ε_c) / max|∂f_c/∂z_y| ≥ 0.05 for every child c when it builds a card. The maximum is taken over the pilot sample (40k-50k rows), so it is not a supremum over z, and nothing re-checks it when a card is loaded: `Instance.validate` does not test it. On the admitted cards the smallest ratio is 0.478 (pool-007, audit F2). The numerics no longer rely on it: §3 step 2 checks resolution row by row.

## 3. Numerical integration (per row, vectorised)

1. **Window.** Evaluate log p(z | x) on a grid of 401 points over a window centred on μ(x). The half-width starts at 12 prior SDs for a Gaussian target and 30 for a Laplace target. The window doubles until two things hold:
   - both edge values sit at least 40 nats below the grid maximum;
   - the posterior mass beyond the edges is certified negligible. Every noise density used (Gaussian, Laplace, Student-t) peaks at residual 0, so the likelihood is at most C = Π_c max p_c. The mass beyond an edge is therefore at most C times the prior's tail mass beyond it, in closed form (Gaussian: log-erfc; Laplace: exponential). This bound must sit 40 nats below the grid's largest term times the grid step, which understates the mass on the grid.

   When only the second test fails, the band out to where it would pass is covered by 8 cells per side, each with a rigorous upper bound of the log density (step 2). The window doubles only if one of them can come within 40 nats of the grid maximum. A row that needs more than 12 doublings is flagged. On the Gaussian-target cards, ordinary rows pass at the first window. On the Laplace-target card (pool-009) they pass through the band. Either way the grid, the mass interval and the maximum are those of a run without the certificate (`tests/test_oracle_hardening.py`).
2. **Resolution.** Two rules:
   - the grid quadruples until at least 5 points lie within 4 nats of the peak;
   - wherever the posterior can matter (cells whose upper bound, below, comes within 40 nats of the maximum), no child's log density may change by more than 1 nat across a grid cell, and on the cell that holds μ(x) the prior may not rise more than 1 nat above its end values.

   A child's change on a cell is bounded from T, a bound on the total variation of its residual r there:
   - Laplace (scale b): T / b;
   - Gaussian (sd s): (min(|r(a)|, |r(b)|) + T) · T / s², because every residual on the cell lies within T of each end;
   - Student-t (scale s, ν degrees of freedom): (ν + 1) · T / (2 s √ν), the largest slope of its log density.

   T is exact for linear, tanh, threshold and product mechanisms (through the vertex when a cell holds it), and unit by unit for mlp. At a child's peak (r = 0), the Gaussian and Laplace rules allow one noise scale of residual change per cell, as the round-1 rule did. At larger |r| they are stricter, which the round-1 rule missed. The limit of 1 nat keeps the round-1 behaviour at the peak, and SCM rows of the admitted cards pass it on the fast path below (`tests/test_oracle_hardening.py` checks 512 per card). A smaller limit would only add bisection, since the fine stage's accuracy rests on step 4.

   **The sum over children.** Inside a cell the log density can exceed the larger end value by the sum of the factors' changes (plus the prior's rise on the cell holding μ(x)), not by the largest one. With a few children that is a few nats. `Instance.validate` does not limit the number of children, though, and the round-2 verifier built 48 pairs of children, each changing by 0.99 nat, that raised one scan cell just outside the hull 47 nats above its ends; the round-2 note's claim that the 40-nat margin of step 3 absorbs the interior rise was wrong, and P was off by 0.65 with an err of 1e-11. Two rules close this: the fast path also requires the sum of the changes to be at most 4 nats, and for rows checked cell by cell the mass interval covers every final cell that can matter (step 3), whatever happens inside it.

   For ordinary rows, a bound on each child mechanism's slope over the window settles all of these at no cost. Where cells can matter, each child's residual is at most s·√(2(L − m + 40)) in size, which bounds the Gaussian case; L is the largest possible log density (the sum of every factor's peak) and m the grid maximum. The slope bounds are |s·w| for linear and tanh, |s·w|/4 for threshold, |s|·Σ_h |v_h W_h| for mlp, and the coefficients over the window for a product. Otherwise every grid cell gets an upper bound of the log density: the prior at the cell's point nearest μ, plus each child's density at the distance from 0 to its residual's range on the cell (the endpoint values widened by T). Cells more than 40 nats below the maximum are ignored. The rest are bisected until they satisfy the rules. Past 50 levels or 20,000 points the row is flagged. A row whose grid alone exceeds the evaluation budget (grid points × hidden units above 2 × 10^6) is scanned in blocks of columns. Round 2 computed a block of 0 rows for it and skipped the check, so a row with 78 or more hidden units on the finest grid missed a spike and returned P = [1, 1e-9] against [1.8e-8, 1] with an err of 7e-14 (round-2 verifier); the same block size of 0 skipped the kink search (step 4) for a Laplace child with 15,504 or more hidden units.
3. **Mass interval [lo, hi].** This is the hull of grid points, including bisection points, within 40 nats of the maximum, padded by one point. For rows checked cell by cell it also covers every final cell whose upper bound comes within 40 nats of the maximum: the upper bound, unlike the end values, sees a rise inside the cell. The 40-nat rule is about density at resolved points; mass outside the window is covered by the certified bound in step 1. On the fast path a cell's interior lies at most 4 nats above its ends, so outside the hull it lies at least 36 nats below the maximum, and a region there could only matter if it were about e^13 (4 × 10^5) times wider than the main mode.
4. **Fine integration.** [lo, hi] is split into 32 equal panels, each integrated with Gauss-Kronrod-15. Extra panel edges:
   - the class thresholds;
   - for a PIT, the evaluation point;
   - for a Laplace target, μ(x), where the target's density has a kink;
   - every root of a Laplace child's residual, z_c − f_c(·, z) = 0, where that child's density has a kink;
   - across the transition zone of every sharp tanh unit (below);
   - for rows checked cell by cell in step 2, edges from the final cells that can matter (scan cells and bisected pieces alike): one at each end of every run of adjacent cells, and, walking through them in order of z, one at the start of each cell at which the cumulative residual change crosses a multiple of 2 noise scales. The children's changes, in noise scales, combine as a root-sum-square: near a mode each Gaussian child adds curvature (r′/s)² to the log density, so the width of the product on a panel is set by the root-sum-square, not by the largest child. Edges sit only at cell starts, so a cell whose combined change exceeds 1 noise scale is first cut into equal pieces that share it (with one child the 1-nat rule of step 2 already keeps every cell within 1 noise scale). A panel's combined change then stays below about 3 noise scales, not 2 as the round-2 note said, as long as the change inside a cut cell is spread over it; a change concentrated at one point is a sharp unit or a kink, which have edges of their own. Bisecting such cells instead, as tried in this round, never ends when several children jump at the same point, and flagged correct rows.
   - where the 32 uniform panels are wider than 2 prior scales, the prior's residual z − μ(x) counts in that walk as one more residual. Its change across a cell is exact and evenly spread, so after the cut no panel changes it by more than about 3 prior scales.

   For ordinary rows, the slope bound already keeps the root-sum-square of the children's and the prior's changes below 2 noise scales across each of the 32 panels.

   The panels follow residual change and unit scale, not log-density change. Gauss-Kronrod-15 integrates a smooth factor to near machine precision even where it varies by many nats, as long as the panel is not wide compared with the factor's own scale. A Gaussian, Laplace or Student-t density of a residual that changes by at most a few noise scales across a panel is such a factor, and its kinks are panel edges. What defeats Gauss-Kronrod is a feature far narrower than its panel: K15 and G7 then miss it together and agree. The round-1 verifier built such rows from a step of height below one noise scale and width down to 1e-6, at residuals up to 4 noise scales. The round-2 review verifier built one from the prior itself: two children with saturating mechanisms made far modes that stretched the hull over thousands of prior sds, so a uniform panel was about 180 prior sds wide, and the prior's own mode at μ(x), which nothing else tracked, fell between the Kronrod nodes of its panel (P0 0.514 against 0.848, err 5.7e-9, accepted by `checked_class_probs`). The prior is now walked like a child. The edges at the ends of each run of cells resolve that row too, since a valley separates the prior's mode from the far modes; they also keep a run's first and last cells from sharing a panel with a dead gap.

   **Sharp units.** Every mechanism other than linear and product is a sum of tanh units in z: an mlp hidden unit a·tanh(W z + β), a tanh mechanism, or a threshold mechanism (expit(u) = (1 + tanh(u/2))/2). A unit's poles sit π/(2|W|) from the real axis, so it is smooth on panels a few times 1/|W| wide. A unit is sharp when |W| times the uniform panel width exceeds 2. Its zone is the interval around its centre −β/W beyond which its remaining change, at most 2a·e^(−2|W|d) at distance d, can move the child's log density by no more than 1e-14 nats; the log density's slope is bounded where cells can matter, as in step 2. Inside the zone, edges are at most 2/|W| apart. Outside it, the unit changes the log density by at most 1e-14 nats on any panel, so holding it constant there changes the panel's integral by about 2e-14 of itself, and what remains is smooth. A zone holds about 16 edges.

   **Kinks.** Roots are bracketed on a 129-point grid over [lo, hi]. A cell is bisected until it is either provably root-free or provably monotone:
   - root-free: no sign change, and a total variation below |r(a)| + |r(b)|;
   - monotone: the residual's movement against its main direction totals at most 1e-12 noise scales, which can move the log density by 2e-12 nats at most. That movement is zero for linear, tanh and threshold mechanisms, the shorter leg around the vertex for a product, and the smaller of the rising and falling unit totals for an mlp.

   Each monotone cell with a sign change holds one root, which is bisected to machine precision. The round-1 finder bisected only cells without a sign change, so a cell with three roots kept one (round-1 review). Past 60 levels or 20,000 cells per child the row is flagged, and so is a child with more than 64 roots. As a backstop, a residual sign change among the Kronrod nodes and the two edges of one panel means a kink was missed, and the row is flagged. The edges close the zone between a panel's end and its first node (0.4% of the panel), which the round-1 check could not see.
5. **Error control.** The per-row error estimate is the largest of three numbers:
   - the largest difference between the Kronrod-15 and embedded Gauss-7 results over all returned quantities;
   - the certified mass outside the window relative to the integral;
   - an estimate of the floating-point floor: one ulp of each factor's log density, plus each factor's slope times one ulp of the terms behind its residual (z's own rounding included). It is taken at the posterior's 1% and 99% quantiles, the nodes where the cumulative Kronrod mass crosses them: for a factor whose log density is unimodal in a monotone residual, the slope and log density there bound those over the central 98% of the mass. Round 2 took it at the node with the largest log density, where a Gaussian prior's slope vanishes; on SCM rows of a card whose target bias is 1e14 prior sds (an uninformative child) it gave 4e-16 while every node is rounded to about 0.016 prior sds and P was off by up to 1.4e-5 (round-2 verifier). A saturated tanh unit's terms count with its slope, capped by the share of the mass a shift of its transition can move: 16 times the posterior's peak density over |W| (round 2 used 1 over the width of the mass interval, which discounts a mode that sits at the transition). The estimate is large when μ(x) is far from z, or when a child's values or mechanism terms are large, and below 1e-12 on ordinary rows of the admitted cards. A row whose estimate is not a number (a feature near 1.7e308 overflowing a saturated unit's terms) is flagged; in round 2 it aborted the batch.

   Rows above 1e-10 have every panel split in two, up to 64 pieces per panel. Flagged rows get err = inf, with NaN values when nothing could be computed. Rows above the 1e-8 budget trigger a warning that names them, or an `OracleError` with `strict=True`, whose `rows` attribute lists them.

   Every path that produces T or a Bayes risk runs strict:
   - `checked_class_probs`, which raises above the budget and returns the largest estimate for the run's records, in `harness/scorer.py` (`private_probs`), `controls/k1.py`, `controls/k1_g0.py`, `controls/c1_replay.py`, `controls/c2_replay.py`, the R_bayes and headroom computations in `bottomless/admission.py`, and the Bayes log-loss of `analysis/oracle_g0.py`;
   - `posterior(strict=True)` for the PIT in `analysis/oracle_g0.py`;
   - `ScoringSets` requires `priv_P_err` and checks it against the budget, so a new T path cannot skip the check.

   The generator's R² calibration in `bottomless/families/interactions.py` also runs strict. Tests, the generator-panel analyses and `analysis/timing.py` use the warning API.

   **Rows are independent.** A row is flagged, and the others in its batch are unaffected, when any of these holds:
   - a feature or the log density is not finite;
   - the window needs more than 12 doublings;
   - a cap is hit;
   - its fine stage would need more than 2 × 10^8 evaluations (points × hidden units);
   - its round-off estimate is not a number.

   Rows with more than 64 extra edges are integrated in groups of their own, so they do not add empty panels to the other rows. Every evaluation of mechanisms is split so that no array of hidden-unit values exceeds 2 × 10^6 rows × points × hidden units; a single very wide row is split by columns. Two kinds of array are not bounded by this: the hidden-unit activations carried at the ends of the cells being bisected in step 2, which grow with the number of such cells (at most 20,000 per row), and the fine stage's own arrays (rows × panels × 15 nodes), which grow with the number of edges in a group. Densities are exponentiated relative to the maximum over the grid and the Kronrod nodes, so one very sharp row cannot overflow.

## 4. Exact risk of a submission

For a fixed private set of inputs x_1..x_M and submitted probabilities F, the risk is averaged over labels using the exact P(k | x_i) instead of sampled labels:
- log-loss: (1/M) Σ_i Σ_k P(k|x_i) · (−log F̃_k(x_i)), where F̃ clips F at 1e-6 and renormalises (one function for V, V′, T and the Bayes risk);
- 0-1 error: 1 − P(argmax F | x), with ties going to the lowest index;
- Brier score.

This removes label noise entirely. The only Monte Carlo error is the average over x; paired differences between submissions on the same rows have a small SE, which is reported.

**By Gibbs' inequality, no submission can beat the oracle's own P under the exact risk, up to the clip.** On a row where some P_k is below 1e-6, the clip lets another F score slightly lower. The gain is at most ε²/4 = 2.5 × 10^−13 per row for binary tasks, which covers all 12 admitted cards. For three or more classes the 1e-3 row-sum tolerance raises it to about 1e-9 per row (audit DER-2). A "no model beats Bayes" test is therefore run on sampled labels instead, where it has power (§5).

## 5. Verification evidence

Each check is listed with the instances it runs on, the bound it asserts and what it can see.

| Check | Instances | Asserted bound | What it can see |
|---|---|---|---|
| Closed form: a linear-Gaussian blanket with warps, co-parents and a grandchild, posterior Gaussian (`tests/test_oracle.py`) | hand-built | P, mean, log-normaliser ≤ 1e-9; variance ≤ 1e-8 relative | integration and assembly; it shares the oracle's warp inversion and child-mean code (audit V6), which the reference's own closed form (`test_reference_matches_closed_form`) does not |
| **Full joint** (`tests/test_oracle_full_joint.py`) | pool-007, pool-009, pool-035; 3 generated configs | the full joint over all nodes plus warp Jacobians, minus the oracle's log posterior, is constant in z_y to 1e-9 relative; observed spread ≤ 2e-13 | the Markov-blanket step of §2, from the card alone, with its own mechanism code, warp inverses and scipy densities, without `inst.children`. Dropping a child or the target factor, or feeding z_y into a non-child, breaks it |
| Refinement: production vs a configuration finer in every knob (`tests/test_oracle.py`) | 5 generated configs | \|ΔP\| (or mean and variance) ≤ 1e-9 | discretisation and truncation error |
| Independent reference: scipy QUADPACK at 1e-13 with explicit breakpoints, plus importance sampling (`tests/reference_oracle.py`, `tests/test_oracle_independent.py`, `tests/test_families.py`) | 4 generated instances and a linear-Gaussian one; one public-key instance per pool family | \|ΔP\|, \|ΔF\|, \|Δ log Z\| ≤ 1e-7; IS within 5 SE | the numerics, by a second implementation. Observed values are printed by the tests and are far smaller (the largest are \|ΔF\| = 4.7e-14 and \|Δ log Z\| = 1.0e-13, on the 3-class Laplace instance). It shares the posterior formula, card parsing and `Mechanism.__call__` with production, and came from the same agent lineage (audit V7), so a derivation error would pass both; the full-joint test covers that |
| **Admitted cards** (`tests/test_oracle_admitted.py`) | all 12 cards in `instances/` | card hash equals the admission record; \|ΔP\| vs the reference ≤ 1e-9 on 22 rows per card (random, extreme residuals, far tail); observed ≤ 7e-16 | the actual T instances |
| **Audit, round-1 and round-2 regressions** (`tests/test_oracle_hardening.py`) | all 12 cards (fast path), pool-000, pool-029, pool-035, synthetic cards | correct P (1e-9 to 1e-12), or err above the budget, or OracleError naming the rows | a dominant mode outside the first window (N1); a narrow peak between grid points (N2); close pairs of kinks, three roots in one kink cell on two cards, and missed kinks inside a panel or next to its edge (N3); sharp steps below one noise scale, 1e-3 and 1e-6 wide, under Gaussian and Laplace targets; a sharp conflicting row and the exp offset itself (N5); rows that need too many doublings, overflow, have an infinite feature or a huge finite one, flagged one by one; a 400-unit square-wave row next to 127 ordinary rows (memory, work, still exact); the round-off floor far in the prior's tail; the error budget in the T path (N4/V5). Round 2: a bump of up to 47 nats from 96 children inside one scan cell outside the hull, and the fast path's sum rule; rows with 78 and 100 hidden units on the finest grid, and the kink search with a 16,000-unit Laplace child; the prior's mode between the Kronrod nodes of a 180-prior-sd panel, under Gaussian and Laplace targets, with the walk's edges around μ(x) checked directly; the round-off estimate on SCM rows of cards whose target bias is 1e10 to 1e14 prior sds, on the class and PIT paths. Truths for sharp features come from a brute-force Gauss-Legendre rule graded around the feature, with the densities written out in the test, or from closed forms |
| Calibration on sampled labels (`tests/test_oracle.py`) | 4 generated configs, 20k rows | per-class z ≤ 5 | about 1e-2 in P, aggregated |
| Latent PIT, z_true inserted as a breakpoint | generated configs, 20k rows (`tests/test_oracle.py`, KS at α = 1e-5); admitted cards, 50k rows (`analysis/oracle_g0.py`, run `oracle-g0-20261003`) | KS below the critical value; admitted cards KS p from 0.011 to 0.900 | about 1e-3 nats in T |
| Monte Carlo vs analytic risk, PLAN §12 G0 item 1 (`tests/test_oracle.py`) | linear-Gaussian, 1e5 rows | within 3 SE (about 1e-3 nats) | sampler, labels and scoring end to end |
| No model beats Bayes on sampled labels | generated configs, HGB on 50k rows (`tests/test_risk.py`, slow); admitted cards, 200k training rows (run `oracle-g0-20261003`) | every model's log-loss minus the oracle's above −3 paired SE | about 1e-3 nats; the closest model is 0.0011-0.0135 nats above Bayes |

**What the empirical checks can and cannot see (audit V3).** The sampled-label checks (calibration, PIT, Monte Carlo vs analytic, no-beat-Bayes) resolve errors of about 1e-3 nats in T at these sizes. A deliberately wrong oracle passes all of them: one child's noise SD off by 10% moves T by 1.3e-3 to 1.9e-3 nats. A posterior that drops a child factor is still calibrated, so only no-beat-Bayes can catch it, at its 1e-3 resolution. Exactness at 1e-6 therefore rests on three things:
- the derivation in §2, now checked directly by the full-joint test;
- agreement between two implementations of the integral, including on the admitted cards;
- the refinement test.

The `oracle-g0-20261003` run and the admission records used the oracle before the 2026-10-03 hardening. The hardened oracle takes the same path on ordinary rows (step 1) and is checked on the admitted cards by `tests/test_oracle_admitted.py`. Its error estimates are larger than the recorded ones (below 1e-12 where the records show about 1e-16) because err now includes the round-off estimate of §3 step 5; that does not change P.

An earlier adversarial code review found and fixed 9 bugs (silent-NaN paths, card provenance, generator stability with heavy tails, and others). Its brute-force reference was not committed, so it is not counted as evidence here (audit V8).

## 6. Known limits and judgement calls

- **Scope of the exactness claim.** T is exact up to Monte Carlo over x on the 12 admitted cards and on what the pool families generate. Three things support this:
  - **SCM rows.** Every row sampled from these cards in the checks took the fast path; on 1.44M rows in total (120,000 per card, on each path), the two hardening rounds agree bit for bit and stay within 1.2e-15 of the pre-audit oracle (`analysis/oracle_audit/hardening/round2/verify-b/invariance/`).
  - **Admitted cards.** On adversarial rows of these cards, every case found was fixed.
  - **Margins.** The generator's limits keep the cards far from every failure found: at most 5 children of y, at most 5 hidden units per mlp unit, and a smallest sd/slope of 0.478 on the admitted cards against the 0.05 floor.

  The oracle is **not** claimed to be correct on arbitrary cards that pass `Instance.validate`. The round 2-b verifiers still built silent errors above the budget on extreme synthetic cards. All of them need features 1e-11 to 1e-15 wide, or terms of 1e150 and more:
  - a sharp tanh unit whose transition sits inside the bulk of the mass, with huge pre-activation terms, so the round-off estimate taken at the 1%/99% quantiles misses it (wrong by up to 6.7e-6, err 5e-12);
  - mass inside the window just below the 40-nat cut, left out of [lo, hi];
  - a minority component under 1% that the round-off estimate never samples (wrong by up to 1.7e-5, err about 1e-14);
  - `zones()` overflowing to an unbounded edge count when a unit's amplitude exceeds about 1e153 noise scales.

  The scripts are in `analysis/oracle_audit/hardening/round2/verify-b/{adversarial,review}/`. A card from a new family, or one with sharper mechanisms, needs its own adversarial check before use.
- **The error estimate is an estimate.** Kronrod-15 minus Gauss-7 is not a bound. The rules of §3 keep every panel smooth on its own scale: a combined residual change of a few noise scales for the children and, where the uniform panels are wide, for the prior; sharp tanh units resolved; kinks at panel edges. There K15 converges much faster than G7, so the difference overstates the error. These rules are argued, not proved; a narrow feature that none of them sees would still pass with K15 = G7. The cases found so far are regression tests: a mode beyond the window, narrow peaks, close kink pairs, three roots in one cell, steps below one noise scale, a bump from many children inside one cell, and the prior's mode between Kronrod nodes.
- **Curvature that the residual rule does not see (open).** The panel rules follow residual change. A child whose log density curves strongly while its residual barely moves, such as a quadratic child near its vertex far from its own peak (|r| ≫ s), forms a mode whose width is about √(s/|r|) of what a panel with 2 noise scales of residual change allows. The round-2 review named this as possible in principle, not as a found row. The cell rule of step 2 bounds every child's log-density change per cell, so such a mode is always resolved by the grid, and a run of cells that holds it alone is closed by edges; inside a longer run, K15 and G7 miss it together only if it fits between neighbouring Kronrod nodes, and otherwise disagree and refine. This is argued and was probed in scratch constructions, not proved, and no regression test covers it.
- **The kink backstop is partial.** The node-sign check catches a missed root that leaves a sign change among a panel's nodes and edges. Two missed roots between neighbouring nodes leave none. Completeness of the kink set rests on the finder's certificate: every cell is root-free or monotone up to 1e-12 noise scales. It is no longer claimed that the backstop catches every missed kink.
- **Caps flag, they do not pass silently.** A row whose window, resolution, kinks, unit zones or fine-stage work cannot be settled within the caps gets err = inf, which the T paths turn into an `OracleError` naming the row. Rows whose posterior is only a few ulp wide cannot be bisected below float resolution and are flagged.
- **Precision floor.** When the posterior lies thousands of prior SDs from μ(x), when |μ(x)| is huge next to the prior sd, or when a child's values or mechanism terms are very large, round-off in the log density can exceed what K15 − G7 sees. The round-off estimate in err covers this and flags the row once it passes the budget. In the regression tests, pool-035 with z16 = 1e4 and the prior mean 5,000 above the threshold (about 11,000 prior SDs) is flagged on this estimate alone, while ordinary rows of that card keep an err below 1e-12; so are SCM rows of a card whose target bias is 1e14 prior sds. Such rows can occur in the SCM of a card whose target bias is huge next to its noise, which `Instance.validate` allows and no pool family generates; the round-2 note said they could not. The estimate is conservative by a wide margin: it takes the slope near the edges of the bulk rather than an average, and ignores that the integral averages round-off over its nodes, so it flags rows whose actual error is still far inside the budget (a coverage loss, not a silent error).
- **Known risk on pool-009 (audit F3).** Student-t noise with ν ≈ 5 on a root feeds quadratic terms in f_y, so z_y and its children have heavy tails. The sinh-warped child (node 18) can overflow to an infinite feature value. The audit's two estimates of the chance are about 5e-4 and 1.5e-4 per 10^6-row private set (about 1.5e-10 per row in the verifier's stratified runs). Such a row is flagged (err = inf, NaN probabilities) without affecting the other rows, and in a T path `checked_class_probs` raises an `OracleError` naming it. If a drawn private set hits it, the researcher decides what to do.
- **The reference oracle is not a truth for sharp features.** It brackets kinks only at sign changes on its fine grid and gives QUADPACK breakpoints at modes, not at narrow transitions. The round-1 verifier found it off on sharp-step rows by far more than its reported error. The new regression tests therefore use brute-force truths. Three of its failure modes are fixed:
  - scipy's Laplace logpdf, which underflowed to −inf beyond 745 nats, now falls back to the written-out formula;
  - its scalar-against-vector cross-check allows for the round-off of large residual terms;
  - it rebuilds its coarse grid over the region that can matter when the fine grid would be too large.

  `test_reference_handles_a_sharp_row_at_the_threshold` covers one of the rows where it used to raise.
- **Cards are canonical once admitted.** Regenerating an id on another machine reproduces floats to about 1e-14, not bit-for-bit, so a card hash is only compared against the stored card.
- **Student-t is excluded for regression** (its higher moments are needed for SU). Regression is outside the MVP anyway (definition 1). For regression moments, the certified tail term in err bounds the missing mass, not its effect on the mean and variance.

**What to check in the review:**
1. the derivation in §2, especially the claim that only y's and its children's factors depend on z_y (the full-joint test checks it numerically);
2. the exactness conditions, and whether any can be violated by a pool family (`bottomless/families/`);
3. the error-control logic in §3, especially the argument in step 4 that panels which follow residual change (combined over the children, and the prior's where panels are wide) and unit scale, rather than log-density change, keep K15 − G7 honest, and the open curvature point in §6;
4. whether the verification evidence in §5 is enough to call T "exact up to Monte Carlo over x".
