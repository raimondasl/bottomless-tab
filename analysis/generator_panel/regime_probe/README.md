# Regime family probe (2026-10-02, exploratory)

12 candidates of round 2 regime_mixture, scored with evaluate_candidate_v3 (public test key, then-current code: rule 2 = default LightGBM, RF, MLP). Run: `uv run python analysis/generator_panel/regime_probe/regime_probe.py` (single-threaded). Result: 5/12 pass the amended plan rules; failures are mostly default LightGBM closing 0.62-0.75 of the headroom. Under the amended reference the best single family (often MLP or poly2) closes 0.87-0.99, so the climb is one step but the closing family is not always boosting.
