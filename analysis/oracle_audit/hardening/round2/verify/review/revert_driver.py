"""Revert each round-2 fix in a scratch copy of the repo and run the targeted tests. A variant passes review if at
least one test fails. Usage: python revert_driver.py [variant ...]

The scratch copy is bottomless/, controls/, harness/, instances/, tests/ and pyproject.toml in code state r2 (the
round-2 code, rebuilt by ../../gitsrc.py from git and r2.patch), unpacked into a temporary folder that is removed at
the end. In round 2 it was a cp -r of the working tree (review/copy/), which matches that snapshot file for file."""
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # round2/
import gitsrc  # noqa: E402

ROOT = gitsrc.snapshot("r2", tempfile.mkdtemp(prefix="round2-revert-"))
REPO = gitsrc.REPO
ORACLE = ROOT / "bottomless" / "oracle.py"
SCORER = ROOT / "harness" / "scorer.py"
H = "tests/test_oracle_hardening.py"

VARIANTS = {
    # kinks: sign-change cells bracketed once (round 1)
    "K1_bracket_once": (ORACLE, [("one = change & mono & ~lost", "one = change & ~lost")], [H]),
    # kinks: mlp excursion certificate vacuous (every mlp cell monotone)
    "K2_mlp_mono_vacuous": (ORACLE, [("return up + down, np.minimum(up, down)\n\n\ndef _grid",
                                      "return up + down, 0.0 * up\n\n\ndef _grid"),
                                     ("return res, up + down, np.minimum(up, down)", "return res, up + down, 0.0 * up")], [H]),
    # kinks: product TV ignores the vertex
    "K3_product_no_vertex": (ORACLE, [("return np.where(inside, left + right, d), np.where(inside, np.minimum(left, right), 0.0)",
                                       "return d, np.zeros_like(d)")], [H]),
    # kinks: cap hit not flagged
    "K4_kink_cap_unflagged": (ORACLE, [("                    flag |= over\n", "")], [H]),
    # node check without the panel edges
    "N1_node_check_no_edges": (ORACLE, [("| (re[:, :-1] > tiny) | (re[:, 1:] > tiny)", ""),
                                        ("| (re[:, :-1] < -tiny) | (re[:, 1:] < -tiny)", "")], [H]),
    # no sharp-unit zones
    "Z1_no_zones": (ORACLE, [("ur, uz, uflag = lp.zones(alive, lo, hi, m, cfg)",
                              "ur, uz, uflag = _NO_POINTS[0], _NO_POINTS[1], np.zeros(r, dtype=bool)")], [H]),
    # zones cap not flagged
    "Z2_zone_cap_unflagged": (ORACLE, [("        flag[rows[over]] = True\n", "")], [H]),
    # resolution: round-1 style rule, residual change <= 1 noise scale regardless of |r| (variation = tv / s)
    "R1_variation_tv_only": (ORACLE, [("return (np.minimum(np.abs(ra), np.abs(rb)) + tv) * tv / s ** 2", "return tv / s")], [H]),
    # resolution: prior rise not checked (slow and fast path)
    "R2_no_prior_rise": (ORACLE, [("v = d / s if self.prior.family == \"laplace\" else 0.5 * (d / s) ** 2", "v = 0.0 * d"),
                                  ("var = np.maximum(var, d if lp.prior.family == \"laplace\" else 0.5 * d * d)", "pass")], [H, "tests/test_oracle.py"]),
    # resolution: fast path ignores |r| (R = 0)
    "R3_fast_path_R0": (ORACLE, [("R = np.sqrt(2.0 * (np.maximum(lp.lmax - m, 0.0) + cfg.drop_nats))  # |r| / s on cells that can matter",
                                  "R = 0.0 * m")], [H]),
    # resolution: fast path always taken
    "R4_fast_path_always": (ORACLE, [("return (var <= cfg.cell_nats) & (rho_max * (hi - lo) / step <= cfg.panel_tv * cfg.panels)",
                                      "return np.ones(var.shape, dtype=bool)")], [H]),
    # resolution: depth cap not flagged
    "R5_depth_cap_unflagged": (ORACLE, [("                        flagged[cr[need]] = True\n", "")], [H]),
    # resolution: max_refine_points cap not flagged
    "R6_refine_cap_unflagged": (ORACLE, [("                    flagged |= over\n", "")], [H]),
    # row isolation: no row groups
    "I1_no_row_groups": (ORACLE, [("group = np.where(n_extra <= 64, 0, np.ceil(np.log2(np.maximum(n_extra, 1))).astype(int))",
                                   "group = np.zeros(r, dtype=int)")], [H + "::test_pathological_row_does_not_pad_the_batch"]),
    # row isolation: no work cap
    "I2_no_work_cap": (ORACLE, [("bad |= work > cfg.max_row_work", "pass"),
                                ("todo = alive[~(work[alive] > cfg.max_row_work)]", "todo = alive")], [H + "::test_pathological_row_does_not_pad_the_batch"]),
    # row isolation: doublings cap raises for the batch
    "I3_doublings_raise": (ORACLE, [("                dead[rows[capped]] = True\n",
                                     "                if capped.any():\n                    raise RuntimeError('window')\n")], [H]),
    # row isolation: _eval raises on non-finite values
    "I4_eval_raises": (ORACLE, [("        lost = ~np.all(np.isfinite(vals) | (vals == -np.inf), axis=1)\n        if lost.any():",
                                 "        lost = ~np.all(np.isfinite(vals) | (vals == -np.inf), axis=1)\n        if lost.any():\n            raise FloatingPointError('nan')")], [H, "tests/test_oracle.py::test_non_finite_features_are_flagged"]),
    # round-off floor removed
    "F1_no_round_off": (ORACLE, [("res[\"err\"] = np.where(bad, np.inf, np.maximum(np.maximum(res[\"err\"], trunc), floor))",
                                  "res[\"err\"] = np.where(bad, np.inf, np.maximum(res[\"err\"], trunc))")], [H]),
    # exp offset = m
    "O1_offset_m": (ORACLE, [("off = np.maximum(m, vals.max(axis=(1, 2)))", "off = m")], [H]),
    # strict ignored
    "S1_strict_ignored": (ORACLE, [("            if strict:\n                raise OracleError(msg, over)\n", "")], [H, "tests/test_oracle.py::test_non_finite_features_are_flagged"]),
    # scorer: optional priv_P_err
    "S2_scorer_optional": (SCORER, [("priv_P_err: float = field(kw_only=True)", "priv_P_err: float | None = None"),
                                    ("if not self.priv_P_err <= budget:", "if self.priv_P_err is not None and not self.priv_P_err <= budget:")],
                           [H + "::test_error_budget_is_enforced"]),
}


def main(names):
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONIOENCODING="utf-8")
    for name in names:
        path, subs, tests = VARIANTS[name]
        orig = path.read_text(encoding="utf-8")
        text = orig
        ok = True
        for a, b in subs:
            if text.count(a) != 1:
                print(f"{name}: pattern found {text.count(a)} times: {a[:60]!r}")
                ok = False
            text = text.replace(a, b)
        if not ok:
            continue
        path.write_text(text, encoding="utf-8")
        try:
            r = subprocess.run(["uv", "run", "--project", str(REPO), "python", "-m", "pytest", "-q", "-p", "no:cacheprovider",
                                "-x" if False else "-q", *tests], cwd=ROOT, env=env, capture_output=True, text=True,
                               timeout=900)
            tail = [ln for ln in r.stdout.splitlines() if ln.startswith(("FAILED", "ERROR")) or " passed" in ln or " failed" in ln]
            print(f"== {name}: exit {r.returncode}")
            for ln in tail[-14:]:
                print("   ", ln[:200])
            sys.stdout.flush()
        finally:
            path.write_text(orig, encoding="utf-8")


if __name__ == "__main__":
    try:
        main(sys.argv[1:] or list(VARIANTS))
    finally:
        shutil.rmtree(ROOT, ignore_errors=True)
