"""Revert one hardening fix at a time in the scratch copy and run the matching regression tests.

The scratch copy is bottomless/, controls/, harness/, instances/, tests/ and pyproject.toml at the round-1 commit
(gitsrc.NEW = 607a198), unpacked into a temporary folder that is removed at the end. In round 1 it was a cp -r of the
working tree next to this script, which matched 607a198 file for file."""
import subprocess, sys, os, pathlib, shutil, tempfile
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # round1/
import gitsrc
R = gitsrc.snapshot(gitsrc.NEW, tempfile.mkdtemp(prefix="round1-revert-"))
ORIG = gitsrc.show(gitsrc.NEW, "bottomless/oracle.py")
T = "tests/test_oracle_hardening.py::"
VARIANTS = {
    "A1_no_window_extension": ([("short = cand & (need > half[rows])", "short = cand & False")],
                               [T + "test_far_mode_behind_a_valley_is_found"]),
    "A2_no_extension_no_trunc_in_err": ([("short = cand & (need > half[rows])", "short = cand & False"),
                                         ("np.maximum(res[\"err\"], trunc)", "res[\"err\"]")],
                                        [T + "test_far_mode_behind_a_valley_is_found"]),
    "B_no_resolution_rule": ([("        if detail.size:\n            refined, flagged", "        if False:\n            refined, flagged")],
                             [T + "test_narrow_peak_is_resolved_or_flagged"]),
    "C1_no_hidden_pair_bisection": ([("sr, si = np.nonzero(hides(fa, fb, tv))", "sr, si = np.nonzero(hides(fa, fb, tv) & False)")],
                                    [T + "test_close_kinks_are_found"]),
    "C2_no_hidden_pair_no_node_check": ([("sr, si = np.nonzero(hides(fa, fb, tv))", "sr, si = np.nonzero(hides(fa, fb, tv) & False)"),
                                         ("missed |= (pos & neg).any(axis=1)", "pass")],
                                        [T + "test_close_kinks_are_found"]),
    "D_no_node_check": ([("missed |= (pos & neg).any(axis=1)", "pass")], [T + "test_missed_kink_is_flagged"]),
    "E_old_offset": ([("off = np.maximum(m, vals.max(axis=(1, 2)))", "off = m")], [T + "test_sharp_conflicting_row_does_not_overflow"]),
    "F_strict_ignored": ([("            if strict:\n                raise OracleError(msg)", "            if False:\n                raise OracleError(msg)")],
                         [T + "test_error_budget_is_enforced"]),
}
only = sys.argv[1:] or list(VARIANTS)
env = dict(os.environ, PYTHONPATH=str(R), PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
target = R / "bottomless" / "oracle.py"
try:
    for name in only:
        subs, tests = VARIANTS[name]
        src = ORIG
        for a, b in subs:
            assert src.count(a) == 1, (name, a, src.count(a))
            src = src.replace(a, b)
        target.write_text(src, encoding="utf-8")
        p = subprocess.run(["uv", "run", "--project", str(gitsrc.REPO), "--no-sync", "python", "-m", "pytest", "-q",
                            "-p", "no:cacheprovider", "-x", "--tb=line", *tests], cwd=R, env=env, capture_output=True, text=True)
        lines = [l for l in (p.stdout + p.stderr).splitlines() if l.strip()]
        print(f"== {name}: exit {p.returncode}")
        for l in lines[-6:]:
            print("   ", l[:300])
        sys.stdout.flush()
finally:
    target.write_text(ORIG, encoding="utf-8")
    shutil.rmtree(R, ignore_errors=True)
