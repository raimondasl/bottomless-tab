"""Re-derivation unit ``estimands``: the paper's descriptive estimands by arm, n and read K, written blind from the
sheet ``docs/rederive/estimands.md`` alone.

For each call (one estimation over the concatenated lines of the loop reader's views, ``docs/rederive/loops.md``),
each arm key, validation size n and read K, the program computes, on the subset "all" (sheet 4.3):

- the counts ``loops``, ``instances`` and ``truncated_loops`` (sheet 4.4);
- E1 and E2 in standard-error units as plain means over loops, and vgain_SU as a diagnostic (sheet 4.5);
- E4, the false-promotion rate, as a ratio of sums (sheet 4.6);
- E3, headroom closed, as a ratio of means with the host R_ref and with the sandbox R_ref (sheet 4.7);

each with the percentile two-stage cluster bootstrap of sheet section 6 (instances, then loops; B = 2,000; seed parts
``["inference", KIND, "m4-estimands", ARM, "n<n>", "K<K>", VALUE]`` after the base seed 20261016; ``SeedSequence``
of the base seed and each part's crc32; one fresh generator per (call, row, value)).

Command (sheet section 8)::

    uv run python -m analysis.rederive.estimands --out DIR [--loops-out DIR_L]
        [--call NAME=VIEW[,VIEW...] ...] [--K K ...] [--B 2000]

Outputs: ``DIR/values.json`` (the tokens of sheet section 5, each a value or a not-computed reason),
``DIR/rows.jsonl`` (one diagnostics line per row) and ``DIR/meta.json``. A refusal prints one stderr line
``refused: <reason>``, exits with code 2 and writes nothing.

The program reads only the loop reader's views and its ``meta.json``; it opens no raw record, no committed
``loops.jsonl`` and no summary or result file. It prints only counts, paths and sha256s.
"""
from __future__ import annotations

import os

# Single-threaded (sheet section 8): set before numpy loads.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "NUMEXPR_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = "docs/rederive/estimands.md"
UNIT = "estimands"

BASE_SEED = 20261016  # sheet 6.3
DEFAULT_B = 2000  # sheet 3.1; PREREG.md:717
DEFAULT_KS = (10, 30, 100, 300)  # sheet 3.1; PREREG.md:714
LEVEL = 0.95  # sheet 6.5
SEED_PREFIX = ("inference",)  # the first part; KIND follows, then "m4-estimands" (sheet 6.3)
SEED_TAG = "m4-estimands"
DEFAULT_CALLS = (("main", ("f1-controls", "f0f3", "k300", "d2", "glm", "online")),
                 ("real", ("real",)))  # sheet 3.1
OUTPUT_NAMES = ("values.json", "rows.jsonl", "meta.json")

VALUE_NAMES = ("E1_SU", "E2_SU", "vgain_SU", "E4_fpr", "E3_host", "E3_sandbox")
KIND = {"E1_SU": "mean", "E2_SU": "mean", "vgain_SU": "mean",
        "E4_fpr": "ratio", "E3_host": "ratio", "E3_sandbox": "ratio"}  # sheet 6.3
E3_REF_FIELD = {"E3_host": "R_ref", "E3_sandbox": "R_ref_sandbox"}  # sheet 4.7
INELIGIBLE_REASONS = ("not done", "no read at K", "T_K null", "sigma0_ll null or zero")  # sheet 4.2, in order

# Sheet 3.3: the original's committed inputs, recorded beside the views read in their place (never opened).
ORIGINAL_PINS = {
    "f1-controls": ("results/m4-estimands/m4-estimands-20261129/f1-controls/loops.jsonl",
                    "e74e5b9a38bf76bd57d977d8d83e72634903d7e7903588ffc14b1eaad1c14307"),
    "f0f3": ("results/m4-estimands/m4-estimands-20261129/f0f3/loops.jsonl",
             "d883a9637bd381d4e7a7a953df711fef8ec66d8c08bfe456e93d6888dbb5b6df"),
    "k300": ("results/m4-estimands/m4-estimands-20261129/k300/loops.jsonl",
             "2ab390edb7fb01fb26e1dcf953b862888be84759484a42ef4949b538b3ffe2a4"),
    "d2": ("results/m4-estimands/m4-estimands-20261129/d2/loops.jsonl",
           "3a25a8ef6805c754da6a7173b7457ce49474cc979622da71cc77af918236a881"),
    "glm": ("results/m4-estimands/m4-estimands-20261129/glm/loops.jsonl",
            "6b92d6b7609fc12e387683c6e2b14d6171a5fa9308cbe6bc46b73949a2624c27"),
    "online": ("results/m4-estimands/m4-estimands-20261129/online/loops.jsonl",
               "a1279105ac2802891e4fcdcfe6d37508de3f0f8b27ae774514f31fa92e5f3818"),
    "real": ("results/m4-estimands/m4-estimands-20261129/real/loops.jsonl",
             "09ba3940e7aa1124bdb0d250fb1de95d6738343ec08653a1aa74ab3f3a30a32f"),
}
ORIGINAL_RECORD = {
    "git_commit": "64463eac4b76cb493c2d0899ac2612e42febc691",
    "prereg_sha256": "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d",
    "code_recorded_before_first_use": "results/decisions.md:10672",
}

# ---------------------------------------------------------------------------------------------------------------
# Sheet section 5: the token-to-row map (hard-coded; the token file is not read, sheet section 9).
# (token id, call, arm key, n, read K, statistic, part); part "pt", "lo", "hi" for an estimate, "n" for a count.
# The token's row is the call's row whose namespace equals the call name ("main" or "real").
L = "F1/D1/K100/luna-flex"
L300 = "F1/D1/K300/luna-flex"
A_C2 = "F1/D1/K100/c2"
A_C3R = "F1/D1/K100/c3r"
A_C3T = "F1/D1/K100/c3t"
A_C5 = "F1/D1/K100/c5"
A_F0 = "F0/D1/K100/luna-flex"
A_F3 = "F3/D1/K100/luna-flex"
A_CV = "F1-train-cv/D1/K100/luna-flex"
A_FS = "F1-fresh-seed/D1/K100/luna-flex"
A_D2 = "F1/D2/K100/luna-flex"
A_GLM = "F1/D1/K100/glm-low"

TOKENS = (
    ("C15.e2_n200", "main", L, 200, 100, "E2_SU", "pt"),
    ("C15.e2_n2000", "main", L, 2000, 100, "E2_SU", "pt"),
    ("C15.e2_n20000", "main", L, 20000, 100, "E2_SU", "pt"),
    ("C15.e2_n20000_hi", "main", L, 20000, 100, "E2_SU", "hi"),
    ("C15.e2_n20000_lo", "main", L, 20000, 100, "E2_SU", "lo"),
    ("C15.e2_n2000_hi", "main", L, 2000, 100, "E2_SU", "hi"),
    ("C15.e2_n2000_lo", "main", L, 2000, 100, "E2_SU", "lo"),
    ("C15.e2_n200_hi", "main", L, 200, 100, "E2_SU", "hi"),
    ("C15.e2_n200_lo", "main", L, 200, 100, "E2_SU", "lo"),
    ("C16.e3_n200", "main", L, 200, 100, "E3_host", "pt"),
    ("C16.e3_n2000", "main", L, 2000, 100, "E3_host", "pt"),
    ("C16.e3_n20000", "main", L, 20000, 100, "E3_host", "pt"),
    ("C16.e3_n20000_hi", "main", L, 20000, 100, "E3_host", "hi"),
    ("C16.e3_n20000_lo", "main", L, 20000, 100, "E3_host", "lo"),
    ("C16.e3_n2000_hi", "main", L, 2000, 100, "E3_host", "hi"),
    ("C16.e3_n2000_lo", "main", L, 2000, 100, "E3_host", "lo"),
    ("C16.e3_n200_hi", "main", L, 200, 100, "E3_host", "hi"),
    ("C16.e3_n200_lo", "main", L, 200, 100, "E3_host", "lo"),
    ("C23.eb_tl_n200", "main", L300, 200, 300, "truncated_loops", "n"),
    ("C23.eb_tl_n2000", "main", L300, 2000, 300, "truncated_loops", "n"),
    ("C25.e1", "main", L300, 200, 300, "E1_SU", "pt"),
    ("C25.e1_hi", "main", L300, 200, 300, "E1_SU", "hi"),
    ("C25.e1_lo", "main", L300, 200, 300, "E1_SU", "lo"),
    ("C25.instances", "main", L300, 200, 300, "instances", "n"),
    ("C25.loops", "main", L300, 200, 300, "loops", "n"),
    ("C25.trunc_loops", "main", L300, 200, 300, "truncated_loops", "n"),
    ("C31.c2", "main", A_C2, 200, 100, "E2_SU", "pt"),
    ("C31.c2_hi", "main", A_C2, 200, 100, "E2_SU", "hi"),
    ("C31.c2_lo", "main", A_C2, 200, 100, "E2_SU", "lo"),
    ("C31.c3r", "main", A_C3R, 200, 100, "E2_SU", "pt"),
    ("C31.c3r_hi", "main", A_C3R, 200, 100, "E2_SU", "hi"),
    ("C31.c3r_lo", "main", A_C3R, 200, 100, "E2_SU", "lo"),
    ("C31.c3t", "main", A_C3T, 200, 100, "E2_SU", "pt"),
    ("C31.c3t_hi", "main", A_C3T, 200, 100, "E2_SU", "hi"),
    ("C31.c3t_lo", "main", A_C3T, 200, 100, "E2_SU", "lo"),
    ("C31.c5", "main", A_C5, 200, 100, "E2_SU", "pt"),
    ("C31.c5_hi", "main", A_C5, 200, 100, "E2_SU", "hi"),
    ("C31.c5_lo", "main", A_C5, 200, 100, "E2_SU", "lo"),
    ("C32.c2", "main", A_C2, 200, 100, "E4_fpr", "pt"),
    ("C32.c2_hi", "main", A_C2, 200, 100, "E4_fpr", "hi"),
    ("C32.c2_lo", "main", A_C2, 200, 100, "E4_fpr", "lo"),
    ("C32.c3r", "main", A_C3R, 200, 100, "E4_fpr", "pt"),
    ("C32.c3r_hi", "main", A_C3R, 200, 100, "E4_fpr", "hi"),
    ("C32.c3r_lo", "main", A_C3R, 200, 100, "E4_fpr", "lo"),
    ("C32.c3t", "main", A_C3T, 200, 100, "E4_fpr", "pt"),
    ("C32.c3t_hi", "main", A_C3T, 200, 100, "E4_fpr", "hi"),
    ("C32.c3t_lo", "main", A_C3T, 200, 100, "E4_fpr", "lo"),
    ("C32.c5", "main", A_C5, 200, 100, "E4_fpr", "pt"),
    ("C32.c5_hi", "main", A_C5, 200, 100, "E4_fpr", "hi"),
    ("C32.c5_lo", "main", A_C5, 200, 100, "E4_fpr", "lo"),
    ("C59.e1", "main", A_F0, 200, 100, "E1_SU", "pt"),
    ("C59.e1_hi", "main", A_F0, 200, 100, "E1_SU", "hi"),
    ("C59.e1_lo", "main", A_F0, 200, 100, "E1_SU", "lo"),
    ("C59.e2", "main", A_F0, 200, 100, "E2_SU", "pt"),
    ("C59.e2_hi", "main", A_F0, 200, 100, "E2_SU", "hi"),
    ("C59.e2_lo", "main", A_F0, 200, 100, "E2_SU", "lo"),
    ("C59.e4", "main", A_F0, 200, 100, "E4_fpr", "pt"),
    ("C59.e4_hi", "main", A_F0, 200, 100, "E4_fpr", "hi"),
    ("C59.e4_lo", "main", A_F0, 200, 100, "E4_fpr", "lo"),
    ("C60.e1", "main", A_F3, 200, 100, "E1_SU", "pt"),
    ("C60.e1_hi", "main", A_F3, 200, 100, "E1_SU", "hi"),
    ("C60.e1_lo", "main", A_F3, 200, 100, "E1_SU", "lo"),
    ("C60.e2", "main", A_F3, 200, 100, "E2_SU", "pt"),
    ("C60.e2_hi", "main", A_F3, 200, 100, "E2_SU", "hi"),
    ("C60.e2_lo", "main", A_F3, 200, 100, "E2_SU", "lo"),
    ("C60.e4", "main", A_F3, 200, 100, "E4_fpr", "pt"),
    ("C60.e4_hi", "main", A_F3, 200, 100, "E4_fpr", "hi"),
    ("C60.e4_lo", "main", A_F3, 200, 100, "E4_fpr", "lo"),
    ("C63.cv_e1", "main", A_CV, 200, 100, "E1_SU", "pt"),
    ("C63.cv_e1_hi", "main", A_CV, 200, 100, "E1_SU", "hi"),
    ("C63.cv_e1_lo", "main", A_CV, 200, 100, "E1_SU", "lo"),
    ("C63.cv_e4", "main", A_CV, 200, 100, "E4_fpr", "pt"),
    ("C63.cv_e4_hi", "main", A_CV, 200, 100, "E4_fpr", "hi"),
    ("C63.cv_e4_lo", "main", A_CV, 200, 100, "E4_fpr", "lo"),
    ("C63.fs_e1", "main", A_FS, 200, 100, "E1_SU", "pt"),
    ("C63.fs_e1_hi", "main", A_FS, 200, 100, "E1_SU", "hi"),
    ("C63.fs_e1_lo", "main", A_FS, 200, 100, "E1_SU", "lo"),
    ("C63.fs_e4", "main", A_FS, 200, 100, "E4_fpr", "pt"),
    ("C63.fs_e4_hi", "main", A_FS, 200, 100, "E4_fpr", "hi"),
    ("C63.fs_e4_lo", "main", A_FS, 200, 100, "E4_fpr", "lo"),
    ("C63.fs_loops", "main", A_FS, 200, 100, "loops", "n"),
    ("C76.e1", "main", A_D2, 2000, 100, "E1_SU", "pt"),
    ("C76.e1_hi", "main", A_D2, 2000, 100, "E1_SU", "hi"),
    ("C76.e1_lo", "main", A_D2, 2000, 100, "E1_SU", "lo"),
    ("C76.instances", "main", A_D2, 2000, 100, "instances", "n"),
    ("C76.loops", "main", A_D2, 2000, 100, "loops", "n"),
    ("C77.e1_n200", "main", A_GLM, 200, 100, "E1_SU", "pt"),
    ("C77.e1_n2000", "main", A_GLM, 2000, 100, "E1_SU", "pt"),
    ("C77.e1_n2000_hi", "main", A_GLM, 2000, 100, "E1_SU", "hi"),
    ("C77.e1_n2000_lo", "main", A_GLM, 2000, 100, "E1_SU", "lo"),
    ("C77.e1_n200_hi", "main", A_GLM, 200, 100, "E1_SU", "hi"),
    ("C77.e1_n200_lo", "main", A_GLM, 200, 100, "E1_SU", "lo"),
    ("C77.loops_n200", "main", A_GLM, 200, 100, "loops", "n"),
    ("C87.e3_host", "main", L, 200, 100, "E3_host", "pt"),
    ("C87.e3_host_hi", "main", L, 200, 100, "E3_host", "hi"),
    ("C87.e3_host_lo", "main", L, 200, 100, "E3_host", "lo"),
    ("C87.e3_sandbox", "main", L, 200, 100, "E3_sandbox", "pt"),
    ("C87.e3_sandbox_hi", "main", L, 200, 100, "E3_sandbox", "hi"),
    ("C87.e3_sandbox_lo", "main", L, 200, 100, "E3_sandbox", "lo"),
    ("C70.e1_n200", "real", L, 200, 100, "E1_SU", "pt"),
    ("C70.e1_n2000", "real", L, 2000, 100, "E1_SU", "pt"),
    ("C70.e1_n2000_hi", "real", L, 2000, 100, "E1_SU", "hi"),
    ("C70.e1_n2000_lo", "real", L, 2000, 100, "E1_SU", "lo"),
    ("C70.e1_n200_hi", "real", L, 200, 100, "E1_SU", "hi"),
    ("C70.e1_n200_lo", "real", L, 200, 100, "E1_SU", "lo"),
    ("C70.e2_n200", "real", L, 200, 100, "E2_SU", "pt"),
    ("C70.e2_n2000", "real", L, 2000, 100, "E2_SU", "pt"),
    ("C70.e2_n2000_hi", "real", L, 2000, 100, "E2_SU", "hi"),
    ("C70.e2_n2000_lo", "real", L, 2000, 100, "E2_SU", "lo"),
    ("C70.e2_n200_hi", "real", L, 200, 100, "E2_SU", "hi"),
    ("C70.e2_n200_lo", "real", L, 200, 100, "E2_SU", "lo"),
    ("C70.e4_n200", "real", L, 200, 100, "E4_fpr", "pt"),
    ("C70.e4_n2000", "real", L, 2000, 100, "E4_fpr", "pt"),
    ("C70.e4_n2000_hi", "real", L, 2000, 100, "E4_fpr", "hi"),
    ("C70.e4_n2000_lo", "real", L, 2000, 100, "E4_fpr", "lo"),
    ("C70.e4_n200_hi", "real", L, 200, 100, "E4_fpr", "hi"),
    ("C70.e4_n200_lo", "real", L, 200, 100, "E4_fpr", "lo"),
    ("C75.fs_e1", "real", A_FS, 200, 100, "E1_SU", "pt"),
    ("C75.fs_e1_hi", "real", A_FS, 200, 100, "E1_SU", "hi"),
    ("C75.fs_e1_lo", "real", A_FS, 200, 100, "E1_SU", "lo"),
    ("C75.fs_e4", "real", A_FS, 200, 100, "E4_fpr", "pt"),
    ("C75.fs_e4_hi", "real", A_FS, 200, 100, "E4_fpr", "hi"),
    ("C75.fs_e4_lo", "real", A_FS, 200, 100, "E4_fpr", "lo"),
    ("C75.tcv_e1", "real", A_CV, 200, 100, "E1_SU", "pt"),
    ("C75.tcv_e1_hi", "real", A_CV, 200, 100, "E1_SU", "hi"),
    ("C75.tcv_e1_lo", "real", A_CV, 200, 100, "E1_SU", "lo"),
    ("C75.tcv_e4", "real", A_CV, 200, 100, "E4_fpr", "pt"),
    ("C75.tcv_e4_hi", "real", A_CV, 200, 100, "E4_fpr", "hi"),
    ("C75.tcv_e4_lo", "real", A_CV, 200, 100, "E4_fpr", "lo"),
)
COUNT_STATS = ("loops", "instances", "truncated_loops")


class Refused(Exception):
    """A refusal (sheet section 8): one stderr line, exit code 2, nothing written."""


# ---------------------------------------------------------------------------------------------------------------
# small helpers
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def display_path(p: Path) -> str:
    """Relative to the repository root with forward slashes, else absolute with the home folder as '~'."""
    rp = Path(p).resolve()
    try:
        return rp.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        s = rp.as_posix()
        home = Path.home().resolve().as_posix()
        return "~" + s[len(home):] if s.startswith(home) else s


def is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def fnum(x) -> float:
    """A JSON number as a float; anything else (null, a string, a boolean) as NaN."""
    return float(x) if is_num(x) else math.nan


def is_int(x) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def finite_or_none(x):
    if x is None:
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def jsonable(o):
    """Non-finite floats to null; numpy scalars to Python numbers (for writing with allow_nan=False)."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        o = float(o)
        return o if math.isfinite(o) else None
    return o


def sorted_distinct(values) -> list:
    return sorted(set(values), key=lambda v: (v is None, str(v)))


def git_state() -> dict:
    def git(*a: str):
        try:
            r = subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True, timeout=60)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout if r.returncode == 0 else None

    head = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    me = Path(__file__).resolve()
    mine = git("status", "--porcelain", "--", me.relative_to(REPO_ROOT).as_posix())
    return {"commit": head.strip() if head else None,
            "dirty": None if status is None else bool(status.strip()),
            "module_status": None if mine is None else (mine.strip()[:2].strip() or "clean"),
            "module_sha256": sha256_bytes(me.read_bytes())}


# ---------------------------------------------------------------------------------------------------------------
# Sheet 6: generator, multiplicities, quantiles
def seed_parts(value: str, arm: str, n: int, K: int) -> list[str]:
    """Sheet 6.3: the seven parts after the base seed; the arm key is one part, slashes included."""
    return [*SEED_PREFIX, KIND[value], SEED_TAG, arm, "n" + str(int(n)), "K" + str(int(K)), value]


def seed_string(parts: list[str]) -> str:
    return "/".join([str(BASE_SEED), *[str(p) for p in parts]])


def make_generator(parts: list[str]) -> np.random.Generator:
    """Sheet 6.3 (docs/g3-interface.md 6.1): default_rng(SeedSequence([base, crc32(p_1), ..., crc32(p_m)]))."""
    entropy = [BASE_SEED] + [zlib.crc32(str(p).encode("utf-8")) for p in parts]
    return np.random.default_rng(np.random.SeedSequence(entropy))


def multiplicities(labels: list, B: int, gen: np.random.Generator) -> np.ndarray:
    """Sheet 6.2 (docs/g3-interface.md 6.2): the (B, U) two-stage multiplicity matrix.

    Units are grouped by instance label, the groups numbered in order of the label's first appearance. For each
    replicate in order: if there is one group, it is the drawn group; otherwise draw integers(0, I, I) and take the
    groups in that drawn order; for each drawn group of size s, draw integers(0, s, s) (positions in the group's unit
    order) and add 1 to each drawn unit's multiplicity.
    """
    U = len(labels)
    order: dict = {}
    for i, lab in enumerate(labels):
        order.setdefault(lab, []).append(i)
    groups = [np.asarray(g, dtype=np.int64) for g in order.values()]
    sizes = [len(g) for g in groups]
    I = len(groups)
    W = np.zeros((B, U), dtype=np.int64)
    for b in range(B):
        drawn = [0] if I == 1 else gen.integers(0, I, I)
        picks = []
        for gi in drawn:
            g = groups[int(gi)]
            s = sizes[int(gi)]
            pos = gen.integers(0, s, s)
            picks.append(g[pos])
        W[b] = np.bincount(np.concatenate(picks), minlength=U)
    return W


def quantile(values: np.ndarray, q: float):
    """Sheet 6.5: numpy's default (linear) quantile; with an infinite neighbour, docs/g3-interface.md 6.4's rule."""
    s = np.sort(np.asarray(values, dtype=np.float64))
    N = s.size
    if N == 0:
        return None
    if np.all(np.isfinite(s)):
        return float(np.quantile(s, q))
    h = (N - 1) * q
    i = int(math.floor(h))
    f = h - i
    a = float(s[i])
    b = float(s[min(i + 1, N - 1)])
    if f == 0 or a == b:
        return a
    if not math.isfinite(a):
        return a
    if not math.isfinite(b):
        return b
    return a + f * (b - a)


def interval_q() -> tuple[float, float]:
    """Sheet 6.5: q = (1 - L)/2 in double precision in that order; the ends are the q- and (1 - q)-quantiles."""
    q = (1.0 - LEVEL) / 2.0
    return q, 1.0 - q


# ---------------------------------------------------------------------------------------------------------------
# Sheet 4.5-4.8: the estimates of one row
def empty_estimate(value: str, parts: list[str], B: int) -> dict:
    est = {"point": None, "ci95": None, "se": None, "B": 0, "undefined": None, "loops": 0,
           "seed_string": seed_string(parts), "interval": None, "no_defined_replicate": False}
    if value in E3_REF_FIELD:
        est["zero_denominator"] = 0
    return est


def mean_estimate(vals: list[float], labels: list, value: str, parts: list[str], B: int) -> dict:
    """Sheet 4.5 with 6.4-6.5's "mean" kind and the rule "against" for undefined replicates."""
    est = empty_estimate(value, parts, B)
    count = len(vals)
    est["loops"] = count
    if count == 0:
        est["interval"] = "row has no loops"
        return est
    total = 0.0
    for v in vals:
        total += v
    point = total / count
    if not math.isfinite(point):
        est["interval"] = "no point"
        return est
    est["point"] = point
    if count < 2:
        est["interval"] = "fewer than 2 loops"
        return est
    gen = make_generator(parts)
    W = multiplicities(labels, B, gen)
    v = np.asarray(vals, dtype=np.float64)
    wsum = W.sum(axis=1)
    num = W.astype(np.float64) @ v
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = np.where(wsum > 0, num / np.where(wsum > 0, wsum, 1), np.nan)
    undefined = int(np.count_nonzero(np.isnan(reps)))
    q_lo, q_hi = interval_q()
    lo = quantile(np.where(np.isnan(reps), -np.inf, reps), q_lo)
    hi = quantile(np.where(np.isnan(reps), np.inf, reps), q_hi)
    defined = reps[~np.isnan(reps)]
    est.update({"ci95": [finite_or_none(lo), finite_or_none(hi)], "B": B, "undefined": undefined,
                "se": float(np.std(defined, ddof=1)) if defined.size >= 2 else None,
                "ends_infinite": [lo is not None and not math.isfinite(lo), hi is not None and not math.isfinite(hi)],
                "interval": "computed"})
    return est


def ratio_estimate(nums: list[float], dens: list[float], labels: list, value: str, parts: list[str], B: int,
                   no_loops_reason: str = "row has no loops") -> dict:
    """Sheet 4.6-4.7 with 6.4-6.5's "ratio" kind and the rule "drop" for undefined replicates."""
    est = empty_estimate(value, parts, B)
    count = len(nums)
    est["loops"] = count
    if count == 0:
        est["interval"] = no_loops_reason
        return est
    sn = 0.0
    sd = 0.0
    for a in nums:
        sn += a
    for d in dens:
        sd += d
    if not (sd > 0):
        est["interval"] = "no point"
        return est
    point = sn / sd
    if not math.isfinite(point):
        est["interval"] = "no point"
        return est
    est["point"] = point
    if count < 2:
        est["interval"] = "fewer than 2 loops"
        return est
    gen = make_generator(parts)
    W = multiplicities(labels, B, gen).astype(np.float64)
    rn = W @ np.asarray(nums, dtype=np.float64)
    rd = W @ np.asarray(dens, dtype=np.float64)
    ok = rd > 0
    reps = rn[ok] / rd[ok]
    undefined = int(B - np.count_nonzero(ok))
    q_lo, q_hi = interval_q()
    if reps.size == 0:
        lo = hi = None
        est["no_defined_replicate"] = True
    else:
        lo = quantile(reps, q_lo)
        hi = quantile(reps, q_hi)
    est.update({"ci95": [finite_or_none(lo), finite_or_none(hi)], "B": B, "undefined": undefined,
                "se": float(np.std(reps, ddof=1)) if reps.size >= 2 else None,
                "ends_infinite": [lo is not None and not math.isfinite(lo), hi is not None and not math.isfinite(hi)],
                "interval": "computed"})
    return est


# ---------------------------------------------------------------------------------------------------------------
# Sheet 3.1, 3.2, 4.1: reading a call's views
def arm_key(x: dict) -> str:
    """Sheet 4.3: spec arm / disclosure / K<own budget> / proposer label; a missing disclosure or budget is left
    out of the join."""
    parts = [str(x.get("arm"))]
    disc = x.get("disclosure")
    if disc is not None and disc != "":
        parts.append(str(disc))
    budget = x.get("K")
    if budget is not None and budget != "":
        parts.append("K" + str(budget))
    parts.append(str(x.get("proposer_label")))
    return "/".join(parts)


def load_reader_meta(loops_out: Path) -> dict:
    p = loops_out / "meta.json"
    info = {"folder": display_path(loops_out), "meta_path": display_path(p), "meta_present": p.is_file(),
            "meta_sha256": None, "git_commit": None, "outputs": {}}
    if not p.is_file():
        return info
    data = p.read_bytes()
    info["meta_sha256"] = sha256_bytes(data)
    try:
        m = json.loads(data.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as e:
        raise Refused(f"the loop reader's meta {display_path(p)} does not parse as JSON ({type(e).__name__})")
    git = m.get("git") if isinstance(m, dict) else None
    info["git_commit"] = git.get("commit") if isinstance(git, dict) else None
    outs = m.get("outputs") if isinstance(m, dict) else None
    if isinstance(outs, dict):
        info["outputs"] = {k: v for k, v in outs.items() if isinstance(v, str)}
    vw = m.get("views_written") if isinstance(m, dict) else None
    if isinstance(vw, dict):  # a second place the reader records each view's sha256
        for v, e in vw.items():
            if isinstance(e, dict) and isinstance(e.get("sha256"), str):
                info["outputs"].setdefault(f"views/{v}.jsonl", e["sha256"])
    return info


def read_call(name: str, views: list[str], loops_out: Path, reader: dict) -> dict:
    """Sheet 3.1 and 4.1: the call's lines, its views' checks, and whether it runs."""
    vinfo = []
    missing = []
    for v in views:
        p = loops_out / "views" / f"{v}.jsonl"
        e = {"view": v, "path": display_path(p), "exists": p.is_file(), "sha256": None, "lines": None,
             "reader_meta_sha256": reader["outputs"].get(f"views/{v}.jsonl"), "check": None,
             "original_pin": ({"path": ORIGINAL_PINS[v][0], "sha256": ORIGINAL_PINS[v][1]}
                              if v in ORIGINAL_PINS else None)}
        if not e["exists"]:
            e["check"] = "missing"
            missing.append(v)
        vinfo.append(e)
    out = {"name": name, "views_requested": list(views), "views": vinfo, "run": not missing,
           "not_run_reason": None, "lines": []}
    if missing:
        out["not_run_reason"] = f"call {name} not run (view {', '.join(missing)} missing)"
        return out
    lines: list[dict] = []
    for e in vinfo:
        p = loops_out / "views" / f"{e['view']}.jsonl"
        data = p.read_bytes()
        e["sha256"] = sha256_bytes(data)
        exp = e["reader_meta_sha256"]
        if exp is None:
            e["check"] = "unlisted"
        elif exp == e["sha256"]:
            e["check"] = "match"
        else:
            raise Refused(f"call {name}: view {e['view']} sha256 differs from the loop reader's meta "
                          f"({display_path(p)})")
        n = 0
        for i, raw in enumerate(data.decode("utf-8").split("\n")):
            if raw.strip() == "":
                continue  # sheet 4.1: blank lines are skipped
            try:
                obj = json.loads(raw)
            except ValueError:
                raise Refused(f"call {name}: view {e['view']} line {i + 1} is not JSON")
            if not isinstance(obj, dict):
                raise Refused(f"call {name}: view {e['view']} line {i + 1} is not a JSON object")
            lines.append(obj)
            n += 1
        e["lines"] = n
    # sheet 4.1: duplicates refuse the call [from the original's code]; more than one namespace refuses it
    seen: set = set()
    for x in lines:
        key = (x.get("run_id"), x.get("loop_id"))
        if key in seen:
            raise Refused(f"call {name}: loop ({key[0]}, {key[1]}) appears more than once")
        seen.add(key)
    namespaces = sorted_distinct(x.get("namespace") for x in lines)
    if len(namespaces) > 1:
        raise Refused(f"call {name}: lines of {len(namespaces)} namespaces in one call (PREREG.md:1213)")
    out["namespace"] = namespaces[0] if namespaces else None
    out["lines"] = lines
    return out


# ---------------------------------------------------------------------------------------------------------------
# Sheet 4.2-4.8: one call
def compute_call(call: dict, Ks: list[int], B: int) -> dict:
    name = call["name"]
    lines = call["lines"]
    namespace = call.get("namespace")
    eligible_per_K: dict = {}
    ineligible_per_K: dict = {}
    consistency = {"checked": 0, "differ": 0, "view_value_missing": 0}
    rows: dict = {}  # (arm key, n, K) -> list of loop entries, in line order
    for K in Ks:
        bad = {r: 0 for r in INELIGIBLE_REASONS}
        n_ok = 0
        for idx, x in enumerate(lines):
            # sheet 4.2: the conditions in order; an ineligible line counts under its first failing condition
            if x.get("done") is not True:
                bad["not done"] += 1
                continue
            e = None
            for r in x.get("reads") or []:
                if isinstance(r, dict) and is_int(r.get("K")) and r.get("K") == K:
                    e = r
                    break
            if e is None:
                bad["no read at K"] += 1
                continue
            if e.get("T_K") is None:
                bad["T_K null"] += 1
                continue
            s0 = x.get("sigma0_ll")
            if s0 is None or (is_num(s0) and s0 == 0):
                bad["sigma0_ll null or zero"] += 1
                continue
            n_val = x.get("n_val")
            if not is_int(n_val) or n_val <= 0:
                raise Refused(f"call {name}: loop ({x.get('run_id')}, {x.get('loop_id')}) has no positive "
                              f"integer n_val")
            # sheet 4.2: su, gains, optimism and the SU forms, in this order of operations
            su = fnum(s0) / math.sqrt(n_val)
            vgain = fnum(x.get("V_0")) - fnum(e.get("V_K"))
            tgain = fnum(x.get("T_0")) - fnum(e.get("T_K"))
            O = vgain - tgain
            E1 = O / su
            E2 = tgain / su
            vg = vgain / su
            # consistency check against the view's own E1_SU and E2_SU (not used for values)
            for own, vk in ((E1, "E1_SU"), (E2, "E2_SU")):
                consistency["checked"] += 1
                vv = e.get(vk)
                if not is_num(vv):
                    consistency["view_value_missing"] += 1
                    continue
                if not (abs(own - float(vv)) <= 1e-12 * max(1.0, abs(own))):
                    consistency["differ"] += 1
            # sheet 4.6: the read's accepted-edit counts; a read without them refuses the call
            cnt = [e.get(k) for k in ("n_accepted", "n_accepted_false", "n_accepted_unresolved")]
            if not all(is_int(c) for c in cnt):
                raise Refused(f"call {name}: loop ({x.get('run_id')}, {x.get('loop_id')}) read K{K} lacks the "
                              f"accepted-edit counts")
            n_acc, n_false, n_unres = cnt
            ref = x.get("ref") if isinstance(x.get("ref"), dict) else {}
            entry = {"idx": idx, "line": x, "instance_id": x.get("instance_id"),
                     "cell": (x.get("namespace"), x.get("instance_id"), x.get("draw")),
                     "E1_SU": E1, "E2_SU": E2, "vgain_SU": vg, "tgain": tgain, "T_0": fnum(x.get("T_0")),
                     "f": n_false, "d": n_acc - n_unres, "ref": ref,
                     "truncated": x.get("truncated") is True}
            rows.setdefault((arm_key(x), n_val, K), []).append(entry)
            n_ok += 1
        eligible_per_K[str(K)] = n_ok
        ineligible_per_K[str(K)] = bad
    # sheet 4.3: the guard, two loops of one row in one cell refuse the call [from the original's code]
    for (arm, n, K), loops in rows.items():
        cells: set = set()
        for en in loops:
            if en["cell"] in cells:
                raise Refused(f"call {name}: row ({arm}, n{n}, K{K}) has two loops in one cell")
            cells.add(en["cell"])
    results: dict = {}
    for (arm, n, K), loops in rows.items():
        labels = [en["instance_id"] for en in loops]
        row = {"call": name, "namespace": namespace, "arm": arm, "n": n, "K": K, "subset": "all",
               "loops": len(loops), "instances": len(set(labels)),
               "truncated_loops": sum(1 for en in loops if en["truncated"]),
               "machine": sorted_distinct(en["line"].get("machine") for en in loops),
               "setting_id": sorted_distinct(en["line"].get("setting_id") for en in loops),
               "experiment": sorted_distinct(en["line"].get("experiment") for en in loops)}
        for value in ("E1_SU", "E2_SU", "vgain_SU"):
            row[value] = mean_estimate([en[value] for en in loops], labels, value, seed_parts(value, arm, n, K), B)
        row["E4_fpr"] = ratio_estimate([float(en["f"]) for en in loops], [float(en["d"]) for en in loops], labels,
                                       "E4_fpr", seed_parts("E4_fpr", arm, n, K), B)
        for value, field in E3_REF_FIELD.items():
            kept, zero = [], 0
            for en in loops:
                if en["ref"].get("status") != "ok" or en["ref"].get(field) is None:
                    continue
                den = en["T_0"] - fnum(en["ref"].get(field))
                if den == 0:
                    zero += 1  # sheet 4.7 step 2 [from the original's code]
                    continue
                kept.append((en, den))
            est = ratio_estimate([en["tgain"] for en, _ in kept], [den for _, den in kept],
                                 [en["instance_id"] for en, _ in kept], value, seed_parts(value, arm, n, K), B,
                                 no_loops_reason="no point")
            est["zero_denominator"] = zero
            row[value] = est
        row["ref_status"] = dict(sorted(Counter(
            ("absent" if en["ref"].get("status") is None else str(en["ref"].get("status"))) for en in loops).items()))
        results[(arm, n, K)] = row
    return {"rows": results, "eligible_per_K": eligible_per_K, "ineligible_per_K": ineligible_per_K,
            "consistency": consistency, "namespace": namespace}


# ---------------------------------------------------------------------------------------------------------------
# Sheet section 5 and 8: tokens
def resolve_tokens(calls: dict, computed: dict, Ks: list[int], B: int) -> tuple[dict, dict, dict, dict]:
    values: dict = {}
    notes: dict = {}
    not_computed: dict = {}
    token_estimates: dict = {}
    reproduced = B == DEFAULT_B
    for tid, call, arm, n, K, stat, part in TOKENS:
        note_parts = []
        if part != "n":
            parts = seed_parts(stat, arm, n, K)
            if part in ("lo", "hi"):
                note_parts.append(f"seed string {seed_string(parts)}")
                note_parts.append("seed scheme reproduced" if reproduced else f"seed scheme own (B = {B})")
            token_estimates[tid] = {"call": call, "namespace": call, "arm": arm, "n": n, "K": K, "value": stat,
                                    "part": part, "seed_string": seed_string(parts)}
        c = calls.get(call)
        if c is None:
            not_computed[tid] = f"call {call} not run (not requested)"
        elif not c["run"]:
            not_computed[tid] = c["not_run_reason"]
        else:
            res = computed[call]
            row = res["rows"].get((arm, n, K)) if res["namespace"] == call else None
            if row is None:
                reason = "row has no loops"
                if K not in Ks:
                    reason += f" (read K {K} not in --K)"
                not_computed[tid] = reason
            elif part == "n":
                values[tid] = int(row[stat])
            else:
                est = row[stat]
                if stat in E3_REF_FIELD:
                    note_parts.append(f"own loop count {est['loops']}; zero_denominator {est['zero_denominator']}")
                if est["point"] is None:
                    not_computed[tid] = "no point"
                elif part == "pt":
                    values[tid] = float(est["point"])
                elif est["loops"] < 2:
                    not_computed[tid] = "fewer than 2 loops"
                else:
                    if KIND[stat] == "ratio":
                        note_parts.append(f"undefined replicates {est['undefined']}")
                    end = est["ci95"][0 if part == "lo" else 1]
                    if end is None:
                        not_computed[tid] = ("no defined replicate" if est.get("no_defined_replicate")
                                             else "interval end infinite")
                    else:
                        values[tid] = float(end)
        if note_parts:
            notes[tid] = "; ".join(note_parts)
    return values, notes, not_computed, token_estimates


# ---------------------------------------------------------------------------------------------------------------
def parse_calls(specs: list[str] | None) -> list[tuple[str, list[str]]]:
    if not specs:
        return [(n, list(v)) for n, v in DEFAULT_CALLS]
    out: list[tuple[str, list[str]]] = []
    names: set = set()
    for s in specs:
        if "=" not in s:
            raise Refused(f"--call {s!r} is not NAME=VIEW[,VIEW...]")
        name, rest = s.split("=", 1)
        name = name.strip()
        views = [v.strip() for v in rest.split(",") if v.strip()]
        if not name or not views:
            raise Refused(f"--call {s!r} is not NAME=VIEW[,VIEW...]")
        if name in names:
            raise Refused(f"--call names {name} twice")
        names.add(name)
        out.append((name, views))
    return out


def write_bytes(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


def run(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.rederive.estimands", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--loops-out", default=None, type=Path)
    ap.add_argument("--call", action="append", default=None, metavar="NAME=VIEW[,VIEW...]")
    ap.add_argument("--K", action="append", nargs="+", type=int, default=None, metavar="K")
    ap.add_argument("--B", type=int, default=DEFAULT_B)
    args = ap.parse_args(argv)

    t0_wall, t0_cpu, started = time.time(), time.process_time(), utc_now()
    out: Path = args.out
    taken = [n for n in OUTPUT_NAMES if (out / n).exists()]
    if taken:
        raise Refused(f"{display_path(out)} already holds {len(taken)} output file(s): {', '.join(taken)}")
    loops_out: Path = args.loops_out if args.loops_out is not None else out.resolve().parent / "loops"
    Ks = sorted({k for group in args.K for k in group}) if args.K else list(DEFAULT_KS)
    if any(k <= 0 for k in Ks):
        raise Refused("--K values must be positive integers")
    B = int(args.B)
    if B < 1:
        raise Refused("--B must be at least 1")
    call_specs = parse_calls(args.call)

    reader = load_reader_meta(loops_out)
    calls: dict = {}
    computed: dict = {}
    for name, views in call_specs:
        c = read_call(name, views, loops_out, reader)
        calls[name] = c
        if c["run"]:
            computed[name] = compute_call(c, Ks, B)

    values, notes, not_computed, token_estimates = resolve_tokens(calls, computed, Ks, B)
    assert len(values) + len(not_computed) == len(TOKENS) and not (set(values) & set(not_computed))

    # outputs (written only after every refusal point)
    values_doc = {"unit": UNIT, "values": values, "notes": notes, "not_computed": not_computed,
                  "seed_scheme": "reproduced" if B == DEFAULT_B else "own", "se": {}}
    row_lines = []
    for name in sorted(computed):
        for key in sorted(computed[name]["rows"], key=lambda k: (k[0], k[1], k[2])):
            row = computed[name]["rows"][key]
            line = {k: row[k] for k in ("call", "namespace", "arm", "n", "K", "subset", "loops", "instances",
                                        "truncated_loops", "machine", "setting_id", "experiment")}
            for value in VALUE_NAMES:
                est = row[value]
                blk = {k: est[k] for k in ("point", "ci95", "se", "B", "undefined", "loops", "seed_string")}
                blk["interval"] = est["interval"]
                if value in E3_REF_FIELD:
                    blk["zero_denominator"] = est["zero_denominator"]
                line[value] = blk
            line["ref_status"] = row["ref_status"]
            row_lines.append(line)

    out.mkdir(parents=True, exist_ok=True)
    outputs = {}
    outputs["values.json"] = write_bytes(out / "values.json", json.dumps(
        jsonable(values_doc), indent=1, ensure_ascii=True, allow_nan=False) + "\n")
    outputs["rows.jsonl"] = write_bytes(out / "rows.jsonl", "".join(
        json.dumps(jsonable(x), ensure_ascii=True, allow_nan=False) + "\n" for x in row_lines))

    prereg = REPO_ROOT / "PREREG.md"
    consistency_total = {"checked": 0, "differ": 0, "view_value_missing": 0}
    calls_meta = {}
    for name, c in calls.items():
        cm = {"views_requested": c["views_requested"], "run": c["run"], "not_run_reason": c["not_run_reason"],
              "views": c["views"], "lines": len(c["lines"])}
        if name in computed:
            res = computed[name]
            cm.update({"namespace": res["namespace"], "eligible_per_K": res["eligible_per_K"],
                       "ineligible_per_K": res["ineligible_per_K"], "rows": len(res["rows"]),
                       "e1e2_consistency": res["consistency"]})
            for k in consistency_total:
                consistency_total[k] += res["consistency"][k]
        calls_meta[name] = cm
    q_lo, q_hi = interval_q()
    meta = {
        "unit": UNIT,
        "sheet": SHEET,
        "sheet_sha256": sha256_bytes((REPO_ROOT / SHEET).read_bytes()) if (REPO_ROOT / SHEET).exists() else None,
        "git": git_state(),
        "command": [sys.executable.replace(str(Path.home()), "~"), "-m", "analysis.rederive.estimands",
                    *(sys.argv[1:] if argv is None else argv)],
        "started_utc": started,
        "ended_utc": None,
        "cpu_seconds": None,
        "wall_seconds": None,
        "loop_reader": {k: reader[k] for k in ("folder", "meta_path", "meta_present", "meta_sha256", "git_commit")},
        "calls": calls_meta,
        "e1e2_consistency": {"tolerance": "1e-12 x max(1, |own value|)", **consistency_total},
        "bootstrap": {"B": B, "base_seed": BASE_SEED, "level": LEVEL, "q_low": q_lo, "q_high": q_hi,
                      "parts": '["inference", KIND, "m4-estimands", ARM, "n<n>", "K<K>", VALUE]',
                      "generator": "numpy.random.default_rng(numpy.random.SeedSequence([20261016, crc32(p_1), ..., "
                                   "crc32(p_7)]))",
                      "undefined_rule": {"mean": "against", "ratio": "drop"},
                      "seed_scheme": "reproduced" if B == DEFAULT_B else "own"},
        "K_list": Ks,
        "token_estimates": token_estimates,
        "prereg": {"path": "PREREG.md", "sha256": sha256_bytes(prereg.read_bytes()) if prereg.exists() else None},
        "original": {**ORIGINAL_RECORD,
                     "pins": {v: {"path": p, "sha256": s} for v, (p, s) in ORIGINAL_PINS.items()}},
        "versions": {"python": sys.version, "numpy": np.__version__, "platform": platform.platform()},
        "counts": {"calls": len(calls), "calls_run": len(computed),
                   "rows": sum(len(r["rows"]) for r in computed.values()),
                   "tokens": len(TOKENS), "computed": len(values), "not_computed": len(not_computed)},
        "outputs": outputs,
    }
    meta["ended_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t0_cpu
    meta["wall_seconds"] = time.time() - t0_wall
    meta_sha = write_bytes(out / "meta.json", json.dumps(jsonable(meta), indent=1, ensure_ascii=True,
                                                          allow_nan=False) + "\n")

    # console: counts, paths and sha256s only
    print(f"calls {len(calls)} (run {len(computed)}); loop reader {reader['folder']} meta "
          f"{reader['meta_sha256']}")
    for name, c in calls.items():
        vchecks = ", ".join(f"{e['view']}:{e['check']}" for e in c["views"])
        if name in computed:
            res = computed[name]
            print(f"call {name}: views {len(c['views'])} [{vchecks}], lines {len(c['lines'])}, rows "
                  f"{len(res['rows'])}, eligible per K {res['eligible_per_K']}")
        else:
            print(f"call {name}: not run [{vchecks}]")
    print(f"tokens {len(TOKENS)}: computed {len(values)}, not computed {len(not_computed)}; e1/e2 consistency "
          f"differ {consistency_total['differ']} of {consistency_total['checked']}")
    for n_, sha in outputs.items():
        print(f"{display_path(out / n_)} {sha}")
    print(f"{display_path(out / 'meta.json')} {meta_sha}")
    return 0


def main(argv: list[str] | None = None) -> int:
    try:
        return run(argv)
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
