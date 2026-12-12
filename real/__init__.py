"""Bottomless-real: pinned OpenML datasets, deduplicated and subsampled to the SCM tasks' regime (PLAN §9)."""

REAL_VERSION = "0.2.0"
# 0.1.0 (2026-10-03): pinned table, verified download, dedup, nested draws, G0 check
# 0.2.0 (2026-10-03): V' block (default on), draw fingerprint commits to block sizes, independent draw
#   re-derivation, strict ARFF field-count scan, sha256-verified parse cache, master-key fingerprint check
