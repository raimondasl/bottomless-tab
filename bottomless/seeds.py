"""Seed derivation.

All randomness comes from one secret master key through keyed HMAC-SHA256. Each purpose gets a label
such as ``("instance", "tab-0001", "structure")``. Streams are therefore reproducible, independent
across purposes, and identical across arms that share a label (common random numbers).

The master key lives in ``private/master_seed`` (gitignored). It never enters a container, is never
printed, and is published only at release with the researcher's approval. Tests and examples use
``PUBLIC_TEST_KEY`` instead.

A copy of the key on another machine is checked against ``MASTER_KEY_FINGERPRINT``: a keyed hash of a fixed
label, which identifies the key without revealing it.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import secrets
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MASTER_SEED_PATH = REPO_ROOT / "private" / "master_seed"

# For tests and examples only. Never used for reported runs.
PUBLIC_TEST_KEY = b"bottomless-public-test-key-v1"

_LABEL_PREFIX = "bottomless/v1"

# fingerprint(load_master_key()) for the key created on 2026-10-02. Not secret: it cannot be inverted.
MASTER_KEY_FINGERPRINT = "840f0ad0f94bf49f"


def load_master_key(path: Path = MASTER_SEED_PATH) -> bytes:
    key = bytes.fromhex(Path(path).read_text().strip())
    if len(key) < 32:
        raise ValueError("master seed must hold at least 32 bytes")
    return key


def init_master_key(path: Path = MASTER_SEED_PATH) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already exists; refusing to overwrite the master seed")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(secrets.token_hex(32) + "\n")
    return path


def fingerprint(key: bytes) -> str:
    """First 16 hex digits of HMAC-SHA256(key, "bottomless/v1/fingerprint"); identifies a key, never reveals it."""
    return hmac.new(key, label("fingerprint").encode(), hashlib.sha256).hexdigest()[:16]


def label(*parts: str) -> str:
    for p in parts:
        if not p or "/" in p:
            raise ValueError(f"seed label parts must be non-empty and contain no '/': {parts!r}")
    return "/".join((_LABEL_PREFIX, *parts))


def seed_sequence(key: bytes, *parts: str) -> np.random.SeedSequence:
    digest = hmac.new(key, label(*parts).encode(), hashlib.sha256).digest()
    return np.random.SeedSequence(int.from_bytes(digest, "big"))


def rng(key: bytes, *parts: str) -> np.random.Generator:
    """A PCG64 generator for one purpose. Pin numpy (uv.lock): distribution streams may change across versions."""
    return np.random.Generator(np.random.PCG64(seed_sequence(key, *parts)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage the private master seed (never printed).")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create private/master_seed if it does not exist")
    sub.add_parser("check", help="confirm the master seed exists, is well formed and matches the fingerprint")
    args = parser.parse_args()
    if args.cmd == "init":
        path = init_master_key()
        print(f"created {path} (back it up somewhere safe; it is not in git)")
    elif args.cmd == "check":
        fp = fingerprint(load_master_key())
        if fp != MASTER_KEY_FINGERPRINT:
            raise SystemExit(f"{MASTER_SEED_PATH} is well formed but its fingerprint {fp} does not match "
                             f"{MASTER_KEY_FINGERPRINT}: this is not the project's master seed")
        print(f"{MASTER_SEED_PATH} is present, well formed, and matches fingerprint {fp}")


if __name__ == "__main__":
    main()
