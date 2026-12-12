"""Download, verify and parse the pinned OpenML files (stdlib urllib + scipy.io.arff; no new dependencies).

Files are cached under ``data/real/`` (gitignored) unless a cache directory is given.
- A download streams into a uniquely named temporary file in the cache directory while its md5 is computed.
  It is moved into place only if the md5 matches the pinned value, and the file on disk is verified again
  after the move. On any mismatch the file is deleted and ``ChecksumError`` is raised.
- A cached file is re-verified on every use, and a mismatch is refused (delete the file by hand to re-download).

Parsing is strict: before scipy runs, every ``@data`` row must have exactly one field per ``@attribute``
(``ValueError`` names the line otherwise; nothing is padded or dropped). Numeric targets are refused, since the
MVP is classification only.

Parsed tables are cached next to the ARFF as ``.npz`` (no pickles) plus a ``.json`` sidecar, both written
atomically. The sidecar holds a cache key (source md5, parser, numpy and scipy versions, target) and a sha256 of
the parsed content, which is checked before the cache is reused. A stale, unreadable or mismatching cache is
re-parsed; ``Table.parsed_cache`` records which happened.

    uv run python -m real.download --datasets electricity [--cache-dir PATH]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import tempfile
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from bottomless.seeds import REPO_ROOT

from .datasets import DATASETS, RealDataset, get

DEFAULT_CACHE = REPO_ROOT / "data" / "real"
PARSER_VERSION = 2
USER_AGENT = "bottomless-real/0.2 (research; python urllib)"
CHUNK = 1 << 20


class ChecksumError(RuntimeError):
    """A downloaded or cached file does not match its pinned md5."""


@dataclass
class Table:
    """A parsed ARFF file. Nominal features are coded by their declared category order; missing is NaN."""

    name: str
    X: np.ndarray  # float64, (n_rows, n_features), target excluded
    labels: np.ndarray  # str, raw target labels (missing targets are refused)
    feature_names: tuple[str, ...]
    feature_kinds: tuple[str, ...]  # "numeric" or "nominal"
    categories: tuple[tuple[str, ...] | None, ...]
    source_md5: str
    content_sha256: str = ""
    parsed_cache: str = ""  # "verified" (reused after its sha256 matched), or why it was parsed afresh


def md5_file(path: Path) -> str:
    h = hashlib.md5(usedforsecurity=False)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_md5(path: Path, expected: str) -> None:
    got = md5_file(path)
    if got != expected.lower():
        raise ChecksumError(f"{path}: md5 {got} does not match the pinned {expected}; refusing to use it")


def arff_path(ds: RealDataset, cache_dir: Path | None = None) -> Path:
    return Path(cache_dir or DEFAULT_CACHE) / f"openml-{ds.openml_id}-v{ds.version}-{ds.name}.arff"


def _write_atomic(path: Path, data: bytes) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        Path(tmp).replace(path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def fetch(ds: RealDataset | str, cache_dir: Path | None = None, *, url: str | None = None,
          download: bool = True, timeout: float = 120.0) -> Path:
    """Return the path of the verified ARFF file, downloading it first if it is not cached."""
    ds = get(ds) if isinstance(ds, str) else ds
    path = arff_path(ds, cache_dir)
    if path.exists():
        verify_md5(path, ds.md5)
        return path
    if not download:
        raise FileNotFoundError(f"{path} is not cached and download=False")
    path.parent.mkdir(parents=True, exist_ok=True)
    src = url or ds.url
    req = urllib.request.Request(src, headers={"User-Agent": USER_AGENT})
    h = hashlib.md5(usedforsecurity=False)
    n_bytes = 0
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".part")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(req, timeout=timeout) as resp:
            final_url = resp.geturl()
            stream = gzip.GzipFile(fileobj=resp) if resp.headers.get("Content-Encoding", "") == "gzip" else resp
            for chunk in iter(lambda: stream.read(CHUNK), b""):
                h.update(chunk)
                out.write(chunk)
                n_bytes += len(chunk)
        if h.hexdigest() != ds.md5.lower():
            raise ChecksumError(f"{src}: downloaded md5 {h.hexdigest()} does not match the pinned {ds.md5}; "
                                "file discarded")
        tmp.replace(path)
        try:
            verify_md5(path, ds.md5)  # the file actually on disk
        except ChecksumError:
            path.unlink(missing_ok=True)
            raise
    finally:
        tmp.unlink(missing_ok=True)
    prov = {"dataset": ds.name, "openml_id": ds.openml_id, "version": ds.version, "url": src,
            "final_url": final_url, "md5": h.hexdigest(), "bytes": n_bytes,
            "downloaded_utc": datetime.now(timezone.utc).isoformat()}
    _write_atomic(path.with_name(path.stem + ".provenance.json"), json.dumps(prov, indent=1).encode())
    return path


def _count_fields(line: str) -> int:
    """Fields in one dense ARFF data row: commas outside quotes. A quote opens only at the start of a field.
    Returns -1 for an unterminated quote."""
    if "'" not in line and '"' not in line:
        return line.count(",") + 1
    n, quote, esc, start = 1, None, False, True
    for ch in line:
        if quote:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
        elif ch == ",":
            n, start = n + 1, True
        elif start and ch in "'\"":
            quote, start = ch, False
        elif not ch.isspace():
            start = False
    return -1 if quote else n


def scan_arff(path: Path) -> int:
    """Check that every @data row has one field per @attribute; return the number of data rows."""
    n_attr, in_data, rows = 0, False, 0
    with Path(path).open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            s = line.strip()
            if not s or s.startswith("%"):
                continue
            if not in_data:
                low = s.lower()
                if low.startswith("@attribute"):
                    n_attr += 1
                elif low.startswith("@data"):
                    in_data = True
                continue
            if s.startswith("{"):
                raise ValueError(f"{path}: line {lineno}: sparse ARFF rows are not supported")
            n = _count_fields(s)
            if n != n_attr:
                found = "an unterminated quote" if n < 0 else f"{n} fields"
                raise ValueError(f"{path}: line {lineno}: expected {n_attr} fields, found {found}")
            rows += 1
    if not in_data or n_attr == 0:
        raise ValueError(f"{path}: no @attribute declarations or no @data section")
    return rows


def content_sha256(X: np.ndarray, labels: np.ndarray) -> str:
    h = hashlib.sha256(json.dumps({"shape": list(np.shape(X))}).encode())
    h.update(np.ascontiguousarray(X, dtype="<f8").tobytes())
    h.update(json.dumps(np.asarray(labels).astype(str).tolist()).encode())
    return h.hexdigest()


def parse_arff(path: Path, target: str, name: str = "", source_md5: str = "") -> Table:
    """Strictly parse a dense ARFF file with scipy. The target column is split off as string labels."""
    from scipy.io import arff

    n_rows = scan_arff(path)
    with Path(path).open(encoding="utf-8") as f:
        data, meta = arff.loadarff(f)
    if len(data) != n_rows:
        raise ValueError(f"{path}: scipy read {len(data)} rows but the scan found {n_rows}")
    names = list(meta.names())
    if target not in names:
        raise KeyError(f"{path}: target {target!r} not among the attributes")
    kind, _ = meta[target]
    if kind != "nominal":
        raise ValueError(f"{path}: target {target!r} is {kind}; only nominal (classification) targets are supported")
    feats = [c for c in names if c != target]
    X = np.empty((len(data), len(feats)), dtype=np.float64)
    kinds, cats = [], []
    for j, c in enumerate(feats):
        kind, values = meta[c]
        if kind == "numeric":
            X[:, j] = data[c].astype(np.float64)
            kinds.append("numeric")
            cats.append(None)
        elif kind == "nominal":
            uniq, inv = np.unique(np.char.decode(data[c], "utf-8"), return_inverse=True)
            codes = {v: float(i) for i, v in enumerate(values)}
            unknown = [u for u in uniq if u != "?" and u not in codes]
            if unknown:
                raise ValueError(f"{path}: {c} has values outside its declared categories: {unknown[:5]}")
            X[:, j] = np.array([codes.get(u, np.nan) for u in uniq], dtype=np.float64)[inv]
            kinds.append("nominal")
            cats.append(tuple(values))
        else:
            raise ValueError(f"{path}: attribute {c!r} has unsupported type {kind!r}")
    labels = np.char.decode(data[target], "utf-8").astype(str)
    if np.any(labels == "?") or np.any(labels == ""):
        raise ValueError(f"{path}: missing target labels are not supported")
    return Table(name, X, labels, tuple(feats), tuple(kinds), tuple(cats), source_md5, content_sha256(X, labels))


def cache_key(ds: RealDataset) -> dict:
    import importlib.metadata as md

    return {"source_md5": ds.md5, "parser_version": PARSER_VERSION, "target": ds.target,
            "numpy": md.version("numpy"), "scipy": md.version("scipy")}


def _read_parsed(ds: RealDataset, npz: Path, side: Path) -> tuple[Table | None, str]:
    if not (npz.exists() and side.exists()):
        return None, "absent"
    try:
        info = json.loads(side.read_text())
        if info.get("key") != cache_key(ds):
            return None, "stale: cache key differs"
        with np.load(npz, allow_pickle=False) as z:
            X, labels = z["X"], z["labels"]
        digest = content_sha256(X, labels)
        if digest != info.get("content_sha256"):
            return None, "stale: content sha256 mismatch"
        cats = tuple(tuple(c) if c is not None else None for c in info["categories"])
        return Table(ds.name, X, labels, tuple(info["feature_names"]), tuple(info["feature_kinds"]), cats, ds.md5,
                     digest, "verified"), "verified"
    except Exception as e:  # any unreadable cache is stale, never trusted
        return None, f"stale: unreadable ({type(e).__name__})"


def load_table(ds: RealDataset | str, cache_dir: Path | None = None, *, download: bool = True,
               url: str | None = None) -> Table:
    """Verified, parsed table for a pinned dataset (parsed cache reused only when its sha256 matches)."""
    ds = get(ds) if isinstance(ds, str) else ds
    path = fetch(ds, cache_dir, download=download, url=url)
    npz, side = path.with_suffix(".parsed.npz"), path.with_suffix(".parsed.json")
    t, status = _read_parsed(ds, npz, side)
    if t is not None:
        return t
    t = parse_arff(path, ds.target, ds.name, ds.md5)
    t.parsed_cache = f"parsed (cache {status})"
    fd, tmp = tempfile.mkstemp(dir=npz.parent, prefix=npz.name + ".", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez(f, X=t.X, labels=t.labels)
        Path(tmp).replace(npz)
    finally:
        Path(tmp).unlink(missing_ok=True)
    side_info = {"dataset": ds.name, "key": cache_key(ds), "content_sha256": t.content_sha256,
                 "feature_names": list(t.feature_names), "feature_kinds": list(t.feature_kinds),
                 "categories": [list(c) if c is not None else None for c in t.categories]}
    _write_atomic(side, json.dumps(side_info).encode())
    return t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", default=",".join(DATASETS), help="comma-separated pinned names")
    ap.add_argument("--cache-dir", type=Path, default=None)
    a = ap.parse_args()
    for name in a.datasets.split(","):
        ds = get(name)
        path = fetch(ds, a.cache_dir)
        print(f"{name}: {path} md5 ok ({path.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
