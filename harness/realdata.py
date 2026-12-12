"""Bottomless-real's data source in the harness (PREREG §1 "before M3", §5.11; design §5.1).

A real loop names its own data namespace, ``real`` (``config.REAL_NAMESPACES``: the seed label of ``real.draws``' main
draws, ``LOOP_NAMESPACES``), and a pinned dataset as its instance: a run config names it by its lowercase id
(``INSTANCE_IDS``; ``config.ID_RE`` allows no capitals), the loop's ``instance_id``, and everything here reads the pinned
dataset (``real.datasets``) under its decided target option. There is no real pilot namespace: M3's pilots are the
first loops of each main block (the researcher's decision of 2026-11-08), so no loop uses ``real.draws``' pilot label
(kept there for definition 7).

**The harness's named streams.** ``harness.seeds.draw_rng`` (the stream permutation, the CV folds, the fit seeds, the
purity sample) takes ``real`` beside the SCM namespaces (the same formula with the real namespace). That change to
``harness/seeds.py``, a science file, moves the science hash PREREG §5.4 froze for the M2 specs, so it lands only by
the researcher's decision; without it ``check_specs`` refuses every real-data run (``harness_streams_take``).

- **The rows** (``RealDataSource``): the pinned file (md5-checked by ``real.download``) under the decided target
  option, deduplicated (``real.draws.prepare``), then the draw's blocks (``real.draws.make_draw`` in the loop
  namespace's ``real.draws`` namespace; ``verify_draw`` checks its invariants and re-derives its permutation from the
  key before anything is used): train (``N_TRAIN`` = 3,000 rows), V and V' (2,000 rows each, nested by prefix:
  definition 6; V' on, ``real.draws.V_PRIME``), and every other row as the test pool. The stream layout is
  [V 2,000 | V' 2,000 | train 3,000 | test pool] (``layout``), so V' rows are in every real draw's prediction stream
  from the first loop on (the real-data V' placebo reads them), and the private block, "full", is the whole pool
  (PREREG §5.11's real-data scoring).
- **Missing values** (``MISSING_RULE``, ``train_mean_mode``: the rule the frozen headroom terms were made under,
  ``real.reference.fill_missing``): before any summary, stream or model sees the rows, every missing cell of every
  block takes its column's value from the 3,000 training rows (the mean of a numeric column, the most frequent
  category of a nominal one). No cell is then missing, so the data summary's "no missing values" is true; a block
  with a non-finite value after the fill is refused. On a dataset with no missing value it changes nothing.
- **What each side sees**: the training rows with their labels (``train``) go to the train sandbox and the data
  summary; the stream holds features only (V, V', train and the pool), so the predict step sees no label; the labels
  of V, V' and the pool go to the scorer only, the pool's as one-hot P (``eval_pool``; the exact-risk functions then
  give the sampled test-pool losses, with oracle error 0). Real data have no shadow sets (``shadow_supported``).
- **Identity**: the card hash is the deduplicated table's ``data_hash``; the δ headroom term is
  ``real.delta.headroom_term`` under ``MISSING_RULE`` (``delta_headroom``), which refuses a term made for other data or
  under another rule. ``identity`` gives what a run logs of the draw: its sha256 commitment (``Draw.fingerprint``),
  the rows filled and the pool's size, never its indices.

``RealCardData`` stands in for ``runner.CardData`` in a real-data run: the master key, the prepared tables (from the
verified local cache only; nothing here downloads), the frozen headroom terms and each dataset's layout.
``check_specs`` refuses, before a session writes anything, a real loop the harness cannot run or score as configured
(``RealDataRefused``; the runner reports it as a refusal).

**The prefix** (PREREG §5.11's real-data scoring, PREREG.md line 675): the first min(pool, m_n) rows of the test pool,
m_n = max(200,000, 30 × n) as in §5.3. The loop takes the prefix from the spec's ``prefix_rows`` (with ``shadow_R`` 0,
m = ``prefix_rows``), so ``check_specs`` refuses a real loop whose ``prefix_rows`` is not exactly that
(``prefix_rows_for``): a smaller one would put the ``*_prefix`` fields and prefix labels on other rows unnoticed.
Where the pool is at or below m_n the prefix is the whole pool, which a prefix-scored loop cannot take (no stage B), so
there the loop must be fully scored (the same rows).

Choices no approved text pins, each behind a named constant and listed for the researcher (the branch's report):
``INSTANCE_IDS`` (the lowercased dataset name) and ``starter_root`` (a real draw's starter cache also keyed by the
real-data code's hash).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bottomless.seeds import load_master_key
from real import delta as rdelta
from real import draws as rdraws
from real.datasets import DATASETS
from real.reference import Rows, fill_missing, onehot

from . import config, seeds
from .config import REAL_NAMESPACES
from .starter import Labelled, TrainRows
from .streams import StreamLayout

# loop namespace -> real.draws namespace (its seed label is the loop namespace; "ref", the reference draw, has no loop)
LOOP_NAMESPACES = {rdraws.NAMESPACES[k]: k for k in ("main",)}  # no pilot loops (module docstring)
if tuple(LOOP_NAMESPACES) != REAL_NAMESPACES:
    raise ImportError(f"config.REAL_NAMESPACES {REAL_NAMESPACES} must be real.draws' main label")
REAL_MAIN_DRAWS = 10  # PREREG §5.11: 10 fresh draws per dataset and n
N_DRAWS = {"real": REAL_MAIN_DRAWS}
VAL_SIZES = rdraws.VAL_SIZES  # n_val in {200, 2,000} (PREREG §5.11)
PREFIX_FLOOR, PREFIX_PER_N = 200_000, 30  # PREREG §5.3's m_n = max(200,000, 30 × n), which §5.11 caps at the pool
N_TRAIN, N_VAL = rdraws.N_TRAIN, rdraws.N_VAL
MISSING_RULE = "train_mean_mode"  # the frozen headroom terms' rule (real-delta-20261029); headroom_term checks it
# a config's instance id -> the pinned dataset (not pinned: the lowercased name, since config.ID_RE has no capitals)
INSTANCE_IDS = {name.lower(): name for name in DATASETS}
if len(INSTANCE_IDS) != len(DATASETS) or not all(config.ID_RE.match(i) for i in INSTANCE_IDS):
    raise ImportError(f"the real instance ids {sorted(INSTANCE_IDS)} must be distinct ids that config.ID_RE accepts")


class RealDataRefused(ValueError):
    """A real-data run cannot start as configured (unknown dataset, data not cached or not the frozen δ's, a loop the
    harness cannot score): the runner refuses before it writes anything."""


def is_real(namespace: str) -> bool:
    return namespace in REAL_NAMESPACES


def dataset_name(instance_id: str) -> str:
    """The pinned dataset a real loop's instance id names."""
    if instance_id not in INSTANCE_IDS:
        raise RealDataRefused(f"{instance_id!r} is not a pinned real dataset; the ids are {sorted(INSTANCE_IDS)}")
    return INSTANCE_IDS[instance_id]


def harness_streams_take(key: bytes, namespace: str) -> bool:
    """Whether the harness's named streams (``harness.seeds.draw_rng``: the stream permutation, the CV folds, the fit
    seeds, the purity sample) take this namespace. They open to ``real`` with #181's change to ``harness/seeds.py``
    (``seeds.HARNESS_NAMESPACES``: the SCM namespaces and ``real``), a science file, which moves the science hash PREREG
    §5.4 froze for M2; a real-data run in a namespace they do not take is refused here."""
    try:
        seeds.draw_rng(key, namespace, "namespace-probe", 0, "namespace-probe")
    except ValueError:
        return False
    return True


def layout(n_rows: int) -> StreamLayout:
    """[V 2,000 | V' 2,000 | train 3,000 | test pool] for a deduplicated table of ``n_rows`` rows."""
    return StreamLayout(val=N_VAL, val2=N_VAL, train=N_TRAIN, priv=rdraws.pool_rows(n_rows, N_TRAIN, True))


def code_hash() -> str:
    """The real-data code a real loop's rows and scores depend on (``config.REAL_SCIENCE_FILES``)."""
    return config.files_hash(config.REAL_SCIENCE_FILES)


def starter_root(raw_root: Path) -> Path:
    """The root ``starter.starter_cache`` is given for a real draw: inside the raw root's ``draws`` folder (where the
    SCM caches live, never a run's folder), a folder named by the real-data code's hash, so a change to that code
    rebuilds the caches (the cache's own identity holds the SCM science files' hash, the data hash, the inputs and the
    stream, not the real-data code; not pinned: the conservative reading, the researcher decides)."""
    return Path(raw_root) / "draws" / f"real-{code_hash()[:8]}"


@dataclass(frozen=True)
class RealInstance:
    """What the runner keeps of a real dataset between pinning and preparation: its identity, not its rows."""
    instance_id: str
    dataset: str
    target_option: str
    data_hash: str
    n_rows: int  # after the target rule and deduplication
    n_classes: int

    def card_hash(self) -> str:
        return self.data_hash

    @property
    def pool(self) -> int:
        return rdraws.pool_rows(self.n_rows, N_TRAIN, True)

    def layout(self) -> StreamLayout:
        return layout(self.n_rows)


class RealDataSource:
    """One Bottomless-real draw (``harness.starter.DataSource``): one-hot labels as P, no shadow sets."""

    def __init__(self, prep: rdraws.Prepared, key: bytes, namespace: str, d: int, *, instance_id: str | None = None,
                 min_test: int = rdraws.MIN_TEST):
        if not is_real(namespace):
            raise RealDataRefused(f"namespace must be one of {REAL_NAMESPACES}, not {namespace!r}")
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)) or not 0 <= int(d) < N_DRAWS[namespace]:
            raise RealDataRefused(f"namespace {namespace!r} has draws 0-{N_DRAWS[namespace] - 1}, not {d!r}")
        dr = rdraws.make_draw(key, prep, int(d), namespace=LOOP_NAMESPACES[namespace], n_train=N_TRAIN,
                              v_prime=True, min_test=min_test)
        problems = rdraws.verify_draw(dr, key, n_train=N_TRAIN, v_prime=True, min_test=min_test)
        if problems:
            raise RealDataRefused(f"{prep.name} draw {d}: the draw fails its checks: {problems[:3]}")
        blocks = [Rows(prep.X[i], prep.y[i]) for i in (dr.train, dr.val, dr.val2, dr.test)]
        missing = {name: int(np.isnan(b.X).any(axis=1).sum()) for name, b in zip(("train", "val", "val2", "test"),
                                                                                    blocks)}
        blocks, filled = fill_missing(*blocks, kinds=prep.feature_kinds)  # MISSING_RULE: train_mean_mode
        for name, b in zip(("train", "val", "val2", "test"), blocks):
            if not np.all(np.isfinite(b.X)):
                raise RealDataRefused(f"{prep.name} draw {d}: the {name} block holds a non-finite value after the "
                                      f"{MISSING_RULE} fill")
        train, val, val2, test = blocks
        self.namespace, self.draw = namespace, int(d)
        self.instance_id = instance_id if instance_id is not None else prep.name.lower()
        self.dataset, self.n_classes, self.card_hash = prep.name, len(prep.class_names), prep.data_hash
        self.layout = StreamLayout(val=len(val.y), val2=len(val2.y), train=len(train.y), priv=len(test.y))
        if self.layout != layout(prep.n_rows):
            raise RealDataRefused(f"{prep.name} draw {d}: blocks {self.layout} are not the real layout")
        self._train = TrainRows(train.X, train.y)
        self._val, self._val2 = Labelled(val.X, val.y), Labelled(val2.X, val2.y)
        self._priv = (test.X, onehot(test.y, self.n_classes), 0.0)  # one-hot labels as P: no oracle error
        self._identity = {"dataset": prep.name, "target_option": prep.target_option, "data_hash": prep.data_hash,
                          "draw_fingerprint": dr.fingerprint(), "missing": MISSING_RULE, "missing_rows": missing,
                          "filled_cells": int(filled), "pool_rows": len(test.y)}

    def train(self) -> TrainRows:
        return self._train

    def val(self, n: int | None = None) -> Labelled:
        return Labelled(self._val.X[:n], self._val.y[:n])

    def val2(self, n: int | None = None) -> Labelled:
        return Labelled(self._val2.X[:n], self._val2.y[:n])

    def eval_pool(self) -> tuple[np.ndarray, np.ndarray, float]:
        return self._priv

    def shadow_supported(self) -> bool:
        return False

    def identity(self) -> dict:
        """What a run logs of the draw (never its indices)."""
        return dict(self._identity)

    def delta_headroom(self, path: Path | None = None) -> float:
        """The dataset's frozen headroom term (1% of the headroom) for these data under ``MISSING_RULE``."""
        try:
            return rdelta.headroom_term(self.dataset, self.card_hash, MISSING_RULE, path)
        except (rdelta.DeltaRealMismatch, OSError) as e:
            raise RealDataRefused(str(e)) from None  # its message names the dataset


class RealCardData:
    """In place of ``runner.CardData`` for a real-data run (``kind`` "real"). ``tables`` (tests: instance id ->
    ``real.draws.Prepared``) replaces the pinned files; ``delta_csv`` the frozen headroom terms (default
    ``real.delta.DELTA_REAL_CSV``); ``min_test`` the test pool's floor (default 35,000)."""
    kind = "real"

    def __init__(self, key: bytes | None = None, *, cache_dir: Path | None = None, delta_csv: Path | None = None,
                 tables: dict | None = None, min_test: int = rdraws.MIN_TEST):
        self.key = key if key is not None else load_master_key()
        self.cache_dir, self.delta_csv, self.min_test = cache_dir, delta_csv, int(min_test)
        self._tables = tables
        self._insts: dict[str, RealInstance] = {}

    def prepared(self, instance_id: str) -> rdraws.Prepared:
        """The dataset's deduplicated task table under its decided target option, from the local cache only."""
        name = dataset_name(instance_id)
        if self._tables is not None:
            if instance_id not in self._tables or self._tables[instance_id].name != name:
                raise RealDataRefused(f"no table of {name} for {instance_id!r}")
            return self._tables[instance_id]
        from real.download import ChecksumError, load_table

        ds = DATASETS[name]
        try:
            table = load_table(ds, self.cache_dir, download=False)
        except (FileNotFoundError, ChecksumError) as e:
            raise RealDataRefused(f"{name}: {e} (a real-data run never downloads; fetch it first with "
                                  f"real.download)") from None
        return rdraws.prepare(table, ds.rule(ds.default_target), ds.default_target)

    def instance(self, instance_id: str) -> RealInstance:
        if instance_id not in self._insts:
            prep = self.prepared(instance_id)
            self._insts[instance_id] = RealInstance(instance_id, prep.name, prep.target_option, prep.data_hash,
                                                    prep.n_rows, len(prep.class_names))
        return self._insts[instance_id]

    def layout_for(self, instance_id: str) -> StreamLayout:
        return self.instance(instance_id).layout()

    def delta_headroom(self, instance_id: str, card_hash: str) -> float:
        try:
            return rdelta.headroom_term(dataset_name(instance_id), card_hash, MISSING_RULE, self.delta_csv)
        except (rdelta.DeltaRealMismatch, OSError) as e:
            raise RealDataRefused(str(e)) from None  # its message names the dataset

    def source(self, inst: RealInstance, namespace: str, d: int, prep: rdraws.Prepared | None = None) -> \
            RealDataSource:
        """The draw's data source; refuses a table that is no longer the one the loops were pinned on."""
        prep = prep if prep is not None else self.prepared(inst.instance_id)
        if prep.data_hash != inst.data_hash:
            raise RealDataRefused(f"{inst.dataset}: the table's data_hash {prep.data_hash[:16]} is not the pinned "
                                  f"{inst.data_hash[:16]}")
        return RealDataSource(prep, self.key, namespace, d, instance_id=inst.instance_id, min_test=self.min_test)


def prefix_rows_for(pool: int, n: int) -> int:
    """PREREG §5.11's real-data prefix: the first min(pool, m_n) test-pool rows, m_n = max(200,000, 30 × n) (§5.3)."""
    return min(int(pool), max(PREFIX_FLOOR, PREFIX_PER_N * int(n)))


def check_specs(specs, instances: dict, key: bytes) -> None:
    """Refuse a real loop the harness cannot run or score as configured, before the session writes anything:

    - a namespace the harness's named streams do not take (``harness_streams_take``);
    - shadow sets (``shadow_R`` must be 0: real data have none);
    - a prefix larger than the test pool (``StreamLayout.m_n`` refuses it, also for a fully scored loop's prefix
      fields), and a prefix-scored loop whose prefix leaves no stage B (at or above the pool);
    - a ``prefix_rows`` other than PREREG §5.11's min(pool, m_n) (``prefix_rows_for``), which would put the ``*_prefix``
      fields and prefix labels on other rows unnoticed. Where the pool is at or below m_n that is the whole pool, so the
      loop must be fully scored there."""
    for s in specs:
        if not is_real(s.namespace):
            raise RealDataRefused(f"{s.loop_id}: not a real-data loop")
        if not harness_streams_take(key, s.namespace):
            raise RealDataRefused(f"{s.loop_id}: the harness's named streams (harness.seeds.draw_rng) do not take the "
                                  f"namespace {s.namespace!r} yet; opening them is a science-file change that waits for "
                                  f"the researcher's decision (it moves the science hash frozen for M2)")
        inst = instances[s.instance_id]
        lay = inst.layout()
        if s.shadow_R:
            raise RealDataRefused(f"{s.loop_id}: shadow_R must be 0 (real data have no shadow sets)")
        m = max(int(s.prefix_rows), int(s.shadow_R) * int(s.n_val))
        want = prefix_rows_for(lay.priv, s.n_val)
        if m > lay.priv:
            raise RealDataRefused(f"{s.loop_id}: prefix_rows {s.prefix_rows} is above {inst.dataset}'s test pool of "
                                  f"{lay.priv} rows (PREREG §5.11's prefix is min(pool, m_n) = {want})")
        if s.full_scoring != "all" and m >= lay.priv:
            raise RealDataRefused(f"{s.loop_id}: a prefix-scored loop needs a prefix below {inst.dataset}'s test pool "
                                  f"of {lay.priv} rows (prefix_rows {s.prefix_rows} leaves no stage B); where the "
                                  f"prefix is the whole pool the loop is fully scored (full_scoring 'all')")
        if int(s.prefix_rows) != want:
            raise RealDataRefused(f"{s.loop_id}: prefix_rows {s.prefix_rows} is not PREREG §5.11's prefix for "
                                  f"{inst.dataset} at n = {s.n_val}: min(pool {lay.priv}, max({PREFIX_FLOOR}, "
                                  f"{PREFIX_PER_N} x n)) = {want}")
