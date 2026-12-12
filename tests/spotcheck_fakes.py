"""Synthetic grid records for the spot-check tests (``from spotcheck_fakes import ...``): two instances of the public
test key, one scripted F1 loop each (pilot draw 0, n = 200), run by the loop harness itself on the fake sandbox
(``loop_fakes.LoopKit``) with the grid's prefix scoring (``full_scoring`` F1 = accepted_or_near_delta, so an accepted
incumbent's recorded T comes from stage A plus stage B) on the 285H's profile, so the spot check reads exactly the
records, kept artifacts, streams and starter caches the harness writes. Instance A's loop accepts edits; instance B's
replies all fail, so its final incumbent is the starter (attempt 0). Both instances' spot-check P caches are built
with ``bottomless.pcache`` into the fixture folder. Nothing touches the real LOCAL, MOUNT, results/, the master seed,
Docker or a network; no record of a real loop is read.

``container`` stands in for the sandbox's entry.py behind ``test_loop_infra.FakeDocker`` (so the real
``SandboxEvaluator`` runs): it fits the fake sandbox's host model on ``/data/train.npz`` and predicts
``/data/inputs.npy`` in ``CHUNK_ROWS`` chunks from ``/model/model.pkl``, which it unpickles as a container would (the
pickles are the fixture's own; the module under test never unpickles anything).
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bottomless.seeds import PUBLIC_TEST_KEY
from loop_fakes import TestData, config_dict, stand_in_host

KEY = PUBLIC_TEST_KEY
IIDS = ("test-spot-a", "test-spot-b")  # A accepts edits; B's final incumbent is the starter
RUN = "grid-run"  # the fixture's grid run id
PRIV = 800
K = 4
SCRIPTS = {"test-spot-a": ["valid_logistic_c.md", "logistic_c025.md", "logistic_c035.md", "logistic_c02.md"],
           "test-spot-b": ["syntax_error.md", "train_error.md"]}


def layout():
    from harness.streams import StreamLayout

    # n = 200 needs 200 V rows; m_n = max(prefix_rows 300, 1 x 200) = 300 of 800 private rows, so stage B is not empty
    return StreamLayout(val=200, val2=200, train=300, priv=PRIV)


def spec_over(iids=IIDS) -> dict:
    return {"instances": list(iids), "K": K, "max_attempts": 2 * K, "prefix_rows": 300, "shadow_R": 1,
            "machine": "h285", "full_scoring": {"F1": "accepted_or_near_delta", "default": "near_delta"},
            # about 0.3 s at the 285H's factor for these few rows: a hung fake container times out at once (the rate
            # keeps the prompt's predict budget figure above 0, as config's figure check needs)
            "predict_time": {"overhead_s": 1.0, "per_million_rows_s": 30.0, "floor_s": 1.0}}


def make_data() -> TestData:
    from bottomless import draws
    from bottomless.generator import GeneratorConfig, generate
    from bottomless.oracle import checked_class_probs

    insts, priv = {}, {}
    for iid in IIDS:
        inst = generate(KEY, iid, GeneratorConfig(n_classes=2))
        X = draws.private_inputs(inst, KEY, rows=PRIV)
        P, err = checked_class_probs(inst, X)
        insts[iid], priv[iid] = inst, (X, P, err)
    data = TestData(insts, priv)
    data.layout = layout()
    return data


def settings(config_path: Path, **over):
    from analysis.spotcheck import SpotSettings

    base = dict(config=str(config_path), run_ids=(RUN,), namespace="pilot", draw=0, n_val=200, K=K,
                proposer_label="fake", proposer_kinds=("scripted",), proposer_models=None)
    return SpotSettings(**{**base, **over})


def replies(folder: Path) -> Path:
    from gate_fakes import EXTRA
    from harness.proposer import FIXTURES

    folder.mkdir(parents=True, exist_ok=True)
    for iid, files in SCRIPTS.items():
        for name in files:
            text = EXTRA.get(name) or (FIXTURES / name).read_text(encoding="utf-8")
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
        (folder / f"{iid}.json").write_text(json.dumps({"replies": [{"file": f} for f in files]}), encoding="utf-8")
    return folder


def build_source(tmp: Path, data) -> SimpleNamespace:
    """The fixture under ``tmp``: raw records (``raw/``), LOCAL with MOUNT (``LOCAL/mnt``: the grid's streams in
    ``s/``, the kept artifacts in ``a/``), the spot-check P caches (``spotp/``) and the run config (``config.json``)."""
    from bottomless import pcache
    from harness.proposer import ScriptedProposer
    from loop_fakes import LoopKit

    tmp = Path(tmp)
    folder = replies(tmp / "replies")
    final = {}
    for iid in IIDS:
        kit = LoopKit(tmp, data, spec_over=spec_over([iid]), run_id=RUN)
        info = kit.loop(proposer=ScriptedProposer({"script": iid}, fixtures=folder)).run()
        assert info["done"], info
        final[iid] = info["final_incumbent"]
    assert final["test-spot-a"] > 0 and final["test-spot-b"] == 0, final
    for iid in IIDS:
        pcache.build(data.instance(iid), KEY, "spotcheck", rows=PRIV, chunk=PRIV // 2, root=tmp / "spotp")
    cfg = tmp / "config.json"
    cfg.write_text(json.dumps(config_dict(**spec_over())), encoding="utf-8")
    return SimpleNamespace(root=tmp, config=cfg, final=final)


def roots(root: Path, host: str = "h285", **over):
    from harness.runner import Roots

    root = Path(root)
    (root / "runs").mkdir(parents=True, exist_ok=True)
    base = dict(raw=root / "raw", committed=root / "committed", local=root / "LOCAL", runs_dirs=(root / "runs",),
                disk_floor_gb=0.0, host=stand_in_host(host))
    return Roots(**{**base, **over})


def clone(src: Path, dst: Path) -> Path:
    """A copy of the fixture at ``dst`` whose records name the copy's kept artifacts (``artifact_path`` is the
    absolute path the loop wrote), so a test may change it without touching the shared fixture."""
    src, dst = Path(src).resolve(), Path(dst)
    shutil.copytree(src, dst)
    dst = dst.resolve()
    for log in (dst / "raw" / RUN / "loops").glob("*/proposals.jsonl"):
        recs = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
        for r in recs:
            if r.get("artifact_path"):
                r["artifact_path"] = str(dst / Path(r["artifact_path"]).relative_to(src))
        log.write_bytes("".join(json.dumps(r) + "\n" for r in recs).encode("utf-8"))
    return dst


def loop_dir(root: Path, iid: str) -> Path:
    return Path(root) / "raw" / RUN / "loops" / f"pilot-{iid}-d0-n200-F1-D1-K{K}-fake"


def read_records(root: Path, iid: str) -> list[dict]:
    from harness import records

    return sorted(records.read_jsonl(loop_dir(root, iid) / "proposals.jsonl"), key=lambda r: r["a"])


def write_records(root: Path, iid: str, recs: list[dict]) -> None:
    (loop_dir(root, iid) / "proposals.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in recs).encode())


def kept_dir(root: Path, iid: str, a: int) -> Path:
    from harness.mounts import opaque_id

    lid = f"pilot-{iid}-d0-n200-F1-D1-K{K}-fake"
    return Path(root) / "LOCAL" / "mnt" / "a" / opaque_id(RUN, lid) / opaque_id(RUN, lid, f"a{a:04d}")


def tree_hash(path: Path) -> str:
    """sha256 over every file under ``path`` (relative name and bytes), sorted; folders count by name too."""
    path = Path(path)
    h = hashlib.sha256()
    for p in sorted(path.rglob("*")):
        rel = p.relative_to(path).as_posix()
        h.update(rel.encode() + b"\0")
        if p.is_file():
            h.update(p.read_bytes())
    return h.hexdigest()


# the fake container (behind test_loop_infra.FakeDocker) --------------------------------------------------------------
def container(c) -> dict:
    """entry.py's train or predict for one fake container ``c`` (mounts, env and mode as docker was given them)."""
    from harness.evaluator import FAKE_MODELS, _predict_chunks, directive

    if c.mode == "train":
        d = directive((c.mounts["/work"] / "train.py").read_text(encoding="utf-8"))
        with np.load(c.mounts["/data"] / "train.npz", allow_pickle=False) as z:
            X, y = z["X"], z["y"]
        model = FAKE_MODELS[d.get("model", "logistic")](dict(d.get("params") or {}), int(c.env["SEED"])).fit(X, y)
        (c.mounts["/out"] / "model.pkl").write_bytes(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))
        return {"model": False}
    model = pickle.loads((c.mounts["/model"] / "model.pkl").read_bytes())  # in the "container" only
    X = np.load(c.mounts["/data"] / "inputs.npy", mmap_mode="r", allow_pickle=False)
    pred = _predict_chunks(model, X, int(c.env["CHUNK_ROWS"]), int(c.env["N_CLASSES"]))
    del X
    np.save(c.mounts["/out"] / "pred.npy", pred, allow_pickle=False)
    return {"pred": False}


def user_names() -> set[str]:
    """The host user's names, which ``harness.mounts.leak_words`` adds (the tests' folders are under the home
    folder, so every test path names the user)."""
    return {u.lower() for u in (os.environ.get("USERNAME"), os.environ.get("USER"), Path.home().name)
            if u and len(u) >= 2}
