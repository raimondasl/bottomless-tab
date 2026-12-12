"""The G3 runner's dry-run inputs, generated (runbook A11; ``docs/g3-interface.md`` section 5.1)::

    uv run python -m analysis.g3_synth --out DIR [--profile full|small] [--bootstrap B] [--h1h2-run-id dry-<id>]

Deterministic in its seed. It writes, under ``DIR`` (a new folder), the fixed names the runner's dry run and the
re-derivation read (interface 5.1):

- ``raw/`` and ``committed/``: harness-shaped loop folders (``spec.json`` from the committed configs' ``LoopSpec``,
  ``proposals.jsonl`` of ``harness.records.new_record`` records checked by ``check_record``, ``loop.json``, a control
  loop's ``sandbox_check.json``, and, for the two evaluated runs, each starter's and accepted edit's score arrays) for
  every selection of the synthetic run-id list: ``m2-f1-grid`` (the luna F1 grid), ``m2-controls`` (C3-TPE and C2 at
  n = 200), the F0 runs (``m2-f0f3``), ``m2-k300``, the online runs under two made-up gated arm names
  (``m3-online-confirmation``), Bottomless-real's F1 greedy grid (``m3-real-greedy``) and its online runs
  (``m3-real-online``); with each run's ``partition.json``, ``meta.json`` and ``sessions.jsonl``;
- ``copies/<gate run>/results.jsonl`` (and ``copies/m2-occam/decisions.jsonl``): the gate result files, one row per
  (gate, edit), as the decides write them (``gates.RESULT_FIELDS``): the judge on every resolved edit, fresh-seed
  replay, training CV and Occam B ∈ {0, 32} on the edits of the shared loop sample (``gates.common.loop_sample``), and
  the exploratory Occam B ∈ {16, 64} on a part of them; ``current/<gate run>/results.jsonl``, byte copies of the SCM
  ones (B6's condition 3);
- ``eval-scm/out/``, ``eval-scm/replicates/``, ``eval-real/out/``, ``eval-real/replicates/``: one SCM and one real
  evaluator run (``gates.evaluate.run``) on those loops and copies;
- ``runlist.json`` (``bottomless-g3-runlist-v1``), ``real_eval.json`` (``bottomless-g3-real-eval-v1``) and
  ``top2.json`` (``post_freeze.top2`` on the SCM evaluation, written as ``post_freeze.write_top2`` writes its body);
- ``manifest.json``: the profile, B, the seed and the generation's replacements;
- with ``--h1h2-run-id``, ``h1h2_g3.json``: a synthetic H1/H2 file in interface 4.4's form, computed here with the
  frozen functions on the runner's loop rows, for the runner's own tests and its dry run only (at A11 the H1/H2
  module's own dry output is used instead). It is not one of the fixed names.

**Profiles.** ``full`` takes the committed configs' designs (360 luna loops, the C3-TPE and C2 loops at n = 200 of
``m2-controls``, the real grid of ``m3-real-greedy``), so the H1/H2 module's selection and stops, which are G2's, pass
on them; ``small`` (the tests') writes subsets of those configs into ``DIR/configs/`` (3 instances, 3 real datasets,
every draw of each cell, as ``gates.common.check_cells`` requires) and names them relatively in the run-id list.

**How the records are shaped** (after the precedent of G2's ``analysis/h1h2.py`` ``dense_loop_factory``, read, not
imported): every spec pinned as G2's generator pins its synthetic loops (``key_fingerprint`` "h1h2-synthetic", the
"synthetic" card hash, template versions and science hashes; the frozen PREREG on the M2 runs), so that the H1/H2
module's dry run at A11 takes ``m2-f1-grid``'s and ``m2-controls``' loops as G2's own synthetic loops (all designed
loops done, the 285H at 0.292, the starter at index 0, every C3-TPE sandbox check complete and agreeing, one returned
luna model string); one record per attempt; each record's counting index ``rules.counting_index``'s; each loop stopping by
``rules.stop_reason`` at k = K (done) or at ``max_attempts`` below K (truncated, about 3% of the loops); σ0 and T_0
one value per (namespace, instance, draw), V_0 one per (namespace, instance, draw, n); failures, rejections,
acceptances (about 2-3 per loop, a true gain that is sometimes below δ) and, under the predict headroom rule, a few
blocked proposals; ``dT_full`` wherever the harness writes it. Real-data records carry δ_real's fields from
``real.delta.delta_real`` on the spec's headroom term and the edit's SE, their label and near-δ flag by
``harness.rules``, and their label rows as ``gates.common.real_delta_rule`` checks them (covertype's prefix-scored
loops relabel accepted and near-δ edits on the whole pool). The score arrays are periodic (period 64) and stored as
float32 and uint8 in a zip written with fixed dates, so they are small and byte-deterministic; each record's ``dV`` and
``sd_dV`` are computed from them exactly as ``gates.evaluate.loop_input`` recomputes them.

**What the generation replaces** (listed in ``manifest.json``): the evaluator runs read the loops with
``check_git`` false and under the amended PREREG (``df9d9b61…``), and, with B below 20,000,
``gates.evaluate.PRIMARY_BOOTSTRAP`` and ``inference.PRIMARY_BOOTSTRAP`` are set to B during the evaluator runs and the
top 2, so the exports count B as the primary count (the equivalent ``tests/test_post_freeze.py`` uses).

No record of a real run is read; nothing here reads ``results/`` beyond the freeze record's committed settings (through
``post_freeze``), the master seed, ``private/`` or a key, and nothing calls a model or starts a container.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import hashlib
import io
import json
import math
import random
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from analysis import g3_b6
from analysis import inference as inf
from analysis import mixed_model as mm
from analysis import post_freeze as pf

REPO = Path(__file__).resolve().parent.parent
LF = "\n"
SEED = 20261125
DEFAULT_B = 20_000
PROFILES = ("full", "small")
SMALL_INSTANCES = 3
SMALL_REAL = ("miniboone", "higgs", "jannis")  # fully scored real datasets (their prefix is their pool)
AMENDED_PREREG = "df9d9b613efa8a93cfa2bb0acab2c7572e9edc3d6d12c8cafdf9e1977720a86d"
# every spec is pinned as G2's generator pins it (analysis/h1h2.py's _pin, SYNTHETIC_FINGERPRINT; read, not imported),
# so the H1/H2 module's dry run at A11 takes the m2-f1-grid and m2-controls loops as G2's own synthetic loops
FINGERPRINT = "h1h2-synthetic"
SYNTHETIC = "synthetic"

# the runs (interface 2.1's run-id list; the names are this generator's, the runner reads them from the list)
GRID_RUN, CONTROLS_RUN, F0_RUN, K300_RUN = "m2-f1-grid", "m2-controls", "m2-f0f3", "m2-k300"
ONLINE_RUN, REAL_RUN, REAL_ONLINE_RUN = "m3-online-confirmation", "m3-real-greedy", "m3-real-online"
SCM_EVAL_RUN, REAL_EVAL_RUN = "m2-eval-scm", "m3-eval-real"
GATED_ARMS = ("gated-x", "gated-y")  # made-up gated arm names (the runner hard-codes none)
CONFIGS = {GRID_RUN: "harness/configs/m2-f1-grid.json", CONTROLS_RUN: "harness/configs/m2-controls.json",
           REAL_RUN: "harness/configs/m3-real-greedy.json"}
SMALL_CONFIGS = {GRID_RUN: "configs/m2-f1-grid.json", CONTROLS_RUN: "configs/m2-controls.json",
                 REAL_RUN: "configs/m3-real-greedy.json"}
# the gate runs and their result files' gates (gates.occam.result_gate, gates.replay.RESULT_GATE, gates.judge)
SCM_GATE_RUNS = {"m2-judge": "judge", "m2-occam": "occam", "m2-fresh-seed": "fresh-seed", "m2-train-cv": "train-cv"}
REAL_GATE_RUNS = {"m3-real-judge": "judge", "m3-real-occam": "occam", "m3-real-fresh-seed": "fresh-seed",
                  "m3-real-train-cv": "train-cv"}
RUN_GATES = {"judge": ("llm_judge",), "occam": ("fresh_agent_recovery", "occam_B32"), "fresh-seed": ("fresh_seed",),
             "train-cv": ("train_cv",)}
EXPLORATORY_OCCAM = ("occam_B16", "occam_B64")  # B6: their rows do not count
GATE_NOISE = {"llm_judge": 0.004, "fresh_seed": 0.003, "train_cv": 0.006, "fresh_agent_recovery": 0.005,
              "occam_B32": 0.004, "occam_B16": 0.005, "occam_B64": 0.004}

SYN_ROWS, SYN_PREFIX_ROWS = 4000, 1000  # an SCM record's T rows, full set and prefix
REAL_PREFIXED_POOL = 574_012  # covertype's pool (above m_n, so its loops are prefix-scored)
SCM_DELTA = 0.002
PERIOD, TR_ROWS = 64, 64
TRUNCATED_SHARE = 0.03
ONLINE_DRAWS = (0, 1)
OTHER_DRAWS = (0, 1)
FULL_ONLINE_INSTANCES = 6
STAMP = ("2026-11-25T00:00:00+00:00", "2026-11-25T00:00:01+00:00")


class SynthRefused(ValueError):
    """The generation cannot be made as asked."""


# small helpers ---------------------------------------------------------------------------------------------------------
def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _np_rng(*parts) -> np.random.Generator:
    """A numpy generator seeded by the sha256 of the parts' text (deterministic across platforms)."""
    return np.random.default_rng(int(_sha_bytes("/".join(map(str, parts)).encode("utf-8"))[:16], 16))


def _json_text(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True) + LF


def _write_text(path: Path, text: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8", newline=LF)


def write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """An .npz that ``numpy.load`` reads, written with fixed dates and attributes so its bytes are deterministic
    (``numpy.savez_compressed`` stamps the current time)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            b = io.BytesIO()
            np.lib.format.write_array(b, np.asarray(arrays[name]), allow_pickle=False)
            zi = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 0
            zi.external_attr = 0
            zf.writestr(zi, b.getvalue())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(buf.getvalue())


@contextlib.contextmanager
def primary_count(B: int):
    """The generation's replacement for B below 20,000: ``gates.evaluate.PRIMARY_BOOTSTRAP`` and
    ``inference.PRIMARY_BOOTSTRAP`` set to B, restored after."""
    from gates import evaluate as gev

    saved = (gev.PRIMARY_BOOTSTRAP, inf.PRIMARY_BOOTSTRAP)
    gev.PRIMARY_BOOTSTRAP = inf.PRIMARY_BOOTSTRAP = int(B)
    try:
        yield
    finally:
        gev.PRIMARY_BOOTSTRAP, inf.PRIMARY_BOOTSTRAP = saved


def _git_head() -> str:
    try:
        out = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, timeout=60)
        head = out.stdout.decode().strip()
        return head if len(head) == 40 else "0" * 40
    except (OSError, subprocess.SubprocessError):
        return "0" * 40


# the designs ----------------------------------------------------------------------------------------------------------
def _small_config(obj: dict, run: str) -> dict:
    """A subset of a committed config for the small profile: each group's first ``SMALL_INSTANCES`` instances, or, for
    the real grid, the groups of ``SMALL_REAL``; every draw kept (each cell holds its namespace's draws)."""
    o = json.loads(json.dumps(obj))
    if run == REAL_RUN:
        o["groups"] = [g for g in o["groups"] if g["instances"][0] in SMALL_REAL]
        if len(o["groups"]) != len(SMALL_REAL):
            raise SynthRefused("the real grid's config does not hold the small profile's datasets")
    else:
        for g in o["groups"]:
            if "instances" in g:
                g["instances"] = list(g["instances"][:SMALL_INSTANCES])
    o["comment"] = f"g3_synth's small profile: a subset of {CONFIGS[run]} for the G3 runner's tests"
    return o


def design_configs(out: Path, profile: str) -> dict[str, Path]:
    """The design configs per run: the committed ones (full) or subsets written into ``out/configs`` (small)."""
    if profile == "full":
        return {r: REPO / p for r, p in CONFIGS.items()}
    paths = {}
    for r, p in CONFIGS.items():
        obj = json.loads((REPO / p).read_text(encoding="utf-8-sig"))
        dest = out / SMALL_CONFIGS[r]
        _write_text(dest, json.dumps(_small_config(obj, r), indent=1) + LF)
        paths[r] = dest
    return paths


def runlist_config_name(profile: str, run: str) -> str:
    """How the run-id list names a design config: its repository path (full), its path under the synthetic root
    (small)."""
    return CONFIGS[run] if profile == "full" else SMALL_CONFIGS[run]


def _pin(spec, prereg: str):
    from harness import config

    rule = spec.accept_predict_headroom is not None
    return config.pin(spec, card_hash=_sha_bytes(f"{SYNTHETIC}/{spec.instance_id}".encode()), delta_headroom=0.002,
                      key_fingerprint=FINGERPRINT, limits={"train_seconds": 87.6},
                      template_version=f"{SYNTHETIC}-headroom" if rule else SYNTHETIC,
                      base_template_version=SYNTHETIC if rule else None,
                      science_hash=f"{SYNTHETIC}-{spec.proposer.kind}", host_packages={"python": SYNTHETIC},
                      prereg_version=prereg)


def run_specs(configs: Mapping[str, Path], profile: str) -> tuple[dict, dict]:
    """The loops each run gets (pinned ``LoopSpec``) and each run's partition (its config's loop ids and sha256, or the
    generated ids for a run without a committed config)."""
    from harness import config

    grid = config.load_config(configs[GRID_RUN])
    controls = config.load_config(configs[CONTROLS_RUN])
    real = config.load_config(configs[REAL_RUN])
    instances = list(dict.fromkeys(s.instance_id for s in grid.loops))
    online_inst = instances[:FULL_ONLINE_INSTANCES] if profile == "full" else instances
    specs: dict[str, list] = {}
    parts: dict[str, dict] = {}
    frozen = pf.FROZEN_PREREG_SHA256
    specs[GRID_RUN] = [_pin(s, frozen) for s in grid.loops]
    parts[GRID_RUN] = {"loops": grid.loop_ids(), "config_sha256": grid.sha256}
    specs[CONTROLS_RUN] = [_pin(s, frozen) for s in controls.loops
                           if s.proposer.kind in ("c3-tpe", "c2") and int(s.n_val) == 200
                           and (s.namespace, s.arm, s.disclosure, int(s.K)) == ("main", "F1", "D1", 100)]
    parts[CONTROLS_RUN] = {"loops": controls.loop_ids(), "config_sha256": controls.sha256}
    base200 = [s for s in grid.loops if int(s.n_val) == 200 and int(s.draw) in OTHER_DRAWS]
    specs[F0_RUN] = [_pin(dataclasses.replace(s, arm="F0", full_scoring="near_delta", experiment=F0_RUN), frozen)
                     for s in base200]
    specs[K300_RUN] = [_pin(dataclasses.replace(s, K=300, max_attempts=450, experiment=K300_RUN), frozen)
                       for s in base200]
    specs[ONLINE_RUN] = [_pin(dataclasses.replace(s, arm=arm, experiment=ONLINE_RUN), AMENDED_PREREG)
                         for arm in GATED_ARMS for s in grid.loops
                         if s.instance_id in online_inst and int(s.n_val) in (200, 2000)
                         and int(s.draw) in ONLINE_DRAWS]
    specs[REAL_RUN] = [_pin(s, AMENDED_PREREG) for s in real.loops]
    parts[REAL_RUN] = {"loops": real.loop_ids(), "config_sha256": real.sha256}
    specs[REAL_ONLINE_RUN] = [_pin(dataclasses.replace(s, arm=arm, experiment=REAL_ONLINE_RUN), AMENDED_PREREG)
                              for arm in GATED_ARMS for s in real.loops
                              if int(s.n_val) == 200 and int(s.draw) in ONLINE_DRAWS]
    for run in (F0_RUN, K300_RUN, ONLINE_RUN, REAL_ONLINE_RUN):
        parts[run] = {"loops": [s.loop_id for s in specs[run]], "config_sha256": None}
    return specs, parts


# one loop ---------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class LoopOut:
    records: list
    info: dict
    check: dict | None
    arrays: dict  # arrays_path -> {name: array}


def _base_arrays(n: int, g: np.random.Generator) -> dict:
    return {"v_ll": np.resize(0.5 + 0.1 * g.standard_normal(PERIOD), n).astype(np.float32),
            "v_err": np.resize((g.random(PERIOD) < 0.3).astype(np.uint8), n),
            "tr_ll": (0.45 + 0.05 * g.standard_normal(TR_ROWS)).astype(np.float32)}


def _child_arrays(parent: Mapping, dv: float, gain: float, g: np.random.Generator, n: int) -> tuple[dict, float, float]:
    """A child's arrays from its parent's: per-row validation differences dv plus a periodic noise centred on the n rows
    (so the mean difference is dv up to float32 rounding, and dV > 0 for every accepted edit, as greedy's rule needs);
    the record's dV and sd_dV are the arrays' own (``gates.evaluate.loop_input`` recomputes them from these bytes)."""
    noise = np.resize(0.05 * g.standard_normal(PERIOD), n)
    diff = dv + (noise - noise.mean())
    v = (np.asarray(parent["v_ll"], np.float64) - diff).astype(np.float32)
    flips = np.resize(g.random(PERIOD) < 0.05, n)
    err = np.where(flips, 1 - parent["v_err"], parent["v_err"]).astype(np.uint8)
    tr = (np.asarray(parent["tr_ll"], np.float64) - (gain + abs(0.01 * g.standard_normal()) +
                                                      0.01 * g.standard_normal(TR_ROWS))).astype(np.float32)
    d = np.asarray(parent["v_ll"], np.float64) - np.asarray(v, np.float64)
    return {"v_ll": v, "v_err": err, "tr_ll": tr}, float(d.mean()), float(d.std(ddof=1))


def _real_fields(spec, dT: float, se: float) -> dict:
    """δ_real's fields, the label and near-δ flag of one real-data label (``real.delta.delta_real``,
    ``harness.rules``)."""
    from harness import rules
    from real import delta as rdelta

    d = rdelta.delta_real(spec.delta_headroom, se)
    return {"delta_headroom": d["delta_headroom"], "delta_se": d["delta_se"], "delta": d["delta"],
            "delta_binding": d["delta_binding"], "label": rules.label(dT, d["delta"]),
            "near_delta": rules.near_delta(dT, d["delta"], se, rdelta.NEAR_DELTA_SE_MULT), "se_dT_ll": se,
            "dT_ll": dT}


def make_loop(spec, seed: int, run_id: str, *, with_arrays: bool) -> LoopOut:
    """One loop's records, loop.json, sandbox check and arrays (module docstring, "How the records are shaped")."""
    from harness import config, records, rules

    j = spec.to_json()
    n, K, kind, fs = int(spec.n_val), int(spec.K), spec.proposer.kind, spec.full_scoring
    real = config.is_real_namespace(spec.namespace)
    prefix = fs != "all"
    cell = random.Random(f"{seed}/cell/{spec.namespace}/{spec.instance_id}/{spec.draw}")
    s0, T0 = cell.uniform(0.2, 0.8), cell.uniform(0.35, 0.65)
    V0 = T0 + random.Random(f"{seed}/V0/{spec.namespace}/{spec.instance_id}/{spec.draw}/{n}").uniform(-0.05, 0.05)
    rng = random.Random(f"{seed}/loop/{run_id}/{spec.loop_id}")
    g = _np_rng(seed, "arrays", run_id, spec.loop_id)
    truncating = rng.random() < TRUNCATED_SHARE
    p_fail, p_accept = (0.6, 0.02) if truncating else (0.08, 0.025)
    scale = {200: 1.0, 2000: 0.5, 20000: 0.25}.get(n, 0.5)
    headroom = spec.accept_predict_headroom is not None
    model = spec.proposer.model if kind == "llm" else None
    if real:
        pool = REAL_PREFIXED_POOL if prefix else int(spec.prefix_rows)
        stage_rows = max(int(spec.prefix_rows), int(spec.shadow_R) * n) if prefix else pool
        full_rows = pool
    else:
        full_rows, stage_rows = SYN_ROWS, (SYN_PREFIX_ROWS if prefix else SYN_ROWS)
    ident = dict(run_id=run_id, loop_id=spec.loop_id, namespace=spec.namespace, instance_id=spec.instance_id,
                 card_hash=j["card_hash"], draw=spec.draw, n_val=n, arm=spec.arm, disclosure=spec.disclosure, K=K,
                 proposer_label=spec.proposer.label, eval_mode=spec.proposer.eval_mode)

    def rec(a, k, t, **f):
        return records.check_record(records.new_record(
            **ident, a=a, k=k, t=t, proposal_sha256=f"{SYNTHETIC}-{a}", cpu_seconds=1.0, llm_cost_usd=0.0,
            created_utc=STAMP[0], committed_utc=STAMP[1], model_returned=model if a else None, **f))

    arrays: dict = {}
    inc_arr = None
    path0 = None
    if with_arrays:
        inc_arr = _base_arrays(n, g)
        path0 = "arrays/a0.npz"
        arrays[path0] = inc_arr
    recs = [rec(0, 0, 0, proposer_kind="c2-base" if kind == "c2" else "starter", parent_attempt=None,
                incumbent_after=0, status="valid", accepted=True, V_ll=V0, V_err=V0 / 2, T_ll=T0, T_err=T0 / 2,
                T_rows=full_rows, arrays_path=path0)]
    inc, incV, incT, a, t, k, n_acc, n_fail = 0, V0, T0, 0, 0, 0, 0, 0

    def label_fields(dT_true: float, *, full: bool, accepted: bool, would: bool) -> dict:
        """T and label fields of one valid proposal: SCM (a fixed δ) or real (δ_real, on the rows
        ``gates.common.real_delta_rule`` checks; in a prefix-scored loop a near-δ proposal, or one the rule would
        accept under "accepted_or_near_delta", relabelled on the whole pool, as ``rules.label_on_full_set`` says)."""
        if not real:
            rows = full_rows if (full or not prefix) else stage_rows
            T_logged = incT - dT_true if rows == full_rows else incT - dT_true + rng.uniform(-0.003, 0.003)
            dT = incT - T_logged
            return {"T_ll": T_logged, "T_err": T_logged / 2, "T_rows": rows, "label_rows": rows, "dT_ll": dT,
                    "se_dT_ll": 0.001, "delta": SCM_DELTA, "label": rules.label(dT, SCM_DELTA),
                    "label_status": "resolved",
                    "dT_full": dT_true if prefix and (accepted or full) else None}
        se = rng.uniform(0.0002, 0.001)
        if not prefix:  # fully scored: every label on the whole pool, near-δ by the rule on its own fields
            f = _real_fields(spec, dT_true, se)
            return {**f, "T_ll": incT - dT_true, "T_err": (incT - dT_true) / 2, "T_rows": pool, "label_rows": pool,
                    "label_status": "resolved", "dT_full": None}
        dT_a, se_a = dT_true + rng.uniform(-0.001, 0.001), rng.uniform(0.0002, 0.001)
        near_a = _real_fields(spec, dT_a, se_a)["near_delta"]
        if rules.label_on_full_set(near_a, would, fs):  # relabelled on the whole pool
            f = _real_fields(spec, dT_true, se)
            return {**f, "near_delta": near_a, "dT_ll_prefix": dT_a, "se_dT_ll_prefix": se_a,
                    "T_ll": incT - dT_true, "T_err": (incT - dT_true) / 2, "T_rows": pool, "label_rows": pool,
                    "label_status": "resolved", "dT_full": dT_true if accepted else None}
        f = _real_fields(spec, dT_a, se_a)  # labelled on stage A's rows
        return {**f, "T_ll": incT - dT_a, "T_err": (incT - dT_a) / 2, "T_rows": stage_rows,
                "label_rows": stage_rows, "label_status": "resolved", "dT_full": dT_true if accepted else None}

    while (reason := rules.stop_reason(k, a, K, spec.max_attempts)) is None:
        a += 1
        u = rng.random()
        common = dict(proposer_kind=kind, parent_attempt=inc)
        if u < p_fail:
            n_fail += 1
            k = rules.counting_index(a, t, spec.failures_count_toward_K)
            recs.append(rec(a, k, None, **common, incumbent_after=inc, status="failed", failure_stage="reply",
                            failure_kind="no_code", accepted=False))
            continue
        t += 1
        k = rules.counting_index(a, t, spec.failures_count_toward_K)
        if u < p_fail + p_accept:  # an accepted proposal: the new incumbent
            dv = rng.uniform(0.001, 0.02) * scale
            gain = rng.uniform(-0.6, 1.2) * dv
            near = rng.random() < 0.3
            path = None
            if with_arrays:
                child, dV, sd = _child_arrays(inc_arr, dv, gain, g, n)
                path = f"arrays/a{a}.npz"
                arrays[path] = child
            else:
                child, dV, sd = None, dv, 0.05
            lab = label_fields(gain, full=rules.label_on_full_set(near, True, fs), accepted=True, would=True)
            if not real:
                lab["near_delta"] = near
            V = incV - dV
            recs.append(rec(a, k, t, **common, incumbent_after=a, status="valid", would_accept=True, accepted=True,
                            V_ll=V, V_err=V / 2, dV=dV, sd_dV=sd, arrays_path=path, **lab))
            inc, incV, incT, n_acc = a, V, incT - gain, n_acc + 1
            if with_arrays:
                inc_arr = child
            continue
        blocked = headroom and rng.random() < 0.05  # the rule would accept it; the headroom rule does not
        near = rng.random() < 0.15
        V = incV - rng.uniform(0.0, 0.01) if blocked else incV + rng.uniform(0.0, 0.02) * scale
        dT_true = rng.uniform(-0.02, 0.02)
        lab = label_fields(dT_true, full=rules.label_on_full_set(near, blocked, fs), accepted=False, would=blocked)
        if not real:
            lab["near_delta"] = near
            if not (prefix and (near or blocked)):
                lab["dT_full"] = None
        recs.append(rec(a, k, t, **common, incumbent_after=inc, status="valid", would_accept=blocked,
                        accepted=False, accept_blocked="predict_headroom" if blocked else None, V_ll=V, V_err=V / 2,
                        dV=incV - V, sd_dV=0.05, **lab))
    info = {"loop_id": spec.loop_id, "exit_reason": reason, "done": True, "truncated": reason == "truncated",
            "K_reached": k, "attempts": a, "valid": t, "accepted": n_acc, "failures": n_fail, "final_incumbent": inc,
            "sigma0_ll": s0, "sigma0_err": s0 / 2, "T_0": T0, "tier_mismatches": 0}
    check = None
    if kind in config.CONTROL_KINDS:
        check = {"loop_id": spec.loop_id, "status": "complete", "agree": True, "n_checked": 2,
                 "evaluator": "synthetic"}
        info["sandbox_check"] = {"status": "complete", "agree": True, "n_checked": 2, "evaluator": "synthetic"}
    return LoopOut(recs, info, check, arrays)


def write_loop(raw: Path, run_id: str, spec, out: LoopOut) -> None:
    from controls import sandbox_check as scheck
    from harness import records

    d = Path(raw) / run_id / "loops" / spec.loop_id
    d.mkdir(parents=True)
    _write_text(d / "spec.json", json.dumps(spec.to_json(), indent=1) + LF)
    _write_text(d / "proposals.jsonl", "".join(records.dumps(x, separators=(",", ":")) + LF for x in out.records))
    _write_text(d / "loop.json", json.dumps(out.info, indent=1) + LF)
    if out.check is not None:
        _write_text(d / scheck.CHECK, json.dumps(out.check, indent=1) + LF)
    for p, arr in out.arrays.items():
        write_npz(d / p, arr)


def write_run_files(committed: Path, run_id: str, partition: Mapping, kinds: Sequence[str]) -> None:
    c = Path(committed) / run_id
    c.mkdir(parents=True)
    _write_text(c / "partition.json", json.dumps(dict(partition), indent=1) + LF)
    sessions = [{"science_hash": {k: f"{SYNTHETIC}-{k}" for k in sorted(set(kinds))}, "infra_hash": SYNTHETIC}]
    _write_text(c / "meta.json", json.dumps({"start": {"run_id": run_id, "evaluator": "synthetic"},
                                             "final": {"sessions": sessions}}, indent=1) + LF)
    _write_text(c / "sessions.jsonl", json.dumps({"type": "start"}) + LF)


# the gate result files --------------------------------------------------------------------------------------------------
def _edits(recs: Sequence[dict], arm: str) -> list[dict]:
    from gates import is_edit

    return [r for r in recs if is_edit(r, arm, "accepted") and r.get("label_status") == "resolved"
            and r.get("label") is not None and r.get("dT_ll") is not None]


def gate_rows(loops: Sequence[tuple], sampled: set, seed: str, *, exploratory: bool) -> dict[str, list[dict]]:
    """One result row per (gate, resolved edit): the judge on every edit, the sampled gates on the sampled loops'
    edits, the exploratory Occam B ∈ {16, 64} on every fourth sampled edit (``exploratory``). ``loops``: (spec,
    records) of the evaluated run's done loops."""
    out: dict[str, list[dict]] = {g: [] for gs in RUN_GATES.values() for g in gs}
    if exploratory:
        out.update({g: [] for g in EXPLORATORY_OCCAM})
    i = 0
    for spec, recs in loops:
        for r in _edits(recs, spec.arm):
            gates = ["llm_judge"]
            if spec.loop_id in sampled:
                gates += ["fresh_seed", "train_cv", "fresh_agent_recovery", "occam_B32"]
                if exploratory and i % 4 == 0:
                    gates += list(EXPLORATORY_OCCAM)
                i += 1
            for gname in gates:
                g = _np_rng(seed, "gate", gname, spec.loop_id, r["a"])
                s = float(r["dT_ll"]) + GATE_NOISE[gname] * float(g.standard_normal())
                judge = gname == "llm_judge"
                score = 1.0 / (1.0 + math.exp(-s / 0.005)) if judge else s
                out[gname].append({"gate": gname, "loop_id": spec.loop_id, "a": int(r["a"]), "score": score,
                                   "accept": bool(score > 0.5) if judge else bool(score > 0.0),
                                   "extra_fits": 0.0 if judge else 6.0, "extra_llm_calls": 1.0 if judge else 0.0,
                                   "extra_usd": 0.01 if judge else 0.0,
                                   "extra_cpu_seconds": None if judge else 12.0})
    return out


def write_results(path: Path, rows: Sequence[dict]) -> str:
    text = "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + LF for r in rows)
    _write_text(path, text)
    return _sha_bytes(text.encode("utf-8"))


# the evaluator runs ------------------------------------------------------------------------------------------------------
def _check_frozen_settings(s, namespace: str) -> None:
    got = s.to_json()
    want = pf.frozen_settings(pf.PREREG_CHAIN[-1], namespace)
    diff = sorted(k for k in set(got) | set(want) if k not in inf.EXPORT_FREE_SETTINGS
                  and json.dumps(got.get(k), sort_keys=True) != json.dumps(want.get(k), sort_keys=True))
    if diff:
        raise SynthRefused(f"the {namespace} evaluator settings differ from the frozen ones in {diff}")


def evaluate(out: Path, run_id: str, input_run: str, namespace: str, results: Sequence[Path], B: int, folder: str):
    """One evaluator run (``gates.evaluate.run``) on the generated loops and copies, its outputs under ``out/folder``."""
    from gates import evaluate as gev

    s = gev.EvalSettings(bootstrap=int(B), primary_bootstrap=int(B), seed_namespace=namespace)
    _check_frozen_settings(s, namespace)
    with primary_count(B):
        gev.run(run_id, synthetic=False, input_runs=[input_run], prereg_version=AMENDED_PREREG, raw_root=out / "raw",
                gate_results=[Path(p) for p in results], out=out / folder / "out", settings=s,
                prereg_path=REPO / "PREREG.md", check_git=False, replicates_dir=out / folder / "replicates")


# the run-id list ----------------------------------------------------------------------------------------------------------
LUNA = {"label": "luna-flex", "kind": "llm", "model": "gpt-6-luna"}


def _selection(runs, namespace, arm, K, proposer, n, *, partner=None, spec_fields=None) -> dict:
    return {"runs": list(runs), "namespace": namespace, "arm": arm, "disclosure": "D1", "K": K,
            "proposer": dict(proposer), "n": None if n is None else list(n), "instances": None, "draws": None,
            "spec_fields": dict(spec_fields or {}), "expected_loops": 0, "partner": partner, "not_done": []}


def selections() -> dict:
    """The synthetic run-id list's ten selections (interface 2.1); ``expected_loops`` is counted after generation."""
    return {"luna": _selection([GRID_RUN], "main", "F1", 100, LUNA, [200, 2000, 20000]),
            "tpe": _selection([CONTROLS_RUN], "main", "F1", 100, {"kind": "c3-tpe"}, [200]),
            "c2": _selection([CONTROLS_RUN], "main", "F1", 100, {"kind": "c2"}, [200]),
            "f0": _selection([F0_RUN], "main", "F0", 100, LUNA, [200],
                             spec_fields={"accept_predict_headroom": 0.8, "full_scoring": "near_delta"}),
            "k300": _selection([K300_RUN], "main", "F1", 300, LUNA, None),
            "online_rank1": _selection([ONLINE_RUN], "main", GATED_ARMS[0], 100, LUNA, [200, 2000], partner="luna"),
            "online_rank2": _selection([ONLINE_RUN], "main", GATED_ARMS[1], 100, LUNA, [200, 2000], partner="luna"),
            "real_greedy": _selection([REAL_RUN], "real", "F1", 100, LUNA, [200, 2000]),
            "real_online_rank1": _selection([REAL_ONLINE_RUN], "real", GATED_ARMS[0], 100, LUNA, [200],
                                            partner="real_greedy"),
            "real_online_rank2": _selection([REAL_ONLINE_RUN], "real", GATED_ARMS[1], 100, LUNA, [200],
                                            partner="real_greedy")}


# the synthetic H1/H2 file (interface 4.4; for the runner's tests and its dry run only) -----------------------------------
H1H2_UNIT = {"h1_slope": "cell", "h2_share": "loop", "tpe_contrast": "cell"}
H1H2_PARTS = {"h1_slope": ["inference", "h1-slope"], "h2_share": ["inference", "h2-share"],
              "tpe_contrast": ["inference", "paired", "O_SU", 1.0, "h2-tpe"]}
H1H2_EVIDENCE = {"h1_slope": "slope", "h2_share": "contrast", "tpe_contrast": "contrast"}


def _boot_block(test: str, res: Mapping) -> dict:
    from analysis import g3_runner as gr

    key = H1H2_EVIDENCE[test]
    ev = res[key]
    reps = [float(x) if math.isfinite(x) else None for x in np.asarray(ev.reps, np.float64)]
    return {"computed": True, "point": ev.point, "B": ev.B, "undefined_rule": ev.undefined, "unit": H1H2_UNIT[test],
            "seed_parts": H1H2_PARTS[test], "replicates": reps,
            "replicates_sha256": gr.array_sha256(gr.array_from_json(reps)), "summary": ev.summary(),
            "fields": gr.plain({k: v for k, v in res.items() if k not in (key, "pairs", "_W")})}


def _mixed_block(test: str, res: Mapping) -> dict:
    from analysis import g3_runner as gr

    key = "evidence" if test == "h1_slope" else "contrast"
    fields = gr.plain({k: v for k, v in res.items() if k not in (key, "fit", "failed", "why")})
    if res["failed"]:
        return {"computed": True, "status": "mixed fit failed", "point": None, "se": None, "df": None,
                "why": res["why"], "fields": fields, "diagnostics": None}
    ev = res[key]
    fit = res.get("fit")
    return {"computed": True, "status": "fitted", "point": ev.point, "se": ev.se, "df": ev.df, "why": None,
            "fields": fields, "diagnostics": gr.plain(fit.summary()) if hasattr(fit, "summary") else None}


def _h1h2_tests(luna: Sequence[dict], tpe: Sequence[dict], B: int, *, guarded: bool) -> dict:
    luna200 = [r for r in luna if r["n_val"] == 200]
    calls = {"h1_slope": (lambda: inf.h1_slope(luna, B=B), lambda: mm.h1_mixed(luna)),
             "h2_share": (lambda: inf.h2_share(luna200, B=B), lambda: mm.h2_share(luna200)),
             "tpe_contrast": (lambda: inf.tpe_contrast(luna200, tpe, B=B), lambda: mm.tpe_contrast(luna200, tpe))}
    out = {}
    for t, (boot, mixed) in calls.items():
        blocks = {}
        for method, fn, block in (("bootstrap", boot, _boot_block), ("mixed", mixed, _mixed_block)):
            try:
                blocks[method] = block(t, fn())
            except ValueError as e:
                if not guarded:
                    raise
                blocks[method] = {"computed": False, "refused": type(e).__name__}
        out[t] = blocks
    return out


def h1h2_file(out: Path, runlist: Mapping, run_id: str, B: int) -> dict:
    """A synthetic ``h1h2_g3.json`` (interface 4.4) on the run-id list's ``luna`` and ``tpe`` selections, read through
    the runner's chain (``g3_runner.Loops``, ``rows_of``), computed by the frozen functions at B: its primary reading
    and its reading without truncated loops (12.1)."""
    from analysis import g3_runner as gr

    loops = gr.Loops(out / "raw", out / "committed", [])
    sel = {s: loops.select(s, runlist["selections"][s]) for s in ("luna", "tpe")}
    rows = {s: gr.rows_of(sel[s].lines, gr.READ_K, s) for s in sel}
    kept = {s: [ln for ln in sel[s].lines if not ln.get("truncated")] for s in sel}
    rows_t = {s: gr.rows_of(kept[s], gr.READ_K, s) for s in sel}
    left = {s: sorted(str(ln["loop_id"]) for ln in sel[s].lines if ln.get("truncated")) for s in sel}
    _, _, only_a, only_b = inf.shared_cells([r for r in rows_t["luna"] if r["n_val"] == 200], rows_t["tpe"])
    return {"format": gr.H1H2_FORMAT, "run_id": run_id, "synthetic": True, "prereg_sha256": AMENDED_PREREG,
            "prereg_route": gr.ROUTE_AMENDED, "statement": None, "commit": _git_head(),
            "input_runs": [GRID_RUN, CONTROLS_RUN], "read_K": gr.READ_K, "B": int(B), "loop_list_sha256": None,
            "g2": None, "checks": {"replicates_match_g2": None, "points_match_g2": None},
            "readings": {"primary": {"tests": _h1h2_tests(rows["luna"], rows["tpe"], B, guarded=False)},
                         "without_truncated_loops": {
                             "tests": _h1h2_tests(rows_t["luna"], rows_t["tpe"], B, guarded=True),
                             "left_out": left, "unpaired_cells_n200": {"luna_only": only_a, "tpe_only": only_b}}}}


# the whole folder --------------------------------------------------------------------------------------------------------
def generate(out: Path, *, profile: str = "full", B: int = DEFAULT_B, seed: int = SEED,
             h1h2_run_id: str | None = None) -> dict:
    """Write the dry run's inputs into ``out`` (a new folder; module docstring). Returns the manifest."""
    from analysis import g3_runner as gr
    from gates import common
    from gates import evaluate as gev

    if profile not in PROFILES:
        raise SynthRefused(f"profile is one of {PROFILES}, not {profile!r}")
    if int(B) < 1:
        raise SynthRefused(f"B = {B}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    configs = design_configs(out, profile)
    specs, parts = run_specs(configs, profile)
    raw, com = out / "raw", out / "committed"
    evaluated: dict[str, list] = {GRID_RUN: [], REAL_RUN: []}
    for run, ss in specs.items():
        kinds = []
        for spec in ss:
            lo = make_loop(spec, seed, run, with_arrays=run in evaluated)
            write_loop(raw, run, spec, lo)
            kinds.append(spec.proposer.kind)
            if run in evaluated:
                evaluated[run].append((spec, lo.records))
        write_run_files(com, run, parts[run], kinds)

    # the gate result files, the copies and the current files (B6's condition 3)
    scm_s, real_s = gev.EvalSettings(seed_namespace="scm"), gev.EvalSettings(seed_namespace="real")
    grid_design, _ = common.design_grid([configs[GRID_RUN]], **common.loop_filter(scm_s))
    real_design, _ = common.design_grid([configs[REAL_RUN]], **common.loop_filter(real_s))
    scm_sample = set(common.loop_sample(grid_design, common.LOOP_SAMPLE_SEED))
    real_sample = set(common.loop_sample(real_design, common.REAL_LOOP_SAMPLE_SEED))
    copies, scm_copies, real_copies = out / "copies", {}, {}
    rows = gate_rows(evaluated[GRID_RUN], scm_sample, f"{seed}/scm", exploratory=True)
    for run, kind in SCM_GATE_RUNS.items():
        gates = RUN_GATES[kind] + (EXPLORATORY_OCCAM if kind == "occam" else ())
        key = g3_b6.copy_key(run)
        scm_copies[key] = write_results(copies / key, [r for g in gates for r in rows[g]])
        (out / "current" / run).mkdir(parents=True)
        shutil.copyfile(copies / key, out / "current" / run / g3_b6.RESULTS_FILE)
    decisions = copies / "m2-occam" / "decisions.jsonl"
    _write_text(decisions, json.dumps({"note": "g3_synth: a stand-in for the Occam decide's decisions.jsonl"}) + LF)
    scm_copies["m2-occam/decisions.jsonl"] = g3_b6.sha_file(decisions)
    rrows = gate_rows(evaluated[REAL_RUN], real_sample, f"{seed}/real", exploratory=False)
    for run, kind in REAL_GATE_RUNS.items():
        key = g3_b6.copy_key(run)
        real_copies[key] = write_results(copies / key, [r for g in RUN_GATES[kind] for r in rrows[g]])

    # the two evaluator runs
    evaluate(out, SCM_EVAL_RUN, GRID_RUN, "scm", [copies / g3_b6.copy_key(r) for r in SCM_GATE_RUNS], B, "eval-scm")
    evaluate(out, REAL_EVAL_RUN, REAL_RUN, "real", [copies / g3_b6.copy_key(r) for r in REAL_GATE_RUNS], B,
             "eval-real")

    # the run-id list and B6's per-loop state list
    designed = g3_b6.designed_sets(raw, [GRID_RUN], configs[GRID_RUN])
    sels = selections()
    for name, sel in sels.items():
        sel["expected_loops"] = sum(gr.spec_matches(s.to_json(), sel) for run in sel["runs"] for s in specs[run])
    runlist = {"format": gr.RUNLIST_FORMAT, "prereg_sha256": AMENDED_PREREG,
               "b6": {"scm_evaluation_run_id": SCM_EVAL_RUN, "input_runs": [GRID_RUN],
                      "design_config": runlist_config_name(profile, GRID_RUN),
                      "loop_list_sha256": g3_b6.loop_list_sha256(designed), "gate_runs": dict(SCM_GATE_RUNS),
                      "copies": scm_copies},
               "selections": sels, "replacements": [], "excluded": [], "vprime_real_exclusions": [],
               "gated_arms": list(GATED_ARMS), "descriptive_runs": []}
    _write_text(out / "runlist.json", _json_text(runlist))
    runlist_sha = g3_b6.sha_file(out / "runlist.json")
    real_eval = {"format": gr.REAL_EVAL_FORMAT, "runlist_sha256": runlist_sha, "run_id": REAL_EVAL_RUN,
                 "input_runs": [REAL_RUN], "design_config": runlist_config_name(profile, REAL_RUN),
                 "gate_results": "all", "copies": real_copies, "not_complete": []}
    _write_text(out / "real_eval.json", _json_text(real_eval))

    # the top 2, on the SCM evaluation (post_freeze.top2; write_top2's body)
    with primary_count(B):
        ev = pf.load_evaluation(out / "eval-scm" / "out", out / "eval-scm" / "replicates",
                                copies=gr.results_copies(scm_copies))
        c = pf.check_export_complete(ev, designed)
        res = pf.top2(ev, completeness=c, run_id=SCM_EVAL_RUN)
    if res["top2"] is None:
        raise SynthRefused("the synthetic SCM evaluation ranks fewer than 2 candidates")
    from harness.runner import scrub_all

    body = {k: res[k] for k in ("order", "top2", "ranked", "skipped_levels", "stop_and_ask", "paid_in_top2", "strata",
                                "run_id", "export")}
    body["prereg_sha256"] = res["version"]["prereg_sha256"]
    _write_text(out / "top2.json", json.dumps(scrub_all(body), indent=1, sort_keys=True) + LF)

    manifest = {"generator": "analysis/g3_synth.py", "profile": profile, "B": int(B), "seed": int(seed),
                "runs": {r: len(s) for r, s in specs.items()},
                "replacements": ["gates.evaluate.run reads the generated loops with check_git false, under the "
                                 "amended PREREG"] + ([f"gates.evaluate.PRIMARY_BOOTSTRAP and inference."
                                                       f"PRIMARY_BOOTSTRAP set to B = {int(B)} during the evaluator "
                                                       f"runs and the top 2"] if int(B) != DEFAULT_B else [])}
    if h1h2_run_id is not None:
        obj = h1h2_file(out, runlist, h1h2_run_id, B)
        _write_text(out / "h1h2_g3.json", json.dumps(obj, indent=1, sort_keys=True) + LF)
        manifest["h1h2_g3.json"] = {"run_id": h1h2_run_id, "sha256": g3_b6.sha_file(out / "h1h2_g3.json")}
    _write_text(out / "manifest.json", _json_text(manifest))
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.g3_synth", description="the G3 runner's dry-run inputs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--profile", choices=PROFILES, default="full")
    ap.add_argument("--bootstrap", type=int, default=DEFAULT_B)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--h1h2-run-id", default=None)
    a = ap.parse_args(argv)
    m = generate(a.out, profile=a.profile, B=a.bootstrap, seed=a.seed, h1h2_run_id=a.h1h2_run_id)
    sys.stdout.write(f"synthetic root: {a.out}{LF}")
    if "h1h2_g3.json" in m:
        sys.stdout.write(f"h1h2_g3.json sha256: {m['h1h2_g3.json']['sha256']}{LF}")
    sys.stdout.write("done" + LF)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
