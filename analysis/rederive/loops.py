"""The shared loop reader of the re-derivation (sheet ``docs/rederive/loops.md``), written blind to the original.

From the raw loop records of every run of the sheet's run table (section 3.2), it writes one line per started loop
(``loops.jsonl``), one line per run read (``runs.jsonl``), one file per view whose runs were all read
(``views/<view>.jsonl``: the done lines of the view's runs, in run order and loop order) and ``meta.json`` (inputs and
their sha256s, the pin check of section 3.7, the outputs' sha256s).

    uv run python -m analysis.rederive.loops --out DIR [--raw-root results/raw/loops] [--committed-root results/loops]
        [--ref-root results/ref-hpo] [--runs RUN ...] [--pins FILE ...]

``--pins`` (optional; the sheet's open point 5) names JSON files of further file pins, for example the per-loop raw
file hashes the main session hands over. Accepted shapes, found anywhere inside the JSON: an object with ``path`` and
``sha256`` strings, or an object entry ``"<path>": "<64 hex>"`` or ``"<path>": {"sha256": "<64 hex>", ...}``. Each pin
is matched with a file this program read, by its path relative to the repository (forward slashes), else by the last
four, three or two parts of its path when exactly one file read ends so. The result goes into ``meta.json``.

Single-threaded; it imports only the standard library and ``harness.config`` (the experiment key, sheet 4.4). It
never opens a committed ``loops.jsonl``, a summary or a replay file, and it prints only counts, paths and sha256s.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections import Counter  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from pathlib import Path  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
SHEET = "docs/rederive/loops.md"

# section 3.2: the default run order of loops.jsonl
RUN_ORDER: tuple[str, ...] = (
    "m2-f1-grid", "m2-controls", "m2-controls-c3r-2k-20k", "m2-c5-mixes",
    "m2-f0f3", "m2-f0f3-d89", "m2-c5-f0f3", "m2-k300", "m2-d2",
    "m3-second-proposer", "m3-online-confirmation", "m3-real-greedy", "m3-real-online",
    "m4-sonnet-pilot-20261130", "m4-sonnet-opt2-20261130",
    "h285-trial-glm-20261015", "h285-trial-luna-20261015", "h285-trial-luna12-20261015",
    "h285-trial-luna24-20261016", "h285-trial-sol-20261015",
    "dryrun-20261006", "shakedown-20261006", "pilot-luna-20261009", "pilot-luna-20261010",
    "pilot-controls-20261010", "pilot-c2-20261014",
)
# section 3.2: the views, each with its runs in order
VIEWS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("f1-controls", ("m2-f1-grid", "m2-controls", "m2-controls-c3r-2k-20k", "m2-c5-mixes")),
    ("f0f3", ("m2-f0f3", "m2-f0f3-d89", "m2-c5-f0f3")),
    ("k300", ("m2-k300",)),
    ("d2", ("m2-d2",)),
    ("glm", ("m3-second-proposer",)),
    ("online", ("m3-online-confirmation",)),
    ("real", ("m3-real-greedy", "m3-real-online")),
    ("m2-f1-grid", ("m2-f1-grid",)),
    ("sonnet-joint", ("m4-sonnet-pilot-20261130", "m4-sonnet-opt2-20261130")),
    ("h285-trial-glm-20261015", ("h285-trial-glm-20261015",)),
    ("h285-trial-luna-20261015", ("h285-trial-luna-20261015",)),
    ("h285-trial-luna12-20261015", ("h285-trial-luna12-20261015",)),
    ("h285-trial-luna24-20261016", ("h285-trial-luna24-20261016",)),
    ("h285-trial-sol-20261015", ("h285-trial-sol-20261015",)),
    ("dryrun-20261006", ("dryrun-20261006",)),
    ("shakedown-20261006", ("shakedown-20261006",)),
    ("pilot-luna-20261009", ("pilot-luna-20261009",)),
    ("pilot-luna-20261010", ("pilot-luna-20261010",)),
    ("pilot-controls-20261010", ("pilot-controls-20261010",)),
    ("pilot-c2-20261014", ("pilot-c2-20261014",)),
)

# section 3.7: pins of the committed run records (partition.json, meta.json, sessions.jsonl)
RUN_RECORD_PINS: dict[str, tuple[str, str, str]] = {
    "m2-f1-grid": ("55e270f6bcf01fd59cb9495c912e693c560de5c94bebc91d4d2344df55bd6b79",
                   "5d608700b5c0160fc5d43aab172c5fbddde5a9eb42f8fbf9056e5bc39bd41037",
                   "4ba1f1efbbe3d1645e0fb2a899480f67716509b1f3e24bcffa9496c6d71f755d"),
    "m2-controls": ("e0a1e947e5c43a2de820571a31876ee15dd66fdee6b4723522deddee2896276f",
                    "9a30a6c8f64a99e4c7e5e98c20a95903f189a738883759c49852336a4f135af8",
                    "9b31b6eff060bbada1275fc686ded390e788ad45236c62bb873951f3983dd33d"),
    "m2-controls-c3r-2k-20k": ("9d715d92a5fb6b0b3249babb3bfa623d8f20a94b0da8053953d4d7e4a39a888f",
                               "24ebc552deafa5239ec861105050e182ff4c27ad06e26b09127ab80cac6cdbbf",
                               "8febe86aeb747596b43fd58071e7738c714e48c5e3ced86abb5768f27ea23191"),
    "m2-c5-mixes": ("a3ef2de7a00a5fe442311e9211e8c2c024a42e0b36b3c48011cdfea93f9d4b77",
                    "87c75c4497194fae0371fe588b73ace411d8f91427e473401de7ff1c7c4780ab",
                    "178e139ed15bd2d17ee76645fb5f12144b61b847c5d8a433e669cdaea41de055"),
    "m2-f0f3": ("252cae28487b600535d9b6823e0e2424a5a7c4dfc785b983b6e9cda6a6580b23",
                "2cf7ff063c25a815e4ef804953d55978fa43f1cf6c435b52521e6ed83383a147",
                "a86734df09593cb790631a4fda3604f2e4314e733a2321ba8bbfe49a648bb8f0"),
    "m2-f0f3-d89": ("65670492d947b68686e744a8b4a849e7a2f845bc14b1e0f55552d3aabd5dee6c",
                    "dc2ea84a7ef11665f7bc164d41d51cac234f217468e05adbb07bd22af64b8257",
                    "33978307830cdbecf0bd4df103b48a38a65aac48ee52eb422aab191839f9b965"),
    "m2-c5-f0f3": ("9ac8a69dc9628af130f7b4602ea0f130c57699ce2da2969c07a587fcadc84184",
                   "60236491732bb249c8621233b3f256a6e62218de745b1098aebdc6fea0ce10b8",
                   "1f5908dbb6b3b7caf156f348fafc6c02246b1054dd94ee8d61d28997b9e1d6ba"),
    "m2-k300": ("fc989c3e6ef43a659eded58afe9bb0752c3a78da873a3c5687e2b859aa211f73",
                "03a53eced60a81d04357b43b1ca131b59ff936cb2fa7af4c57acc83e70cf8683",
                "040d33270550c28da35842d8af414f17ae8ac0fd4f73c85b95e5293aa8fc87a5"),
    "m2-d2": ("d57f8656912ad38770816e5acc2fa84bb8605cf6bc47ba45b652a79dc3b5c0c8",
              "e7d3970572b85617780a007d20cb4e2e6096fb2ba1349c3499ce6dd80ac7ee24",
              "7dd5c2320dda04e88e5c382dc2cfa794d4c381742c0ffcbdb151bac096d33705"),
    "m3-second-proposer": ("84d3fa578443ee7b6cc900e281ee866e01923ef3a8d38824a2e25ba1e112f5f3",
                           "8fa6cc3990e6ea2af8a423479182c0467a0dc4aafee4c87d61a10d086216f923",
                           "fcf621131e48d842aadecd8827908b3b9fa21306e4ec778386f446a981d435e6"),
    "m3-online-confirmation": ("66f7434e945aad7d2f48f06f88755edafa4f33765ef858025371fe480e7dadc1",
                               "7f3e8e909512e8d16e6787bb8b0e520e9d4e5d9100eff18413405b602676dbe5",
                               "929c684d05361ad8aa984632a396b75c4db8e9bc77a1708b1c156694f9ac6032"),
    "m3-real-greedy": ("49349b10750af44fcca9c2837e0d1416f4ce7d1176a6ccd5f333c1dff1a927cf",
                       "d24a48415547fe6513cb43a4860838547795ea659296310abde5a0726f47dcf7",
                       "250b16c3a7616bcecb27c10007bf0471bdeb0e34e59eaa33da3356d5ab6544db"),
    "m3-real-online": ("340ad168fff8932853363117e550f7c03288e88d774f703af3f8245a3d54e12e",
                       "cd0fd41802ed52c9c77655ca89459a1319053c5b783432da016f5db6baa6d98f",
                       "d1e87d5b257b2f0b6db31a18ad54e0d2edb52b921a79e32d19abdc58ee80a177"),
    "m4-sonnet-pilot-20261130": ("6fecd870b6775b2e5d895a88b01dc1edf3fd9d748237d15c341393ce0f006bd1",
                                 "ea787d953f07eccaa06eb88e2f37b128159b373e4986975d3f3cf502f200e852",
                                 "32e8c7fbc9620926197889493a4aa4563ef38faae51c76209c7b2957ae9dde0e"),
    "m4-sonnet-opt2-20261130": ("514ffbb40757932d214748fef1a5cd8fe46d1793fca37093744d87be7583916f",
                                "9ae92bc778b226c8b85b16fc94c3c44f01a9f78d6073df1ce4288dbae0d31853",
                                "d5c85770ca784dade62a42f142b40aa8442f7877f781039a18ed75df343a0341"),
}
RUN_RECORD_FILES = ("partition.json", "meta.json", "sessions.jsonl")
# section 3.7: raw ledger pins
LEDGER_PINS: dict[str, str] = {
    "m2-f1-grid": "e94fd05d6b6f1cc4fd021c9a20c9d545b386d8e337ac9d1f9522836e5d2a4bb1",
    "m2-f0f3": "646b5f2466184f21f4e618cec56b2b92996a6af0ceb7581332754e25969da4e6",
    "m2-f0f3-d89": "aeb517d03217c75d6a3479147851402999607f4208d91cfe68278f420ea583c4",
    "m2-k300": "092b8d43e253253874ba153e8910ca2a46311489d885d620719967c27dfcf8ae",
    "m2-d2": "88d5638bec88f910e639a3b648b19673d89ecbfcd9e9621632d179cf65309feb",
    "m3-second-proposer": "68b2fecee30c9687d918723b6657f8467bcdd88f9e940780d2db1fb58ee4e6fb",
    "m3-online-confirmation": "7684553aa42b9b6c53e9e8bb4139540f878d3363c3e0f528fd2b8c9c65b37a77",
    "m3-real-greedy": "ba26c0cfe6c6b8c0a00eda48333332d02b3c6943c0a76d6deb6e0164ffe69ea8",
    "m3-real-online": "5c7b103b21d1d19d17861edce86d1b2bc6c54f6e3593f22fc60cc3b8f959be31",
}
# section 3.7: reference pair pins (relative to the reference root)
PAIR_PINS: dict[str, str] = {
    "ref-hpo-20261004/pairs-main-w0.jsonl": "ef2ca8f3947feb245d08fe7137af4a90e60e1240924cc76946d300caaa977302",
    "ref-hpo-20261004/pairs-main-w1.jsonl": "c4a3f540092e360c0934d5598f75464fae9726fbf4ff5f87329fd68ed42db94d",
    "ref-hpo-20261004/pairs-main-w2.jsonl": "9bb95a7ab3427ec8b59595de949401cf18515499e683f0dac728f8b1f9b1fb86",
    "ref-hpo-20261004/pairs-pilot-w0.jsonl": "4300d4e94b7c4639377c7f331a49d1276052427990c9ce42ee4eedac6e9d12ab",
    "ref-hpo-20261004/pairs-pilot-w1.jsonl": "3122236c7c081c36c530adfdbdfc1155eff17d98af989ab1ba71d07dbed4a1cb",
    "ref-hpo-20261004/pairs-pilot-w2.jsonl": "0fc16009f9e61bdfd8d56ca9ddd3f6bb4172e81720dca8de0132009b76ce1bbe",
}

READ_POINTS = (10, 30, 100, 300)  # section 4.8
ONE_PER_CENT = 0.01  # section 4.9 (K2's reading)
SECONDS_PER_HOUR = 3600.0  # section 4.15
AGENT_KINDS = ("llm", "scripted")  # section 4.16
CALL_TYPES = ("call", "call_unknown", "call_failed")  # section 4.14
TIMING_KEYS = ("train_seconds", "predict_seconds", "host_fit_seconds", "host_predict_us_per_row",
               "host_score_seconds", "slot_wait_seconds", "api_seconds")  # section 4.15
REF_OK_FIELDS = ("R_ref", "R_ref_se", "R_ref_sandbox", "ref_matches_host", "ref_entry", "T_start", "T_start_se",
                 "headroom", "n_private")  # section 4.10, step 5
OUTPUT_NAMES = ("loops.jsonl", "runs.jsonl", "meta.json")
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class RecordsDamaged(RuntimeError):
    """A complete JSONL line that does not parse (section 4.1): the run stops."""


class Refused(RuntimeError):
    """A condition under which the sheet says the program refuses to run."""


# small helpers ------------------------------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj) -> str:
    """Sheet 4.4: sorted keys, separators ',' and ':', ASCII escaping."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def num(x):
    """A JSON number usable in arithmetic, else None (null, a string or a boolean is not one)."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return x


def sub(a, b):
    a, b = num(a), num(b)
    return None if a is None or b is None else a - b


def div(a, b):
    """a / b; null when either is undefined or b is 0 (sheet 4.6)."""
    a, b = num(a), num(b)
    if a is None or b is None or b == 0:
        return None
    return a / b


def median(values: list):
    """The middle value, or the mean of the two middle values for an even count; null for none (sheet 4.15)."""
    v = sorted(values)
    n = len(v)
    if n == 0:
        return None
    if n % 2:
        return v[n // 2]
    return (v[n // 2 - 1] + v[n // 2]) / 2


def finite(obj):
    """Sheet 4.18: a non-finite float is written as null."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: finite(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [finite(v) for v in obj]
    return obj


def display_path(path: Path) -> str:
    """Sheet 4.5: relative to the repository root with forward slashes; outside it absolute, home replaced by '~'."""
    p = Path(os.path.abspath(path))
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        s = p.as_posix()
        home = Path(os.path.abspath(Path.home())).as_posix()
        if s == home or s.startswith(home + "/"):
            s = "~" + s[len(home):]
        return s


class Inputs:
    """Every file read, with its sha256 (sheet section 8, ``inputs``), and the run it belongs to."""

    def __init__(self) -> None:
        self.files: dict[str, str] = {}
        self.owner: dict[str, str | None] = {}
        self.torn: Counter = Counter()

    def read(self, path: Path, run: str | None) -> bytes | None:
        try:
            data = Path(path).read_bytes()
        except OSError:
            return None
        key = display_path(path)
        self.files[key] = sha256_bytes(data)
        self.owner[key] = run
        return data

    def sha(self, path: Path) -> str | None:
        return self.files.get(display_path(path))

    def json(self, path: Path, run: str | None):
        """A JSON file; None when missing, unreadable or damaged (sheet 4.1)."""
        data = self.read(path, run)
        if data is None:
            return None
        try:
            return json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return None

    def jsonl(self, path: Path, run: str | None, kind: str) -> list[dict] | None:
        """Complete lines in order; a last line without a final newline is a torn write and is ignored; a damaged
        complete line stops the run (sheet 4.1). None when the file is missing."""
        data = self.read(path, run)
        if data is None:
            return None
        end = data.rfind(b"\n") + 1
        if end < len(data):
            self.torn[kind] += 1
        out = []
        for i, line in enumerate(data[:end].split(b"\n")[:-1]):
            try:
                rec = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise RecordsDamaged(f"{display_path(path)}: line {i + 1} is damaged") from None
            if not isinstance(rec, dict):
                raise RecordsDamaged(f"{display_path(path)}: line {i + 1} is not a JSON object")
            out.append(rec)
        return out


# reference pairs (sheet 3.5, 4.10) ----------------------------------------------------------------------------
def load_pairs(ref_root: Path, inputs: Inputs) -> tuple[list[dict], list[str]]:
    """Every pair line of every ``<ref-root>/<ref run>/pairs-*.jsonl``, files in sorted path order and lines in file
    order, each tagged with its source ``<ref run folder>/<file name>``."""
    files = []
    if ref_root.is_dir():
        for d in ref_root.iterdir():
            if d.is_dir():
                files.extend(f for f in d.glob("pairs-*.jsonl") if f.is_file())
    files.sort(key=lambda f: f"{f.parent.name}/{f.name}")
    pairs, sources = [], []
    for f in files:
        src = f"{f.parent.name}/{f.name}"
        sources.append(src)
        for rec in inputs.jsonl(f, None, "pairs") or []:
            pairs.append({"_source": src, **rec})
    return pairs, sources


def index_pairs(pairs: list[dict]) -> dict:
    out: dict = {}
    for p in pairs:
        out.setdefault((p.get("namespace"), p.get("instance_id"), p.get("draw")), []).append(p)
    return out


def ref_for(spec: dict, pair_index: dict) -> dict:
    """Sheet 4.10, steps 1-5."""
    found = [p for p in pair_index.get((spec.get("namespace"), spec.get("instance_id"), spec.get("draw")), [])
             if p.get("status") != "pending"]
    if not found:
        return {"status": "pending"}
    kept = [p for p in found if p.get("card_hash") == spec.get("card_hash")]
    if not kept:
        return {"status": "card mismatch", "source": found[0]["_source"]}
    distinct = []
    for p in kept:
        v = (p.get("R_ref"), p.get("T_start"))
        if v not in distinct:
            distinct.append(v)
    if len(distinct) > 1:
        return {"status": "ambiguous", "sources": [p["_source"] for p in kept]}
    first = kept[0]
    if first.get("R_ref") is None:
        return {"status": "no reference", "source": first["_source"], "why": first.get("status")}
    out = {"status": "ok", "source": first["_source"]}
    for k in REF_OK_FIELDS:
        out[k] = first.get(k)
    return out


# join keys (sheet 4.4) ----------------------------------------------------------------------------------------
def join_keys(spec: dict) -> tuple[dict, str | None]:
    """experiment_key_id, cell_id, variant_id and setting_id; nulls and the error's kind if the record library
    cannot build the key."""
    from harness import config

    nulls = {"experiment_key_id": None, "cell_id": None, "variant_id": None, "setting_id": None}
    try:
        ls = config.LoopSpec.from_json(spec)
        key = config.experiment_key(ls)
        kid = config.experiment_key_id(ls)
    except Exception as e:  # noqa: BLE001 (recorded per loop in meta.json; the line keeps nulls)
        return nulls, type(e).__name__
    own = sha256_bytes(canonical(key).encode("ascii"))
    if own != kid:
        return nulls, "key id differs from the canonical form"
    cell = {k: v for k, v in key.items() if k != "proposer"}
    variant = key.get("proposer")
    setting = {k: v for k, v in cell.items() if k not in ("instance_id", "draw", "n_val")}

    def h12(o) -> str:
        return sha256_bytes(canonical(o).encode("ascii"))[:12]

    return {"experiment_key_id": kid, "cell_id": h12(cell), "variant_id": h12(variant),
            "setting_id": h12(setting)}, None


def loop_id_of(spec: dict) -> str:
    """Sheet 3.4: ``<namespace>-<instance_id>-d<draw>-n<n_val>-<arm>-<disclosure>-K<K>-<proposer label>``."""
    p = spec.get("proposer") or {}
    return (f"{spec.get('namespace')}-{spec.get('instance_id')}-d{spec.get('draw')}-n{spec.get('n_val')}"
            f"-{spec.get('arm')}-{spec.get('disclosure')}-K{spec.get('K')}-{p.get('label')}")


# per-loop pieces ----------------------------------------------------------------------------------------------
def sessions_git(sessions: list, recs: list[dict]) -> list[dict]:
    """Sheet 4.5: the git states of the run's sessions that overlap the loop's records, first occurrences kept."""
    if recs:
        start = (recs[1] if len(recs) > 1 else recs[0]).get("created_utc")
        end = recs[-1].get("committed_utc")
    else:
        start = end = None
    out, seen = [], []
    for s in sessions:
        if not isinstance(s, dict):
            continue
        s_start, s_end = s.get("started_utc"), s.get("ended_utc")
        ends = (start, end, s_start, s_end)
        if all(isinstance(x, str) for x in ends) and (s_end < start or s_start > end):
            continue
        state = {"git_commit": s.get("git_commit"), "git_dirty_tracked": s.get("git_dirty_tracked"),
                 "git_untracked_code": s.get("git_untracked_code")}
        if state in seen:
            continue
        seen.append(state)
        out.append(state)
    return out


def full_set_T(recs: list[dict]) -> dict[int, tuple]:
    """Sheet 4.7: each record's full-set (T_ll, T_err), by attempt index; records with a null V_ll have none."""
    M = recs[0].get("T_rows")
    out: dict[int, tuple] = {}
    for r in recs:
        if r.get("V_ll") is None:
            continue
        if r.get("T_rows") == M:
            out[r["a"]] = (num(r.get("T_ll")), num(r.get("T_err")))
            continue
        dT = num(r.get("dT_full"))
        parent_T = out.get(r.get("parent_attempt"), (None, None))[0] if r.get("parent_attempt") is not None \
            else None
        if r.get("accepted") is True and dT is not None and parent_T is not None:
            out[r["a"]] = (parent_T - dT, None)
        else:
            out[r["a"]] = (None, None)
    return out


def accepted_counts(made: list[dict]) -> dict:
    """Sheet 4.11, over the records made by the read."""
    acc = [r for r in made if num(r.get("a")) is not None and r["a"] > 0 and r.get("accepted") is True]
    return {"n_accepted": len(acc),
            "n_accepted_false": sum(1 for r in acc if r.get("label") is False),
            "n_accepted_unresolved": sum(1 for r in acc if r.get("label_status") == "unresolved")}


def reads_for(spec: dict, lj: dict, recs: list[dict], by_a: dict, full_T: dict, V0, T0, su, su_err,
              ref: dict) -> list[dict]:
    """Sheet 4.8-4.9 and 4.11, for a done loop."""
    K = spec.get("K")
    points = sorted({p for p in READ_POINTS if p <= K} | {K})
    reached = recs[-1].get("k")
    exit_reason = lj.get("exit_reason")
    rule = spec.get("truncated_K_rule")
    rec0 = recs[0]
    T0_err_full = full_T.get(rec0["a"], (None, None))[1]
    out = []
    for Kp in points:
        if Kp <= reached:
            made = [r for r in recs if num(r.get("k")) is not None and r["k"] <= Kp]
            inc = made[-1].get("incumbent_after") if made else None
            K_read, truncated = Kp, False
        elif exit_reason == "truncated":
            made = recs
            final = recs[-1].get("incumbent_after")
            if rule == "carry_forward":
                inc, K_read = final, Kp
            elif rule == "read_at_t_max":
                inc, K_read = final, reached
            elif rule == "exclude":
                inc, K_read = None, None
            else:
                raise Refused(f"truncated_K_rule {rule!r} is not one of carry_forward, read_at_t_max, exclude")
            truncated = True
        else:
            continue  # no read at this K
        entry: dict = {"K": Kp, "K_read": K_read, "truncated": truncated, "incumbent": inc}
        if inc is not None:
            ir = by_a.get(inc) or {}
            V_K = num(ir.get("V_ll"))
            T_K, T_K_err = full_T.get(inc, (None, None))
            vgain = sub(V0, V_K)
            entry.update({"V_K": V_K, "T_K": T_K, "vgain": vgain, "vgain_SU": div(vgain, su)})
            if T_K is not None:
                E2 = sub(T0, T_K)
                E1 = sub(vgain, E2)
                entry.update({"E1": E1, "E2": E2, "E1_SU": div(E1, su), "E2_SU": div(E2, su)})
                if ref.get("status") == "ok":
                    R = num(ref.get("R_ref"))
                    den = sub(T0, R)
                    entry["ref_denominator"] = den
                    entry["E3"] = div(E2, den)
                    entry["within_ref_headroom"] = (None if den is None or R is None
                                                    else (T_K - R) <= ONE_PER_CENT * den)
                    entry["within_ref_rel"] = None if R is None else T_K <= R * (1 + ONE_PER_CENT)
            if T0_err_full is not None and T_K_err is not None:
                verr = sub(rec0.get("V_err"), ir.get("V_err"))
                terr = T0_err_full - T_K_err
                entry["E1_err_SU"] = div(sub(verr, terr), su_err)
                entry["E2_err_SU"] = div(terr, su_err)
            entry.update(accepted_counts(made))
        out.append(entry)
    return out


def failure_counts(recs: list[dict], by_a: dict) -> dict:
    """Sheet 4.13, over the attempts with a > 0."""
    tried = [r for r in recs if r["a"] > 0]
    valid = [r for r in tried if r.get("status") == "valid"]
    failed = [r for r in tried if r.get("status") == "failed"]
    kinds: Counter = Counter()
    for r in failed:
        key = f"{r.get('failure_stage')}/{r.get('failure_kind')}"
        if r.get("failed_at") is not None:
            key += "/completion"
        kinds[key] += 1
    replies = [r for r in tried if r.get("truncated_reply") is not None or r.get("failure_stage") == "reply"]
    cut = [r for r in replies if r.get("truncated_reply") is True or r.get("failure_kind") == "truncated"]
    cut_failed_kinds: Counter = Counter(f"{r.get('failure_stage')}/{r.get('failure_kind')}" for r in cut
                                        if r.get("status") == "failed")
    sampled = [r for r in tried if r.get("purity_sampled") is True]
    null_edits = 0
    for r in valid:
        pa = r.get("parent_attempt")
        parent = by_a.get(pa) if pa is not None else None
        if parent is not None and r.get("proposal_sha256") is not None and \
                parent.get("proposal_sha256") is not None and r["proposal_sha256"] == parent["proposal_sha256"]:
            null_edits += 1
    blocked = [r for r in valid if r.get("accept_blocked") is not None]
    return {
        "attempts": len(tried),
        "valid": len(valid),
        "failed": len(failed),
        "kinds": dict(sorted(kinds.items())),
        "timeouts": sum(1 for r in failed if isinstance(r.get("failure_kind"), str)
                        and r["failure_kind"].endswith("_timeout")),
        "impure": sum(1 for r in failed if r.get("failure_kind") == "impure"),
        "completion_failures": sum(1 for r in failed if r.get("failed_at") == "completion"),
        "replies": len(replies),
        "cut_replies": len(cut),
        "cut_replies_valid": sum(1 for r in cut if r.get("status") == "valid"),
        "cut_replies_failed_kinds": dict(sorted(cut_failed_kinds.items())),
        "near_delta": sum(1 for r in valid if r.get("near_delta") is True),
        "near_delta_of": sum(1 for r in valid if r.get("near_delta") is not None),
        "delta_binding_se": sum(1 for r in valid if r.get("delta_binding") == "se"),
        "delta_binding_of": sum(1 for r in valid if r.get("delta_binding") is not None),
        "purity_sampled": len(sampled),
        "purity_sampled_impure": sum(1 for r in sampled if r.get("failure_kind") == "impure"),
        "label_unresolved": sum(1 for r in valid if r.get("label_status") == "unresolved"),
        "purity_checked": sum(1 for r in tried if r.get("purity_checked") is True),
        "evaluations_discarded": sum((num(r.get("evaluations_discarded")) or 0) for r in tried),
        "rerun_after_scoring": sum(1 for r in tried if r.get("stage_reached") == "scored"),
        "null_edits": null_edits,
        "headroom_blocked": len(blocked),
        "headroom_blocked_would_accept": sum(1 for r in blocked if r.get("would_accept") is True),
    }


def quality_counts(recs: list[dict]) -> dict:
    """Sheet 4.12."""
    valid = [r for r in recs if r["a"] > 0 and r.get("status") == "valid"]
    labelled = [r for r in valid if r.get("label") is not None and r.get("label_status") != "unresolved"]
    return {"n_valid": len(valid), "n_attempts": len(recs) - 1, "n_labelled": len(labelled),
            "n_improving": sum(1 for r in labelled if r.get("label") is True)}


def ledger_fields(calls: list[dict], recs: list[dict]) -> dict:
    """Sheet 4.14, steps 2-3, over the loop's kept calls."""
    answered = [c for c in calls if c.get("type") == "call"]

    def tokens(f: str) -> int:
        return int(sum((num(c.get(f)) or 0) for c in answered))

    models = {c.get("model_returned") for c in answered} | {r.get("model_returned") for r in recs}
    return {
        "n_calls": len(calls),
        "calls_by_type": dict(sorted(Counter(c.get("type") for c in calls).items())),
        "input_tokens": tokens("input_tokens"),
        "cached_input_tokens": tokens("cached_input_tokens"),
        "output_tokens": tokens("output_tokens"),
        "reasoning_tokens": tokens("reasoning_tokens"),
        "cost_usd_list": float(sum((num(c.get("cost_usd_list")) or 0.0) for c in calls)),
        "cost_usd_billed_est": float(sum((num(c.get("cost_usd")) or 0.0) for c in calls)),
        "models_returned": sorted(m for m in models if isinstance(m, str) and m),
        "tier_mismatches": sum(1 for c in answered if c.get("tier_mismatch") is True),
        "call_seconds_median": median([s for s in (num(c.get("seconds")) for c in answered) if s is not None]),
    }


def sandbox_field(spec: dict, done: bool, lj: dict | None, sc: dict | None) -> dict | None:
    """Sheet 4.16."""
    kind = (spec.get("proposer") or {}).get("kind")
    if kind in AGENT_KINDS:
        return None
    if not done:
        return {"status": "loop not done"}
    file_status = sc.get("status") if isinstance(sc, dict) else None
    lj_sc = lj.get("sandbox_check") if isinstance(lj, dict) else None
    loop_json_status = lj_sc.get("status") if isinstance(lj_sc, dict) else None
    if not isinstance(sc, dict) or file_status not in ("complete", "skipped"):
        status = "pending"
    else:
        status = file_status
    src = sc if isinstance(sc, dict) else {}
    return {"file_status": file_status, "loop_json_status": loop_json_status, "status": status,
            "agree": src.get("agree"), "within_time_rule": src.get("within_time_rule"),
            "n_checked": src.get("n_checked"), "max_abs_diff": src.get("max_abs_diff"),
            "pred_max_diff": src.get("pred_max_diff"),
            "copies_differ": bool(isinstance(sc, dict) and sc and loop_json_status != file_status)}


def loop_line(run: str, loop_id: str, folder: Path, spec: dict, lj: dict | None, recs: list[dict],
              sc: dict | None, calls: list[dict], start_block: dict, sessions: list, pair_index: dict,
              key_errors: Counter) -> dict:
    p = spec.get("proposer") or {}
    recs = sorted(recs, key=lambda r: r["a"])
    by_a = {r["a"]: r for r in recs}
    done = isinstance(lj, dict) and lj.get("done") is True and len(recs) >= 1
    keys, err = join_keys(spec)
    if err:
        key_errors[err] += 1
    line: dict = {
        "run_id": run, "loop_id": loop_id,
        "experiment": spec.get("experiment"), "namespace": spec.get("namespace"),
        "instance_id": spec.get("instance_id"), "card_hash": spec.get("card_hash"),
        "draw": spec.get("draw"), "n_val": spec.get("n_val"), "K": spec.get("K"),
        "arm": spec.get("arm"), "disclosure": spec.get("disclosure"),
        "proposer_label": p.get("label"), "proposer_kind": p.get("kind"), "eval_mode": p.get("eval_mode"),
        "model_requested": p.get("model"), "provider": p.get("provider"),
        "reasoning_effort": p.get("reasoning_effort"), "tier": p.get("tier"), "max_tokens": p.get("max_tokens"),
        "proposer_params": p.get("params"),
        "counting": "a" if spec.get("failures_count_toward_K") is True else "t",
        "truncated_K_rule": spec.get("truncated_K_rule"), "full_scoring": spec.get("full_scoring"),
        "accept_precision": spec.get("accept_precision"), "max_attempts": spec.get("max_attempts"),
        "feedback_digits": spec.get("feedback_digits"), "prefix_rows": spec.get("prefix_rows"),
        "shadow_R": spec.get("shadow_R"),
        "machine": spec.get("machine") if spec.get("machine") is not None else "n100",
        "machine_time_factor": spec.get("machine_time_factor"),
        "accept_predict_headroom": spec.get("accept_predict_headroom"),
        "history_window": spec.get("history_window"), "host_packages": spec.get("host_packages"),
        "limits": spec.get("limits"), "template_version": spec.get("template_version"),
        "prereg_version": spec.get("prereg_version"), "image_id": spec.get("image_id"),
        "science_hash": spec.get("science_hash"),
        "git_commit": start_block.get("git_commit"), "git_dirty_tracked": start_block.get("git_dirty_tracked"),
        "git_untracked_code": start_block.get("git_untracked_code"),
        "sessions_git": sessions_git(sessions, recs),
        **keys,
        "raw_path": display_path(folder),
        "done": done,
        "truncated": bool(lj.get("truncated")) if isinstance(lj, dict) else False,
        "exit_reason": lj.get("exit_reason") if isinstance(lj, dict) else None,
        "K_reached": lj.get("K_reached") if isinstance(lj, dict) else None,
        "first_utc": recs[0].get("created_utc") if recs else None,
        "last_utc": recs[-1].get("committed_utc") if recs else None,
    }
    cpu = float(sum((num(r.get("cpu_seconds")) or 0.0) for r in recs))
    line["cpu_seconds"] = cpu
    line["cpu_core_hours"] = cpu / SECONDS_PER_HOUR
    line["records_llm_cost_usd"] = float(sum((num(r.get("llm_cost_usd")) or 0.0) for r in recs))
    line["tier_mismatches_loop"] = lj.get("tier_mismatches") if isinstance(lj, dict) else None
    line["sandbox_check"] = sandbox_field(spec, done, lj, sc)
    led = ledger_fields(calls, recs)
    call_median = led.pop("call_seconds_median")
    line.update(led)
    sigma0_ll = lj.get("sigma0_ll") if isinstance(lj, dict) else None
    sigma0_err = lj.get("sigma0_err") if isinstance(lj, dict) else None
    ref = ref_for(spec, pair_index)
    if not recs:  # sheet 4.13 and 4.18: the record-based blocks are null for a loop with no records
        line.update({"failures": None, "timing_median": None, "call_seconds_median": call_median,
                     "sigma0_ll": sigma0_ll, "sigma0_err": sigma0_err, "V_0": None, "T_0": None,
                     "index0_kind": None, "ref": ref, "T_0_minus_T_start": None, "E1_SU_final": None,
                     "E2_SU_final": None, "reads": [], "quality": None})
        return line
    line["failures"] = failure_counts(recs, by_a)
    tried = [r for r in recs if r["a"] > 0]
    line["timing_median"] = {k: median([v for v in (num(r.get(k)) for r in tried) if v is not None])
                             for k in TIMING_KEYS}
    line["call_seconds_median"] = call_median
    line["sigma0_ll"], line["sigma0_err"] = sigma0_ll, sigma0_err
    rec0 = recs[0]
    V0, T0 = rec0.get("V_ll"), rec0.get("T_ll")
    line["V_0"], line["T_0"] = V0, T0
    line["index0_kind"] = rec0.get("proposer_kind")
    line["ref"] = ref
    line["T_0_minus_T_start"] = (sub(T0, ref.get("T_start")) if rec0.get("proposer_kind") == "starter"
                                 and ref.get("status") == "ok" and ref.get("T_start") is not None else None)
    n_val = num(spec.get("n_val"))
    root_n = math.sqrt(n_val) if n_val is not None and n_val > 0 else None
    su = div(sigma0_ll, root_n)
    su_err = div(sigma0_err, root_n)
    if num(sigma0_ll) in (None, 0):
        su = None
    if num(sigma0_err) in (None, 0):
        su_err = None
    if done:
        reads = reads_for(spec, lj, recs, by_a, full_set_T(recs), num(V0), num(T0), su, su_err, ref)
    else:
        reads = []
    final = next((r for r in reads if r["K"] == spec.get("K")), None)
    line["E1_SU_final"] = final.get("E1_SU") if final else None
    line["E2_SU_final"] = final.get("E2_SU") if final else None
    line["reads"] = reads
    line["quality"] = quality_counts(recs)
    return line


# runs -----------------------------------------------------------------------------------------------------------
def read_ledger(path: Path, run: str, inputs: Inputs) -> tuple[dict[str, list[dict]], dict]:
    """Sheet 4.14 step 1: the run's call lines, idempotent by call id (first occurrence kept), by loop id."""
    recs = inputs.jsonl(path, run, "ledger")
    if recs is None:
        return {}, {"present": False, "calls_kept": 0, "duplicates_dropped": 0, "other_lines": 0}
    seen: set = set()
    by_loop: dict[str, list[dict]] = {}
    dup = other = 0
    for r in recs:
        if r.get("type") not in CALL_TYPES:
            other += 1
            continue
        cid = r.get("call_id")
        if cid is not None:
            if cid in seen:
                dup += 1
                continue
            seen.add(cid)
        by_loop.setdefault(r.get("loop_id"), []).append(r)
    kept = sum(len(v) for v in by_loop.values())
    return by_loop, {"present": True, "calls_kept": kept, "duplicates_dropped": dup, "other_lines": other}


def process_run(run: str, raw_root: Path, committed_root: Path, pair_index: dict, inputs: Inputs) -> dict:
    run_raw = raw_root / run
    loops_dir = run_raw / "loops"
    cdir = committed_root / run
    partition = inputs.json(cdir / "partition.json", run)
    meta = inputs.json(cdir / "meta.json", run)
    sess_lines = inputs.jsonl(cdir / "sessions.jsonl", run, "sessions")
    start_block = (meta.get("start") if isinstance(meta, dict) else None) or {}
    final_block = (meta.get("final") if isinstance(meta, dict) else None) or {}
    sessions = final_block.get("sessions") if isinstance(final_block, dict) else None
    sessions = sessions if isinstance(sessions, list) else []

    folders = sorted(d.name for d in loops_dir.iterdir() if d.is_dir())
    listed = partition.get("loops") if isinstance(partition, dict) else None
    if isinstance(listed, list):
        loop_list, list_source = [str(x) for x in listed], "partition.json"
    else:
        loop_list, list_source = folders, "folders"
    unlisted = sorted(set(folders) - set(loop_list))

    calls_by_loop, ledger_info = read_ledger(run_raw / "ledger.jsonl", run, inputs)

    lines, not_started, pending = [], [], []
    unreadable_specs = 0
    key_errors: Counter = Counter()
    torn_records = 0
    for loop_id in loop_list:
        folder = loops_dir / loop_id
        spec_path = folder / "spec.json"
        spec = inputs.json(spec_path, run)
        if not isinstance(spec, dict):
            if spec_path.exists():
                unreadable_specs += 1
            not_started.append(loop_id)
            continue
        if loop_id_of(spec) != loop_id:
            raise Refused(f"run {run}: a spec.json's loop id differs from its folder name ({display_path(folder)})")
        lj = inputs.json(folder / "loop.json", run)
        lj = lj if isinstance(lj, dict) else None
        before = inputs.torn["proposals"]
        recs = inputs.jsonl(folder / "proposals.jsonl", run, "proposals") or []
        torn_records += inputs.torn["proposals"] - before
        if [r.get("a") for r in sorted(recs, key=lambda r: r["a"])] != list(range(len(recs))):
            raise RecordsDamaged(f"{display_path(folder / 'proposals.jsonl')}: attempt indices are not "
                                 f"0..{len(recs) - 1}")
        kind = (spec.get("proposer") or {}).get("kind")
        done_now = lj is not None and lj.get("done") is True and len(recs) >= 1
        sc = None
        if kind not in AGENT_KINDS and done_now:
            sc = inputs.json(folder / "sandbox_check.json", run)
            sc = sc if isinstance(sc, dict) else None
        line = loop_line(run, loop_id, folder, spec, lj, recs, sc, calls_by_loop.get(loop_id, []),
                         start_block, sessions, pair_index, key_errors)
        if not line["done"]:
            pending.append(loop_id)
        lines.append(finite(line))

    infra = sorted({s.get("infra_hash") for s in sessions if isinstance(s, dict)
                    and isinstance(s.get("infra_hash"), str) and s.get("infra_hash")})
    run_line = {
        "run_id": run,
        "evaluator": start_block.get("evaluator"),
        "git_commit": start_block.get("git_commit"),
        "sessions": (sum(1 for r in sess_lines if r.get("type") == "start") if sess_lines is not None else None),
        "infra_hashes": infra,
        "loops_in_config": len(listed) if isinstance(listed, list) else None,
        "loops_started": len(lines),
        "loops_done": sum(1 for x in lines if x["done"]),
        "loops_pending": pending,
        "not_started": not_started,
    }
    info = {
        "loop_list_source": list_source,
        "loops_in_list": len(loop_list),
        "loops_started": len(lines),
        "loops_done": run_line["loops_done"],
        "loops_not_started": len(not_started),
        "loops_pending": len(pending),
        "unlisted_folders": len(unlisted),
        "unreadable_specs": unreadable_specs,
        "experiment_key_errors": dict(key_errors),
        "torn_proposal_tails": torn_records,
        "ledger": ledger_info,
        "committed_records_present": {"partition.json": partition is not None, "meta.json": meta is not None,
                                      "sessions.jsonl": sess_lines is not None},
    }
    return {"lines": lines, "run_line": run_line, "info": info}


# pins (sheet 3.7, and --pins) -----------------------------------------------------------------------------------
def pin_entry(label: str, expected: str | None, found: str | None) -> dict:
    if found is None:
        status = "not read"
    elif expected is None:
        status = "no pin recorded"
    else:
        status = "match" if found == expected else "mismatch"
    return {"file": label, "expected": expected, "found": found,
            "match": None if expected is None or found is None else found == expected, "status": status}


def collect_pin_file(obj, out: list) -> None:
    """(path, sha256) pairs found anywhere in a pin file (see the module docstring)."""
    if isinstance(obj, dict):
        path, sha = obj.get("path"), obj.get("sha256")
        if isinstance(path, str) and isinstance(sha, str) and HEX64.match(sha.lower()):
            out.append((path, sha.lower()))
        for k, v in obj.items():
            looks_like_path = isinstance(k, str) and ("/" in k or "\\" in k or k.endswith((".json", ".jsonl")))
            if looks_like_path and isinstance(v, str) and HEX64.match(v.lower()):
                out.append((k, v.lower()))
            elif looks_like_path and isinstance(v, dict) and isinstance(v.get("sha256"), str) \
                    and HEX64.match(v["sha256"].lower()) and not isinstance(v.get("path"), str):
                out.append((k, v["sha256"].lower()))
            collect_pin_file(v, out)
    elif isinstance(obj, list):
        for v in obj:
            collect_pin_file(v, out)


def match_pin_path(path: str, inputs: Inputs, tails: dict) -> str | None:
    p = path.replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    if p in inputs.files:
        return p
    if re.match(r"^[A-Za-z]:/", p) or p.startswith("/") or p.startswith("~"):
        if p.startswith("~"):
            p = Path(os.path.abspath(Path.home())).as_posix() + p[1:]
        try:
            q = Path(p).relative_to(REPO_ROOT).as_posix()
            if q in inputs.files:
                return q
        except ValueError:
            pass
    parts = [x for x in p.split("/") if x]
    for n in (4, 3, 2):
        if len(parts) >= n:
            hits = tails[n].get("/".join(parts[-n:]), [])
            if len(hits) == 1:
                return hits[0]
    return None


def check_pin_files(pin_files: list[str], inputs: Inputs) -> tuple[list[dict], dict]:
    tails: dict[int, dict[str, list[str]]] = {2: {}, 3: {}, 4: {}}
    for f in inputs.files:
        parts = f.split("/")
        for n in (2, 3, 4):
            if len(parts) >= n:
                tails[n].setdefault("/".join(parts[-n:]), []).append(f)
    results, summary = [], {"files": [], "pins": 0, "match": 0, "mismatch": 0, "not read": 0}
    for pf in pin_files:
        data = Path(pf).read_bytes()
        summary["files"].append({"path": display_path(Path(pf)), "sha256": sha256_bytes(data)})
        found: list = []
        collect_pin_file(json.loads(data.decode("utf-8-sig")), found)
        for path, sha in dict.fromkeys(found):
            hit = match_pin_path(path, inputs, tails)
            got = inputs.files.get(hit) if hit else None
            e = pin_entry(path, sha, got)
            e["matched_input"] = hit
            e["run"] = inputs.owner.get(hit) if hit else None
            results.append(e)
            summary["pins"] += 1
            summary[e["status"] if e["status"] in summary else "not read"] += 1
    return results, summary


# main -----------------------------------------------------------------------------------------------------------
def git_state() -> dict:
    def git(*a: str) -> str | None:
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
            "dirty_tracked": None if status is None else bool(status.strip()),
            "module_status": None if mine is None else (mine.strip()[:2].strip() or "clean"),
            "module_sha256": sha256_bytes(me.read_bytes())}


def write_jsonl(path: Path, lines: list[dict]) -> str:
    text = "".join(json.dumps(x, ensure_ascii=True, allow_nan=False) + "\n" for x in lines)
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return sha256_bytes(data)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="analysis.rederive.loops", description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--raw-root", default=Path("results/raw/loops"), type=Path)
    ap.add_argument("--committed-root", default=Path("results/loops"), type=Path)
    ap.add_argument("--ref-root", default=Path("results/ref-hpo"), type=Path)
    ap.add_argument("--runs", nargs="+", default=None, metavar="RUN")
    ap.add_argument("--pins", nargs="+", default=None, metavar="FILE")
    args = ap.parse_args(argv)

    out = args.out
    view_names = [v for v, _ in VIEWS]
    taken = [n for n in OUTPUT_NAMES if (out / n).exists()] + \
            [f"views/{v}.jsonl" for v in view_names if (out / "views" / f"{v}.jsonl").exists()]
    if taken:
        print(f"refused: {display_path(out)} already holds {len(taken)} output file(s): {', '.join(taken)}",
              file=sys.stderr)
        return 2
    if args.runs:
        unknown = [r for r in args.runs if r not in RUN_ORDER]
        if unknown:
            print(f"refused: {len(unknown)} run(s) not in the sheet's run table: {', '.join(unknown)}",
                  file=sys.stderr)
            return 2
        selected = [r for r in RUN_ORDER if r in set(args.runs)]
    else:
        selected = list(RUN_ORDER)

    t0_wall, t0_cpu, started = time.time(), time.process_time(), utc_now()
    inputs = Inputs()
    pairs, pair_sources = load_pairs(args.ref_root, inputs)
    pair_index = index_pairs(pairs)

    all_lines: list[dict] = []
    run_lines: list[dict] = []
    per_run: dict = {}
    runs_read: list[str] = []
    runs_skipped: dict[str, str] = {}
    lines_by_run: dict[str, list[dict]] = {}
    for run in selected:
        if not (args.raw_root / run / "loops").is_dir():
            runs_skipped[run] = (f"raw folder {display_path(args.raw_root / run / 'loops')} missing on this machine "
                                 f"(inputs only on the machine that ran it)")
            continue
        res = process_run(run, args.raw_root, args.committed_root, pair_index, inputs)
        runs_read.append(run)
        lines_by_run[run] = res["lines"]
        all_lines.extend(res["lines"])
        run_lines.append(finite(res["run_line"]))
        per_run[run] = res["info"]
        print(f"{run}: {res['info']['loops_started']} started, {res['info']['loops_done']} done, "
              f"{res['info']['loops_not_started']} not started, ledger "
              f"{'present' if res['info']['ledger']['present'] else 'absent'}")

    # pins (sheet 3.7)
    pins: dict = {"run_records": [], "ledgers": [], "pairs": [], "pin_files": None}
    unverified_runs: set[str] = set()
    for run in runs_read:
        exp = RUN_RECORD_PINS.get(run)
        for i, name in enumerate(RUN_RECORD_FILES):
            e = pin_entry(display_path(args.committed_root / run / name), exp[i] if exp else None,
                          inputs.sha(args.committed_root / run / name))
            pins["run_records"].append(e)
            if e["status"] == "mismatch":
                unverified_runs.add(run)
        e = pin_entry(display_path(args.raw_root / run / "ledger.jsonl"), LEDGER_PINS.get(run),
                      inputs.sha(args.raw_root / run / "ledger.jsonl"))
        pins["ledgers"].append(e)
        if e["status"] == "mismatch":
            unverified_runs.add(run)
    pairs_unverified = False
    for rel, exp in PAIR_PINS.items():
        e = pin_entry(display_path(args.ref_root / rel), exp, inputs.sha(args.ref_root / rel))
        pins["pairs"].append(e)
        if e["status"] in ("mismatch", "not read"):
            pairs_unverified = True
    for src in pair_sources:  # a pair file without a pin: its hash is recorded
        if src not in PAIR_PINS:
            pins["pairs"].append(pin_entry(display_path(args.ref_root / src), None, inputs.sha(args.ref_root / src)))
    if args.pins:
        results, summary = check_pin_files(args.pins, inputs)
        pins["pin_files"] = {"summary": summary, "pins": results}
        for e in results:
            if e["status"] == "mismatch" and e.get("run"):
                unverified_runs.add(e["run"])
            elif e["status"] == "mismatch":
                pairs_unverified = True
    mismatches = sum(1 for group in ("run_records", "ledgers", "pairs") for e in pins[group]
                     if e["status"] == "mismatch")
    if pins["pin_files"]:
        mismatches += pins["pin_files"]["summary"]["mismatch"]
    for line in all_lines:
        if line["run_id"] in unverified_runs or pairs_unverified:
            line["pins_unverified"] = True
    for run in runs_read:
        per_run[run]["lines_unverified"] = run in unverified_runs or pairs_unverified

    # outputs
    out.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, str] = {}
    outputs["loops.jsonl"] = write_jsonl(out / "loops.jsonl", all_lines)
    outputs["runs.jsonl"] = write_jsonl(out / "runs.jsonl", run_lines)
    views_written, views_not_written = {}, {}
    for view, vruns in VIEWS:
        missing = [r for r in vruns if r not in lines_by_run]
        if missing:
            views_not_written[view] = {"runs": list(vruns), "missing_runs": missing}
            continue
        vlines = [x for r in vruns for x in lines_by_run[r] if x["done"]]
        sha = write_jsonl(out / "views" / f"{view}.jsonl", vlines)
        outputs[f"views/{view}.jsonl"] = sha
        views_written[view] = {"runs": list(vruns), "lines": len(vlines), "sha256": sha}

    # a run with LLM loops but no ledger here (the main grid's and m3-real-greedy's on the N100): its ledger fields
    # read as no calls (sheet 4.14) and are not comparable (sheet 5.3, item 5)
    ledger_absent = [r for r in runs_read if not per_run[r]["ledger"]["present"]
                     and any(x["proposer_kind"] == "llm" for x in lines_by_run[r])]
    meta = {
        "unit": "loops",
        "sheet": SHEET,
        "sheet_sha256": sha256_bytes((REPO_ROOT / SHEET).read_bytes()) if (REPO_ROOT / SHEET).exists() else None,
        "git": git_state(),
        "started_utc": started,
        "ended_utc": None,
        "cpu_seconds": None,
        "wall_seconds": None,
        "command": [sys.executable.replace(str(Path.home()), "~"), "-m", "analysis.rederive.loops",
                    *(sys.argv[1:] if argv is None else argv)],
        "roots": {"raw_root": display_path(args.raw_root), "committed_root": display_path(args.committed_root),
                  "ref_root": display_path(args.ref_root), "repo_root": display_path(REPO_ROOT)},
        "runs_selected": selected,
        "runs_read": runs_read,
        "runs_skipped": runs_skipped,
        "per_run": per_run,
        "lines": {"loops.jsonl": len(all_lines), "runs.jsonl": len(run_lines)},
        "views_written": views_written,
        "views_not_written": views_not_written,
        "reference_pairs": {"files": pair_sources, "pairs": len(pairs)},
        "torn_tails": dict(inputs.torn),
        "pins": pins,
        "pin_mismatches": mismatches,
        "unverified_runs": sorted(unverified_runs),
        "pairs_unverified": pairs_unverified,
        "not_compared": {
            "ledger fields (sheet 5.1 'ledger, 285H'; 4.14: a missing ledger reads as no calls)": {
                r: "ledger only on the machine that ran it (285H)" for r in ledger_absent},
            "runs skipped": {r: "inputs only on the machine that ran it" for r in runs_skipped},
        },
        "notes": {
            "seed_scheme": "none: the unit draws no random numbers (sheet section 6)",
            "values_json": "none: the unit has no tokens; it is checked by the field comparison (sheet 5.3)",
            "raw_path": "relative to the repository root with forward slashes, or absolute with the home folder "
                        "as '~' when the raw root lies outside the repository (sheet 4.5, open point 4)",
        },
        "inputs": [{"path": k, "sha256": v} for k, v in inputs.files.items()],
        "outputs": outputs,
    }
    meta["ended_utc"] = utc_now()
    meta["cpu_seconds"] = time.process_time() - t0_cpu
    meta["wall_seconds"] = time.time() - t0_wall
    meta_text = json.dumps(finite(meta), indent=1, ensure_ascii=True, allow_nan=False) + "\n"
    with open(out / "meta.json", "wb") as f:
        f.write(meta_text.encode("utf-8"))

    print(f"runs read {len(runs_read)}, skipped {len(runs_skipped)}; lines {len(all_lines)} "
          f"(done {sum(1 for x in all_lines if x['done'])}); views written {len(views_written)}, "
          f"not written {len(views_not_written)}")
    print(f"inputs {len(inputs.files)} files; pin mismatches {mismatches}; unverified runs {len(unverified_runs)}; "
          f"pairs unverified {pairs_unverified}")
    for name, sha in outputs.items():
        print(f"{display_path(out / name)} {sha}")
    print(f"{display_path(out / 'meta.json')} {sha256_bytes(meta_text.encode('utf-8'))}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RecordsDamaged, Refused) as e:
        print(f"refused: {e}", file=sys.stderr)
        sys.exit(3)
